//! Hybrid terminal image rendering for `omafind-tui`:
//! - **Native Sixel / Kitty graphics** (`ratatui-image`) for fixed-region `/search` and `Live Recall`
//!   inspectors (native pixel rendering in `foot`, automatic half-block fallback in non-Sixel TTYs).
//! - **24-bit True-Color Unicode Half-Block (`▀`) cards** (`Vec<Line<'static>>`) for scrollable
//!   Chat transcripts and `/history` previews so inline images scroll smoothly line-by-line at
//!   60 FPS inside `Paragraph::scroll` with zero Sixel clipping or ghosting.

use crate::theme::ThemePalette;
use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui_image::picker::{Picker, ProtocolType};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

type LocalImgMemoKey = (PathBuf, u64, u64, u32);
static LOCAL_IMG_MEMO: OnceLock<Mutex<HashMap<LocalImgMemoKey, LoadedImage>>> = OnceLock::new();

fn local_img_memo() -> &'static Mutex<HashMap<LocalImgMemoKey, LoadedImage>> {
    LOCAL_IMG_MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

const MAX_LOCAL_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
const MAX_REMOTE_IMAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_LOCAL_DECODE_EDGE: u32 = 1280;
const MAX_REMOTE_DECODE_EDGE: u32 = 960;

/// Decoded image payload ready for both Sixel inspection and inline half-block rendering.
#[derive(Clone)]
pub struct LoadedImage {
    pub image: Arc<DynamicImage>,
    pub orig_width: u32,
    pub orig_height: u32,
    pub format_label: String,
    pub size_bytes: u64,
}

impl std::fmt::Debug for LoadedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedImage")
            .field("orig_width", &self.orig_width)
            .field("orig_height", &self.orig_height)
            .field("format_label", &self.format_label)
            .field("size_bytes", &self.size_bytes)
            .finish()
    }
}

/// Deterministic headless picker (used in `AppState::new` and `TestBackend` tests without touching stdio).
pub fn default_headless_picker() -> Picker {
    let mut p = Picker::from_fontsize((10, 20));
    p.set_protocol_type(ProtocolType::Halfblocks);
    p
}

/// Zero-blocking terminal graphics & font-cell detector (`~0.02 ms`):
/// Reads exact cell pixel dimensions via `ioctl(STDOUT_FILENO, TIOCGWINSZ)` and infers native
/// Kitty / Sixel / iTerm2 capability from standard terminal environment variables without
/// running `Picker::from_query_stdio()`'s 30–1000 ms blocking stdin escape probe before Frame 1.
pub fn init_terminal_picker() -> Picker {
    let font_size = query_terminal_cell_pixels().unwrap_or((10, 20));
    let mut picker = Picker::from_fontsize(font_size);
    picker.set_protocol_type(detect_terminal_graphics_protocol());
    picker
}

pub fn query_terminal_cell_pixels() -> Option<(u16, u16)> {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 && ws.ws_xpixel > 0 && ws.ws_ypixel > 0 {
        let cw = (ws.ws_xpixel / ws.ws_col).clamp(4, 64);
        let ch = (ws.ws_ypixel / ws.ws_row).clamp(8, 128);
        return Some((cw, ch));
    }
    None
}

fn detect_terminal_graphics_protocol() -> ProtocolType {
    if let Ok(explicit) = std::env::var("OMAFIND_TERMINAL_PROTOCOL") {
        match explicit.trim().to_ascii_lowercase().as_str() {
            "sixel" => return ProtocolType::Sixel,
            "kitty" => return ProtocolType::Kitty,
            "iterm2" | "iterm" => return ProtocolType::Iterm2,
            "halfblocks" | "none" => return ProtocolType::Halfblocks,
            _ => {}
        }
    }

    let term = std::env::var("TERM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let term_prog = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();

    if std::env::var_os("GHOSTTY_RESOURCES_DIR").is_some()
        || term_prog == "ghostty"
        || term == "xterm-ghostty"
        || std::env::var_os("KITTY_WINDOW_ID").is_some()
        || term.contains("kitty")
    {
        return ProtocolType::Kitty;
    }
    if term.starts_with("foot") || term.contains("sixel") || term_prog == "wezterm" {
        return ProtocolType::Sixel;
    }
    if term_prog.contains("iterm") {
        return ProtocolType::Iterm2;
    }
    ProtocolType::Halfblocks
}

pub fn format_human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Decodes a local image file on a background thread and bounds pixel dimensions so RAM stays tiny.
/// Caches bounded decoded frames by `(path, len, mtime)` so switching chats doesn't re-decode.
pub fn load_local_image(path: &Path) -> Result<LoadedImage, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Failed reading image metadata: {e}"))?;
    if !meta.is_file() {
        return Err("Target path is not a regular file.".into());
    }
    if meta.len() > MAX_LOCAL_IMAGE_BYTES {
        return Err(format!(
            "Image exceeds {} MB preview limit ({}).",
            MAX_LOCAL_IMAGE_BYTES / (1024 * 1024),
            format_human_bytes(meta.len())
        ));
    }
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    let memo_key = (
        path.to_path_buf(),
        meta.len(),
        mtime.as_secs(),
        mtime.subsec_nanos(),
    );
    if let Ok(memo) = local_img_memo().lock() {
        if let Some(hit) = memo.get(&memo_key) {
            return Ok(hit.clone());
        }
    }
    let decoded = {
        let mut reader = image::ImageReader::open(path)
            .map_err(|e| format!("Failed opening image: {e}"))?
            .with_guessed_format()
            .map_err(|e| format!("Failed probing image format: {e}"))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(64 * 1024 * 1024);
        reader.limits(limits);
        reader
            .decode()
            .map_err(|e| format!("Failed decoding image: {e}"))?
    };
    let (orig_width, orig_height) = decoded.dimensions();
    let bounded = if orig_width > MAX_LOCAL_DECODE_EDGE || orig_height > MAX_LOCAL_DECODE_EDGE {
        decoded.resize(
            MAX_LOCAL_DECODE_EDGE,
            MAX_LOCAL_DECODE_EDGE,
            FilterType::Triangle,
        )
    } else {
        decoded
    };
    let format_label = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_else(|| "IMG".into());
    let loaded = LoadedImage {
        image: Arc::new(bounded),
        orig_width,
        orig_height,
        format_label,
        size_bytes: meta.len(),
    };
    if let Ok(mut memo) = local_img_memo().lock() {
        if memo.len() >= 24 {
            memo.clear();
        }
        memo.insert(memo_key, loaded.clone());
    }
    Ok(loaded)
}

/// Downloads and decodes an HTTPS web image (e.g. from Tavily) with strict SSRF protection, timeout & byte cap.
pub async fn load_remote_image(url: &str) -> Result<LoadedImage, String> {
    let trimmed = url.trim();
    if !crate::link_preview::is_safe_public_https_url(trimmed) {
        return Err("Only public HTTPS remote image URLs are supported.".into());
    }
    let (mut resp, final_url) = crate::link_preview::fetch_public_https_checked(
        trimmed,
        "image/webp,image/png,image/jpeg,image/gif,*/*;q=0.8",
        "omafind/0.6 (Linux desktop assistant; +https://omarchy.org)",
        Duration::from_secs(6),
    )
    .await
    .map_err(|e| format!("Image fetch failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Image HTTP status {}", resp.status()));
    }
    if let Some(ct) = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    {
        let ct_low = ct.to_ascii_lowercase();
        if ct_low.contains("text/html") || ct_low.contains("svg") {
            return Err(format!("Unsupported remote content type ({ct})"));
        }
    }
    if let Some(len) = resp.content_length() {
        if len as usize > MAX_REMOTE_IMAGE_BYTES {
            return Err("Remote image exceeds 4 MB cap.".into());
        }
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Image stream error: {e}"))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_REMOTE_IMAGE_BYTES {
            return Err("Remote image exceeds 4 MB cap.".into());
        }
        buf.extend_from_slice(&chunk);
    }
    let size_bytes = buf.len() as u64;
    let url_owned = final_url;
    tokio::task::spawn_blocking(move || {
        let decoded = {
            let mut reader = image::ImageReader::new(std::io::Cursor::new(&buf))
                .with_guessed_format()
                .map_err(|e| format!("Remote image format probe failed: {e}"))?;
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(8192);
            limits.max_image_height = Some(8192);
            limits.max_alloc = Some(64 * 1024 * 1024);
            reader.limits(limits);
            reader
                .decode()
                .map_err(|e| format!("Remote image decode failed: {e}"))?
        };
        let (orig_width, orig_height) = decoded.dimensions();
        let bounded = if orig_width > MAX_REMOTE_DECODE_EDGE || orig_height > MAX_REMOTE_DECODE_EDGE
        {
            decoded.resize(
                MAX_REMOTE_DECODE_EDGE,
                MAX_REMOTE_DECODE_EDGE,
                FilterType::Triangle,
            )
        } else {
            decoded
        };
        let format_label = url_owned
            .split('?')
            .next()
            .and_then(|u| Path::new(u).extension())
            .and_then(|e| e.to_str())
            .filter(|e| e.len() <= 5)
            .map(|e| e.to_ascii_uppercase())
            .unwrap_or_else(|| "WEB".into());
        Ok(LoadedImage {
            image: Arc::new(bounded),
            orig_width,
            orig_height,
            format_label,
            size_bytes,
        })
    })
    .await
    .map_err(|e| format!("Remote image worker failed: {e}"))?
}

fn color_to_rgb(c: Color) -> (u8, u8, u8) {
    match c {
        Color::Rgb(r, g, b) => (r, g, b),
        _ => (24, 24, 34),
    }
}

fn blend_rgba_over_bg(px: [u8; 4], bg: (u8, u8, u8)) -> (u8, u8, u8) {
    let a = px[3] as u16;
    if a == 255 {
        return (px[0], px[1], px[2]);
    }
    if a == 0 {
        return bg;
    }
    let inv = 255 - a;
    let r = ((px[0] as u16 * a + bg.0 as u16 * inv) / 255) as u8;
    let g = ((px[1] as u16 * a + bg.1 as u16 * inv) / 255) as u8;
    let b = ((px[2] as u16 * a + bg.2 as u16 * inv) / 255) as u8;
    (r, g, b)
}

/// A single anti-aliased horizontal contact-sheet strip composited from 1..=4 chat images
/// for tear-free native Sixel rendering in `foot` (exact multiple-of-6 pixel height, 1px borders).
#[derive(Clone)]
pub struct ComposedGallery {
    pub image: Arc<DynamicImage>,
    pub cols: u16,
    pub rows: u16,
    /// `(start_col, width_cols)` for each tile so captions align directly under each portrait.
    pub tile_col_ranges: Vec<(u16, u16)>,
}

impl std::fmt::Debug for ComposedGallery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComposedGallery")
            .field("cols", &self.cols)
            .field("rows", &self.rows)
            .field("tiles", &self.tile_col_ranges.len())
            .finish()
    }
}

/// Composites up to 4 loaded images into a single crisp horizontal gallery strip sized cleanly to
/// `max_cols × target_rows` terminal cells (height strictly rounded down to a multiple of 6 pixels
/// so Sixel bands NEVER spill into the caption row below).
pub fn compose_gallery_strip(
    imgs: &[&LoadedImage],
    max_cols: usize,
    target_rows: u16,
    font_size: (u16, u16),
    t: &ThemePalette,
) -> Option<ComposedGallery> {
    let take_n = imgs.len().min(4);
    if take_n == 0 || max_cols < 12 || target_rows < 4 {
        return None;
    }

    let cell_w = font_size.0.max(6) as u32;
    let cell_h = font_size.1.max(12) as u32;
    let max_px_w = (max_cols as u32).saturating_mul(cell_w).max(cell_w * 12);
    let raw_h = (target_rows as u32).saturating_mul(cell_h).min(320);
    let mut tile_h = ((raw_h / 6) * 6).max(36);
    let gap_px = (cell_w + 6).clamp(12, 20);
    let total_gaps = gap_px.saturating_mul((take_n - 1) as u32);
    let usable_w = max_px_w.saturating_sub(total_gaps).max(32);

    // Compute aspect-preserving target width for each image at `tile_h`.
    let per_tile_cap = if take_n == 1 {
        usable_w.min(tile_h.saturating_mul(22) / 10)
    } else {
        (usable_w / take_n as u32).max(24)
    };
    let mut dims: Vec<(u32, u32)> = Vec::with_capacity(take_n);
    for loaded in imgs.iter().take(take_n) {
        let (iw, ih) = loaded.image.dimensions();
        if iw == 0 || ih == 0 {
            continue;
        }
        let scale = (tile_h as f64 / ih as f64).min(per_tile_cap as f64 / iw as f64);
        let tw = ((iw as f64 * scale).round() as u32).max(16);
        let th = ((ih as f64 * scale).round() as u32).max(16);
        dims.push((tw, th));
    }
    if dims.is_empty() {
        return None;
    }

    // If total width still exceeds `usable_w`, scale all tiles uniformly so everything fits cleanly.
    let sum_w: u32 = dims.iter().map(|(w, _)| *w).sum();
    if sum_w > usable_w {
        let shrink = usable_w as f64 / sum_w as f64;
        for (w, h) in &mut dims {
            *w = ((*w as f64 * shrink).round() as u32).max(12);
            *h = ((*h as f64 * shrink).round() as u32).max(12);
        }
    }

    let max_tile_h = dims.iter().map(|(_, h)| *h).max().unwrap_or(tile_h);
    tile_h = ((max_tile_h / 6) * 6).max(24).min(raw_h);
    let actual_gaps = gap_px.saturating_mul(dims.len().saturating_sub(1) as u32);
    let strip_w = dims
        .iter()
        .map(|(w, _)| *w)
        .sum::<u32>()
        .saturating_add(actual_gaps)
        .min(max_px_w)
        .max(16);

    let bg_rgb = color_to_rgb(t.bg);
    let surf_rgb = color_to_rgb(t.bg_surface);
    let border_rgb = color_to_rgb(t.border_muted);
    let mut canvas = image::RgbaImage::from_pixel(
        strip_w,
        tile_h,
        image::Rgba([bg_rgb.0, bg_rgb.1, bg_rgb.2, 255]),
    );

    let mut tile_col_ranges = Vec::with_capacity(dims.len());
    let mut x_cursor: u32 = 0;

    for (idx, (tw, th)) in dims.into_iter().enumerate() {
        let draw_h = th.min(tile_h);
        let draw_w = tw.min(strip_w.saturating_sub(x_cursor));
        if draw_w < 8 || draw_h < 8 {
            break;
        }
        let y_off = tile_h.saturating_sub(draw_h) / 2;
        let resized = imgs[idx]
            .image
            .resize_exact(draw_w, draw_h, FilterType::Triangle)
            .to_rgba8();

        for y in 0..draw_h {
            for x in 0..draw_w {
                let is_border = x == 0 || y == 0 || x + 1 == draw_w || y + 1 == draw_h;
                let (r, g, b) = if is_border {
                    border_rgb
                } else {
                    blend_rgba_over_bg(resized.get_pixel(x, y).0, surf_rgb)
                };
                canvas.put_pixel(x_cursor + x, y_off + y, image::Rgba([r, g, b, 255]));
            }
        }

        let start_col = (x_cursor / cell_w) as u16;
        let width_cols = draw_w.div_ceil(cell_w).max(2) as u16;
        tile_col_ranges.push((start_col, width_cols));
        x_cursor = x_cursor.saturating_add(draw_w).saturating_add(gap_px);
    }

    let cols = strip_w.div_ceil(cell_w).min(max_cols as u32).max(2) as u16;
    let rows = tile_h.div_ceil(cell_h).min(target_rows as u32).max(2) as u16;

    Some(ComposedGallery {
        image: Arc::new(DynamicImage::ImageRgba8(canvas)),
        cols,
        rows,
        tile_col_ranges,
    })
}

/// Renders crisp 24-bit half-block (`▀`) pixel rows behind a single minimal rail without
/// adding decorative headers (used as fallback when Sixel/Kitty graphics are unavailable).
pub fn render_inline_halfblock_rows(
    img: &DynamicImage,
    rail_col: Color,
    max_cols: usize,
    max_rows: usize,
    bg_color: Color,
) -> Vec<Line<'static>> {
    let avail_cols = max_cols.saturating_sub(4).clamp(12, 54);
    let avail_rows = max_rows.clamp(4, 18);
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let max_px_w = avail_cols as f64;
    let max_px_h = (avail_rows * 2) as f64;
    let scale = (max_px_w / w as f64).min(max_px_h / h as f64).min(1.0);
    let target_w = ((w as f64 * scale).round() as u32).clamp(2, avail_cols as u32);
    let mut target_h = ((h as f64 * scale).round() as u32).clamp(2, (avail_rows * 2) as u32);
    if target_h % 2 == 1 {
        target_h = (target_h + 1).min((avail_rows * 2) as u32);
    }

    let rgba = img
        .resize_exact(target_w, target_h, FilterType::Triangle)
        .to_rgba8();
    let bg_rgb = color_to_rgb(bg_color);
    let rail = Span::styled("▎ ", Style::default().fg(rail_col));

    let rows = (target_h / 2) as usize;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let y_top = (row * 2) as u32;
        let y_bot = y_top + 1;
        let mut spans: Vec<Span<'static>> = Vec::with_capacity(target_w as usize + 1);
        spans.push(rail.clone());
        for x in 0..target_w {
            let (tr, tg, tb) = blend_rgba_over_bg(rgba.get_pixel(x, y_top).0, bg_rgb);
            let (br, bg_c, bb) = if y_bot < target_h {
                blend_rgba_over_bg(rgba.get_pixel(x, y_bot).0, bg_rgb)
            } else {
                bg_rgb
            };
            spans.push(Span::styled(
                "▀",
                Style::default()
                    .fg(Color::Rgb(tr, tg, tb))
                    .bg(Color::Rgb(br, bg_c, bb)),
            ));
        }
        out.push(Line::from(spans));
    }
    out
}

/// Renders an image as crisp 24-bit True-Color Unicode half-block (`▀`) `Line`s with a compact
/// `IMG` header for scrollable Chat & `/history` transcripts.
pub fn render_inline_halfblock_card(
    img: &DynamicImage,
    caption: &str,
    detail: &str,
    max_cols: usize,
    max_rows: usize,
    t: &ThemePalette,
) -> Vec<Line<'static>> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let rail = Span::styled("▎ ", Style::default().fg(t.magenta));

    // Compact header line: `▎ IMG  <caption · detail>`
    let cap_budget = max_cols.saturating_sub(detail.chars().count() + 12).max(12);
    let cap_trunc: String = if caption.chars().count() > cap_budget {
        let mut s: String = caption
            .chars()
            .take(cap_budget.saturating_sub(1))
            .collect();
        s.push('…');
        s
    } else {
        caption.to_string()
    };
    let mut hdr_spans = vec![
        rail,
        Span::styled(
            "IMG ",
            Style::default()
                .fg(t.magenta)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(cap_trunc, Style::default().fg(t.fg_bright)),
    ];
    if !detail.is_empty() {
        hdr_spans.push(Span::styled(
            format!(" · {detail}"),
            Style::default().fg(t.fg_dim),
        ));
    }
    out.push(Line::from(hdr_spans));
    out.extend(render_inline_halfblock_rows(
        img,
        t.magenta,
        max_cols,
        max_rows,
        t.bg_surface,
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_true_color_halfblock_card_within_bounds() {
        let img = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(64, 32, |x, y| {
            let alpha = if x < 8 { 0 } else { 255 };
            image::Rgba([(x * 4) as u8, (y * 8) as u8, 200, alpha])
        }));
        let theme = ThemePalette::default();
        let lines = render_inline_halfblock_card(&img, "diagram.png", "64x32 · PNG", 44, 10, &theme);
        assert!(lines.len() >= 3, "Expected header + half-block rows");
        assert!(lines.len() <= 11, "Must respect max_rows bound");
        let first_text: String = lines[0].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(first_text.contains("IMG "));
        assert!(first_text.contains("diagram.png"));
        let pixel_row_has_halfblock = lines[1]
            .spans
            .iter()
            .any(|s| s.content == "▀" && matches!(s.style.fg, Some(Color::Rgb(_, _, _))));
        assert!(pixel_row_has_halfblock);
    }

    #[test]
    fn loads_local_png_and_reports_original_dimensions() {
        let dir = std::env::temp_dir().join(format!("omafind_tui_img_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("sample.png");
        let img = image::RgbImage::from_fn(40, 20, |x, y| {
            image::Rgb([(x * 5) as u8, (y * 10) as u8, 90])
        });
        img.save(&p).expect("save png");

        let loaded = load_local_image(&p).expect("load local image");
        assert_eq!(loaded.orig_width, 40);
        assert_eq!(loaded.orig_height, 20);
        assert_eq!(loaded.format_label, "PNG");
        assert!(loaded.size_bytes > 0);

        // Verify gallery strip compositor aligns tiles and keeps height a strict multiple of 6px
        let theme = ThemePalette::default();
        let gallery = compose_gallery_strip(&[&loaded, &loaded, &loaded], 90, 10, (10, 20), &theme)
            .expect("composed gallery");
        assert_eq!(gallery.image.height() % 6, 0);
        assert!(gallery.cols <= 90);
        assert!(gallery.rows <= 10);
        assert_eq!(gallery.tile_col_ranges.len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
