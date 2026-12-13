//! Live Omarchy true-color theme palette loader (`~/.local/state/omarchy/current/theme/colors.toml`
//! and `~/.config/omarchy/current/theme/colors.toml`) plus Hyprland `decoration:rounding` detection.
//! Follows light and dark Omarchy themes live and falls back gracefully when Omarchy is absent.

use omafind_core::paths::home_dir;
use ratatui::style::Color;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub is_light: bool,
    pub rounded_corners: bool,
    pub bg: Color,
    pub bg_dark: Color,
    pub bg_surface: Color,
    pub bg_selection: Color,
    pub border_muted: Color,
    pub accent: Color,
    pub accent_fg: Color,
    pub fg: Color,
    pub fg_bright: Color,
    pub fg_dim: Color,
    pub green: Color,
    pub yellow: Color,
    pub orange: Color,
    pub red: Color,
    pub cyan: Color,
    pub magenta: Color,
}

impl Default for ThemePalette {
    fn default() -> Self {
        Self {
            is_light: false,
            rounded_corners: false,
            bg: Color::Rgb(0x1a, 0x1b, 0x26),
            bg_dark: Color::Rgb(0x13, 0x14, 0x1c),
            bg_surface: Color::Rgb(0x24, 0x28, 0x3b),
            bg_selection: Color::Rgb(0x29, 0x2e, 0x42),
            border_muted: Color::Rgb(0x41, 0x48, 0x68),
            accent: Color::Rgb(0x7a, 0xa2, 0xf7),
            accent_fg: Color::Rgb(0x13, 0x14, 0x1c),
            fg: Color::Rgb(0xa9, 0xb1, 0xd6),
            fg_bright: Color::Rgb(0xc0, 0xca, 0xf5),
            fg_dim: Color::Rgb(0x56, 0x5f, 0x89),
            green: Color::Rgb(0x9e, 0xce, 0x6a),
            yellow: Color::Rgb(0xe0, 0xaf, 0x68),
            orange: Color::Rgb(0xeb, 0x92, 0x7b),
            red: Color::Rgb(0xf7, 0x76, 0x8e),
            cyan: Color::Rgb(0x44, 0x9d, 0xab),
            magenta: Color::Rgb(0xad, 0x8e, 0xe6),
        }
    }
}

impl ThemePalette {
    /// Candidate `colors.toml` locations ordered by modern Omarchy precedence
    /// (`~/.local/state/omarchy/current/theme/colors.toml` first, legacy `~/.config` fallback).
    pub fn theme_file_candidates() -> [PathBuf; 2] {
        let home = home_dir();
        [
            home.join(".local/state/omarchy/current/theme/colors.toml"),
            home.join(".config/omarchy/current/theme/colors.toml"),
        ]
    }

    /// Nearest existing ancestor directories to watch for live theme swaps (survives atomic
    /// symlink replacement by `omarchy theme set` and later Omarchy installation).
    pub fn watch_directories() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for cand in Self::theme_file_candidates() {
            // Walk up until we find an existing directory; also include the theme dir's parent
            // (`~/.local/state/omarchy`) so replacing `current` symlink always delivers an event.
            if let Some(omarchy_root) = cand.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
                if omarchy_root.is_dir() && !dirs.contains(&omarchy_root.to_path_buf()) {
                    dirs.push(omarchy_root.to_path_buf());
                }
            }
            let mut cur = cand.parent();
            while let Some(p) = cur {
                if p.is_dir() {
                    let pb = p.to_path_buf();
                    if !dirs.contains(&pb) {
                        dirs.push(pb);
                    }
                    break;
                }
                cur = p.parent();
            }
        }
        dirs
    }

    /// Loads the active Omarchy desktop palette and live Hyprland corner rounding.
    pub fn load_live() -> Self {
        let rounded_corners = detect_hyprland_rounding();
        for path in Self::theme_file_candidates() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                let mut pal = Self::parse_colors_toml(&raw);
                pal.rounded_corners = rounded_corners;
                return pal;
            }
        }
        Self {
            rounded_corners,
            ..Self::default()
        }
    }

    pub fn parse_colors_toml(raw: &str) -> Self {
        let mut map: HashMap<String, Color> = HashMap::new();
        let mut explicit_mode: Option<&str> = None;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = extract_toml_scalar(v);
            if key == "mode" {
                if val.eq_ignore_ascii_case("light") {
                    explicit_mode = Some("light");
                } else if val.eq_ignore_ascii_case("dark") {
                    explicit_mode = Some("dark");
                }
                continue;
            }
            if let Some(color) = parse_hex_rgb(val) {
                map.insert(key, color);
            }
        }

        let d = Self::default();
        let pick = |keys: &[&str], fallback: Color| -> Color {
            keys.iter()
                .find_map(|k| map.get(*k).copied())
                .unwrap_or(fallback)
        };

        let bg = pick(&["background", "color0"], d.bg);
        let is_light = match explicit_mode {
            Some("light") => true,
            Some("dark") => false,
            _ => relative_luminance(bg) > 0.45,
        };

        let fg_bright = pick(&["bright_foreground", "foreground", "color7"], d.fg_bright);
        // Omarchy themes supply `light_foreground` as the comfortable body-copy tier (softer than
        // `bright_foreground` on both dark and light themes) when distinct from `foreground`.
        let fg = pick(&["light_foreground", "foreground", "color7"], fg_bright);
        let fg_dim = pick(
            &["dark_foreground", "muted", "color8"],
            Self::lerp(bg, fg, 0.55),
        );
        let border_muted = pick(
            &["muted", "dark_foreground", "color8"],
            Self::lerp(bg, fg_dim, 0.55),
        );

        let bg_dark = pick(&["dark_background", "darker_background", "background"], bg);
        let bg_surface = pick(
            &["lighter_background", "selection"],
            Self::lerp(bg, fg, if is_light { 0.05 } else { 0.06 }),
        );
        let bg_selection = pick(
            &["selection", "lighter_background"],
            Self::lerp(bg, fg, if is_light { 0.11 } else { 0.09 }),
        );
        let accent = pick(&["accent", "blue", "color4"], d.accent);
        let accent_fg = best_contrast_ink(accent, bg, fg_bright);

        Self {
            is_light,
            rounded_corners: false,
            bg,
            bg_dark,
            bg_surface,
            bg_selection,
            border_muted,
            accent,
            accent_fg,
            fg,
            fg_bright,
            fg_dim,
            green: pick(&["green", "color2"], d.green),
            yellow: pick(&["yellow", "color3"], d.yellow),
            orange: pick(&["orange", "bright_yellow", "yellow"], d.orange),
            red: pick(&["red", "color1"], d.red),
            cyan: pick(&["cyan", "color6"], d.cyan),
            magenta: pick(&["magenta", "color5"], d.magenta),
        }
    }

    pub fn lerp(a: Color, b: Color, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        match (a, b) {
            (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
                let mix = |x: u8, y: u8| -> u8 {
                    (x as f32 + (y as f32 - x as f32) * t)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                Color::Rgb(mix(r1, r2), mix(g1, g2), mix(b1, b2))
            }
            _ => b,
        }
    }
}

/// Queries Hyprland's live `decoration:rounding` directly over Hyprland's UNIX socket
/// (`~0.2 ms`, avoiding a `~15 ms` `hyprctl` subprocess fork on every TUI cold start).
/// Returns `false` (sharp corners, Omarchy's default) when rounding is 0 or Hyprland is absent.
pub fn detect_hyprland_rounding() -> bool {
    let (Ok(sig), Ok(xdg_rt)) = (
        std::env::var("HYPRLAND_INSTANCE_SIGNATURE"),
        std::env::var("XDG_RUNTIME_DIR"),
    ) else {
        return false;
    };
    if sig.is_empty() || xdg_rt.is_empty() {
        return false;
    }
    let sock_path = PathBuf::from(xdg_rt)
        .join("hypr")
        .join(sig)
        .join(".socket.sock");
    let Ok(mut stream) = UnixStream::connect(&sock_path) else {
        return false;
    };
    let timeout = Some(Duration::from_millis(60));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    if stream.write_all(b"j/getoption decoration:rounding").is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(128);
    if stream.read_to_end(&mut buf).is_err() {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(&buf)
        .ok()
        .and_then(|v| v.get("int").and_then(serde_json::Value::as_i64))
        .is_some_and(|n| n > 0)
}

/// Extracts a quoted, single-quoted, or bare TOML scalar value while tolerating trailing `# comments`
/// and `#RRGGBB` hex literals.
fn extract_toml_scalar(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix('"') {
        return rest.split_once('"').map(|(inner, _)| inner).unwrap_or(rest).trim();
    }
    if let Some(rest) = s.strip_prefix('\'') {
        return rest.split_once('\'').map(|(inner, _)| inner).unwrap_or(rest).trim();
    }
    if let Some(hex_body) = s.strip_prefix('#') {
        let hex_len = hex_body
            .bytes()
            .take_while(|b| b.is_ascii_hexdigit())
            .count();
        return &s[..1 + hex_len];
    }
    s.split('#').next().unwrap_or(s).trim()
}

fn parse_hex_rgb(raw: &str) -> Option<Color> {
    let hex = raw.strip_prefix('#')?;
    if hex.len() == 3 {
        let expand = |i: usize| -> Option<u8> {
            let n = u8::from_str_radix(&hex[i..i + 1], 16).ok()?;
            Some((n << 4) | n)
        };
        return Some(Color::Rgb(expand(0)?, expand(1)?, expand(2)?));
    }
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(Color::Rgb(r, g, b))
}

fn srgb_channel_to_linear(c: u8) -> f32 {
    let v = c as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(c: Color) -> f32 {
    match c {
        Color::Rgb(r, g, b) => {
            0.2126 * srgb_channel_to_linear(r)
                + 0.7152 * srgb_channel_to_linear(g)
                + 0.0722 * srgb_channel_to_linear(b)
        }
        _ => 0.0,
    }
}

fn contrast_ratio(a: Color, b: Color) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Chooses the highest-contrast theme-native foreground ink for text rendered on `accent`.
fn best_contrast_ink(accent: Color, bg: Color, fg_bright: Color) -> Color {
    let c_bg = contrast_ratio(accent, bg);
    let c_fg = contrast_ratio(accent, fg_bright);
    let best_theme = if c_bg >= c_fg { (bg, c_bg) } else { (fg_bright, c_fg) };
    if best_theme.1 >= 4.5 {
        return best_theme.0;
    }
    let dark_ink = Color::Rgb(0x0b, 0x0c, 0x14);
    let light_ink = Color::Rgb(0xf7, 0xf8, 0xfc);
    if contrast_ratio(accent, dark_ink) >= contrast_ratio(accent, light_ink) {
        dark_ink
    } else {
        light_ink
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_omarchy_dark_colors_toml_with_comments_and_bare_hex() {
        let sample = r##"
mode = "dark" # active mode
accent = "#82FB9C" # emerald accent
selection = #1f253a # bare hex
muted = "#2d3450"
background = "#0B0C16"
lighter_background = "#151828"
foreground = "#ddf7ff"
light_foreground = "#b5c5db"
bright_foreground = "#ddf7ff"
dark_foreground = "#6a6e95"
green = "#4fe88f"
"##;
        let pal = ThemePalette::parse_colors_toml(sample);
        assert!(!pal.is_light);
        assert_eq!(pal.accent, Color::Rgb(0x82, 0xfb, 0x9c));
        assert_eq!(pal.bg_selection, Color::Rgb(0x1f, 0x25, 0x3a));
        assert_eq!(pal.bg_surface, Color::Rgb(0x15, 0x18, 0x28));
        assert_eq!(pal.fg_bright, Color::Rgb(0xdd, 0xf7, 0xff));
        assert_eq!(pal.fg, Color::Rgb(0xb5, 0xc5, 0xdb));
        assert_eq!(pal.fg_dim, Color::Rgb(0x6a, 0x6e, 0x95));
        // Bright emerald accent must pair with dark ink (`bg`), never light text.
        assert_eq!(pal.accent_fg, pal.bg);
        assert!(contrast_ratio(pal.accent, pal.accent_fg) >= 7.0);
    }

    #[test]
    fn parses_omarchy_light_theme_with_high_contrast_accent_ink() {
        let latte = r##"
mode = "light"
accent = "#1e66f5"
selection = "#ccd0da"
muted = "#acb0be"
background = "#eff1f5"
dark_background = "#e3e4e8"
lighter_background = "#dce0e8"
foreground = "#4c4f69"
dark_foreground = "#9ca0b0"
light_foreground = "#5c5f77"
bright_foreground = "#4c4f69"
red = "#d20f39"
"##;
        let pal = ThemePalette::parse_colors_toml(latte);
        assert!(pal.is_light);
        assert_eq!(pal.bg, Color::Rgb(0xef, 0xf1, 0xf5));
        assert_eq!(pal.fg_bright, Color::Rgb(0x4c, 0x4f, 0x69));
        assert_eq!(pal.fg, Color::Rgb(0x5c, 0x5f, 0x77));
        assert_eq!(pal.fg_dim, Color::Rgb(0x9c, 0xa0, 0xb0));
        // Saturated blue accent on a light theme must pair with light ink (`>= 4.5:1`).
        assert!(contrast_ratio(pal.accent, pal.accent_fg) >= 4.5);
    }
}
