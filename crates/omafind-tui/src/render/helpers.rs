//! Shared layout primitives, span wrapping, formatting, Sixel overlay helpers, and navigation list widgets.

use crate::state::AppState;
use crate::theme::ThemePalette;
use omafind_core::util::format_unix_local;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};
use ratatui::Frame;

pub(super) fn draw_inset_hairline(
    frame: &mut Frame<'_>,
    area: Rect,
    color: ratatui::style::Color,
    inset: usize,
) {
    let w = area.width as usize;
    let pad = inset.min(w / 4);
    let rule_w = w.saturating_sub(pad * 2);
    let line = Line::from(vec![
        Span::raw(" ".repeat(pad)),
        Span::styled("─".repeat(rule_w), Style::default().fg(color)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_scroll_safe_sixel_slots(
    frame: &mut Frame<'_>,
    app: &mut AppState,
    area: Rect,
    pad_x: u16,
    pad_top: u16,
    scroll_y: u16,
    visible_height: usize,
    slot_wrapped_ys: Vec<usize>,
    slots: Vec<crate::state::ChatImageSlot>,
    use_sixel: bool,
) {
    // Overlay crisp composited native Sixel/Kitty images into visible slots (with multiple-of-6
    // proportional vertical crop when partially scrolled so nothing clips or bleeds).
    app.active_sixel_keys.clear();
    let mut frame_sixel_sig: u64 = 0;
    struct PendingSlotDraw {
        target_rect: Rect,
        full_cache_key: String,
        image: std::sync::Arc<image::DynamicImage>,
        iw: u32,
        crop_opt: Option<(u32, u32)>,
    }
    let mut visible_slots: Vec<PendingSlotDraw> = Vec::new();

    if use_sixel && !slots.is_empty() {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let view_top = scroll_y as usize;
        let view_bot = view_top + visible_height;
        let inner_x = area.x.saturating_add(pad_x);
        let inner_y = area.y.saturating_add(pad_top);

        for (slot, slot_top) in slots.into_iter().zip(slot_wrapped_ys) {
            let slot_bot = slot_top + slot.slot_rows as usize;
            let vis_top = slot_top.max(view_top);
            let vis_bot = slot_bot.min(view_bot);
            if vis_bot <= vis_top {
                continue;
            }
            let vis_rows = (vis_bot - vis_top) as u16;
            let screen_y = inner_y.saturating_add((vis_top - view_top) as u16);
            let screen_x = inner_x.saturating_add(slot.col_offset);
            let max_w = area
                .x
                .saturating_add(area.width)
                .saturating_sub(pad_x)
                .saturating_sub(screen_x);
            let draw_w = slot.slot_cols.min(max_w);
            if draw_w < 4 || vis_rows < 2 {
                continue;
            }
            let target_rect = Rect {
                x: screen_x,
                y: screen_y,
                width: draw_w,
                height: vis_rows,
            };

            let fully_visible = vis_top == slot_top && vis_bot == slot_bot;
            let (iw, ih) = image::GenericImageView::dimensions(slot.image.as_ref());
            let (proto_key, crop_opt) = if fully_visible {
                (slot.cache_key.clone(), None)
            } else {
                let top_frac = (vis_top - slot_top) as f64 / (slot.slot_rows as f64).max(1.0);
                let bot_frac = (vis_bot - slot_top) as f64 / (slot.slot_rows as f64).max(1.0);
                let crop_y = ((ih as f64) * top_frac).round() as u32;
                let raw_ch = ((ih as f64) * (bot_frac - top_frac)).round() as u32;
                let crop_h = ((raw_ch / 6) * 6)
                    .max(6)
                    .min(ih.saturating_sub(crop_y).max(1));
                if iw < 4 || crop_h < 6 {
                    continue;
                }
                (
                    format!("{}#c:{}:{}", slot.cache_key, crop_y, crop_h),
                    Some((crop_y, crop_h)),
                )
            };

            let full_cache_key = format!("{proto_key}@{draw_w}x{vis_rows}");
            full_cache_key.hash(&mut hasher);
            screen_x.hash(&mut hasher);
            screen_y.hash(&mut hasher);
            app.active_sixel_keys.insert(full_cache_key.clone());
            visible_slots.push(PendingSlotDraw {
                target_rect,
                full_cache_key,
                image: slot.image,
                iw,
                crop_opt,
            });
        }
        frame_sixel_sig = hasher.finish();
    }

    if frame_sixel_sig != app.last_sixel_signature {
        let had_prev = app.last_sixel_signature != 0;
        app.last_sixel_signature = frame_sixel_sig;
        if had_prev && frame_sixel_sig == 0 && !app.sixel_dirty {
            // Only force a full terminal clear when all Sixel overlays leave the viewport;
            // moving/re-rendering Sixels overwrites cells directly with zero scroll strobe.
            app.sixel_dirty = true;
            return;
        }
    }

    for slot in visible_slots {
        if let Some(proto) = app.chat_image_protocols.get_mut(&slot.full_cache_key) {
            let widget = ratatui_image::StatefulImage::default().resize(
                ratatui_image::Resize::Fit(Some(ratatui_image::FilterType::Triangle)),
            );
            frame.render_stateful_widget(widget, slot.target_rect, proto);
            continue;
        }

        // Encode missing Sixel/Kitty protocols off the UI thread so keyboard & scroll never hitch.
        if !app.pending_sixel_keys.contains(&slot.full_cache_key)
            && app.pending_sixel_keys.len() < 8
        {
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                app.pending_sixel_keys.insert(slot.full_cache_key.clone());
                let key_owned = slot.full_cache_key;
                let tx = app.sixel_tx.clone();
                let picker = app.image_picker.clone();
                let img = slot.image;
                let (iw, crop_opt, target_rect) = (slot.iw, slot.crop_opt, slot.target_rect);
                rt.spawn_blocking(move || {
                    let src = if let Some((cy, ch)) = crop_opt {
                        img.crop_imm(0, cy, iw, ch)
                    } else {
                        (*img).clone()
                    };
                    let mut proto = picker.new_resize_protocol(src);
                    let resize_mode =
                        ratatui_image::Resize::Fit(Some(ratatui_image::FilterType::Triangle));
                    ratatui_image::ResizeEncodeRender::resize_encode(
                        &mut proto,
                        &resize_mode,
                        target_rect,
                    );
                    let _ = tx.send((key_owned, proto));
                });
            } else {
                let src = if let Some((cy, ch)) = slot.crop_opt {
                    slot.image.crop_imm(0, cy, slot.iw, ch)
                } else {
                    (*slot.image).clone()
                };
                let proto = app.image_picker.new_resize_protocol(src);
                app.chat_image_order.push_back(slot.full_cache_key.clone());
                let entry = app
                    .chat_image_protocols
                    .entry(slot.full_cache_key)
                    .or_insert(proto);
                let widget = ratatui_image::StatefulImage::default().resize(
                    ratatui_image::Resize::Fit(Some(ratatui_image::FilterType::Triangle)),
                );
                frame.render_stateful_widget(widget, slot.target_rect, entry);
            }
        }
    }
}

pub(super) fn format_comma_usize(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(super) fn format_compact_root_label(raw: &str) -> (String, Option<&'static str>) {
    let trimmed = raw.trim();
    if let Some(open) = trimmed.rfind(" (") {
        if let Some(tier) = trimmed[open + 2..].strip_suffix(')') {
            let clean_path = short_path_display(&trimmed[..open]);
            let badge = match tier.trim() {
                "private_local" => Some("private"),
                "public" => Some("public"),
                _ => None,
            };
            return (clean_path, badge);
        }
    }
    (short_path_display(trimmed), None)
}

pub(super) fn truncate_line(s: &str, max_cols: usize) -> String {
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if Span::raw(&clean).width() <= max_cols {
        return clean;
    }
    if max_cols <= 1 {
        return "…".into();
    }
    let budget = max_cols - 1;
    let mut out = String::new();
    let mut used = 0usize;
    for ch in clean.chars() {
        let mut buf = [0u8; 4];
        let cw = Span::raw(&*ch.encode_utf8(&mut buf)).width();
        if used + cw > budget {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

/// Tokenizes inline spans on whitespace word boundaries and pre-wraps them to `max_w` cells
/// so `lines.len()` matches exact rendered row height (preventing clipped bottom lines on scroll).
pub(super) fn wrap_inline_spans_words(
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
) -> Vec<Vec<Span<'static>>> {
    wrap_inline_spans_words_with_tail(spans, max_w, cont_indent, 0)
}

pub(super) fn wrap_inline_spans_words_with_tail(
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
    tail_reserve: usize,
) -> Vec<Vec<Span<'static>>> {
    let mut tokens: Vec<(String, Style)> = Vec::new();
    for sp in spans {
        let s = sp.content.as_ref();
        let style = sp.style;
        if s.is_empty() {
            continue;
        }
        if style.bg.is_some() {
            tokens.push((s.to_string(), style));
            continue;
        }
        let mut cur = String::new();
        let mut cur_ws: Option<bool> = None;
        for ch in s.chars() {
            let is_ws = ch == ' ';
            if cur_ws == Some(is_ws) || cur_ws.is_none() {
                cur.push(ch);
                cur_ws = Some(is_ws);
            } else {
                tokens.push((std::mem::take(&mut cur), style));
                cur.push(ch);
                cur_ws = Some(is_ws);
            }
        }
        if !cur.is_empty() {
            tokens.push((cur, style));
        }
    }
    crate::code_render::wrap_styled_spans_with_tail(
        tokens,
        max_w.max(8),
        cont_indent,
        tail_reserve,
    )
    .into_iter()
    .map(|row| {
        row.into_iter()
            .map(|(txt, st)| Span::styled(txt, st))
            .collect()
    })
    .collect()
}

pub(super) fn push_prewrapped_spans(
    out: &mut Vec<Line<'_>>,
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
) {
    push_prewrapped_spans_with_tail(out, spans, max_w, cont_indent, 0);
}

pub(super) fn push_prewrapped_spans_with_tail(
    out: &mut Vec<Line<'_>>,
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
    tail_reserve: usize,
) {
    let total_w: usize = spans.iter().map(Span::width).sum();
    if total_w + tail_reserve <= max_w {
        out.push(Line::from(spans));
        return;
    }
    for row in wrap_inline_spans_words_with_tail(spans, max_w, cont_indent, tail_reserve) {
        out.push(Line::from(row));
    }
}

pub(super) fn lerp_color(
    a: ratatui::style::Color,
    b: ratatui::style::Color,
    t: f32,
) -> ratatui::style::Color {
    ThemePalette::lerp(a, b, t)
}

/// Counts total rendered terminal rows after soft-wrapping each `Line` to `width`.
pub(super) fn count_wrapped_lines(lines: &[Line<'_>], width: usize) -> usize {
    let w_max = width.max(1);
    lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(w_max)
            }
        })
        .sum()
}

/// Renders the shared right-hand split-pane detail view (micro-header, 3-col horizontal padding,
/// vertical breathing room, wrapped scrolling, and synced scroll state).
#[allow(clippy::too_many_arguments)]
pub(super) fn render_right_scroll_pane(
    frame: &mut Frame<'_>,
    header_area: Rect,
    body_area: Rect,
    kind: &str,
    detail: &str,
    lines: Vec<Line<'_>>,
    scroll_pos: &mut u16,
    max_scroll_out: &mut u16,
    t: &ThemePalette,
) {
    let pad_x: u16 = 3;
    let inner_w = body_area.width.saturating_sub(pad_x * 2).max(16) as usize;
    let wrapped_total = count_wrapped_lines(&lines, inner_w);
    let vis_h = body_area.height.saturating_sub(2).max(1) as usize;
    let max_scroll = wrapped_total
        .saturating_sub(vis_h)
        .min(u16::MAX as usize) as u16;
    *max_scroll_out = max_scroll;
    let scroll_y = (*scroll_pos).min(max_scroll);
    *scroll_pos = scroll_y;

    let scroll_meta = format_scroll_badge(scroll_y, max_scroll);
    draw_pane_micro_header(
        frame,
        header_area,
        kind,
        detail,
        &scroll_meta,
        3,
        3,
        t,
        t.bg,
    );

    let preview_block = Block::default()
        .style(Style::default().bg(t.bg))
        .padding(Padding::new(pad_x, pad_x, 1, 1));
    let para = Paragraph::new(lines)
        .block(preview_block)
        .style(Style::default().fg(t.fg))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, body_area);
}

/// Renders an aligned key-value metadata row (`▎ Key        Value`) with clean continuation
/// hanging indentation so long paths, triggers, or aliases never snap back to column 0.
pub(super) fn push_meta_kv(
    out: &mut Vec<Line<'static>>,
    key: &str,
    value: &str,
    val_style: Style,
    rail_col: ratatui::style::Color,
    t: &ThemePalette,
    max_width: usize,
) {
    let label = format!("{key:<10} ");
    let cont_w = 2 + label.chars().count();
    let avail = max_width.saturating_sub(cont_w).max(16);
    let mut is_first = true;
    let rail_muted = Style::default().fg(t.border_muted);
    let rail_first = Style::default().fg(rail_col);
    let key_style = Style::default().fg(t.fg_dim);
    let cont_pad = " ".repeat(label.chars().count());

    for seg in wrap_words(value, avail) {
        let mut chunks: Vec<String> = Vec::new();
        if seg.chars().count() <= avail {
            chunks.push(seg);
        } else {
            let mut cur = String::new();
            let mut cnt = 0usize;
            for ch in seg.chars() {
                if cnt >= avail {
                    chunks.push(std::mem::take(&mut cur));
                    cnt = 0;
                }
                cur.push(ch);
                cnt += 1;
            }
            if !cur.is_empty() {
                chunks.push(cur);
            }
        }
        for chunk in chunks {
            if is_first {
                is_first = false;
                out.push(Line::from(vec![
                    Span::styled("│ ", rail_first),
                    Span::styled(label.clone(), key_style),
                    Span::styled(chunk, val_style),
                ]));
            } else {
                out.push(Line::from(vec![
                    Span::styled("│ ", rail_muted),
                    Span::raw(cont_pad.clone()),
                    Span::styled(chunk, val_style),
                ]));
            }
        }
    }
}

/// Renders a code or TOML source line with a fixed-width line-number gutter (`{n:>w} │ `) and
/// wraps continuation segments strictly inside the code column (`      │ `).
pub(super) fn push_code_gutter_line(
    out: &mut Vec<Line<'static>>,
    line_num: usize,
    num_w: usize,
    code_spans: Vec<Span<'static>>,
    gutter_col: ratatui::style::Color,
    t: &ThemePalette,
    max_width: usize,
) {
    let prefix_w = num_w + 3; // digits + " │ "
    let content_w = max_width.saturating_sub(prefix_w).max(16);
    let total_w: usize = code_spans.iter().map(Span::width).sum();
    if total_w <= content_w {
        let mut line_spans = Vec::with_capacity(code_spans.len() + 2);
        line_spans.push(Span::styled(
            format!("{line_num:>num_w$} "),
            Style::default().fg(t.fg_dim),
        ));
        line_spans.push(Span::styled("│ ", Style::default().fg(gutter_col)));
        line_spans.extend(code_spans);
        out.push(Line::from(line_spans));
        return;
    }
    let wrapped_rows = wrap_inline_spans_words(code_spans, content_w, 0);
    let blank_num = " ".repeat(num_w);
    if wrapped_rows.is_empty() {
        out.push(Line::from(vec![
            Span::styled(format!("{line_num:>num_w$} "), Style::default().fg(t.fg_dim)),
            Span::styled("│ ", Style::default().fg(gutter_col)),
        ]));
        return;
    }
    for (idx, row) in wrapped_rows.into_iter().enumerate() {
        let mut line_spans = Vec::with_capacity(row.len() + 2);
        if idx == 0 {
            line_spans.push(Span::styled(
                format!("{line_num:>num_w$} "),
                Style::default().fg(t.fg_dim),
            ));
        } else {
            line_spans.push(Span::raw(format!("{blank_num} ")));
        }
        line_spans.push(Span::styled("│ ", Style::default().fg(gutter_col)));
        line_spans.extend(row);
        out.push(Line::from(line_spans));
    }
}

/// Wraps `text` cleanly onto multiple lines with distinct first-line and continuation-line prefixes.
pub(super) fn push_wrapped_prefixed(
    out: &mut Vec<Line<'static>>,
    first_prefix: (&'static str, Style),
    cont_prefix: (&'static str, Style),
    text: &str,
    text_style: Style,
    max_width: usize,
) {
    let prefix_w = first_prefix
        .0
        .chars()
        .count()
        .max(cont_prefix.0.chars().count());
    let avail = max_width.saturating_sub(prefix_w).max(16);
    let mut is_first = true;
    for word_line in wrap_words(text, avail) {
        let mut chunks: Vec<String> = Vec::new();
        if word_line.chars().count() <= avail {
            chunks.push(word_line);
        } else {
            let mut cur = String::new();
            let mut cnt = 0usize;
            for ch in word_line.chars() {
                if cnt >= avail {
                    chunks.push(std::mem::take(&mut cur));
                    cnt = 0;
                }
                cur.push(ch);
                cnt += 1;
            }
            if !cur.is_empty() {
                chunks.push(cur);
            }
        }
        for seg in chunks {
            let (p_str, p_st) = if is_first {
                is_first = false;
                first_prefix
            } else {
                cont_prefix
            };
            out.push(Line::from(vec![
                Span::styled(p_str, p_st),
                Span::styled(seg, text_style),
            ]));
        }
    }
}

/// Replaces raw `https://...` URLs inside a short line with clean display URLs (tracking params stripped).
pub(super) fn clean_urls_in_line(line: &str) -> String {
    if !line.contains("https://") {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len());
    for (idx, tok) in line.split(' ').enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if tok.starts_with("https://") {
            let trimmed = tok.trim_end_matches([')', ']', ',', ';', '>']);
            let trail = &tok[trimmed.len()..];
            out.push_str(&crate::link_preview::clean_display_url(trimmed));
            out.push_str(trail);
        } else {
            out.push_str(tok);
        }
    }
    out
}

/// Clean word-wrapper preserving readability for compact user query pills.
pub(super) fn wrap_words(text: &str, max_width: usize) -> Vec<String> {
    let w = max_width.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut cur_len = 0usize;

    for word in text.split_whitespace() {
        let wl = word.chars().count();
        if cur_len > 0 && cur_len + 1 + wl <= w {
            current.push(' ');
            current.push_str(word);
            cur_len += 1 + wl;
            continue;
        }
        if cur_len > 0 {
            lines.push(std::mem::take(&mut current));
            cur_len = 0;
        }
        if wl <= w {
            current.push_str(word);
            cur_len = wl;
        } else {
            for ch in word.chars() {
                if cur_len >= w {
                    lines.push(std::mem::take(&mut current));
                    cur_len = 0;
                }
                current.push(ch);
                cur_len += 1;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

/// Draws an inset floating vertical hairline (`│`) recessed 1 row at top and bottom.
pub(super) fn draw_floating_vdivider(
    frame: &mut Frame<'_>,
    area: Rect,
    color: ratatui::style::Color,
    bg: ratatui::style::Color,
) {
    let h = area.height as usize;
    let lines: Vec<Line<'_>> = (0..h)
        .map(|row| {
            if h >= 4 && (row == 0 || row + 1 == h) {
                Line::styled(" ", Style::default().bg(bg))
            } else {
                Line::styled("│", Style::default().fg(color).bg(bg))
            }
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).style(Style::default().bg(bg)), area);
}

/// Renders a quiet 1-row pane micro-header aligned cleanly inside a pane.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_pane_micro_header(
    frame: &mut Frame<'_>,
    area: Rect,
    left_label: &str,
    left_detail: &str,
    right_meta: &str,
    pad_left: usize,
    pad_right: usize,
    t: &ThemePalette,
    bg: ratatui::style::Color,
) {
    let right_w = if right_meta.is_empty() {
        0
    } else {
        (Span::raw(right_meta).width() + pad_right + 1).min(area.width as usize / 2) as u16
    };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(8), Constraint::Length(right_w)])
        .split(area);

    let mut left_spans = vec![
        Span::raw(" ".repeat(pad_left)),
        Span::styled(
            left_label.to_string(),
            Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
        ),
    ];
    if !left_detail.is_empty() {
        left_spans.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
        left_spans.push(Span::styled(
            left_detail.to_string(),
            Style::default().fg(t.fg_dim),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(left_spans)).style(Style::default().bg(bg)),
        cols[0],
    );
    if right_w > 0 {
        frame.render_widget(
            Paragraph::new(Line::styled(
                format!("{right_meta}{}", " ".repeat(pad_right)),
                Style::default().fg(t.fg_dim),
            ))
            .right_aligned()
            .style(Style::default().bg(bg)),
            cols[1],
        );
    }
}

pub(super) fn short_path_display(raw: &str) -> String {
    let home = omafind_core::paths::home_dir();
    let home_str = home.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(home_str.as_ref()) {
        if rest.is_empty() {
            "~".into()
        } else if rest.starts_with('/') {
            format!("~{rest}")
        } else {
            raw.to_string()
        }
    } else {
        raw.to_string()
    }
}

pub(super) fn short_parent_dir(raw: &str) -> String {
    let short = short_path_display(raw);
    match short.rfind('/') {
        Some(0) => "/".into(),
        Some(idx) => format!("{}/", &short[..idx]),
        None => String::new(),
    }
}

/// Splits `"Alex Rivera <alex@example.com>"` -> `("Alex Rivera", Some("alex@example.com"))`
/// and strips noisy WhatsApp numeric JID suffixes like `" (100000000000001)"`.
pub(super) fn clean_sender_parts(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim();
    if let Some((name, rest)) = trimmed.split_once('<') {
        let addr = rest.trim_end_matches('>').trim();
        let clean_name = name.trim().trim_matches('"');
        if clean_name.is_empty() {
            return (addr.to_string(), None);
        }
        return (
            clean_name.to_string(),
            (!addr.is_empty()).then(|| addr.to_string()),
        );
    }
    if let Some((base, suffix)) = trimmed.rsplit_once(" (") {
        let inner = suffix.trim_end_matches(')');
        if !inner.is_empty() && inner.chars().all(|c| c.is_ascii_digit()) {
            return (base.trim().to_string(), None);
        }
    }
    (trimmed.to_string(), None)
}

/// Formats `"YYYY-MM-DD HH:MM:SS"` into compact `"Dec 10"` or `"Dec 10 · 10:15"`.
pub(super) fn format_compact_date(unix_secs: i64, with_time: bool) -> String {
    if unix_secs <= 0 {
        return String::new();
    }
    let full = format_unix_local(unix_secs);
    let mut parts = full.split_whitespace();
    let date = parts.next().unwrap_or("");
    let time = parts.next().unwrap_or("");
    let mut d_parts = date.split('-');
    let _yr = d_parts.next();
    let mon_num = d_parts.next().unwrap_or("");
    let day = d_parts.next().unwrap_or("").trim_start_matches('0');
    let mon = match mon_num {
        "01" => "Jan",
        "02" => "Feb",
        "03" => "Mar",
        "04" => "Apr",
        "05" => "May",
        "06" => "Jun",
        "07" => "Jul",
        "08" => "Aug",
        "09" => "Sep",
        "10" => "Oct",
        "11" => "Nov",
        "12" => "Dec",
        _ => return full.chars().take(10).collect(),
    };
    let day_str = if day.is_empty() { "0" } else { day };
    if with_time && time.len() >= 5 {
        format!("{mon} {day_str} · {}", &time[..5])
    } else {
        format!("{mon} {day_str}")
    }
}

pub(super) fn format_scroll_badge(scroll: u16, max_scroll: u16) -> String {
    if max_scroll == 0 {
        return String::new();
    }
    let pct = ((scroll.min(max_scroll) as usize * 100) / max_scroll as usize).min(100);
    format!("↑↓ {pct}%")
}

/// Structured 2-line architectural navigation card shared across `/search`, `/history`, `/audit`,
/// `/contacts`, and `/protocols` left panes: uniform `▎` Omarchy accent rail on focus, quiet
/// `bg_selection` wash, exact display-width alignment, and 1-row breathing rhythm between cards.
pub(super) struct NavCard {
    pub(super) status_glyph: Option<(&'static str, ratatui::style::Color)>,
    pub(super) tag: &'static str,
    pub(super) title: String,
    pub(super) right_meta: String,
    pub(super) right_color: Option<ratatui::style::Color>,
    pub(super) subtitle: Vec<(String, ratatui::style::Color)>,
}

/// Compact 1-line navigation row used inside the inline `Live Recall` drawer.
pub(super) struct CompactNavRow {
    pub(super) tag: &'static str,
    pub(super) title: String,
    pub(super) right_meta: String,
}

/// Strips raw Markdown markers, code-fence delimiters, horizontal rules, `*◆ omafind*` headers,
/// and `[YYYY-MM-DD HH:MM] Sender:` thread digest prefixes into clean 1-line prose for left-pane subtitles.
pub(super) fn clean_preview_excerpt(raw: &str) -> String {
    let mut words: Vec<String> = Vec::new();
    let mut code_fallback: Vec<String> = Vec::new();
    let mut total_chars = 0usize;
    let mut in_fence = false;

    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if t.is_empty() {
            continue;
        }
        if in_fence {
            if code_fallback.len() < 16 {
                for tok in t.split_whitespace() {
                    code_fallback.push(tok.to_string());
                }
            }
            continue;
        }
        if t.trim_start_matches('*').starts_with("◆ omafind")
            || t.starts_with("Chat Session:")
            || t.starts_with("*Chat Session:*")
            || t.starts_with("Session:")
            || t.starts_with("*Session:*")
            || t.chars()
                .all(|c| matches!(c, '─' | '━' | '-' | '=' | '*' | ' '))
        {
            continue;
        }

        let mut cleaned = t;
        // Strip leading ATX `#`, blockquote `>`, or bullet markers (`- `, `• `, `* `).
        while let Some(rest) = cleaned.strip_prefix('#') {
            cleaned = rest.trim_start();
        }
        if let Some(rest) = cleaned.strip_prefix('>') {
            cleaned = rest.trim_start();
        }
        for b in ["- [x] ", "- [ ] ", "- ", "• ", "* ", "☑ ", "☐ "] {
            if let Some(rest) = cleaned.strip_prefix(b) {
                cleaned = rest.trim_start();
                break;
            }
        }
        // Strip `[2026-12-10 18:00:00] Sender: ` hydrated thread digest prefix if present.
        if cleaned.starts_with('[') {
            if let Some(close_br) = cleaned.find("] ") {
                if close_br <= 24 {
                    let after_ts = &cleaned[close_br + 2..];
                    if let Some(colon) = after_ts.find(": ") {
                        if colon <= 36 {
                            cleaned = after_ts[colon + 2..].trim_start();
                        }
                    }
                }
            }
        }

        let plain = strip_inline_markup_for_excerpt(cleaned);
        for tok in plain.split_whitespace() {
            if tok.is_empty() {
                continue;
            }
            total_chars += tok.chars().count() + 1;
            words.push(tok.to_string());
            if total_chars >= 120 {
                let joined = words.join(" ");
                return if joined.contains('&') {
                    crate::link_preview::decode_html_entities(&joined)
                } else {
                    joined
                };
            }
        }
    }
    let joined = if words.is_empty() {
        code_fallback.join(" ")
    } else {
        words.join(" ")
    };
    if joined.contains('&') {
        crate::link_preview::decode_html_entities(&joined)
    } else {
        joined
    }
}

fn strip_inline_markup_for_excerpt(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &s[i..];
        // Collapse Markdown links `[Label](url)` -> `Label`.
        if bytes[i] == b'[' {
            if let Some(close_b) = rest.find("](") {
                let after_open_p = &rest[close_b + 2..];
                if let Some(close_p) = after_open_p.find(')') {
                    let lbl = &rest[1..close_b];
                    out.push_str(&lbl.replace(['*', '_', '`'], ""));
                    i += close_b + 2 + close_p + 1;
                    continue;
                }
            }
        }
        let ch = rest.chars().next().expect("i < len");
        if !matches!(ch, '*' | '`' | '~') {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    out
}

fn split_at_display_width(s: &str, max_w: usize) -> (&str, &str) {
    if max_w == 0 || s.is_empty() {
        return ("", s);
    }
    let mut last_fit_byte = 0usize;
    let mut last_space_byte = None;
    let mut used = 0usize;
    for (idx, ch) in s.char_indices() {
        let mut buf = [0u8; 4];
        let cw = Span::raw(&*ch.encode_utf8(&mut buf)).width();
        if used + cw > max_w {
            if let Some(sp) = last_space_byte.filter(|&sp| sp > 0 && sp * 2 >= last_fit_byte) {
                return (s[..sp].trim_end(), s[sp..].trim_start());
            }
            if last_fit_byte == 0 {
                let end = idx + ch.len_utf8();
                return (&s[..end], s[end..].trim_start());
            }
            return (&s[..last_fit_byte], s[last_fit_byte..].trim_start());
        }
        used += cw;
        last_fit_byte = idx + ch.len_utf8();
        if ch.is_whitespace() {
            last_space_byte = Some(idx);
        }
    }
    (s, "")
}

/// Wraps `(text, fg_color)` metadata segments cleanly across up to `max_lines` rows of width
/// `budget` without clipping metadata mid-phrase or leaving dangling `" · "` separators.
fn wrap_subtitle_spans(
    segments: &[(String, ratatui::style::Color)],
    budget: usize,
    max_lines: usize,
    t: &ThemePalette,
    row_bg: ratatui::style::Color,
    is_sel: bool,
) -> Vec<(Vec<Span<'static>>, usize)> {
    if budget < 4 || max_lines == 0 || segments.is_empty() {
        return vec![(Vec::new(), 0)];
    }

    let lifted_dim = ThemePalette::lerp(t.fg, t.fg_dim, 0.25);
    let mut out_lines: Vec<(Vec<(String, ratatui::style::Color)>, usize)> = Vec::new();
    let mut cur: Vec<(String, ratatui::style::Color)> = Vec::new();
    let mut cur_w = 0usize;
    let mut pending_sep = false;

    'outer: for (raw_txt, raw_col) in segments {
        if raw_txt.is_empty() {
            continue;
        }
        if raw_txt.trim() == "·" {
            if !cur.is_empty() || !out_lines.is_empty() {
                pending_sep = true;
            }
            continue;
        }
        let eff_col = if is_sel {
            if *raw_col == t.fg_dim {
                lifted_dim
            } else {
                *raw_col
            }
        } else if *raw_col == t.fg || *raw_col == t.fg_bright || *raw_col == t.cyan {
            t.fg_dim
        } else {
            *raw_col
        };

        let mut rem = raw_txt.trim();
        while !rem.is_empty() {
            if cur.is_empty() {
                pending_sep = false;
                let rw = Span::raw(rem).width();
                if rw <= budget {
                    cur.push((rem.to_string(), eff_col));
                    cur_w += rw;
                    break;
                }
                if out_lines.len() + 1 < max_lines {
                    let (head, tail) = split_at_display_width(rem, budget);
                    let hw = Span::raw(head).width();
                    cur.push((head.to_string(), eff_col));
                    cur_w += hw;
                    out_lines.push((std::mem::take(&mut cur), cur_w));
                    cur_w = 0;
                    rem = tail;
                    continue;
                }
                let trunc = truncate_line(rem, budget);
                let tw = Span::raw(trunc.as_str()).width();
                if tw > 0 {
                    cur.push((trunc, eff_col));
                    cur_w += tw;
                }
                break 'outer;
            } else {
                let sep_w = if pending_sep { 3 } else { 0 };
                let rw = Span::raw(rem).width();
                if cur_w + sep_w + rw <= budget {
                    if pending_sep {
                        cur.push((" · ".to_string(), t.border_muted));
                        cur_w += 3;
                        pending_sep = false;
                    }
                    cur.push((rem.to_string(), eff_col));
                    cur_w += rw;
                    break;
                }
                let avail_here = budget.saturating_sub(cur_w + sep_w);
                if out_lines.len() + 1 < max_lines {
                    // Wrap cleanly to a fresh line when segment fits there or remaining room is tiny.
                    if rw <= budget || avail_here < 12 {
                        out_lines.push((std::mem::take(&mut cur), cur_w));
                        cur_w = 0;
                        pending_sep = false;
                        continue;
                    }
                    if pending_sep {
                        cur.push((" · ".to_string(), t.border_muted));
                        cur_w += 3;
                        pending_sep = false;
                    }
                    let (head, tail) = split_at_display_width(rem, avail_here);
                    let hw = Span::raw(head).width();
                    if hw > 0 {
                        cur.push((head.to_string(), eff_col));
                        cur_w += hw;
                    }
                    out_lines.push((std::mem::take(&mut cur), cur_w));
                    cur_w = 0;
                    rem = tail;
                    continue;
                }
                if avail_here >= 4 {
                    if pending_sep {
                        cur.push((" · ".to_string(), t.border_muted));
                        cur_w += 3;
                    }
                    let trunc = truncate_line(rem, avail_here);
                    let tw = Span::raw(trunc.as_str()).width();
                    if tw > 0 {
                        cur.push((trunc, eff_col));
                        cur_w += tw;
                    }
                }
                break 'outer;
            }
        }
    }

    if !cur.is_empty() && out_lines.len() < max_lines {
        out_lines.push((cur, cur_w));
    }
    if out_lines.is_empty() {
        return vec![(Vec::new(), 0)];
    }

    out_lines
        .into_iter()
        .map(|(pieces, used)| {
            let spans = pieces
                .into_iter()
                .map(|(txt, col)| Span::styled(txt, Style::default().fg(col).bg(row_bg)))
                .collect();
            (spans, used)
        })
        .collect()
}

pub(super) fn render_empty_left_pane(
    frame: &mut Frame<'_>,
    area: Rect,
    headline: &str,
    hint: &str,
    t: &ThemePalette,
    pane_bg: ratatui::style::Color,
) {
    let inner_w = area.width.saturating_sub(6).max(12) as usize;
    let mut lines = Vec::new();
    if area.height >= 4 {
        lines.push(Line::raw(""));
    }
    lines.push(Line::from(vec![
        Span::raw("   "),
        Span::styled(
            truncate_line(headline, inner_w),
            Style::default().fg(t.fg_dim).bg(pane_bg),
        ),
    ]));
    if !hint.is_empty() {
        lines.push(Line::from(vec![
            Span::raw("   "),
            Span::styled(
                truncate_line(hint, inner_w),
                Style::default().fg(t.border_muted).bg(pane_bg),
            ),
        ]));
    }
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(pane_bg)),
        area,
    );
}

pub(super) fn draw_nav_card_list(
    frame: &mut Frame<'_>,
    area: Rect,
    cards: &[NavCard],
    selected_idx: usize,
    t: &ThemePalette,
    pane_bg: ratatui::style::Color,
) {
    if area.height == 0 || area.width < 10 {
        return;
    }
    let top_pad = usize::from(area.height >= 5);
    let avail_rows = (area.height as usize).saturating_sub(top_pad);
    if avail_rows == 0 {
        return;
    }

    let outer_l = 3usize;
    let outer_r = 2usize;
    let card_w = (area.width as usize)
        .saturating_sub(outer_l + outer_r)
        .max(8);
    let content_w = card_w.saturating_sub(3);

    let use_spacer = avail_rows >= 8;
    let max_sub_lines = if avail_rows >= 14 { 3 } else { 2 };
    let clamped_sel = selected_idx.min(cards.len().saturating_sub(1));

    let tag_col_w = cards
        .iter()
        .filter(|c| !c.tag.is_empty())
        .map(|c| Span::raw(c.tag.trim_end()).width())
        .max()
        .map(|w| w.max(4))
        .unwrap_or(0);
    let muted_meta = ThemePalette::lerp(t.fg_dim, pane_bg, 0.2);

    struct BuiltCard {
        lines: Vec<Line<'static>>,
    }

    let built_cards: Vec<BuiltCard> = cards
        .iter()
        .enumerate()
        .map(|(idx, card)| {
            let is_sel = idx == clamped_sel;
            let row_bg = if is_sel { t.bg_selection } else { pane_bg };

            let rail_span = if is_sel {
                Span::styled(
                    "▎ ",
                    Style::default()
                        .fg(t.accent)
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled("  ", Style::default().bg(row_bg))
            };

            let mut l1: Vec<Span<'static>> = Vec::with_capacity(10);
            l1.push(Span::styled(
                " ".repeat(outer_l),
                Style::default().bg(pane_bg),
            ));
            l1.push(rail_span.clone());

            let mut prefix_w = 0usize;
            if let Some((glyph, g_col)) = card.status_glyph {
                let gs = format!("{glyph} ");
                prefix_w += Span::raw(gs.as_str()).width();
                l1.push(Span::styled(
                    gs,
                    Style::default()
                        .fg(g_col)
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            if !card.tag.is_empty() {
                let trimmed_tag = card.tag.trim_end();
                let ts = format!("{trimmed_tag:<tag_col_w$} ");
                prefix_w += Span::raw(ts.as_str()).width();
                let tag_style = if is_sel || trimmed_tag == "ASK" {
                    Style::default()
                        .fg(t.accent)
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(t.fg_dim).bg(row_bg)
                };
                l1.push(Span::styled(ts, tag_style));
            }

            let right_w = Span::raw(card.right_meta.as_str()).width();
            let right_reserve = if right_w > 0 { right_w + 2 } else { 0 };
            let title_budget = content_w.saturating_sub(prefix_w + right_reserve).max(4);
            let title_str = truncate_line(&card.title, title_budget);
            let title_w = Span::raw(title_str.as_str()).width();
            let title_style = if is_sel {
                Style::default()
                    .fg(t.fg_bright)
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t.fg).bg(row_bg)
            };
            l1.push(Span::styled(title_str, title_style));

            let fill_1 = content_w.saturating_sub(prefix_w + title_w + right_w);
            if fill_1 > 0 {
                l1.push(Span::styled(
                    " ".repeat(fill_1),
                    Style::default().bg(row_bg),
                ));
            }
            if right_w > 0 {
                let r_col = if is_sel {
                    card.right_color.unwrap_or(t.fg)
                } else {
                    muted_meta
                };
                l1.push(Span::styled(
                    card.right_meta.clone(),
                    Style::default().fg(r_col).bg(row_bg),
                ));
            }
            l1.push(Span::styled(" ", Style::default().bg(row_bg)));
            l1.push(Span::styled(
                " ".repeat(outer_r),
                Style::default().bg(pane_bg),
            ));

            let sub_indent = if content_w >= prefix_w + 16 {
                prefix_w
            } else {
                0
            };
            let sub_budget = content_w.saturating_sub(sub_indent);
            let wrapped_subs = wrap_subtitle_spans(
                &card.subtitle,
                sub_budget,
                max_sub_lines,
                t,
                row_bg,
                is_sel,
            );

            let sel_pad_v = is_sel && avail_rows >= 10;
            let mut card_lines =
                Vec::with_capacity(1 + wrapped_subs.len() + usize::from(sel_pad_v) * 2);
            let make_pad_row = || -> Line<'static> {
                Line::from(vec![
                    Span::styled(" ".repeat(outer_l), Style::default().bg(pane_bg)),
                    rail_span.clone(),
                    Span::styled(" ".repeat(content_w + 1), Style::default().bg(row_bg)),
                    Span::styled(" ".repeat(outer_r), Style::default().bg(pane_bg)),
                ])
            };
            if sel_pad_v {
                card_lines.push(make_pad_row());
            }
            card_lines.push(Line::from(l1));
            for (sub_spans, sub_used) in wrapped_subs {
                let mut l2: Vec<Span<'static>> = Vec::with_capacity(10);
                l2.push(Span::styled(
                    " ".repeat(outer_l),
                    Style::default().bg(pane_bg),
                ));
                l2.push(rail_span.clone());
                if sub_indent > 0 {
                    l2.push(Span::styled(
                        " ".repeat(sub_indent),
                        Style::default().bg(row_bg),
                    ));
                }
                l2.extend(sub_spans);
                let fill_2 = content_w.saturating_sub(sub_indent + sub_used) + 1;
                l2.push(Span::styled(
                    " ".repeat(fill_2),
                    Style::default().bg(row_bg),
                ));
                l2.push(Span::styled(
                    " ".repeat(outer_r),
                    Style::default().bg(pane_bg),
                ));
                card_lines.push(Line::from(l2));
            }
            if sel_pad_v {
                card_lines.push(make_pad_row());
            }
            BuiltCard { lines: card_lines }
        })
        .collect();

    // Dynamic scroll window: keep `clamped_sel` completely in view plus 1 peeking card below.
    let height_sum = |from: usize, to_incl: usize| -> usize {
        let mut h = 0usize;
        for (offset, card) in built_cards[from..=to_incl].iter().enumerate() {
            if offset > 0 && use_spacer {
                h += 1;
            }
            h += card.lines.len();
        }
        h
    };
    let mut start_idx = 0usize;
    if !built_cards.is_empty() {
        while start_idx < clamped_sel && height_sum(start_idx, clamped_sel) > avail_rows {
            start_idx += 1;
        }
        if clamped_sel + 1 < built_cards.len() {
            while start_idx < clamped_sel
                && height_sum(start_idx, clamped_sel + 1) > avail_rows
                && height_sum(start_idx + 1, clamped_sel + 1) <= avail_rows
            {
                start_idx += 1;
            }
        }
    }

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(area.height as usize);
    for _ in 0..top_pad {
        lines.push(Line::styled(
            " ".repeat(area.width as usize),
            Style::default().bg(pane_bg),
        ));
    }

    for (vis_pos, card) in built_cards.iter().skip(start_idx).enumerate() {
        if lines.len() + card.lines.len() > area.height as usize {
            if vis_pos == 0 {
                // Guarantee at least partial render on ultra-short terminals.
                let take_n = (area.height as usize).saturating_sub(lines.len());
                lines.extend(card.lines.iter().take(take_n).cloned());
            }
            break;
        }
        if vis_pos > 0 && use_spacer {
            if lines.len() + 1 + card.lines.len() > area.height as usize {
                break;
            }
            lines.push(Line::styled(
                " ".repeat(area.width as usize),
                Style::default().bg(pane_bg),
            ));
        }
        lines.extend(card.lines.iter().cloned());
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(pane_bg)),
        area,
    );
}

pub(super) fn draw_compact_nav_list(
    frame: &mut Frame<'_>,
    area: Rect,
    rows_data: &[CompactNavRow],
    selected_idx: usize,
    t: &ThemePalette,
    pane_bg: ratatui::style::Color,
) {
    if area.height == 0 || area.width < 10 {
        return;
    }
    let outer_l = 3usize;
    let outer_r = 2usize;
    let card_w = (area.width as usize)
        .saturating_sub(outer_l + outer_r)
        .max(8);
    let content_w = card_w.saturating_sub(3);

    let max_rows = area.height as usize;
    let clamped_sel = selected_idx.min(rows_data.len().saturating_sub(1));
    let start_idx = if rows_data.len() <= max_rows || clamped_sel < max_rows.saturating_sub(1) {
        0
    } else {
        (clamped_sel + 2)
            .saturating_sub(max_rows)
            .min(rows_data.len().saturating_sub(max_rows))
    };
    let end_idx = (start_idx + max_rows).min(rows_data.len());

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(max_rows);
    let muted_meta = ThemePalette::lerp(t.fg_dim, pane_bg, 0.2);
    for (idx, row) in rows_data.iter().enumerate().take(end_idx).skip(start_idx) {
        let is_sel = idx == clamped_sel;
        let row_bg = if is_sel { t.bg_selection } else { pane_bg };

        let mut spans: Vec<Span<'static>> = Vec::with_capacity(8);
        spans.push(Span::styled(
            " ".repeat(outer_l),
            Style::default().bg(pane_bg),
        ));
        if is_sel {
            spans.push(Span::styled(
                "▎ ",
                Style::default()
                    .fg(t.accent)
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled("  ", Style::default().bg(row_bg)));
        }

        let tag_s = format!("{} ", row.tag);
        let tag_w = Span::raw(tag_s.as_str()).width();
        let tag_st = if is_sel || row.tag.trim_end() == "ASK" {
            Style::default()
                .fg(t.accent)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg_dim).bg(row_bg)
        };
        spans.push(Span::styled(tag_s, tag_st));

        let right_w = Span::raw(row.right_meta.as_str()).width();
        let right_reserve = if right_w > 0 { right_w + 2 } else { 0 };
        let title_budget = content_w.saturating_sub(tag_w + right_reserve).max(4);
        let title_str = truncate_line(&row.title, title_budget);
        let title_w = Span::raw(title_str.as_str()).width();
        let title_st = if is_sel {
            Style::default()
                .fg(t.fg_bright)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg).bg(row_bg)
        };
        spans.push(Span::styled(title_str, title_st));

        let fill = content_w.saturating_sub(tag_w + title_w + right_w);
        if fill > 0 {
            spans.push(Span::styled(" ".repeat(fill), Style::default().bg(row_bg)));
        }
        if right_w > 0 {
            let r_col = if is_sel { t.fg } else { muted_meta };
            spans.push(Span::styled(
                row.right_meta.clone(),
                Style::default().fg(r_col).bg(row_bg),
            ));
        }
        spans.push(Span::styled(" ", Style::default().bg(row_bg)));
        spans.push(Span::styled(
            " ".repeat(outer_r),
            Style::default().bg(pane_bg),
        ));
        lines.push(Line::from(spans));
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(pane_bg)),
        area,
    );
}

pub(super) fn session_channel_and_title(
    th: &omafind_core::agent::PersistedChatThread,
    t: &ThemePalette,
) -> (&'static str, ratatui::style::Color, String) {
    let raw = th.title.trim();
    let is_wa = th.id.starts_with("wa-") || raw.starts_with("[WA]");
    let cleaned = raw
        .strip_prefix("[WA]")
        .map(str::trim_start)
        .unwrap_or(raw);
    let title = if cleaned.is_empty() {
        "Untitled conversation".to_string()
    } else {
        cleaned.to_string()
    };
    if is_wa {
        ("WA  ", t.green, title)
    } else {
        ("CHAT", t.accent, title)
    }
}
