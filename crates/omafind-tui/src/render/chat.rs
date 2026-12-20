//! Conversational chat transcript, inline image cards, DAG plan progress card, and streaming animations.

use super::helpers::{lerp_color, render_scroll_safe_sixel_slots, truncate_line, wrap_words};
use super::landing::build_welcome_lines;
use super::markdown::{render_markdown_lines, render_markdown_lines_with_mode};
use crate::state::{AppState, ChatTurn, LandingJumpAction};
use crate::theme::ThemePalette;
use omafind_core::sources::{SourceKind, SourceRef};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};
use ratatui::Frame;

pub(super) fn draw_chat_transcript(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    // Unified 3-cell horizontal + 1-row vertical inner padding so EVERY line (including wrapped
    // lines of long paragraphs) aligns cleanly to the exact same left & right typographic grid.
    let pad_x: u16 = 3;
    let inner_width = area.width.saturating_sub(pad_x * 2).max(1) as usize;
    let use_sixel =
        app.image_picker.protocol_type() != ratatui_image::picker::ProtocolType::Halfblocks;
    let font_size = app.image_picker.font_size();
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut abs_image_slots: Vec<crate::state::ChatImageSlot> = Vec::new();
    // `(absolute line index, turn index, source index)` for every rendered Sources row.
    let mut abs_source_rows: Vec<(usize, usize, usize)> = Vec::new();
    let mut abs_landing_rows: Vec<(usize, LandingJumpAction)> = Vec::new();

    if app.turns.is_empty() {
        let (welcome, welcome_hits) = build_welcome_lines(app, inner_width);
        lines.extend(welcome);
        abs_landing_rows = welcome_hits;
    } else {
        let show_tools = app.show_tool_details;
        let show_sources = app.show_sources;
        let show_hints = app.show_inline_hints;
        let source_focus = app.source_focus;
        for (idx, turn) in app.turns.iter().enumerate() {
            if idx > 0 {
                lines.push(Line::raw(""));
                lines.push(Line::styled(
                    "─".repeat(inner_width.min(96)),
                    Style::default().fg(t.border_muted),
                ));
                lines.push(Line::raw(""));
            }
            let turn_start_line = lines.len();
            let focused_src = source_focus.filter(|(ti, _)| *ti == idx).map(|(_, si)| si);
            if !turn.streaming {
                let cached = turn.rendered_cache.borrow();
                if let Some(ref c) = *cached {
                    if c.width == inner_width
                        && c.show_tools == show_tools
                        && c.show_sources == show_sources
                        && c.show_hints == show_hints
                        && c.use_sixel == use_sixel
                        && c.focused_src == focused_src
                    {
                        lines.extend(c.lines.iter().cloned());
                        for slot in &c.image_slots {
                            let mut abs = slot.clone();
                            abs.rel_line_idx += turn_start_line;
                            abs_image_slots.push(abs);
                        }
                        for &(rel, si) in &c.source_rows {
                            abs_source_rows.push((turn_start_line + rel, idx, si));
                        }
                        continue;
                    }
                }
                drop(cached);
                let mut turn_lines: Vec<Line<'static>> = Vec::new();
                let mut turn_slots: Vec<crate::state::ChatImageSlot> = Vec::new();
                let mut turn_src_rows: Vec<(usize, usize)> = Vec::new();
                append_turn_lines(
                    &mut turn_lines,
                    &mut turn_slots,
                    turn,
                    &t,
                    inner_width,
                    show_tools,
                    show_sources,
                    show_hints,
                    use_sixel,
                    font_size,
                    focused_src,
                    &mut turn_src_rows,
                );
                lines.extend(turn_lines.iter().cloned());
                for slot in &turn_slots {
                    let mut abs = slot.clone();
                    abs.rel_line_idx += turn_start_line;
                    abs_image_slots.push(abs);
                }
                for &(rel, si) in &turn_src_rows {
                    abs_source_rows.push((turn_start_line + rel, idx, si));
                }
                *turn.rendered_cache.borrow_mut() = Some(crate::state::RenderedTurnCache {
                    width: inner_width,
                    show_tools,
                    show_sources,
                    show_hints,
                    use_sixel,
                    focused_src,
                    lines: turn_lines,
                    image_slots: turn_slots,
                    source_rows: turn_src_rows,
                });
            } else {
                let mut turn_slots: Vec<crate::state::ChatImageSlot> = Vec::new();
                let mut turn_src_rows: Vec<(usize, usize)> = Vec::new();
                append_turn_lines(
                    &mut lines,
                    &mut turn_slots,
                    turn,
                    &t,
                    inner_width,
                    show_tools,
                    show_sources,
                    show_hints,
                    use_sixel,
                    font_size,
                    focused_src,
                    &mut turn_src_rows,
                );
                // Streaming turns append directly into `lines` (indices already absolute).
                abs_image_slots.extend(turn_slots);
                for (rel, si) in turn_src_rows {
                    abs_source_rows.push((rel, idx, si));
                }
            }
        }
        lines.push(Line::raw(""));
    }

    let line_visual_rows = |l: &Line<'_>| -> usize {
        let w = l.width();
        if w == 0 {
            1
        } else {
            w.div_ceil(inner_width)
        }
    };
    let wrapped_total: usize = lines.iter().map(line_visual_rows).sum();
    let visible_height = area.height.saturating_sub(2).max(1) as usize;
    let max_scroll = wrapped_total
        .saturating_sub(visible_height)
        .min(u16::MAX as usize) as u16;
    app.chat_max_scroll = max_scroll;
    let scroll_y = if app.turns.is_empty() {
        // Keep the Landing screen anchored at the top (`INDEX -> RECENT -> JUMP`) rather
        // than auto-scrolling `INDEX` out of view on compact terminals.
        app.chat_scroll = 0;
        0
    } else if app.chat_auto_scroll {
        app.chat_scroll = max_scroll;
        max_scroll
    } else {
        app.chat_scroll = app.chat_scroll.min(max_scroll);
        app.chat_scroll
    };

    // Map Sources rows to wrapped Y offsets, keep the focused row in view, and publish screen
    // click targets for the mouse handler.
    let src_wrapped_ys: Vec<(usize, usize, usize)> = abs_source_rows
        .iter()
        .map(|&(abs, ti, si)| {
            let prefix_end = abs.min(lines.len());
            (lines[..prefix_end].iter().map(line_visual_rows).sum(), ti, si)
        })
        .collect();
    let mut scroll_y = scroll_y;
    if app.source_scroll_pending {
        app.source_scroll_pending = false;
        if let Some((fti, fsi)) = app.source_focus {
            if let Some(&(y, _, _)) = src_wrapped_ys.iter().find(|&&(_, ti, si)| ti == fti && si == fsi) {
                let top = scroll_y as usize;
                if y < top || y >= top + visible_height {
                    let target = y.saturating_sub(visible_height / 2).min(max_scroll as usize) as u16;
                    app.chat_auto_scroll = target >= max_scroll;
                    app.chat_scroll = target;
                    scroll_y = target;
                }
            }
        }
    }
    let content_top = area.y.saturating_add(1);
    app.source_hitboxes = src_wrapped_ys
        .iter()
        .filter_map(|&(y, ti, si)| {
            let top = scroll_y as usize;
            (y >= top && y < top + visible_height)
                .then(|| (content_top.saturating_add((y - top) as u16), ti, si))
        })
        .collect();
    app.landing_hitboxes = abs_landing_rows
        .iter()
        .filter_map(|&(abs, action)| {
            let prefix_end = abs.min(lines.len());
            let y: usize = lines[..prefix_end].iter().map(line_visual_rows).sum();
            let top = scroll_y as usize;
            (y >= top && y < top + visible_height)
                .then(|| (content_top.saturating_add((y - top) as u16), action))
        })
        .collect();

    // Pre-compute visual Y coordinates for any native Sixel image slots before moving `lines`.
    let slot_wrapped_ys: Vec<usize> = abs_image_slots
        .iter()
        .map(|slot| {
            let prefix_end = slot.rel_line_idx.min(lines.len());
            lines[..prefix_end].iter().map(line_visual_rows).sum()
        })
        .collect();

    let block = Block::default().padding(Padding::new(pad_x, pad_x, 1, 1));
    let para = Paragraph::new(lines)
        .block(block)
        .style(Style::default().fg(t.fg))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, area);

    render_scroll_safe_sixel_slots(
        frame,
        app,
        area,
        pad_x,
        1,
        scroll_y,
        visible_height,
        slot_wrapped_ys,
        abs_image_slots,
        use_sixel,
    );
}

#[allow(clippy::too_many_arguments)]
fn append_turn_image_cards(
    out: &mut Vec<Line<'static>>,
    slots: &mut Vec<crate::state::ChatImageSlot>,
    images: &[crate::state::ChatTurnImage],
    t: &ThemePalette,
    width: usize,
    use_sixel: bool,
    font_size: (u16, u16),
) {
    let loaded_imgs: Vec<&crate::state::ChatTurnImage> =
        images.iter().filter(|img| img.loaded.is_some()).collect();
    let any_loaded = !loaded_imgs.is_empty();

    // Single composited native Sixel / Kitty horizontal contact sheet (up to 4 crisp images in
    // one uniform row, exact multiple-of-6 pixel height, 1px borders, aligned captions below).
    if use_sixel && any_loaded {
        let loaded_refs: Vec<&crate::img_render::LoadedImage> = loaded_imgs
            .iter()
            .filter_map(|i| i.loaded.as_ref())
            .take(4)
            .collect();
        let gallery_max_cols = width.saturating_sub(2).max(16);
        if let Some(gallery) =
            crate::img_render::compose_gallery_strip(&loaded_refs, gallery_max_cols, 10, font_size, t)
        {
            let rel_line_idx = out.len();
            let cache_key = format!(
                "strip:{}:{}x{}:{}",
                width,
                gallery.image.width(),
                gallery.image.height(),
                loaded_imgs
                    .iter()
                    .take(4)
                    .map(|i| i.source.as_str())
                    .collect::<Vec<_>>()
                    .join("|")
            );
            for _ in 0..gallery.rows {
                out.push(Line::from(vec![Span::styled(
                    "▎ ",
                    Style::default().fg(t.magenta),
                )]));
            }
            // One clean breathing row below the Sixel band so captions never touch pixel bottom.
            out.push(Line::from(vec![Span::styled(
                "▎ ",
                Style::default().fg(t.border_muted),
            )]));

            // Pixel-aligned caption row directly underneath each tile's exact column start.
            let mut caption_spans: Vec<Span<'static>> = vec![Span::styled(
                "▎ ",
                Style::default().fg(t.border_muted),
            )];
            let mut cursor_col: usize = 0;
            for (idx, &(start_col, tile_w)) in gallery.tile_col_ranges.iter().enumerate() {
                let target_col = start_col as usize;
                if target_col > cursor_col {
                    caption_spans.push(Span::raw(" ".repeat(target_col - cursor_col)));
                    cursor_col = target_col;
                }
                let raw_cap = loaded_imgs
                    .get(idx)
                    .map(|i| i.caption.as_str())
                    .unwrap_or("image");
                let cap_budget = (tile_w as usize).saturating_sub(4).max(6);
                let label = format!("{}· {}", idx + 1, truncate_line(raw_cap, cap_budget));
                let lw = Span::raw(&label).width();
                caption_spans.push(Span::styled(label, Style::default().fg(t.fg_dim)));
                cursor_col += lw;
            }
            out.push(Line::from(caption_spans));

            slots.push(crate::state::ChatImageSlot {
                cache_key,
                image: gallery.image,
                rel_line_idx,
                col_offset: 2,
                slot_cols: gallery.cols,
                slot_rows: gallery.rows,
            });

            let pending_n = images
                .iter()
                .filter(|img| img.loaded.is_none() && img.error.is_none())
                .count();
            if pending_n > 0 {
                out.push(Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(t.border_muted)),
                    Span::styled(
                        format!("Loading {pending_n} more image(s)…"),
                        Style::default().fg(t.fg_dim),
                    ),
                ]));
            }
            out.push(Line::raw(""));
            return;
        }
    }

    // Half-block fallback (headless tests & non-Sixel terminals) + initial loading state.
    let mut rendered_any = false;
    for img in images {
        if img.loaded.is_none() && img.error.is_some() && img.is_remote && any_loaded {
            continue;
        }
        if rendered_any {
            out.push(Line::raw(""));
        }
        if let Some(ref loaded) = img.loaded {
            let detail = format!(
                "{}x{} · {} · {}",
                loaded.orig_width,
                loaded.orig_height,
                loaded.format_label,
                crate::img_render::format_human_bytes(loaded.size_bytes)
            );
            let card_lines = crate::img_render::render_inline_halfblock_card(
                &loaded.image,
                &img.caption,
                &detail,
                width,
                11,
                t,
            );
            out.extend(card_lines);
            rendered_any = true;
        } else if let Some(ref err) = img.error {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.border_muted)),
                Span::styled("IMG ", Style::default().fg(t.magenta)),
                Span::styled(img.caption.clone(), Style::default().fg(t.fg_dim)),
                Span::styled(format!(" · {err}"), Style::default().fg(t.red)),
            ]));
            rendered_any = true;
        } else {
            let kind = if img.is_remote { "fetching…" } else { "loading…" };
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.magenta)),
                Span::styled("IMG ", Style::default().fg(t.magenta)),
                Span::styled(img.caption.clone(), Style::default().fg(t.fg)),
                Span::styled(format!(" · {kind}"), Style::default().fg(t.fg_dim)),
            ]));
            rendered_any = true;
        }
    }
    if rendered_any {
        out.push(Line::raw(""));
    }
}

#[allow(clippy::too_many_arguments)]
fn append_turn_lines(
    out: &mut Vec<Line<'static>>,
    slots: &mut Vec<crate::state::ChatImageSlot>,
    turn: &ChatTurn,
    t: &ThemePalette,
    width: usize,
    show_tool_details: bool,
    show_sources: bool,
    show_hints: bool,
    use_sixel: bool,
    font_size: (u16, u16),
    focused_src: Option<usize>,
    source_rows: &mut Vec<(usize, usize)>,
) {
    if turn.is_system_note {
        out.push(Line::from(vec![Span::styled(
            format!("● {}", turn.query),
            Style::default()
                .fg(t.magenta)
                .add_modifier(Modifier::BOLD),
        )]));
        out.push(Line::raw(""));
        append_turn_image_cards(out, slots, &turn.images, t, width, use_sixel, font_size);
        render_markdown_lines(out, &turn.answer, t, width);
        return;
    }

    // Clean, borderless typographic user prompt with hanging indent (zero clunky background box).
    let max_text_w = width.saturating_sub(4).max(16);
    let wrapped_q = wrap_words(&turn.query, max_text_w);
    for (idx, q_line) in wrapped_q.iter().enumerate() {
        let prefix_span = if idx == 0 {
            Span::styled(
                "❯  ",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("   ")
        };
        out.push(Line::from(vec![
            prefix_span,
            Span::styled(
                q_line.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    // Live step visualization while running, or expanded on demand (`Ctrl+T`).
    // When a structured Plan Card is present (`turn.plan.is_some()`), it owns all step
    // visualization and `Ctrl+T` inspection so raw `tool_steps` never duplicate above it!
    let plan_has_running = turn.plan.as_ref().is_some_and(|p| {
        p.compiling
            || p.steps
                .iter()
                .any(|s| s.status == omafind_core::agent::PlanStepStatus::Running)
            || p.synth_status == omafind_core::agent::PlanStepStatus::Running
    });
    let has_running_step =
        turn.tool_steps.iter().any(|s| s.summary.is_none()) || plan_has_running;
    let show_steps = turn.plan.is_none()
        && !turn.tool_steps.is_empty()
        && (turn.streaming || show_tool_details);
    if show_steps {
        out.push(Line::raw(""));
        for step in &turn.tool_steps {
            let mut spans = vec![Span::raw(" ")];
            let (done_verb, run_verb) = human_tool_label(&step.tool);
            match (&step.summary, step.elapsed_ms) {
                (Some(sum), Some(ms)) => {
                    let (icon, icon_col) = if step.ok {
                        ("✓ ", t.green)
                    } else {
                        ("✗ ", t.red)
                    };
                    spans.push(Span::styled(icon, Style::default().fg(icon_col)));
                    spans.push(Span::styled(done_verb, Style::default().fg(t.fg_dim)));
                    spans.push(Span::styled(
                        format!("  {sum}"),
                        Style::default().fg(if step.ok { t.fg } else { t.red }),
                    ));
                    if ms > 0 {
                        spans.push(Span::styled(
                            format!("  {ms}ms"),
                            Style::default().fg(t.border_muted),
                        ));
                    }
                }
                _ => {
                    spans.extend(flat_braille_lattice_spans(turn.started_at, 3, t));
                    spans.push(Span::raw("  "));
                    spans.extend(shimmer_text_spans(run_verb, turn.started_at, t));
                    if !step.arg.is_empty() {
                        let arg_trim = truncate_line(&step.arg, width.saturating_sub(36).max(14));
                        spans.push(Span::styled(
                            format!("  {arg_trim}"),
                            Style::default().fg(t.fg_dim),
                        ));
                    }
                    spans.push(Span::styled(
                        format!("  {}", format_elapsed_live(turn.started_at)),
                        Style::default().fg(t.border_muted),
                    ));
                }
            }
            out.push(Line::from(spans));
        }
    }

    // Live architectural DAG Execution Plan visualizer (expanded while running or on Ctrl+T;
    // collapses cleanly to a single crisp summary bar once completed).
    if let Some(ref plan) = turn.plan {
        render_plan_progress_card(
            out,
            plan,
            turn.streaming,
            show_tool_details,
            show_hints,
            turn.started_at,
            t,
            width,
        );
    }

    out.push(Line::raw(""));

    // Render crisp inline image gallery ABOVE the assistant's text caption so visual answers
    // lead cleanly rather than appearing buried inside the sources section.
    if !turn.images.is_empty() {
        append_turn_image_cards(out, slots, &turn.images, t, width, use_sixel, font_size);
    }

    let vis_answer = turn.visible_answer();
    if let Some(ref err) = turn.error {
        for l in err.lines() {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.red)),
                Span::styled(l.to_string(), Style::default().fg(t.red)),
            ]));
        }
    } else if turn.streaming && vis_answer.trim().is_empty() {
        if !has_running_step {
            let label = if turn.model_label.is_empty() {
                "Thinking".to_string()
            } else {
                format!("Synthesizing · {}", turn.model_label)
            };
            let mut spans = vec![Span::raw(" ")];
            spans.extend(flat_braille_lattice_spans(turn.started_at, 3, t));
            spans.push(Span::raw("  "));
            spans.extend(shimmer_text_spans(&label, turn.started_at, t));
            let elapsed_lbl = if show_hints {
                format!("  {}  ·  Esc cancel", format_elapsed_live(turn.started_at))
            } else {
                format!("  {}", format_elapsed_live(turn.started_at))
            };
            spans.push(Span::styled(elapsed_lbl, Style::default().fg(t.fg_dim)));
            out.push(Line::from(spans));
        }
    } else if !vis_answer.trim().is_empty() {
        let start_len = out.len();
        let lookahead_tail = if turn.streaming && vis_answer.len() < turn.answer.len() {
            let in_word = vis_answer
                .chars()
                .next_back()
                .is_some_and(|c| !c.is_whitespace());
            if in_word {
                turn.answer[vis_answer.len()..]
                    .chars()
                    .take_while(|c| !c.is_whitespace())
                    .count()
            } else {
                0
            }
        } else {
            0
        };
        let tail_reserve = lookahead_tail;
        render_markdown_lines_with_mode(out, vis_answer, t, width, turn.streaming, tail_reserve);
        if turn.streaming && !turn.is_system_note && out.len() > start_len {
            if let Some(last_line) = out[start_len..].iter_mut().rfind(|l| l.width() > 0) {
                if last_line.width() < width {
                    last_line
                        .spans
                        .push(Span::styled("▍", Style::default().fg(t.accent)));
                }
            }
        }
    }

    // Structured inline Draft Card (Email or WhatsApp).
    if let Some(ref draft) = turn.created_draft {
        let is_wa = draft.connector == "whatsapp";
        let is_editable = matches!(draft.status.as_str(), "pending" | "awaiting_ui");
        let rail_col = if draft.status == "discarded" {
            t.border_muted
        } else if is_wa {
            t.green
        } else {
            t.yellow
        };
        let title = match (is_wa, draft.status.as_str()) {
            (true, "sent") => "WhatsApp Message Sent",
            (false, "sent") => "Email Sent",
            (_, "discarded") => "Draft Discarded",
            (true, _) => "WhatsApp Draft Ready",
            (false, _) => "Email Draft Ready",
        };
        out.push(Line::raw(""));
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(rail_col)),
            Span::styled(
                title,
                Style::default()
                    .fg(rail_col)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  ·  {}", draft.draft_id),
                Style::default().fg(t.fg_dim),
            ),
        ]));
        if is_wa {
            let chat_name = draft.display_title();
            let jid = draft.to.join(", ");
            let mut chat_spans = vec![
                Span::styled("▎ ", Style::default().fg(rail_col)),
                Span::styled("Chat     ", Style::default().fg(t.fg_dim)),
                Span::styled(
                    chat_name.clone(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
            ];
            if !jid.is_empty() && jid != chat_name {
                chat_spans.push(Span::styled(
                    format!("  ({jid})"),
                    Style::default().fg(t.fg_dim),
                ));
            }
            out.push(Line::from(chat_spans));
        } else {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(rail_col)),
                Span::styled("To       ", Style::default().fg(t.fg_dim)),
                Span::styled(draft.to.join(", "), Style::default().fg(t.fg_bright)),
            ]));
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(rail_col)),
                Span::styled("Subject  ", Style::default().fg(t.fg_dim)),
                Span::styled(
                    draft.display_title(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        out.push(Line::from(vec![Span::styled(
            "▎ ",
            Style::default().fg(t.border_muted),
        )]));
        for line in draft.body.lines() {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.border_muted)),
                Span::styled(line.to_string(), Style::default().fg(t.fg)),
            ]));
        }
        if is_editable && show_hints {
            out.push(Line::from(vec![Span::styled(
                "▎ ",
                Style::default().fg(t.border_muted),
            )]));
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(rail_col)),
                Span::styled(
                    "Alt+S send  ·  Ctrl+E edit  ·  Ctrl+X discard  ·  /drafts",
                    Style::default().fg(t.accent),
                ),
            ]));
        }
    }

    // Actionable Sources drawer (collapsed by default; `Ctrl+S` opens & focuses it).
    // Deliberately quieter than the answer text: dim titles, muted metadata, and an accent only
    // on the keyboard-focused row, which also shows what `Enter` will do.
    let entries = turn.source_entries();
    let total_sources = entries.len();
    if show_sources && (!turn.streaming || !turn.answer.is_empty()) && total_sources > 0 {
        let local_n = entries.iter().filter(|e| e.kind != SourceKind::Web).count();
        let web_n = total_sources - local_n;
        let mut hdr_parts = Vec::new();
        if local_n > 0 {
            hdr_parts.push(format!("{local_n} local"));
        }
        if web_n > 0 {
            hdr_parts.push(format!("{web_n} web"));
        }
        out.push(Line::raw(""));
        let mut src_hdr = vec![
            Span::styled("SOURCES  ", Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD)),
            Span::styled(hdr_parts.join(" · "), Style::default().fg(t.border_muted)),
        ];
        if show_hints {
            let hint = if focused_src.is_some() {
                "   ↑↓ select · Enter open · o external · y copy · Esc done"
            } else {
                "   Ctrl+S select"
            };
            src_hdr.push(Span::styled(hint, Style::default().fg(t.border_muted)));
        }
        out.push(Line::from(src_hdr));
        for (idx, src) in entries.iter().enumerate() {
            let focused = focused_src == Some(idx);
            let cited = turn.answer_cites(&src.cite);
            let row_bg = if focused { Some(t.bg_selection) } else { None };
            let style = |fg: ratatui::style::Color| {
                let st = Style::default().fg(fg);
                match row_bg {
                    Some(bg) => st.bg(bg),
                    None => st,
                }
            };
            let action = source_action_hint(src);
            let show_action = focused && show_hints;
            let action_w = if show_action { action.chars().count() + 3 } else { 0 };
            let sub_w = if src.subtitle.is_empty() {
                0
            } else {
                src.subtitle.chars().count().min(28) + 3
            };
            // `› M1  MAIL  ` prefix is 12 cells wide.
            let title_w = width.saturating_sub(12 + sub_w + action_w).max(12);
            let title_fg = if focused {
                t.fg_bright
            } else if cited {
                t.fg_dim
            } else {
                t.border_muted
            };
            let mut spans = vec![
                Span::styled(
                    if focused { "› " } else { "  " },
                    style(t.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{:<4}", src.cite),
                    style(if focused || cited { t.fg_dim } else { t.border_muted }),
                ),
                Span::styled(format!("{:<6}", src.kind.tag()), style(t.border_muted)),
                Span::styled(truncate_line(&src.title, title_w), style(title_fg)),
            ];
            if !src.subtitle.is_empty() {
                spans.push(Span::styled(
                    format!(" · {}", truncate_line(&src.subtitle, 28)),
                    style(t.border_muted),
                ));
            }
            if focused {
                if show_action {
                    spans.push(Span::styled(format!("   {action}"), style(t.accent)));
                }
                let used: usize = spans.iter().map(|s| s.content.chars().count()).sum();
                if used < width {
                    spans.push(Span::styled(" ".repeat(width - used), style(t.fg_dim)));
                }
            }
            source_rows.push((out.len(), idx));
            out.push(Line::from(spans));
        }
    }

    // Quiet single-line metadata footer below the answer: route, step count, elapsed time, and
    // collapsed `▸ N sources` toggle (no clichéd sparkle glyphs or rainbow tag noise).
    if !turn.streaming || !vis_answer.trim().is_empty() {
        let mut meta: Vec<Span<'static>> = Vec::new();
        let route_tag = turn
            .route_label
            .split(" · ")
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        if !route_tag.is_empty() {
            meta.push(Span::styled(route_tag, Style::default().fg(t.fg_dim)));
        }
        let sep = |meta: &mut Vec<Span<'_>>| {
            if !meta.is_empty() {
                meta.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            }
        };
        if turn.plan.is_none() && !turn.tool_steps.is_empty() && !turn.streaming {
            let n = turn.tool_steps.len();
            sep(&mut meta);
            meta.push(Span::styled(
                format!("{n} step{}", if n == 1 { "" } else { "s" }),
                Style::default().fg(t.fg_dim),
            ));
        }
        if let Some(ms) = turn.elapsed_ms {
            let label = if ms >= 1000 {
                format!("{:.1}s", ms as f64 / 1000.0)
            } else {
                format!("{ms}ms")
            };
            sep(&mut meta);
            meta.push(Span::styled(label, Style::default().fg(t.fg_dim)));
        } else if turn.streaming && turn.plan.is_none() {
            sep(&mut meta);
            meta.extend(flat_braille_lattice_spans(turn.started_at, 2, t));
            meta.push(Span::styled(
                format!(" {}", format_elapsed_live(turn.started_at)),
                Style::default().fg(t.fg_dim),
            ));
        }
        if !turn.streaming && total_sources > 0 {
            meta.push(Span::raw("  "));
            let arrow = if show_sources { "▾" } else { "▸" };
            let src_label = if show_hints {
                format!(
                    " {arrow} {total_sources} source{} · Ctrl+S ",
                    if total_sources == 1 { "" } else { "s" }
                )
            } else {
                format!(
                    " {arrow} {total_sources} source{} ",
                    if total_sources == 1 { "" } else { "s" }
                )
            };
            meta.push(Span::styled(
                src_label,
                Style::default()
                    .fg(if show_sources { t.accent } else { t.fg_dim })
                    .bg(t.bg_surface),
            ));
        }
        if show_hints && !turn.streaming && turn.plan.is_none() && !turn.tool_steps.is_empty() {
            let hint = if show_tool_details {
                "  ·  Ctrl+T hide trace"
            } else {
                "  ·  Ctrl+T trace"
            };
            meta.push(Span::styled(hint, Style::default().fg(t.border_muted)));
        }
        out.push(Line::raw(""));
        out.push(Line::from(meta));
    }
}

/// Appends a compact orange `↻ fallback` chip when the secondary cloud planner produced this
/// plan, e.g. `Plan · opus-low  ·  ↻ fallback` (the reason stays in the audit log).
fn push_plan_fallback_chip(
    spans: &mut Vec<Span<'_>>,
    plan: &omafind_core::agent::PlanSnapshot,
    t: &ThemePalette,
) {
    if plan.fallback_note.as_deref().is_none_or(str::is_empty) {
        return;
    }
    spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
    spans.push(Span::styled(
        "↻ fallback",
        Style::default().fg(t.orange).add_modifier(Modifier::BOLD),
    ));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_plan_progress_card(
    out: &mut Vec<Line<'_>>,
    plan: &omafind_core::agent::PlanSnapshot,
    streaming: bool,
    expanded: bool,
    show_hints: bool,
    started_at: Option<std::time::Instant>,
    t: &ThemePalette,
    width: usize,
) {
    use omafind_core::agent::PlanStepStatus;

    // Stale provisional card (planning started but no DAG ever arrived, e.g. older saved chats):
    // render nothing rather than a misleading `Plan · <model>` header with no steps.
    if !plan.compiling && plan.steps.is_empty() && plan.intent_label.is_empty() {
        return;
    }

    out.push(Line::raw(""));

    // Phase 0 (`t = 0ms`): Live zero-PII compilation card rendered immediately before DAG arrives.
    if plan.compiling {
        let mut header = vec![
            Span::styled("▎ ", Style::default().fg(t.accent)),
            Span::styled(
                format!("Plan · {}", plan.planner_label),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        push_plan_fallback_chip(&mut header, plan, t);
        if plan.zero_pii {
            header.push(Span::styled("  ·  zero-PII", Style::default().fg(t.green)));
        }
        header.push(Span::raw("   "));
        header.push(Span::styled("━", Style::default().fg(t.accent)));
        header.push(Span::styled("───────", Style::default().fg(t.border_muted)));
        header.push(Span::styled("  compiling", Style::default().fg(t.fg_dim)));
        out.push(Line::from(header));

        let mut row = vec![Span::styled("▎  └─ ", Style::default().fg(t.border_muted))];
        row.extend(flat_braille_lattice_spans(started_at, 2, t));
        row.push(Span::raw("  "));
        row.extend(shimmer_text_spans(
            "Pseudonymizing entities & compiling execution DAG",
            started_at,
            t,
        ));
        let comp_lbl = if show_hints {
            format!("  {}  ·  Esc cancel", format_elapsed_live(started_at))
        } else {
            format!("  {}", format_elapsed_live(started_at))
        };
        row.push(Span::styled(comp_lbl, Style::default().fg(t.border_muted)));
        out.push(Line::from(row));
        return;
    }

    let total = plan.steps.len() + 1; // DAG retrieval steps + final local Qwen synthesis
    let done_dag = plan
        .steps
        .iter()
        .filter(|s| matches!(s.status, PlanStepStatus::Completed | PlanStepStatus::Skipped))
        .count();
    let done_total = done_dag + usize::from(plan.synth_status == PlanStepStatus::Completed);
    let any_failed = plan
        .steps
        .iter()
        .any(|s| s.status == PlanStepStatus::Failed)
        || plan.synth_status == PlanStepStatus::Failed;

    let rail_col = if any_failed {
        t.red
    } else if done_total >= total && !streaming {
        t.green
    } else {
        t.accent
    };

    let compile_tag = plan
        .compile_ms
        .filter(|&m| m > 0)
        .map(|m| {
            if m >= 1000 {
                format!(" ({:.1}s plan)", m as f64 / 1000.0)
            } else {
                format!(" ({m}ms plan)")
            }
        })
        .unwrap_or_default();

    // Collapsed 1-line architectural summary once completed (expand full DAG + blueprint via Ctrl+T).
    if !streaming && !expanded {
        let mut spans = vec![
            Span::styled("▎ ", Style::default().fg(rail_col)),
            Span::styled(
                format!("Plan · {}", plan.planner_label),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        push_plan_fallback_chip(&mut spans, plan, t);
        if plan.zero_pii {
            spans.push(Span::styled("  ·  zero-PII", Style::default().fg(t.green)));
        }
        spans.push(Span::styled(
            format!("  ·  ✓ {done_total}/{total} steps{compile_tag}"),
            Style::default().fg(t.fg_dim),
        ));
        if show_hints {
            spans.push(Span::styled(
                "  ·  Ctrl+T inspect",
                Style::default().fg(t.border_muted),
            ));
        }
        out.push(Line::from(spans));
        return;
    }

    // Compact flat 8-segment progress bar (`━━━━────`).
    let bar_len = 8usize;
    let filled = ((done_total * bar_len) / total.max(1)).min(bar_len);
    let mut header = vec![
        Span::styled("▎ ", Style::default().fg(rail_col)),
        Span::styled(
            format!("Plan · {}", plan.planner_label),
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    push_plan_fallback_chip(&mut header, plan, t);
    if plan.zero_pii {
        header.push(Span::styled("  ·  zero-PII", Style::default().fg(t.green)));
    }
    if !plan.intent_label.is_empty() {
        header.push(Span::styled(
            format!("  ·  {}", plan.intent_label),
            Style::default().fg(t.cyan),
        ));
    }
    header.push(Span::raw("   "));
    if filled > 0 {
        header.push(Span::styled(
            "━".repeat(filled),
            Style::default().fg(rail_col),
        ));
    }
    if filled < bar_len {
        header.push(Span::styled(
            "─".repeat(bar_len - filled),
            Style::default().fg(t.border_muted),
        ));
    }
    header.push(Span::styled(
        format!("  {done_total}/{total}{compile_tag}"),
        Style::default().fg(t.fg_dim),
    ));
    if show_hints && !streaming && expanded {
        header.push(Span::styled(
            "  ·  Ctrl+T fold",
            Style::default().fg(t.border_muted),
        ));
    }
    out.push(Line::from(header));

    // Render each DAG step with muted tree connector (`├─`), live status icon, step ID, label, dep arrow, and metrics.
    let label_budget = width.saturating_sub(36).max(16);
    for step in &plan.steps {
        let mut row = vec![
            Span::styled("▎ ", Style::default().fg(rail_col)),
            Span::styled(" ├─ ", Style::default().fg(t.border_muted)),
        ];
        match step.status {
            PlanStepStatus::Pending => {
                row.push(Span::styled("○  ", Style::default().fg(t.border_muted)));
                row.push(Span::styled(
                    format!("{:<3}", step.id),
                    Style::default().fg(t.border_muted),
                ));
                row.push(Span::styled(
                    truncate_line(&step.label, label_budget),
                    Style::default().fg(t.fg_dim),
                ));
            }
            PlanStepStatus::Running => {
                row.extend(flat_braille_lattice_spans(started_at, 2, t));
                row.push(Span::raw(" "));
                row.push(Span::styled(
                    format!("{:<3}", step.id),
                    Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                ));
                let trimmed = truncate_line(&step.label, label_budget);
                row.extend(shimmer_text_spans(&trimmed, started_at, t));
            }
            PlanStepStatus::Completed => {
                row.push(Span::styled("✓  ", Style::default().fg(t.green)));
                row.push(Span::styled(
                    format!("{:<3}", step.id),
                    Style::default().fg(t.fg_dim),
                ));
                row.push(Span::styled(
                    truncate_line(&step.label, label_budget),
                    Style::default().fg(t.fg),
                ));
            }
            PlanStepStatus::Skipped => {
                row.push(Span::styled("–  ", Style::default().fg(t.border_muted)));
                row.push(Span::styled(
                    format!("{:<3}", step.id),
                    Style::default().fg(t.border_muted),
                ));
                row.push(Span::styled(
                    truncate_line(&step.label, label_budget),
                    Style::default().fg(t.fg_dim),
                ));
            }
            PlanStepStatus::Failed => {
                row.push(Span::styled("✗  ", Style::default().fg(t.red)));
                row.push(Span::styled(
                    format!("{:<3}", step.id),
                    Style::default().fg(t.red),
                ));
                row.push(Span::styled(
                    truncate_line(&step.label, label_budget),
                    Style::default().fg(t.red),
                ));
            }
        }
        if !step.depends_on.is_empty() {
            row.push(Span::styled(
                format!("  ← {}", step.depends_on.join(",")),
                Style::default().fg(t.border_muted),
            ));
        }
        if let Some(ref sum) = step.summary {
            row.push(Span::styled(
                format!("  ·  {sum}"),
                Style::default().fg(if step.status == PlanStepStatus::Failed {
                    t.red
                } else {
                    t.fg_dim
                }),
            ));
        }
        if let Some(ms) = step.elapsed_ms.filter(|&m| m > 0) {
            row.push(Span::styled(
                format!("  {ms}ms"),
                Style::default().fg(t.border_muted),
            ));
        }
        out.push(Line::from(row));
    }

    // Final local synthesis row (`└─`, `qwen2.5:3b` executing the blueprint on-device).
    let synth_id = format!("s{}", plan.steps.len() + 1);
    let synth_label = format!("Synthesize locally · {}", plan.synth_model);
    let has_bp_below = expanded && !plan.blueprint.is_empty();
    let branch = if has_bp_below { " ├─ " } else { " └─ " };
    let mut srow = vec![
        Span::styled("▎ ", Style::default().fg(rail_col)),
        Span::styled(branch, Style::default().fg(t.border_muted)),
    ];
    match plan.synth_status {
        PlanStepStatus::Pending => {
            srow.push(Span::styled("○  ", Style::default().fg(t.border_muted)));
            srow.push(Span::styled(
                format!("{synth_id:<3}"),
                Style::default().fg(t.border_muted),
            ));
            srow.push(Span::styled(synth_label, Style::default().fg(t.fg_dim)));
        }
        PlanStepStatus::Running => {
            srow.extend(flat_braille_lattice_spans(started_at, 2, t));
            srow.push(Span::raw(" "));
            srow.push(Span::styled(
                format!("{synth_id:<3}"),
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ));
            srow.extend(shimmer_text_spans(&synth_label, started_at, t));
            let run_lbl = if show_hints {
                format!("  {}  ·  Esc cancel", format_elapsed_live(started_at))
            } else {
                format!("  {}", format_elapsed_live(started_at))
            };
            srow.push(Span::styled(run_lbl, Style::default().fg(t.border_muted)));
        }
        PlanStepStatus::Completed => {
            srow.push(Span::styled("✓  ", Style::default().fg(t.green)));
            srow.push(Span::styled(
                format!("{synth_id:<3}"),
                Style::default().fg(t.fg_dim),
            ));
            srow.push(Span::styled(synth_label, Style::default().fg(t.fg)));
            if let Some(ms) = plan.synth_ms.filter(|&m| m > 0) {
                let dur = if ms >= 1000 {
                    format!("  {:.1}s", ms as f64 / 1000.0)
                } else {
                    format!("  {ms}ms")
                };
                srow.push(Span::styled(dur, Style::default().fg(t.border_muted)));
            }
        }
        PlanStepStatus::Skipped => {
            srow.push(Span::styled("–  ", Style::default().fg(t.border_muted)));
            srow.push(Span::styled(
                format!("{synth_id:<3}"),
                Style::default().fg(t.border_muted),
            ));
            srow.push(Span::styled(synth_label, Style::default().fg(t.fg_dim)));
        }
        PlanStepStatus::Failed => {
            srow.push(Span::styled("✗  ", Style::default().fg(t.red)));
            srow.push(Span::styled(
                format!("{synth_id:<3}"),
                Style::default().fg(t.red),
            ));
            srow.push(Span::styled(synth_label, Style::default().fg(t.red)));
        }
    }
    out.push(Line::from(srow));

    // When expanded via `Ctrl+T`, also show Gemini 4 Neon's re-hydrated synthesis blueprint.
    if has_bp_below {
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(rail_col)),
            Span::styled(" └─ ", Style::default().fg(t.border_muted)),
            Span::styled(
                "Blueprint",
                Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
            ),
        ]));
        let bp_w = width.saturating_sub(12).max(20);
        for item in plan.blueprint.iter().take(5) {
            for (w_idx, wrapped) in wrap_words(item, bp_w).into_iter().enumerate() {
                let bullet = if w_idx == 0 { "• " } else { "  " };
                out.push(Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(rail_col)),
                    Span::raw("     "),
                    Span::styled(bullet, Style::default().fg(t.border_muted)),
                    Span::styled(wrapped, Style::default().fg(t.fg_dim)),
                ]));
            }
        }
    }
}

pub(super) fn human_tool_label(tool: &str) -> (&'static str, &'static str) {
    match tool {
        "search_local" => ("Searched local index", "Searching local index"),
        "plan_dag" => ("Planned DAG", "Planning DAG (zero-PII)"),
        "plan_query" => ("Planned query", "Planning query"),
        "get_thread" => ("Read thread", "Reading thread"),
        "search_web" => ("Searched web", "Searching web"),
        "search_contacts" => ("Resolved contact", "Resolving contact"),
        "search_messages" => ("Searched messages", "Searching messages"),
        "search_documents" => ("Searched files", "Searching files"),
        "read_document" => ("Read file", "Reading file"),
        "resolve_context" => ("Resolved context", "Resolving context"),
        "create_email_draft" => ("Created email draft", "Creating email draft"),
        "create_whatsapp_draft" => ("Created WhatsApp draft", "Creating WhatsApp draft"),
        "desktop_state" => ("Inspected desktop", "Inspecting desktop"),
        "mail_triage" => ("Triaged mail", "Triaging mail"),
        "extract_chunks" => ("Extracted sections", "Extracting sections"),
        _ => ("Ran tool", "Running tool"),
    }
}

/// What `Enter` does for a source row, shown on the focused row.
fn source_action_hint(src: &SourceRef) -> &'static str {
    match src.kind {
        _ if !src.is_actionable() => "↵ search",
        SourceKind::Web => "↵ open in browser",
        SourceKind::Mail | SourceKind::Wa => "↵ open thread",
        SourceKind::Img => "↵ view image",
        SourceKind::Doc => "↵ preview",
    }
}

/// Compact 2D flat Braille sub-pixel interference lattice (`cells` chars wide = `cells*2 x 4`
/// independently modulated micro-dots with 24-bit RGB theme interpolation).
/// E.g., 3 cells pack a 6×4 flat micro-field of 24 sub-pixels into just 3 characters.
fn flat_braille_lattice_spans(
    started_at: Option<std::time::Instant>,
    cells: usize,
    t: &ThemePalette,
) -> Vec<Span<'static>> {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    flat_braille_lattice_at(secs, cells, t)
}

fn flat_braille_lattice_at(secs: f32, cells: usize, t: &ThemePalette) -> Vec<Span<'static>> {
    // Unicode Braille bit layout: [col 0..2][row 0..4]
    const DOT_BITS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];
    let n = cells.max(2);
    let mut out = Vec::with_capacity(n);

    for cell in 0..n {
        let mut mask: u8 = 0;
        let mut energy_sum = 0.0_f32;
        for (col, col_bits) in DOT_BITS.iter().enumerate() {
            let x = (cell * 2 + col) as f32;
            for (row, &bit) in col_bits.iter().enumerate() {
                let y = row as f32;
                // Dual incommensurate 2D wave interference field across the sub-pixel lattice.
                let w1 = (x * 0.92 - secs * 4.4).cos();
                let w2 = (y * 1.18 + x * 0.52 + secs * 2.85).sin();
                let v = 0.5 + 0.5 * (0.62 * w1 + 0.38 * w2);
                energy_sum += v;
                if v >= 0.54 {
                    mask |= bit;
                }
            }
        }
        // Keep at least one quiet anchor dot so no cell ever flickers completely blank.
        if mask == 0 {
            mask = DOT_BITS[0][1] | DOT_BITS[1][2];
        }
        let avg = (energy_sum / 8.0).clamp(0.0, 1.0);
        let color = if avg < 0.52 {
            lerp_color(t.border_muted, t.accent, avg / 0.52)
        } else {
            let crest = lerp_color(t.cyan, t.fg_bright, 0.45);
            lerp_color(t.accent, crest, (avg - 0.52) / 0.48)
        };
        let ch = char::from_u32(0x2800 + mask as u32).unwrap_or('⠶');
        out.push(Span::styled(ch.to_string(), Style::default().fg(color)));
    }
    out
}

/// Subtle flat luminous highlight sweeping softly across an active step label.
fn shimmer_text_spans(
    text: &str,
    started_at: Option<std::time::Instant>,
    t: &ThemePalette,
) -> Vec<Span<'static>> {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let len = chars.len() as f32;
    // Sweep smoothly across the text + a short quiet pause between passes.
    let cycle = (secs * 1.15) % 1.8;
    let center = cycle * (len + 6.0) - 3.0;
    let mut out = Vec::with_capacity(chars.len());
    for (i, ch) in chars.into_iter().enumerate() {
        let dist = (i as f32 - center).abs();
        let glow = (-dist * dist / 9.0).exp();
        let col = if glow > 0.08 {
            lerp_color(t.fg, t.fg_bright, glow)
        } else {
            t.fg
        };
        out.push(Span::styled(ch.to_string(), Style::default().fg(col)));
    }
    out
}

fn format_elapsed_live(started_at: Option<std::time::Instant>) -> String {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    format!("{secs:.1}s")
}
