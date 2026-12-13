//! Polished Claude Code / `agy`-style `ratatui` renderer with live Omarchy true-color
//! palette (`ThemePalette`), open-sided hairline chrome, auto-expanding Live Recall Drawer,
//! and structured inline Email Draft Cards.

use omafind_core::sources::{SourceKind, SourceRef};
use crate::clipboard::{is_cell_selected, ScreenSnapshot};
use crate::state::{
    AppState, ChatTurn, LandingJumpAction, LayoutRegions, MailFilterTab, PreviewContent,
    ResultItem, ScopeTab, UiMode, CONTACTS_FILTER_TABS,
};
use crate::theme::ThemePalette;
use omafind_core::util::format_unix_local;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, Padding, Paragraph, Wrap,
};
use ratatui::Frame;

pub fn draw_ui(frame: &mut Frame<'_>, app: &mut AppState) {
    let area = frame.area();
    // Paint the entire canvas with the active Omarchy background so dark/light live theme swaps
    // and non-matching terminal defaults render with zero surface seams.
    frame.render_widget(
        Block::default().style(Style::default().bg(app.theme.bg).fg(app.theme.fg)),
        area,
    );
    app.last_layout = LayoutRegions {
        full_screen: area,
        ..LayoutRegions::default()
    };
    match app.mode {
        UiMode::Chat => draw_chat_layout(frame, app, area),
        UiMode::Search => draw_search_layout(frame, app, area),
        UiMode::History => draw_history_layout(frame, app, area),
        UiMode::Audit => draw_audit_layout(frame, app, area),
        UiMode::Contacts => draw_contacts_layout(frame, app, area),
        UiMode::Protocols => draw_protocols_layout(frame, app, area),
    }

    if app.show_observability {
        draw_observability_modal(frame, app, area);
    }

    // Snapshot clean frame characters BEFORE applying selection highlight so drag/double-click
    // copy always extracts exact unstyled text from any split pane, chat turn, or modal.
    app.last_frame_snapshot = ScreenSnapshot::from_buffer(frame.buffer_mut());
    if let Some(sel) = app.selection.filter(|s| s.has_span) {
        apply_selection_highlight(frame.buffer_mut(), sel, &app.theme);
    }
}

fn apply_selection_highlight(
    buf: &mut ratatui::buffer::Buffer,
    sel: crate::state::TextSelection,
    t: &ThemePalette,
) {
    let max_x = sel
        .bounds
        .x
        .saturating_add(sel.bounds.width)
        .min(buf.area.x.saturating_add(buf.area.width));
    let max_y = sel
        .bounds
        .y
        .saturating_add(sel.bounds.height)
        .min(buf.area.y.saturating_add(buf.area.height));
    for y in sel.bounds.y..max_y {
        for x in sel.bounds.x..max_x {
            if is_cell_selected(x, y, sel.anchor, sel.cursor, sel.bounds) {
                let cell = &mut buf[(x, y)];
                cell.set_bg(t.accent);
                cell.set_fg(t.accent_fg);
            }
        }
    }
}

fn draw_chat_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let slash_matches = app.matching_slash_commands();
    let slash_height = if !slash_matches.is_empty() {
        (slash_matches.len().min(8) + 2) as u16
    } else {
        0
    };

    let recall_open = slash_height == 0 && app.is_live_recall_open();
    let recall_peek = slash_height == 0 && !recall_open && app.is_live_recall_peek();
    let recall_height = if recall_open {
        let has_preview = app
            .selected_item()
            .is_some_and(|it| !matches!(it, ResultItem::AskAi { .. }));
        if has_preview {
            (area.height / 2).clamp(12, 20)
        } else {
            let row_count = app.items.len().clamp(3, 9) as u16;
            (row_count + 2).min(area.height.saturating_sub(10).max(5))
        }
    } else if recall_peek {
        1
    } else {
        0
    };

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),                            // Top breathing space
            Constraint::Length(1),                            // Clean header bar
            Constraint::Length(1),                            // Subtle inset hairline
            Constraint::Min(5),                               // Padded transcript / welcome
            Constraint::Length(slash_height + recall_height), // Slash menu OR Live Recall Peek / Drawer
            Constraint::Length(3),                            // Recessed 3-row prompt card
            Constraint::Length(1),                            // Breathing space above command hints
            Constraint::Length(1),                            // Minimal footer command hints
            Constraint::Length(1),                            // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    app.last_layout.transcript = outer[3];
    draw_chat_transcript(frame, app, outer[3]);
    if slash_height > 0 {
        draw_slash_drawer(frame, app, &slash_matches, outer[4]);
    } else if recall_open {
        draw_live_recall_drawer(frame, app, outer[4]);
    } else if recall_peek {
        draw_live_recall_peek(frame, app, outer[4]);
    }
    app.last_layout.prompt = outer[5];
    draw_prompt_bar(frame, app, outer[5]);
    draw_footer(frame, app, outer[7]);
}

/// Shared layout skeleton for all split-pane views (`Search`, `History`, `Audit`, `Contacts`, `Protocols`)
/// with uniform breathing gaps above the split panes and above the footer command hints.
fn draw_split_mode_layout<F>(frame: &mut Frame<'_>, app: &mut AppState, area: Rect, draw_split: F)
where
    F: FnOnce(&mut Frame<'_>, &mut AppState, Rect),
{
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top breathing space
            Constraint::Length(1), // Top header & scope bar
            Constraint::Length(1), // Inset hairline
            Constraint::Length(1), // Slim 1-row filter bar
            Constraint::Length(1), // Breathing space above split panes
            Constraint::Min(6),    // Split results / list | preview
            Constraint::Length(1), // Breathing space above command hints
            Constraint::Length(1), // Footer command hints
            Constraint::Length(1), // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    app.last_layout.prompt = outer[3];
    draw_prompt_bar(frame, app, outer[3]);
    draw_split(frame, app, outer[5]);
    draw_footer(frame, app, outer[7]);
}

fn draw_search_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_main_split);
}

fn draw_history_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_history_split);
}

fn draw_audit_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_audit_split);
}

fn draw_contacts_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_contacts_split);
}

fn draw_protocols_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_protocols_split);
}

fn draw_inset_hairline(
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

fn draw_top_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let mut left_spans = vec![
        Span::raw("   "),
        Span::styled(
            "omafind",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ),
    ];

    match app.mode {
        UiMode::Chat => {
            if !app.turns.is_empty() {
                left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                left_spans.push(Span::styled(
                    "Chat",
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ));
                if app.chat_origin == Some(UiMode::History) {
                    left_spans.push(Span::styled(
                        " (history)",
                        Style::default().fg(t.fg_dim),
                    ));
                }
            }
            if let Some(contact) = app.memory.active_contacts.first() {
                left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                left_spans.push(Span::styled(
                    format!("ctx: {contact}"),
                    Style::default().fg(t.fg),
                ));
            } else if let Some(doc) = app.memory.active_docs.first() {
                let name = std::path::Path::new(doc)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(doc.as_str());
                left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                left_spans.push(Span::styled(
                    format!("ctx: {name}"),
                    Style::default().fg(t.fg),
                ));
            }
            if let Some(ref s) = app.status.stats {
                if s.pending_drafts_count > 0 {
                    left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                    left_spans.push(Span::styled(
                        format!(
                            "{} draft{}",
                            s.pending_drafts_count,
                            if s.pending_drafts_count == 1 { "" } else { "s" }
                        ),
                        Style::default().fg(t.yellow),
                    ));
                }
            }
        }
        UiMode::Search => {
            left_spans.push(Span::styled("  ·   ", Style::default().fg(t.border_muted)));
            for (idx, tab) in ScopeTab::ALL.iter().enumerate() {
                if idx > 0 {
                    left_spans.push(Span::raw("   "));
                }
                let active = *tab == app.scope;
                if active {
                    left_spans.push(Span::styled(
                        tab.label(),
                        Style::default()
                            .fg(t.accent)
                            .add_modifier(Modifier::BOLD),
                    ));
                } else {
                    left_spans.push(Span::styled(tab.label(), Style::default().fg(t.fg_dim)));
                }
            }
        }
        UiMode::History => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Previous Chats",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            let count = app.filtered_history_threads().len();
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                format!("{count} saved"),
                Style::default().fg(t.fg_dim),
            ));
        }
        UiMode::Audit => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "WA Audit",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::raw("   "));
            let tabs: &[(&str, usize)] = &[
                ("All", 0),
                ("Running", 1),
                ("Confirm", 2),
                ("Done", 3),
                ("Failed", 4),
                ("Other", 5),
            ];
            for (pos, &(lbl, idx)) in tabs.iter().enumerate() {
                if pos > 0 {
                    left_spans.push(Span::raw("   "));
                }
                let active = app.audit_status_filter_idx == idx;
                let style = if active {
                    Style::default()
                        .fg(t.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(t.fg_dim)
                };
                left_spans.push(Span::styled(lbl, style));
            }
        }
        UiMode::Contacts => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Contacts",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::raw("   "));
            for (idx, lbl) in CONTACTS_FILTER_TABS.iter().enumerate() {
                if idx > 0 {
                    left_spans.push(Span::raw("   "));
                }
                let active = app.contacts_filter_idx == idx;
                let style = if active {
                    Style::default()
                        .fg(t.accent)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(t.fg_dim)
                };
                left_spans.push(Span::styled(*lbl, style));
            }
        }
        UiMode::Protocols => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Protocols",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            let n = app.protocols_list.len();
            left_spans.push(Span::styled(
                format!("{n} recipe{}", if n == 1 { "" } else { "s" }),
                Style::default().fg(t.fg_dim),
            ));
        }
    }

    if app.screen_context_text.is_some() {
        left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
        left_spans.push(Span::styled(
            "screen",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ));
    }

    // UNIX Rule of Silence: healthy runtime metadata stays whisper-quiet muted text;
    // reserve colored status indicators strictly for offline/degraded states.
    let mut right_spans: Vec<Span<'_>> = Vec::new();
    let compact_pill = app.mode != UiMode::Chat || area.width < 92;
    if !app.status.loaded {
        right_spans.push(Span::styled("connecting…", Style::default().fg(t.fg_dim)));
    } else if !app.status.running {
        right_spans.push(Span::styled(
            "○ daemon offline",
            Style::default().fg(t.red).add_modifier(Modifier::BOLD),
        ));
    } else if let Some(ref o) = app.status.ollama {
        if app.status.has_cloud_key {
            if compact_pill {
                right_spans.push(Span::styled("hybrid", Style::default().fg(t.fg_dim)));
            } else {
                right_spans.push(Span::styled("hybrid ", Style::default().fg(t.fg_dim)));
                right_spans.push(Span::styled(
                    app.status.ai_provider_label.as_str(),
                    Style::default().fg(t.fg),
                ));
            }
        } else if o.reachable {
            if compact_pill {
                right_spans.push(Span::styled("local", Style::default().fg(t.fg_dim)));
            } else {
                right_spans.push(Span::styled("local ", Style::default().fg(t.fg_dim)));
                right_spans.push(Span::styled(o.chat_model.as_str(), Style::default().fg(t.fg)));
            }
        } else {
            right_spans.push(Span::styled("● ", Style::default().fg(t.yellow)));
            right_spans.push(Span::styled(
                if compact_pill { "ollama off" } else { "ollama offline" },
                Style::default().fg(t.yellow),
            ));
        }
        if app.status.has_tavily_key {
            right_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            right_spans.push(Span::styled("web", Style::default().fg(t.fg_dim)));
        }
    } else {
        right_spans.push(Span::styled("online", Style::default().fg(t.fg_dim)));
    }
    right_spans.push(Span::raw("   "));

    let left_line = Line::from(left_spans);
    let right_line = Line::from(right_spans);
    let min_left_w = (left_line.width() as u16).min(area.width.saturating_sub(12));
    let right_w = (right_line.width() as u16)
        .min(area.width.saturating_sub(min_left_w).max(12))
        .min(area.width.saturating_sub(16));
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(min_left_w), Constraint::Length(right_w)])
        .split(area);

    frame.render_widget(Paragraph::new(left_line), cols[0]);
    frame.render_widget(Paragraph::new(right_line).right_aligned(), cols[1]);
}

fn draw_chat_transcript(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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
fn render_scroll_safe_sixel_slots(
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

fn format_comma_usize(n: usize) -> String {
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

fn format_compact_root_label(raw: &str) -> (String, Option<&'static str>) {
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

fn build_welcome_lines(
    app: &AppState,
    width: usize,
) -> (Vec<Line<'static>>, Vec<(usize, LandingJumpAction)>) {
    let t = &app.theme;
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut hits: Vec<(usize, LandingJumpAction)> = Vec::new();
    let usable_w = width.clamp(36, 104);

    // 1. Live Workspace Pulse (real index state — zero marketing slogans or decorative rails).
    if let Some(ref s) = app.status.stats {
        out.push(Line::raw(""));
        out.push(Line::from(vec![Span::styled(
            "INDEX",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        )]));

        let mut pulse = vec![
            Span::styled(
                format_comma_usize(s.document_count),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" docs", Style::default().fg(t.fg_dim)),
            Span::styled("   ·   ", Style::default().fg(t.border_muted)),
            Span::styled(
                format_comma_usize(s.email_count),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" mail", Style::default().fg(t.fg_dim)),
        ];
        if s.email_promo_count > 0 && s.email_personal_count > 0 {
            pulse.push(Span::styled(
                format!(" ({} core)", format_comma_usize(s.email_personal_count)),
                Style::default().fg(t.border_muted),
            ));
        }
        pulse.extend([
            Span::styled("   ·   ", Style::default().fg(t.border_muted)),
            Span::styled(
                format_comma_usize(s.whatsapp_count),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" WhatsApp", Style::default().fg(t.fg_dim)),
        ]);
        if s.pending_drafts_count > 0 {
            pulse.push(Span::styled("   ·   ", Style::default().fg(t.border_muted)));
            pulse.push(Span::styled(
                format!(
                    "{} pending draft{} (/drafts)",
                    s.pending_drafts_count,
                    if s.pending_drafts_count == 1 { "" } else { "s" }
                ),
                Style::default().fg(t.yellow).add_modifier(Modifier::BOLD),
            ));
        }
        out.push(Line::from(pulse));

        let parsed_roots: Vec<(String, Option<&'static str>)> = app
            .status
            .roots
            .iter()
            .map(|r| format_compact_root_label(r))
            .collect();
        let mut root_spans: Vec<Span<'static>> = Vec::new();
        for (idx, (path, badge)) in parsed_roots.iter().enumerate() {
            if idx > 0 {
                root_spans.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            }
            root_spans.push(Span::styled(path.clone(), Style::default().fg(t.fg_dim)));
            if let Some(b) = badge {
                root_spans.push(Span::styled(
                    format!(" [{b}]"),
                    Style::default().fg(t.border_muted),
                ));
            }
        }
        let roots_w: usize = root_spans.iter().map(Span::width).sum();

        let max_row_w = usable_w;
        if roots_w > 0 {
            if roots_w <= max_row_w {
                out.push(Line::from(root_spans));
            } else {
                let flat: String = root_spans.iter().map(|s| s.content.as_ref()).collect();
                out.push(Line::styled(
                    truncate_line(&flat, max_row_w),
                    Style::default().fg(t.fg_dim),
                ));
            }
        }

        // Unix Rule of Silence: working connectors make zero UI noise; only surface
        // an alert when an enabled connector failed to start or dropped.
        let email_err = app
            .status
            .email_enabled
            .then_some(app.status.email_error.as_deref())
            .flatten();
        let wa_err = app
            .status
            .whatsapp_enabled
            .then_some(app.status.whatsapp_error.as_deref())
            .flatten();
        if email_err.is_some() || wa_err.is_some() {
            let mut cline = Vec::new();
            match (email_err, wa_err) {
                (Some(e), None) => {
                    cline.push(Span::styled("● ", Style::default().fg(t.red)));
                    cline.push(Span::styled(
                        truncate_line(&format!("IMAP failed — {e}"), max_row_w.saturating_sub(2)),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                (None, Some(w)) => {
                    cline.push(Span::styled("● ", Style::default().fg(t.red)));
                    cline.push(Span::styled(
                        truncate_line(&format!("WA failed — {w}"), max_row_w.saturating_sub(2)),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                (Some(_), Some(_)) => {
                    cline.push(Span::styled("● ", Style::default().fg(t.red)));
                    cline.push(Span::styled("IMAP failed", Style::default().fg(t.fg_dim)));
                    cline.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                    cline.push(Span::styled("● ", Style::default().fg(t.red)));
                    let wa_lbl = if app.show_inline_hints {
                        "WA failed (Ctrl+O)"
                    } else {
                        "WA failed"
                    };
                    cline.push(Span::styled(
                        truncate_line(wa_lbl, max_row_w.saturating_sub(19)),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                (None, None) => {}
            }
            out.push(Line::from(cline));
        }
    } else if !app.status.loaded {
        // Reserve identical vertical space so slow-daemon status arrival never shifts RECENT/JUMP.
        out.push(Line::raw(""));
        out.push(Line::from(vec![Span::styled(
            "INDEX",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        )]));
        out.push(Line::styled(
            "connecting to workspace index…",
            Style::default().fg(t.fg_dim),
        ));
        out.push(Line::styled(
            "loading local sources & connectors",
            Style::default().fg(t.border_muted),
        ));
    } else {
        out.push(Line::raw(""));
        out.push(Line::from(vec![Span::styled(
            "INDEX",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        )]));
        out.push(Line::from(vec![
            Span::styled("○ ", Style::default().fg(t.red)),
            Span::styled(
                "omafind-d is offline — local index unavailable",
                Style::default().fg(t.fg_dim),
            ),
        ]));
        if app.show_inline_hints {
            out.push(Line::styled(
                "press Ctrl+O for diagnostics",
                Style::default().fg(t.border_muted),
            ));
        }
    }

    // 2. Attention Now (high-signal digest highlights: pending replies, recent receipts, drafts).
    if let Some(ref dig) = app.status.attention_digest {
        let pending_drafts = app
            .status
            .stats
            .as_ref()
            .map(|s| s.pending_drafts_count)
            .unwrap_or(0);
        if !dig.awaiting_reply.is_empty()
            || !dig.wa_highlights.is_empty()
            || !dig.recent_receipts.is_empty()
            || pending_drafts > 0
        {
            out.push(Line::raw(""));
            out.push(Line::raw(""));
            hits.push((out.len(), LandingJumpAction::Digest));
            let mut attn_hdr = vec![Span::styled(
                "ATTENTION",
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            )];
            if app.show_inline_hints {
                let hdr_right = "Alt+D digest  ·  /mail reply";
                let hdr_gap = usable_w.saturating_sub(9 + hdr_right.chars().count()).max(2);
                attn_hdr.push(Span::raw(" ".repeat(hdr_gap)));
                attn_hdr.push(Span::styled(hdr_right, Style::default().fg(t.border_muted)));
            }
            out.push(Line::from(attn_hdr));

            if let Some(first) = dig.awaiting_reply.first() {
                let n = dig.awaiting_reply.len();
                let (sender_name, _) = clean_sender_parts(&first.sender);
                let age = if first.days_waiting <= 0 {
                    "today".to_string()
                } else {
                    format!("{}d", first.days_waiting)
                };
                let ch_tag = if first.channel.eq_ignore_ascii_case("whatsapp") {
                    "[WA] "
                } else {
                    ""
                };
                let reason_tag = if first.signal_reason.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", first.signal_reason)
                };
                let summary = format!(
                    "{n} awaiting reply · {ch_tag}{sender_name} ({age}) — {}{reason_tag}",
                    first.subject.trim()
                );
                hits.push((out.len(), LandingJumpAction::MailAwaitReply));
                out.push(Line::from(vec![
                    Span::styled(
                        "REPLY  ",
                        Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_line(&summary, usable_w.saturating_sub(7)),
                        Style::default().fg(t.fg_bright),
                    ),
                ]));
            }
            if let Some(wa) = dig
                .wa_highlights
                .iter()
                .find(|w| dig.awaiting_reply.first().map(|f| f.thread_id != w.thread_id).unwrap_or(true))
            {
                let n = dig.wa_highlights.len();
                let (sender_name, _) = clean_sender_parts(&wa.sender);
                let chat_name = if wa.chat_or_folder.is_empty() {
                    wa.subject.trim()
                } else {
                    wa.chat_or_folder.trim()
                };
                let summary = format!(
                    "{n} active WhatsApp · {sender_name} ({chat_name}) — {}",
                    wa.snippet.trim()
                );
                hits.push((out.len(), LandingJumpAction::Digest));
                out.push(Line::from(vec![
                    Span::styled(
                        "WAPP   ",
                        Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_line(&summary, usable_w.saturating_sub(7)),
                        Style::default().fg(t.fg),
                    ),
                ]));
            }
            if let Some(r) = dig.recent_receipts.first() {
                let n = dig.recent_receipts.len();
                let (sender_name, _) = clean_sender_parts(&r.sender);
                let summary = format!(
                    "{n} receipt{} ({}d) · {sender_name} — {}",
                    if n == 1 { "" } else { "s" },
                    dig.since_days.max(1),
                    r.subject.trim()
                );
                hits.push((out.len(), LandingJumpAction::MailReceipts));
                out.push(Line::from(vec![
                    Span::styled(
                        "RCPTS  ",
                        Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_line(&summary, usable_w.saturating_sub(7)),
                        Style::default().fg(t.fg_dim),
                    ),
                ]));
            }
            if pending_drafts > 0 {
                hits.push((out.len(), LandingJumpAction::Drafts));
                out.push(Line::from(vec![
                    Span::styled(
                        "DRAFT  ",
                        Style::default().fg(t.yellow).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!(
                            "{pending_drafts} pending draft{} — review & send via /drafts",
                            if pending_drafts == 1 { "" } else { "s" }
                        ),
                        Style::default().fg(t.fg),
                    ),
                ]));
            }
        }
    }

    // 3. Actionable Recent Conversations (instant resume via Alt+1..4).
    if !app.history_threads.is_empty() {
        out.push(Line::raw(""));
        out.push(Line::raw(""));
        let mut rec_hdr = vec![Span::styled(
            "RECENT",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        )];
        if app.show_inline_hints {
            let hdr_right = "Alt+1–4 resume  ·  /history";
            let hdr_gap = usable_w.saturating_sub(6 + hdr_right.chars().count()).max(2);
            rec_hdr.push(Span::raw(" ".repeat(hdr_gap)));
            rec_hdr.push(Span::styled(hdr_right, Style::default().fg(t.border_muted)));
        }
        out.push(Line::from(rec_hdr));

        for (idx, th) in app.history_threads.iter().take(4).enumerate() {
            let (badge, _, clean_title) = session_channel_and_title(th, t);
            let is_wa = badge.trim() == "WA";
            let turn_n = th.turns.len();
            let ts = format_compact_date(th.updated_at / 1000, false);
            let meta = format!(
                "{turn_n} turn{} · {ts}",
                if turn_n == 1 { "" } else { "s" }
            );
            let meta_w = meta.chars().count();
            // Prefix: `1  ` (3) + optional `WA  ` (4).
            let prefix_w = if is_wa { 7 } else { 3 };
            let title_budget = usable_w.saturating_sub(prefix_w + meta_w + 3).max(16);
            let title_trunc = truncate_line(&clean_title, title_budget);
            let title_w = Span::raw(&title_trunc).width();
            let gap = usable_w.saturating_sub(prefix_w + title_w + meta_w).max(2);

            let mut row = vec![Span::styled(
                format!("{}  ", idx + 1),
                Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
            )];
            if is_wa {
                row.push(Span::styled(
                    "WA  ",
                    Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
                ));
            }
            row.push(Span::styled(title_trunc, Style::default().fg(t.fg)));
            row.push(Span::raw(" ".repeat(gap)));
            row.push(Span::styled(meta, Style::default().fg(t.fg_dim)));
            out.push(Line::from(row));
        }
    } else if app.status.loaded {
        let ollama_ready = app
            .status
            .ollama
            .as_ref()
            .is_some_and(|o| o.reachable && o.has_chat_model && o.has_embed_model);
        let any_connector = app.status.email_enabled || app.status.whatsapp_enabled;
        let has_docs = app
            .status
            .stats
            .as_ref()
            .is_some_and(|s| s.document_count > 0);
        if !ollama_ready || (!any_connector && !has_docs) {
            out.push(Line::raw(""));
            out.push(Line::raw(""));
            out.push(Line::from(vec![Span::styled(
                "GETTING STARTED",
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            )]));

            let ai_badge = if ollama_ready {
                ("ok  ", t.fg_dim, "Local Ollama chat + embed models ready")
            } else {
                ("todo", t.yellow, "Local AI: run `omafind setup` (Ollama + embed model)")
            };
            let conn_badge = if any_connector {
                ("ok  ", t.fg_dim, "Email / WhatsApp connector active")
            } else {
                ("opt ", t.fg_dim, "Connect Mail / WhatsApp: `omafind auth add-email` or `add-whatsapp`")
            };
            for (tag, col, label) in [
                ai_badge,
                conn_badge,
                ("tip ", t.accent, "Run `omafind setup` in a terminal for the full guided wizard"),
            ] {
                out.push(Line::from(vec![
                    Span::styled(
                        format!("{tag:<4}  "),
                        Style::default().fg(col).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_line(label, usable_w.saturating_sub(6)),
                        Style::default().fg(t.fg_dim),
                    ),
                ]));
            }
        }
    }

    // 4. Clean Borderless 2-Column Quick Jump Grid (high-signal entry points, zero vertical bar noise).
    out.push(Line::raw(""));
    out.push(Line::raw(""));
    out.push(Line::from(vec![Span::styled(
        "JUMP",
        Style::default()
            .fg(t.fg_dim)
            .add_modifier(Modifier::BOLD),
    )]));

    let agy_desc = if app.show_inline_hints {
        "Antigravity handoff (Ctrl+G)"
    } else {
        "Antigravity handoff"
    };
    let grid = [
        (("/apps", "Launch desktop & web apps"), ("/mail", "Mail & reply queue")),
        (("/digest", "Cross-channel digest"), ("/protocols", "Composable TOML recipes")),
        (("/screen", "Capture active window"), ("/audit", "WhatsApp Command Centre")),
        (("/drafts", "Review & send drafts"), ("/agy", agy_desc)),
    ];
    // Reserve max command width + 3 spaces so long commands like `/protocols` never crowd descriptions.
    let cmd_col_w = grid
        .iter()
        .flat_map(|((l, _), (r, _))| [l.chars().count(), r.chars().count()])
        .max()
        .unwrap_or(10)
        + 3;
    let two_col = usable_w >= 68;
    let col_w = (usable_w.saturating_sub(4) / 2).max(cmd_col_w + 14);
    for ((l_cmd, l_desc), (r_cmd, r_desc)) in grid {
        if two_col {
            let l_desc_trunc =
                truncate_line(l_desc, col_w.saturating_sub(cmd_col_w + 2).max(10));
            let l_used = cmd_col_w + Span::raw(&l_desc_trunc).width();
            let l_pad = col_w.saturating_sub(l_used).max(4);
            let r_budget = usable_w
                .saturating_sub(col_w + 4 + cmd_col_w)
                .max(10);
            let r_desc_trunc = truncate_line(r_desc, r_budget);
            out.push(Line::from(vec![
                Span::styled(
                    format!("{l_cmd:<cmd_col_w$}"),
                    Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
                ),
                Span::styled(l_desc_trunc, Style::default().fg(t.fg_dim)),
                Span::raw(" ".repeat(l_pad)),
                Span::styled(
                    format!("{r_cmd:<cmd_col_w$}"),
                    Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
                ),
                Span::styled(r_desc_trunc, Style::default().fg(t.fg_dim)),
            ]));
        } else {
            out.push(Line::from(vec![
                Span::styled(
                    format!("{l_cmd:<cmd_col_w$}"),
                    Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
                ),
                Span::styled(l_desc, Style::default().fg(t.fg_dim)),
            ]));
            out.push(Line::from(vec![
                Span::styled(
                    format!("{r_cmd:<cmd_col_w$}"),
                    Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
                ),
                Span::styled(r_desc, Style::default().fg(t.fg_dim)),
            ]));
        }
    }

    (out, hits)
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
                    "Ctrl+E edit in $EDITOR  ·  /drafts review & send",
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
fn render_plan_progress_card(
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

fn human_tool_label(tool: &str) -> (&'static str, &'static str) {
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
        _ => ("Ran tool", "Running tool"),
    }
}

fn truncate_line(s: &str, max_cols: usize) -> String {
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

fn render_markdown_lines(
    out: &mut Vec<Line<'_>>,
    text: &str,
    t: &ThemePalette,
    width: usize,
) {
    render_markdown_lines_with_mode(out, text, t, width, false, 0);
}

fn trim_streaming_dangling_tail(text: &str) -> &str {
    let last_nl = text.rfind('\n').map(|p| p + 1).unwrap_or(0);
    let tail = &text[last_nl..];
    let trim = tail.trim_start();
    if matches!(
        trim,
        "#" | "##" | "###" | "####" | "-" | "*" | "`" | "``" | "```" | "**" | "_"
    ) {
        &text[..last_nl]
    } else {
        text
    }
}

fn parse_md_table_row(line: &str) -> Vec<String> {
    let mut s = line.trim();
    if let Some(rest) = s.strip_prefix('|') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('|') {
        s = rest;
    }
    s.split('|').map(|c| c.trim().to_string()).collect()
}

fn is_md_table_separator(line: &str) -> bool {
    let t = line.trim();
    if !t.starts_with('|') || !t.contains('-') {
        return false;
    }
    let cells = parse_md_table_row(t);
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')))
}

fn render_markdown_table(
    out: &mut Vec<Line<'_>>,
    rows: &[&str],
    t: &ThemePalette,
    width: usize,
) {
    let header = parse_md_table_row(rows[0]);
    let body: Vec<Vec<String>> = rows[2..].iter().map(|r| parse_md_table_row(r)).collect();
    let ncols = header
        .len()
        .max(body.iter().map(Vec::len).max().unwrap_or(0))
        .max(1);
    let mut col_w = vec![3usize; ncols];
    for (ci, cell) in header.iter().enumerate() {
        col_w[ci] = col_w[ci].max(cell.chars().count());
    }
    for row in &body {
        for (ci, cell) in row.iter().enumerate() {
            col_w[ci] = col_w[ci].max(cell.chars().count());
        }
    }
    let sep_budget = ncols.saturating_sub(1) * 3;
    let avail = width.saturating_sub(sep_budget).max(ncols * 4);
    let sum_w: usize = col_w.iter().sum();
    if sum_w > avail {
        let mut remaining = avail;
        for (i, w) in col_w.iter_mut().enumerate() {
            let scaled = if i + 1 == ncols {
                remaining.max(4)
            } else {
                ((*w * avail) / sum_w.max(1)).clamp(4, remaining.saturating_sub((ncols - i - 1) * 4))
            };
            *w = scaled;
            remaining = remaining.saturating_sub(scaled);
        }
    }

    let push_table_row = |out: &mut Vec<Line<'_>>, cells: &[String], is_hdr: bool| {
        let wrapped_cols: Vec<Vec<String>> = (0..ncols)
            .map(|ci| {
                let raw = cells.get(ci).map(String::as_str).unwrap_or("");
                if raw.is_empty() {
                    vec![String::new()]
                } else {
                    wrap_words(raw, col_w[ci])
                }
            })
            .collect();
        let row_h = wrapped_cols.iter().map(Vec::len).max().unwrap_or(1);
        let cell_style = if is_hdr {
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg)
        };
        let sep_style = Style::default().fg(t.border_muted);
        for sub_r in 0..row_h {
            let mut spans = Vec::with_capacity(ncols * 2);
            for (ci, lines) in wrapped_cols.iter().enumerate() {
                if ci > 0 {
                    spans.push(Span::styled(" │ ", sep_style));
                }
                let text = lines.get(sub_r).map(String::as_str).unwrap_or("");
                let pad = col_w[ci].saturating_sub(text.chars().count());
                spans.push(Span::styled(format!("{text}{}", " ".repeat(pad)), cell_style));
            }
            out.push(Line::from(spans));
        }
    };

    push_table_row(out, &header, true);
    let mut div = String::new();
    for (ci, w) in col_w.iter().enumerate() {
        if ci > 0 {
            div.push_str("─┼─");
        }
        div.push_str(&"─".repeat(*w));
    }
    out.push(Line::styled(div, Style::default().fg(t.border_muted)));
    for r in &body {
        push_table_row(out, r, false);
    }
}

fn render_markdown_lines_with_mode(
    out: &mut Vec<Line<'_>>,
    text: &str,
    t: &ThemePalette,
    width: usize,
    streaming: bool,
    tail_reserve: usize,
) {
    let source = if streaming {
        trim_streaming_dangling_tail(text)
    } else {
        text
    };
    let lines: Vec<&str> = source.lines().collect();
    let last_idx = lines.len().saturating_sub(1);
    let mut in_code = false;
    let mut code_fence_len = 0usize;
    let mut code_lang = String::new();
    let mut code_fence_indent = 0usize;
    let mut code_lines: Vec<String> = Vec::new();

    let mut idx = 0usize;
    while idx < lines.len() {
        let raw = lines[idx];
        let is_tail = streaming && idx == last_idx;
        let trimmed_start = raw.trim_start();
        let fence_ticks = trimmed_start.bytes().take_while(|&b| b == b'`').count();
        if fence_ticks >= 3 {
            let after_fence = &trimmed_start[fence_ticks..];
            if !in_code {
                in_code = true;
                code_fence_len = fence_ticks;
                code_lang = after_fence.trim().to_string();
                code_fence_indent = raw.len() - trimmed_start.len();
                code_lines.clear();
                idx += 1;
                continue;
            } else if fence_ticks >= code_fence_len && after_fence.trim().is_empty() {
                crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
                in_code = false;
                code_fence_len = 0;
                code_lang.clear();
                code_lines.clear();
                idx += 1;
                continue;
            }
        }
        if in_code {
            let line = if code_fence_indent > 0 {
                let lead_spaces = raw.bytes().take_while(|&b| b == b' ').count();
                let strip = lead_spaces.min(code_fence_indent);
                raw[strip..].to_string()
            } else {
                raw.to_string()
            };
            code_lines.push(line);
            idx += 1;
            continue;
        }
        if trimmed_start.starts_with('|')
            && trimmed_start.matches('|').count() >= 2
            && lines.get(idx + 1).is_some_and(|n| is_md_table_separator(n))
        {
            let mut end = idx + 2;
            while end < lines.len() {
                let nt = lines[end].trim_start();
                if nt.starts_with('|') && nt.matches('|').count() >= 2 {
                    end += 1;
                } else {
                    break;
                }
            }
            render_markdown_table(out, &lines[idx..end], t, width);
            idx = end;
            continue;
        }
        if trimmed_start == "---" || trimmed_start == "***" {
            out.push(Line::styled(
                "─".repeat(width.min(32)),
                Style::default().fg(t.border_muted),
            ));
        } else if let Some(h) = strip_markdown_heading(trimmed_start) {
            if idx > 0 && out.last().is_some_and(|l| l.width() > 0) {
                out.push(Line::raw(""));
            }
            let heading_spans: Vec<Span<'static>> =
                parse_inline_markdown(h, t, is_tail)
                    .into_iter()
                    .map(|sp| {
                        Span::styled(
                            sp.content,
                            sp.style.fg(t.fg_bright).add_modifier(Modifier::BOLD),
                        )
                    })
                    .collect();
            let row_tail = if is_tail { tail_reserve } else { 0 };
            push_prewrapped_spans_with_tail(out, heading_spans, width, 0, row_tail);
        } else if trimmed_start == ">" || trimmed_start.starts_with("> ") {
            let quote = trimmed_start.strip_prefix("> ").unwrap_or("");
            let indent: &'static str = if raw.starts_with("  ") { "  " } else { "" };
            let prefix_w = indent.len() + 2;
            if quote.trim().is_empty() {
                out.push(Line::from(vec![
                    Span::raw(indent),
                    Span::styled("▎ ", Style::default().fg(t.border_muted)),
                ]));
            } else {
                let q_spans: Vec<Span<'static>> =
                    parse_inline_markdown(quote, t, is_tail)
                        .into_iter()
                        .map(|sp| Span::styled(sp.content, sp.style.fg(t.fg_dim)))
                        .collect();
                let row_tail = if is_tail { tail_reserve } else { 0 };
                for row in wrap_inline_spans_words_with_tail(
                    q_spans,
                    width.saturating_sub(prefix_w).max(10),
                    0,
                    row_tail,
                ) {
                    let mut line_spans = vec![
                        Span::raw(indent),
                        Span::styled("▎ ", Style::default().fg(t.border_muted)),
                    ];
                    line_spans.extend(row);
                    out.push(Line::from(line_spans));
                }
            }
        } else if let Some(item) = trimmed_start
            .strip_prefix("- ")
            .or_else(|| trimmed_start.strip_prefix("* "))
            .or_else(|| trimmed_start.strip_prefix("• "))
            .or_else(|| trimmed_start.strip_prefix("▪ "))
        {
            let indent_spaces = (raw.len() - trimmed_start.len()).min(6);
            let pad = " ".repeat(indent_spaces);
            let row_tail = if is_tail { tail_reserve } else { 0 };
            if let Some((num_prefix, rest)) = parse_numbered_list_item(item.trim_start()) {
                let bullet = format!("{num_prefix} ");
                let hang = indent_spaces + bullet.len();
                let mut spans = vec![
                    Span::raw(pad),
                    Span::styled(bullet, Style::default().fg(t.accent)),
                ];
                spans.extend(parse_inline_markdown(rest, t, is_tail));
                push_prewrapped_spans_with_tail(out, spans, width, hang, row_tail);
            } else {
                let mut spans = vec![
                    Span::raw(pad),
                    Span::styled("• ", Style::default().fg(t.accent)),
                ];
                spans.extend(parse_inline_markdown(item.trim_start(), t, is_tail));
                push_prewrapped_spans_with_tail(out, spans, width, indent_spaces + 2, row_tail);
            }
        } else if let Some((num_prefix, rest)) = parse_numbered_list_item(trimmed_start) {
            let indent_spaces = (raw.len() - trimmed_start.len()).min(6);
            let pad = " ".repeat(indent_spaces);
            let bullet = format!("{num_prefix} ");
            let hang = indent_spaces + bullet.len();
            let row_tail = if is_tail { tail_reserve } else { 0 };
            let mut spans = vec![
                Span::raw(pad),
                Span::styled(bullet, Style::default().fg(t.accent)),
            ];
            spans.extend(parse_inline_markdown(rest, t, is_tail));
            push_prewrapped_spans_with_tail(out, spans, width, hang, row_tail);
        } else {
            if trimmed_start.is_empty() && out.last().is_some_and(|l| l.width() == 0) {
                idx += 1;
                continue;
            }
            if trimmed_start.is_empty() {
                out.push(Line::raw(""));
            } else {
                let row_tail = if is_tail { tail_reserve } else { 0 };
                push_prewrapped_spans_with_tail(
                    out,
                    parse_inline_markdown(raw, t, is_tail),
                    width,
                    0,
                    row_tail,
                );
            }
        }
        idx += 1;
    }

    // Flush live unclosed code blocks cleanly while tokens are still streaming.
    if in_code && !code_lines.is_empty() {
        crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
    }
}

fn strip_markdown_heading(trimmed_start: &str) -> Option<&str> {
    let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && trimmed_start[hashes..].starts_with(' ') {
        Some(trimmed_start[hashes + 1..].trim())
    } else {
        None
    }
}

/// Tokenizes inline spans on whitespace word boundaries and pre-wraps them to `max_w` cells
/// so `lines.len()` matches exact rendered row height (preventing clipped bottom lines on scroll).
fn wrap_inline_spans_words(
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
) -> Vec<Vec<Span<'static>>> {
    wrap_inline_spans_words_with_tail(spans, max_w, cont_indent, 0)
}

fn wrap_inline_spans_words_with_tail(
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

fn push_prewrapped_spans(
    out: &mut Vec<Line<'_>>,
    spans: Vec<Span<'static>>,
    max_w: usize,
    cont_indent: usize,
) {
    push_prewrapped_spans_with_tail(out, spans, max_w, cont_indent, 0);
}

fn push_prewrapped_spans_with_tail(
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

fn parse_numbered_list_item(s: &str) -> Option<(&str, &str)> {
    let dot = s.find(". ")?;
    if dot == 0 || dot > 3 {
        return None;
    }
    let digits = &s[..dot];
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((&s[..=dot], &s[dot + 2..]))
}

fn is_citation_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 2 || bytes.len() > 5 {
        return false;
    }
    let letters = bytes.iter().take_while(|b| b.is_ascii_uppercase()).count();
    if !(1..=2).contains(&letters) || letters == bytes.len() {
        return false;
    }
    let suffix = &tok[letters..];
    suffix == "N" || suffix.bytes().all(|b| b.is_ascii_digit())
}

fn find_next_citation(s: &str) -> Option<(usize, usize)> {
    let mut from = 0usize;
    while let Some(rel) = s[from..].find('[') {
        let open = from + rel;
        let prev_ok = open == 0
            || s[..open]
                .chars()
                .next_back()
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        if prev_ok {
            if let Some(close_rel) = s[open + 1..].find(']').filter(|&c| (2..=5).contains(&c)) {
                let inner = &s[open + 1..open + 1 + close_rel];
                let after = &s[open + 2 + close_rel..];
                if !after.starts_with('(') && is_citation_token(inner) {
                    return Some((open, close_rel + 2));
                }
            }
        }
        from = open + 1;
    }
    None
}

fn parse_inline_markdown(
    line: &str,
    t: &ThemePalette,
    provisional_unclosed: bool,
) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let next_bold = rest.find("**");
        let next_code = rest.find('`');
        let next_italic = rest
            .char_indices()
            .find(|&(i, c)| {
                if (c != '*' && c != '_') || (c == '*' && rest[i..].starts_with("**")) {
                    return false;
                }
                let prev_ok = i == 0
                    || rest[..i]
                        .chars()
                        .next_back()
                        .is_some_and(|p| p.is_whitespace() || matches!(p, '(' | '[' | '"'));
                let next_ok = rest[i + 1..]
                    .chars()
                    .next()
                    .is_some_and(|n| !n.is_whitespace() && n != '.' && n != '/' && n != c);
                prev_ok && next_ok
            })
            .map(|(i, _)| i);
        let next_cite = find_next_citation(rest);

        // Pick whichever inline marker comes earliest in `rest`.
        let mut earliest: Option<(usize, u8)> = None;
        for (pos, kind) in [
            (next_bold, 0u8),
            (next_code, 1u8),
            (next_italic, 2u8),
            (next_cite.map(|(p, _)| p), 3u8),
        ] {
            if let Some(p) = pos {
                if earliest.is_none_or(|(ep, _)| p < ep) {
                    earliest = Some((p, kind));
                }
            }
        }

        match earliest {
            Some((b, 0)) => {
                if b > 0 {
                    spans.push(Span::styled(rest[..b].to_string(), Style::default().fg(t.fg)));
                }
                let after = &rest[b + 2..];
                if let Some(end) = after.find("**") {
                    spans.push(Span::styled(
                        after[..end].to_string(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ));
                    rest = &after[end + 2..];
                } else if provisional_unclosed {
                    if !after.is_empty() {
                        spans.push(Span::styled(
                            after.to_string(),
                            Style::default()
                                .fg(t.fg_bright)
                                .add_modifier(Modifier::BOLD),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(rest[b..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((c, 1)) => {
                if c > 0 {
                    spans.push(Span::styled(rest[..c].to_string(), Style::default().fg(t.fg)));
                }
                let tick_len = rest[c..].bytes().take_while(|&b| b == b'`').count();
                let delim = &rest[c..c + tick_len];
                let after = &rest[c + tick_len..];
                if let Some(end) = after.find(delim) {
                    spans.push(Span::styled(
                        after[..end].trim().to_string(),
                        Style::default().fg(t.accent).bg(t.bg_surface),
                    ));
                    rest = &after[end + tick_len..];
                } else if provisional_unclosed {
                    let body = after.trim_start();
                    if !body.is_empty() {
                        spans.push(Span::styled(
                            body.to_string(),
                            Style::default().fg(t.accent).bg(t.bg_surface),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(rest[c..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((it, 2)) => {
                if it > 0 {
                    spans.push(Span::styled(rest[..it].to_string(), Style::default().fg(t.fg)));
                }
                let delim_ch = rest.as_bytes()[it] as char;
                let after = &rest[it + 1..];
                let close_pos = after.char_indices().find(|&(j, ch)| {
                    if ch != delim_ch || j == 0 {
                        return false;
                    }
                    let tail = &after[j + 1..];
                    tail.is_empty()
                        || tail
                            .chars()
                            .next()
                            .is_some_and(|n| n.is_whitespace() || matches!(n, ')' | ']' | '.' | ',' | ';' | ':'))
                });
                if let Some((end, _)) = close_pos {
                    spans.push(Span::styled(
                        after[..end].to_string(),
                        Style::default()
                            .fg(t.fg_dim)
                            .add_modifier(Modifier::ITALIC),
                    ));
                    rest = &after[end + 1..];
                } else if provisional_unclosed {
                    if !after.is_empty() {
                        spans.push(Span::styled(
                            after.to_string(),
                            Style::default()
                                .fg(t.fg_dim)
                                .add_modifier(Modifier::ITALIC),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(
                        rest[it..it + 1].to_string(),
                        Style::default().fg(t.fg),
                    ));
                    rest = &rest[it + 1..];
                }
            }
            Some((cp, 3)) => {
                let len = next_cite.map(|(_, l)| l).unwrap_or(0);
                if cp > 0 {
                    spans.push(Span::styled(rest[..cp].to_string(), Style::default().fg(t.fg)));
                }
                spans.push(Span::styled(
                    rest[cp..cp + len].to_string(),
                    Style::default().fg(t.cyan),
                ));
                rest = &rest[cp + len..];
            }
            _ => {
                spans.push(Span::styled(rest.to_string(), Style::default().fg(t.fg)));
                break;
            }
        }
    }
    spans
}

fn lerp_color(
    a: ratatui::style::Color,
    b: ratatui::style::Color,
    t: f32,
) -> ratatui::style::Color {
    ThemePalette::lerp(a, b, t)
}

/// Counts total rendered terminal rows after soft-wrapping each `Line` to `width`.
fn count_wrapped_lines(lines: &[Line<'_>], width: usize) -> usize {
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
fn render_right_scroll_pane(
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
fn push_meta_kv(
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
fn push_code_gutter_line(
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
fn push_wrapped_prefixed(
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
fn clean_urls_in_line(line: &str) -> String {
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
fn wrap_words(text: &str, max_width: usize) -> Vec<String> {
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

/// Calm 1-line Live Recall Peek Bar right above the prompt while typing in Chat.
/// Gives instant `<15ms` recall visibility without stealing vertical space from the transcript;
/// press `Tab` to expand into the full split-pane inspector.
fn draw_live_recall_peek(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let hits = app.non_ask_hits();
    let mut left_spans = vec![
        Span::raw("   "),
        Span::styled("↳ ", Style::default().fg(t.accent)),
    ];
    if hits.is_empty() {
        let is_searching = app.search_in_flight || app.search_dirty_at.is_some();
        left_spans.push(Span::styled(
            if is_searching {
                "searching local index…"
            } else if app.show_inline_hints {
                "0 local matches  ·  Enter ask AI"
            } else {
                "0 local matches"
            },
            Style::default().fg(t.fg_dim),
        ));
    } else {
        left_spans.push(Span::styled(
            format!("{} match{}", hits.len(), if hits.len() == 1 { "" } else { "es" }),
            Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
        ));
        left_spans.push(Span::styled("  ", Style::default().fg(t.fg_dim)));
        for (idx, item) in hits.iter().take(3).enumerate() {
            if idx > 0 {
                left_spans.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            }
            let (tag, col) = match item {
                ResultItem::App(m) if m.app.is_webapp => ("WEB", t.cyan),
                ResultItem::App(_) => ("APP", t.green),
                ResultItem::Document(_) => ("DOC", t.accent),
                ResultItem::Message(m) if m.connector == "whatsapp" => ("WA", t.green),
                ResultItem::Message(_) => ("MAIL", t.cyan),
                ResultItem::Draft(e) if e.draft.connector == "whatsapp" => ("WA DRF", t.green),
                ResultItem::Draft(_) => ("DRAFT", t.yellow),
                ResultItem::Artifact(_) => ("CHAT", t.magenta),
                ResultItem::AskAi { .. } => ("AI", t.magenta),
            };
            let lbl: String = item.short_label().chars().take(24).collect();
            left_spans.push(Span::styled(format!("[{tag}] "), Style::default().fg(col)));
            left_spans.push(Span::styled(lbl, Style::default().fg(t.fg_dim)));
        }
    }

    let right_hint = if app.show_inline_hints {
        let ms_tag = app
            .last_search_ms
            .map(|ms| format!("{ms}ms · "))
            .unwrap_or_default();
        if app.top_app_match().is_some() {
            format!("{ms_tag}Alt+Enter launch · Tab inspect   ")
        } else {
            format!("{ms_tag}Tab inspect   ")
        }
    } else {
        app.last_search_ms
            .map(|ms| format!("{ms}ms   "))
            .unwrap_or_default()
    };
    let right_w = (right_hint.chars().count() as u16).min(area.width / 2);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(16), Constraint::Length(right_w)])
        .split(area);

    frame.render_widget(Paragraph::new(Line::from(left_spans)), cols[0]);
    frame.render_widget(
        Paragraph::new(Line::styled(right_hint, Style::default().fg(t.fg_dim))).right_aligned(),
        cols[1],
    );
}

/// Clean borderless Live Recall Drawer (subtle top hairline + optional floating vertical divider).
fn draw_live_recall_drawer(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top inset hairline separating from transcript
            Constraint::Length(1), // Scope tabs + hit count bar
            Constraint::Min(2),    // Split results | preview
        ])
        .split(area);

    draw_inset_hairline(frame, rows[0], t.border_muted, 3);

    // Drawer header bar: scope tabs on left, hit count + latency on right.
    let mut h_spans = vec![Span::styled(
        "   LIVE RECALL  ",
        Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD),
    )];
    for tab in ScopeTab::ALL {
        let active = tab == app.scope;
        let st = if active {
            Style::default()
                .fg(t.accent)
                .bg(t.bg_selection)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg_dim)
        };
        h_spans.push(Span::styled(format!(" {} ", tab.label()), st));
        h_spans.push(Span::raw(" "));
    }

    let hit_count = app.non_ask_hits().len();
    let total_items = app.items.len();
    let pos_prefix = if total_items > 0 {
        format!("{}/{total_items} · ", app.selected.min(total_items - 1) + 1)
    } else {
        String::new()
    };
    let meta = match app.last_search_ms {
        Some(ms) => format!("{pos_prefix}{hit_count} hits · {ms}ms  "),
        None => format!("{pos_prefix}{hit_count} hits  "),
    };
    let meta_w = (Span::raw(&meta).width() + 2).min(rows[1].width as usize / 2) as u16;
    let h_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(meta_w)])
        .split(rows[1]);

    frame.render_widget(
        Paragraph::new(Line::from(h_spans)).style(Style::default().bg(t.bg)),
        h_cols[0],
    );
    frame.render_widget(
        Paragraph::new(Line::styled(meta, Style::default().fg(t.fg_dim)))
            .right_aligned()
            .style(Style::default().bg(t.bg)),
        h_cols[1],
    );

    let has_preview = app
        .selected_item()
        .is_some_and(|it| !matches!(it, ResultItem::AskAi { .. }));

    if has_preview && rows[2].width >= 76 {
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Percentage(44),
                Constraint::Length(1),
                Constraint::Percentage(56),
            ])
            .split(rows[2]);
        app.last_layout.recall_list = panes[0];
        app.last_layout.recall_preview = panes[2];
        draw_results_list(frame, app, panes[0], true);
        draw_floating_vdivider(frame, panes[1], t.border_muted, t.bg);
        draw_preview_pane(frame, app, panes[2], true);
    } else {
        app.last_layout.recall_list = rows[2];
        draw_results_list(frame, app, rows[2], true);
    }
}

fn slash_cmd_meta(cmd: &str) -> (&'static str, &'static str) {
    match cmd {
        "/plan" | "/deep" | "/screen" => ("AI  ", ""),
        "/agy" => ("AI  ", "Ctrl+G"),
        "/apps" | "/open" => ("RUN ", ""),
        "/search" => ("FIND", "Ctrl+F"),
        "/docs" | "/images" | "/img" | "/mail" | "/receipts" | "/wa" | "/contacts" => ("FIND", ""),
        "/digest" => ("MAIL", ""),
        "/copy" => ("ACT ", "Ctrl+Y"),
        "/p" | "/protocols" | "/drafts" | "/roots" | "/reindex" => ("ACT ", ""),
        "/clear" | "/new" => ("SYS ", "Ctrl+L"),
        "/stats" => ("SYS ", "Ctrl+O"),
        _ => ("SYS ", ""),
    }
}

fn draw_slash_drawer(
    frame: &mut Frame<'_>,
    app: &AppState,
    matches: &[(&'static str, &'static str)],
    area: Rect,
) {
    let t = &app.theme;
    let pad_x: u16 = 3;
    let total = matches.len();
    if total == 0 || area.height < 2 || area.width <= pad_x * 2 + 8 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);

    // 1. Clean inset hairline separating transcript from command palette.
    draw_inset_hairline(frame, rows[0], t.border_muted, pad_x as usize);

    let inset_hdr = Rect {
        x: rows[1].x + pad_x,
        y: rows[1].y,
        width: rows[1].width.saturating_sub(pad_x * 2),
        height: 1,
    };
    let inset_list = Rect {
        x: rows[2].x + pad_x,
        y: rows[2].y,
        width: rows[2].width.saturating_sub(pad_x * 2),
        height: rows[2].height,
    };

    let selected = app.slash_selected.min(total - 1);
    let visible_rows = (inset_list.height as usize).clamp(1, 8);
    let start_idx = if selected >= visible_rows {
        (selected + 1 - visible_rows).min(total.saturating_sub(visible_rows))
    } else {
        0
    };
    let end_idx = (start_idx + visible_rows).min(total);

    // 2. Micro-header aligned strictly to the 3-cell inset box with live `idx / total` counter.
    let counter_label = format!(" {} / {} ", selected + 1, total);
    let hdr_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Min(12),
            Constraint::Length(counter_label.chars().count() as u16 + 1),
        ])
        .split(inset_hdr);
    let mut cmd_hdr = vec![Span::styled(
        "  COMMANDS",
        Style::default()
            .fg(t.fg_dim)
            .add_modifier(Modifier::BOLD),
    )];
    if app.show_inline_hints {
        cmd_hdr.push(Span::styled(
            "   ↑↓ select  ·  Tab complete  ·  Enter run",
            Style::default().fg(t.border_muted),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(cmd_hdr)).style(Style::default().bg(t.bg_surface)),
        hdr_cols[0],
    );
    frame.render_widget(
        Paragraph::new(Line::styled(counter_label, Style::default().fg(t.fg_dim)))
            .right_aligned()
            .style(Style::default().bg(t.bg_surface)),
        hdr_cols[1],
    );

    // 3. Windowed architectural rows with accent selection rail, quiet category label, and shortcut.
    let row_w = inset_list.width as usize;
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(end_idx - start_idx);
    for (rel_i, &(cmd, desc)) in matches[start_idx..end_idx].iter().enumerate() {
        let abs_i = start_idx + rel_i;
        let is_sel = abs_i == selected;
        let row_bg = if is_sel { t.bg_selection } else { t.bg_surface };
        let (cat, shortcut) = slash_cmd_meta(cmd);

        let rail = if is_sel {
            Span::styled("▎ ", Style::default().fg(t.accent).bg(row_bg))
        } else {
            Span::styled("  ", Style::default().bg(row_bg))
        };
        let cat_span = Span::styled(
            format!("{cat} "),
            Style::default()
                .fg(if is_sel { t.accent } else { t.fg_dim })
                .bg(row_bg)
                .add_modifier(if is_sel {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                }),
        );
        let cmd_text = format!("{cmd:<11}");
        let cmd_span = Span::styled(
            cmd_text,
            Style::default()
                .fg(if is_sel { t.accent } else { t.fg_bright })
                .bg(row_bg)
                .add_modifier(Modifier::BOLD),
        );

        let right_chip = if !app.show_inline_hints || shortcut.is_empty() {
            String::new()
        } else {
            format!("  {shortcut} ")
        };
        let right_w = right_chip.chars().count();
        // Fixed prefix: `▎ ` (2) + `FIND ` (5) + `{cmd:<11}` (11) + `  ` (2) = 20 cols.
        let desc_budget = row_w.saturating_sub(20 + right_w + 1).max(8);
        let desc_trunc = truncate_line(desc, desc_budget);
        let desc_w = Span::raw(&desc_trunc).width();
        let used = 20 + desc_w + right_w;
        let fill_spaces = row_w.saturating_sub(used);

        let mut spans = vec![
            rail,
            cat_span,
            cmd_span,
            Span::styled("  ", Style::default().bg(row_bg)),
            Span::styled(
                desc_trunc,
                Style::default()
                    .fg(if is_sel { t.fg } else { t.fg_dim })
                    .bg(row_bg),
            ),
        ];
        if fill_spaces > 0 {
            spans.push(Span::styled(
                " ".repeat(fill_spaces),
                Style::default().bg(row_bg),
            ));
        }
        if !right_chip.is_empty() {
            spans.push(Span::styled(
                right_chip,
                Style::default()
                    .fg(if is_sel { t.accent } else { t.border_muted })
                    .bg(row_bg),
            ));
        }
        lines.push(Line::from(spans));
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(t.bg_surface)),
        inset_list,
    );
}

/// Elevated 3-row recessed input card aligned to the 3-cell horizontal grid,
/// featuring a full-height state-colored left rail (`▎`) and uniform surface padding.
fn draw_prompt_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let inset_x: u16 = 3;
    if area.width <= inset_x * 2 + 12 || area.height == 0 {
        return;
    }
    let inner_box = Rect {
        x: area.x.saturating_add(inset_x),
        y: area.y,
        width: area.width.saturating_sub(inset_x * 2),
        height: area.height,
    };

    let is_streaming = app.turns.iter().any(|turn| turn.streaming);
    // Consistent Omarchy focus rail: accent when actively typing, streaming, or screen-capturing,
    // and a calm muted accent tint while idle (no mode-switching rainbow colors).
    let rail_color = if !app.query.is_empty() || is_streaming || app.screen_context_text.is_some() {
        t.accent
    } else {
        ThemePalette::lerp(t.border_muted, t.accent, 0.35)
    };
    let surface_bg = t.bg_surface;

    let input_row = if area.height >= 3 {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(inner_box);
        let pad_row = Line::from(vec![Span::styled(
            "▎",
            Style::default().fg(rail_color).bg(surface_bg),
        )]);
        frame.render_widget(
            Paragraph::new(pad_row.clone()).style(Style::default().bg(surface_bg)),
            rows[0],
        );
        frame.render_widget(
            Paragraph::new(pad_row).style(Style::default().bg(surface_bg)),
            rows[2],
        );
        rows[1]
    } else {
        inner_box
    };

    let (hint_dot, right_hint) = match app.mode {
        UiMode::Chat if app.is_live_recall_open() => (
            None,
            if app.show_inline_hints {
                "↑↓ browse · Esc fold  ".to_string()
            } else {
                String::new()
            },
        ),
        UiMode::Chat if app.is_live_recall_peek() => (
            None,
            if app.show_inline_hints {
                "Enter ask  ".to_string()
            } else {
                String::new()
            },
        ),
        UiMode::Chat if !app.chat_auto_scroll && app.chat_max_scroll > 0 => (
            None,
            if app.show_inline_hints {
                format!("↑ {}/{} · PgDn bottom  ", app.chat_scroll, app.chat_max_scroll)
            } else {
                format!("↑ {}/{}  ", app.chat_scroll, app.chat_max_scroll)
            },
        ),
        UiMode::Chat if !app.turns.is_empty() => (
            None,
            format!(
                "{} turn{}  ",
                app.turns.len(),
                if app.turns.len() == 1 { "" } else { "s" }
            ),
        ),
        UiMode::Chat => (None, String::new()),
        UiMode::Search => {
            if area.height < 3 {
                if app.search_in_flight {
                    (Some(t.accent), "searching…  ".to_string())
                } else {
                    (None, String::new())
                }
            } else {
                match app.last_search_ms {
                    Some(ms) => (None, format!("{} hits · {ms}ms  ", app.items.len())),
                    None => (None, format!("{} hits  ", app.items.len())),
                }
            }
        }
        UiMode::History => {
            let n = app.filtered_history_threads().len();
            (None, format!("{n} chat{}  ", if n == 1 { "" } else { "s" }))
        }
        UiMode::Audit => {
            let n = app.filtered_audit_entries().len();
            (None, format!("{n} event{}  ", if n == 1 { "" } else { "s" }))
        }
        UiMode::Contacts => {
            let n = app.filtered_contacts().len();
            (None, format!("{n} contact{}  ", if n == 1 { "" } else { "s" }))
        }
        UiMode::Protocols => {
            let n = app.filtered_protocols().len();
            (None, format!("{n} recipe{}  ", if n == 1 { "" } else { "s" }))
        }
    };

    let hint_total_chars = right_hint.chars().count() + usize::from(hint_dot.is_some()) * 2;
    let hint_w = (hint_total_chars as u16).min(input_row.width / 3);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(12), Constraint::Length(hint_w)])
        .split(input_row);

    // Prefix `"▎  ❯ "` uses 5 terminal cells (`▎` + 2 spaces + `❯` + 1 space); reserve 1 gap col on right.
    let inner_width = cols[0].width.saturating_sub(6) as usize;
    let cursor_byte = app.query_byte_idx(app.cursor_pos);
    let prefix_before_cursor = &app.query[..cursor_byte];
    let cursor_col_total = Span::raw(prefix_before_cursor).width();
    let mut scroll_byte = 0usize;
    let mut scroll_cols = 0usize;
    if inner_width > 0 && cursor_col_total >= inner_width {
        let target_skip = cursor_col_total + 1 - inner_width;
        for (b_idx, ch) in prefix_before_cursor.char_indices() {
            if scroll_cols >= target_skip {
                scroll_byte = b_idx;
                break;
            }
            let mut buf = [0u8; 4];
            scroll_cols += Span::raw(&*ch.encode_utf8(&mut buf)).width();
            scroll_byte = b_idx + ch.len_utf8();
        }
    }
    let mut visible_query = String::new();
    let mut vis_cols = 0usize;
    for ch in app.query[scroll_byte..].chars() {
        let mut buf = [0u8; 4];
        let cw = Span::raw(&*ch.encode_utf8(&mut buf)).width();
        if vis_cols + cw > inner_width {
            break;
        }
        visible_query.push(ch);
        vis_cols += cw;
    }

    let placeholder = match app.mode {
        UiMode::Chat => {
            if app.turns.is_empty() {
                "Search files, emails & WhatsApp — or ask anything…"
            } else {
                "Ask a follow-up, search live, or type /help…"
            }
        }
        UiMode::Search => "Filter docs, mail, WhatsApp & drafts…",
        UiMode::History => "Filter saved chats by title, prompt, or answer…",
        UiMode::Audit => "Filter triggers by verb, command, /ok code, or trace…",
        UiMode::Contacts => "Filter contacts by name, email, handle, or alias…",
        UiMode::Protocols => {
            if app.show_inline_hints {
                "Filter recipes — or type a name + Ctrl+N to create…"
            } else {
                "Filter or name a recipe…"
            }
        }
    };

    let lead_glyph = if scroll_byte > 0 { "‹" } else { "❯" };
    let prompt_glyph_color = if scroll_byte > 0 { t.cyan } else { rail_color };
    let mut input_spans = vec![
        Span::styled(
            "▎  ",
            Style::default()
                .fg(rail_color)
                .bg(surface_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{lead_glyph} "),
            Style::default()
                .fg(prompt_glyph_color)
                .bg(surface_bg)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if app.query.is_empty() {
        input_spans.push(Span::styled(
            truncate_line(placeholder, inner_width.max(12)),
            Style::default().fg(t.fg_dim).bg(surface_bg),
        ));
    } else {
        input_spans.push(Span::styled(
            visible_query,
            Style::default().fg(t.fg_bright).bg(surface_bg),
        ));
    }

    frame.render_widget(
        Paragraph::new(Line::from(input_spans)).style(Style::default().bg(surface_bg)),
        cols[0],
    );

    let mut hint_spans = Vec::new();
    if let Some(dot_col) = hint_dot {
        hint_spans.push(Span::styled(
            "● ",
            Style::default().fg(dot_col).bg(surface_bg),
        ));
    }
    if !right_hint.is_empty() {
        hint_spans.push(Span::styled(
            right_hint,
            Style::default().fg(t.fg_dim).bg(surface_bg),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(hint_spans))
            .right_aligned()
            .style(Style::default().bg(surface_bg)),
        cols[1],
    );

    if !app.show_observability && cols[0].width >= 6 {
        let rel_cursor = cursor_col_total.saturating_sub(scroll_cols) as u16;
        let x = (cols[0].x + 5 + rel_cursor).min(cols[0].x + cols[0].width.saturating_sub(1));
        let y = cols[0].y;
        frame.set_cursor_position((x, y));
    }
}

/// Draws an inset floating vertical hairline (`│`) recessed 1 row at top and bottom.
fn draw_floating_vdivider(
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
fn draw_pane_micro_header(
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

fn short_path_display(raw: &str) -> String {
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

fn short_parent_dir(raw: &str) -> String {
    let short = short_path_display(raw);
    match short.rfind('/') {
        Some(0) => "/".into(),
        Some(idx) => format!("{}/", &short[..idx]),
        None => String::new(),
    }
}

/// Splits `"Alex Rivera <alex@example.com>"` -> `("Alex Rivera", Some("alex@example.com"))`
/// and strips noisy WhatsApp numeric JID suffixes like `" (100000000000001)"`.
fn clean_sender_parts(raw: &str) -> (String, Option<String>) {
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
fn format_compact_date(unix_secs: i64, with_time: bool) -> String {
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

fn format_scroll_badge(scroll: u16, max_scroll: u16) -> String {
    if max_scroll == 0 {
        return String::new();
    }
    let pct = ((scroll.min(max_scroll) as usize * 100) / max_scroll as usize).min(100);
    format!("↑↓ {pct}%")
}

/// Structured 2-line architectural navigation card shared across `/search`, `/history`, `/audit`,
/// `/contacts`, and `/protocols` left panes: uniform `▎` Omarchy accent rail on focus, quiet
/// `bg_selection` wash, exact display-width alignment, and 1-row breathing rhythm between cards.
struct NavCard {
    status_glyph: Option<(&'static str, ratatui::style::Color)>,
    tag: &'static str,
    title: String,
    right_meta: String,
    right_color: Option<ratatui::style::Color>,
    subtitle: Vec<(String, ratatui::style::Color)>,
}

/// Compact 1-line navigation row used inside the inline `Live Recall` drawer.
struct CompactNavRow {
    tag: &'static str,
    title: String,
    right_meta: String,
}

/// Strips raw Markdown markers, code-fence delimiters, horizontal rules, `*◆ omafind*` headers,
/// and `[YYYY-MM-DD HH:MM] Sender:` thread digest prefixes into clean 1-line prose for left-pane subtitles.
fn clean_preview_excerpt(raw: &str) -> String {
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

fn render_empty_left_pane(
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

fn draw_nav_card_list(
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

fn draw_compact_nav_list(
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

fn doc_format_badge(doc: &omafind_core::db::DocumentHit, t: &ThemePalette) -> (&'static str, ratatui::style::Color) {
    let ext = std::path::Path::new(&doc.path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdf" => ("PDF ", t.orange),
        "md" | "markdown" | "mdx" => ("MD  ", t.accent),
        "tex" => ("TEX ", t.magenta),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" => ("IMG ", t.magenta),
        "rs" => ("RS  ", t.orange),
        "py" => ("PY  ", t.yellow),
        "sh" | "bash" => ("SH  ", t.green),
        "ts" | "tsx" | "js" | "jsx" => ("TS  ", t.cyan),
        "lua" => ("LUA ", t.accent),
        "toml" | "yaml" | "yml" | "json" | "ini" | "conf" => ("CFG ", t.fg_dim),
        "sql" => ("SQL ", t.cyan),
        _ => match doc.source_type.as_str() {
            "pdf" => ("PDF ", t.orange),
            "markdown" => ("MD  ", t.accent),
            "latex" => ("TEX ", t.magenta),
            "image" => ("IMG ", t.magenta),
            "code" => ("CODE", t.cyan),
            _ => ("DOC ", t.accent),
        },
    }
}

fn session_channel_and_title(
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

fn audit_verb_and_clean_cmd(
    rec: &omafind_core::db::RemoteAuditRecord,
    t: &ThemePalette,
) -> (&'static str, ratatui::style::Color, String) {
    let v = rec.verb.trim();
    let (tag, col) = match v {
        "/ask" => ("ASK ", t.cyan),
        "/agy" => ("AGY ", t.magenta),
        "/sh" => ("SH  ", t.orange),
        "/run" => ("RUN ", t.yellow),
        "/ok" => ("OK  ", t.green),
        "/cancel" => ("CNCL", t.red),
        "/status" | "/help" | "/jobs" => ("SYS ", t.accent),
        _ => ("CMD ", t.accent),
    };
    let raw_cmd = rec.command_text.trim();
    let stripped = if !v.is_empty() && raw_cmd.len() > v.len() && raw_cmd.starts_with(v) {
        let rest = raw_cmd[v.len()..].trim_start();
        if rest.is_empty() {
            raw_cmd
        } else {
            rest
        }
    } else {
        raw_cmd
    };
    (tag, col, stripped.to_string())
}

fn audit_human_status_short(status: &str) -> &'static str {
    match status {
        "completed" => "Done",
        "running" | "received" => "Running",
        "awaiting_confirm" => "Awaiting /ok",
        "failed" => "Failed",
        "timed_out" => "Timed out",
        "killed" => "Killed",
        "cancelled" => "Cancelled",
        "ignored" => "Ignored",
        _ => "Event",
    }
}

fn draw_history_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Length(1),
            Constraint::Percentage(60),
        ])
        .split(area);

    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<_> = app.filtered_history_threads().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.history_selected.min(filtered.len() - 1)
    };
    let selected_thread = filtered.get(selected_idx).cloned();

    // Left pane: micro-header + refined 2-line session cards
    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let sess_detail = format!(
        "{} {}",
        filtered.len(),
        if filtered.len() == 1 { "chat" } else { "chats" }
    );
    let sess_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "SESSIONS",
        &sess_detail,
        &sess_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.history_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Loading saved chats…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            if app.query.trim().is_empty() {
                "No saved chats yet"
            } else {
                "No matching saved chats"
            },
            if app.query.trim().is_empty() {
                "Ask a question in Chat to start your history."
            } else if app.show_inline_hints {
                "Press Esc to clear filter."
            } else {
                ""
            },
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|th| {
                let (tag, _tag_col, clean_title) = session_channel_and_title(th, &t);
                let date_short = format_compact_date(th.updated_secs(), false);
                let is_current = th.id == app.chat_id;
                let turn_lbl = format!(
                    "{} turn{}",
                    th.turns.len(),
                    if th.turns.len() == 1 { "" } else { "s" }
                );
                let mut sub: Vec<(String, ratatui::style::Color)> =
                    vec![(turn_lbl, t.fg_dim)];
                if is_current {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push(("● active".into(), t.green));
                }
                let excerpt = th
                    .turns
                    .last()
                    .map(|tr| clean_preview_excerpt(&tr.answer))
                    .unwrap_or_default();
                if !excerpt.is_empty() {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((excerpt, t.fg_dim));
                }

                NavCard {
                    status_glyph: None,
                    tag,
                    title: clean_title,
                    right_meta: date_short,
                    right_color: None,
                    subtitle: sub,
                }
            })
            .collect();

        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    // Floating architectural vertical divider
    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    // Right pane: micro-header + full rendered conversation preview
    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);

    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut preview_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_thread
        .as_ref()
        .map(|th| format_compact_date(th.updated_secs(), true))
        .unwrap_or_default();

    if let Some(ref th) = selected_thread {
        let single_same_title = th.turns.len() == 1
            && th.title.trim().eq_ignore_ascii_case(th.turns[0].query.trim());
        if !single_same_title {
            push_wrapped_prefixed(
                &mut preview_lines,
                ("", Style::default()),
                ("", Style::default()),
                th.title.trim(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
                inner_w,
            );
        }
        let mut sub = vec![Span::styled(
            format!(
                "{} turn{}",
                th.turns.len(),
                if th.turns.len() == 1 { "" } else { "s" }
            ),
            Style::default().fg(t.fg_dim),
        )];
        if app.show_inline_hints {
            sub.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            sub.push(Span::styled("Enter", Style::default().fg(t.accent)));
            sub.push(Span::styled(" resume", Style::default().fg(t.fg_dim)));
            sub.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            sub.push(Span::styled("Ctrl+X", Style::default().fg(t.fg)));
            sub.push(Span::styled(" delete", Style::default().fg(t.fg_dim)));
        }
        if th.id == app.chat_id {
            sub.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            sub.push(Span::styled("● active", Style::default().fg(t.green)));
        }
        preview_lines.push(Line::from(sub));
        preview_lines.push(Line::styled(
            "─".repeat(inner_w.min(48)),
            Style::default().fg(t.border_muted),
        ));
        preview_lines.push(Line::raw(""));

        for (idx, turn) in th.turns.iter().enumerate() {
            if idx > 0 {
                preview_lines.push(Line::raw(""));
                preview_lines.push(Line::styled(
                    "─".repeat(inner_w.min(48)),
                    Style::default().fg(t.border_muted),
                ));
                preview_lines.push(Line::raw(""));
            }
            push_wrapped_prefixed(
                &mut preview_lines,
                (
                    "❯ ",
                    Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                ),
                ("  ", Style::default()),
                turn.query.trim(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
                inner_w,
            );
            if let Some(ref plan) = turn.plan {
                render_plan_progress_card(
                    &mut preview_lines,
                    plan,
                    false,
                    app.show_tool_details,
                    app.show_inline_hints,
                    None,
                    &t,
                    inner_w,
                );
            } else if app.show_tool_details && !turn.tool_steps.is_empty() {
                preview_lines.push(Line::raw(""));
                for step in &turn.tool_steps {
                    let (done_verb, _) = human_tool_label(&step.tool);
                    let (icon, icon_col) = if step.ok {
                        ("✓ ", t.green)
                    } else {
                        ("✗ ", t.red)
                    };
                    let mut spans = vec![
                        Span::raw(" "),
                        Span::styled(icon, Style::default().fg(icon_col)),
                        Span::styled(done_verb, Style::default().fg(t.fg_dim)),
                    ];
                    if let Some(ref sum) = step.summary {
                        spans.push(Span::styled(
                            format!("  {sum}"),
                            Style::default().fg(if step.ok { t.fg } else { t.red }),
                        ));
                    }
                    if let Some(ms) = step.elapsed_ms.filter(|&m| m > 0) {
                        spans.push(Span::styled(
                            format!("  {ms}ms"),
                            Style::default().fg(t.border_muted),
                        ));
                    }
                    preview_lines.push(Line::from(spans));
                }
            }
            preview_lines.push(Line::raw(""));
            render_markdown_lines(&mut preview_lines, &turn.answer, &t, inner_w);

            // Quiet per-turn metadata strip (no decorative sparkle glyph)
            let mut meta: Vec<Span<'static>> = Vec::new();
            let route = if turn.route_label.is_empty() {
                "saved"
            } else {
                turn.route_label.as_str()
            };
            meta.push(Span::styled(route.to_string(), Style::default().fg(t.fg_dim)));
            if !turn.model_label.is_empty() && !route.contains("zero-llm") {
                meta.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
                meta.push(Span::styled(
                    turn.model_label.clone(),
                    Style::default().fg(t.fg_dim),
                ));
            }
            if turn.plan.is_none() && !turn.tool_steps.is_empty() {
                let n = turn.tool_steps.len();
                meta.push(Span::styled(
                    format!(" · {n} step{}", if n == 1 { "" } else { "s" }),
                    Style::default().fg(t.fg_dim),
                ));
            }
            if let Some(ms) = turn.elapsed_ms {
                let dur = if ms >= 1000 {
                    format!(" · {:.1}s", ms as f64 / 1000.0)
                } else {
                    format!(" · {ms}ms")
                };
                meta.push(Span::styled(dur, Style::default().fg(t.fg_dim)));
            }
            let src_n = turn.local_sources.len() + turn.web_sources.len();
            if src_n > 0 {
                meta.push(Span::styled(
                    format!(" · {src_n} source{}", if src_n == 1 { "" } else { "s" }),
                    Style::default().fg(t.fg_dim),
                ));
            }
            if app.show_inline_hints && turn.plan.is_none() && !turn.tool_steps.is_empty() {
                let hint = if app.show_tool_details {
                    "  ·  Ctrl+T hide trace"
                } else {
                    "  ·  Ctrl+T trace"
                };
                meta.push(Span::styled(hint, Style::default().fg(t.border_muted)));
            }
            preview_lines.push(Line::from(meta));
        }
    } else {
        preview_lines.push(Line::raw(""));
        preview_lines.push(Line::styled(
            if app.show_inline_hints {
                "Select a saved conversation to inspect or press Enter to resume."
            } else {
                "Select a saved conversation to inspect."
            },
            Style::default().fg(t.fg_dim),
        ));
        preview_lines.push(Line::styled(
            "All chats are stored encrypted at rest in SQLCipher index.db.",
            Style::default().fg(t.border_muted),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "TRANSCRIPT",
        &header_detail,
        preview_lines,
        &mut app.history_preview_scroll,
        &mut app.history_preview_max_scroll,
        &t,
    );
}

fn audit_status_badge(status: &str, t: &ThemePalette) -> (&'static str, &'static str, ratatui::style::Color) {
    // Pure single-cell geometric glyphs so terminal monospace columns align across every font.
    match status {
        "completed" => ("✓", "COMPLETED", t.green),
        "running" | "received" => ("◐", "RUNNING", t.accent),
        "awaiting_confirm" => ("◆", "AWAITING /OK", t.yellow),
        "failed" => ("✗", "FAILED", t.red),
        "timed_out" => ("!", "TIMED OUT", t.red),
        "killed" => ("▪", "KILLED", t.red),
        "cancelled" => ("–", "CANCELLED", t.fg_dim),
        "ignored" => ("·", "IGNORED", t.fg_dim),
        _ => ("•", "EVENT", t.fg_dim),
    }
}

fn format_audit_duration(elapsed_ms: Option<u64>) -> String {
    match elapsed_ms {
        Some(ms) if ms >= 60_000 => format!("{}m {}s", ms / 60_000, (ms % 60_000) / 1000),
        Some(ms) if ms >= 1000 => format!("{:.1}s", ms as f64 / 1000.0),
        Some(ms) => format!("{ms}ms"),
        None => String::new(),
    }
}

fn draw_audit_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Length(1),
            Constraint::Percentage(60),
        ])
        .split(area);

    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<_> = app.filtered_audit_entries().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.audit_selected.min(filtered.len() - 1)
    };
    let selected_entry = filtered.get(selected_idx).cloned();

    // Left pane: micro-header + 2-line WhatsApp trigger cards
    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let trig_detail = match app.audit_status_filter() {
        Some(st) => format!("{} · {st}", filtered.len()),
        None => format!(
            "{} {}",
            filtered.len(),
            if filtered.len() == 1 {
                "trigger"
            } else {
                "triggers"
            }
        ),
    };
    let trig_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "WHATSAPP TRIGGERS",
        &trig_detail,
        &trig_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.audit_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Loading Command Centre audit log…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            if app.query.trim().is_empty() && app.audit_status_filter().is_none() {
                "No WhatsApp Command Centre triggers yet"
            } else {
                "No matching audit entries"
            },
            if app.query.trim().is_empty() && app.audit_status_filter().is_none() {
                "Send /status or /ask <q> to yourself on WhatsApp to test."
            } else if app.show_inline_hints {
                "Press Esc to clear filter or Tab to switch status."
            } else {
                ""
            },
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|rec| {
                let (icon, _, st_col) = audit_status_badge(&rec.status, &t);
                let (verb_tag, _verb_col, clean_cmd) = audit_verb_and_clean_cmd(rec, &t);
                let time_short = format_compact_date(rec.created_at, true);

                let mut sub: Vec<(String, ratatui::style::Color)> = vec![(
                    audit_human_status_short(&rec.status).to_string(),
                    st_col,
                )];
                if let Some(ref code) = rec.challenge_code {
                    if rec.status == "awaiting_confirm" {
                        sub.push((" · ".into(), t.border_muted));
                        sub.push((format!("reply /ok {code}"), t.yellow));
                    }
                }
                if let Some(ref cid) = rec.conversation_id {
                    let is_chat = cid.starts_with("wa-")
                        || cid.starts_with("chat-")
                        || rec.verb.starts_with("/ask");
                    let (tag, col) = if is_chat {
                        let short = cid
                            .strip_prefix("wa-")
                            .or_else(|| cid.strip_prefix("chat-"))
                            .unwrap_or(cid.as_str());
                        (format!("chat:{}", &short[..short.len().min(8)]), t.cyan)
                    } else {
                        let short = cid.split('-').next().unwrap_or(cid.as_str());
                        (format!("agy:{short}"), t.magenta)
                    };
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((tag, col));
                }
                if let Some(ref job) = rec.job_id {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((job.clone(), t.fg_dim));
                }
                let dur = format_audit_duration(rec.elapsed_ms);
                if !dur.is_empty() {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((dur, t.fg_dim));
                }
                if !rec.trace_steps.is_empty() {
                    let n = rec.trace_steps.len();
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((
                        format!("{n} step{}", if n == 1 { "" } else { "s" }),
                        t.fg_dim,
                    ));
                }

                NavCard {
                    status_glyph: Some((icon, st_col)),
                    tag: verb_tag,
                    title: clean_cmd,
                    right_meta: time_short,
                    right_color: None,
                    subtitle: sub,
                }
            })
            .collect();

        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    // Right pane: micro-header + structured trigger / trace / response inspector
    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);

    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_entry
        .as_ref()
        .map(|r| format_unix_local(r.created_at))
        .unwrap_or_default();

    if let Some(ref rec) = selected_entry {
        let (icon, label, st_col) = audit_status_badge(&rec.status, &t);
        let mut hdr_spans = vec![
            Span::styled(
                format!("{icon} {label}"),
                Style::default()
                    .fg(st_col)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                rec.verb.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        let dur = format_audit_duration(rec.elapsed_ms);
        if !dur.is_empty() {
            hdr_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            hdr_spans.push(Span::styled(dur, Style::default().fg(t.fg_dim)));
        }
        detail_lines.push(Line::from(hdr_spans));
        detail_lines.push(Line::raw(""));

        push_meta_kv(
            &mut detail_lines,
            "Received",
            &format_unix_local(rec.created_at),
            Style::default().fg(t.fg),
            st_col,
            &t,
            inner_w,
        );
        if rec.updated_at != rec.created_at {
            push_meta_kv(
                &mut detail_lines,
                "Updated",
                &format_unix_local(rec.updated_at),
                Style::default().fg(t.fg_dim),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        if !rec.wa_message_id.is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "WA Msg ID",
                &rec.wa_message_id,
                Style::default().fg(t.fg_dim),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        if let Some(ref code) = rec.challenge_code {
            push_meta_kv(
                &mut detail_lines,
                "Gate Code",
                &format!("/ok {code}"),
                Style::default().fg(t.yellow),
                t.yellow,
                &t,
                inner_w,
            );
        }
        if let Some(ref cid) = rec.confirm_msg_id {
            push_meta_kv(
                &mut detail_lines,
                "Confirm ID",
                cid,
                Style::default().fg(t.green),
                t.green,
                &t,
                inner_w,
            );
        }
        if let Some(ref job) = rec.job_id {
            push_meta_kv(
                &mut detail_lines,
                "Job ID",
                job,
                Style::default().fg(t.cyan),
                t.cyan,
                &t,
                inner_w,
            );
        }
        if let Some(ref cid) = rec.conversation_id {
            let is_chat = cid.starts_with("wa-")
                || cid.starts_with("chat-")
                || rec.verb.starts_with("/ask");
            if is_chat {
                push_meta_kv(
                    &mut detail_lines,
                    "Thread",
                    &format!("{cid}  (resumable in /history)"),
                    Style::default().fg(t.cyan),
                    t.cyan,
                    &t,
                    inner_w,
                );
            } else {
                push_meta_kv(
                    &mut detail_lines,
                    "Agy Resume",
                    &format!("agy -r {cid}"),
                    Style::default().fg(t.magenta),
                    t.magenta,
                    &t,
                    inner_w,
                );
            }
        }

        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "TRIGGER",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        ));
        push_wrapped_prefixed(
            &mut detail_lines,
            (
                "❯ ",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            ("  ", Style::default()),
            rec.command_text.trim(),
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
            inner_w,
        );

        if !rec.trace_steps.is_empty() {
            detail_lines.push(Line::raw(""));
            detail_lines.push(Line::styled(
                format!("EXECUTION TRACE ({})", rec.trace_steps.len()),
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            ));
            let last_idx = rec.trace_steps.len() - 1;
            for (idx, step) in rec.trace_steps.iter().enumerate() {
                let branch = if idx == last_idx { "└─ " } else { "├─ " };
                let cont_conn = if idx == last_idx { "   " } else { "│  " };
                let step_col = if step.contains("✗") || step.contains("failed") || step.contains("error") {
                    t.red
                } else if step.contains("✓") || step.contains("completed") || step.contains("Confirmed") {
                    t.green
                } else if step.contains("Awaiting") || step.contains("/ok") {
                    t.yellow
                } else {
                    t.fg
                };
                push_wrapped_prefixed(
                    &mut detail_lines,
                    (branch, Style::default().fg(t.border_muted)),
                    (cont_conn, Style::default().fg(t.border_muted)),
                    step,
                    Style::default().fg(step_col),
                    inner_w,
                );
            }
        }

        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "─".repeat(inner_w.min(48)),
            Style::default().fg(t.border_muted),
        ));
        detail_lines.push(Line::styled(
            "OUTBOUND RESPONSE",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        ));
        detail_lines.push(Line::raw(""));
        if rec.response_text.trim().is_empty() {
            detail_lines.push(Line::styled(
                "(no outbound reply recorded yet)",
                Style::default().fg(t.fg_dim),
            ));
        } else {
            render_markdown_lines(&mut detail_lines, &rec.response_text, &t, inner_w);
        }
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "Select a WhatsApp trigger to inspect its /ok gate, execution trace, and response.",
            Style::default().fg(t.fg_dim),
        ));
        detail_lines.push(Line::styled(
            "Every event is redacted for secrets and stored encrypted in SQLCipher index.db.",
            Style::default().fg(t.border_muted),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "AUDIT DETAIL",
        &header_detail,
        detail_lines,
        &mut app.audit_preview_scroll,
        &mut app.audit_preview_max_scroll,
        &t,
    );
}

fn contact_channel_badge(
    c: &omafind_core::db::ContactSummary,
    t: &ThemePalette,
) -> (&'static str, &'static str, ratatui::style::Color) {
    let has_mail = c.channels.iter().any(|ch| ch == "email");
    let has_wa = c.channels.iter().any(|ch| ch == "whatsapp");
    if has_mail && has_wa {
        ("2CH ", "EMAIL + WHATSAPP", t.accent)
    } else if has_wa {
        ("WA  ", "WHATSAPP", t.green)
    } else if AppState::is_automated_contact(c) {
        ("AUTO", "AUTOMATED", t.fg_dim)
    } else {
        ("MAIL", "EMAIL", t.cyan)
    }
}

fn draw_contacts_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Length(1),
            Constraint::Percentage(60),
        ])
        .split(area);

    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<_> = app.filtered_contacts().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.contacts_selected.min(filtered.len() - 1)
    };
    let selected_contact = filtered.get(selected_idx).cloned();

    // Left pane: micro-header + 2-line contact cards
    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let list_detail = format!("{} · {}", filtered.len(), app.contacts_filter_label());
    let list_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "CONTACTS",
        &list_detail,
        &list_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.contacts_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Loading contact directory…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            if app.query.trim().is_empty() && app.contacts_filter_idx == 0 {
                "No contacts indexed yet"
            } else {
                "No matching contacts"
            },
            if app.query.trim().is_empty() && app.contacts_filter_idx == 0 {
                "Sync Email or WhatsApp to build your unified contact graph."
            } else if app.show_inline_hints {
                "Press Esc to clear filter or Tab to switch channel tab."
            } else {
                ""
            },
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|c| {
                let (tag, _, _tag_col) = contact_channel_badge(c, &t);
                let time_short = if c.last_seen > 0 {
                    format_compact_date(c.last_seen, false)
                } else {
                    String::new()
                };
                let mut sub: Vec<(String, ratatui::style::Color)> = Vec::new();
                if let Some(primary) = c.emails.first().or_else(|| c.handles.first()) {
                    sub.push((primary.clone(), t.fg_dim));
                    let extra = c.emails.len().saturating_sub(1);
                    if extra > 0 {
                        sub.push((format!(" +{extra}"), t.border_muted));
                    }
                } else {
                    sub.push((c.channels.join(", "), t.fg_dim));
                }
                sub.push((" · ".into(), t.border_muted));
                sub.push((
                    format!(
                        "{} msg{}",
                        c.message_count,
                        if c.message_count == 1 { "" } else { "s" }
                    ),
                    t.fg_dim,
                ));
                if let Some(alias) = c.aliases.first() {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((format!("@{alias}"), t.yellow));
                }

                NavCard {
                    status_glyph: None,
                    tag,
                    title: c.display_name.clone(),
                    right_meta: time_short,
                    right_color: None,
                    subtitle: sub,
                }
            })
            .collect();

        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    // Right pane: micro-header + structured contact card + recent messages
    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);

    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_contact
        .as_ref()
        .filter(|c| c.last_seen > 0)
        .map(|c| format!("last seen {}", format_unix_local(c.last_seen)))
        .unwrap_or_default();

    if let Some(ref c) = selected_contact {
        let (_, badge_lbl, badge_col) = contact_channel_badge(c, &t);
        detail_lines.push(Line::from(vec![
            Span::styled(
                c.display_name.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                badge_lbl,
                Style::default()
                    .fg(badge_col)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        detail_lines.push(Line::raw(""));

        push_meta_kv(
            &mut detail_lines,
            "Channels",
            &c.channels.join(" · "),
            Style::default().fg(t.fg),
            badge_col,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Messages",
            &format!("{} indexed", c.message_count),
            Style::default().fg(t.fg),
            t.border_muted,
            &t,
            inner_w,
        );
        if c.last_seen > 0 {
            push_meta_kv(
                &mut detail_lines,
                "Last seen",
                &format_unix_local(c.last_seen),
                Style::default().fg(t.fg_dim),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        if !c.aliases.is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "Aliases",
                &c.aliases.join(", "),
                Style::default().fg(t.yellow),
                t.yellow,
                &t,
                inner_w,
            );
        }

        if !c.emails.is_empty() {
            detail_lines.push(Line::raw(""));
            detail_lines.push(Line::styled(
                format!("EMAIL ADDRESSES ({})", c.emails.len()),
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            ));
            for em in &c.emails {
                push_wrapped_prefixed(
                    &mut detail_lines,
                    ("  · ", Style::default().fg(t.cyan)),
                    ("    ", Style::default()),
                    em,
                    Style::default().fg(t.fg_bright),
                    inner_w,
                );
            }
        }

        if !c.handles.is_empty() {
            detail_lines.push(Line::raw(""));
            detail_lines.push(Line::styled(
                format!("WHATSAPP HANDLES ({})", c.handles.len()),
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            ));
            for h in &c.handles {
                push_wrapped_prefixed(
                    &mut detail_lines,
                    ("  · ", Style::default().fg(t.green)),
                    ("    ", Style::default()),
                    h,
                    Style::default().fg(t.fg_bright),
                    inner_w,
                );
            }
        }

        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "─".repeat(inner_w.min(48)),
            Style::default().fg(t.border_muted),
        ));
        detail_lines.push(Line::styled(
            "RECENT MESSAGES",
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        ));
        detail_lines.push(Line::raw(""));
        if app.contacts_recent_loading {
            detail_lines.push(Line::styled(
                "Loading recent messages…",
                Style::default().fg(t.fg_dim),
            ));
        } else if app.contacts_recent_messages.is_empty() {
            detail_lines.push(Line::styled(
                if app.show_inline_hints {
                    "No recent messages matched directly — press Enter to search all folders."
                } else {
                    "No recent messages matched directly."
                },
                Style::default().fg(t.fg_dim),
            ));
        } else {
            for hit in &app.contacts_recent_messages {
                let (ch_lbl, ch_col) = if hit.connector == "whatsapp" {
                    ("WA", t.green)
                } else {
                    ("MAIL", t.cyan)
                };
                let date_str = format_compact_date(hit.sent_at, true);
                let title_src = if !hit.subject.trim().is_empty() {
                    hit.subject.trim()
                } else {
                    hit.chat_or_folder.trim()
                };
                let row_spans = vec![
                    Span::styled(
                        format!("{ch_lbl:<4} "),
                        Style::default().fg(ch_col).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("{date_str:<11} "), Style::default().fg(t.fg_dim)),
                    Span::styled(title_src.to_string(), Style::default().fg(t.fg_bright)),
                ];
                push_prewrapped_spans(&mut detail_lines, row_spans, inner_w, 5);
                if !hit.snippet.trim().is_empty() {
                    let clean_snip = hit
                        .snippet
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !clean_snip.is_empty() {
                        push_wrapped_prefixed(
                            &mut detail_lines,
                            ("     ", Style::default()),
                            ("     ", Style::default()),
                            &clean_snip,
                            Style::default().fg(t.fg_dim),
                            inner_w,
                        );
                    }
                }
            }
        }

        if app.show_inline_hints {
            detail_lines.push(Line::raw(""));
            push_wrapped_prefixed(
                &mut detail_lines,
                ("", Style::default()),
                ("", Style::default()),
                "Enter searches messages · Ctrl+Y copies card · [contacts.aliases] in config.toml",
                Style::default().fg(t.border_muted),
                inner_w,
            );
        }
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "Select a contact to inspect emails, WhatsApp handles, aliases, and recent messages.",
            Style::default().fg(t.fg_dim),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "CONTACT DETAIL",
        &header_detail,
        detail_lines,
        &mut app.contacts_preview_scroll,
        &mut app.contacts_preview_max_scroll,
        &t,
    );
}

fn draw_protocols_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Length(1),
            Constraint::Percentage(60),
        ])
        .split(area);

    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<_> = app.filtered_protocols().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.protocols_selected.min(filtered.len() - 1)
    };
    let selected_proto = filtered.get(selected_idx).cloned();

    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let list_detail = format!(
        "{} recipe{}",
        filtered.len(),
        if filtered.len() == 1 { "" } else { "s" }
    );
    let list_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "PROTOCOLS",
        &list_detail,
        &list_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.protocols_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Loading protocol recipes…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            if app.query.trim().is_empty() {
                "No protocol recipes installed yet"
            } else {
                "No matching protocol recipes"
            },
            if !app.show_inline_hints {
                ""
            } else if app.query.trim().is_empty() {
                "Type a name above and press Ctrl+N to create & edit your first recipe."
            } else {
                "Press Ctrl+N to create this recipe in $EDITOR, or Esc to clear."
            },
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|p| {
                let last_run = app
                    .protocols_runs
                    .iter()
                    .find(|r| r.protocol_name == p.name);
                let step_lbl = format!(
                    "{} step{}",
                    p.steps.len(),
                    if p.steps.len() == 1 { "" } else { "s" }
                );
                let right_meta = last_run
                    .map(|r| format_compact_date(r.updated_at, false))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| step_lbl.clone());
                let mut sub: Vec<(String, ratatui::style::Color)> = Vec::new();
                if !p.description.trim().is_empty() {
                    sub.push((p.description.trim().to_string(), t.fg_dim));
                } else {
                    sub.push((step_lbl, t.fg_dim));
                }
                if !p.triggers.is_empty() {
                    sub.push((" · ".into(), t.border_muted));
                    sub.push((p.triggers[0].clone(), t.cyan));
                }

                NavCard {
                    status_glyph: None,
                    tag: "TOML",
                    title: p.name.clone(),
                    right_meta,
                    right_color: None,
                    subtitle: sub,
                }
            })
            .collect();
        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    // Right pane: structured pipeline summary + syntax-clean TOML preview + recent runs
    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);

    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_proto
        .as_ref()
        .map(|p| short_path_display(&p.file_path))
        .unwrap_or_default();

    if let Some(ref p) = selected_proto {
        let validation_err = app
            .protocols_raw_tomls
            .get(&p.file_path)
            .and_then(|raw| omafind_core::protocols::validate_protocol_toml(raw).err());
        let (badge_lbl, badge_col) = if validation_err.is_some() {
            ("INVALID TOML", t.red)
        } else {
            ("PROTOCOL", t.yellow)
        };
        detail_lines.push(Line::from(vec![
            Span::styled(
                p.name.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                badge_lbl,
                Style::default()
                    .fg(badge_col)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        detail_lines.push(Line::raw(""));

        if !p.description.trim().is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "Summary",
                p.description.trim(),
                Style::default().fg(t.fg),
                badge_col,
                &t,
                inner_w,
            );
        }
        if !p.file_path.trim().is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "File",
                &short_path_display(&p.file_path),
                Style::default().fg(t.fg_dim),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        if !p.triggers.is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "Triggers",
                &p.triggers.join(", "),
                Style::default().fg(t.cyan),
                t.cyan,
                &t,
                inner_w,
            );
        }
        if !p.inputs.media.trim().is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "Inputs",
                &format!(
                    "media={} ({}m window)",
                    p.inputs.media.trim(),
                    p.inputs.media_window_mins
                ),
                Style::default().fg(t.fg),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        if let Some(ref err) = validation_err {
            push_meta_kv(
                &mut detail_lines,
                "Error",
                err,
                Style::default().fg(t.red),
                t.red,
                &t,
                inner_w,
            );
        }

        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            format!("PIPELINE STEPS ({})", p.steps.len()),
            Style::default()
                .fg(t.fg_dim)
                .add_modifier(Modifier::BOLD),
        ));
        for (i, s) in p.steps.iter().enumerate() {
            let lbl = s.label.as_deref().unwrap_or(&s.id);
            let target = s
                .dest
                .as_deref()
                .or(s.subject.as_deref())
                .or(s.action.as_deref())
                .or(s.protocol.as_deref())
                .unwrap_or("");
            let mut spans = vec![
                Span::styled(format!("  {}. ", i + 1), Style::default().fg(t.accent)),
                Span::styled(
                    format!("[{}] ", s.op.as_str()),
                    Style::default().fg(t.yellow).add_modifier(Modifier::BOLD),
                ),
                Span::styled(lbl.to_string(), Style::default().fg(t.fg_bright)),
            ];
            if !target.trim().is_empty() {
                spans.push(Span::styled(
                    format!("  → {}", target.trim()),
                    Style::default().fg(t.fg_dim),
                ));
            }
            push_prewrapped_spans(&mut detail_lines, spans, inner_w, 5);
        }

        let my_runs: Vec<_> = app
            .protocols_runs
            .iter()
            .filter(|r| r.protocol_name == p.name)
            .take(4)
            .collect();
        if !my_runs.is_empty() {
            detail_lines.push(Line::raw(""));
            detail_lines.push(Line::styled(
                "RECENT RUNS",
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            ));
            for r in my_runs {
                let ts = format_compact_date(r.updated_at, true);
                let (st_glyph, st_col) = match r.status.as_str() {
                    "completed" => ("✓", t.green),
                    "failed" => ("✗", t.red),
                    "awaiting_approval" => ("◆", t.yellow),
                    _ => ("·", t.fg_dim),
                };
                let clean_sum = r
                    .summary
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .replace("**", "")
                    .replace('`', "");
                let spans = vec![
                    Span::styled(format!("  {st_glyph} "), Style::default().fg(st_col)),
                    Span::styled(format!("{ts:<11} "), Style::default().fg(t.fg_dim)),
                    Span::styled(format!("{}  ", r.status), Style::default().fg(st_col)),
                    Span::styled(clean_sum, Style::default().fg(t.fg_dim)),
                ];
                push_prewrapped_spans(&mut detail_lines, spans, inner_w, 4);
            }
        }

        if let Some(raw) = app.protocols_raw_tomls.get(&p.file_path) {
            detail_lines.push(Line::raw(""));
            detail_lines.push(Line::styled(
                "─".repeat(inner_w.min(48)),
                Style::default().fg(t.border_muted),
            ));
            detail_lines.push(Line::styled(
                if app.show_inline_hints {
                    "RECIPE TOML  (Enter / Ctrl+E opens in $EDITOR)"
                } else {
                    "RECIPE TOML"
                },
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            ));
            detail_lines.push(Line::raw(""));
            for (ln, line_text) in raw.lines().enumerate() {
                let trim = line_text.trim_start();
                let txt_col = if trim.starts_with('#') {
                    t.fg_dim
                } else if trim.starts_with('[') {
                    t.yellow
                } else {
                    t.fg
                };
                push_code_gutter_line(
                    &mut detail_lines,
                    ln + 1,
                    3,
                    vec![Span::styled(
                        line_text.to_string(),
                        Style::default().fg(txt_col),
                    )],
                    t.border_muted,
                    &t,
                    inner_w,
                );
            }
        }
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            if app.show_inline_hints {
                "Select a protocol recipe to inspect its steps and TOML, or type a name + Ctrl+N."
            } else {
                "Select a protocol recipe to inspect its steps and TOML."
            },
            Style::default().fg(t.fg_dim),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "PROTOCOL DETAIL",
        &header_detail,
        detail_lines,
        &mut app.protocols_preview_scroll,
        &mut app.protocols_preview_max_scroll,
        &t,
    );
}

fn draw_main_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let panes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(42),
            Constraint::Length(1),
            Constraint::Percentage(58),
        ])
        .split(area);

    app.last_layout.search_list = panes[0];
    app.last_layout.search_preview = panes[2];
    draw_results_list(frame, app, panes[0], false);
    draw_floating_vdivider(frame, panes[1], t.border_muted, t.bg);
    draw_preview_pane(frame, app, panes[2], false);
}

fn draw_results_list(
    frame: &mut Frame<'_>,
    app: &mut AppState,
    area: Rect,
    inline_recall: bool,
) {
    let t = app.theme;
    let bg = t.bg;
    let sel_idx = if app.items.is_empty() {
        0
    } else {
        app.selected.min(app.items.len() - 1)
    };
    app.mail_filter_hitboxes.clear();

    let list_area = if inline_recall {
        area
    } else if app.scope == ScopeTab::Mail && !app.sources_view {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(2),
            ])
            .split(area);
        let hit_n = app.non_ask_hits().len();
        let total_n = app.mail_total_count.max(hit_n);
        let acct_lbl = app.mail_account_filter_label();
        let detail = if app.configured_mail_accounts.len() > 1 {
            format!("{total_n} total · {acct_lbl}")
        } else {
            format!("{total_n} {}", if total_n == 1 { "email" } else { "emails" })
        };
        let load_suffix = if app.mail_loading_more { " · loading…" } else { "" };
        let right = match (app.items.is_empty(), app.last_search_ms) {
            (false, Some(ms)) => format!(
                "{} / {}{load_suffix} · {ms}ms",
                sel_idx + 1,
                app.items.len()
            ),
            (false, _) => format!("{} / {}{load_suffix}", sel_idx + 1, app.items.len()),
            (true, Some(ms)) => format!("{ms}ms"),
            (true, None) => String::new(),
        };
        draw_pane_micro_header(
            frame,
            rows[0],
            "MAIL",
            &detail,
            &right,
            3,
            2,
            &t,
            bg,
        );
        let compact_tabs = rows[1].width < 60;
        let lead_pad: u16 = if compact_tabs { 2 } else { 3 };
        let gap: u16 = if compact_tabs { 1 } else { 2 };
        let mut f_spans = vec![Span::raw(" ".repeat(lead_pad as usize))];
        let mut cursor_x = rows[1].x + lead_pad;
        for (idx, tab) in MailFilterTab::ALL.iter().copied().enumerate() {
            if idx > 0 {
                f_spans.push(Span::raw(" ".repeat(gap as usize)));
                cursor_x = cursor_x.saturating_add(gap);
            }
            let active = tab == app.mail_filter;
            let st = if active {
                Style::default()
                    .fg(t.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t.fg_dim)
            };
            let label = if compact_tabs {
                tab.short_label()
            } else {
                tab.label()
            };
            let pill_w = Span::raw(label).width() as u16;
            app.mail_filter_hitboxes
                .push((rows[1].y, cursor_x, cursor_x.saturating_add(pill_w), tab));
            cursor_x = cursor_x.saturating_add(pill_w);
            f_spans.push(Span::styled(label, st));
        }
        if app.show_inline_hints {
            let hint = "←→/Ctrl+B";
            let hint_w = hint.chars().count() as u16;
            if cursor_x + hint_w + 3 <= rows[1].x + rows[1].width {
                let pad = (rows[1].x + rows[1].width)
                    .saturating_sub(cursor_x + hint_w + 2) as usize;
                f_spans.push(Span::raw(" ".repeat(pad)));
                f_spans.push(Span::styled(hint, Style::default().fg(t.border_muted)));
            }
        }
        frame.render_widget(
            Paragraph::new(Line::from(f_spans)).style(Style::default().bg(bg)),
            rows[1],
        );
        rows[2]
    } else {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(2)])
            .split(area);
        let hit_n = app.non_ask_hits().len();
        let (title, detail) = if app.sources_view {
            (
                "SOURCES",
                if app.show_inline_hints {
                    format!("{hit_n} from this answer · Esc back")
                } else {
                    format!("{hit_n} from this answer")
                },
            )
        } else {
            let hdr = match app.scope {
                ScopeTab::Apps => "APPS",
                ScopeTab::Docs => "DOCS",
                ScopeTab::Images => "IMAGES",
                ScopeTab::WhatsApp => "WHATSAPP",
                ScopeTab::Drafts => "DRAFTS",
                ScopeTab::All | ScopeTab::Mail => "RESULTS",
            };
            (
                hdr,
                format!("{hit_n} {}", if hit_n == 1 { "match" } else { "matches" }),
            )
        };
        let right = match (app.items.is_empty(), app.last_search_ms) {
            (false, Some(ms)) if !app.sources_view => {
                format!("{} / {} · {ms}ms", sel_idx + 1, app.items.len())
            }
            (false, _) => format!("{} / {}", sel_idx + 1, app.items.len()),
            (true, Some(ms)) => format!("{ms}ms"),
            (true, None) => String::new(),
        };
        draw_pane_micro_header(frame, rows[0], title, &detail, &right, 3, 2, &t, bg);
        rows[1]
    };

    if app.items.is_empty() {
        render_empty_left_pane(
            frame,
            list_area,
            "No matching results",
            if app.show_inline_hints {
                "Try another query, switch scope (Tab), or Esc for Chat."
            } else {
                ""
            },
            &t,
            bg,
        );
        return;
    }

    if inline_recall {
        let compact_rows: Vec<CompactNavRow> = app
            .items
            .iter()
            .map(|item| build_compact_result_row(item, &t, app.show_inline_hints))
            .collect();
        draw_compact_nav_list(frame, list_area, &compact_rows, sel_idx, &t, bg);
    } else {
        let cards: Vec<NavCard> = app
            .items
            .iter()
            .map(|item| build_detailed_result_card(item, &t, app.show_inline_hints))
            .collect();
        draw_nav_card_list(frame, list_area, &cards, sel_idx, &t, bg);
    }
}

fn build_compact_result_row(
    item: &ResultItem,
    t: &ThemePalette,
    show_hints: bool,
) -> CompactNavRow {
    match item {
        ResultItem::AskAi { query } => CompactNavRow {
            tag: "ASK ",
            title: format!("Ask \"{query}\""),
            right_meta: if show_hints { "Enter".into() } else { String::new() },
        },
        ResultItem::App(m) => {
            let right_meta = if m.launch_count > 0 {
                format!("{}×", m.launch_count)
            } else if m.app.is_webapp {
                "web".into()
            } else if show_hints {
                "Enter".into()
            } else {
                String::new()
            };
            CompactNavRow {
                tag: m.app.compact_badge(),
                title: m.app.name.clone(),
                right_meta,
            }
        }
        ResultItem::Draft(entry) => {
            let tag = if entry.draft.connector == "whatsapp" {
                "WADR"
            } else {
                "DRFT"
            };
            let to = truncate_line(&entry.draft.to.join(", "), 18);
            CompactNavRow {
                tag,
                title: entry.draft.display_title(),
                right_meta: to,
            }
        }
        ResultItem::Document(doc) => {
            let (tag, _) = doc_format_badge(doc, t);
            CompactNavRow {
                tag,
                title: doc.title.clone(),
                right_meta: format!("L{}", doc.start_line),
            }
        }
        ResultItem::Message(msg) => {
            let tag = if msg.connector == "whatsapp" {
                "WA  "
            } else {
                match msg.mail_category.as_str() {
                    "personal" => "CORE",
                    "receipt" => "RCPT",
                    "newsletter" => "NEWS",
                    "automated" => "UPDT",
                    "promo" => "PRMO",
                    _ => "MAIL",
                }
            };
            let raw_title = if msg.subject.trim().is_empty() {
                &msg.chat_or_folder
            } else {
                &msg.subject
            };
            let (clean_t, _) = clean_sender_parts(raw_title);
            CompactNavRow {
                tag,
                title: clean_t,
                right_meta: format_compact_date(msg.sent_at, false),
            }
        }
        ResultItem::Artifact(art) => {
            let clean_t = art
                .title
                .trim()
                .strip_prefix("[WA]")
                .map(str::trim_start)
                .unwrap_or(art.title.trim())
                .to_string();
            CompactNavRow {
                tag: "CHAT",
                title: clean_t,
                right_meta: format_compact_date(art.updated_at, false),
            }
        }
    }
}

fn build_detailed_result_card(
    item: &ResultItem,
    t: &ThemePalette,
    show_hints: bool,
) -> NavCard {
    match item {
        ResultItem::AskAi { query } => NavCard {
            status_glyph: None,
            tag: "ASK ",
            title: format!("Ask \"{query}\""),
            right_meta: if show_hints { "Enter".into() } else { String::new() },
            right_color: Some(t.accent),
            subtitle: vec![(
                "Synthesize answer across local index & web".into(),
                t.fg_dim,
            )],
        },
        ResultItem::App(m) => {
            let desc = if !m.app.comment.is_empty() {
                m.app.comment.clone()
            } else if !m.app.generic_name.is_empty() {
                m.app.generic_name.clone()
            } else if !m.app.categories.is_empty() {
                m.app.categories.iter().take(2).cloned().collect::<Vec<_>>().join(" · ")
            } else {
                m.app.id.clone()
            };
            let right_meta = if m.launch_count > 0 {
                format!("{}×", m.launch_count)
            } else if m.app.is_webapp {
                "web".into()
            } else if m.app.terminal {
                "term".into()
            } else {
                "app".into()
            };
            NavCard {
                status_glyph: None,
                tag: m.app.compact_badge(),
                title: m.app.name.clone(),
                right_meta,
                right_color: Some(if m.launch_count > 0 { t.accent } else { t.fg_dim }),
                subtitle: vec![(desc, t.fg_dim)],
            }
        }
        ResultItem::Draft(entry) => {
            let is_wa = entry.draft.connector == "whatsapp";
            let (tag, col) = if is_wa {
                ("WADR", t.green)
            } else {
                ("DRFT", t.yellow)
            };
            let to_str = entry.draft.to.join(", ");
            let mut sub = vec![(format!("→ {to_str}"), t.fg_dim)];
            let excerpt = clean_preview_excerpt(&entry.draft.body);
            if !excerpt.is_empty() {
                sub.push((" · ".into(), t.border_muted));
                sub.push((excerpt, t.fg_dim));
            }
            NavCard {
                status_glyph: None,
                tag,
                title: entry.draft.display_title(),
                right_meta: entry.draft.status.clone(),
                right_color: Some(col),
                subtitle: sub,
            }
        }
        ResultItem::Document(doc) => {
            let (tag, _) = doc_format_badge(doc, t);
            let dir = short_parent_dir(&doc.path);
            let excerpt = clean_preview_excerpt(&doc.snippet);
            let mut sub = Vec::new();
            if !dir.is_empty() {
                sub.push((dir, t.fg_dim));
            }
            if !excerpt.is_empty() {
                if !sub.is_empty() {
                    sub.push((" · ".into(), t.border_muted));
                }
                sub.push((excerpt, t.fg_dim));
            }
            NavCard {
                status_glyph: None,
                tag,
                title: doc.title.clone(),
                right_meta: format!("L{}", doc.start_line),
                right_color: None,
                subtitle: sub,
            }
        }
        ResultItem::Message(msg) => {
            let tag = if msg.connector == "whatsapp" {
                "WA  "
            } else {
                match msg.mail_category.as_str() {
                    "personal" => "CORE",
                    "receipt" => "RCPT",
                    "newsletter" => "NEWS",
                    "automated" => "UPDT",
                    "promo" => "PRMO",
                    _ => "MAIL",
                }
            };
            let raw_title = if msg.subject.trim().is_empty() {
                &msg.chat_or_folder
            } else {
                &msg.subject
            };
            let (clean_title, _) = clean_sender_parts(raw_title);
            let (sender_name, _) = clean_sender_parts(&msg.sender);
            let excerpt = if msg.connector == "whatsapp" {
                match msg.snippet.trim() {
                    "[Image]" => "◻ photo".to_string(),
                    "[Sticker]" => "◻ sticker".to_string(),
                    "[Video]" => "◻ video".to_string(),
                    "[Audio]" => "◻ audio".to_string(),
                    "[Document]" => "◻ file".to_string(),
                    _ if msg.snippet.contains("https://") => {
                        let urls = crate::link_preview::extract_public_https_urls(&msg.snippet);
                        if let Some(first_url) =
                            urls.first().filter(|u| msg.snippet.trim() == u.as_str())
                        {
                            if let Some((dom, maybe_t)) =
                                crate::link_preview::load_cached_link_meta(first_url)
                            {
                                maybe_t.unwrap_or(dom)
                            } else {
                                crate::link_preview::clean_display_url(first_url)
                            }
                        } else {
                            clean_preview_excerpt(&msg.snippet)
                        }
                    }
                    _ => clean_preview_excerpt(&msg.snippet),
                }
            } else {
                clean_preview_excerpt(&msg.snippet)
            };
            let mut sub = Vec::new();
            if !sender_name.is_empty() && !sender_name.eq_ignore_ascii_case(&clean_title) {
                sub.push((sender_name, t.fg));
            }
            if !excerpt.is_empty() {
                if !sub.is_empty() {
                    sub.push((" · ".into(), t.border_muted));
                }
                sub.push((excerpt, t.fg_dim));
            }
            NavCard {
                status_glyph: None,
                tag,
                title: clean_title,
                right_meta: format_compact_date(msg.sent_at, false),
                right_color: None,
                subtitle: sub,
            }
        }
        ResultItem::Artifact(art) => {
            let is_wa = art.id.contains("wa-") || art.title.trim().starts_with("[WA]");
            let tag = if is_wa { "WA  " } else { "CHAT" };
            let clean_t = art
                .title
                .trim()
                .strip_prefix("[WA]")
                .map(str::trim_start)
                .unwrap_or(art.title.trim())
                .to_string();
            let excerpt = clean_preview_excerpt(&art.snippet);
            let sub = if excerpt.is_empty() {
                vec![("Saved conversation".into(), t.fg_dim)]
            } else {
                vec![(excerpt, t.fg_dim)]
            };
            NavCard {
                status_glyph: None,
                tag,
                title: clean_t,
                right_meta: format_compact_date(art.updated_at, false),
                right_color: None,
                subtitle: sub,
            }
        }
    }
}

fn draw_preview_pane(frame: &mut Frame<'_>, app: &mut AppState, area: Rect, inline_recall: bool) {
    let t = app.theme;
    let bg = t.bg;
    let pad_x: u16 = 3;

    let (header_area, body_area) = if inline_recall {
        (None, area)
    } else {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(2)])
            .split(area);
        (Some(rows[0]), rows[1])
    };

    let inner_width = body_area.width.saturating_sub(pad_x * 2).max(16) as usize;
    let use_sixel =
        app.image_picker.protocol_type() != ratatui_image::picker::ProtocolType::Halfblocks;
    let font_size = app.image_picker.font_size();

    // Dedicated native-graphics inspector path (Sixel in `foot`, automatic Halfblocks fallback)
    // so the graphical image stays pinned cleanly above scrollable OCR metadata without clipping.
    if let PreviewContent::Image {
        title,
        path,
        sensitivity,
        loaded,
        ocr_text,
    } = app.preview.clone()
    {
        let detail = format!(
            "{}x{} · {} · {}",
            loaded.orig_width,
            loaded.orig_height,
            loaded.format_label,
            crate::img_render::format_human_bytes(loaded.size_bytes)
        );
        let needs_new_proto = app
            .preview_image_state
            .as_ref()
            .is_none_or(|(k, _)| k != &path);
        if needs_new_proto {
            let proto = app.image_picker.new_resize_protocol((*loaded.image).clone());
            app.preview_image_state = Some((path.clone(), proto));
        }

        frame.render_widget(Block::default().style(Style::default().bg(bg)), body_area);
        let pad_top: u16 = if inline_recall { 0 } else { 1 };
        let padded = Rect {
            x: body_area.x.saturating_add(pad_x),
            y: body_area.y.saturating_add(pad_top),
            width: body_area.width.saturating_sub(pad_x * 2).max(1),
            height: body_area.height.saturating_sub(pad_top + 1).max(1),
        };

        let (sens_label, sens_color) = if sensitivity.contains("private") {
            ("private", t.yellow)
        } else {
            ("workspace", t.accent)
        };
        let title_lines = vec![
            Line::from(vec![
                Span::styled(
                    title,
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("  ·  ", Style::default().fg(t.border_muted)),
                Span::styled(sens_label, Style::default().fg(sens_color)),
            ]),
            Line::styled(short_path_display(&path), Style::default().fg(t.fg_dim)),
            Line::styled(
                "─".repeat(inner_width.min(48)),
                Style::default().fg(t.border_muted),
            ),
        ];

        let img_rows = if padded.height >= 12 {
            ((padded.height.saturating_sub(4) as f32) * 0.62)
                .round()
                .clamp(6.0, 22.0) as u16
        } else {
            padded.height.saturating_sub(4).max(3)
        };
        let sections = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(img_rows),
                Constraint::Min(2),
            ])
            .split(padded);

        frame.render_widget(Paragraph::new(title_lines).style(Style::default().bg(bg)), sections[0]);

        if let Some((_, ref mut proto)) = app.preview_image_state {
            let img_widget = ratatui_image::StatefulImage::default().resize(
                ratatui_image::Resize::Fit(Some(ratatui_image::FilterType::Triangle)),
            );
            frame.render_stateful_widget(img_widget, sections[1], proto);
        }

        let mut meta_lines = Vec::new();
        if app.show_inline_hints {
            meta_lines.push(Line::raw(""));
            meta_lines.push(Line::styled(
                "Enter opens in image viewer · Ctrl+Y copies path + OCR",
                Style::default().fg(t.fg_dim),
            ));
        }
        if !ocr_text.trim().is_empty() {
            meta_lines.push(Line::raw(""));
            for line in ocr_text.lines() {
                meta_lines.push(Line::styled(line.to_string(), Style::default().fg(t.fg)));
            }
        }
        let wrapped_total = count_wrapped_lines(&meta_lines, inner_width);
        let vis_h = sections[2].height.max(1) as usize;
        app.preview_max_scroll = wrapped_total.saturating_sub(vis_h).min(u16::MAX as usize) as u16;
        app.preview_scroll = app.preview_scroll.min(app.preview_max_scroll);

        if let Some(h_area) = header_area {
            let scroll_badge = format_scroll_badge(app.preview_scroll, app.preview_max_scroll);
            draw_pane_micro_header(
                frame,
                h_area,
                "IMAGE",
                &detail,
                &scroll_badge,
                3,
                3,
                &t,
                bg,
            );
        }

        frame.render_widget(
            Paragraph::new(meta_lines)
                .style(Style::default().bg(bg))
                .wrap(Wrap { trim: false })
                .scroll((app.preview_scroll, 0)),
            sections[2],
        );
        return;
    }

    let pad_top: u16 = if inline_recall { 0 } else { 1 };
    let fast_sig = preview_fast_sig(
        &app.preview,
        app.confirm_send_draft_id.as_deref(),
        app.mail_expand_quotes,
        app.show_inline_hints,
    );
    let cache_hit = app.preview_render_cache.as_ref().is_some_and(|c| {
        c.seq == app.preview_seq
            && c.fast_sig == fast_sig
            && c.inner_width == inner_width
            && c.use_sixel == use_sixel
            && c.font_size == font_size
            && c.bg == bg
            && c.inline_recall == inline_recall
    });
    if !cache_hit {
        let built = build_preview_lines(
            &app.preview,
            app.confirm_send_draft_id.as_deref(),
            inner_width,
            inline_recall,
            app.mail_expand_quotes,
            app.show_inline_hints,
            bg,
            &t,
        );
        let wrapped_total = count_wrapped_lines(&built.lines, inner_width);
        let preview_slot_ys: Vec<usize> = built
            .preview_slots
            .iter()
            .map(|slot| {
                let prefix_end = slot.rel_line_idx.min(built.lines.len());
                count_wrapped_lines(&built.lines[..prefix_end], inner_width)
            })
            .collect();
        app.preview_render_cache = Some(crate::state::PreviewRenderCache {
            seq: app.preview_seq,
            fast_sig,
            inner_width,
            use_sixel,
            font_size,
            bg,
            inline_recall,
            header_kind: built.header_kind,
            header_detail: built.header_detail,
            lines: built.lines,
            preview_slots: built.preview_slots,
            preview_slot_ys,
            wrapped_total,
        });
    }

    let cached = app
        .preview_render_cache
        .as_ref()
        .expect("preview render cache populated");
    let header_kind = cached.header_kind;
    let header_detail = cached.header_detail.clone();
    let wrapped_total = cached.wrapped_total;
    let lines = cached.lines.clone();
    let preview_slots = cached.preview_slots.clone();
    let preview_slot_ys = cached.preview_slot_ys.clone();

    let block = Block::default()
        .style(Style::default().bg(bg))
        .padding(Padding::new(pad_x, pad_x, pad_top, 1));
    let visible_height = body_area
        .height
        .saturating_sub(pad_top + 1)
        .max(1) as usize;
    app.preview_max_scroll = wrapped_total
        .saturating_sub(visible_height)
        .min(u16::MAX as usize) as u16;
    app.preview_scroll = app.preview_scroll.min(app.preview_max_scroll);

    if let Some(h_area) = header_area {
        let scroll_badge = format_scroll_badge(app.preview_scroll, app.preview_max_scroll);
        draw_pane_micro_header(
            frame,
            h_area,
            header_kind,
            &header_detail,
            &scroll_badge,
            3,
            3,
            &t,
            bg,
        );
    }

    let para = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((app.preview_scroll, 0));
    frame.render_widget(para, body_area);

    if !preview_slots.is_empty() || app.last_sixel_signature != 0 {
        render_scroll_safe_sixel_slots(
            frame,
            app,
            body_area,
            pad_x,
            pad_top,
            app.preview_scroll,
            visible_height,
            preview_slot_ys,
            preview_slots,
            use_sixel,
        );
    }
}

struct BuiltPreviewLines {
    header_kind: &'static str,
    header_detail: String,
    lines: Vec<Line<'static>>,
    preview_slots: Vec<crate::state::ChatImageSlot>,
}

fn preview_fast_sig(
    preview: &PreviewContent,
    confirm_send_draft_id: Option<&str>,
    mail_expand_quotes: bool,
    show_inline_hints: bool,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    confirm_send_draft_id.hash(&mut h);
    mail_expand_quotes.hash(&mut h);
    show_inline_hints.hash(&mut h);
    match preview {
        PreviewContent::Empty => 0u8.hash(&mut h),
        PreviewContent::Loading(s) => {
            1u8.hash(&mut h);
            s.hash(&mut h);
        }
        PreviewContent::Document {
            title,
            path,
            start_line,
            end_line,
            total_lines,
            body,
            ..
        } => {
            2u8.hash(&mut h);
            title.hash(&mut h);
            path.hash(&mut h);
            start_line.hash(&mut h);
            end_line.hash(&mut h);
            total_lines.hash(&mut h);
            body.len().hash(&mut h);
        }
        PreviewContent::Image { path, .. } => {
            3u8.hash(&mut h);
            path.hash(&mut h);
        }
        PreviewContent::Thread {
            thread_id,
            connector,
            title,
            messages,
            images,
            link_thumbs,
        } => {
            4u8.hash(&mut h);
            thread_id.hash(&mut h);
            connector.hash(&mut h);
            title.hash(&mut h);
            messages.len().hash(&mut h);
            if let Some(last) = messages.last() {
                last.id.hash(&mut h);
                last.sent_at.hash(&mut h);
            }
            images.len().hash(&mut h);
            link_thumbs.len().hash(&mut h);
            for lt in link_thumbs {
                lt.url.hash(&mut h);
                lt.title.hash(&mut h);
                lt.description.hash(&mut h);
            }
        }
        PreviewContent::Draft(e) => {
            5u8.hash(&mut h);
            e.draft.draft_id.hash(&mut h);
            e.draft.created_at.hash(&mut h);
            e.draft.status.hash(&mut h);
            e.draft.to.hash(&mut h);
            e.draft.cc.hash(&mut h);
            e.draft.subject.hash(&mut h);
            e.draft.attachments.hash(&mut h);
            e.draft.body.hash(&mut h);
            e.challenge.hash(&mut h);
        }
        PreviewContent::App(m) => {
            9u8.hash(&mut h);
            m.app.id.hash(&mut h);
            m.launch_count.hash(&mut h);
            m.last_launched.hash(&mut h);
        }
        PreviewContent::Artifact(a) => {
            6u8.hash(&mut h);
            a.id.hash(&mut h);
            a.updated_at.hash(&mut h);
            a.snippet.len().hash(&mut h);
        }
        PreviewContent::ScreenContext { label, body } => {
            7u8.hash(&mut h);
            label.hash(&mut h);
            body.len().hash(&mut h);
        }
        PreviewContent::Error(err) => {
            8u8.hash(&mut h);
            err.hash(&mut h);
        }
    }
    h.finish()
}

#[allow(clippy::too_many_arguments)]
fn build_preview_lines(
    preview: &PreviewContent,
    confirm_send_draft_id: Option<&str>,
    inner_width: usize,
    inline_recall: bool,
    mail_expand_quotes: bool,
    show_inline_hints: bool,
    bg: ratatui::style::Color,
    t: &ThemePalette,
) -> BuiltPreviewLines {
    let mut header_kind = "INSPECTOR";
    let mut header_detail = String::new();
    let preview_slots: Vec<crate::state::ChatImageSlot> = Vec::new();
    let lines: Vec<Line<'static>> = match preview {
        PreviewContent::Empty => {
            let mut out = vec![
                Line::raw(""),
                Line::styled(
                    "Select any document, email, WhatsApp thread, or draft to inspect.",
                    Style::default().fg(t.fg_dim),
                ),
            ];
            if show_inline_hints {
                out.push(Line::styled(
                    "Press Enter to open or Esc to return to conversational Chat.",
                    Style::default().fg(t.border_muted),
                ));
            }
            out
        }
        PreviewContent::Loading(label) => vec![
            Line::raw(""),
            Line::styled(format!("Loading {label}…"), Style::default().fg(t.fg_dim)),
        ],
        PreviewContent::Image { .. } => Vec::new(),
        PreviewContent::Document {
            title,
            path,
            sensitivity,
            start_line,
            end_line,
            total_lines,
            body,
        } => {
            header_kind = "DOCUMENT";
            header_detail = format!("L{start_line}–{end_line} / {total_lines}");
            let (sens_label, sens_color) = if sensitivity.contains("private") {
                ("private", t.yellow)
            } else {
                ("workspace", t.accent)
            };
            let mut out = vec![
                Line::from(vec![
                    Span::styled(
                        title.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("  ·  ", Style::default().fg(t.border_muted)),
                    Span::styled(sens_label, Style::default().fg(sens_color)),
                ]),
                Line::styled(short_path_display(path), Style::default().fg(t.fg_dim)),
                Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ),
                Line::raw(""),
            ];

            let is_markdown = path.ends_with(".md") || path.ends_with(".markdown");
            if is_markdown {
                render_markdown_lines(&mut out, body, t, inner_width);
            } else {
                let gutter_bar = lerp_color(bg, t.border_muted, 0.55);
                for (i, l) in body.lines().enumerate() {
                    let code_spans: Vec<Span<'static>> =
                        if let Some(hl) = crate::code_render::highlight_line_for_path(path, l, t) {
                            hl.into_iter()
                                .map(|(tok, st)| Span::styled(tok, st))
                                .collect()
                        } else {
                            vec![Span::styled(l.to_string(), Style::default().fg(t.fg))]
                        };
                    push_code_gutter_line(
                        &mut out,
                        start_line + i,
                        4,
                        code_spans,
                        gutter_bar,
                        t,
                        inner_width,
                    );
                }
            }
            out
        }
        PreviewContent::Thread {
            connector,
            title,
            messages,
            link_thumbs,
            ..
        } => {
            let is_wa = connector == "whatsapp";
            let (badge, accent) = if is_wa {
                ("WHATSAPP", t.green)
            } else {
                ("EMAIL", t.cyan)
            };
            let (clean_title, _) = clean_sender_parts(title);
            header_kind = badge;
            header_detail = format!(
                "{clean_title}  ·  {} message{}",
                messages.len(),
                if messages.len() == 1 { "" } else { "s" }
            );

            if !is_wa {
                return BuiltPreviewLines {
                    header_kind,
                    header_detail,
                    lines: crate::email_render::render_email_thread_lines(
                        &clean_title,
                        messages,
                        inner_width,
                        mail_expand_quotes,
                        show_inline_hints,
                        t,
                        |ts| format_compact_date(ts, true),
                    ),
                    preview_slots,
                };
            }

            let mut out: Vec<Line<'static>> = Vec::new();
            if inline_recall {
                out.push(Line::from(vec![
                    Span::styled(
                        clean_title,
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  ·  {badge}"),
                        Style::default().fg(t.fg_dim),
                    ),
                ]));
                out.push(Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ));
                out.push(Line::raw(""));
            }

            for (idx, m) in messages.iter().rev().enumerate() {
                // `get_thread` returns messages oldest-first; after `.rev()`, `idx == 0` is latest.
                let is_latest = idx == 0;
                let (sender_name, sender_addr) = clean_sender_parts(&m.sender);
                let ts = format_compact_date(m.sent_at, true);

                let mut hdr = vec![
                    if is_latest {
                        Span::styled("▎ ", Style::default().fg(accent))
                    } else {
                        Span::raw("  ")
                    },
                    Span::styled(
                        sender_name,
                        Style::default()
                            .fg(if is_latest { t.fg_bright } else { t.fg })
                            .add_modifier(if is_latest {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                ];
                if let Some(addr) = sender_addr {
                    hdr.push(Span::styled(
                        format!("  {addr}"),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                if !ts.is_empty() {
                    hdr.push(Span::styled(
                        format!("  ·  {ts}"),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                out.push(Line::from(hdr));

                let trimmed_body = m.body_text.trim();
                let unquoted_body: String = if is_wa {
                    m.body_text
                        .lines()
                        .filter(|l| !l.trim_start().starts_with('>'))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                };
                let mut urls = if is_wa && unquoted_body.contains("https://") {
                    crate::link_preview::extract_public_https_urls(&unquoted_body)
                } else {
                    Vec::new()
                };
                if urls.len() > 1 {
                    let mut seen_clean: Vec<String> = Vec::with_capacity(urls.len());
                    urls.retain(|u| {
                        let c = crate::link_preview::clean_display_url(u);
                        if seen_clean.contains(&c) {
                            false
                        } else {
                            seen_clean.push(c);
                            true
                        }
                    });
                }
                let pure_url_msg = urls.len() == 1 && trimmed_body == urls[0];
                let is_media_tag = matches!(
                    trimmed_body,
                    "[Image]" | "[Sticker]" | "[Video]" | "[Audio]" | "[Document]"
                );
                let hide_raw_img_tag = is_wa && is_media_tag;

                if !hide_raw_img_tag && !pure_url_msg {
                    let body_col = if is_latest { t.fg } else { t.fg_dim };
                    let quote_bar_style = Style::default().fg(t.border_muted);
                    let quote_text_style = Style::default().fg(t.fg_dim);
                    let body_style = Style::default().fg(body_col);
                    let mut prev_blank = false;
                    for bl in m.body_text.lines() {
                        let trimmed = bl.trim_end();
                        if trimmed.is_empty() {
                            if !prev_blank {
                                out.push(Line::raw(""));
                                prev_blank = true;
                            }
                        } else if is_wa && urls.iter().any(|u| u == trimmed.trim()) {
                            continue;
                        } else if !is_wa
                            && trimmed.trim().len() >= 6
                            && trimmed
                                .trim()
                                .chars()
                                .all(|c| matches!(c, '-' | '=' | '_' | '─'))
                        {
                            prev_blank = false;
                            out.push(Line::from(vec![
                                Span::raw("  "),
                                Span::styled(
                                    "─".repeat(inner_width.saturating_sub(2).min(36)),
                                    quote_bar_style,
                                ),
                            ]));
                        } else if let Some(q_after) = trimmed.trim_start().strip_prefix('>') {
                            prev_blank = false;
                            let q_clean = clean_urls_in_line(q_after.trim_start());
                            if q_clean.is_empty() {
                                out.push(Line::from(vec![
                                    Span::raw("  "),
                                    Span::styled("│", quote_bar_style),
                                ]));
                            } else {
                                push_wrapped_prefixed(
                                    &mut out,
                                    ("  │ ", quote_bar_style),
                                    ("  │ ", quote_bar_style),
                                    &q_clean,
                                    quote_text_style,
                                    inner_width,
                                );
                            }
                        } else {
                            prev_blank = false;
                            let cleaned = clean_urls_in_line(trimmed);
                            push_wrapped_prefixed(
                                &mut out,
                                ("  ", Style::default()),
                                ("  ", Style::default()),
                                &cleaned,
                                body_style,
                                inner_width,
                            );
                        }
                    }
                }

                for att_path in &m.attachments {
                    let fname = std::path::Path::new(att_path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("");
                    let tag_label = if !fname.is_empty() && !fname.starts_with("whatsapp_") {
                        format!("◻ {fname}")
                    } else {
                        "◻ photo".to_string()
                    };
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(tag_label, Style::default().fg(accent)),
                    ]));
                }

                if is_wa && !urls.is_empty() {
                    let title_style = Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD);
                    let meta_style = Style::default().fg(t.fg_dim);
                    for url in &urls {
                        let clean_u = crate::link_preview::clean_display_url(url);
                        if let Some(lt) = link_thumbs.iter().find(|t| &t.url == url) {
                            let heading = lt.title.as_deref().unwrap_or(&clean_u);
                            push_wrapped_prefixed(
                                &mut out,
                                ("  ↗ ", title_style),
                                ("    ", title_style),
                                heading,
                                title_style,
                                inner_width,
                            );
                            let mut sub_meta = String::new();
                            if let Some(ref site) = lt.site_name {
                                if !site.eq_ignore_ascii_case(&lt.domain) {
                                    sub_meta.push_str(site);
                                    sub_meta.push_str(" · ");
                                }
                            }
                            sub_meta.push_str(&clean_u);
                            push_wrapped_prefixed(
                                &mut out,
                                ("    ", meta_style),
                                ("    ", meta_style),
                                &sub_meta,
                                meta_style,
                                inner_width,
                            );
                            if let Some(ref desc) = lt.description {
                                if lt.title.as_deref() != Some(desc.as_str()) {
                                    push_wrapped_prefixed(
                                        &mut out,
                                        ("    ", meta_style),
                                        ("    ", meta_style),
                                        desc,
                                        meta_style,
                                        inner_width,
                                    );
                                }
                            }
                        } else {
                            push_wrapped_prefixed(
                                &mut out,
                                ("  ↗ ", meta_style),
                                ("    ", meta_style),
                                &clean_u,
                                meta_style,
                                inner_width,
                            );
                        }
                    }
                } else if is_wa && m.attachments.is_empty() && is_media_tag {
                    let placeholder = match trimmed_body {
                        "[Sticker]" => "◻ sticker",
                        "[Video]" => "◻ video",
                        "[Audio]" => "◻ audio",
                        "[Document]" => "◻ file",
                        _ => "◻ photo",
                    };
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(placeholder, Style::default().fg(t.fg_dim)),
                    ]));
                }
                out.push(Line::raw(""));
            }
            out
        }
        PreviewContent::Draft(entry) => {
            let d = &entry.draft;
            let is_wa = d.connector == "whatsapp";
            let rail_col = if is_wa { t.green } else { t.yellow };
            header_kind = if is_wa { "WHATSAPP DRAFT" } else { "EMAIL DRAFT" };
            header_detail = d.status.clone();
            let mut out = vec![Line::from(vec![
                Span::styled(
                    d.display_title(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled("  ·  ", Style::default().fg(t.border_muted)),
                Span::styled(
                    d.status.clone(),
                    Style::default().fg(rail_col).add_modifier(Modifier::BOLD),
                ),
            ])];
            out.push(Line::raw(""));
            push_meta_kv(
                &mut out,
                if is_wa { "JID" } else { "To" },
                &d.to.join(", "),
                Style::default().fg(t.fg_bright),
                rail_col,
                t,
                inner_width,
            );
            if !d.cc.is_empty() {
                push_meta_kv(
                    &mut out,
                    "Cc",
                    &d.cc.join(", "),
                    Style::default().fg(t.fg),
                    rail_col,
                    t,
                    inner_width,
                );
            }
            if !d.attachments.is_empty() {
                let files: Vec<String> =
                    d.attachments.iter().map(|a| short_path_display(a)).collect();
                push_meta_kv(
                    &mut out,
                    "Files",
                    &files.join(", "),
                    Style::default().fg(t.fg),
                    rail_col,
                    t,
                    inner_width,
                );
            }
            push_meta_kv(
                &mut out,
                "ID",
                &d.draft_id,
                Style::default().fg(t.fg_dim),
                t.border_muted,
                t,
                inner_width,
            );
            out.push(Line::styled(
                "─".repeat(inner_width.min(48)),
                Style::default().fg(t.border_muted),
            ));
            out.push(Line::raw(""));
            for l in d.body.lines() {
                if l.trim().is_empty() {
                    out.push(Line::raw(""));
                } else {
                    push_wrapped_prefixed(
                        &mut out,
                        ("", Style::default()),
                        ("", Style::default()),
                        l.trim_end(),
                        Style::default().fg(t.fg),
                        inner_width,
                    );
                }
            }
            if confirm_send_draft_id == Some(d.draft_id.as_str()) {
                out.push(Line::raw(""));
                out.push(Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ));
                let confirm_msg = if is_wa {
                    "Press Ctrl+S again to CONFIRM WhatsApp send, or Esc to cancel."
                } else {
                    "Press Ctrl+S again to CONFIRM SMTP send, or Esc to cancel."
                };
                out.push(Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(rail_col)),
                    Span::styled(
                        confirm_msg,
                        Style::default()
                            .fg(rail_col)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            } else if show_inline_hints {
                out.push(Line::raw(""));
                out.push(Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ));
                out.push(Line::from(vec![
                    Span::styled("Ctrl+E", Style::default().fg(t.accent)),
                    Span::styled(" edit in $EDITOR  ·  ", Style::default().fg(t.fg_dim)),
                    Span::styled("Ctrl+S", Style::default().fg(t.green)),
                    Span::styled(" send  ·  ", Style::default().fg(t.fg_dim)),
                    Span::styled("Ctrl+X", Style::default().fg(t.red)),
                    Span::styled(" discard", Style::default().fg(t.fg_dim)),
                ]));
            }
            out
        }
        PreviewContent::App(m) => {
            let col = if m.app.is_webapp { t.cyan } else { t.green };
            header_kind = if m.app.is_webapp { "WEB APP" } else { "APPLICATION" };
            header_detail = m.app.id.clone();
            let mut out = vec![
                Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(col)),
                    Span::styled(
                        m.app.name.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]),
                Line::raw(""),
            ];
            push_meta_kv(
                &mut out,
                "Type",
                m.app.kind_label(),
                Style::default().fg(col),
                col,
                t,
                inner_width,
            );
            if !m.app.generic_name.is_empty() && m.app.generic_name != m.app.name {
                push_meta_kv(
                    &mut out,
                    "Role",
                    &m.app.generic_name,
                    Style::default().fg(t.fg),
                    t.border_muted,
                    t,
                    inner_width,
                );
            }
            if !m.app.comment.is_empty() {
                push_meta_kv(
                    &mut out,
                    "About",
                    &m.app.comment,
                    Style::default().fg(t.fg),
                    t.border_muted,
                    t,
                    inner_width,
                );
            }
            if !m.app.categories.is_empty() {
                push_meta_kv(
                    &mut out,
                    "Tags",
                    &m.app.categories.join(" · "),
                    Style::default().fg(t.fg_dim),
                    t.border_muted,
                    t,
                    inner_width,
                );
            }
            if !m.app.exec.is_empty() {
                push_meta_kv(
                    &mut out,
                    "Exec",
                    &m.app.exec,
                    Style::default().fg(t.fg_dim),
                    t.border_muted,
                    t,
                    inner_width,
                );
            }
            push_meta_kv(
                &mut out,
                "Desktop",
                &short_path_display(&m.app.path),
                Style::default().fg(t.fg_dim),
                t.border_muted,
                t,
                inner_width,
            );
            if m.launch_count > 0 {
                let last_str = format_compact_date(m.last_launched, false);
                let usage = if last_str.is_empty() {
                    format!("{} launch{}", m.launch_count, if m.launch_count == 1 { "" } else { "es" })
                } else {
                    format!(
                        "{} launch{} · last {last_str}",
                        m.launch_count,
                        if m.launch_count == 1 { "" } else { "es" }
                    )
                };
                push_meta_kv(
                    &mut out,
                    "History",
                    &usage,
                    Style::default().fg(t.accent),
                    t.border_muted,
                    t,
                    inner_width,
                );
            }
            if show_inline_hints {
                out.push(Line::raw(""));
                out.push(Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ));
                out.push(Line::from(vec![
                    Span::styled("Enter", Style::default().fg(col).add_modifier(Modifier::BOLD)),
                    Span::styled(" launch via uwsm-app  ·  ", Style::default().fg(t.fg_dim)),
                    Span::styled("Ctrl+Y", Style::default().fg(t.accent)),
                    Span::styled(" copy exec  ·  ", Style::default().fg(t.fg_dim)),
                    Span::styled("Esc", Style::default().fg(t.fg)),
                    Span::styled(" back", Style::default().fg(t.fg_dim)),
                ]));
            }
            out
        }
        PreviewContent::Artifact(art) => {
            header_kind = "SAVED CHAT";
            header_detail = format_compact_date(art.updated_at, true);
            let mut out = vec![
                Line::from(vec![
                    Span::styled(
                        art.title.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("  ·  ", Style::default().fg(t.border_muted)),
                    Span::styled("CHAT", Style::default().fg(t.magenta)),
                ]),
                Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ),
                Line::raw(""),
            ];
            render_markdown_lines(&mut out, &art.snippet, t, inner_width);
            out
        }
        PreviewContent::ScreenContext { label, body } => {
            header_kind = "SCREEN";
            let mut out = vec![
                Line::from(vec![
                    Span::styled(
                        label.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("  ·  ", Style::default().fg(t.border_muted)),
                    Span::styled("SCREEN", Style::default().fg(t.magenta)),
                ]),
                Line::styled(
                    "─".repeat(inner_width.min(48)),
                    Style::default().fg(t.border_muted),
                ),
                Line::raw(""),
            ];
            for l in body.lines() {
                if l.trim().is_empty() {
                    out.push(Line::raw(""));
                } else {
                    push_wrapped_prefixed(
                        &mut out,
                        ("", Style::default()),
                        ("", Style::default()),
                        l.trim_end(),
                        Style::default().fg(t.fg),
                        inner_width,
                    );
                }
            }
            out
        }
        PreviewContent::Error(err) => {
            header_kind = "ERROR";
            vec![
                Line::raw(""),
                Line::from(vec![
                    Span::styled("▎ ", Style::default().fg(t.red)),
                    Span::styled(err.clone(), Style::default().fg(t.red)),
                ]),
            ]
        }
    };
    BuiltPreviewLines {
        header_kind,
        header_detail,
        lines,
        preview_slots,
    }
}

fn draw_footer(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let line = if let Some(ref banner) = app.status_banner {
        Line::styled(
            format!("   {banner}"),
            Style::default().fg(t.green).add_modifier(Modifier::BOLD),
        )
    } else {
        let mut pairs: Vec<(&str, &str)> = match app.mode {
            UiMode::Chat if !app.matching_slash_commands().is_empty() => vec![
                ("↑↓", "select"),
                ("Tab", "complete"),
                ("Enter", "run"),
                ("Esc", "close"),
            ],
            UiMode::Chat if app.is_live_recall_open() => vec![
                (
                    "Enter",
                    if matches!(app.selected_item(), Some(ResultItem::App(_))) {
                        "launch"
                    } else {
                        "open"
                    },
                ),
                ("↑↓", "select"),
                ("Tab", "scope"),
                ("Ctrl+Y", "copy"),
                ("Esc", "fold"),
            ],
            UiMode::Chat if app.is_live_recall_peek() => {
                let mut v = vec![("Enter", "ask")];
                if app.top_app_match().is_some() {
                    v.push(("Alt+Enter", "launch"));
                }
                v.push(("Tab", "inspect hits"));
                v.push(("Esc", "clear"));
                v
            }
            UiMode::Chat if app.turns.is_empty() => {
                let mut v = vec![("Enter", "ask"), ("/", "commands"), ("Ctrl+F", "browse")];
                if !app.history_threads.is_empty() {
                    v.push(("Alt+1–4", "resume"));
                } else {
                    v.push(("Ctrl+O", "health"));
                }
                v.push(("Esc", if app.is_hud_window { "hide" } else { "quit" }));
                v
            }
            UiMode::Chat => {
                let mut v = Vec::new();
                if app.chat_max_scroll > 0 {
                    v.push(("↑↓", "scroll"));
                }
                let has_sources = app.turns.iter().any(|turn| {
                    let is_zero = turn.route_label.contains("zero-llm");
                    !turn.web_sources.is_empty() || (!is_zero && !turn.local_sources.is_empty())
                });
                if has_sources {
                    v.push((
                        "Ctrl+S",
                        if app.show_sources {
                            "hide sources"
                        } else {
                            "sources"
                        },
                    ));
                }
                let has_trace = app
                    .turns
                    .iter()
                    .any(|turn| !turn.tool_steps.is_empty() || turn.plan.is_some());
                if has_trace {
                    v.push((
                        "Ctrl+T",
                        if app.show_tool_details {
                            "hide trace"
                        } else {
                            "trace"
                        },
                    ));
                }
                v.push(("Ctrl+L", "home"));
                v.push(("Ctrl+F", "browse"));
                if app.chat_origin == Some(UiMode::History) {
                    v.push(("Esc", "history"));
                } else if !has_sources && !has_trace {
                    v.push(("Ctrl+Y", "copy"));
                }
                v
            }
            UiMode::Search if app.sources_view => vec![
                ("↑↓", "source"),
                ("Ctrl+D/U", "scroll"),
                ("Tab", "browse all"),
                ("Ctrl+Y", "copy"),
                ("Esc", "chat"),
            ],
            UiMode::Search if app.scope == ScopeTab::Mail && app.mail_triage_bar_open => vec![
                ("1", "Core"),
                ("2", "Receipt"),
                ("3", "Updates"),
                ("4", "News"),
                ("5", "Promo"),
                ("v", "VIP"),
                ("m", "Mute"),
                ("Esc", "cancel"),
            ],
            UiMode::Search => {
                let open_lbl = if matches!(app.selected_item(), Some(ResultItem::App(_))) {
                    "launch"
                } else {
                    "open"
                };
                let mut v = vec![("Enter", open_lbl), ("↑↓", "nav"), ("Tab", "scope")];
                if app.scope == ScopeTab::Mail {
                    v.push(("←→/Ctrl+B", "tab"));
                    if app.configured_mail_accounts.len() > 1 {
                        v.push(("Alt+A", "acct"));
                    }
                    if matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "email")
                    {
                        v.push(("Alt+C", "move"));
                        v.push(("Alt+Q", "quotes"));
                        v.push(("Alt+O", "link"));
                        v.push(("Alt+R", "reply"));
                        v.push(("Ctrl+Z", "undo"));
                    } else if matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "whatsapp")
                    {
                        v.push(("Alt+M/V", "mute/vip"));
                    }
                    if app.mail_filter == MailFilterTab::Promo {
                        v.push(("Ctrl+X", "prune >90d"));
                    }
                } else if app.scope == ScopeTab::WhatsApp
                    && matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "whatsapp")
                {
                    v.push(("Alt+M/V", "mute/vip"));
                }
                v.push(("Ctrl+Y", "copy"));
                if matches!(app.selected_item(), Some(ResultItem::Draft(_))) {
                    v.push(("Ctrl+E", "edit"));
                }
                v.push(("Esc", "back"));
                v
            }
            UiMode::History => vec![
                ("Enter", "resume"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+D/U", "preview"),
                ("Ctrl+X", "delete"),
                ("Esc", "back"),
            ],
            UiMode::Audit => vec![
                ("↑↓", "select"),
                ("Tab", "status"),
                ("Ctrl+D/U", "scroll"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+R", "refresh"),
                ("Esc", "back"),
            ],
            UiMode::Contacts => vec![
                ("Enter", "messages"),
                ("↑↓", "select"),
                ("Tab", "filter"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+R", "refresh"),
                ("Esc", "back"),
            ],
            UiMode::Protocols => vec![
                ("Enter/Ctrl+E", "edit"),
                ("Ctrl+N", "new"),
                ("Ctrl+D/U", "scroll"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+R", "reload"),
                ("Esc", "back"),
            ],
        };
        if app.mode == UiMode::History && app.confirm_delete_chat_id.is_some() {
            let confirm = Line::from(vec![
                Span::raw("   "),
                Span::styled(
                    "Press Ctrl+X again to permanently delete this saved chat, or Esc to cancel.",
                    Style::default().fg(t.red).add_modifier(Modifier::BOLD),
                ),
            ]);
            frame.render_widget(Paragraph::new(confirm), area);
            return;
        }
        if app.mode == UiMode::Search && app.confirm_prune_promo {
            let confirm = Line::from(vec![
                Span::raw("   "),
                Span::styled(
                    "Press Ctrl+X again to delete local >90d promo emails (IMAP untouched), or Esc to cancel.",
                    Style::default().fg(t.red).add_modifier(Modifier::BOLD),
                ),
            ]);
            frame.render_widget(Paragraph::new(confirm), area);
            return;
        }
        let show_hints_toggle = !(app.mode == UiMode::Search
            && app.scope == ScopeTab::Mail
            && app.mail_triage_bar_open);
        let right_toggle = if show_hints_toggle {
            Some((
                "Alt+H",
                if app.show_inline_hints {
                    "hide hints"
                } else {
                    "hints"
                },
            ))
        } else {
            None
        };
        let right_w = right_toggle
            .map(|(k, d)| (k.chars().count() + 1 + d.chars().count() + 3) as u16)
            .unwrap_or(0)
            .min(area.width / 2);
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(12), Constraint::Length(right_w)])
            .split(area);

        // Dynamically fit left-hand shortcut pairs so wide modes (like `/mail`) never clip
        // `Esc back` or the right-aligned `Alt+H hints` toggle on 80–120 col terminals.
        let left_budget = cols[0].width.saturating_sub(4) as usize;
        let pair_w = |(k, d): (&str, &str)| -> usize { k.chars().count() + 1 + d.chars().count() };
        let mut chosen: Vec<(&str, &str)> = Vec::with_capacity(pairs.len());
        let reserve_last = if pairs.len() > 1 && pairs.last().is_some_and(|(k, _)| *k == "Esc") {
            pairs.pop()
        } else {
            None
        };
        let last_reserve_w = reserve_last.map(|p| 3 + pair_w(p)).unwrap_or(0);
        let mut used = 0usize;
        for pair in pairs {
            let need = if chosen.is_empty() { 0 } else { 3 } + pair_w(pair);
            if used + need + last_reserve_w <= left_budget || chosen.is_empty() {
                used += need;
                chosen.push(pair);
            }
        }
        if let Some(last) = reserve_last {
            let need = if chosen.is_empty() { 0 } else { 3 } + pair_w(last);
            if used + need <= left_budget {
                chosen.push(last);
            }
        }

        let mut spans = vec![Span::raw("   ")];
        for (i, (k, desc)) in chosen.iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw("   "));
            }
            spans.push(Span::styled(*k, Style::default().fg(t.fg)));
            spans.push(Span::styled(
                format!(" {desc}"),
                Style::default().fg(t.fg_dim),
            ));
        }
        frame.render_widget(Paragraph::new(Line::from(spans)), cols[0]);
        if let Some((k, desc)) = right_toggle {
            let r_line = Line::from(vec![
                Span::styled(k, Style::default().fg(t.fg)),
                Span::styled(format!(" {desc}"), Style::default().fg(t.fg_dim)),
                Span::raw("   "),
            ]);
            frame.render_widget(Paragraph::new(r_line).right_aligned(), cols[1]);
        }
        return;
    };
    frame.render_widget(Paragraph::new(line), area);
}

fn draw_observability_modal(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let popup = centered_rect(76, 74, area);
    app.last_layout.modal = popup;
    frame.render_widget(Clear, popup);

    let inner_w = popup.width.saturating_sub(6) as usize;
    let label_w = 13usize;
    let val_w = inner_w.saturating_sub(label_w + 1).max(16);
    let kv_row = |label: &str, spans: Vec<Span<'static>>| -> Line<'static> {
        let mut row = vec![Span::styled(
            format!("{label:<label_w$}"),
            Style::default().fg(t.fg_dim),
        )];
        row.extend(spans);
        Line::from(row)
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "omafind",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                "Observability & Health",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::styled(
            "─".repeat(inner_w.min(72)),
            Style::default().fg(t.border_muted),
        ),
        Line::raw(""),
    ];

    if app.status.running {
        lines.push(kv_row(
            "Daemon",
            vec![Span::styled(
                format!("running (pid {})", app.status.pid.unwrap_or(0)),
                Style::default().fg(t.fg_bright),
            )],
        ));
    } else {
        lines.push(kv_row(
            "Daemon",
            vec![
                Span::styled("○ ", Style::default().fg(t.red)),
                Span::styled(
                    "offline (systemctl --user start omafind-d.service)",
                    Style::default().fg(t.red),
                ),
            ],
        ));
    }

    if let Some(ref s) = app.status.stats {
        let pct = (s.embedded_chunks_count * 100)
            .checked_div(s.chunk_count)
            .unwrap_or(0)
            .min(100);
        let filled = (pct / 10).min(10);
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(10 - filled));
        lines.push(kv_row(
            "Index",
            vec![Span::styled(
                format!(
                    "{} docs · {} chunks · {} drafts",
                    format_comma_usize(s.document_count),
                    format_comma_usize(s.chunk_count),
                    s.pending_drafts_count
                ),
                Style::default().fg(t.fg),
            )],
        ));
        lines.push(kv_row(
            "Vectors",
            vec![
                Span::styled(bar, Style::default().fg(t.accent)),
                Span::styled(
                    format!(
                        "  {pct}% ({}/{})",
                        format_comma_usize(s.embedded_chunks_count),
                        format_comma_usize(s.chunk_count)
                    ),
                    Style::default().fg(t.fg_dim),
                ),
            ],
        ));
        let msg_summary = if s.email_promo_count > 0 || s.email_personal_count > 0 {
            format!(
                "{} total ({} mail: {} core · {} promo · {} WA)",
                format_comma_usize(s.message_count),
                format_comma_usize(s.email_count),
                format_comma_usize(s.email_personal_count),
                format_comma_usize(s.email_promo_count),
                format_comma_usize(s.whatsapp_count)
            )
        } else {
            format!(
                "{} total ({} email · {} WhatsApp)",
                format_comma_usize(s.message_count),
                format_comma_usize(s.email_count),
                format_comma_usize(s.whatsapp_count)
            )
        };
        lines.push(kv_row(
            "Messages",
            vec![Span::styled(
                truncate_line(&msg_summary, val_w),
                Style::default().fg(t.fg),
            )],
        ));
        lines.push(kv_row(
            "Storage",
            vec![Span::styled(
                format!(
                    "{} artifacts · {} KiB SQLCipher",
                    format_comma_usize(s.artifact_count),
                    format_comma_usize((s.db_size_bytes / 1024) as usize)
                ),
                Style::default().fg(t.fg_dim),
            )],
        ));
    }

    if let Some(ref o) = app.status.ollama {
        let healthy = o.reachable && o.has_chat_model && o.has_embed_model;
        let chat_lbl = if o.has_chat_model { "ready" } else { "missing" };
        let emb_lbl = if o.has_embed_model { "ready" } else { "missing" };
        let mut o_spans = Vec::new();
        if !healthy {
            o_spans.push(Span::styled(
                "● ",
                Style::default().fg(if o.reachable { t.yellow } else { t.red }),
            ));
        }
        o_spans.push(Span::styled(
            truncate_line(
                &format!(
                    "{} · chat {} ({chat_lbl}) · embed {} ({emb_lbl})",
                    if o.reachable { "online" } else { "offline" },
                    o.chat_model,
                    o.embed_model
                ),
                val_w,
            ),
            Style::default().fg(t.fg),
        ));
        lines.push(kv_row("Ollama", o_spans));
    }

    let cloud_lbl = if app.status.ai_provider_label.is_empty() {
        "local only".to_string()
    } else if app.status.has_cloud_key {
        format!("{} (key set)", app.status.ai_provider_label)
    } else {
        format!("{} (no key)", app.status.ai_provider_label)
    };
    lines.push(kv_row(
        "Cloud AI",
        vec![Span::styled(
            truncate_line(&cloud_lbl, val_w),
            Style::default().fg(if app.status.has_cloud_key { t.fg } else { t.fg_dim }),
        )],
    ));
    lines.push(kv_row(
        "Tavily Web",
        vec![Span::styled(
            if app.status.has_tavily_key { "enabled" } else { "disabled" },
            Style::default().fg(if app.status.has_tavily_key { t.fg } else { t.fg_dim }),
        )],
    ));
    let email_diag = if !app.status.email_enabled {
        "off".to_string()
    } else if let Some(ref err) = app.status.email_error {
        format!("FAILED ({err})")
    } else {
        format!(
            "on ({})",
            app.status.email_address.as_deref().unwrap_or("unset")
        )
    };
    let wa_diag = if !app.status.whatsapp_enabled {
        "off".to_string()
    } else if let Some(ref err) = app.status.whatsapp_error {
        format!("FAILED ({err})")
    } else {
        "on".to_string()
    };
    let any_conn_err = (app.status.email_enabled && app.status.email_error.is_some())
        || (app.status.whatsapp_enabled && app.status.whatsapp_error.is_some());
    lines.push(kv_row(
        "Connectors",
        vec![Span::styled(
            truncate_line(&format!("email: {email_diag} · whatsapp: {wa_diag}"), val_w),
            Style::default().fg(if any_conn_err { t.red } else { t.fg }),
        )],
    ));
    if !app.status.roots.is_empty() {
        let compact_roots: Vec<String> = app
            .status
            .roots
            .iter()
            .map(|r| {
                let (p, b) = format_compact_root_label(r);
                match b {
                    Some(tag) => format!("{p} [{tag}]"),
                    None => p,
                }
            })
            .collect();
        lines.push(kv_row(
            "Roots",
            vec![Span::styled(
                truncate_line(&compact_roots.join(" · "), val_w),
                Style::default().fg(t.fg_dim),
            )],
        ));
    }
    if let Some(ms) = app.last_search_ms {
        lines.push(kv_row(
            "Last Query",
            vec![Span::styled(
                format!("{ms} ms"),
                Style::default().fg(t.fg_bright),
            )],
        ));
    }

    if app.show_inline_hints {
        lines.push(Line::raw(""));
        lines.push(Line::from(vec![
            Span::styled("Ctrl+O", Style::default().fg(t.fg)),
            Span::styled(" / ", Style::default().fg(t.border_muted)),
            Span::styled("Esc", Style::default().fg(t.fg)),
            Span::styled(" close", Style::default().fg(t.fg_dim)),
        ]));
    }

    // Match Hyprland's live `decoration:rounding` (`0` = sharp Plain corners, Omarchy default).
    let border_type = if t.rounded_corners {
        BorderType::Rounded
    } else {
        BorderType::Plain
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(border_type)
        .border_style(Style::default().fg(t.accent))
        .style(Style::default().bg(t.bg).fg(t.fg))
        .padding(Padding::new(2, 2, 1, 1));

    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        popup,
    );
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::agent::{PlanSnapshot, PlanStepStatus, PlanStepView};

    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    #[test]
    fn plan_progress_card_renders_live_collapsed_and_expanded_blueprint() {
        let theme = ThemePalette::default();
        let mut plan = PlanSnapshot {
            planner_label: "neon-low".into(),
            zero_pii: true,
            intent_label: "web verify".into(),
            compile_ms: Some(3800),
            compiling: true,
            steps: vec![
                PlanStepView {
                    id: "s1".into(),
                    label: "Search AURORA emails".into(),
                    tool: "search_messages".into(),
                    depends_on: Vec::new(),
                    status: PlanStepStatus::Completed,
                    summary: Some("1 message(s)".into()),
                    elapsed_ms: Some(42),
                },
                PlanStepView {
                    id: "s2".into(),
                    label: "Verify eligibility online".into(),
                    tool: "search_web".into(),
                    depends_on: vec!["s1".into()],
                    status: PlanStepStatus::Running,
                    summary: None,
                    elapsed_ms: None,
                },
            ],
            blueprint: vec![
                "Summarize AURORA email dates.".into(),
                "Compare against verified online rules.".into(),
            ],
            synth_model: "qwen2.5:3b".into(),
            synth_status: PlanStepStatus::Pending,
            synth_ms: None,
            fallback_note: None,
        };

        // Phase 0 (`compiling = true`) shows immediate compilation card.
        let mut compiling_lines = Vec::new();
        render_plan_progress_card(&mut compiling_lines, &plan, true, false, true, None, &theme, 96);
        let comp_joined: String = compiling_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(comp_joined.contains("compiling"));
        assert!(comp_joined.contains("Pseudonymizing entities"));

        // Live streaming state shows full DAG, zero-PII badge, progress 1/3, and `← s1` dep arrow.
        plan.compiling = false;
        let mut live_lines = Vec::new();
        render_plan_progress_card(&mut live_lines, &plan, true, false, true, None, &theme, 96);
        let live_joined: String = live_lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(live_joined.contains("Plan · neon-low"));
        assert!(live_joined.contains("zero-PII"));
        assert!(live_joined.contains("1/3"));
        assert!(live_joined.contains("← s1"));
        assert!(live_joined.contains("Synthesize locally · qwen2.5:3b"));

        // Completed collapsed state reduces to a crisp single summary line with compile time.
        plan.steps[1].status = PlanStepStatus::Completed;
        plan.synth_status = PlanStepStatus::Completed;
        let mut collapsed_quiet = Vec::new();
        render_plan_progress_card(&mut collapsed_quiet, &plan, false, false, false, None, &theme, 96);
        let col_quiet_joined: String = collapsed_quiet
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(col_quiet_joined.contains("✓ 3/3 steps (3.8s plan)"));
        assert!(!col_quiet_joined.contains("Ctrl+T inspect"));

        let mut collapsed = Vec::new();
        render_plan_progress_card(&mut collapsed, &plan, false, false, true, None, &theme, 96);
        let col_joined: String = collapsed.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(col_joined.contains("✓ 3/3 steps (3.8s plan)"));
        assert!(col_joined.contains("Ctrl+T inspect"));
        assert!(!col_joined.contains("Blueprint"));

        // Expanded (`Ctrl+T`) reveals full completed DAG + Blueprint instructions.
        let mut expanded = Vec::new();
        render_plan_progress_card(&mut expanded, &plan, false, true, true, None, &theme, 96);
        let exp_joined: String = expanded.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(exp_joined.contains("Blueprint"));
        assert!(exp_joined.contains("Compare against verified online rules."));
        assert!(!exp_joined.contains("fallback"));

        // Secondary cloud planner (Claude Opus 5.5 Low) shows an explicit `↻ fallback` chip + reason
        // in both collapsed and expanded cards.
        plan.planner_label = "opus-low".into();
        plan.fallback_note = Some("neon-low quota exhausted".into());
        let mut fb_col = Vec::new();
        render_plan_progress_card(&mut fb_col, &plan, false, false, true, None, &theme, 120);
        let fb_col_joined: String = fb_col.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(fb_col_joined.contains("Plan · opus-low"));
        assert!(fb_col_joined.contains("↻ fallback"));
        assert!(!fb_col_joined.contains("quota"));
        let mut fb_exp = Vec::new();
        render_plan_progress_card(&mut fb_exp, &plan, false, true, true, None, &theme, 120);
        let fb_exp_joined: String = fb_exp.iter().map(line_text).collect::<Vec<_>>().join("\n");
        assert!(fb_exp_joined.contains("↻ fallback"));
        assert!(!fb_exp_joined.contains("neon-low"));
    }

    #[test]
    fn split_pane_left_cards_align_rails_strip_markdown_and_never_overflow() {
        use crate::state::{TuiLaunchOptions, UiMode};
        use omafind_core::agent::{PersistedChatThread, PersistedChatTurn};
        use omafind_core::db::{DocumentHit, MessageHit, RemoteAuditRecord};
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let mut app = AppState::new(TuiLaunchOptions::default());
        let theme = app.theme;

        // 1. Clean preview excerpt sanitizer strips Markdown, headers, fences, and `*◆ omafind*` prefixes.
        let dirty = "*◆ omafind* · local [e6433a59]\n────────────\n### 4.1 **Five Governing Axioms**\n> *Axiom 1:* Zero `semantic` drift across [Alloy](https://example.org).\n```rust\nlet x = 1;\n```";
        let cleaned = clean_preview_excerpt(dirty);
        assert_eq!(
            cleaned,
            "4.1 Five Governing Axioms Axiom 1: Zero semantic drift across Alloy."
        );

        // 2. `/search` split-pane left cards: full-height 2-row `▎` rail + uniform rectangular selection bg.
        app.mode = UiMode::Search;
        app.items = vec![
            ResultItem::Document(DocumentHit {
                path: "/home/user/Projects/demo/lattice_architecture_paper.pdf".into(),
                title: "lattice_architecture_paper.pdf".into(),
                source_type: "pdf".into(),
                sensitivity: "workspace".into(),
                start_line: 459,
                end_line: 506,
                snippet: "### 4 **Product and Technical Philosophy**\nFive governing axioms.".into(),
                score: 29.8,
            }),
            ResultItem::Message(MessageHit {
                id: "wa1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "wa:tea".into(),
                sender: "Alex Rivera (10000000001)".into(),
                subject: String::new(),
                sent_at: 1_796_900_000,
                sensitivity: "private_local".into(),
                snippet: "[2026-12-10 18:00:00] Alex: Meeting at **7pm**!".into(),
                attachments: Vec::new(),
                score: 12.0,
                archived: false,
                mail_category: String::new(),
            }),
        ];
        app.selected = 0;

        let mut term = Terminal::new(TestBackend::new(120, 28)).unwrap();
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let search_rect = app.last_layout.search_list;
        assert!(search_rect.width >= 40);

        // Count rows in the left pane that begin with `   ▎` (3-cell grid + continuous 2-row selection rail).
        let buf = term.backend().buffer();
        let mut rail_rows = Vec::new();
        let mut left_text = String::new();
        for y in search_rect.y..search_rect.y + search_rect.height {
            let row_str: String = (search_rect.x..search_rect.x + search_rect.width)
                .map(|x| buf[(x, y)].symbol())
                .collect();
            if row_str.contains('▎') {
                rail_rows.push((y, row_str.clone()));
                // Verify uniform rectangular `bg_selection` across the selected card interior.
                assert_eq!(buf[(search_rect.x + 3, y)].bg, theme.bg_selection);
                assert_eq!(
                    buf[(search_rect.x + search_rect.width - 3, y)].bg,
                    theme.bg_selection
                );
            }
            left_text.push_str(&row_str);
            left_text.push('\n');
        }
        assert!(
            rail_rows.len() >= 4 && rail_rows.windows(2).all(|w| w[1].0 == w[0].0 + 1),
            "Selected wrapped card must render a continuous full-height ▎ rail across pad + text rows:\n{left_text}"
        );
        // Top and bottom rows of the highlighted card should be clean vertical padding inside `bg_selection`.
        assert_eq!(rail_rows.first().unwrap().1.replace('▎', " ").trim(), "");
        assert_eq!(rail_rows.last().unwrap().1.replace('▎', " ").trim(), "");
        assert!(left_text.contains("PDF "));
        assert!(left_text.contains("L459"));
        assert!(left_text.contains("Five governing"));
        assert!(left_text.contains("WA  "));
        assert!(!left_text.contains("**Product"));

        // 3. `/history` split-pane strips raw `[WA]` prefix into clean `WA  ` badge and strips Markdown in preview.
        app.mode = UiMode::History;
        app.history_loaded = true;
        app.history_threads = vec![PersistedChatThread {
            id: "wa-e6433a59".into(),
            title: "[WA] can you get me the top 5 lines from the lattice paper?".into(),
            updated_at: 1_796_909_353_000,
            turns: vec![PersistedChatTurn {
                query: "top 5 lines".into(),
                answer: "### Summary\n1. **Enterprise** BI faces an impasse.".into(),
                route_label: "local · ollama".into(),
                model_label: "qwen2.5:3b".into(),
                elapsed_ms: Some(12000),
                local_sources: Vec::new(),
                web_sources: Vec::new(),
                tool_steps: Vec::new(),
                plan: None,
                local_images: Vec::new(),
            }],
            memory: None,
            search_blob_lower: String::new(),
        }];
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let hist_buf = term.backend().buffer();
        let hist_rect = app.last_layout.search_list;
        let hist_dump: String = (hist_rect.y..hist_rect.y + hist_rect.height)
            .map(|y| {
                (hist_rect.x..hist_rect.x + hist_rect.width)
                    .map(|x| hist_buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(hist_dump.contains("WA   can you get me"));
        assert!(!hist_dump.contains("[WA]"));
        assert!(!hist_dump.contains("### Summary"));

        // 4. `/audit` split-pane clamps long metadata strips cleanly and shows verb badge + human status.
        app.mode = UiMode::Audit;
        app.audit_loaded = true;
        app.audit_entries = vec![RemoteAuditRecord {
            id: "aud1".into(),
            wa_message_id: "3A1".into(),
            verb: "/agy".into(),
            command_text: "/agy let's start up the lattice stack".into(),
            status: "awaiting_confirm".into(),
            challenge_code: Some("B4AMQT".into()),
            confirm_msg_id: None,
            job_id: Some("j1".into()),
            conversation_id: Some("10078710-d710-4228-8511-330c5cd1988e".into()),
            trace_steps: vec!["s1".into(), "s2".into(), "s3".into()],
            response_text: "Reply /ok B4AMQT".into(),
            created_at: 1_796_904_828,
            updated_at: 1_796_904_828,
            elapsed_ms: Some(10721),
        }];
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let aud_buf = term.backend().buffer();
        let aud_rect = app.last_layout.search_list;
        let aud_dump: String = (aud_rect.y..aud_rect.y + aud_rect.height)
            .map(|y| {
                (aud_rect.x..aud_rect.x + aud_rect.width)
                    .map(|x| aud_buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(aud_dump.contains("◆ AGY  let's start up"));
        assert!(aud_dump.contains("Awaiting /ok"));
        assert!(!aud_dump.contains("awaiting_confirm"));

        // 5. `/contacts` split-pane renders clean channel pills, single-line names, emails & recent messages.
        use omafind_core::db::ContactSummary;
        app.mode = UiMode::Contacts;
        app.contacts_loaded = true;
        app.contacts_list = vec![ContactSummary {
            display_name: "MicroMasters Program in Data, Economics, and Design".into(),
            channels: vec!["email".into()],
            emails: vec!["no-reply@edx.example".into()],
            handles: vec![],
            raw_senders: vec!["no-reply@edx.example".into()],
            aliases: vec![],
            message_count: 14,
            last_seen: 1_796_904_828,
            match_score: 1.0,
        }];
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let c_buf = term.backend().buffer();
        let c_rect = app.last_layout.search_list;
        let c_dump: String = (c_rect.y..c_rect.y + c_rect.height)
            .map(|y| {
                (c_rect.x..c_rect.x + c_rect.width)
                    .map(|x| c_buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(c_dump.contains("CONTACTS"));
        assert!(c_dump.contains("AUTO"));
        assert!(c_dump.contains("MicroMasters"));

        // 6. `/protocols` split-pane renders recipe card & TOML pipeline inspector cleanly.
        let raw_toml = r#"
name = "sunshine"
description = "Archive media and prepare draft"
triggers = ["sunshine"]

[[steps]]
id = "save"
op = "save_media"
label = "Save batch"
dest = "~/Documents/KIRAN/"
"#;
        let mut proto_spec = omafind_core::protocols::validate_protocol_toml(raw_toml).unwrap();
        proto_spec.file_path = "/tmp/sunshine.toml".into();
        app.mode = UiMode::Protocols;
        app.protocols_loaded = true;
        app.protocols_list = vec![proto_spec];
        app.protocols_raw_tomls
            .insert("/tmp/sunshine.toml".into(), raw_toml.into());
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let p_buf = term.backend().buffer();
        let p_rect = app.last_layout.search_list;
        let p_dump: String = (p_rect.y..p_rect.y + p_rect.height)
            .map(|y| {
                (p_rect.x..p_rect.x + p_rect.width)
                    .map(|x| p_buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(p_dump.contains("PROTOCOLS"));
        assert!(p_dump.contains("sunshine"));
    }

    #[test]
    fn renders_image_inspector_and_inline_chat_halfblock_cards_cleanly() {
        use crate::img_render::LoadedImage;
        use crate::state::{
            AppState, ChatTurn, ChatTurnImage, PreviewContent, TuiLaunchOptions, UiMode,
        };
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        use std::sync::Arc;

        let dyn_img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(48, 24, |x, y| {
            image::Rgb([(x * 5) as u8, (y * 10) as u8, 180])
        }));
        let loaded = LoadedImage {
            image: Arc::new(dyn_img),
            orig_width: 48,
            orig_height: 24,
            format_label: "PNG".into(),
            size_bytes: 2048,
        };

        let mut term = Terminal::new(TestBackend::new(100, 32)).unwrap();
        let mut app = AppState::new(TuiLaunchOptions::default());

        // 1. Chat inline image card
        app.mode = UiMode::Chat;
        app.turns.push(ChatTurn::image_note(
            "Image · architecture.png",
            "OCR Text:\nLattice Core",
            ChatTurnImage {
                source: "/tmp/architecture.png".into(),
                caption: "architecture.png".into(),
                is_remote: false,
                loaded: Some(loaded.clone()),
                error: None,
            },
        ));
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let chat_buf = term.backend().buffer();
        let chat_dump: String = (0..32)
            .map(|y| (0..100).map(|x| chat_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(chat_dump.contains("IMG architecture.png"));
        assert!(chat_dump.contains("▀"));

        // 2. Search split-pane graphical image inspector
        app.mode = UiMode::Search;
        app.preview = PreviewContent::Image {
            title: "architecture.png".into(),
            path: "/tmp/architecture.png".into(),
            sensitivity: "workspace".into(),
            loaded: loaded.clone(),
            ocr_text: "OCR Text:\nLattice Core".into(),
        };
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let search_buf = term.backend().buffer();
        let search_dump: String = (0..32)
            .map(|y| (0..100).map(|x| search_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(search_dump.contains("IMAGE"));
        assert!(search_dump.contains("48x24 · PNG"));
        assert!(search_dump.contains("Lattice Core"));

        // 2b. WhatsApp thread split-pane preview renders clean attachment indicators without bitmap lag
        app.preview = PreviewContent::Thread {
            thread_id: "wa:120363423987276876@g.us".into(),
            connector: "whatsapp".into(),
            title: "DMDA Blr".into(),
            messages: vec![omafind_core::db::MessageRecord {
                id: "whatsapp:120363423987276876@g.us:m1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "DMDA Blr".into(),
                thread_id: "wa:120363423987276876@g.us".into(),
                sender: "Raj".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: 1_797_056_091,
                sensitivity: "private_local".into(),
                body_text: "[Image]".into(),
                attachments: vec!["/tmp/wa_photo.png".into()],
                archived: true,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            }],
            images: Vec::new(),
            link_thumbs: Vec::new(),
        };
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let wa_buf = term.backend().buffer();
        let wa_dump: String = (0..32)
            .map(|y| (0..100).map(|x| wa_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(wa_dump.contains("WHATSAPP"));
        assert!(wa_dump.contains("wa_photo.png"));
        assert!(!wa_dump.contains("▀"));

        // 2c. WhatsApp URL messages render metadata preview cards cleanly (title, site, description, clean URL)
        app.preview = PreviewContent::Thread {
            thread_id: "wa:919434607136@s.whatsapp.net".into(),
            connector: "whatsapp".into(),
            title: "Mukta".into(),
            messages: vec![omafind_core::db::MessageRecord {
                id: "whatsapp:919434607136@s.whatsapp.net:m2".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Mukta".into(),
                thread_id: "wa:919434607136@s.whatsapp.net".into(),
                sender: "Mukta".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: 1_797_056_100,
                sensitivity: "private_local".into(),
                body_text: "https://youtu.be/Gh_NDW6c7Qc?si=xyz".into(),
                attachments: vec![],
                archived: true,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            }],
            images: Vec::new(),
            link_thumbs: vec![crate::state::ThreadLinkThumb {
                url: "https://youtu.be/Gh_NDW6c7Qc?si=xyz".into(),
                domain: "youtu.be".into(),
                title: Some("Sample Video Title".into()),
                site_name: Some("YouTube · Fireship".into()),
                description: Some("Fast systems walkthrough.".into()),
            }],
        };
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let url_buf = term.backend().buffer();
        let url_dump: String = (0..32)
            .map(|y| (0..100).map(|x| url_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(url_dump.contains("Sample Video Title"));
        assert!(url_dump.contains("YouTube · Fireship"));
        assert!(url_dump.contains("youtu.be/Gh_NDW6c7Qc"));
        assert!(url_dump.contains("Fast systems walkthrough."));
        assert!(!url_dump.contains("si=xyz"));
        assert!(!url_dump.contains("▀"));
        assert!(!app.sixel_dirty);

        // 3. Sources collapsed by default (`Ctrl+S` expands architectural Sources drawer)
        let mut s_app = AppState::new(TuiLaunchOptions::default());
        s_app.mode = UiMode::Chat;
        let mut t_src = ChatTurn::pending(1, "pictures of george washington".into());
        t_src.streaming = false;
        t_src.route_label = "web · tavily".into();
        t_src.model_label = "qwen2.5:3b".into();
        t_src.answer = "Four historical portraits of George Washington.".into();
        t_src.web_sources = vec![
            omafind_core::ai::WebSource {
                title: "Portraits of George".into(),
                url: "https://encyclopediavirginia.org/portraits-of-george".into(),
                content: String::new(),
                score: 0.9,
            },
            omafind_core::ai::WebSource {
                title: "George Washington Paintings".into(),
                url: "https://en.wikipedia.org/wiki/List_of_George_Washington_paintings".into(),
                content: String::new(),
                score: 0.8,
            },
        ];
        s_app.turns.push(t_src);

        term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
        let col_buf = term.backend().buffer();
        let col_dump: String = (0..32)
            .map(|y| (0..100).map(|x| col_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        // Default (`show_inline_hints = false`) hides inline `· Ctrl+S` while showing `Alt+H hints` in footer.
        assert!(col_dump.contains("▸ 2 sources"));
        assert!(!col_dump.contains("▸ 2 sources · Ctrl+S"));
        assert!(col_dump.contains("Alt+H hints"));
        assert!(!col_dump.contains("▾ SOURCES"));

        s_app.show_inline_hints = true;
        term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
        let col_h_buf = term.backend().buffer();
        let col_h_dump: String = (0..32)
            .map(|y| (0..100).map(|x| col_h_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(col_h_dump.contains("▸ 2 sources · Ctrl+S"));
        assert!(col_h_dump.contains("Alt+H hide hints"));

        s_app.show_sources = true;
        term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
        let exp_buf = term.backend().buffer();
        let exp_dump: String = (0..32)
            .map(|y| (0..100).map(|x| exp_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(exp_dump.contains("SOURCES"));
        assert!(exp_dump.contains("W1  WEB"));
        assert!(exp_dump.contains("Portraits of George"));
        assert!(exp_dump.contains("encyclopediavirginia.org"));
        assert!(exp_dump.contains("Ctrl+S select"));
        assert!(!s_app.source_hitboxes.is_empty(), "visible source rows publish click targets");

        // Keyboard focus highlights a row with `›`, shows what Enter does, and the action hints.
        let ti = s_app.turns.len() - 1;
        s_app.source_focus = Some((ti, 0));
        s_app.turns[ti].invalidate_cache();
        term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
        let foc_buf = term.backend().buffer();
        let foc_dump: String = (0..32)
            .map(|y| (0..100).map(|x| foc_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(foc_dump.contains("› W1"));
        assert!(foc_dump.contains("↵ open in browser"));
        assert!(foc_dump.contains("Enter open"));

        // 4. Slash command drawer: inset alignment, category tags, shortcut chips, and scrolling window
        let mut c_app = AppState::new(TuiLaunchOptions::default());
        c_app.mode = UiMode::Chat;
        c_app.query = "/".into();
        c_app.cursor_pos = 1;
        c_app.slash_selected = 10; // past first 8 rows -> verifies windowed scrolling
        term.draw(|f| draw_ui(f, &mut c_app)).unwrap();
        let cmd_buf = term.backend().buffer();
        let cmd_dump: String = (0..32)
            .map(|y| (0..100).map(|x| cmd_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(cmd_dump.contains("COMMANDS"));
        assert!(cmd_dump.contains("11 /"));
        assert!(cmd_dump.contains("▎ "));

        // 5. Empty landing screen: no pointless Ctrl+S / Ctrl+T in footer; live RECENT + Alt+1–4 resume
        let mut land_app = AppState::new(TuiLaunchOptions::default());
        land_app.mode = UiMode::Chat;
        land_app.history_threads = vec![omafind_core::agent::PersistedChatThread {
            id: "chat-recent-1".into(),
            title: "can you get me a few pictures of george washington?".into(),
            updated_at: 1_796_915_280_000,
            turns: vec![omafind_core::agent::PersistedChatTurn {
                query: "pictures".into(),
                answer: "portraits".into(),
                route_label: "web · tavily".into(),
                model_label: "qwen2.5:3b".into(),
                elapsed_ms: Some(12000),
                local_sources: Vec::new(),
                web_sources: Vec::new(),
                tool_steps: Vec::new(),
                plan: None,
                local_images: Vec::new(),
            }],
            memory: None,
            search_blob_lower: String::new(),
        }];
        term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
        let land_buf = term.backend().buffer();
        let land_dump: String = (0..32)
            .map(|y| (0..100).map(|x| land_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(land_dump.contains("RECENT"));
        assert!(land_dump.contains("Alt+1–4 resume"));
        assert!(land_dump.contains("JUMP"));
        assert!(land_dump.contains("/protocols   Composable"));
        assert!(!land_dump.contains("Ctrl+S"));
        assert!(!land_dump.contains("Ctrl+T"));

        // 6. Email/WA cards with unset timestamp (`0`) never show bogus `Jan 1`.
        assert_eq!(format_compact_date(0, false), "");
        assert_eq!(format_compact_date(0, true), "");

        // 7. Landing screen stays top-anchored (`INDEX` visible) even on compact 80x24 terminals.
        let mut small_term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        land_app.status.loaded = true;
        land_app.status.running = true;
        land_app.status.stats = Some(omafind_core::db::IndexStats {
            document_count: 100,
            chunk_count: 500,
            message_count: 50,
            email_count: 30,
            email_personal_count: 12,
            email_promo_count: 15,
            whatsapp_count: 20,
            pending_drafts_count: 0,
            embedded_chunks_count: 500,
            artifact_count: 10,
            db_size_bytes: 1024,
        });
        let home_str = omafind_core::paths::home_dir().to_string_lossy().into_owned();
        land_app.status.roots = vec![
            format!("{home_str}/Desktop (workspace)"),
            format!("{home_str}/Documents (workspace)"),
        ];
        land_app.status.email_enabled = true;
        land_app.status.whatsapp_enabled = true;
        small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
        let small_buf = small_term.backend().buffer();
        let small_dump: String = (0..24)
            .map(|y| (0..80).map(|x| small_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(small_dump.contains("INDEX"));
        assert!(small_dump.contains("100 docs"));
        assert!(small_dump.contains("~/Desktop · ~/Documents"));
        // Unix Rule of Silence: healthy connectors stay silent on the landing screen.
        assert!(!small_dump.contains("IMAP"));
        assert!(!small_dump.contains("WA live"));

        // Connector failure indicators surface ONLY when startup/connection fails.
        land_app.status.email_error = Some("auth failed".into());
        small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
        let err_buf = small_term.backend().buffer();
        let err_dump: String = (0..24)
            .map(|y| (0..80).map(|x| err_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(err_dump.contains("IMAP failed — auth failed"));
        assert!(!err_dump.contains("WA failed"));

        land_app.status.whatsapp_error = Some("logged out".into());
        small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
        let both_buf = small_term.backend().buffer();
        let both_dump: String = (0..24)
            .map(|y| (0..80).map(|x| both_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(both_dump.contains("IMAP failed"));
        assert!(both_dump.contains("WA failed"));

        // 8. Brand-new install landing shows compact GETTING STARTED checklist when unconfigured.
        let mut fresh_app = AppState::new(TuiLaunchOptions::default());
        fresh_app.mode = UiMode::Chat;
        fresh_app.status.loaded = true;
        fresh_app.status.running = true;
        fresh_app.status.stats = Some(omafind_core::db::IndexStats::default());
        term.draw(|f| draw_ui(f, &mut fresh_app)).unwrap();
        let fresh_buf = term.backend().buffer();
        let fresh_dump: String = (0..32)
            .map(|y| (0..100).map(|x| fresh_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(fresh_dump.contains("GETTING STARTED"));
        assert!(fresh_dump.contains("omafind setup"));

        // 9. Compact Search top bar preserves all scope tabs cleanly alongside condensed status pill.
        let mut search_app = AppState::new(TuiLaunchOptions::default());
        search_app.mode = UiMode::Search;
        search_app.status.loaded = true;
        search_app.status.running = true;
        search_app.status.has_cloud_key = true;
        search_app.status.has_tavily_key = true;
        search_app.status.ai_provider_label = "groq/llama-3.3-70b-versatile".into();
        search_app.status.ollama = Some(omafind_core::ollama::OllamaHealth {
            enabled: true,
            url: "http://127.0.0.1:11434".into(),
            reachable: true,
            chat_model: "qwen3.5:2b".into(),
            embed_model: "nomic-embed-text".into(),
            has_chat_model: true,
            has_embed_model: true,
            available_models: Vec::new(),
        });
        small_term.draw(|f| draw_ui(f, &mut search_app)).unwrap();
        let sr_buf = small_term.backend().buffer();
        let top_row: String = (0..80).map(|x| sr_buf[(x, 1)].symbol()).collect();
        assert!(top_row.contains("Drafts"));
        assert!(top_row.contains("hybrid"));
        assert!(top_row.contains("web"));

        // 10. Observability modal renders vector progress bar and structured status rows.
        search_app.status.stats = land_app.status.stats.clone();
        search_app.show_observability = true;
        term.draw(|f| draw_ui(f, &mut search_app)).unwrap();
        let obs_buf = term.backend().buffer();
        let obs_dump: String = (0..32)
            .map(|y| (0..100).map(|x| obs_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(obs_dump.contains("Observability & Health"));
        assert!(obs_dump.contains("██████████"));
        assert!(obs_dump.contains("100%"));

        // 11. Prompt card renders full-height 3-row left rail on recessed surface with exact cursor alignment.
        let mut p_app = AppState::new(TuiLaunchOptions::default());
        p_app.mode = UiMode::Chat;
        p_app.query = "/pr".into();
        p_app.cursor_pos = 3;
        term.draw(|f| draw_ui(f, &mut p_app)).unwrap();
        let p_buf = term.backend().buffer();
        let py = p_app.last_layout.prompt.y;
        for row_y in py..py + 3 {
            assert_eq!(p_buf[(3, row_y)].symbol(), "▎");
            assert_eq!(p_buf[(3, row_y)].fg, p_app.theme.accent);
        }
        assert_eq!(p_buf[(6, py + 1)].symbol(), "❯");
        assert_eq!(p_buf[(8, py + 1)].symbol(), "/");
        // Spacer row directly below prompt card is blank before footer command hints (`py + 4`).
        let spacer_row: String = (0..100).map(|x| p_buf[(x, py + 3)].symbol()).collect();
        assert!(spacer_row.trim().is_empty());
        let footer_row: String = (0..100).map(|x| p_buf[(x, py + 4)].symbol()).collect();
        assert!(footer_row.contains("Enter run"));

        // 12. `/mail` view renders MailFilterTab sub-rail and semantic category tags (`CORE`, `RCPT`).
        let mut m_app = AppState::new(TuiLaunchOptions::default());
        m_app.mode = UiMode::Search;
        m_app.scope = ScopeTab::Mail;
        m_app.mail_filter = MailFilterTab::AwaitReply;
        m_app.items = vec![
            ResultItem::Message(omafind_core::db::MessageHit {
                id: "em-core".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-core".into(),
                sender: "Priya <priya@acme.org>".into(),
                subject: "Updated infusion date".into(),
                sent_at: 1_796_900_000,
                sensitivity: "private_local".into(),
                snippet: "Confirmed for next Tuesday.".into(),
                attachments: Vec::new(),
                score: 10.0,
                archived: false,
                mail_category: "personal".into(),
            }),
            ResultItem::Message(omafind_core::db::MessageHit {
                id: "em-rcpt".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-rcpt".into(),
                sender: "Stripe <receipts@stripe.com>".into(),
                subject: "Receipt #441".into(),
                sent_at: 1_796_890_000,
                sensitivity: "private_local".into(),
                snippet: "Amount paid $29".into(),
                attachments: vec!["receipt.pdf".into()],
                score: 9.0,
                archived: false,
                mail_category: "receipt".into(),
            }),
        ];
        term.draw(|f| draw_ui(f, &mut m_app)).unwrap();
        let m_buf = term.backend().buffer();
        let m_dump: String = (0..32)
            .map(|y| (0..100).map(|x| m_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(m_dump.contains("Reply"));
        assert!(m_dump.contains("Rcpt") || m_dump.contains("Receipts"));
        assert!(m_dump.contains("Updates"));
        assert!(m_dump.contains("Promo"));
        assert!(m_dump.contains("CORE"));
        assert!(m_dump.contains("RCPT"));
        assert_eq!(m_app.mail_filter_hitboxes.len(), MailFilterTab::ALL.len());

        // 13. Landing renders ATTENTION digest block when awaiting_reply or receipts are present.
        let mut att_app = AppState::new(TuiLaunchOptions::default());
        att_app.mode = UiMode::Chat;
        att_app.status.loaded = true;
        att_app.status.stats = Some(omafind_core::db::IndexStats {
            document_count: 100,
            email_count: 500,
            email_personal_count: 80,
            email_promo_count: 200,
            whatsapp_count: 40,
            ..Default::default()
        });
        att_app.status.attention_digest = Some(omafind_core::db::MailDigest {
            since_days: 7,
            generated_at: 1_796_900_000,
            stats: omafind_core::db::MailTriageStats::default(),
            awaiting_reply: vec![omafind_core::db::MailAwaitReplyItem {
                thread_id: "t1".into(),
                sender: "Kiran PAP <kiran@example.org>".into(),
                subject: "Keytruda ICF Pending".into(),
                sent_at: 1_796_800_000,
                days_waiting: 2,
                snippet: "Share form.".into(),
                category: "personal".into(),
                ..Default::default()
            }],
            recent_receipts: Vec::new(),
            recent_personal: Vec::new(),
            notable_newsletters: Vec::new(),
            ..Default::default()
        });
        term.draw(|f| draw_ui(f, &mut att_app)).unwrap();
        let a_buf = term.backend().buffer();
        let a_dump: String = (0..32)
            .map(|y| (0..100).map(|x| a_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(a_dump.contains("ATTENTION"));
        assert!(a_dump.contains("1 awaiting reply"));
        assert!(a_dump.contains("Kiran PAP"));
        assert!(!a_dump.contains("Alt+D digest"));
        assert!(!att_app.landing_hitboxes.is_empty());

        att_app.show_inline_hints = true;
        term.draw(|f| draw_ui(f, &mut att_app)).unwrap();
        let a_h_buf = term.backend().buffer();
        let a_h_dump: String = (0..32)
            .map(|y| (0..100).map(|x| a_h_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(a_h_dump.contains("Alt+D digest"));

        // 14. WhatsApp quoted links do not duplicate link cards, long URL titles wrap with indent,
        // uncached images collapse to `◻ photo`, and scope header reads `WHATSAPP`.
        let mut wa_q_app = AppState::new(TuiLaunchOptions::default());
        wa_q_app.mode = UiMode::Search;
        wa_q_app.scope = ScopeTab::WhatsApp;
        wa_q_app.last_search_ms = Some(4);
        wa_q_app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
            id: "wa-q".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "The Tea Group".into(),
            thread_id: "t-tea".into(),
            sender: "Aravind".into(),
            subject: "The Tea Group".into(),
            sent_at: 1_796_900_000,
            sensitivity: "private_local".into(),
            snippet: "3.2&#xa0;K views | Clean clip".into(),
            attachments: Vec::new(),
            score: 10.0,
            archived: false,
            mail_category: String::new(),
        })];
        wa_q_app.set_preview(PreviewContent::Thread {
            thread_id: "t-tea".into(),
            connector: "whatsapp".into(),
            title: "The Tea Group".into(),
            messages: vec![
                omafind_core::db::MessageRecord {
                    id: "m1".into(),
                    connector: "whatsapp".into(),
                    chat_or_folder: "The Tea Group".into(),
                    thread_id: "t-tea".into(),
                    sender: "Rishi".into(),
                    recipients: Vec::new(),
                    subject: String::new(),
                    sent_at: 1_796_899_000,
                    sensitivity: "private_local".into(),
                    body_text: "[Image]".into(),
                    attachments: Vec::new(),
                    archived: false,
                    mail_category: String::new(),
                    category_reason: String::new(),
                    envelope_json: String::new(),
                },
                omafind_core::db::MessageRecord {
                    id: "m2".into(),
                    connector: "whatsapp".into(),
                    chat_or_folder: "The Tea Group".into(),
                    thread_id: "t-tea".into(),
                    sender: "Aravind".into(),
                    recipients: Vec::new(),
                    subject: String::new(),
                    sent_at: 1_796_900_000,
                    sensitivity: "private_local".into(),
                    body_text: "> https://youtu.be/Gh_NDW6c7Qc?si=abc\nhttps://youtu.be/RealLink99\nLong thoughtful commentary about systems programming."
                        .into(),
                    attachments: Vec::new(),
                    archived: false,
                    mail_category: String::new(),
                    category_reason: String::new(),
                    envelope_json: String::new(),
                },
            ],
            images: Vec::new(),
            link_thumbs: vec![crate::state::ThreadLinkThumb {
                url: "https://youtu.be/RealLink99".into(),
                domain: "youtu.be".into(),
                title: Some(
                    "Very Long YouTube Title That Should Wrap Cleanly With Hanging Indentation Inside Right Pane"
                        .into(),
                ),
                description: None,
                site_name: Some("YouTube".into()),
            }],
        });
        term.draw(|f| draw_ui(f, &mut wa_q_app)).unwrap();
        let wq_buf = term.backend().buffer();
        let wq_dump: String = (0..32)
            .map(|y| (0..100).map(|x| wq_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(wq_dump.contains("WHATSAPP"), "expected WHATSAPP header:\n{wq_dump}");
        assert!(wq_dump.contains("3.2 K views | Clean clip"), "expected decoded entities:\n{wq_dump}");
        assert!(wq_dump.contains("◻ photo"), "expected single quiet photo tag:\n{wq_dump}");
        assert!(!wq_dump.contains("image unavailable"), "must not render verbose unavailable msg:\n{wq_dump}");
        assert!(!wq_dump.contains("si=abc"), "must strip tracking query inside quote:\n{wq_dump}");
        assert_eq!(wq_dump.matches("↗ ").count(), 1, "must not duplicate quoted URL cards:\n{wq_dump}");
        assert!(!wq_dump.contains("1 hits"), "slim bar must not duplicate hit count:\n{wq_dump}");

        // 15. Right-pane code gutters, email tracking cleanup, and Protocols/Contacts metadata wrap
        // keep aligned columns instead of spilling wrapped text back to column 0.
        let mut proto_app = AppState::new(TuiLaunchOptions::default());
        proto_app.mode = UiMode::Protocols;
        proto_app.protocols_loaded = true;
        let raw_toml = concat!(
            "name = \"sunshine\"\n",
            "description = \"Archive dropped KIRAN files into dated folders and prepare draft email for review inside workspace\"\n",
            "triggers = [\"sunshine\", \"kiran submit\"]\n",
            "\n[[steps]]\n",
            "id = \"s1\"\n",
            "op = \"save_media\"\n",
            "label = \"Archive attachments safely into workspace\"\n",
            "dest = \"~/Documents/Medical/KIRAN/{{date:%Y-%m-%d}}/\"\n",
            "comment_extra = \"A very long protocol TOML field value that should wrap cleanly inside the code gutter without spilling back\"\n",
        );
        let mut spec = omafind_core::protocols::validate_protocol_toml(raw_toml).unwrap();
        spec.file_path = "/home/tester/.config/omafind/protocols/sunshine.toml".into();
        proto_app.protocols_list = vec![spec];
        proto_app.protocols_raw_tomls.insert(
            "/home/tester/.config/omafind/protocols/sunshine.toml".into(),
            raw_toml.to_string(),
        );
        term.draw(|f| draw_ui(f, &mut proto_app)).unwrap();
        let p_buf = term.backend().buffer();
        let p_dump: String = (0..32)
            .map(|y| (0..100).map(|x| p_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(p_dump.contains("PROTOCOL DETAIL"), "expected PROTOCOL DETAIL:\n{p_dump}");
        assert!(!p_dump.contains("PROTOCOL   sunshine"), "must use quiet inline separator instead of bg box:\n{p_dump}");
        let right_half: Vec<String> = p_dump
            .lines()
            .map(|l| l.chars().skip(37).collect::<String>())
            .collect();
        assert!(
            right_half.iter().any(|l| l.contains("│           ") && l.contains("draft email")),
            "expected hanging indent under Summary column:\n{p_dump}"
        );

        // 16. Streaming markdown suppresses raw unclosed `**`, shows slim live caret `▍`,
        // renders pipe tables cleanly, and highlights inline citations like [M1].
        let mut s_stream = AppState::new(TuiLaunchOptions::default());
        s_stream.mode = UiMode::Chat;
        let mut st_turn = ChatTurn::pending(1, "compare local models".into());
        st_turn.route_label = "local".into();
        st_turn.answer = concat!(
            "| Model | Latency |\n",
            "|---|---|\n",
            "| qwen3.5:2b | Fast |\n\n",
            "- Evidence from [M1] and **Clone"
        )
        .into();
        st_turn.revealed_bytes = st_turn.answer.len();
        s_stream.turns.push(st_turn);
        term.draw(|f| draw_ui(f, &mut s_stream)).unwrap();
        let st_buf = term.backend().buffer();
        let st_dump: String = (0..32)
            .map(|y| (0..100).map(|x| st_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(st_dump.contains("─┼─"), "expected formatted markdown table divider:\n{st_dump}");
        assert!(st_dump.contains("• Evidence from [M1] and Clone▍"), "expected provisional bold + live caret without raw `**`:\n{st_dump}");
        assert!(!st_dump.contains("**Clone"), "raw unclosed bold marker must not flash during streaming:\n{st_dump}");

        // 17. Streaming word lookahead wraps partial trailing words (`da` -> `datasets.`) onto the
        // next line proactively so words never bounce across the right edge mid-stream.
        let mut wrap_app = AppState::new(TuiLaunchOptions::default());
        wrap_app.mode = UiMode::Chat;
        let mut wt = ChatTurn::pending(2, "test".into());
        let prefix = "Smooth rendering prevents words from jumping around near the margin while typing technical ";
        let full = format!("{prefix}datasets.");
        wt.answer = full;
        wt.revealed_bytes = prefix.len() + 2; // reveals up to `da` in a 100-col terminal (`inner_width` = 94)
        wrap_app.turns.push(wt);
        term.draw(|f| draw_ui(f, &mut wrap_app)).unwrap();
        let w_buf = term.backend().buffer();
        let w_dump: String = (0..18)
            .map(|y| (0..100).map(|x| w_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !w_dump.contains("technical da"),
            "partial word `da` for `datasets.` must wrap cleanly onto line 2 instead of line 1:\n{w_dump}"
        );
        assert!(w_dump.contains("   da▍"), "expected wrapped `da▍` cleanly aligned on line 2:\n{w_dump}");
    }

    #[test]
    fn wrap_words_splits_overlong_words_and_narrow_widths() {
        let wrapped = wrap_words("hi supercalifragilistic", 6);
        assert!(
            wrapped.iter().all(|l| l.chars().count() <= 6),
            "every wrapped row must respect max width 6: {wrapped:?}"
        );
        assert_eq!(wrapped.first().map(String::as_str), Some("hi"));
        assert_eq!(wrap_words("abcdef", 3), vec!["abc", "def"]);
    }

    #[test]
    fn apps_split_pane_and_live_recall_peek_render_cleanly() {
        use crate::state::TuiLaunchOptions;
        use ratatui::{backend::TestBackend, Terminal};

        let backend = TestBackend::new(100, 28);
        let mut term = Terminal::new(backend).unwrap();
        let discord = omafind_core::apps::AppMatch {
            app: omafind_core::apps::DesktopApp {
                id: "Discord".into(),
                name: "Discord".into(),
                generic_name: "Chat".into(),
                comment: "Voice and text chat".into(),
                exec: "omarchy-launch-webapp https://discord.com/channels/@me".into(),
                categories: vec!["Network".into()],
                keywords: vec![],
                terminal: false,
                is_webapp: true,
                path: "/home/tester/.local/share/applications/Discord.desktop".into(),
            },
            score: 120.0,
            launch_count: 4,
            last_launched: 1_800_000_000,
        };

        // 1. Live Recall peek shows `[WEB] Discord` and `Alt+Enter launch` hint.
        let mut chat_app = AppState::new(TuiLaunchOptions::default());
        chat_app.set_query_text("discord".into());
        chat_app.set_items(vec![
            ResultItem::AskAi {
                query: "discord".into(),
            },
            ResultItem::App(discord.clone()),
        ]);
        term.draw(|f| draw_ui(f, &mut chat_app)).unwrap();
        let peek_buf = term.backend().buffer();
        let peek_dump: String = (0..28)
            .map(|y| (0..100).map(|x| peek_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(peek_dump.contains("[WEB] Discord"), "got:\n{peek_dump}");
        assert!(peek_dump.contains("Alt+Enter launch"), "got:\n{peek_dump}");

        // 2. `/apps` split-pane view renders APPS list + WEB APP preview card cleanly.
        // Inline `launch via uwsm-app` footer inside the card is hidden until Alt+H toggles hints on.
        let mut apps_view = AppState::new(TuiLaunchOptions::default());
        apps_view.mode = UiMode::Search;
        apps_view.scope = ScopeTab::Apps;
        apps_view.set_items(vec![ResultItem::App(discord.clone())]);
        apps_view.set_preview(PreviewContent::App(discord));
        term.draw(|f| draw_ui(f, &mut apps_view)).unwrap();
        let apps_buf = term.backend().buffer();
        let apps_dump: String = (0..28)
            .map(|y| (0..100).map(|x| apps_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(apps_dump.contains("APPS"), "got:\n{apps_dump}");
        assert!(apps_dump.contains("WEB APP"), "got:\n{apps_dump}");
        assert!(!apps_dump.contains("launch via uwsm-app"), "got:\n{apps_dump}");
        assert!(apps_dump.contains("Alt+H hints"), "got:\n{apps_dump}");

        apps_view.show_inline_hints = true;
        term.draw(|f| draw_ui(f, &mut apps_view)).unwrap();
        let apps_h_buf = term.backend().buffer();
        let apps_h_dump: String = (0..28)
            .map(|y| (0..100).map(|x| apps_h_buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(apps_h_dump.contains("launch via uwsm-app"), "got:\n{apps_h_dump}");
        assert!(apps_h_dump.contains("Alt+H hide hints"), "got:\n{apps_h_dump}");
    }

    #[test]
    fn alt_h_and_f1_toggle_inline_hints_globally() {
        use crate::input::handle_key_event;
        use crate::state::TuiLaunchOptions;
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use tokio::sync::mpsc;

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());
        assert!(!app.show_inline_hints);
        handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('h'), KeyModifiers::ALT), &tx);
        assert!(app.show_inline_hints);
        handle_key_event(&mut app, KeyEvent::new(KeyCode::F(1), KeyModifiers::NONE), &tx);
        assert!(!app.show_inline_hints);
    }

    #[test]
    fn omarchy_design_principles_invariants_hold_across_light_and_dark_themes() {
        use crate::state::TuiLaunchOptions;
        use ratatui::{backend::TestBackend, Terminal};

        let latte = ThemePalette::parse_colors_toml(
            r##"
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
"##,
        );

        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut app = AppState::new(TuiLaunchOptions::default());
        app.theme = latte;
        app.status.loaded = true;
        app.status.running = true;
        app.status.has_cloud_key = true;
        app.status.has_tavily_key = true;
        app.status.ai_provider_label = "groq".into();
        app.status.ollama = Some(omafind_core::ollama::OllamaHealth {
            enabled: true,
            url: "http://127.0.0.1:11434".into(),
            reachable: true,
            chat_model: "qwen3.5:2b".into(),
            embed_model: "nomic-embed-text".into(),
            has_chat_model: true,
            has_embed_model: true,
            available_models: Vec::new(),
        });
        app.status.stats = Some(omafind_core::db::IndexStats {
            document_count: 100,
            chunk_count: 200,
            embedded_chunks_count: 200,
            email_count: 40,
            whatsapp_count: 12,
            ..Default::default()
        });

        // 1. Landing canvas fills light theme background uniformly, omits `✦` sparkles,
        // omits decorative `▎` rails on static Home rows, and stays silent (no green LED dot).
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let buf = term.backend().buffer();
        assert_eq!(buf[(0, 0)].bg, latte.bg);
        assert_eq!(buf[(79, 23)].bg, latte.bg);
        let top_row: String = (0..80).map(|x| buf[(x, 1)].symbol()).collect();
        assert!(top_row.contains("hybrid"));
        assert!(!top_row.contains('●'), "healthy top bar must not show LED dot:\n{top_row}");
        let body_dump: String = (3..app.last_layout.prompt.y)
            .map(|y| (0..80).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!body_dump.contains('✦'), "must not render AI sparkle glyphs:\n{body_dump}");
        assert!(
            !body_dump.contains('▎'),
            "static landing rows must not carry decorative ▎ rails:\n{body_dump}"
        );

        // 2. Observability modal matches Hyprland rounding (`false` -> sharp `┌`, `true` -> `╭`)
        // and carries no `✦` or `▎` row spam.
        app.show_observability = true;
        app.theme.rounded_corners = false;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let m_sharp = term.backend().buffer();
        let modal_rect = app.last_layout.modal;
        let sharp_dump: String = (modal_rect.y..modal_rect.y + modal_rect.height)
            .map(|y| {
                (modal_rect.x..modal_rect.x + modal_rect.width)
                    .map(|x| m_sharp[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sharp_dump.contains('┌') && sharp_dump.contains('┐'), "expected sharp modal border:\n{sharp_dump}");
        assert!(!sharp_dump.contains('╭'), "must not force rounded corners when rounding=0:\n{sharp_dump}");
        assert!(!sharp_dump.contains('✦') && !sharp_dump.contains('▎'), "modal must not contain ✦ or ▎:\n{sharp_dump}");

        app.theme.rounded_corners = true;
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let m_round = term.backend().buffer();
        let round_dump: String = (0..24)
            .map(|y| (0..80).map(|x| m_round[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(round_dump.contains('╭') && round_dump.contains('╮'), "expected rounded modal border when rounding>0:\n{round_dump}");

        // 3. Narrow 80-col `/mail` footer never clips `Esc back` or right-aligned `Alt+H hints`.
        app.show_observability = false;
        app.mode = UiMode::Search;
        app.scope = ScopeTab::Mail;
        app.configured_mail_accounts = vec![
            ("primary".into(), "iCloud".into()),
            ("gmail".into(), "Gmail".into()),
        ];
        app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
            id: "em-1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-1".into(),
            sender: "Alice <alice@example.org>".into(),
            subject: "Quick question".into(),
            sent_at: 1_796_900_000,
            sensitivity: "private_local".into(),
            snippet: "Can we sync tomorrow?".into(),
            attachments: Vec::new(),
            score: 10.0,
            archived: false,
            mail_category: "personal".into(),
        })];
        term.draw(|f| draw_ui(f, &mut app)).unwrap();
        let mail_buf = term.backend().buffer();
        let footer_row: String = (0..80).map(|x| mail_buf[(x, 22)].symbol()).collect();
        assert!(
            footer_row.contains("Esc back") && footer_row.contains("Alt+H hints"),
            "narrow /mail footer must keep Esc back and right-aligned Alt+H hints visible:\n{footer_row}"
        );
    }
}
