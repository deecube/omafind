//! Top header bar, slash-command drawer, prompt input bar, and responsive footer hints.

use super::helpers::{draw_inset_hairline, truncate_line};
use crate::state::{AppState, MailFilterTab, ResultItem, ScopeTab, UiMode, CONTACTS_FILTER_TABS};
use crate::theme::ThemePalette;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

pub(super) fn draw_top_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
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
        UiMode::Memory => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Memory",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            let n = app.memory_facts.len();
            left_spans.push(Span::styled(
                format!("{n} fact{}", if n == 1 { "" } else { "s" }),
                Style::default().fg(t.fg_dim),
            ));
        }
        UiMode::Desktop => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Desktop",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            let n = app
                .desktop_snapshot
                .as_ref()
                .map(|s| s.windows.len())
                .unwrap_or(0);
            let ws = app
                .desktop_snapshot
                .as_ref()
                .map(|s| format!("ws {} · ", s.active_workspace_name))
                .unwrap_or_default();
            left_spans.push(Span::styled(
                format!("{ws}{n} window{}", if n == 1 { "" } else { "s" }),
                Style::default().fg(t.fg_dim),
            ));
        }
        UiMode::Brief => {
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                "Daily Brief",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            let n = app
                .daily_brief
                .as_ref()
                .map(|b| b.total_items())
                .unwrap_or(0);
            left_spans.push(Span::styled(
                format!("{n} item{}", if n == 1 { "" } else { "s" }),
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

pub(super) fn draw_slash_drawer(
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
pub(super) fn draw_prompt_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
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
        UiMode::Memory => {
            let n = app.filtered_memory_facts().len();
            (None, format!("{n} fact{}  ", if n == 1 { "" } else { "s" }))
        }
        UiMode::Desktop => {
            let n = app.filtered_desktop_windows().len();
            (None, format!("{n} win{}  ", if n == 1 { "" } else { "s" }))
        }
        UiMode::Brief => {
            let n = app.filtered_brief_items().len();
            (None, format!("{n} item{}  ", if n == 1 { "" } else { "s" }))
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
        UiMode::Memory => "Filter consolidated facts by entity, attribute, value, or source…",
        UiMode::Desktop => "Filter open Hyprland windows by class, title, or workspace…",
        UiMode::Brief => "Filter deadlines, awaiting replies, commitments, or pending drafts…",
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

pub(super) fn draw_footer(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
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
                let has_pending_draft = app.turns.iter().rev().any(|t| {
                    t.created_draft
                        .as_ref()
                        .is_some_and(|d| matches!(d.status.as_str(), "pending" | "awaiting_ui"))
                });
                let has_sources = app.turns.iter().any(|turn| {
                    let is_zero = turn.route_label.contains("zero-llm");
                    !turn.web_sources.is_empty() || (!is_zero && !turn.local_sources.is_empty())
                });
                if has_pending_draft {
                    v.push((if has_sources { "Alt+S" } else { "Ctrl+S" }, "send"));
                    v.push(("Ctrl+E", "edit"));
                    v.push(("Ctrl+X", "discard"));
                }
                if app.chat_max_scroll > 0 {
                    v.push(("↑↓", "scroll"));
                }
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
                    if matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "email")
                    {
                        v.push(("Alt+E", "arch"));
                        v.push(("Alt+K", "read"));
                        v.push(("Alt+S", "snooze"));
                        v.push(("Alt+R/N", "reply"));
                        v.push(("Alt+C", "move"));
                        v.push(("Alt+U", "unsub"));
                        v.push(("Alt+Q", "quotes"));
                        v.push(("Alt+O", "link"));
                        v.push(("Ctrl+Z", "undo"));
                    } else if matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "whatsapp")
                    {
                        v.push(("Alt+R/N", "reply"));
                        v.push(("Alt+M/V", "mute/vip"));
                    }
                    v.push(("←→", "tab"));
                    if app.configured_mail_accounts.len() > 1 {
                        v.push(("Alt+A", "acct"));
                    }
                    if app.mail_filter == MailFilterTab::Promo {
                        v.push(("Ctrl+X", "prune >90d"));
                    }
                } else if app.scope == ScopeTab::WhatsApp
                    && matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "whatsapp")
                {
                    v.push(("Alt+R/N", "reply"));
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
                ("Alt+R", "reply"),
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
            UiMode::Memory => vec![
                ("↑↓", "select"),
                ("Alt+C", "consolidate"),
                ("Ctrl+D/U", "scroll"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+R", "refresh"),
                ("Esc", "back"),
            ],
            UiMode::Desktop => vec![
                ("Enter", "focus"),
                ("Alt+M", "pull here"),
                ("Alt+F", "float"),
                ("Ctrl+D/U", "scroll"),
                ("Ctrl+R", "refresh"),
                ("Esc", "back"),
            ],
            UiMode::Brief => vec![
                ("↑↓", "select"),
                ("Alt+S", "ask AI"),
                ("Ctrl+D/U", "scroll"),
                ("Ctrl+Y", "copy"),
                ("Ctrl+R", "refresh"),
                ("Esc", "back"),
            ],
        };
        if app.confirm_send_draft_id.is_some() {
            let confirm = Line::from(vec![
                Span::raw("   "),
                Span::styled(
                    "Press Ctrl+S (or Alt+S) again to send this draft, or Esc to cancel.",
                    Style::default().fg(t.red).add_modifier(Modifier::BOLD),
                ),
            ]);
            frame.render_widget(Paragraph::new(confirm), area);
            return;
        }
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
        if app.mode == UiMode::Search && app.confirm_unsub_msg_id.is_some() {
            let confirm = Line::from(vec![
                Span::raw("   "),
                Span::styled(
                    "Press Alt+U again to unsubscribe from this sender, or Esc to cancel.",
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
