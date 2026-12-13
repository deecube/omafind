//! Live recall peek/drawer and split-pane search results + editorial preview pane.

use super::helpers::{
    clean_preview_excerpt, clean_sender_parts, clean_urls_in_line, count_wrapped_lines,
    draw_compact_nav_list, draw_floating_vdivider, draw_inset_hairline, draw_nav_card_list,
    draw_pane_micro_header, format_compact_date, format_scroll_badge, lerp_color,
    push_code_gutter_line, push_meta_kv, push_wrapped_prefixed, render_empty_left_pane,
    render_scroll_safe_sixel_slots, short_parent_dir, short_path_display, truncate_line,
    CompactNavRow, NavCard,
};
use super::markdown::render_markdown_lines;
use crate::state::{AppState, MailFilterTab, PreviewContent, ResultItem, ScopeTab};
use crate::theme::ThemePalette;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph, Wrap};
use ratatui::Frame;

/// Calm 1-line Live Recall Peek Bar right above the prompt while typing in Chat.
/// Gives instant `<15ms` recall visibility without stealing vertical space from the transcript;
/// press `Tab` to expand into the full split-pane inspector.
pub(super) fn draw_live_recall_peek(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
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
pub(super) fn draw_live_recall_drawer(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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

pub(super) fn draw_main_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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
            .map(|item| {
                build_detailed_result_card(item, &t, app.show_inline_hints, &app.mail_unread_ids)
            })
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
    unread_ids: &std::collections::HashSet<String>,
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
            let status_glyph = if msg.connector == "email" && unread_ids.contains(&msg.id) {
                Some(("●", t.accent))
            } else {
                None
            };
            NavCard {
                status_glyph,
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
