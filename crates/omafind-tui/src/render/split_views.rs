//! Dedicated split-pane views: `/history`, `/audit`, `/contacts`, and `/protocols`.

use super::chat::{human_tool_label, render_plan_progress_card};
use super::helpers::{
    clean_preview_excerpt, draw_floating_vdivider, draw_nav_card_list, draw_pane_micro_header,
    format_compact_date, push_code_gutter_line, push_meta_kv, push_prewrapped_spans,
    push_wrapped_prefixed, render_empty_left_pane, render_right_scroll_pane,
    session_channel_and_title, short_path_display, NavCard,
};
use super::markdown::render_markdown_lines;
use crate::state::AppState;
use crate::theme::ThemePalette;
use omafind_core::util::format_unix_local;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::Frame;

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

pub(super) fn draw_history_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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

pub(super) fn draw_audit_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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

pub(super) fn draw_contacts_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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
        if let Some(ref dos) = app.contacts_dossier {
            if !dos.accounts.is_empty() {
                push_meta_kv(
                    &mut detail_lines,
                    "Accounts",
                    &dos.accounts.join(" · "),
                    Style::default().fg(t.fg),
                    t.cyan,
                    &t,
                    inner_w,
                );
            }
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

        if let Some(ref dos) = app.contacts_dossier {
            if !dos.awaiting_reply.is_empty() {
                detail_lines.push(Line::raw(""));
                detail_lines.push(Line::styled(
                    format!("AWAITING REPLY ({})", dos.awaiting_reply.len()),
                    Style::default()
                        .fg(t.accent)
                        .add_modifier(Modifier::BOLD),
                ));
                for item in &dos.awaiting_reply {
                    let age = if item.days_waiting <= 0 {
                        "today".to_string()
                    } else {
                        format!("{}d", item.days_waiting)
                    };
                    let title = if item.subject.trim().is_empty() {
                        item.snippet.trim()
                    } else {
                        item.subject.trim()
                    };
                    push_wrapped_prefixed(
                        &mut detail_lines,
                        ("  · ", Style::default().fg(t.accent)),
                        ("    ", Style::default()),
                        &format!("{title} ({age})"),
                        Style::default().fg(t.fg_bright),
                        inner_w,
                    );
                }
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

        if let Some(ref dos) = app.contacts_dossier {
            if !dos.related_docs.is_empty() {
                detail_lines.push(Line::raw(""));
                detail_lines.push(Line::styled(
                    format!("RELATED DOCUMENTS ({})", dos.related_docs.len()),
                    Style::default()
                        .fg(t.fg_dim)
                        .add_modifier(Modifier::BOLD),
                ));
                for d in &dos.related_docs {
                    let disp = short_path_display(&d.path);
                    push_wrapped_prefixed(
                        &mut detail_lines,
                        ("  · ", Style::default().fg(t.fg_dim)),
                        ("    ", Style::default()),
                        &format!("{} ({disp})", d.title),
                        Style::default().fg(t.fg),
                        inner_w,
                    );
                }
            }
        }

        if app.show_inline_hints {
            detail_lines.push(Line::raw(""));
            push_wrapped_prefixed(
                &mut detail_lines,
                ("", Style::default()),
                ("", Style::default()),
                "Enter searches messages · Alt+R drafts reply · Ctrl+Y copies card",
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

pub(super) fn draw_protocols_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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

/// Split-pane encrypted episodic memory inspector (`/memory`).
pub(super) fn draw_memory_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme.clone();
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(44),
            Constraint::Length(3),
            Constraint::Percentage(56),
        ])
        .split(area);
    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<omafind_core::db::MemoryFactRecord> = app
        .filtered_memory_facts()
        .into_iter()
        .cloned()
        .collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.memory_selected.min(filtered.len() - 1)
    };
    let selected_fact = filtered.get(selected_idx).cloned();

    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let list_detail = format!("{} facts", filtered.len());
    let list_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "MEMORY",
        &list_detail,
        &list_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.memory_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Loading consolidated memory facts…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            if app.memory_facts.is_empty() {
                "No consolidated memory facts yet"
            } else {
                "No memory facts match this filter"
            },
            if app.memory_facts.is_empty() {
                "Press Alt+C to consolidate dated facts from docs, mail & chats."
            } else {
                "Press Esc to clear the filter."
            },
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|f| {
                let is_priv = f.sensitivity == "private_local";
                let date_s = if f.source_date > 0 {
                    format_compact_date(f.source_date, false)
                } else {
                    String::new()
                };
                NavCard {
                    status_glyph: None,
                    tag: if is_priv { "PRIV" } else { "FACT" },
                    title: format!("{} · {}", f.entity, f.fact_key),
                    right_meta: date_s,
                    right_color: None,
                    subtitle: vec![(f.fact_value.clone(), t.fg_dim)],
                }
            })
            .collect();
        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);
    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_fact
        .as_ref()
        .map(|f| f.sensitivity.clone())
        .unwrap_or_default();

    if let Some(ref f) = selected_fact {
        detail_lines.push(Line::styled(
            f.entity.clone(),
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        ));
        detail_lines.push(Line::raw(""));
        push_meta_kv(
            &mut detail_lines,
            "Attribute",
            &f.fact_key,
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            t.accent,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Value",
            &f.fact_value,
            Style::default().fg(t.fg_bright),
            t.green,
            &t,
            inner_w,
        );
        if f.source_date > 0 {
            push_meta_kv(
                &mut detail_lines,
                "Fact Date",
                &format_unix_local(f.source_date),
                Style::default().fg(t.fg),
                t.border_muted,
                &t,
                inner_w,
            );
        }
        push_meta_kv(
            &mut detail_lines,
            "Source",
            &f.source_ref,
            Style::default().fg(t.fg_dim),
            t.border_muted,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Scope",
            &f.sensitivity,
            Style::default().fg(if f.sensitivity == "private_local" {
                t.yellow
            } else {
                t.cyan
            }),
            t.border_muted,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Updated",
            &format_unix_local(f.updated_at),
            Style::default().fg(t.fg_dim),
            t.border_muted,
            &t,
            inner_w,
        );
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "Select a memory fact to inspect provenance, date, and privacy scope. Press Alt+C to consolidate.",
            Style::default().fg(t.fg_dim),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "MEMORY FACT",
        &header_detail,
        detail_lines,
        &mut app.memory_preview_scroll,
        &mut app.memory_preview_max_scroll,
        &t,
    );
}

/// Split-pane live Hyprland desktop ACI inspector (`/desktop`).
pub(super) fn draw_desktop_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme.clone();
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(46),
            Constraint::Length(3),
            Constraint::Percentage(54),
        ])
        .split(area);
    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<omafind_core::desktop_aci::DesktopWindow> = app
        .filtered_desktop_windows()
        .into_iter()
        .cloned()
        .collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.desktop_selected.min(filtered.len() - 1)
    };
    let selected_win = filtered.get(selected_idx).cloned();

    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let list_detail = format!("{} visible", filtered.len());
    let list_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "WINDOWS",
        &list_detail,
        &list_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.desktop_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Inspecting Hyprland workspaces and windows…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        let primary = app
            .desktop_error
            .as_deref()
            .unwrap_or("No windows match this filter");
        render_empty_left_pane(
            frame,
            left_rows[1],
            primary,
            "Press Ctrl+R to refresh or Esc to clear filter.",
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|w| {
                let status_glyph = if w.focused {
                    Some(("●", t.green))
                } else if w.floating {
                    Some(("◇", t.cyan))
                } else {
                    Some(("○", t.fg_dim))
                };
                let ws_label = format!("ws {}", w.workspace_name);
                NavCard {
                    status_glyph,
                    tag: if w.sensitive { "PRIV" } else { "WIN" },
                    title: if w.class.is_empty() {
                        w.address.clone()
                    } else {
                        w.class.clone()
                    },
                    right_meta: ws_label,
                    right_color: if w.focused { Some(t.green) } else { None },
                    subtitle: vec![(w.title.clone(), t.fg_dim)],
                }
            })
            .collect();
        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);
    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'_>> = Vec::new();
    let header_detail = selected_win
        .as_ref()
        .map(|w| format!("{} · ws {}", w.ref_id, w.workspace_name))
        .unwrap_or_default();

    if let Some(ref w) = selected_win {
        detail_lines.push(Line::styled(
            if w.title.is_empty() {
                w.class.clone()
            } else {
                w.title.clone()
            },
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        ));
        detail_lines.push(Line::raw(""));
        push_meta_kv(
            &mut detail_lines,
            "Ref",
            &w.ref_id,
            Style::default().fg(t.cyan).add_modifier(Modifier::BOLD),
            t.cyan,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Class",
            &w.class,
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            t.accent,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Workspace",
            &format!("{} (id {})", w.workspace_name, w.workspace_id),
            Style::default().fg(t.fg),
            t.border_muted,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Address",
            &w.address,
            Style::default().fg(t.fg_dim),
            t.border_muted,
            &t,
            inner_w,
        );
        let mut flags = Vec::new();
        if w.focused {
            flags.push("focused");
        }
        if w.floating {
            flags.push("floating");
        }
        if w.hidden {
            flags.push("hidden");
        }
        if w.sensitive {
            flags.push("sensitive-redacted");
        }
        if !flags.is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "State",
                &flags.join(" · "),
                Style::default().fg(t.green),
                t.green,
                &t,
                inner_w,
            );
        }
    } else if let Some(ref snap) = app.desktop_snapshot {
        detail_lines.push(Line::styled(
            format!(
                "Active workspace: {} (id {}) · {} window(s)",
                snap.active_workspace_name,
                snap.active_workspace_id,
                snap.windows.len()
            ),
            Style::default().fg(t.fg),
        ));
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "Select a window and press Enter to focus it in Hyprland, or Ctrl+R to refresh.",
            Style::default().fg(t.fg_dim),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "WINDOW DETAIL",
        &header_detail,
        detail_lines,
        &mut app.desktop_preview_scroll,
        &mut app.desktop_preview_max_scroll,
        &t,
    );
}

pub(super) fn draw_brief_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(46),
            Constraint::Length(3),
            Constraint::Percentage(54),
        ])
        .split(area);
    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<omafind_core::db::BriefItem> =
        app.filtered_brief_items().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.brief_selected.min(filtered.len() - 1)
    };
    let horizon = app
        .daily_brief
        .as_ref()
        .map(|b| b.horizon_days)
        .unwrap_or(14);

    let left_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[0]);
    let list_detail = format!("{} items · {}d", filtered.len(), horizon);
    let list_pos = if filtered.is_empty() {
        String::new()
    } else {
        format!("{} / {}", selected_idx + 1, filtered.len())
    };
    draw_pane_micro_header(
        frame,
        left_rows[0],
        "DAILY BRIEF",
        &list_detail,
        &list_pos,
        3,
        2,
        &t,
        t.bg,
    );

    if !app.brief_loaded {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "Generating grounded daily brief…",
            "",
            &t,
            t.bg,
        );
    } else if filtered.is_empty() {
        render_empty_left_pane(
            frame,
            left_rows[1],
            "All clear — no upcoming deadlines or pending drafts",
            "Press Ctrl+R to refresh or Esc to go back.",
            &t,
            t.bg,
        );
    } else {
        let cards: Vec<NavCard> = filtered
            .iter()
            .map(|item| {
                let (glyph, tag, col) = match item.category.as_str() {
                    "pending" => ("◆", "DRAFT", t.red),
                    "deadline" => ("▲", "DUE", t.yellow),
                    "awaiting_reply" => ("●", "REPLY", t.cyan),
                    _ => ("◇", "PROMISE", t.green),
                };
                NavCard {
                    status_glyph: Some((glyph, col)),
                    tag,
                    title: item.title.clone(),
                    right_meta: item.badge.clone(),
                    right_color: Some(col),
                    subtitle: vec![(item.subtitle.clone(), t.fg_dim)],
                }
            })
            .collect();
        draw_nav_card_list(frame, left_rows[1], &cards, selected_idx, &t, t.bg);
    }

    draw_floating_vdivider(frame, cols[1], t.border_muted, t.bg);

    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(cols[2]);
    let pad_x: u16 = 3;
    let inner_w = right_rows[1].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut detail_lines: Vec<Line<'static>> = Vec::new();
    let header_detail = filtered
        .get(selected_idx)
        .map(|it| it.category.replace('_', " "))
        .unwrap_or_default();

    if let Some(it) = filtered.get(selected_idx) {
        push_meta_kv(
            &mut detail_lines,
            "Title",
            &it.title,
            Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
            t.accent,
            &t,
            inner_w,
        );
        if !it.badge.is_empty() {
            push_meta_kv(
                &mut detail_lines,
                "Status",
                &it.badge,
                Style::default().fg(t.yellow).add_modifier(Modifier::BOLD),
                t.yellow,
                &t,
                inner_w,
            );
        }
        push_meta_kv(
            &mut detail_lines,
            "Summary",
            &it.subtitle,
            Style::default().fg(t.fg),
            t.border_muted,
            &t,
            inner_w,
        );
        push_meta_kv(
            &mut detail_lines,
            "Source",
            &it.source_ref,
            Style::default().fg(t.fg_dim),
            t.border_muted,
            &t,
            inner_w,
        );
        if !it.detail.trim().is_empty() {
            detail_lines.push(Line::raw(""));
            for ln in it.detail.lines().take(24) {
                detail_lines.push(Line::styled(ln.to_string(), Style::default().fg(t.fg)));
            }
        }
    } else {
        detail_lines.push(Line::raw(""));
        detail_lines.push(Line::styled(
            "Press Alt+S to ask local AI for an executive summary, or Ctrl+R to refresh.",
            Style::default().fg(t.fg_dim),
        ));
    }

    render_right_scroll_pane(
        frame,
        right_rows[0],
        right_rows[1],
        "BRIEF DETAIL",
        &header_detail,
        detail_lines,
        &mut app.brief_preview_scroll,
        &mut app.brief_preview_max_scroll,
        &t,
    );
}
