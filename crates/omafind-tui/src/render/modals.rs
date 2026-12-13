//! Floating modal overlays (`Ctrl+O` observability diagnostics).

use super::helpers::{format_comma_usize, format_compact_root_label, truncate_line};
use crate::state::AppState;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Padding, Paragraph, Wrap};
use ratatui::Frame;

pub(super) fn draw_observability_modal(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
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
