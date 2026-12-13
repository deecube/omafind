//! Landing welcome pulse (`INDEX`, `ATTENTION`, `RECENT`, `JUMP`).

use super::helpers::{
    clean_sender_parts, format_comma_usize, format_compact_date, format_compact_root_label,
    session_channel_and_title, truncate_line,
};
use crate::state::{AppState, LandingJumpAction};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

pub(super) fn build_welcome_lines(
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

    // 2. Quick Actions (silent when empty: fresh OTPs, meeting join links, active tracking URLs).
    if let Some(ref dig) = app.status.attention_digest {
        if !dig.quick_actions.is_empty() {
            out.push(Line::raw(""));
            out.push(Line::raw(""));
            let mut qa_hdr = vec![Span::styled(
                "QUICK",
                Style::default()
                    .fg(t.fg_dim)
                    .add_modifier(Modifier::BOLD),
            )];
            if app.show_inline_hints {
                let hdr_right = "click OTP to copy · link to open";
                let hdr_gap = usable_w.saturating_sub(5 + hdr_right.chars().count()).max(2);
                qa_hdr.push(Span::raw(" ".repeat(hdr_gap)));
                qa_hdr.push(Span::styled(hdr_right, Style::default().fg(t.border_muted)));
            }
            out.push(Line::from(qa_hdr));
            for (idx, qa) in dig.quick_actions.iter().take(3).enumerate() {
                let is_otp = qa.kind == omafind_core::quick_extract::QuickActionKind::Otp;
                let action = if is_otp {
                    LandingJumpAction::QuickCopy(idx)
                } else {
                    LandingJumpAction::QuickOpen(idx)
                };
                hits.push((out.len(), action));
                let badge = format!("{:<5}  ", qa.kind.badge());
                let badge_col = if is_otp { t.accent } else { t.cyan };
                out.push(Line::from(vec![
                    Span::styled(
                        badge,
                        Style::default()
                            .fg(badge_col)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        truncate_line(&qa.label, usable_w.saturating_sub(7)),
                        Style::default().fg(if is_otp { t.fg_bright } else { t.fg }),
                    ),
                ]));
            }
        }
    }

    // 3. Attention Now (high-signal digest highlights: pending replies, recent receipts, drafts).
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
