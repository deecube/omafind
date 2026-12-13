//! Editorial-grade Omarchy right-pane email reader:
//! - Talon-style sequential line zone segmentation (Carvalho & Cohen, CMU 2004 / Mailgun Talon)
//!   folding quoted reply chains, multi-line reply headers, mobile signatures, and legal disclaimers
//! - Aligned 2-column key-value & multi-column table rendering
//! - Clean numbered link footnotes (`[1]`) and crisp 82-column editorial reading measure.

use crate::theme::ThemePalette;
use omafind_core::config::extract_email_account_from_message_id;
use omafind_core::db::{EmailEnvelopeMeta, MessageRecord};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

const MAX_READING_MEASURE: usize = 82;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmailZone {
    Primary,
    Signature,
    QuotedReply,
    LegalFooter,
}

#[derive(Debug, Clone)]
pub struct SegmentedEmail {
    pub lines: Vec<(EmailZone, String)>,
    pub footnotes: Vec<(usize, String)>,
    pub folded_line_count: usize,
}

fn is_reply_header_line(line: &str, next_line: Option<&str>) -> bool {
    let t = line.trim();
    let low = t.to_ascii_lowercase();
    if low.starts_with("-----original message-----")
        || low.starts_with("-----forwarded message-----")
        || low.starts_with("---------- forwarded message")
        || low.starts_with("begin forwarded message:")
        || (t.len() >= 10 && t.chars().all(|c| c == '_'))
    {
        return true;
    }
    // Gmail / Apple Mail: `On Fri, Dec 12, 2026 at 4:15 PM John <john@x.com> wrote:`
    // (handles both single-line and 2-line wrapped variants).
    if low.starts_with("on ") && (low.contains(" wrote:") || low.ends_with("wrote:")) {
        return true;
    }
    if low.starts_with("on ") {
        if let Some(nxt) = next_line {
            let nl = nxt.trim().to_ascii_lowercase();
            if nl.ends_with("wrote:") || nl.contains("> wrote:") {
                return true;
            }
        }
    }
    // Outlook quote header block: `From: ...` followed closely by `Sent:` or `Date:` or `To:`
    if low.starts_with("from:") {
        if let Some(nxt) = next_line {
            let nl = nxt.trim().to_ascii_lowercase();
            if nl.starts_with("sent:") || nl.starts_with("date:") || nl.starts_with("to:") {
                return true;
            }
        }
    }
    false
}

fn is_legal_footer_start(line: &str) -> bool {
    let low = line.trim().to_ascii_lowercase();
    if low.len() < 24 {
        return false;
    }
    low.contains("this email and any attachments are confidential")
        || low.contains("this e-mail and any attachments are confidential")
        || low.contains("this message is intended only for")
        || low.contains("this email is intended solely for")
        || low.contains("privileged and confidential")
        || low.contains("if you have received this email in error")
        || low.contains("if you received this message in error")
        || low.contains("please consider the environment before printing")
        || low.contains("you are receiving this email because")
        || low.contains("you received this email because")
        || low.contains("to stop receiving these emails")
        || low.contains("do not reply to this automated email")
        || low.contains("this is a system generated email")
        || low.contains("this is an automatically generated email")
        || low.contains("disclaimer:")
        || low.contains("confidentiality notice")
}

fn is_signature_start(line: &str, remaining_non_empty: usize) -> bool {
    let t = line.trim();
    if t == "--" || t == "-- " || t == "---" {
        return remaining_non_empty <= 8;
    }
    let low = t.to_ascii_lowercase();
    if low.starts_with("sent from my iphone")
        || low.starts_with("sent from my ipad")
        || low.starts_with("sent from my android")
        || low.starts_with("sent from mail for")
        || low.starts_with("get outlook for")
        || low.starts_with("sent via ")
    {
        return true;
    }
    if remaining_non_empty <= 6
        && matches!(
            low.trim_end_matches([',', '.', '!']),
            "best"
                | "best regards"
                | "kind regards"
                | "warm regards"
                | "regards"
                | "thanks"
                | "thanks & regards"
                | "thank you"
                | "cheers"
                | "sincerely"
                | "yours sincerely"
                | "yours truly"
                | "warmly"
        )
    {
        return true;
    }
    false
}

/// Segments an email body into `Primary`, `Signature`, `QuotedReply`, `LegalFooter`, and
/// extracted `[n]` link footnotes in O(N) time.
pub fn segment_email_body(raw_body: &str) -> SegmentedEmail {
    let raw_lines: Vec<&str> = raw_body.lines().collect();
    let mut footnotes: Vec<(usize, String)> = Vec::new();
    let mut content_end = raw_lines.len();

    // Detect trailing `Links:` footnote tray appended by our sanitizer.
    if let Some(pos) = raw_lines.iter().rposition(|l| l.trim() == "Links:") {
        let mut parsed_links = Vec::new();
        let mut valid_block = false;
        for l in &raw_lines[pos + 1..] {
            let t = l.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(after_open) = t.strip_prefix('[') {
                if let Some((num_s, rest)) = after_open.split_once(']') {
                    if let Ok(num) = num_s.parse::<usize>() {
                        let url = rest.trim();
                        if url.starts_with("https://") || url.starts_with("http://") {
                            parsed_links.push((num, url.to_string()));
                            valid_block = true;
                            continue;
                        }
                    }
                }
            }
            valid_block = false;
            break;
        }
        if valid_block && !parsed_links.is_empty() {
            footnotes = parsed_links;
            content_end = pos;
        }
    }

    let body_lines = &raw_lines[..content_end];
    let mut non_empty_after = vec![0usize; body_lines.len()];
    let mut running = 0usize;
    for i in (0..body_lines.len()).rev() {
        non_empty_after[i] = running;
        if !body_lines[i].trim().is_empty() {
            running += 1;
        }
    }

    let mut out: Vec<(EmailZone, String)> = Vec::with_capacity(body_lines.len());
    let mut in_quote_chain = false;
    let mut in_legal_footer = false;
    let mut in_signature = false;
    let mut folded_line_count = 0usize;

    for (i, raw_line) in body_lines.iter().enumerate() {
        let trimmed = raw_line.trim_end();
        let next_non_empty = body_lines[i + 1..]
            .iter()
            .copied()
            .find(|l| !l.trim().is_empty());

        if !in_quote_chain && !in_legal_footer {
            if is_reply_header_line(trimmed, next_non_empty) {
                in_quote_chain = true;
            } else if is_legal_footer_start(trimmed) {
                in_legal_footer = true;
            } else if !in_signature && is_signature_start(trimmed, non_empty_after[i]) {
                in_signature = true;
            }
        }

        let zone = if in_legal_footer {
            EmailZone::LegalFooter
        } else if in_quote_chain || trimmed.trim_start().starts_with('>') {
            EmailZone::QuotedReply
        } else if in_signature {
            EmailZone::Signature
        } else {
            EmailZone::Primary
        };

        if matches!(zone, EmailZone::QuotedReply | EmailZone::LegalFooter) && !trimmed.is_empty() {
            folded_line_count += 1;
        }
        out.push((zone, trimmed.to_string()));
    }

    SegmentedEmail {
        lines: out,
        footnotes,
        folded_line_count,
    }
}

fn parse_pipe_row(line: &str) -> Option<Vec<String>> {
    let t = line.trim();
    if !(t.starts_with("| ") && t.ends_with(" |")) {
        return None;
    }
    let inner = &t[2..t.len() - 2];
    let cells: Vec<String> = inner.split(" | ").map(|c| c.trim().to_string()).collect();
    if cells.len() >= 2 && cells.len() <= 5 {
        Some(cells)
    } else {
        None
    }
}

fn account_display_badge(msg_id: &str, env: &EmailEnvelopeMeta) -> Option<&'static str> {
    let acct = if !env.account.is_empty() {
        env.account.as_str()
    } else {
        extract_email_account_from_message_id(msg_id).unwrap_or("")
    };
    if acct.eq_ignore_ascii_case("gmail") {
        Some("Gmail")
    } else if acct.eq_ignore_ascii_case("primary") {
        if env.to_addrs.iter().any(|a| a.contains("icloud.com")) {
            Some("iCloud")
        } else {
            Some("Primary")
        }
    } else {
        None
    }
}

fn category_badge(cat: &str, t: &ThemePalette) -> (&'static str, ratatui::style::Color) {
    match cat {
        "personal" => ("CORE", t.cyan),
        "receipt" => ("RCPT", t.yellow),
        "newsletter" => ("NEWS", t.accent),
        "automated" => ("UPDT", t.fg_dim),
        "promo" => ("PRMO", t.border_muted),
        _ => ("MAIL", t.cyan),
    }
}

fn clean_sender_parts(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim();
    if let Some(lt) = trimmed.find('<') {
        if let Some(gt) = trimmed[lt + 1..].find('>') {
            let name = trimmed[..lt].trim().trim_matches('"').trim();
            let addr = trimmed[lt + 1..lt + 1 + gt].trim();
            if !name.is_empty() && !addr.is_empty() {
                return (name.to_string(), Some(addr.to_string()));
            }
            if !addr.is_empty() {
                return (addr.to_string(), None);
            }
        }
    }
    (trimmed.to_string(), None)
}

fn style_inline_footnote_spans(
    text: &str,
    base_style: Style,
    accent_style: Style,
) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find(']') {
            let inside = &after[..close];
            if !inside.is_empty()
                && inside.len() <= 2
                && inside.chars().all(|c| c.is_ascii_digit())
            {
                if open > 0 {
                    spans.push(Span::styled(rest[..open].to_string(), base_style));
                }
                spans.push(Span::styled(format!("[{inside}]"), accent_style));
                rest = &after[close + 1..];
                continue;
            }
        }
        spans.push(Span::styled(rest[..open + 1].to_string(), base_style));
        rest = after;
    }
    if !rest.is_empty() {
        spans.push(Span::styled(rest.to_string(), base_style));
    }
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), base_style));
    }
    spans
}

fn wrap_plain_words(text: &str, max_cols: usize) -> Vec<String> {
    let cap = max_cols.max(12);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        if cur.is_empty() {
            if wlen <= cap {
                cur.push_str(word);
                cur_len = wlen;
            } else {
                let mut buf = String::new();
                for ch in word.chars() {
                    buf.push(ch);
                    if buf.chars().count() >= cap {
                        out.push(std::mem::take(&mut buf));
                    }
                }
                if !buf.is_empty() {
                    cur = buf;
                    cur_len = cur.chars().count();
                }
            }
        } else if cur_len + 1 + wlen <= cap {
            cur.push(' ');
            cur.push_str(word);
            cur_len += 1 + wlen;
        } else {
            out.push(std::mem::take(&mut cur));
            cur.push_str(word);
            cur_len = wlen;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn render_table_block(
    out: &mut Vec<Line<'static>>,
    rows: &[Vec<String>],
    reading_width: usize,
    t: &ThemePalette,
) {
    if rows.is_empty() {
        return;
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(2);
    if cols == 2 {
        // Editorial 2-column key-value block (receipts, invoices, policy summaries).
        let label_w = rows
            .iter()
            .filter_map(|r| r.first().map(|s| s.chars().count()))
            .max()
            .unwrap_or(10)
            .clamp(8, 24);
        let val_w = reading_width.saturating_sub(label_w + 8).max(16);
        for r in rows {
            let k = r.first().map(String::as_str).unwrap_or("");
            let v = r.get(1).map(String::as_str).unwrap_or("");
            let padded_k = format!("{k:<label_w$}");
            let wrapped_v = wrap_plain_words(v, val_w);
            for (idx, vline) in wrapped_v.iter().enumerate() {
                if idx == 0 {
                    out.push(Line::from(vec![
                        Span::raw("    "),
                        Span::styled(padded_k.clone(), Style::default().fg(t.fg_dim)),
                        Span::raw("  "),
                        Span::styled(vline.clone(), Style::default().fg(t.fg_bright)),
                    ]));
                } else {
                    out.push(Line::from(vec![
                        Span::raw(format!("    {}  ", " ".repeat(label_w))),
                        Span::styled(vline.clone(), Style::default().fg(t.fg_bright)),
                    ]));
                }
            }
        }
    } else {
        // Multi-column aligned compact grid (order line items, itineraries).
        let avail = reading_width.saturating_sub(4 + (cols.saturating_sub(1)) * 3);
        let max_per_col = (avail / cols.max(1)).max(8);
        let mut widths = vec![0usize; cols];
        for r in rows {
            for (c, cell) in r.iter().enumerate() {
                widths[c] = widths[c].max(cell.chars().count().min(max_per_col));
            }
        }
        for (row_idx, r) in rows.iter().enumerate() {
            let mut spans = vec![Span::raw("    ")];
            let cell_style = if row_idx == 0 && rows.len() > 2 {
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t.fg)
            };
            for (c, w) in widths.iter().enumerate() {
                if c > 0 {
                    spans.push(Span::styled(" │ ", Style::default().fg(t.border_muted)));
                }
                let raw = r.get(c).map(String::as_str).unwrap_or("");
                let clipped: String = if raw.chars().count() > *w {
                    let mut s: String = raw.chars().take(w.saturating_sub(1)).collect();
                    s.push('…');
                    s
                } else {
                    format!("{raw:<w$}")
                };
                spans.push(Span::styled(clipped, cell_style));
            }
            out.push(Line::from(spans));
        }
    }
}

/// Renders an entire email thread into editorial Omarchy `Line<'static>` rows for the right pane.
pub fn render_email_thread_lines(
    title: &str,
    messages: &[MessageRecord],
    inner_width: usize,
    expand_quotes: bool,
    show_inline_hints: bool,
    t: &ThemePalette,
    format_date: impl Fn(i64) -> String,
) -> Vec<Line<'static>> {
    let reading_width = inner_width.clamp(24, MAX_READING_MEASURE);
    let mut out: Vec<Line<'static>> = Vec::new();
    let accent = t.accent;

    // Top Subject + Category + Account Envelope Banner
    if let Some(latest) = messages.last() {
        let env = EmailEnvelopeMeta::from_json(&latest.envelope_json);
        let subject_text = if latest.subject.trim().is_empty() {
            title.trim()
        } else {
            latest.subject.trim()
        };
        let (cat_tag, cat_col) = category_badge(&latest.mail_category, t);
        let subj_style = Style::default()
            .fg(t.fg_bright)
            .add_modifier(Modifier::BOLD);
        let wrapped_subj = wrap_plain_words(subject_text, reading_width.saturating_sub(4));
        let mut badge_spans = vec![
            Span::styled(
                format!("[{cat_tag}]"),
                Style::default().fg(cat_col).add_modifier(Modifier::BOLD),
            ),
        ];
        if let Some(acct_lbl) = account_display_badge(&latest.id, &env) {
            badge_spans.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            badge_spans.push(Span::styled(acct_lbl, Style::default().fg(t.fg_dim)));
        }
        if env.imap_flagged {
            badge_spans.push(Span::styled("  ★", Style::default().fg(t.yellow)));
        }
        if env.imap_answered {
            badge_spans.push(Span::styled("  ↩ replied", Style::default().fg(t.green)));
        }
        let badge_width: usize = badge_spans
            .iter()
            .map(|s| s.content.chars().count())
            .sum();
        let last_subj_idx = wrapped_subj.len().saturating_sub(1);
        for (si, sline) in wrapped_subj.into_iter().enumerate() {
            if si == last_subj_idx
                && sline.chars().count() + 2 + badge_width <= reading_width.saturating_sub(2)
            {
                let mut spans = vec![
                    Span::raw("  "),
                    Span::styled(sline, subj_style),
                    Span::raw("  "),
                ];
                spans.append(&mut badge_spans);
                out.push(Line::from(spans));
            } else {
                out.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(sline, subj_style),
                ]));
            }
        }
        if !badge_spans.is_empty() {
            let mut spans = vec![Span::raw("  ")];
            spans.extend(badge_spans);
            out.push(Line::from(spans));
        }

        // Compact `To:` / `Cc:` + classification reason micro-line
        let mut meta_parts: Vec<Span<'static>> = vec![Span::raw("  ")];
        let to_list = if !env.to_addrs.is_empty() {
            &env.to_addrs
        } else {
            &latest.recipients
        };
        if !to_list.is_empty() {
            let shown: Vec<String> = to_list.iter().take(2).cloned().collect();
            let extra = to_list.len().saturating_sub(2);
            let to_str = if extra > 0 {
                format!("{} +{extra}", shown.join(", "))
            } else {
                shown.join(", ")
            };
            meta_parts.push(Span::styled("To ", Style::default().fg(t.border_muted)));
            meta_parts.push(Span::styled(to_str, Style::default().fg(t.fg_dim)));
        }
        if !latest.category_reason.trim().is_empty() {
            if meta_parts.len() > 1 {
                meta_parts.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            }
            meta_parts.push(Span::styled(
                latest.category_reason.clone(),
                Style::default().fg(t.border_muted),
            ));
        }
        if meta_parts.len() > 1 {
            out.push(Line::from(meta_parts));
        }
        out.push(Line::styled(
            format!("  {}", "─".repeat(reading_width.saturating_sub(2).min(64))),
            Style::default().fg(t.border_muted),
        ));
        out.push(Line::raw(""));
    }

    for (idx, m) in messages.iter().rev().enumerate() {
        let is_latest = idx == 0;
        if idx > 0 {
            out.push(Line::styled(
                format!("  {}", "─".repeat(reading_width.saturating_sub(2).min(48))),
                Style::default().fg(t.border_muted),
            ));
            out.push(Line::raw(""));
        }

        let (sender_name, sender_addr) = clean_sender_parts(&m.sender);
        let ts = format_date(m.sent_at);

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
                format!("  <{addr}>"),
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
        out.push(Line::raw(""));

        let render_body = if omafind_core::email_html::looks_like_raw_html(&m.body_text) {
            omafind_core::email_html::html_to_text(&m.body_text)
        } else {
            m.body_text.clone()
        };
        let seg = segment_email_body(&render_body);
        let body_col = if is_latest { t.fg } else { t.fg_dim };
        let body_style = Style::default().fg(body_col);
        let heading_style = Style::default()
            .fg(t.fg_bright)
            .add_modifier(Modifier::BOLD);
        let dim_style = Style::default().fg(t.fg_dim);
        let quote_bar_style = Style::default().fg(t.border_muted);
        let link_badge_style = Style::default().fg(accent);

        let mut prev_blank = true;
        let mut table_buf: Vec<Vec<String>> = Vec::new();
        let flush_table = |out: &mut Vec<Line<'static>>, buf: &mut Vec<Vec<String>>| {
            if !buf.is_empty() {
                render_table_block(out, buf, reading_width, t);
                buf.clear();
            }
        };

        for (zone, line) in &seg.lines {
            if !expand_quotes && matches!(zone, EmailZone::QuotedReply | EmailZone::LegalFooter) {
                continue;
            }
            if *zone == EmailZone::Primary {
                if let Some(cells) = parse_pipe_row(line) {
                    table_buf.push(cells);
                    prev_blank = false;
                    continue;
                }
            }
            flush_table(&mut out, &mut table_buf);

            let trimmed = line.trim();
            if trimmed.is_empty() {
                if !prev_blank {
                    out.push(Line::raw(""));
                    prev_blank = true;
                }
                continue;
            }
            prev_blank = false;

            if matches!(zone, EmailZone::QuotedReply | EmailZone::LegalFooter) {
                let text = trimmed.trim_start_matches('>').trim_start();
                for wl in wrap_plain_words(text, reading_width.saturating_sub(6)) {
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("│ ", quote_bar_style),
                        Span::styled(wl, dim_style),
                    ]));
                }
                continue;
            }

            if *zone == EmailZone::Signature {
                for wl in wrap_plain_words(trimmed, reading_width.saturating_sub(4)) {
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(wl, dim_style),
                    ]));
                }
                continue;
            }

            // Primary editorial zone: headings, rules, lists, and prose with inline `[1]` badges.
            if trimmed == "---"
                || trimmed == "***"
                || (trimmed.len() >= 6
                    && trimmed.chars().all(|c| matches!(c, '-' | '=' | '_' | '─' | '*')))
            {
                out.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        "─".repeat(reading_width.saturating_sub(4).min(42)),
                        quote_bar_style,
                    ),
                ]));
            } else if let Some(h) = trimmed
                .strip_prefix("### ")
                .or_else(|| trimmed.strip_prefix("## "))
                .or_else(|| trimmed.strip_prefix("# "))
            {
                if !out.is_empty() && !prev_blank {
                    out.push(Line::raw(""));
                }
                for wl in wrap_plain_words(h.trim(), reading_width.saturating_sub(4)) {
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(wl, heading_style),
                    ]));
                }
            } else if let Some(item) = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("• "))
                .or_else(|| trimmed.strip_prefix("* "))
            {
                let wrapped = wrap_plain_words(item.trim(), reading_width.saturating_sub(6));
                for (wi, wl) in wrapped.iter().enumerate() {
                    let mut spans = vec![
                        Span::raw("  "),
                        if wi == 0 {
                            Span::styled("• ", Style::default().fg(accent))
                        } else {
                            Span::raw("  ")
                        },
                    ];
                    spans.extend(style_inline_footnote_spans(wl, body_style, link_badge_style));
                    out.push(Line::from(spans));
                }
            } else {
                for wl in wrap_plain_words(trimmed, reading_width.saturating_sub(4)) {
                    let mut spans = vec![Span::raw("  ")];
                    spans.extend(style_inline_footnote_spans(&wl, body_style, link_badge_style));
                    out.push(Line::from(spans));
                }
            }
        }
        flush_table(&mut out, &mut table_buf);

        // Attachment chips
        if !m.attachments.is_empty() {
            out.push(Line::raw(""));
            let mut att_spans = vec![Span::raw("  ")];
            for (ai, att_path) in m.attachments.iter().enumerate() {
                if ai > 0 {
                    att_spans.push(Span::raw("   "));
                }
                let fname = std::path::Path::new(att_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(att_path);
                att_spans.push(Span::styled(
                    format!("◻ {fname}"),
                    Style::default().fg(accent),
                ));
            }
            out.push(Line::from(att_spans));
        }

        // Clean link footnote tray
        if !seg.footnotes.is_empty() {
            out.push(Line::raw(""));
            for (fidx, (num, url)) in seg.footnotes.iter().take(6).enumerate() {
                let clean = crate::link_preview::clean_display_url(url);
                let mut fspans = vec![
                    Span::raw("  "),
                    Span::styled(format!("[{num}] "), Style::default().fg(accent)),
                    Span::styled(clean, dim_style),
                ];
                if show_inline_hints && is_latest && fidx == 0 {
                    fspans.push(Span::styled(
                        "   Alt+O open",
                        Style::default().fg(t.border_muted),
                    ));
                }
                out.push(Line::from(fspans));
            }
        }

        // Quiet 1-line fold indicator when quoted history or legal disclaimers are collapsed
        if !expand_quotes && seg.folded_line_count > 0 {
            out.push(Line::raw(""));
            let fold_msg = if show_inline_hints {
                format!(
                    "⋯ {} line{} of quoted history & footer folded  (Alt+Q to expand)",
                    seg.folded_line_count,
                    if seg.folded_line_count == 1 { "" } else { "s" }
                )
            } else {
                format!(
                    "⋯ {} line{} of quoted history & footer folded",
                    seg.folded_line_count,
                    if seg.folded_line_count == 1 { "" } else { "s" }
                )
            };
            out.push(Line::from(vec![
                Span::raw("  "),
                Span::styled(fold_msg, Style::default().fg(t.border_muted)),
            ]));
        }

        out.push(Line::raw(""));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_primary_prose_signature_quoted_chain_and_legal_disclaimer() {
        let body = "\
Hello Debdeep,

Your policy payment is ready:
| Proposal No | 23112094812 |
| Amount Due | ₹18,450.00 |

Please complete payment [1].

Best regards,
Rohan Mehta
HDFC ERGO Support

On Thu, Dec 10, 2026 at 5:10 PM Debdeep Dey <debdeep@icloud.com> wrote:
> Can you confirm my proposal number?
> Thanks!

This email and any attachments are confidential and intended solely for the addressee.

Links:
[1] https://hdfcergo.com/pay/23112094812
";
        let seg = segment_email_body(body);
        assert_eq!(seg.footnotes.len(), 1);
        assert_eq!(seg.footnotes[0].0, 1);
        assert!(seg.folded_line_count >= 3);

        let primary_lines: Vec<&str> = seg
            .lines
            .iter()
            .filter(|(z, _)| *z == EmailZone::Primary)
            .map(|(_, s)| s.as_str())
            .collect();
        assert!(primary_lines.iter().any(|l| l.contains("Hello Debdeep")));
        assert!(primary_lines.iter().any(|l| l.contains("| Proposal No | 23112094812 |")));
        assert!(!primary_lines.iter().any(|l| l.contains("confidential")));
        assert!(!primary_lines.iter().any(|l| l.contains("On Thu, Dec 10")));

        let sig_lines: Vec<&str> = seg
            .lines
            .iter()
            .filter(|(z, _)| *z == EmailZone::Signature)
            .map(|(_, s)| s.as_str())
            .collect();
        assert!(sig_lines.iter().any(|l| l.contains("Rohan Mehta")));
    }

    #[test]
    fn editorial_renderer_folds_quotes_by_default_and_expands_on_toggle() {
        let t = ThemePalette::default();
        let rec = MessageRecord {
            id: "email:gmail:m1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t1".into(),
            sender: "HDFC ERGO <care@hdfcergo.com>".into(),
            recipients: vec!["debdeep2007@gmail.com".into()],
            subject: "Health insurance payment pending".into(),
            sent_at: 1_765_000_000,
            sensitivity: "private_local".into(),
            body_text: "Payment details:\n| Proposal | 12345 |\n| Total | ₹18,450 |\n\nOn Mon, Dec 1, 2026 John wrote:\n> Old repeated quote line\n\nLinks:\n[1] https://hdfcergo.com/pay/12345".into(),
            attachments: vec!["ProposalForm.pdf".into()],
            archived: false,
            mail_category: "receipt".into(),
            category_reason: "Invoice/policy PDF · Amount detected".into(),
            envelope_json: r#"{"account":"gmail","to_addrs":["debdeep2007@gmail.com"]}"#.into(),
        };

        let folded_quiet = render_email_thread_lines(
            &rec.subject,
            std::slice::from_ref(&rec),
            90,
            false,
            false,
            &t,
            |_| "Today".into(),
        );
        let quiet_txt: String = folded_quiet
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(quiet_txt.contains("folded"));
        assert!(!quiet_txt.contains("Alt+Q to expand"));
        assert!(!quiet_txt.contains("Alt+O open"));

        let folded = render_email_thread_lines(
            &rec.subject,
            std::slice::from_ref(&rec),
            90,
            false,
            true,
            &t,
            |_| "Today".into(),
        );
        let folded_txt: String = folded.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n");
        assert!(folded_txt.contains("Proposal"));
        assert!(folded_txt.contains("₹18,450"));
        assert!(folded_txt.contains("ProposalForm.pdf"));
        assert!(folded_txt.contains("Alt+Q to expand"));
        assert!(!folded_txt.contains("Old repeated quote line"));

        let expanded = render_email_thread_lines(
            &rec.subject,
            std::slice::from_ref(&rec),
            90,
            true,
            true,
            &t,
            |_| "Today".into(),
        );
        let expanded_txt: String = expanded.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n");
        assert!(expanded_txt.contains("Old repeated quote line"));
        assert!(!expanded_txt.contains("Alt+Q to expand"));
    }
}
