//! MIME email parsing, threading, IMAP date formatting, and archive folder classification.

use super::is_archive_folder;
use super::sanitize::{html_to_text, normalize_subject_for_thread, normalize_whitespace};
use mail_parser::{Address, MessageParser, MimeHeaders};
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::MessageInput;
use omafind_core::util::unix_secs;

/// Converts Unix timestamp into IMAP SEARCH date (`02-Nov-2026`) cleanly in pure Rust.
pub(crate) fn format_imap_since_date(days_back: u32) -> String {
    let target_secs = unix_secs()
        .saturating_sub((days_back as i64) * 86_400)
        .max(0);
    let days_since_epoch = target_secs / 86_400;
    let (year, month, day) = civil_from_days(days_since_epoch);
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mon_name = MONTHS[(month.saturating_sub(1) as usize).min(11)];
    format!("{day:02}-{mon_name}-{year:04}")
}

/// Howard Hinnant civil-from-days algorithm (public domain), zero chrono bloat.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

fn format_address(addr: &Address<'_>) -> Vec<String> {
    let mut out = Vec::new();
    match addr {
        Address::List(list) => {
            for a in list {
                match (&a.name, &a.address) {
                    (Some(n), Some(e)) => out.push(format!("{} <{}>", n.trim(), e.trim())),
                    (None, Some(e)) => out.push(e.trim().to_string()),
                    (Some(n), None) => out.push(n.trim().to_string()),
                    (None, None) => {}
                }
            }
        }
        Address::Group(groups) => {
            for g in groups {
                for a in &g.addresses {
                    if let Some(e) = &a.address {
                        out.push(e.trim().to_string());
                    }
                }
            }
        }
    }
    out
}

fn extract_thread_id(
    msg: &mail_parser::Message<'_>,
    subject: &str,
    folder: &str,
    uid: u32,
) -> String {
    if let Some(first_ref) = msg
        .references()
        .as_text_list()
        .and_then(|l| l.into_iter().find(|s| !s.trim().is_empty()))
    {
        return first_ref.trim().to_string();
    }
    if let Some(in_reply) = msg
        .in_reply_to()
        .as_text_list()
        .and_then(|l| l.into_iter().find(|s| !s.trim().is_empty()))
    {
        return in_reply.trim().to_string();
    }
    if let Some(msg_id) = msg.message_id() {
        let trimmed = msg_id.trim();
        if !trimmed.is_empty() {
            // Root emails use their own RFC 5322 Message-ID so future replies referencing
            // `References: <root_id>` / `In-Reply-To: <root_id>` join the exact same thread!
            return trimmed.to_string();
        }
    }
    let norm = normalize_subject_for_thread(subject);
    if !norm.is_empty() {
        format!("subj:{norm}")
    } else {
        format!("imap:{folder}:{uid}")
    }
}

pub(crate) fn parse_raw_email(
    account_name: &str,
    folder: &str,
    uid: u32,
    raw: &[u8],
    cfg: &EmailConnectorConfig,
) -> Option<MessageInput> {
    let parsed = MessageParser::default().parse(raw)?;

    let sender = parsed
        .from()
        .map(format_address)
        .and_then(|v| v.into_iter().next())
        .unwrap_or_else(|| "Unknown Sender".into());

    let mut recipients = parsed.to().map(format_address).unwrap_or_default();
    if let Some(cc) = parsed.cc() {
        recipients.extend(format_address(cc));
    }

    let subject = parsed.subject().unwrap_or("(No Subject)").trim().to_string();
    let now = unix_secs();
    let sent_at = parsed
        .date()
        .map(|d| d.to_timestamp())
        .filter(|&ts| ts > 0)
        .map(|ts| ts.min(now.saturating_add(86_400)))
        .unwrap_or(now);
    let thread_id = extract_thread_id(&parsed, &subject, folder, uid);

    let body_text = {
        let mut plain_parts = Vec::new();
        for i in 0..parsed.text_body_count() {
            if let Some(part) = parsed.text_part(i) {
                if let Some(txt) = part.text_contents() {
                    let norm = normalize_whitespace(txt);
                    if !norm.is_empty() {
                        plain_parts.push(norm);
                    }
                }
            }
        }
        if !plain_parts.is_empty() {
            plain_parts.join("\n\n")
        } else {
            let mut html_parts = Vec::new();
            for i in 0..parsed.html_body_count() {
                if let Some(html) = parsed.body_html(i) {
                    let norm = html_to_text(html.as_ref());
                    if !norm.is_empty() {
                        html_parts.push(norm);
                    }
                }
            }
            html_parts.join("\n\n")
        }
    };

    let attachments: Vec<String> = parsed
        .attachments()
        .filter_map(|att| {
            let raw_name = att.attachment_name()?.trim();
            let base = std::path::Path::new(raw_name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(raw_name);
            let clean: String = base.chars().filter(|c| !c.is_control()).collect();
            (!clean.is_empty()).then_some(clean)
        })
        .collect();

    let canonical_id = parsed
        .message_id()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| format!("email:{account_name}:{id}"))
        .unwrap_or_else(|| format!("email:{account_name}:{folder}:{uid}"));

    Some(MessageInput {
        id: canonical_id,
        connector: "email".into(),
        chat_or_folder: folder.to_string(),
        thread_id,
        sender,
        recipients,
        subject,
        sent_at,
        sensitivity: cfg.sensitivity,
        body_text,
        attachments,
        archived: is_archive_folder(folder),
    })
}
