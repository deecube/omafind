//! MIME email parsing, lossless RFC 5322/2919/2369/8058/3834 envelope extraction,
//! precision threading, IMAP date formatting, and archive folder classification.

use super::is_archive_folder;
use super::sanitize::{normalize_subject_for_thread, SanitizedEmailBody};
use mail_parser::{Address, HeaderName, HeaderValue, MessageParser, MimeHeaders};
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::{
    compute_recipient_role, detect_esp_fingerprint, unwrap_privacy_relay_email, EmailEnvelopeMeta,
    MessageInput,
};
use omafind_core::util::unix_secs;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ImapFlags {
    pub answered: bool,
    pub flagged: bool,
    pub seen: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedEmail {
    pub input: MessageInput,
    pub envelope: EmailEnvelopeMeta,
    pub imap_uid: u32,
}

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

fn extract_bare_addresses(addr: &Address<'_>) -> Vec<String> {
    let mut out = Vec::new();
    match addr {
        Address::List(list) => {
            for a in list {
                if let Some(e) = &a.address {
                    let norm = e.trim().to_ascii_lowercase();
                    if !norm.is_empty() && !out.contains(&norm) {
                        out.push(norm);
                    }
                }
            }
        }
        Address::Group(groups) => {
            for g in groups {
                for a in &g.addresses {
                    if let Some(e) = &a.address {
                        let norm = e.trim().to_ascii_lowercase();
                        if !norm.is_empty() && !out.contains(&norm) {
                            out.push(norm);
                        }
                    }
                }
            }
        }
    }
    out
}

fn header_value_to_string(val: &HeaderValue<'_>) -> Option<String> {
    match val {
        HeaderValue::Text(t) => {
            let s = t.trim();
            (!s.is_empty()).then(|| s.to_string())
        }
        HeaderValue::TextList(list) => {
            let joined = list
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(", ");
            (!joined.is_empty()).then_some(joined)
        }
        HeaderValue::Address(addr) => {
            let list = extract_bare_addresses(addr);
            (!list.is_empty()).then(|| list.join(", "))
        }
        _ => None,
    }
}

fn first_header_str(msg: &mail_parser::Message<'_>, name: &str) -> Option<String> {
    let needle = name.to_ascii_lowercase();
    for h in msg.headers() {
        if h.name().eq_ignore_ascii_case(&needle) {
            if let Some(s) = header_value_to_string(h.value()) {
                return Some(s);
            }
        }
    }
    None
}

fn extract_angle_token(raw: &str) -> Option<String> {
    if let Some(lt) = raw.find('<') {
        if let Some(gt) = raw[lt + 1..].find('>') {
            let inner = raw[lt + 1..lt + 1 + gt].trim();
            if !inner.is_empty() {
                return Some(inner.to_string());
            }
        }
    }
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn extract_unsubscribe_url(raw: &str) -> Option<String> {
    let mut mailto_fallback: Option<String> = None;
    for part in raw.split(',') {
        let token = extract_angle_token(part).unwrap_or_else(|| part.trim().to_string());
        if token.starts_with("https://") || token.starts_with("http://") {
            return Some(token);
        }
        if token.starts_with("mailto:") && mailto_fallback.is_none() {
            mailto_fallback = Some(token);
        }
    }
    mailto_fallback
}

fn has_reply_or_fwd_prefix(subject: &str) -> bool {
    let low = subject.trim().to_ascii_lowercase();
    low.starts_with("re:")
        || low.starts_with("fwd:")
        || low.starts_with("fw:")
        || low.starts_with("aw:")
        || low.starts_with("sv:")
}

fn extract_thread_id(
    msg: &mail_parser::Message<'_>,
    account_name: &str,
    from_addr: &str,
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
            // `References: <root_id>` / `In-Reply-To: <root_id>` join the exact same thread.
            return trimmed.to_string();
        }
    }
    // Precision fallback: only merge by normalized subject when the subject explicitly carries a
    // reply/forward prefix AND scope by sender domain so unrelated automated alerts never collapse.
    if has_reply_or_fwd_prefix(subject) {
        let norm = normalize_subject_for_thread(subject);
        if !norm.is_empty() {
            let dom = from_addr.rsplit_once('@').map(|(_, d)| d).unwrap_or("");
            if !dom.is_empty() {
                return format!("subj:{dom}:{norm}");
            }
            return format!("subj:{norm}");
        }
    }
    format!("imap:{account_name}:{folder}:{uid}")
}

pub(crate) fn extract_envelope_meta(
    parsed: &mail_parser::Message<'_>,
    account_name: &str,
    flags: ImapFlags,
    cfg: &EmailConnectorConfig,
) -> EmailEnvelopeMeta {
    let raw_from = parsed
        .from()
        .map(extract_bare_addresses)
        .and_then(|v| v.into_iter().next())
        .unwrap_or_default();
    let from_addr = unwrap_privacy_relay_email(&raw_from).unwrap_or(raw_from);

    let to_addrs = parsed
        .to()
        .map(extract_bare_addresses)
        .unwrap_or_default();
    let cc_addrs = parsed
        .cc()
        .map(extract_bare_addresses)
        .unwrap_or_default();
    let reply_to_addr = parsed
        .reply_to()
        .map(extract_bare_addresses)
        .and_then(|v| v.into_iter().next())
        .map(|a| unwrap_privacy_relay_email(&a).unwrap_or(a));

    let return_path_raw = header_value_to_string(parsed.return_path())
        .or_else(|| first_header_str(parsed, "Return-Path"));
    let return_path_domain = return_path_raw.as_deref().and_then(|rp| {
        let addr = extract_angle_token(rp)?;
        let dom = addr.rsplit_once('@')?.1.trim().to_ascii_lowercase();
        (!dom.is_empty()).then_some(dom)
    });

    let list_id_raw = parsed
        .header(HeaderName::ListId)
        .and_then(header_value_to_string)
        .or_else(|| first_header_str(parsed, "List-Id"));
    let list_id = list_id_raw
        .as_deref()
        .and_then(extract_angle_token)
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let list_unsub_raw = parsed
        .header(HeaderName::ListUnsubscribe)
        .and_then(header_value_to_string)
        .or_else(|| first_header_str(parsed, "List-Unsubscribe"));
    let has_list_unsubscribe = list_unsub_raw.is_some();
    let unsubscribe_url = list_unsub_raw.as_deref().and_then(extract_unsubscribe_url);
    let one_click_unsub = first_header_str(parsed, "List-Unsubscribe-Post")
        .is_some_and(|v| v.to_ascii_lowercase().contains("one-click"));

    let auto_submitted = first_header_str(parsed, "Auto-Submitted")
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty() && v != "no");

    let precedence = first_header_str(parsed, "Precedence")
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());

    let feedback_id = first_header_str(parsed, "Feedback-ID");
    let x_mailer = first_header_str(parsed, "X-Mailer")
        .or_else(|| first_header_str(parsed, "X-SES-Outgoing"))
        .or_else(|| first_header_str(parsed, "X-SG-EID"));

    let esp = detect_esp_fingerprint(
        return_path_domain.as_deref(),
        parsed.message_id(),
        feedback_id.as_deref(),
        x_mailer.as_deref(),
        list_id.as_deref(),
    );

    let recipient_role = compute_recipient_role(&to_addrs, &cc_addrs, &cfg.email_address);
    let recipient_count = (to_addrs.len() + cc_addrs.len()).min(u16::MAX as usize) as u16;
    let has_in_reply_to = parsed
        .in_reply_to()
        .as_text_list()
        .is_some_and(|l| !l.is_empty())
        || parsed
            .references()
            .as_text_list()
            .is_some_and(|l| !l.is_empty());

    EmailEnvelopeMeta {
        account: account_name.to_string(),
        from_addr,
        to_addrs: to_addrs.into_iter().take(8).collect(),
        cc_addrs: cc_addrs.into_iter().take(8).collect(),
        reply_to_addr,
        return_path_domain,
        list_id,
        unsubscribe_url,
        has_list_unsubscribe,
        one_click_unsub,
        auto_submitted,
        precedence,
        esp,
        recipient_role,
        recipient_count,
        has_in_reply_to,
        imap_answered: flags.answered,
        imap_flagged: flags.flagged,
        imap_seen: flags.seen,
    }
}

pub(crate) fn canonical_email_id(
    parsed: &mail_parser::Message<'_>,
    account_name: &str,
    folder: &str,
    uid: u32,
) -> String {
    parsed
        .message_id()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| format!("email:{account_name}:{id}"))
        .unwrap_or_else(|| format!("email:{account_name}:{folder}:{uid}"))
}

/// Parses RFC 5322 headers only (from `BODY.PEEK[HEADER]`) into `(canonical_id, EmailEnvelopeMeta)`
/// for fast zero-body header enrichment of already-indexed emails.
pub(crate) fn parse_headers_only_envelope(
    account_name: &str,
    folder: &str,
    uid: u32,
    raw_headers: &[u8],
    flags: ImapFlags,
    cfg: &EmailConnectorConfig,
) -> Option<(String, EmailEnvelopeMeta)> {
    let mut synthetic = Vec::with_capacity(raw_headers.len() + 4);
    synthetic.extend_from_slice(raw_headers);
    if !raw_headers.ends_with(b"\r\n\r\n") && !raw_headers.ends_with(b"\n\n") {
        synthetic.extend_from_slice(b"\r\n\r\n");
    }
    let parsed = MessageParser::default().parse(&synthetic)?;
    let id = canonical_email_id(&parsed, account_name, folder, uid);
    let env = extract_envelope_meta(&parsed, account_name, flags, cfg);
    Some((id, env))
}

pub(crate) fn parse_raw_email_with_flags(
    account_name: &str,
    folder: &str,
    uid: u32,
    raw: &[u8],
    flags: ImapFlags,
    extra_attachments: &[String],
    cfg: &EmailConnectorConfig,
) -> Option<ParsedEmail> {
    let parsed = MessageParser::default().parse(raw)?;
    let envelope = extract_envelope_meta(&parsed, account_name, flags, cfg);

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
    let thread_id = extract_thread_id(
        &parsed,
        account_name,
        &envelope.from_addr,
        &subject,
        folder,
        uid,
    );

    let mut plain_parts = Vec::new();
    for i in 0..parsed.text_body_count() {
        if let Some(part) = parsed.text_part(i) {
            if let mail_parser::PartType::Text(txt) = &part.body {
                if !txt.trim().is_empty() {
                    plain_parts.push(txt.as_ref().to_string());
                }
            }
        }
    }
    let mut html_parts = Vec::new();
    for i in 0..parsed.html_body_count() {
        if let Some(part) = parsed.html_part(i) {
            if let mail_parser::PartType::Html(html) = &part.body {
                if !html.trim().is_empty() {
                    html_parts.push(html.as_ref().to_string());
                }
            }
        }
    }
    let plain_joined = (!plain_parts.is_empty()).then(|| plain_parts.join("\n\n"));
    let html_joined = (!html_parts.is_empty()).then(|| html_parts.join("\n\n"));
    let body_text = SanitizedEmailBody::from_mime(plain_joined.as_deref(), html_joined.as_deref())
        .into_string();

    let mut attachments: Vec<String> = parsed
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
    for extra in extra_attachments {
        let clean: String = extra.trim().chars().filter(|c| !c.is_control()).collect();
        if !clean.is_empty() && !attachments.iter().any(|a| a.eq_ignore_ascii_case(&clean)) {
            attachments.push(clean);
        }
    }

    let canonical_id = canonical_email_id(&parsed, account_name, folder, uid);

    Some(ParsedEmail {
        imap_uid: uid,
        input: MessageInput {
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
        },
        envelope,
    })
}

/// Synthesizes a minimal RFC 5322 multipart message from raw IMAP `BODY.PEEK[HEADER]` plus
/// selectively fetched `text/plain` / `text/html` MIME sections (decoded cleanly by `mail-parser`),
/// avoiding downloading 25 MB binary attachments over IMAP.
#[cfg(test)]
pub(crate) fn synthesize_partial_mime_email(
    raw_headers: &[u8],
    plain_part: Option<(&[u8], &str, &str)>, // (bytes, transfer_encoding, charset)
    html_part: Option<(&[u8], &str, &str)>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        raw_headers.len()
            + plain_part.map(|(b, _, _)| b.len()).unwrap_or(0)
            + html_part.map(|(b, _, _)| b.len()).unwrap_or(0)
            + 256,
    );
    // Strip top-level Content-Type / Content-Transfer-Encoding / MIME-Version headers
    // (including RFC 5322 folded continuation lines) so our synthetic multipart wrapper takes effect.
    let header_str = String::from_utf8_lossy(raw_headers);
    let mut skipping_folded = false;
    for line in header_str.lines() {
        let clean_line = line.trim_end_matches('\r');
        if clean_line.is_empty() {
            break;
        }
        if clean_line.starts_with(' ') || clean_line.starts_with('\t') {
            if !skipping_folded {
                out.extend_from_slice(clean_line.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            continue;
        }
        let low = clean_line.to_ascii_lowercase();
        if low.starts_with("content-type:")
            || low.starts_with("content-transfer-encoding:")
            || low.starts_with("mime-version:")
        {
            skipping_folded = true;
            continue;
        }
        skipping_folded = false;
        out.extend_from_slice(clean_line.as_bytes());
        out.extend_from_slice(b"\r\n");
    }

    const BOUNDARY: &str = "----omafind_partial_mime_boundary_7f9a";
    out.extend_from_slice(b"MIME-Version: 1.0\r\n");
    out.extend_from_slice(
        format!("Content-Type: multipart/alternative; boundary=\"{BOUNDARY}\"\r\n\r\n").as_bytes(),
    );
    if let Some((bytes, enc, charset)) = plain_part {
        let cs = if charset.is_empty() { "utf-8" } else { charset };
        let te = if enc.is_empty() { "8bit" } else { enc };
        out.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        out.extend_from_slice(format!("Content-Type: text/plain; charset=\"{cs}\"\r\n").as_bytes());
        out.extend_from_slice(format!("Content-Transfer-Encoding: {te}\r\n\r\n").as_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n");
    }
    if let Some((bytes, enc, charset)) = html_part {
        let cs = if charset.is_empty() { "utf-8" } else { charset };
        let te = if enc.is_empty() { "8bit" } else { enc };
        out.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        out.extend_from_slice(format!("Content-Type: text/html; charset=\"{cs}\"\r\n").as_bytes());
        out.extend_from_slice(format!("Content-Transfer-Encoding: {te}\r\n\r\n").as_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::db::RecipientRole;

    #[test]
    fn extracts_rfc_headers_recipient_role_and_esp() {
        let cfg = EmailConnectorConfig {
            email_address: "debdeep2007@gmail.com".into(),
            ..Default::default()
        };
        let raw = concat!(
            "From: Substack Writer <writer@substack.com>\r\n",
            "To: debdeep2007@gmail.com\r\n",
            "Return-Path: <bounce+123@mg.substack.com>\r\n",
            "List-Id: \"Weekly Digest\" <weekly.substack.com>\r\n",
            "List-Unsubscribe: <https://substack.com/unsub?t=abc>, <mailto:unsub@substack.com>\r\n",
            "List-Unsubscribe-Post: List-Unsubscribe=One-Click\r\n",
            "Precedence: bulk\r\n",
            "Message-ID: <m1@substack.com>\r\n",
            "Subject: Weekly AI Notes\r\n",
            "\r\n",
            "Hello readers!\r\n"
        );
        let parsed = parse_raw_email_with_flags(
            "gmail",
            "INBOX",
            42,
            raw.as_bytes(),
            ImapFlags {
                answered: false,
                flagged: true,
                seen: true,
            },
            &[],
            &cfg,
        )
        .expect("parsed");
        assert_eq!(parsed.envelope.account, "gmail");
        assert_eq!(parsed.envelope.list_id.as_deref(), Some("weekly.substack.com"));
        assert!(parsed.envelope.has_list_unsubscribe);
        assert!(parsed.envelope.one_click_unsub);
        assert_eq!(
            parsed.envelope.unsubscribe_url.as_deref(),
            Some("https://substack.com/unsub?t=abc")
        );
        assert_eq!(parsed.envelope.esp.as_deref(), Some("substack"));
        assert_eq!(parsed.envelope.recipient_role, RecipientRole::DirectSoleTo);
        assert!(parsed.envelope.imap_flagged);
    }

    #[test]
    fn synthesizes_partial_mime_preserving_headers_and_decoded_qp_body() {
        let cfg = EmailConnectorConfig {
            email_address: "debdeep2007@gmail.com".into(),
            ..Default::default()
        };
        let headers = concat!(
            "From: Billing <billing@acme.com>\r\n",
            "To: debdeep2007@gmail.com\r\n",
            "Message-ID: <inv-99@acme.com>\r\n",
            "Subject: Invoice #99\r\n",
            "Content-Type: multipart/mixed; boundary=\"orig\"\r\n"
        );
        let html_qp = b"<table><tr><td>Invoice</td><td>#99</td></tr><tr><td>Total</td><td>=E2=82=B94,500</td></tr></table>";
        let synth = synthesize_partial_mime_email(
            headers.as_bytes(),
            None,
            Some((html_qp, "quoted-printable", "utf-8")),
        );
        let parsed = parse_raw_email_with_flags(
            "gmail",
            "[Gmail]/All Mail",
            7,
            &synth,
            ImapFlags::default(),
            &["Invoice_99.pdf".into()],
            &cfg,
        )
        .expect("parsed partial");
        assert_eq!(parsed.input.id, "email:gmail:inv-99@acme.com");
        assert_eq!(parsed.input.attachments, vec!["Invoice_99.pdf"]);
        assert!(parsed.input.body_text.contains("| Invoice | #99 |"));
        assert!(parsed.input.body_text.contains("₹4,500"));
    }

    #[test]
    fn html_only_newsletter_never_stores_raw_html_in_body_text() {
        let cfg = EmailConnectorConfig {
            email_address: "debdeep2007@gmail.com".into(),
            ..Default::default()
        };
        let raw = concat!(
            "From: The Ken <info@the-ken.com>\r\n",
            "To: debdeep2007@gmail.com\r\n",
            "Message-ID: <ken-walmart@ap-south-1.amazonses.com>\r\n",
            "Subject: How Walmart took control of Flipkart's board\r\n",
            "Content-Type: text/html; charset=\"utf-8\"\r\n",
            "\r\n",
            "<!DOCTYPE html><head><style type=\"text/css\">#email-template{margin:auto;}</style></head>",
            "<body><div class=\"for_preview\" style=\"display: none !important\">Preview</div>",
            "<div class=\"mobile-only\" style=\"display:none;\"><p>Unclosed mobile header</div>",
            "<p>Good Morning Debdeep,</p>",
            "<p>Kalyan Krishnamurthy spent more than 11 years at Flipkart.</p>",
            "<p><a href=\"https://the-ken.com/story/walmart/?utm_source=daily\">Read the full story</a></p>",
            "</body>"
        );
        let parsed = parse_raw_email_with_flags(
            "gmail",
            "INBOX",
            99,
            raw.as_bytes(),
            ImapFlags::default(),
            &[],
            &cfg,
        )
        .expect("parsed html-only newsletter");
        assert!(!parsed.input.body_text.contains("<!DOCTYPE"));
        assert!(!parsed.input.body_text.contains("#email-template"));
        assert!(!parsed.input.body_text.contains("Unclosed mobile header"));
        assert!(parsed.input.body_text.contains("Good Morning Debdeep,"));
        assert!(parsed.input.body_text.contains("Kalyan Krishnamurthy spent more than 11 years at Flipkart."));
        assert!(parsed.input.body_text.contains("Read the full story [1]"));
        assert!(parsed.input.body_text.contains("[1] https://the-ken.com/story/walmart/"));
    }
}
