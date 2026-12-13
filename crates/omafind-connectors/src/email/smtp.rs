//! Outbound SMTP email dispatch with defense-in-depth attachment policy verification.

use lettre::message::{header::ContentType, Attachment, Mailbox, MultiPart, SinglePart};
use lettre::transport::smtp::authentication::Credentials;
use lettre::{AsyncSmtpTransport, AsyncTransport, Message, Tokio1Executor};
use omafind_core::config::{EmailConnectorConfig, SmtpSecurity};
use omafind_core::db::DraftRecord;
use omafind_core::policy::{validate_attachment_paths, PolicyMatcher};
use omafind_core::vault::EmailCredentials;
use std::path::Path;

pub async fn send_draft_via_smtp(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
    policy: &PolicyMatcher,
    max_attachment_mb: u64,
    draft: &DraftRecord,
) -> Result<String, String> {
    if !cfg.enabled {
        return Err("Email connector is disabled in config.toml".into());
    }
    if !cfg.allow_send {
        return Err("Email sending is disabled (connectors.email.allow_send = false)".into());
    }
    if cfg.smtp_host.trim().is_empty() || cfg.email_address.trim().is_empty() {
        return Err("SMTP host or sender email address is not configured".into());
    }
    if draft.to.is_empty() {
        return Err("Draft has no recipients".into());
    }

    // Re-validate attachment safety right before dispatch (defense in depth).
    let safe_attachments = validate_attachment_paths(policy, &draft.attachments, max_attachment_mb)?;

    let from_mbox: Mailbox = cfg
        .email_address
        .trim()
        .parse()
        .map_err(|e| format!("Invalid sender address '{}': {e}", cfg.email_address))?;

    let from_domain = from_mbox.email.domain().to_string();
    let clean_subject: String = draft
        .subject
        .replace(['\r', '\n', '\0'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let explicit_msg_id = format!(
        "<{}.{}@{}>",
        omafind_core::util::generate_random_hex(12),
        omafind_core::util::unix_secs(),
        from_domain
    );

    let mut builder = Message::builder()
        .message_id(Some(explicit_msg_id))
        .from(from_mbox)
        .subject(clean_subject);

    for rcpt in &draft.to {
        let trimmed = rcpt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mbox: Mailbox = trimmed
            .parse()
            .map_err(|e| format!("Invalid recipient '{trimmed}': {e}"))?;
        builder = builder.to(mbox);
    }
    for cc_rcpt in &draft.cc {
        let trimmed = cc_rcpt.trim();
        if !trimmed.is_empty() {
            let mbox: Mailbox = trimmed
                .parse()
                .map_err(|e| format!("Invalid CC recipient '{trimmed}': {e}"))?;
            builder = builder.cc(mbox);
        }
    }

    if let Some(reply_id) = draft.reply_to_message_id.as_deref() {
        if let Some(rfc_id) = extract_rfc5322_message_id(reply_id, &cfg.account_name) {
            builder = builder.in_reply_to(rfc_id.clone()).references(rfc_id);
        }
    }

    let message = if safe_attachments.is_empty() {
        builder
            .header(ContentType::TEXT_PLAIN)
            .body(draft.body.clone())
            .map_err(|e| format!("Failed building MIME email: {e}"))?
    } else {
        let max_total_bytes = max_attachment_mb.max(1).saturating_mul(1024 * 1024);
        let mut total_att_bytes = 0u64;
        let mut multi = MultiPart::mixed().singlepart(SinglePart::plain(draft.body.clone()));
        for path_str in &safe_attachments {
            let p = Path::new(path_str);
            let bytes = tokio::fs::read(p)
                .await
                .map_err(|e| format!("Failed reading attachment {}: {e}", p.display()))?;
            total_att_bytes = total_att_bytes.saturating_add(bytes.len() as u64);
            if total_att_bytes > max_total_bytes {
                return Err(format!(
                    "Total attachment size exceeds {} MB limit.",
                    max_attachment_mb.max(1)
                ));
            }
            let filename = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("attachment.bin")
                .to_string();
            let ctype = guess_content_type(p);
            multi = multi.singlepart(Attachment::new(filename).body(bytes, ctype));
        }
        builder
            .multipart(multi)
            .map_err(|e| format!("Failed building multipart MIME email: {e}"))?
    };

    let msg_id = message
        .headers()
        .get_raw("Message-ID")
        .map(str::to_string)
        .unwrap_or_else(|| format!("<{}.omafind@localhost>", draft.draft_id));

    let smtp_creds = Credentials::new(cfg.smtp_username().to_string(), creds.smtp_password.clone());

    let transport = match cfg.smtp_security {
        SmtpSecurity::Tls => AsyncSmtpTransport::<Tokio1Executor>::relay(cfg.smtp_host.trim())
            .map_err(|e| format!("Failed configuring SMTPS relay: {e}"))?
            .port(cfg.smtp_port)
            .credentials(smtp_creds)
            .build(),
        SmtpSecurity::Starttls => {
            AsyncSmtpTransport::<Tokio1Executor>::starttls_relay(cfg.smtp_host.trim())
                .map_err(|e| format!("Failed configuring STARTTLS relay: {e}"))?
                .port(cfg.smtp_port)
                .credentials(smtp_creds)
                .build()
        }
    };

    let send_timeout = if safe_attachments.is_empty() {
        std::time::Duration::from_secs(25)
    } else {
        std::time::Duration::from_secs(90)
    };
    tokio::time::timeout(send_timeout, transport.send(message))
        .await
        .map_err(|_| "Timed out dispatching email via SMTP".to_string())?
        .map_err(|e| format!("SMTP dispatch failed: {e}"))?;

    Ok(msg_id)
}

fn extract_rfc5322_message_id(raw: &str, account_name: &str) -> Option<String> {
    let trimmed = raw.trim();
    let acct_prefix = format!("email:{account_name}:");
    let stripped = if let Some(rest) = trimmed.strip_prefix(&acct_prefix) {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("email:") {
        // Strip `account:` if the remaining tail still contains `@` (true Message-ID vs `INBOX:42`).
        match rest.split_once(':') {
            Some((_, after_acct)) if after_acct.contains('@') => after_acct,
            _ => rest,
        }
    } else {
        trimmed
    };
    let bare = stripped
        .trim()
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim();
    let (local, domain) = bare.split_once('@')?;
    if local.is_empty()
        || domain.is_empty()
        || domain.contains('@')
        || !bare
            .bytes()
            .all(|b| (33..=126).contains(&b) && b != b'<' && b != b'>')
    {
        return None;
    }
    Some(format!("<{bare}>"))
}

fn guess_content_type(path: &Path) -> ContentType {
    let mime = match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("pdf") => "application/pdf",
        Some("txt" | "md" | "log") => return ContentType::TEXT_PLAIN,
        Some("csv") => "text/csv",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        _ => "application/octet-stream",
    };
    ContentType::parse(mime).unwrap_or(ContentType::TEXT_PLAIN)
}
