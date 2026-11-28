use lettre::message::{header::ContentType, Attachment, Mailbox, MultiPart, SinglePart};
use lettre::transport::smtp::authentication::Credentials;
use lettre::{AsyncSmtpTransport, AsyncTransport, Message, Tokio1Executor};
use omafind_core::config::{EmailConnectorConfig, PolicyMatcher, SmtpSecurity};
use omafind_core::db::DraftRecord;
use omafind_core::ipc::validate_attachment_paths;
use omafind_core::vault::EmailCredentials;
use std::fs;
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

    // Re-validate attachment safety right before dispatch (defense in depth)
    let safe_attachments = validate_attachment_paths(policy, &draft.attachments, max_attachment_mb)?;

    let from_mbox: Mailbox = cfg
        .email_address
        .trim()
        .parse()
        .map_err(|e| format!("Invalid sender address '{}': {e}", cfg.email_address))?;

    let mut builder = Message::builder()
        .from(from_mbox)
        .subject(draft.subject.trim());

    for rcpt in &draft.to {
        let mbox: Mailbox = rcpt
            .trim()
            .parse()
            .map_err(|e| format!("Invalid recipient '{}': {e}", rcpt))?;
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
        let cleaned = reply_id.split(':').last().unwrap_or(reply_id).trim();
        if cleaned.starts_with('<') && cleaned.ends_with('>') {
            builder = builder.in_reply_to(cleaned.to_string());
        }
    }

    let message = if safe_attachments.is_empty() {
        builder
            .body(draft.body.clone())
            .map_err(|e| format!("Failed building MIME email: {e}"))?
    } else {
        let mut multi = MultiPart::mixed().singlepart(SinglePart::plain(draft.body.clone()));
        for path_str in &safe_attachments {
            let p = Path::new(path_str);
            let bytes = fs::read(p)
                .map_err(|e| format!("Failed reading attachment {}: {e}", p.display()))?;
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
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("<{}.omafind@localhost>", draft.draft_id));

    let smtp_user = if !cfg.smtp_username.trim().is_empty() {
        cfg.smtp_username.trim().to_string()
    } else if !cfg.email_address.trim().is_empty() {
        cfg.email_address.trim().to_string()
    } else {
        cfg.username.trim().to_string()
    };
    let smtp_creds = Credentials::new(smtp_user, creds.smtp_password.to_string());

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

    tokio::time::timeout(std::time::Duration::from_secs(20), transport.send(message))
        .await
        .map_err(|_| "Timed out dispatching email via SMTP".to_string())?
        .map_err(|e| format!("SMTP dispatch failed: {e}"))?;

    Ok(msg_id)
}

fn guess_content_type(path: &Path) -> ContentType {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("pdf") => ContentType::parse("application/pdf").unwrap(),
        Some("txt") | Some("md") | Some("log") => ContentType::TEXT_PLAIN,
        Some("csv") => ContentType::parse("text/csv").unwrap(),
        Some("json") => ContentType::parse("application/json").unwrap(),
        Some("png") => ContentType::parse("image/png").unwrap(),
        Some("jpg") | Some("jpeg") => ContentType::parse("image/jpeg").unwrap(),
        _ => ContentType::parse("application/octet-stream").unwrap(),
    }
}
