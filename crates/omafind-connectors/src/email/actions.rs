//! Real IMAP write-back (`\Seen` mark-read/unread, RFC 6851 `MOVE` archive across Gmail & iCloud)
//! and SSRF-hardened RFC 8058 one-click `List-Unsubscribe` HTTP POST executor.

use super::is_archive_folder;
use super::transport::{connect_imap_session, ImapSession};
use futures::TryStreamExt;
use omafind_core::config::EmailConnectorConfig;
pub use omafind_core::quick_extract::{
    execute_one_click_unsubscribe, validate_unsubscribe_https_url,
};
use omafind_core::vault::EmailCredentials;
use std::time::Duration;

/// Extracts the RFC 5322 `Message-ID` from a canonical omafind email ID (`email:<acct>:<msg_id>`).
/// Returns `None` for UID-fallback IDs (`email:<acct>:<folder>:<uid>`).
pub fn extract_rfc_message_id_from_omafind_id(omafind_id: &str) -> Option<String> {
    let rest = omafind_id.strip_prefix("email:")?;
    let after_acct = rest.split_once(':')?.1.trim();
    if after_acct.is_empty() || !after_acct.contains('@') {
        return None;
    }
    let clean = after_acct.trim_matches(|c| c == '<' || c == '>').trim();
    if clean.is_empty() || clean.contains('"') || clean.contains('\r') || clean.contains('\n') {
        return None;
    }
    Some(clean.to_string())
}

/// Quotes an IMAP mailbox name safely for `uid_copy` (which interpolates unquoted in `async-imap 0.10.4`).
pub fn quote_imap_mailbox(name: &str) -> String {
    let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

async fn resolve_target_uid(
    session: &mut ImapSession,
    stored_uid: u32,
    stored_uid_validity: u32,
    live_uid_validity: u32,
    omafind_id: &str,
) -> Result<u32, String> {
    if stored_uid > 0 && (stored_uid_validity == 0 || stored_uid_validity == live_uid_validity) {
        return Ok(stored_uid);
    }
    let Some(rfc_id) = extract_rfc_message_id_from_omafind_id(omafind_id) else {
        if stored_uid > 0 {
            return Ok(stored_uid);
        }
        return Err("Cannot resolve remote IMAP UID (no stored UID or RFC Message-ID).".into());
    };
    let search_q = format!("HEADER Message-ID \"<{rfc_id}>\"");
    let uids = tokio::time::timeout(Duration::from_secs(15), session.uid_search(&search_q))
        .await
        .map_err(|_| "IMAP UID SEARCH timed out".to_string())?
        .map_err(|e| format!("IMAP UID SEARCH failed: {e}"))?;
    if let Some(&uid) = uids.iter().max() {
        return Ok(uid);
    }
    // Fallback without angle brackets (some legacy servers index raw value).
    let search_q2 = format!("HEADER Message-ID \"{rfc_id}\"");
    let uids2 = tokio::time::timeout(Duration::from_secs(15), session.uid_search(&search_q2))
        .await
        .map_err(|_| "IMAP UID SEARCH fallback timed out".to_string())?
        .map_err(|e| format!("IMAP UID SEARCH fallback failed: {e}"))?;
    uids2
        .into_iter()
        .max()
        .ok_or_else(|| "Message not found in remote IMAP folder (already moved or deleted).".into())
}

async fn resolve_archive_folder(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
) -> Result<String, String> {
    if let Some(f) = cfg.sync_folders.iter().find(|f| is_archive_folder(f)) {
        return Ok(f.clone());
    }
    if let Ok(Ok(stream)) = tokio::time::timeout(
        Duration::from_secs(15),
        session.list(None, Some("*")),
    )
    .await
    {
        if let Ok(Ok(boxes)) =
            tokio::time::timeout(Duration::from_secs(15), stream.try_collect::<Vec<_>>()).await
        {
            if let Some(mb) = boxes.iter().find(|b| is_archive_folder(b.name())) {
                return Ok(mb.name().to_string());
            }
        }
    }
    if cfg.imap_host.to_ascii_lowercase().contains("gmail") {
        Ok("[Gmail]/All Mail".to_string())
    } else {
        Ok("Archive".to_string())
    }
}

/// Archives a message on the remote IMAP server (Gmail `[Gmail]/All Mail` or iCloud `Archive`),
/// using RFC 6851 `UID MOVE` when advertised and quoted `UID COPY` + `\Deleted` + `EXPUNGE` fallback.
/// Returns the resolved destination archive folder name.
pub async fn archive_email_imap(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
    source_folder: &str,
    stored_uid: u32,
    stored_uid_validity: u32,
    omafind_id: &str,
) -> Result<String, String> {
    let mut session = connect_imap_session(
        &cfg.imap_host,
        cfg.imap_port,
        cfg.imap_username(),
        &creds.imap_password,
    )
    .await?;

    let archive_folder = resolve_archive_folder(&mut session, cfg).await?;
    let src = if source_folder.trim().is_empty() {
        "INBOX"
    } else {
        source_folder.trim()
    };
    if is_archive_folder(src) {
        let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
        return Ok(archive_folder);
    }

    let mailbox = tokio::time::timeout(Duration::from_secs(15), session.select(src))
        .await
        .map_err(|_| format!("IMAP SELECT {src} timed out"))?
        .map_err(|e| format!("IMAP SELECT {src} failed: {e}"))?;
    let live_uid_validity = mailbox.uid_validity.unwrap_or(0);
    let uid = resolve_target_uid(
        &mut session,
        stored_uid,
        stored_uid_validity,
        live_uid_validity,
        omafind_id,
    )
    .await?;
    let uid_set = uid.to_string();

    let caps = tokio::time::timeout(Duration::from_secs(10), session.capabilities())
        .await
        .ok()
        .and_then(Result::ok);
    let has_move = caps.as_ref().is_some_and(|c| c.has_str("MOVE"));
    let has_uidplus = caps.as_ref().is_some_and(|c| c.has_str("UIDPLUS"));

    if has_move {
        tokio::time::timeout(
            Duration::from_secs(20),
            session.uid_mv(&uid_set, &archive_folder),
        )
        .await
        .map_err(|_| "IMAP UID MOVE timed out".to_string())?
        .map_err(|e| format!("IMAP UID MOVE to {archive_folder} failed: {e}"))?;
    } else {
        let quoted_dest = quote_imap_mailbox(&archive_folder);
        tokio::time::timeout(
            Duration::from_secs(20),
            session.uid_copy(&uid_set, &quoted_dest),
        )
        .await
        .map_err(|_| "IMAP UID COPY timed out".to_string())?
        .map_err(|e| format!("IMAP UID COPY to {archive_folder} failed: {e}"))?;

        let store_stream = tokio::time::timeout(
            Duration::from_secs(15),
            session.uid_store(&uid_set, "+FLAGS.SILENT (\\Deleted)"),
        )
        .await
        .map_err(|_| "IMAP UID STORE \\Deleted timed out".to_string())?
        .map_err(|e| format!("IMAP UID STORE \\Deleted failed: {e}"))?;
        let _ = tokio::time::timeout(Duration::from_secs(15), store_stream.try_collect::<Vec<_>>()).await;

        if has_uidplus {
            if let Ok(Ok(exp)) =
                tokio::time::timeout(Duration::from_secs(15), session.uid_expunge(&uid_set)).await
            {
                let _ = tokio::time::timeout(Duration::from_secs(15), exp.try_collect::<Vec<_>>()).await;
            }
        } else if let Ok(Ok(exp)) =
            tokio::time::timeout(Duration::from_secs(15), session.expunge()).await
        {
            let _ = tokio::time::timeout(Duration::from_secs(15), exp.try_collect::<Vec<_>>()).await;
        }
    }

    let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
    Ok(archive_folder)
}

/// Sets or clears the IMAP `\Seen` flag on a remote message (Gmail & iCloud).
pub async fn set_email_seen_imap(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
    source_folder: &str,
    stored_uid: u32,
    stored_uid_validity: u32,
    omafind_id: &str,
    seen: bool,
) -> Result<(), String> {
    let mut session = connect_imap_session(
        &cfg.imap_host,
        cfg.imap_port,
        cfg.imap_username(),
        &creds.imap_password,
    )
    .await?;

    let src = if source_folder.trim().is_empty() {
        "INBOX"
    } else {
        source_folder.trim()
    };
    let mailbox = tokio::time::timeout(Duration::from_secs(15), session.select(src))
        .await
        .map_err(|_| format!("IMAP SELECT {src} timed out"))?
        .map_err(|e| format!("IMAP SELECT {src} failed: {e}"))?;
    let live_uid_validity = mailbox.uid_validity.unwrap_or(0);
    let uid = resolve_target_uid(
        &mut session,
        stored_uid,
        stored_uid_validity,
        live_uid_validity,
        omafind_id,
    )
    .await?;
    let uid_set = uid.to_string();
    let flag_op = if seen {
        "+FLAGS.SILENT (\\Seen)"
    } else {
        "-FLAGS.SILENT (\\Seen)"
    };
    let stream = tokio::time::timeout(
        Duration::from_secs(15),
        session.uid_store(&uid_set, flag_op),
    )
    .await
    .map_err(|_| "IMAP UID STORE \\Seen timed out".to_string())?
    .map_err(|e| format!("IMAP UID STORE \\Seen failed: {e}"))?;
    let _ = tokio::time::timeout(Duration::from_secs(15), stream.try_collect::<Vec<_>>()).await;
    let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rfc_message_id_and_quotes_mailboxes() {
        assert_eq!(
            extract_rfc_message_id_from_omafind_id("email:gmail:<abc.123@mail.gmail.com>"),
            Some("abc.123@mail.gmail.com".into())
        );
        assert_eq!(
            extract_rfc_message_id_from_omafind_id("email:primary:INBOX:4812"),
            None
        );
        assert_eq!(quote_imap_mailbox("[Gmail]/All Mail"), "\"[Gmail]/All Mail\"");
    }

    #[test]
    fn unsubscribe_url_validator_blocks_ssrf_and_non_https() {
        assert!(validate_unsubscribe_https_url("https://mail.example.org/unsub?id=1").is_ok());
        assert!(validate_unsubscribe_https_url("http://mail.example.org/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://127.0.0.1/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://100.64.0.1/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://user@mail.example.org/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://localhost/unsub").is_err());
    }
}
