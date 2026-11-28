use crate::email::sanitize::{html_to_text, normalize_subject_for_thread, normalize_whitespace};
use async_imap::Session;
use futures::TryStreamExt;
use mail_parser::{Address, MessageParser, MimeHeaders};
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::{unix_secs, IndexDb, MessageInput};
use omafind_core::ipc::EmailSyncSummary;
use omafind_core::vault::EmailCredentials;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;

type ImapSession = Session<TlsStream<TcpStream>>;

const INITIAL_UID_CAP: usize = 200;
const FETCH_BATCH_SIZE: usize = 35;

fn build_tls_connector() -> TlsConnector {
    let mut root_store = RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let cfg = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    TlsConnector::from(Arc::new(cfg))
}

async fn connect_imap_session(
    host: &str,
    port: u16,
    username: &str,
    password: &str,
) -> Result<ImapSession, String> {
    if host.trim().is_empty() {
        return Err("IMAP host is not configured.".into());
    }
    let addr = format!("{}:{port}", host.trim());
    let tcp = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        TcpStream::connect(&addr),
    )
    .await
    .map_err(|_| format!("Timed out connecting to IMAP server {addr}"))?
    .map_err(|e| format!("Failed connecting to IMAP server {addr}: {e}"))?;

    let server_name = ServerName::try_from(host.trim().to_string())
        .map_err(|_| format!("Invalid IMAP hostname '{host}'"))?;
    let tls = build_tls_connector()
        .connect(server_name, tcp)
        .await
        .map_err(|e| format!("IMAP TLS handshake failed: {e}"))?;

    let mut client = async_imap::Client::new(tls);
    let _greeting = client
        .read_response()
        .await
        .transpose()
        .map_err(|e| format!("Failed reading IMAP greeting: {e}"))?
        .ok_or_else(|| "IMAP server closed connection before greeting".to_string())?;

    client
        .login(username.trim(), password)
        .await
        .map_err(|(e, _)| format!("IMAP login failed: {e}"))
}

pub async fn verify_imap_login(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
) -> Result<Vec<String>, String> {
    let username = if cfg.username.trim().is_empty() {
        cfg.email_address.trim()
    } else {
        cfg.username.trim()
    };
    let mut session =
        connect_imap_session(&cfg.imap_host, cfg.imap_port, username, &creds.imap_password).await?;

    let folders_stream = session
        .list(None, Some("*"))
        .await
        .map_err(|e| format!("IMAP LIST failed: {e}"))?;
    let folders: Vec<_> = folders_stream
        .try_collect()
        .await
        .map_err(|e| format!("IMAP LIST stream failed: {e}"))?;
    let names: Vec<String> = folders.into_iter().map(|f| f.name().to_string()).take(12).collect();
    let _ = session.logout().await;
    Ok(names)
}

/// Converts Unix timestamp into IMAP SEARCH date (`02-Nov-2026`) cleanly in pure Rust.
fn format_imap_since_date(days_back: u32) -> String {
    let target_secs = unix_secs().saturating_sub((days_back as i64) * 86_400).max(0);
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

fn extract_thread_id(msg: &mail_parser::Message<'_>, subject: &str, folder: &str, uid: u32) -> String {
    if let Some(first_ref) = msg.references().as_text_list().and_then(|l| l.first().cloned()) {
        if !first_ref.trim().is_empty() {
            return first_ref.trim().to_string();
        }
    }
    if let Some(in_reply) = msg.in_reply_to().as_text() {
        if !in_reply.trim().is_empty() {
            return in_reply.trim().to_string();
        }
    }
    if let Some(msg_id) = msg.message_id() {
        let norm = normalize_subject_for_thread(subject);
        if norm.is_empty() {
            return msg_id.trim().to_string();
        }
        return format!("subj:{norm}");
    }
    let norm = normalize_subject_for_thread(subject);
    if !norm.is_empty() {
        format!("subj:{norm}")
    } else {
        format!("imap:{folder}:{uid}")
    }
}

fn parse_raw_email(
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
    let sent_at = parsed
        .date()
        .map(|d| d.to_timestamp())
        .unwrap_or_else(unix_secs);
    let thread_id = extract_thread_id(&parsed, &subject, folder, uid);

    let body_text = if let Some(txt) = parsed.body_text(0) {
        normalize_whitespace(txt.as_ref())
    } else if let Some(html) = parsed.body_html(0) {
        html_to_text(html.as_ref())
    } else {
        String::new()
    };

    let attachments: Vec<String> = parsed
        .attachments()
        .filter_map(|att| att.attachment_name().map(|s| s.to_string()))
        .collect();

    let canonical_id = parsed
        .message_id()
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
    })
}

pub async fn sync_email_account(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
    db: &Mutex<IndexDb>,
) -> Result<EmailSyncSummary, String> {
    if !cfg.enabled {
        return Err("Email connector is disabled in config.toml".into());
    }
    let start = Instant::now();
    let username = if cfg.username.trim().is_empty() {
        cfg.email_address.trim()
    } else {
        cfg.username.trim()
    };
    let mut session =
        connect_imap_session(&cfg.imap_host, cfg.imap_port, username, &creds.imap_password).await?;

    let mut folders_synced = 0usize;
    let mut total_upserted = 0usize;

    for folder in &cfg.sync_folders {
        let Ok(mailbox) = session.select(folder).await else {
            continue;
        };
        folders_synced += 1;
        let uid_validity = mailbox.uid_validity.unwrap_or(1);
        let folder_key = format!("imap:{}:{folder}", cfg.account_name);

        let prev_cursor = db
            .lock()
            .map_err(|e| e.to_string())?
            .get_sync_state(&folder_key)?;

        let uids_set = match prev_cursor {
            Some((prev_val, last_uid)) if prev_val == uid_validity && last_uid > 0 => {
                session
                    .uid_search(format!("UID {}:*", last_uid.saturating_add(1)))
                    .await
                    .map_err(|e| format!("IMAP incremental UID SEARCH failed on {folder}: {e}"))?
            }
            _ => {
                let since = format_imap_since_date(cfg.sync_days.max(1));
                session
                    .uid_search(format!("SINCE {since}"))
                    .await
                    .map_err(|e| format!("IMAP SINCE search failed on {folder}: {e}"))?
            }
        };

        let mut uids: Vec<u32> = uids_set.into_iter().collect();
        uids.sort_unstable();

        // Filter out already-seen boundary UID returned by `UID n:*` edge cases
        if let Some((prev_val, last_uid)) = prev_cursor {
            if prev_val == uid_validity {
                uids.retain(|&u| u > last_uid);
            }
        } else if uids.len() > INITIAL_UID_CAP {
            uids = uids[uids.len() - INITIAL_UID_CAP..].to_vec();
        }

        if uids.is_empty() {
            continue;
        }

        let mut max_uid_seen = prev_cursor.map(|c| c.1).unwrap_or(0);
        for chunk in uids.chunks(FETCH_BATCH_SIZE) {
            let seq_set = chunk
                .iter()
                .map(|u| u.to_string())
                .collect::<Vec<_>>()
                .join(",");

            // Always use BODY.PEEK[] so background indexing never alters unread flags!
            let fetches_stream = session
                .uid_fetch(&seq_set, "(UID BODY.PEEK[])")
                .await
                .map_err(|e| format!("IMAP UID FETCH failed: {e}"))?;
            let fetches: Vec<_> = fetches_stream
                .try_collect()
                .await
                .map_err(|e| format!("IMAP fetch stream failed: {e}"))?;

            let mut parsed_batch = Vec::with_capacity(fetches.len());
            for fetch in fetches {
                let uid = fetch.uid.unwrap_or(0);
                if uid > max_uid_seen {
                    max_uid_seen = uid;
                }
                if let Some(raw) = fetch.body() {
                    if let Some(msg) =
                        parse_raw_email(&cfg.account_name, folder, uid, raw, cfg)
                    {
                        parsed_batch.push(msg);
                    }
                }
            }

            let mut db_guard = db.lock().map_err(|e| e.to_string())?;
            total_upserted += db_guard.upsert_messages_batch(&parsed_batch)?;
            if max_uid_seen > 0 {
                db_guard.set_sync_state(&folder_key, uid_validity, max_uid_seen)?;
            }
        }
    }

    let _ = session.logout().await;
    Ok(EmailSyncSummary {
        folders_synced,
        messages_upserted: total_upserted,
        duration_ms: start.elapsed().as_millis() as u64,
    })
}
