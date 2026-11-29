use crate::email::sanitize::{html_to_text, normalize_subject_for_thread, normalize_whitespace};
use async_imap::extensions::idle::IdleResponse;
use async_imap::Session;
use futures::TryStreamExt;
use mail_parser::{Address, MessageParser, MimeHeaders};
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::{unix_secs, IndexDb, MessageInput};
use omafind_core::ipc::EmailSyncSummary;
use omafind_core::vault::{EmailCredentials, SecretVault};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;

pub type EmailChangeCallback = Arc<dyn Fn(&str) + Send + Sync>;

type ImapSession = Session<TlsStream<TcpStream>>;

const INITIAL_UID_CAP: usize = 200;
const BACKFILL_UIDS_PER_PASS: usize = 400;
const FETCH_BATCH_SIZE: usize = 35;

fn build_archive_folder_candidates(
    configured: &[String],
    server_folders: &[String],
    sync_archived: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen_lower = std::collections::HashSet::new();
    for f in configured {
        let trimmed = f.trim();
        if !trimmed.is_empty() && seen_lower.insert(trimmed.to_ascii_lowercase()) {
            out.push(trimmed.to_string());
        }
    }
    if !sync_archived {
        return out;
    }
    // Prefer exact Archive / All Mail mailboxes exposed by IMAP LIST without duplicating Sent/Trash/Junk
    for name in server_folders {
        let lower = name.trim().to_ascii_lowercase();
        let is_archive = lower == "archive"
            || lower == "archives"
            || lower.ends_with("/archive")
            || lower == "[gmail]/all mail";
        if is_archive && seen_lower.insert(lower) {
            out.push(name.trim().to_string());
        }
    }
    out
}

async fn fetch_and_upsert_uid_batch(
    session: &mut ImapSession,
    folder: &str,
    chunk: &[u32],
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
) -> Result<(usize, u32, u32), String> {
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

    let mut max_uid = 0u32;
    let mut min_uid = u32::MAX;
    let mut parsed_batch = Vec::with_capacity(fetches.len());
    for fetch in fetches {
        let uid = fetch.uid.unwrap_or(0);
        if uid > max_uid {
            max_uid = uid;
        }
        if uid > 0 && uid < min_uid {
            min_uid = uid;
        }
        if let Some(raw) = fetch.body() {
            if let Some(msg) = parse_raw_email(&cfg.account_name, folder, uid, raw, cfg) {
                parsed_batch.push(msg);
            }
        }
    }
    let db_guard = db.lock().map_err(|e| e.to_string())?;
    let mut db_guard = db_guard;
    let upserted = db_guard.upsert_messages_batch(&parsed_batch)?;
    Ok((upserted, min_uid, max_uid))
}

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

    let lower_folder = folder.trim().to_ascii_lowercase();
    let is_archived = lower_folder == "archive"
        || lower_folder == "archives"
        || lower_folder.ends_with("/archive")
        || lower_folder == "[gmail]/all mail";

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
        archived: is_archived,
    })
}

async fn sync_email_session(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
) -> Result<EmailSyncSummary, String> {
    let start = Instant::now();
    let server_folders: Vec<String> = match session.list(None, Some("*")).await {
        Ok(stream) => stream
            .try_collect::<Vec<_>>()
            .await
            .map(|v| v.into_iter().map(|f| f.name().to_string()).collect())
            .unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let target_folders =
        build_archive_folder_candidates(&cfg.sync_folders, &server_folders, cfg.sync_archived);

    let mut folders_synced = 0usize;
    let mut total_upserted = 0usize;

    for folder in &target_folders {
        let Ok(mailbox) = session.select(folder).await else {
            continue;
        };
        folders_synced += 1;
        let uid_validity = mailbox.uid_validity.unwrap_or(1);
        let folder_key = format!("imap:{}:{folder}", cfg.account_name);
        let min_kv_key = format!("imap_min_uid:{}:{folder}:{uid_validity}", cfg.account_name);
        let backfill_done_key = format!("imap_backfill_done:{}:{folder}:{uid_validity}", cfg.account_name);

        let (prev_cursor, existing_min_uid, backfill_done) = {
            let db_guard = db.lock().map_err(|e| e.to_string())?;
            let cursor = db_guard.get_sync_state(&folder_key)?;
            let min_uid = db_guard
                .get_kv(&min_kv_key)?
                .and_then(|s| s.parse::<u32>().ok());
            let done = db_guard
                .get_kv(&backfill_done_key)?
                .is_some_and(|v| v == "1");
            (cursor, min_uid, done)
        };

        let search_expr = if cfg.sync_days == 0 {
            "ALL".to_string()
        } else {
            format!("SINCE {}", format_imap_since_date(cfg.sync_days))
        };

        // 1. Forward incremental UIDs (or newest slice on initial connect)
        let uids_set = match prev_cursor {
            Some((prev_val, last_uid)) if prev_val == uid_validity && last_uid > 0 => session
                .uid_search(format!("UID {}:*", last_uid.saturating_add(1)))
                .await
                .map_err(|e| format!("IMAP incremental UID SEARCH failed on {folder}: {e}"))?,
            _ => session
                .uid_search(&search_expr)
                .await
                .map_err(|e| format!("IMAP {search_expr} search failed on {folder}: {e}"))?,
        };

        let mut uids: Vec<u32> = uids_set.into_iter().collect();
        uids.sort_unstable();

        let mut lowest_fetched_in_folder = existing_min_uid.unwrap_or(u32::MAX);
        if let Some((prev_val, last_uid)) = prev_cursor {
            if prev_val == uid_validity {
                uids.retain(|&u| u > last_uid);
                if lowest_fetched_in_folder == u32::MAX {
                    // Legacy cursor existed before min_uid tracking; backfill from UID < last_uid
                    lowest_fetched_in_folder = last_uid.saturating_add(1);
                }
            } else {
                lowest_fetched_in_folder = u32::MAX;
            }
        } else if uids.len() > INITIAL_UID_CAP {
            // Index newest 200 right away so recent mail appears immediately, then backfill older below min_uid
            uids = uids[uids.len() - INITIAL_UID_CAP..].to_vec();
        }

        let mut max_uid_seen = prev_cursor
            .filter(|c| c.0 == uid_validity)
            .map(|c| c.1)
            .unwrap_or(0);
        for chunk in uids.chunks(FETCH_BATCH_SIZE) {
            let (upserted, chunk_min, chunk_max) =
                fetch_and_upsert_uid_batch(session, folder, chunk, cfg, db).await?;
            total_upserted += upserted;
            if chunk_max > max_uid_seen {
                max_uid_seen = chunk_max;
            }
            if chunk_min < lowest_fetched_in_folder {
                lowest_fetched_in_folder = chunk_min;
            }
            let db_guard = db.lock().map_err(|e| e.to_string())?;
            if max_uid_seen > 0 {
                db_guard.set_sync_state(&folder_key, uid_validity, max_uid_seen)?;
            }
            if lowest_fetched_in_folder < u32::MAX {
                db_guard.set_kv(&min_kv_key, &lowest_fetched_in_folder.to_string())?;
            }
        }

        // 2. Backfill older historical UIDs < lowest_fetched_in_folder cleanly in bounded passes
        if !backfill_done && lowest_fetched_in_folder > 1 && lowest_fetched_in_folder < u32::MAX {
            let older_set = session
                .uid_search(&search_expr)
                .await
                .map_err(|e| format!("IMAP backfill search failed on {folder}: {e}"))?;
            let mut older: Vec<u32> = older_set
                .into_iter()
                .filter(|&u| u > 0 && u < lowest_fetched_in_folder)
                .collect();
            older.sort_unstable();
            if older.is_empty() {
                let db_guard = db.lock().map_err(|e| e.to_string())?;
                let _ = db_guard.set_kv(&backfill_done_key, "1");
            } else {
                // Take newest remaining slice down toward UID 1
                let start_idx = older.len().saturating_sub(BACKFILL_UIDS_PER_PASS);
                let slice = &older[start_idx..];
                for chunk in slice.chunks(FETCH_BATCH_SIZE).rev() {
                    let (upserted, chunk_min, _) =
                        fetch_and_upsert_uid_batch(session, folder, chunk, cfg, db).await?;
                    total_upserted += upserted;
                    if chunk_min < lowest_fetched_in_folder {
                        lowest_fetched_in_folder = chunk_min;
                        let db_guard = db.lock().map_err(|e| e.to_string())?;
                        db_guard.set_kv(&min_kv_key, &lowest_fetched_in_folder.to_string())?;
                    }
                }
                if start_idx == 0 {
                    let db_guard = db.lock().map_err(|e| e.to_string())?;
                    let _ = db_guard.set_kv(&backfill_done_key, "1");
                }
            }
        } else if !backfill_done
            && (lowest_fetched_in_folder <= 1
                || (prev_cursor.is_none() && uids.len() < INITIAL_UID_CAP))
        {
            let db_guard = db.lock().map_err(|e| e.to_string())?;
            let _ = db_guard.set_kv(&backfill_done_key, "1");
        }
    }

    Ok(EmailSyncSummary {
        folders_synced,
        messages_upserted: total_upserted,
        duration_ms: start.elapsed().as_millis() as u64,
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
    let username = if cfg.username.trim().is_empty() {
        cfg.email_address.trim()
    } else {
        cfg.username.trim()
    };
    let mut session =
        connect_imap_session(&cfg.imap_host, cfg.imap_port, username, &creds.imap_password).await?;
    let summary = sync_email_session(&mut session, cfg, db).await;
    let _ = session.logout().await;
    summary
}

/// Runs a persistent RFC 2177 IMAP `IDLE` push listener on `INBOX` so new emails index immediately
/// without polling, falling back cleanly to bounded `sync_interval_secs` only if `IDLE` fails.
pub async fn run_email_idle_listener(
    cfg: EmailConnectorConfig,
    vault: SecretVault,
    db: Arc<Mutex<IndexDb>>,
    sync_lock: Arc<AsyncMutex<()>>,
    mut shutdown_rx: oneshot::Receiver<()>,
    on_change: Option<EmailChangeCallback>,
) {
    if !cfg.enabled {
        return;
    }

    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs(3)) => {}
        _ = &mut shutdown_rx => return,
    }

    let idle_keepalive = Duration::from_secs(15 * 60);
    let fallback_secs = cfg.sync_interval_secs.max(60);
    let mut backoff_secs = 5u64;
    let mut logged_idle_active = false;

    loop {
        let creds = match vault.load_email_credentials(&cfg.account_name).await {
            Ok(Some(c)) => c,
            Ok(None) => {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(60)) => continue,
                    _ = &mut shutdown_rx => return,
                }
            }
            Err(err) => {
                eprintln!("[omafind-d] email vault notice: {err}");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(30)) => continue,
                    _ = &mut shutdown_rx => return,
                }
            }
        };

        let username = if cfg.username.trim().is_empty() {
            cfg.email_address.trim()
        } else {
            cfg.username.trim()
        };

        let mut session = match connect_imap_session(
            &cfg.imap_host,
            cfg.imap_port,
            username,
            &creds.imap_password,
        )
        .await
        {
            Ok(s) => {
                backoff_secs = 5;
                s
            }
            Err(err) => {
                eprintln!("[omafind-d] email connect notice: {err}");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(120);
                continue;
            }
        };

        // Initial catchup / archive backfill upon connect
        {
            let _guard = sync_lock.lock().await;
            match sync_email_session(&mut session, &cfg, &db).await {
                Ok(summary) if summary.messages_upserted > 0 => {
                    eprintln!(
                        "[omafind-d] Email synced {} message(s) across {} folder(s) ({}ms).",
                        summary.messages_upserted, summary.folders_synced, summary.duration_ms
                    );
                    if let Some(cb) = &on_change {
                        cb("email");
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    eprintln!("[omafind-d] email sync notice: {err}");
                    let _ = session.logout().await;
                    continue;
                }
            }
        }

        // Enter RFC 2177 IMAP IDLE push loop on INBOX
        loop {
            if session.select("INBOX").await.is_err() {
                let _ = session.logout().await;
                break;
            }
            let mut idle = session.idle();
            if idle.init().await.is_err() {
                // Server rejected IDLE: fall back gracefully to periodic sync interval
                eprintln!(
                    "[omafind-d] IMAP IDLE unavailable; falling back to {}s sync interval.",
                    fallback_secs
                );
                if let Ok(mut s) = idle.done().await {
                    let _ = s.logout().await;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(fallback_secs)) => break,
                    _ = &mut shutdown_rx => return,
                }
            }
            if !logged_idle_active {
                eprintln!("[omafind-d] Email IMAP IDLE push active on INBOX (RFC 2177 pub/sub).");
                logged_idle_active = true;
            }

            let (wait_fut, stop_src) = idle.wait_with_timeout(idle_keepalive);
            let idle_outcome = tokio::select! {
                res = wait_fut => {
                    drop(stop_src);
                    res
                }
                _ = &mut shutdown_rx => {
                    drop(stop_src);
                    return;
                }
            };

            session = match idle.done().await {
                Ok(s) => s,
                Err(_) => break,
            };

            match idle_outcome {
                Ok(IdleResponse::NewData(_)) | Ok(IdleResponse::Timeout) => {
                    let _guard = sync_lock.lock().await;
                    match sync_email_session(&mut session, &cfg, &db).await {
                        Ok(summary) if summary.messages_upserted > 0 => {
                            eprintln!(
                                "[omafind-d] Email IDLE push indexed {} message(s) ({}ms).",
                                summary.messages_upserted, summary.duration_ms
                            );
                            if let Some(cb) = &on_change {
                                cb("email");
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            eprintln!("[omafind-d] email IDLE sync notice: {err}");
                            let _ = session.logout().await;
                            break;
                        }
                    }
                }
                Ok(IdleResponse::ManualInterrupt) => {}
                Err(err) => {
                    eprintln!("[omafind-d] email IDLE connection notice: {err}");
                    let _ = session.logout().await;
                    break;
                }
            }
        }
    }
}
