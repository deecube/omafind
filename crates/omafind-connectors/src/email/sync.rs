//! Incremental IMAP folder synchronization and historical archive backfill.

use super::is_archive_folder;
use super::parse::{format_imap_since_date, parse_raw_email};
use super::transport::{connect_imap_session, ImapSession};
use futures::TryStreamExt;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::IndexDb;
use omafind_core::ipc::EmailSyncSummary;
use omafind_core::vault::EmailCredentials;
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Instant;

const INITIAL_UID_CAP: usize = 200;
const BACKFILL_UIDS_PER_PASS: usize = 400;
const FETCH_BATCH_SIZE: usize = 35;

fn build_archive_folder_candidates(
    configured: &[String],
    server_folders: &[String],
    sync_archived: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen_lower = HashSet::new();
    for f in configured {
        let trimmed = f.trim();
        if !trimmed.is_empty() && seen_lower.insert(trimmed.to_ascii_lowercase()) {
            out.push(trimmed.to_string());
        }
    }
    if sync_archived {
        for name in server_folders {
            let trimmed = name.trim();
            let lower = trimmed.to_ascii_lowercase();
            if is_archive_folder(trimmed) && seen_lower.insert(lower) {
                out.push(trimmed.to_string());
            }
        }
    }
    // Sync archive folders (e.g. `[Gmail]/All Mail`) BEFORE active folders (`INBOX`, `Sent`)
    // so active folder labels & `archived = false` always take precedence for shared Message-IDs.
    out.sort_by_key(|f| if is_archive_folder(f) { 0usize } else { 1usize });
    out
}

async fn fetch_uid_batch(
    session: &mut ImapSession,
    folder: &str,
    chunk: &[u32],
    cfg: &EmailConnectorConfig,
) -> Result<(Vec<omafind_core::db::MessageInput>, u32, u32), String> {
    let seq_set = chunk
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");

    // Always use BODY.PEEK[] so background indexing never alters unread flags.
    let fetches_stream = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        session.uid_fetch(&seq_set, "(UID BODY.PEEK[])"),
    )
    .await
    .map_err(|_| "IMAP UID FETCH timed out".to_string())?
    .map_err(|e| format!("IMAP UID FETCH failed: {e}"))?;
    let fetches: Vec<_> = tokio::time::timeout(
        std::time::Duration::from_secs(45),
        fetches_stream.try_collect(),
    )
    .await
    .map_err(|_| "IMAP fetch stream timed out".to_string())?
    .map_err(|e| format!("IMAP fetch stream failed: {e}"))?;

    let mut max_uid = 0u32;
    let mut min_uid = u32::MAX;
    let mut parsed_batch = Vec::with_capacity(fetches.len());
    for fetch in fetches {
        let uid = fetch.uid.unwrap_or(0);
        if let Some(raw) = fetch.body() {
            if uid > max_uid {
                max_uid = uid;
            }
            if uid > 0 && uid < min_uid {
                min_uid = uid;
            }
            if let Some(msg) = parse_raw_email(&cfg.account_name, folder, uid, raw, cfg) {
                parsed_batch.push(msg);
            }
        }
    }
    Ok((parsed_batch, min_uid, max_uid))
}

pub(crate) async fn sync_email_session(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
) -> Result<EmailSyncSummary, String> {
    let start = Instant::now();
    let server_folders: Vec<String> = match tokio::time::timeout(
        std::time::Duration::from_secs(20),
        session.list(None, Some("*")),
    )
    .await
    {
        Ok(Ok(stream)) => tokio::time::timeout(
            std::time::Duration::from_secs(20),
            stream.try_collect::<Vec<_>>(),
        )
        .await
        .ok()
        .and_then(Result::ok)
        .map(|v| v.into_iter().map(|f| f.name().to_string()).collect())
        .unwrap_or_default(),
        _ => Vec::new(),
    };
    let target_folders =
        build_archive_folder_candidates(&cfg.sync_folders, &server_folders, cfg.sync_archived);

    let mut folders_synced = 0usize;
    let mut total_upserted = 0usize;

    for folder in &target_folders {
        let Ok(Ok(mailbox)) =
            tokio::time::timeout(std::time::Duration::from_secs(20), session.select(folder)).await
        else {
            continue;
        };
        folders_synced += 1;
        if mailbox.exists == 0 {
            continue;
        }
        let uid_validity = mailbox.uid_validity.unwrap_or(1);
        let folder_key = format!("imap:{}:{folder}", cfg.account_name);
        let min_kv_key = format!("imap_min_uid:{}:{folder}:{uid_validity}", cfg.account_name);
        let backfill_done_key = format!(
            "imap_backfill_done:{}:{folder}:{uid_validity}:d{}",
            cfg.account_name, cfg.sync_days
        );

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
            Some((prev_val, last_uid)) if prev_val == uid_validity && last_uid > 0 => {
                tokio::time::timeout(
                    std::time::Duration::from_secs(25),
                    session.uid_search(format!("UID {}:*", last_uid.saturating_add(1))),
                )
                .await
                .map_err(|_| format!("IMAP incremental UID SEARCH timed out on {folder}"))?
                .map_err(|e| format!("IMAP incremental UID SEARCH failed on {folder}: {e}"))?
            }
            _ => tokio::time::timeout(
                std::time::Duration::from_secs(30),
                session.uid_search(&search_expr),
            )
            .await
            .map_err(|_| format!("IMAP {search_expr} search timed out on {folder}"))?
            .map_err(|e| format!("IMAP {search_expr} search failed on {folder}: {e}"))?,
        };

        let mut uids: Vec<u32> = uids_set.into_iter().collect();
        uids.sort_unstable();

        let mut lowest_fetched = existing_min_uid.unwrap_or(u32::MAX);
        let is_same_uid_validity = matches!(prev_cursor, Some((prev_val, _)) if prev_val == uid_validity);
        if let Some((prev_val, last_uid)) = prev_cursor {
            if prev_val == uid_validity {
                uids.retain(|&u| u > last_uid);
                if lowest_fetched == u32::MAX {
                    lowest_fetched = last_uid.saturating_add(1);
                }
            } else {
                lowest_fetched = u32::MAX;
                if uids.len() > INITIAL_UID_CAP {
                    uids = uids[uids.len() - INITIAL_UID_CAP..].to_vec();
                }
            }
        } else if uids.len() > INITIAL_UID_CAP {
            uids = uids[uids.len() - INITIAL_UID_CAP..].to_vec();
        }

        let mut max_uid_seen = prev_cursor
            .filter(|c| c.0 == uid_validity)
            .map(|c| c.1)
            .unwrap_or(0);

        for chunk in uids.chunks(FETCH_BATCH_SIZE) {
            let (batch, chunk_min, chunk_max) =
                fetch_uid_batch(session, folder, chunk, cfg).await?;
            if chunk_max > max_uid_seen {
                max_uid_seen = chunk_max;
            }
            if chunk_min < lowest_fetched {
                lowest_fetched = chunk_min;
            }
            let mut db_guard = db.lock().map_err(|e| e.to_string())?;
            total_upserted += db_guard.upsert_messages_batch(&batch)?;
            if max_uid_seen > 0 {
                db_guard.set_sync_state(&folder_key, uid_validity, max_uid_seen)?;
            }
            if lowest_fetched < u32::MAX {
                db_guard.set_kv(&min_kv_key, &lowest_fetched.to_string())?;
            }
        }

        // 2. Backfill older historical UIDs < lowest_fetched in bounded passes
        if !backfill_done && lowest_fetched > 1 && lowest_fetched < u32::MAX {
            let older_set = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                session.uid_search(&search_expr),
            )
            .await
            .map_err(|_| format!("IMAP backfill search timed out on {folder}"))?
            .map_err(|e| format!("IMAP backfill search failed on {folder}: {e}"))?;
            let mut older: Vec<u32> = older_set
                .into_iter()
                .filter(|&u| u > 0 && u < lowest_fetched)
                .collect();
            older.sort_unstable();
            if older.is_empty() {
                let db_guard = db.lock().map_err(|e| e.to_string())?;
                let _ = db_guard.set_kv(&backfill_done_key, "1");
            } else {
                let start_idx = older.len().saturating_sub(BACKFILL_UIDS_PER_PASS);
                let slice = &older[start_idx..];
                for chunk in slice.chunks(FETCH_BATCH_SIZE).rev() {
                    let (batch, chunk_min, _) =
                        fetch_uid_batch(session, folder, chunk, cfg).await?;
                    let mut db_guard = db.lock().map_err(|e| e.to_string())?;
                    total_upserted += db_guard.upsert_messages_batch(&batch)?;
                    if chunk_min < lowest_fetched {
                        lowest_fetched = chunk_min;
                        db_guard.set_kv(&min_kv_key, &lowest_fetched.to_string())?;
                    }
                }
                if start_idx == 0 {
                    let db_guard = db.lock().map_err(|e| e.to_string())?;
                    let _ = db_guard.set_kv(&backfill_done_key, "1");
                }
            }
        } else if !backfill_done
            && (lowest_fetched <= 1 || (!is_same_uid_validity && uids.len() < INITIAL_UID_CAP))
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
    let mut session = connect_imap_session(
        &cfg.imap_host,
        cfg.imap_port,
        cfg.imap_username(),
        &creds.imap_password,
    )
    .await?;
    let summary = sync_email_session(&mut session, cfg, db).await;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), session.logout()).await;
    summary
}
