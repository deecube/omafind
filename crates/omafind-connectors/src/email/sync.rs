//! Incremental IMAP folder synchronization, RFC 3501 `BODYSTRUCTURE` size-aware selective
//! fetching (immune to 25 MB attachment timeouts), historical backfill, and fast header enrichment.

use super::is_archive_folder;
use super::parse::{
    format_imap_since_date, parse_headers_only_envelope, parse_raw_email_with_flags,
    synthesize_partial_mime_email, ImapFlags, ParsedEmail,
};
use super::transport::{connect_imap_session, ImapSession};
use async_imap::imap_proto::types::{BodyParams, BodyStructure, ContentEncoding, SectionPath};
use async_imap::types::Flag;
use futures::TryStreamExt;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::{EmailEnvelopeMeta, IndexDb, MessageInput};
use omafind_core::ipc::EmailSyncSummary;
use omafind_core::vault::EmailCredentials;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

const INITIAL_UID_CAP: usize = 200;
const BACKFILL_UIDS_PER_PASS: usize = 400;
const META_BATCH_SIZE: usize = 80;
const MAX_NORMAL_BATCH_UIDS: usize = 30;
const OVERSIZED_MSG_BYTES: u32 = 256 * 1024;
const MAX_WIRE_BATCH_BYTES: u64 = 2 * 1024 * 1024;
const MAX_PLAIN_PART_BYTES: usize = 131_072;
const MAX_HTML_PART_BYTES: usize = 262_144;
const HEADER_ENRICH_BATCH: usize = 150;

#[derive(Debug, Clone)]
pub(crate) struct TextPartSpec {
    pub section: Vec<u32>,
    pub encoding: String,
    pub charset: String,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct BodyStructurePlan {
    pub plain: Option<TextPartSpec>,
    pub html: Option<TextPartSpec>,
    pub attachments: Vec<String>,
}

fn find_param_ci(params: &BodyParams<'_>, key: &str) -> Option<String> {
    let list = params.as_ref()?;
    for (k, v) in list {
        if k.eq_ignore_ascii_case(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn encoding_name(enc: &ContentEncoding<'_>) -> String {
    match enc {
        ContentEncoding::SevenBit => "7bit".into(),
        ContentEncoding::EightBit => "8bit".into(),
        ContentEncoding::Binary => "binary".into(),
        ContentEncoding::Base64 => "base64".into(),
        ContentEncoding::QuotedPrintable => "quoted-printable".into(),
        ContentEncoding::Other(s) => s.trim().to_ascii_lowercase(),
    }
}

pub(crate) fn plan_bodystructure(bs: &BodyStructure<'_>) -> BodyStructurePlan {
    let mut plan = BodyStructurePlan::default();
    let mut path = Vec::new();
    walk_bodystructure(bs, &mut path, true, &mut plan);
    plan
}

fn walk_bodystructure(
    bs: &BodyStructure<'_>,
    path: &mut Vec<u32>,
    is_root: bool,
    out: &mut BodyStructurePlan,
) {
    match bs {
        BodyStructure::Multipart { bodies, .. } => {
            for (idx, child) in bodies.iter().enumerate() {
                path.push((idx + 1) as u32);
                walk_bodystructure(child, path, false, out);
                path.pop();
            }
        }
        BodyStructure::Text { common, other, .. } => {
            let disp_filename = common
                .disposition
                .as_ref()
                .and_then(|d| find_param_ci(&d.params, "filename"));
            let type_name = find_param_ci(&common.ty.params, "name");
            let is_attachment = common
                .disposition
                .as_ref()
                .is_some_and(|d| d.ty.eq_ignore_ascii_case("attachment"))
                || disp_filename.is_some();
            if is_attachment {
                if let Some(fname) = disp_filename.or(type_name) {
                    if !out.attachments.iter().any(|a| a.eq_ignore_ascii_case(&fname)) {
                        out.attachments.push(fname);
                    }
                }
                return;
            }
            let section = if is_root && path.is_empty() {
                vec![1]
            } else {
                path.clone()
            };
            let charset =
                find_param_ci(&common.ty.params, "charset").unwrap_or_else(|| "utf-8".into());
            let spec = TextPartSpec {
                section,
                encoding: encoding_name(&other.transfer_encoding),
                charset,
            };
            let sub = common.ty.subtype.to_ascii_lowercase();
            if sub == "plain" && out.plain.is_none() {
                out.plain = Some(spec);
            } else if sub == "html" && out.html.is_none() {
                out.html = Some(spec);
            }
        }
        BodyStructure::Basic { common, .. } => {
            let disp_filename = common
                .disposition
                .as_ref()
                .and_then(|d| find_param_ci(&d.params, "filename"));
            let type_name = find_param_ci(&common.ty.params, "name");
            if let Some(fname) = disp_filename.or(type_name) {
                let clean = std::path::Path::new(&fname)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&fname)
                    .trim()
                    .to_string();
                if !clean.is_empty()
                    && !out.attachments.iter().any(|a| a.eq_ignore_ascii_case(&clean))
                {
                    out.attachments.push(clean);
                }
            }
        }
        BodyStructure::Message { common, body, .. } => {
            let disp_filename = common
                .disposition
                .as_ref()
                .and_then(|d| find_param_ci(&d.params, "filename"));
            if let Some(fname) = disp_filename {
                if !out.attachments.iter().any(|a| a.eq_ignore_ascii_case(&fname)) {
                    out.attachments.push(fname);
                }
            } else {
                walk_bodystructure(body, path, false, out);
            }
        }
    }
}

fn section_to_imap_str(section: &[u32]) -> String {
    section
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(".")
}

fn flags_from_iter<'a>(flags: impl Iterator<Item = Flag<'a>>) -> ImapFlags {
    let mut out = ImapFlags::default();
    for f in flags {
        match f {
            Flag::Answered => out.answered = true,
            Flag::Flagged => out.flagged = true,
            Flag::Seen => out.seen = true,
            _ => {}
        }
    }
    out
}

#[derive(Debug, Clone)]
struct PreflightMeta {
    uid: u32,
    size: u32,
    flags: ImapFlags,
    plan: BodyStructurePlan,
}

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

async fn fetch_preflight_metadata(
    session: &mut ImapSession,
    uids: &[u32],
) -> Result<Vec<PreflightMeta>, String> {
    let seq_set = uids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let stream = tokio::time::timeout(
        std::time::Duration::from_secs(25),
        session.uid_fetch(&seq_set, "(UID FLAGS RFC822.SIZE BODYSTRUCTURE)"),
    )
    .await
    .map_err(|_| "IMAP metadata preflight timed out".to_string())?
    .map_err(|e| format!("IMAP metadata preflight failed: {e}"))?;
    let fetches: Vec<_> = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        stream.try_collect(),
    )
    .await
    .map_err(|_| "IMAP metadata stream timed out".to_string())?
    .map_err(|e| format!("IMAP metadata stream failed: {e}"))?;

    let mut out = Vec::with_capacity(fetches.len());
    for f in fetches {
        let Some(uid) = f.uid else { continue };
        let size = f.size.unwrap_or(0);
        let flags = flags_from_iter(f.flags());
        let plan = f
            .bodystructure()
            .map(plan_bodystructure)
            .unwrap_or_default();
        out.push(PreflightMeta {
            uid,
            size,
            flags,
            plan,
        });
    }
    Ok(out)
}

async fn fetch_normal_subbatch(
    session: &mut ImapSession,
    folder: &str,
    metas: &[PreflightMeta],
    cfg: &EmailConnectorConfig,
) -> Result<Vec<ParsedEmail>, String> {
    if metas.is_empty() {
        return Ok(Vec::new());
    }
    let flags_by_uid: HashMap<u32, ImapFlags> = metas.iter().map(|m| (m.uid, m.flags)).collect();
    let seq_set = metas
        .iter()
        .map(|m| m.uid.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let stream = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        session.uid_fetch(&seq_set, "(UID BODY.PEEK[])"),
    )
    .await
    .map_err(|_| "IMAP UID FETCH timed out".to_string())?
    .map_err(|e| format!("IMAP UID FETCH failed: {e}"))?;
    let fetches: Vec<_> = tokio::time::timeout(
        std::time::Duration::from_secs(45),
        stream.try_collect(),
    )
    .await
    .map_err(|_| "IMAP fetch stream timed out".to_string())?
    .map_err(|e| format!("IMAP fetch stream failed: {e}"))?;

    let mut out = Vec::with_capacity(fetches.len());
    for fetch in fetches {
        let uid = fetch.uid.unwrap_or(0);
        if let Some(raw) = fetch.body() {
            let flags = flags_by_uid.get(&uid).copied().unwrap_or_default();
            if let Some(parsed) =
                parse_raw_email_with_flags(&cfg.account_name, folder, uid, raw, flags, &[], cfg)
            {
                out.push(parsed);
            }
        }
    }
    Ok(out)
}

/// Selective RFC 3501 text-only fetch for oversized emails (`> 256 KiB`), skipping multi-megabyte
/// binary attachments completely while preserving attachment names from `BODYSTRUCTURE`.
async fn fetch_oversized_selective(
    session: &mut ImapSession,
    folder: &str,
    meta: &PreflightMeta,
    cfg: &EmailConnectorConfig,
) -> Result<Option<ParsedEmail>, String> {
    let mut query_parts = vec!["UID".to_string(), "BODY.PEEK[HEADER]".to_string()];
    if let Some(ref p) = meta.plan.plain {
        query_parts.push(format!(
            "BODY.PEEK[{}]<0.{}>",
            section_to_imap_str(&p.section),
            MAX_PLAIN_PART_BYTES
        ));
    }
    if let Some(ref h) = meta.plan.html {
        query_parts.push(format!(
            "BODY.PEEK[{}]<0.{}>",
            section_to_imap_str(&h.section),
            MAX_HTML_PART_BYTES
        ));
    }
    let query = format!("({})", query_parts.join(" "));
    let uid_str = meta.uid.to_string();

    let stream = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        session.uid_fetch(&uid_str, &query),
    )
    .await
    .map_err(|_| format!("IMAP selective fetch timed out on UID {}", meta.uid))?
    .map_err(|e| format!("IMAP selective fetch failed on UID {}: {e}", meta.uid))?;
    let fetches: Vec<_> = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        stream.try_collect(),
    )
    .await
    .map_err(|_| format!("IMAP selective stream timed out on UID {}", meta.uid))?
    .map_err(|e| format!("IMAP selective stream failed on UID {}: {e}", meta.uid))?;

    let Some(fetch) = fetches.into_iter().next() else {
        return Ok(None);
    };
    let Some(raw_headers) = fetch.header() else {
        return Ok(None);
    };
    let plain_bytes = meta.plan.plain.as_ref().and_then(|p| {
        fetch
            .section(&SectionPath::Part(p.section.clone(), None))
            .map(|b| (b, p.encoding.as_str(), p.charset.as_str()))
    });
    let html_bytes = meta.plan.html.as_ref().and_then(|h| {
        fetch
            .section(&SectionPath::Part(h.section.clone(), None))
            .map(|b| (b, h.encoding.as_str(), h.charset.as_str()))
    });
    let synthetic = synthesize_partial_mime_email(raw_headers, plain_bytes, html_bytes);
    Ok(parse_raw_email_with_flags(
        &cfg.account_name,
        folder,
        meta.uid,
        &synthetic,
        meta.flags,
        &meta.plan.attachments,
        cfg,
    ))
}

async fn fetch_uid_batch_size_aware(
    session: &mut ImapSession,
    folder: &str,
    chunk: &[u32],
    cfg: &EmailConnectorConfig,
) -> Result<(Vec<ParsedEmail>, u32, u32), String> {
    let metas = fetch_preflight_metadata(session, chunk).await?;
    let mut min_uid = u32::MAX;
    let mut max_uid = 0u32;
    let mut normal: Vec<PreflightMeta> = Vec::new();
    let mut oversized: Vec<PreflightMeta> = Vec::new();
    for m in metas {
        if m.uid > max_uid {
            max_uid = m.uid;
        }
        if m.uid > 0 && m.uid < min_uid {
            min_uid = m.uid;
        }
        if m.size > OVERSIZED_MSG_BYTES {
            oversized.push(m);
        } else {
            normal.push(m);
        }
    }

    let mut parsed_all: Vec<ParsedEmail> = Vec::with_capacity(normal.len() + oversized.len());

    // Pack normal messages into byte-budgeted sub-batches (`<= 2 MiB`, `<= 30 UIDs`).
    let mut cur_batch: Vec<PreflightMeta> = Vec::new();
    let mut cur_bytes: u64 = 0;
    for m in normal {
        let est = (m.size as u64).max(2048);
        if !cur_batch.is_empty()
            && (cur_bytes + est > MAX_WIRE_BATCH_BYTES || cur_batch.len() >= MAX_NORMAL_BATCH_UIDS)
        {
            parsed_all.extend(fetch_normal_subbatch(session, folder, &cur_batch, cfg).await?);
            cur_batch.clear();
            cur_bytes = 0;
        }
        cur_bytes += est;
        cur_batch.push(m);
    }
    if !cur_batch.is_empty() {
        parsed_all.extend(fetch_normal_subbatch(session, folder, &cur_batch, cfg).await?);
    }

    // Fetch oversized attachment-heavy emails selectively without downloading binary attachments.
    for m in &oversized {
        match fetch_oversized_selective(session, folder, m, cfg).await {
            Ok(Some(p)) => parsed_all.push(p),
            Ok(None) => {}
            Err(err) => {
                // Poison-UID isolation: log and skip single unreadable oversized message so it
                // can never stall historical backfill for the remaining mailbox.
                eprintln!(
                    "[omafind-d] skipping oversized UID {} in {folder} ({}): {err}",
                    m.uid, cfg.account_name
                );
            }
        }
    }

    Ok((parsed_all, min_uid, max_uid))
}

fn persist_parsed_batch(db: &Mutex<IndexDb>, batch: &[ParsedEmail]) -> Result<usize, String> {
    if batch.is_empty() {
        return Ok(0);
    }
    let inputs: Vec<MessageInput> = batch.iter().map(|p| p.input.clone()).collect();
    let envelopes: HashMap<String, EmailEnvelopeMeta> = batch
        .iter()
        .map(|p| (p.input.id.clone(), p.envelope.clone()))
        .collect();
    let mut db_guard = db.lock().map_err(|e| e.to_string())?;
    db_guard.upsert_messages_with_envelopes(&inputs, &envelopes)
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
        let is_same_uid_validity =
            matches!(prev_cursor, Some((prev_val, _)) if prev_val == uid_validity);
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

        for chunk in uids.chunks(META_BATCH_SIZE) {
            let (batch, chunk_min, chunk_max) =
                fetch_uid_batch_size_aware(session, folder, chunk, cfg).await?;
            if chunk_max > max_uid_seen {
                max_uid_seen = chunk_max;
            }
            if chunk_min < lowest_fetched {
                lowest_fetched = chunk_min;
            }
            total_upserted += persist_parsed_batch(db, &batch)?;
            let db_guard = db.lock().map_err(|e| e.to_string())?;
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
                for chunk in slice.chunks(META_BATCH_SIZE).rev() {
                    let (batch, chunk_min, _) =
                        fetch_uid_batch_size_aware(session, folder, chunk, cfg).await?;
                    total_upserted += persist_parsed_batch(db, &batch)?;
                    if chunk_min < lowest_fetched {
                        lowest_fetched = chunk_min;
                        let db_guard = db.lock().map_err(|e| e.to_string())?;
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

/// Fast zero-body RFC header + IMAP flag enrichment pass (`UID FLAGS BODY.PEEK[HEADER]`) that
/// upgrades existing indexed rows (`envelope_json = '{}'`) with `List-Id`, `List-Unsubscribe`,
/// `Auto-Submitted`, `Precedence`, `Return-Path`, `RecipientRole`, and `\Answered`/`\Flagged`
/// flags without re-downloading message bodies or attachments.
pub async fn enrich_email_headers_account(
    cfg: &EmailConnectorConfig,
    creds: &EmailCredentials,
    db: &Mutex<IndexDb>,
) -> Result<usize, String> {
    if !cfg.enabled {
        return Ok(0);
    }
    let mut session = connect_imap_session(
        &cfg.imap_host,
        cfg.imap_port,
        cfg.imap_username(),
        &creds.imap_password,
    )
    .await?;
    let res = enrich_email_headers_session(&mut session, cfg, db).await;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), session.logout()).await;
    res
}

pub(crate) async fn enrich_email_headers_session(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
) -> Result<usize, String> {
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

    let mut total_enriched = 0usize;
    for folder in &target_folders {
        let Ok(Ok(mailbox)) =
            tokio::time::timeout(std::time::Duration::from_secs(20), session.select(folder)).await
        else {
            continue;
        };
        if mailbox.exists == 0 {
            continue;
        }
        let Ok(Ok(uid_set)) =
            tokio::time::timeout(std::time::Duration::from_secs(30), session.uid_search("ALL"))
                .await
        else {
            continue;
        };
        let mut uids: Vec<u32> = uid_set.into_iter().collect();
        uids.sort_unstable();

        for chunk in uids.chunks(HEADER_ENRICH_BATCH).rev() {
            let seq_set = chunk.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
            let Ok(Ok(stream)) = tokio::time::timeout(
                std::time::Duration::from_secs(25),
                session.uid_fetch(&seq_set, "(UID FLAGS BODY.PEEK[HEADER])"),
            )
            .await
            else {
                continue;
            };
            let Ok(Ok(fetches)) = tokio::time::timeout(
                std::time::Duration::from_secs(35),
                stream.try_collect::<Vec<_>>(),
            )
            .await
            else {
                continue;
            };
            let mut batch: Vec<(String, EmailEnvelopeMeta)> = Vec::with_capacity(fetches.len());
            for f in fetches {
                let uid = f.uid.unwrap_or(0);
                if let Some(hdr) = f.header() {
                    let flags = flags_from_iter(f.flags());
                    if let Some(pair) =
                        parse_headers_only_envelope(&cfg.account_name, folder, uid, hdr, flags, cfg)
                    {
                        batch.push(pair);
                    }
                }
            }
            if !batch.is_empty() {
                let mut db_guard = db.lock().map_err(|e| e.to_string())?;
                total_enriched += db_guard.update_email_envelopes_batch(&batch)?;
            }
        }
    }
    Ok(total_enriched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_imap::imap_proto::types::{
        BodyContentCommon, BodyContentSinglePart, ContentDisposition, ContentType,
    };
    use std::borrow::Cow;

    #[test]
    fn bodystructure_plan_finds_text_parts_and_skips_25mb_pdf_attachment() {
        let plain = BodyStructure::Text {
            common: BodyContentCommon {
                ty: ContentType {
                    ty: Cow::Borrowed("TEXT"),
                    subtype: Cow::Borrowed("PLAIN"),
                    params: Some(vec![(Cow::Borrowed("CHARSET"), Cow::Borrowed("UTF-8"))]),
                },
                disposition: None,
                language: None,
                location: None,
            },
            other: BodyContentSinglePart {
                id: None,
                md5: None,
                description: None,
                transfer_encoding: ContentEncoding::QuotedPrintable,
                octets: 1200,
            },
            lines: 20,
            extension: None,
        };
        let html = BodyStructure::Text {
            common: BodyContentCommon {
                ty: ContentType {
                    ty: Cow::Borrowed("TEXT"),
                    subtype: Cow::Borrowed("HTML"),
                    params: Some(vec![(Cow::Borrowed("CHARSET"), Cow::Borrowed("UTF-8"))]),
                },
                disposition: None,
                language: None,
                location: None,
            },
            other: BodyContentSinglePart {
                id: None,
                md5: None,
                description: None,
                transfer_encoding: ContentEncoding::Base64,
                octets: 4500,
            },
            lines: 80,
            extension: None,
        };
        let alt = BodyStructure::Multipart {
            common: BodyContentCommon {
                ty: ContentType {
                    ty: Cow::Borrowed("MULTIPART"),
                    subtype: Cow::Borrowed("ALTERNATIVE"),
                    params: None,
                },
                disposition: None,
                language: None,
                location: None,
            },
            bodies: vec![plain, html],
            extension: None,
        };
        let pdf = BodyStructure::Basic {
            common: BodyContentCommon {
                ty: ContentType {
                    ty: Cow::Borrowed("APPLICATION"),
                    subtype: Cow::Borrowed("PDF"),
                    params: Some(vec![(Cow::Borrowed("NAME"), Cow::Borrowed("Policy_25MB.pdf"))]),
                },
                disposition: Some(ContentDisposition {
                    ty: Cow::Borrowed("ATTACHMENT"),
                    params: Some(vec![(
                        Cow::Borrowed("FILENAME"),
                        Cow::Borrowed("Policy_25MB.pdf"),
                    )]),
                }),
                language: None,
                location: None,
            },
            other: BodyContentSinglePart {
                id: None,
                md5: None,
                description: None,
                transfer_encoding: ContentEncoding::Base64,
                octets: 25_000_000,
            },
            extension: None,
        };
        let root = BodyStructure::Multipart {
            common: BodyContentCommon {
                ty: ContentType {
                    ty: Cow::Borrowed("MULTIPART"),
                    subtype: Cow::Borrowed("MIXED"),
                    params: None,
                },
                disposition: None,
                language: None,
                location: None,
            },
            bodies: vec![alt, pdf],
            extension: None,
        };

        let plan = plan_bodystructure(&root);
        assert_eq!(plan.plain.as_ref().map(|p| p.section.as_slice()), Some(&[1, 1][..]));
        assert_eq!(plan.html.as_ref().map(|h| h.section.as_slice()), Some(&[1, 2][..]));
        assert_eq!(plan.attachments, vec!["Policy_25MB.pdf"]);
    }
}
