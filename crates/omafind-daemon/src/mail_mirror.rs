//! Mail-app visibility for omafind-composed email.
//!
//! A single background reconciler keeps the sending account's IMAP folders in step with the
//! local draft table, whatever code path changed it (WhatsApp protocols & revisions, TUI/CLI IPC,
//! the MCP server writing from another process, approvals, expiry):
//!
//! - pending email draft  → exactly one copy in the Drafts folder, replaced when its content
//!   digest changes (content-addressed `Message-ID`),
//! - draft sent           → copy filed in Sent with the real `Message-ID` (unless the provider
//!   already does it, i.e. Gmail), and the Drafts copy removed,
//! - discarded / expired  → Drafts copy removed.
//!
//! Every server write is preceded by a `Message-ID` search, so a crash between `APPEND` and the
//! state write can never produce duplicates. Failures are recorded per draft and retried on the
//! next pass (driven by draft change notifications plus a periodic tick).

use crate::approvals::draft_content_digest;
use crate::state::DaemonState;
use omafind_connectors::email::mailbox::{
    draft_mirror_message_id, render_draft_rfc822, MailboxMirrorSession, SpecialFolder,
};
use omafind_core::audit::append_audit;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::{DraftRecord, MailMirrorRecord};
use omafind_core::util::unix_secs;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

const TICK: Duration = Duration::from_secs(120);
const DEBOUNCE: Duration = Duration::from_millis(1500);
const MAX_ATTEMPTS: i64 = 12;
/// Sent omafind drafts newer than this with no Sent copy yet are back-filled once.
const SENT_BACKFILL_WINDOW_SECS: i64 = 7 * 86_400;

enum MirrorOp {
    /// Ensure the Drafts copy for `draft` matches `digest` (append new, delete superseded).
    UpsertDraft {
        draft: DraftRecord,
        digest: String,
        row: MailMirrorRecord,
    },
    /// Draft left the pending state: file Sent copy if needed, then drop the Drafts copy.
    Close {
        draft: Option<DraftRecord>,
        row: MailMirrorRecord,
        file_sent: bool,
    },
}

pub(crate) fn spawn_mail_mirror(state: Arc<DaemonState>) {
    let any_enabled = state
        .config
        .connectors
        .enabled_email_accounts()
        .iter()
        .any(|a| a.mirror_drafts || a.should_mirror_sent());
    if !any_enabled {
        return;
    }
    tokio::spawn(async move {
        let mut rx = state.update_tx.subscribe();
        let mut tick = tokio::time::interval(TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                changed = rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    let kind = rx.borrow_and_update().1.clone();
                    if !kind.starts_with("draft") {
                        continue;
                    }
                    tokio::time::sleep(DEBOUNCE).await;
                    let _ = rx.borrow_and_update();
                }
                _ = tick.tick() => {}
            }
            if let Err(e) = reconcile_once(&state).await {
                eprintln!("[omafind-d] mail mirror pass failed: {e}");
            }
        }
    });
}

fn account_for<'a>(state: &'a DaemonState, draft: &DraftRecord) -> Option<&'a EmailConnectorConfig> {
    state
        .config
        .connectors
        .resolve_send_account(draft.reply_to_message_id.as_deref(), None)
}

fn is_live_pending(d: &DraftRecord, now: i64) -> bool {
    matches!(d.status.as_str(), "pending" | "awaiting_ui") && d.expires_at >= now
}

/// Computes and applies one reconciliation pass. Public within the crate for IPC triggers.
pub(crate) async fn reconcile_once(state: &Arc<DaemonState>) -> Result<usize, String> {
    let st = Arc::clone(state);
    let (pending, recent, open_rows, mut rows_by_id) = tokio::task::spawn_blocking(move || {
        let db = st.db_reader.lock().map_err(|e| e.to_string())?;
        let pending = db.list_drafts(false)?;
        let recent = db.list_drafts(true)?;
        let open_rows = db.list_open_mail_mirrors()?;
        let mut rows_by_id: HashMap<String, Option<MailMirrorRecord>> = HashMap::new();
        for d in pending.iter().chain(recent.iter()) {
            if d.connector == "email" && !rows_by_id.contains_key(&d.draft_id) {
                rows_by_id.insert(d.draft_id.clone(), db.get_mail_mirror(&d.draft_id)?);
            }
        }
        // Drafts referenced by open rows but outside the recent window.
        let mut extra: Vec<DraftRecord> = Vec::new();
        for r in &open_rows {
            if !pending.iter().chain(recent.iter()).any(|d| d.draft_id == r.draft_id) {
                if let Some(d) = db.get_draft(&r.draft_id)? {
                    extra.push(d);
                }
            }
        }
        let mut recent = recent;
        recent.extend(extra);
        Ok::<_, String>((pending, recent, open_rows, rows_by_id))
    })
    .await
    .map_err(|e| e.to_string())??;

    let now = unix_secs();
    let mut ops: Vec<(String, MirrorOp)> = Vec::new();

    // 1. Pending drafts → ensure current Drafts copy.
    for d in pending.iter().filter(|d| d.connector == "email" && is_live_pending(d, now)) {
        let Some(cfg) = account_for(state, d) else { continue };
        if !cfg.mirror_drafts {
            continue;
        }
        let digest = draft_content_digest(d);
        let row = rows_by_id.remove(&d.draft_id).flatten().unwrap_or_else(|| MailMirrorRecord {
            draft_id: d.draft_id.clone(),
            account: cfg.account_name.clone(),
            ..Default::default()
        });
        let up_to_date = row.draft_digest.as_deref() == Some(digest.as_str())
            && row.draft_message_id.is_some()
            && row.last_error.is_none();
        if up_to_date || row.attempts >= MAX_ATTEMPTS {
            continue;
        }
        ops.push((
            cfg.account_name.clone(),
            MirrorOp::UpsertDraft {
                draft: d.clone(),
                digest,
                row,
            },
        ));
    }

    // 2. Open rows whose draft is no longer pending → close out.
    let mut closed_ids: Vec<String> = Vec::new();
    for row in open_rows {
        if pending.iter().any(|d| d.draft_id == row.draft_id && is_live_pending(d, now)) {
            continue;
        }
        if row.attempts >= MAX_ATTEMPTS {
            continue;
        }
        let draft = recent.iter().find(|d| d.draft_id == row.draft_id).cloned();
        let cfg_sent = draft
            .as_ref()
            .filter(|d| d.status == "sent")
            .and_then(|d| account_for(state, d))
            .is_some_and(EmailConnectorConfig::should_mirror_sent);
        closed_ids.push(row.draft_id.clone());
        ops.push((
            row.account.clone(),
            MirrorOp::Close {
                file_sent: cfg_sent && !row.sent_done,
                draft,
                row,
            },
        ));
    }

    // 3. Recently sent drafts never seen by the mirror (sent before a pass ran, or before this
    //    feature existed) → back-fill their Sent copy once.
    for d in recent.iter().filter(|d| {
        d.connector == "email"
            && d.status == "sent"
            && d.sent_message_id.is_some()
            && now - d.created_at <= SENT_BACKFILL_WINDOW_SECS
            && !closed_ids.contains(&d.draft_id)
    }) {
        if rows_by_id.get(&d.draft_id).is_some_and(Option::is_some) {
            continue;
        }
        let Some(cfg) = account_for(state, d) else { continue };
        if !cfg.should_mirror_sent() {
            continue;
        }
        ops.push((
            cfg.account_name.clone(),
            MirrorOp::Close {
                draft: Some(d.clone()),
                row: MailMirrorRecord {
                    draft_id: d.draft_id.clone(),
                    account: cfg.account_name.clone(),
                    ..Default::default()
                },
                file_sent: true,
            },
        ));
    }

    if ops.is_empty() {
        return Ok(0);
    }

    // Group by account so each account uses one IMAP session per pass.
    let mut by_account: HashMap<String, Vec<MirrorOp>> = HashMap::new();
    for (acct, op) in ops {
        by_account.entry(acct).or_default().push(op);
    }
    let mut applied = 0usize;
    for (acct, ops) in by_account {
        let Some(cfg) = state
            .config
            .connectors
            .enabled_email_accounts()
            .into_iter()
            .find(|a| a.account_name.eq_ignore_ascii_case(&acct))
            .cloned()
        else {
            continue;
        };
        applied += apply_account_ops(state, &cfg, ops).await;
    }
    Ok(applied)
}

async fn apply_account_ops(state: &Arc<DaemonState>, cfg: &EmailConnectorConfig, ops: Vec<MirrorOp>) -> usize {
    let creds = match state.vault.load_email_credentials(&cfg.account_name).await {
        Ok(Some(c)) => c,
        Ok(None) => return 0,
        Err(e) => {
            eprintln!("[omafind-d] mail mirror: credentials for '{}' unavailable: {e}", cfg.account_name);
            return 0;
        }
    };
    let mut session = match MailboxMirrorSession::connect(cfg, &creds).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[omafind-d] mail mirror: IMAP connect '{}' failed: {e}", cfg.account_name);
            return 0;
        }
    };
    let mut applied = 0usize;
    for op in ops {
        let (mut row, result) = match op {
            MirrorOp::UpsertDraft { draft, digest, row } => {
                let res = upsert_draft_copy(state, cfg, &mut session, &draft, &digest, row.clone()).await;
                (row, res)
            }
            MirrorOp::Close { draft, row, file_sent } => {
                let res = close_draft_copy(state, cfg, &mut session, draft.as_ref(), row.clone(), file_sent).await;
                (row, res)
            }
        };
        match result {
            Ok(updated) => {
                row = updated;
                row.attempts = 0;
                row.last_error = None;
                applied += 1;
            }
            Err(e) => {
                row.attempts += 1;
                row.last_error = Some(e.chars().take(300).collect());
                eprintln!(
                    "[omafind-d] mail mirror: draft {} on '{}' failed (attempt {}): {e}",
                    row.draft_id, cfg.account_name, row.attempts
                );
                if state.config.privacy.audit_log {
                    append_audit(
                        "mail_mirror_error",
                        &format!("draft_id={} account={} attempt={} err={e}", row.draft_id, cfg.account_name, row.attempts),
                    );
                }
            }
        }
        if let Ok(db) = state.db.lock() {
            let _ = db.upsert_mail_mirror(&row);
        }
    }
    session.logout().await;
    applied
}

async fn upsert_draft_copy(
    state: &Arc<DaemonState>,
    cfg: &EmailConnectorConfig,
    session: &mut MailboxMirrorSession,
    draft: &DraftRecord,
    digest: &str,
    mut row: MailMirrorRecord,
) -> Result<MailMirrorRecord, String> {
    let folder = match row.drafts_folder.clone() {
        Some(f) => f,
        None => session.resolve_folder(SpecialFolder::Drafts).await?,
    };
    let new_mid = draft_mirror_message_id(cfg, &draft.draft_id, digest);
    if session.find_message_id(&folder, &new_mid).await?.is_empty() {
        let raw = render_draft_rfc822(
            cfg,
            &state.policy,
            state.config.indexer.max_file_size_mb,
            draft,
            &new_mid,
        )
        .await?;
        session.append(&folder, "(\\Seen \\Draft)", &raw).await?;
    }
    if let Some(old) = row.draft_message_id.as_deref().filter(|old| *old != new_mid) {
        session.delete_message_id(&folder, old, true).await?;
    }
    if state.config.privacy.audit_log {
        append_audit(
            "mail_mirror_draft",
            &format!("draft_id={} account={} folder={folder} message_id={new_mid}", draft.draft_id, cfg.account_name),
        );
    }
    row.account = cfg.account_name.clone();
    row.drafts_folder = Some(folder);
    row.draft_message_id = Some(new_mid);
    row.draft_digest = Some(digest.to_string());
    row.sent_done = false;
    Ok(row)
}

async fn close_draft_copy(
    state: &Arc<DaemonState>,
    cfg: &EmailConnectorConfig,
    session: &mut MailboxMirrorSession,
    draft: Option<&DraftRecord>,
    mut row: MailMirrorRecord,
    file_sent: bool,
) -> Result<MailMirrorRecord, String> {
    if file_sent {
        let d = draft.ok_or("sent draft record missing")?;
        let mid = d
            .sent_message_id
            .as_deref()
            .filter(|m| m.contains('@'))
            .ok_or("sent draft has no Message-ID")?;
        let folder = match row.sent_folder.clone() {
            Some(f) => f,
            None => session.resolve_folder(SpecialFolder::Sent).await?,
        };
        if session.find_message_id(&folder, mid).await?.is_empty() {
            let raw = render_draft_rfc822(cfg, &state.policy, state.config.indexer.max_file_size_mb, d, mid).await?;
            session.append(&folder, "(\\Seen)", &raw).await?;
            if state.config.privacy.audit_log {
                append_audit(
                    "mail_mirror_sent",
                    &format!("draft_id={} account={} folder={folder} message_id={mid}", d.draft_id, cfg.account_name),
                );
            }
        }
        row.sent_folder = Some(folder);
    }
    if let (Some(folder), Some(old)) = (row.drafts_folder.clone(), row.draft_message_id.clone()) {
        session.delete_message_id(&folder, &old, true).await?;
    }
    row.draft_message_id = None;
    row.draft_digest = None;
    row.sent_done = true;
    Ok(row)
}
