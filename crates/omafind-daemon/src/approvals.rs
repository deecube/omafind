//! Out-of-band human draft approval gate, cryptographic nonce verification, and SMTP dispatch.

use crate::state::{DaemonState, PendingApprovalState};
use omafind_connectors::email::smtp::send_draft_via_smtp;
use omafind_core::audit::append_audit;
use omafind_core::db::{DraftRecord, MessageInput};
use omafind_core::ipc::{PendingApprovalEntry, SendOutcomePayload};
use omafind_core::util::{generate_random_hex, sha256_hex, unix_secs};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;

pub const APPROVAL_WAIT_SECS: u64 = 180;
pub use omafind_core::db::DRAFT_TTL_SECS;

fn resolve_cli_bin() -> String {
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name("omafind-cli");
        if sibling.is_file() {
            return sibling.to_string_lossy().into_owned();
        }
    }
    "omafind".to_string()
}

fn spawn_desktop_prompt(
    connector: &str,
    draft_id: &str,
    draft_subject: &str,
    recipients: &[String],
) {
    // Open a native floating terminal running `omafind-cli drafts review <id>`.
    let cli_bin = resolve_cli_bin();

    let _ = Command::new("xdg-terminal-exec")
        .args([
            "--app-id=org.omarchy.terminal",
            "-e",
            &cli_bin,
            "drafts",
            "review",
            draft_id,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    let (title, summary) = if connector == "whatsapp" {
        (
            "Confirm WhatsApp Draft",
            format!("Chat: {}\nJID: {}", draft_subject, recipients.join(", ")),
        )
    } else {
        (
            "Confirm Email Draft",
            format!("To: {}\nSubject: {}", recipients.join(", "), draft_subject),
        )
    };
    let _ = Command::new("notify-send")
        .args(["-a", "omafind", "--", title, &summary])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Computes a deterministic SHA-256 digest of a draft's sendable content (`connector`, `to`,
/// `cc`, `subject`, `body`, `attachments`, `reply_to_message_id`) so remote `/ok` confirmations
/// cannot dispatch a draft that was modified after the challenge was minted.
pub(crate) fn draft_content_digest(draft: &DraftRecord) -> String {
    let payload = serde_json::json!({
        "connector": draft.connector,
        "to": draft.to,
        "cc": draft.cc,
        "subject": draft.subject,
        "body": draft.body,
        "attachments": draft.attachments,
        "reply_to_message_id": draft.reply_to_message_id,
    });
    sha256_hex(&payload.to_string())
}

/// Returns the active desktop approval challenge token for `draft_id`, if any, so an
/// authenticated WhatsApp `/ok` confirmation can resolve an `awaiting_ui` draft cleanly.
pub(crate) fn lookup_pending_approval_challenge(
    state: &DaemonState,
    draft_id: &str,
) -> Option<String> {
    state
        .pending_approvals
        .lock()
        .ok()
        .and_then(|map| map.get(draft_id).map(|e| e.challenge.clone()))
}

fn notify_approval_waiter(state: &DaemonState, draft_id: &str, outcome: &SendOutcomePayload) {
    if let Ok(mut pending) = state.pending_approvals.lock() {
        if let Some(mut entry) = pending.remove(draft_id) {
            if let Some(waiter) = entry.waiter.take() {
                let _ = waiter.send(outcome.clone());
            }
        }
    }
}

pub(crate) fn list_pending_approvals(
    state: &DaemonState,
) -> Result<Vec<PendingApprovalEntry>, String> {
    let drafts = {
        let db = state.db_reader.lock().map_err(|e| e.to_string())?;
        db.list_drafts(false)?
    };
    let pending = state.pending_approvals.lock().ok();
    Ok(drafts
        .into_iter()
        .map(|draft| {
            let challenge = pending
                .as_ref()
                .and_then(|map| map.get(&draft.draft_id))
                .map(|entry| entry.challenge.clone());
            PendingApprovalEntry { draft, challenge }
        })
        .collect())
}

struct PendingApprovalCleanupGuard {
    state: Arc<DaemonState>,
    draft_id: String,
    challenge: String,
}

impl Drop for PendingApprovalCleanupGuard {
    fn drop(&mut self) {
        if let Ok(mut pending) = self.state.pending_approvals.lock() {
            let matches_ours = pending
                .get(&self.draft_id)
                .is_some_and(|e| e.challenge == self.challenge);
            if matches_ours {
                pending.remove(&self.draft_id);
            }
        }
    }
}

pub(crate) async fn request_send_approval(
    state: Arc<DaemonState>,
    draft_id: String,
) -> Result<SendOutcomePayload, String> {
    let draft = {
        let st = Arc::clone(&state);
        let did = draft_id.clone();
        tokio::task::spawn_blocking(move || {
            let db = st.db_reader.lock().map_err(|e| e.to_string())?;
            db.get_draft(&did)?
                .ok_or_else(|| format!("Draft '{did}' not found"))
        })
        .await
        .map_err(|e| e.to_string())??
    };

    if draft.connector == "whatsapp" {
        if !state.config.connectors.whatsapp.can_send() {
            return Err(
                "WhatsApp sending is disabled (set `read_only = false` under `[connectors.whatsapp]` in ~/.config/omafind/config.toml).".into(),
            );
        }
        if !state.wa_sender.is_connected().await {
            return Err("WhatsApp session is not currently connected in omafind-d.".into());
        }
    } else {
        let send_cfg = state
            .config
            .connectors
            .resolve_send_account(draft.reply_to_message_id.as_deref(), None)
            .ok_or_else(|| "Email sending is not enabled in config.toml".to_string())?;
        if !send_cfg.allow_send {
            return Err("Email sending is not enabled in config.toml".into());
        }
        state
            .vault
            .load_email_credentials(&send_cfg.account_name)
            .await?
            .ok_or_else(|| {
                format!(
                    "No email credentials stored in Secret Service for '{}' (run: omafind auth add-email)",
                    send_cfg.account_name
                )
            })?;
    }

    if draft.status != "pending" && draft.status != "awaiting_ui" {
        return Err(format!(
            "Draft '{}' cannot be sent (status={})",
            draft_id, draft.status
        ));
    }

    let challenge = generate_random_hex(32);
    let (tx, rx) = oneshot::channel::<SendOutcomePayload>();
    {
        let mut pending = state.pending_approvals.lock().map_err(|e| e.to_string())?;
        if pending.contains_key(&draft_id) {
            return Err(format!(
                "Draft '{draft_id}' already has an active confirmation prompt open."
            ));
        }
        pending.insert(
            draft_id.clone(),
            PendingApprovalState {
                waiter: Some(tx),
                challenge: challenge.clone(),
            },
        );
    }
    let _cleanup_guard = PendingApprovalCleanupGuard {
        state: Arc::clone(&state),
        draft_id: draft_id.clone(),
        challenge: challenge.clone(),
    };

    let nonce_hash = sha256_hex(&challenge);
    {
        let st = Arc::clone(&state);
        let did = draft_id.clone();
        tokio::task::spawn_blocking(move || {
            let db = st.db.lock().map_err(|e| e.to_string())?;
            db.set_draft_awaiting_ui(&did, Some(&nonce_hash))
        })
        .await
        .map_err(|e| e.to_string())??;
    }
    state.notify_update("drafts");

    spawn_desktop_prompt(
        &draft.connector,
        &draft_id,
        &draft.display_title(),
        &draft.to,
    );
    let awaited = tokio::time::timeout(Duration::from_secs(APPROVAL_WAIT_SECS), rx).await;

    match awaited {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(_)) => Err("Approval wait channel closed before resolution.".into()),
        Err(_) => {
            let st = Arc::clone(&state);
            let did = draft_id.clone();
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(db) = st.db.lock() {
                    let _ = db.mark_draft_discarded(&did);
                }
            })
            .await;
            state.notify_update("drafts");
            Err(format!(
                "Timed out after {APPROVAL_WAIT_SECS}s waiting for human draft confirmation."
            ))
        }
    }
}

pub(crate) async fn resolve_draft(
    state: &DaemonState,
    draft_id: &str,
    approve: bool,
    challenge: Option<String>,
) -> Result<SendOutcomePayload, String> {
    if !approve {
        {
            let db_arc = Arc::clone(&state.db);
            let did = draft_id.to_string();
            tokio::task::spawn_blocking(move || {
                let db = db_arc.lock().map_err(|e| e.to_string())?;
                db.mark_draft_discarded(&did)?;
                let _ = db.update_protocol_run_outcome_by_draft(
                    &did,
                    "cancelled",
                    "Draft discarded (saved files preserved on disk)",
                );
                Ok::<_, String>(())
            })
            .await
            .map_err(|e| e.to_string())??;
        }
        state.notify_update("drafts");
        let outcome = SendOutcomePayload {
            draft_id: draft_id.to_string(),
            outcome: "discarded".into(),
            sent_message_id: None,
        };
        notify_approval_waiter(state, draft_id, &outcome);
        if state.config.privacy.audit_log {
            append_audit("draft_discarded", &format!("draft_id={draft_id}"));
        }
        return Ok(outcome);
    }

    // Atomically verify status/nonce and claim the draft (`status = 'sending'`) BEFORE network I/O
    // so two concurrent confirmation clicks can never dispatch the same message twice.
    let draft = {
        let db_arc = Arc::clone(&state.db);
        let did = draft_id.to_string();
        let chal = challenge.clone();
        tokio::task::spawn_blocking(move || {
            let mut db = db_arc.lock().map_err(|e| e.to_string())?;
            db.claim_draft_for_send(&did, chal.as_deref())
        })
        .await
        .map_err(|e| e.to_string())??
    };

    let revert_on_err = |err: String| -> String {
        if let Ok(db) = state.db.lock() {
            let _ = db.revert_draft_claim(draft_id);
        }
        err
    };

    let message_id = if draft.connector == "whatsapp" {
        if !state.config.connectors.whatsapp.can_send() {
            return Err(revert_on_err(
                "WhatsApp sending is disabled (set `read_only = false` under `[connectors.whatsapp]` in ~/.config/omafind/config.toml).".into(),
            ));
        }
        let target_jid = draft
            .to
            .first()
            .ok_or_else(|| revert_on_err("WhatsApp draft is missing recipient JID.".to_string()))?;
        let msg_id = state
            .wa_sender
            .send_text(target_jid, &draft.body)
            .await
            .map_err(revert_on_err)?;
        let clean_jid = target_jid.trim().strip_prefix("wa:").unwrap_or(target_jid.trim());
        let chat_label = if draft.subject.trim().is_empty() {
            clean_jid.to_string()
        } else {
            draft.subject.trim().to_string()
        };
        {
            let db_arc = Arc::clone(&state.db);
            let msg_input = MessageInput {
                // Must use `whatsapp:{jid}:{msg_id}` prefix to match `extract.rs` & `backfill.rs`!
                id: format!("whatsapp:{clean_jid}:{msg_id}"),
                connector: "whatsapp".into(),
                chat_or_folder: chat_label,
                thread_id: format!("wa:{clean_jid}"),
                sender: "Me".into(),
                recipients: vec![clean_jid.to_string()],
                subject: String::new(),
                sent_at: unix_secs(),
                sensitivity: state.config.connectors.whatsapp.sensitivity,
                body_text: draft.body.clone(),
                attachments: Vec::new(),
                archived: false,
            };
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = db_arc.lock() {
                    let _ = db.upsert_messages_batch(&[msg_input]);
                }
            })
            .await;
        }
        state.notify_update("whatsapp");
        if state.config.privacy.audit_log {
            append_audit(
                "whatsapp_sent",
                &format!(
                    "draft_id={} to={} body_len={} msg_id={}",
                    draft_id,
                    clean_jid,
                    draft.body.len(),
                    msg_id
                ),
            );
        }
        msg_id
    } else {
        // Enforce email connector & send policy consistently on every send path, routing replies
        // back through the exact account (`primary`, `gmail`, ...) that received the original email.
        let send_cfg = state
            .config
            .connectors
            .resolve_send_account(draft.reply_to_message_id.as_deref(), None)
            .ok_or_else(|| revert_on_err("Email sending is disabled in config.toml".into()))?;
        if !send_cfg.allow_send {
            return Err(revert_on_err("Email sending is disabled in config.toml".into()));
        }
        let creds = state
            .vault
            .load_email_credentials(&send_cfg.account_name)
            .await
            .map_err(&revert_on_err)?
            .ok_or_else(|| {
                revert_on_err(format!(
                    "No email credentials stored in Secret Service for '{}'",
                    send_cfg.account_name
                ))
            })?;
        let msg_id = send_draft_via_smtp(
            send_cfg,
            &creds,
            &state.policy,
            state.config.indexer.max_file_size_mb,
            &draft,
        )
        .await
        .map_err(revert_on_err)?;

        // Immediately index the sent email locally so recall sees it even before IMAP Sent sync.
        let bare_wire_id = msg_id
            .trim()
            .trim_start_matches('<')
            .trim_end_matches('>')
            .trim()
            .to_string();
        if !bare_wire_id.is_empty() {
            let db_arc = Arc::clone(&state.db);
            let acct = send_cfg.account_name.clone();
            let own_addr = send_cfg.email_address.clone();
            let sens = send_cfg.sensitivity;
            let reply_ref = draft.reply_to_message_id.clone();
            let subj = draft.subject.clone();
            let body = draft.body.clone();
            let mut rcpts = draft.to.clone();
            rcpts.extend(draft.cc.clone());
            let atts: Vec<String> = draft
                .attachments
                .iter()
                .filter_map(|p| {
                    std::path::Path::new(p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::to_string)
                })
                .collect();
            let wire_clone = bare_wire_id.clone();
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = db_arc.lock() {
                    // Inherit parent thread_id when replying to an indexed email.
                    let parent_thread = reply_ref.as_deref().and_then(|rid| {
                        db.search_messages_by_filter(
                            "",
                            &omafind_core::db::MessageFilter {
                                connector: Some("email"),
                                allow_private: true,
                                limit: 30,
                                ..Default::default()
                            },
                        )
                        .ok()
                        .and_then(|hits| hits.into_iter().find(|h| h.id == rid).map(|h| h.thread_id))
                    });
                    let thread_id = parent_thread.unwrap_or_else(|| wire_clone.clone());
                    let _ = db.upsert_messages_batch(&[MessageInput {
                        id: format!("email:{acct}:{wire_clone}"),
                        connector: "email".into(),
                        chat_or_folder: "Sent".into(),
                        thread_id,
                        sender: own_addr,
                        recipients: rcpts,
                        subject: subj,
                        sent_at: unix_secs(),
                        sensitivity: sens,
                        body_text: body,
                        attachments: atts,
                        archived: false,
                    }]);
                }
            })
            .await;
        }
        state.notify_update("email");
        if state.config.privacy.audit_log {
            append_audit(
                "email_sent",
                &format!(
                    "draft_id={} to={} subject_len={} attachments={} msg_id={}",
                    draft_id,
                    draft.to.join(","),
                    draft.subject.len(),
                    draft.attachments.len(),
                    msg_id
                ),
            );
        }
        msg_id
    };

    {
        let db_arc = Arc::clone(&state.db);
        let did = draft_id.to_string();
        let mid = message_id.clone();
        tokio::task::spawn_blocking(move || {
            let db = db_arc.lock().map_err(|e| e.to_string())?;
            db.mark_draft_sent(&did, &mid)?;
            let _ = db.update_protocol_run_outcome_by_draft(
                &did,
                "completed",
                "Draft approved & sent",
            );
            Ok::<_, String>(())
        })
        .await
        .map_err(|e| e.to_string())??;
    }
    state.notify_update("drafts");

    let outcome = SendOutcomePayload {
        draft_id: draft_id.to_string(),
        outcome: "sent".into(),
        sent_message_id: Some(message_id),
    };
    notify_approval_waiter(state, draft_id, &outcome);
    Ok(outcome)
}
