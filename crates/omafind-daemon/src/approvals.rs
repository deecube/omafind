//! Out-of-band human draft approval gate, cryptographic nonce verification, and SMTP dispatch.

use crate::state::{DaemonState, PendingApprovalState};
use omafind_connectors::email::smtp::send_draft_via_smtp;
use omafind_core::audit::append_audit;
use omafind_core::ipc::{PendingApprovalEntry, SendOutcomePayload};
use omafind_core::util::{generate_random_hex, sha256_hex};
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

fn spawn_desktop_prompt(draft_id: &str, draft_subject: &str, recipients: &[String]) {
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

    let summary = format!("To: {}\nSubject: {}", recipients.join(", "), draft_subject);
    let _ = Command::new("notify-send")
        .args(["-a", "omafind", "Confirm Email Draft", &summary])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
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
        let db = state.db.lock().map_err(|e| e.to_string())?;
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

pub(crate) async fn request_send_approval(
    state: Arc<DaemonState>,
    draft_id: String,
) -> Result<SendOutcomePayload, String> {
    if !state.config.connectors.email.enabled || !state.config.connectors.email.allow_send {
        return Err("Email sending is not enabled in config.toml".into());
    }

    let draft = {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.get_draft(&draft_id)?
            .ok_or_else(|| format!("Draft '{draft_id}' not found"))?
    };

    if draft.status != "pending" && draft.status != "awaiting_ui" {
        return Err(format!(
            "Draft '{}' cannot be sent (status={})",
            draft_id, draft.status
        ));
    }

    state
        .vault
        .load_email_credentials(&state.config.connectors.email.account_name)
        .await?
        .ok_or_else(|| {
            "No email credentials stored in Secret Service (run: omafind auth add-email)".to_string()
        })?;

    let challenge = generate_random_hex(32);
    let nonce_hash = sha256_hex(&challenge);
    {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.set_draft_awaiting_ui(&draft_id, Some(&nonce_hash))?;
    }

    let (tx, rx) = oneshot::channel::<SendOutcomePayload>();
    {
        let mut pending = state.pending_approvals.lock().map_err(|e| e.to_string())?;
        pending.insert(
            draft_id.clone(),
            PendingApprovalState {
                waiter: Some(tx),
                challenge,
            },
        );
    }

    spawn_desktop_prompt(&draft_id, &draft.subject, &draft.to);
    let awaited = tokio::time::timeout(Duration::from_secs(APPROVAL_WAIT_SECS), rx).await;

    if let Ok(mut pending) = state.pending_approvals.lock() {
        pending.remove(&draft_id);
    }

    match awaited {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(_)) => Err("Approval wait channel closed before resolution.".into()),
        Err(_) => {
            if let Ok(db) = state.db.lock() {
                let _ = db.mark_draft_discarded(&draft_id);
            }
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
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.mark_draft_discarded(draft_id)?;
        }
        let outcome = SendOutcomePayload {
            draft_id: draft_id.to_string(),
            outcome: "discarded".into(),
            sent_message_id: None,
        };
        notify_approval_waiter(state, draft_id, &outcome);
        if state.config.privacy.audit_log {
            append_audit("email_draft_discarded", &format!("draft_id={draft_id}"));
        }
        return Ok(outcome);
    }

    // Enforce email connector & send policy consistently on every send path.
    if !state.config.connectors.email.enabled || !state.config.connectors.email.allow_send {
        return Err("Email sending is disabled in config.toml".into());
    }

    let draft = {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        let d = db
            .get_draft(draft_id)?
            .ok_or_else(|| format!("Draft '{draft_id}' not found"))?;
        if d.status == "awaiting_ui" {
            let provided = challenge
                .as_deref()
                .ok_or_else(|| "Missing out-of-band confirmation challenge".to_string())?;
            if !db.verify_draft_nonce(draft_id, provided)? {
                return Err("Invalid or expired confirmation challenge".into());
            }
        } else if d.status != "pending" {
            return Err(format!(
                "Draft '{}' cannot be sent (status={})",
                draft_id, d.status
            ));
        }
        d
    };

    let creds = state
        .vault
        .load_email_credentials(&state.config.connectors.email.account_name)
        .await?
        .ok_or_else(|| "No email credentials stored in Secret Service".to_string())?;

    let message_id = send_draft_via_smtp(
        &state.config.connectors.email,
        &creds,
        &state.policy,
        state.config.indexer.max_file_size_mb,
        &draft,
    )
    .await?;

    {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.mark_draft_sent(draft_id, &message_id)?;
    }

    if state.config.privacy.audit_log {
        append_audit(
            "email_sent",
            &format!(
                "draft_id={} to={} subject_len={} attachments={} msg_id={}",
                draft_id,
                draft.to.join(","),
                draft.subject.len(),
                draft.attachments.len(),
                message_id
            ),
        );
    }

    let outcome = SendOutcomePayload {
        draft_id: draft_id.to_string(),
        outcome: "sent".into(),
        sent_message_id: Some(message_id),
    };
    notify_approval_waiter(state, draft_id, &outcome);
    Ok(outcome)
}
