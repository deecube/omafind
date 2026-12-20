//! WhatsApp `Me (Self)` Workstation Command Centre supervisor.
//!
//! Security & reliability invariants:
//! 1. **Cryptographic Origin:** Only `is_from_me == true`, non-group, live `BatchOrigin::Live`
//!    messages inside the account's own `Me (Self)` chat reach this supervisor.
//! 2. **Echo Immunity:** Outbound daemon replies carry `DAEMON_REPLY_PREFIX` (`◆ omafind`) and
//!    their WhatsApp message IDs are tracked in `WaSender::sent_ids`, guaranteeing zero loops.
//! 3. **Freshness & At-Most-Once Idempotency:** Stale messages older than `max_command_age_secs`
//!    or predating daemon boot are ignored, and processed message IDs are recorded both in memory
//!    and in encrypted SQLCipher `kv_state` (`remote_cmd:<msg_id>`).
//! 4. **Tiered 2-Step `/ok <CODE>` Gate:** Read-only commands (`/ask`, `/status`, `/help`,
//!    `/agy --plan`, `confirm = false` actions) run immediately; mutating commands (`/sh`,
//!    `/agy`, `confirm = true` actions, outbound draft sends) require a single-use cryptographic
//!    `/ok <CODE>` follow-up reply, desktop `notify-send`, and `audit.log` recording.
//! 5. **Outbound Secret Redaction:** Every WhatsApp reply passes through `redact_secrets` and
//!    head+tail bounding before transmission.

mod agy_supervisor;
mod ask_supervisor;
mod executors;
pub mod gate;
pub mod parser;
pub(crate) mod protocol_executor;
mod save_executor;

use crate::state::DaemonState;
use gate::CommandGate;
use omafind_connectors::whatsapp::{SelfCommandEnvelope, DAEMON_REPLY_PREFIX};
use omafind_core::agent::ConversationMemory;
use omafind_core::audit::append_audit;
use omafind_core::db::RemoteAuditRecord;
use omafind_core::redact::redact_secrets;
use omafind_core::util::unix_secs;
use omafind_core::whatsapp_fmt::markdown_to_whatsapp;
use parser::{parse_quoted_daemon_followup, parse_remote_command};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use tokio::sync::Mutex as AsyncMutex;

const MAX_WA_REPLY_CHARS: usize = 3500;
const SEEN_RING_MAX: usize = 1024;

pub struct CommandCentre {
    started_at_unix: i64,
    pub(crate) gate: CommandGate,
    seen_ids: Mutex<HashSet<String>>,
    pub(crate) remote_memory: AsyncMutex<ConversationMemory>,
    agy_workspace_locks: Mutex<HashMap<PathBuf, Arc<AsyncMutex<()>>>>,
}

impl Default for CommandCentre {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandCentre {
    pub fn new() -> Self {
        Self {
            started_at_unix: unix_secs(),
            gate: CommandGate::new(),
            seen_ids: Mutex::new(HashSet::new()),
            remote_memory: AsyncMutex::new(ConversationMemory::default()),
            agy_workspace_locks: Mutex::new(HashMap::new()),
        }
    }

    /// Returns a per-workspace mutex so concurrent `/agy` tasks targeting the same canonical
    /// repository serialize cleanly instead of colliding on files, locks, or git index.
    pub(crate) fn workspace_lock(&self, workdir: &Path) -> Arc<AsyncMutex<()>> {
        let canon = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
        let mut map = self
            .agy_workspace_locks
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        Arc::clone(map.entry(canon).or_insert_with(|| Arc::new(AsyncMutex::new(()))))
    }

    /// Validates freshness, idempotency, and policy, then spawns asynchronous command execution.
    pub fn ingest_envelope(state: &Arc<DaemonState>, env: SelfCommandEnvelope) {
        if !state.config.remote.enabled || !state.config.connectors.whatsapp.can_send() {
            return;
        }
        if env.message_id.trim().is_empty() {
            return;
        }

        let now = unix_secs();
        let max_age = state.config.remote.max_command_age_secs.clamp(15, 3600) as i64;
        // Reject missing/zero timestamps, stale replayed commands, and commands predating daemon startup.
        if env.sent_at <= 0
            || env.sent_at < now - max_age
            || env.sent_at > now + 60
            || env.sent_at < state.command_centre.started_at_unix - 15
        {
            eprintln!(
                "[omafind-d] Ignored stale WhatsApp self-command (id={}, age={}s).",
                env.message_id,
                now - env.sent_at
            );
            record_audit_start(
                state,
                &env,
                "stale",
                "ignored",
                Some(&format!("Rejected stale command (age={}s > max={}s)", now - env.sent_at, max_age)),
            );
            return;
        }

        let parsed = if let Some(cmd) = parse_remote_command(&env.text) {
            cmd
        } else {
            let (stanza_agy_id, stanza_ask_id) = match env.quoted_stanza_id.as_deref() {
                Some(sid) => state
                    .db_reader
                    .lock()
                    .ok()
                    .map(|db| {
                        let agy = db.get_kv(&format!("wa_reply_agy:{sid}")).ok().flatten();
                        let ask = db.get_kv(&format!("wa_reply_ask:{sid}")).ok().flatten();
                        (agy, ask)
                    })
                    .unwrap_or((None, None)),
                None => (None, None),
            };
            if let Some(followup) = parse_quoted_daemon_followup(
                &env.text,
                env.quoted_text.as_deref(),
                stanza_agy_id.as_deref(),
                stanza_ask_id.as_deref(),
            ) {
                followup
            } else if let Some(run_id) = protocol_executor::lookup_protocol_run_for_reply(
                state,
                env.quoted_stanza_id.as_deref(),
            ) {
                let trimmed = env.text.trim();
                if trimmed.is_empty() || trimmed.starts_with('/') {
                    return;
                }
                parser::RemoteCommand::ProtocolRevise {
                    run_id,
                    instruction: trimmed.to_string(),
                }
            } else {
                return;
            }
        };

        // Fast in-memory idempotency check followed by durable SQLCipher `kv_state` ledger.
        {
            let mut seen = state
                .command_centre
                .seen_ids
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if !seen.insert(env.message_id.clone()) {
                return;
            }
            if seen.len() > SEEN_RING_MAX {
                seen.clear();
                seen.insert(env.message_id.clone());
            }
        }

        let kv_key = format!("remote_cmd:{}", env.message_id);
        let persisted_ok = state
            .db
            .lock()
            .ok()
            .and_then(|db| {
                let exists = db.get_kv(&kv_key).ok()?.is_some();
                if exists {
                    return Some(false);
                }
                db.set_kv(&kv_key, &now.to_string()).ok()?;
                Some(true)
            });
        // Fail closed on DB lock/write errors so mutating commands cannot double-execute.
        if persisted_ok != Some(true) {
            return;
        }

        let st = Arc::clone(state);
        tokio::spawn(async move {
            executors::dispatch_command(st, env, parsed).await;
        });
    }
}

pub(crate) fn format_redacted_reply(badge: &str, body: &str) -> String {
    let clean_body = redact_secrets(body.trim());
    let wa_body = markdown_to_whatsapp(&clean_body);
    let bounded = bound_head_and_tail(&wa_body, MAX_WA_REPLY_CHARS);
    format!("*{DAEMON_REPLY_PREFIX}* · {badge}\n{bounded}")
}

fn bound_head_and_tail(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let head_n = (max_chars * 2) / 3;
    let tail_n = max_chars.saturating_sub(head_n + 48).max(256);
    let omitted = total.saturating_sub(head_n + tail_n);
    let mut head: String = text.chars().take(head_n).collect();
    let mut tail: String = text.chars().skip(total.saturating_sub(tail_n)).collect();
    // Keep triple-backtick fences balanced across middle truncation so WhatsApp never drops monospace.
    if head.matches("```").count() % 2 == 1 {
        head.push_str("\n```");
    }
    if tail.matches("```").count() % 2 == 1 {
        tail = format!("```\n{}", tail.trim_start());
    }
    format!(
        "{}\n\n_… [{omitted} chars truncated] …_\n\n{}",
        head.trim_end(),
        tail.trim_start()
    )
}

pub(super) async fn send_cc_reply(state: &DaemonState, jid: &str, badge: &str, body: &str) -> String {
    send_cc_reply_with_id(state, jid, badge, body).await.0
}

pub(super) async fn send_cc_reply_with_id(
    state: &DaemonState,
    jid: &str,
    badge: &str,
    body: &str,
) -> (String, Option<String>) {
    let payload = format_redacted_reply(badge, body);
    match state.wa_sender.send_text(jid, &payload).await {
        Ok(msg_id) => (payload, Some(msg_id)),
        Err(err) => {
            eprintln!("[omafind-d] Command Centre reply send error: {err}");
            (payload, None)
        }
    }
}

pub(super) fn record_audit_start(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    verb: &str,
    status: &str,
    initial_trace: Option<&str>,
) {
    let now = unix_secs();
    let rec = RemoteAuditRecord {
        id: env.message_id.clone(),
        wa_message_id: env.message_id.clone(),
        verb: verb.to_string(),
        command_text: env.text.clone(),
        status: status.to_string(),
        challenge_code: None,
        confirm_msg_id: None,
        job_id: None,
        conversation_id: None,
        trace_steps: initial_trace.map(|s| vec![s.to_string()]).unwrap_or_default(),
        response_text: String::new(),
        created_at: if env.sent_at > 0 { env.sent_at } else { now },
        updated_at: now,
        elapsed_ms: None,
    };
    if let Ok(db) = state.db.lock() {
        let _ = db.upsert_remote_audit(&rec);
    }
    state.notify_update("audit");
}

pub(super) type AuditUpdate<'a> = omafind_core::db::RemoteAuditUpdate<'a>;

pub(super) fn update_audit_entry(state: &DaemonState, audit_id: &str, upd: AuditUpdate<'_>) {
    if let Ok(db) = state.db.lock() {
        let _ = db.update_remote_audit_state(audit_id, &upd);
    }
    state.notify_update("audit");
}

pub(super) fn audit_cc(state: &DaemonState, action: &str, detail: &str) {
    if state.config.privacy.audit_log {
        append_audit(action, &redact_secrets(detail));
    }
}

pub(super) fn notify_desktop(state: &DaemonState, urgency: &str, title: &str, body: &str) {
    if !state.config.remote.notify_desktop {
        return;
    }
    let clean_body = redact_secrets(body);
    let urg = urgency.to_string();
    let title_owned = title.to_string();
    tokio::spawn(async move {
        let _ = tokio::process::Command::new("notify-send")
            .args(["-a", "omafind", "-u", &urg, "--", &title_owned, &clean_body])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outbound_reply_redacts_secrets_converts_markdown_and_balances_fences() {
        let secret_output = format!(
            "### Status\n**Step 1** ok\nAuthorization: Bearer sk-supersecrettoken123456789\n```bash\n{}\n```\nEXIT_SUMMARY_OK",
            "x".repeat(5000)
        );
        let formatted = format_redacted_reply("sh · ✓ exit 0", &secret_output);
        assert!(formatted.starts_with("*◆ omafind* · sh · ✓ exit 0\n"));
        assert!(formatted.contains("*Status*"));
        assert!(formatted.contains("*Step 1* ok"));
        assert!(!formatted.contains("```bash"));
        assert_eq!(
            formatted.matches("```").count() % 2,
            0,
            "Code fences must stay balanced after middle truncation"
        );
        assert!(!formatted.contains("sk-supersecrettoken123456789"));
        assert!(formatted.contains("[REDACTED]"));
        assert!(formatted.contains("EXIT_SUMMARY_OK"));
        assert!(formatted.chars().count() <= MAX_WA_REPLY_CHARS + 96);
    }
}
