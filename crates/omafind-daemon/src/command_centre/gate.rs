//! Two-step `/ok <code>` cryptographic confirmation gate and active async job supervisor.

use omafind_connectors::whatsapp::WaMediaRef;
use omafind_core::util::generate_random_hex;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::watch;

/// Unambiguous 32-character uppercase alphabet (omits `0/O/1/I` for frictionless mobile typing).
const CHALLENGE_ALPHABET: &[u8; 32] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const MAX_PENDING_CHALLENGES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingAction {
    Shell {
        command: String,
        cwd: Option<String>,
    },
    Agy {
        prompt: String,
        cwd: Option<String>,
        model: Option<String>,
        resume_id: Option<String>,
        plan_only: bool,
        ephemeral: bool,
    },
    RunAction {
        name: String,
        extra_args: Vec<String>,
    },
    SendDraft {
        draft_id: String,
        content_digest: String,
    },
    SaveMedia {
        media: WaMediaRef,
        dest_path: PathBuf,
        overwrite: bool,
    },
}

impl PendingAction {
    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Shell { .. } => "shell",
            Self::Agy { .. } => "agy",
            Self::RunAction { .. } => "run",
            Self::SendDraft { .. } => "draft-send",
            Self::SaveMedia { .. } => "save",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PendingChallenge {
    pub code: String,
    pub audit_id: String,
    pub origin_msg_id: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub expires_instant: Instant,
    pub summary: String,
    pub action: PendingAction,
}

struct ActiveJob {
    kind: &'static str,
    summary: String,
    started_at: Instant,
    cancel_tx: watch::Sender<bool>,
}

pub struct CommandGate {
    challenges: Mutex<HashMap<String, PendingChallenge>>,
    jobs: Mutex<HashMap<String, ActiveJob>>,
    next_job_seq: AtomicU64,
}

impl Default for CommandGate {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandGate {
    pub fn new() -> Self {
        Self {
            challenges: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            next_job_seq: AtomicU64::new(1),
        }
    }

    /// Mints a fresh 6-character cryptographic confirmation code bound to `action` and `origin_msg_id`.
    pub fn issue_challenge(
        &self,
        origin_msg_id: &str,
        now_unix: i64,
        ttl_secs: u64,
        summary: String,
        action: PendingAction,
    ) -> String {
        let ttl_u64 = ttl_secs.clamp(30, 3600);
        let ttl = ttl_u64 as i64;
        let now_inst = Instant::now();
        let mut guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, ch| ch.expires_at >= now_unix && now_inst <= ch.expires_instant);

        // If a challenge already exists for the exact same draft_id, replace its old entry cleanly.
        if let PendingAction::SendDraft { ref draft_id, .. } = action {
            guard.retain(|_, ch| {
                !matches!(&ch.action, PendingAction::SendDraft { draft_id: d, .. } if d == draft_id)
            });
        }

        // Bound map size by evicting oldest challenge if full.
        while guard.len() >= MAX_PENDING_CHALLENGES {
            if let Some(oldest_code) = guard
                .iter()
                .min_by_key(|(_, ch)| (ch.created_at, ch.expires_instant))
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_code);
            } else {
                break;
            }
        }

        let code = loop {
            let cand = mint_6char_code();
            if !guard.contains_key(&cand) {
                break cand;
            }
        };
        guard.insert(
            code.clone(),
            PendingChallenge {
                code: code.clone(),
                audit_id: origin_msg_id.to_string(),
                origin_msg_id: origin_msg_id.to_string(),
                created_at: now_unix,
                expires_at: now_unix + ttl,
                expires_instant: now_inst + Duration::from_secs(ttl_u64),
                summary,
                action,
            },
        );
        code
    }

    /// Atomically verifies and consumes a single-use `/ok <code>` confirmation.
    pub fn consume_challenge(
        &self,
        raw_code: &str,
        confirm_msg_id: &str,
        now_unix: i64,
    ) -> Result<PendingChallenge, String> {
        let code = raw_code.trim().to_ascii_uppercase();
        if code.is_empty() {
            return Err("Missing confirmation code. Reply `/ok <CODE>` (or swipe-reply `/ok` on the challenge message).".into());
        }
        if confirm_msg_id.trim().is_empty() {
            return Err("Confirmation message ID is required.".into());
        }
        let now_inst = Instant::now();
        let mut guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, ch| ch.expires_at >= now_unix && now_inst <= ch.expires_instant);

        let Some(entry) = guard.get(&code) else {
            return Err(format!(
                "Invalid or expired confirmation code `{code}`."
            ));
        };
        if entry.origin_msg_id == confirm_msg_id {
            return Err("Confirmation must arrive in a separate follow-up message.".into());
        }
        Ok(guard.remove(&code).expect("verified key present"))
    }

    /// Cancels one or all pending challenges, returning the removed entries.
    pub fn cancel_challenges(
        &self,
        target: Option<&str>,
        now_unix: i64,
    ) -> Result<Vec<PendingChallenge>, String> {
        let now_inst = Instant::now();
        let mut guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, ch| ch.expires_at >= now_unix && now_inst <= ch.expires_instant);

        match target.map(|s| s.trim().to_ascii_uppercase()) {
            Some(ref t) if t == "ALL" => {
                let all: Vec<PendingChallenge> = guard.drain().map(|(_, v)| v).collect();
                Ok(all)
            }
            Some(code) => match guard.remove(&code) {
                Some(ch) => Ok(vec![ch]),
                None => Err(format!("No active challenge found with code `{code}`.")),
            },
            None => {
                if guard.is_empty() {
                    return Ok(Vec::new());
                }
                if guard.len() == 1 {
                    let only = guard.drain().map(|(_, v)| v).collect();
                    Ok(only)
                } else {
                    Err(format!(
                        "{} challenges are pending — specify `/cancel <CODE>` or `/cancel all`.",
                        guard.len()
                    ))
                }
            }
        }
    }

    pub fn list_pending(&self, now_unix: i64) -> Vec<PendingChallenge> {
        let now_inst = Instant::now();
        let mut guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, ch| ch.expires_at >= now_unix && now_inst <= ch.expires_instant);
        let mut list: Vec<PendingChallenge> = guard.values().cloned().collect();
        list.sort_by_key(|c| c.created_at);
        list
    }

    pub fn find_draft_challenge(
        &self,
        draft_id: &str,
        expected_digest: &str,
        now_unix: i64,
    ) -> Option<String> {
        let now_inst = Instant::now();
        let guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.values().find_map(|ch| {
            (ch.expires_at >= now_unix
                && now_inst <= ch.expires_instant
                && matches!(
                    &ch.action,
                    PendingAction::SendDraft {
                        draft_id: d,
                        content_digest,
                    } if d == draft_id && content_digest == expected_digest
                ))
            .then(|| ch.code.clone())
        })
    }

    pub fn invalidate_draft_challenge(&self, draft_id: &str) {
        let mut guard = self
            .challenges
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, ch| {
            !matches!(&ch.action, PendingAction::SendDraft { draft_id: d, .. } if d == draft_id)
        });
    }

    pub fn kill_all_jobs(&self) {
        let mut guard = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        for (_, job) in guard.drain() {
            let _ = job.cancel_tx.send(true);
        }
    }

    /// Registers a cancellable background job (`/agy`, `/sh`, `/run`) and returns `(job_id, cancel_rx)`.
    pub fn register_job(
        &self,
        kind: &'static str,
        summary: String,
    ) -> (String, watch::Receiver<bool>) {
        let seq = self.next_job_seq.fetch_add(1, Ordering::Relaxed);
        let id = format!("j{seq}");
        let (tx, rx) = watch::channel(false);
        let mut guard = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(
            id.clone(),
            ActiveJob {
                kind,
                summary,
                started_at: Instant::now(),
                cancel_tx: tx,
            },
        );
        (id, rx)
    }

    pub fn finish_job(&self, job_id: &str) {
        let mut guard = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        guard.remove(job_id);
    }

    pub fn kill_job(&self, job_id: &str) -> Option<(&'static str, String)> {
        let needle = job_id.trim().to_ascii_lowercase();
        let mut guard = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let job = guard.remove(&needle)?;
        let _ = job.cancel_tx.send(true);
        Some((job.kind, job.summary))
    }

    pub fn list_jobs(&self) -> Vec<(String, &'static str, String, u64)> {
        let guard = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let mut out: Vec<(String, &'static str, String, u64)> = guard
            .iter()
            .map(|(id, j)| {
                (
                    id.clone(),
                    j.kind,
                    j.summary.clone(),
                    j.started_at.elapsed().as_secs(),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

fn mint_6char_code() -> String {
    let hex = generate_random_hex(8);
    let mut out = String::with_capacity(6);
    for chunk in hex.as_bytes().chunks(2).take(6) {
        let val = std::str::from_utf8(chunk)
            .ok()
            .and_then(|s| u8::from_str_radix(s, 16).ok())
            .unwrap_or(0);
        let ch = CHALLENGE_ALPHABET[(val as usize) % CHALLENGE_ALPHABET.len()] as char;
        out.push(ch);
    }
    while out.len() < 6 {
        out.push('K');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn challenge_gate_enforces_ttl_single_use_and_distinct_message_id() {
        let gate = CommandGate::new();
        let code = gate.issue_challenge(
            "MSG_ORIGIN_1",
            1000,
            300,
            "/sh uname -a".into(),
            PendingAction::Shell {
                command: "uname -a".into(),
                cwd: None,
            },
        );
        assert_eq!(code.len(), 6);

        // Same message ID cannot self-approve.
        assert!(gate
            .consume_challenge(&code, "MSG_ORIGIN_1", 1010)
            .is_err());

        // Expired timestamp fails and purges.
        let expired_code = gate.issue_challenge(
            "MSG_ORIGIN_2",
            1000,
            60,
            "/sh id".into(),
            PendingAction::Shell {
                command: "id".into(),
                cwd: None,
            },
        );
        assert!(gate
            .consume_challenge(&expired_code, "MSG_CONFIRM_2", 1065)
            .is_err());

        // Valid follow-up message consumes atomically; replay fails.
        let confirmed = gate
            .consume_challenge(&code.to_ascii_lowercase(), "MSG_CONFIRM_1", 1020)
            .expect("valid confirmation");
        assert_eq!(
            confirmed.action,
            PendingAction::Shell {
                command: "uname -a".into(),
                cwd: None
            }
        );
        assert!(gate
            .consume_challenge(&code, "MSG_CONFIRM_3", 1025)
            .is_err());
    }

    #[test]
    fn job_supervisor_registers_lists_and_cancels() {
        let gate = CommandGate::new();
        let (jid, rx) = gate.register_job("agy", "audit codebase".into());
        assert_eq!(jid, "j1");
        assert!(!*rx.borrow());
        assert_eq!(gate.list_jobs().len(), 1);

        let killed = gate.kill_job("J1");
        assert!(killed.is_some());
        assert!(*rx.borrow());
        assert!(gate.list_jobs().is_empty());
    }

    #[test]
    fn gate_rejects_empty_confirm_id_and_invalidates_draft_challenge_on_edit() {
        let gate = CommandGate::new();
        let code = gate.issue_challenge(
            "MSG_ORIG",
            2000,
            300,
            "/draft send d-1".into(),
            PendingAction::SendDraft {
                draft_id: "d-1".into(),
                content_digest: "digest-v1".into(),
            },
        );
        // Empty confirm message ID must be rejected without consuming the challenge.
        assert!(gate.consume_challenge(&code, "   ", 2010).is_err());
        assert_eq!(
            gate.find_draft_challenge("d-1", "digest-v1", 2010).as_deref(),
            Some(code.as_str())
        );
        // Mismatched content digest does not match the pending challenge.
        assert!(gate.find_draft_challenge("d-1", "digest-v2", 2010).is_none());
        // Editing the draft invalidates its pending /ok challenge completely.
        gate.invalidate_draft_challenge("d-1");
        assert!(gate.consume_challenge(&code, "MSG_CONFIRM", 2015).is_err());
    }
}
