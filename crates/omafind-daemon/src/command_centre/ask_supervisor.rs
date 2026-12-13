//! Persistent multi-session supervisor for WhatsApp `/ask` conversations.
//!
//! Architectural properties:
//! - Stores every WhatsApp `/ask` thread in encrypted SQLCipher `chat_threads` (`wa-<8hex>`) using
//!   the shared `PersistedChatThread` schema (including `ConversationMemory`, `PlanSnapshot`, and
//!   `ToolStep` traces) — so sessions survive daemon restarts AND appear directly inside desktop
//!   `omafind` TUI `/history` for seamless cross-device continuation.
//! - Supports interleaved multi-thread branching via WhatsApp swipe-reply (`wa_reply_ask:<msg_id>`
//!   plus `[<short_id>]` header/footer fallback): replying to an older `/ask` bubble loads *that*
//!   bubble's exact `ConversationMemory` without clobbering newer threads.
//! - Smart sequential continuity (`SessionTarget::Auto`): sequential `/ask` follow-ups within 2h
//!   continue the active thread when `outcome.context_continuous == true`, and automatically fork
//!   a clean new `wa-<8hex>` thread when the user switches to an unrelated topic.

use super::executors::truncate_chars;
use super::gate::PendingAction;
use super::parser::{extract_ask_session_from_quoted_reply, SessionTarget};
use super::{
    audit_cc, send_cc_reply, send_cc_reply_with_id, update_audit_entry, AuditUpdate,
};
use crate::state::DaemonState;
use omafind_connectors::whatsapp::SelfCommandEnvelope;
use omafind_core::agent::{
    run_agent_turn, AgentEvent, AgentTurnOptions, ConversationMemory, PersistedChatThread,
    PersistedChatTurn, PlanSnapshot, PlanStepStatus, ToolStep,
};
use omafind_core::db::generate_random_hex;
use omafind_core::policy::Sensitivity;
use omafind_core::util::unix_secs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Sequential `/ask` messages (without swipe-reply) auto-attach candidate context for up to 2 hours.
const AUTO_SEQUENTIAL_IDLE_SECS: i64 = 7_200;
/// Explicit `/ask -c` continues the latest WhatsApp `/ask` session up to 24 hours back.
const EXPLICIT_CONTINUE_IDLE_SECS: i64 = 86_400;

#[derive(Debug, Clone)]
pub(super) struct AskRequestInput {
    pub query: String,
    pub force_plan: bool,
    pub deep_plan: bool,
    pub force_web: bool,
    pub local_only: bool,
    pub session_target: SessionTarget,
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or_else(|_| unix_secs() * 1000)
}

fn mint_wa_chat_id() -> String {
    let hex = generate_random_hex(4); // 8 lowercase hex chars
    format!("wa-{hex}")
}

fn format_thread_title(first_query: &str) -> String {
    let clean = first_query.split_whitespace().collect::<Vec<_>>().join(" ");
    let base = if clean.is_empty() {
        "WhatsApp /ask".to_string()
    } else {
        truncate_chars(&clean, 66)
    };
    format!("[WA] {base}")
}

/// Resolves `(candidate_thread, explicit_resume)`:
/// - `explicit_resume == true`: user swipe-replied to a specific bubble or passed `-c` / `-r <id>`,
///   so the turn MUST append to that thread.
/// - `explicit_resume == false`: sequential `/ask` using recent candidate context; appends if
///   `outcome.context_continuous == true`, or forks a new `wa-<8hex>` thread on topic shift!
fn resolve_target_ask_thread(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    target: &SessionTarget,
) -> Result<(Option<PersistedChatThread>, bool), String> {
    match target {
        SessionTarget::ForceNew => Ok((None, false)),
        SessionTarget::ResumeId(id_or_prefix) => {
            let raw = state
                .db_reader
                .lock()
                .map_err(|_| "DB lock poisoned".to_string())?
                .resolve_chat_thread_json(id_or_prefix)?;
            let thread: PersistedChatThread = serde_json::from_str(&raw)
                .map_err(|e| format!("Corrupt saved chat thread JSON: {e}"))?;
            Ok((Some(thread), true))
        }
        SessionTarget::ContinueLast => {
            let raw_opt = state
                .db_reader
                .lock()
                .map_err(|_| "DB lock poisoned".to_string())?
                .latest_continuable_wa_chat_thread(EXPLICIT_CONTINUE_IDLE_SECS)?;
            match raw_opt {
                Some(raw) => {
                    let thread: PersistedChatThread = serde_json::from_str(&raw)
                        .map_err(|e| format!("Corrupt saved chat thread JSON: {e}"))?;
                    Ok((Some(thread), true))
                }
                None => Err(
                    "No active `/ask` session to continue (ask a question with `/ask <q>` or check `/ask sessions`)."
                        .into(),
                ),
            }
        }
        SessionTarget::Auto => {
            let stanza_cid = env.quoted_stanza_id.as_deref().and_then(|sid| {
                state
                    .db_reader
                    .lock()
                    .ok()
                    .and_then(|db| db.get_kv(&format!("wa_reply_ask:{sid}")).ok().flatten())
            });
            if let Some(quoted_id) = stanza_cid.or_else(|| {
                env.quoted_text
                    .as_deref()
                    .and_then(extract_ask_session_from_quoted_reply)
            }) {
                let raw = state
                    .db_reader
                    .lock()
                    .map_err(|_| "DB lock poisoned".to_string())?
                    .resolve_chat_thread_json(&quoted_id)?;
                let thread: PersistedChatThread = serde_json::from_str(&raw)
                    .map_err(|e| format!("Corrupt saved chat thread JSON: {e}"))?;
                return Ok((Some(thread), true));
            }

            let sequential_opt = state
                .db_reader
                .lock()
                .ok()
                .and_then(|db| {
                    db.latest_continuable_wa_chat_thread(AUTO_SEQUENTIAL_IDLE_SECS)
                        .ok()
                        .flatten()
                })
                .and_then(|raw| serde_json::from_str::<PersistedChatThread>(&raw).ok());
            Ok((sequential_opt, false))
        }
    }
}

/// Decides whether to append a completed turn onto `prior_thread` or fork a fresh `wa-<8hex>`
/// session, returning the updated `PersistedChatThread`.
pub(crate) fn finalize_ask_thread(
    prior_thread: Option<PersistedChatThread>,
    explicit_resume: bool,
    context_continuous: bool,
    turn: PersistedChatTurn,
    mut out_memory: ConversationMemory,
) -> (PersistedChatThread, bool) {
    let should_append = match (&prior_thread, explicit_resume) {
        (Some(_), true) => true,
        (Some(prev), false) => !prev.turns.is_empty() && context_continuous,
        (None, _) => false,
    };

    let now_ms = now_unix_ms();
    if should_append {
        let mut thread = prior_thread.expect("checked Some");
        thread.turns.push(turn);
        if thread.turns.len() > 24 {
            let drain = thread.turns.len() - 24;
            thread.turns.drain(..drain);
        }
        thread.updated_at = now_ms;
        thread.memory = Some(out_memory);
        (thread, false)
    } else {
        // Forking a fresh thread (either Turn 1 or an unrelated topic switch): isolate `out_memory.turns`
        // to strictly the new turn so prior unrelated Q&A pairs never bleed into the new session!
        let had_prior = prior_thread.is_some();
        if out_memory.turns.len() > 1 {
            if let Some(last) = out_memory.turns.pop() {
                out_memory.turns.clear();
                out_memory.turns.push(last);
            }
        }
        let id = mint_wa_chat_id();
        let title = format_thread_title(&turn.query);
        let thread = PersistedChatThread {
            id,
            title,
            updated_at: now_ms,
            turns: vec![turn],
            memory: Some(out_memory),
            search_blob_lower: String::new(),
        };
        (thread, had_prior)
    }
}

fn persist_chat_thread_to_db(state: &DaemonState, thread: &PersistedChatThread) {
    let Ok(payload_json) = serde_json::to_string(thread) else {
        return;
    };
    let mut body_parts = Vec::with_capacity(thread.turns.len() * 2);
    for t in &thread.turns {
        if !t.query.trim().is_empty() {
            body_parts.push(t.query.trim());
        }
        if !t.answer.trim().is_empty() {
            body_parts.push(t.answer.trim());
        }
    }
    let artifact_body = body_parts.join("\n\n");
    let updated_secs = thread.updated_secs();

    if let Ok(db) = state.db.lock() {
        let _ = db.upsert_chat_thread(&thread.id, &thread.title, thread.updated_at, &payload_json);
        state.invalidate_recent_threads();
        if !artifact_body.is_empty() {
            // WhatsApp `/ask` chats frequently discuss `PrivateLocal` mail/WA messages, so index
            // their searchable artifact under `Sensitivity::PrivateLocal` (never cloud-visible).
            let _ = db.upsert_artifact(
                &format!("chat:{}", thread.id),
                "chat",
                &thread.title,
                &artifact_body,
                updated_secs,
                Sensitivity::PrivateLocal,
            );
        }
    }
}

pub(super) async fn handle_ask(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    input: AskRequestInput,
) {
    let AskRequestInput {
        query,
        force_plan,
        deep_plan,
        force_web,
        local_only,
        session_target,
    } = input;

    let (prior_thread, explicit_resume) =
        match resolve_target_ask_thread(state, env, &session_target) {
            Ok(pair) => pair,
            Err(err) => {
                let sent = send_cc_reply(state, &env.self_chat_jid, "ask · session", &err).await;
                update_audit_entry(
                    state,
                    &env.message_id,
                    AuditUpdate {
                        status: "failed",
                        trace_note: Some(&err),
                        response_text: Some(&sent),
                        ..Default::default()
                    },
                );
                return;
            }
        };

    if let Some(ref th) = prior_thread {
        if explicit_resume {
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "running",
                    trace_note: Some(&format!(
                        "Resuming chat {} (turn {})",
                        th.short_id(),
                        th.turns.len() + 1
                    )),
                    conversation_id: Some(&th.id),
                    ..Default::default()
                },
            );
        }
    }

    let mem_snapshot = prior_thread
        .as_ref()
        .and_then(|th| th.memory.clone())
        .unwrap_or_else(|| {
            let mut m = ConversationMemory::default();
            if let Some(ref th) = prior_thread {
                for pt in &th.turns {
                    m.record_turn(&pt.query, &pt.answer);
                }
            }
            m
        });

    let opts = AgentTurnOptions {
        query: query.clone(),
        extra_context: None,
        force_llm: false,
        local_only,
        force_web,
        allow_cloud_once: false,
        force_plan,
        deep_plan,
        explicit_continue: explicit_resume,
    };

    audit_cc(
        state,
        "remote_ask",
        &format!(
            "plan={force_plan} deep={deep_plan} web={force_web} explicit_resume={explicit_resume} query_len={}",
            query.len()
        ),
    );

    let ai_creds = state.vault.load_ai_credentials().await;
    let audit_id = env.message_id.clone();
    let st_ev = Arc::clone(state);
    let captured_tools: Mutex<Vec<ToolStep>> = Mutex::new(Vec::new());
    let captured_plan: Mutex<Option<PlanSnapshot>> = Mutex::new(None);

    match run_agent_turn(&state.config, &ai_creds, opts, mem_snapshot, |ev| {
        let note = match ev {
            AgentEvent::ToolStarted { id, tool, arg } => {
                if let Ok(mut list) = captured_tools.lock() {
                    list.push(ToolStep {
                        id,
                        tool,
                        arg,
                        summary: None,
                        elapsed_ms: None,
                        ok: true,
                    });
                }
                None
            }
            AgentEvent::ToolFinished {
                id,
                summary,
                elapsed_ms,
                ok,
            } => {
                let mut label = format!("tool#{id}");
                if let Ok(mut list) = captured_tools.lock() {
                    if let Some(step) = list.iter_mut().find(|s| s.id == id) {
                        label = format!("{}({})", step.tool, truncate_chars(&step.arg, 42));
                        step.summary = Some(summary.clone());
                        step.elapsed_ms = Some(elapsed_ms);
                        step.ok = ok;
                    }
                }
                let icon = if ok { "✓" } else { "✗" };
                Some(format!("{icon} {label} → {summary} ({elapsed_ms}ms)"))
            }
            AgentEvent::PlanCreated(mut snap) => {
                let c_ms = snap
                    .compile_ms
                    .map(|m| format!("{m}ms"))
                    .unwrap_or_else(|| "-".into());
                let fb = if snap.fallback_note.is_some() { " ↻ fallback" } else { "" };
                let msg = format!(
                    "Plan: {}{fb} · {} · {} step(s) ({c_ms})",
                    snap.planner_label,
                    snap.intent_label,
                    snap.steps.len()
                );
                snap.compiling = false;
                if let Ok(mut slot) = captured_plan.lock() {
                    *slot = Some(snap);
                }
                Some(msg)
            }
            AgentEvent::PlanStepUpdated {
                step_id,
                status,
                summary,
                elapsed_ms,
            } => {
                if let Ok(mut slot) = captured_plan.lock() {
                    if let Some(ref mut plan) = *slot {
                        if let Some(st) = plan.steps.iter_mut().find(|s| s.id == step_id) {
                            st.status = status;
                            if summary.is_some() {
                                st.summary = summary.clone();
                            }
                            if elapsed_ms.is_some() {
                                st.elapsed_ms = elapsed_ms;
                            }
                        }
                    }
                }
                if matches!(
                    status,
                    PlanStepStatus::Completed | PlanStepStatus::Failed | PlanStepStatus::Skipped
                ) {
                    let icon = match status {
                        PlanStepStatus::Completed => "✓",
                        PlanStepStatus::Failed => "✗",
                        _ => "–",
                    };
                    let ms_tag = elapsed_ms
                        .filter(|&m| m > 0)
                        .map(|m| format!(" ({m}ms)"))
                        .unwrap_or_default();
                    Some(format!(
                        "{icon} {step_id}: {}{ms_tag}",
                        summary.unwrap_or_else(|| format!("{status:?}"))
                    ))
                } else {
                    None
                }
            }
            AgentEvent::PlanSynthesisUpdated { status, elapsed_ms } => {
                if let Ok(mut slot) = captured_plan.lock() {
                    if let Some(ref mut plan) = *slot {
                        plan.synth_status = status;
                        if elapsed_ms.is_some() {
                            plan.synth_ms = elapsed_ms;
                        }
                    }
                }
                None
            }
            AgentEvent::RouteSelected {
                route_label,
                model_label,
                local_sources,
                web_sources,
            } => Some(format!(
                "Route: {route_label} · {model_label} (local:{}, web:{})",
                local_sources.len(),
                web_sources.len()
            )),
            _ => None,
        };
        if let Some(n) = note {
            update_audit_entry(
                &st_ev,
                &audit_id,
                AuditUpdate {
                    status: "running",
                    trace_note: Some(&n),
                    ..Default::default()
                },
            );
        }
    })
    .await
    {
        Ok(outcome) => {
            let tool_steps = captured_tools.into_inner().unwrap_or_default();
            let plan = captured_plan.into_inner().unwrap_or(None);

            let persisted_turn = PersistedChatTurn {
                query: query.clone(),
                answer: outcome.answer.trim().to_string(),
                route_label: outcome.route_label.clone(),
                model_label: outcome.model_label.clone(),
                elapsed_ms: Some(outcome.elapsed_ms),
                local_sources: outcome.local_sources.clone(),
                web_sources: outcome.web_sources.clone(),
                tool_steps,
                plan,
                local_images: Vec::new(),
            };

            let (thread, forked_on_topic_shift) = finalize_ask_thread(
                prior_thread,
                explicit_resume,
                outcome.context_continuous,
                persisted_turn,
                outcome.memory.clone(),
            );
            persist_chat_thread_to_db(state, &thread);
            *state.command_centre.remote_memory.lock().await = outcome.memory;

            let short_id = thread.short_id().to_string();
            let turn_num = thread.turns.len();
            let badge = if outcome.model_label.is_empty() {
                format!(
                    "{} [{short_id}] · {:.1}s",
                    outcome.route_label,
                    outcome.elapsed_ms as f64 / 1000.0
                )
            } else {
                format!(
                    "{} [{short_id}] · {} · {:.1}s",
                    outcome.route_label,
                    outcome.model_label,
                    outcome.elapsed_ms as f64 / 1000.0
                )
            };

            let mut body = outcome.answer.trim().to_string();
            if !outcome.web_sources.is_empty() {
                body.push_str("\n\n**Sources:**");
                for w in outcome.web_sources.iter().take(3) {
                    body.push_str(&format!("\n- [{}]({})", w.title.trim(), w.url.trim()));
                }
            }

            let mut draft_code: Option<String> = None;
            if let Some(draft) = outcome.created_draft {
                let code = state.command_centre.gate.issue_challenge(
                    &env.message_id,
                    unix_secs(),
                    state.config.remote.confirm_ttl_secs,
                    format!("send {} draft to {}", draft.connector, draft.to.join(", ")),
                    PendingAction::SendDraft {
                        draft_id: draft.draft_id.clone(),
                        content_digest: crate::approvals::draft_content_digest(&draft),
                    },
                );
                draft_code = Some(code.clone());
                let subj_line = if draft.subject.trim().is_empty() {
                    String::new()
                } else {
                    format!("\n**Subject:** {}", draft.subject.trim())
                };
                body.push_str(&format!(
                    "\n\n---\n**Draft Ready** (*{}*)\n**To:** {}{subj_line}\n\n{}\n\nReply `/ok {code}` (or swipe-reply `ok`) to send · `/cancel {code}` to discard.",
                    draft.connector,
                    draft.to.join(", "),
                    truncate_chars(draft.body.trim(), 500)
                ));
            }

            body.push_str(&format!(
                "\n\n---\n**Chat Session:** `{short_id}` · *turn {turn_num}* · *reply directly to follow up*"
            ));

            let (sent, sent_msg_id) =
                send_cc_reply_with_id(state, &env.self_chat_jid, &badge, &body).await;
            if let Some(ref wa_id) = sent_msg_id {
                if let Ok(db) = state.db.lock() {
                    let _ = db.set_kv(&format!("wa_reply_ask:{wa_id}"), &thread.id);
                }
            }

            let final_status = if draft_code.is_some() {
                "awaiting_confirm"
            } else {
                "completed"
            };
            let sess_note = match (&draft_code, forked_on_topic_shift) {
                (Some(c), _) => format!("Session {short_id} (turn {turn_num}) · draft awaiting /ok {c}"),
                (None, true) => format!("Forked fresh session {short_id} on topic shift"),
                (None, false) => format!("Saved turn {turn_num} in session {short_id}"),
            };
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: final_status,
                    trace_note: Some(&sess_note),
                    challenge_code: draft_code.as_deref(),
                    conversation_id: Some(&thread.id),
                    response_text: Some(&sent),
                    elapsed_ms: Some(outcome.elapsed_ms),
                    ..Default::default()
                },
            );
        }
        Err(err) => {
            let sent = send_cc_reply(
                state,
                &env.self_chat_jid,
                "ask error",
                &format!("Query failed: {err}"),
            )
            .await;
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "failed",
                    trace_note: Some(&err),
                    response_text: Some(&sent),
                    ..Default::default()
                },
            );
        }
    }
}

pub(super) async fn handle_ask_sessions(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    started: std::time::Instant,
) {
    let jid = &env.self_chat_jid;
    let threads: Vec<PersistedChatThread> = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.list_wa_chat_threads(12).ok())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|raw| serde_json::from_str::<PersistedChatThread>(&raw).ok())
        .filter(|t| !t.turns.is_empty())
        .collect();

    let body = if threads.is_empty() {
        "No WhatsApp `/ask` sessions saved yet.\nAsk anything with `/ask <question>`.".to_string()
    } else {
        let mut lines = vec![format!("**Saved WhatsApp `/ask` sessions** ({}):", threads.len())];
        for th in &threads {
            let ctx_badge = th
                .memory
                .as_ref()
                .and_then(|m| {
                    m.active_contacts
                        .first()
                        .cloned()
                        .or_else(|| {
                            m.active_docs.first().map(|p| {
                                Path::new(p)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(p.as_str())
                                    .to_string()
                            })
                        })
                })
                .map(|c| format!(" · ctx: {}", truncate_chars(&c, 22)))
                .unwrap_or_default();
            let clean_title = th.title.strip_prefix("[WA] ").unwrap_or(&th.title);
            lines.push(format!(
                "● `{}` [{}t{ctx_badge}] — {}",
                th.short_id(),
                th.turns.len(),
                truncate_chars(clean_title, 56)
            ));
        }
        lines.push(String::new());
        lines.push(
            "Continue: swipe-reply to any answer, `/ask -r <id> <q>`, or open `/history` in desktop TUI · Clean: `/ask clean <id|all>`"
                .into(),
        );
        lines.join("\n")
    };

    let sent = send_cc_reply(state, jid, "ask · sessions", &body).await;
    update_audit_entry(
        state,
        &env.message_id,
        AuditUpdate {
            status: "completed",
            response_text: Some(&sent),
            elapsed_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        },
    );
}

pub(super) async fn handle_ask_clean(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    target: String,
    started: std::time::Instant,
) {
    let jid = &env.self_chat_jid;
    let target_trim = target.trim();

    let resolved: Result<Vec<PersistedChatThread>, String> =
        if target_trim.eq_ignore_ascii_case("all") {
            state
                .db_reader
                .lock()
                .map_err(|_| "DB lock poisoned".to_string())
                .and_then(|db| db.list_wa_chat_threads(200))
                .map(|rows| {
                    rows.into_iter()
                        .filter_map(|r| serde_json::from_str::<PersistedChatThread>(&r).ok())
                        .collect()
                })
        } else {
            state
                .db_reader
                .lock()
                .map_err(|_| "DB lock poisoned".to_string())
                .and_then(|db| db.resolve_chat_thread_json(target_trim))
                .and_then(|raw| {
                    serde_json::from_str::<PersistedChatThread>(&raw)
                        .map_err(|e| format!("Corrupt chat JSON: {e}"))
                })
                .and_then(|th| {
                    if !th.id.starts_with("wa-") {
                        Err("Refusing to delete a desktop TUI chat via WhatsApp `/ask clean` (use `/history` in desktop TUI).".into())
                    } else {
                        Ok(vec![th])
                    }
                })
        };

    let targets = match resolved {
        Ok(t) => t,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "ask · clean", &err).await;
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "failed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
            return;
        }
    };

    if targets.is_empty() {
        let sent = send_cc_reply(
            state,
            jid,
            "ask · clean",
            "No saved WhatsApp `/ask` sessions to delete.",
        )
        .await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "completed",
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    }

    let short_ids: Vec<String> = targets.iter().map(|t| t.short_id().to_string()).collect();
    if let Ok(db) = state.db.lock() {
        for th in &targets {
            let _ = db.delete_chat_thread(&th.id);
            let _ = db.delete_artifact(&format!("chat:{}", th.id));
        }
        state.invalidate_recent_threads();
    }
    let msg = format!(
        "Deleted {} WhatsApp `/ask` session(s): `{}`",
        short_ids.len(),
        short_ids.join("`, `")
    );
    let sent = send_cc_reply(state, jid, "ask · clean", &msg).await;
    update_audit_entry(
        state,
        &env.message_id,
        AuditUpdate {
            status: "completed",
            response_text: Some(&sent),
            elapsed_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_turn(q: &str, a: &str) -> PersistedChatTurn {
        PersistedChatTurn {
            query: q.into(),
            answer: a.into(),
            route_label: "local".into(),
            model_label: "qwen2.5:3b".into(),
            elapsed_ms: Some(180),
            local_sources: vec![],
            web_sources: vec![],
            tool_steps: vec![],
            plan: None,
            local_images: vec![],
        }
    }

    #[test]
    fn sequential_continuous_turn_appends_while_topic_shift_forks_clean_session() {
        let mut mem1 = ConversationMemory::default();
        mem1.active_contacts.push("kiran papv3".into());
        mem1.record_turn("latest email from KIRAN", "Email arrived Dec 9.");

        let (thread1, forked1) = finalize_ask_thread(
            None,
            false,
            false,
            sample_turn("latest email from KIRAN", "Email arrived Dec 9."),
            mem1.clone(),
        );
        assert!(!forked1);
        assert!(thread1.id.starts_with("wa-"));
        assert_eq!(thread1.turns.len(), 1);

        // Continuous sequential follow-up appends onto `thread1` (`turn 2`)!
        let mut mem2 = mem1.clone();
        mem2.record_turn("what is their helpline?", "1800-555-0144");
        let (thread2, forked2) = finalize_ask_thread(
            Some(thread1.clone()),
            false,
            true,
            sample_turn("what is their helpline?", "1800-555-0144"),
            mem2.clone(),
        );
        assert!(!forked2);
        assert_eq!(thread2.id, thread1.id);
        assert_eq!(thread2.turns.len(), 2);

        // Unrelated sequential topic (`context_continuous == false`) forks a clean new session
        // with isolated 1-turn memory, leaving `thread2` unpolluted!
        let mut mem3 = mem2.clone();
        mem3.reset_focus_for_topic_shift();
        mem3.active_docs.push("/home/user/lattice.md".into());
        mem3.record_turn("summarize lattice paper", "Bounded semilattice.");
        let (thread3, forked3) = finalize_ask_thread(
            Some(thread2.clone()),
            false,
            false,
            sample_turn("summarize lattice paper", "Bounded semilattice."),
            mem3,
        );
        assert!(forked3);
        assert_ne!(thread3.id, thread2.id);
        assert_eq!(thread3.turns.len(), 1);
        assert_eq!(
            thread3.memory.as_ref().unwrap().turns.len(),
            1,
            "Forked session must not inherit unrelated prior Q&A turns"
        );

        // Explicit swipe-reply (`explicit_resume == true`) onto `thread2` ALWAYS appends to `thread2`!
        let mut mem_reply = thread2.memory.clone().unwrap();
        mem_reply.record_turn("draft a thank you reply", "Draft ready.");
        let (resumed, forked_resume) = finalize_ask_thread(
            Some(thread2.clone()),
            true,
            false,
            sample_turn("draft a thank you reply", "Draft ready."),
            mem_reply,
        );
        assert!(!forked_resume);
        assert_eq!(resumed.id, thread2.id);
        assert_eq!(resumed.turns.len(), 3);

        // WhatsApp-formatted `/ask` reply bubble preserves swipe-reply session extraction!
        let short_id = resumed.short_id();
        let wa_bubble = crate::command_centre::format_redacted_reply(
            &format!("local [{short_id}] · qwen2.5:3b · 1.2s"),
            &format!(
                "### Latest Email\nFrom **KIRAN** with [Portal](https://example.com).\n\n---\n**Chat Session:** `{short_id}` · *turn 3* · *reply directly to follow up*"
            ),
        );
        assert!(wa_bubble.contains("*Latest Email*"));
        assert!(wa_bubble.contains("*KIRAN*"));
        assert!(wa_bubble.contains("*Portal* — https://example.com"));
        assert_eq!(
            extract_ask_session_from_quoted_reply(&wa_bubble).as_deref(),
            Some(short_id)
        );
    }
}
