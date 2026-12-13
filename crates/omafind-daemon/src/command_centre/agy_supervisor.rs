//! Managed Antigravity CLI (`agy`) session supervisor for the WhatsApp Command Centre.
//!
//! Responsibilities:
//! - Structured `--output-format stream-json` supervision capturing `conversation_id`, model,
//!   live tool execution steps (streamed into `remote_audit_log` / TUI `/audit`), and partial text.
//! - Multi-turn session continuity via WhatsApp swipe-reply, `-c` (`--continue`), or `-r <id>`
//!   (`--conversation <uuid>`), backed by encrypted SQLCipher `remote_agy_sessions`.
//! - Safe disk hygiene via `--ephemeral` and `/agy clean <id|all>` (`agy conversations clean --yes`),
//!   strictly scoped to remote-spawned session UUIDs so desktop `agy` sessions are never touched.
//! - Per-workspace (`cwd`) async mutex serialization so concurrent `/agy` tasks never collide on
//!   files or git state in the same repository.
//! - Two-phase graceful process-group shutdown (`SIGTERM` -> 4s grace -> `SIGKILL`).

use super::executors::{
    drain_pipe_bounded, issue_and_announce_challenge, resolve_working_dir, truncate_chars,
};
use super::gate::PendingAction;
use super::parser::{extract_agy_session_from_quoted_reply, AgySessionTarget};
use super::{
    audit_cc, notify_desktop, send_cc_reply, send_cc_reply_with_id, update_audit_entry, AuditUpdate,
};
use crate::agy_planner::{find_agy_binary, scrub_sensitive_child_env};
use crate::state::DaemonState;
use omafind_connectors::whatsapp::SelfCommandEnvelope;
use omafind_core::db::RemoteAgySessionRecord;
use omafind_core::paths::home_dir;
use omafind_core::util::unix_secs;
use serde_json::Value;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

const SIGTERM_GRACE: Duration = Duration::from_secs(4);
const PROGRESS_NOTICE_DELAY: Duration = Duration::from_secs(3);
const MAX_STDERR_BYTES: usize = 32 * 1024;

#[derive(Debug, Clone)]
pub(super) struct AgyRequestInput {
    pub prompt: String,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub plan_only: bool,
    pub ephemeral: bool,
    pub session_target: AgySessionTarget,
}

#[derive(Debug, Clone)]
pub(super) struct ConfirmedAgyInput {
    pub prompt: String,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub resume_id: Option<String>,
    pub plan_only: bool,
    pub ephemeral: bool,
}

#[derive(Debug, Clone)]
pub(super) struct AgyExecParams {
    pub prompt: String,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub plan_only: bool,
    pub ephemeral: bool,
    pub resume_session: Option<RemoteAgySessionRecord>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum ParsedAgyEvent {
    Init {
        conversation_id: String,
        model: String,
    },
    ToolStepDone {
        conversation_id: Option<String>,
        tool_name: String,
        arg_summary: String,
        duration_secs: Option<f64>,
    },
    AgentTextDelta {
        conversation_id: Option<String>,
        delta: String,
    },
    Result {
        conversation_id: String,
        ok: bool,
        response: String,
        error: Option<String>,
        duration_secs: Option<f64>,
    },
    Error {
        message: String,
    },
    Other,
}

/// Sends `SIGTERM` to the entire Unix process group first, giving `agy` (or shell children) up to
/// 4 seconds to flush conversation transcripts and clean up locks before escalating to `SIGKILL`.
pub(super) async fn terminate_process_group_gracefully(child: &mut Child, pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(p) = pid.filter(|&id| id > 1) {
        unsafe {
            let _ = libc::kill(-(p as i32), libc::SIGTERM);
        }
    }

    if tokio::time::timeout(SIGTERM_GRACE, child.wait())
        .await
        .is_ok()
    {
        return;
    }

    #[cfg(unix)]
    if let Some(p) = pid.filter(|&id| id > 1) {
        unsafe {
            let _ = libc::kill(-(p as i32), libc::SIGKILL);
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn short_path(path: &str) -> String {
    let home = home_dir();
    let hs = home.to_string_lossy();
    if let Some(rest) = path.strip_prefix(hs.as_ref()) {
        if rest.is_empty() {
            "~".into()
        } else if rest.starts_with('/') {
            format!("~{rest}")
        } else {
            path.to_string()
        }
    } else {
        path.to_string()
    }
}

fn short_conv_id(cid: &str) -> &str {
    cid.split('-')
        .next()
        .filter(|s| s.len() >= 6)
        .unwrap_or_else(|| &cid[..cid.len().min(8)])
}

/// Pure parser for a single NDJSON line emitted by `agy --output-format stream-json`.
pub(crate) fn parse_agy_stream_line(raw_line: &str) -> ParsedAgyEvent {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return ParsedAgyEvent::Other;
    }
    let Ok(ev) = serde_json::from_str::<Value>(trimmed) else {
        return ParsedAgyEvent::Other;
    };
    let event_name = ev
        .get("event")
        .and_then(Value::as_str)
        .or_else(|| ev.get("type").and_then(Value::as_str))
        .unwrap_or("");

    match event_name {
        "init" => {
            let cid = ev
                .get("conversation_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let model = ev
                .pointer("/init/model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            ParsedAgyEvent::Init {
                conversation_id: cid,
                model,
            }
        }
        "step_update" => {
            let su = ev.get("step_update").or_else(|| ev.get("step")).unwrap_or(&ev);
            let cid = su
                .get("conversation_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let step_type = su
                .get("step_type")
                .or_else(|| su.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let state = su.get("state").and_then(Value::as_str).unwrap_or("");

            if step_type == "tool" && state.eq_ignore_ascii_case("DONE") {
                let tool_name = su
                    .get("tool_name")
                    .or_else(|| su.pointer("/tool_info/name"))
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let params = su.pointer("/tool_info/parameters");
                let arg_summary = summarize_tool_params(&tool_name, params);
                let duration_secs = su.get("duration_seconds").and_then(Value::as_f64);
                return ParsedAgyEvent::ToolStepDone {
                    conversation_id: cid,
                    tool_name,
                    arg_summary,
                    duration_secs,
                };
            }

            if step_type == "agent_response" {
                if let Some(delta) = su.get("text_delta").and_then(Value::as_str) {
                    if !delta.is_empty() {
                        return ParsedAgyEvent::AgentTextDelta {
                            conversation_id: cid,
                            delta: delta.to_string(),
                        };
                    }
                }
            }
            ParsedAgyEvent::Other
        }
        "result" => {
            let res = ev.get("result").unwrap_or(&ev);
            let cid = res
                .get("conversation_id")
                .or_else(|| ev.get("conversation_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let status = res
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("SUCCESS");
            let ok = status.eq_ignore_ascii_case("SUCCESS");
            let response = res
                .get("response")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let error = res
                .get("error")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let duration_secs = res.get("duration_seconds").and_then(Value::as_f64);
            ParsedAgyEvent::Result {
                conversation_id: cid,
                ok,
                response,
                error,
                duration_secs,
            }
        }
        "error" => {
            let msg = ev
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown agy error")
                .to_string();
            ParsedAgyEvent::Error { message: msg }
        }
        _ => ParsedAgyEvent::Other,
    }
}

fn summarize_tool_params(_tool_name: &str, params: Option<&Value>) -> String {
    let Some(p) = params else {
        return String::new();
    };
    for key in [
        "toolSummary",
        "CommandLine",
        "Path",
        "TargetFile",
        "SearchPath",
        "Query",
        "query",
        "Pattern",
        "Url",
        "Role",
    ] {
        if let Some(v) = p.get(key).and_then(Value::as_str).map(str::trim) {
            if !v.is_empty() {
                if matches!(key, "Path" | "TargetFile" | "SearchPath") {
                    let base = Path::new(v)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(v);
                    return truncate_chars(base, 64);
                }
                let one_line = v.split_whitespace().collect::<Vec<_>>().join(" ");
                return truncate_chars(&one_line, 72);
            }
        }
    }
    String::new()
}

pub(super) async fn handle_agy_sessions(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let sessions = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.list_remote_agy_sessions(12, false).ok())
        .unwrap_or_default();

    let body = if sessions.is_empty() {
        "No active WhatsApp `agy` sessions recorded yet.\nStart one with `/agy [--plan] <task>`."
            .to_string()
    } else {
        let mut lines = vec![format!("**Managed WhatsApp `agy` sessions** ({}):", sessions.len())];
        for s in &sessions {
            let icon = match s.status.as_str() {
                "running" => "◐",
                "idle" => "●",
                "failed" | "timed_out" | "killed" => "✗",
                _ => "•",
            };
            lines.push(format!(
                "{icon} `{}` [{} · {}t · {}] `{}` — {}",
                s.short_id(),
                s.mode,
                s.turn_count,
                s.status,
                short_path(&s.cwd),
                truncate_chars(&s.title, 60)
            ));
        }
        lines.push(String::new());
        lines.push(
            "Resume: `/agy -r <id> <msg>` (or `/agy -c <msg>`) · Clean: `/agy clean <id|all>`"
                .into(),
        );
        lines.join("\n")
    };

    let sent = send_cc_reply(state, jid, "agy · sessions", &body).await;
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

pub(super) async fn handle_agy_clean(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    target: String,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let Some(agy_bin) = find_agy_binary() else {
        let sent = send_cc_reply(state, jid, "agy error", "`agy` binary not found in PATH.").await;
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
    };

    let target_trim = target.trim();
    let resolved: Result<Vec<RemoteAgySessionRecord>, String> = if target_trim.eq_ignore_ascii_case("all") {
        state
            .db_reader
            .lock()
            .map_err(|_| "DB lock poisoned".to_string())
            .and_then(|db| db.list_remote_agy_sessions(200, false))
            .map(|list| list.into_iter().filter(|s| s.status != "running").collect())
    } else {
        state
            .db_reader
            .lock()
            .map_err(|_| "DB lock poisoned".to_string())
            .and_then(|db| db.resolve_remote_agy_session(target_trim))
            .and_then(|rec| {
                if rec.status == "running" {
                    Err(format!(
                        "Session `{}` is currently running — terminate its job via `/kill` first.",
                        rec.short_id()
                    ))
                } else {
                    Ok(vec![rec])
                }
            })
    };

    let targets = match resolved {
        Ok(t) => t,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "agy · clean", &err).await;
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
            "agy · clean",
            "No idle remote `agy` sessions to clean.",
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

    let ids: Vec<String> = targets.iter().map(|s| s.conversation_id.clone()).collect();
    let short_ids: Vec<String> = targets.iter().map(|s| s.short_id().to_string()).collect();

    let out = Command::new(&agy_bin)
        .args(["conversations", "clean", "--yes"])
        .args(&ids)
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .output()
        .await;

    match out {
        Ok(o) => {
            if let Ok(db) = state.db.lock() {
                let _ = db.mark_remote_agy_sessions_cleaned(&ids);
            }
            let stdout_s = String::from_utf8_lossy(&o.stdout);
            let reclaimed_line = stdout_s
                .lines()
                .rev()
                .find(|l| l.contains("Deleted") || l.contains("No conversations"))
                .unwrap_or("Cleaned conversation state.");
            let msg = format!(
                "Cleaned {} remote `agy` session(s): `{}`\n{}",
                short_ids.len(),
                short_ids.join("`, `"),
                reclaimed_line.trim()
            );
            audit_cc(
                state,
                "remote_agy_clean",
                &format!("count={} ids={}", ids.len(), short_ids.join(",")),
            );
            let sent = send_cc_reply(state, jid, "agy · clean", &msg).await;
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    trace_note: Some(reclaimed_line.trim()),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        Err(e) => {
            let err = format!("Failed invoking `agy conversations clean`: {e}");
            let sent = send_cc_reply(state, jid, "agy error", &err).await;
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "failed",
                    trace_note: Some(&err),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
    }
}

fn resolve_target_session(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    explicit_cwd: Option<&Path>,
    target: &AgySessionTarget,
) -> Result<Option<RemoteAgySessionRecord>, String> {
    let cwd_str = explicit_cwd.map(|p| p.to_string_lossy().into_owned());
    match target {
        AgySessionTarget::ForceNew => Ok(None),
        AgySessionTarget::ResumeId(id_or_prefix) => state
            .db_reader
            .lock()
            .map_err(|_| "DB lock poisoned".to_string())?
            .resolve_remote_agy_session(id_or_prefix)
            .map(Some),
        AgySessionTarget::ContinueLast => {
            let found = state
                .db_reader
                .lock()
                .map_err(|_| "DB lock poisoned".to_string())?
                .latest_continuable_remote_agy_session(cwd_str.as_deref())?;
            match found {
                Some(rec) => Ok(Some(rec)),
                None => Err(
                    "No active `/agy` session to continue (start one with `/agy <task>` or inspect `/agy sessions`)."
                        .into(),
                ),
            }
        }
        AgySessionTarget::Auto => {
            let stanza_cid = env.quoted_stanza_id.as_deref().and_then(|sid| {
                state
                    .db_reader
                    .lock()
                    .ok()
                    .and_then(|db| db.get_kv(&format!("wa_reply_agy:{sid}")).ok().flatten())
            });
            if let Some(quoted_id) = stanza_cid.or_else(|| {
                env.quoted_text
                    .as_deref()
                    .and_then(extract_agy_session_from_quoted_reply)
            }) {
                let rec = state
                    .db_reader
                    .lock()
                    .map_err(|_| "DB lock poisoned".to_string())?
                    .resolve_remote_agy_session(&quoted_id)?;
                return Ok(Some(rec));
            }
            Ok(None)
        }
    }
}

pub(super) async fn handle_agy_request(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    input: AgyRequestInput,
) {
    let AgyRequestInput {
        prompt,
        cwd,
        model,
        plan_only,
        ephemeral,
        session_target,
    } = input;
    let jid = &env.self_chat_jid;
    if !state.config.remote.enable_agy {
        let sent = send_cc_reply(
            state,
            jid,
            "agy disabled",
            "`/agy` is disabled (`enable_agy = false` under `[remote]` in ~/.config/omafind/config.toml).",
        )
        .await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "failed",
                response_text: Some(&sent),
                ..Default::default()
            },
        );
        return;
    }
    if find_agy_binary().is_none() {
        let sent = send_cc_reply(
            state,
            jid,
            "agy unavailable",
            "`agy` CLI binary was not found in PATH.",
        )
        .await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "failed",
                response_text: Some(&sent),
                ..Default::default()
            },
        );
        return;
    }

    let explicit_workdir = match cwd.as_deref() {
        Some(raw) => match resolve_working_dir(Some(raw), &state.config.remote.default_cwd) {
            Ok(d) => Some(d),
            Err(err) => {
                let sent = send_cc_reply(state, jid, "agy error", &err).await;
                update_audit_entry(
                    state,
                    &env.message_id,
                    AuditUpdate {
                        status: "failed",
                        response_text: Some(&sent),
                        ..Default::default()
                    },
                );
                return;
            }
        },
        None => None,
    };

    let resume_session =
        match resolve_target_session(state, env, explicit_workdir.as_deref(), &session_target) {
            Ok(s) => s,
            Err(err) => {
                let sent = send_cc_reply(state, jid, "agy · session", &err).await;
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

    // Inherit the resumed session's saved working directory unless `--cwd` was explicitly passed.
    let effective_cwd_str = cwd.or_else(|| resume_session.as_ref().map(|s| s.cwd.clone()));
    if let Err(err) =
        resolve_working_dir(effective_cwd_str.as_deref(), &state.config.remote.default_cwd)
    {
        let sent = send_cc_reply(state, jid, "agy error", &err).await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "failed",
                response_text: Some(&sent),
                ..Default::default()
            },
        );
        return;
    }

    if let Some(ref s) = resume_session {
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: if plan_only { "running" } else { "awaiting_confirm" },
                trace_note: Some(&format!(
                    "Resuming session {} (turn {})",
                    s.short_id(),
                    s.turn_count + 1
                )),
                conversation_id: Some(&s.conversation_id),
                ..Default::default()
            },
        );
    }

    // Read-only `/agy --plan` executes immediately inside `--mode plan --sandbox`.
    if plan_only {
        execute_agy_task(
            state,
            &env.message_id,
            jid,
            AgyExecParams {
                prompt,
                cwd: effective_cwd_str,
                model,
                plan_only: true,
                ephemeral,
                resume_session,
            },
        )
        .await;
        return;
    }

    let cwd_display = effective_cwd_str
        .as_deref()
        .map(short_path)
        .unwrap_or_else(|| state.config.remote.default_cwd.clone());
    let sess_tag = resume_session
        .as_ref()
        .map(|s| format!(" · resume {}", s.short_id()))
        .unwrap_or_default();
    let summary = format!(
        "/agy [cwd: {cwd_display}{sess_tag}] {}",
        truncate_chars(&prompt, 120)
    );
    issue_and_announce_challenge(
        state,
        env,
        "confirm /agy",
        summary,
        PendingAction::Agy {
            prompt,
            cwd: effective_cwd_str,
            model,
            resume_id: resume_session.map(|s| s.conversation_id),
            plan_only: false,
            ephemeral,
        },
    )
    .await;
}

pub(super) async fn execute_confirmed_agy(
    state: &Arc<DaemonState>,
    audit_id: &str,
    jid: &str,
    input: ConfirmedAgyInput,
) {
    let ConfirmedAgyInput {
        prompt,
        cwd,
        model,
        resume_id,
        plan_only,
        ephemeral,
    } = input;
    let resume_session = resume_id.and_then(|id| {
        state
            .db_reader
            .lock()
            .ok()
            .and_then(|db| db.resolve_remote_agy_session(&id).ok())
    });
    execute_agy_task(
        state,
        audit_id,
        jid,
        AgyExecParams {
            prompt,
            cwd,
            model,
            plan_only,
            ephemeral,
            resume_session,
        },
    )
    .await;
}

pub(super) async fn execute_agy_task(
    state: &Arc<DaemonState>,
    audit_id: &str,
    jid: &str,
    params: AgyExecParams,
) {
    let Some(agy_bin) = find_agy_binary() else {
        let sent = send_cc_reply(state, jid, "agy error", "`agy` binary not found in PATH.").await;
        update_audit_entry(
            state,
            audit_id,
            AuditUpdate {
                status: "failed",
                response_text: Some(&sent),
                ..Default::default()
            },
        );
        return;
    };
    let workdir = match resolve_working_dir(params.cwd.as_deref(), &state.config.remote.default_cwd)
    {
        Ok(d) => d,
        Err(e) => {
            let sent = send_cc_reply(state, jid, "agy error", &e).await;
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: "failed",
                    response_text: Some(&sent),
                    ..Default::default()
                },
            );
            return;
        }
    };
    let canon_workdir = std::fs::canonicalize(&workdir).unwrap_or_else(|_| workdir.clone());
    let cwd_str = canon_workdir.to_string_lossy().into_owned();
    let cwd_short = short_path(&cwd_str);

    // Serialize concurrent `/agy` tasks targeting the same canonical repository.
    let ws_mutex = state.command_centre.workspace_lock(&canon_workdir);
    let _ws_guard = match Arc::clone(&ws_mutex).try_lock_owned() {
        Ok(g) => g,
        Err(_) => {
            let wait_note = format!("Queued behind active /agy session in {cwd_short}");
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: "running",
                    trace_note: Some(&wait_note),
                    ..Default::default()
                },
            );
            ws_mutex.lock_owned().await
        }
    };

    let bounded_timeout = state.config.remote.default_timeout_secs.clamp(15, 3600);
    let mut cmd = Command::new(&agy_bin);
    let chosen_model = params
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let m = state.config.remote.agy_model.trim();
            (!m.is_empty()).then_some(m)
        });
    if let Some(m) = chosen_model {
        cmd.args(["--model", m]);
    }

    let mode_tag = if params.plan_only {
        cmd.args(["--mode", "plan", "--sandbox"]);
        "plan"
    } else if state.config.remote.agy_skip_permissions {
        cmd.arg("--dangerously-skip-permissions");
        "edit"
    } else if state.config.remote.agy_sandbox {
        // `--mode auto --sandbox` runs autonomously inside Antigravity's OS terminal sandbox
        // without deadlocking on non-interactive TTY permission prompts!
        cmd.args(["--mode", "auto", "--sandbox"]);
        "edit"
    } else {
        cmd.args(["--mode", "accept-edits"]);
        "edit"
    };

    let mut known_conv_id = params
        .resume_session
        .as_ref()
        .map(|s| s.conversation_id.clone());
    let next_turn = params
        .resume_session
        .as_ref()
        .map(|s| s.turn_count + 1)
        .unwrap_or(1);
    let session_created_at = params
        .resume_session
        .as_ref()
        .map(|s| s.created_at)
        .unwrap_or_else(unix_secs);
    let session_title = params
        .resume_session
        .as_ref()
        .map(|s| s.title.clone())
        .unwrap_or_else(|| truncate_chars(&params.prompt, 100));

    if let Some(ref cid) = known_conv_id {
        cmd.args(["--conversation", cid]);
    }

    cmd.args([
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--print-timeout",
        &format!("{bounded_timeout}s"),
        "--print",
        &params.prompt,
    ])
    .current_dir(&canon_workdir)
    .env("NO_COLOR", "1")
    .env("TERM", "dumb")
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    scrub_sensitive_child_env(&mut cmd);

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let summary = format!("{} (in {cwd_short})", truncate_chars(&params.prompt, 80));
    if !params.plan_only {
        notify_desktop(state, "normal", "Executing WhatsApp /agy Task", &summary);
    }
    audit_cc(
        state,
        "remote_agy_exec",
        &format!(
            "plan_only={} resume={} ephemeral={} cwd={} prompt_len={}",
            params.plan_only,
            known_conv_id.as_deref().unwrap_or("new"),
            params.ephemeral,
            canon_workdir.display(),
            params.prompt.len()
        ),
    );

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let err = format!("Failed spawning `agy`: {e}");
            let sent = send_cc_reply(state, jid, "agy error", &err).await;
            update_audit_entry(
                state,
                audit_id,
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

    let child_pid = child.id();
    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            let _ = child.kill().await;
            return;
        }
    };
    let stderr = match child.stderr.take() {
        Some(s) => s,
        None => {
            let _ = child.kill().await;
            return;
        }
    };

    let (job_id, mut cancel_rx) = state
        .command_centre
        .gate
        .register_job("agy", summary.clone());
    update_audit_entry(
        state,
        audit_id,
        AuditUpdate {
            status: "running",
            trace_note: Some(&format!("Spawned job {job_id} (agy · {mode_tag} · {cwd_short})")),
            job_id: Some(&job_id),
            conversation_id: known_conv_id.as_deref(),
            ..Default::default()
        },
    );

    let done_flag = Arc::new(AtomicBool::new(false));
    {
        let st_notice = Arc::clone(state);
        let jid_notice = jid.to_string();
        let job_notice = job_id.clone();
        let sum_notice = truncate_chars(&summary, 90);
        let done_c = Arc::clone(&done_flag);
        tokio::spawn(async move {
            tokio::time::sleep(PROGRESS_NOTICE_DELAY).await;
            if !done_c.load(Ordering::Acquire) {
                send_cc_reply(
                    &st_notice,
                    &jid_notice,
                    &format!("running · {job_notice}"),
                    &format!("▶ `agy` running: {sum_notice}\nSend `/kill {job_notice}` to abort."),
                )
                .await;
            }
        });
    }

    let stderr_task = tokio::spawn(drain_pipe_bounded(stderr, MAX_STDERR_BYTES));
    let started = Instant::now();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(bounded_timeout + 5);

    let mut lines = BufReader::new(stdout).lines();
    let mut active_model = chosen_model.unwrap_or("").to_string();
    let mut streamed_text = String::new();
    let mut final_result: Option<(bool, String, Option<String>)> = None;
    let mut non_json_lines: Vec<String> = Vec::new();

    enum RunStop {
        Eof,
        TimedOut,
        Killed,
    }

    let stop_reason = loop {
        tokio::select! {
            biased;
            _ = cancel_rx.changed() => {
                done_flag.store(true, Ordering::Release);
                terminate_process_group_gracefully(&mut child, child_pid).await;
                break RunStop::Killed;
            }
            _ = tokio::time::sleep_until(deadline) => {
                done_flag.store(true, Ordering::Release);
                terminate_process_group_gracefully(&mut child, child_pid).await;
                break RunStop::TimedOut;
            }
            line_res = lines.next_line() => {
                match line_res {
                    Ok(Some(line)) => {
                        match parse_agy_stream_line(&line) {
                            ParsedAgyEvent::Init { conversation_id, model } => {
                                if !model.is_empty() {
                                    active_model = model;
                                }
                                if !conversation_id.is_empty() {
                                    let is_first_init = known_conv_id.is_none();
                                    known_conv_id = Some(conversation_id.clone());
                                    let short = short_conv_id(&conversation_id);
                                    let init_note = if is_first_init {
                                        if active_model.is_empty() {
                                            format!("Session {short} initialized")
                                        } else {
                                            format!("Session {short} initialized ({active_model})")
                                        }
                                    } else {
                                        format!("Session {short} attached (turn {next_turn})")
                                    };
                                    update_audit_entry(
                                        state,
                                        audit_id,
                                        AuditUpdate {
                                            status: "running",
                                            trace_note: Some(&init_note),
                                            conversation_id: Some(&conversation_id),
                                            ..Default::default()
                                        },
                                    );
                                    upsert_session_snapshot(
                                        state,
                                        &conversation_id,
                                        &cwd_str,
                                        &session_title,
                                        &active_model,
                                        mode_tag,
                                        "running",
                                        next_turn,
                                        &job_id,
                                        audit_id,
                                        session_created_at,
                                    );
                                }
                            }
                            ParsedAgyEvent::ToolStepDone {
                                conversation_id,
                                tool_name,
                                arg_summary,
                                duration_secs,
                            } => {
                                if known_conv_id.is_none() {
                                    known_conv_id = conversation_id;
                                }
                                let dur = duration_secs
                                    .map(|s| {
                                        if s >= 1.0 {
                                            format!(" ({s:.1}s)")
                                        } else {
                                            format!(" ({:.0}ms)", s * 1000.0)
                                        }
                                    })
                                    .unwrap_or_default();
                                let step_note = if arg_summary.is_empty() {
                                    format!("✓ {tool_name}{dur}")
                                } else {
                                    format!("✓ {tool_name}: {arg_summary}{dur}")
                                };
                                update_audit_entry(
                                    state,
                                    audit_id,
                                    AuditUpdate {
                                        status: "running",
                                        trace_note: Some(&step_note),
                                        conversation_id: known_conv_id.as_deref(),
                                        ..Default::default()
                                    },
                                );
                            }
                            ParsedAgyEvent::AgentTextDelta { conversation_id, delta } => {
                                if known_conv_id.is_none() {
                                    known_conv_id = conversation_id;
                                }
                                if streamed_text.len() < 48 * 1024 {
                                    streamed_text.push_str(&delta);
                                }
                            }
                            ParsedAgyEvent::Result {
                                conversation_id,
                                ok,
                                response,
                                error,
                                ..
                            } => {
                                if !conversation_id.is_empty() {
                                    known_conv_id = Some(conversation_id);
                                }
                                final_result = Some((ok, response, error));
                            }
                            ParsedAgyEvent::Error { message } => {
                                update_audit_entry(
                                    state,
                                    audit_id,
                                    AuditUpdate {
                                        status: "running",
                                        trace_note: Some(&format!("✗ {message}")),
                                        ..Default::default()
                                    },
                                );
                            }
                            ParsedAgyEvent::Other => {
                                let t = line.trim();
                                if !t.is_empty() && !t.starts_with('{') && non_json_lines.len() < 20 {
                                    non_json_lines.push(t.to_string());
                                }
                            }
                        }
                    }
                    Ok(None) | Err(_) => break RunStop::Eof,
                }
            }
        }
    };

    done_flag.store(true, Ordering::Release);
    let exit_code = match stop_reason {
        RunStop::Eof => match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
            Ok(Ok(status)) => status.code().unwrap_or(-1),
            Ok(Err(_)) => -1,
            Err(_) => {
                terminate_process_group_gracefully(&mut child, child_pid).await;
                -1
            }
        },
        RunStop::TimedOut | RunStop::Killed => -1,
    };
    state.command_centre.gate.finish_job(&job_id);

    let stderr_bytes = tokio::time::timeout(Duration::from_secs(5), stderr_task)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    let stderr_text = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let badge_base = match (params.plan_only, known_conv_id.as_deref()) {
        (true, Some(cid)) if !params.ephemeral => {
            format!("agy · plan [{}]", short_conv_id(cid))
        }
        (false, Some(cid)) if !params.ephemeral => {
            format!("agy [{}]", short_conv_id(cid))
        }
        (true, _) => "agy · plan".to_string(),
        (false, _) => "agy".to_string(),
    };

    // Handle optional `--ephemeral` auto-clean before formatting the footer.
    let mut cleaned_ephemeral = false;
    if params.ephemeral {
        if let Some(ref cid) = known_conv_id {
            let _ = Command::new(&agy_bin)
                .args(["conversations", "clean", "--yes", cid])
                .env("NO_COLOR", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
            cleaned_ephemeral = true;
        }
    }

    let footer = build_session_footer(
        known_conv_id.as_deref(),
        next_turn,
        &cwd_short,
        cleaned_ephemeral,
    );

    let (audit_status, session_status, badge, mut reply_body, end_note) = match stop_reason {
        RunStop::Killed => (
            "killed",
            "killed",
            format!("{badge_base} · killed"),
            format!(
                "Terminated by `/kill`.\n\n{}",
                best_available_body(&streamed_text, &non_json_lines, &stderr_text)
            ),
            "Terminated gracefully via /kill".to_string(),
        ),
        RunStop::TimedOut => (
            "timed_out",
            "timed_out",
            format!("{badge_base} · timed out ({bounded_timeout}s)"),
            format!(
                "Terminated after {bounded_timeout}s timeout.\n\n{}",
                best_available_body(&streamed_text, &non_json_lines, &stderr_text)
            ),
            format!("Timed out after {bounded_timeout}s"),
        ),
        RunStop::Eof => match final_result {
            Some((true, resp, _)) => {
                let body = if !resp.is_empty() {
                    resp
                } else {
                    best_available_body(&streamed_text, &non_json_lines, &stderr_text)
                };
                (
                    "completed",
                    "idle",
                    format!("{badge_base} · ✓ {:.1}s", elapsed_ms as f64 / 1000.0),
                    body,
                    format!("Completed turn {next_turn} in {:.1}s", elapsed_ms as f64 / 1000.0),
                )
            }
            Some((false, resp, err_opt)) => {
                let err_msg = err_opt.unwrap_or_else(|| "agy reported ERROR".into());
                let body = if !resp.is_empty() {
                    format!("{resp}\n\nError: {err_msg}")
                } else if !stderr_text.is_empty() && !err_msg.contains(&stderr_text) {
                    format!("{err_msg}\n\n{stderr_text}")
                } else {
                    err_msg.clone()
                };
                (
                    "failed",
                    "failed",
                    format!("{badge_base} · ✗ {:.1}s", elapsed_ms as f64 / 1000.0),
                    body,
                    format!("Failed: {}", truncate_chars(&err_msg, 100)),
                )
            }
            None => {
                let ok = exit_code == 0;
                (
                    if ok { "completed" } else { "failed" },
                    if ok { "idle" } else { "failed" },
                    format!(
                        "{badge_base} · {} exit {exit_code} · {:.1}s",
                        if ok { "✓" } else { "✗" },
                        elapsed_ms as f64 / 1000.0
                    ),
                    best_available_body(&streamed_text, &non_json_lines, &stderr_text),
                    format!("Exited with status {exit_code}"),
                )
            }
        },
    };

    if !footer.is_empty() {
        reply_body.push_str("\n\n");
        reply_body.push_str(&footer);
    }

    if let Some(ref cid) = known_conv_id {
        let final_sess_status = if cleaned_ephemeral {
            "cleaned"
        } else {
            session_status
        };
        upsert_session_snapshot(
            state,
            cid,
            &cwd_str,
            &session_title,
            &active_model,
            mode_tag,
            final_sess_status,
            next_turn,
            &job_id,
            audit_id,
            session_created_at,
        );
    }

    let (sent, sent_msg_id) = send_cc_reply_with_id(state, jid, &badge, &reply_body).await;
    if !cleaned_ephemeral {
        if let (Some(ref cid), Some(ref wa_id)) = (&known_conv_id, &sent_msg_id) {
            if let Ok(db) = state.db.lock() {
                let _ = db.set_kv(&format!("wa_reply_agy:{wa_id}"), cid);
            }
        }
    }
    update_audit_entry(
        state,
        audit_id,
        AuditUpdate {
            status: audit_status,
            trace_note: Some(&end_note),
            conversation_id: known_conv_id.as_deref(),
            response_text: Some(&sent),
            elapsed_ms: Some(elapsed_ms),
            ..Default::default()
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn upsert_session_snapshot(
    state: &DaemonState,
    conversation_id: &str,
    cwd: &str,
    title: &str,
    model: &str,
    mode: &str,
    status: &str,
    turn_count: u32,
    job_id: &str,
    audit_id: &str,
    created_at: i64,
) {
    let rec = RemoteAgySessionRecord {
        conversation_id: conversation_id.to_string(),
        cwd: cwd.to_string(),
        title: title.to_string(),
        model: model.to_string(),
        mode: mode.to_string(),
        status: status.to_string(),
        turn_count,
        last_job_id: Some(job_id.to_string()),
        last_audit_id: Some(audit_id.to_string()),
        created_at,
        updated_at: unix_secs(),
    };
    if let Ok(db) = state.db.lock() {
        let _ = db.upsert_remote_agy_session(&rec);
    }
}

fn best_available_body(
    streamed_text: &str,
    non_json_lines: &[String],
    stderr_text: &str,
) -> String {
    if !streamed_text.trim().is_empty() {
        return streamed_text.trim().to_string();
    }
    if !non_json_lines.is_empty() {
        return non_json_lines.join("\n");
    }
    if !stderr_text.is_empty() {
        return format!("[stderr]\n{stderr_text}");
    }
    "(no output)".into()
}

fn build_session_footer(
    conversation_id: Option<&str>,
    turn_count: u32,
    cwd_short: &str,
    cleaned_ephemeral: bool,
) -> String {
    let Some(cid) = conversation_id.filter(|s| !s.is_empty()) else {
        return String::new();
    };
    if cleaned_ephemeral {
        return format!(
            "---\n**Agy Session:** `{}` · *ephemeral (cleaned from disk)*",
            short_conv_id(cid)
        );
    }
    let short = short_conv_id(cid);
    format!(
        "---\n**Agy Session:** `{short}` · *turn {turn_count}* · `{cwd_short}`\n*Reply directly to continue* (`--plan` for read-only) · Desktop: `agy -r {cid}`"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_agy_stream_json_init_tool_delta_and_result_events() {
        let init_line = r#"{"event":"init","conversation_id":"68f2e6cc-abf7-4b22-9056-fb64bd2c9682","init":{"model":"Gemini 4 Carbon (High)","cwd":"/tmp"}}"#;
        assert_eq!(
            parse_agy_stream_line(init_line),
            ParsedAgyEvent::Init {
                conversation_id: "68f2e6cc-abf7-4b22-9056-fb64bd2c9682".into(),
                model: "Gemini 4 Carbon (High)".into(),
            }
        );

        let tool_done = r#"{"event":"step_update","step_update":{"conversation_id":"68f2e6cc-abf7-4b22-9056-fb64bd2c9682","step_index":2,"state":"DONE","step_type":"tool","tool_name":"run_command","duration_seconds":0.714,"tool_info":{"name":"run_command","parameters":{"CommandLine":"cargo test --workspace"}}}}"#;
        match parse_agy_stream_line(tool_done) {
            ParsedAgyEvent::ToolStepDone {
                tool_name,
                arg_summary,
                duration_secs,
                ..
            } => {
                assert_eq!(tool_name, "run_command");
                assert_eq!(arg_summary, "cargo test --workspace");
                assert!(duration_secs.unwrap() > 0.7);
            }
            other => panic!("expected ToolStepDone, got {other:?}"),
        }

        let delta_line = r#"{"event":"step_update","step_update":{"conversation_id":"68f2e6cc-abf7-4b22-9056-fb64bd2c9682","step_index":3,"state":"ACTIVE","step_type":"agent_response","text_delta":"All tests green."}}"#;
        assert_eq!(
            parse_agy_stream_line(delta_line),
            ParsedAgyEvent::AgentTextDelta {
                conversation_id: Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682".into()),
                delta: "All tests green.".into(),
            }
        );

        let res_line = r#"{"event":"result","result":{"conversation_id":"68f2e6cc-abf7-4b22-9056-fb64bd2c9682","status":"SUCCESS","response":"All tests green.\n","duration_seconds":4.2}}"#;
        assert_eq!(
            parse_agy_stream_line(res_line),
            ParsedAgyEvent::Result {
                conversation_id: "68f2e6cc-abf7-4b22-9056-fb64bd2c9682".into(),
                ok: true,
                response: "All tests green.".into(),
                error: None,
                duration_secs: Some(4.2),
            }
        );
    }

    #[test]
    fn footer_contains_roundtrip_agy_resume_marker_for_swipe_reply() {
        let footer = build_session_footer(
            Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682"),
            2,
            "~/Work/omafind",
            false,
        );
        let formatted_bubble = crate::command_centre::format_redacted_reply(
            "agy [68f2e6cc] · ✓ 4.2s",
            &format!("### Plan\n- **Step 1**: Refactor\n\n{footer}"),
        );
        assert!(omafind_connectors::whatsapp::starts_with_daemon_prefix(
            &formatted_bubble
        ));
        assert_eq!(
            extract_agy_session_from_quoted_reply(&formatted_bubble).as_deref(),
            Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682")
        );
    }
}
