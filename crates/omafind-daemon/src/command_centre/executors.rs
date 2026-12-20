//! Supervised executors for `/ask`, `/run`, `/agy`, `/sh`, `/status`, `/drafts`, and `/ok`.

use super::agy_supervisor::{
    execute_confirmed_agy, handle_agy_clean, handle_agy_request, handle_agy_sessions,
    terminate_process_group_gracefully, AgyRequestInput, ConfirmedAgyInput,
};
use super::ask_supervisor::{handle_ask, handle_ask_clean, handle_ask_sessions, AskRequestInput};
use super::gate::{PendingAction, PendingChallenge};
use super::parser::{extract_code_from_quoted_reply, RemoteCommand};
use super::protocol_executor::{
    handle_protocol_draft_revision, handle_protocol_list_wa, handle_protocol_resume_wa,
    handle_protocol_run_wa, handle_tray_command,
};
use super::save_executor::{execute_save_media, handle_save_media_request};
use super::{
    audit_cc, notify_desktop, record_audit_start, send_cc_reply, update_audit_entry, AuditUpdate,
};
use crate::agy_planner::{find_agy_binary, scrub_sensitive_child_env};
use crate::approvals::{
    draft_content_digest, lookup_pending_approval_challenge, resolve_draft,
    resolve_draft_with_digest,
};
use crate::full_scan;
use crate::ipc::sync_email_now;
use crate::state::DaemonState;
use omafind_connectors::whatsapp::SelfCommandEnvelope;
use omafind_core::config::RemoteActionConfig;
use omafind_core::db::{REMOTE_AGY_RESET_KV_KEY, REMOTE_ASK_RESET_KV_KEY};
use omafind_core::paths::{expand_home, home_dir};
use omafind_core::util::unix_secs;
use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

const MAX_CAPTURE_BYTES: usize = 64 * 1024;
const PROGRESS_NOTICE_DELAY: Duration = Duration::from_secs(3);

pub(super) fn truncate_chars(raw: &str, max_chars: usize) -> String {
    if raw.chars().count() <= max_chars {
        return raw.to_string();
    }
    let mut s: String = raw.chars().take(max_chars.saturating_sub(1)).collect();
    s.push('…');
    s
}

enum ProcessOutcome {
    Finished {
        exit_code: i32,
        output: String,
        elapsed_ms: u64,
    },
    TimedOut {
        partial_output: String,
        timeout_secs: u64,
    },
    Killed {
        partial_output: String,
    },
}

/// Drains an async pipe completely so the child never blocks on OS pipe buffers,
/// retaining at most `max_bytes` (preserving both head and tail when output is large).
pub(super) async fn drain_pipe_bounded<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> Vec<u8> {
    let head_cap = (max_bytes * 2) / 3;
    let tail_cap = max_bytes.saturating_sub(head_cap).max(1024);
    let mut head = Vec::with_capacity(head_cap.min(8192));
    let mut tail = std::collections::VecDeque::<u8>::with_capacity(tail_cap.min(8192));
    let mut overflowed = false;
    let mut tmp = [0u8; 4096];

    loop {
        match reader.read(&mut tmp).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                for &b in &tmp[..n] {
                    if head.len() < head_cap {
                        head.push(b);
                    } else {
                        overflowed = true;
                        if tail.len() >= tail_cap {
                            tail.pop_front();
                        }
                        tail.push_back(b);
                    }
                }
            }
        }
    }

    if !overflowed {
        return head;
    }
    // Trim partial trailing UTF-8 multibyte sequence on `head` and leading continuation bytes
    // (`10xxxxxx`) on `tail` so the middle-omitted splice never corrupts UTF-8 characters.
    let mut head_end = head.len();
    for back in 1..=3 {
        if head_end < back {
            break;
        }
        let b = head[head_end - back];
        if (b & 0b1100_0000) != 0b1000_0000 {
            let expected = if b < 0x80 {
                1
            } else if (b & 0b1110_0000) == 0b1100_0000 {
                2
            } else if (b & 0b1111_0000) == 0b1110_0000 {
                3
            } else if (b & 0b1111_1000) == 0b1111_0000 {
                4
            } else {
                1
            };
            if back < expected {
                head_end -= back;
            }
            break;
        }
    }
    head.truncate(head_end);
    while let Some(&front) = tail.front() {
        if (front & 0b1100_0000) == 0b1000_0000 {
            tail.pop_front();
        } else {
            break;
        }
    }
    let marker = b"\n... [output middle omitted] ...\n";
    let mut combined = Vec::with_capacity(head.len() + marker.len() + tail.len());
    combined.extend_from_slice(&head);
    combined.extend_from_slice(marker);
    combined.extend(tail);
    combined
}

#[cfg(unix)]
#[allow(dead_code)]
fn kill_process_group(pid: Option<u32>) {
    if let Some(p) = pid.filter(|&id| id > 1) {
        unsafe {
            let _ = libc::kill(-(p as i32), libc::SIGKILL);
        }
    }
}

pub(super) fn resolve_working_dir(
    explicit: Option<&str>,
    default_cwd: &str,
) -> Result<PathBuf, String> {
    let raw = explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            let d = default_cwd.trim();
            if d.is_empty() {
                "~"
            } else {
                d
            }
        });
    let path = expand_home(raw);
    if !path.is_dir() {
        return Err(format!(
            "Working directory `{}` does not exist or is not a directory.",
            path.display()
        ));
    }
    Ok(path)
}

async fn run_supervised_process(
    state: &Arc<DaemonState>,
    audit_id: &str,
    reply_jid: &str,
    kind: &'static str,
    summary: &str,
    mut cmd: Command,
    timeout_secs: u64,
) -> Result<ProcessOutcome, String> {
    cmd.env("NO_COLOR", "1")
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

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning `{kind}` process: {e}"))?;
    let child_pid = child.id();
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed capturing child stdout".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "Failed capturing child stderr".to_string())?;

    let (job_id, mut cancel_rx) = state
        .command_centre
        .gate
        .register_job(kind, summary.to_string());
    let start_note = format!("Spawned job {job_id} ({kind}): {}", truncate_chars(summary, 90));
    update_audit_entry(
        state,
        audit_id,
        AuditUpdate {
            status: "running",
            trace_note: Some(&start_note),
            job_id: Some(&job_id),
            ..Default::default()
        },
    );
    let done_flag = Arc::new(AtomicBool::new(false));

    // Only emit a "Running job jN" notice if execution takes longer than 3s so fast commands
    // reply in a single clean WhatsApp bubble!
    {
        let st_notice = Arc::clone(state);
        let jid_notice = reply_jid.to_string();
        let job_notice = job_id.clone();
        let sum_notice = truncate_chars(summary, 90);
        let done_c = Arc::clone(&done_flag);
        tokio::spawn(async move {
            tokio::time::sleep(PROGRESS_NOTICE_DELAY).await;
            if !done_c.load(Ordering::Acquire) {
                send_cc_reply(
                    &st_notice,
                    &jid_notice,
                    &format!("running · {job_notice}"),
                    &format!(
                        "▶ `{kind}` running: {sum_notice}\nSend `/kill {job_notice}` to abort."
                    ),
                )
                .await;
            }
        });
    }

    let out_task = tokio::spawn(drain_pipe_bounded(stdout, MAX_CAPTURE_BYTES));
    let err_task = tokio::spawn(drain_pipe_bounded(stderr, MAX_CAPTURE_BYTES / 2));
    let started = Instant::now();
    let bounded_timeout = timeout_secs.clamp(5, 3600);

    let outcome = tokio::select! {
        status_res = child.wait() => {
            done_flag.store(true, Ordering::Release);
            let code = status_res.ok().and_then(|s| s.code()).unwrap_or(-1);
            let out_bytes = tokio::time::timeout(Duration::from_secs(5), out_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let err_bytes = tokio::time::timeout(Duration::from_secs(5), err_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            ProcessOutcome::Finished {
                exit_code: code,
                output: combine_streams(&out_bytes, &err_bytes),
                elapsed_ms: started.elapsed().as_millis() as u64,
            }
        }
        _ = tokio::time::sleep(Duration::from_secs(bounded_timeout)) => {
            done_flag.store(true, Ordering::Release);
            terminate_process_group_gracefully(&mut child, child_pid).await;
            let out_bytes = tokio::time::timeout(Duration::from_secs(5), out_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let err_bytes = tokio::time::timeout(Duration::from_secs(5), err_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            ProcessOutcome::TimedOut {
                partial_output: combine_streams(&out_bytes, &err_bytes),
                timeout_secs: bounded_timeout,
            }
        }
        _ = cancel_rx.changed() => {
            done_flag.store(true, Ordering::Release);
            terminate_process_group_gracefully(&mut child, child_pid).await;
            let out_bytes = tokio::time::timeout(Duration::from_secs(5), out_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let err_bytes = tokio::time::timeout(Duration::from_secs(5), err_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            ProcessOutcome::Killed {
                partial_output: combine_streams(&out_bytes, &err_bytes),
            }
        }
    };

    state.command_centre.gate.finish_job(&job_id);
    Ok(outcome)
}

fn combine_streams(stdout: &[u8], stderr: &[u8]) -> String {
    let out_s = String::from_utf8_lossy(stdout).trim().to_string();
    let err_s = String::from_utf8_lossy(stderr).trim().to_string();
    match (out_s.is_empty(), err_s.is_empty()) {
        (true, true) => "(no output)".into(),
        (false, true) => out_s,
        (true, false) => format!("[stderr]\n{err_s}"),
        (false, false) => format!("{out_s}\n\n[stderr]\n{err_s}"),
    }
}

pub(super) async fn dispatch_command(
    state: Arc<DaemonState>,
    env: SelfCommandEnvelope,
    cmd: RemoteCommand,
) {
    let jid = &env.self_chat_jid;
    let started = Instant::now();
    let verb_label = match &cmd {
        RemoteCommand::Help => "/help",
        RemoteCommand::Status => "/status",
        RemoteCommand::Digest { .. } => "/digest",
        RemoteCommand::NewSession => "/new",
        RemoteCommand::Drafts => "/drafts",
        RemoteCommand::Jobs => "/jobs",
        RemoteCommand::Kill { .. } => "/kill",
        RemoteCommand::Confirm { .. } => "/ok",
        RemoteCommand::Cancel { .. } => "/cancel",
        RemoteCommand::AskSessions => "/ask sessions",
        RemoteCommand::AskClean { .. } => "/ask clean",
        RemoteCommand::Ask { .. } => "/ask",
        RemoteCommand::Run { .. } => "/run",
        RemoteCommand::AgySessions => "/agy sessions",
        RemoteCommand::AgyClean { .. } => "/agy clean",
        RemoteCommand::Agy { .. } => "/agy",
        RemoteCommand::Shell { .. } => "/sh",
        RemoteCommand::SaveMedia { .. } => "/save",
        RemoteCommand::Tray { .. } => "/tray",
        RemoteCommand::ProtocolList => "/p list",
        RemoteCommand::ProtocolRun { .. } => "/p",
        RemoteCommand::ProtocolRevise { .. } => "/p revise",
        RemoteCommand::ProtocolResume { .. } => "/p resume",
        RemoteCommand::Unknown { .. } => "/unknown",
    };

    // `/ok` and `/cancel` correlate directly onto the target challenge's audit row once resolved,
    // so only create a standalone row for them if they don't match an existing challenge.
    if !matches!(cmd, RemoteCommand::Confirm { .. } | RemoteCommand::Cancel { .. }) {
        record_audit_start(&state, &env, verb_label, "running", None);
    }

    match cmd {
        RemoteCommand::Help => {
            let text = build_help_text(&state);
            let sent = send_cc_reply(&state, jid, "command centre", &text).await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::Status => {
            let text = build_status_text(&state).await;
            let sent = send_cc_reply(&state, jid, "status", &text).await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::Digest { since_days } => {
            let user_email = state.config.connectors.own_emails_csv();
            let text = match state.db_reader.lock() {
                Ok(db) => match db.mail_digest(&user_email, since_days, 6) {
                    Ok(digest) => digest.format_markdown(),
                    Err(e) => format!("Failed building mail digest: {e}"),
                },
                Err(e) => format!("DB reader busy: {e}"),
            };
            let sent = send_cc_reply(&state, jid, "cross-channel digest", &text).await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::NewSession => {
            state.command_centre.remote_memory.lock().await.clear();
            let now = unix_secs();
            if let Ok(db) = state.db.lock() {
                let _ = db.set_kv(REMOTE_AGY_RESET_KV_KEY, &now.to_string());
                let _ = db.set_kv(REMOTE_ASK_RESET_KV_KEY, &now.to_string());
            }
            let sent = send_cc_reply(
                &state,
                jid,
                "session reset",
                "Started fresh session state: detached active `/ask` and `/agy -c` pointers (earlier sessions remain accessible via swipe-reply, `/ask sessions`, and `/agy sessions`).",
            )
            .await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::Jobs => {
            let jobs = state.command_centre.gate.list_jobs();
            let pending = state.command_centre.gate.list_pending(unix_secs());
            let body = if jobs.is_empty() && pending.is_empty() {
                "No active background jobs or pending `/ok` confirmations.".to_string()
            } else {
                let mut lines = Vec::new();
                if !jobs.is_empty() {
                    lines.push("Active jobs:".to_string());
                    for (id, kind, sum, secs) in jobs {
                        lines.push(format!(
                            "• `{id}` [{kind} · {secs}s] — {}",
                            truncate_chars(&sum, 80)
                        ));
                    }
                }
                if !pending.is_empty() {
                    if !lines.is_empty() {
                        lines.push(String::new());
                    }
                    lines.push("Pending confirmations:".to_string());
                    let now = unix_secs();
                    for ch in pending {
                        let rem = (ch.expires_at - now).max(0);
                        lines.push(format!(
                            "• `/ok {}` ({}s left) — {}",
                            ch.code,
                            rem,
                            truncate_chars(&ch.summary, 80)
                        ));
                    }
                }
                lines.join("\n")
            };
            let sent = send_cc_reply(&state, jid, "jobs", &body).await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "completed",
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::Kill { job_id } => {
            let (st, sent) = if let Some((kind, sum)) = state.command_centre.gate.kill_job(&job_id)
            {
                audit_cc(
                    &state,
                    "remote_job_killed",
                    &format!("job_id={job_id} kind={kind} summary={sum}"),
                );
                let s = send_cc_reply(
                    &state,
                    jid,
                    "killed",
                    &format!(
                        "Terminated job `{job_id}` (`{kind}`: {}).",
                        truncate_chars(&sum, 80)
                    ),
                )
                .await;
                ("completed", s)
            } else {
                let s = send_cc_reply(
                    &state,
                    jid,
                    "jobs",
                    &format!("No running job `{job_id}` (send `/jobs` to list active jobs)."),
                )
                .await;
                ("failed", s)
            };
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: st,
                    job_id: Some(&job_id),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
        RemoteCommand::Drafts => handle_list_drafts(&state, &env, started).await,
        RemoteCommand::AskSessions => {
            handle_ask_sessions(&state, &env, started).await;
        }
        RemoteCommand::AskClean { target } => {
            handle_ask_clean(&state, &env, target, started).await;
        }
        RemoteCommand::Ask {
            query,
            force_plan,
            deep_plan,
            force_web,
            local_only,
            session,
        } => {
            handle_ask(
                &state,
                &env,
                AskRequestInput {
                    query,
                    force_plan,
                    deep_plan,
                    force_web,
                    local_only,
                    session_target: session,
                },
            )
            .await;
        }
        RemoteCommand::Run { name, extra_args } => {
            handle_run_request(&state, &env, name, extra_args, started).await;
        }
        RemoteCommand::AgySessions => {
            handle_agy_sessions(&state, &env, started).await;
        }
        RemoteCommand::AgyClean { target } => {
            handle_agy_clean(&state, &env, target, started).await;
        }
        RemoteCommand::Agy {
            prompt,
            cwd,
            model,
            plan_only,
            ephemeral,
            session,
        } => {
            handle_agy_request(
                &state,
                &env,
                AgyRequestInput {
                    prompt,
                    cwd,
                    model,
                    plan_only,
                    ephemeral,
                    session_target: session,
                },
            )
            .await;
        }
        RemoteCommand::Shell { command, cwd } => {
            handle_shell_request(&state, &env, command, cwd).await;
        }
        RemoteCommand::SaveMedia { dest, overwrite } => {
            handle_save_media_request(&state, &env, dest.as_deref(), overwrite, started).await;
        }
        RemoteCommand::Tray { clear } => {
            handle_tray_command(&state, &env, clear, started).await;
        }
        RemoteCommand::ProtocolList => {
            handle_protocol_list_wa(&state, &env, started).await;
        }
        RemoteCommand::ProtocolRun {
            name,
            note,
            dry_run,
        } => {
            handle_protocol_run_wa(&state, &env, &name, note, dry_run, started).await;
        }
        RemoteCommand::ProtocolResume { run_id } => {
            handle_protocol_resume_wa(&state, &env, run_id, started).await;
        }
        RemoteCommand::ProtocolRevise {
            run_id,
            instruction,
        } => {
            handle_protocol_draft_revision(&state, &env, &run_id, &instruction, started).await;
        }
        RemoteCommand::Confirm { code } => {
            let effective_code = code.or_else(|| {
                env.quoted_text
                    .as_deref()
                    .and_then(extract_code_from_quoted_reply)
            });
            let Some(code_str) = effective_code else {
                let sent = send_cc_reply(
                    &state,
                    jid,
                    "confirm",
                    "Specify `/ok <CODE>` or swipe-reply `/ok` directly on a challenge message.",
                )
                .await;
                record_audit_start(&state, &env, "/ok", "failed", Some("Missing code"));
                update_audit_entry(
                    &state,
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
            match state.command_centre.gate.consume_challenge(
                &code_str,
                &env.message_id,
                unix_secs(),
            ) {
                Ok(challenge) => execute_confirmed_challenge(&state, &env, challenge).await,
                Err(err) => {
                    let sent = send_cc_reply(&state, jid, "confirm error", &err).await;
                    record_audit_start(&state, &env, "/ok", "failed", Some(&err));
                    update_audit_entry(
                        &state,
                        &env.message_id,
                        AuditUpdate {
                            status: "failed",
                            challenge_code: Some(&code_str),
                            response_text: Some(&sent),
                            elapsed_ms: Some(started.elapsed().as_millis() as u64),
                            ..Default::default()
                        },
                    );
                }
            }
        }
        RemoteCommand::Cancel { target } => {
            let effective_target = target.or_else(|| {
                env.quoted_text
                    .as_deref()
                    .and_then(extract_code_from_quoted_reply)
            });
            match state
                .command_centre
                .gate
                .cancel_challenges(effective_target.as_deref(), unix_secs())
            {
                Ok(cancelled) if cancelled.is_empty() => {
                    let sent = send_cc_reply(
                        &state,
                        jid,
                        "cancel",
                        "No pending confirmations to cancel.",
                    )
                    .await;
                    record_audit_start(&state, &env, "/cancel", "completed", None);
                    update_audit_entry(
                        &state,
                        &env.message_id,
                        AuditUpdate {
                            status: "completed",
                            response_text: Some(&sent),
                            elapsed_ms: Some(started.elapsed().as_millis() as u64),
                            ..Default::default()
                        },
                    );
                }
                Ok(cancelled) => {
                    let mut discarded_drafts = 0usize;
                    let codes: Vec<String> = cancelled.iter().map(|c| c.code.clone()).collect();
                    let audit_ids: Vec<(String, String)> = cancelled
                        .iter()
                        .map(|c| (c.audit_id.clone(), c.code.clone()))
                        .collect();
                    for ch in cancelled {
                        if let PendingAction::SendDraft { draft_id, .. } = ch.action {
                            if resolve_draft(&state, &draft_id, false, None).await.is_ok() {
                                discarded_drafts += 1;
                                if let Ok(db) = state.db.lock() {
                                    let _ = db.update_protocol_run_outcome_by_draft(
                                        &draft_id,
                                        "cancelled",
                                        "Draft discarded via WhatsApp /cancel (archived files kept safely on disk)",
                                    );
                                }
                            }
                        }
                    }
                    let extra = if discarded_drafts > 0 {
                        format!(" (discarded {discarded_drafts} pending draft(s))")
                    } else {
                        String::new()
                    };
                    let sent = send_cc_reply(
                        &state,
                        jid,
                        "cancelled",
                        &format!(
                            "Cancelled confirmation(s): `{}`{extra}.",
                            codes.join("`, `")
                        ),
                    )
                    .await;
                    for (aid, code) in audit_ids {
                        let note = format!("Cancelled via /cancel {code}");
                        update_audit_entry(
                            &state,
                            &aid,
                            AuditUpdate {
                                status: "cancelled",
                                trace_note: Some(&note),
                                confirm_msg_id: Some(&env.message_id),
                                response_text: Some(&sent),
                                ..Default::default()
                            },
                        );
                    }
                }
                Err(err) => {
                    let sent = send_cc_reply(&state, jid, "cancel", &err).await;
                    record_audit_start(&state, &env, "/cancel", "failed", Some(&err));
                    update_audit_entry(
                        &state,
                        &env.message_id,
                        AuditUpdate {
                            status: "failed",
                            response_text: Some(&sent),
                            elapsed_ms: Some(started.elapsed().as_millis() as u64),
                            ..Default::default()
                        },
                    );
                }
            }
        }
        RemoteCommand::Unknown { hint, .. } => {
            let sent = send_cc_reply(&state, jid, "help", &hint).await;
            update_audit_entry(
                &state,
                &env.message_id,
                AuditUpdate {
                    status: "failed",
                    trace_note: Some("Unrecognized slash command"),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
        }
    }
}

fn build_help_text(state: &DaemonState) -> String {
    let cfg = &state.config.remote;
    let protocols = omafind_core::protocols::load_all_protocols();

    let mut lines = vec![
        "**Workstation Command Centre** — self-chat remote control (`Me (Self)` only)".to_string(),
        "Swipe-reply to any omafind message to continue a chat, save an attachment, or approve an `/ok` action.".to_string(),
        String::new(),
        "**1. Search & AI Memory**".to_string(),
        "• `/ask <question>` — search docs, emails & WhatsApp on-device and answer *(e.g. `/ask latest invoice from Kiran`)*".to_string(),
        "• `/plan <q>` or `/ask --deep --web <q>` — zero-PII cloud planning + local synthesis (`--local` forces offline, `--web` adds live web search)".to_string(),
        "• `/digest [days]` — zero-LLM cross-channel digest across Email & WhatsApp (awaiting replies, active chats, receipts)".to_string(),
        "• **Follow-ups:** swipe-reply to continue that thread, or use `-c` (last) / `-r <id>` / `--new`".to_string(),
        "• `/ask sessions` (`/chats`) · `/ask clean <id|all>` — list or delete saved WhatsApp AI chats".to_string(),
        String::new(),
        "**2. Files, Media Drop & Protocols**".to_string(),
        "• Send/forward photos, PDFs or docs here to stage them automatically in your drop tray".to_string(),
        "• `/tray` · `/tray clear` — inspect or empty recently staged media before running a save/protocol".to_string(),
        "• `/save [folder]` (`/drop`) — save attached or swipe-replied files to disk + OCR & index immediately *(default `~/Downloads/omafind/`, add `--overwrite` to replace)*".to_string(),
        "• `/p <name> [note]` or `implement protocol <name>` — run a multi-step TOML workflow over staged files, emails & drafts *(try `/p --dry-run <name>` first, `/p list` to see recipes, `/p resume [run_id]` retries a failed run from its failed step)*".to_string(),
    ];

    if !protocols.is_empty() {
        let preview: Vec<String> = protocols
            .iter()
            .take(5)
            .map(|p| {
                if p.description.trim().is_empty() {
                    format!("`{}`", p.name)
                } else {
                    format!("`{}` (*{}*)", p.name, p.description.trim())
                }
            })
            .collect();
        let extra = if protocols.len() > 5 {
            format!(" (+{} more via `/p list`)", protocols.len() - 5)
        } else {
            String::new()
        };
        lines.push(format!("• **Installed protocols:** {}{}", preview.join(", "), extra));
    }

    lines.extend([
        String::new(),
        "**3. Drafts & Safety Approvals**".to_string(),
        "• `/drafts` — list pending email & WhatsApp drafts along with their one-time `/ok` codes".to_string(),
        "• `/ok <CODE>` · `/cancel [CODE|all]` — approve or discard gated sends, `/sh`, or `/agy` edits *(swipe-replying `ok` on the challenge bubble also works)*".to_string(),
        String::new(),
        "**4. Workstation & Agent Control**".to_string(),
        format!(
            "• `/agy <task>` — run Antigravity coding agent on your workstation *({})* · flags: `--plan` (read-only), `--cwd <dir>`, `-c`/`-r <id>`, `/agy sessions`",
            if cfg.enable_agy {
                "swipe-reply continues · edits /ok gated"
            } else {
                "disabled in config"
            }
        ),
        format!(
            "• `/sh [--cwd <dir>] <cmd>` — run a shell command on workstation *({})*",
            if cfg.enable_shell {
                "always /ok gated"
            } else {
                "disabled in config"
            }
        ),
        "• `/run <action> [args]` — built-in instant actions: `reindex`, `sync-mail`, `doctor`".to_string(),
    ]);

    if !cfg.actions.is_empty() {
        let items: Vec<String> = cfg
            .actions
            .iter()
            .map(|a| {
                let gate = if a.confirm { "/ok" } else { "instant" };
                let desc = if a.description.trim().is_empty() {
                    a.program.as_str()
                } else {
                    a.description.trim()
                };
                format!("`{}` [{gate}] (*{desc}*)", a.name)
            })
            .collect();
        lines.push(format!("• **Custom `/run` actions:** {}", items.join(", ")));
    }

    lines.extend([
        "• `/jobs` · `/kill <id>` — monitor or abort active background commands".to_string(),
        "• `/status` · `/new` — live CPU/daemon/connector health or start a clean session".to_string(),
        String::new(),
        "_Tip: Any plain message without a leading `/` is never replied to — it stays silently indexed as a private note._".to_string(),
    ]);

    lines.join("\n")
}

async fn build_status_text(state: &DaemonState) -> String {
    let hostname = fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "workstation".into());
    let loadavg = fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|s| {
            s.split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_else(|| "n/a".into());
    let uptime_str = fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|secs| {
            let h = (secs as u64) / 3600;
            let m = ((secs as u64) % 3600) / 60;
            format!("{h}h {m}m")
        })
        .unwrap_or_else(|| "n/a".into());

    let stats_opt = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.stats(Some(&state.db_file)).ok());
    let health = match state.cached_health() {
        Some(h) => h,
        None => {
            let h = state
                .ollama
                .health_check(
                    state.config.ollama.enabled,
                    &state.config.ollama.chat_model,
                    &state.config.ollama.embed_model,
                )
                .await;
            state.store_health(&h);
            h
        }
    };
    let agy_ready = find_agy_binary().is_some();
    let jobs = state.command_centre.gate.list_jobs().len();
    let pending = state.command_centre.gate.list_pending(unix_secs()).len();

    let mut lines = vec![
        format!("**Host:** `{hostname}` · up {uptime_str} · load `{loadavg}`"),
    ];
    if let Some(c) = stats_opt {
        lines.push(format!(
            "**Index:** {} docs ({} chunks) · {} messages · {} pending draft(s)",
            c.document_count, c.chunk_count, c.message_count, c.pending_drafts_count
        ));
    }
    lines.push(format!(
        "**AI:** Ollama `{}` (*{}*) · Blind planner `{}` (*{}*)",
        health.chat_model,
        if health.reachable && health.has_chat_model {
            "ready"
        } else {
            "offline"
        },
        state.config.planner.fast_model,
        if agy_ready { "ready" } else { "agy missing" }
    ));
    let agy_sessions_count = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.list_remote_agy_sessions(100, false).ok())
        .map(|s| s.len())
        .unwrap_or(0);
    let ask_sessions_count = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.list_wa_chat_threads(100).ok())
        .map(|s| s.len())
        .unwrap_or(0);
    lines.push(format!(
        "**Queue:** {jobs} active job(s) · {pending} pending `/ok` · {ask_sessions_count} `/ask` chat(s) · {agy_sessions_count} `agy` session(s)"
    ));
    lines.join("\n")
}

async fn handle_list_drafts(state: &DaemonState, env: &SelfCommandEnvelope, started: Instant) {
    let drafts = match state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.list_drafts(false).ok())
    {
        Some(list) => list,
        None => {
            let sent = send_cc_reply(
                state,
                &env.self_chat_jid,
                "drafts",
                "Failed reading pending drafts from index.",
            )
            .await;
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

    let active: Vec<_> = drafts
        .into_iter()
        .filter(|d| matches!(d.status.as_str(), "pending" | "awaiting_ui"))
        .collect();
    if active.is_empty() {
        let sent = send_cc_reply(
            state,
            &env.self_chat_jid,
            "drafts",
            "No pending email or WhatsApp drafts.",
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

    let now = unix_secs();
    let ttl = state.config.remote.confirm_ttl_secs;
    let mut lines = vec![format!("Pending drafts ({}):", active.len())];
    for d in active.iter().take(8) {
        let digest = draft_content_digest(d);
        let code = state
            .command_centre
            .gate
            .find_draft_challenge(&d.draft_id, &digest, now)
            .unwrap_or_else(|| {
                state.command_centre.gate.issue_challenge(
                    &env.message_id,
                    now,
                    ttl,
                    format!("send {} draft to {}", d.connector, d.to.join(", ")),
                    PendingAction::SendDraft {
                        draft_id: d.draft_id.clone(),
                        content_digest: digest,
                    },
                )
            });
        lines.push(String::new());
        lines.push(format!(
            "• [{}] To: {}",
            d.connector,
            d.to.join(", ")
        ));
        if !d.subject.trim().is_empty() {
            lines.push(format!("  Subject: {}", d.subject.trim()));
        }
        lines.push(format!("  Body: {}", truncate_chars(d.body.trim(), 180)));
        lines.push(format!(
            "  → `/ok {code}` send · `/cancel {code}` discard"
        ));
    }
    let sent = send_cc_reply(state, &env.self_chat_jid, "drafts", &lines.join("\n")).await;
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

async fn handle_run_request(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    name: String,
    extra_args: Vec<String>,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let slug = name.trim().to_ascii_lowercase();

    // Built-in instant read-only/maintenance actions (zero external shell evaluation).
    match slug.as_str() {
        "reindex" => {
            if !extra_args.is_empty() {
                let sent = send_cc_reply(
                    state,
                    jid,
                    "run",
                    "`/run reindex` does not take extra arguments.",
                )
                .await;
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
            audit_cc(state, "remote_run_builtin", "action=reindex");
            let st = Arc::clone(state);
            let res = tokio::task::spawn_blocking(move || full_scan(&st)).await;
            let (st_label, sent) = match res {
                Ok(Ok(sum)) => {
                    if sum.indexed > 0 || sum.removed > 0 {
                        state.notify_update("files");
                    }
                    let s = send_cc_reply(
                        state,
                        jid,
                        "run · reindex",
                        &format!(
                            "Reindex complete in {}ms: {} indexed, {} unchanged/skipped, {} removed.",
                            sum.duration_ms, sum.indexed, sum.skipped, sum.removed
                        ),
                    )
                    .await;
                    ("completed", s)
                }
                Ok(Err(e)) => ("failed", send_cc_reply(state, jid, "run error", &e).await),
                Err(e) => (
                    "failed",
                    send_cc_reply(state, jid, "run error", &e.to_string()).await,
                ),
            };
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: st_label,
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
            return;
        }
        "sync-mail" | "sync" => {
            if !extra_args.is_empty() {
                let sent = send_cc_reply(
                    state,
                    jid,
                    "run",
                    "`/run sync-mail` does not take extra arguments.",
                )
                .await;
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
            audit_cc(state, "remote_run_builtin", "action=sync-mail");
            let (st_label, sent) = match sync_email_now(state).await {
                Ok(s) => {
                    let msg = send_cc_reply(
                        state,
                        jid,
                        "run · sync-mail",
                        &format!(
                            "Synced {} folder(s) in {}ms ({} message(s) upserted).",
                            s.folders_synced, s.duration_ms, s.messages_upserted
                        ),
                    )
                    .await;
                    ("completed", msg)
                }
                Err(e) => ("failed", send_cc_reply(state, jid, "run error", &e).await),
            };
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: st_label,
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
            return;
        }
        "doctor" => {
            let text = build_status_text(state).await;
            let sent = send_cc_reply(state, jid, "run · doctor", &text).await;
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
        "digest" => {
            let days = extra_args
                .first()
                .and_then(|a| a.trim_end_matches('d').parse::<u32>().ok())
                .unwrap_or(7)
                .clamp(1, 90);
            let user_email = state.config.connectors.own_emails_csv();
            let text = match state.db_reader.lock() {
                Ok(db) => match db.mail_digest(&user_email, days, 6) {
                    Ok(d) => d.format_markdown(),
                    Err(e) => format!("Failed building digest: {e}"),
                },
                Err(e) => format!("DB reader busy: {e}"),
            };
            let sent = send_cc_reply(state, jid, "run · digest", &text).await;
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
        _ => {}
    }

    let Some(action_cfg) = find_configured_action(state, &slug) else {
        let sent = send_cc_reply(
            state,
            jid,
            "run",
            &format!(
                "Unknown action `{name}`. Built-ins: `reindex`, `sync-mail`, `doctor`. Send `/help` to view configured `[[remote.actions]]`."
            ),
        )
        .await;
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

    if !extra_args.is_empty() && !action_cfg.allow_extra_args {
        let sent = send_cc_reply(
            state,
            jid,
            "run",
            &format!(
                "Action `{}` does not allow extra arguments (`allow_extra_args = false` in config.toml).",
                action_cfg.name
            ),
        )
        .await;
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

    if !action_cfg.confirm {
        execute_configured_action(state, &env.message_id, jid, &action_cfg, &extra_args).await;
        return;
    }

    let summary = if extra_args.is_empty() {
        format!("/run {}", action_cfg.name)
    } else {
        format!("/run {} {}", action_cfg.name, extra_args.join(" "))
    };
    issue_and_announce_challenge(
        state,
        env,
        "confirm /run",
        summary,
        PendingAction::RunAction {
            name: action_cfg.name,
            extra_args,
        },
    )
    .await;
}

fn find_configured_action(state: &DaemonState, name_lower: &str) -> Option<RemoteActionConfig> {
    state
        .config
        .remote
        .actions
        .iter()
        .find(|a| a.name.trim().eq_ignore_ascii_case(name_lower))
        .cloned()
}

async fn handle_shell_request(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    command: String,
    cwd: Option<String>,
) {
    let jid = &env.self_chat_jid;
    if !state.config.remote.enable_shell {
        let sent = send_cc_reply(
            state,
            jid,
            "shell disabled",
            "`/sh` is disabled (`enable_shell = false` under `[remote]` in ~/.config/omafind/config.toml).",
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
    if let Err(err) = resolve_working_dir(cwd.as_deref(), &state.config.remote.default_cwd) {
        let sent = send_cc_reply(state, jid, "sh error", &err).await;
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

    let cwd_tag = cwd
        .as_deref()
        .unwrap_or(state.config.remote.default_cwd.as_str());
    let summary = format!("/sh [cwd: {cwd_tag}] `{command}`");
    issue_and_announce_challenge(
        state,
        env,
        "confirm /sh",
        summary,
        PendingAction::Shell { command, cwd },
    )
    .await;
}

pub(super) async fn issue_and_announce_challenge(
    state: &DaemonState,
    env: &SelfCommandEnvelope,
    badge: &str,
    summary: String,
    action: PendingAction,
) {
    let ttl = state.config.remote.confirm_ttl_secs;
    let kind = action.kind_label();
    let code = state.command_centre.gate.issue_challenge(
        &env.message_id,
        unix_secs(),
        ttl,
        summary.clone(),
        action,
    );
    audit_cc(
        state,
        "remote_challenge_issued",
        &format!("code={code} kind={kind} summary={summary}"),
    );
    notify_desktop(
        state,
        "normal",
        "WhatsApp Command Confirmation Requested",
        &format!("[{code}] {summary}"),
    );
    let msg = format!(
        "**Action:** {summary}\n\nReply `/ok {code}` (or swipe-reply `ok`) to execute, or `/cancel {code}` to abort (*{}m TTL*).",
        (ttl / 60).max(1)
    );
    let sent = send_cc_reply(state, &env.self_chat_jid, badge, &msg).await;
    let note = format!("Issued 2-step challenge {code} ({}m TTL)", (ttl / 60).max(1));
    update_audit_entry(
        state,
        &env.message_id,
        AuditUpdate {
            status: "awaiting_confirm",
            trace_note: Some(&note),
            challenge_code: Some(&code),
            response_text: Some(&sent),
            ..Default::default()
        },
    );
}

async fn execute_confirmed_challenge(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    challenge: PendingChallenge,
) {
    let jid = &env.self_chat_jid;
    let audit_id = challenge.audit_id.clone();
    let confirm_note = format!("Confirmed via /ok {}", challenge.code);
    update_audit_entry(
        state,
        &audit_id,
        AuditUpdate {
            status: "running",
            trace_note: Some(&confirm_note),
            confirm_msg_id: Some(&env.message_id),
            ..Default::default()
        },
    );
    audit_cc(
        state,
        "remote_challenge_confirmed",
        &format!(
            "code={} kind={} summary={}",
            challenge.code,
            challenge.action.kind_label(),
            challenge.summary
        ),
    );

    match challenge.action {
        PendingAction::SendDraft {
            draft_id,
            content_digest,
        } => {
            let t0 = Instant::now();
            // Verify draft content has not changed since the `/ok` challenge was issued.
            let current_digest = state
                .db_reader
                .lock()
                .ok()
                .and_then(|db| db.get_draft(&draft_id).ok().flatten())
                .map(|d| draft_content_digest(&d));
            if current_digest.as_deref() != Some(content_digest.as_str()) {
                let err = format!(
                    "Draft `{draft_id}` was modified or removed after the `/ok` code was issued. Run `/drafts` to inspect and mint a fresh code."
                );
                let sent = send_cc_reply(state, jid, "draft changed", &err).await;
                update_audit_entry(
                    state,
                    &audit_id,
                    AuditUpdate {
                        status: "failed",
                        trace_note: Some("Draft content digest mismatch"),
                        response_text: Some(&sent),
                        elapsed_ms: Some(t0.elapsed().as_millis() as u64),
                        ..Default::default()
                    },
                );
                return;
            }
            let approval_challenge = lookup_pending_approval_challenge(state, &draft_id);
            // Digest verification + claim happen atomically inside `claim_draft_for_send_checked`
            // (zero TOCTOU window between `/ok` digest check and SMTP/WhatsApp dispatch).
            match resolve_draft_with_digest(
                state,
                &draft_id,
                true,
                approval_challenge,
                Some(content_digest.as_str()),
            )
            .await
            {
                Ok(out) => {
                    if let Ok(db) = state.db.lock() {
                        let _ = db.update_protocol_run_outcome_by_draft(
                            &draft_id,
                            "completed",
                            &format!(
                                "Draft approved & dispatched ({})",
                                out.outcome
                            ),
                        );
                    }
                    state.notify_update("protocol_run");
                    let sent = send_cc_reply(
                        state,
                        jid,
                        "draft sent",
                        &format!(
                            "Dispatched draft `{}` ({}){}.",
                            out.draft_id,
                            out.outcome,
                            out.sent_message_id
                                .map(|id| format!(" · id `{id}`"))
                                .unwrap_or_default()
                        ),
                    )
                    .await;
                    update_audit_entry(
                        state,
                        &audit_id,
                        AuditUpdate {
                            status: "completed",
                            trace_note: Some("Draft dispatched"),
                            response_text: Some(&sent),
                            elapsed_ms: Some(t0.elapsed().as_millis() as u64),
                            ..Default::default()
                        },
                    );
                }
                Err(err) => {
                    let sent = send_cc_reply(state, jid, "draft error", &err).await;
                    update_audit_entry(
                        state,
                        &audit_id,
                        AuditUpdate {
                            status: "failed",
                            trace_note: Some(&err),
                            response_text: Some(&sent),
                            elapsed_ms: Some(t0.elapsed().as_millis() as u64),
                            ..Default::default()
                        },
                    );
                }
            }
        }
        PendingAction::RunAction { name, extra_args } => {
            let Some(action_cfg) = find_configured_action(state, &name.to_ascii_lowercase()) else {
                let sent = send_cc_reply(
                    state,
                    jid,
                    "run error",
                    &format!("Action `{name}` is no longer present in config.toml."),
                )
                .await;
                update_audit_entry(
                    state,
                    &audit_id,
                    AuditUpdate {
                        status: "failed",
                        response_text: Some(&sent),
                        ..Default::default()
                    },
                );
                return;
            };
            execute_configured_action(state, &audit_id, jid, &action_cfg, &extra_args).await;
        }
        PendingAction::Agy {
            prompt,
            cwd,
            model,
            resume_id,
            plan_only,
            ephemeral,
        } => {
            execute_confirmed_agy(
                state,
                &audit_id,
                jid,
                ConfirmedAgyInput {
                    prompt,
                    cwd,
                    model,
                    resume_id,
                    plan_only,
                    ephemeral,
                },
            )
            .await;
        }
        PendingAction::Shell { command, cwd } => {
            execute_shell_command(state, &audit_id, jid, &command, cwd.as_deref()).await;
        }
        PendingAction::SaveMedia {
            media,
            dest_path,
            overwrite,
        } => {
            execute_save_media(
                state,
                &audit_id,
                jid,
                &media,
                &dest_path,
                overwrite,
                Instant::now(),
            )
            .await;
        }
    }
}

async fn execute_configured_action(
    state: &Arc<DaemonState>,
    audit_id: &str,
    jid: &str,
    action: &RemoteActionConfig,
    extra_args: &[String],
) {
    let cwd = match resolve_working_dir(action.cwd.as_deref(), &state.config.remote.default_cwd) {
        Ok(p) => p,
        Err(e) => {
            let sent = send_cc_reply(state, jid, "run error", &e).await;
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
    let program_raw = action.program.trim();
    if program_raw.is_empty() {
        let sent = send_cc_reply(
            state,
            jid,
            "run error",
            &format!(
                "Action `{}` has an empty `program` in config.toml.",
                action.name
            ),
        )
        .await;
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
    let program = if program_raw.starts_with("~/") || program_raw.starts_with('/') {
        expand_home(program_raw)
    } else {
        PathBuf::from(program_raw)
    };

    let mut cmd = Command::new(&program);
    cmd.args(&action.args).args(extra_args).current_dir(&cwd);

    let timeout = action
        .timeout_secs
        .unwrap_or(state.config.remote.default_timeout_secs);
    let summary = format!("/run {}", action.name);
    if action.confirm {
        notify_desktop(state, "normal", "Executing WhatsApp /run Action", &summary);
    }
    audit_cc(
        state,
        "remote_run_exec",
        &format!(
            "name={} cwd={} extra_args={}",
            action.name,
            cwd.display(),
            extra_args.len()
        ),
    );

    match run_supervised_process(state, audit_id, jid, "run", &summary, cmd, timeout).await {
        Ok(outcome) => {
            report_process_outcome(
                state,
                audit_id,
                jid,
                &format!("run · {}", action.name),
                outcome,
            )
            .await;
        }
        Err(err) => {
            let sent = send_cc_reply(state, jid, "run error", &err).await;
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
        }
    }
}

async fn execute_shell_command(
    state: &Arc<DaemonState>,
    audit_id: &str,
    jid: &str,
    command: &str,
    cwd: Option<&str>,
) {
    let workdir = match resolve_working_dir(cwd, &state.config.remote.default_cwd) {
        Ok(d) => d,
        Err(e) => {
            let sent = send_cc_reply(state, jid, "sh error", &e).await;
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

    // Use non-login `bash -c` so `~/.bash_profile` / `~/.profile` cannot inject unexpected env
    // state or stall non-interactive remote shell commands.
    let mut cmd = Command::new("/bin/bash");
    cmd.args(["-c", command])
        .current_dir(&workdir)
        .env("HOME", home_dir());

    let summary = format!("`{}` (in {})", truncate_chars(command, 80), workdir.display());
    notify_desktop(state, "critical", "Executing WhatsApp /sh Command", &summary);
    audit_cc(
        state,
        "remote_shell_exec",
        &format!("cwd={} cmd={command}", workdir.display()),
    );

    match run_supervised_process(
        state,
        audit_id,
        jid,
        "sh",
        &summary,
        cmd,
        state.config.remote.default_timeout_secs,
    )
    .await
    {
        Ok(outcome) => report_process_outcome(state, audit_id, jid, "sh", outcome).await,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "sh error", &err).await;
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
        }
    }
}

fn fence_terminal_output(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(no output)" {
        return "*No output.*".to_string();
    }
    if trimmed.starts_with("```") {
        return trimmed.to_string();
    }
    let safe = trimmed.replace("```", "'''");
    format!("```\n{safe}\n```")
}

async fn report_process_outcome(
    state: &DaemonState,
    audit_id: &str,
    jid: &str,
    label: &str,
    outcome: ProcessOutcome,
) {
    match outcome {
        ProcessOutcome::Finished {
            exit_code,
            output,
            elapsed_ms,
        } => {
            let status_icon = if exit_code == 0 { "✓" } else { "✗" };
            let badge = format!(
                "{label} · {status_icon} exit {exit_code} · {:.1}s",
                elapsed_ms as f64 / 1000.0
            );
            let fenced = fence_terminal_output(&output);
            let sent = send_cc_reply(state, jid, &badge, &fenced).await;
            let note = format!("Exited with status {exit_code} in {:.1}s", elapsed_ms as f64 / 1000.0);
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: if exit_code == 0 { "completed" } else { "failed" },
                    trace_note: Some(&note),
                    response_text: Some(&sent),
                    elapsed_ms: Some(elapsed_ms),
                    ..Default::default()
                },
            );
        }
        ProcessOutcome::TimedOut {
            partial_output,
            timeout_secs,
        } => {
            let badge = format!("{label} · timed out ({timeout_secs}s)");
            let body = format!(
                "**Process group terminated after {timeout_secs}s timeout.**\n\n{}",
                fence_terminal_output(&partial_output)
            );
            let sent = send_cc_reply(state, jid, &badge, &body).await;
            let note = format!("Timed out after {timeout_secs}s");
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: "timed_out",
                    trace_note: Some(&note),
                    response_text: Some(&sent),
                    elapsed_ms: Some(timeout_secs * 1000),
                    ..Default::default()
                },
            );
        }
        ProcessOutcome::Killed { partial_output } => {
            let badge = format!("{label} · killed");
            let body = format!(
                "**Process group terminated by `/kill`.**\n\n{}",
                fence_terminal_output(&partial_output)
            );
            let sent = send_cc_reply(state, jid, &badge, &body).await;
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: "killed",
                    trace_note: Some("Killed via /kill"),
                    response_text: Some(&sent),
                    ..Default::default()
                },
            );
        }
    }
}
