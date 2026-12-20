//! Composable Protocol (recipe) DAG executor, multi-file WhatsApp media drop tray manager,
//! and swipe-reply draft revision loop.
//!
//! Security & reliability invariants:
//! - Routing, destination paths, `to:` recipients, `attachments:`, and `/ok` checkpoints are
//!   100% deterministic (never controlled by OCR text or LLM output).
//! - Already-saved files remain safely archived on disk if a later step fails or approval is cancelled.
//! - Paused `approve_draft` runs persist durably in SQLCipher `protocol_runs` across daemon restarts.
//! - Swipe-replying edit instructions onto a WhatsApp review card revises ONLY `subject`/`body` via
//!   local `qwen2.5:3b` while keeping `to:` and `attachments:` strictly locked and immutable.

use super::gate::PendingAction;
use super::save_executor::{deduplicate_path, resolve_save_target};
use super::{
    audit_cc, notify_desktop, send_cc_reply, send_cc_reply_with_id, update_audit_entry, AuditUpdate,
};
use crate::approvals::draft_content_digest;
use crate::ipc::validate_whatsapp_jids;
use crate::state::DaemonState;
use omafind_connectors::whatsapp::{
    SelfCommandEnvelope, WaMediaRef, WaTrayMediaItem, WA_MEDIA_TRAY_KV_KEY,
};
use omafind_core::ai::extract_email_address;
use omafind_core::db::{DraftInput, DraftRecord, MessageFilter, DRAFT_TTL_SECS};
use omafind_core::email_compose::{
    compose_prompt, finalize_email_body, finalize_subject, revise_prompt, DraftPrompt,
    EmailIdentity,
};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::home_dir;
use omafind_core::policy::validate_attachment_paths;
use omafind_core::protocols::{
    find_protocol, load_all_protocols, render_template, resolve_string_list, ProtocolOp,
    ProtocolRunRecord, ProtocolSpec, ProtocolStep,
};
use omafind_core::redact::redact_secrets;
use omafind_core::util::{generate_random_hex, sha256_bytes_hex, unix_secs};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MAX_PROTOCOL_RECURSION_DEPTH: usize = 4;
const WA_PROTO_REPLY_KV_PREFIX: &str = "wa_reply_proto_draft:";

/// Invocation context (either from WhatsApp `Me (Self)` or Desktop TUI / CLI IPC).
#[derive(Clone, Default)]
pub(crate) struct ProtocolExecContext {
    pub trigger_text: String,
    pub note: Option<String>,
    pub dry_run: bool,
    pub wa_chat_jid: Option<String>,
    pub origin_msg_id: Option<String>,
    pub direct_media: Option<WaMediaRef>,
    pub quoted_media: Option<WaMediaRef>,
    pub quoted_stanza_id: Option<String>,
}

fn format_bytes(n: u64) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{:.2} MB", n as f64 / (1024.0 * 1024.0))
    }
}

fn display_tilde(path: &Path) -> String {
    let home = home_dir();
    if let Ok(rel) = path.strip_prefix(&home) {
        format!("~/{}", rel.display())
    } else {
        path.display().to_string()
    }
}

fn load_wa_tray(state: &DaemonState) -> Vec<WaTrayMediaItem> {
    state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.get_kv(WA_MEDIA_TRAY_KV_KEY).ok().flatten())
        .and_then(|raw| serde_json::from_str::<Vec<WaTrayMediaItem>>(&raw).ok())
        .unwrap_or_default()
}

/// Resolves the batch of encrypted WhatsApp media items belonging to this protocol run:
/// 1. Direct attachment on the trigger message (plus any other unconsumed tray items in window).
/// 2. If swipe-replied onto a specific media bubble, targets ONLY that single quoted attachment.
/// 3. Otherwise claims all unconsumed `Me (Self)` drops within `window_mins`.
fn collect_media_for_protocol(
    state: &DaemonState,
    ctx: &ProtocolExecContext,
    window_mins: u64,
) -> Vec<(Option<String>, WaMediaRef)> {
    // Explicit swipe-reply onto a specific attachment targets ONLY that bubble.
    if let Some(ref qm) = ctx.quoted_media {
        return vec![(ctx.quoted_stanza_id.clone(), qm.clone())];
    }
    if let Some(ref sid) = ctx.quoted_stanza_id {
        if let Ok(db) = state.db_reader.lock() {
            if let Ok(Some(raw)) = db.get_kv(&format!("wa_media:{sid}")) {
                if let Ok(m) = serde_json::from_str::<WaMediaRef>(&raw) {
                    return vec![(Some(sid.clone()), m)];
                }
            }
        }
    }

    let cutoff = unix_secs().saturating_sub((window_mins.clamp(1, 120) * 60) as i64);
    let tray = load_wa_tray(state);
    let mut picked: Vec<(Option<String>, WaMediaRef)> = tray
        .into_iter()
        .filter(|it| !it.consumed && it.sent_at >= cutoff)
        .map(|it| (Some(it.msg_id), it.media))
        .collect();

    if let Some(ref dm) = ctx.direct_media {
        let already = ctx
            .origin_msg_id
            .as_deref()
            .is_some_and(|oid| picked.iter().any(|(id, _)| id.as_deref() == Some(oid)));
        if !already {
            picked.push((ctx.origin_msg_id.clone(), dm.clone()));
        }
    }
    picked
}

fn mark_tray_items_consumed(state: &DaemonState, msg_ids: &[String]) {
    if msg_ids.is_empty() {
        return;
    }
    if let Ok(db) = state.db.lock() {
        let mut tray: Vec<WaTrayMediaItem> = db
            .get_kv(WA_MEDIA_TRAY_KV_KEY)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        let mut changed = false;
        for item in &mut tray {
            if msg_ids.iter().any(|id| id == &item.msg_id) && !item.consumed {
                item.consumed = true;
                changed = true;
            }
        }
        if changed {
            if let Ok(raw) = serde_json::to_string(&tray) {
                let _ = db.set_kv(WA_MEDIA_TRAY_KV_KEY, &raw);
            }
        }
    }
}

/// Lists pending unconsumed files in the rolling WhatsApp drop tray (or clears them).
pub(super) async fn handle_tray_command(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    clear: bool,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let body = if clear {
        let cleared = state
            .db
            .lock()
            .ok()
            .map(|db| {
                let mut tray: Vec<WaTrayMediaItem> = db
                    .get_kv(WA_MEDIA_TRAY_KV_KEY)
                    .ok()
                    .flatten()
                    .and_then(|raw| serde_json::from_str(&raw).ok())
                    .unwrap_or_default();
                let mut n = 0usize;
                for it in &mut tray {
                    if !it.consumed {
                        it.consumed = true;
                        n += 1;
                    }
                }
                if n > 0 {
                    if let Ok(raw) = serde_json::to_string(&tray) {
                        let _ = db.set_kv(WA_MEDIA_TRAY_KV_KEY, &raw);
                    }
                }
                n
            })
            .unwrap_or(0);
        format!("Cleared {cleared} pending attachment(s) from the WhatsApp drop tray.")
    } else {
        let cutoff = unix_secs().saturating_sub(15 * 60);
        let tray = load_wa_tray(state);
        let pending: Vec<&WaTrayMediaItem> = tray
            .iter()
            .filter(|it| !it.consumed && it.sent_at >= cutoff)
            .collect();
        if pending.is_empty() {
            "Drop tray is empty (no unconsumed files dropped in the last 15 min).\n\nDrop one or more photos/PDFs here, then send `implement protocol <name>` or `/p <name>`."
                .to_string()
        } else {
            let mut lines = vec![format!(
                "**WhatsApp Drop Tray** ({} pending in last 15 min)",
                pending.len()
            )];
            for (i, it) in pending.iter().enumerate() {
                let name = it
                    .media
                    .file_name
                    .as_deref()
                    .unwrap_or(it.media.kind.as_str());
                let age_s = unix_secs().saturating_sub(it.sent_at).max(0);
                lines.push(format!(
                    "{}. `{name}` ({}, {}s ago)",
                    i + 1,
                    format_bytes(it.media.file_length),
                    age_s
                ));
            }
            lines.push(String::new());
            lines.push("Run `/p <protocol>` to process them, or `/tray clear` to discard.".into());
            lines.join("\n")
        }
    };
    let sent = send_cc_reply(state, jid, "tray", &body).await;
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

pub(super) async fn handle_protocol_list_wa(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    started: Instant,
) {
    let specs = load_all_protocols();
    let body = if specs.is_empty() {
        format!(
            "No protocol recipes found in `{}`.\n\nCreate one with `omafind protocol new <name>`.",
            display_tilde(&omafind_core::paths::protocols_dir())
        )
    } else {
        let mut lines = vec![format!("**Installed Protocols** ({})", specs.len())];
        for p in &specs {
            let trig = if p.triggers.is_empty() {
                String::new()
            } else {
                format!(" _({})_", p.triggers.join(", "))
            };
            lines.push(format!(
                "• `/p {}`{} — {} ({} steps)",
                p.name,
                trig,
                if p.description.trim().is_empty() {
                    "Custom recipe"
                } else {
                    p.description.trim()
                },
                p.steps.len()
            ));
        }
        lines.push(String::new());
        lines.push(
            "Trigger with `/p <name> [note]` or `implement protocol <name> [note]` (`--dry-run` previews)."
                .into(),
        );
        lines.join("\n")
    };
    let sent = send_cc_reply(state, &env.self_chat_jid, "protocols", &body).await;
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

pub(super) async fn handle_protocol_run_wa(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    name: &str,
    note: Option<String>,
    dry_run: bool,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let Some(spec) = find_protocol(name) else {
        let avail: Vec<String> = load_all_protocols().into_iter().map(|p| p.name).collect();
        let hint = if avail.is_empty() {
            "No protocols installed yet (`omafind protocol new <name>`).".to_string()
        } else {
            format!("Available: {}", avail.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", "))
        };
        let sent = send_cc_reply(
            state,
            jid,
            "protocol not found",
            &format!("Unknown protocol `{name}`.\n{hint}"),
        )
        .await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "failed",
                trace_note: Some(&format!("Unknown protocol: {name}")),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    };

    let ctx = ProtocolExecContext {
        trigger_text: env.text.clone(),
        note,
        dry_run,
        wa_chat_jid: Some(jid.clone()),
        origin_msg_id: Some(env.message_id.clone()),
        direct_media: env.media.clone(),
        quoted_media: env.quoted_media.clone(),
        quoted_stanza_id: env.quoted_stanza_id.clone(),
    };

    let run = execute_protocol_run(state, &spec, ctx, Some(&env.message_id), 0).await;
    finish_protocol_wa_reply(state, env, &spec.name, &run, dry_run, started).await;
}

/// Sends the final WhatsApp summary (unless `approve_draft` already sent a review card) and
/// closes the Command Centre audit row for a fresh or resumed protocol run.
async fn finish_protocol_wa_reply(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    spec_name: &str,
    run: &ProtocolRunRecord,
    dry_run: bool,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let audit_status = match run.status.as_str() {
        "awaiting_approval" => "awaiting_confirm",
        "completed" => "completed",
        "cancelled" => "cancelled",
        _ => "failed",
    };

    // When `approve_draft` ran, it already sent the interactive WhatsApp review card!
    // Otherwise (dry-run, error, or non-approval protocol), send the final summary reply.
    let response_text = if run.status == "awaiting_approval" {
        run.summary.clone()
    } else {
        let badge = if dry_run {
            format!("protocol · {spec_name} (dry-run)")
        } else if run.status == "completed" {
            format!("protocol · {spec_name} ✓")
        } else {
            format!("protocol · {spec_name} error")
        };
        send_cc_reply(state, jid, &badge, &run.summary).await
    };

    update_audit_entry(
        state,
        &env.message_id,
        AuditUpdate {
            status: audit_status,
            challenge_code: run.challenge_code.as_deref(),
            response_text: Some(&response_text),
            elapsed_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        },
    );
}

/// WhatsApp `/p resume [run_id]` — retries a failed run from the step that failed.
pub(super) async fn handle_protocol_resume_wa(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    run_id: Option<String>,
    started: Instant,
) {
    let origin = Some((env.self_chat_jid.clone(), env.message_id.clone()));
    match resume_protocol_run(state, run_id.as_deref(), origin, Some(&env.message_id)).await {
        Ok(run) => {
            let dry_run = serde_json::from_str::<Value>(&run.step_outputs_json)
                .ok()
                .and_then(|v| v.pointer("/inputs/dry_run").and_then(Value::as_bool))
                .unwrap_or(false);
            let name = run.protocol_name.clone();
            finish_protocol_wa_reply(state, env, &name, &run, dry_run, started).await;
        }
        Err(err) => {
            let sent = send_cc_reply(state, &env.self_chat_jid, "protocol resume", &err).await;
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

/// Resumes a `failed` protocol run from the step that failed, reusing the persisted outputs
/// of every step that already succeeded. Already-archived files are NOT re-saved and the
/// (already consumed) media tray is not needed. With `run_id = None`, picks the most recent
/// failed run. `wa_origin = Some((jid, msg_id))` routes review cards to the resuming chat;
/// otherwise the run's original WhatsApp chat (if any) is reused.
pub(crate) async fn resume_protocol_run(
    state: &Arc<DaemonState>,
    run_id: Option<&str>,
    wa_origin: Option<(String, String)>,
    audit_id: Option<&str>,
) -> Result<ProtocolRunRecord, String> {
    let mut rec = {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        match run_id.map(|s| s.trim().trim_matches('`')).filter(|s| !s.is_empty()) {
            Some(id) => db
                .get_protocol_run(id)?
                .ok_or_else(|| format!("Protocol run `{id}` not found."))?,
            None => db
                .list_protocol_runs(50)?
                .into_iter()
                .find(|r| r.status == "failed")
                .ok_or_else(|| "No failed protocol run to resume.".to_string())?,
        }
    };
    if rec.status != "failed" {
        return Err(format!(
            "Run `{}` is `{}` — only failed runs can be resumed.",
            rec.run_id, rec.status
        ));
    }
    let spec = find_protocol(&rec.protocol_name)
        .ok_or_else(|| format!("Protocol `{}` is no longer installed.", rec.protocol_name))?;
    let start_idx = rec.current_step_idx;
    if start_idx >= spec.steps.len() {
        return Err(format!(
            "Run `{}` failed at step #{start_idx}, but `{}` now has only {} step(s); start a fresh run.",
            rec.run_id,
            spec.name,
            spec.steps.len()
        ));
    }
    let vars: HashMap<String, Value> = serde_json::from_str(&rec.step_outputs_json)
        .map_err(|e| format!("Run `{}` has unreadable step outputs: {e}", rec.run_id))?;
    if let Some(missing) = spec.steps[..start_idx].iter().find(|s| !vars.contains_key(&s.id)) {
        return Err(format!(
            "Recipe `{}` changed since run `{}` (no saved output for step `{}`); start a fresh run.",
            spec.name, rec.run_id, missing.id
        ));
    }

    let inputs = vars.get("inputs");
    let note = inputs
        .and_then(|v| v.get("note"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dry_run = inputs
        .and_then(|v| v.get("dry_run"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (wa_chat_jid, origin_msg_id) = match wa_origin {
        Some((jid, mid)) => (Some(jid), Some(mid)),
        None => (rec.wa_chat_jid.clone(), None),
    };
    let ctx = ProtocolExecContext {
        trigger_text: rec.trigger_text.clone(),
        note,
        dry_run,
        wa_chat_jid: wa_chat_jid.clone(),
        origin_msg_id,
        ..Default::default()
    };

    while rec.trace_steps.last().is_some_and(|l| l.starts_with('✗')) {
        rec.trace_steps.pop();
    }
    let resume_line = format!(
        "↻ resumed at step `{}` ({} of {})",
        spec.steps[start_idx].id,
        start_idx + 1,
        spec.steps.len()
    );
    rec.trace_steps.push(resume_line.clone());
    rec.status = "running".into();
    rec.summary.clear();
    if wa_chat_jid.is_some() {
        rec.wa_chat_jid = wa_chat_jid;
    }
    rec.updated_at = unix_secs();
    persist_run(state, &rec);
    if let Some(aid) = audit_id {
        update_audit_entry(
            state,
            aid,
            AuditUpdate {
                status: "running",
                trace_note: Some(&resume_line),
                ..Default::default()
            },
        );
    }
    audit_cc(
        state,
        "protocol_resumed",
        &format!(
            "run_id={} protocol={} from_step={}",
            rec.run_id, spec.name, spec.steps[start_idx].id
        ),
    );

    let template_now = rec.created_at;
    Ok(drive_protocol_steps(state, &spec, &ctx, audit_id, 0, rec, vars, start_idx, template_now).await)
}

/// Core reusable Protocol DAG executor shared by WhatsApp Command Centre, Desktop TUI, and CLI IPC.
pub(crate) async fn execute_protocol_run(
    state: &Arc<DaemonState>,
    spec: &ProtocolSpec,
    ctx: ProtocolExecContext,
    audit_id: Option<&str>,
    depth: usize,
) -> ProtocolRunRecord {
    let now = unix_secs();
    let run_id = format!("prun_{}", generate_random_hex(6));
    let mut rec = ProtocolRunRecord {
        run_id: run_id.clone(),
        protocol_name: spec.name.clone(),
        trigger_text: ctx.trigger_text.clone(),
        status: "running".into(),
        current_step_idx: 0,
        step_outputs_json: "{}".into(),
        trace_steps: Vec::new(),
        draft_id: None,
        challenge_code: None,
        wa_chat_jid: ctx.wa_chat_jid.clone(),
        wa_review_msg_id: None,
        summary: String::new(),
        created_at: now,
        updated_at: now,
    };

    if depth > MAX_PROTOCOL_RECURSION_DEPTH {
        rec.status = "failed".into();
        rec.summary = format!(
            "Protocol `{}` exceeded maximum nested recursion depth ({MAX_PROTOCOL_RECURSION_DEPTH}).",
            spec.name
        );
        persist_run(state, &rec);
        return rec;
    }

    let mut vars: HashMap<String, Value> = HashMap::new();
    vars.insert(
        "inputs".into(),
        json!({
            "note": ctx.note.clone().unwrap_or_default(),
            "protocol": spec.name,
            "dry_run": ctx.dry_run,
        }),
    );

    persist_run(state, &rec);

    drive_protocol_steps(state, spec, &ctx, audit_id, depth, rec, vars, 0, now).await
}

/// Executes `spec.steps[start_idx..]` against an existing run record + variable scope.
/// Shared by fresh runs and `/p resume` (which restores `vars` from `step_outputs_json`).
/// `template_now` pins `{{date:...}}` rendering to the run's original creation time so a
/// resumed run keeps writing into the same dated folders/subjects.
#[allow(clippy::too_many_arguments)]
async fn drive_protocol_steps(
    state: &Arc<DaemonState>,
    spec: &ProtocolSpec,
    ctx: &ProtocolExecContext,
    audit_id: Option<&str>,
    depth: usize,
    mut rec: ProtocolRunRecord,
    mut vars: HashMap<String, Value>,
    start_idx: usize,
    template_now: i64,
) -> ProtocolRunRecord {
    let now = template_now;
    for (idx, step) in spec.steps.iter().enumerate().skip(start_idx) {
        rec.current_step_idx = idx;
        let step_t0 = Instant::now();
        let step_label = step
            .label
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(step.id.as_str());

        let step_res = execute_single_step(
            state,
            spec,
            step,
            ctx,
            &vars,
            &mut rec,
            audit_id,
            depth,
            now,
        )
        .await;

        match step_res {
            Ok((step_val, trace_msg, paused)) => {
                let elapsed = step_t0.elapsed().as_millis();
                let line = format!("✓ [{}] {step_label}: {trace_msg} ({elapsed}ms)", step.id);
                rec.trace_steps.push(line.clone());
                if let Some(aid) = audit_id {
                    update_audit_entry(
                        state,
                        aid,
                        AuditUpdate {
                            status: if paused { "awaiting_confirm" } else { "running" },
                            trace_note: Some(&line),
                            ..Default::default()
                        },
                    );
                }
                vars.insert(step.id.clone(), step_val);
                rec.step_outputs_json = serde_json::to_string(&vars).unwrap_or_else(|_| "{}".into());
                rec.updated_at = unix_secs();
                if paused {
                    rec.status = "awaiting_approval".into();
                    persist_run(state, &rec);
                    return rec;
                }
                persist_run(state, &rec);
            }
            Err(err) => {
                let line = format!("✗ [{}] {step_label}: {err}", step.id);
                rec.trace_steps.push(line.clone());
                rec.status = "failed".into();
                rec.summary = format!(
                    "Protocol `{}` failed at step `{}`:\n{err}\n\n**Progress:**\n{}",
                    spec.name,
                    step.id,
                    rec.trace_steps.join("\n")
                );
                rec.updated_at = unix_secs();
                if let Some(aid) = audit_id {
                    update_audit_entry(
                        state,
                        aid,
                        AuditUpdate {
                            status: "failed",
                            trace_note: Some(&line),
                            ..Default::default()
                        },
                    );
                }
                persist_run(state, &rec);
                return rec;
            }
        }
    }

    rec.status = "completed".into();
    if rec.summary.trim().is_empty() {
        let mode_tag = if ctx.dry_run { " (dry-run preview)" } else { "" };
        rec.summary = format!(
            "**Protocol `{}` completed{mode_tag}**\n{}",
            spec.name,
            rec.trace_steps.join("\n")
        );
    }
    rec.updated_at = unix_secs();
    persist_run(state, &rec);
    audit_cc(
        state,
        "protocol_completed",
        &format!(
            "run_id={} protocol={} dry_run={} steps={}",
            rec.run_id,
            spec.name,
            ctx.dry_run,
            rec.trace_steps.len()
        ),
    );
    rec
}

type StepFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<(Value, String, bool), String>> + Send + 'a>,
>;

#[allow(clippy::too_many_arguments)]
fn execute_single_step<'a>(
    state: &'a Arc<DaemonState>,
    spec: &'a ProtocolSpec,
    step: &'a ProtocolStep,
    ctx: &'a ProtocolExecContext,
    vars: &'a HashMap<String, Value>,
    rec: &'a mut ProtocolRunRecord,
    audit_id: Option<&'a str>,
    depth: usize,
    now_unix: i64,
) -> StepFuture<'a> {
    Box::pin(async move {
        match step.op {
            ProtocolOp::SaveMedia => {
                let raw_dest = step
                    .dest
                    .as_deref()
                    .unwrap_or("~/Downloads/omafind/{{date:%Y-%m-%d}}/");
                let rendered_dest = render_template(raw_dest, vars, now_unix);
                let media_batch =
                    collect_media_for_protocol(state, ctx, spec.inputs.media_window_mins);
                let required = spec.inputs.media.eq_ignore_ascii_case("required")
                    || spec.inputs.media.eq_ignore_ascii_case("recent_batch")
                    || spec.inputs.media.is_empty();

                if media_batch.is_empty() {
                    if ctx.dry_run {
                        return Ok((
                            json!({
                                "dir": rendered_dest,
                                "paths": [],
                                "filenames": [],
                                "count": 0,
                                "ocr_summaries": "",
                            }),
                            format!("would save tray attachments into `{rendered_dest}` (tray currently empty)"),
                            false,
                        ));
                    }
                    if required {
                        return Err(format!(
                            "No unconsumed WhatsApp files found in the last {} min. Drop your files in Me (Self) first, then run `/p {}`.",
                            spec.inputs.media_window_mins.clamp(1, 120),
                            spec.name
                        ));
                    }
                    return Ok((
                        json!({
                            "dir": rendered_dest,
                            "paths": [],
                            "filenames": [],
                            "count": 0,
                            "ocr_summaries": "",
                        }),
                        "0 files in tray (optional)".into(),
                        false,
                    ));
                }

                if ctx.dry_run {
                    let names: Vec<String> = media_batch
                        .iter()
                        .map(|(_, m)| {
                            m.file_name
                                .clone()
                                .unwrap_or_else(|| format!("wa-{}", m.kind.as_str()))
                        })
                        .collect();
                    return Ok((
                        json!({
                            "dir": rendered_dest,
                            "paths": names.iter().map(|n| format!("{rendered_dest}{n}")).collect::<Vec<_>>(),
                            "filenames": names,
                            "count": media_batch.len(),
                            "ocr_summaries": "[dry-run OCR skipped]",
                        }),
                        format!(
                            "would save {} file(s) -> `{rendered_dest}`",
                            media_batch.len()
                        ),
                        false,
                    ));
                }

                let default_dir = home_dir().join("Downloads/omafind");
                let mut saved_paths: Vec<String> = Vec::new();
                let mut saved_names: Vec<String> = Vec::new();
                let mut ocr_snippets: Vec<String> = Vec::new();
                let mut consumed_ids: Vec<String> = Vec::new();
                let mut final_dir = rendered_dest.clone();

                for (maybe_msg_id, media) in &media_batch {
                    let resolved = resolve_save_target(
                        Some(&rendered_dest),
                        false,
                        media,
                        &state.policy,
                        &default_dir,
                        now_unix,
                    )?;
                    if resolved.requires_confirm {
                        return Err(format!(
                            "Protocol destination `{}` is outside trusted roots (`~/Documents`, `~/Downloads`, `~/Pictures`, or configured indexed roots).",
                            display_tilde(&resolved.path)
                        ));
                    }

                    let bytes = state.wa_sender.download_media(media).await?;
                    let final_path = deduplicate_path(&resolved.path);
                    let parent = final_path
                        .parent()
                        .ok_or_else(|| "Invalid save destination parent directory.".to_string())?;
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("Failed creating `{}`: {e}", display_tilde(parent))
                    })?;
                    let tmp_path = parent.join(format!(
                        ".{}.omafind.tmp.{}",
                        final_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("proto"),
                        generate_random_hex(4)
                    ));
                    if let Err(e) =
                        fs::write(&tmp_path, &bytes).and_then(|_| fs::rename(&tmp_path, &final_path))
                    {
                        let _ = fs::remove_file(&tmp_path);
                        return Err(format!(
                            "Failed writing `{}`: {e}",
                            display_tilde(&final_path)
                        ));
                    }

                    final_dir = display_tilde(parent);
                    let fname = final_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file")
                        .to_string();
                    let abs_str = final_path.to_string_lossy().into_owned();
                    let sha_short: String = sha256_bytes_hex(&bytes).chars().take(10).collect();

                    // Index immediately (with OCR if enabled) and capture concise OCR excerpt for LLM steps.
                    let st_idx = Arc::clone(state);
                    let p_idx = final_path.clone();
                    let run_ocr = step.ocr;
                    let maybe_excerpt = tokio::task::spawn_blocking(move || {
                        let _ = crate::indexer::index_file(&st_idx, &p_idx);
                        if run_ocr {
                            omafind_core::extract::extract_document_text_with_opts(&p_idx, 25, true)
                                .ok()
                                .flatten()
                                .map(|ex| {
                                    ex.text.chars().take(600).collect::<String>()
                                })
                        } else {
                            None
                        }
                    })
                    .await
                    .ok()
                    .flatten();

                    if let Some(ex) = maybe_excerpt.filter(|s| !s.trim().is_empty()) {
                        ocr_snippets.push(format!("[File: {fname}]\n{}", redact_secrets(&ex)));
                    }
                    audit_cc(
                        state,
                        "protocol_save_media",
                        &format!(
                            "protocol={} size={} sha256={} path={}",
                            spec.name,
                            bytes.len(),
                            sha_short,
                            final_path.display()
                        ),
                    );
                    saved_paths.push(abs_str);
                    saved_names.push(fname);
                    if let Some(mid) = maybe_msg_id {
                        consumed_ids.push(mid.clone());
                    }
                }

                mark_tray_items_consumed(state, &consumed_ids);
                state.notify_update("protocol_save");

                let count = saved_paths.len();
                let trace = format!("saved {count} file(s) to `{final_dir}`");
                Ok((
                    json!({
                        "dir": final_dir,
                        "paths": saved_paths,
                        "filenames": saved_names,
                        "count": count,
                        "ocr_summaries": ocr_snippets.join("\n\n"),
                    }),
                    trace,
                    false,
                ))
            }
            ProtocolOp::GetLatestThread | ProtocolOp::SearchMessages => {
                let query = step
                    .query
                    .as_deref()
                    .map(|q| render_template(q, vars, now_unix))
                    .unwrap_or_default();
                let sender = step
                    .sender
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .filter(|s| !s.trim().is_empty());
                let connector = step.connector.clone();
                let limit = step.limit.unwrap_or(4).clamp(1, 10);

                let st = Arc::clone(state);
                let q_c = query.clone();
                let s_c = sender.clone();
                let conn_c = connector.clone();
                let (hits, latest_thread) = tokio::task::spawn_blocking(move || {
                    let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                    let filter = MessageFilter {
                        connector: conn_c.as_deref(),
                        sender: s_c.as_deref(),
                        since_ts: None,
                        archived: None,
                        allow_private: true,
                        limit,
                        order: Default::default(),
                    };
                    let hits = db.search_messages_by_filter(&q_c, &filter)?;
                    let thread = if let Some(first) = hits.first() {
                        db.get_thread(&first.thread_id, true, 6).unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    Ok::<_, String>((hits, thread))
                })
                .await
                .map_err(|e| e.to_string())??;

                if let Some(top) = hits.first() {
                    let latest_body = latest_thread
                        .last()
                        .map(|m| m.body_text.clone())
                        .unwrap_or_else(|| top.snippet.clone());
                    let reply_to = extract_email_address(&top.sender).unwrap_or_default();
                    let subject = top.subject.trim().to_string();
                    let thread_text = latest_thread
                        .iter()
                        .rev()
                        .take(3)
                        .rev()
                        .map(|m| {
                            format!(
                                "[{}] {}: {}",
                                omafind_core::util::format_unix_local(m.sent_at),
                                m.sender,
                                m.body_text.chars().take(600).collect::<String>()
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n---\n");
                    let trace = format!(
                        "found {} msg(s) · top `{}`",
                        hits.len(),
                        if subject.is_empty() {
                            &top.chat_or_folder
                        } else {
                            &subject
                        }
                    );
                    Ok((
                        json!({
                            "found": true,
                            "thread_id": top.thread_id,
                            "message_id": top.id,
                            "subject": subject,
                            "sender": top.sender,
                            "reply_to": reply_to,
                            "latest": latest_body.chars().take(1400).collect::<String>(),
                            "thread_text": thread_text,
                        }),
                        trace,
                        false,
                    ))
                } else {
                    Ok((
                        json!({
                            "found": false,
                            "thread_id": "",
                            "message_id": "",
                            "subject": "",
                            "sender": "",
                            "reply_to": "",
                            "latest": "",
                            "thread_text": "",
                        }),
                        "0 matching messages".into(),
                        false,
                    ))
                }
            }
            ProtocolOp::SearchDocs => {
                let query = step
                    .query
                    .as_deref()
                    .map(|q| render_template(q, vars, now_unix))
                    .unwrap_or_default();
                let limit = step.limit.unwrap_or(5).clamp(1, 10);
                let st = Arc::clone(state);
                let q_c = query.clone();
                let hits = tokio::task::spawn_blocking(move || {
                    let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                    db.search_documents(&q_c, None, None, true, limit)
                })
                .await
                .map_err(|e| e.to_string())??;

                let paths: Vec<String> = hits.iter().map(|h| h.path.clone()).collect();
                let top_path = paths.first().cloned().unwrap_or_default();
                let summaries = hits
                    .iter()
                    .take(3)
                    .map(|h| format!("[{}] {}", h.title, h.snippet.chars().take(400).collect::<String>()))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let trace = format!("found {} doc(s)", hits.len());
                Ok((
                    json!({
                        "count": hits.len(),
                        "paths": paths,
                        "top_path": top_path,
                        "summaries": summaries,
                    }),
                    trace,
                    false,
                ))
            }
            ProtocolOp::Template => {
                let raw = step.text.as_deref().unwrap_or("");
                let rendered = render_template(raw, vars, now_unix);
                let subj = step
                    .subject
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                Ok((
                    json!({
                        "text": rendered,
                        "body": rendered,
                        "subject": subj,
                    }),
                    format!("rendered {} chars", rendered.chars().count()),
                    false,
                ))
            }
            ProtocolOp::LlmDraft => {
                let instruction = step
                    .instruction
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_else(|| "Draft a concise, polite email summarizing the attached files.".into());
                let context_blocks = resolve_string_list(&step.context, vars, now_unix);
                let fallback_subject = step
                    .subject
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();

                if ctx.dry_run {
                    return Ok((
                        json!({
                            "subject": fallback_subject,
                            "body": format!("[dry-run LLM draft for: {}]", instruction.chars().take(120).collect::<String>()),
                        }),
                        "dry-run (skipped local LLM call)".into(),
                        false,
                    ));
                }

                let step_idx = spec.steps.iter().position(|s| s.id == step.id).unwrap_or(0);
                let (identity, recipients) =
                    protocol_draft_target(state, spec, step_idx, vars, now_unix);
                let prompt = compose_prompt(
                    &instruction,
                    &fallback_subject,
                    &context_blocks,
                    &recipients,
                    &identity,
                );
                let (subject, body) =
                    generate_local_protocol_draft(state, &prompt, &identity, &fallback_subject)
                        .await?;

                Ok((
                    json!({
                        "subject": subject,
                        "body": body,
                    }),
                    format!("drafted via {}", state.config.ollama.chat_model),
                    false,
                ))
            }
            ProtocolOp::CreateEmailDraft | ProtocolOp::CreateWhatsappDraft => {
                let connector = if step.op == ProtocolOp::CreateWhatsappDraft {
                    "whatsapp"
                } else {
                    "email"
                };
                // Security invariant: `to:` and `attachments:` come strictly from deterministic
                // TOML config or verified step outputs — never from freeform LLM text!
                let to = resolve_string_list(&step.to, vars, now_unix);
                if to.is_empty() {
                    return Err(format!(
                        "Step `{}` has no resolved `to` recipients.",
                        step.id
                    ));
                }
                let cc = resolve_string_list(&step.cc, vars, now_unix);
                let subject = step
                    .subject
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                let body = step
                    .body
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                if body.trim().is_empty() {
                    return Err(format!("Step `{}` produced an empty draft body.", step.id));
                }
                let attachments = resolve_string_list(&step.attachments, vars, now_unix);

                if ctx.dry_run {
                    return Ok((
                        json!({
                            "id": "dr_dryrun",
                            "to": to,
                            "subject": subject,
                            "attachments": attachments,
                        }),
                        format!(
                            "would create {connector} draft to {} ({} attachment(s))",
                            to.join(", "),
                            attachments.len()
                        ),
                        false,
                    ));
                }

                let (clean_to, clean_cc, safe_atts) = if connector == "whatsapp" {
                    let clean_jids = validate_whatsapp_jids(&to)?;
                    if cc.iter().any(|c| !c.trim().is_empty()) {
                        return Err("WhatsApp drafts do not support CC recipients.".into());
                    }
                    if !attachments.is_empty() {
                        return Err("WhatsApp drafts do not support file attachments.".into());
                    }
                    (clean_jids, Vec::new(), Vec::new())
                } else {
                    let safe = validate_attachment_paths(
                        &state.policy,
                        &attachments,
                        state.config.indexer.max_file_size_mb,
                    )?;
                    (to.clone(), cc, safe)
                };

                let input = DraftInput {
                    connector: connector.into(),
                    to: clean_to.clone(),
                    cc: clean_cc,
                    subject: subject.clone(),
                    body,
                    attachments: safe_atts.clone(),
                    reply_to_message_id: None,
                };
                let st = Arc::clone(state);
                let draft = tokio::task::spawn_blocking(move || {
                    let db = st.db.lock().map_err(|e| e.to_string())?;
                    db.create_draft(&input, DRAFT_TTL_SECS)
                })
                .await
                .map_err(|e| e.to_string())??;

                rec.draft_id = Some(draft.draft_id.clone());
                state.notify_update("draft_created");

                let trace = format!(
                    "created `{}` to {} ({} attachment(s))",
                    draft.draft_id,
                    clean_to.join(", "),
                    safe_atts.len()
                );
                Ok((
                    json!({
                        "id": draft.draft_id,
                        "to": draft.to,
                        "subject": draft.subject,
                        "attachments": draft.attachments,
                    }),
                    trace,
                    false,
                ))
            }
            ProtocolOp::ApproveDraft => {
                let draft_id_raw = step
                    .draft_id
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| rec.draft_id.clone())
                    .ok_or_else(|| "approve_draft requires `draft_id`.".to_string())?;

                if ctx.dry_run {
                    return Ok((
                        json!({
                            "draft_id": draft_id_raw,
                            "status": "dry_run",
                        }),
                        format!("would send WhatsApp review card + `/ok` gate for `{draft_id_raw}`"),
                        false,
                    ));
                }

                let draft = {
                    let db = state.db_reader.lock().map_err(|e| e.to_string())?;
                    db.get_draft(&draft_id_raw)?
                        .ok_or_else(|| format!("Draft `{draft_id_raw}` not found."))?
                };

                let origin_id = ctx
                    .origin_msg_id
                    .clone()
                    .unwrap_or_else(|| rec.run_id.clone());
                let summary = format!(
                    "Protocol `{}` -> Send {} to {} ({})",
                    spec.name,
                    draft.connector,
                    draft.to.join(", "),
                    draft.display_title()
                );
                let code = state.command_centre.gate.issue_challenge(
                    &origin_id,
                    unix_secs(),
                    state.config.remote.confirm_ttl_secs.max(600),
                    summary.clone(),
                    PendingAction::SendDraft {
                        draft_id: draft.draft_id.clone(),
                        content_digest: draft_content_digest(&draft),
                    },
                );

                let card = format_protocol_draft_review_card(
                    &spec.name,
                    &draft,
                    &code,
                    step.allow_edit_reply,
                );
                rec.draft_id = Some(draft.draft_id.clone());
                rec.challenge_code = Some(code.clone());
                rec.summary = card.clone();

                if let Some(ref jid) = ctx.wa_chat_jid {
                    let (sent_payload, wa_msg_id) = send_cc_reply_with_id(
                        state,
                        jid,
                        &format!("protocol · {} · review", spec.name),
                        &card,
                    )
                    .await;
                    rec.summary = sent_payload;
                    if let Some(mid) = wa_msg_id {
                        rec.wa_review_msg_id = Some(mid.clone());
                        if step.allow_edit_reply {
                            if let Ok(db) = state.db.lock() {
                                let _ = db.set_kv(
                                    &format!("{WA_PROTO_REPLY_KV_PREFIX}{mid}"),
                                    &rec.run_id,
                                );
                            }
                        }
                    }
                }
                notify_desktop(
                    state,
                    "normal",
                    &format!("omafind · Protocol {} Review", spec.name),
                    &summary,
                );
                if let Some(aid) = audit_id {
                    update_audit_entry(
                        state,
                        aid,
                        AuditUpdate {
                            status: "awaiting_confirm",
                            challenge_code: Some(&code),
                            ..Default::default()
                        },
                    );
                }

                Ok((
                    json!({
                        "draft_id": draft.draft_id,
                        "challenge_code": code,
                        "status": "awaiting_approval",
                    }),
                    format!("review card sent · awaiting `/ok {code}`"),
                    true,
                ))
            }
            ProtocolOp::RunAction => {
                let action_name = step
                    .action
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                if action_name.trim().is_empty() {
                    return Err("run_action step missing `action` name.".into());
                }
                if ctx.dry_run {
                    return Ok((
                        json!({ "action": action_name, "dry_run": true }),
                        format!("would run action `{action_name}`"),
                        false,
                    ));
                }
                match action_name.to_ascii_lowercase().as_str() {
                    "reindex" => {
                        let st = Arc::clone(state);
                        let sum = tokio::task::spawn_blocking(move || crate::full_scan(&st))
                            .await
                            .map_err(|e| e.to_string())??;
                        Ok((
                            json!({
                                "indexed": sum.indexed,
                                "skipped": sum.skipped,
                                "duration_ms": sum.duration_ms,
                            }),
                            format!("reindexed {} files ({}ms)", sum.indexed, sum.duration_ms),
                            false,
                        ))
                    }
                    "sync-mail" => {
                        let sum = crate::ipc::sync_email_now(state).await?;
                        Ok((
                            json!({
                                "folders": sum.folders_synced,
                                "messages": sum.messages_upserted,
                            }),
                            format!("synced {} email(s)", sum.messages_upserted),
                            false,
                        ))
                    }
                    other => Err(format!(
                        "Protocol `run_action` currently supports built-ins `reindex` and `sync-mail` (got `{other}`)."
                    )),
                }
            }
            ProtocolOp::Agy => {
                if !state.config.remote.enable_agy {
                    return Err(
                        "Protocol `agy` step blocked because `[remote] enable_agy = false` in config.toml."
                            .into(),
                    );
                }
                let prompt = step
                    .instruction
                    .as_deref()
                    .or(step.text.as_deref())
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                let cwd = step
                    .cwd
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix));
                if prompt.trim().is_empty() {
                    return Err("agy step requires `instruction`.".into());
                }
                if ctx.dry_run {
                    return Ok((
                        json!({ "prompt": prompt, "cwd": cwd, "plan_only": step.plan_only }),
                        format!(
                            "would run `agy{}`: {}",
                            if step.plan_only { " --plan" } else { "" },
                            prompt.chars().take(60).collect::<String>()
                        ),
                        false,
                    ));
                }
                let origin_id = ctx
                    .origin_msg_id
                    .clone()
                    .unwrap_or_else(|| rec.run_id.clone());
                let code = state.command_centre.gate.issue_challenge(
                    &origin_id,
                    unix_secs(),
                    state.config.remote.confirm_ttl_secs,
                    format!("Protocol `{}` -> agy: {prompt}", spec.name),
                    PendingAction::Agy {
                        prompt: prompt.clone(),
                        cwd: cwd.clone(),
                        model: None,
                        resume_id: None,
                        plan_only: step.plan_only,
                        ephemeral: false,
                    },
                );
                rec.challenge_code = Some(code.clone());
                let msg = format!(
                    "**Confirm Antigravity task from protocol `{}`**\nPrompt: {prompt}\n\nReply `/ok {code}` to start or `/cancel {code}` to abort.",
                    spec.name
                );
                rec.summary = msg.clone();
                if let Some(ref jid) = ctx.wa_chat_jid {
                    let sent = send_cc_reply(state, jid, "confirm required", &msg).await;
                    rec.summary = sent;
                }
                Ok((
                    json!({ "challenge_code": code, "status": "awaiting_approval" }),
                    format!("agy task gated · awaiting `/ok {code}`"),
                    true,
                ))
            }
            ProtocolOp::Protocol => {
                let sub_name = step
                    .protocol
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .unwrap_or_default();
                let Some(sub_spec) = find_protocol(&sub_name) else {
                    return Err(format!("Nested sub-protocol `{sub_name}` not found."));
                };
                let sub_note = step
                    .note
                    .as_deref()
                    .map(|s| render_template(s, vars, now_unix))
                    .filter(|s| !s.trim().is_empty());
                let sub_ctx = ProtocolExecContext {
                    trigger_text: format!("/p {sub_name}"),
                    note: sub_note,
                    ..ctx.clone()
                };
                let sub_run =
                    execute_protocol_run(state, &sub_spec, sub_ctx, audit_id, depth + 1).await;
                if sub_run.status == "failed" {
                    return Err(format!(
                        "Sub-protocol `{sub_name}` failed: {}",
                        sub_run.summary
                    ));
                }
                let paused = sub_run.status == "awaiting_approval";
                if paused {
                    rec.draft_id = sub_run.draft_id.clone();
                    rec.challenge_code = sub_run.challenge_code.clone();
                    rec.wa_review_msg_id = sub_run.wa_review_msg_id.clone();
                    rec.summary = sub_run.summary.clone();
                }
                let sub_outputs: Value =
                    serde_json::from_str(&sub_run.step_outputs_json).unwrap_or(json!({}));
                Ok((
                    json!({
                        "run_id": sub_run.run_id,
                        "status": sub_run.status,
                        "outputs": sub_outputs,
                    }),
                    format!("sub-protocol `{sub_name}` -> {}", sub_run.status),
                    paused,
                ))
            }
        }
    })
}

fn format_protocol_draft_review_card(
    protocol_name: &str,
    draft: &DraftRecord,
    code: &str,
    allow_edit_reply: bool,
) -> String {
    let mut lines = vec![
        format!("**Protocol `{protocol_name}` — Review Draft**"),
        format!("**To:** `{}`", draft.to.join(", ")),
    ];
    if !draft.cc.is_empty() {
        lines.push(format!("**Cc:** `{}`", draft.cc.join(", ")));
    }
    if !draft.subject.trim().is_empty() {
        lines.push(format!("**Subject:** {}", draft.subject.trim()));
    }
    if !draft.attachments.is_empty() {
        let att_list: Vec<String> = draft
            .attachments
            .iter()
            .map(|p| {
                let path = PathBuf::from(p);
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(p.as_str());
                let sz = fs::metadata(&path)
                    .map(|m| format!(" ({})", format_bytes(m.len())))
                    .unwrap_or_default();
                format!("`{name}`{sz}")
            })
            .collect();
        lines.push(format!(
            "**Attachments ({}):** {}",
            draft.attachments.len(),
            att_list.join(", ")
        ));
    }
    lines.push(String::new());
    lines.push(draft.body.trim().to_string());
    lines.push(String::new());
    if allow_edit_reply {
        lines.push(format!(
            "Swipe-reply `ok` (or `/ok {code}`) to send · `cancel` to abort · or reply with edit instructions to revise."
        ));
    } else {
        lines.push(format!(
            "Reply `/ok {code}` (or swipe-reply `ok`) to send, or `/cancel {code}` to abort."
        ));
    }
    lines.join("\n")
}

/// Sender identity + recipients for a protocol's email draft, resolved from the first
/// `create_*_draft` step after `from_idx` (sign-off only for email, never for WhatsApp).
fn protocol_draft_target(
    state: &DaemonState,
    spec: &ProtocolSpec,
    from_idx: usize,
    vars: &HashMap<String, Value>,
    now_unix: i64,
) -> (EmailIdentity, Vec<String>) {
    let next = spec.steps.iter().skip(from_idx + 1).find(|s| {
        matches!(s.op, ProtocolOp::CreateEmailDraft | ProtocolOp::CreateWhatsappDraft)
    });
    let recipients = next
        .map(|s| resolve_string_list(&s.to, vars, now_unix))
        .unwrap_or_default();
    let identity = match next.map(|s| s.op) {
        Some(ProtocolOp::CreateWhatsappDraft) => EmailIdentity::default(),
        _ => state
            .config
            .connectors
            .resolve_send_account(None, None)
            .map(EmailIdentity::from_config)
            .unwrap_or_default(),
    };
    (identity, recipients)
}

/// Runs a guarded local draft generation: fenced prompt → schema-constrained JSON from local
/// Ollama → deterministic cleanup (scaffold-echo removal, fixed sign-off) → quality gate.
async fn generate_local_protocol_draft(
    state: &DaemonState,
    prompt: &DraftPrompt,
    identity: &EmailIdentity,
    fallback_subject: &str,
) -> Result<(String, String), String> {
    if !state.config.ollama.enabled {
        return Err("Local Ollama is disabled in config.toml.".into());
    }
    let client = OllamaClient::new(&state.config.ollama.url)?
        .with_keep_alive(state.config.ollama.effective_keep_alive());
    let schema = json!({
        "type": "object",
        "properties": {
            "subject": { "type": "string" },
            "body": { "type": "string" }
        },
        "required": ["subject", "body"]
    });
    let timeout_secs = state.config.ollama.draft_timeout();
    let raw = client
        .chat_json_schema_with_timeout(
            &state.config.ollama.chat_model,
            &prompt.system,
            &prompt.user,
            &schema,
            600,
            timeout_secs,
        )
        .await
        .map_err(|e| {
            if e.contains("timed out") {
                format!(
                    "{e}\nTip: raise `draft_timeout_secs` under `[ollama]` in config.toml \
                     (currently {timeout_secs}s), then `/p resume` to retry from this step."
                )
            } else {
                format!("{e}\nRetry from this step with `/p resume`.")
            }
        })?;
    let parsed: Value =
        serde_json::from_str(raw.trim()).map_err(|e| format!("Invalid LLM draft JSON: {e}"))?;
    let subj = finalize_subject(
        parsed.get("subject").and_then(Value::as_str).unwrap_or(""),
        fallback_subject,
    );
    let raw_body = parsed.get("body").and_then(Value::as_str).unwrap_or("");
    let body = finalize_email_body(raw_body, Some(prompt), identity)?;
    Ok((subj, body))
}

/// Revises a paused protocol's pending draft in place when the user swipe-replies with edit
/// instructions onto the WhatsApp review card — keeping `to:` and `attachments:` 100% locked!
pub(super) async fn handle_protocol_draft_revision(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    run_id: &str,
    instruction: &str,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let maybe_run = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.get_protocol_run(run_id).ok().flatten());
    let Some(mut run) = maybe_run else {
        let sent = send_cc_reply(state, jid, "protocol", "That protocol run was not found.").await;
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
    if run.status != "awaiting_approval" {
        let sent = send_cc_reply(
            state,
            jid,
            "protocol",
            &format!(
                "Protocol `{}` is already `{}` and can no longer be revised.",
                run.protocol_name, run.status
            ),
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

    let Some(draft_id) = run.draft_id.clone() else {
        return;
    };
    let existing = match state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.get_draft(&draft_id).ok().flatten())
    {
        Some(d) => d,
        None => {
            let sent = send_cc_reply(state, jid, "protocol error", "Pending draft no longer exists.").await;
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
    };

    // Subject may change only if asked; sign-off is re-applied deterministically; to/cc/
    // attachments are never exposed to the model as editable.
    let identity = if existing.connector == "email" {
        state
            .config
            .connectors
            .resolve_send_account(existing.reply_to_message_id.as_deref(), None)
            .map(EmailIdentity::from_config)
            .unwrap_or_default()
    } else {
        EmailIdentity::default()
    };
    let prompt = revise_prompt(&existing.subject, &existing.body, instruction, &existing.to, &identity);
    let (new_subject, new_body) = match generate_local_protocol_draft(
        state,
        &prompt,
        &identity,
        &existing.subject,
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "revise error", &err).await;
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
            return;
        }
    };

    // Update ONLY subject & body — `to`, `cc`, and `attachments` remain strictly immutable!
    let updated_draft = {
        let st = Arc::clone(state);
        let did = draft_id.clone();
        let to_lock = existing.to.clone();
        let cc_lock = existing.cc.clone();
        let ns = new_subject.clone();
        let nb = new_body.clone();
        match tokio::task::spawn_blocking(move || {
            let db = st.db.lock().map_err(|e| e.to_string())?;
            db.update_draft(&did, &to_lock, &cc_lock, &ns, &nb, None)
        })
        .await
        {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                let sent = send_cc_reply(state, jid, "revise error", &e).await;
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
            Err(e) => {
                let sent = send_cc_reply(state, jid, "revise error", &e.to_string()).await;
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
        }
    };

    // Mint a fresh `/ok <CODE>` bound to the revised draft (replaces the old challenge cleanly).
    let code = state.command_centre.gate.issue_challenge(
        &env.message_id,
        unix_secs(),
        state.config.remote.confirm_ttl_secs.max(600),
        format!(
            "Protocol `{}` (revised) -> Send {} to {}",
            run.protocol_name,
            updated_draft.connector,
            updated_draft.to.join(", ")
        ),
        PendingAction::SendDraft {
            draft_id: updated_draft.draft_id.clone(),
            content_digest: draft_content_digest(&updated_draft),
        },
    );

    let card = format_protocol_draft_review_card(&run.protocol_name, &updated_draft, &code, true);
    let (sent_payload, new_wa_id) = send_cc_reply_with_id(
        state,
        jid,
        &format!("protocol · {} · revised", run.protocol_name),
        &card,
    )
    .await;

    run.challenge_code = Some(code.clone());
    run.summary = sent_payload.clone();
    run.trace_steps.push(format!("✎ Revised draft: {instruction}"));
    run.updated_at = unix_secs();
    if let Some(mid) = new_wa_id {
        run.wa_review_msg_id = Some(mid.clone());
        if let Ok(db) = state.db.lock() {
            let _ = db.set_kv(&format!("{WA_PROTO_REPLY_KV_PREFIX}{mid}"), &run.run_id);
        }
    }
    persist_run(state, &run);
    state.notify_update("draft_updated");

    update_audit_entry(
        state,
        &env.message_id,
        AuditUpdate {
            status: "awaiting_confirm",
            trace_note: Some(&format!("Revised protocol draft -> new /ok {code}")),
            challenge_code: Some(&code),
            response_text: Some(&sent_payload),
            elapsed_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        },
    );
}

pub(crate) fn lookup_protocol_run_for_reply(
    state: &DaemonState,
    quoted_stanza_id: Option<&str>,
) -> Option<String> {
    let sid = quoted_stanza_id.map(str::trim).filter(|s| !s.is_empty())?;
    let db = state.db_reader.lock().ok()?;
    if let Ok(Some(run_id)) = db.get_kv(&format!("{WA_PROTO_REPLY_KV_PREFIX}{sid}")) {
        if !run_id.trim().is_empty() {
            return Some(run_id);
        }
    }
    db.find_protocol_run_by_review_msg(sid)
        .ok()
        .flatten()
        .filter(|r| r.status == "awaiting_approval")
        .map(|r| r.run_id)
}

fn persist_run(state: &DaemonState, rec: &ProtocolRunRecord) {
    if let Ok(db) = state.db.lock() {
        let _ = db.upsert_protocol_run(rec);
    }
    state.notify_update("protocol_run");
}
