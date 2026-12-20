//! Hardened concurrent stdio MCP server (JSON-RPC 2.0) with typed tool inputs,
//! direct in-process screen context capture, centralized audit logging, and `-32700` parse errors.

use crate::context::capture_screen_context_with_policy;
use crate::search::{run_read, run_search_docs, run_search_messages};
use omafind_core::audit::append_audit;
use omafind_core::config::{load_or_init_config, OmafindConfig};
use omafind_core::db::{DraftInput, IndexDb, DRAFT_TTL_SECS};
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::paths::{db_path, ensure_secure_dir, ensure_secure_file, home_dir};
use omafind_core::policy::{validate_attachment_paths, PolicyMatcher};
use omafind_core::redact::{redact_secrets, wrap_untrusted};
use omafind_core::util::unix_secs;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use tokio::io::{self, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyArgs {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScreenContextArgs {
    #[serde(default = "default_true", alias = "behind_vicinae")]
    behind: bool,
    #[serde(default = "default_true")]
    include_ocr: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchDocumentsArgs {
    query: String,
    path_prefix: Option<String>,
    file_types: Option<Vec<String>>,
    #[serde(default = "default_limit_10")]
    limit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadDocumentArgs {
    path: String,
    start_line: Option<usize>,
    max_chars: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchMessagesArgs {
    query: String,
    source: Option<String>,
    sender: Option<String>,
    since_days: Option<u64>,
    #[serde(default = "default_limit_10")]
    limit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryPrivateArgs {
    question: String,
    #[serde(default = "default_max_sources")]
    max_sources: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetThreadArgs {
    thread_id: String,
    #[serde(default = "default_max_messages")]
    max_messages: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateEmailDraftArgs {
    to: Vec<String>,
    #[serde(default)]
    cc: Vec<String>,
    subject: String,
    body: String,
    #[serde(default)]
    attachments: Vec<String>,
    reply_to_message_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateWhatsappDraftArgs {
    jid: String,
    #[serde(default)]
    chat_name: String,
    body: String,
    reply_to_message_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SendEmailDraftArgs {
    draft_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchMemoryArgs {
    #[serde(default)]
    query: String,
    #[serde(default = "default_limit_10")]
    limit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MailTriageArgs {
    #[serde(default = "default_triage_mode")]
    mode: String,
    #[serde(default = "default_since_days_7")]
    since_days: u32,
    #[serde(default = "default_limit_10")]
    limit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListContactsArgs {
    #[serde(default)]
    query: String,
    #[serde(default = "default_limit_15")]
    limit: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DailyBriefArgs {
    #[serde(default = "default_brief_days_14")]
    horizon_days: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DesktopActionArgs {
    action: String,
    target: Option<String>,
    workspace_id: Option<i32>,
    #[serde(default)]
    follow: bool,
}

fn default_brief_days_14() -> u32 {
    14
}

fn default_triage_mode() -> String {
    "digest".to_string()
}

fn default_since_days_7() -> u32 {
    7
}

fn default_limit_15() -> usize {
    15
}

fn default_true() -> bool {
    true
}
fn default_limit_10() -> usize {
    10
}
fn default_max_sources() -> usize {
    4
}
fn default_max_messages() -> usize {
    20
}

pub fn build_mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "omafind_get_screen_context",
                "title": "Get Screen Context",
                "description": "Capture active Wayland window (or behind overlay), terminal cwd/cmd, selection, and OCR text. Blocks password managers/private windows.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "behind": { "type": "boolean", "description": "Inspect window behind omafind overlay (default true)." },
                        "include_ocr": { "type": "boolean", "description": "Offscreen OCR fallback (default true)." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_desktop_state",
                "title": "Get Hyprland Desktop State",
                "description": "Inspect open Hyprland workspaces and windows in a compact structured snapshot (read-only; redacts password managers and private windows).",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_search_documents",
                "title": "Search Personal Documents",
                "description": "Hybrid BM25+semantic search over indexed Markdown, PDF, text, and code files.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords or phrase." },
                        "path_prefix": { "type": "string", "description": "Dir prefix (e.g. ~/Documents)." },
                        "file_types": {
                            "type": "array",
                            "items": { "type": "string", "enum": ["markdown", "pdf", "text", "code"] }
                        },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Default 10." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_read_document",
                "title": "Read Personal Document",
                "description": "Read a bounded slice from a local file or PDF (respects secret blocks).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "minimum": 1, "description": "Default 1." },
                        "max_chars": { "type": "integer", "minimum": 200, "maximum": 32000, "description": "Default 12000." }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_search_messages",
                "title": "Search Personal Messages & Emails",
                "description": "Hybrid search across synced emails and WhatsApp messages (privacy-filtered).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "source": { "type": "string", "enum": ["all", "email", "whatsapp"], "description": "Default all." },
                        "sender": { "type": "string" },
                        "since_days": { "type": "integer", "minimum": 1, "maximum": 3650 },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Default 10." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_query_private",
                "title": "Query Private Context Locally (Ollama Distillation)",
                "description": "Answer a question over private_local mail/WhatsApp/files locally via Ollama without leaking raw PII to cloud.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string" },
                        "max_sources": { "type": "integer", "minimum": 1, "maximum": 6, "description": "Default 4." }
                    },
                    "required": ["question"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_get_thread",
                "title": "Get Message Thread",
                "description": "Fetch chronological messages for a thread_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "thread_id": { "type": "string" },
                        "max_messages": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Default 20." }
                    },
                    "required": ["thread_id"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_create_email_draft",
                "title": "Create Email Draft",
                "description": "Create an unsent local email draft (validates attachments).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "to": { "type": "array", "items": { "type": "string" } },
                        "cc": { "type": "array", "items": { "type": "string" } },
                        "subject": { "type": "string" },
                        "body": { "type": "string" },
                        "attachments": { "type": "array", "items": { "type": "string" } },
                        "reply_to_message_id": { "type": "string" }
                    },
                    "required": ["to", "subject", "body"],
                    "additionalProperties": false
                },
                "annotations": { "destructiveHint": false, "openWorldHint": false }
            },
            {
                "name": "omafind_create_whatsapp_draft",
                "title": "Create WhatsApp Draft",
                "description": "Create an unsent WhatsApp draft (requires read_only=false).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "jid": { "type": "string", "description": "WhatsApp JID from search_messages." },
                        "chat_name": { "type": "string" },
                        "body": { "type": "string" },
                        "reply_to_message_id": { "type": "string" }
                    },
                    "required": ["jid", "body"],
                    "additionalProperties": false
                },
                "annotations": { "destructiveHint": false, "openWorldHint": false }
            },
            {
                "name": "omafind_send_email_draft",
                "title": "Send Pending Draft (Human Confirmed)",
                "description": "Open human confirmation gate and send a pending email/WhatsApp draft_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "draft_id": { "type": "string" }
                    },
                    "required": ["draft_id"],
                    "additionalProperties": false
                },
                "annotations": { "destructiveHint": true, "openWorldHint": true }
            },
            {
                "name": "omafind_search_memory",
                "title": "Search Consolidated Episodic Memory",
                "description": "Search or list consolidated dated facts extracted from local documents, emails, and chats (privacy-filtered; never stores OTPs or secrets).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optional keywords to search; omit to list recent facts." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Default 10." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_mail_triage",
                "title": "Cross-Channel Mail & WhatsApp Triage",
                "description": "Fetch cross-channel attention digest, threads awaiting reply, recent receipts/invoices, or email index hygiene stats.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["digest", "await_reply", "receipts", "stats"],
                            "description": "Default digest."
                        },
                        "since_days": { "type": "integer", "minimum": 1, "maximum": 365, "description": "Default 7." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 25, "description": "Default 10." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_list_contacts",
                "title": "List or Search Unified Contacts",
                "description": "Search resolved cross-channel contacts (Email + WhatsApp + configured aliases) with handles and message counts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optional name, email, or alias filter." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Default 15." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_daily_brief",
                "title": "Generate Grounded Daily Brief & Commitment Tracker",
                "description": "Returns a provenance-grounded brief of upcoming deadlines/renewals, unanswered messages awaiting reply, open commitments, and pending drafts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_days": { "type": "integer", "minimum": 1, "maximum": 90, "description": "Lookahead days for deadlines and renewals (default 14)." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_desktop_action",
                "title": "Run Safe Reversible Hyprland Desktop Action",
                "description": "Runs a reversible Hyprland window/workspace action (focus_window, switch_workspace, move_window, toggle_floating, launch_app) and returns a compact post-action semantic diff. Destructive close actions are blocked over MCP.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["focus_window", "switch_workspace", "move_window", "toggle_floating", "launch_app"] },
                        "target": { "type": "string", "description": "Window ref_id (w1), address (0x...), class/title, or app name." },
                        "workspace_id": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Target workspace ID for switch_workspace or move_window." },
                        "follow": { "type": "boolean", "description": "Follow window when moving workspaces (default false)." }
                    },
                    "required": ["action"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": false, "destructiveHint": false, "openWorldHint": false }
            }
        ]
    })
}

async fn handle_mcp_tool_call(
    cfg: &OmafindConfig,
    name: &str,
    args: Value,
) -> Result<Value, String> {
    let allow_private = cfg.privacy.cloud_mcp_allow_private;
    let (result, audit_detail) = match name {
        "omafind_get_screen_context" => {
            let input: ScreenContextArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let behind = input.behind;
            let ocr = input.include_ocr;
            let payload = tokio::task::spawn_blocking(move || {
                capture_screen_context_with_policy(behind, ocr, allow_private)
            })
            .await
            .map_err(|e| e.to_string())?;
            let mut val = serde_json::to_value(&payload).map_err(|e| e.to_string())?;
            if let Some(obj) = val.as_object_mut() {
                for key in [
                    "ocrText",
                    "terminalOutput",
                    "documentExcerpt",
                    "documentPath",
                    "selection",
                    "clipboard",
                ] {
                    if let Some(s) = obj.get(key).and_then(Value::as_str).map(str::to_string) {
                        obj.insert(key.into(), Value::String(wrap_untrusted("screen", key, &s)));
                    }
                }
                if let Some(win) = obj.get_mut("window").and_then(Value::as_object_mut) {
                    if let Some(t) = win.get("title").and_then(Value::as_str).map(str::to_string) {
                        win.insert(
                            "title".into(),
                            Value::String(wrap_untrusted("screen", "window_title", &t)),
                        );
                    }
                }
                if let Some(term) = obj.get_mut("terminal").and_then(Value::as_object_mut) {
                    for tk in ["cwd", "command"] {
                        if let Some(s) = term.get(tk).and_then(Value::as_str).map(str::to_string) {
                            term.insert(
                                tk.into(),
                                Value::String(wrap_untrusted("screen", tk, &s)),
                            );
                        }
                    }
                }
                if let Some(arr) = obj.get_mut("visibleWindows").and_then(Value::as_array_mut) {
                    for w in arr {
                        if let Some(wo) = w.as_object_mut() {
                            if let Some(t) =
                                wo.get("title").and_then(Value::as_str).map(str::to_string)
                            {
                                wo.insert(
                                    "title".into(),
                                    Value::String(wrap_untrusted("screen", "visible_window", &t)),
                                );
                            }
                        }
                    }
                }
            }
            (text_result(&val), format!("behind={behind} ocr={ocr}"))
        }
        "omafind_desktop_state" => {
            let _: EmptyArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let snap = tokio::task::spawn_blocking(omafind_core::desktop_aci::capture_desktop_state)
                .await
                .map_err(|e| e.to_string())??;
            let count = snap.windows.len();
            let ws = snap.active_workspace_name.clone();
            let compact = snap.render_compact(32);
            let val = json!({
                "activeWorkspaceId": snap.active_workspace_id,
                "activeWorkspaceName": snap.active_workspace_name,
                "windowCount": count,
                "compactText": wrap_untrusted("desktop_state", "hyprland", &compact),
            });
            (text_result(&val), format!("ws={ws} windows={count}"))
        }
        "omafind_search_documents" => {
            let input: SearchDocumentsArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let limit = input.limit.clamp(1, 30);
            let hits = run_search_docs(
                input.query.clone(),
                input.path_prefix,
                input.file_types,
                allow_private,
                limit,
            )
            .await?;
            let detail = format!("query_len={} hits={}", input.query.len(), hits.len());
            let wrapped: Vec<Value> = hits
                .into_iter()
                .map(|h| {
                    json!({
                        "path": h.path,
                        "title": h.title,
                        "source_type": h.source_type,
                        "sensitivity": h.sensitivity,
                        "start_line": h.start_line,
                        "end_line": h.end_line,
                        "score": h.score,
                        "snippet": wrap_untrusted("document_snippet", &h.path, &h.snippet),
                    })
                })
                .collect();
            (text_result(&json!({ "hits": wrapped })), detail)
        }
        "omafind_read_document" => {
            let input: ReadDocumentArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let doc = run_read(
                input.path,
                input.start_line,
                input.max_chars,
                allow_private,
                true,
            )
            .await?;
            let detail = format!("path={}", doc.path);
            (text_result(&doc), detail)
        }
        "omafind_search_messages" => {
            let input: SearchMessagesArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let limit = input.limit.clamp(1, 30);
            let since_ts = input
                .since_days
                .map(|d| unix_secs().saturating_sub((d.min(3650) as i64) * 86_400));
            let hits = run_search_messages(
                input.query.clone(),
                input.source,
                input.sender,
                since_ts,
                None,
                allow_private,
                limit,
            )
            .await?;
            let detail = format!("query_len={} hits={}", input.query.len(), hits.len());
            let wrapped: Vec<Value> = hits
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "connector": m.connector,
                        "folder": m.chat_or_folder,
                        "thread_id": m.thread_id,
                        "sender": redact_secrets(&m.sender),
                        "subject": redact_secrets(&m.subject),
                        "sent_at": m.sent_at,
                        "sensitivity": m.sensitivity,
                        "attachments": m.attachments,
                        "snippet": wrap_untrusted("message_snippet", &m.id, &m.snippet),
                    })
                })
                .collect();
            (text_result(&json!({ "hits": wrapped })), detail)
        }
        "omafind_query_private" => {
            let input: QueryPrivateArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let distilled = match send_ipc_request(&DaemonRequest::DistillPrivate {
                question: input.question,
                max_sources: input.max_sources.clamp(1, 6),
            })
            .await?
            {
                DaemonResponse::DistilledAnswer(ans) => ans,
                DaemonResponse::Error { message } => return Err(message),
                other => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let detail = format!(
                "sources={} model={}",
                distilled.source_count, distilled.model_used
            );
            (
                text_result(&json!({
                    "distilled_locally": true,
                    "model_used": distilled.model_used,
                    "source_count": distilled.source_count,
                    "answer": wrap_untrusted("local_ollama_distillation", "private_context", &distilled.answer),
                })),
                detail,
            )
        }
        "omafind_get_thread" => {
            let input: GetThreadArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let max_messages = input.max_messages.clamp(1, 50);
            let req = DaemonRequest::GetThread {
                thread_id: input.thread_id.clone(),
                allow_private,
                max_messages,
            };
            let messages = match send_ipc_request(&req).await {
                Ok(DaemonResponse::ThreadMessages { messages, .. }) => messages,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.get_thread(&input.thread_id, allow_private, max_messages)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let detail = format!("thread_id={} count={}", input.thread_id, messages.len());
            let wrapped: Vec<Value> = messages
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "sender": redact_secrets(&m.sender),
                        "recipients": m.recipients,
                        "subject": redact_secrets(&m.subject),
                        "sent_at": m.sent_at,
                        "attachments": m.attachments,
                        "body": wrap_untrusted("message", &m.id, &m.body_text),
                    })
                })
                .collect();
            (
                text_result(&json!({ "thread_id": input.thread_id, "messages": wrapped })),
                detail,
            )
        }
        "omafind_create_email_draft" => {
            let input: CreateEmailDraftArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let to: Vec<String> = input
                .to
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if to.is_empty() {
                return Err("Missing non-empty 'to' recipient array".into());
            }
            let cc: Vec<String> = input
                .cc
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();

            let req = DaemonRequest::CreateDraft {
                connector: "email".into(),
                to: to.clone(),
                cc: cc.clone(),
                subject: input.subject.clone(),
                body: input.body.clone(),
                attachments: input.attachments.clone(),
                reply_to_message_id: input.reply_to_message_id.clone(),
            };
            let draft = match send_ipc_request(&req).await {
                Ok(DaemonResponse::DraftCreated { draft }) => draft,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    let policy = PolicyMatcher::from_config(cfg)?;
                    let safe_atts = validate_attachment_paths(
                        &policy,
                        &input.attachments,
                        cfg.indexer.max_file_size_mb,
                    )?;
                    let db = IndexDb::open(&db_path())?;
                    db.create_draft(
                        &DraftInput {
                            connector: "email".into(),
                            to,
                            cc,
                            subject: input.subject,
                            body: input.body,
                            attachments: safe_atts,
                            reply_to_message_id: input.reply_to_message_id,
                        },
                        DRAFT_TTL_SECS,
                    )?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let detail = format!("draft_id={} to={}", draft.draft_id, draft.to.join(","));
            (
                text_result(&json!({
                    "draft": draft,
                    "confirmation_required": true,
                    "next_step": "Show this exact draft to the user, or call omafind_send_email_draft(draft_id) once they confirm they want to review & send it."
                })),
                detail,
            )
        }
        "omafind_create_whatsapp_draft" => {
            if !cfg.connectors.whatsapp.can_send() {
                return Err(
                    "WhatsApp sending is disabled (`[connectors.whatsapp] enabled = true, read_only = false` required in config.toml)."
                        .into(),
                );
            }
            let input: CreateWhatsappDraftArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let jid = input
                .jid
                .trim()
                .strip_prefix("wa:")
                .unwrap_or(input.jid.trim())
                .to_string();
            if jid.is_empty() || !jid.contains('@') || jid.chars().any(char::is_whitespace) {
                return Err("Invalid WhatsApp 'jid' (expected '<id>@s.whatsapp.net', '<id>@g.us', or '<id>@lid')".into());
            }
            if input.body.trim().is_empty() {
                return Err("WhatsApp draft body cannot be empty".into());
            }
            let chat_name = if input.chat_name.trim().is_empty() {
                jid.clone()
            } else {
                input.chat_name.trim().to_string()
            };
            let req = DaemonRequest::CreateDraft {
                connector: "whatsapp".into(),
                to: vec![jid.clone()],
                cc: Vec::new(),
                subject: chat_name.clone(),
                body: input.body.clone(),
                attachments: Vec::new(),
                reply_to_message_id: input.reply_to_message_id.clone(),
            };
            let draft = match send_ipc_request(&req).await {
                Ok(DaemonResponse::DraftCreated { draft }) => draft,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    let db = IndexDb::open(&db_path())?;
                    db.create_draft(
                        &DraftInput {
                            connector: "whatsapp".into(),
                            to: vec![jid],
                            cc: Vec::new(),
                            subject: chat_name,
                            body: input.body,
                            attachments: Vec::new(),
                            reply_to_message_id: input.reply_to_message_id,
                        },
                        DRAFT_TTL_SECS,
                    )?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let detail = format!("draft_id={} jid={}", draft.draft_id, draft.to.join(","));
            (
                text_result(&json!({
                    "draft": draft,
                    "confirmation_required": true,
                    "next_step": "Show this exact WhatsApp draft to the user, or call omafind_send_email_draft(draft_id) once they confirm they want to review & send it."
                })),
                detail,
            )
        }
        "omafind_send_email_draft" => {
            let input: SendEmailDraftArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let outcome = match send_ipc_request(&DaemonRequest::RequestSendApproval {
                draft_id: input.draft_id,
            })
            .await?
            {
                DaemonResponse::SendOutcome(out) => out,
                DaemonResponse::Error { message } => return Err(message),
                other => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let detail = format!("draft_id={} outcome={}", outcome.draft_id, outcome.outcome);
            (text_result(&outcome), detail)
        }
        "omafind_search_memory" => {
            let input: SearchMemoryArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let limit = input.limit.clamp(1, 50);
            let q = input.query.trim().to_string();
            let facts = if q.is_empty() {
                let raw = match send_ipc_request(&DaemonRequest::ListMemoryFacts {
                    limit: Some(limit),
                })
                .await
                {
                    Ok(DaemonResponse::MemoryFacts { facts }) => facts,
                    Ok(DaemonResponse::Error { message }) => return Err(message),
                    Err(e) if e.starts_with("Daemon offline") => {
                        IndexDb::open(&db_path())?.list_memory_facts(limit)?
                    }
                    Err(e) => return Err(e),
                    Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                };
                if allow_private {
                    raw
                } else {
                    raw.into_iter()
                        .filter(|f| f.sensitivity != "private_local")
                        .collect()
                }
            } else {
                match send_ipc_request(&DaemonRequest::SearchMemoryFacts {
                    query: q.clone(),
                    allow_private,
                    limit,
                })
                .await
                {
                    Ok(DaemonResponse::MemoryFacts { facts }) => facts,
                    Ok(DaemonResponse::Error { message }) => return Err(message),
                    Err(e) if e.starts_with("Daemon offline") => {
                        IndexDb::open(&db_path())?.search_memory_facts(&q, allow_private, limit)?
                    }
                    Err(e) => return Err(e),
                    Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                }
            };
            let wrapped: Vec<Value> = facts
                .iter()
                .map(|f| {
                    json!({
                        "id": f.id,
                        "entity": wrap_untrusted("memory_entity", &f.id, &f.entity),
                        "factKey": f.fact_key,
                        "factValue": wrap_untrusted("memory_fact", &f.id, &f.fact_value),
                        "sourceRef": f.source_ref,
                        "sourceDate": f.source_date,
                        "sensitivity": f.sensitivity,
                    })
                })
                .collect();
            let detail = format!("query={:?} facts={}", redact_secrets(&q), wrapped.len());
            (
                text_result(&json!({ "count": wrapped.len(), "facts": wrapped })),
                detail,
            )
        }
        "omafind_mail_triage" => {
            if !allow_private {
                return Err(
                    "Blocked: omafind_mail_triage requires private_local access (`privacy.allow_private_in_mcp = true` in config.toml)."
                        .into(),
                );
            }
            let input: MailTriageArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let mode = input.mode.trim().to_ascii_lowercase();
            let since_days = input.since_days.clamp(1, 365);
            let limit = input.limit.clamp(1, 25);
            let own = cfg.connectors.own_emails_csv();
            let payload = match mode.as_str() {
                "stats" => {
                    let s = match send_ipc_request(&DaemonRequest::MailStats).await {
                        Ok(DaemonResponse::MailStats(s)) => s,
                        Ok(DaemonResponse::Error { message }) => return Err(message),
                        Err(e) if e.starts_with("Daemon offline") => {
                            IndexDb::open(&db_path())?.mail_triage_stats()?
                        }
                        Err(e) => return Err(e),
                        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                    };
                    json!({ "mode": "stats", "stats": s })
                }
                "await_reply" => {
                    let items = match send_ipc_request(&DaemonRequest::MailAwaitReply {
                        since_days,
                        limit,
                    })
                    .await
                    {
                        Ok(DaemonResponse::MailAwaitReply { items }) => items,
                        Ok(DaemonResponse::Error { message }) => return Err(message),
                        Err(e) if e.starts_with("Daemon offline") => {
                            IndexDb::open(&db_path())?.mail_awaiting_reply(&own, since_days, limit)?
                        }
                        Err(e) => return Err(e),
                        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                    };
                    let wrapped: Vec<Value> = items
                        .iter()
                        .map(|w| {
                            json!({
                                "threadId": w.thread_id,
                                "latestMessageId": w.latest_message_id,
                                "channel": w.channel,
                                "sender": wrap_untrusted("sender", &w.thread_id, &w.sender),
                                "subject": wrap_untrusted("subject", &w.thread_id, &w.subject),
                                "sentAt": w.sent_at,
                                "daysWaiting": w.days_waiting,
                                "signalScore": w.signal_score,
                                "signalReason": w.signal_reason,
                                "snippet": wrap_untrusted("snippet", &w.thread_id, &w.snippet),
                            })
                        })
                        .collect();
                    json!({ "mode": "await_reply", "count": wrapped.len(), "items": wrapped })
                }
                "receipts" => {
                    let hits = match send_ipc_request(&DaemonRequest::MailReceipts {
                        since_days: Some(since_days),
                        limit,
                    })
                    .await
                    {
                        Ok(DaemonResponse::MessageResults { hits }) => hits,
                        Ok(DaemonResponse::Error { message }) => return Err(message),
                        Err(e) if e.starts_with("Daemon offline") => {
                            IndexDb::open(&db_path())?.mail_receipts(Some(since_days), limit)?
                        }
                        Err(e) => return Err(e),
                        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                    };
                    let wrapped: Vec<Value> = hits
                        .iter()
                        .map(|h| {
                            json!({
                                "id": h.id,
                                "threadId": h.thread_id,
                                "sender": wrap_untrusted("sender", &h.id, &h.sender),
                                "subject": wrap_untrusted("subject", &h.id, &h.subject),
                                "sentAt": h.sent_at,
                                "snippet": wrap_untrusted("snippet", &h.id, &h.snippet),
                            })
                        })
                        .collect();
                    json!({ "mode": "receipts", "count": wrapped.len(), "items": wrapped })
                }
                _ => {
                    let digest = match send_ipc_request(&DaemonRequest::MailDigest {
                        since_days,
                        limit,
                    })
                    .await
                    {
                        Ok(DaemonResponse::MailDigest(d)) => d,
                        Ok(DaemonResponse::Error { message }) => return Err(message),
                        Err(e) if e.starts_with("Daemon offline") => {
                            IndexDb::open(&db_path())?.mail_digest(&own, since_days, limit)?
                        }
                        Err(e) => return Err(e),
                        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                    };
                    let awaiting: Vec<Value> = digest
                        .awaiting_reply
                        .iter()
                        .map(|w| {
                            json!({
                                "threadId": w.thread_id,
                                "latestMessageId": w.latest_message_id,
                                "channel": w.channel,
                                "sender": wrap_untrusted("sender", &w.thread_id, &w.sender),
                                "subject": wrap_untrusted("subject", &w.thread_id, &w.subject),
                                "daysWaiting": w.days_waiting,
                                "signalReason": w.signal_reason,
                                "snippet": wrap_untrusted("snippet", &w.thread_id, &w.snippet),
                            })
                        })
                        .collect();
                    let receipts: Vec<Value> = digest
                        .recent_receipts
                        .iter()
                        .map(|h| {
                            json!({
                                "id": h.id,
                                "threadId": h.thread_id,
                                "sender": wrap_untrusted("sender", &h.id, &h.sender),
                                "subject": wrap_untrusted("subject", &h.id, &h.subject),
                                "sentAt": h.sent_at,
                            })
                        })
                        .collect();
                    json!({
                        "mode": "digest",
                        "sinceDays": digest.since_days,
                        "stats": digest.stats,
                        "awaitingReply": awaiting,
                        "receipts": receipts,
                    })
                }
            };
            let detail = format!("mode={mode} since_days={since_days} limit={limit}");
            (text_result(&payload), detail)
        }
        "omafind_list_contacts" => {
            if !allow_private {
                return Err(
                    "Blocked: omafind_list_contacts requires private_local access (`privacy.allow_private_in_mcp = true` in config.toml)."
                        .into(),
                );
            }
            let input: ListContactsArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let q = input.query.trim().to_string();
            let limit = input.limit.clamp(1, 50);
            let contacts = match send_ipc_request(&DaemonRequest::ListContacts {
                query: q.clone(),
                limit,
            })
            .await
            {
                Ok(DaemonResponse::ContactsList { contacts }) => contacts,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.resolve_contacts(&q, &cfg.contacts.aliases, limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let wrapped: Vec<Value> = contacts
                .iter()
                .map(|c| {
                    json!({
                        "displayName": wrap_untrusted("contact_name", "contacts", &c.display_name),
                        "channels": c.channels,
                        "emails": c.emails,
                        "handles": c.handles,
                        "aliases": c.aliases,
                        "messageCount": c.message_count,
                        "lastSeen": c.last_seen,
                    })
                })
                .collect();
            let detail = format!("query={:?} contacts={}", redact_secrets(&q), wrapped.len());
            (
                text_result(&json!({ "count": wrapped.len(), "contacts": wrapped })),
                detail,
            )
        }
        "omafind_daily_brief" => {
            let input: DailyBriefArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let horizon_days = input.horizon_days.clamp(1, 90);
            let brief = match send_ipc_request(&DaemonRequest::DailyBrief {
                horizon_days,
                allow_private,
            })
            .await
            {
                Ok(DaemonResponse::DailyBrief(b)) => b,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .generate_daily_brief(
                        &cfg.connectors.own_emails_csv(),
                        horizon_days,
                        allow_private,
                    )?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let rendered = wrap_untrusted("daily_brief", "omafind", &brief.render_markdown());
            let detail = format!("horizon_days={horizon_days} items={}", brief.total_items());
            (
                text_result(&json!({
                    "horizonDays": brief.horizon_days,
                    "totalItems": brief.total_items(),
                    "pendingCount": brief.pending_actions.len(),
                    "deadlinesCount": brief.upcoming_deadlines.len(),
                    "awaitingReplyCount": brief.awaiting_reply.len(),
                    "commitmentsCount": brief.open_commitments.len(),
                    "markdown": rendered,
                })),
                detail,
            )
        }
        "omafind_desktop_action" => {
            let input: DesktopActionArgs = serde_json::from_value(args)
                .map_err(|e| format!("Invalid arguments: {e}"))?;
            let action = input.action.trim().to_ascii_lowercase();
            let target = input.target.unwrap_or_default();
            let ws_id = input.workspace_id;
            let follow = input.follow;
            let res = tokio::task::spawn_blocking(move || match action.as_str() {
                "focus_window" => omafind_core::desktop_aci::focus_window(target.trim()),
                "switch_workspace" => {
                    let id = ws_id.ok_or_else(|| "workspace_id is required for switch_workspace".to_string())?;
                    omafind_core::desktop_aci::switch_workspace(id)
                }
                "move_window" => {
                    let id = ws_id.ok_or_else(|| "workspace_id is required for move_window".to_string())?;
                    omafind_core::desktop_aci::move_window_to_workspace(target.trim(), id, follow)
                }
                "toggle_floating" => {
                    omafind_core::desktop_aci::toggle_window_floating(target.trim())
                }
                "launch_app" => omafind_core::desktop_aci::launch_app_with_diff(target.trim()),
                other => Err(format!("Unsupported or blocked desktop action over MCP: {other}")),
            })
            .await
            .map_err(|e| e.to_string())??;
            let detail = format!("action={} target={}", res.action, res.target);
            (
                text_result(&json!({
                    "action": res.action,
                    "target": res.target,
                    "ok": res.ok,
                    "message": res.message,
                    "diff": res.diff.render_compact(),
                })),
                detail,
            )
        }
        other => return Err(format!("Unknown tool: {other}")),
    };

    if cfg.privacy.audit_log {
        append_audit(name, &audit_detail);
    }
    Ok(result)
}

fn text_result<T: serde::Serialize>(val: &T) -> Value {
    json!({
        "content": [{ "type": "text", "text": serde_json::to_string_pretty(val).unwrap_or_default() }],
        "isError": false
    })
}

/// Reads the next JSON-RPC payload from `stdin`, transparently supporting both MCP newline-delimited
/// JSON-RPC 2.0 and LSP-style `Content-Length: <N>\r\n\r\n` framing.
async fn read_next_mcp_frame<R: AsyncBufReadExt + AsyncReadExt + Unpin>(
    reader: &mut R,
) -> Result<Option<(String, bool)>, String> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await.map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let len: usize = rest
                .trim()
                .parse()
                .map_err(|e| format!("Invalid Content-Length header: {e}"))?;
            if len > 8 * 1024 * 1024 {
                return Err("MCP Content-Length frame exceeds 8 MiB limit".into());
            }
            // Consume remaining headers until the blank separator line.
            loop {
                line.clear();
                let hn = reader.read_line(&mut line).await.map_err(|e| e.to_string())?;
                if hn == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let mut buf = vec![0u8; len];
            reader
                .read_exact(&mut buf)
                .await
                .map_err(|e| format!("Unexpected EOF in Content-Length body: {e}"))?;
            let body = String::from_utf8(buf)
                .map_err(|e| format!("Invalid UTF-8 in MCP frame: {e}"))?;
            return Ok(Some((body, true)));
        }
        return Ok(Some((trimmed.to_string(), false)));
    }
}

/// Runs a concurrent stdio JSON-RPC 2.0 MCP server so long-running calls (e.g. 180s human draft
/// confirmation or local Ollama distillation) never head-of-line block `ping` or other tools.
pub async fn run_mcp_server() -> Result<(), String> {
    let cfg = Arc::new(load_or_init_config()?);
    let mut stdin = BufReader::new(io::stdin());

    let (tx, mut rx) = mpsc::unbounded_channel::<(String, bool)>();
    let writer_handle = tokio::spawn(async move {
        let mut stdout = io::stdout();
        while let Some((payload, use_content_length)) = rx.recv().await {
            let wire = if use_content_length {
                format!("Content-Length: {}\r\n\r\n{}", payload.len(), payload)
            } else {
                format!("{payload}\n")
            };
            if stdout.write_all(wire.as_bytes()).await.is_err() {
                break;
            }
            if stdout.flush().await.is_err() {
                break;
            }
        }
    });

    while let Some((raw_frame, use_cl)) = read_next_mcp_frame(&mut stdin).await? {
        let req: Value = match serde_json::from_str(&raw_frame) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = tx.send((serde_json::to_string(&err_resp).unwrap_or_default(), use_cl));
                continue;
            }
        };

        if !req.is_object() {
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "Invalid Request: expected JSON-RPC object" }
            });
            let _ = tx.send((serde_json::to_string(&err_resp).unwrap_or_default(), use_cl));
            continue;
        }

        let Some(req_id) = req.get("id").cloned() else {
            continue;
        };
        let method = req
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let tx_c = tx.clone();
        let cfg_c = Arc::clone(&cfg);
        tokio::spawn(async move {
            let response = match method.as_str() {
                "initialize" => {
                    let requested_proto = params
                        .get("protocolVersion")
                        .and_then(Value::as_str)
                        .unwrap_or("2025-11-25");
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": requested_proto,
                            "capabilities": { "tools": { "listChanged": false } },
                            "serverInfo": {
                                "name": "omafind",
                                "title": "omafind Personal Context",
                                "version": env!("CARGO_PKG_VERSION")
                            }
                        }
                    })
                }
                "ping" => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
                "tools/list" => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": build_mcp_tools_list()
                }),
                "tools/call" => {
                    let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
                    let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    // Reload config per call so privacy/root/connector changes apply live
                    // without requiring an MCP server restart.
                    let live_cfg = load_or_init_config().unwrap_or_else(|_| (*cfg_c).clone());
                    match handle_mcp_tool_call(&live_cfg, tool_name, tool_args).await {
                        Ok(res) => json!({ "jsonrpc": "2.0", "id": req_id, "result": res }),
                        Err(msg) => json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{ "type": "text", "text": msg }],
                                "isError": true
                            }
                        }),
                    }
                }
                _ => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32601, "message": format!("Method not found: {method}") }
                }),
            };
            if let Ok(encoded) = serde_json::to_string(&response) {
                let _ = tx_c.send((encoded, use_cl));
            }
        });
    }

    drop(tx);
    let _ = writer_handle.await;
    Ok(())
}

pub fn merge_mcp_config_at(path: &Path, omafind_cmd: &str, dry_run: bool) -> Result<(), String> {
    let raw = if path.exists() {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        String::new()
    };

    let mut root: Value = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid JSON in {}: {e}", path.display()))?
    };

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| format!("Expected JSON object in {}", path.display()))?;
    let servers = root_obj
        .entry("mcpServers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| "Expected mcpServers to be a JSON object".to_string())?;

    servers.insert(
        "omafind".to_string(),
        json!({ "command": omafind_cmd, "args": ["mcp"] }),
    );

    let rendered = serde_json::to_string_pretty(&root).map_err(|e| e.to_string())? + "\n";
    if dry_run {
        println!("[dry-run] Would write {}:\n{rendered}", path.display());
        return Ok(());
    }

    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, rendered).map_err(|e| e.to_string())?;
    ensure_secure_file(path).map_err(|e| e.to_string())?;
    println!(
        "[omafind] Configured omafind MCP server in {}",
        path.display()
    );
    Ok(())
}

pub fn cmd_mcp_setup(dry_run: bool) -> Result<(), String> {
    let cfg_file = home_dir()
        .join(".gemini")
        .join("config")
        .join("mcp_config.json");
    // Point MCP directly at the native Rust binary to avoid any Bash wrapper hop.
    let omafind_cmd = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "omafind-cli".to_string());
    merge_mcp_config_at(&cfg_file, &omafind_cmd, dry_run)
}
