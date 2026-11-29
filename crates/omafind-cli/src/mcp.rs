use omafind_core::config::{db_path, home_dir, load_or_init_config, OmafindConfig, PolicyMatcher};
use omafind_core::db::{unix_secs, DraftInput, IndexDb};
use omafind_core::ipc::{
    append_audit, send_ipc_request, validate_attachment_paths, DaemonRequest, DaemonResponse,
};
use omafind_core::redact::{redact_secrets, wrap_untrusted};
use serde_json::{json, Value};
use tokio::io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::{find_omafind_wrapper_bin, run_read, run_search};

pub fn build_mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "omafind_get_screen_context",
                "title": "Get Screen Context",
                "description": "Capture the currently visible Wayland window (or window behind terminal), terminal working directory/command, active selection, clipboard, visible windows, and in-memory dark-mode OCR text. Automatically blocks password managers and private browser windows.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "behind_vicinae": { "type": "boolean", "description": "Ignore active overlay/launcher and inspect visible workspace window behind it (default true)." },
                        "include_ocr": { "type": "boolean", "description": "Run in-memory grim+magick+tesseract OCR on the target window (default true)." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_search_documents",
                "title": "Search Personal Documents",
                "description": "Full-text BM25 search across indexed Markdown notes, PDFs, text, and code files in ~/Desktop and ~/Documents. Returns ranked line ranges and bounded snippets inside <untrusted_context> delimiters.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords or phrase to search inside document contents and titles." },
                        "path_prefix": { "type": "string", "description": "Optional directory prefix filter such as '~/Desktop' or '~/Documents/Notes'." },
                        "file_types": {
                            "type": "array",
                            "items": { "type": "string", "enum": ["markdown", "pdf", "text", "code"] },
                            "description": "Optional source_type filter."
                        },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Maximum number of documents to return (default 10)." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_read_document",
                "title": "Read Personal Document",
                "description": "Read a bounded text slice from a local file or PDF (extracted cleanly via pdftotext). Enforces secret path blocking and sensitivity rules.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute or ~-prefixed path to the document." },
                        "start_line": { "type": "integer", "minimum": 1, "description": "1-based start line (default 1)." },
                        "max_chars": { "type": "integer", "minimum": 200, "maximum": 32000, "description": "Maximum characters to return (default 12000)." }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_search_messages",
                "title": "Search Personal Messages & Emails",
                "description": "Full-text + semantic search across synced emails and WhatsApp messages in the local index. Respects privacy sensitivity policy and returns redacted snippets inside <untrusted_context> tags.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords to search inside subject, sender, chat/folder, or body." },
                        "source": { "type": "string", "enum": ["all", "email", "whatsapp"], "description": "Connector source filter (default all)." },
                        "sender": { "type": "string", "description": "Optional substring filter on sender name, phone, or email." },
                        "since_days": { "type": "integer", "minimum": 1, "maximum": 3650, "description": "Optional lookback window in days." },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Maximum number of messages to return (default 10)." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_query_private",
                "title": "Query Private Context Locally (Ollama Distillation)",
                "description": "Safely ask a question about private_local emails, WhatsApp chats, or tax/private folders using local Ollama on-device without leaking raw private messages into cloud context.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "Specific factual question to answer locally using Ollama." },
                        "max_sources": { "type": "integer", "minimum": 1, "maximum": 6, "description": "Maximum local chunks/messages inspected (default 4)." }
                    },
                    "required": ["question"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_get_thread",
                "title": "Get Message Thread",
                "description": "Retrieve chronological messages belonging to an email/message thread_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "thread_id": { "type": "string", "description": "Thread identifier returned by omafind_search_messages." },
                        "max_messages": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum messages in chronological order (default 20)." }
                    },
                    "required": ["thread_id"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_create_email_draft",
                "title": "Create Email Draft",
                "description": "Create a local email draft for review without sending it. Validates attachment paths against security exclusions and returns a draft_id and rendered preview.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "to": { "type": "array", "items": { "type": "string" }, "description": "Recipient email addresses." },
                        "cc": { "type": "array", "items": { "type": "string" }, "description": "Optional CC recipients." },
                        "subject": { "type": "string", "description": "Email subject line." },
                        "body": { "type": "string", "description": "Plain-text email body." },
                        "attachments": { "type": "array", "items": { "type": "string" }, "description": "Optional local file paths to attach (validated against secret exclusions)." },
                        "reply_to_message_id": { "type": "string", "description": "Optional RFC Message-ID or internal message id being replied to." }
                    },
                    "required": ["to", "subject", "body"],
                    "additionalProperties": false
                },
                "annotations": { "destructiveHint": false, "openWorldHint": false }
            },
            {
                "name": "omafind_send_email_draft",
                "title": "Send Email Draft (Human Confirmed)",
                "description": "Initiate sending an existing draft_id. Opens the out-of-band Vicinae Review Drafts UI modal and waits for explicit human approval before dispatching over SMTP.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "draft_id": { "type": "string", "description": "Draft ID returned by omafind_create_email_draft." }
                    },
                    "required": ["draft_id"],
                    "additionalProperties": false
                },
                "annotations": { "destructiveHint": true, "openWorldHint": true }
            }
        ]
    })
}

async fn handle_mcp_tool_call(name: &str, args: &Value) -> Result<Value, String> {
    let cfg = load_or_init_config()?;
    let allow_private = cfg.privacy.cloud_mcp_allow_private;

    match name {
        "omafind_get_screen_context" => call_screen_context(&cfg, args).await,
        "omafind_search_documents" => call_search_documents(&cfg, allow_private, args).await,
        "omafind_read_document" => call_read_document(&cfg, allow_private, args).await,
        "omafind_search_messages" => call_search_messages(&cfg, allow_private, args).await,
        "omafind_query_private" => call_query_private(&cfg, args).await,
        "omafind_get_thread" => call_get_thread(&cfg, allow_private, args).await,
        "omafind_create_email_draft" => call_create_email_draft(&cfg, args).await,
        "omafind_send_email_draft" => call_send_email_draft(&cfg, args).await,
        other => Err(format!("Unknown tool: {other}")),
    }
}

async fn call_screen_context(cfg: &OmafindConfig, args: &Value) -> Result<Value, String> {
    let behind = args.get("behind_vicinae").and_then(|v| v.as_bool()).unwrap_or(true);
    let include_ocr = args.get("include_ocr").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut cmd_args = vec!["context", "--json"];
    if behind {
        cmd_args.push("--behind-vicinae");
    }
    if !include_ocr {
        cmd_args.push("--no-ocr");
    }

    let omafind_bin = find_omafind_wrapper_bin();
    let output = tokio::process::Command::new(&omafind_bin)
        .args(&cmd_args)
        .output()
        .await
        .map_err(|e| format!("Failed invoking {omafind_bin} context: {e}"))?;

    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }

    let raw = String::from_utf8_lossy(&output.stdout);
    let mut parsed: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    if cfg.privacy.audit_log {
        append_audit(
            "omafind_get_screen_context",
            &format!("behind={behind} ocr={include_ocr}"),
        );
    }

    if let Some(obj) = parsed.as_object_mut() {
        for key in ["ocrText", "selection", "clipboard"] {
            if let Some(val) = obj.get(key).and_then(|v| v.as_str()).map(|s| s.to_string()) {
                obj.insert(key.into(), Value::String(wrap_untrusted("screen", key, &val)));
            }
        }
    }
    Ok(text_result(&parsed))
}

async fn call_search_documents(
    cfg: &OmafindConfig,
    allow_private: bool,
    args: &Value,
) -> Result<Value, String> {
    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let path_prefix = args
        .get("path_prefix")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let file_types = args.get("file_types").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|item| item.as_str().map(|s| s.to_string()))
            .collect::<Vec<_>>()
    });
    let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;

    let hits = run_search(query.clone(), path_prefix, file_types, allow_private, limit).await?;
    if cfg.privacy.audit_log {
        append_audit(
            "omafind_search_documents",
            &format!("query_len={} hits={}", query.len(), hits.len()),
        );
    }

    let wrapped_hits: Vec<Value> = hits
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

    Ok(text_result(&json!({ "hits": wrapped_hits })))
}

async fn call_read_document(
    cfg: &OmafindConfig,
    allow_private: bool,
    args: &Value,
) -> Result<Value, String> {
    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required argument 'path'".to_string())?
        .to_string();
    let start_line = args.get("start_line").and_then(|v| v.as_u64()).map(|n| n as usize);
    let max_chars = args.get("max_chars").and_then(|v| v.as_u64()).map(|n| n as usize);

    let doc = run_read(path, start_line, max_chars, allow_private, true).await?;
    if cfg.privacy.audit_log {
        append_audit("omafind_read_document", &format!("path={}", doc.path));
    }
    Ok(text_result(&doc))
}

async fn call_search_messages(
    cfg: &OmafindConfig,
    allow_private: bool,
    args: &Value,
) -> Result<Value, String> {
    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let connector = args
        .get("source")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let sender = args.get("sender").and_then(|v| v.as_str()).map(|s| s.to_string());
    let since_ts = args
        .get("since_days")
        .and_then(|v| v.as_u64())
        .map(|d| unix_secs().saturating_sub((d as i64) * 86_400));
    let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;

    let req = DaemonRequest::SearchMessages {
        query: query.clone(),
        connector: connector.clone(),
        sender: sender.clone(),
        since_ts,
        archived: None,
        allow_private,
        limit,
    };

    let hits = match send_ipc_request(&req).await {
        Ok(DaemonResponse::MessageResults { hits }) => hits,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        _ => {
            let db = IndexDb::open(&db_path())?;
            db.search_messages(
                &query,
                connector.as_deref(),
                sender.as_deref(),
                since_ts,
                allow_private,
                limit,
            )?
        }
    };

    if cfg.privacy.audit_log {
        append_audit(
            "omafind_search_messages",
            &format!("query_len={} hits={}", query.len(), hits.len()),
        );
    }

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

    Ok(text_result(&json!({ "hits": wrapped })))
}

async fn call_query_private(cfg: &OmafindConfig, args: &Value) -> Result<Value, String> {
    let question = args
        .get("question")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required argument 'question'".to_string())?
        .to_string();
    let max_sources = args
        .get("max_sources")
        .and_then(|v| v.as_u64())
        .unwrap_or(4) as usize;

    let req = DaemonRequest::DistillPrivate {
        question: question.clone(),
        max_sources,
    };
    let distilled = match send_ipc_request(&req).await? {
        DaemonResponse::DistilledAnswer(ans) => ans,
        DaemonResponse::Error { message } => return Err(message),
        other => return Err(format!("Unexpected daemon response: {other:?}")),
    };

    if cfg.privacy.audit_log {
        append_audit(
            "omafind_query_private",
            &format!("sources={} model={}", distilled.source_count, distilled.model_used),
        );
    }

    Ok(text_result(&json!({
        "distilled_locally": true,
        "model_used": distilled.model_used,
        "source_count": distilled.source_count,
        "answer": wrap_untrusted("local_ollama_distillation", "private_context", &distilled.answer),
    })))
}

async fn call_get_thread(
    cfg: &OmafindConfig,
    allow_private: bool,
    args: &Value,
) -> Result<Value, String> {
    let thread_id = args
        .get("thread_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required argument 'thread_id'".to_string())?
        .to_string();
    let max_messages = args
        .get("max_messages")
        .and_then(|v| v.as_u64())
        .unwrap_or(20) as usize;

    let req = DaemonRequest::GetThread {
        thread_id: thread_id.clone(),
        allow_private,
        max_messages,
    };
    let messages = match send_ipc_request(&req).await {
        Ok(DaemonResponse::ThreadMessages { messages, .. }) => messages,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        _ => {
            let db = IndexDb::open(&db_path())?;
            db.get_thread(&thread_id, allow_private, max_messages)?
        }
    };

    if cfg.privacy.audit_log {
        append_audit(
            "omafind_get_thread",
            &format!("thread_id={} count={}", thread_id, messages.len()),
        );
    }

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

    Ok(text_result(&json!({ "thread_id": thread_id, "messages": wrapped })))
}

async fn call_create_email_draft(cfg: &OmafindConfig, args: &Value) -> Result<Value, String> {
    let to: Vec<String> = args
        .get("to")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    if to.is_empty() {
        return Err("Missing non-empty 'to' recipient array".into());
    }
    let cc: Vec<String> = args
        .get("cc")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let subject = args
        .get("subject")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required 'subject'".to_string())?
        .to_string();
    let body = args
        .get("body")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required 'body'".to_string())?
        .to_string();
    let attachments: Vec<String> = args
        .get("attachments")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let reply_to_message_id = args
        .get("reply_to_message_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let req = DaemonRequest::CreateDraft {
        to: to.clone(),
        cc: cc.clone(),
        subject: subject.clone(),
        body: body.clone(),
        attachments: attachments.clone(),
        reply_to_message_id: reply_to_message_id.clone(),
    };

    let draft = match send_ipc_request(&req).await {
        Ok(DaemonResponse::DraftCreated { draft }) => draft,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        _ => {
            let policy = PolicyMatcher::from_config(cfg)?;
            let safe_atts = validate_attachment_paths(&policy, &attachments, cfg.indexer.max_file_size_mb)?;
            let db = IndexDb::open(&db_path())?;
            db.create_draft(
                &DraftInput {
                    to,
                    cc,
                    subject,
                    body,
                    attachments: safe_atts,
                    reply_to_message_id,
                },
                86_400,
            )?
        }
    };

    if cfg.privacy.audit_log {
        append_audit(
            "omafind_create_email_draft",
            &format!("draft_id={} to={}", draft.draft_id, draft.to.join(",")),
        );
    }

    Ok(text_result(&json!({
        "draft": draft,
        "confirmation_required": true,
        "next_step": "Show this exact draft to the user, or call omafind_send_email_draft(draft_id) once they confirm they want to review & send it in Vicinae."
    })))
}

async fn call_send_email_draft(cfg: &OmafindConfig, args: &Value) -> Result<Value, String> {
    let draft_id = args
        .get("draft_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required 'draft_id'".to_string())?
        .to_string();

    let req = DaemonRequest::RequestSendApproval {
        draft_id: draft_id.clone(),
    };

    let outcome = match send_ipc_request(&req).await? {
        DaemonResponse::SendOutcome(out) => out,
        DaemonResponse::Error { message } => return Err(message),
        other => return Err(format!("Unexpected daemon response: {other:?}")),
    };

    if cfg.privacy.audit_log {
        append_audit(
            "omafind_send_email_draft",
            &format!("draft_id={} outcome={}", outcome.draft_id, outcome.outcome),
        );
    }

    Ok(text_result(&outcome))
}

fn text_result<T: serde::Serialize>(val: &T) -> Value {
    json!({
        "content": [{ "type": "text", "text": serde_json::to_string_pretty(val).unwrap_or_default() }],
        "isError": false
    })
}

pub async fn run_mcp_server() -> Result<(), String> {
    let stdin = BufReader::new(io::stdin());
    let mut stdout = io::stdout();
    let mut lines = stdin.lines();

    while let Some(raw_line) = lines.next_line().await.map_err(|e| e.to_string())? {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let Some(req_id) = id else {
            continue;
        };

        let response = match method {
            "initialize" => {
                let requested_proto = params
                    .get("protocolVersion")
                    .and_then(|v| v.as_str())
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
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match handle_mcp_tool_call(tool_name, &tool_args).await {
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

        let mut encoded = serde_json::to_string(&response).map_err(|e| e.to_string())?;
        encoded.push('\n');
        stdout
            .write_all(encoded.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        stdout.flush().await.map_err(|e| e.to_string())?;
    }

    Ok(())
}

pub fn merge_mcp_config_at(path: &std::path::PathBuf, omafind_cmd: &str, dry_run: bool) -> Result<(), String> {
    let raw = if path.exists() {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        String::new()
    };

    let mut root: Value = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&raw).map_err(|e| format!("Invalid JSON in {}: {e}", path.display()))?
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
        "vicinae".to_string(),
        json!({ "command": "vicinae", "args": ["mcp"] }),
    );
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
        omafind_core::config::ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, rendered).map_err(|e| e.to_string())?;
    omafind_core::config::ensure_secure_file(path).map_err(|e| e.to_string())?;
    println!("[omafind] Configured vicinae + omafind MCP servers in {}", path.display());
    Ok(())
}

pub fn cmd_mcp_setup(dry_run: bool) -> Result<(), String> {
    let cfg_file = home_dir().join(".gemini").join("config").join("mcp_config.json");
    let omafind_cmd = find_omafind_wrapper_bin();
    merge_mcp_config_at(&cfg_file, &omafind_cmd, dry_run)
}
