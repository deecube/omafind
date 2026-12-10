//! Async background worker handling daemon IPC, live previews, draft actions,
//! root management, and multi-turn privacy-routed streaming AI.

use crate::state::{
    DaemonStatusSnapshot, PersistedChatThread, PreviewContent, ResultItem, ScopeTab,
};
use omafind_core::agent::{
    ipc_call_resilient, run_agent_turn, AgentEvent, AgentTurnOptions, ConversationMemory,
};
use omafind_core::ai::WebSource;
use omafind_core::config::{load_or_init_config, save_config, RootConfig};
use omafind_core::db::DraftRecord;
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse, PendingApprovalEntry};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::{expand_home, home_dir};
use omafind_core::policy::Sensitivity;
use omafind_core::util::format_unix_local;
use omafind_core::vault::{AiCredentials, SecretVault};
use std::time::Instant;
use tokio::sync::{mpsc, OnceCell};

static AI_CREDS_CACHE: OnceCell<AiCredentials> = OnceCell::const_new();

async fn cached_ai_credentials() -> AiCredentials {
    AI_CREDS_CACHE
        .get_or_init(|| async { SecretVault::Keyring.load_ai_credentials().await })
        .await
        .clone()
}

#[derive(Debug)]
pub enum WorkerEvent {
    StatusLoaded(DaemonStatusSnapshot),
    SearchResults {
        gen: u64,
        items: Vec<ResultItem>,
        elapsed_ms: u64,
    },
    PreviewLoaded {
        key: String,
        content: PreviewContent,
    },
    AiToolStarted {
        gen: u64,
        id: usize,
        tool: String,
        arg: String,
    },
    AiToolFinished {
        gen: u64,
        id: usize,
        summary: String,
        elapsed_ms: u64,
        ok: bool,
    },
    AiStarted {
        gen: u64,
        query: String,
        route_label: String,
        model_label: String,
        local_sources: Vec<String>,
        sources: Vec<WebSource>,
    },
    AiToken {
        gen: u64,
        token: String,
    },
    AiDraftCreated {
        gen: u64,
        draft: DraftRecord,
    },
    AiFinished {
        gen: u64,
        elapsed_ms: u64,
        created_draft: Option<DraftRecord>,
        memory: ConversationMemory,
    },
    AiError {
        gen: u64,
        message: String,
    },
    SystemNote {
        title: String,
        body: String,
    },
    ScreenCaptured {
        label: String,
        body: String,
        capture_method: Option<String>,
        followup_query: Option<String>,
    },
    ChatHistoryLoaded {
        threads: Vec<PersistedChatThread>,
    },
    Banner(String),
}

pub fn spawn_status_refresh(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let cfg = load_or_init_config().ok();
        let (status_res, ai_creds) = tokio::join!(
            send_ipc_request(&DaemonRequest::Status),
            cached_ai_credentials()
        );
        let has_tavily_key = ai_creds.tavily_api_key.is_some();
        let (has_cloud_key, ai_provider_label) = match cfg.as_ref() {
            Some(c) => (
                ai_creds.api_key_for_provider(&c.ai.provider).is_some(),
                format!("{}/{}", c.ai.provider, c.ai.model),
            ),
            None => (false, String::new()),
        };

        let snap = match status_res {
            Ok(DaemonResponse::Status {
                pid,
                stats,
                roots,
                email_enabled,
                email_address,
                whatsapp_enabled,
                ollama,
            }) => {
                // Pre-warm local Ollama chat model quietly if online.
                if ollama.reachable && ollama.has_chat_model {
                    if let Ok(client) = OllamaClient::new(&ollama.url) {
                        let model = ollama.chat_model.clone();
                        tokio::spawn(async move { client.warm_model(&model).await });
                    }
                }
                DaemonStatusSnapshot {
                    loaded: true,
                    running: true,
                    pid: Some(pid),
                    stats: Some(stats),
                    roots,
                    email_enabled,
                    email_address,
                    whatsapp_enabled,
                    ollama: Some(ollama),
                    has_cloud_key,
                    has_tavily_key,
                    ai_provider_label,
                }
            }
            _ => DaemonStatusSnapshot {
                loaded: true,
                has_cloud_key,
                has_tavily_key,
                ai_provider_label,
                ..Default::default()
            },
        };
        let _ = tx.send(WorkerEvent::StatusLoaded(snap));
    });
}

pub fn spawn_search(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    query: String,
    scope: ScopeTab,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let start = Instant::now();
        let trimmed = query.trim().to_string();
        if trimmed.starts_with('/') && scope != ScopeTab::Drafts {
            let _ = tx.send(WorkerEvent::SearchResults {
                gen,
                items: Vec::new(),
                elapsed_ms: 0,
            });
            return;
        }

        let mut items = Vec::new();
        if !trimmed.is_empty() && scope != ScopeTab::Drafts {
            items.push(ResultItem::AskAi {
                query: trimmed.clone(),
            });
        }

        let need_approvals =
            scope == ScopeTab::Drafts || (scope == ScopeTab::All && trimmed.is_empty());
        let pending_approvals: Vec<PendingApprovalEntry> = if need_approvals {
            match send_ipc_request(&DaemonRequest::ListPendingApprovals).await {
                Ok(DaemonResponse::PendingApprovals { entries }) => entries,
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };

        match scope {
            ScopeTab::Drafts => {
                let q_low = trimmed.to_ascii_lowercase();
                for entry in pending_approvals {
                    if q_low.is_empty()
                        || entry.draft.subject.to_ascii_lowercase().contains(&q_low)
                        || entry
                            .draft
                            .to
                            .iter()
                            .any(|t| t.to_ascii_lowercase().contains(&q_low))
                    {
                        items.push(ResultItem::Draft(entry));
                    }
                }
            }
            ScopeTab::Docs => {
                if let Ok(DaemonResponse::SearchResults { hits }) =
                    send_ipc_request(&DaemonRequest::SearchDocuments {
                        query: trimmed,
                        path_prefix: None,
                        file_types: None,
                        allow_private: true,
                        limit: 25,
                    })
                    .await
                {
                    items.extend(hits.into_iter().map(ResultItem::Document));
                }
            }
            ScopeTab::Mail | ScopeTab::WhatsApp => {
                let conn = if scope == ScopeTab::Mail {
                    "email"
                } else {
                    "whatsapp"
                };
                if let Ok(DaemonResponse::MessageResults { hits }) =
                    send_ipc_request(&DaemonRequest::SearchMessages {
                        query: trimmed,
                        connector: Some(conn.into()),
                        sender: None,
                        since_ts: None,
                        archived: None,
                        allow_private: true,
                        limit: 25,
                    })
                    .await
                {
                    items.extend(hits.into_iter().map(ResultItem::Message));
                }
            }
            ScopeTab::All => {
                if trimmed.is_empty() {
                    for entry in pending_approvals {
                        items.push(ResultItem::Draft(entry));
                    }
                    if let Ok(DaemonResponse::SearchResults { hits }) =
                        send_ipc_request(&DaemonRequest::SearchDocuments {
                            query: String::new(),
                            path_prefix: None,
                            file_types: None,
                            allow_private: true,
                            limit: 10,
                        })
                        .await
                    {
                        items.extend(hits.into_iter().map(ResultItem::Document));
                    }
                    if let Ok(DaemonResponse::MessageResults { hits }) =
                        send_ipc_request(&DaemonRequest::SearchMessages {
                            query: String::new(),
                            connector: None,
                            sender: None,
                            since_ts: None,
                            archived: Some(false),
                            allow_private: true,
                            limit: 12,
                        })
                        .await
                    {
                        items.extend(hits.into_iter().map(ResultItem::Message));
                    }
                } else if let Ok(DaemonResponse::UnifiedResults(u)) =
                    send_ipc_request(&DaemonRequest::UnifiedQuery {
                        query: trimmed.clone(),
                        limit: 12,
                    })
                    .await
                {
                    items.extend(u.docs.into_iter().map(ResultItem::Document));
                    items.extend(u.messages.into_iter().map(ResultItem::Message));
                    items.extend(u.artifacts.into_iter().map(ResultItem::Artifact));
                }
            }
        }

        let _ = tx.send(WorkerEvent::SearchResults {
            gen,
            items,
            elapsed_ms: start.elapsed().as_millis() as u64,
        });
    })
}

pub fn spawn_preview(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    item: ResultItem,
) -> tokio::task::JoinHandle<()> {
    let key = item.key();
    tokio::spawn(async move {
        let content = match item {
            ResultItem::Draft(entry) => PreviewContent::Draft(entry),
            ResultItem::Artifact(art) => PreviewContent::Artifact(art),
            ResultItem::Document(doc) => {
                match send_ipc_request(&DaemonRequest::ReadDocument {
                    path: doc.path.clone(),
                    start_line: Some(doc.start_line.saturating_sub(3).max(1)),
                    max_chars: Some(8000),
                    allow_private: true,
                    wrap_untrusted: false,
                })
                .await
                {
                    Ok(DaemonResponse::DocumentContent(p)) => PreviewContent::Document {
                        title: doc.title,
                        path: p.path,
                        sensitivity: p.sensitivity,
                        start_line: p.start_line,
                        end_line: p.end_line,
                        total_lines: p.total_lines,
                        body: p.content,
                    },
                    _ => PreviewContent::Document {
                        title: doc.title,
                        path: doc.path,
                        sensitivity: doc.sensitivity,
                        start_line: doc.start_line,
                        end_line: doc.end_line,
                        total_lines: doc.end_line,
                        body: doc.snippet,
                    },
                }
            }
            ResultItem::Message(msg) => {
                let title = if msg.subject.trim().is_empty() {
                    msg.chat_or_folder.clone()
                } else {
                    msg.subject.clone()
                };
                match send_ipc_request(&DaemonRequest::GetThread {
                    thread_id: msg.thread_id.clone(),
                    allow_private: true,
                    max_messages: 40,
                })
                .await
                {
                    Ok(DaemonResponse::ThreadMessages { messages, .. }) => PreviewContent::Thread {
                        thread_id: msg.thread_id,
                        connector: msg.connector,
                        title,
                        messages,
                    },
                    Ok(DaemonResponse::Error { message }) => PreviewContent::Error(message),
                    Err(e) => PreviewContent::Error(e),
                    _ => PreviewContent::Error("Unexpected daemon response".into()),
                }
            }
            ResultItem::AskAi { .. } => return,
        };
        let _ = tx.send(WorkerEvent::PreviewLoaded { key, content });
    })
}

pub fn spawn_ai_turn(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    query: String,
    memory: ConversationMemory,
    extra_context: Option<String>,
    force_llm: bool,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let cfg = match load_or_init_config() {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(WorkerEvent::AiError { gen, message: e });
                return;
            }
        };
        let ai_creds = cached_ai_credentials().await;
        let q_for_events = query.clone();
        let tx_ev = tx.clone();

        let res = run_agent_turn(
            &cfg,
            &ai_creds,
            AgentTurnOptions {
                query,
                extra_context,
                force_llm,
                ..Default::default()
            },
            memory,
            move |ev| match ev {
                AgentEvent::ToolStarted { id, tool, arg } => {
                    let _ = tx_ev.send(WorkerEvent::AiToolStarted { gen, id, tool, arg });
                }
                AgentEvent::ToolFinished {
                    id,
                    summary,
                    elapsed_ms,
                    ok,
                } => {
                    let _ = tx_ev.send(WorkerEvent::AiToolFinished {
                        gen,
                        id,
                        summary,
                        elapsed_ms,
                        ok,
                    });
                }
                AgentEvent::RouteSelected {
                    route_label,
                    model_label,
                    local_sources,
                    web_sources,
                } => {
                    let _ = tx_ev.send(WorkerEvent::AiStarted {
                        gen,
                        query: q_for_events.clone(),
                        route_label,
                        model_label,
                        local_sources,
                        sources: web_sources,
                    });
                }
                AgentEvent::Token(token) => {
                    let _ = tx_ev.send(WorkerEvent::AiToken { gen, token });
                }
                AgentEvent::DraftCreated(draft) => {
                    let _ = tx_ev.send(WorkerEvent::AiDraftCreated { gen, draft });
                }
            },
        )
        .await;

        match res {
            Ok(outcome) => {
                let _ = tx.send(WorkerEvent::AiFinished {
                    gen,
                    elapsed_ms: outcome.elapsed_ms,
                    created_draft: outcome.created_draft,
                    memory: outcome.memory,
                });
            }
            Err(message) => {
                let _ = tx.send(WorkerEvent::AiError { gen, message });
            }
        }
    })
}

/// Captures unobstructed Wayland screen context (`omafind-cli context --behind|--region --json`)
/// asynchronously in a background thread so the TUI never freezes; if `followup_query` is
/// supplied (`/screen [region] <question>`), automatically fires the AI turn once capture completes.
pub fn spawn_screen_capture(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    region: bool,
    followup_query: Option<String>,
) {
    tokio::spawn(async move {
        let banner = if region {
            "Drag to select a screen region (Esc to cancel)…"
        } else {
            "Capturing screen context…"
        };
        let _ = tx.send(WorkerEvent::Banner(banner.into()));
        let res = tokio::task::spawn_blocking(
            move || -> Result<(String, String, Option<String>), String> {
                let exe = std::env::current_exe()
                    .map_err(|e| format!("Failed resolving omafind executable: {e}"))?;
                let args: &[&str] = if region {
                    &["context", "--region", "--json"]
                } else {
                    &["context", "--behind", "--json"]
                };
                let out = std::process::Command::new(&exe)
                    .args(args)
                    .output()
                    .map_err(|e| format!("Failed running screen capture: {e}"))?;
                if !out.status.success() {
                    let err = String::from_utf8_lossy(&out.stderr);
                    return Err(format!("Screen capture failed: {}", err.trim()));
                }
                let val: serde_json::Value = serde_json::from_slice(&out.stdout)
                    .map_err(|e| format!("Invalid screen context JSON: {e}"))?;
                if val.get("blocked").and_then(|v| v.as_bool()) == Some(true) {
                    let reason = val
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Sensitive window protected");
                    return Err(reason.to_string());
                }
                let capture_method = val
                    .get("captureMethod")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let mut parts = Vec::new();
                let label = match val.get("window") {
                    Some(w) => {
                        let cls = w.get("className").and_then(|v| v.as_str()).unwrap_or("");
                        let title = w.get("title").and_then(|v| v.as_str()).unwrap_or("");
                        if cls == "region" {
                            format!("Region ({title})")
                        } else if !cls.is_empty() || !title.is_empty() {
                            parts.push(format!("Active Window: {cls} — {title}"));
                            format!("{cls} — {title}")
                        } else {
                            "Captured Screen".to_string()
                        }
                    }
                    None => "Captured Screen".to_string(),
                };
                if let Some(term) = val.get("terminal") {
                    if let Some(cwd) = term.get("cwd").and_then(|v| v.as_str()) {
                        parts.push(format!("Terminal CWD: {cwd}"));
                    }
                    if let Some(cmd) = term.get("command").and_then(|v| v.as_str()) {
                        parts.push(format!("Terminal Command: {cmd}"));
                    }
                }
                if let Some(term_out) = val.get("terminalOutput").and_then(|v| v.as_str()) {
                    parts.push(format!("Terminal Output (exact):\n{term_out}"));
                }
                if let Some(excerpt) = val.get("documentExcerpt").and_then(|v| v.as_str()) {
                    let header = match val.get("documentPath").and_then(|v| v.as_str()) {
                        Some(p) => format!("Open Document ({p}):"),
                        None => "Open Document:".to_string(),
                    };
                    parts.push(format!("{header}\n{excerpt}"));
                }
                if let Some(sel) = val.get("selection").and_then(|v| v.as_str()) {
                    parts.push(format!("Selection:\n{sel}"));
                }
                if let Some(clip) = val.get("clipboard").and_then(|v| v.as_str()) {
                    parts.push(format!("Clipboard:\n{clip}"));
                }
                if let Some(ocr) = val.get("ocrText").and_then(|v| v.as_str()) {
                    let heading = if capture_method.as_deref() == Some("region_ocr") {
                        "Region OCR"
                    } else {
                        "Window OCR"
                    };
                    parts.push(format!("{heading}:\n{ocr}"));
                }
                let body = parts.join("\n\n");
                if body.trim().is_empty() {
                    return Err("No active window or screen text found to capture.".into());
                }
                Ok((label, body, capture_method))
            },
        )
        .await
        .map_err(|e| e.to_string())
        .and_then(|inner| inner);

        match res {
            Ok((label, body, capture_method)) => {
                let _ = tx.send(WorkerEvent::ScreenCaptured {
                    label,
                    body,
                    capture_method,
                    followup_query,
                });
            }
            Err(err) => {
                let _ = tx.send(WorkerEvent::SystemNote {
                    title: "/screen".into(),
                    body: format!("Could not capture screen: {err}"),
                });
                let _ = tx.send(WorkerEvent::Banner(format!("Screen capture: {err}")));
            }
        }
    });
}

pub fn spawn_contacts_command(tx: mpsc::UnboundedSender<WorkerEvent>, query: String) {
    tokio::spawn(async move {
        let trimmed = query.trim().to_string();
        let body = match ipc_call_resilient(&DaemonRequest::ListContacts {
            query: trimmed.clone(),
            limit: 15,
        })
        .await
        {
            Ok(DaemonResponse::ContactsList { contacts }) => {
                if contacts.is_empty() {
                    if trimmed.is_empty() {
                        "No contacts indexed yet. Sync email or WhatsApp to build the contact graph.".into()
                    } else {
                        format!("No contacts matched **\"{trimmed}\"**.")
                    }
                } else {
                    let mut lines = Vec::new();
                    for c in contacts {
                        let ch = c.channels.join(", ");
                        let mut details = Vec::new();
                        if !c.emails.is_empty() {
                            details.push(c.emails.join(", "));
                        }
                        if !c.handles.is_empty() {
                            details.push(format!("WA: {}", c.handles.join(", ")));
                        }
                        if !c.aliases.is_empty() {
                            details.push(format!("aliases: {}", c.aliases.join(", ")));
                        }
                        let seen = format_unix_local(c.last_seen)
                            .chars()
                            .take(10)
                            .collect::<String>();
                        lines.push(format!(
                            "- **{}** `[{}]` · {} msgs · last {}{}",
                            c.display_name,
                            ch,
                            c.message_count,
                            seen,
                            if details.is_empty() {
                                String::new()
                            } else {
                                format!(" — {}", details.join(" · "))
                            }
                        ));
                    }
                    lines.push(String::new());
                    lines.push(
                        "Tip: add custom nicknames under `[contacts.aliases]` in `~/.config/omafind/config.toml`."
                            .into(),
                    );
                    lines.join("\n")
                }
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => format!("Error: {message}"),
            _ => "Unexpected daemon response.".into(),
        };
        let title = if trimmed.is_empty() {
            "/contacts".to_string()
        } else {
            format!("/contacts {trimmed}")
        };
        let _ = tx.send(WorkerEvent::SystemNote { title, body });
    });
}

pub fn spawn_resolve_draft(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    draft_id: String,
    approve: bool,
    challenge: Option<String>,
) {
    tokio::spawn(async move {
        let msg = match send_ipc_request(&DaemonRequest::ResolveDraft {
            draft_id: draft_id.clone(),
            approve,
            challenge,
        })
        .await
        {
            Ok(DaemonResponse::SendOutcome(out)) => format!("Draft {}: {}", out.draft_id, out.outcome),
            Ok(DaemonResponse::Error { message }) => format!("Draft error: {message}"),
            Err(e) => format!("Draft IPC error: {e}"),
            _ => "Unexpected daemon response".into(),
        };
        let _ = tx.send(WorkerEvent::Banner(msg));
        spawn_status_refresh(tx);
    });
}

pub fn spawn_reindex(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let _ = tx.send(WorkerEvent::Banner("Reindexing local files...".into()));
        let msg = match send_ipc_request(&DaemonRequest::Reindex {
            include_messages: false,
        })
        .await
        {
            Ok(DaemonResponse::Reindexed(s)) => format!(
                "Reindexed in {}ms ({} updated, {} unchanged, {} removed).",
                s.duration_ms, s.indexed, s.skipped, s.removed
            ),
            Ok(DaemonResponse::Error { message }) => format!("Reindex error: {message}"),
            Err(e) => format!("Reindex error: {e}"),
            _ => "Reindex finished.".into(),
        };
        let _ = tx.send(WorkerEvent::SystemNote {
            title: "/reindex".into(),
            body: msg.clone(),
        });
        let _ = tx.send(WorkerEvent::Banner(msg));
        spawn_status_refresh(tx);
    });
}

pub fn spawn_roots_command(tx: mpsc::UnboundedSender<WorkerEvent>, args: String) {
    tokio::spawn(async move {
        let parts: Vec<&str> = args.split_whitespace().collect();
        let res = (|| -> Result<String, String> {
            let mut cfg = load_or_init_config()?;
            let home = home_dir();
            let normalize = |raw: &str| -> String {
                let p = expand_home(raw);
                let canon = std::fs::canonicalize(&p).unwrap_or(p);
                if let Ok(rel) = canon.strip_prefix(&home) {
                    if rel.as_os_str().is_empty() {
                        "~".to_string()
                    } else {
                        format!("~/{}", rel.display())
                    }
                } else {
                    canon.to_string_lossy().into_owned()
                }
            };
            match parts.first().copied() {
                None | Some("list") => {
                    if cfg.indexer.roots.is_empty() {
                        Ok("No indexed roots configured. Run `/roots add ~/Downloads`.".into())
                    } else {
                        let lines: Vec<String> = cfg
                            .indexer
                            .roots
                            .iter()
                            .map(|r| format!("- `{}` ({})", r.path, r.sensitivity.as_str()))
                            .collect();
                        Ok(format!(
                            "Configured indexed roots:\n{}\n\nUse `/roots add <path>` or `/roots remove <path>`.",
                            lines.join("\n")
                        ))
                    }
                }
                Some("add") => {
                    let Some(path) = parts.get(1) else {
                        return Err("Usage: /roots add <path> [workspace|private_local]".into());
                    };
                    let expanded = expand_home(path);
                    if !expanded.is_dir() {
                        return Err(format!("Directory does not exist: {}", expanded.display()));
                    }
                    let norm = normalize(path);
                    let sens = parts
                        .get(2)
                        .map(|s| Sensitivity::from_str_loose(s))
                        .unwrap_or(Sensitivity::Workspace);
                    if let Some(existing) = cfg
                        .indexer
                        .roots
                        .iter_mut()
                        .find(|r| expand_home(&r.path) == expanded || r.path == norm)
                    {
                        existing.sensitivity = sens;
                    } else {
                        cfg.indexer.roots.push(RootConfig {
                            path: norm.clone(),
                            sensitivity: sens,
                        });
                    }
                    save_config(&cfg)?;
                    let _ = std::process::Command::new("systemctl")
                        .args(["--user", "try-restart", "omafind-d.service"])
                        .status();
                    Ok(format!(
                        "Added `{norm}` ({}) and restarted `omafind-d` to begin indexing.",
                        sens.as_str()
                    ))
                }
                Some("remove" | "rm") => {
                    let Some(path) = parts.get(1) else {
                        return Err("Usage: /roots remove <path>".into());
                    };
                    let expanded = expand_home(path);
                    let norm = normalize(path);
                    let before = cfg.indexer.roots.len();
                    cfg.indexer.roots.retain(|r| {
                        r.path != *path && r.path != norm && expand_home(&r.path) != expanded
                    });
                    if cfg.indexer.roots.len() == before {
                        return Err(format!("Root not found: {path}"));
                    }
                    save_config(&cfg)?;
                    let _ = std::process::Command::new("systemctl")
                        .args(["--user", "try-restart", "omafind-d.service"])
                        .status();
                    Ok(format!("Removed `{norm}` from indexed roots."))
                }
                _ => Err("Usage: `/roots` | `/roots add <path>` | `/roots remove <path>`".into()),
            }
        })();

        let body = match res {
            Ok(m) => m,
            Err(e) => format!("Error: {e}"),
        };
        let _ = tx.send(WorkerEvent::SystemNote {
            title: format!("/roots {}", args.trim()).trim().to_string(),
            body,
        });
        spawn_status_refresh(tx);
    });
}

/// Persists a completed conversation thread into encrypted SQLCipher `chat_threads`
/// and updates its FTS5/semantic `artifacts` entry so past chats are both resumable and searchable.
pub fn spawn_save_chat_thread(thread: PersistedChatThread) {
    tokio::spawn(async move {
        let Ok(payload_json) = serde_json::to_string(&thread) else {
            return;
        };
        let _ = ipc_call_resilient(&DaemonRequest::UpsertChatThread {
            id: thread.id.clone(),
            title: thread.title.clone(),
            updated_at: thread.updated_at,
            payload_json,
        })
        .await;

        let mut body_parts = Vec::new();
        for t in &thread.turns {
            if !t.query.trim().is_empty() {
                body_parts.push(t.query.trim().to_string());
            }
            if !t.answer.trim().is_empty() {
                body_parts.push(t.answer.trim().to_string());
            }
        }
        if !body_parts.is_empty() {
            let updated_secs = thread.updated_secs();
            let _ = ipc_call_resilient(&DaemonRequest::UpsertArtifact {
                id: format!("chat:{}", thread.id),
                kind: "chat".into(),
                title: thread.title,
                body_text: body_parts.join("\n\n"),
                updated_at: updated_secs,
                sensitivity: Some("workspace".into()),
            })
            .await;
        }
    });
}

/// Loads saved conversation sessions from encrypted SQLCipher `chat_threads`.
pub fn spawn_load_chat_history(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let threads = match ipc_call_resilient(&DaemonRequest::ListChatThreads {
            limit: Some(100),
        })
        .await
        {
            Ok(DaemonResponse::ChatThreadsList { threads_json }) => threads_json
                .into_iter()
                .filter_map(|raw| serde_json::from_str::<PersistedChatThread>(&raw).ok())
                .filter(|t| !t.turns.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        let _ = tx.send(WorkerEvent::ChatHistoryLoaded { threads });
    });
}

/// Deletes a saved chat thread from both `chat_threads` and `artifacts`, then refreshes history.
pub fn spawn_delete_chat_thread(tx: mpsc::UnboundedSender<WorkerEvent>, id: String) {
    tokio::spawn(async move {
        let _ = ipc_call_resilient(&DaemonRequest::DeleteChatThread { id: id.clone() }).await;
        let _ = ipc_call_resilient(&DaemonRequest::DeleteArtifact {
            id: format!("chat:{id}"),
        })
        .await;
        let _ = tx.send(WorkerEvent::Banner("Deleted saved chat.".into()));
        spawn_load_chat_history(tx);
    });
}
