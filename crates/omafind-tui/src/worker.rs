//! Async background worker handling daemon IPC, live previews, draft actions,
//! root management, and multi-turn privacy-routed streaming AI.

use crate::state::{
    DaemonStatusSnapshot, MailFilterTab, PersistedChatThread, PreviewContent, ResultItem, ScopeTab,
};
use omafind_core::agent::{
    ipc_call_resilient, run_agent_turn, AgentEvent, AgentTurnOptions, ConversationMemory,
    PlanSnapshot, PlanStepStatus,
};
use omafind_core::ai::WebSource;
use omafind_core::config::{load_or_init_config, save_config, RootConfig};
use omafind_core::db::{ContactSummary, DraftRecord, MailDigest, MessageHit, RemoteAuditRecord};
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::{expand_home, home_dir};
use omafind_core::policy::Sensitivity;
use omafind_core::protocols::{ProtocolRunRecord, ProtocolSpec};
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
    ThemeUpdated(crate::theme::ThemePalette),
    StatusLoaded(DaemonStatusSnapshot),
    SearchResults {
        gen: u64,
        items: Vec<ResultItem>,
        elapsed_ms: u64,
        mail_meta: Option<(Option<omafind_core::db::MailCursor>, usize, bool)>,
        mail_unread_ids: Vec<String>,
    },
    MailPageAppended {
        gen: u64,
        hits: Vec<MessageHit>,
        next_cursor: Option<omafind_core::db::MailCursor>,
        total_count: usize,
        has_more: bool,
        unread_ids: Vec<String>,
    },
    MailActionApplied {
        message_id: String,
        remove_from_list: bool,
        is_read: Option<bool>,
        summary: String,
    },
    MailUnsubscribeInfo {
        message_id: String,
        mode: String,
        url: Option<String>,
        confirmed: bool,
        executed: bool,
        summary: String,
    },
    QuickDraftCreated(DraftRecord),
    MailFeedbackDone {
        message: String,
        refresh_mail: bool,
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
    AiPlanPlanningStarted {
        gen: u64,
        planner_label: String,
        zero_pii: bool,
        synth_model: String,
        fallback_note: Option<String>,
    },
    AiPlanCreated {
        gen: u64,
        plan: PlanSnapshot,
    },
    AiPlanAbandoned {
        gen: u64,
    },
    /// Legacy message sources re-linked to their threads: `(local source index, thread id)`.
    SourcesResolved {
        chat_id: String,
        turn_idx: usize,
        open_idx: usize,
        resolved: Vec<(usize, String)>,
    },
    AiPlanStepUpdated {
        gen: u64,
        step_id: String,
        status: PlanStepStatus,
        summary: Option<String>,
        elapsed_ms: Option<u64>,
    },
    AiPlanSynthesisUpdated {
        gen: u64,
        status: PlanStepStatus,
        elapsed_ms: Option<u64>,
    },
    AiStarted {
        gen: u64,
        query: String,
        route_label: String,
        model_label: String,
        local_sources: Vec<omafind_core::sources::SourceRef>,
        sources: Vec<WebSource>,
    },
    AiImagesAttached {
        gen: u64,
        local_images: Vec<String>,
        web_images: Vec<String>,
    },
    ChatImageLoaded {
        gen: u64,
        source: String,
        result: Result<crate::img_render::LoadedImage, String>,
    },
    ImageInspectLoaded {
        path: String,
        title: String,
        ocr_text: String,
        result: Result<crate::img_render::LoadedImage, String>,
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
        final_answer: String,
        route_label: String,
        model_label: String,
        local_sources: Vec<omafind_core::sources::SourceRef>,
        web_sources: Vec<WebSource>,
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
        gen: u64,
        label: String,
        body: String,
        capture_method: Option<String>,
        followup_query: Option<String>,
    },
    DraftResolved {
        draft_id: String,
        outcome: Option<String>,
        message: String,
    },
    ChatHistoryLoaded {
        threads: Vec<PersistedChatThread>,
    },
    RemoteAuditLoaded {
        entries: Vec<RemoteAuditRecord>,
    },
    ContactsLoaded {
        contacts: Vec<ContactSummary>,
    },
    ContactRecentMessages {
        key: String,
        hits: Vec<MessageHit>,
        dossier: Option<omafind_core::db::ContactDossier>,
    },
    ProtocolsLoaded {
        protocols: Vec<ProtocolSpec>,
        runs: Vec<ProtocolRunRecord>,
        raw_tomls: std::collections::HashMap<String, String>,
    },
    MemoryFactsLoaded {
        facts: Vec<omafind_core::db::MemoryFactRecord>,
    },
    MemoryConsolidated {
        summary: String,
    },
    DesktopStateLoaded {
        result: Result<omafind_core::desktop_aci::DesktopStateSnapshot, String>,
    },
    DailyBriefLoaded {
        brief: omafind_core::db::DailyBrief,
    },
    MailDigestLoaded {
        digest: MailDigest,
    },
    AttentionDigestUpdated(MailDigest),
    Banner(String),
}

pub fn spawn_status_refresh(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let cfg = load_or_init_config().ok();
        let env_set = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
        };
        let env_tavily = env_set("TAVILY_API_KEY");
        let env_groq = env_set("GROQ_API_KEY");
        let env_openai = env_set("OPENAI_API_KEY");
        let (env_cloud, ai_provider_label) = match cfg.as_ref() {
            Some(c) => {
                let has_env = match c.ai.provider.trim().to_ascii_lowercase().as_str() {
                    "groq" => env_groq,
                    "openai" => env_openai,
                    _ => env_groq || env_openai,
                };
                (has_env, format!("{}/{}", c.ai.provider, c.ai.model))
            }
            None => (false, String::new()),
        };

        // Fetch Status and pre-warmed MailDigest concurrently at t=0ms (cached <1ms in omafind-d)
        // so Frame 1 paints INDEX + ATTENTION + RECENT together with zero pop-in jump.
        let tx_digest = tx.clone();
        tokio::spawn(async move {
            if let Ok(DaemonResponse::MailDigest(d)) = send_ipc_request(&DaemonRequest::MailDigest {
                since_days: 14,
                limit: 3,
            })
            .await
            {
                let _ = tx_digest.send(WorkerEvent::AttentionDigestUpdated(d));
            }
        });

        let status_res = send_ipc_request(&DaemonRequest::Status).await;
        let snap = match status_res {
            Ok(DaemonResponse::Status {
                pid,
                stats,
                roots,
                email_enabled,
                email_address,
                email_error,
                whatsapp_enabled,
                whatsapp_error,
                ollama,
                has_cloud_key,
                has_tavily_key,
            }) => {
                // Pre-warm local Ollama chat model & TUI keyring cache quietly in background
                // AFTER returning initial status so cold launch never stalls on D-Bus/HTTP.
                if ollama.reachable && ollama.has_chat_model {
                    let keep_alive = load_or_init_config()
                        .map(|c| c.ollama.effective_keep_alive().to_string())
                        .unwrap_or_else(|_| "5m".to_string());
                    if let Ok(client) =
                        OllamaClient::new(&ollama.url).map(|c| c.with_keep_alive(keep_alive))
                    {
                        let model = ollama.chat_model.clone();
                        tokio::spawn(async move { client.warm_model(&model).await });
                    }
                }
                tokio::spawn(async {
                    let _ = cached_ai_credentials().await;
                });
                DaemonStatusSnapshot {
                    loaded: true,
                    running: true,
                    pid: Some(pid),
                    stats: Some(stats),
                    roots,
                    email_enabled,
                    email_address,
                    email_error,
                    whatsapp_enabled,
                    whatsapp_error,
                    ollama: Some(ollama),
                    has_cloud_key: has_cloud_key || env_cloud,
                    has_tavily_key: has_tavily_key || env_tavily,
                    ai_provider_label,
                    attention_digest: None,
                }
            }
            _ => {
                let ai_creds = cached_ai_credentials().await;
                let has_cloud_key = cfg
                    .as_ref()
                    .and_then(|c| ai_creds.api_key_for_provider(&c.ai.provider))
                    .is_some();
                let has_tavily_key = ai_creds.tavily_api_key.is_some();
                DaemonStatusSnapshot {
                    loaded: true,
                    has_cloud_key,
                    has_tavily_key,
                    ai_provider_label,
                    ..Default::default()
                }
            }
        };
        let _ = tx.send(WorkerEvent::StatusLoaded(snap));
    });
}

pub fn spawn_search(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    query: String,
    scope: ScopeTab,
    mail_filter: MailFilterTab,
    mail_account: Option<String>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let start = Instant::now();
        let trimmed = query.trim().to_string();
        if trimmed.starts_with('/') && !matches!(scope, ScopeTab::Drafts | ScopeTab::Apps) {
            let _ = tx.send(WorkerEvent::SearchResults {
                gen,
                items: Vec::new(),
                elapsed_ms: 0,
                mail_meta: None,
                mail_unread_ids: Vec::new(),
            });
            return;
        }

        let mut items = Vec::new();
        let mut mail_meta: Option<(Option<omafind_core::db::MailCursor>, usize, bool)> = None;
        let mut mail_unread_ids: Vec<String> = Vec::new();
        if !trimmed.is_empty() && !matches!(scope, ScopeTab::Drafts | ScopeTab::Apps) {
            items.push(ResultItem::AskAi {
                query: trimmed.clone(),
            });
        }

        match scope {
            ScopeTab::Apps => {
                let q = trimmed.clone();
                let matches = tokio::task::spawn_blocking(move || {
                    omafind_core::apps::search_desktop_apps_cached(&q, 80)
                })
                .await
                .unwrap_or_default();
                items.extend(matches.into_iter().map(ResultItem::App));
            }
            ScopeTab::Drafts => {
                let pending_approvals = match send_ipc_request(&DaemonRequest::ListPendingApprovals).await {
                    Ok(DaemonResponse::PendingApprovals { entries }) => entries,
                    _ => Vec::new(),
                };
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
            ScopeTab::Images => {
                if let Ok(DaemonResponse::SearchResults { hits }) =
                    send_ipc_request(&DaemonRequest::SearchDocuments {
                        query: trimmed,
                        path_prefix: None,
                        file_types: Some(vec!["image".into()]),
                        allow_private: true,
                        limit: 25,
                    })
                    .await
                {
                    items.extend(hits.into_iter().map(ResultItem::Document));
                }
            }
            ScopeTab::Mail => {
                match mail_filter {
                    MailFilterTab::AwaitReply => {
                        if let Ok(DaemonResponse::MailAwaitReply { items: waiting }) =
                            send_ipc_request(&DaemonRequest::MailAwaitReply {
                                since_days: 30,
                                limit: 30,
                            })
                            .await
                        {
                            let q_low = trimmed.to_ascii_lowercase();
                            for w in waiting {
                                if !q_low.is_empty()
                                    && !w.sender.to_ascii_lowercase().contains(&q_low)
                                    && !w.subject.to_ascii_lowercase().contains(&q_low)
                                    && !w.snippet.to_ascii_lowercase().contains(&q_low)
                                {
                                    continue;
                                }
                                let is_wa = w.channel.eq_ignore_ascii_case("whatsapp");
                                let real_msg_id = if !w.latest_message_id.is_empty() {
                                    w.latest_message_id
                                } else {
                                    w.thread_id.clone()
                                };
                                items.push(ResultItem::Message(MessageHit {
                                    id: real_msg_id,
                                    connector: if is_wa { "whatsapp" } else { "email" }.into(),
                                    chat_or_folder: if is_wa {
                                        w.subject.clone()
                                    } else {
                                        "INBOX".into()
                                    },
                                    thread_id: w.thread_id,
                                    sender: w.sender,
                                    subject: w.subject,
                                    sent_at: w.sent_at,
                                    sensitivity: "private_local".into(),
                                    snippet: w.snippet,
                                    attachments: Vec::new(),
                                    score: w.signal_score.max(10.0),
                                    archived: false,
                                    mail_category: if is_wa { "whatsapp" } else { "personal" }.into(),
                                }));
                            }
                        }
                    }
                    MailFilterTab::All
                    | MailFilterTab::Core
                    | MailFilterTab::Receipts
                    | MailFilterTab::Updates
                    | MailFilterTab::Newsletter
                    | MailFilterTab::Promo => {
                        if let Ok(DaemonResponse::MailPage(page)) =
                            send_ipc_request(&DaemonRequest::MailListPage {
                                query: trimmed,
                                category: mail_filter.db_category().map(str::to_string),
                                account: mail_account,
                                before_cursor: None,
                                limit: 80,
                            })
                            .await
                        {
                            mail_meta = Some((page.next_cursor, page.total_count, page.has_more));
                            mail_unread_ids = page.unread_ids;
                            items.extend(page.hits.into_iter().map(ResultItem::Message));
                        }
                    }
                }
            }
            ScopeTab::WhatsApp => {
                if let Ok(DaemonResponse::MessageResults { hits }) =
                    send_ipc_request(&DaemonRequest::SearchMessages {
                        query: trimmed,
                        connector: Some("whatsapp".into()),
                        sender: None,
                        since_ts: None,
                        archived: None,
                        allow_private: true,
                        limit: 25,
                        prefer_recent: false,
                    })
                    .await
                {
                    items.extend(hits.into_iter().map(ResultItem::Message));
                }
            }
            ScopeTab::All => {
                if trimmed.is_empty() {
                    let req_ap = DaemonRequest::ListPendingApprovals;
                    let req_doc = DaemonRequest::SearchDocuments {
                        query: String::new(),
                        path_prefix: None,
                        file_types: None,
                        allow_private: true,
                        limit: 10,
                    };
                    let req_msg = DaemonRequest::SearchMessages {
                        query: String::new(),
                        connector: None,
                        sender: None,
                        since_ts: None,
                        archived: None,
                        allow_private: true,
                        limit: 12,
                        prefer_recent: false,
                    };
                    let (ap_res, doc_res, msg_res) = tokio::join!(
                        send_ipc_request(&req_ap),
                        send_ipc_request(&req_doc),
                        send_ipc_request(&req_msg),
                    );
                    if let Ok(DaemonResponse::PendingApprovals { entries }) = ap_res {
                        items.extend(entries.into_iter().map(ResultItem::Draft));
                    }
                    if let Ok(DaemonResponse::SearchResults { hits }) = doc_res {
                        items.extend(hits.into_iter().map(ResultItem::Document));
                    }
                    if let Ok(DaemonResponse::MessageResults { hits }) = msg_res {
                        items.extend(hits.into_iter().map(ResultItem::Message));
                    }
                } else {
                    let q_apps = trimmed.clone();
                    let word_count = trimmed.split_whitespace().count();
                    let apps_fut = async move {
                        if word_count <= 4 {
                            tokio::task::spawn_blocking(move || {
                                omafind_core::apps::search_desktop_apps_cached(&q_apps, 4)
                                    .into_iter()
                                    .filter(|m| m.score >= 50.0)
                                    .take(3)
                                    .collect::<Vec<_>>()
                            })
                            .await
                            .unwrap_or_default()
                        } else {
                            Vec::new()
                        }
                    };
                    let req = DaemonRequest::UnifiedQuery {
                        query: trimmed.clone(),
                        limit: 12,
                    };
                    let ipc_fut = send_ipc_request(&req);
                    let (app_hits, unified_res) = tokio::join!(apps_fut, ipc_fut);
                    items.extend(app_hits.into_iter().map(ResultItem::App));
                    if let Ok(DaemonResponse::UnifiedResults(u)) = unified_res {
                        items.extend(u.docs.into_iter().map(ResultItem::Document));
                        items.extend(u.messages.into_iter().map(ResultItem::Message));
                        items.extend(u.artifacts.into_iter().map(ResultItem::Artifact));
                    }
                }
            }
        }

        let _ = tx.send(WorkerEvent::SearchResults {
            gen,
            items,
            elapsed_ms: start.elapsed().as_millis() as u64,
            mail_meta,
            mail_unread_ids,
        });
    })
}

/// Keyset-paginated infinite scroll loader for `/mail` (fetches next 80 threads in `<2ms`).
pub fn spawn_load_more_mail(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    query: String,
    mail_filter: MailFilterTab,
    mail_account: Option<String>,
    before_cursor: omafind_core::db::MailCursor,
) {
    tokio::spawn(async move {
        if let Ok(DaemonResponse::MailPage(page)) =
            send_ipc_request(&DaemonRequest::MailListPage {
                query: query.trim().to_string(),
                category: mail_filter.db_category().map(str::to_string),
                account: mail_account,
                before_cursor: Some(before_cursor),
                limit: 80,
            })
            .await
        {
            let _ = tx.send(WorkerEvent::MailPageAppended {
                gen,
                hits: page.hits,
                next_cursor: page.next_cursor,
                total_count: page.total_count,
                has_more: page.has_more,
                unread_ids: page.unread_ids,
            });
        }
    });
}

pub fn spawn_mail_archive(tx: mpsc::UnboundedSender<WorkerEvent>, message_id: String) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailArchive {
            message_id: message_id.clone(),
        })
        .await
        {
            Ok(DaemonResponse::MailActionDone {
                message_id,
                summary,
                ..
            }) => {
                let _ = tx.send(WorkerEvent::MailActionApplied {
                    message_id,
                    remove_from_list: true,
                    is_read: None,
                    summary,
                });
            }
            Ok(DaemonResponse::Error { message }) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Archive failed: {message}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Archive failed: {e}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_set_read(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    message_id: String,
    is_read: bool,
) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailSetRead {
            message_id: message_id.clone(),
            is_read,
        })
        .await
        {
            Ok(DaemonResponse::MailActionDone {
                message_id,
                summary,
                ..
            }) => {
                let _ = tx.send(WorkerEvent::MailActionApplied {
                    message_id,
                    remove_from_list: false,
                    is_read: Some(is_read),
                    summary,
                });
            }
            Ok(DaemonResponse::Error { message }) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Flag update failed: {message}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Flag update failed: {e}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_snooze(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    message_id: String,
    thread_id: String,
    snooze_secs: i64,
    reminder_title: String,
) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailSnooze {
            message_id: message_id.clone(),
            thread_id,
            snooze_secs,
        })
        .await
        {
            Ok(DaemonResponse::MailActionDone {
                message_id,
                summary,
                ..
            }) => {
                // Best-effort native Omarchy desktop reminder for snoozed emails (<= 48h).
                if snooze_secs > 0 && snooze_secs <= 48 * 3600 {
                    let mins = (snooze_secs / 60).max(1).to_string();
                    let label = format!(
                        "Mail: {}",
                        reminder_title.chars().take(60).collect::<String>()
                    );
                    let _ = std::process::Command::new("omarchy")
                        .args(["reminder", &mins, &label])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn();
                }
                let _ = tx.send(WorkerEvent::MailActionApplied {
                    message_id,
                    remove_from_list: snooze_secs > 0,
                    is_read: None,
                    summary,
                });
            }
            Ok(DaemonResponse::Error { message }) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Snooze failed: {message}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Snooze failed: {e}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_unsubscribe(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    message_id: String,
    confirm: bool,
) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailUnsubscribe {
            message_id: message_id.clone(),
            confirm,
        })
        .await
        {
            Ok(DaemonResponse::MailUnsubscribeResult {
                message_id,
                mode,
                url,
                executed,
                summary,
                ..
            }) => {
                let _ = tx.send(WorkerEvent::MailUnsubscribeInfo {
                    message_id,
                    mode,
                    url,
                    confirmed: confirm,
                    executed,
                    summary,
                });
            }
            Ok(DaemonResponse::Error { message }) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Unsubscribe failed: {message}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Unsubscribe failed: {e}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_create_quick_reply_draft(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    connector: String,
    to: Vec<String>,
    subject: String,
    reply_to_message_id: Option<String>,
) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::CreateDraft {
            connector,
            to,
            cc: Vec::new(),
            subject,
            body: String::new(),
            attachments: Vec::new(),
            reply_to_message_id,
        })
        .await
        {
            Ok(DaemonResponse::DraftCreated { draft }) => {
                let _ = tx.send(WorkerEvent::QuickDraftCreated(draft));
            }
            Ok(DaemonResponse::Error { message }) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Draft creation failed: {message}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Draft creation failed: {e}")));
            }
            _ => {}
        }
    });
}

struct ThreadPreviewResult {
    content: PreviewContent,
    pending_wa_media: bool,
    uncached_urls: Vec<String>,
}

async fn fetch_thread_preview_content(
    thread_id: String,
    connector: String,
    title: String,
) -> ThreadPreviewResult {
    match send_ipc_request(&DaemonRequest::GetThread {
        thread_id: thread_id.clone(),
        allow_private: true,
        max_messages: 40,
    })
    .await
    {
        Ok(DaemonResponse::ThreadMessages { messages, .. }) => {
            let mut candidate_urls = Vec::new();
            if connector == "whatsapp" {
                for m in messages.iter().rev() {
                    if candidate_urls.len() >= 6 {
                        break;
                    }
                    if m.body_text.contains("https://") {
                        for url in crate::link_preview::extract_public_https_urls(&m.body_text) {
                            if !candidate_urls.contains(&url) {
                                candidate_urls.push(url);
                                if candidate_urls.len() >= 6 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            let (link_thumbs, uncached_urls) = if candidate_urls.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                tokio::task::spawn_blocking(move || {
                    let mut cached_thumbs = Vec::new();
                    let mut missing_urls = Vec::new();
                    for url in candidate_urls {
                        if let Some(t) = crate::link_preview::load_cached_link_thumbnail(&url) {
                            cached_thumbs.push(t);
                        } else {
                            missing_urls.push(url);
                        }
                    }
                    (cached_thumbs, missing_urls)
                })
                .await
                .unwrap_or_default()
            };
            ThreadPreviewResult {
                content: PreviewContent::Thread {
                    thread_id,
                    connector,
                    title,
                    messages,
                    images: Vec::new(),
                    link_thumbs,
                },
                pending_wa_media: false,
                uncached_urls,
            }
        }
        Ok(DaemonResponse::Error { message }) => ThreadPreviewResult {
            content: PreviewContent::Error(message),
            pending_wa_media: false,
            uncached_urls: Vec::new(),
        },
        Err(e) => ThreadPreviewResult {
            content: PreviewContent::Error(e),
            pending_wa_media: false,
            uncached_urls: Vec::new(),
        },
        _ => ThreadPreviewResult {
            content: PreviewContent::Error("Unexpected daemon response".into()),
            pending_wa_media: false,
            uncached_urls: Vec::new(),
        },
    }
}

async fn resolve_uncached_link_thumbs(urls: Vec<String>) -> Vec<crate::state::ThreadLinkThumb> {
    if urls.is_empty() {
        return Vec::new();
    }
    let mut set = tokio::task::JoinSet::new();
    for url in urls.into_iter().take(6) {
        set.spawn(crate::link_preview::resolve_link_thumbnail(url));
    }
    let mut out = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(Some(thumb)) = res {
            out.push(thumb);
        }
    }
    out
}

pub fn spawn_preview(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    item: ResultItem,
) -> tokio::task::JoinHandle<()> {
    spawn_preview_after(tx, item, std::time::Duration::ZERO)
}

/// Debounced variant for rapid arrow/`j`/`k`/mouse-wheel cursor navigation so skipped threads
/// abort cleanly before hitting daemon IPC or decoding attachments on blocking threads.
pub fn spawn_preview_debounced(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    item: ResultItem,
) -> tokio::task::JoinHandle<()> {
    spawn_preview_after(tx, item, std::time::Duration::from_millis(20))
}

fn spawn_preview_after(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    item: ResultItem,
    delay: std::time::Duration,
) -> tokio::task::JoinHandle<()> {
    let key = item.key();
    tokio::spawn(async move {
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let mut watch_wa_media: Option<(String, String, String)> = None;
        let mut uncached_urls: Vec<String> = Vec::new();
        let content = match item {
            ResultItem::App(m) => PreviewContent::App(m),
            ResultItem::Draft(entry) => PreviewContent::Draft(entry),
            ResultItem::Artifact(art) => PreviewContent::Artifact(art),
            ResultItem::Document(doc) => {
                let is_img = doc.source_type == "image"
                    || omafind_core::extract::is_image_file(std::path::Path::new(&doc.path));
                if is_img {
                    let img_path = std::path::PathBuf::from(&doc.path);
                    let img_fut = tokio::task::spawn_blocking(move || {
                        crate::img_render::load_local_image(&img_path)
                    });
                    let doc_req = DaemonRequest::ReadDocument {
                        path: doc.path.clone(),
                        start_line: Some(1),
                        max_chars: Some(4000),
                        allow_private: true,
                        wrap_untrusted: false,
                    };
                    let doc_fut = send_ipc_request(&doc_req);
                    let (img_res, doc_res) = tokio::join!(img_fut, doc_fut);
                    let ocr_text = match doc_res {
                        Ok(DaemonResponse::DocumentContent(p)) => p.content,
                        _ => doc.snippet.clone(),
                    };
                    match img_res {
                        Ok(Ok(loaded)) => PreviewContent::Image {
                            title: doc.title,
                            path: doc.path,
                            sensitivity: doc.sensitivity,
                            loaded,
                            ocr_text,
                        },
                        Ok(Err(err)) => PreviewContent::Error(format!(
                            "{err}\n\nPath: {}\n\n{}",
                            doc.path, ocr_text
                        )),
                        Err(_) => PreviewContent::Error("Image decoder worker cancelled.".into()),
                    }
                } else {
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
            }
            ResultItem::Message(msg) => {
                let title = if msg.subject.trim().is_empty() {
                    msg.chat_or_folder.clone()
                } else {
                    msg.subject.clone()
                };
                let tid = msg.thread_id.clone();
                let conn = msg.connector.clone();
                let res =
                    fetch_thread_preview_content(tid.clone(), conn.clone(), title.clone()).await;
                if res.pending_wa_media && conn == "whatsapp" {
                    watch_wa_media = Some((tid, conn, title));
                }
                uncached_urls = res.uncached_urls;
                res.content
            }
            ResultItem::AskAi { .. } => return,
        };
        let _ = tx.send(WorkerEvent::PreviewLoaded {
            key: key.clone(),
            content: content.clone(),
        });

        // Background phase 2a: resolve uncached WhatsApp link thumbnails & titles without
        // blocking initial text rendering.
        let mut latest_content = content;
        if !uncached_urls.is_empty() && !tx.is_closed() {
            let extra_thumbs = resolve_uncached_link_thumbs(uncached_urls).await;
            if !extra_thumbs.is_empty() {
                if let PreviewContent::Thread {
                    ref mut link_thumbs,
                    ..
                } = latest_content
                {
                    for et in extra_thumbs {
                        if !link_thumbs.iter().any(|x| x.url == et.url) {
                            link_thumbs.push(et);
                        }
                    }
                }
                let _ = tx.send(WorkerEvent::PreviewLoaded {
                    key: key.clone(),
                    content: latest_content,
                });
            }
        }

        // Background phase 2b: watch for late-arriving WhatsApp PDO image downloads.
        if let Some((tid, conn, title)) = watch_wa_media {
            let mut since_seq: u64 = 0;
            for _ in 0..3 {
                if tx.is_closed() {
                    break;
                }
                match send_ipc_request(&DaemonRequest::WaitForUpdate {
                    since_seq,
                    timeout_ms: Some(5_000),
                })
                .await
                {
                    Ok(DaemonResponse::UpdateNotification {
                        seq,
                        changed: true,
                        kind,
                    }) => {
                        since_seq = seq;
                        if kind == "whatsapp_media" || kind == "whatsapp_message" {
                            let res = fetch_thread_preview_content(
                                tid.clone(),
                                conn.clone(),
                                title.clone(),
                            )
                            .await;
                            let _ = tx.send(WorkerEvent::PreviewLoaded {
                                key: key.clone(),
                                content: res.content,
                            });
                            if !res.pending_wa_media {
                                break;
                            }
                        }
                    }
                    Ok(DaemonResponse::UpdateNotification { seq, .. }) => {
                        if since_seq == 0 {
                            since_seq = seq;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
    })
}

pub fn spawn_ai_turn(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    memory: ConversationMemory,
    opts: AgentTurnOptions,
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
        let q_for_events = opts.query.clone();
        let tx_ev = tx.clone();

        let res = run_agent_turn(
            &cfg,
            &ai_creds,
            opts,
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
                AgentEvent::PlanPlanningStarted {
                    planner_label,
                    zero_pii,
                    synth_model,
                    fallback_note,
                } => {
                    let _ = tx_ev.send(WorkerEvent::AiPlanPlanningStarted {
                        gen,
                        planner_label,
                        zero_pii,
                        synth_model,
                        fallback_note,
                    });
                }
                AgentEvent::PlanCreated(plan) => {
                    let _ = tx_ev.send(WorkerEvent::AiPlanCreated { gen, plan });
                }
                AgentEvent::PlanAbandoned => {
                    let _ = tx_ev.send(WorkerEvent::AiPlanAbandoned { gen });
                }
                AgentEvent::PlanStepUpdated {
                    step_id,
                    status,
                    summary,
                    elapsed_ms,
                } => {
                    let _ = tx_ev.send(WorkerEvent::AiPlanStepUpdated {
                        gen,
                        step_id,
                        status,
                        summary,
                        elapsed_ms,
                    });
                }
                AgentEvent::PlanSynthesisUpdated { status, elapsed_ms } => {
                    let _ = tx_ev.send(WorkerEvent::AiPlanSynthesisUpdated {
                        gen,
                        status,
                        elapsed_ms,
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
                AgentEvent::ImagesAttached {
                    local_images,
                    web_images,
                } => {
                    let _ = tx_ev.send(WorkerEvent::AiImagesAttached {
                        gen,
                        local_images: local_images.clone(),
                        web_images: web_images.clone(),
                    });
                    for p in local_images {
                        spawn_chat_image_load(tx_ev.clone(), gen, p, false);
                    }
                    for url in web_images {
                        spawn_chat_image_load(tx_ev.clone(), gen, url, true);
                    }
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
                    final_answer: outcome.answer,
                    route_label: outcome.route_label,
                    model_label: outcome.model_label,
                    local_sources: outcome.local_sources,
                    web_sources: outcome.web_sources,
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
    gen: u64,
    region: bool,
    followup_query: Option<String>,
) -> tokio::task::JoinHandle<()> {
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
                    gen,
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
    })
}

pub fn spawn_load_contacts(tx: mpsc::UnboundedSender<WorkerEvent>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        match ipc_call_resilient(&DaemonRequest::ListContacts {
            query: String::new(),
            limit: 2000,
        })
        .await
        {
            Ok(DaemonResponse::ContactsList { contacts }) => {
                let _ = tx.send(WorkerEvent::ContactsLoaded { contacts });
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::ContactsLoaded {
                    contacts: Vec::new(),
                });
                let _ = tx.send(WorkerEvent::Banner(format!(
                    "Contacts lookup error: {message}"
                )));
            }
            _ => {
                let _ = tx.send(WorkerEvent::ContactsLoaded {
                    contacts: Vec::new(),
                });
                let _ = tx.send(WorkerEvent::Banner(
                    "Unexpected daemon response loading contacts.".into(),
                ));
            }
        }
    })
}

pub fn spawn_load_contact_messages(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    key: String,
    raw_senders: Vec<String>,
    emails: Vec<String>,
    display_name: String,
    lookup_token: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let dossier = match ipc_call_resilient(&DaemonRequest::ContactDossier {
            raw_senders,
            emails,
            display_name,
            limit: 10,
        })
        .await
        {
            Ok(DaemonResponse::ContactDossier(d)) => Some(d),
            _ => None,
        };
        let hits = if let Some(ref d) = dossier {
            d.recent_messages.clone()
        } else {
            match ipc_call_resilient(&DaemonRequest::SearchMessages {
                query: String::new(),
                connector: None,
                sender: Some(lookup_token),
                since_ts: None,
                archived: None,
                allow_private: true,
                limit: 8,
                prefer_recent: false,
            })
            .await
            {
                Ok(DaemonResponse::MessageResults { hits }) => hits,
                _ => Vec::new(),
            }
        };
        let _ = tx.send(WorkerEvent::ContactRecentMessages { key, hits, dossier });
    })
}

pub fn spawn_resolve_draft(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    draft_id: String,
    approve: bool,
    challenge: Option<String>,
) {
    tokio::spawn(async move {
        let (outcome, msg) = match send_ipc_request(&DaemonRequest::ResolveDraft {
            draft_id: draft_id.clone(),
            approve,
            challenge,
        })
        .await
        {
            Ok(DaemonResponse::SendOutcome(out)) => (
                Some(out.outcome.clone()),
                format!("Draft {}: {}", out.draft_id, out.outcome),
            ),
            Ok(DaemonResponse::Error { message }) => (None, format!("Draft error: {message}")),
            Err(e) => (None, format!("Draft IPC error: {e}")),
            _ => (None, "Unexpected daemon response".into()),
        };
        let _ = tx.send(WorkerEvent::DraftResolved {
            draft_id,
            outcome,
            message: msg,
        });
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
        let args_clone = args.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<String, String> {
            let parts: Vec<&str> = args_clone.split_whitespace().collect();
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
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|inner| inner);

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
pub fn spawn_save_chat_thread(thread: PersistedChatThread) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let Ok(payload_json) = serde_json::to_string(&thread) else {
            return;
        };
        let _ = send_ipc_request(&DaemonRequest::UpsertChatThread {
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
            let _ = send_ipc_request(&DaemonRequest::UpsertArtifact {
                id: format!("chat:{}", thread.id),
                kind: "chat".into(),
                title: thread.title,
                body_text: body_parts.join("\n\n"),
                updated_at: updated_secs,
                sensitivity: Some("workspace".into()),
            })
            .await;
        }
    })
}

/// Loads saved conversation sessions from encrypted SQLCipher `chat_threads`.
pub fn spawn_load_chat_history(tx: mpsc::UnboundedSender<WorkerEvent>) {
    spawn_load_chat_history_limit(tx, 100);
}

/// Fast startup loader fetching only the top recent sessions for the Landing screen
/// (`RECENT` displays 4 entries + `Alt+1..4`), avoiding a 100-thread JSON parse on cold launch.
pub fn spawn_load_recent_chat_history(tx: mpsc::UnboundedSender<WorkerEvent>) {
    spawn_load_chat_history_limit(tx, 4);
}

fn spawn_load_chat_history_limit(tx: mpsc::UnboundedSender<WorkerEvent>, limit: usize) {
    tokio::spawn(async move {
        let threads = match ipc_call_resilient(&DaemonRequest::ListChatThreads {
            limit: Some(limit),
        })
        .await
        {
            Ok(DaemonResponse::ChatThreadsList { threads_json }) => threads_json
                .into_iter()
                .filter_map(|raw| serde_json::from_str::<PersistedChatThread>(&raw).ok())
                .filter(|t| !t.turns.is_empty())
                .map(|mut t| {
                    t.populate_search_blob();
                    t
                })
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

async fn fetch_remote_audit_entries() -> Vec<RemoteAuditRecord> {
    match ipc_call_resilient(&DaemonRequest::ListRemoteAudit {
        limit: Some(150),
        status: None,
    })
    .await
    {
        Ok(DaemonResponse::RemoteAuditList { entries }) => entries,
        _ => Vec::new(),
    }
}

/// Fetches the latest WhatsApp Command Centre audit log entries from SQLCipher `remote_audit_log`.
pub fn spawn_load_remote_audit(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let entries = fetch_remote_audit_entries().await;
        let _ = tx.send(WorkerEvent::RemoteAuditLoaded { entries });
    });
}

/// Live-watches daemon update notifications while `/audit` is open so new WhatsApp triggers,
/// `/ok` confirmations, running trace steps, and final replies stream in automatically.
pub fn spawn_audit_watcher(tx: mpsc::UnboundedSender<WorkerEvent>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut since_seq: u64 = 0;
        loop {
            if tx.is_closed() {
                break;
            }
            match send_ipc_request(&DaemonRequest::WaitForUpdate {
                since_seq,
                timeout_ms: Some(15_000),
            })
            .await
            {
                Ok(DaemonResponse::UpdateNotification { seq, changed, .. }) => {
                    since_seq = seq;
                    if changed {
                        let entries = fetch_remote_audit_entries().await;
                        if tx.send(WorkerEvent::RemoteAuditLoaded { entries }).is_err() {
                            break;
                        }
                    }
                }
                _ => {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                }
            }
        }
    })
}

/// Asynchronously decodes a local or HTTPS remote image for inline rendering in a Chat turn.
pub fn spawn_chat_image_load(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    gen: u64,
    source: String,
    is_remote: bool,
) {
    tokio::spawn(async move {
        let result = if is_remote {
            crate::img_render::load_remote_image(&source).await
        } else {
            let p = std::path::PathBuf::from(&source);
            tokio::task::spawn_blocking(move || crate::img_render::load_local_image(&p))
                .await
                .unwrap_or_else(|_| Err("Image decode worker cancelled.".into()))
        };
        let _ = tx.send(WorkerEvent::ChatImageLoaded {
            gen,
            source,
            result,
        });
    });
}

/// Loads a local image and its indexed (or freshly extracted) OCR metadata directly into Chat
/// when the user invokes `/img <path>` without a follow-up question.
pub fn spawn_local_image_inspect(tx: mpsc::UnboundedSender<WorkerEvent>, path: String) {
    tokio::spawn(async move {
        let title = std::path::Path::new(&path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&path)
            .to_string();
        let p_img = std::path::PathBuf::from(&path);
        let p_ocr = p_img.clone();
        let img_fut = tokio::task::spawn_blocking(move || crate::img_render::load_local_image(&p_img));
        let doc_req = DaemonRequest::ReadDocument {
            path: path.clone(),
            start_line: Some(1),
            max_chars: Some(4000),
            allow_private: true,
            wrap_untrusted: false,
        };
        let doc_fut = send_ipc_request(&doc_req);
        let (img_res, doc_res) = tokio::join!(img_fut, doc_fut);
        let ocr_text = match doc_res {
            Ok(DaemonResponse::DocumentContent(p)) if !p.content.trim().is_empty() => p.content,
            _ => tokio::task::spawn_blocking(move || {
                omafind_core::extract::extract_document_text(&p_ocr, 25)
                    .ok()
                    .flatten()
                    .map(|ex| ex.text)
                    .unwrap_or_default()
            })
            .await
            .unwrap_or_default(),
        };
        let result = img_res.unwrap_or_else(|_| Err("Image decode worker cancelled.".into()));
        let _ = tx.send(WorkerEvent::ImageInspectLoaded {
            path,
            title,
            ocr_text,
            result,
        });
    });
}

/// Fetches installed TOML protocol recipes and recent persisted runs for Chat display.
pub fn spawn_load_protocols_view(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let (protocols, runs) = match send_ipc_request(&DaemonRequest::ListProtocols {
            runs_limit: Some(12),
        })
        .await
        {
            Ok(DaemonResponse::ProtocolsList { protocols, runs }) => (protocols, runs),
            _ => (omafind_core::protocols::load_all_protocols(), Vec::new()),
        };
        let mut raw_tomls = std::collections::HashMap::new();
        for p in &protocols {
            if !p.file_path.is_empty() {
                if let Ok(raw) = std::fs::read_to_string(&p.file_path) {
                    raw_tomls.insert(p.file_path.clone(), raw);
                }
            }
        }
        let _ = tx.send(WorkerEvent::ProtocolsLoaded {
            protocols,
            runs,
            raw_tomls,
        });
    });
}

/// Fetches consolidated episodic memory facts for the `/memory` split-pane inspector.
pub fn spawn_load_memory_facts(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let facts = match send_ipc_request(&DaemonRequest::ListMemoryFacts { limit: Some(200) })
            .await
        {
            Ok(DaemonResponse::MemoryFacts { facts }) => facts,
            Err(e) if e.starts_with("Daemon offline") => {
                tokio::task::spawn_blocking(|| {
                    omafind_core::db::IndexDb::open(&omafind_core::paths::db_path())
                        .and_then(|db| db.list_memory_facts(200))
                        .unwrap_or_default()
                })
                .await
                .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let _ = tx.send(WorkerEvent::MemoryFactsLoaded { facts });
    });
}

/// Triggers an on-demand episodic memory consolidation pass and refreshes `/memory`.
pub fn spawn_consolidate_memory(tx: mpsc::UnboundedSender<WorkerEvent>, full_rescan: bool) {
    tokio::spawn(async move {
        let summary = match send_ipc_request(&DaemonRequest::ConsolidateMemory { full_rescan }).await
        {
            Ok(DaemonResponse::MemoryConsolidated(stats)) => format!(
                "Consolidated {} facts ({} total) from {} msgs, {} docs, {} chats.",
                stats.facts_upserted,
                stats.total_facts,
                stats.messages_scanned,
                stats.docs_scanned,
                stats.threads_scanned
            ),
            Ok(DaemonResponse::Error { message }) => {
                format!("Memory consolidation failed: {message}")
            }
            Err(e) => format!("Memory consolidation failed: {e}"),
            _ => "Memory consolidation finished.".into(),
        };
        let _ = tx.send(WorkerEvent::MemoryConsolidated { summary });
        spawn_load_memory_facts(tx);
    });
}

/// Captures a live Hyprland desktop state snapshot off the UI thread for `/desktop`.
pub fn spawn_load_desktop_state(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let result = tokio::task::spawn_blocking(omafind_core::desktop_aci::capture_desktop_state)
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r);
        let _ = tx.send(WorkerEvent::DesktopStateLoaded { result });
    });
}

/// Focuses a Hyprland window by address from `/desktop` and reports status cleanly.
pub fn spawn_focus_desktop_window(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    address: String,
    label: String,
) {
    tokio::spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            omafind_core::desktop_aci::focus_window(&address)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        match res {
            Ok(_) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Focused {label}")));
                spawn_load_desktop_state(tx);
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Focus failed: {e}")));
            }
        }
    });
}

/// Toggles floating state on a Hyprland window from `/desktop` and refreshes snapshot.
pub fn spawn_toggle_desktop_float(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    address: String,
    label: String,
) {
    tokio::spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            omafind_core::desktop_aci::toggle_window_floating(&address)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        match res {
            Ok(_) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Toggled floating on {label}")));
                spawn_load_desktop_state(tx);
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Float toggle failed: {e}")));
            }
        }
    });
}

/// Moves a Hyprland window to the target workspace from `/desktop` and refreshes snapshot.
pub fn spawn_move_desktop_window(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    address: String,
    workspace_id: i32,
    label: String,
) {
    tokio::spawn(async move {
        let res = tokio::task::spawn_blocking(move || {
            omafind_core::desktop_aci::move_window_to_workspace(&address, workspace_id, false)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        match res {
            Ok(_) => {
                let _ = tx.send(WorkerEvent::Banner(format!(
                    "Pulled {label} to workspace {workspace_id}"
                )));
                spawn_load_desktop_state(tx);
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Move failed: {e}")));
            }
        }
    });
}

/// Loads the grounded proactive Daily Brief off the UI thread for `/brief`.
pub fn spawn_load_daily_brief(tx: mpsc::UnboundedSender<WorkerEvent>, horizon_days: u32) {
    tokio::spawn(async move {
        let brief = match send_ipc_request(&DaemonRequest::DailyBrief {
            horizon_days,
            allow_private: true,
        })
        .await
        {
            Ok(DaemonResponse::DailyBrief(b)) => b,
            _ => {
                let own = omafind_core::config::load_or_init_config()
                    .map(|c| c.connectors.own_emails_csv())
                    .unwrap_or_default();
                omafind_core::db::IndexDb::open(&omafind_core::paths::db_path())
                    .and_then(|db| db.generate_daily_brief(&own, horizon_days, true))
                    .unwrap_or_default()
            }
        };
        let _ = tx.send(WorkerEvent::DailyBriefLoaded { brief });
    });
}

pub fn spawn_list_protocols(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        let (protocols, runs) = match send_ipc_request(&DaemonRequest::ListProtocols {
            runs_limit: Some(8),
        })
        .await
        {
            Ok(DaemonResponse::ProtocolsList { protocols, runs }) => (protocols, runs),
            _ => (omafind_core::protocols::load_all_protocols(), Vec::new()),
        };
        let mut body = String::new();
        if protocols.is_empty() {
            body.push_str(&format!(
                "No protocol recipes installed in `{}`.\n\nCreate one with `omafind protocol new <name>`.",
                omafind_core::paths::protocols_dir().display()
            ));
        } else {
            for p in &protocols {
                let trigs = if p.triggers.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", p.triggers.join(", "))
                };
                body.push_str(&format!(
                    "- **`/p {}`**{} — {} ({} steps)\n",
                    p.name,
                    trigs,
                    p.description,
                    p.steps.len()
                ));
            }
            body.push_str("\nRun with `/p <name> [note]`, `/p --dry-run <name>`, or `implement protocol <name>`.");
        }
        if !runs.is_empty() {
            body.push_str("\n\n**Recent Runs:**\n");
            for r in runs.iter().take(5) {
                let ts = omafind_core::util::format_unix_local(r.updated_at);
                let code = r
                    .challenge_code
                    .as_deref()
                    .map(|c| format!(" · `/ok {c}`"))
                    .unwrap_or_default();
                body.push_str(&format!(
                    "- `{ts}` · **{}** · `{}`{code}\n",
                    r.protocol_name, r.status
                ));
            }
        }
        let _ = tx.send(WorkerEvent::SystemNote {
            title: format!("Protocols ({})", protocols.len()),
            body: body.trim().to_string(),
        });
    });
}

/// Runs (or dry-runs) a named TOML protocol via `omafind-d` and displays its trace & outcome in Chat.
pub fn spawn_run_protocol(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    name: String,
    note: Option<String>,
    dry_run: bool,
) {
    tokio::spawn(async move {
        let mode_lbl = if dry_run { " (dry-run)" } else { "" };
        let _ = tx.send(WorkerEvent::Banner(format!(
            "Running protocol `{name}`{mode_lbl}…"
        )));
        match send_ipc_request(&DaemonRequest::RunProtocol {
            name: name.clone(),
            note,
            dry_run,
        })
        .await
        {
            Ok(DaemonResponse::ProtocolRunOutcome { run }) => {
                let mut body = String::new();
                for step in &run.trace_steps {
                    body.push_str(&format!("- {step}\n"));
                }
                if !run.summary.trim().is_empty() {
                    body.push('\n');
                    body.push_str(run.summary.trim());
                }
                if run.draft_id.is_some() && !dry_run {
                    body.push_str("\n\nTip: open `/drafts` to inspect, edit in `$EDITOR`, or send.");
                }
                let _ = tx.send(WorkerEvent::SystemNote {
                    title: format!("Protocol `{}` · {}", run.protocol_name, run.status),
                    body: body.trim().to_string(),
                });
                spawn_status_refresh(tx);
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::SystemNote {
                    title: format!("Protocol `{name}` · error"),
                    body: message,
                });
            }
            _ => {}
        }
    });
}

/// Resumes a failed protocol run (latest failed when `run_id` is `None`) from its failed step.
pub fn spawn_resume_protocol(tx: mpsc::UnboundedSender<WorkerEvent>, run_id: Option<String>) {
    tokio::spawn(async move {
        let target = run_id.clone().unwrap_or_else(|| "latest failed run".into());
        let _ = tx.send(WorkerEvent::Banner(format!("Resuming protocol `{target}`…")));
        match send_ipc_request(&DaemonRequest::ResumeProtocol { run_id }).await {
            Ok(DaemonResponse::ProtocolRunOutcome { run }) => {
                let mut body = String::new();
                for step in &run.trace_steps {
                    body.push_str(&format!("- {step}\n"));
                }
                if !run.summary.trim().is_empty() {
                    body.push('\n');
                    body.push_str(run.summary.trim());
                }
                if run.draft_id.is_some() {
                    body.push_str("\n\nTip: open `/drafts` to inspect, edit in `$EDITOR`, or send.");
                }
                let _ = tx.send(WorkerEvent::SystemNote {
                    title: format!("Protocol `{}` · {}", run.protocol_name, run.status),
                    body: body.trim().to_string(),
                });
                spawn_status_refresh(tx);
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::SystemNote {
                    title: format!("Protocol resume `{target}` · error"),
                    body: message,
                });
            }
            _ => {}
        }
    });
}

fn normalize_subject(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Re-links message sources saved before sources carried thread IDs (older chats) to their
/// actual threads using a connector- and sender-scoped lookup on the exact subject/chat name,
/// preferring an exact title match over the top-ranked hit.
pub fn spawn_resolve_sources(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    chat_id: String,
    turn_idx: usize,
    open_idx: usize,
    sources: Vec<omafind_core::sources::SourceRef>,
) -> tokio::task::JoinHandle<()> {
    use omafind_core::sources::SourceKind;
    tokio::spawn(async move {
        let mut resolved = Vec::new();
        for (i, src) in sources.iter().enumerate() {
            if src.is_actionable() || !src.kind.is_message() || src.title.trim().is_empty() {
                continue;
            }
            let is_wa = src.kind == SourceKind::Wa;
            let conn = if is_wa { "whatsapp" } else { "email" }.to_string();
            let req = DaemonRequest::SearchMessages {
                query: src.title.clone(),
                connector: Some(conn.clone()),
                sender: (!src.subtitle.trim().is_empty()).then(|| src.subtitle.clone()),
                since_ts: None,
                archived: None,
                allow_private: true,
                limit: 8,
                prefer_recent: false,
            };
            let mut hits = match send_ipc_request(&req).await {
                Ok(DaemonResponse::MessageResults { hits }) => hits,
                _ => Vec::new(),
            };
            // Retry without the sender filter if a display name changed or missed FTS.
            if hits.is_empty() && !src.subtitle.trim().is_empty() {
                let retry = DaemonRequest::SearchMessages {
                    query: src.title.clone(),
                    connector: Some(conn),
                    sender: None,
                    since_ts: None,
                    archived: None,
                    allow_private: true,
                    limit: 8,
                    prefer_recent: false,
                };
                if let Ok(DaemonResponse::MessageResults { hits: h }) = send_ipc_request(&retry).await {
                    hits = h;
                }
            }
            let want = normalize_subject(&src.title);
            let exact = hits.iter().find(|h| {
                let label = if is_wa { &h.chat_or_folder } else { &h.subject };
                normalize_subject(label) == want
            });
            if let Some(hit) = exact.or_else(|| hits.first()) {
                if !hit.thread_id.is_empty() {
                    resolved.push((i, hit.thread_id.clone()));
                }
            }
        }
        let _ = tx.send(WorkerEvent::SourcesResolved {
            chat_id,
            turn_idx,
            open_idx,
            resolved,
        });
    })
}

pub fn spawn_mail_digest(tx: mpsc::UnboundedSender<WorkerEvent>, since_days: u32) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailDigest {
            since_days,
            limit: 6,
        })
        .await
        {
            Ok(DaemonResponse::MailDigest(digest)) => {
                let _ = tx.send(WorkerEvent::MailDigestLoaded { digest });
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Digest failed: {message}")));
            }
            _ => {
                let _ = tx.send(WorkerEvent::Banner("Unexpected daemon response.".into()));
            }
        }
    });
}

pub fn spawn_prune_promo_emails(tx: mpsc::UnboundedSender<WorkerEvent>, older_than_days: u32) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailPrunePromo {
            sender_filter: None,
            older_than_days: Some(older_than_days),
            include_automated: false,
            dry_run: false,
        })
        .await
        {
            Ok(DaemonResponse::MailPruned(res)) => {
                let _ = tx.send(WorkerEvent::Banner(format!(
                    "Pruned {} local promo email(s) (>{}d; remote IMAP untouched).",
                    res.deleted, older_than_days
                )));
                spawn_status_refresh(tx);
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Prune failed: {message}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_feedback(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    target: String,
    positive: bool,
    forced_category: &'static str,
) {
    tokio::spawn(async move {
        let reason = if positive { "tui_boost" } else { "tui_mute" };
        match send_ipc_request(&DaemonRequest::MailFeedback {
            target: target.clone(),
            positive,
            delta: 10.0,
            forced_category: Some(forced_category.to_string()),
            reason: reason.to_string(),
        })
        .await
        {
            Ok(DaemonResponse::MailAffinity(rec)) => {
                let verb = if positive { "VIP boosted" } else { "Muted" };
                let _ = tx.send(WorkerEvent::MailFeedbackDone {
                    message: format!(
                        "Learned: {verb} {} -> {} (score {:+.1})",
                        rec.target_key, rec.forced_category, rec.affinity_score
                    ),
                    refresh_mail: true,
                });
                spawn_status_refresh(tx);
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Feedback failed: {message}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_move_category(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    message_id: String,
    category: &'static str,
    apply_to_sender: bool,
) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailMoveCategory {
            message_id,
            category: category.to_string(),
            apply_to_sender,
        })
        .await
        {
            Ok(DaemonResponse::MailCategoryMoved {
                category: moved,
                updated_count,
            }) => {
                let _ = tx.send(WorkerEvent::MailFeedbackDone {
                    message: format!(
                        "Moved to {moved} ({updated_count} email(s) updated · Ctrl+Z to undo)"
                    ),
                    refresh_mail: true,
                });
                spawn_status_refresh(tx);
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Move failed: {message}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_undo(tx: mpsc::UnboundedSender<WorkerEvent>) {
    tokio::spawn(async move {
        match send_ipc_request(&DaemonRequest::MailUndoFeedback).await {
            Ok(DaemonResponse::MailUndone(res)) => {
                let _ = tx.send(WorkerEvent::MailFeedbackDone {
                    message: res.summary,
                    refresh_mail: res.undone,
                });
                if res.undone {
                    spawn_status_refresh(tx);
                }
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => {
                let _ = tx.send(WorkerEvent::Banner(format!("Undo failed: {message}")));
            }
            _ => {}
        }
    });
}

pub fn spawn_mail_implicit_signal(
    message_id: String,
    kind: &'static str,
    skipped_above_ids: Vec<String>,
) {
    tokio::spawn(async move {
        let _ = send_ipc_request(&DaemonRequest::MailImplicitSignal {
            message_id,
            kind: kind.to_string(),
            skipped_above_ids,
        })
        .await;
    });
}

/// Event-driven Omarchy theme + Hyprland rounding watcher (zero idle polling):
/// - Watches Omarchy's theme state directories via OS inotify (`notify`) so `omarchy theme set`
///   and symlink swaps repaint immediately, including while stashed in `special:omafind_stash`.
/// - Listens to Hyprland's `.socket2.sock` for `configreloaded>>` so `decoration:rounding`
///   and theme reloads take effect live without restarting `omafind`.
pub fn spawn_omarchy_theme_watcher(
    tx: mpsc::UnboundedSender<WorkerEvent>,
    initial: crate::theme::ThemePalette,
) {
    let (poke_tx, mut poke_rx) = mpsc::unbounded_channel::<()>();

    // 1. Hyprland event socket (`configreloaded>>`).
    if let (Ok(sig), Ok(xdg_rt)) = (
        std::env::var("HYPRLAND_INSTANCE_SIGNATURE"),
        std::env::var("XDG_RUNTIME_DIR"),
    ) {
        if !sig.is_empty() && !xdg_rt.is_empty() {
            let sock_path = std::path::PathBuf::from(xdg_rt)
                .join("hypr")
                .join(sig)
                .join(".socket2.sock");
            let hypr_poke = poke_tx.clone();
            let hypr_tx_check = tx.clone();
            tokio::spawn(async move {
                use tokio::io::{AsyncBufReadExt, BufReader};
                loop {
                    if hypr_tx_check.is_closed() {
                        break;
                    }
                    match tokio::net::UnixStream::connect(&sock_path).await {
                        Ok(stream) => {
                            let mut reader = BufReader::new(stream);
                            let mut line = String::new();
                            while !hypr_tx_check.is_closed() {
                                line.clear();
                                match reader.read_line(&mut line).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {
                                        if line.starts_with("configreloaded>>") {
                                            let _ = hypr_poke.send(());
                                        }
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            // Hyprland socket temporarily unavailable or non-Hyprland session;
                            // exit silently rather than spinning.
                            break;
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                }
            });
        }
    }

    // 2. Filesystem event watcher (`notify`) over Omarchy theme directories + debounced reloader.
    tokio::spawn(async move {
        use notify::{RecursiveMode, Watcher};

        let fs_poke = poke_tx.clone();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if res.is_ok() {
                let _ = fs_poke.send(());
            }
        })
        .ok();

        let mut watched: std::collections::HashSet<std::path::PathBuf> =
            std::collections::HashSet::new();
        let sync_watches = |watcher: &mut Option<notify::RecommendedWatcher>,
                            watched: &mut std::collections::HashSet<std::path::PathBuf>| {
            if let Some(ref mut w) = watcher {
                for dir in crate::theme::ThemePalette::watch_directories() {
                    if watched.insert(dir.clone()) {
                        let _ = w.watch(&dir, RecursiveMode::NonRecursive);
                    }
                }
            }
        };
        sync_watches(&mut watcher, &mut watched);

        let mut current = initial;
        while poke_rx.recv().await.is_some() {
            if tx.is_closed() {
                break;
            }
            // Coalesce rapid symlink + file-write bursts from `omarchy theme set`.
            tokio::time::sleep(std::time::Duration::from_millis(45)).await;
            while poke_rx.try_recv().is_ok() {}
            sync_watches(&mut watcher, &mut watched);
            if let Ok(next) = tokio::task::spawn_blocking(crate::theme::ThemePalette::load_live).await
            {
                if next != current {
                    current = next;
                    if tx.send(WorkerEvent::ThemeUpdated(next)).is_err() {
                        break;
                    }
                }
            }
        }
    });
}
