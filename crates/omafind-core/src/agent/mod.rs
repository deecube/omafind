//! Modular, privacy-routed agentic search and synthesis harness (`omafind-core`).
//!
//! Coordinates multi-turn dialogue resolution, zero-LLM fast paths, zero-PII blind cloud DAG
//! planning, and a unified bounded ReAct harness with parallel tool batching, canonical turn
//! memoization, context-window compaction, and grounded streaming synthesis.

mod context;
mod dag;
mod drafts;
mod memory;
mod react;
mod tools;
mod types;

pub use memory::{ConversationMemory, FollowupResolution};
pub use types::{
    ipc_call_resilient, AgentEvent, AgentTurnOptions, AgentTurnOutcome, PersistedChatThread,
    PersistedChatTurn, PlanSnapshot, PlanStepStatus, PlanStepView, SourceRef, ToolStep,
};

use crate::ai::{
    build_chat_messages, build_user_context_prompt, build_web_deidentify_clues,
    classify_privacy_route, extract_direct_self_note_spec, extract_inline_draft,
    filter_context_for_query, mentions_personal_data, prefers_local_only,
    query_explicitly_requests_whatsapp, query_targets_whatsapp_self_chat, query_wants_images,
    resolve_reply_target_grounded, search_tavily, strip_inline_draft, try_zero_llm_lookup,
    wants_email_draft, PrivacyRoute, ReplyTarget, WebSource,
};
use crate::config::{OmafindConfig, PlannerMode};
use crate::db::{ArtifactHit, DocumentHit, DraftRecord, MessageHit};
use crate::dialogue::{resolve_dialogue_turn, DialogueMode};
use crate::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use crate::ollama::{OllamaClient, OllamaHealth};
use crate::planner::{
    execution_plan_from_local_query_plan, plan_query_local, should_plan_on_recall_miss,
    should_plan_upfront, ExecutionPlan, PlanIntent,
};
use crate::policy::Sensitivity;
use crate::redact::{redact_secrets, wrap_untrusted};
use crate::util::{format_unix_local, unix_secs};
use crate::vault::AiCredentials;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use context::{extract_in_document_topic_query, hydrate_document_via_ipc, ContextBudget};
pub use dag::interleave_web_buckets;
use dag::execute_plan_dag;
use drafts::{
    collect_verified_recipients, generate_grounded_email_draft, generate_grounded_whatsapp_draft,
};
use memory::hydrate_thread_into_hit;
use react::{run_react_loop, stream_react_synthesis, ReactBackend, ReactConfig};
use tools::{
    detect_mail_triage_fastpath, run_mail_triage_query, tool_schemas, ToolExecCtx,
};
use types::{append_message_sources, format_local_sources, truncate_chars, AGENT_SYSTEM_PROMPT};

/// Audits an assistant answer for phantom bracketed source citations (`[D#]`, `[M#]`, `[W#]`) that
/// do not correspond to any retrieved local or web source. Returns the deduplicated list of phantom
/// citation IDs (empty when all citations are grounded).
pub fn audit_grounded_citations(
    answer: &str,
    local_sources: &[SourceRef],
    web_sources: &[WebSource],
) -> Vec<String> {
    let mut valid: HashSet<String> = local_sources.iter().map(|s| s.cite.clone()).collect();
    for idx in 0..web_sources.len() {
        valid.insert(format!("W{}", idx + 1));
    }
    let bytes = answer.as_bytes();
    let mut phantom = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 3 < bytes.len() {
            let prefix = bytes[i + 1];
            if matches!(prefix, b'D' | b'M' | b'W') {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 2 && j < bytes.len() && bytes[j] == b']' {
                    let cite = &answer[i + 1..j];
                    if !valid.contains(cite) && !phantom.iter().any(|p| p == cite) {
                        phantom.push(cite.to_string());
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    phantom
}

/// Extracts existing local image file paths explicitly referenced in the user's raw query.
pub fn extract_explicit_image_paths(raw_query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = raw_query.chars().peekable();
    let mut tokens = Vec::new();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '"' || ch == '\'' {
            let q = ch;
            chars.next();
            let mut cur = String::new();
            for c in chars.by_ref() {
                if c == q {
                    break;
                }
                cur.push(c);
            }
            if !cur.is_empty() {
                tokens.push(cur);
            }
        } else {
            let mut cur = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                cur.push(c);
                chars.next();
            }
            tokens.push(cur);
        }
    }
    for tok in tokens {
        let trimmed =
            tok.trim_matches(|c: char| matches!(c, '`' | ',' | ';' | ')' | '(' | '?' | '!'));
        if !(trimmed.starts_with('/') || trimmed.starts_with("~/")) {
            continue;
        }
        let expanded = crate::paths::expand_home(trimmed);
        if expanded.is_file() && crate::extract::is_image_file(&expanded) {
            let canon = std::fs::canonicalize(&expanded)
                .unwrap_or(expanded)
                .to_string_lossy()
                .into_owned();
            if !out.contains(&canon) {
                out.push(canon);
                if out.len() >= 3 {
                    break;
                }
            }
        }
    }
    out
}

fn collect_local_image_paths(docs: &[DocumentHit], explicit_imgs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for p in explicit_imgs {
        if !out.contains(p) {
            out.push(p.clone());
        }
    }
    for d in docs {
        let is_img = d.source_type == "image"
            || crate::extract::is_image_file(std::path::Path::new(&d.path));
        if is_img && !out.contains(&d.path) {
            out.push(d.path.clone());
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

fn emit_attached_images<F>(on_event: &mut F, local_images: &[String], web_images: &[String])
where
    F: FnMut(AgentEvent),
{
    if !local_images.is_empty() || !web_images.is_empty() {
        on_event(AgentEvent::ImagesAttached {
            local_images: local_images.to_vec(),
            web_images: web_images.to_vec(),
        });
    }
}

fn build_ui_image_note(local_img_count: usize, web_img_count: usize) -> Option<String> {
    if local_img_count == 0 && web_img_count == 0 {
        return None;
    }
    let origin_note = match (local_img_count > 0, web_img_count > 0) {
        (true, true) => format!(
            "{local_img_count} local image(s) and {web_img_count} web image(s) are already displayed visually above your text"
        ),
        (true, false) => format!(
            "{local_img_count} local image(s) are already displayed visually above your text"
        ),
        (false, true) => format!(
            "{web_img_count} web image(s) are already displayed visually above your text (0 local files matched — do NOT mention local files)"
        ),
        (false, false) => return None,
    };
    Some(format!(
        "\n\n[UI Display Note: {origin_note}. Clickable source links live in the collapsible Sources drawer below. Do NOT paste raw http/https URLs or markdown links, and do NOT claim you cannot display images. Write a crisp 2-4 line caption summarizing what is shown.]"
    ))
}

fn build_react_seed_messages(
    system_note: Option<String>,
    scoped_history: &[(String, String)],
    user_prompt: String,
    include_memory_turns: bool,
) -> Vec<Value> {
    let mem_suffix = system_note
        .map(|n| format!("\n{n}"))
        .unwrap_or_default();
    let mut msgs = vec![json!({
        "role": "system",
        "content": format!(
            "{AGENT_SYSTEM_PROMPT}\nCurrent local date/time: {}{mem_suffix}",
            format_unix_local(unix_secs())
        )
    })];
    if include_memory_turns {
        for (q, a) in scoped_history.iter().rev().take(3).rev() {
            msgs.push(json!({ "role": "user", "content": truncate_chars(q, 320) }));
            msgs.push(json!({ "role": "assistant", "content": truncate_chars(a, 480) }));
        }
    }
    msgs.push(json!({ "role": "user", "content": user_prompt }));
    msgs
}

/// Runs one full privacy-routed, hardware-conscious agent turn with live trace & token callbacks.
pub async fn run_agent_turn<F>(
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    opts: AgentTurnOptions,
    memory: ConversationMemory,
    on_event: F,
) -> Result<AgentTurnOutcome, String>
where
    F: FnMut(AgentEvent) + Send,
{
    let q_for_learn = opts.query.clone();
    let res = run_agent_turn_inner(cfg, ai_creds, opts, memory, on_event).await;
    if let Ok(ref outcome) = res {
        if !outcome.local_sources.is_empty() && outcome.route_label != "digest" {
            let mail_senders: Vec<String> = outcome
                .local_sources
                .iter()
                .filter(|s| s.kind == crate::sources::SourceKind::Mail && !s.subtitle.is_empty())
                .map(|s| s.subtitle.clone())
                .collect();
            let topic_text = q_for_learn;
            if !topic_text.trim().is_empty() || !mail_senders.is_empty() {
                tokio::spawn(async move {
                    let _ = send_ipc_request(&DaemonRequest::MailLearnEngagement {
                        topic_text,
                        senders: mail_senders,
                        weight: 0.75,
                        reason: "ask_query".into(),
                    })
                    .await;
                });
            }
        }
    }
    res
}

async fn hydrate_pinned_document<F>(
    pinned_path: &str,
    raw_query: &str,
    decision_keywords: &str,
    fallback_sens: Sensitivity,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> (Vec<DocumentHit>, Sensitivity, bool)
where
    F: FnMut(AgentEvent) + Send,
{
    let doc_base = std::path::Path::new(pinned_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(pinned_path)
        .to_string();
    let topic_q = if !decision_keywords.is_empty() {
        decision_keywords.to_string()
    } else {
        extract_in_document_topic_query(raw_query, pinned_path)
    };
    let mut target_start_line: usize = 1;
    let mut scoped_hits: Vec<DocumentHit> = Vec::new();

    if !topic_q.is_empty() {
        let sid = *next_tool_id;
        *next_tool_id += 1;
        let st0 = Instant::now();
        on_event(AgentEvent::ToolStarted {
            id: sid,
            tool: "search_documents".into(),
            arg: truncate_chars(&format!("{topic_q} ({doc_base})"), 48),
        });
        if let Ok(DaemonResponse::SearchResults { hits }) =
            ipc_call_resilient(&DaemonRequest::SearchDocuments {
                query: topic_q,
                path_prefix: Some(pinned_path.to_string()),
                file_types: None,
                allow_private: true,
                limit: 4,
            })
            .await
        {
            if let Some(first) = hits.first() {
                target_start_line = if first.score >= 12.0 {
                    first.start_line.max(1)
                } else {
                    first.start_line.saturating_sub(4).max(1)
                };
            }
            let cnt = hits.len();
            scoped_hits = hits;
            on_event(AgentEvent::ToolFinished {
                id: sid,
                summary: format!("{cnt} section(s)"),
                elapsed_ms: st0.elapsed().as_millis() as u64,
                ok: true,
            });
        } else {
            on_event(AgentEvent::ToolFinished {
                id: sid,
                summary: "full read".into(),
                elapsed_ms: st0.elapsed().as_millis() as u64,
                ok: true,
            });
        }
    }

    let rid = *next_tool_id;
    *next_tool_id += 1;
    let rt0 = Instant::now();
    on_event(AgentEvent::ToolStarted {
        id: rid,
        tool: "read_document".into(),
        arg: truncate_chars(&doc_base, 48),
    });
    if let Some(hydrated) =
        hydrate_document_via_ipc(pinned_path, Some(target_start_line), 3400, true).await
    {
        let summary = format!("L{}-{}", hydrated.start_line, hydrated.end_line);
        on_event(AgentEvent::ToolFinished {
            id: rid,
            summary,
            elapsed_ms: rt0.elapsed().as_millis() as u64,
            ok: true,
        });
        let sens = Sensitivity::from_str_loose(&hydrated.sensitivity);
        let mut merged = vec![hydrated];
        for h in scoped_hits {
            if h.start_line != merged[0].start_line {
                merged.push(h);
            }
        }
        (merged, sens, true)
    } else {
        on_event(AgentEvent::ToolFinished {
            id: rid,
            summary: "unavailable".into(),
            elapsed_ms: rt0.elapsed().as_millis() as u64,
            ok: false,
        });
        (scoped_hits, fallback_sens, false)
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_unified_local_recall<F>(
    raw_query: &str,
    effective_query: &str,
    pinned_thread_id: Option<&str>,
    cfg: &OmafindConfig,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> Result<
    (
        Vec<DocumentHit>,
        Vec<MessageHit>,
        Vec<ArtifactHit>,
        Sensitivity,
        Option<OllamaHealth>,
    ),
    String,
>
where
    F: FnMut(AgentEvent) + Send,
{
    let recall_id = *next_tool_id;
    *next_tool_id += 1;
    let recall_t0 = Instant::now();
    on_event(AgentEvent::ToolStarted {
        id: recall_id,
        tool: "search_local".into(),
        arg: truncate_chars(effective_query, 48),
    });

    let unified_resp = ipc_call_resilient(&DaemonRequest::UnifiedQuery {
        query: effective_query.to_string(),
        limit: 8,
    })
    .await;

    let (raw_docs, raw_messages, raw_artifacts, ollama_health) = match unified_resp {
        Ok(DaemonResponse::UnifiedResults(u)) => {
            let summary = format!("{} msg · {} doc", u.messages.len(), u.docs.len());
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary,
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: true,
            });
            (u.docs, u.messages, u.artifacts, Some(u.ollama))
        }
        Ok(DaemonResponse::Error { message }) => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: message.clone(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err(format!("Local index error: {message}"));
        }
        Err(err) => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: err.clone(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err(format!(
                "{err}\nCheck daemon: systemctl --user status omafind-d.service"
            ));
        }
        _ => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: "unexpected IPC response".into(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err("Daemon returned an unexpected IPC response.".into());
        }
    };

    let (mut docs, mut messages, artifacts, mut max_sens) =
        filter_context_for_query(effective_query, raw_docs, raw_messages, raw_artifacts);

    let mut pinned_hydrated_tid: Option<String> = None;
    if let Some(pinned_tid) = pinned_thread_id {
        if messages.first().map(|m| m.thread_id.as_str()) != Some(pinned_tid) {
            if let Ok(DaemonResponse::ThreadMessages {
                messages: thread, ..
            }) = ipc_call_resilient(&DaemonRequest::GetThread {
                thread_id: pinned_tid.to_string(),
                allow_private: true,
                max_messages: 4,
            })
            .await
            {
                if let Some(latest) = thread.last() {
                    let mut pinned_hit = MessageHit {
                        id: latest.id.clone(),
                        connector: latest.connector.clone(),
                        chat_or_folder: latest.chat_or_folder.clone(),
                        thread_id: pinned_tid.to_string(),
                        sender: latest.sender.clone(),
                        subject: latest.subject.clone(),
                        sent_at: latest.sent_at,
                        sensitivity: latest.sensitivity.clone(),
                        snippet: latest.body_text.clone(),
                        attachments: latest.attachments.clone(),
                        score: 100.0,
                        archived: latest.archived,
                        mail_category: String::new(),
                    };
                    hydrate_thread_into_hit(
                        &mut pinned_hit,
                        &thread,
                        &cfg.connectors.own_emails_csv(),
                    );
                    max_sens =
                        max_sens.max(Sensitivity::from_str_loose(&pinned_hit.sensitivity));
                    messages.retain(|existing| existing.thread_id != pinned_tid);
                    messages.insert(0, pinned_hit);
                    pinned_hydrated_tid = Some(pinned_tid.to_string());
                }
            }
        }
    }

    if let Some(m1) = messages.first_mut() {
        if pinned_hydrated_tid.as_deref() != Some(m1.thread_id.as_str()) {
            let tid = *next_tool_id;
            *next_tool_id += 1;
            let t0 = Instant::now();
            let label = if m1.subject.trim().is_empty() {
                m1.chat_or_folder.clone()
            } else {
                m1.subject.clone()
            };
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "get_thread".into(),
                arg: truncate_chars(&label, 44),
            });
            if let Ok(DaemonResponse::ThreadMessages {
                messages: thread, ..
            }) = ipc_call_resilient(&DaemonRequest::GetThread {
                thread_id: m1.thread_id.clone(),
                allow_private: true,
                max_messages: 4,
            })
            .await
            {
                hydrate_thread_into_hit(m1, &thread, &cfg.connectors.own_emails_csv());
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: format!("{} msg hydrated", thread.len()),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    ok: true,
                });
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "snippet used".into(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    ok: true,
                });
            }
        }
    }

    let mut explicit_imgs = extract_explicit_image_paths(raw_query);
    for msg in &messages {
        for att in &msg.attachments {
            let p = std::path::Path::new(att);
            if p.is_file()
                && crate::extract::is_image_file(p)
                && !explicit_imgs.contains(att)
                && explicit_imgs.len() < 3
            {
                explicit_imgs.push(att.clone());
            }
        }
    }
    for img_path in explicit_imgs.iter().rev() {
        if !docs.iter().any(|d| d.path == *img_path) {
            if let Some(hit) = hydrate_document_via_ipc(img_path, Some(1), 3200, true).await {
                max_sens = max_sens.max(Sensitivity::from_str_loose(&hit.sensitivity));
                docs.insert(0, hit);
            } else if let Ok(Some(ex)) =
                crate::extract::extract_document_text(std::path::Path::new(img_path), 25)
            {
                docs.insert(
                    0,
                    DocumentHit {
                        path: img_path.clone(),
                        title: ex.title,
                        source_type: ex.source_type.to_string(),
                        sensitivity: Sensitivity::PrivateLocal.as_str().to_string(),
                        start_line: 1,
                        end_line: ex.text.lines().count().max(1),
                        snippet: truncate_chars(&ex.text, 2700),
                        score: 100.0,
                    },
                );
                max_sens = max_sens.max(Sensitivity::PrivateLocal);
            }
        }
    }

    if wants_email_draft(effective_query) {
        if let ReplyTarget::EmailReply { index_1based, .. } = resolve_reply_target_grounded(
            effective_query,
            &messages,
            cfg.connectors.whatsapp.can_send(),
            Some(&cfg.connectors.own_emails_csv()),
        ) {
            if index_1based > 1 {
                if let Some(target_msg) = messages.get_mut(index_1based - 1) {
                    if let Ok(DaemonResponse::ThreadMessages {
                        messages: thread, ..
                    }) = ipc_call_resilient(&DaemonRequest::GetThread {
                        thread_id: target_msg.thread_id.clone(),
                        allow_private: true,
                        max_messages: 4,
                    })
                    .await
                    {
                        hydrate_thread_into_hit(
                            target_msg,
                            &thread,
                            &cfg.connectors.own_emails_csv(),
                        );
                    }
                }
            }
        }
    }

    Ok((docs, messages, artifacts, max_sens, ollama_health))
}

/// Resolves the user's verified WhatsApp `Me (Self)` self-chat hit from the local daemon index.
async fn resolve_whatsapp_self_chat_hit() -> Option<MessageHit> {
    if let Ok(DaemonResponse::MessageResults { hits }) =
        ipc_call_resilient(&DaemonRequest::SearchMessages {
            query: String::new(),
            connector: Some("whatsapp".into()),
            sender: Some("Me (Self)".into()),
            since_ts: None,
            archived: None,
            allow_private: true,
            limit: 5,
        })
        .await
    {
        return hits
            .into_iter()
            .find(|m| m.connector == "whatsapp" && m.chat_or_folder.eq_ignore_ascii_case("Me (Self)"));
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn run_cloud_react_path<F>(
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    opts: &AgentTurnOptions,
    effective_query: &str,
    route: PrivacyRoute,
    has_tavily: bool,
    wants_images: bool,
    is_continuous: bool,
    api_key: &str,
    explicit_image_paths: &[String],
    docs: &mut Vec<DocumentHit>,
    artifacts: &[ArtifactHit],
    local_sources: &mut Vec<SourceRef>,
    memory: &mut ConversationMemory,
    next_tool_id: &mut usize,
    start: Instant,
    on_event: &mut F,
) -> Result<AgentTurnOutcome, String>
where
    F: FnMut(AgentEvent) + Send,
{
    let model_label = format!("{}/{}", cfg.ai.provider, cfg.ai.model);
    let route_label = route.label().to_string();
    let mut web_sources: Vec<WebSource> = Vec::new();
    let mut web_images: Vec<String> = Vec::new();
    let mut executed_web_queries: HashSet<String> = HashSet::new();

    if opts.force_web && route == PrivacyRoute::Cloud && has_tavily && docs.is_empty() {
        let tid = *next_tool_id;
        *next_tool_id += 1;
        let t0 = Instant::now();
        let norm_q = redact_secrets(effective_query)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        on_event(AgentEvent::ToolStarted {
            id: tid,
            tool: "search_web".into(),
            arg: truncate_chars(effective_query, 48),
        });
        if let Ok(r) = search_tavily(
            ai_creds.tavily_api_key.as_deref().unwrap_or_default(),
            effective_query,
            cfg.ai.web_search_max_results,
            wants_images,
        )
        .await
        {
            if !norm_q.is_empty() {
                executed_web_queries.insert(norm_q);
            }
            let cnt = r.sources.len();
            web_sources = r.sources;
            web_images = r.images;
            on_event(AgentEvent::ToolFinished {
                id: tid,
                summary: format!("{cnt} web result(s)"),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ok: true,
            });
        } else {
            on_event(AgentEvent::ToolFinished {
                id: tid,
                summary: "web unavailable".into(),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                ok: false,
            });
        }
    }

    let tools = tool_schemas(false, has_tavily, false);
    let user_prompt = build_user_context_prompt(
        effective_query,
        docs,
        &[], // Never send private messages to cloud
        artifacts,
        &web_sources,
        opts.extra_context.as_deref(),
    );
    let include_turns = is_continuous
        && !memory.ever_touched_private
        && memory.active_sensitivity != Sensitivity::PrivateLocal;
    let mut raw_msgs = build_react_seed_messages(None, &memory.turns, user_prompt, include_turns);

    let backend = ReactBackend::OpenAi {
        cfg: &cfg.ai,
        api_key,
    };
    let mut direct_final: Option<String> = None;
    let mut used_tools = false;
    let mut schema_rejected = false;

    if !docs.is_empty() || opts.force_llm || !prefers_local_only(effective_query) {
        let mut exec_ctx = ToolExecCtx {
            cfg,
            creds: ai_creds,
            original_query: effective_query.to_string(),
            allow_private: false,
            allow_draft: false,
            wants_images,
            verified_recipients: Vec::new(),
            docs: docs.clone(),
            messages: Vec::new(),
            local_sources: local_sources.clone(),
            web_sources: web_sources.clone(),
            web_images: web_images.clone(),
            dedup_cache: HashMap::new(),
            executed_web_queries,
            created_draft: None,
            memory,
        };
        let react_out = run_react_loop(
            backend,
            &mut raw_msgs,
            &tools,
            ReactConfig {
                max_rounds: 4,
                budget: ContextBudget::cloud(),
            },
            &mut exec_ctx,
            next_tool_id,
            on_event,
        )
        .await?;

        *docs = exec_ctx.docs;
        *local_sources = exec_ctx.local_sources;
        web_sources = exec_ctx.web_sources;
        web_images = exec_ctx.web_images;
        direct_final = react_out.final_answer;
        used_tools = react_out.used_tools;
        schema_rejected = react_out.schema_rejected;
    }

    on_event(AgentEvent::RouteSelected {
        route_label: route_label.clone(),
        model_label: model_label.clone(),
        local_sources: local_sources.clone(),
        web_sources: web_sources.clone(),
    });
    let local_imgs = collect_local_image_paths(docs, explicit_image_paths);
    emit_attached_images(on_event, &local_imgs, &web_images);

    let full = if let Some(ans) = direct_final.filter(|s| !s.is_empty()) {
        on_event(AgentEvent::Token(ans.clone()));
        ans
    } else {
        let tools_hint = (!schema_rejected && used_tools).then_some(tools.as_slice());
        stream_react_synthesis(
            backend,
            &mut raw_msgs,
            ContextBudget::cloud(),
            tools_hint,
            on_event,
        )
        .await?
    };

    memory.record_turn(&opts.query, &full);
    Ok(AgentTurnOutcome {
        answer: full,
        route_label,
        model_label,
        local_sources: local_sources.clone(),
        web_sources,
        created_draft: None,
        memory: memory.clone(),
        elapsed_ms: start.elapsed().as_millis() as u64,
        context_continuous: is_continuous,
    })
}

async fn run_agent_turn_inner<F>(
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    opts: AgentTurnOptions,
    mut memory: ConversationMemory,
    mut on_event: F,
) -> Result<AgentTurnOutcome, String>
where
    F: FnMut(AgentEvent) + Send,
{
    let start = Instant::now();
    let mut next_tool_id = 1usize;

    // 1. Grammar-Constrained Multi-Turn Dialogue State & Focus Resolution.
    let dialogue_t0 = Instant::now();
    let dialogue_ollama = if cfg.ollama.enabled {
        OllamaClient::new(&cfg.ollama.url).ok()
    } else {
        None
    };
    let decision = resolve_dialogue_turn(
        &opts.query,
        &memory,
        opts.explicit_continue,
        dialogue_ollama
            .as_ref()
            .map(|client| (client, cfg.ollama.chat_model.as_str())),
    )
    .await;

    let effective_query = decision.effective_query;
    let was_coref_rewritten = decision.trace_note.is_some();
    if let Some(note) = decision.trace_note {
        let tid = next_tool_id;
        next_tool_id += 1;
        on_event(AgentEvent::ToolStarted {
            id: tid,
            tool: "resolve_context".into(),
            arg: truncate_chars(&opts.query, 44),
        });
        on_event(AgentEvent::ToolFinished {
            id: tid,
            summary: note,
            elapsed_ms: dialogue_t0.elapsed().as_millis() as u64,
            ok: true,
        });
    }

    if !opts.force_llm
        && !opts.force_plan
        && !opts.force_web
        && opts.extra_context.is_none()
        && decision.mode != DialogueMode::TransformPrevious
    {
        if let Some((triage_mode, since_days)) = detect_mail_triage_fastpath(&effective_query) {
            if let Ok((text, summary, hits)) =
                run_mail_triage_query(triage_mode, since_days, 6).await
            {
                let mut local_sources = Vec::new();
                append_message_sources(&mut local_sources, &hits);
                let route_label = PrivacyRoute::ZeroLlmLookup.label().to_string();
                let model_label = format!("mail triage ({summary})");
                on_event(AgentEvent::RouteSelected {
                    route_label: route_label.clone(),
                    model_label: model_label.clone(),
                    local_sources: local_sources.clone(),
                    web_sources: Vec::new(),
                });
                on_event(AgentEvent::Token(text.clone()));
                memory.active_sensitivity = Sensitivity::PrivateLocal;
                memory.ever_touched_private = true;
                memory.record_turn(&opts.query, &text);
                return Ok(AgentTurnOutcome {
                    answer: text,
                    route_label,
                    model_label,
                    local_sources,
                    web_sources: Vec::new(),
                    created_draft: None,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: false,
                });
            }
        }
    }

    // 1b. Tier-0 Direct WhatsApp Self-Note Fast Path (< 50ms, zero-LLM, zero-web, confirmed draft).
    //     Handles explicit literal self-notes like `"save this url as a note to self on whatsapp?https://..."`
    //     deterministically by resolving the verified `Me (Self)` JID and creating a confirmed draft.
    if !opts.force_llm && !opts.force_plan && !opts.force_web {
        if let Some(spec) = extract_direct_self_note_spec(&effective_query) {
            let route_label = "local · self-note".to_string();
            let model_label = "zero-LLM · Me (Self)".to_string();
            if !cfg.connectors.whatsapp.can_send() {
                let answer = format!(
                    "WhatsApp sending is currently **read-only** in omafind, so I didn't create a draft.\n\n\
                     Copy-ready note for **Me (Self)**:\n\n> {}\n\n\
                     Enable confirmed WhatsApp drafts with `read_only = false` under `[connectors.whatsapp]` in `~/.config/omafind/config.toml`.",
                    spec.body.replace('\n', "\n> ")
                );
                on_event(AgentEvent::RouteSelected {
                    route_label: route_label.clone(),
                    model_label: model_label.clone(),
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                });
                on_event(AgentEvent::Token(answer.clone()));
                memory.record_turn(&opts.query, &answer);
                return Ok(AgentTurnOutcome {
                    answer,
                    route_label,
                    model_label,
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                    created_draft: None,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: false,
                });
            }

            let tid = next_tool_id;
            next_tool_id += 1;
            let dt0 = Instant::now();
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "create_whatsapp_draft".into(),
                arg: "Me (Self)".into(),
            });

            let self_jid = resolve_whatsapp_self_chat_hit()
                .await
                .and_then(|m| {
                    let jid = m
                        .thread_id
                        .trim()
                        .strip_prefix("wa:")
                        .unwrap_or(m.thread_id.trim())
                        .to_string();
                    jid.contains('@').then_some(jid)
                });

            if let Some(jid) = self_jid {
                let final_body = crate::whatsapp_fmt::markdown_to_whatsapp(spec.body.trim());
                match ipc_call_resilient(&DaemonRequest::CreateDraft {
                    connector: "whatsapp".into(),
                    to: vec![jid],
                    cc: Vec::new(),
                    subject: "Me (Self)".into(),
                    body: final_body.clone(),
                    attachments: Vec::new(),
                    reply_to_message_id: None,
                })
                .await
                {
                    Ok(DaemonResponse::DraftCreated { draft }) => {
                        memory.last_draft_id = Some(draft.draft_id.clone());
                        memory.active_sensitivity =
                            memory.active_sensitivity.max(Sensitivity::PrivateLocal);
                        memory.ever_touched_private = true;
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: format!("wa draft {} -> Me (Self)", draft.draft_id),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: true,
                        });
                        on_event(AgentEvent::RouteSelected {
                            route_label: route_label.clone(),
                            model_label: model_label.clone(),
                            local_sources: Vec::new(),
                            web_sources: Vec::new(),
                        });
                        on_event(AgentEvent::DraftCreated(draft.clone()));
                        let answer = format!(
                            "Prepared a WhatsApp note to **Me (Self)**:\n\n> {}\n\n\
                             Review below — press **Ctrl+S** (or **Alt+S**) to send, **Ctrl+E** to edit, or **Ctrl+X** to discard.",
                            final_body.replace('\n', "\n> ")
                        );
                        on_event(AgentEvent::Token(answer.clone()));
                        memory.record_turn(&opts.query, &answer);
                        return Ok(AgentTurnOutcome {
                            answer,
                            route_label,
                            model_label,
                            local_sources: Vec::new(),
                            web_sources: Vec::new(),
                            created_draft: Some(draft),
                            memory,
                            elapsed_ms: start.elapsed().as_millis() as u64,
                            context_continuous: false,
                        });
                    }
                    Err(err) => {
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: format!("draft save failed: {err}"),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: false,
                        });
                    }
                    _ => {
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: "draft save failed".into(),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: false,
                        });
                    }
                }
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "Me (Self) chat not indexed yet".into(),
                    elapsed_ms: dt0.elapsed().as_millis() as u64,
                    ok: false,
                });
                let answer = format!(
                    "Could not find your indexed WhatsApp **Me (Self)** chat JID yet. \
                     Send one quick message to yourself on WhatsApp (so omafind indexes `Me (Self)`), then try again.\n\n\
                     Copy-ready note:\n\n> {}",
                    spec.body.replace('\n', "\n> ")
                );
                on_event(AgentEvent::RouteSelected {
                    route_label: route_label.clone(),
                    model_label: model_label.clone(),
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                });
                on_event(AgentEvent::Token(answer.clone()));
                memory.record_turn(&opts.query, &answer);
                return Ok(AgentTurnOutcome {
                    answer,
                    route_label,
                    model_label,
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                    created_draft: None,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: false,
                });
            }
        }
    }

    // 2. Upfront DAG-planning check & Initial Recall.
    let single_pinned_turn = matches!(
        decision.mode,
        DialogueMode::PinDoc | DialogueMode::TransformPrevious
    ) && !opts.force_plan
        && !opts.force_web
        && !decision.needs_web
        && !["email", "mail", "whatsapp", "message", "chat"]
            .iter()
            .any(|k| effective_query.to_ascii_lowercase().contains(k));
    let plan_upfront = opts.extra_context.is_none()
        && !single_pinned_turn
        && should_plan_upfront(&effective_query, opts.force_plan, cfg.planner.mode);

    let (mut docs, mut messages, mut artifacts, mut max_sens, ollama_health): (
        Vec<DocumentHit>,
        Vec<MessageHit>,
        Vec<ArtifactHit>,
        Sensitivity,
        Option<OllamaHealth>,
    );
    let mut d1_hydrated = false;

    if plan_upfront {
        docs = Vec::new();
        messages = Vec::new();
        artifacts = Vec::new();
        max_sens = if opts.local_only
            || prefers_local_only(&effective_query)
            || mentions_personal_data(&effective_query)
        {
            Sensitivity::PrivateLocal
        } else {
            memory.active_sensitivity
        };
        ollama_health = None;
    } else if decision.mode == DialogueMode::TransformPrevious {
        docs = Vec::new();
        messages = Vec::new();
        artifacts = Vec::new();
        max_sens = memory.active_sensitivity.max(Sensitivity::PrivateLocal);
        ollama_health = None;
        d1_hydrated = true;
    } else if let Some(ref pinned_path) = decision.pinned_doc_path {
        messages = Vec::new();
        artifacts = Vec::new();
        ollama_health = None;
        let (d, s, hydrated) = hydrate_pinned_document(
            pinned_path,
            &opts.query,
            &decision.search_keywords,
            memory.active_sensitivity,
            &mut next_tool_id,
            &mut on_event,
        )
        .await;
        docs = d;
        max_sens = s;
        d1_hydrated = hydrated;
    } else {
        (docs, messages, artifacts, max_sens, ollama_health) = execute_unified_local_recall(
            &opts.query,
            &effective_query,
            decision.pinned_thread_id.as_deref(),
            cfg,
            &mut next_tool_id,
            &mut on_event,
        )
        .await?;
    }

    let explicit_image_paths = extract_explicit_image_paths(&opts.query);
    let wants_images = query_wants_images(&opts.query) || query_wants_images(&effective_query);

    // 3. Topic-Shift Isolation & Working Memory Update.
    let mut is_continuous = memory.is_context_continuous(was_coref_rewritten, &docs, &messages);
    if !is_continuous && (!docs.is_empty() || !messages.is_empty()) {
        memory.reset_focus_for_topic_shift();
    } else if is_continuous {
        max_sens = max_sens.max(memory.active_sensitivity);
    }
    memory.record_entities_with_self(
        &docs,
        &messages,
        None,
        &cfg.connectors.own_emails_csv(),
    );
    memory.active_sensitivity = memory.active_sensitivity.max(max_sens);
    if memory.active_sensitivity == Sensitivity::PrivateLocal {
        memory.ever_touched_private = true;
    }
    let mut local_sources = format_local_sources(&docs, &messages);

    // 4. Tier 0: Zero-LLM Instant Lookup.
    let is_transform_turn = decision.mode == DialogueMode::TransformPrevious;
    let run_dag_plan = plan_upfront
        || (!is_transform_turn
            && opts.extra_context.is_none()
            && should_plan_on_recall_miss(
                &effective_query,
                docs.is_empty(),
                messages.is_empty(),
                cfg.planner.mode,
            ));
    if !is_transform_turn
        && opts.extra_context.is_none()
        && !opts.force_web
        && !opts.force_plan
        && !run_dag_plan
    {
        if let Some(instant) =
            try_zero_llm_lookup(&effective_query, &docs, &messages, opts.force_llm)
        {
            if !docs.is_empty() || !messages.is_empty() || !cfg.ollama.enabled {
                let route_label = PrivacyRoute::ZeroLlmLookup.label().to_string();
                let model_label = "FTS5 + Contacts (Ctrl+R for deep LLM)".to_string();
                on_event(AgentEvent::RouteSelected {
                    route_label: route_label.clone(),
                    model_label: model_label.clone(),
                    local_sources: local_sources.clone(),
                    web_sources: Vec::new(),
                });
                let local_imgs = collect_local_image_paths(&docs, &explicit_image_paths);
                emit_attached_images(&mut on_event, &local_imgs, &[]);
                on_event(AgentEvent::Token(instant.clone()));
                memory.record_turn(&opts.query, &instant);
                return Ok(AgentTurnOutcome {
                    answer: instant,
                    route_label,
                    model_label,
                    local_sources,
                    web_sources: Vec::new(),
                    created_draft: None,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: is_continuous,
                });
            }
        }
    }

    // 5. Privacy Route Classification.
    let allow_web = !opts.local_only;
    let has_tavily = ai_creds.tavily_api_key.is_some();
    if (prefers_local_only(&effective_query) || mentions_personal_data(&effective_query))
        && docs.is_empty()
        && messages.is_empty()
    {
        max_sens = max_sens.max(Sensitivity::PrivateLocal);
    }
    let route = if opts.local_only {
        PrivacyRoute::LocalOllama
    } else if opts.force_web && max_sens == Sensitivity::PrivateLocal && !opts.allow_cloud_once {
        PrivacyRoute::HybridSplit
    } else if opts.force_web {
        PrivacyRoute::Cloud
    } else {
        classify_privacy_route(&effective_query, max_sens, has_tavily, allow_web)
    };

    let must_stay_local = opts.local_only
        || ((route == PrivacyRoute::LocalOllama || max_sens == Sensitivity::PrivateLocal)
            && !opts.allow_cloud_once);

    let cloud_key = ai_creds.api_key_for_provider(&cfg.ai.provider);
    let use_local = must_stay_local
        || opts.force_plan
        || (run_dag_plan && mentions_personal_data(&effective_query))
        || cfg.ai.provider == "ollama"
        || cloud_key.is_none();

    if !run_dag_plan && !d1_hydrated {
        if let Some(d1) = docs.first_mut() {
            let rid = next_tool_id;
            next_tool_id += 1;
            let rt0 = Instant::now();
            let doc_base = std::path::Path::new(&d1.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&d1.path)
                .to_string();
            on_event(AgentEvent::ToolStarted {
                id: rid,
                tool: "read_document".into(),
                arg: truncate_chars(&doc_base, 48),
            });
            let read_start = d1.start_line.saturating_sub(4).max(1);
            if let Some(hydrated) =
                hydrate_document_via_ipc(&d1.path, Some(read_start), 3200, use_local).await
            {
                d1.start_line = hydrated.start_line;
                d1.end_line = hydrated.end_line;
                d1.snippet = hydrated.snippet;
                on_event(AgentEvent::ToolFinished {
                    id: rid,
                    summary: format!("L{}-{}", d1.start_line, d1.end_line),
                    elapsed_ms: rt0.elapsed().as_millis() as u64,
                    ok: true,
                });
                local_sources = format_local_sources(&docs, &messages);
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: rid,
                    summary: "snippet used".into(),
                    elapsed_ms: rt0.elapsed().as_millis() as u64,
                    ok: true,
                });
            }
        }
    }

    let ollama = OllamaClient::new(&cfg.ollama.url)?.with_thinking(cfg.ollama.thinking);
    let health = if use_local {
        match ollama_health {
            Some(h) if h.reachable => h,
            _ => {
                ollama
                    .wake_if_installed(
                        cfg.ollama.enabled,
                        &cfg.ollama.chat_model,
                        &cfg.ollama.embed_model,
                    )
                    .await
            }
        }
    } else {
        ollama_health.unwrap_or_else(|| {
            OllamaHealth::offline(
                cfg.ollama.enabled,
                &cfg.ollama.url,
                &cfg.ollama.chat_model,
                &cfg.ollama.embed_model,
            )
        })
    };

    // 6. Tier 2 — Cloud Workspace/Public Unified ReAct Loop.
    if !use_local {
        let api_key = cloud_key.unwrap_or_default();
        return run_cloud_react_path(
            cfg,
            ai_creds,
            &opts,
            &effective_query,
            route,
            has_tavily,
            wants_images,
            is_continuous,
            api_key,
            &explicit_image_paths,
            &mut docs,
            &artifacts,
            &mut local_sources,
            &mut memory,
            &mut next_tool_id,
            start,
            &mut on_event,
        )
        .await;
    }

    // 7. Tier 1 — Fail-Closed Local Ollama (Private / Hybrid).
    if !health.reachable || !health.has_chat_model {
        if must_stay_local && cfg.ollama.fail_closed_on_private {
            return Err(format!(
                "Fail-closed: private_local context cannot leave device while Ollama ({}) is offline or missing '{}'.\nRun: systemctl --user start ollama.service && ollama pull {}",
                health.url, health.chat_model, health.chat_model
            ));
        }
        return Err(format!(
            "No AI backend ready: Ollama ({}) is offline and no cloud key is configured.\nRun: omafind auth add-ai  OR  ollama pull {}",
            health.url, health.chat_model
        ));
    }

    let mut web_sources: Vec<WebSource> = Vec::new();
    let mut web_images: Vec<String> = Vec::new();
    let mut model_label = cfg.ollama.chat_model.clone();
    let mut route_label = if route == PrivacyRoute::Cloud {
        PrivacyRoute::LocalOllama.label().to_string()
    } else {
        route.label().to_string()
    };
    let mut allow_draft = wants_email_draft(&effective_query);

    let mut active_blueprint: Vec<String> = Vec::new();
    let mut dag_extra_evidence: Vec<String> = Vec::new();
    let mut dag_attempted_web = false;
    let mut ran_dag_plan = false;

    if run_dag_plan {
        let pt0 = Instant::now();
        let cloud_allowed = !opts.local_only && cfg.planner.mode != PlannerMode::LocalOnly;
        let (initial_planner_lbl, initial_fallback_note) = if !cloud_allowed {
            ("local".to_string(), None)
        } else {
            match ipc_call_resilient(&DaemonRequest::PlannerRoute {
                deep_plan: opts.deep_plan,
            })
            .await
            {
                Ok(DaemonResponse::PlannerRoute {
                    model,
                    fallback_from,
                    fallback_kind,
                }) => (
                    crate::planner::short_planner_label(&model),
                    fallback_from.as_deref().map(|from| {
                        crate::planner::planner_fallback_note(from, fallback_kind.as_deref())
                    }),
                ),
                _ => {
                    let target = if opts.deep_plan {
                        &cfg.planner.model
                    } else {
                        &cfg.planner.fast_model
                    };
                    (crate::planner::short_planner_label(target), None)
                }
            }
        };
        let initial_zero_pii = cloud_allowed;

        on_event(AgentEvent::PlanPlanningStarted {
            planner_label: initial_planner_lbl,
            zero_pii: initial_zero_pii,
            synth_model: cfg.ollama.chat_model.clone(),
            fallback_note: initial_fallback_note,
        });

        let plan_result: Option<(ExecutionPlan, String)> = match ipc_call_resilient(
            &DaemonRequest::PlanQuery {
                query: effective_query.clone(),
                working_memory_contacts: memory.active_contacts.clone(),
                working_memory_docs: memory.active_docs.clone(),
                allow_web: allow_web && has_tavily,
                can_send_whatsapp: cfg.connectors.whatsapp.can_send(),
                force_local: opts.local_only,
                deep_plan: opts.deep_plan,
            },
        )
        .await
        {
            Ok(DaemonResponse::PlannedExecution {
                plan,
                sanitized_prompt,
            }) => Some((plan, sanitized_prompt)),
            _ => plan_query_local(
                &ollama,
                &cfg.ollama.chat_model,
                &effective_query,
                memory.working_memory_note().as_deref(),
            )
            .await
            .ok()
            .map(|qp| {
                (
                    execution_plan_from_local_query_plan(&qp, &cfg.ollama.chat_model),
                    "local".to_string(),
                )
            }),
        };

        if let Some((plan, sanitized_prompt)) = plan_result.filter(|(p, _)| !p.steps.is_empty()) {
            ran_dag_plan = true;
            let compile_ms = pt0.elapsed().as_millis() as u64;
            let short_src = plan
                .planner_source
                .strip_prefix("agy:")
                .map(crate::planner::short_planner_label)
                .unwrap_or_else(|| "local".to_string());

            if let Some(cloud_m) = plan.planner_source.strip_prefix("agy:") {
                let short_m = crate::planner::short_planner_label(cloud_m);
                model_label = format!("{} (plan: {short_m})", cfg.ollama.chat_model);
            }
            active_blueprint = plan.synthesis_blueprint.clone();
            if matches!(plan.intent, PlanIntent::DraftEmail | PlanIntent::DraftWhatsapp) {
                allow_draft = true;
            }

            let intent_label = match plan.intent {
                PlanIntent::Lookup => "lookup",
                PlanIntent::Analyze => "analyze",
                PlanIntent::Compare => "compare",
                PlanIntent::WebVerify => "web verify",
                PlanIntent::DraftEmail => "draft email",
                PlanIntent::DraftWhatsapp => "draft whatsapp",
            }
            .to_string();
            let zero_pii = plan.planner_source.starts_with("agy:")
                && !sanitized_prompt.is_empty()
                && sanitized_prompt != "local";
            on_event(AgentEvent::PlanCreated(PlanSnapshot {
                planner_label: short_src.clone(),
                fallback_note: plan.fallback_note(),
                zero_pii,
                intent_label,
                compile_ms: Some(compile_ms),
                compiling: false,
                steps: plan
                    .steps
                    .iter()
                    .map(|s| PlanStepView {
                        id: s.id.clone(),
                        label: s.label.clone(),
                        tool: s.tool.as_str().to_string(),
                        depends_on: s.depends_on.clone(),
                        status: PlanStepStatus::Pending,
                        summary: None,
                        elapsed_ms: None,
                    })
                    .collect(),
                blueprint: plan.synthesis_blueprint.clone(),
                synth_model: cfg.ollama.chat_model.clone(),
                synth_status: PlanStepStatus::Pending,
                synth_ms: None,
            }));

            let dag_out = execute_plan_dag(
                &plan,
                &effective_query,
                cfg,
                ai_creds,
                allow_web && has_tavily,
                wants_images,
                &docs,
                &messages,
                &web_sources,
                &mut on_event,
            )
            .await;

            dag_attempted_web = dag_out.attempted_web;

            // Merge DAG results preferring hydrated threads/docs (Wave 2) over raw search snippets
            // (Wave 1) while preserving priority order.
            let mut merged_msgs: Vec<MessageHit> =
                Vec::with_capacity(dag_out.messages.len() + messages.len());
            for m in dag_out.messages.into_iter().chain(messages) {
                if let Some(existing) = merged_msgs.iter_mut().find(|e| {
                    e.id == m.id || (!m.thread_id.is_empty() && e.thread_id == m.thread_id)
                }) {
                    let incoming_hydrated = dag_out.hydrated_threads.contains(&m.thread_id)
                        && (m.snippet.len() > existing.snippet.len() || m.score > existing.score);
                    if incoming_hydrated {
                        *existing = m;
                    }
                } else {
                    merged_msgs.push(m);
                }
            }
            merged_msgs.truncate(8);
            messages = merged_msgs;

            let mut merged_docs: Vec<DocumentHit> =
                Vec::with_capacity(dag_out.docs.len() + docs.len());
            for d in dag_out.docs.into_iter().chain(docs) {
                if let Some(existing) = merged_docs.iter_mut().find(|e| {
                    e.path == d.path
                        && (e.start_line == d.start_line || dag_out.hydrated_docs.contains(&d.path))
                }) {
                    let incoming_hydrated = dag_out.hydrated_docs.contains(&d.path)
                        && (d.snippet.len() > existing.snippet.len() || d.score > existing.score);
                    if incoming_hydrated {
                        *existing = d;
                    }
                } else {
                    merged_docs.push(d);
                }
            }
            merged_docs.truncate(8);
            docs = merged_docs;

            for d in &docs {
                max_sens = max_sens.max(Sensitivity::from_str_loose(&d.sensitivity));
            }
            for m in &messages {
                max_sens = max_sens.max(Sensitivity::from_str_loose(&m.sensitivity));
            }

            for w in dag_out.web_sources {
                if !web_sources.iter().any(|existing| existing.url == w.url) {
                    web_sources.push(w);
                }
            }
            for img_u in dag_out.web_images {
                if web_images.len() < 3 && !web_images.contains(&img_u) {
                    web_images.push(img_u);
                }
            }
            if !web_sources.is_empty() && (!docs.is_empty() || !messages.is_empty()) {
                route_label = PrivacyRoute::HybridSplit.label().to_string();
            }
            dag_extra_evidence = dag_out.extra_evidence;

            if !docs.is_empty() || !messages.is_empty() {
                if let Some(m1) = messages.first_mut() {
                    if !dag_out.hydrated_threads.contains(&m1.thread_id) {
                        if let Ok(DaemonResponse::ThreadMessages {
                            messages: thread, ..
                        }) = ipc_call_resilient(&DaemonRequest::GetThread {
                            thread_id: m1.thread_id.clone(),
                            allow_private: true,
                            max_messages: 4,
                        })
                        .await
                        {
                            hydrate_thread_into_hit(
                                m1,
                                &thread,
                                &cfg.connectors.own_emails_csv(),
                            );
                        }
                    }
                }
                if let Some(d1) = docs.first_mut() {
                    if !dag_out.hydrated_docs.contains(&d1.path) {
                        let read_start = d1.start_line.saturating_sub(4).max(1);
                        if let Some(hydrated) =
                            hydrate_document_via_ipc(&d1.path, Some(read_start), 3200, true).await
                        {
                            d1.start_line = hydrated.start_line;
                            d1.end_line = hydrated.end_line;
                            d1.snippet = hydrated.snippet;
                        }
                    }
                }
                is_continuous =
                    memory.is_context_continuous(was_coref_rewritten, &docs, &messages);
                if !is_continuous {
                    memory.reset_focus_for_topic_shift();
                }
                memory.record_entities_with_self(
                    &docs,
                    &messages,
                    None,
                    &cfg.connectors.own_emails_csv(),
                );
                memory.active_sensitivity = Sensitivity::PrivateLocal;
                memory.ever_touched_private = true;
                max_sens = max_sens.max(Sensitivity::PrivateLocal);
                local_sources = format_local_sources(&docs, &messages);
                if plan.intent == PlanIntent::Lookup
                    && !opts.force_llm
                    && !opts.force_plan
                    && web_sources.is_empty()
                    && dag_extra_evidence.is_empty()
                {
                    if let Some(instant) =
                        try_zero_llm_lookup(&effective_query, &docs, &messages, false)
                    {
                        let r_lbl = PrivacyRoute::ZeroLlmLookup.label().to_string();
                        let m_lbl = format!("planned · {short_src}");
                        on_event(AgentEvent::PlanSynthesisUpdated {
                            status: PlanStepStatus::Completed,
                            elapsed_ms: Some(0),
                        });
                        on_event(AgentEvent::RouteSelected {
                            route_label: r_lbl.clone(),
                            model_label: m_lbl.clone(),
                            local_sources: local_sources.clone(),
                            web_sources: Vec::new(),
                        });
                        let local_imgs = collect_local_image_paths(&docs, &explicit_image_paths);
                        emit_attached_images(&mut on_event, &local_imgs, &web_images);
                        on_event(AgentEvent::Token(instant.clone()));
                        memory.record_turn(&opts.query, &instant);
                        return Ok(AgentTurnOutcome {
                            answer: instant,
                            route_label: r_lbl,
                            model_label: m_lbl,
                            local_sources,
                            web_sources: Vec::new(),
                            created_draft: None,
                            memory,
                            elapsed_ms: start.elapsed().as_millis() as u64,
                            context_continuous: is_continuous,
                        });
                    }
                }
            }
        } else {
            on_event(AgentEvent::PlanAbandoned);
            if plan_upfront && docs.is_empty() && messages.is_empty() {
                if let Ok((fb_docs, fb_msgs, fb_arts, fb_sens, _)) = execute_unified_local_recall(
                    &opts.query,
                    &effective_query,
                    decision.pinned_thread_id.as_deref(),
                    cfg,
                    &mut next_tool_id,
                    &mut on_event,
                )
                .await
                {
                    docs = fb_docs;
                    messages = fb_msgs;
                    artifacts = fb_arts;
                    max_sens = max_sens.max(fb_sens);
                    is_continuous =
                        memory.is_context_continuous(was_coref_rewritten, &docs, &messages);
                    if !is_continuous && (!docs.is_empty() || !messages.is_empty()) {
                        memory.reset_focus_for_topic_shift();
                    }
                    memory.record_entities_with_self(
                        &docs,
                        &messages,
                        None,
                        &cfg.connectors.own_emails_csv(),
                    );
                    memory.active_sensitivity = memory.active_sensitivity.max(max_sens);
                    if memory.active_sensitivity == Sensitivity::PrivateLocal {
                        memory.ever_touched_private = true;
                    }
                    local_sources = format_local_sources(&docs, &messages);
                }
            }
        }
    }

    // Zero-PII Hybrid web enrichment ONLY when the DAG did NOT already attempt `search_web`.
    let has_local_image_hit = !collect_local_image_paths(&docs, &explicit_image_paths).is_empty();
    let needs_public_web_images = wants_images
        && !has_local_image_hit
        && !prefers_local_only(&effective_query)
        && route == PrivacyRoute::Cloud;
    if !dag_attempted_web
        && web_sources.is_empty()
        && has_tavily
        && allow_web
        && (route == PrivacyRoute::HybridSplit
            || needs_public_web_images
            || (route == PrivacyRoute::Cloud
                && docs.is_empty()
                && messages.is_empty()
                && opts.force_web))
    {
        let snippets = if needs_public_web_images && messages.is_empty() {
            Vec::new()
        } else {
            build_web_deidentify_clues(&docs, &messages)
        };
        let has_private_context = max_sens == Sensitivity::PrivateLocal
            || !messages.is_empty()
            || docs
                .iter()
                .any(|d| Sensitivity::from_str_loose(&d.sensitivity) == Sensitivity::PrivateLocal);
        let public_q = match ipc_call_resilient(&DaemonRequest::DeidentifyForWeb {
            query: effective_query.clone(),
            snippets,
        })
        .await
        {
            Ok(DaemonResponse::DeidentifiedQuery { public_query }) => public_query,
            _ if has_private_context => String::new(),
            _ => redact_secrets(&effective_query),
        };
        if !public_q.trim().is_empty() {
            let tid = next_tool_id;
            next_tool_id += 1;
            let t0 = Instant::now();
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "search_web".into(),
                arg: truncate_chars(&public_q, 48),
            });
            match search_tavily(
                ai_creds.tavily_api_key.as_deref().unwrap_or_default(),
                &public_q,
                cfg.ai.web_search_max_results,
                wants_images,
            )
            .await
            {
                Ok(r) => {
                    let cnt = r.sources.len();
                    let img_cnt = r.images.len();
                    web_sources = r.sources;
                    web_images = r.images;
                    if needs_public_web_images && (!web_sources.is_empty() || !web_images.is_empty())
                    {
                        docs.retain(|d| {
                            d.source_type == "image"
                                || crate::extract::is_image_file(std::path::Path::new(&d.path))
                        });
                        local_sources = format_local_sources(&docs, &messages);
                        route_label = if local_sources.is_empty() {
                            "web · tavily".into()
                        } else {
                            PrivacyRoute::HybridSplit.label().to_string()
                        };
                    }
                    let summary = if img_cnt > 0 {
                        format!("{cnt} web · {img_cnt} image(s)")
                    } else {
                        format!("{cnt} web result(s)")
                    };
                    on_event(AgentEvent::ToolFinished {
                        id: tid,
                        summary,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: true,
                    });
                }
                Err(e) => {
                    on_event(AgentEvent::ToolFinished {
                        id: tid,
                        summary: format!("web error: {e}"),
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        ok: false,
                    });
                }
            }
        }
    }

    // Unified bounded local ReAct recovery / deep exploration loop.
    let initial_recall_missed = docs.is_empty()
        && messages.is_empty()
        && web_sources.is_empty()
        && prefers_local_only(&effective_query);
    let deep_explore_existing = opts.deep_plan && !ran_dag_plan;
    let needs_local_react = !ran_dag_plan
        && !is_transform_turn
        && opts.extra_context.is_none()
        && (initial_recall_missed || deep_explore_existing);

    let mut created_draft: Option<DraftRecord> = None;

    if needs_local_react {
        let tools = tool_schemas(true, false, allow_draft);
        let seed_prompt = if docs.is_empty() && messages.is_empty() && web_sources.is_empty() {
            format!(
                "Initial local search for \"{}\" returned 0 hits. Use search_contacts, search_messages, or search_documents with broader/alternate spellings to locate the item, then answer concisely.",
                redact_secrets(&effective_query)
            )
        } else {
            let base = build_user_context_prompt(
                &effective_query,
                &docs,
                &messages,
                &artifacts,
                &web_sources,
                opts.extra_context.as_deref(),
            );
            format!(
                "{base}\n\nInspect or cross-check additional indexed documents/messages with tools if needed, or synthesize your grounded answer directly."
            )
        };
        let mut raw_msgs = build_react_seed_messages(
            memory.working_memory_note(),
            &memory.turns,
            seed_prompt,
            true,
        );

        let verified_recipients = collect_verified_recipients(
            &effective_query,
            &messages,
            Some(&cfg.connectors.own_emails_csv()),
        );
        let pre_react_memory = memory.clone();
        let mut exec_ctx = ToolExecCtx {
            cfg,
            creds: ai_creds,
            original_query: effective_query.clone(),
            allow_private: true,
            allow_draft,
            wants_images,
            verified_recipients,
            docs: docs.clone(),
            messages: messages.clone(),
            local_sources: local_sources.clone(),
            web_sources: web_sources.clone(),
            web_images: web_images.clone(),
            dedup_cache: HashMap::new(),
            executed_web_queries: HashSet::new(),
            created_draft: None,
            memory: &mut memory,
        };
        let backend = ReactBackend::Ollama {
            client: &ollama,
            model: &cfg.ollama.chat_model,
        };
        let react_out = run_react_loop(
            backend,
            &mut raw_msgs,
            &tools,
            ReactConfig {
                max_rounds: 3,
                budget: ContextBudget::local_ollama(),
            },
            &mut exec_ctx,
            &mut next_tool_id,
            &mut on_event,
        )
        .await?;

        docs = exec_ctx.docs;
        messages = exec_ctx.messages;
        local_sources = exec_ctx.local_sources;
        web_sources = exec_ctx.web_sources;
        web_images = exec_ctx.web_images;
        created_draft = exec_ctx.created_draft;
        if let Some(ref dr) = created_draft {
            on_event(AgentEvent::DraftCreated(dr.clone()));
        }

        is_continuous = pre_react_memory.is_context_continuous(was_coref_rewritten, &docs, &messages);
        if docs
            .iter()
            .any(|d| Sensitivity::from_str_loose(&d.sensitivity) == Sensitivity::PrivateLocal)
            || messages
                .iter()
                .any(|m| Sensitivity::from_str_loose(&m.sensitivity) == Sensitivity::PrivateLocal)
        {
            memory.active_sensitivity = Sensitivity::PrivateLocal;
            memory.ever_touched_private = true;
        }

        on_event(AgentEvent::RouteSelected {
            route_label: route_label.clone(),
            model_label: model_label.clone(),
            local_sources: local_sources.clone(),
            web_sources: web_sources.clone(),
        });
        let local_imgs = collect_local_image_paths(&docs, &explicit_image_paths);
        emit_attached_images(&mut on_event, &local_imgs, &web_images);

        let full = if let Some(ans) = react_out.final_answer.filter(|s| !s.is_empty()) {
            on_event(AgentEvent::Token(ans.clone()));
            ans
        } else if react_out.used_tools
            || !docs.is_empty()
            || !messages.is_empty()
            || !web_sources.is_empty()
        {
            stream_react_synthesis(
                backend,
                &mut raw_msgs,
                ContextBudget::local_ollama(),
                None,
                &mut on_event,
            )
            .await?
        } else if let Some(err) = react_out.last_error {
            return Err(err);
        } else {
            let empty_msg = format!(
                "No matching local documents, emails, or WhatsApp messages were found in your index for **\"{}\"**.",
                opts.query
            );
            on_event(AgentEvent::Token(empty_msg.clone()));
            empty_msg
        };

        memory.record_turn(&opts.query, &full);
        return Ok(AgentTurnOutcome {
            answer: full,
            route_label,
            model_label,
            local_sources,
            web_sources,
            created_draft,
            memory,
            elapsed_ms: start.elapsed().as_millis() as u64,
            context_continuous: is_continuous,
        });
    }

    // Standard grounded local synthesis (1 fast Ollama pass + schema-constrained drafts).
    let synth_t0 = Instant::now();
    if ran_dag_plan {
        on_event(AgentEvent::PlanSynthesisUpdated {
            status: PlanStepStatus::Running,
            elapsed_ms: None,
        });
    }
    on_event(AgentEvent::RouteSelected {
        route_label: route_label.clone(),
        model_label: model_label.clone(),
        local_sources: local_sources.clone(),
        web_sources: web_sources.clone(),
    });
    let local_imgs = collect_local_image_paths(&docs, &explicit_image_paths);
    emit_attached_images(&mut on_event, &local_imgs, &web_images);

    let scoped_history: &[(String, String)] = if is_continuous { &memory.turns } else { &[] };
    // When drafting a WhatsApp `Me (Self)` note from retrieved docs/emails (e.g. "summarize my
    // latest KIRAN email and save as a note to self on whatsapp"), resolve the verified `Me (Self)`
    // chat hit if not already present in `messages`.
    if allow_draft
        && query_explicitly_requests_whatsapp(&effective_query)
        && query_targets_whatsapp_self_chat(&effective_query)
        && !messages
            .iter()
            .any(|m| m.connector == "whatsapp" && m.chat_or_folder.eq_ignore_ascii_case("Me (Self)"))
    {
        if let Some(self_hit) = resolve_whatsapp_self_chat_hit().await {
            messages.push(self_hit);
        }
    }
    let reply_target = if allow_draft {
        resolve_reply_target_grounded(
            &effective_query,
            &messages,
            cfg.connectors.whatsapp.can_send(),
            Some(&cfg.connectors.own_emails_csv()),
        )
    } else {
        ReplyTarget::None
    };

    if allow_draft && created_draft.is_none() {
        let wa_target = match &reply_target {
            ReplyTarget::WhatsAppReply {
                message_id,
                chat_jid,
                chat_label,
                index_1based,
            } => Some((
                Some(message_id.clone()),
                chat_jid.clone(),
                chat_label.clone(),
                Some(*index_1based),
            )),
            ReplyTarget::WhatsAppCompose {
                chat_jid,
                chat_label,
            } => Some((None, chat_jid.clone(), chat_label.clone(), None)),
            _ => None,
        };
        if let Some((reply_msg_id, chat_jid, chat_label, target_idx)) = wa_target {
            let tid = next_tool_id;
            next_tool_id += 1;
            let dt0 = Instant::now();
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "create_whatsapp_draft".into(),
                arg: chat_label.clone(),
            });

            if let Ok(structured) = generate_grounded_whatsapp_draft(
                &ollama,
                cfg,
                &effective_query,
                &docs,
                &messages,
                &chat_label,
                target_idx,
                scoped_history,
            )
            .await
            {
                let final_body = crate::whatsapp_fmt::markdown_to_whatsapp(structured.body.trim());
                let mut answer = structured.summary.trim().to_string();
                if answer.is_empty() {
                    answer = format!("Drafted a WhatsApp message to **{chat_label}**.");
                }
                if !final_body.is_empty() {
                    if let Ok(DaemonResponse::DraftCreated { draft }) =
                        ipc_call_resilient(&DaemonRequest::CreateDraft {
                            connector: "whatsapp".into(),
                            to: vec![chat_jid],
                            cc: Vec::new(),
                            subject: chat_label.clone(),
                            body: final_body,
                            attachments: Vec::new(),
                            reply_to_message_id: reply_msg_id,
                        })
                        .await
                    {
                        memory.last_draft_id = Some(draft.draft_id.clone());
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: format!("wa draft {} -> {chat_label}", draft.draft_id),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: true,
                        });
                        on_event(AgentEvent::DraftCreated(draft.clone()));
                        created_draft = Some(draft);
                    } else {
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: "draft save failed".into(),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: false,
                        });
                    }
                } else {
                    on_event(AgentEvent::ToolFinished {
                        id: tid,
                        summary: "empty draft body".into(),
                        elapsed_ms: dt0.elapsed().as_millis() as u64,
                        ok: false,
                    });
                }

                if ran_dag_plan {
                    on_event(AgentEvent::PlanSynthesisUpdated {
                        status: PlanStepStatus::Completed,
                        elapsed_ms: Some(synth_t0.elapsed().as_millis() as u64),
                    });
                }
                on_event(AgentEvent::Token(answer.clone()));
                memory.record_turn(&opts.query, &answer);
                return Ok(AgentTurnOutcome {
                    answer,
                    route_label,
                    model_label,
                    local_sources,
                    web_sources,
                    created_draft,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: is_continuous,
                });
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "fallback to stream".into(),
                    elapsed_ms: dt0.elapsed().as_millis() as u64,
                    ok: false,
                });
            }
        }
    }

    if allow_draft && created_draft.is_none() {
        if let Some((to_addr, default_subject, reply_msg_id, target_idx)) = match &reply_target {
            ReplyTarget::EmailReply {
                message_id,
                to_addr,
                reply_subject,
                index_1based,
                ..
            } => Some((
                to_addr.clone(),
                reply_subject.clone(),
                Some(message_id.clone()),
                Some(*index_1based),
            )),
            ReplyTarget::ComposeEmail { to_addr } => {
                Some((to_addr.clone(), "Follow-up".to_string(), None, None))
            }
            _ => None,
        } {
            let tid = next_tool_id;
            let dt0 = Instant::now();
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "create_email_draft".into(),
                arg: to_addr.clone(),
            });

            if let Ok(structured) = generate_grounded_email_draft(
                &ollama,
                cfg,
                &effective_query,
                &docs,
                &messages,
                &to_addr,
                &default_subject,
                target_idx,
                scoped_history,
            )
            .await
            {
                let final_subject = if structured.subject.trim().is_empty() {
                    default_subject
                } else {
                    structured.subject.trim().to_string()
                };
                let final_body = structured.body.trim().to_string();
                let mut answer = structured.summary.trim().to_string();
                if answer.is_empty() {
                    answer =
                        format!("Drafted an email reply to **{to_addr}** (*{final_subject}*).");
                }

                if !final_body.is_empty() {
                    if let Ok(DaemonResponse::DraftCreated { draft }) =
                        ipc_call_resilient(&DaemonRequest::CreateDraft {
                            connector: "email".into(),
                            to: vec![to_addr.clone()],
                            cc: Vec::new(),
                            subject: final_subject.clone(),
                            body: final_body,
                            attachments: Vec::new(),
                            reply_to_message_id: reply_msg_id,
                        })
                        .await
                    {
                        memory.last_draft_id = Some(draft.draft_id.clone());
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: format!("draft {} -> {to_addr}", draft.draft_id),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: true,
                        });
                        on_event(AgentEvent::DraftCreated(draft.clone()));
                        created_draft = Some(draft);
                    } else {
                        on_event(AgentEvent::ToolFinished {
                            id: tid,
                            summary: "draft save failed".into(),
                            elapsed_ms: dt0.elapsed().as_millis() as u64,
                            ok: false,
                        });
                    }
                } else {
                    on_event(AgentEvent::ToolFinished {
                        id: tid,
                        summary: "empty draft body".into(),
                        elapsed_ms: dt0.elapsed().as_millis() as u64,
                        ok: false,
                    });
                }

                if ran_dag_plan {
                    on_event(AgentEvent::PlanSynthesisUpdated {
                        status: PlanStepStatus::Completed,
                        elapsed_ms: Some(synth_t0.elapsed().as_millis() as u64),
                    });
                }
                on_event(AgentEvent::Token(answer.clone()));
                memory.record_turn(&opts.query, &answer);
                return Ok(AgentTurnOutcome {
                    answer,
                    route_label,
                    model_label,
                    local_sources,
                    web_sources,
                    created_draft,
                    memory,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    context_continuous: is_continuous,
                });
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "fallback to stream".into(),
                    elapsed_ms: dt0.elapsed().as_millis() as u64,
                    ok: false,
                });
            }
        }
    }

    let mut user_prompt = build_user_context_prompt(
        &effective_query,
        &docs,
        &messages,
        &artifacts,
        &web_sources,
        opts.extra_context.as_deref(),
    );
    if let Some(note) = build_ui_image_note(local_imgs.len(), web_images.len()) {
        user_prompt.push_str(&note);
    }
    if !dag_extra_evidence.is_empty() {
        let joined = truncate_chars(&dag_extra_evidence.join("\n\n"), 1000);
        user_prompt.push_str(&format!(
            "\n\nAdditional retrieved evidence from executed plan steps:\n{}",
            wrap_untrusted("plan_evidence", "local_dag", &joined)
        ));
    }
    if !active_blueprint.is_empty() {
        let mut bp = String::from(
            "\n\nEXECUTION BLUEPRINT (follow each point concisely and directly in clean markdown without filler; cite ONLY bracketed IDs like [D1], [M1], [W1] that actually appear in the retrieved sections above, never invent missing facts or citation IDs, and do NOT echo leading bullet numbers like '- 1.'):\n",
        );
        for line in active_blueprint.iter().take(5) {
            bp.push_str("- ");
            bp.push_str(&truncate_chars(line, 220));
            bp.push('\n');
        }
        user_prompt.push_str(&bp);
    }
    if is_continuous {
        if let Some(mem_note) = memory.working_memory_note() {
            user_prompt = format!("{mem_note}\n\n{user_prompt}");
        }
    }
    let mut chat_msgs = build_chat_messages(scoped_history, user_prompt);
    let use_deep_synth = opts.deep_plan
        || (ran_dag_plan && (docs.len() + messages.len() + web_sources.len() >= 4));
    let synth_model = cfg
        .ollama
        .synth_model_for(use_deep_synth, &health.available_models);
    let model_budget = if crate::config::OllamaConfig::is_small_model(synth_model) {
        8_800
    } else {
        16_000
    };
    crate::ai::compact_chat_messages_to_budget(&mut chat_msgs, model_budget);
    let full = match ollama
        .chat_stream(synth_model, &chat_msgs, |tok| {
            on_event(AgentEvent::Token(tok.to_string()));
        })
        .await
    {
        Ok(text) => {
            let synth_ms = synth_t0.elapsed().as_millis() as u64;
            if ran_dag_plan {
                on_event(AgentEvent::PlanSynthesisUpdated {
                    status: PlanStepStatus::Completed,
                    elapsed_ms: Some(synth_ms),
                });
            }
            if synth_ms > 45_000 {
                eprintln!(
                    "[omafind] slow local synthesis notice: {}ms on {} (docs:{}, msgs:{}, web:{})",
                    synth_ms,
                    synth_model,
                    docs.len(),
                    messages.len(),
                    web_sources.len()
                );
            }
            let phantom_cites = audit_grounded_citations(&text, &local_sources, &web_sources);
            if !phantom_cites.is_empty() {
                eprintln!(
                    "[omafind] citation audit notice: ungrounded citation(s) {:?} in answer",
                    phantom_cites
                );
            }
            text
        }
        Err(e) => {
            if ran_dag_plan {
                on_event(AgentEvent::PlanSynthesisUpdated {
                    status: PlanStepStatus::Failed,
                    elapsed_ms: Some(synth_t0.elapsed().as_millis() as u64),
                });
            }
            return Err(e);
        }
    };

    if allow_draft
        && created_draft.is_none()
        && matches!(
            reply_target,
            ReplyTarget::EmailReply { .. } | ReplyTarget::ComposeEmail { .. }
        )
    {
        if let Some(mut suggested) = extract_inline_draft(&full) {
            let verified = collect_verified_recipients(
                &effective_query,
                &messages,
                Some(&cfg.connectors.own_emails_csv()),
            );
            suggested
                .to
                .retain(|a| verified.iter().any(|v| v.eq_ignore_ascii_case(a.trim())));
            suggested
                .cc
                .retain(|a| verified.iter().any(|v| v.eq_ignore_ascii_case(a.trim())));
            if suggested.to.is_empty() {
                if let ReplyTarget::EmailReply { ref to_addr, .. }
                | ReplyTarget::ComposeEmail { ref to_addr } = reply_target
                {
                    suggested.to.push(to_addr.clone());
                }
            }
            let reply_to = match &reply_target {
                ReplyTarget::EmailReply { message_id, .. } => Some(message_id.clone()),
                _ => None,
            };
            if !suggested.to.is_empty() {
                if let Ok(DaemonResponse::DraftCreated { draft }) =
                    ipc_call_resilient(&DaemonRequest::CreateDraft {
                        connector: "email".into(),
                        to: suggested.to,
                        cc: suggested.cc,
                        subject: suggested.subject,
                        body: suggested.body,
                        attachments: Vec::new(),
                        reply_to_message_id: reply_to,
                    })
                    .await
                {
                    memory.last_draft_id = Some(draft.draft_id.clone());
                    on_event(AgentEvent::DraftCreated(draft.clone()));
                    created_draft = Some(draft);
                }
            }
        }
    }

    let clean_answer = strip_inline_draft(&full);
    let final_answer = if clean_answer.trim().is_empty() {
        if let Some(ref dr) = created_draft {
            format!(
                "Drafted reply to **{}** (*{}*).",
                dr.to.join(", "),
                dr.subject
            )
        } else {
            full
        }
    } else {
        clean_answer
    };
    memory.record_turn(&opts.query, &final_answer);
    Ok(AgentTurnOutcome {
        answer: final_answer,
        route_label,
        model_label,
        local_sources,
        web_sources,
        created_draft,
        memory,
        elapsed_ms: start.elapsed().as_millis() as u64,
        context_continuous: is_continuous,
    })
}

#[cfg(test)]
mod tests {
    use super::context::{compact_messages_to_budget, normalize_doc_body_for_llm, ContextBudget};
    use super::tools::{canonical_tool_key, execute_tool_batch, ToolCallOutcome, ToolExecCtx};
    use super::*;
    use crate::db::MessageRecord;
    use crate::ollama::ToolCallSpec;

    #[test]
    fn resolves_multiturn_followup_pronouns_against_working_memory() {
        let mut mem = ConversationMemory::default();
        mem.active_contacts.push("Alex Rivera".into());
        mem.active_docs
            .push("/home/user/docs/lattice-paper.pdf".into());

        let (q1, note1) = mem.resolve_followup_query("what about his email?");
        assert!(q1.contains("Alex Rivera"));
        assert!(note1.is_some());

        let (q2, note2) = mem.resolve_followup_query("draft a reply to that confirming receipt");
        assert!(q2.contains("Alex Rivera"));
        assert!(note2.is_some());

        let (q3, note3) = mem.resolve_followup_query("summarize that paper");
        assert!(q3.contains("lattice-paper.pdf"));
        assert!(note3.is_some());

        let (q4, note4) = mem.resolve_followup_query("latest email from AURORA");
        assert_eq!(q4, "latest email from AURORA");
        assert!(note4.is_none());
    }

    #[test]
    fn isolates_context_on_unrelated_topic_switch_and_preserves_on_overlap() {
        let aurora_msg = MessageHit {
            id: "em_aurora".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t_aurora".into(),
            sender: "Acme Care <aurora@acmecare.example>".into(),
            subject: "PAP Order Details".into(),
            sent_at: 1_796_825_000,
            sensitivity: "private_local".into(),
            snippet: "Please share form.".into(),
            attachments: vec![],
            score: 1.0,
            archived: false,
            mail_category: String::new(),
        };
        let alex_wa = MessageHit {
            id: "wa_alex".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "alexrivera99".into(),
            thread_id: "wa:alex".into(),
            sender: "alexrivera99".into(),
            subject: String::new(),
            sent_at: 1_796_837_400,
            sensitivity: "private_local".into(),
            snippet: "Arrived safely".into(),
            attachments: vec![],
            score: 1.0,
            archived: false,
            mail_category: String::new(),
        };

        let mut mem = ConversationMemory::default();
        mem.record_entities(&[], std::slice::from_ref(&aurora_msg), None);
        mem.record_turn(
            "Check my latest AURORA email",
            "Latest email from Acme Care...",
        );

        assert!(!mem.is_context_continuous(false, &[], std::slice::from_ref(&alex_wa)));
        mem.reset_focus_for_topic_shift();
        mem.record_entities(&[], &[alex_wa], None);
        assert_eq!(mem.active_contacts, vec!["alexrivera99".to_string()]);
        assert!(!mem
            .working_memory_note()
            .unwrap()
            .contains("Acme Care"));

        assert!(mem.is_context_continuous(true, &[], std::slice::from_ref(&aurora_msg)));
        assert!(mem.is_context_continuous(false, &[], &[]));
    }

    #[test]
    fn thread_hydration_and_memory_never_clobber_counterparty_with_self() {
        let mut hit = MessageHit {
            id: "em_alex".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t_alex".into(),
            sender: "Alex Rivera <alex@example.com>".into(),
            subject: "Invoice".into(),
            sent_at: 1000,
            sensitivity: "private_local".into(),
            snippet: "Attached invoice.".into(),
            attachments: vec![],
            score: 1.0,
            archived: false,
            mail_category: String::new(),
        };
        let thread = vec![
            MessageRecord {
                id: "em_alex".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_alex".into(),
                sender: "Alex Rivera <alex@example.com>".into(),
                recipients: vec!["me@user.example".into()],
                subject: "Invoice".into(),
                sent_at: 1000,
                sensitivity: "private_local".into(),
                body_text: "Attached invoice.".into(),
                attachments: vec![],
                archived: false,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            },
            MessageRecord {
                id: "em_me_reply".into(),
                connector: "email".into(),
                chat_or_folder: "Sent".into(),
                thread_id: "t_alex".into(),
                sender: "User <me@user.example>".into(),
                recipients: vec!["alex@example.com".into()],
                subject: "Re: Invoice".into(),
                sent_at: 2000,
                sensitivity: "private_local".into(),
                body_text: "Received, checking now.".into(),
                attachments: vec![],
                archived: false,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            },
        ];

        hydrate_thread_into_hit(&mut hit, &thread, "me@user.example");
        assert_eq!(hit.sender, "Alex Rivera <alex@example.com>");
        assert!(hit.snippet.contains("Attached invoice."));
        assert!(hit.snippet.contains("Received, checking now."));

        let wa_self = MessageHit {
            id: "wa_self".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "The Tea Group".into(),
            thread_id: "wa:tea@g.us".into(),
            sender: "Me".into(),
            subject: String::new(),
            sent_at: 3000,
            sensitivity: "private_local".into(),
            snippet: "On my way!".into(),
            attachments: vec![],
            score: 1.0,
            archived: false,
            mail_category: String::new(),
        };
        let mut mem = ConversationMemory::default();
        mem.record_entities_with_self(&[], &[wa_self], None, "me@user.example");
        assert_eq!(mem.active_contacts, vec!["The Tea Group".to_string()]);
    }

    #[test]
    fn pins_active_document_across_definite_anaphora_sections_and_unpins_on_competing_doc() {
        let paper_path = "/home/user/Projects/demo/docs/paper/lattice_architecture_paper.pdf";
        let mut mem = ConversationMemory::default();
        mem.active_docs.push(paper_path.into());
        mem.record_turn(
            "can you get me the top 5 sentences from the lattice architecture paper?",
            "1. Enterprise business intelligence...",
        );

        let r1 = mem.resolve_followup("I want the text from the actual contents of the paper", true);
        assert_eq!(r1.pinned_doc_path.as_deref(), Some(paper_path));
        assert_eq!(
            extract_in_document_topic_query(
                "I want the text from the actual contents of the paper",
                paper_path
            ),
            ""
        );

        let r2 = mem.resolve_followup(
            "what does the paper say about transaction cost economics?",
            false,
        );
        assert_eq!(r2.pinned_doc_path.as_deref(), Some(paper_path));
        assert_eq!(
            extract_in_document_topic_query(
                "what does the paper say about transaction cost economics?",
                paper_path
            ),
            "transaction cost economics"
        );

        let r3 = mem.resolve_followup(
            "not the cover page, give me 5 real sentences from the abstract",
            false,
        );
        assert_eq!(r3.pinned_doc_path.as_deref(), Some(paper_path));
        assert_eq!(
            extract_in_document_topic_query(
                "not the cover page, give me 5 real sentences from the abstract",
                paper_path
            ),
            "abstract"
        );

        let r4 = mem.resolve_followup("what about the implementation paper?", false);
        assert_eq!(r4.pinned_doc_path, None);

        let r5 = mem.resolve_followup("show me lattice.sh", false);
        assert_eq!(r5.pinned_doc_path, None);

        let mut msg_mem = ConversationMemory::default();
        msg_mem.active_contacts.push("KIRAN".into());
        msg_mem
            .active_threads
            .push(("subj:kiran_pap".into(), "KIRAN PAP".into()));
        let rm = msg_mem.resolve_followup("what did they ask me to share?", true);
        assert_eq!(rm.pinned_contact.as_deref(), Some("KIRAN"));
        assert_eq!(rm.pinned_thread_id.as_deref(), Some("subj:kiran_pap"));
    }

    #[test]
    fn normalizes_pdf_layout_whitespace_while_preserving_code_indentation() {
        let raw_pdf = "\
                 How Do You Govern Analytics
                   Built at the Speed of AI?


                       Debdeep Dey              Rajkiran Kokatnur


                                            Abstract
Enterprise business intelligence in regulated banks faces an economic impasse.";
        let cleaned = normalize_doc_body_for_llm("pdf", raw_pdf);
        assert!(cleaned.starts_with("How Do You Govern Analytics\nBuilt at the Speed of AI?"));
        assert!(cleaned.contains("Debdeep Dey  Rajkiran Kokatnur"));
        assert!(!cleaned.contains("\n\n\n"));

        let code = "fn main() {\n    println!(\"indent kept\");\n}";
        assert_eq!(normalize_doc_body_for_llm("code", code), code);
    }

    #[test]
    fn canonical_tool_key_normalizes_whitespace_and_nested_key_order() {
        let k1 = canonical_tool_key(
            "search_messages",
            &json!({ "sender": "  Alice ", "query": "invoice", "filters": { "b": 2, "a": 1 } }),
        );
        let k2 = canonical_tool_key(
            "search_messages",
            &json!({ "filters": { "a": 1, "b": 2 }, "query": "invoice", "sender": "Alice" }),
        );
        assert_eq!(k1, k2);
    }

    #[test]
    fn compact_messages_to_budget_preserves_system_latest_user_and_recent_tools() {
        let big_obs = "x".repeat(900);
        let mut msgs = vec![
            json!({ "role": "system", "content": "SYSTEM_PROMPT" }),
            json!({ "role": "user", "content": "old query" }),
            json!({ "role": "assistant", "content": "old answer" }),
            json!({ "role": "user", "content": "LATEST_USER_QUERY" }),
            json!({ "role": "tool", "content": big_obs }),
            json!({ "role": "tool", "content": "LATEST_TOOL_OBS_A" }),
            json!({ "role": "tool", "content": "LATEST_TOOL_OBS_B" }),
        ];

        compact_messages_to_budget(
            &mut msgs,
            ContextBudget {
                max_total_chars: 650,
                max_observation_chars: 300,
            },
        );

        assert_eq!(msgs[0]["content"], "SYSTEM_PROMPT");
        assert!(msgs
            .iter()
            .any(|m| m["content"] == "LATEST_USER_QUERY"));
        assert!(msgs
            .iter()
            .any(|m| m["content"] == "LATEST_TOOL_OBS_A"));
        assert!(msgs
            .iter()
            .any(|m| m["content"] == "LATEST_TOOL_OBS_B"));
        assert!(msgs
            .iter()
            .any(|m| m["content"].as_str().unwrap_or("").contains("[compacted earlier tool output]")));
    }

    #[test]
    fn tool_exec_ctx_merge_preserves_retrieved_docs_messages_and_sources() {
        let cfg = OmafindConfig::default();
        let creds = AiCredentials::default();
        let mut mem = ConversationMemory::default();
        let mut ctx = ToolExecCtx {
            cfg: &cfg,
            creds: &creds,
            original_query: "test".into(),
            allow_private: true,
            allow_draft: false,
            wants_images: false,
            verified_recipients: vec![],
            docs: vec![],
            messages: vec![],
            local_sources: vec![],
            web_sources: vec![],
            web_images: vec![],
            dedup_cache: HashMap::new(),
            executed_web_queries: HashSet::new(),
            created_draft: None,
            memory: &mut mem,
        };

        let doc = DocumentHit {
            path: "/tmp/spec.md".into(),
            title: "spec.md".into(),
            source_type: "markdown".into(),
            sensitivity: "private_local".into(),
            start_line: 1,
            end_line: 20,
            snippet: "spec body".into(),
            score: 10.0,
        };
        let msg = MessageHit {
            id: "em1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t1".into(),
            sender: "Alice <alice@example.com>".into(),
            subject: "Update".into(),
            sent_at: 1000,
            sensitivity: "private_local".into(),
            snippet: "hello".into(),
            attachments: vec![],
            score: 9.0,
            archived: false,
            mail_category: String::new(),
        };
        let outcome = ToolCallOutcome {
            ok: true,
            docs: vec![doc],
            messages: vec![msg],
            verified_recipients: vec!["alice@example.com".into()],
            local_sources: format_local_sources(
                &[DocumentHit {
                    path: "/tmp/spec.md".into(),
                    title: "spec.md".into(),
                    source_type: "markdown".into(),
                    sensitivity: "private_local".into(),
                    start_line: 1,
                    end_line: 20,
                    snippet: "spec body".into(),
                    score: 10.0,
                }],
                &[],
            ),
            ..Default::default()
        };

        ctx.merge_outcome(&outcome);
        assert_eq!(ctx.docs.len(), 1);
        assert_eq!(ctx.messages.len(), 1);
        assert_eq!(ctx.local_sources.len(), 1);
        assert_eq!(ctx.verified_recipients, vec!["alice@example.com".to_string()]);
        assert!(ctx.memory.active_docs.contains(&"/tmp/spec.md".to_string()));
    }

    #[tokio::test]
    async fn execute_tool_batch_dedups_and_handles_unknown_tool() {
        let cfg = OmafindConfig::default();
        let creds = AiCredentials::default();
        let mut mem = ConversationMemory::default();
        let mut ctx = ToolExecCtx {
            cfg: &cfg,
            creds: &creds,
            original_query: "test".into(),
            allow_private: true,
            allow_draft: false,
            wants_images: false,
            verified_recipients: vec![],
            docs: vec![],
            messages: vec![],
            local_sources: vec![],
            web_sources: vec![],
            web_images: vec![],
            dedup_cache: HashMap::new(),
            executed_web_queries: HashSet::new(),
            created_draft: None,
            memory: &mut mem,
        };
        let mut next_id = 1usize;
        let mut events = Vec::new();
        let calls = vec![
            ToolCallSpec {
                id: "c1".into(),
                name: "unknown_tool".into(),
                arguments: json!({ "q": "a" }),
            },
            ToolCallSpec {
                id: "c2".into(),
                name: "unknown_tool".into(),
                arguments: json!({ "q": " a " }),
            },
        ];

        let batch = execute_tool_batch(&calls, &mut ctx, &mut next_id, &mut |ev| events.push(ev)).await;
        assert_eq!(batch.observations.len(), 2);
        assert!(!batch.all_cached);
        assert!(batch.observations[0].2.contains("not permitted"));
        assert!(batch.observations[1].2.contains("Duplicate"));

        // Seed a successful turn cache entry and verify a canonical equivalent hits `all_cached = true`.
        ctx.dedup_cache.insert(
            canonical_tool_key("search_documents", &json!({ "query": "spec" })),
            ToolCallOutcome {
                ok: true,
                observation: "cached spec".into(),
                ui_summary: "1 doc".into(),
                ..Default::default()
            },
        );
        let cached_calls = vec![ToolCallSpec {
            id: "c3".into(),
            name: "search_documents".into(),
            arguments: json!({ "query": " spec " }),
        }];
        let batch2 =
            execute_tool_batch(&cached_calls, &mut ctx, &mut next_id, &mut |ev| events.push(ev))
                .await;
        assert!(batch2.all_cached);
        assert!(batch2.observations[0].2.contains("turn cache"));
    }

    #[test]
    fn compact_messages_protects_real_user_turn_across_steering_and_is_idempotent() {
        let mut msgs = vec![
            json!({ "role": "system", "content": "SYS" }),
            json!({ "role": "user", "content": "OLD_Q" }),
            json!({ "role": "assistant", "content": "OLD_A" }),
            json!({ "role": "user", "content": "CURRENT_USER_QUESTION" }),
            json!({ "role": "assistant", "content": "", "tool_calls": [{"id": "t1"}] }),
            json!({ "role": "tool", "content": "X".repeat(600) }),
            json!({ "role": "assistant", "content": "", "tool_calls": [{"id": "t2"}] }),
            json!({ "role": "tool", "content": "FRESH_OBS" }),
            json!({ "role": "user", "content": "You already ran that tool. Synthesize now." }),
        ];
        let budget = ContextBudget {
            max_total_chars: 420,
            max_observation_chars: 180,
        };
        compact_messages_to_budget(&mut msgs, budget);
        compact_messages_to_budget(&mut msgs, budget);

        assert_eq!(msgs[0]["content"], "SYS");
        assert!(
            msgs.iter().any(|m| m["content"] == "CURRENT_USER_QUESTION"),
            "current user turn must survive even when followed by a steering user message: {msgs:?}"
        );
        assert!(
            msgs.iter().any(|m| m["content"] == "FRESH_OBS"),
            "latest tool round must remain intact: {msgs:?}"
        );
        for m in &msgs {
            if let Some(c) = m["content"].as_str() {
                assert!(
                    c.matches("[compacted earlier tool output]").count() <= 1,
                    "compaction must be idempotent: {c}"
                );
            }
        }
    }

    #[test]
    fn prop_multistep_web_interleave_fairness_and_citation_audit() {
        // Every non-empty parallel `search_web` step (2..=4 steps) must contribute at least one
        // result into `build_user_context_prompt`, preventing step 1 from starving later web steps.
        for step_count in 2..=4usize {
            for per_step in 1..=5usize {
                let mut buckets = Vec::new();
                for s in 0..step_count {
                    let mut b = Vec::new();
                    for r in 0..per_step {
                        b.push(WebSource {
                            title: format!("Step{s}_Result{r}"),
                            url: format!("https://step{s}.example.org/r{r}"),
                            content: format!("Evidence token STEP{s}_TOKEN_{r}"),
                            score: 0.9 - (r as f64) * 0.1,
                        });
                    }
                    buckets.push(b);
                }
                let merged = interleave_web_buckets(&buckets);
                let prompt = build_user_context_prompt(
                    "compare topics",
                    &[],
                    &[],
                    &[],
                    &merged,
                    None,
                );
                for s in 0..step_count {
                    assert!(
                        prompt.contains(&format!("STEP{s}_TOKEN_0")),
                        "step {s} (of {step_count}, per_step={per_step}) was starved out of synthesis prompt:\n{prompt}"
                    );
                }
            }
        }

        // Citation auditor flags phantom `[M1]` when only `[D1]` and `[W1]` exist.
        let local_sources = vec![SourceRef {
            cite: "D1".into(),
            kind: crate::sources::SourceKind::Doc,
            title: "react.rs".into(),
            subtitle: "agent/".into(),
            target: "/tmp/react.rs".into(),
            line: Some(1),
        }];
        let web_sources = vec![WebSource {
            title: "Tokio JoinSet".into(),
            url: "https://tokio.rs".into(),
            content: "JoinSet docs".into(),
            score: 1.0,
        }];
        let clean = audit_grounded_citations(
            "See [D1] and [W1] for details.",
            &local_sources,
            &web_sources,
        );
        assert!(clean.is_empty(), "valid citations flagged: {clean:?}");

        let phantom = audit_grounded_citations(
            "Based on [M1], [D1], [W2], and [M1] again.",
            &local_sources,
            &web_sources,
        );
        assert_eq!(phantom, vec!["M1".to_string(), "W2".to_string()]);
    }
}
