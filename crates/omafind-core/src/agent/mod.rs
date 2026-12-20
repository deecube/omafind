//! Modular, privacy-routed agentic search and synthesis harness (`omafind-core`).
//!
//! Coordinates multi-turn dialogue resolution, zero-LLM fast paths, zero-PII blind cloud DAG
//! planning, and a unified bounded ReAct harness with parallel tool batching, canonical turn
//! memoization, context-window compaction, and grounded streaming synthesis.

mod backend;
mod context;
mod dag;
mod drafts;
mod extract_map;
mod grounding;
mod hydration;
mod memory;
mod react;
mod tools;
mod types;

pub use backend::{
    run_local_grounded_synthesis_with_backend, AgentBackend, BoxFuture, LiveAgentBackend,
};
pub use memory::{ConversationMemory, FollowupResolution};
pub use types::{
    ipc_call_resilient, AgentEvent, AgentTurnOptions, AgentTurnOutcome, PersistedChatThread,
    PersistedChatTurn, PlanSnapshot, PlanStepStatus, PlanStepView, SourceRef, ToolStep,
};

use crate::ai::{
    build_user_context_prompt, build_web_deidentify_clues,
    classify_privacy_route, extract_direct_self_note_spec, extract_inline_draft,
    mentions_personal_data, prefers_local_only,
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

use context::{hydrate_document_via_ipc, ContextBudget};
#[cfg(test)]
use context::extract_in_document_topic_query;
pub use dag::interleave_web_buckets;
use dag::execute_plan_dag;
use drafts::{
    collect_verified_recipients, generate_grounded_email_draft, generate_grounded_whatsapp_draft,
};
use memory::hydrate_thread_into_hit;
use react::{run_react_loop, stream_react_synthesis, ReactBackend, ReactConfig};
use tools::{
    detect_mail_triage_fastpath, run_mail_triage_query, tool_schemas_for_query, ToolExecCtx,
};
use types::{append_message_sources, format_local_sources, truncate_chars, AGENT_SYSTEM_PROMPT};

pub use grounding::{
    audit_grounded_citations, extract_explicit_image_paths, strip_leading_blueprint_echo,
    strip_phantom_citations, LeadingHeaderStripFilter,
};
use grounding::{
    build_ui_image_note, collect_local_image_paths, demote_incidental_code_docs_for_non_code_query,
    emit_attached_images,
};
use hydration::{
    execute_unified_local_recall, hydrate_pinned_document, resolve_whatsapp_self_chat_hit,
};

fn build_react_seed_messages(
    system_note: Option<String>,
    scoped_history: &[(String, String)],
    user_prompt: String,
    include_memory_turns: bool,
) -> Vec<Value> {
    // Keep messages[0] (`system`) 100% immutable and byte-identical so LLM KV prefix caches
    // stay valid across turns, memory updates, and minute boundaries (MiniMax Code §3.4).
    let mut msgs = vec![json!({
        "role": "system",
        "content": AGENT_SYSTEM_PROMPT
    })];
    if include_memory_turns {
        for (q, a) in crate::ai::append_only_history_window(scoped_history, 2, 4) {
            msgs.push(json!({ "role": "user", "content": truncate_chars(q, 320) }));
            msgs.push(json!({ "role": "assistant", "content": truncate_chars(a, 480) }));
        }
    }
    let mut trailing_parts = Vec::new();
    if !user_prompt.contains("Current local date/time:") {
        trailing_parts.push(format!(
            "Current local date/time: {}",
            format_unix_local(unix_secs())
        ));
    }
    if let Some(n) = system_note.filter(|s| !s.trim().is_empty()) {
        trailing_parts.push(n.trim().to_string());
    }
    let final_user = if trailing_parts.is_empty() {
        user_prompt
    } else {
        format!("{user_prompt}\n\n{}", trailing_parts.join("\n"))
    };
    msgs.push(json!({
        "role": "user",
        "content": final_user
    }));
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
    let backend = std::sync::Arc::new(LiveAgentBackend::from_config(cfg));
    run_agent_turn_with_backend(backend, cfg, ai_creds, opts, memory, on_event).await
}

/// Unified production agent entrypoint parameterized by an injectable `AgentBackend` so both live
/// daemon turns and isolated stress/unit suites execute the exact same Dialogue Compiler, DAG
/// planner, draft gates, and ESPA LSC synthesis code paths.
pub async fn run_agent_turn_with_backend<B, F>(
    backend: std::sync::Arc<B>,
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    opts: AgentTurnOptions,
    memory: ConversationMemory,
    on_event: F,
) -> Result<AgentTurnOutcome, String>
where
    B: AgentBackend + 'static,
    F: FnMut(AgentEvent) + Send,
{
    let _qos_lease = backend.acquire_lease(45);
    let q_for_learn = opts.query.clone();
    let dyn_backend: std::sync::Arc<dyn AgentBackend> = backend.clone();
    let res = types::scope_ipc_backend(
        std::sync::Arc::clone(&dyn_backend),
        run_agent_turn_inner(backend.as_ref(), cfg, ai_creds, opts, memory, on_event),
    )
    .await;
    if let Ok(ref outcome) = res {
        if backend.use_live_dialogue_compiler()
            && !outcome.local_sources.is_empty()
            && outcome.route_label != "digest"
        {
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

    let tools = tool_schemas_for_query(effective_query, false, has_tavily, false);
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

async fn run_agent_turn_inner<B, F>(
    agent_backend: &B,
    cfg: &OmafindConfig,
    ai_creds: &AiCredentials,
    opts: AgentTurnOptions,
    mut memory: ConversationMemory,
    mut on_event: F,
) -> Result<AgentTurnOutcome, String>
where
    B: AgentBackend,
    F: FnMut(AgentEvent) + Send,
{
    let start = Instant::now();
    let mut next_tool_id = 1usize;
    memory.record_user_constraints(&opts.query);

    // 1. Grammar-Constrained Multi-Turn Dialogue State & Focus Resolution.
    let dialogue_t0 = Instant::now();
    let dialogue_ollama = if cfg.ollama.enabled && agent_backend.use_live_dialogue_compiler() {
        OllamaClient::new(&cfg.ollama.url)
            .ok()
            .map(|c| c.with_keep_alive(cfg.ollama.effective_keep_alive()))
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
    let mut reused_pinned_doc = false;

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
        // ESPA LSC zero-read fast-path: if the pinned file is small (<=3.2 KB, so 100% fits in a
        // single L1 read) AND `memory.pinned_evidence_prefix` already pins `d:<path>:1`, skip
        // redundant disk/daemon re-reading and reuse the frozen KV-cached prefix directly!
        let pinned_sig_key = format!("d:{pinned_path}:1");
        let already_fully_pinned = memory
            .pinned_evidence_prefix
            .as_ref()
            .is_some_and(|(sig, ev)| {
                sig.split('|').any(|p| p == pinned_sig_key)
                    && !ev.contains("[docs trimmed]")
                    && !ev.contains("[truncated")
            })
            && std::fs::metadata(pinned_path)
                .map(|m| m.len() <= 3200)
                .unwrap_or(false);
        if already_fully_pinned {
            let base = std::path::Path::new(pinned_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(pinned_path)
                .to_string();
            docs = vec![DocumentHit {
                path: pinned_path.clone(),
                title: base,
                source_type: "text".into(),
                sensitivity: memory.active_sensitivity.as_str().to_string(),
                start_line: 1,
                end_line: 1,
                snippet: String::new(),
                score: 100.0,
            }];
            max_sens = memory.active_sensitivity;
            d1_hydrated = true;
            reused_pinned_doc = true;
        } else {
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
        }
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
        && !reused_pinned_doc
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

    demote_incidental_code_docs_for_non_code_query(&effective_query, &mut docs, &messages);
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

    let ollama = OllamaClient::new(&cfg.ollama.url)?
        .with_thinking(cfg.ollama.thinking)
        .with_keep_alive(cfg.ollama.effective_keep_alive());
    let health = if use_local {
        match ollama_health {
            Some(h) if h.reachable => h,
            _ if agent_backend.use_live_dialogue_compiler() => {
                ollama
                    .wake_if_installed(
                        cfg.ollama.enabled,
                        &cfg.ollama.chat_model,
                        &cfg.ollama.embed_model,
                    )
                    .await
            }
            _ => {
                agent_backend
                    .ollama_health(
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
            let short_src = if plan.planner_source == "deterministic" {
                "deterministic".to_string()
            } else {
                plan.planner_source
                    .strip_prefix("agy:")
                    .map(crate::planner::short_planner_label)
                    .unwrap_or_else(|| "local".to_string())
            };

            if plan.planner_source == "deterministic" {
                model_label = format!("{} (plan: fast)", cfg.ollama.chat_model);
            } else if let Some(cloud_m) = plan.planner_source.strip_prefix("agy:") {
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
            demote_incidental_code_docs_for_non_code_query(&effective_query, &mut docs, &messages);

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
        let tools = tool_schemas_for_query(&effective_query, true, false, allow_draft);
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
            // Preserve the frozen `tools` prefix on Ollama synthesis so KV cache hits across the
            // entire ReAct trace instead of re-prefilling from token ~50 (MiniMax Code §3.4).
            let tools_hint = (!react_out.schema_rejected && react_out.used_tools)
                .then_some(tools.as_slice());
            stream_react_synthesis(
                backend,
                &mut raw_msgs,
                ContextBudget::local_ollama(),
                tools_hint,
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
    let use_deep_synth = opts.deep_plan
        || (ran_dag_plan && (docs.len() + messages.len() + web_sources.len() >= 4));
    let synth_model = cfg
        .ollama
        .synth_model_for(use_deep_synth, &health.available_models)
        .to_string();
    if synth_model != cfg.ollama.chat_model {
        model_label = format!("Ollama ({synth_model})");
    }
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
            next_tool_id += 1;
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
                let final_subject =
                    crate::email_compose::finalize_subject(&structured.subject, &default_subject);
                // Deterministic cleanup: drop echoed prompt labels / invented sign-offs and
                // append the configured sign-off for the sending account.
                let identity = cfg
                    .connectors
                    .resolve_send_account(reply_msg_id.as_deref(), None)
                    .map(crate::email_compose::EmailIdentity::from_config)
                    .unwrap_or_default();
                let final_body =
                    crate::email_compose::finalize_email_body(&structured.body, None, &identity)
                        .unwrap_or_default();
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

    // Axum / E-mem multi-chunk localized evidence extraction under `--deep` / `deep_plan`:
    // when the top document spans multiple matching sections (e.g., long PDFs or timelines),
    // extract verbatim facts from up to 3 non-overlapping chunks before synthesis so a 2B SLM
    // never suffers lost-in-the-middle truncation.
    if (opts.deep_plan || opts.force_llm) && !docs.is_empty() {
        let top_doc = docs[0].clone();
        let eid = next_tool_id;
        let _ = eid; // last tool id allocated on this turn
        let et0 = Instant::now();
        let short_name = std::path::Path::new(&top_doc.path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&top_doc.title)
            .to_string();
        if let Some(extracted) = extract_map::extract_multichunk_evidence(
            &top_doc,
            &effective_query,
            Some((&ollama, cfg.ollama.chat_model.as_str())),
            opts.deep_plan,
        )
        .await
        {
            on_event(AgentEvent::ToolStarted {
                id: eid,
                tool: "extract_chunks".into(),
                arg: truncate_chars(&short_name, 48),
            });
            let mode_tag = if extracted.used_llm_workers {
                "distilled"
            } else {
                "extracted"
            };
            on_event(AgentEvent::ToolFinished {
                id: eid,
                summary: format!("{} sections {mode_tag}", extracted.chunks_inspected),
                elapsed_ms: et0.elapsed().as_millis() as u64,
                ok: true,
            });
            dag_extra_evidence.push(extracted.digest);
        }
    }

    // LightMem / SimpleMem online episodic memory recall (<1ms FTS5 over consolidated `memory_facts`):
    // skipped on pure general-knowledge trivia AND pure formatting transforms so personal memory
    // never leaks into encyclopedic Q&A or pollutes KV-cached formatting turns.
    let pinned_doc_already_in_prefix = reused_pinned_doc
        && is_continuous
        && decision.mode == DialogueMode::PinDoc
        && dag_extra_evidence.is_empty()
        && !docs.is_empty()
        && memory.pinned_evidence_prefix.as_ref().is_some_and(|(sig, _)| {
            let key = format!("d:{}:{}", docs[0].path, docs[0].start_line);
            sig.split('|').any(|p| p == key)
        });
    let episodic_block = if !is_transform_turn
        && !pinned_doc_already_in_prefix
        && !crate::ai::is_general_knowledge_query(&effective_query)
    {
        match ipc_call_resilient(&DaemonRequest::SearchMemoryFacts {
            query: effective_query.clone(),
            allow_private: true,
            limit: 3,
        })
        .await
        {
            Ok(DaemonResponse::MemoryFacts { facts }) if !facts.is_empty() => {
                let mut lines = Vec::new();
                for (i, f) in facts.iter().take(3).enumerate() {
                    let dt = if f.source_date > 0 {
                        format!(" ({})", format_unix_local(f.source_date))
                    } else {
                        String::new()
                    };
                    lines.push(format!(
                        "[F{}] {}: {} = {}{}",
                        i + 1,
                        f.entity,
                        f.fact_key,
                        truncate_chars(&f.fact_value, 100),
                        dt
                    ));
                }
                let joined = truncate_chars(&lines.join("\n"), 420);
                Some(wrap_untrusted("episodic_memory", "consolidated", &joined))
            }
            _ => None,
        }
    } else {
        None
    };

    // ESPA Log-Structured Context (LSC) assembly: separate static/pinned retrieved evidence from
    // the volatile per-turn question tail so multi-turn follow-ups on the same doc/thread keep
    // `messages[0..=2]` byte-identical and achieve 10-25× faster KV-cached prefill on CPU.
    let evidence_block = crate::ai::build_evidence_context_block(
        &effective_query,
        &docs,
        &messages,
        &artifacts,
        &web_sources,
        opts.extra_context.as_deref(),
    );
    let mut extra_evidence_suffix = String::new();
    if let Some(ep) = episodic_block {
        extra_evidence_suffix.push_str("\n\n");
        extra_evidence_suffix.push_str(&ep);
    }
    if let Some(note) = build_ui_image_note(local_imgs.len(), web_images.len()) {
        extra_evidence_suffix.push_str(&note);
    }
    if !dag_extra_evidence.is_empty() {
        let joined = truncate_chars(&dag_extra_evidence.join("\n\n"), 1400);
        extra_evidence_suffix.push_str(&format!(
            "\n\nAdditional retrieved evidence from executed plan/extraction steps:\n{}",
            wrap_untrusted("plan_evidence", "local_dag", &joined)
        ));
    }
    let full_evidence = if evidence_block.is_empty() {
        extra_evidence_suffix.trim().to_string()
    } else if extra_evidence_suffix.is_empty() {
        evidence_block
    } else {
        format!("{evidence_block}{extra_evidence_suffix}")
    };

    let context_sig = {
        let mut sig_parts = Vec::new();
        for d in docs.iter().take(2) {
            sig_parts.push(format!("d:{}:{}", d.path, d.start_line));
        }
        for m in messages.iter().take(2) {
            sig_parts.push(format!("m:{}:{}", m.thread_id, m.sent_at));
        }
        for w in web_sources.iter().take(2) {
            sig_parts.push(format!("w:{}", w.url));
        }
        if !full_evidence.is_empty() {
            let ev_hash = crate::util::sha256_hex(&full_evidence);
            sig_parts.push(format!("h:{}", &ev_hash[..16]));
        }
        sig_parts.join("|")
    };

    let own_emails_csv = cfg.connectors.own_emails_csv();
    let mut tail_prompt = crate::ai::build_question_tail_prompt_grounded(
        &effective_query,
        &messages,
        cfg.connectors.whatsapp.can_send(),
        (!own_emails_csv.is_empty()).then_some(own_emails_csv.as_str()),
    );
    if !active_blueprint.is_empty() {
        let mut bp = String::from(
            "\n\nEXECUTION BLUEPRINT (internal guidance — do NOT write 'EXECUTION BLUEPRINT' or copy/repeat any instruction line below as a heading; answer directly in clean markdown, cite ONLY bracketed IDs like [D1], [M1], [W1] that actually appear in the retrieved sections above, and never invent missing facts or citation IDs):\n",
        );
        for line in active_blueprint.iter().take(5) {
            bp.push_str("- ");
            bp.push_str(&truncate_chars(line, 220));
            bp.push('\n');
        }
        tail_prompt.push_str(&bp);
    }
    if is_continuous || !memory.active_constraints.is_empty() {
        if let Some(mem_note) = memory.working_memory_note() {
            let insert_pos = tail_prompt
                .find("\n\nCurrent local date/time:")
                .or_else(|| tail_prompt.find("Current local date/time:"))
                .or_else(|| tail_prompt.find("\n\nUser question:\n"));
            if let Some(pos) = insert_pos {
                let prefix_nl = if pos == 0 { "" } else { "\n\n" };
                let suffix_nl = if pos == 0 { "\n\n" } else { "" };
                tail_prompt.insert_str(pos, &format!("{prefix_nl}{mem_note}{suffix_nl}"));
            } else {
                tail_prompt.push_str("\n\n");
                tail_prompt.push_str(&mem_note);
            }
        }
    }

    let (pinned_for_lsc, final_user_prompt): (Option<String>, String) =
        if is_transform_turn || pinned_doc_already_in_prefix {
            // Pure reformatting turn or pinned doc already covered in `pinned_evidence_prefix`:
            // keep `messages[0..=2]` byte-identical so Ollama reuses 95%+ of the KV cache!
            (
                memory
                    .pinned_evidence_prefix
                    .as_ref()
                    .map(|(_, prev_ev)| prev_ev.clone()),
                tail_prompt,
            )
        } else if !full_evidence.is_empty() {
            if is_continuous {
                match memory.pinned_evidence_prefix.as_ref() {
                    Some((prev_sig, prev_ev)) if *prev_sig == context_sig => {
                        // Exact same evidence as prior turn: reuse frozen prefix (0 re-prefill!).
                        (Some(prev_ev.clone()), tail_prompt)
                    }
                    Some((_, prev_ev)) => {
                        // Continuous turn fetched new/additional evidence: keep prior prefix frozen
                        // for KV reuse and append only the fresh evidence delta in this turn.
                        (
                            Some(prev_ev.clone()),
                            format!("Additional retrieved context for this follow-up:\n{full_evidence}\n\n{tail_prompt}"),
                        )
                    }
                    None => {
                        memory.pinned_evidence_prefix =
                            Some((context_sig.clone(), full_evidence.clone()));
                        (Some(full_evidence), tail_prompt)
                    }
                }
            } else {
                memory.pinned_evidence_prefix = Some((context_sig.clone(), full_evidence.clone()));
                (Some(full_evidence), tail_prompt)
            }
        } else if is_continuous {
            (
                memory
                    .pinned_evidence_prefix
                    .as_ref()
                    .map(|(_, prev_ev)| prev_ev.clone()),
                tail_prompt,
            )
        } else {
            (None, tail_prompt)
        };

    let mut chat_msgs = crate::ai::build_chat_messages_lsc(
        pinned_for_lsc.as_deref(),
        scoped_history,
        final_user_prompt,
    );
    let model_budget = if crate::config::OllamaConfig::is_small_model(&synth_model) {
        8_800
    } else {
        16_000
    };
    crate::ai::compact_chat_messages_to_budget(&mut chat_msgs, model_budget);
    let mut header_filter = LeadingHeaderStripFilter::default();
    let mut stream_cb = |tok: String| {
        let out = header_filter.push(&tok);
        if !out.is_empty() {
            on_event(AgentEvent::Token(out));
        }
    };
    let full = match agent_backend
        .chat_stream(&synth_model, &chat_msgs, &mut stream_cb)
        .await
    {
        Ok(text) => {
            let tail = header_filter.finish();
            if !tail.is_empty() {
                on_event(AgentEvent::Token(tail));
            }
            let synth_ms = synth_t0.elapsed().as_millis() as u64;
            if ran_dag_plan {
                on_event(AgentEvent::PlanSynthesisUpdated {
                    status: PlanStepStatus::Completed,
                    elapsed_ms: Some(synth_ms),
                });
            }
            let call_stats = ollama.take_call_stats();
            if synth_ms > 45_000 || std::env::var_os("OMAFIND_PROFILE").is_some() {
                eprintln!(
                    "[omafind] local synthesis telemetry: {}ms on {} (docs:{}, msgs:{}, web:{}) | {}",
                    synth_ms,
                    synth_model,
                    docs.len(),
                    messages.len(),
                    web_sources.len(),
                    call_stats.format_compact()
                );
            }
            let cleaned = strip_leading_blueprint_echo(&text);
            let (repaired, phantom_cites) =
                strip_phantom_citations(&cleaned, &local_sources, &web_sources);
            if !phantom_cites.is_empty() {
                eprintln!(
                    "[omafind] citation audit notice: stripped ungrounded citation(s) {:?} in answer",
                    phantom_cites
                );
            }
            repaired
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
            let default_subj = match &reply_target {
                ReplyTarget::EmailReply { reply_subject, .. } => reply_subject.as_str(),
                _ => "Follow-up",
            };
            let final_subject =
                crate::email_compose::finalize_subject(&suggested.subject, default_subj);
            let identity = cfg
                .connectors
                .resolve_send_account(reply_to.as_deref(), None)
                .map(crate::email_compose::EmailIdentity::from_config)
                .unwrap_or_default();
            let final_body =
                crate::email_compose::finalize_email_body(&suggested.body, None, &identity)
                    .unwrap_or_default();
            if !suggested.to.is_empty() && !final_body.is_empty() {
                if let Ok(DaemonResponse::DraftCreated { draft }) =
                    ipc_call_resilient(&DaemonRequest::CreateDraft {
                        connector: "email".into(),
                        to: suggested.to,
                        cc: suggested.cc,
                        subject: final_subject,
                        body: final_body,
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
    fn thread_hydration_surfaces_latest_payload_and_diffs_shared_template_boilerplate() {
        let preamble = "\
Dear Sir/Ma'am,\n\n\
Please find below the details for the delivery of your recurring order:\n\
Account ID : ORD-123456\n\
\n\
Recipient Name : Sample Recipient\n\
\n\
Registered Contact Number : 0000000000\n\
\n\
Secondary Contact Name : Sample Caregiver\n\
\n\
Secondary Contact Relation : Family\n\
\n\
Secondary Contact Number : 1111111111\n\
\n";
        assert!(
            preamble.chars().count() > 280,
            "preamble must exceed the old 280-char cutoff"
        );
        let mk_msg = |idx: i64, cycle: usize, date: &str| MessageRecord {
            id: format!("em_c{cycle}"),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t_order".into(),
            sender: "orders@example.org".into(),
            recipients: vec!["me@user.example".into()],
            subject: "Order Delivery Details".into(),
            sent_at: 1_790_000_000 + idx * 86_400,
            sensitivity: "private_local".into(),
            body_text: format!(
                "{preamble}Sequence Number : {cycle} of 35\n\nDelivery Date : {date}\n\nThank you."
            ),
            attachments: vec![],
            archived: false,
            mail_category: String::new(),
            category_reason: String::new(),
            envelope_json: String::new(),
        };
        let thread = vec![
            mk_msg(1, 13, "2026-10-05"),
            mk_msg(2, 14, "2026-10-26"),
            mk_msg(3, 15, "2026-11-14"),
            mk_msg(4, 16, "2026-12-07"),
        ];
        let mut hit = MessageHit {
            id: "em_c16".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t_order".into(),
            sender: "orders@example.org".into(),
            subject: "Order Delivery Details".into(),
            sent_at: 0,
            sensitivity: "private_local".into(),
            snippet: String::new(),
            attachments: vec![],
            score: 10.0,
            archived: false,
            mail_category: String::new(),
        };

        hydrate_thread_into_hit(&mut hit, &thread, "me@user.example");
        assert!(hit.snippet.starts_with("[LATEST "), "newest message must come first");
        let capped: String = hit.snippet.chars().take(1300).collect();
        assert!(
            capped.contains("Sequence Number : 16 of 35"),
            "latest payload must survive downstream 1300-char cap: {capped}"
        );
        assert!(
            capped.contains("Sequence Number : 15 of 35"),
            "prior message diff must surface after stripping shared header: {capped}"
        );
        assert!(
            capped.contains("Sequence Number : 14 of 35"),
            "older sibling diff should remain visible: {capped}"
        );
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
    fn react_seed_messages_freeze_system_prefix_and_move_volatile_tail() {
        let hist = vec![("q1".to_string(), "a1".to_string())];
        let m1 = build_react_seed_messages(Some("MEMORY A".into()), &hist, "PROMPT".into(), true);
        let m2 = build_react_seed_messages(Some("MEMORY B".into()), &hist, "PROMPT".into(), true);
        assert_eq!(m1[0]["content"], m2[0]["content"], "system prefix must stay byte-identical");
        assert!(!m1[0]["content"].as_str().unwrap().contains("Current local date/time"));
        assert!(!m1[0]["content"].as_str().unwrap().contains("MEMORY A"));
        assert!(m1.last().unwrap()["content"].as_str().unwrap().contains("MEMORY A"));
        assert!(m2.last().unwrap()["content"].as_str().unwrap().contains("MEMORY B"));
        assert_eq!(
            m1.last().unwrap()["content"].as_str().unwrap().matches("Current local date/time:").count(),
            1
        );

        // When user_prompt already carries the trailing timestamp (from build_user_context_prompt),
        // build_react_seed_messages must NOT emit a duplicate timestamp.
        let with_ts = "evidence\n\nCurrent local date/time: 2026-12-20 00:00\n\nUser question:\nhi";
        let m3 = build_react_seed_messages(Some("MEMORY C".into()), &hist, with_ts.into(), true);
        assert_eq!(
            m3.last().unwrap()["content"].as_str().unwrap().matches("Current local date/time:").count(),
            1
        );
    }

    #[test]
    fn strip_leading_blueprint_echo_removes_header_without_touching_prose() {
        assert_eq!(
            strip_leading_blueprint_echo("## EXECUTION BLUEPRINT\n\nAnswer body [D1]."),
            "Answer body [D1]."
        );
        assert_eq!(
            strip_leading_blueprint_echo("**EXECUTION BLUEPRINT:**\nActual answer."),
            "Actual answer."
        );
        assert_eq!(
            strip_leading_blueprint_echo("Normal answer mentioning execution blueprint inline."),
            "Normal answer mentioning execution blueprint inline."
        );

        // Streaming LeadingHeaderStripFilter suppresses echoed header LIVE across arbitrary chunks.
        let mut f = LeadingHeaderStripFilter::default();
        let mut streamed = String::new();
        for ch in ["## ", "EXECUTION ", "BLUEPRINT\n", "\n", "Cycle 16 ", "[M1]."] {
            streamed.push_str(&f.push(ch));
        }
        streamed.push_str(&f.finish());
        assert_eq!(streamed, "Cycle 16 [M1].");

        // Normal prose releases immediately without waiting for newline.
        let mut f2 = LeadingHeaderStripFilter::default();
        assert_eq!(f2.push("The "), "The ");
        assert_eq!(f2.push("answer."), "answer.");
        assert_eq!(f2.finish(), "");
    }

    #[test]
    fn strip_phantom_citations_removes_only_ungrounded_ids() {
        let local = vec![SourceRef {
            cite: "M1".into(),
            kind: crate::sources::SourceKind::Mail,
            title: "Order".into(),
            subtitle: "kiran".into(),
            target: "t1".into(),
            line: None,
        }];
        let (repaired, phantom) = strip_phantom_citations(
            "Cycle 16 [M1] and not in web [W1] or [D9].",
            &local,
            &[],
        );
        assert_eq!(phantom, vec!["W1".to_string(), "D9".to_string()]);
        assert!(repaired.contains("[M1]"), "valid citation must stay: {repaired}");
        assert!(!repaired.contains("[W1]") && !repaired.contains("[D9]"));
    }

    #[test]
    fn demotes_incidental_code_docs_on_non_code_queries_only() {
        let mk_doc = |path: &str, stype: &str| DocumentHit {
            path: path.into(),
            title: path.into(),
            source_type: stype.into(),
            sensitivity: "workspace".into(),
            start_line: 1,
            end_line: 20,
            snippet: "biologic cycle".into(),
            score: 1.0,
        };
        let mut docs = vec![
            mk_doc("/ws/omafind/src/email_text.rs", "code"),
            mk_doc("/ws/notes/Health.md", "markdown"),
        ];
        demote_incidental_code_docs_for_non_code_query(
            "what was the latest cycle number of biologic infusions for jordan taylor?",
            &mut docs,
            &[],
        );
        assert_eq!(docs.len(), 1);
        assert!(docs[0].path.ends_with("Health.md"));

        // Explicit code queries keep code files intact.
        let mut code_docs = vec![
            mk_doc("/ws/omafind/src/email_text.rs", "code"),
            mk_doc("/ws/notes/Health.md", "markdown"),
        ];
        demote_incidental_code_docs_for_non_code_query(
            "how does email_text.rs split quoted replies?",
            &mut code_docs,
            &[],
        );
        assert_eq!(code_docs.len(), 2);
    }

    #[test]
    fn intent_scoped_tool_schemas_prune_triage_and_constraint_ledger_persists() {
        let doc_tools = tool_schemas_for_query("summarize architecture_notes.md", true, false, false);
        assert!(
            !doc_tools
                .iter()
                .any(|t| t["function"]["name"] == "mail_triage"),
            "mail_triage should be omitted on non-triage queries"
        );
        let inbox_tools = tool_schemas_for_query("show my inbox digest and receipts", true, false, false);
        assert!(inbox_tools
            .iter()
            .any(|t| t["function"]["name"] == "mail_triage"));

        let mut mem = ConversationMemory::default();
        mem.record_user_constraints("Always reply in concise bullets and only check Gmail.");
        for i in 0..14 {
            mem.record_turn(&format!("q{i}"), &format!("a{i}"));
        }
        // Step-2 eviction keeps turns.len() <= 12 and even-aligned.
        assert!(mem.turns.len() <= 12);
        assert_eq!(mem.turns.len() % 2, 0);
        // Persistent constraint ledger survives history evictions and topic shifts!
        mem.reset_focus_for_topic_shift();
        let note = mem.working_memory_note().expect("constraints must persist");
        assert!(note.contains("Always reply in concise bullets"));
    }

    #[test]
    fn repair_tool_call_args_coerces_strings_enums_and_email_recipients() {
        let raw = ToolCallSpec {
            id: "t1".into(),
            name: "search_messages".into(),
            arguments: json!({
                "query": "  invoice  ",
                "connector": " Email ",
                "limit": "99"
            }),
        };
        let rep = tools::repair_tool_call_args(&raw);
        assert_eq!(rep.arguments["query"], "invoice");
        assert_eq!(rep.arguments["connector"], "email");
        assert_eq!(rep.arguments["limit"], 8);

        let float_limit = ToolCallSpec {
            id: "t1b".into(),
            name: "mail_triage".into(),
            arguments: json!({ "mode": "Digest", "limit": 12.0, "since_days": "0" }),
        };
        let rep_f = tools::repair_tool_call_args(&float_limit);
        assert_eq!(rep_f.arguments["mode"], "digest");
        assert_eq!(rep_f.arguments["limit"], 12);
        assert_eq!(rep_f.arguments["since_days"], 1);

        let draft = ToolCallSpec {
            id: "t2".into(),
            name: "create_email_draft".into(),
            arguments: json!({
                "to": "alice@example.com, bob@example.com",
                "subject": "Hi",
                "body": "Body"
            }),
        };
        let rep_d = tools::repair_tool_call_args(&draft);
        assert_eq!(rep_d.arguments["to"], json!(["alice@example.com", "bob@example.com"]));

        let json_str_draft = ToolCallSpec {
            id: "t3".into(),
            name: "create_email_draft".into(),
            arguments: json!({
                "to": "[\"carol@example.com\"]",
                "subject": "Hi",
                "body": "Body"
            }),
        };
        assert_eq!(
            tools::repair_tool_call_args(&json_str_draft).arguments["to"],
            json!(["carol@example.com"])
        );

        let wrapped_draft = ToolCallSpec {
            id: "t4".into(),
            name: "create_email_draft".into(),
            arguments: json!({
                "to": { "items": ["dave@example.com"] },
                "subject": "Hi",
                "body": "Body"
            }),
        };
        assert_eq!(
            tools::repair_tool_call_args(&wrapped_draft).arguments["to"],
            json!(["dave@example.com"])
        );
    }

    #[test]
    fn user_context_prompt_puts_timestamp_after_evidence_and_balances_tight_docs() {
        let docs: Vec<DocumentHit> = (0..4)
            .map(|i| DocumentHit {
                title: format!("doc{i}.rs"),
                path: format!("/tmp/doc{i}.rs"),
                snippet: "a".repeat(2000),
                score: 1.0,
                start_line: 1,
                end_line: 100,
                source_type: "file".into(),
                sensitivity: "workspace".into(),
            })
            .collect();
        let web = vec![WebSource {
            title: "W".into(),
            url: "https://example.com".into(),
            content: "web text".into(),
            score: 0.9,
        }];
        let p = crate::ai::build_user_context_prompt("compare", &docs, &[], &[], &web, None);
        let d1_pos = p.find("[D1]").unwrap();
        let ts_pos = p.find("Current local date/time:").unwrap();
        assert!(ts_pos > d1_pos, "timestamp must trail retrieved evidence for KV cache stability");
        let d4_pos = p.find("[D4]").unwrap();
        let d4_end = p[d4_pos..].find("\n\n").map(|off| d4_pos + off).unwrap();
        let d4_slice = &p[d4_pos..d4_end];
        // Tight mode now allocates 380 chars to [D4] (up from 260) while keeping total budget unchanged.
        assert!(d4_slice.len() >= 380, "expected >=380 chars for [D4], got {}", d4_slice.len());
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
        let mut outcome = ToolCallOutcome {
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

        ctx.merge_outcome(&mut outcome);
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
