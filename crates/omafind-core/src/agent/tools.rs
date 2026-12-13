//! Typed tool schemas, canonical per-turn memoization, timeouts, and parallel batch dispatch.

use crate::ai::{
    build_web_deidentify_clues, extract_email_address, search_tavily, WebSource,
};
use crate::config::OmafindConfig;
use crate::db::{extract_priority_terms, DocumentHit, DraftRecord, MessageHit};
use crate::ipc::{DaemonRequest, DaemonResponse};
use crate::ollama::ToolCallSpec;
use crate::redact::{redact_secrets, wrap_untrusted};
use crate::util::format_unix_local;
use crate::vault::AiCredentials;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};
use tokio::task::JoinSet;

use super::context::normalize_doc_body_for_llm;
use super::memory::{hydrate_thread_into_hit, push_front_unique, ConversationMemory};
use super::types::{
    append_message_sources, format_local_sources, ipc_call_resilient, truncate_chars, AgentEvent,
    SourceRef,
};

const LOCAL_TOOL_TIMEOUT: Duration = Duration::from_secs(12);
const WEB_TOOL_TIMEOUT: Duration = Duration::from_secs(18);

pub(crate) fn tool_schemas(allow_private: bool, has_tavily: bool, allow_draft: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Search indexed local documents, notes, PDFs, and code files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search keywords or filename" },
                        "path_prefix": { "type": "string", "description": "Optional folder prefix filter" },
                        "limit": { "type": "integer", "description": "Max hits (1-8)" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_document",
                "description": "Read lines from an indexed local file path returned by search_documents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute path to file" },
                        "start_line": { "type": "integer", "description": "1-based start line" }
                    },
                    "required": ["path"]
                }
            }
        }),
    ];

    if allow_private {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "search_contacts",
                "description": "Resolve a person's name, nickname, handle, or email across Email and WhatsApp.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Name, handle, email, or alias" }
                    },
                    "required": ["query"]
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "search_messages",
                "description": "Search local synced emails and WhatsApp messages.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords (optional if sender provided)" },
                        "sender": { "type": "string", "description": "Person name, email, or WhatsApp handle" },
                        "connector": { "type": "string", "enum": ["email", "whatsapp"] },
                        "limit": { "type": "integer", "description": "Max hits (1-8)" }
                    }
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_thread",
                "description": "Read full messages inside an email or WhatsApp thread_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "thread_id": { "type": "string" },
                        "max_messages": { "type": "integer" }
                    },
                    "required": ["thread_id"]
                }
            }
        }));
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "mail_triage",
                "description": "Zero-LLM email intelligence: generate high-signal mail digest, list human emails awaiting reply, list recent receipts/invoices, or report inbox hygiene stats.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["digest", "await_reply", "receipts", "stats"] },
                        "since_days": { "type": "integer", "description": "Lookback window in days (default 7 for digest/receipts, 30 for await_reply)" },
                        "limit": { "type": "integer", "description": "Max items per section (1-12)" }
                    },
                    "required": ["mode"]
                }
            }
        }));
        if allow_draft {
            tools.push(json!({
                "type": "function",
                "function": {
                    "name": "create_email_draft",
                    "description": "Create a local email draft for user review (never sends automatically).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "to": { "type": "array", "items": { "type": "string" } },
                            "subject": { "type": "string" },
                            "body": { "type": "string" }
                        },
                        "required": ["to", "subject", "body"]
                    }
                }
            }));
        }
    }

    if has_tavily {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the public web for up-to-date facts (never include personal/private PII).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "De-identified public web query" }
                    },
                    "required": ["query"]
                }
            }
        }));
    }

    tools
}

pub(crate) fn summarize_tool_arg(call: &ToolCallSpec) -> String {
    for key in ["query", "sender", "path", "thread_id", "subject", "mode"] {
        if let Some(v) = call.arguments.get(key).and_then(Value::as_str) {
            if !v.trim().is_empty() {
                return truncate_chars(v.trim(), 48);
            }
        }
    }
    String::new()
}

/// Canonical JSON serializer sorting map keys so semantically identical tool args produce
/// identical dedup keys regardless of LLM key emission order.
pub fn canonical_tool_key(name: &str, args: &Value) -> String {
    fn sort_json(v: &Value) -> Value {
        match v {
            Value::Object(map) => {
                let mut sorted = BTreeMap::new();
                for (k, val) in map {
                    sorted.insert(k.clone(), sort_json(val));
                }
                let mut out = serde_json::Map::new();
                for (k, val) in sorted {
                    out.insert(k, val);
                }
                Value::Object(out)
            }
            Value::Array(arr) => Value::Array(arr.iter().map(sort_json).collect()),
            Value::String(s) => Value::String(s.trim().to_string()),
            other => other.clone(),
        }
    }
    format!("{name}:{}", sort_json(args))
}

pub(crate) fn is_mutating_tool(name: &str) -> bool {
    name == "create_email_draft"
}

/// Immutable per-dispatch snapshot passed cleanly across concurrent `JoinSet` tasks.
#[derive(Clone)]
pub(crate) struct ToolDispatchEnv {
    pub original_query: String,
    pub own_email: String,
    pub tavily_api_key: Option<String>,
    pub web_search_max_results: usize,
    pub allow_private: bool,
    pub allow_draft: bool,
    pub wants_images: bool,
    pub verified_recipients: Vec<String>,
}

/// Mutable harness state updated deterministically after each concurrent batch completes.
pub(crate) struct ToolExecCtx<'a> {
    pub cfg: &'a OmafindConfig,
    pub creds: &'a AiCredentials,
    pub original_query: String,
    pub allow_private: bool,
    pub allow_draft: bool,
    pub wants_images: bool,
    pub verified_recipients: Vec<String>,
    pub docs: Vec<DocumentHit>,
    pub messages: Vec<MessageHit>,
    pub local_sources: Vec<SourceRef>,
    pub web_sources: Vec<WebSource>,
    pub web_images: Vec<String>,
    pub dedup_cache: HashMap<String, ToolCallOutcome>,
    pub executed_web_queries: HashSet<String>,
    pub created_draft: Option<DraftRecord>,
    pub memory: &'a mut ConversationMemory,
}

impl<'a> ToolExecCtx<'a> {
    pub fn snapshot_env(&self) -> ToolDispatchEnv {
        ToolDispatchEnv {
            original_query: self.original_query.clone(),
            own_email: self.cfg.connectors.own_emails_csv(),
            tavily_api_key: self.creds.tavily_api_key.clone(),
            web_search_max_results: self.cfg.ai.web_search_max_results,
            allow_private: self.allow_private,
            allow_draft: self.allow_draft,
            wants_images: self.wants_images,
            verified_recipients: self.verified_recipients.clone(),
        }
    }

    pub fn merge_outcome(&mut self, outcome: &ToolCallOutcome) {
        if !outcome.docs.is_empty() {
            for d in &outcome.docs {
                if !self
                    .docs
                    .iter()
                    .any(|e| e.path == d.path && e.start_line == d.start_line)
                {
                    self.docs.push(d.clone());
                }
            }
            self.docs.truncate(10);
            self.memory.record_entities(&outcome.docs, &[], None);
        }
        if !outcome.messages.is_empty() {
            for m in &outcome.messages {
                if !self
                    .messages
                    .iter()
                    .any(|e| e.id == m.id || (!m.thread_id.is_empty() && e.thread_id == m.thread_id))
                {
                    self.messages.push(m.clone());
                }
            }
            self.messages.truncate(10);
            let own_emails = self.cfg.connectors.own_emails_csv();
            self.memory.record_entities_with_self(
                &[],
                &outcome.messages,
                None,
                &own_emails,
            );
        }
        for c in &outcome.active_contacts {
            push_front_unique(&mut self.memory.active_contacts, c.clone(), 5);
        }
        for p in &outcome.active_docs {
            push_front_unique(&mut self.memory.active_docs, p.clone(), 5);
        }
        for addr in &outcome.verified_recipients {
            if !self
                .verified_recipients
                .iter()
                .any(|v| v.eq_ignore_ascii_case(addr))
            {
                self.verified_recipients.push(addr.clone());
            }
        }
        for src in &outcome.local_sources {
            if !self.local_sources.iter().any(|e| e.same_item(src)) {
                let mut renumbered = src.clone();
                if renumbered.kind.is_file() {
                    let d_idx = self.local_sources.iter().filter(|s| s.kind.is_file()).count() + 1;
                    renumbered.cite = format!("D{d_idx}");
                } else {
                    let m_idx = self.local_sources.iter().filter(|s| !s.kind.is_file()).count() + 1;
                    renumbered.cite = format!("M{m_idx}");
                }
                self.local_sources.push(renumbered);
            }
        }
        for w in &outcome.web_sources {
            if !self.web_sources.iter().any(|e| e.url == w.url) {
                self.web_sources.push(w.clone());
            }
        }
        for img in &outcome.web_images {
            if self.web_images.len() < 4 && !self.web_images.contains(img) {
                self.web_images.push(img.clone());
            }
        }
        if let Some(ref dr) = outcome.created_draft {
            self.memory.last_draft_id = Some(dr.draft_id.clone());
            self.created_draft = Some(dr.clone());
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ToolCallOutcome {
    pub observation: String,
    pub ui_summary: String,
    pub ok: bool,
    pub docs: Vec<DocumentHit>,
    pub messages: Vec<MessageHit>,
    pub web_sources: Vec<WebSource>,
    pub web_images: Vec<String>,
    pub active_contacts: Vec<String>,
    pub active_docs: Vec<String>,
    pub verified_recipients: Vec<String>,
    pub local_sources: Vec<SourceRef>,
    pub created_draft: Option<DraftRecord>,
}

/// Output of running a batch of `tool_calls` emitted in one LLM turn.
pub(crate) struct BatchExecResult {
    /// Aligned 1:1 with `calls`: `(call_id, tool_name, observation)` for feeding back to the LLM.
    pub observations: Vec<(String, String, String)>,
    /// True when every non-mutating call in the batch already existed in `dedup_cache`.
    pub all_cached: bool,
}

/// Executes a batch of tool calls concurrently (bounded by `JoinSet`), using canonical dedup cache
/// and per-tool timeouts, while emitting clean ordered `ToolStarted`/`ToolFinished` UI events.
pub(crate) async fn execute_tool_batch<F>(
    calls: &[ToolCallSpec],
    ctx: &mut ToolExecCtx<'_>,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> BatchExecResult
where
    F: FnMut(AgentEvent) + Send,
{
    let mut observations: Vec<Option<(String, String, String)>> = vec![None; calls.len()];
    let mut cache_hits = 0usize;
    let mut batch_seen_keys: HashSet<String> = HashSet::new();
    let mut batch_web_queries: HashSet<String> = HashSet::new();
    let mut pending_indices: Vec<(usize, usize, ToolCallSpec, String, Option<String>, Instant)> =
        Vec::new();
    let env = ctx.snapshot_env();

    for (idx, call) in calls.iter().enumerate() {
        let tid = *next_tool_id;
        *next_tool_id += 1;
        let started = Instant::now();
        on_event(AgentEvent::ToolStarted {
            id: tid,
            tool: call.name.clone(),
            arg: summarize_tool_arg(call),
        });

        let ckey = canonical_tool_key(&call.name, &call.arguments);
        if !is_mutating_tool(&call.name) {
            if let Some(cached) = ctx.dedup_cache.get(&ckey).cloned() {
                cache_hits += 1;
                let obs = format!(
                    "{}\n[note: exact duplicate tool call served from turn cache — synthesize or refine query]",
                    cached.observation
                );
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: format!("{} (cached)", cached.ui_summary),
                    elapsed_ms: 0,
                    ok: cached.ok,
                });
                observations[idx] = Some((call.id.clone(), call.name.clone(), obs));
                continue;
            }
            if !batch_seen_keys.insert(ckey.clone()) {
                cache_hits += 1;
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "deduped".into(),
                    elapsed_ms: 0,
                    ok: true,
                });
                observations[idx] = Some((
                    call.id.clone(),
                    call.name.clone(),
                    "Duplicate tool call inside the same batch omitted.".into(),
                ));
                continue;
            }
        }

        let mut web_key: Option<String> = None;
        if call.name == "search_web" {
            let q = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let norm_q = redact_secrets(q)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            if !norm_q.is_empty() {
                if ctx.executed_web_queries.contains(&norm_q) || !batch_web_queries.insert(norm_q.clone())
                {
                    cache_hits += 1;
                    on_event(AgentEvent::ToolFinished {
                        id: tid,
                        summary: "cached".into(),
                        elapsed_ms: 0,
                        ok: true,
                    });
                    observations[idx] = Some((
                        call.id.clone(),
                        call.name.clone(),
                        "This exact web query was already searched above; use existing [W1..] web sources."
                            .into(),
                    ));
                    continue;
                }
                web_key = Some(norm_q);
            }
        }

        pending_indices.push((idx, tid, call.clone(), ckey, web_key, started));
    }

    let mut pending_meta: HashMap<usize, (usize, Instant)> = HashMap::new();
    let mut join_set: JoinSet<(usize, usize, String, Option<String>, Instant, ToolCallOutcome)> =
        JoinSet::new();
    for (idx, tid, call, ckey, web_key, started) in pending_indices {
        pending_meta.insert(idx, (tid, started));
        let env_c = env.clone();
        join_set.spawn(async move {
            let outcome = execute_single_tool_with_timeout(&call, &env_c).await;
            (idx, tid, ckey, web_key, started, outcome)
        });
    }

    // Collect concurrent results, then merge into `ctx` in deterministic input index order.
    let mut completed: BTreeMap<usize, (usize, String, Option<String>, u64, ToolCallOutcome)> =
        BTreeMap::new();
    while let Some(joined) = join_set.join_next().await {
        let Ok((idx, tid, ckey, web_key, started, outcome)) = joined else {
            continue;
        };
        let elapsed_ms = started.elapsed().as_millis() as u64;
        pending_meta.remove(&idx);
        on_event(AgentEvent::ToolFinished {
            id: tid,
            summary: outcome.ui_summary.clone(),
            elapsed_ms,
            ok: outcome.ok,
        });
        completed.insert(idx, (tid, ckey, web_key, elapsed_ms, outcome));
    }
    // Emit failure notifications for any task that panicked/aborted so UI never stays Running.
    for (_idx, (tid, started)) in pending_meta {
        on_event(AgentEvent::ToolFinished {
            id: tid,
            summary: "tool task aborted".into(),
            elapsed_ms: started.elapsed().as_millis() as u64,
            ok: false,
        });
    }

    for (idx, (_tid, ckey, web_key, _elapsed, outcome)) in completed {
        ctx.merge_outcome(&outcome);
        if outcome.ok {
            if let Some(wk) = web_key {
                ctx.executed_web_queries.insert(wk);
            }
            if !is_mutating_tool(&calls[idx].name) {
                ctx.dedup_cache.insert(ckey, outcome.clone());
            }
        }
        observations[idx] = Some((
            calls[idx].id.clone(),
            calls[idx].name.clone(),
            outcome.observation,
        ));
    }

    let final_obs = observations
        .into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.unwrap_or_else(|| {
                (
                    calls[i].id.clone(),
                    calls[i].name.clone(),
                    "Tool execution aborted unexpectedly.".into(),
                )
            })
        })
        .collect();

    BatchExecResult {
        observations: final_obs,
        all_cached: !calls.is_empty() && cache_hits == calls.len(),
    }
}

async fn execute_single_tool_with_timeout(
    call: &ToolCallSpec,
    env: &ToolDispatchEnv,
) -> ToolCallOutcome {
    let limit = if call.name == "search_web" {
        WEB_TOOL_TIMEOUT
    } else {
        LOCAL_TOOL_TIMEOUT
    };
    match tokio::time::timeout(limit, execute_single_tool(call, env)).await {
        Ok(res) => res,
        Err(_) => ToolCallOutcome {
            observation: format!(
                "Tool '{}' timed out after {}s; proceed with available evidence or refine.",
                call.name,
                limit.as_secs()
            ),
            ui_summary: "timed out".into(),
            ok: false,
            ..Default::default()
        },
    }
}

async fn execute_single_tool(call: &ToolCallSpec, env: &ToolDispatchEnv) -> ToolCallOutcome {
    match call.name.as_str() {
        "search_contacts" if env.allow_private => {
            let q = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            exec_search_contacts(q, 5).await
        }
        "search_messages" if env.allow_private => {
            let q = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let sender = call
                .arguments
                .get("sender")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"));
            let connector = call
                .arguments
                .get("connector")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| matches!(*s, "email" | "whatsapp"));
            let limit = call
                .arguments
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 8) as usize;
            exec_search_messages_tool(q, sender, connector, limit, &env.original_query).await
        }
        "get_thread" if env.allow_private => {
            let thread_id = call
                .arguments
                .get("thread_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let max_messages = call
                .arguments
                .get("max_messages")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 10) as usize;
            exec_get_thread_tool(thread_id, max_messages, &env.own_email).await
        }
        "search_documents" => {
            let q = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let path_prefix = call
                .arguments
                .get("path_prefix")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"));
            let limit = call
                .arguments
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 8) as usize;
            exec_search_documents_tool(q, path_prefix, env.allow_private, limit).await
        }
        "read_document" => {
            let path = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let start_line = call
                .arguments
                .get("start_line")
                .and_then(Value::as_u64)
                .map(|n| n.max(1) as usize);
            exec_read_document_tool(path, start_line, env.allow_private).await
        }
        "search_web" => {
            let Some(ref key) = env.tavily_api_key else {
                return ToolCallOutcome {
                    observation: "Web search unavailable (no Tavily key configured).".into(),
                    ui_summary: "no key".into(),
                    ok: false,
                    ..Default::default()
                };
            };
            let q = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let clean_q = redact_secrets(q);
            exec_search_web_raw(key, &clean_q, env.web_search_max_results, env.wants_images).await
        }
        "create_email_draft" if env.allow_private && env.allow_draft => {
            let mut to: Vec<String> = call
                .arguments
                .get("to")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().to_string())
                        .collect()
                })
                .unwrap_or_default();
            to.retain(|addr| {
                env.verified_recipients
                    .iter()
                    .any(|v| v.eq_ignore_ascii_case(addr))
            });
            if to.is_empty() {
                return ToolCallOutcome {
                    observation:
                        "Blocked: recipient email was not verified in retrieved messages or user prompt."
                            .into(),
                    ui_summary: "unverified to".into(),
                    ok: false,
                    ..Default::default()
                };
            }
            let subject = call
                .arguments
                .get("subject")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let body = call
                .arguments
                .get("body")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            match ipc_call_resilient(&DaemonRequest::CreateDraft {
                connector: "email".into(),
                to,
                cc: Vec::new(),
                subject: subject.clone(),
                body,
                attachments: Vec::new(),
                reply_to_message_id: None,
            })
            .await
            {
                Ok(DaemonResponse::DraftCreated { draft }) => {
                    let id = draft.draft_id.clone();
                    ToolCallOutcome {
                        observation: format!("Created draft {id} ({subject})."),
                        ui_summary: format!("draft {id}"),
                        ok: true,
                        created_draft: Some(draft),
                        ..Default::default()
                    }
                }
                Ok(DaemonResponse::Error { message }) | Err(message) => ToolCallOutcome {
                    observation: format!("Draft error: {message}"),
                    ui_summary: "error".into(),
                    ok: false,
                    ..Default::default()
                },
                _ => ToolCallOutcome {
                    observation: "Unexpected daemon response".into(),
                    ui_summary: "error".into(),
                    ok: false,
                    ..Default::default()
                },
            }
        }
        "mail_triage" if env.allow_private => {
            let mode = call
                .arguments
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("digest");
            let default_days = if mode == "await_reply" { 30 } else { 7 };
            let since_days = call
                .arguments
                .get("since_days")
                .and_then(Value::as_u64)
                .unwrap_or(default_days)
                .clamp(1, 365) as u32;
            let limit = call
                .arguments
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 12) as usize;
            match run_mail_triage_query(mode, since_days, limit).await {
                Ok((text, summary, hits)) => {
                    let mut sources = Vec::new();
                    append_message_sources(&mut sources, &hits);
                    ToolCallOutcome {
                        observation: wrap_untrusted(
                            "mail_triage",
                            "index",
                            &truncate_chars(&text, 1600),
                        ),
                        ui_summary: summary,
                        ok: true,
                        messages: hits,
                        local_sources: sources,
                        ..Default::default()
                    }
                }
                Err(message) => ToolCallOutcome {
                    observation: format!("Error: {message}"),
                    ui_summary: "error".into(),
                    ok: false,
                    ..Default::default()
                },
            }
        }
        other => ToolCallOutcome {
            observation: format!("Tool '{other}' is not permitted in this privacy scope."),
            ui_summary: "blocked".into(),
            ok: false,
            ..Default::default()
        },
    }
}

pub(crate) async fn exec_search_contacts(query: &str, limit: usize) -> ToolCallOutcome {
    match ipc_call_resilient(&DaemonRequest::ListContacts {
        query: query.to_string(),
        limit,
    })
    .await
    {
        Ok(DaemonResponse::ContactsList { contacts }) => {
            if contacts.is_empty() {
                return ToolCallOutcome {
                    observation: "No matching contacts found.".into(),
                    ui_summary: "0 contacts".into(),
                    ok: true,
                    ..Default::default()
                };
            }
            let summary = format!("{} contact(s)", contacts.len());
            let mut active_contacts = Vec::new();
            let mut out = String::new();
            for c in contacts.iter().take(limit) {
                active_contacts.push(c.display_name.clone());
                out.push_str(&format!(
                    "- {} | channels: [{}] | emails: [{}] | handles: [{}] | msgs: {}\n",
                    c.display_name,
                    c.channels.join(", "),
                    c.emails.join(", "),
                    c.handles.join(", "),
                    c.message_count
                ));
            }
            ToolCallOutcome {
                observation: truncate_chars(&out, 1100),
                ui_summary: summary,
                ok: true,
                active_contacts,
                ..Default::default()
            }
        }
        Ok(DaemonResponse::Error { message }) | Err(message) => ToolCallOutcome {
            observation: format!("Error: {message}"),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
        _ => ToolCallOutcome {
            observation: "Unexpected daemon response".into(),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

pub(crate) async fn search_messages_with_recovery(
    query: &str,
    sender: Option<&str>,
    connector: Option<&str>,
    limit: usize,
    original_query: &str,
) -> Result<Vec<MessageHit>, String> {
    let q = query.trim().to_string();
    let sender_owned = sender.map(str::to_string);
    let connector_owned = connector.map(str::to_string);

    let mut hits = match ipc_call_resilient(&DaemonRequest::SearchMessages {
        query: q.clone(),
        connector: connector_owned.clone(),
        sender: sender_owned.clone(),
        since_ts: None,
        archived: None,
        allow_private: true,
        limit,
    })
    .await
    {
        Ok(DaemonResponse::MessageResults { hits }) => hits,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(err) => return Err(err),
        _ => Vec::new(),
    };

    if hits.is_empty() && sender_owned.is_some() && !q.is_empty() {
        if let Ok(DaemonResponse::MessageResults { hits: retry }) =
            ipc_call_resilient(&DaemonRequest::SearchMessages {
                query: String::new(),
                connector: connector_owned.clone(),
                sender: sender_owned.clone(),
                since_ts: None,
                archived: None,
                allow_private: true,
                limit,
            })
            .await
        {
            hits = retry;
        }
    }

    if hits.is_empty() {
        if let Some(ref s_name) = sender_owned {
            if let Ok(DaemonResponse::ContactsList { contacts }) =
                ipc_call_resilient(&DaemonRequest::ListContacts {
                    query: s_name.clone(),
                    limit: 3,
                })
                .await
            {
                if let Some(best) = contacts.first() {
                    if let Ok(DaemonResponse::MessageResults { hits: retry }) =
                        ipc_call_resilient(&DaemonRequest::SearchMessages {
                            query: String::new(),
                            connector: connector_owned.clone(),
                            sender: Some(best.display_name.clone()),
                            since_ts: None,
                            archived: None,
                            allow_private: true,
                            limit,
                        })
                        .await
                    {
                        hits = retry;
                    }
                }
            }
        }
    }

    if query_wants_latest(original_query) {
        let mut recency_hits: Vec<MessageHit> = Vec::new();
        if let Some(ref s_name) = sender_owned {
            if !q.is_empty() {
                if let Ok(DaemonResponse::MessageResults { hits: latest }) =
                    ipc_call_resilient(&DaemonRequest::SearchMessages {
                        query: String::new(),
                        connector: connector_owned.clone(),
                        sender: Some(s_name.clone()),
                        since_ts: None,
                        archived: None,
                        allow_private: true,
                        limit: 4,
                    })
                    .await
                {
                    recency_hits = latest;
                }
            }
        } else {
            for term in extract_priority_terms(original_query).into_iter().take(2) {
                if let Ok(DaemonResponse::ContactsList { contacts }) =
                    ipc_call_resilient(&DaemonRequest::ListContacts {
                        query: term,
                        limit: 1,
                    })
                    .await
                {
                    if let Some(best) = contacts.first().filter(|c| c.match_score >= 6.0) {
                        if let Ok(DaemonResponse::MessageResults { hits: latest }) =
                            ipc_call_resilient(&DaemonRequest::SearchMessages {
                                query: String::new(),
                                connector: connector_owned.clone(),
                                sender: Some(best.display_name.clone()),
                                since_ts: None,
                                archived: None,
                                allow_private: true,
                                limit: 4,
                            })
                            .await
                        {
                            recency_hits = latest;
                            break;
                        }
                    }
                }
            }
        }
        if !recency_hits.is_empty() {
            let mut merged = Vec::with_capacity(limit);
            let mut seen_tids = HashSet::new();
            for m in recency_hits.into_iter().chain(hits) {
                if seen_tids.insert(m.thread_id.clone()) {
                    merged.push(m);
                    if merged.len() >= limit {
                        break;
                    }
                }
            }
            hits = merged;
        }
    }

    Ok(hits)
}

async fn exec_search_messages_tool(
    query: &str,
    sender: Option<&str>,
    connector: Option<&str>,
    limit: usize,
    original_query: &str,
) -> ToolCallOutcome {
    match search_messages_with_recovery(query, sender, connector, limit, original_query).await {
        Ok(hits) => {
            if hits.is_empty() {
                return ToolCallOutcome {
                    observation: "No matching messages found.".into(),
                    ui_summary: "0 messages".into(),
                    ok: true,
                    ..Default::default()
                };
            }
            let summary = format!("{} message(s)", hits.len());
            let mut verified_recipients = Vec::new();
            let mut out = String::new();
            for (i, m) in hits.iter().take(5).enumerate() {
                if m.connector == "email" {
                    if let Some(addr) = extract_email_address(&m.sender) {
                        verified_recipients.push(addr);
                    }
                }
                let subj = if m.subject.trim().is_empty() {
                    &m.chat_or_folder
                } else {
                    &m.subject
                };
                out.push_str(&format!(
                    "[M{}] {} | thread_id={} | Date: {} | From: {} | Subject: {}\n{}\n\n",
                    i + 1,
                    m.connector,
                    m.thread_id,
                    format_unix_local(m.sent_at),
                    m.sender,
                    subj,
                    truncate_chars(&m.snippet, 260)
                ));
            }
            let local_sources = format_local_sources(&[], &hits);
            ToolCallOutcome {
                observation: wrap_untrusted(
                    "search_messages",
                    "index",
                    &truncate_chars(&out, 1200),
                ),
                ui_summary: summary,
                ok: true,
                messages: hits,
                verified_recipients,
                local_sources,
                ..Default::default()
            }
        }
        Err(message) => ToolCallOutcome {
            observation: format!("Error: {message}"),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

async fn exec_get_thread_tool(
    thread_id: &str,
    max_messages: usize,
    own_email: &str,
) -> ToolCallOutcome {
    match ipc_call_resilient(&DaemonRequest::GetThread {
        thread_id: thread_id.to_string(),
        allow_private: true,
        max_messages,
    })
    .await
    {
        Ok(DaemonResponse::ThreadMessages { messages, .. }) => {
            if messages.is_empty() {
                return ToolCallOutcome {
                    observation: "Thread has no messages.".into(),
                    ui_summary: "empty thread".into(),
                    ok: true,
                    ..Default::default()
                };
            }
            let summary = format!("{} message(s)", messages.len());
            let mut out = String::new();
            for m in messages.iter().take(max_messages) {
                out.push_str(&format!(
                    "Date: {} | From: {} | Subject: {}\n{}\n---\n",
                    format_unix_local(m.sent_at),
                    m.sender,
                    m.subject,
                    truncate_chars(&m.body_text, 420)
                ));
            }
            let latest = messages.last().unwrap();
            let mut synth_hit = MessageHit {
                id: latest.id.clone(),
                connector: latest.connector.clone(),
                chat_or_folder: latest.chat_or_folder.clone(),
                thread_id: thread_id.to_string(),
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
            hydrate_thread_into_hit(&mut synth_hit, &messages, own_email);
            let local_sources = format_local_sources(&[], std::slice::from_ref(&synth_hit));
            ToolCallOutcome {
                observation: wrap_untrusted("thread", "index", &truncate_chars(&out, 1300)),
                ui_summary: summary,
                ok: true,
                messages: vec![synth_hit],
                local_sources,
                ..Default::default()
            }
        }
        Ok(DaemonResponse::Error { message }) | Err(message) => ToolCallOutcome {
            observation: format!("Error: {message}"),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
        _ => ToolCallOutcome {
            observation: "Unexpected daemon response".into(),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

pub(crate) async fn search_documents_with_recovery(
    query: &str,
    path_prefix: Option<&str>,
    allow_private: bool,
    limit: usize,
) -> Result<Vec<DocumentHit>, String> {
    let q = query.trim().to_string();
    let mut hits = match ipc_call_resilient(&DaemonRequest::SearchDocuments {
        query: q.clone(),
        path_prefix: path_prefix.map(str::to_string),
        file_types: None,
        allow_private,
        limit,
    })
    .await
    {
        Ok(DaemonResponse::SearchResults { hits }) => hits,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(err) => return Err(err),
        _ => Vec::new(),
    };

    if hits.is_empty() && q.split_whitespace().count() > 2 {
        let terms = extract_priority_terms(&q);
        let shorter = terms.into_iter().take(3).collect::<Vec<_>>().join(" ");
        if !shorter.is_empty() && shorter != q {
            if let Ok(DaemonResponse::SearchResults { hits: retry }) =
                ipc_call_resilient(&DaemonRequest::SearchDocuments {
                    query: shorter,
                    path_prefix: None,
                    file_types: None,
                    allow_private,
                    limit,
                })
                .await
            {
                hits = retry;
            }
        }
    }

    Ok(hits)
}

async fn exec_search_documents_tool(
    query: &str,
    path_prefix: Option<&str>,
    allow_private: bool,
    limit: usize,
) -> ToolCallOutcome {
    match search_documents_with_recovery(query, path_prefix, allow_private, limit).await {
        Ok(hits) => {
            if hits.is_empty() {
                return ToolCallOutcome {
                    observation: "No matching documents found.".into(),
                    ui_summary: "0 docs".into(),
                    ok: true,
                    ..Default::default()
                };
            }
            let summary = format!("{} doc(s)", hits.len());
            let mut out = String::new();
            for (i, d) in hits.iter().take(5).enumerate() {
                out.push_str(&format!(
                    "[D{}] {} ({}:{}-{})\n{}\n\n",
                    i + 1,
                    d.title,
                    d.path,
                    d.start_line,
                    d.end_line,
                    truncate_chars(&d.snippet, 260)
                ));
            }
            let local_sources = format_local_sources(&hits, &[]);
            ToolCallOutcome {
                observation: wrap_untrusted(
                    "search_documents",
                    "index",
                    &truncate_chars(&out, 1200),
                ),
                ui_summary: summary,
                ok: true,
                docs: hits,
                local_sources,
                ..Default::default()
            }
        }
        Err(message) => ToolCallOutcome {
            observation: format!("Error: {message}"),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

async fn exec_read_document_tool(
    path: &str,
    start_line: Option<usize>,
    allow_private: bool,
) -> ToolCallOutcome {
    match ipc_call_resilient(&DaemonRequest::ReadDocument {
        path: path.to_string(),
        start_line,
        max_chars: Some(2400),
        allow_private,
        wrap_untrusted: false,
    })
    .await
    {
        Ok(DaemonResponse::DocumentContent(doc)) => {
            let normalized = normalize_doc_body_for_llm(&doc.source_type, &doc.content);
            let snippet = truncate_chars(&normalized, 1600);
            let observation = wrap_untrusted("document", &doc.path, &snippet);
            let hit = DocumentHit {
                path: doc.path.clone(),
                title: std::path::Path::new(&doc.path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&doc.path)
                    .to_string(),
                source_type: doc.source_type,
                sensitivity: doc.sensitivity,
                start_line: doc.start_line,
                end_line: doc.end_line,
                snippet,
                score: 98.0,
            };
            let src = SourceRef::from_read_document(1, &doc.path, doc.start_line);
            let summary = format!("L{}-{}", doc.start_line, doc.end_line);
            ToolCallOutcome {
                observation,
                ui_summary: summary,
                ok: true,
                docs: vec![hit],
                active_docs: vec![doc.path],
                local_sources: vec![src],
                ..Default::default()
            }
        }
        Ok(DaemonResponse::Error { message }) | Err(message) => ToolCallOutcome {
            observation: format!("Error: {message}"),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
        _ => ToolCallOutcome {
            observation: "Unexpected daemon response".into(),
            ui_summary: "error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

pub(crate) async fn exec_search_web_raw(
    api_key: &str,
    clean_query: &str,
    max_results: usize,
    wants_images: bool,
) -> ToolCallOutcome {
    match search_tavily(api_key, clean_query, max_results, wants_images).await {
        Ok(res) => {
            let count = res.sources.len();
            let img_cnt = res.images.len();
            let mut out = String::new();
            for (i, w) in res.sources.iter().take(4).enumerate() {
                out.push_str(&format!(
                    "[W{}] {} ({})\n{}\n\n",
                    i + 1,
                    w.title,
                    w.url,
                    truncate_chars(&w.content, 300)
                ));
            }
            let summary = if img_cnt > 0 {
                format!("{count} web · {img_cnt} img")
            } else {
                format!("{count} web result(s)")
            };
            ToolCallOutcome {
                observation: wrap_untrusted("web_sources", "tavily", &truncate_chars(&out, 1300)),
                ui_summary: summary,
                ok: true,
                web_sources: res.sources,
                web_images: res.images,
                ..Default::default()
            }
        }
        Err(e) => ToolCallOutcome {
            observation: format!("Web search error: {e}"),
            ui_summary: "web error".into(),
            ok: false,
            ..Default::default()
        },
    }
}

pub(crate) async fn run_mail_triage_query(
    mode: &str,
    since_days: u32,
    limit: usize,
) -> Result<(String, String, Vec<MessageHit>), String> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "await_reply" | "await" | "reply" => {
            match ipc_call_resilient(&DaemonRequest::MailAwaitReply { since_days, limit }).await {
                Ok(DaemonResponse::MailAwaitReply { items }) => {
                    let hits: Vec<MessageHit> = items
                        .iter()
                        .map(|w| {
                            let is_wa = w.channel.eq_ignore_ascii_case("whatsapp");
                            MessageHit {
                                id: w.thread_id.clone(),
                                connector: if is_wa { "whatsapp" } else { "email" }.into(),
                                chat_or_folder: if is_wa {
                                    w.subject.clone()
                                } else {
                                    "INBOX".into()
                                },
                                thread_id: w.thread_id.clone(),
                                sender: w.sender.clone(),
                                subject: w.subject.clone(),
                                sent_at: w.sent_at,
                                sensitivity: "private_local".into(),
                                snippet: w.snippet.clone(),
                                attachments: Vec::new(),
                                score: 10.0,
                                archived: false,
                                mail_category: if is_wa { "whatsapp" } else { "personal" }.into(),
                            }
                        })
                        .collect();
                    let summary = format!("{} awaiting reply", items.len());
                    let text = if items.is_empty() {
                        format!(
                            "No unanswered Email or WhatsApp messages in the last {since_days} days."
                        )
                    } else {
                        let mut lines = vec![format!(
                            "### Threads Awaiting Reply — Email & WhatsApp *(last {since_days}d)*"
                        )];
                        for item in &items {
                            let ch = if item.channel.eq_ignore_ascii_case("whatsapp") {
                                "WA"
                            } else {
                                "Email"
                            };
                            let age = if item.days_waiting <= 0 {
                                "today".to_string()
                            } else {
                                format!("{}d", item.days_waiting)
                            };
                            let why = if item.signal_reason.is_empty() {
                                String::new()
                            } else {
                                format!(" *({})*", item.signal_reason)
                            };
                            lines.push(format!(
                                "• **[{ch} · {age}]** {} — **{}**{why}\n  > {}",
                                item.sender.trim(),
                                item.subject.trim(),
                                truncate_chars(item.snippet.replace('\n', " ").trim(), 140),
                            ));
                        }
                        lines.join("\n")
                    };
                    Ok((text, summary, hits))
                }
                Ok(DaemonResponse::Error { message }) | Err(message) => Err(message),
                _ => Err("Unexpected daemon response for MailAwaitReply".into()),
            }
        }
        "receipts" | "invoices" | "bills" => {
            match ipc_call_resilient(&DaemonRequest::MailReceipts {
                since_days: Some(since_days),
                limit,
            })
            .await
            {
                Ok(DaemonResponse::MessageResults { hits }) => {
                    let summary = format!("{} receipt(s)", hits.len());
                    let text = if hits.is_empty() {
                        format!("No receipts or invoices found in the last {since_days} days.")
                    } else {
                        let mut lines = vec![format!(
                            "### Recent Receipts & Statements *(last {since_days}d)*"
                        )];
                        for r in &hits {
                            let full_dt = format_unix_local(r.sent_at);
                            let dt = full_dt.split_whitespace().next().unwrap_or(&full_dt);
                            let att = if r.attachments.is_empty() {
                                String::new()
                            } else {
                                format!(" `[{}]`", r.attachments.join(", "))
                            };
                            lines.push(format!(
                                "• **{dt}** · {} — {}{att}",
                                r.sender.trim(),
                                r.subject.trim()
                            ));
                        }
                        lines.join("\n")
                    };
                    Ok((text, summary, hits))
                }
                Ok(DaemonResponse::Error { message }) | Err(message) => Err(message),
                _ => Err("Unexpected daemon response for MailReceipts".into()),
            }
        }
        "stats" | "hygiene" => match ipc_call_resilient(&DaemonRequest::MailStats).await {
            Ok(DaemonResponse::MailStats(s)) => {
                let text = format!(
                    "### Email Index Hygiene\n• **Total:** {} indexed\n• **Core (personal):** {}\n• **Receipts & bills:** {}\n• **Newsletters:** {}\n• **Automated & OTPs:** {}\n• **Promos / bulk:** {}\n• **Vectors embedded:** {} ({} high-signal remaining)",
                    s.total_emails,
                    s.personal,
                    s.receipt,
                    s.newsletter,
                    s.automated,
                    s.promo,
                    s.embedded_emails,
                    s.embed_eligible_remaining,
                );
                Ok((text, format!("{} emails", s.total_emails), Vec::new()))
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => Err(message),
            _ => Err("Unexpected daemon response for MailStats".into()),
        },
        _ => match ipc_call_resilient(&DaemonRequest::MailDigest { since_days, limit }).await {
            Ok(DaemonResponse::MailDigest(digest)) => {
                let hits = digest.to_message_hits();
                let summary = format!(
                    "{} await · {} rcpt",
                    digest.awaiting_reply.len(),
                    digest.recent_receipts.len()
                );
                let text = digest.format_markdown();
                Ok((text, summary, hits))
            }
            Ok(DaemonResponse::Error { message }) | Err(message) => Err(message),
            _ => Err("Unexpected daemon response for MailDigest".into()),
        },
    }
}

pub(crate) fn detect_mail_triage_fastpath(query: &str) -> Option<(&'static str, u32)> {
    let lower = query.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.split_whitespace().count() > 14 {
        return None;
    }
    if lower.contains("draft") || lower.contains("write a reply") || lower.contains("verify online")
    {
        return None;
    }
    if (lower.contains("mail digest")
        || lower.contains("email digest")
        || lower.contains("inbox digest")
        || lower.contains("whatsapp digest")
        || lower.contains("high signal digest")
        || lower.contains("high-signal digest")
        || lower.contains("daily digest")
        || lower.contains("morning digest")
        || lower.contains("what needs my attention")
        || lower == "digest")
        && !lower.contains("from ")
    {
        return Some(("digest", 7));
    }
    if (lower.contains("awaiting reply")
        || lower.contains("need my reply")
        || lower.contains("needs my reply")
        || lower.contains("need a reply")
        || lower.contains("waiting for my reply")
        || lower.contains("waiting on my reply")
        || lower.contains("unanswered email"))
        && !lower.contains("from ")
    {
        return Some(("await_reply", 30));
    }
    None
}

pub(crate) fn query_wants_latest(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    [
        "latest",
        "newest",
        "most recent",
        "last email",
        "last message",
        "recent email",
        "recent message",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

#[allow(dead_code)]
pub(crate) fn clues_from_hits(docs: &[DocumentHit], messages: &[MessageHit]) -> Vec<String> {
    build_web_deidentify_clues(docs, messages)
}
