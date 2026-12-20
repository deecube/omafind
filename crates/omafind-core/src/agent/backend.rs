//! Injectable `AgentBackend` trait decoupling agent synthesis & recall orchestration from
//! live Unix-socket IPC and Ollama HTTP transport for clean architecture and fast unit testing.

use super::grounding::{strip_leading_blueprint_echo, strip_phantom_citations, LeadingHeaderStripFilter};
use super::memory::ConversationMemory;
use super::types::{
    format_local_sources, ipc_call_resilient, truncate_chars, AgentEvent, AgentTurnOutcome,
};
use crate::ai::{
    build_chat_messages_lsc, build_evidence_context_block, build_question_tail_prompt_grounded,
    classify_privacy_route, compact_chat_messages_to_budget, is_general_knowledge_query,
    PrivacyRoute,
};
use crate::config::{OllamaConfig, OmafindConfig};
use crate::db::MemoryFactRecord;
use crate::ipc::{DaemonRequest, DaemonResponse, UnifiedQueryPayload};
use crate::ollama::{ChatMessage, OllamaClient, OllamaHealth};
use crate::policy::Sensitivity;
use crate::redact::wrap_untrusted;
use crate::util::format_unix_local;
use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

/// Boxed `Send` future alias used by `AgentBackend` (zero external macro crate dependency).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// External I/O boundary for agent recall, episodic memory lookup, model health, and streaming LLM synthesis.
pub trait AgentBackend: Send + Sync {
    fn unified_query<'a>(
        &'a self,
        query: &'a str,
        limit: usize,
    ) -> BoxFuture<'a, Result<UnifiedQueryPayload, String>>;

    fn search_memory_facts<'a>(
        &'a self,
        query: &'a str,
        allow_private: bool,
        limit: usize,
    ) -> BoxFuture<'a, Result<Vec<MemoryFactRecord>, String>>;

    fn ollama_health<'a>(
        &'a self,
        enabled: bool,
        chat_model: &'a str,
        embed_model: &'a str,
    ) -> BoxFuture<'a, OllamaHealth>;

    fn chat_stream<'a>(
        &'a self,
        model: &'a str,
        messages: &'a [ChatMessage],
        on_token: &'a mut (dyn FnMut(String) + Send),
    ) -> BoxFuture<'a, Result<String, String>>;

    /// Generic daemon IPC dispatch hook used by `run_agent_turn_with_backend` to route all
    /// index, thread, contact, planner, and draft calls cleanly through the injected backend.
    fn ipc_request<'a>(
        &'a self,
        req: &'a DaemonRequest,
    ) -> BoxFuture<'a, Result<DaemonResponse, String>> {
        let _ = req;
        Box::pin(async { Err("Daemon IPC not implemented in this AgentBackend".to_string()) })
    }

    /// Acquires an optional Libra Preemptive QoS lease for the lifetime of an interactive turn.
    fn acquire_lease(&self, _ttl_secs: u32) -> Option<crate::ipc::InteractiveLeaseGuard> {
        None
    }

    /// Returns `true` when this backend runs against a live Ollama server suitable for the
    /// grammar-constrained Dialogue State Compiler; lightweight offline mocks return `false`.
    fn use_live_dialogue_compiler(&self) -> bool {
        false
    }
}

/// Production `AgentBackend` backed by the local `omafind-d` Unix-socket daemon and Ollama HTTP API.
pub struct LiveAgentBackend {
    ollama_url: String,
    thinking: bool,
    keep_alive: String,
}

impl LiveAgentBackend {
    pub fn new(ollama_url: impl Into<String>) -> Self {
        Self {
            ollama_url: ollama_url.into(),
            thinking: false,
            keep_alive: "15m".to_string(),
        }
    }

    pub fn from_config(cfg: &OmafindConfig) -> Self {
        Self {
            ollama_url: cfg.ollama.url.clone(),
            thinking: cfg.ollama.thinking,
            keep_alive: cfg.ollama.effective_keep_alive().to_string(),
        }
    }
}

impl AgentBackend for LiveAgentBackend {
    fn unified_query<'a>(
        &'a self,
        query: &'a str,
        limit: usize,
    ) -> BoxFuture<'a, Result<UnifiedQueryPayload, String>> {
        let q = query.to_string();
        Box::pin(async move {
            match ipc_call_resilient(&DaemonRequest::UnifiedQuery { query: q, limit }).await? {
                DaemonResponse::UnifiedResults(payload) => Ok(payload),
                DaemonResponse::Error { message } => Err(message),
                other => Err(format!("Unexpected daemon response: {other:?}")),
            }
        })
    }

    fn search_memory_facts<'a>(
        &'a self,
        query: &'a str,
        allow_private: bool,
        limit: usize,
    ) -> BoxFuture<'a, Result<Vec<MemoryFactRecord>, String>> {
        let q = query.to_string();
        Box::pin(async move {
            match ipc_call_resilient(&DaemonRequest::SearchMemoryFacts {
                query: q,
                allow_private,
                limit,
            })
            .await?
            {
                DaemonResponse::MemoryFacts { facts } => Ok(facts),
                DaemonResponse::Error { message } => Err(message),
                other => Err(format!("Unexpected daemon response: {other:?}")),
            }
        })
    }

    fn ollama_health<'a>(
        &'a self,
        enabled: bool,
        chat_model: &'a str,
        embed_model: &'a str,
    ) -> BoxFuture<'a, OllamaHealth> {
        let url = self.ollama_url.clone();
        let chat = chat_model.to_string();
        let embed = embed_model.to_string();
        Box::pin(async move {
            match OllamaClient::new(&url) {
                Ok(client) => client.health_check(enabled, &chat, &embed).await,
                Err(_) => OllamaHealth::offline(enabled, &url, &chat, &embed),
            }
        })
    }

    fn chat_stream<'a>(
        &'a self,
        model: &'a str,
        messages: &'a [ChatMessage],
        on_token: &'a mut (dyn FnMut(String) + Send),
    ) -> BoxFuture<'a, Result<String, String>> {
        let url = self.ollama_url.clone();
        let thinking = self.thinking;
        let keep_alive = self.keep_alive.clone();
        let model = model.to_string();
        let msgs = messages.to_vec();
        Box::pin(async move {
            let client = OllamaClient::new(&url)?
                .with_thinking(thinking)
                .with_keep_alive(keep_alive);
            client
                .chat_stream(&model, &msgs, |tok| {
                    on_token(tok.to_string());
                })
                .await
        })
    }

    fn ipc_request<'a>(
        &'a self,
        req: &'a DaemonRequest,
    ) -> BoxFuture<'a, Result<DaemonResponse, String>> {
        let req_owned = req.clone();
        Box::pin(async move { super::types::ipc_call_direct_socket(&req_owned).await })
    }

    fn acquire_lease(&self, ttl_secs: u32) -> Option<crate::ipc::InteractiveLeaseGuard> {
        Some(crate::ipc::InteractiveLeaseGuard::acquire(ttl_secs))
    }

    fn use_live_dialogue_compiler(&self) -> bool {
        true
    }
}

/// Runs the local grounded synthesis pipeline (dialogue coref -> recall -> privacy routing ->
/// episodic memory -> ESPA LSC KV-cache prefixing -> streamed blueprint-header stripping ->
/// phantom-citation grounding audit -> memory update) against any `AgentBackend`.
pub async fn run_local_grounded_synthesis_with_backend<B, F>(
    backend: &B,
    cfg: &OmafindConfig,
    query: &str,
    memory: &mut ConversationMemory,
    on_event: &mut F,
) -> Result<AgentTurnOutcome, String>
where
    B: AgentBackend,
    F: FnMut(AgentEvent) + Send,
{
    let t0 = Instant::now();
    let followup = memory.resolve_followup(query, false);
    let effective_query = followup.effective_query;
    let was_coref_rewritten = followup.trace_note.is_some();

    let payload = backend.unified_query(&effective_query, 8).await?;
    let docs = payload.docs;
    let messages = payload.messages;
    let artifacts = payload.artifacts;
    let max_sens = Sensitivity::from_str_loose(&payload.max_sensitivity);

    let is_continuous = memory.is_context_continuous(was_coref_rewritten, &docs, &messages);
    if !is_continuous && !memory.turns.is_empty() {
        memory.reset_focus_for_topic_shift();
    }

    let effective_sens = if is_continuous && memory.active_sensitivity > max_sens {
        memory.active_sensitivity
    } else {
        max_sens
    };
    let route = classify_privacy_route(&effective_query, effective_sens, false, false);
    if effective_sens == Sensitivity::PrivateLocal {
        memory.ever_touched_private = true;
    }

    let local_sources = format_local_sources(&docs, &messages);

    let health = if payload.ollama.reachable {
        payload.ollama
    } else {
        backend
            .ollama_health(
                cfg.ollama.enabled,
                &cfg.ollama.chat_model,
                &cfg.ollama.embed_model,
            )
            .await
    };
    let synth_model = if !health.chat_model.is_empty() {
        health.chat_model.clone()
    } else {
        cfg.ollama.chat_model.clone()
    };

    on_event(AgentEvent::RouteSelected {
        route_label: route.label().to_string(),
        model_label: synth_model.clone(),
        local_sources: local_sources.clone(),
        web_sources: Vec::new(),
    });

    let pinned_doc_already_in_prefix = is_continuous
        && docs.len() == 1
        && messages.is_empty()
        && memory.pinned_evidence_prefix.as_ref().is_some_and(|(sig, _)| {
            let key = format!("d:{}:{}", docs[0].path, docs[0].start_line);
            sig.split('|').any(|p| p == key)
        });

    let episodic_block = if !pinned_doc_already_in_prefix
        && !is_general_knowledge_query(&effective_query)
    {
        match backend.search_memory_facts(&effective_query, true, 3).await {
            Ok(facts) if !facts.is_empty() => {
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

    let evidence_block =
        build_evidence_context_block(&effective_query, &docs, &messages, &artifacts, &[], None);
    let full_evidence = match (evidence_block.is_empty(), episodic_block) {
        (true, Some(ep)) => ep,
        (false, Some(ep)) => format!("{evidence_block}\n\n{ep}"),
        (_, None) => evidence_block,
    };

    let context_sig = {
        let mut sig_parts = Vec::new();
        for d in docs.iter().take(2) {
            sig_parts.push(format!("d:{}:{}", d.path, d.start_line));
        }
        for m in messages.iter().take(2) {
            sig_parts.push(format!("m:{}:{}", m.thread_id, m.sent_at));
        }
        if !full_evidence.is_empty() {
            let ev_hash = crate::util::sha256_hex(&full_evidence);
            sig_parts.push(format!("h:{}", &ev_hash[..16]));
        }
        sig_parts.join("|")
    };

    let own_emails_csv = cfg.connectors.own_emails_csv();
    let tail_prompt = build_question_tail_prompt_grounded(
        &effective_query,
        &messages,
        cfg.connectors.whatsapp.can_send(),
        (!own_emails_csv.is_empty()).then_some(own_emails_csv.as_str()),
    );

    let (pinned_for_lsc, final_user_prompt): (Option<String>, String) =
        if pinned_doc_already_in_prefix {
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
                        (Some(prev_ev.clone()), tail_prompt)
                    }
                    Some((_, prev_ev)) => (
                        Some(prev_ev.clone()),
                        format!(
                            "Additional retrieved context for this follow-up:\n{full_evidence}\n\n{tail_prompt}"
                        ),
                    ),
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

    let scoped_history: &[(String, String)] = if is_continuous { &memory.turns } else { &[] };
    let mut chat_msgs =
        build_chat_messages_lsc(pinned_for_lsc.as_deref(), scoped_history, final_user_prompt);
    let model_budget = if OllamaConfig::is_small_model(&synth_model) {
        8_800
    } else {
        16_000
    };
    compact_chat_messages_to_budget(&mut chat_msgs, model_budget);

    let mut header_filter = LeadingHeaderStripFilter::default();
    let mut stream_cb = |tok: String| {
        let out = header_filter.push(&tok);
        if !out.is_empty() {
            on_event(AgentEvent::Token(out));
        }
    };
    let raw_text = backend
        .chat_stream(&synth_model, &chat_msgs, &mut stream_cb)
        .await?;
    let tail = header_filter.finish();
    if !tail.is_empty() {
        on_event(AgentEvent::Token(tail));
    }

    let cleaned = strip_leading_blueprint_echo(&raw_text);
    let (answer, _phantom_cites) = strip_phantom_citations(&cleaned, &local_sources, &[]);

    memory.active_sensitivity = effective_sens;
    memory.record_user_constraints(query);
    memory.record_entities(&docs, &messages, None);
    memory.record_turn(query, &answer);

    // Ensure privacy-local turns always report the local Ollama route label.
    let route_label = if effective_sens == Sensitivity::PrivateLocal {
        PrivacyRoute::LocalOllama.label().to_string()
    } else {
        route.label().to_string()
    };

    Ok(AgentTurnOutcome {
        answer,
        route_label,
        model_label: synth_model,
        local_sources,
        web_sources: Vec::new(),
        created_draft: None,
        memory: memory.clone(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        context_continuous: is_continuous,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::DocumentHit;
    use std::sync::Mutex;

    struct MockAgentBackend {
        payload: UnifiedQueryPayload,
        facts: Vec<MemoryFactRecord>,
        stream_chunks: Vec<String>,
        captured_messages: Mutex<Vec<Vec<ChatMessage>>>,
        memory_lookups: Mutex<usize>,
    }

    impl MockAgentBackend {
        fn new(
            payload: UnifiedQueryPayload,
            facts: Vec<MemoryFactRecord>,
            stream_chunks: Vec<&str>,
        ) -> Self {
            Self {
                payload,
                facts,
                stream_chunks: stream_chunks.into_iter().map(String::from).collect(),
                captured_messages: Mutex::new(Vec::new()),
                memory_lookups: Mutex::new(0),
            }
        }
    }

    impl AgentBackend for MockAgentBackend {
        fn unified_query<'a>(
            &'a self,
            _query: &'a str,
            _limit: usize,
        ) -> BoxFuture<'a, Result<UnifiedQueryPayload, String>> {
            let p = self.payload.clone();
            Box::pin(async move { Ok(p) })
        }

        fn search_memory_facts<'a>(
            &'a self,
            _query: &'a str,
            _allow_private: bool,
            _limit: usize,
        ) -> BoxFuture<'a, Result<Vec<MemoryFactRecord>, String>> {
            *self.memory_lookups.lock().unwrap() += 1;
            let f = self.facts.clone();
            Box::pin(async move { Ok(f) })
        }

        fn ollama_health<'a>(
            &'a self,
            _enabled: bool,
            _chat_model: &'a str,
            _embed_model: &'a str,
        ) -> BoxFuture<'a, OllamaHealth> {
            let h = self.payload.ollama.clone();
            Box::pin(async move { h })
        }

        fn chat_stream<'a>(
            &'a self,
            _model: &'a str,
            messages: &'a [ChatMessage],
            on_token: &'a mut (dyn FnMut(String) + Send),
        ) -> BoxFuture<'a, Result<String, String>> {
            self.captured_messages.lock().unwrap().push(messages.to_vec());
            let mut full = String::new();
            for chunk in &self.stream_chunks {
                full.push_str(chunk);
                on_token(chunk.clone());
            }
            Box::pin(async move { Ok(full) })
        }
    }

    fn sample_doc(path: &str, sensitivity: &str, text: &str) -> DocumentHit {
        DocumentHit {
            path: path.into(),
            title: path.rsplit('/').next().unwrap_or(path).into(),
            source_type: "json".into(),
            sensitivity: sensitivity.into(),
            snippet: text.into(),
            start_line: 1,
            end_line: 20,
            score: 18.0,
        }
    }

    fn sample_ollama_health() -> OllamaHealth {
        OllamaHealth {
            enabled: true,
            url: "http://127.0.0.1:11434".into(),
            reachable: true,
            chat_model: "gemma4:e2b-text".into(),
            embed_model: "nomic-embed-text:latest".into(),
            has_chat_model: true,
            has_embed_model: true,
            available_models: vec!["gemma4:e2b-text".into()],
        }
    }

    #[tokio::test]
    async fn mock_backend_grounded_synthesis_strips_headers_and_phantom_citations_with_episodic_memory()
    {
        let doc = sample_doc(
            "/home/u/docs/vendor_contacts.json",
            "workspace",
            r#"{"vendor":"CloudOne Hosting","account_manager":"Alex Rivera","renewal":"2026-12-15"}"#,
        );
        let payload = UnifiedQueryPayload {
            docs: vec![doc],
            messages: vec![],
            drafts: vec![],
            artifacts: vec![],
            max_sensitivity: "workspace".into(),
            ollama: sample_ollama_health(),
        };
        let facts = vec![MemoryFactRecord {
            id: "f1".into(),
            entity: "CloudOne Hosting".into(),
            fact_key: "account_manager".into(),
            fact_value: "Alex Rivera".into(),
            sensitivity: "workspace".into(),
            source_ref: "doc:1".into(),
            source_date: 1_760_000_000,
            updated_at: 1_760_000_000,
            score: 1.0,
            kind: "fact".into(),
            valid_at: None,
            invalid_at: None,
            superseded_by: None,
            confidence: 1.0,
            extractor: "rule".into(),
        }];
        let backend = MockAgentBackend::new(
            payload,
            facts,
            vec![
                "EXECUTION BLUEPRINT:\n",
                "CloudOne Hosting renews on 2026-12-15 with Alex Rivera [D1] [M9].",
            ],
        );

        let cfg = OmafindConfig::default();
        let mut memory = ConversationMemory::default();
        let mut streamed = String::new();
        let mut routed_sources = 0usize;
        let outcome = run_local_grounded_synthesis_with_backend(
            &backend,
            &cfg,
            "Summarize vendor_contacts.json",
            &mut memory,
            &mut |ev| match ev {
                AgentEvent::Token(t) => streamed.push_str(&t),
                AgentEvent::RouteSelected { local_sources, .. } => {
                    routed_sources = local_sources.len();
                }
                _ => {}
            },
        )
        .await
        .expect("mock synthesis succeeds");

        assert_eq!(routed_sources, 1);
        assert!(
            !streamed.contains("EXECUTION BLUEPRINT"),
            "live stream filter must suppress blueprint echo: {streamed}"
        );
        assert!(outcome.answer.contains("[D1]"), "valid [D1] must be kept");
        assert!(
            !outcome.answer.contains("[M9]"),
            "phantom [M9] must be stripped: {}",
            outcome.answer
        );

        // Verify episodic memory entered the prompt wrapped as untrusted data.
        let sent = backend.captured_messages.lock().unwrap();
        let joined: String = sent[0].iter().map(|m| m.content.as_str()).collect();
        assert!(joined.contains("episodic_memory"));
        assert!(joined.contains("CloudOne Hosting: account_manager = Alex Rivera"));
    }

    #[tokio::test]
    async fn mock_backend_lsc_prefix_is_byte_identical_across_followup_turns() {
        let doc = sample_doc(
            "/home/u/docs/vendor_contacts.json",
            "workspace",
            r#"[{"vendor":"CloudOne Hosting","renewal":"2026-12-15","manager":"Alex Rivera"},{"vendor":"Northstar","renewal":"2027-03-01","manager":"Sam Lee"}]"#,
        );
        let payload = UnifiedQueryPayload {
            docs: vec![doc],
            messages: vec![],
            drafts: vec![],
            artifacts: vec![],
            max_sensitivity: "workspace".into(),
            ollama: sample_ollama_health(),
        };
        let backend = MockAgentBackend::new(
            payload,
            vec![],
            vec!["CloudOne Hosting renews sooner (2026-12-15), account manager Alex Rivera [D1]."],
        );

        let cfg = OmafindConfig::default();
        let mut memory = ConversationMemory::default();
        let mut sink = |_ev: AgentEvent| {};

        let t1 = run_local_grounded_synthesis_with_backend(
            &backend,
            &cfg,
            "Summarize vendor_contacts.json",
            &mut memory,
            &mut sink,
        )
        .await
        .unwrap();
        assert!(!t1.context_continuous);

        let t2 = run_local_grounded_synthesis_with_backend(
            &backend,
            &cfg,
            "Which vendor renews sooner and who is their account manager?",
            &mut memory,
            &mut sink,
        )
        .await
        .unwrap();
        assert!(t2.context_continuous, "Turn 2 should stay continuous on pinned doc");

        let sent = backend.captured_messages.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert!(sent[0].len() >= 3 && sent[1].len() >= 3);
        for i in 0..=2 {
            assert_eq!(
                sent[0][i].role, sent[1][i].role,
                "LSC prefix role mismatch at index {i}"
            );
            assert_eq!(
                sent[0][i].content, sent[1][i].content,
                "LSC prefix content must stay byte-identical at index {i} for KV-cache hits"
            );
        }
        assert_eq!(
            *backend.memory_lookups.lock().unwrap(),
            1,
            "Turn 2 on an already-pinned doc should skip redundant episodic memory lookup"
        );
    }

    #[tokio::test]
    async fn mock_backend_private_local_sensitivity_forces_local_route_and_latches_memory() {
        let doc = sample_doc(
            "/home/u/private/tax_2026.json",
            "private_local",
            r#"{"filing":"2026","status":"submitted"}"#,
        );
        let payload = UnifiedQueryPayload {
            docs: vec![doc],
            messages: vec![],
            drafts: vec![],
            artifacts: vec![],
            max_sensitivity: "private_local".into(),
            ollama: sample_ollama_health(),
        };
        let backend = MockAgentBackend::new(
            payload,
            vec![],
            vec!["Your 2026 filing is marked submitted [D1]."],
        );

        let cfg = OmafindConfig::default();
        let mut memory = ConversationMemory::default();
        let mut sink = |_ev: AgentEvent| {};

        let outcome = run_local_grounded_synthesis_with_backend(
            &backend,
            &cfg,
            "What is the status of tax_2026.json?",
            &mut memory,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.route_label, PrivacyRoute::LocalOllama.label());
        assert!(memory.ever_touched_private);
        assert_eq!(memory.active_sensitivity, Sensitivity::PrivateLocal);
    }
}
