//! Grammar-constrained Multi-Turn Dialogue State & Focus Resolver (`DialogueDecision`).
//!
//! Replaces brittle regex/word-list coreference patches with a clean two-layer architecture:
//! 1. **Schema-Constrained Local Dialogue State Compiler (`resolve_dialogue_turn`)**:
//!    On Turn 2+ (`!memory.turns.is_empty()`), compiles the conversational follow-up against
//!    bounded session state (`active_docs`, `active_contacts`, `active_threads`, recent Q&A,
//!    and `explicit_continue`) via Ollama's native GBNF JSON grammar (`chat_json_schema`, ~25
//!    tokens, strictly on-device with zero PII egress).
//! 2. **Algebraic Invariant Validator & `<0.2ms` Structural Fallback**:
//!    Enforces semantic document-format alignment (e.g. `"in the paper"` selects `.pdf` / `*paper*`
//!    in `active_docs` even if a `.md` file was viewed more recently), strips conversational framing
//!    verbs (`"meant"`, `"mentioned"`, `"articulated"`, `"section"`) from in-document search queries,
//!    and detects competing document qualifiers or explicit contact switches deterministically.

use crate::agent::ConversationMemory;
use crate::ai::{extract_email_address, wants_web_enrichment};
use crate::db::is_common_english_stopword;
use crate::ollama::OllamaClient;
use crate::redact::redact_secrets;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::time::Duration;

const DIALOGUE_RESOLVE_TIMEOUT: Duration = Duration::from_millis(3800);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialogueMode {
    /// Follow-up targets a specific document from `active_docs` (section lookup, body read, quote, Q&A).
    PinDoc,
    /// Follow-up targets the active email/WhatsApp thread or contact.
    PinThread,
    /// Pure reformatting/rewriting of the immediately preceding assistant answer (zero new retrieval).
    TransformPrevious,
    /// Switches to a new document, new person/contact, or unrelated general topic.
    FreshSearch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogueDecision {
    pub mode: DialogueMode,
    pub pinned_doc_path: Option<String>,
    pub pinned_thread_id: Option<String>,
    pub pinned_contact: Option<String>,
    /// Crisp content/section keywords stripped of conversational filler (`"product philosophy"`,
    /// `"transaction cost economics"`, or `""` for a full prose read from the top of the document).
    pub search_keywords: String,
    /// Standalone query used when `mode` is `FreshSearch` or `PinThread`.
    pub effective_query: String,
    pub needs_web: bool,
    pub trace_note: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawDialogueJson {
    mode: DialogueMode,
    #[serde(default)]
    doc_index: Option<usize>,
    #[serde(default)]
    search_query: String,
    #[serde(default)]
    needs_web: bool,
}

const DIALOGUE_SYSTEM_PROMPT: &str = "\
You resolve a user's follow-up message in a multi-turn desktop assistant session into a compact JSON state transition.
Output ONLY valid JSON matching the schema.
Rules:
- mode = 'pin_doc' if the follow-up asks about a section, topic, quote, abstract, detail, or clarification within one of the numbered Active Documents (including 'the section where X is mentioned', 'in the paper', 'actual contents', 'what does it say about Y'). Set doc_index to that document's [index] (prefer a .pdf/*paper* entry if user says 'paper'/'pdf').
- mode = 'pin_thread' if the follow-up asks about or replies to the Active Contact / Thread ('what did they ask?', 'when did he send that?', 'reply to the email').
- mode = 'transform_previous' ONLY if the user strictly asks to reformat, shorten, bulletize, or translate the previous assistant answer without looking up new sections or facts.
- mode = 'fresh_search' if the user switches to a DIFFERENT document not in Active Documents, a new person/contact, or an unrelated general question.
- search_query: 1-4 pure subject/topic keywords ONLY (e.g. 'product philosophy', 'transaction cost economics', or '' if asking for general/actual contents of the whole paper). Strip conversational words like 'section', 'mentioned', 'meant', 'articulated', 'paper', 'can you get me'.
- needs_web: true ONLY if the user explicitly asks to verify/check online or needs live internet facts; false for all local document/message questions.";

pub fn dialogue_json_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["pin_doc", "pin_thread", "transform_previous", "fresh_search"]
            },
            "doc_index": {
                "type": ["integer", "null"]
            },
            "search_query": {
                "type": "string"
            },
            "needs_web": {
                "type": "boolean"
            }
        },
        "required": ["mode", "doc_index", "search_query", "needs_web"]
    })
}

const DOC_CONTAINER_NOUNS: &[&str] = &[
    "paper",
    "pdf",
    "file",
    "doc",
    "document",
    "report",
    "article",
    "manuscript",
    "whitepaper",
    "readme",
    "script",
    "note",
    "notes",
    "code",
    "essay",
    "guide",
];

const DOC_META_ADJECTIVES: &[&str] = &[
    "actual",
    "full",
    "whole",
    "entire",
    "same",
    "above",
    "previous",
    "earlier",
    "original",
    "current",
    "main",
    "real",
    "referenced",
    "retrieved",
    "indexed",
    "first",
    "last",
];

const CONVERSATIONAL_FRAMING_WORDS: &[&str] = &[
    "want",
    "wanted",
    "need",
    "needed",
    "meant",
    "mean",
    "means",
    "mentioned",
    "mention",
    "mentions",
    "articulated",
    "articulate",
    "described",
    "describe",
    "discussed",
    "discuss",
    "written",
    "stated",
    "states",
    "talked",
    "talking",
    "says",
    "said",
    "say",
    "saying",
    "located",
    "found",
    "give",
    "get",
    "show",
    "read",
    "extract",
    "quote",
    "summarize",
    "summarise",
    "summary",
    "explain",
    "tell",
    "section",
    "sections",
    "chapter",
    "part",
    "passage",
    "excerpt",
    "text",
    "prose",
    "contents",
    "content",
    "body",
    "cover",
    "title",
    "page",
    "pages",
    "sentences",
    "sentence",
    "paragraphs",
    "paragraph",
    "lines",
    "line",
    "words",
    "word",
    "points",
    "takeaways",
    "top",
    "more",
    "where",
    "which",
];

/// Resolves a multi-turn user query against `ConversationMemory` using the local grammar-constrained
/// model when active, validated by deterministic structural invariants and `<0.2ms` fallback.
pub async fn resolve_dialogue_turn(
    raw_query: &str,
    memory: &ConversationMemory,
    explicit_continue: bool,
    ollama: Option<(&OllamaClient, &str)>,
) -> DialogueDecision {
    let trimmed = raw_query.trim();
    let has_memory = !memory.turns.is_empty()
        || !memory.active_docs.is_empty()
        || !memory.active_contacts.is_empty()
        || !memory.active_threads.is_empty();

    if trimmed.is_empty() || !has_memory {
        return DialogueDecision {
            mode: DialogueMode::FreshSearch,
            pinned_doc_path: None,
            pinned_thread_id: None,
            pinned_contact: None,
            search_keywords: String::new(),
            effective_query: trimmed.to_string(),
            needs_web: wants_web_enrichment(trimmed),
            trace_note: None,
        };
    }

    let structural = resolve_structural_fallback(trimmed, memory, explicit_continue);

    // Fast skip of the ~3.8s CPU LLM dialogue classifier when:
    // - Structural rules already resolved an unambiguous PinDoc / PinThread / TransformPrevious, OR
    // - Ollama isn't enabled/passed, OR
    // - There are no prior Q&A turns yet (only pre-seeded unit-test memory), OR
    // - Structural guard already proved an unambiguous explicit entity switch (e.g. `from KIRAN` or `foo.py`).
    if structural.mode != DialogueMode::FreshSearch
        || ollama.is_none()
        || memory.turns.is_empty()
        || has_explicit_topic_switch(trimmed, &memory.active_docs)
    {
        return structural;
    }

    let (client, model) = ollama.expect("checked Some");
    let state_prompt = build_dialogue_state_prompt(trimmed, memory, explicit_continue);
    let schema = dialogue_json_schema();

    let llm_raw = tokio::time::timeout(
        DIALOGUE_RESOLVE_TIMEOUT,
        client.chat_json_schema(model, DIALOGUE_SYSTEM_PROMPT, &state_prompt, &schema),
    )
    .await;

    let Ok(Ok(json_text)) = llm_raw else {
        return structural;
    };
    let cleaned = crate::util::strip_markdown_json_fence(&json_text);
    let Ok(parsed) = serde_json::from_str::<RawDialogueJson>(cleaned) else {
        return structural;
    };

    finalize_and_validate_llm_decision(trimmed, memory, explicit_continue, parsed, structural)
}

fn build_dialogue_state_prompt(
    query: &str,
    memory: &ConversationMemory,
    explicit_continue: bool,
) -> String {
    let mut lines = Vec::new();
    if explicit_continue {
        lines.push("Channel hint: User directly swipe-replied to the previous assistant turn.".to_string());
    }
    if !memory.active_docs.is_empty() {
        lines.push("Active Documents:".to_string());
        for (idx, path) in memory.active_docs.iter().take(5).enumerate() {
            let base = doc_basename(path);
            let ext = doc_extension_lower(path);
            lines.push(format!("  [{idx}] {base} (type={ext})"));
        }
    }
    if !memory.active_contacts.is_empty() {
        lines.push(format!(
            "Active Contacts: {}",
            memory.active_contacts.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    if !memory.active_threads.is_empty() {
        let ts: Vec<String> = memory
            .active_threads
            .iter()
            .take(2)
            .map(|(_, lbl)| lbl.clone())
            .collect();
        lines.push(format!("Active Threads: {}", ts.join("; ")));
    }
    if !memory.turns.is_empty() {
        lines.push("Recent Conversation:".to_string());
        for (q, a) in memory.turns.iter().rev().take(2).rev() {
            let q_short: String = redact_secrets(q).chars().take(160).collect();
            let a_short: String = redact_secrets(a)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(180)
                .collect();
            lines.push(format!("  User: {q_short}"));
            lines.push(format!("  Assistant: {a_short}"));
        }
    }
    lines.push(format!("New follow-up message:\n{}", redact_secrets(query)));
    lines.join("\n")
}

fn finalize_and_validate_llm_decision(
    raw_query: &str,
    memory: &ConversationMemory,
    explicit_continue: bool,
    parsed: RawDialogueJson,
    fallback: DialogueDecision,
) -> DialogueDecision {
    let explicit_web = wants_web_enrichment(raw_query);
    // Guard: never enable `needs_web` unless the user's message itself expresses web/current/verify intent!
    let needs_web = parsed.needs_web && explicit_web;

    match parsed.mode {
        DialogueMode::PinDoc => {
            if memory.active_docs.is_empty() || pivots_to_messages(raw_query) {
                return fallback;
            }
            let doc_path = select_best_active_doc(raw_query, parsed.doc_index, &memory.active_docs);
            if names_competing_unlisted_document(raw_query, &memory.active_docs) {
                return DialogueDecision {
                    mode: DialogueMode::FreshSearch,
                    pinned_doc_path: None,
                    pinned_thread_id: None,
                    pinned_contact: None,
                    search_keywords: clean_section_search_keywords(raw_query),
                    effective_query: raw_query.to_string(),
                    needs_web,
                    trace_note: None,
                };
            }
            let kw_from_llm = clean_section_search_keywords(&parsed.search_query);
            let kw = if !kw_from_llm.is_empty() {
                kw_from_llm
            } else {
                clean_section_search_keywords(raw_query)
            };
            build_pin_doc_decision(raw_query, &doc_path, kw, needs_web)
        }
        DialogueMode::PinThread => {
            if memory.active_contacts.is_empty() && memory.active_threads.is_empty() {
                return fallback;
            }
            build_pin_thread_decision(raw_query, memory, needs_web)
        }
        DialogueMode::TransformPrevious => {
            if memory.turns.is_empty() {
                return fallback;
            }
            // Safety check: if the user actually asked for a specific section or topic keyword not in
            // a pure formatting command (e.g. `"section where product philosophy is mentioned"`),
            // prefer `PinDoc` over `TransformPrevious` so we retrieve the real section!
            let topic_kw = clean_section_search_keywords(raw_query);
            let lower = raw_query.to_ascii_lowercase();
            let asks_for_new_section = lower.contains("section")
                || lower.contains("abstract")
                || lower.contains("introduction")
                || lower.contains("conclusion")
                || lower.contains("mentioned")
                || lower.contains("where ")
                || lower.contains("actual contents");
            if asks_for_new_section && !memory.active_docs.is_empty() {
                let doc_path = select_best_active_doc(raw_query, parsed.doc_index, &memory.active_docs);
                return build_pin_doc_decision(raw_query, &doc_path, topic_kw, needs_web);
            }
            DialogueDecision {
                mode: DialogueMode::TransformPrevious,
                pinned_doc_path: memory.active_docs.first().cloned(),
                pinned_thread_id: memory.active_threads.first().map(|(id, _)| id.clone()),
                pinned_contact: memory.active_contacts.first().cloned(),
                search_keywords: String::new(),
                effective_query: raw_query.to_string(),
                needs_web: false,
                trace_note: Some("context → prior answer".into()),
            }
        }
        DialogueMode::FreshSearch => {
            // If the user explicitly swipe-replied (`explicit_continue`) on an active document turn
            // and our structural validator proves they are asking for a section/detail of an active
            // document (without naming any new document or contact), keep them anchored on that doc!
            if explicit_continue && fallback.mode == DialogueMode::PinDoc {
                return fallback;
            }
            DialogueDecision {
                mode: DialogueMode::FreshSearch,
                pinned_doc_path: None,
                pinned_thread_id: None,
                pinned_contact: None,
                search_keywords: clean_section_search_keywords(&parsed.search_query),
                effective_query: raw_query.to_string(),
                needs_web,
                trace_note: None,
            }
        }
    }
}

/// Deterministic `<0.2ms` structural dialogue resolver used both as an invariant validator
/// and as the zero-latency offline fallback.
pub fn resolve_structural_fallback(
    raw_query: &str,
    memory: &ConversationMemory,
    explicit_continue: bool,
) -> DialogueDecision {
    let trimmed = raw_query.trim();
    let lower = trimmed.to_ascii_lowercase();
    let needs_web = wants_web_enrichment(trimmed);
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '\'')
        .filter(|t| !t.is_empty())
        .collect();

    let has_person_pronoun = tokens.iter().any(|t| {
        matches!(
            *t,
            "he" | "him" | "his" | "she" | "her" | "hers" | "they" | "them" | "their"
        )
    });
    let has_doc_noun = tokens.iter().any(|t| DOC_CONTAINER_NOUNS.contains(t));
    let has_definite_msg = lower.contains("reply to it")
        || lower.contains("reply to that")
        || lower.contains("respond to it")
        || lower.contains("respond to that")
        || lower.contains("that email")
        || lower.contains("this email")
        || lower.contains("the email")
        || lower.contains("that message")
        || lower.contains("this message")
        || lower.contains("the message")
        || lower.contains("that thread")
        || lower.contains("the thread")
        || lower.contains("previous message")
        || lower.contains("earlier message")
        || lower.contains("last one");

    // 1. Thread / Contact Anaphora
    if !has_explicit_person_from(&lower, &tokens)
        && extract_email_address(trimmed).is_none()
        && (!memory.active_contacts.is_empty() || !memory.active_threads.is_empty())
        && (has_definite_msg || (has_person_pronoun && !has_doc_noun))
    {
        return build_pin_thread_decision(trimmed, memory, needs_web);
    }

    // 2. Pure answer transformation (`"make that shorter"`, `"format that as a 2-bullet summary"`,
    //    `"in 3 bullet points"`, `"as a table"`, `"translate to Hindi"`)
    let mentions_format_target = lower.contains("bullet")
        || lower.contains("table")
        || lower.contains("markdown")
        || lower.contains("json")
        || lower.contains("csv")
        || lower.contains("one sentence")
        || lower.contains("one line")
        || lower.contains("tldr")
        || lower.contains("tl;dr");
    let refers_to_prior = tokens
        .iter()
        .any(|t| matches!(*t, "that" | "it" | "this" | "above" | "previous" | "answer"));
    let is_pure_transform = !memory.turns.is_empty()
        && !has_doc_noun
        && !pivots_to_messages(trimmed)
        && (lower.starts_with("make it ")
            || lower.starts_with("make that ")
            || lower.starts_with("format it ")
            || lower.starts_with("format that ")
            || lower.starts_with("format this ")
            || lower.starts_with("format as ")
            || lower.starts_with("reformat ")
            || lower.starts_with("rewrite ")
            || lower.starts_with("translate ")
            || lower.starts_with("condense ")
            || lower.starts_with("shorten ")
            || lower.starts_with("turn that into ")
            || lower.starts_with("turn it into ")
            || lower.starts_with("convert that ")
            || lower.starts_with("convert it ")
            || lower.starts_with("put that ")
            || lower.starts_with("put it in ")
            || lower == "shorter"
            || lower == "more concise"
            || lower == "summarize that"
            || lower == "summarize it"
            || (mentions_format_target && tokens.len() <= 10 && (refers_to_prior || tokens.len() <= 6)));
    if is_pure_transform {
        return DialogueDecision {
            mode: DialogueMode::TransformPrevious,
            pinned_doc_path: memory.active_docs.first().cloned(),
            pinned_thread_id: memory.active_threads.first().map(|(id, _)| id.clone()),
            pinned_contact: memory.active_contacts.first().cloned(),
            search_keywords: String::new(),
            effective_query: trimmed.to_string(),
            needs_web: false,
            trace_note: Some("context → prior answer".into()),
        };
    }

    // 3. Document Focus & Section Continuity
    if !memory.active_docs.is_empty()
        && !pivots_to_messages(trimmed)
        && !names_competing_unlisted_document(trimmed, &memory.active_docs)
    {
        let doc_path = select_best_active_doc(trimmed, None, &memory.active_docs);
        let doc_stem = filename_tokens(&doc_path);

        let definite_doc_ref = has_definite_doc_reference(&tokens, &doc_stem);
        let pronoun_doc_ref = (tokens.contains(&"it") || tokens.contains(&"its"))
            && (memory.active_threads.is_empty() || has_doc_noun || has_section_inquiry(&lower));
        let section_followup = has_section_inquiry(&lower)
            && (explicit_continue || memory.active_threads.is_empty());
        let explicit_swipe_doc_followup = explicit_continue
            && memory.active_threads.is_empty()
            && !is_general_trivia_switch(&lower);
        // Content-overlap continuity for TUI follow-ups (where `explicit_continue` is false):
        // e.g. Turn 1 "Summarize vendor_contacts.json" -> Turn 2 "Which vendor renews sooner and
        // who is their account manager?" overlaps `vendor` (doc stem) and `account`/`manager`/`renew`
        // (prior answer) while staying inside the same document session.
        let content_overlap_doc_followup = memory.active_threads.is_empty()
            && !memory.turns.is_empty()
            && !is_general_trivia_switch(&lower)
            && !needs_web
            && overlaps_active_doc_or_last_turn(&tokens, &doc_stem, memory.turns.last());

        if definite_doc_ref
            || pronoun_doc_ref
            || section_followup
            || explicit_swipe_doc_followup
            || content_overlap_doc_followup
        {
            let kw = clean_section_search_keywords(trimmed);
            return build_pin_doc_decision(trimmed, &doc_path, kw, needs_web);
        }
    }

    DialogueDecision {
        mode: DialogueMode::FreshSearch,
        pinned_doc_path: None,
        pinned_thread_id: None,
        pinned_contact: None,
        search_keywords: clean_section_search_keywords(trimmed),
        effective_query: trimmed.to_string(),
        needs_web,
        trace_note: None,
    }
}

fn build_pin_doc_decision(
    raw_query: &str,
    doc_path: &str,
    search_keywords: String,
    needs_web: bool,
) -> DialogueDecision {
    let doc_name = doc_basename(doc_path);
    let lower = raw_query.to_ascii_lowercase();
    let effective_query = if lower.contains(&doc_name.to_ascii_lowercase()) {
        raw_query.to_string()
    } else {
        format!("{raw_query} ({doc_name})")
    };
    let trace_note = if search_keywords.is_empty() {
        Some(format!("context → {doc_name}"))
    } else {
        Some(format!("context → {doc_name} [{search_keywords}]"))
    };
    DialogueDecision {
        mode: DialogueMode::PinDoc,
        pinned_doc_path: Some(doc_path.to_string()),
        pinned_thread_id: None,
        pinned_contact: None,
        search_keywords,
        effective_query,
        needs_web,
        trace_note,
    }
}

fn build_pin_thread_decision(
    raw_query: &str,
    memory: &ConversationMemory,
    needs_web: bool,
) -> DialogueDecision {
    let pinned_thread_id = memory.active_threads.first().map(|(id, _)| id.clone());
    let pinned_contact = memory.active_contacts.first().cloned();
    let lower = raw_query.to_ascii_lowercase();
    if let Some(ref contact) = pinned_contact {
        let effective_query = if lower.contains(&contact.to_ascii_lowercase()) {
            raw_query.to_string()
        } else {
            format!("{raw_query} from {contact}")
        };
        let trace_note = Some(format!("context → {contact}"));
        return DialogueDecision {
            mode: DialogueMode::PinThread,
            pinned_doc_path: None,
            pinned_thread_id,
            pinned_contact,
            search_keywords: String::new(),
            effective_query,
            needs_web,
            trace_note,
        };
    }
    let label = memory
        .active_threads
        .first()
        .map(|(_, l)| l.clone())
        .unwrap_or_else(|| "thread".into());
    DialogueDecision {
        mode: DialogueMode::PinThread,
        pinned_doc_path: None,
        pinned_thread_id,
        pinned_contact: None,
        search_keywords: String::new(),
        effective_query: raw_query.to_string(),
        needs_web,
        trace_note: Some(format!("context → {label}")),
    }
}

/// Selects the best document from `active_docs` by combining the LLM's `suggested_idx` with
/// semantic format alignment (so `"in the paper"` or `"the pdf"` snaps to `.pdf`/`*paper*`
/// even if a `.md` doc temporarily occupied `active_docs[0]`).
pub fn select_best_active_doc(
    raw_query: &str,
    suggested_idx: Option<usize>,
    active_docs: &[String],
) -> String {
    if active_docs.is_empty() {
        return String::new();
    }
    let lower = raw_query.to_ascii_lowercase();
    let tokens: HashSet<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    let wants_paper_or_pdf = tokens.contains("paper") || tokens.contains("pdf");
    let wants_tex = tokens.contains("tex") || tokens.contains("latex");
    let wants_script = tokens.contains("script");

    let is_paper_doc = |p: &str| -> bool {
        let pl = p.to_ascii_lowercase();
        pl.ends_with(".pdf") || pl.contains("paper")
    };

    // 1. Check if the query mentions specific stem words matching a particular active doc
    //    (e.g. `"implementation paper"` vs `"architecture paper"`).
    let mut best_scored: Option<(i32, &String)> = None;
    for (idx, path) in active_docs.iter().enumerate() {
        let mut score = if Some(idx) == suggested_idx {
            8
        } else if idx == 0 {
            3
        } else {
            0
        };
        let ext = doc_extension_lower(path);
        if wants_paper_or_pdf {
            if ext == "pdf" {
                score += 12;
            } else if is_paper_doc(path) {
                score += 7;
            } else {
                score -= 6;
            }
        }
        if wants_tex && ext == "tex" {
            score += 14;
        }
        if wants_script && matches!(ext.as_str(), "sh" | "py" | "rs" | "ts" | "js" | "lua") {
            score += 12;
        }
        for stem_tok in filename_tokens(path) {
            if stem_tok.len() >= 4
                && !DOC_CONTAINER_NOUNS.contains(&stem_tok.as_str())
                && tokens.contains(stem_tok.as_str())
            {
                score += 6;
            }
        }
        match best_scored {
            Some((prev_s, _)) if prev_s >= score => {}
            _ => best_scored = Some((score, path)),
        }
    }

    best_scored
        .map(|(_, p)| p.clone())
        .unwrap_or_else(|| active_docs[0].clone())
}

/// Strips conversational framing (`"Can you get me the section where"`, `"is mentioned"`,
/// `"I meant"`, `"as articulated in the paper"`) down to crisp content keywords (`"product philosophy"`).
/// Preserves real domain nouns (`"architecture"`, `"product"`, `"philosophy"`, `"abstract"`).
pub fn clean_section_search_keywords(input: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for tok in input
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
    {
        if tok.len() < 2
            || tok.chars().all(|c| c.is_ascii_digit())
            || is_common_english_stopword(tok)
            || DOC_CONTAINER_NOUNS.contains(&tok)
            || DOC_META_ADJECTIVES.contains(&tok)
            || CONVERSATIONAL_FRAMING_WORDS.contains(&tok)
        {
            continue;
        }
        if !out.iter().any(|existing| existing == tok) {
            out.push(tok.to_string());
        }
    }
    out.into_iter().take(5).collect::<Vec<_>>().join(" ")
}

fn has_section_inquiry(lower: &str) -> bool {
    [
        "section",
        "chapter",
        "abstract",
        "introduction",
        "conclusion",
        "appendix",
        "where ",
        "mentioned",
        "discusses",
        "discussed",
        "articulates",
        "articulated",
        "actual contents",
        "actual text",
        "from the body",
        "more lines",
        "more sentences",
        "next part",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

fn has_definite_doc_reference(tokens: &[&str], active_stem: &HashSet<String>) -> bool {
    let dets = ["that", "this", "the", "same", "its"];
    for start in 0..tokens.len() {
        if !dets.contains(&tokens[start]) {
            continue;
        }
        for k in 0..=2 {
            let noun_idx = start + 1 + k;
            if noun_idx >= tokens.len() {
                break;
            }
            if !DOC_CONTAINER_NOUNS.contains(&tokens[noun_idx]) {
                continue;
            }
            let quals = &tokens[start + 1..noun_idx];
            if quals
                .iter()
                .all(|q| DOC_META_ADJECTIVES.contains(q) || active_stem.contains(*q))
            {
                return true;
            }
        }
    }
    false
}

/// True when the query explicitly names a document qualifier or filename (`"the implementation paper"`,
/// `"show me lattice.sh"`) that matches NONE of the currently active documents.
fn names_competing_unlisted_document(raw_query: &str, active_docs: &[String]) -> bool {
    let lower = raw_query.to_ascii_lowercase();
    let all_active_names: Vec<String> = active_docs
        .iter()
        .map(|p| doc_basename(p).to_ascii_lowercase())
        .collect();
    let all_active_stems: HashSet<String> = active_docs
        .iter()
        .flat_map(|p| filename_tokens(p))
        .collect();

    // 1. Explicit `foo.ext` or path not in `active_docs`.
    for raw_tok in lower.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| {
            matches!(c, ',' | ';' | ')' | '(' | '?' | '!' | '"' | '\'' | '`')
        });
        if cleaned.is_empty() || all_active_names.iter().any(|n| n == cleaned) {
            continue;
        }
        if (cleaned.starts_with("~/") || cleaned.starts_with("/home/"))
            && !all_active_names.iter().any(|n| cleaned.ends_with(n))
        {
            return true;
        }
        if let Some((_, ext)) = cleaned.rsplit_once('.') {
            if matches!(
                ext,
                "pdf" | "md" | "tex" | "txt" | "org" | "rst" | "py" | "rs" | "sh" | "ts" | "js"
                    | "lua" | "json" | "toml" | "yaml" | "yml" | "sql"
            ) {
                return true;
            }
        }
    }

    // 2. `[det, modifier, doc_noun]` where `modifier` is not a meta-adjective/section-word and
    //    appears in NONE of `active_docs` (e.g. `"what about the implementation paper?"` when only
    //    `lattice_architecture_paper.pdf` is in `active_docs`).
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| !t.is_empty())
        .collect();
    for idx in 1..tokens.len() {
        if DOC_CONTAINER_NOUNS.contains(&tokens[idx]) {
            let prev = tokens[idx - 1];
            if !matches!(
                prev,
                "that" | "this" | "the" | "same" | "its" | "my" | "our" | "a" | "an" | "of" | "in"
                    | "from" | "on"
            ) && !DOC_META_ADJECTIVES.contains(&prev)
                && !CONVERSATIONAL_FRAMING_WORDS.contains(&prev)
                && !is_common_english_stopword(prev)
                && !all_active_stems.contains(prev)
            {
                return true;
            }
        }
    }

    false
}

fn has_explicit_topic_switch(raw_query: &str, active_docs: &[String]) -> bool {
    pivots_to_messages(raw_query) || names_competing_unlisted_document(raw_query, active_docs)
}

fn pivots_to_messages(raw_query: &str) -> bool {
    let lower = raw_query.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| !t.is_empty())
        .collect();
    if has_explicit_person_from(&lower, &tokens) || extract_email_address(raw_query).is_some() {
        return true;
    }
    let mentions_msg_channel = tokens.iter().any(|t| {
        matches!(
            *t,
            "email" | "emails" | "mail" | "inbox" | "whatsapp" | "wa" | "message" | "messages"
                | "chat"
        )
    });
    let mentions_doc = tokens.iter().any(|t| DOC_CONTAINER_NOUNS.contains(t));
    mentions_msg_channel && !mentions_doc
}

fn has_explicit_person_from(lower: &str, tokens: &[&str]) -> bool {
    tokens.contains(&"from")
        && !lower.contains("from the ")
        && !lower.contains("from this ")
        && !lower.contains("from that ")
        && !lower.contains("from its ")
        && !lower.contains("from it")
        && !lower.contains("from section")
        && !lower.contains("from page")
}

fn is_general_trivia_switch(lower: &str) -> bool {
    [
        "who was the ",
        "who is the president",
        "capital of ",
        "weather in ",
        "stock price",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn doc_basename(path: &str) -> &str {
    std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
}

fn doc_extension_lower(path: &str) -> String {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

fn overlaps_active_doc_or_last_turn(
    query_tokens: &[&str],
    doc_stem: &HashSet<String>,
    last_turn: Option<&(String, String)>,
) -> bool {
    let q_distinctive: Vec<&str> = query_tokens
        .iter()
        .copied()
        .filter(|t| {
            t.len() >= 4
                && !is_common_english_stopword(t)
                && !CONVERSATIONAL_FRAMING_WORDS.contains(t)
                && !DOC_CONTAINER_NOUNS.contains(t)
        })
        .collect();
    if q_distinctive.is_empty() {
        return false;
    }
    // 1. Direct match against the active document's filename stem (e.g. `vendor` <-> `vendor_contacts.json`).
    let stem_hit = q_distinctive.iter().any(|qt| {
        doc_stem.iter().any(|st| {
            st.len() >= 4 && (st == qt || st.starts_with(qt) || qt.starts_with(st.as_str()))
        })
    });
    if stem_hit {
        return true;
    }
    // 2. Strong content overlap (>=2 distinctive terms) with the immediately preceding turn's Q&A.
    if let Some((prev_q, prev_a)) = last_turn {
        let prev_lower = format!("{prev_q} {prev_a}").to_ascii_lowercase();
        let prev_tokens: HashSet<&str> = prev_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 4 && !is_common_english_stopword(t))
            .collect();
        let overlap = q_distinctive
            .iter()
            .filter(|qt| {
                prev_tokens.iter().any(|pt| {
                    *pt == **qt
                        || (pt.len() >= 5 && qt.len() >= 5 && (pt.starts_with(*qt) || qt.starts_with(*pt)))
                })
            })
            .count();
        if overlap >= 2 {
            return true;
        }
    }
    false
}

fn filename_tokens(path: &str) -> HashSet<String> {
    doc_basename(path)
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2)
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_section_inquiry_and_recovers_paper_over_recent_markdown() {
        let mut mem = ConversationMemory::default();
        // Simulate Turn 3 state where a `.md` file was at [0] and the `.pdf` paper was at [2]:
        mem.active_docs
            .push("/home/u/Projects/legend-lab/docs/PRODUCT_DESIGN_PHILOSOPHY.md".into());
        mem.active_docs
            .push("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.tex".into());
        mem.active_docs
            .push("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf".into());
        mem.record_turn(
            "can you get me the top 5 lines from the lattice architecture paper?",
            "1. Enterprise business intelligence...",
        );

        // Turn 2 phrasing: `"Can you get me the section where the product philosophy is mentioned?"`
        let mut clean_turn1_mem = ConversationMemory::default();
        clean_turn1_mem
            .active_docs
            .push("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf".into());
        clean_turn1_mem.record_turn(
            "can you get me the top 5 lines from the lattice architecture paper?",
            "1. Enterprise business intelligence...",
        );
        let d2 = resolve_structural_fallback(
            "Can you get me the section where the product philosophy is mentioned?",
            &clean_turn1_mem,
            true,
        );
        assert_eq!(d2.mode, DialogueMode::PinDoc);
        assert_eq!(
            d2.pinned_doc_path.as_deref(),
            Some("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf")
        );
        assert_eq!(d2.search_keywords, "product philosophy");
        assert!(!d2.needs_web);

        // Turn 3 correction phrasing: `"I meant the product philosophy section as articulated in the paper"`
        // Must select `lattice_architecture_paper.pdf` (index 2) over `PRODUCT_DESIGN_PHILOSOPHY.md` (index 0)!
        let d3 = resolve_structural_fallback(
            "I meant the product philosophy section as articulated in the paper",
            &mem,
            true,
        );
        assert_eq!(d3.mode, DialogueMode::PinDoc);
        assert_eq!(
            d3.pinned_doc_path.as_deref(),
            Some("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf")
        );
        assert_eq!(d3.search_keywords, "product philosophy");
        assert!(!d3.needs_web);
    }

    #[test]
    fn unpins_on_competing_paper_or_contact_pivot() {
        let mut mem = ConversationMemory::default();
        mem.active_docs
            .push("/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf".into());
        mem.record_turn("summarize the lattice architecture paper", "Summary...");

        let comp = resolve_structural_fallback("what about the implementation paper?", &mem, true);
        assert_eq!(comp.mode, DialogueMode::FreshSearch);
        assert_eq!(comp.pinned_doc_path, None);

        let mail = resolve_structural_fallback("check my latest KIRAN email", &mem, true);
        assert_eq!(mail.mode, DialogueMode::FreshSearch);
        assert_eq!(mail.pinned_doc_path, None);
    }

    #[test]
    fn tui_multiturn_doc_followup_and_bullet_format_stay_pinned() {
        let mut mem = ConversationMemory::default();
        mem.active_docs
            .push("/home/deecube/Documents/vendor_contacts.json".into());
        mem.record_turn(
            "Summarize vendor_contacts.json",
            "CloudOne Hosting: Account manager Alex Rivera, SLA 99.95%, renewal 2026-12-15. Northstar Analytics: Account manager Priya Nair, SLA 99.90%, renewal 2027-01-31.",
        );

        // Turn 2 in TUI (`explicit_continue = false`): overlaps `vendor` + `account`/`manager`/`renew`.
        let d2 = resolve_structural_fallback(
            "Which vendor renews sooner and who is their account manager?",
            &mem,
            false,
        );
        assert_eq!(d2.mode, DialogueMode::PinDoc);
        assert_eq!(
            d2.pinned_doc_path.as_deref(),
            Some("/home/deecube/Documents/vendor_contacts.json")
        );

        // Turn 3 in TUI: pure formatting transform must NEVER trigger FreshSearch!
        let d3 = resolve_structural_fallback("Format that as a 2-bullet summary", &mem, false);
        assert_eq!(d3.mode, DialogueMode::TransformPrevious);
        assert_eq!(d3.trace_note.as_deref(), Some("context → prior answer"));
    }
}
