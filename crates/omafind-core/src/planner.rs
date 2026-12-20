//! Privacy-Preserving Blind Cloud Planner & Local DAG Schema (`ExecutionPlan`).
//!
//! Architecture:
//! 1. **Zero-PII Pseudonymizer (`PrivacyPseudonymizer`)**: Before a query ever leaves the device
//!    for cloud planning (`agy` / Gemini 4 Neon), every personal entity (contacts, WhatsApp groups,
//!    projects, emails, phone numbers, paths, long IDs, secrets, and quoted message bodies) is
//!    deterministically replaced with opaque reversible tokens (`[PERSON_1]`, `[GROUP_1]`,
//!    `[PROJECT_1]`, `[EMAIL_1]`, `[PHONE_1]`, `[PATH_1]`, `[USER_TEXT_1]`, `[ENTITY_1]`).
//!    Raw messages, document contents, and screen OCR NEVER enter the planner.
//! 2. **Typed `ExecutionPlan` DAG**: The planner emits a compact, cycle-validated DAG (max 5 steps)
//!    with parallelizable dependencies (`depends_on`), typed local/web tool bindings (`$s1.top_thread_id`,
//!    `$s1.top_path`), and a `synthesis_blueprint` — concise, step-by-step instructions tailored
//!    for the local `qwen2.5:3b` executor.
//! 3. **Local Re-Hydration & Fallback**: Placeholders are re-hydrated strictly locally inside
//!    `omafind-d` before any local search or `qwen2.5:3b` synthesis runs. When `--local` is active
//!    or `agy` is unavailable/times out, `plan_query_local` (Ollama grammar-constrained decoding)
//!    produces a compatible `ExecutionPlan` seamlessly.

use crate::config::PlannerMode;
use crate::db::{EntityIndex, EntityKind};
use crate::ollama::OllamaClient;
use crate::redact::redact_secrets;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};

// ---------------------------------------------------------------------------
// Legacy / Local Fallback Micro-Planner (`QueryPlan`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannedAction {
    Lookup,
    Synthesize,
    DraftReply,
    WebVerify,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannedScope {
    Messages,
    Documents,
    Both,
    Web,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryPlan {
    pub action: PlannedAction,
    pub scope: PlannedScope,
    #[serde(default)]
    pub channel: Option<String>,
    #[serde(default)]
    pub entity: Option<String>,
    #[serde(default)]
    pub search_query: String,
    #[serde(default)]
    pub latest_only: bool,
}

const LOCAL_PLANNER_SYSTEM_PROMPT: &str = "\
You convert a user desktop query into a compact JSON retrieval plan.
Output ONLY valid JSON matching the schema.
Rules:
- action: 'lookup' for direct retrieval, 'draft_reply' ONLY if user explicitly asks to draft/write/reply to a message, 'web_verify' if user asks to verify/check online, else 'synthesize'.
- scope: 'messages' for email/WhatsApp/chat/group/person messages, 'documents' for local files/PDFs/code/notes, 'web' for pure public knowledge, 'both' if mixed.
- channel: 'whatsapp', 'email', or null.
- entity: the clean person, group, organization, or project name without articles ('the'/'my'), or null.
- search_query: 1-4 concise content keywords (no filler words).
- latest_only: true if user wants the latest/most recent item.";

pub fn query_plan_json_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["lookup", "synthesize", "draft_reply", "web_verify"]
            },
            "scope": {
                "type": "string",
                "enum": ["messages", "documents", "both", "web"]
            },
            "channel": {
                "type": ["string", "null"],
                "enum": ["whatsapp", "email", null]
            },
            "entity": {
                "type": ["string", "null"]
            },
            "search_query": {
                "type": "string"
            },
            "latest_only": {
                "type": "boolean"
            }
        },
        "required": ["action", "scope", "search_query", "latest_only"]
    })
}

pub fn parse_query_plan(raw: &str) -> Result<QueryPlan, String> {
    let cleaned = crate::util::strip_markdown_json_fence(raw);
    let mut plan: QueryPlan =
        serde_json::from_str(cleaned).map_err(|e| format!("Invalid QueryPlan JSON: {e}"))?;
    plan.entity = plan
        .entity
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"));
    plan.channel = plan
        .channel
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "email" | "whatsapp"));
    plan.search_query = plan.search_query.trim().to_string();
    Ok(plan)
}

/// Runs the local schema-constrained micro-planner via Ollama's native `format` grammar.
pub async fn plan_query_local(
    ollama: &OllamaClient,
    model: &str,
    query: &str,
    working_memory_hint: Option<&str>,
) -> Result<QueryPlan, String> {
    let user_msg = match working_memory_hint.filter(|s| !s.trim().is_empty()) {
        Some(mem) => format!("{mem}\n\nUser query: {query}"),
        None => format!("User query: {query}"),
    };
    let raw = ollama
        .chat_json_schema(
            model,
            LOCAL_PLANNER_SYSTEM_PROMPT,
            &user_msg,
            &query_plan_json_schema(),
        )
        .await?;
    parse_query_plan(&raw)
}

// ---------------------------------------------------------------------------
// Rich Typed DAG Execution Plan (`ExecutionPlan`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanIntent {
    Lookup,
    #[default]
    Analyze,
    Compare,
    WebVerify,
    DraftEmail,
    DraftWhatsapp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanTool {
    SearchMessages,
    GetThread,
    SearchDocuments,
    ReadDocument,
    SearchContacts,
    SearchWeb,
    MailTriage,
}

impl PlanTool {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SearchMessages => "search_messages",
            Self::GetThread => "get_thread",
            Self::SearchDocuments => "search_documents",
            Self::ReadDocument => "read_document",
            Self::SearchContacts => "search_contacts",
            Self::SearchWeb => "search_web",
            Self::MailTriage => "mail_triage",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStep {
    pub id: String,
    #[serde(default)]
    pub label: String,
    pub tool: PlanTool,
    #[serde(default)]
    pub args: Value,
    #[serde(default)]
    pub depends_on: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExecutionPlan {
    #[serde(default)]
    pub intent: PlanIntent,
    #[serde(default)]
    pub steps: Vec<PlanStep>,
    /// Concise, concrete synthesis instructions tailored for the local `qwen2.5:3b` model.
    #[serde(default)]
    pub synthesis_blueprint: Vec<String>,
    #[serde(default)]
    pub reply_channel: Option<String>,
    #[serde(default)]
    pub planner_source: String,
    /// Primary planner model slug that failed when this plan was produced by the secondary cloud
    /// fallback model (e.g. `gemini-4-neon-low`). `None` when the primary planned normally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_from: Option<String>,
    /// Why the fallback engaged: `quota` (exhausted/rate-limited), `cooldown` (primary skipped
    /// during a recent quota cooldown), or `unavailable` (other provider failure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_kind: Option<String>,
}

impl ExecutionPlan {
    /// Compact human note for UIs when a fallback planner produced this plan, e.g.
    /// `neon-low quota exhausted` / `neon-low in quota cooldown` / `neon-low unavailable`.
    pub fn fallback_note(&self) -> Option<String> {
        Some(planner_fallback_note(
            self.fallback_from.as_deref()?,
            self.fallback_kind.as_deref(),
        ))
    }
}

/// Shared wording for planner fallback chips across TUI, CLI, and WhatsApp.
pub fn planner_fallback_note(from_model: &str, kind: Option<&str>) -> String {
    let from = short_planner_label(from_model);
    let why = match kind.unwrap_or("unavailable") {
        "quota" => "quota exhausted",
        "cooldown" => "in quota cooldown",
        _ => "unavailable",
    };
    format!("{from} {why}")
}

/// Compact human label for an `agy` planner model slug shown in Plan cards and model chips:
/// `gemini-4-neon-low` -> `neon-low`, `claude-opus-5-5-low` -> `opus-low`,
/// `claude-sonnet-5-5-high` -> `sonnet-high`. Unknown slugs pass through unchanged.
pub fn short_planner_label(model: &str) -> String {
    let m = model.trim();
    if let Some(rest) = m.strip_prefix("gemini-4-") {
        return rest.to_string();
    }
    if let Some(rest) = m.strip_prefix("Gemini 4 ") {
        // `Gemini 4 Hydrogen (Low)` -> `hydrogen-low`
        return rest
            .replace(['(', ')'], " ")
            .split_whitespace()
            .map(|w| w.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("-");
    }
    if let Some(rest) = m.strip_prefix("claude-") {
        // Drop dash-separated version segments (`5-5`) while keeping family + effort.
        let parts: Vec<&str> = rest
            .split('-')
            .filter(|p| !p.is_empty() && !p.chars().all(|c| c.is_ascii_digit() || c == '.'))
            .collect();
        if !parts.is_empty() {
            return parts.join("-");
        }
    }
    m.to_string()
}

/// Converts a local Ollama `QueryPlan` into a normalized `ExecutionPlan` DAG for unified execution.
pub fn execution_plan_from_local_query_plan(qp: &QueryPlan, model_name: &str) -> ExecutionPlan {
    let intent = match qp.action {
        PlannedAction::Lookup => PlanIntent::Lookup,
        PlannedAction::Synthesize => PlanIntent::Analyze,
        PlannedAction::WebVerify => PlanIntent::WebVerify,
        PlannedAction::DraftReply => {
            if qp.channel.as_deref() == Some("whatsapp") {
                PlanIntent::DraftWhatsapp
            } else {
                PlanIntent::DraftEmail
            }
        }
    };

    let mut steps = Vec::new();
    let mut msg_step_id: Option<String> = None;

    if matches!(qp.scope, PlannedScope::Messages | PlannedScope::Both)
        && (qp.entity.is_some() || !qp.search_query.is_empty())
    {
        let sid = format!("s{}", steps.len() + 1);
        let q_arg = if qp.entity.is_some() && (qp.latest_only || qp.action == PlannedAction::WebVerify) {
            String::new()
        } else {
            qp.search_query.clone()
        };
        let label = qp
            .entity
            .clone()
            .unwrap_or_else(|| qp.search_query.clone());
        steps.push(PlanStep {
            id: sid.clone(),
            label: format!("Search messages: {label}"),
            tool: PlanTool::SearchMessages,
            args: json!({
                "query": q_arg,
                "sender": qp.entity,
                "connector": qp.channel,
                "limit": 6
            }),
            depends_on: Vec::new(),
        });
        msg_step_id = Some(sid.clone());
        let tid = format!("s{}", steps.len() + 1);
        steps.push(PlanStep {
            id: tid,
            label: "Hydrate top thread".into(),
            tool: PlanTool::GetThread,
            args: json!({
                "thread_id": format!("${sid}.top_thread_id"),
                "max_messages": 4
            }),
            depends_on: vec![sid],
        });
    }

    if matches!(qp.scope, PlannedScope::Documents | PlannedScope::Both)
        && (!qp.search_query.is_empty() || qp.entity.is_some())
    {
        let q_doc = if !qp.search_query.is_empty() {
            qp.search_query.clone()
        } else {
            qp.entity.clone().unwrap_or_default()
        };
        let sid = format!("s{}", steps.len() + 1);
        steps.push(PlanStep {
            id: sid.clone(),
            label: format!("Search docs: {q_doc}"),
            tool: PlanTool::SearchDocuments,
            args: json!({
                "query": q_doc,
                "limit": 6
            }),
            depends_on: Vec::new(),
        });
        let rid = format!("s{}", steps.len() + 1);
        steps.push(PlanStep {
            id: rid,
            label: "Read top matching document".into(),
            tool: PlanTool::ReadDocument,
            args: json!({
                "path": format!("${sid}.top_path"),
                "start_line": 1
            }),
            depends_on: vec![sid],
        });
    }

    if matches!(qp.action, PlannedAction::WebVerify) || qp.scope == PlannedScope::Web {
        let sid = format!("s{}", steps.len() + 1);
        let deps = msg_step_id.into_iter().collect();
        steps.push(PlanStep {
            id: sid,
            label: "Verify online (de-identified)".into(),
            tool: PlanTool::SearchWeb,
            args: json!({
                "query": if qp.search_query.is_empty() {
                    "$s1.deidentified_query".to_string()
                } else {
                    qp.search_query.clone()
                }
            }),
            depends_on: deps,
        });
    }

    let blueprint = match intent {
        PlanIntent::Lookup => vec![
            "Report the exact retrieved message or document with sender, date, and key details."
                .into(),
        ],
        PlanIntent::WebVerify => vec![
            "Summarize the exact facts from the retrieved local message/document first.".into(),
            "Compare against the verified online search results ([W#]) and cite URLs.".into(),
            "Do NOT create an email or WhatsApp draft unless explicitly requested.".into(),
        ],
        PlanIntent::DraftEmail | PlanIntent::DraftWhatsapp => vec![
            "Ground the reply strictly in the latest counterparty message from the thread."
                .into(),
            "Keep the drafted message concise, polite, and directly responsive.".into(),
        ],
        PlanIntent::Analyze | PlanIntent::Compare => vec![
            "Answer every part of the user's question directly using only retrieved evidence."
                .into(),
            "Cite exact senders, dates, or file paths for every factual claim.".into(),
        ],
    };

    ExecutionPlan {
        intent,
        steps,
        synthesis_blueprint: blueprint,
        reply_channel: qp.channel.clone(),
        planner_source: format!("ollama:{model_name}"),
        fallback_from: None,
        fallback_kind: None,
    }
}

/// Extracts explicit filename references with known extensions from a user query
/// (e.g., `vendor_contacts.json`, `meeting_action_items.txt`, `cloud_pricing_2026.csv`).
pub fn extract_explicit_filenames(query: &str) -> Vec<String> {
    const EXTS: &[&str] = &[
        ".md", ".txt", ".pdf", ".csv", ".json", ".toml", ".yaml", ".yml", ".rs", ".py", ".ts",
        ".tsx", ".js", ".jsx", ".go", ".sql", ".docx", ".xlsx", ".log", ".html", ".xml",
    ];
    let mut out = Vec::new();
    for raw in query.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '?' | '!' | ':'
            )
        });
        let tok = tok.trim_end_matches('.');
        if tok.contains("://") || tok.contains('@') {
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if EXTS
            .iter()
            .any(|ext| low.len() > ext.len() && low.ends_with(ext))
        {
            if !out.iter().any(|e: &String| e.eq_ignore_ascii_case(tok)) {
                out.push(tok.to_string());
            }
        }
    }
    out
}

/// Deterministic zero-latency Tier-0 DAG Plan Compiler (AutoHarness / SimpleMem):
/// compiles structurally unambiguous multi-file or cross-channel (inbox/WhatsApp + named file)
/// queries into an optimal parallel Wave-1/Wave-2 `ExecutionPlan` in `<0.5ms` with zero cloud
/// round-trip and zero PII egress. Returns `None` for open-ended analytical, web-verify, drafting,
/// or `--deep` queries so the cloud/local LLM planner handles them.
pub fn compile_deterministic_plan(
    query: &str,
    allow_web: bool,
    deep_plan: bool,
) -> Option<ExecutionPlan> {
    if deep_plan {
        return None;
    }
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let files = extract_explicit_filenames(trimmed);
    if crate::ai::wants_email_draft(trimmed) {
        return None;
    }
    // When >=2 explicit local files are named (e.g. "Compare ... price in cloud_pricing_2026.csv
    // with port in meeting_action_items.txt"), only defer to web if the user explicitly asks for
    // online/web verification — don't let column nouns like "price" bypass the 0ms Tier-0 plan.
    let explicit_web_cue = ["web", "online", "internet", "google", "tavily", "verify online"]
        .iter()
        .any(|k| {
            lower
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == *k)
                || lower.contains(*k)
        });
    if allow_web
        && ((files.len() >= 2 && explicit_web_cue)
            || (files.len() < 2 && crate::ai::wants_web_enrichment(trimmed)))
    {
        return None;
    }
    let mentions_email = ["email", "emails", "inbox", "mail", "gmail"]
        .iter()
        .any(|k| {
            lower
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == *k)
        });
    let mentions_wa = ["whatsapp", "wa"].iter().any(|k| {
        lower
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w == *k)
    });
    let mentions_msg = mentions_email
        || mentions_wa
        || ["message", "messages", "thread"].iter().any(|k| {
            lower
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == *k)
        });

    // Pattern A: Cross-channel lookup naming BOTH a message channel AND 1-2 explicit files.
    if mentions_msg && !files.is_empty() && files.len() <= 2 {
        let connector = match (mentions_email, mentions_wa) {
            (true, false) => Some("email"),
            (false, true) => Some("whatsapp"),
            _ => None,
        };
        // Build message search query by stripping filenames and generic connector filler.
        let mut msg_terms: Vec<String> = Vec::new();
        for tok in crate::db::extract_search_terms(trimmed) {
            let is_file_part = files.iter().any(|f| {
                let fl = f.to_ascii_lowercase();
                fl.contains(&tok) || tok.contains(&fl)
            });
            if !is_file_part
                && !matches!(
                    tok.as_str(),
                    "check"
                        | "inbox"
                        | "email"
                        | "emails"
                        | "mail"
                        | "whatsapp"
                        | "message"
                        | "messages"
                        | "also"
                        | "file"
                        | "files"
                        | "document"
                        | "documents"
                )
            {
                msg_terms.push(tok);
            }
        }
        // Extract explicit `from <sender>` token if present, rejecting generic stopwords and
        // filenames (e.g. `"from cloud_pricing_2026.csv"` or `"from the latest email"`).
        let sender_hint = {
            let words: Vec<&str> = trimmed.split_whitespace().collect();
            words
                .windows(2)
                .filter(|w| w[0].eq_ignore_ascii_case("from"))
                .find_map(|w| {
                    let cand = w[1]
                        .trim_matches(|c: char| {
                            !c.is_alphanumeric() && c != '@' && c != '.' && c != '_' && c != '-'
                        })
                        .to_string();
                    let cl = cand.to_ascii_lowercase();
                    let is_stopword = matches!(
                        cl.as_str(),
                        "the"
                            | "my"
                            | "our"
                            | "this"
                            | "that"
                            | "these"
                            | "those"
                            | "a"
                            | "an"
                            | "any"
                            | "all"
                            | "some"
                            | "last"
                            | "latest"
                            | "recent"
                            | "inbox"
                            | "email"
                            | "emails"
                            | "mail"
                            | "whatsapp"
                            | "file"
                            | "files"
                            | "document"
                            | "documents"
                            | "local"
                            | "both"
                    );
                    let is_filename = files
                        .iter()
                        .any(|f| f.eq_ignore_ascii_case(&cand))
                        || (!cand.contains('@')
                            && cand.rsplit_once('.').is_some_and(|(_, ext)| {
                                matches!(
                                    ext.to_ascii_lowercase().as_str(),
                                    "csv"
                                        | "json"
                                        | "pdf"
                                        | "md"
                                        | "txt"
                                        | "docx"
                                        | "xlsx"
                                        | "py"
                                        | "rs"
                                        | "ts"
                                        | "js"
                                        | "toml"
                                        | "yaml"
                                        | "yml"
                                        | "log"
                                        | "html"
                                )
                            }));
                    (cand.len() >= 2 && !is_stopword && !is_filename).then_some(cand)
                })
        };
        let msg_query = if msg_terms.is_empty() {
            sender_hint.clone().unwrap_or_default()
        } else {
            msg_terms.iter().take(4).cloned().collect::<Vec<_>>().join(" ")
        };

        let mut steps = Vec::new();
        steps.push(PlanStep {
            id: "s1".into(),
            label: format!("Search messages for {}", if msg_query.is_empty() { "recent" } else { &msg_query }),
            tool: PlanTool::SearchMessages,
            args: json!({
                "query": msg_query,
                "sender": sender_hint,
                "connector": connector,
                "limit": 6
            }),
            depends_on: Vec::new(),
        });
        let mut next_id = 2usize;
        let mut doc_step_ids = Vec::new();
        for fname in &files {
            let sid = format!("s{next_id}");
            next_id += 1;
            steps.push(PlanStep {
                id: sid.clone(),
                label: format!("Search document {fname}"),
                tool: PlanTool::SearchDocuments,
                args: json!({ "query": fname, "limit": 3 }),
                depends_on: Vec::new(),
            });
            doc_step_ids.push((sid, fname.clone()));
        }
        let thread_id = format!("s{next_id}");
        next_id += 1;
        steps.push(PlanStep {
            id: thread_id,
            label: "Hydrate top matching thread".into(),
            tool: PlanTool::GetThread,
            args: json!({ "thread_id": "$s1.top_thread_id", "max_messages": 5 }),
            depends_on: vec!["s1".into()],
        });
        for (doc_sid, fname) in doc_step_ids {
            let rid = format!("s{next_id}");
            next_id += 1;
            steps.push(PlanStep {
                id: rid,
                label: format!("Read {fname}"),
                tool: PlanTool::ReadDocument,
                args: json!({ "path": format!("${doc_sid}.top_path"), "start_line": 1 }),
                depends_on: vec![doc_sid],
            });
        }

        return Some(ExecutionPlan {
            intent: PlanIntent::Analyze,
            steps,
            synthesis_blueprint: vec![
                "Answer every part of the user's request concisely in bullets, citing exact [M#] messages and [D#] documents.".into(),
                "Include exact dates, numbers, and names directly from the retrieved sources without fabricating missing items.".into(),
            ],
            reply_channel: connector.map(String::from),
            planner_source: "deterministic".into(),
            fallback_from: None,
            fallback_kind: None,
        });
    }

    // Pattern B: Multi-file lookup or comparison naming 2-3 explicit files.
    if !mentions_msg && files.len() >= 2 && files.len() <= 3 {
        let mut steps = Vec::new();
        let mut doc_step_ids = Vec::new();
        let mut next_id = 1usize;
        for fname in &files {
            let sid = format!("s{next_id}");
            next_id += 1;
            steps.push(PlanStep {
                id: sid.clone(),
                label: format!("Search document {fname}"),
                tool: PlanTool::SearchDocuments,
                args: json!({ "query": fname, "limit": 3 }),
                depends_on: Vec::new(),
            });
            doc_step_ids.push((sid, fname.clone()));
        }
        for (doc_sid, fname) in doc_step_ids {
            let rid = format!("s{next_id}");
            next_id += 1;
            steps.push(PlanStep {
                id: rid,
                label: format!("Read {fname}"),
                tool: PlanTool::ReadDocument,
                args: json!({ "path": format!("${doc_sid}.top_path"), "start_line": 1 }),
                depends_on: vec![doc_sid],
            });
        }
        let intent = if lower.contains("compare") || lower.contains("contrast") || lower.contains("difference") {
            PlanIntent::Compare
        } else {
            PlanIntent::Analyze
        };
        return Some(ExecutionPlan {
            intent,
            steps,
            synthesis_blueprint: vec![
                "Answer directly from each named file in the local documents ([D#]), citing each file's exact [D#] ID.".into(),
                "Report exact values, figures, and names without guessing or fabricating.".into(),
            ],
            reply_channel: None,
            planner_source: "deterministic".into(),
            fallback_from: None,
            fallback_kind: None,
        });
    }

    None
}

/// True when we can tell *upfront from the query alone* (before running any local or web search)
/// that the turn should go straight into the DAG Planner — avoiding redundant pre-plan searches!
pub fn should_plan_upfront(query: &str, force_plan: bool, mode: PlannerMode) -> bool {
    match mode {
        PlannerMode::Off => return false,
        PlannerMode::Explicit => return force_plan,
        PlannerMode::Always => return !query.trim().is_empty(),
        PlannerMode::Adaptive | PlannerMode::LocalOnly => {}
    }
    if force_plan {
        return true;
    }

    let trimmed = query.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let word_count = trimmed.split_whitespace().count();

    // 1. Multi-clause / multi-step / comparative / cross-source / verification intent signals.
    let multi_step_markers = [
        "compare ",
        "contrast ",
        "cross-check",
        "cross check",
        "verify ",
        "check online",
        "check if ",
        "what am i missing",
        "what's missing",
        "difference between",
        "differences between",
        "step by step",
        "step-by-step",
        "timeline",
        "pros and cons",
        "based on ",
        "according to ",
        "against my ",
        "with my ",
        "and verify",
        "and compare",
        "and draft",
        "and reply",
        "and summarize",
        "and check",
        "and tell me",
        "and explain",
        "then draft",
        "then reply",
        "then verify",
        "then summarize",
    ];
    if multi_step_markers.iter().any(|m| lower.contains(m)) {
        return true;
    }

    // 2. Mentions BOTH messaging AND documents/web in a single prompt.
    //    Exclude `"note to self"` / `"notes to self"` (a messaging self-chat phrase, not a local doc).
    let lower_no_self_note = lower
        .replace("notes to self", " ")
        .replace("note to self", " ");
    let explicit_files = extract_explicit_filenames(trimmed);
    let mentions_msg = ["email", "mail", "inbox", "whatsapp", "wa ", "message", "chat", "thread"]
        .iter()
        .any(|k| lower.contains(k));
    let mentions_doc = !explicit_files.is_empty()
        || [
            "pdf", "file", "doc", "document", "note", "notes", "paper", "code", "readme", "script",
        ]
        .iter()
        .any(|k| lower_no_self_note.contains(k));
    let mentions_web = ["online", "web", "website", "current", "official", "latest guidelines"]
        .iter()
        .any(|k| lower.contains(k));
    if explicit_files.len() >= 2
        || (mentions_msg && mentions_doc)
        || (mentions_msg && mentions_web)
        || (mentions_doc && mentions_web)
    {
        return true;
    }

    // 3. Longer analytical/reasoning prompts (>= 10 words) that benefit from structured blueprints.
    let analytical_lead = [
        "analyze",
        "analyse",
        "explain",
        "summarize",
        "summarise",
        "review",
        "evaluate",
        "why ",
        "how should",
        "what should",
        "prepare ",
        "outline ",
    ]
    .iter()
    .any(|k| lower.contains(k));
    analytical_lead && word_count >= 10
}

/// True when upfront planning did NOT run, but initial deterministic local recall returned 0 hits
/// on a personal/workspace query (`>= 3` words) — triggering recovery DAG planning without
/// wasting planning time on pure general-knowledge trivia.
pub fn should_plan_on_recall_miss(
    query: &str,
    docs_empty: bool,
    messages_empty: bool,
    mode: PlannerMode,
) -> bool {
    if !matches!(mode, PlannerMode::Adaptive | PlannerMode::LocalOnly) {
        return false;
    }
    docs_empty
        && messages_empty
        && query.split_whitespace().count() >= 3
        && crate::ai::prefers_local_only(query)
}

/// Combined helper preserved for callers/tests checking either upfront or recall-miss triggers.
pub fn should_auto_plan_query(
    query: &str,
    docs_empty: bool,
    messages_empty: bool,
    force_plan: bool,
    mode: PlannerMode,
) -> bool {
    should_plan_upfront(query, force_plan, mode)
        || should_plan_on_recall_miss(query, docs_empty, messages_empty, mode)
}

/// Builds the blind, zero-PII prompt sent to `agy` (Gemini 4 Neon).
/// Expects ONLY a pseudonymized query (`[PERSON_1]`, `[GROUP_1]`, `[USER_TEXT_1]`, etc.)
/// and abstract structural memory tags — NEVER raw message bodies, file contents, or PII.
pub fn build_blind_planner_prompt(
    sanitized_query: &str,
    memory_summary: Option<&str>,
    allow_web: bool,
    can_send_whatsapp: bool,
) -> String {
    let web_rule = if allow_web {
        "- `search_web`: {\"query\":\"...\"} (public/de-identified web search ONLY; never put [PERSON_n] or [USER_TEXT_n] in search_web)."
    } else {
        "- `search_web` is DISABLED for this turn (local-only mode); do NOT emit `search_web`."
    };
    let wa_rule = if can_send_whatsapp {
        "- `draft_whatsapp` is enabled when user asks to draft, compose, send, reply, or save a note to self (`Me (Self)`) on WhatsApp. omafind creates a confirmed WhatsApp draft automatically — NEVER tell the user you cannot access WhatsApp."
    } else {
        "- WhatsApp sending is read-only; never set intent to `draft_whatsapp`."
    };

    let mem_block = match memory_summary.filter(|s| !s.trim().is_empty()) {
        Some(m) => format!("\nActive abstract session context (no raw text):\n{m}\n"),
        None => String::new(),
    };

    format!(
        "\
You are an air-gapped JSON Execution Plan compiler for a local desktop assistant whose executor is a small local model.
CRITICAL: Do NOT call any tools, do NOT read any files, and do NOT emit prose or markdown fences. Output ONLY a single valid JSON object.

All private names, groups, emails, phones, paths, URLs, and quoted message bodies in the user query have been replaced with opaque placeholders like [PERSON_1], [GROUP_1], [PROJECT_1], [DOC_1], [EMAIL_1], [PATH_1], [URL_1], [USER_TEXT_1], [ENTITY_1].
Preserve those EXACT placeholder tokens verbatim in your step `args`, `label`, and `synthesis_blueprint` — the local daemon will re-hydrate them securely on-device.

Available local DAG tools (max 5 steps total; independent steps share empty `depends_on: []` so they run in parallel):
- `search_messages`: {{\"query\":\"keywords or empty\",\"sender\":\"optional placeholder or null\",\"connector\":\"email|whatsapp|null\",\"limit\":6}}
- `get_thread`: {{\"thread_id\":\"$s1.top_thread_id\",\"max_messages\":5}} (depends_on the search_messages step id)
- `search_documents`: {{\"query\":\"keywords\",\"path_prefix\":\"optional [PROJECT_n] or [PATH_n] or null\",\"limit\":6}}
- `read_document`: {{\"path\":\"$s2.top_path\",\"start_line\":1}} (depends_on a search_documents step id, or pass [PATH_1] directly; NEVER pass [URL_n] to `read_document` — [URL_n] is a web URL, not a local file)
- `search_contacts`: {{\"query\":\"[PERSON_1]\"}}
- `mail_triage`: {{\"mode\":\"digest|await_reply|receipts|stats\",\"since_days\":7,\"limit\":6}} (zero-LLM inbox digest, emails awaiting reply, or recent receipts)
{web_rule}

Output JSON schema:
{{
  \"intent\": \"lookup|analyze|compare|web_verify|draft_email|draft_whatsapp\",
  \"reply_channel\": \"email|whatsapp|null\",
  \"steps\": [
    {{
      \"id\": \"s1\",
      \"label\": \"short 3-6 word label\",
      \"tool\": \"search_messages|get_thread|search_documents|read_document|search_contacts|mail_triage|search_web\",
      \"args\": {{}},
      \"depends_on\": []
    }}
  ],
  \"synthesis_blueprint\": [
    \"Concrete instruction referencing source types like 'the local documents ([D#])', 'the retrieved messages ([M#])', or 'the web results ([W#])' — NEVER raw step IDs like s1/s2/s3/s4, and no leading numbers.\",
    \"Second concise instruction (2-4 total items, explicit about format and what NOT to fabricate).\"
  ]
}}

Rules:
- Emit minimal, non-redundant steps (1-4 steps; NEVER emit duplicate local or web searches).
- Only set `intent` to `draft_email` or `draft_whatsapp` if the user EXPLICITLY asked to draft, compose, write, send, reply, or save a note to self on email/WhatsApp. Verification/lookup queries MUST NOT draft.
{wa_rule}
- If the user wants the latest message from a contact/group, emit `search_messages` (with empty `query` and `sender` set to the placeholder) followed by `get_thread` (`thread_id: \"$s1.top_thread_id\"`).
- For `search_web` after a local message lookup, emit at most ONE `search_web` step (`\"query\": \"$s1.deidentified_query <public topic keywords>\"`, `depends_on: [\"s1\"]`).
- Keep `synthesis_blueprint` super concrete so a small local model executes it flawlessly without rambling or hallucinating.
{mem_block}
Pseudonymized user query:
{sanitized_query}"
    )
}

/// Extracts and validates an `ExecutionPlan` from raw LLM JSON output:
/// - Strips markdown fences or leading/trailing commentary around `{ ... }`
/// - Enforces max 5 steps and max 5 blueprint items
/// - Strips invalid `depends_on` references and rejects cyclic dependencies via Kahn's topological sort
pub fn parse_and_validate_execution_plan(
    raw: &str,
    planner_source: impl Into<String>,
) -> Result<ExecutionPlan, String> {
    let cleaned = extract_json_object_slice(raw)
        .ok_or_else(|| "Planner returned no JSON object".to_string())?;
    let mut plan: ExecutionPlan =
        serde_json::from_str(cleaned).map_err(|e| format!("Invalid ExecutionPlan JSON: {e}"))?;

    plan.planner_source = planner_source.into();
    // Fallback provenance is daemon-owned metadata; never trust it from model-emitted JSON.
    plan.fallback_from = None;
    plan.fallback_kind = None;
    plan.reply_channel = plan
        .reply_channel
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "email" | "whatsapp"));

    // Cap steps & normalize IDs / labels.
    plan.steps.truncate(5);
    let mut seen_ids = HashSet::new();
    let mut next_auto = 1usize;
    for step in &mut plan.steps {
        step.id = step.id.trim().to_string();
        if step.id.is_empty() || !seen_ids.insert(step.id.clone()) {
            loop {
                let cand = format!("s{next_auto}");
                next_auto += 1;
                if seen_ids.insert(cand.clone()) {
                    step.id = cand;
                    break;
                }
            }
        }
        if step.label.trim().is_empty() {
            step.label = step.tool.as_str().replace('_', " ");
        } else {
            step.label = step.label.trim().chars().take(64).collect();
        }
        if !step.args.is_object() {
            step.args = json!({});
        }
    }

    // Deduplicate identical `(tool, canonical_args)` steps (and cap `SearchWeb` to distinct queries)
    // while rewiring any downstream `depends_on` / `$dup_id.` bindings to the kept step ID.
    let mut kept_steps: Vec<PlanStep> = Vec::with_capacity(plan.steps.len());
    let mut sig_to_id: HashMap<String, String> = HashMap::new();
    let mut id_remap: HashMap<String, String> = HashMap::new();
    for mut step in plan.steps {
        for (old_id, new_id) in &id_remap {
            for dep in &mut step.depends_on {
                if dep == old_id {
                    *dep = new_id.clone();
                }
            }
            rewrite_json_step_refs(&mut step.args, old_id, new_id);
        }
        let sig = format!("{}:{}", step.tool.as_str(), step.args);
        if let Some(existing_id) = sig_to_id.get(&sig) {
            id_remap.insert(step.id.clone(), existing_id.clone());
            continue;
        }
        sig_to_id.insert(sig, step.id.clone());
        kept_steps.push(step);
    }
    plan.steps = kept_steps;

    // Remove self-dependencies and unknown step IDs.
    let valid_ids: HashSet<String> = plan.steps.iter().map(|s| s.id.clone()).collect();
    for step in &mut plan.steps {
        let own = step.id.clone();
        step.depends_on
            .retain(|d| d != &own && valid_ids.contains(d));
        step.depends_on.sort();
        step.depends_on.dedup();
    }

    // Kahn's topological sort check to guarantee acyclicity.
    let mut in_deg: HashMap<String, usize> = HashMap::new();
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();
    for s in &plan.steps {
        in_deg.insert(s.id.clone(), s.depends_on.len());
        for dep in &s.depends_on {
            adj.entry(dep.clone()).or_default().push(s.id.clone());
        }
    }
    let mut queue: VecDeque<String> = in_deg
        .iter()
        .filter(|(_, deg)| **deg == 0)
        .map(|(id, _)| id.clone())
        .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        if let Some(nexts) = adj.get(&u) {
            for v in nexts {
                if let Some(d) = in_deg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        queue.push_back(v.clone());
                    }
                }
            }
        }
    }
    if visited != plan.steps.len() {
        return Err("ExecutionPlan contains a cyclic dependency".into());
    }

    // Cap & clean synthesis blueprint items (strip leading numbering like `1. ` or `- ` so
    // small local models don't echo `- 1. ...` double-bullets, and rewrite leaked DAG step IDs
    // like `s1`/`s2` into the real evidence labels `[D#]`/`[M#]`/`[W#]` the synthesizer sees).
    let step_labels: HashMap<String, &'static str> = plan
        .steps
        .iter()
        .map(|s| (s.id.clone(), step_tool_evidence_label(s.tool)))
        .collect();
    plan.synthesis_blueprint = plan
        .synthesis_blueprint
        .into_iter()
        .map(|s| rewrite_blueprint_step_ids(strip_leading_list_marker(s.trim()), &step_labels))
        .filter(|s| !s.is_empty())
        .take(5)
        .collect();

    Ok(plan)
}

fn step_tool_evidence_label(tool: PlanTool) -> &'static str {
    match tool {
        PlanTool::SearchDocuments | PlanTool::ReadDocument => "the local documents ([D#])",
        PlanTool::SearchMessages | PlanTool::GetThread | PlanTool::MailTriage => {
            "the retrieved messages ([M#])"
        }
        PlanTool::SearchWeb => "the web results ([W#])",
        PlanTool::SearchContacts => "the contact records",
    }
}

/// Replaces leaked lowercase DAG step IDs (`s1`, `s1 and s2`, `s1/s2`) in `synthesis_blueprint`
/// with plain evidence labels matching `[D#]`/`[M#]`/`[W#]`, avoiding uppercase terms like `S3`.
fn rewrite_blueprint_step_ids(line: &str, step_labels: &HashMap<String, &'static str>) -> String {
    if step_labels.is_empty() {
        return line.to_string();
    }
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    let mut last_label: Option<&'static str> = None;

    while i < bytes.len() {
        // Match standalone lowercase step ID present in `step_labels` (e.g. `s1`..`s5`).
        // Disallow `/` immediately before `s#` (file paths like `docs/s1/`) unless it is a
        // slash-separator right after a previously rewritten step label (`s1/s2`).
        if bytes[i] == b's' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let prev_is_step_slash = last_label.is_some_and(|lbl| {
                out.strip_suffix('/')
                    .or_else(|| out.strip_suffix(" / "))
                    .is_some_and(|p| p.ends_with(lbl))
            });
            let prev_ok = i == 0
                || prev_is_step_slash
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || matches!(bytes[i - 1], b'_' | b'$' | b'/'));
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let next_ok =
                j == bytes.len() || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_');
            if prev_ok && next_ok {
                if let Some(&label) = step_labels.get(&line[i..j]) {
                    // Check if immediately preceded by a connector joining the same label
                    // (` and `, ` / `, `/`, `, `) so `s1 and s2` collapses cleanly.
                    let mut collapsed = false;
                    if let Some(prev) = last_label {
                        if prev == label {
                            for sep in [" and ", " / ", "/", ", "] {
                                if let Some(prefix) = out.strip_suffix(sep) {
                                    if prefix.ends_with(label) {
                                        out.truncate(prefix.len());
                                        collapsed = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !collapsed {
                        out.push_str(label);
                    }
                    last_label = Some(label);
                    i = j;
                    continue;
                }
            }
        }
        // Reset duplicate-collapse tracking once text moves past a connector.
        let ch = line[i..].chars().next().unwrap();
        if ch.is_alphanumeric() && !matches!(ch, 'a' | 'n' | 'd') {
            last_label = None;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_leading_list_marker(s: &str) -> &str {
    let mut cur = s.trim();
    if let Some(rest) = cur.strip_prefix("- ").or_else(|| cur.strip_prefix("* ")) {
        cur = rest.trim_start();
    }
    let digits = cur.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 && digits <= 2 {
        let after = &cur[digits..];
        if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            return rest.trim_start();
        }
    }
    cur
}

fn rewrite_json_step_refs(v: &mut Value, old_id: &str, new_id: &str) {
    let from = format!("${old_id}.");
    let to = format!("${new_id}.");
    match v {
        Value::String(s) if s.contains(&from) => *s = s.replace(&from, &to),
        Value::Array(arr) => {
            for item in arr {
                rewrite_json_step_refs(item, old_id, new_id);
            }
        }
        Value::Object(map) => {
            for val in map.values_mut() {
                rewrite_json_step_refs(val, old_id, new_id);
            }
        }
        _ => {}
    }
}

fn extract_json_object_slice(raw: &str) -> Option<&str> {
    let stripped = crate::util::strip_markdown_json_fence(raw);
    if stripped.starts_with('{') && stripped.ends_with('}') {
        return Some(stripped);
    }
    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    (end >= start).then(|| &stripped[start..=end])
}

// ---------------------------------------------------------------------------
// Reversible Zero-PII Privacy Pseudonymizer (`PrivacyPseudonymizer`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PseudonymizedQuery {
    pub sanitized_query: String,
    pub memory_summary: Option<String>,
    /// Placeholder -> original local value (kept strictly on-device, never transmitted!).
    reverse_map: Vec<(String, String)>,
}

impl PseudonymizedQuery {
    /// Re-hydrates all `[TAG_N]` placeholders back into their real local values on-device.
    pub fn rehydrate(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (placeholder, original) in &self.reverse_map {
            if out.contains(placeholder.as_str()) {
                out = out.replace(placeholder.as_str(), original);
            }
        }
        out
    }

    /// Re-hydrates every string inside an `ExecutionPlan` (`label`, `args`, `synthesis_blueprint`)
    /// strictly on-device after receiving the blind plan from the cloud.
    pub fn rehydrate_plan(&self, plan: &mut ExecutionPlan) {
        for step in &mut plan.steps {
            step.label = self.rehydrate(&step.label);
            self.rehydrate_json_value(&mut step.args);
        }
        for line in &mut plan.synthesis_blueprint {
            *line = self.rehydrate(line);
        }
    }

    fn rehydrate_json_value(&self, v: &mut Value) {
        match v {
            Value::String(s) => *s = self.rehydrate(s),
            Value::Array(arr) => {
                for item in arr {
                    self.rehydrate_json_value(item);
                }
            }
            Value::Object(map) => {
                for val in map.values_mut() {
                    self.rehydrate_json_value(val);
                }
            }
            _ => {}
        }
    }

    pub fn placeholder_count(&self) -> usize {
        self.reverse_map.len()
    }

    /// Structural round-trip invariant: every placeholder emitted in `sanitized_query` (excluding
    /// working-memory `[DOC_N]` full-path expansions) must originate verbatim from `raw_query`,
    /// and rehydrating `sanitized_query` must reproduce the query's wording without silently
    /// mutating a single word into an unrelated multi-word contact/brand name.
    pub fn verify_roundtrip_invariant(&self, raw_query: &str) -> Result<(), String> {
        let raw_lower = redact_secrets(raw_query.trim()).to_ascii_lowercase();
        for (tag, orig) in &self.reverse_map {
            if !self.sanitized_query.contains(tag.as_str()) {
                continue;
            }
            if tag.starts_with("[DOC_") {
                continue;
            }
            let orig_lower = orig.trim().to_ascii_lowercase();
            if !orig_lower.is_empty() && !raw_lower.contains(&orig_lower) {
                return Err(format!(
                    "placeholder {tag} maps to `{orig}` which is not present in raw query"
                ));
            }
        }
        Ok(())
    }
}

struct MaskState {
    counters: HashMap<&'static str, usize>,
    forward: HashMap<String, String>,
    reverse: Vec<(String, String)>,
}

impl MaskState {
    fn new() -> Self {
        Self {
            counters: HashMap::new(),
            forward: HashMap::new(),
            reverse: Vec::new(),
        }
    }

    fn alloc(&mut self, prefix: &'static str, original: &str) -> String {
        let trimmed = original.trim();
        let key = format!("{prefix}:{}", trimmed.to_ascii_lowercase());
        if let Some(existing) = self.forward.get(&key) {
            return existing.clone();
        }
        let n = self.counters.entry(prefix).or_insert(0);
        *n += 1;
        let tag = format!("[{prefix}_{n}]");
        self.forward.insert(key, tag.clone());
        self.reverse.push((tag.clone(), trimmed.to_string()));
        tag
    }
}

/// Pseudonymizes ONLY the user's query and abstract working-memory labels into opaque `[TAG_N]`
/// placeholders using the live local `EntityIndex`, secret scanner, and conservative contact/path/
/// quoted-body guards. Zero PII or raw local content is included in `sanitized_query` or `memory_summary`.
pub fn pseudonymize_for_cloud_planner(
    raw_query: &str,
    entity_index: &EntityIndex,
    working_memory_contacts: &[String],
    working_memory_docs: &[String],
) -> PseudonymizedQuery {
    let mut state = MaskState::new();
    let mut text = raw_query.trim().to_string();

    // 1. Scrub any secrets/API tokens/PEMs FIRST (irreversible redaction) so raw secrets can
    //    never be captured inside quoted `[USER_TEXT_N]` payloads or `reverse_map` (and so the
    //    round-trip invariant stays consistent with `redact_secrets(raw_query)`).
    text = redact_secrets(&text);

    // 2. Mask quoted literal text payloads (e.g. `saying "my blood test came back normal"` -> `[USER_TEXT_1]`)
    //    so personal message bodies NEVER leave the device!
    text = mask_quoted_payloads(&text, &mut state);

    // 3. Mask explicit email addresses (`alice.smith@corp.com` -> `[EMAIL_1]`).
    text = mask_emails(&text, &mut state);

    // 3b. Mask explicit HTTP/HTTPS URLs (`https://...` -> `[URL_1]`) BEFORE path masking so
    //     URLs (even when glued to trailing punctuation like `whatsapp?https://...`) are never
    //     misclassified as local filesystem `[PATH_1]` and query tokens never leak to cloud planners.
    text = mask_urls(&text, &mut state);

    // 4. Mask explicit filesystem paths (`~/Documents/tax.pdf`, `/home/user/file.md` -> `[PATH_1]`).
    text = mask_paths(&text, &mut state);

    // 5. Mask phone numbers, long numeric IDs, and currency amounts (`+91 9876543210`, `₹5000`, `123456` -> `[PHONE_1]` / `[NUM_1]`).
    text = mask_numbers_and_phones(&text, &mut state);

    // 6. Mask all entities linked by the live local `EntityIndex` (exact, compact, and fuzzy matches!)
    //    plus active working-memory contacts & doc basenames, longest phrase first.
    //    For linked query entities we ALWAYS rehydrate back to the exact matched substring from the
    //    user's query (`None` override) so a 1-word noun can NEVER silently expand into an unrelated
    //    multi-word brand/contact display name (e.g. `"design"` -> `"Canva Design School"`).
    let mut entity_candidates: Vec<(String, &'static str, Option<String>)> = Vec::new();
    for le in entity_index.link_query(raw_query) {
        let tag_kind = match le.kind {
            EntityKind::WhatsAppChat => "GROUP",
            EntityKind::Contact => "PERSON",
            EntityKind::ProjectRoot => "PROJECT",
        };
        if !le.matched_phrase.trim().is_empty() {
            entity_candidates.push((le.matched_phrase.clone(), tag_kind, None));
        }
        if !le.canonical_name.trim().is_empty()
            && !le.canonical_name.eq_ignore_ascii_case(&le.matched_phrase)
        {
            entity_candidates.push((le.canonical_name.clone(), tag_kind, None));
        }
    }
    for c in working_memory_contacts {
        let ct = c.trim();
        if ct.len() >= 2 {
            entity_candidates.push((ct.to_string(), "PERSON", None));
        }
    }
    for d in working_memory_docs {
        let dt = d.trim();
        if !dt.is_empty() {
            let base = std::path::Path::new(dt)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(dt);
            if base.len() >= 3 {
                entity_candidates.push((base.to_string(), "DOC", Some(dt.to_string())));
            }
            if dt.len() >= 3 {
                entity_candidates.push((dt.to_string(), "DOC", Some(dt.to_string())));
            }
        }
    }
    // Sort longest first so `"Alex Rivera"` masks before `"Alex"`.
    entity_candidates.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    for (needle, tag_kind, canonical_override) in entity_candidates {
        text = replace_case_insensitive_word_span(&text, &needle, |matched| {
            let rehydrate_val = canonical_override.as_deref().unwrap_or(matched);
            state.alloc(tag_kind, rehydrate_val)
        });
    }

    // 7. Mask any remaining indexed personal PII tokens (first/last names or handles in `EntityIndex`)
    //    that appeared standalone in the query, while protecting ordinary lowercase English words
    //    that only happen to appear inside multi-word newsletter/brand names.
    let pii_tokens = entity_index.personal_pii_tokens(None);
    if !pii_tokens.is_empty() {
        text = mask_known_pii_words(&text, &pii_tokens, entity_index, &mut state);
    }

    // 8. Conservative fallback guard: mask unknown handles (`user1994`, `@handle`) or unknown
    //    proper-noun names immediately after contact prepositions (`from `, `to `, `with `, `reply to `)
    //    so even unindexed names or typos NEVER leave the device!
    text = mask_unindexed_contact_phrases(&text, &mut state);

    // Build abstract working-memory summary strictly using placeholders (never raw names/paths).
    let mut mem_lines = Vec::new();
    if !working_memory_contacts.is_empty() {
        let tags: Vec<String> = working_memory_contacts
            .iter()
            .take(3)
            .filter(|c| !c.trim().is_empty())
            .map(|c| state.alloc("PERSON", c))
            .collect();
        if !tags.is_empty() {
            mem_lines.push(format!("- Active contacts: {}", tags.join(", ")));
        }
    }
    if !working_memory_docs.is_empty() {
        let tags: Vec<String> = working_memory_docs
            .iter()
            .take(3)
            .filter(|d| !d.trim().is_empty())
            .map(|d| state.alloc("DOC", d))
            .collect();
        if !tags.is_empty() {
            mem_lines.push(format!("- Active documents: {}", tags.join(", ")));
        }
    }

    let pq = PseudonymizedQuery {
        sanitized_query: text,
        memory_summary: (!mem_lines.is_empty()).then(|| mem_lines.join("\n")),
        reverse_map: state.reverse,
    };
    if let Err(err) = pq.verify_roundtrip_invariant(raw_query) {
        eprintln!("[omafind] pseudonymizer round-trip invariant warning: {err}");
        debug_assert!(false, "pseudonymizer round-trip invariant violated: {err}");
    }
    pq
}

fn mask_quoted_payloads(input: &str, state: &mut MaskState) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let close_quote = match ch {
            '"' => Some('"'),
            '\u{201C}' => Some('\u{201D}'),
            '\'' if i == 0 || chars[i - 1].is_whitespace() => Some('\''),
            '\u{2018}' if i == 0 || chars[i - 1].is_whitespace() => Some('\u{2019}'),
            _ => None,
        };
        if let Some(closing) = close_quote {
            let is_single = matches!(closing, '\'' | '\u{2019}');
            let rel_end = if is_single {
                // Single quotes only close at a word boundary (never inside contractions like
                // `doctor's`, `don't`, or `it's`).
                chars[i + 1..].iter().enumerate().find_map(|(k, &c)| {
                    if c != closing {
                        return None;
                    }
                    let abs = i + 1 + k;
                    let next_is_alnum = chars.get(abs + 1).is_some_and(|n| n.is_alphanumeric());
                    let prev_is_alnum = abs > 0 && chars[abs - 1].is_alphanumeric();
                    if prev_is_alnum && next_is_alnum {
                        None
                    } else {
                        Some(k)
                    }
                })
            } else {
                chars[i + 1..].iter().position(|&c| c == closing)
            };
            if let Some(rel_end) = rel_end {
                let end = i + 1 + rel_end;
                let inner: String = chars[i + 1..end].iter().collect();
                let trimmed = inner.trim();
                if trimmed.len() >= 3 {
                    let tag = state.alloc("USER_TEXT", trimmed);
                    out.push_str(&tag);
                    i = end + 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn mask_emails(input: &str, state: &mut MaskState) -> String {
    let mut out = String::with_capacity(input.len());
    let mut tok = String::new();
    let flush = |tok: &mut String, out: &mut String, state: &mut MaskState| {
        if tok.is_empty() {
            return;
        }
        let trimmed = tok.trim_matches(|c: char| matches!(c, '<' | '>' | ',' | ';' | ')' | '('));
        if is_email_like(trimmed) {
            let lead = &tok[..tok.find(trimmed).unwrap_or(0)];
            let trail = &tok[lead.len() + trimmed.len()..];
            out.push_str(lead);
            out.push_str(&state.alloc("EMAIL", trimmed));
            out.push_str(trail);
        } else {
            out.push_str(tok);
        }
        tok.clear();
    };
    for ch in input.chars() {
        if ch.is_whitespace() {
            flush(&mut tok, &mut out, state);
            out.push(ch);
        } else {
            tok.push(ch);
        }
    }
    flush(&mut tok, &mut out, state);
    out
}

fn is_email_like(s: &str) -> bool {
    let Some((local, dom)) = s.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && dom.contains('.')
        && !dom.starts_with('.')
        && !dom.ends_with('.')
        && local
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
        && dom
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
}

fn mask_urls(input: &str, state: &mut MaskState) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let next_pos = find_http_scheme(rest);
        let Some(pos) = next_pos else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let raw_end = after
            .find(|c: char| {
                c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | '<' | '`')
            })
            .unwrap_or(after.len());
        let candidate = &after[..raw_end];
        let trimmed = candidate.trim_end_matches(['.', ',', ';', '!']);
        let trimmed = if trimmed.ends_with('?') && trimmed.matches('?').count() == 1 {
            trimmed.trim_end_matches('?')
        } else {
            trimmed
        };
        if trimmed.len() > "https://".len()
            || (trimmed.to_ascii_lowercase().starts_with("http://")
                && trimmed.len() > "http://".len() + 2)
        {
            out.push_str(&state.alloc("URL", trimmed));
            let consumed = trimmed.len();
            rest = &after[consumed..];
        } else {
            let step = after.chars().next().map_or(1, char::len_utf8);
            out.push_str(&after[..step]);
            rest = &after[step..];
        }
    }
    out
}

fn find_http_scheme(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if !s.is_char_boundary(i) {
            continue;
        }
        let tail = &s[i..];
        if (tail.len() >= 8 && tail[..8].eq_ignore_ascii_case("https://"))
            || (tail.len() >= 7 && tail[..7].eq_ignore_ascii_case("http://"))
        {
            return Some(i);
        }
    }
    None
}

fn mask_paths(input: &str, state: &mut MaskState) -> String {
    let mut out = String::with_capacity(input.len());
    let mut tok = String::new();
    let flush = |tok: &mut String, out: &mut String, state: &mut MaskState| {
        if tok.is_empty() {
            return;
        }
        let cleaned = tok.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | '(' | '?' | '!'));
        let has_url_or_tag = cleaned.contains("://")
            || cleaned.contains("[URL_")
            || cleaned.contains("[EMAIL_")
            || cleaned.contains("[USER_TEXT_");
        let looks_like_path = !has_url_or_tag
            && (cleaned.starts_with("~/")
                || cleaned.starts_with("/home/")
                || cleaned.starts_with("/Users/")
                || cleaned.starts_with("/tmp/")
                || cleaned.starts_with("/etc/")
                || cleaned.starts_with("/var/")
                || cleaned.starts_with("/opt/")
                || cleaned.starts_with("./")
                || cleaned.starts_with("../")
                || (cleaned.contains('/')
                    && cleaned.len() >= 5
                    && !cleaned.contains('?')
                    && !cleaned.starts_with('[')
                    && (cleaned.starts_with('/')
                        || cleaned.matches('/').count() >= 2
                            && !cleaned
                                .split('/')
                                .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_ascii_digit()))
                        || cleaned
                            .rsplit('/')
                            .next()
                            .and_then(|base| base.rsplit_once('.'))
                            .is_some_and(|(stem, ext)| {
                                !stem.is_empty()
                                    && (1..=6).contains(&ext.len())
                                    && ext.chars().all(|c| c.is_ascii_alphanumeric())
                            }))));
        if looks_like_path {
            let lead = &tok[..tok.find(cleaned).unwrap_or(0)];
            let trail = &tok[lead.len() + cleaned.len()..];
            out.push_str(lead);
            out.push_str(&state.alloc("PATH", cleaned));
            out.push_str(trail);
        } else {
            out.push_str(tok);
        }
        tok.clear();
    };
    for ch in input.chars() {
        if ch.is_whitespace() {
            flush(&mut tok, &mut out, state);
            out.push(ch);
        } else {
            tok.push(ch);
        }
    }
    flush(&mut tok, &mut out, state);
    out
}

fn is_phone_part(tok: &str) -> bool {
    let cleaned = tok.trim_matches(|c: char| matches!(c, ',' | ';' | '?' | '!' | '.'));
    !cleaned.is_empty()
        && cleaned.chars().any(|c| c.is_ascii_digit())
        && cleaned
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '(' | ')' | '.'))
}

fn mask_spaced_phones(input: &str, state: &mut MaskState) -> String {
    let words: Vec<&str> = input.split_whitespace().collect();
    if words.len() < 2 {
        return input.to_string();
    }
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        if !words[i].starts_with('[') && is_phone_part(words[i]) {
            let mut j = i;
            let mut total_digits = 0usize;
            while j < words.len() && (j - i) < 4 && !words[j].starts_with('[') && is_phone_part(words[j]) {
                let c = words[j].trim_matches(|ch: char| matches!(ch, ',' | ';' | '?' | '!' | '.'));
                total_digits += c.chars().filter(|ch| ch.is_ascii_digit()).count();
                let has_trailing_stop = words[j].ends_with([',', ';', '?', '!']);
                j += 1;
                if has_trailing_stop {
                    break;
                }
            }
            if (j - i) >= 2 && total_digits >= 10 {
                let raw_span = words[i..j].join(" ");
                let cleaned = raw_span.trim_end_matches([',', ';', '?', '!', '.']);
                let trail = &raw_span[cleaned.len()..];
                out.push(format!("{}{trail}", state.alloc("PHONE", cleaned)));
                i = j;
                continue;
            }
        }
        out.push(words[i].to_string());
        i += 1;
    }
    out.join(" ")
}

fn mask_numbers_and_phones(input: &str, state: &mut MaskState) -> String {
    let spaced = mask_spaced_phones(input, state);
    let input = spaced.as_str();
    let mut out = String::with_capacity(input.len());
    let mut tok = String::new();
    let flush = |tok: &mut String, out: &mut String, state: &mut MaskState| {
        if tok.is_empty() {
            return;
        }
        if tok.starts_with('[') && tok.ends_with(']') {
            out.push_str(tok);
            tok.clear();
            return;
        }
        let cleaned = tok.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | '(' | '?' | '!' | '.'));
        let digit_count = cleaned.chars().filter(|c| c.is_ascii_digit()).count();
        let is_currency = (cleaned.starts_with('$')
            || cleaned.starts_with('₹')
            || cleaned.starts_with('€')
            || cleaned.starts_with('£'))
            && digit_count >= 1;
        let is_phone_or_id = digit_count >= 6
            && cleaned
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '(' | ')' | '.'));
        if is_phone_or_id {
            let lead = &tok[..tok.find(cleaned).unwrap_or(0)];
            let trail = &tok[lead.len() + cleaned.len()..];
            let prefix = if cleaned.starts_with('+') || digit_count >= 10 {
                "PHONE"
            } else {
                "NUM"
            };
            out.push_str(lead);
            out.push_str(&state.alloc(prefix, cleaned));
            out.push_str(trail);
        } else if is_currency {
            let lead = &tok[..tok.find(cleaned).unwrap_or(0)];
            let trail = &tok[lead.len() + cleaned.len()..];
            out.push_str(lead);
            out.push_str(&state.alloc("NUM", cleaned));
            out.push_str(trail);
        } else {
            out.push_str(tok);
        }
        tok.clear();
    };
    for ch in input.chars() {
        if ch.is_whitespace() {
            flush(&mut tok, &mut out, state);
            out.push(ch);
        } else {
            tok.push(ch);
        }
    }
    flush(&mut tok, &mut out, state);
    out
}

fn find_placeholder_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            let mut saw_underscore = false;
            let mut saw_digit = false;
            while j < bytes.len()
                && (bytes[j].is_ascii_uppercase()
                    || bytes[j].is_ascii_digit()
                    || bytes[j] == b'_')
            {
                if bytes[j] == b'_' {
                    saw_underscore = true;
                } else if bytes[j].is_ascii_digit() {
                    saw_digit = true;
                }
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b']' && saw_underscore && saw_digit && j > i + 3 {
                spans.push((i, j + 1));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    spans
}

fn replace_case_insensitive_word_span<F>(text: &str, needle: &str, mut replacement: F) -> String
where
    F: FnMut(&str) -> String,
{
    let needle_trimmed = needle.trim();
    if needle_trimmed.len() < 2 {
        return text.to_string();
    }
    let text_lower = text.to_ascii_lowercase();
    let needle_lower = needle_trimmed.to_ascii_lowercase();
    // Only safe to slice `text` with byte indices from `text_lower` when ASCII-length-aligned.
    if text_lower.len() != text.len() {
        return text.to_string();
    }
    let placeholder_spans = find_placeholder_spans(text);
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    while pos < text.len() {
        if let Some(rel) = text_lower[pos..].find(&needle_lower) {
            let start = pos + rel;
            let end = start + needle_lower.len();
            let inside_placeholder = placeholder_spans
                .iter()
                .any(|&(s, e)| start >= s && start < e);
            let left_ok = start == 0
                || !text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            let right_ok = end == text.len()
                || !text[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if !inside_placeholder && left_ok && right_ok {
                out.push_str(&text[pos..start]);
                out.push_str(&replacement(&text[start..end]));
                pos = end;
            } else {
                out.push_str(&text[pos..end]);
                pos = end;
            }
        } else {
            out.push_str(&text[pos..]);
            break;
        }
    }
    out
}

fn mask_known_pii_words(
    input: &str,
    pii_tokens: &HashSet<String>,
    entity_index: &EntityIndex,
    state: &mut MaskState,
) -> String {
    let mut out = String::with_capacity(input.len());
    let mut tok = String::new();
    let mut prev_lower = String::new();
    let flush = |tok: &mut String,
                 out: &mut String,
                 prev_lower: &mut String,
                 state: &mut MaskState| {
        if tok.is_empty() {
            return;
        }
        if tok.starts_with('[') && tok.ends_with(']') {
            out.push_str(tok);
            prev_lower.clear();
            tok.clear();
            return;
        }
        let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}');
        let base = cleaned
            .strip_suffix("'s")
            .or_else(|| cleaned.strip_suffix("'S"))
            .or_else(|| cleaned.strip_suffix("\u{2019}s"))
            .or_else(|| cleaned.strip_suffix("\u{2019}S"))
            .unwrap_or(cleaned)
            .trim_matches(|c: char| !c.is_alphanumeric());
        let lw = base.to_ascii_lowercase();
        let is_capitalized = base.chars().next().is_some_and(|c| c.is_uppercase());
        let has_handle_shape = base.chars().any(|c| c.is_ascii_digit()) || base.contains('_');
        let after_contact_cue = matches!(
            prev_lower.as_str(),
            "from"
                | "to"
                | "with"
                | "email"
                | "emails"
                | "mail"
                | "message"
                | "messages"
                | "whatsapp"
                | "wa"
                | "chat"
                | "group"
                | "reply"
                | "contact"
                | "about"
                | "ask"
                | "call"
                | "ping"
                | "tell"
                | "by"
        );
        let is_direct_single = entity_index.is_exact_single_word_contact(&lw);
        if lw.len() >= 3
            && pii_tokens.contains(&lw)
            && (is_capitalized || has_handle_shape || after_contact_cue || is_direct_single)
        {
            let lead = &tok[..tok.find(base).unwrap_or(0)];
            let trail = &tok[lead.len() + base.len()..];
            out.push_str(lead);
            out.push_str(&state.alloc("PERSON", base));
            out.push_str(trail);
        } else {
            out.push_str(tok);
        }
        *prev_lower = lw;
        tok.clear();
    };
    for ch in input.chars() {
        if ch.is_whitespace() {
            flush(&mut tok, &mut out, &mut prev_lower, state);
            out.push(ch);
        } else {
            tok.push(ch);
        }
    }
    flush(&mut tok, &mut out, &mut prev_lower, state);
    out
}

const CONTACT_LEAD_PREPOSITIONS: &[&str] = &[
    "from", "to", "with", "contact", "email", "message", "whatsapp", "chat", "group",
];

const SAFE_COMMON_WORDS: &[&str] = &[
    "the", "my", "our", "your", "his", "her", "their", "this", "that", "a", "an", "latest",
    "last", "recent", "new", "old", "all", "any", "me", "it", "them", "him", "inbox", "sent",
    "email", "emails", "mail", "whatsapp", "wa", "message", "messages", "chat", "chats", "group",
    "thread", "file", "files", "document", "documents", "doc", "docs", "pdf", "note", "notes",
    "paper", "online", "web", "and", "or", "for", "about", "on", "in", "at", "by", "of",
    "saying", "say", "check", "verify", "draft", "reply", "send", "compare", "summarize",
    "explain", "find", "show", "get", "read", "today", "yesterday", "week", "month", "year",
    "eligibility", "program", "patient", "assistance", "details", "status", "update", "report",
];

fn mask_unindexed_contact_phrases(input: &str, state: &mut MaskState) -> String {
    let words: Vec<&str> = input.split_whitespace().collect();
    if words.is_empty() {
        return input.to_string();
    }
    let mut out_words: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let w = words[i];
        let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '@');
        let lower = clean.to_ascii_lowercase();

        // Mask handle-like tokens (`@username` or alnum+digits like `alexrivera99`).
        let is_handle = !w.starts_with('[')
            && (clean.starts_with('@') && clean.len() >= 3
                || (clean.len() >= 6
                    && clean.chars().any(|c| c.is_ascii_alphabetic())
                    && clean.chars().filter(|c| c.is_ascii_digit()).count() >= 2
                    && clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')));
        if is_handle {
            let lead = &w[..w.find(clean).unwrap_or(0)];
            let trail = &w[lead.len() + clean.len()..];
            out_words.push(format!("{lead}{}{trail}", state.alloc("ENTITY", clean)));
            i += 1;
            continue;
        }

        out_words.push(w.to_string());

        // If this word is a contact preposition (`from`, `to`, `with`, etc.), check if the next
        // 1-2 words form an unmasked proper noun / unknown contact name (skipping optional `"the"`).
        if CONTACT_LEAD_PREPOSITIONS.contains(&lower.as_str()) && i + 1 < words.len() {
            let mut j = i + 1;
            let skipped_the = if words[j].eq_ignore_ascii_case("the") && j + 1 < words.len() {
                let w_the = words[j];
                j += 1;
                Some(w_the)
            } else {
                None
            };
            let mut span_parts: Vec<&str> = Vec::new();
            let mut trailing_punct = "";
            while j < words.len() && span_parts.len() < 2 {
                let cand = words[j];
                if cand.starts_with('[') {
                    break;
                }
                let c_clean = cand.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
                let c_low = c_clean.to_ascii_lowercase();
                if c_clean.len() < 2 || SAFE_COMMON_WORDS.contains(&c_low.as_str()) {
                    break;
                }
                // Only auto-mask unindexed tokens that look like a name (capitalized) or directly follow `from`/`to`
                let is_cap = c_clean
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_uppercase());
                if is_cap || (span_parts.is_empty() && matches!(lower.as_str(), "from" | "to")) {
                    span_parts.push(c_clean);
                    let start_off = cand.find(c_clean).unwrap_or(0);
                    trailing_punct = &cand[start_off + c_clean.len()..];
                    j += 1;
                    // Stop if punctuation ended the phrase (e.g. comma or question mark).
                    if !trailing_punct.is_empty() {
                        break;
                    }
                } else {
                    break;
                }
            }
            if !span_parts.is_empty() {
                if let Some(w_the) = skipped_the {
                    out_words.push(w_the.to_string());
                }
                let phrase = span_parts.join(" ");
                let tag = state.alloc("ENTITY", &phrase);
                out_words.push(format!("{tag}{trailing_punct}"));
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out_words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::ContactSummary;

    fn sample_entity_index() -> EntityIndex {
        let contacts = vec![
            ContactSummary {
                display_name: "Alex Rivera".into(),
                channels: vec!["email".into(), "whatsapp".into()],
                emails: vec!["alex.rivera@example.com".into()],
                handles: vec!["alexrivera99".into()],
                aliases: vec!["father".into()],
                raw_senders: vec![
                    "Alex Rivera <alex.rivera@example.com>".into(),
                    "alexrivera99@s.whatsapp.net".into(),
                ],
                message_count: 14,
                last_seen: 1_700_000_000,
                match_score: 0.0,
            },
            ContactSummary {
                display_name: "The Tea Group".into(),
                channels: vec!["whatsapp".into()],
                emails: Vec::new(),
                handles: vec!["The Tea Group".into()],
                aliases: Vec::new(),
                raw_senders: vec!["120363000@g.us".into()],
                message_count: 42,
                last_seen: 1_700_000_100,
                match_score: 0.0,
            },
            ContactSummary {
                display_name: "AURORA Care".into(),
                channels: vec!["email".into()],
                emails: vec!["support@auroracare.org".into()],
                handles: Vec::new(),
                aliases: Vec::new(),
                raw_senders: vec!["AURORA Care <support@auroracare.org>".into()],
                message_count: 5,
                last_seen: 1_700_000_200,
                match_score: 0.0,
            },
        ];
        EntityIndex::from_contacts_and_roots(&contacts, &[])
    }

    #[test]
    fn parses_strict_and_fenced_query_plan_json() {
        let raw = r#"```json
{"action":"lookup","scope":"messages","channel":"whatsapp","entity":"Tea Group","search_query":"","latest_only":true}
```"#;
        let plan = parse_query_plan(raw).unwrap();
        assert_eq!(plan.action, PlannedAction::Lookup);
        assert_eq!(plan.scope, PlannedScope::Messages);
        assert_eq!(plan.channel.as_deref(), Some("whatsapp"));
        assert_eq!(plan.entity.as_deref(), Some("Tea Group"));
        assert!(plan.latest_only);

        let verify = parse_query_plan(
            r#"{"action":"web_verify","scope":"messages","channel":"email","entity":"AURORA","search_query":"patient assistance eligibility","latest_only":true}"#,
        )
        .unwrap();
        assert_eq!(verify.action, PlannedAction::WebVerify);
        assert_ne!(verify.action, PlannedAction::DraftReply);
    }

    #[test]
    fn pseudonymizer_strips_all_pii_and_rehydrates_plan_losslessly() {
        let idx = sample_entity_index();
        let query = r#"Check my latest email from Alex Rivera (alex.rivera@example.com), compare against ~/Documents/blood_work.pdf, and reply on WhatsApp to alexrivera99 saying "my lab numbers were 142000 and call +1-555-010-9999""#;

        let pseudo = pseudonymize_for_cloud_planner(
            query,
            &idx,
            &["Alex Rivera".into()],
            &["/home/user/Documents/blood_work.pdf".into()],
        );

        let out = &pseudo.sanitized_query;
        for forbidden in [
            "Alex",
            "Rivera",
            "alex.rivera@example.com",
            "blood_work.pdf",
            "alexrivera99",
            "lab numbers",
            "142000",
            "555-010-9999",
        ] {
            assert!(
                !out.to_ascii_lowercase()
                    .contains(&forbidden.to_ascii_lowercase()),
                "Leaked `{forbidden}` in sanitized query: {out}"
            );
        }
        assert!(out.contains("[USER_TEXT_1]"), "Expected quoted text mask: {out}");
        assert!(out.contains("[EMAIL_1]"), "Expected email mask: {out}");
        assert!(out.contains("[PATH_1]"), "Expected path mask: {out}");
        assert!(out.contains("[PERSON_1]"), "Expected person mask: {out}");

        // Verify plan round-trip rehydration restores exact real values locally!
        let mut plan = parse_and_validate_execution_plan(
            r#"{
                "intent": "draft_whatsapp",
                "reply_channel": "whatsapp",
                "steps": [
                    {"id": "s1", "label": "Find [PERSON_1] email", "tool": "search_messages", "args": {"sender": "[PERSON_1]", "connector": "email"}, "depends_on": []},
                    {"id": "s2", "label": "Read [PATH_1]", "tool": "read_document", "args": {"path": "[PATH_1]"}, "depends_on": []},
                    {"id": "s3", "label": "Hydrate thread", "tool": "get_thread", "args": {"thread_id": "$s1.top_thread_id"}, "depends_on": ["s1"]}
                ],
                "synthesis_blueprint": [
                    "1. Compare [PERSON_1] email against [PATH_1].",
                    "2. Draft WhatsApp reply including [USER_TEXT_1]."
                ]
            }"#,
            "agy:gemini-4-neon-high",
        )
        .unwrap();

        pseudo.rehydrate_plan(&mut plan);
        assert_eq!(plan.steps[0].args["sender"], "Alex Rivera");
        assert_eq!(plan.steps[1].args["path"], "~/Documents/blood_work.pdf");
        assert!(plan.synthesis_blueprint[1].contains("my lab numbers were 142000"));
    }

    #[test]
    fn short_planner_label_compacts_gemini_and_claude_slugs() {
        assert_eq!(short_planner_label("gemini-4-neon-low"), "neon-low");
        assert_eq!(short_planner_label("gemini-4-neon-high"), "neon-high");
        assert_eq!(short_planner_label("claude-opus-5-5-low"), "opus-low");
        assert_eq!(short_planner_label("claude-sonnet-5.5-high"), "sonnet-high");
        assert_eq!(short_planner_label("custom-model"), "custom-model");

        let mut plan = ExecutionPlan::default();
        assert_eq!(plan.fallback_note(), None);
        plan.fallback_from = Some("gemini-4-neon-low".into());
        plan.fallback_kind = Some("quota".into());
        assert_eq!(plan.fallback_note().as_deref(), Some("neon-low quota exhausted"));
        plan.fallback_kind = Some("cooldown".into());
        assert_eq!(plan.fallback_note().as_deref(), Some("neon-low in quota cooldown"));

        // Model-emitted JSON can never forge fallback provenance.
        let forged = r#"{"intent":"lookup","steps":[],"fallback_from":"x","fallback_kind":"quota"}"#;
        let parsed = parse_and_validate_execution_plan(forged, "agy:claude-opus-5-5-low").unwrap();
        assert!(parsed.fallback_from.is_none() && parsed.fallback_kind.is_none());
    }

    #[test]
    fn dag_validator_rejects_cycles_and_bounds_steps() {
        let cyclic = r#"{
            "intent": "analyze",
            "steps": [
                {"id": "s1", "label": "A", "tool": "search_documents", "args": {"query": "x"}, "depends_on": ["s2"]},
                {"id": "s2", "label": "B", "tool": "read_document", "args": {"path": "$s1.top_path"}, "depends_on": ["s1"]}
            ],
            "synthesis_blueprint": ["Answer cleanly."]
        }"#;
        assert!(parse_and_validate_execution_plan(cyclic, "test").is_err());
    }

    #[test]
    fn adaptive_trigger_keeps_simple_lookups_instant_and_plans_complex_queries() {
        assert!(!should_auto_plan_query(
            "latest message from Alex",
            true,
            false,
            false,
            PlannerMode::Adaptive
        ));
        assert!(should_auto_plan_query(
            "Check my latest AURORA email and verify their patient assistance eligibility online",
            true,
            false,
            false,
            PlannerMode::Adaptive
        ));
        assert!(should_auto_plan_query(
            "Compare my notes against the latest email from Alex",
            false,
            false,
            false,
            PlannerMode::Adaptive
        ));
        // Explicit /plan always triggers unless Off
        assert!(should_auto_plan_query(
            "latest message from Alex",
            true,
            false,
            true,
            PlannerMode::Explicit
        ));
        assert!(!should_auto_plan_query(
            "latest message from Alex",
            true,
            false,
            true,
            PlannerMode::Off
        ));
        // Pure general-knowledge trivia with 0 local hits must NEVER trigger local recovery planning.
        assert!(!should_auto_plan_query(
            "who was the first president of united states?",
            true,
            true,
            false,
            PlannerMode::Adaptive
        ));
    }

    #[test]
    fn dag_validator_deduplicates_redundant_steps_and_rewires_refs() {
        let dup_json = r#"{
            "intent": "web_verify",
            "steps": [
                {"id": "s1", "label": "Find mail", "tool": "search_messages", "args": {"sender": "[PERSON_1]"}, "depends_on": []},
                {"id": "s2", "label": "Duplicate find mail", "tool": "search_messages", "args": {"sender": "[PERSON_1]"}, "depends_on": []},
                {"id": "s3", "label": "Hydrate", "tool": "get_thread", "args": {"thread_id": "$s2.top_thread_id"}, "depends_on": ["s2"]},
                {"id": "s4", "label": "Search web", "tool": "search_web", "args": {"query": "aurora eligibility"}, "depends_on": ["s1"]},
                {"id": "s5", "label": "Search web again", "tool": "search_web", "args": {"query": "aurora eligibility"}, "depends_on": ["s3"]}
            ],
            "synthesis_blueprint": ["- 1. Summarize email.", "2. Verify online."]
        }"#;
        let plan = parse_and_validate_execution_plan(dup_json, "test").unwrap();
        assert_eq!(plan.steps.len(), 3, "Duplicate local & web steps must be merged");
        assert_eq!(plan.steps[1].id, "s3");
        assert_eq!(plan.steps[1].depends_on, vec!["s1".to_string()]);
        assert_eq!(plan.steps[1].args["thread_id"], "$s1.top_thread_id");
        assert_eq!(plan.synthesis_blueprint[0], "Summarize email.");
        assert_eq!(plan.synthesis_blueprint[1], "Verify online.");
    }

    #[test]
    fn blueprint_rewrites_leaked_step_ids_and_preserves_uppercase_s3() {
        let json = r#"{
            "intent": "compare",
            "reply_channel": null,
            "steps": [
                {"id": "s1", "label": "Find react.rs", "tool": "search_documents", "args": {"query": "react loop"}, "depends_on": []},
                {"id": "s2", "label": "Read react.rs", "tool": "read_document", "args": {"path": "$s1.top_path", "start_line": 1}, "depends_on": ["s1"]},
                {"id": "s3", "label": "Search web", "tool": "search_web", "args": {"query": "ReAct error recovery"}, "depends_on": []}
            ],
            "synthesis_blueprint": [
                "Compare loop design from s1 and s2 against AWS S3 notes and docs/s1/foo.rs and s3.",
                "Flag if details are truncated in s1/s2."
            ]
        }"#;
        let plan = parse_and_validate_execution_plan(json, "test").unwrap();
        assert_eq!(
            plan.synthesis_blueprint[0],
            "Compare loop design from the local documents ([D#]) against AWS S3 notes and docs/s1/foo.rs and the web results ([W#])."
        );
        assert_eq!(
            plan.synthesis_blueprint[1],
            "Flag if details are truncated in the local documents ([D#])."
        );
    }

    #[test]
    fn deterministic_plan_compiler_handles_multifile_and_cross_channel_and_defers_deep() {
        let mf = compile_deterministic_plan(
            "Compare cloud_pricing_2026.csv and vendor_contacts.json",
            true,
            false,
        )
        .expect("two named files should compile deterministically");
        assert_eq!(mf.planner_source, "deterministic");
        assert_eq!(mf.intent, PlanIntent::Compare);
        assert_eq!(mf.steps.len(), 4, "2 search_documents + 2 read_document");

        // Column nouns like "price" in a 2-file local comparison must NOT falsely trigger web-defer.
        let mf_price = compile_deterministic_plan(
            "Compare the database port in meeting_action_items.txt with the managed-postgres price in cloud_pricing_2026.csv",
            true,
            false,
        )
        .expect("two named files with column noun 'price' should still compile deterministically");
        assert_eq!(mf_price.planner_source, "deterministic");
        assert_eq!(mf_price.steps.len(), 4);

        let cross = compile_deterministic_plan(
            "Check my inbox for any email from clinic support about therapy orders and also check vendor_contacts.json for Northstar Analytics renewal date",
            true,
            false,
        )
        .expect("inbox + named file should compile deterministically");
        assert_eq!(cross.planner_source, "deterministic");
        assert!(cross.steps.iter().any(|s| s.tool == PlanTool::SearchMessages));
        assert!(cross.steps.iter().any(|s| s.tool == PlanTool::SearchDocuments));
        assert!(cross.steps.iter().any(|s| s.tool == PlanTool::GetThread));
        assert!(cross.steps.iter().any(|s| s.tool == PlanTool::ReadDocument));

        // --deep, web verification, and drafting must defer to the full LLM planner.
        assert!(compile_deterministic_plan(
            "Compare cloud_pricing_2026.csv and vendor_contacts.json",
            true,
            true
        )
        .is_none());
        assert!(compile_deterministic_plan(
            "Check my inbox for kiran and verify online official helpline",
            true,
            false
        )
        .is_none());
    }

    #[test]
    fn pseudonymizer_handles_unclosed_bracket_spaced_phone_possessive_and_double_the() {
        let idx = sample_entity_index();
        let query = "Check [draft note about Alex's message in the Tea Group and call +91 98765 43210 or alice@corp.com";
        let pseudo = pseudonymize_for_cloud_planner(query, &idx, &[], &[]);
        let out = &pseudo.sanitized_query;
        for leaked in ["Alex", "Tea Group", "98765", "43210", "alice@corp.com"] {
            assert!(
                !out.to_ascii_lowercase().contains(&leaked.to_ascii_lowercase()),
                "Leaked `{leaked}` in sanitized query: {out}"
            );
        }
        assert!(
            !out.to_ascii_lowercase().contains("the the"),
            "Must not duplicate article 'the': {out}"
        );
        assert!(out.contains("[PHONE_1]"), "Expected spaced phone mask: {out}");
        assert!(out.contains("[EMAIL_1]"), "Expected email mask after unclosed '[': {out}");
    }

    #[test]
    fn pseudonymizer_never_mutates_common_nouns_into_newsletter_sender_names() {
        let contacts = vec![
            ContactSummary {
                display_name: "Canva Design School".into(),
                channels: vec!["email".into()],
                emails: vec!["design@canva.com".into()],
                handles: vec![],
                aliases: vec![],
                raw_senders: vec!["Canva Design School <design@canva.com>".into()],
                message_count: 8,
                last_seen: 1_790_000_000,
                match_score: 0.0,
            },
            ContactSummary {
                display_name: "Acme Horizon Labs".into(),
                channels: vec!["email".into()],
                emails: vec!["hello@acmehorizon.example".into()],
                handles: vec![],
                aliases: vec![],
                raw_senders: vec!["Acme Horizon Labs <hello@acmehorizon.example>".into()],
                message_count: 2,
                last_seen: 1_790_000_000,
                match_score: 0.0,
            },
        ];
        let idx = EntityIndex::from_contacts_and_roots(&contacts, &[]);
        let query = "compare the design of omafind's agent loop and event horizon with standard ReAct error recovery";
        let pseudo = pseudonymize_for_cloud_planner(query, &idx, &[], &[]);
        assert!(
            pseudo.sanitized_query.contains("design"),
            "lowercase 'design' must not be masked: {}",
            pseudo.sanitized_query
        );
        assert!(
            pseudo.sanitized_query.contains("horizon"),
            "lowercase 'horizon' from 3-word brand must not be masked: {}",
            pseudo.sanitized_query
        );
        assert!(
            !pseudo.reverse_map.iter().any(|(_, v)| v.contains("Canva")),
            "Canva Design School must never enter reverse_map: {:?}",
            pseudo.reverse_map
        );

        // Explicit contact mention still masks and rehydrates losslessly without distortion.
        let explicit = pseudonymize_for_cloud_planner(
            "check my latest email from Horizon Labs about design",
            &idx,
            &[],
            &[],
        );
        assert!(!explicit.sanitized_query.contains("Horizon"));
        assert!(explicit.sanitized_query.contains("design"));
    }

    #[test]
    fn prop_pseudonymizer_lossless_and_zero_pii_across_250_noisy_inboxes() {
        // Deterministic SplitMix64 PRNG so failures are 100% reproducible without external crates.
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
                &slice[(self.next_u64() as usize) % slice.len()]
            }
        }

        let brands = ["Canva", "Figma", "Stripe", "Notion", "Linear", "Vercel", "Cloudflare"];
        let roles = [
            "Design", "Security", "Research", "Editorial", "Product", "Updates", "Digest",
            "School", "Studio", "Academy", "System", "Recovery", "Pattern",
        ];
        let nouns = [
            "design", "loop", "agent", "recovery", "error", "pattern", "security", "research",
            "system", "model", "tokio", "rust", "school", "studio", "horizon", "practice",
        ];
        let people = [
            ("Priya", "Menon", "priya.menon@corp.example", "priyamenon88"),
            ("Rohan", "Kulkarni", "rohan.k@org.example", "rohank91"),
            ("Meera", "Iyer", "meera.iyer@clinic.example", "meeraiyer77"),
            ("Vikram", "Das", "vikram.das@bank.example", "vikramdas42"),
        ];

        let mut rng = Rng(0x2026_1213_cafe_babe);
        for trial in 0..250usize {
            let mut contacts = Vec::new();
            for _ in 0..10 {
                let b = *rng.pick(&brands);
                let r1 = *rng.pick(&roles);
                let r2 = *rng.pick(&roles);
                let display = format!("{b} {r1} {r2}");
                let email = format!("{}@{}.example", r1.to_ascii_lowercase(), b.to_ascii_lowercase());
                contacts.push(ContactSummary {
                    display_name: display.clone(),
                    channels: vec!["email".into()],
                    emails: vec![email.clone()],
                    handles: vec![],
                    aliases: vec![],
                    raw_senders: vec![format!("{display} <{email}>")],
                    message_count: 4,
                    last_seen: 1_790_000_000,
                    match_score: 0.0,
                });
            }
            let &(first, last, p_email, handle) = rng.pick(&people);
            contacts.push(ContactSummary {
                display_name: format!("{first} {last}"),
                channels: vec!["email".into(), "whatsapp".into()],
                emails: vec![p_email.into()],
                handles: vec![handle.into()],
                aliases: vec!["mentor".into()],
                raw_senders: vec![format!("{first} {last} <{p_email}>"), format!("{handle}@s.whatsapp.net")],
                message_count: 12,
                last_seen: 1_795_000_000,
                match_score: 0.0,
            });
            let idx = EntityIndex::from_contacts_and_roots(&contacts, &[]);

            // A) Pure technical query containing common nouns shared with newsletter/brand senders.
            let n1 = *rng.pick(&nouns);
            let n2 = *rng.pick(&nouns);
            let n3 = *rng.pick(&nouns);
            let tech_q = format!(
                "compare the {n1} of omafind's {n2} with standard {n3} best practices"
            );
            let tech_p = pseudonymize_for_cloud_planner(&tech_q, &idx, &[], &[]);
            assert!(
                tech_p.verify_roundtrip_invariant(&tech_q).is_ok(),
                "trial {trial}: round-trip invariant failed on `{tech_q}` -> {:?}",
                tech_p.reverse_map
            );
            assert_eq!(
                tech_p.rehydrate(&tech_p.sanitized_query),
                tech_q,
                "trial {trial}: rehydrated technical query drifted!"
            );
            for b in &brands {
                assert!(
                    !tech_p.reverse_map.iter().any(|(_, v)| v.contains(b)),
                    "trial {trial}: brand `{b}` leaked into reverse_map on `{tech_q}`: {:?}",
                    tech_p.reverse_map
                );
            }

            // B) Personal PII query: real person, email, handle, phone, path, and quoted body must ALL mask.
            let pii_q = format!(
                "Check latest email from {first} {last} ({p_email}) about ~/Documents/notes_{trial}.pdf and tell {handle} \"secret payload {trial} call +91 98765 12345\""
            );
            let pii_p = pseudonymize_for_cloud_planner(&pii_q, &idx, &[], &[]);
            assert!(
                pii_p.verify_roundtrip_invariant(&pii_q).is_ok(),
                "trial {trial}: round-trip invariant failed on PII query: {:?}",
                pii_p.verify_roundtrip_invariant(&pii_q)
            );
            let s_low = pii_p.sanitized_query.to_ascii_lowercase();
            for forbidden in [
                first.to_ascii_lowercase(),
                last.to_ascii_lowercase(),
                p_email.to_ascii_lowercase(),
                handle.to_ascii_lowercase(),
                "secret payload".into(),
                "98765".into(),
                format!("notes_{trial}.pdf"),
            ] {
                assert!(
                    !s_low.contains(&forbidden),
                    "trial {trial}: leaked `{forbidden}` in `{}`",
                    pii_p.sanitized_query
                );
            }
            assert_eq!(
                pii_p.rehydrate(&pii_p.sanitized_query),
                pii_q.replace('"', ""),
                "trial {trial}: lossless PII rehydration mismatch"
            );
        }
    }

    #[test]
    fn glued_url_after_punctuation_masks_as_url_not_path_and_preserves_channel() {
        let idx = EntityIndex::default();
        let q = "can you save this url as a note to self on whatsapp?https://takshashila.org.in/content/publications/20260807-why-is-china-giving-away-its-ai-models.html";
        let pq = pseudonymize_for_cloud_planner(q, &idx, &[], &[]);
        assert!(
            pq.sanitized_query.contains("whatsapp?[URL_1]"),
            "Expected glued URL to mask as [URL_1] while preserving `whatsapp?`, got: {}",
            pq.sanitized_query
        );
        assert!(
            !pq.sanitized_query.contains("[PATH_"),
            "URL must NEVER be misclassified as a local [PATH_1], got: {}",
            pq.sanitized_query
        );
        assert_eq!(pq.rehydrate(&pq.sanitized_query), q);
        assert!(pq.verify_roundtrip_invariant(q).is_ok());

        // `"note to self on whatsapp"` must NOT falsely trigger cross-source doc+msg upfront planning.
        assert!(!should_plan_upfront(q, false, PlannerMode::Adaptive));

        let prompt = build_blind_planner_prompt(&pq.sanitized_query, None, false, true);
        assert!(prompt.contains("[URL_1]"));
        assert!(prompt.contains("NEVER pass [URL_n] to `read_document`"));
        assert!(prompt.contains("Me (Self)"));
    }

    #[test]
    fn pseudonymizer_handles_quoted_secrets_contractions_and_slash_words() {
        let idx = EntityIndex::default();
        // Secret inside quotes is irreversibly redacted BEFORE quote masking (never in reverse_map).
        let sec_q = "Send email saying \"use sk-1234567890abcdefghijklmnop today\"";
        let sec_p = pseudonymize_for_cloud_planner(sec_q, &idx, &[], &[]);
        assert!(!sec_p.sanitized_query.contains("sk-1234567890"));
        assert!(sec_p
            .reverse_map
            .iter()
            .all(|(_, v)| !v.contains("sk-1234567890")));
        assert!(sec_p.verify_roundtrip_invariant(sec_q).is_ok());

        // Single-quoted payload containing contraction must not truncate at `doctor's`.
        let cont_q = "Reply 'confirming doctor's appointment tomorrow'";
        let cont_p = pseudonymize_for_cloud_planner(cont_q, &idx, &[], &[]);
        assert!(cont_p.sanitized_query.contains("[USER_TEXT_1]"));
        assert!(!cont_p.sanitized_query.contains("appointment"));

        // Slash-words like `email/whatsapp` or `2026/12/20` must NOT be masked as `[PATH_1]`.
        let slash_q = "Compare email/whatsapp pros/cons on 2026/12/20";
        let slash_p = pseudonymize_for_cloud_planner(slash_q, &idx, &[], &[]);
        assert!(
            !slash_p.sanitized_query.contains("[PATH_"),
            "slash words must not be masked as PATH: {}",
            slash_p.sanitized_query
        );
    }
}
