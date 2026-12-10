//! Pillar 3 — Schema-Constrained Micro-Planner for ambiguous / multi-intent queries.
//!
//! Hardware-conscious policy:
//! - ~80% of queries resolve deterministically in `<15ms` via Index-Grounded Entity Linking
//!   and Strict Precision Tiers (zero LLM planning overhead).
//! - When initial retrieval misses or a query has ambiguous multi-clause intent, this module
//!   produces a strict typed `QueryPlan` via grammar-constrained JSON decoding (Ollama `format`
//!   schema locally for private turns, or fast OpenAI-compatible JSON mode on cloud).

use crate::ollama::OllamaClient;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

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

const PLANNER_SYSTEM_PROMPT: &str = "\
You convert a user desktop query into a compact JSON retrieval plan.
Output ONLY valid JSON matching the schema.
Rules:
- action: 'lookup' for direct retrieval, 'draft_reply' ONLY if user explicitly asks to draft/write/reply to an email, 'web_verify' if user asks to verify/check online, else 'synthesize'.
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
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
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
        .chat_json_schema(model, PLANNER_SYSTEM_PROMPT, &user_msg, &query_plan_json_schema())
        .await?;
    parse_query_plan(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
