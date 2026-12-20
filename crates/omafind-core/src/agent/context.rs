//! Context-window budget guard, deterministic tool-observation compaction, and document hydration.

use crate::db::DocumentHit;
use crate::dialogue::clean_section_search_keywords;
use crate::ipc::{DaemonRequest, DaemonResponse};
use serde_json::{json, Value};

use super::types::{ipc_call_resilient, truncate_chars};

/// Character-based token budget for multi-step ReAct message compaction.
/// Roughly ~3.8 chars/token. The local budget is kept tight for CPU prefill speed (~90 tok/s),
/// well inside the shared `CHAT_NUM_CTX` window.
#[derive(Debug, Clone, Copy)]
pub struct ContextBudget {
    pub max_total_chars: usize,
    pub max_observation_chars: usize,
}

impl ContextBudget {
    pub const fn local_ollama() -> Self {
        Self {
            max_total_chars: 9_200,
            max_observation_chars: 1_500,
        }
    }

    pub const fn cloud() -> Self {
        Self {
            max_total_chars: 36_000,
            max_observation_chars: 2_600,
        }
    }
}

const COMPACTED_TOOL_PREFIX: &str = "[compacted earlier tool output]\n";

fn msg_content_len(msg: &Value) -> usize {
    let base = msg
        .get("content")
        .and_then(Value::as_str)
        .map(|s| s.chars().count())
        .unwrap_or(0);
    let tc = msg.get("tool_calls").map(|v| v.to_string().len()).unwrap_or(0);
    base + tc + 24
}

/// Compacts `messages` cleanly to fit inside `budget.max_total_chars` while always preserving:
/// - `messages[0]` (`system` prompt)
/// - The current turn's `user` request (never pruned even when a trailing steering `user` note exists)
/// - Role alternation of prior `(user, assistant)` pairs
/// - The entire most recent tool round (`assistant(tool_calls)` + all its `tool` observations)
pub fn compact_messages_to_budget(messages: &mut Vec<Value>, budget: ContextBudget) {
    let mut total: usize = messages.iter().map(msg_content_len).sum();
    if total <= budget.max_total_chars {
        return;
    }

    // Locate the start of the active ReAct turn: the `user` prompt immediately preceding the
    // first `assistant` carrying `tool_calls` (or the last `user` message if no tool calls ran).
    let first_tool_turn_idx = messages.iter().position(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
    });
    let current_turn_user_idx = first_tool_turn_idx
        .and_then(|end| {
            messages[..end]
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .or_else(|| {
            messages
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .unwrap_or(1);

    // Protect the entire latest tool round (last assistant with tool_calls + all its tool results),
    // or the newest 2 tool messages when no assistant tool_calls wrapper precedes them.
    let latest_tool_round_start = messages
        .iter()
        .rposition(|m| {
            m.get("role").and_then(Value::as_str) == Some("assistant")
                && m.get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
        })
        .or_else(|| {
            let last_tool = messages
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("tool"))?;
            messages[..last_tool]
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                .or(Some(last_tool))
        })
        .unwrap_or(messages.len());

    // Pass 1: Trim older tool observations before `latest_tool_round_start` (idempotently — never
    // re-compact already-compacted outputs or grow short observations).
    for (idx, msg) in messages.iter_mut().enumerate() {
        if total <= budget.max_total_chars {
            break;
        }
        if idx < latest_tool_round_start && msg.get("role").and_then(Value::as_str) == Some("tool") {
            let raw = msg.get("content").and_then(Value::as_str).unwrap_or("");
            if raw.starts_with(COMPACTED_TOOL_PREFIX) || raw.chars().count() <= 260 {
                continue;
            }
            let old_len = msg_content_len(msg);
            let header = raw
                .lines()
                .find(|l| !l.trim().is_empty())
                .map(|l| truncate_chars(l.trim(), 96))
                .unwrap_or_default();
            let preview = if raw.starts_with('<') {
                // Skip repeated wrapper header line so preview carries actual match data + recovery cue.
                let body: String = raw.lines().skip(1).collect::<Vec<_>>().join("\n");
                format!("{header}\n{}", truncate_chars(body.trim(), 160))
            } else {
                truncate_chars(raw, 200)
            };
            let compacted = format!(
                "{COMPACTED_TOOL_PREFIX}{preview}\n[omitted — re-call tool with narrower query if needed]"
            );
            msg["content"] = json!(compacted);
            let new_len = msg_content_len(msg);
            total = total.saturating_add(new_len).saturating_sub(old_len);
        }
    }

    // Pass 2: Drop oldest prior `(user, assistant)` conversation history pairs strictly BEFORE
    // `current_turn_user_idx`, preserving strict role alternation and never touching the current turn.
    let mut active_user_idx = current_turn_user_idx;
    while total > budget.max_total_chars && active_user_idx >= 3 {
        let r1 = messages[1].get("role").and_then(Value::as_str).unwrap_or("");
        let r2 = messages[2].get("role").and_then(Value::as_str).unwrap_or("");
        let has_tc = messages[2]
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        if r1 == "user" && r2 == "assistant" && !has_tc {
            let removed_u = messages.remove(1);
            let removed_a = messages.remove(1);
            total = total
                .saturating_sub(msg_content_len(&removed_u))
                .saturating_sub(msg_content_len(&removed_a));
            active_user_idx -= 2;
        } else {
            break;
        }
    }

    // Pass 3: Clamp individual oversized tool contents if a single huge response blew the budget,
    // preserving closing `</untrusted_context>` fences and stopping as soon as we fit the budget.
    if total > budget.max_total_chars {
        for msg in messages.iter_mut().skip(1) {
            if total <= budget.max_total_chars {
                break;
            }
            if msg.get("role").and_then(Value::as_str) == Some("tool") {
                let raw = msg.get("content").and_then(Value::as_str).unwrap_or("");
                if raw.chars().count() > budget.max_observation_chars {
                    let old_len = msg_content_len(msg);
                    let mut trimmed = truncate_chars(raw, budget.max_observation_chars);
                    let open_cnt = trimmed.matches("<untrusted_context").count();
                    let close_cnt = trimmed.matches("</untrusted_context>").count();
                    if open_cnt > close_cnt {
                        for _ in 0..(open_cnt - close_cnt) {
                            trimmed.push_str("\n</untrusted_context>");
                        }
                    }
                    msg["content"] = json!(trimmed);
                    let new_len = msg_content_len(msg);
                    total = total.saturating_add(new_len).saturating_sub(old_len);
                }
            }
        }
    }
}

/// Normalizes `pdftotext -layout` multi-space centering/column padding on PDF documents so
/// small local models receive clean, token-dense prose paragraphs while preserving code indentation.
pub(crate) fn normalize_doc_body_for_llm(source_type: &str, raw: &str) -> String {
    if source_type != "pdf" {
        return raw.trim().to_string();
    }
    let mut out_lines: Vec<String> = Vec::new();
    let mut prev_blank = true;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !prev_blank {
                out_lines.push(String::new());
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;
        let mut norm = String::with_capacity(trimmed.len());
        let mut space_run = 0usize;
        for ch in trimmed.chars() {
            if ch == ' ' || ch == '\t' {
                space_run += 1;
                if space_run <= 2 {
                    norm.push(' ');
                }
            } else {
                space_run = 0;
                norm.push(ch);
            }
        }
        out_lines.push(norm);
    }
    while out_lines.last().is_some_and(|l| l.is_empty()) {
        out_lines.pop();
    }
    out_lines.join("\n")
}

pub(crate) fn extract_in_document_topic_query(raw_query: &str, _doc_path: &str) -> String {
    clean_section_search_keywords(raw_query)
}

/// Reads a bounded, PDF-normalized prose window from an indexed document via `DaemonRequest::ReadDocument`.
pub(crate) async fn hydrate_document_via_ipc(
    path: &str,
    start_line: Option<usize>,
    max_chars: usize,
    allow_private: bool,
) -> Option<DocumentHit> {
    let resp = ipc_call_resilient(&DaemonRequest::ReadDocument {
        path: path.to_string(),
        start_line: Some(start_line.unwrap_or(1).max(1)),
        max_chars: Some(max_chars),
        allow_private,
        wrap_untrusted: false,
    })
    .await
    .ok()?;

    let DaemonResponse::DocumentContent(doc) = resp else {
        return None;
    };
    let normalized = normalize_doc_body_for_llm(&doc.source_type, &doc.content);
    if normalized.is_empty() {
        return None;
    }
    let title = std::path::Path::new(&doc.path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&doc.path)
        .to_string();
    Some(DocumentHit {
        path: doc.path,
        title,
        source_type: doc.source_type,
        sensitivity: doc.sensitivity,
        start_line: doc.start_line,
        end_line: doc.end_line,
        snippet: truncate_chars(&normalized, 2700),
        score: 98.0,
    })
}
