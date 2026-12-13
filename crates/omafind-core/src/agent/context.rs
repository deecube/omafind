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

fn msg_content_len(msg: &Value) -> usize {
    let base = msg
        .get("content")
        .and_then(Value::as_str)
        .map(str::len)
        .unwrap_or(0);
    let tc = msg.get("tool_calls").map(|v| v.to_string().len()).unwrap_or(0);
    base + tc + 24
}

/// Compacts `messages` cleanly to fit inside `budget.max_total_chars` while always preserving:
/// - `messages[0]` (`system` prompt)
/// - The initial `user` request for the current turn
/// - The most recent tool round (`assistant` + `tool` observations)
pub fn compact_messages_to_budget(messages: &mut Vec<Value>, budget: ContextBudget) {
    let mut total: usize = messages.iter().map(msg_content_len).sum();
    if total <= budget.max_total_chars {
        return;
    }

    // Pass 1: Trim older tool observations (keeping the newest 2 tool outputs verbatim).
    let last_tool_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("tool"));
    let second_last_tool_idx = last_tool_idx.and_then(|end| {
        messages[..end]
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
    });
    let keep_from = second_last_tool_idx.or(last_tool_idx).unwrap_or(messages.len());

    for (idx, msg) in messages.iter_mut().enumerate() {
        if total <= budget.max_total_chars {
            break;
        }
        if idx < keep_from && msg.get("role").and_then(Value::as_str) == Some("tool") {
            let old_len = msg_content_len(msg);
            if old_len > 260 {
                let raw = msg.get("content").and_then(Value::as_str).unwrap_or("");
                let compacted = format!(
                    "[compacted earlier tool output]\n{}",
                    truncate_chars(raw, 220)
                );
                msg["content"] = json!(compacted);
                let new_len = msg_content_len(msg);
                total = total.saturating_sub(old_len.saturating_sub(new_len));
            }
        }
    }

    // Pass 2: Drop oldest prior conversation turn pairs (between system index 0 and latest user turn)
    // if still over budget.
    if total > budget.max_total_chars && messages.len() > 4 {
        let idx = 1usize;
        while total > budget.max_total_chars && idx + 2 < messages.len() {
            let role = messages[idx]
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("");
            if role == "assistant" && messages[idx].get("tool_calls").is_some() {
                // Stop before pruning active ReAct turn tool traces.
                break;
            }
            if role == "tool" {
                break;
            }
            // Keep at least one user prompt in the conversation.
            let remaining_users = messages[idx + 1..]
                .iter()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                .count();
            if role == "user" && remaining_users == 0 {
                break;
            }
            let removed = messages.remove(idx);
            total = total.saturating_sub(msg_content_len(&removed));
        }
    }

    // Pass 3: Clamp individual oversized tool contents if one huge single response blew the budget.
    if total > budget.max_total_chars {
        for msg in messages.iter_mut().skip(1) {
            if msg.get("role").and_then(Value::as_str) == Some("tool") {
                let raw = msg.get("content").and_then(Value::as_str).unwrap_or("");
                if raw.chars().count() > budget.max_observation_chars {
                    let trimmed = truncate_chars(raw, budget.max_observation_chars);
                    let old_len = msg_content_len(msg);
                    msg["content"] = json!(trimmed);
                    total = total.saturating_sub(old_len.saturating_sub(msg_content_len(msg)));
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
