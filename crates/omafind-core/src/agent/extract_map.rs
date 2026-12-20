//! Axum / E-mem-inspired multi-chunk localized evidence extraction for large documents & PDFs.
//!
//! Prevents lost-in-the-middle degradation on compact SLMs (`gemma4:e2b-text`) when querying
//! multi-section notes or 50-page PDFs under `--deep`: fetches up to 3 distinct non-overlapping
//! chunks inside the target document, extracts verbatim query-relevant facts per segment (using
//! schema-constrained local worker extraction under `deep_plan` with deterministic fallback),
//! and returns a compact provenance-tagged digest (`[D1 L120-165]`) for final synthesis.

use crate::db::DocumentHit;
use crate::ipc::{DaemonRequest, DaemonResponse};
use crate::ollama::OllamaClient;
use serde::Deserialize;
use serde_json::json;
use tokio::task::JoinSet;

use super::context::normalize_doc_body_for_llm;
use super::types::{ipc_call_resilient, truncate_chars};

#[derive(Debug, Clone)]
pub(crate) struct ExtractedChunkEvidence {
    #[allow(dead_code)]
    pub doc_name: String,
    pub chunks_inspected: usize,
    pub used_llm_workers: bool,
    pub digest: String,
}

#[derive(Debug, Deserialize)]
struct WorkerExtractJson {
    #[serde(default)]
    relevant: bool,
    #[serde(default)]
    facts: Vec<String>,
}

const EXTRACT_WORKER_SYSTEM: &str = "\
You are a precision local evidence extractor. Given a single document excerpt and a user question, \
output ONLY valid JSON matching the schema. Extract 1 to 3 short, verbatim factual statements from \
the excerpt that directly help answer the question (include exact numbers, dates, names, or ratios). \
If the excerpt does not contain relevant facts, set relevant=false and facts=[]. Never invent facts.";

/// Selects up to `max_chunks` non-overlapping chunks (separated by at least 15 lines) from FTS hits.
pub(crate) fn select_distinct_chunks(
    mut hits: Vec<DocumentHit>,
    max_chunks: usize,
) -> Vec<DocumentHit> {
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut chosen: Vec<DocumentHit> = Vec::new();
    for h in hits {
        let overlaps = chosen.iter().any(|c| {
            let gap = if h.start_line > c.end_line {
                h.start_line - c.end_line
            } else if c.start_line > h.end_line {
                c.start_line - h.end_line
            } else {
                0
            };
            gap < 15
        });
        if !overlaps {
            chosen.push(h);
            if chosen.len() >= max_chunks {
                break;
            }
        }
    }
    chosen.sort_by_key(|c| c.start_line);
    chosen
}

/// Deterministic `<1ms` query-focused verbatim line extractor for one segment.
pub(crate) fn extract_salient_lines(content: &str, query: &str, max_chars: usize) -> Vec<String> {
    let q_terms: Vec<String> = crate::db::extract_search_terms(query)
        .into_iter()
        .filter(|t| t.len() >= 3)
        .collect();
    if q_terms.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(usize, usize, String)> = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.len() < 12 {
            continue;
        }
        let tl = t.to_ascii_lowercase();
        let mut sc = 0usize;
        for term in &q_terms {
            if tl.contains(term.as_str()) {
                sc += 3;
            }
        }
        if sc > 0 {
            if t.chars().any(|c| c.is_ascii_digit()) {
                sc += 2;
            }
            if t.contains('%') || t.contains('$') || t.contains(':') {
                sc += 1;
            }
            scored.push((sc, idx, truncate_chars(t, 220)));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    let mut used = 0usize;
    for (_, _, line) in scored.into_iter().take(4) {
        if used + line.chars().count() > max_chars && !out.is_empty() {
            break;
        }
        used += line.chars().count();
        out.push(line);
    }
    out
}

/// Runs Axum/E-mem multi-chunk localized evidence extraction over the top matching document.
/// Returns `None` if the document is short (<= 1 distinct matching chunk) so short docs pay 0 overhead.
pub(crate) async fn extract_multichunk_evidence(
    doc: &DocumentHit,
    query: &str,
    ollama: Option<(&OllamaClient, &str)>,
    use_llm_workers: bool,
) -> Option<ExtractedChunkEvidence> {
    let resp = ipc_call_resilient(&DaemonRequest::SearchDocuments {
        query: query.to_string(),
        path_prefix: Some(doc.path.clone()),
        file_types: None,
        allow_private: true,
        limit: 8,
    })
    .await
    .ok()?;
    let DaemonResponse::SearchResults { hits } = resp else {
        return None;
    };
    let selected = select_distinct_chunks(hits, 3);
    if selected.len() < 2 {
        return None;
    }

    // Hydrate all selected non-overlapping sections in parallel (FusedSearch bounded pass).
    let mut join_set = JoinSet::new();
    for (idx, chunk) in selected.into_iter().enumerate() {
        let path = chunk.path.clone();
        let start = chunk.start_line.saturating_sub(3).max(1);
        join_set.spawn(async move {
            let r = ipc_call_resilient(&DaemonRequest::ReadDocument {
                path,
                start_line: Some(start),
                max_chars: Some(2000),
                allow_private: true,
                wrap_untrusted: false,
            })
            .await
            .ok()?;
            let DaemonResponse::DocumentContent(dc) = r else {
                return None;
            };
            let norm = normalize_doc_body_for_llm(&dc.source_type, &dc.content);
            if norm.is_empty() {
                return None;
            }
            Some((idx, dc.start_line, dc.end_line, truncate_chars(&norm, 1800)))
        });
    }

    let mut sections: Vec<(usize, usize, usize, String)> = Vec::new();
    while let Some(Ok(Some(sec))) = join_set.join_next().await {
        sections.push(sec);
    }
    sections.sort_by_key(|(idx, _, _, _)| *idx);
    if sections.len() < 2 {
        return None;
    }

    let doc_name = std::path::Path::new(&doc.path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&doc.title)
        .to_string();

    let schema = json!({
        "type": "object",
        "properties": {
            "relevant": { "type": "boolean" },
            "facts": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["relevant", "facts"]
    });

    let mut lines = Vec::new();
    let mut llm_used = false;
    for (_, s_line, e_line, text) in &sections {
        let mut extracted: Vec<String> = Vec::new();
        let mut llm_decided = false;
        if use_llm_workers {
            if let Some((client, model)) = ollama {
                let user_msg = format!(
                    "Question: {query}\n\nDocument excerpt ({doc_name} L{s_line}-{e_line}):\n{text}"
                );
                if let Ok(raw) = client
                    .chat_json_schema_with_timeout(
                        model,
                        EXTRACT_WORKER_SYSTEM,
                        &user_msg,
                        &schema,
                        140,
                        25,
                    )
                    .await
                {
                    let cleaned = crate::util::strip_markdown_json_fence(&raw);
                    if let Ok(parsed) = serde_json::from_str::<WorkerExtractJson>(cleaned) {
                        llm_used = true;
                        llm_decided = true;
                        if parsed.relevant {
                            extracted = parsed
                                .facts
                                .into_iter()
                                .map(|f| truncate_chars(f.trim(), 220))
                                .filter(|f| f.len() >= 6)
                                .take(3)
                                .collect();
                        }
                    }
                }
            }
        }
        // Only fall back to lexical salient-line extraction when no LLM worker succeeded
        // (respect explicit `relevant: false` decisions from the worker).
        if !llm_decided && extracted.is_empty() {
            extracted = extract_salient_lines(text, query, 420);
        }
        if !extracted.is_empty() {
            lines.push(format!("[D1 · {doc_name} L{s_line}-{e_line}]"));
            for f in extracted {
                lines.push(format!("- {f}"));
            }
        }
    }

    if lines.is_empty() {
        return None;
    }

    Some(ExtractedChunkEvidence {
        doc_name,
        chunks_inspected: sections.len(),
        used_llm_workers: llm_used,
        digest: truncate_chars(&lines.join("\n"), 1400),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_non_overlapping_chunks_and_extracts_salient_verbatim_lines() {
        let mk = |s: usize, e: usize, score: f64| DocumentHit {
            path: "/docs/paper.pdf".into(),
            title: "paper.pdf".into(),
            source_type: "pdf".into(),
            sensitivity: "workspace".into(),
            start_line: s,
            end_line: e,
            snippet: String::new(),
            score,
        };
        let selected = select_distinct_chunks(
            vec![
                mk(10, 40, 10.0),
                mk(25, 50, 9.5), // overlaps first
                mk(120, 155, 8.8),
                mk(300, 340, 7.5),
            ],
            3,
        );
        assert_eq!(selected.len(), 3);
        assert_eq!(
            selected.iter().map(|c| c.start_line).collect::<Vec<_>>(),
            vec![10, 120, 300]
        );

        let body = "\
Introduction to harness engineering.\n\
MiniMax Code cuts raw candidate tokens by 57.1% vs Claude Code (20.68M vs 48.23M).\n\
Background section without numbers.\n\
Tool Search deferral yields G_tok = 1.87 across 162 MCP tools.";
        let facts = extract_salient_lines(body, "how many tokens did MiniMax Code save vs Claude Code?", 400);
        assert!(!facts.is_empty());
        assert!(facts[0].contains("57.1%"));
    }
}
