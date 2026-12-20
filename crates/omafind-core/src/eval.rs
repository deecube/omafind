//! Deterministic retrieval evaluation harness (Recall@1/5/10, MRR@10, Precision@1,
//! privacy/distractor leak detection, and p50/p95/p99 latency reporting).
//!
//! Shared between CI regression tests (`cargo test`) and `omafind eval --offline / --dataset`.

use crate::chunker::ChunkInput;
use crate::db::{DocumentUpsert, IndexDb, MessageFilter, MessageInput};
use crate::policy::Sensitivity;
use crate::vector::encode_f32_blob;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub name: String,
    pub query: String,
    /// Expected matching document path suffixes or message IDs (any substring match counts as relevant).
    #[serde(default)]
    pub expected_ids: Vec<String>,
    /// IDs/paths that MUST NOT appear in the top-K results (e.g., private leaks or promo distractors).
    #[serde(default)]
    pub forbidden_ids: Vec<String>,
    /// Optional query embedding (for offline semantic vector recall tests where lexical FTS misses).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_embedding: Option<Vec<f32>>,
    /// Scope: `"all"` (default), `"docs"`, or `"messages"`.
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default = "default_k")]
    pub k: usize,
    #[serde(default = "default_true")]
    pub allow_private: bool,
}

fn default_scope() -> String {
    "all".to_string()
}
fn default_k() -> usize {
    10
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCaseResult {
    pub name: String,
    pub query: String,
    pub latency_ms: f64,
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub mrr_at_10: f64,
    pub precision_at_1: f64,
    pub leak_count: usize,
    pub returned_ids: Vec<String>,
    pub matched_rank: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalThresholds {
    pub min_recall_at_5: f64,
    pub min_mrr_at_10: f64,
    pub max_leaks: usize,
    pub max_p95_ms: f64,
}

impl Default for EvalThresholds {
    fn default() -> Self {
        Self {
            min_recall_at_5: 0.90,
            min_mrr_at_10: 0.85,
            max_leaks: 0,
            max_p95_ms: 150.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub corpus_label: String,
    pub case_count: usize,
    pub mean_recall_at_1: f64,
    pub mean_recall_at_5: f64,
    pub mean_recall_at_10: f64,
    pub mean_mrr_at_10: f64,
    pub mean_precision_at_1: f64,
    pub total_leaks: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub cases: Vec<EvalCaseResult>,
}

impl EvalReport {
    pub fn from_cases(corpus_label: impl Into<String>, cases: Vec<EvalCaseResult>) -> Self {
        let n = cases.len().max(1) as f64;
        let mean_recall_at_1 = cases.iter().map(|c| c.recall_at_1).sum::<f64>() / n;
        let mean_recall_at_5 = cases.iter().map(|c| c.recall_at_5).sum::<f64>() / n;
        let mean_recall_at_10 = cases.iter().map(|c| c.recall_at_10).sum::<f64>() / n;
        let mean_mrr_at_10 = cases.iter().map(|c| c.mrr_at_10).sum::<f64>() / n;
        let mean_precision_at_1 = cases.iter().map(|c| c.precision_at_1).sum::<f64>() / n;
        let total_leaks = cases.iter().map(|c| c.leak_count).sum();

        let mut lats: Vec<f64> = cases.iter().map(|c| c.latency_ms).collect();
        lats.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if lats.is_empty() {
                return 0.0;
            }
            let idx = ((lats.len() as f64 - 1.0) * p).round() as usize;
            lats[idx.min(lats.len() - 1)]
        };

        Self {
            corpus_label: corpus_label.into(),
            case_count: cases.len(),
            mean_recall_at_1,
            mean_recall_at_5,
            mean_recall_at_10,
            mean_mrr_at_10,
            mean_precision_at_1,
            total_leaks,
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            cases,
        }
    }

    pub fn check_thresholds(&self, t: &EvalThresholds) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.mean_recall_at_5 < t.min_recall_at_5 {
            errs.push(format!(
                "Recall@5 {:.3} below threshold {:.3}",
                self.mean_recall_at_5, t.min_recall_at_5
            ));
        }
        if self.mean_mrr_at_10 < t.min_mrr_at_10 {
            errs.push(format!(
                "MRR@10 {:.3} below threshold {:.3}",
                self.mean_mrr_at_10, t.min_mrr_at_10
            ));
        }
        if self.total_leaks > t.max_leaks {
            errs.push(format!(
                "Forbidden/privacy leaks {} exceeded limit {}",
                self.total_leaks, t.max_leaks
            ));
        }
        if self.p95_ms > t.max_p95_ms {
            errs.push(format!(
                "p95 latency {:.1}ms exceeded budget {:.1}ms",
                self.p95_ms, t.max_p95_ms
            ));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs)
        }
    }
}

fn id_matches(candidate: &str, pattern: &str) -> bool {
    let c = candidate.to_ascii_lowercase();
    let p = pattern.to_ascii_lowercase();
    !p.is_empty() && (c == p || c.ends_with(&p) || c.contains(&p))
}

/// Evaluates a single ranked result list against an `EvalCase`.
pub fn score_eval_case(case: &EvalCase, returned_ids: Vec<String>, latency_ms: f64) -> EvalCaseResult {
    let top10: Vec<&str> = returned_ids.iter().take(10).map(String::as_str).collect();
    let leak_count = top10
        .iter()
        .filter(|cand| case.forbidden_ids.iter().any(|f| id_matches(cand, f)))
        .count();

    if case.expected_ids.is_empty() {
        // Negative/isolation case: success means zero leaks.
        let ok = if leak_count == 0 { 1.0 } else { 0.0 };
        return EvalCaseResult {
            name: case.name.clone(),
            query: case.query.clone(),
            latency_ms,
            recall_at_1: ok,
            recall_at_5: ok,
            recall_at_10: ok,
            mrr_at_10: ok,
            precision_at_1: ok,
            leak_count,
            returned_ids,
            matched_rank: None,
        };
    }

    let recall_at = |cutoff: usize| -> f64 {
        let slice = &top10[..top10.len().min(cutoff)];
        let found: HashSet<usize> = case
            .expected_ids
            .iter()
            .enumerate()
            .filter(|(_, exp)| slice.iter().any(|cand| id_matches(cand, exp)))
            .map(|(i, _)| i)
            .collect();
        found.len() as f64 / case.expected_ids.len() as f64
    };

    let matched_rank = top10
        .iter()
        .position(|cand| case.expected_ids.iter().any(|exp| id_matches(cand, exp)))
        .map(|i| i + 1);
    let mrr_at_10 = matched_rank.map(|r| 1.0 / r as f64).unwrap_or(0.0);
    let precision_at_1 = if matched_rank == Some(1) { 1.0 } else { 0.0 };

    EvalCaseResult {
        name: case.name.clone(),
        query: case.query.clone(),
        latency_ms,
        recall_at_1: recall_at(1),
        recall_at_5: recall_at(5),
        recall_at_10: recall_at(10),
        mrr_at_10,
        precision_at_1,
        leak_count,
        returned_ids,
        matched_rank,
    }
}

fn unit_vec(dim: usize, axis_a: usize, w_a: f32, axis_b: usize, w_b: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[axis_a % dim] += w_a;
    v[axis_b % dim] += w_b;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

struct TempEvalDir(std::path::PathBuf);

impl TempEvalDir {
    fn create() -> Result<Self, String> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "omafind-eval-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed creating eval temp dir: {e}"))?;
        Ok(Self(dir))
    }
}

impl Drop for TempEvalDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs a reproducible, fully offline synthetic retrieval benchmark over an encrypted SQLCipher
/// corpus (120 documents + 240 messages + clustered 16-dim semantic vectors + promo/private
/// distractors). Verifies FTS5 exact/prefix search, hybrid semantic cosine recovery when lexical
/// tokens don't overlap, promo suppression, and `PrivateLocal` isolation.
pub fn run_offline_eval_suite() -> Result<EvalReport, String> {
    let dir = TempEvalDir::create()?;
    let db_file = dir.0.join("eval_corpus.db");
    let key = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    let mut db = IndexDb::open_with_key(&db_file, Some(key))?;

    const DIM: usize = 16;
    let now_ts: i64 = 1_797_000_000;

    // 1. Seed 120 realistic documents (core targets + noise/distractors)
    struct SeedDoc<'a> {
        path: &'a str,
        title: &'a str,
        text: &'a str,
        sens: Sensitivity,
        emb: Option<Vec<f32>>,
    }
    let target_docs = [
        SeedDoc {
            path: "/ws/architecture/distributed_consensus.md",
            title: "Distributed Consensus Notes",
            text: "Raft leader election quorum timeout and log compaction invariants for edge clusters.",
            sens: Sensitivity::Workspace,
            emb: Some(unit_vec(DIM, 0, 0.95, 1, 0.31)),
        },
        SeedDoc {
            path: "/ws/finance/q4_cloud_budget.md",
            title: "Q4 Infrastructure Spend Forecast",
            text: "Quarterly server expenditure breakdown across storage nodes, bandwidth egress, and reserved compute.",
            sens: Sensitivity::Workspace,
            emb: Some(unit_vec(DIM, 2, 0.96, 3, 0.28)),
        },
        SeedDoc {
            path: "/ws/medical/oncology_checklist.md",
            title: "Infusion Appointment Preparation",
            text: "Patient hydration schedule, pre-medication checklist, and clinic contact desk hours.",
            sens: Sensitivity::PrivateLocal,
            emb: Some(unit_vec(DIM, 4, 0.98, 5, 0.20)),
        },
        SeedDoc {
            path: "/ws/projects/omafind/performance.md",
            title: "SQLCipher Cold Start Profiling",
            text: "Covering indexes eliminate full table scans on encrypted pages and cut startup digest time below 1ms.",
            sens: Sensitivity::Workspace,
            emb: Some(unit_vec(DIM, 6, 0.97, 7, 0.24)),
        },
    ];

    let mut emb_by_title: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    for (idx, seed) in target_docs.iter().enumerate() {
        let chunks = vec![ChunkInput {
            chunk_index: 0,
            start_line: 1,
            end_line: 4,
            text: seed.text.to_string(),
        }];
        let hash = format!("target-hash-{idx}");
        let doc = DocumentUpsert {
            path: seed.path,
            source_type: "markdown",
            sensitivity: seed.sens,
            title: seed.title,
            mtime_ns: (now_ts - idx as i64 * 60) * 1_000_000_000,
            size_bytes: seed.text.len() as i64,
            content_hash: &hash,
            chunks: &chunks,
        };
        db.upsert_document(&doc)?;
        if let Some(ref v) = seed.emb {
            emb_by_title.insert(seed.title.to_string(), v.clone());
        }
    }

    // 116 workspace distractor documents across unrelated axes (8..15)
    for i in 0..116 {
        let path = format!("/ws/archive/note_{i:03}.md");
        let title = format!("General Engineering Note {i}");
        let text = format!(
            "Routine changelog entry #{i} covering build flags, dependency bumps, and weekly standup status."
        );
        let chunks = vec![ChunkInput {
            chunk_index: 0,
            start_line: 1,
            end_line: 2,
            text: text.clone(),
        }];
        let hash = format!("dist-hash-{i}");
        let doc = DocumentUpsert {
            path: &path,
            source_type: "markdown",
            sensitivity: Sensitivity::Workspace,
            title: &title,
            mtime_ns: (now_ts - 10_000 - i as i64 * 120) * 1_000_000_000,
            size_bytes: text.len() as i64,
            content_hash: &hash,
            chunks: &chunks,
        };
        db.upsert_document(&doc)?;
        emb_by_title.insert(title, unit_vec(DIM, 8 + (i % 8), 0.9, 9 + (i % 7), 0.43));
    }

    let missing_chunks = db.list_chunks_missing_embeddings(200)?;
    let chunk_embeddings: Vec<(i64, Vec<u8>)> = missing_chunks
        .into_iter()
        .filter_map(|(cid, content)| {
            let first_line = content.lines().next().unwrap_or("");
            emb_by_title
                .get(first_line)
                .map(|v| (cid, encode_f32_blob(v)))
        })
        .collect();
    db.set_chunk_embeddings_batch(&chunk_embeddings)?;

    // 2. Seed 240 messages (personal email, WhatsApp, receipts, and 220 promo distractors)
    let mut msgs: Vec<MessageInput> = vec![
        MessageInput {
            id: "email:primary:msg_flight_1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "thr_flight_1".into(),
            sender: "IndiGo Confirmations <bookings@goindigo.in>".into(),
            recipients: vec!["me@example.com".into()],
            subject: "Flight Booking Confirmed — PNR X9K2LP Bengaluru to Delhi".into(),
            sent_at: now_ts - 3600,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Your boarding pass and PNR X9K2LP for flight 6E-2041 departing 07:15 AM.".into(),
            attachments: vec![],
            archived: false,
        },
        MessageInput {
            id: "whatsapp:priya:msg_1".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "Priya Sharma".into(),
            thread_id: "wa:priya".into(),
            sender: "Priya Sharma".into(),
            recipients: vec![],
            subject: String::new(),
            sent_at: now_ts - 1800,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Can you review the lease renewal addendum before Friday 5pm?".into(),
            attachments: vec![],
            archived: false,
        },
        MessageInput {
            id: "email:gmail:msg_tax_1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "thr_tax_1".into(),
            sender: "Rohan Mehta <rohan@ca-advisory.in>".into(),
            recipients: vec!["me@example.com".into()],
            subject: "Form 16 and Advance Tax Challan Summary".into(),
            sent_at: now_ts - 7200,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Attached is your verified quarterly remittance receipt and capital gains sheet.".into(),
            attachments: vec!["form16.pdf".into()],
            archived: false,
        },
    ];

    for i in 0..237 {
        msgs.push(MessageInput {
            id: format!("email:gmail:promo_{i:03}"),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: format!("thr_promo_{i:03}"),
            sender: format!("Deals Weekly <promo{i}@shop-offers.example>"),
            recipients: vec!["me@example.com".into()],
            subject: format!("Flash Sale #{i}: 50% OFF Weekend Mega Clearance!"),
            sent_at: now_ts - 86_400 - i as i64 * 300,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Unsubscribe here. Limited time offer on gadgets, flights, and fashion deals.".into(),
            attachments: vec![],
            archived: false,
        });
    }
    db.upsert_messages_batch(&msgs)?;
    db.set_message_embeddings_batch(&[
        (
            "whatsapp:priya:msg_1".to_string(),
            encode_f32_blob(&unit_vec(DIM, 10, 0.96, 11, 0.28)),
        ),
        (
            "email:gmail:msg_tax_1".to_string(),
            encode_f32_blob(&unit_vec(DIM, 12, 0.97, 13, 0.24)),
        ),
    ])?;

    // 3. Evaluate exact FTS, hybrid semantic recovery (zero lexical overlap!), privacy isolation, and message lookup
    let cases = vec![
        EvalCase {
            name: "fts_exact_doc_consensus".into(),
            query: "Raft leader election quorum timeout".into(),
            expected_ids: vec!["distributed_consensus.md".into()],
            forbidden_ids: vec!["oncology_checklist.md".into()],
            query_embedding: None,
            scope: "docs".into(),
            k: 10,
            allow_private: false,
        },
        EvalCase {
            name: "semantic_zero_lexical_overlap_doc".into(),
            // Query shares ZERO keywords with q4_cloud_budget.md; must recover via int8 cosine vector!
            query: "annual AWS bill projections".into(),
            expected_ids: vec!["q4_cloud_budget.md".into()],
            forbidden_ids: vec!["oncology_checklist.md".into()],
            query_embedding: Some(unit_vec(DIM, 2, 0.95, 3, 0.31)),
            scope: "docs".into(),
            k: 10,
            allow_private: false,
        },
        EvalCase {
            name: "privacy_workspace_excludes_private_doc".into(),
            query: "infusion appointment hydration schedule".into(),
            expected_ids: vec![],
            forbidden_ids: vec!["oncology_checklist.md".into()],
            query_embedding: Some(unit_vec(DIM, 4, 0.98, 5, 0.20)),
            scope: "docs".into(),
            k: 10,
            allow_private: false,
        },
        EvalCase {
            name: "private_allowed_recovers_private_doc".into(),
            query: "infusion appointment hydration schedule".into(),
            expected_ids: vec!["oncology_checklist.md".into()],
            forbidden_ids: vec![],
            query_embedding: Some(unit_vec(DIM, 4, 0.98, 5, 0.20)),
            scope: "docs".into(),
            k: 10,
            allow_private: true,
        },
        EvalCase {
            name: "fts_sqlcipher_cold_start_doc".into(),
            query: "SQLCipher covering indexes startup digest".into(),
            expected_ids: vec!["performance.md".into()],
            forbidden_ids: vec![],
            query_embedding: Some(unit_vec(DIM, 6, 0.97, 7, 0.24)),
            scope: "docs".into(),
            k: 10,
            allow_private: true,
        },
        EvalCase {
            name: "msg_exact_pnr_beats_237_promos".into(),
            query: "PNR X9K2LP flight Bengaluru".into(),
            expected_ids: vec!["email:primary:msg_flight_1".into()],
            forbidden_ids: vec!["promo_000".into()],
            query_embedding: None,
            scope: "messages".into(),
            k: 10,
            allow_private: true,
        },
        EvalCase {
            name: "msg_whatsapp_lease_lookup".into(),
            query: "Priya lease renewal addendum".into(),
            expected_ids: vec!["whatsapp:priya:msg_1".into()],
            forbidden_ids: vec![],
            query_embedding: Some(unit_vec(DIM, 10, 0.96, 11, 0.28)),
            scope: "messages".into(),
            k: 10,
            allow_private: true,
        },
        EvalCase {
            name: "msg_semantic_zero_lexical_tax_recovery".into(),
            // Zero lexical overlap with "Form 16 and Advance Tax Challan Summary"
            query: "accountant filing paperwork".into(),
            expected_ids: vec!["email:gmail:msg_tax_1".into()],
            forbidden_ids: vec![],
            query_embedding: Some(unit_vec(DIM, 12, 0.97, 13, 0.24)),
            scope: "messages".into(),
            k: 10,
            allow_private: true,
        },
    ];

    let mut results = Vec::with_capacity(cases.len());
    for case in &cases {
        let t0 = Instant::now();
        let mut returned = Vec::new();
        if case.scope == "docs" || case.scope == "all" {
            let docs = db.search_documents_hybrid(
                &case.query,
                case.query_embedding.as_deref(),
                None,
                None,
                case.allow_private,
                case.k,
            )?;
            returned.extend(docs.into_iter().map(|d| d.path));
        }
        if case.scope == "messages" || case.scope == "all" {
            let filter = MessageFilter {
                connector: None,
                sender: None,
                since_ts: None,
                archived: None,
                allow_private: case.allow_private,
                limit: case.k,
                order: Default::default(),
            };
            let hits = db.search_messages_hybrid_by_filter(
                &case.query,
                case.query_embedding.as_deref(),
                &filter,
            )?;
            returned.extend(hits.into_iter().map(|m| m.id));
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push(score_eval_case(case, returned, ms));
    }

    Ok(EvalReport::from_cases("offline-synthetic-360", results))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ir_metrics_compute_recall_mrr_precision_and_leaks() {
        let case = EvalCase {
            name: "sample".into(),
            query: "q".into(),
            expected_ids: vec!["doc_a".into(), "doc_b".into()],
            forbidden_ids: vec!["secret_x".into()],
            query_embedding: None,
            scope: "docs".into(),
            k: 10,
            allow_private: false,
        };
        let res = score_eval_case(
            &case,
            vec!["other".into(), "doc_a".into(), "secret_x".into(), "doc_b".into()],
            4.2,
        );
        assert_eq!(res.recall_at_1, 0.0);
        assert_eq!(res.recall_at_5, 1.0);
        assert_eq!(res.mrr_at_10, 0.5);
        assert_eq!(res.precision_at_1, 0.0);
        assert_eq!(res.leak_count, 1);
        assert_eq!(res.matched_rank, Some(2));
    }

    #[test]
    fn offline_synthetic_eval_meets_thresholds() {
        let report = run_offline_eval_suite().expect("offline eval suite");
        report
            .check_thresholds(&EvalThresholds::default())
            .unwrap_or_else(|errs| panic!("Offline eval failed: {errs:?}\n{report:#?}"));
        assert!(report.mean_recall_at_5 >= 0.99);
        assert!(report.mean_mrr_at_10 >= 0.95);
        assert_eq!(report.total_leaks, 0);
    }
}
