//! Deterministic Retrieval Quality & Latency Regression Gate (Recall@K, MRR@10, Privacy & p95).

use omafind_core::eval::{run_offline_eval_suite, EvalThresholds};

#[test]
fn offline_retrieval_eval_meets_recall_mrr_privacy_and_latency_gates() {
    let report = run_offline_eval_suite().expect("run_offline_eval_suite");
    let thresholds = EvalThresholds {
        min_recall_at_5: 0.95,
        min_mrr_at_10: 0.90,
        max_leaks: 0,
        max_p95_ms: 150.0,
    };
    report
        .check_thresholds(&thresholds)
        .unwrap_or_else(|errs| panic!("Retrieval regression gate failed: {errs:?}\n{report:#?}"));
}
