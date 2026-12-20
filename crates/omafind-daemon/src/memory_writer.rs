//! Preemptible idle-time SLM Episodic Memory Writer (LightMem / SimpleMem).
//!
//! Runs strictly during deep-idle, low-load windows after urgent embedding queues are empty,
//! racing every Ollama `chat_json_schema` request against `DaemonState::wait_for_preemption` so
//! any interactive chat turn immediately aborts background synthesis (`HTTP 499`, `<25ms`).

use crate::state::DaemonState;
use omafind_core::db::EPISODIC_SLM_MSG_CURSOR;
use omafind_core::episodic::{
    build_slm_memory_prompt, slm_memory_extraction_schema, verify_slm_extracted_facts,
};
use omafind_core::util::format_unix_local;
use std::sync::Arc;

/// Processes up to `max_items` recent authored personal messages (email/WhatsApp) using grammar-
/// constrained local Ollama JSON extraction, storing verified bi-temporal facts into `memory_facts`.
/// Returns `Ok(true)` if at least one item was scanned, `Ok(false)` if caught up or preempted.
pub(crate) async fn run_preemptible_slm_memory_tick(
    state: &DaemonState,
    max_items: usize,
) -> bool {
    let start_gen = state.preempt_generation();
    if state.has_active_interactive_lease() {
        return false;
    }

    let reader_arc = Arc::clone(&state.db_reader);
    let candidates: Vec<(String, String, String, String, i64, String)> =
        tokio::task::spawn_blocking(move || {
            let Ok(db) = reader_arc.lock() else {
                return Vec::new();
            };
            let cursor: i64 = db
                .get_kv(EPISODIC_SLM_MSG_CURSOR)
                .ok()
                .flatten()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0);
            db.list_personal_prose_messages_since(cursor, max_items.clamp(1, 3))
                .unwrap_or_default()
        })
        .await
        .unwrap_or_default();

    if candidates.is_empty() {
        return false;
    }

    let schema = slm_memory_extraction_schema();
    let chat_model = state.config.ollama.chat_model.clone();
    let mut processed = 0usize;
    let mut max_ts = 0i64;
    let mut verified_batch = Vec::new();

    for (id, subject, sender, body, sent_at, sensitivity) in candidates {
        if state.preempt_generation() != start_gen || state.has_active_interactive_lease() {
            break;
        }
        let anchor_iso = format_unix_local(sent_at);
        let header = format!("{subject} (from {sender})");
        let (sys, user) = build_slm_memory_prompt("message", &header, &body, &anchor_iso);

        let res = tokio::select! {
            biased;
            _ = state.wait_for_preemption(start_gen) => {
                // Interactive turn started: abort background Ollama call immediately (`HTTP 499`).
                break;
            }
            out = state.ollama.chat_json_schema_with_timeout(&chat_model, &sys, &user, &schema, 220, 30) => out,
        };

        processed += 1;
        if sent_at > max_ts {
            max_ts = sent_at;
        }

        if let Ok(raw_json) = res {
            let source_text = format!("{subject}\n{sender}\n{body}");
            let facts = verify_slm_extracted_facts(
                &raw_json,
                &source_text,
                &id,
                sent_at,
                &sensitivity,
            );
            verified_batch.extend(facts);
        }
    }

    if processed == 0 {
        return false;
    }

    let writer_arc = Arc::clone(&state.db);
    let _ = tokio::task::spawn_blocking(move || {
        if let Ok(db) = writer_arc.lock() {
            for f in &verified_batch {
                let _ = db.upsert_memory_fact_bitemporal(
                    &f.input,
                    &f.kind,
                    f.valid_at,
                    f.confidence,
                    "slm",
                );
            }
            if max_ts > 0 {
                let _ = db.set_kv(EPISODIC_SLM_MSG_CURSOR, &max_ts.to_string());
            }
        }
    })
    .await;

    true
}
