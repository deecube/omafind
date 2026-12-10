//! Cached Ollama health checks and adaptive background dense-vector embedding worker.

use crate::state::{BusyFlagGuard, DaemonState};
use omafind_core::db::IndexDb;
use omafind_core::ollama::OllamaHealth;
use omafind_core::vector::encode_f32_blob;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const BG_BATCH_LIMIT: usize = 2;
const BG_TEXT_MAX_CHARS: usize = 700;

pub(crate) async fn ollama_health(state: &DaemonState) -> OllamaHealth {
    if let Some(cached) = state.cached_health() {
        return cached;
    }
    let fresh = state
        .ollama
        .health_check(
            state.config.ollama.enabled,
            &state.config.ollama.chat_model,
            &state.config.ollama.embed_model,
        )
        .await;
    state.store_health(&fresh);
    fresh
}

pub(crate) async fn embed_query_if_ready(
    state: &DaemonState,
    query: &str,
    health: &OllamaHealth,
) -> Option<Vec<f32>> {
    embed_query_if_ready_with_timeout(state, query, health, Duration::from_millis(200)).await
}

pub(crate) async fn embed_query_if_ready_with_timeout(
    state: &DaemonState,
    query: &str,
    health: &OllamaHealth,
    max_wait: Duration,
) -> Option<Vec<f32>> {
    if query.trim().is_empty()
        || !health.reachable
        || !health.has_embed_model
        || state.embedding_busy.load(Ordering::Relaxed)
    {
        return None;
    }
    tokio::time::timeout(
        max_wait,
        state.ollama.embed(&state.config.ollama.embed_model, query),
    )
    .await
    .ok()
    .and_then(Result::ok)
}

async fn embed_pending_batch<Id, FList, FSave>(
    state: &DaemonState,
    list_fn: FList,
    save_fn: FSave,
) -> bool
where
    FList: FnOnce(&IndexDb, usize) -> Result<Vec<(Id, String)>, String>,
    FSave: Fn(&IndexDb, Id, &[u8]) -> Result<(), String>,
{
    let pending = {
        let Ok(db) = state.db.lock() else {
            return false;
        };
        list_fn(&db, BG_BATCH_LIMIT).unwrap_or_default()
    };
    if pending.is_empty() {
        return false;
    }

    let texts: Vec<String> = pending
        .iter()
        .map(|(_, t)| t.chars().take(BG_TEXT_MAX_CHARS).collect())
        .collect();
    let Ok(vecs) = state
        .ollama
        .embed_batch(&state.config.ollama.embed_model, &texts)
        .await
    else {
        return false;
    };
    if vecs.is_empty() {
        return false;
    }

    if let Ok(db) = state.db.lock() {
        for ((id, _), vec) in pending.into_iter().zip(vecs) {
            let _ = save_fn(&db, id, &encode_f32_blob(&vec));
        }
    }
    true
}

async fn run_background_embeddings(state: &DaemonState) -> bool {
    let health = ollama_health(state).await;
    if !health.reachable || !health.has_embed_model {
        return false;
    }

    // Yield CPU completely while the interactive chat model is loaded in Ollama so
    // background embedding never starves live chat inference on CPU-only laptops.
    if state
        .ollama
        .is_model_loaded(&state.config.ollama.chat_model)
        .await
    {
        return false;
    }

    state.embedding_busy.store(true, Ordering::SeqCst);
    let _busy_guard = BusyFlagGuard(&state.embedding_busy);

    // Embed one small batch per cycle (documents -> messages -> artifacts) to stay gentle on CPU.
    if embed_pending_batch(
        state,
        |db, lim| db.list_chunks_missing_embeddings(lim),
        |db, id, blob| db.set_chunk_embedding(id, blob),
    )
    .await
    {
        return true;
    }
    if embed_pending_batch(
        state,
        |db, lim| db.list_messages_missing_embeddings(lim),
        |db, id, blob| db.set_message_embedding(&id, blob),
    )
    .await
    {
        return true;
    }
    embed_pending_batch(
        state,
        |db, lim| db.list_artifacts_missing_embeddings(lim),
        |db, id, blob| db.set_artifact_embedding(&id, blob),
    )
    .await
}

pub(crate) fn spawn_background_embedder(
    state: Arc<DaemonState>,
    mut shutdown_rx: oneshot::Receiver<()>,
) -> Option<JoinHandle<()>> {
    if !state.config.ollama.enabled {
        return None;
    }
    Some(tokio::spawn(async move {
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(15)) => {}
            _ = &mut shutdown_rx => return,
        }
        loop {
            let had_backlog = run_background_embeddings(&state).await;
            let next_secs = if had_backlog { 45 } else { 120 };
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(next_secs)) => {}
                _ = &mut shutdown_rx => return,
            }
        }
    }))
}
