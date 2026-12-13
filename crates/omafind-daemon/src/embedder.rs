//! Cached Ollama health checks and adaptive background dense-vector embedding worker.

use crate::state::{ArcBusyFlagGuard, BusyFlagGuard, DaemonState};
use omafind_core::db::IndexDb;
use omafind_core::ollama::OllamaHealth;
use omafind_core::vector::encode_f32_blob;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const BG_MSG_BATCH_LIMIT: usize = 4;
const BG_DOC_BATCH_LIMIT: usize = 4;
const BG_ARTIFACT_BATCH_LIMIT: usize = 4;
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

/// Non-blocking status helper: returns cached health immediately (kicking off a coalesced
/// background refresh when stale) so UI launches never stall on an Ollama HTTP roundtrip.
pub(crate) async fn ollama_health_fast(state: &Arc<DaemonState>) -> OllamaHealth {
    if let Some((cached, fresh)) = state.cached_health_stale_ok() {
        if !fresh {
            if let Some(guard) = state.try_begin_health_refresh() {
                let st = Arc::clone(state);
                tokio::spawn(async move {
                    let _guard = guard;
                    let h = st
                        .ollama
                        .health_check(
                            st.config.ollama.enabled,
                            &st.config.ollama.chat_model,
                            &st.config.ollama.embed_model,
                        )
                        .await;
                    st.store_health(&h);
                });
            }
        }
        return cached;
    }
    ollama_health(state).await
}

pub(crate) async fn embed_query_if_ready(
    state: &DaemonState,
    query: &str,
    health: &OllamaHealth,
) -> Option<Vec<f32>> {
    embed_query_if_ready_with_timeout(state, query, health, Duration::from_millis(200)).await
}

fn normalize_embed_cache_key(query: &str) -> String {
    query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

pub(crate) fn spawn_embed_warmup(state: &DaemonState) {
    if state.embed_warming.swap(true, Ordering::AcqRel) {
        return;
    }
    let guard = ArcBusyFlagGuard(Arc::clone(&state.embed_warming));
    let ollama = state.ollama.clone();
    let model = state.config.ollama.embed_model.clone();
    tokio::spawn(async move {
        let _guard = guard;
        ollama.warm_embed_model(&model).await;
    });
}

pub(crate) async fn embed_query_if_ready_with_timeout(
    state: &DaemonState,
    query: &str,
    health: &OllamaHealth,
    max_wait: Duration,
) -> Option<Vec<f32>> {
    let capped_query: String = query.chars().take(512).collect();
    let key = normalize_embed_cache_key(&capped_query);
    if key.is_empty() || !health.reachable || !health.has_embed_model {
        return None;
    }
    if let Some(cached) = state.cached_query_embedding(&key) {
        return Some(cached);
    }
    if state.embedding_busy.load(Ordering::Relaxed) || state.embed_warming.load(Ordering::Acquire) {
        return None;
    }
    match tokio::time::timeout(
        max_wait,
        state
            .ollama
            .embed(&state.config.ollama.embed_model, &capped_query),
    )
    .await
    {
        Ok(Ok(vec)) => {
            state.store_query_embedding(key, vec.clone());
            Some(vec)
        }
        Ok(Err(_)) => None,
        Err(_timeout) => {
            // The 200ms interactive deadline dropped the connection before Ollama finished
            // loading the embedding runner (HTTP 499). Finish loading once in the background so
            // subsequent queries don't keep paying 200ms and aborting the load in a loop.
            spawn_embed_warmup(state);
            None
        }
    }
}

async fn embed_pending_batch<Id, FList, FSave>(
    state: &DaemonState,
    batch_limit: usize,
    list_fn: FList,
    save_fn: FSave,
) -> bool
where
    Id: Send + 'static,
    FList: FnOnce(&IndexDb, usize) -> Result<Vec<(Id, String)>, String> + Send + 'static,
    FSave: FnOnce(&mut IndexDb, &[(Id, Vec<u8>)]) -> Result<usize, String> + Send + 'static,
{
    let reader_arc = Arc::clone(&state.db_reader);
    let pending = tokio::task::spawn_blocking(move || {
        let Ok(db) = reader_arc.lock() else {
            return Vec::new();
        };
        list_fn(&db, batch_limit).unwrap_or_default()
    })
    .await
    .unwrap_or_default();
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

    let items: Vec<(Id, Vec<u8>)> = pending
        .into_iter()
        .zip(vecs)
        .map(|((id, _), vec)| (id, encode_f32_blob(&vec)))
        .collect();
    let writer_arc = Arc::clone(&state.db);
    let saved = tokio::task::spawn_blocking(move || {
        writer_arc
            .lock()
            .ok()
            .and_then(|mut db| save_fn(&mut db, &items).ok())
            .unwrap_or(0)
    })
    .await
    .unwrap_or(0);
    saved > 0
}

async fn run_background_embeddings(state: &DaemonState) -> bool {
    // Yield CPU & Ollama completely during active interactive search/AI sessions.
    if !state.is_interactive_quiet(20) {
        return false;
    }

    let health = ollama_health(state).await;
    if !health.reachable || !health.has_embed_model {
        return false;
    }

    // If a heavy optional `deep_chat_model` is resident in Ollama, yield to avoid RAM pressure.
    // Compact default `chat_model` (e.g. qwen3.5:2b) + `nomic-embed-text` (~274 MB) coexist safely
    // once interactive activity has been quiet for >= 20s.
    if let Some(deep) = state
        .config
        .ollama
        .deep_chat_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if state.ollama.is_model_loaded(deep).await {
            return false;
        }
    }

    state.embedding_busy.store(true, Ordering::SeqCst);
    let _busy_guard = BusyFlagGuard(&state.embedding_busy);

    // Priority-interleaved embedding: NEVER starve high-signal personal/receipt mail & WhatsApp
    // behind a large document-chunk backlog. Run one small message batch AND one recent doc-chunk
    // batch per idle cycle (re-checking interactive quietness in between), then artifacts.
    let did_msgs = embed_pending_batch(
        state,
        BG_MSG_BATCH_LIMIT,
        |db, lim| db.list_messages_missing_embeddings(lim),
        |db, items| db.set_message_embeddings_batch(items),
    )
    .await;

    let did_docs = if state.is_interactive_quiet(20) {
        embed_pending_batch(
            state,
            BG_DOC_BATCH_LIMIT,
            |db, lim| db.list_chunks_missing_embeddings(lim),
            |db, items| db.set_chunk_embeddings_batch(items),
        )
        .await
    } else {
        false
    };

    if did_msgs || did_docs {
        return true;
    }

    embed_pending_batch(
        state,
        BG_ARTIFACT_BATCH_LIMIT,
        |db, lim| db.list_artifacts_missing_embeddings(lim),
        |db, items| db.set_artifact_embeddings_batch(items),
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
            let had_backlog = tokio::select! {
                res = run_background_embeddings(&state) => res,
                _ = &mut shutdown_rx => return,
            };
            let next_secs = if had_backlog { 15 } else { 120 };
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(next_secs)) => {}
                _ = &mut shutdown_rx => return,
            }
        }
    }))
}
