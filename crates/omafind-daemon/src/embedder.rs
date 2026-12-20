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

const BG_TEXT_MAX_CHARS: usize = 2_000;
const BG_IDLE_NO_BACKLOG_SECS: u64 = 120;
const BATTERY_PAUSE_THRESHOLD_PCT: u8 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedTick {
    Progressed,
    Empty,
    Deferred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatteryState {
    discharging: bool,
    capacity_pct: Option<u8>,
}

fn parse_load_avg_1m(contents: &str) -> Option<f64> {
    contents.split_whitespace().next()?.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

fn read_system_load_ratio() -> Option<f64> {
    let raw = std::fs::read_to_string("/proc/loadavg").ok()?;
    let load1 = parse_load_avg_1m(&raw)?;
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as f64)
        .unwrap_or(1.0)
        .max(1.0);
    Some(load1 / cpus)
}

fn read_battery_state() -> BatteryState {
    let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") else {
        return BatteryState {
            discharging: false,
            capacity_pct: None,
        };
    };
    let mut discharging = false;
    let mut capacity_pct: Option<u8> = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(kind) = std::fs::read_to_string(dir.join("type")) else {
            continue;
        };
        if kind.trim() != "Battery" {
            continue;
        }
        if let Ok(status) = std::fs::read_to_string(dir.join("status")) {
            if status.trim().eq_ignore_ascii_case("Discharging") {
                discharging = true;
            }
        }
        if let Ok(cap_raw) = std::fs::read_to_string(dir.join("capacity")) {
            if let Ok(cap) = cap_raw.trim().parse::<u8>() {
                capacity_pct = Some(capacity_pct.map_or(cap, |prev| prev.min(cap)));
            }
        }
    }
    BatteryState {
        discharging,
        capacity_pct,
    }
}

fn is_system_busy(max_load_ratio: f64) -> bool {
    read_system_load_ratio().is_some_and(|ratio| ratio > max_load_ratio)
}

fn battery_throttle(bat: BatteryState, pause_on_battery: bool) -> (bool, usize, u64) {
    if !bat.discharging {
        return (false, 1, 1);
    }
    if pause_on_battery || bat.capacity_pct.is_some_and(|c| c < BATTERY_PAUSE_THRESHOLD_PCT) {
        return (true, 1, 2);
    }
    // On battery above threshold: halve batch size and double interval.
    (false, 2, 2)
}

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
            .embed_query(&state.config.ollama.embed_model, &capped_query),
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
    kind: &str,
    batch_limit: usize,
    poisoned: &mut std::collections::HashSet<String>,
    list_fn: FList,
    save_fn: FSave,
) -> bool
where
    Id: Send + std::fmt::Display + 'static,
    FList: FnOnce(&IndexDb, usize) -> Result<Vec<(Id, String)>, String> + Send + 'static,
    FSave: FnOnce(&mut IndexDb, &[(Id, Vec<u8>)]) -> Result<usize, String> + Send + 'static,
{
    let fetch_limit = (batch_limit + poisoned.len()).min(200);
    let reader_arc = Arc::clone(&state.db_reader);
    let raw_pending = tokio::task::spawn_blocking(move || {
        let Ok(db) = reader_arc.lock() else {
            return Vec::new();
        };
        list_fn(&db, fetch_limit).unwrap_or_default()
    })
    .await
    .unwrap_or_default();
    let pending: Vec<(Id, String)> = raw_pending
        .into_iter()
        .filter(|(id, _)| !poisoned.contains(&format!("{kind}:{id}")))
        .take(batch_limit)
        .collect();
    if pending.is_empty() {
        return false;
    }

    let texts: Vec<String> = pending
        .iter()
        .map(|(_, t)| t.chars().take(BG_TEXT_MAX_CHARS).collect())
        .collect();
    let items: Vec<(Id, Vec<u8>)> = match state
        .ollama
        .embed_documents_batch(&state.config.ollama.embed_model, &texts)
        .await
    {
        Ok(vecs) if vecs.len() == pending.len() => pending
            .into_iter()
            .zip(vecs)
            .map(|((id, _), vec)| (id, encode_f32_blob(&vec)))
            .collect(),
        Ok(vecs) if !vecs.is_empty() => pending
            .into_iter()
            .zip(vecs)
            .map(|((id, _), vec)| (id, encode_f32_blob(&vec)))
            .collect(),
        Ok(_) | Err(_) => {
            // Isolate any single poison row (e.g. pathological unicode/length that triggers an
            // Ollama 400/500) by falling back to per-item embedding so it never blocks the queue.
            let mut salvaged = Vec::new();
            let mut consecutive_transport_errs = 0usize;
            for ((id, _), text) in pending.into_iter().zip(texts) {
                match state
                    .ollama
                    .embed_documents_batch(&state.config.ollama.embed_model, &[text])
                    .await
                {
                    Ok(mut vecs) if !vecs.is_empty() => {
                        consecutive_transport_errs = 0;
                        salvaged.push((id, encode_f32_blob(&vecs.remove(0))));
                    }
                    Ok(_) => {
                        if poisoned.len() < 512 {
                            poisoned.insert(format!("{kind}:{id}"));
                        }
                    }
                    Err(err) => {
                        eprintln!("[omafind-d] embedder skipped {kind} row {id}: {err}");
                        if err.contains("400") || err.contains("context length") || err.contains("invalid") {
                            if poisoned.len() < 512 {
                                poisoned.insert(format!("{kind}:{id}"));
                            }
                        } else {
                            consecutive_transport_errs += 1;
                            if consecutive_transport_errs >= 2 {
                                break;
                            }
                        }
                    }
                }
            }
            salvaged
        }
    };
    if items.is_empty() {
        return false;
    }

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

async fn run_background_embeddings(
    state: &DaemonState,
    poisoned: &mut std::collections::HashSet<String>,
) -> (EmbedTick, u64) {
    let idle_secs = state.config.ollama.bg_idle_secs();
    let max_load_ratio = state.config.ollama.bg_max_load_ratio();
    let base_interval = state.config.ollama.bg_interval_secs();

    // Yield CPU & Ollama completely during active interactive search/AI sessions.
    if !state.is_interactive_quiet(idle_secs) {
        return (EmbedTick::Deferred, base_interval);
    }

    // Yield before touching SQLCipher or Ollama when the machine is under load
    // (e.g. builds, servers, video calls).
    if is_system_busy(max_load_ratio) {
        return (EmbedTick::Deferred, base_interval);
    }

    let bat = read_battery_state();
    let (pause_bat, batch_div, interval_mult) =
        battery_throttle(bat, state.config.ollama.bg_embed_pause_on_battery);
    let interval_secs = base_interval.saturating_mul(interval_mult);
    if pause_bat {
        return (EmbedTick::Deferred, interval_secs);
    }
    let batch_limit = (state.config.ollama.bg_batch_size() / batch_div).max(1);

    // LightMem / SimpleMem offline episodic memory consolidation (<15ms, zero Ollama load):
    // incrementally extracts dated canonical facts from new personal messages, notes, and chats
    // strictly during idle/low-load windows (Libra QoS).
    {
        let db_arc = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || {
            if let Ok(db) = db_arc.lock() {
                let _ = db.consolidate_episodic_memory(100, 60, 20, false);
            }
        })
        .await;
    }

    let health = ollama_health(state).await;
    if !health.reachable || !health.has_embed_model {
        return (EmbedTick::Deferred, interval_secs);
    }

    // If a heavy optional `deep_chat_model` is resident in Ollama, yield to avoid RAM pressure.
    // Compact default `chat_model` (e.g. qwen3.5:2b) + `nomic-embed-text` (~274 MB) coexist safely
    // once interactive activity has been quiet and system load is low.
    if let Some(deep) = state
        .config
        .ollama
        .deep_chat_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if state.ollama.is_model_loaded(deep).await {
            return (EmbedTick::Deferred, interval_secs);
        }
    }

    state.embedding_busy.store(true, Ordering::SeqCst);
    let _busy_guard = BusyFlagGuard(&state.embedding_busy);

    // Priority-interleaved embedding: NEVER starve high-signal personal/receipt mail & WhatsApp
    // behind a large document-chunk backlog. Run one small message batch AND one recent doc-chunk
    // batch per idle cycle (re-checking interactive quietness AND load in between), then artifacts.
    let did_msgs = embed_pending_batch(
        state,
        "msg",
        batch_limit,
        poisoned,
        |db, lim| db.list_messages_missing_embeddings(lim),
        |db, items| db.set_message_embeddings_batch(items),
    )
    .await;

    let did_docs = if state.is_interactive_quiet(idle_secs) && !is_system_busy(max_load_ratio) {
        embed_pending_batch(
            state,
            "chunk",
            batch_limit,
            poisoned,
            |db, lim| db.list_chunks_missing_embeddings(lim),
            |db, items| db.set_chunk_embeddings_batch(items),
        )
        .await
    } else {
        false
    };

    if did_msgs || did_docs {
        return (EmbedTick::Progressed, interval_secs);
    }

    if !state.is_interactive_quiet(idle_secs) || is_system_busy(max_load_ratio) {
        return (EmbedTick::Deferred, interval_secs);
    }

    let did_artifacts = embed_pending_batch(
        state,
        "art",
        batch_limit,
        poisoned,
        |db, lim| db.list_artifacts_missing_embeddings(lim),
        |db, items| db.set_artifact_embeddings_batch(items),
    )
    .await;
    if did_artifacts {
        return (EmbedTick::Progressed, interval_secs);
    }

    // Background prefix-version upgrade (`embed_version < CURRENT_EMBED_VERSION`): once all
    // brand-new rows have embeddings, smoothly upgrade legacy pre-prefix `nomic-embed*` vectors
    // during idle windows at half batch size with zero disruption to live search.
    let model_needs_prefix = state
        .config
        .ollama
        .embed_model
        .to_ascii_lowercase()
        .contains("nomic-embed");
    if model_needs_prefix && state.is_interactive_quiet(idle_secs) && !is_system_busy(max_load_ratio)
    {
        let upgrade_limit = (batch_limit / 2).max(1);
        let upgraded_msgs = embed_pending_batch(
            state,
            "msg_v2",
            upgrade_limit,
            poisoned,
            |db, lim| {
                db.list_messages_stale_embeddings(
                    omafind_core::db::CURRENT_EMBED_VERSION,
                    lim,
                )
            },
            |db, items| db.set_message_embeddings_batch(items),
        )
        .await;
        let upgraded_docs = if !upgraded_msgs
            && state.is_interactive_quiet(idle_secs)
            && !is_system_busy(max_load_ratio)
        {
            embed_pending_batch(
                state,
                "chunk_v2",
                upgrade_limit,
                poisoned,
                |db, lim| {
                    db.list_chunks_stale_embeddings(
                        omafind_core::db::CURRENT_EMBED_VERSION,
                        lim,
                    )
                },
                |db, items| db.set_chunk_embeddings_batch(items),
            )
            .await
        } else {
            false
        };
        if upgraded_msgs || upgraded_docs {
            return (EmbedTick::Progressed, interval_secs);
        }
    }

    (EmbedTick::Empty, BG_IDLE_NO_BACKLOG_SECS.max(interval_secs))
}

pub(crate) fn spawn_background_embedder(
    state: Arc<DaemonState>,
    mut shutdown_rx: oneshot::Receiver<()>,
) -> Option<JoinHandle<()>> {
    if !state.config.ollama.enabled {
        return None;
    }
    Some(tokio::spawn(async move {
        let startup_delay = state.config.ollama.bg_interval_secs().min(30);
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(startup_delay)) => {}
            _ = &mut shutdown_rx => return,
        }
        let mut poisoned = std::collections::HashSet::<String>::new();
        loop {
            let (tick, suggested_secs) = tokio::select! {
                res = run_background_embeddings(&state, &mut poisoned) => res,
                _ = &mut shutdown_rx => return,
            };
            let next_secs = match tick {
                EmbedTick::Progressed => suggested_secs,
                EmbedTick::Deferred => suggested_secs,
                EmbedTick::Empty => BG_IDLE_NO_BACKLOG_SECS.max(suggested_secs),
            };
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(next_secs)) => {}
                _ = &mut shutdown_rx => return,
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_loadavg_safely() {
        assert_eq!(parse_load_avg_1m("1.42 0.98 0.77 2/412 12345\n"), Some(1.42));
        assert_eq!(parse_load_avg_1m("0.00 0.00 0.00"), Some(0.0));
        assert_eq!(parse_load_avg_1m(""), None);
        assert_eq!(parse_load_avg_1m("NaN 1.0 1.0"), None);
    }

    #[test]
    fn battery_throttle_behaves_conservatively() {
        assert_eq!(
            battery_throttle(BatteryState { discharging: false, capacity_pct: Some(10) }, true),
            (false, 1, 1)
        );
        assert_eq!(
            battery_throttle(BatteryState { discharging: true, capacity_pct: Some(80) }, false),
            (false, 2, 2)
        );
        assert_eq!(
            battery_throttle(BatteryState { discharging: true, capacity_pct: Some(20) }, false),
            (true, 1, 2)
        );
        assert_eq!(
            battery_throttle(BatteryState { discharging: true, capacity_pct: Some(80) }, true),
            (true, 1, 2)
        );
    }
}
