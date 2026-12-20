//! Passive read-only WhatsApp Multi-Device background listener with exponential backoff reconnect.

use super::backfill::run_wa_metadata_and_history_backfill;
use super::cache::{strip_ad_suffix, WaNameCache, SELF_CHAT_LABEL};
use super::events::{handle_wa_event, IngestContext, INGEST_EVENT_KINDS};
use super::store::{
    full_history_device_props, open_encrypted_wa_store, read_wa_lid_mappings,
    read_wa_own_identity, reset_wa_appstate_for_archive_sync,
};
use super::WhatsAppListenerOptions;
use omafind_core::db::migrate_sqlite_to_sqlcipher_if_plaintext;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::Notify;
use whatsapp_rust::prelude::Bot;

const WA_APPSTATE_RESYNC_KV: &str = "wa_appstate_resync_v2";

/// Runs the WhatsApp Multi-Device listener inside `omafind-d`,
/// indexing HistorySync backfills, contact/group subjects, and live/offline messages,
/// and publishing the active client to `wa_sender` for confirmed outbound replies.
pub async fn run_whatsapp_listener(opts: WhatsAppListenerOptions) {
    let WhatsAppListenerOptions {
        cfg,
        vault,
        wa_db_path,
        db,
        wa_sender,
        mut shutdown_rx,
        on_change,
        on_self_command,
        health,
    } = opts;
    if !cfg.enabled {
        return;
    }
    if !wa_db_path.exists() {
        if let Some(ref h) = health {
            h.set_error("not paired (run omafind auth add-whatsapp)");
        }
        return;
    }

    let mut initial_cache = WaNameCache::default();
    if let Ok(key_hex) = vault.get_or_create_db_key().await {
        let needs_resync = db
            .lock()
            .ok()
            .and_then(|d| d.get_kv(WA_APPSTATE_RESYNC_KV).ok().flatten())
            .as_deref()
            != Some("1");

        let wa_path_c = wa_db_path.clone();
        let key_c = key_hex.clone();
        let (resync_result, lid_mappings, own_identity) = tokio::task::spawn_blocking(move || {
            let _ = migrate_sqlite_to_sqlcipher_if_plaintext(&wa_path_c, &key_c);
            let resync = if needs_resync {
                Some(reset_wa_appstate_for_archive_sync(&wa_path_c, &key_c))
            } else {
                None
            };
            let lids = read_wa_lid_mappings(&wa_path_c, &key_c);
            let own = read_wa_own_identity(&wa_path_c, &key_c);
            (resync, lids, own)
        })
        .await
        .unwrap_or((None, Vec::new(), (None, None)));

        if let Some(res) = resync_result {
            match res {
                Ok(true) => {
                    eprintln!(
                        "[omafind-d] Reset WhatsApp AppState cursors for full archive/contact resync."
                    );
                    if let Ok(d) = db.lock() {
                        let _ = d.delete_kv_prefix("wa_backfill_done:");
                        let _ = d.delete_kv_prefix("wa_backfill_v2_done:");
                        let _ = d.set_kv(WA_APPSTATE_RESYNC_KV, "1");
                    }
                }
                Ok(false) => {
                    if let Ok(d) = db.lock() {
                        let _ = d.set_kv(WA_APPSTATE_RESYNC_KV, "1");
                    }
                }
                Err(err) => eprintln!("[omafind-d] WhatsApp AppState reset warning: {err}"),
            }
        }

        let mut alias_pairs: Vec<(String, String)> = Vec::new();
        for (lid, pn) in lid_mappings {
            let lid_jid = strip_ad_suffix(&format!("{lid}@lid"));
            let pn_jid = strip_ad_suffix(&format!("{pn}@s.whatsapp.net"));
            initial_cache.record_alias(&lid_jid, &pn_jid);
            alias_pairs.push((lid_jid, pn_jid));
        }

        let (own_lid, own_pn) = own_identity;
        initial_cache.record_self_jids(own_lid.as_deref(), own_pn.as_deref());
        if let (Some(l), Some(p)) = (own_lid.as_deref(), own_pn.as_deref()) {
            alias_pairs.push((strip_ad_suffix(l), strip_ad_suffix(p)));
        }

        // Unify any previously split `@lid` / `@s.whatsapp.net` threads & label self-chat `Me (Self)`.
        let mut merged_rows = 0usize;
        let mut relabeled_self = 0usize;
        if let Ok(mut d) = db.lock() {
            for (lid_jid, pn_jid) in &alias_pairs {
                if let Ok(n) = d.merge_connector_thread_alias(
                    "whatsapp",
                    &format!("wa:{lid_jid}"),
                    &format!("wa:{pn_jid}"),
                ) {
                    merged_rows += n;
                }
            }
            for self_jid in own_lid.iter().chain(own_pn.iter()) {
                let canon = initial_cache.canonical_jid(self_jid);
                if let Ok(n) = d.update_connector_thread_label(
                    "whatsapp",
                    &format!("wa:{canon}"),
                    SELF_CHAT_LABEL,
                ) {
                    relabeled_self += n;
                }
            }
        }
        if merged_rows > 0 || relabeled_self > 0 {
            eprintln!(
                "[omafind-d] Unified WhatsApp aliases ({merged_rows} split row(s) merged, {relabeled_self} self-chat row(s) labeled '{SELF_CHAT_LABEL}')."
            );
            if let Some(cb) = &on_change {
                cb("whatsapp_metadata");
            }
        }
    }

    if let Ok(d) = db.lock() {
        if let Ok(threads) = d.load_connector_archived_threads("whatsapp") {
            for (tid, arch) in threads {
                let jid = tid.strip_prefix("wa:").unwrap_or(&tid);
                initial_cache.record_archived(jid, arch);
            }
        }
        // Preload previously resolved chat names from `IndexDb` so post-restart messages never
        // regress to raw numeric LIDs before fresh push-name / group metadata events arrive.
        if let Ok(labels) = d.load_connector_thread_labels("whatsapp") {
            for (tid, label) in labels {
                let jid = tid.strip_prefix("wa:").unwrap_or(&tid);
                let trimmed = label.trim();
                let is_raw_numeric = !trimmed.is_empty()
                    && trimmed.chars().all(|c| c.is_ascii_digit() || c == '+' || c == '@');
                if !trimmed.is_empty() && !is_raw_numeric && trimmed != jid {
                    initial_cache.record_chat(jid, trimmed);
                }
            }
        }
    }

    let ctx = Arc::new(IngestContext {
        cfg,
        db,
        names: Arc::new(RwLock::new(initial_cache)),
        ingested_count: Arc::new(AtomicUsize::new(0)),
        activity: Arc::new(Notify::new()),
        wa_sender: wa_sender.clone(),
        on_change,
        on_self_command,
    });
    let mut backoff_secs = 5u64;

    loop {
        let store = match open_encrypted_wa_store(&wa_db_path, &vault).await {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[omafind-d] {err}");
                if let Some(ref h) = health {
                    h.set_error(format!("store error: {err}"));
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
                continue;
            }
        };

        let logged_out = Arc::new(AtomicBool::new(false));
        let logged_out_c = Arc::clone(&logged_out);
        let ctx_c = Arc::clone(&ctx);
        let ctx_backfill = Arc::clone(&ctx);
        let backfill_started = Arc::new(AtomicBool::new(false));
        let backfill_started_c = Arc::clone(&backfill_started);
        let backfill_task: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>> =
            Arc::new(Mutex::new(None));
        let backfill_task_on_conn = Arc::clone(&backfill_task);
        let backfill_task_on_ev = Arc::clone(&backfill_task);
        let backfill_started_ev = Arc::clone(&backfill_started);
        let sender_on_conn = wa_sender.clone();
        let sender_on_ev = wa_sender.clone();

        let session_closed = Arc::new(AtomicBool::new(false));
        let session_closed_conn = Arc::clone(&session_closed);
        let session_closed_ev = Arc::clone(&session_closed);
        let connected_at: Arc<Mutex<Option<std::time::Instant>>> = Arc::new(Mutex::new(None));
        let connected_at_ev = Arc::clone(&connected_at);
        let health_conn = health.clone();
        let health_ev = health.clone();

        let http_client = whatsapp_rust::http::UreqHttpClient::new()
            .with_max_body_bytes(super::MAX_WA_MEDIA_DOWNLOAD_BYTES + 65_536);

        let bot_res = Bot::builder()
            .with_backend(store)
            .with_http_client(http_client)
            .with_event_delivery(whatsapp_rust::bot::EventDelivery::Ordered { capacity: 256 })
            .with_device_props(full_history_device_props())
            .on_connected(move |client| {
                let ctx_b = Arc::clone(&ctx_backfill);
                let started = Arc::clone(&backfill_started_c);
                let sender_c = sender_on_conn.clone();
                let task_slot = Arc::clone(&backfill_task_on_conn);
                let closed = Arc::clone(&session_closed_conn);
                let h_conn = health_conn.clone();
                async move {
                    if closed.load(Ordering::SeqCst) {
                        return;
                    }
                    if let Some(ref h) = h_conn {
                        h.set_ok();
                    }
                    sender_c.set_client(Some(Arc::clone(&client))).await;
                    if !started.swap(true, Ordering::SeqCst) {
                        if let Ok(mut guard) = task_slot.lock() {
                            if closed.load(Ordering::SeqCst) {
                                return;
                            }
                            let jh = tokio::spawn(run_wa_metadata_and_history_backfill(client, ctx_b));
                            if let Some(prev) = guard.replace(jh) {
                                prev.abort();
                            }
                        }
                    }
                }
            })
            .on_event_for(INGEST_EVENT_KINDS, move |event, client| {
                let ctx_inner = Arc::clone(&ctx_c);
                let lo_inner = Arc::clone(&logged_out_c);
                let sender_ev = sender_on_ev.clone();
                let closed = Arc::clone(&session_closed_ev);
                let conn_at = Arc::clone(&connected_at_ev);
                let h_ev = health_ev.clone();
                let bf_task = Arc::clone(&backfill_task_on_ev);
                let bf_started = Arc::clone(&backfill_started_ev);
                async move {
                    if matches!(
                        &*event,
                        whatsapp_rust::types::events::Event::LoggedOut(_)
                    ) {
                        sender_ev.set_client(None).await;
                        if let Ok(mut g) = conn_at.lock() {
                            *g = None;
                        }
                        if let Ok(mut g) = bf_task.lock() {
                            if let Some(jh) = g.take() {
                                jh.abort();
                            }
                        }
                        bf_started.store(false, Ordering::SeqCst);
                        if let Some(ref h) = h_ev {
                            h.set_error("logged out (re-pair via omafind auth add-whatsapp)");
                        }
                    } else if matches!(
                        &*event,
                        whatsapp_rust::types::events::Event::Disconnected(_)
                    ) {
                        sender_ev.set_client(None).await;
                        if let Ok(mut g) = conn_at.lock() {
                            *g = None;
                        }
                        if let Ok(mut g) = bf_task.lock() {
                            if let Some(jh) = g.take() {
                                jh.abort();
                            }
                        }
                        bf_started.store(false, Ordering::SeqCst);
                        if let Some(ref h) = h_ev {
                            h.set_error("disconnected — reconnecting");
                        }
                    } else if matches!(
                        &*event,
                        whatsapp_rust::types::events::Event::Connected(_)
                    ) && !closed.load(Ordering::SeqCst)
                    {
                        if let Ok(mut g) = conn_at.lock() {
                            g.get_or_insert_with(std::time::Instant::now);
                        }
                        if let Some(ref h) = h_ev {
                            h.set_ok();
                        }
                        sender_ev.set_client(Some(Arc::clone(&client))).await;
                    }
                    handle_wa_event(event, client, &ctx_inner, Some(lo_inner.as_ref())).await;
                }
            })
            .build()
            .await;

        let bot = match bot_res {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "[omafind-d] failed building WhatsApp listener ({err}); retrying in {backoff_secs}s..."
                );
                if let Some(ref h) = health {
                    h.set_error(format!("init failed: {err}"));
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
                continue;
            }
        };

        let mut handle = bot.spawn();
        let abort_backfill = || {
            session_closed.store(true, Ordering::SeqCst);
            if let Ok(mut guard) = backfill_task.lock() {
                if let Some(jh) = guard.take() {
                    jh.abort();
                }
            }
        };
        tokio::select! {
            _ = &mut handle => {
                abort_backfill();
                wa_sender.set_client(None).await;
                if logged_out.load(Ordering::SeqCst) {
                    if let Some(ref h) = health {
                        h.set_error("logged out (re-pair via omafind auth add-whatsapp)");
                    }
                    return;
                }
                if let Some(ref h) = health {
                    h.set_error("disconnected — reconnecting");
                }
                if connected_at
                    .lock()
                    .ok()
                    .and_then(|g| *g)
                    .is_some_and(|t| t.elapsed() >= Duration::from_secs(30))
                {
                    backoff_secs = 5;
                }
                eprintln!("[omafind-d] WhatsApp listener disconnected; reconnecting in {backoff_secs}s...");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
            }
            _ = &mut shutdown_rx => {
                wa_sender.set_client(None).await;
                abort_backfill();
                handle.shutdown().await;
                return;
            }
        }
    }
}
