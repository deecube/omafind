//! Passive read-only WhatsApp Multi-Device background listener with exponential backoff reconnect.

use super::backfill::run_wa_metadata_and_history_backfill;
use super::cache::WaNameCache;
use super::events::{handle_wa_event, IngestContext, INGEST_EVENT_KINDS};
use super::store::{
    full_history_device_props, open_encrypted_wa_store, read_wa_lid_mappings,
    reset_wa_appstate_for_archive_sync,
};
use crate::ChangeCallback;
use omafind_core::config::WhatsAppConnectorConfig;
use omafind_core::db::{migrate_sqlite_to_sqlcipher_if_plaintext, IndexDb};
use omafind_core::vault::SecretVault;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use whatsapp_rust::prelude::Bot;

const WA_APPSTATE_RESYNC_KV: &str = "wa_appstate_resync_v2";

/// Runs a passive read-only WhatsApp Multi-Device listener inside `omafind-d`,
/// indexing HistorySync backfills, contact/group subjects, and live/offline messages.
pub async fn run_whatsapp_listener(
    cfg: WhatsAppConnectorConfig,
    vault: SecretVault,
    wa_db_path: PathBuf,
    db: Arc<Mutex<IndexDb>>,
    mut shutdown_rx: oneshot::Receiver<()>,
    on_change: Option<ChangeCallback>,
) {
    if !cfg.enabled || !wa_db_path.exists() {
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
        let (resync_result, lid_mappings) = tokio::task::spawn_blocking(move || {
            let _ = migrate_sqlite_to_sqlcipher_if_plaintext(&wa_path_c, &key_c);
            let resync = if needs_resync {
                Some(reset_wa_appstate_for_archive_sync(&wa_path_c, &key_c))
            } else {
                None
            };
            let lids = read_wa_lid_mappings(&wa_path_c, &key_c);
            (resync, lids)
        })
        .await
        .unwrap_or((None, Vec::new()));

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
        for (lid, pn) in lid_mappings {
            initial_cache.record_alias(&format!("{lid}@lid"), &format!("{pn}@s.whatsapp.net"));
        }
    }

    if let Ok(d) = db.lock() {
        if let Ok(threads) = d.load_connector_archived_threads("whatsapp") {
            for (tid, arch) in threads {
                let jid = tid.strip_prefix("wa:").unwrap_or(&tid);
                initial_cache.record_archived(jid, arch);
            }
        }
    }

    let ctx = Arc::new(IngestContext {
        cfg,
        db,
        names: Arc::new(RwLock::new(initial_cache)),
        ingested_count: Arc::new(AtomicUsize::new(0)),
        activity: Arc::new(Notify::new()),
        on_change,
    });
    let mut backoff_secs = 5u64;

    loop {
        let store = match open_encrypted_wa_store(&wa_db_path, &vault).await {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[omafind-d] {err}");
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

        let bot_res = Bot::builder()
            .with_backend(store)
            .with_device_props(full_history_device_props())
            .on_connected(move |client| {
                let ctx_b = Arc::clone(&ctx_backfill);
                let started = Arc::clone(&backfill_started_c);
                async move {
                    if !started.swap(true, Ordering::SeqCst) {
                        tokio::spawn(run_wa_metadata_and_history_backfill(client, ctx_b));
                    }
                }
            })
            .on_event_for(INGEST_EVENT_KINDS, move |event, client| {
                let ctx_inner = Arc::clone(&ctx_c);
                let lo_inner = Arc::clone(&logged_out_c);
                async move {
                    handle_wa_event(event, client, &ctx_inner, Some(lo_inner.as_ref())).await;
                }
            })
            .build()
            .await;

        let bot = match bot_res {
            Ok(b) => {
                backoff_secs = 5;
                b
            }
            Err(err) => {
                eprintln!(
                    "[omafind-d] failed building WhatsApp listener ({err}); retrying in {backoff_secs}s..."
                );
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
                continue;
            }
        };

        let mut handle = bot.spawn();
        tokio::select! {
            _ = &mut handle => {
                if logged_out.load(Ordering::SeqCst) {
                    return;
                }
                eprintln!("[omafind-d] WhatsApp listener disconnected; reconnecting in {backoff_secs}s...");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
            }
            _ = &mut shutdown_rx => {
                handle.shutdown().await;
                return;
            }
        }
    }
}
