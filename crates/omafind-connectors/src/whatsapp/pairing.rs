//! Interactive terminal QR / pair-code WhatsApp Multi-Device linking flow.

use super::cache::WaNameCache;
use super::events::{handle_wa_event, IngestContext, INGEST_EVENT_KINDS};
use super::store::{full_history_device_props, open_encrypted_wa_store};
use omafind_core::config::WhatsAppConnectorConfig;
use omafind_core::db::IndexDb;
use omafind_core::paths::ensure_secure_file;
use omafind_core::vault::SecretVault;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::Notify;
use whatsapp_rust::pair_code::PairCodeOptions;
use whatsapp_rust::prelude::Bot;

pub async fn pair_whatsapp_interactive(
    wa_db_path: &Path,
    phone_number: Option<String>,
    db: Option<Arc<Mutex<IndexDb>>>,
    cfg: &WhatsAppConnectorConfig,
) -> Result<usize, String> {
    let store = open_encrypted_wa_store(wa_db_path, &SecretVault::Keyring).await?;

    let connected = Arc::new(Notify::new());
    let connected_sig = Arc::clone(&connected);
    let activity = Arc::new(Notify::new());
    let ingested_count = Arc::new(AtomicUsize::new(0));

    let ctx_opt = db.map(|db_arc| {
        Arc::new(IngestContext {
            cfg: cfg.clone(),
            db: db_arc,
            names: Arc::new(RwLock::new(WaNameCache::default())),
            ingested_count: Arc::clone(&ingested_count),
            activity: Arc::clone(&activity),
            wa_sender: super::WaSender::new(),
            on_change: None,
            on_self_command: None,
        })
    });

    let mut builder = Bot::builder()
        .with_backend(store)
        .with_device_props(full_history_device_props())
        .on_qr_code(|code, timeout| async move {
            println!(
                "\nScan this QR code in WhatsApp -> Linked Devices -> Link a Device (valid {}s):\n",
                timeout.as_secs()
            );
            if let Err(err) = qr2term::print_qr(&code) {
                println!("QR payload: {code}\n(QR render fallback: {err})");
            }
        })
        .on_pair_code(|code, timeout| async move {
            println!(
                "\nWhatsApp Pair Code (valid {}s): >>> {code} <<<\nEnter in WhatsApp -> Linked Devices -> Link with phone number.\n",
                timeout.as_secs()
            );
        })
        .on_connected(move |_client| {
            let sig = Arc::clone(&connected_sig);
            async move {
                sig.notify_one();
            }
        });

    if let Some(ctx) = ctx_opt.as_ref().map(Arc::clone) {
        builder = builder.on_event_for(INGEST_EVENT_KINDS, move |event, client| {
            let ctx_c = Arc::clone(&ctx);
            async move {
                handle_wa_event(event, client, &ctx_c, None).await;
            }
        });
    }

    if let Some(phone) = phone_number.filter(|p| !p.trim().is_empty()) {
        builder = builder.with_pair_code(PairCodeOptions {
            phone_number: phone.trim().to_string(),
            ..Default::default()
        });
    }

    let bot = builder
        .build()
        .await
        .map_err(|e| format!("Failed starting WhatsApp pairing client: {e}"))?;

    let mut handle = bot.spawn();
    let res = tokio::select! {
        _ = connected.notified() => {
            if ctx_opt.is_some() {
                println!("\n[omafind] WhatsApp device linked! Collecting initial chat history batch...");
                let max_deadline = tokio::time::Instant::now() + Duration::from_secs(20);
                let mut idle_wait = Duration::from_secs(6);
                loop {
                    tokio::select! {
                        _ = activity.notified() => {
                            idle_wait = Duration::from_secs(4);
                        }
                        _ = tokio::time::sleep(idle_wait) => break,
                        _ = tokio::time::sleep_until(max_deadline) => break,
                        _ = &mut handle => break,
                    }
                    if tokio::time::Instant::now() >= max_deadline {
                        break;
                    }
                }
            } else {
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
            Ok(ingested_count.load(Ordering::Relaxed))
        }
        _ = tokio::time::sleep(Duration::from_secs(120)) => {
            Err("Timed out after 120s waiting for WhatsApp QR/pair-code link.".to_string())
        }
        _ = &mut handle => {
            Err("WhatsApp pairing client exited unexpectedly.".to_string())
        }
    };

    handle.shutdown().await;
    let _ = ensure_secure_file(wa_db_path);
    res
}
