//! `omafind-d`: Tokio Unix-socket knowledge daemon supervisor.

pub mod agy_planner;
pub mod approvals;
pub mod cli;
pub mod command_centre;
mod embedder;
pub mod indexer;
mod ipc;
mod mail_mirror;
mod memory_writer;
pub mod search;
pub mod state;
mod vision_captioner;
mod watcher;

pub use approvals::{APPROVAL_WAIT_SECS, DRAFT_TTL_SECS};
pub use indexer::{full_scan, full_scan_with_options};
pub use state::DaemonState;

use crate::command_centre::CommandCentre;
use omafind_connectors::email::idle::run_email_idle_listener;
use omafind_connectors::email::sync::refetch_truncated_html_emails_account;
use omafind_connectors::whatsapp::{
    run_whatsapp_listener, SelfCommandCallback, WhatsAppListenerOptions,
};
use omafind_connectors::ChangeCallback;
use omafind_core::config::OmafindConfig;
use omafind_core::db::IndexDb;
use omafind_core::paths::{ensure_secure_dir, whatsapp_db_path};
use omafind_core::vault::SecretVault;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::UnixListener;
use tokio::sync::oneshot;

pub async fn run_daemon(
    config: OmafindConfig,
    db_file: PathBuf,
    sock_file: PathBuf,
) -> Result<(), String> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;

    if let Some(parent) = db_file.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    let lock_path = db_file.with_extension("db.lock");
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(&lock_path)
        .map_err(|e| format!("Failed opening daemon lockfile {}: {e}", lock_path.display()))?;
    let lock_rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if lock_rc != 0 {
        return Err(format!(
            "Another omafind-d instance is already running (lock held on {}).",
            lock_path.display()
        ));
    }
    let _daemon_lock_guard = lock_file;

    const WAL_READER_POOL_SIZE: usize = 3;
    let (mut db, db_readers) = IndexDb::open_writer_and_readers(&db_file, WAL_READER_POOL_SIZE)?;
    if let Err(e) = db.ensure_contact_identities_populated() {
        eprintln!("[omafind-d] contact graph init warning: {e}");
    }

    let state = Arc::new(DaemonState::new_with_readers(
        config,
        db,
        db_readers,
        db_file,
        SecretVault::Keyring,
    )?);

    if let Some(parent) = sock_file.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    if sock_file.exists() {
        let _ = fs::remove_file(&sock_file);
    }

    let listener = UnixListener::bind(&sock_file)
        .map_err(|e| format!("Failed binding {}: {e}", sock_file.display()))?;
    let _ = fs::set_permissions(&sock_file, fs::Permissions::from_mode(0o600));

    // Reconcile any stale `running` remote `agy` sessions, interrupted protocol runs, and stuck
    // `sending` drafts left behind by an unclean daemon exit.
    if let Ok(db) = state.db.lock() {
        let _ = db.reconcile_stale_running_agy_sessions();
        let _ = db.recover_stale_running_protocols();
        let _ = db.recover_stale_sending_drafts();
    }

    // Pre-warm `IndexStats`, recent chat threads, landing `MailDigest(14, 3)`, and `OllamaHealth`
    // caches immediately in background (dropping `db_reader` between steps so interactive queries
    // never queue behind warm-up) so the very first client launch returns in <1ms.
    state.spawn_stats_refresh_if_needed();
    state.spawn_ai_cred_flags_refresh();
    let warm_state = Arc::clone(&state);
    tokio::task::spawn_blocking(move || {
        let gen_before = warm_state.recent_threads_gen();
        if let Ok(rows) = warm_state
            .db_reader
            .lock()
            .ok()
            .and_then(|db| db.list_chat_threads(10).ok())
            .ok_or(())
        {
            warm_state.store_recent_threads(gen_before, &rows);
        }
        // Pre-warm landing attention digest before vector cache warm-up so Frame 1 ATTENTION
        // arrives instantaneously without waiting on embedding blobs.
        let _ = warm_state.refresh_mail_digest_blocking(14, 3);
        if let Ok(db) = warm_state.db_reader.lock() {
            if let Err(e) = db.warm_read_caches() {
                eprintln!("[omafind-d] read cache warm-up warning: {e}");
            }
        }
    });
    let warm_ollama_state = Arc::clone(&state);
    tokio::spawn(async move {
        let health = embedder::ollama_health(&warm_ollama_state).await;
        if health.reachable && health.has_embed_model {
            embedder::spawn_embed_warmup(&warm_ollama_state);
        }
    });

    let init_state = Arc::clone(&state);
    let init_handle = tokio::task::spawn_blocking(move || match full_scan(&init_state) {
        Ok(summary) => {
            if summary.indexed > 0 || summary.removed > 0 {
                init_state.notify_update("files");
            }
        }
        Err(e) => eprintln!("[omafind-d] initial scan warning: {e}"),
    });

    let make_cb = |st: &Arc<DaemonState>| -> ChangeCallback {
        let notify_state = Arc::clone(st);
        Arc::new(move |kind| {
            notify_state.notify_update(kind);
            if matches!(kind, "email" | "whatsapp") {
                notify_state.spawn_mail_digest_refresh_if_needed(14, 3);
            }
        })
    };

    let mut email_listeners: Vec<(oneshot::Sender<()>, tokio::task::JoinHandle<()>)> = Vec::new();
    for acct in state.config.connectors.enabled_email_accounts() {
        let (email_tx, email_rx) = oneshot::channel::<()>();
        let email_cfg = acct.clone();
        let email_vault = state.vault.clone();
        let email_db = Arc::clone(&state.db);
        let email_lock = state.email_sync_lock_for(&email_cfg.account_name);
        let email_health = state.email_health_for(&email_cfg.account_name);
        let email_activity = state.interactive_activity_handle();
        let cb = make_cb(&state);
        let handle = tokio::spawn(async move {
            run_email_idle_listener(
                email_cfg,
                email_vault,
                email_db,
                email_lock,
                email_rx,
                Some(cb),
                Some(email_health),
                Some(email_activity),
            )
            .await;
        });
        email_listeners.push((email_tx, handle));
    }

    // Mirror omafind email drafts / sent mail into IMAP Drafts & Sent for native mail apps.
    mail_mirror::spawn_mail_mirror(Arc::clone(&state));

    let repair_state = Arc::clone(&state);
    tokio::spawn(async move {
        let enabled: Vec<omafind_core::config::EmailConnectorConfig> = repair_state
            .config
            .connectors
            .enabled_email_accounts()
            .into_iter()
            .cloned()
            .collect();
        let mut refetched = 0usize;
        for acct in &enabled {
            let lock = repair_state.email_sync_lock_for(&acct.account_name);
            let _guard = lock.lock().await;
            if let Ok(Some(creds)) = repair_state
                .vault
                .load_email_credentials(&acct.account_name)
                .await
            {
                match refetch_truncated_html_emails_account(acct, &creds, &repair_state.db).await {
                    Ok(n) => refetched += n,
                    Err(e) => eprintln!(
                        "[omafind-d] truncated-HTML re-fetch warning ({}): {e}",
                        acct.account_name
                    ),
                }
            }
        }
        let st = Arc::clone(&repair_state);
        let locally_repaired = tokio::task::spawn_blocking(move || {
            let mut db = st.db.lock().map_err(|e| e.to_string())?;
            db.repair_raw_html_email_bodies()
        })
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or(0);
        if refetched > 0 || locally_repaired > 0 {
            eprintln!(
                "[omafind-d] repaired raw-HTML emails ({refetched} re-fetched uncut from IMAP, {locally_repaired} sanitized locally)"
            );
            repair_state.notify_update("email");
        }
    });

    let (emb_tx, emb_rx) = oneshot::channel::<()>();
    let emb_handle = embedder::spawn_background_embedder(Arc::clone(&state), emb_rx);

    // Asynchronously pre-warm the zero-PII fast `agy` planner session in the background
    // so the user's first planned query pays 0ms cold-start latency. Reload any persisted
    // account-model override from SQLCipher first so we warm the actual available model.
    {
        let warm_state = Arc::clone(&state);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            let st_ov = Arc::clone(&warm_state);
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(db) = st_ov.db_reader.lock() {
                    st_ov
                        .agy_planner
                        .load_persisted_overrides(&db, &st_ov.config.planner);
                }
            })
            .await;
            warm_state
                .agy_planner
                .prewarm_if_enabled(&warm_state.config.planner)
                .await;
        });
    }

    let (wa_tx, wa_rx) = oneshot::channel::<()>();
    let wa_handle = state.config.connectors.whatsapp.enabled.then(|| {
        let wa_cfg = state.config.connectors.whatsapp.clone();
        let wa_vault = state.vault.clone();
        let wa_db = whatsapp_db_path();
        let db_arc = Arc::clone(&state.db);
        let wa_sender = state.wa_sender.clone();
        let wa_health = state.whatsapp_health.clone();
        let cb = make_cb(&state);
        let cmd_state = Arc::clone(&state);
        let cmd_cb: SelfCommandCallback = Arc::new(move |env| {
            CommandCentre::ingest_envelope(&cmd_state, env);
        });
        tokio::spawn(async move {
            run_whatsapp_listener(WhatsAppListenerOptions {
                cfg: wa_cfg,
                vault: wa_vault,
                wa_db_path: wa_db,
                db: db_arc,
                wa_sender,
                shutdown_rx: wa_rx,
                on_change: Some(cb),
                on_self_command: Some(cmd_cb),
                health: Some(wa_health),
            })
            .await;
        })
    });

    let (watch_tx, watch_rx) = oneshot::channel::<()>();
    let (fs_watcher, watch_cancel, watch_handle) =
        watcher::start_fs_watcher(Arc::clone(&state), watch_rx);

    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;
    let mut idle_reaper = tokio::time::interval(Duration::from_secs(120));
    idle_reaper.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            ipc::handle_client(stream, st).await;
                        });
                    }
                    Err(e) => eprintln!("[omafind-d] accept error: {e}"),
                }
            }
            _ = idle_reaper.tick() => {
                let st = Arc::clone(&state);
                tokio::spawn(async move {
                    st.agy_planner.reap_if_idle(st.config.planner.idle_ttl_secs).await;
                });
            }
            _ = tokio::signal::ctrl_c() => break,
            _ = sigterm.recv() => break,
        }
    }

    // Signal EVERY worker & subsystem simultaneously so shutdown finishes well inside
    // systemd's `TimeoutStopSec` (never sequentially summing per-task timeouts).
    state.command_centre.gate.kill_all_jobs();
    let mut email_handles = Vec::with_capacity(email_listeners.len());
    for (tx, handle) in email_listeners {
        let _ = tx.send(());
        email_handles.push(handle);
    }
    let _ = emb_tx.send(());
    let _ = wa_tx.send(());
    let _ = watch_tx.send(());
    watch_cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    // Actively clear the shared watcher handle (dropping our Arc alone is a no-op while
    // `watcher_worker` still holds a clone); use `try_lock` so an in-progress dir walk never
    // blocks shutdown.
    if let Ok(mut guard) = fs_watcher.try_lock() {
        *guard = None;
    }

    let shutdown_budget = Duration::from_millis(1400);
    let agy_shutdown = tokio::time::timeout(shutdown_budget, state.agy_planner.shutdown());
    let mut join_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    join_handles.extend(email_handles);
    if let Some(h) = emb_handle {
        join_handles.push(h);
    }
    if let Some(h) = wa_handle {
        join_handles.push(h);
    }
    join_handles.push(watch_handle);
    join_handles.push(init_handle);

    let wait_all = async {
        for h in &mut join_handles {
            let _ = h.await;
        }
    };
    let _ = tokio::join!(
        agy_shutdown,
        tokio::time::timeout(shutdown_budget, wait_all)
    );
    // Abort any stragglers that did not exit inside the shutdown budget.
    for h in &join_handles {
        h.abort();
    }

    let _ = fs::remove_file(&sock_file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::config::RootConfig;
    use omafind_core::policy::Sensitivity;
    use tempfile::tempdir;

    #[test]
    fn full_scan_indexes_docs_and_skips_secrets() {
        let dir = tempdir().unwrap();
        let docs_dir = dir.path().join("Desktop");
        fs::create_dir_all(&docs_dir).unwrap();
        fs::create_dir_all(docs_dir.join(".ssh")).unwrap();
        fs::write(docs_dir.join(".ssh/id_rsa"), "secret-key").unwrap();
        fs::write(
            docs_dir.join("plan.md"),
            "# Roadmap\nBuild omafind daemon with SQLite FTS5.",
        )
        .unwrap();

        let mut cfg = OmafindConfig::default();
        cfg.indexer.roots = vec![RootConfig {
            path: docs_dir.to_string_lossy().into_owned(),
            sensitivity: Sensitivity::Workspace,
        }];
        let db_file = dir.path().join("index.db");
        let test_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let db = IndexDb::open_with_key(&db_file, Some(test_key)).unwrap();
        let state = DaemonState::new(cfg, db, db_file, SecretVault::in_memory()).unwrap();

        let summary = full_scan(&state).unwrap();
        assert_eq!(summary.indexed, 1);

        let hits = state
            .db
            .lock()
            .unwrap()
            .search_documents("SQLite", None, None, false, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].path.ends_with("plan.md"));
    }
}
