//! RFC 2177 IMAP `IDLE` push listener with graceful periodic fallback.

use super::sync::sync_email_session;
use super::transport::{connect_imap_session, ImapSession};
use crate::ChangeCallback;
use async_imap::extensions::idle::IdleResponse;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::IndexDb;
use omafind_core::vault::SecretVault;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{oneshot, Mutex as AsyncMutex};

async fn run_sync_pass(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
    sync_lock: &AsyncMutex<()>,
    on_change: Option<&ChangeCallback>,
    label: &str,
) -> Result<(), String> {
    let _guard = sync_lock.lock().await;
    let summary = sync_email_session(session, cfg, db).await?;
    if summary.messages_upserted > 0 {
        eprintln!(
            "[omafind-d] {label} indexed {} message(s) across {} folder(s) ({}ms).",
            summary.messages_upserted, summary.folders_synced, summary.duration_ms
        );
        if let Some(cb) = on_change {
            cb("email");
        }
    }
    Ok(())
}

/// Runs a persistent RFC 2177 IMAP `IDLE` push listener on `INBOX` so new emails index immediately
/// without polling, falling back cleanly to `sync_interval_secs` if `IDLE` is unavailable.
pub async fn run_email_idle_listener(
    cfg: EmailConnectorConfig,
    vault: SecretVault,
    db: Arc<Mutex<IndexDb>>,
    sync_lock: Arc<AsyncMutex<()>>,
    mut shutdown_rx: oneshot::Receiver<()>,
    on_change: Option<ChangeCallback>,
) {
    if !cfg.enabled {
        return;
    }

    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs(3)) => {}
        _ = &mut shutdown_rx => return,
    }

    let idle_keepalive = Duration::from_secs(15 * 60);
    let fallback_secs = cfg.sync_interval_secs.max(60);
    let mut backoff_secs = 5u64;
    let mut logged_idle_active = false;

    loop {
        let creds = match vault.load_email_credentials(&cfg.account_name).await {
            Ok(Some(c)) => c,
            Ok(None) => {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(60)) => continue,
                    _ = &mut shutdown_rx => return,
                }
            }
            Err(err) => {
                eprintln!("[omafind-d] email vault notice: {err}");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(30)) => continue,
                    _ = &mut shutdown_rx => return,
                }
            }
        };

        let mut session = match connect_imap_session(
            &cfg.imap_host,
            cfg.imap_port,
            cfg.imap_username(),
            &creds.imap_password,
        )
        .await
        {
            Ok(s) => {
                backoff_secs = 5;
                s
            }
            Err(err) => {
                eprintln!("[omafind-d] email connect notice: {err}");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(120);
                continue;
            }
        };

        if let Err(err) = run_sync_pass(
            &mut session,
            &cfg,
            &db,
            &sync_lock,
            on_change.as_ref(),
            "Email sync",
        )
        .await
        {
            eprintln!("[omafind-d] email sync notice: {err}");
            let _ = session.logout().await;
            continue;
        }

        loop {
            if session.select("INBOX").await.is_err() {
                let _ = session.logout().await;
                break;
            }
            let mut idle = session.idle();
            if idle.init().await.is_err() {
                eprintln!(
                    "[omafind-d] IMAP IDLE unavailable; falling back to {fallback_secs}s sync interval."
                );
                if let Ok(mut s) = idle.done().await {
                    let _ = s.logout().await;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(fallback_secs)) => break,
                    _ = &mut shutdown_rx => return,
                }
            }
            if !logged_idle_active {
                eprintln!("[omafind-d] Email IMAP IDLE push active on INBOX (RFC 2177 pub/sub).");
                logged_idle_active = true;
            }

            let (wait_fut, stop_src) = idle.wait_with_timeout(idle_keepalive);
            let idle_outcome = tokio::select! {
                res = wait_fut => {
                    drop(stop_src);
                    res
                }
                _ = &mut shutdown_rx => {
                    drop(stop_src);
                    return;
                }
            };

            session = match idle.done().await {
                Ok(s) => s,
                Err(_) => break,
            };

            match idle_outcome {
                Ok(IdleResponse::NewData(_)) | Ok(IdleResponse::Timeout) => {
                    if let Err(err) = run_sync_pass(
                        &mut session,
                        &cfg,
                        &db,
                        &sync_lock,
                        on_change.as_ref(),
                        "Email IDLE push",
                    )
                    .await
                    {
                        eprintln!("[omafind-d] email IDLE sync notice: {err}");
                        let _ = session.logout().await;
                        break;
                    }
                }
                Ok(IdleResponse::ManualInterrupt) => {}
                Err(err) => {
                    eprintln!("[omafind-d] email IDLE connection notice: {err}");
                    let _ = session.logout().await;
                    break;
                }
            }
        }
    }
}
