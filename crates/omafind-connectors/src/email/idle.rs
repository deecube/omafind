//! RFC 2177 IMAP `IDLE` push listener with graceful periodic fallback.

use super::sync::sync_email_session_with_options;
use super::transport::{connect_imap_session, ImapSession};
use crate::{ChangeCallback, ConnectorHealthSlot};
use async_imap::extensions::idle::IdleResponse;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::IndexDb;
use omafind_core::vault::SecretVault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, Mutex as AsyncMutex};

/// Minimum cooldown between background historical backfill passes during IDLE keepalive so large
/// archives (e.g., 100k+ Gmail messages) catch up gently without saturating CPU or SQLite locks.
const BACKFILL_COOLDOWN: Duration = Duration::from_secs(900);
/// Quiet window (seconds) after an interactive user query/AI turn during which historical IMAP
/// backfill yields so SQLite and CPU stay dedicated to interactive synthesis.
const BACKFILL_INTERACTIVE_QUIET_SECS: u64 = 90;

fn is_interactive_quiet(activity_secs: Option<&Arc<AtomicU64>>, quiet_secs: u64) -> bool {
    let Some(slot) = activity_secs else {
        return true;
    };
    let last = slot.load(Ordering::Relaxed);
    if last == 0 {
        return true;
    }
    let now = omafind_core::util::unix_secs().max(0) as u64;
    now.saturating_sub(last) >= quiet_secs
}

async fn run_sync_pass(
    session: &mut ImapSession,
    cfg: &EmailConnectorConfig,
    db: &Mutex<IndexDb>,
    sync_lock: &AsyncMutex<()>,
    on_change: Option<&ChangeCallback>,
    label: &str,
    allow_backfill: bool,
) -> Result<(), String> {
    let _guard = sync_lock.lock().await;
    let summary = sync_email_session_with_options(session, cfg, db, allow_backfill).await?;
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
#[allow(clippy::too_many_arguments)]
pub async fn run_email_idle_listener(
    cfg: EmailConnectorConfig,
    vault: SecretVault,
    db: Arc<Mutex<IndexDb>>,
    sync_lock: Arc<AsyncMutex<()>>,
    mut shutdown_rx: oneshot::Receiver<()>,
    on_change: Option<ChangeCallback>,
    health: Option<ConnectorHealthSlot>,
    interactive_activity_secs: Option<Arc<AtomicU64>>,
) {
    if !cfg.enabled {
        return;
    }

    let set_ok = || {
        if let Some(ref h) = health {
            h.set_ok();
        }
    };
    let set_err = |msg: String| {
        if let Some(ref h) = health {
            h.set_error(msg);
        }
    };

    tokio::select! {
        _ = tokio::time::sleep(Duration::from_secs(3)) => {}
        _ = &mut shutdown_rx => return,
    }

    // Keep IDLE responsive to INBOX push while also re-syncing `Sent Messages` on the user's
    // configured interval (2–5 min) so replies sent from external mail clients clear awaiting-reply
    // promptly without waiting 15 minutes.
    let idle_keepalive = Duration::from_secs(cfg.sync_interval_secs.clamp(120, 300));
    let fallback_secs = cfg.sync_interval_secs.max(60);
    let mut backoff_secs = 5u64;
    let acct_label = if cfg.account_name.trim().is_empty() {
        cfg.email_address.as_str()
    } else {
        cfg.account_name.as_str()
    };
    let sync_label = format!("Email sync ({acct_label})");
    let push_label = format!("Email IDLE push ({acct_label})");

    let mut logged_idle_active = false;
    let mut last_backfill_at: Option<Instant> = None;
    loop {
        let creds = match vault.load_email_credentials(&cfg.account_name).await {
            Ok(Some(c)) => c,
            Ok(None) => {
                set_err("credentials missing (run omafind auth add-email)".into());
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(60)) => continue,
                    _ = &mut shutdown_rx => return,
                }
            }
            Err(err) => {
                eprintln!("[omafind-d] email vault notice: {err}");
                set_err(format!("vault error: {err}"));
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
            Ok(s) => s,
            Err(err) => {
                eprintln!("[omafind-d] email connect notice: {err}");
                set_err(format!("connect failed: {err}"));
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(120);
                continue;
            }
        };

        let session_started = std::time::Instant::now();
        let initial_backfill = is_interactive_quiet(
            interactive_activity_secs.as_ref(),
            BACKFILL_INTERACTIVE_QUIET_SECS,
        ) && last_backfill_at
            .map(|t| t.elapsed() >= BACKFILL_COOLDOWN)
            .unwrap_or(true);
        if let Err(err) = run_sync_pass(
            &mut session,
            &cfg,
            &db,
            &sync_lock,
            on_change.as_ref(),
            &sync_label,
            initial_backfill,
        )
        .await
        {
            eprintln!("[omafind-d] email sync notice: {err}");
            set_err(format!("sync failed: {err}"));
            let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                _ = &mut shutdown_rx => return,
            }
            backoff_secs = (backoff_secs * 2).min(120);
            continue;
        }
        if initial_backfill {
            last_backfill_at = Some(Instant::now());
        }
        set_ok();
        backoff_secs = 5;

        let mut had_error = false;
        loop {
            if !matches!(
                tokio::time::timeout(Duration::from_secs(20), session.select("INBOX")).await,
                Ok(Ok(_))
            ) {
                let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
                had_error = true;
                break;
            }
            let mut idle = session.idle();
            if !matches!(
                tokio::time::timeout(Duration::from_secs(15), idle.init()).await,
                Ok(Ok(_))
            ) {
                // Never call `idle.done()` if `idle.init()` failed or timed out — `async-imap`
                // panics if `self.id` was not initialized. Drop the handle cleanly instead.
                eprintln!(
                    "[omafind-d] IMAP IDLE unavailable; falling back to {fallback_secs}s sync interval."
                );
                drop(idle);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(fallback_secs)) => break,
                    _ = &mut shutdown_rx => return,
                }
            }
            if !logged_idle_active {
                eprintln!("[omafind-d] Email ({acct_label}) IMAP IDLE push active on INBOX (RFC 2177 pub/sub).");
                logged_idle_active = true;
            }

            // Drive the keepalive deadline externally via `tokio::time::sleep` because
            // `async-imap`'s internal `wait_with_timeout` resets on every `* OK Still here`,
            // which would otherwise starve `Sent Messages` sync indefinitely.
            let (wait_fut, stop_src) = idle.wait_with_timeout(idle_keepalive + Duration::from_secs(30));
            let idle_outcome = tokio::select! {
                res = wait_fut => {
                    drop(stop_src);
                    res
                }
                _ = tokio::time::sleep(idle_keepalive) => {
                    drop(stop_src);
                    Ok(IdleResponse::Timeout)
                }
                _ = &mut shutdown_rx => {
                    drop(stop_src);
                    return;
                }
            };

            session = match tokio::time::timeout(Duration::from_secs(15), idle.done()).await {
                Ok(Ok(s)) => s,
                _ => {
                    had_error = true;
                    break;
                }
            };

            match idle_outcome {
                Ok(IdleResponse::NewData(_)) => {
                    // Real-time push: incremental-only (<1s) so live emails never wait on history backfill.
                    if let Err(err) = run_sync_pass(
                        &mut session,
                        &cfg,
                        &db,
                        &sync_lock,
                        on_change.as_ref(),
                        &push_label,
                        false,
                    )
                    .await
                    {
                        eprintln!("[omafind-d] email IDLE sync notice: {err}");
                        set_err(format!("sync failed: {err}"));
                        let _ =
                            tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
                        had_error = true;
                        break;
                    }
                    set_ok();
                }
                Ok(IdleResponse::Timeout) => {
                    let do_backfill = is_interactive_quiet(
                        interactive_activity_secs.as_ref(),
                        BACKFILL_INTERACTIVE_QUIET_SECS,
                    ) && last_backfill_at
                        .map(|t| t.elapsed() >= BACKFILL_COOLDOWN)
                        .unwrap_or(true);
                    if let Err(err) = run_sync_pass(
                        &mut session,
                        &cfg,
                        &db,
                        &sync_lock,
                        on_change.as_ref(),
                        &push_label,
                        do_backfill,
                    )
                    .await
                    {
                        eprintln!("[omafind-d] email IDLE sync notice: {err}");
                        set_err(format!("sync failed: {err}"));
                        let _ =
                            tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
                        had_error = true;
                        break;
                    }
                    if do_backfill {
                        last_backfill_at = Some(Instant::now());
                    }
                    set_ok();
                }
                Ok(IdleResponse::ManualInterrupt) => {}
                Err(err) => {
                    eprintln!("[omafind-d] email IDLE connection notice: {err}");
                    set_err(format!("IDLE dropped: {err}"));
                    let _ = tokio::time::timeout(Duration::from_secs(5), session.logout()).await;
                    had_error = true;
                    break;
                }
            }
        }
        if had_error {
            if session_started.elapsed() >= Duration::from_secs(30) {
                backoff_secs = 5;
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                _ = &mut shutdown_rx => return,
            }
            backoff_secs = (backoff_secs * 2).min(120);
        }
    }
}
