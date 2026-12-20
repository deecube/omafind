//! Kernel `inotify` filesystem watcher with debounced batch re-indexing and clean shutdown.

use crate::indexer::{index_file, walk_dir_collect, IndexFileOutcome};
use crate::state::DaemonState;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use omafind_core::extract::is_supported_file;
use omafind_core::policy::PolicyMatcher;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

fn register_non_excluded_dirs(
    watcher: &mut RecommendedWatcher,
    dir: &Path,
    policy: &PolicyMatcher,
    cancel: &AtomicBool,
    depth: usize,
) {
    if cancel.load(Ordering::Relaxed) || depth > 24 || policy.is_excluded(dir) {
        return;
    }
    let _ = watcher.watch(dir, RecursiveMode::NonRecursive);
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let sub = entry.path();
        if !policy.is_excluded(&sub) {
            register_non_excluded_dirs(watcher, &sub, policy, cancel, depth + 1);
        }
    }
}

pub(crate) fn start_fs_watcher(
    state: Arc<DaemonState>,
    mut shutdown_rx: oneshot::Receiver<()>,
) -> (
    Arc<Mutex<Option<RecommendedWatcher>>>,
    Arc<AtomicBool>,
    JoinHandle<()>,
) {
    let (fs_tx, mut fs_rx) = mpsc::unbounded_channel::<PathBuf>();
    let policy_cb = state.policy.clone();
    let watcher: Option<RecommendedWatcher> =
        notify::recommended_watcher(move |res: Result<Event, _>| {
            if let Ok(ev) = res {
                let is_remove = matches!(ev.kind, EventKind::Remove(_));
                match ev.kind {
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_) => {
                        for p in ev.paths {
                            if policy_cb.is_excluded(&p) {
                                continue;
                            }
                            // Forward removes, directories (moves/renames), and supported files;
                            // drop build/temp noise (`.swp`, `4913`, `.rmeta`, `.o`) at the source.
                            if is_remove || is_supported_file(&p) || p.is_dir() || !p.exists() {
                                let _ = fs_tx.send(p);
                            }
                        }
                    }
                    _ => {}
                }
            }
        })
        .ok();

    let watcher_arc = Arc::new(Mutex::new(watcher));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let watcher_init = Arc::clone(&watcher_arc);
    let cancel_init = Arc::clone(&cancel_flag);
    let init_state = Arc::clone(&state);
    // Register kernel inotify watches asynchronously on the blocking pool so `omafind-d` enters
    // its IPC accept + SIGTERM loop immediately instead of stalling startup on large project trees.
    tokio::task::spawn_blocking(move || {
        for (root, _) in init_state.policy.resolved_roots() {
            if cancel_init.load(Ordering::Relaxed) {
                break;
            }
            if root.exists() {
                if let Ok(mut guard) = watcher_init.lock() {
                    if let Some(ref mut w) = *guard {
                        register_non_excluded_dirs(w, root, &init_state.policy, &cancel_init, 0);
                    }
                }
            }
        }
    });
    let watcher_worker = Arc::clone(&watcher_arc);
    let cancel_worker = Arc::clone(&cancel_flag);

    let handle = tokio::spawn(async move {
        let mut pending: HashSet<PathBuf> = HashSet::new();
        loop {
            let first = tokio::select! {
                p = fs_rx.recv() => match p {
                    Some(path) => path,
                    None => break,
                },
                _ = &mut shutdown_rx => break,
            };
            pending.insert(first);

            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(350)) => {}
                _ = &mut shutdown_rx => break,
            }
            while let Ok(more) = fs_rx.try_recv() {
                pending.insert(more);
            }

            let batch: Vec<PathBuf> = pending.drain().collect();
            let st = Arc::clone(&state);
            let w_arc = Arc::clone(&watcher_worker);
            let c_flag = Arc::clone(&cancel_worker);
            let changed_fs = tokio::task::spawn_blocking(move || {
                let mut any_changed = false;
                for path in batch {
                    if c_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    if path.is_dir() && !st.policy.is_excluded(&path) {
                        if let Ok(mut guard) = w_arc.lock() {
                            if let Some(ref mut w) = *guard {
                                register_non_excluded_dirs(w, &path, &st.policy, &c_flag, 0);
                            }
                        }
                        let mut nested = Vec::new();
                        walk_dir_collect(&path, &st.policy, &mut nested, 0);
                        for child in nested {
                            if matches!(
                                index_file(&st, &child),
                                Ok(IndexFileOutcome::Indexed | IndexFileOutcome::Removed)
                            ) {
                                any_changed = true;
                            }
                        }
                    } else if matches!(
                        index_file(&st, &path),
                        Ok(IndexFileOutcome::Indexed | IndexFileOutcome::Removed)
                    ) {
                        any_changed = true;
                    }
                }
                any_changed
            })
            .await
            .unwrap_or(false);

            if changed_fs {
                state.notify_update("files");
            }
        }
    });

    (watcher_arc, cancel_flag, handle)
}
