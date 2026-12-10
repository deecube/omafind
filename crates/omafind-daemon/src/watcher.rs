//! Kernel `inotify` filesystem watcher with debounced batch re-indexing and clean shutdown.

use crate::indexer::{index_file, IndexFileOutcome};
use crate::state::DaemonState;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

pub(crate) fn start_fs_watcher(
    state: Arc<DaemonState>,
    mut shutdown_rx: oneshot::Receiver<()>,
) -> (Option<RecommendedWatcher>, JoinHandle<()>) {
    let (fs_tx, mut fs_rx) = mpsc::unbounded_channel::<PathBuf>();
    let mut watcher: Option<RecommendedWatcher> =
        notify::recommended_watcher(move |res: Result<Event, _>| {
            if let Ok(ev) = res {
                match ev.kind {
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_) => {
                        for p in ev.paths {
                            let _ = fs_tx.send(p);
                        }
                    }
                    _ => {}
                }
            }
        })
        .ok();

    if let Some(ref mut w) = watcher {
        for (root, _) in state.policy.resolved_roots() {
            if root.exists() {
                let _ = w.watch(root, RecursiveMode::Recursive);
            }
        }
    }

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
            let changed_fs = tokio::task::spawn_blocking(move || {
                let mut any_changed = false;
                for path in batch {
                    if matches!(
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

    (watcher, handle)
}
