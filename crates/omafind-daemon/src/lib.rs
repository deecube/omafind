use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use omafind_core::chunker::chunk_text;
use omafind_core::config::{
    ensure_secure_dir, OmafindConfig, PolicyMatcher,
};
use omafind_core::db::IndexDb;
use omafind_core::extract::{extract_document_text, is_supported_file};
use omafind_core::ipc::{
    read_document_safe, verify_same_uid, DaemonRequest, DaemonResponse, ReindexSummary,
};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

pub struct DaemonState {
    pub config: OmafindConfig,
    pub policy: PolicyMatcher,
    pub db: Mutex<IndexDb>,
    pub db_file: PathBuf,
}

enum IndexFileOutcome {
    Indexed,
    Skipped,
    Removed,
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn index_file(
    db: &mut IndexDb,
    cfg: &OmafindConfig,
    policy: &PolicyMatcher,
    path: &Path,
) -> Result<IndexFileOutcome, String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path_str = canon.to_string_lossy().into_owned();

    if policy.is_excluded(&canon) || !canon.is_file() || !is_supported_file(&canon) {
        let removed = db.delete_document(&path_str)?;
        return Ok(if removed > 0 {
            IndexFileOutcome::Removed
        } else {
            IndexFileOutcome::Skipped
        });
    }

    let meta = match fs::metadata(&canon) {
        Ok(m) => m,
        Err(_) => {
            let removed = db.delete_document(&path_str)?;
            return Ok(if removed > 0 {
                IndexFileOutcome::Removed
            } else {
                IndexFileOutcome::Skipped
            });
        }
    };

    let mtime_ns = meta.mtime().saturating_mul(1_000_000_000) + meta.mtime_nsec();
    let sensitivity = policy.sensitivity_for_path(&canon);

    if let Some((prev_mtime, _prev_hash, prev_sens)) = db.get_doc_signature(&path_str)? {
        if prev_mtime == mtime_ns && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    let Some(extracted) = extract_document_text(&canon, cfg.indexer.max_file_size_mb)? else {
        db.delete_document(&path_str)?;
        return Ok(IndexFileOutcome::Skipped);
    };

    let content_hash = sha256_hex(&extracted.text);
    if let Some((_prev_mtime, prev_hash, prev_sens)) = db.get_doc_signature(&path_str)? {
        if prev_hash == content_hash && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    let chunks = chunk_text(
        &extracted.text,
        cfg.indexer.chunk_chars,
        cfg.indexer.chunk_overlap,
    );
    db.upsert_document(
        &path_str,
        extracted.source_type,
        sensitivity,
        &extracted.title,
        mtime_ns,
        meta.len() as i64,
        &content_hash,
        &chunks,
    )?;

    Ok(IndexFileOutcome::Indexed)
}

fn walk_dir_collect(
    dir: &Path,
    policy: &PolicyMatcher,
    out: &mut Vec<PathBuf>,
    depth: usize,
) {
    if depth > 24 || policy.is_excluded(dir) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        // Never follow directory symlinks to prevent symlink loops across home trees
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if policy.is_excluded(&path) {
            continue;
        }
        if ft.is_dir() {
            walk_dir_collect(&path, policy, out, depth + 1);
        } else if ft.is_file() && is_supported_file(&path) {
            out.push(path);
        }
    }
}

pub fn full_scan(state: &DaemonState) -> Result<ReindexSummary, String> {
    let start = Instant::now();
    let mut candidates = Vec::new();
    for (root, _) in state.policy.resolved_roots() {
        if root.exists() {
            walk_dir_collect(root, &state.policy, &mut candidates, 0);
        }
    }

    let mut live_paths = HashSet::with_capacity(candidates.len());
    let mut indexed = 0usize;
    let mut skipped = 0usize;
    let mut removed = 0usize;

    let mut db = state.db.lock().map_err(|e| e.to_string())?;
    for path in candidates {
        let canon = fs::canonicalize(&path).unwrap_or(path);
        live_paths.insert(canon.to_string_lossy().into_owned());
        match index_file(&mut db, &state.config, &state.policy, &canon) {
            Ok(IndexFileOutcome::Indexed) => indexed += 1,
            Ok(IndexFileOutcome::Skipped) => skipped += 1,
            Ok(IndexFileOutcome::Removed) => removed += 1,
            Err(_) => skipped += 1,
        }
    }

    removed += db.prune_missing(&live_paths)?;

    Ok(ReindexSummary {
        indexed,
        skipped,
        removed,
        duration_ms: start.elapsed().as_millis() as u64,
    })
}

async fn handle_client(stream: UnixStream, state: Arc<DaemonState>) {
    if !verify_same_uid(&stream) {
        return;
    }
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();

    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
        return;
    }

    let response = match serde_json::from_str::<DaemonRequest>(&line) {
        Ok(DaemonRequest::Ping) => DaemonResponse::Ok,
        Ok(DaemonRequest::Status) => {
            let roots = state
                .policy
                .resolved_roots()
                .iter()
                .map(|(p, s)| format!("{} ({})", p.display(), s.as_str()))
                .collect();
            match state.db.lock() {
                Ok(db) => match db.stats(Some(&state.db_file)) {
                    Ok(stats) => DaemonResponse::Status {
                        pid: std::process::id(),
                        stats,
                        roots,
                    },
                    Err(message) => DaemonResponse::Error { message },
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::Reindex) => {
            let st = Arc::clone(&state);
            match tokio::task::spawn_blocking(move || full_scan(&st)).await {
                Ok(Ok(summary)) => DaemonResponse::Reindexed(summary),
                Ok(Err(message)) => DaemonResponse::Error { message },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::SearchDocuments {
            query,
            path_prefix,
            file_types,
            allow_private,
            limit,
        }) => {
            let expanded_prefix = path_prefix
                .as_deref()
                .map(omafind_core::config::expand_home)
                .map(|p| {
                    fs::canonicalize(&p)
                        .unwrap_or(p)
                        .to_string_lossy()
                        .into_owned()
                });
            match state.db.lock() {
                Ok(db) => match db.search_documents(
                    &query,
                    expanded_prefix.as_deref(),
                    file_types.as_deref(),
                    allow_private,
                    limit,
                ) {
                    Ok(hits) => DaemonResponse::SearchResults { hits },
                    Err(message) => DaemonResponse::Error { message },
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::ReadDocument {
            path,
            start_line,
            max_chars,
            allow_private,
            wrap_untrusted,
        }) => {
            match read_document_safe(
                &state.policy,
                &path,
                start_line,
                max_chars,
                allow_private,
                wrap_untrusted,
                state.config.indexer.max_file_size_mb,
            ) {
                Ok(payload) => DaemonResponse::DocumentContent(payload),
                Err(message) => DaemonResponse::Error { message },
            }
        }
        Err(e) => DaemonResponse::Error {
            message: format!("Malformed IPC request: {e}"),
        },
    };

    if let Ok(mut encoded) = serde_json::to_string(&response) {
        encoded.push('\n');
        let _ = write_half.write_all(encoded.as_bytes()).await;
    }
}

pub async fn run_daemon(
    config: OmafindConfig,
    db_file: PathBuf,
    sock_file: PathBuf,
) -> Result<(), String> {
    let policy = PolicyMatcher::from_config(&config)?;
    let db = IndexDb::open(&db_file)?;
    let state = Arc::new(DaemonState {
        config,
        policy,
        db: Mutex::new(db),
        db_file,
    });

    if let Some(parent) = sock_file.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    if sock_file.exists() {
        let _ = fs::remove_file(&sock_file);
    }

    let listener =
        UnixListener::bind(&sock_file).map_err(|e| format!("Failed binding {}: {e}", sock_file.display()))?;
    let _ = fs::set_permissions(&sock_file, fs::Permissions::from_mode(0o600));

    // Initial background scan so IPC responds immediately on daemon start
    let init_state = Arc::clone(&state);
    tokio::task::spawn_blocking(move || {
        if let Err(e) = full_scan(&init_state) {
            eprintln!("[omafind-d] initial scan warning: {e}");
        }
    });

    // Incremental kernel inotify watcher with debounced processing
    let (fs_tx, mut fs_rx) = mpsc::unbounded_channel::<PathBuf>();
    let mut watcher: Option<RecommendedWatcher> = notify::recommended_watcher(move |res: Result<Event, _>| {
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

    let watch_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut pending: HashSet<PathBuf> = HashSet::new();
        loop {
            let maybe_path = fs_rx.recv().await;
            let Some(p) = maybe_path else { break };
            pending.insert(p);

            // Coalesce bursty editor writes for 350ms before reindexing
            tokio::time::sleep(Duration::from_millis(350)).await;
            while let Ok(more) = fs_rx.try_recv() {
                pending.insert(more);
            }

            let batch: Vec<PathBuf> = pending.drain().collect();
            let st = Arc::clone(&watch_state);
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = st.db.lock() {
                    for path in batch {
                        let _ = index_file(&mut db, &st.config, &st.policy, &path);
                    }
                }
            })
            .await;
        }
    });

    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;

    loop {
        tokio::select! {
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            handle_client(stream, st).await;
                        });
                    }
                    Err(e) => {
                        eprintln!("[omafind-d] accept error: {e}");
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                break;
            }
            _ = sigterm.recv() => {
                break;
            }
        }
    }

    drop(watcher);
    let _ = fs::remove_file(&sock_file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::config::RootConfig;
    use tempfile::tempdir;

    #[test]
    fn full_scan_indexes_docs_and_skips_secrets() {
        let dir = tempdir().unwrap();
        let docs_dir = dir.path().join("Desktop");
        fs::create_dir_all(&docs_dir).unwrap();
        fs::create_dir_all(docs_dir.join(".ssh")).unwrap();
        fs::write(docs_dir.join(".ssh/id_rsa"), "secret-key").unwrap();
        fs::write(docs_dir.join("plan.md"), "# Roadmap\nBuild omafind daemon with SQLite FTS5.").unwrap();

        let mut cfg = OmafindConfig::default();
        cfg.indexer.roots = vec![RootConfig {
            path: docs_dir.to_string_lossy().into_owned(),
            sensitivity: omafind_core::config::Sensitivity::Workspace,
        }];
        let policy = PolicyMatcher::from_config(&cfg).unwrap();
        let db_file = dir.path().join("index.db");
        let db = IndexDb::open(&db_file).unwrap();

        let state = DaemonState {
            config: cfg,
            policy,
            db: Mutex::new(db),
            db_file,
        };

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
