//! Lock-minimal filesystem indexer: extracts PDFs, hashes, and chunks outside the SQLite mutex.

use crate::state::DaemonState;
use omafind_core::chunker::chunk_text;
use omafind_core::db::DocumentUpsert;
use omafind_core::extract::{
    extract_document_text_with_opts, is_image_file, is_supported_file,
};
use omafind_core::ipc::ReindexSummary;
use omafind_core::policy::PolicyMatcher;
use omafind_core::util::sha256_hex;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) enum IndexFileOutcome {
    Indexed,
    Skipped,
    Removed,
}

/// Indexes or removes a single file while holding `state.db` only for actual mutations
/// (reading unchanged signatures via `state.db_reader` or a preloaded signature map).
pub(crate) fn index_file(state: &DaemonState, path: &Path) -> Result<IndexFileOutcome, String> {
    index_file_with_sigs(state, path, None, true)
}

fn index_file_with_sigs(
    state: &DaemonState,
    path: &Path,
    preloaded_sigs: Option<&HashMap<String, (i64, String, String)>>,
    run_image_ocr: bool,
) -> Result<IndexFileOutcome, String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path_str = canon.to_string_lossy().into_owned();

    // Missing path (deleted/renamed file OR deleted/renamed directory): purge exact path + nested prefix!
    if !canon.exists() {
        let removed = state
            .db
            .lock()
            .map_err(|e| e.to_string())?
            .delete_documents_under_prefix(&path_str)?;
        return Ok(if removed > 0 {
            IndexFileOutcome::Removed
        } else {
            IndexFileOutcome::Skipped
        });
    }

    if state.policy.is_excluded(&canon) || !canon.is_file() || !is_supported_file(&canon) {
        let was_indexed = match preloaded_sigs {
            Some(map) => map.contains_key(&path_str),
            None => state
                .db_reader
                .lock()
                .ok()
                .and_then(|db| db.get_doc_signature(&path_str).ok().flatten())
                .is_some(),
        };
        if !was_indexed {
            return Ok(IndexFileOutcome::Skipped);
        }
        let removed = state
            .db
            .lock()
            .map_err(|e| e.to_string())?
            .delete_document(&path_str)?;
        return Ok(if removed > 0 {
            IndexFileOutcome::Removed
        } else {
            IndexFileOutcome::Skipped
        });
    }

    let meta = match fs::metadata(&canon) {
        Ok(m) => m,
        Err(_) => {
            let removed = state
                .db
                .lock()
                .map_err(|e| e.to_string())?
                .delete_documents_under_prefix(&path_str)?;
            return Ok(if removed > 0 {
                IndexFileOutcome::Removed
            } else {
                IndexFileOutcome::Skipped
            });
        }
    };

    let mtime_ns = meta.mtime().saturating_mul(1_000_000_000) + meta.mtime_nsec();
    let sensitivity = state.policy.sensitivity_for_canon(&canon);

    let prev_sig = match preloaded_sigs {
        Some(map) => map.get(&path_str).cloned(),
        None => state
            .db_reader
            .lock()
            .map_err(|e| e.to_string())?
            .get_doc_signature(&path_str)?,
    };

    if let Some((prev_mtime, _, ref prev_sens)) = prev_sig {
        if prev_mtime == mtime_ns && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    // Heavy work (file I/O, pdftotext, SHA-256, chunking) runs completely outside the DB lock.
    let Some(extracted) =
        extract_document_text_with_opts(&canon, state.config.indexer.max_file_size_mb, run_image_ocr)?
    else {
        state
            .db
            .lock()
            .map_err(|e| e.to_string())?
            .delete_document(&path_str)?;
        return Ok(IndexFileOutcome::Skipped);
    };

    let content_hash = sha256_hex(&extracted.text);
    if let Some((_, ref prev_hash, ref prev_sens)) = prev_sig {
        if prev_hash == &content_hash && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    let chunks = chunk_text(
        &extracted.text,
        state.config.indexer.chunk_chars,
        state.config.indexer.chunk_overlap,
    );

    let mut db = state.db.lock().map_err(|e| e.to_string())?;
    db.upsert_document(&DocumentUpsert {
        path: &path_str,
        source_type: extracted.source_type,
        sensitivity,
        title: &extracted.title,
        mtime_ns,
        size_bytes: meta.len() as i64,
        content_hash: &content_hash,
        chunks: &chunks,
    })?;

    Ok(IndexFileOutcome::Indexed)
}

pub(crate) fn walk_dir_collect(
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

const BULK_SCAN_INLINE_OCR_LIMIT: usize = 20;

pub fn full_scan(state: &DaemonState) -> Result<ReindexSummary, String> {
    static SCAN_MUTEX: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    let _scan_guard = SCAN_MUTEX
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let start = Instant::now();
    let mut candidates = Vec::new();
    for (root, _) in state.policy.resolved_roots() {
        if root.exists() {
            walk_dir_collect(root, &state.policy, &mut candidates, 0);
        }
    }

    let preloaded_sigs = state
        .db_reader
        .lock()
        .ok()
        .and_then(|db| db.get_all_doc_signatures().ok());

    // During bulk scans over large photo/archive directories (>20 new images), index header
    // dimensions + folder + filename keywords instantaneously (<1ms/file) instead of pegging CPU
    // with hundreds of `tesseract` runs; single-file saves/watcher events always run full OCR.
    let new_image_count = candidates
        .iter()
        .filter(|p| {
            is_image_file(p)
                && preloaded_sigs.as_ref().is_none_or(|sigs| {
                    let key = fs::canonicalize(p)
                        .unwrap_or_else(|_| p.to_path_buf())
                        .to_string_lossy()
                        .into_owned();
                    !sigs.contains_key(&key)
                })
        })
        .count();
    let run_bulk_image_ocr = new_image_count <= BULK_SCAN_INLINE_OCR_LIMIT;

    let mut live_paths = HashSet::with_capacity(candidates.len());
    let mut indexed = 0usize;
    let mut skipped = 0usize;
    let mut removed = 0usize;

    for path in candidates {
        let canon = fs::canonicalize(&path).unwrap_or(path);
        live_paths.insert(canon.to_string_lossy().into_owned());
        match index_file_with_sigs(state, &canon, preloaded_sigs.as_ref(), run_bulk_image_ocr) {
            Ok(IndexFileOutcome::Indexed) => indexed += 1,
            Ok(IndexFileOutcome::Skipped) => skipped += 1,
            Ok(IndexFileOutcome::Removed) => removed += 1,
            Err(_) => skipped += 1,
        }
    }

    removed += state
        .db
        .lock()
        .map_err(|e| e.to_string())?
        .prune_missing(&live_paths)?;

    Ok(ReindexSummary {
        indexed,
        skipped,
        removed,
        messages_cleaned: 0,
        duration_ms: start.elapsed().as_millis() as u64,
    })
}

pub fn full_scan_with_options(
    state: &DaemonState,
    include_messages: bool,
) -> Result<ReindexSummary, String> {
    let mut summary = full_scan(state)?;
    if include_messages {
        let mut db = state.db.lock().map_err(|e| e.to_string())?;
        summary.messages_cleaned = db.resanitize_messages()?;
    }
    Ok(summary)
}
