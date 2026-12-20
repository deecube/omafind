//! In-memory int8-quantized flat vector index over embedded document chunks and messages.
//!
//! Replaces per-query SQLCipher blob scans (decrypt + JOIN + sort + copy of thousands of 3 KiB
//! embeddings) with a cache-resident, auto-vectorized int8 dot-product scan. Embeddings are
//! L2-normalized, so symmetric scalar quantization to `[-127, 127]` keeps cosine error around
//! 1e-3 while using a quarter of the memory of `f32`.
//!
//! Freshness is exact for the embedded set: whenever the database changed (`data_version` or this
//! connection's own writes), the index diffs the embedded row ids — an index-only scan over the
//! `embedding IS NOT NULL` partial indexes — fetching only new vectors and dropping deleted ones.
//! Row metadata (sensitivity, archive flag) is fully refreshed every [`FULL_REFRESH_AFTER`];
//! callers re-validate privacy filters on hydrated winners, so stale metadata can never surface
//! a row the caller is not allowed to see.

use rusqlite::{Connection, Row};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const FULL_REFRESH_AFTER: Duration = Duration::from_secs(600);
const QSCALE: f32 = 127.0;
/// Upper bound on cached vectors per kind (~92 MiB of int8 at 768 dims).
const MAX_VECTORS: usize = 120_000;

/// Metadata needed to apply document search filters without touching SQL.
#[derive(Clone)]
pub(crate) struct DocVecMeta {
    pub chunk_id: i64,
    pub path: String,
    pub source_type: String,
    pub private: bool,
}

/// Metadata needed to apply message search filters without touching SQL.
#[derive(Clone)]
pub(crate) struct MsgVecMeta {
    pub id: String,
    pub thread_id: String,
    pub connector: String,
    pub sent_at: i64,
    pub archived: bool,
    pub private: bool,
}

pub(crate) struct FlatIndex<M> {
    keys: Vec<i64>,
    meta: Vec<M>,
    /// Per-vector symmetric int8 scale (`max_abs / 127.0`) so high-dimensional unit vectors
    /// (where components are ~0.03..0.15) use the full `[-127, 127]` dynamic range.
    scales: Vec<f32>,
    vecs: Vec<i8>,
    dim: usize,
    /// Keys encountered with empty or mismatched-dimension blobs so incremental sync does not
    /// re-query and rebuild the index on every subsequent search.
    skipped_keys: HashSet<i64>,
    /// Lightweight SQL metadata fingerprint (counts of archived/private/id-len/sent_at) to detect
    /// in-place metadata edits or SQLite rowid reuse without scanning blobs.
    meta_sig: (i64, i64, i64, i64),
}

impl<M> FlatIndex<M> {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            meta: Vec::new(),
            scales: Vec::new(),
            vecs: Vec::new(),
            dim: 0,
            skipped_keys: HashSet::new(),
            meta_sig: (0, 0, 0, 0),
        }
    }

    /// Appends one little-endian `f32` embedding blob; rows whose dimension differs from the
    /// first accepted row (e.g. a since-changed embed model) are tracked in `skipped_keys`.
    fn push_blob(&mut self, key: i64, meta: M, blob: &[u8]) {
        if blob.is_empty() || !blob.len().is_multiple_of(4) {
            self.skipped_keys.insert(key);
            return;
        }
        let dim = blob.len() / 4;
        if self.dim == 0 {
            self.dim = dim;
        } else if self.dim != dim {
            self.skipped_keys.insert(key);
            return;
        }
        let chunks = blob.as_chunks::<4>().0;
        let max_abs = chunks
            .iter()
            .map(|&raw| f32::from_le_bytes(raw).abs())
            .fold(0.0_f32, f32::max);
        let scale = if max_abs > 1e-12 {
            max_abs / QSCALE
        } else {
            1.0 / QSCALE
        };
        let inv_scale = 1.0 / scale;
        self.vecs.extend(
            chunks
                .iter()
                .map(|&raw| quantize_scaled(f32::from_le_bytes(raw), inv_scale)),
        );
        self.keys.push(key);
        self.meta.push(meta);
        self.scales.push(scale);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.meta.len()
    }

    /// Scores every entry accepted by `keep` against `query` and calls `visit` with its cosine.
    pub fn scan<'a>(
        &'a self,
        query: &[f32],
        mut keep: impl FnMut(&M) -> bool,
        mut visit: impl FnMut(&'a M, f32),
    ) {
        if self.dim == 0 || query.len() != self.dim {
            return;
        }
        let q_max = query.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        if q_max <= 1e-12 {
            return;
        }
        let q_scale = q_max / QSCALE;
        let q_inv = 1.0 / q_scale;
        let q: Vec<i8> = query.iter().map(|&x| quantize_scaled(x, q_inv)).collect();
        for ((meta, &scale), row) in self
            .meta
            .iter()
            .zip(&self.scales)
            .zip(self.vecs.chunks_exact(self.dim))
        {
            if keep(meta) {
                visit(meta, (dot_i8(&q, row) as f32) * (q_scale * scale));
            }
        }
    }
}

#[inline]
fn quantize_scaled(x: f32, inv_scale: f32) -> i8 {
    (x * inv_scale).round().clamp(-QSCALE, QSCALE) as i8
}

/// Int8 dot product written with 32 independent i32 lanes so LLVM emits packed SIMD
/// multiply-adds instead of a serial reduction.
#[inline]
pub(crate) fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    const LANES: usize = 32;
    let (a_chunks, a_rest) = a.as_chunks::<LANES>();
    let (b_chunks, b_rest) = b.as_chunks::<LANES>();
    let mut acc = [0i32; LANES];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            acc[i] += i32::from(x[i]) * i32::from(y[i]);
        }
    }
    let tail: i32 = a_rest
        .iter()
        .zip(b_rest)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum();
    acc.iter().sum::<i32>() + tail
}

/// SQL + row decoding for one embedded entity kind.
struct VecSource<M> {
    /// Index-only scan of newest embedded row keys up to `MAX_VECTORS`.
    keys_sql: &'static str,
    /// Full load (newest first up to `MAX_VECTORS`): `key, ...meta columns, embedding` (embedding last).
    all_sql: &'static str,
    /// Single-row load by key with the same column layout as `all_sql`.
    one_sql: &'static str,
    /// Lightweight metadata/mutation signature returning 4 `i64` aggregates.
    sig_sql: &'static str,
    decode: fn(&Row<'_>) -> rusqlite::Result<(i64, M)>,
}

const DOC_SOURCE: VecSource<DocVecMeta> = VecSource {
    keys_sql: "SELECT c.id FROM chunks c WHERE c.embedding IS NOT NULL ORDER BY c.id DESC LIMIT 120000",
    all_sql: "SELECT c.id, d.path, d.source_type, d.sensitivity, c.embedding
              FROM chunks c JOIN documents d ON d.id = c.doc_id
              WHERE c.embedding IS NOT NULL
              ORDER BY c.id DESC LIMIT 120000",
    one_sql: "SELECT c.id, d.path, d.source_type, d.sensitivity, c.embedding
              FROM chunks c JOIN documents d ON d.id = c.doc_id
              WHERE c.id = ?1 AND c.embedding IS NOT NULL",
    sig_sql: "SELECT COUNT(*),
                     COALESCE(SUM(CASE WHEN d.sensitivity = 'private_local' THEN 1 ELSE 0 END), 0),
                     COALESCE(SUM(LENGTH(d.path)), 0),
                     COALESCE(SUM(LENGTH(c.embedding)), 0)
              FROM chunks c JOIN documents d ON d.id = c.doc_id
              WHERE c.embedding IS NOT NULL",
    decode: |row| {
        let id: i64 = row.get(0)?;
        Ok((
            id,
            DocVecMeta {
                chunk_id: id,
                path: row.get(1)?,
                source_type: row.get(2)?,
                private: row.get::<_, String>(3)? == "private_local",
            },
        ))
    },
};

const MSG_SOURCE: VecSource<MsgVecMeta> = VecSource {
    keys_sql: "SELECT m.rowid FROM messages m WHERE m.embedding IS NOT NULL ORDER BY m.sent_at DESC, m.rowid DESC LIMIT 120000",
    all_sql: "SELECT m.rowid, m.id, m.thread_id, m.connector, m.sent_at, m.archived, m.sensitivity, m.embedding
              FROM messages m WHERE m.embedding IS NOT NULL
              ORDER BY m.sent_at DESC, m.rowid DESC LIMIT 120000",
    one_sql: "SELECT m.rowid, m.id, m.thread_id, m.connector, m.sent_at, m.archived, m.sensitivity, m.embedding
              FROM messages m WHERE m.rowid = ?1 AND m.embedding IS NOT NULL",
    sig_sql: "SELECT COUNT(*),
                     COALESCE(SUM(m.archived), 0),
                     COALESCE(SUM(CASE WHEN m.sensitivity = 'private_local' THEN 1 ELSE 0 END), 0),
                     COALESCE(SUM(m.sent_at + LENGTH(m.id)), 0)
              FROM messages m WHERE m.embedding IS NOT NULL",
    decode: |row| {
        Ok((
            row.get(0)?,
            MsgVecMeta {
                id: row.get(1)?,
                thread_id: row.get(2)?,
                connector: row.get(3)?,
                sent_at: row.get(4)?,
                archived: row.get::<_, i64>(5)? != 0,
                private: row.get::<_, String>(6)? == "private_local",
            },
        ))
    },
};

fn query_meta_sig<M>(conn: &Connection, src: &VecSource<M>) -> Result<(i64, i64, i64, i64), String> {
    conn.query_row(src.sig_sql, [], |r| {
        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
    })
    .map_err(|e| e.to_string())
}

fn push_row<M>(index: &mut FlatIndex<M>, row: &Row<'_>, src: &VecSource<M>) -> rusqlite::Result<()> {
    let (key, meta) = (src.decode)(row)?;
    let last = row.as_ref().column_count() - 1;
    if let Ok(blob) = row.get_ref(last)?.as_blob() {
        index.push_blob(key, meta, blob);
    } else {
        index.skipped_keys.insert(key);
    }
    Ok(())
}

fn load_all<M>(conn: &Connection, src: &VecSource<M>) -> Result<FlatIndex<M>, String> {
    let meta_sig = query_meta_sig(conn, src)?;
    let mut stmt = conn.prepare(src.all_sql).map_err(|e| e.to_string())?;
    let mut rows = stmt.query([]).map_err(|e| e.to_string())?;
    let mut index = FlatIndex::new();
    index.meta_sig = meta_sig;
    while let Some(row) = rows.next().map_err(|e| e.to_string())? {
        if index.keys.len() >= MAX_VECTORS {
            break;
        }
        push_row(&mut index, row, src).map_err(|e| e.to_string())?;
    }
    Ok(index)
}

/// Diffs embedded keys against `old`: copies retained rows, fetches only new ones.
/// Returns `None` when neither keys nor metadata signature changed so the caller keeps the same `Arc`.
fn sync_incremental<M: Clone>(
    conn: &Connection,
    src: &VecSource<M>,
    old: &FlatIndex<M>,
) -> Result<Option<FlatIndex<M>>, String> {
    let meta_sig = query_meta_sig(conn, src)?;
    let mut stmt = conn.prepare_cached(src.keys_sql).map_err(|e| e.to_string())?;
    let live: HashSet<i64> = stmt
        .query_map([], |r| r.get::<_, i64>(0))
        .map_err(|e| e.to_string())?
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let old_pos: HashMap<i64, usize> = old.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let added: Vec<i64> = live
        .iter()
        .copied()
        .filter(|k| !old_pos.contains_key(k) && !old.skipped_keys.contains(k))
        .collect();
    let removed = old.keys.iter().filter(|k| !live.contains(k)).count()
        + old.skipped_keys.iter().filter(|k| !live.contains(k)).count();

    if added.is_empty() && removed == 0 {
        if meta_sig == old.meta_sig {
            return Ok(None);
        }
        // Metadata (e.g. `archived`, `sensitivity`, `id`, or in-place rowid reuse) changed on existing keys.
        return load_all(conn, src).map(Some);
    }
    // Whenever row metadata changed alongside key additions/removals, refresh metadata cleanly
    // rather than copying stale `archived`/`sensitivity` flags onto retained keys.
    if meta_sig != old.meta_sig || added.len() > 512 {
        return load_all(conn, src).map(Some);
    }

    let mut next = FlatIndex::new();
    next.meta_sig = meta_sig;
    next.dim = old.dim;
    let cap = live.len().min(MAX_VECTORS);
    next.keys.reserve(cap);
    next.scales.reserve(cap);
    next.vecs.reserve(cap.saturating_mul(old.dim));
    for (i, &key) in old.keys.iter().enumerate() {
        if live.contains(&key) {
            next.keys.push(key);
            next.meta.push(old.meta[i].clone());
            next.scales.push(old.scales[i]);
            next.vecs
                .extend_from_slice(&old.vecs[i * old.dim..(i + 1) * old.dim]);
        }
    }
    for &key in &old.skipped_keys {
        if live.contains(&key) {
            next.skipped_keys.insert(key);
        }
    }
    if next.keys.is_empty() {
        // All previously accepted vectors were removed; reset `dim` so new embed model dimensions are accepted.
        next.dim = 0;
    }
    let mut one = conn.prepare_cached(src.one_sql).map_err(|e| e.to_string())?;
    for key in added {
        if next.keys.len() >= MAX_VECTORS {
            break;
        }
        let mut rows = one.query([key]).map_err(|e| e.to_string())?;
        if let Some(row) = rows.next().map_err(|e| e.to_string())? {
            push_row(&mut next, row, src).map_err(|e| e.to_string())?;
        }
    }
    Ok(Some(next))
}

struct Snapshot<M> {
    index: Arc<FlatIndex<M>>,
    /// Per-connection `(PRAGMA data_version, total_changes)` watermarks validated against this
    /// shared snapshot so a pool of concurrent WAL readers shares ONE quantized RAM copy of the
    /// vector index without false invalidations across connections.
    conn_versions: HashMap<usize, (i64, u64)>,
    built: Instant,
}

/// Thread-safe, `Clone`-able handle to the shared quantized vector cache.
/// Cloning shares the same underlying `Arc<RwLock<...>>` across all pooled WAL read connections.
#[derive(Clone, Default)]
pub struct VectorCache {
    docs: Arc<RwLock<Option<Snapshot<DocVecMeta>>>>,
    msgs: Arc<RwLock<Option<Snapshot<MsgVecMeta>>>>,
}

fn version_key(conn: &Connection) -> Result<(i64, u64), String> {
    let dv: i64 = conn
        .query_row("PRAGMA data_version", [], |r| r.get(0))
        .map_err(|e| e.to_string())?;
    Ok((dv, conn.total_changes()))
}

fn current<M: Clone>(
    slot: &RwLock<Option<Snapshot<M>>>,
    conn: &Connection,
    src: &VecSource<M>,
) -> Result<Arc<FlatIndex<M>>, String> {
    let version = version_key(conn)?;
    let conn_id = conn as *const Connection as usize;

    // Fast path: concurrent read lock when this connection's watermark is already up-to-date.
    if let Ok(guard) = slot.read() {
        if let Some(snap) = guard.as_ref() {
            if snap.built.elapsed() < FULL_REFRESH_AFTER
                && snap.conn_versions.get(&conn_id) == Some(&version)
            {
                return Ok(Arc::clone(&snap.index));
            }
        }
    }

    // Slow path: acquire write lock, sync incrementally (or load all on cold/expired cache),
    // and record this connection's watermark.
    let mut guard = slot.write().map_err(|e| e.to_string())?;
    match guard.as_mut() {
        Some(snap) if snap.built.elapsed() < FULL_REFRESH_AFTER => {
            if snap.conn_versions.get(&conn_id) != Some(&version) {
                if let Some(next) = sync_incremental(conn, src, &snap.index)? {
                    snap.index = Arc::new(next);
                    snap.conn_versions.clear();
                }
                if snap.conn_versions.len() >= 64 {
                    snap.conn_versions.clear();
                }
                snap.conn_versions.insert(conn_id, version);
            }
            Ok(Arc::clone(&snap.index))
        }
        _ => {
            let index = Arc::new(load_all(conn, src)?);
            let mut conn_versions = HashMap::with_capacity(8);
            conn_versions.insert(conn_id, version);
            *guard = Some(Snapshot {
                index: Arc::clone(&index),
                conn_versions,
                built: Instant::now(),
            });
            Ok(index)
        }
    }
}

impl VectorCache {
    pub fn docs(&self, conn: &Connection) -> Result<Arc<FlatIndex<DocVecMeta>>, String> {
        current(&self.docs, conn, &DOC_SOURCE)
    }

    pub fn msgs(&self, conn: &Connection) -> Result<Arc<FlatIndex<MsgVecMeta>>, String> {
        current(&self.msgs, conn, &MSG_SOURCE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::encode_f32_blob;

    fn unit(v: &[f32]) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    #[test]
    fn int8_dot_matches_f32_cosine_and_skips_mismatched_dims() {
        let a = unit(&(0..768).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>());
        let b = unit(&(0..768).map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0).collect::<Vec<_>>());
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();

        let mut idx = FlatIndex::new();
        idx.push_blob(1, 1u8, &encode_f32_blob(&b));
        idx.push_blob(2, 2u8, &encode_f32_blob(&a));
        idx.push_blob(3, 3u8, &encode_f32_blob(&[0.5, 0.5])); // wrong dim -> skipped
        assert_eq!(idx.len(), 2);

        let mut scored = Vec::new();
        idx.scan(&a, |m| *m != 99, |m, s| scored.push((*m, s)));
        assert_eq!(scored.len(), 2);
        let (_, s_b) = scored.iter().find(|(m, _)| *m == 1).unwrap();
        let (_, s_a) = scored.iter().find(|(m, _)| *m == 2).unwrap();
        assert!((s_b - exact).abs() < 0.01, "int8 {s_b} vs f32 {exact}");
        assert!((s_a - 1.0).abs() < 0.01);

        let mut filtered = 0;
        idx.scan(&a, |m| *m == 1, |_, _| filtered += 1);
        assert_eq!(filtered, 1);
    }

    #[test]
    fn incremental_sync_adds_new_and_drops_deleted_embeddings() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE messages (id TEXT, thread_id TEXT, connector TEXT, sent_at INTEGER, archived INTEGER,
                                    sensitivity TEXT, embedding BLOB);",
        )
        .unwrap();
        let blob = |x: f32| encode_f32_blob(&unit(&[x, 1.0, 0.5, 0.25]));
        let insert = |id: &str, x: f32| {
            conn.execute(
                "INSERT INTO messages VALUES (?1, ?1, 'email', 1, 0, 'private_local', ?2)",
                rusqlite::params![id, blob(x)],
            )
            .unwrap();
        };
        insert("a", 1.0);
        insert("b", 2.0);

        let cache = VectorCache::default();
        let first = cache.msgs(&conn).unwrap();
        assert_eq!(first.len(), 2);
        // Unchanged database reuses the same snapshot.
        assert!(Arc::ptr_eq(&first, &cache.msgs(&conn).unwrap()));

        insert("c", 3.0);
        conn.execute("DELETE FROM messages WHERE id = 'a'", []).unwrap();
        let next = cache.msgs(&conn).unwrap();
        let mut ids: Vec<&str> = next.meta.iter().map(|m| m.id.as_str()).collect();
        ids.sort_unstable();
        assert_eq!(ids, ["b", "c"]);

        // Clearing all embeddings and switching to a different embedding dimension resets `dim` cleanly.
        conn.execute("DELETE FROM messages", []).unwrap();
        let empty = cache.msgs(&conn).unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.dim, 0);

        let blob8 = encode_f32_blob(&unit(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        conn.execute(
            "INSERT INTO messages VALUES ('d8', 'd8', 'email', 2, 0, 'private_local', ?1)",
            rusqlite::params![blob8],
        )
        .unwrap();
        let reloaded = cache.msgs(&conn).unwrap();
        assert_eq!(reloaded.dim, 8);
        assert_eq!(reloaded.len(), 1);
    }

    #[test]
    fn per_vector_scaling_preserves_high_accuracy_for_768d_unit_vectors() {
        // Uniform-magnitude 768-d unit vector has entries ~0.036; per-vector scaling keeps error < 0.002.
        let a = unit(&(0..768).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect::<Vec<_>>());
        let b = unit(&(0..768).map(|i| if i % 3 == 0 { 1.0 } else { -0.5 }).collect::<Vec<_>>());
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let mut idx = FlatIndex::new();
        idx.push_blob(1, 1u8, &encode_f32_blob(&b));
        let mut got = None;
        idx.scan(&a, |_| true, |_, s| got = Some(s));
        let score = got.expect("scored");
        assert!(
            (score - exact).abs() < 0.002,
            "per-vector scaled int8 dot {score} drifted too far from exact {exact}"
        );
    }

    #[test]
    fn shared_vector_cache_reuses_single_snapshot_across_wal_readers() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("wal_pool.db");
        let (writer, readers) =
            crate::db::IndexDb::open_writer_and_readers_with_key(&db_path, None, 3).unwrap();
        assert_eq!(readers.len(), 3);
        let blob = encode_f32_blob(&unit(&[1.0, 0.5, 0.25, 0.1]));
        writer
            .conn
            .execute(
                "INSERT INTO messages (id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json, archived, embedding, embed_version)
                 VALUES ('m1', 'email', 'INBOX', 't1', 'a@b.c', '[]', 'Hello', 1000, 'private_local', 'body', '[]', 0, ?1, 2)",
                rusqlite::params![blob],
            )
            .unwrap();

        let snap0 = readers[0].vec_cache.msgs(&readers[0].conn).unwrap();
        let snap1 = readers[1].vec_cache.msgs(&readers[1].conn).unwrap();
        let snap2 = readers[2].vec_cache.msgs(&readers[2].conn).unwrap();
        assert_eq!(snap0.len(), 1);
        assert!(Arc::ptr_eq(&snap0, &snap1), "reader 1 must share reader 0's Arc<FlatIndex>");
        assert!(Arc::ptr_eq(&snap0, &snap2), "reader 2 must share reader 0's Arc<FlatIndex>");
    }
}
