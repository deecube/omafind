//! Document & chunk CRUD, FTS5 search, chunk embeddings, and hybrid RRF search.

use super::hybrid::{fuse_hybrid_hits, passes_vector_gate};
use super::query::{
    build_fts_match, build_fts_match_exact, build_fts_match_for_terms, center_snippet,
    count_matched_terms, escape_like, extract_priority_terms, extract_search_terms, trim_snippet,
};
use super::{DocumentHit, IndexDb};
use crate::chunker::ChunkInput;
use crate::policy::Sensitivity;
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use crate::vector::cosine_similarity_le_blob;
use rusqlite::{params, params_from_iter, types::Value, OptionalExtension, TransactionBehavior};
use std::collections::{HashMap, HashSet};

pub struct DocumentUpsert<'a> {
    pub path: &'a str,
    pub source_type: &'a str,
    pub sensitivity: Sensitivity,
    pub title: &'a str,
    pub mtime_ns: i64,
    pub size_bytes: i64,
    pub content_hash: &'a str,
    pub chunks: &'a [ChunkInput],
}

impl IndexDb {
    pub fn get_doc_signature(&self, path: &str) -> Result<Option<(i64, String, String)>, String> {
        self.conn
            .query_row(
                "SELECT mtime_ns, content_hash, sensitivity FROM documents WHERE path = ?1",
                params![path],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn get_all_doc_signatures(&self) -> Result<HashMap<String, (i64, String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, mtime_ns, content_hash, sensitivity FROM documents")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    (
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ),
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = HashMap::new();
        for r in rows {
            let (p, sig) = r.map_err(|e| e.to_string())?;
            out.insert(p, sig);
        }
        Ok(out)
    }

    pub fn upsert_document(&mut self, doc: &DocumentUpsert<'_>) -> Result<(), String> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let now = unix_secs();

        let existing_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM documents WHERE path = ?1",
                params![doc.path],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let doc_id = if let Some(id) = existing_id {
            tx.execute("DELETE FROM chunks WHERE doc_id = ?1", params![id])
                .map_err(|e| e.to_string())?;
            tx.execute(
                "UPDATE documents SET source_type = ?1, sensitivity = ?2, title = ?3, mtime_ns = ?4, size_bytes = ?5, content_hash = ?6, indexed_at = ?7 WHERE id = ?8",
                params![
                    doc.source_type,
                    doc.sensitivity.as_str(),
                    doc.title,
                    doc.mtime_ns,
                    doc.size_bytes,
                    doc.content_hash,
                    now,
                    id
                ],
            )
            .map_err(|e| e.to_string())?;
            id
        } else {
            tx.execute(
                "INSERT INTO documents (path, source_type, sensitivity, title, mtime_ns, size_bytes, content_hash, indexed_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    doc.path,
                    doc.source_type,
                    doc.sensitivity.as_str(),
                    doc.title,
                    doc.mtime_ns,
                    doc.size_bytes,
                    doc.content_hash,
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
            tx.last_insert_rowid()
        };

        {
            let mut stmt = tx
                .prepare("INSERT INTO chunks (doc_id, chunk_index, start_line, end_line, text) VALUES (?1, ?2, ?3, ?4, ?5)")
                .map_err(|e| e.to_string())?;
            for c in doc.chunks {
                stmt.execute(params![
                    doc_id,
                    c.chunk_index as i64,
                    c.start_line as i64,
                    c.end_line as i64,
                    &c.text
                ])
                .map_err(|e| e.to_string())?;
            }
        }

        tx.commit().map_err(|e| e.to_string())
    }

    pub fn delete_document(&self, path: &str) -> Result<usize, String> {
        self.conn
            .execute("DELETE FROM documents WHERE path = ?1", params![path])
            .map_err(|e| e.to_string())
    }

    /// Removes an exact document path AND any documents nested inside `path_or_dir/`
    /// (used when a directory is deleted or moved away). Uses an exact binary range comparison
    /// (`>= "{dir}/" AND < "{dir}0"`) so it hits the `UNIQUE(path)` B-tree index and stays
    /// strictly case-sensitive on POSIX filesystems (avoiding SQLite's case-insensitive `LIKE`).
    pub fn delete_documents_under_prefix(&self, path_or_dir: &str) -> Result<usize, String> {
        let trimmed = path_or_dir.trim_end_matches('/');
        if trimmed.is_empty() {
            return Ok(0);
        }
        let prefix_lo = format!("{trimmed}/");
        // ASCII '0' (0x30) immediately follows '/' (0x2F).
        let prefix_hi = format!("{trimmed}0");
        self.conn
            .execute(
                "DELETE FROM documents WHERE path = ?1 OR (path >= ?2 AND path < ?3)",
                params![trimmed, prefix_lo, prefix_hi],
            )
            .map_err(|e| e.to_string())
    }

    pub fn prune_missing(&mut self, live_paths: &HashSet<String>) -> Result<usize, String> {
        let existing: Vec<String> = {
            let mut stmt = self
                .conn
                .prepare("SELECT path FROM documents")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |row| row.get(0))
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        };

        let stale: Vec<String> = existing
            .into_iter()
            .filter(|p| !live_paths.contains(p))
            .collect();
        if stale.is_empty() {
            return Ok(0);
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let mut removed = 0usize;
        {
            let mut del = tx
                .prepare("DELETE FROM documents WHERE path = ?1")
                .map_err(|e| e.to_string())?;
            for p in &stale {
                removed += del.execute(params![p]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(removed)
    }

    pub fn list_chunks_missing_embeddings(
        &self,
        limit: usize,
    ) -> Result<Vec<(i64, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.id, (d.title || '\n' || c.text) FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE c.embedding IS NULL ORDER BY d.mtime_ns DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 2000) as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    /// Lists document chunks whose embeddings were computed under an older `embed_version`
    /// so idle background passes smoothly re-embed them with asymmetric prefixes.
    pub fn list_chunks_stale_embeddings(
        &self,
        target_version: i64,
        limit: usize,
    ) -> Result<Vec<(i64, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.id, (d.title || '\n' || c.text) FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE c.embedding IS NOT NULL AND c.embed_version < ?1
                 ORDER BY d.mtime_ns DESC LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![target_version, limit.clamp(1, 200) as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn set_chunk_embedding(&self, chunk_id: i64, embedding_blob: &[u8]) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE chunks SET embedding = ?1, embed_version = ?2 WHERE id = ?3",
                params![embedding_blob, super::schema::CURRENT_EMBED_VERSION, chunk_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn set_chunk_embeddings_batch(
        &mut self,
        items: &[(i64, Vec<u8>)],
    ) -> Result<usize, String> {
        if items.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let mut updated = 0usize;
        {
            let mut stmt = tx
                .prepare("UPDATE chunks SET embedding = ?1, embed_version = ?2 WHERE id = ?3")
                .map_err(|e| e.to_string())?;
            for (chunk_id, blob) in items {
                updated += stmt
                    .execute(params![
                        blob.as_slice(),
                        super::schema::CURRENT_EMBED_VERSION,
                        chunk_id
                    ])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(updated)
    }

    /// Returns the most recent `source_type = 'image'` chunk that does not yet have a
    /// `[Visual Summary]` section, for opportunistic idle-time VLM captioning.
    pub fn next_uncaptioned_image_chunk(&self) -> Result<Option<(i64, String, String)>, String> {
        self.conn
            .query_row(
                "SELECT c.id, d.path, c.text
                 FROM chunks c
                 JOIN documents d ON d.id = c.doc_id
                 WHERE d.source_type = 'image'
                   AND c.chunk_index = 0
                   AND c.text NOT LIKE '%[Visual Summary]%'
                 ORDER BY d.mtime_ns DESC
                 LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    /// Appends a VLM `[Visual Summary]` to an image chunk, refreshes its FTS5 entry, and clears
    /// its dense embedding so the background embedder indexes the visual semantics automatically.
    pub fn append_image_visual_summary(
        &self,
        chunk_id: i64,
        updated_text: &str,
    ) -> Result<bool, String> {
        let old_text: Option<String> = self
            .conn
            .query_row(
                "SELECT text FROM chunks WHERE id = ?1",
                params![chunk_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(old) = old_text else {
            return Ok(false);
        };
        let _ = self.conn.execute(
            "INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', ?1, ?2)",
            params![chunk_id, old],
        );
        let n = self
            .conn
            .execute(
                "UPDATE chunks SET text = ?1, embedding = NULL, embed_version = 0 WHERE id = ?2",
                params![updated_text, chunk_id],
            )
            .map_err(|e| e.to_string())?;
        if n > 0 {
            let _ = self.conn.execute(
                "INSERT INTO chunks_fts(rowid, text) VALUES (?1, ?2)",
                params![chunk_id, updated_text],
            );
        }
        Ok(n > 0)
    }

    pub fn has_exact_document(&self, path: &str) -> Result<bool, String> {
        let p = path.trim();
        if p.is_empty() {
            return Ok(false);
        }
        self.conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM documents WHERE path = ?1)",
                params![p],
                |r| r.get::<_, i64>(0),
            )
            .map(|v| v != 0)
            .map_err(|e| e.to_string())
    }

    pub fn search_documents(
        &self,
        query: &str,
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let clamped_limit = limit.clamp(1, 50);

        // When `path_prefix` targets an exact single indexed file, search across its interior
        // chunks directly (without collapsing all chunks of that file into a single `by_path` row
        // or falling back to `documents_fts` line 1).
        if let Some(exact_path) = path_prefix.map(str::trim).filter(|p| !p.is_empty()) {
            if self.has_exact_document(exact_path)? {
                return self.search_chunks_in_document(
                    exact_path,
                    query,
                    allow_private,
                    clamped_limit,
                );
            }
        }

        if query.trim().is_empty() {
            return self.recent_documents(path_prefix, file_types, allow_private, clamped_limit);
        }

        // Pure stopword/filler query (e.g. typing `"can you find the"`): do not fall back to
        // unrelated recent documents or full scans.
        let Some(exact_and) = build_fts_match_exact(query, false) else {
            return Ok(Vec::new());
        };
        let strict_match = build_fts_match(query, false);

        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);
        let mut by_path: HashMap<String, DocumentHit> = HashMap::new();

        // Tier 1: Exact Porter-stemmed AND (true BM25 IDF without prefix-wildcard dilution).
        for mut hit in self.run_doc_fts_query(
            &exact_and,
            &terms,
            path_prefix,
            file_types,
            allow_private,
            clamped_limit,
            1,
        )? {
            hit.score += 3.0;
            by_path.insert(hit.path.clone(), hit);
        }

        // Tier 2: Full-query Porter-stemmed BM25 OR (true IDF across all up-to-16 terms).
        // Checked against FULL chunk text (before snippet truncation) with `min_terms >= 2` on
        // 3+ term queries so single-word distractors never hijack semantic vector hits while
        // multi-term BEIR/scientific matches retain full recall.
        if by_path.len() < clamped_limit {
            if let Some(exact_or) = build_fts_match_exact(query, true) {
                if exact_or != exact_and {
                    let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                    for hit in self.run_doc_fts_query(
                        &exact_or,
                        &terms,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit * 4,
                        min_terms,
                    )? {
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        // Tier 3: Priority-entity AND & prefix-wildcard fallbacks for partial/typo typing.
        if by_path.len() < clamped_limit && !priority_terms.is_empty() {
            if let Some(prio_match) = build_fts_match_for_terms(&priority_terms, false) {
                if prio_match != exact_and {
                    for mut hit in self.run_doc_fts_query(
                        &prio_match,
                        &terms,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit,
                        1,
                    )? {
                        hit.score += 1.0;
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        if by_path.len() < clamped_limit {
            if let Some(ref pref_and) = strict_match {
                if pref_and != &exact_and {
                    for mut hit in self.run_doc_fts_query(
                        pref_and,
                        &terms,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit,
                        1,
                    )? {
                        hit.score += 1.0;
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        if by_path.len() < clamped_limit {
            if let Some(broad_match) = build_fts_match(query, true) {
                if Some(&broad_match) != strict_match.as_ref() {
                    let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                    for hit in self.run_doc_fts_query(
                        &broad_match,
                        &terms,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit * 2,
                        min_terms,
                    )? {
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        let mut hits: Vec<DocumentHit> = by_path
            .into_values()
            .map(|mut h| {
                let lower_title = format!("{} {}", h.title, h.path).to_ascii_lowercase();
                let title_matches = terms
                    .iter()
                    .filter(|t| lower_title.contains(t.as_str()))
                    .count();
                let prio_title_matches = priority_terms
                    .iter()
                    .filter(|t| lower_title.contains(t.as_str()))
                    .count();
                if title_matches >= 1 {
                    h.score += (title_matches as f64) * 1.2;
                }
                if prio_title_matches >= 1 {
                    h.score += (prio_title_matches as f64) * 2.0;
                }
                h.score += document_quality_prior(&h.path, &h.source_type, &terms);
                h
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(clamped_limit);
        Ok(hits)
    }

    pub fn search_documents_hybrid(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let clamped_limit = limit.clamp(1, 50);
        if let Some(exact_path) = path_prefix.map(str::trim).filter(|p| !p.is_empty()) {
            if self.has_exact_document(exact_path)? {
                let mut chunk_hits = self.search_chunks_in_document(
                    exact_path,
                    query,
                    allow_private,
                    clamped_limit * 2,
                )?;
                if let Some(q_vec) =
                    query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty())
                {
                    self.enrich_single_doc_chunks_with_vectors(
                        exact_path,
                        query,
                        q_vec,
                        allow_private,
                        &mut chunk_hits,
                    )?;
                }
                chunk_hits.sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                chunk_hits.truncate(clamped_limit);
                return Ok(chunk_hits);
            }
        }
        let fts_hits =
            self.search_documents(query, path_prefix, file_types, allow_private, clamped_limit * 2)?;
        let Some(q_vec) = query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };
        let terms = extract_search_terms(query);

        // Vector recall over the cache-resident int8 index (no per-query blob decryption),
        // then hydrate winning chunks only.
        let prefix = path_prefix.map(str::trim).filter(|p| !p.is_empty());
        let prefix_dir = prefix.map(|p| {
            if p.ends_with('/') {
                p.to_string()
            } else {
                format!("{p}/")
            }
        });
        let type_filter: Vec<&str> = file_types
            .unwrap_or_default()
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut by_path: HashMap<String, DocumentHit> = fts_hits
            .iter()
            .map(|h| (h.path.clone(), h.clone()))
            .collect();
        let fts_paths: HashSet<String> = by_path.keys().cloned().collect();
        let mut best_chunk_by_path: HashMap<&str, (i64, f32)> = HashMap::new();

        let in_prefix = |path: &str| match (prefix, prefix_dir.as_deref()) {
            (Some(p), Some(dir)) => path == p || path.starts_with(dir),
            _ => true,
        };
        let index = self.vec_cache.docs(&self.conn)?;
        index.scan(
            q_vec,
            |m| {
                (allow_private || !m.private)
                    && in_prefix(&m.path)
                    && (type_filter.is_empty() || type_filter.contains(&m.source_type.as_str()))
            },
            |m, sim| {
                if passes_vector_gate(sim, fts_paths.contains(&m.path)) {
                    match best_chunk_by_path.get(m.path.as_str()) {
                        Some(&(_, prev_sim)) if prev_sim >= sim => {}
                        _ => {
                            best_chunk_by_path.insert(m.path.as_str(), (m.chunk_id, sim));
                        }
                    }
                }
            },
        );

        let mut vec_candidates: Vec<(String, i64, f32)> = best_chunk_by_path
            .into_iter()
            .map(|(path, (cid, sim))| (path.to_string(), cid, sim))
            .collect();
        vec_candidates
            .sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        vec_candidates.truncate(clamped_limit * 2);

        let mut vec_scored: Vec<(String, f32)> = Vec::with_capacity(vec_candidates.len());
        if !vec_candidates.is_empty() {
            let mut hyd = self
                .conn
                .prepare(
                    "SELECT d.path, d.title, d.source_type, d.sensitivity, c.start_line, c.end_line, c.text
                     FROM chunks c JOIN documents d ON d.id = c.doc_id
                     WHERE c.id = ?1",
                )
                .map_err(|e| e.to_string())?;
            for (path, chunk_id, sim) in vec_candidates {
                if fts_paths.contains(&path) {
                    vec_scored.push((path, sim));
                    continue;
                }
                if let Some(hit) = hyd
                    .query_row(params![chunk_id], |row| {
                        let text: String = row.get(6)?;
                        Ok(DocumentHit {
                            path: row.get(0)?,
                            title: row.get(1)?,
                            source_type: row.get(2)?,
                            sensitivity: row.get(3)?,
                            start_line: row.get::<_, i64>(4)? as usize,
                            end_line: row.get::<_, i64>(5)? as usize,
                            snippet: center_snippet(&redact_secrets(&text), &terms, 700),
                            score: sim as f64,
                        })
                    })
                    .optional()
                    .map_err(|e| e.to_string())?
                    // Re-check all live filters on hydrated row: cached vector metadata may lag.
                    .filter(|h| {
                        (allow_private || h.sensitivity != "private_local")
                            && h.path == path
                            && in_prefix(&h.path)
                            && (type_filter.is_empty()
                                || type_filter.contains(&h.source_type.as_str()))
                    })
                {
                    vec_scored.push((path.clone(), sim));
                    by_path.insert(path, hit);
                }
            }
        }

        let mut fused = fuse_hybrid_hits(
            fts_hits,
            vec_scored,
            by_path,
            clamped_limit * 2,
            |h| h.path.clone(),
            |h, score| h.score = score,
        );
        for hit in &mut fused {
            hit.score += exact_filename_rrf_bonus(query, &hit.path, &hit.source_type, &terms);
        }
        fused.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        fused.truncate(clamped_limit);
        Ok(fused)
    }

    fn recent_documents(
        &self,
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let mut sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity, COALESCE(c.start_line, 1), COALESCE(c.end_line, 1), COALESCE(c.text, '')
             FROM documents d
             LEFT JOIN chunks c ON c.doc_id = d.id AND c.chunk_index = 0
             WHERE 1=1",
        );
        let mut bind: Vec<Value> = Vec::new();
        append_doc_filters(&mut sql, &mut bind, path_prefix, file_types, allow_private);
        sql.push_str(" ORDER BY d.mtime_ns DESC LIMIT ?");
        bind.push(Value::Integer(limit as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let raw_snippet: String = row.get(6)?;
                Ok(DocumentHit {
                    path: row.get(0)?,
                    title: row.get(1)?,
                    source_type: row.get(2)?,
                    sensitivity: row.get(3)?,
                    start_line: row.get::<_, i64>(4)? as usize,
                    end_line: row.get::<_, i64>(5)? as usize,
                    snippet: trim_snippet(&redact_secrets(&raw_snippet), 400),
                    score: 1.0,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    fn run_doc_fts_query(
        &self,
        fts_expr: &str,
        terms: &[String],
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
        min_term_matches: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let mut by_path: HashMap<String, DocumentHit> = HashMap::new();

        let mut chunk_sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity, c.start_line, c.end_line,
                    c.text,
                    bm25(chunks_fts) AS rank
             FROM chunks_fts
             JOIN chunks c ON chunks_fts.rowid = c.id
             JOIN documents d ON c.doc_id = d.id
             WHERE chunks_fts MATCH ?",
        );
        let mut bind: Vec<Value> = vec![Value::Text(fts_expr.to_string())];
        append_doc_filters(&mut chunk_sql, &mut bind, path_prefix, file_types, allow_private);
        chunk_sql.push_str(" ORDER BY rank ASC LIMIT ?");
        bind.push(Value::Integer((limit * 3) as i64));

        let mut stmt = self.conn.prepare(&chunk_sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let path: String = row.get(0)?;
                let title: String = row.get(1)?;
                let full_chunk: String = row.get(6)?;
                let bm25_rank: f64 = row.get(7)?;
                let matched = if min_term_matches <= 1 {
                    min_term_matches
                } else {
                    count_matched_terms(&[&title, &path, &full_chunk], terms)
                };
                Ok((
                    matched,
                    DocumentHit {
                        path,
                        title,
                        source_type: row.get(2)?,
                        sensitivity: row.get(3)?,
                        start_line: row.get::<_, i64>(4)? as usize,
                        end_line: row.get::<_, i64>(5)? as usize,
                        snippet: center_snippet(&redact_secrets(&full_chunk), terms, 1200),
                        score: (-bm25_rank).max(0.01),
                    },
                ))
            })
            .map_err(|e| e.to_string())?;

        for hit_res in rows {
            let (matched, hit) = hit_res.map_err(|e| e.to_string())?;
            if matched < min_term_matches {
                continue;
            }
            by_path.entry(hit.path.clone()).or_insert(hit);
        }

        let mut title_sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity,
                    COALESCE(c.start_line, 1), COALESCE(c.end_line, 1),
                    COALESCE(c.text, ''), bm25(documents_fts, 1.5, 1.0) AS rank
             FROM documents_fts
             JOIN documents d ON documents_fts.rowid = d.id
             LEFT JOIN chunks c ON c.doc_id = d.id AND c.chunk_index = 0
             WHERE documents_fts MATCH ?",
        );
        let mut tbind: Vec<Value> = vec![Value::Text(fts_expr.to_string())];
        append_doc_filters(&mut title_sql, &mut tbind, path_prefix, file_types, allow_private);
        title_sql.push_str(" ORDER BY rank ASC LIMIT ?");
        tbind.push(Value::Integer((limit * 2) as i64));

        let mut tstmt = self.conn.prepare(&title_sql).map_err(|e| e.to_string())?;
        let trows = tstmt
            .query_map(params_from_iter(tbind), |row| {
                let path: String = row.get(0)?;
                let title: String = row.get(1)?;
                let first_chunk: String = row.get(6)?;
                let bm25_rank: f64 = row.get(7)?;
                let matched = if min_term_matches <= 1 {
                    min_term_matches
                } else {
                    count_matched_terms(&[&title, &path, &first_chunk], terms)
                };
                Ok((
                    matched,
                    DocumentHit {
                        path,
                        title,
                        source_type: row.get(2)?,
                        sensitivity: row.get(3)?,
                        start_line: row.get::<_, i64>(4)? as usize,
                        end_line: row.get::<_, i64>(5)? as usize,
                        snippet: center_snippet(&redact_secrets(&first_chunk), terms, 900),
                        score: (-bm25_rank).max(0.05) + 1.0,
                    },
                ))
            })
            .map_err(|e| e.to_string())?;

        for hit_res in trows {
            let (matched, hit) = hit_res.map_err(|e| e.to_string())?;
            if matched < min_term_matches {
                continue;
            }
            by_path
                .entry(hit.path.clone())
                .and_modify(|existing| {
                    existing.score += hit.score * 0.35;
                })
                .or_insert(hit);
        }

        let mut ranked: Vec<DocumentHit> = by_path.into_values().collect();
        ranked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(limit);
        Ok(ranked)
    }

    /// Searches interior chunks *within* a single indexed document (`d.path = exact_path`),
    /// returning distinct matching sections (`chunk_index`) ranked by lexical specificity and
    /// section-heading alignment rather than collapsing the document to line 1.
    pub fn search_chunks_in_document(
        &self,
        exact_path: &str,
        query: &str,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let clamped_limit = limit.clamp(1, 20);
        if query.trim().is_empty() {
            let mut sql = String::from(
                "SELECT d.path, d.title, d.source_type, d.sensitivity, c.start_line, c.end_line, c.text
                 FROM chunks c
                 JOIN documents d ON d.id = c.doc_id
                 WHERE d.path = ?1",
            );
            if !allow_private {
                sql.push_str(" AND d.sensitivity != 'private_local'");
            }
            sql.push_str(" ORDER BY c.chunk_index ASC LIMIT ?2");
            let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![exact_path, clamped_limit as i64], |row| {
                    let text: String = row.get(6)?;
                    Ok(DocumentHit {
                        path: row.get(0)?,
                        title: row.get(1)?,
                        source_type: row.get(2)?,
                        sensitivity: row.get(3)?,
                        start_line: row.get::<_, i64>(4)? as usize,
                        end_line: row.get::<_, i64>(5)? as usize,
                        snippet: trim_snippet(&redact_secrets(&text), 1200),
                        score: 1.0,
                    })
                })
                .map_err(|e| e.to_string())?;
            return rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string());
        }

        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);
        let mut by_chunk_idx: HashMap<i64, DocumentHit> = HashMap::new();

        let mut passes: Vec<(String, f64)> = Vec::new();
        if let Some(strict) = build_fts_match(query, false) {
            passes.push((strict, 4.0));
        }
        if !priority_terms.is_empty() {
            if let Some(prio) = build_fts_match_for_terms(&priority_terms, false) {
                if !passes.iter().any(|(expr, _)| expr == &prio) {
                    passes.push((prio, 2.0));
                }
            }
        }
        if let Some(broad) = build_fts_match(query, true) {
            if !passes.iter().any(|(expr, _)| expr == &broad) {
                passes.push((broad, 0.0));
            }
        }

        let mut chunk_sql = String::from(
            "SELECT c.chunk_index, d.path, d.title, d.source_type, d.sensitivity,
                    c.start_line, c.end_line, c.text, bm25(chunks_fts) AS rank
             FROM chunks_fts
             JOIN chunks c ON chunks_fts.rowid = c.id
             JOIN documents d ON c.doc_id = d.id
             WHERE chunks_fts MATCH ?1 AND d.path = ?2",
        );
        if !allow_private {
            chunk_sql.push_str(" AND d.sensitivity != 'private_local'");
        }
        chunk_sql.push_str(" ORDER BY rank ASC LIMIT ?3");

        for (fts_expr, tier_bonus) in passes {
            let mut stmt = self.conn.prepare(&chunk_sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(
                    params![fts_expr, exact_path, (clamped_limit * 4) as i64],
                    |row| {
                        let c_idx: i64 = row.get(0)?;
                        let full_chunk: String = row.get(7)?;
                        let bm25_rank: f64 = row.get(8)?;
                        let matched_cnt = count_matched_terms(&[&full_chunk], &terms);
                        let (heading_bonus, heading_offset) =
                            chunk_section_heading_match(&full_chunk, &terms);
                        let score = (-bm25_rank).max(0.05)
                            + tier_bonus
                            + (matched_cnt as f64) * 3.0
                            + heading_bonus;
                        let raw_start = row.get::<_, i64>(5)? as usize;
                        let anchored_start = match heading_offset {
                            Some(off) => raw_start + off,
                            None => raw_start,
                        };
                        let snippet_src = match heading_offset {
                            Some(off) => full_chunk
                                .lines()
                                .skip(off)
                                .collect::<Vec<_>>()
                                .join("\n"),
                            None => full_chunk,
                        };
                        Ok((
                            c_idx,
                            DocumentHit {
                                path: row.get(1)?,
                                title: row.get(2)?,
                                source_type: row.get(3)?,
                                sensitivity: row.get(4)?,
                                start_line: anchored_start,
                                end_line: row.get::<_, i64>(6)? as usize,
                                snippet: center_snippet(&redact_secrets(&snippet_src), &terms, 1200),
                                score,
                            },
                        ))
                    },
                )
                .map_err(|e| e.to_string())?;

            for res in rows {
                let (c_idx, hit) = res.map_err(|e| e.to_string())?;
                by_chunk_idx
                    .entry(c_idx)
                    .and_modify(|existing| {
                        if hit.score > existing.score {
                            *existing = hit.clone();
                        }
                    })
                    .or_insert(hit);
            }
            if by_chunk_idx.len() >= clamped_limit {
                break;
            }
        }

        let mut ranked: Vec<DocumentHit> = by_chunk_idx.into_values().collect();
        ranked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(clamped_limit);
        Ok(ranked)
    }

    fn enrich_single_doc_chunks_with_vectors(
        &self,
        exact_path: &str,
        query: &str,
        q_vec: &[f32],
        allow_private: bool,
        chunk_hits: &mut Vec<DocumentHit>,
    ) -> Result<(), String> {
        let terms = extract_search_terms(query);
        let mut sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity,
                    c.start_line, c.end_line, c.text, c.embedding
             FROM chunks c
             JOIN documents d ON d.id = c.doc_id
             WHERE d.path = ?1 AND c.embedding IS NOT NULL",
        );
        if !allow_private {
            sql.push_str(" AND d.sensitivity != 'private_local'");
        }
        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![exact_path], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)? as usize,
                    row.get::<_, i64>(5)? as usize,
                    row.get::<_, String>(6)?,
                    row.get::<_, Vec<u8>>(7)?,
                ))
            })
            .map_err(|e| e.to_string())?;

        for row_res in rows {
            let (path, title, source_type, sensitivity, start_line, end_line, text, blob) =
                row_res.map_err(|e| e.to_string())?;
            let sim = cosine_similarity_le_blob(q_vec, &blob);
            if let Some(existing) = chunk_hits.iter_mut().find(|h| {
                h.start_line >= start_line && h.start_line <= end_line && h.end_line == end_line
            }) {
                if sim > 0.0 {
                    existing.score += (sim as f64) * 6.0;
                }
            } else if passes_vector_gate(sim, false) {
                chunk_hits.push(DocumentHit {
                    path,
                    title,
                    source_type,
                    sensitivity,
                    start_line,
                    end_line,
                    snippet: center_snippet(&redact_secrets(&text), &terms, 1200),
                    score: (sim as f64) * 6.0,
                });
            }
        }
        Ok(())
    }
}

/// Boosts chunks whose standalone section/subsection heading line matches the user's topic terms
/// (e.g. `4  Product and Technical Philosophy` or `\section{Product and Technical Philosophy}` or
/// `## Product Philosophy`) and returns the 0-based line offset of that heading inside the chunk
/// so `ReadDocument` anchors cleanly at the exact section boundary (ignoring TOC `. . .` lines).
fn chunk_section_heading_match(chunk_text: &str, terms: &[String]) -> (f64, Option<usize>) {
    if terms.is_empty() {
        return (0.0, None);
    }
    let mut best_matches = 0usize;
    let mut best_offset: Option<usize> = None;
    for (line_idx, raw_line) in chunk_text.lines().enumerate() {
        let t = raw_line.trim();
        if t.len() < 3
            || t.len() > 96
            || t.ends_with('.')
            || t.ends_with(',')
            || t.ends_with(';')
            || t.contains(". . .")
            || t.contains("....")
        {
            continue;
        }
        let is_markdown_hdr = t.starts_with('#');
        let is_latex_hdr = t.contains("\\section{")
            || t.contains("\\subsection{")
            || t.contains("\\subsubsection{");
        let starts_numbered_sec = t
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
            && t.split_whitespace().count() <= 10;
        let is_compact_title_line = t.split_whitespace().count() <= 7
            && t.chars().next().is_some_and(|c| c.is_ascii_uppercase());

        if is_markdown_hdr || is_latex_hdr || starts_numbered_sec || is_compact_title_line {
            let lower = t.to_ascii_lowercase();
            let matched = terms
                .iter()
                .filter(|term| lower.contains(term.as_str()))
                .count();
            if matched > best_matches {
                best_matches = matched;
                best_offset = Some(line_idx);
            }
        }
    }
    ((best_matches as f64) * 6.0, best_offset)
}

fn append_doc_filters(
    sql: &mut String,
    bind: &mut Vec<Value>,
    path_prefix: Option<&str>,
    file_types: Option<&[String]>,
    allow_private: bool,
) {
    if !allow_private {
        sql.push_str(" AND d.sensitivity != 'private_local'");
    }
    if let Some(prefix) = path_prefix {
        let p = prefix.trim();
        if !p.is_empty() {
            sql.push_str(" AND (d.path = ? OR d.path LIKE ? ESCAPE '\\')");
            bind.push(Value::Text(p.to_string()));
            let escaped = escape_like(p);
            let with_slash = if p.ends_with('/') {
                format!("{escaped}%")
            } else {
                format!("{escaped}/%")
            };
            bind.push(Value::Text(with_slash));
        }
    }
    if let Some(types) = file_types {
        let non_empty: Vec<&str> = types
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if !non_empty.is_empty() {
            let placeholders = vec!["?"; non_empty.len()].join(", ");
            sql.push_str(&format!(" AND d.source_type IN ({placeholders})"));
            for ft in non_empty {
                bind.push(Value::Text(ft.to_string()));
            }
        }
    }
}

/// Structural quality & format-intent prior so human-authored prose documents (`.pdf`, `.md`,
/// `.tex`, `.org`, `.rst`, `.txt`) naturally outrank machine/config/data dumps (`.json`, `.log`,
/// code) unless the query explicitly asks for code or config formats.
fn document_quality_prior(path: &str, source_type: &str, query_terms: &[String]) -> f64 {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let wants_code_or_data = query_terms.iter().any(|t| {
        matches!(
            t.as_str(),
            "script"
                | "code"
                | "function"
                | "struct"
                | "json"
                | "toml"
                | "yaml"
                | "yml"
                | "csv"
                | "sql"
                | "py"
                | "rs"
                | "sh"
                | "ts"
                | "js"
                | "lua"
        )
    });
    let wants_prose_paper = query_terms.iter().any(|t| {
        matches!(
            t.as_str(),
            "paper"
                | "papers"
                | "pdf"
                | "article"
                | "thesis"
                | "report"
                | "whitepaper"
                | "manuscript"
                | "essay"
        )
    });
    let wants_latex = query_terms
        .iter()
        .any(|t| matches!(t.as_str(), "tex" | "latex"));
    let wants_image = query_terms.iter().any(|t| {
        matches!(
            t.as_str(),
            "image"
                | "images"
                | "img"
                | "photo"
                | "photos"
                | "picture"
                | "pictures"
                | "screenshot"
                | "screenshots"
                | "diagram"
                | "diagrams"
                | "chart"
                | "charts"
                | "wallpaper"
                | "png"
                | "jpg"
                | "jpeg"
                | "webp"
                | "gif"
                | "bmp"
        )
    });

    let mut bonus = 0.0;
    if !wants_code_or_data && !wants_image {
        bonus += match source_type {
            "pdf" | "markdown" | "latex" => 1.2,
            "text" if matches!(ext.as_str(), "txt" | "org" | "rst") => 1.0,
            "text" if matches!(ext.as_str(), "json" | "csv" | "tsv") => -0.6,
            "image" => -0.2,
            _ => 0.0,
        };
    }
    if wants_image && source_type == "image" {
        bonus += 3.8;
    } else if wants_latex && source_type == "latex" {
        bonus += 3.5;
    } else if wants_prose_paper {
        bonus += match source_type {
            "pdf" => 3.5,
            "markdown" | "latex" => 1.8,
            _ => 0.0,
        };
    }
    bonus
}

/// Post-RRF lexical authority boost so an exact filename/stem match (e.g. `lattice_architecture_paper`
/// or `lattice_architecture_paper.tex`) reliably outranks partially-embedded test fixtures or body
/// mentions regardless of vector embedding coverage.
fn exact_filename_rrf_bonus(query: &str, path: &str, source_type: &str, query_terms: &[String]) -> f64 {
    let q_norm = query
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .to_ascii_lowercase();
    if q_norm.is_empty() {
        return 0.0;
    }
    let p = std::path::Path::new(path);
    let file_name = p
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let file_stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mut bonus = 0.0;
    if file_name == q_norm {
        bonus += 0.045;
    } else if file_stem == q_norm {
        bonus += 0.035;
        // Gentle tie-breaker among equal stems (e.g., `.pdf` vs `.tex` vs `.log`).
        bonus += document_quality_prior(path, source_type, query_terms) * 0.0005;
        if source_type == "pdf" && (q_norm.contains("paper") || q_norm.contains("report")) {
            bonus += 0.002;
        }
    } else if !q_norm.contains(char::is_whitespace)
        && q_norm.len() >= 6
        && (file_name.contains(&q_norm) || file_stem.contains(&q_norm))
    {
        bonus += 0.022;
        bonus += document_quality_prior(path, source_type, query_terms) * 0.0003;
    }

    let wants_tests = query_terms
        .iter()
        .any(|t| matches!(t.as_str(), "test" | "tests" | "eval" | "golden" | "spec" | "fixture"));
    if !wants_tests {
        let low_path = path.to_ascii_lowercase();
        if low_path.contains("/tests/")
            || low_path.contains("/test/")
            || file_stem.ends_with("_test")
            || file_stem.starts_with("test_")
            || file_stem.ends_with("_eval")
        {
            bonus -= 0.004;
        }
    }
    bonus
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Sensitivity;
    use crate::vector::encode_f32_blob;

    #[test]
    fn exact_filename_match_outranks_embedded_test_fixture_in_hybrid_search() {
        let tmp = std::env::temp_dir().join(format!(
            "omafind_exact_fname_{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let mut db = IndexDb::open_with_key(&tmp, None).unwrap();

        // 1. Embedded test fixture that merely mentions `lattice_architecture_paper` in its body.
        db.upsert_document(&DocumentUpsert {
            path: "/work/omafind/crates/omafind-daemon/tests/golden_eval.rs",
            title: "golden_eval.rs",
            source_type: "code",
            sensitivity: Sensitivity::Workspace,
            mtime_ns: 100,
            size_bytes: 500,
            content_hash: "h1",
            chunks: &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 10,
                text: "let p = dir.join(\"lattice_architecture_paper.tex\"); lattice architecture paper test fixture".to_string(),
            }],
        })
        .unwrap();
        let q_vec = vec![1.0_f32, 0.0, 0.0, 0.0];
        let unembedded = db.list_chunks_missing_embeddings(10).unwrap();
        let test_cid = unembedded[0].0;
        db.set_chunk_embedding(test_cid, &encode_f32_blob(&q_vec)).unwrap();

        // 2. Unembedded real paper files whose exact stem is `lattice_architecture_paper`.
        db.upsert_document(&DocumentUpsert {
            path: "/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.pdf",
            title: "lattice_architecture_paper.pdf",
            source_type: "pdf",
            sensitivity: Sensitivity::Workspace,
            mtime_ns: 90,
            size_bytes: 600_000,
            content_hash: "h2",
            chunks: &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 20,
                text: "Composable, Semantic-Driven BI with Lattice. Technical Architecture Paper.".to_string(),
            }],
        })
        .unwrap();
        db.upsert_document(&DocumentUpsert {
            path: "/home/u/Projects/legend-lab/docs/paper/lattice_architecture_paper.tex",
            title: "lattice_architecture_paper.tex",
            source_type: "latex",
            sensitivity: Sensitivity::Workspace,
            mtime_ns: 90,
            size_bytes: 80_000,
            content_hash: "h3",
            chunks: &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 20,
                text: "\\title{Composable, Semantic-Driven BI with Lattice}".to_string(),
            }],
        })
        .unwrap();

        let hits = db
            .search_documents_hybrid("lattice_architecture_paper", Some(&q_vec), None, None, true, 5)
            .unwrap();
        assert!(hits.len() >= 3);
        assert!(
            hits[0].path.ends_with("lattice_architecture_paper.pdf"),
            "Expected exact stem .pdf paper #1, got {:?}",
            hits.iter().map(|h| (&h.path, h.score)).collect::<Vec<_>>()
        );
        assert!(hits[1].path.ends_with("lattice_architecture_paper.tex"));

        // Exact filename with extension must put `.tex` #1.
        let tex_hits = db
            .search_documents_hybrid(
                "lattice_architecture_paper.tex",
                Some(&q_vec),
                None,
                None,
                true,
                5,
            )
            .unwrap();
        assert!(tex_hits[0].path.ends_with("lattice_architecture_paper.tex"));

        let _ = std::fs::remove_file(&tmp);
    }
}
