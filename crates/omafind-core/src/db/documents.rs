//! Document & chunk CRUD, FTS5 search, chunk embeddings, and hybrid RRF search.

use super::hybrid::{fuse_hybrid_hits, passes_vector_gate};
use super::query::{
    build_fts_match, build_fts_match_for_terms, center_snippet, count_matched_terms, escape_like,
    extract_priority_terms, extract_search_terms, trim_snippet,
};
use super::{DocumentHit, IndexDb};
use crate::chunker::ChunkInput;
use crate::policy::Sensitivity;
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use crate::vector::{cosine_similarity, decode_f32_blob};
use rusqlite::{params, params_from_iter, types::Value, OptionalExtension};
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

    pub fn upsert_document(&mut self, doc: &DocumentUpsert<'_>) -> Result<(), String> {
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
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

        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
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
            .query_map(params![limit.clamp(1, 200) as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn set_chunk_embedding(&self, chunk_id: i64, embedding_blob: &[u8]) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE chunks SET embedding = ?1 WHERE id = ?2",
                params![embedding_blob, chunk_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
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

        if query.trim().is_empty() {
            return self.recent_documents(path_prefix, file_types, allow_private, clamped_limit);
        }

        let Some(strict_match) = build_fts_match(query, false) else {
            return self.recent_documents(path_prefix, file_types, allow_private, clamped_limit);
        };

        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);
        let mut by_path: HashMap<String, DocumentHit> = HashMap::new();
        for mut hit in self.run_doc_fts_query(
            &strict_match,
            path_prefix,
            file_types,
            allow_private,
            clamped_limit,
        )? {
            hit.score += 2.0;
            by_path.insert(hit.path.clone(), hit);
        }

        if by_path.is_empty() && !priority_terms.is_empty() {
            if let Some(prio_match) = build_fts_match_for_terms(&priority_terms, false) {
                if prio_match != strict_match {
                    for mut hit in self.run_doc_fts_query(
                        &prio_match,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit,
                    )? {
                        hit.score += 1.5;
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        if by_path.len() < clamped_limit {
            if let Some(broad_match) = build_fts_match(query, true) {
                if broad_match != strict_match {
                    let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                    for hit in self.run_doc_fts_query(
                        &broad_match,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit * 2,
                    )? {
                        if count_matched_terms(&[&hit.title, &hit.path, &hit.snippet], &terms)
                            >= min_terms
                        {
                            by_path.entry(hit.path.clone()).or_insert(hit);
                        }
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
                    h.score += (title_matches as f64) * 2.0;
                }
                if prio_title_matches >= 1 {
                    h.score += (prio_title_matches as f64) * 4.0;
                }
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
        let fts_hits =
            self.search_documents(query, path_prefix, file_types, allow_private, clamped_limit * 2)?;
        let Some(q_vec) = query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };
        let terms = extract_search_terms(query);

        let mut vec_sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity, c.start_line, c.end_line, c.text, c.embedding
             FROM chunks c JOIN documents d ON d.id = c.doc_id
             WHERE c.embedding IS NOT NULL",
        );
        let mut bind: Vec<Value> = Vec::new();
        append_doc_filters(&mut vec_sql, &mut bind, path_prefix, file_types, allow_private);
        vec_sql.push_str(" ORDER BY d.mtime_ns DESC LIMIT 2000");

        let mut stmt = self.conn.prepare(&vec_sql).map_err(|e| e.to_string())?;
        let mut by_path: HashMap<String, DocumentHit> = fts_hits
            .iter()
            .map(|h| (h.path.clone(), h.clone()))
            .collect();
        let mut best_vec_sim: HashMap<String, f32> = HashMap::new();
        let mut vec_scored: Vec<(String, f32)> = Vec::new();

        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, Vec<u8>>(7)?,
                ))
            })
            .map_err(|e| e.to_string())?;

        for row_res in rows {
            let (path, title, source_type, sensitivity, start_line, end_line, text, blob) =
                row_res.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if passes_vector_gate(sim, by_path.contains_key(&path)) {
                vec_scored.push((path.clone(), sim));
                let prev_best = best_vec_sim.get(&path).copied().unwrap_or(-1.0);
                // Keep the highest-similarity chunk for documents not already matched by FTS.
                if sim > prev_best {
                    best_vec_sim.insert(path.clone(), sim);
                    let hit = DocumentHit {
                        path: path.clone(),
                        title,
                        source_type,
                        sensitivity,
                        start_line: start_line as usize,
                        end_line: end_line as usize,
                        snippet: center_snippet(&redact_secrets(&text), &terms, 700),
                        score: sim as f64,
                    };
                    by_path.entry(path).or_insert(hit);
                }
            }
        }

        Ok(fuse_hybrid_hits(
            fts_hits,
            vec_scored,
            by_path,
            clamped_limit,
            |h| h.path.clone(),
            |h, score| h.score = score,
        ))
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
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let mut by_path: HashMap<String, DocumentHit> = HashMap::new();

        let mut chunk_sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity, c.start_line, c.end_line,
                    snippet(chunks_fts, 0, '[', ']', ' ... ', 36) AS snip,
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
                let snip: String = row.get(6)?;
                let full_chunk: String = row.get(7)?;
                let bm25_rank: f64 = row.get(8)?;
                let best_text = if !snip.trim().is_empty() {
                    snip
                } else {
                    full_chunk
                };
                Ok(DocumentHit {
                    path: row.get(0)?,
                    title: row.get(1)?,
                    source_type: row.get(2)?,
                    sensitivity: row.get(3)?,
                    start_line: row.get::<_, i64>(4)? as usize,
                    end_line: row.get::<_, i64>(5)? as usize,
                    snippet: trim_snippet(&redact_secrets(&best_text), 1100),
                    score: (-bm25_rank).max(0.01),
                })
            })
            .map_err(|e| e.to_string())?;

        for hit_res in rows {
            let hit = hit_res.map_err(|e| e.to_string())?;
            by_path.entry(hit.path.clone()).or_insert(hit);
        }

        let mut title_sql = String::from(
            "SELECT d.path, d.title, d.source_type, d.sensitivity,
                    COALESCE(c.start_line, 1), COALESCE(c.end_line, 1),
                    COALESCE(c.text, ''), bm25(documents_fts, 4.0, 2.0) AS rank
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
                let first_chunk: String = row.get(6)?;
                let bm25_rank: f64 = row.get(7)?;
                Ok(DocumentHit {
                    path: row.get(0)?,
                    title: row.get(1)?,
                    source_type: row.get(2)?,
                    sensitivity: row.get(3)?,
                    start_line: row.get::<_, i64>(4)? as usize,
                    end_line: row.get::<_, i64>(5)? as usize,
                    snippet: trim_snippet(&redact_secrets(&first_chunk), 600),
                    score: (-bm25_rank).max(0.05) + 3.0,
                })
            })
            .map_err(|e| e.to_string())?;

        for hit_res in trows {
            let hit = hit_res.map_err(|e| e.to_string())?;
            by_path
                .entry(hit.path.clone())
                .and_modify(|existing| {
                    existing.score = existing.score.max(hit.score) + 3.0;
                })
                .or_insert(hit);
        }

        let mut ranked: Vec<DocumentHit> = by_path.into_values().collect();
        ranked.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(limit);
        Ok(ranked)
    }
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
