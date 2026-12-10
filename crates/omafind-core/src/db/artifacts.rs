//! Saved chats & created artifacts index (CRUD, embeddings, and hybrid RRF search).

use super::hybrid::{fuse_hybrid_hits, passes_vector_gate};
use super::query::{
    build_fts_match, build_fts_match_for_terms, center_snippet, count_matched_terms,
    extract_priority_terms, extract_search_terms,
};
use super::{ArtifactHit, IndexDb};
use crate::policy::Sensitivity;
use crate::redact::redact_secrets;
use crate::vector::{cosine_similarity, decode_f32_blob};
use rusqlite::params;
use std::collections::HashMap;

impl IndexDb {
    pub fn upsert_artifact(
        &self,
        id: &str,
        kind: &str,
        title: &str,
        body_text: &str,
        updated_at: i64,
        sensitivity: Sensitivity,
    ) -> Result<(), String> {
        let clean_title = redact_secrets(title);
        let clean_body = redact_secrets(body_text);
        self.conn
            .execute(
                "INSERT INTO artifacts (id, kind, title, body_text, updated_at, sensitivity)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(id) DO UPDATE SET
                    kind = excluded.kind,
                    title = excluded.title,
                    body_text = excluded.body_text,
                    updated_at = excluded.updated_at,
                    sensitivity = excluded.sensitivity,
                    embedding = CASE
                        WHEN excluded.title != artifacts.title OR excluded.body_text != artifacts.body_text
                        THEN NULL
                        ELSE artifacts.embedding
                    END",
                params![id, kind, clean_title, clean_body, updated_at, sensitivity.as_str()],
            )
            .map_err(|e| format!("Failed upserting artifact: {e}"))?;
        Ok(())
    }

    pub fn delete_artifact(&self, id: &str) -> Result<usize, String> {
        self.conn
            .execute("DELETE FROM artifacts WHERE id = ?1", params![id])
            .map_err(|e| format!("Failed deleting artifact: {e}"))
    }

    pub fn list_artifacts_missing_embeddings(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, title || '\n' || body_text
                 FROM artifacts
                 WHERE embedding IS NULL
                 ORDER BY updated_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 100) as i64], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn set_artifact_embedding(&self, id: &str, embedding_blob: &[u8]) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE artifacts SET embedding = ?1 WHERE id = ?2",
                params![embedding_blob, id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn run_artifact_fts(&self, fts_match: &str, limit: usize) -> Result<Vec<ArtifactHit>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT a.id, a.kind, a.title, a.body_text, a.sensitivity, a.updated_at,
                        bm25(artifacts_fts, 4.0, 1.0) AS rank
                 FROM artifacts_fts
                 JOIN artifacts a ON a.rowid = artifacts_fts.rowid
                 WHERE artifacts_fts MATCH ?1
                 ORDER BY rank ASC, a.updated_at DESC
                 LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![fts_match, limit as i64], |r| {
                Ok(ArtifactHit {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    title: r.get(2)?,
                    snippet: redact_secrets(&r.get::<_, String>(3)?),
                    sensitivity: r.get(4)?,
                    updated_at: r.get(5)?,
                    score: -r.get::<_, f64>(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn search_artifacts_hybrid(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<ArtifactHit>, String> {
        let clamped_limit = limit.clamp(1, 30);
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);
        let mut fts_hits = match build_fts_match(query, false) {
            Some(strict) => {
                let mut h = self.run_artifact_fts(&strict, clamped_limit * 2)?;
                if h.is_empty() && !priority_terms.is_empty() {
                    if let Some(prio) = build_fts_match_for_terms(&priority_terms, false) {
                        if prio != strict {
                            h = self.run_artifact_fts(&prio, clamped_limit * 2)?;
                        }
                    }
                }
                if h.is_empty() {
                    if let Some(broad) = build_fts_match(query, true) {
                        if broad != strict {
                            let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                            h = self
                                .run_artifact_fts(&broad, clamped_limit * 2)?
                                .into_iter()
                                .filter(|a| {
                                    count_matched_terms(&[&a.title, &a.snippet], &terms)
                                        >= min_terms
                                })
                                .collect();
                        }
                    }
                }
                h
            }
            None => Vec::new(),
        };
        for h in &mut fts_hits {
            h.snippet = center_snippet(&h.snippet, &terms, 450);
        }

        let Some(q_vec) = query_vec.filter(|v| !v.is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };

        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, kind, title, body_text, sensitivity, updated_at, embedding
                 FROM artifacts WHERE embedding IS NOT NULL
                 ORDER BY updated_at DESC LIMIT 1000",
            )
            .map_err(|e| e.to_string())?;

        let mut by_id: HashMap<String, ArtifactHit> =
            fts_hits.iter().map(|a| (a.id.clone(), a.clone())).collect();
        let mut vec_scored: Vec<(String, f32)> = Vec::new();
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, Vec<u8>>(6)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        for r in rows {
            let (id, kind, title, body, sensitivity, updated_at, blob) =
                r.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if passes_vector_gate(sim, by_id.contains_key(&id)) {
                vec_scored.push((id.clone(), sim));
                by_id.entry(id.clone()).or_insert_with(|| ArtifactHit {
                    id,
                    kind,
                    title,
                    snippet: center_snippet(&redact_secrets(&body), &terms, 450),
                    sensitivity,
                    updated_at,
                    score: sim as f64,
                });
            }
        }

        Ok(fuse_hybrid_hits(
            fts_hits,
            vec_scored,
            by_id,
            clamped_limit,
            |h| h.id.clone(),
            |h, score| h.score = score,
        ))
    }
}
