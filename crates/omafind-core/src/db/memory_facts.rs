//! Encrypted SQLCipher `memory_facts` episodic memory store (LightMem / SimpleMem).
//!
//! Stores canonical `(entity, fact_key) -> fact_value` entries with strict provenance
//! (`source_ref`, `source_date`) and privacy (`sensitivity`), superseding older facts
//! deterministically when newer dated evidence arrives and serving `<1ms` FTS5 recall.

use super::query::extract_search_terms;
use super::IndexDb;
use crate::agent::PersistedChatThread;
use crate::episodic::{
    extract_facts_from_chat_thread, extract_facts_from_document, extract_facts_from_message,
};
use crate::redact::redact_secrets;
use crate::util::{sha256_hex, unix_secs};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

pub const EPISODIC_CONSOLIDATE_MSG_CURSOR: &str = "episodic_consolidate_msg_ts";
pub const EPISODIC_CONSOLIDATE_DOC_CURSOR: &str = "episodic_consolidate_doc_mtime";
pub const EPISODIC_SLM_MSG_CURSOR: &str = "episodic_slm_msg_ts";

fn default_fact_kind() -> String {
    "fact".to_string()
}

fn default_confidence() -> f32 {
    1.0
}

fn default_extractor() -> String {
    "rule".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryFactRecord {
    pub id: String,
    pub entity: String,
    pub fact_key: String,
    pub fact_value: String,
    pub source_ref: String,
    pub source_date: i64,
    pub sensitivity: String,
    pub updated_at: i64,
    #[serde(default)]
    pub score: f64,
    #[serde(default = "default_fact_kind")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default = "default_extractor")]
    pub extractor: String,
}

#[derive(Debug, Clone)]
pub struct MemoryFactInput {
    pub entity: String,
    pub fact_key: String,
    pub fact_value: String,
    pub source_ref: String,
    pub source_date: i64,
    pub sensitivity: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryConsolidationStats {
    pub messages_scanned: usize,
    pub docs_scanned: usize,
    pub threads_scanned: usize,
    pub facts_upserted: usize,
    pub total_facts: usize,
}

fn canonical_fact_id(entity: &str, fact_key: &str) -> String {
    let key = format!(
        "{}|{}",
        entity.trim().to_ascii_lowercase(),
        fact_key.trim().to_ascii_lowercase()
    );
    format!("mf_{}", &sha256_hex(&key)[..16])
}

fn infer_fact_kind_and_valid_at(fact_key: &str, fact_value: &str, source_date: i64) -> (&'static str, Option<i64>) {
    let kl = fact_key.to_ascii_lowercase();
    let kind = if kl.contains("renewal")
        || kl.contains("deadline")
        || kl.contains("due")
        || kl.contains("delivery_date")
        || kl.contains("next_infusion")
        || kl.contains("appointment")
    {
        "deadline"
    } else if kl.contains("constraint") || kl.contains("preference") || kl.starts_with("note_") {
        "preference"
    } else if kl.contains("commitment") || kl.contains("promise") || kl.contains("action") {
        "commitment"
    } else if kl.contains("decision") {
        "decision"
    } else {
        "fact"
    };
    let valid_at = crate::episodic::extract_first_date_unix(fact_value, source_date);
    (kind, valid_at)
}

fn query_wants_historical_memory(query: &str) -> bool {
    let l = query.to_ascii_lowercase();
    [
        "originally",
        "before",
        "previous",
        "previously",
        "used to",
        "changed from",
        "history",
        "earlier",
        "old ",
    ]
    .iter()
    .any(|cue| l.contains(cue))
}

impl IndexDb {
    /// Upserts a canonical memory fact, superseding an existing slot ONLY if `source_date` is
    /// newer or equal (or from the exact same `source_ref`). Guarantees older documents never
    /// overwrite newer email facts while preserving historical superseded values bi-temporally.
    pub fn upsert_memory_fact(&self, input: &MemoryFactInput) -> Result<bool, String> {
        let (kind, valid_at) =
            infer_fact_kind_and_valid_at(&input.fact_key, &input.fact_value, input.source_date);
        self.upsert_memory_fact_bitemporal(input, kind, valid_at, 1.0, "rule")
    }

    /// Full bi-temporal upsert supporting explicit `kind` (`fact`/`preference`/`decision`/
    /// `commitment`/`deadline`), `valid_at` event timestamp, `confidence`, and `extractor`.
    /// When a newer fact supersedes an existing active slot with a different value, the previous
    /// fact is preserved as a historical record (`invalid_at = new.source_date`, `superseded_by = id`).
    pub fn upsert_memory_fact_bitemporal(
        &self,
        input: &MemoryFactInput,
        kind: &str,
        valid_at: Option<i64>,
        confidence: f32,
        extractor: &str,
    ) -> Result<bool, String> {
        let entity = redact_secrets(input.entity.trim());
        let fact_key = input.fact_key.trim().to_ascii_lowercase();
        let fact_value = redact_secrets(input.fact_value.trim());
        if entity.is_empty() || fact_key.is_empty() || fact_value.is_empty() {
            return Ok(false);
        }
        let id = canonical_fact_id(&entity, &fact_key);
        let existing: Option<(i64, String, String, String, Option<i64>, f32, String)> = self
            .conn
            .query_row(
                "SELECT source_date, source_ref, fact_value, kind, valid_at, confidence, sensitivity
                 FROM memory_facts WHERE id = ?1",
                params![&id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                    ))
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let now = unix_secs();
        if let Some((old_date, old_ref, old_val, old_kind, old_valid_at, old_conf, old_sens)) =
            existing
        {
            if input.source_date < old_date && old_ref != input.source_ref {
                return Ok(false);
            }
            if old_val == fact_value {
                if input.source_date == old_date && (valid_at.is_none() || valid_at == old_valid_at)
                {
                    return Ok(false);
                }
            } else if input.source_date >= old_date {
                // Preserve superseded historical state bi-temporally instead of destroying it.
                let hist_key = format!("{id}|{old_date}|{old_val}");
                let hist_id = format!("mf_hist_{}", &sha256_hex(&hist_key)[..14]);
                let _ = self.conn.execute(
                    "INSERT OR IGNORE INTO memory_facts
                        (id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at,
                         kind, valid_at, invalid_at, superseded_by, confidence, extractor)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        hist_id,
                        entity,
                        fact_key,
                        old_val,
                        old_ref,
                        old_date,
                        old_sens,
                        now,
                        old_kind,
                        old_valid_at,
                        input.source_date,
                        id,
                        old_conf,
                        "history",
                    ],
                );
            }
        }

        let norm_kind = match kind.trim().to_ascii_lowercase().as_str() {
            "preference" => "preference",
            "decision" => "decision",
            "commitment" => "commitment",
            "deadline" => "deadline",
            _ => "fact",
        };
        let norm_ext = if extractor.eq_ignore_ascii_case("slm") {
            "slm"
        } else {
            "rule"
        };
        let conf = confidence.clamp(0.1, 1.0);

        self.conn
            .execute(
                "INSERT INTO memory_facts
                    (id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at,
                     kind, valid_at, invalid_at, superseded_by, confidence, extractor, embedding, embed_version)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL, NULL, ?11, ?12, NULL, 0)
                 ON CONFLICT(id) DO UPDATE SET
                    entity = excluded.entity,
                    fact_key = excluded.fact_key,
                    fact_value = excluded.fact_value,
                    source_ref = excluded.source_ref,
                    source_date = excluded.source_date,
                    sensitivity = excluded.sensitivity,
                    updated_at = excluded.updated_at,
                    kind = excluded.kind,
                    valid_at = COALESCE(excluded.valid_at, memory_facts.valid_at),
                    invalid_at = NULL,
                    superseded_by = NULL,
                    confidence = excluded.confidence,
                    extractor = excluded.extractor,
                    embedding = NULL,
                    embed_version = 0",
                params![
                    id,
                    entity,
                    fact_key,
                    fact_value,
                    input.source_ref,
                    input.source_date,
                    input.sensitivity,
                    now,
                    norm_kind,
                    valid_at,
                    conf,
                    norm_ext,
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(true)
    }

    /// Searches consolidated episodic memory facts via FTS5 BM25 (`<1ms`), strictly enforcing
    /// `allow_private` and hiding superseded historical facts unless the query asks for history.
    pub fn search_memory_facts(
        &self,
        query: &str,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MemoryFactRecord>, String> {
        self.search_memory_facts_hybrid(query, None, allow_private, limit)
    }

    /// Hybrid (FTS5 BM25 + dense vector cosine RRF) bi-temporal episodic memory search.
    pub fn search_memory_facts_hybrid(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MemoryFactRecord>, String> {
        let want = limit.clamp(1, 20);
        let lim = (want * 2) as i64;
        let include_hist = query_wants_historical_memory(query);
        let hist_clause = if include_hist {
            ""
        } else {
            " AND f.invalid_at IS NULL"
        };
        let priv_clause = if allow_private {
            ""
        } else {
            " AND f.sensitivity != 'private_local'"
        };

        let mut fts_hits: Vec<MemoryFactRecord> = Vec::new();
        let terms = extract_search_terms(query);
        if !terms.is_empty() {
            let fts_q = terms
                .iter()
                .map(|t| format!("\"{}\"*", t.replace('"', "")))
                .collect::<Vec<_>>()
                .join(" OR ");
            if !fts_q.is_empty() {
                let sql = format!(
                    "SELECT f.id, f.entity, f.fact_key, f.fact_value, f.source_ref, f.source_date,
                            f.sensitivity, f.updated_at, -bm25(memory_facts_fts, 4.0, 2.0, 3.0) AS score,
                            f.kind, f.valid_at, f.invalid_at, f.superseded_by, f.confidence, f.extractor
                     FROM memory_facts_fts
                     JOIN memory_facts f ON f.rowid = memory_facts_fts.rowid
                     WHERE memory_facts_fts MATCH ?1{priv_clause}{hist_clause}
                     ORDER BY (f.invalid_at IS NOT NULL) ASC, score DESC, f.source_date DESC
                     LIMIT ?2"
                );
                let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
                let rows = stmt
                    .query_map(params![fts_q, lim], |row| {
                        Ok(MemoryFactRecord {
                            id: row.get(0)?,
                            entity: row.get(1)?,
                            fact_key: row.get(2)?,
                            fact_value: row.get(3)?,
                            source_ref: row.get(4)?,
                            source_date: row.get(5)?,
                            sensitivity: row.get(6)?,
                            updated_at: row.get(7)?,
                            score: row.get::<_, f64>(8).unwrap_or(0.0),
                            kind: row.get(9)?,
                            valid_at: row.get(10)?,
                            invalid_at: row.get(11)?,
                            superseded_by: row.get(12)?,
                            confidence: row.get(13)?,
                            extractor: row.get(14)?,
                        })
                    })
                    .map_err(|e| e.to_string())?;
                fts_hits = rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
            }
        }

        let Some(q_vec) = query_vec.filter(|v| !v.is_empty()) else {
            fts_hits.truncate(want);
            return Ok(fts_hits);
        };

        // Dense semantic recall over embedded memory facts (bounded scan, typically <500 rows -> <1ms).
        let vec_sql = format!(
            "SELECT f.id, f.entity, f.fact_key, f.fact_value, f.source_ref, f.source_date,
                    f.sensitivity, f.updated_at, f.kind, f.valid_at, f.invalid_at,
                    f.superseded_by, f.confidence, f.extractor, f.embedding
             FROM memory_facts f
             WHERE f.embedding IS NOT NULL{priv_clause}{hist_clause}
             ORDER BY f.updated_at DESC
             LIMIT 1000"
        );
        let mut by_id: std::collections::HashMap<String, MemoryFactRecord> = fts_hits
            .iter()
            .map(|r| (r.id.clone(), r.clone()))
            .collect();
        let mut vec_ranked: Vec<(String, f32)> = Vec::new();
        {
            let mut stmt = self.conn.prepare(&vec_sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |row| {
                    let blob: Vec<u8> = row.get(14)?;
                    Ok((
                        MemoryFactRecord {
                            id: row.get(0)?,
                            entity: row.get(1)?,
                            fact_key: row.get(2)?,
                            fact_value: row.get(3)?,
                            source_ref: row.get(4)?,
                            source_date: row.get(5)?,
                            sensitivity: row.get(6)?,
                            updated_at: row.get(7)?,
                            score: 0.0,
                            kind: row.get(8)?,
                            valid_at: row.get(9)?,
                            invalid_at: row.get(10)?,
                            superseded_by: row.get(11)?,
                            confidence: row.get(12)?,
                            extractor: row.get(13)?,
                        },
                        blob,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for r in rows {
                let (mut rec, blob) = r.map_err(|e| e.to_string())?;
                let sim = crate::vector::cosine_similarity_le_blob(q_vec, &blob);
                if sim >= 0.42 || by_id.contains_key(&rec.id) {
                    rec.score = sim as f64;
                    vec_ranked.push((rec.id.clone(), sim));
                    by_id.entry(rec.id.clone()).or_insert(rec);
                }
            }
        }

        if vec_ranked.is_empty() {
            fts_hits.truncate(want);
            return Ok(fts_hits);
        }
        vec_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let fts_ids: Vec<String> = fts_hits.iter().map(|r| r.id.clone()).collect();
        let vec_ids: Vec<String> = vec_ranked.iter().map(|(id, _)| id.clone()).collect();
        let fused = crate::vector::rrf_fuse_ids(&fts_ids, &vec_ids, want);
        let mut out = Vec::with_capacity(want);
        for (id, rrf_score) in fused.into_iter().take(want) {
            if let Some(mut rec) = by_id.remove(&id) {
                rec.score = rrf_score;
                out.push(rec);
            }
        }
        Ok(out)
    }

    /// Lists active facts missing dense embeddings for background embedding in `embedder.rs`.
    pub fn list_memory_facts_missing_embeddings(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, String)>, String> {
        let lim = limit.clamp(1, 500) as i64;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, (entity || ' — ' || fact_key || ': ' || fact_value)
                 FROM memory_facts
                 WHERE embedding IS NULL AND invalid_at IS NULL
                 ORDER BY updated_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![lim], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn set_memory_fact_embeddings_batch(
        &mut self,
        items: &[(String, Vec<u8>)],
    ) -> Result<usize, String> {
        if items.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let mut saved = 0usize;
        {
            let mut stmt = tx
                .prepare(
                    "UPDATE memory_facts SET embedding = ?1, embed_version = ?2 WHERE id = ?3",
                )
                .map_err(|e| e.to_string())?;
            for (id, blob) in items {
                saved += stmt
                    .execute(params![blob, super::schema::CURRENT_EMBED_VERSION, id])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(saved)
    }

    /// Lists active bi-temporal deadlines, renewals, and dated commitments within `[from_ts, to_ts]`
    /// for the proactive Daily Brief (`/brief`).
    pub fn list_upcoming_memory_deadlines(
        &self,
        from_ts: i64,
        to_ts: i64,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MemoryFactRecord>, String> {
        let lim = limit.clamp(1, 50) as i64;
        let priv_clause = if allow_private {
            ""
        } else {
            " AND sensitivity != 'private_local'"
        };
        let sql = format!(
            "SELECT id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at,
                    kind, valid_at, invalid_at, superseded_by, confidence, extractor
             FROM memory_facts
             WHERE invalid_at IS NULL
               AND valid_at IS NOT NULL
               AND valid_at >= ?1 AND valid_at <= ?2
               AND (kind IN ('deadline', 'commitment')
                    OR fact_key LIKE '%renewal%'
                    OR fact_key LIKE '%delivery%'
                    OR fact_key LIKE '%due%'
                    OR fact_key LIKE '%infusion%'
                    OR fact_key LIKE '%appointment%')
               {priv_clause}
             ORDER BY valid_at ASC
             LIMIT ?3"
        );
        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![from_ts, to_ts, lim], |row| {
                Ok(MemoryFactRecord {
                    id: row.get(0)?,
                    entity: row.get(1)?,
                    fact_key: row.get(2)?,
                    fact_value: row.get(3)?,
                    source_ref: row.get(4)?,
                    source_date: row.get(5)?,
                    sensitivity: row.get(6)?,
                    updated_at: row.get(7)?,
                    score: 0.0,
                    kind: row.get(8)?,
                    valid_at: row.get(9)?,
                    invalid_at: row.get(10)?,
                    superseded_by: row.get(11)?,
                    confidence: row.get(12)?,
                    extractor: row.get(13)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn list_personal_prose_messages_since(
        &self,
        since_ts: i64,
        limit: usize,
    ) -> Result<Vec<(String, String, String, String, i64, String)>, String> {
        // Only distill recent (last 30 days) high-signal personal prose so initial startup doesn't
        // crawl 100k historical emails with the local SLM.
        let floor_ts = since_ts.max(unix_secs().saturating_sub(30 * 86_400));
        let lim = limit.clamp(1, 10) as i64;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, subject, sender, COALESCE(NULLIF(search_body, ''), body_text) AS body,
                        sent_at, sensitivity
                 FROM messages
                 WHERE sent_at > ?1
                   AND mail_category NOT IN ('promo', 'newsletter', 'automated')
                   AND LENGTH(COALESCE(NULLIF(search_body, ''), body_text)) BETWEEN 45 AND 4000
                 ORDER BY sent_at ASC
                 LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![floor_ts, lim], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn list_memory_facts(&self, limit: usize) -> Result<Vec<MemoryFactRecord>, String> {
        let lim = limit.clamp(1, 200) as i64;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at,
                        kind, valid_at, invalid_at, superseded_by, confidence, extractor
                 FROM memory_facts
                 WHERE invalid_at IS NULL
                 ORDER BY source_date DESC, updated_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![lim], |row| {
                Ok(MemoryFactRecord {
                    id: row.get(0)?,
                    entity: row.get(1)?,
                    fact_key: row.get(2)?,
                    fact_value: row.get(3)?,
                    source_ref: row.get(4)?,
                    source_date: row.get(5)?,
                    sensitivity: row.get(6)?,
                    updated_at: row.get(7)?,
                    score: 0.0,
                    kind: row.get(8)?,
                    valid_at: row.get(9)?,
                    invalid_at: row.get(10)?,
                    superseded_by: row.get(11)?,
                    confidence: row.get(12)?,
                    extractor: row.get(13)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn memory_fact_count(&self) -> Result<usize, String> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM memory_facts WHERE invalid_at IS NULL",
                [],
                |r| r.get::<_, i64>(0),
            )
            .map(|n| n as usize)
            .map_err(|e| e.to_string())
    }

    /// Runs a bounded, zero-LLM offline episodic consolidation pass (LightMem / SimpleMem):
    /// scans non-promo personal messages, non-code workspace documents, and saved `chat_threads`,
    /// extracting canonical dated facts into `memory_facts` and advancing `kv_state` cursors.
    pub fn consolidate_episodic_memory(
        &self,
        max_messages: usize,
        max_docs: usize,
        max_threads: usize,
        full_rescan: bool,
    ) -> Result<MemoryConsolidationStats, String> {
        let mut stats = MemoryConsolidationStats::default();

        let msg_cursor: i64 = if full_rescan {
            0
        } else {
            self.get_kv(EPISODIC_CONSOLIDATE_MSG_CURSOR)?
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
        };
        let doc_cursor: i64 = if full_rescan {
            0
        } else {
            self.get_kv(EPISODIC_CONSOLIDATE_DOC_CURSOR)?
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0)
        };

        // 1. Personal / non-promo messages (ASC from cursor forward so historical rows are never
        //    skipped when the backlog exceeds `max_messages`).
        let msg_rows: Vec<(String, String, String, String, i64, String)> = {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT id, subject, sender, body_text, sent_at, sensitivity
                     FROM messages
                     WHERE sent_at > ?1
                       AND mail_category NOT IN ('promo', 'newsletter', 'automated')
                     ORDER BY sent_at ASC
                     LIMIT ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![msg_cursor, max_messages.clamp(1, 2000) as i64], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        };
        let mut max_seen_msg_ts = msg_cursor;
        // Wrap all fact upserts + cursor updates in a single IMMEDIATE transaction for atomicity
        // and to avoid per-fact SQLCipher fsync overhead.
        self.conn
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|e| e.to_string())?;
        let run_res: Result<(), String> = (|| {
            for (id, subj, sender, body, sent_at, sens) in &msg_rows {
                stats.messages_scanned += 1;
                if *sent_at > max_seen_msg_ts {
                    max_seen_msg_ts = *sent_at;
                }
                for fact in extract_facts_from_message(subj, sender, body, *sent_at, id, sens) {
                    if self.upsert_memory_fact(&fact)? {
                        stats.facts_upserted += 1;
                    }
                }
            }
            if max_seen_msg_ts > msg_cursor {
                let _ = self.set_kv(EPISODIC_CONSOLIDATE_MSG_CURSOR, &max_seen_msg_ts.to_string());
            }

            // 2. Non-code documents + structured `.json` records (ASC from cursor forward).
            let doc_rows: Vec<(String, String, String, i64, String, String)> = {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT d.path, d.title, d.source_type, d.mtime_ns, d.sensitivity, c.text
                         FROM documents d
                         JOIN chunks c ON c.doc_id = d.id AND c.chunk_index = 0
                         WHERE d.mtime_ns > ?1
                           AND (d.source_type != 'code' OR LOWER(d.path) LIKE '%.json')
                         ORDER BY d.mtime_ns ASC
                         LIMIT ?2",
                    )
                    .map_err(|e| e.to_string())?;
                let rows = stmt
                    .query_map(params![doc_cursor, max_docs.clamp(1, 10_000) as i64], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                        ))
                    })
                    .map_err(|e| e.to_string())?;
                rows.collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?
            };
            let mut max_seen_doc_mtime = doc_cursor;
            for (path, title, stype, mtime_ns, sens, content) in &doc_rows {
                stats.docs_scanned += 1;
                if *mtime_ns > max_seen_doc_mtime {
                    max_seen_doc_mtime = *mtime_ns;
                }
                let mtime_secs = (*mtime_ns / 1_000_000_000).max(0);
                for fact in extract_facts_from_document(path, title, stype, content, mtime_secs, sens)
                {
                    if self.upsert_memory_fact(&fact)? {
                        stats.facts_upserted += 1;
                    }
                }
            }
            if max_seen_doc_mtime > doc_cursor {
                let _ = self.set_kv(
                    EPISODIC_CONSOLIDATE_DOC_CURSOR,
                    &max_seen_doc_mtime.to_string(),
                );
            }

            // 3. Saved chat threads (`active_constraints` + explicit `"remember that ..."`).
            let thread_jsons = self.list_chat_threads(max_threads.clamp(1, 50))?;
            for raw in thread_jsons {
                if let Ok(thread) = serde_json::from_str::<PersistedChatThread>(&raw) {
                    stats.threads_scanned += 1;
                    for fact in extract_facts_from_chat_thread(&thread) {
                        if self.upsert_memory_fact(&fact)? {
                            stats.facts_upserted += 1;
                        }
                    }
                }
            }
            Ok(())
        })();
        match run_res {
            Ok(()) => {
                self.conn
                    .execute_batch("COMMIT")
                    .map_err(|e| e.to_string())?;
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }

        stats.total_facts = self.memory_fact_count()?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn memory_facts_supersession_fts_and_privacy_isolation() {
        let dir = tempdir().unwrap();
        let db = IndexDb::open_with_key(
            &dir.path().join("mem.db"),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        )
        .unwrap();

        // Newer email fact arrives first.
        let inserted = db
            .upsert_memory_fact(&MemoryFactInput {
                entity: "Jordan Mercer".into(),
                fact_key: "latest_cycle".into(),
                fact_value: "Cycle 16 (delivery 2026-12-07)".into(),
                source_ref: "msg:email-16".into(),
                source_date: 1_764_720_000, // 2026-12-03
                sensitivity: "private_local".into(),
            })
            .unwrap();
        assert!(inserted);

        // Older doc fact for the same slot MUST NOT overwrite the newer email fact.
        let overwritten = db
            .upsert_memory_fact(&MemoryFactInput {
                entity: "Jordan Mercer".into(),
                fact_key: "latest_cycle".into(),
                fact_value: "Cycle 15".into(),
                source_ref: "doc:old_notes.md".into(),
                source_date: 1_762_000_000,
                sensitivity: "workspace".into(),
            })
            .unwrap();
        assert!(!overwritten);

        // Workspace fact for another entity.
        db.upsert_memory_fact(&MemoryFactInput {
            entity: "CloudOne Hosting".into(),
            fact_key: "sla".into(),
            fact_value: "99.95%".into(),
            source_ref: "doc:vendor_contacts.json".into(),
            source_date: 1_764_000_000,
            sensitivity: "workspace".into(),
        })
        .unwrap();

        // Private search returns Cycle 16.
        let priv_hits = db.search_memory_facts("Jordan Mercer cycle", true, 5).unwrap();
        assert_eq!(priv_hits.len(), 1);
        assert!(priv_hits[0].fact_value.contains("Cycle 16"));

        // Non-private search MUST NOT leak private_local facts.
        let non_priv_hits = db.search_memory_facts("Jordan Mercer cycle", false, 5).unwrap();
        assert!(non_priv_hits.is_empty());

        // Non-private search still finds workspace facts.
        let ws_hits = db.search_memory_facts("CloudOne Hosting SLA", false, 5).unwrap();
        assert_eq!(ws_hits.len(), 1);
        assert_eq!(ws_hits[0].fact_value, "99.95%");

        // End-to-end consolidation SQL query against real documents/chunks/messages tables.
        db.conn
            .execute(
                "INSERT INTO documents (id, path, source_type, sensitivity, title, mtime_ns, size_bytes, content_hash, indexed_at)
                 VALUES (1, '/tmp/vendor_contacts.json', 'text', 'workspace', 'vendor_contacts.json', 1764000000000000000, 128, 'abc', 1764000000)",
                [],
            )
            .unwrap();
        db.conn
            .execute(
                "INSERT INTO chunks (doc_id, chunk_index, start_line, end_line, text)
                 VALUES (1, 0, 1, 10, '[{\"vendor\":\"Northstar Analytics\",\"contact\":\"Priya Nair\",\"sla\":\"99.90%\",\"renewal\":\"2027-01-31\"}]')",
                [],
            )
            .unwrap();
        let stats = db.consolidate_episodic_memory(50, 50, 10, true).unwrap();
        assert_eq!(stats.docs_scanned, 1);
        let ns = db.search_memory_facts("Northstar Analytics", false, 5).unwrap();
        assert!(!ns.is_empty(), "expected consolidated facts from vendor_contacts.json");

        // Bi-temporal supersession: updating a deadline preserves the previous date historically.
        let mut db_mut = db;
        db_mut
            .upsert_memory_fact_bitemporal(
                &MemoryFactInput {
                    entity: "Q2 Budget Review".into(),
                    fact_key: "review_date".into(),
                    fact_value: "2026-04-02".into(),
                    source_ref: "msg:m1".into(),
                    source_date: 1_774_000_000,
                    sensitivity: "workspace".into(),
                },
                "deadline",
                Some(1_775_131_200),
                0.92,
                "slm",
            )
            .unwrap();
        db_mut
            .upsert_memory_fact_bitemporal(
                &MemoryFactInput {
                    entity: "Q2 Budget Review".into(),
                    fact_key: "review_date".into(),
                    fact_value: "2026-04-14".into(),
                    source_ref: "msg:m2".into(),
                    source_date: 1_774_500_000,
                    sensitivity: "workspace".into(),
                },
                "deadline",
                Some(1_776_168_000),
                0.95,
                "slm",
            )
            .unwrap();
        // Default search returns only the active date (2026-04-14).
        let cur = db_mut
            .search_memory_facts("Q2 Budget Review", false, 5)
            .unwrap();
        assert_eq!(cur.len(), 1);
        assert_eq!(cur[0].fact_value, "2026-04-14");
        assert!(cur[0].invalid_at.is_none());

        // Historical query surfaces BOTH active and superseded original date (2026-04-02)!
        let hist = db_mut
            .search_memory_facts("what was Q2 Budget Review originally before?", false, 5)
            .unwrap();
        assert_eq!(hist.len(), 2);
        assert!(hist.iter().any(|f| f.fact_value == "2026-04-02" && f.invalid_at.is_some()));

        // Dense hybrid memory recall finds a zero-lexical-overlap fact via embedding.
        let missing = db_mut.list_memory_facts_missing_embeddings(10).unwrap();
        assert!(!missing.is_empty());
        let review_id = cur[0].id.clone();
        let v = crate::vector::encode_f32_blob(&[0.0, 1.0, 0.0, 0.0]);
        db_mut
            .set_memory_fact_embeddings_batch(&[(review_id, v)])
            .unwrap();
        let dense = db_mut
            .search_memory_facts_hybrid(
                "quarterly financial planning",
                Some(&[0.0, 1.0, 0.0, 0.0]),
                false,
                5,
            )
            .unwrap();
        assert!(dense.iter().any(|f| f.entity == "Q2 Budget Review"));
    }
}
