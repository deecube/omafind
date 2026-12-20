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

impl IndexDb {
    /// Upserts a canonical memory fact, superseding an existing slot ONLY if `source_date` is
    /// newer or equal (or from the exact same `source_ref`). Guarantees older documents never
    /// overwrite newer email facts.
    pub fn upsert_memory_fact(&self, input: &MemoryFactInput) -> Result<bool, String> {
        let entity = redact_secrets(input.entity.trim());
        let fact_key = input.fact_key.trim().to_ascii_lowercase();
        let fact_value = redact_secrets(input.fact_value.trim());
        if entity.is_empty() || fact_key.is_empty() || fact_value.is_empty() {
            return Ok(false);
        }
        let id = canonical_fact_id(&entity, &fact_key);
        let existing: Option<(i64, String, String)> = self
            .conn
            .query_row(
                "SELECT source_date, source_ref, fact_value FROM memory_facts WHERE id = ?1",
                params![&id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        if let Some((old_date, old_ref, old_val)) = existing {
            if input.source_date < old_date && old_ref != input.source_ref {
                return Ok(false);
            }
            if input.source_date == old_date && old_val == fact_value {
                return Ok(false);
            }
        }

        let now = unix_secs();
        self.conn
            .execute(
                "INSERT INTO memory_facts (id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(id) DO UPDATE SET
                    entity = excluded.entity,
                    fact_key = excluded.fact_key,
                    fact_value = excluded.fact_value,
                    source_ref = excluded.source_ref,
                    source_date = excluded.source_date,
                    sensitivity = excluded.sensitivity,
                    updated_at = excluded.updated_at",
                params![
                    id,
                    entity,
                    fact_key,
                    fact_value,
                    input.source_ref,
                    input.source_date,
                    input.sensitivity,
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(true)
    }

    /// Searches consolidated episodic memory facts via FTS5 BM25 (`<1ms`), strictly enforcing
    /// `allow_private` so `private_local` facts never leak into cloud/workspace contexts.
    pub fn search_memory_facts(
        &self,
        query: &str,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MemoryFactRecord>, String> {
        let lim = limit.clamp(1, 20) as i64;
        let terms = extract_search_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let fts_q = terms
            .iter()
            .map(|t| format!("\"{}\"*", t.replace('"', "")))
            .collect::<Vec<_>>()
            .join(" OR ");
        if fts_q.is_empty() {
            return Ok(Vec::new());
        }
        let sql = if allow_private {
            "SELECT f.id, f.entity, f.fact_key, f.fact_value, f.source_ref, f.source_date, f.sensitivity, f.updated_at,
                    -bm25(memory_facts_fts, 4.0, 2.0, 3.0) AS score
             FROM memory_facts_fts
             JOIN memory_facts f ON f.rowid = memory_facts_fts.rowid
             WHERE memory_facts_fts MATCH ?1
             ORDER BY score DESC, f.source_date DESC
             LIMIT ?2"
        } else {
            "SELECT f.id, f.entity, f.fact_key, f.fact_value, f.source_ref, f.source_date, f.sensitivity, f.updated_at,
                    -bm25(memory_facts_fts, 4.0, 2.0, 3.0) AS score
             FROM memory_facts_fts
             JOIN memory_facts f ON f.rowid = memory_facts_fts.rowid
             WHERE memory_facts_fts MATCH ?1 AND f.sensitivity != 'private_local'
             ORDER BY score DESC, f.source_date DESC
             LIMIT ?2"
        };
        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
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
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn list_memory_facts(&self, limit: usize) -> Result<Vec<MemoryFactRecord>, String> {
        let lim = limit.clamp(1, 200) as i64;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, entity, fact_key, fact_value, source_ref, source_date, sensitivity, updated_at
                 FROM memory_facts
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
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn memory_fact_count(&self) -> Result<usize, String> {
        self.conn
            .query_row("SELECT COUNT(*) FROM memory_facts", [], |r| {
                r.get::<_, i64>(0)
            })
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
    }
}
