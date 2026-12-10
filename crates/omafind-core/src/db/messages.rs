//! Message CRUD, FTS5/hybrid search, threading, archiving, generic connector queries, and resanitization.

use super::hybrid::{fuse_hybrid_hits, passes_vector_gate};
use super::query::{
    build_fts_match, build_fts_match_exact, build_fts_match_for_terms,
    build_fts_match_for_terms_exact, center_snippet, count_matched_terms, escape_like,
    extract_priority_terms, extract_search_terms, trim_snippet,
};
use super::{IndexDb, MessageHit, MessageInput, MessageRecord};
use crate::redact::redact_secrets;
use crate::vector::{cosine_similarity, decode_f32_blob};
use rusqlite::{params, params_from_iter, types::Value, OptionalExtension};
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct MessageFilter<'a> {
    pub connector: Option<&'a str>,
    pub sender: Option<&'a str>,
    pub since_ts: Option<i64>,
    pub archived: Option<bool>,
    pub allow_private: bool,
    pub limit: usize,
}

impl IndexDb {
    /// Re-scrubs previously indexed message headers and bodies to strip newly filtered
    /// HTML filler characters and rebuilds `messages_fts` if any rows changed.
    pub fn resanitize_messages(&mut self) -> Result<usize, String> {
        let dirty = {
            let mut stmt = self
                .conn
                .prepare("SELECT id, sender, subject, body_text FROM messages")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                })
                .map_err(|e| e.to_string())?;

            let mut out = Vec::new();
            for row_res in rows {
                let (id, sender, subject, body) = row_res.map_err(|e| e.to_string())?;
                let clean_sender = redact_secrets(&sender);
                let clean_subject = redact_secrets(&subject);
                let clean_body = redact_secrets(&body)
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if clean_sender != sender || clean_subject != subject || clean_body != body {
                    out.push((id, clean_sender, clean_subject, clean_body));
                }
            }
            out
        };

        if dirty.is_empty() {
            return Ok(0);
        }

        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        {
            let mut upd = tx
                .prepare("UPDATE messages SET sender = ?1, subject = ?2, body_text = ?3 WHERE id = ?4")
                .map_err(|e| e.to_string())?;
            for (id, s, subj, b) in &dirty {
                upd.execute(params![s, subj, b, id])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')", [])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;
        Ok(dirty.len())
    }

    pub fn upsert_messages_batch(&mut self, messages: &[MessageInput]) -> Result<usize, String> {
        if messages.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        let mut count = 0usize;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO messages (id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json, archived)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                     ON CONFLICT(id) DO UPDATE SET
                        chat_or_folder = excluded.chat_or_folder,
                        thread_id = excluded.thread_id,
                        sender = excluded.sender,
                        recipients_json = excluded.recipients_json,
                        subject = excluded.subject,
                        sent_at = excluded.sent_at,
                        sensitivity = excluded.sensitivity,
                        body_text = excluded.body_text,
                        attachments_json = excluded.attachments_json,
                        archived = MAX(messages.archived, excluded.archived)",
                )
                .map_err(|e| e.to_string())?;

            for m in messages {
                let recipients_json =
                    serde_json::to_string(&m.recipients).unwrap_or_else(|_| "[]".into());
                let attachments_json =
                    serde_json::to_string(&m.attachments).unwrap_or_else(|_| "[]".into());
                stmt.execute(params![
                    &m.id,
                    &m.connector,
                    &m.chat_or_folder,
                    &m.thread_id,
                    &redact_secrets(&m.sender),
                    &recipients_json,
                    &redact_secrets(&m.subject),
                    m.sent_at,
                    m.sensitivity.as_str(),
                    &redact_secrets(&m.body_text),
                    &attachments_json,
                    if m.archived { 1 } else { 0 },
                ])
                .map_err(|e| e.to_string())?;
                count += 1;
            }
        }
        // Incrementally keep `contact_identities` fresh on every message batch upsert.
        {
            let mut cstmt = tx
                .prepare(
                    "INSERT INTO contact_identities
                        (connector, raw_value, display_name, email_addr, local_part, compact_key, msg_count, last_seen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, ?7)
                     ON CONFLICT(connector, raw_value) DO UPDATE SET
                        msg_count = contact_identities.msg_count + 1,
                        last_seen = MAX(contact_identities.last_seen, excluded.last_seen)",
                )
                .map_err(|e| e.to_string())?;
            for m in messages {
                for raw in [m.sender.as_str(), m.chat_or_folder.as_str()] {
                    if raw == m.chat_or_folder.as_str() && m.connector != "whatsapp" {
                        continue;
                    }
                    let clean = raw.trim();
                    let lower = clean.to_ascii_lowercase();
                    if clean.is_empty()
                        || matches!(
                            lower.as_str(),
                            "me" | "you" | "unknown" | "inbox" | "sent" | "archive"
                        )
                    {
                        continue;
                    }
                    let p = super::contacts::parse_identity(clean);
                    let _ = cstmt.execute(params![
                        &m.connector,
                        clean,
                        &p.display_name,
                        &p.email_addr,
                        &p.local_part,
                        &p.compact_key,
                        m.sent_at,
                    ]);
                }
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(count)
    }

    /// Fetches deduplicated latest-per-thread messages matching ANY of the exact resolved
    /// contact sender/chat identifiers (used after cross-channel Contact Graph expansion).
    pub fn search_messages_by_senders(
        &self,
        senders: &[String],
        connector: Option<&str>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        if senders.is_empty() {
            return Ok(Vec::new());
        }
        let clamped_limit = limit.clamp(1, 50);
        let mut inner = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity, m.body_text, m.attachments_json,
                    ROW_NUMBER() OVER (PARTITION BY m.thread_id ORDER BY m.sent_at DESC, m.rowid DESC) AS rn
             FROM messages m
             WHERE 1=1",
        );
        let mut bind: Vec<Value> = Vec::new();
        if !allow_private {
            inner.push_str(" AND m.sensitivity != 'private_local'");
        }
        if let Some(c) = connector.map(str::trim).filter(|c| !c.is_empty() && *c != "all") {
            inner.push_str(" AND m.connector = ?");
            bind.push(Value::Text(c.to_string()));
        }
        let mut sender_clauses = Vec::new();
        for s in senders.iter().take(24) {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            sender_clauses.push("(LOWER(m.sender) = LOWER(?) OR LOWER(m.chat_or_folder) = LOWER(?))");
            bind.push(Value::Text(trimmed.to_string()));
            bind.push(Value::Text(trimmed.to_string()));
        }
        if sender_clauses.is_empty() {
            return Ok(Vec::new());
        }
        inner.push_str(&format!(" AND ({})", sender_clauses.join(" OR ")));

        let sql = format!(
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at, sensitivity, body_text, attachments_json
             FROM ({inner})
             WHERE rn = 1
             ORDER BY sent_at DESC
             LIMIT ?"
        );
        bind.push(Value::Integer(clamped_limit as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind.iter()), |row| {
                let body: String = row.get(8)?;
                let att_raw: String = row.get(9)?;
                let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
                Ok(MessageHit {
                    id: row.get(0)?,
                    connector: row.get(1)?,
                    chat_or_folder: row.get(2)?,
                    thread_id: row.get(3)?,
                    sender: row.get(4)?,
                    subject: row.get(5)?,
                    sent_at: row.get(6)?,
                    sensitivity: row.get(7)?,
                    snippet: trim_snippet(&body, 320),
                    attachments,
                    score: 10.0,
                    archived: false,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn search_messages_by_filter(
        &self,
        query: &str,
        filter: &MessageFilter<'_>,
    ) -> Result<Vec<MessageHit>, String> {
        let clamped_limit = filter.limit.clamp(1, 50);

        if query.trim().is_empty() {
            return self.recent_messages(filter, clamped_limit);
        }

        let Some(exact_match) = build_fts_match_exact(query, false) else {
            return self.recent_messages(filter, clamped_limit);
        };
        let strict_prefix_match = build_fts_match(query, false);

        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);

        // Strict Precision Tier 2a: Exact whole-word AND (zero prefix wildcards).
        let mut hits = self.run_msg_fts_query(&exact_match, filter, clamped_limit)?;

        // Tier 2b: Exact whole-word priority-entity AND (e.g. `AURORA` on multi-clause queries).
        if hits.is_empty() && !priority_terms.is_empty() {
            if let Some(prio_exact) = build_fts_match_for_terms_exact(&priority_terms, false) {
                if prio_exact != exact_match {
                    hits = self.run_msg_fts_query(&prio_exact, filter, clamped_limit * 2)?;
                }
            }
        }

        // Tier 3a: Prefix-wildcard AND (tokens >= 4 chars) only when exact tiers returned 0.
        if hits.is_empty() {
            if let Some(ref pref) = strict_prefix_match {
                if pref != &exact_match {
                    hits = self.run_msg_fts_query(pref, filter, clamped_limit)?;
                }
            }
        }
        if hits.is_empty() && !priority_terms.is_empty() {
            if let Some(prio_pref) = build_fts_match_for_terms(&priority_terms, false) {
                hits = self.run_msg_fts_query(&prio_pref, filter, clamped_limit * 2)?;
            }
        }

        // Tier 3b: Broad OR fallback with minimum term coverage + strict relative score-gap cutoff
        // so low-confidence stragglers never leak into top results.
        if hits.is_empty() {
            if let Some(broad_match) = build_fts_match(query, true) {
                if Some(&broad_match) != strict_prefix_match.as_ref() {
                    let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                    let mut broad: Vec<MessageHit> = self
                        .run_msg_fts_query(&broad_match, filter, clamped_limit * 2)?
                        .into_iter()
                        .filter(|h| {
                            count_matched_terms(
                                &[&h.subject, &h.sender, &h.chat_or_folder, &h.snippet],
                                &terms,
                            ) >= min_terms
                        })
                        .collect();
                    let top = broad.iter().map(|h| h.score).fold(0.0_f64, f64::max);
                    if top > 0.0 {
                        let floor = top * 0.72;
                        broad.retain(|h| h.score >= floor);
                    }
                    broad.truncate(clamped_limit);
                    hits = broad;
                }
            }
        }

        // Re-rank lexical hits so matches in sender/subject and matches on priority entity
        // terms + additional query terms rise cleanly to the top.
        for h in &mut hits {
            let header = format!("{} {}", h.sender, h.subject).to_ascii_lowercase();
            let header_hits = terms.iter().filter(|t| header.contains(t.as_str())).count();
            let prio_hits = priority_terms
                .iter()
                .filter(|t| {
                    header.contains(t.as_str()) || h.snippet.to_ascii_lowercase().contains(t.as_str())
                })
                .count();
            let extra_hits =
                count_matched_terms(&[&h.subject, &h.sender, &h.chat_or_folder, &h.snippet], &terms);
            h.score += (header_hits as f64) * 2.5 + (prio_hits as f64) * 4.0 + (extra_hits as f64) * 0.75;
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.sent_at.cmp(&a.sent_at))
        });
        hits.truncate(clamped_limit);
        Ok(hits)
    }

    pub fn search_messages_hybrid_by_filter(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        filter: &MessageFilter<'_>,
    ) -> Result<Vec<MessageHit>, String> {
        let clamped_limit = filter.limit.clamp(1, 50);
        let mut fts_filter = filter.clone();
        fts_filter.limit = clamped_limit * 2;
        let fts_hits = self.search_messages_by_filter(query, &fts_filter)?;
        let Some(q_vec) = query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };
        let terms = extract_search_terms(query);

        // Two-phase vector recall: scan only `(id, embedding)` without decrypting full
        // `body_text` for hundreds of non-matching emails, then hydrate only top winners.
        let mut vec_sql = String::from(
            "SELECT m.id, m.embedding FROM messages m WHERE m.embedding IS NOT NULL",
        );
        let mut bind: Vec<Value> = Vec::new();
        append_msg_filters(&mut vec_sql, &mut bind, filter, true);
        vec_sql.push_str(" ORDER BY m.sent_at DESC LIMIT 400");

        let mut stmt = self.conn.prepare(&vec_sql).map_err(|e| e.to_string())?;
        let mut by_id: HashMap<String, MessageHit> = fts_hits
            .iter()
            .map(|m| (m.id.clone(), m.clone()))
            .collect();
        let mut vec_scored: Vec<(String, f32)> = Vec::new();

        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
            })
            .map_err(|e| e.to_string())?;

        for row_res in rows {
            let (id, blob) = row_res.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if passes_vector_gate(sim, by_id.contains_key(&id)) {
                vec_scored.push((id, sim));
            }
        }
        drop(stmt);

        vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vec_scored.truncate(clamped_limit * 2);

        if !vec_scored.is_empty() {
            let mut hyd = self
                .conn
                .prepare(
                    "SELECT id, connector, chat_or_folder, thread_id, sender, subject,
                            sent_at, sensitivity, body_text, attachments_json, archived
                     FROM messages WHERE id = ?1",
                )
                .map_err(|e| e.to_string())?;
            for (id, sim) in &vec_scored {
                if by_id.contains_key(id) {
                    continue;
                }
                if let Some(hit) = hyd
                    .query_row(params![id], |row| {
                        let body: String = row.get(8)?;
                        let att_raw: String = row.get(9)?;
                        let attachments: Vec<String> =
                            serde_json::from_str(&att_raw).unwrap_or_default();
                        Ok(MessageHit {
                            id: row.get(0)?,
                            connector: row.get(1)?,
                            chat_or_folder: row.get(2)?,
                            thread_id: row.get(3)?,
                            sender: row.get(4)?,
                            subject: row.get(5)?,
                            sent_at: row.get(6)?,
                            sensitivity: row.get(7)?,
                            snippet: center_snippet(&redact_secrets(&body), &terms, 600),
                            attachments,
                            score: *sim as f64,
                            archived: row.get::<_, i64>(10)? != 0,
                        })
                    })
                    .optional()
                    .map_err(|e| e.to_string())?
                {
                    by_id.insert(id.clone(), hit);
                }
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

    pub fn get_thread(
        &self,
        thread_id: &str,
        allow_private: bool,
        max_messages: usize,
    ) -> Result<Vec<MessageRecord>, String> {
        let clamped = max_messages.clamp(1, 2000);
        let mut inner = String::from(
            "SELECT id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json, archived
             FROM messages
             WHERE thread_id = ?1",
        );
        if !allow_private {
            inner.push_str(" AND sensitivity != 'private_local'");
        }
        inner.push_str(" ORDER BY sent_at DESC, rowid DESC LIMIT ?2");
        let sql = format!("SELECT * FROM ({inner}) ORDER BY sent_at ASC");

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![thread_id, clamped as i64], |row| {
                let rec_raw: String = row.get(5)?;
                let att_raw: String = row.get(10)?;
                let archived_int: i64 = row.get(11)?;
                Ok(MessageRecord {
                    id: row.get(0)?,
                    connector: row.get(1)?,
                    chat_or_folder: row.get(2)?,
                    thread_id: row.get(3)?,
                    sender: row.get(4)?,
                    recipients: serde_json::from_str(&rec_raw).unwrap_or_default(),
                    subject: row.get(6)?,
                    sent_at: row.get(7)?,
                    sensitivity: row.get(8)?,
                    body_text: redact_secrets(&row.get::<_, String>(9)?),
                    attachments: serde_json::from_str(&att_raw).unwrap_or_default(),
                    archived: archived_int != 0,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn count_thread_messages(
        &self,
        thread_id: &str,
        allow_private: bool,
    ) -> Result<usize, String> {
        let sql = if allow_private {
            "SELECT COUNT(*) FROM messages WHERE thread_id = ?1"
        } else {
            "SELECT COUNT(*) FROM messages WHERE thread_id = ?1 AND sensitivity != 'private_local'"
        };
        self.conn
            .query_row(sql, params![thread_id], |r| r.get::<_, i64>(0))
            .map(|c| c as usize)
            .map_err(|e| e.to_string())
    }

    pub fn set_thread_archived(&self, thread_id: &str, archived: bool) -> Result<usize, String> {
        self.conn
            .execute(
                "UPDATE messages SET archived = ?1 WHERE thread_id = ?2 AND archived != ?1",
                params![if archived { 1 } else { 0 }, thread_id],
            )
            .map_err(|e| e.to_string())
    }

    pub fn list_messages_missing_embeddings(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, (subject || '\nFrom: ' || sender || '\n' || body_text) FROM messages
                 WHERE embedding IS NULL ORDER BY sent_at DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn set_message_embedding(&self, msg_id: &str, embedding_blob: &[u8]) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE messages SET embedding = ?1 WHERE id = ?2",
                params![embedding_blob, msg_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Generic connector/thread helpers (used by connectors without coupling DB to WA ID formats)
    // -------------------------------------------------------------------------

    /// Returns `(id, thread_id, sender, sent_at)` for the oldest message in each thread of `connector`.
    pub fn list_oldest_messages_per_thread(
        &self,
        connector: &str,
    ) -> Result<Vec<(String, String, String, i64)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, thread_id, sender, sent_at FROM (
                     SELECT id, thread_id, sender, sent_at,
                            ROW_NUMBER() OVER (PARTITION BY thread_id ORDER BY sent_at ASC, rowid ASC) AS rn
                     FROM messages
                     WHERE connector = ?1 AND sent_at > 0
                 )
                 WHERE rn = 1
                 ORDER BY sent_at DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![connector], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn count_connector_thread_messages(
        &self,
        connector: &str,
        thread_id: &str,
    ) -> Result<usize, String> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE connector = ?1 AND thread_id = ?2",
                params![connector, thread_id],
                |r| r.get::<_, i64>(0),
            )
            .map(|c| c as usize)
            .map_err(|e| e.to_string())
    }

    pub fn update_connector_thread_label(
        &self,
        connector: &str,
        thread_id: &str,
        new_label: &str,
    ) -> Result<usize, String> {
        let trimmed = new_label.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        self.conn
            .execute(
                "UPDATE messages SET chat_or_folder = ?1
                 WHERE connector = ?2 AND thread_id = ?3 AND chat_or_folder != ?1",
                params![trimmed, connector, thread_id],
            )
            .map_err(|e| e.to_string())
    }

    pub fn load_connector_archived_threads(
        &self,
        connector: &str,
    ) -> Result<Vec<(String, bool)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT thread_id, MAX(archived) FROM messages WHERE connector = ?1 GROUP BY thread_id",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![connector], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? != 0))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    fn recent_messages(
        &self,
        filter: &MessageFilter<'_>,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut inner = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity, m.body_text, m.attachments_json,
                    MAX(m.archived) OVER (PARTITION BY m.thread_id) AS thread_archived,
                    ROW_NUMBER() OVER (PARTITION BY m.thread_id ORDER BY m.sent_at DESC, m.rowid DESC) AS rn
             FROM messages m
             WHERE 1=1",
        );
        let mut bind: Vec<Value> = Vec::new();
        append_msg_filters(&mut inner, &mut bind, filter, false);
        let mut sql = format!(
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at, sensitivity, body_text, attachments_json, thread_archived
             FROM ({inner})
             WHERE rn = 1"
        );
        if let Some(arch) = filter.archived {
            sql.push_str(" AND thread_archived = ?");
            bind.push(Value::Integer(if arch { 1 } else { 0 }));
        }
        sql.push_str(" ORDER BY sent_at DESC LIMIT ?");
        bind.push(Value::Integer(limit as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let body: String = row.get(8)?;
                let att_raw: String = row.get(9)?;
                let archived_int: i64 = row.get(10)?;
                Ok(MessageHit {
                    id: row.get(0)?,
                    connector: row.get(1)?,
                    chat_or_folder: row.get(2)?,
                    thread_id: row.get(3)?,
                    sender: row.get(4)?,
                    subject: row.get(5)?,
                    sent_at: row.get(6)?,
                    sensitivity: row.get(7)?,
                    snippet: trim_snippet(&redact_secrets(&body), 500),
                    attachments: serde_json::from_str(&att_raw).unwrap_or_default(),
                    score: 1.0,
                    archived: archived_int != 0,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    fn run_msg_fts_query(
        &self,
        fts_expr: &str,
        filter: &MessageFilter<'_>,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut sql = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity,
                    snippet(messages_fts, 3, '[', ']', ' ... ', 36) AS snip,
                    m.body_text, m.attachments_json, bm25(messages_fts, 6.0, 10.0, 10.0, 1.0) AS rank,
                    m.archived
             FROM messages_fts
             JOIN messages m ON messages_fts.rowid = m.rowid
             WHERE messages_fts MATCH ?",
        );
        let mut bind: Vec<Value> = vec![Value::Text(fts_expr.to_string())];
        append_msg_filters(&mut sql, &mut bind, filter, true);
        sql.push_str(" ORDER BY rank ASC, m.sent_at DESC LIMIT ?");
        bind.push(Value::Integer((limit * 3) as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let snip: String = row.get(8)?;
                let body: String = row.get(9)?;
                let att_raw: String = row.get(10)?;
                let rank: f64 = row.get(11)?;
                let archived_int: i64 = row.get(12)?;
                let best = if !snip.trim().is_empty() { snip } else { body };
                Ok(MessageHit {
                    id: row.get(0)?,
                    connector: row.get(1)?,
                    chat_or_folder: row.get(2)?,
                    thread_id: row.get(3)?,
                    sender: row.get(4)?,
                    subject: row.get(5)?,
                    sent_at: row.get(6)?,
                    sensitivity: row.get(7)?,
                    snippet: trim_snippet(&redact_secrets(&best), 900),
                    attachments: serde_json::from_str(&att_raw).unwrap_or_default(),
                    score: (-rank).max(0.01),
                    archived: archived_int != 0,
                })
            })
            .map_err(|e| e.to_string())?;

        // Deduplicate by thread_id, keeping the highest-scoring (or most recent) message per thread.
        let mut by_thread: HashMap<String, MessageHit> = HashMap::new();
        for hit_res in rows {
            let hit = hit_res.map_err(|e| e.to_string())?;
            by_thread
                .entry(hit.thread_id.clone())
                .and_modify(|existing| {
                    if hit.sent_at > existing.sent_at && hit.score >= existing.score * 0.85 {
                        *existing = hit.clone();
                    }
                })
                .or_insert(hit);
        }
        let mut deduped: Vec<MessageHit> = by_thread.into_values().collect();
        deduped.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.sent_at.cmp(&a.sent_at))
        });
        deduped.truncate(limit);
        Ok(deduped)
    }
}

fn append_msg_filters(
    sql: &mut String,
    bind: &mut Vec<Value>,
    filter: &MessageFilter<'_>,
    include_archived: bool,
) {
    if !filter.allow_private {
        sql.push_str(" AND m.sensitivity != 'private_local'");
    }
    if include_archived {
        if let Some(arch) = filter.archived {
            sql.push_str(" AND m.archived = ?");
            bind.push(Value::Integer(if arch { 1 } else { 0 }));
        }
    }
    if let Some(conn) = filter.connector {
        let c = conn.trim();
        if !c.is_empty() && c != "all" {
            sql.push_str(" AND m.connector = ?");
            bind.push(Value::Text(c.to_string()));
        }
    }
    if let Some(s) = filter.sender {
        let clean = s.trim().to_ascii_lowercase();
        if !clean.is_empty() {
            let parts: Vec<&str> = clean.split_whitespace().collect();
            if parts.len() > 1 {
                let compact = parts.concat();
                let mut clauses = Vec::new();
                clauses.push(
                    "(LOWER(m.sender) LIKE ? ESCAPE '\\' OR LOWER(m.chat_or_folder) LIKE ? ESCAPE '\\')"
                        .to_string(),
                );
                let compact_pat = format!("%{}%", escape_like(&compact));
                bind.push(Value::Text(compact_pat.clone()));
                bind.push(Value::Text(compact_pat));

                let mut all_parts = Vec::new();
                for p in &parts {
                    all_parts.push(
                        "(LOWER(m.sender) LIKE ? ESCAPE '\\' OR LOWER(m.chat_or_folder) LIKE ? ESCAPE '\\')"
                            .to_string(),
                    );
                    let pat = format!("%{}%", escape_like(p));
                    bind.push(Value::Text(pat.clone()));
                    bind.push(Value::Text(pat));
                }
                clauses.push(format!("({})", all_parts.join(" AND ")));
                sql.push_str(&format!(" AND ({})", clauses.join(" OR ")));
            } else {
                sql.push_str(
                    " AND (LOWER(m.sender) LIKE ? ESCAPE '\\' OR LOWER(m.chat_or_folder) LIKE ? ESCAPE '\\')",
                );
                let pat = format!("%{}%", escape_like(&clean));
                bind.push(Value::Text(pat.clone()));
                bind.push(Value::Text(pat));
            }
        }
    }
    if let Some(ts) = filter.since_ts {
        sql.push_str(" AND m.sent_at >= ?");
        bind.push(Value::Integer(ts));
    }
}
