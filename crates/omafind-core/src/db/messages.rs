//! Message CRUD, FTS5/hybrid search, threading, archiving, generic connector queries, and resanitization.

use super::hybrid::{fuse_hybrid_hits, passes_vector_gate};
use super::query::{
    build_fts_match, build_fts_match_exact, build_fts_match_for_terms,
    build_fts_match_for_terms_exact, center_snippet, count_matched_terms, escape_like,
    extract_priority_terms, extract_search_terms, trim_snippet,
};
use super::{IndexDb, MessageHit, MessageInput, MessageRecord};
use crate::redact::redact_secrets;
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
                let html_cleaned = if crate::email_html::looks_like_raw_html(&body) {
                    crate::email_html::html_to_text(&body)
                } else {
                    body.clone()
                };
                let clean_body =
                    crate::email_html::normalize_whitespace(&redact_secrets(&html_cleaned));
                if clean_sender != sender || clean_subject != subject || clean_body != body {
                    out.push((id, clean_sender, clean_subject, clean_body));
                }
            }
            out
        };

        if dirty.is_empty() {
            return Ok(0);
        }

        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        {
            let mut upd = tx
                .prepare("UPDATE messages SET sender = ?1, subject = ?2, body_text = ?3, embedding = NULL WHERE id = ?4")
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

    /// Returns email message IDs for `account_name` whose stored `body_text` is raw HTML that hit
    /// the 16,000-character truncation cap during an earlier sync and should be re-fetched cleanly
    /// from IMAP to recover the full article text.
    pub fn list_truncated_raw_html_email_ids(
        &self,
        account_name: &str,
    ) -> Result<std::collections::HashSet<String>, String> {
        let prefix = format!("email:{account_name}:%");
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, body_text FROM messages
                 WHERE connector = 'email'
                   AND id LIKE ?1
                   AND length(body_text) >= 15900
                   AND body_text LIKE '%...'",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![&prefix], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| e.to_string())?;
        let mut ids = std::collections::HashSet::new();
        for row_res in rows {
            let (id, body) = row_res.map_err(|e| e.to_string())?;
            if crate::email_html::looks_like_raw_html(&body) {
                ids.insert(id);
            }
        }
        Ok(ids)
    }

    /// Sanitizes any already-indexed email rows whose `body_text` contains raw HTML/CSS, clears
    /// their stale embeddings so semantic search re-indexes clean prose, and rebuilds `messages_fts`.
    pub fn repair_raw_html_email_bodies(&mut self) -> Result<usize, String> {
        let dirty: Vec<(String, String)> = {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT id, body_text FROM messages
                     WHERE connector = 'email'
                       AND (body_text LIKE '%<!DOCTYPE%'
                            OR body_text LIKE '%<html%'
                            OR body_text LIKE '%<HTML%'
                            OR body_text LIKE '%<style%'
                            OR body_text LIKE '%<STYLE%'
                            OR body_text LIKE '%<head%'
                            OR body_text LIKE '%<table%'
                            OR body_text LIKE '%<div %')",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            for row_res in rows {
                let (id, body) = row_res.map_err(|e| e.to_string())?;
                if crate::email_html::looks_like_raw_html(&body) {
                    let cleaned = redact_secrets(&crate::email_html::html_to_text(&body));
                    if cleaned != body {
                        out.push((id, cleaned));
                    }
                }
            }
            out
        };
        if dirty.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        {
            let mut upd = tx
                .prepare("UPDATE messages SET body_text = ?1, embedding = NULL WHERE id = ?2")
                .map_err(|e| e.to_string())?;
            for (id, cleaned) in &dirty {
                upd.execute(params![cleaned, id])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')", [])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;
        Ok(dirty.len())
    }

    pub fn upsert_messages_batch(&mut self, messages: &[MessageInput]) -> Result<usize, String> {
        self.upsert_messages_with_envelopes(messages, &HashMap::new())
    }

    /// Atomically upserts messages alongside lossless RFC `EmailEnvelopeMeta` headers, running the
    /// calibrated 5-class classifier + online FTRL-Proximal weights at ingest time.
    pub fn upsert_messages_with_envelopes(
        &mut self,
        messages: &[MessageInput],
        envelopes: &HashMap<String, super::envelope::EmailEnvelopeMeta>,
    ) -> Result<usize, String> {
        if messages.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let affinities = super::mail_triage::load_affinity_map_conn(&tx);
        let ftrl = super::preference_model::FtrlModelCache::load(&tx);
        let mut count = 0usize;
        let mut newly_inserted_contacts: Vec<(String, String, i64)> = Vec::new();
        {
            let mut exists_stmt = tx
                .prepare("SELECT 1 FROM messages WHERE id = ?1")
                .map_err(|e| e.to_string())?;
            let mut stmt = tx
                .prepare(
                    "INSERT INTO messages (id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json, archived, mail_category, category_reason, envelope_json, is_read)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
                     ON CONFLICT(id) DO UPDATE SET
                        chat_or_folder = CASE
                            WHEN excluded.archived = 1 AND messages.archived = 0 THEN messages.chat_or_folder
                            ELSE excluded.chat_or_folder
                        END,
                        thread_id = excluded.thread_id,
                        sender = excluded.sender,
                        recipients_json = excluded.recipients_json,
                        subject = excluded.subject,
                        sent_at = excluded.sent_at,
                        sensitivity = excluded.sensitivity,
                        body_text = excluded.body_text,
                        attachments_json = excluded.attachments_json,
                        archived = CASE
                            WHEN excluded.archived = 0 THEN 0
                            ELSE messages.archived
                        END,
                        mail_category = excluded.mail_category,
                        category_reason = excluded.category_reason,
                        envelope_json = CASE
                            WHEN excluded.envelope_json != '{}' THEN excluded.envelope_json
                            ELSE messages.envelope_json
                        END,
                        is_read = CASE
                            WHEN excluded.envelope_json != '{}' THEN excluded.is_read
                            ELSE messages.is_read
                        END,
                        embedding = CASE
                            WHEN excluded.body_text != messages.body_text OR excluded.subject != messages.subject
                            THEN NULL
                            ELSE messages.embedding
                        END",
                )
                .map_err(|e| e.to_string())?;

            for m in messages {
                let existed = exists_stmt
                    .query_row(params![&m.id], |_| Ok(()))
                    .optional()
                    .map_err(|e| e.to_string())?
                    .is_some();
                let clean_chat = redact_secrets(&m.chat_or_folder);
                let clean_sender = redact_secrets(&m.sender);
                let clean_subject = redact_secrets(&m.subject);
                let clean_body = redact_secrets(&m.body_text);
                let recipients_json =
                    serde_json::to_string(&m.recipients).unwrap_or_else(|_| "[]".into());
                let attachments_json =
                    serde_json::to_string(&m.attachments).unwrap_or_else(|_| "[]".into());
                let env_opt = envelopes.get(&m.id);
                let env_json = env_opt
                    .map(super::envelope::EmailEnvelopeMeta::to_json)
                    .unwrap_or_else(|| "{}".into());
                let (mail_cat, cat_reason) = if m.connector == "email" {
                    let default_env = super::envelope::EmailEnvelopeMeta::default();
                    let env_ref = env_opt.unwrap_or(&default_env);
                    let outcome = super::preference_model::classify_email_calibrated(
                        &affinities,
                        &ftrl,
                        &clean_sender,
                        &clean_subject,
                        &clean_body,
                        &attachments_json,
                        &clean_chat,
                        env_ref,
                        super::preference_model::CorrespondentReciprocity::default(),
                    );
                    (outcome.category.as_str().to_string(), outcome.reason)
                } else {
                    (String::new(), String::new())
                };
                let is_read_flag: i64 = env_opt.map(|e| if e.imap_seen { 1 } else { 0 }).unwrap_or(1);
                stmt.execute(params![
                    &m.id,
                    &m.connector,
                    &clean_chat,
                    &m.thread_id,
                    &clean_sender,
                    &recipients_json,
                    &clean_subject,
                    m.sent_at,
                    m.sensitivity.as_str(),
                    &clean_body,
                    &attachments_json,
                    if m.archived { 1 } else { 0 },
                    &mail_cat,
                    &cat_reason,
                    &env_json,
                    is_read_flag,
                ])
                .map_err(|e| e.to_string())?;
                count += 1;
                let inc = if existed { 0i64 } else { 1i64 };
                newly_inserted_contacts.push((m.connector.clone(), clean_sender, (m.sent_at << 1) | inc));
                if m.connector == "whatsapp" {
                    newly_inserted_contacts.push((m.connector.clone(), clean_chat, (m.sent_at << 1) | inc));
                }
            }
        }
        // Incrementally keep `contact_identities` fresh using the exact sanitized strings stored in `messages`.
        {
            let mut cstmt = tx
                .prepare(
                    "INSERT INTO contact_identities
                        (connector, raw_value, display_name, email_addr, local_part, compact_key, msg_count, last_seen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, MAX(1, ?7), ?8)
                     ON CONFLICT(connector, raw_value) DO UPDATE SET
                        msg_count = contact_identities.msg_count + ?7,
                        last_seen = MAX(contact_identities.last_seen, excluded.last_seen)",
                )
                .map_err(|e| e.to_string())?;
            for (connector, raw_clean, packed) in newly_inserted_contacts {
                let sent_at = packed >> 1;
                let inc = packed & 1;
                let clean = raw_clean.trim();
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
                    &connector,
                    clean,
                    &p.display_name,
                    &p.email_addr,
                    &p.local_part,
                    &p.compact_key,
                    inc,
                    sent_at,
                ]);
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(count)
    }

    /// Stamps IMAP `(uid, uid_validity, is_read)` metadata onto synced email rows so subsequent
    /// archive / mark-read write-back avoids `UID SEARCH` round-trips whenever UIDVALIDITY matches.
    pub fn update_email_imap_uids(
        &mut self,
        rows: &[(String, u32, u32, bool)],
    ) -> Result<usize, String> {
        if rows.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let mut updated = 0usize;
        {
            let mut stmt = tx
                .prepare(
                    "UPDATE messages SET imap_uid = ?1, imap_uid_validity = ?2, is_read = ?3 WHERE id = ?4",
                )
                .map_err(|e| e.to_string())?;
            for (id, uid, uid_validity, seen) in rows {
                if *uid == 0 {
                    continue;
                }
                updated += stmt
                    .execute(params![
                        *uid as i64,
                        *uid_validity as i64,
                        if *seen { 1_i64 } else { 0_i64 },
                        id
                    ])
                    .unwrap_or(0);
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(updated)
    }

    /// Updates `envelope_json` on existing email rows during a fast zero-body RFC header sweep.
    pub fn update_email_envelopes_batch(
        &mut self,
        pairs: &[(String, super::envelope::EmailEnvelopeMeta)],
    ) -> Result<usize, String> {
        if pairs.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let mut updated = 0usize;
        {
            let mut stmt = tx
                .prepare("UPDATE messages SET envelope_json = ?1 WHERE id = ?2")
                .map_err(|e| e.to_string())?;
            for (id, env) in pairs {
                let json = env.to_json();
                updated += stmt
                    .execute(params![&json, id])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(updated)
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
        self.search_messages_by_senders_filtered(senders, connector, None, None, allow_private, limit)
    }

    pub fn search_messages_by_senders_filtered(
        &self,
        senders: &[String],
        connector: Option<&str>,
        since_ts: Option<i64>,
        archived: Option<bool>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        if senders.is_empty() {
            return Ok(Vec::new());
        }
        let clamped_limit = limit.clamp(1, 50);
        let mut inner = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity, m.body_text, m.attachments_json, m.archived, m.mail_category,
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
        if let Some(ts) = since_ts {
            inner.push_str(" AND m.sent_at >= ?");
            bind.push(Value::Integer(ts));
        }
        if let Some(arch) = archived {
            inner.push_str(" AND m.archived = ?");
            bind.push(Value::Integer(if arch { 1 } else { 0 }));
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
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at, sensitivity, body_text, attachments_json, archived, mail_category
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
                let archived_int: i64 = row.get(10)?;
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
                    snippet: trim_snippet(&redact_secrets(&body), 320),
                    attachments,
                    score: 10.0,
                    archived: archived_int != 0,
                    mail_category: row.get(11)?,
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

        // Pure stopword/filler query (e.g. typing `"can you find the"`): return empty immediately
        // instead of scanning recent messages while the user is still typing.
        let Some(exact_match) = build_fts_match_exact(query, false) else {
            return Ok(Vec::new());
        };
        let strict_prefix_match = build_fts_match(query, false);

        let terms = extract_search_terms(query);
        let priority_terms = extract_priority_terms(query);

        // Strict Precision Tier 2a: Exact whole-word AND (zero prefix wildcards).
        let mut hits = self.run_msg_fts_query(&exact_match, &terms, filter, clamped_limit)?;

        // Tier 2b: Exact whole-word priority-entity AND (e.g. `AURORA` on multi-clause queries).
        if hits.is_empty() && !priority_terms.is_empty() {
            if let Some(prio_exact) = build_fts_match_for_terms_exact(&priority_terms, false) {
                if prio_exact != exact_match {
                    hits =
                        self.run_msg_fts_query(&prio_exact, &terms, filter, clamped_limit * 2)?;
                }
            }
        }

        // Tier 3a: Prefix-wildcard AND (tokens >= 4 chars) only when exact tiers returned 0.
        if hits.is_empty() {
            if let Some(ref pref) = strict_prefix_match {
                if pref != &exact_match {
                    hits = self.run_msg_fts_query(pref, &terms, filter, clamped_limit)?;
                }
            }
        }
        if hits.is_empty() && !priority_terms.is_empty() {
            if let Some(prio_pref) = build_fts_match_for_terms(&priority_terms, false) {
                hits = self.run_msg_fts_query(&prio_pref, &terms, filter, clamped_limit * 2)?;
            }
        }

        // Tier 3b: Broad OR fallback with minimum term coverage + strict relative score-gap cutoff
        // so low-confidence stragglers never leak into top results.
        if hits.is_empty() {
            if let Some(broad_match) = build_fts_match(query, true) {
                if Some(&broad_match) != strict_prefix_match.as_ref() {
                    let min_terms = if terms.len() >= 3 { 2 } else { 1 };
                    let mut broad: Vec<MessageHit> = self
                        .run_msg_fts_query(&broad_match, &terms, filter, clamped_limit * 2)?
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
        let mut by_id: HashMap<String, MessageHit> = fts_hits
            .iter()
            .map(|m| (m.id.clone(), m.clone()))
            .collect();
        let fts_thread_to_id: HashMap<String, String> = fts_hits
            .iter()
            .map(|m| (m.thread_id.clone(), m.id.clone()))
            .collect();
        // Deduplicate vector candidates by `thread_id` (preserving the highest similarity per
        // thread) so a single active chat thread cannot flood top-K hybrid results.
        let mut best_by_thread: HashMap<String, (String, f32)> = HashMap::new();
        let connector_filter = filter
            .connector
            .map(str::trim)
            .filter(|c| !c.is_empty() && *c != "all");

        let has_sender = filter.sender.is_some_and(|s| !s.trim().is_empty());
        if has_sender {
            // Fuzzy `LIKE` sender matching stays in SQL.
            let mut vec_sql = String::from(
                "SELECT m.id, m.thread_id, m.embedding FROM messages m WHERE m.embedding IS NOT NULL",
            );
            let mut bind: Vec<Value> = Vec::new();
            append_msg_filters(&mut vec_sql, &mut bind, filter, true);
            vec_sql.push_str(" ORDER BY m.sent_at DESC LIMIT 2000");
            let mut stmt = self.conn.prepare(&vec_sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params_from_iter(bind), |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Vec<u8>>(2)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row_res in rows {
                let (id, tid, blob) = row_res.map_err(|e| e.to_string())?;
                let sim = crate::vector::cosine_similarity_le_blob(q_vec, &blob);
                let in_fts = by_id.contains_key(&id) || fts_thread_to_id.contains_key(&tid);
                if passes_vector_gate(sim, in_fts) {
                    let target_id = fts_thread_to_id.get(&tid).cloned().unwrap_or(id);
                    match best_by_thread.get(&tid) {
                        Some(&(_, prev)) if prev >= sim => {}
                        _ => {
                            best_by_thread.insert(tid, (target_id, sim));
                        }
                    }
                }
            }
        } else {
            let index = self.vec_cache.msgs(&self.conn)?;
            index.scan(
                q_vec,
                |m| {
                    (filter.allow_private || !m.private)
                        && filter.archived.is_none_or(|a| m.archived == a)
                        && connector_filter.is_none_or(|c| m.connector == c)
                        && filter.since_ts.is_none_or(|ts| m.sent_at >= ts)
                },
                |m, sim| {
                    let in_fts =
                        by_id.contains_key(&m.id) || fts_thread_to_id.contains_key(&m.thread_id);
                    if passes_vector_gate(sim, in_fts) {
                        let target_id = fts_thread_to_id
                            .get(&m.thread_id)
                            .cloned()
                            .unwrap_or_else(|| m.id.clone());
                        match best_by_thread.get(&m.thread_id) {
                            Some(&(_, prev)) if prev >= sim => {}
                            _ => {
                                best_by_thread.insert(m.thread_id.clone(), (target_id, sim));
                            }
                        }
                    }
                },
            );
        }

        let mut vec_candidates: Vec<(String, f32)> = best_by_thread.into_values().collect();
        vec_candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vec_candidates.truncate(clamped_limit * 2);

        let mut vec_scored: Vec<(String, f32)> = Vec::with_capacity(vec_candidates.len());
        if !vec_candidates.is_empty() {
            let mut hyd = self
                .conn
                .prepare(
                    "SELECT id, connector, chat_or_folder, thread_id, sender, subject,
                            sent_at, sensitivity, body_text, attachments_json, archived, mail_category
                     FROM messages WHERE id = ?1",
                )
                .map_err(|e| e.to_string())?;
            for (id, sim) in vec_candidates {
                if by_id.contains_key(&id) {
                    vec_scored.push((id, sim));
                    continue;
                }
                if let Some(hit) = hyd
                    .query_row(params![&id], |row| {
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
                            score: sim as f64,
                            archived: row.get::<_, i64>(10)? != 0,
                            mail_category: row.get(11)?,
                        })
                    })
                    .optional()
                    .map_err(|e| e.to_string())?
                    // Re-check all live filters on hydrated row: cached vector metadata may lag.
                    .filter(|h| {
                        (filter.allow_private || h.sensitivity != "private_local")
                            && filter.archived.is_none_or(|a| h.archived == a)
                            && connector_filter.is_none_or(|c| h.connector == c)
                            && filter.since_ts.is_none_or(|ts| h.sent_at >= ts)
                    })
                {
                    vec_scored.push((id.clone(), sim));
                    by_id.insert(id, hit);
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
            "SELECT id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json, archived, mail_category, category_reason, envelope_json, rowid AS rid
             FROM messages
             WHERE thread_id = ?1",
        );
        if !allow_private {
            inner.push_str(" AND sensitivity != 'private_local'");
        }
        inner.push_str(" ORDER BY sent_at DESC, rowid DESC LIMIT ?2");
        let sql = format!("SELECT * FROM ({inner}) ORDER BY sent_at ASC, rid ASC");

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
                    mail_category: row.get(12).unwrap_or_default(),
                    category_reason: row.get(13).unwrap_or_default(),
                    envelope_json: row.get(14).unwrap_or_default(),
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

    pub fn update_message_attachments(
        &self,
        msg_id: &str,
        attachments: &[String],
    ) -> Result<(), String> {
        let json = serde_json::to_string(attachments).unwrap_or_else(|_| "[]".into());
        self.conn
            .execute(
                "UPDATE messages SET attachments_json = ?1 WHERE id = ?2",
                params![json, msg_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn list_messages_missing_embeddings(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, (subject || '\nFrom: ' || sender || '\n' || body_text) FROM messages
                 WHERE embedding IS NULL
                   AND (connector != 'email' OR mail_category NOT IN ('promo', 'automated', 'newsletter'))
                 ORDER BY sent_at DESC LIMIT ?1",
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

    pub fn set_message_embeddings_batch(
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
        let mut updated = 0usize;
        {
            let mut stmt = tx
                .prepare("UPDATE messages SET embedding = ?1 WHERE id = ?2")
                .map_err(|e| e.to_string())?;
            for (id, blob) in items {
                updated += stmt
                    .execute(params![blob.as_slice(), id])
                    .map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(updated)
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
        let clean_str = redact_secrets(new_label);
        let trimmed = clean_str.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let updated = self
            .conn
            .execute(
                "UPDATE messages SET chat_or_folder = ?1
                 WHERE connector = ?2 AND thread_id = ?3 AND chat_or_folder != ?1",
                params![trimmed, connector, thread_id],
            )
            .map_err(|e| e.to_string())?;
        if updated > 0 && connector == "whatsapp" {
            let lower = trimmed.to_ascii_lowercase();
            if !matches!(lower.as_str(), "me" | "you" | "unknown") {
                let p = super::contacts::parse_identity(trimmed);
                let _ = self.conn.execute(
                    "INSERT INTO contact_identities
                        (connector, raw_value, display_name, email_addr, local_part, compact_key, msg_count, last_seen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                     ON CONFLICT(connector, raw_value) DO UPDATE SET
                        msg_count = MAX(contact_identities.msg_count, ?7),
                        last_seen = MAX(contact_identities.last_seen, ?8)",
                    params![
                        connector,
                        trimmed,
                        &p.display_name,
                        &p.email_addr,
                        &p.local_part,
                        &p.compact_key,
                        updated as i64,
                        crate::util::unix_secs(),
                    ],
                );
            }
        }
        Ok(updated)
    }

    /// Merges all messages from a split `alias_thread_id` (e.g. `wa:<lid>@lid`) into its
    /// `canonical_thread_id` (e.g. `wa:<phone>@s.whatsapp.net`), deduplicating identical message
    /// suffixes and harmonizing raw-numeric `chat_or_folder` labels. Fast no-op when no rows exist.
    pub fn merge_connector_thread_alias(
        &mut self,
        connector: &str,
        alias_thread_id: &str,
        canonical_thread_id: &str,
    ) -> Result<usize, String> {
        if alias_thread_id.is_empty()
            || canonical_thread_id.is_empty()
            || alias_thread_id == canonical_thread_id
        {
            return Ok(0);
        }
        let has_alias = self
            .conn
            .query_row(
                "SELECT 1 FROM messages WHERE connector = ?1 AND thread_id = ?2 LIMIT 1",
                params![connector, alias_thread_id],
                |_| Ok(()),
            )
            .optional()
            .map_err(|e| e.to_string())?
            .is_some();
        if !has_alias {
            return Ok(0);
        }

        let is_raw_numeric_label = |s: &str| {
            let t = s.trim();
            t.is_empty()
                || t.chars()
                    .all(|c| c.is_ascii_digit() || c == '+' || c == '@' || c == ':')
        };

        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;

        let mut existing_suffixes = std::collections::HashSet::new();
        let mut canonical_label: Option<String> = None;
        {
            let mut stmt = tx
                .prepare(
                    "SELECT id, chat_or_folder FROM messages WHERE connector = ?1 AND thread_id = ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![connector, canonical_thread_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| e.to_string())?;
            for row in rows {
                let (id, chat) = row.map_err(|e| e.to_string())?;
                if let Some(suf) = id.rsplit(':').next().filter(|s| !s.is_empty()) {
                    existing_suffixes.insert(suf.to_string());
                }
                if canonical_label.is_none() && !is_raw_numeric_label(&chat) {
                    canonical_label = Some(chat);
                }
            }
        }

        let alias_rows: Vec<(String, String)> = {
            let mut stmt = tx
                .prepare(
                    "SELECT id, chat_or_folder FROM messages WHERE connector = ?1 AND thread_id = ?2",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![connector, alias_thread_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        };

        let alias_jid = alias_thread_id.strip_prefix("wa:");
        let canon_jid = canonical_thread_id.strip_prefix("wa:");
        let mut affected = 0usize;
        {
            let mut del_stmt = tx
                .prepare("DELETE FROM messages WHERE id = ?1")
                .map_err(|e| e.to_string())?;
            let mut exists_id = tx
                .prepare("SELECT 1 FROM messages WHERE id = ?1")
                .map_err(|e| e.to_string())?;
            let mut upd_with_id = tx
                .prepare(
                    "UPDATE messages SET id = ?1, thread_id = ?2, chat_or_folder = ?3 WHERE id = ?4",
                )
                .map_err(|e| e.to_string())?;
            let mut upd_thread = tx
                .prepare("UPDATE messages SET thread_id = ?1, chat_or_folder = ?2 WHERE id = ?3")
                .map_err(|e| e.to_string())?;

            for (old_id, old_chat) in alias_rows {
                let suffix = old_id.rsplit(':').next().unwrap_or("");
                if !suffix.is_empty() && existing_suffixes.contains(suffix) {
                    affected += del_stmt
                        .execute(params![&old_id])
                        .map_err(|e| e.to_string())?;
                    continue;
                }
                let new_chat = match (&canonical_label, is_raw_numeric_label(&old_chat)) {
                    (Some(lbl), true) => lbl.as_str(),
                    _ => old_chat.as_str(),
                };
                let candidate_new_id = match (alias_jid, canon_jid) {
                    (Some(aj), Some(cj)) if connector == "whatsapp" => old_id
                        .strip_prefix(&format!("whatsapp:{aj}:"))
                        .map(|rest| format!("whatsapp:{cj}:{rest}")),
                    _ => None,
                };
                if let Some(new_id) = candidate_new_id.filter(|nid| nid != &old_id) {
                    let collision = exists_id
                        .query_row(params![&new_id], |_| Ok(()))
                        .optional()
                        .map_err(|e| e.to_string())?
                        .is_some();
                    if collision {
                        affected += del_stmt
                            .execute(params![&old_id])
                            .map_err(|e| e.to_string())?;
                        continue;
                    }
                    affected += upd_with_id
                        .execute(params![&new_id, canonical_thread_id, new_chat, &old_id])
                        .map_err(|e| e.to_string())?;
                } else {
                    affected += upd_thread
                        .execute(params![canonical_thread_id, new_chat, &old_id])
                        .map_err(|e| e.to_string())?;
                }
                if !suffix.is_empty() {
                    existing_suffixes.insert(suffix.to_string());
                }
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(affected)
    }

    pub fn load_connector_thread_labels(
        &self,
        connector: &str,
    ) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT thread_id, chat_or_folder
                 FROM messages
                 WHERE connector = ?1 AND chat_or_folder != ''
                 GROUP BY thread_id",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![connector], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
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

    /// Indexed recent-thread lookup using `idx_messages_connector_sent` / `idx_messages_sent`
    /// with streaming Rust thread deduplication — reads only ~limit*24 newest rows (<3ms) instead
    /// of full-table sorting 15k+ encrypted messages via `CASE WHEN` expressions.
    fn recent_messages(
        &self,
        filter: &MessageFilter<'_>,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut seen_threads = std::collections::HashSet::with_capacity(limit * 2);
        let mut out = Vec::with_capacity(limit);

        let prioritize_non_promo = filter.sender.is_none()
            && filter.connector != Some("whatsapp");

        let passes: &[Option<&str>] = if prioritize_non_promo {
            &[
                Some(" AND NOT (m.connector = 'email' AND m.mail_category IN ('promo', 'automated', 'newsletter'))"),
                Some(" AND m.connector = 'email' AND m.mail_category = 'newsletter'"),
                Some(" AND m.connector = 'email' AND m.mail_category IN ('promo', 'automated')"),
            ]
        } else {
            &[None]
        };

        for extra_clause in passes {
            if out.len() >= limit {
                break;
            }
            let mut sql = String::from(
                "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                        m.sent_at, m.sensitivity, m.body_text, m.attachments_json,
                        EXISTS(SELECT 1 FROM messages m2 WHERE m2.thread_id = m.thread_id AND m2.archived = 1) AS thread_archived,
                        m.mail_category
                 FROM messages m
                 WHERE 1=1",
            );
            let mut bind: Vec<Value> = Vec::new();
            append_msg_filters(&mut sql, &mut bind, filter, false);
            if let Some(clause) = extra_clause {
                sql.push_str(clause);
            }
            match filter.archived {
                Some(true) => sql.push_str(
                    " AND EXISTS(SELECT 1 FROM messages m2 WHERE m2.thread_id = m.thread_id AND m2.archived = 1)",
                ),
                Some(false) => sql.push_str(
                    " AND NOT EXISTS(SELECT 1 FROM messages m2 WHERE m2.thread_id = m.thread_id AND m2.archived = 1)",
                ),
                None => {}
            }
            sql.push_str(" ORDER BY m.sent_at DESC, m.rowid DESC LIMIT ?");
            let scan_cap = (limit * 24).clamp(160, 1200) as i64;
            bind.push(Value::Integer(scan_cap));

            let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
            let mut rows = stmt.query(params_from_iter(bind)).map_err(|e| e.to_string())?;

            while let Some(row) = rows.next().map_err(|e| e.to_string())? {
                let thread_id: String = row.get(3).map_err(|e| e.to_string())?;
                if !seen_threads.insert(thread_id.clone()) {
                    continue;
                }
                let archived = row.get::<_, i64>(10).map_err(|e| e.to_string())? != 0;
                if let Some(want_arch) = filter.archived {
                    if archived != want_arch {
                        continue;
                    }
                }
                let body: String = row.get(8).map_err(|e| e.to_string())?;
                let att_raw: String = row.get(9).map_err(|e| e.to_string())?;
                let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
                out.push(MessageHit {
                    id: row.get(0).map_err(|e| e.to_string())?,
                    connector: row.get(1).map_err(|e| e.to_string())?,
                    chat_or_folder: row.get(2).map_err(|e| e.to_string())?,
                    thread_id,
                    sender: row.get(4).map_err(|e| e.to_string())?,
                    subject: row.get(5).map_err(|e| e.to_string())?,
                    sent_at: row.get(6).map_err(|e| e.to_string())?,
                    sensitivity: row.get(7).map_err(|e| e.to_string())?,
                    snippet: trim_snippet(&redact_secrets(&body), 500),
                    attachments,
                    score: 1.0,
                    archived,
                    mail_category: row.get(11).map_err(|e| e.to_string())?,
                });
                if out.len() >= limit {
                    break;
                }
            }
        }
        Ok(out)
    }

    fn run_msg_fts_query(
        &self,
        fts_expr: &str,
        terms: &[String],
        filter: &MessageFilter<'_>,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut sql = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity,
                    m.body_text, m.attachments_json, bm25(messages_fts, 6.0, 10.0, 10.0, 1.0) AS rank,
                    m.archived, m.mail_category
             FROM messages_fts
             JOIN messages m ON messages_fts.rowid = m.rowid
             WHERE messages_fts MATCH ?",
        );
        let mut bind: Vec<Value> = vec![Value::Text(fts_expr.to_string())];
        append_msg_filters(&mut sql, &mut bind, filter, true);
        sql.push_str(" ORDER BY rank ASC, m.sent_at DESC LIMIT ?");
        bind.push(Value::Integer((limit * 3) as i64));

        let affinities = super::mail_triage::load_affinity_map_conn(&self.conn);
        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let conn_kind: String = row.get(1)?;
                let sender: String = row.get(4)?;
                let body: String = row.get(8)?;
                let att_raw: String = row.get(9)?;
                let rank: f64 = row.get(10)?;
                let archived_int: i64 = row.get(11)?;
                let mail_cat: String = row.get(12)?;
                let subj: String = row.get(5)?;
                let snippet = center_snippet(&redact_secrets(&body), terms, 1000);
                let cat_bonus = if conn_kind == "email" {
                    super::mail_triage::MailCategory::search_bonus(&mail_cat)
                        + super::mail_triage::affinity_bonus_for_message(
                            &affinities,
                            &sender,
                            &subj,
                            &snippet,
                        )
                } else {
                    0.0
                };
                Ok(MessageHit {
                    id: row.get(0)?,
                    connector: conn_kind,
                    chat_or_folder: row.get(2)?,
                    thread_id: row.get(3)?,
                    sender,
                    subject: subj,
                    sent_at: row.get(6)?,
                    sensitivity: row.get(7)?,
                    snippet,
                    attachments: serde_json::from_str(&att_raw).unwrap_or_default(),
                    score: ((-rank) + cat_bonus).max(0.01),
                    archived: archived_int != 0,
                    mail_category: mail_cat,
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
                    if hit.score > existing.score
                        || (hit.sent_at > existing.sent_at && hit.score >= existing.score * 0.85)
                    {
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
