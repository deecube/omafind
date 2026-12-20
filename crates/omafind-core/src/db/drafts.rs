//! Two-phase email draft persistence, expiration, and cryptographic approval-nonce verification.

use super::{DraftInput, DraftRecord, IndexDb};
use crate::util::{generate_random_hex, sha256_hex, unix_secs};
use rusqlite::{params, OptionalExtension};

pub const DRAFT_TTL_SECS: i64 = 86_400;

const DRAFT_COLUMNS: &str = "draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at, sent_message_id";

impl IndexDb {
    pub fn create_draft(&self, input: &DraftInput, ttl_secs: i64) -> Result<DraftRecord, String> {
        let now = unix_secs();
        let expires_at = now + ttl_secs.max(60);
        let draft_id = format!("dr_{}", generate_random_hex(6));
        let connector = match input.connector.trim().to_ascii_lowercase().as_str() {
            "whatsapp" => "whatsapp".to_string(),
            _ => "email".to_string(),
        };
        let to_json = serde_json::to_string(&input.to).map_err(|e| e.to_string())?;
        let cc_json = serde_json::to_string(&input.cc).map_err(|e| e.to_string())?;
        let att_json = serde_json::to_string(&input.attachments).map_err(|e| e.to_string())?;

        self.conn
            .execute(
                "INSERT INTO drafts (draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'pending', ?9, ?10)",
                params![
                    &draft_id,
                    &connector,
                    &to_json,
                    &cc_json,
                    &input.subject,
                    &input.body,
                    &att_json,
                    &input.reply_to_message_id,
                    now,
                    expires_at,
                ],
            )
            .map_err(|e| e.to_string())?;

        Ok(DraftRecord {
            draft_id,
            connector,
            to: input.to.clone(),
            cc: input.cc.clone(),
            subject: input.subject.clone(),
            body: input.body.clone(),
            attachments: input.attachments.clone(),
            reply_to_message_id: input.reply_to_message_id.clone(),
            status: "pending".into(),
            created_at: now,
            expires_at,
            sent_message_id: None,
        })
    }

    pub(crate) fn expire_stale_drafts(&self) -> Result<(), String> {
        let now = unix_secs();
        self.conn
            .execute(
                "UPDATE drafts SET status = 'expired', approval_nonce_hash = NULL
                 WHERE status IN ('pending', 'awaiting_ui') AND expires_at < ?1",
                params![now],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Pure read-only draft lookup (computes effective expiration without mutating WAL).
    pub fn get_draft(&self, draft_id: &str) -> Result<Option<DraftRecord>, String> {
        let now = unix_secs();
        let sql = format!("SELECT {DRAFT_COLUMNS} FROM drafts WHERE draft_id = ?1");
        let mut record = self
            .conn
            .query_row(&sql, params![draft_id], row_to_draft)
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(ref mut r) = record {
            if matches!(r.status.as_str(), "pending" | "awaiting_ui") && r.expires_at < now {
                r.status = "expired".into();
            }
        }
        Ok(record)
    }

    pub fn update_draft(
        &self,
        draft_id: &str,
        to: &[String],
        cc: &[String],
        subject: &str,
        body: &str,
        attachments: Option<&[String]>,
    ) -> Result<DraftRecord, String> {
        self.expire_stale_drafts()?;
        if to.is_empty() {
            return Err("Draft requires at least one recipient in 'To'.".to_string());
        }
        let now = unix_secs();
        let new_expires = now + DRAFT_TTL_SECS;
        let to_json = serde_json::to_string(to).map_err(|e| e.to_string())?;
        let cc_json = serde_json::to_string(cc).map_err(|e| e.to_string())?;
        // Reset status to `'pending'` and clear any prior `'awaiting_ui'` challenge nonce when
        // content is mutated so an unverified edit can never ride on a previously printed challenge.
        let changed = if let Some(atts) = attachments {
            let att_json = serde_json::to_string(atts).map_err(|e| e.to_string())?;
            self.conn
                .execute(
                    "UPDATE drafts
                     SET to_json = ?1, cc_json = ?2, subject = ?3, body = ?4, attachments_json = ?5,
                         expires_at = ?6, status = 'pending', approval_nonce_hash = NULL
                     WHERE draft_id = ?7 AND status IN ('pending', 'awaiting_ui')",
                    params![to_json, cc_json, subject, body, att_json, new_expires, draft_id],
                )
                .map_err(|e| e.to_string())?
        } else {
            self.conn
                .execute(
                    "UPDATE drafts
                     SET to_json = ?1, cc_json = ?2, subject = ?3, body = ?4,
                         expires_at = ?5, status = 'pending', approval_nonce_hash = NULL
                     WHERE draft_id = ?6 AND status IN ('pending', 'awaiting_ui')",
                    params![to_json, cc_json, subject, body, new_expires, draft_id],
                )
                .map_err(|e| e.to_string())?
        };
        if changed == 0 {
            return Err("Draft not found or no longer editable.".to_string());
        }
        self.get_draft(draft_id)?
            .ok_or_else(|| "Updated draft disappeared unexpectedly.".to_string())
    }

    /// Pure read-only draft listing (safe on WAL `SQLITE_OPEN_READ_ONLY` connections).
    pub fn list_drafts(&self, include_closed: bool) -> Result<Vec<DraftRecord>, String> {
        let now = unix_secs();
        let sql = if include_closed {
            format!("SELECT {DRAFT_COLUMNS} FROM drafts ORDER BY created_at DESC LIMIT 30")
        } else {
            format!(
                "SELECT {DRAFT_COLUMNS} FROM drafts
                 WHERE status IN ('pending', 'awaiting_ui') AND expires_at >= ?1
                 ORDER BY created_at DESC LIMIT 30"
            )
        };

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let mut records = if include_closed {
            let rows = stmt
                .query_map([], row_to_draft)
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
        } else {
            let rows = stmt
                .query_map(params![now], row_to_draft)
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
        };
        if include_closed {
            for r in &mut records {
                if matches!(r.status.as_str(), "pending" | "awaiting_ui") && r.expires_at < now {
                    r.status = "expired".into();
                }
            }
        }
        Ok(records)
    }

    pub fn set_draft_awaiting_ui(
        &self,
        draft_id: &str,
        nonce_hash: Option<&str>,
    ) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE drafts SET status = 'awaiting_ui', approval_nonce_hash = ?1 WHERE draft_id = ?2",
                params![nonce_hash, draft_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn verify_draft_nonce(&self, draft_id: &str, raw_challenge: &str) -> Result<bool, String> {
        let expected_hash = sha256_hex(raw_challenge);
        let now = unix_secs();
        let stored: Option<String> = self
            .conn
            .query_row(
                "SELECT approval_nonce_hash FROM drafts
                 WHERE draft_id = ?1 AND status = 'awaiting_ui' AND expires_at >= ?2",
                params![draft_id, now],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?
            .flatten();
        Ok(stored.as_deref() == Some(expected_hash.as_str()))
    }

    /// Atomically verifies `status`, `expires_at`, and optional `challenge` nonce and transitions
    /// the draft to `'sending'` so concurrent send requests can never dispatch the same draft twice.
    pub fn claim_draft_for_send(
        &mut self,
        draft_id: &str,
        challenge: Option<&str>,
    ) -> Result<DraftRecord, String> {
        self.claim_draft_for_send_checked(draft_id, challenge, None)
    }

    /// Atomically verifies `status`, `expires_at`, optional `challenge` nonce, AND optional
    /// `expected_digest` inside a single `BEGIN IMMEDIATE` transaction (eliminating TOCTOU races
    /// between `/ok` digest verification and dispatch).
    pub fn claim_draft_for_send_checked(
        &mut self,
        draft_id: &str,
        challenge: Option<&str>,
        expected_digest: Option<&str>,
    ) -> Result<DraftRecord, String> {
        self.expire_stale_drafts()?;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        let now = unix_secs();
        let sql = format!("SELECT {DRAFT_COLUMNS}, approval_nonce_hash FROM drafts WHERE draft_id = ?1");
        let (draft, stored_nonce): (DraftRecord, Option<String>) = tx
            .query_row(&sql, params![draft_id], |row| {
                let mut d = row_to_draft(row)?;
                if matches!(d.status.as_str(), "pending" | "awaiting_ui") && d.expires_at < now {
                    d.status = "expired".into();
                }
                let nh: Option<String> = row.get(12)?;
                Ok((d, nh))
            })
            .optional()
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("Draft '{draft_id}' not found"))?;

        if draft.status == "sending" {
            return Err(format!("Draft '{draft_id}' is already being sent."));
        }
        if draft.status != "awaiting_ui" && draft.status != "pending" {
            return Err(format!(
                "Draft '{}' cannot be sent (status: {}).",
                draft_id, draft.status
            ));
        }
        if draft.status == "awaiting_ui" {
            let token = challenge
                .ok_or_else(|| "Missing approval challenge token for awaiting_ui draft.".to_string())?;
            let expected = sha256_hex(token);
            if stored_nonce.as_deref() != Some(expected.as_str()) {
                return Err("Invalid approval challenge token.".to_string());
            }
        }
        if let Some(exp_digest) = expected_digest {
            let actual = draft_content_digest(&draft);
            if actual != exp_digest {
                return Err(format!(
                    "Draft '{draft_id}' was modified after the approval challenge was issued."
                ));
            }
        }

        let changed = tx
            .execute(
                "UPDATE drafts SET status = 'sending', approval_nonce_hash = NULL
                 WHERE draft_id = ?1 AND status IN ('pending', 'awaiting_ui') AND expires_at >= ?2",
                params![draft_id, now],
            )
            .map_err(|e| e.to_string())?;
        if changed != 1 {
            return Err(format!("Draft '{draft_id}' could not be claimed for send."));
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(draft)
    }

    /// Recovers any stale `sending` drafts left behind by an unclean daemon crash so they can be
    /// safely reviewed or discarded instead of staying permanently stuck in `sending`.
    pub fn recover_stale_sending_drafts(&self) -> Result<usize, String> {
        self.conn
            .execute(
                "UPDATE drafts SET status = 'pending', approval_nonce_hash = NULL WHERE status = 'sending'",
                [],
            )
            .map_err(|e| e.to_string())
    }

    pub fn revert_draft_claim(&self, draft_id: &str) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE drafts SET status = 'pending', approval_nonce_hash = NULL
                 WHERE draft_id = ?1 AND status = 'sending'",
                params![draft_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn mark_draft_sent(&self, draft_id: &str, message_id: &str) -> Result<(), String> {
        self.conn
            .execute(
                "UPDATE drafts SET status = 'sent', approval_nonce_hash = NULL, sent_message_id = ?1 WHERE draft_id = ?2",
                params![message_id, draft_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn mark_draft_discarded(&self, draft_id: &str) -> Result<usize, String> {
        self.conn
            .execute(
                "UPDATE drafts SET status = 'discarded', approval_nonce_hash = NULL WHERE draft_id = ?1 AND status IN ('pending', 'awaiting_ui')",
                params![draft_id],
            )
            .map_err(|e| e.to_string())
    }
}

/// Computes a deterministic SHA-256 digest of a draft's sendable content (`connector`, `to`,
/// `cc`, `subject`, `body`, `attachments`, `reply_to_message_id`) so remote `/ok` confirmations
/// cannot dispatch a draft that was modified after the challenge was minted.
pub fn draft_content_digest(draft: &DraftRecord) -> String {
    let payload = serde_json::json!({
        "connector": draft.connector,
        "to": draft.to,
        "cc": draft.cc,
        "subject": draft.subject,
        "body": draft.body,
        "attachments": draft.attachments,
        "reply_to_message_id": draft.reply_to_message_id,
    });
    sha256_hex(&payload.to_string())
}

fn row_to_draft(row: &rusqlite::Row<'_>) -> rusqlite::Result<DraftRecord> {
    let to_raw: String = row.get(2)?;
    let cc_raw: String = row.get(3)?;
    let att_raw: String = row.get(6)?;
    Ok(DraftRecord {
        draft_id: row.get(0)?,
        connector: row.get(1)?,
        to: serde_json::from_str(&to_raw).unwrap_or_default(),
        cc: serde_json::from_str(&cc_raw).unwrap_or_default(),
        subject: row.get(4)?,
        body: row.get(5)?,
        attachments: serde_json::from_str(&att_raw).unwrap_or_default(),
        reply_to_message_id: row.get(7)?,
        status: row.get(8)?,
        created_at: row.get(9)?,
        expires_at: row.get(10)?,
        sent_message_id: row.get(11)?,
    })
}
