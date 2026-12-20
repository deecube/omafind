//! Persistent state for mirroring omafind email drafts / sent mail into IMAP folders.
//! One row per draft: which server copy currently represents it in Drafts (content-addressed
//! `Message-ID` + digest) and whether its sent copy has been filed in Sent.

use super::IndexDb;
use crate::util::unix_secs;
use rusqlite::{params, OptionalExtension};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MailMirrorRecord {
    pub draft_id: String,
    pub account: String,
    pub drafts_folder: Option<String>,
    pub draft_message_id: Option<String>,
    pub draft_digest: Option<String>,
    pub sent_folder: Option<String>,
    pub sent_done: bool,
    pub attempts: i64,
    pub last_error: Option<String>,
    pub updated_at: i64,
}

const COLS: &str = "draft_id, account, drafts_folder, draft_message_id, draft_digest, sent_folder, sent_done, attempts, last_error, updated_at";

fn row_to_rec(r: &rusqlite::Row<'_>) -> rusqlite::Result<MailMirrorRecord> {
    Ok(MailMirrorRecord {
        draft_id: r.get(0)?,
        account: r.get(1)?,
        drafts_folder: r.get(2)?,
        draft_message_id: r.get(3)?,
        draft_digest: r.get(4)?,
        sent_folder: r.get(5)?,
        sent_done: r.get::<_, i64>(6)? != 0,
        attempts: r.get(7)?,
        last_error: r.get(8)?,
        updated_at: r.get(9)?,
    })
}

impl IndexDb {
    pub fn get_mail_mirror(&self, draft_id: &str) -> Result<Option<MailMirrorRecord>, String> {
        self.conn
            .query_row(
                &format!("SELECT {COLS} FROM mail_mirror WHERE draft_id = ?1"),
                params![draft_id],
                row_to_rec,
            )
            .optional()
            .map_err(|e| format!("Failed reading mail_mirror: {e}"))
    }

    /// Rows that still reference a server draft copy or await their Sent copy.
    pub fn list_open_mail_mirrors(&self) -> Result<Vec<MailMirrorRecord>, String> {
        let mut stmt = self
            .conn
            .prepare(&format!(
                "SELECT {COLS} FROM mail_mirror
                 WHERE draft_message_id IS NOT NULL OR sent_done = 0
                 ORDER BY updated_at DESC LIMIT 200"
            ))
            .map_err(|e| e.to_string())?;
        let rows = stmt.query_map([], row_to_rec).map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn upsert_mail_mirror(&self, rec: &MailMirrorRecord) -> Result<(), String> {
        self.conn
            .execute(
                &format!(
                    "INSERT INTO mail_mirror ({COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                     ON CONFLICT(draft_id) DO UPDATE SET
                        account = excluded.account,
                        drafts_folder = excluded.drafts_folder,
                        draft_message_id = excluded.draft_message_id,
                        draft_digest = excluded.draft_digest,
                        sent_folder = excluded.sent_folder,
                        sent_done = excluded.sent_done,
                        attempts = excluded.attempts,
                        last_error = excluded.last_error,
                        updated_at = excluded.updated_at"
                ),
                params![
                    rec.draft_id,
                    rec.account,
                    rec.drafts_folder,
                    rec.draft_message_id,
                    rec.draft_digest,
                    rec.sent_folder,
                    rec.sent_done as i64,
                    rec.attempts,
                    rec.last_error,
                    unix_secs(),
                ],
            )
            .map_err(|e| format!("Failed upserting mail_mirror: {e}"))?;
        Ok(())
    }
}
