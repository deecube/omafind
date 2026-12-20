//! Encrypted SQLite WAL + FTS5 + dense vector knowledge store.

mod artifacts;
mod attention;
mod audit;
mod brief;
mod contacts;
mod documents;
mod drafts;
mod entity_index;
pub mod envelope;
pub use mail_mirror::MailMirrorRecord;
mod hybrid;
mod mail_mirror;
mod mail_triage;
mod memory_facts;
mod messages;
pub mod preference_model;
mod protocols;
mod query;
mod schema;
pub mod sqlcipher;
mod state;
mod vector_cache;

pub use audit::{
    RemoteAgySessionRecord, RemoteAuditRecord, RemoteAuditUpdate, REMOTE_AGY_RESET_KV_KEY,
};
pub use brief::{BriefItem, DailyBrief};
pub use state::REMOTE_ASK_RESET_KV_KEY;
pub use contacts::{is_automated_email_address, unwrap_privacy_relay_email, ContactSummary};
pub use documents::DocumentUpsert;
pub use drafts::{draft_content_digest, DRAFT_TTL_SECS};
pub use entity_index::{EntityIndex, EntityKind, LinkedEntity};
pub use envelope::{
    compute_recipient_role, detect_esp_fingerprint, EmailEnvelopeMeta, RecipientRole,
};
pub use mail_triage::{
    classify_email_message, normalize_affinity_key, normalize_email_subject_core,
    EmailActionTarget, MailAffinityRecord, MailAwaitReplyItem, MailCategory, MailCursor,
    MailDigest, MailPageResult, MailPruneResult, MailSenderStat, MailTriageStats,
    DIGEST_SOURCE_CAP,
};
pub use preference_model::{
    classify_email_calibrated, extract_email_features, ClassificationOutcome,
    CorrespondentReciprocity, FtrlModelCache, MailPrototypeCentroids, MailUndoResult,
};
pub use memory_facts::{
    MemoryConsolidationStats, MemoryFactInput, MemoryFactRecord, EPISODIC_SLM_MSG_CURSOR,
};
pub use messages::{order_newest_relevant, MessageFilter, MessageOrder, NEWEST_RELEVANT_GATE};
pub use query::{extract_priority_terms, extract_search_terms, is_common_english_stopword};
pub use schema::CURRENT_EMBED_VERSION;
pub use sqlcipher::{
    is_encrypted_sqlite, is_plaintext_sqlite, migrate_sqlite_to_sqlcipher_if_plaintext,
    open_encrypted_connection, open_readonly_encrypted_connection, sqlcipher_key_pragma,
};
pub use crate::util::{generate_random_hex, sha256_hex, unix_secs};

use crate::paths::ensure_secure_file;
use crate::policy::Sensitivity;
use crate::vault::SecretVault;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentHit {
    pub path: String,
    pub title: String,
    pub source_type: String,
    pub sensitivity: String,
    pub start_line: usize,
    pub end_line: usize,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactHit {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub snippet: String,
    pub sensitivity: String,
    pub updated_at: i64,
    pub score: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexStats {
    pub document_count: usize,
    pub chunk_count: usize,
    pub message_count: usize,
    pub email_count: usize,
    #[serde(default)]
    pub email_personal_count: usize,
    #[serde(default)]
    pub email_promo_count: usize,
    pub whatsapp_count: usize,
    pub pending_drafts_count: usize,
    pub embedded_chunks_count: usize,
    #[serde(default)]
    pub artifact_count: usize,
    pub db_size_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DbCompactionStats {
    pub size_before_bytes: u64,
    pub size_after_bytes: u64,
    pub reclaimed_bytes: u64,
    pub freelist_before: usize,
    pub freelist_after: usize,
    pub auto_vacuum_mode: i64,
    pub full_vacuum: bool,
    pub contacts_rebuilt: usize,
    pub fts_optimized: bool,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContactDossier {
    #[serde(default)]
    pub accounts: Vec<String>,
    #[serde(default)]
    pub awaiting_reply: Vec<MailAwaitReplyItem>,
    #[serde(default)]
    pub recent_messages: Vec<MessageHit>,
    #[serde(default)]
    pub related_docs: Vec<DocumentHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageInput {
    pub id: String,
    pub connector: String,
    pub chat_or_folder: String,
    pub thread_id: String,
    pub sender: String,
    pub recipients: Vec<String>,
    pub subject: String,
    pub sent_at: i64,
    pub sensitivity: Sensitivity,
    pub body_text: String,
    pub attachments: Vec<String>,
    #[serde(default)]
    pub archived: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageRecord {
    pub id: String,
    pub connector: String,
    pub chat_or_folder: String,
    pub thread_id: String,
    pub sender: String,
    pub recipients: Vec<String>,
    pub subject: String,
    pub sent_at: i64,
    pub sensitivity: String,
    pub body_text: String,
    pub attachments: Vec<String>,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub mail_category: String,
    #[serde(default)]
    pub category_reason: String,
    #[serde(default)]
    pub envelope_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageHit {
    pub id: String,
    pub connector: String,
    pub chat_or_folder: String,
    pub thread_id: String,
    pub sender: String,
    pub subject: String,
    pub sent_at: i64,
    pub sensitivity: String,
    pub snippet: String,
    pub attachments: Vec<String>,
    pub score: f64,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub mail_category: String,
}

fn default_draft_connector() -> String {
    "email".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftInput {
    #[serde(default = "default_draft_connector")]
    pub connector: String,
    pub to: Vec<String>,
    pub cc: Vec<String>,
    pub subject: String,
    pub body: String,
    pub attachments: Vec<String>,
    pub reply_to_message_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftRecord {
    pub draft_id: String,
    pub connector: String,
    pub to: Vec<String>,
    pub cc: Vec<String>,
    pub subject: String,
    pub body: String,
    pub attachments: Vec<String>,
    pub reply_to_message_id: Option<String>,
    pub status: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub sent_message_id: Option<String>,
}

impl DraftRecord {
    /// Human-readable title for UI lists and headers (falls back to recipient/JID when subject is empty).
    pub fn display_title(&self) -> String {
        let subj = self.subject.trim();
        if !subj.is_empty() {
            subj.to_string()
        } else if !self.to.is_empty() {
            self.to.join(", ")
        } else {
            self.draft_id.clone()
        }
    }
}

pub struct IndexDb {
    pub(crate) conn: Connection,
    pub(crate) vec_cache: vector_cache::VectorCache,
}

impl IndexDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        let key_hex = SecretVault::Keyring.get_or_create_db_key_blocking()?;
        Self::open_with_key(path, Some(&key_hex))
    }

    /// Opens a `(writer, readonly_wal_reader)` pair with a single Secret Service key lookup
    /// so interactive queries never block behind background sync/index writes.
    pub fn open_pair(path: &Path) -> Result<(Self, Self), String> {
        let (writer, mut readers) = Self::open_writer_and_readers(path, 1)?;
        let reader = readers
            .pop()
            .ok_or_else(|| "Failed creating readonly WAL reader".to_string())?;
        Ok((writer, reader))
    }

    /// Opens one writer plus `reader_count` (clamped 1..=8) read-only SQLite WAL connections
    /// sharing ONE `VectorCache` in memory (single Secret Service key lookup, 1x RAM footprint,
    /// N-way concurrent read throughput).
    pub fn open_writer_and_readers(
        path: &Path,
        reader_count: usize,
    ) -> Result<(Self, Vec<Self>), String> {
        let key_hex = SecretVault::Keyring.get_or_create_db_key_blocking()?;
        Self::open_writer_and_readers_with_key(path, Some(&key_hex), reader_count)
    }

    pub fn open_writer_and_readers_with_key(
        path: &Path,
        key_hex: Option<&str>,
        reader_count: usize,
    ) -> Result<(Self, Vec<Self>), String> {
        let writer = Self::open_with_key(path, key_hex)?;
        let shared_cache = writer.vec_cache.clone();
        let count = reader_count.clamp(1, 8);
        let mut readers = Vec::with_capacity(count);
        for _ in 0..count {
            let conn = open_readonly_encrypted_connection(path, key_hex)?;
            readers.push(Self {
                conn,
                vec_cache: shared_cache.clone(),
            });
        }
        Ok((writer, readers))
    }

    pub fn open_with_key(path: &Path, key_hex: Option<&str>) -> Result<Self, String> {
        if let Some(k) = key_hex {
            let _ = migrate_sqlite_to_sqlcipher_if_plaintext(path, k)?;
        }
        ensure_secure_file(path).map_err(|e| format!("Failed preparing DB path: {e}"))?;
        let conn = open_encrypted_connection(path, key_hex)?;
        schema::init_schema(&conn)?;
        Ok(Self {
            conn,
            vec_cache: Default::default(),
        })
    }

    pub fn open_readonly_with_key(path: &Path, key_hex: Option<&str>) -> Result<Self, String> {
        let conn = open_readonly_encrypted_connection(path, key_hex)?;
        Ok(Self {
            conn,
            vec_cache: Default::default(),
        })
    }

    /// Applies connection-level `PRAGMA` tuning (used by benchmarks to compare cache settings).
    pub fn apply_pragmas(&self, pragmas: &str) -> Result<(), String> {
        self.conn.execute_batch(pragmas).map_err(|e| e.to_string())
    }

    /// Builds the in-memory vector indexes and faults the hot message pages into the
    /// decrypted page cache. Intended for a background task right after the daemon opens.
    pub fn warm_read_caches(&self) -> Result<(), String> {
        self.vec_cache.docs(&self.conn)?;
        self.vec_cache.msgs(&self.conn)?;
        self.mail_triage_stats().map(|_| ())
    }

    /// Optimizes FTS5 segments, refreshes `contact_identities`, checkpoints the WAL, and reclaims
    /// free SQLCipher pages (`VACUUM` when `full_vacuum == true`, otherwise bounded online
    /// `PRAGMA incremental_vacuum` when incremental mode is enabled).
    pub fn compact_database(
        &mut self,
        db_file: Option<&Path>,
        full_vacuum: bool,
    ) -> Result<DbCompactionStats, String> {
        let t0 = std::time::Instant::now();
        let file_len = |p: Option<&Path>| -> u64 {
            p.and_then(|path| std::fs::metadata(path).ok())
                .map(|m| m.len())
                .unwrap_or(0)
        };
        let freelist = |conn: &Connection| -> usize {
            conn.query_row("PRAGMA freelist_count", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                .max(0) as usize
        };

        let size_before_bytes = file_len(db_file);
        let freelist_before = freelist(&self.conn);

        let fts_msg_ok = self
            .conn
            .execute("INSERT INTO messages_fts(messages_fts) VALUES('optimize')", [])
            .is_ok();
        let fts_chunk_ok = self
            .conn
            .execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')", [])
            .is_ok();
        let fts_optimized = fts_msg_ok && fts_chunk_ok;

        let contacts_rebuilt = self.rebuild_contact_identities().unwrap_or(0);

        let mut auto_vacuum_mode: i64 = self
            .conn
            .query_row("PRAGMA auto_vacuum", [], |r| r.get(0))
            .unwrap_or(0);

        if full_vacuum {
            if auto_vacuum_mode != 2 {
                self.conn
                    .execute_batch("PRAGMA auto_vacuum = INCREMENTAL;")
                    .map_err(|e| format!("Failed enabling incremental auto_vacuum: {e}"))?;
            }
            self.conn
                .execute_batch("VACUUM;")
                .map_err(|e| format!("SQLCipher VACUUM failed: {e}"))?;
            auto_vacuum_mode = self
                .conn
                .query_row("PRAGMA auto_vacuum", [], |r| r.get(0))
                .unwrap_or(auto_vacuum_mode);
        } else if auto_vacuum_mode == 2 {
            let _ = self.conn.execute_batch("PRAGMA incremental_vacuum(4096);");
        }

        let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        let freelist_after = freelist(&self.conn);
        let size_after_bytes = file_len(db_file);
        let reclaimed_bytes = size_before_bytes.saturating_sub(size_after_bytes);

        Ok(DbCompactionStats {
            size_before_bytes,
            size_after_bytes,
            reclaimed_bytes,
            freelist_before,
            freelist_after,
            auto_vacuum_mode,
            full_vacuum,
            contacts_rebuilt,
            fts_optimized,
            duration_ms: t0.elapsed().as_millis() as u64,
        })
    }

    pub fn stats(&self, db_file: Option<&Path>) -> Result<IndexStats, String> {
        let count_query = |sql: &str| -> Result<usize, String> {
            self.conn
                .query_row(sql, [], |r| r.get::<_, i64>(0))
                .map(|c| c as usize)
                .map_err(|e| e.to_string())
        };

        let db_size_bytes = db_file
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        // Single covering-index scan over `messages(connector, mail_category)` instead of multiple table scans.
        let mut email_count = 0usize;
        let mut email_personal_count = 0usize;
        let mut email_promo_count = 0usize;
        let mut whatsapp_count = 0usize;
        let mut message_count = 0usize;
        {
            let mut stmt = self
                .conn
                .prepare("SELECT connector, mail_category, COUNT(*) FROM messages GROUP BY connector, mail_category")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)? as usize,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row in rows {
                let (conn, cat, cnt) = row.map_err(|e| e.to_string())?;
                message_count += cnt;
                match conn.as_str() {
                    "email" => {
                        email_count += cnt;
                        match cat.as_str() {
                            "personal" | "" | "receipt" => email_personal_count += cnt,
                            "promo" | "automated" => email_promo_count += cnt,
                            _ => {}
                        }
                    }
                    "whatsapp" => whatsapp_count += cnt,
                    _ => {}
                }
            }
        }

        Ok(IndexStats {
            document_count: count_query("SELECT COUNT(*) FROM documents")?,
            chunk_count: count_query("SELECT COUNT(*) FROM chunks")?,
            embedded_chunks_count: count_query(
                "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL",
            )?,
            message_count,
            email_count,
            email_personal_count,
            email_promo_count,
            whatsapp_count,
            pending_drafts_count: self
                .conn
                .query_row(
                    "SELECT COUNT(*) FROM drafts WHERE status IN ('pending', 'awaiting_ui') AND expires_at >= ?1",
                    rusqlite::params![crate::util::unix_secs()],
                    |r| r.get::<_, i64>(0),
                )
                .map(|c| c as usize)
                .map_err(|e| e.to_string())?,
            artifact_count: count_query("SELECT COUNT(*) FROM artifacts")?,
            db_size_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::ChunkInput;
    use rusqlite::params;
    use tempfile::tempdir;

    const TEST_KEY_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const TEST_KEY_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    #[test]
    fn fts_search_respects_privacy_and_updates() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let mut db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();
        assert!(is_encrypted_sqlite(&db_file));

        db.upsert_document(&DocumentUpsert {
            path: "/home/user/Desktop/pricing.md",
            source_type: "markdown",
            sensitivity: Sensitivity::Workspace,
            title: "Q4 Pricing Sheet",
            mtime_ns: 100,
            size_bytes: 250,
            content_hash: "hash1",
            chunks: &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 5,
                text: "Enterprise seat rate is $42/month with annual discount.".into(),
            }],
        })
        .unwrap();

        db.upsert_document(&DocumentUpsert {
            path: "/home/user/Documents/Taxes/return.pdf",
            source_type: "pdf",
            sensitivity: Sensitivity::PrivateLocal,
            title: "Tax Return",
            mtime_ns: 100,
            size_bytes: 500,
            content_hash: "hash2",
            chunks: &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 3,
                text: "Enterprise deduction summary and filing totals.".into(),
            }],
        })
        .unwrap();

        let public_hits = db.search_documents("Enterprise", None, None, false, 10).unwrap();
        assert_eq!(public_hits.len(), 1);
        assert_eq!(public_hits[0].path, "/home/user/Desktop/pricing.md");

        let all_hits = db.search_documents("Enterprise", None, None, true, 10).unwrap();
        assert_eq!(all_hits.len(), 2);

        let punct = db
            .search_documents("rate: $42/month --v2!", None, None, false, 10)
            .unwrap();
        assert_eq!(punct.len(), 1);
    }

    #[test]
    fn messages_fts_threading_and_draft_nonce_gate() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let mut db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "email:INBOX:1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "thr-cloudone".into(),
                sender: "Alex Rivera <alex.rivera@example.com>".into(),
                recipients: vec!["me@example.com".into()],
                subject: "Q4 Pricing Update".into(),
                sent_at: 1_700_000_000,
                sensitivity: Sensitivity::Workspace,
                body_text: "Updated pro-api rate is $68/month starting December.".into(),
                attachments: vec!["proposal.pdf".into()],
                archived: false,
            },
            MessageInput {
                id: "email:Sent:2".into(),
                connector: "email".into(),
                chat_or_folder: "Sent".into(),
                thread_id: "thr-cloudone".into(),
                sender: "me@example.com".into(),
                recipients: vec!["alex.rivera@example.com".into()],
                subject: "Re: Q4 Pricing Update".into(),
                sent_at: 1_700_000_500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text:
                    "Private internal approval note with secret Bearer supersecrettoken999.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let hits = db
            .search_messages_by_filter(
                "pro-api",
                &MessageFilter {
                    connector: Some("email"),
                    sender: Some("alex"),
                    allow_private: false,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].thread_id, "thr-cloudone");

        let thread = db.get_thread("thr-cloudone", true, 10).unwrap();
        assert_eq!(thread.len(), 2);
        assert!(!thread[1].body_text.contains("supersecrettoken999"));

        let draft = db
            .create_draft(
                &DraftInput {
                    connector: "email".into(),
                    to: vec!["finance@example.com".into()],
                    cc: vec![],
                    subject: "CloudOne Rate Update".into(),
                    body: "Please update pro-api to $68.".into(),
                    attachments: vec![],
                    reply_to_message_id: None,
                },
                900,
            )
            .unwrap();
        assert_eq!(draft.status, "pending");

        let nonce = generate_random_hex(32);
        db.set_draft_awaiting_ui(&draft.draft_id, Some(&sha256_hex(&nonce)))
            .unwrap();
        assert!(db.verify_draft_nonce(&draft.draft_id, &nonce).unwrap());
        assert!(!db.verify_draft_nonce(&draft.draft_id, "wrong-nonce").unwrap());

        let edited = db
            .update_draft(
                &draft.draft_id,
                &["updated@example.com".into()],
                &["mgr@example.com".into()],
                "Updated Subject",
                "Updated body text.",
                Some(&["/tmp/proposal.pdf".into()]),
            )
            .unwrap();
        assert_eq!(edited.attachments, vec!["/tmp/proposal.pdf"]);

        let edited_keep = db
            .update_draft(
                &draft.draft_id,
                &["updated@example.com".into()],
                &[],
                "Updated Subject 2",
                "Updated body text 2.",
                None,
            )
            .unwrap();
        assert_eq!(edited_keep.attachments, vec!["/tmp/proposal.pdf"]);

        db.mark_draft_sent(&draft.draft_id, "<msg-1@example.com>")
            .unwrap();
        let saved = db.get_draft(&draft.draft_id).unwrap().unwrap();
        assert_eq!(saved.status, "sent");
        assert!(db
            .update_draft(
                &draft.draft_id,
                &["x@example.com".into()],
                &[],
                "No",
                "No",
                None
            )
            .is_err());

        db.upsert_messages_batch(&[MessageInput {
            id: "email:INBOX:spam".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "thr-spam".into(),
            sender: "Promo <deals@marketing.example>".into(),
            recipients: vec!["me@example.com".into()],
            subject: "Do you have recent email deals from stores?".into(),
            sent_at: 1_700_001_000,
            sensitivity: Sensitivity::Workspace,
            body_text: "Unsubscribe from these emails at any time.".into(),
            attachments: vec![],
            archived: false,
        }])
        .unwrap();

        let zero_match = db
            .search_messages_hybrid_by_filter(
                "do i have any recent emails from AURORA?",
                Some(&[1.0_f32, 0.0, 0.0]),
                &MessageFilter {
                    allow_private: true,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(zero_match.is_empty());

        let alex_nl = db
            .search_messages_hybrid_by_filter(
                "do i have any recent emails from Alex?",
                None,
                &MessageFilter {
                    connector: Some("email"),
                    allow_private: true,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(alex_nl.len(), 1);
        assert_eq!(alex_nl[0].id, "email:INBOX:1");
    }

    #[test]
    fn title_boost_and_message_resanitize_work() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let mut db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();

        for (path, st, title, hash, text) in [
            (
                "/home/user/Documents/meeting_action_items.txt",
                "text",
                "meeting_action_items.txt",
                "h1",
                "Compare cloud_pricing_2026.csv with q4_vendor_proposal.pdf asap.",
            ),
            (
                "/home/user/Documents/cloud_pricing_2026.csv",
                "text",
                "cloud_pricing_2026.csv",
                "h2",
                "plan,monthly_usd\npro-api,72.00",
            ),
            (
                "/home/user/Documents/q4_vendor_proposal.pdf",
                "pdf",
                "q4_vendor_proposal.pdf",
                "h3",
                "Proposed pro-api rate $68.00/month.",
            ),
        ] {
            db.upsert_document(&DocumentUpsert {
                path,
                source_type: st,
                sensitivity: Sensitivity::Workspace,
                title,
                mtime_ns: 100,
                size_bytes: 200,
                content_hash: hash,
                chunks: &[ChunkInput {
                    chunk_index: 0,
                    start_line: 1,
                    end_line: 3,
                    text: text.into(),
                }],
            })
            .unwrap();
        }

        let hits = db
            .search_documents(
                "compare cloud_pricing_2026.csv with q4_vendor_proposal.pdf",
                None,
                None,
                true,
                3,
            )
            .unwrap();
        let top2: Vec<&str> = hits.iter().take(2).map(|h| h.title.as_str()).collect();
        assert!(top2.contains(&"cloud_pricing_2026.csv"), "top2={top2:?}");
        assert!(top2.contains(&"q4_vendor_proposal.pdf"), "top2={top2:?}");

        db.conn
            .execute(
                "INSERT INTO messages (id, connector, chat_or_folder, thread_id, sender, recipients_json, subject, sent_at, sensitivity, body_text, attachments_json)
                 VALUES ('raw:1', 'email', 'INBOX', 't1', 'Sender', '[]', 'Subj', 1000, 'private_local', ?1, '[]')",
                params!["Hello\u{034f}\u{200c} world\n\n\nSecond line"],
            )
            .unwrap();
        let cleaned = db.resanitize_messages().unwrap();
        assert_eq!(cleaned, 1);
        let body: String = db
            .conn
            .query_row("SELECT body_text FROM messages WHERE id = 'raw:1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(body, "Hello world\n\nSecond line");

        db.upsert_artifact(
            "chat:thr-test",
            "chat",
            "Compare cloud pricing Q4",
            "Answer: managed-postgres is $68/month in the Q4 proposal.",
            2_000,
            Sensitivity::Workspace,
        )
        .unwrap();
        let art_hits = db
            .search_artifacts_hybrid("managed-postgres Q4", None, true, 5)
            .unwrap();
        assert_eq!(art_hits.len(), 1);
        assert_eq!(art_hits[0].id, "chat:thr-test");
        assert_eq!(db.delete_artifact("chat:thr-test").unwrap(), 1);
    }

    #[test]
    fn plaintext_db_migrates_to_sqlcipher_and_blocks_wrong_or_missing_key() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("legacy.db");

        {
            let mut plain = IndexDb::open_with_key(&db_file, None).unwrap();
            plain
                .upsert_messages_batch(&[MessageInput {
                    id: "whatsapp:123@s.whatsapp.net:M1".into(),
                    connector: "whatsapp".into(),
                    chat_or_folder: "Archived Friend".into(),
                    thread_id: "wa:123@s.whatsapp.net".into(),
                    sender: "Archived Friend".into(),
                    recipients: vec!["123@s.whatsapp.net".into()],
                    subject: String::new(),
                    sent_at: 1_700_000_000,
                    sensitivity: Sensitivity::PrivateLocal,
                    body_text: "Confidential historical archive payload".into(),
                    attachments: vec![],
                    archived: true,
                }])
                .unwrap();
        }
        assert!(is_plaintext_sqlite(&db_file));

        let enc = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();
        assert!(is_encrypted_sqlite(&db_file));
        let hits = enc
            .search_messages_by_filter(
                "Confidential",
                &MessageFilter {
                    connector: Some("whatsapp"),
                    allow_private: true,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].archived);
        drop(enc);

        assert!(IndexDb::open_with_key(&db_file, Some(TEST_KEY_B)).is_err());
        assert!(IndexDb::open_with_key(&db_file, None).is_err());
    }

    #[test]
    fn get_thread_returns_latest_messages_and_archived_flag() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("threads.db");
        let mut db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();

        let batch: Vec<MessageInput> = (1..=60)
            .map(|i| MessageInput {
                id: format!("whatsapp:123@s.whatsapp.net:M{i}"),
                connector: "whatsapp".into(),
                chat_or_folder: "Friend".into(),
                thread_id: "wa:123@s.whatsapp.net".into(),
                sender: "Friend".into(),
                recipients: vec!["123@s.whatsapp.net".into()],
                subject: String::new(),
                sent_at: 1_700_000_000 + i,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: format!("Message #{i}"),
                attachments: vec![],
                archived: false,
            })
            .collect();
        db.upsert_messages_batch(&batch).unwrap();

        let latest = db.get_thread("wa:123@s.whatsapp.net", true, 20).unwrap();
        assert_eq!(latest.len(), 20);
        assert_eq!(latest.first().unwrap().body_text, "Message #41");
        assert_eq!(latest.last().unwrap().body_text, "Message #60");

        let full = db.get_thread("wa:123@s.whatsapp.net", true, 150).unwrap();
        assert_eq!(full.len(), 60);
        assert_eq!(
            db.count_thread_messages("wa:123@s.whatsapp.net", true)
                .unwrap(),
            60
        );

        db.set_thread_archived("wa:123@s.whatsapp.net", true).unwrap();
        let archived_only = db
            .search_messages_by_filter(
                "",
                &MessageFilter {
                    connector: Some("whatsapp"),
                    archived: Some(true),
                    allow_private: true,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(archived_only.len(), 1);
        assert!(archived_only[0].archived);
        assert_eq!(archived_only[0].snippet, "Message #60");

        let active_only = db
            .search_messages_by_filter(
                "",
                &MessageFilter {
                    connector: Some("whatsapp"),
                    archived: Some(false),
                    allow_private: true,
                    limit: 10,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(active_only.is_empty());
    }

    #[test]
    fn whatsapp_draft_roundtrips_with_connector() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();
        let draft = db
            .create_draft(
                &DraftInput {
                    connector: "whatsapp".into(),
                    to: vec!["100000000000001@lid".into()],
                    cc: vec![],
                    subject: "Alex Rivera".into(),
                    body: "Reached safely, talk soon!".into(),
                    attachments: vec![],
                    reply_to_message_id: Some("wa:100000000000001@lid:msg1".into()),
                },
                3600,
            )
            .unwrap();
        assert_eq!(draft.connector, "whatsapp");
        let loaded = db.get_draft(&draft.draft_id).unwrap().unwrap();
        assert_eq!(loaded.connector, "whatsapp");
        assert_eq!(loaded.to, vec!["100000000000001@lid".to_string()]);
        assert_eq!(loaded.subject, "Alex Rivera");
    }

    #[test]
    fn turn_level_hybrid_retrieval_preserves_distinct_turns_in_same_thread_and_tracks_embed_version()
    {
        let dir = tempfile::tempdir().unwrap();
        let mut db = IndexDb::open_with_key(&dir.path().join("turn_hybrid.sqlite"), None).unwrap();
        let now = crate::util::unix_secs();
        let inputs = vec![
            MessageInput {
                id: "conv1:turn1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Caroline".into(),
                thread_id: "conv1".into(),
                sender: "Caroline".into(),
                recipients: vec!["Melanie".into()],
                subject: "Session 1".into(),
                sent_at: now - 300,
                sensitivity: Sensitivity::Workspace,
                body_text: "I went to a pottery studio in Portland last weekend.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "conv1:turn2".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Caroline".into(),
                thread_id: "conv1".into(),
                sender: "Caroline".into(),
                recipients: vec!["Melanie".into()],
                subject: "Session 1".into(),
                sent_at: now - 100,
                sensitivity: Sensitivity::Workspace,
                body_text: "Also I adopted a rescue greyhound named Milo on Tuesday.".into(),
                attachments: vec![],
                archived: false,
            },
        ];
        db.upsert_messages_batch(&inputs).unwrap();

        let encode = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        // Embed turn 1 along axis 0 (pottery) and turn 2 along axis 1 (greyhound).
        let v1 = vec![1.0_f32, 0.0, 0.0, 0.0];
        let v2 = vec![0.0_f32, 1.0, 0.0, 0.0];
        db.set_message_embedding("conv1:turn1", &encode(&v1))
            .unwrap();
        db.set_message_embedding("conv1:turn2", &encode(&v2))
            .unwrap();

        // Freshly written embeddings carry CURRENT_EMBED_VERSION so stale scan returns empty.
        assert!(db
            .list_messages_stale_embeddings(CURRENT_EMBED_VERSION, 10)
            .unwrap()
            .is_empty());

        // Simulate legacy embed_version = 1 on turn1 -> stale scan picks it up cleanly.
        db.conn
            .execute(
                "UPDATE messages SET embed_version = 1 WHERE id = 'conv1:turn1'",
                [],
            )
            .unwrap();
        let stale = db
            .list_messages_stale_embeddings(CURRENT_EMBED_VERSION, 10)
            .unwrap();
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].0, "conv1:turn1");

        // Query lexically mentions "pottery" (matching turn1 in FTS) while the query vector
        // strongly points at turn2 (axis 1: greyhound). Turn-level hybrid retrieval must NOT
        // overwrite turn2's message ID onto turn1 and must return BOTH turns from `conv1`.
        let qv = vec![0.25_f32, 0.968_f32, 0.0, 0.0];
        let filter = MessageFilter {
            allow_private: true,
            limit: 5,
            ..Default::default()
        };
        let hits = db
            .search_messages_hybrid_by_filter("pottery", Some(&qv), &filter)
            .unwrap();
        let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
        assert!(
            ids.contains(&"conv1:turn1") && ids.contains(&"conv1:turn2"),
            "expected both turns in same thread_id to survive hybrid fusion, got: {ids:?}"
        );
    }
}
