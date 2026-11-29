use crate::chunker::ChunkInput;
use crate::config::{ensure_secure_file, Sensitivity};
use crate::ollama::{cosine_similarity, decode_f32_blob, rrf_fuse_ids};
use crate::redact::redact_secrets;
use crate::vault::SecretVault;
use rand::RngCore;
use rusqlite::{params, params_from_iter, types::Value, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub document_count: usize,
    pub chunk_count: usize,
    pub message_count: usize,
    pub email_count: usize,
    pub whatsapp_count: usize,
    pub pending_drafts_count: usize,
    pub embedded_chunks_count: usize,
    #[serde(default)]
    pub artifact_count: usize,
    pub db_size_bytes: u64,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftInput {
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

pub struct IndexDb {
    conn: Connection,
}

pub fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn sha256_hex(raw: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn generate_random_hex(byte_len: usize) -> String {
    let mut bytes = vec![0u8; byte_len];
    rand::thread_rng().fill_bytes(&mut bytes);
    let mut out = String::with_capacity(byte_len * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

const SEARCH_STOPWORDS: &[&str] = &[
    "do", "does", "did", "have", "has", "had", "are", "is", "was", "were", "there", "any", "some",
    "the", "and", "or", "for", "with", "from", "about", "recent", "latest", "last", "new", "my",
    "me", "i", "find", "show", "list", "search", "check", "get", "what", "which", "when", "where",
    "who", "how", "email", "emails", "mail", "inbox", "sent", "message", "messages", "whatsapp",
    "wa", "chat", "chats", "file", "files", "document", "documents", "doc", "docs", "note",
    "notes", "please", "tell", "can", "you", "could", "would", "this", "that", "these", "those",
    "into", "onto", "between", "all", "everything", "anything", "compare", "vs", "versus",
    "difference", "discrepancy",
];

/// Extract meaningful non-stopword search terms from natural-language user queries.
pub fn extract_search_terms(raw_query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in raw_query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|t| t.trim())
        .filter(|t| t.len() >= 2)
    {
        let lower = raw.to_ascii_lowercase();
        if SEARCH_STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        if !terms.contains(&lower) {
            terms.push(lower);
            if terms.len() >= 8 {
                break;
            }
        }
    }
    terms
}

/// Converts arbitrary user search text into safe stopword-free FTS5 tokens with prefix
/// matching (`"term"*`) for tokens >= 3 chars so names/partials match reliably.
fn build_fts_match(raw_query: &str, use_or: bool) -> Option<String> {
    let terms = extract_search_terms(raw_query);
    if terms.is_empty() {
        return None;
    }
    let formatted: Vec<String> = terms
        .into_iter()
        .map(|t| {
            let escaped = t.replace('"', "");
            if escaped.chars().count() >= 3 {
                format!("\"{escaped}\"*")
            } else {
                format!("\"{escaped}\"")
            }
        })
        .collect();
    let joiner = if use_or { " OR " } else { " AND " };
    Some(formatted.join(joiner))
}

const SQLITE_HEADER: &[u8; 16] = b"SQLite format 3\0";

pub fn is_valid_hex_key(key_hex: &str) -> bool {
    key_hex.len() == 64 && key_hex.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn sqlcipher_key_pragma(key_hex: &str) -> Result<String, String> {
    if !is_valid_hex_key(key_hex) {
        return Err("Invalid SQLCipher hex key length or characters".to_string());
    }
    Ok(format!("PRAGMA key = \"x'{key_hex}'\";"))
}

pub fn is_plaintext_sqlite(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 16];
    matches!(f.read_exact(&mut buf), Ok(()) if &buf == SQLITE_HEADER)
}

pub fn is_encrypted_sqlite(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(meta) if meta.len() >= 16 => !is_plaintext_sqlite(path),
        _ => false,
    }
}

/// Atomically encrypts an existing plaintext SQLite file (including WAL contents) in place using SQLCipher.
pub fn migrate_sqlite_to_sqlcipher_if_plaintext(path: &Path, key_hex: &str) -> Result<bool, String> {
    if !path.exists() || !is_plaintext_sqlite(path) {
        return Ok(false);
    }
    let key_pragma = sqlcipher_key_pragma(key_hex)?;
    let tmp_path = path.with_extension(format!("enc.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp_path);
    ensure_secure_file(&tmp_path).map_err(|e| format!("Failed creating encrypted temp DB: {e}"))?;

    {
        let conn = Connection::open(path)
            .map_err(|e| format!("Failed opening plaintext DB for migration: {e}"))?;
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        let escaped_tmp = tmp_path.to_string_lossy().replace('\'', "''");
        let export_sql = format!(
            "ATTACH DATABASE '{escaped_tmp}' AS encrypted KEY \"x'{key_hex}'\";\n\
             SELECT sqlcipher_export('encrypted');\n\
             DETACH DATABASE encrypted;"
        );
        conn.execute_batch(&export_sql)
            .map_err(|e| format!("Failed migrating SQLite DB to SQLCipher: {e}"))?;
    }

    // Verify encrypted temp DB actually unlocks cleanly with the new key before swapping.
    {
        let verify = Connection::open(&tmp_path)
            .map_err(|e| format!("Failed verifying encrypted DB: {e}"))?;
        verify
            .execute_batch(&format!("{key_pragma}\nSELECT count(*) FROM sqlite_master;"))
            .map_err(|e| format!("Encrypted DB verification failed: {e}"))?;
    }

    for suffix in ["-wal", "-shm"] {
        let sidecar = std::path::PathBuf::from(format!("{}{suffix}", path.display()));
        if sidecar.exists() {
            let _ = std::fs::remove_file(&sidecar);
        }
    }
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("Failed replacing plaintext DB with encrypted DB: {e}"))?;
    let _ = ensure_secure_file(path);
    Ok(true)
}

/// Reads persisted `(lid, phone_number)` pairs from the encrypted `whatsapp.db` store.
pub fn read_wa_lid_mappings(wa_db_path: &Path, key_hex: &str) -> Vec<(String, String)> {
    if !wa_db_path.exists() {
        return Vec::new();
    }
    let Ok(pragma) = sqlcipher_key_pragma(key_hex) else {
        return Vec::new();
    };
    let Ok(conn) = Connection::open(wa_db_path) else {
        return Vec::new();
    };
    if conn
        .execute_batch(&format!("{pragma}\nPRAGMA busy_timeout = 3000;\nSELECT count(*) FROM sqlite_master;"))
        .is_err()
    {
        return Vec::new();
    }
    let Ok(mut stmt) = conn.prepare("SELECT lid, phone_number FROM lid_pn_mapping") else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) else {
        return Vec::new();
    };
    rows.filter_map(Result::ok).collect()
}

/// Resets WhatsApp AppState collection version cursors and cached `push_name` while preserving
/// device identity, Signal sessions, and `app_state_keys` so `whatsapp-rust` performs a fresh
/// AppState bootstrap (re-emitting `ArchiveUpdate`, `ContactUpdate`, and `push_name`).
pub fn reset_wa_appstate_for_archive_sync(wa_db_path: &Path, key_hex: &str) -> Result<bool, String> {
    if !wa_db_path.exists() {
        return Ok(false);
    }
    let pragma = sqlcipher_key_pragma(key_hex)?;
    let mut conn = Connection::open(wa_db_path)
        .map_err(|e| format!("Failed opening whatsapp.db for AppState reset: {e}"))?;
    conn.execute_batch(&format!(
        "{pragma}\nPRAGMA busy_timeout = 3000;\nSELECT count(*) FROM sqlite_master;"
    ))
    .map_err(|e| format!("Failed unlocking whatsapp.db: {e}"))?;

    let has_versions: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='app_state_versions'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if has_versions == 0 {
        return Ok(false);
    }

    let tx = conn.transaction().map_err(|e| e.to_string())?;
    tx.execute(
        "DELETE FROM app_state_versions WHERE name IN ('regular', 'regular_low', 'regular_high', 'critical_block', 'critical_unblock_low')",
        [],
    )
    .map_err(|e| e.to_string())?;
    let _ = tx.execute(
        "DELETE FROM app_state_mutation_macs WHERE name IN ('regular', 'regular_low', 'regular_high', 'critical_block', 'critical_unblock_low')",
        [],
    );
    let _ = tx.execute("UPDATE device SET push_name = ''", []);
    tx.commit().map_err(|e| e.to_string())?;
    Ok(true)
}

impl IndexDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        let key_hex = SecretVault::Keyring.get_or_create_db_key_blocking()?;
        Self::open_with_key(path, Some(&key_hex))
    }

    pub fn open_with_key(path: &Path, key_hex: Option<&str>) -> Result<Self, String> {
        if let Some(k) = key_hex {
            let _ = migrate_sqlite_to_sqlcipher_if_plaintext(path, k)?;
        }
        ensure_secure_file(path).map_err(|e| format!("Failed preparing DB path: {e}"))?;
        let conn = Connection::open(path).map_err(|e| format!("Failed opening SQLite DB: {e}"))?;
        let _ = ensure_secure_file(path);
        if let Some(k) = key_hex {
            let pragma = sqlcipher_key_pragma(k)?;
            conn.execute_batch(&format!("{pragma}\nSELECT count(*) FROM sqlite_master;"))
                .map_err(|e| format!("Failed unlocking encrypted database: {e}"))?;
        }

        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 3000;

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL,
                sensitivity TEXT NOT NULL,
                title TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                indexed_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.id, old.text);
            END;

            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                title,
                path,
                content='documents',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                INSERT INTO documents_fts(rowid, title, path) VALUES (new.id, new.title, new.path);
            END;

            CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                INSERT INTO documents_fts(documents_fts, rowid, title, path) VALUES('delete', old.id, old.title, old.path);
            END;

            CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
                INSERT INTO documents_fts(documents_fts, rowid, title, path) VALUES('delete', old.id, old.title, old.path);
                INSERT INTO documents_fts(rowid, title, path) VALUES (new.id, new.title, new.path);
            END;

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                connector TEXT NOT NULL,
                chat_or_folder TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                sender TEXT NOT NULL,
                recipients_json TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT '',
                sent_at INTEGER NOT NULL,
                sensitivity TEXT NOT NULL,
                body_text TEXT NOT NULL,
                attachments_json TEXT NOT NULL DEFAULT '[]',
                archived INTEGER NOT NULL DEFAULT 0,
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_messages_thread_sent ON messages(thread_id, sent_at);
            CREATE INDEX IF NOT EXISTS idx_messages_sent ON messages(sent_at DESC);

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                subject,
                sender,
                chat_or_folder,
                body_text,
                content='messages',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                INSERT INTO messages_fts(rowid, subject, sender, chat_or_folder, body_text)
                VALUES (new.rowid, new.subject, new.sender, new.chat_or_folder, new.body_text);
            END;

            CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, subject, sender, chat_or_folder, body_text)
                VALUES ('delete', old.rowid, old.subject, old.sender, old.chat_or_folder, old.body_text);
            END;

            CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, subject, sender, chat_or_folder, body_text)
                VALUES ('delete', old.rowid, old.subject, old.sender, old.chat_or_folder, old.body_text);
                INSERT INTO messages_fts(rowid, subject, sender, chat_or_folder, body_text)
                VALUES (new.rowid, new.subject, new.sender, new.chat_or_folder, new.body_text);
            END;

            CREATE TABLE IF NOT EXISTS sync_state (
                folder_key TEXT PRIMARY KEY,
                uid_validity INTEGER NOT NULL,
                last_uid INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS drafts (
                draft_id TEXT PRIMARY KEY,
                connector TEXT NOT NULL,
                to_json TEXT NOT NULL,
                cc_json TEXT NOT NULL DEFAULT '[]',
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                attachments_json TEXT NOT NULL DEFAULT '[]',
                reply_to_message_id TEXT,
                status TEXT NOT NULL,
                approval_nonce_hash TEXT,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                sent_message_id TEXT
            );

            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                body_text TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                sensitivity TEXT NOT NULL DEFAULT 'workspace',
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_artifacts_updated ON artifacts(updated_at DESC);

            CREATE VIRTUAL TABLE IF NOT EXISTS artifacts_fts USING fts5(
                title,
                body_text,
                content='artifacts',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS artifacts_ai AFTER INSERT ON artifacts BEGIN
                INSERT INTO artifacts_fts(rowid, title, body_text)
                VALUES (new.rowid, new.title, new.body_text);
            END;

            CREATE TRIGGER IF NOT EXISTS artifacts_ad AFTER DELETE ON artifacts BEGIN
                INSERT INTO artifacts_fts(artifacts_fts, rowid, title, body_text)
                VALUES ('delete', old.rowid, old.title, old.body_text);
            END;

            CREATE TRIGGER IF NOT EXISTS artifacts_au AFTER UPDATE ON artifacts BEGIN
                INSERT INTO artifacts_fts(artifacts_fts, rowid, title, body_text)
                VALUES ('delete', old.rowid, old.title, old.body_text);
                INSERT INTO artifacts_fts(rowid, title, body_text)
                VALUES (new.rowid, new.title, new.body_text);
            END;

            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_threads (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_threads_updated ON chat_threads(updated_at DESC);
            ",
        )
        .map_err(|e| format!("Failed initializing schema: {e}"))?;

        // Ensure forward schema compatibility if upgrading from v0.4.0 DB
        let has_reply_col: bool = conn
            .prepare("SELECT COUNT(*) FROM pragma_table_info('drafts') WHERE name = 'reply_to_message_id'")
            .and_then(|mut s| s.query_row([], |r| r.get::<_, i64>(0)))
            .map(|c| c > 0)
            .unwrap_or(true);
        if !has_reply_col {
            conn.execute("ALTER TABLE drafts ADD COLUMN reply_to_message_id TEXT", [])
                .map_err(|e| format!("Failed migrating drafts schema: {e}"))?;
        }

        let has_archived_col: bool = conn
            .prepare("SELECT COUNT(*) FROM pragma_table_info('messages') WHERE name = 'archived'")
            .and_then(|mut s| s.query_row([], |r| r.get::<_, i64>(0)))
            .map(|c| c > 0)
            .unwrap_or(true);
        if !has_archived_col {
            conn.execute(
                "ALTER TABLE messages ADD COLUMN archived INTEGER NOT NULL DEFAULT 0",
                [],
            )
            .map_err(|e| format!("Failed migrating messages.archived column: {e}"))?;
            let _ = conn.execute(
                "UPDATE messages SET archived = 1
                 WHERE connector = 'email'
                   AND (LOWER(chat_or_folder) = 'archive'
                        OR LOWER(chat_or_folder) = 'archives'
                        OR LOWER(chat_or_folder) LIKE '%/archive'
                        OR LOWER(chat_or_folder) = '[gmail]/all mail')",
                [],
            );
        }

        Ok(Self { conn })
    }

    // -------------------------------------------------------------------------
    // Documents & Chunks
    // -------------------------------------------------------------------------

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

    pub fn upsert_document(
        &mut self,
        path: &str,
        source_type: &str,
        sensitivity: Sensitivity,
        title: &str,
        mtime_ns: i64,
        size_bytes: i64,
        content_hash: &str,
        chunks: &[ChunkInput],
    ) -> Result<(), String> {
        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        let now = unix_secs();

        let existing_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM documents WHERE path = ?1",
                params![path],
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
                    source_type,
                    sensitivity.as_str(),
                    title,
                    mtime_ns,
                    size_bytes,
                    content_hash,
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
                    path,
                    source_type,
                    sensitivity.as_str(),
                    title,
                    mtime_ns,
                    size_bytes,
                    content_hash,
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
            for c in chunks {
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

    pub fn prune_missing(&self, live_paths: &HashSet<String>) -> Result<usize, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM documents")
            .map_err(|e| e.to_string())?;
        let existing: Vec<String> = stmt
            .query_map([], |row| row.get(0))
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;

        let mut removed = 0usize;
        for p in existing {
            if !live_paths.contains(&p) {
                removed += self.delete_document(&p)?;
            }
        }
        Ok(removed)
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
        let mut by_path: HashMap<String, DocumentHit> = HashMap::new();
        for mut hit in self.run_doc_fts_query(
            &strict_match,
            path_prefix,
            file_types,
            allow_private,
            clamped_limit,
        )? {
            hit.score += 1.0;
            by_path.insert(hit.path.clone(), hit);
        }

        if by_path.len() < clamped_limit {
            if let Some(broad_match) = build_fts_match(query, true) {
                if broad_match != strict_match {
                    for hit in self.run_doc_fts_query(
                        &broad_match,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit * 2,
                    )? {
                        by_path.entry(hit.path.clone()).or_insert(hit);
                    }
                }
            }
        }

        let mut hits: Vec<DocumentHit> = by_path
            .into_values()
            .map(|mut h| {
                let lower_title = h.title.to_ascii_lowercase();
                let title_matches = terms.iter().filter(|t| lower_title.contains(t.as_str())).count();
                if title_matches >= 2 {
                    h.score += (title_matches as f64) * 3.0;
                }
                h
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(clamped_limit);
        Ok(hits)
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
                let best_text = if !snip.trim().is_empty() { snip } else { full_chunk };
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

    /// Re-scrubs previously indexed message headers and bodies to strip newly filtered
    /// HTML filler characters and rebuilds `messages_fts` if any rows changed.
    pub fn resanitize_messages(&mut self) -> Result<usize, String> {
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

        let mut dirty = Vec::new();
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
                dirty.push((id, clean_sender, clean_subject, clean_body));
            }
        }
        drop(stmt);

        if dirty.is_empty() {
            return Ok(0);
        }

        let tx = self.conn.transaction().map_err(|e| e.to_string())?;
        {
            let mut upd = tx
                .prepare("UPDATE messages SET sender = ?1, subject = ?2, body_text = ?3 WHERE id = ?4")
                .map_err(|e| e.to_string())?;
            for (id, s, subj, b) in &dirty {
                upd.execute(params![s, subj, b, id]).map_err(|e| e.to_string())?;
            }
        }
        tx.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')", [])
            .map_err(|e| e.to_string())?;
        tx.commit().map_err(|e| e.to_string())?;
        Ok(dirty.len())
    }

    // -------------------------------------------------------------------------
    // Messages & Sync Cursors (Email / Messaging)
    // -------------------------------------------------------------------------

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
        tx.commit().map_err(|e| e.to_string())?;
        Ok(count)
    }

    pub fn search_messages(
        &self,
        query: &str,
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        self.search_messages_filtered(
            query,
            connector,
            sender,
            since_ts,
            None,
            allow_private,
            limit,
        )
    }

    pub fn search_messages_filtered(
        &self,
        query: &str,
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        archived: Option<bool>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let clamped_limit = limit.clamp(1, 50);

        if query.trim().is_empty() {
            return self.recent_messages(
                connector,
                sender,
                since_ts,
                archived,
                allow_private,
                clamped_limit,
            );
        }

        let Some(strict_match) = build_fts_match(query, false) else {
            return self.recent_messages(
                connector,
                sender,
                since_ts,
                archived,
                allow_private,
                clamped_limit,
            );
        };

        let mut hits = self.run_msg_fts_query(
            &strict_match,
            connector,
            sender,
            since_ts,
            archived,
            allow_private,
            clamped_limit,
        )?;
        if hits.is_empty() {
            if let Some(broad_match) = build_fts_match(query, true) {
                if broad_match != strict_match {
                    hits = self.run_msg_fts_query(
                        &broad_match,
                        connector,
                        sender,
                        since_ts,
                        archived,
                        allow_private,
                        clamped_limit,
                    )?;
                }
            }
        }
        Ok(hits)
    }

    fn recent_messages(
        &self,
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        archived: Option<bool>,
        allow_private: bool,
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
        append_msg_filters(
            &mut inner,
            &mut bind,
            connector,
            sender,
            since_ts,
            None,
            allow_private,
        );
        let mut sql = format!(
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at, sensitivity, body_text, attachments_json, thread_archived
             FROM ({inner})
             WHERE rn = 1"
        );
        if let Some(arch) = archived {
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
                    snippet: trim_snippet(&redact_secrets(&body), 500),
                    attachments,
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
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        archived: Option<bool>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut sql = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity,
                    snippet(messages_fts, 3, '[', ']', ' ... ', 36) AS snip,
                    m.body_text, m.attachments_json, bm25(messages_fts, 4.0, 3.0, 1.5, 2.0) AS rank,
                    m.archived
             FROM messages_fts
             JOIN messages m ON messages_fts.rowid = m.rowid
             WHERE messages_fts MATCH ?",
        );
        let mut bind: Vec<Value> = vec![Value::Text(fts_expr.to_string())];
        append_msg_filters(
            &mut sql,
            &mut bind,
            connector,
            sender,
            since_ts,
            archived,
            allow_private,
        );
        sql.push_str(" ORDER BY rank ASC LIMIT ?");
        bind.push(Value::Integer(limit as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let snip: String = row.get(8)?;
                let body: String = row.get(9)?;
                let att_raw: String = row.get(10)?;
                let rank: f64 = row.get(11)?;
                let archived_int: i64 = row.get(12)?;
                let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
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
                    attachments,
                    score: (-rank).max(0.01),
                    archived: archived_int != 0,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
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

    pub fn count_thread_messages(&self, thread_id: &str, allow_private: bool) -> Result<usize, String> {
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

    pub fn get_message_header_for_reply(
        &self,
        msg_id: &str,
    ) -> Result<Option<(String, String)>, String> {
        self.conn
            .query_row(
                "SELECT thread_id, subject FROM messages WHERE id = ?1",
                params![msg_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn get_sync_state(&self, folder_key: &str) -> Result<Option<(u32, u32)>, String> {
        self.conn
            .query_row(
                "SELECT uid_validity, last_uid FROM sync_state WHERE folder_key = ?1",
                params![folder_key],
                |row| Ok((row.get::<_, i64>(0)? as u32, row.get::<_, i64>(1)? as u32)),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn set_sync_state(
        &self,
        folder_key: &str,
        uid_validity: u32,
        last_uid: u32,
    ) -> Result<(), String> {
        let now = unix_secs();
        self.conn
            .execute(
                "INSERT INTO sync_state (folder_key, uid_validity, last_uid, updated_at) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(folder_key) DO UPDATE SET uid_validity = excluded.uid_validity, last_uid = excluded.last_uid, updated_at = excluded.updated_at",
                params![folder_key, uid_validity as i64, last_uid as i64, now],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn get_kv(&self, key: &str) -> Result<Option<String>, String> {
        self.conn
            .query_row(
                "SELECT value FROM kv_state WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn set_kv(&self, key: &str, value: &str) -> Result<(), String> {
        let now = unix_secs();
        self.conn
            .execute(
                "INSERT INTO kv_state (key, value, updated_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                params![key, value, now],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Returns `(chat_jid, oldest_msg_id, is_from_me, oldest_sent_at)` for each WhatsApp thread.
    pub fn list_whatsapp_backfill_targets(&self) -> Result<Vec<(String, String, bool, i64)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT m.id, m.thread_id, m.sender, m.sent_at
                 FROM messages m
                 JOIN (
                     SELECT thread_id, MIN(sent_at) AS min_ts
                     FROM messages
                     WHERE connector = 'whatsapp' AND sent_at > 0
                     GROUP BY thread_id
                 ) oldest ON oldest.thread_id = m.thread_id AND oldest.min_ts = m.sent_at
                 WHERE m.connector = 'whatsapp'
                 GROUP BY m.thread_id
                 ORDER BY oldest.min_ts DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            let (id, thread_id, sender, sent_at) = row.map_err(|e| e.to_string())?;
            let chat_jid = thread_id.strip_prefix("wa:").unwrap_or(&thread_id).to_string();
            let prefix = format!("whatsapp:{chat_jid}:");
            if let Some(msg_id) = id.strip_prefix(&prefix) {
                if !msg_id.is_empty() {
                    out.push((chat_jid, msg_id.to_string(), sender == "Me", sent_at));
                }
            }
        }
        Ok(out)
    }

    pub fn count_whatsapp_messages_in_chat(&self, chat_jid: &str) -> Result<usize, String> {
        let tid = format!("wa:{chat_jid}");
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE connector = 'whatsapp' AND thread_id = ?1",
                params![tid],
                |r| r.get::<_, i64>(0),
            )
            .map(|c| c as usize)
            .map_err(|e| e.to_string())
    }

    pub fn update_whatsapp_chat_label(&self, chat_jid: &str, new_label: &str) -> Result<usize, String> {
        let trimmed = new_label.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let tid = format!("wa:{chat_jid}");
        self.conn
            .execute(
                "UPDATE messages SET chat_or_folder = ?1 WHERE connector = 'whatsapp' AND thread_id = ?2 AND chat_or_folder != ?1",
                params![trimmed, tid],
            )
            .map_err(|e| e.to_string())
    }

    pub fn load_whatsapp_archived_threads(&self) -> Result<Vec<(String, bool)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT thread_id, MAX(archived) FROM messages WHERE connector = 'whatsapp' GROUP BY thread_id",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                let tid: String = r.get(0)?;
                let arch: i64 = r.get(1)?;
                Ok((tid.strip_prefix("wa:").unwrap_or(&tid).to_string(), arch != 0))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn delete_kv_prefix(&self, prefix: &str) -> Result<usize, String> {
        let escaped = prefix.replace('%', "\\%").replace('_', "\\_");
        self.conn
            .execute(
                "DELETE FROM kv_state WHERE key LIKE ?1 ESCAPE '\\'",
                params![format!("{escaped}%")],
            )
            .map_err(|e| e.to_string())
    }

    pub fn list_chat_threads(&self, limit: usize) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT payload_json FROM chat_threads ORDER BY updated_at DESC LIMIT ?1")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |r| r.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn upsert_chat_thread(
        &self,
        id: &str,
        title: &str,
        updated_at: i64,
        payload_json: &str,
    ) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT INTO chat_threads (id, title, updated_at, payload_json)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(id) DO UPDATE SET title = excluded.title, updated_at = excluded.updated_at, payload_json = excluded.payload_json",
                params![id, title, updated_at, payload_json],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn delete_chat_thread(&self, id: &str) -> Result<usize, String> {
        self.conn
            .execute("DELETE FROM chat_threads WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())
    }

    pub fn clear_chat_threads(&self) -> Result<usize, String> {
        self.conn
            .execute("DELETE FROM chat_threads", [])
            .map_err(|e| e.to_string())
    }

    // -------------------------------------------------------------------------
    // Two-Phase Email Drafts
    // -------------------------------------------------------------------------

    pub fn create_draft(&self, input: &DraftInput, ttl_secs: i64) -> Result<DraftRecord, String> {
        let now = unix_secs();
        let expires_at = now + ttl_secs.max(60);
        let draft_id = format!("dr_{}", &generate_random_hex(6));
        let to_json = serde_json::to_string(&input.to).map_err(|e| e.to_string())?;
        let cc_json = serde_json::to_string(&input.cc).map_err(|e| e.to_string())?;
        let att_json = serde_json::to_string(&input.attachments).map_err(|e| e.to_string())?;

        self.conn
            .execute(
                "INSERT INTO drafts (draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at)
                 VALUES (?1, 'email', ?2, ?3, ?4, ?5, ?6, ?7, 'pending', ?8, ?9)",
                params![
                    &draft_id,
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
            connector: "email".into(),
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

    pub fn expire_stale_drafts(&self) -> Result<(), String> {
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

    pub fn get_draft(&self, draft_id: &str) -> Result<Option<DraftRecord>, String> {
        self.expire_stale_drafts()?;
        self.conn
            .query_row(
                "SELECT draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at, sent_message_id
                 FROM drafts WHERE draft_id = ?1",
                params![draft_id],
                row_to_draft,
            )
            .optional()
            .map_err(|e| e.to_string())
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
        let to_json = serde_json::to_string(to).map_err(|e| e.to_string())?;
        let cc_json = serde_json::to_string(cc).map_err(|e| e.to_string())?;
        let changed = if let Some(atts) = attachments {
            let att_json = serde_json::to_string(atts).map_err(|e| e.to_string())?;
            self.conn
                .execute(
                    "UPDATE drafts SET to_json = ?1, cc_json = ?2, subject = ?3, body = ?4, attachments_json = ?5
                     WHERE draft_id = ?6 AND status IN ('pending', 'awaiting_ui')",
                    params![to_json, cc_json, subject, body, att_json, draft_id],
                )
                .map_err(|e| e.to_string())?
        } else {
            self.conn
                .execute(
                    "UPDATE drafts SET to_json = ?1, cc_json = ?2, subject = ?3, body = ?4
                     WHERE draft_id = ?5 AND status IN ('pending', 'awaiting_ui')",
                    params![to_json, cc_json, subject, body, draft_id],
                )
                .map_err(|e| e.to_string())?
        };
        if changed == 0 {
            return Err("Draft not found or no longer editable.".to_string());
        }
        self.get_draft(draft_id)?
            .ok_or_else(|| "Updated draft disappeared unexpectedly.".to_string())
    }

    pub fn list_drafts(&self, include_closed: bool) -> Result<Vec<DraftRecord>, String> {
        self.expire_stale_drafts()?;
        let sql = if include_closed {
            "SELECT draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at, sent_message_id
             FROM drafts ORDER BY created_at DESC LIMIT 30"
        } else {
            "SELECT draft_id, connector, to_json, cc_json, subject, body, attachments_json, reply_to_message_id, status, created_at, expires_at, sent_message_id
             FROM drafts WHERE status IN ('pending', 'awaiting_ui') ORDER BY created_at DESC LIMIT 30"
        };

        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], row_to_draft)
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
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
        let stored: Option<String> = self
            .conn
            .query_row(
                "SELECT approval_nonce_hash FROM drafts WHERE draft_id = ?1",
                params![draft_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?
            .flatten();
        Ok(stored.as_deref() == Some(expected_hash.as_str()))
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

    pub fn list_chunks_missing_embeddings(&self, limit: usize) -> Result<Vec<(i64, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.id, (d.title || '\n' || c.text) FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE c.embedding IS NULL ORDER BY d.mtime_ns DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |row| Ok((row.get(0)?, row.get(1)?)))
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

    pub fn list_messages_missing_embeddings(&self, limit: usize) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, (subject || '\nFrom: ' || sender || '\n' || body_text) FROM messages
                 WHERE embedding IS NULL ORDER BY sent_at DESC LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |row| Ok((row.get(0)?, row.get(1)?)))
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
        let fts_hits = self.search_documents(query, path_prefix, file_types, allow_private, clamped_limit * 2)?;
        let Some(q_vec) = query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };
        let terms = extract_search_terms(query);
        let min_sim: f32 = if fts_hits.is_empty() { 0.62 } else { 0.44 };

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

        let mut vec_scored: Vec<(String, f32)> = Vec::new();
        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let path: String = row.get(0)?;
                let title: String = row.get(1)?;
                let source_type: String = row.get(2)?;
                let sensitivity: String = row.get(3)?;
                let start_line: i64 = row.get(4)?;
                let end_line: i64 = row.get(5)?;
                let text: String = row.get(6)?;
                let blob: Vec<u8> = row.get(7)?;
                Ok((path, title, source_type, sensitivity, start_line, end_line, text, blob))
            })
            .map_err(|e| e.to_string())?;

        for row_res in rows {
            let (path, title, source_type, sensitivity, start_line, end_line, text, blob) =
                row_res.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if sim >= min_sim {
                vec_scored.push((path.clone(), sim));
                by_path.entry(path.clone()).or_insert_with(|| DocumentHit {
                    path,
                    title,
                    source_type,
                    sensitivity,
                    start_line: start_line as usize,
                    end_line: end_line as usize,
                    snippet: center_snippet(&redact_secrets(&text), &terms, 700),
                    score: sim as f64,
                });
            }
        }

        vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut seen = HashSet::new();
        let vec_order: Vec<String> = vec_scored
            .into_iter()
            .filter(|(p, _)| seen.insert(p.clone()))
            .take(clamped_limit * 2)
            .map(|(p, _)| p)
            .collect();
        let fts_order: Vec<String> = fts_hits.into_iter().map(|h| h.path).collect();

        let fused = rrf_fuse_ids(&fts_order, &vec_order, clamped_limit);
        Ok(fused
            .into_iter()
            .filter_map(|(path, score)| {
                by_path.remove(&path).map(|mut h| {
                    h.score = score;
                    h
                })
            })
            .collect())
    }

    pub fn search_messages_hybrid(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        self.search_messages_hybrid_filtered(
            query,
            query_vec,
            connector,
            sender,
            since_ts,
            None,
            allow_private,
            limit,
        )
    }

    pub fn search_messages_hybrid_filtered(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        connector: Option<&str>,
        sender: Option<&str>,
        since_ts: Option<i64>,
        archived: Option<bool>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let clamped_limit = limit.clamp(1, 50);
        let fts_hits = self.search_messages_filtered(
            query,
            connector,
            sender,
            since_ts,
            archived,
            allow_private,
            clamped_limit * 2,
        )?;
        let Some(q_vec) = query_vec.filter(|v| !v.is_empty() && !query.trim().is_empty()) else {
            return Ok(fts_hits.into_iter().take(clamped_limit).collect());
        };
        let terms = extract_search_terms(query);
        let min_sim: f32 = if fts_hits.is_empty() { 0.62 } else { 0.44 };

        let mut vec_sql = String::from(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity, m.body_text, m.attachments_json, m.embedding, m.archived
             FROM messages m WHERE m.embedding IS NOT NULL",
        );
        let mut bind: Vec<Value> = Vec::new();
        append_msg_filters(
            &mut vec_sql,
            &mut bind,
            connector,
            sender,
            since_ts,
            archived,
            allow_private,
        );
        vec_sql.push_str(" ORDER BY m.sent_at DESC LIMIT 2000");

        let mut stmt = self.conn.prepare(&vec_sql).map_err(|e| e.to_string())?;
        let mut by_id: HashMap<String, MessageHit> = fts_hits
            .iter()
            .map(|m| (m.id.clone(), m.clone()))
            .collect();
        let mut vec_scored: Vec<(String, f32)> = Vec::new();

        let rows = stmt
            .query_map(params_from_iter(bind), |row| {
                let id: String = row.get(0)?;
                let conn: String = row.get(1)?;
                let folder: String = row.get(2)?;
                let thread_id: String = row.get(3)?;
                let sender: String = row.get(4)?;
                let subject: String = row.get(5)?;
                let sent_at: i64 = row.get(6)?;
                let sensitivity: String = row.get(7)?;
                let body: String = row.get(8)?;
                let att_raw: String = row.get(9)?;
                let blob: Vec<u8> = row.get(10)?;
                let archived_int: i64 = row.get(11)?;
                Ok((id, conn, folder, thread_id, sender, subject, sent_at, sensitivity, body, att_raw, blob, archived_int != 0))
            })
            .map_err(|e| e.to_string())?;

        for row_res in rows {
            let (id, conn, folder, thread_id, sender, subject, sent_at, sensitivity, body, att_raw, blob, archived) =
                row_res.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if sim >= min_sim {
                vec_scored.push((id.clone(), sim));
                let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
                by_id.entry(id.clone()).or_insert_with(|| MessageHit {
                    id,
                    connector: conn,
                    chat_or_folder: folder,
                    thread_id,
                    sender,
                    subject,
                    sent_at,
                    sensitivity,
                    snippet: center_snippet(&redact_secrets(&body), &terms, 600),
                    attachments,
                    score: sim as f64,
                    archived,
                });
            }
        }

        vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let vec_order: Vec<String> = vec_scored.into_iter().take(clamped_limit * 2).map(|(id, _)| id).collect();
        let fts_order: Vec<String> = fts_hits.into_iter().map(|h| h.id).collect();
        let fused = rrf_fuse_ids(&fts_order, &vec_order, clamped_limit);
        Ok(fused
            .into_iter()
            .filter_map(|(id, score)| {
                by_id.remove(&id).map(|mut h| {
                    h.score = score;
                    h
                })
            })
            .collect())
    }

    pub fn stats(&self, db_file: Option<&Path>) -> Result<IndexStats, String> {
        let document_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM documents", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let chunk_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let embedded_chunks_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let message_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let email_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM messages WHERE connector = 'email'", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let whatsapp_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM messages WHERE connector = 'whatsapp'", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let pending_drafts_count: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM drafts WHERE status IN ('pending', 'awaiting_ui')",
                [],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        let artifact_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM artifacts", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let db_size_bytes = db_file
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(IndexStats {
            document_count: document_count as usize,
            chunk_count: chunk_count as usize,
            message_count: message_count as usize,
            email_count: email_count as usize,
            whatsapp_count: whatsapp_count as usize,
            pending_drafts_count: pending_drafts_count as usize,
            embedded_chunks_count: embedded_chunks_count as usize,
            artifact_count: artifact_count as usize,
            db_size_bytes,
        })
    }

    // -------------------------------------------------------------------------
    // Saved Chats & Created Artifacts Index
    // -------------------------------------------------------------------------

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
            .query_map(params![limit.clamp(1, 100) as i64], |r| Ok((r.get(0)?, r.get(1)?)))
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
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, f64>(6)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for r in rows {
            let (id, kind, title, body, sensitivity, updated_at, rank) = r.map_err(|e| e.to_string())?;
            out.push(ArtifactHit {
                id,
                kind,
                title,
                snippet: redact_secrets(&body),
                sensitivity,
                updated_at,
                score: -rank,
            });
        }
        Ok(out)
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
        let mut fts_hits = match build_fts_match(query, false) {
            Some(strict) => {
                let mut h = self.run_artifact_fts(&strict, clamped_limit * 2)?;
                if h.is_empty() {
                    if let Some(broad) = build_fts_match(query, true) {
                        if broad != strict {
                            h = self.run_artifact_fts(&broad, clamped_limit * 2)?;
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
        let min_sim: f32 = if fts_hits.is_empty() { 0.62 } else { 0.44 };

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
            let (id, kind, title, body, sensitivity, updated_at, blob) = r.map_err(|e| e.to_string())?;
            let emb = decode_f32_blob(&blob);
            let sim = cosine_similarity(q_vec, &emb);
            if sim >= min_sim {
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
        vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let vec_order: Vec<String> = vec_scored.into_iter().take(clamped_limit * 2).map(|(id, _)| id).collect();
        let fts_order: Vec<String> = fts_hits.into_iter().map(|h| h.id).collect();
        let fused = rrf_fuse_ids(&fts_order, &vec_order, clamped_limit);
        Ok(fused
            .into_iter()
            .filter_map(|(id, score)| {
                by_id.remove(&id).map(|mut h| {
                    h.score = score;
                    h
                })
            })
            .collect())
    }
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
            sql.push_str(" AND (d.path = ? OR d.path LIKE ?)");
            bind.push(Value::Text(p.to_string()));
            let with_slash = if p.ends_with('/') {
                format!("{p}%")
            } else {
                format!("{p}/%")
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

fn append_msg_filters(
    sql: &mut String,
    bind: &mut Vec<Value>,
    connector: Option<&str>,
    sender: Option<&str>,
    since_ts: Option<i64>,
    archived: Option<bool>,
    allow_private: bool,
) {
    if !allow_private {
        sql.push_str(" AND m.sensitivity != 'private_local'");
    }
    if let Some(arch) = archived {
        sql.push_str(" AND m.archived = ?");
        bind.push(Value::Integer(if arch { 1 } else { 0 }));
    }
    if let Some(conn) = connector {
        let c = conn.trim();
        if !c.is_empty() && c != "all" {
            sql.push_str(" AND m.connector = ?");
            bind.push(Value::Text(c.to_string()));
        }
    }
    if let Some(s) = sender {
        let clean = s.trim();
        if !clean.is_empty() {
            sql.push_str(" AND LOWER(m.sender) LIKE ?");
            bind.push(Value::Text(format!("%{}%", clean.to_ascii_lowercase())));
        }
    }
    if let Some(ts) = since_ts {
        sql.push_str(" AND m.sent_at >= ?");
        bind.push(Value::Integer(ts));
    }
}

fn center_snippet(text: &str, terms: &[String], max_chars: usize) -> String {
    let clean = text.trim();
    if clean.chars().count() <= max_chars || terms.is_empty() {
        return trim_snippet(clean, max_chars);
    }
    let lower = clean.to_ascii_lowercase();
    let best_byte = terms
        .iter()
        .filter_map(|t| lower.find(t.as_str()))
        .min();
    let Some(byte_pos) = best_byte else {
        return trim_snippet(clean, max_chars);
    };
    let match_char = clean[..byte_pos].chars().count();
    let total_chars = clean.chars().count();
    let lead = (max_chars / 3).min(match_char);
    let start_char = match_char.saturating_sub(lead);
    let end_char = (start_char + max_chars).min(total_chars);
    let slice: String = clean.chars().skip(start_char).take(end_char - start_char).collect();
    match (start_char > 0, end_char < total_chars) {
        (true, true) => format!("...{}...", slice.trim()),
        (true, false) => format!("...{}", slice.trim()),
        (false, true) => format!("{}...", slice.trim()),
        (false, false) => slice.trim().to_string(),
    }
}

fn trim_snippet(text: &str, max_chars: usize) -> String {
    let clean = text.trim();
    if clean.chars().count() <= max_chars {
        return clean.to_string();
    }
    let truncated: String = clean.chars().take(max_chars).collect();
    format!("{truncated}...")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    const TEST_KEY_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const TEST_KEY_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    #[test]
    fn fts_search_respects_privacy_and_updates() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let mut db = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();
        assert!(is_encrypted_sqlite(&db_file));

        db.upsert_document(
            "/home/user/Desktop/pricing.md",
            "markdown",
            Sensitivity::Workspace,
            "Q4 Pricing Sheet",
            100,
            250,
            "hash1",
            &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 5,
                text: "Enterprise seat rate is $42/month with annual discount.".into(),
            }],
        )
        .unwrap();

        db.upsert_document(
            "/home/user/Documents/Taxes/return.pdf",
            "pdf",
            Sensitivity::PrivateLocal,
            "Tax Return",
            100,
            500,
            "hash2",
            &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 3,
                text: "Enterprise deduction summary and filing totals.".into(),
            }],
        )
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
                body_text: "Private internal approval note with secret Bearer supersecrettoken999.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let hits = db
            .search_messages("pro-api", Some("email"), Some("alex"), None, false, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].thread_id, "thr-cloudone");

        let thread = db.get_thread("thr-cloudone", true, 10).unwrap();
        assert_eq!(thread.len(), 2);
        assert!(!thread[1].body_text.contains("supersecrettoken999"));

        let draft = db
            .create_draft(
                &DraftInput {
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
        assert_eq!(edited.to, vec!["updated@example.com"]);
        assert_eq!(edited.cc, vec!["mgr@example.com"]);
        assert_eq!(edited.subject, "Updated Subject");
        assert_eq!(edited.body, "Updated body text.");
        assert_eq!(edited.attachments, vec!["/tmp/proposal.pdf"]);

        // Passing None preserves existing attachments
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
            .update_draft(&draft.draft_id, &["x@example.com".into()], &[], "No", "No", None)
            .is_err());

        // Natural-language query with stopwords must match Kiran/Alex specifically via FTS prefix
        // and reject unrelated marketing noise even with a low-similarity orthogonal embedding.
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
            .search_messages_hybrid(
                "do i have any recent emails from KIRAN?",
                Some(&[1.0_f32, 0.0, 0.0]),
                None,
                None,
                None,
                true,
                10,
            )
            .unwrap();
        assert!(zero_match.is_empty(), "unrelated stopwords/vectors must not falsely match Kiran: {zero_match:?}");

        let alex_nl = db
            .search_messages_hybrid(
                "do i have any recent emails from Alex?",
                None,
                Some("email"),
                None,
                None,
                true,
                10,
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

        db.upsert_document(
            "/home/user/Documents/meeting_action_items.txt",
            "text",
            Sensitivity::Workspace,
            "meeting_action_items.txt",
            100,
            200,
            "h1",
            &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 3,
                text: "Compare cloud_pricing_2026.csv with q4_vendor_proposal.pdf asap.".into(),
            }],
        )
        .unwrap();
        db.upsert_document(
            "/home/user/Documents/cloud_pricing_2026.csv",
            "text",
            Sensitivity::Workspace,
            "cloud_pricing_2026.csv",
            100,
            150,
            "h2",
            &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 2,
                text: "plan,monthly_usd\npro-api,72.00".into(),
            }],
        )
        .unwrap();
        db.upsert_document(
            "/home/user/Documents/q4_vendor_proposal.pdf",
            "pdf",
            Sensitivity::Workspace,
            "q4_vendor_proposal.pdf",
            100,
            180,
            "h3",
            &[ChunkInput {
                chunk_index: 0,
                start_line: 1,
                end_line: 2,
                text: "Proposed pro-api rate $68.00/month.".into(),
            }],
        )
        .unwrap();

        let hits = db
            .search_documents("compare cloud_pricing_2026.csv with q4_vendor_proposal.pdf", None, None, true, 3)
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
            .query_row("SELECT body_text FROM messages WHERE id = 'raw:1'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(body, "Hello world\nSecond line");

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
            .search_artifacts_hybrid("managed-postgres Q4", None, 5)
            .unwrap();
        assert_eq!(art_hits.len(), 1);
        assert_eq!(art_hits[0].id, "chat:thr-test");
        assert!(db.delete_artifact("chat:thr-test").unwrap() == 1);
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

        // Re-opening with SQLCipher key migrates seamlessly without data loss
        let enc = IndexDb::open_with_key(&db_file, Some(TEST_KEY_A)).unwrap();
        assert!(is_encrypted_sqlite(&db_file));
        let hits = enc
            .search_messages("Confidential", Some("whatsapp"), None, None, true, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].archived);
        drop(enc);

        // Wrong key or no key must fail to unlock the database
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
        assert_eq!(full.first().unwrap().body_text, "Message #1");
        assert_eq!(full.last().unwrap().body_text, "Message #60");
        assert_eq!(db.count_thread_messages("wa:123@s.whatsapp.net", true).unwrap(), 60);

        db.set_thread_archived("wa:123@s.whatsapp.net", true).unwrap();
        let archived_only = db
            .search_messages_filtered("", Some("whatsapp"), None, None, Some(true), true, 10)
            .unwrap();
        assert_eq!(archived_only.len(), 1);
        assert!(archived_only[0].archived);
        assert_eq!(archived_only[0].snippet, "Message #60");

        let active_only = db
            .search_messages_filtered("", Some("whatsapp"), None, None, Some(false), true, 10)
            .unwrap();
        assert!(active_only.is_empty());
    }
}
