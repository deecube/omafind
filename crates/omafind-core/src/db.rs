use crate::chunker::ChunkInput;
use crate::config::{ensure_secure_file, Sensitivity};
use crate::redact::redact_secrets;
use rusqlite::{params, params_from_iter, types::Value, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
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
pub struct IndexStats {
    pub document_count: usize,
    pub chunk_count: usize,
    pub message_count: usize,
    pub db_size_bytes: u64,
}

pub struct IndexDb {
    conn: Connection,
}

fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Converts arbitrary user search text into safe quoted FTS5 tokens so characters
/// like `-`, `.`, `:`, or `/` never trigger FTS5 syntax errors.
fn build_fts_match(raw_query: &str, use_or: bool) -> Option<String> {
    let tokens: Vec<String> = raw_query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|t| t.trim())
        .filter(|t| t.len() >= 2)
        .take(8)
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();

    if tokens.is_empty() {
        return None;
    }
    let joiner = if use_or { " OR " } else { " AND " };
    Some(tokens.join(joiner))
}

impl IndexDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        ensure_secure_file(path).map_err(|e| format!("Failed preparing DB path: {e}"))?;
        let conn = Connection::open(path).map_err(|e| format!("Failed opening SQLite DB: {e}"))?;
        let _ = ensure_secure_file(path);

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
                subject TEXT,
                sent_at INTEGER NOT NULL,
                sensitivity TEXT NOT NULL,
                body_text TEXT NOT NULL,
                attachments_json TEXT,
                embedding BLOB
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                subject,
                sender,
                chat_or_folder,
                body_text,
                content='messages',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS drafts (
                draft_id TEXT PRIMARY KEY,
                connector TEXT NOT NULL,
                to_json TEXT NOT NULL,
                cc_json TEXT,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                attachments_json TEXT,
                status TEXT NOT NULL,
                approval_nonce_hash TEXT,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                sent_message_id TEXT
            );
            ",
        )
        .map_err(|e| format!("Failed initializing schema: {e}"))?;

        Ok(Self { conn })
    }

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
            // Delete existing chunks before updating title/path so triggers purge stale FTS rows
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

        let mut hits = self.run_fts_query(
            &strict_match,
            path_prefix,
            file_types,
            allow_private,
            clamped_limit,
        )?;

        if hits.is_empty() {
            if let Some(broad_match) = build_fts_match(query, true) {
                if broad_match != strict_match {
                    hits = self.run_fts_query(
                        &broad_match,
                        path_prefix,
                        file_types,
                        allow_private,
                        clamped_limit,
                    )?;
                }
            }
        }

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
        append_filters(&mut sql, &mut bind, path_prefix, file_types, allow_private);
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

    fn run_fts_query(
        &self,
        fts_expr: &str,
        path_prefix: Option<&str>,
        file_types: Option<&[String]>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<DocumentHit>, String> {
        let mut seen_paths = HashSet::new();
        let mut deduped = Vec::new();

        // 1. Search full-text chunk content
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
        append_filters(&mut chunk_sql, &mut bind, path_prefix, file_types, allow_private);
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
            if seen_paths.insert(hit.path.clone()) {
                deduped.push(hit);
                if deduped.len() >= limit {
                    return Ok(deduped);
                }
            }
        }

        // 2. Also match document title or filename/path via documents_fts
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
        append_filters(&mut title_sql, &mut tbind, path_prefix, file_types, allow_private);
        title_sql.push_str(" ORDER BY rank ASC LIMIT ?");
        tbind.push(Value::Integer(limit as i64));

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
                    score: (-bm25_rank).max(0.01),
                })
            })
            .map_err(|e| e.to_string())?;

        for hit_res in trows {
            let hit = hit_res.map_err(|e| e.to_string())?;
            if seen_paths.insert(hit.path.clone()) {
                deduped.push(hit);
                if deduped.len() >= limit {
                    break;
                }
            }
        }

        Ok(deduped)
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
        let message_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        let db_size_bytes = db_file
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(IndexStats {
            document_count: document_count as usize,
            chunk_count: chunk_count as usize,
            message_count: message_count as usize,
            db_size_bytes,
        })
    }
}

fn append_filters(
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
        let non_empty: Vec<&str> = types.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        if !non_empty.is_empty() {
            let placeholders = vec!["?"; non_empty.len()].join(", ");
            sql.push_str(&format!(" AND d.source_type IN ({placeholders})"));
            for ft in non_empty {
                bind.push(Value::Text(ft.to_string()));
            }
        }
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

    #[test]
    fn fts_search_respects_privacy_and_updates() {
        let dir = tempdir().unwrap();
        let db_file = dir.path().join("index.db");
        let mut db = IndexDb::open(&db_file).unwrap();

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

        // Punctuation-heavy query should never throw an FTS5 syntax error
        let punct = db.search_documents("rate: $42/month --v2!", None, None, false, 10).unwrap();
        assert_eq!(punct.len(), 1);
    }
}
