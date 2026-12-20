//! SQLite WAL + FTS5 schema definition and forward-compatible column migrations.

use rusqlite::{Connection, OptionalExtension};

const BASE_SCHEMA: &str = "
PRAGMA auto_vacuum = INCREMENTAL;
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

CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE OF title, path ON documents BEGIN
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
    mail_category TEXT NOT NULL DEFAULT '',
    category_reason TEXT NOT NULL DEFAULT '',
    envelope_json TEXT NOT NULL DEFAULT '{}',
    search_body TEXT NOT NULL DEFAULT '',
    search_quoted TEXT NOT NULL DEFAULT '',
    embedding BLOB
);

CREATE INDEX IF NOT EXISTS idx_messages_thread_sent ON messages(thread_id, sent_at);
CREATE INDEX IF NOT EXISTS idx_messages_sent ON messages(sent_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_connector_sent ON messages(connector, sent_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    subject,
    sender,
    chat_or_folder,
    search_body,
    search_quoted,
    content='messages',
    content_rowid='rowid',
    tokenize='porter unicode61'
);
"; // messages_fts triggers are created by `ensure_messages_fts_v2` (shared with migration).
const BASE_SCHEMA_TAIL: &str = "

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

CREATE TRIGGER IF NOT EXISTS artifacts_au AFTER UPDATE OF title, body_text ON artifacts BEGIN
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

CREATE TABLE IF NOT EXISTS contact_identities (
    connector TEXT NOT NULL,
    raw_value TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    email_addr TEXT NOT NULL DEFAULT '',
    local_part TEXT NOT NULL DEFAULT '',
    compact_key TEXT NOT NULL DEFAULT '',
    msg_count INTEGER NOT NULL DEFAULT 1,
    last_seen INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (connector, raw_value)
);

CREATE INDEX IF NOT EXISTS idx_contacts_last_seen ON contact_identities(last_seen DESC);
CREATE INDEX IF NOT EXISTS idx_contacts_compact ON contact_identities(compact_key);
CREATE INDEX IF NOT EXISTS idx_contacts_local_part ON contact_identities(local_part);

CREATE TABLE IF NOT EXISTS remote_audit_log (
    id TEXT PRIMARY KEY,
    wa_message_id TEXT NOT NULL,
    verb TEXT NOT NULL,
    command_text TEXT NOT NULL,
    status TEXT NOT NULL,
    challenge_code TEXT,
    confirm_msg_id TEXT,
    job_id TEXT,
    conversation_id TEXT,
    trace_json TEXT NOT NULL DEFAULT '[]',
    response_text TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    elapsed_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_remote_audit_updated ON remote_audit_log(updated_at DESC);

CREATE TABLE IF NOT EXISTS remote_agy_sessions (
    conversation_id TEXT PRIMARY KEY,
    cwd TEXT NOT NULL,
    title TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'edit',
    status TEXT NOT NULL DEFAULT 'idle',
    turn_count INTEGER NOT NULL DEFAULT 1,
    last_job_id TEXT,
    last_audit_id TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_remote_agy_sessions_updated ON remote_agy_sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_remote_agy_sessions_cwd ON remote_agy_sessions(cwd, updated_at DESC);

CREATE TABLE IF NOT EXISTS protocol_runs (
    run_id TEXT PRIMARY KEY,
    protocol_name TEXT NOT NULL,
    trigger_text TEXT NOT NULL,
    status TEXT NOT NULL,
    current_step_idx INTEGER NOT NULL DEFAULT 0,
    step_outputs_json TEXT NOT NULL DEFAULT '{}',
    trace_json TEXT NOT NULL DEFAULT '[]',
    draft_id TEXT,
    challenge_code TEXT,
    wa_chat_jid TEXT,
    wa_review_msg_id TEXT,
    summary TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_protocol_runs_updated ON protocol_runs(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_protocol_runs_draft ON protocol_runs(draft_id);
CREATE INDEX IF NOT EXISTS idx_protocol_runs_review_msg ON protocol_runs(wa_review_msg_id);

CREATE TABLE IF NOT EXISTS mail_mirror (
    draft_id TEXT PRIMARY KEY,
    account TEXT NOT NULL,
    drafts_folder TEXT,
    draft_message_id TEXT,
    draft_digest TEXT,
    sent_folder TEXT,
    sent_done INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_facts (
    id TEXT PRIMARY KEY,
    entity TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    fact_value TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    source_date INTEGER NOT NULL DEFAULT 0,
    sensitivity TEXT NOT NULL DEFAULT 'private_local',
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_facts_date ON memory_facts(source_date DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_facts_fts USING fts5(
    entity,
    fact_key,
    fact_value,
    content='memory_facts',
    content_rowid='rowid',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memory_facts_ai AFTER INSERT ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(rowid, entity, fact_key, fact_value)
    VALUES (new.rowid, new.entity, new.fact_key, new.fact_value);
END;

CREATE TRIGGER IF NOT EXISTS memory_facts_ad AFTER DELETE ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(memory_facts_fts, rowid, entity, fact_key, fact_value)
    VALUES ('delete', old.rowid, old.entity, old.fact_key, old.fact_value);
END;

CREATE TRIGGER IF NOT EXISTS memory_facts_au AFTER UPDATE ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(memory_facts_fts, rowid, entity, fact_key, fact_value)
    VALUES ('delete', old.rowid, old.entity, old.fact_key, old.fact_value);
    INSERT INTO memory_facts_fts(rowid, entity, fact_key, fact_value)
    VALUES (new.rowid, new.entity, new.fact_key, new.fact_value);
END;
";

/// Current dense embedding schema version (v2 = model-aware asymmetric prefixes such as
/// `search_query:` / `search_document:` for `nomic-embed*` models).
pub const CURRENT_EMBED_VERSION: i64 = 2;

/// BM25 column weights for `messages_fts(subject, sender, chat_or_folder, search_body,
/// search_quoted)`. Quoted reply history is kept searchable (it can be the only place a fact
/// survives) but weighted far below the text the sender actually wrote, so long reply chains no
/// longer outrank the newer message that states the fact.
pub(crate) const MESSAGES_BM25: &str = "bm25(messages_fts, 6.0, 10.0, 10.0, 1.0, 0.15)";

const MESSAGES_FTS_V2_TRIGGERS: &str = "
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, subject, sender, chat_or_folder, search_body, search_quoted)
    VALUES (new.rowid, new.subject, new.sender, new.chat_or_folder, new.search_body, new.search_quoted);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, subject, sender, chat_or_folder, search_body, search_quoted)
    VALUES ('delete', old.rowid, old.subject, old.sender, old.chat_or_folder, old.search_body, old.search_quoted);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF subject, sender, chat_or_folder, search_body, search_quoted ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, subject, sender, chat_or_folder, search_body, search_quoted)
    VALUES ('delete', old.rowid, old.subject, old.sender, old.chat_or_folder, old.search_body, old.search_quoted);
    INSERT INTO messages_fts(rowid, subject, sender, chat_or_folder, search_body, search_quoted)
    VALUES (new.rowid, new.subject, new.sender, new.chat_or_folder, new.search_body, new.search_quoted);
END;
";

/// Computes `search_body` / `search_quoted` (authored vs quoted text, glued-number aliases) for
/// rows that lack them. `only_missing = false` recomputes every row.
pub(crate) fn backfill_message_search_fields(conn: &Connection, only_missing: bool) -> Result<usize, String> {
    let sql = if only_missing {
        "SELECT rowid, connector, body_text FROM messages WHERE search_body = '' AND body_text != ''"
    } else {
        "SELECT rowid, connector, body_text FROM messages"
    };
    let rows: Vec<(i64, String, String)> = {
        let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
        let it = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| e.to_string())?;
        it.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
    };
    if rows.is_empty() {
        return Ok(0);
    }
    let mut upd = conn
        .prepare("UPDATE messages SET search_body = ?1, search_quoted = ?2 WHERE rowid = ?3")
        .map_err(|e| e.to_string())?;
    for (rowid, connector, body) in &rows {
        let (sb, sq) = crate::email_text::derive_search_fields(connector, body);
        upd.execute(rusqlite::params![sb, sq, rowid]).map_err(|e| e.to_string())?;
    }
    Ok(rows.len())
}

/// Migrates `messages_fts` to the v2 shape (authored `search_body` + down-weighted
/// `search_quoted`) and keeps the derived columns complete. Idempotent; the heavy path runs once.
fn ensure_messages_fts_v2(conn: &Connection) -> Result<(), String> {
    for col in ["search_body", "search_quoted"] {
        if !table_has_column(conn, "messages", col)? {
            conn.execute(
                &format!("ALTER TABLE messages ADD COLUMN {col} TEXT NOT NULL DEFAULT ''"),
                [],
            )
            .map_err(|e| format!("Failed migrating messages.{col}: {e}"))?;
        }
    }
    let fts_is_v2 = table_has_column(conn, "messages_fts", "search_body")?;
    if !fts_is_v2 {
        let tx = conn.unchecked_transaction().map_err(|e| e.to_string())?;
        tx.execute_batch(
            "DROP TRIGGER IF EXISTS messages_ai;
             DROP TRIGGER IF EXISTS messages_ad;
             DROP TRIGGER IF EXISTS messages_au;
             DROP TABLE IF EXISTS messages_fts;",
        )
        .map_err(|e| format!("Failed dropping legacy messages_fts: {e}"))?;
        let n = backfill_message_search_fields(&tx, false)?;
        tx.execute_batch(
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                subject, sender, chat_or_folder, search_body, search_quoted,
                content='messages', content_rowid='rowid', tokenize='porter unicode61'
             );",
        )
        .map_err(|e| format!("Failed creating messages_fts v2: {e}"))?;
        tx.execute_batch(MESSAGES_FTS_V2_TRIGGERS)
            .map_err(|e| format!("Failed creating messages_fts v2 triggers: {e}"))?;
        tx.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')", [])
            .map_err(|e| format!("Failed rebuilding messages_fts v2: {e}"))?;
        tx.commit().map_err(|e| e.to_string())?;
        eprintln!("[omafind] migrated messages_fts to v2 (authored/quoted split) for {n} message(s)");
        return Ok(());
    }
    conn.execute_batch(MESSAGES_FTS_V2_TRIGGERS)
        .map_err(|e| format!("Failed ensuring messages_fts v2 triggers: {e}"))?;
    // Rows written by an older binary (no derived fields) are completed here; the UPDATE
    // trigger re-indexes them.
    let _ = backfill_message_search_fields(conn, true);
    Ok(())
}

fn table_has_column(conn: &Connection, table: &str, col: &str) -> Result<bool, String> {
    let sql = format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = ?1");
    conn.query_row(&sql, [col], |r| r.get::<_, i64>(0))
        .map(|c| c > 0)
        .map_err(|e| format!("Failed inspecting schema for {table}.{col}: {e}"))
}

pub fn init_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(BASE_SCHEMA)
        .map_err(|e| format!("Failed initializing schema: {e}"))?;
    conn.execute_batch(BASE_SCHEMA_TAIL)
        .map_err(|e| format!("Failed initializing schema: {e}"))?;

    if !table_has_column(conn, "drafts", "reply_to_message_id")? {
        conn.execute("ALTER TABLE drafts ADD COLUMN reply_to_message_id TEXT", [])
            .map_err(|e| format!("Failed migrating drafts schema: {e}"))?;
    }

    if !table_has_column(conn, "remote_audit_log", "conversation_id")? {
        conn.execute(
            "ALTER TABLE remote_audit_log ADD COLUMN conversation_id TEXT",
            [],
        )
        .map_err(|e| format!("Failed migrating remote_audit_log.conversation_id: {e}"))?;
    }

    if !table_has_column(conn, "messages", "archived")? {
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

    // Migrate legacy unfiltered UPDATE triggers to column-scoped triggers so embedding/archive
    // writes never delete & re-tokenize FTS5 rows unnecessarily.
    let needs_trigger_upgrade: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master
             WHERE type = 'trigger' AND name IN ('messages_au', 'artifacts_au', 'documents_au')
               AND sql NOT LIKE '%AFTER UPDATE OF%'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .map(|c| c > 0)
        .unwrap_or(false);
    if needs_trigger_upgrade {
        conn.execute_batch(
            "DROP TRIGGER IF EXISTS documents_au;
             CREATE TRIGGER documents_au AFTER UPDATE OF title, path ON documents BEGIN
                 INSERT INTO documents_fts(documents_fts, rowid, title, path) VALUES('delete', old.id, old.title, old.path);
                 INSERT INTO documents_fts(rowid, title, path) VALUES (new.id, new.title, new.path);
             END;
             DROP TRIGGER IF EXISTS messages_au;
             DROP TRIGGER IF EXISTS artifacts_au;
             CREATE TRIGGER artifacts_au AFTER UPDATE OF title, body_text ON artifacts BEGIN
                 INSERT INTO artifacts_fts(artifacts_fts, rowid, title, body_text)
                 VALUES ('delete', old.rowid, old.title, old.body_text);
                 INSERT INTO artifacts_fts(rowid, title, body_text)
                 VALUES (new.rowid, new.title, new.body_text);
             END;",
        )
        .map_err(|e| format!("Failed upgrading FTS5 update triggers: {e}"))?;
    }

    if !table_has_column(conn, "messages", "mail_category")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN mail_category TEXT NOT NULL DEFAULT ''",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.mail_category column: {e}"))?;
    }

    if !table_has_column(conn, "messages", "category_reason")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN category_reason TEXT NOT NULL DEFAULT ''",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.category_reason column: {e}"))?;
    }

    if !table_has_column(conn, "messages", "envelope_json")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN envelope_json TEXT NOT NULL DEFAULT '{}'",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.envelope_json column: {e}"))?;
    }

    if !table_has_column(conn, "messages", "imap_uid")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN imap_uid INTEGER NOT NULL DEFAULT 0",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.imap_uid column: {e}"))?;
    }

    if !table_has_column(conn, "messages", "imap_uid_validity")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN imap_uid_validity INTEGER NOT NULL DEFAULT 0",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.imap_uid_validity column: {e}"))?;
    }

    if !table_has_column(conn, "messages", "is_read")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN is_read INTEGER NOT NULL DEFAULT 1",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.is_read column: {e}"))?;
        // Backfill unread state from already-parsed IMAP `\Seen` flags in `envelope_json`.
        let _ = conn.execute(
            "UPDATE messages SET is_read = 0 WHERE connector = 'email' AND envelope_json LIKE '%\"imap_seen\":false%'",
            [],
        );
    }

    if !table_has_column(conn, "messages", "snoozed_until")? {
        conn.execute(
            "ALTER TABLE messages ADD COLUMN snoozed_until INTEGER NOT NULL DEFAULT 0",
            [],
        )
        .map_err(|e| format!("Failed migrating messages.snoozed_until column: {e}"))?;
    }

    for tbl in ["chunks", "messages", "artifacts"] {
        if !table_has_column(conn, tbl, "embed_version")? {
            conn.execute(
                &format!("ALTER TABLE {tbl} ADD COLUMN embed_version INTEGER NOT NULL DEFAULT 0"),
                [],
            )
            .map_err(|e| format!("Failed migrating {tbl}.embed_version column: {e}"))?;
        }
    }

    // Bi-temporal episodic memory v2 columns on `memory_facts` (non-destructive migration).
    for (col, ddl) in [
        ("kind", "TEXT NOT NULL DEFAULT 'fact'"),
        ("valid_at", "INTEGER"),
        ("invalid_at", "INTEGER"),
        ("superseded_by", "TEXT"),
        ("confidence", "REAL NOT NULL DEFAULT 1.0"),
        ("extractor", "TEXT NOT NULL DEFAULT 'rule'"),
        ("embedding", "BLOB"),
        ("embed_version", "INTEGER NOT NULL DEFAULT 0"),
    ] {
        if !table_has_column(conn, "memory_facts", col)? {
            conn.execute(
                &format!("ALTER TABLE memory_facts ADD COLUMN {col} {ddl}"),
                [],
            )
            .map_err(|e| format!("Failed migrating memory_facts.{col} column: {e}"))?;
        }
    }

    ensure_messages_fts_v2(conn)?;

    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_documents_mtime ON documents(mtime_ns DESC);
         CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
         CREATE INDEX IF NOT EXISTS idx_chunks_doc_idx ON chunks(doc_id, chunk_index);
         CREATE INDEX IF NOT EXISTS idx_chunks_embedded ON chunks(doc_id) WHERE embedding IS NOT NULL;
         CREATE INDEX IF NOT EXISTS idx_chunks_unembedded ON chunks(doc_id) WHERE embedding IS NULL;
         CREATE INDEX IF NOT EXISTS idx_chunks_stale_embed ON chunks(doc_id) WHERE embedding IS NOT NULL AND embed_version < 2;
         CREATE INDEX IF NOT EXISTS idx_messages_connector ON messages(connector);
         CREATE INDEX IF NOT EXISTS idx_messages_connector_sent ON messages(connector, sent_at DESC);
         CREATE INDEX IF NOT EXISTS idx_messages_category ON messages(connector, mail_category, sent_at DESC);
         CREATE INDEX IF NOT EXISTS idx_messages_sender_lower ON messages(LOWER(sender));
         CREATE INDEX IF NOT EXISTS idx_messages_chat_lower ON messages(LOWER(chat_or_folder));
         CREATE INDEX IF NOT EXISTS idx_messages_thread_archived ON messages(thread_id, archived);
         CREATE INDEX IF NOT EXISTS idx_messages_embedded_time ON messages(sent_at DESC) WHERE embedding IS NOT NULL;
         CREATE INDEX IF NOT EXISTS idx_messages_unembedded ON messages(sent_at DESC) WHERE embedding IS NULL;
         CREATE INDEX IF NOT EXISTS idx_messages_stale_embed ON messages(sent_at DESC) WHERE embedding IS NOT NULL AND embed_version < 2;
         CREATE INDEX IF NOT EXISTS idx_memory_facts_active_valid
             ON memory_facts(valid_at) WHERE invalid_at IS NULL AND valid_at IS NOT NULL;
         CREATE INDEX IF NOT EXISTS idx_memory_facts_unembedded
             ON memory_facts(updated_at DESC) WHERE embedding IS NULL AND invalid_at IS NULL;
         -- Covering index for the digest's per-thread WhatsApp scans (archive-as-signal,
         -- bilateral detection): index-only GROUP BY thread_id without reading message bodies.
         CREATE INDEX IF NOT EXISTS idx_messages_thread_cover
             ON messages(connector, thread_id, archived, sender, chat_or_folder);
         -- Covering expression & metadata indexes for email triage stats, sender rollups, and the
         -- attention reciprocity graph: keeps all digest & stats scans 100% index-only without
         -- decrypting multi-hundred-MB `body_text` / `embedding` table pages under SQLCipher.
         CREATE INDEX IF NOT EXISTS idx_messages_cat_embedded
             ON messages(connector, mail_category, (embedding IS NOT NULL));
         CREATE INDEX IF NOT EXISTS idx_messages_email_graph
             ON messages(connector, chat_or_folder, sender, thread_id, sent_at, mail_category, recipients_json, subject, id);
         CREATE TABLE IF NOT EXISTS mail_affinity (
             target_key TEXT PRIMARY KEY,
             affinity_score REAL NOT NULL DEFAULT 0.0,
             forced_category TEXT NOT NULL DEFAULT '',
             positive_events INTEGER NOT NULL DEFAULT 0,
             negative_events INTEGER NOT NULL DEFAULT 0,
             last_event_at INTEGER NOT NULL DEFAULT 0,
             last_reason TEXT NOT NULL DEFAULT ''
         );
         -- Sparse online FTRL-Proximal per-coordinate accumulators (McMahan et al., Google KDD 2013)
         -- across attention utility (`attn`) and 5 personalized category delta heads (`cat_0`..`cat_4`).
         CREATE TABLE IF NOT EXISTS mail_ftrl_weights (
             head TEXT NOT NULL,
             feature_key TEXT NOT NULL,
             z REAL NOT NULL DEFAULT 0.0,
             n REAL NOT NULL DEFAULT 0.0,
             updated_at INTEGER NOT NULL DEFAULT 0,
             PRIMARY KEY (head, feature_key)
         );
         -- Reversible triage/feedback audit log enabling instant Ctrl+Z Undo in /mail and /digest.
         CREATE TABLE IF NOT EXISTS mail_feedback_log (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             message_id TEXT NOT NULL DEFAULT '',
             target_key TEXT NOT NULL DEFAULT '',
             kind TEXT NOT NULL,
             prev_category TEXT NOT NULL DEFAULT '',
             new_category TEXT NOT NULL DEFAULT '',
             weight_deltas_json TEXT NOT NULL DEFAULT '[]',
             created_at INTEGER NOT NULL
         );
         -- Dense normalized prototype centroids (positive / muted) for semantic topic affinity.
         CREATE TABLE IF NOT EXISTS mail_prototypes (
             kind TEXT PRIMARY KEY,
             count INTEGER NOT NULL DEFAULT 0,
             centroid BLOB NOT NULL,
             updated_at INTEGER NOT NULL DEFAULT 0
         );",
    )
    .map_err(|e| format!("Failed creating performance indexes: {e}"))?;

    super::mail_triage::backfill_unclassified_emails(conn)?;

    // Gate one-time historical cleanup sweeps behind `kv_state` markers so subsequent CLI/daemon
    // `IndexDb::open()` calls skip scanning encrypted SQLCipher pages on every startup.
    let run_once = |key: &str, sql: &str| {
        let already: Option<String> = conn
            .query_row("SELECT value FROM kv_state WHERE key = ?1", [key], |r| {
                r.get(0)
            })
            .optional()
            .ok()
            .flatten();
        if already.is_none() {
            if conn.execute(sql, []).is_ok() {
                let _ = conn.execute(
                    "INSERT INTO kv_state (key, value) VALUES (?1, '1')
                     ON CONFLICT(key) DO UPDATE SET value = '1'",
                    [key],
                );
            }
        }
    };

    // Purge any legacy indexed compiler/runtime `.log` files so build logs never outrank authored docs.
    run_once(
        "migration_purge_log_docs_v1",
        "DELETE FROM documents WHERE LOWER(path) LIKE '%.log'",
    );

    // Purge any historical WhatsApp Command Centre control-plane RPC envelopes (`/...`, `◆ omafind`
    // replies, and quoted `◆ omafind` swipe-replies) from `Me (Self)` while preserving real self-notes.
    run_once(
        "migration_purge_wa_cc_v1",
        "DELETE FROM messages
         WHERE connector = 'whatsapp'
           AND chat_or_folder = 'Me (Self)'
           AND (
               (LTRIM(body_text) LIKE '/%' AND LTRIM(body_text) NOT LIKE '//%')
               OR body_text LIKE '%◆ omafind%'
           )",
    );

    Ok(())
}
