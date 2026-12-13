//! SQLCipher encryption helpers, header detection, and atomic plaintext-to-encrypted migration.

use crate::paths::ensure_secure_file;
use crate::util::is_valid_hex_key;
use rusqlite::{Connection, OpenFlags};
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

const SQLITE_HEADER: &[u8; 16] = b"SQLite format 3\0";

/// Decrypted-page cache sizing. SQLCipher decrypts + HMAC-verifies every page that misses the
/// cache, so SQLite's 2 MiB default re-decrypted the hot FTS/vector working set on every query
/// (measured 3-8x slower searches). Pages are allocated lazily, so this is a ceiling, not a
/// fixed cost. Negative values are KiB.
const READER_TUNING: &str = "PRAGMA cache_size = -131072;\nPRAGMA temp_store = MEMORY;";
const WRITER_TUNING: &str = "PRAGMA cache_size = -65536;\nPRAGMA temp_store = MEMORY;\nPRAGMA journal_size_limit = 67108864;";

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

/// Opens a SQLite/SQLCipher database and verifies the key (when provided) immediately.
pub fn open_encrypted_connection(path: &Path, key_hex: Option<&str>) -> Result<Connection, String> {
    let conn = Connection::open(path).map_err(|e| format!("Failed opening SQLite DB: {e}"))?;
    let _ = ensure_secure_file(path);
    if let Some(k) = key_hex {
        let pragma = sqlcipher_key_pragma(k)?;
        conn.execute_batch(&format!(
            "{pragma}\nPRAGMA busy_timeout = 3000;\nSELECT count(*) FROM sqlite_master;"
        ))
        .map_err(|e| format!("Failed unlocking encrypted database: {e}"))?;
    }
    conn.execute_batch(WRITER_TUNING)
        .map_err(|e| format!("Failed tuning database connection: {e}"))?;
    Ok(conn)
}

/// Opens a dedicated read-only WAL connection so interactive searches never stall behind
/// background file-indexing, IMAP, WhatsApp, or embedding write transactions.
pub fn open_readonly_encrypted_connection(
    path: &Path,
    key_hex: Option<&str>,
) -> Result<Connection, String> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)
        .map_err(|e| format!("Failed opening read-only SQLite DB: {e}"))?;
    let mut pragmas = String::new();
    if let Some(k) = key_hex {
        pragmas.push_str(&sqlcipher_key_pragma(k)?);
        pragmas.push('\n');
    }
    pragmas.push_str(
        "PRAGMA query_only = ON;\nPRAGMA busy_timeout = 3000;\nSELECT count(*) FROM sqlite_master;\n",
    );
    pragmas.push_str(READER_TUNING);
    conn.execute_batch(&pragmas)
        .map_err(|e| format!("Failed unlocking read-only encrypted database: {e}"))?;
    Ok(conn)
}

/// Atomically encrypts an existing plaintext SQLite file (including WAL contents) in place using SQLCipher.
pub fn migrate_sqlite_to_sqlcipher_if_plaintext(path: &Path, key_hex: &str) -> Result<bool, String> {
    if !path.exists() || !is_plaintext_sqlite(path) {
        return Ok(false);
    }
    let key_pragma = sqlcipher_key_pragma(key_hex)?;
    struct TempCleanup<'a> {
        path: &'a Path,
        armed: bool,
    }
    impl Drop for TempCleanup<'_> {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }

    let tmp_path = path.with_extension(format!("enc.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp_path);
    let mut tmp_guard = TempCleanup {
        path: &tmp_path,
        armed: true,
    };
    if let Some(parent) = tmp_path.parent() {
        crate::paths::ensure_secure_dir(parent)
            .map_err(|e| format!("Failed preparing encrypted DB dir: {e}"))?;
    }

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

    // Lock down the newly created encrypted temp DB immediately before verification & rename.
    let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));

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
    tmp_guard.armed = false;
    let _ = ensure_secure_file(path);
    Ok(true)
}
