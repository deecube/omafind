//! Sync cursor (`sync_state`), generic KV (`kv_state`), and encrypted chat history (`chat_threads`).

use super::query::escape_like;
use super::IndexDb;
use crate::util::unix_secs;
use rusqlite::{params, OptionalExtension};

impl IndexDb {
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

    pub fn delete_kv_prefix(&self, prefix: &str) -> Result<usize, String> {
        let escaped = escape_like(prefix);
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
}
