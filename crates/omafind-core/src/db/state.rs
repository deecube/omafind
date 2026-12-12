//! Sync cursor (`sync_state`), generic KV (`kv_state`), and encrypted chat history (`chat_threads`).

use super::query::escape_like;
use super::IndexDb;
use crate::util::unix_secs;
use rusqlite::{params, OptionalExtension};

pub const REMOTE_ASK_RESET_KV_KEY: &str = "remote_ask_reset_at";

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

    pub fn set_kv_batch(&self, entries: &[(String, String)]) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let now = unix_secs();
        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO kv_state (key, value, updated_at) VALUES (?1, ?2, ?3)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                )
                .map_err(|e| e.to_string())?;
            for (k, v) in entries {
                stmt.execute(params![k, v, now]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())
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

    /// Lists WhatsApp-originated `/ask` chat threads (`id LIKE 'wa-%'`), newest first.
    pub fn list_wa_chat_threads(&self, limit: usize) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT payload_json FROM chat_threads
                 WHERE id LIKE 'wa-%'
                 ORDER BY updated_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |r| r.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    /// Resolves a `chat_threads` JSON payload by exact ID (`wa-9f3c12a0`, `chat-1700...`) or
    /// unambiguous `>= 4` character prefix (`9f3c12a0`, `wa-9f3c`).
    pub fn resolve_chat_thread_json(&self, id_or_prefix: &str) -> Result<String, String> {
        let raw = id_or_prefix.trim().trim_matches('`').to_ascii_lowercase();
        if raw.len() < 4 {
            return Err(
                "Chat session prefix must be at least 4 characters (see `/ask sessions`).".into(),
            );
        }
        for exact_cand in [
            raw.clone(),
            format!("wa-{raw}"),
            format!("chat-{raw}"),
        ] {
            if let Some(payload) = self
                .conn
                .query_row(
                    "SELECT payload_json FROM chat_threads WHERE LOWER(id) = ?1",
                    params![exact_cand],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .map_err(|e| e.to_string())?
            {
                return Ok(payload);
            }
        }

        let escaped = escape_like(&raw);
        let p_direct = format!("{escaped}%");
        let p_wa = format!("wa-{escaped}%");
        let p_chat = format!("chat-{escaped}%");
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, payload_json FROM chat_threads
                 WHERE LOWER(id) LIKE ?1 ESCAPE '\\'
                    OR LOWER(id) LIKE ?2 ESCAPE '\\'
                    OR LOWER(id) LIKE ?3 ESCAPE '\\'
                 ORDER BY updated_at DESC
                 LIMIT 3",
            )
            .map_err(|e| e.to_string())?;
        let matches: Vec<(String, String)> = stmt
            .query_map(params![p_direct, p_wa, p_chat], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;

        match matches.len() {
            0 => Err(format!(
                "No saved `/ask` session matching `{raw}` (run `/ask sessions` to list)."
            )),
            1 => Ok(matches.into_iter().next().expect("len == 1").1),
            _ => {
                let ids: Vec<String> = matches.into_iter().map(|(id, _)| id).collect();
                Err(format!(
                    "Session prefix `{raw}` is ambiguous ({}). Specify more characters.",
                    ids.join(", ")
                ))
            }
        }
    }

    /// Returns the most recently updated WhatsApp `/ask` session (`id LIKE 'wa-%'`) if it was
    /// active after any `/new` reset and within `max_idle_secs` (note: `chat_threads.updated_at`
    /// is stored in Unix milliseconds).
    pub fn latest_continuable_wa_chat_thread(
        &self,
        max_idle_secs: i64,
    ) -> Result<Option<String>, String> {
        let reset_secs: i64 = self
            .get_kv(REMOTE_ASK_RESET_KV_KEY)?
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        let now_secs = unix_secs();
        let min_secs = reset_secs.max(now_secs.saturating_sub(max_idle_secs.max(60)));
        let min_ms = min_secs.saturating_mul(1000);
        self.conn
            .query_row(
                "SELECT payload_json FROM chat_threads
                 WHERE id LIKE 'wa-%'
                   AND (
                       (updated_at > 10000000000 AND updated_at > ?1)
                       OR (updated_at <= 10000000000 AND updated_at > ?2)
                   )
                 ORDER BY updated_at DESC
                 LIMIT 1",
                params![min_ms, min_secs],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| e.to_string())
    }
}
