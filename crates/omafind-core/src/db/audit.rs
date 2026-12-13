//! Structured encrypted SQLCipher audit log & managed `agy` session registry for
//! WhatsApp Command Centre triggers, 2-step `/ok` challenges, execution traces, and responses.

use super::IndexDb;
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

const MAX_REMOTE_AUDIT_ROWS: i64 = 2000;
const MAX_REMOTE_AGY_SESSION_ROWS: i64 = 500;
pub const REMOTE_AGY_RESET_KV_KEY: &str = "remote_agy_reset_at";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteAuditRecord {
    pub id: String,
    pub wa_message_id: String,
    pub verb: String,
    pub command_text: String,
    pub status: String,
    #[serde(default)]
    pub challenge_code: Option<String>,
    #[serde(default)]
    pub confirm_msg_id: Option<String>,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub trace_steps: Vec<String>,
    #[serde(default)]
    pub response_text: String,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
}

#[derive(Debug, Default)]
pub struct RemoteAuditUpdate<'a> {
    pub status: &'a str,
    pub trace_note: Option<&'a str>,
    pub challenge_code: Option<&'a str>,
    pub confirm_msg_id: Option<&'a str>,
    pub job_id: Option<&'a str>,
    pub conversation_id: Option<&'a str>,
    pub response_text: Option<&'a str>,
    pub elapsed_ms: Option<u64>,
}

/// Persistent ledger of `agy` conversations spawned or resumed from WhatsApp `Me (Self)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteAgySessionRecord {
    pub conversation_id: String,
    pub cwd: String,
    pub title: String,
    pub model: String,
    pub mode: String,
    pub status: String,
    pub turn_count: u32,
    #[serde(default)]
    pub last_job_id: Option<String>,
    #[serde(default)]
    pub last_audit_id: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

impl RemoteAgySessionRecord {
    pub fn short_id(&self) -> &str {
        self.conversation_id
            .split('-')
            .next()
            .filter(|s| s.len() >= 6)
            .unwrap_or_else(|| {
                let end = self.conversation_id.len().min(8);
                &self.conversation_id[..end]
            })
    }
}

impl IndexDb {
    /// Inserts or updates a structured WhatsApp Command Centre audit record (redacting secrets
    /// before writing and pruning oldest rows past `MAX_REMOTE_AUDIT_ROWS`).
    pub fn upsert_remote_audit(&self, rec: &RemoteAuditRecord) -> Result<(), String> {
        let clean_cmd = redact_secrets(&rec.command_text);
        let clean_resp = redact_secrets(&rec.response_text);
        let clean_trace: Vec<String> = rec.trace_steps.iter().map(|s| redact_secrets(s)).collect();
        let trace_json = serde_json::to_string(&clean_trace).unwrap_or_else(|_| "[]".into());
        let elapsed = rec.elapsed_ms.map(|v| v as i64);

        self.conn
            .execute(
                "INSERT INTO remote_audit_log
                    (id, wa_message_id, verb, command_text, status, challenge_code, confirm_msg_id,
                     job_id, conversation_id, trace_json, response_text, created_at, updated_at, elapsed_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                 ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    challenge_code = COALESCE(excluded.challenge_code, remote_audit_log.challenge_code),
                    confirm_msg_id = COALESCE(excluded.confirm_msg_id, remote_audit_log.confirm_msg_id),
                    job_id = COALESCE(excluded.job_id, remote_audit_log.job_id),
                    conversation_id = COALESCE(excluded.conversation_id, remote_audit_log.conversation_id),
                    trace_json = excluded.trace_json,
                    response_text = CASE
                        WHEN excluded.response_text != '' THEN excluded.response_text
                        ELSE remote_audit_log.response_text
                    END,
                    updated_at = excluded.updated_at,
                    elapsed_ms = COALESCE(excluded.elapsed_ms, remote_audit_log.elapsed_ms)",
                params![
                    &rec.id,
                    &rec.wa_message_id,
                    &rec.verb,
                    &clean_cmd,
                    &rec.status,
                    &rec.challenge_code,
                    &rec.confirm_msg_id,
                    &rec.job_id,
                    &rec.conversation_id,
                    &trace_json,
                    &clean_resp,
                    rec.created_at,
                    rec.updated_at,
                    elapsed,
                ],
            )
            .map_err(|e| e.to_string())?;

        let _ = self.conn.execute(
            "DELETE FROM remote_audit_log
             WHERE id IN (
                 SELECT id FROM remote_audit_log
                 ORDER BY updated_at DESC, rowid DESC
                 LIMIT -1 OFFSET ?1
             )",
            params![MAX_REMOTE_AUDIT_ROWS],
        );
        Ok(())
    }

    /// Appends a trace step and updates status/response/metadata on an existing audit record.
    pub fn update_remote_audit_state(
        &self,
        id: &str,
        upd: &RemoteAuditUpdate<'_>,
    ) -> Result<bool, String> {
        let existing_trace: Option<String> = self
            .conn
            .query_row(
                "SELECT trace_json FROM remote_audit_log WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(raw_trace) = existing_trace else {
            return Ok(false);
        };
        let mut steps: Vec<String> = serde_json::from_str(&raw_trace).unwrap_or_default();
        if let Some(note) = upd.trace_note.map(str::trim).filter(|s| !s.is_empty()) {
            steps.push(redact_secrets(note));
            if steps.len() > 40 {
                steps.drain(0..steps.len() - 40);
            }
        }
        let trace_json = serde_json::to_string(&steps).unwrap_or_else(|_| "[]".into());
        let clean_resp = upd.response_text.map(redact_secrets);
        let now = unix_secs();
        let elapsed_i64 = upd.elapsed_ms.map(|v| v as i64);

        let rows = self
            .conn
            .execute(
                "UPDATE remote_audit_log
                 SET status = ?1,
                     trace_json = ?2,
                     challenge_code = COALESCE(?3, challenge_code),
                     confirm_msg_id = COALESCE(?4, confirm_msg_id),
                     job_id = COALESCE(?5, job_id),
                     conversation_id = COALESCE(?6, conversation_id),
                     response_text = COALESCE(?7, response_text),
                     elapsed_ms = COALESCE(?8, elapsed_ms),
                     updated_at = ?9
                 WHERE id = ?10",
                params![
                    upd.status,
                    &trace_json,
                    upd.challenge_code,
                    upd.confirm_msg_id,
                    upd.job_id,
                    upd.conversation_id,
                    clean_resp.as_deref(),
                    elapsed_i64,
                    now,
                    id,
                ],
            )
            .map_err(|e| e.to_string())?;
        Ok(rows > 0)
    }

    pub fn list_remote_audit(
        &self,
        limit: usize,
        status_filter: Option<&str>,
    ) -> Result<Vec<RemoteAuditRecord>, String> {
        let clamped = limit.clamp(1, 500) as i64;
        let filter = status_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"));
        let sql = if filter.is_some() {
            "SELECT id, wa_message_id, verb, command_text, status, challenge_code, confirm_msg_id,
                    job_id, conversation_id, trace_json, response_text, created_at, updated_at, elapsed_ms
             FROM remote_audit_log
             WHERE LOWER(status) = LOWER(?1)
             ORDER BY updated_at DESC, rowid DESC
             LIMIT ?2"
        } else {
            "SELECT id, wa_message_id, verb, command_text, status, challenge_code, confirm_msg_id,
                    job_id, conversation_id, trace_json, response_text, created_at, updated_at, elapsed_ms
             FROM remote_audit_log
             ORDER BY updated_at DESC, rowid DESC
             LIMIT ?1"
        };
        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<RemoteAuditRecord> {
            let trace_raw: String = r.get(9)?;
            let trace_steps: Vec<String> = serde_json::from_str(&trace_raw).unwrap_or_default();
            let elapsed_opt: Option<i64> = r.get(13)?;
            Ok(RemoteAuditRecord {
                id: r.get(0)?,
                wa_message_id: r.get(1)?,
                verb: r.get(2)?,
                command_text: r.get(3)?,
                status: r.get(4)?,
                challenge_code: r.get(5)?,
                confirm_msg_id: r.get(6)?,
                job_id: r.get(7)?,
                conversation_id: r.get(8)?,
                trace_steps,
                response_text: r.get(10)?,
                created_at: r.get(11)?,
                updated_at: r.get(12)?,
                elapsed_ms: elapsed_opt.map(|v| v.max(0) as u64),
            })
        };
        let rows = if let Some(st) = filter {
            stmt.query_map(params![st, clamped], map_row)
                .map_err(|e| e.to_string())?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        } else {
            stmt.query_map(params![clamped], map_row)
                .map_err(|e| e.to_string())?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        };
        Ok(rows)
    }

    /// Inserts or updates a managed remote `agy` conversation record (preserving original `title`
    /// and `created_at` on subsequent follow-up turns).
    pub fn upsert_remote_agy_session(&self, rec: &RemoteAgySessionRecord) -> Result<(), String> {
        let clean_title = redact_secrets(&rec.title);
        self.conn
            .execute(
                "INSERT INTO remote_agy_sessions
                    (conversation_id, cwd, title, model, mode, status, turn_count,
                     last_job_id, last_audit_id, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(conversation_id) DO UPDATE SET
                    cwd = excluded.cwd,
                    model = CASE WHEN excluded.model != '' THEN excluded.model ELSE remote_agy_sessions.model END,
                    mode = excluded.mode,
                    status = excluded.status,
                    turn_count = MAX(remote_agy_sessions.turn_count, excluded.turn_count),
                    last_job_id = COALESCE(excluded.last_job_id, remote_agy_sessions.last_job_id),
                    last_audit_id = COALESCE(excluded.last_audit_id, remote_agy_sessions.last_audit_id),
                    updated_at = excluded.updated_at",
                params![
                    &rec.conversation_id,
                    &rec.cwd,
                    &clean_title,
                    &rec.model,
                    &rec.mode,
                    &rec.status,
                    rec.turn_count as i64,
                    &rec.last_job_id,
                    &rec.last_audit_id,
                    rec.created_at,
                    rec.updated_at,
                ],
            )
            .map_err(|e| e.to_string())?;

        let _ = self.conn.execute(
            "DELETE FROM remote_agy_sessions
             WHERE conversation_id IN (
                 SELECT conversation_id FROM remote_agy_sessions
                 ORDER BY updated_at DESC, rowid DESC
                 LIMIT -1 OFFSET ?1
             )",
            params![MAX_REMOTE_AGY_SESSION_ROWS],
        );
        Ok(())
    }

    /// Transitions any leftover `status = 'running'` rows (from an unclean daemon exit) to
    /// `'interrupted'` so they can be resumed or cleaned on restart.
    pub fn reconcile_stale_running_agy_sessions(&self) -> Result<usize, String> {
        let now = unix_secs();
        self.conn
            .execute(
                "UPDATE remote_agy_sessions
                 SET status = 'interrupted', updated_at = ?1
                 WHERE status = 'running'",
                params![now],
            )
            .map_err(|e| e.to_string())
    }

    pub fn list_remote_agy_sessions(
        &self,
        limit: usize,
        include_cleaned: bool,
    ) -> Result<Vec<RemoteAgySessionRecord>, String> {
        let clamped = limit.clamp(1, 200) as i64;
        let sql = if include_cleaned {
            "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                    last_job_id, last_audit_id, created_at, updated_at
             FROM remote_agy_sessions
             ORDER BY updated_at DESC, rowid DESC
             LIMIT ?1"
        } else {
            "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                    last_job_id, last_audit_id, created_at, updated_at
             FROM remote_agy_sessions
             WHERE status != 'cleaned'
             ORDER BY updated_at DESC, rowid DESC
             LIMIT ?1"
        };
        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![clamped], map_agy_session_row)
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    }

    /// Resolves an exact `conversation_id` or an unambiguous case-insensitive prefix (`>= 4` chars).
    pub fn resolve_remote_agy_session(
        &self,
        id_or_prefix: &str,
    ) -> Result<RemoteAgySessionRecord, String> {
        let needle = id_or_prefix.trim().trim_matches('`').to_ascii_lowercase();
        if needle.len() < 4 {
            return Err("Session ID prefix must be at least 4 characters (see `/agy sessions`).".into());
        }
        let exact: Option<RemoteAgySessionRecord> = self
            .conn
            .query_row(
                "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                        last_job_id, last_audit_id, created_at, updated_at
                 FROM remote_agy_sessions
                 WHERE LOWER(conversation_id) = ?1",
                params![&needle],
                map_agy_session_row,
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(rec) = exact {
            if rec.status == "cleaned" {
                return Err(format!(
                    "Session `{}` was already cleaned from disk.",
                    rec.short_id()
                ));
            }
            return Ok(rec);
        }

        let pattern = format!("{}%", super::query::escape_like(&needle));
        let mut stmt = self
            .conn
            .prepare(
                "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                        last_job_id, last_audit_id, created_at, updated_at
                 FROM remote_agy_sessions
                 WHERE LOWER(conversation_id) LIKE ?1 ESCAPE '\\' AND status != 'cleaned'
                 ORDER BY updated_at DESC
                 LIMIT 3",
            )
            .map_err(|e| e.to_string())?;
        let matches: Vec<RemoteAgySessionRecord> = stmt
            .query_map(params![pattern], map_agy_session_row)
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;

        match matches.len() {
            0 => Err(format!(
                "No managed `/agy` session matching `{needle}` (run `/agy sessions` to list)."
            )),
            1 => Ok(matches.into_iter().next().expect("len == 1")),
            _ => {
                let ids: Vec<String> = matches.iter().map(|m| m.conversation_id.clone()).collect();
                Err(format!(
                    "Prefix `{needle}` is ambiguous ({}). Specify more characters.",
                    ids.join(", ")
                ))
            }
        }
    }

    /// Returns the most recently active non-cleaned remote `/agy` session (optionally scoped to `cwd`),
    /// honoring any `/new` detach timestamp recorded under `REMOTE_AGY_RESET_KV_KEY`.
    pub fn latest_continuable_remote_agy_session(
        &self,
        cwd_filter: Option<&str>,
    ) -> Result<Option<RemoteAgySessionRecord>, String> {
        let reset_at: i64 = self
            .get_kv(REMOTE_AGY_RESET_KV_KEY)?
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        if let Some(cwd) = cwd_filter.map(str::trim).filter(|s| !s.is_empty()) {
            self.conn
                .query_row(
                    "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                            last_job_id, last_audit_id, created_at, updated_at
                     FROM remote_agy_sessions
                     WHERE cwd = ?1 AND status != 'cleaned' AND updated_at > ?2
                     ORDER BY updated_at DESC, rowid DESC
                     LIMIT 1",
                    params![cwd, reset_at],
                    map_agy_session_row,
                )
                .optional()
                .map_err(|e| e.to_string())
        } else {
            self.conn
                .query_row(
                    "SELECT conversation_id, cwd, title, model, mode, status, turn_count,
                            last_job_id, last_audit_id, created_at, updated_at
                     FROM remote_agy_sessions
                     WHERE status != 'cleaned' AND updated_at > ?1
                     ORDER BY updated_at DESC, rowid DESC
                     LIMIT 1",
                    params![reset_at],
                    map_agy_session_row,
                )
                .optional()
                .map_err(|e| e.to_string())
        }
    }

    pub fn mark_remote_agy_sessions_cleaned(&self, ids: &[String]) -> Result<usize, String> {
        let now = unix_secs();
        let mut updated = 0usize;
        for id in ids {
            updated += self
                .conn
                .execute(
                    "UPDATE remote_agy_sessions
                     SET status = 'cleaned', updated_at = ?1
                     WHERE conversation_id = ?2",
                    params![now, id],
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(updated)
    }
}

fn map_agy_session_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RemoteAgySessionRecord> {
    let turns: i64 = r.get(6)?;
    Ok(RemoteAgySessionRecord {
        conversation_id: r.get(0)?,
        cwd: r.get(1)?,
        title: r.get(2)?,
        model: r.get(3)?,
        mode: r.get(4)?,
        status: r.get(5)?,
        turn_count: turns.max(1) as u32,
        last_job_id: r.get(7)?,
        last_audit_id: r.get(8)?,
        created_at: r.get(9)?,
        updated_at: r.get(10)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_audit_log_and_agy_sessions_persist_lifecycle_and_redact_secrets() {
        let tmp = std::env::temp_dir().join(format!(
            "omafind_remote_audit_test_{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let db = IndexDb::open_with_key(&tmp, None).unwrap();

        let rec = RemoteAuditRecord {
            id: "wa_msg_1".into(),
            wa_message_id: "wa_msg_1".into(),
            verb: "/agy".into(),
            command_text: "/agy echo Bearer supersecrettoken999".into(),
            status: "awaiting_confirm".into(),
            challenge_code: Some("K7M4P9".into()),
            confirm_msg_id: None,
            job_id: None,
            conversation_id: None,
            trace_steps: vec!["Issued 2-step challenge K7M4P9".into()],
            response_text: String::new(),
            created_at: 1000,
            updated_at: 1000,
            elapsed_ms: None,
        };
        db.upsert_remote_audit(&rec).unwrap();
        let updated = db
            .update_remote_audit_state(
                "wa_msg_1",
                &RemoteAuditUpdate {
                    status: "completed",
                    trace_note: Some("Confirmed via /ok K7M4P9 · exit=0"),
                    confirm_msg_id: Some("wa_msg_2"),
                    job_id: Some("j1"),
                    conversation_id: Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682"),
                    response_text: Some("◆ omafind · agy · ✓ exit 0\nok"),
                    elapsed_ms: Some(420),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(updated);

        let entries = db.list_remote_audit(10, None).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].status, "completed");
        assert_eq!(
            entries[0].conversation_id.as_deref(),
            Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682")
        );
        assert!(!entries[0].command_text.contains("supersecrettoken999"));

        // Managed agy session lifecycle: upsert, prefix lookup, continuable lookup, /new detach, clean
        let sess = RemoteAgySessionRecord {
            conversation_id: "68f2e6cc-abf7-4b22-9056-fb64bd2c9682".into(),
            cwd: "/home/user/proj".into(),
            title: "Refactor auth with Bearer secret1234567890".into(),
            model: "Gemini 4 Carbon (High)".into(),
            mode: "edit".into(),
            status: "idle".into(),
            turn_count: 2,
            last_job_id: Some("j1".into()),
            last_audit_id: Some("wa_msg_1".into()),
            created_at: 1000,
            updated_at: 2000,
        };
        db.upsert_remote_agy_session(&sess).unwrap();

        let by_prefix = db.resolve_remote_agy_session("68f2e6").unwrap();
        assert_eq!(by_prefix.short_id(), "68f2e6cc");
        assert_eq!(by_prefix.turn_count, 2);
        assert!(!by_prefix.title.contains("secret1234567890"));

        assert!(db
            .latest_continuable_remote_agy_session(None)
            .unwrap()
            .is_some());
        db.set_kv(REMOTE_AGY_RESET_KV_KEY, "2500").unwrap();
        assert!(
            db.latest_continuable_remote_agy_session(None)
                .unwrap()
                .is_none(),
            "/new reset timestamp must detach automatic --continue while preserving explicit -r"
        );
        assert!(db.resolve_remote_agy_session("68f2e6cc").is_ok());

        db.mark_remote_agy_sessions_cleaned(std::slice::from_ref(&sess.conversation_id))
            .unwrap();
        assert!(db.list_remote_agy_sessions(10, false).unwrap().is_empty());
        assert!(db.resolve_remote_agy_session("68f2e6cc").is_err());

        let _ = std::fs::remove_file(&tmp);
    }
}
