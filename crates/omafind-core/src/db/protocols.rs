//! Durable encrypted SQLCipher persistence for resumable Protocol runs (`protocol_runs`).

use super::IndexDb;
use crate::protocols::ProtocolRunRecord;
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use rusqlite::{params, OptionalExtension};

impl IndexDb {
    pub fn upsert_protocol_run(&self, rec: &ProtocolRunRecord) -> Result<(), String> {
        let redacted_trace: Vec<String> = rec.trace_steps.iter().map(|s| redact_secrets(s)).collect();
        let trace_json =
            serde_json::to_string(&redacted_trace).unwrap_or_else(|_| "[]".to_string());
        let trigger_clean = redact_secrets(&rec.trigger_text);
        let outputs_clean = redact_secrets(&rec.step_outputs_json);
        let summary_clean = redact_secrets(&rec.summary);
        self.conn
            .execute(
                "INSERT INTO protocol_runs (
                    run_id, protocol_name, trigger_text, status, current_step_idx,
                    step_outputs_json, trace_json, draft_id, challenge_code,
                    wa_chat_jid, wa_review_msg_id, summary, created_at, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                 ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    current_step_idx = excluded.current_step_idx,
                    step_outputs_json = excluded.step_outputs_json,
                    trace_json = excluded.trace_json,
                    draft_id = COALESCE(excluded.draft_id, protocol_runs.draft_id),
                    challenge_code = COALESCE(excluded.challenge_code, protocol_runs.challenge_code),
                    wa_chat_jid = COALESCE(excluded.wa_chat_jid, protocol_runs.wa_chat_jid),
                    wa_review_msg_id = COALESCE(excluded.wa_review_msg_id, protocol_runs.wa_review_msg_id),
                    summary = excluded.summary,
                    updated_at = excluded.updated_at",
                params![
                    rec.run_id,
                    rec.protocol_name,
                    trigger_clean,
                    rec.status,
                    rec.current_step_idx as i64,
                    outputs_clean,
                    trace_json,
                    rec.draft_id,
                    rec.challenge_code,
                    rec.wa_chat_jid,
                    rec.wa_review_msg_id,
                    summary_clean,
                    rec.created_at,
                    rec.updated_at,
                ],
            )
            .map_err(|e| format!("Failed upserting protocol run: {e}"))?;
        Ok(())
    }

    pub fn get_protocol_run(&self, run_id: &str) -> Result<Option<ProtocolRunRecord>, String> {
        self.conn
            .query_row(
                "SELECT run_id, protocol_name, trigger_text, status, current_step_idx,
                        step_outputs_json, trace_json, draft_id, challenge_code,
                        wa_chat_jid, wa_review_msg_id, summary, created_at, updated_at
                 FROM protocol_runs WHERE run_id = ?1",
                params![run_id],
                row_to_protocol_run,
            )
            .optional()
            .map_err(|e| format!("Failed fetching protocol run: {e}"))
    }

    pub fn find_protocol_run_by_draft_id(
        &self,
        draft_id: &str,
    ) -> Result<Option<ProtocolRunRecord>, String> {
        self.conn
            .query_row(
                "SELECT run_id, protocol_name, trigger_text, status, current_step_idx,
                        step_outputs_json, trace_json, draft_id, challenge_code,
                        wa_chat_jid, wa_review_msg_id, summary, created_at, updated_at
                 FROM protocol_runs WHERE draft_id = ?1 ORDER BY updated_at DESC LIMIT 1",
                params![draft_id],
                row_to_protocol_run,
            )
            .optional()
            .map_err(|e| format!("Failed looking up protocol run by draft_id: {e}"))
    }

    pub fn find_protocol_run_by_review_msg(
        &self,
        wa_review_msg_id: &str,
    ) -> Result<Option<ProtocolRunRecord>, String> {
        self.conn
            .query_row(
                "SELECT run_id, protocol_name, trigger_text, status, current_step_idx,
                        step_outputs_json, trace_json, draft_id, challenge_code,
                        wa_chat_jid, wa_review_msg_id, summary, created_at, updated_at
                 FROM protocol_runs WHERE wa_review_msg_id = ?1 ORDER BY updated_at DESC LIMIT 1",
                params![wa_review_msg_id],
                row_to_protocol_run,
            )
            .optional()
            .map_err(|e| format!("Failed looking up protocol run by review msg: {e}"))
    }

    pub fn update_protocol_run_outcome_by_draft(
        &self,
        draft_id: &str,
        status: &str,
        trace_note: &str,
    ) -> Result<usize, String> {
        let Some(mut rec) = self.find_protocol_run_by_draft_id(draft_id)? else {
            return Ok(0);
        };
        rec.status = status.to_string();
        if !trace_note.trim().is_empty() {
            rec.trace_steps.push(trace_note.trim().to_string());
        }
        rec.updated_at = unix_secs();
        self.upsert_protocol_run(&rec)?;
        Ok(1)
    }

    pub fn list_protocol_runs(&self, limit: usize) -> Result<Vec<ProtocolRunRecord>, String> {
        let lim = limit.clamp(1, 100) as i64;
        let mut stmt = self
            .conn
            .prepare(
                "SELECT run_id, protocol_name, trigger_text, status, current_step_idx,
                        step_outputs_json, trace_json, draft_id, challenge_code,
                        wa_chat_jid, wa_review_msg_id, summary, created_at, updated_at
                 FROM protocol_runs ORDER BY updated_at DESC LIMIT ?1",
            )
            .map_err(|e| format!("Failed preparing protocol_runs query: {e}"))?;
        let rows = stmt
            .query_map(params![lim], row_to_protocol_run)
            .map_err(|e| format!("Failed querying protocol_runs: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("Row decode error: {e}"))?);
        }
        Ok(out)
    }

    /// Marks any stale `'running'` protocol runs left behind by a daemon crash/restart as
    /// `'failed'` so `/p resume` can safely recover them and UI never displays zombie runs.
    pub fn recover_stale_running_protocols(&self) -> Result<usize, String> {
        let now = unix_secs();
        self.conn
            .execute(
                "UPDATE protocol_runs
                 SET status = 'failed',
                     summary = CASE
                         WHEN summary = '' THEN 'Interrupted by daemon restart (run /p resume to retry)'
                         ELSE summary || ' (interrupted by daemon restart)'
                     END,
                     updated_at = ?1
                 WHERE status = 'running'",
                params![now],
            )
            .map_err(|e| format!("Failed recovering stale protocol runs: {e}"))
    }
}

fn row_to_protocol_run(row: &rusqlite::Row<'_>) -> rusqlite::Result<ProtocolRunRecord> {
    let trace_raw: String = row.get(6)?;
    let trace_steps: Vec<String> = serde_json::from_str(&trace_raw).unwrap_or_default();
    Ok(ProtocolRunRecord {
        run_id: row.get(0)?,
        protocol_name: row.get(1)?,
        trigger_text: row.get(2)?,
        status: row.get(3)?,
        current_step_idx: row.get::<_, i64>(4)?.max(0) as usize,
        step_outputs_json: row.get(5)?,
        trace_steps,
        draft_id: row.get(7)?,
        challenge_code: row.get(8)?,
        wa_chat_jid: row.get(9)?,
        wa_review_msg_id: row.get(10)?,
        summary: row.get(11)?,
        created_at: row.get(12)?,
        updated_at: row.get(13)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_runs_persist_lookup_and_complete_lifecycle() {
        let dir = std::env::temp_dir().join(format!("omafind_proto_db_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let db_path = dir.join("index.db");
        let db = IndexDb::open(&db_path).expect("open db");

        let rec = ProtocolRunRecord {
            run_id: "prun-1".into(),
            protocol_name: "sunshine".into(),
            trigger_text: "implement protocol sunshine".into(),
            status: "awaiting_approval".into(),
            current_step_idx: 4,
            step_outputs_json: r#"{"save":{"count":2}}"#.into(),
            trace_steps: vec!["Saved 2 files".into(), "Drafted email".into()],
            draft_id: Some("draft-abc".into()),
            challenge_code: Some("K7M4P9".into()),
            wa_chat_jid: Some("919800000001@s.whatsapp.net".into()),
            wa_review_msg_id: Some("WA_MSG_77".into()),
            summary: "Awaiting /ok K7M4P9".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_005,
        };
        db.upsert_protocol_run(&rec).expect("upsert");

        let by_draft = db
            .find_protocol_run_by_draft_id("draft-abc")
            .expect("by draft")
            .expect("found");
        assert_eq!(by_draft.run_id, "prun-1");

        let by_msg = db
            .find_protocol_run_by_review_msg("WA_MSG_77")
            .expect("by review msg")
            .expect("found");
        assert_eq!(by_msg.protocol_name, "sunshine");

        let updated = db
            .update_protocol_run_outcome_by_draft("draft-abc", "completed", "Sent via SMTP")
            .expect("update outcome");
        assert_eq!(updated, 1);

        let loaded = db.get_protocol_run("prun-1").expect("get").expect("exists");
        assert_eq!(loaded.status, "completed");
        assert_eq!(loaded.trace_steps.len(), 3);

        let list = db.list_protocol_runs(10).expect("list");
        assert_eq!(list.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
