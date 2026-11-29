use crate::config::{
    ensure_secure_dir, ensure_secure_file, home_dir, state_dir, PolicyMatcher, Sensitivity,
};
use crate::db::{ArtifactHit, DocumentHit, DraftRecord, IndexStats, MessageHit, MessageRecord};
use crate::extract::extract_document_text;
use crate::ollama::OllamaHealth;
use crate::redact::{redact_secrets, wrap_untrusted};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    Status,
    OllamaStatus,
    Reindex {
        #[serde(default)]
        include_messages: bool,
    },
    SyncEmail,
    UnifiedQuery {
        query: String,
        limit: usize,
    },
    DistillPrivate {
        question: String,
        max_sources: usize,
    },
    DeidentifyForWeb {
        query: String,
        snippets: Vec<String>,
    },
    SearchDocuments {
        query: String,
        path_prefix: Option<String>,
        file_types: Option<Vec<String>>,
        allow_private: bool,
        limit: usize,
    },
    ReadDocument {
        path: String,
        start_line: Option<usize>,
        max_chars: Option<usize>,
        allow_private: bool,
        wrap_untrusted: bool,
    },
    SearchMessages {
        query: String,
        connector: Option<String>,
        sender: Option<String>,
        since_ts: Option<i64>,
        #[serde(default)]
        archived: Option<bool>,
        allow_private: bool,
        limit: usize,
    },
    GetThread {
        thread_id: String,
        allow_private: bool,
        max_messages: usize,
    },
    /// Pub/sub wait on the daemon's monotonic state sequence: returns when new emails, WhatsApp
    /// messages, archive states, or local document changes commit (or on timeout).
    WaitForUpdate {
        #[serde(default)]
        since_seq: u64,
        #[serde(default)]
        timeout_ms: Option<u64>,
    },
    CreateDraft {
        to: Vec<String>,
        cc: Vec<String>,
        subject: String,
        body: String,
        attachments: Vec<String>,
        reply_to_message_id: Option<String>,
    },
    UpdateDraft {
        draft_id: String,
        to: Vec<String>,
        cc: Vec<String>,
        subject: String,
        body: String,
        #[serde(default)]
        attachments: Option<Vec<String>>,
    },
    UpsertArtifact {
        id: String,
        kind: String,
        title: String,
        body_text: String,
        updated_at: i64,
        sensitivity: Option<String>,
    },
    DeleteArtifact {
        id: String,
    },
    ListChatThreads {
        #[serde(default)]
        limit: Option<usize>,
    },
    UpsertChatThread {
        id: String,
        title: String,
        updated_at: i64,
        payload_json: String,
    },
    DeleteChatThread {
        id: String,
    },
    ClearChatThreads,
    ListDrafts {
        include_closed: bool,
    },
    /// Reserved for same-UID Vicinae UI / TTY confirmation flow; NEVER exposed over MCP.
    ListPendingApprovals,
    /// Suspends until the out-of-band UI gate approves (via nonce) or discards/times out.
    RequestSendApproval {
        draft_id: String,
    },
    /// Called by the Vicinae Draft Review UI or CLI TTY confirmation prompt to authorize dispatch.
    ResolveDraft {
        draft_id: String,
        approve: bool,
        challenge: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReindexSummary {
    pub indexed: usize,
    pub skipped: usize,
    pub removed: usize,
    #[serde(default)]
    pub messages_cleaned: usize,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmailSyncSummary {
    pub folders_synced: usize,
    pub messages_upserted: usize,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadDocumentPayload {
    pub path: String,
    pub source_type: String,
    pub sensitivity: String,
    pub total_lines: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApprovalEntry {
    pub draft: DraftRecord,
    pub challenge: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendOutcomePayload {
    pub draft_id: String,
    pub outcome: String,
    pub sent_message_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedQueryPayload {
    pub docs: Vec<DocumentHit>,
    pub messages: Vec<MessageHit>,
    pub drafts: Vec<DraftRecord>,
    #[serde(default)]
    pub artifacts: Vec<ArtifactHit>,
    pub max_sensitivity: String,
    pub ollama: OllamaHealth,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledAnswerPayload {
    pub answer: String,
    pub source_count: usize,
    pub model_used: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DaemonResponse {
    Ok,
    Status {
        pid: u32,
        stats: IndexStats,
        roots: Vec<String>,
        email_enabled: bool,
        email_address: Option<String>,
        whatsapp_enabled: bool,
        ollama: OllamaHealth,
    },
    OllamaStatus(OllamaHealth),
    Reindexed(ReindexSummary),
    EmailSynced(EmailSyncSummary),
    UnifiedResults(UnifiedQueryPayload),
    DistilledAnswer(DistilledAnswerPayload),
    DeidentifiedQuery {
        public_query: String,
    },
    SearchResults {
        hits: Vec<DocumentHit>,
    },
    DocumentContent(ReadDocumentPayload),
    MessageResults {
        hits: Vec<MessageHit>,
    },
    ThreadMessages {
        messages: Vec<MessageRecord>,
        #[serde(default)]
        total_count: Option<usize>,
    },
    UpdateNotification {
        seq: u64,
        changed: bool,
        kind: String,
    },
    DraftCreated {
        draft: DraftRecord,
    },
    DraftUpdated {
        draft: DraftRecord,
    },
    DraftsList {
        drafts: Vec<DraftRecord>,
    },
    ChatThreadsList {
        threads_json: Vec<String>,
    },
    PendingApprovals {
        entries: Vec<PendingApprovalEntry>,
    },
    SendOutcome(SendOutcomePayload),
    Error {
        message: String,
    },
}

pub fn socket_path() -> PathBuf {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".cache"));
    runtime.join("omafind.sock")
}

pub fn audit_log_path() -> PathBuf {
    state_dir().join("audit.log")
}

pub fn append_audit(tool: &str, detail: &str) {
    let path = audit_log_path();
    if let Some(parent) = path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let record = serde_json::json!({
        "ts": ts,
        "tool": tool,
        "detail": redact_secrets(detail),
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{record}");
        let _ = ensure_secure_file(&path);
    }
}

/// Verifies via kernel SO_PEERCRED that the connecting Unix-socket client runs
/// under the exact same UID as `omafind-d`.
pub fn verify_same_uid(stream: &UnixStream) -> bool {
    let Ok(cred) = stream.peer_cred() else {
        return false;
    };
    let my_uid = unsafe { libc::geteuid() };
    cred.uid() == my_uid
}

pub async fn send_ipc_request(req: &DaemonRequest) -> Result<DaemonResponse, String> {
    let sock = socket_path();
    let mut stream = UnixStream::connect(&sock)
        .await
        .map_err(|e| format!("Daemon offline ({}): {e}", sock.display()))?;

    let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .await
        .map_err(|e| format!("IPC write failed: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    let n = reader
        .read_line(&mut resp_line)
        .await
        .map_err(|e| format!("IPC read failed: {e}"))?;
    if n == 0 {
        return Err("Daemon closed IPC connection".into());
    }
    serde_json::from_str(&resp_line).map_err(|e| format!("Invalid IPC response: {e}"))
}

/// Validates email attachment paths at both draft-creation time and send time
/// so protected keys, dotfiles, or oversized blobs can never be attached.
pub fn validate_attachment_paths(
    policy: &PolicyMatcher,
    raw_paths: &[String],
    max_file_size_mb: u64,
) -> Result<Vec<String>, String> {
    let max_bytes = max_file_size_mb.min(25).saturating_mul(1024 * 1024);
    let mut resolved = Vec::with_capacity(raw_paths.len());

    for raw in raw_paths {
        let expanded = crate::config::expand_home(raw.trim());
        let canon = fs::canonicalize(&expanded)
            .map_err(|_| format!("Attachment does not exist: {}", raw.trim()))?;
        if !canon.is_file() {
            return Err(format!("Attachment is not a regular file: {}", canon.display()));
        }
        if policy.is_excluded(&canon) {
            return Err(format!(
                "Security block: '{}' is protected by exclusion rules and cannot be attached.",
                canon.display()
            ));
        }
        let meta = fs::metadata(&canon).map_err(|e| format!("Attachment stat failed: {e}"))?;
        if max_bytes > 0 && meta.len() > max_bytes {
            return Err(format!(
                "Attachment '{}' exceeds {} MB limit.",
                canon.display(),
                max_file_size_mb.min(25)
            ));
        }
        resolved.push(canon.to_string_lossy().into_owned());
    }

    Ok(resolved)
}

/// Safe bounded document reader shared between `omafind read` and MCP `omafind_read_document`.
pub fn read_document_safe(
    policy: &PolicyMatcher,
    raw_path: &str,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    allow_private: bool,
    wrap_as_untrusted: bool,
    max_file_size_mb: u64,
) -> Result<ReadDocumentPayload, String> {
    let expanded = crate::config::expand_home(raw_path.trim());
    let path = fs::canonicalize(&expanded).unwrap_or(expanded);

    if policy.is_excluded(&path) {
        return Err(format!(
            "Access denied: '{}' is protected by security exclusion rules.",
            path.display()
        ));
    }

    let sensitivity = policy.sensitivity_for_path(&path);
    if sensitivity == Sensitivity::PrivateLocal && !allow_private {
        return Err(format!(
            "Access blocked: '{}' is marked private_local (set allow_private or read locally).",
            path.display()
        ));
    }

    let extracted = extract_document_text(Path::new(&path), max_file_size_mb)?
        .ok_or_else(|| format!("Unsupported, binary, or empty file: {}", path.display()))?;

    let lines: Vec<&str> = extracted.text.lines().collect();
    let total_lines = lines.len();
    let start = start_line.unwrap_or(1).max(1);
    let char_budget = max_chars.unwrap_or(12_000).clamp(200, 32_000);

    let mut slice_buf = String::new();
    let mut cur_line = start;
    while cur_line <= total_lines {
        let line_text = lines[cur_line - 1];
        if !slice_buf.is_empty()
            && slice_buf.chars().count() + line_text.chars().count() + 1 > char_budget
        {
            break;
        }
        if !slice_buf.is_empty() {
            slice_buf.push('\n');
        }
        slice_buf.push_str(line_text);
        cur_line += 1;
        if slice_buf.chars().count() >= char_budget {
            break;
        }
    }
    let end_line = (cur_line - 1).max(start.min(total_lines));

    let scrubbed = redact_secrets(&slice_buf);
    let final_body = if wrap_as_untrusted {
        wrap_untrusted("document", &path.to_string_lossy(), &scrubbed)
    } else {
        scrubbed
    };

    Ok(ReadDocumentPayload {
        path: path.to_string_lossy().into_owned(),
        source_type: extracted.source_type.to_string(),
        sensitivity: sensitivity.as_str().to_string(),
        total_lines,
        start_line: start,
        end_line,
        content: final_body,
    })
}
