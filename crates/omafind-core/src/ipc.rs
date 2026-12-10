//! Unix-socket NDJSON IPC protocol DTOs, same-UID peer authentication, and client transport.

use crate::db::{
    ArtifactHit, ContactSummary, DocumentHit, DraftRecord, IndexStats, MessageHit, MessageRecord,
};
use crate::ollama::OllamaHealth;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

pub use crate::audit::append_audit;
pub use crate::paths::{audit_log_path, socket_path};
pub use crate::policy::validate_attachment_paths;
pub use crate::reader::read_document_safe;

const MAX_IPC_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;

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
    ListContacts {
        query: String,
        limit: usize,
    },
    GetThread {
        thread_id: String,
        allow_private: bool,
        max_messages: usize,
    },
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
    /// Reserved for same-UID interactive review UI / TTY confirmation flow; NEVER exposed over MCP.
    ListPendingApprovals,
    /// Suspends until the out-of-band gate approves (via nonce) or discards/times out.
    RequestSendApproval {
        draft_id: String,
    },
    /// Called by the Draft Review UI or CLI TTY confirmation prompt to authorize dispatch.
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
    ContactsList {
        contacts: Vec<ContactSummary>,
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

/// Verifies via kernel `SO_PEERCRED` that the connecting Unix-socket client runs
/// under the exact same UID as `omafind-d`.
pub fn verify_same_uid(stream: &UnixStream) -> bool {
    let Ok(cred) = stream.peer_cred() else {
        return false;
    };
    let my_uid = unsafe { libc::geteuid() };
    cred.uid() == my_uid
}

fn default_timeout_for(req: &DaemonRequest) -> Duration {
    match req {
        DaemonRequest::RequestSendApproval { .. } => Duration::from_secs(210),
        DaemonRequest::WaitForUpdate { timeout_ms, .. } => {
            Duration::from_millis(timeout_ms.unwrap_or(25_000).min(65_000) + 5_000)
        }
        DaemonRequest::Reindex { .. }
        | DaemonRequest::SyncEmail
        | DaemonRequest::DistillPrivate { .. } => Duration::from_secs(120),
        _ => Duration::from_secs(15),
    }
}

pub async fn send_ipc_request(req: &DaemonRequest) -> Result<DaemonResponse, String> {
    send_ipc_request_with_timeout(req, default_timeout_for(req)).await
}

pub async fn send_ipc_request_with_timeout(
    req: &DaemonRequest,
    timeout: Duration,
) -> Result<DaemonResponse, String> {
    let sock = socket_path();
    let mut stream = tokio::time::timeout(Duration::from_secs(3), UnixStream::connect(&sock))
        .await
        .map_err(|_| format!("Daemon connect timed out ({})", sock.display()))?
        .map_err(|e| format!("Daemon offline ({}): {e}", sock.display()))?;

    let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
    line.push('\n');
    tokio::time::timeout(Duration::from_secs(5), stream.write_all(line.as_bytes()))
        .await
        .map_err(|_| "IPC write timed out".to_string())?
        .map_err(|e| format!("IPC write failed: {e}"))?;

    let limited = stream.take(MAX_IPC_RESPONSE_BYTES);
    let mut reader = BufReader::new(limited);
    let mut resp_line = String::new();
    let n = tokio::time::timeout(timeout, reader.read_line(&mut resp_line))
        .await
        .map_err(|_| "IPC read timed out".to_string())?
        .map_err(|e| format!("IPC read failed: {e}"))?;
    if n == 0 {
        return Err("Daemon closed IPC connection".into());
    }
    serde_json::from_str(&resp_line).map_err(|e| format!("Invalid IPC response: {e}"))
}
