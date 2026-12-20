//! Unix-socket NDJSON IPC protocol DTOs, same-UID peer authentication, and client transport.

use crate::db::{
    ArtifactHit, ContactDossier, ContactSummary, DailyBrief, DbCompactionStats, DocumentHit,
    DraftRecord, IndexStats, MailAffinityRecord, MailAwaitReplyItem, MailCursor, MailDigest,
    MailPageResult, MailPruneResult, MailSenderStat, MailTriageStats, MailUndoResult,
    MemoryConsolidationStats, MemoryFactRecord, MessageHit, MessageRecord, RemoteAuditRecord,
};
use crate::ollama::OllamaHealth;
use crate::planner::ExecutionPlan;
use crate::protocols::{ProtocolRunRecord, ProtocolSpec};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

pub use crate::audit::append_audit;
pub use crate::paths::{audit_log_path, socket_path};
pub use crate::policy::validate_attachment_paths;
pub use crate::reader::read_document_safe;

const MAX_IPC_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;

fn default_email_connector() -> String {
    "email".into()
}

fn default_dossier_limit() -> usize {
    10
}

fn default_brief_horizon_days() -> u32 {
    14
}

fn default_true_ipc() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    /// Libra Preemptive QoS lease: held by interactive TUI/CLI/WhatsApp chat turns so background
    /// Ollama workers (embedder, SLM memory writer, vision captioner) immediately abort in-flight
    /// requests via TCP close (`HTTP 499`) and yield Ollama's `OLLAMA_NUM_PARALLEL=1` slot.
    InteractiveLease {
        acquire: bool,
        #[serde(default)]
        ttl_secs: u32,
    },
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
    /// Runs the zero-PII blind cloud planner (`agy` / Gemini 4 Neon) with automatic local Ollama fallback.
    /// Pseudonymization and re-hydration happen strictly on-device inside `omafind-d`.
    PlanQuery {
        query: String,
        #[serde(default)]
        working_memory_contacts: Vec<String>,
        #[serde(default)]
        working_memory_docs: Vec<String>,
        #[serde(default)]
        allow_web: bool,
        #[serde(default)]
        can_send_whatsapp: bool,
        #[serde(default)]
        force_local: bool,
        #[serde(default)]
        deep_plan: bool,
    },
    /// Cheap (<1ms, no network) prediction of which cloud planner model the next `PlanQuery`
    /// will use — lets UIs label the live Plan card truthfully before the DAG arrives.
    PlannerRoute {
        #[serde(default)]
        deep_plan: bool,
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
        /// Temporal intent of the *user's* question ("latest", "most recent"). Carried as a field
        /// because planner-rewritten tool queries drop such words as stop-words.
        #[serde(default)]
        prefer_recent: bool,
    },
    ListContacts {
        query: String,
        limit: usize,
    },
    /// Unified cross-channel Contact Dossier (inbound+outbound Gmail/iCloud/WA, awaiting replies, related docs).
    ContactDossier {
        raw_senders: Vec<String>,
        emails: Vec<String>,
        display_name: String,
        #[serde(default = "default_dossier_limit")]
        limit: usize,
    },
    /// Optimizes FTS5 segments, refreshes contact graph, checkpoints WAL, and reclaims free SQLCipher pages.
    CompactDb {
        #[serde(default)]
        full_vacuum: bool,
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
        #[serde(default = "default_email_connector")]
        connector: String,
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
    SearchMemoryFacts {
        query: String,
        allow_private: bool,
        limit: usize,
    },
    ListMemoryFacts {
        #[serde(default)]
        limit: Option<usize>,
    },
    ConsolidateMemory {
        #[serde(default)]
        full_rescan: bool,
    },
    /// Grounded proactive Daily Brief (deadlines, awaiting replies, commitments, pending drafts).
    DailyBrief {
        #[serde(default = "default_brief_horizon_days")]
        horizon_days: u32,
        #[serde(default = "default_true_ipc")]
        allow_private: bool,
    },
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
    /// Lists structured WhatsApp Command Centre triggers, confirmations, traces, and responses.
    ListRemoteAudit {
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        status: Option<String>,
    },
    /// Lists installed TOML protocol recipes alongside recent persisted protocol runs.
    ListProtocols {
        #[serde(default)]
        runs_limit: Option<usize>,
    },
    /// Executes (or dry-runs) a named protocol recipe from Desktop TUI or CLI.
    RunProtocol {
        name: String,
        #[serde(default)]
        note: Option<String>,
        #[serde(default)]
        dry_run: bool,
    },
    /// Resumes a failed protocol run from its failed step (latest failed run when `None`).
    ResumeProtocol {
        #[serde(default)]
        run_id: Option<String>,
    },
    /// Returns zero-LLM email triage counts (personal, receipt, newsletter, automated, promo).
    MailStats,
    /// Re-runs deterministic zero-LLM email classification over indexed email rows.
    MailTriage {
        #[serde(default)]
        force_all: bool,
    },
    /// Lists top email senders ranked by volume or promo volume.
    MailSenders {
        #[serde(default)]
        promo_only: bool,
        limit: usize,
    },
    /// Lists recent invoices, bills, bookings, and receipts across email history.
    MailReceipts {
        since_days: Option<u32>,
        limit: usize,
    },
    /// Detects personal threads where the latest message came from someone else and may need a reply.
    MailAwaitReply {
        since_days: u32,
        limit: usize,
    },
    /// Generates an instant zero-LLM high-signal digest across awaiting replies, receipts & core mail.
    MailDigest {
        since_days: u32,
        limit: usize,
    },
    /// Searches synced emails scoped to a triage category (`personal`, `receipt`, `newsletter`, `promo`, etc.).
    MailSearch {
        query: String,
        #[serde(default)]
        category: Option<String>,
        limit: usize,
    },
    /// Safely removes local promo/spam rows from `index.db` (or dry-run counts them) without touching IMAP.
    MailPrunePromo {
        sender_filter: Option<String>,
        older_than_days: Option<u32>,
        #[serde(default)]
        include_automated: bool,
        #[serde(default)]
        dry_run: bool,
    },
    /// Records explicit or implicit preference feedback (`boost` VIP / `mute` promo) on a sender/domain.
    MailFeedback {
        target: String,
        positive: bool,
        delta: f64,
        #[serde(default)]
        forced_category: Option<String>,
        reason: String,
    },
    /// Lists learned sender & domain affinities (VIPs, muted promos, behavioral engagement scores).
    MailAffinities {
        limit: usize,
    },
    /// Clears any learned override/affinity entry for a sender or domain and re-triages cleanly.
    MailClearFeedback {
        target: String,
    },
    /// Records implicit topic + sender engagement from intentional user `/ask` queries.
    MailLearnEngagement {
        topic_text: String,
        senders: Vec<String>,
        weight: f64,
        reason: String,
    },
    /// Keyset-paginated email query supporting chronological `All`, any category, and account filter.
    MailListPage {
        query: String,
        #[serde(default)]
        category: Option<String>,
        #[serde(default)]
        account: Option<String>,
        #[serde(default)]
        before_cursor: Option<MailCursor>,
        limit: usize,
    },
    /// Explicit 1-keystroke category move updating FTRL-Proximal weights & reversible undo log.
    MailMoveCategory {
        message_id: String,
        category: String,
        #[serde(default = "default_true")]
        apply_to_sender: bool,
    },
    /// De-biased implicit interaction event (dwell_read, reply_or_action, copy_or_open_link, quick_bounce)
    /// plus optional Skip-Above-Click pairwise comparison IDs.
    MailImplicitSignal {
        message_id: String,
        kind: String,
        #[serde(default)]
        skipped_above_ids: Vec<String>,
    },
    /// Reverts the most recent triage/feedback action cleanly (`Ctrl+Z` Undo).
    MailUndoFeedback,
    /// Runs a fast zero-body RFC header + IMAP flag enrichment pass across enabled email accounts,
    /// followed by calibrated re-triage.
    MailEnrichHeaders,
    /// Archives an email locally and immediately writes back via IMAP MOVE/COPY+EXPUNGE (offline fallback).
    MailArchive {
        message_id: String,
    },
    /// Marks an email read/unread locally and writes `\Seen` back via IMAP UID STORE (offline fallback).
    MailSetRead {
        message_id: String,
        is_read: bool,
    },
    /// Snoozes an email thread (`snooze_secs > 0`) or clears snooze (`0`), hiding it from ATTENTION/Reply.
    MailSnooze {
        message_id: String,
        thread_id: String,
        snooze_secs: i64,
    },
    /// Inspects (`confirm = false`) or executes (`confirm = true`) RFC 8058 one-click / browser / mailto unsubscribe.
    MailUnsubscribe {
        message_id: String,
        #[serde(default)]
        confirm: bool,
    },
}

fn default_true() -> bool {
    true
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        email_error: Option<String>,
        whatsapp_enabled: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        whatsapp_error: Option<String>,
        ollama: OllamaHealth,
        #[serde(default)]
        has_cloud_key: bool,
        #[serde(default)]
        has_tavily_key: bool,
    },
    OllamaStatus(OllamaHealth),
    Reindexed(ReindexSummary),
    EmailSynced(EmailSyncSummary),
    UnifiedResults(UnifiedQueryPayload),
    DistilledAnswer(DistilledAnswerPayload),
    DeidentifiedQuery {
        public_query: String,
    },
    PlannedExecution {
        plan: ExecutionPlan,
        /// Exact pseudonymized placeholder prompt sent to cloud (or `"local"` on local fallback).
        sanitized_prompt: String,
    },
    PlannerRoute {
        /// Planner model slug expected to handle the next plan (e.g. `claude-opus-5-5-low`).
        model: String,
        /// Primary model being bypassed (set when routing to the fallback model).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fallback_from: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fallback_kind: Option<String>,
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
    ContactDossier(ContactDossier),
    DbCompacted(DbCompactionStats),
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
    MemoryFacts {
        facts: Vec<MemoryFactRecord>,
    },
    MemoryConsolidated(MemoryConsolidationStats),
    DailyBrief(DailyBrief),
    RemoteAuditList {
        entries: Vec<RemoteAuditRecord>,
    },
    ProtocolsList {
        protocols: Vec<ProtocolSpec>,
        runs: Vec<ProtocolRunRecord>,
    },
    ProtocolRunOutcome {
        run: ProtocolRunRecord,
    },
    PendingApprovals {
        entries: Vec<PendingApprovalEntry>,
    },
    SendOutcome(SendOutcomePayload),
    MailStats(MailTriageStats),
    MailSenders {
        senders: Vec<MailSenderStat>,
    },
    MailAwaitReply {
        items: Vec<MailAwaitReplyItem>,
    },
    MailDigest(MailDigest),
    MailPruned(MailPruneResult),
    MailAffinity(MailAffinityRecord),
    MailAffinities {
        items: Vec<MailAffinityRecord>,
    },
    MailFeedbackCleared {
        removed: bool,
    },
    MailEngagementRecorded,
    MailPage(MailPageResult),
    MailCategoryMoved {
        category: String,
        updated_count: usize,
    },
    MailUndone(MailUndoResult),
    MailEnriched {
        enriched_count: usize,
        stats: MailTriageStats,
    },
    MailActionDone {
        action: String,
        message_id: String,
        synced_remote: bool,
        summary: String,
    },
    MailUnsubscribeResult {
        message_id: String,
        /// `"one_click"` | `"browser"` | `"mailto"` | `"none"`
        mode: String,
        url: Option<String>,
        one_click: bool,
        executed: bool,
        summary: String,
    },
    Error {
        message: String,
    },
}

impl DaemonRequest {
    /// True only for side-effect-free read queries that are safe to retry on transient socket errors.
    pub fn is_idempotent_read(&self) -> bool {
        matches!(
            self,
            Self::Ping
                | Self::InteractiveLease { .. }
                | Self::Status
                | Self::WaitForUpdate { .. }
                | Self::UnifiedQuery { .. }
                | Self::SearchDocuments { .. }
                | Self::ReadDocument { .. }
                | Self::SearchMessages { .. }
                | Self::ListContacts { .. }
                | Self::GetThread { .. }
                | Self::DistillPrivate { .. }
                | Self::DeidentifyForWeb { .. }
                | Self::PlanQuery { .. }
                | Self::PlannerRoute { .. }
                | Self::ListDrafts { .. }
                | Self::ListPendingApprovals
                | Self::ListChatThreads { .. }
                | Self::SearchMemoryFacts { .. }
                | Self::ListMemoryFacts { .. }
                | Self::DailyBrief { .. }
                | Self::ListRemoteAudit { .. }
                | Self::ListProtocols { .. }
                | Self::MailStats
                | Self::MailSenders { .. }
                | Self::MailReceipts { .. }
                | Self::MailAwaitReply { .. }
                | Self::MailDigest { .. }
                | Self::MailSearch { .. }
                | Self::MailListPage { .. }
                | Self::MailAffinities { .. }
        )
    }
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
        DaemonRequest::PlanQuery { .. } => Duration::from_secs(75),
        // Protocols may run OCR + a long local CPU draft (`[ollama] draft_timeout_secs`, max 900s).
        DaemonRequest::RunProtocol { .. } | DaemonRequest::ResumeProtocol { .. } => {
            Duration::from_secs(960)
        }
        DaemonRequest::Reindex { .. }
        | DaemonRequest::SyncEmail
        | DaemonRequest::MailEnrichHeaders
        | DaemonRequest::MailTriage { .. }
        | DaemonRequest::MailPrunePromo { .. }
        | DaemonRequest::CompactDb { .. }
        | DaemonRequest::ConsolidateMemory { .. }
        | DaemonRequest::DistillPrivate { .. } => Duration::from_secs(240),
        DaemonRequest::GetThread { .. } => Duration::from_secs(30),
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
    if !resp_line.ends_with('\n') && resp_line.len() as u64 >= MAX_IPC_RESPONSE_BYTES {
        return Err("IPC response exceeded maximum frame size (16 MiB)".into());
    }
    serde_json::from_str(&resp_line).map_err(|e| format!("Invalid IPC response: {e}"))
}

/// RAII guard that holds a Libra Preemptive QoS interactive lease on `omafind-d` for the
/// lifetime of an active chat/synthesis turn. Refreshes automatically while streaming and
/// releases on drop; degrades silently when the daemon is offline (e.g. unit/offline tests).
pub struct InteractiveLeaseGuard {
    heartbeat: Option<tokio::task::JoinHandle<()>>,
}

impl InteractiveLeaseGuard {
    pub fn acquire(ttl_secs: u32) -> Self {
        let ttl = ttl_secs.clamp(10, 180);
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return Self { heartbeat: None };
        };
        let refresh_secs = (ttl / 2).max(10) as u64;
        let task = handle.spawn(async move {
            let _ = send_ipc_request_with_timeout(
                &DaemonRequest::InteractiveLease {
                    acquire: true,
                    ttl_secs: ttl,
                },
                Duration::from_millis(800),
            )
            .await;
            let mut ticker = tokio::time::interval(Duration::from_secs(refresh_secs));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let _ = send_ipc_request_with_timeout(
                    &DaemonRequest::InteractiveLease {
                        acquire: true,
                        ttl_secs: ttl,
                    },
                    Duration::from_millis(800),
                )
                .await;
            }
        });
        Self {
            heartbeat: Some(task),
        }
    }
}

impl Drop for InteractiveLeaseGuard {
    fn drop(&mut self) {
        if let Some(task) = self.heartbeat.take() {
            task.abort();
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = send_ipc_request_with_timeout(
                    &DaemonRequest::InteractiveLease {
                        acquire: false,
                        ttl_secs: 0,
                    },
                    Duration::from_millis(500),
                )
                .await;
            });
        }
    }
}
