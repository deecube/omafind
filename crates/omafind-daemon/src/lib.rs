use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use omafind_connectors::email::imap::sync_email_account;
use omafind_connectors::email::smtp::send_draft_via_smtp;
use omafind_core::chunker::chunk_text;
use omafind_core::config::{
    ensure_secure_dir, expand_home, OmafindConfig, PolicyMatcher,
};
use omafind_core::db::{generate_random_hex, sha256_hex, DraftInput, IndexDb};
use omafind_core::extract::{extract_document_text, is_supported_file};
use omafind_core::ipc::{
    append_audit, read_document_safe, validate_attachment_paths, verify_same_uid, DaemonRequest,
    DaemonResponse, EmailSyncSummary, PendingApprovalEntry, ReindexSummary, SendOutcomePayload,
};
use omafind_core::vault::SecretVault;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot, Mutex as AsyncMutex};

const APPROVAL_WAIT_SECS: u64 = 180;
const DRAFT_TTL_SECS: i64 = 86_400; // 24 hours so drafts stay reviewable in Vicinae

struct PendingApprovalState {
    waiter: Option<oneshot::Sender<SendOutcomePayload>>,
}

pub struct DaemonState {
    pub config: OmafindConfig,
    pub policy: PolicyMatcher,
    pub db: Mutex<IndexDb>,
    pub db_file: PathBuf,
    pub vault: SecretVault,
    pending_approvals: Mutex<HashMap<String, PendingApprovalState>>,
    email_sync_lock: AsyncMutex<()>,
}

impl DaemonState {
    pub fn new(config: OmafindConfig, db: IndexDb, db_file: PathBuf, vault: SecretVault) -> Result<Self, String> {
        let policy = PolicyMatcher::from_config(&config)?;
        Ok(Self {
            config,
            policy,
            db: Mutex::new(db),
            db_file,
            vault,
            pending_approvals: Mutex::new(HashMap::new()),
            email_sync_lock: AsyncMutex::new(()),
        })
    }
}

enum IndexFileOutcome {
    Indexed,
    Skipped,
    Removed,
}

fn sha256_hex_str(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn index_file(
    db: &mut IndexDb,
    cfg: &OmafindConfig,
    policy: &PolicyMatcher,
    path: &Path,
) -> Result<IndexFileOutcome, String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path_str = canon.to_string_lossy().into_owned();

    if policy.is_excluded(&canon) || !canon.is_file() || !is_supported_file(&canon) {
        let removed = db.delete_document(&path_str)?;
        return Ok(if removed > 0 {
            IndexFileOutcome::Removed
        } else {
            IndexFileOutcome::Skipped
        });
    }

    let meta = match fs::metadata(&canon) {
        Ok(m) => m,
        Err(_) => {
            let removed = db.delete_document(&path_str)?;
            return Ok(if removed > 0 {
                IndexFileOutcome::Removed
            } else {
                IndexFileOutcome::Skipped
            });
        }
    };

    let mtime_ns = meta.mtime().saturating_mul(1_000_000_000) + meta.mtime_nsec();
    let sensitivity = policy.sensitivity_for_path(&canon);

    if let Some((prev_mtime, _prev_hash, prev_sens)) = db.get_doc_signature(&path_str)? {
        if prev_mtime == mtime_ns && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    let Some(extracted) = extract_document_text(&canon, cfg.indexer.max_file_size_mb)? else {
        db.delete_document(&path_str)?;
        return Ok(IndexFileOutcome::Skipped);
    };

    let content_hash = sha256_hex_str(&extracted.text);
    if let Some((_prev_mtime, prev_hash, prev_sens)) = db.get_doc_signature(&path_str)? {
        if prev_hash == content_hash && prev_sens == sensitivity.as_str() {
            return Ok(IndexFileOutcome::Skipped);
        }
    }

    let chunks = chunk_text(
        &extracted.text,
        cfg.indexer.chunk_chars,
        cfg.indexer.chunk_overlap,
    );
    db.upsert_document(
        &path_str,
        extracted.source_type,
        sensitivity,
        &extracted.title,
        mtime_ns,
        meta.len() as i64,
        &content_hash,
        &chunks,
    )?;

    Ok(IndexFileOutcome::Indexed)
}

fn walk_dir_collect(
    dir: &Path,
    policy: &PolicyMatcher,
    out: &mut Vec<PathBuf>,
    depth: usize,
) {
    if depth > 24 || policy.is_excluded(dir) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if policy.is_excluded(&path) {
            continue;
        }
        if ft.is_dir() {
            walk_dir_collect(&path, policy, out, depth + 1);
        } else if ft.is_file() && is_supported_file(&path) {
            out.push(path);
        }
    }
}

pub fn full_scan(state: &DaemonState) -> Result<ReindexSummary, String> {
    let start = Instant::now();
    let mut candidates = Vec::new();
    for (root, _) in state.policy.resolved_roots() {
        if root.exists() {
            walk_dir_collect(root, &state.policy, &mut candidates, 0);
        }
    }

    let mut live_paths = HashSet::with_capacity(candidates.len());
    let mut indexed = 0usize;
    let mut skipped = 0usize;
    let mut removed = 0usize;

    let mut db = state.db.lock().map_err(|e| e.to_string())?;
    for path in candidates {
        let canon = fs::canonicalize(&path).unwrap_or(path);
        live_paths.insert(canon.to_string_lossy().into_owned());
        match index_file(&mut db, &state.config, &state.policy, &canon) {
            Ok(IndexFileOutcome::Indexed) => indexed += 1,
            Ok(IndexFileOutcome::Skipped) => skipped += 1,
            Ok(IndexFileOutcome::Removed) => removed += 1,
            Err(_) => skipped += 1,
        }
    }

    removed += db.prune_missing(&live_paths)?;

    Ok(ReindexSummary {
        indexed,
        skipped,
        removed,
        duration_ms: start.elapsed().as_millis() as u64,
    })
}

async fn sync_email_now(state: &DaemonState) -> Result<EmailSyncSummary, String> {
    let _guard = state.email_sync_lock.lock().await;
    let email_cfg = &state.config.connectors.email;
    if !email_cfg.enabled {
        return Err("Email connector is disabled in ~/.config/omafind/config.toml".into());
    }
    let creds = state
        .vault
        .load_email_credentials(&email_cfg.account_name)
        .await?
        .ok_or_else(|| "No email credentials stored in Secret Service (run: omafind auth add email)".to_string())?;
    sync_email_account(email_cfg, &creds, &state.db).await
}

fn spawn_desktop_prompt(draft_subject: &str, recipients: &[String]) {
    let _ = Command::new("vicinae")
        .args(["cmd", "launch", "@deecube/ai-web-search:drafts"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    let summary = format!("To: {}\nSubject: {}", recipients.join(", "), draft_subject);
    let _ = Command::new("notify-send")
        .args(["-a", "omafind", "Confirm Email Draft", &summary])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

async fn request_send_approval(
    state: Arc<DaemonState>,
    draft_id: String,
) -> Result<SendOutcomePayload, String> {
    if !state.config.connectors.email.enabled || !state.config.connectors.email.allow_send {
        return Err("Email sending is not enabled in config.toml".into());
    }

    let draft = {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.get_draft(&draft_id)?
            .ok_or_else(|| format!("Draft '{draft_id}' not found"))?
    };

    if draft.status != "pending" && draft.status != "awaiting_ui" {
        return Err(format!("Draft '{}' cannot be sent (status={})", draft_id, draft.status));
    }

    // Verify credentials exist before bothering the user UI
    state
        .vault
        .load_email_credentials(&state.config.connectors.email.account_name)
        .await?
        .ok_or_else(|| "No email credentials stored in Secret Service (run: omafind auth add email)".to_string())?;

    let challenge = generate_random_hex(32);
    let nonce_hash = sha256_hex(&challenge);
    {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.set_draft_awaiting_ui(&draft_id, Some(&nonce_hash))?;
    }

    let (tx, rx) = oneshot::channel::<SendOutcomePayload>();
    {
        let mut pending = state.pending_approvals.lock().map_err(|e| e.to_string())?;
        pending.insert(
            draft_id.clone(),
            PendingApprovalState { waiter: Some(tx) },
        );
    }

    // Store raw challenge ONLY in daemon's challenge map keyed inside pending_approvals?
    // Keep it even cleaner: ListPendingApprovals reads active challenge directly from a separate
    // map OR PendingApprovalState carries `challenge` strictly in daemon RAM (never sent over MCP).
    let outcome = wait_for_approval_with_challenge(state, &draft_id, &draft.subject, &draft.to, rx, challenge).await;
    outcome
}

async fn wait_for_approval_with_challenge(
    state: Arc<DaemonState>,
    draft_id: &str,
    subject: &str,
    to: &[String],
    rx: oneshot::Receiver<SendOutcomePayload>,
    challenge: String,
) -> Result<SendOutcomePayload, String> {
    {
        let mut store = ui_challenge_store().lock().map_err(|e| e.to_string())?;
        store.insert(draft_id.to_string(), challenge);
    }

    spawn_desktop_prompt(subject, to);

    let awaited = tokio::time::timeout(Duration::from_secs(APPROVAL_WAIT_SECS), rx).await;

    // Clean up ephemeral in-RAM handles regardless of result
    if let Ok(mut store) = ui_challenge_store().lock() {
        store.remove(draft_id);
    }
    if let Ok(mut pending) = state.pending_approvals.lock() {
        pending.remove(draft_id);
    }

    match awaited {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(_)) => Err("Approval wait channel closed before resolution.".into()),
        Err(_) => {
            if let Ok(db) = state.db.lock() {
                let _ = db.mark_draft_discarded(draft_id);
            }
            Err(format!("Timed out after {APPROVAL_WAIT_SECS}s waiting for user confirmation in Vicinae Review Drafts."))
        }
    }
}

fn ui_challenge_store() -> &'static Mutex<HashMap<String, String>> {
    use std::sync::OnceLock;
    static STORE: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

async fn resolve_draft(
    state: &DaemonState,
    draft_id: &str,
    approve: bool,
    challenge: Option<String>,
) -> Result<SendOutcomePayload, String> {
    if !approve {
        {
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.mark_draft_discarded(draft_id)?;
        }
        let outcome = SendOutcomePayload {
            draft_id: draft_id.to_string(),
            outcome: "discarded".into(),
            sent_message_id: None,
        };
        if let Ok(mut pending) = state.pending_approvals.lock() {
            if let Some(mut entry) = pending.remove(draft_id) {
                if let Some(waiter) = entry.waiter.take() {
                    let _ = waiter.send(outcome.clone());
                }
            }
        }
        if let Ok(mut store) = ui_challenge_store().lock() {
            store.remove(draft_id);
        }
        if state.config.privacy.audit_log {
            append_audit("email_draft_discarded", &format!("draft_id={draft_id}"));
        }
        return Ok(outcome);
    }

    let draft = {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        let d = db
            .get_draft(draft_id)?
            .ok_or_else(|| format!("Draft '{draft_id}' not found"))?;
        if d.status == "awaiting_ui" {
            let provided = challenge
                .as_deref()
                .ok_or_else(|| "Missing out-of-band confirmation challenge".to_string())?;
            if !db.verify_draft_nonce(draft_id, provided)? {
                return Err("Invalid or expired confirmation challenge".into());
            }
        } else if d.status != "pending" {
            return Err(format!("Draft '{}' cannot be sent (status={})", draft_id, d.status));
        }
        d
    };

    let creds = state
        .vault
        .load_email_credentials(&state.config.connectors.email.account_name)
        .await?
        .ok_or_else(|| "No email credentials stored in Secret Service".to_string())?;

    let message_id = send_draft_via_smtp(
        &state.config.connectors.email,
        &creds,
        &state.policy,
        state.config.indexer.max_file_size_mb,
        &draft,
    )
    .await?;

    {
        let db = state.db.lock().map_err(|e| e.to_string())?;
        db.mark_draft_sent(draft_id, &message_id)?;
    }

    if state.config.privacy.audit_log {
        append_audit(
            "email_sent",
            &format!(
                "draft_id={} to={} subject_len={} attachments={} msg_id={}",
                draft_id,
                draft.to.join(","),
                draft.subject.len(),
                draft.attachments.len(),
                message_id
            ),
        );
    }

    let outcome = SendOutcomePayload {
        draft_id: draft_id.to_string(),
        outcome: "sent".into(),
        sent_message_id: Some(message_id),
    };

    if let Ok(mut pending) = state.pending_approvals.lock() {
        if let Some(mut entry) = pending.remove(draft_id) {
            if let Some(waiter) = entry.waiter.take() {
                let _ = waiter.send(outcome.clone());
            }
        }
    }
    if let Ok(mut store) = ui_challenge_store().lock() {
        store.remove(draft_id);
    }

    Ok(outcome)
}

async fn handle_client(stream: UnixStream, state: Arc<DaemonState>) {
    if !verify_same_uid(&stream) {
        return;
    }
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();

    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
        return;
    }

    let response = match serde_json::from_str::<DaemonRequest>(&line) {
        Ok(DaemonRequest::Ping) => DaemonResponse::Ok,
        Ok(DaemonRequest::Status) => {
            let roots = state
                .policy
                .resolved_roots()
                .iter()
                .map(|(p, s)| format!("{} ({})", p.display(), s.as_str()))
                .collect();
            let email_cfg = &state.config.connectors.email;
            let email_addr = if email_cfg.email_address.trim().is_empty() {
                None
            } else {
                Some(email_cfg.email_address.clone())
            };
            match state.db.lock() {
                Ok(db) => match db.stats(Some(&state.db_file)) {
                    Ok(stats) => DaemonResponse::Status {
                        pid: std::process::id(),
                        stats,
                        roots,
                        email_enabled: email_cfg.enabled,
                        email_address: email_addr,
                    },
                    Err(message) => DaemonResponse::Error { message },
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::Reindex) => {
            let st = Arc::clone(&state);
            match tokio::task::spawn_blocking(move || full_scan(&st)).await {
                Ok(Ok(summary)) => DaemonResponse::Reindexed(summary),
                Ok(Err(message)) => DaemonResponse::Error { message },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::SyncEmail) => match sync_email_now(&state).await {
            Ok(summary) => DaemonResponse::EmailSynced(summary),
            Err(message) => DaemonResponse::Error { message },
        },
        Ok(DaemonRequest::SearchDocuments {
            query,
            path_prefix,
            file_types,
            allow_private,
            limit,
        }) => {
            let expanded_prefix = path_prefix
                .as_deref()
                .map(expand_home)
                .map(|p| {
                    fs::canonicalize(&p)
                        .unwrap_or(p)
                        .to_string_lossy()
                        .into_owned()
                });
            match state.db.lock() {
                Ok(db) => match db.search_documents(
                    &query,
                    expanded_prefix.as_deref(),
                    file_types.as_deref(),
                    allow_private,
                    limit,
                ) {
                    Ok(hits) => DaemonResponse::SearchResults { hits },
                    Err(message) => DaemonResponse::Error { message },
                },
                Err(e) => DaemonResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        Ok(DaemonRequest::ReadDocument {
            path,
            start_line,
            max_chars,
            allow_private,
            wrap_untrusted,
        }) => match read_document_safe(
            &state.policy,
            &path,
            start_line,
            max_chars,
            allow_private,
            wrap_untrusted,
            state.config.indexer.max_file_size_mb,
        ) {
            Ok(payload) => DaemonResponse::DocumentContent(payload),
            Err(message) => DaemonResponse::Error { message },
        },
        Ok(DaemonRequest::SearchMessages {
            query,
            connector,
            sender,
            since_ts,
            allow_private,
            limit,
        }) => match state.db.lock() {
            Ok(db) => match db.search_messages(
                &query,
                connector.as_deref(),
                sender.as_deref(),
                since_ts,
                allow_private,
                limit,
            ) {
                Ok(hits) => DaemonResponse::MessageResults { hits },
                Err(message) => DaemonResponse::Error { message },
            },
            Err(e) => DaemonResponse::Error {
                message: e.to_string(),
            },
        },
        Ok(DaemonRequest::GetThread {
            thread_id,
            allow_private,
            max_messages,
        }) => match state.db.lock() {
            Ok(db) => match db.get_thread(&thread_id, allow_private, max_messages) {
                Ok(messages) => DaemonResponse::ThreadMessages { messages },
                Err(message) => DaemonResponse::Error { message },
            },
            Err(e) => DaemonResponse::Error {
                message: e.to_string(),
            },
        },
        Ok(DaemonRequest::CreateDraft {
            to,
            cc,
            subject,
            body,
            attachments,
            reply_to_message_id,
        }) => {
            if to.is_empty() {
                DaemonResponse::Error {
                    message: "Draft requires at least one recipient".into(),
                }
            } else {
                match validate_attachment_paths(
                    &state.policy,
                    &attachments,
                    state.config.indexer.max_file_size_mb,
                ) {
                    Ok(safe_atts) => match state.db.lock() {
                        Ok(db) => match db.create_draft(
                            &DraftInput {
                                to,
                                cc,
                                subject,
                                body,
                                attachments: safe_atts,
                                reply_to_message_id,
                            },
                            DRAFT_TTL_SECS,
                        ) {
                            Ok(draft) => DaemonResponse::DraftCreated { draft },
                            Err(message) => DaemonResponse::Error { message },
                        },
                        Err(e) => DaemonResponse::Error {
                            message: e.to_string(),
                        },
                    },
                    Err(message) => DaemonResponse::Error { message },
                }
            }
        }
        Ok(DaemonRequest::ListDrafts { include_closed }) => match state.db.lock() {
            Ok(db) => match db.list_drafts(include_closed) {
                Ok(drafts) => DaemonResponse::DraftsList { drafts },
                Err(message) => DaemonResponse::Error { message },
            },
            Err(e) => DaemonResponse::Error {
                message: e.to_string(),
            },
        },
        Ok(DaemonRequest::ListPendingApprovals) => match state.db.lock() {
            Ok(db) => match db.list_drafts(false) {
                Ok(drafts) => {
                    let store = ui_challenge_store().lock().ok();
                    let entries = drafts
                        .into_iter()
                        .map(|draft| {
                            let challenge = store
                                .as_ref()
                                .and_then(|s| s.get(&draft.draft_id).cloned());
                            PendingApprovalEntry { draft, challenge }
                        })
                        .collect();
                    DaemonResponse::PendingApprovals { entries }
                }
                Err(message) => DaemonResponse::Error { message },
            },
            Err(e) => DaemonResponse::Error {
                message: e.to_string(),
            },
        },
        Ok(DaemonRequest::RequestSendApproval { draft_id }) => {
            match request_send_approval(Arc::clone(&state), draft_id).await {
                Ok(outcome) => DaemonResponse::SendOutcome(outcome),
                Err(message) => DaemonResponse::Error { message },
            }
        }
        Ok(DaemonRequest::ResolveDraft {
            draft_id,
            approve,
            challenge,
        }) => match resolve_draft(&state, &draft_id, approve, challenge).await {
            Ok(outcome) => DaemonResponse::SendOutcome(outcome),
            Err(message) => DaemonResponse::Error { message },
        },
        Err(e) => DaemonResponse::Error {
            message: format!("Malformed IPC request: {e}"),
        },
    };

    if let Ok(mut encoded) = serde_json::to_string(&response) {
        encoded.push('\n');
        let _ = write_half.write_all(encoded.as_bytes()).await;
    }
}

pub async fn run_daemon(
    config: OmafindConfig,
    db_file: PathBuf,
    sock_file: PathBuf,
) -> Result<(), String> {
    let db = IndexDb::open(&db_file)?;
    let state = Arc::new(DaemonState::new(
        config,
        db,
        db_file,
        SecretVault::Keyring,
    )?);

    if let Some(parent) = sock_file.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    if sock_file.exists() {
        let _ = fs::remove_file(&sock_file);
    }

    let listener = UnixListener::bind(&sock_file)
        .map_err(|e| format!("Failed binding {}: {e}", sock_file.display()))?;
    let _ = fs::set_permissions(&sock_file, fs::Permissions::from_mode(0o600));

    let init_state = Arc::clone(&state);
    tokio::task::spawn_blocking(move || {
        if let Err(e) = full_scan(&init_state) {
            eprintln!("[omafind-d] initial scan warning: {e}");
        }
    });

    // Periodic incremental IMAP email sync loop
    if state.config.connectors.email.enabled {
        let email_state = Arc::clone(&state);
        let interval_secs = state.config.connectors.email.sync_interval_secs.max(30);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
            loop {
                ticker.tick().await;
                if let Err(err) = sync_email_now(&email_state).await {
                    eprintln!("[omafind-d] email sync notice: {err}");
                }
            }
        });
    }

    // Incremental kernel inotify watcher
    let (fs_tx, mut fs_rx) = mpsc::unbounded_channel::<PathBuf>();
    let mut watcher: Option<RecommendedWatcher> =
        notify::recommended_watcher(move |res: Result<Event, _>| {
            if let Ok(ev) = res {
                match ev.kind {
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_) => {
                        for p in ev.paths {
                            let _ = fs_tx.send(p);
                        }
                    }
                    _ => {}
                }
            }
        })
        .ok();

    if let Some(ref mut w) = watcher {
        for (root, _) in state.policy.resolved_roots() {
            if root.exists() {
                let _ = w.watch(root, RecursiveMode::Recursive);
            }
        }
    }

    let watch_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut pending: HashSet<PathBuf> = HashSet::new();
        loop {
            let Some(p) = fs_rx.recv().await else { break };
            pending.insert(p);

            tokio::time::sleep(Duration::from_millis(350)).await;
            while let Ok(more) = fs_rx.try_recv() {
                pending.insert(more);
            }

            let batch: Vec<PathBuf> = pending.drain().collect();
            let st = Arc::clone(&watch_state);
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = st.db.lock() {
                    for path in batch {
                        let _ = index_file(&mut db, &st.config, &st.policy, &path);
                    }
                }
            })
            .await;
        }
    });

    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;

    loop {
        tokio::select! {
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            handle_client(stream, st).await;
                        });
                    }
                    Err(e) => {
                        eprintln!("[omafind-d] accept error: {e}");
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => break,
            _ = sigterm.recv() => break,
        }
    }

    drop(watcher);
    let _ = fs::remove_file(&sock_file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::config::RootConfig;
    use tempfile::tempdir;

    #[test]
    fn full_scan_indexes_docs_and_skips_secrets() {
        let dir = tempdir().unwrap();
        let docs_dir = dir.path().join("Desktop");
        fs::create_dir_all(&docs_dir).unwrap();
        fs::create_dir_all(docs_dir.join(".ssh")).unwrap();
        fs::write(docs_dir.join(".ssh/id_rsa"), "secret-key").unwrap();
        fs::write(
            docs_dir.join("plan.md"),
            "# Roadmap\nBuild omafind daemon with SQLite FTS5.",
        )
        .unwrap();

        let mut cfg = OmafindConfig::default();
        cfg.indexer.roots = vec![RootConfig {
            path: docs_dir.to_string_lossy().into_owned(),
            sensitivity: omafind_core::config::Sensitivity::Workspace,
        }];
        let db_file = dir.path().join("index.db");
        let db = IndexDb::open(&db_file).unwrap();
        let state = DaemonState::new(cfg, db, db_file, SecretVault::in_memory()).unwrap();

        let summary = full_scan(&state).unwrap();
        assert_eq!(summary.indexed, 1);

        let hits = state
            .db
            .lock()
            .unwrap()
            .search_documents("SQLite", None, None, false, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].path.ends_with("plan.md"));
    }
}
