//! Bounded, same-UID Unix-socket IPC client handler and typed request dispatcher.

use crate::approvals::{
    list_pending_approvals, request_send_approval, resolve_draft, DRAFT_TTL_SECS,
};
use crate::embedder::{embed_query_if_ready, ollama_health};
use crate::indexer::full_scan_with_options;
use crate::search::{handle_deidentify_for_web, handle_distill_private, handle_unified_query};
use crate::state::DaemonState;
use omafind_connectors::email::sync::sync_email_account;
use omafind_core::db::{DraftInput, MessageFilter};
use omafind_core::ipc::{verify_same_uid, DaemonRequest, DaemonResponse, EmailSyncSummary};
use omafind_core::paths::expand_home;
use omafind_core::policy::{validate_attachment_paths, Sensitivity};
use omafind_core::reader::read_document_safe;
use std::fs;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

const MAX_IPC_REQUEST_BYTES: u64 = 4 * 1024 * 1024;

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
        .ok_or_else(|| {
            "No email credentials stored in Secret Service (run: omafind auth add-email)".to_string()
        })?;
    let summary = sync_email_account(email_cfg, &creds, &state.db).await?;
    if summary.messages_upserted > 0 {
        state.notify_update("email");
    }
    Ok(summary)
}

pub(crate) async fn handle_client(stream: UnixStream, state: Arc<DaemonState>) {
    if !verify_same_uid(&stream) {
        return;
    }
    let (read_half, mut write_half) = stream.into_split();
    let limited = read_half.take(MAX_IPC_REQUEST_BYTES);
    let mut reader = BufReader::new(limited);
    let mut line = String::new();

    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
        return;
    }

    let response = match serde_json::from_str::<DaemonRequest>(&line) {
        Ok(req) => match dispatch_request(req, state).await {
            Ok(resp) => resp,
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

async fn dispatch_request(
    req: DaemonRequest,
    state: Arc<DaemonState>,
) -> Result<DaemonResponse, String> {
    match req {
        DaemonRequest::Ping => Ok(DaemonResponse::Ok),
        DaemonRequest::OllamaStatus => Ok(DaemonResponse::OllamaStatus(ollama_health(&state).await)),
        DaemonRequest::Status => {
            let ollama = ollama_health(&state).await;
            let st = Arc::clone(&state);
            let stats = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.stats(Some(&st.db_file))
            })
            .await
            .map_err(|e| e.to_string())??;
            let roots = state
                .policy
                .resolved_roots()
                .iter()
                .map(|(p, s)| format!("{} ({})", p.display(), s.as_str()))
                .collect();
            let email_cfg = &state.config.connectors.email;
            let email_address = (!email_cfg.email_address.trim().is_empty())
                .then(|| email_cfg.email_address.clone());
            Ok(DaemonResponse::Status {
                pid: std::process::id(),
                stats,
                roots,
                email_enabled: email_cfg.enabled,
                email_address,
                whatsapp_enabled: state.config.connectors.whatsapp.enabled,
                ollama,
            })
        }
        DaemonRequest::Reindex { include_messages } => {
            let st = Arc::clone(&state);
            let summary =
                tokio::task::spawn_blocking(move || full_scan_with_options(&st, include_messages))
                    .await
                    .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::Reindexed(summary))
        }
        DaemonRequest::SyncEmail => Ok(DaemonResponse::EmailSynced(sync_email_now(&state).await?)),
        DaemonRequest::UnifiedQuery { query, limit } => Ok(DaemonResponse::UnifiedResults(
            handle_unified_query(state, query, limit).await?,
        )),
        DaemonRequest::DistillPrivate {
            question,
            max_sources,
        } => Ok(DaemonResponse::DistilledAnswer(
            handle_distill_private(state, question, max_sources).await?,
        )),
        DaemonRequest::DeidentifyForWeb { query, snippets } => {
            let public_query = handle_deidentify_for_web(&state, &query, &snippets).await?;
            Ok(DaemonResponse::DeidentifiedQuery { public_query })
        }
        DaemonRequest::SearchDocuments {
            query,
            path_prefix,
            file_types,
            allow_private,
            limit,
        } => {
            let health = ollama_health(&state).await;
            let q_vec = embed_query_if_ready(&state, &query, &health).await;
            let st = Arc::clone(&state);
            let hits = tokio::task::spawn_blocking(move || {
                let expanded_prefix = path_prefix.as_deref().map(expand_home).map(|p| {
                    fs::canonicalize(&p)
                        .unwrap_or(p)
                        .to_string_lossy()
                        .into_owned()
                });
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.search_documents_hybrid(
                    &query,
                    q_vec.as_deref(),
                    expanded_prefix.as_deref(),
                    file_types.as_deref(),
                    allow_private,
                    limit,
                )
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::SearchResults { hits })
        }
        DaemonRequest::ReadDocument {
            path,
            start_line,
            max_chars,
            allow_private,
            wrap_untrusted,
        } => {
            let st = Arc::clone(&state);
            let payload = tokio::task::spawn_blocking(move || {
                read_document_safe(
                    &st.policy,
                    &path,
                    start_line,
                    max_chars,
                    allow_private,
                    wrap_untrusted,
                    st.config.indexer.max_file_size_mb,
                )
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::DocumentContent(payload))
        }
        DaemonRequest::SearchMessages {
            query,
            connector,
            sender,
            since_ts,
            archived,
            allow_private,
            limit,
        } => {
            let health = ollama_health(&state).await;
            let q_vec = embed_query_if_ready(&state, &query, &health).await;
            let st = Arc::clone(&state);
            let hits = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                if let Some(ref s) = sender {
                    if query.trim().is_empty() && since_ts.is_none() && archived.is_none() {
                        let resolved = db
                            .resolve_contacts(s, &st.config.contacts.aliases, 3)
                            .unwrap_or_default();
                        let raw_senders: Vec<String> = resolved
                            .into_iter()
                            .filter(|c| c.match_score >= 6.0)
                            .flat_map(|c| c.raw_senders)
                            .collect();
                        if !raw_senders.is_empty() {
                            let contact_hits = db.search_messages_by_senders(
                                &raw_senders,
                                connector.as_deref(),
                                allow_private,
                                limit,
                            )?;
                            if !contact_hits.is_empty() {
                                return Ok(contact_hits);
                            }
                        }
                    }
                }
                let mut hits = db.search_messages_hybrid_by_filter(
                    &query,
                    q_vec.as_deref(),
                    &MessageFilter {
                        connector: connector.as_deref(),
                        sender: sender.as_deref(),
                        since_ts,
                        archived,
                        allow_private,
                        limit,
                    },
                )?;
                if hits.is_empty() {
                    if let Some(ref s) = sender {
                        let resolved = db
                            .resolve_contacts(s, &st.config.contacts.aliases, 2)
                            .unwrap_or_default();
                        let raw_senders: Vec<String> = resolved
                            .into_iter()
                            .filter(|c| c.match_score >= 5.5)
                            .flat_map(|c| c.raw_senders)
                            .collect();
                        if !raw_senders.is_empty() {
                            hits = db.search_messages_by_senders(
                                &raw_senders,
                                connector.as_deref(),
                                allow_private,
                                limit,
                            )?;
                        }
                    }
                }
                Ok::<_, String>(hits)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MessageResults { hits })
        }
        DaemonRequest::ListContacts { query, limit } => {
            let st = Arc::clone(&state);
            let contacts = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.resolve_contacts(&query, &st.config.contacts.aliases, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::ContactsList { contacts })
        }
        DaemonRequest::GetThread {
            thread_id,
            allow_private,
            max_messages,
        } => {
            let st = Arc::clone(&state);
            let (messages, total_count) = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                let messages = db.get_thread(&thread_id, allow_private, max_messages)?;
                let total_count = db.count_thread_messages(&thread_id, allow_private).ok();
                Ok::<_, String>((messages, total_count))
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::ThreadMessages {
                messages,
                total_count,
            })
        }
        DaemonRequest::WaitForUpdate {
            since_seq,
            timeout_ms,
        } => {
            let mut rx = state.update_tx.subscribe();
            let (cur_seq, cur_kind) = rx.borrow_and_update().clone();
            if since_seq == 0 {
                Ok(DaemonResponse::UpdateNotification {
                    seq: cur_seq,
                    changed: false,
                    kind: cur_kind,
                })
            } else if cur_seq > since_seq {
                Ok(DaemonResponse::UpdateNotification {
                    seq: cur_seq,
                    changed: true,
                    kind: cur_kind,
                })
            } else {
                let wait_dur = Duration::from_millis(timeout_ms.unwrap_or(20_000).clamp(500, 30_000));
                match tokio::time::timeout(wait_dur, rx.changed()).await {
                    Ok(Ok(())) => {
                        let (new_seq, new_kind) = rx.borrow().clone();
                        Ok(DaemonResponse::UpdateNotification {
                            seq: new_seq,
                            changed: new_seq > since_seq,
                            kind: new_kind,
                        })
                    }
                    _ => Ok(DaemonResponse::UpdateNotification {
                        seq: cur_seq,
                        changed: false,
                        kind: "timeout".into(),
                    }),
                }
            }
        }
        DaemonRequest::CreateDraft {
            to,
            cc,
            subject,
            body,
            attachments,
            reply_to_message_id,
        } => {
            if to.is_empty() {
                return Err("Draft requires at least one recipient".into());
            }
            let safe_atts = validate_attachment_paths(
                &state.policy,
                &attachments,
                state.config.indexer.max_file_size_mb,
            )?;
            let db = state.db.lock().map_err(|e| e.to_string())?;
            let draft = db.create_draft(
                &DraftInput {
                    to,
                    cc,
                    subject,
                    body,
                    attachments: safe_atts,
                    reply_to_message_id,
                },
                DRAFT_TTL_SECS,
            )?;
            Ok(DaemonResponse::DraftCreated { draft })
        }
        DaemonRequest::UpdateDraft {
            draft_id,
            to,
            cc,
            subject,
            body,
            attachments,
        } => {
            let validated = match attachments {
                Some(ref raw) => Some(validate_attachment_paths(
                    &state.policy,
                    raw,
                    state.config.indexer.max_file_size_mb,
                )?),
                None => None,
            };
            let db = state.db.lock().map_err(|e| e.to_string())?;
            let draft = db.update_draft(
                &draft_id,
                &to,
                &cc,
                &subject,
                &body,
                validated.as_deref(),
            )?;
            Ok(DaemonResponse::DraftUpdated { draft })
        }
        DaemonRequest::ListDrafts { include_closed } => {
            let db = state.db_reader.lock().map_err(|e| e.to_string())?;
            Ok(DaemonResponse::DraftsList {
                drafts: db.list_drafts(include_closed)?,
            })
        }
        DaemonRequest::ListPendingApprovals => Ok(DaemonResponse::PendingApprovals {
            entries: list_pending_approvals(&state)?,
        }),
        DaemonRequest::RequestSendApproval { draft_id } => Ok(DaemonResponse::SendOutcome(
            request_send_approval(state, draft_id).await?,
        )),
        DaemonRequest::ResolveDraft {
            draft_id,
            approve,
            challenge,
        } => Ok(DaemonResponse::SendOutcome(
            resolve_draft(&state, &draft_id, approve, challenge).await?,
        )),
        DaemonRequest::UpsertArtifact {
            id,
            kind,
            title,
            body_text,
            updated_at,
            sensitivity,
        } => {
            let sens = sensitivity
                .as_deref()
                .map(Sensitivity::from_str_loose)
                .unwrap_or(Sensitivity::Workspace);
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.upsert_artifact(&id, &kind, &title, &body_text, updated_at, sens)?;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::DeleteArtifact { id } => {
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.delete_artifact(&id)?;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::ListChatThreads { limit } => {
            let db = state.db_reader.lock().map_err(|e| e.to_string())?;
            Ok(DaemonResponse::ChatThreadsList {
                threads_json: db.list_chat_threads(limit.unwrap_or(50))?,
            })
        }
        DaemonRequest::UpsertChatThread {
            id,
            title,
            updated_at,
            payload_json,
        } => {
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.upsert_chat_thread(&id, &title, updated_at, &payload_json)?;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::DeleteChatThread { id } => {
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.delete_chat_thread(&id)?;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::ClearChatThreads => {
            let db = state.db.lock().map_err(|e| e.to_string())?;
            db.clear_chat_threads()?;
            Ok(DaemonResponse::Ok)
        }
    }
}
