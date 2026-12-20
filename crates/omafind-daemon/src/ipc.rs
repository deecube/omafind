//! Bounded, same-UID Unix-socket IPC client handler and typed request dispatcher.

use crate::agy_planner::{handle_plan_query, PlanQueryInput};
use crate::approvals::{
    list_pending_approvals, request_send_approval, resolve_draft, DRAFT_TTL_SECS,
};
use crate::embedder::{embed_query_if_ready, ollama_health, ollama_health_fast};
use crate::indexer::full_scan_with_options;
use crate::search::{handle_deidentify_for_web, handle_distill_private, handle_unified_query};
use crate::state::DaemonState;
use omafind_connectors::email::actions::{
    archive_email_imap, execute_one_click_unsubscribe, set_email_seen_imap,
};
use omafind_connectors::email::sync::{enrich_email_headers_account, sync_email_account};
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

pub(crate) async fn sync_email_now(state: &DaemonState) -> Result<EmailSyncSummary, String> {
    let enabled: Vec<omafind_core::config::EmailConnectorConfig> = state
        .config
        .connectors
        .enabled_email_accounts()
        .into_iter()
        .cloned()
        .collect();
    if enabled.is_empty() {
        return Err("Email connector is disabled in ~/.config/omafind/config.toml".into());
    }
    let started = std::time::Instant::now();
    let mut folders_synced = 0usize;
    let mut messages_upserted = 0usize;
    let mut errors: Vec<String> = Vec::new();
    for email_cfg in &enabled {
        let lock = state.email_sync_lock_for(&email_cfg.account_name);
        let _guard = lock.lock().await;
        let creds = match state
            .vault
            .load_email_credentials(&email_cfg.account_name)
            .await
        {
            Ok(Some(c)) => c,
            Ok(None) => {
                let msg = format!(
                    "{}: no credentials stored in Secret Service (run: omafind auth add-email)",
                    email_cfg.account_name
                );
                state
                    .email_health_for(&email_cfg.account_name)
                    .set_error(msg.clone());
                errors.push(msg);
                continue;
            }
            Err(e) => {
                let msg = format!("{}: vault error: {e}", email_cfg.account_name);
                state
                    .email_health_for(&email_cfg.account_name)
                    .set_error(msg.clone());
                errors.push(msg);
                continue;
            }
        };
        match sync_email_account(email_cfg, &creds, &state.db).await {
            Ok(s) => {
                state.email_health_for(&email_cfg.account_name).set_ok();
                folders_synced += s.folders_synced;
                messages_upserted += s.messages_upserted;
            }
            Err(e) => {
                let msg = format!("{}: {e}", email_cfg.account_name);
                state
                    .email_health_for(&email_cfg.account_name)
                    .set_error(e);
                errors.push(msg);
            }
        }
    }
    if messages_upserted > 0 {
        state.notify_update("email");
    }
    if !errors.is_empty() && folders_synced == 0 {
        return Err(errors.join("; "));
    }
    Ok(EmailSyncSummary {
        folders_synced,
        messages_upserted,
        duration_ms: started.elapsed().as_millis() as u64,
    })
}

pub(crate) async fn handle_client(stream: UnixStream, state: Arc<DaemonState>) {
    if !verify_same_uid(&stream) {
        return;
    }
    let (read_half, mut write_half) = stream.into_split();
    let limited = read_half.take(MAX_IPC_REQUEST_BYTES);
    let mut reader = BufReader::new(limited);
    let mut line = String::new();

    let n = tokio::time::timeout(Duration::from_secs(15), reader.read_line(&mut line))
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or(0);
    if n == 0 {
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
        let _ = tokio::time::timeout(
            Duration::from_secs(10),
            write_half.write_all(encoded.as_bytes()),
        )
        .await;
    }
}

async fn dispatch_request(
    req: DaemonRequest,
    state: Arc<DaemonState>,
) -> Result<DaemonResponse, String> {
    if !matches!(
        req,
        DaemonRequest::Ping
            | DaemonRequest::InteractiveLease { .. }
            | DaemonRequest::Status
            | DaemonRequest::OllamaStatus
            | DaemonRequest::WaitForUpdate { .. }
            | DaemonRequest::ListChatThreads { .. }
    ) {
        state.mark_interactive_activity();
    }
    match req {
        DaemonRequest::Ping => Ok(DaemonResponse::Ok),
        DaemonRequest::InteractiveLease { acquire, ttl_secs } => {
            if acquire {
                state.acquire_interactive_lease(ttl_secs);
            } else {
                state.release_interactive_lease();
            }
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::OllamaStatus => Ok(DaemonResponse::OllamaStatus(ollama_health(&state).await)),
        DaemonRequest::Status => {
            let stats_fut = async {
                if let Some((cached, fresh)) = state.cached_stats_stale_ok() {
                    if !fresh {
                        state.spawn_stats_refresh_if_needed();
                    }
                    Ok::<_, String>(cached)
                } else {
                    let st = Arc::clone(&state);
                    tokio::task::spawn_blocking(move || st.refresh_stats_blocking())
                        .await
                        .map_err(|e| e.to_string())?
                }
            };
            let (ollama, stats) = tokio::join!(ollama_health_fast(&state), stats_fut);
            let stats = stats?;
            let (has_cloud_key, has_tavily_key) = state.cached_ai_cred_flags();
            let roots = state
                .policy
                .resolved_roots()
                .iter()
                .map(|(p, s)| format!("{} ({})", p.display(), s.as_str()))
                .collect();
            let email_enabled = state.config.connectors.has_enabled_email();
            let email_address = state.config.connectors.email_display_summary();
            let wa_enabled = state.config.connectors.whatsapp.enabled;
            Ok(DaemonResponse::Status {
                pid: std::process::id(),
                stats,
                roots,
                email_enabled,
                email_address,
                email_error: email_enabled.then(|| state.combined_email_error()).flatten(),
                whatsapp_enabled: wa_enabled,
                whatsapp_error: wa_enabled.then(|| state.whatsapp_health.error()).flatten(),
                ollama,
                has_cloud_key,
                has_tavily_key,
            })
        }
        DaemonRequest::Reindex { include_messages } => {
            let st = Arc::clone(&state);
            let summary =
                tokio::task::spawn_blocking(move || full_scan_with_options(&st, include_messages))
                    .await
                    .map_err(|e| e.to_string())??;
            if summary.indexed > 0 || summary.removed > 0 || summary.messages_cleaned > 0 {
                state.notify_update("files");
            }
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
        DaemonRequest::PlannerRoute { deep_plan } => {
            let (model, fb) = state
                .agy_planner
                .predicted_route(&state.config.planner, deep_plan);
            Ok(DaemonResponse::PlannerRoute {
                model,
                fallback_from: fb.as_ref().map(|(from, _)| from.clone()),
                fallback_kind: fb.map(|(_, kind)| kind.to_string()),
            })
        }
        DaemonRequest::PlanQuery {
            query,
            working_memory_contacts,
            working_memory_docs,
            allow_web,
            can_send_whatsapp,
            force_local,
            deep_plan,
        } => {
            let (plan, sanitized_prompt) = handle_plan_query(
                state,
                PlanQueryInput {
                    query,
                    working_memory_contacts,
                    working_memory_docs,
                    allow_web,
                    can_send_whatsapp,
                    force_local,
                    deep_plan,
                },
            )
            .await?;
            Ok(DaemonResponse::PlannedExecution {
                plan,
                sanitized_prompt,
            })
        }
        DaemonRequest::SearchDocuments {
            query,
            path_prefix,
            file_types,
            allow_private,
            limit,
        } => {
            let q_vec = if query.trim().is_empty() {
                None
            } else {
                let health = ollama_health_fast(&state).await;
                embed_query_if_ready(&state, &query, &health).await
            };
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
            prefer_recent,
        } => {
            let q_vec = if query.trim().is_empty() {
                None
            } else {
                let health = ollama_health_fast(&state).await;
                embed_query_if_ready(&state, &query, &health).await
            };
            let st = Arc::clone(&state);
            let hits = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                if let Some(ref s) = sender {
                    if query.trim().is_empty() {
                        let resolved = db
                            .resolve_contacts(s, &st.config.contacts.aliases, 3)
                            .unwrap_or_default();
                        let raw_senders: Vec<String> = resolved
                            .into_iter()
                            .filter(|c| c.match_score >= 6.0)
                            .flat_map(|c| c.raw_senders)
                            .collect();
                        if !raw_senders.is_empty() {
                            let contact_hits = db.search_messages_by_senders_filtered(
                                &raw_senders,
                                connector.as_deref(),
                                since_ts,
                                archived,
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
                        order: if prefer_recent {
                            omafind_core::db::MessageOrder::NewestRelevant
                        } else {
                            omafind_core::db::MessageOrder::Relevance
                        },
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
                            hits = db.search_messages_by_senders_filtered(
                                &raw_senders,
                                connector.as_deref(),
                                since_ts,
                                archived,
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
        DaemonRequest::ContactDossier {
            raw_senders,
            emails,
            display_name,
            limit,
        } => {
            let st = Arc::clone(&state);
            let dossier = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                let owner = st.config.connectors.own_emails_csv();
                db.contact_dossier(&raw_senders, &emails, &display_name, &owner, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::ContactDossier(dossier))
        }
        DaemonRequest::CompactDb { full_vacuum } => {
            let st = Arc::clone(&state);
            let stats = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.compact_database(Some(&st.db_file), full_vacuum)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.invalidate_mail_digest_cache();
            state.notify_update("index");
            Ok(DaemonResponse::DbCompacted(stats))
        }
        DaemonRequest::GetThread {
            thread_id,
            allow_private,
            max_messages,
        } => {
            struct ThreadMediaSnapshot {
                messages: Vec<omafind_core::db::MessageRecord>,
                total_count: Option<usize>,
                refs: Vec<(String, omafind_connectors::whatsapp::WaMediaRef)>,
                missing_media_msgs: Vec<omafind_core::db::MessageRecord>,
            }
            fn load_thread_and_media(
                db: &omafind_core::db::IndexDb,
                tid: &str,
                allow_private: bool,
                max_messages: usize,
            ) -> Result<ThreadMediaSnapshot, String> {
                let messages = db.get_thread(tid, allow_private, max_messages)?;
                let total_count = db.count_thread_messages(tid, allow_private).ok();
                let mut refs = Vec::new();
                let mut missing_media_msgs = Vec::new();
                if tid.starts_with("wa:") {
                    for m in messages.iter().rev() {
                        let already_has_img = m.attachments.iter().any(|a| {
                            let p = std::path::Path::new(a);
                            p.is_file() && omafind_core::extract::is_image_file(p)
                        });
                        if already_has_img
                            || omafind_core::paths::find_cached_wa_media(&m.id).is_some()
                        {
                            continue;
                        }
                        let stanza = m.id.rsplit(':').next().unwrap_or("");
                        let raw = db
                            .get_kv(&format!("wa_msg_media:{}", m.id))
                            .ok()
                            .flatten()
                            .or_else(|| {
                                (!stanza.is_empty())
                                    .then(|| db.get_kv(&format!("wa_media:{stanza}")).ok().flatten())
                                    .flatten()
                            });
                        if let Some(json_str) = raw {
                            if let Ok(parsed) =
                                serde_json::from_str::<omafind_connectors::whatsapp::WaMediaRef>(
                                    &json_str,
                                )
                            {
                                if parsed.is_previewable_image() && refs.len() < 6 {
                                    refs.push((m.id.clone(), parsed));
                                }
                            }
                        } else {
                            let b = m.body_text.trim();
                            if (b == "[Image]" || b == "[Sticker]")
                                && missing_media_msgs.len() < 4
                            {
                                missing_media_msgs.push(m.clone());
                            }
                        }
                    }
                }
                Ok(ThreadMediaSnapshot {
                    messages,
                    total_count,
                    refs,
                    missing_media_msgs,
                })
            }

            let st = Arc::clone(&state);
            let tid_for_db = thread_id.clone();
            let ThreadMediaSnapshot {
                mut messages,
                mut total_count,
                refs: mut wa_media_refs,
                missing_media_msgs,
            } = tokio::task::spawn_blocking(move || {
                    let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                    load_thread_and_media(&db, &tid_for_db, allow_private, max_messages)
                })
                .await
                .map_err(|e| e.to_string())??;

            if thread_id.starts_with("wa:")
                && !missing_media_msgs.is_empty()
                && state.wa_sender.is_connected().await
            {
                let pdo_key = format!("wa_pdo_resend:{thread_id}");
                let now_unix = omafind_core::util::unix_secs();
                let st_chk = Arc::clone(&state);
                let key_chk = pdo_key.clone();
                let cooldown_ok = tokio::task::spawn_blocking(move || {
                    let Ok(db) = st_chk.db_reader.lock() else {
                        return false;
                    };
                    let prev: i64 = db
                        .get_kv(&key_chk)
                        .ok()
                        .flatten()
                        .and_then(|s| s.parse::<i64>().ok())
                        .unwrap_or(0);
                    now_unix.saturating_sub(prev) >= 120
                })
                .await
                .unwrap_or(false);

                if cooldown_ok {
                    let st_mark = Arc::clone(&state);
                    let key_mark = pdo_key.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        if let Ok(db) = st_mark.db.lock() {
                            let _ = db.set_kv(&key_mark, &now_unix.to_string());
                        }
                    })
                    .await;
                    let mut rx = state.update_tx.subscribe();
                    let mut sent_any = false;
                    for mm in &missing_media_msgs {
                        let stanza = mm.id.rsplit(':').next().unwrap_or("");
                        if stanza.is_empty() {
                            continue;
                        }
                        let from_me = mm.sender.trim().eq_ignore_ascii_case("me");
                        let sender_lid: Option<String> = mm
                            .sender
                            .rsplit_once('(')
                            .and_then(|(_, rest)| rest.strip_suffix(')'))
                            .map(str::trim)
                            .filter(|d| d.len() >= 8 && d.chars().all(|c| c.is_ascii_digit()))
                            .map(|d| format!("{d}@lid"))
                            .or_else(|| {
                                mm.recipients
                                    .iter()
                                    .find(|r| r.contains('@'))
                                    .cloned()
                            });
                        match state
                            .wa_sender
                            .request_message_resend(
                                &thread_id,
                                stanza,
                                from_me,
                                sender_lid.as_deref(),
                            )
                            .await
                        {
                            Ok(()) => {
                                sent_any = true;
                                eprintln!(
                                    "[omafind-d] WhatsApp PDO resend sent thread={thread_id} msg={stanza}"
                                );
                            }
                            Err(err) => {
                                eprintln!(
                                    "[omafind-d] WhatsApp PDO resend failed thread={thread_id} msg={stanza}: {err}"
                                );
                            }
                        }
                    }
                    if sent_any {
                        let _ = tokio::time::timeout(Duration::from_secs(5), async {
                            while rx.changed().await.is_ok() {
                                let (_, kind) = rx.borrow_and_update().clone();
                                if kind == "whatsapp_media" {
                                    break;
                                }
                            }
                        })
                        .await;
                        let st_reload = Arc::clone(&state);
                        let tid_reload = thread_id.clone();
                        if let Ok(Ok(snap2)) = tokio::task::spawn_blocking(move || {
                            let db = st_reload.db_reader.lock().map_err(|e| e.to_string())?;
                            load_thread_and_media(&db, &tid_reload, allow_private, max_messages)
                        })
                        .await
                        {
                            messages = snap2.messages;
                            total_count = snap2.total_count;
                            wa_media_refs = snap2.refs;
                        }
                    }
                }
            }

            if thread_id.starts_with("wa:") {
                let mut att_updates: Vec<(String, Vec<String>)> = Vec::new();
                let ref_map: std::collections::HashMap<String, omafind_connectors::whatsapp::WaMediaRef> =
                    wa_media_refs.into_iter().collect();
                let mut dl_budget = 4usize;

                for m in messages.iter_mut().rev() {
                    let already_has_img = m.attachments.iter().any(|a| {
                        let p = std::path::Path::new(a);
                        p.is_file() && omafind_core::extract::is_image_file(p)
                    });
                    if already_has_img {
                        continue;
                    }
                    if let Some(cached) = omafind_core::paths::find_cached_wa_media(&m.id) {
                        let path_str = cached.to_string_lossy().into_owned();
                        if !m.attachments.contains(&path_str) {
                            m.attachments.push(path_str);
                            att_updates.push((m.id.clone(), m.attachments.clone()));
                        }
                        continue;
                    }
                    if dl_budget == 0 {
                        continue;
                    }
                    if let Some(media) = ref_map.get(&m.id) {
                        if media.file_length <= 12 * 1024 * 1024
                            && state.wa_sender.is_connected().await
                        {
                            dl_budget -= 1;
                            match tokio::time::timeout(
                                Duration::from_secs(8),
                                state.wa_sender.download_media(media),
                            )
                            .await
                            {
                                Ok(Ok(bytes)) => {
                                    if let Ok(path) = omafind_core::paths::write_cached_wa_media(
                                        &m.id,
                                        media.mime_type.as_deref(),
                                        &bytes,
                                    ) {
                                        let path_str = path.to_string_lossy().into_owned();
                                        if !m.attachments.contains(&path_str) {
                                            m.attachments.push(path_str);
                                            att_updates.push((m.id.clone(), m.attachments.clone()));
                                        }
                                    }
                                }
                                Ok(Err(e)) => {
                                    eprintln!(
                                        "[omafind-d] WhatsApp media decrypt/download failed msg={}: {e}",
                                        m.id
                                    );
                                }
                                Err(_) => {
                                    eprintln!(
                                        "[omafind-d] WhatsApp media download timed out msg={}",
                                        m.id
                                    );
                                }
                            }
                        }
                    }
                }
                if !att_updates.is_empty() {
                    let st_w = Arc::clone(&state);
                    let _ = tokio::task::spawn_blocking(move || {
                        if let Ok(db) = st_w.db.lock() {
                            for (mid, atts) in att_updates {
                                let _ = db.update_message_attachments(&mid, &atts);
                            }
                        }
                    })
                    .await;
                }
            }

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
            connector,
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
            let st = Arc::clone(&state);
            let draft = tokio::task::spawn_blocking(move || -> Result<_, String> {
                let conn = if connector.eq_ignore_ascii_case("whatsapp") {
                    "whatsapp".to_string()
                } else {
                    "email".to_string()
                };
                let (clean_to, clean_cc, safe_atts) = if conn == "whatsapp" {
                    let clean_jids = validate_whatsapp_jids(&to)?;
                    if !cc.is_empty() {
                        return Err("WhatsApp drafts do not support CC recipients.".into());
                    }
                    if !attachments.is_empty() {
                        return Err("WhatsApp drafts do not support file attachments.".into());
                    }
                    (clean_jids, Vec::new(), Vec::new())
                } else {
                    let atts = validate_attachment_paths(
                        &st.policy,
                        &attachments,
                        st.config.indexer.max_file_size_mb,
                    )?;
                    (to, cc, atts)
                };
                let db = st.db.lock().map_err(|e| e.to_string())?;
                let created = db.create_draft(
                    &DraftInput {
                        connector: conn.clone(),
                        to: clean_to.clone(),
                        cc: clean_cc,
                        subject,
                        body,
                        attachments: safe_atts,
                        reply_to_message_id,
                    },
                    DRAFT_TTL_SECS,
                )?;
                drop(db);
                if conn == "email" {
                    if let Ok(mut wdb) = st.db.lock() {
                        for rec in &clean_to {
                            let _ = wdb.record_mail_feedback(
                                rec,
                                true,
                                3.0,
                                Some("personal"),
                                "draft_composed",
                            );
                        }
                    }
                }
                Ok(created)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("drafts");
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
            let st = Arc::clone(&state);
            let draft = tokio::task::spawn_blocking(move || -> Result<_, String> {
                let existing = {
                    let rdb = st.db_reader.lock().map_err(|e| e.to_string())?;
                    rdb.get_draft(&draft_id)?
                        .ok_or_else(|| format!("Draft '{draft_id}' not found"))?
                };
                let (clean_to, clean_cc, validated_atts) = if existing.connector == "whatsapp" {
                    let clean_jids = validate_whatsapp_jids(&to)?;
                    if cc.iter().any(|c| !c.trim().is_empty()) {
                        return Err("WhatsApp drafts do not support CC recipients.".into());
                    }
                    if attachments
                        .as_ref()
                        .is_some_and(|a| a.iter().any(|p| !p.trim().is_empty()))
                    {
                        return Err("WhatsApp drafts do not support file attachments.".into());
                    }
                    (clean_jids, Vec::new(), Some(Vec::new()))
                } else {
                    let v = match attachments {
                        Some(ref raw) => Some(validate_attachment_paths(
                            &st.policy,
                            raw,
                            st.config.indexer.max_file_size_mb,
                        )?),
                        None => None,
                    };
                    (to, cc, v)
                };
                let db = st.db.lock().map_err(|e| e.to_string())?;
                db.update_draft(
                    &draft_id,
                    &clean_to,
                    &clean_cc,
                    &subject,
                    &body,
                    validated_atts.as_deref(),
                )
            })
            .await
            .map_err(|e| e.to_string())??;
            // Any previously issued WhatsApp `/ok` code for this draft must be invalidated on edit.
            state
                .command_centre
                .gate
                .invalidate_draft_challenge(&draft.draft_id);
            state.notify_update("drafts");
            Ok(DaemonResponse::DraftUpdated { draft })
        }
        DaemonRequest::ListDrafts { include_closed } => {
            let st = Arc::clone(&state);
            let drafts = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.list_drafts(include_closed)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::DraftsList { drafts })
        }
        DaemonRequest::ListPendingApprovals => {
            let st = Arc::clone(&state);
            let entries = tokio::task::spawn_blocking(move || list_pending_approvals(&st))
                .await
                .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::PendingApprovals { entries })
        }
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
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                db.upsert_artifact(&id, &kind, &title, &body_text, updated_at, sens)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("artifacts");
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::DeleteArtifact { id } => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                db.delete_artifact(&id)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("artifacts");
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::ListChatThreads { limit } => {
            let lim = limit.unwrap_or(50);
            if let Some(cached) = state.cached_recent_threads(lim) {
                return Ok(DaemonResponse::ChatThreadsList {
                    threads_json: cached,
                });
            }
            let st = Arc::clone(&state);
            let threads_json = tokio::task::spawn_blocking(move || {
                let gen_before = st.recent_threads_gen();
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                let fetch_lim = if lim <= 10 { 10 } else { lim };
                let rows = db.list_chat_threads(fetch_lim)?;
                if lim <= 10 {
                    st.store_recent_threads(gen_before, &rows);
                    Ok::<_, String>(rows.into_iter().take(lim).collect())
                } else {
                    st.store_recent_threads(gen_before, &rows);
                    Ok(rows)
                }
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::ChatThreadsList { threads_json })
        }
        DaemonRequest::UpsertChatThread {
            id,
            title,
            updated_at,
            payload_json,
        } => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                let res = db.upsert_chat_thread(&id, &title, updated_at, &payload_json);
                st.invalidate_recent_threads();
                res
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::DeleteChatThread { id } => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                let res = db.delete_chat_thread(&id);
                st.invalidate_recent_threads();
                res
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::ClearChatThreads => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                let res = db.clear_chat_threads();
                st.invalidate_recent_threads();
                res
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::SearchMemoryFacts {
            query,
            allow_private,
            limit,
        } => {
            let health = ollama_health_fast(&state).await;
            let q_vec = crate::embedder::embed_query_if_ready(&state, &query, &health).await;
            let st = Arc::clone(&state);
            let facts = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.search_memory_facts_hybrid(&query, q_vec.as_deref(), allow_private, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MemoryFacts { facts })
        }
        DaemonRequest::ListMemoryFacts { limit } => {
            let st = Arc::clone(&state);
            let lim = limit.unwrap_or(40);
            let facts = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.list_memory_facts(lim)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MemoryFacts { facts })
        }
        DaemonRequest::ConsolidateMemory { full_rescan } => {
            let st = Arc::clone(&state);
            let stats = tokio::task::spawn_blocking(move || {
                let db = st.db.lock().map_err(|e| e.to_string())?;
                let (m_cap, d_cap, t_cap) = if full_rescan {
                    (2000, 8000, 50)
                } else {
                    (250, 120, 40)
                };
                db.consolidate_episodic_memory(m_cap, d_cap, t_cap, full_rescan)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MemoryConsolidated(stats))
        }
        DaemonRequest::DailyBrief {
            horizon_days,
            allow_private,
        } => {
            let st = Arc::clone(&state);
            let own = state.config.connectors.own_emails_csv();
            let brief = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.generate_daily_brief(&own, horizon_days, allow_private)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::DailyBrief(brief))
        }
        DaemonRequest::ListRemoteAudit { limit, status } => {
            let st = Arc::clone(&state);
            let lim = limit.unwrap_or(100);
            let entries = tokio::task::spawn_blocking(move || {
                let db = st.db_reader.lock().map_err(|e| e.to_string())?;
                db.list_remote_audit(lim, status.as_deref())
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::RemoteAuditList { entries })
        }
        DaemonRequest::ListProtocols { runs_limit } => {
            let st = Arc::clone(&state);
            let lim = runs_limit.unwrap_or(25);
            let (protocols, runs) = tokio::task::spawn_blocking(move || {
                let _ = omafind_core::protocols::ensure_starter_protocol_if_missing();
                let protocols = omafind_core::protocols::load_all_protocols();
                let runs = st
                    .db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .list_protocol_runs(lim)?;
                Ok::<_, String>((protocols, runs))
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::ProtocolsList { protocols, runs })
        }
        DaemonRequest::RunProtocol {
            name,
            note,
            dry_run,
        } => {
            let spec = omafind_core::protocols::find_protocol(&name).ok_or_else(|| {
                format!(
                    "Protocol `{name}` not found in {}.",
                    omafind_core::paths::protocols_dir().display()
                )
            })?;
            let ctx = crate::command_centre::protocol_executor::ProtocolExecContext {
                trigger_text: format!(
                    "/p {}{name}{}",
                    if dry_run { "--dry-run " } else { "" },
                    note.as_deref()
                        .map(|n| format!(" {n}"))
                        .unwrap_or_default()
                ),
                note,
                dry_run,
                ..Default::default()
            };
            let run = crate::command_centre::protocol_executor::execute_protocol_run(
                &state, &spec, ctx, None, 0,
            )
            .await;
            Ok(DaemonResponse::ProtocolRunOutcome { run })
        }
        DaemonRequest::ResumeProtocol { run_id } => {
            let run = crate::command_centre::protocol_executor::resume_protocol_run(
                &state,
                run_id.as_deref(),
                None,
                None,
            )
            .await?;
            Ok(DaemonResponse::ProtocolRunOutcome { run })
        }
        DaemonRequest::MailStats => {
            let st = Arc::clone(&state);
            let stats = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .mail_triage_stats()
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailStats(stats))
        }
        DaemonRequest::MailTriage { force_all } => {
            let st = Arc::clone(&state);
            let stats = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.triage_all_emails(force_all)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("email");
            Ok(DaemonResponse::MailStats(stats))
        }
        DaemonRequest::MailSenders { promo_only, limit } => {
            let st = Arc::clone(&state);
            let senders = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .mail_sender_rollup(promo_only, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailSenders { senders })
        }
        DaemonRequest::MailReceipts { since_days, limit } => {
            let st = Arc::clone(&state);
            let hits = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .mail_receipts(since_days, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MessageResults { hits })
        }
        DaemonRequest::MailAwaitReply { since_days, limit } => {
            let st = Arc::clone(&state);
            let user_email = state.config.connectors.own_emails_csv();
            let items = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .mail_awaiting_reply(&user_email, since_days, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailAwaitReply { items })
        }
        DaemonRequest::MailDigest { since_days, limit } => {
            if let Some((cached, fresh)) = state.cached_mail_digest(since_days, limit) {
                if !fresh {
                    state.spawn_mail_digest_refresh_if_needed(since_days, limit);
                }
                return Ok(DaemonResponse::MailDigest(cached));
            }
            let st = Arc::clone(&state);
            let digest = tokio::task::spawn_blocking(move || {
                st.refresh_mail_digest_blocking(since_days, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailDigest(digest))
        }
        DaemonRequest::MailSearch {
            query,
            category,
            limit,
        } => {
            let st = Arc::clone(&state);
            let hits = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .search_emails_by_category(&query, category.as_deref(), true, limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MessageResults { hits })
        }
        DaemonRequest::MailPrunePromo {
            sender_filter,
            older_than_days,
            include_automated,
            dry_run,
        } => {
            let st = Arc::clone(&state);
            let result = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.prune_promo_emails(
                    sender_filter.as_deref(),
                    older_than_days,
                    include_automated,
                    dry_run,
                )
            })
            .await
            .map_err(|e| e.to_string())??;
            if !dry_run && result.deleted > 0 {
                state.invalidate_mail_digest_cache();
                state.notify_update("email");
            }
            Ok(DaemonResponse::MailPruned(result))
        }
        DaemonRequest::MailFeedback {
            target,
            positive,
            delta,
            forced_category,
            reason,
        } => {
            let st = Arc::clone(&state);
            let rec = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.record_mail_feedback(
                    &target,
                    positive,
                    delta,
                    forced_category.as_deref(),
                    &reason,
                )
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("email");
            Ok(DaemonResponse::MailAffinity(rec))
        }
        DaemonRequest::MailAffinities { limit } => {
            let st = Arc::clone(&state);
            let items = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .list_mail_affinities(limit)
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailAffinities { items })
        }
        DaemonRequest::MailClearFeedback { target } => {
            let st = Arc::clone(&state);
            let removed = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.clear_mail_feedback(&target)
            })
            .await
            .map_err(|e| e.to_string())??;
            if removed {
                state.notify_update("email");
            }
            Ok(DaemonResponse::MailFeedbackCleared { removed })
        }
        DaemonRequest::MailLearnEngagement {
            topic_text,
            senders,
            weight,
            reason,
        } => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = st.db.try_lock() {
                    db.record_engagement_signal(&topic_text, &senders, weight, &reason);
                }
            });
            Ok(DaemonResponse::MailEngagementRecorded)
        }
        DaemonRequest::MailListPage {
            query,
            category,
            account,
            before_cursor,
            limit,
        } => {
            let st = Arc::clone(&state);
            let page = tokio::task::spawn_blocking(move || {
                st.db_reader
                    .lock()
                    .map_err(|e| e.to_string())?
                    .query_mail_page(
                        &query,
                        category.as_deref(),
                        account.as_deref(),
                        before_cursor,
                        true,
                        limit,
                    )
            })
            .await
            .map_err(|e| e.to_string())??;
            Ok(DaemonResponse::MailPage(page))
        }
        DaemonRequest::MailMoveCategory {
            message_id,
            category,
            apply_to_sender,
        } => {
            let st = Arc::clone(&state);
            let (moved_cat, updated_count) = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.record_category_move(&message_id, &category, apply_to_sender)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("email");
            Ok(DaemonResponse::MailCategoryMoved {
                category: moved_cat.as_str().to_string(),
                updated_count,
            })
        }
        DaemonRequest::MailImplicitSignal {
            message_id,
            kind,
            skipped_above_ids,
        } => {
            let st = Arc::clone(&state);
            tokio::task::spawn_blocking(move || {
                if let Ok(mut db) = st.db.try_lock() {
                    let _ = db.record_implicit_interaction(&message_id, &kind, &skipped_above_ids);
                }
            });
            Ok(DaemonResponse::Ok)
        }
        DaemonRequest::MailUndoFeedback => {
            let st = Arc::clone(&state);
            let res = tokio::task::spawn_blocking(move || {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                db.undo_last_mail_feedback()
            })
            .await
            .map_err(|e| e.to_string())??;
            if res.undone {
                state.notify_update("email");
            }
            Ok(DaemonResponse::MailUndone(res))
        }
        DaemonRequest::MailEnrichHeaders => {
            let enabled: Vec<omafind_core::config::EmailConnectorConfig> = state
                .config
                .connectors
                .enabled_email_accounts()
                .into_iter()
                .cloned()
                .collect();
            let mut enriched_count = 0usize;
            for acct in &enabled {
                let lock = state.email_sync_lock_for(&acct.account_name);
                let _guard = lock.lock().await;
                if let Ok(Some(creds)) = state
                    .vault
                    .load_email_credentials(&acct.account_name)
                    .await
                {
                    if let Ok(n) = enrich_email_headers_account(acct, &creds, &state.db).await {
                        enriched_count += n;
                    }
                }
            }
            let st = Arc::clone(&state);
            let (repaired_html, stats) = tokio::task::spawn_blocking(move || -> Result<(usize, _), String> {
                let mut db = st.db.lock().map_err(|e| e.to_string())?;
                let repaired = db.repair_raw_html_email_bodies()?;
                let stats = db.triage_all_emails(true)?;
                Ok((repaired, stats))
            })
            .await
            .map_err(|e| e.to_string())??;
            enriched_count += repaired_html;
            state.notify_update("email");
            Ok(DaemonResponse::MailEnriched {
                enriched_count,
                stats,
            })
        }
        DaemonRequest::MailArchive { message_id } => {
            let st_read = Arc::clone(&state);
            let mid_read = message_id.clone();
            let target = tokio::task::spawn_blocking(move || {
                let db = st_read.db_reader.lock().map_err(|e| e.to_string())?;
                db.get_email_action_target(&mid_read)
            })
            .await
            .map_err(|e| e.to_string())??
            .ok_or_else(|| format!("Email `{message_id}` not found in local index."))?;

            let acct_opt = state
                .config
                .connectors
                .resolve_send_account(Some(&target.id), None)
                .cloned();
            let mut archive_folder = acct_opt
                .as_ref()
                .and_then(|a| {
                    a.sync_folders
                        .iter()
                        .find(|f| omafind_connectors::email::is_archive_folder(f))
                        .cloned()
                })
                .unwrap_or_else(|| "Archive".to_string());

            let mut synced_remote = false;
            let mut remote_note = String::new();
            if let Some(acct) = acct_opt {
                if acct.enabled {
                    let lock = state.email_sync_lock_for(&acct.account_name);
                    let _guard = lock.lock().await;
                    if let Ok(Some(creds)) = state
                        .vault
                        .load_email_credentials(&acct.account_name)
                        .await
                    {
                        match archive_email_imap(
                            &acct,
                            &creds,
                            &target.chat_or_folder,
                            target.imap_uid,
                            target.imap_uid_validity,
                            &target.id,
                        )
                        .await
                        {
                            Ok(dest) => {
                                archive_folder = dest;
                                synced_remote = true;
                                remote_note = format!("synced to {}", acct.account_name);
                            }
                            Err(e) => {
                                remote_note = format!("local only ({e})");
                            }
                        }
                    } else {
                        remote_note = "local only (no IMAP credentials)".into();
                    }
                }
            }

            let st_w = Arc::clone(&state);
            let mid_w = message_id.clone();
            let dest_w = archive_folder.clone();
            tokio::task::spawn_blocking(move || {
                let mut db = st_w.db.lock().map_err(|e| e.to_string())?;
                db.mark_email_archived_local(&mid_w, &dest_w)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.invalidate_mail_digest_cache();
            state.notify_update("email");
            let summary = if synced_remote {
                format!("Archived → {archive_folder} ({remote_note}).")
            } else if remote_note.is_empty() {
                format!("Archived locally → {archive_folder}.")
            } else {
                format!("Archived → {archive_folder} ({remote_note}).")
            };
            Ok(DaemonResponse::MailActionDone {
                action: "archive".into(),
                message_id,
                synced_remote,
                summary,
            })
        }
        DaemonRequest::MailSetRead {
            message_id,
            is_read,
        } => {
            let st_read = Arc::clone(&state);
            let mid_read = message_id.clone();
            let target = tokio::task::spawn_blocking(move || {
                let db = st_read.db_reader.lock().map_err(|e| e.to_string())?;
                db.get_email_action_target(&mid_read)
            })
            .await
            .map_err(|e| e.to_string())??
            .ok_or_else(|| format!("Email `{message_id}` not found in local index."))?;

            let mut synced_remote = false;
            let mut remote_note = String::new();
            if let Some(acct) = state
                .config
                .connectors
                .resolve_send_account(Some(&target.id), None)
                .cloned()
            {
                if acct.enabled {
                    let lock = state.email_sync_lock_for(&acct.account_name);
                    let _guard = lock.lock().await;
                    if let Ok(Some(creds)) = state
                        .vault
                        .load_email_credentials(&acct.account_name)
                        .await
                    {
                        match set_email_seen_imap(
                            &acct,
                            &creds,
                            &target.chat_or_folder,
                            target.imap_uid,
                            target.imap_uid_validity,
                            &target.id,
                            is_read,
                        )
                        .await
                        {
                            Ok(()) => {
                                synced_remote = true;
                                remote_note = format!("synced to {}", acct.account_name);
                            }
                            Err(e) => {
                                remote_note = format!("local only ({e})");
                            }
                        }
                    }
                }
            }

            let st_w = Arc::clone(&state);
            let mid_w = message_id.clone();
            tokio::task::spawn_blocking(move || {
                let mut db = st_w.db.lock().map_err(|e| e.to_string())?;
                db.set_email_read_local(&mid_w, is_read)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.notify_update("email");
            let verb = if is_read { "Marked read" } else { "Marked unread" };
            let summary = if remote_note.is_empty() {
                format!("{verb} locally.")
            } else {
                format!("{verb} ({remote_note}).")
            };
            Ok(DaemonResponse::MailActionDone {
                action: if is_read { "mark_read" } else { "mark_unread" }.into(),
                message_id,
                synced_remote,
                summary,
            })
        }
        DaemonRequest::MailSnooze {
            message_id,
            thread_id,
            snooze_secs,
        } => {
            let until = if snooze_secs > 0 {
                omafind_core::util::unix_secs().saturating_add(snooze_secs)
            } else {
                0
            };
            let st_w = Arc::clone(&state);
            let mid_w = message_id.clone();
            let tid_w = thread_id.clone();
            tokio::task::spawn_blocking(move || {
                let mut db = st_w.db.lock().map_err(|e| e.to_string())?;
                db.set_message_snooze(&mid_w, &tid_w, until)
            })
            .await
            .map_err(|e| e.to_string())??;
            state.invalidate_mail_digest_cache();
            state.notify_update("email");
            let summary = if until == 0 {
                "Cleared snooze on thread.".into()
            } else {
                format!(
                    "Snoozed thread until {} (hidden from ATTENTION & Reply).",
                    omafind_core::util::format_unix_local(until)
                )
            };
            Ok(DaemonResponse::MailActionDone {
                action: "snooze".into(),
                message_id,
                synced_remote: false,
                summary,
            })
        }
        DaemonRequest::MailUnsubscribe {
            message_id,
            confirm,
        } => {
            let st_read = Arc::clone(&state);
            let mid_read = message_id.clone();
            let target = tokio::task::spawn_blocking(move || {
                let db = st_read.db_reader.lock().map_err(|e| e.to_string())?;
                db.get_email_action_target(&mid_read)
            })
            .await
            .map_err(|e| e.to_string())??
            .ok_or_else(|| format!("Email `{message_id}` not found in local index."))?;

            let meta = omafind_core::db::EmailEnvelopeMeta::from_json(&target.envelope_json);
            let Some(url) = meta.unsubscribe_url.filter(|u| !u.trim().is_empty()) else {
                return Ok(DaemonResponse::MailUnsubscribeResult {
                    message_id,
                    mode: "none".into(),
                    url: None,
                    one_click: false,
                    executed: false,
                    summary: "No List-Unsubscribe header found on this email (use Alt+M to mute sender).".into(),
                });
            };
            let low = url.to_ascii_lowercase();
            let mode = if meta.one_click_unsub && low.starts_with("https://") {
                "one_click"
            } else if low.starts_with("https://") || low.starts_with("http://") {
                "browser"
            } else if low.starts_with("mailto:") {
                "mailto"
            } else {
                "none"
            };

            if !confirm {
                let desc = match mode {
                    "one_click" => "RFC 8058 one-click POST",
                    "browser" => "open unsubscribe page in browser",
                    "mailto" => "create unsubscribe mailto draft",
                    _ => "unsupported scheme",
                };
                return Ok(DaemonResponse::MailUnsubscribeResult {
                    message_id,
                    mode: mode.into(),
                    url: Some(url),
                    one_click: mode == "one_click",
                    executed: false,
                    summary: format!(
                        "Confirm unsubscribe from {} ({desc})? Press Alt+U again.",
                        target.sender
                    ),
                });
            }

            if mode == "one_click" {
                match execute_one_click_unsubscribe(&url).await {
                    Ok(status) => {
                        let st_w = Arc::clone(&state);
                        let sender_w = target.sender.clone();
                        let _ = tokio::task::spawn_blocking(move || {
                            if let Ok(mut db) = st_w.db.lock() {
                                let _ = db.record_mail_feedback(
                                    &sender_w,
                                    false,
                                    10.0,
                                    Some("promo"),
                                    "one_click_unsubscribe",
                                );
                            }
                        })
                        .await;
                        state.invalidate_mail_digest_cache();
                        state.notify_update("email");
                        Ok(DaemonResponse::MailUnsubscribeResult {
                            message_id,
                            mode: "one_click".into(),
                            url: Some(url),
                            one_click: true,
                            executed: true,
                            summary: format!(
                                "Unsubscribed via RFC 8058 one-click POST (HTTP {status}) & muted sender."
                            ),
                        })
                    }
                    Err(e) => Ok(DaemonResponse::MailUnsubscribeResult {
                        message_id,
                        mode: "browser".into(),
                        url: Some(url),
                        one_click: false,
                        executed: false,
                        summary: format!("One-click POST failed ({e}); opening in browser."),
                    }),
                }
            } else {
                Ok(DaemonResponse::MailUnsubscribeResult {
                    message_id,
                    mode: mode.into(),
                    url: Some(url),
                    one_click: false,
                    executed: false,
                    summary: format!("Ready to unsubscribe ({mode})."),
                })
            }
        }
    }
}

pub(crate) fn validate_whatsapp_jids(to: &[String]) -> Result<Vec<String>, String> {
    let non_empty: Vec<String> = to
        .iter()
        .map(|s| s.trim().strip_prefix("wa:").unwrap_or(s.trim()).to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.len() != 1 {
        return Err("WhatsApp drafts require exactly one recipient JID.".into());
    }
    let jid = &non_empty[0];
    if !jid.contains('@') || jid.chars().any(char::is_whitespace) {
        return Err(format!(
            "Invalid WhatsApp recipient JID '{jid}' (expected <id>@s.whatsapp.net, <id>@lid, or <id>@g.us)."
        ));
    }
    Ok(non_empty)
}
