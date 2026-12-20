//! Local recall, pinned-document hydration, thread hydration, and explicit image OCR fallback.

use super::context::{extract_in_document_topic_query, hydrate_document_via_ipc};
use super::grounding::extract_explicit_image_paths;
use super::memory::hydrate_thread_into_hit;
use super::types::{ipc_call_resilient, truncate_chars, AgentEvent};
use crate::ai::{filter_context_for_query, resolve_reply_target_grounded, wants_email_draft, ReplyTarget};
use crate::config::OmafindConfig;
use crate::db::{ArtifactHit, DocumentHit, MessageHit};
use crate::ipc::{DaemonRequest, DaemonResponse};
use crate::ollama::OllamaHealth;
use crate::policy::Sensitivity;
use std::time::Instant;

pub(super) async fn hydrate_pinned_document<F>(
    pinned_path: &str,
    raw_query: &str,
    decision_keywords: &str,
    fallback_sens: Sensitivity,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> (Vec<DocumentHit>, Sensitivity, bool)
where
    F: FnMut(AgentEvent) + Send,
{
    let doc_base = std::path::Path::new(pinned_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(pinned_path)
        .to_string();
    let topic_q = if !decision_keywords.is_empty() {
        decision_keywords.to_string()
    } else {
        extract_in_document_topic_query(raw_query, pinned_path)
    };
    let mut target_start_line: usize = 1;
    let mut scoped_hits: Vec<DocumentHit> = Vec::new();

    if !topic_q.is_empty() {
        let sid = *next_tool_id;
        *next_tool_id += 1;
        let st0 = Instant::now();
        on_event(AgentEvent::ToolStarted {
            id: sid,
            tool: "search_documents".into(),
            arg: truncate_chars(&format!("{topic_q} ({doc_base})"), 48),
        });
        if let Ok(DaemonResponse::SearchResults { hits }) =
            ipc_call_resilient(&DaemonRequest::SearchDocuments {
                query: topic_q,
                path_prefix: Some(pinned_path.to_string()),
                file_types: None,
                allow_private: true,
                limit: 4,
            })
            .await
        {
            if let Some(first) = hits.first() {
                target_start_line = if first.score >= 12.0 {
                    first.start_line.max(1)
                } else {
                    first.start_line.saturating_sub(4).max(1)
                };
            }
            let cnt = hits.len();
            scoped_hits = hits;
            on_event(AgentEvent::ToolFinished {
                id: sid,
                summary: format!("{cnt} section(s)"),
                elapsed_ms: st0.elapsed().as_millis() as u64,
                ok: true,
            });
        } else {
            on_event(AgentEvent::ToolFinished {
                id: sid,
                summary: "full read".into(),
                elapsed_ms: st0.elapsed().as_millis() as u64,
                ok: true,
            });
        }
    }

    let rid = *next_tool_id;
    *next_tool_id += 1;
    let rt0 = Instant::now();
    on_event(AgentEvent::ToolStarted {
        id: rid,
        tool: "read_document".into(),
        arg: truncate_chars(&doc_base, 48),
    });
    if let Some(hydrated) =
        hydrate_document_via_ipc(pinned_path, Some(target_start_line), 3400, true).await
    {
        let summary = format!("L{}-{}", hydrated.start_line, hydrated.end_line);
        on_event(AgentEvent::ToolFinished {
            id: rid,
            summary,
            elapsed_ms: rt0.elapsed().as_millis() as u64,
            ok: true,
        });
        let sens = Sensitivity::from_str_loose(&hydrated.sensitivity);
        let mut merged = vec![hydrated];
        for h in scoped_hits {
            if h.start_line != merged[0].start_line {
                merged.push(h);
            }
        }
        (merged, sens, true)
    } else {
        on_event(AgentEvent::ToolFinished {
            id: rid,
            summary: "unavailable".into(),
            elapsed_ms: rt0.elapsed().as_millis() as u64,
            ok: false,
        });
        (scoped_hits, fallback_sens, false)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_unified_local_recall<F>(
    raw_query: &str,
    effective_query: &str,
    pinned_thread_id: Option<&str>,
    cfg: &OmafindConfig,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> Result<
    (
        Vec<DocumentHit>,
        Vec<MessageHit>,
        Vec<ArtifactHit>,
        Sensitivity,
        Option<OllamaHealth>,
    ),
    String,
>
where
    F: FnMut(AgentEvent) + Send,
{
    let recall_id = *next_tool_id;
    *next_tool_id += 1;
    let recall_t0 = Instant::now();
    on_event(AgentEvent::ToolStarted {
        id: recall_id,
        tool: "search_local".into(),
        arg: truncate_chars(effective_query, 48),
    });

    let unified_resp = ipc_call_resilient(&DaemonRequest::UnifiedQuery {
        query: effective_query.to_string(),
        limit: 8,
    })
    .await;

    let (raw_docs, raw_messages, raw_artifacts, ollama_health) = match unified_resp {
        Ok(DaemonResponse::UnifiedResults(u)) => {
            let summary = format!("{} msg · {} doc", u.messages.len(), u.docs.len());
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary,
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: true,
            });
            (u.docs, u.messages, u.artifacts, Some(u.ollama))
        }
        Ok(DaemonResponse::Error { message }) => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: message.clone(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err(format!("Local index error: {message}"));
        }
        Err(err) => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: err.clone(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err(format!(
                "{err}\nCheck daemon: systemctl --user status omafind-d.service"
            ));
        }
        _ => {
            on_event(AgentEvent::ToolFinished {
                id: recall_id,
                summary: "unexpected IPC response".into(),
                elapsed_ms: recall_t0.elapsed().as_millis() as u64,
                ok: false,
            });
            return Err("Daemon returned an unexpected IPC response.".into());
        }
    };

    let (mut docs, mut messages, artifacts, mut max_sens) =
        filter_context_for_query(effective_query, raw_docs, raw_messages, raw_artifacts);

    let mut pinned_hydrated_tid: Option<String> = None;
    if let Some(pinned_tid) = pinned_thread_id {
        if messages.first().map(|m| m.thread_id.as_str()) != Some(pinned_tid) {
            if let Ok(DaemonResponse::ThreadMessages {
                messages: thread, ..
            }) = ipc_call_resilient(&DaemonRequest::GetThread {
                thread_id: pinned_tid.to_string(),
                allow_private: true,
                max_messages: 4,
            })
            .await
            {
                if let Some(latest) = thread.last() {
                    let mut pinned_hit = MessageHit {
                        id: latest.id.clone(),
                        connector: latest.connector.clone(),
                        chat_or_folder: latest.chat_or_folder.clone(),
                        thread_id: pinned_tid.to_string(),
                        sender: latest.sender.clone(),
                        subject: latest.subject.clone(),
                        sent_at: latest.sent_at,
                        sensitivity: latest.sensitivity.clone(),
                        snippet: latest.body_text.clone(),
                        attachments: latest.attachments.clone(),
                        score: 100.0,
                        archived: latest.archived,
                        mail_category: String::new(),
                    };
                    hydrate_thread_into_hit(
                        &mut pinned_hit,
                        &thread,
                        &cfg.connectors.own_emails_csv(),
                    );
                    max_sens =
                        max_sens.max(Sensitivity::from_str_loose(&pinned_hit.sensitivity));
                    messages.retain(|existing| existing.thread_id != pinned_tid);
                    messages.insert(0, pinned_hit);
                    pinned_hydrated_tid = Some(pinned_tid.to_string());
                }
            }
        }
    }

    if let Some(m1) = messages.first_mut() {
        if pinned_hydrated_tid.as_deref() != Some(m1.thread_id.as_str()) {
            let tid = *next_tool_id;
            *next_tool_id += 1;
            let t0 = Instant::now();
            let label = if m1.subject.trim().is_empty() {
                m1.chat_or_folder.clone()
            } else {
                m1.subject.clone()
            };
            on_event(AgentEvent::ToolStarted {
                id: tid,
                tool: "get_thread".into(),
                arg: truncate_chars(&label, 44),
            });
            if let Ok(DaemonResponse::ThreadMessages {
                messages: thread, ..
            }) = ipc_call_resilient(&DaemonRequest::GetThread {
                thread_id: m1.thread_id.clone(),
                allow_private: true,
                max_messages: 4,
            })
            .await
            {
                hydrate_thread_into_hit(m1, &thread, &cfg.connectors.own_emails_csv());
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: format!("{} msg hydrated", thread.len()),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    ok: true,
                });
            } else {
                on_event(AgentEvent::ToolFinished {
                    id: tid,
                    summary: "snippet used".into(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    ok: true,
                });
            }
        }
    }

    let mut explicit_imgs = extract_explicit_image_paths(raw_query);
    for msg in &messages {
        for att in &msg.attachments {
            let p = std::path::Path::new(att);
            if p.is_file()
                && crate::extract::is_image_file(p)
                && !explicit_imgs.contains(att)
                && explicit_imgs.len() < 3
            {
                explicit_imgs.push(att.clone());
            }
        }
    }
    for img_path in explicit_imgs.iter().rev() {
        if !docs.iter().any(|d| d.path == *img_path) {
            if let Some(hit) = hydrate_document_via_ipc(img_path, Some(1), 3200, true).await {
                max_sens = max_sens.max(Sensitivity::from_str_loose(&hit.sensitivity));
                docs.insert(0, hit);
            } else if let Ok(Some(ex)) = {
                let path_buf = std::path::PathBuf::from(img_path);
                tokio::task::spawn_blocking(move || {
                    crate::extract::extract_document_text(&path_buf, 25)
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()))
            } {
                docs.insert(
                    0,
                    DocumentHit {
                        path: img_path.clone(),
                        title: ex.title,
                        source_type: ex.source_type.to_string(),
                        sensitivity: Sensitivity::PrivateLocal.as_str().to_string(),
                        start_line: 1,
                        end_line: ex.text.lines().count().max(1),
                        snippet: truncate_chars(&ex.text, 2700),
                        score: 100.0,
                    },
                );
                max_sens = max_sens.max(Sensitivity::PrivateLocal);
            }
        }
    }

    if wants_email_draft(effective_query) {
        if let ReplyTarget::EmailReply { index_1based, .. } = resolve_reply_target_grounded(
            effective_query,
            &messages,
            cfg.connectors.whatsapp.can_send(),
            Some(&cfg.connectors.own_emails_csv()),
        ) {
            if index_1based > 1 {
                if let Some(target_msg) = messages.get_mut(index_1based - 1) {
                    if let Ok(DaemonResponse::ThreadMessages {
                        messages: thread, ..
                    }) = ipc_call_resilient(&DaemonRequest::GetThread {
                        thread_id: target_msg.thread_id.clone(),
                        allow_private: true,
                        max_messages: 4,
                    })
                    .await
                    {
                        hydrate_thread_into_hit(
                            target_msg,
                            &thread,
                            &cfg.connectors.own_emails_csv(),
                        );
                    }
                }
            }
        }
    }

    Ok((docs, messages, artifacts, max_sens, ollama_health))
}

/// Resolves the user's verified WhatsApp `Me (Self)` self-chat hit from the local daemon index.
pub(super) async fn resolve_whatsapp_self_chat_hit() -> Option<MessageHit> {
    if let Ok(DaemonResponse::MessageResults { hits }) =
        ipc_call_resilient(&DaemonRequest::SearchMessages {
            query: String::new(),
            connector: Some("whatsapp".into()),
            sender: Some("Me (Self)".into()),
            since_ts: None,
            archived: None,
            allow_private: true,
            limit: 5,
            prefer_recent: false,
        })
        .await
    {
        return hits
            .into_iter()
            .find(|m| m.connector == "whatsapp" && m.chat_or_folder.eq_ignore_ascii_case("Me (Self)"));
    }
    None
}

