//! WhatsApp event dispatcher decomposed into focused handlers with lock-order hygiene.

use super::cache::{strip_ad_suffix, WaNameCache, SELF_CHAT_LABEL};
use super::extract::{
    build_wa_history_message_input, build_wa_message_input_resolved, extract_quoted_wa_media_ref,
    extract_raw_primary_text, extract_wa_link_thumbnail, extract_wa_media_ref, sync_cutoff_unix,
};
use super::{SelfCommandCallback, SelfCommandEnvelope, WaSender};
use crate::ChangeCallback;
use omafind_core::config::WhatsAppConnectorConfig;
use omafind_core::db::{IndexDb, MessageInput};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::Notify;
use whatsapp_rust::prelude::*;
use whatsapp_rust::wacore::types::events::{BatchOrigin, Event, EventKind, MessageBatch};
use whatsapp_rust::waproto::whatsapp as wa;

const WA_UPSERT_BATCH_SIZE: usize = 200;

pub(crate) const INGEST_EVENT_KINDS: &[EventKind] = &[
    EventKind::Connected,
    EventKind::Disconnected,
    EventKind::StreamError,
    EventKind::ConnectFailure,
    EventKind::Messages,
    EventKind::UndecryptableMessage,
    EventKind::HistorySync,
    EventKind::ArchiveUpdate,
    EventKind::ContactUpdate,
    EventKind::PushNameUpdate,
    EventKind::GroupUpdate,
    EventKind::OfflineSyncPreview,
    EventKind::OfflineSyncCompleted,
    EventKind::LoggedOut,
];

pub(crate) struct IngestContext {
    pub(crate) cfg: WhatsAppConnectorConfig,
    pub(crate) db: Arc<Mutex<IndexDb>>,
    pub(crate) names: Arc<RwLock<WaNameCache>>,
    pub(crate) ingested_count: Arc<AtomicUsize>,
    pub(crate) activity: Arc<Notify>,
    pub(crate) wa_sender: WaSender,
    pub(crate) on_change: Option<ChangeCallback>,
    pub(crate) on_self_command: Option<SelfCommandCallback>,
}

impl IngestContext {
    pub(crate) fn emit_change(&self, kind: &str) {
        if let Some(cb) = &self.on_change {
            cb(kind);
        }
    }
}

fn upsert_wa_batches(db: &Arc<Mutex<IndexDb>>, items: Vec<MessageInput>) -> usize {
    if items.is_empty() {
        return 0;
    }
    let mut written = 0usize;
    // Acquire & release the writer mutex per 200-message batch so large HistorySync imports
    // never starve interactive draft/approval/chat-save writes for multiple seconds.
    for chunk in items.chunks(WA_UPSERT_BATCH_SIZE) {
        let Ok(mut guard) = db.lock() else {
            eprintln!("[omafind-d] WhatsApp batch upsert skipped: DB mutex poisoned");
            break;
        };
        match guard.upsert_messages_batch(chunk) {
            Ok(_) => written += chunk.len(),
            Err(err) => eprintln!("[omafind-d] WhatsApp batch upsert error: {err}"),
        }
    }
    written
}

/// Records the logged-in account's own LID & phone-number JIDs (with multi-device AD suffixes
/// stripped) into `WaNameCache` so "Message Yourself" self-chats unify and label as `Me (Self)`.
pub(crate) fn sync_own_identity_into_cache(
    client: &Arc<Client>,
    names: &Arc<RwLock<WaNameCache>>,
) -> (Option<String>, Option<String>) {
    let own_lid = client.lid().map(|j| j.to_non_ad_string());
    let own_pn = client.pn().map(|j| j.to_non_ad_string());
    if own_lid.is_some() || own_pn.is_some() {
        if let Ok(mut cache) = names.write() {
            cache.record_self_jids(own_lid.as_deref(), own_pn.as_deref());
        }
    }
    (own_lid, own_pn)
}

async fn resolve_chat_and_sender_names(
    client: &Arc<Client>,
    names: &Arc<RwLock<WaNameCache>>,
    info: &MessageInfo,
) -> (Option<String>, Option<String>) {
    let chat_jid = info.source.chat.to_non_ad_string();
    let sender_jid = info.source.sender.to_non_ad_string();
    let push_name = info.push_name.trim();

    if !push_name.is_empty() && !info.source.is_from_me {
        if let Ok(mut cache) = names.write() {
            cache.record_push_name(&sender_jid, push_name);
            if let Some(alt) = info.source.sender_alt.as_ref() {
                cache.record_push_name(&alt.to_non_ad_string(), push_name);
            }
        }
    }

    if names.read().ok().is_some_and(|c| c.is_self_chat(&chat_jid)) {
        return (Some(SELF_CHAT_LABEL.to_string()), None);
    }

    let cached_chat = names.read().ok().and_then(|c| c.chat_name(&chat_jid));
    let chat_name = if cached_chat.is_some() {
        cached_chat
    } else if info.source.is_group {
        match client.groups().get_metadata(&info.source.chat).await {
            Ok(meta) if !meta.subject.trim().is_empty() => {
                if let Ok(mut cache) = names.write() {
                    cache.record_chat(&chat_jid, &meta.subject);
                }
                Some(meta.subject)
            }
            _ => None,
        }
    } else {
        None
    };

    let alt_str = if info.source.is_from_me {
        info.source
            .recipient_alt
            .as_ref()
            .map(|j| j.to_non_ad_string())
    } else {
        info.source.sender_alt.as_ref().map(|j| j.to_non_ad_string())
    };
    let lookup_jid = if info.source.is_from_me {
        &chat_jid
    } else {
        &sender_jid
    };
    let sender_name = names
        .read()
        .ok()
        .and_then(|c| c.sender_name(lookup_jid, alt_str.as_deref()));

    (chat_name, sender_name)
}

pub(crate) async fn handle_wa_event(
    event: Arc<Event>,
    client: Arc<Client>,
    ctx: &IngestContext,
    logged_out_flag: Option<&AtomicBool>,
) {
    match &*event {
        Event::Connected(_) => {
            sync_own_identity_into_cache(&client, &ctx.names);
            eprintln!("[omafind-d] WhatsApp WebSocket connected (real-time push active).");
            ctx.activity.notify_waiters();
        }
        Event::Disconnected(disc) => {
            eprintln!(
                "[omafind-d] WhatsApp WebSocket disconnected: {:?}",
                disc.reason
            );
        }
        Event::StreamError(err) => {
            eprintln!("[omafind-d] WhatsApp stream notice: code={}", err.code);
        }
        Event::ConnectFailure(fail) => {
            eprintln!("[omafind-d] WhatsApp connect notice: {:?}", fail.reason);
        }
        Event::OfflineSyncPreview(preview) => {
            eprintln!(
                "[omafind-d] WhatsApp offline catchup queued (messages={}, notifications={}).",
                preview.messages, preview.notifications
            );
        }
        Event::LoggedOut(_) => {
            if let Some(flag) = logged_out_flag {
                flag.store(true, Ordering::SeqCst);
            }
            eprintln!(
                "[omafind-d] WhatsApp linked session logged out; re-pair with 'omafind auth add-whatsapp'."
            );
        }
        Event::PushNameUpdate(upd) => {
            if let Ok(mut cache) = ctx.names.write() {
                cache.record_push_name(&upd.jid.to_string(), &upd.new_push_name);
            }
        }
        Event::ContactUpdate(cu) => handle_contact_update(cu, ctx),
        Event::GroupUpdate(g) => {
            if let Ok(mut cache) = ctx.names.write() {
                cache.invalidate_chat(&g.group_jid.to_string());
            }
        }
        Event::ArchiveUpdate(upd) => handle_archive_update(upd, &client, ctx).await,
        Event::Messages(batch) => handle_live_messages(batch, &client, ctx).await,
        Event::UndecryptableMessage(u) => {
            eprintln!(
                "[omafind-d] WhatsApp undecryptable message (id={}, chat={}, unavailable={}, type={:?}, mode={:?}).",
                u.info.id,
                u.info.source.chat.to_non_ad_string(),
                u.is_unavailable,
                u.unavailable_type,
                u.decrypt_fail_mode
            );
        }
        Event::HistorySync(_) => {
            let ev_arc = Arc::clone(&event);
            let ctx_clone = IngestContext {
                cfg: ctx.cfg.clone(),
                db: Arc::clone(&ctx.db),
                names: Arc::clone(&ctx.names),
                ingested_count: Arc::clone(&ctx.ingested_count),
                activity: Arc::clone(&ctx.activity),
                wa_sender: ctx.wa_sender.clone(),
                on_change: ctx.on_change.clone(),
                on_self_command: None,
            };
            let _ = tokio::task::spawn_blocking(move || {
                let Event::HistorySync(lazy) = &*ev_arc else {
                    return;
                };
                let mut stream = lazy.stream();
                let mut conversations = Vec::new();
                let mut conv = wa::Conversation::default();
                while let Ok(true) = stream.next_conversation_into(&mut conv) {
                    conversations.push(std::mem::take(&mut conv));
                }
                let pushnames: Vec<(String, String)> = stream
                    .remainder()
                    .ok()
                    .map(|rem| {
                        rem.pushnames
                            .into_iter()
                            .filter_map(|pn| Some((pn.id?, pn.pushname?)))
                            .collect()
                    })
                    .unwrap_or_default();
                handle_history_sync(conversations, pushnames, &ctx_clone);
            })
            .await;
        }
        Event::OfflineSyncCompleted(_) => {
            eprintln!("[omafind-d] WhatsApp offline catchup completed.");
            ctx.activity.notify_waiters();
        }
        _ => {}
    }
}

fn handle_contact_update(
    cu: &whatsapp_rust::wacore::types::events::ContactUpdate,
    ctx: &IngestContext,
) {
    let cu_jid = cu.jid.to_string();
    let best = cu
        .action
        .full_name
        .as_deref()
        .or(cu.action.first_name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (candidates, is_self) = if let Ok(mut cache) = ctx.names.write() {
        if let Some(pn) = cu.action.pn_jid.as_deref() {
            cache.record_alias(&cu_jid, pn);
        }
        if let Some(lid) = cu.action.lid_jid.as_deref() {
            cache.record_alias(&cu_jid, lid);
        }
        if let (Some(pn), Some(lid)) = (cu.action.pn_jid.as_deref(), cu.action.lid_jid.as_deref()) {
            cache.record_alias(pn, lid);
        }
        if let Some(name) = best {
            // `record_chat` & `record_push_name` fan out across all registered aliases.
            cache.record_chat(&cu_jid, name);
            cache.record_push_name(&cu_jid, name);
        }
        (cache.all_full_jids(&cu_jid), cache.is_self_chat(&cu_jid))
    } else {
        (vec![cu_jid], false)
    };

    if !is_self {
        if let Some(name) = best {
            if let Ok(db) = ctx.db.lock() {
                for cand in candidates {
                    let _ = db.update_connector_thread_label("whatsapp", &format!("wa:{cand}"), name);
                }
            }
        }
    }
}

async fn handle_archive_update(
    upd: &whatsapp_rust::wacore::types::events::ArchiveUpdate,
    client: &Arc<Client>,
    ctx: &IngestContext,
) {
    let archived = upd.action.archived.unwrap_or(false);
    let jid_str = upd.jid.to_string();
    if let Ok(Some(entry)) = client.get_lid_pn_entry(&upd.jid).await {
        if let Ok(mut cache) = ctx.names.write() {
            cache.record_alias(
                &format!("{}@lid", entry.lid),
                &format!("{}@s.whatsapp.net", entry.phone_number),
            );
        }
    }
    let candidates = if let Ok(mut cache) = ctx.names.write() {
        cache.record_archived(&jid_str, archived);
        cache.all_full_jids(&jid_str)
    } else {
        vec![jid_str]
    };
    let mut updated_rows = 0usize;
    if let Ok(db) = ctx.db.lock() {
        for cand in candidates {
            if let Ok(n) = db.set_thread_archived(&format!("wa:{cand}"), archived) {
                updated_rows += n;
            }
        }
    }
    if updated_rows > 0 {
        eprintln!(
            "[omafind-d] WhatsApp archive sync: marked {updated_rows} row(s) archived={archived}."
        );
        ctx.emit_change("whatsapp_archive");
    }
}

async fn handle_live_messages(batch_ev: &MessageBatch, client: &Arc<Client>, ctx: &IngestContext) {
    if !ctx.names.read().ok().is_some_and(|c| c.has_self_identity()) {
        sync_own_identity_into_cache(client, &ctx.names);
    }
    let is_live_batch = matches!(batch_ev.origin, BatchOrigin::Live);
    let mut batch = Vec::new();
    let mut media_kv_entries: Vec<(String, String)> = Vec::new();
    let mut eager_downloads: Vec<(String, Vec<String>, super::WaMediaRef)> = Vec::new();
    let mut pending_commands: Vec<SelfCommandEnvelope> = Vec::new();
    for inbound in batch_ev.iter() {
        let chat_jid_non_ad = inbound.info.source.chat.to_non_ad();
        let chat_jid_str = chat_jid_non_ad.to_string();
        let alt_jid_str = if inbound.info.source.is_from_me {
            inbound
                .info
                .source
                .recipient_alt
                .as_ref()
                .map(|j| j.to_non_ad_string())
        } else {
            inbound
                .info
                .source
                .sender_alt
                .as_ref()
                .map(|j| j.to_non_ad_string())
        };
        if !inbound.info.source.is_group {
            // Proactively resolve `@lid` <-> `@s.whatsapp.net` mapping via the local WA store
            // so live DMs & self-chats never split into duplicate `@lid` threads.
            if let Ok(Some(entry)) = client.get_lid_pn_entry(&chat_jid_non_ad).await {
                let lid_jid = strip_ad_suffix(&format!("{}@lid", entry.lid));
                let pn_jid = strip_ad_suffix(&format!("{}@s.whatsapp.net", entry.phone_number));
                if let Ok(mut cache) = ctx.names.write() {
                    cache.record_alias(&lid_jid, &pn_jid);
                }
            }
            if let Some(ref alt) = alt_jid_str {
                if let Ok(mut cache) = ctx.names.write() {
                    cache.record_alias(&chat_jid_str, alt);
                }
            }
        }
        let (chat_name, sender_name) =
            resolve_chat_and_sender_names(client, &ctx.names, &inbound.info).await;
        let (canonical_chat, is_self, is_archived) = ctx
            .names
            .read()
            .ok()
            .map(|c| {
                let canon = c.canonical_jid(&chat_jid_str);
                let self_flag = c.is_self_chat(&canon) || c.is_self_chat(&chat_jid_str);
                let arch = c.is_archived(&canon)
                    || c.is_archived(&chat_jid_str)
                    || alt_jid_str.as_deref().is_some_and(|a| c.is_archived(a));
                (canon, self_flag, arch)
            })
            .unwrap_or_else(|| (chat_jid_str.clone(), false, false));

        if chat_jid_str != canonical_chat {
            if let Ok(mut db) = ctx.db.lock() {
                let _ = db.merge_connector_thread_alias(
                    "whatsapp",
                    &format!("wa:{chat_jid_str}"),
                    &format!("wa:{canonical_chat}"),
                );
            }
        }

        let effective_chat_name = if is_self {
            Some(SELF_CHAT_LABEL.to_string())
        } else {
            chat_name
        };

        if let Some(mut input) = build_wa_message_input_resolved(
            &inbound.message,
            &inbound.info,
            &ctx.cfg,
            Some(&canonical_chat),
            effective_chat_name.as_deref(),
            sender_name.as_deref(),
            is_archived,
        ) {
            let sent_by_daemon = ctx.wa_sender.was_sent_by_daemon(&inbound.info.id)
                || super::starts_with_daemon_prefix(&input.body_text);
            if is_self && sent_by_daemon {
                input.sender = "omafind".into();
            }

            if is_self {
                if let Ok(db) = ctx.db.lock() {
                    let _ = db.update_connector_thread_label(
                        "whatsapp",
                        &format!("wa:{canonical_chat}"),
                        SELF_CHAT_LABEL,
                    );
                }
            } else if let (false, Some(label)) = (
                inbound.info.source.is_from_me,
                effective_chat_name.as_deref().or(sender_name.as_deref()),
            ) {
                if let Ok(db) = ctx.db.lock() {
                    let _ = db.update_connector_thread_label(
                        "whatsapp",
                        &format!("wa:{canonical_chat}"),
                        label,
                    );
                }
            }

            // Cache encrypted media descriptors for any live `Me (Self)` attachment so subsequent
            // swipe-replies (`/save <dir>`) or immediate follow-up `/save` commands can decrypt it.
            let live_media = if is_self
                && inbound.info.source.is_from_me
                && !inbound.info.source.is_group
                && !sent_by_daemon
            {
                extract_wa_media_ref(&inbound.message)
            } else {
                None
            };
            if let Some(ref m) = live_media {
                if let Ok(json_str) = serde_json::to_string(m) {
                    if let Ok(db) = ctx.db.lock() {
                        let _ = db.set_kv(&format!("wa_media:{}", inbound.info.id), &json_str);
                        let last_payload = serde_json::json!({
                            "msg_id": inbound.info.id,
                            "sent_at": input.sent_at,
                            "media": m,
                        });
                        if let Ok(s) = serde_json::to_string(&last_payload) {
                            let _ = db.set_kv("wa_media_last_self", &s);
                        }
                        // Append to rolling multi-file self-chat media drop tray (retains last 30 / 24h)
                        // so dropping multiple files and then running `implement protocol <name>` claims them all!
                        let mut tray: Vec<super::WaTrayMediaItem> = db
                            .get_kv(super::WA_MEDIA_TRAY_KV_KEY)
                            .ok()
                            .flatten()
                            .and_then(|raw| serde_json::from_str(&raw).ok())
                            .unwrap_or_default();
                        let cutoff = omafind_core::util::unix_secs().saturating_sub(86_400);
                        tray.retain(|it| it.sent_at >= cutoff && it.msg_id != inbound.info.id);
                        tray.push(super::WaTrayMediaItem {
                            msg_id: inbound.info.id.clone(),
                            sent_at: input.sent_at,
                            consumed: false,
                            media: m.clone(),
                        });
                        if tray.len() > 30 {
                            let drain = tray.len() - 30;
                            tray.drain(..drain);
                        }
                        if let Ok(tray_json) = serde_json::to_string(&tray) {
                            let _ = db.set_kv(super::WA_MEDIA_TRAY_KV_KEY, &tray_json);
                        }
                    }
                }
            }

            // Emit a Command Centre envelope ONLY for live, non-echoed, self-authored slash commands,
            // deterministic natural protocol triggers (`implement protocol <name>`), or swipe-replies
            // onto `◆ omafind` daemon bubbles inside the user's own `Me (Self)` chat.
            let mut dispatched_self_cmd = false;
            if is_live_batch
                && is_self
                && inbound.info.source.is_from_me
                && !inbound.info.source.is_group
                && !sent_by_daemon
                && ctx.on_self_command.is_some()
            {
                if let Some((primary, quoted_text, quoted_stanza_id)) =
                    extract_raw_primary_text(&inbound.message)
                {
                    let trimmed = primary.trim();
                    let is_slash_cmd = trimmed.starts_with('/') && !trimmed.starts_with("//");
                    let is_natural_proto =
                        omafind_core::protocols::is_natural_protocol_trigger(trimmed);
                    // Also forward direct swipe-replies onto outbound `◆ omafind` daemon bubbles
                    // so replying naturally in WhatsApp continues `agy`/`/ask` OR revises a protocol draft!
                    let is_daemon_reply_followup = !trimmed.starts_with("//")
                        && (quoted_text
                            .as_deref()
                            .is_some_and(super::starts_with_daemon_prefix)
                            || quoted_stanza_id
                                .as_deref()
                                .is_some_and(|sid| ctx.wa_sender.was_sent_by_daemon(sid)));
                    if is_slash_cmd || is_natural_proto || is_daemon_reply_followup {
                        let quoted_media = extract_quoted_wa_media_ref(&inbound.message);
                        dispatched_self_cmd = true;
                        pending_commands.push(SelfCommandEnvelope {
                            message_id: inbound.info.id.clone(),
                            self_chat_jid: canonical_chat.clone(),
                            text: trimmed.to_string(),
                            quoted_text,
                            quoted_stanza_id,
                            media: live_media,
                            quoted_media,
                            sent_at: input.sent_at,
                        });
                    }
                }
            }

            // Keep Command Centre control-plane RPC envelopes (`/...`, `*◆ omafind*`, swipe-replies
            // to `◆ omafind`) strictly in `remote_audit_log` / `chat_threads`, never polluting
            // personal `Me (Self)` notes in the `messages` search index!
            let skip_control_plane_index = is_self
                && (dispatched_self_cmd
                    || super::is_command_centre_self_traffic(&input.body_text, sent_by_daemon));
            if !skip_control_plane_index {
                if let Some(m) = extract_wa_media_ref(&inbound.message)
                    .filter(|m| m.is_previewable_image())
                {
                    if let Ok(json_str) = serde_json::to_string(&m) {
                        media_kv_entries.push((format!("wa_msg_media:{}", input.id), json_str));
                    }
                    if is_live_batch
                        && m.file_length <= 8 * 1024 * 1024
                        && eager_downloads.len() < 6
                    {
                        eager_downloads.push((
                            input.id.clone(),
                            input.attachments.clone(),
                            m,
                        ));
                    }
                } else {
                    let (inline_thumb, link_ref) = extract_wa_link_thumbnail(&inbound.message);
                    if let Some(bytes) = inline_thumb {
                        if let Ok(path) = omafind_core::paths::write_cached_wa_media(
                            &input.id,
                            Some("image/jpeg"),
                            &bytes,
                        ) {
                            let p_str = path.to_string_lossy().into_owned();
                            if !input.attachments.contains(&p_str) {
                                input.attachments.push(p_str);
                            }
                        }
                    } else if let Some(m) = link_ref {
                        if let Ok(json_str) = serde_json::to_string(&m) {
                            media_kv_entries.push((format!("wa_msg_media:{}", input.id), json_str));
                        }
                        if is_live_batch && eager_downloads.len() < 6 {
                            eager_downloads.push((
                                input.id.clone(),
                                input.attachments.clone(),
                                m,
                            ));
                        }
                    }
                }
                batch.push(input);
            }
        }
    }
    let written = upsert_wa_batches(&ctx.db, batch);
    if !media_kv_entries.is_empty() {
        if let Ok(db) = ctx.db.lock() {
            let _ = db.set_kv_batch(&media_kv_entries);
        }
    }
    if !eager_downloads.is_empty() {
        let dl_sender = ctx.wa_sender.clone();
        let dl_db = Arc::clone(&ctx.db);
        let dl_on_change = ctx.on_change.clone();
        let dl_activity = Arc::clone(&ctx.activity);
        tokio::spawn(async move {
            let mut cached_any = false;
            for (msg_id, mut atts, media) in eager_downloads {
                if let Ok(bytes) = dl_sender.download_media(&media).await {
                    if let Ok(path) = omafind_core::paths::write_cached_wa_media(
                        &msg_id,
                        media.mime_type.as_deref(),
                        &bytes,
                    ) {
                        let path_str = path.to_string_lossy().into_owned();
                        if !atts.contains(&path_str) {
                            atts.push(path_str);
                            if let Ok(db) = dl_db.lock() {
                                let _ = db.update_message_attachments(&msg_id, &atts);
                            }
                            cached_any = true;
                        }
                    }
                }
            }
            if cached_any {
                dl_activity.notify_waiters();
                if let Some(cb) = &dl_on_change {
                    cb("whatsapp_media");
                }
            }
        });
    }
    if written > 0 {
        ctx.ingested_count.fetch_add(written, Ordering::Relaxed);
        eprintln!("[omafind] Synced {written} live WhatsApp message(s).");
        ctx.activity.notify_waiters();
        ctx.emit_change("whatsapp_message");
    }
    if let Some(ref cb) = ctx.on_self_command {
        for cmd in pending_commands {
            cb(cmd);
        }
    }
}

fn handle_history_sync(
    conversations: Vec<wa::Conversation>,
    pushnames: Vec<(String, String)>,
    ctx: &IngestContext,
) {
    let cutoff = sync_cutoff_unix(ctx.cfg.sync_days);

    // 1. Update in-memory name/alias/archive cache first (no DB lock held).
    if let Ok(mut cache) = ctx.names.write() {
        for (id, name) in &pushnames {
            cache.record_push_name(id, name);
        }
        for c in &conversations {
            if let Some(pn) = c.pn_jid.as_deref() {
                cache.record_alias(&c.id, pn);
            }
            if let Some(new_jid) = c.new_jid.as_deref() {
                cache.record_alias(&c.id, new_jid);
            }
            if let Some(old_jid) = c.old_jid.as_deref() {
                cache.record_alias(&c.id, old_jid);
            }
            if let Some(arch) = c.archived {
                cache.record_archived(&c.id, arch);
            }
            if let Some(label) = c
                .name
                .as_deref()
                .or(c.display_name.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cache.record_chat(&c.id, label);
            } else if !c.id.ends_with("@g.us") {
                let inferred = c.messages.iter().rev().find_map(|hm| {
                    let wm = hm.message.as_option()?;
                    if wm.key.as_option()?.from_me.unwrap_or(false) {
                        return None;
                    }
                    wm.push_name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                });
                if let Some(name) = inferred {
                    cache.record_chat(&c.id, name);
                }
            }
        }
    }

    // 2. Snapshot archive/label updates & build message inputs under `names.read()` ONLY,
    //    then drop `names` before touching `ctx.db` so locks are never nested.
    let (archive_updates, label_updates, batch, media_kv_entries) = {
        let cache_guard = ctx.names.read().ok();
        let empty_cache = WaNameCache::default();
        let names_ref = cache_guard.as_deref().unwrap_or(&empty_cache);

        let mut archives: Vec<(String, bool)> = Vec::new();
        let mut labels: Vec<(String, String)> = Vec::new();
        let mut msgs: Vec<MessageInput> = Vec::new();
        let mut media_kv: Vec<(String, String)> = Vec::new();

        for c in &conversations {
            if let Some(arch) = c.archived {
                for cand in names_ref.all_full_jids(&c.id) {
                    archives.push((format!("wa:{cand}"), arch));
                }
            }
            let canonical_id = names_ref.canonical_jid(&c.id);
            let label_opt = if names_ref.is_self_chat(&c.id) || names_ref.is_self_chat(&canonical_id)
            {
                Some(SELF_CHAT_LABEL.to_string())
            } else {
                c.name
                    .as_deref()
                    .or(c.display_name.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| {
                        names_ref
                            .chat_name(&c.id)
                            .or_else(|| names_ref.sender_name(&c.id, c.pn_jid.as_deref()))
                    })
            };
            if let Some(label) = label_opt {
                labels.push((format!("wa:{canonical_id}"), label));
            }
            for hs_msg in &c.messages {
                if let Some(web_msg) = hs_msg.message.as_option() {
                    if let Some(input) =
                        build_wa_history_message_input(c, web_msg, &ctx.cfg, cutoff, names_ref)
                    {
                        let is_self_rpc = input.chat_or_folder == SELF_CHAT_LABEL
                            && super::is_command_centre_self_traffic(&input.body_text, false);
                        if !is_self_rpc {
                            let mut input = input;
                            if let Some(m) = web_msg
                                .message
                                .as_option()
                                .and_then(extract_wa_media_ref)
                                .filter(|m| m.is_previewable_image())
                            {
                                if let Ok(json_str) = serde_json::to_string(&m) {
                                    media_kv.push((format!("wa_msg_media:{}", input.id), json_str));
                                }
                            } else if let Some(raw_msg) = web_msg.message.as_option() {
                                let (inline_thumb, link_ref) = extract_wa_link_thumbnail(raw_msg);
                                if let Some(bytes) = inline_thumb {
                                    if let Ok(path) = omafind_core::paths::write_cached_wa_media(
                                        &input.id,
                                        Some("image/jpeg"),
                                        &bytes,
                                    ) {
                                        let p_str = path.to_string_lossy().into_owned();
                                        if !input.attachments.contains(&p_str) {
                                            input.attachments.push(p_str);
                                        }
                                    }
                                } else if let Some(m) = link_ref {
                                    if let Ok(json_str) = serde_json::to_string(&m) {
                                        media_kv.push((
                                            format!("wa_msg_media:{}", input.id),
                                            json_str,
                                        ));
                                    }
                                }
                            }
                            msgs.push(input);
                        }
                    }
                }
            }
        }
        (archives, labels, msgs, media_kv)
    };

    if let Ok(db_guard) = ctx.db.lock() {
        for (tid, arch) in archive_updates {
            let _ = db_guard.set_thread_archived(&tid, arch);
        }
        for (tid, label) in label_updates {
            let _ = db_guard.update_connector_thread_label("whatsapp", &tid, &label);
        }
    }

    let written = upsert_wa_batches(&ctx.db, batch);
    if !media_kv_entries.is_empty() {
        if let Ok(db_guard) = ctx.db.lock() {
            let _ = db_guard.set_kv_batch(&media_kv_entries);
        }
    }
    if written > 0 {
        let total = ctx.ingested_count.fetch_add(written, Ordering::Relaxed) + written;
        eprintln!(
            "[omafind] Indexed {written} WhatsApp history message(s) across {} chat(s) (session total: {total}).",
            conversations.len()
        );
        ctx.activity.notify_waiters();
        ctx.emit_change("whatsapp_history");
    }
}
