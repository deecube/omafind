//! WhatsApp event dispatcher decomposed into focused handlers with lock-order hygiene.

use super::cache::WaNameCache;
use super::extract::{
    build_wa_history_message_input, build_wa_message_input_resolved, sync_cutoff_unix,
};
use crate::ChangeCallback;
use omafind_core::config::WhatsAppConnectorConfig;
use omafind_core::db::{IndexDb, MessageInput};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::Notify;
use whatsapp_rust::prelude::*;
use whatsapp_rust::wacore::types::events::{Event, EventKind};
use whatsapp_rust::waproto::whatsapp as wa;

const WA_UPSERT_BATCH_SIZE: usize = 200;

pub(crate) const INGEST_EVENT_KINDS: &[EventKind] = &[
    EventKind::Connected,
    EventKind::Disconnected,
    EventKind::StreamError,
    EventKind::ConnectFailure,
    EventKind::Messages,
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
    pub(crate) on_change: Option<ChangeCallback>,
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
    let Ok(mut guard) = db.lock() else {
        eprintln!("[omafind-d] WhatsApp batch upsert skipped: DB mutex poisoned");
        return 0;
    };
    let mut written = 0usize;
    for chunk in items.chunks(WA_UPSERT_BATCH_SIZE) {
        match guard.upsert_messages_batch(chunk) {
            Ok(_) => written += chunk.len(),
            Err(err) => eprintln!("[omafind-d] WhatsApp batch upsert error: {err}"),
        }
    }
    written
}

async fn resolve_chat_and_sender_names(
    client: &Arc<Client>,
    names: &Arc<RwLock<WaNameCache>>,
    info: &MessageInfo,
) -> (Option<String>, Option<String>) {
    let chat_jid = info.source.chat.to_string();
    let sender_jid = info.source.sender.to_string();
    let push_name = info.push_name.trim();

    if !push_name.is_empty() && !info.source.is_from_me {
        if let Ok(mut cache) = names.write() {
            cache.record_push_name(&sender_jid, push_name);
            if let Some(alt) = info.source.sender_alt.as_ref() {
                cache.record_push_name(&alt.to_string(), push_name);
            }
        }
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
        info.source.recipient_alt.as_ref().map(ToString::to_string)
    } else {
        info.source.sender_alt.as_ref().map(ToString::to_string)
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
        Event::Messages(_) => handle_live_messages(&event, &client, ctx).await,
        Event::HistorySync(lazy) => {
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
            handle_history_sync(conversations, pushnames, ctx);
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

    let candidates = if let Ok(mut cache) = ctx.names.write() {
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
        cache.all_full_jids(&cu_jid)
    } else {
        vec![cu_jid]
    };

    if let Some(name) = best {
        if let Ok(db) = ctx.db.lock() {
            for cand in candidates {
                let _ = db.update_connector_thread_label("whatsapp", &format!("wa:{cand}"), name);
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

async fn handle_live_messages(event: &Event, client: &Arc<Client>, ctx: &IngestContext) {
    let mut batch = Vec::new();
    for inbound in event.messages() {
        let chat_jid_str = inbound.info.source.chat.to_string();
        let alt_jid_str = if inbound.info.source.is_from_me {
            inbound
                .info
                .source
                .recipient_alt
                .as_ref()
                .map(ToString::to_string)
        } else {
            inbound
                .info
                .source
                .sender_alt
                .as_ref()
                .map(ToString::to_string)
        };
        if let Some(ref alt) = alt_jid_str {
            if !inbound.info.source.is_group {
                if let Ok(mut cache) = ctx.names.write() {
                    cache.record_alias(&chat_jid_str, alt);
                }
            }
        }
        let (chat_name, sender_name) =
            resolve_chat_and_sender_names(client, &ctx.names, &inbound.info).await;
        let is_archived = ctx.names.read().ok().is_some_and(|c| {
            c.is_archived(&chat_jid_str)
                || alt_jid_str.as_deref().is_some_and(|a| c.is_archived(a))
        });
        if let Some(input) = build_wa_message_input_resolved(
            &inbound.message,
            &inbound.info,
            &ctx.cfg,
            chat_name.as_deref(),
            sender_name.as_deref(),
            is_archived,
        ) {
            if let (false, Some(label)) = (
                inbound.info.source.is_from_me,
                chat_name.as_deref().or(sender_name.as_deref()),
            ) {
                if let Ok(db) = ctx.db.lock() {
                    let _ = db.update_connector_thread_label(
                        "whatsapp",
                        &format!("wa:{chat_jid_str}"),
                        label,
                    );
                }
            }
            batch.push(input);
        }
    }
    let written = upsert_wa_batches(&ctx.db, batch);
    if written > 0 {
        ctx.ingested_count.fetch_add(written, Ordering::Relaxed);
        eprintln!("[omafind] Synced {written} live WhatsApp message(s).");
        ctx.activity.notify_waiters();
        ctx.emit_change("whatsapp_message");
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
    let (archive_updates, label_updates, batch) = {
        let cache_guard = ctx.names.read().ok();
        let empty_cache = WaNameCache::default();
        let names_ref = cache_guard.as_deref().unwrap_or(&empty_cache);

        let mut archives: Vec<(String, bool)> = Vec::new();
        let mut labels: Vec<(String, String)> = Vec::new();
        let mut msgs: Vec<MessageInput> = Vec::new();

        for c in &conversations {
            if let Some(arch) = c.archived {
                for cand in names_ref.all_full_jids(&c.id) {
                    archives.push((format!("wa:{cand}"), arch));
                }
            }
            let label_opt = c
                .name
                .as_deref()
                .or(c.display_name.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    names_ref
                        .chat_name(&c.id)
                        .or_else(|| names_ref.sender_name(&c.id, c.pn_jid.as_deref()))
                });
            if let Some(label) = label_opt {
                labels.push((format!("wa:{}", c.id), label));
            }
            for hs_msg in &c.messages {
                if let Some(web_msg) = hs_msg.message.as_option() {
                    if let Some(input) =
                        build_wa_history_message_input(c, web_msg, &ctx.cfg, cutoff, names_ref)
                    {
                        msgs.push(input);
                    }
                }
            }
        }
        (archives, labels, msgs)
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
