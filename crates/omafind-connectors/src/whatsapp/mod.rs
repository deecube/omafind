use diesel::connection::SimpleConnection;
use omafind_core::config::{ensure_secure_dir, ensure_secure_file, WhatsAppConnectorConfig};
use omafind_core::db::{
    migrate_sqlite_to_sqlcipher_if_plaintext, sqlcipher_key_pragma, unix_secs, IndexDb, MessageInput,
};
use omafind_core::redact::redact_secrets;
use omafind_core::vault::SecretVault;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use whatsapp_rust::pair_code::PairCodeOptions;
use whatsapp_rust::prelude::*;
use whatsapp_rust::store::SqliteStoreConfig;
use whatsapp_rust::wacore::store::device::default_history_sync_config;
use whatsapp_rust::wacore::store::DevicePropsOverride;
use whatsapp_rust::wacore::types::events::{Event, EventKind};
use whatsapp_rust::wacore_binary::JidExt;
use whatsapp_rust::waproto::whatsapp as wa;
use whatsapp_rust::Jid;

const WA_UPSERT_BATCH_SIZE: usize = 200;
const WA_MAX_QUOTED_CHARS: usize = 100;

#[derive(Default)]
struct WaNameCache {
    chat_names: HashMap<String, String>,
    push_names: HashMap<String, String>,
    archived_chats: HashMap<String, bool>,
}

impl WaNameCache {
    fn record_archived(&mut self, jid: &str, archived: bool) {
        if jid.is_empty() {
            return;
        }
        self.archived_chats.insert(jid.to_string(), archived);
        let short = short_jid(jid);
        if !short.is_empty() && !jid.ends_with("@g.us") {
            self.archived_chats.insert(short, archived);
        }
    }

    fn is_archived(&self, jid: &str) -> bool {
        self.archived_chats
            .get(jid)
            .or_else(|| self.archived_chats.get(&short_jid(jid)))
            .copied()
            .unwrap_or(false)
    }
    fn record_chat(&mut self, jid: &str, name: &str) {
        let trimmed = name.trim();
        if jid.is_empty() || trimmed.is_empty() {
            return;
        }
        self.chat_names.insert(jid.to_string(), trimmed.to_string());
        let short = short_jid(jid);
        if !short.is_empty() && !jid.ends_with("@g.us") {
            self.chat_names.insert(short, trimmed.to_string());
        }
    }

    fn record_push_name(&mut self, jid: &str, name: &str) {
        let trimmed = name.trim();
        if jid.is_empty() || trimmed.is_empty() {
            return;
        }
        self.push_names.insert(jid.to_string(), trimmed.to_string());
        let short = short_jid(jid);
        if !short.is_empty() {
            self.push_names.insert(short, trimmed.to_string());
        }
    }

    fn chat_name(&self, jid: &str) -> Option<String> {
        self.chat_names
            .get(jid)
            .or_else(|| self.chat_names.get(&short_jid(jid)))
            .cloned()
    }

    fn sender_name(&self, jid: &str, alt_jid: Option<&str>) -> Option<String> {
        let try_lookup = |candidate: &str| {
            self.push_names
                .get(candidate)
                .or_else(|| self.push_names.get(&short_jid(candidate)))
                .or_else(|| self.chat_names.get(candidate))
                .or_else(|| self.chat_names.get(&short_jid(candidate)))
                .cloned()
        };
        try_lookup(jid).or_else(|| alt_jid.and_then(try_lookup))
    }

    fn invalidate_chat(&mut self, jid: &str) {
        self.chat_names.remove(jid);
        self.chat_names.remove(&short_jid(jid));
    }
}

struct IngestContext {
    cfg: WhatsAppConnectorConfig,
    db: Arc<Mutex<IndexDb>>,
    names: Arc<RwLock<WaNameCache>>,
    ingested_count: Arc<AtomicUsize>,
    activity: Arc<Notify>,
}

fn short_jid(jid: &str) -> String {
    let bare = jid.split('@').next().unwrap_or(jid);
    bare.split(':').next().unwrap_or(bare).to_string()
}

fn is_ignored_wa_jid(jid: &str) -> bool {
    jid == "status@broadcast" || jid.ends_with("@newsletter") || jid.ends_with("@broadcast")
}

fn is_excluded_chat(
    cfg: &WhatsAppConnectorConfig,
    chat_jid: &str,
    chat_name: Option<&str>,
    push_name: &str,
) -> bool {
    cfg.exclude_chats.iter().any(|ex| {
        let e = ex.trim();
        !e.is_empty()
            && (chat_jid.contains(e)
                || chat_name.is_some_and(|n| n.eq_ignore_ascii_case(e) || n.to_ascii_lowercase().contains(&e.to_ascii_lowercase()))
                || (!push_name.is_empty() && push_name.eq_ignore_ascii_case(e)))
    })
}

fn sync_cutoff_unix(sync_days: u32) -> i64 {
    if sync_days == 0 {
        return 0;
    }
    unix_secs().saturating_sub(i64::from(sync_days) * 86_400)
}

fn truncate_inline(raw: &str, max_chars: usize) -> String {
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        return compact;
    }
    let prefix: String = compact.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{prefix}…")
}

/// Extracts searchable text, quoted snippets, media descriptors, and attachment filenames cleanly.
pub fn extract_wa_content(msg: &wa::Message) -> (Option<String>, Vec<String>) {
    let base = msg.get_base_message();
    let mut attachments = Vec::new();
    if let Some(doc) = base.document_message.as_option() {
        if let Some(name) = doc.file_name.as_deref().filter(|s| !s.is_empty()) {
            attachments.push(name.to_string());
        }
    }

    let mut primary = base
        .text_content()
        .or_else(|| base.get_caption())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if let Some(ext) = base.extended_text_message.as_option() {
        if let Some(quoted) = ext
            .context_info
            .as_option()
            .and_then(|c| c.quoted_message.as_option())
        {
            if let Some(q_text) = quoted
                .text_content()
                .or_else(|| quoted.get_caption())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let quote_line = format!("> {}", truncate_inline(&q_text, WA_MAX_QUOTED_CHARS));
                primary = Some(match primary {
                    Some(t) => format!("{t}\n{quote_line}"),
                    None => quote_line,
                });
            }
        }
    }

    if primary.is_none() {
        primary = extract_non_text_descriptor(base);
    }

    let combined = match (primary, attachments.first()) {
        (Some(t), Some(fname)) => Some(format!("{t}\n[Attachment: {fname}]")),
        (Some(t), None) => Some(t),
        (None, Some(fname)) => Some(format!("[Attachment: {fname}]")),
        (None, None) => None,
    };

    (combined, attachments)
}

fn extract_non_text_descriptor(base: &wa::Message) -> Option<String> {
    if let Some(poll) = base
        .poll_creation_message
        .as_option()
        .or_else(|| base.poll_creation_message_v2.as_option())
        .or_else(|| base.poll_creation_message_v3.as_option())
    {
        if let Some(title) = poll.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return Some(format!("[Poll: {title}]"));
        }
        return Some("[Poll]".into());
    }
    if let Some(loc) = base.location_message.as_option() {
        let label = loc
            .name
            .as_deref()
            .or(loc.address.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return Some(match (label, loc.degrees_latitude, loc.degrees_longitude) {
            (Some(l), Some(lat), Some(lon)) => format!("[Location: {l} ({lat:.4}, {lon:.4})]"),
            (Some(l), _, _) => format!("[Location: {l}]"),
            (None, Some(lat), Some(lon)) => format!("[Location: {lat:.4}, {lon:.4}]"),
            _ => "[Location]".into(),
        });
    }
    if let Some(live) = base.live_location_message.as_option() {
        let cap = live
            .caption
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return Some(match cap {
            Some(c) => format!("[Live Location: {c}]"),
            None => "[Live Location]".into(),
        });
    }
    if let Some(contact) = base.contact_message.as_option() {
        if let Some(name) = contact
            .display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("[Contact: {name}]"));
        }
        return Some("[Contact]".into());
    }
    if let Some(arr) = base.contacts_array_message.as_option() {
        if let Some(name) = arr
            .display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("[Contacts: {name} (+{})]", arr.contacts.len()));
        }
        return Some(format!("[Contacts: {}]", arr.contacts.len()));
    }
    if let Some(audio) = base.audio_message.as_option() {
        return Some(if audio.ptt == Some(true) {
            "[Voice message]".into()
        } else {
            "[Audio]".into()
        });
    }
    if base.image_message.is_set() {
        return Some("[Image]".into());
    }
    if base.video_message.is_set() || base.ptv_message.is_set() {
        return Some("[Video]".into());
    }
    None
}

fn format_sender_and_chat_labels(
    is_from_me: bool,
    is_group: bool,
    chat_jid: &str,
    sender_jid: &str,
    push_name: &str,
    resolved_chat_name: Option<&str>,
    resolved_sender_name: Option<&str>,
) -> (String, String) {
    let sender_label = if is_from_me {
        "Me".to_string()
    } else {
        let best_name = resolved_sender_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| (!push_name.is_empty()).then_some(push_name));
        match best_name {
            Some(name) => format!("{name} ({})", short_jid(sender_jid)),
            None => short_jid(sender_jid),
        }
    };

    let chat_label = if let Some(name) = resolved_chat_name.map(str::trim).filter(|s| !s.is_empty()) {
        name.to_string()
    } else if is_group {
        format!("group:{}", short_jid(chat_jid))
    } else if !is_from_me {
        resolved_sender_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| (!push_name.is_empty()).then_some(push_name))
            .map(|s| s.to_string())
            .unwrap_or_else(|| short_jid(chat_jid))
    } else {
        resolved_sender_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| short_jid(chat_jid))
    };

    (sender_label, chat_label)
}

pub fn build_wa_message_input(
    msg: &wa::Message,
    info: &MessageInfo,
    cfg: &WhatsAppConnectorConfig,
) -> Option<MessageInput> {
    build_wa_message_input_resolved(msg, info, cfg, None, None, false)
}

fn build_wa_message_input_resolved(
    msg: &wa::Message,
    info: &MessageInfo,
    cfg: &WhatsAppConnectorConfig,
    resolved_chat_name: Option<&str>,
    resolved_sender_name: Option<&str>,
    archived: bool,
) -> Option<MessageInput> {
    if info.source.chat.is_status_broadcast() || info.source.chat.is_newsletter() {
        return None;
    }

    let chat_jid = info.source.chat.to_string();
    if is_ignored_wa_jid(&chat_jid) {
        return None;
    }
    let sender_jid = info.source.sender.to_string();
    let push_name = info.push_name.trim();

    if is_excluded_chat(cfg, &chat_jid, resolved_chat_name, push_name) {
        return None;
    }

    let (maybe_body, attachments) = extract_wa_content(msg);
    let body = maybe_body?;

    let (sender_label, chat_label) = format_sender_and_chat_labels(
        info.source.is_from_me,
        info.source.is_group,
        &chat_jid,
        &sender_jid,
        push_name,
        resolved_chat_name,
        resolved_sender_name,
    );

    Some(MessageInput {
        id: format!("whatsapp:{chat_jid}:{}", info.id),
        connector: "whatsapp".into(),
        chat_or_folder: chat_label,
        thread_id: format!("wa:{chat_jid}"),
        sender: redact_secrets(&sender_label),
        recipients: vec![chat_jid],
        subject: String::new(),
        sent_at: info.timestamp.timestamp(),
        sensitivity: cfg.sensitivity,
        body_text: redact_secrets(&body),
        attachments,
        archived,
    })
}

fn build_wa_history_message_input(
    conv: &wa::Conversation,
    web_msg: &wa::WebMessageInfo,
    cfg: &WhatsAppConnectorConfig,
    cutoff_unix: i64,
    names: &WaNameCache,
) -> Option<MessageInput> {
    if web_msg.ignore == Some(true) || web_msg.broadcast == Some(true) {
        return None;
    }
    let chat_jid = conv.id.as_str();
    if chat_jid.is_empty() || is_ignored_wa_jid(chat_jid) {
        return None;
    }

    let key = web_msg.key.as_option()?;
    let msg_id = key.id.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
    let msg = web_msg.message.as_option()?;

    let ts = web_msg
        .message_timestamp
        .map(|u| u as i64)
        .or_else(|| conv.last_msg_timestamp.map(|u| u as i64))
        .unwrap_or(0);
    if cutoff_unix > 0 && ts > 0 && ts < cutoff_unix {
        return None;
    }

    let is_from_me = key.from_me.unwrap_or(false);
    let is_group = chat_jid.ends_with("@g.us");
    let sender_jid = if is_from_me {
        "me".to_string()
    } else {
        key.participant
            .as_deref()
            .or(web_msg.participant.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or(chat_jid)
            .to_string()
    };

    let conv_name = conv
        .name
        .as_deref()
        .or(conv.display_name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .or_else(|| names.chat_name(chat_jid));

    let push_name = web_msg.push_name.as_deref().map(str::trim).unwrap_or("");
    if is_excluded_chat(cfg, chat_jid, conv_name.as_deref(), push_name) {
        return None;
    }

    let resolved_sender = if is_from_me {
        conv_name.clone().or_else(|| names.sender_name(chat_jid, conv.pn_jid.as_deref()))
    } else {
        names.sender_name(&sender_jid, None)
    };

    let (maybe_body, attachments) = extract_wa_content(msg);
    let body = maybe_body?;

    let (sender_label, chat_label) = format_sender_and_chat_labels(
        is_from_me,
        is_group,
        chat_jid,
        &sender_jid,
        push_name,
        conv_name.as_deref(),
        resolved_sender.as_deref(),
    );

    Some(MessageInput {
        id: format!("whatsapp:{chat_jid}:{msg_id}"),
        connector: "whatsapp".into(),
        chat_or_folder: chat_label,
        thread_id: format!("wa:{chat_jid}"),
        sender: redact_secrets(&sender_label),
        recipients: vec![chat_jid.to_string()],
        subject: String::new(),
        sent_at: ts,
        sensitivity: cfg.sensitivity,
        body_text: redact_secrets(&body),
        attachments,
        archived: conv.archived.unwrap_or(false),
    })
}

fn upsert_wa_batches(db: &Arc<Mutex<IndexDb>>, items: Vec<MessageInput>) -> usize {
    if items.is_empty() {
        return 0;
    }
    let Ok(mut guard) = db.lock() else {
        return 0;
    };
    let mut written = 0usize;
    for chunk in items.chunks(WA_UPSERT_BATCH_SIZE) {
        if guard.upsert_messages_batch(chunk).is_ok() {
            written += chunk.len();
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
        info.source.recipient_alt.as_ref().map(|j| j.to_string())
    } else {
        info.source.sender_alt.as_ref().map(|j| j.to_string())
    };
    let lookup_jid = if info.source.is_from_me { &chat_jid } else { &sender_jid };
    let sender_name = names
        .read()
        .ok()
        .and_then(|c| c.sender_name(lookup_jid, alt_str.as_deref()));

    (chat_name, sender_name)
}

async fn handle_wa_event(
    event: Arc<Event>,
    client: Arc<Client>,
    ctx: &IngestContext,
    logged_out_flag: Option<&AtomicBool>,
) {
    match &*event {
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
        Event::ContactUpdate(cu) => {
            let best = cu
                .action
                .full_name
                .as_deref()
                .or(cu.action.first_name.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(name) = best {
                if let Ok(mut cache) = ctx.names.write() {
                    cache.record_chat(&cu.jid.to_string(), name);
                    cache.record_push_name(&cu.jid.to_string(), name);
                    if let Some(pn) = cu.action.pn_jid.as_deref() {
                        cache.record_chat(pn, name);
                        cache.record_push_name(pn, name);
                    }
                    if let Some(lid) = cu.action.lid_jid.as_deref() {
                        cache.record_chat(lid, name);
                        cache.record_push_name(lid, name);
                    }
                }
            }
        }
        Event::GroupUpdate(g) => {
            if let Ok(mut cache) = ctx.names.write() {
                cache.invalidate_chat(&g.group_jid.to_string());
            }
        }
        Event::ArchiveUpdate(upd) => {
            let archived = upd.action.archived.unwrap_or(false);
            let jid_str = upd.jid.to_string();
            if let Ok(mut cache) = ctx.names.write() {
                cache.record_archived(&jid_str, archived);
            }
            if let Ok(db) = ctx.db.lock() {
                let _ = db.set_thread_archived(&format!("wa:{jid_str}"), archived);
            }
        }
        Event::Messages(_) => {
            let mut batch = Vec::new();
            for inbound in event.messages() {
                let (chat_name, sender_name) =
                    resolve_chat_and_sender_names(&client, &ctx.names, &inbound.info).await;
                let chat_jid_str = inbound.info.source.chat.to_string();
                let is_archived = ctx
                    .names
                    .read()
                    .ok()
                    .is_some_and(|c| c.is_archived(&chat_jid_str));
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
                            let _ = db.update_whatsapp_chat_label(&chat_jid_str, label);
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
            }
        }
        Event::HistorySync(lazy) => {
            let cutoff = sync_cutoff_unix(ctx.cfg.sync_days);
            let mut stream = lazy.stream();
            let mut conversations = Vec::new();
            let mut conv = wa::Conversation::default();
            while let Ok(true) = stream.next_conversation_into(&mut conv) {
                conversations.push(std::mem::take(&mut conv));
            }
            let remainder = stream.remainder().ok();

            if let Ok(mut cache) = ctx.names.write() {
                if let Some(rem) = remainder.as_ref() {
                    for pn in &rem.pushnames {
                        if let (Some(id), Some(name)) = (pn.id.as_deref(), pn.pushname.as_deref()) {
                            cache.record_push_name(id, name);
                        }
                    }
                }
                for c in &conversations {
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
                        if let Some(pn) = c.pn_jid.as_deref() {
                            cache.record_chat(pn, label);
                        }
                        if let Some(new_jid) = c.new_jid.as_deref() {
                            cache.record_chat(new_jid, label);
                        }
                        if let Some(old_jid) = c.old_jid.as_deref() {
                            cache.record_chat(old_jid, label);
                        }
                    } else if !c.id.ends_with("@g.us") {
                        // Seed 1:1 DM label from any incoming message push_name when chat name is absent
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
                            if let Some(pn) = c.pn_jid.as_deref() {
                                cache.record_chat(pn, name);
                            }
                        }
                    }
                }
            }

            if let Ok(db_guard) = ctx.db.lock() {
                let cache_guard = ctx.names.read().ok();
                for c in &conversations {
                    if let Some(arch) = c.archived {
                        let _ = db_guard.set_thread_archived(&format!("wa:{}", c.id), arch);
                    }
                    let label_opt = c
                        .name
                        .as_deref()
                        .or(c.display_name.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .or_else(|| {
                            cache_guard
                                .as_ref()
                                .and_then(|cg| cg.chat_name(&c.id).or_else(|| cg.sender_name(&c.id, c.pn_jid.as_deref())))
                        });
                    if let Some(label) = label_opt {
                        let _ = db_guard.update_whatsapp_chat_label(&c.id, &label);
                    }
                }
            }

            let cache_guard = ctx.names.read().ok();
            let empty_cache = WaNameCache::default();
            let names_ref = cache_guard.as_deref().unwrap_or(&empty_cache);

            let mut batch = Vec::new();
            for c in &conversations {
                for hs_msg in &c.messages {
                    if let Some(web_msg) = hs_msg.message.as_option() {
                        if let Some(input) =
                            build_wa_history_message_input(c, web_msg, &ctx.cfg, cutoff, names_ref)
                        {
                            batch.push(input);
                        }
                    }
                }
            }
            drop(cache_guard);

            let written = upsert_wa_batches(&ctx.db, batch);
            if written > 0 {
                let total = ctx.ingested_count.fetch_add(written, Ordering::Relaxed) + written;
                eprintln!("[omafind] Indexed {written} WhatsApp history message(s) (session total: {total}).");
                ctx.activity.notify_waiters();
            }
        }
        Event::OfflineSyncCompleted(_) => {
            ctx.activity.notify_waiters();
        }
        _ => {}
    }
}

const INGEST_EVENT_KINDS: &[EventKind] = &[
    EventKind::Messages,
    EventKind::HistorySync,
    EventKind::ArchiveUpdate,
    EventKind::ContactUpdate,
    EventKind::PushNameUpdate,
    EventKind::GroupUpdate,
    EventKind::OfflineSyncCompleted,
    EventKind::LoggedOut,
];

fn full_history_device_props() -> DevicePropsOverride {
    DevicePropsOverride::new()
        .with_platform_type(wa::device_props::PlatformType::UWP)
        .with_require_full_sync(true)
        .with_history_sync_config(wa::device_props::HistorySyncConfig {
            full_sync_days_limit: Some(3650),
            on_demand_ready: Some(true),
            complete_on_demand_ready: Some(true),
            ..default_history_sync_config()
        })
}

async fn open_encrypted_wa_store(wa_db_path: &Path) -> Result<SqliteStore, String> {
    if let Some(parent) = wa_db_path.parent() {
        ensure_secure_dir(parent).map_err(|e| format!("Failed preparing WhatsApp data dir: {e}"))?;
    }
    let key_hex = SecretVault::Keyring.get_or_create_db_key().await?;
    let _ = migrate_sqlite_to_sqlcipher_if_plaintext(wa_db_path, &key_hex)?;
    let key_pragma = sqlcipher_key_pragma(&key_hex)?;
    let store_cfg = SqliteStoreConfig::default().with_connection_init(move |conn| {
        conn.batch_execute(&format!("{key_pragma}\nSELECT count(*) FROM sqlite_master;"))?;
        Ok(())
    });
    let db_str = wa_db_path.to_string_lossy().into_owned();
    let store = SqliteStore::with_config(&db_str, store_cfg)
        .await
        .map_err(|e| format!("Failed initializing encrypted WhatsApp SQLite store: {e}"))?;
    let _ = ensure_secure_file(wa_db_path);
    Ok(store)
}

async fn run_wa_metadata_and_history_backfill(client: Arc<Client>, ctx: Arc<IngestContext>) {
    tokio::time::sleep(Duration::from_secs(4)).await;

    // 1. Resolve all joined/archived group subjects in a single IQ call and update existing rows
    if let Ok(groups) = client.groups().get_participating().await {
        for (jid, meta) in groups {
            let subject = meta.subject.trim();
            if subject.is_empty() {
                continue;
            }
            let jid_str = jid.to_string();
            if let Ok(mut cache) = ctx.names.write() {
                cache.record_chat(&jid_str, subject);
            }
            if let Ok(db) = ctx.db.lock() {
                let _ = db.update_whatsapp_chat_label(&jid_str, subject);
            }
        }
    }

    // 2. When sync_days == 0 (all history), gently page older messages via PDO HistorySyncOnDemand
    if ctx.cfg.sync_days != 0 {
        return;
    }

    for _round in 0..4 {
        let targets = {
            let Ok(db) = ctx.db.lock() else { break };
            db.list_whatsapp_backfill_targets().unwrap_or_default()
        };
        let mut requested_any = false;

        for (chat_jid, oldest_msg_id, from_me, oldest_sent_at) in targets {
            let done_key = format!("wa_backfill_done:{chat_jid}");
            let already_done = ctx
                .db
                .lock()
                .ok()
                .and_then(|db| db.get_kv(&done_key).ok().flatten())
                .is_some_and(|v| v == "1");
            if already_done {
                continue;
            }

            let chat_name = ctx.names.read().ok().and_then(|c| c.chat_name(&chat_jid));
            if is_excluded_chat(&ctx.cfg, &chat_jid, chat_name.as_deref(), "") {
                continue;
            }
            let Ok(jid) = chat_jid.parse::<Jid>() else {
                continue;
            };
            let before_count = ctx
                .db
                .lock()
                .ok()
                .and_then(|db| db.count_whatsapp_messages_in_chat(&chat_jid).ok())
                .unwrap_or(0);

            if client
                .fetch_message_history(&jid, &oldest_msg_id, from_me, oldest_sent_at * 1000, 50)
                .await
                .is_ok()
            {
                requested_any = true;
                tokio::time::sleep(Duration::from_secs(3)).await;
                let after_count = ctx
                    .db
                    .lock()
                    .ok()
                    .and_then(|db| db.count_whatsapp_messages_in_chat(&chat_jid).ok())
                    .unwrap_or(before_count);
                if after_count <= before_count {
                    if let Ok(db) = ctx.db.lock() {
                        let _ = db.set_kv(&done_key, "1");
                    }
                }
            } else {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }

        if !requested_any {
            break;
        }
    }
}

pub async fn pair_whatsapp_interactive(
    wa_db_path: &Path,
    phone_number: Option<String>,
    db: Option<Arc<Mutex<IndexDb>>>,
    cfg: &WhatsAppConnectorConfig,
) -> Result<usize, String> {
    let store = open_encrypted_wa_store(wa_db_path).await?;

    let connected = Arc::new(Notify::new());
    let connected_sig = Arc::clone(&connected);
    let activity = Arc::new(Notify::new());
    let ingested_count = Arc::new(AtomicUsize::new(0));

    let ctx_opt = db.map(|db_arc| {
        Arc::new(IngestContext {
            cfg: cfg.clone(),
            db: db_arc,
            names: Arc::new(RwLock::new(WaNameCache::default())),
            ingested_count: Arc::clone(&ingested_count),
            activity: Arc::clone(&activity),
        })
    });

    let mut builder = Bot::builder()
        .with_backend(store)
        .with_device_props(full_history_device_props())
        .on_qr_code(|code, timeout| async move {
            println!(
                "\nScan this QR code in WhatsApp -> Linked Devices -> Link a Device (valid {}s):\n",
                timeout.as_secs()
            );
            if let Err(err) = qr2term::print_qr(&code) {
                println!("QR payload: {code}\n(QR render fallback: {err})");
            }
        })
        .on_pair_code(|code, timeout| async move {
            println!(
                "\nWhatsApp Pair Code (valid {}s): >>> {code} <<<\nEnter in WhatsApp -> Linked Devices -> Link with phone number.\n",
                timeout.as_secs()
            );
        })
        .on_connected(move |_client| {
            let sig = Arc::clone(&connected_sig);
            async move {
                sig.notify_waiters();
            }
        });

    if let Some(ctx) = ctx_opt.as_ref().map(Arc::clone) {
        builder = builder.on_event_for(INGEST_EVENT_KINDS, move |event, client| {
            let ctx_c = Arc::clone(&ctx);
            async move {
                handle_wa_event(event, client, &ctx_c, None).await;
            }
        });
    }

    if let Some(phone) = phone_number.filter(|p| !p.trim().is_empty()) {
        builder = builder.with_pair_code(PairCodeOptions {
            phone_number: phone.trim().to_string(),
            ..Default::default()
        });
    }

    let bot = builder
        .build()
        .await
        .map_err(|e| format!("Failed starting WhatsApp pairing client: {e}"))?;

    let mut handle = bot.spawn();
    let res = tokio::select! {
        _ = connected.notified() => {
            if ctx_opt.is_some() {
                println!("\n[omafind] WhatsApp device linked! Collecting initial chat history batch...");
                // Hold until 4s of sync quiet (capped at 20s) so InitialBootstrap HistorySync is captured before shutdown.
                let max_deadline = tokio::time::Instant::now() + Duration::from_secs(20);
                let mut idle_wait = Duration::from_secs(6);
                loop {
                    tokio::select! {
                        _ = activity.notified() => {
                            idle_wait = Duration::from_secs(4);
                        }
                        _ = tokio::time::sleep(idle_wait) => break,
                        _ = tokio::time::sleep_until(max_deadline) => break,
                        _ = &mut handle => break,
                    }
                    if tokio::time::Instant::now() >= max_deadline {
                        break;
                    }
                }
            } else {
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
            Ok(ingested_count.load(Ordering::Relaxed))
        }
        _ = tokio::time::sleep(Duration::from_secs(120)) => {
            Err("Timed out after 120s waiting for WhatsApp QR/pair-code link.".to_string())
        }
        _ = &mut handle => {
            Err("WhatsApp pairing client exited unexpectedly.".to_string())
        }
    };

    handle.shutdown().await;
    let _ = ensure_secure_file(wa_db_path);
    res
}

/// Runs a passive read-only WhatsApp Multi-Device listener inside `omafind-d`,
/// indexing HistorySync backfills, contact/group subjects, and live/offline messages.
pub async fn run_whatsapp_listener(
    cfg: WhatsAppConnectorConfig,
    wa_db_path: PathBuf,
    db: Arc<Mutex<IndexDb>>,
    mut shutdown_rx: oneshot::Receiver<()>,
) {
    if !cfg.enabled || !wa_db_path.exists() {
        return;
    }

    let ctx = Arc::new(IngestContext {
        cfg,
        db,
        names: Arc::new(RwLock::new(WaNameCache::default())),
        ingested_count: Arc::new(AtomicUsize::new(0)),
        activity: Arc::new(Notify::new()),
    });
    let mut backoff_secs = 5u64;

    loop {
        let store = match open_encrypted_wa_store(&wa_db_path).await {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[omafind-d] {err}");
                return;
            }
        };

        let logged_out = Arc::new(AtomicBool::new(false));
        let logged_out_c = Arc::clone(&logged_out);
        let ctx_c = Arc::clone(&ctx);
        let ctx_backfill = Arc::clone(&ctx);
        let backfill_started = Arc::new(AtomicBool::new(false));
        let backfill_started_c = Arc::clone(&backfill_started);

        let bot_res = Bot::builder()
            .with_backend(store)
            .with_device_props(full_history_device_props())
            .on_connected(move |client| {
                let ctx_b = Arc::clone(&ctx_backfill);
                let started = Arc::clone(&backfill_started_c);
                async move {
                    if !started.swap(true, Ordering::SeqCst) {
                        tokio::spawn(run_wa_metadata_and_history_backfill(client, ctx_b));
                    }
                }
            })
            .on_event_for(INGEST_EVENT_KINDS, move |event, client| {
                let ctx_inner = Arc::clone(&ctx_c);
                let lo_inner = Arc::clone(&logged_out_c);
                async move {
                    handle_wa_event(event, client, &ctx_inner, Some(lo_inner.as_ref())).await;
                }
            })
            .build()
            .await;

        let Ok(bot) = bot_res else {
            eprintln!("[omafind-d] failed building WhatsApp listener");
            return;
        };

        let mut handle = bot.spawn();
        tokio::select! {
            _ = &mut handle => {
                if logged_out.load(Ordering::SeqCst) {
                    return;
                }
                eprintln!("[omafind-d] WhatsApp listener disconnected; reconnecting in {backoff_secs}s...");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    _ = &mut shutdown_rx => return,
                }
                backoff_secs = (backoff_secs * 2).min(60);
            }
            _ = &mut shutdown_rx => {
                handle.shutdown().await;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use whatsapp_rust::waproto::buffa;

    #[test]
    fn maps_whatsapp_text_and_respects_exclusions() {
        let msg = wa::Message::text(
            "Meeting shifted to 4 PM https://example.com Bearing Bearer supersecret999",
        );
        let mut info = MessageInfo::default();
        info.id = "msg-123".into();
        info.push_name = "Alex".into();
        info.source.chat = "15551234567@s.whatsapp.net".parse().unwrap();
        info.source.sender = "15551234567@s.whatsapp.net".parse().unwrap();

        let cfg = WhatsAppConnectorConfig::default();
        let mapped = build_wa_message_input(&msg, &info, &cfg).unwrap();
        assert_eq!(mapped.connector, "whatsapp");
        assert_eq!(
            mapped.sensitivity,
            omafind_core::config::Sensitivity::PrivateLocal
        );
        assert!(mapped.body_text.contains("[REDACTED]"));
        assert!(!mapped.body_text.contains("supersecret999"));

        let mut excluded_cfg = cfg;
        excluded_cfg.exclude_chats = vec!["Alex".into()];
        assert!(build_wa_message_input(&msg, &info, &excluded_cfg).is_none());
    }

    #[test]
    fn maps_history_sync_conversation_with_group_name_and_cutoff() {
        let now = unix_secs();
        let conv = wa::Conversation {
            id: "120363001234@g.us".into(),
            name: Some("Engineering Team".into()),
            archived: Some(true),
            ..Default::default()
        };
        let recent = wa::WebMessageInfo {
            key: buffa::MessageField::some(wa::MessageKey {
                remote_jid: Some(conv.id.clone()),
                from_me: Some(false),
                id: Some("HIST_1".into()),
                participant: Some("15559876543@s.whatsapp.net".into()),
            }),
            message: buffa::MessageField::some(wa::Message::text("Deploy window moved to Friday")),
            message_timestamp: Some((now - 3600) as u64),
            push_name: Some("Maya".into()),
            ..Default::default()
        };
        let stale = wa::WebMessageInfo {
            key: buffa::MessageField::some(wa::MessageKey {
                remote_jid: Some(conv.id.clone()),
                from_me: Some(false),
                id: Some("HIST_OLD".into()),
                participant: None,
            }),
            message: buffa::MessageField::some(wa::Message::text("Old archive message")),
            message_timestamp: Some((now - 60 * 86_400) as u64),
            ..Default::default()
        };

        let cfg = WhatsAppConnectorConfig {
            sync_days: 30,
            ..Default::default()
        };
        let cache = WaNameCache::default();
        let cutoff = sync_cutoff_unix(cfg.sync_days);

        let mapped = build_wa_history_message_input(&conv, &recent, &cfg, cutoff, &cache).unwrap();
        assert_eq!(mapped.id, "whatsapp:120363001234@g.us:HIST_1");
        assert_eq!(mapped.chat_or_folder, "Engineering Team");
        assert_eq!(mapped.sender, "Maya (15559876543)");
        assert!(mapped.archived);
        assert!(mapped.body_text.contains("Deploy window moved to Friday"));

        assert!(build_wa_history_message_input(&conv, &stale, &cfg, cutoff, &cache).is_none());

        let excluded = WhatsAppConnectorConfig {
            exclude_chats: vec!["engineering team".into()],
            ..cfg
        };
        assert!(build_wa_history_message_input(&conv, &recent, &excluded, cutoff, &cache).is_none());
    }

    #[test]
    fn extracts_non_text_wa_messages_and_quoted_replies() {
        let poll = wa::Message {
            poll_creation_message: buffa::MessageField::some(wa::message::PollCreationMessage {
                name: Some("Lunch spot?".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (text, _) = extract_wa_content(&poll);
        assert_eq!(text.as_deref(), Some("[Poll: Lunch spot?]"));

        let reply = wa::Message {
            extended_text_message: buffa::MessageField::some(wa::message::ExtendedTextMessage {
                text: Some("Works for me".into()),
                context_info: buffa::MessageField::some(wa::ContextInfo {
                    quoted_message: buffa::MessageField::from_box(Box::new(wa::Message::text(
                        "Meet at 3 PM?",
                    ))),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (reply_text, _) = extract_wa_content(&reply);
        assert_eq!(reply_text.as_deref(), Some("Works for me\n> Meet at 3 PM?"));
    }
}
