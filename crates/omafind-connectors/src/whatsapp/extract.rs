//! WhatsApp protobuf message extraction, label formatting, exclusion rules, and `MessageInput` mapping.

use super::cache::{short_jid, WaNameCache};
use omafind_core::config::WhatsAppConnectorConfig;
use omafind_core::db::MessageInput;
use omafind_core::redact::redact_secrets;
use omafind_core::util::unix_secs;
use whatsapp_rust::prelude::*;
use whatsapp_rust::wacore_binary::JidExt;
use whatsapp_rust::waproto::whatsapp as wa;

const WA_MAX_QUOTED_CHARS: usize = 100;

pub(crate) fn is_ignored_wa_jid(jid: &str) -> bool {
    jid == "status@broadcast" || jid.ends_with("@newsletter") || jid.ends_with("@broadcast")
}

pub(crate) fn is_excluded_chat(
    cfg: &WhatsAppConnectorConfig,
    chat_jid: &str,
    chat_name: Option<&str>,
    push_name: &str,
) -> bool {
    cfg.exclude_chats.iter().any(|ex| {
        let e = ex.trim();
        !e.is_empty()
            && (chat_jid.contains(e)
                || chat_name.is_some_and(|n| {
                    n.eq_ignore_ascii_case(e)
                        || n.to_ascii_lowercase().contains(&e.to_ascii_lowercase())
                })
                || (!push_name.is_empty() && push_name.eq_ignore_ascii_case(e)))
    })
}

pub(crate) fn sync_cutoff_unix(sync_days: u32) -> i64 {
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
    let prefix: String = compact
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    format!("{prefix}…")
}

/// Extracts searchable text, quoted snippets, media descriptors, and attachment filenames cleanly.
pub(crate) fn extract_wa_content(msg: &wa::Message) -> (Option<String>, Vec<String>) {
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

    let chat_label = if let Some(name) = resolved_chat_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        name.to_string()
    } else if is_group {
        format!("group:{}", short_jid(chat_jid))
    } else if !is_from_me {
        resolved_sender_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| (!push_name.is_empty()).then_some(push_name))
            .map(str::to_string)
            .unwrap_or_else(|| short_jid(chat_jid))
    } else {
        resolved_sender_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| short_jid(chat_jid))
    };

    (sender_label, chat_label)
}

#[cfg(test)]
pub(crate) fn build_wa_message_input(
    msg: &wa::Message,
    info: &MessageInfo,
    cfg: &WhatsAppConnectorConfig,
) -> Option<MessageInput> {
    build_wa_message_input_resolved(msg, info, cfg, None, None, false)
}

pub(crate) fn build_wa_message_input_resolved(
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

pub(crate) fn build_wa_history_message_input(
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
        .map(str::to_string)
        .or_else(|| names.chat_name(chat_jid));

    let push_name = web_msg.push_name.as_deref().map(str::trim).unwrap_or("");
    if is_excluded_chat(cfg, chat_jid, conv_name.as_deref(), push_name) {
        return None;
    }

    let resolved_sender = if is_from_me {
        conv_name
            .clone()
            .or_else(|| names.sender_name(chat_jid, conv.pn_jid.as_deref()))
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
        archived: conv
            .archived
            .unwrap_or_else(|| names.is_archived(chat_jid)),
    })
}
