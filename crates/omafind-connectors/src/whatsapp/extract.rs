//! WhatsApp protobuf message extraction, label formatting, exclusion rules, and `MessageInput` mapping.

use super::cache::{short_jid, WaNameCache, SELF_CHAT_LABEL};
use super::{WaMediaKind, WaMediaRef};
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

/// Unwraps wrapper containers (`device_sent`, `ephemeral`, `view_once`, `edited_message`,
/// and `protocol_message.edited_message`) and returns the innermost payload plus the target
/// WhatsApp message ID (using the original `protocol_message.key.id` for in-place message edits).
pub(crate) fn unwrap_wa_message_and_target_id<'a>(
    msg: &'a wa::Message,
    fallback_id: &'a str,
) -> (&'a wa::Message, &'a str) {
    let base = msg.get_base_message();
    if let Some(pm) = base.protocol_message.as_option() {
        if let Some(edited) = pm.edited_message.as_option() {
            let target_id = pm
                .key
                .as_option()
                .and_then(|k| k.id.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback_id);
            return (edited.get_base_message(), target_id);
        }
    }
    (base, fallback_id)
}

fn extract_context_info(base: &wa::Message) -> Option<&wa::ContextInfo> {
    base.extended_text_message
        .as_option()
        .and_then(|ext| ext.context_info.as_option())
        .or_else(|| {
            base.image_message
                .as_option()
                .and_then(|m| m.context_info.as_option())
        })
        .or_else(|| {
            base.document_message
                .as_option()
                .and_then(|m| m.context_info.as_option())
        })
        .or_else(|| {
            base.video_message
                .as_option()
                .and_then(|m| m.context_info.as_option())
        })
        .or_else(|| {
            base.audio_message
                .as_option()
                .and_then(|m| m.context_info.as_option())
        })
}

/// Validates a WhatsApp CDN `direct_path` to prevent SSRF / host-smuggling via
/// `format!("https://{host}{direct_path}...")` (e.g. `.attacker.com/x` or `@attacker.com/x`).
pub(crate) fn is_valid_wa_direct_path(dp: &str) -> bool {
    dp.starts_with('/')
        && !dp.starts_with("//")
        && !dp.contains('\\')
        && !dp.contains('@')
        && !dp.split(['/', '?', '#']).any(|seg| seg == "..")
        && !dp.chars().any(|c| c.is_control() || c.is_whitespace())
}

#[allow(clippy::too_many_arguments)]
fn build_media_ref(
    kind: WaMediaKind,
    direct_path: Option<&str>,
    media_key: Option<&[u8]>,
    file_sha256: Option<&[u8]>,
    file_enc_sha256: Option<&[u8]>,
    file_length: Option<u64>,
    mime_type: Option<&str>,
    file_name: Option<&str>,
) -> Option<WaMediaRef> {
    let dp = direct_path
        .map(str::trim)
        .filter(|s| is_valid_wa_direct_path(s))?;
    let mk = media_key.filter(|b| b.len() == 32)?;
    let sha = file_sha256.filter(|b| b.len() == 32)?;
    let enc_sha = file_enc_sha256.filter(|b| b.len() == 32)?;
    Some(WaMediaRef {
        kind,
        direct_path: dp.to_string(),
        media_key: mk.to_vec(),
        file_sha256: sha.to_vec(),
        file_enc_sha256: enc_sha.to_vec(),
        file_length: file_length.unwrap_or(0),
        mime_type: mime_type
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        file_name: file_name
            .map(str::trim)
            .and_then(|s| std::path::Path::new(s).file_name().and_then(|n| n.to_str()))
            .map(|s| s.chars().filter(|c| !c.is_control()).collect::<String>())
            .filter(|s| !s.is_empty()),
    })
}

/// Extracts an encrypted WhatsApp media download descriptor (`WaMediaRef`) from an image,
/// document, video, audio, or sticker message (unwrapping ephemeral/view-once/device-sent shells).
pub(crate) fn extract_wa_media_ref(msg: &wa::Message) -> Option<WaMediaRef> {
    let base = msg.get_base_message();
    if let Some(img) = base.image_message.as_option() {
        return build_media_ref(
            WaMediaKind::Image,
            img.direct_path.as_deref(),
            img.media_key.as_deref(),
            img.file_sha256.as_deref(),
            img.file_enc_sha256.as_deref(),
            img.file_length,
            img.mimetype.as_deref(),
            None,
        );
    }
    if let Some(doc) = base.document_message.as_option() {
        return build_media_ref(
            WaMediaKind::Document,
            doc.direct_path.as_deref(),
            doc.media_key.as_deref(),
            doc.file_sha256.as_deref(),
            doc.file_enc_sha256.as_deref(),
            doc.file_length,
            doc.mimetype.as_deref(),
            doc.file_name.as_deref().or(doc.title.as_deref()),
        );
    }
    if let Some(vid) = base
        .video_message
        .as_option()
        .or_else(|| base.ptv_message.as_option())
    {
        return build_media_ref(
            WaMediaKind::Video,
            vid.direct_path.as_deref(),
            vid.media_key.as_deref(),
            vid.file_sha256.as_deref(),
            vid.file_enc_sha256.as_deref(),
            vid.file_length,
            vid.mimetype.as_deref(),
            None,
        );
    }
    if let Some(aud) = base.audio_message.as_option() {
        return build_media_ref(
            WaMediaKind::Audio,
            aud.direct_path.as_deref(),
            aud.media_key.as_deref(),
            aud.file_sha256.as_deref(),
            aud.file_enc_sha256.as_deref(),
            aud.file_length,
            aud.mimetype.as_deref(),
            None,
        );
    }
    if let Some(st) = base.sticker_message.as_option() {
        return build_media_ref(
            WaMediaKind::Sticker,
            st.direct_path.as_deref(),
            st.media_key.as_deref(),
            st.file_sha256.as_deref(),
            st.file_enc_sha256.as_deref(),
            st.file_length,
            st.mimetype.as_deref(),
            None,
        );
    }
    None
}

/// Extracts an inline link preview JPEG thumbnail (`ExtendedTextMessage.jpeg_thumbnail`) or
/// encrypted thumbnail descriptor (`thumbnail_direct_path` + `media_key`) when shared URLs carry one.
pub(crate) fn extract_wa_link_thumbnail(
    msg: &wa::Message,
) -> (Option<Vec<u8>>, Option<WaMediaRef>) {
    let base = msg.get_base_message();
    let Some(ext) = base.extended_text_message.as_option() else {
        return (None, None);
    };
    let inline = ext
        .jpeg_thumbnail
        .as_deref()
        .filter(|b| b.len() >= 128 && b.len() <= 1_048_576)
        .map(|b| b.to_vec());
    let media_ref = build_media_ref(
        WaMediaKind::Image,
        ext.thumbnail_direct_path.as_deref(),
        ext.media_key.as_deref(),
        ext.thumbnail_sha256.as_deref(),
        ext.thumbnail_enc_sha256.as_deref(),
        None,
        Some("image/jpeg"),
        None,
    );
    (inline, media_ref)
}

/// Extracts an encrypted `WaMediaRef` from a swipe-replied quoted message, if any.
pub(crate) fn extract_quoted_wa_media_ref(msg: &wa::Message) -> Option<WaMediaRef> {
    let base = msg.get_base_message();
    let quoted = extract_context_info(base)?.quoted_message.as_option()?;
    extract_wa_media_ref(quoted)
}

/// Extracts the raw unquoted primary text, optional quoted-reply text, and optional quoted
/// WhatsApp stanza ID from a message (ignoring edited-message wrappers so edits never re-fire
/// commands, while preserving swipe-reply context for `/ok` and direct `/agy` reply continuation).
pub(crate) fn extract_raw_primary_text(
    msg: &wa::Message,
) -> Option<(String, Option<String>, Option<String>)> {
    let base = msg.get_base_message();
    // Never treat an in-place message edit (`protocol_message.edited_message`) as a fresh command trigger.
    if base
        .protocol_message
        .as_option()
        .is_some_and(|pm| pm.edited_message.is_set())
    {
        return None;
    }
    let primary = base
        .text_content()
        .or_else(|| base.get_caption())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())?;
    let ctx_info = extract_context_info(base);
    let quoted = ctx_info
        .and_then(|c| c.quoted_message.as_option())
        .and_then(|q| q.text_content().or_else(|| q.get_caption()))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let quoted_stanza_id = ctx_info
        .and_then(|c| c.stanza_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    Some((primary, quoted, quoted_stanza_id))
}

/// Extracts searchable text, quoted snippets, media descriptors, and attachment filenames cleanly.
pub(crate) fn extract_wa_content(msg: &wa::Message) -> (Option<String>, Vec<String>) {
    let (base, _) = unwrap_wa_message_and_target_id(msg, "");
    let mut attachments = Vec::new();
    if let Some(doc) = base.document_message.as_option() {
        if let Some(raw_name) = doc.file_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let base_name = std::path::Path::new(raw_name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(raw_name);
            let clean: String = base_name.chars().filter(|c| !c.is_control()).collect();
            if !clean.is_empty() {
                attachments.push(clean);
            }
        }
    }

    let mut primary = base
        .text_content()
        .or_else(|| base.get_caption())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if let Some(quoted) = extract_context_info(base).and_then(|c| c.quoted_message.as_option()) {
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
    build_wa_message_input_resolved(msg, info, cfg, None, None, None, false)
}

pub(crate) fn build_wa_message_input_resolved(
    msg: &wa::Message,
    info: &MessageInfo,
    cfg: &WhatsAppConnectorConfig,
    canonical_chat_jid: Option<&str>,
    resolved_chat_name: Option<&str>,
    resolved_sender_name: Option<&str>,
    archived: bool,
) -> Option<MessageInput> {
    if info.source.chat.is_status_broadcast() || info.source.chat.is_newsletter() {
        return None;
    }

    let raw_chat_jid = info.source.chat.to_string();
    let chat_jid = canonical_chat_jid
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&raw_chat_jid)
        .to_string();
    if is_ignored_wa_jid(&chat_jid) {
        return None;
    }
    let sender_jid = info.source.sender.to_string();
    let push_name = info.push_name.trim();

    if is_excluded_chat(cfg, &chat_jid, resolved_chat_name, push_name) {
        return None;
    }

    let (effective_msg, target_id) = unwrap_wa_message_and_target_id(msg, &info.id);
    let (maybe_body, attachments) = extract_wa_content(effective_msg);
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
        id: format!("whatsapp:{chat_jid}:{target_id}"),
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
    let raw_chat_jid = conv.id.as_str();
    if raw_chat_jid.is_empty() || is_ignored_wa_jid(raw_chat_jid) {
        return None;
    }
    let canonical = names.canonical_jid(raw_chat_jid);
    let chat_jid = canonical.as_str();

    let key = web_msg.key.as_option()?;
    let msg_id = key.id.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
    let msg = web_msg.message.as_option()?;

    let now_cap = omafind_core::util::unix_secs().saturating_add(86_400);
    let normalize_ts = |raw: u64| -> i64 {
        let secs = if raw > 10_000_000_000 { raw / 1000 } else { raw };
        i64::try_from(secs).unwrap_or(now_cap).min(now_cap)
    };
    let ts = web_msg
        .message_timestamp
        .map(normalize_ts)
        .or_else(|| conv.last_msg_timestamp.map(normalize_ts))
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

    let conv_name = if names.is_self_chat(chat_jid) || names.is_self_chat(raw_chat_jid) {
        Some(SELF_CHAT_LABEL.to_string())
    } else {
        conv.name
            .as_deref()
            .or(conv.display_name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| names.chat_name(chat_jid))
    };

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

    let (effective_msg, target_id) = unwrap_wa_message_and_target_id(msg, msg_id);
    let (maybe_body, attachments) = extract_wa_content(effective_msg);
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
        id: format!("whatsapp:{chat_jid}:{target_id}"),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_path_validator_blocks_ssrf_host_tricks() {
        assert!(is_valid_wa_direct_path(
            "/v/t62.7118-24/12345_n.enc?ccb=11-4&oh=01_AbCd&oe=66000000"
        ));
        for bad in [
            "",
            ".evil.com/x",
            "@evil.com/x",
            "//evil.com/x",
            "/v/../etc/passwd",
            "/v/a\\b",
            "/v/a\r\nHost: evil.com",
            "https://mmg.whatsapp.net/v/1",
        ] {
            assert!(
                !is_valid_wa_direct_path(bad),
                "must reject unsafe direct_path: {bad:?}"
            );
        }
    }
}
