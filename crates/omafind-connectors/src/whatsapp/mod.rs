//! Opt-in read-only WhatsApp Multi-Device connector.

#[cfg(feature = "whatsapp")]
mod backfill;
#[cfg(feature = "whatsapp")]
mod cache;
#[cfg(feature = "whatsapp")]
mod events;
#[cfg(feature = "whatsapp")]
mod extract;
#[cfg(feature = "whatsapp")]
mod listener;
#[cfg(feature = "whatsapp")]
mod pairing;
#[cfg(feature = "whatsapp")]
mod store;

pub use crate::ChangeCallback as WaChangeCallback;
#[cfg(feature = "whatsapp")]
pub use listener::run_whatsapp_listener;
#[cfg(feature = "whatsapp")]
pub use pairing::pair_whatsapp_interactive;

#[cfg(not(feature = "whatsapp"))]
pub async fn pair_whatsapp_interactive(
    _wa_db_path: &std::path::Path,
    _phone_number: Option<String>,
    _db: Option<std::sync::Arc<std::sync::Mutex<omafind_core::db::IndexDb>>>,
    _cfg: &omafind_core::config::WhatsAppConnectorConfig,
) -> Result<usize, String> {
    Err("WhatsApp connector was not compiled in (rebuild with `--features whatsapp`).".into())
}

#[cfg(not(feature = "whatsapp"))]
pub async fn run_whatsapp_listener(
    _cfg: omafind_core::config::WhatsAppConnectorConfig,
    _vault: omafind_core::vault::SecretVault,
    _wa_db_path: std::path::PathBuf,
    _db: std::sync::Arc<std::sync::Mutex<omafind_core::db::IndexDb>>,
    _shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    _on_change: Option<WaChangeCallback>,
) {
}

#[cfg(all(test, feature = "whatsapp"))]
mod tests {
    use super::cache::WaNameCache;
    use super::extract::{
        build_wa_history_message_input, build_wa_message_input, extract_wa_content,
        sync_cutoff_unix,
    };
    use omafind_core::config::WhatsAppConnectorConfig;
    use omafind_core::policy::Sensitivity;
    use omafind_core::util::unix_secs;
    use whatsapp_rust::prelude::*;
    use whatsapp_rust::waproto::{buffa, whatsapp as wa};

    #[test]
    fn maps_whatsapp_text_and_respects_exclusions() {
        let msg = wa::Message::text(
            "Meeting shifted to 4 PM https://example.com Bearing Bearer supersecret999",
        );
        let mut info = MessageInfo {
            id: "msg-123".into(),
            push_name: "Alex".into(),
            ..Default::default()
        };
        info.source.chat = "15551234567@s.whatsapp.net".parse().unwrap();
        info.source.sender = "15551234567@s.whatsapp.net".parse().unwrap();

        let cfg = WhatsAppConnectorConfig::default();
        let mapped = build_wa_message_input(&msg, &info, &cfg).unwrap();
        assert_eq!(mapped.connector, "whatsapp");
        assert_eq!(mapped.sensitivity, Sensitivity::PrivateLocal);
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

    #[test]
    fn wa_name_cache_propagates_archive_and_names_across_lid_pn_aliases() {
        let mut cache = WaNameCache::default();
        let lid = "100000099887766@lid";
        let pn = "15551234567@s.whatsapp.net";
        cache.record_alias(lid, pn);
        cache.record_chat(pn, "Alex Mercer");
        cache.record_archived(pn, true);

        assert_eq!(cache.chat_name(lid).as_deref(), Some("Alex Mercer"));
        assert!(cache.is_archived(lid));
        assert!(cache.is_archived(pn));
        let jids = cache.all_full_jids(pn);
        assert!(jids.contains(&lid.to_string()));
        assert!(jids.contains(&pn.to_string()));
    }
}
