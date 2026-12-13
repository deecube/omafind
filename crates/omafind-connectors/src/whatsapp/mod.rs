//! Opt-in WhatsApp Multi-Device connector (indexing + confirmed outbound sending).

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

/// Prefix used on all outbound WhatsApp Command Centre replies so daemon responses are visually
/// distinct in `Me (Self)` and can never re-trigger slash-command parsing.
pub const DAEMON_REPLY_PREFIX: &str = "◆ omafind";

/// Matches outbound daemon bubbles formatted either plainly (`◆ omafind …`) or with native
/// WhatsApp bold (`*◆ omafind* …`).
pub fn starts_with_daemon_prefix(text: &str) -> bool {
    text.trim_start()
        .trim_start_matches('*')
        .starts_with(DAEMON_REPLY_PREFIX)
}

/// Identifies WhatsApp `Me (Self)` Command Centre control-plane traffic (outbound `◆ omafind`
/// daemon replies, inbound `/...` slash commands, natural `implement protocol ...` triggers,
/// and swipe-replies quoting a `◆ omafind` bubble) so RPC traffic never pollutes personal notes.
pub fn is_command_centre_self_traffic(body_text: &str, sent_by_daemon: bool) -> bool {
    if sent_by_daemon || starts_with_daemon_prefix(body_text) {
        return true;
    }
    let trimmed = body_text.trim_start();
    if trimmed.starts_with('/') && !trimmed.starts_with("//") {
        return true;
    }
    if omafind_core::protocols::is_natural_protocol_trigger(trimmed) {
        return true;
    }
    body_text.lines().any(|line| {
        line.trim_start()
            .strip_prefix('>')
            .is_some_and(starts_with_daemon_prefix)
    })
}

/// One queued self-chat media drop stored in encrypted SQLCipher `kv_state` (`wa_media_tray`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WaTrayMediaItem {
    pub msg_id: String,
    pub sent_at: i64,
    #[serde(default)]
    pub consumed: bool,
    pub media: WaMediaRef,
}

pub const WA_MEDIA_TRAY_KV_KEY: &str = "wa_media_tray";

/// Kind of encrypted WhatsApp media attachment carried on a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WaMediaKind {
    Image,
    Document,
    Video,
    Audio,
    Sticker,
}

impl WaMediaKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Document => "document",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Sticker => "sticker",
        }
    }

    pub fn default_ext(self) -> &'static str {
        match self {
            Self::Image => "jpg",
            Self::Document => "bin",
            Self::Video => "mp4",
            Self::Audio => "ogg",
            Self::Sticker => "webp",
        }
    }
}

/// Encrypted WhatsApp media descriptor used to download & decrypt attachments on demand.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WaMediaRef {
    pub kind: WaMediaKind,
    pub direct_path: String,
    pub media_key: Vec<u8>,
    pub file_sha256: Vec<u8>,
    pub file_enc_sha256: Vec<u8>,
    pub file_length: u64,
    pub mime_type: Option<String>,
    pub file_name: Option<String>,
}

impl WaMediaRef {
    /// Returns `true` when this descriptor resolves to a visual image (`Image`, `Sticker`, or
    /// `image/*` document attachment) suitable for inline caching and terminal rendering.
    pub fn is_previewable_image(&self) -> bool {
        matches!(self.kind, WaMediaKind::Image | WaMediaKind::Sticker)
            || (self.kind == WaMediaKind::Document
                && self
                    .mime_type
                    .as_deref()
                    .is_some_and(|m| m.trim().to_ascii_lowercase().starts_with("image/")))
    }
}

/// Hard safety cap on downloaded WhatsApp attachments (100 MiB).
pub const MAX_WA_MEDIA_DOWNLOAD_BYTES: u64 = 100 * 1024 * 1024;

/// Cryptographically verified live slash-command envelope arriving in the user's own `Me (Self)` chat.
#[derive(Debug, Clone)]
pub struct SelfCommandEnvelope {
    pub message_id: String,
    pub self_chat_jid: String,
    pub text: String,
    pub quoted_text: Option<String>,
    pub quoted_stanza_id: Option<String>,
    pub media: Option<WaMediaRef>,
    pub quoted_media: Option<WaMediaRef>,
    pub sent_at: i64,
}

pub type SelfCommandCallback = std::sync::Arc<dyn Fn(SelfCommandEnvelope) + Send + Sync>;

pub struct WhatsAppListenerOptions {
    pub cfg: omafind_core::config::WhatsAppConnectorConfig,
    pub vault: omafind_core::vault::SecretVault,
    pub wa_db_path: std::path::PathBuf,
    pub db: std::sync::Arc<std::sync::Mutex<omafind_core::db::IndexDb>>,
    pub wa_sender: WaSender,
    pub shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    pub on_change: Option<WaChangeCallback>,
    pub on_self_command: Option<SelfCommandCallback>,
    pub health: Option<crate::ConnectorHealthSlot>,
}

const SENT_ID_RING_CAP: usize = 512;

/// Shared, thread-safe handle to the active `whatsapp-rust` client inside `omafind-d`.
/// Populated automatically when the Multi-Device WebSocket connects and cleared on disconnect.
#[derive(Clone, Default)]
pub struct WaSender {
    #[cfg(feature = "whatsapp")]
    inner: std::sync::Arc<tokio::sync::RwLock<Option<std::sync::Arc<whatsapp_rust::Client>>>>,
    sent_ids: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
}

impl WaSender {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "whatsapp")]
    pub(crate) async fn set_client(&self, client: Option<std::sync::Arc<whatsapp_rust::Client>>) {
        let mut guard = self.inner.write().await;
        *guard = client;
    }

    pub async fn is_connected(&self) -> bool {
        #[cfg(feature = "whatsapp")]
        {
            self.inner.read().await.is_some()
        }
        #[cfg(not(feature = "whatsapp"))]
        {
            false
        }
    }

    pub fn record_sent_id(&self, msg_id: &str) {
        let trimmed = msg_id.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.sent_ids.lock() {
            if guard.iter().any(|existing| existing == trimmed) {
                return;
            }
            if guard.len() >= SENT_ID_RING_CAP {
                guard.pop_front();
            }
            guard.push_back(trimmed.to_string());
        }
    }

    pub fn was_sent_by_daemon(&self, msg_id: &str) -> bool {
        let trimmed = msg_id.trim();
        !trimmed.is_empty()
            && self
                .sent_ids
                .lock()
                .ok()
                .is_some_and(|g| g.iter().any(|x| x == trimmed))
    }

    /// Dispatches a plain-text WhatsApp message to `raw_jid` (e.g. `12345@s.whatsapp.net`,
    /// `12345@lid`, or `120363...@g.us`, with optional `wa:` prefix stripped) and returns
    /// the WhatsApp server message ID.
    pub async fn send_text(&self, raw_jid: &str, body: &str) -> Result<String, String> {
        let trimmed_body = body.trim();
        if trimmed_body.is_empty() {
            return Err("WhatsApp message body cannot be empty.".into());
        }
        #[cfg(feature = "whatsapp")]
        {
            use whatsapp_rust::prelude::MessageBuilderExt;
            use whatsapp_rust::waproto::whatsapp as wa;
            let client = self
                .inner
                .read()
                .await
                .clone()
                .ok_or_else(|| {
                    "WhatsApp session is not currently connected in omafind-d.".to_string()
                })?;
            let clean_jid = raw_jid.trim().strip_prefix("wa:").unwrap_or(raw_jid.trim());
            let jid: whatsapp_rust::wacore_binary::Jid = clean_jid
                .parse()
                .map_err(|e| format!("Invalid WhatsApp recipient JID '{clean_jid}': {e}"))?;
            let res = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                client.send_message(&jid, wa::Message::text(trimmed_body)),
            )
            .await
            .map_err(|_| "Timed out waiting for WhatsApp server send acknowledgement.".to_string())?
            .map_err(|e| format!("WhatsApp send failed: {e}"))?;
            self.record_sent_id(&res.message_id);
            Ok(res.message_id)
        }
        #[cfg(not(feature = "whatsapp"))]
        {
            let _ = raw_jid;
            Err("WhatsApp connector was not compiled in (rebuild with `--features whatsapp`).".into())
        }
    }

    /// Downloads and decrypts an encrypted WhatsApp media attachment using `whatsapp-rust`'s
    /// verified AES-CBC + HMAC-SHA256 media pipeline, bounded by `MAX_WA_MEDIA_DOWNLOAD_BYTES`.
    pub async fn download_media(&self, media: &WaMediaRef) -> Result<Vec<u8>, String> {
        let dp = media.direct_path.trim();
        if !dp.starts_with('/')
            || dp.starts_with("//")
            || dp.contains('\\')
            || dp.contains('@')
            || dp.chars().any(|c| c.is_control() || c.is_whitespace())
        {
            return Err("Rejected malformed WhatsApp media direct_path.".into());
        }
        if media.media_key.len() != 32
            || media.file_sha256.len() != 32
            || media.file_enc_sha256.len() != 32
        {
            return Err("WhatsApp media descriptor has invalid cryptographic key/hash length.".into());
        }
        if media.file_length > MAX_WA_MEDIA_DOWNLOAD_BYTES {
            return Err(format!(
                "Attachment exceeds the {} MB safety limit.",
                MAX_WA_MEDIA_DOWNLOAD_BYTES / (1024 * 1024)
            ));
        }
        #[cfg(feature = "whatsapp")]
        {
            use whatsapp_rust::download::DownloadParams;
            use whatsapp_rust::wacore::download::MediaType;
            let client = self
                .inner
                .read()
                .await
                .clone()
                .ok_or_else(|| {
                    "WhatsApp session is not currently connected in omafind-d.".to_string()
                })?;
            let media_type = match media.kind {
                WaMediaKind::Image => MediaType::Image,
                WaMediaKind::Document => MediaType::Document,
                WaMediaKind::Video => MediaType::Video,
                WaMediaKind::Audio => MediaType::Audio,
                WaMediaKind::Sticker => MediaType::Sticker,
            };
            let params = DownloadParams::encrypted(
                &media.direct_path,
                &media.media_key,
                &media.file_sha256,
                &media.file_enc_sha256,
                media.file_length,
                media_type,
            );
            let bytes = tokio::time::timeout(
                std::time::Duration::from_secs(90),
                client.download_from_params(&params),
            )
            .await
            .map_err(|_| "Timed out downloading encrypted WhatsApp media (90s).".to_string())?
            .map_err(|e| format!("WhatsApp media download/decryption failed: {e}"))?;
            if bytes.len() as u64 > MAX_WA_MEDIA_DOWNLOAD_BYTES {
                return Err(format!(
                    "Downloaded attachment exceeds the {} MB safety limit.",
                    MAX_WA_MEDIA_DOWNLOAD_BYTES / (1024 * 1024)
                ));
            }
            Ok(bytes)
        }
        #[cfg(not(feature = "whatsapp"))]
        {
            let _ = media;
            Err("WhatsApp connector was not compiled in (rebuild with `--features whatsapp`).".into())
        }
    }

    /// Requests the user's primary phone (`PLACEHOLDER_MESSAGE_RESEND`) to resend an exact
    /// historical message so missing encrypted `WaMediaRef` descriptors can be recovered on demand.
    pub async fn request_message_resend(
        &self,
        raw_chat_jid: &str,
        msg_id: &str,
        from_me: bool,
        raw_sender_jid: Option<&str>,
    ) -> Result<(), String> {
        #[cfg(feature = "whatsapp")]
        {
            use whatsapp_rust::types::message::{MessageInfo, MessageSource};
            use whatsapp_rust::wacore_binary::JidExt;
            let client = self
                .inner
                .read()
                .await
                .clone()
                .ok_or_else(|| {
                    "WhatsApp session is not currently connected in omafind-d.".to_string()
                })?;
            let clean_chat = raw_chat_jid
                .trim()
                .strip_prefix("wa:")
                .unwrap_or(raw_chat_jid.trim());
            let chat_jid: whatsapp_rust::wacore_binary::Jid = clean_chat
                .parse()
                .map_err(|e| format!("Invalid WhatsApp chat JID '{clean_chat}': {e}"))?;
            let is_group = chat_jid.is_group();
            let sender_jid: whatsapp_rust::wacore_binary::Jid = match raw_sender_jid {
                Some(s) if !s.trim().is_empty() => {
                    s.trim().parse().unwrap_or_else(|_| chat_jid.clone())
                }
                _ => chat_jid.clone(),
            };
            let info = std::sync::Arc::new(MessageInfo {
                id: msg_id.trim().to_string(),
                source: MessageSource {
                    chat: chat_jid,
                    sender: sender_jid,
                    is_from_me: from_me,
                    is_group,
                    ..Default::default()
                },
                ..Default::default()
            });
            tokio::time::timeout(
                std::time::Duration::from_secs(8),
                client.send_pdo_placeholder_resend_request(&info),
            )
            .await
            .map_err(|_| "Timed out requesting WhatsApp message resend.".to_string())?
            .map_err(|e| format!("WhatsApp message resend failed: {e}"))
        }
        #[cfg(not(feature = "whatsapp"))]
        {
            let _ = (raw_chat_jid, msg_id, from_me, raw_sender_jid);
            Err("WhatsApp connector was not compiled in (rebuild with `--features whatsapp`).".into())
        }
    }
}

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
pub async fn run_whatsapp_listener(opts: WhatsAppListenerOptions) {
    if opts.cfg.enabled {
        if let Some(health) = opts.health {
            health.set_error("daemon built without WhatsApp support");
        }
    }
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

    #[test]
    fn self_chat_identity_unifies_lid_and_pn_and_labels_me_self() {
        let mut cache = WaNameCache::default();
        cache.record_self_jids(
            Some("277068541632594:42@lid"),
            Some("919800000001:42@s.whatsapp.net"),
        );

        assert!(cache.is_self_chat("277068541632594@lid"));
        assert!(cache.is_self_chat("919800000001@s.whatsapp.net"));
        assert_eq!(
            cache.canonical_jid("277068541632594@lid"),
            "919800000001@s.whatsapp.net"
        );
        assert_eq!(
            cache.chat_name("277068541632594@lid").as_deref(),
            Some("Me (Self)")
        );
        // Arbitrary labels must not overwrite the canonical self-chat label.
        cache.record_chat("277068541632594@lid", "277068541632594");
        assert_eq!(
            cache.chat_name("919800000001@s.whatsapp.net").as_deref(),
            Some("Me (Self)")
        );
    }

    #[test]
    fn extracts_protocol_edited_message_with_original_target_id() {
        let edited_proto = wa::Message {
            protocol_message: buffa::MessageField::some(wa::message::ProtocolMessage {
                key: buffa::MessageField::some(wa::MessageKey {
                    id: Some("ORIG_MSG_42".into()),
                    from_me: Some(true),
                    remote_jid: Some("919800000001@s.whatsapp.net".into()),
                    participant: None,
                }),
                edited_message: buffa::MessageField::some(wa::Message::text("Hello world (edited)")),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut info = MessageInfo {
            id: "EDIT_EVENT_99".into(),
            ..Default::default()
        };
        info.source.chat = "919800000001@s.whatsapp.net".parse().unwrap();
        info.source.sender = "919800000001@s.whatsapp.net".parse().unwrap();
        info.source.is_from_me = true;

        let cfg = WhatsAppConnectorConfig::default();
        let mapped = build_wa_message_input(&edited_proto, &info, &cfg).unwrap();
        assert_eq!(mapped.id, "whatsapp:919800000001@s.whatsapp.net:ORIG_MSG_42");
        assert_eq!(mapped.body_text, "Hello world (edited)");

        // Edited messages must NEVER trigger `extract_raw_primary_text` (prevents stealth command edits).
        assert!(super::extract::extract_raw_primary_text(&edited_proto).is_none());

        // Daemon sent-ID echo guard tracks outbound message IDs accurately.
        let sender = super::WaSender::new();
        sender.record_sent_id("OUT_MSG_1");
        assert!(sender.was_sent_by_daemon("OUT_MSG_1"));
        assert!(!sender.was_sent_by_daemon("USER_MSG_2"));

        // Swipe-reply metadata extracts primary text, quoted text, and quoted stanza ID.
        let swipe = wa::Message {
            extended_text_message: buffa::MessageField::some(wa::message::ExtendedTextMessage {
                text: Some("now implement step 1".into()),
                context_info: buffa::MessageField::some(wa::ContextInfo {
                    stanza_id: Some("OUT_MSG_1".into()),
                    quoted_message: buffa::MessageField::from_box(Box::new(wa::Message::text(
                        "◆ omafind · agy [68f2e6cc] · ✓ 4.0s\nPlan ready.",
                    ))),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (prim, qt, sid) = super::extract::extract_raw_primary_text(&swipe).unwrap();
        assert_eq!(prim, "now implement step 1");
        assert!(qt.unwrap().starts_with("◆ omafind"));
        assert_eq!(sid.as_deref(), Some("OUT_MSG_1"));

        // Control-plane vs data-plane classification in `Me (Self)`:
        assert!(super::is_command_centre_self_traffic("/ask top 5 lines", false));
        assert!(super::is_command_centre_self_traffic("*◆ omafind* · status\nOK", false));
        assert!(super::is_command_centre_self_traffic(
            "Can you get me the section?\n> *◆ omafind* · local · ollama [e6433a59]",
            false
        ));
        assert!(!super::is_command_centre_self_traffic(
            "Remember to benchmark Qwen 3B context cache",
            false
        ));
        assert!(!super::is_command_centre_self_traffic(
            "// note starting with escaped double-slash",
            false
        ));
    }

    #[test]
    fn extracts_direct_and_quoted_wa_media_descriptors() {
        let img_msg = wa::Message {
            image_message: buffa::MessageField::some(wa::message::ImageMessage {
                direct_path: Some("/v/t62.7118-24/sample_img".into()),
                media_key: Some(vec![1; 32]),
                file_sha256: Some(vec![2; 32]),
                file_enc_sha256: Some(vec![3; 32]),
                file_length: Some(12345),
                mimetype: Some("image/png".into()),
                caption: Some("/save ~/Pictures/diagrams".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let direct = super::extract::extract_wa_media_ref(&img_msg).expect("image media ref");
        assert_eq!(direct.kind, super::WaMediaKind::Image);
        assert_eq!(direct.mime_type.as_deref(), Some("image/png"));
        assert_eq!(direct.file_length, 12345);

        let reply_save = wa::Message {
            extended_text_message: buffa::MessageField::some(wa::message::ExtendedTextMessage {
                text: Some("/save ~/Documents/receipts".into()),
                context_info: buffa::MessageField::some(wa::ContextInfo {
                    stanza_id: Some("MEDIA_MSG_1".into()),
                    quoted_message: buffa::MessageField::from_box(Box::new(wa::Message {
                        document_message: buffa::MessageField::some(
                            wa::message::DocumentMessage {
                                direct_path: Some("/v/t62.7118-24/sample_pdf".into()),
                                media_key: Some(vec![4; 32]),
                                file_sha256: Some(vec![5; 32]),
                                file_enc_sha256: Some(vec![6; 32]),
                                file_length: Some(98765),
                                mimetype: Some("application/pdf".into()),
                                file_name: Some("invoice_2026.pdf".into()),
                                ..Default::default()
                            },
                        ),
                        ..Default::default()
                    })),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let quoted =
            super::extract::extract_quoted_wa_media_ref(&reply_save).expect("quoted doc media");
        assert_eq!(quoted.kind, super::WaMediaKind::Document);
        assert_eq!(quoted.file_name.as_deref(), Some("invoice_2026.pdf"));
        assert_eq!(quoted.file_length, 98765);
    }
}
