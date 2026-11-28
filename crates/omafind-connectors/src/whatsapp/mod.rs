use omafind_core::config::{ensure_secure_dir, ensure_secure_file, WhatsAppConnectorConfig};
use omafind_core::db::{IndexDb, MessageInput};
use omafind_core::redact::redact_secrets;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use whatsapp_rust::pair_code::PairCodeOptions;
use whatsapp_rust::prelude::*;
use whatsapp_rust::wacore_binary::JidExt;
use whatsapp_rust::waproto::whatsapp as wa;

/// Extracts searchable text and document attachment names cleanly from a WhatsApp message.
pub fn extract_wa_content(msg: &wa::Message) -> (Option<String>, Vec<String>) {
    let base = msg.get_base_message();
    let mut attachments = Vec::new();
    if let Some(doc) = base.document_message.as_option() {
        if let Some(name) = doc.file_name.as_deref().filter(|s| !s.is_empty()) {
            attachments.push(name.to_string());
        }
    }

    let text = base
        .text_content()
        .or_else(|| base.get_caption())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let combined = match (text, attachments.first()) {
        (Some(t), Some(fname)) => Some(format!("{t}\n[Attachment: {fname}]")),
        (Some(t), None) => Some(t),
        (None, Some(fname)) => Some(format!("[Attachment: {fname}]")),
        (None, None) => None,
    };

    (combined, attachments)
}

pub fn build_wa_message_input(
    msg: &wa::Message,
    info: &MessageInfo,
    cfg: &WhatsAppConnectorConfig,
) -> Option<MessageInput> {
    if info.source.chat.is_status_broadcast() || info.source.chat.is_newsletter() {
        return None;
    }

    let chat_jid = info.source.chat.to_string();
    let sender_jid = info.source.sender.to_string();
    let push_name = info.push_name.trim();

    if cfg.exclude_chats.iter().any(|ex| {
        let e = ex.trim();
        !e.is_empty() && (chat_jid.contains(e) || (!push_name.is_empty() && push_name.eq_ignore_ascii_case(e)))
    }) {
        return None;
    }

    let (maybe_body, attachments) = extract_wa_content(msg);
    let body = maybe_body?;

    let sender_label = if info.source.is_from_me {
        "Me".to_string()
    } else if !push_name.is_empty() {
        format!("{push_name} ({})", short_jid(&sender_jid))
    } else {
        short_jid(&sender_jid)
    };

    let chat_label = if info.source.is_group {
        format!("group:{}", short_jid(&chat_jid))
    } else if !info.source.is_from_me && !push_name.is_empty() {
        push_name.to_string()
    } else {
        short_jid(&chat_jid)
    };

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
    })
}

fn short_jid(jid: &str) -> String {
    jid.split('@').next().unwrap_or(jid).to_string()
}

pub async fn pair_whatsapp_interactive(
    wa_db_path: &Path,
    phone_number: Option<String>,
) -> Result<(), String> {
    if let Some(parent) = wa_db_path.parent() {
        ensure_secure_dir(parent).map_err(|e| format!("Failed preparing WhatsApp data dir: {e}"))?;
    }
    let db_str = wa_db_path.to_string_lossy().into_owned();
    let store = SqliteStore::new(&db_str)
        .await
        .map_err(|e| format!("Failed initializing WhatsApp SQLite session store: {e}"))?;
    let _ = ensure_secure_file(wa_db_path);

    let connected = Arc::new(Notify::new());
    let connected_sig = Arc::clone(&connected);

    let mut builder = Bot::builder()
        .with_backend(store)
        .on_qr_code(|code, timeout| async move {
            println!("\nScan this QR code in WhatsApp -> Linked Devices -> Link a Device (valid {}s):\n", timeout.as_secs());
            if let Err(err) = qr2term::print_qr(&code) {
                println!("QR payload: {code}\n(QR render fallback: {err})");
            }
        })
        .on_pair_code(|code, timeout| async move {
            println!("\nWhatsApp Pair Code (valid {}s): >>> {code} <<<\nEnter in WhatsApp -> Linked Devices -> Link with phone number.\n", timeout.as_secs());
        })
        .on_connected(move |_client| {
            let sig = Arc::clone(&connected_sig);
            async move {
                sig.notify_waiters();
            }
        });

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
            // Brief grace pause so initial keys flush cleanly into whatsapp.db
            tokio::time::sleep(Duration::from_secs(2)).await;
            Ok(())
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
/// storing synced messages and live traffic into `IndexDb`.
pub async fn run_whatsapp_listener(
    cfg: WhatsAppConnectorConfig,
    wa_db_path: PathBuf,
    db: Arc<Mutex<IndexDb>>,
    mut shutdown_rx: oneshot::Receiver<()>,
) {
    if !cfg.enabled || !wa_db_path.exists() {
        return;
    }

    let db_str = wa_db_path.to_string_lossy().into_owned();
    let Ok(store) = SqliteStore::new(&db_str).await else {
        eprintln!("[omafind-d] failed opening WhatsApp session store {}", wa_db_path.display());
        return;
    };
    let _ = ensure_secure_file(&wa_db_path);

    let cfg_ref = Arc::new(cfg);
    let db_ref = Arc::clone(&db);

    let bot_res = Bot::builder()
        .with_backend(store)
        .on_logged_out(|_info| async {
            eprintln!("[omafind-d] WhatsApp linked session logged out; re-pair with 'omafind auth add-whatsapp'.");
        })
        .on_message(move |ctx| {
            let cfg_c = Arc::clone(&cfg_ref);
            let db_c = Arc::clone(&db_ref);
            async move {
                if let Some(input) = build_wa_message_input(&ctx.message, &ctx.info, &cfg_c) {
                    if let Ok(mut guard) = db_c.lock() {
                        let _ = guard.upsert_messages_batch(&[input]);
                    }
                }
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
        _ = &mut handle => {}
        _ = &mut shutdown_rx => {
            handle.shutdown().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_whatsapp_text_and_respects_exclusions() {
        let msg = wa::Message::text("Meeting shifted to 4 PM https://example.com Bearing Bearer supersecret999");
        let mut info = MessageInfo::default();
        info.id = "msg-123".into();
        info.push_name = "Alex".into();
        info.source.chat = "15551234567@s.whatsapp.net".parse().unwrap();
        info.source.sender = "15551234567@s.whatsapp.net".parse().unwrap();

        let cfg = WhatsAppConnectorConfig::default();
        let mapped = build_wa_message_input(&msg, &info, &cfg).unwrap();
        assert_eq!(mapped.connector, "whatsapp");
        assert_eq!(mapped.sensitivity, omafind_core::config::Sensitivity::PrivateLocal);
        assert!(mapped.body_text.contains("[REDACTED]"));
        assert!(!mapped.body_text.contains("supersecret999"));

        let mut excluded_cfg = cfg;
        excluded_cfg.exclude_chats = vec!["Alex".into()];
        assert!(build_wa_message_input(&msg, &info, &excluded_cfg).is_none());
    }
}
