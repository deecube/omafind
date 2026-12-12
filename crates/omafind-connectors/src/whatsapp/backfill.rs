//! WhatsApp group metadata resolution and on-demand historical message backfill.

use super::cache::SELF_CHAT_LABEL;
use super::events::{sync_own_identity_into_cache, IngestContext};
use super::extract::is_excluded_chat;
use omafind_core::db::IndexDb;
use std::sync::Arc;
use std::time::Duration;
use whatsapp_rust::prelude::Client;
use whatsapp_rust::Jid;

fn list_wa_backfill_targets(db: &IndexDb) -> Vec<(String, String, bool, i64)> {
    let Ok(rows) = db.list_oldest_messages_per_thread("whatsapp") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (id, thread_id, sender, sent_at) in rows {
        let chat_jid = thread_id
            .strip_prefix("wa:")
            .unwrap_or(&thread_id)
            .to_string();
        let prefix = format!("whatsapp:{chat_jid}:");
        if let Some(msg_id) = id.strip_prefix(&prefix) {
            if !msg_id.is_empty() {
                out.push((chat_jid, msg_id.to_string(), sender == "Me", sent_at));
            }
        }
    }
    out
}

pub(crate) async fn run_wa_metadata_and_history_backfill(
    client: Arc<Client>,
    ctx: Arc<IngestContext>,
) {
    tokio::time::sleep(Duration::from_secs(3)).await;

    // 0. Sync live own LID/PN identity from the connected client and ensure self-chat threads
    //    are merged and labeled `Me (Self)` even if identity changed after startup.
    let (own_lid, own_pn) = sync_own_identity_into_cache(&client, &ctx.names);
    if own_lid.is_some() || own_pn.is_some() {
        let mut changed = 0usize;
        let canonical_self = ctx.names.read().ok().and_then(|c| {
            own_pn
                .as_deref()
                .or(own_lid.as_deref())
                .map(|j| c.canonical_jid(j))
        });
        if let Ok(mut db) = ctx.db.lock() {
            if let (Some(l), Some(p)) = (own_lid.as_deref(), own_pn.as_deref()) {
                if let Ok(n) = db.merge_connector_thread_alias(
                    "whatsapp",
                    &format!("wa:{l}"),
                    &format!("wa:{p}"),
                ) {
                    changed += n;
                }
            }
            if let Some(canon) = canonical_self {
                if let Ok(n) = db.update_connector_thread_label(
                    "whatsapp",
                    &format!("wa:{canon}"),
                    SELF_CHAT_LABEL,
                ) {
                    changed += n;
                }
            }
        }
        if changed > 0 {
            ctx.emit_change("whatsapp_metadata");
        }
    }

    // 1. Resolve joined/archived group subjects in a single IQ call.
    if let Ok(groups) = client.groups().get_participating().await {
        let count = groups.len();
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
                let _ = db.update_connector_thread_label(
                    "whatsapp",
                    &format!("wa:{jid_str}"),
                    subject,
                );
            }
        }
        if count > 0 {
            eprintln!("[omafind-d] Resolved metadata for {count} WhatsApp group(s).");
            ctx.emit_change("whatsapp_metadata");
        }
    }

    // 2. When `sync_days == 0`, gently page older messages via PDO HistorySyncOnDemand.
    if ctx.cfg.sync_days != 0 {
        return;
    }

    for _round in 0..8 {
        let targets = {
            let Ok(db) = ctx.db.lock() else { break };
            list_wa_backfill_targets(&db)
        };
        let mut requested_any = false;

        for (chat_jid, oldest_msg_id, from_me, oldest_sent_at) in targets {
            let done_key = format!("wa_backfill_v2_done:{chat_jid}");
            let miss_count: u8 = ctx
                .db
                .lock()
                .ok()
                .and_then(|db| db.get_kv(&done_key).ok().flatten())
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(0);
            if miss_count >= 2 {
                continue;
            }

            let chat_name = ctx.names.read().ok().and_then(|c| c.chat_name(&chat_jid));
            if is_excluded_chat(&ctx.cfg, &chat_jid, chat_name.as_deref(), "") {
                continue;
            }
            let Ok(jid) = chat_jid.parse::<Jid>() else {
                continue;
            };
            let thread_id = format!("wa:{chat_jid}");
            let before_count = ctx
                .db
                .lock()
                .ok()
                .and_then(|db| db.count_connector_thread_messages("whatsapp", &thread_id).ok())
                .unwrap_or(0);

            let notified = ctx.activity.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if client
                .fetch_message_history(&jid, &oldest_msg_id, from_me, oldest_sent_at * 1000, 50)
                .await
                .is_ok()
            {
                requested_any = true;
                tokio::select! {
                    _ = notified => {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    _ = tokio::time::sleep(Duration::from_secs(7)) => {}
                }
                let after_count = ctx
                    .db
                    .lock()
                    .ok()
                    .and_then(|db| db.count_connector_thread_messages("whatsapp", &thread_id).ok())
                    .unwrap_or(before_count);
                if after_count <= before_count {
                    if let Ok(db) = ctx.db.lock() {
                        let _ = db.set_kv(&done_key, &(miss_count + 1).to_string());
                    }
                } else if miss_count > 0 {
                    if let Ok(db) = ctx.db.lock() {
                        let _ = db.set_kv(&done_key, "0");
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
