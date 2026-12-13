//! Encrypted `whatsapp.db` store initialization and `whatsapp-rust`-specific SQLite helpers.

use diesel::connection::SimpleConnection;
use omafind_core::db::{
    migrate_sqlite_to_sqlcipher_if_plaintext, open_encrypted_connection, sqlcipher_key_pragma,
};
use omafind_core::paths::{ensure_secure_dir, ensure_secure_file};
use omafind_core::vault::SecretVault;
use std::path::Path;
use whatsapp_rust::prelude::SqliteStore;
use whatsapp_rust::store::SqliteStoreConfig;
use whatsapp_rust::wacore::store::device::default_history_sync_config;
use whatsapp_rust::wacore::store::DevicePropsOverride;
use whatsapp_rust::waproto::whatsapp as wa;

pub(crate) fn full_history_device_props() -> DevicePropsOverride {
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

pub(crate) async fn open_encrypted_wa_store(
    wa_db_path: &Path,
    vault: &SecretVault,
) -> Result<SqliteStore, String> {
    if let Some(parent) = wa_db_path.parent() {
        ensure_secure_dir(parent)
            .map_err(|e| format!("Failed preparing WhatsApp data dir: {e}"))?;
    }
    let key_hex = vault.get_or_create_db_key().await?;
    let wa_path_owned = wa_db_path.to_path_buf();
    let key_owned = key_hex.clone();
    tokio::task::spawn_blocking(move || {
        migrate_sqlite_to_sqlcipher_if_plaintext(&wa_path_owned, &key_owned)
    })
    .await
    .map_err(|e| format!("WhatsApp SQLCipher migration task panicked: {e}"))??;

    let key_pragma = sqlcipher_key_pragma(&key_hex)?;
    let store_cfg = SqliteStoreConfig::default().with_connection_init(move |conn| {
        conn.batch_execute(&format!(
            "{key_pragma}\nSELECT count(*) FROM sqlite_master;"
        ))?;
        Ok(())
    });
    let db_str = wa_db_path.to_string_lossy().into_owned();
    let store = SqliteStore::with_config(&db_str, store_cfg)
        .await
        .map_err(|e| format!("Failed initializing encrypted WhatsApp SQLite store: {e}"))?;
    let _ = ensure_secure_file(wa_db_path);
    Ok(store)
}

/// Reads persisted `(lid, phone_number)` pairs from the encrypted `whatsapp.db` store.
pub(crate) fn read_wa_lid_mappings(wa_db_path: &Path, key_hex: &str) -> Vec<(String, String)> {
    if !wa_db_path.exists() {
        return Vec::new();
    }
    let Ok(conn) = open_encrypted_connection(wa_db_path, Some(key_hex)) else {
        return Vec::new();
    };
    let Ok(mut stmt) = conn.prepare("SELECT lid, phone_number FROM lid_pn_mapping") else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
    else {
        return Vec::new();
    };
    rows.filter_map(Result::ok).collect()
}

/// Reads the logged-in account's own `(lid, pn)` JIDs from the encrypted `whatsapp.db` `device` table.
pub(crate) fn read_wa_own_identity(
    wa_db_path: &Path,
    key_hex: &str,
) -> (Option<String>, Option<String>) {
    if !wa_db_path.exists() {
        return (None, None);
    }
    let Ok(conn) = open_encrypted_connection(wa_db_path, Some(key_hex)) else {
        return (None, None);
    };
    let Ok((lid, pn)) = conn.query_row("SELECT lid, pn FROM device LIMIT 1", [], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
    }) else {
        return (None, None);
    };
    let clean_lid = (!lid.trim().is_empty()).then(|| lid.trim().to_string());
    let clean_pn = (!pn.trim().is_empty()).then(|| pn.trim().to_string());
    (clean_lid, clean_pn)
}

/// Resets WhatsApp AppState collection version cursors and cached `push_name` while preserving
/// device identity, Signal sessions, and `app_state_keys` so `whatsapp-rust` performs a fresh
/// AppState bootstrap (re-emitting `ArchiveUpdate`, `ContactUpdate`, and `push_name`).
pub(crate) fn reset_wa_appstate_for_archive_sync(
    wa_db_path: &Path,
    key_hex: &str,
) -> Result<bool, String> {
    if !wa_db_path.exists() {
        return Ok(false);
    }
    let mut conn = open_encrypted_connection(wa_db_path, Some(key_hex))
        .map_err(|e| format!("Failed unlocking whatsapp.db for AppState reset: {e}"))?;

    let has_versions: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='app_state_versions'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if has_versions == 0 {
        return Ok(false);
    }

    let tx = conn.transaction().map_err(|e| e.to_string())?;
    tx.execute(
        "DELETE FROM app_state_versions WHERE name IN ('regular', 'regular_low', 'regular_high', 'critical_block', 'critical_unblock_low')",
        [],
    )
    .map_err(|e| e.to_string())?;
    tx.execute(
        "DELETE FROM app_state_mutation_macs WHERE name IN ('regular', 'regular_low', 'regular_high', 'critical_block', 'critical_unblock_low')",
        [],
    )
    .map_err(|e| e.to_string())?;
    let _ = tx.execute("UPDATE device SET push_name = ''", []);
    tx.commit().map_err(|e| e.to_string())?;
    Ok(true)
}
