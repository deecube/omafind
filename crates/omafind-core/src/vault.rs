use rand::RngCore;
use secret_service::{EncryptionType, SecretService};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const APP_LABEL_PREFIX: &str = "omafind";
static KEYRING_DB_KEY_CACHE: OnceLock<String> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct EmailCredentials {
    pub imap_password: String,
    pub smtp_password: String,
}

#[derive(Clone)]
pub enum SecretVault {
    Keyring,
    Memory(Arc<Mutex<HashMap<(String, String), String>>>),
}

impl Default for SecretVault {
    fn default() -> Self {
        Self::Keyring
    }
}

impl SecretVault {
    pub fn in_memory() -> Self {
        Self::Memory(Arc::new(Mutex::new(HashMap::new())))
    }

    async fn connect_service() -> Result<SecretService<'static>, String> {
        match SecretService::connect(EncryptionType::Dh).await {
            Ok(svc) => Ok(svc),
            Err(_) => SecretService::connect(EncryptionType::Plain)
                .await
                .map_err(|e| format!("Failed connecting to org.freedesktop.secrets: {e}")),
        }
    }

    pub async fn store_secret(
        &self,
        connector: &str,
        account: &str,
        kind: &str,
        value: &str,
    ) -> Result<(), String> {
        match self {
            Self::Memory(map) => {
                let mut guard = map.lock().map_err(|e| e.to_string())?;
                guard.insert(
                    (format!("{connector}:{account}"), kind.to_string()),
                    value.to_string(),
                );
                Ok(())
            }
            Self::Keyring => {
                let svc = Self::connect_service().await?;
                let collection = svc
                    .get_default_collection()
                    .await
                    .map_err(|e| format!("Failed opening default keyring collection: {e}"))?;
                if collection.is_locked().await.unwrap_or(false) {
                    let _ = collection.unlock().await;
                }
                let attrs = HashMap::from([
                    ("service", APP_LABEL_PREFIX),
                    ("connector", connector),
                    ("account", account),
                    ("kind", kind),
                ]);
                let label = format!("{APP_LABEL_PREFIX} ({connector}: {account} · {kind})");
                collection
                    .create_item(
                        &label,
                        attrs,
                        value.as_bytes(),
                        true,
                        "text/plain",
                    )
                    .await
                    .map_err(|e| format!("Failed saving secret into keyring: {e}"))?;
                Ok(())
            }
        }
    }

    pub async fn get_secret(
        &self,
        connector: &str,
        account: &str,
        kind: &str,
    ) -> Result<Option<String>, String> {
        match self {
            Self::Memory(map) => {
                let guard = map.lock().map_err(|e| e.to_string())?;
                Ok(guard
                    .get(&(format!("{connector}:{account}"), kind.to_string()))
                    .cloned())
            }
            Self::Keyring => {
                let svc = Self::connect_service().await?;
                let attrs = HashMap::from([
                    ("service", APP_LABEL_PREFIX),
                    ("connector", connector),
                    ("account", account),
                    ("kind", kind),
                ]);
                let items = svc
                    .search_items(attrs)
                    .await
                    .map_err(|e| format!("Failed querying keyring: {e}"))?;
                let Some(item) = items.unlocked.into_iter().next().or_else(|| items.locked.into_iter().next()) else {
                    return Ok(None);
                };
                if item.is_locked().await.unwrap_or(false) {
                    let _ = item.unlock().await;
                }
                let raw = item
                    .get_secret()
                    .await
                    .map_err(|e| format!("Failed reading secret from keyring: {e}"))?;
                let decoded = String::from_utf8(raw)
                    .map_err(|_| "Keyring secret is not valid UTF-8".to_string())?;
                Ok(Some(decoded))
            }
        }
    }

    pub async fn delete_account_secrets(
        &self,
        connector: &str,
        account: &str,
    ) -> Result<usize, String> {
        match self {
            Self::Memory(map) => {
                let mut guard = map.lock().map_err(|e| e.to_string())?;
                let prefix = format!("{connector}:{account}");
                let before = guard.len();
                guard.retain(|k, _| k.0 != prefix);
                Ok(before.saturating_sub(guard.len()))
            }
            Self::Keyring => {
                let svc = Self::connect_service().await?;
                let attrs = HashMap::from([
                    ("service", APP_LABEL_PREFIX),
                    ("connector", connector),
                    ("account", account),
                ]);
                let items = svc
                    .search_items(attrs)
                    .await
                    .map_err(|e| format!("Failed querying keyring: {e}"))?;
                let mut removed = 0usize;
                for item in items.unlocked.into_iter().chain(items.locked.into_iter()) {
                    if item.delete().await.is_ok() {
                        removed += 1;
                    }
                }
                Ok(removed)
            }
        }
    }

    pub async fn store_email_credentials(
        &self,
        account: &str,
        creds: &EmailCredentials,
    ) -> Result<(), String> {
        self.store_secret("email", account, "imap_password", &creds.imap_password)
            .await?;
        self.store_secret("email", account, "smtp_password", &creds.smtp_password)
            .await?;
        Ok(())
    }

    pub async fn load_email_credentials(
        &self,
        account: &str,
    ) -> Result<Option<EmailCredentials>, String> {
        let Some(imap_password) = self.get_secret("email", account, "imap_password").await? else {
            return Ok(None);
        };
        let smtp_password = self
            .get_secret("email", account, "smtp_password")
            .await?
            .unwrap_or_else(|| imap_password.clone());
        Ok(Some(EmailCredentials {
            imap_password,
            smtp_password,
        }))
    }

    pub async fn get_or_create_db_key(&self) -> Result<String, String> {
        if let Self::Keyring = self {
            if let Some(cached) = KEYRING_DB_KEY_CACHE.get() {
                return Ok(cached.clone());
            }
        }

        let raw_secret = match self
            .get_secret("storage", "local", "sqlcipher_master_key")
            .await?
        {
            Some(existing) if existing.len() == 64 && existing.bytes().all(|b| b.is_ascii_hexdigit()) => {
                existing
            }
            _ => {
                let mut bytes = [0u8; 32];
                rand::thread_rng().fill_bytes(&mut bytes);
                let mut hex = String::with_capacity(64);
                for b in bytes {
                    use std::fmt::Write;
                    let _ = write!(&mut hex, "{b:02x}");
                }
                self.store_secret("storage", "local", "sqlcipher_master_key", &hex)
                    .await?;
                hex
            }
        };

        let derived = derive_device_bound_key(&raw_secret);
        if let Self::Keyring = self {
            let _ = KEYRING_DB_KEY_CACHE.set(derived.clone());
        }
        Ok(derived)
    }

    pub fn get_or_create_db_key_blocking(&self) -> Result<String, String> {
        if let Self::Keyring = self {
            if let Some(cached) = KEYRING_DB_KEY_CACHE.get() {
                return Ok(cached.clone());
            }
        }
        let vault = self.clone();
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| format!("Failed creating runtime for Secret Service: {e}"))?;
                rt.block_on(vault.get_or_create_db_key())
            })
            .join()
            .map_err(|_| "Keyring lookup thread panicked".to_string())?
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("Failed creating runtime for Secret Service: {e}"))?;
            rt.block_on(vault.get_or_create_db_key())
        }
    }
}

fn derive_device_bound_key(raw_secret: &str) -> String {
    let machine_id = std::fs::read_to_string("/etc/machine-id")
        .unwrap_or_default()
        .trim()
        .to_string();
    let mut hasher = Sha256::new();
    hasher.update(b"omafind-sqlcipher-v1:");
    hasher.update(machine_id.as_bytes());
    hasher.update(b":");
    hasher.update(raw_secret.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn memory_vault_roundtrip_and_cleanup() {
        let vault = SecretVault::in_memory();
        vault
            .store_email_credentials(
                "user@example.com",
                &EmailCredentials {
                    imap_password: "imap-secret-password".into(),
                    smtp_password: "smtp-secret-password".into(),
                },
            )
            .await
            .unwrap();

        let loaded = vault
            .load_email_credentials("user@example.com")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.imap_password, "imap-secret-password");
        assert_eq!(loaded.smtp_password, "smtp-secret-password");

        let removed = vault
            .delete_account_secrets("email", "user@example.com")
            .await
            .unwrap();
        assert_eq!(removed, 2);
        assert!(vault
            .load_email_credentials("user@example.com")
            .await
            .unwrap()
            .is_none());
    }
}
