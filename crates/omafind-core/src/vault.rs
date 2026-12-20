//! Linux Secret Service (`org.freedesktop.secrets`) vault with in-memory test backend,
//! email & AI provider credential helpers, and device-bound SQLCipher master key derivation.

use crate::util::{generate_random_hex, hex_encode, is_valid_hex_key};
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

#[derive(Debug, Clone, Default)]
pub struct AiCredentials {
    pub tavily_api_key: Option<String>,
    pub groq_api_key: Option<String>,
    pub openai_api_key: Option<String>,
}

impl AiCredentials {
    pub fn api_key_for_provider(&self, provider: &str) -> Option<&str> {
        match provider.trim().to_ascii_lowercase().as_str() {
            "groq" => self.groq_api_key.as_deref(),
            "openai" => self.openai_api_key.as_deref(),
            _ => self
                .groq_api_key
                .as_deref()
                .or(self.openai_api_key.as_deref()),
        }
    }
}

#[derive(Clone, Default)]
pub enum SecretVault {
    #[default]
    Keyring,
    Memory(Arc<Mutex<HashMap<(String, String), String>>>),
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
                    collection
                        .unlock()
                        .await
                        .map_err(|e| format!("Failed unlocking keyring collection: {e}"))?;
                }
                let attrs = HashMap::from([
                    ("service", APP_LABEL_PREFIX),
                    ("connector", connector),
                    ("account", account),
                    ("kind", kind),
                ]);
                let label = format!("{APP_LABEL_PREFIX} ({connector}: {account} · {kind})");
                collection
                    .create_item(&label, attrs, value.as_bytes(), true, "text/plain")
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
                let Some(item) = items
                    .unlocked
                    .into_iter()
                    .next()
                    .or_else(|| items.locked.into_iter().next())
                else {
                    return Ok(None);
                };
                if item.is_locked().await.unwrap_or(false) {
                    item.unlock()
                        .await
                        .map_err(|e| format!("Failed unlocking keyring item: {e}"))?;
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
                for item in items.unlocked.into_iter().chain(items.locked) {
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

    pub async fn store_ai_key(&self, kind: &str, value: &str) -> Result<(), String> {
        self.store_secret("ai", "default", kind, value).await
    }

    pub async fn delete_ai_keys(&self) -> Result<usize, String> {
        self.delete_account_secrets("ai", "default").await
    }

    /// Resolves AI / web-search API keys with environment variables taking precedence over
    /// Linux Secret Service entries (`TAVILY_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`).
    pub async fn load_ai_credentials(&self) -> AiCredentials {
        let env_var = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let mut creds = AiCredentials {
            tavily_api_key: env_var("TAVILY_API_KEY"),
            groq_api_key: env_var("GROQ_API_KEY"),
            openai_api_key: env_var("OPENAI_API_KEY"),
        };
        if creds.tavily_api_key.is_some()
            && creds.groq_api_key.is_some()
            && creds.openai_api_key.is_some()
        {
            return creds;
        }

        match self {
            Self::Memory(map) => {
                if let Ok(guard) = map.lock() {
                    if creds.tavily_api_key.is_none() {
                        creds.tavily_api_key = guard
                            .get(&("ai:default".into(), "tavily_api_key".into()))
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                    }
                    if creds.groq_api_key.is_none() {
                        creds.groq_api_key = guard
                            .get(&("ai:default".into(), "groq_api_key".into()))
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                    }
                    if creds.openai_api_key.is_none() {
                        creds.openai_api_key = guard
                            .get(&("ai:default".into(), "openai_api_key".into()))
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                    }
                }
            }
            Self::Keyring => {
                if let Ok(svc) = Self::connect_service().await {
                    let attrs = HashMap::from([
                        ("service", APP_LABEL_PREFIX),
                        ("connector", "ai"),
                        ("account", "default"),
                    ]);
                    if let Ok(items) = svc.search_items(attrs).await {
                        for item in items.unlocked.into_iter().chain(items.locked) {
                            let Ok(item_attrs) = item.get_attributes().await else {
                                continue;
                            };
                            let Some(kind) = item_attrs.get("kind").map(String::as_str) else {
                                continue;
                            };
                            let slot = match kind {
                                "tavily_api_key" if creds.tavily_api_key.is_none() => {
                                    &mut creds.tavily_api_key
                                }
                                "groq_api_key" if creds.groq_api_key.is_none() => {
                                    &mut creds.groq_api_key
                                }
                                "openai_api_key" if creds.openai_api_key.is_none() => {
                                    &mut creds.openai_api_key
                                }
                                _ => continue,
                            };
                            if item.is_locked().await.unwrap_or(false) && item.unlock().await.is_err()
                            {
                                continue;
                            }
                            if let Ok(raw) = item.get_secret().await {
                                if let Ok(decoded) = String::from_utf8(raw) {
                                    let trimmed = decoded.trim().to_string();
                                    if !trimmed.is_empty() {
                                        *slot = Some(trimmed);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        creds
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
            Some(existing) => {
                let trimmed = existing.trim();
                if is_valid_hex_key(trimmed) {
                    trimmed.to_string()
                } else {
                    // Fail closed: NEVER overwrite an existing non-empty master key entry
                    // (doing so would permanently destroy decryption access to index.db).
                    return Err(
                        "Existing sqlcipher_master_key in Secret Service is malformed; refusing to overwrite to prevent index.db data loss."
                            .into(),
                    );
                }
            }
            None => {
                // Serialize first-time master-key generation across processes via `flock`
                // so two concurrent first-run invocations never overwrite each other's key.
                let _lock_guard = acquire_master_key_init_lock();
                if let Some(existing) = self
                    .get_secret("storage", "local", "sqlcipher_master_key")
                    .await?
                {
                    let trimmed = existing.trim();
                    if is_valid_hex_key(trimmed) {
                        let derived = derive_device_bound_key(trimmed);
                        if let Self::Keyring = self {
                            let _ = KEYRING_DB_KEY_CACHE.set(derived.clone());
                        }
                        return Ok(derived);
                    }
                    return Err(
                        "Existing sqlcipher_master_key in Secret Service is malformed; refusing to overwrite."
                            .into(),
                    );
                }
                let hex = generate_random_hex(32);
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
        let run = move || -> Result<String, String> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("Failed creating runtime for Secret Service: {e}"))?;
            rt.block_on(vault.get_or_create_db_key())
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::spawn(run)
                .join()
                .map_err(|_| "Keyring lookup thread panicked".to_string())?
        } else {
            run()
        }
    }
}

fn acquire_master_key_init_lock() -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    let dir = crate::paths::data_dir();
    let _ = crate::paths::ensure_secure_dir(&dir);
    let lock_path = dir.join(".master-key.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_path)
        .ok()?;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
    if rc == 0 {
        Some(file)
    } else {
        None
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
    hex_encode(&hasher.finalize())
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

    #[tokio::test]
    async fn ai_keys_roundtrip_in_memory_vault() {
        let vault = SecretVault::in_memory();
        vault.store_ai_key("tavily_api_key", "tvly-test-123").await.unwrap();
        vault.store_ai_key("groq_api_key", "gsk_test_456").await.unwrap();
        assert_eq!(
            vault.get_secret("ai", "default", "tavily_api_key").await.unwrap().as_deref(),
            Some("tvly-test-123")
        );
        assert_eq!(vault.delete_ai_keys().await.unwrap(), 2);
    }
}
