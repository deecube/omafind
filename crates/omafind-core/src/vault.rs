use secret_service::{EncryptionType, SecretService};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const APP_LABEL_PREFIX: &str = "omafind";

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
