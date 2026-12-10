//! Configuration schema (`~/.config/omafind/config.toml`) and atomic persistence.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;

pub use crate::paths::{
    config_path, data_dir, db_path, ensure_secure_dir, ensure_secure_file, expand_home, home_dir,
    state_dir, whatsapp_db_path,
};
pub use crate::policy::{is_hard_excluded_path, PolicyMatcher, Sensitivity};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    pub default_sensitivity: Sensitivity,
    pub cloud_mcp_allow_private: bool,
    pub audit_log: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            default_sensitivity: Sensitivity::Workspace,
            cloud_mcp_allow_private: false,
            audit_log: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OllamaConfig {
    pub enabled: bool,
    pub url: String,
    pub chat_model: String,
    pub embed_model: String,
    pub fail_closed_on_private: bool,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            url: "http://127.0.0.1:11434".to_string(),
            chat_model: "qwen2.5:3b".to_string(),
            embed_model: "nomic-embed-text".to_string(),
            fail_closed_on_private: true,
        }
    }
}

/// Cloud AI & web-search configuration (API keys live in Linux Secret Service or env vars).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AiConfig {
    /// `"groq"` | `"openai"` | `"ollama"`
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub web_search_max_results: usize,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            provider: "groq".to_string(),
            base_url: "https://api.groq.com/openai/v1".to_string(),
            model: "llama-3.3-70b-versatile".to_string(),
            web_search_max_results: 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootConfig {
    pub path: String,
    #[serde(default)]
    pub sensitivity: Sensitivity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IndexerConfig {
    pub max_file_size_mb: u64,
    pub chunk_chars: usize,
    pub chunk_overlap: usize,
    pub exclude_globs: Vec<String>,
    pub roots: Vec<RootConfig>,
}

impl Default for IndexerConfig {
    fn default() -> Self {
        Self {
            max_file_size_mb: 25,
            chunk_chars: 1800,
            chunk_overlap: 200,
            exclude_globs: vec![
                "**/.git/**".into(),
                "**/.obsidian/**".into(),
                "**/node_modules/**".into(),
                "**/.venv/**".into(),
                "**/target/**".into(),
                "**/.ssh/**".into(),
                "**/.gnupg/**".into(),
                "**/.aws/**".into(),
                "**/.env*".into(),
                "**/*.pem".into(),
                "**/*.key".into(),
            ],
            roots: vec![
                RootConfig {
                    path: "~/Desktop".into(),
                    sensitivity: Sensitivity::Workspace,
                },
                RootConfig {
                    path: "~/Documents".into(),
                    sensitivity: Sensitivity::Workspace,
                },
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtpSecurity {
    #[default]
    Starttls,
    Tls,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmailConnectorConfig {
    pub enabled: bool,
    pub account_name: String,
    pub email_address: String,
    pub username: String,
    pub smtp_username: String,
    pub imap_host: String,
    pub imap_port: u16,
    pub smtp_host: String,
    pub smtp_port: u16,
    pub smtp_security: SmtpSecurity,
    pub sync_folders: Vec<String>,
    #[serde(default = "default_true")]
    pub sync_archived: bool,
    pub sync_days: u32,
    pub sync_interval_secs: u64,
    pub sensitivity: Sensitivity,
    pub allow_send: bool,
}

impl Default for EmailConnectorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            account_name: "primary".into(),
            email_address: String::new(),
            username: String::new(),
            smtp_username: String::new(),
            imap_host: String::new(),
            imap_port: 993,
            smtp_host: String::new(),
            smtp_port: 587,
            smtp_security: SmtpSecurity::Starttls,
            sync_folders: vec!["INBOX".into(), "Archive".into(), "Sent".into()],
            sync_archived: true,
            sync_days: 0,
            sync_interval_secs: 120,
            sensitivity: Sensitivity::PrivateLocal,
            allow_send: true,
        }
    }
}

impl EmailConnectorConfig {
    pub fn imap_username(&self) -> &str {
        if self.username.trim().is_empty() {
            self.email_address.trim()
        } else {
            self.username.trim()
        }
    }

    pub fn smtp_username(&self) -> &str {
        if !self.smtp_username.trim().is_empty() {
            self.smtp_username.trim()
        } else {
            self.imap_username()
        }
    }

    pub fn apply_provider_preset(&mut self, provider: &str) {
        match provider.trim().to_ascii_lowercase().as_str() {
            "gmail" => {
                self.imap_host = "imap.gmail.com".into();
                self.imap_port = 993;
                self.smtp_host = "smtp.gmail.com".into();
                self.smtp_port = 465;
                self.smtp_security = SmtpSecurity::Tls;
                self.sync_folders = vec![
                    "INBOX".into(),
                    "[Gmail]/All Mail".into(),
                    "[Gmail]/Sent Mail".into(),
                ];
            }
            "fastmail" => {
                self.imap_host = "imap.fastmail.com".into();
                self.imap_port = 993;
                self.smtp_host = "smtp.fastmail.com".into();
                self.smtp_port = 465;
                self.smtp_security = SmtpSecurity::Tls;
                self.sync_folders = vec!["INBOX".into(), "Archive".into(), "Sent".into()];
            }
            "icloud" => {
                self.imap_host = "imap.mail.me.com".into();
                self.imap_port = 993;
                self.smtp_host = "smtp.mail.me.com".into();
                self.smtp_port = 587;
                self.smtp_security = SmtpSecurity::Starttls;
                self.sync_folders = vec!["INBOX".into(), "Archive".into(), "Sent Messages".into()];
            }
            "outlook" | "office365" => {
                self.imap_host = "outlook.office365.com".into();
                self.imap_port = 993;
                self.smtp_host = "smtp.office365.com".into();
                self.smtp_port = 587;
                self.smtp_security = SmtpSecurity::Starttls;
                self.sync_folders = vec!["INBOX".into(), "Archive".into(), "Sent".into()];
            }
            "proton-bridge" | "proton" => {
                self.imap_host = "127.0.0.1".into();
                self.imap_port = 1143;
                self.smtp_host = "127.0.0.1".into();
                self.smtp_port = 1025;
                self.smtp_security = SmtpSecurity::Starttls;
                self.sync_folders = vec!["INBOX".into(), "Archive".into(), "Sent".into()];
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhatsAppConnectorConfig {
    pub enabled: bool,
    pub read_only: bool,
    pub sync_days: u32,
    pub sensitivity: Sensitivity,
    pub exclude_chats: Vec<String>,
}

impl Default for WhatsAppConnectorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            read_only: true,
            sync_days: 0,
            sensitivity: Sensitivity::PrivateLocal,
            exclude_chats: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ConnectorsConfig {
    pub email: EmailConnectorConfig,
    pub whatsapp: WhatsAppConnectorConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ContactsConfig {
    /// Optional user-defined nickname/relation aliases, e.g.:
    /// `father = ["Alex Rivera", "alexrivera99"]`
    pub aliases: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OmafindConfig {
    pub privacy: PrivacyConfig,
    pub ollama: OllamaConfig,
    pub ai: AiConfig,
    pub indexer: IndexerConfig,
    pub connectors: ConnectorsConfig,
    pub contacts: ContactsConfig,
}

pub fn save_config(cfg: &OmafindConfig) -> Result<(), String> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent).map_err(|e| format!("Failed preparing config dir: {e}"))?;
    }
    let body = toml::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("toml.{}.tmp", std::process::id()));
    fs::write(&tmp, body).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    fs::rename(&tmp, &path).map_err(|e| format!("Failed saving {}: {e}", path.display()))?;
    let _ = ensure_secure_file(&path);
    Ok(())
}

pub fn load_or_init_config() -> Result<OmafindConfig, String> {
    let path = config_path();
    if path.exists() {
        let _ = ensure_secure_file(&path);
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Failed reading config {}: {e}", path.display()))?;
        return toml::from_str(&raw)
            .map_err(|e| format!("Invalid config TOML {}: {e}", path.display()));
    }

    let cfg = OmafindConfig::default();
    let _ = save_config(&cfg);
    Ok(cfg)
}
