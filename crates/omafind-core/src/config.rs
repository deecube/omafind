use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sensitivity {
    Public,
    Workspace,
    PrivateLocal,
}

impl Default for Sensitivity {
    fn default() -> Self {
        Self::Workspace
    }
}

impl Sensitivity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Workspace => "workspace",
            Self::PrivateLocal => "private_local",
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s {
            "public" => Self::Public,
            "private_local" => Self::PrivateLocal,
            _ => Self::Workspace,
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtpSecurity {
    Starttls,
    Tls,
}

impl Default for SmtpSecurity {
    fn default() -> Self {
        Self::Starttls
    }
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
pub struct OmafindConfig {
    pub privacy: PrivacyConfig,
    pub ollama: OllamaConfig,
    pub indexer: IndexerConfig,
    pub connectors: ConnectorsConfig,
}

pub fn save_config(cfg: &OmafindConfig) -> Result<(), String> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent).map_err(|e| format!("Failed preparing config dir: {e}"))?;
    }
    let body = toml::to_string_pretty(cfg).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("toml.tmp");
    fs::write(&tmp, body).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    fs::rename(&tmp, &path).map_err(|e| format!("Failed saving {}: {e}", path.display()))?;
    let _ = ensure_secure_file(&path);
    Ok(())
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub fn config_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".config"));
    base.join("omafind").join("config.toml")
}

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("share"));
    base.join("omafind")
}

pub fn state_dir() -> PathBuf {
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("state"));
    base.join("omafind")
}

pub fn db_path() -> PathBuf {
    data_dir().join("index.db")
}

pub fn whatsapp_db_path() -> PathBuf {
    data_dir().join("whatsapp.db")
}

pub fn expand_home(raw: &str) -> PathBuf {
    if raw == "~" {
        return home_dir();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    PathBuf::from(raw)
}

pub fn ensure_secure_dir(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    Ok(())
}

pub fn ensure_secure_file(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent)?;
    }
    if path.exists() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Hard-blocked sensitive directories & credential artifacts that must NEVER be
/// indexed or read via MCP regardless of user config overrides.
pub fn is_hard_excluded_path(path: &Path) -> bool {
    for comp in path.components() {
        if let Component::Normal(os_name) = comp {
            let s = os_name.to_string_lossy();
            if matches!(
                s.as_ref(),
                ".ssh" | ".gnupg" | ".aws" | ".git" | "node_modules" | ".venv" | "1password" | "bitwarden"
            ) {
                return true;
            }
            if s == ".env" || s.starts_with(".env.") {
                return true;
            }
        }
    }

    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".pem")
            || lower.ends_with(".key")
            || lower.ends_with(".p12")
            || lower.ends_with(".pfx")
            || lower == "id_rsa"
            || lower == "id_ed25519"
            || lower.contains("credentials.json")
        {
            return true;
        }
    }
    false
}

#[derive(Clone)]
pub struct PolicyMatcher {
    excludes: GlobSet,
    roots: Vec<(PathBuf, Sensitivity)>,
    default_sensitivity: Sensitivity,
}

impl PolicyMatcher {
    pub fn from_config(cfg: &OmafindConfig) -> Result<Self, String> {
        let mut builder = GlobSetBuilder::new();
        for pat in &cfg.indexer.exclude_globs {
            let glob = Glob::new(pat).map_err(|e| format!("Invalid exclude glob '{pat}': {e}"))?;
            builder.add(glob);
        }
        let excludes = builder.build().map_err(|e| format!("Failed building exclude set: {e}"))?;

        let mut roots: Vec<(PathBuf, Sensitivity)> = cfg
            .indexer
            .roots
            .iter()
            .map(|r| {
                let expanded = expand_home(&r.path);
                let canon = fs::canonicalize(&expanded).unwrap_or(expanded);
                (canon, r.sensitivity)
            })
            .collect();
        // Sort longest-prefix first so specific subfolders like ~/Documents/Taxes win over ~/Documents
        roots.sort_by(|a, b| b.0.as_os_str().len().cmp(&a.0.as_os_str().len()));

        Ok(Self {
            excludes,
            roots,
            default_sensitivity: cfg.privacy.default_sensitivity,
        })
    }

    pub fn is_excluded(&self, path: &Path) -> bool {
        is_hard_excluded_path(path) || self.excludes.is_match(path)
    }

    pub fn sensitivity_for_path(&self, path: &Path) -> Sensitivity {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        for (root, sens) in &self.roots {
            if canon.starts_with(root) {
                return *sens;
            }
        }
        self.default_sensitivity
    }

    pub fn resolved_roots(&self) -> &[(PathBuf, Sensitivity)] {
        &self.roots
    }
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
    if let Some(parent) = path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    let body = toml::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
    let _ = fs::write(&path, body);
    let _ = ensure_secure_file(&path);
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_blocks_ssh_and_env() {
        assert!(is_hard_excluded_path(Path::new("/home/user/.ssh/id_ed25519")));
        assert!(is_hard_excluded_path(Path::new("/home/user/proj/.env.local")));
        assert!(is_hard_excluded_path(Path::new("/home/user/cert.pem")));
        assert!(!is_hard_excluded_path(Path::new("/home/user/Documents/notes.md")));
    }

    #[test]
    fn longest_root_sensitivity_wins() {
        let mut cfg = OmafindConfig::default();
        cfg.indexer.roots = vec![
            RootConfig {
                path: "/tmp/docs".into(),
                sensitivity: Sensitivity::Workspace,
            },
            RootConfig {
                path: "/tmp/docs/private".into(),
                sensitivity: Sensitivity::PrivateLocal,
            },
        ];
        let matcher = PolicyMatcher::from_config(&cfg).unwrap();
        assert_eq!(
            matcher.sensitivity_for_path(Path::new("/tmp/docs/private/tax.pdf")),
            Sensitivity::PrivateLocal
        );
        assert_eq!(
            matcher.sensitivity_for_path(Path::new("/tmp/docs/readme.md")),
            Sensitivity::Workspace
        );
    }
}
