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
    /// Enable reasoning chains on thinking-capable Ollama models (e.g. `qwen3:*`, `qwen3.5:*`).
    /// Defaults to `false` for fast, low-latency CPU synthesis; structured JSON and tool steps
    /// always suppress thinking automatically.
    pub thinking: bool,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            url: "http://127.0.0.1:11434".to_string(),
            chat_model: "qwen2.5:3b".to_string(),
            embed_model: "nomic-embed-text".to_string(),
            fail_closed_on_private: true,
            thinking: false,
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

impl WhatsAppConnectorConfig {
    /// True when WhatsApp is enabled and explicitly opted into confirmed outbound sending (`read_only = false`).
    pub fn can_send(&self) -> bool {
        self.enabled && !self.read_only
    }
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlannerMode {
    /// Instant `<25ms` Tier-0 lookups; auto-plans complex, multi-step, analytical, or missed queries + `/plan`.
    #[default]
    Adaptive,
    /// Plans every non-trivial LLM turn via the blind cloud planner.
    Always,
    /// Only invokes the cloud planner when explicitly requested (`/plan` or `--plan`).
    Explicit,
    /// Never calls `agy`; uses local Ollama schema micro-planner only.
    LocalOnly,
    /// Disables planning completely.
    Off,
}

fn default_fast_planner_model() -> String {
    "Gemini 4 Hydrogen (Low)".to_string()
}

fn default_fallback_planner_model() -> String {
    "Gemini 4 Hydrogen (Medium)".to_string()
}

fn default_quota_cooldown_secs() -> u64 {
    900
}

/// Zero-PII blind cloud planner configuration (backed by a warm isolated `agy` worker in `omafind-d`,
/// with automatic local Ollama fallback whenever `--local` is active or `agy` is unavailable).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PlannerConfig {
    pub mode: PlannerMode,
    /// Fast low-latency `agy` model pre-warmed on daemon startup for adaptive & `/plan` turns (~3.9s warm).
    #[serde(default = "default_fast_planner_model")]
    pub fast_model: String,
    /// High-rigor `agy` model used when deep planning is requested (`/plan --high` or `--plan --deep`).
    pub model: String,
    /// Secondary `agy` model used when the primary planner model fails at the provider level
    /// (usage quota exhausted, rate-limited, model unavailable). Receives the exact same
    /// pseudonymized zero-PII prompt. Set to `""` to disable and fall straight back to local Ollama.
    #[serde(default = "default_fallback_planner_model")]
    pub fallback_model: String,
    /// After a quota/rate-limit error, skip the exhausted primary model for this many seconds and
    /// route planning directly to `fallback_model` (avoids paying a failed round-trip every turn).
    #[serde(default = "default_quota_cooldown_secs")]
    pub quota_cooldown_secs: u64,
    /// Per-plan timeout in seconds before falling back gracefully to local Ollama.
    pub timeout_secs: u64,
    /// Recycle the persistent warm `agy` planner session after this many turns.
    pub max_turns_per_session: usize,
    /// Shut down the idle warm `agy` planner process after this many seconds of inactivity.
    pub idle_ttl_secs: u64,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            mode: PlannerMode::Adaptive,
            fast_model: default_fast_planner_model(),
            model: "Gemini 4 Hydrogen (High)".to_string(),
            fallback_model: default_fallback_planner_model(),
            quota_cooldown_secs: default_quota_cooldown_secs(),
            timeout_secs: 45,
            max_turns_per_session: 16,
            idle_ttl_secs: 600,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteActionConfig {
    /// Short command slug invoked via `/run <name>` in WhatsApp `Me (Self)`.
    pub name: String,
    /// Human-readable description shown in `/help`.
    pub description: String,
    /// Executable path or binary name (executed directly via `execve`, never through `sh -c`).
    pub program: String,
    /// Fixed argument vector passed to `program`.
    pub args: Vec<String>,
    /// Allow extra whitespace-separated arguments after `/run <name> ...` (default `false`).
    pub allow_extra_args: bool,
    /// Optional working directory (`~` expanded); defaults to `[remote].default_cwd`.
    pub cwd: Option<String>,
    /// Optional per-action timeout override in seconds.
    pub timeout_secs: Option<u64>,
    /// Require 2-step `/ok <code>` confirmation before executing (default `true`; set `false` for read-only actions).
    #[serde(default = "default_true")]
    pub confirm: bool,
}

impl Default for RemoteActionConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            program: String::new(),
            args: Vec::new(),
            allow_extra_args: false,
            cwd: None,
            timeout_secs: None,
            confirm: true,
        }
    }
}

/// WhatsApp Workstation Command Centre configuration (`Me (Self)` cryptographic self-chat only).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteControlConfig {
    /// Master switch for the WhatsApp `Me (Self)` Command Centre.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Enable `/agy <task>` delegation to headless Antigravity CLI (2-step `/ok` gated).
    #[serde(default = "default_true")]
    pub enable_agy: bool,
    /// Run headless `/agy` tasks inside Antigravity's OS sandbox (`--sandbox --mode accept-edits`).
    #[serde(default = "default_true")]
    pub agy_sandbox: bool,
    /// Pass `--dangerously-skip-permissions` to `/agy` for fully autonomous unsandboxed runs (default `false`).
    pub agy_skip_permissions: bool,
    /// Default model for `/agy` tasks (empty uses `agy`'s configured default model).
    pub agy_model: String,
    /// Enable `/sh <cmd>` bounded shell execution (always 2-step `/ok` gated + desktop alert + audit log).
    #[serde(default = "default_true")]
    pub enable_shell: bool,
    /// Time-to-live in seconds for 2-step `/ok <code>` confirmation challenges (default 300s).
    pub confirm_ttl_secs: u64,
    /// Maximum age in seconds for an incoming live WhatsApp command stanza (prevents stale offline replay).
    pub max_command_age_secs: u64,
    /// Default execution timeout in seconds for `/run`, `/agy`, and `/sh` jobs.
    pub default_timeout_secs: u64,
    /// Default working directory for `/run`, `/agy`, and `/sh` (`~` expanded).
    pub default_cwd: String,
    /// Emit desktop notifications (`notify-send`) on mutating command challenges and executions.
    #[serde(default = "default_true")]
    pub notify_desktop: bool,
    /// User-defined named workstation automations invoked via `/run <name>`.
    pub actions: Vec<RemoteActionConfig>,
}

impl Default for RemoteControlConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            enable_agy: true,
            agy_sandbox: true,
            agy_skip_permissions: false,
            agy_model: String::new(),
            enable_shell: true,
            confirm_ttl_secs: 300,
            max_command_age_secs: 120,
            default_timeout_secs: 300,
            default_cwd: "~".into(),
            notify_desktop: true,
            actions: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OmafindConfig {
    pub privacy: PrivacyConfig,
    pub ollama: OllamaConfig,
    pub ai: AiConfig,
    pub planner: PlannerConfig,
    pub indexer: IndexerConfig,
    pub connectors: ConnectorsConfig,
    pub contacts: ContactsConfig,
    pub remote: RemoteControlConfig,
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
