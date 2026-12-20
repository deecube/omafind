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
    /// Optional larger local Ollama model for `/deep` / `Ctrl+R` / complex multi-source synthesis
    /// (e.g. `qwen3.5:4b` or `qwen2.5:7b`). Falls back cleanly to `chat_model` if unset or missing.
    #[serde(default)]
    pub deep_chat_model: Option<String>,
    pub embed_model: String,
    pub fail_closed_on_private: bool,
    /// Enable reasoning chains on thinking-capable Ollama models (e.g. `qwen3:*`, `qwen3.5:*`).
    /// Defaults to `false` for fast, low-latency CPU synthesis; structured JSON and tool steps
    /// always suppress thinking automatically.
    pub thinking: bool,
    /// Wall-clock budget (seconds) for long local schema-constrained drafting calls such as
    /// protocol `llm_draft` steps. CPU-only machines need minutes for a ~3k-token prompt plus a
    /// full email body, so this defaults to 240s. Clamped to 30..=900.
    pub draft_timeout_secs: u64,
    /// Ollama `keep_alive` duration for interactive chat models (e.g. `"5m"`, `"10m"`).
    /// Shorter values free multi-GB RAM sooner once idle on laptops.
    pub keep_alive: String,
    /// Ollama `keep_alive` duration for the embedding model (e.g. `"5m"`).
    pub embed_keep_alive: String,
    /// Optional `options.num_thread` cap passed to Ollama `/api/embed` requests so background
    /// embeddings never saturate every CPU core on laptops.
    pub embed_threads: Option<u32>,
    /// Items embedded per background pass per queue (messages, doc chunks, artifacts).
    pub bg_embed_batch_size: usize,
    /// Delay (seconds) between background embedding passes when backlog exists.
    pub bg_embed_interval_secs: u64,
    /// Minimum interactive idle period (seconds) before background embedding runs.
    pub bg_embed_idle_secs: u64,
    /// Defer background embedding whenever 1-minute load average exceeds `ratio * cpu_count`.
    pub bg_embed_max_load_ratio: f64,
    /// If `true`, pause background embedding entirely while discharging on battery.
    /// Even when `false`, discharging slows background embedding (2x interval, half batch)
    /// and pauses below 25% battery.
    pub bg_embed_pause_on_battery: bool,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            url: "http://127.0.0.1:11434".to_string(),
            chat_model: "qwen2.5:3b".to_string(),
            deep_chat_model: None,
            embed_model: "nomic-embed-text".to_string(),
            fail_closed_on_private: true,
            thinking: false,
            draft_timeout_secs: 240,
            keep_alive: "15m".to_string(),
            embed_keep_alive: "15m".to_string(),
            embed_threads: Some(2),
            bg_embed_batch_size: 2,
            bg_embed_interval_secs: 45,
            bg_embed_idle_secs: 45,
            bg_embed_max_load_ratio: 0.75,
            bg_embed_pause_on_battery: false,
        }
    }
}

impl OllamaConfig {
    /// Effective draft timeout, clamped to a sane range.
    pub fn draft_timeout(&self) -> u64 {
        self.draft_timeout_secs.clamp(30, 900)
    }

    pub fn effective_keep_alive(&self) -> &str {
        let s = self.keep_alive.trim();
        if s.is_empty() { "15m" } else { s }
    }

    pub fn effective_embed_keep_alive(&self) -> &str {
        let s = self.embed_keep_alive.trim();
        if s.is_empty() { "15m" } else { s }
    }

    pub fn effective_embed_threads(&self) -> Option<u32> {
        self.embed_threads.filter(|&n| n > 0).map(|n| n.clamp(1, 64))
    }

    pub fn effective_bg_embed_threads(&self) -> u32 {
        self.effective_embed_threads().unwrap_or(2)
    }

    pub fn bg_batch_size(&self) -> usize {
        self.bg_embed_batch_size.clamp(1, 16)
    }

    pub fn bg_interval_secs(&self) -> u64 {
        self.bg_embed_interval_secs.clamp(10, 600)
    }

    pub fn bg_idle_secs(&self) -> u64 {
        self.bg_embed_idle_secs.clamp(10, 600)
    }

    pub fn bg_max_load_ratio(&self) -> f64 {
        if self.bg_embed_max_load_ratio.is_finite() {
            self.bg_embed_max_load_ratio.clamp(0.1, 4.0)
        } else {
            0.75
        }
    }

    /// Selects `deep_chat_model` for deep/multi-source synthesis when configured and installed,
    /// otherwise falls back cleanly to `chat_model`.
    pub fn synth_model_for(&self, use_deep: bool, available_models: &[String]) -> &str {
        if use_deep {
            if let Some(deep) = self
                .deep_chat_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let present = available_models.iter().any(|m| {
                    m.eq_ignore_ascii_case(deep)
                        || m.strip_suffix(":latest")
                            .is_some_and(|base| base.eq_ignore_ascii_case(deep))
                });
                if present {
                    return deep;
                }
            }
        }
        self.chat_model.as_str()
    }

    /// Returns `true` for compact local models (`<= 3B` effective parameters) that benefit from
    /// tighter global prompt budgets on CPU-bound laptops.
    pub fn is_small_model(model: &str) -> bool {
        let low = model.trim().to_ascii_lowercase();
        [
            ":0.5b", ":1b", ":1.5b", ":1.7b", ":2b", ":2.7b", ":3b", "-2b", "-3b", ":e2b", "-e2b",
            "tiny", "mini",
        ]
        .iter()
        .any(|tag| low.contains(tag))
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
    /// Human name for the `From:` header and the deterministic sign-off on generated drafts
    /// (e.g. `"Alex Rivera"`). Empty = bare address, and no automatic sign-off.
    pub display_name: String,
    /// Optional full sign-off block appended to every generated draft body (overrides the
    /// default `"Best regards,\n<display_name>"`). Use `\n` for line breaks.
    pub signature: String,
    /// Mirror pending omafind email drafts into this account's IMAP Drafts folder so they show
    /// up in native mail apps (replaced on revision, removed when sent/discarded/expired).
    pub mirror_drafts: bool,
    /// File a copy of SMTP-sent mail into the IMAP Sent folder: `"auto"` (default; skipped for
    /// Gmail, whose SMTP already saves to Sent), `"always"`, or `"never"`.
    pub mirror_sent: String,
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
            display_name: String::new(),
            signature: String::new(),
            mirror_drafts: true,
            mirror_sent: "auto".into(),
        }
    }
}

impl EmailConnectorConfig {
    /// True when the provider's SMTP submission already files a copy in Sent (Gmail).
    pub fn provider_auto_saves_sent(&self) -> bool {
        let h = format!("{} {}", self.smtp_host, self.imap_host).to_ascii_lowercase();
        h.contains("gmail.com") || h.contains("googlemail.com")
    }

    /// Whether omafind should APPEND a copy of sent mail into the IMAP Sent folder.
    pub fn should_mirror_sent(&self) -> bool {
        match self.mirror_sent.trim().to_ascii_lowercase().as_str() {
            "always" | "true" | "yes" => true,
            "never" | "false" | "no" | "off" => false,
            _ => !self.provider_auto_saves_sent(),
        }
    }

    /// Deterministic sign-off appended to generated drafts (`None` when no identity configured).
    pub fn signoff_block(&self) -> Option<String> {
        let sig = self.signature.trim();
        if !sig.is_empty() {
            return Some(sig.replace("\\n", "\n"));
        }
        let name = self.display_name.trim();
        (!name.is_empty()).then(|| format!("Best regards,\n{name}"))
    }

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

/// Parses a comma- or semicolon-separated list of the user's own email addresses into
/// lowercase trimmed tokens (deduplicated while preserving order).
pub fn parse_own_email_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in raw.split([',', ';']) {
        let norm = part.trim().to_ascii_lowercase();
        if !norm.is_empty() && !out.iter().any(|x| x == &norm) {
            out.push(norm);
        }
    }
    out
}

/// Returns true if `addr` matches any address inside a comma/semicolon-separated `own_csv` list.
pub fn email_matches_own_list(addr: &str, own_csv: &str) -> bool {
    let target = addr.trim();
    if target.is_empty() {
        return false;
    }
    own_csv
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|own| target.eq_ignore_ascii_case(own))
}

/// Extracts `<account_name>` from canonical omafind email IDs formatted as `email:<account_name>:<rest>`.
pub fn extract_email_account_from_message_id(message_id: &str) -> Option<&str> {
    let rest = message_id.trim().strip_prefix("email:")?;
    let (acct, _) = rest.split_once(':')?;
    let acct = acct.trim();
    (!acct.is_empty()).then_some(acct)
}

fn sanitize_account_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch == '-' || ch == '.' || ch == ' ') && !out.is_empty() && !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ConnectorsConfig {
    /// Primary email account (kept under `[connectors.email]` for backwards compatibility).
    pub email: EmailConnectorConfig,
    /// Additional email accounts configured under `[[connectors.email_accounts]]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub email_accounts: Vec<EmailConnectorConfig>,
    pub whatsapp: WhatsAppConnectorConfig,
}

impl ConnectorsConfig {
    /// Returns all configured email accounts (primary `[connectors.email]` when configured,
    /// followed by `[[connectors.email_accounts]]`), deduplicated by `account_name`.
    pub fn all_email_accounts(&self) -> Vec<&EmailConnectorConfig> {
        let mut out = Vec::new();
        let primary_configured = self.email.enabled
            || !self.email.email_address.trim().is_empty()
            || !self.email.imap_host.trim().is_empty();
        if primary_configured {
            out.push(&self.email);
        }
        for acct in &self.email_accounts {
            if !out
                .iter()
                .any(|existing| existing.account_name.eq_ignore_ascii_case(&acct.account_name))
            {
                out.push(acct);
            }
        }
        out
    }

    /// Returns all enabled email accounts.
    pub fn enabled_email_accounts(&self) -> Vec<&EmailConnectorConfig> {
        self.all_email_accounts()
            .into_iter()
            .filter(|a| a.enabled)
            .collect()
    }

    /// True if at least one email account is enabled.
    pub fn has_enabled_email(&self) -> bool {
        self.email.enabled || self.email_accounts.iter().any(|a| a.enabled)
    }

    /// Returns all configured user email addresses across active/configured accounts
    /// (deduplicated case-insensitively, primary first).
    pub fn own_email_addresses(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for acct in self.all_email_accounts() {
            let addr = acct.email_address.trim();
            if !addr.is_empty() && !out.iter().any(|x| x.eq_ignore_ascii_case(addr)) {
                out.push(addr.to_string());
            }
        }
        out
    }

    /// Comma-separated list of all user email addresses for self-identity & reply checks.
    pub fn own_emails_csv(&self) -> String {
        self.own_email_addresses().join(", ")
    }

    /// Human-readable summary of enabled email addresses (e.g. `a@icloud.com, b@gmail.com`).
    pub fn email_display_summary(&self) -> Option<String> {
        let addrs: Vec<String> = self
            .enabled_email_accounts()
            .into_iter()
            .map(|a| a.email_address.trim())
            .filter(|a| !a.is_empty())
            .map(str::to_string)
            .collect();
        if addrs.is_empty() {
            let fallback: Vec<String> = self.own_email_addresses();
            (!fallback.is_empty()).then(|| fallback.join(", "))
        } else {
            Some(addrs.join(", "))
        }
    }

    /// Finds an email account by `account_name` or `email_address` (case-insensitive).
    pub fn find_email_account(&self, selector: &str) -> Option<&EmailConnectorConfig> {
        let sel = selector.trim();
        if sel.is_empty() {
            return None;
        }
        self.all_email_accounts().into_iter().find(|a| {
            a.account_name.eq_ignore_ascii_case(sel) || a.email_address.eq_ignore_ascii_case(sel)
        })
    }

    /// Resolves which enabled email account should send a draft:
    /// 1. Explicit account selector (if provided)
    /// 2. The account encoded in `reply_to_message_id` (`email:<account_name>:...`)
    /// 3. First enabled account with `allow_send = true` (falling back to first enabled account).
    pub fn resolve_send_account(
        &self,
        reply_to_message_id: Option<&str>,
        explicit_account: Option<&str>,
    ) -> Option<&EmailConnectorConfig> {
        let enabled = self.enabled_email_accounts();
        if enabled.is_empty() {
            return None;
        }
        if let Some(sel) = explicit_account.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(found) = enabled.iter().copied().find(|a| {
                a.account_name.eq_ignore_ascii_case(sel)
                    || a.email_address.eq_ignore_ascii_case(sel)
            }) {
                return Some(found);
            }
        }
        if let Some(reply_acct) = reply_to_message_id.and_then(extract_email_account_from_message_id)
        {
            if let Some(found) = enabled
                .iter()
                .copied()
                .find(|a| a.account_name.eq_ignore_ascii_case(reply_acct))
            {
                return Some(found);
            }
        }
        enabled
            .iter()
            .copied()
            .find(|a| a.allow_send)
            .or_else(|| enabled.into_iter().next())
    }

    /// Derives a unique `account_name` slug for a new email account based on provider hint or email domain.
    pub fn derive_unique_account_name(&self, provider_hint: &str, email_address: &str) -> String {
        let mut base = sanitize_account_slug(provider_hint);
        if base.is_empty() || base == "custom" {
            let domain_part = email_address
                .trim()
                .split_once('@')
                .map(|(_, d)| d.split('.').next().unwrap_or(d))
                .unwrap_or("email");
            base = sanitize_account_slug(domain_part);
        }
        if base.is_empty() || base == "primary" {
            base = "email".into();
        }
        let existing: Vec<String> = self
            .all_email_accounts()
            .into_iter()
            .map(|a| a.account_name.to_ascii_lowercase())
            .collect();
        if !existing.contains(&base) {
            return base;
        }
        if let Some((local, _)) = email_address.trim().split_once('@') {
            let local_slug = sanitize_account_slug(local);
            if !local_slug.is_empty() {
                let candidate = format!("{base}-{local_slug}");
                if !existing.contains(&candidate) {
                    return candidate;
                }
            }
        }
        for n in 2..=99 {
            let candidate = format!("{base}-{n}");
            if !existing.contains(&candidate) {
                return candidate;
            }
        }
        format!("{base}-extra")
    }

    /// Inserts or updates an email account while preserving existing accounts and their `account_name`s.
    /// Returns the final `account_name` under which credentials should be stored.
    pub fn upsert_email_account(
        &mut self,
        mut acct: EmailConnectorConfig,
        provider_hint: &str,
        explicit_account: Option<&str>,
    ) -> String {
        let explicit_slug = explicit_account
            .map(sanitize_account_slug)
            .filter(|s| !s.is_empty());

        let primary_configured = self.email.enabled
            || !self.email.email_address.trim().is_empty()
            || !self.email.imap_host.trim().is_empty();

        // 1. Match existing primary slot by explicit account_name or email address.
        let matches_primary = primary_configured
            && (explicit_slug
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case(&self.email.account_name))
                || (!acct.email_address.trim().is_empty()
                    && self
                        .email
                        .email_address
                        .eq_ignore_ascii_case(acct.email_address.trim())));
        if matches_primary {
            acct.account_name = self.email.account_name.clone();
            self.email = acct;
            return self.email.account_name.clone();
        }

        // 2. Match existing extra account slot by explicit account_name or email address.
        if let Some(existing) = self.email_accounts.iter_mut().find(|e| {
            explicit_slug
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case(&e.account_name))
                || (!acct.email_address.trim().is_empty()
                    && e.email_address
                        .eq_ignore_ascii_case(acct.email_address.trim()))
        }) {
            acct.account_name = existing.account_name.clone();
            *existing = acct;
            return existing.account_name.clone();
        }

        // 3. Brand-new setup with no accounts yet -> populate `[connectors.email]`.
        if !primary_configured && self.email_accounts.is_empty() {
            acct.account_name = explicit_slug.unwrap_or_else(|| "primary".into());
            self.email = acct;
            return self.email.account_name.clone();
        }

        // 4. Add as an additional account under `[[connectors.email_accounts]]`.
        let final_name = explicit_slug.unwrap_or_else(|| {
            self.derive_unique_account_name(provider_hint, &acct.email_address)
        });
        acct.account_name = final_name.clone();
        self.email_accounts.push(acct);
        final_name
    }

    /// Removes or disables a single email account selected by `account_name` or `email_address`.
    /// When `selector` is `None`, succeeds only if exactly one account is configured.
    pub fn remove_email_account(
        &mut self,
        selector: Option<&str>,
    ) -> Result<EmailConnectorConfig, String> {
        let configured: Vec<(String, String)> = self
            .all_email_accounts()
            .into_iter()
            .map(|a| (a.account_name.clone(), a.email_address.clone()))
            .collect();
        if configured.is_empty() {
            return Err("No email accounts are currently configured.".into());
        }
        let target = match selector.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sel) => sel.to_string(),
            None if configured.len() == 1 => configured[0].0.clone(),
            None => {
                let list = configured
                    .iter()
                    .map(|(n, addr)| format!("{n} ({addr})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "Multiple email accounts are configured ({list}). Specify one: `omafind auth remove-email <account|email>`"
                ));
            }
        };

        if let Some(pos) = self.email_accounts.iter().position(|a| {
            a.account_name.eq_ignore_ascii_case(&target)
                || a.email_address.eq_ignore_ascii_case(&target)
        }) {
            return Ok(self.email_accounts.remove(pos));
        }

        if self.email.account_name.eq_ignore_ascii_case(&target)
            || self.email.email_address.eq_ignore_ascii_case(&target)
        {
            let removed = self.email.clone();
            self.email.enabled = false;
            self.email.email_address.clear();
            self.email.imap_host.clear();
            self.email.smtp_host.clear();
            return Ok(removed);
        }

        Err(format!("No configured email account matched '{target}'."))
    }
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
    "gemini-4-neon-low".to_string()
}

fn default_fallback_planner_model() -> String {
    "claude-opus-5-5-low".to_string()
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
            model: "gemini-4-neon-high".to_string(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_account_upsert_routing_and_removal_preserve_primary() {
        let mut connectors = ConnectorsConfig::default();

        // 1. First account populates `[connectors.email]` as `primary`.
        let mut icloud = EmailConnectorConfig::default();
        icloud.apply_provider_preset("icloud");
        icloud.enabled = true;
        icloud.email_address = "alice@icloud.com".into();
        let icloud_name = connectors.upsert_email_account(icloud, "icloud", None);
        assert_eq!(icloud_name, "primary");
        assert_eq!(connectors.enabled_email_accounts().len(), 1);

        // 2. Adding Gmail appends under `email_accounts` as `gmail`, keeping iCloud intact.
        let mut gmail = EmailConnectorConfig::default();
        gmail.apply_provider_preset("gmail");
        gmail.enabled = true;
        gmail.email_address = "alice.work@gmail.com".into();
        let gmail_name = connectors.upsert_email_account(gmail, "gmail", None);
        assert_eq!(gmail_name, "gmail");
        assert_eq!(connectors.enabled_email_accounts().len(), 2);
        assert_eq!(
            connectors.email_display_summary().as_deref(),
            Some("alice@icloud.com, alice.work@gmail.com")
        );

        // 3. Re-adding Gmail updates in place without duplicating.
        let mut gmail_updated = EmailConnectorConfig::default();
        gmail_updated.apply_provider_preset("gmail");
        gmail_updated.enabled = true;
        gmail_updated.email_address = "ALICE.WORK@GMAIL.COM".into();
        let updated_name = connectors.upsert_email_account(gmail_updated, "gmail", None);
        assert_eq!(updated_name, "gmail");
        assert_eq!(connectors.enabled_email_accounts().len(), 2);

        // 4. Reply routing dispatches replies through the matching account.
        let reply_gmail = connectors
            .resolve_send_account(Some("email:gmail:<abc@mail.gmail.com>"), None)
            .expect("gmail send account");
        assert_eq!(reply_gmail.account_name, "gmail");
        let reply_icloud = connectors
            .resolve_send_account(Some("email:primary:<xyz@icloud.com>"), None)
            .expect("icloud send account");
        assert_eq!(reply_icloud.account_name, "primary");
        let compose_default = connectors
            .resolve_send_account(None, None)
            .expect("default send account");
        assert_eq!(compose_default.account_name, "primary");

        // 5. Own-email matching recognizes both accounts.
        let own_csv = connectors.own_emails_csv();
        assert!(email_matches_own_list("alice@icloud.com", &own_csv));
        assert!(email_matches_own_list("alice.work@gmail.com", &own_csv));
        assert!(!email_matches_own_list("bob@example.com", &own_csv));

        // 6. TOML round-trip preserves both accounts cleanly.
        let cfg = OmafindConfig {
            connectors: connectors.clone(),
            ..Default::default()
        };
        let encoded = toml::to_string_pretty(&cfg).expect("serialize toml");
        let decoded: OmafindConfig = toml::from_str(&encoded).expect("deserialize toml");
        assert_eq!(decoded.connectors.enabled_email_accounts().len(), 2);

        // 7. Ambiguous remove errors; targeted remove deletes only Gmail and keeps iCloud.
        assert!(connectors.remove_email_account(None).is_err());
        let removed = connectors
            .remove_email_account(Some("gmail"))
            .expect("remove gmail");
        assert_eq!(removed.account_name, "gmail");
        assert_eq!(connectors.enabled_email_accounts().len(), 1);
        assert_eq!(
            connectors.enabled_email_accounts()[0].email_address,
            "alice@icloud.com"
        );
    }
}
