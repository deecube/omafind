//! Credential & AI provider auth commands in `omafind-cli` (`add-ai`, `remove-*`, `status`),
//! delegating IMAP/WhatsApp interactive pairing (`add-email`, `add-whatsapp`) to `omafind-d`.

use clap::{Subcommand, ValueEnum};
use omafind_core::config::{load_or_init_config, save_config};
use omafind_core::paths::whatsapp_db_path;
use omafind_core::vault::SecretVault;
use std::io::{self, BufRead, Write};
use std::os::fd::AsRawFd;
use std::process::Command;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum AiProviderArg {
    Groq,
    Openai,
    Ollama,
}

impl AiProviderArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Groq => "groq",
            Self::Openai => "openai",
            Self::Ollama => "ollama",
        }
    }
}

#[derive(Subcommand)]
pub enum AuthSubcommand {
    /// Configure & verify email credentials (IMAP/SMTP) via `omafind-d`
    #[command(trailing_var_arg = true, allow_hyphen_values = true)]
    AddEmail { args: Vec<String> },
    /// Link a read-only WhatsApp Multi-Device session via `omafind-d`
    #[command(trailing_var_arg = true, allow_hyphen_values = true)]
    AddWhatsapp { args: Vec<String> },
    /// Configure Cloud AI (Groq/OpenAI) & Tavily web-search API keys in Secret Service
    AddAi {
        #[arg(long, value_enum)]
        provider: Option<AiProviderArg>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Show configured connectors, AI providers, and whether secrets/sessions exist
    Status,
    /// Disable an email account and remove its saved credentials from Secret Service
    RemoveEmail {
        /// Account label or email address (required when multiple accounts are configured)
        account: Option<String>,
    },
    /// Disable WhatsApp connector and remove local linked session database
    RemoveWhatsapp,
    /// Remove stored Cloud AI & Tavily API keys from Secret Service
    RemoveAi,
}

/// RAII guard restoring terminal `ECHO` flag unconditionally on drop.
struct EchoOffGuard {
    fd: i32,
    original: libc::termios,
}

impl EchoOffGuard {
    fn new(fd: i32) -> io::Result<Self> {
        let mut term: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut term) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let original = term;
        term.c_lflag &= !libc::ECHO;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &term) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd, original })
    }
}

impl Drop for EchoOffGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSANOW, &self.original);
        }
    }
}

fn prompt_secret(prompt: &str, allow_empty: bool) -> Result<String, String> {
    let mut tty = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/tty")
        .map_err(|e| format!("Cannot open /dev/tty for hidden input ({e})."))?;

    write!(tty, "{prompt}: ").map_err(|e| e.to_string())?;
    tty.flush().map_err(|e| e.to_string())?;

    let _guard = EchoOffGuard::new(tty.as_raw_fd())
        .map_err(|e| format!("Failed disabling terminal echo: {e}"))?;

    let mut reader = io::BufReader::new(&tty);
    let mut secret = String::new();
    let res = reader.read_line(&mut secret);
    drop(_guard);
    let _ = writeln!(tty);

    res.map_err(|e| format!("Failed reading secret from /dev/tty: {e}"))?;
    let trimmed = secret.trim().to_string();
    if trimmed.is_empty() && !allow_empty {
        return Err("Secret value cannot be empty".into());
    }
    Ok(trimmed)
}

fn try_restart_daemon() {
    let _ = Command::new("systemctl")
        .args(["--user", "try-restart", "omafind-d.service"])
        .status();
}

pub async fn run_auth_command(sub: AuthSubcommand) -> Result<(), String> {
    match sub {
        AuthSubcommand::AddEmail { args } => {
            let mut full = vec!["auth".to_string(), "add-email".to_string()];
            full.extend(args);
            crate::delegate_to_daemon_bin(&full)
        }
        AuthSubcommand::AddWhatsapp { args } => {
            let mut full = vec!["auth".to_string(), "add-whatsapp".to_string()];
            full.extend(args);
            crate::delegate_to_daemon_bin(&full)
        }
        AuthSubcommand::AddAi {
            provider,
            model,
            base_url,
        } => add_ai(provider, model, base_url).await,
        AuthSubcommand::Status => show_auth_status().await,
        AuthSubcommand::RemoveEmail { account } => remove_email(account).await,
        AuthSubcommand::RemoveWhatsapp => remove_whatsapp(),
        AuthSubcommand::RemoveAi => remove_ai().await,
    }
}

pub async fn add_ai(
    provider: Option<AiProviderArg>,
    model: Option<String>,
    base_url: Option<String>,
) -> Result<(), String> {
    let mut cfg = load_or_init_config()?;
    if let Some(p) = provider {
        cfg.ai.provider = p.as_str().to_string();
        match p {
            AiProviderArg::Groq => {
                cfg.ai.base_url = "https://api.groq.com/openai/v1".into();
                if model.is_none() {
                    cfg.ai.model = "llama-3.3-70b-versatile".into();
                }
            }
            AiProviderArg::Openai => {
                cfg.ai.base_url = "https://api.openai.com/v1".into();
                if model.is_none() {
                    cfg.ai.model = "gpt-4o-mini".into();
                }
            }
            AiProviderArg::Ollama => {}
        }
    }
    if let Some(m) = model {
        cfg.ai.model = m;
    }
    if let Some(u) = base_url {
        cfg.ai.base_url = u;
    }

    let vault = SecretVault::Keyring;
    let tavily = prompt_secret("Tavily API Key (leave blank to skip/keep)", true)?;
    if !tavily.is_empty() {
        vault.store_ai_key("tavily_api_key", &tavily).await?;
        println!("[omafind] Stored Tavily API key in Secret Service.");
    }

    if cfg.ai.provider == "openai" {
        let key = prompt_secret("OpenAI API Key (leave blank to skip/keep)", true)?;
        if !key.is_empty() {
            vault.store_ai_key("openai_api_key", &key).await?;
            println!("[omafind] Stored OpenAI API key in Secret Service.");
        }
    } else if cfg.ai.provider == "groq" {
        let key = prompt_secret("Groq API Key (leave blank to skip/keep)", true)?;
        if !key.is_empty() {
            vault.store_ai_key("groq_api_key", &key).await?;
            println!("[omafind] Stored Groq API key in Secret Service.");
        }
    }

    save_config(&cfg)?;
    println!(
        "[omafind] Saved AI config (provider={}, model={}).",
        cfg.ai.provider, cfg.ai.model
    );
    Ok(())
}

async fn show_auth_status() -> Result<(), String> {
    let cfg = load_or_init_config()?;
    let email_accounts = cfg.connectors.all_email_accounts();
    let wc = &cfg.connectors.whatsapp;
    let vault = SecretVault::Keyring;
    let ai_creds = vault.load_ai_credentials().await;

    if email_accounts.is_empty() {
        println!("Email connectors: (none configured)");
    } else {
        println!("Email connectors ({}):", email_accounts.len());
        for ec in email_accounts {
            let has_email_creds = vault
                .load_email_credentials(&ec.account_name)
                .await
                .ok()
                .flatten()
                .is_some();
            println!("  [{}]", ec.account_name);
            println!("    enabled:     {}", ec.enabled);
            println!(
                "    address:     {}",
                if ec.email_address.is_empty() {
                    "(unset)"
                } else {
                    &ec.email_address
                }
            );
            println!("    IMAP:        {}:{}", ec.imap_host, ec.imap_port);
            println!(
                "    SMTP:        {}:{} ({:?})",
                ec.smtp_host, ec.smtp_port, ec.smtp_security
            );
            println!("    sensitivity: {}", ec.sensitivity.as_str());
            println!(
                "    keyring:     {}",
                if has_email_creds {
                    "stored in Secret Service"
                } else {
                    "missing"
                }
            );
        }
    }

    println!("WhatsApp connector:");
    println!("  enabled:     {}", wc.enabled);
    println!("  read_only:   {}", wc.read_only);
    println!("  sensitivity: {}", wc.sensitivity.as_str());
    println!(
        "  session_db:  {} ({})",
        whatsapp_db_path().display(),
        if whatsapp_db_path().exists() {
            "linked"
        } else {
            "unlinked"
        }
    );

    println!("AI & Web Search:");
    println!("  provider:    {} ({})", cfg.ai.provider, cfg.ai.model);
    println!(
        "  tavily key:  {}",
        if ai_creds.tavily_api_key.is_some() {
            "configured"
        } else {
            "missing"
        }
    );
    println!(
        "  cloud key:   {}",
        if ai_creds.api_key_for_provider(&cfg.ai.provider).is_some() {
            "configured"
        } else {
            "missing (local Ollama fallback)"
        }
    );
    Ok(())
}

async fn remove_email(account: Option<String>) -> Result<(), String> {
    let mut cfg = load_or_init_config()?;
    let removed_acct = cfg.connectors.remove_email_account(account.as_deref())?;
    save_config(&cfg)?;
    let removed = SecretVault::Keyring
        .delete_account_secrets("email", &removed_acct.account_name)
        .await?;
    println!(
        "[omafind] Removed email account '{}' ({}) and deleted {removed} keyring item(s).",
        removed_acct.account_name, removed_acct.email_address
    );
    try_restart_daemon();
    Ok(())
}

fn remove_whatsapp() -> Result<(), String> {
    let mut cfg = load_or_init_config()?;
    cfg.connectors.whatsapp.enabled = false;
    save_config(&cfg)?;
    let wa_db = whatsapp_db_path();
    for suffix in ["", "-wal", "-shm"] {
        let candidate = std::path::PathBuf::from(format!("{}{suffix}", wa_db.display()));
        if candidate.exists() {
            let _ = std::fs::remove_file(&candidate);
        }
    }
    println!("[omafind] Disabled WhatsApp connector and removed local session store.");
    try_restart_daemon();
    Ok(())
}

async fn remove_ai() -> Result<(), String> {
    let removed = SecretVault::Keyring.delete_ai_keys().await?;
    println!("[omafind] Removed {removed} AI/Tavily keyring item(s).");
    Ok(())
}
