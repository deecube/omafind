//! `omafind-d`: Dedicated background knowledge daemon and connector pairing binary
//! (IMAP/SMTP + optional WhatsApp Multi-Device).

use clap::{Parser, Subcommand, ValueEnum};
use omafind_connectors::email::sync::sync_email_account;
use omafind_connectors::email::transport::verify_imap_login;
use omafind_connectors::whatsapp::pair_whatsapp_interactive;
use omafind_core::config::{
    load_or_init_config, save_config, EmailConnectorConfig, SmtpSecurity,
};
use omafind_core::db::IndexDb;
use omafind_core::paths::{db_path, socket_path, whatsapp_db_path};
use omafind_core::policy::Sensitivity;
use omafind_core::vault::{EmailCredentials, SecretVault};
use omafind_daemon::{full_scan_with_options, run_daemon, DaemonState};
use std::io::{self, BufRead, Write};
use std::os::fd::AsRawFd;
use std::process::Command;
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(name = "omafind-d", version, about = "omafind background daemon & connector engine")]
struct DaemonCli {
    #[command(subcommand)]
    command: Option<DaemonCommands>,
}

#[derive(Subcommand)]
enum DaemonCommands {
    /// Run the Unix-socket knowledge daemon (default when invoked with no subcommand)
    Daemon,
    /// Run an offline local filesystem reindex directly
    Reindex {
        #[arg(long)]
        messages: bool,
        #[arg(long)]
        json: bool,
    },
    /// Run an offline incremental IMAP email sync directly
    Sync {
        #[arg(long)]
        json: bool,
    },
    /// Configure & verify connector credentials (IMAP/SMTP and WhatsApp QR pairing)
    Auth {
        #[command(subcommand)]
        sub: ConnectorAuthSub,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EmailProviderArg {
    Gmail,
    Fastmail,
    Icloud,
    Outlook,
    Office365,
    ProtonBridge,
    Proton,
    Custom,
}

impl EmailProviderArg {
    fn as_preset(self) -> &'static str {
        match self {
            Self::Gmail => "gmail",
            Self::Fastmail => "fastmail",
            Self::Icloud => "icloud",
            Self::Outlook => "outlook",
            Self::Office365 => "office365",
            Self::ProtonBridge => "proton-bridge",
            Self::Proton => "proton",
            Self::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SensitivityArg {
    Public,
    Workspace,
    PrivateLocal,
}

impl From<SensitivityArg> for Sensitivity {
    fn from(arg: SensitivityArg) -> Self {
        match arg {
            SensitivityArg::Public => Self::Public,
            SensitivityArg::Workspace => Self::Workspace,
            SensitivityArg::PrivateLocal => Self::PrivateLocal,
        }
    }
}

#[derive(Subcommand)]
enum ConnectorAuthSub {
    AddEmail {
        #[arg(long, value_enum, default_value_t = EmailProviderArg::Custom)]
        provider: EmailProviderArg,
        #[arg(long)]
        email: Option<String>,
        #[arg(long)]
        username: Option<String>,
        #[arg(long)]
        imap_host: Option<String>,
        #[arg(long)]
        imap_port: Option<u16>,
        #[arg(long)]
        smtp_host: Option<String>,
        #[arg(long)]
        smtp_port: Option<u16>,
        #[arg(long)]
        starttls: Option<bool>,
        #[arg(long)]
        password_stdin: bool,
        #[arg(long, value_enum, default_value_t = SensitivityArg::PrivateLocal)]
        sensitivity: SensitivityArg,
    },
    AddWhatsapp {
        #[arg(long)]
        phone: Option<String>,
        #[arg(long, default_value_t = 0)]
        sync_days: u32,
        #[arg(long, value_enum, default_value_t = SensitivityArg::PrivateLocal)]
        sensitivity: SensitivityArg,
    },
}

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

fn prompt_line(label: &str, default_val: Option<&str>) -> Result<String, String> {
    if let Some(def) = default_val.filter(|s| !s.is_empty()) {
        print!("{label} [{def}]: ");
    } else {
        print!("{label}: ");
    }
    io::stdout().flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    io::stdin()
        .read_line(&mut line)
        .map_err(|e| format!("Failed reading input: {e}"))?;
    let trimmed = line.trim().to_string();
    if trimmed.is_empty() {
        if let Some(def) = default_val {
            return Ok(def.to_string());
        }
    }
    Ok(trimmed)
}

fn prompt_secret(prompt: &str) -> Result<String, String> {
    let mut tty = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/tty")
        .map_err(|e| format!("Cannot open /dev/tty ({e}); pass --password-stdin instead."))?;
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
    if trimmed.is_empty() {
        return Err("Password cannot be empty".into());
    }
    Ok(trimmed)
}

fn try_restart_daemon() {
    let _ = Command::new("systemctl")
        .args(["--user", "try-restart", "omafind-d.service"])
        .status();
}

#[allow(clippy::too_many_arguments)]
async fn handle_add_email(
    provider: EmailProviderArg,
    email: Option<String>,
    username: Option<String>,
    imap_host: Option<String>,
    imap_port: Option<u16>,
    smtp_host: Option<String>,
    smtp_port: Option<u16>,
    starttls: Option<bool>,
    password_stdin: bool,
    sensitivity: Sensitivity,
) -> Result<(), String> {
    let mut cfg = load_or_init_config()?;
    let mut email_cfg: EmailConnectorConfig = cfg.connectors.email.clone();
    let preset = provider.as_preset();
    if preset != "custom" {
        email_cfg.apply_provider_preset(preset);
    }

    let email_address = match email {
        Some(v) => v,
        None => prompt_line(
            "Email address",
            (!email_cfg.email_address.is_empty()).then_some(&email_cfg.email_address),
        )?,
    };
    if email_address.trim().is_empty() {
        return Err("Email address is required".into());
    }
    email_cfg.email_address = email_address.trim().to_string();
    email_cfg.username = match username {
        Some(v) => v,
        None if preset != "custom" => email_cfg.email_address.clone(),
        None => prompt_line("IMAP/SMTP username", Some(&email_cfg.email_address))?,
    };
    if let Some(h) = imap_host {
        email_cfg.imap_host = h;
    } else if email_cfg.imap_host.is_empty() {
        email_cfg.imap_host = prompt_line("IMAP host (e.g. imap.fastmail.com)", None)?;
    }
    if let Some(p) = imap_port {
        email_cfg.imap_port = p;
    }
    if let Some(h) = smtp_host {
        email_cfg.smtp_host = h;
    } else if email_cfg.smtp_host.is_empty() {
        email_cfg.smtp_host = prompt_line("SMTP host (e.g. smtp.fastmail.com)", None)?;
    }
    if let Some(p) = smtp_port {
        email_cfg.smtp_port = p;
    }
    if let Some(use_st) = starttls {
        email_cfg.smtp_security = if use_st {
            SmtpSecurity::Starttls
        } else {
            SmtpSecurity::Tls
        };
    }
    email_cfg.sensitivity = sensitivity;
    email_cfg.enabled = true;

    let password = if password_stdin {
        let mut buf = String::new();
        io::stdin()
            .lock()
            .read_line(&mut buf)
            .map_err(|e| format!("Failed reading stdin password: {e}"))?;
        let trimmed = buf.trim().to_string();
        if trimmed.is_empty() {
            return Err("Password cannot be empty".into());
        }
        trimmed
    } else {
        prompt_secret("IMAP/SMTP password or app password (hidden)")?
    };

    if email_cfg.smtp_username.trim().is_empty() {
        email_cfg.smtp_username = email_cfg.email_address.clone();
    }

    let creds = EmailCredentials {
        imap_password: password.clone(),
        smtp_password: password,
    };

    println!(
        "[omafind] Verifying IMAP TLS login to {}:{} (user: {})...",
        email_cfg.imap_host, email_cfg.imap_port, email_cfg.username
    );
    let folders = match verify_imap_login(&email_cfg, &creds).await {
        Ok(f) => f,
        Err(first_err) => {
            if email_cfg.imap_host == "imap.mail.me.com" {
                if let Some(local) = email_cfg
                    .username
                    .split('@')
                    .next()
                    .filter(|l| !l.is_empty() && *l != email_cfg.username)
                {
                    println!("[omafind] Retrying iCloud IMAP login with local-part '{local}'...");
                    email_cfg.username = local.to_string();
                    verify_imap_login(&email_cfg, &creds)
                        .await
                        .map_err(|_| format!("{first_err}\n  Hint for iCloud: use an App-Specific Password from account.apple.com."))?
                } else {
                    return Err(format!("{first_err}\n  Hint for iCloud: verify your App-Specific Password at account.apple.com."));
                }
            } else {
                return Err(format!("{first_err}\n  Hint: if 2FA is enabled, generate an App-Specific Password."));
            }
        }
    };
    println!("[omafind] IMAP authenticated cleanly (folders: {}).", folders.join(", "));

    SecretVault::Keyring
        .store_email_credentials(&email_cfg.account_name, &creds)
        .await?;
    cfg.connectors.email = email_cfg;
    save_config(&cfg)?;
    println!("[omafind] Saved credentials in Secret Service and ~/.config/omafind/config.toml.");
    try_restart_daemon();
    Ok(())
}

#[tokio::main]
async fn main() {
    let cli = DaemonCli::parse();
    let res = match cli.command {
        None | Some(DaemonCommands::Daemon) => match load_or_init_config() {
            Ok(cfg) => run_daemon(cfg, db_path(), socket_path()).await,
            Err(e) => Err(e),
        },
        Some(DaemonCommands::Reindex { messages, json }) => (|| -> Result<(), String> {
            let cfg = load_or_init_config()?;
            let db_file = db_path();
            let db = IndexDb::open(&db_file)?;
            let state = DaemonState::new(cfg, db, db_file, SecretVault::Keyring)?;
            let summary = full_scan_with_options(&state, messages)?;
            if json {
                println!("{}", serde_json::to_string(&summary).map_err(|e| e.to_string())?);
            } else {
                println!(
                    "Reindexed in {}ms: {} updated, {} unchanged, {} removed",
                    summary.duration_ms, summary.indexed, summary.skipped, summary.removed
                );
            }
            Ok(())
        })(),
        Some(DaemonCommands::Sync { json }) => async {
            let cfg = load_or_init_config()?;
            if !cfg.connectors.email.enabled {
                return Err("Email connector is disabled (run: omafind auth add-email)".into());
            }
            let creds = SecretVault::Keyring
                .load_email_credentials(&cfg.connectors.email.account_name)
                .await?
                .ok_or_else(|| "No email credentials stored in Secret Service".to_string())?;
            let db = Mutex::new(IndexDb::open(&db_path())?);
            let summary = sync_email_account(&cfg.connectors.email, &creds, &db).await?;
            if json {
                println!("{}", serde_json::to_string(&summary).map_err(|e| e.to_string())?);
            } else {
                println!(
                    "Synced {} folder(s) in {}ms ({} messages upserted)",
                    summary.folders_synced, summary.duration_ms, summary.messages_upserted
                );
            }
            Ok(())
        }
        .await,
        Some(DaemonCommands::Auth { sub }) => match sub {
            ConnectorAuthSub::AddEmail {
                provider,
                email,
                username,
                imap_host,
                imap_port,
                smtp_host,
                smtp_port,
                starttls,
                password_stdin,
                sensitivity,
            } => {
                handle_add_email(
                    provider,
                    email,
                    username,
                    imap_host,
                    imap_port,
                    smtp_host,
                    smtp_port,
                    starttls,
                    password_stdin,
                    sensitivity.into(),
                )
                .await
            }
            ConnectorAuthSub::AddWhatsapp {
                phone,
                sync_days,
                sensitivity,
            } => async {
                let mut cfg = load_or_init_config()?;
                cfg.connectors.whatsapp.enabled = true;
                cfg.connectors.whatsapp.read_only = true;
                cfg.connectors.whatsapp.sync_days = sync_days;
                cfg.connectors.whatsapp.sensitivity = sensitivity.into();
                let db_arc = Arc::new(Mutex::new(IndexDb::open(&db_path())?));
                let wa_db = whatsapp_db_path();
                let initial =
                    pair_whatsapp_interactive(&wa_db, phone, Some(db_arc), &cfg.connectors.whatsapp)
                        .await?;
                save_config(&cfg)?;
                println!("[omafind] WhatsApp linked ({initial} initial messages indexed).");
                try_restart_daemon();
                Ok(())
            }
            .await,
        },
    };

    if let Err(err) = res {
        eprintln!("[omafind-d] error: {err}");
        std::process::exit(1);
    }
}
