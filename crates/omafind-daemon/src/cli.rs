//! CLI entrypoint for `omafind-d`, compiled once inside `libomafind_daemon` so the thin
//! `omafind-d` binary wrapper never re-monomorphizes daemon/connector async state machines.

use crate::{full_scan_with_options, run_daemon, DaemonState};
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
use std::io::{self, BufRead, Write};
use std::os::fd::AsRawFd;
use std::process::Command;
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(
    name = "omafind-d",
    version,
    about = "omafind background daemon & connector engine"
)]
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
        #[arg(long, value_enum)]
        provider: Option<EmailProviderArg>,
        /// Optional short account label (e.g. `gmail`, `work`). Auto-derived if omitted.
        #[arg(long)]
        account: Option<String>,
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
        /// Enable confirmed outbound WhatsApp drafts and `Me (Self)` Command Centre (`read_only = false`)
        #[arg(long, conflicts_with = "read_only")]
        enable_send: bool,
        /// Keep WhatsApp passive/read-only without prompting (`read_only = true`)
        #[arg(long, conflicts_with = "enable_send")]
        read_only: bool,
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

fn prompt_yes_no(question: &str, default_yes: bool) -> bool {
    let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
    print!("{question} {hint}: ");
    if io::stdout().flush().is_err() {
        return default_yes;
    }
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return default_yes;
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "" => default_yes,
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default_yes,
    }
}

fn parse_provider_input(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gmail" | "google" => "gmail",
        "fastmail" => "fastmail",
        "icloud" | "apple" => "icloud",
        "outlook" | "office365" | "microsoft" => "outlook",
        "proton" | "proton-bridge" | "protonmail" => "proton-bridge",
        _ => "custom",
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_add_email(
    provider: Option<EmailProviderArg>,
    account: Option<String>,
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
    let mut email_cfg = EmailConnectorConfig::default();
    let preset: &'static str = match provider {
        Some(p) => p.as_preset(),
        None if imap_host.is_some() => "custom",
        None => {
            let chosen = prompt_line(
                "Email provider [gmail / fastmail / icloud / outlook / proton-bridge / custom]",
                Some("gmail"),
            )?;
            parse_provider_input(&chosen)
        }
    };
    if preset != "custom" {
        email_cfg.apply_provider_preset(preset);
    }

    let email_address = match email {
        Some(v) => v,
        None => prompt_line("Email address", None)?,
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

    let raw_password = if password_stdin {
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
        match preset {
            "gmail" => println!(
                "  Hint: Gmail requires 2-Step Verification + a 16-char App Password (myaccount.google.com/apppasswords). Spaces are stripped automatically."
            ),
            "icloud" => println!(
                "  Hint: iCloud requires an App-Specific Password from account.apple.com."
            ),
            "proton-bridge" => println!(
                "  Hint: Use the IMAP/SMTP password shown inside your local Proton Mail Bridge app."
            ),
            _ => {}
        }
        prompt_secret("IMAP/SMTP password or app password (hidden)")?
    };

    // Google displays App Passwords grouped in 4s (`abcd efgh ijkl mnop`); strip whitespace cleanly.
    let password = if preset == "gmail" || email_cfg.imap_host.eq_ignore_ascii_case("imap.gmail.com")
    {
        raw_password
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect()
    } else {
        raw_password
    };
    if password.is_empty() {
        return Err("Password cannot be empty".into());
    }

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
                return Err(format!(
                    "{first_err}\n  Hint: if 2FA is enabled, generate an App-Specific Password."
                ));
            }
        }
    };
    println!(
        "[omafind] IMAP authenticated cleanly (folders: {}).",
        folders.join(", ")
    );

    let saved_addr = email_cfg.email_address.clone();
    let final_account = cfg
        .connectors
        .upsert_email_account(email_cfg, preset, account.as_deref());
    SecretVault::Keyring
        .store_email_credentials(&final_account, &creds)
        .await?;
    save_config(&cfg)?;
    let total_enabled = cfg.connectors.enabled_email_accounts().len();
    println!(
        "[omafind] Saved '{final_account}' ({saved_addr}) in Secret Service and ~/.config/omafind/config.toml ({total_enabled} email account(s) active)."
    );
    try_restart_daemon();
    Ok(())
}

/// Synchronous entrypoint invoked by the thin `omafind-d` binary wrapper.
pub fn run_cli() -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("[omafind-d] error: failed creating Tokio runtime: {e}");
            return 1;
        }
    };
    let code = rt.block_on(run_cli_async());
    // Bound blocking-pool teardown so detached background scans / cache warm-ups cannot stall
    // `Runtime::drop` past systemd's `TimeoutStopSec` and trigger SIGKILL.
    rt.shutdown_timeout(std::time::Duration::from_millis(500));
    code
}

async fn run_cli_async() -> i32 {
    let cli = DaemonCli::parse();
    let res = match cli.command {
        None | Some(DaemonCommands::Daemon) => match load_or_init_config() {
            Ok(cfg) => run_daemon(cfg, db_path(), socket_path()).await,
            Err(e) => Err(e),
        },
        Some(DaemonCommands::Reindex { messages, json }) => async {
            let summary = match omafind_core::ipc::send_ipc_request(
                &omafind_core::ipc::DaemonRequest::Reindex {
                    include_messages: messages,
                },
            )
            .await
            {
                Ok(omafind_core::ipc::DaemonResponse::Reindexed(s)) => s,
                Ok(omafind_core::ipc::DaemonResponse::Error { message }) => return Err(message),
                _ => {
                    let cfg = load_or_init_config()?;
                    let db_file = db_path();
                    let db = IndexDb::open(&db_file)?;
                    let state = DaemonState::new(cfg, db, db_file, SecretVault::Keyring)?;
                    full_scan_with_options(&state, messages)?
                }
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&summary).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Reindexed in {}ms: {} updated, {} unchanged, {} removed",
                    summary.duration_ms, summary.indexed, summary.skipped, summary.removed
                );
            }
            Ok(())
        }
        .await,
        Some(DaemonCommands::Sync { json }) => async {
            let summary = match omafind_core::ipc::send_ipc_request(
                &omafind_core::ipc::DaemonRequest::SyncEmail,
            )
            .await
            {
                Ok(omafind_core::ipc::DaemonResponse::EmailSynced(s)) => s,
                Ok(omafind_core::ipc::DaemonResponse::Error { message }) => return Err(message),
                _ => {
                    let cfg = load_or_init_config()?;
                    let enabled = cfg.connectors.enabled_email_accounts();
                    if enabled.is_empty() {
                        return Err(
                            "Email connector is disabled (run: omafind auth add-email)".into()
                        );
                    }
                    let db = Mutex::new(IndexDb::open(&db_path())?);
                    let started = std::time::Instant::now();
                    let mut folders_synced = 0usize;
                    let mut messages_upserted = 0usize;
                    let mut errors = Vec::new();
                    for acct in enabled {
                        let creds = match SecretVault::Keyring
                            .load_email_credentials(&acct.account_name)
                            .await
                        {
                            Ok(Some(c)) => c,
                            Ok(None) => {
                                errors.push(format!(
                                    "{}: no email credentials stored in Secret Service",
                                    acct.account_name
                                ));
                                continue;
                            }
                            Err(e) => {
                                errors.push(format!("{}: {e}", acct.account_name));
                                continue;
                            }
                        };
                        match sync_email_account(acct, &creds, &db).await {
                            Ok(s) => {
                                folders_synced += s.folders_synced;
                                messages_upserted += s.messages_upserted;
                            }
                            Err(e) => errors.push(format!("{}: {e}", acct.account_name)),
                        }
                    }
                    if !errors.is_empty() && folders_synced == 0 {
                        return Err(errors.join("; "));
                    }
                    omafind_core::ipc::EmailSyncSummary {
                        folders_synced,
                        messages_upserted,
                        duration_ms: started.elapsed().as_millis() as u64,
                    }
                }
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&summary).map_err(|e| e.to_string())?
                );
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
                account,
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
                    account,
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
                enable_send,
                read_only,
            } => async {
                use std::io::IsTerminal;
                let mut cfg = load_or_init_config()?;
                cfg.connectors.whatsapp.enabled = true;
                cfg.connectors.whatsapp.sync_days = sync_days;
                cfg.connectors.whatsapp.sensitivity = sensitivity.into();
                let db_arc = Arc::new(Mutex::new(IndexDb::open(&db_path())?));
                let wa_db = whatsapp_db_path();
                let initial =
                    pair_whatsapp_interactive(&wa_db, phone, Some(db_arc), &cfg.connectors.whatsapp)
                        .await?;
                if enable_send {
                    cfg.connectors.whatsapp.read_only = false;
                    cfg.remote.enabled = true;
                } else if read_only {
                    cfg.connectors.whatsapp.read_only = true;
                } else if io::stdin().is_terminal() {
                    let unlock = prompt_yes_no(
                        "Enable confirmed outbound WhatsApp drafts & `Me (Self)` Command Centre?",
                        false,
                    );
                    if unlock {
                        cfg.connectors.whatsapp.read_only = false;
                        cfg.remote.enabled = true;
                    }
                }
                save_config(&cfg)?;
                let mode_note = if cfg.connectors.whatsapp.read_only {
                    "read-only sync"
                } else {
                    "read+send & Command Centre (/help in Me chat)"
                };
                println!(
                    "[omafind] WhatsApp linked ({initial} initial messages indexed, mode: {mode_note})."
                );
                try_restart_daemon();
                Ok(())
            }
            .await,
        },
    };

    if let Err(err) = res {
        eprintln!("[omafind-d] error: {err}");
        1
    } else {
        0
    }
}
