use clap::Subcommand;
use omafind_connectors::email::imap::verify_imap_login;
use omafind_connectors::whatsapp::pair_whatsapp_interactive;
use omafind_core::config::{
    db_path, load_or_init_config, save_config, whatsapp_db_path, EmailConnectorConfig, Sensitivity,
    SmtpSecurity,
};
use omafind_core::db::IndexDb;
use omafind_core::vault::{EmailCredentials, SecretVault};
use std::io::{self, BufRead, Write};
use std::process::Command;

#[derive(Subcommand)]
pub enum AuthSubcommand {
    /// Configure & verify email credentials (IMAP/SMTP) stored securely in libsecret
    AddEmail {
        /// Optional provider preset: gmail, fastmail, icloud, outlook, proton-bridge, custom
        #[arg(long, default_value = "custom")]
        provider: String,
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
        /// Read password / app-password from stdin instead of interactive prompt
        #[arg(long)]
        password_stdin: bool,
        /// Sensitivity tier: workspace or private_local (default private_local)
        #[arg(long, default_value = "private_local")]
        sensitivity: String,
    },
    /// Link a read-only WhatsApp Multi-Device session via terminal QR / pair code
    AddWhatsapp {
        /// Optional phone number for 8-char pair code alongside QR (digits with country code)
        #[arg(long)]
        phone: Option<String>,
        /// Days of chat history to retain when indexing HistorySync (0 = all synced history including archived)
        #[arg(long, default_value_t = 0)]
        sync_days: u32,
        /// Sensitivity tier: private_local (recommended) or workspace
        #[arg(long, default_value = "private_local")]
        sensitivity: String,
    },
    /// Show configured connectors and whether secrets/sessions exist
    Status,
    /// Disable email connector and remove saved credentials from Secret Service
    RemoveEmail,
    /// Disable WhatsApp connector and remove local linked session database
    RemoveWhatsapp,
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

fn prompt_password() -> Result<String, String> {
    if let Ok(mut tty) = std::fs::OpenOptions::new().read(true).write(true).open("/dev/tty") {
        let _ = writeln!(tty, "Enter IMAP/SMTP password or app password (input hidden on next line):");
        let _ = Command::new("stty")
            .args(["-F", "/dev/tty", "-echo"])
            .status();
        let mut reader = io::BufReader::new(&tty);
        let mut pw = String::new();
        let res = reader.read_line(&mut pw);
        let _ = Command::new("stty")
            .args(["-F", "/dev/tty", "echo"])
            .status();
        let _ = writeln!(tty);
        res.map_err(|e| format!("Failed reading password from /dev/tty: {e}"))?;
        let trimmed = pw.trim().to_string();
        if !trimmed.is_empty() {
            return Ok(trimmed);
        }
    }
    let fallback = prompt_line("Password / App Password", None)?;
    if fallback.is_empty() {
        return Err("Password cannot be empty".into());
    }
    Ok(fallback)
}

pub async fn run_auth_command(sub: AuthSubcommand) -> Result<(), String> {
    match sub {
        AuthSubcommand::AddEmail {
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
            let mut cfg = load_or_init_config()?;
            let mut email_cfg: EmailConnectorConfig = cfg.connectors.email.clone();
            if provider != "custom" {
                email_cfg.apply_provider_preset(&provider);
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
                None if provider != "custom" => email_cfg.email_address.clone(),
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

            email_cfg.sensitivity = Sensitivity::from_str_loose(&sensitivity);
            email_cfg.enabled = true;

            let password = if password_stdin {
                let mut buf = String::new();
                io::stdin()
                    .lock()
                    .read_line(&mut buf)
                    .map_err(|e| format!("Failed reading stdin password: {e}"))?;
                buf.trim().to_string()
            } else {
                prompt_password()?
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

            println!("[omafind] Verifying IMAP TLS login to {}:{} (user: {})...", email_cfg.imap_host, email_cfg.imap_port, email_cfg.username);
            let folders = match verify_imap_login(&email_cfg, &creds).await {
                Ok(f) => f,
                Err(first_err) => {
                    // iCloud IMAP sometimes expects local-part username (before '@') while SMTP requires full address
                    if email_cfg.imap_host == "imap.mail.me.com" {
                        if let Some(local) = email_cfg.username.split('@').next().filter(|l| !l.is_empty() && *l != email_cfg.username) {
                            println!("[omafind] Retrying iCloud IMAP login with local-part username '{local}'...");
                            email_cfg.username = local.to_string();
                            match verify_imap_login(&email_cfg, &creds).await {
                                Ok(f) => f,
                                Err(_) => {
                                    return Err(format!(
                                        "{first_err}\n  Hint for iCloud: (1) use an App-Specific Password from account.apple.com (including hyphens), (2) if your Apple ID is a non-Apple email, pass your @icloud.com/@me.com address via '--username user@icloud.com', and (3) ensure Mail is enabled at icloud.com/mail."
                                    ));
                                }
                            }
                        } else {
                            return Err(format!(
                                "{first_err}\n  Hint for iCloud: verify your App-Specific Password at account.apple.com and ensure Mail is enabled at icloud.com/mail."
                            ));
                        }
                    } else {
                        return Err(format!(
                            "{first_err}\n  Hint: if 2FA is enabled, generate an App-Specific Password (do not use your normal account password)."
                        ));
                    }
                }
            };
            println!("[omafind] IMAP authenticated cleanly (visible folders: {}).", folders.join(", "));

            let vault = SecretVault::Keyring;
            vault
                .store_email_credentials(&email_cfg.account_name, &creds)
                .await?;
            println!("[omafind] Stored credentials in org.freedesktop.secrets (Secret Service).");

            cfg.connectors.email = email_cfg;
            save_config(&cfg)?;
            println!("[omafind] Saved ~/.config/omafind/config.toml (mode 0600).");

            // Restart omafind-d cleanly if running so the background email sync picks up immediately
            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
        AuthSubcommand::AddWhatsapp {
            phone,
            sync_days,
            sensitivity,
        } => {
            let mut cfg = load_or_init_config()?;
            cfg.connectors.whatsapp.enabled = true;
            cfg.connectors.whatsapp.read_only = true;
            cfg.connectors.whatsapp.sync_days = sync_days;
            cfg.connectors.whatsapp.sensitivity = Sensitivity::from_str_loose(&sensitivity);

            let db_arc = std::sync::Arc::new(std::sync::Mutex::new(IndexDb::open(&db_path())?));
            let wa_db = whatsapp_db_path();
            let initial_synced =
                pair_whatsapp_interactive(&wa_db, phone, Some(db_arc), &cfg.connectors.whatsapp)
                    .await?;

            save_config(&cfg)?;
            println!(
                "[omafind] WhatsApp linked (read-only, {}d history cutoff, {initial_synced} initial messages indexed) and saved to config.toml.",
                cfg.connectors.whatsapp.sync_days
            );

            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
        AuthSubcommand::Status => {
            let cfg = load_or_init_config()?;
            let ec = &cfg.connectors.email;
            let wc = &cfg.connectors.whatsapp;
            let vault = SecretVault::Keyring;
            let has_creds = vault
                .load_email_credentials(&ec.account_name)
                .await
                .ok()
                .flatten()
                .is_some();

            println!("Email connector:");
            println!("  enabled:     {}", ec.enabled);
            println!("  address:     {}", if ec.email_address.is_empty() { "(unset)" } else { &ec.email_address });
            println!("  IMAP:        {}:{}", ec.imap_host, ec.imap_port);
            println!("  SMTP:        {}:{} ({:?})", ec.smtp_host, ec.smtp_port, ec.smtp_security);
            println!("  sensitivity: {}", ec.sensitivity.as_str());
            println!("  keyring:     {}", if has_creds { "stored in Secret Service" } else { "missing" });
            println!("WhatsApp connector:");
            println!("  enabled:     {}", wc.enabled);
            println!("  read_only:   {}", wc.read_only);
            println!("  sensitivity: {}", wc.sensitivity.as_str());
            println!("  session_db:  {} ({})", whatsapp_db_path().display(), if whatsapp_db_path().exists() { "linked" } else { "unlinked" });
            Ok(())
        }
        AuthSubcommand::RemoveEmail => {
            let mut cfg = load_or_init_config()?;
            let acct = cfg.connectors.email.account_name.clone();
            cfg.connectors.email.enabled = false;
            cfg.connectors.email.email_address.clear();
            save_config(&cfg)?;
            let removed = SecretVault::Keyring
                .delete_account_secrets("email", &acct)
                .await?;
            println!("[omafind] Disabled email connector and deleted {removed} keyring item(s).");
            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
        AuthSubcommand::RemoveWhatsapp => {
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
            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
    }
}
