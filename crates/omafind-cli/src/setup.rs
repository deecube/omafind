//! Interactive, idempotent first-time setup wizard (`omafind setup`).

use crate::output::{bold, cyan, dim, green, yellow};
use omafind_core::config::{load_or_init_config, save_config};
use omafind_core::ollama::{OllamaClient, OllamaHealth};
use omafind_core::paths::{expand_home, home_dir};
use omafind_core::policy::Sensitivity;
use omafind_core::protocols::ensure_starter_protocol_if_missing;
use omafind_core::vault::SecretVault;
use std::io::{self, IsTerminal, Write};
use std::process::Command;

fn cmd_exists(bin: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|dir| {
            let p = dir.join(bin);
            p.is_file()
        })
    })
}

fn prompt_line(question: &str, default_val: Option<&str>) -> String {
    if let Some(def) = default_val.filter(|s| !s.is_empty()) {
        print!("  {question} [{def}]: ");
    } else {
        print!("  {question}: ");
    }
    let _ = io::stdout().flush();
    let mut buf = String::new();
    if io::stdin().read_line(&mut buf).is_err() {
        return default_val.unwrap_or("").to_string();
    }
    let trimmed = buf.trim();
    if trimmed.is_empty() {
        default_val.unwrap_or("").to_string()
    } else {
        trimmed.to_string()
    }
}

fn prompt_yes_no(question: &str, default_yes: bool) -> bool {
    let hint = if default_yes { "Y/n" } else { "y/N" };
    print!("  {question} [{hint}]: ");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    if io::stdin().read_line(&mut buf).is_err() {
        return default_yes;
    }
    match buf.trim().to_ascii_lowercase().as_str() {
        "" => default_yes,
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default_yes,
    }
}

fn restart_daemon_quiet() {
    let _ = Command::new("systemctl")
        .args(["--user", "try-restart", "omafind-d.service"])
        .status();
}

fn ollama_pull(model: &str) -> bool {
    println!("  Pulling `{model}` via `ollama pull {model}`...");
    Command::new("ollama")
        .args(["pull", model])
        .status()
        .is_ok_and(|s| s.success())
}

pub async fn cmd_setup(non_interactive: bool) -> Result<(), String> {
    let interactive = !non_interactive && io::stdin().is_terminal() && io::stdout().is_terminal();

    println!("{}", bold("omafind setup"));
    println!("{}", dim("-------------"));
    println!(
        "{}",
        dim("Guided setup is idempotent and every optional step can be skipped safely.")
    );
    println!();

    let mut cfg = load_or_init_config()?;
    let mut config_dirty = false;

    // 1. Local AI (Ollama)
    println!("{}", bold(&cyan("1/5 · Local AI (Ollama — Zero-Egress Private Recall)")));
    let probe_ollama = |url: &str, enabled: bool, chat: &str, embed: &str| {
        let url = url.to_string();
        let chat = chat.to_string();
        let embed = embed.to_string();
        async move {
            if let Ok(client) = OllamaClient::new(&url) {
                client.health_check(enabled, &chat, &embed).await
            } else {
                OllamaHealth::offline(enabled, &url, &chat, &embed)
            }
        }
    };
    let mut health = probe_ollama(
        &cfg.ollama.url,
        cfg.ollama.enabled,
        &cfg.ollama.chat_model,
        &cfg.ollama.embed_model,
    )
    .await;

    if !health.reachable && cmd_exists("ollama") {
        let _ = Command::new("systemctl")
            .args(["--user", "start", "ollama.service"])
            .status();
        health = probe_ollama(
            &cfg.ollama.url,
            cfg.ollama.enabled,
            &cfg.ollama.chat_model,
            &cfg.ollama.embed_model,
        )
        .await;
    }

    if !cmd_exists("ollama") && !health.reachable {
        println!(
            "  {} `ollama` was not found on PATH. Install it for local `private_local` synthesis & vectors:",
            yellow("[skip]")
        );
        println!("    sudo pacman -S ollama && sudo systemctl enable --now ollama");
    } else if !health.reachable {
        println!(
            "  {} `ollama` binary is installed, but {} is unreachable.",
            yellow("[warn]"),
            cfg.ollama.url
        );
        println!("    Start it with: sudo systemctl enable --now ollama  (or `ollama serve`)");
    } else {
        println!(
            "  {} Ollama online at {} (chat: {}, embed: {})",
            green("[ok]"),
            cfg.ollama.url,
            cfg.ollama.chat_model,
            cfg.ollama.embed_model
        );

        if interactive && !health.has_chat_model {
            println!("  Recommended local CPU chat models:");
            println!("    [1] qwen3.5:2b  — best accuracy/speed balance on laptops (~1.9 GB)");
            println!("    [2] qwen2.5:3b  — fast baseline (~1.9 GB)");
            let choice = prompt_line(
                "Select local chat model [1/2 or custom tag]",
                Some(if cfg.ollama.chat_model == "qwen2.5:3b" {
                    "1"
                } else {
                    &cfg.ollama.chat_model
                }),
            );
            let chosen = match choice.trim() {
                "1" => "qwen3.5:2b".to_string(),
                "2" => "qwen2.5:3b".to_string(),
                other if !other.is_empty() => other.to_string(),
                _ => cfg.ollama.chat_model.clone(),
            };
            if chosen != cfg.ollama.chat_model {
                cfg.ollama.chat_model = chosen;
                config_dirty = true;
            }
            health = probe_ollama(
                &cfg.ollama.url,
                cfg.ollama.enabled,
                &cfg.ollama.chat_model,
                &cfg.ollama.embed_model,
            )
            .await;
        }

        if !health.has_chat_model {
            if interactive && cmd_exists("ollama") {
                if prompt_yes_no(
                    &format!("Pull chat model `{}` now?", cfg.ollama.chat_model),
                    true,
                ) {
                    if ollama_pull(&cfg.ollama.chat_model) {
                        println!("  {} Pulled {}", green("[ok]"), cfg.ollama.chat_model);
                    } else {
                        println!(
                            "  {} Failed pulling `{}`; retry later with `ollama pull {}`.",
                            yellow("[warn]"),
                            cfg.ollama.chat_model,
                            cfg.ollama.chat_model
                        );
                    }
                }
            } else {
                println!(
                    "  {} Chat model `{}` missing — run: ollama pull {}",
                    yellow("[todo]"),
                    cfg.ollama.chat_model,
                    cfg.ollama.chat_model
                );
            }
        }

        if !health.has_embed_model {
            if interactive && cmd_exists("ollama") {
                if prompt_yes_no(
                    &format!(
                        "Pull semantic embedding model `{}` now?",
                        cfg.ollama.embed_model
                    ),
                    true,
                ) {
                    if ollama_pull(&cfg.ollama.embed_model) {
                        println!("  {} Pulled {}", green("[ok]"), cfg.ollama.embed_model);
                    } else {
                        println!(
                            "  {} Failed pulling `{}`; retry later with `ollama pull {}`.",
                            yellow("[warn]"),
                            cfg.ollama.embed_model,
                            cfg.ollama.embed_model
                        );
                    }
                }
            } else {
                println!(
                    "  {} Embed model `{}` missing — run: ollama pull {}",
                    yellow("[todo]"),
                    cfg.ollama.embed_model,
                    cfg.ollama.embed_model
                );
            }
        }
    }
    if config_dirty {
        save_config(&cfg)?;
        config_dirty = false;
    }
    println!();

    // 2. Indexed Folders & Sensitivity Tiers
    println!("{}", bold(&cyan("2/5 · Indexed Folders & Privacy Sensitivity")));
    for r in &cfg.indexer.roots {
        println!("  {} {} [{}]", green("[ok]"), r.path, r.sensitivity.as_str());
    }
    if interactive {
        let downloads = home_dir().join("Downloads");
        let has_downloads = cfg
            .indexer
            .roots
            .iter()
            .any(|r| expand_home(&r.path) == downloads);
        if downloads.is_dir()
            && !has_downloads
            && prompt_yes_no("Also index ~/Downloads (workspace)?", false)
        {
            match crate::add_indexed_root("~/Downloads", Sensitivity::Workspace) {
                Ok(msg) => println!("  {} {msg}", green("[ok]")),
                Err(e) => println!("  {} {e}", yellow("[warn]")),
            }
        }
        loop {
            let extra = prompt_line(
                "Add another folder to index (e.g. ~/Obsidian or ~/Documents/Taxes, blank to continue)",
                None,
            );
            if extra.trim().is_empty() {
                break;
            }
            let tier_raw = prompt_line(
                "Sensitivity for this folder [workspace / private_local]",
                Some("workspace"),
            );
            let sens = Sensitivity::from_str_loose(&tier_raw);
            match crate::add_indexed_root(&extra, sens) {
                Ok(msg) => println!("  {} {msg}", green("[ok]")),
                Err(e) => println!("  {} {e}", yellow("[warn]")),
            }
        }
        cfg = load_or_init_config()?;
    }
    println!();

    // 3. Email (IMAP + SMTP)
    println!("{}", bold(&cyan("3/5 · Email Connector (IMAP Sync + SMTP Draft Gate)")));
    if cfg.connectors.email.enabled {
        println!(
            "  {} Email active ({})",
            green("[ok]"),
            cfg.connectors.email.email_address
        );
        if interactive && prompt_yes_no("Reconfigure email credentials?", false) {
            crate::run_daemon_subcommand(&["auth", "add-email"])?;
            cfg = load_or_init_config()?;
        }
    } else if interactive && prompt_yes_no("Connect an IMAP/SMTP email account now?", false) {
        if let Err(e) = crate::run_daemon_subcommand(&["auth", "add-email"]) {
            println!("  {} Email setup skipped/incomplete: {e}", yellow("[warn]"));
        } else {
            cfg = load_or_init_config()?;
        }
    } else {
        println!("  {} Skipped (configure later via `omafind auth add-email`)", dim("[skip]"));
    }
    println!();

    // 4. WhatsApp & Me (Self) Command Centre
    println!("{}", bold(&cyan("4/5 · WhatsApp Sync & Command Centre")));
    if cfg.connectors.whatsapp.enabled {
        let mode = if cfg.connectors.whatsapp.read_only {
            "read-only sync"
        } else {
            "read+send & Command Centre"
        };
        println!("  {} WhatsApp linked ({mode})", green("[ok]"));
        if interactive
            && cfg.connectors.whatsapp.read_only
            && prompt_yes_no(
                "Enable confirmed outbound WhatsApp drafts & `Me (Self)` Command Centre?",
                false,
            )
        {
            cfg.connectors.whatsapp.read_only = false;
            cfg.remote.enabled = true;
            config_dirty = true;
            println!(
                "  {} Enabled Command Centre (`/help` in WhatsApp Me chat, `/audit` in HUD)",
                green("[ok]")
            );
        }
    } else if interactive && prompt_yes_no("Link WhatsApp Multi-Device via QR/phone now?", false)
    {
        if let Err(e) = crate::run_daemon_subcommand(&["auth", "add-whatsapp"]) {
            println!("  {} WhatsApp setup skipped/incomplete: {e}", yellow("[warn]"));
        } else {
            cfg = load_or_init_config()?;
        }
    } else {
        println!(
            "  {} Skipped (pair later via `omafind auth add-whatsapp`)",
            dim("[skip]")
        );
    }
    if config_dirty {
        save_config(&cfg)?;
        restart_daemon_quiet();
    }
    println!();

    // 5. Cloud Web Search, agy MCP & Starter Protocol
    println!("{}", bold(&cyan("5/5 · Cloud Search, `agy` MCP & Starter Protocol")));
    let ai_creds = SecretVault::Keyring.load_ai_credentials().await;
    let has_cloud = ai_creds.api_key_for_provider(&cfg.ai.provider).is_some();
    let has_tavily = ai_creds.tavily_api_key.is_some();
    if has_cloud && has_tavily {
        println!(
            "  {} Cloud AI ({}) + Tavily keys present",
            green("[ok]"),
            cfg.ai.provider
        );
    } else if interactive
        && prompt_yes_no("Configure optional Groq/OpenAI & Tavily web-search keys?", false)
    {
        if let Err(e) = crate::auth::add_ai(None, None, None).await {
            println!("  {} Cloud key setup skipped: {e}", yellow("[warn]"));
        }
    } else {
        println!(
            "  {} Optional keys unset (add later via `omafind auth add-ai`)",
            dim("[skip]")
        );
    }

    let gemini_cfg_dir = home_dir().join(".gemini").join("config");
    let mcp_cfg = gemini_cfg_dir.join("mcp_config.json");
    let mcp_registered = mcp_cfg.exists()
        && std::fs::read_to_string(&mcp_cfg)
            .is_ok_and(|s| s.contains("\"omafind\""));
    if mcp_registered {
        println!("  {} MCP registered in {}", green("[ok]"), mcp_cfg.display());
    } else if (gemini_cfg_dir.is_dir() || cmd_exists("agy"))
        && (!interactive
            || prompt_yes_no(
                "Register `omafind mcp` inside ~/.gemini/config/mcp_config.json for `agy`?",
                true,
            ))
    {
        if let Err(e) = crate::mcp::cmd_mcp_setup(false) {
            println!("  {} MCP setup skipped: {e}", yellow("[warn]"));
        }
    }

    match ensure_starter_protocol_if_missing() {
        Ok(Some(path)) => println!(
            "  {} Seeded starter protocol recipe -> {}",
            green("[ok]"),
            path.display()
        ),
        Ok(None) => println!("  {} Protocols directory already initialized", green("[ok]")),
        Err(e) => println!("  {} Starter protocol skipped: {e}", yellow("[warn]")),
    }
    println!();

    // Final Verification Summary
    restart_daemon_quiet();
    let _ = crate::doctor::cmd_doctor().await;
    println!();
    println!("{}", bold("Ready to use omafind:"));
    println!("  • Press {} anywhere to toggle the floating HUD", bold("SUPER + SPACE"));
    println!("  • Press {} for zero-flash Ask Screen capture", bold("SUPER + ALT + A"));
    println!("  • Run {} to browse or edit automation recipes", bold("omafind protocol list"));
    Ok(())
}
