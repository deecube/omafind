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

async fn wait_for_ollama(
    url: &str,
    enabled: bool,
    chat: &str,
    embed: &str,
    attempts: usize,
) -> OllamaHealth {
    for _ in 0..attempts {
        if let Ok(client) = OllamaClient::new(url) {
            let h = client.health_check(enabled, chat, embed).await;
            if h.reachable {
                return h;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    OllamaHealth::offline(enabled, url, chat, embed)
}

async fn install_and_start_ollama(
    url: &str,
    enabled: bool,
    chat: &str,
    embed: &str,
) -> OllamaHealth {
    let installed = if cmd_exists("pacman") {
        println!("  Installing `ollama` via pacman (`sudo pacman -S --needed ollama`)...");
        Command::new("sudo")
            .args(["pacman", "-S", "--needed", "ollama"])
            .status()
            .is_ok_and(|s| s.success())
    } else if cmd_exists("curl") {
        println!("  Installing `ollama` via official install script (https://ollama.com/install.sh)...");
        Command::new("sh")
            .args(["-c", "curl -fsSL https://ollama.com/install.sh | sh"])
            .status()
            .is_ok_and(|s| s.success())
    } else {
        println!(
            "  {} Neither `pacman` nor `curl` found; install Ollama manually from https://ollama.com/download",
            yellow("[warn]")
        );
        false
    };
    if !installed {
        return OllamaHealth::offline(enabled, url, chat, embed);
    }
    start_ollama_service(url, enabled, chat, embed).await
}

async fn start_ollama_service(
    url: &str,
    enabled: bool,
    chat: &str,
    embed: &str,
) -> OllamaHealth {
    if cmd_exists("systemctl") {
        if Command::new("systemctl")
            .args(["--user", "enable", "--now", "ollama.service"])
            .status()
            .is_ok_and(|s| s.success())
        {
            let h = wait_for_ollama(url, enabled, chat, embed, 12).await;
            if h.reachable {
                return h;
            }
        }
        if Command::new("sudo")
            .args(["systemctl", "enable", "--now", "ollama.service"])
            .status()
            .is_ok_and(|s| s.success())
        {
            let h = wait_for_ollama(url, enabled, chat, embed, 16).await;
            if h.reachable {
                return h;
            }
        }
    }
    if cmd_exists("ollama") {
        use std::process::Stdio;
        if Command::new("ollama")
            .arg("serve")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
        {
            return wait_for_ollama(url, enabled, chat, embed, 16).await;
        }
    }
    OllamaHealth::offline(enabled, url, chat, embed)
}

fn resolve_chat_model_choice(raw: &str, current: &str) -> String {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "1" => "qwen3.5:2b".to_string(),
        "2" => "qwen2.5:3b".to_string(),
        "3" => "qwen3:4b".to_string(),
        "" | "y" | "yes" | "n" | "no" => current.to_string(),
        _ => trimmed.to_string(),
    }
}

fn ollama_pull(model: &str) -> bool {
    println!("  Pulling `{model}` via `ollama pull {model}`...");
    Command::new("ollama")
        .args(["pull", model])
        .status()
        .is_ok_and(|s| s.success())
}

fn ensure_model_pulled(interactive: bool, has_model: bool, model: &str, role: &str) {
    if has_model {
        return;
    }
    if interactive && cmd_exists("ollama") {
        if prompt_yes_no(&format!("Pull {role} model `{model}` now?"), true) {
            if ollama_pull(model) {
                println!("  {} Pulled {model}", green("[ok]"));
            } else {
                println!(
                    "  {} Failed pulling `{model}`; retry later with `ollama pull {model}`.",
                    yellow("[warn]")
                );
            }
        }
    } else {
        println!(
            "  {} {role} model `{model}` missing — run: ollama pull {model}",
            yellow("[todo]")
        );
    }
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
        if interactive
            && prompt_yes_no(
                "Ollama is not installed. Install & start Ollama now for private_local AI + vectors?",
                true,
            )
        {
            health = install_and_start_ollama(
                &cfg.ollama.url,
                cfg.ollama.enabled,
                &cfg.ollama.chat_model,
                &cfg.ollama.embed_model,
            )
            .await;
        }
        if !cmd_exists("ollama") && !health.reachable {
            println!(
                "  {} Skipped Ollama install. Install later: sudo pacman -S ollama && sudo systemctl enable --now ollama",
                yellow("[skip]")
            );
        }
    } else if !health.reachable {
        if interactive
            && prompt_yes_no(
                &format!(
                    "`ollama` is installed, but {} is offline. Start Ollama service now?",
                    cfg.ollama.url
                ),
                true,
            )
        {
            health = start_ollama_service(
                &cfg.ollama.url,
                cfg.ollama.enabled,
                &cfg.ollama.chat_model,
                &cfg.ollama.embed_model,
            )
            .await;
        }
        if !health.reachable {
            println!(
                "  {} Ollama offline at {}. Start later: sudo systemctl enable --now ollama (or `ollama serve`)",
                yellow("[warn]"),
                cfg.ollama.url
            );
        }
    }

    if health.reachable {
        println!(
            "  {} Ollama online at {} (active chat: {}, embed: {})",
            green("[ok]"),
            cfg.ollama.url,
            cfg.ollama.chat_model,
            cfg.ollama.embed_model
        );

        if interactive {
            if !health.available_models.is_empty() {
                println!(
                    "  {} Installed locally: {}",
                    dim("·"),
                    health.available_models.join(", ")
                );
            }
            println!("  Choose your local chat model (or enter any custom Ollama tag, e.g. `llama3.2:3b`):");
            println!("    [1] qwen3.5:2b  — best quality/speed balance on CPU laptops (~1.9 GB)");
            println!("    [2] qwen2.5:3b  — fast lightweight classic (~1.9 GB)");
            println!("    [3] qwen3:4b    — stronger reasoning, heavier CPU/RAM (~2.6 GB)");
            let default_sel = if health.has_chat_model {
                cfg.ollama.chat_model.clone()
            } else {
                "1".to_string()
            };
            let choice = prompt_line(
                "Local chat model [1/2/3 or custom tag]",
                Some(&default_sel),
            );
            let chosen = resolve_chat_model_choice(&choice, &cfg.ollama.chat_model);
            if chosen != cfg.ollama.chat_model {
                cfg.ollama.chat_model = chosen;
                config_dirty = true;
                health = probe_ollama(
                    &cfg.ollama.url,
                    cfg.ollama.enabled,
                    &cfg.ollama.chat_model,
                    &cfg.ollama.embed_model,
                )
                .await;
            }
        }

        ensure_model_pulled(interactive, health.has_chat_model, &cfg.ollama.chat_model, "chat");
        ensure_model_pulled(
            interactive,
            health.has_embed_model,
            &cfg.ollama.embed_model,
            "semantic embedding",
        );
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
            let sens = loop {
                let tier_raw = prompt_line(
                    "Sensitivity for this folder [workspace / private_local / public]",
                    Some("workspace"),
                );
                match Sensitivity::parse_strict(&tier_raw) {
                    Ok(s) => break s,
                    Err(e) => println!("  {} {e}", yellow("[warn]")),
                }
            };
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
    if cfg.connectors.has_enabled_email() {
        println!(
            "  {} Email active ({})",
            green("[ok]"),
            cfg.connectors
                .email_display_summary()
                .unwrap_or_else(|| "configured".into())
        );
        if interactive && prompt_yes_no("Add another or reconfigure an email account?", false) {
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

#[cfg(test)]
mod tests {
    use super::resolve_chat_model_choice;

    #[test]
    fn resolves_preset_and_custom_ollama_tags() {
        assert_eq!(resolve_chat_model_choice("1", "qwen2.5:3b"), "qwen3.5:2b");
        assert_eq!(resolve_chat_model_choice("2", "qwen3.5:2b"), "qwen2.5:3b");
        assert_eq!(resolve_chat_model_choice("3", "qwen2.5:3b"), "qwen3:4b");
        assert_eq!(resolve_chat_model_choice("", "qwen3.5:2b"), "qwen3.5:2b");
        assert_eq!(resolve_chat_model_choice("y", "qwen3.5:2b"), "qwen3.5:2b");
        assert_eq!(
            resolve_chat_model_choice("llama3.2:3b", "qwen2.5:3b"),
            "llama3.2:3b"
        );
    }
}
