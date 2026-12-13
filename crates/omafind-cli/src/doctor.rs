//! Native Rust `omafind doctor` diagnostics — zero Python forks, zero dead `fd`/`rg` checks.

use crate::output::{bold, green, red, yellow};
use omafind_core::config::load_or_init_config;
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::paths::{config_path, home_dir, socket_path};
use omafind_core::vault::SecretVault;
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn cmd_in_path(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths).any(|dir| {
                let p = dir.join(bin);
                p.is_file()
                    && fs::metadata(&p)
                        .map(|m| m.permissions().mode() & 0o111 != 0)
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

pub async fn cmd_doctor() -> Result<(), String> {
    let mut fails = 0usize;
    let ok = |msg: &str| println!("  {}   {msg}", green("[OK]"));
    let warn = |msg: &str| println!("  {} {msg}", yellow("[WARN]"));
    let mut fail = |msg: &str| {
        println!("  {} {msg}", red("[FAIL]"));
        fails += 1;
    };

    println!("{}", bold("omafind doctor"));
    println!("--------------");

    let cfg = match load_or_init_config() {
        Ok(c) => {
            ok(&format!("Config loaded ({})", config_path().display()));
            c
        }
        Err(e) => {
            fail(&format!("Config invalid: {e}"));
            return Err("Diagnostics failed".into());
        }
    };

    match send_ipc_request(&DaemonRequest::Status).await {
        Ok(DaemonResponse::Status {
            pid,
            stats,
            email_enabled,
            email_error,
            whatsapp_enabled,
            whatsapp_error,
            ollama,
            ..
        }) => {
            ok(&format!(
                "omafind-d active (pid {pid}, {} docs, {} chunks, {} embedded, {} messages, {} drafts)",
                stats.document_count,
                stats.chunk_count,
                stats.embedded_chunks_count,
                stats.message_count,
                stats.pending_drafts_count
            ));
            if ollama.reachable {
                let chat_flag = if ollama.has_chat_model { "ready" } else { "missing" };
                let emb_flag = if ollama.has_embed_model { "ready" } else { "missing" };
                ok(&format!(
                    "Ollama online ({}) — chat {}: {chat_flag}, embed {}: {emb_flag}",
                    ollama.url, ollama.chat_model, ollama.embed_model
                ));
            } else {
                warn("Local Ollama offline (start ollama.service for private_local synthesis & vectors)");
            }
            if email_enabled {
                if let Some(ref err) = email_error {
                    warn(&format!("Email IMAP connector failed: {err}"));
                } else {
                    ok("Email IMAP connector: healthy");
                }
            } else {
                ok("Email IMAP connector: disabled");
            }
            if whatsapp_enabled {
                if let Some(ref err) = whatsapp_error {
                    warn(&format!("WhatsApp connector failed: {err}"));
                } else {
                    ok("WhatsApp connector: healthy");
                }
            } else {
                ok("WhatsApp connector: disabled");
            }
            if whatsapp_enabled {
                if cfg.remote.enabled && cfg.connectors.whatsapp.can_send() {
                    ok(&format!(
                        "WhatsApp Command Centre (`Me (Self)`): active (2-step /ok gate, actions: {}, agy: {}, shell: {})",
                        cfg.remote.actions.len(),
                        if cfg.remote.enable_agy { "on" } else { "off" },
                        if cfg.remote.enable_shell { "gated" } else { "off" }
                    ));
                } else if cfg.remote.enabled {
                    warn("WhatsApp Command Centre requires `read_only = false` under `[connectors.whatsapp]` in config.toml");
                } else {
                    ok("WhatsApp Command Centre: disabled (`[remote].enabled = false`)");
                }
            }
        }
        Ok(DaemonResponse::Error { message }) => fail(&format!("omafind-d IPC error: {message}")),
        Err(e) => warn(&format!(
            "omafind-d offline ({}; run: systemctl --user enable --now omafind-d.service): {e}",
            socket_path().display()
        )),
        _ => warn("Unexpected response from omafind-d"),
    }

    let ai_creds = SecretVault::Keyring.load_ai_credentials().await;
    if ai_creds.api_key_for_provider(&cfg.ai.provider).is_some() {
        ok(&format!(
            "Cloud AI key configured ({} / {})",
            cfg.ai.provider, cfg.ai.model
        ));
    } else {
        warn("No cloud AI key in Secret Service/env (run: omafind auth add-ai, or use local Ollama)");
    }
    if ai_creds.tavily_api_key.is_some() {
        ok("Tavily web-search key configured");
    } else {
        warn("Tavily API key not set (web search disabled; run: omafind auth add-ai)");
    }

    let agy_ready = cmd_in_path("agy")
        || home_dir()
            .join(".gemini/antigravity-cli/bin/agy")
            .is_file()
        || home_dir().join(".local/bin/agy").is_file();
    let mode_label = format!("{:?}", cfg.planner.mode).to_ascii_lowercase();
    if agy_ready && !matches!(cfg.planner.mode, omafind_core::config::PlannerMode::Off | omafind_core::config::PlannerMode::LocalOnly) {
        let fallback_lbl = if cfg.planner.fallback_model.trim().is_empty() {
            "off".to_string()
        } else {
            cfg.planner.fallback_model.trim().to_string()
        };
        ok(&format!(
            "Blind DAG planner: {mode_label} (fast: {}, deep: {}, quota fallback: {fallback_lbl} -> local {}) [zero-PII]",
            cfg.planner.fast_model, cfg.planner.model, cfg.ollama.chat_model
        ));
    } else {
        ok(&format!(
            "DAG planner: {mode_label} (local Ollama: {})",
            cfg.ollama.chat_model
        ));
    }

    let mcp_cfg = home_dir().join(".gemini").join("config").join("mcp_config.json");
    if mcp_cfg.exists()
        && fs::read_to_string(&mcp_cfg)
            .map(|s| s.contains("\"omafind\""))
            .unwrap_or(false)
    {
        ok(&format!("MCP integration configured ({})", mcp_cfg.display()));
    } else {
        warn("MCP integration not configured for agy (run: omafind mcp-setup)");
    }

    for tool in ["hyprctl", "slurp", "grim", "tesseract", "wl-paste", "pdftotext"] {
        if cmd_in_path(tool) {
            ok(&format!("Context tool available: {tool}"));
        } else {
            warn(&format!("Optional context tool missing: {tool}"));
        }
    }

    let bindings = home_dir().join(".config").join("hypr").join("bindings.lua");
    if let Ok(raw) = fs::read_to_string(&bindings) {
        if raw.contains("omafind") {
            ok("Hyprland bindings present in ~/.config/hypr/bindings.lua");
        } else {
            warn("Hyprland bindings missing omafind entries (run: omafind install)");
        }
    }

    if fails > 0 {
        Err(format!("{fails} check(s) failed"))
    } else {
        Ok(())
    }
}
