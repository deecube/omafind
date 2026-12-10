//! `omafind-cli`: Thin native Rust CLI, interactive TUI, screen-context capturer, and MCP server
//! (zero dependency on `omafind-daemon` / `whatsapp-rust` / `diesel` for instant rebuilds).

mod ask;
mod auth;
mod context;
mod doctor;
mod drafts;
mod handoff;
mod mcp;
mod output;
mod search;
mod wayland_capture;

use ask::{cmd_ask, AskOptions};
use auth::{run_auth_command, AuthSubcommand};
use clap::{Parser, Subcommand};
use context::{capture_screen_context, cmd_context, write_screen_snapshot};
use doctor::cmd_doctor;
use drafts::{cmd_drafts, DraftsSubcommand};
use handoff::{cmd_handoff, launch_floating_tui, HandoffOptions};
use mcp::{cmd_mcp_setup, run_mcp_server};
use omafind_core::config::{load_or_init_config, save_config, RootConfig};
use omafind_core::db::{IndexDb, IndexStats};
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::{
    config_path, db_path, expand_home, home_dir, screen_context_path, socket_path,
};
use omafind_core::policy::{PolicyMatcher, Sensitivity};
use omafind_tui::{run_tui, LaunchOptions, ScopeTab, TuiExitAction};
use search::{cmd_read, cmd_search, cmd_thread, SearchOptions};
use serde_json::json;
use std::io::IsTerminal;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

#[derive(Parser)]
#[command(
    name = "omafind",
    version,
    about = "Privacy-first personal knowledge engine, interactive TUI, AI search CLI, and MCP server for Omarchy Linux"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the background indexer and Unix-socket IPC daemon (delegates to `omafind-d`)
    Daemon,
    /// Check daemon health, indexed counts, connector status, and configured roots
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Verify omafind-d, Ollama, AI keys, MCP wiring, context tools, and Hyprland bindings
    Doctor,
    /// Run a live search latency, contact-graph, and precision benchmark against omafind-d
    Eval {
        /// Optional custom queries to benchmark (defaults to built-in contact/group/doc smoke checks)
        queries: Vec<String>,
    },
    /// Scan and update the local FTS5 document index now
    Reindex {
        #[arg(long)]
        messages: bool,
        #[arg(long)]
        json: bool,
    },
    /// Trigger an immediate incremental email sync (IMAP)
    Sync {
        #[arg(long)]
        json: bool,
    },
    /// Search local documents, emails, WhatsApp messages, and saved chats
    Search {
        query: String,
        #[arg(long)]
        docs: bool,
        #[arg(long)]
        mail: bool,
        #[arg(long)]
        wa: bool,
        #[arg(long)]
        path_prefix: Option<String>,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        since: Option<u64>,
        #[arg(long)]
        archived: Option<bool>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        include_private: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        tsv: bool,
    },
    /// Ask a privacy-routed AI question over local context (+ optional web & piped stdin)
    Ask {
        query: Vec<String>,
        #[arg(long)]
        local: bool,
        #[arg(long)]
        web: bool,
        #[arg(long)]
        deep: bool,
        #[arg(long)]
        allow_cloud_once: bool,
        #[arg(long)]
        screen: bool,
    },
    /// Safely read a bounded slice of a local document or PDF
    Read {
        path: String,
        #[arg(long)]
        start_line: Option<usize>,
        #[arg(long)]
        max_chars: Option<usize>,
        #[arg(long)]
        include_private: bool,
        #[arg(long)]
        wrap_untrusted: bool,
        #[arg(long)]
        json: bool,
    },
    /// Read a chronological email or WhatsApp thread
    Thread {
        thread_id: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Capture on-demand Wayland screen context (window, terminal, exact doc/tmux, region/OCR)
    Context {
        #[arg(long)]
        behind: bool,
        #[arg(long = "no-ocr")]
        no_ocr: bool,
        #[arg(long)]
        region: bool,
        #[arg(long)]
        json: bool,
    },
    /// Snapshot active screen context and open Ask Screen
    AskScreen {
        #[arg(long)]
        floating: bool,
    },
    /// Launch the interactive omafind TUI HUD
    Hud {
        #[arg(long)]
        floating: bool,
        #[arg(long)]
        with_screen: bool,
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        draft: Option<String>,
    },
    /// Configure & verify connector and AI API credentials stored in Linux Secret Service
    Auth {
        #[command(subcommand)]
        sub: AuthSubcommand,
    },
    /// List, show, edit ($EDITOR), review, or discard pending email drafts
    Drafts {
        #[command(subcommand)]
        sub: DraftsSubcommand,
    },
    /// Run stdio MCP server (JSON-RPC 2.0) for Antigravity CLI and compatible agents
    Mcp,
    /// Configure omafind MCP server in ~/.gemini/config/mcp_config.json
    McpSetup {
        #[arg(long)]
        dry_run: bool,
    },
    /// Manage indexed local folders (`list`, `add`, `remove`)
    Roots {
        #[command(subcommand)]
        sub: RootsSubcommand,
    },
    /// Hand off screen/search context into an Antigravity (`agy`) session
    Handoff {
        #[arg(long)]
        cwd: Option<String>,
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        context_file: Option<String>,
        #[arg(long)]
        print_only: bool,
        #[arg(long)]
        new_window: bool,
    },
}

#[derive(Subcommand)]
enum RootsSubcommand {
    /// List currently indexed root folders
    List,
    /// Add a folder to the local FTS5 + semantic index and trigger reindex
    Add {
        path: String,
        #[arg(long, default_value = "workspace")]
        sensitivity: String,
    },
    /// Remove a folder from indexed roots
    Remove { path: String },
}

fn find_daemon_bin() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name("omafind-d");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let local = home_dir().join(".local").join("bin").join("omafind-d");
    if local.is_file() {
        return Some(local);
    }
    let sys = PathBuf::from("/usr/bin/omafind-d");
    if sys.is_file() {
        return Some(sys);
    }
    None
}

pub fn delegate_to_daemon_bin(args: &[String]) -> Result<(), String> {
    let bin = find_daemon_bin().ok_or_else(|| {
        "omafind-d binary not found (build with `cargo build --release --bin omafind-d` or run `omafind update`).".to_string()
    })?;
    let err = Command::new(&bin).args(args).exec();
    Err(format!("Failed executing {}: {err}", bin.display()))
}

async fn cmd_status(as_json: bool) -> Result<(), String> {
    let cfg = load_or_init_config()?;
    let (running, pid, stats, roots, email_enabled, email_address, whatsapp_enabled, ollama) =
        match send_ipc_request(&DaemonRequest::Status).await {
            Ok(DaemonResponse::Status {
                pid,
                stats,
                roots,
                email_enabled,
                email_address,
                whatsapp_enabled,
                ollama,
            }) => (
                true,
                Some(pid),
                stats,
                roots,
                email_enabled,
                email_address,
                whatsapp_enabled,
                Some(ollama),
            ),
            _ => {
                let ollama_health = match OllamaClient::new(&cfg.ollama.url) {
                    Ok(c) => Some(
                        c.health_check(
                            cfg.ollama.enabled,
                            &cfg.ollama.chat_model,
                            &cfg.ollama.embed_model,
                        )
                        .await,
                    ),
                    Err(_) => None,
                };
                let db_file = db_path();
                let stats = if db_file.exists() {
                    IndexDb::open(&db_file)?.stats(Some(&db_file))?
                } else {
                    IndexStats {
                        document_count: 0,
                        chunk_count: 0,
                        message_count: 0,
                        email_count: 0,
                        whatsapp_count: 0,
                        pending_drafts_count: 0,
                        embedded_chunks_count: 0,
                        artifact_count: 0,
                        db_size_bytes: 0,
                    }
                };
                let roots = PolicyMatcher::from_config(&cfg)
                    .map(|p| {
                        p.resolved_roots()
                            .iter()
                            .map(|(r, s)| format!("{} ({})", r.display(), s.as_str()))
                            .collect()
                    })
                    .unwrap_or_default();
                let email_addr = (!cfg.connectors.email.email_address.trim().is_empty())
                    .then(|| cfg.connectors.email.email_address.clone());
                (
                    false,
                    None,
                    stats,
                    roots,
                    cfg.connectors.email.enabled,
                    email_addr,
                    cfg.connectors.whatsapp.enabled,
                    ollama_health,
                )
            }
        };

    if as_json {
        println!(
            "{}",
            json!({
                "daemonRunning": running,
                "pid": pid,
                "socket": socket_path(),
                "config": config_path(),
                "emailEnabled": email_enabled,
                "emailAddress": email_address,
                "whatsappEnabled": whatsapp_enabled,
                "ollama": ollama,
                "stats": stats,
                "roots": roots,
            })
        );
    } else if running {
        println!("omafind-d running (pid {})", pid.unwrap_or(0));
        println!("  socket:    {}", socket_path().display());
        println!(
            "  documents: {} ({} chunks, {} embedded)",
            stats.document_count, stats.chunk_count, stats.embedded_chunks_count
        );
        println!(
            "  messages:  {} total ({} email, {} whatsapp) | pending drafts: {}",
            stats.message_count,
            stats.email_count,
            stats.whatsapp_count,
            stats.pending_drafts_count
        );
        println!(
            "  email:     {} | whatsapp: {}",
            if email_enabled {
                email_address.as_deref().unwrap_or("enabled")
            } else {
                "disabled"
            },
            if whatsapp_enabled {
                "enabled (read-only)"
            } else {
                "disabled"
            }
        );
        if let Some(ref o) = ollama {
            println!(
                "  ollama:    {} ({})",
                if o.reachable { "online" } else { "offline" },
                o.chat_model
            );
        }
        println!("  roots:     {}", roots.join(", "));
    } else {
        println!("omafind-d offline");
        println!(
            "  cached: {} docs, {} messages, {} pending drafts",
            stats.document_count, stats.message_count, stats.pending_drafts_count
        );
    }
    Ok(())
}

async fn cmd_reindex(include_messages: bool, as_json: bool) -> Result<(), String> {
    let summary = match send_ipc_request(&DaemonRequest::Reindex { include_messages }).await {
        Ok(DaemonResponse::Reindexed(s)) => s,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(e) if e.starts_with("Daemon offline") => {
            let mut args = vec!["reindex".to_string()];
            if include_messages {
                args.push("--messages".into());
            }
            if as_json {
                args.push("--json".into());
            }
            return delegate_to_daemon_bin(&args);
        }
        Err(e) => return Err(e),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string(&summary).map_err(|e| e.to_string())?
        );
    } else if include_messages {
        println!(
            "Reindexed in {}ms: {} updated, {} unchanged, {} removed, {} messages sanitized",
            summary.duration_ms,
            summary.indexed,
            summary.skipped,
            summary.removed,
            summary.messages_cleaned
        );
    } else {
        println!(
            "Reindexed in {}ms: {} updated, {} unchanged, {} removed",
            summary.duration_ms, summary.indexed, summary.skipped, summary.removed
        );
    }
    Ok(())
}

async fn cmd_sync(as_json: bool) -> Result<(), String> {
    let summary = match send_ipc_request(&DaemonRequest::SyncEmail).await {
        Ok(DaemonResponse::EmailSynced(s)) => s,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(e) if e.starts_with("Daemon offline") => {
            let mut args = vec!["sync".to_string()];
            if as_json {
                args.push("--json".into());
            }
            return delegate_to_daemon_bin(&args);
        }
        Err(e) => return Err(e),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };
    if as_json {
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

async fn cmd_roots(sub: RootsSubcommand) -> Result<(), String> {
    let mut cfg = load_or_init_config()?;
    let home = home_dir();
    let normalize = |raw: &str| -> String {
        let p = expand_home(raw);
        let canon = std::fs::canonicalize(&p).unwrap_or(p);
        if let Ok(rel) = canon.strip_prefix(&home) {
            if rel.as_os_str().is_empty() {
                "~".to_string()
            } else {
                format!("~/{}", rel.display())
            }
        } else {
            canon.to_string_lossy().into_owned()
        }
    };

    match sub {
        RootsSubcommand::List => {
            if cfg.indexer.roots.is_empty() {
                println!("No indexed roots configured.");
            } else {
                for r in &cfg.indexer.roots {
                    let exists = expand_home(&r.path).is_dir();
                    let status = if exists { "ok" } else { "missing" };
                    println!("  {}  [{}] ({status})", r.path, r.sensitivity.as_str());
                }
            }
            Ok(())
        }
        RootsSubcommand::Add { path, sensitivity } => {
            let expanded = expand_home(&path);
            if !expanded.is_dir() {
                return Err(format!("Directory does not exist: {}", expanded.display()));
            }
            let norm = normalize(&path);
            let sens = Sensitivity::from_str_loose(&sensitivity);
            if let Some(existing) = cfg
                .indexer
                .roots
                .iter_mut()
                .find(|r| expand_home(&r.path) == expanded || r.path == norm)
            {
                existing.sensitivity = sens;
                println!("[omafind] Updated root {norm} ({})", sens.as_str());
            } else {
                cfg.indexer.roots.push(RootConfig {
                    path: norm.clone(),
                    sensitivity: sens,
                });
                println!("[omafind] Added indexed root {norm} ({})", sens.as_str());
            }
            save_config(&cfg)?;
            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
        RootsSubcommand::Remove { path } => {
            let expanded = expand_home(&path);
            let norm = normalize(&path);
            let before = cfg.indexer.roots.len();
            cfg.indexer
                .roots
                .retain(|r| r.path != path && r.path != norm && expand_home(&r.path) != expanded);
            if cfg.indexer.roots.len() == before {
                return Err(format!("Root not found in config: {path}"));
            }
            save_config(&cfg)?;
            println!("[omafind] Removed indexed root {norm}");
            let _ = Command::new("systemctl")
                .args(["--user", "try-restart", "omafind-d.service"])
                .status();
            Ok(())
        }
    }
}

async fn launch_tui_session(opts: LaunchOptions) -> Result<(), String> {
    if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
        return Err(
            "Interactive TUI requires a terminal (use `omafind search` or `omafind ask` in pipes)."
                .into(),
        );
    }
    match run_tui(opts, |draft| async move {
        drafts::edit_draft_in_editor(&draft).await
    })
    .await?
    {
        TuiExitAction::Done => Ok(()),
        TuiExitAction::HandoffAgy {
            query,
            transcript,
            screen_context,
        } => {
            let extracted_cwd = screen_context.as_deref().and_then(|sc| {
                sc.lines()
                    .find_map(|l| l.trim().strip_prefix("Terminal CWD:"))
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
            });
            let mut ctx_parts = Vec::new();
            if let Some(sc) = screen_context.filter(|s| !s.trim().is_empty()) {
                ctx_parts.push(format!("=== Screen Context ===\n{sc}"));
            }
            if !transcript.trim().is_empty() {
                ctx_parts.push(format!("=== omafind Conversation ===\n{transcript}"));
            }
            cmd_handoff(HandoffOptions {
                cwd: extracted_cwd,
                query: (!query.trim().is_empty()).then_some(query),
                context_file: None,
                inline_context: (!ctx_parts.is_empty()).then(|| ctx_parts.join("\n\n")),
                print_only: false,
                new_window: false,
            })
        }
    }
}

async fn cmd_eval(custom_queries: Vec<String>) -> Result<(), String> {
    use crate::output::{bold, dim, green, yellow};
    use std::time::Instant;

    let mut queries = custom_queries;
    if queries.is_empty() {
        if let Ok(DaemonResponse::ContactsList { contacts }) = send_ipc_request(
            &DaemonRequest::ListContacts {
                query: String::new(),
                limit: 3,
            },
        )
        .await
        {
            for c in contacts.into_iter().take(2) {
                queries.push(format!("can you find the latest message from {}?", c.display_name));
            }
        }
        queries.push("who was the first president of united states?".into());
    }

    println!("{}", bold("omafind Live Retrieval & Latency Eval"));
    let mut latencies_ms: Vec<u128> = Vec::new();
    for q in &queries {
        let t0 = Instant::now();
        let resp = send_ipc_request(&DaemonRequest::UnifiedQuery {
            query: q.clone(),
            limit: 8,
        })
        .await?;
        let ms = t0.elapsed().as_millis();
        latencies_ms.push(ms);
        match resp {
            DaemonResponse::UnifiedResults(u) => {
                let top = u
                    .messages
                    .first()
                    .map(|m| {
                        let lbl = if m.subject.trim().is_empty() {
                            &m.chat_or_folder
                        } else {
                            &m.subject
                        };
                        format!("[{}] {} ({})", m.connector, lbl, m.sender)
                    })
                    .or_else(|| u.docs.first().map(|d| format!("[doc] {}", d.title)))
                    .unwrap_or_else(|| "—".into());
                let top_short: String = top.chars().take(54).collect();
                println!(
                    "  {} {:>4}ms  {:>2}m/{:>2}d  {:<13}  {}  {}",
                    green("✓"),
                    ms,
                    u.messages.len(),
                    u.docs.len(),
                    dim(&u.max_sensitivity),
                    q,
                    dim(&format!("→ {top_short}"))
                );
            }
            DaemonResponse::Error { message } => {
                println!("  {} {:>4}ms  ERROR: {message}  ({q})", yellow("✗"), ms);
            }
            _ => {}
        }
    }
    latencies_ms.sort_unstable();
    if !latencies_ms.is_empty() {
        let p50 = latencies_ms[latencies_ms.len() / 2];
        let p95 = latencies_ms[(latencies_ms.len() * 95 / 100).min(latencies_ms.len() - 1)];
        println!(
            "\n{}",
            dim(&format!(
                "Summary: {} queries · p50={}ms · p95={}ms",
                latencies_ms.len(),
                p50,
                p95
            ))
        );
    }
    Ok(())
}

fn load_and_consume_screen_snapshot() -> (Option<String>, Option<String>) {
    let path = screen_context_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return (None, None);
    };
    let _ = std::fs::remove_file(&path);
    let Ok(payload) = serde_json::from_str::<context::ScreenContextPayload>(&raw) else {
        return (None, None);
    };
    let label = payload
        .window
        .as_ref()
        .map(|w| format!("{} — {}", w.class_name, w.title));
    let body = payload.format_for_prompt();
    ((!body.is_empty()).then_some(body), label)
}

#[tokio::main]
async fn main() {
    // Restore standard UNIX SIGPIPE termination so `omafind search ... | head` exits quietly.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let res = match cli.command {
        None => launch_tui_session(LaunchOptions::default()).await,
        Some(Commands::Daemon) => delegate_to_daemon_bin(&["daemon".to_string()]),
        Some(Commands::Status { json }) => cmd_status(json).await,
        Some(Commands::Doctor) => cmd_doctor().await,
        Some(Commands::Eval { queries }) => cmd_eval(queries).await,
        Some(Commands::Reindex { messages, json }) => cmd_reindex(messages, json).await,
        Some(Commands::Sync { json }) => cmd_sync(json).await,
        Some(Commands::Search {
            query,
            docs,
            mail,
            wa,
            path_prefix,
            from,
            since,
            archived,
            limit,
            include_private,
            json,
            tsv,
        }) => {
            cmd_search(SearchOptions {
                query,
                docs_only: docs,
                mail_only: mail,
                wa_only: wa,
                path_prefix,
                sender: from,
                since_days: since,
                archived,
                include_private,
                limit,
                as_json: json,
                as_tsv: tsv,
            })
            .await
        }
        Some(Commands::Ask {
            query,
            local,
            web,
            deep,
            allow_cloud_once,
            screen,
        }) => {
            let joined = query.join(" ").trim().to_string();
            if joined.is_empty() {
                Err("Provide a question, e.g. `omafind ask \"summarize my latest email\"`".into())
            } else {
                cmd_ask(AskOptions {
                    query: joined,
                    local_only: local,
                    force_web: web,
                    force_llm: deep,
                    allow_cloud_once,
                    include_screen: screen,
                })
                .await
            }
        }
        Some(Commands::Read {
            path,
            start_line,
            max_chars,
            include_private,
            wrap_untrusted,
            json,
        }) => cmd_read(path, start_line, max_chars, include_private, wrap_untrusted, json).await,
        Some(Commands::Thread {
            thread_id,
            limit,
            json,
        }) => cmd_thread(thread_id, limit, json).await,
        Some(Commands::Context {
            behind,
            no_ocr,
            region,
            json,
        }) => cmd_context(behind, no_ocr, region, json),
        Some(Commands::AskScreen { floating }) => {
            let snap = capture_screen_context(false, true);
            if let Err(e) = write_screen_snapshot(&snap) {
                Err(e)
            } else if floating || !std::io::stdout().is_terminal() {
                launch_floating_tui("omafind — Ask Screen", &["hud", "--with-screen"], true)
            } else {
                let (screen_context_text, screen_window_label) = load_and_consume_screen_snapshot();
                launch_tui_session(LaunchOptions {
                    screen_context_text,
                    screen_window_label,
                    ..Default::default()
                })
                .await
            }
        }
        Some(Commands::Hud {
            floating,
            with_screen,
            query,
            draft,
        }) => {
            if floating || !std::io::stdout().is_terminal() {
                let mut owned_args = vec!["hud".to_string()];
                if with_screen {
                    owned_args.push("--with-screen".to_string());
                }
                if let Some(ref q) = query {
                    owned_args.push("--query".to_string());
                    owned_args.push(q.clone());
                }
                if let Some(ref d) = draft {
                    owned_args.push("--draft".to_string());
                    owned_args.push(d.clone());
                }
                let refs: Vec<&str> = owned_args.iter().map(String::as_str).collect();
                let force_respawn = with_screen || query.is_some() || draft.is_some();
                launch_floating_tui("omafind", &refs, force_respawn)
            } else {
                let (screen_context_text, screen_window_label) = if with_screen {
                    load_and_consume_screen_snapshot()
                } else {
                    (None, None)
                };
                let initial_scope = if draft.is_some() {
                    ScopeTab::Drafts
                } else {
                    ScopeTab::All
                };
                launch_tui_session(LaunchOptions {
                    initial_query: query,
                    screen_context_text,
                    screen_window_label,
                    initial_scope,
                    focus_draft_id: draft,
                })
                .await
            }
        }
        Some(Commands::Auth { sub }) => run_auth_command(sub).await,
        Some(Commands::Drafts { sub }) => cmd_drafts(sub).await,
        Some(Commands::Mcp) => run_mcp_server().await,
        Some(Commands::McpSetup { dry_run }) => cmd_mcp_setup(dry_run),
        Some(Commands::Roots { sub }) => cmd_roots(sub).await,
        Some(Commands::Handoff {
            cwd,
            query,
            context_file,
            print_only,
            new_window,
        }) => cmd_handoff(HandoffOptions {
            cwd,
            query,
            context_file,
            inline_context: None,
            print_only,
            new_window,
        }),
    };

    if let Err(err) = res {
        eprintln!("[omafind] error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mcp::{build_mcp_tools_list, merge_mcp_config_at};
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn mcp_setup_handles_empty_and_preserves_existing_servers() {
        let dir = tempdir().unwrap();
        let cfg = dir.path().join("mcp_config.json");
        fs::write(&cfg, "").unwrap();

        merge_mcp_config_at(&cfg, "/usr/local/bin/omafind-cli", false).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(
            parsed["mcpServers"]["omafind"]["command"],
            "/usr/local/bin/omafind-cli"
        );
        assert!(parsed["mcpServers"].get("vicinae").is_none());

        let mut modified = parsed.clone();
        modified["mcpServers"]["custom"] = json!({ "command": "my-tool", "args": [] });
        fs::write(&cfg, serde_json::to_string_pretty(&modified).unwrap()).unwrap();

        merge_mcp_config_at(&cfg, "/opt/bin/omafind-cli", false).unwrap();
        let final_parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(final_parsed["mcpServers"]["custom"]["command"], "my-tool");
        assert_eq!(
            final_parsed["mcpServers"]["omafind"]["command"],
            "/opt/bin/omafind-cli"
        );
    }

    #[test]
    fn tools_list_includes_all_omafind_tools() {
        let list = build_mcp_tools_list();
        let names: Vec<&str> = list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"omafind_get_screen_context"));
        assert!(names.contains(&"omafind_search_documents"));
        assert!(names.contains(&"omafind_read_document"));
        assert!(names.contains(&"omafind_search_messages"));
        assert!(names.contains(&"omafind_query_private"));
        assert!(names.contains(&"omafind_get_thread"));
        assert!(names.contains(&"omafind_create_email_draft"));
        assert!(names.contains(&"omafind_send_email_draft"));
        assert!(!names.contains(&"files_search"));
        assert!(!names.contains(&"clipboard_search_history"));
    }
}
