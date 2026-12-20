//! `omafind-cli`: Thin native Rust CLI, interactive TUI, screen-context capturer, and MCP server
//! (zero dependency on `omafind-daemon` / `whatsapp-rust` / `diesel` for instant rebuilds).

mod ask;
mod auth;
mod bench;
mod chat_stress;
mod context;
mod doctor;
mod drafts;
mod handoff;
mod mail;
mod mcp;
mod output;
mod search;
mod setup;
mod wayland_capture;

use ask::{cmd_ask, AskOptions};
use auth::{run_auth_command, AuthSubcommand};
use clap::{Parser, Subcommand};
use context::{capture_screen_context, cmd_context, write_screen_snapshot};
use doctor::cmd_doctor;
use drafts::{cmd_drafts, DraftsSubcommand};
use handoff::{cmd_handoff, launch_floating_tui, prewarm_stashed_hud, HandoffOptions};
use mcp::{cmd_mcp_setup, run_mcp_server};
use omafind_core::config::{load_or_init_config, save_config, RootConfig};
use omafind_core::db::{IndexDb, IndexStats};
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::{
    config_path, db_path, expand_home, home_dir, screen_context_path, socket_path,
};
use omafind_core::policy::{PolicyMatcher, Sensitivity};
use omafind_tui::{
    run_tui, EditorOutcome, EditorTarget, LaunchOptions, ScopeTab, TuiExitAction,
};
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
    /// Guided first-time setup wizard (Ollama, folders, Email, WhatsApp, MCP)
    Setup {
        /// Run non-interactive checks and starter scaffolding without prompting
        #[arg(long)]
        non_interactive: bool,
    },
    /// Run a retrieval quality (Recall@K / MRR / leaks) or universal public benchmark suite
    Eval {
        /// Run the deterministic offline synthetic SQLCipher + semantic vector eval suite
        #[arg(long)]
        offline: bool,
        /// Run an isolated universal benchmark suite: `beir`, `locomo`, `longmemeval`, `security`, `chat`, or `all`
        #[arg(long)]
        suite: Option<String>,
        /// Cap number of evaluated queries/cases per universal suite (stratified across categories)
        #[arg(long)]
        limit: Option<usize>,
        /// Enable Ollama vector embeddings (hybrid FTS5 + semantic RRF) during universal benchmarks
        #[arg(long)]
        hybrid: bool,
        /// Skip LLM answer synthesis during `locomo`, `longmemeval`, or `security` suites (retrieval/structural only)
        #[arg(long = "no-llm")]
        no_llm: bool,
        /// Override local Ollama chat model for benchmarking (e.g. `gemma4:e2b-text`, `qwen3:4b`)
        #[arg(long)]
        model: Option<String>,
        /// Evaluate a labeled JSON dataset (`Vec<EvalCase>`) against live omafind-d
        #[arg(long)]
        dataset: Option<String>,
        /// Output machine-readable JSON eval report
        #[arg(long)]
        json: bool,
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
        /// Force zero-PII blind cloud DAG planning (`agy` / Gemini 4 Neon) + local Qwen execution
        #[arg(long)]
        plan: bool,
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
    /// List or search installed desktop and Omarchy web applications
    Apps {
        /// Optional fuzzy filter query
        query: Vec<String>,
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Launch a desktop or Omarchy web application natively (via uwsm-app + gtk-launch)
    Open {
        /// App name or desktop ID (omit to open the interactive Apps launcher)
        query: Vec<String>,
    },
    /// Launch the interactive omafind TUI HUD
    Hud {
        #[arg(long)]
        floating: bool,
        /// Silently pre-warm a hidden HUD instance in Hyprland's stash workspace for instant toggle
        #[arg(long)]
        prewarm: bool,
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
    /// List, inspect, scaffold, or run declarative TOML protocol recipes
    Protocol {
        #[command(subcommand)]
        sub: ProtocolSubcommand,
    },
    /// Analyze, triage, find receipts/awaiting-replies, or prune promo mail in local index
    Mail {
        #[command(subcommand)]
        sub: mail::MailSubcommand,
    },
    /// Generate a zero-LLM cross-channel high-signal digest across Email & WhatsApp
    Digest {
        #[arg(long, default_value_t = 7)]
        days: u32,
        #[arg(long, default_value_t = 6)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Inspect or follow WhatsApp Command Centre triggers, confirmations, traces, and responses
    Audit {
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long)]
        status: Option<String>,
        #[arg(long, short = 'f')]
        follow: bool,
        #[arg(long)]
        json: bool,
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
    /// Inspect, search, or consolidate encrypted episodic memory facts (LightMem / SimpleMem)
    Memory {
        #[command(subcommand)]
        sub: MemorySubcommand,
    },
    /// Show a grounded proactive daily brief (upcoming deadlines, awaiting replies, commitments, pending drafts)
    Brief {
        /// Lookahead horizon in days for upcoming renewals and deadlines
        #[arg(long, default_value_t = 14)]
        days: u32,
        /// Hide `private_local` items (workspace/public deadlines only)
        #[arg(long)]
        public_only: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect Hyprland desktop state or run safe gated window/workspace actions (Agent-S ACI)
    Desktop {
        #[command(subcommand)]
        sub: DesktopSubcommand,
    },
}

#[derive(Subcommand)]
enum MemorySubcommand {
    /// List consolidated episodic memory facts (newest first)
    List {
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Search episodic memory facts via FTS5 (<1ms)
    Search {
        query: Vec<String>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Hide `private_local` facts (mirrors cloud/workspace privacy boundary)
        #[arg(long)]
        public_only: bool,
        #[arg(long)]
        json: bool,
    },
    /// Run episodic memory consolidation over indexed messages, docs, and saved chats
    Consolidate {
        /// Rescan from the beginning instead of only new items since the last cursor
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum DesktopSubcommand {
    /// Show compact Hyprland workspace & window snapshot (redacts sensitive windows)
    State {
        #[arg(long)]
        json: bool,
    },
    /// Focus an open window by ref (e.g. w1), address (0x...), class, or title
    Focus {
        target: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Switch to a Hyprland workspace (1..=20)
    Workspace {
        id: i32,
        #[arg(long)]
        json: bool,
    },
    /// Move a window to a target workspace (1..=20) with post-action semantic diff
    Move {
        target: String,
        workspace_id: i32,
        #[arg(long)]
        follow: bool,
        #[arg(long)]
        json: bool,
    },
    /// Toggle floating state on an open window with post-action semantic diff
    Float {
        target: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Launch a desktop or Omarchy web app and report the post-action desktop diff
    Open {
        query: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Close an open window (fails closed unless --confirm is passed; blocks sensitive windows)
    Close {
        target: Vec<String>,
        #[arg(long)]
        confirm: bool,
        #[arg(long)]
        json: bool,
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

#[derive(Subcommand)]
enum ProtocolSubcommand {
    /// List installed protocol recipes and recent persisted runs
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show the steps and TOML definition of a protocol recipe
    Show { name: String },
    /// Execute (or --dry-run preview) a protocol recipe via omafind-d
    Run {
        name: String,
        note: Vec<String>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Resume a failed protocol run from its failed step (defaults to the latest failed run)
    Resume { run_id: Option<String> },
    /// Scaffold a new starter TOML recipe in ~/.config/omafind/protocols/<name>.toml
    New {
        name: String,
        /// Immediately open the newly created recipe in $VISUAL/$EDITOR
        #[arg(short, long)]
        edit: bool,
    },
    /// Edit (or scaffold and edit) a protocol recipe in $VISUAL/$EDITOR
    Edit { name: String },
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

pub(crate) fn run_daemon_subcommand(args: &[&str]) -> Result<(), String> {
    let bin = find_daemon_bin().ok_or_else(|| {
        "omafind-d binary not found (build with `cargo build --release --bin omafind-d` or run `omafind update`).".to_string()
    })?;
    let status = Command::new(&bin)
        .args(args)
        .status()
        .map_err(|e| format!("Failed running {}: {e}", bin.display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("`{} {}` exited with non-zero status.", bin.display(), args.join(" ")))
    }
}

async fn cmd_status(as_json: bool) -> Result<(), String> {
    let cfg = load_or_init_config()?;
    let (
        running,
        pid,
        stats,
        roots,
        email_enabled,
        email_address,
        email_error,
        whatsapp_enabled,
        whatsapp_error,
        ollama,
    ) = match send_ipc_request(&DaemonRequest::Status).await {
        Ok(DaemonResponse::Status {
            pid,
            stats,
            roots,
            email_enabled,
            email_address,
            email_error,
            whatsapp_enabled,
            whatsapp_error,
            ollama,
            ..
        }) => (
            true,
            Some(pid),
            stats,
            roots,
            email_enabled,
            email_address,
            email_error,
            whatsapp_enabled,
            whatsapp_error,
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
                IndexStats::default()
            };
            let roots = PolicyMatcher::from_config(&cfg)
                .map(|p| {
                    p.resolved_roots()
                        .iter()
                        .map(|(r, s)| format!("{} ({})", r.display(), s.as_str()))
                        .collect()
                })
                .unwrap_or_default();
            let email_addr = cfg.connectors.email_display_summary();
            (
                false,
                None,
                stats,
                roots,
                cfg.connectors.has_enabled_email(),
                email_addr,
                None,
                cfg.connectors.whatsapp.enabled,
                None,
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
                "emailError": email_error,
                "whatsappEnabled": whatsapp_enabled,
                "whatsappError": whatsapp_error,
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
        let email_status = if !email_enabled {
            "disabled".to_string()
        } else if let Some(ref err) = email_error {
            format!(
                "{} (ERROR: {err})",
                email_address.as_deref().unwrap_or("enabled")
            )
        } else {
            email_address
                .as_deref()
                .unwrap_or("enabled")
                .to_string()
        };
        let wa_status = if !whatsapp_enabled {
            "disabled".to_string()
        } else if let Some(ref err) = whatsapp_error {
            format!("ERROR: {err}")
        } else if cfg.connectors.whatsapp.read_only {
            "enabled (read-only)".to_string()
        } else {
            "enabled (read+send)".to_string()
        };
        println!("  email:     {email_status} | whatsapp: {wa_status}");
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

fn normalize_root_path(raw: &str) -> String {
    let home = home_dir();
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
}

pub(crate) fn add_indexed_root(path: &str, sensitivity: Sensitivity) -> Result<String, String> {
    let mut cfg = load_or_init_config()?;
    let expanded = expand_home(path);
    if !expanded.is_dir() {
        return Err(format!("Directory does not exist: {}", expanded.display()));
    }
    let norm = normalize_root_path(path);
    let msg = if let Some(existing) = cfg
        .indexer
        .roots
        .iter_mut()
        .find(|r| expand_home(&r.path) == expanded || r.path == norm)
    {
        existing.sensitivity = sensitivity;
        format!("Updated root {norm} ({})", sensitivity.as_str())
    } else {
        cfg.indexer.roots.push(RootConfig {
            path: norm.clone(),
            sensitivity,
        });
        format!("Added indexed root {norm} ({})", sensitivity.as_str())
    };
    save_config(&cfg)?;
    let _ = Command::new("systemctl")
        .args(["--user", "try-restart", "omafind-d.service"])
        .status();
    Ok(msg)
}

async fn cmd_roots(sub: RootsSubcommand) -> Result<(), String> {
    let mut cfg = load_or_init_config()?;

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
            let sens = Sensitivity::parse_strict(&sensitivity)?;
            let msg = add_indexed_root(&path, sens)?;
            println!("[omafind] {msg}");
            Ok(())
        }
        RootsSubcommand::Remove { path } => {
            let expanded = expand_home(&path);
            let norm = normalize_root_path(&path);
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
    match run_tui(opts, |target| async move {
        match target {
            EditorTarget::Draft(draft) => {
                let updated = drafts::edit_draft_in_editor(&draft).await?;
                Ok(EditorOutcome::Draft(Box::new(updated)))
            }
            EditorTarget::File { name, path } => {
                let changed = drafts::open_path_in_editor(&path)?;
                let validation_error = match std::fs::read_to_string(&path) {
                    Ok(raw) => omafind_core::protocols::validate_protocol_toml(&raw).err(),
                    Err(e) => Some(format!("Read error: {e}")),
                };
                Ok(EditorOutcome::File {
                    name,
                    path,
                    changed,
                    validation_error,
                })
            }
        }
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

fn print_eval_report(
    report: &omafind_core::eval::EvalReport,
    thresholds: &omafind_core::eval::EvalThresholds,
    as_json: bool,
) -> Result<(), String> {
    use crate::output::{bold, dim, green, yellow};

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{} {}",
            bold("omafind Retrieval Eval"),
            dim(&format!("({})", report.corpus_label))
        );
        for c in &report.cases {
            let ok = c.recall_at_5 >= 1.0 && c.leak_count == 0;
            let mark = if ok { green("✓") } else { yellow("✗") };
            let rank = c
                .matched_rank
                .map(|r| format!("#{r}"))
                .unwrap_or_else(|| "—".into());
            println!(
                "  {mark} {:>5.1}ms  R@5={:.2}  MRR={:.2}  rank={:<3} leaks={}  {}",
                c.latency_ms, c.recall_at_5, c.mrr_at_10, rank, c.leak_count, c.name
            );
        }
        println!(
            "\n{}",
            dim(&format!(
                "Summary: {} cases · R@1={:.2} · R@5={:.2} · R@10={:.2} · MRR@10={:.2} · leaks={} · p50={:.1}ms · p95={:.1}ms · p99={:.1}ms",
                report.case_count,
                report.mean_recall_at_1,
                report.mean_recall_at_5,
                report.mean_recall_at_10,
                report.mean_mrr_at_10,
                report.total_leaks,
                report.p50_ms,
                report.p95_ms,
                report.p99_ms
            ))
        );
    }
    report
        .check_thresholds(thresholds)
        .map_err(|errs| format!("Eval thresholds failed: {}", errs.join("; ")))
}

async fn cmd_eval(
    offline: bool,
    dataset: Option<String>,
    as_json: bool,
    custom_queries: Vec<String>,
) -> Result<(), String> {
    use crate::output::{bold, dim, green, yellow};
    use omafind_core::eval::{
        run_offline_eval_suite, score_eval_case, EvalCase, EvalReport, EvalThresholds,
    };
    use std::time::Instant;

    if offline {
        let report = run_offline_eval_suite()?;
        return print_eval_report(&report, &EvalThresholds::default(), as_json);
    }

    if let Some(ds_path) = dataset {
        let raw = std::fs::read_to_string(&ds_path)
            .map_err(|e| format!("Failed reading eval dataset `{ds_path}`: {e}"))?;
        let cases: Vec<EvalCase> = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid eval dataset JSON `{ds_path}`: {e}"))?;
        let mut results = Vec::with_capacity(cases.len());
        for case in &cases {
            let t0 = Instant::now();
            let resp = send_ipc_request(&DaemonRequest::UnifiedQuery {
                query: case.query.clone(),
                limit: case.k.max(10),
            })
            .await?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut returned = Vec::new();
            match resp {
                DaemonResponse::UnifiedResults(u) => {
                    if case.scope == "docs" || case.scope == "all" {
                        returned.extend(u.docs.into_iter().map(|d| d.path));
                    }
                    if case.scope == "messages" || case.scope == "all" {
                        returned.extend(u.messages.into_iter().map(|m| m.id));
                    }
                }
                DaemonResponse::Error { message } => {
                    return Err(format!("Daemon error on `{}`: {message}", case.name));
                }
                _ => {}
            }
            results.push(score_eval_case(case, returned, ms));
        }
        let report = EvalReport::from_cases(ds_path, results);
        let thresholds = EvalThresholds {
            max_p95_ms: 500.0,
            ..EvalThresholds::default()
        };
        return print_eval_report(&report, &thresholds, as_json);
    }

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
                queries.push(format!(
                    "can you find the latest message from {}?",
                    c.display_name
                ));
            }
        }
        queries.push("who was the first president of united states?".into());
    }

    if !as_json {
        println!("{}", bold("omafind Live Retrieval & Latency Eval"));
    }
    let mut latencies_ms: Vec<u128> = Vec::new();
    let mut json_rows = Vec::new();
    let mut errors = 0usize;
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
                if as_json {
                    json_rows.push(json!({
                        "query": q,
                        "latency_ms": ms,
                        "messages": u.messages.len(),
                        "docs": u.docs.len(),
                        "max_sensitivity": u.max_sensitivity,
                        "top": top,
                    }));
                } else {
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
            }
            DaemonResponse::Error { message } => {
                errors += 1;
                if as_json {
                    json_rows.push(json!({ "query": q, "latency_ms": ms, "error": message }));
                } else {
                    println!("  {} {:>4}ms  ERROR: {message}  ({q})", yellow("✗"), ms);
                }
            }
            _ => {}
        }
    }
    latencies_ms.sort_unstable();
    let p50 = latencies_ms.get(latencies_ms.len() / 2).copied().unwrap_or(0);
    let p95 = if latencies_ms.is_empty() {
        0
    } else {
        latencies_ms[(latencies_ms.len() * 95 / 100).min(latencies_ms.len() - 1)]
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "queries": json_rows,
                "p50_ms": p50,
                "p95_ms": p95,
                "errors": errors,
            }))
            .map_err(|e| e.to_string())?
        );
    } else if !latencies_ms.is_empty() {
        println!(
            "\n{}",
            dim(&format!(
                "Summary: {} queries · p50={}ms · p95={}ms (tip: run `omafind eval --offline` for Recall@K/MRR CI gate)",
                latencies_ms.len(),
                p50,
                p95
            ))
        );
    }
    if errors > 0 {
        Err(format!("{errors} eval query error(s)"))
    } else {
        Ok(())
    }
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

fn run_async<F>(fut: F) -> Result<(), String>
where
    F: std::future::Future<Output = Result<(), String>>,
{
    // Lean 2-worker Tokio runtime for CLI & TUI (avoids spawning 16–32 idle threads on every launch).
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("Failed initializing async runtime: {e}"))?;
    rt.block_on(fut)
}

fn main() {
    // Restore standard UNIX SIGPIPE termination so `omafind search ... | head` exits quietly.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();

    // Pure synchronous fast-path for latency-critical commands (HUD toggle/launch, Apps, Context,
    // Handoff, Daemon exec) — avoids initializing a Tokio runtime altogether.
    let res: Result<(), String> = match cli.command {
        Some(Commands::Daemon) => delegate_to_daemon_bin(&["daemon".to_string()]),
        Some(Commands::Context {
            behind,
            no_ocr,
            region,
            json,
        }) => cmd_context(behind, no_ocr, region, json),
        Some(Commands::McpSetup { dry_run }) => cmd_mcp_setup(dry_run),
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
        Some(Commands::Hud { prewarm: true, .. }) => prewarm_stashed_hud(),
        Some(Commands::Hud {
            floating,
            prewarm: false,
            with_screen,
            query,
            draft,
        }) if floating || !std::io::stdout().is_terminal() => {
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
        }
        Some(Commands::AskScreen { floating }) if floating || !std::io::stdout().is_terminal() => {
            let snap = capture_screen_context(false, true);
            match write_screen_snapshot(&snap) {
                Err(e) => Err(e),
                Ok(()) => launch_floating_tui("omafind — Ask Screen", &["hud", "--with-screen"], true),
            }
        }
        Some(Commands::Apps { query, limit, json }) => {
            let q = query.join(" ");
            let matches = omafind_core::apps::search_desktop_apps_cached(&q, limit.max(1));
            if json {
                match serde_json::to_string_pretty(&matches) {
                    Ok(s) => {
                        println!("{s}");
                        Ok(())
                    }
                    Err(e) => Err(e.to_string()),
                }
            } else {
                if matches.is_empty() {
                    if q.trim().is_empty() {
                        println!("No launchable XDG desktop applications found.");
                    } else {
                        println!("No applications matching \"{}\".", q.trim());
                    }
                } else {
                    for m in matches {
                        let kind = m.app.compact_badge().trim();
                        let uses = if m.launch_count > 0 {
                            format!(" ({}×)", m.launch_count)
                        } else {
                            String::new()
                        };
                        let desc = if !m.app.comment.is_empty() {
                            format!(" — {}", m.app.comment)
                        } else if !m.app.generic_name.is_empty()
                            && m.app.generic_name != m.app.name
                        {
                            format!(" — {}", m.app.generic_name)
                        } else {
                            String::new()
                        };
                        println!("[{kind:<4}] {} [{}]{uses}{desc}", m.app.name, m.app.id);
                    }
                }
                Ok(())
            }
        }
        Some(Commands::Open { query }) if !query.join(" ").trim().is_empty() => {
            let q = query.join(" ").trim().to_string();
            let matches = omafind_core::apps::search_desktop_apps_cached(&q, 5);
            if let Some(top) = matches.first() {
                omafind_core::apps::launch_desktop_app(&top.app).map(|()| {
                    println!("Launched {} ({})", top.app.name, top.app.id);
                })
            } else {
                Err(format!("No application matching \"{q}\"."))
            }
        }
        Some(Commands::Desktop { sub }) => cmd_desktop(sub),
        other => run_async(dispatch_async_command(other)),
    };

    if let Err(err) = res {
        eprintln!("[omafind] error: {err}");
        std::process::exit(1);
    }
}

async fn dispatch_async_command(command: Option<Commands>) -> Result<(), String> {
    match command {
        None => launch_tui_session(LaunchOptions::default()).await,
        Some(Commands::Status { json }) => cmd_status(json).await,
        Some(Commands::Doctor) => cmd_doctor().await,
        Some(Commands::Eval {
            offline,
            suite,
            limit,
            hybrid,
            no_llm,
            model,
            dataset,
            json,
            queries,
        }) => {
            if let Some(suite_name) = suite {
                bench::cmd_bench_suite(bench::BenchSuiteOptions {
                    suite: suite_name,
                    limit,
                    hybrid,
                    no_llm,
                    model_override: model,
                    as_json: json,
                })
                .await
            } else {
                cmd_eval(offline, dataset, json, queries).await
            }
        }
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
            plan,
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
                    force_plan: plan,
                    deep_plan: plan && deep,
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
        Some(Commands::AskScreen { .. }) => {
            let snap = capture_screen_context(false, true);
            write_screen_snapshot(&snap)?;
            let (screen_context_text, screen_window_label) = load_and_consume_screen_snapshot();
            launch_tui_session(LaunchOptions {
                screen_context_text,
                screen_window_label,
                ..Default::default()
            })
            .await
        }
        Some(Commands::Open { .. }) => {
            launch_tui_session(LaunchOptions {
                initial_scope: ScopeTab::Apps,
                ..Default::default()
            })
            .await
        }
        Some(Commands::Hud {
            with_screen,
            query,
            draft,
            ..
        }) => {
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
        Some(Commands::Auth { sub }) => run_auth_command(sub).await,
        Some(Commands::Setup { non_interactive }) => setup::cmd_setup(non_interactive).await,
        Some(Commands::Drafts { sub }) => cmd_drafts(sub).await,
        Some(Commands::Mcp) => run_mcp_server().await,
        Some(Commands::Roots { sub }) => cmd_roots(sub).await,
        Some(Commands::Protocol { sub }) => cmd_protocol(sub).await,
        Some(Commands::Mail { sub }) => mail::cmd_mail(sub).await,
        Some(Commands::Digest { days, limit, json }) => {
            mail::cmd_mail(mail::MailSubcommand::Digest { days, limit, json }).await
        }
        Some(Commands::Audit {
            limit,
            status,
            follow,
            json,
        }) => cmd_audit(limit, status, follow, json).await,
        Some(Commands::Memory { sub }) => cmd_memory(sub).await,
        Some(Commands::Brief {
            days,
            public_only,
            json,
        }) => cmd_brief(days, !public_only, json).await,
        Some(
            Commands::Daemon
            | Commands::Context { .. }
            | Commands::McpSetup { .. }
            | Commands::Handoff { .. }
            | Commands::Apps { .. }
            | Commands::Desktop { .. },
        ) => Ok(()),
    }
}

async fn cmd_protocol(sub: ProtocolSubcommand) -> Result<(), String> {
    match sub {
        ProtocolSubcommand::List { json } => {
            let _ = omafind_core::protocols::ensure_starter_protocol_if_missing();
            let (protocols, runs) = match send_ipc_request(&DaemonRequest::ListProtocols {
                runs_limit: Some(10),
            })
            .await
            {
                Ok(DaemonResponse::ProtocolsList { protocols, runs }) => (protocols, runs),
                _ => (omafind_core::protocols::load_all_protocols(), Vec::new()),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "protocols": protocols,
                        "recent_runs": runs,
                    }))
                    .unwrap_or_else(|_| "{}".into())
                );
                return Ok(());
            }
            if protocols.is_empty() {
                println!(
                    "No protocols found in {}. Create one with: omafind protocol new <name>",
                    omafind_core::paths::protocols_dir().display()
                );
                return Ok(());
            }
            println!("Protocols ({})", protocols.len());
            println!("---------");
            for p in &protocols {
                let trigs = if p.triggers.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", p.triggers.join(", "))
                };
                println!(
                    "  {} ({} steps){} — {}",
                    p.name,
                    p.steps.len(),
                    trigs,
                    p.description
                );
            }
            if !runs.is_empty() {
                println!("\nRecent Runs");
                println!("-----------");
                for r in runs.iter().take(6) {
                    let ts = omafind_core::util::format_unix_local(r.updated_at);
                    let code = r
                        .challenge_code
                        .as_deref()
                        .map(|c| format!(" · /ok {c}"))
                        .unwrap_or_default();
                    println!("  [{ts}] {} · {} ({}){code}", r.protocol_name, r.status, r.run_id);
                }
            }
            Ok(())
        }
        ProtocolSubcommand::Show { name } => {
            let Some(spec) = omafind_core::protocols::find_protocol(&name) else {
                return Err(format!("Protocol `{name}` not found."));
            };
            println!("Protocol: {} ({})", spec.name, spec.file_path);
            if !spec.description.is_empty() {
                println!("Description: {}", spec.description);
            }
            if !spec.triggers.is_empty() {
                println!("Triggers: {}", spec.triggers.join(", "));
            }
            println!("Steps:");
            for (i, s) in spec.steps.iter().enumerate() {
                let lbl = s.label.as_deref().unwrap_or(&s.id);
                println!("  {}. [{}] {} ({})", i + 1, s.id, lbl, s.op.as_str());
            }
            Ok(())
        }
        ProtocolSubcommand::Run { .. } | ProtocolSubcommand::Resume { .. } => {
            let req = match sub {
                ProtocolSubcommand::Run {
                    name,
                    note,
                    dry_run,
                } => {
                    let note_str = note.join(" ").trim().to_string();
                    DaemonRequest::RunProtocol {
                        name,
                        note: (!note_str.is_empty()).then_some(note_str),
                        dry_run,
                    }
                }
                ProtocolSubcommand::Resume { run_id } => DaemonRequest::ResumeProtocol { run_id },
                _ => unreachable!(),
            };
            match send_ipc_request(&req).await? {
                DaemonResponse::ProtocolRunOutcome { run } => {
                    println!(
                        "Protocol `{}` [{}] — {}",
                        run.protocol_name, run.run_id, run.status
                    );
                    for step in &run.trace_steps {
                        println!("  {step}");
                    }
                    if !run.summary.trim().is_empty() {
                        println!("\n{}", run.summary.trim());
                    }
                    if run.status == "failed" {
                        return Err(format!("Protocol `{}` failed.", run.protocol_name));
                    }
                    Ok(())
                }
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected daemon response.".into()),
            }
        }
        ProtocolSubcommand::New { name, edit } => {
            let path = omafind_core::protocols::write_protocol_scaffold(&name)?;
            println!("Created protocol recipe: {}", path.display());
            if edit {
                drafts::open_path_in_editor(&path)?;
                let raw = std::fs::read_to_string(&path)
                    .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
                omafind_core::protocols::validate_protocol_toml(&raw)?;
                println!("Validated protocol recipe: {}", path.display());
            }
            Ok(())
        }
        ProtocolSubcommand::Edit { name } => {
            let path = if let Some(spec) = omafind_core::protocols::find_protocol(&name) {
                PathBuf::from(spec.file_path)
            } else {
                let p = omafind_core::protocols::write_protocol_scaffold(&name)?;
                println!("Scaffolded new protocol recipe: {}", p.display());
                p
            };
            let changed = drafts::open_path_in_editor(&path)?;
            let raw = std::fs::read_to_string(&path)
                .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
            let spec = omafind_core::protocols::validate_protocol_toml(&raw)?;
            println!(
                "{} protocol `{}` ({} step{}, {})",
                if changed { "Updated" } else { "Validated" },
                spec.name,
                spec.steps.len(),
                if spec.steps.len() == 1 { "" } else { "s" },
                path.display()
            );
            Ok(())
        }
    }
}

async fn cmd_audit(
    limit: usize,
    status: Option<String>,
    follow: bool,
    json: bool,
) -> Result<(), String> {
    use omafind_core::util::format_unix_local;

    let fetch = |lim: usize, st: Option<String>| async move {
        match send_ipc_request(&DaemonRequest::ListRemoteAudit {
            limit: Some(lim),
            status: st.clone(),
        })
        .await
        {
            Ok(DaemonResponse::RemoteAuditList { entries }) => Ok(entries),
            Ok(DaemonResponse::Error { message }) => Err(message),
            _ => {
                let db = IndexDb::open(&db_path())?;
                db.list_remote_audit(lim, st.as_deref())
            }
        }
    };

    let print_entry = |e: &omafind_core::db::RemoteAuditRecord| {
        if json {
            if let Ok(line) = serde_json::to_string(e) {
                println!("{line}");
            }
            return;
        }
        let ts = format_unix_local(e.updated_at);
        let dur = e
            .elapsed_ms
            .map(|ms| {
                if ms >= 1000 {
                    format!(" ({:.1}s)", ms as f64 / 1000.0)
                } else {
                    format!(" ({ms}ms)")
                }
            })
            .unwrap_or_default();
        let code_tag = e
            .challenge_code
            .as_deref()
            .map(|c| format!(" [code:{c}]"))
            .unwrap_or_default();
        let job_tag = e
            .job_id
            .as_deref()
            .map(|j| format!(" [job:{j}]"))
            .unwrap_or_default();
        let sess_tag = e
            .conversation_id
            .as_deref()
            .map(|c| {
                if c.starts_with("wa-") || c.starts_with("chat-") || e.verb.starts_with("/ask") {
                    let s = c
                        .strip_prefix("wa-")
                        .or_else(|| c.strip_prefix("chat-"))
                        .unwrap_or(c);
                    format!(" [chat:{}]", &s[..s.len().min(8)])
                } else {
                    let short = c.split('-').next().unwrap_or(c);
                    format!(" [agy:{short}]")
                }
            })
            .unwrap_or_default();
        println!(
            "[{ts}] {:<16} {:<8}{code_tag}{job_tag}{sess_tag}{dur}  {}",
            e.status, e.verb, e.command_text
        );
        if let Some(ref cid) = e.conversation_id {
            if cid.starts_with("wa-") || cid.starts_with("chat-") || e.verb.starts_with("/ask") {
                println!("    · chat thread: {cid} (open via /history in TUI)");
            } else {
                println!("    · resume: agy -r {cid}");
            }
        }
        for step in &e.trace_steps {
            println!("    · {step}");
        }
        if !e.response_text.trim().is_empty() {
            let preview: String = e
                .response_text
                .lines()
                .take(4)
                .collect::<Vec<_>>()
                .join("\n      ");
            println!("    → {preview}");
        }
    };

    let mut initial = fetch(limit, status.clone()).await?;
    initial.reverse(); // chronological oldest -> newest for terminal reading
    let mut seen: std::collections::HashMap<String, (i64, String, usize)> =
        std::collections::HashMap::new();
    if initial.is_empty() && !json && !follow {
        println!("No WhatsApp Command Centre audit events recorded yet.");
        return Ok(());
    }
    for e in &initial {
        print_entry(e);
        seen.insert(
            e.id.clone(),
            (e.updated_at, e.status.clone(), e.trace_steps.len()),
        );
    }
    if !follow {
        return Ok(());
    }

    let mut seq = match send_ipc_request(&DaemonRequest::WaitForUpdate {
        since_seq: 0,
        timeout_ms: Some(1000),
    })
    .await
    {
        Ok(DaemonResponse::UpdateNotification { seq, .. }) => seq,
        _ => 0,
    };

    loop {
        match send_ipc_request(&DaemonRequest::WaitForUpdate {
            since_seq: seq,
            timeout_ms: Some(15_000),
        })
        .await
        {
            Ok(DaemonResponse::UpdateNotification {
                seq: next_seq,
                changed,
                ..
            }) => {
                seq = next_seq;
                if !changed {
                    continue;
                }
            }
            Err(_) => {
                // Avoid a busy-wait spin when `omafind-d` is restarting or offline.
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            Ok(_) => {}
        }
        if let Ok(mut entries) = fetch(limit.max(20), status.clone()).await {
            entries.reverse();
            for e in entries {
                let sig = (e.updated_at, e.status.clone(), e.trace_steps.len());
                if seen.get(&e.id) != Some(&sig) {
                    print_entry(&e);
                    seen.insert(e.id, sig);
                }
            }
        }
    }
}

fn cmd_desktop(sub: DesktopSubcommand) -> Result<(), String> {
    use omafind_core::desktop_aci::{
        capture_desktop_state, close_window, focus_window, launch_app_with_diff, switch_workspace,
    };
    match sub {
        DesktopSubcommand::State { json } => {
            let snap = capture_desktop_state()?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", snap.render_compact(40));
            }
            Ok(())
        }
        DesktopSubcommand::Focus { target, json } => {
            let t = target.join(" ");
            let res = focus_window(t.trim())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
        DesktopSubcommand::Workspace { id, json } => {
            let res = switch_workspace(id)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
        DesktopSubcommand::Move {
            target,
            workspace_id,
            follow,
            json,
        } => {
            let res =
                omafind_core::desktop_aci::move_window_to_workspace(target.trim(), workspace_id, follow)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
        DesktopSubcommand::Float { target, json } => {
            let t = target.join(" ");
            let res = omafind_core::desktop_aci::toggle_window_floating(t.trim())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
        DesktopSubcommand::Open { query, json } => {
            let q = query.join(" ");
            let res = launch_app_with_diff(q.trim())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
        DesktopSubcommand::Close {
            target,
            confirm,
            json,
        } => {
            let t = target.join(" ");
            let res = close_window(t.trim(), confirm)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", res.message);
                println!("{}", res.diff.render_compact());
            }
            Ok(())
        }
    }
}

async fn cmd_brief(days: u32, allow_private: bool, as_json: bool) -> Result<(), String> {
    let horizon_days = days.clamp(1, 90);
    let brief = match send_ipc_request(&DaemonRequest::DailyBrief {
        horizon_days,
        allow_private,
    })
    .await
    {
        Ok(DaemonResponse::DailyBrief(b)) => b,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(e) if e.starts_with("Daemon offline") => {
            let cfg = load_or_init_config()?;
            IndexDb::open(&db_path())?.generate_daily_brief(
                &cfg.connectors.own_emails_csv(),
                horizon_days,
                allow_private,
            )?
        }
        Err(e) => return Err(e),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&brief).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", brief.render_markdown());
    }
    Ok(())
}

async fn cmd_memory(sub: MemorySubcommand) -> Result<(), String> {
    use omafind_core::util::format_unix_local;

    let print_facts = |facts: &[omafind_core::db::MemoryFactRecord], as_json: bool| -> Result<(), String> {
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(facts).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
        if facts.is_empty() {
            println!("No episodic memory facts recorded yet. Run: omafind memory consolidate --full");
            return Ok(());
        }
        println!("Episodic Memory Facts ({})", facts.len());
        println!("--------------------------");
        for f in facts {
            let dt = if f.source_date > 0 {
                format_unix_local(f.source_date)
            } else {
                "undated".to_string()
            };
            println!(
                "  [{}] {}: {} = {}  ({} · {})",
                f.sensitivity, f.entity, f.fact_key, f.fact_value, dt, f.source_ref
            );
        }
        Ok(())
    };

    match sub {
        MemorySubcommand::List { limit, json } => {
            let facts = match send_ipc_request(&DaemonRequest::ListMemoryFacts {
                limit: Some(limit),
            })
            .await
            {
                Ok(DaemonResponse::MemoryFacts { facts }) => facts,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.list_memory_facts(limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            print_facts(&facts, json)
        }
        MemorySubcommand::Search {
            query,
            limit,
            public_only,
            json,
        } => {
            let q = query.join(" ").trim().to_string();
            if q.is_empty() {
                return Err("Provide a search query, e.g. `omafind memory search \"CloudOne\"`".into());
            }
            let allow_private = !public_only;
            let facts = match send_ipc_request(&DaemonRequest::SearchMemoryFacts {
                query: q.clone(),
                allow_private,
                limit,
            })
            .await
            {
                Ok(DaemonResponse::MemoryFacts { facts }) => facts,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.search_memory_facts(&q, allow_private, limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            print_facts(&facts, json)
        }
        MemorySubcommand::Consolidate { full, json } => {
            let stats = match send_ipc_request(&DaemonRequest::ConsolidateMemory {
                full_rescan: full,
            })
            .await
            {
                Ok(DaemonResponse::MemoryConsolidated(stats)) => stats,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    let db = IndexDb::open(&db_path())?;
                    db.consolidate_episodic_memory(
                        if full { 500 } else { 150 },
                        if full { 200 } else { 80 },
                        if full { 50 } else { 20 },
                        full,
                    )?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Episodic memory consolidated: {} message(s), {} doc(s), {} chat(s) scanned -> {} fact(s) upserted ({} total in encrypted store).",
                    stats.messages_scanned,
                    stats.docs_scanned,
                    stats.threads_scanned,
                    stats.facts_upserted,
                    stats.total_facts
                );
            }
            Ok(())
        }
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
        assert!(names.contains(&"omafind_desktop_state"));
        assert!(names.contains(&"omafind_search_documents"));
        assert!(names.contains(&"omafind_read_document"));
        assert!(names.contains(&"omafind_search_messages"));
        assert!(names.contains(&"omafind_query_private"));
        assert!(names.contains(&"omafind_get_thread"));
        assert!(names.contains(&"omafind_create_email_draft"));
        assert!(names.contains(&"omafind_create_whatsapp_draft"));
        assert!(names.contains(&"omafind_send_email_draft"));
        assert!(names.contains(&"omafind_search_memory"));
        assert!(names.contains(&"omafind_mail_triage"));
        assert!(names.contains(&"omafind_list_contacts"));
        assert!(names.contains(&"omafind_daily_brief"));
        assert!(names.contains(&"omafind_desktop_action"));
        assert!(!names.contains(&"files_search"));
        assert!(!names.contains(&"clipboard_search_history"));
    }
}
