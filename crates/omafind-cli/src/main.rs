mod auth;
mod mcp;

use auth::{run_auth_command, AuthSubcommand};
use clap::{Parser, Subcommand};
use mcp::{cmd_mcp_setup, run_mcp_server};
use omafind_connectors::email::imap::sync_email_account;
use omafind_core::config::{
    config_path, db_path, ensure_secure_dir, expand_home, home_dir, load_or_init_config,
    OmafindConfig, PolicyMatcher,
};
use omafind_core::db::IndexDb;
use omafind_core::ipc::{
    read_document_safe, send_ipc_request, socket_path, DaemonRequest, DaemonResponse,
};
use omafind_core::ollama::OllamaClient;
use omafind_core::redact::redact_secrets;
use omafind_core::vault::SecretVault;
use omafind_daemon::{full_scan_with_options, run_daemon, DaemonState};
use serde_json::json;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(name = "omafind-engine", version, about = "Native local context engine & MCP server for omafind")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the background indexer and Unix-socket IPC daemon (omafind-d)
    Daemon,
    /// Check daemon health, indexed counts, email connector status, and configured roots
    Status {
        #[arg(long)]
        json: bool,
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
    /// Search local indexed documents (Markdown, PDF, notes, code)
    Search {
        query: String,
        #[arg(long)]
        path_prefix: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        include_private: bool,
        #[arg(long)]
        json: bool,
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
    /// Configure & test personal connector credentials stored in Linux Secret Service
    Auth {
        #[command(subcommand)]
        sub: AuthSubcommand,
    },
    /// List, confirm, or discard pending email drafts
    Drafts {
        #[command(subcommand)]
        sub: DraftsSubcommand,
    },
    /// Run stdio MCP server (JSON-RPC 2.0) for Antigravity CLI and compatible agents
    Mcp,
    /// Configure vicinae + omafind MCP servers in ~/.gemini/config/mcp_config.json
    McpSetup {
        #[arg(long)]
        dry_run: bool,
    },
    /// Hand off Vicinae screen/search context into a floating Antigravity (agy) session
    Handoff {
        #[arg(long)]
        cwd: Option<String>,
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        context_file: Option<String>,
        #[arg(long)]
        print_only: bool,
    },
}

#[derive(Subcommand)]
enum DraftsSubcommand {
    /// List pending (or all recent) drafts
    List {
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Interactively review and send a pending draft from the terminal
    Confirm { draft_id: String },
    /// Discard a pending draft
    Discard { draft_id: String },
}

pub fn find_omafind_wrapper_bin() -> String {
    let candidate = home_dir().join(".local").join("bin").join("omafind");
    if candidate.exists() {
        return candidate.to_string_lossy().into_owned();
    }
    "omafind".to_string()
}

fn direct_state(cfg: &OmafindConfig) -> Result<DaemonState, String> {
    let db_file = db_path();
    let db = IndexDb::open(&db_file)?;
    DaemonState::new(cfg.clone(), db, db_file, SecretVault::Keyring)
}

async fn cmd_status(as_json: bool) -> Result<(), String> {
    let cfg = load_or_init_config()?;
    match send_ipc_request(&DaemonRequest::Status).await {
        Ok(DaemonResponse::Status {
            pid,
            stats,
            roots,
            email_enabled,
            email_address,
            whatsapp_enabled,
            ollama,
        }) => {
            if as_json {
                println!(
                    "{}",
                    json!({
                        "daemonRunning": true,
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
            } else {
                println!("omafind-d running (pid {pid})");
                println!("  socket:    {}", socket_path().display());
                println!(
                    "  documents: {} ({} chunks, {} embedded)",
                    stats.document_count, stats.chunk_count, stats.embedded_chunks_count
                );
                println!(
                    "  messages:  {} total ({} email, {} whatsapp) | pending drafts: {}",
                    stats.message_count, stats.email_count, stats.whatsapp_count, stats.pending_drafts_count
                );
                println!(
                    "  email:     {} | whatsapp: {}",
                    if email_enabled {
                        email_address.as_deref().unwrap_or("enabled")
                    } else {
                        "disabled"
                    },
                    if whatsapp_enabled { "enabled (read-only)" } else { "disabled" }
                );
                println!(
                    "  ollama:    {} ({})",
                    if ollama.reachable { "online" } else { "offline" },
                    ollama.chat_model
                );
                println!("  roots:     {}", roots.join(", "));
            }
            Ok(())
        }
        _ => {
            let ollama = OllamaClient::new(&cfg.ollama.url)
                .ok();
            let ollama_health = match ollama {
                Some(c) => Some(c.health_check(cfg.ollama.enabled, &cfg.ollama.chat_model, &cfg.ollama.embed_model).await),
                None => None,
            };
            let db_file = db_path();
            let stats = if db_file.exists() {
                IndexDb::open(&db_file)?.stats(Some(&db_file))?
            } else {
                omafind_core::db::IndexStats {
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
            if as_json {
                println!(
                    "{}",
                    json!({
                        "daemonRunning": false,
                        "socket": socket_path(),
                        "config": config_path(),
                        "emailEnabled": cfg.connectors.email.enabled,
                        "whatsappEnabled": cfg.connectors.whatsapp.enabled,
                        "ollama": ollama_health,
                        "stats": stats,
                    })
                );
            } else {
                println!("omafind-d offline");
                println!(
                    "  cached: {} docs, {} messages, {} pending drafts",
                    stats.document_count, stats.message_count, stats.pending_drafts_count
                );
            }
            Ok(())
        }
    }
}

async fn cmd_reindex(include_messages: bool, as_json: bool) -> Result<(), String> {
    let summary = match send_ipc_request(&DaemonRequest::Reindex { include_messages }).await {
        Ok(DaemonResponse::Reindexed(s)) => s,
        _ => {
            let cfg = load_or_init_config()?;
            let st = direct_state(&cfg)?;
            full_scan_with_options(&st, include_messages)?
        }
    };
    if as_json {
        println!("{}", serde_json::to_string(&summary).map_err(|e| e.to_string())?);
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
        _ => {
            let cfg = load_or_init_config()?;
            if !cfg.connectors.email.enabled {
                return Err("Email connector is disabled (run: omafind auth add email)".into());
            }
            let creds = SecretVault::Keyring
                .load_email_credentials(&cfg.connectors.email.account_name)
                .await?
                .ok_or_else(|| "No email credentials stored in Secret Service".to_string())?;
            let db = Mutex::new(IndexDb::open(&db_path())?);
            sync_email_account(&cfg.connectors.email, &creds, &db).await?
        }
    };
    if as_json {
        println!("{}", serde_json::to_string(&summary).map_err(|e| e.to_string())?);
    } else {
        println!(
            "Synced {} folder(s) in {}ms ({} messages upserted)",
            summary.folders_synced, summary.duration_ms, summary.messages_upserted
        );
    }
    Ok(())
}

pub async fn run_search(
    query: String,
    path_prefix: Option<String>,
    file_types: Option<Vec<String>>,
    include_private: bool,
    limit: usize,
) -> Result<Vec<omafind_core::db::DocumentHit>, String> {
    let req = DaemonRequest::SearchDocuments {
        query: query.clone(),
        path_prefix: path_prefix.clone(),
        file_types: file_types.clone(),
        allow_private: include_private,
        limit,
    };
    match send_ipc_request(&req).await {
        Ok(DaemonResponse::SearchResults { hits }) => Ok(hits),
        Ok(DaemonResponse::Error { message }) => Err(message),
        _ => {
            let db = IndexDb::open(&db_path())?;
            let expanded_prefix = path_prefix.as_deref().map(expand_home).map(|p| {
                fs::canonicalize(&p)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .into_owned()
            });
            db.search_documents(
                &query,
                expanded_prefix.as_deref(),
                file_types.as_deref(),
                include_private,
                limit,
            )
        }
    }
}

async fn cmd_search(
    query: String,
    path_prefix: Option<String>,
    limit: usize,
    include_private: bool,
    as_json: bool,
) -> Result<(), String> {
    let hits = run_search(query, path_prefix, None, include_private, limit).await?;
    if as_json {
        println!("{}", json!({ "hits": hits }));
    } else if hits.is_empty() {
        println!("No matching indexed documents found.");
    } else {
        for (idx, hit) in hits.iter().enumerate() {
            println!(
                "{}. {} [{}:{}] ({})\n   {}\n",
                idx + 1,
                hit.path,
                hit.start_line,
                hit.end_line,
                hit.sensitivity,
                hit.snippet.replace('\n', " ")
            );
        }
    }
    Ok(())
}

pub async fn run_read(
    path: String,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    include_private: bool,
    wrap_as_untrusted: bool,
) -> Result<omafind_core::ipc::ReadDocumentPayload, String> {
    let req = DaemonRequest::ReadDocument {
        path: path.clone(),
        start_line,
        max_chars,
        allow_private: include_private,
        wrap_untrusted: wrap_as_untrusted,
    };
    match send_ipc_request(&req).await {
        Ok(DaemonResponse::DocumentContent(payload)) => Ok(payload),
        Ok(DaemonResponse::Error { message }) => Err(message),
        _ => {
            let cfg = load_or_init_config()?;
            let policy = PolicyMatcher::from_config(&cfg)?;
            read_document_safe(
                &policy,
                &path,
                start_line,
                max_chars,
                include_private,
                wrap_as_untrusted,
                cfg.indexer.max_file_size_mb,
            )
        }
    }
}

async fn cmd_read(
    path: String,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    include_private: bool,
    wrap_as_untrusted: bool,
    as_json: bool,
) -> Result<(), String> {
    let doc = run_read(path, start_line, max_chars, include_private, wrap_as_untrusted).await?;
    if as_json {
        println!("{}", serde_json::to_string(&doc).map_err(|e| e.to_string())?);
    } else {
        println!(
            "# {} (lines {}-{} of {}, {})\n\n{}",
            doc.path, doc.start_line, doc.end_line, doc.total_lines, doc.sensitivity, doc.content
        );
    }
    Ok(())
}

async fn cmd_drafts(sub: DraftsSubcommand) -> Result<(), String> {
    match sub {
        DraftsSubcommand::List { all, json } => {
            let drafts = match send_ipc_request(&DaemonRequest::ListDrafts { include_closed: all }).await {
                Ok(DaemonResponse::DraftsList { drafts }) => drafts,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                _ => IndexDb::open(&db_path())?.list_drafts(all)?,
            };
            if json {
                println!("{}", serde_json::to_string(&json!({ "drafts": drafts })).unwrap());
            } else if drafts.is_empty() {
                println!("No drafts.");
            } else {
                for d in drafts {
                    println!("{} [{}] -> {} | {}", d.draft_id, d.status, d.to.join(", "), d.subject);
                }
            }
            Ok(())
        }
        DraftsSubcommand::Confirm { draft_id } => {
            let entries = match send_ipc_request(&DaemonRequest::ListPendingApprovals).await {
                Ok(DaemonResponse::PendingApprovals { entries }) => entries,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) => return Err(format!("omafind-d must be running to dispatch drafts: {e}")),
                _ => return Err("Unexpected daemon response".into()),
            };
            let entry = entries
                .into_iter()
                .find(|e| e.draft.draft_id == draft_id)
                .ok_or_else(|| format!("Pending draft '{draft_id}' not found"))?;
            println!("To:      {}", entry.draft.to.join(", "));
            if !entry.draft.cc.is_empty() {
                println!("Cc:      {}", entry.draft.cc.join(", "));
            }
            println!("Subject: {}", entry.draft.subject);
            println!("---\n{}\n---", entry.draft.body);
            print!("Send this email now? [y/N]: ");
            io::stdout().flush().map_err(|e| e.to_string())?;
            let mut ans = String::new();
            io::stdin().read_line(&mut ans).map_err(|e| e.to_string())?;
            let approve = matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes");
            match send_ipc_request(&DaemonRequest::ResolveDraft {
                draft_id,
                approve,
                challenge: entry.challenge,
            })
            .await?
            {
                DaemonResponse::SendOutcome(out) => {
                    println!("Result: {} ({})", out.outcome, out.sent_message_id.unwrap_or_default());
                    Ok(())
                }
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected daemon response".into()),
            }
        }
        DraftsSubcommand::Discard { draft_id } => {
            match send_ipc_request(&DaemonRequest::ResolveDraft {
                draft_id,
                approve: false,
                challenge: None,
            })
            .await?
            {
                DaemonResponse::SendOutcome(out) => {
                    println!("Draft {}: {}", out.draft_id, out.outcome);
                    Ok(())
                }
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected daemon response".into()),
            }
        }
    }
}

fn cmd_handoff(
    cwd: Option<String>,
    query: Option<String>,
    context_file: Option<String>,
    print_only: bool,
) -> Result<(), String> {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let handoff_path = runtime.join(format!("omafind-handoff-{epoch}-{}.json", std::process::id()));

    let context_body = if let Some(cf) = context_file {
        let content = fs::read_to_string(&cf).unwrap_or_default();
        let _ = fs::remove_file(&cf);
        redact_secrets(&content)
    } else {
        String::new()
    };

    let payload = json!({
        "query": query.as_deref().unwrap_or(""),
        "cwd": cwd.as_deref().unwrap_or(""),
        "context": context_body,
    });

    if let Some(parent) = handoff_path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    fs::write(
        &handoff_path,
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())?;
    let _ = fs::set_permissions(&handoff_path, fs::Permissions::from_mode(0o600));

    if print_only {
        println!("{}", handoff_path.display());
        return Ok(());
    }

    let target_dir = cwd
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(expand_home)
        .filter(|p| p.is_dir())
        .unwrap_or_else(home_dir);

    let prompt = build_handoff_prompt(query.as_deref(), &handoff_path);
    let inner_cmd = format!(
        "cd {} && cat <<'OMAFIND_EOF'\n{}\nOMAFIND_EOF\nrm -f {}; exec ${{SHELL:-bash}}",
        shell_escape(&target_dir.to_string_lossy()),
        prompt,
        shell_escape(&handoff_path.to_string_lossy()),
    );

    let launch_cmd = format!(
        "cd {} && if command -v agy >/dev/null 2>&1; then agy {}; else {}; fi",
        shell_escape(&target_dir.to_string_lossy()),
        shell_escape(&prompt),
        inner_cmd,
    );

    Command::new("setsid")
        .args([
            "uwsm-app",
            "--",
            "xdg-terminal-exec",
            "--app-id=org.omarchy.terminal",
            "--title=Antigravity (omafind)",
            "-e",
            "bash",
            "-lc",
            &format!("{launch_cmd}; rm -f {}", shell_escape(&handoff_path.to_string_lossy())),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed launching Antigravity terminal: {e}"))?;

    Ok(())
}

fn build_handoff_prompt(query: Option<&str>, handoff_path: &std::path::Path) -> String {
    let q = query.unwrap_or("").trim();
    if q.is_empty() {
        format!(
            "Read my captured desktop context from {} (then delete that temp file) and help me with what is on my screen.",
            handoff_path.display()
        )
    } else {
        format!(
            "Task: {q}\n\nFirst read my captured desktop/search context from {} (and delete that temp file), and also use omafind MCP tools (`omafind_search_documents`, `omafind_read_document`, `omafind_search_messages`, `omafind_create_email_draft`) as needed.",
            handoff_path.display()
        )
    }
}

fn shell_escape(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Daemon => match load_or_init_config() {
            Ok(cfg) => run_daemon(cfg, db_path(), socket_path()).await,
            Err(e) => Err(e),
        },
        Commands::Status { json } => cmd_status(json).await,
        Commands::Reindex { messages, json } => cmd_reindex(messages, json).await,
        Commands::Sync { json } => cmd_sync(json).await,
        Commands::Search {
            query,
            path_prefix,
            limit,
            include_private,
            json,
        } => cmd_search(query, path_prefix, limit, include_private, json).await,
        Commands::Read {
            path,
            start_line,
            max_chars,
            include_private,
            wrap_untrusted,
            json,
        } => cmd_read(path, start_line, max_chars, include_private, wrap_untrusted, json).await,
        Commands::Auth { sub } => run_auth_command(sub).await,
        Commands::Drafts { sub } => cmd_drafts(sub).await,
        Commands::Mcp => run_mcp_server().await,
        Commands::McpSetup { dry_run } => cmd_mcp_setup(dry_run),
        Commands::Handoff {
            cwd,
            query,
            context_file,
            print_only,
        } => cmd_handoff(cwd, query, context_file, print_only),
    };

    if let Err(err) = res {
        eprintln!("[omafind-engine] error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mcp::{build_mcp_tools_list, merge_mcp_config_at};
    use tempfile::tempdir;

    #[test]
    fn mcp_setup_handles_empty_and_preserves_existing_servers() {
        let dir = tempdir().unwrap();
        let cfg = dir.path().join("mcp_config.json");
        fs::write(&cfg, "").unwrap();

        merge_mcp_config_at(&cfg, "/usr/local/bin/omafind", false).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["vicinae"]["command"], "vicinae");
        assert_eq!(
            parsed["mcpServers"]["omafind"]["command"],
            "/usr/local/bin/omafind"
        );

        let mut modified = parsed.clone();
        modified["mcpServers"]["custom"] = json!({ "command": "my-tool", "args": [] });
        fs::write(&cfg, serde_json::to_string_pretty(&modified).unwrap()).unwrap();

        merge_mcp_config_at(&cfg, "/opt/bin/omafind", false).unwrap();
        let final_parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(final_parsed["mcpServers"]["custom"]["command"], "my-tool");
        assert_eq!(
            final_parsed["mcpServers"]["omafind"]["command"],
            "/opt/bin/omafind"
        );
    }

    #[test]
    fn tools_list_includes_email_tools_with_no_vicinae_overlap() {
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
