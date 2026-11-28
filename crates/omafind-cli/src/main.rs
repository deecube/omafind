use clap::{Parser, Subcommand};
use omafind_core::config::{
    config_path, db_path, ensure_secure_dir, ensure_secure_file, expand_home, home_dir,
    load_or_init_config, OmafindConfig, PolicyMatcher,
};
use omafind_core::db::IndexDb;
use omafind_core::ipc::{
    append_audit, read_document_safe, send_ipc_request, socket_path, DaemonRequest,
    DaemonResponse,
};
use omafind_core::redact::{redact_secrets, wrap_untrusted};
use omafind_daemon::{full_scan, run_daemon, DaemonState};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader};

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
    /// Check daemon health, indexed counts, and configured roots
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Scan and update the local FTS5 index now
    Reindex {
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

fn direct_state(cfg: &OmafindConfig) -> Result<DaemonState, String> {
    let policy = PolicyMatcher::from_config(cfg)?;
    let db_file = db_path();
    let db = IndexDb::open(&db_file)?;
    Ok(DaemonState {
        config: cfg.clone(),
        policy,
        db: Mutex::new(db),
        db_file,
    })
}

async fn cmd_status(as_json: bool) -> Result<(), String> {
    let _ = load_or_init_config()?;
    match send_ipc_request(&DaemonRequest::Status).await {
        Ok(DaemonResponse::Status { pid, stats, roots }) => {
            if as_json {
                println!(
                    "{}",
                    json!({
                        "daemonRunning": true,
                        "pid": pid,
                        "socket": socket_path(),
                        "config": config_path(),
                        "stats": stats,
                        "roots": roots,
                    })
                );
            } else {
                println!("omafind-d running (pid {pid})");
                println!("  socket:    {}", socket_path().display());
                println!("  documents: {} ({} chunks)", stats.document_count, stats.chunk_count);
                println!("  roots:     {}", roots.join(", "));
            }
            Ok(())
        }
        _ => {
            let db_file = db_path();
            let stats = if db_file.exists() {
                IndexDb::open(&db_file)?.stats(Some(&db_file))?
            } else {
                omafind_core::db::IndexStats {
                    document_count: 0,
                    chunk_count: 0,
                    message_count: 0,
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
                        "stats": stats,
                    })
                );
            } else {
                println!("omafind-d offline");
                println!("  documents cached: {} ({} chunks)", stats.document_count, stats.chunk_count);
            }
            Ok(())
        }
    }
}

async fn cmd_reindex(as_json: bool) -> Result<(), String> {
    let summary = match send_ipc_request(&DaemonRequest::Reindex).await {
        Ok(DaemonResponse::Reindexed(s)) => s,
        _ => {
            let cfg = load_or_init_config()?;
            let st = direct_state(&cfg)?;
            full_scan(&st)?
        }
    };
    if as_json {
        println!("{}", serde_json::to_string(&summary).map_err(|e| e.to_string())?);
    } else {
        println!(
            "Reindexed in {}ms: {} updated, {} unchanged, {} removed",
            summary.duration_ms, summary.indexed, summary.skipped, summary.removed
        );
    }
    Ok(())
}

async fn run_search(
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
            let _ = load_or_init_config()?;
            let db = IndexDb::open(&db_path())?;
            let expanded_prefix = path_prefix.as_deref().map(expand_home).map(|p| {
                fs::canonicalize(&p)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .into_owned()
            });
            db.search_documents(&query, expanded_prefix.as_deref(), file_types.as_deref(), include_private, limit)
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

async fn run_read(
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

fn build_mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "omafind_get_screen_context",
                "title": "Get Screen Context",
                "description": "Capture the currently visible Wayland window (or window behind terminal), terminal working directory/command, active selection, clipboard, visible windows, and in-memory dark-mode OCR text. Automatically blocks password managers and private browser windows.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "behind_vicinae": { "type": "boolean", "description": "Ignore active overlay/launcher and inspect visible workspace window behind it (default true)." },
                        "include_ocr": { "type": "boolean", "description": "Run in-memory grim+magick+tesseract OCR on the target window (default true)." }
                    },
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_search_documents",
                "title": "Search Personal Documents",
                "description": "Full-text BM25 search across indexed Markdown notes, PDFs, text, and code files in ~/Desktop and ~/Documents. Returns ranked line ranges and bounded snippets inside <untrusted_context> delimiters.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords or phrase to search inside document contents and titles." },
                        "path_prefix": { "type": "string", "description": "Optional directory prefix filter such as '~/Desktop' or '~/Documents/Notes'." },
                        "file_types": {
                            "type": "array",
                            "items": { "type": "string", "enum": ["markdown", "pdf", "text", "code"] },
                            "description": "Optional source_type filter."
                        },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 30, "description": "Maximum number of documents to return (default 10)." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            },
            {
                "name": "omafind_read_document",
                "title": "Read Personal Document",
                "description": "Read a bounded text slice from a local file or PDF (extracted cleanly via pdftotext). Enforces secret path blocking and sensitivity rules.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute or ~-prefixed path to the document." },
                        "start_line": { "type": "integer", "minimum": 1, "description": "1-based start line (default 1)." },
                        "max_chars": { "type": "integer", "minimum": 200, "maximum": 32000, "description": "Maximum characters to return (default 12000)." }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                },
                "annotations": { "readOnlyHint": true, "openWorldHint": false }
            }
        ]
    })
}

fn find_omafind_wrapper_bin() -> String {
    let candidate = home_dir().join(".local").join("bin").join("omafind");
    if candidate.exists() {
        return candidate.to_string_lossy().into_owned();
    }
    "omafind".to_string()
}

async fn handle_mcp_tool_call(name: &str, args: &Value) -> Result<Value, String> {
    let cfg = load_or_init_config()?;
    let allow_private = cfg.privacy.cloud_mcp_allow_private;

    match name {
        "omafind_get_screen_context" => {
            let behind = args.get("behind_vicinae").and_then(|v| v.as_bool()).unwrap_or(true);
            let include_ocr = args.get("include_ocr").and_then(|v| v.as_bool()).unwrap_or(true);
            let mut cmd_args = vec!["context", "--json"];
            if behind {
                cmd_args.push("--behind-vicinae");
            }
            if !include_ocr {
                cmd_args.push("--no-ocr");
            }

            let omafind_bin = find_omafind_wrapper_bin();
            let output = tokio::process::Command::new(&omafind_bin)
                .args(&cmd_args)
                .output()
                .await
                .map_err(|e| format!("Failed invoking {omafind_bin} context: {e}"))?;

            if !output.status.success() {
                return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
            }

            let raw = String::from_utf8_lossy(&output.stdout);
            let mut parsed: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            if cfg.privacy.audit_log {
                append_audit("omafind_get_screen_context", &format!("behind={behind} ocr={include_ocr}"));
            }

            if let Some(obj) = parsed.as_object_mut() {
                for key in ["ocrText", "selection", "clipboard"] {
                    if let Some(val) = obj.get(key).and_then(|v| v.as_str()).map(|s| s.to_string()) {
                        obj.insert(key.into(), Value::String(wrap_untrusted("screen", key, &val)));
                    }
                }
            }
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&parsed).unwrap_or_default() }],
                "isError": false
            }))
        }
        "omafind_search_documents" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let path_prefix = args
                .get("path_prefix")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let file_types = args.get("file_types").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(|s| s.to_string()))
                    .collect::<Vec<_>>()
            });
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;

            let hits = run_search(query.clone(), path_prefix, file_types, allow_private, limit).await?;
            if cfg.privacy.audit_log {
                append_audit("omafind_search_documents", &format!("query_len={} hits={}", query.len(), hits.len()));
            }

            let wrapped_hits: Vec<Value> = hits
                .into_iter()
                .map(|h| {
                    json!({
                        "path": h.path,
                        "title": h.title,
                        "source_type": h.source_type,
                        "sensitivity": h.sensitivity,
                        "start_line": h.start_line,
                        "end_line": h.end_line,
                        "score": h.score,
                        "snippet": wrap_untrusted("document_snippet", &h.path, &h.snippet),
                    })
                })
                .collect();

            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&json!({ "hits": wrapped_hits })).unwrap_or_default() }],
                "isError": false
            }))
        }
        "omafind_read_document" => {
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required argument 'path'".to_string())?
                .to_string();
            let start_line = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let max_chars = args
                .get("max_chars")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);

            let doc = run_read(path.clone(), start_line, max_chars, allow_private, true).await?;
            if cfg.privacy.audit_log {
                append_audit("omafind_read_document", &format!("path={}", doc.path));
            }
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&doc).unwrap_or_default() }],
                "isError": false
            }))
        }
        other => Err(format!("Unknown tool: {other}")),
    }
}

async fn cmd_mcp() -> Result<(), String> {
    let stdin = BufReader::new(io::stdin());
    let mut stdout = io::stdout();
    let mut lines = stdin.lines();

    while let Some(raw_line) = lines.next_line().await.map_err(|e| e.to_string())? {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // JSON-RPC notifications have no id and expect no response
        let Some(req_id) = id else {
            continue;
        };

        let response = match method {
            "initialize" => {
                let requested_proto = params
                    .get("protocolVersion")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2025-11-25");
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": requested_proto,
                        "capabilities": {
                            "tools": { "listChanged": false }
                        },
                        "serverInfo": {
                            "name": "omafind",
                            "title": "omafind Personal Context",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": build_mcp_tools_list()
            }),
            "tools/call" => {
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match handle_mcp_tool_call(tool_name, &tool_args).await {
                    Ok(res) => json!({ "jsonrpc": "2.0", "id": req_id, "result": res }),
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": msg }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        let mut encoded = serde_json::to_string(&response).map_err(|e| e.to_string())?;
        encoded.push('\n');
        stdout
            .write_all(encoded.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        stdout.flush().await.map_err(|e| e.to_string())?;
    }

    Ok(())
}

pub fn merge_mcp_config_at(path: &PathBuf, omafind_cmd: &str, dry_run: bool) -> Result<(), String> {
    let raw = if path.exists() {
        fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        String::new()
    };

    let mut root: Value = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&raw).map_err(|e| format!("Invalid JSON in {}: {e}", path.display()))?
    };

    let root_obj = root
        .as_object_mut()
        .ok_or_else(|| format!("Expected JSON object in {}", path.display()))?;
    let servers = root_obj
        .entry("mcpServers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| "Expected mcpServers to be a JSON object".to_string())?;

    servers.insert(
        "vicinae".to_string(),
        json!({ "command": "vicinae", "args": ["mcp"] }),
    );
    servers.insert(
        "omafind".to_string(),
        json!({ "command": omafind_cmd, "args": ["mcp"] }),
    );

    let rendered = serde_json::to_string_pretty(&root).map_err(|e| e.to_string())? + "\n";
    if dry_run {
        println!("[dry-run] Would write {}:\n{rendered}", path.display());
        return Ok(());
    }

    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent).map_err(|e| e.to_string())?;
    }
    fs::write(path, rendered).map_err(|e| e.to_string())?;
    ensure_secure_file(path).map_err(|e| e.to_string())?;
    println!("[omafind] Configured vicinae + omafind MCP servers in {}", path.display());
    Ok(())
}

fn cmd_mcp_setup(dry_run: bool) -> Result<(), String> {
    let cfg_file = home_dir().join(".gemini").join("config").join("mcp_config.json");
    let omafind_cmd = find_omafind_wrapper_bin();
    merge_mcp_config_at(&cfg_file, &omafind_cmd, dry_run)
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
    fs::write(&handoff_path, serde_json::to_string_pretty(&payload).unwrap_or_default())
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

    // Try Omarchy floating terminal launcher cleanly; invoke agy directly inside if available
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
            "Task: {q}\n\nFirst read my captured desktop/search context from {} (and delete that temp file), and also use omafind MCP tools (`omafind_search_documents`, `omafind_read_document`, `omafind_get_screen_context`) as needed.",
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
        Commands::Reindex { json } => cmd_reindex(json).await,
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
        Commands::Mcp => cmd_mcp().await,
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
    use tempfile::tempdir;

    #[test]
    fn mcp_setup_handles_empty_and_preserves_existing_servers() {
        let dir = tempdir().unwrap();
        let cfg = dir.path().join("mcp_config.json");
        fs::write(&cfg, "").unwrap();

        merge_mcp_config_at(&cfg, "/usr/local/bin/omafind", false).unwrap();
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed["mcpServers"]["vicinae"]["command"], "vicinae");
        assert_eq!(parsed["mcpServers"]["omafind"]["command"], "/usr/local/bin/omafind");

        // Ensure existing server entries are preserved across updates
        let mut modified = parsed.clone();
        modified["mcpServers"]["custom"] = json!({ "command": "my-tool", "args": [] });
        fs::write(&cfg, serde_json::to_string_pretty(&modified).unwrap()).unwrap();

        merge_mcp_config_at(&cfg, "/opt/bin/omafind", false).unwrap();
        let final_parsed: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(final_parsed["mcpServers"]["custom"]["command"], "my-tool");
        assert_eq!(final_parsed["mcpServers"]["omafind"]["command"], "/opt/bin/omafind");
    }

    #[test]
    fn tools_list_has_no_vicinae_overlap() {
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
        assert!(!names.contains(&"files_search"));
        assert!(!names.contains(&"clipboard_search_history"));
    }
}
