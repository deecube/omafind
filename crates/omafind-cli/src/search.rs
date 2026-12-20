//! Composable `search`, `read`, and `thread` CLI subcommands (TTY-styled, `--json`, `--tsv`).

use crate::output::{bold, collapse_one_line, cyan, dim, yellow};
use omafind_core::config::load_or_init_config;
use omafind_core::db::{DocumentHit, IndexDb, MessageFilter, MessageHit};
use omafind_core::ipc::{
    send_ipc_request, DaemonRequest, DaemonResponse, ReadDocumentPayload, UnifiedQueryPayload,
};
use omafind_core::paths::{db_path, expand_home};
use omafind_core::policy::PolicyMatcher;
use omafind_core::reader::read_document_safe;
use omafind_core::util::unix_secs;
use serde_json::json;
use std::fs;
use std::io::IsTerminal;

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub query: String,
    pub docs_only: bool,
    pub mail_only: bool,
    pub wa_only: bool,
    pub path_prefix: Option<String>,
    pub sender: Option<String>,
    pub since_days: Option<u64>,
    pub archived: Option<bool>,
    pub include_private: bool,
    pub limit: usize,
    pub as_json: bool,
    pub as_tsv: bool,
}

pub async fn run_search_docs(
    query: String,
    path_prefix: Option<String>,
    file_types: Option<Vec<String>>,
    include_private: bool,
    limit: usize,
) -> Result<Vec<DocumentHit>, String> {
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
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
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
        Err(e) => Err(e),
        Ok(other) => Err(format!("Unexpected daemon response: {other:?}")),
    }
}

pub async fn run_search_messages(
    query: String,
    connector: Option<String>,
    sender: Option<String>,
    since_ts: Option<i64>,
    archived: Option<bool>,
    include_private: bool,
    limit: usize,
) -> Result<Vec<MessageHit>, String> {
    let req = DaemonRequest::SearchMessages {
        query: query.clone(),
        connector: connector.clone(),
        sender: sender.clone(),
        since_ts,
        archived,
        allow_private: include_private,
        limit,
        prefer_recent: false,
    };
    match send_ipc_request(&req).await {
        Ok(DaemonResponse::MessageResults { hits }) => Ok(hits),
        Ok(DaemonResponse::Error { message }) => Err(message),
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
            let db = IndexDb::open(&db_path())?;
            db.search_messages_by_filter(
                &query,
                &MessageFilter {
                    connector: connector.as_deref(),
                    sender: sender.as_deref(),
                    since_ts,
                    archived,
                    allow_private: include_private,
                    limit,
                    order: Default::default(),
                },
            )
        }
        Err(e) => Err(e),
        Ok(other) => Err(format!("Unexpected daemon response: {other:?}")),
    }
}

pub async fn run_read(
    path: String,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    include_private: bool,
    wrap_as_untrusted: bool,
) -> Result<ReadDocumentPayload, String> {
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
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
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
        Err(e) => Err(e),
        Ok(other) => Err(format!("Unexpected daemon response: {other:?}")),
    }
}

pub async fn cmd_search(opts: SearchOptions) -> Result<(), String> {
    let since_ts = opts
        .since_days
        .map(|d| unix_secs().saturating_sub((d.min(3650) as i64) * 86_400));

    // Message-scoped search (--mail, --wa, --from, --since, --archived)
    if opts.mail_only
        || opts.wa_only
        || opts.sender.is_some()
        || since_ts.is_some()
        || opts.archived.is_some()
    {
        let connector = match (opts.mail_only, opts.wa_only) {
            (true, false) => Some("email".to_string()),
            (false, true) => Some("whatsapp".to_string()),
            _ => None,
        };
        let hits = run_search_messages(
            opts.query,
            connector,
            opts.sender,
            since_ts,
            opts.archived,
            true,
            opts.limit,
        )
        .await?;
        print_message_hits(&hits, opts.as_json, opts.as_tsv);
        return Ok(());
    }

    // Document-only search (--docs or --path-prefix or explicit legacy flag)
    if opts.docs_only || opts.path_prefix.is_some() {
        let hits = run_search_docs(
            opts.query,
            opts.path_prefix,
            None,
            opts.include_private,
            opts.limit,
        )
        .await?;
        print_doc_hits(&hits, opts.as_json, opts.as_tsv);
        return Ok(());
    }

    // Unified hybrid search across docs + messages + artifacts
    match send_ipc_request(&DaemonRequest::UnifiedQuery {
        query: opts.query.clone(),
        limit: opts.limit,
    })
    .await
    {
        Ok(DaemonResponse::UnifiedResults(payload)) => {
            print_unified(&payload, opts.as_json, opts.as_tsv);
            Ok(())
        }
        _ => {
            let hits = run_search_docs(
                opts.query,
                None,
                None,
                opts.include_private,
                opts.limit,
            )
            .await?;
            print_doc_hits(&hits, opts.as_json, opts.as_tsv);
            Ok(())
        }
    }
}

fn print_doc_hits(hits: &[DocumentHit], as_json: bool, as_tsv: bool) {
    if as_json {
        println!("{}", json!({ "hits": hits }));
        return;
    }
    if as_tsv || !std::io::stdout().is_terminal() {
        for h in hits {
            println!(
                "doc\t{}:{}-{}\t{}\t{}",
                h.path,
                h.start_line,
                h.end_line,
                h.title,
                collapse_one_line(&h.snippet, 180)
            );
        }
        return;
    }
    if hits.is_empty() {
        println!("{}", dim("No matching documents."));
        return;
    }
    for (idx, h) in hits.iter().enumerate() {
        println!(
            "{} {} {} {}",
            dim(&format!("{}.", idx + 1)),
            cyan(&h.path),
            dim(&format!("[{}:{}]", h.start_line, h.end_line)),
            yellow(&format!("({})", h.sensitivity))
        );
        println!("   {}\n", collapse_one_line(&h.snippet, 160));
    }
}

fn print_message_hits(hits: &[MessageHit], as_json: bool, as_tsv: bool) {
    if as_json {
        println!("{}", json!({ "hits": hits }));
        return;
    }
    if as_tsv || !std::io::stdout().is_terminal() {
        for m in hits {
            let label = if m.subject.is_empty() {
                &m.chat_or_folder
            } else {
                &m.subject
            };
            println!(
                "{}\t{}\t{}\t{}\t{}",
                m.connector,
                m.thread_id,
                m.sender,
                label,
                collapse_one_line(&m.snippet, 180)
            );
        }
        return;
    }
    if hits.is_empty() {
        println!("{}", dim("No matching messages."));
        return;
    }
    for (idx, m) in hits.iter().enumerate() {
        let tag = if m.connector == "whatsapp" {
            "WA"
        } else {
            "MAIL"
        };
        let title = if m.subject.is_empty() {
            &m.chat_or_folder
        } else {
            &m.subject
        };
        let arch = if m.archived { " [archived]" } else { "" };
        println!(
            "{} {} {} — {}{}",
            dim(&format!("{}.", idx + 1)),
            cyan(&format!("[{tag}]")),
            bold(title),
            m.sender,
            dim(arch)
        );
        println!("   {}  {}", dim(&m.thread_id), collapse_one_line(&m.snippet, 140));
    }
}

fn print_unified(payload: &UnifiedQueryPayload, as_json: bool, as_tsv: bool) {
    if as_json {
        println!("{}", serde_json::to_string(payload).unwrap_or_default());
        return;
    }
    if as_tsv || !std::io::stdout().is_terminal() {
        for h in &payload.docs {
            println!(
                "doc\t{}:{}-{}\t{}\t{}",
                h.path,
                h.start_line,
                h.end_line,
                h.title,
                collapse_one_line(&h.snippet, 160)
            );
        }
        for m in &payload.messages {
            let label = if m.subject.is_empty() {
                &m.chat_or_folder
            } else {
                &m.subject
            };
            println!(
                "{}\t{}\t{}\t{}\t{}",
                m.connector,
                m.thread_id,
                m.sender,
                label,
                collapse_one_line(&m.snippet, 160)
            );
        }
        for a in &payload.artifacts {
            println!(
                "artifact\t{}\t{}\t{}",
                a.id,
                a.title,
                collapse_one_line(&a.snippet, 160)
            );
        }
        return;
    }

    if payload.docs.is_empty() && payload.messages.is_empty() && payload.artifacts.is_empty() {
        println!("{}", dim("No local matches found."));
        return;
    }
    if !payload.docs.is_empty() {
        println!("{}", bold("Documents"));
        print_doc_hits(&payload.docs, false, false);
    }
    if !payload.messages.is_empty() {
        println!("{}", bold("Messages"));
        print_message_hits(&payload.messages, false, false);
    }
    if !payload.artifacts.is_empty() {
        println!("\n{}", bold("Saved Chats & Artifacts"));
        for a in &payload.artifacts {
            println!("  {} {}", cyan(&a.title), dim(&format!("({})", a.id)));
            println!("    {}", collapse_one_line(&a.snippet, 140));
        }
    }
}

pub async fn cmd_read(
    path: String,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    include_private: bool,
    wrap_as_untrusted: bool,
    as_json: bool,
) -> Result<(), String> {
    let doc = run_read(
        path,
        start_line,
        max_chars,
        include_private,
        wrap_as_untrusted,
    )
    .await?;
    if as_json {
        println!("{}", serde_json::to_string(&doc).map_err(|e| e.to_string())?);
    } else if std::io::stdout().is_terminal() {
        println!(
            "{} {}\n\n{}",
            bold(&doc.path),
            dim(&format!(
                "(lines {}-{} of {}, {})",
                doc.start_line, doc.end_line, doc.total_lines, doc.sensitivity
            )),
            doc.content
        );
    } else {
        print!("{}", doc.content);
    }
    Ok(())
}

pub async fn cmd_thread(
    thread_id: String,
    max_messages: usize,
    as_json: bool,
) -> Result<(), String> {
    let req = DaemonRequest::GetThread {
        thread_id: thread_id.clone(),
        allow_private: true,
        max_messages,
    };
    let messages = match send_ipc_request(&req).await {
        Ok(DaemonResponse::ThreadMessages { messages, .. }) => messages,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
            IndexDb::open(&db_path())?.get_thread(&thread_id, true, max_messages)?
        }
        Err(e) => return Err(e),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };

    if as_json {
        println!(
            "{}",
            json!({ "thread_id": thread_id, "messages": messages })
        );
        return Ok(());
    }
    if messages.is_empty() {
        println!("{}", dim("No messages in thread."));
        return Ok(());
    }

    for m in messages {
        let header = if m.subject.is_empty() {
            format!("{} ({})", m.sender, m.chat_or_folder)
        } else {
            format!("{} — {}", m.sender, m.subject)
        };
        println!("{} {}", bold(&header), dim(&format!("ts:{}", m.sent_at)));
        println!("{}\n", m.body_text);
    }
    Ok(())
}
