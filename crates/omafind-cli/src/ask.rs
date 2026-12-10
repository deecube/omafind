//! Composable, privacy-routed `omafind ask` command backed by the shared `omafind_core::agent`
//! engine (supports piped stdin, zero-LLM lookup, live tool trace on stderr, local Ollama,
//! hybrid split-synthesis, and cloud Groq/OpenAI + Tavily tool calling).

use crate::output::{dim, green, yellow};
use omafind_core::agent::{run_agent_turn, AgentEvent, AgentTurnOptions, ConversationMemory};
use omafind_core::config::load_or_init_config;
use omafind_core::vault::SecretVault;
use std::io::{self, IsTerminal, Read, Write};

pub struct AskOptions {
    pub query: String,
    pub local_only: bool,
    pub force_web: bool,
    pub force_llm: bool,
    pub allow_cloud_once: bool,
    pub include_screen: bool,
}

pub async fn cmd_ask(opts: AskOptions) -> Result<(), String> {
    let cfg = load_or_init_config()?;
    let vault = SecretVault::Keyring;
    let ai_creds = vault.load_ai_credentials().await;

    // Accept piped stdin cleanly (`git diff | omafind ask "summarize this"`).
    let stdin_extra = if !io::stdin().is_terminal() {
        let mut buf = String::new();
        let _ = io::stdin().take(64 * 1024).read_to_string(&mut buf);
        let trimmed = buf.trim().to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    } else {
        None
    };

    let screen_extra = if opts.include_screen {
        let ctx = crate::context::capture_screen_context(false, true);
        let formatted = ctx.format_for_prompt();
        (!formatted.is_empty()).then_some(formatted)
    } else {
        None
    };

    let extra_context = match (stdin_extra, screen_extra) {
        (Some(a), Some(b)) => Some(format!("{a}\n\n{b}")),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let stderr_tty = io::stderr().is_terminal();
    let mut stdout = io::stdout();

    let outcome = run_agent_turn(
        &cfg,
        &ai_creds,
        AgentTurnOptions {
            query: opts.query,
            extra_context,
            force_llm: opts.force_llm,
            local_only: opts.local_only,
            force_web: opts.force_web,
            allow_cloud_once: opts.allow_cloud_once,
        },
        ConversationMemory::default(),
        |ev| match ev {
            AgentEvent::ToolStarted { tool, arg, .. } if stderr_tty => {
                if arg.is_empty() {
                    eprint!("{}", dim(&format!("  ↳ {tool}()")));
                } else {
                    eprint!("{}", dim(&format!("  ↳ {tool}(\"{arg}\")")));
                }
                let _ = io::stderr().flush();
            }
            AgentEvent::ToolFinished {
                summary,
                elapsed_ms,
                ok,
                ..
            } if stderr_tty => {
                let tag = if ok {
                    dim(&format!(" → {summary} ({elapsed_ms}ms)"))
                } else {
                    yellow(&format!(" → {summary} ({elapsed_ms}ms)"))
                };
                eprintln!("{tag}");
            }
            AgentEvent::RouteSelected {
                route_label,
                model_label,
                ..
            } if stderr_tty => {
                eprintln!("{}", dim(&format!("[{route_label} · {model_label}]")));
            }
            AgentEvent::Token(tok) => {
                let _ = write!(stdout, "{tok}");
                let _ = stdout.flush();
            }
            AgentEvent::DraftCreated(_) => {}
            _ => {}
        },
    )
    .await?;

    if !outcome.answer.ends_with('\n') {
        println!();
    }

    if !outcome.web_sources.is_empty() && stderr_tty {
        eprintln!("\n{}", dim("Sources:"));
        for (i, s) in outcome.web_sources.iter().take(5).enumerate() {
            eprintln!("  {} {} ({})", dim(&format!("[W{}]", i + 1)), s.title, s.url);
        }
    }

    if let Some(draft) = outcome.created_draft {
        eprintln!(
            "\n{} Draft created: {} (to: {}, subject: {})",
            green("✓"),
            yellow(&draft.draft_id),
            draft.to.join(", "),
            draft.subject
        );
        eprintln!(
            "  Review/edit: {}  |  Send: {}",
            dim(&format!("omafind drafts edit {}", draft.draft_id)),
            dim(&format!("omafind drafts send {}", draft.draft_id))
        );
    }

    Ok(())
}
