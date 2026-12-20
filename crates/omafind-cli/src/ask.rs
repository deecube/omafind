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
    pub force_plan: bool,
    pub deep_plan: bool,
}

pub async fn cmd_ask(opts: AskOptions) -> Result<(), String> {
    let cfg = load_or_init_config()?;
    let vault = SecretVault::Keyring;
    let ai_creds = vault.load_ai_credentials().await;

    // Accept piped stdin cleanly (`git diff | omafind ask "summarize this"`), safely trimming
    // any multi-byte UTF-8 boundary split at the 64 KiB cap instead of dropping the whole buffer.
    let stdin_extra = if !io::stdin().is_terminal() {
        let mut raw = Vec::new();
        let _ = io::stdin().take(64 * 1024).read_to_end(&mut raw);
        let text = match std::str::from_utf8(&raw) {
            Ok(s) => s.to_string(),
            Err(e) if e.error_len().is_none() => {
                String::from_utf8_lossy(&raw[..e.valid_up_to()]).into_owned()
            }
            Err(_) => String::from_utf8_lossy(&raw).into_owned(),
        };
        let trimmed = text.trim().to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    } else {
        None
    };

    let screen_extra = if opts.include_screen {
        let ctx = tokio::task::spawn_blocking(|| crate::context::capture_screen_context(false, true))
            .await
            .map_err(|e| e.to_string())?;
        if ctx.blocked {
            return Err(ctx
                .reason
                .unwrap_or_else(|| "Active screen window is sensitive and protected.".into()));
        }
        let formatted = ctx.format_for_prompt();
        (!formatted.is_empty()).then_some(formatted)
    } else {
        None
    };

    // Fail-closed privacy for piped stdin / screen captures: raw terminal or document buffers may
    // contain private data outside indexed roots, so force local execution unless `--allow-cloud-once`.
    let has_sensitive_extra = stdin_extra.is_some() || screen_extra.is_some();
    let effective_local_only = opts.local_only || (has_sensitive_extra && !opts.allow_cloud_once);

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
            local_only: effective_local_only,
            force_web: opts.force_web,
            allow_cloud_once: opts.allow_cloud_once,
            force_plan: opts.force_plan,
            deep_plan: opts.deep_plan,
            explicit_continue: false,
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
            AgentEvent::PlanPlanningStarted {
                planner_label,
                zero_pii,
                fallback_note,
                ..
            } if stderr_tty => {
                let z = if zero_pii { " · zero-PII" } else { "" };
                let fb = if fallback_note.is_some() { " · ↻ fallback" } else { "" };
                eprintln!(
                    "{}",
                    dim(&format!("  ▎ Plan · {planner_label}{fb}{z} · compiling DAG…"))
                );
            }
            AgentEvent::PlanCreated(plan) if stderr_tty => {
                let z = if plan.zero_pii { " · zero-PII" } else { "" };
                let fb = if plan.fallback_note.is_some() { " · ↻ fallback" } else { "" };
                let ms_tag = plan
                    .compile_ms
                    .map(|m| format!(" in {m}ms"))
                    .unwrap_or_default();
                eprintln!(
                    "{}",
                    dim(&format!(
                        "  ▎ Plan · {}{fb}{z} · {} ({} step(s){ms_tag})",
                        plan.planner_label,
                        plan.intent_label,
                        plan.steps.len()
                    ))
                );
                for s in &plan.steps {
                    let dep = if s.depends_on.is_empty() {
                        String::new()
                    } else {
                        format!(" ← {}", s.depends_on.join(","))
                    };
                    eprintln!(
                        "{}",
                        dim(&format!("  ▎   ○ {}  {}{dep}", s.id, s.label))
                    );
                }
            }
            AgentEvent::PlanStepUpdated {
                step_id,
                status,
                summary,
                elapsed_ms,
            } if stderr_tty => {
                use omafind_core::agent::PlanStepStatus;
                match status {
                    PlanStepStatus::Completed | PlanStepStatus::Skipped | PlanStepStatus::Failed => {
                        let icon = match status {
                            PlanStepStatus::Completed => "✓",
                            PlanStepStatus::Skipped => "–",
                            _ => "✗",
                        };
                        let sum = summary.as_deref().unwrap_or("");
                        let ms = elapsed_ms
                            .filter(|&m| m > 0)
                            .map(|m| format!(" ({m}ms)"))
                            .unwrap_or_default();
                        let line = format!("  ▎   {icon} {step_id}  {sum}{ms}");
                        if status == PlanStepStatus::Failed {
                            eprintln!("{}", yellow(&line));
                        } else {
                            eprintln!("{}", dim(&line));
                        }
                    }
                    _ => {}
                }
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
        let kind = if draft.connector == "whatsapp" {
            "WhatsApp draft"
        } else {
            "Email draft"
        };
        let target_label = if draft.connector == "whatsapp" {
            format!("chat: {} ({})", draft.subject, draft.to.join(", "))
        } else {
            format!("to: {}, subject: {}", draft.to.join(", "), draft.subject)
        };
        eprintln!(
            "\n{} {kind} created: {} ({target_label})",
            green("✓"),
            yellow(&draft.draft_id),
        );
        eprintln!(
            "  Review/edit: {}  |  Confirm & send: {}",
            dim(&format!("omafind drafts edit {}", draft.draft_id)),
            dim(&format!("omafind drafts review {}", draft.draft_id))
        );
    }

    Ok(())
}
