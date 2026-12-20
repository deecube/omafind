//! Unified multi-provider ReAct harness supporting parallel tool execution, canonical
//! deduplication, context budget compaction, and graceful streaming synthesis.

use crate::ai::{openai_chat_step_with_tools, stream_openai_raw_with_tools};
use crate::config::AiConfig;
use crate::ollama::{OllamaClient, ToolChatStep};
use serde_json::{json, Value};

use super::context::{compact_messages_to_budget, ContextBudget};
use super::tools::{execute_tool_batch, ToolExecCtx};
use super::types::AgentEvent;

#[derive(Clone, Copy)]
pub(crate) enum ReactBackend<'a> {
    OpenAi {
        cfg: &'a AiConfig,
        api_key: &'a str,
    },
    Ollama {
        client: &'a OllamaClient,
        model: &'a str,
    },
}

impl<'a> ReactBackend<'a> {
    fn uses_tool_call_ids(self) -> bool {
        matches!(self, Self::OpenAi { .. })
    }

    async fn step(self, messages: &[Value], tools: &[Value]) -> Result<ToolChatStep, String> {
        match self {
            Self::OpenAi { cfg, api_key } => {
                openai_chat_step_with_tools(cfg, api_key, messages, tools).await
            }
            Self::Ollama { client, model } => {
                client.chat_step_with_tools(model, messages, tools).await
            }
        }
    }

    async fn stream_synthesis<F>(
        self,
        messages: &[Value],
        tools_for_schema: Option<&[Value]>,
        on_tok: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        match self {
            Self::OpenAi { cfg, api_key } => {
                stream_openai_raw_with_tools(cfg, api_key, messages, tools_for_schema, on_tok).await
            }
            Self::Ollama { client, model } => {
                client
                    .chat_stream_raw_with_tools(model, messages, tools_for_schema, on_tok)
                    .await
            }
        }
    }
}

pub(crate) struct ReactConfig {
    pub max_rounds: usize,
    pub budget: ContextBudget,
}

pub(crate) struct ReactOutcome {
    pub final_answer: Option<String>,
    pub used_tools: bool,
    /// When true, provider rejected tool schema on round 0; caller should fall back cleanly to raw stream.
    pub schema_rejected: bool,
    /// Last backend error encountered during the loop (if any).
    pub last_error: Option<String>,
}

/// Runs a unified bounded ReAct loop across OpenAI-compatible or local Ollama backends:
/// 1. Compacts conversation & older tool observations to `config.budget` before every LLM step.
/// 2. Executes emitted tool calls concurrently via `execute_tool_batch` with dedup cache & timeouts.
/// 3. Detects repeated-call cycles and steers synthesis rather than looping blindly.
/// 4. On step-budget exhaustion after gathering tool evidence, executes a true streaming synthesis
///    round over the accumulated observations instead of discarding them.
pub(crate) async fn run_react_loop<F>(
    backend: ReactBackend<'_>,
    messages: &mut Vec<Value>,
    tools: &[Value],
    config: ReactConfig,
    ctx: &mut ToolExecCtx<'_>,
    next_tool_id: &mut usize,
    on_event: &mut F,
) -> Result<ReactOutcome, String>
where
    F: FnMut(AgentEvent) + Send,
{
    let mut final_answer: Option<String> = None;
    let mut used_tools = false;
    let mut schema_rejected = false;
    let mut last_error: Option<String> = None;

    for round in 0..config.max_rounds {
        compact_messages_to_budget(messages, config.budget);
        match backend.step(messages, tools).await {
            Ok(ToolChatStep::ToolCalls {
                assistant_content,
                calls,
            }) => {
                if calls.is_empty() {
                    if !assistant_content.trim().is_empty() {
                        final_answer = Some(assistant_content);
                    }
                    break;
                }
                used_tools = true;

                let tc_json: Vec<Value> = calls
                    .iter()
                    .map(|c| {
                        if backend.uses_tool_call_ids() {
                            json!({
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": c.arguments.to_string()
                                }
                            })
                        } else {
                            json!({
                                "function": {
                                    "name": c.name,
                                    "arguments": c.arguments
                                }
                            })
                        }
                    })
                    .collect();

                messages.push(json!({
                    "role": "assistant",
                    "content": assistant_content,
                    "tool_calls": tc_json
                }));

                let batch = execute_tool_batch(&calls, ctx, next_tool_id, on_event).await;
                for (call_id, _name, obs) in batch.observations {
                    if backend.uses_tool_call_ids() {
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": obs
                        }));
                    } else {
                        messages.push(json!({
                            "role": "tool",
                            "content": obs
                        }));
                    }
                }

                if batch.all_cached {
                    // Force clean synthesis on next pass without further redundant calls.
                    messages.push(json!({
                        "role": "user",
                        "content": "All evidence needed is already above. Write your final grounded response concisely now without issuing more tool calls."
                    }));
                    break;
                }
            }
            Ok(ToolChatStep::FinalAnswer(ans)) => {
                if !ans.trim().is_empty() {
                    final_answer = Some(ans);
                }
                break;
            }
            Err(err) => {
                let err_l = err.to_ascii_lowercase();
                if round == 0
                    && !used_tools
                    && (err_l.contains("400")
                        || err_l.contains("tool")
                        || err_l.contains("function")
                        || err_l.contains("schema"))
                {
                    schema_rejected = true;
                }
                last_error = Some(err);
                break;
            }
        }
    }

    Ok(ReactOutcome {
        final_answer,
        used_tools,
        schema_rejected,
        last_error,
    })
}

/// Streams a final grounded synthesis over accumulated `messages` cleanly.
/// When `tools_hint` is supplied, preserves the frozen tool-declaration prefix for KV cache reuse
/// (MiniMax Code §3.4) and appends an explicit final-answer steering message if not already present.
pub(crate) async fn stream_react_synthesis<F>(
    backend: ReactBackend<'_>,
    messages: &mut Vec<Value>,
    budget: ContextBudget,
    tools_hint: Option<&[Value]>,
    on_event: &mut F,
) -> Result<String, String>
where
    F: FnMut(AgentEvent) + Send,
{
    if tools_hint.is_some_and(|t| !t.is_empty()) {
        let already_steered = messages.last().is_some_and(|m| {
            m.get("role").and_then(Value::as_str) == Some("user")
                && m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.contains("without issuing more tool calls"))
        });
        if !already_steered {
            messages.push(json!({
                "role": "user",
                "content": "All evidence needed is already above. Write your final grounded response concisely now without issuing more tool calls."
            }));
        }
    }
    compact_messages_to_budget(messages, budget);
    backend
        .stream_synthesis(messages, tools_hint, |tok| {
            on_event(AgentEvent::Token(tok.to_string()));
        })
        .await
}
