//! Tavily web search client and OpenAI-compatible (Groq/OpenAI) streaming & tool-calling client.

use super::intent::query_wants_images;
use super::{TavilyResult, WebSource};
use crate::config::AiConfig;
use crate::ollama::{ChatMessage, ToolCallSpec, ToolChatStep};
use crate::redact::redact_secrets;
use reqwest::Client;
use serde::Deserialize;
use std::time::Duration;

#[derive(Deserialize)]
struct TavilyApiResp {
    #[serde(default)]
    results: Vec<TavilyApiItem>,
    #[serde(default)]
    images: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct TavilyApiItem {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    score: f64,
}

#[derive(Deserialize)]
struct OpenAiStreamChunk {
    #[serde(default)]
    choices: Vec<OpenAiStreamChoice>,
}

#[derive(Deserialize)]
struct OpenAiStreamChoice {
    delta: Option<OpenAiDelta>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiDelta {
    content: Option<String>,
}


fn shared_cloud_http() -> Result<Client, String> {
    static POOL: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
    if let Some(c) = POOL.get() {
        return Ok(c.clone());
    }
    let built = Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(90))
        .build()
        .map_err(|e| format!("Failed creating AI HTTP client: {e}"))?;
    let _ = POOL.set(built.clone());
    Ok(built)
}


pub(super) fn is_raster_image_url(url: &str) -> bool {
    if !url.starts_with("https://") {
        return false;
    }
    let clean = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
    !clean.ends_with(".svg") && !clean.ends_with(".ico") && !clean.ends_with(".pdf")
}

pub async fn search_tavily(
    api_key: &str,
    query: &str,
    max_results: usize,
    force_include_images: bool,
) -> Result<TavilyResult, String> {
    let http = shared_cloud_http()?;
    let include_images = force_include_images || query_wants_images(query);

    let res = http
        .post("https://api.tavily.com/search")
        .timeout(Duration::from_secs(20))
        .json(&serde_json::json!({
            "api_key": api_key,
            "query": redact_secrets(query),
            "max_results": max_results.clamp(1, 10),
            "include_images": include_images,
            "search_depth": "basic",
        }))
        .send()
        .await
        .map_err(|e| format!("Tavily search error: {e}"))?;

    if !res.status().is_success() {
        let code = res.status();
        let body = res.text().await.unwrap_or_default();
        return Err(format!("Tavily search failed ({code}): {body}"));
    }

    let parsed: TavilyApiResp = res
        .json()
        .await
        .map_err(|e| format!("Invalid Tavily response JSON: {e}"))?;
    let mut sources: Vec<WebSource> = parsed
        .results
        .into_iter()
        .map(|r| WebSource {
            title: r.title,
            url: r.url,
            content: redact_secrets(&r.content),
            score: r.score,
        })
        .collect();
    sources.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let has_strong = sources.iter().any(|s| s.score >= 0.35);
    if has_strong {
        sources.retain(|s| s.score >= 0.25);
    }
    let images = parsed
        .images
        .into_iter()
        .filter_map(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.get("url").and_then(|u| u.as_str()).map(str::to_string))
        })
        .filter(|u| is_raster_image_url(u))
        .take(4)
        .collect();

    Ok(TavilyResult { sources, images })
}

#[derive(Deserialize)]
struct OpenAiSyncResp {
    #[serde(default)]
    choices: Vec<OpenAiSyncChoice>,
}

#[derive(Deserialize)]
struct OpenAiSyncChoice {
    message: Option<OpenAiSyncMsg>,
}

#[derive(Deserialize)]
struct OpenAiSyncMsg {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
}

#[derive(Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: String,
    function: OpenAiToolFn,
}

#[derive(Deserialize)]
struct OpenAiToolFn {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

/// Executes one OpenAI-compatible (Groq/OpenAI) tool-calling step (`stream: false`).
pub async fn openai_chat_step_with_tools(
    cfg: &AiConfig,
    api_key: &str,
    messages: &[serde_json::Value],
    tools: &[serde_json::Value],
) -> Result<ToolChatStep, String> {
    let http = shared_cloud_http()?;

    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let mut payload = serde_json::json!({
        "model": cfg.model,
        "stream": false,
        "temperature": 0.15,
        "messages": messages,
    });
    if !tools.is_empty() {
        payload["tools"] = serde_json::Value::Array(tools.to_vec());
        payload["tool_choice"] = serde_json::json!("auto");
    }

    let res = http
        .post(&url)
        .timeout(Duration::from_secs(60))
        .bearer_auth(api_key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("AI tool request failed: {e}"))?;

    if !res.status().is_success() {
        let code = res.status();
        let body = res.text().await.unwrap_or_default();
        return Err(format!("AI provider error ({code}): {body}"));
    }

    let parsed: OpenAiSyncResp = res
        .json()
        .await
        .map_err(|e| format!("Invalid AI tool JSON: {e}"))?;
    let Some(msg) = parsed.choices.into_iter().next().and_then(|c| c.message) else {
        return Err("AI provider returned an empty choice".into());
    };
    let content = msg.content.unwrap_or_default();
    if !msg.tool_calls.is_empty() {
        let calls = msg
            .tool_calls
            .into_iter()
            .enumerate()
            .map(|(i, tc)| {
                let args = match tc.function.arguments {
                    serde_json::Value::String(s) => {
                        serde_json::from_str(&s).unwrap_or_else(|_| serde_json::json!({}))
                    }
                    other => other,
                };
                ToolCallSpec {
                    id: if tc.id.is_empty() {
                        format!("call_{i}")
                    } else {
                        tc.id
                    },
                    name: tc.function.name,
                    arguments: args,
                }
            })
            .collect();
        return Ok(ToolChatStep::ToolCalls {
            assistant_content: content,
            calls,
        });
    }
    Ok(ToolChatStep::FinalAnswer(content.trim().to_string()))
}

/// Streams tokens from an OpenAI-compatible SSE chat completions endpoint using raw JSON messages.
pub async fn stream_openai_raw<F>(
    cfg: &AiConfig,
    api_key: &str,
    messages: &[serde_json::Value],
    on_chunk: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    stream_openai_raw_with_tools(cfg, api_key, messages, None, on_chunk).await
}

/// Streams tokens from an OpenAI-compatible SSE endpoint, optionally keeping `tools` in schema
/// when `messages` contain prior `tool_calls` / `role: "tool"` observations.
pub async fn stream_openai_raw_with_tools<F>(
    cfg: &AiConfig,
    api_key: &str,
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    mut on_chunk: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let http = shared_cloud_http()?;

    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let mut payload = serde_json::json!({
        "model": cfg.model,
        "stream": true,
        "temperature": 0.2,
        "messages": messages,
    });
    if let Some(t) = tools.filter(|t| !t.is_empty()) {
        payload["tools"] = serde_json::Value::Array(t.to_vec());
        payload["tool_choice"] = serde_json::json!("none");
    }
    let mut res = http
        .post(&url)
        .timeout(Duration::from_secs(90))
        .bearer_auth(api_key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("AI request failed: {e}"))?;

    if !res.status().is_success() {
        let code = res.status();
        let body = res.text().await.unwrap_or_default();
        return Err(format!("AI provider error ({code}): {body}"));
    }

    let mut framer = crate::util::LineByteBuffer::new();
    let mut full = String::new();
    let mut hit_length_limit = false;
    let mut handle_line = |raw_line: &str| {
        let line = raw_line.trim();
        let Some(payload) = line.strip_prefix("data:") else {
            return;
        };
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        if let Ok(chunk) = serde_json::from_str::<OpenAiStreamChunk>(data) {
            if let Some(choice) = chunk.choices.into_iter().next() {
                if choice.finish_reason.as_deref() == Some("length") {
                    hit_length_limit = true;
                }
                if let Some(tok) = choice.delta.and_then(|d| d.content) {
                    if !tok.is_empty() {
                        on_chunk(&tok);
                        full.push_str(&tok);
                    }
                }
            }
        }
    };
    while let Some(bytes) = tokio::time::timeout(Duration::from_secs(90), res.chunk())
        .await
        .map_err(|_| "AI stream stalled (timed out waiting for next chunk)".to_string())?
        .map_err(|e| format!("AI stream error: {e}"))?
    {
        framer.push_chunk(&bytes, &mut handle_line);
    }
    framer.finish(&mut handle_line);
    if hit_length_limit {
        let notice = "\n\n*(Response reached the model output limit.)*";
        on_chunk(notice);
        full.push_str(notice);
    }

    Ok(full)
}

/// Streams tokens from an OpenAI-compatible SSE chat completions endpoint (Groq, OpenAI, etc.).
pub async fn stream_openai_compatible<F>(
    cfg: &AiConfig,
    api_key: &str,
    messages: &[ChatMessage],
    on_chunk: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let raw: Vec<serde_json::Value> = messages
        .iter()
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();
    stream_openai_raw(cfg, api_key, &raw, on_chunk).await
}

