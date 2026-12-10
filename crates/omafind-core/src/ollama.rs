//! Local Ollama HTTP client (`/api/tags`, `/api/embed`, `/api/chat` sync & streaming).

use crate::vector::normalize_l2;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::process::Command;

pub use crate::vector::{cosine_similarity, decode_f32_blob, encode_f32_blob, rrf_fuse_ids};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaHealth {
    pub enabled: bool,
    pub url: String,
    pub reachable: bool,
    pub chat_model: String,
    pub embed_model: String,
    pub has_chat_model: bool,
    pub has_embed_model: bool,
    pub available_models: Vec<String>,
}

impl OllamaHealth {
    pub fn offline(enabled: bool, url: &str, chat_model: &str, embed_model: &str) -> Self {
        Self {
            enabled,
            url: url.to_string(),
            reachable: false,
            chat_model: chat_model.to_string(),
            embed_model: embed_model.to_string(),
            has_chat_model: false,
            has_embed_model: false,
            available_models: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone)]
pub enum ToolChatStep {
    ToolCalls {
        assistant_content: String,
        calls: Vec<ToolCallSpec>,
    },
    FinalAnswer(String),
}

#[derive(Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<TagModel>,
}

#[derive(Deserialize)]
struct TagModel {
    name: String,
}

#[derive(Deserialize)]
struct EmbedResponse {
    #[serde(default)]
    embeddings: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct ChatResponse {
    message: Option<ChatMsg>,
    #[serde(default)]
    done: bool,
}

#[derive(Deserialize)]
struct ChatMsg {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OllamaToolCall>,
}

#[derive(Deserialize)]
struct OllamaToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OllamaToolFn,
}

#[derive(Deserialize)]
struct OllamaToolFn {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Clone)]
pub struct OllamaClient {
    base_url: String,
    http: Client,
}

impl OllamaClient {
    pub fn new(base_url: &str) -> Result<Self, String> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(240))
            .build()
            .map_err(|e| format!("Failed creating Ollama HTTP client: {e}"))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http,
        })
    }

    pub async fn health_check(
        &self,
        enabled: bool,
        chat_model: &str,
        embed_model: &str,
    ) -> OllamaHealth {
        if !enabled {
            return OllamaHealth::offline(false, &self.base_url, chat_model, embed_model);
        }

        let resp = self
            .http
            .get(format!("{}/api/tags", self.base_url))
            .timeout(Duration::from_secs(2))
            .send()
            .await;

        let Ok(ok_resp) = resp else {
            return OllamaHealth::offline(true, &self.base_url, chat_model, embed_model);
        };

        if !ok_resp.status().is_success() {
            return OllamaHealth::offline(true, &self.base_url, chat_model, embed_model);
        }

        let parsed: TagsResponse = ok_resp
            .json()
            .await
            .unwrap_or(TagsResponse { models: vec![] });
        let names: Vec<String> = parsed.models.into_iter().map(|m| m.name).collect();
        let has_chat_model = model_present(&names, chat_model);
        let has_embed_model = model_present(&names, embed_model);

        OllamaHealth {
            enabled: true,
            url: self.base_url.clone(),
            reachable: true,
            chat_model: chat_model.to_string(),
            embed_model: embed_model.to_string(),
            has_chat_model,
            has_embed_model,
            available_models: names,
        }
    }

    /// Quietly attempts to wake a sleeping user-level `ollama.service` asynchronously.
    pub async fn wake_if_installed(
        &self,
        enabled: bool,
        chat_model: &str,
        embed_model: &str,
    ) -> OllamaHealth {
        let initial = self.health_check(enabled, chat_model, embed_model).await;
        if initial.reachable || !enabled {
            return initial;
        }
        let started = Command::new("systemctl")
            .args(["--user", "start", "ollama.service"])
            .status()
            .await
            .map(|s| s.success())
            .unwrap_or(false);
        if started {
            tokio::time::sleep(Duration::from_millis(600)).await;
            return self.health_check(enabled, chat_model, embed_model).await;
        }
        initial
    }

    /// Checks `/api/ps` to see if `model` is currently loaded in Ollama memory.
    pub async fn is_model_loaded(&self, model: &str) -> bool {
        let Ok(resp) = self
            .http
            .get(format!("{}/api/ps", self.base_url))
            .timeout(Duration::from_millis(500))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        let Ok(parsed) = resp.json::<TagsResponse>().await else {
            return false;
        };
        let names: Vec<String> = parsed.models.into_iter().map(|m| m.name).collect();
        model_present(&names, model)
    }

    /// Lightweight pre-warm request keeping the chat model resident in RAM (`keep_alive: 15m`).
    pub async fn warm_model(&self, model: &str) {
        let _ = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(Duration::from_secs(5))
            .json(&serde_json::json!({
                "model": model,
                "messages": [],
                "keep_alive": "15m",
            }))
            .send()
            .await;
    }

    pub async fn embed(&self, model: &str, text: &str) -> Result<Vec<f32>, String> {
        let batch = self.embed_batch(model, &[text.to_string()]).await?;
        batch
            .into_iter()
            .next()
            .ok_or_else(|| "Ollama returned empty embeddings".to_string())
    }

    pub async fn embed_batch(
        &self,
        model: &str,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let res = self
            .http
            .post(format!("{}/api/embed", self.base_url))
            .timeout(Duration::from_secs(20))
            .json(&serde_json::json!({
                "model": model,
                "input": texts,
            }))
            .send()
            .await
            .map_err(|e| format!("Ollama embed error: {e}"))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama embed failed ({code}): {body}"));
        }

        let parsed: EmbedResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama embed JSON: {e}"))?;
        if parsed.embeddings.is_empty() {
            return Err("Ollama returned empty embeddings".to_string());
        }
        Ok(parsed
            .embeddings
            .into_iter()
            .map(|v| normalize_l2(&v))
            .collect())
    }

    /// Runs a schema-constrained JSON `/api/chat` call using Ollama's native `format` grammar
    /// (`temperature: 0.0`, tight token cap) so the response is guaranteed to match `schema`.
    pub async fn chat_json_schema(
        &self,
        model: &str,
        system: &str,
        user: &str,
        schema: &serde_json::Value,
    ) -> Result<String, String> {
        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(Duration::from_secs(20))
            .json(&serde_json::json!({
                "model": model,
                "stream": false,
                "keep_alive": "15m",
                "format": schema,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 1536,
                    "num_predict": 120
                },
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ]
            }))
            .send()
            .await
            .map_err(|e| format!("Ollama schema chat error: {e}"))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama schema chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama schema chat JSON: {e}"))?;
        parsed
            .message
            .and_then(|m| m.content)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Ollama returned an empty schema response".to_string())
    }

    pub async fn chat_once(&self, model: &str, system: &str, user: &str) -> Result<String, String> {
        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .json(&serde_json::json!({
                "model": model,
                "stream": false,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 3072,
                    "num_predict": 384
                },
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ]
            }))
            .send()
            .await
            .map_err(|e| format!("Ollama chat error: {e}"))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama chat JSON: {e}"))?;
        parsed
            .message
            .and_then(|m| m.content)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Ollama returned an empty response".to_string())
    }

    /// Executes one non-streaming `/api/chat` step with native Ollama tool calling.
    /// Returns either structured tool calls to execute locally or a direct final answer.
    pub async fn chat_step_with_tools(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        tools: &[serde_json::Value],
    ) -> Result<ToolChatStep, String> {
        let mut payload = serde_json::json!({
            "model": model,
            "stream": false,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.1,
                "num_ctx": 3072,
                "num_predict": 384
            },
            "messages": messages,
        });
        if !tools.is_empty() {
            payload["tools"] = serde_json::Value::Array(tools.to_vec());
        }

        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama tool chat error: {e}"))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama tool chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama tool chat JSON: {e}"))?;
        let Some(msg) = parsed.message else {
            return Err("Ollama returned an empty message".into());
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
                        id: tc.id.unwrap_or_else(|| format!("ollama_call_{i}")),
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

    /// Streams NDJSON tokens from `/api/chat` using arbitrary JSON message objects
    /// (supporting prior `tool` role observations in an agentic loop).
    pub async fn chat_stream_raw<F>(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        mut on_chunk: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        let mut res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .json(&serde_json::json!({
                "model": model,
                "stream": true,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 3072,
                    "num_predict": 512
                },
                "messages": messages,
            }))
            .send()
            .await
            .map_err(|e| format!("Ollama chat stream error: {e}"))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama chat failed ({code}): {body}"));
        }

        let mut buf = String::new();
        let mut full = String::new();
        while let Some(bytes) = res
            .chunk()
            .await
            .map_err(|e| format!("Ollama stream read error: {e}"))?
        {
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                if line.is_empty() {
                    continue;
                }
                if let Ok(frame) = serde_json::from_str::<ChatResponse>(&line) {
                    if let Some(tok) = frame.message.and_then(|m| m.content) {
                        if !tok.is_empty() {
                            on_chunk(&tok);
                            full.push_str(&tok);
                        }
                    }
                    if frame.done {
                        return Ok(full);
                    }
                }
            }
        }
        Ok(full)
    }

    /// Streams NDJSON tokens from `/api/chat`, invoking `on_chunk` for each delta
    /// and returning the full accumulated response.
    pub async fn chat_stream<F>(
        &self,
        model: &str,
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
        self.chat_stream_raw(model, &raw, on_chunk).await
    }
}

fn model_present(available: &[String], target: &str) -> bool {
    let target_has_tag = target.contains(':');
    available.iter().any(|m| {
        if target_has_tag {
            m == target
        } else {
            m == target || m.strip_suffix(":latest") == Some(target)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_present_respects_explicit_tags() {
        let models = vec!["qwen2.5:latest".into(), "nomic-embed-text:latest".into()];
        assert!(model_present(&models, "nomic-embed-text"));
        assert!(model_present(&models, "qwen2.5"));
        assert!(model_present(&models, "qwen2.5:latest"));
        assert!(!model_present(&models, "qwen2.5:7b"));
        assert!(!model_present(&models, "qwen2.5:3b"));
    }
}
