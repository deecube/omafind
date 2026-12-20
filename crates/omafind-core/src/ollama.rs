//! Local Ollama HTTP client (`/api/tags`, `/api/embed`, `/api/chat` sync & streaming).

use crate::util::LineByteBuffer;
use crate::vector::normalize_l2;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};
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
    /// `"stop"` on natural completion, `"length"` when `num_predict` / `num_ctx` cut generation off.
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(flatten)]
    timings: GenTimings,
}

/// Ollama's per-request timing counters (present on the final `done` frame).
#[derive(Deserialize, Default)]
struct GenTimings {
    #[serde(default)]
    load_duration: u64,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    prompt_eval_duration: u64,
    #[serde(default)]
    eval_count: u64,
    #[serde(default)]
    eval_duration: u64,
}

impl GenTimings {
    /// Prints a one-line load / prefill / decode breakdown to stderr when `OMAFIND_PROFILE` is set.
    fn report(&self, label: &str) {
        if std::env::var_os("OMAFIND_PROFILE").is_none() {
            return;
        }
        let secs = |ns: u64| ns as f64 / 1e9;
        let rate = |n: u64, ns: u64| if ns == 0 { 0.0 } else { n as f64 / secs(ns) };
        eprintln!(
            "[profile] {label}: load {:.2}s | prefill {} tok in {:.2}s ({:.0} tok/s) | decode {} tok in {:.2}s ({:.1} tok/s)",
            secs(self.load_duration),
            self.prompt_eval_count,
            secs(self.prompt_eval_duration),
            rate(self.prompt_eval_count, self.prompt_eval_duration),
            self.eval_count,
            secs(self.eval_duration),
            rate(self.eval_count, self.eval_duration),
        );
    }
}

/// Output-token budget for streamed synthesis. Sized so multi-section grounded answers
/// (plans, comparisons, digests) finish naturally instead of stopping mid-sentence.
const STREAM_NUM_PREDICT: usize = 1536;
const STREAM_NUM_PREDICT_THINKING: usize = 3072;
/// Streams are bounded by a generous wall-clock cap instead of the shared 240s client timeout,
/// since slow CPU decoding of a long answer is progress, not a hang.
const STREAM_TIMEOUT: Duration = Duration::from_secs(900);
const TRUNCATION_NOTICE: &str =
    "\n\n_— answer cut off at the local model's output limit. Reply **continue** for the rest._";

/// Single context window shared by every chat-model call (dialogue, planner, tools, drafts,
/// streaming). Ollama reloads the runner whenever `num_ctx` changes (~3.3s on this class of CPU),
/// so one fixed value keeps the model and its KV prefix cache resident across a whole turn.
/// Prefill cost scales with actual prompt length, not with this ceiling.
pub const CHAT_NUM_CTX: usize = 8192;

#[derive(Deserialize)]
struct ShowResponse {
    #[serde(default)]
    capabilities: Vec<String>,
}

#[derive(Deserialize)]
struct ChatMsg {
    content: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    thinking: Option<String>,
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

/// Aggregated per-turn Ollama token & latency counters (MiniMax Code §2.2 / §6.1).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OllamaCallStats {
    pub requests: u64,
    pub load_ms: u64,
    pub prompt_tokens: u64,
    pub prefill_ms: u64,
    pub gen_tokens: u64,
    pub decode_ms: u64,
}

impl OllamaCallStats {
    fn record(&mut self, t: &GenTimings) {
        self.requests += 1;
        self.load_ms += t.load_duration / 1_000_000;
        self.prompt_tokens += t.prompt_eval_count;
        self.prefill_ms += t.prompt_eval_duration / 1_000_000;
        self.gen_tokens += t.eval_count;
        self.decode_ms += t.eval_duration / 1_000_000;
    }

    pub fn format_compact(&self) -> String {
        let rate = |n: u64, ms: u64| if ms == 0 { 0.0 } else { n as f64 / (ms as f64 / 1000.0) };
        format!(
            "reqs:{} in:{}tok ({:.0}t/s) out:{}tok ({:.1}t/s) load:{}ms",
            self.requests,
            self.prompt_tokens,
            rate(self.prompt_tokens, self.prefill_ms),
            self.gen_tokens,
            rate(self.gen_tokens, self.decode_ms),
            self.load_ms,
        )
    }
}

#[derive(Clone)]
pub struct OllamaClient {
    base_url: String,
    http: Client,
    thinking: bool,
    keep_alive: String,
    embed_keep_alive: String,
    embed_threads: Option<u32>,
    call_stats: std::sync::Arc<std::sync::Mutex<OllamaCallStats>>,
}

fn shared_thinking_cache() -> &'static RwLock<HashMap<(String, String), bool>> {
    static CACHE: OnceLock<RwLock<HashMap<(String, String), bool>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn shared_ollama_http() -> Result<Client, String> {
    static POOL: OnceLock<Client> = OnceLock::new();
    if let Some(c) = POOL.get() {
        return Ok(c.clone());
    }
    let built = Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(240))
        .build()
        .map_err(|e| format!("Failed creating Ollama HTTP client: {e}"))?;
    let _ = POOL.set(built.clone());
    Ok(built)
}

impl OllamaClient {
    pub fn new(base_url: &str) -> Result<Self, String> {
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http: shared_ollama_http()?,
            thinking: false,
            keep_alive: "5m".to_string(),
            embed_keep_alive: "5m".to_string(),
            embed_threads: None,
            call_stats: std::sync::Arc::new(std::sync::Mutex::new(OllamaCallStats::default())),
        })
    }

    fn record_timings(&self, timings: &GenTimings) {
        if let Ok(mut guard) = self.call_stats.lock() {
            guard.record(timings);
        }
    }

    /// Returns and resets accumulated Ollama call/token/latency counters for the current turn.
    pub fn take_call_stats(&self) -> OllamaCallStats {
        self.call_stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
    }

    /// Configures whether thinking-capable models should emit reasoning chains on streaming chat.
    /// Defaults to `false` (fast, direct answers on CPU-bound hardware). Structured JSON and
    /// tool-routing steps always suppress thinking regardless of this setting.
    pub fn with_thinking(mut self, enabled: bool) -> Self {
        self.thinking = enabled;
        self
    }

    /// Configures Ollama `keep_alive` for interactive chat calls (default `"5m"`).
    pub fn with_keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        let s = keep_alive.into();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            self.keep_alive = trimmed.to_string();
        }
        self
    }

    /// Configures Ollama `keep_alive` for embedding calls (default `"5m"`).
    pub fn with_embed_keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        let s = keep_alive.into();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            self.embed_keep_alive = trimmed.to_string();
        }
        self
    }

    /// Caps `options.num_thread` on embedding requests when `Some(n)`.
    pub fn with_embed_threads(mut self, threads: Option<u32>) -> Self {
        self.embed_threads = threads.filter(|&n| n > 0).map(|n| n.clamp(1, 64));
        self
    }

    /// Queries `/api/show` (cached per `(base_url, model)`) to determine whether `model`
    /// advertises Ollama's native `"thinking"` capability. Only caches successful HTTP 200
    /// responses so transient offline states never poison the cache.
    pub async fn supports_thinking(&self, model: &str) -> bool {
        let key = (self.base_url.clone(), model.to_string());
        if let Ok(guard) = shared_thinking_cache().read() {
            if let Some(&cached) = guard.get(&key) {
                return cached;
            }
        }
        let Ok(resp) = self
            .http
            .post(format!("{}/api/show", self.base_url))
            .timeout(Duration::from_secs(3))
            .json(&serde_json::json!({ "model": model }))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        let Ok(parsed) = resp.json::<ShowResponse>().await else {
            return false;
        };
        let has_thinking = parsed
            .capabilities
            .iter()
            .any(|c| c.eq_ignore_ascii_case("thinking"));
        if let Ok(mut guard) = shared_thinking_cache().write() {
            guard.insert(key, has_thinking);
        }
        has_thinking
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

    /// Lightweight pre-warm request keeping the chat model resident in RAM
    /// with the shared `CHAT_NUM_CTX` so the first real turn never triggers a context reload.
    pub async fn warm_model(&self, model: &str) {
        if let Ok(resp) = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(Duration::from_secs(30))
            .json(&serde_json::json!({
                "model": model,
                "stream": false,
                "messages": [],
                "keep_alive": self.keep_alive,
                "options": { "num_ctx": CHAT_NUM_CTX },
            }))
            .send()
            .await
        {
            let _ = resp.bytes().await;
        }
    }

    /// Loads the embedding model into memory without a tight interactive deadline so Ollama
    /// finishes starting the runner instead of aborting on a 200ms client timeout (HTTP 499).
    pub async fn warm_embed_model(&self, model: &str) {
        let mut payload = serde_json::json!({
            "model": model,
            "input": ["warmup"],
            "keep_alive": self.embed_keep_alive,
        });
        if let Some(threads) = self.embed_threads {
            payload["options"] = serde_json::json!({ "num_thread": threads });
        }
        if let Ok(resp) = self
            .http
            .post(format!("{}/api/embed", self.base_url))
            .timeout(Duration::from_secs(20))
            .json(&payload)
            .send()
            .await
        {
            let _ = resp.bytes().await;
        }
    }

    /// Applies model-specific asymmetric retrieval prefixes (`search_query: ` / `search_document: `
    /// for `nomic-embed*` models) idempotently so cosine similarities stay calibrated.
    pub fn format_embed_input<'a>(
        model: &str,
        text: &'a str,
        is_query: bool,
    ) -> std::borrow::Cow<'a, str> {
        let m = model.to_ascii_lowercase();
        if m.contains("nomic-embed") {
            let prefix = if is_query {
                "search_query: "
            } else {
                "search_document: "
            };
            let trimmed = text.trim_start();
            if trimmed.starts_with("search_query: ")
                || trimmed.starts_with("search_document: ")
                || trimmed.starts_with("clustering: ")
                || trimmed.starts_with("classification: ")
            {
                std::borrow::Cow::Borrowed(text)
            } else {
                std::borrow::Cow::Owned(format!("{prefix}{text}"))
            }
        } else {
            std::borrow::Cow::Borrowed(text)
        }
    }

    pub async fn embed(&self, model: &str, text: &str) -> Result<Vec<f32>, String> {
        let batch = self.embed_batch(model, &[text.to_string()]).await?;
        batch
            .into_iter()
            .next()
            .ok_or_else(|| "Ollama returned empty embeddings".to_string())
    }

    /// Embeds a search query with the model's required asymmetric query prefix (e.g.
    /// `search_query: ` for `nomic-embed-text`).
    pub async fn embed_query(&self, model: &str, query: &str) -> Result<Vec<f32>, String> {
        let formatted = Self::format_embed_input(model, query, true);
        self.embed(model, formatted.as_ref()).await
    }

    /// Embeds a batch of indexed passages/documents with the model's required asymmetric document
    /// prefix (e.g. `search_document: ` for `nomic-embed-text`).
    pub async fn embed_documents_batch(
        &self,
        model: &str,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let formatted: Vec<String> = texts
            .iter()
            .map(|t| Self::format_embed_input(model, t, false).into_owned())
            .collect();
        self.embed_batch(model, &formatted).await
    }

    pub async fn embed_batch(
        &self,
        model: &str,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut payload = serde_json::json!({
            "model": model,
            "input": texts,
            "keep_alive": self.embed_keep_alive,
        });
        if let Some(threads) = self.embed_threads {
            payload["options"] = serde_json::json!({ "num_thread": threads });
        }
        let res = self
            .http
            .post(format!("{}/api/embed", self.base_url))
            .timeout(Duration::from_secs(20))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama embed error: {}", describe_http_error(&e, None)))?;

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
        self.chat_json_schema_with_opts(model, system, user, schema, 120)
            .await
    }

    /// Schema-constrained JSON `/api/chat` call with an explicit output token budget.
    pub async fn chat_json_schema_with_opts(
        &self,
        model: &str,
        system: &str,
        user: &str,
        schema: &serde_json::Value,
        num_predict: usize,
    ) -> Result<String, String> {
        let timeout_secs = if num_predict > 200 { 45 } else { 20 };
        self.chat_json_schema_with_timeout(model, system, user, schema, num_predict, timeout_secs)
            .await
    }

    /// Schema-constrained JSON `/api/chat` call with an explicit token budget AND wall-clock
    /// timeout. Use for long local drafting (protocol `llm_draft`) where CPU-only prompt eval
    /// alone can exceed a minute; pass `OllamaConfig::draft_timeout()`.
    pub async fn chat_json_schema_with_timeout(
        &self,
        model: &str,
        system: &str,
        user: &str,
        schema: &serde_json::Value,
        num_predict: usize,
        timeout_secs: u64,
    ) -> Result<String, String> {
        let mut payload = serde_json::json!({
            "model": model,
            "stream": false,
            "keep_alive": self.keep_alive,
            "format": schema,
            "options": {
                "temperature": 0.0,
                "num_ctx": CHAT_NUM_CTX,
                "num_predict": num_predict
            },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });
        if self.supports_thinking(model).await {
            payload["think"] = serde_json::Value::Bool(false);
        }
        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(Duration::from_secs(timeout_secs))
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                format!(
                    "Ollama schema chat error ({model}): {}",
                    describe_http_error(&e, Some(timeout_secs))
                )
            })?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama schema chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res.json().await.map_err(|e| {
            format!(
                "Invalid Ollama schema chat JSON: {}",
                describe_http_error(&e, Some(timeout_secs))
            )
        })?;
        self.record_timings(&parsed.timings);
        parsed.timings.report("chat_json_schema");
        parsed
            .message
            .and_then(|m| m.content)
            .map(|s| strip_think_blocks(&s))
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Ollama returned an empty schema response".to_string())
    }

    pub async fn chat_once(&self, model: &str, system: &str, user: &str) -> Result<String, String> {
        let mut payload = serde_json::json!({
            "model": model,
            "stream": false,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.2,
                "num_ctx": CHAT_NUM_CTX,
                "num_predict": 384
            },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });
        if self.supports_thinking(model).await {
            payload["think"] = serde_json::Value::Bool(false);
        }
        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama chat error: {}", describe_http_error(&e, None)))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama chat JSON: {e}"))?;
        self.record_timings(&parsed.timings);
        parsed.timings.report("chat_once");
        parsed
            .message
            .and_then(|m| m.content)
            .map(|s| strip_think_blocks(&s))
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
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.1,
                "num_ctx": CHAT_NUM_CTX,
                "num_predict": 768
            },
            "messages": messages,
        });
        if !tools.is_empty() {
            payload["tools"] = serde_json::Value::Array(tools.to_vec());
        }
        if self.supports_thinking(model).await {
            payload["think"] = serde_json::Value::Bool(false);
        }

        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama tool chat error: {}", describe_http_error(&e, None)))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama tool chat failed ({code}): {body}"));
        }

        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama tool chat JSON: {e}"))?;
        self.record_timings(&parsed.timings);
        parsed.timings.report("chat_step_with_tools");
        let Some(msg) = parsed.message else {
            return Err("Ollama returned an empty message".into());
        };
        let content = strip_think_blocks(&msg.content.unwrap_or_default());
        if !msg.tool_calls.is_empty() {
            let calls = msg
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, tc)| {
                    let args = match tc.function.arguments {
                        serde_json::Value::String(s) => match serde_json::from_str(&s) {
                            Ok(val) => val,
                            Err(e) => serde_json::json!({
                                "__arg_parse_error": format!("Malformed tool arguments JSON: {e}")
                            }),
                        },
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
        Ok(ToolChatStep::FinalAnswer(content))
    }

    /// Streams NDJSON tokens from `/api/chat` using arbitrary JSON message objects
    /// (supporting prior `tool` role observations in an agentic loop).
    pub async fn chat_stream_raw<F>(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        on_chunk: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        self.chat_stream_raw_with_tools(model, messages, None, on_chunk)
            .await
    }

    /// Streams NDJSON tokens from `/api/chat`, optionally preserving the frozen `tools` schema
    /// array from prior ReAct rounds so Ollama keeps the KV prefix cache warm across synthesis
    /// (MiniMax Code §3.4). If a small model still emits a tool call with empty prose, falls back
    /// automatically to a single tool-free stream so answer quality never regresses.
    pub async fn chat_stream_raw_with_tools<F>(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        mut on_chunk: F,
    ) -> Result<String, String>
    where
        F: FnMut(&str),
    {
        let (full, saw_tool_call) = self
            .chat_stream_raw_inner(model, messages, tools, &mut on_chunk)
            .await?;
        if tools.is_some() && saw_tool_call && full.trim().is_empty() {
            let (fallback, _) = self
                .chat_stream_raw_inner(model, messages, None, &mut on_chunk)
                .await?;
            return Ok(fallback);
        }
        Ok(full)
    }

    async fn chat_stream_raw_inner<F>(
        &self,
        model: &str,
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        on_chunk: &mut F,
    ) -> Result<(String, bool), String>
    where
        F: FnMut(&str),
    {
        let model_thinks = self.supports_thinking(model).await;
        let enable_think = model_thinks && self.thinking;
        let num_predict = if enable_think {
            STREAM_NUM_PREDICT_THINKING
        } else {
            STREAM_NUM_PREDICT
        };
        let mut payload = serde_json::json!({
            "model": model,
            "stream": true,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.2,
                "num_ctx": CHAT_NUM_CTX,
                "num_predict": num_predict
            },
            "messages": messages,
        });
        if let Some(t) = tools.filter(|slice| !slice.is_empty()) {
            payload["tools"] = serde_json::Value::Array(t.to_vec());
        }
        if model_thinks {
            payload["think"] = serde_json::Value::Bool(enable_think);
        }
        let mut res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(STREAM_TIMEOUT)
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama chat stream error: {}", describe_http_error(&e, None)))?;

        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama chat failed ({code}): {body}"));
        }

        let mut framer = LineByteBuffer::new();
        let mut filter = ThinkTagFilter::default();
        let mut full = String::new();
        let mut finished = false;
        let mut hit_length_limit = false;
        let mut saw_tool_call = false;
        let mut stream_timings: Option<GenTimings> = None;
        while let Some(bytes) = tokio::time::timeout(Duration::from_secs(90), res.chunk())
            .await
            .map_err(|_| "Ollama stream stalled (timed out waiting for next token)".to_string())?
            .map_err(|e| format!("Ollama stream read error: {}", describe_http_error(&e, None)))?
        {
            framer.push_chunk(&bytes, |raw_line| {
                process_ollama_stream_line(
                    raw_line,
                    &mut filter,
                    &mut full,
                    &mut finished,
                    &mut hit_length_limit,
                    &mut saw_tool_call,
                    &mut stream_timings,
                    on_chunk,
                );
            });
            if finished {
                break;
            }
        }
        if !finished {
            framer.finish(|raw_line| {
                process_ollama_stream_line(
                    raw_line,
                    &mut filter,
                    &mut full,
                    &mut finished,
                    &mut hit_length_limit,
                    &mut saw_tool_call,
                    &mut stream_timings,
                    on_chunk,
                );
            });
        }
        if let Some(ref t) = stream_timings {
            self.record_timings(t);
        }
        let tail = filter.finish();
        if !tail.is_empty() {
            on_chunk(&tail);
            full.push_str(&tail);
        }
        if hit_length_limit {
            on_chunk(TRUNCATION_NOTICE);
            full.push_str(TRUNCATION_NOTICE);
        }
        Ok((full, saw_tool_call))
    }

    /// Checks (cached via `/api/show`) whether an installed Ollama model supports `"vision"` inputs.
    pub async fn supports_vision(&self, model: &str) -> bool {
        static VISION_CACHE: OnceLock<RwLock<HashMap<(String, String), bool>>> = OnceLock::new();
        let cache = VISION_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
        let key = (self.base_url.clone(), model.to_string());
        if let Ok(r) = cache.read() {
            if let Some(&v) = r.get(&key) {
                return v;
            }
        }
        let supported = match self
            .http
            .post(format!("{}/api/show", self.base_url))
            .timeout(Duration::from_secs(3))
            .json(&serde_json::json!({ "name": model }))
            .send()
            .await
        {
            Ok(res) if res.status().is_success() => res
                .json::<ShowResponse>()
                .await
                .map(|s| s.capabilities.iter().any(|c| c.eq_ignore_ascii_case("vision")))
                .unwrap_or(false),
            _ => false,
        };
        if let Ok(mut w) = cache.write() {
            w.insert(key, supported);
        }
        supported
    }

    /// Generates a concise semantic visual description of a base64-encoded image using a
    /// vision-capable local Ollama model (e.g. `moondream`, multimodal `gemma4`).
    pub async fn caption_image(
        &self,
        model: &str,
        image_base64: &str,
        prompt: &str,
    ) -> Result<String, String> {
        let payload = serde_json::json!({
            "model": model,
            "stream": false,
            "keep_alive": "2m",
            "options": {
                "temperature": 0.1,
                "num_predict": 160
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64]
                }
            ]
        });
        let res = self
            .http
            .post(format!("{}/api/chat", self.base_url))
            .timeout(Duration::from_secs(35))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Ollama vision caption error: {}", describe_http_error(&e, Some(35))))?;
        if !res.status().is_success() {
            let code = res.status();
            let body = res.text().await.unwrap_or_default();
            return Err(format!("Ollama vision caption failed ({code}): {body}"));
        }
        let parsed: ChatResponse = res
            .json()
            .await
            .map_err(|e| format!("Invalid Ollama vision JSON: {e}"))?;
        parsed
            .message
            .and_then(|m| m.content)
            .map(|s| strip_think_blocks(&s))
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Ollama vision returned empty caption".to_string())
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

/// Processes one NDJSON frame from Ollama's streaming `/api/chat` endpoint.
fn process_ollama_stream_line<F>(
    raw_line: &str,
    filter: &mut ThinkTagFilter,
    full: &mut String,
    finished: &mut bool,
    hit_length_limit: &mut bool,
    saw_tool_call: &mut bool,
    timings_out: &mut Option<GenTimings>,
    on_chunk: &mut F,
) where
    F: FnMut(&str),
{
    if *finished {
        return;
    }
    let line = raw_line.trim();
    if line.is_empty() {
        return;
    }
    if let Ok(frame) = serde_json::from_str::<ChatResponse>(line) {
        if let Some(msg) = frame.message {
            if !msg.tool_calls.is_empty() {
                *saw_tool_call = true;
            }
            if let Some(tok) = msg.content {
                if !tok.is_empty() {
                    let clean = filter.push(&tok);
                    if !clean.is_empty() {
                        on_chunk(&clean);
                        full.push_str(&clean);
                    }
                }
            }
        }
        if frame.done {
            *finished = true;
            *hit_length_limit = frame.done_reason.as_deref() == Some("length");
            frame.timings.report("chat_stream");
            *timings_out = Some(frame.timings);
        }
    }
}

/// Strips any leaked `<think>...</think>` blocks defensively from non-streaming output.
fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            // Unclosed thinking block — drop the incomplete scratchpad.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Zero-overhead streaming filter that suppresses leaked `<think>...</think>` tags if a model
/// ever emits them inside `message.content`, while passing ordinary tokens through immediately.
#[derive(Default)]
struct ThinkTagFilter {
    in_think: bool,
    pending: String,
    emitted_any: bool,
}

impl ThinkTagFilter {
    fn push(&mut self, chunk: &str) -> String {
        self.pending.push_str(chunk);
        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(end) = self.pending.find("</think>") {
                    self.pending.drain(..end + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                // Keep only the last 7 bytes in case `</think>` spans two chunks.
                if self.pending.len() > 7 {
                    let keep_from = floor_char_boundary(&self.pending, self.pending.len() - 7);
                    self.pending.drain(..keep_from);
                }
                break;
            } else {
                if let Some(start) = self.pending.find("<think>") {
                    out.push_str(&self.pending[..start]);
                    self.pending.drain(..start + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                // Hold back only a trailing partial prefix of `<think>`.
                let hold = trailing_tag_prefix_len(&self.pending, "<think>");
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 {
                    out.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            }
        }
        if !self.emitted_any && !out.is_empty() {
            let trimmed = out.trim_start_matches(['\n', '\r']);
            if trimmed.is_empty() {
                return String::new();
            }
            self.emitted_any = true;
            return trimmed.to_string();
        }
        if !out.is_empty() {
            self.emitted_any = true;
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            return String::new();
        }
        let tail = std::mem::take(&mut self.pending);
        if !self.emitted_any {
            tail.trim_start_matches(['\n', '\r']).to_string()
        } else {
            tail
        }
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn trailing_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max_check = (tag.len() - 1).min(s.len());
    for len in (1..=max_check).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return len;
        }
    }
    0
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


/// Renders a `reqwest` error with a plain-language cause plus its full source chain.
/// reqwest's top-level `Display` is just "error sending request for url (...)", which hides
/// whether the real cause was a client timeout, a refused connection, or a reset.
pub(crate) fn describe_http_error(e: &reqwest::Error, timeout_secs: Option<u64>) -> String {
    use std::error::Error as _;
    let head = if e.is_timeout() {
        match timeout_secs {
            Some(s) => format!(
                "timed out after {s}s waiting for the model to finish (Ollama is reachable, \
                 but generation did not complete within this budget)"
            ),
            None => "timed out waiting for Ollama".to_string(),
        }
    } else if e.is_connect() {
        "could not connect to Ollama (is `ollama serve` running?)".to_string()
    } else {
        e.to_string()
    };
    let mut chain: Vec<String> = Vec::new();
    let mut src = e.source();
    while let Some(s) = src {
        let m = s.to_string();
        if !m.is_empty() && !head.contains(&m) && !chain.contains(&m) {
            chain.push(m);
        }
        src = s.source();
    }
    if chain.is_empty() {
        head
    } else {
        format!("{head} [{}]", chain.join(": "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_length_stop_and_output_budget_fits_shared_context() {
        const { assert!(STREAM_NUM_PREDICT_THINKING < CHAT_NUM_CTX / 2) };

        let frame: ChatResponse = serde_json::from_str(
            r#"{"message":{"role":"assistant","content":""},"done":true,"done_reason":"length"}"#,
        )
        .unwrap();
        assert!(frame.done);
        assert_eq!(frame.done_reason.as_deref(), Some("length"));
    }

    #[test]
    fn model_present_respects_explicit_tags() {
        let models = vec!["qwen2.5:latest".into(), "nomic-embed-text:latest".into()];
        assert!(model_present(&models, "nomic-embed-text"));
        assert!(model_present(&models, "qwen2.5"));
        assert!(model_present(&models, "qwen2.5:latest"));
        assert!(!model_present(&models, "qwen2.5:7b"));
        assert!(!model_present(&models, "qwen2.5:3b"));
    }

    #[test]
    fn strip_think_blocks_removes_closed_and_unclosed_blocks() {
        assert_eq!(
            strip_think_blocks("<think>hidden plan</think>\n\nFinal answer."),
            "Final answer."
        );
        assert_eq!(
            strip_think_blocks("Prefix <think>a</think> middle <think>b"),
            "Prefix  middle"
        );
        assert_eq!(strip_think_blocks("Plain answer"), "Plain answer");
    }

    #[test]
    fn streaming_think_filter_handles_split_tags_and_passthrough() {
        let mut f = ThinkTagFilter::default();
        let chunks = ["<th", "ink>reasoning ", "steps</th", "ink>\n\nHello ", "world!"];
        let mut out = String::new();
        for c in chunks {
            out.push_str(&f.push(c));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "Hello world!");

        let mut plain = ThinkTagFilter::default();
        assert_eq!(plain.push("Normal "), "Normal ");
        assert_eq!(plain.push("stream"), "stream");
        assert_eq!(plain.finish(), "");
    }

    #[test]
    fn call_stats_accumulates_and_formats_compactly() {
        let mut s = OllamaCallStats::default();
        s.record(&GenTimings {
            load_duration: 500_000_000,
            prompt_eval_count: 1000,
            prompt_eval_duration: 4_000_000_000,
            eval_count: 100,
            eval_duration: 5_000_000_000,
        });
        assert_eq!(s.requests, 1);
        assert_eq!(s.prompt_tokens, 1000);
        assert_eq!(s.gen_tokens, 100);
        assert_eq!(
            s.format_compact(),
            "reqs:1 in:1000tok (250t/s) out:100tok (20.0t/s) load:500ms"
        );
    }

    #[test]
    fn nomic_embed_applies_asymmetric_prefixes_idempotently() {
        assert_eq!(
            OllamaClient::format_embed_input("nomic-embed-text:latest", "budget report", true),
            "search_query: budget report"
        );
        assert_eq!(
            OllamaClient::format_embed_input("nomic-embed-text", "quarterly numbers", false),
            "search_document: quarterly numbers"
        );
        // Already-prefixed inputs are left untouched.
        assert_eq!(
            OllamaClient::format_embed_input("nomic-embed-text", "search_query: foo", true),
            "search_query: foo"
        );
        // Non-nomic models are passed through unchanged.
        assert_eq!(
            OllamaClient::format_embed_input("mxbai-embed-large", "budget report", true),
            "budget report"
        );
    }
}
