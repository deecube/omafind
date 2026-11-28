use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::process::Command;
use std::time::Duration;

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
}

#[derive(Deserialize)]
struct ChatMsg {
    content: Option<String>,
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
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| format!("Failed creating Ollama HTTP client: {e}"))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub async fn health_check(&self, enabled: bool, chat_model: &str, embed_model: &str) -> OllamaHealth {
        if !enabled {
            return OllamaHealth {
                enabled: false,
                url: self.base_url.clone(),
                reachable: false,
                chat_model: chat_model.to_string(),
                embed_model: embed_model.to_string(),
                has_chat_model: false,
                has_embed_model: false,
                available_models: Vec::new(),
            };
        }

        let resp = self
            .http
            .get(format!("{}/api/tags", self.base_url))
            .timeout(Duration::from_secs(2))
            .send()
            .await;

        let Ok(ok_resp) = resp else {
            return OllamaHealth {
                enabled: true,
                url: self.base_url.clone(),
                reachable: false,
                chat_model: chat_model.to_string(),
                embed_model: embed_model.to_string(),
                has_chat_model: false,
                has_embed_model: false,
                available_models: Vec::new(),
            };
        };

        if !ok_resp.status().is_success() {
            return OllamaHealth {
                enabled: true,
                url: self.base_url.clone(),
                reachable: false,
                chat_model: chat_model.to_string(),
                embed_model: embed_model.to_string(),
                has_chat_model: false,
                has_embed_model: false,
                available_models: Vec::new(),
            };
        }

        let parsed: TagsResponse = ok_resp.json().await.unwrap_or(TagsResponse { models: vec![] });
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

    /// Quietly attempts to wake a sleeping user-level ollama.service before failing closed.
    pub async fn wake_if_installed(&self, enabled: bool, chat_model: &str, embed_model: &str) -> OllamaHealth {
        let initial = self.health_check(enabled, chat_model, embed_model).await;
        if initial.reachable || !enabled {
            return initial;
        }
        let started = Command::new("systemctl")
            .args(["--user", "start", "ollama.service"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if started {
            tokio::time::sleep(Duration::from_millis(600)).await;
            return self.health_check(enabled, chat_model, embed_model).await;
        }
        initial
    }

    pub async fn embed(&self, model: &str, text: &str) -> Result<Vec<f32>, String> {
        let batch = self.embed_batch(model, &[text.to_string()]).await?;
        batch
            .into_iter()
            .next()
            .ok_or_else(|| "Ollama returned empty embeddings".to_string())
    }

    pub async fn embed_batch(&self, model: &str, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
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
        Ok(parsed.embeddings.into_iter().map(|v| normalize_l2(&v)).collect())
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
                    "num_ctx": 2048,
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
}

fn model_present(available: &[String], target: &str) -> bool {
    let target_base = target.split(':').next().unwrap_or(target);
    available.iter().any(|m| {
        m == target || m.strip_suffix(":latest") == Some(target) || m == &format!("{target_base}:latest")
    })
}

pub fn normalize_l2(vec: &[f32]) -> Vec<f32> {
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= f32::EPSILON {
        return vec.to_vec();
    }
    vec.iter().map(|x| x / norm).collect()
}

pub fn encode_f32_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_f32_blob(blob: &[u8]) -> Vec<f32> {
    if blob.len() % 4 != 0 {
        return Vec::new();
    }
    blob.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Assumes L2-normalized vectors for fast dot-product cosine similarity.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Fuse FTS5 BM25 rank order with dense vector similarity rank order using
/// Reciprocal Rank Fusion (`1 / (60 + rank)`).
pub fn rrf_fuse_ids(fts_order: &[String], vec_order: &[String], limit: usize) -> Vec<(String, f64)> {
    const K: f64 = 60.0;
    let mut scores: HashMap<&str, f64> = HashMap::new();

    for (idx, id) in fts_order.iter().enumerate() {
        *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (K + (idx as f64) + 1.0);
    }
    for (idx, id) in vec_order.iter().enumerate() {
        *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (K + (idx as f64) + 1.0);
    }

    let mut ranked: Vec<(String, f64)> = scores
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(limit);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_roundtrip_and_cosine() {
        let v1 = normalize_l2(&[1.0, 2.0, 3.0]);
        let v2 = normalize_l2(&[1.0, 2.0, 3.0]);
        let blob = encode_f32_blob(&v1);
        let decoded = decode_f32_blob(&blob);
        assert_eq!(decoded.len(), 3);
        assert!((cosine_similarity(&decoded, &v2) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rrf_promotes_items_appearing_in_both_lists() {
        let fts = vec!["c".into(), "b".into(), "a".into()];
        let vec = vec!["b".into(), "d".into(), "e".into()];
        let fused = rrf_fuse_ids(&fts, &vec, 3);
        assert_eq!(fused[0].0, "b".to_string()); // rank 2 + rank 1 beats rank 1 only
    }
}
