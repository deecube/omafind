//! Opportunistic, preemptible idle-time Vision Captioner for local images & screenshots.
//!
//! Auto-detects via Ollama `/api/show` whether any installed model supports `"vision"` (e.g.,
//! `moondream` or multimodal `gemma4`). Incurs zero overhead on text-only setups; when a VLM is
//! installed, enriches uncaptioned `source_type = 'image'` chunks during deep-idle windows with a
//! `[Visual Summary]` section and clears the chunk embedding so the embedder indexes it.

use crate::state::DaemonState;
use omafind_core::ollama::OllamaHealth;
use std::sync::Arc;

const MAX_VISION_FILE_BYTES: u64 = 4 * 1024 * 1024;

fn encode_base64_std(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

async fn find_vision_model(state: &DaemonState, health: &OllamaHealth) -> Option<String> {
    for candidate in &health.available_models {
        if state.ollama.supports_vision(candidate).await {
            return Some(candidate.clone());
        }
    }
    None
}

/// Captions up to 1 uncaptioned local image chunk if a vision-capable Ollama model is available,
/// racing the HTTP call against interactive preemption (`HTTP 499` abort in `<25ms`).
pub(crate) async fn run_preemptible_vision_caption_tick(
    state: &DaemonState,
    health: &OllamaHealth,
) -> bool {
    let start_gen = state.preempt_generation();
    if state.has_active_interactive_lease() || !health.reachable {
        return false;
    }
    let Some(vision_model) = find_vision_model(state, health).await else {
        return false;
    };

    let reader_arc = Arc::clone(&state.db_reader);
    let candidate: Option<(i64, String, String)> = tokio::task::spawn_blocking(move || {
        let Ok(db) = reader_arc.lock() else {
            return None;
        };
        db.next_uncaptioned_image_chunk().ok().flatten()
    })
    .await
    .ok()
    .flatten();

    let Some((chunk_id, path_str, existing_text)) = candidate else {
        return false;
    };

    let Ok(meta) = std::fs::metadata(&path_str) else {
        return false;
    };
    if !meta.is_file() || meta.len() > MAX_VISION_FILE_BYTES {
        return false;
    }
    let Ok(bytes) = std::fs::read(&path_str) else {
        return false;
    };
    let b64 = encode_base64_std(&bytes);
    let prompt = "Describe this image concisely for personal search indexing (2-3 sentences). \
                  Include visible headings, amounts, dates, objects, people count, or UI screen topic.";

    let caption_res = tokio::select! {
        biased;
        _ = state.wait_for_preemption(start_gen) => return false,
        res = state.ollama.caption_image(&vision_model, &b64, prompt) => res,
    };

    let Ok(caption) = caption_res else {
        return false;
    };
    let updated = format!("{existing_text}\n[Visual Summary]\n{}\n", caption.trim());
    let writer_arc = Arc::clone(&state.db);
    let saved = tokio::task::spawn_blocking(move || {
        writer_arc
            .lock()
            .ok()
            .and_then(|db| db.append_image_visual_summary(chunk_id, &updated).ok())
            .unwrap_or(false)
    })
    .await
    .unwrap_or(false);
    saved
}
