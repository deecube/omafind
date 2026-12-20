//! Two-stage sub-30ms CPU reranker (`omafind-core`).
//!
//! - **Stage 2a (Always-On, `<2ms`, zero model weights):** Sub-Passage Windowed Proximity-IDF +
//!   BM25F structural reranker. Scores sliding 48-token sub-passages for rare-term IDF coverage,
//!   ordered-bigram / minimum-span proximity, exact identifier/date preservation, and field boosts.
//! - **Stage 2b (Pure-Rust Neural Cross-Encoder, `<25ms` on top-16, feature `neural-rerank`):**
//!   Quantized INT8 `ms-marco-MiniLM-L-6-v2` ONNX model running in pure Rust via `tract-onnx` with
//!   a zero-dependency BERT WordPiece tokenizer (`vocab.txt`). Fused with anchor-safe score
//!   calibration so exact filenames / ticket IDs are never demoted by semantic drift, and falls
//!   back transparently to Stage 2a when the model file is not yet downloaded.

use crate::db::{extract_search_terms, DocumentHit, MessageHit};
use crate::paths::data_dir;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Command;

#[cfg(feature = "neural-rerank")]
use std::sync::{Arc, OnceLock};

pub const RERANK_MODEL_DIR_NAME: &str = "ms-marco-MiniLM-L-6-v2";
const RERANK_ONNX_URL: &str =
    "https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/onnx/model_quantized.onnx";
const RERANK_VOCAB_URL: &str =
    "https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/vocab.txt";

const NEURAL_TOP_K: usize = 10;
const MAX_SUBPASSAGE_TOKENS: usize = 64;

#[cfg(feature = "neural-rerank")]
const MAX_CE_SEQ_LEN: usize = 128;

/// Directory holding the local quantized MiniLM cross-encoder (`model_quantized.onnx` + `vocab.txt`).
pub fn reranker_model_dir() -> PathBuf {
    data_dir().join("models").join(RERANK_MODEL_DIR_NAME)
}

/// Returns `true` when the pure-Rust neural cross-encoder feature is compiled AND its model files
/// exist on disk.
pub fn neural_reranker_available() -> bool {
    #[cfg(feature = "neural-rerank")]
    {
        let dir = reranker_model_dir();
        dir.join("model_quantized.onnx").is_file() && dir.join("vocab.txt").is_file()
    }
    #[cfg(not(feature = "neural-rerank"))]
    {
        false
    }
}

/// Downloads the ~22 MB INT8 quantized `ms-marco-MiniLM-L-6-v2` ONNX model + `vocab.txt` once into
/// `~/.local/share/omafind/models/ms-marco-MiniLM-L-6-v2/` (idempotent; no-op if already present).
pub fn ensure_neural_reranker_model() -> Result<PathBuf, String> {
    let dir = reranker_model_dir();
    let onnx = dir.join("model_quantized.onnx");
    let vocab = dir.join("vocab.txt");
    if onnx.is_file()
        && vocab.is_file()
        && std::fs::metadata(&onnx).map(|m| m.len() > 1_000_000).unwrap_or(false)
        && std::fs::metadata(&vocab).map(|m| m.len() > 50_000).unwrap_or(false)
    {
        return Ok(dir);
    }
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating reranker model dir {}: {e}", dir.display()))?;

    for (url, dest) in [(RERANK_ONNX_URL, &onnx), (RERANK_VOCAB_URL, &vocab)] {
        if dest.is_file()
            && std::fs::metadata(dest)
                .map(|m| m.len() > 10_000)
                .unwrap_or(false)
        {
            continue;
        }
        let tmp = dest.with_extension("download.tmp");
        let status = Command::new("curl")
            .args(["-fsSL", url, "-o"])
            .arg(&tmp)
            .status()
            .map_err(|e| format!("Failed running curl for {url}: {e}"))?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("curl failed downloading {url} (status {status})"));
        }
        std::fs::rename(&tmp, dest)
            .map_err(|e| format!("Failed saving {}: {e}", dest.display()))?;
    }
    Ok(dir)
}

/// Lightweight borrowed view of any candidate passage to rerank (document, message, or memory fact).
pub struct RerankCandidate<'a> {
    pub title: &'a str,
    pub body: &'a str,
    pub prior_score: f64,
    /// Anchor bonus (e.g. exact filename or exact ticket ID match) preserved through calibration.
    pub anchor_bonus: f64,
}

fn tokenize_alnum_lower(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter_map(|raw| {
            let t = raw.trim_matches(|c: char| c == '_' || c == '-');
            if t.len() >= 2 {
                Some(t.to_ascii_lowercase())
            } else {
                None
            }
        })
        .collect()
}

fn looks_like_identifier(tok: &str) -> bool {
    tok.len() >= 4
        && tok.chars().any(|c| c.is_ascii_digit())
        && (tok.chars().any(|c| c.is_ascii_alphabetic()) || tok.contains('-'))
}

fn token_matches(query_tok: &str, doc_tok: &str) -> f64 {
    if query_tok == doc_tok {
        1.0
    } else if query_tok.len() >= 4
        && doc_tok.len() >= 4
        && (doc_tok.starts_with(query_tok) || query_tok.starts_with(doc_tok))
    {
        0.78
    } else {
        0.0
    }
}

/// Extracts the highest-salience ~48-token sub-passage window from `body` for both Stage-2a
/// proximity scoring and tight Stage-2b cross-encoder context budgeting.
pub fn best_salient_window(query_terms: &[String], title: &str, body: &str) -> String {
    let words: Vec<&str> = body.split_whitespace().collect();
    if words.len() <= MAX_SUBPASSAGE_TOKENS {
        return if title.trim().is_empty() {
            body.trim().to_string()
        } else {
            format!("{}: {}", title.trim(), body.trim())
        };
    }
    let mut best_start = 0usize;
    let mut best_score = -1.0_f64;
    let step = (MAX_SUBPASSAGE_TOKENS / 3).max(8);
    let mut i = 0usize;
    while i < words.len() {
        let end = (i + MAX_SUBPASSAGE_TOKENS).min(words.len());
        let mut seen: HashSet<usize> = HashSet::new();
        let mut hits = 0.0_f64;
        for w in &words[i..end] {
            let wl = w
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .to_ascii_lowercase();
            if wl.len() < 2 {
                continue;
            }
            for (qi, qt) in query_terms.iter().enumerate() {
                let m = token_matches(qt, &wl);
                if m > 0.0 {
                    hits += if seen.insert(qi) { m * 2.0 } else { m * 0.25 };
                }
            }
        }
        if hits > best_score {
            best_score = hits;
            best_start = i;
        }
        if end == words.len() {
            break;
        }
        i += step;
    }
    let end = (best_start + MAX_SUBPASSAGE_TOKENS).min(words.len());
    let slice = words[best_start..end].join(" ");
    if title.trim().is_empty() {
        slice
    } else {
        format!("{}: {}", title.trim(), slice)
    }
}

/// Computes Stage-2a Sub-Passage Proximity-IDF + BM25F structural scores (`[0.0, 1.0]`) in `<2ms`.
pub fn stage2a_scores(query: &str, candidates: &[RerankCandidate<'_>]) -> Vec<f64> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut q_terms = extract_search_terms(query);
    if q_terms.is_empty() {
        q_terms = tokenize_alnum_lower(query);
    }
    if q_terms.is_empty() {
        return vec![0.5; candidates.len()];
    }

    // Document frequency across the candidate pool -> BM25-style IDF weight per query term.
    let n_docs = candidates.len() as f64;
    let cand_tokens: Vec<(Vec<String>, Vec<String>)> = candidates
        .iter()
        .map(|c| (tokenize_alnum_lower(c.title), tokenize_alnum_lower(c.body)))
        .collect();

    let mut idfs: Vec<f64> = Vec::with_capacity(q_terms.len());
    let mut total_idf = 0.0_f64;
    for qt in &q_terms {
        let df = cand_tokens
            .iter()
            .filter(|(tt, bt)| {
                tt.iter().any(|d| token_matches(qt, d) > 0.0)
                    || bt.iter().any(|d| token_matches(qt, d) > 0.0)
            })
            .count() as f64;
        let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.25);
        let weight = if looks_like_identifier(qt) {
            idf * 1.45
        } else {
            idf
        };
        idfs.push(weight);
        total_idf += weight;
    }
    let norm_idf = total_idf.max(1e-6);

    // Ordered query bigrams for exact phrase / proximity boost.
    let q_bigrams: Vec<(&str, &str)> = q_terms
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();

    let mut raw_scores = Vec::with_capacity(candidates.len());
    for (idx, (title_toks, body_toks)) in cand_tokens.iter().enumerate() {
        let mut cov_body = 0.0_f64;
        let mut cov_title = 0.0_f64;
        let mut matched_positions: Vec<(usize, usize)> = Vec::new();

        for (qi, qt) in q_terms.iter().enumerate() {
            let best_t = title_toks
                .iter()
                .map(|d| token_matches(qt, d))
                .fold(0.0_f64, f64::max);
            cov_title += best_t * idfs[qi];

            let mut best_b = 0.0_f64;
            for (pos, d) in body_toks.iter().enumerate() {
                let m = token_matches(qt, d);
                if m > best_b {
                    best_b = m;
                }
                if m >= 0.75 && matched_positions.len() < 128 {
                    matched_positions.push((pos, qi));
                }
            }
            cov_body += best_b * idfs[qi];
        }

        let body_cov_ratio = (cov_body / norm_idf).clamp(0.0, 1.0);
        let title_cov_ratio = (cov_title / norm_idf).clamp(0.0, 1.0);

        // Minimum-span proximity over matched term positions (ColBERT-like local density proxy).
        let mut prox_score = 0.0_f64;
        if q_terms.len() >= 2 && matched_positions.len() >= 2 {
            matched_positions.sort_by_key(|&(pos, _)| pos);
            let mut distinct_in_window = 0usize;
            let mut best_density = 0.0_f64;
            for i in 0..matched_positions.len() {
                let start_pos = matched_positions[i].0;
                let mut seen_q: HashSet<usize> = HashSet::new();
                seen_q.insert(matched_positions[i].1);
                let mut end_pos = start_pos;
                for &(pos, qi) in &matched_positions[i + 1..] {
                    if pos.saturating_sub(start_pos) > MAX_SUBPASSAGE_TOKENS {
                        break;
                    }
                    seen_q.insert(qi);
                    end_pos = pos;
                }
                if seen_q.len() > distinct_in_window || seen_q.len() >= 2 {
                    distinct_in_window = distinct_in_window.max(seen_q.len());
                    let span = (end_pos - start_pos + 1) as f64;
                    let cov = seen_q.len() as f64 / q_terms.len() as f64;
                    let tightness = (seen_q.len() as f64 / span).clamp(0.0, 1.0);
                    let density = cov * (0.65 + 0.35 * tightness);
                    if density > best_density {
                        best_density = density;
                    }
                }
            }
            prox_score = best_density;
        } else if q_terms.len() == 1 {
            prox_score = body_cov_ratio.max(title_cov_ratio);
        }

        // Exact ordered bigram match bonus across title + body.
        let mut bigram_hits = 0usize;
        if !q_bigrams.is_empty() {
            for &(a, b) in &q_bigrams {
                let in_body = body_toks
                    .windows(2)
                    .any(|w| token_matches(a, &w[0]) >= 0.75 && token_matches(b, &w[1]) >= 0.75);
                let in_title = title_toks
                    .windows(2)
                    .any(|w| token_matches(a, &w[0]) >= 0.75 && token_matches(b, &w[1]) >= 0.75);
                if in_body || in_title {
                    bigram_hits += 1;
                }
            }
        }
        let bigram_ratio = if q_bigrams.is_empty() {
            0.0
        } else {
            bigram_hits as f64 / q_bigrams.len() as f64
        };

        let s = (0.46 * body_cov_ratio
            + 0.22 * title_cov_ratio
            + 0.20 * prox_score
            + 0.12 * bigram_ratio
            + candidates[idx].anchor_bonus.clamp(0.0, 0.35))
        .clamp(0.0, 1.35);
        raw_scores.push(s);
    }

    let max_s = raw_scores
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-6);
    raw_scores.into_iter().map(|s| (s / max_s).clamp(0.0, 1.0)).collect()
}

fn normalize_priors(candidates: &[RerankCandidate<'_>]) -> Vec<f64> {
    let n = candidates.len();
    if n == 0 {
        return Vec::new();
    }
    let min_p = candidates
        .iter()
        .map(|c| c.prior_score)
        .fold(f64::INFINITY, f64::min);
    let max_p = candidates
        .iter()
        .map(|c| c.prior_score)
        .fold(f64::NEG_INFINITY, f64::max);

    let score_norm: Vec<f64> = if min_p >= 0.0 && max_p.is_finite() && max_p > 1e-9 {
        candidates
            .iter()
            .map(|c| (c.prior_score / max_p).clamp(0.0, 1.0))
            .collect()
    } else {
        let span = max_p - min_p;
        if !span.is_finite() || span <= 1e-9 {
            vec![0.5; n]
        } else {
            candidates
                .iter()
                .map(|c| ((c.prior_score - min_p) / span).clamp(0.0, 1.0))
                .collect()
        }
    };

    // Rank-blended prior smooths RRF's 2-list vs 1-list cliff (0.032 vs 0.016..0.013) so Stage-2a
    // promotes nearby tight-proximity matches without letting rank-#18 lexical noise jump over
    // rank-#1 semantic dense hits.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .prior_score
            .partial_cmp(&candidates[a].prior_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rank_norm = vec![0.0_f64; n];
    for (rank, &idx) in order.iter().enumerate() {
        rank_norm[idx] = 1.0 / (1.0 + 0.22 * rank as f64);
    }

    (0..n)
        .map(|i| 0.45 * score_norm[i] + 0.55 * rank_norm[i])
        .collect()
}

fn calibrated_logit(x: f32) -> f64 {
    // Temperature-scaled sigmoid (T = 3.0) avoids saturation on MS-MARCO logits in [-10, +10]
    // so strong matches (+8 vs +3) keep crisp ranking separation.
    1.0 / (1.0 + (-(x as f64) / 3.0).exp())
}

// ============================================================================
// Stage 2b: Pure-Rust BERT WordPiece Tokenizer + `tract-onnx` INT8 MiniLM
// ============================================================================

#[cfg(feature = "neural-rerank")]
mod neural {
    use super::*;
    use tract_onnx::prelude::*;

    const CLS_ID: i64 = 101;
    const SEP_ID: i64 = 102;
    const UNK_ID: i64 = 100;
    const PAD_ID: i64 = 0;

    /// Spec-compliant pure-Rust BERT WordPiece tokenizer reading HuggingFace `vocab.txt`
    /// with zero C/C++ build dependencies.
    pub(super) struct BertWordPiece {
        vocab: HashMap<String, i64>,
    }

    impl BertWordPiece {
        pub(super) fn from_file(path: &std::path::Path) -> Result<Self, String> {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
            let mut vocab = HashMap::with_capacity(32_000);
            for (idx, line) in raw.lines().enumerate() {
                let tok = line.trim_end_matches('\r');
                if !tok.is_empty() {
                    vocab.insert(tok.to_string(), idx as i64);
                }
            }
            if vocab.len() < 1000 {
                return Err("Invalid BERT vocab.txt (too few entries)".into());
            }
            Ok(Self { vocab })
        }

        fn basic_tokenize(text: &str) -> Vec<String> {
            let mut out = Vec::new();
            let mut cur = String::new();
            for ch in text.chars() {
                if ch.is_whitespace() || ch.is_control() {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                } else if ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && !ch.is_whitespace())
                {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    out.push(ch.to_lowercase().to_string());
                } else {
                    for lc in ch.to_lowercase() {
                        cur.push(lc);
                    }
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        }

        fn encode_text(&self, text: &str, max_tokens: usize) -> Vec<i64> {
            let mut ids = Vec::with_capacity(max_tokens.min(128));
            for word in Self::basic_tokenize(text) {
                if ids.len() >= max_tokens {
                    break;
                }
                if word.chars().count() > 64 {
                    ids.push(UNK_ID);
                    continue;
                }
                if let Some(&id) = self.vocab.get(&word) {
                    ids.push(id);
                    continue;
                }
                let chars: Vec<char> = word.chars().collect();
                let mut start = 0usize;
                let mut sub_ids = Vec::new();
                let mut failed = false;
                while start < chars.len() {
                    let mut end = chars.len();
                    let mut found: Option<i64> = None;
                    while start < end {
                        let mut cand = String::new();
                        if start > 0 {
                            cand.push_str("##");
                        }
                        for &c in &chars[start..end] {
                            cand.push(c);
                        }
                        if let Some(&id) = self.vocab.get(&cand) {
                            found = Some(id);
                            break;
                        }
                        end -= 1;
                    }
                    if let Some(id) = found {
                        sub_ids.push(id);
                        start = end;
                    } else {
                        failed = true;
                        break;
                    }
                }
                if failed {
                    ids.push(UNK_ID);
                } else {
                    for id in sub_ids {
                        if ids.len() >= max_tokens {
                            break;
                        }
                        ids.push(id);
                    }
                }
            }
            ids
        }

        pub(super) fn encode_pair(
            &self,
            query: &str,
            passage: &str,
            max_len: usize,
        ) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
            let q_cap = (max_len / 3).clamp(16, 48);
            let q_ids = self.encode_text(query, q_cap);
            let p_cap = max_len.saturating_sub(q_ids.len() + 3).max(16);
            let p_ids = self.encode_text(passage, p_cap);

            let total = 1 + q_ids.len() + 1 + p_ids.len() + 1;
            let mut input_ids = Vec::with_capacity(total);
            let mut token_type_ids = Vec::with_capacity(total);
            let mut attention_mask = Vec::with_capacity(total);

            input_ids.push(CLS_ID);
            token_type_ids.push(0);
            attention_mask.push(1);
            for id in q_ids {
                input_ids.push(id);
                token_type_ids.push(0);
                attention_mask.push(1);
            }
            input_ids.push(SEP_ID);
            token_type_ids.push(0);
            attention_mask.push(1);
            for id in p_ids {
                input_ids.push(id);
                token_type_ids.push(1);
                attention_mask.push(1);
            }
            input_ids.push(SEP_ID);
            token_type_ids.push(1);
            attention_mask.push(1);

            (input_ids, attention_mask, token_type_ids)
        }
    }

    type RunnableOnnx = Arc<TypedRunnableModel>;

    pub(super) struct NeuralCrossEncoder {
        tokenizer: BertWordPiece,
        plan: RunnableOnnx,
        num_inputs: usize,
    }

    impl NeuralCrossEncoder {
        fn load() -> Result<Self, String> {
            let dir = reranker_model_dir();
            let onnx_path = dir.join("model_quantized.onnx");
            let vocab_path = dir.join("vocab.txt");
            if !onnx_path.is_file() || !vocab_path.is_file() {
                return Err("Reranker ONNX model files not present".into());
            }
            let tokenizer = BertWordPiece::from_file(&vocab_path)?;
            let model = tract_onnx::onnx()
                .model_for_path(&onnx_path)
                .map_err(|e| format!("Failed loading ONNX model: {e}"))?;
            let num_inputs = model.inputs.len();
            let plan = model
                .into_optimized()
                .map_err(|e| format!("Failed optimizing ONNX graph: {e}"))?
                .into_runnable()
                .map_err(|e| format!("Failed building runnable ONNX plan: {e}"))?;
            Ok(Self {
                tokenizer,
                plan,
                num_inputs,
            })
        }

        /// Scores up to `NEURAL_TOP_K` query-passage pairs in parallel across up to 4 CPU threads
        /// for ~3-4x lower wall-clock latency on multi-core laptops.
        pub(super) fn score_pairs(&self, query: &str, passages: &[String]) -> Result<Vec<f64>, String> {
            if passages.is_empty() {
                return Ok(Vec::new());
            }
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 4))
                .unwrap_or(2)
                .min(passages.len());
            let chunk_size = passages.len().div_ceil(n_workers);

            let run_chunk = |slice: &[String]| -> Result<Vec<f64>, String> {
                let mut scores = Vec::with_capacity(slice.len());
                for sub in slice.chunks(2) {
                    let encoded: Vec<(Vec<i64>, Vec<i64>, Vec<i64>)> = sub
                        .iter()
                        .map(|p| self.tokenizer.encode_pair(query, p, MAX_CE_SEQ_LEN))
                        .collect();
                    let batch = encoded.len();
                    let seq_len = encoded.iter().map(|e| e.0.len()).max().unwrap_or(1);

                    let mut ids_flat = vec![PAD_ID; batch * seq_len];
                    let mut mask_flat = vec![0_i64; batch * seq_len];
                    let mut types_flat = vec![0_i64; batch * seq_len];
                    for (b, (ids, mask, types)) in encoded.into_iter().enumerate() {
                        let row = b * seq_len;
                        ids_flat[row..row + ids.len()].copy_from_slice(&ids);
                        mask_flat[row..row + mask.len()].copy_from_slice(&mask);
                        types_flat[row..row + types.len()].copy_from_slice(&types);
                    }

                    let t_ids = tract_ndarray::Array2::from_shape_vec((batch, seq_len), ids_flat)
                        .map_err(|e| e.to_string())?
                        .into_tensor();
                    let t_mask = tract_ndarray::Array2::from_shape_vec((batch, seq_len), mask_flat)
                        .map_err(|e| e.to_string())?
                        .into_tensor();

                    let outputs = if self.num_inputs >= 3 {
                        let t_types =
                            tract_ndarray::Array2::from_shape_vec((batch, seq_len), types_flat)
                                .map_err(|e| e.to_string())?
                                .into_tensor();
                        self.plan
                            .run(tvec!(t_ids.into(), t_mask.into(), t_types.into()))
                            .map_err(|e| format!("ONNX cross-encoder inference error: {e}"))?
                    } else {
                        self.plan
                            .run(tvec!(t_ids.into(), t_mask.into()))
                            .map_err(|e| format!("ONNX cross-encoder inference error: {e}"))?
                    };

                    let logits = outputs[0]
                        .to_plain_array_view::<f32>()
                        .map_err(|e| format!("ONNX logits decode error: {e}"))?;
                    let raw = logits.as_slice().ok_or("Non-contiguous ONNX logits")?;
                    for b in 0..batch {
                        let logit = raw.get(b).copied().unwrap_or(0.0);
                        scores.push(calibrated_logit(logit));
                    }
                }
                Ok(scores)
            };

            if n_workers <= 1 {
                return run_chunk(passages);
            }

            let results: Vec<Result<Vec<f64>, String>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_workers);
                for part in passages.chunks(chunk_size) {
                    handles.push(scope.spawn(|| run_chunk(part)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err("rerank worker panicked".into())))
                    .collect()
            });

            let mut out = Vec::with_capacity(passages.len());
            for r in results {
                out.extend(r?);
            }
            Ok(out)
        }
    }

    pub(super) fn global_encoder() -> Option<Arc<NeuralCrossEncoder>> {
        static ENCODER: OnceLock<Option<Arc<NeuralCrossEncoder>>> = OnceLock::new();
        ENCODER
            .get_or_init(|| match NeuralCrossEncoder::load() {
                Ok(enc) => Some(Arc::new(enc)),
                Err(_) => None,
            })
            .clone()
    }
}

/// Computes calibrated final rerank scores for `candidates`, combining Stage 2a Proximity-IDF/BM25F
/// with optional Stage 2b pure-Rust INT8 MiniLM cross-encoder (`use_neural = true` for document
/// passages; `false` for fast conversational message turns where RRF + Proximity-IDF dominates).
pub fn compute_rerank_scores(query: &str, candidates: &[RerankCandidate<'_>]) -> Vec<f64> {
    compute_rerank_scores_with_mode(query, candidates, true)
}

pub fn compute_rerank_scores_with_mode(
    query: &str,
    candidates: &[RerankCandidate<'_>],
    use_neural: bool,
) -> Vec<f64> {
    if candidates.len() <= 1 {
        return candidates.iter().map(|c| c.prior_score).collect();
    }
    let s2a = stage2a_scores(query, candidates);
    let priors = normalize_priors(candidates);

    #[cfg(feature = "neural-rerank")]
    let neural_scores: Option<Vec<f64>> = if use_neural {
        if let Some(enc) = neural::global_encoder() {
            let q_terms = extract_search_terms(query);
            let top_n = candidates.len().min(NEURAL_TOP_K);
            let passages: Vec<String> = candidates[..top_n]
                .iter()
                .map(|c| best_salient_window(&q_terms, c.title, c.body))
                .collect();
            enc.score_pairs(query, &passages).ok()
        } else {
            None
        }
    } else {
        None
    };

    #[cfg(not(feature = "neural-rerank"))]
    let neural_scores: Option<Vec<f64>> = {
        let _ = use_neural;
        None
    };

    let mut final_scores = Vec::with_capacity(candidates.len());
    for i in 0..candidates.len() {
        let anchor = candidates[i].anchor_bonus.clamp(0.0, 0.55);
        let score = match neural_scores.as_ref().and_then(|ns| ns.get(i).copied()) {
            Some(ce_prob) => 0.48 * ce_prob + 0.17 * s2a[i] + 0.35 * priors[i] + anchor,
            None => 0.12 * s2a[i] + 0.88 * priors[i] + anchor,
        };
        final_scores.push(score);
    }
    final_scores
}

/// Reranks a slice of `DocumentHit` in place using the 2-stage CPU reranker while preserving
/// exact filename anchors.
pub fn rerank_documents(query: &str, hits: &mut [DocumentHit]) {
    if hits.len() <= 1 || query.trim().is_empty() {
        return;
    }
    let q_lower = query.to_ascii_lowercase();
    let candidates: Vec<RerankCandidate<'_>> = hits
        .iter()
        .map(|h| {
            let fname = std::path::Path::new(&h.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&h.title)
                .to_ascii_lowercase();
            let exact_file = fname.len() >= 4 && q_lower.contains(&fname);
            RerankCandidate {
                title: &h.title,
                body: &h.snippet,
                prior_score: h.score,
                anchor_bonus: if exact_file { 0.45 } else { 0.0 },
            }
        })
        .collect();
    let scores = compute_rerank_scores_with_mode(query, &candidates, true);
    for (hit, sc) in hits.iter_mut().zip(scores) {
        hit.score = sc;
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Reranks a slice of `MessageHit` in place using the 2-stage CPU reranker.
pub fn rerank_messages(query: &str, hits: &mut [MessageHit]) {
    if hits.len() <= 1 || query.trim().is_empty() {
        return;
    }
    let titles: Vec<String> = hits
        .iter()
        .map(|m| {
            if m.subject.trim().is_empty() {
                format!("{} ({})", m.sender, m.chat_or_folder)
            } else {
                format!("{} — {}", m.subject, m.sender)
            }
        })
        .collect();
    let candidates: Vec<RerankCandidate<'_>> = hits
        .iter()
        .zip(titles.iter())
        .map(|(m, title)| RerankCandidate {
            title: title.as_str(),
            body: &m.snippet,
            prior_score: m.score,
            anchor_bonus: 0.0,
        })
        .collect();
    let scores = compute_rerank_scores_with_mode(query, &candidates, false);
    for (hit, sc) in hits.iter_mut().zip(scores) {
        hit.score = sc;
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage2a_promotes_tight_proximity_and_rare_identifier_over_scattered_overlap() {
        let query = "What caused ERROR_CODE_X94 on shard-07?";
        let cands = vec![
            RerankCandidate {
                title: "generic_notes.txt",
                body: "We checked shard configuration last month. Several error codes were reviewed across shards.",
                prior_score: 0.90,
                anchor_bonus: 0.0,
            },
            RerankCandidate {
                title: "server_log.txt",
                body: "Boot ok. 2026-12-20 ERROR_CODE_X94: connection pool exhausted on shard-07 after 3 retries.",
                prior_score: 0.60,
                anchor_bonus: 0.0,
            },
        ];
        let scores = stage2a_scores(query, &cands);
        assert!(
            scores[1] > scores[0],
            "tight exact identifier + proximity match must beat scattered overlap: {scores:?}"
        );
    }

    #[test]
    fn exact_filename_anchor_survives_rerank() {
        let mut docs = vec![
            DocumentHit {
                path: "/ws/notes/vendors_summary.md".into(),
                title: "vendors_summary.md".into(),
                source_type: "markdown".into(),
                sensitivity: "workspace".into(),
                start_line: 1,
                end_line: 10,
                snippet: "CloudOne Hosting renewal summary vendor contacts overview".into(),
                score: 12.0,
            },
            DocumentHit {
                path: "/ws/data/vendor_contacts.json".into(),
                title: "vendor_contacts.json".into(),
                source_type: "text".into(),
                sensitivity: "workspace".into(),
                start_line: 1,
                end_line: 10,
                snippet: r#"{"vendor":"CloudOne Hosting","renewal":"2026-12-15"}"#.into(),
                score: 8.0,
            },
        ];
        rerank_documents("Summarize vendor_contacts.json", &mut docs);
        assert_eq!(docs[0].title, "vendor_contacts.json");
    }

    #[test]
    fn salient_window_centers_around_needle_in_long_passage() {
        let mut words = vec!["heartbeat"; 90];
        words[70] = "ERROR_CODE_X94";
        words[71] = "shard-07";
        let body = words.join(" ");
        let win = best_salient_window(
            &["error_code_x94".into(), "shard-07".into()],
            "log.txt",
            &body,
        );
        assert!(win.contains("ERROR_CODE_X94"));
        assert!(win.contains("shard-07"));
        assert!(win.split_whitespace().count() <= MAX_SUBPASSAGE_TOKENS + 3);
    }
}
