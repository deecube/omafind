//! Pure float32 vector serialization, cosine similarity, and Reciprocal Rank Fusion (RRF).

use std::collections::HashMap;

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
    if !blob.len().is_multiple_of(4) {
        return Vec::new();
    }
    blob.as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

/// Zero-allocation cosine similarity directly over a little-endian `f32` SQLite `BLOB`.
/// Assumes both `a` and the stored blob are L2-normalized.
pub fn cosine_similarity_le_blob(a: &[f32], blob: &[u8]) -> f32 {
    if a.is_empty() || blob.len() != a.len() * 4 {
        return 0.0;
    }
    let chunks = blob.as_chunks::<4>().0;
    let mut sum = 0.0f32;
    for (&x, &raw) in a.iter().zip(chunks.iter()) {
        sum += x * f32::from_le_bytes(raw);
    }
    sum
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
        assert!((cosine_similarity_le_blob(&v2, &blob) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rrf_promotes_items_appearing_in_both_lists() {
        let fts = vec!["c".into(), "b".into(), "a".into()];
        let vec = vec!["b".into(), "d".into(), "e".into()];
        let fused = rrf_fuse_ids(&fts, &vec, 3);
        assert_eq!(fused[0].0, "b");
    }
}
