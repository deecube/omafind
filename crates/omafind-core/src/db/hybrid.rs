//! Generic hybrid FTS5 + dense cosine vector Reciprocal Rank Fusion (RRF) pipeline.

use crate::vector::rrf_fuse_ids;
use std::collections::{HashMap, HashSet};

/// Minimum cosine similarity to corroborate an existing FTS lexical match via RRF.
pub(crate) const CORROBORATION_MIN_SIM: f32 = 0.44;

/// Minimum cosine similarity to inject a brand-new vector-only hit with zero lexical FTS match.
pub(crate) const VECTOR_ONLY_MIN_SIM: f32 = 0.66;

/// Returns true when `sim` meets the calibrated gate for either corroborating an FTS hit
/// (`>= 0.44`) or introducing a purely semantic vector-only hit (`>= 0.66`).
pub(crate) fn passes_vector_gate(sim: f32, has_fts_match: bool) -> bool {
    if has_fts_match {
        sim >= CORROBORATION_MIN_SIM
    } else {
        sim >= VECTOR_ONLY_MIN_SIM
    }
}

/// Fuses lexical `fts_hits` with cosine-scored vector candidates (`vec_scored`), deduplicating IDs
/// and applying Reciprocal Rank Fusion before updating each item's `score`.
pub(crate) fn fuse_hybrid_hits<T, FId, FScore>(
    fts_hits: Vec<T>,
    mut vec_scored: Vec<(String, f32)>,
    mut by_id: HashMap<String, T>,
    limit: usize,
    get_id: FId,
    mut set_score: FScore,
) -> Vec<T>
where
    FId: Fn(&T) -> String,
    FScore: FnMut(&mut T, f64),
{
    vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen = HashSet::new();
    let vec_order: Vec<String> = vec_scored
        .into_iter()
        .filter(|(id, _)| seen.insert(id.clone()))
        .take(limit * 2)
        .map(|(id, _)| id)
        .collect();
    let fts_order: Vec<String> = fts_hits.iter().map(&get_id).collect();

    rrf_fuse_ids(&fts_order, &vec_order, limit)
        .into_iter()
        .filter_map(|(id, score)| {
            by_id.remove(&id).map(|mut item| {
                set_score(&mut item, score);
                item
            })
        })
        .collect()
}
