//! E-mem / HippoRAG Iterative Multi-Hop Entity-Bridge Expansion & Submodular MMR Diversity.
//!
//! Solves the multi-session & multi-hop recall ceiling on long personal histories (LoCoMo,
//! LongMemEval_S, cross-channel inbox + doc questions):
//! 1. **Selective Trigger (`plan_multihop`):** Fires only when a query exhibits multi-hop /
//!    aggregation / comparison cues OR Pass-1 top-5 leaves high-IDF query facets uncovered (`0ms`
//!    overhead on simple single-fact lookups).
//! 2. **Residual-Facet & Bridge-Entity Hop 2 (`<12ms`):**
//!    - Queries uncovered query terms stripped of already-saturated Pass-1 words.
//!    - Extracts salient proper-noun / identifier bridge entities from Pass-1 passages (e.g.
//!      account manager discovered in a JSON file -> hops into emails/messages for that person).
//! 3. **Submodular MMR Selection (`mmr_select`):** Maximizes relevance while penalizing near-duplicate
//!    token overlap and over-representation of a single thread/session so top-K covers distinct
//!    sessions and complementary evidence.

use crate::db::{
    extract_search_terms, is_common_english_stopword, DocumentHit, IndexDb, MessageFilter,
    MessageHit, MessageOrder,
};
use crate::rerank::{rerank_documents, rerank_messages};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultihopPlan {
    pub should_expand: bool,
    pub multi_session_diversity: bool,
    pub residual_query: Option<String>,
    pub bridge_queries: Vec<String>,
}

/// Detects queries that require aggregating or linking facts across multiple sessions, emails,
/// or documents (`how many`, `both`, `all`, `compare`, `between`, `changed`, etc.).
pub fn is_multihop_or_aggregation_query(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let phrases = [
        "how many",
        "how much total",
        "in total",
        "altogether",
        "all the",
        "all of",
        "both ",
        "every ",
        "compare ",
        "difference between",
        "between ",
        "before and after",
        "changed from",
        "used to",
        "originally",
        "across ",
        "combine",
        "as well as",
        "and also",
        "which one",
        "earlier or later",
        "sooner",
        "more times",
        "how often",
    ];
    if phrases.iter().any(|p| lower.contains(p)) {
        return true;
    }
    // Conjunction joining two distinct capitalized entities or clause questions.
    let has_and = lower.contains(" and ");
    let q_terms = extract_search_terms(query);
    has_and && q_terms.len() >= 5
}

/// Extracts salient capitalized multi-word names, organizations, or alphanumeric identifiers from
/// Pass-1 passages that are NOT already in `query` — serving as HippoRAG bridge anchors for Hop 2.
pub fn extract_bridge_entities(query: &str, pass1_texts: &[&str], max_bridges: usize) -> Vec<String> {
    let q_lower = query.to_ascii_lowercase();
    let mut counts: HashMap<String, usize> = HashMap::new();

    for text in pass1_texts.iter().take(4) {
        let mut seen_in_doc: HashSet<String> = HashSet::new();
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let mut i = 0usize;
        while i < tokens.len() {
            let clean = tokens[i].trim_matches(|c: char| {
                !c.is_alphanumeric() && c != '-' && c != '_' && c != '@' && c != '.'
            });
            let clean = clean.trim_end_matches('.');
            if clean.len() < 3 {
                i += 1;
                continue;
            }

            // 1. Structured alphanumeric identifier (order ID, ticket, code, email).
            let has_alpha = clean.chars().any(|c| c.is_ascii_alphabetic());
            let has_digit = clean.chars().any(|c| c.is_ascii_digit());
            if (clean.contains('@') && clean.contains('.'))
                || (has_alpha && has_digit && clean.len() >= 5 && clean.len() <= 28)
            {
                let key = clean.to_string();
                let kl = key.to_ascii_lowercase();
                if !q_lower.contains(&kl) && seen_in_doc.insert(kl) {
                    *counts.entry(key).or_insert(0) += 2;
                }
                i += 1;
                continue;
            }

            // 2. Two-word capitalized proper noun (e.g. "Alex Rivera", "CloudOne Hosting", "Portland Studio")
            //    not starting a sentence right after `.` / `!` / `?` unless second word is also capitalized.
            let first_cap = clean.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            if first_cap
                && !is_common_english_stopword(&clean.to_ascii_lowercase())
                && clean.chars().skip(1).any(|c| c.is_ascii_lowercase())
            {
                if let Some(next_raw) = tokens.get(i + 1) {
                    let next = next_raw
                        .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
                        .trim_end_matches('.');
                    let next_cap = next.chars().next().is_some_and(|c| c.is_ascii_uppercase());
                    if next.len() >= 2
                        && next_cap
                        && !is_common_english_stopword(&next.to_ascii_lowercase())
                        && next.chars().skip(1).any(|c| c.is_ascii_lowercase())
                    {
                        let phrase = format!("{clean} {next}");
                        let pl = phrase.to_ascii_lowercase();
                        if !q_lower.contains(&pl)
                            && !matches!(
                                clean,
                                "January"
                                    | "February"
                                    | "March"
                                    | "April"
                                    | "May"
                                    | "June"
                                    | "July"
                                    | "August"
                                    | "September"
                                    | "October"
                                    | "November"
                                    | "December"
                                    | "Monday"
                                    | "Tuesday"
                                    | "Wednesday"
                                    | "Thursday"
                                    | "Friday"
                                    | "Saturday"
                                    | "Sunday"
                            )
                            && seen_in_doc.insert(pl)
                        {
                            *counts.entry(phrase).or_insert(0) += 1;
                        }
                        i += 2;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }

    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(max_bridges)
        .map(|(ent, _)| ent)
        .collect()
}

/// Decides whether Hop-2 multi-hop expansion should run and builds targeted residual-facet and
/// bridge-entity subqueries.
pub fn plan_multihop(query: &str, pass1_texts: &[&str]) -> MultihopPlan {
    let q_terms = extract_search_terms(query);
    if q_terms.is_empty() {
        return MultihopPlan::default();
    }
    let multi_cue = is_multihop_or_aggregation_query(query);

    let joined_pass1 = pass1_texts
        .iter()
        .take(5)
        .copied()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();

    let mut uncovered = Vec::new();
    let mut covered = 0usize;
    for t in &q_terms {
        if joined_pass1.contains(t.as_str()) {
            covered += 1;
        } else if t.len() >= 3 {
            uncovered.push(t.clone());
        }
    }
    let coverage = covered as f64 / q_terms.len() as f64;
    let low_coverage = q_terms.len() >= 3 && !uncovered.is_empty() && coverage < 0.65;

    if !multi_cue && !low_coverage {
        return MultihopPlan::default();
    }

    let residual_query = if !uncovered.is_empty() {
        // Pair uncovered facet terms with at most 1 anchor term from the query for precision.
        let mut parts = uncovered;
        if parts.len() == 1 {
            if let Some(anchor) = q_terms.iter().find(|t| *t != &parts[0] && t.len() >= 4) {
                parts.push(anchor.clone());
            }
        }
        Some(parts.join(" "))
    } else {
        None
    };

    let bridge_queries = if multi_cue && !pass1_texts.is_empty() {
        extract_bridge_entities(query, pass1_texts, 2)
            .into_iter()
            .map(|ent| {
                // Anchor bridge entity with 2 core query terms to prevent topical drift.
                let anchor: Vec<&str> = q_terms.iter().take(2).map(String::as_str).collect();
                if anchor.is_empty() {
                    ent
                } else {
                    format!("{ent} {}", anchor.join(" "))
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let should_expand = residual_query.is_some() || !bridge_queries.is_empty();
    MultihopPlan {
        should_expand,
        multi_session_diversity: multi_cue,
        residual_query,
        bridge_queries,
    }
}

fn token_set(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Submodular Maximal Marginal Relevance (MMR) selector: preserves top-ranked items while
/// diversifying across threads/sessions and suppressing near-duplicate passages.
pub fn mmr_select_indices<T, FText, FGroup, FScore>(
    items: &[T],
    k: usize,
    lambda: f64,
    text_of: FText,
    group_of: FGroup,
    score_of: FScore,
) -> Vec<usize>
where
    FText: Fn(&T) -> &str,
    FGroup: Fn(&T) -> &str,
    FScore: Fn(&T) -> f64,
{
    let n = items.len();
    let want = k.min(n);
    if want <= 1 {
        return (0..want).collect();
    }
    let min_s = items.iter().map(&score_of).fold(f64::INFINITY, f64::min);
    let max_s = items
        .iter()
        .map(&score_of)
        .fold(f64::NEG_INFINITY, f64::max);
    let norm_scores: Vec<f64> = if min_s >= 0.0 && max_s > 1e-9 {
        // Ratio normalization preserves tight top-K relevance ratios without artificially
        // crushing strong candidates (#3/#4) down to 0.0.
        items
            .iter()
            .map(|it| (score_of(it) / max_s).clamp(0.0, 1.0))
            .collect()
    } else {
        let span = (max_s - min_s).max(1e-9);
        items
            .iter()
            .map(|it| ((score_of(it) - min_s) / span).clamp(0.0, 1.0))
            .collect()
    };
    let tok_sets: Vec<HashSet<String>> = items.iter().map(|it| token_set(text_of(it))).collect();

    let mut selected: Vec<usize> = Vec::with_capacity(want);
    let mut used = vec![false; n];
    let mut group_counts: HashMap<&str, usize> = HashMap::new();

    // Always keep rank #1 anchor intact.
    selected.push(0);
    used[0] = true;
    *group_counts.entry(group_of(&items[0])).or_insert(0) += 1;

    let lam = lambda.clamp(0.3, 0.95);
    while selected.len() < want {
        let mut best_idx = None;
        let mut best_val = f64::NEG_INFINITY;
        for i in 0..n {
            if used[i] {
                continue;
            }
            let max_sim = selected
                .iter()
                .map(|&j| jaccard(&tok_sets[i], &tok_sets[j]))
                .fold(0.0_f64, f64::max);
            let same_group_count = *group_counts.get(group_of(&items[i])).unwrap_or(&0);
            let group_pen = if same_group_count == 0 {
                0.0
            } else {
                (0.22 * same_group_count as f64).min(0.65)
            };
            let redundancy = (max_sim + group_pen).min(1.0);
            let mmr = lam * norm_scores[i] - (1.0 - lam) * redundancy;
            if mmr > best_val {
                best_val = mmr;
                best_idx = Some(i);
            }
        }
        let Some(pick) = best_idx else { break };
        used[pick] = true;
        selected.push(pick);
        *group_counts.entry(group_of(&items[pick])).or_insert(0) += 1;
    }
    selected
}

/// Maps a Hop-2 candidate's raw score (often on FTS5 BM25 scale `[1..25]`) cleanly onto
/// the tail of Pass-1's score space (strictly below single-list RRF hits at `~0.50 * pass1_max`)
/// so Hop-2 never evicts Pass-1 semantic dense hits on raw prior alone, yet strong Hop-2 evidence
/// can still rise via reranker merit or fill remaining slots.
fn rescale_hop2_score(raw_score: f64, extra_max: f64, pass1_tail: f64) -> f64 {
    let rel = if extra_max > 1e-9 && raw_score.is_finite() {
        (raw_score / extra_max).clamp(0.0, 1.0)
    } else {
        0.5
    };
    pass1_tail * (0.65 + 0.30 * rel)
}

/// Runs selective Hop-2 expansion + 2-stage reranking + MMR session diversity over messages.
pub fn expand_and_rerank_messages(
    db: &IndexDb,
    query: &str,
    _query_vec: Option<&[f32]>,
    filter: &MessageFilter<'_>,
    mut pass1: Vec<MessageHit>,
) -> Result<Vec<MessageHit>, String> {
    let want = filter.limit.clamp(1, 50);
    if pass1.is_empty() || query.trim().is_empty() {
        return Ok(pass1);
    }

    let pass1_texts: Vec<&str> = pass1.iter().take(5).map(|m| m.snippet.as_str()).collect();
    let plan = plan_multihop(query, &pass1_texts);

    if plan.should_expand {
        let pass1_max = pass1
            .iter()
            .map(|m| m.score)
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        let pass1_tail = pass1
            .get(pass1.len().min(want).saturating_sub(1))
            .map(|m| m.score)
            .unwrap_or(pass1_max * 0.45)
            .min(pass1_max * 0.48)
            .max(1e-6);
        let mut seen_ids: HashSet<String> = pass1.iter().map(|m| m.id.clone()).collect();
        let mut hop_filter = filter.clone();
        hop_filter.order = MessageOrder::Relevance;
        hop_filter.limit = want.min(12);

        let mut subqueries: Vec<&str> = Vec::new();
        if let Some(ref rq) = plan.residual_query {
            subqueries.push(rq.as_str());
        }
        for bq in &plan.bridge_queries {
            subqueries.push(bq.as_str());
        }
        for sq in subqueries {
            // Pass `None` for query_vec on Hop-2 subqueries so residual/bridge hops retrieve
            // genuinely orthogonal lexical hits instead of re-fetching Pass-1's dense neighborhood.
            let extra = db.search_messages_hybrid_by_filter(sq, None, &hop_filter)?;
            let extra_max = extra
                .iter()
                .map(|m| m.score)
                .fold(0.0_f64, f64::max)
                .max(1e-6);
            for mut m in extra {
                if seen_ids.insert(m.id.clone()) {
                    m.score = rescale_hop2_score(m.score, extra_max, pass1_tail);
                    pass1.push(m);
                }
            }
        }
    }

    // Preserve chronological recency when caller explicitly asked for `NewestRelevant`.
    if filter.order != MessageOrder::NewestRelevant {
        rerank_messages(query, &mut pass1);
    }

    if plan.multi_session_diversity && pass1.len() > want {
        let idxs = mmr_select_indices(
            &pass1,
            want,
            0.72,
            |m| m.snippet.as_str(),
            |m| m.thread_id.as_str(),
            |m| m.score,
        );
        let picked: Vec<MessageHit> = idxs.into_iter().map(|i| pass1[i].clone()).collect();
        return Ok(picked);
    }

    pass1.truncate(want);
    Ok(pass1)
}

/// Runs selective Hop-2 expansion + 2-stage reranking + MMR document diversity over documents.
pub fn expand_and_rerank_documents(
    db: &IndexDb,
    query: &str,
    _query_vec: Option<&[f32]>,
    path_prefix: Option<&str>,
    file_types: Option<&[String]>,
    allow_private: bool,
    limit: usize,
    mut pass1: Vec<DocumentHit>,
) -> Result<Vec<DocumentHit>, String> {
    let want = limit.clamp(1, 50);
    if pass1.is_empty() || query.trim().is_empty() {
        return Ok(pass1);
    }

    let pass1_texts: Vec<&str> = pass1.iter().take(5).map(|d| d.snippet.as_str()).collect();
    let plan = plan_multihop(query, &pass1_texts);

    if plan.should_expand {
        let pass1_max = pass1
            .iter()
            .map(|d| d.score)
            .fold(0.0_f64, f64::max)
            .max(1e-6);
        let pass1_tail = pass1
            .get(pass1.len().min(want).saturating_sub(1))
            .map(|d| d.score)
            .unwrap_or(pass1_max * 0.45)
            .min(pass1_max * 0.48)
            .max(1e-6);
        let mut seen_paths: HashSet<String> = pass1.iter().map(|d| d.path.clone()).collect();
        let mut subqueries: Vec<&str> = Vec::new();
        if let Some(ref rq) = plan.residual_query {
            subqueries.push(rq.as_str());
        }
        for bq in &plan.bridge_queries {
            subqueries.push(bq.as_str());
        }
        for sq in subqueries {
            let extra = db.search_documents_hybrid(
                sq,
                None,
                path_prefix,
                file_types,
                allow_private,
                want.min(10),
            )?;
            let extra_max = extra
                .iter()
                .map(|d| d.score)
                .fold(0.0_f64, f64::max)
                .max(1e-6);
            for mut d in extra {
                if seen_paths.insert(d.path.clone()) {
                    d.score = rescale_hop2_score(d.score, extra_max, pass1_tail);
                    pass1.push(d);
                }
            }
        }
    }

    rerank_documents(query, &mut pass1);
    if plan.multi_session_diversity && pass1.len() > want {
        let idxs = mmr_select_indices(
            &pass1,
            want,
            0.75,
            |d| d.snippet.as_str(),
            |d| d.path.as_str(),
            |d| d.score,
        );
        return Ok(idxs.into_iter().map(|i| pass1[i].clone()).collect());
    }

    pass1.truncate(want);
    Ok(pass1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hop2_rescaling_prevents_bm25_scale_from_swamping_rrf_pass1() {
        let pass1_rrf_dense_only = 0.016_f64;
        let pass1_tail = 0.015_f64;
        let hop2_bm25_top = 14.5_f64;
        let hop2_bm25_low = 2.0_f64;
        let top_mapped = rescale_hop2_score(hop2_bm25_top, hop2_bm25_top, pass1_tail);
        let low_mapped = rescale_hop2_score(hop2_bm25_low, hop2_bm25_top, pass1_tail);
        assert!(
            top_mapped < pass1_rrf_dense_only,
            "Hop-2 top must never outrank single-list Pass-1 dense hits on raw prior alone"
        );
        assert!(top_mapped > pass1_tail * 0.85, "Hop-2 top must stay competitive near tail");
        assert!(low_mapped < top_mapped && low_mapped >= pass1_tail * 0.65);
    }

    #[test]
    fn multihop_skips_simple_covered_query_and_expands_bridge_and_uncovered_facets() {
        let simple = plan_multihop(
            "CloudOne renewal date",
            &["CloudOne Hosting renewal date is 2026-12-15"],
        );
        assert!(!simple.should_expand);

        let multi = plan_multihop(
            "Compare CloudOne renewal date with Northstar billing invoice",
            &["CloudOne Hosting renews 2026-12-15 managed by Alex Rivera"],
        );
        assert!(multi.should_expand);
        assert!(multi.multi_session_diversity);
        let rq = multi.residual_query.unwrap();
        assert!(rq.contains("northstar"), "residual should target uncovered facet: {rq}");
        assert!(
            multi.bridge_queries.iter().any(|b| b.contains("Alex Rivera")),
            "bridge should surface Alex Rivera: {:?}",
            multi.bridge_queries
        );
    }

    #[test]
    fn mmr_diversifies_across_sessions_instead_of_repeating_one_thread() {
        let items = vec![
            ("sess1", "pottery workshop ceramic clay studio portland", 1.0),
            ("sess1", "pottery workshop ceramic clay studio portland glazing", 0.96),
            ("sess2", "woodworking class furniture oak table workshop", 0.85),
            ("sess3", "watercolor painting landscape class workshop", 0.80),
        ];
        let picked = mmr_select_indices(&items, 3, 0.72, |x| x.1, |x| x.0, |x| x.2);
        let groups: Vec<&str> = picked.iter().map(|&i| items[i].0).collect();
        assert_eq!(groups[0], "sess1");
        assert!(
            groups.contains(&"sess2") && groups.contains(&"sess3"),
            "MMR should diversify across distinct sessions: {groups:?}"
        );
    }
}
