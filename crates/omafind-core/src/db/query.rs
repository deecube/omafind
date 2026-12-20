//! Stopword-free FTS5 query tokenization, LIKE escaping, and query-centered snippet extraction.

/// Single source of truth for common English stopwords, un-apostrophized contractions,
/// query verbs, and channel/file nouns shared across FTS5 tokenization (`query.rs`),
/// `EntityIndex` linking (`entity_index.rs`), and intent extraction (`search.rs`).
pub const COMMON_ENGLISH_STOPWORDS: &[&str] = &[
    "a", "an", "the", "do", "does", "did", "have", "has", "had", "are", "is", "was", "were",
    "be", "been", "being", "there", "here", "any", "some", "and", "or", "but", "not", "no", "so",
    "if", "in", "on", "at", "to", "of", "by", "as", "up", "it", "its", "we", "he", "she", "us",
    "they", "them", "him", "her", "his", "out", "off", "over", "under", "for", "with", "from",
    "about", "into", "onto", "between", "then", "than", "just", "also", "only", "very", "much",
    "more", "most", "recent", "latest", "last", "newest", "new", "my", "me", "your", "our",
    "their", "i", "find", "finding", "show", "list", "search", "check", "checking", "get", "pull",
    "give", "look", "looking", "need", "want", "read", "open", "what", "which", "when", "where",
    "who", "how", "why", "whats", "whos", "wheres", "whens", "hows", "thats", "theres", "heres",
    "dont", "doesnt", "didnt", "cant", "wont", "isnt", "arent", "wasnt", "werent", "shouldnt",
    "couldnt", "wouldnt", "ive", "youre", "theyre", "will", "should", "may", "might", "must",
    "email", "emails", "mail", "inbox", "sent", "message", "messages", "whatsapp", "wa", "chat",
    "chats", "file", "files", "document", "documents", "doc", "docs", "note", "notes", "please",
    "pls", "hey", "hi", "hello", "tell", "telling", "can", "you", "could", "would", "this",
    "that", "these", "those", "all", "everything", "anything", "compare", "vs", "versus",
    "difference", "discrepancy", "machine", "laptop", "computer", "local", "device", "system",
    "disk", "drive", "folder", "directory", "draft", "drafts", "reply", "respond", "response",
    "write", "compose", "send", "say", "saying", "state", "stating", "ask", "asking",
    "summarize", "summary", "explain", "analyze", "review", "help", "make", "create", "update",
    "updates", "follow", "followup", "forward", "verify", "verifying", "verified", "online",
    "web", "internet", "google", "current", "currently", "details", "detail", "info",
    "information", "regarding", "related", "mentioning", "mentioned", "cross", "against",
    "based", "using",
];

/// Returns `true` if `tok` (expected lowercase) is a common English filler/query stopword.
pub fn is_common_english_stopword(tok: &str) -> bool {
    COMMON_ENGLISH_STOPWORDS.contains(&tok)
}

/// Strips quoted user-supplied payload text ONLY when introduced by a reply/compose/send verb
/// (e.g. `saying "xyz"`, `reply "sounds good"`), so literal search phrases like
/// `find "API key" email` remain intact for FTS5 retrieval.
fn strip_quoted_payloads(raw: &str) -> String {
    const PAYLOAD_INTRO_WORDS: &[&str] = &[
        "saying",
        "say",
        "writing",
        "write",
        "stating",
        "state",
        "text",
        "texting",
        "reply",
        "replying",
        "respond",
        "responding",
        "message",
        "messaging",
        "ask",
        "asking",
        "tell",
        "telling",
        "send",
        "sending",
        "with",
        "body",
    ];
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < chars.len() {
        let closing = match chars[i] {
            '"' => Some('"'),
            '\u{201c}' => Some('\u{201d}'),
            _ => None,
        };
        if let Some(close_ch) = closing {
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == close_ch) {
                let prev_word: String = out
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_alphabetic())
                    .to_ascii_lowercase();
                if PAYLOAD_INTRO_WORDS.contains(&prev_word.as_str()) {
                    i = i + 1 + rel_end + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    if out.trim().is_empty() {
        raw.to_string()
    } else {
        out
    }
}

/// Extract meaningful non-stopword search terms from natural-language user queries.
pub fn extract_search_terms(raw_query: &str) -> Vec<String> {
    let cleaned = strip_quoted_payloads(raw_query);
    let mut terms = Vec::new();
    for raw in cleaned
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::trim)
        .filter(|t| t.len() >= 2)
    {
        let lower = raw.to_ascii_lowercase();
        if is_common_english_stopword(&lower) {
            continue;
        }
        if !terms.contains(&lower) {
            terms.push(lower);
            if terms.len() >= 16 {
                break;
            }
        }
    }
    terms
}

/// Extract high-signal entity/proper-noun/acronym/identifier terms from a query
/// (e.g. `AURORA`, `AcmeCare`, `Sarah`, `Pharmacology`, `2025_filing`) so multi-clause
/// natural-language questions anchor local search on the named target first.
pub fn extract_priority_terms(raw_query: &str) -> Vec<String> {
    let cleaned = strip_quoted_payloads(raw_query);
    let mut out = Vec::new();
    for (idx, raw) in cleaned
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.' && c != '-')
        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|t| t.len() >= 2)
        .enumerate()
    {
        let lower = raw.to_ascii_lowercase();
        if is_common_english_stopword(&lower) {
            continue;
        }
        let has_alpha = raw.chars().any(|c| c.is_alphabetic());
        let is_all_caps = has_alpha
            && raw
                .chars()
                .filter(|c| c.is_alphabetic())
                .all(|c| c.is_uppercase());
        let is_mid_sentence_proper =
            idx > 0 && raw.chars().next().is_some_and(|c| c.is_uppercase());
        let is_code_or_filename = raw.contains('_')
            || raw.contains('.')
            || (has_alpha && raw.chars().any(|c| c.is_ascii_digit()));

        if is_all_caps || is_mid_sentence_proper || is_code_or_filename {
            for sub in raw
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|s| s.len() >= 2)
            {
                let sl = sub.to_ascii_lowercase();
                if !is_common_english_stopword(&sl)
                    && !matches!(sl.as_str(), "md" | "pdf" | "txt" | "csv" | "json" | "rs" | "ts")
                    && !out.contains(&sl)
                {
                    out.push(sl);
                    if out.len() >= 4 {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Converts a slice of extracted search terms into exact whole-word FTS5 tokens (Tier 2 — zero wildcards).
pub(crate) fn build_fts_match_for_terms_exact(terms: &[String], use_or: bool) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let slice = if use_or {
        terms
    } else {
        &terms[..terms.len().min(8)]
    };
    let formatted: Vec<String> = slice
        .iter()
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    let joiner = if use_or { " OR " } else { " AND " };
    Some(formatted.join(joiner))
}

/// Converts arbitrary user search text into exact whole-word FTS5 tokens (Tier 2 — zero wildcards).
pub(crate) fn build_fts_match_exact(raw_query: &str, use_or: bool) -> Option<String> {
    let terms = extract_search_terms(raw_query);
    build_fts_match_for_terms_exact(&terms, use_or)
}

/// Converts a slice of extracted search terms into safe FTS5 tokens with prefix
/// matching (`"term"*`) for tokens >= 4 chars (3-letter tokens like `"tea"` stay exact
/// so they never explode into unrelated words like `"teamed"`, `"teaching"`, or `"tearing"`).
pub(crate) fn build_fts_match_for_terms(terms: &[String], use_or: bool) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let slice = if use_or {
        terms
    } else {
        &terms[..terms.len().min(8)]
    };
    let formatted: Vec<String> = slice
        .iter()
        .map(|t| {
            let escaped = t.replace('"', "");
            if escaped.chars().count() >= 4 {
                format!("\"{escaped}\"*")
            } else {
                format!("\"{escaped}\"")
            }
        })
        .collect();
    let joiner = if use_or { " OR " } else { " AND " };
    Some(formatted.join(joiner))
}

/// Converts arbitrary user search text into safe stopword-free FTS5 tokens with prefix
/// matching (`"term"*`) for tokens >= 3 chars so names/partials match reliably.
pub(crate) fn build_fts_match(raw_query: &str, use_or: bool) -> Option<String> {
    let terms = extract_search_terms(raw_query);
    build_fts_match_for_terms(&terms, use_or)
}

/// Escapes `\`, `%`, and `_` for SQL `LIKE ... ESCAPE '\'` clauses.
pub(crate) fn escape_like(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

pub(crate) fn center_snippet(text: &str, terms: &[String], max_chars: usize) -> String {
    let clean = text.trim();
    if clean.chars().count() <= max_chars || terms.is_empty() {
        return trim_snippet(clean, max_chars);
    }
    let lower = clean.to_ascii_lowercase();
    let best_byte = terms.iter().filter_map(|t| lower.find(t.as_str())).min();
    let Some(byte_pos) = best_byte else {
        return trim_snippet(clean, max_chars);
    };
    let match_char = clean[..byte_pos].chars().count();
    let total_chars = clean.chars().count();
    let lead = (max_chars / 3).min(match_char);
    let start_char = match_char.saturating_sub(lead);
    let end_char = (start_char + max_chars).min(total_chars);
    let slice: String = clean
        .chars()
        .skip(start_char)
        .take(end_char - start_char)
        .collect();
    match (start_char > 0, end_char < total_chars) {
        (true, true) => format!("...{}...", slice.trim()),
        (true, false) => format!("...{}", slice.trim()),
        (false, true) => format!("{}...", slice.trim()),
        (false, false) => slice.trim().to_string(),
    }
}

pub(crate) fn trim_snippet(text: &str, max_chars: usize) -> String {
    let clean = text.trim();
    if clean.chars().count() <= max_chars {
        return clean.to_string();
    }
    let truncated: String = clean.chars().take(max_chars).collect();
    format!("{truncated}...")
}

/// Counts how many distinct extracted search terms appear case-insensitively across `fields`.
pub(crate) fn count_matched_terms(fields: &[&str], terms: &[String]) -> usize {
    let combined = fields.join(" ").to_ascii_lowercase();
    terms
        .iter()
        .filter(|t| combined.contains(t.as_str()))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopwords_strip_common_fillers_and_device_words() {
        assert_eq!(
            extract_search_terms("can you find the lattice paper on my machine?"),
            vec!["lattice", "paper"]
        );
        assert_eq!(
            extract_search_terms("who was the first president of united states?"),
            vec!["first", "president", "united", "states"]
        );
        assert_eq!(
            extract_search_terms(
                "can you find me the latest email from AURORA and a draft a reply saying \"xyz\""
            ),
            vec!["aurora"]
        );
        assert_eq!(
            extract_priority_terms(
                "Check my latest AURORA email and verify the current patient assistance program contact or eligibility details online"
            ),
            vec!["aurora"]
        );
        assert_eq!(
            extract_search_terms(
                "Check my latest AURORA email and verify the current patient assistance program contact or eligibility details online"
            ),
            vec!["aurora", "patient", "assistance", "program", "contact", "eligibility"]
        );
        // Short 3-letter words like `"tea"` must stay exact (no `"tea"*` explosion into `"teamed"`/`"teaching"`).
        assert_eq!(
            build_fts_match("tea group", false).as_deref(),
            Some("\"tea\" AND \"group\"*")
        );
    }
}
