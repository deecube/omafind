//! Index-Grounded Entity Dictionary & N-Gram Linker (`<1ms` per query).
//!
//! Instead of guessing where entity names begin/end using brittle English grammar heuristics
//! (`from <X>`, `is_generic_entity_skip`), this module builds a lightweight in-memory dictionary
//! directly from the actual indexed vocabulary:
//! - WhatsApp chats & group names (`"The Tea Group"`, `"alexrivera99"`)
//! - Unified cross-channel Contacts & `[contacts.aliases]` (`"Alex Rivera"`, `"father"`)
//! - Indexed workspace project roots & top-level subdirectories (`"demo-app"`, `"epistemic-os"`)
//!
//! Queries are linked via longest-match exact n-gram lookup (`O(1)` hash lookups over 4..=1 word
//! windows), falling back to bounded Damerau-Levenshtein fuzzy matching only when exact lookup misses.

use super::contacts::{levenshtein_bounded, ContactSummary};
use super::query::is_common_english_stopword;
use super::IndexDb;
use crate::paths::expand_home;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Any single word appearing across at least this many distinct contacts/chats in the user's
/// own index (e.g. `"bank"`, `"services"`, `"india"`, `"clinic"`, `"payments"`) is treated as
/// a generic low-IDF vocabulary word rather than a unique person/organization identifier.
const HIGH_DF_SUPPRESS_THRESHOLD: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKind {
    WhatsAppChat,
    Contact,
    ProjectRoot,
}

#[derive(Debug, Clone)]
pub struct LinkedEntity {
    pub kind: EntityKind,
    pub canonical_name: String,
    pub matched_phrase: String,
    pub raw_senders: Vec<String>,
    pub path_prefix: Option<String>,
    pub confidence: f64,
    pub token_len: usize,
    pub last_seen: i64,
}

#[derive(Debug, Clone)]
struct DictEntry {
    kind: EntityKind,
    canonical_name: String,
    normalized_keys: Vec<String>,
    compact_keys: Vec<String>,
    raw_senders: Vec<String>,
    path_prefix: Option<String>,
    last_seen: i64,
}

/// Cached in-memory entity dictionary built from SQLite contacts + configured workspace roots.
#[derive(Debug, Clone, Default)]
pub struct EntityIndex {
    entries: Vec<DictEntry>,
    exact_map: HashMap<String, Vec<usize>>,
    compact_map: HashMap<String, Vec<usize>>,
    /// Per-token document frequency across distinct `Contact`/`WhatsAppChat` entries.
    token_df: HashMap<String, usize>,
}

/// Entity-linking-only generic nouns not stripped from FTS5 search (`query.rs`), so single words
/// like `"contact"`, `"design"`, or `"agent"` still work in document search while never linking
/// as standalone person/organization names.
const ENTITY_ONLY_STOPWORDS: &[&str] = &[
    "old", "older", "previous", "earlier", "first", "group", "groups", "team", "teams", "pdf",
    "paper", "papers", "project", "projects", "desktop", "downloads", "home", "today", "yesterday",
    "week", "month", "year", "contact", "contacts", "phone", "number", "numbers", "address",
    "addresses", "website", "link", "links", "patient", "assistance", "eligibility", "official",
    "program", "status", "question", "answer", "work", "personal", "core", "architecture",
    "architectural", "principles", "principle", "code", "app", "test", "design", "designs",
    "school", "academy", "studio", "loop", "agent", "agents", "agentic", "model", "models",
    "system", "systems", "error", "errors", "recovery", "pattern", "patterns", "practice",
    "practices", "standard", "compare", "check", "latest", "recent", "best", "guide", "guides",
    "report", "reports", "review", "reviews", "update", "updates", "alert", "alerts", "order",
    "orders", "daily", "weekly", "monthly", "digest", "edition", "newsletter", "newsletters",
    "news", "media", "press", "blog", "journal", "magazine", "insights", "research", "product",
    "products", "service", "services", "support", "help", "care", "sales", "marketing", "growth",
    "community", "events", "event", "offers", "offer", "deals", "deal", "promo", "store", "shop",
    "billing", "payment", "payments", "invoice", "invoices", "receipt", "receipts", "statement",
    "statements", "account", "accounts", "finance", "legal", "privacy", "security", "careers",
    "jobs", "editorial", "editors", "founders", "partner", "partners", "feedback", "hello",
    "rust", "tokio", "python", "linux", "server", "client", "cloud", "local", "data", "file",
    "files", "document", "documents", "plan", "task", "tasks", "build", "release", "issue",
    "issues", "branch", "commit", "feature", "draft", "drafts", "reply", "inbox", "mail", "email",
    "message", "messages", "thread", "chat", "chats", "note", "notes", "summary", "search",
    "query",
];

/// Generic email local-parts (`design@canva.com`, `editorial@foo.com`, `noreply@...`) that identify
/// a role/department rather than an individual person and must never become standalone `exact_map`
/// contact aliases.
fn is_generic_email_local_part(lp: &str) -> bool {
    let low = lp.trim().to_ascii_lowercase();
    if low.len() < 4 || is_single_token_stop(&low) {
        return true;
    }
    matches!(
        low.as_str(),
        "noreply"
            | "no-reply"
            | "donotreply"
            | "do-not-reply"
            | "no_reply"
            | "mailer"
            | "mailer-daemon"
            | "postmaster"
            | "webmaster"
            | "bounce"
            | "bounces"
            | "info"
            | "admin"
            | "notifications"
            | "notification"
            | "notify"
            | "customercare"
            | "customerservice"
            | "customer-service"
            | "communications"
            | "enquiries"
            | "enquiry"
            | "membership"
            | "members"
            | "subscriptions"
            | "subscribe"
            | "unsubscribe"
            | "newsroom"
            | "morning"
            | "desk"
            | "hi"
            | "hey"
            | "bookings"
            | "booking"
            | "tickets"
            | "delivery"
            | "shipping"
            | "returns"
            | "rewards"
            | "travel"
            | "concierge"
    )
}

fn normalize_words(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.')
        .map(|t| t.trim_matches('.').to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

fn compact_alnum(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_single_token_stop(tok: &str) -> bool {
    tok.len() < 3 || is_common_english_stopword(tok) || ENTITY_ONLY_STOPWORDS.contains(&tok)
}

fn register_key(map: &mut HashMap<String, Vec<usize>>, key: String, idx: usize) {
    if key.is_empty() {
        return;
    }
    let list = map.entry(key).or_default();
    if !list.contains(&idx) {
        list.push(idx);
    }
}

impl EntityIndex {
    /// Builds an in-memory `EntityIndex` from the SQLite contact graph + workspace project folders.
    pub fn build(
        db: &IndexDb,
        config_aliases: &HashMap<String, Vec<String>>,
        root_paths: &[String],
    ) -> Result<Self, String> {
        let contacts = db.resolve_contacts("", config_aliases, 5000)?;
        Ok(Self::from_contacts_and_roots(&contacts, root_paths))
    }

    pub fn from_contacts_and_roots(contacts: &[ContactSummary], root_paths: &[String]) -> Self {
        let mut index = Self::default();

        for c in contacts {
            let is_wa_only_group = c.channels.len() == 1
                && c.channels[0] == "whatsapp"
                && c.emails.is_empty();
            let kind = if is_wa_only_group {
                EntityKind::WhatsAppChat
            } else {
                EntityKind::Contact
            };

            let mut norm_keys: Vec<String> = Vec::new();
            let mut comp_keys: Vec<String> = Vec::new();

            let mut add_phrase = |raw: &str| {
                let words = normalize_words(raw);
                if words.is_empty() {
                    return;
                }
                if words.len() == 1 && is_single_token_stop(&words[0]) {
                    return;
                }
                let joined = words.join(" ");
                if !norm_keys.contains(&joined) {
                    norm_keys.push(joined.clone());
                }
                // Also register article-stripped variant (`"the tea group"` -> `"tea group"`).
                if words.len() >= 2 && matches!(words[0].as_str(), "the" | "a" | "an") {
                    let stripped = words[1..].join(" ");
                    if !(words.len() == 2 && is_single_token_stop(&words[1]))
                        && !norm_keys.contains(&stripped)
                    {
                        norm_keys.push(stripped);
                    }
                }
                let comp = compact_alnum(raw);
                if comp.len() >= 4 && !is_single_token_stop(&comp) && !comp_keys.contains(&comp) {
                    comp_keys.push(comp);
                }
            };

            let display_word_count = normalize_words(&c.display_name).len();
            add_phrase(&c.display_name);
            for h in &c.handles {
                add_phrase(h);
            }
            for e in &c.emails {
                add_phrase(e);
                if let Some((lp, _)) = e.split_once('@') {
                    // Skip generic role/department local-parts (`design@canva.com`, `info@...`,
                    // `editorial@...`). For multi-word org/brand senders (e.g. `Canva Design School`),
                    // only register a single-word local-part if it carries personal handle markers
                    // (`.`, `_`, digits) or matches the first word of the display name.
                    let lp_low = lp.trim().to_ascii_lowercase();
                    let has_handle_shape = lp_low.contains('.')
                        || lp_low.contains('_')
                        || lp_low.chars().any(|ch| ch.is_ascii_digit());
                    let matches_first_name = normalize_words(&c.display_name)
                        .first()
                        .is_some_and(|w| w == &lp_low);
                    if !is_generic_email_local_part(&lp_low)
                        && (display_word_count <= 1 || has_handle_shape || matches_first_name)
                    {
                        add_phrase(lp);
                    }
                }
            }
            for a in &c.aliases {
                add_phrase(a);
            }

            if norm_keys.is_empty() && comp_keys.is_empty() {
                continue;
            }

            let idx = index.entries.len();
            let mut entry_tokens: HashSet<String> = HashSet::new();
            for k in &norm_keys {
                register_key(&mut index.exact_map, k.clone(), idx);
                for tok in k.split_whitespace() {
                    if tok.len() >= 3 {
                        entry_tokens.insert(tok.to_string());
                    }
                }
            }
            for tok in entry_tokens {
                *index.token_df.entry(tok).or_insert(0) += 1;
            }
            for k in &comp_keys {
                register_key(&mut index.compact_map, k.clone(), idx);
            }
            index.entries.push(DictEntry {
                kind,
                canonical_name: c.display_name.clone(),
                normalized_keys: norm_keys,
                compact_keys: comp_keys,
                raw_senders: c.raw_senders.clone(),
                path_prefix: None,
                last_seen: c.last_seen,
            });
        }

        // Index workspace root folders & 1-level project subdirectories (e.g. `~/Projects/demo-app`).
        let mut seen_paths: HashSet<String> = HashSet::new();
        for raw_root in root_paths {
            let expanded = expand_home(raw_root);
            let canon = std::fs::canonicalize(&expanded).unwrap_or(expanded);
            index.register_project_dir(&canon, &mut seen_paths, false);
            if let Ok(rd) = std::fs::read_dir(&canon) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        let name = entry.file_name();
                        let s = name.to_string_lossy();
                        if !s.starts_with('.') {
                            index.register_project_dir(&p, &mut seen_paths, true);
                        }
                    }
                }
            }
        }

        index
    }

    /// Returns the number of distinct indexed contacts/chats containing `tok`.
    pub fn contact_df(&self, tok: &str) -> usize {
        self.token_df.get(tok).copied().unwrap_or(0)
    }

    fn is_high_df_generic(&self, tok: &str) -> bool {
        self.contact_df(tok) >= HIGH_DF_SUPPRESS_THRESHOLD
    }

    /// Smooth IDF specificity bonus: rare unique tokens (`df == 1` -> `+1.15`) strictly outrank
    /// common multi-sender tokens (`df == 2` -> `+0.73`, `df == 3` -> `+0.58`).
    fn idf_bonus(&self, tok: &str) -> f64 {
        let df = self.contact_df(tok).max(1) as f64;
        0.8 / (1.0 + df).ln()
    }

    /// Returns `true` when `lower_tok` is registered directly as an exact single-word contact,
    /// alias, or WhatsApp chat name (e.g. `"father"`, `"alexrivera99"`), excluding project roots.
    pub fn is_exact_single_word_contact(&self, lower_tok: &str) -> bool {
        self.exact_map.get(lower_tok).is_some_and(|ids| {
            ids.iter().any(|&id| {
                matches!(
                    self.entries[id].kind,
                    EntityKind::Contact | EntityKind::WhatsAppChat
                )
            })
        })
    }

    /// Returns a lowercase token blocklist of indexed personal contact & WhatsApp names/handles
    /// (excluding contacts belonging to `allowed_org_domain` and high-DF generic words).
    pub fn personal_pii_tokens(&self, allowed_org_domain: Option<&str>) -> HashSet<String> {
        let mut pii = HashSet::new();
        let org_dom = allowed_org_domain
            .map(|d| d.trim().to_ascii_lowercase())
            .filter(|d| !d.is_empty());
        for entry in &self.entries {
            if !matches!(entry.kind, EntityKind::Contact | EntityKind::WhatsAppChat) {
                continue;
            }
            if let Some(ref dom) = org_dom {
                let is_this_org = entry.raw_senders.iter().any(|s| {
                    let sl = s.to_ascii_lowercase();
                    sl.contains(&format!("@{dom}"))
                });
                if is_this_org {
                    continue;
                }
            }
            for w in entry.canonical_name.split(|c: char| !c.is_alphanumeric()) {
                let lw = w.to_ascii_lowercase();
                if lw.len() >= 3 && !is_single_token_stop(&lw) && !self.is_high_df_generic(&lw) {
                    pii.insert(lw);
                }
            }
            for k in &entry.normalized_keys {
                for w in k.split_whitespace() {
                    if w.len() >= 3 && !is_single_token_stop(w) && !self.is_high_df_generic(w) {
                        pii.insert(w.to_string());
                    }
                }
            }
            for ck in &entry.compact_keys {
                if ck.len() >= 4 && !self.is_high_df_generic(ck) {
                    pii.insert(ck.clone());
                }
            }
        }
        pii
    }

    fn register_project_dir(
        &mut self,
        dir: &Path,
        seen: &mut HashSet<String>,
        allow_single_word: bool,
    ) {
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        let path_str = dir.to_string_lossy().into_owned();
        if !seen.insert(path_str.clone()) {
            return;
        }
        let words = normalize_words(name);
        if words.is_empty() {
            return;
        }
        if words.len() == 1 && (!allow_single_word || is_single_token_stop(&words[0])) {
            return;
        }
        let mut norm_keys = Vec::new();
        let lower_raw = name.trim().to_ascii_lowercase();
        if !lower_raw.is_empty() && !is_single_token_stop(&lower_raw) {
            norm_keys.push(lower_raw);
        }
        let joined = words.join(" ");
        if !norm_keys.contains(&joined) && !(words.len() == 1 && is_single_token_stop(&words[0])) {
            norm_keys.push(joined);
        }
        let comp = compact_alnum(name);
        let mut comp_keys = Vec::new();
        if comp.len() >= 4 && !is_single_token_stop(&comp) {
            comp_keys.push(comp);
        }
        if norm_keys.is_empty() && comp_keys.is_empty() {
            return;
        }
        let idx = self.entries.len();
        for k in &norm_keys {
            register_key(&mut self.exact_map, k.clone(), idx);
        }
        for k in &comp_keys {
            register_key(&mut self.compact_map, k.clone(), idx);
        }
        self.entries.push(DictEntry {
            kind: EntityKind::ProjectRoot,
            canonical_name: name.to_string(),
            normalized_keys: norm_keys,
            compact_keys: comp_keys,
            raw_senders: Vec::new(),
            path_prefix: Some(path_str),
            last_seen: 0,
        });
    }

    /// Scans the query's n-grams (`n = 4..=1`) against the live Entity Dictionary.
    /// Returns linked entities sorted by longest exact match -> confidence -> recency.
    pub fn link_query(&self, query: &str) -> Vec<LinkedEntity> {
        let words = normalize_words(query);
        if words.is_empty() {
            return Vec::new();
        }
        let mut used_positions = vec![false; words.len()];
        let mut linked: Vec<LinkedEntity> = Vec::new();

        // Pass 1: Longest-first exact n-gram & compact match (`n = 4, 3, 2, 1`).
        for n in (1..=4.min(words.len())).rev() {
            for start in 0..=words.len() - n {
                if used_positions[start..start + n].iter().any(|&u| u) {
                    continue;
                }
                let slice = &words[start..start + n];
                if n == 1 && is_single_token_stop(&slice[0]) {
                    continue;
                }
                // Skip n-grams made entirely of stopwords.
                if slice.iter().all(|w| is_single_token_stop(w)) {
                    continue;
                }
                let phrase = slice.join(" ");
                let comp = slice.concat();

                let mut matched_ids: Vec<(usize, f64)> = Vec::new();
                if let Some(ids) = self.exact_map.get(&phrase) {
                    let base = if n == 1 {
                        if self.is_high_df_generic(&slice[0]) {
                            8.8
                        } else {
                            10.0 + self.idf_bonus(&slice[0])
                        }
                    } else {
                        10.0
                    };
                    for &id in ids {
                        matched_ids.push((id, base));
                    }
                }
                if matched_ids.is_empty() && comp.len() >= 5 {
                    if let Some(ids) = self.compact_map.get(&comp) {
                        for &id in ids {
                            matched_ids.push((id, 9.5));
                        }
                    }
                }
                // Prefix match on single distinctive handle/name token (`len >= 5`, e.g., `"alexrivera"` -> `"alexrivera99"`).
                if matched_ids.is_empty() && n >= 2 && comp.len() >= 6 {
                    for (id, entry) in self.entries.iter().enumerate() {
                        if entry.compact_keys.iter().any(|k| k.starts_with(&comp)) {
                            matched_ids.push((id, 9.0));
                        }
                    }
                }

                if !matched_ids.is_empty() {
                    for u in &mut used_positions[start..start + n] {
                        *u = true;
                    }
                    for (id, conf) in matched_ids {
                        let e = &self.entries[id];
                        linked.push(LinkedEntity {
                            kind: e.kind,
                            canonical_name: e.canonical_name.clone(),
                            matched_phrase: phrase.clone(),
                            raw_senders: e.raw_senders.clone(),
                            path_prefix: e.path_prefix.clone(),
                            confidence: conf,
                            token_len: n,
                            last_seen: e.last_seen,
                        });
                    }
                }
            }
        }

        // Pass 2: First-name / partial-word contact hit OR bounded Damerau-Levenshtein fuzzy match
        // ONLY when Pass 1 found zero exact/compact entities.
        if linked.is_empty() {
            // 2a: Exact first-word match on multi-word contacts (e.g. `"anything new from alex?"` -> `"Alex Rivera"`).
            // Only match the leading token (first name / primary brand), never arbitrary middle/suffix
            // nouns (e.g. `"design"` or `"school"` inside `"Canva Design School"`).
            // High-DF generic vocabulary tokens appearing across >= 4 distinct senders (e.g. `"bank"`,
            // `"services"`, `"india"`) are automatically suppressed via Contact-DF without hardcoding.
            for w in &words {
                if w.len() < 4 || is_single_token_stop(w) || self.is_high_df_generic(w) {
                    continue;
                }
                let conf = 8.0 + self.idf_bonus(w);
                for entry in &self.entries {
                    if entry.kind == EntityKind::ProjectRoot {
                        continue;
                    }
                    let word_hit = entry
                        .normalized_keys
                        .iter()
                        .any(|k| k.split_whitespace().next().is_some_and(|kw| kw == w.as_str()));
                    if word_hit {
                        linked.push(LinkedEntity {
                            kind: entry.kind,
                            canonical_name: entry.canonical_name.clone(),
                            matched_phrase: w.clone(),
                            raw_senders: entry.raw_senders.clone(),
                            path_prefix: entry.path_prefix.clone(),
                            confidence: conf,
                            token_len: 1,
                            last_seen: entry.last_seen,
                        });
                    }
                }
            }
        }

        // 2b: Typo-tolerant Damerau-Levenshtein fallback on 2-word spans (even if a weak 1-word
        // surname matched in Pass 1, e.g., `"alxe rivera"` -> `"Alex Rivera"` beats lone `"dey"`!)
        // and 1-word spans only when nothing matched yet.
        let has_multiword = linked.iter().any(|e| e.token_len >= 2);
        let fuzzy_sizes: &[usize] = if !has_multiword && !linked.is_empty() {
            &[2]
        } else if linked.is_empty() {
            &[2, 1]
        } else {
            &[]
        };
        for &n in fuzzy_sizes {
            if words.len() < n {
                continue;
            }
            let mut found_this_n = false;
            for start in 0..=words.len() - n {
                let slice = &words[start..start + n];
                if slice.iter().any(|w| is_single_token_stop(w)) {
                    continue;
                }
                if n == 1 && self.is_high_df_generic(&slice[0]) {
                    continue;
                }
                let comp = slice.concat();
                if comp.len() < 5 {
                    continue;
                }
                let max_d = if comp.len() >= 7 { 2 } else { 1 };
                for entry in &self.entries {
                    let mut best_d: Option<usize> = None;
                    for ck in &entry.compact_keys {
                        if let Some(d) = levenshtein_bounded(&comp, ck, max_d) {
                            best_d = Some(best_d.map_or(d, |cur| cur.min(d)));
                        }
                    }
                    if let Some(d) = best_d {
                        found_this_n = true;
                        linked.push(LinkedEntity {
                            kind: entry.kind,
                            canonical_name: entry.canonical_name.clone(),
                            matched_phrase: slice.join(" "),
                            raw_senders: entry.raw_senders.clone(),
                            path_prefix: entry.path_prefix.clone(),
                            confidence: 7.8 - (d as f64) * 0.8,
                            token_len: n,
                            last_seen: entry.last_seen,
                        });
                    }
                }
            }
            if found_this_n {
                break;
            }
        }

        // Deduplicate by `(kind, canonical_name)` keeping highest confidence & longest span.
        linked.sort_by(|a, b| {
            b.token_len
                .cmp(&a.token_len)
                .then_with(|| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.last_seen.cmp(&a.last_seen))
        });
        let mut seen_canon: HashSet<String> = HashSet::new();
        linked.retain(|e| {
            let key = format!("{:?}:{}", e.kind, e.canonical_name.to_ascii_lowercase());
            seen_canon.insert(key)
        });
        linked
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::MessageInput;
    use crate::policy::Sensitivity;

    #[test]
    fn links_entities_across_arbitrary_english_phrasings_without_regex() {
        let dir = tempfile::tempdir().unwrap();
        let proj = dir.path().join("demo-app");
        std::fs::create_dir_all(&proj).unwrap();
        let db_path = dir.path().join("entity.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "wa_tea".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "t_tea".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 3000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "I'll give it a listen".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_alex".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_alex_em".into(),
                sender: "Alex Rivera <alexrivera99@example.com>".into(),
                recipients: vec![],
                subject: "Hospital bill".into(),
                sent_at: 2000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Attached invoice".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa_alex".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "alexrivera99 (100000000000001)".into(),
                thread_id: "t_alex_wa".into(),
                sender: "alexrivera99".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 2500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Reached safely".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_spam".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_spam".into(),
                sender: "Prep Teaching Exams <teaching@group-prep.example>".into(),
                recipients: vec![],
                subject: "Teaching exams".into(),
                sent_at: 2600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Career in teaching".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let mut aliases = HashMap::new();
        aliases.insert("father".into(), vec!["Alex Rivera".into()]);
        let roots = vec![dir.path().to_string_lossy().into_owned()];
        let idx = EntityIndex::build(&db, &aliases, &roots).unwrap();

        // Any phrasing for The Tea Group links directly without touching `"from"` or `"the"`!
        for q in [
            "can you find the latest message from the tea group?",
            "tea group latest?",
            "what did the tea group say yesterday?",
            "anything new in tea group",
        ] {
            let hits = idx.link_query(q);
            assert_eq!(hits.len(), 1, "query failed: {q} -> {hits:?}");
            assert_eq!(hits[0].canonical_name, "The Tea Group");
            assert_eq!(hits[0].kind, EntityKind::WhatsAppChat);
        }

        // First name, full name, typo, and alias all link to unified Alex Rivera!
        for q in [
            "anything new from alex?",
            "can you find the latest message from alex rivera",
            "alxe rivera latest",
            "latest whatsapp from father",
        ] {
            let hits = idx.link_query(q);
            assert!(!hits.is_empty(), "query failed: {q}");
            assert_eq!(hits[0].canonical_name, "Alex Rivera", "query: {q}");
            assert!(hits[0].raw_senders.len() >= 2);
        }

        // Project root linking (`demo-app`)
        let proj_hits = idx.link_query("What are the core architectural principles of demo-app?");
        assert_eq!(proj_hits.len(), 1);
        assert_eq!(proj_hits[0].kind, EntityKind::ProjectRoot);
        assert_eq!(proj_hits[0].canonical_name, "demo-app");
    }

    #[test]
    fn contact_df_automatically_suppresses_generic_multi_sender_words_and_ranks_rare_entities_first() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("df_test.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        // 4 distinct senders share the generic word "Ventures" (NOT in any hardcoded stopword list),
        // while "Kiran" appears on only 1 sender (df == 1).
        db.upsert_messages_batch(&[
            MessageInput {
                id: "m1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t1".into(),
                sender: "Alpha Ventures <alpha@ventures1.example>".into(),
                recipients: vec![],
                subject: "Newsletter".into(),
                sent_at: 5000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Update".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "m2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t2".into(),
                sender: "Beta Ventures <beta@ventures2.example>".into(),
                recipients: vec![],
                subject: "Promo".into(),
                sent_at: 5100,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Promo".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "m3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t3".into(),
                sender: "Gamma Ventures <gamma@ventures3.example>".into(),
                recipients: vec![],
                subject: "Alert".into(),
                sent_at: 5200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Alert".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "m4".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t4".into(),
                sender: "Delta Ventures <delta@ventures4.example>".into(),
                recipients: vec![],
                subject: "Loan offer".into(),
                sent_at: 9999,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Offer".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "m5".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t5".into(),
                sender: "kiran papv3 <kiranpapv3@organon.example>".into(),
                recipients: vec![],
                subject: "Prescription".into(),
                sent_at: 4000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Eligibility approved".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let idx = EntityIndex::build(&db, &HashMap::new(), &[]).unwrap();
        assert_eq!(idx.contact_df("ventures"), 4);
        assert_eq!(idx.contact_df("kiran"), 1);

        // Even though Delta Ventures is much newer (sent_at=9999) and "ventures" is not hardcoded,
        // Contact-DF suppresses "ventures" so ONLY kiran papv3 links!
        let hits = idx.link_query("Whats the latest email from KIRAN about ventures?");
        assert_eq!(hits.len(), 1, "expected only kiran, got {hits:?}");
        assert_eq!(hits[0].canonical_name, "kiran papv3");

        // And "ventures" is excluded from personal PII tokens because it is a high-DF generic word.
        let pii = idx.personal_pii_tokens(None);
        assert!(!pii.contains("ventures"));
        assert!(pii.contains("kiran"));
    }

    #[test]
    fn generic_newsletter_role_email_never_links_common_nouns_like_design() {
        let contacts = vec![ContactSummary {
            display_name: "Canva Design School".into(),
            channels: vec!["email".into()],
            emails: vec!["design@canva.com".into()],
            handles: vec![],
            aliases: vec![],
            raw_senders: vec!["Canva Design School <design@canva.com>".into()],
            message_count: 5,
            last_seen: 1_790_000_000,
            match_score: 0.0,
        }];
        let idx = EntityIndex::from_contacts_and_roots(&contacts, &[]);
        let hits = idx.link_query(
            "compare the design of omafind's agent loop with standard ReAct error recovery",
        );
        assert!(
            hits.is_empty(),
            "generic word 'design' must never link to Canva Design School, got {hits:?}"
        );
        let pii = idx.personal_pii_tokens(None);
        assert!(!pii.contains("design"));
        assert!(!pii.contains("school"));
        assert!(pii.contains("canva"));

        // Explicit full-name mention still links cleanly.
        let explicit = idx.link_query("latest email from Canva Design School");
        assert_eq!(explicit.len(), 1);
        assert_eq!(explicit[0].canonical_name, "Canva Design School");
    }
}
