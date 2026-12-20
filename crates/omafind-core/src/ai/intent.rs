//! Query intent classification, privacy routing, zero-LLM lookup fast-paths, and draft intent detection.

use super::PrivacyRoute;
use crate::db::{ArtifactHit, DocumentHit, MessageHit};
use crate::policy::Sensitivity;
use crate::util::format_unix_local;

pub(super) fn contains_word(haystack_lower: &str, word: &str) -> bool {
    haystack_lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .any(|tok| tok == word)
}

/// Explicit web / real-time external verification intent detector.
/// Prevents unrequested Tavily web searches when local documents or messages already answer a query.
pub fn wants_web_enrichment(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let explicit_research = [
        "web",
        "online",
        "internet",
        "google",
        "tavily",
        "verify",
        "price",
        "pricing",
        "weather",
        "news",
        "stock",
        "release",
        "current",
        "official",
        "guidelines",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    if explicit_research {
        return true;
    }
    // `"website"` or `"url"` alone should NOT trigger a Tavily web search when the user is
    // asking to save, draft, forward, or send a URL they already provided.
    if wants_email_draft(query) || lower.contains("http://") || lower.contains("https://") {
        return false;
    }
    ["website", "url"]
        .iter()
        .any(|w| contains_word(&lower, w))
}

/// True when the query references personal/local data sources (emails, WhatsApp, files, etc.).
pub fn mentions_personal_data(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    [
        "email", "emails", "mail", "inbox", "whatsapp", "message", "messages", "chat", "chats",
        "draft", "drafts", "notes", "file", "files", "document", "documents", "pdf", "desktop",
        "paper", "papers", "machine", "laptop", "computer", "local", "folder", "directory",
        "downloads",
    ]
    .iter()
    .any(|w| contains_word(&lower, w))
}

pub fn prefers_local_only(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let mentions_web = [
        "web", "online", "internet", "google", "tavily", "verify", "price", "pricing", "weather",
        "news", "stock", "release",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    mentions_personal_data(&lower) && !mentions_web
}

fn has_record_id_token(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .any(|tok| {
            tok.len() >= 4
                && tok.chars().any(|c| c.is_ascii_alphabetic())
                && tok.chars().any(|c| c.is_ascii_digit())
        })
}

fn mentions_local_file_or_path(lower: &str) -> bool {
    const FILE_EXTS: &[&str] = &[
        ".md", ".txt", ".json", ".csv", ".tsv", ".pdf", ".docx", ".doc", ".xlsx", ".xls",
        ".pptx", ".toml", ".yaml", ".yml", ".ini", ".conf", ".log", ".rs", ".py", ".ts",
        ".tsx", ".js", ".jsx", ".go", ".java", ".c", ".cpp", ".h", ".sh", ".sql", ".html",
        ".xml", ".eml", ".png", ".jpg", ".jpeg", ".webp",
    ];
    lower.split_whitespace().any(|raw| {
        let tok = raw.trim_matches(|c: char| {
            matches!(
                c,
                '?' | '!' | ',' | ';' | ':' | '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}'
            )
        });
        let tok = tok.trim_end_matches('.');
        if tok.is_empty() || tok.starts_with("http://") || tok.starts_with("https://") {
            return false;
        }
        if tok.starts_with("~/")
            || tok.starts_with("./")
            || tok.starts_with("../")
            || tok.starts_with("/home/")
            || tok.starts_with("/users/")
            || tok.starts_with("/etc/")
            || tok.starts_with("/var/")
            || tok.starts_with("/tmp/")
        {
            return true;
        }
        FILE_EXTS.iter().any(|ext| tok.len() > ext.len() && tok.ends_with(ext))
    })
}

/// Detects pure general-knowledge / encyclopedic questions with no personal-data markers
/// (e.g., `"who was the first president of united states?"`) so incidental 1-2 word newsletter
/// matches don't hijack them as `private_local`.
pub fn is_general_knowledge_query(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    if mentions_personal_data(&lower)
        || has_record_id_token(&lower)
        || mentions_local_file_or_path(&lower)
    {
        return false;
    }
    let has_personal_pronoun = ["my", "me", "mine", "i", "our", "we"]
        .iter()
        .any(|w| contains_word(&lower, w));
    if has_personal_pronoun {
        return false;
    }
    // Personal-record / transactional / clinical domain lookups (e.g. "what is the latest
    // therapy order cycle number and delivery date?" or "what is the renewal date for CloudOne?")
    // refer to personal/workspace records rather than public encyclopedic trivia.
    let has_record_domain_noun = [
        "order",
        "delivery",
        "shipment",
        "invoice",
        "receipt",
        "billing",
        "renewal",
        "cycle",
        "prescription",
        "appointment",
        "booking",
        "ticket",
        "tracking",
        "loan",
        "claim",
        "refund",
        "subscription",
        "statement",
        "payment",
        "salary",
        "rent",
        "lease",
        "warranty",
        "patient",
        "diagnosis",
        "oncologist",
        "hospital",
        "sla",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    if has_record_domain_noun {
        return false;
    }

    // Temporal lookups tied to a specific party or past tense (e.g. "what was the latest
    // cycle number ... for <person>?" or "when was the last payment to <vendor>?") refer
    // to personal records rather than public trivia.
    if crate::intent::wants_newest(query) {
        let past_tense = lower.starts_with("what was ")
            || lower.starts_with("when was ")
            || lower.starts_with("when did ");
        let relational = ["for", "from", "to", "with"]
            .iter()
            .any(|w| contains_word(&lower, w));
        if past_tense || relational {
            return false;
        }
    }
    [
        "who was ",
        "who is ",
        "who were ",
        "what is ",
        "what are ",
        "what was ",
        "when was ",
        "when did ",
        "where is ",
        "why is ",
        "why do ",
        "why does ",
        "how does ",
        "how do ",
        "define ",
        "explain ",
    ]
    .iter()
    .any(|p| lower.starts_with(p))
}

/// Filters retrieved hits for general-knowledge queries so stray `private_local` newsletters
/// or stale saved-chat artifacts don't pollute prompts or force unnecessary local-only routing.
/// Also computes the effective `Sensitivity` after filtering.
pub fn filter_context_for_query(
    query: &str,
    docs: Vec<DocumentHit>,
    messages: Vec<MessageHit>,
    artifacts: Vec<ArtifactHit>,
) -> (Vec<DocumentHit>, Vec<MessageHit>, Vec<ArtifactHit>, Sensitivity) {
    let (docs, messages, artifacts) = if is_general_knowledge_query(query) {
        // Drop private_local items, saved past-chat artifacts, and incidental code/workspace hits
        // whose filename/title doesn't directly match a distinctive query term — preventing test
        // fixtures (e.g. `main.rs`, `ai.rs`) from hijacking pure encyclopedic questions.
        let q_terms: Vec<String> = query
            .to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|w| w.len() >= 4 && !crate::db::is_common_english_stopword(w))
            .map(String::from)
            .collect();
        let docs: Vec<_> = docs
            .into_iter()
            .filter(|d| {
                if Sensitivity::from_str_loose(&d.sensitivity) == Sensitivity::PrivateLocal {
                    return false;
                }
                if d.source_type == "code" {
                    return false;
                }
                let title_l = format!("{} {}", d.title, d.path).to_ascii_lowercase();
                !q_terms.is_empty() && q_terms.iter().any(|t| title_l.contains(t.as_str()))
            })
            .collect();
        let messages: Vec<_> = messages
            .into_iter()
            .filter(|m| Sensitivity::from_str_loose(&m.sensitivity) != Sensitivity::PrivateLocal)
            .collect();
        (docs, messages, Vec::new())
    } else {
        (docs, messages, artifacts)
    };

    let max_sens = docs
        .iter()
        .map(|d| d.sensitivity.as_str())
        .chain(messages.iter().map(|m| m.sensitivity.as_str()))
        .chain(artifacts.iter().map(|a| a.sensitivity.as_str()))
        .map(Sensitivity::from_str_loose)
        .max()
        .unwrap_or(Sensitivity::Public);

    (docs, messages, artifacts, max_sens)
}


/// Strips conversational wrappers (`"can you "`, `"could you "`, `"please "`, etc.)
/// so natural phrasing hits the exact same zero-LLM fast-path as terse commands.
pub fn strip_polite_prefix(lower: &str) -> &str {
    let mut cur = lower.trim();
    loop {
        let prev = cur;
        for prefix in [
            "hey omafind,",
            "hey omafind ",
            "omafind,",
            "omafind ",
            "can you please ",
            "could you please ",
            "would you please ",
            "can you ",
            "could you ",
            "would you ",
            "will you ",
            "please ",
            "pls ",
            "tell me ",
            "pull up ",
            "look up ",
        ] {
            if let Some(rest) = cur.strip_prefix(prefix) {
                cur = rest.trim_start();
            }
        }
        if cur == prev {
            break;
        }
    }
    cur
}

pub fn is_pure_lookup_query(query: &str) -> bool {
    let raw_lower = query.trim().to_ascii_lowercase();
    let lower = strip_polite_prefix(&raw_lower);
    let lookup_prefix = lower.starts_with("do i have")
        || lower.starts_with("i do have")
        || lower.starts_with("any recent")
        || lower.starts_with("show me")
        || lower.starts_with("show the")
        || lower.starts_with("show my")
        || lower.starts_with("list my")
        || lower.starts_with("list the")
        || lower.starts_with("find my")
        || lower.starts_with("find the")
        || lower.starts_with("find me")
        || lower.starts_with("find latest")
        || lower.starts_with("find recent")
        || lower.starts_with("fetch the")
        || lower.starts_with("fetch my")
        || lower.starts_with("check my")
        || lower.starts_with("check the")
        || lower.starts_with("get my")
        || lower.starts_with("get the")
        || lower.starts_with("what is the latest")
        || lower.starts_with("what was the latest")
        || lower.starts_with("what's the latest")
        || lower.starts_with("latest message")
        || lower.starts_with("latest email")
        || lower.starts_with("latest whatsapp")
        || lower.starts_with("recent messages")
        || lower.starts_with("recent emails");
    let reasoning_verb = [
        "summarize",
        "summary",
        "compare",
        "draft",
        "write",
        "reply",
        "explain",
        "analyze",
        "why",
        "how",
        "verify",
        "sentence",
        "sentences",
        "paragraph",
        "paragraphs",
        "abstract",
        "introduction",
        "conclusion",
        "section",
        "extract",
        "quote",
        "contents",
        "content",
        "points",
        "takeaways",
        "tell",
    ]
    .iter()
    .any(|w| contains_word(&raw_lower, w));
    lookup_prefix && !reasoning_verb && prefers_local_only(&raw_lower)
}

/// Instant `<20ms` structured Markdown answer for pure local lookup queries without invoking any LLM.
/// Triggers both on explicit lookup phrasings AND on concise, high-confidence Tier-1 entity
/// lookups (e.g. `"tea group latest?"`, `"anything new from alex?"`) with zero reasoning verbs.
pub fn try_zero_llm_lookup(
    query: &str,
    docs: &[DocumentHit],
    messages: &[MessageHit],
    force_llm: bool,
) -> Option<String> {
    if force_llm {
        return None;
    }
    let lower = query.trim().to_ascii_lowercase();
    let has_reasoning_verb = [
        "summarize",
        "summary",
        "compare",
        "draft",
        "write",
        "reply",
        "explain",
        "analyze",
        "why",
        "how",
        "verify",
        "online",
        "web",
        "sentence",
        "sentences",
        "paragraph",
        "paragraphs",
        "abstract",
        "introduction",
        "conclusion",
        "section",
        "extract",
        "quote",
        "contents",
        "content",
        "points",
        "takeaways",
        "tell",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    let word_count = lower.split_whitespace().count();
    let high_conf_entity_lookup = !has_reasoning_verb
        && word_count <= 7
        && docs.is_empty()
        && !messages.is_empty()
        && messages.first().is_some_and(|m| m.score >= 9.5);

    if !is_pure_lookup_query(query) && !high_conf_entity_lookup {
        return None;
    }
    if docs.is_empty() && messages.is_empty() {
        return Some(format!(
            "No matching local documents, emails, or WhatsApp messages were found for **\"{query}\"**."
        ));
    }

    let mut out = String::new();
    if !messages.is_empty() {
        let heading = if messages.len() == 1 {
            "### Latest Message\n\n"
        } else {
            "### Matching Messages\n\n"
        };
        out.push_str(heading);
        for (i, m) in messages.iter().take(6).enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let src = if m.connector == "whatsapp" {
                "WhatsApp"
            } else {
                "Email"
            };
            let title = if m.subject.trim().is_empty() {
                m.chat_or_folder.as_str()
            } else {
                m.subject.as_str()
            };
            let snip: String = m
                .snippet
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(260)
                .collect();
            let date_str = format_unix_local(m.sent_at);
            out.push_str(&format!(
                "- **[{src}] {title}**  ·  *{sender}*  `{date_str}`\n  > {snip}\n",
                sender = m.sender
            ));
        }
        out.push('\n');
    }
    if !docs.is_empty() {
        out.push_str("### Matching Documents\n\n");
        for (i, d) in docs.iter().take(5).enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let snip: String = d
                .snippet
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(180)
                .collect();
            out.push_str(&format!(
                "- **{}**  `{}:{}-{}`\n  > {snip}\n",
                d.title, d.path, d.start_line, d.end_line
            ));
        }
    }
    Some(out.trim().to_string())
}

pub fn classify_privacy_route(
    query: &str,
    max_sensitivity: Sensitivity,
    has_web_key: bool,
    allow_web: bool,
) -> PrivacyRoute {
    let local_only = prefers_local_only(query) || !allow_web;
    let explicit_web = allow_web && has_web_key && wants_web_enrichment(query);
    match max_sensitivity {
        Sensitivity::PrivateLocal => {
            if explicit_web {
                PrivacyRoute::HybridSplit
            } else {
                PrivacyRoute::LocalOllama
            }
        }
        Sensitivity::Public | Sensitivity::Workspace => {
            if local_only {
                PrivacyRoute::LocalOllama
            } else {
                PrivacyRoute::Cloud
            }
        }
    }
}

fn query_is_past_or_lookup_question(lower: &str) -> bool {
    let trimmed = lower.trim();
    let has_imperative_action_clause = [
        "and draft",
        "and compose",
        "and reply",
        "and write",
        "and save",
        "and send",
        "then draft",
        "then save",
        "then send",
    ]
    .iter()
    .any(|p| trimmed.contains(p));
    if has_imperative_action_clause {
        return false;
    }
    [
        "what ",
        "which ",
        "when ",
        "where ",
        "who ",
        "did ",
        "has ",
        "have ",
        "was ",
        "were ",
        "is there ",
        "are there ",
        "show ",
        "find ",
        "search ",
        "list ",
        "get ",
        "read ",
        "open ",
        "review ",
        "summarize ",
        "summarise ",
        "explain ",
        "check ",
        "look up ",
    ]
    .iter()
    .any(|p| trimmed.starts_with(p))
}

pub fn query_explicitly_requests_whatsapp(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| matches!(w, "whatsapp" | "wa"))
}

pub fn query_targets_whatsapp_self_chat(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let explicit_self_phrase = [
        "note to self",
        "notes to self",
        "to myself",
        "for myself",
        "message myself",
        "text myself",
        "send myself",
        "me (self)",
        "saved messages",
    ]
    .iter()
    .any(|p| lower.contains(p))
        || (contains_word(&lower, "myself") && query_explicitly_requests_whatsapp(query))
        || (contains_word(&lower, "self")
            && (contains_word(&lower, "note") || contains_word(&lower, "save"))
            && query_explicitly_requests_whatsapp(query));
    if explicit_self_phrase {
        return true;
    }
    // `"save <url/note> on whatsapp"` / `"save ... to whatsapp"` implicitly targets `Me (Self)`.
    let has_save_verb = ["save", "bookmark", "jot", "store"]
        .iter()
        .any(|w| contains_word(&lower, w));
    has_save_verb
        && query_explicitly_requests_whatsapp(query)
        && !query_is_past_or_lookup_question(&lower)
}

pub fn wants_email_draft(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    if query_is_past_or_lookup_question(&lower) {
        return false;
    }
    let has_action = ["draft", "reply", "compose", "respond", "write"]
        .iter()
        .any(|w| contains_word(&lower, w));
    let has_channel = [
        "email", "emails", "mail", "inbox", "whatsapp", "wa", "message", "messages", "chat",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    if has_action && has_channel {
        return true;
    }
    let explicit_reply_or_draft = [
        "draft a reply",
        "draft reply",
        "write a reply",
        "compose a reply",
        "reply to ",
        "respond to ",
    ]
    .iter()
    .any(|p| lower.contains(p));
    if explicit_reply_or_draft {
        return true;
    }
    // Explicit outbound self-note / save-to-WhatsApp / imperative send requests.
    let has_outbound_verb = [
        "save", "note", "bookmark", "drop", "send", "post", "put", "add", "message", "text",
        "ping", "forward",
    ]
    .iter()
    .any(|w| contains_word(&lower, w));
    if !has_outbound_verb {
        return false;
    }
    if query_targets_whatsapp_self_chat(query) && query_explicitly_requests_whatsapp(query) {
        return true;
    }
    let imperative_wa_send = [
        "send a whatsapp",
        "send whatsapp",
        "send on whatsapp",
        "send via whatsapp",
        "message on whatsapp",
        "text on whatsapp",
        "whatsapp message to ",
    ]
    .iter()
    .any(|p| lower.contains(p));
    let imperative_email_send = [
        "send an email",
        "send email",
        "send a mail",
        "email to ",
    ]
    .iter()
    .any(|p| lower.contains(p));
    imperative_wa_send || imperative_email_send
}

/// Extracted deterministic payload when the user asks to save/send a literal note or URL
/// directly to their WhatsApp `Me (Self)` chat without needing LLM retrieval or synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectSelfNoteSpec {
    pub body: String,
}

fn extract_literal_http_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let pos = {
            let bytes = rest.as_bytes();
            (0..bytes.len()).find(|&i| {
                rest.is_char_boundary(i)
                    && ((rest[i..].len() >= 8 && rest[i..i + 8].eq_ignore_ascii_case("https://"))
                        || (rest[i..].len() >= 7 && rest[i..i + 7].eq_ignore_ascii_case("http://")))
            })
        };
        let Some(p) = pos else { break };
        let after = &rest[p..];
        let end = after
            .find(|c: char| {
                c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | '<' | '`')
            })
            .unwrap_or(after.len());
        let raw = after[..end].trim_end_matches(['.', ',', ';', '!']);
        let raw = if raw.ends_with('?') && raw.matches('?').count() == 1 {
            raw.trim_end_matches('?')
        } else {
            raw
        };
        if raw.len() > "https://".len()
            || (raw.to_ascii_lowercase().starts_with("http://") && raw.len() > "http://".len() + 2)
        {
            if !urls.iter().any(|u| u == raw) {
                urls.push(raw.to_string());
            }
            rest = &after[raw.len()..];
        } else {
            let step = after.chars().next().map_or(1, char::len_utf8);
            rest = &after[step..];
        }
    }
    urls
}

fn extract_first_quoted_payload(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        let close = match ch {
            '"' => Some('"'),
            '\u{201C}' => Some('\u{201D}'),
            _ => None,
        };
        if let Some(cl) = close {
            if let Some(rel) = chars[i + 1..].iter().position(|&c| c == cl) {
                let inner: String = chars[i + 1..i + 1 + rel].iter().collect();
                let t = inner.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

/// Recognizes direct, zero-LLM WhatsApp self-notes (`Me (Self)`) where the user supplies the
/// literal URL or note text directly in the prompt (no retrieval, research, or summarization needed).
pub fn extract_direct_self_note_spec(query: &str) -> Option<DirectSelfNoteSpec> {
    if !query_explicitly_requests_whatsapp(query) || !query_targets_whatsapp_self_chat(query) {
        return None;
    }
    let lower = query.to_ascii_lowercase();
    if query_is_past_or_lookup_question(&lower) {
        return None;
    }
    // If the user is asking to summarize/compare/research/pull from emails or docs first,
    // let the full retrieval + grounded draft pipeline handle it instead of Tier-0.
    let needs_retrieval_or_llm = [
        "summarize",
        "summarise",
        "summary of",
        "compare",
        "analyze",
        "analyse",
        "explain",
        "verify",
        "research",
        "check online",
        "from my email",
        "from my emails",
        "from my mail",
        "from my doc",
        "from my docs",
        "from my notes",
        "from the email",
        "from that email",
        "from the paper",
        "latest email",
        "latest message",
        "about ",
    ]
    .iter()
    .any(|p| lower.contains(p));
    if needs_retrieval_or_llm {
        return None;
    }

    let urls = extract_literal_http_urls(query);
    let quoted = extract_first_quoted_payload(query);
    if !urls.is_empty() {
        let mut lines = Vec::new();
        if let Some(q) = quoted.filter(|q| !urls.iter().any(|u| q.contains(u.as_str()))) {
            lines.push(q);
        }
        lines.extend(urls);
        return Some(DirectSelfNoteSpec {
            body: lines.join("\n"),
        });
    }
    if let Some(q) = quoted {
        return Some(DirectSelfNoteSpec { body: q });
    }
    // Support explicit colon/saying payloads: `"note to self on whatsapp: buy coffee beans"`
    for sep in [": ", ":\n", " saying "] {
        if let Some(pos) = lower.find(sep) {
            let tail = query[pos + sep.len()..].trim();
            if tail.len() >= 2 {
                return Some(DirectSelfNoteSpec {
                    body: tail.to_string(),
                });
            }
        }
    }
    None
}


/// Detects when a query expresses visual/image intent so Tavily fetches image URLs
/// only when helpful (saving bandwidth & latency on pure text queries).
pub fn query_wants_images(query: &str) -> bool {
    let low = query.to_ascii_lowercase();
    let visual_phrases = [
        "show me",
        "what does",
        "look like",
        "looks like",
        "diagram of",
        "photo of",
        "picture of",
        "pictures of",
        "image of",
        "images of",
        "portrait of",
        "portraits of",
        "painting of",
        "logo of",
        "chart of",
        "map of",
    ];
    if visual_phrases.iter().any(|p| low.contains(p)) {
        return true;
    }
    low.split(|c: char| !c.is_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "image"
                    | "images"
                    | "pic"
                    | "pics"
                    | "photo"
                    | "photos"
                    | "picture"
                    | "pictures"
                    | "portrait"
                    | "portraits"
                    | "painting"
                    | "paintings"
                    | "artwork"
                    | "illustration"
                    | "illustrations"
                    | "sketch"
                    | "sketches"
                    | "drawing"
                    | "drawings"
                    | "diagram"
                    | "diagrams"
                    | "screenshot"
                    | "screenshots"
                    | "logo"
                    | "icon"
                    | "icons"
                    | "chart"
                    | "infographic"
                    | "gallery"
                    | "headshot"
                    | "wallpaper"
            )
        })
}

