//! ESPA Log-Structured Context assembly, token budget compaction, document/email compression,
//! reply-target resolution, and inline draft parsing.

use super::intent::{
    contains_word, query_explicitly_requests_whatsapp, query_targets_whatsapp_self_chat,
    wants_email_draft,
};
use super::{ParsedDraftSuggestion, WebSource, STATIC_SYSTEM_PROMPT};
use crate::db::{ArtifactHit, DocumentHit, MessageHit};
use crate::ollama::ChatMessage;
use crate::redact::{redact_secrets, wrap_untrusted};
use crate::util::{format_unix_local, unix_secs};

/// Returns a chunked append-only history slice (MiniMax Code §3.4/§3.5) instead of a per-turn
/// sliding window: keeps turns `0..len` byte-identical until `len > max_keep`, then drops in
/// fixed steps of `max_keep - min_keep` so intermediate turns stay KV-prefix-cacheable.
pub fn append_only_history_window<T>(history: &[T], min_keep: usize, max_keep: usize) -> &[T] {
    if history.len() <= max_keep {
        return history;
    }
    let step = max_keep.saturating_sub(min_keep).max(1);
    let overflow = history.len() - max_keep;
    let drops = overflow.div_ceil(step) * step;
    &history[drops.min(history.len())..]
}

/// Builds a multi-turn `ChatMessage` list preserving a chunked append-only history window ahead
/// of the current grounded user prompt.
pub fn build_chat_messages(history: &[(String, String)], current_user_prompt: String) -> Vec<ChatMessage> {
    build_chat_messages_lsc(None, history, current_user_prompt)
}

const LSC_PINNED_PREFIX: &str = "Pinned session context:\n";

/// ESPA Log-Structured Context (LSC) builder (Liu et al., Dec 2026):
/// when `pinned_evidence` is `Some`, freezes the retrieved evidence block in `messages[1..=2]`
/// ahead of append-only conversation turns so follow-up turns on the same document or thread hit
/// 95%+ KV prefix cache instead of re-prefilling the entire document on every turn.
pub fn build_chat_messages_lsc(
    pinned_evidence: Option<&str>,
    history: &[(String, String)],
    current_user_prompt: String,
) -> Vec<ChatMessage> {
    let mut msgs = Vec::with_capacity(4 + history.len() * 2);
    msgs.push(ChatMessage {
        role: "system".into(),
        content: STATIC_SYSTEM_PROMPT.into(),
    });
    if let Some(ev) = pinned_evidence.filter(|s| !s.trim().is_empty()) {
        msgs.push(ChatMessage {
            role: "user".into(),
            content: format!("{LSC_PINNED_PREFIX}{ev}"),
        });
        msgs.push(ChatMessage {
            role: "assistant".into(),
            content: "Understood. I will ground my answers in this retrieved context.".into(),
        });
    }
    let mut added_prior = false;
    for (q, a) in append_only_history_window(history, 2, 4) {
        let q_trim: String = redact_secrets(q).chars().take(400).collect();
        let a_trim: String = redact_secrets(a).chars().take(700).collect();
        if !q_trim.is_empty() && !a_trim.is_empty() {
            added_prior = true;
            msgs.push(ChatMessage {
                role: "user".into(),
                content: q_trim,
            });
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: a_trim,
            });
        }
    }
    let final_prompt = if added_prior {
        current_user_prompt.replacen(
            "\n\nUser question:\n",
            "\n\nCurrent follow-up question (answer ONLY this new question; do NOT repeat or re-quote your previous turn's answer):\n",
            1,
        )
    } else {
        current_user_prompt
    };
    msgs.push(ChatMessage {
        role: "user".into(),
        content: final_prompt,
    });
    msgs
}

/// Enforces a strict global character budget over assembled chat messages before local LLM
/// streaming synthesis, preventing slow CPU prefill and attention dilution on compact `<= 3B`
/// models (`qwen3.5:2b`, etc.):
/// 1. Always preserves `msgs[0]` (`system`) and the final `user` message.
/// 2. Drops oldest `(user, assistant)` history turns first.
/// 3. If the final user prompt still exceeds the remaining budget, trims middle evidence tail
///    while preserving both the leading question/top `[D1]`/`[M1]` block AND any trailing
///    `EXECUTION BLUEPRINT` section verbatim.
pub fn compact_chat_messages_to_budget(messages: &mut Vec<ChatMessage>, max_total_chars: usize) {
    let budget = max_total_chars.max(2_400);
    let total_chars =
        |ms: &[ChatMessage]| -> usize { ms.iter().map(|m| m.content.chars().count()).sum() };

    if total_chars(messages) <= budget {
        return;
    }

    // 1. Evict oldest history turns in pairs first, preserving any pinned LSC session context
    //    at indices 1..=2 so follow-up KV prefix caching survives budget pressure.
    let has_pinned_lsc = messages.len() >= 4
        && messages[1].role == "user"
        && messages[1].content.starts_with(LSC_PINNED_PREFIX)
        && messages[2].role == "assistant";
    let evict_start = if has_pinned_lsc { 3 } else { 1 };
    let min_keep_len = evict_start + 1;
    while messages.len() > min_keep_len && total_chars(messages) > budget {
        if messages.len() > evict_start + 2
            && messages[evict_start].role == "user"
            && messages[evict_start + 1].role == "assistant"
        {
            messages.drain(evict_start..evict_start + 2);
        } else {
            messages.remove(evict_start);
        }
    }

    // 2. If still over budget, compress the final user message while protecting its head & blueprint.
    if total_chars(messages) <= budget || messages.len() < 2 {
        return;
    }
    let prefix_chars: usize = messages[..messages.len() - 1]
        .iter()
        .map(|m| m.content.chars().count())
        .sum();
    let allowed_user = budget.saturating_sub(prefix_chars).max(1_200);
    let last = messages.last_mut().unwrap();
    if last.content.chars().count() <= allowed_user {
        return;
    }

    // Protect trailing timestamp + user/follow-up question + `EXECUTION BLUEPRINT` verbatim
    // (including Turn 2+ prompts where `build_chat_messages` rewrites `User question:`).
    let ts_marker = "\n\nCurrent local date/time:";
    let q_marker = "\n\nUser question:\n";
    let fq_marker = "\n\nCurrent follow-up question (";
    let bp_marker = "\n\nEXECUTION BLUEPRINT";
    let tail_split = [
        last.content.find(ts_marker),
        last.content.find(q_marker),
        last.content.find(fq_marker),
        last.content.find(bp_marker),
    ]
    .into_iter()
    .flatten()
    .min();
    if let Some(split_idx) = tail_split {
        let tail = last.content[split_idx..].to_string();
        let tail_chars = tail.chars().count();
        let head_budget = allowed_user
            .saturating_sub(tail_chars)
            .saturating_sub(36)
            .max(600);
        let mut head = last.content[..split_idx].to_string();
        if head.chars().count() > head_budget {
            // Prefer shrinking `local_documents` before dropping later blocks like `personal_messages` or `web_sources`.
            if let Some(doc_tag) = head.find("<untrusted_context source=\"local_documents\"") {
                if let Some(rel_end) = head[doc_tag..].find("</untrusted_context>") {
                    let doc_end = doc_tag + rel_end;
                    if let Some(rel_body) = head[doc_tag..doc_end].find('\n') {
                        let body_start = doc_tag + rel_body + 1;
                        let body_chars = head[body_start..doc_end].chars().count();
                        let excess = head.chars().count().saturating_sub(head_budget);
                        let new_body_chars = body_chars
                            .saturating_sub(excess.saturating_add(24))
                            .max(900);
                        if new_body_chars < body_chars {
                            let trimmed_body: String = head[body_start..doc_end]
                                .chars()
                                .take(new_body_chars)
                                .collect();
                            head = format!(
                                "{}{trimmed_body}\n… [docs trimmed]\n{}",
                                &head[..body_start],
                                &head[doc_end..]
                            );
                        }
                    }
                }
            }
        }
        if head.chars().count() > head_budget {
            let mut trimmed: String = head.chars().take(head_budget).collect();
            // Never leave an unclosed `<untrusted_context ...>` fence after truncation so
            // prompt-injection containment stays intact under tight SLM context budgets.
            let open_cnt = trimmed.matches("<untrusted_context").count();
            let close_cnt = trimmed.matches("</untrusted_context>").count();
            if open_cnt > close_cnt {
                for _ in 0..(open_cnt - close_cnt) {
                    trimmed.push_str("\n</untrusted_context>");
                }
            }
            last.content = format!("{trimmed}\n… [context trimmed to model budget]{tail}");
        } else {
            last.content = format!("{head}{tail}");
        }
    } else {
        let mut head: String = last
            .content
            .chars()
            .take(allowed_user.saturating_sub(38))
            .collect();
        let open_cnt = head.matches("<untrusted_context").count();
        let close_cnt = head.matches("</untrusted_context>").count();
        if open_cnt > close_cnt {
            for _ in 0..(open_cnt - close_cnt) {
                head.push_str("\n</untrusted_context>");
            }
        }
        last.content = format!("{head}\n… [context trimmed to model budget]");
    }
}


/// Builds concise, high-signal clues for local web-query de-identification (keeping organization
/// domain, subject, and body excerpt so public program names survive while personal addresses are omitted).
pub fn build_web_deidentify_clues(docs: &[DocumentHit], messages: &[MessageHit]) -> Vec<String> {
    let mut clues = Vec::new();
    for m in messages.iter().take(4) {
        let domain = extract_email_address(&m.sender)
            .and_then(|addr| addr.split('@').nth(1).map(str::to_string))
            .unwrap_or_default();
        let body_preview: String = m.snippet.chars().take(500).collect();
        let mut header = String::new();
        if !domain.is_empty() {
            header.push_str(&format!("Sender domain: {domain} | "));
        }
        if !m.subject.trim().is_empty() {
            header.push_str(&format!("Subject: {} | ", m.subject.trim()));
        }
        clues.push(format!("{header}{body_preview}"));
    }
    for d in docs.iter().take(2) {
        let snip: String = d.snippet.chars().take(350).collect();
        clues.push(format!("Doc {}: {snip}", d.title));
    }
    clues
}

/// Extracts a valid bare email address from `"Display Name <addr@domain.com>"` or plain text.
pub fn extract_email_address(sender: &str) -> Option<String> {
    let valid = |raw: &str| -> Option<String> {
        let addr = raw.trim().trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '@' && c != '.' && c != '_' && c != '-' && c != '+'
        });
        let (local, domain) = addr.split_once('@')?;
        if !local.is_empty()
            && domain.contains('.')
            && !domain.starts_with('.')
            && !domain.ends_with('.')
        {
            Some(addr.to_string())
        } else {
            None
        }
    };
    if let (Some(lt), Some(gt)) = (sender.find('<'), sender.rfind('>')) {
        if gt > lt + 1 {
            if let Some(addr) = valid(&sender[lt + 1..gt]) {
                return Some(addr);
            }
        }
    }
    sender.split_whitespace().find_map(valid)
}

/// Capability- and evidence-grounded target for a user's reply/draft request.
///
/// Resolved deterministically from connector capabilities (`email` = draftable via SMTP,
/// `whatsapp` = read-only) and the current turn's retrieved messages / explicit email addresses
/// so the LLM can never hallucinate a recipient or conflate read-only channels with SMTP drafts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplyTarget {
    /// Reply to a specific retrieved email message (verified recipient + subject + message ID).
    EmailReply {
        message_id: String,
        to_addr: String,
        sender_label: String,
        reply_subject: String,
        index_1based: usize,
    },
    /// Compose a new email to an address explicitly written by the user in their query.
    ComposeEmail { to_addr: String },
    /// Reply to a retrieved WhatsApp chat when `connectors.whatsapp.read_only == false`
    /// (verified JID pinned deterministically from `thread_id`, confirmed before dispatch).
    WhatsAppReply {
        message_id: String,
        chat_jid: String,
        chat_label: String,
        index_1based: usize,
    },
    /// Compose a new WhatsApp message / note to a verified chat JID (e.g. `Me (Self)`)
    /// when `connectors.whatsapp.read_only == false`.
    WhatsAppCompose {
        chat_jid: String,
        chat_label: String,
    },
    /// The target message is on a read-only connector (e.g. WhatsApp with `read_only = true`):
    /// generate a copy-ready reply in prose rather than creating a draft.
    ReadOnlyChannel {
        connector: String,
        sender_label: String,
        fallback_email: Option<String>,
    },
    /// No verifiable recipient or message target exists in the current turn.
    None,
}

fn query_explicitly_requests_email(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| matches!(w, "email" | "emails" | "mail" | "gmail" | "inbox"))
}

fn normalize_reply_subject(subject: &str) -> String {
    let trimmed = subject.trim();
    if trimmed.is_empty() {
        "Re: Follow-up".into()
    } else if trimmed.to_ascii_lowercase().starts_with("re:") {
        trimmed.to_string()
    } else {
        format!("Re: {trimmed}")
    }
}

/// Deterministically resolves the grounded reply/draft target from the user's query and
/// the current turn's retrieved messages (assuming WhatsApp is read-only).
pub fn resolve_reply_target(query: &str, messages: &[MessageHit]) -> ReplyTarget {
    resolve_reply_target_grounded(query, messages, false, None)
}

/// Deterministically resolves the grounded reply/draft target with explicit connector capability.
pub fn resolve_reply_target_with_wa(
    query: &str,
    messages: &[MessageHit],
    wa_can_send: bool,
) -> ReplyTarget {
    resolve_reply_target_grounded(query, messages, wa_can_send, None)
}

/// Deterministically resolves the grounded reply/draft target with connector capability and
/// optional `own_email` filter so the assistant never drafts a self-reply to the user's own address.
pub fn resolve_reply_target_grounded(
    query: &str,
    messages: &[MessageHit],
    wa_can_send: bool,
    own_email: Option<&str>,
) -> ReplyTarget {
    let own_trimmed = own_email.map(str::trim).filter(|s| !s.is_empty());
    let is_own_addr = |addr: &str| -> bool {
        own_trimmed.is_some_and(|own| crate::config::email_matches_own_list(addr, own))
    };

    // 1. Explicit email address written directly in the user's prompt always takes precedence.
    if let Some(explicit_addr) = extract_email_address(query) {
        if let Some((idx, m)) = messages.iter().enumerate().find(|(_, m)| {
            m.connector == "email"
                && extract_email_address(&m.sender)
                    .is_some_and(|a| a.eq_ignore_ascii_case(&explicit_addr))
        }) {
            return ReplyTarget::EmailReply {
                message_id: m.id.clone(),
                to_addr: explicit_addr,
                sender_label: m.sender.clone(),
                reply_subject: normalize_reply_subject(&m.subject),
                index_1based: idx + 1,
            };
        }
        return ReplyTarget::ComposeEmail {
            to_addr: explicit_addr,
        };
    }

    if messages.is_empty() {
        return ReplyTarget::None;
    }

    let wants_email_channel = query_explicitly_requests_email(query);
    let wants_wa_self = query_explicitly_requests_whatsapp(query)
        && query_targets_whatsapp_self_chat(query);

    // 1b. Explicit WhatsApp `Me (Self)` note/compose target always binds to the verified self chat
    //     even when other emails or docs were retrieved to supply content for the note.
    if wants_wa_self {
        if let Some(m) = messages.iter().find(|m| {
            m.connector == "whatsapp" && m.chat_or_folder.eq_ignore_ascii_case("Me (Self)")
        }) {
            let clean_jid = m
                .thread_id
                .trim()
                .strip_prefix("wa:")
                .unwrap_or(m.thread_id.trim());
            if wa_can_send && clean_jid.contains('@') {
                return ReplyTarget::WhatsAppCompose {
                    chat_jid: clean_jid.to_string(),
                    chat_label: "Me (Self)".to_string(),
                };
            }
            return ReplyTarget::ReadOnlyChannel {
                connector: "whatsapp".into(),
                sender_label: "Me (Self)".into(),
                fallback_email: None,
            };
        }
    }

    // 2. If user explicitly asked for an email reply, target the newest non-self email message hit.
    if wants_email_channel {
        if let Some((idx, m)) = messages.iter().enumerate().find(|(_, m)| {
            m.connector == "email"
                && extract_email_address(&m.sender).is_some_and(|a| !is_own_addr(&a))
        }) {
            let addr = extract_email_address(&m.sender).unwrap();
            return ReplyTarget::EmailReply {
                message_id: m.id.clone(),
                to_addr: addr,
                sender_label: m.sender.clone(),
                reply_subject: normalize_reply_subject(&m.subject),
                index_1based: idx + 1,
            };
        }
    }

    // 3. Otherwise inspect the primary retrieved message [M1] and respect its connector capability.
    let m1 = &messages[0];
    if m1.connector == "email" {
        if let Some(addr) = extract_email_address(&m1.sender).filter(|a| !is_own_addr(a)) {
            return ReplyTarget::EmailReply {
                message_id: m1.id.clone(),
                to_addr: addr,
                sender_label: m1.sender.clone(),
                reply_subject: normalize_reply_subject(&m1.subject),
                index_1based: 1,
            };
        }
        // If [M1] had user's own sender, check subsequent email hits for a counterparty sender.
        if let Some((idx, m)) = messages.iter().enumerate().skip(1).find(|(_, m)| {
            m.connector == "email"
                && extract_email_address(&m.sender).is_some_and(|a| !is_own_addr(&a))
        }) {
            let addr = extract_email_address(&m.sender).unwrap();
            return ReplyTarget::EmailReply {
                message_id: m.id.clone(),
                to_addr: addr,
                sender_label: m.sender.clone(),
                reply_subject: normalize_reply_subject(&m.subject),
                index_1based: idx + 1,
            };
        }
    }

    if m1.connector == "whatsapp" {
        let clean_jid = m1
            .thread_id
            .trim()
            .strip_prefix("wa:")
            .unwrap_or(m1.thread_id.trim());
        let raw_label = if !m1.chat_or_folder.trim().is_empty() {
            m1.chat_or_folder.trim()
        } else {
            m1.sender.trim()
        };
        let chat_label = match raw_label.rsplit_once(" (") {
            Some((base, tail))
                if tail.ends_with(')')
                    && tail.len() >= 6
                    && tail[..tail.len() - 1].chars().all(|c| c.is_ascii_digit()) =>
            {
                base.trim().to_string()
            }
            _ => raw_label.to_string(),
        };
        if wa_can_send && clean_jid.contains('@') {
            return ReplyTarget::WhatsAppReply {
                message_id: m1.id.clone(),
                chat_jid: clean_jid.to_string(),
                chat_label,
                index_1based: 1,
            };
        }
    }

    // 4. [M1] is a read-only channel (e.g. WhatsApp with read_only=true): never silently convert to SMTP.
    let fallback_email = messages
        .iter()
        .skip(1)
        .filter(|m| m.connector == "email")
        .find_map(|m| extract_email_address(&m.sender).filter(|a| !is_own_addr(a)));
    let sender_label = if !m1.chat_or_folder.trim().is_empty() && m1.connector == "whatsapp" {
        m1.chat_or_folder.clone()
    } else {
        m1.sender.clone()
    };
    ReplyTarget::ReadOnlyChannel {
        connector: m1.connector.clone(),
        sender_label,
        fallback_email,
    }
}

fn is_summary_overview_query(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    [
        "summarize",
        "summarise",
        "summary",
        "key points",
        "takeaways",
        "highlights",
        "insights",
        "recap",
        "overview",
        "tl;dr",
        "tldr",
    ]
    .iter()
    .any(|k| ql.contains(k))
}

/// Cleans email prose before feeding to compact local SLMs:
/// 1. Strips trailing `Links:\n[1] https://...` URL reference footers (unless the query asks for links/URLs)
///    so keyword windowing never jumps down to a URL list instead of real newsletter prose.
/// 2. Strips inline HTML-to-text link footnote markers (`[1]`, `[2]`, `[Read here [8]]`, `[Read the full story [1]]`)
///    so small local models never confuse email link indices `[6]`..`[11]` with omafind citations `[M6]`..`[M11]`.
pub fn clean_email_prose_for_llm(raw: &str, query: &str) -> String {
    let ql = query.to_ascii_lowercase();
    let wants_links = ["link", "links", "url", "urls", "website", "href"]
        .iter()
        .any(|k| contains_word(&ql, k));

    let body = if !wants_links {
        if let Some(idx) = raw.find("\nLinks:\n[1]") {
            &raw[..idx]
        } else if let Some(idx) = raw.find("\nLinks:\r\n[1]") {
            &raw[..idx]
        } else {
            raw
        }
    } else {
        raw
    };

    // Strip inline numeric footnote tags `[1]`..`[99]` and noisy CTA stubs (`[Read here ]`, `[Listen here ]`)
    // without touching omafind `[M1]`/`[D1]`/`[LATEST ...]`/`[OLDER ...]` tags.
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() && (j - (i + 1)) < 3 {
                j += 1;
            }
            if j > i + 1 && j < bytes.len() && bytes[j] == b']' {
                i = j + 1;
                continue;
            }
        }
        let ch = body[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    // Remove empty CTA wrappers left behind (`[Read the full story ]`, `[Read here ]`, `[Listen here ]`).
    for stub in [
        "[Read the full story ]",
        "[Read the full story]",
        "[Read here ]",
        "[Read here]",
        "[Listen here ]",
        "[Listen here]",
    ] {
        if out.contains(stub) {
            out = out.replace(stub, "");
        }
    }
    out
}

/// Lossless YAML frontmatter compaction + query-focused verbatim salient windowing
/// (SimpleMem / ESPA FusedSearch / E-mem): collapses noisy tag/metadata YAML blocks into a
/// compact 1-line `[Meta: ...]` header and centers long excerpts around the highest query-term
/// + factual-density passage so compact SLMs don't lose facts to frontmatter or truncation.
pub fn compress_doc_for_query(raw: &str, query: &str, max_chars: usize) -> String {
    let ql = query.to_ascii_lowercase();
    let wants_meta = ["frontmatter", "yaml", "tags", "metadata"]
        .iter()
        .any(|w| ql.contains(w));

    // 1. Collapse leading YAML frontmatter (`---\n...\n---`) into a dense 1-line summary.
    let trimmed = raw.trim_start();
    let normalized = if !wants_meta && trimmed.starts_with("---\n") {
        let after_open = &trimmed[4..];
        if let Some(close_idx) = after_open.find("\n---\n").or_else(|| after_open.find("\n---\r\n"))
        {
            let fm = &after_open[..close_idx];
            let body = after_open[close_idx + 5..].trim_start();
            let mut kept = Vec::new();
            for line in fm.lines() {
                if kept.len() >= 8 {
                    break;
                }
                let l = line.trim();
                // Skip YAML list items or nested indented structures.
                if line.starts_with(' ') || line.starts_with('\t') || l.starts_with('-') {
                    continue;
                }
                if let Some((k, v)) = l.split_once(':') {
                    let kl = k.trim().to_ascii_lowercase();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    let noisy_key = matches!(
                        kl.as_str(),
                        "tags"
                            | "tag"
                            | "aliases"
                            | "cssclass"
                            | "cssclasses"
                            | "layout"
                            | "permalink"
                            | "slug"
                            | "draft"
                            | "image"
                            | "cover"
                            | "banner"
                            | "id"
                            | "uuid"
                    );
                    if !noisy_key
                        && !kl.is_empty()
                        && !val.is_empty()
                        && val.len() <= 80
                        && !val.starts_with('[')
                        && !val.starts_with('{')
                        && !val.starts_with('|')
                        && !val.starts_with('>')
                    {
                        kept.push(format!("{kl}={val}"));
                    }
                }
            }
            if !body.is_empty() {
                if kept.is_empty() {
                    body.to_string()
                } else {
                    format!("[Meta: {}]\n{body}", kept.join(" | "))
                }
            } else {
                raw.to_string()
            }
        } else {
            raw.to_string()
        }
    } else {
        raw.to_string()
    };

    if normalized.chars().count() <= max_chars {
        return normalized;
    }

    // 2. Score lines by query-term overlap + factual markers (dates/numbers/key-values) and
    //    center a contiguous verbatim window on the best matching region.
    let q_terms: Vec<String> = crate::db::extract_search_terms(query)
        .into_iter()
        .filter(|t| t.len() >= 3)
        .collect();
    let lines: Vec<&str> = normalized.lines().collect();
    if q_terms.is_empty() || lines.len() <= 4 {
        return normalized.chars().take(max_chars).collect();
    }

    // For holistic summarization / key-points queries, preserve leading body prose from the top
    // rather than jumping mid-document on a generic word like "newsletter" or "insights".
    if is_summary_overview_query(query) {
        return normalized.chars().take(max_chars).collect();
    }

    let mut best_line = 0usize;
    let mut best_score = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let ll = line.to_ascii_lowercase();
        // Never anchor a salient window on a bare URL or `Links:` reference footer line.
        if ll.contains("http://") || ll.contains("https://") || ll.trim() == "links:" {
            continue;
        }
        let mut sc = 0usize;
        for t in &q_terms {
            if ll.contains(t.as_str()) {
                sc += 3;
            }
        }
        if sc > 0 {
            if line.chars().any(|c| c.is_ascii_digit()) {
                sc += 1;
            }
            if line.contains(':') {
                sc += 1;
            }
        }
        if sc > best_score {
            best_score = sc;
            best_line = idx;
        }
    }

    if best_score == 0 || best_line <= 2 {
        return normalized.chars().take(max_chars).collect();
    }

    // Walk backward a few lines for surrounding heading/context, then forward up to `max_chars`.
    let start_idx = best_line.saturating_sub(2);
    let mut out = String::new();
    // Always preserve a 1-line `[Meta: ...]` header if present at line 0.
    if start_idx > 0 && lines[0].starts_with("[Meta:") {
        out.push_str(lines[0]);
        out.push_str("\n…\n");
    } else if start_idx > 0 {
        out.push_str("…\n");
    }
    for line in &lines[start_idx..] {
        let add_len = line.chars().count() + 1;
        if out.chars().count() + add_len > max_chars {
            let rem = max_chars.saturating_sub(out.chars().count());
            if rem > 24 {
                let partial: String = line.chars().take(rem).collect();
                out.push_str(&partial);
            }
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// Builds ONLY the retrieved `<untrusted_context>` evidence blocks (without timestamp or question)
/// so callers can pin them cleanly at the front of an ESPA Log-Structured Context window.
pub fn build_evidence_context_block(
    query: &str,
    docs: &[DocumentHit],
    messages: &[MessageHit],
    artifacts: &[ArtifactHit],
    web_sources: &[WebSource],
    extra_context: Option<&str>,
) -> String {
    let mut parts = Vec::new();

    if let Some(extra) = extra_context.filter(|s| !s.trim().is_empty()) {
        let capped: String = extra.chars().take(4000).collect();
        parts.push(wrap_untrusted("screen_or_stdin", "context", &capped));
    }

    if !docs.is_empty() {
        let explicit_files = crate::planner::extract_explicit_filenames(query);
        // On temporal message lookups (e.g. "latest cycle number...") where messages already
        // matched and no file was named explicitly, tighten secondary doc excerpts so a 2B SLM
        // stays focused on the newest message and prefills ~35% faster.
        let secondary_docs_on_temporal_msg = !messages.is_empty()
            && crate::intent::wants_newest(query)
            && explicit_files.is_empty();
        let tight = !web_sources.is_empty() || !messages.is_empty();
        let doc_slots = if secondary_docs_on_temporal_msg { 2 } else { 4 };
        let mut block = String::new();
        for (idx, d) in docs.iter().take(doc_slots).enumerate() {
            let max_chars = if secondary_docs_on_temporal_msg {
                match idx {
                    0 => 520,
                    _ => 260,
                }
            } else {
                // Rebalanced tight-mode allocation (2,480 chars total):
                // gives [D3]/[D4] +46% more room so multi-file questions don't lose key snippets.
                match (idx, tight) {
                    (0, true) => 1200,
                    (0, false) => 2600,
                    (1, true) => 520,
                    (1, false) => 700,
                    (_, true) => 380,
                    (_, false) => 360,
                }
            };
            let excerpt = compress_doc_for_query(&d.snippet, query, max_chars);
            block.push_str(&format!(
                "[D{}] {} ({}:{}-{})\n{}\n\n",
                idx + 1,
                d.title,
                d.path,
                d.start_line,
                d.end_line,
                excerpt
            ));
        }
        parts.push(wrap_untrusted("local_documents", "index", &block));
    }

    if !messages.is_empty() {
        let mut block = String::new();
        let msg_slots = if docs.is_empty() { 5 } else { 3 };
        let summary_mode = docs.is_empty() && is_summary_overview_query(query);
        let shown: Vec<&MessageHit> = messages.iter().take(msg_slots).collect();
        let max_sent_at = shown.iter().map(|m| m.sent_at).max().unwrap_or(0);
        for (idx, m) in shown.iter().enumerate() {
            let max_chars = if summary_mode {
                match idx {
                    0 => 2600,
                    1 => 420,
                    2 => 320,
                    3 => 260,
                    _ => 220,
                }
            } else if docs.is_empty() {
                match idx {
                    0 => 1450,
                    1 => 850,
                    2 => 650,
                    3 => 450,
                    _ => 350,
                }
            } else {
                match idx {
                    0 => 1450,
                    1 => 420,
                    _ => 260,
                }
            };
            let cleaned_body = if m.connector == "email" {
                clean_email_prose_for_llm(&m.snippet, query)
            } else {
                m.snippet.clone()
            };
            // Preserve newest-first hydrated thread headers (`[LATEST ...]` at top), and apply
            // query-centered salient windowing on long single-message/session bodies so late facts
            // never get lost to naive front-truncation.
            let excerpt = if cleaned_body.starts_with("[LATEST ")
                || cleaned_body.chars().count() <= max_chars
            {
                cleaned_body.chars().take(max_chars).collect()
            } else {
                compress_doc_for_query(&cleaned_body, query, max_chars)
            };
            let role_tag = if m.sent_at == max_sent_at {
                "LATEST"
            } else {
                "OLDER"
            };
            let topic_hdr = if m.connector == "whatsapp" {
                let chat = if m.chat_or_folder.trim().is_empty() {
                    m.sender.trim()
                } else {
                    m.chat_or_folder.trim()
                };
                format!("Chat: {chat}")
            } else if !m.subject.trim().is_empty() {
                format!("Subject: {}", m.subject.trim())
            } else if !m.chat_or_folder.trim().is_empty() {
                format!("Folder: {}", m.chat_or_folder.trim())
            } else {
                "Subject: (none)".to_string()
            };
            block.push_str(&format!(
                "[M{} - {}] {} | Date: {} | From: {} | {}\n{}\n\n",
                idx + 1,
                role_tag,
                m.connector,
                format_unix_local(m.sent_at),
                m.sender,
                topic_hdr,
                excerpt
            ));
        }
        parts.push(wrap_untrusted("personal_messages", "index", &block));
    }

    // Only attach saved past-chat artifacts when no fresh documents, messages, or web sources
    // matched, so stale historical chat answers never contradict live inbox/file/web state.
    if !artifacts.is_empty() && docs.is_empty() && messages.is_empty() && web_sources.is_empty() {
        let mut block = String::new();
        for (idx, a) in artifacts.iter().take(2).enumerate() {
            let excerpt: String = a.snippet.chars().take(280).collect();
            block.push_str(&format!("[A{}] {}: {}\n\n", idx + 1, a.title, excerpt));
        }
        parts.push(wrap_untrusted("saved_artifacts", "index", &block));
    }

    if !web_sources.is_empty() {
        let mut block = String::new();
        // Interleaved multi-step web results: include up to 6 concise slots so 2 parallel
        // `search_web` steps each contribute top evidence within the same ~1.4k-char budget.
        let max_slots = if web_sources.len() > 4 { 6 } else { 4 };
        let per_item_chars = if max_slots > 4 { 240 } else { 320 };
        for (idx, w) in web_sources.iter().take(max_slots).enumerate() {
            let excerpt: String = w.content.chars().take(per_item_chars).collect();
            block.push_str(&format!("[W{}] {} ({})\n{}\n\n", idx + 1, w.title, w.url, excerpt));
        }
        parts.push(wrap_untrusted("web_sources", "tavily", &block));
    }

    parts.join("\n\n")
}

/// Builds ONLY the volatile trailing instructions (draft schema if needed + local timestamp +
/// user question) so ESPA LSC can separate frozen evidence from per-turn questions cleanly.
pub fn build_question_tail_prompt(query: &str, messages: &[MessageHit]) -> String {
    build_question_tail_prompt_grounded(query, messages, false, None)
}

/// Grounded variant that respects configured WhatsApp send capability and self-email filtering
/// when resolving reply targets.
pub fn build_question_tail_prompt_grounded(
    query: &str,
    messages: &[MessageHit],
    wa_can_send: bool,
    own_email: Option<&str>,
) -> String {
    let mut parts = Vec::new();
    if wants_email_draft(query) {
        match resolve_reply_target_grounded(query, messages, wa_can_send, own_email) {
            ReplyTarget::EmailReply {
                to_addr,
                reply_subject,
                index_1based,
                ..
            } => {
                let to_json = serde_json::to_string(&to_addr)
                    .unwrap_or_else(|_| "\"\"".to_string());
                let subj_json = serde_json::to_string(&reply_subject)
                    .unwrap_or_else(|_| "\"Re:\"".to_string());
                parts.push(format!(
                    "Reply to [M{index_1based}] on behalf of the user (addressing the sender/team appropriately; never sign with the sender's name). Summarize [M{index_1based}] briefly (Date, From, Subject), then emit ONE JSON block: <omafind_draft>{{\"to\":[{to_json}],\"cc\":[],\"subject\":{subj_json},\"body\":\"...\",\"attachments\":[]}}</omafind_draft> with a polite, contextual reply body."
                ));
            }
            ReplyTarget::ComposeEmail { to_addr } => {
                let to_json = serde_json::to_string(&to_addr)
                    .unwrap_or_else(|_| "\"\"".to_string());
                parts.push(format!(
                    "Draft a concise, polite email to {to_addr} on behalf of the user, then emit ONE JSON block: <omafind_draft>{{\"to\":[{to_json}],\"cc\":[],\"subject\":\"...\",\"body\":\"...\",\"attachments\":[]}}</omafind_draft>."
                ));
            }
            ReplyTarget::ReadOnlyChannel {
                connector,
                sender_label,
                fallback_email,
            } => {
                let mut note = format!(
                    "The latest message [M1] is on {connector} ({sender_label}), which is READ-ONLY in omafind (do NOT emit <omafind_draft> or JSON). Summarize [M1] accurately (Date, Channel, Sender, and exact content), then provide a concise, copy-ready suggested {connector} reply written from the user's perspective."
                );
                if let Some(email) = fallback_email {
                    note.push_str(&format!(
                        " At the end, add one brief line noting that {connector} is read-only and you can also draft an email to {email} if the user prefers."
                    ));
                }
                parts.push(note);
            }
            ReplyTarget::WhatsAppReply { .. }
            | ReplyTarget::WhatsAppCompose { .. }
            | ReplyTarget::None => {}
        }
    }

    parts.push(format!(
        "Current local date/time: {}\n\nUser question:\n{}",
        format_unix_local(unix_secs()),
        redact_secrets(query)
    ));
    parts.join("\n\n")
}

pub fn build_user_context_prompt(
    query: &str,
    docs: &[DocumentHit],
    messages: &[MessageHit],
    artifacts: &[ArtifactHit],
    web_sources: &[WebSource],
    extra_context: Option<&str>,
) -> String {
    let evidence = build_evidence_context_block(
        query,
        docs,
        messages,
        artifacts,
        web_sources,
        extra_context,
    );
    let tail = build_question_tail_prompt(query, messages);
    if evidence.is_empty() {
        tail
    } else {
        format!("{evidence}\n\n{tail}")
    }
}

/// Parses an `<omafind_draft>...</omafind_draft>` JSON block from an AI answer,
/// falling back cleanly to a fenced ```` ```json ```` block if a small local model omitted
/// the XML wrapper (requiring valid email `to`, non-empty `subject`, and non-empty `body`).
pub fn extract_inline_draft(answer: &str) -> Option<ParsedDraftSuggestion> {
    if let Some(start_tag) = answer.find("<omafind_draft>") {
        let start = start_tag + "<omafind_draft>".len();
        if let Some(rel_end) = answer[start..].find("</omafind_draft>") {
            let raw = answer[start..start + rel_end].trim();
            if let Some(p) = parse_draft_json(raw) {
                return Some(p);
            }
        }
    }
    // Fallback: fenced JSON block produced by small local models.
    if let Some((block_start, block_end)) = find_fenced_draft_span(answer) {
        let raw = &answer[block_start..block_end];
        if let Some(p) = parse_draft_json(raw) {
            return Some(p);
        }
    }
    None
}

fn parse_draft_json(raw: &str) -> Option<ParsedDraftSuggestion> {
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let parsed: ParsedDraftSuggestion = serde_json::from_str(cleaned).ok()?;
    if parsed.to.is_empty()
        || !parsed.to.iter().all(|addr| addr.contains('@'))
        || parsed.subject.trim().is_empty()
        || parsed.body.trim().is_empty()
    {
        return None;
    }
    Some(parsed)
}

fn find_fenced_draft_span(answer: &str) -> Option<(usize, usize)> {
    let mut cursor = 0;
    while let Some(rel_open) = answer[cursor..].find("```") {
        let open = cursor + rel_open;
        let after_ticks = open + 3;
        let Some(nl) = answer[after_ticks..].find('\n') else {
            break;
        };
        let body_start = after_ticks + nl + 1;
        let Some(rel_close) = answer[body_start..].find("```") else {
            break;
        };
        let close_end = body_start + rel_close + 3;
        let inner = &answer[body_start..body_start + rel_close];
        if parse_draft_json(inner).is_some() {
            return Some((open, close_end));
        }
        cursor = close_end;
    }
    None
}

/// Removes all raw `<omafind_draft>...</omafind_draft>` and fenced draft JSON blocks from
/// visible prose once rendered as a structured Draft Card (and before saving to working memory).
pub fn strip_inline_draft(answer: &str) -> String {
    let mut current = answer.to_string();
    for _ in 0..4 {
        if let Some(start) = current.find("<omafind_draft>") {
            let after = start + "<omafind_draft>".len();
            if let Some(rel_end) = current[after..].find("</omafind_draft>") {
                let end = after + rel_end + "</omafind_draft>".len();
                current = splice_out(&current, start, end);
                continue;
            }
            current = current[..start].trim_end().to_string();
            continue;
        }
        if let Some((start, end)) = find_fenced_draft_span(&current) {
            current = splice_out(&current, start, end);
            continue;
        }
        break;
    }
    current
}

fn splice_out(src: &str, start: usize, end: usize) -> String {
    let mut out = String::with_capacity(src.len());
    out.push_str(src[..start].trim_end());
    let tail = src[end..].trim_start();
    if !tail.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(tail);
    }
    out
}

