//! Multi-turn working memory, entity focus tracking, and thread hydration helpers.

use crate::ai::extract_email_address;
use crate::db::{DocumentHit, DraftRecord, MessageHit, MessageRecord};
use crate::dialogue::resolve_structural_fallback;
use crate::policy::Sensitivity;
use crate::util::format_unix_local;

use super::types::truncate_chars;

/// Stateful working memory carried across turns in a conversational session.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ConversationMemory {
    pub active_contacts: Vec<String>,
    pub active_threads: Vec<(String, String)>,
    pub active_docs: Vec<String>,
    pub last_draft_id: Option<String>,
    pub turns: Vec<(String, String)>,
    #[serde(default = "default_private_sensitivity")]
    pub active_sensitivity: Sensitivity,
    /// Latched `true` once any turn in `turns` touched `PrivateLocal` context so prior private
    /// Q&A can never leak to a cloud LLM after a topic shift resets `active_sensitivity`.
    #[serde(default)]
    pub ever_touched_private: bool,
}

fn default_private_sensitivity() -> Sensitivity {
    Sensitivity::PrivateLocal
}

/// Typed multi-turn coreference & entity-pinning outcome produced by `ConversationMemory`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FollowupResolution {
    pub effective_query: String,
    pub trace_note: Option<String>,
    pub pinned_doc_path: Option<String>,
    pub pinned_contact: Option<String>,
    pub pinned_thread_id: Option<String>,
}

impl ConversationMemory {
    pub fn clear(&mut self) {
        self.active_contacts.clear();
        self.active_threads.clear();
        self.active_docs.clear();
        self.last_draft_id = None;
        self.turns.clear();
        self.active_sensitivity = Sensitivity::Public;
        self.ever_touched_private = false;
    }

    /// Expands follow-up pronouns / demonstratives against active working memory so
    /// `"what about his email?"`, `"reply to it"`, `"summarize that file"`, or
    /// `"I want the text from the actual contents of the paper"` resolve cleanly.
    pub fn resolve_followup_query(&self, raw_query: &str) -> (String, Option<String>) {
        let res = self.resolve_followup(raw_query, false);
        (res.effective_query, res.trace_note)
    }

    /// Deterministic structural coreference & active-entity pinning (`<0.2ms`); paired at runtime
    /// with the grammar-constrained local Dialogue State Compiler (`dialogue::resolve_dialogue_turn`).
    pub fn resolve_followup(&self, raw_query: &str, explicit_continue: bool) -> FollowupResolution {
        let d = resolve_structural_fallback(raw_query, self, explicit_continue);
        FollowupResolution {
            effective_query: d.effective_query,
            trace_note: d.trace_note,
            pinned_doc_path: d.pinned_doc_path,
            pinned_contact: d.pinned_contact,
            pinned_thread_id: d.pinned_thread_id,
        }
    }

    /// Determines via grounded set-intersection whether the current turn continues the prior
    /// topic (`true`) or switches to an unrelated fresh entity/subject (`false`).
    pub fn is_context_continuous(
        &self,
        was_coref_rewritten: bool,
        new_docs: &[DocumentHit],
        new_messages: &[MessageHit],
    ) -> bool {
        if was_coref_rewritten {
            return true;
        }
        if self.turns.is_empty() {
            return false;
        }
        if new_docs.is_empty() && new_messages.is_empty() {
            return true;
        }
        if new_docs
            .iter()
            .any(|d| self.active_docs.iter().any(|p| p == &d.path))
        {
            return true;
        }
        new_messages.iter().any(|m| {
            let contact = clean_contact_label(&m.sender);
            let chat = clean_contact_label(&m.chat_or_folder);
            self.active_threads.iter().any(|(tid, _)| tid == &m.thread_id)
                || (!contact.is_empty()
                    && !is_self_identity(&contact, "")
                    && self
                        .active_contacts
                        .iter()
                        .any(|c| c.eq_ignore_ascii_case(&contact)))
                || (!chat.is_empty()
                    && !chat.eq_ignore_ascii_case("INBOX")
                    && !is_self_identity(&chat, "")
                    && self
                        .active_contacts
                        .iter()
                        .any(|c| c.eq_ignore_ascii_case(&chat)))
        })
    }

    /// Resets active entity focus when switching to a brand-new unrelated topic,
    /// while preserving full session `turns` for history/handoff.
    pub fn reset_focus_for_topic_shift(&mut self) {
        self.active_contacts.clear();
        self.active_threads.clear();
        self.active_docs.clear();
        self.last_draft_id = None;
        self.active_sensitivity = Sensitivity::Public;
    }

    pub fn record_entities(
        &mut self,
        docs: &[DocumentHit],
        messages: &[MessageHit],
        draft: Option<&DraftRecord>,
    ) {
        self.record_entities_with_self(docs, messages, draft, "");
    }

    pub fn record_entities_with_self(
        &mut self,
        docs: &[DocumentHit],
        messages: &[MessageHit],
        draft: Option<&DraftRecord>,
        own_email: &str,
    ) {
        for m in messages.iter().take(3).rev() {
            if m.chat_or_folder.eq_ignore_ascii_case("Me (Self)") {
                continue;
            }
            let sender_lbl = clean_contact_label(&m.sender);
            let label = if !sender_lbl.is_empty() && !is_self_identity(&m.sender, own_email) {
                sender_lbl
            } else if m.connector == "whatsapp" && !m.chat_or_folder.trim().is_empty() {
                let chat_lbl = clean_contact_label(&m.chat_or_folder);
                if !is_self_identity(&chat_lbl, own_email) {
                    chat_lbl
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            if !label.is_empty() {
                push_front_unique(&mut self.active_contacts, label, 5);
            }
            let t_label = if m.subject.trim().is_empty() {
                m.chat_or_folder.clone()
            } else {
                m.subject.clone()
            };
            self.active_threads.retain(|(id, _)| id != &m.thread_id);
            self.active_threads.insert(0, (m.thread_id.clone(), t_label));
            self.active_threads.truncate(5);
        }
        for d in docs.iter().take(3).rev() {
            push_front_unique(&mut self.active_docs, d.path.clone(), 5);
        }
        if let Some(dr) = draft {
            self.last_draft_id = Some(dr.draft_id.clone());
        }
    }

    pub fn record_turn(&mut self, query: &str, answer: &str) {
        if !query.trim().is_empty() && !answer.trim().is_empty() {
            self.turns.push((query.to_string(), answer.to_string()));
            if self.turns.len() > 8 {
                let drain = self.turns.len() - 8;
                self.turns.drain(..drain);
            }
        }
    }

    pub fn working_memory_note(&self) -> Option<String> {
        if self.active_contacts.is_empty()
            && self.active_threads.is_empty()
            && self.active_docs.is_empty()
        {
            return None;
        }
        let mut lines = vec!["Active session working memory:".to_string()];
        if !self.active_contacts.is_empty() {
            lines.push(format!("- Contacts: {}", self.active_contacts.join(", ")));
        }
        if !self.active_threads.is_empty() {
            let ts: Vec<String> = self
                .active_threads
                .iter()
                .take(3)
                .map(|(id, lbl)| format!("{lbl} (thread_id={id})"))
                .collect();
            lines.push(format!("- Recent threads: {}", ts.join("; ")));
        }
        if !self.active_docs.is_empty() {
            lines.push(format!(
                "- Recent files: {}",
                self.active_docs
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        Some(lines.join("\n"))
    }
}

pub(crate) fn push_front_unique(vec: &mut Vec<String>, item: String, cap: usize) {
    vec.retain(|x| !x.eq_ignore_ascii_case(&item));
    vec.insert(0, item);
    vec.truncate(cap);
}

pub(crate) fn is_self_identity(raw: &str, own_email: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "me" | "me (self)" | "you" | "myself" | "self" | "omafind"
    ) {
        return true;
    }
    let own = own_email.trim();
    if !own.is_empty() {
        if crate::config::email_matches_own_list(trimmed, own) {
            return true;
        }
        if let Some(addr) = extract_email_address(trimmed) {
            if crate::config::email_matches_own_list(&addr, own) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn clean_contact_label(sender: &str) -> String {
    let trimmed = sender.trim();
    if let Some(lt) = trimmed.find('<') {
        let name = trimmed[..lt].trim().trim_matches('"').trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }
    if let Some(paren) = trimmed.rfind(" (") {
        if trimmed.ends_with(')') {
            let inner = &trimmed[paren + 2..trimmed.len() - 1];
            let is_technical_suffix = inner.len() >= 5
                && (inner.contains('@')
                    || inner.chars().all(|c| c.is_ascii_digit() || c == '+' || c == '-'));
            if is_technical_suffix {
                let base = trimmed[..paren].trim();
                if !base.is_empty() {
                    return base.to_string();
                }
            }
        }
    }
    trimmed.to_string()
}

/// Hydrates a top `MessageHit` from its chronological `GetThread` messages without ever
/// overwriting the counterparty `sender` with `"Me"` or the user's own email address.
pub(crate) fn hydrate_thread_into_hit(
    hit: &mut MessageHit,
    thread: &[MessageRecord],
    own_email: &str,
) {
    if thread.is_empty() {
        return;
    }
    if let Some(latest) = thread.iter().max_by_key(|m| m.sent_at) {
        hit.sent_at = latest.sent_at;
        if !latest.subject.trim().is_empty() {
            hit.subject = latest.subject.clone();
        }
    }
    if let Some(counterparty) = thread
        .iter()
        .rev()
        .find(|m| !m.sender.trim().is_empty() && !is_self_identity(&m.sender, own_email))
    {
        hit.sender = counterparty.sender.clone();
    } else if is_self_identity(&hit.sender, own_email) {
        if let Some(rcpt) = thread
            .iter()
            .rev()
            .flat_map(|m| m.recipients.iter())
            .find(|r| !is_self_identity(r, own_email))
        {
            hit.sender = rcpt.clone();
        }
    }

    let non_empty: Vec<&MessageRecord> = thread
        .iter()
        .filter(|m| !m.body_text.trim().is_empty())
        .collect();
    if non_empty.len() == 1 {
        hit.snippet = non_empty[0].body_text.clone();
    } else if non_empty.len() > 1 {
        let mut digest = String::new();
        for m in non_empty.iter().rev().take(4).rev() {
            if !digest.is_empty() {
                digest.push_str("\n---\n");
            }
            let body_excerpt = truncate_chars(m.body_text.trim(), 280);
            digest.push_str(&format!(
                "[{}] {}: {}",
                format_unix_local(m.sent_at),
                m.sender.trim(),
                body_excerpt
            ));
        }
        hit.snippet = digest;
    }
    for m in thread.iter().rev() {
        for att in &m.attachments {
            if !hit.attachments.contains(att) {
                hit.attachments.push(att.clone());
            }
        }
    }
}
