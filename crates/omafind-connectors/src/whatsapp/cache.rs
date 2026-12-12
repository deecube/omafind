//! In-memory WhatsApp JID alias, chat name, push name, self-identity, and archive state cache.

use std::collections::{HashMap, HashSet};

pub(crate) const SELF_CHAT_LABEL: &str = "Me (Self)";

#[derive(Default)]
pub(crate) struct WaNameCache {
    chat_names: HashMap<String, String>,
    push_names: HashMap<String, String>,
    archived_chats: HashMap<String, bool>,
    full_aliases: HashMap<String, Vec<String>>,
    self_jids: HashSet<String>,
}

/// Strips WhatsApp multi-device AD suffixes (`277068541632594:42@lid` -> `277068541632594@lid`).
pub(crate) fn strip_ad_suffix(jid: &str) -> String {
    let trimmed = jid.trim();
    if let Some((user, domain)) = trimmed.split_once('@') {
        let base_user = user.split(':').next().unwrap_or(user);
        format!("{base_user}@{domain}")
    } else {
        trimmed.split(':').next().unwrap_or(trimmed).to_string()
    }
}

pub(crate) fn short_jid(jid: &str) -> String {
    let bare = jid.split('@').next().unwrap_or(jid);
    bare.split(':').next().unwrap_or(bare).to_string()
}

impl WaNameCache {
    pub(crate) fn record_self_jids(&mut self, own_lid: Option<&str>, own_pn: Option<&str>) {
        let lid = own_lid
            .map(strip_ad_suffix)
            .filter(|s| !s.is_empty());
        let pn = own_pn
            .map(strip_ad_suffix)
            .filter(|s| !s.is_empty());
        if let (Some(l), Some(p)) = (lid.as_deref(), pn.as_deref()) {
            self.record_alias(l, p);
        }
        for j in lid.iter().chain(pn.iter()) {
            for cand in self.all_full_jids(j) {
                self.self_jids.insert(cand.clone());
                let short = short_jid(&cand);
                if !short.is_empty() {
                    self.self_jids.insert(short);
                }
            }
            self.record_chat(j, SELF_CHAT_LABEL);
        }
    }

    pub(crate) fn is_self_chat(&self, jid: &str) -> bool {
        let norm = strip_ad_suffix(jid);
        if norm.is_empty() || norm.ends_with("@g.us") {
            return false;
        }
        self.all_full_jids(&norm).iter().any(|cand| {
            self.self_jids.contains(cand) || self.self_jids.contains(&short_jid(cand))
        })
    }

    pub(crate) fn has_self_identity(&self) -> bool {
        !self.self_jids.is_empty()
    }

    pub(crate) fn record_alias(&mut self, a: &str, b: &str) {
        let a = strip_ad_suffix(a);
        let b = strip_ad_suffix(b);
        if a.is_empty() || b.is_empty() || a == b {
            return;
        }
        let a_str = a.as_str();
        let b_str = b.as_str();
        let entry_a = self.full_aliases.entry(a.clone()).or_default();
        if !entry_a.iter().any(|x| x == b_str) {
            entry_a.push(b.clone());
        }
        let entry_b = self.full_aliases.entry(b.clone()).or_default();
        if !entry_b.iter().any(|x| x == a_str) {
            entry_b.push(a.clone());
        }
        let is_self = self.self_jids.contains(a_str)
            || self.self_jids.contains(b_str)
            || self.self_jids.contains(&short_jid(a_str))
            || self.self_jids.contains(&short_jid(b_str));
        if is_self {
            self.self_jids.insert(a.clone());
            self.self_jids.insert(b.clone());
            self.self_jids.insert(short_jid(a_str));
            self.self_jids.insert(short_jid(b_str));
            self.chat_names.insert(a.clone(), SELF_CHAT_LABEL.into());
            self.chat_names.insert(b.clone(), SELF_CHAT_LABEL.into());
            self.chat_names
                .insert(short_jid(a_str), SELF_CHAT_LABEL.into());
            self.chat_names
                .insert(short_jid(b_str), SELF_CHAT_LABEL.into());
        }
        if let Some(&arch) = self
            .archived_chats
            .get(a_str)
            .or_else(|| self.archived_chats.get(&short_jid(a_str)))
        {
            self.archived_chats.entry(b.clone()).or_insert(arch);
        } else if let Some(&arch) = self
            .archived_chats
            .get(b_str)
            .or_else(|| self.archived_chats.get(&short_jid(b_str)))
        {
            self.archived_chats.entry(a.clone()).or_insert(arch);
        }
        if !is_self {
            if let Some(name) = self.chat_names.get(a_str).cloned() {
                self.chat_names.entry(b.clone()).or_insert(name);
            } else if let Some(name) = self.chat_names.get(b_str).cloned() {
                self.chat_names.entry(a.clone()).or_insert(name);
            }
        }
    }

    pub(crate) fn all_full_jids(&self, jid: &str) -> Vec<String> {
        let norm = strip_ad_suffix(jid);
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        if !norm.is_empty() && seen.insert(norm.clone()) {
            out.push(norm.clone());
            queue.push_back(norm);
        }
        // Transitive BFS over `full_aliases` so multi-hop aliases (`old_jid <-> lid <-> pn_jid`)
        // unify cleanly into one equivalence class.
        while let Some(cur) = queue.pop_front() {
            if let Some(list) = self.full_aliases.get(&cur) {
                for alias in list {
                    if seen.insert(alias.clone()) {
                        out.push(alias.clone());
                        queue.push_back(alias.clone());
                    }
                }
            }
        }
        out
    }

    /// Returns a deterministic canonical JID for a 1:1 or group chat across `@lid` and
    /// `@s.whatsapp.net` aliases (preferring `@s.whatsapp.net` when known so HistorySync and
    /// live events share a single `thread_id`).
    pub(crate) fn canonical_jid(&self, jid: &str) -> String {
        let trimmed = strip_ad_suffix(jid);
        if trimmed.is_empty() || trimmed.ends_with("@g.us") {
            return trimmed;
        }
        let aliases = self.all_full_jids(&trimmed);
        if let Some(pn) = aliases
            .iter()
            .filter(|a| a.ends_with("@s.whatsapp.net"))
            .min()
        {
            return pn.clone();
        }
        aliases.into_iter().min().unwrap_or(trimmed)
    }

    pub(crate) fn record_archived(&mut self, jid: &str, archived: bool) {
        let norm = strip_ad_suffix(jid);
        if norm.is_empty() {
            return;
        }
        for cand in self.all_full_jids(&norm) {
            self.archived_chats.insert(cand.clone(), archived);
            let short = short_jid(&cand);
            if !short.is_empty() && !cand.ends_with("@g.us") {
                self.archived_chats.insert(short, archived);
            }
        }
    }

    pub(crate) fn is_archived(&self, jid: &str) -> bool {
        for cand in self.all_full_jids(jid) {
            if let Some(&val) = self
                .archived_chats
                .get(&cand)
                .or_else(|| self.archived_chats.get(&short_jid(&cand)))
            {
                return val;
            }
        }
        false
    }

    pub(crate) fn record_chat(&mut self, jid: &str, name: &str) {
        let norm = strip_ad_suffix(jid);
        let trimmed = name.trim();
        if norm.is_empty() || trimmed.is_empty() {
            return;
        }
        let effective = if self.is_self_chat(&norm) {
            SELF_CHAT_LABEL
        } else {
            trimmed
        };
        for cand in self.all_full_jids(&norm) {
            self.chat_names.insert(cand.clone(), effective.to_string());
            let short = short_jid(&cand);
            if !short.is_empty() && !cand.ends_with("@g.us") {
                self.chat_names.insert(short, effective.to_string());
            }
        }
    }

    pub(crate) fn record_push_name(&mut self, jid: &str, name: &str) {
        let norm = strip_ad_suffix(jid);
        let trimmed = name.trim();
        if norm.is_empty() || trimmed.is_empty() {
            return;
        }
        for cand in self.all_full_jids(&norm) {
            self.push_names.insert(cand.clone(), trimmed.to_string());
            let short = short_jid(&cand);
            if !short.is_empty() {
                self.push_names.insert(short, trimmed.to_string());
            }
        }
    }

    pub(crate) fn chat_name(&self, jid: &str) -> Option<String> {
        if self.is_self_chat(jid) {
            return Some(SELF_CHAT_LABEL.to_string());
        }
        for cand in self.all_full_jids(jid) {
            if let Some(found) = self
                .chat_names
                .get(&cand)
                .or_else(|| self.chat_names.get(&short_jid(&cand)))
            {
                return Some(found.clone());
            }
        }
        None
    }

    pub(crate) fn sender_name(&self, jid: &str, alt_jid: Option<&str>) -> Option<String> {
        let try_lookup = |candidate: &str| {
            for cand in self.all_full_jids(candidate) {
                if let Some(found) = self
                    .push_names
                    .get(&cand)
                    .or_else(|| self.push_names.get(&short_jid(&cand)))
                    .or_else(|| self.chat_names.get(&cand))
                    .or_else(|| self.chat_names.get(&short_jid(&cand)))
                {
                    return Some(found.clone());
                }
            }
            None
        };
        try_lookup(jid).or_else(|| alt_jid.and_then(try_lookup))
    }

    pub(crate) fn invalidate_chat(&mut self, jid: &str) {
        self.chat_names.remove(jid);
        self.chat_names.remove(&short_jid(jid));
    }
}
