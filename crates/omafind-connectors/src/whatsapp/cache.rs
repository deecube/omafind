//! In-memory WhatsApp JID alias, chat name, push name, and archive state cache.

use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(crate) struct WaNameCache {
    chat_names: HashMap<String, String>,
    push_names: HashMap<String, String>,
    archived_chats: HashMap<String, bool>,
    full_aliases: HashMap<String, Vec<String>>,
}

pub(crate) fn short_jid(jid: &str) -> String {
    let bare = jid.split('@').next().unwrap_or(jid);
    bare.split(':').next().unwrap_or(bare).to_string()
}

impl WaNameCache {
    pub(crate) fn record_alias(&mut self, a: &str, b: &str) {
        let a = a.trim();
        let b = b.trim();
        if a.is_empty() || b.is_empty() || a == b {
            return;
        }
        let entry_a = self.full_aliases.entry(a.to_string()).or_default();
        if !entry_a.iter().any(|x| x == b) {
            entry_a.push(b.to_string());
        }
        let entry_b = self.full_aliases.entry(b.to_string()).or_default();
        if !entry_b.iter().any(|x| x == a) {
            entry_b.push(a.to_string());
        }
        if let Some(&arch) = self
            .archived_chats
            .get(a)
            .or_else(|| self.archived_chats.get(&short_jid(a)))
        {
            self.archived_chats.entry(b.to_string()).or_insert(arch);
        } else if let Some(&arch) = self
            .archived_chats
            .get(b)
            .or_else(|| self.archived_chats.get(&short_jid(b)))
        {
            self.archived_chats.entry(a.to_string()).or_insert(arch);
        }
        if let Some(name) = self.chat_names.get(a).cloned() {
            self.chat_names.entry(b.to_string()).or_insert(name);
        } else if let Some(name) = self.chat_names.get(b).cloned() {
            self.chat_names.entry(a.to_string()).or_insert(name);
        }
    }

    pub(crate) fn all_full_jids(&self, jid: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if !jid.is_empty() && seen.insert(jid.to_string()) {
            out.push(jid.to_string());
        }
        if let Some(list) = self.full_aliases.get(jid) {
            for alias in list {
                if seen.insert(alias.clone()) {
                    out.push(alias.clone());
                }
            }
        }
        out
    }

    pub(crate) fn record_archived(&mut self, jid: &str, archived: bool) {
        if jid.is_empty() {
            return;
        }
        for cand in self.all_full_jids(jid) {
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
        let trimmed = name.trim();
        if jid.is_empty() || trimmed.is_empty() {
            return;
        }
        for cand in self.all_full_jids(jid) {
            self.chat_names.insert(cand.clone(), trimmed.to_string());
            let short = short_jid(&cand);
            if !short.is_empty() && !cand.ends_with("@g.us") {
                self.chat_names.insert(short, trimmed.to_string());
            }
        }
    }

    pub(crate) fn record_push_name(&mut self, jid: &str, name: &str) {
        let trimmed = name.trim();
        if jid.is_empty() || trimmed.is_empty() {
            return;
        }
        for cand in self.all_full_jids(jid) {
            self.push_names.insert(cand.clone(), trimmed.to_string());
            let short = short_jid(&cand);
            if !short.is_empty() {
                self.push_names.insert(short, trimmed.to_string());
            }
        }
    }

    pub(crate) fn chat_name(&self, jid: &str) -> Option<String> {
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
