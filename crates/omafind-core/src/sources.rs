//! Structured, actionable answer sources shared by the agent, TUI, CLI, and WhatsApp.
//!
//! Every source carries a stable citation ID (`D1`, `M2`, `W3`) that matches the inline
//! citations the LLM sees in its prompt, plus a machine-usable `target` (absolute file path,
//! message thread ID, or URL) so UIs can open it instead of merely listing it.

use crate::ai::WebSource;
use crate::db::{DocumentHit, MessageHit};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind {
    Doc,
    Img,
    Mail,
    Wa,
    Web,
}

impl SourceKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Doc => "DOC",
            Self::Img => "IMG",
            Self::Mail => "MAIL",
            Self::Wa => "WA",
            Self::Web => "WEB",
        }
    }

    pub fn is_message(self) -> bool {
        matches!(self, Self::Mail | Self::Wa)
    }

    pub fn is_file(self) -> bool {
        matches!(self, Self::Doc | Self::Img)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", from = "SourceRefRepr")]
pub struct SourceRef {
    /// Citation ID matching the LLM prompt tags (`D1`, `M1`, `W1`).
    pub cite: String,
    pub kind: SourceKind,
    /// Primary label: document title, email subject / chat name, or page title.
    pub title: String,
    /// Secondary label: parent folder, sender, or domain.
    #[serde(default)]
    pub subtitle: String,
    /// Absolute file path (doc/img), message thread ID (mail/wa), or URL (web).
    /// Empty for legacy chats saved before sources were structured.
    #[serde(default)]
    pub target: String,
    /// 1-based line the cited excerpt starts at (documents only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
}

/// Accepts both the structured object form and the legacy display strings
/// (`[M1 · MAIL] subject — Sender <a@b>`) persisted by older chat history.
#[derive(Deserialize)]
#[serde(untagged)]
enum SourceRefRepr {
    Legacy(String),
    Full(SourceRefFields),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SourceRefFields {
    cite: String,
    kind: SourceKind,
    title: String,
    #[serde(default)]
    subtitle: String,
    #[serde(default)]
    target: String,
    #[serde(default)]
    line: Option<usize>,
}

impl From<SourceRefRepr> for SourceRef {
    fn from(repr: SourceRefRepr) -> Self {
        match repr {
            SourceRefRepr::Full(f) => SourceRef {
                cite: f.cite,
                kind: f.kind,
                title: f.title,
                subtitle: f.subtitle,
                target: f.target,
                line: f.line,
            },
            SourceRefRepr::Legacy(s) => SourceRef::from_legacy(&s).unwrap_or(SourceRef {
                cite: String::new(),
                kind: SourceKind::Doc,
                title: s,
                subtitle: String::new(),
                target: String::new(),
                line: None,
            }),
        }
    }
}

fn clean_sender(sender: &str) -> String {
    let s = sender.trim();
    let name = s.split('<').next().unwrap_or(s).trim().trim_matches('"').trim();
    if name.is_empty() {
        // Bare address: `<a@b.com>` or `a@b.com`.
        s.trim_matches(|c| c == '<' || c == '>').to_string()
    } else {
        name.to_string()
    }
}

fn parent_dir_label(path: &str) -> String {
    Path::new(path)
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|n| format!("{n}/"))
        .unwrap_or_default()
}

fn file_name_label(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
        .to_string()
}

pub fn url_domain(url: &str) -> String {
    let t = url.trim();
    let rest = t
        .strip_prefix("https://")
        .or_else(|| t.strip_prefix("http://"))
        .unwrap_or(t);
    let host = rest.split('/').next().unwrap_or("");
    host.strip_prefix("www.").unwrap_or(host).to_string()
}

impl SourceRef {
    pub fn from_doc(index_1based: usize, d: &DocumentHit) -> Self {
        let is_img = d.source_type == "image" || crate::extract::is_image_file(Path::new(&d.path));
        let title = if d.title.trim().is_empty() {
            file_name_label(&d.path)
        } else {
            d.title.trim().to_string()
        };
        SourceRef {
            cite: format!("D{index_1based}"),
            kind: if is_img { SourceKind::Img } else { SourceKind::Doc },
            title,
            subtitle: parent_dir_label(&d.path),
            target: d.path.clone(),
            line: (d.start_line > 0).then_some(d.start_line),
        }
    }

    pub fn from_message(index_1based: usize, m: &MessageHit) -> Self {
        let title = if m.subject.trim().is_empty() {
            m.chat_or_folder.trim().to_string()
        } else {
            m.subject.trim().to_string()
        };
        let sender = clean_sender(&m.sender);
        let subtitle = if sender.eq_ignore_ascii_case(&title) {
            String::new()
        } else {
            sender
        };
        SourceRef {
            cite: format!("M{index_1based}"),
            kind: if m.connector == "whatsapp" {
                SourceKind::Wa
            } else {
                SourceKind::Mail
            },
            title,
            subtitle,
            target: m.thread_id.clone(),
            line: None,
        }
    }

    pub fn from_web(index_1based: usize, w: &WebSource) -> Self {
        SourceRef {
            cite: format!("W{index_1based}"),
            kind: SourceKind::Web,
            title: w.title.trim().to_string(),
            subtitle: url_domain(&w.url),
            target: w.url.clone(),
            line: None,
        }
    }

    /// Document read directly by path during an agentic tool loop.
    pub fn from_read_document(index_1based: usize, path: &str, start_line: usize) -> Self {
        let is_img = crate::extract::is_image_file(Path::new(path));
        SourceRef {
            cite: format!("D{index_1based}"),
            kind: if is_img { SourceKind::Img } else { SourceKind::Doc },
            title: file_name_label(path),
            subtitle: parent_dir_label(path),
            target: path.to_string(),
            line: (start_line > 0).then_some(start_line),
        }
    }

    /// True when the source can be opened (has a concrete path, thread, or URL).
    pub fn is_actionable(&self) -> bool {
        !self.target.trim().is_empty()
    }

    /// Same underlying item (used for de-duplication across tool calls).
    pub fn same_item(&self, other: &SourceRef) -> bool {
        if self.is_actionable() && other.is_actionable() {
            self.kind == other.kind && self.target == other.target
        } else {
            self == other
        }
    }

    /// Plain one-line label for transcripts and logs: `[M1 · MAIL] subject — sender`.
    pub fn label(&self) -> String {
        let mut s = if self.cite.is_empty() {
            format!("[{}] {}", self.kind.tag(), self.title)
        } else {
            format!("[{} · {}] {}", self.cite, self.kind.tag(), self.title)
        };
        if !self.subtitle.is_empty() {
            s.push_str(" — ");
            s.push_str(&self.subtitle);
        }
        s
    }

    /// Parses legacy display strings from older chat history:
    /// `[D1 · DOC] title (path:line)`, `[M1 · MAIL] subject — Sender <a@b>`,
    /// `[WA] chat — sender`, `[DOC] title (path:line)`.
    pub fn from_legacy(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let after_open = trimmed.strip_prefix('[')?;
        let close = after_open.find("] ")?;
        let header = after_open[..close].trim();
        let rest = after_open[close + 2..].trim();
        let (cite, kind_raw) = match header.split_once(" · ") {
            Some((id, kind)) => (id.trim().to_string(), kind.trim()),
            None => (String::new(), header),
        };
        match kind_raw {
            "DOC" | "IMG" => {
                let (title, target, line) = match rest.rfind(" (") {
                    Some(idx) if rest.ends_with(')') => {
                        let inner = &rest[idx + 2..rest.len() - 1];
                        let title = rest[..idx].trim().to_string();
                        let mut parts = inner.split(':');
                        let first = parts.next().unwrap_or("");
                        if first.chars().all(|c| c.is_ascii_digit()) && !first.is_empty() {
                            // `[D1 · DOC] /abs/path (12:40)` — the title IS the path.
                            (file_name_label(&title), title.clone(), first.parse().ok())
                        } else {
                            let line = parts.next().and_then(|l| l.parse().ok());
                            (title, first.to_string(), line)
                        }
                    }
                    _ => (rest.to_string(), String::new(), None),
                };
                Some(SourceRef {
                    cite,
                    kind: if kind_raw == "IMG" {
                        SourceKind::Img
                    } else {
                        SourceKind::Doc
                    },
                    subtitle: parent_dir_label(&target),
                    title,
                    target,
                    line,
                })
            }
            "MAIL" | "WA" => {
                let (title, subtitle) = match rest.rsplit_once(" — ") {
                    Some((a, b)) => {
                        let a = a.split(" (").next().unwrap_or(a).trim().to_string();
                        let b = clean_sender(b.split(" (").next().unwrap_or(b));
                        if a.eq_ignore_ascii_case(&b) {
                            (a, String::new())
                        } else {
                            (a, b)
                        }
                    }
                    None => (rest.to_string(), String::new()),
                };
                Some(SourceRef {
                    cite,
                    kind: if kind_raw == "WA" {
                        SourceKind::Wa
                    } else {
                        SourceKind::Mail
                    },
                    title,
                    subtitle,
                    target: String::new(),
                    line: None,
                })
            }
            _ => None,
        }
    }
}

/// Builds numbered local sources (`D1..D5`, `M1..M5`) for retrieved docs and messages.
pub fn local_refs(docs: &[DocumentHit], messages: &[MessageHit]) -> Vec<SourceRef> {
    docs.iter()
        .take(5)
        .enumerate()
        .map(|(i, d)| SourceRef::from_doc(i + 1, d))
        .chain(
            messages
                .iter()
                .take(5)
                .enumerate()
                .map(|(i, m)| SourceRef::from_message(i + 1, m)),
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_structured_and_legacy_string_sources() {
        let json = r#"[
            {"cite":"M1","kind":"mail","title":"Ticket 380","subtitle":"kiran papv3","target":"thread-abc"},
            "[D2 · DOC] paper.pdf (/home/u/Papers/paper.pdf:12)",
            "[MAIL] Old subject — Sender Name <s@x.com>",
            "[D1 · DOC] /home/u/notes.md (40:80)"
        ]"#;
        let refs: Vec<SourceRef> = serde_json::from_str(json).unwrap();
        assert_eq!(refs[0].kind, SourceKind::Mail);
        assert_eq!(refs[0].target, "thread-abc");
        assert!(refs[0].is_actionable());

        assert_eq!(refs[1].cite, "D2");
        assert_eq!(refs[1].target, "/home/u/Papers/paper.pdf");
        assert_eq!(refs[1].line, Some(12));
        assert_eq!(refs[1].subtitle, "Papers/");

        assert_eq!(refs[2].kind, SourceKind::Mail);
        assert_eq!(refs[2].title, "Old subject");
        assert_eq!(refs[2].subtitle, "Sender Name");
        assert!(!refs[2].is_actionable());

        assert_eq!(refs[3].title, "notes.md");
        assert_eq!(refs[3].target, "/home/u/notes.md");
        assert_eq!(refs[3].line, Some(40));
    }

    #[test]
    fn builds_actionable_refs_from_hits_and_roundtrips() {
        let m = MessageHit {
            id: "1".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "Tea Group".into(),
            thread_id: "wa-123@g.us".into(),
            sender: "Amit".into(),
            subject: String::new(),
            sent_at: 0,
            sensitivity: "private_local".into(),
            snippet: String::new(),
            attachments: vec![],
            score: 0.0,
            archived: false,
            mail_category: String::new(),
        };
        let r = SourceRef::from_message(1, &m);
        assert_eq!((r.cite.as_str(), r.kind, r.title.as_str()), ("M1", SourceKind::Wa, "Tea Group"));
        assert_eq!(r.target, "wa-123@g.us");
        let back: SourceRef = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back, r);

        let w = WebSource {
            title: "KIRAN PAP".into(),
            url: "https://www.scribd.com/doc/1".into(),
            content: String::new(),
            score: 0.0,
        };
        let wr = SourceRef::from_web(2, &w);
        assert_eq!((wr.cite.as_str(), wr.subtitle.as_str()), ("W2", "scribd.com"));
        assert_eq!(wr.label(), "[W2 · WEB] KIRAN PAP — scribd.com");

        // Legacy mail subjects containing `" — "` keep the full subject and only split the trailing sender.
        let emdash = SourceRef::from_legacy(
            "[MAIL] Part 1 — Part 2 — Sender Name <sender@org.com>",
        )
        .unwrap();
        assert_eq!(emdash.title, "Part 1 — Part 2");
        assert_eq!(emdash.subtitle, "Sender Name");
    }
}
