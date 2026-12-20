//! Grounding audit, phantom-citation stripping, streaming blueprint-header filter,
//! non-code document demotion, and image attachment helpers.

use super::types::{AgentEvent, SourceRef};
use crate::ai::WebSource;
use crate::db::{DocumentHit, MessageHit};
use std::collections::HashSet;

fn is_blueprint_header_line(line: &str) -> bool {
    let norm = line
        .trim()
        .trim_matches(|c: char| matches!(c, '#' | '*' | '_' | ':' | ' '))
        .to_ascii_uppercase();
    norm == "EXECUTION BLUEPRINT"
}

/// Streaming pre-delivery filter (MiniMax Code §4.1): holds only the first output line until a
/// newline arrives (or until the prefix can no longer match `EXECUTION BLUEPRINT`), suppressing an
/// accidental echoed blueprint header LIVE during streaming as well as in persisted answers.
#[derive(Default)]
pub struct LeadingHeaderStripFilter {
    buf: String,
    settled: bool,
    trim_leading_ws_after_strip: bool,
}

impl LeadingHeaderStripFilter {
    pub fn push(&mut self, chunk: &str) -> String {
        if self.settled {
            if self.trim_leading_ws_after_strip {
                let trimmed = chunk.trim_start();
                if trimmed.is_empty() {
                    return String::new();
                }
                self.trim_leading_ws_after_strip = false;
                return trimmed.to_string();
            }
            return chunk.to_string();
        }
        self.buf.push_str(chunk);
        if let Some(nl) = self.buf.find('\n') {
            self.settled = true;
            let first = &self.buf[..nl];
            let rest = &self.buf[nl + 1..];
            if is_blueprint_header_line(first) {
                let trimmed = rest.trim_start();
                if trimmed.is_empty() {
                    self.trim_leading_ws_after_strip = true;
                    self.buf.clear();
                    return String::new();
                }
                let out = trimmed.to_string();
                self.buf.clear();
                return out;
            }
            return std::mem::take(&mut self.buf);
        }
        // Release immediately once line 1 clearly cannot be an `EXECUTION BLUEPRINT` header
        // so normal answers stream with zero added first-token latency.
        let norm_prefix = self
            .buf
            .trim_start()
            .trim_start_matches(|c: char| matches!(c, '#' | '*' | '_' | ' '))
            .to_ascii_uppercase();
        let target = "EXECUTION BLUEPRINT";
        let could_still_match = norm_prefix.is_empty()
            || target.starts_with(norm_prefix.trim_end_matches(|c: char| matches!(c, '*' | '_' | ':' | ' ')))
            || norm_prefix
                .trim_end_matches(|c: char| matches!(c, '*' | '_' | ':' | ' '))
                == target;
        if !could_still_match || self.buf.len() > 64 {
            self.settled = true;
            return std::mem::take(&mut self.buf);
        }
        String::new()
    }

    pub fn finish(&mut self) -> String {
        if self.settled {
            return String::new();
        }
        self.settled = true;
        let rem = std::mem::take(&mut self.buf);
        if is_blueprint_header_line(&rem) {
            String::new()
        } else {
            rem
        }
    }
}

/// Deterministic pre-delivery guard (MiniMax Code §4.1): strips an accidental echoed leading
/// `EXECUTION BLUEPRINT` header emitted by small local models without touching legitimate prose.
pub fn strip_leading_blueprint_echo(answer: &str) -> String {
    let mut rest = answer.trim_start();
    let check_line = rest.lines().next().unwrap_or("");
    if is_blueprint_header_line(check_line) {
        if let Some(nl) = rest.find('\n') {
            rest = rest[nl + 1..].trim_start();
        } else {
            return String::new();
        }
        return rest.to_string();
    }
    answer.to_string()
}

/// Deterministic pre-delivery citation repair (MiniMax Code §4.1): removes phantom bracketed
/// citation tags (`[D#]`, `[M#]`, `[W#]`) that do not map to any retrieved source while keeping
/// valid citations and surrounding prose intact.
pub fn strip_phantom_citations(
    answer: &str,
    local_sources: &[SourceRef],
    web_sources: &[WebSource],
) -> (String, Vec<String>) {
    let phantom = audit_grounded_citations(answer, local_sources, web_sources);
    if phantom.is_empty() {
        return (answer.to_string(), phantom);
    }
    let phantom_set: HashSet<&str> = phantom.iter().map(String::as_str).collect();
    let bytes = answer.as_bytes();
    let mut out = String::with_capacity(answer.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 3 < bytes.len() && matches!(bytes[i + 1], b'D' | b'M' | b'W') {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j < bytes.len() && bytes[j] == b']' {
                let cite = &answer[i + 1..j];
                if phantom_set.contains(cite) {
                    // Collapse an immediately preceding single space before punctuation (` [W1].` -> `.`).
                    if out.ends_with(' ')
                        && bytes
                            .get(j + 1)
                            .is_some_and(|b| matches!(b, b'.' | b',' | b';' | b':' | b')' | b'\n'))
                    {
                        out.pop();
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        let ch = answer[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, phantom)
}

fn query_has_code_intent(query: &str) -> bool {
    let l = query.to_ascii_lowercase();
    let has_code_ext = l
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '?' | '!' | '"' | '\'' | '(' | ')'))
        .any(|tok| {
            let t = tok.trim_end_matches('.');
            [
                ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".c", ".cpp", ".h", ".java",
                ".rb", ".sh", ".toml", ".yaml", ".yml", ".sql",
            ]
            .iter()
            .any(|ext| t.len() > ext.len() && t.ends_with(ext))
        });
    if has_code_ext {
        return true;
    }
    [
        "code",
        "codebase",
        "function",
        "struct",
        "module",
        "crate",
        "compile",
        "compiler",
        "cargo",
        "rust",
        "python",
        "typescript",
        "javascript",
        "git",
        "commit",
        "diff",
        "bug",
        "stacktrace",
        "refactor",
        "implementation",
        "repo",
        "repository",
        "omafind",
        "daemon",
        "sqlcipher",
        "fts5",
        "react",
        "harness",
    ]
    .iter()
    .any(|kw| {
        l.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .any(|w| w == *kw)
    })
}

fn is_code_doc(d: &DocumentHit) -> bool {
    if d.source_type == "code" {
        return true;
    }
    let p = d.path.to_ascii_lowercase();
    [
        ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".c", ".cpp", ".h", ".java", ".rb",
        ".sh",
    ]
    .iter()
    .any(|ext| p.ends_with(ext))
}

/// Demotes/prunes incidental source-code & test-fixture hits when answering a non-code query
/// that already matched prose documents or personal messages (MiniMax Code §3.1/§3.6: cut
/// irrelevant context tax before hydrating `[D1]` and prefilling on CPU).
pub(crate) fn demote_incidental_code_docs_for_non_code_query(
    query: &str,
    docs: &mut Vec<DocumentHit>,
    messages: &[MessageHit],
) {
    if docs.is_empty() || query_has_code_intent(query) {
        return;
    }
    let has_non_code_doc = docs.iter().any(|d| !is_code_doc(d));
    if has_non_code_doc || !messages.is_empty() {
        docs.retain(|d| !is_code_doc(d));
    }
}

/// Audits an assistant answer for phantom bracketed source citations (`[D#]`, `[M#]`, `[W#]`) that
/// do not correspond to any retrieved local or web source. Returns the deduplicated list of phantom
/// citation IDs (empty when all citations are grounded).
pub fn audit_grounded_citations(
    answer: &str,
    local_sources: &[SourceRef],
    web_sources: &[WebSource],
) -> Vec<String> {
    let mut valid: HashSet<String> = local_sources.iter().map(|s| s.cite.clone()).collect();
    for idx in 0..web_sources.len() {
        valid.insert(format!("W{}", idx + 1));
    }
    let bytes = answer.as_bytes();
    let mut phantom = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 3 < bytes.len() {
            let prefix = bytes[i + 1];
            if matches!(prefix, b'D' | b'M' | b'W') {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 2 && j < bytes.len() && bytes[j] == b']' {
                    let cite = &answer[i + 1..j];
                    if !valid.contains(cite) && !phantom.iter().any(|p| p == cite) {
                        phantom.push(cite.to_string());
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    phantom
}

/// Extracts existing local image file paths explicitly referenced in the user's raw query.
pub fn extract_explicit_image_paths(raw_query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = raw_query.chars().peekable();
    let mut tokens = Vec::new();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '"' || ch == '\'' {
            let q = ch;
            chars.next();
            let mut cur = String::new();
            for c in chars.by_ref() {
                if c == q {
                    break;
                }
                cur.push(c);
            }
            if !cur.is_empty() {
                tokens.push(cur);
            }
        } else {
            let mut cur = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                cur.push(c);
                chars.next();
            }
            tokens.push(cur);
        }
    }
    for tok in tokens {
        let trimmed =
            tok.trim_matches(|c: char| matches!(c, '`' | ',' | ';' | ')' | '(' | '?' | '!'));
        if !(trimmed.starts_with('/') || trimmed.starts_with("~/")) {
            continue;
        }
        let expanded = crate::paths::expand_home(trimmed);
        if expanded.is_file() && crate::extract::is_image_file(&expanded) {
            let canon = std::fs::canonicalize(&expanded)
                .unwrap_or(expanded)
                .to_string_lossy()
                .into_owned();
            if !out.contains(&canon) {
                out.push(canon);
                if out.len() >= 3 {
                    break;
                }
            }
        }
    }
    out
}

pub(super) fn collect_local_image_paths(docs: &[DocumentHit], explicit_imgs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for p in explicit_imgs {
        if !out.contains(p) {
            out.push(p.clone());
        }
    }
    for d in docs {
        let is_img = d.source_type == "image"
            || crate::extract::is_image_file(std::path::Path::new(&d.path));
        if is_img && !out.contains(&d.path) {
            out.push(d.path.clone());
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

pub(super) fn emit_attached_images<F>(on_event: &mut F, local_images: &[String], web_images: &[String])
where
    F: FnMut(AgentEvent),
{
    if !local_images.is_empty() || !web_images.is_empty() {
        on_event(AgentEvent::ImagesAttached {
            local_images: local_images.to_vec(),
            web_images: web_images.to_vec(),
        });
    }
}

pub(super) fn build_ui_image_note(local_img_count: usize, web_img_count: usize) -> Option<String> {
    if local_img_count == 0 && web_img_count == 0 {
        return None;
    }
    let origin_note = match (local_img_count > 0, web_img_count > 0) {
        (true, true) => format!(
            "{local_img_count} local image(s) and {web_img_count} web image(s) are already displayed visually above your text"
        ),
        (true, false) => format!(
            "{local_img_count} local image(s) are already displayed visually above your text"
        ),
        (false, true) => format!(
            "{web_img_count} web image(s) are already displayed visually above your text (0 local files matched — do NOT mention local files)"
        ),
        (false, false) => return None,
    };
    Some(format!(
        "\n\n[UI Display Note: {origin_note}. Clickable source links live in the collapsible Sources drawer below. Do NOT paste raw http/https URLs or markdown links, and do NOT claim you cannot display images. Write a crisp 2-4 line caption summarizing what is shown.]"
    ))
}

