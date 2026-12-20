//! Declarative, composable Protocol (recipe) schema, hot-reloadable TOML loader,
//! deterministic trigger parser, and variable/date template engine.
//!
//! Each protocol lives as a single TOML file in `~/.config/omafind/protocols/<name>.toml`.
//! Routing, file paths, recipients, attachments, and `/ok` approval checkpoints are 100%
//! deterministic; optional `llm_draft` steps run strictly on-device via local Ollama.

use crate::paths::protocols_dir;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Accepts either a single string (`attachments = "$save.paths"`) or a list of strings
/// (`attachments = ["$save.paths", "~/Documents/form.pdf"]`) in protocol TOML files.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StringOrList {
    #[default]
    Empty,
    One(String),
    Many(Vec<String>),
}

impl StringOrList {
    pub fn as_slice_vec(&self) -> Vec<String> {
        match self {
            Self::Empty => Vec::new(),
            Self::One(s) => {
                if s.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![s.clone()]
                }
            }
            Self::Many(v) => v.clone(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::One(s) => s.trim().is_empty(),
            Self::Many(v) => v.is_empty(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolOp {
    SaveMedia,
    GetLatestThread,
    SearchMessages,
    SearchDocs,
    Template,
    LlmDraft,
    CreateEmailDraft,
    CreateWhatsappDraft,
    ApproveDraft,
    RunAction,
    Agy,
    Protocol,
}

impl ProtocolOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SaveMedia => "save_media",
            Self::GetLatestThread => "get_latest_thread",
            Self::SearchMessages => "search_messages",
            Self::SearchDocs => "search_docs",
            Self::Template => "template",
            Self::LlmDraft => "llm_draft",
            Self::CreateEmailDraft => "create_email_draft",
            Self::CreateWhatsappDraft => "create_whatsapp_draft",
            Self::ApproveDraft => "approve_draft",
            Self::RunAction => "run_action",
            Self::Agy => "agy",
            Self::Protocol => "protocol",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProtocolInputs {
    /// `"recent_batch"` (default: claim rolling unconsumed WhatsApp drop tray), `"none"`, or `"required"`.
    #[serde(default)]
    pub media: String,
    /// Media tray lookback window in minutes (default 15, clamped 1..120).
    #[serde(default = "default_tray_window_mins")]
    pub media_window_mins: u64,
}

fn default_tray_window_mins() -> u64 {
    15
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolStep {
    pub id: String,
    pub op: ProtocolOp,
    #[serde(default)]
    pub label: Option<String>,
    /// Target directory/path template for `save_media` (e.g. `~/Documents/Medical/KIRAN/{{date:%Y-%m-%d}}/`).
    #[serde(default)]
    pub dest: Option<String>,
    /// Whether `save_media` runs full OCR immediately (default `true`).
    #[serde(default = "default_true")]
    pub ocr: bool,
    /// Optional connector filter (`email` / `whatsapp`) for thread/message steps.
    #[serde(default)]
    pub connector: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub sender: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
    /// Prompt instruction for `llm_draft` or `agy`.
    #[serde(default)]
    pub instruction: Option<String>,
    /// Context references passed to `llm_draft` (e.g. `["$context.latest", "$save.ocr_summaries"]`).
    #[serde(default)]
    pub context: StringOrList,
    /// Static text template for `template` op.
    #[serde(default)]
    pub text: Option<String>,
    /// Pinned recipient list or verified thread reference (e.g. `["kiranpapv3@medybizpharma.com"]`).
    #[serde(default)]
    pub to: StringOrList,
    #[serde(default)]
    pub cc: StringOrList,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub attachments: StringOrList,
    /// Draft ID binding for `approve_draft` (e.g. `"$draft.id"`).
    #[serde(default)]
    pub draft_id: Option<String>,
    /// Allows WhatsApp swipe-reply revision instructions on the review card (default `true`).
    #[serde(default = "default_true")]
    pub allow_edit_reply: bool,
    /// Named action for `run_action`.
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub args: StringOrList,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub plan_only: bool,
    /// Nested sub-protocol name for `op = "protocol"`.
    #[serde(default)]
    pub protocol: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub triggers: Vec<String>,
    #[serde(default)]
    pub inputs: ProtocolInputs,
    #[serde(default)]
    pub steps: Vec<ProtocolStep>,
    /// Populated at load time with the canonical `.toml` file path.
    #[serde(default)]
    pub file_path: String,
}

impl ProtocolSpec {
    pub fn matches_name_or_trigger(&self, query: &str) -> bool {
        let needle = query.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return false;
        }
        if self.name.trim().eq_ignore_ascii_case(&needle) {
            return true;
        }
        self.triggers
            .iter()
            .any(|t| t.trim().eq_ignore_ascii_case(&needle))
    }

    pub fn validate(&self) -> Result<(), String> {
        let name = self.name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!(
                "Invalid protocol name `{name}` (use letters, digits, `-`, or `_`)."
            ));
        }
        if self.steps.is_empty() {
            return Err(format!("Protocol `{name}` must define at least one step."));
        }
        let mut seen = std::collections::HashSet::new();
        for s in &self.steps {
            let sid = s.id.trim();
            if sid.is_empty() {
                return Err(format!("Protocol `{name}` contains a step with empty `id`."));
            }
            if !seen.insert(sid.to_ascii_lowercase()) {
                return Err(format!("Protocol `{name}` has duplicate step id `{sid}`."));
            }
        }
        Ok(())
    }
}

/// Parses and validates a protocol TOML string using the exact loader schema rules.
pub fn validate_protocol_toml(raw: &str) -> Result<ProtocolSpec, String> {
    let spec: ProtocolSpec =
        toml::from_str(raw).map_err(|e| format!("TOML syntax error: {e}"))?;
    spec.validate()?;
    Ok(spec)
}

/// Durable persisted execution record stored in encrypted SQLCipher `protocol_runs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolRunRecord {
    pub run_id: String,
    pub protocol_name: String,
    pub trigger_text: String,
    /// `"running"` | `"awaiting_approval"` | `"completed"` | `"failed"` | `"cancelled"`
    pub status: String,
    pub current_step_idx: usize,
    pub step_outputs_json: String,
    pub trace_steps: Vec<String>,
    pub draft_id: Option<String>,
    pub challenge_code: Option<String>,
    pub wa_chat_jid: Option<String>,
    pub wa_review_msg_id: Option<String>,
    pub summary: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Parsed deterministic protocol trigger from WhatsApp, Desktop TUI, or CLI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolTrigger {
    List,
    Run {
        name: String,
        note: Option<String>,
        dry_run: bool,
    },
    /// `/p resume [run_id]` (alias `retry`) — retry a failed run from its failed step.
    Resume { run_id: Option<String> },
}

/// Parses both explicit slash syntax (`/p sunshine [note]`, `/protocol --dry-run sunshine`)
/// and deterministic natural phrases (`implement protocol sunshine [note]`, `run protocol sunshine`).
/// Returns `None` for ordinary notes/questions so personal messages never trigger protocols.
pub fn parse_protocol_trigger(raw: &str) -> Option<ProtocolTrigger> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with("//") {
        return None;
    }

    // 1. Explicit slash form: `/p ...` or `/protocol ...`
    if let Some(after_slash) = trimmed.strip_prefix('/') {
        let (verb, rest) = match after_slash.find(char::is_whitespace) {
            Some(idx) => (&after_slash[..idx], after_slash[idx..].trim()),
            None => (after_slash, ""),
        };
        if matches!(
            verb.to_ascii_lowercase().as_str(),
            "p" | "proto" | "protocol" | "protocols"
        ) {
            return Some(parse_protocol_args(rest));
        }
        return None;
    }

    // 2. Deterministic natural trigger phrases (optional polite prefix).
    let lower = trimmed.to_ascii_lowercase();
    let stripped_len = [
        "please implement protocol ",
        "please run protocol ",
        "please execute protocol ",
        "can you implement protocol ",
        "can you run protocol ",
        "implement protocol ",
        "run protocol ",
        "execute protocol ",
        "trigger protocol ",
    ]
    .iter()
    .find_map(|prefix| lower.starts_with(prefix).then_some(prefix.len()))?;

    let rest = trimmed[stripped_len..].trim();
    if rest.is_empty() {
        return Some(ProtocolTrigger::List);
    }
    Some(parse_protocol_args(rest))
}

/// True when a non-slash WhatsApp `Me (Self)` message matches a deterministic natural protocol
/// trigger (used to route control-plane commands cleanly without indexing them as personal notes).
pub fn is_natural_protocol_trigger(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.starts_with('/') && parse_protocol_trigger(trimmed).is_some()
}

fn parse_protocol_args(rest_raw: &str) -> ProtocolTrigger {
    let mut dry_run = false;
    let mut remaining = rest_raw.trim();
    while let Some(first) = remaining.split_whitespace().next() {
        match first {
            "--dry-run" | "--dry" | "-n" => {
                dry_run = true;
                remaining = remaining[first.len()..].trim_start();
            }
            _ => break,
        }
    }
    if remaining.is_empty()
        || remaining.eq_ignore_ascii_case("list")
        || remaining.eq_ignore_ascii_case("ls")
    {
        return ProtocolTrigger::List;
    }

    // Match multi-word protocol triggers (e.g. `"save drop"`) before falling back to splitting
    // on the first whitespace token, preferring the longest matching trigger.
    let loaded = load_all_protocols();
    let rem_lower = remaining.to_ascii_lowercase();
    let mut best_multi: Option<(String, usize)> = None;
    for spec in &loaded {
        for cand in std::iter::once(spec.name.as_str()).chain(spec.triggers.iter().map(String::as_str))
        {
            let c_trim = cand.trim();
            if !c_trim.contains(char::is_whitespace) {
                continue;
            }
            let c_low = c_trim.to_ascii_lowercase();
            if let Some(after) = rem_lower.strip_prefix(&c_low) {
                if after.is_empty() || after.starts_with(char::is_whitespace) {
                    let len = c_low.len();
                    if best_multi.as_ref().is_none_or(|(_, best_len)| len > *best_len) {
                        best_multi = Some((c_low, len));
                    }
                }
            }
        }
    }
    if let Some((matched_trigger, matched_len)) = best_multi {
        let tail = remaining[matched_len..].trim();
        let note = (!tail.is_empty()).then(|| tail.to_string());
        return ProtocolTrigger::Run {
            name: matched_trigger,
            note,
            dry_run,
        };
    }

    let (name_raw, tail) = match remaining.find(char::is_whitespace) {
        Some(idx) => (&remaining[..idx], remaining[idx..].trim()),
        None => (remaining, ""),
    };
    if name_raw.eq_ignore_ascii_case("resume") || name_raw.eq_ignore_ascii_case("retry") {
        let run_id = tail
            .split_whitespace()
            .next()
            .map(|s| s.trim_matches('`').to_string())
            .filter(|s| !s.is_empty());
        return ProtocolTrigger::Resume { run_id };
    }
    let name = name_raw
        .trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | '.' | ':' | '!' | '?'))
        .to_ascii_lowercase();
    if name.is_empty() {
        return ProtocolTrigger::List;
    }
    let note = (!tail.is_empty()).then(|| tail.to_string());
    ProtocolTrigger::Run {
        name,
        note,
        dry_run,
    }
}

/// Loads and validates all `.toml` protocol recipes from `dir` (sorted by name).
pub fn load_protocols_from_dir(dir: &Path) -> Vec<ProtocolSpec> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut specs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !e.eq_ignore_ascii_case("toml"))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        match toml::from_str::<ProtocolSpec>(&raw) {
            Ok(mut spec) => {
                spec.file_path = path.to_string_lossy().into_owned();
                if spec.validate().is_ok() {
                    specs.push(spec);
                }
            }
            Err(err) => {
                eprintln!(
                    "[omafind] Skipping invalid protocol {}: {err}",
                    path.display()
                );
            }
        }
    }
    specs.sort_by_key(|a| a.name.to_ascii_lowercase());
    specs
}

pub fn load_all_protocols() -> Vec<ProtocolSpec> {
    load_protocols_from_dir(&protocols_dir())
}

pub fn find_protocol(name_or_trigger: &str) -> Option<ProtocolSpec> {
    load_all_protocols()
        .into_iter()
        .find(|p| p.matches_name_or_trigger(name_or_trigger))
}

/// Resolves a `$step.field` or `step.field` lookup path against the protocol run's variable map.
pub fn lookup_var<'a>(vars: &'a HashMap<String, Value>, raw_key: &str) -> Option<&'a Value> {
    let key = raw_key.trim().trim_start_matches('$');
    if let Some(direct) = vars.get(key) {
        return Some(direct);
    }
    let mut parts = key.split('.');
    let root = parts.next()?;
    let mut cur = vars.get(root)?;
    for p in parts {
        cur = cur.get(p)?;
    }
    Some(cur)
}

fn value_to_inline_string(val: &Value) -> String {
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Array(arr) => arr
            .iter()
            .map(value_to_inline_string)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        Value::Object(_) => val.to_string(),
    }
}

fn format_local_strftime(ts_unix: i64, fmt: &str) -> String {
    let raw = ts_unix as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ptr = unsafe { libc::localtime_r(&raw, &mut tm) };
    if ptr.is_null() {
        return ts_unix.to_string();
    }
    let year = format!("{:04}", tm.tm_year + 1900);
    let month = format!("{:02}", tm.tm_mon + 1);
    let day = format!("{:02}", tm.tm_mday);
    let hour = format!("{:02}", tm.tm_hour);
    let min = format!("{:02}", tm.tm_min);
    let sec = format!("{:02}", tm.tm_sec);
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mon_name = months.get(tm.tm_mon.clamp(0, 11) as usize).copied().unwrap_or("Jan");

    fmt.replace("%Y", &year)
        .replace("%m", &month)
        .replace("%d", &day)
        .replace("%b", mon_name)
        .replace("%H", &hour)
        .replace("%M", &min)
        .replace("%S", &sec)
}

/// True only for variable references like `$save.paths` or `$note` (ASCII alpha/underscore
/// immediately after `$`), never currency literals like `$500` or `$19.99`.
fn is_var_reference(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('$') else {
        return false;
    };
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// Renders a protocol string template supporting:
/// - Whole-string `$step.field` references (e.g. `body = "$compose.body"`)
/// - Inline `{{step.field}}` placeholders
/// - Local date/time tokens: `{{date}}` (`YYYY-MM-DD`), `{{date:%Y-%m-%d}}`, `{{time}}` (`HH:MM`)
pub fn render_template(tpl: &str, vars: &HashMap<String, Value>, now_unix: i64) -> String {
    let trimmed = tpl.trim();
    if is_var_reference(trimmed) && !trimmed.contains("{{") {
        return lookup_var(vars, trimmed)
            .map(value_to_inline_string)
            .unwrap_or_default();
    }

    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            out.push_str(&rest[open..]);
            return out;
        };
        let expr = after_open[..close].trim();
        let resolved = if expr == "date" {
            format_local_strftime(now_unix, "%Y-%m-%d")
        } else if let Some(fmt) = expr.strip_prefix("date:") {
            format_local_strftime(now_unix, fmt.trim())
        } else if expr == "time" {
            format_local_strftime(now_unix, "%H:%M")
        } else if let Some(fmt) = expr.strip_prefix("time:") {
            format_local_strftime(now_unix, fmt.trim())
        } else {
            lookup_var(vars, expr)
                .map(value_to_inline_string)
                .unwrap_or_default()
        };
        out.push_str(&resolved);
        rest = &after_open[close + 2..];
    }
    out.push_str(rest);
    out
}

/// Resolves a `StringOrList` field against protocol variables, expanding JSON array bindings
/// (e.g. `attachments = "$save.paths"` -> `vec!["/path/a.jpg", "/path/b.pdf"]`).
pub fn resolve_string_list(
    list: &StringOrList,
    vars: &HashMap<String, Value>,
    now_unix: i64,
) -> Vec<String> {
    let mut out = Vec::new();
    for raw in list.as_slice_vec() {
        let trimmed = raw.trim();
        let maybe_array_key = if is_var_reference(trimmed) {
            Some(trimmed)
        } else {
            trimmed
                .strip_prefix("{{")
                .and_then(|s| s.strip_suffix("}}"))
                .map(str::trim)
        };
        if let Some(key) = maybe_array_key {
            if let Some(Value::Array(arr)) = lookup_var(vars, key) {
                for item in arr {
                    let s = value_to_inline_string(item);
                    if !s.trim().is_empty() {
                        out.push(s);
                    }
                }
                continue;
            }
        }
        let rendered = render_template(trimmed, vars, now_unix);
        if !rendered.trim().is_empty() {
            out.push(rendered);
        }
    }
    out
}

/// Generates a clean starter protocol recipe for `omafind protocol new <name>`.
pub fn scaffold_protocol_toml(name: &str) -> String {
    let slug: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let clean = if slug.is_empty() {
        "custom".to_string()
    } else {
        slug
    };
    format!(
        r#"name = "{clean}"
description = "Describe what protocol {clean} automates"
triggers = ["{clean}"]

[inputs]
media = "recent_batch"
media_window_mins = 15

[[steps]]
id = "save"
op = "save_media"
label = "Archive dropped attachments"
dest = "~/Documents/{clean}/{{{{date:%Y-%m-%d}}}}/"
ocr = true

[[steps]]
id = "compose"
op = "template"
label = "Format summary"
text = "Archived {{{{save.count}}}} file(s) to {{{{save.dir}}}}: {{{{save.filenames}}}}"
"#
    )
}

/// Generates a safe starter protocol recipe in `dir` when `dir` does not exist yet
/// (used on first setup so `/protocols` ships with a concrete editable example).
pub fn ensure_starter_protocol_in_dir_if_missing(dir: &Path) -> Result<Option<PathBuf>, String> {
    if dir.exists() {
        return Ok(None);
    }
    crate::paths::ensure_secure_dir(dir)
        .map_err(|e| format!("Failed creating protocols directory: {e}"))?;
    let path = dir.join("archive-drop.toml");
    let body = r#"# Starter Composable Protocol — edit or duplicate via `omafind protocol edit archive-drop`
name = "archive-drop"
description = "Save dropped WhatsApp images/PDFs into ~/Documents/Inbox/<YYYY-MM-DD>/ with OCR"
triggers = ["archive-drop", "save drop"]

[inputs]
media = "recent_batch"
media_window_mins = 15

[[steps]]
id = "save"
op = "save_media"
label = "Archive dropped attachments"
dest = "~/Documents/Inbox/{{date:%Y-%m-%d}}/"
ocr = true

[[steps]]
id = "compose"
op = "template"
label = "Format confirmation summary"
text = "Archived {{save.count}} file(s) into {{save.dir}}: {{save.filenames}}"
"#;
    fs::write(&path, body).map_err(|e| format!("Failed writing {}: {e}", path.display()))?;
    Ok(Some(path))
}

/// Seeds the starter `archive-drop.toml` recipe on first setup if `~/.config/omafind/protocols`
/// has not been created yet.
pub fn ensure_starter_protocol_if_missing() -> Result<Option<PathBuf>, String> {
    ensure_starter_protocol_in_dir_if_missing(&protocols_dir())
}

/// Writes a starter protocol file to `~/.config/omafind/protocols/<name>.toml` if not present.
pub fn write_protocol_scaffold(name: &str) -> Result<PathBuf, String> {
    let dir = protocols_dir();
    crate::paths::ensure_secure_dir(&dir)
        .map_err(|e| format!("Failed creating protocols directory: {e}"))?;
    let slug: String = name
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect::<String>()
        .to_ascii_lowercase();
    if slug.is_empty() {
        return Err("Protocol name must contain letters or digits.".into());
    }
    let path = dir.join(format!("{slug}.toml"));
    if path.exists() {
        return Ok(path);
    }
    fs::write(&path, scaffold_protocol_toml(&slug))
        .map_err(|e| format!("Failed writing {}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_protocol_resume_and_retry() {
        assert_eq!(
            parse_protocol_trigger("/p resume"),
            Some(ProtocolTrigger::Resume { run_id: None })
        );
        assert_eq!(
            parse_protocol_trigger("/p retry `prun_abc123`"),
            Some(ProtocolTrigger::Resume {
                run_id: Some("prun_abc123".into())
            })
        );
        assert_eq!(
            parse_protocol_trigger("run protocol resume prun_x"),
            Some(ProtocolTrigger::Resume {
                run_id: Some("prun_x".into())
            })
        );
    }

    #[test]
    fn parses_slash_and_natural_protocol_triggers_strictly() {
        assert_eq!(
            parse_protocol_trigger("/p sunshine"),
            Some(ProtocolTrigger::Run {
                name: "sunshine".into(),
                note: None,
                dry_run: false,
            })
        );
        assert_eq!(
            parse_protocol_trigger("/protocol --dry-run sunshine December infusion"),
            Some(ProtocolTrigger::Run {
                name: "sunshine".into(),
                note: Some("December infusion".into()),
                dry_run: true,
            })
        );
        assert_eq!(
            parse_protocol_trigger("implement protocol sunshine next infusion on Dec 15"),
            Some(ProtocolTrigger::Run {
                name: "sunshine".into(),
                note: Some("next infusion on Dec 15".into()),
                dry_run: false,
            })
        );
        assert_eq!(
            parse_protocol_trigger("Please run protocol sunshine."),
            Some(ProtocolTrigger::Run {
                name: "sunshine".into(),
                note: None,
                dry_run: false,
            })
        );
        assert_eq!(parse_protocol_trigger("/p list"), Some(ProtocolTrigger::List));
        // Ordinary personal notes must NEVER trigger a protocol!
        assert_eq!(parse_protocol_trigger("Buy sunshine oranges"), None);
        assert_eq!(
            parse_protocol_trigger("// implement protocol sunshine"),
            None
        );
    }

    #[test]
    fn resolves_templates_dates_and_array_bindings_cleanly() {
        let mut vars = HashMap::new();
        vars.insert(
            "save".into(),
            json!({
                "dir": "~/Documents/Medical/KIRAN/2026-12-10/",
                "paths": ["/tmp/a.jpg", "/tmp/b.pdf"],
                "filenames": ["a.jpg", "b.pdf"],
                "count": 2
            }),
        );
        vars.insert(
            "context".into(),
            json!({
                "subject": "SPS1861314 Keytruda InJ PAP Order Details"
            }),
        );

        let dest = render_template("~/Documents/Medical/KIRAN/{{date:%Y-%m-%d}}/", &vars, 1_700_000_000);
        assert!(dest.starts_with("~/Documents/Medical/KIRAN/2023-11-"));
        assert_eq!(
            render_template("Re: {{context.subject}} ({{save.count}} files: {{save.filenames}})", &vars, 1_700_000_000),
            "Re: SPS1861314 Keytruda InJ PAP Order Details (2 files: a.jpg, b.pdf)"
        );

        let atts = resolve_string_list(
            &StringOrList::One("$save.paths".into()),
            &vars,
            1_700_000_000,
        );
        assert_eq!(atts, vec!["/tmp/a.jpg".to_string(), "/tmp/b.pdf".to_string()]);
    }

    #[test]
    fn parses_sunshine_toml_recipe_and_validates_steps() {
        let raw = r#"
name = "sunshine"
description = "Archive KIRAN files by date and draft PAPv3 submission email"
triggers = ["sunshine", "kiran"]

[inputs]
media = "recent_batch"
media_window_mins = 15

[[steps]]
id = "save"
op = "save_media"
dest = "~/Documents/Medical/KIRAN/{{date:%Y-%m-%d}}/"
ocr = true

[[steps]]
id = "context"
op = "get_latest_thread"
connector = "email"
query = "KIRAN papv3"

[[steps]]
id = "compose"
op = "llm_draft"
instruction = "Draft a concise email with the attached files."
context = ["$context.latest", "$save.ocr_summaries"]

[[steps]]
id = "draft"
op = "create_email_draft"
to = ["kiranpapv3@medybizpharma.com"]
subject = "Re: {{context.subject}}"
body = "$compose.body"
attachments = "$save.paths"

[[steps]]
id = "review"
op = "approve_draft"
draft_id = "$draft.id"
allow_edit_reply = true
"#;
        let spec: ProtocolSpec = toml::from_str(raw).expect("parse sunshine toml");
        spec.validate().expect("valid spec");
        assert!(spec.matches_name_or_trigger("SUNSHINE"));
        assert!(spec.matches_name_or_trigger("kiran"));
        assert_eq!(spec.steps.len(), 5);
        assert_eq!(spec.steps[0].op, ProtocolOp::SaveMedia);
        assert_eq!(spec.steps[4].op, ProtocolOp::ApproveDraft);
    }

    #[test]
    fn starter_protocol_seeds_only_when_directory_missing() {
        let dir = std::env::temp_dir().join(format!(
            "omafind_proto_seed_{}_{}",
            std::process::id(),
            crate::util::unix_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        let created = ensure_starter_protocol_in_dir_if_missing(&dir)
            .expect("seed starter")
            .expect("created path");
        assert!(created.is_file());
        let loaded = load_protocols_from_dir(&dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "archive-drop");

        // Deleting all user files keeps the existing dir empty instead of resurrecting starter.
        fs::remove_file(&created).expect("remove starter");
        assert!(ensure_starter_protocol_in_dir_if_missing(&dir)
            .expect("second call")
            .is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_template_preserves_currency_literals() {
        let vars = HashMap::new();
        assert_eq!(render_template("$500", &vars, 0), "$500");
        assert_eq!(render_template("$19.99", &vars, 0), "$19.99");
        assert_eq!(render_template("$missing.var", &vars, 0), "");
    }
}
