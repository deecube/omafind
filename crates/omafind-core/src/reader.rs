//! Policy-enforced, bounded document reader shared across CLI, daemon, and MCP.

use crate::extract::extract_document_text;
use crate::ipc::ReadDocumentPayload;
use crate::paths::expand_home;
use crate::policy::{PolicyMatcher, Sensitivity};
use crate::redact::{redact_secrets, wrap_untrusted};
use std::fs;
use std::path::Path;

pub fn read_document_safe(
    policy: &PolicyMatcher,
    raw_path: &str,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    allow_private: bool,
    wrap_as_untrusted: bool,
    max_file_size_mb: u64,
) -> Result<ReadDocumentPayload, String> {
    let expanded = expand_home(raw_path.trim());
    let path = fs::canonicalize(&expanded).unwrap_or(expanded);

    if policy.is_excluded(&path) {
        return Err(format!(
            "Access denied: '{}' is protected by security exclusion rules.",
            path.display()
        ));
    }

    if !policy.is_canon_within_roots(&path) && !allow_private {
        return Err(format!(
            "Access blocked: '{}' is outside configured omafind roots.",
            path.display()
        ));
    }

    let sensitivity = policy.sensitivity_for_canon(&path);
    if sensitivity == Sensitivity::PrivateLocal && !allow_private {
        return Err(format!(
            "Access blocked: '{}' is marked private_local (set allow_private or read locally).",
            path.display()
        ));
    }

    let extracted = extract_document_text(Path::new(&path), max_file_size_mb)?
        .ok_or_else(|| format!("Unsupported, binary, or empty file: {}", path.display()))?;

    let lines: Vec<&str> = extracted.text.lines().collect();
    let total_lines = lines.len();
    let start = start_line.unwrap_or(1).max(1);
    let char_budget = max_chars.unwrap_or(12_000).clamp(200, 32_000);

    let mut slice_buf = String::new();
    let mut char_count = 0usize;
    let mut cur_line = start;
    while cur_line <= total_lines {
        let line_text = lines[cur_line - 1];
        let line_chars = line_text.chars().count();
        let extra = if slice_buf.is_empty() { 0 } else { 1 };
        if !slice_buf.is_empty() && char_count + extra + line_chars > char_budget {
            break;
        }
        if !slice_buf.is_empty() {
            slice_buf.push('\n');
            char_count += 1;
        }
        slice_buf.push_str(line_text);
        char_count += line_chars;
        cur_line += 1;
        if char_count >= char_budget {
            break;
        }
    }
    let end_line = (cur_line - 1).max(start.min(total_lines));

    // `wrap_untrusted` already applies `redact_secrets` internally — avoid redacting twice.
    let final_body = if wrap_as_untrusted {
        wrap_untrusted("document", &path.to_string_lossy(), &slice_buf)
    } else {
        redact_secrets(&slice_buf)
    };

    Ok(ReadDocumentPayload {
        path: path.to_string_lossy().into_owned(),
        source_type: extracted.source_type.to_string(),
        sensitivity: sensitivity.as_str().to_string(),
        total_lines,
        start_line: start,
        end_line,
        content: final_body,
    })
}
