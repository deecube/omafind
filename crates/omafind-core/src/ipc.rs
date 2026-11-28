use crate::config::{ensure_secure_dir, ensure_secure_file, home_dir, state_dir, PolicyMatcher, Sensitivity};
use crate::db::{DocumentHit, IndexStats};
use crate::extract::extract_document_text;
use crate::redact::{redact_secrets, wrap_untrusted};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    Status,
    Reindex,
    SearchDocuments {
        query: String,
        path_prefix: Option<String>,
        file_types: Option<Vec<String>>,
        allow_private: bool,
        limit: usize,
    },
    ReadDocument {
        path: String,
        start_line: Option<usize>,
        max_chars: Option<usize>,
        allow_private: bool,
        wrap_untrusted: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReindexSummary {
    pub indexed: usize,
    pub skipped: usize,
    pub removed: usize,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadDocumentPayload {
    pub path: String,
    pub source_type: String,
    pub sensitivity: String,
    pub total_lines: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DaemonResponse {
    Ok,
    Status {
        pid: u32,
        stats: IndexStats,
        roots: Vec<String>,
    },
    Reindexed(ReindexSummary),
    SearchResults {
        hits: Vec<DocumentHit>,
    },
    DocumentContent(ReadDocumentPayload),
    Error {
        message: String,
    },
}

pub fn socket_path() -> PathBuf {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".cache"));
    runtime.join("omafind.sock")
}

pub fn audit_log_path() -> PathBuf {
    state_dir().join("audit.log")
}

pub fn append_audit(tool: &str, detail: &str) {
    let path = audit_log_path();
    if let Some(parent) = path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let record = serde_json::json!({
        "ts": ts,
        "tool": tool,
        "detail": redact_secrets(detail),
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{}", record);
        let _ = ensure_secure_file(&path);
    }
}

/// Verifies via kernel SO_PEERCRED that the connecting Unix-socket client runs
/// under the exact same UID as `omafind-d`.
pub fn verify_same_uid(stream: &UnixStream) -> bool {
    let Ok(cred) = stream.peer_cred() else {
        return false;
    };
    let my_uid = unsafe { libc::geteuid() };
    cred.uid() == my_uid
}

pub async fn send_ipc_request(req: &DaemonRequest) -> Result<DaemonResponse, String> {
    let sock = socket_path();
    let mut stream = UnixStream::connect(&sock)
        .await
        .map_err(|e| format!("Daemon offline ({}): {e}", sock.display()))?;

    let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .await
        .map_err(|e| format!("IPC write failed: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    let n = reader
        .read_line(&mut resp_line)
        .await
        .map_err(|e| format!("IPC read failed: {e}"))?;
    if n == 0 {
        return Err("Daemon closed IPC connection".into());
    }
    serde_json::from_str(&resp_line).map_err(|e| format!("Invalid IPC response: {e}"))
}

/// Safe bounded document reader shared between `omafind read` and MCP `omafind_read_document`.
pub fn read_document_safe(
    policy: &PolicyMatcher,
    raw_path: &str,
    start_line: Option<usize>,
    max_chars: Option<usize>,
    allow_private: bool,
    wrap_as_untrusted: bool,
    max_file_size_mb: u64,
) -> Result<ReadDocumentPayload, String> {
    let expanded = crate::config::expand_home(raw_path.trim());
    let path = fs::canonicalize(&expanded).unwrap_or(expanded);

    if policy.is_excluded(&path) {
        return Err(format!("Access denied: '{}' is protected by security exclusion rules.", path.display()));
    }

    let sensitivity = policy.sensitivity_for_path(&path);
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
    let mut cur_line = start;
    while cur_line <= total_lines {
        let line_text = lines[cur_line - 1];
        if !slice_buf.is_empty() && slice_buf.chars().count() + line_text.chars().count() + 1 > char_budget {
            break;
        }
        if !slice_buf.is_empty() {
            slice_buf.push('\n');
        }
        slice_buf.push_str(line_text);
        cur_line += 1;
        if slice_buf.chars().count() >= char_budget {
            break;
        }
    }
    let end_line = (cur_line - 1).max(start.min(total_lines));

    let scrubbed = redact_secrets(&slice_buf);
    let final_body = if wrap_as_untrusted {
        wrap_untrusted("document", &path.to_string_lossy(), &scrubbed)
    } else {
        scrubbed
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
