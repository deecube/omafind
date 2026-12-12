//! Append-only, secret-redacted JSONL audit log (`0600`).

use crate::paths::{audit_log_path, ensure_secure_dir, ensure_secure_file};
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;

pub fn append_audit(tool: &str, detail: &str) {
    let path = audit_log_path();
    if let Some(parent) = path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    let record = serde_json::json!({
        "ts": unix_secs(),
        "tool": tool,
        "detail": redact_secrets(detail),
    });
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&path)
    {
        let _ = writeln!(f, "{record}");
        let _ = ensure_secure_file(&path);
    }
}
