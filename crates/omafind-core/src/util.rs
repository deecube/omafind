//! Common time, hashing, and hex utilities shared across `omafind`.

use rand::RngCore;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Formats a Unix epoch timestamp as `YYYY-MM-DD HH:MM` in the user's local timezone.
pub fn format_unix_local(ts: i64) -> String {
    if ts <= 0 {
        return "unknown date".into();
    }
    let raw = ts as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ptr = unsafe { libc::localtime_r(&raw, &mut tm) };
    if ptr.is_null() {
        return format!("ts:{ts}");
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min
    )
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

pub fn sha256_hex(raw: &str) -> String {
    sha256_bytes_hex(raw.as_bytes())
}

pub fn generate_random_hex(byte_len: usize) -> String {
    let mut bytes = vec![0u8; byte_len];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex_encode(&bytes)
}

pub fn is_valid_hex_key(key_hex: &str) -> bool {
    key_hex.len() == 64 && key_hex.bytes().all(|b| b.is_ascii_hexdigit())
}

/// UTF-8-safe newline byte framer for NDJSON / SSE HTTP streams.
///
/// Buffers raw TCP/TLS byte chunks until `b'\n'` (`0x0A`, which never appears inside
/// multi-byte UTF-8 sequences) before decoding UTF-8, preventing `U+FFFD` replacement
/// corruption when a multi-byte character straddles two network packets.
#[derive(Default)]
pub struct LineByteBuffer {
    buf: Vec<u8>,
}

impl LineByteBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_chunk(&mut self, bytes: &[u8], mut on_line: impl FnMut(&str)) {
        self.buf.extend_from_slice(bytes);
        let mut cursor = 0usize;
        while let Some(rel_nl) = self.buf[cursor..].iter().position(|&b| b == b'\n') {
            let nl_pos = cursor + rel_nl;
            let raw_line = &self.buf[cursor..nl_pos];
            let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if let Ok(s) = std::str::from_utf8(trimmed) {
                on_line(s);
            } else {
                let lossy = String::from_utf8_lossy(trimmed);
                on_line(&lossy);
            }
            cursor = nl_pos + 1;
        }
        if cursor > 0 {
            self.buf.drain(..cursor);
        }
    }

    pub fn finish(&mut self, mut on_line: impl FnMut(&str)) {
        if !self.buf.is_empty() {
            let trimmed = self.buf.strip_suffix(b"\r").unwrap_or(&self.buf);
            if let Ok(s) = std::str::from_utf8(trimmed) {
                if !s.trim().is_empty() {
                    on_line(s);
                }
            }
            self.buf.clear();
        }
    }
}

/// Strips optional surrounding ```` ```json ... ``` ```` or ```` ``` ... ``` ```` markdown fences.
pub fn strip_markdown_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end_matches("```").trim())
        .unwrap_or(trimmed)
}
