//! WhatsApp `/save` & `/drop` media-to-workstation executor.
//!
//! Security & reliability invariants:
//! 1. **Zero Traversal / Zero Secret Overwrite:** Rejects `..` components, strips all path
//!    separators from sender-provided filenames, and hard-blocks `state.policy.is_excluded(&dest)`
//!    (`.ssh`, `.gnupg`, `.aws`, `.git`, `.env*`, `*.pem`, `*.key`, etc.).
//! 2. **Tiered Auto-Save vs `/ok <CODE>` Gate:** Saving into any configured indexed root,
//!    `~/Downloads`, or `~/Pictures` without overwriting an existing file runs immediately
//!    (with collision-safe `-2`/`-3` suffixing); saving outside those roots OR passing
//!    `--overwrite` on an existing file requires a 2-step `/ok <CODE>` confirmation.
//! 3. **Atomic Write + Instant Indexing:** Downloads via `WaSender::download_media` (AES-CBC +
//!    HMAC-SHA256 verified, 100 MiB cap), writes to `<dest>.omafind.tmp.<rand>` then renames
//!    atomically, computes SHA-256, and calls `crate::indexer::index_file` so the saved image or
//!    document is immediately searchable in `/search` and Chat!

use super::gate::PendingAction;
use super::{
    audit_cc, notify_desktop, send_cc_reply, update_audit_entry, AuditUpdate,
};
use crate::state::DaemonState;
use omafind_connectors::whatsapp::{SelfCommandEnvelope, WaMediaKind, WaMediaRef};
use omafind_core::paths::{expand_home, home_dir};
use omafind_core::policy::PolicyMatcher;
use omafind_core::util::{format_unix_local, generate_random_hex, sha256_bytes_hex, unix_secs};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_SAVE_DIR_REL: &str = "Downloads/omafind";
const RECENT_SELF_MEDIA_WINDOW_SECS: i64 = 300;

/// Maps common MIME types to clean file extensions when WhatsApp omits `file_name`
/// (e.g. compressed photos, voice notes, stickers, or generic documents).
pub(crate) fn ext_for_mime(mime: Option<&str>, kind: WaMediaKind) -> &'static str {
    let clean = mime
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match clean.as_str() {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/png" => "png",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        "application/pdf" => "pdf",
        "text/plain" => "txt",
        "text/markdown" => "md",
        "text/csv" => "csv",
        "application/json" => "json",
        "application/zip" => "zip",
        "application/x-tar" => "tar",
        "application/gzip" => "gz",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "audio/ogg" => "ogg",
        "audio/mpeg" => "mp3",
        "audio/mp4" | "audio/m4a" => "m4a",
        "audio/wav" => "wav",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation" => "pptx",
        _ => kind.default_ext(),
    }
}

/// Strips directory separators, traversal segments, and control characters from a sender filename.
pub(crate) fn sanitize_filename(raw: &str) -> Option<String> {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim();
    let cleaned: String = base
        .chars()
        .filter(|&c| !c.is_control() && c != '/' && c != '\\' && c != '\0')
        .collect();
    let trimmed = cleaned.trim().trim_start_matches('.');
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return None;
    }
    Some(trimmed.chars().take(180).collect())
}

fn default_filename_for_media(media: &WaMediaRef, ts_unix: i64) -> String {
    if let Some(clean) = media.file_name.as_deref().and_then(sanitize_filename) {
        return clean;
    }
    let ext = ext_for_mime(media.mime_type.as_deref(), media.kind);
    let stamp = format_unix_local(ts_unix)
        .replace(' ', "-")
        .replace(':', "");
    format!("wa-{}-{stamp}.{ext}", media.kind.as_str())
}

fn contains_parent_traversal(p: &Path) -> bool {
    p.components().any(|c| matches!(c, Component::ParentDir))
}

fn looks_like_file_path(raw: &str, expanded: &Path) -> bool {
    if raw.ends_with('/') || expanded.is_dir() {
        return false;
    }
    expanded
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let trimmed = name.trim_start_matches('.');
            trimmed.contains('.')
        })
}

/// Collision-safe filename deduplication (`diagram.png` -> `diagram-2.png`, `diagram-3.png`).
pub(crate) fn deduplicate_path(path: &Path) -> PathBuf {
    if !path.exists() {
        return path.to_path_buf();
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let ext = path.extension().and_then(|e| e.to_str());
    for n in 2..=9999 {
        let candidate_name = match ext {
            Some(e) if !e.is_empty() => format!("{stem}-{n}.{e}"),
            _ => format!("{stem}-{n}"),
        };
        let cand = parent.join(candidate_name);
        if !cand.exists() {
            return cand;
        }
    }
    let rand = generate_random_hex(4);
    let fallback_name = match ext {
        Some(e) if !e.is_empty() => format!("{stem}-{rand}.{e}"),
        _ => format!("{stem}-{rand}"),
    };
    parent.join(fallback_name)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedSaveTarget {
    pub path: PathBuf,
    pub requires_confirm: bool,
    pub reason: Option<String>,
}

/// Resolves and validates a `/save` destination path against traversal, secret exclusions,
/// auto-save root boundaries, and collision rules.
pub(crate) fn resolve_save_target(
    dest_arg: Option<&str>,
    overwrite: bool,
    media: &WaMediaRef,
    policy: &PolicyMatcher,
    default_base_dir: &Path,
    ts_unix: i64,
) -> Result<ResolvedSaveTarget, String> {
    let fallback_name = default_filename_for_media(media, ts_unix);
    let raw_target = match dest_arg.map(str::trim).filter(|s| !s.is_empty()) {
        None => default_base_dir.join(&fallback_name),
        Some(raw) => {
            let raw_path = Path::new(raw);
            if contains_parent_traversal(raw_path) {
                return Err("Refused destination path containing `..` parent traversal.".into());
            }
            let expanded = if raw.starts_with('~') || raw_path.is_absolute() {
                expand_home(raw)
            } else {
                // Relative paths resolve cleanly under `~/...` so `/save Pictures/receipts`
                // and `/save ~/Pictures/receipts` both work ergonomically from a phone!
                home_dir().join(raw)
            };
            if contains_parent_traversal(&expanded) {
                return Err("Refused destination path containing `..` parent traversal.".into());
            }
            if looks_like_file_path(raw, &expanded) {
                let parent = expanded
                    .parent()
                    .ok_or_else(|| "Invalid destination file path.".to_string())?;
                let fname = expanded
                    .file_name()
                    .and_then(|s| s.to_str())
                    .and_then(sanitize_filename)
                    .ok_or_else(|| "Destination filename is invalid.".to_string())?;
                parent.join(fname)
            } else {
                expanded.join(&fallback_name)
            }
        }
    };

    // Walk up to the nearest existing ancestor to canonicalize symlinks, then re-attach tail.
    let normalized = canonicalize_with_nonexistent_tail(&raw_target)?;

    if policy.is_excluded(&normalized)
        || normalized.parent().is_some_and(|p| policy.is_excluded(p))
    {
        return Err(format!(
            "Blocked by omafind security policy: `{}` matches an excluded sensitive path (e.g. `.ssh`, `.gnupg`, `.aws`, `.git`, `.env`, keys).",
            normalized.display()
        ));
    }

    let final_path = if overwrite {
        normalized
    } else {
        deduplicate_path(&normalized)
    };

    let will_overwrite = overwrite && final_path.exists();
    let in_trusted_root = is_within_auto_save_roots(&final_path, policy);

    let (requires_confirm, reason) = if will_overwrite {
        (
            true,
            Some("Overwriting an existing file requires `/ok` confirmation.".into()),
        )
    } else if !in_trusted_root {
        (
            true,
            Some(
                "Destination is outside configured omafind roots (`~/Downloads`, `~/Pictures`, indexed folders)."
                    .into(),
            ),
        )
    } else {
        (false, None)
    };

    Ok(ResolvedSaveTarget {
        path: final_path,
        requires_confirm,
        reason,
    })
}

fn canonicalize_with_nonexistent_tail(path: &Path) -> Result<PathBuf, String> {
    let mut missing_tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        missing_tail.push(name.to_os_string());
        if !cur.pop() {
            break;
        }
    }
    let mut base = if cur.exists() {
        fs::canonicalize(&cur).map_err(|e| format!("Failed resolving destination directory: {e}"))?
    } else {
        cur
    };
    for part in missing_tail.into_iter().rev() {
        base.push(part);
    }
    Ok(base)
}

fn is_within_auto_save_roots(path: &Path, policy: &PolicyMatcher) -> bool {
    let home = home_dir();
    let mut allowed: Vec<PathBuf> = policy
        .resolved_roots()
        .iter()
        .map(|(root, _)| root.clone())
        .collect();
    for std_dir in ["Downloads", "Pictures", "Documents"] {
        let p = home.join(std_dir);
        allowed.push(fs::canonicalize(&p).unwrap_or(p));
    }
    allowed.iter().any(|root| path.starts_with(root))
}

fn resolve_envelope_media(state: &DaemonState, env: &SelfCommandEnvelope) -> Option<WaMediaRef> {
    if let Some(ref m) = env.media {
        return Some(m.clone());
    }
    if let Some(ref qm) = env.quoted_media {
        return Some(qm.clone());
    }
    if let Some(ref sid) = env.quoted_stanza_id {
        if let Ok(db) = state.db_reader.lock() {
            if let Ok(Some(raw)) = db.get_kv(&format!("wa_media:{sid}")) {
                if let Ok(parsed) = serde_json::from_str::<WaMediaRef>(&raw) {
                    return Some(parsed);
                }
            }
        }
    }
    // Convenience fallback: if the user sent a media bubble to `Me (Self)` within the last 5 min
    // and then typed `/save <dir>` as the very next message without swipe-replying, use it!
    if let Ok(db) = state.db_reader.lock() {
        if let Ok(Some(raw)) = db.get_kv("wa_media_last_self") {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                let sent_at = val.get("sent_at").and_then(|v| v.as_i64()).unwrap_or(0);
                if unix_secs().saturating_sub(sent_at) <= RECENT_SELF_MEDIA_WINDOW_SECS {
                    if let Some(mval) = val.get("media") {
                        if let Ok(parsed) = serde_json::from_value::<WaMediaRef>(mval.clone()) {
                            return Some(parsed);
                        }
                    }
                }
            }
        }
    }
    None
}

fn format_bytes(n: u64) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{:.2} MB", n as f64 / (1024.0 * 1024.0))
    }
}

fn display_tilde(path: &Path) -> String {
    let home = home_dir();
    if let Ok(rel) = path.strip_prefix(&home) {
        format!("~/{}", rel.display())
    } else {
        path.display().to_string()
    }
}

pub(super) async fn handle_save_media_request(
    state: &Arc<DaemonState>,
    env: &SelfCommandEnvelope,
    dest: Option<&str>,
    overwrite: bool,
    started: Instant,
) {
    let jid = &env.self_chat_jid;
    let Some(media) = resolve_envelope_media(state, env) else {
        let sent = send_cc_reply(
            state,
            jid,
            "save",
            "No attached or quoted WhatsApp image/file found.\n\n• Attach an image/file with caption `/save ~/Pictures/diagrams`\n• Or swipe-reply `/save ~/Documents/receipts` on an earlier media message\n• Bare `/save` stores into `~/Downloads/omafind/`",
        )
        .await;
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "failed",
                trace_note: Some("No media attachment attached or quoted"),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    };

    let default_dir = home_dir().join(DEFAULT_SAVE_DIR_REL);
    let target = match resolve_save_target(
        dest,
        overwrite,
        &media,
        &state.policy,
        &default_dir,
        if env.sent_at > 0 { env.sent_at } else { unix_secs() },
    ) {
        Ok(t) => t,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "save blocked", &err).await;
            update_audit_entry(
                state,
                &env.message_id,
                AuditUpdate {
                    status: "failed",
                    trace_note: Some(&err),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
            return;
        }
    };

    if target.requires_confirm {
        let summary = format!(
            "Save {} ({}) -> {}",
            media.kind.as_str(),
            format_bytes(media.file_length),
            display_tilde(&target.path)
        );
        let code = state.command_centre.gate.issue_challenge(
            &env.message_id,
            unix_secs(),
            state.config.remote.confirm_ttl_secs,
            summary.clone(),
            PendingAction::SaveMedia {
                media,
                dest_path: target.path.clone(),
                overwrite,
            },
        );
        let ttl = state.config.remote.confirm_ttl_secs.clamp(30, 3600);
        let reason_line = target.reason.as_deref().unwrap_or("Confirmation required.");
        let msg = format!(
            "**Confirm file save**\nDestination: `{}`\nNote: {reason_line}\n\nReply `/ok {code}` (or swipe-reply `ok`) within {ttl}s, or `/cancel {code}`.",
            display_tilde(&target.path)
        );
        let sent = send_cc_reply(state, jid, "confirm required", &msg).await;
        notify_desktop(state, "normal", "omafind · Confirm WhatsApp Save", &summary);
        update_audit_entry(
            state,
            &env.message_id,
            AuditUpdate {
                status: "awaiting_confirm",
                trace_note: Some(&format!("Issued save challenge {code}: {summary}")),
                challenge_code: Some(&code),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    }

    execute_save_media(state, &env.message_id, jid, &media, &target.path, overwrite, started).await;
}

pub(super) async fn execute_save_media(
    state: &Arc<DaemonState>,
    audit_id: &str,
    jid: &str,
    media: &WaMediaRef,
    dest_path: &Path,
    overwrite: bool,
    started: Instant,
) {
    let dl_note = format!(
        "Downloading encrypted WhatsApp {} ({})",
        media.kind.as_str(),
        format_bytes(media.file_length)
    );
    update_audit_entry(
        state,
        audit_id,
        AuditUpdate {
            status: "running",
            trace_note: Some(&dl_note),
            ..Default::default()
        },
    );

    let bytes = match state.wa_sender.download_media(media).await {
        Ok(b) => b,
        Err(err) => {
            let sent = send_cc_reply(state, jid, "save error", &err).await;
            update_audit_entry(
                state,
                audit_id,
                AuditUpdate {
                    status: "failed",
                    trace_note: Some(&err),
                    response_text: Some(&sent),
                    elapsed_ms: Some(started.elapsed().as_millis() as u64),
                    ..Default::default()
                },
            );
            return;
        }
    };

    let final_path = if overwrite {
        dest_path.to_path_buf()
    } else {
        deduplicate_path(dest_path)
    };
    let Some(parent) = final_path.parent() else {
        let err = "Invalid destination path (missing parent directory).";
        let sent = send_cc_reply(state, jid, "save error", err).await;
        update_audit_entry(
            state,
            audit_id,
            AuditUpdate {
                status: "failed",
                trace_note: Some(err),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    };

    if let Err(err) = fs::create_dir_all(parent) {
        let msg = format!("Failed creating directory `{}`: {err}", display_tilde(parent));
        let sent = send_cc_reply(state, jid, "save error", &msg).await;
        update_audit_entry(
            state,
            audit_id,
            AuditUpdate {
                status: "failed",
                trace_note: Some(&msg),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    }

    let tmp_name = format!(
        ".{}.omafind.tmp.{}",
        final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("drop"),
        generate_random_hex(4)
    );
    let tmp_path = parent.join(tmp_name);
    if let Err(err) = fs::write(&tmp_path, &bytes).and_then(|_| fs::rename(&tmp_path, &final_path)) {
        let _ = fs::remove_file(&tmp_path);
        let msg = format!("Failed writing `{}`: {err}", display_tilde(&final_path));
        let sent = send_cc_reply(state, jid, "save error", &msg).await;
        update_audit_entry(
            state,
            audit_id,
            AuditUpdate {
                status: "failed",
                trace_note: Some(&msg),
                response_text: Some(&sent),
                elapsed_ms: Some(started.elapsed().as_millis() as u64),
                ..Default::default()
            },
        );
        return;
    }

    let sha_short: String = sha256_bytes_hex(&bytes).chars().take(12).collect();
    let size_label = format_bytes(bytes.len() as u64);

    // Index immediately in blocking pool so images (with OCR) and documents are searchable right away!
    let st_idx = Arc::clone(state);
    let path_idx = final_path.clone();
    let indexed_now = tokio::task::spawn_blocking(move || {
        matches!(
            crate::indexer::index_file(&st_idx, &path_idx),
            Ok(crate::indexer::IndexFileOutcome::Indexed)
        )
    })
    .await
    .unwrap_or(false);
    if indexed_now {
        state.notify_update("whatsapp_save");
    }

    let tilde_path = display_tilde(&final_path);
    let idx_tag = if indexed_now {
        " · indexed for search"
    } else {
        ""
    };
    let reply = format!(
        "**Saved {}**\nPath: `{tilde_path}`\nSize: {size_label} · SHA-256: `{sha_short}`{idx_tag}",
        media.kind.as_str()
    );
    let sent = send_cc_reply(state, jid, "saved", &reply).await;
    audit_cc(
        state,
        "remote_save_media",
        &format!(
            "kind={} size={} sha256={} path={}",
            media.kind.as_str(),
            bytes.len(),
            sha_short,
            final_path.display()
        ),
    );
    notify_desktop(
        state,
        "low",
        "omafind · Saved WhatsApp File",
        &format!("{tilde_path} ({size_label})"),
    );
    update_audit_entry(
        state,
        audit_id,
        AuditUpdate {
            status: "completed",
            trace_note: Some(&format!("Saved {size_label} to {tilde_path}{idx_tag}")),
            response_text: Some(&sent),
            elapsed_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use omafind_core::config::OmafindConfig;

    fn sample_media(kind: WaMediaKind, mime: Option<&str>, name: Option<&str>) -> WaMediaRef {
        WaMediaRef {
            kind,
            direct_path: "/v/t62.7118-24/12345".into(),
            media_key: vec![1, 2, 3, 4],
            file_sha256: vec![5, 6, 7, 8],
            file_enc_sha256: vec![9, 10, 11, 12],
            file_length: 4096,
            mime_type: mime.map(ToString::to_string),
            file_name: name.map(ToString::to_string),
        }
    }

    #[test]
    fn resolves_default_explicit_and_sanitized_destinations_safely() {
        let cfg = OmafindConfig::default();
        let policy = PolicyMatcher::from_config(&cfg).expect("policy");
        let tmp_root = std::env::temp_dir().join(format!("omafind_save_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_root);

        // 1. Default save target uses sanitized filename + MIME extension
        let img = sample_media(WaMediaKind::Image, Some("image/png"), None);
        let res = resolve_save_target(None, false, &img, &policy, &tmp_root, 1_700_000_000)
            .expect("default save target");
        assert!(res.path.starts_with(&tmp_root));
        assert_eq!(res.path.extension().and_then(|e| e.to_str()), Some("png"));

        // 2. Malicious sender filename with directory traversal is stripped to basename
        let doc = sample_media(
            WaMediaKind::Document,
            Some("application/pdf"),
            Some("../../.bashrc/report.pdf"),
        );
        let res_doc = resolve_save_target(None, false, &doc, &policy, &tmp_root, 1_700_000_000)
            .expect("sanitized doc target");
        assert_eq!(
            res_doc.path.file_name().and_then(|n| n.to_str()),
            Some("report.pdf")
        );

        // 3. Path traversal in user destination is rejected
        assert!(resolve_save_target(
            Some("~/Downloads/../../etc/passwd"),
            false,
            &doc,
            &policy,
            &tmp_root,
            1_700_000_000
        )
        .is_err());

        // 4. Policy-excluded secret directories (.ssh, *.pem) are hard-blocked
        assert!(resolve_save_target(
            Some("~/.ssh/authorized_keys"),
            false,
            &doc,
            &policy,
            &tmp_root,
            1_700_000_000
        )
        .is_err());
        assert!(resolve_save_target(
            Some("~/Downloads/server.pem"),
            false,
            &doc,
            &policy,
            &tmp_root,
            1_700_000_000
        )
        .is_err());

        // 5. Saving inside ~/Downloads auto-saves without confirmation; outside requires /ok
        let in_downloads = resolve_save_target(
            Some("~/Downloads/test_receipt.png"),
            false,
            &img,
            &policy,
            &tmp_root,
            1_700_000_000,
        )
        .expect("downloads save");
        assert!(!in_downloads.requires_confirm);

        let outside = resolve_save_target(
            Some("/tmp/omafind_outside_drop.png"),
            false,
            &img,
            &policy,
            &tmp_root,
            1_700_000_000,
        )
        .expect("outside save");
        assert!(outside.requires_confirm);

        // 6. Collision deduplication appends -2
        let existing = tmp_root.join("diagram.png");
        fs::write(&existing, b"png").expect("seed existing");
        let dedup = deduplicate_path(&existing);
        assert_eq!(
            dedup.file_name().and_then(|s| s.to_str()),
            Some("diagram-2.png")
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
