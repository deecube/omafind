//! XDG path resolution and restrictive filesystem permission helpers (`0700` / `0600`).

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub fn config_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".config"));
    base.join("omafind").join("config.toml")
}

pub fn protocols_dir() -> PathBuf {
    config_path()
        .parent()
        .map(|p| p.join("protocols"))
        .unwrap_or_else(|| home_dir().join(".config/omafind/protocols"))
}

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("share"));
    base.join("omafind")
}

/// Directory storing decrypted local cache copies of WhatsApp media attachments (`0700`).
pub fn wa_media_cache_dir() -> PathBuf {
    data_dir().join("wa_media")
}

/// Detects image extension strictly from magic bytes (returns `None` for non-image or empty bytes).
pub fn detect_image_magic_ext(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("jpg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("webp");
    }
    None
}

/// Infers a clean image extension from magic bytes, falling back to MIME subtype.
pub fn infer_image_ext(mime: Option<&str>, bytes: &[u8]) -> &'static str {
    if let Some(ext) = detect_image_magic_ext(bytes) {
        return ext;
    }
    match mime.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "image/png" => "png",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "jpg",
    }
}

fn wa_media_safe_stem(msg_id: &str) -> String {
    let mut safe: String = msg_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        return crate::util::sha256_hex("empty");
    }
    if safe.len() > 80 {
        let digest = crate::util::sha256_hex(msg_id);
        safe = format!("{}_{}", &safe[..40], &digest[..16]);
    }
    safe
}

/// Checks if a decrypted WhatsApp image copy already exists in `wa_media_cache_dir()`.
pub fn find_cached_wa_media(msg_id: &str) -> Option<PathBuf> {
    if msg_id.trim().is_empty() {
        return None;
    }
    let dir = wa_media_cache_dir();
    let stem = wa_media_safe_stem(msg_id);
    for ext in ["jpg", "png", "webp", "gif"] {
        let p = dir.join(format!("{stem}.{ext}"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Atomically persists decrypted WhatsApp image bytes inside `wa_media_cache_dir()` (`0600`)
/// after validating real image magic headers and using a unique temp filename per write.
pub fn write_cached_wa_media(msg_id: &str, _mime: Option<&str>, bytes: &[u8]) -> Result<PathBuf, String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    if msg_id.trim().is_empty() {
        return Err("Refusing to cache WhatsApp media with empty message id.".into());
    }
    let Some(ext) = detect_image_magic_ext(bytes) else {
        return Err("Refusing to cache non-image or corrupt WhatsApp media bytes.".into());
    };
    let dir = wa_media_cache_dir();
    ensure_secure_dir(&dir).map_err(|e| format!("Failed creating {}: {e}", dir.display()))?;
    let safe = wa_media_safe_stem(msg_id);
    let path = dir.join(format!("{safe}.{ext}"));
    if !path.is_file() {
        let nonce = crate::util::generate_random_hex(8);
        let tmp = dir.join(format!(".tmp_{safe}_{}_{nonce}.{ext}", std::process::id()));
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| format!("Failed creating {}: {e}", tmp.display()))?;
        if let Err(e) = f.write_all(bytes) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("Failed writing {}: {e}", tmp.display()));
        }
        drop(f);
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("Failed saving {}: {e}", path.display()));
        }
    }
    Ok(path)
}

pub fn state_dir() -> PathBuf {
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("state"));
    base.join("omafind")
}

pub fn runtime_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
        PathBuf::from(dir)
    } else {
        let fallback = home_dir().join(".cache").join("omafind");
        let _ = ensure_secure_dir(&fallback);
        fallback
    }
}

pub fn db_path() -> PathBuf {
    data_dir().join("index.db")
}

pub fn whatsapp_db_path() -> PathBuf {
    data_dir().join("whatsapp.db")
}

pub fn socket_path() -> PathBuf {
    runtime_dir().join("omafind.sock")
}

pub fn screen_context_path() -> PathBuf {
    runtime_dir().join("omafind-screen-context.json")
}

pub fn audit_log_path() -> PathBuf {
    state_dir().join("audit.log")
}

pub fn expand_home(raw: &str) -> PathBuf {
    if raw == "~" {
        return home_dir();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    PathBuf::from(raw)
}

pub fn ensure_secure_dir(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    Ok(())
}

pub fn ensure_secure_file(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        ensure_secure_dir(parent)?;
    }
    if path.exists() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}
