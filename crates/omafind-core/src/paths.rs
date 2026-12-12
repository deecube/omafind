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
