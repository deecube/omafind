//! Sensitivity tiers, hard-excluded secret paths, glob policy matching, and attachment validation.

use crate::config::OmafindConfig;
use crate::paths::expand_home;
use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sensitivity {
    Public,
    #[default]
    Workspace,
    PrivateLocal,
}

impl Sensitivity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Workspace => "workspace",
            Self::PrivateLocal => "private_local",
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "public" => Self::Public,
            "private_local" | "private" | "privatelocal" => Self::PrivateLocal,
            _ => Self::Workspace,
        }
    }

    /// Strict parser for user-facing CLI commands (`roots add`, `setup`) so typos fail closed
    /// instead of silently downgrading a private folder to `Workspace`.
    pub fn parse_strict(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "public" => Ok(Self::Public),
            "workspace" => Ok(Self::Workspace),
            "private_local" | "private" => Ok(Self::PrivateLocal),
            other => Err(format!(
                "Invalid sensitivity `{other}`. Expected one of: public, workspace, private_local."
            )),
        }
    }
}

/// Hard-blocked sensitive directories & credential artifacts that must NEVER be
/// indexed, read via MCP, or attached to outgoing emails regardless of config overrides.
pub fn is_hard_excluded_path(path: &Path) -> bool {
    let mut prev_comp: Option<String> = None;
    for comp in path.components() {
        if let Component::Normal(os_name) = comp {
            let s = os_name.to_string_lossy();
            let lower = s.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                ".ssh"
                    | ".gnupg"
                    | ".aws"
                    | ".gcloud"
                    | ".azure"
                    | ".kube"
                    | ".docker"
                    | ".git"
                    | "node_modules"
                    | ".venv"
                    | ".run"
                    | "__pycache__"
                    | ".pytest_cache"
                    | ".mypy_cache"
                    | ".ruff_cache"
                    | "1password"
                    | "bitwarden"
                    | "keyrings"
            ) {
                return true;
            }
            if lower == "omafind"
                && prev_comp.as_deref().is_some_and(|p| {
                    matches!(p, ".config" | "share" | "state" | ".cache" | "run")
                })
            {
                return true;
            }
            if lower == ".env"
                || lower.starts_with(".env.")
                || matches!(
                    lower.as_str(),
                    ".netrc"
                        | ".npmrc"
                        | ".pypirc"
                        | ".pgpass"
                        | ".my.cnf"
                        | ".git-credentials"
                        | ".bash_history"
                        | ".zsh_history"
                        | ".python_history"
                        | ".psql_history"
                        | ".sqlite_history"
                )
            {
                return true;
            }
            if let Some(ref prev) = prev_comp {
                if (prev == "gh" && lower == "hosts.yml")
                    || (prev == ".cargo" && lower.starts_with("credentials"))
                {
                    return true;
                }
            }
            prev_comp = Some(lower);
        }
    }

    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".pem")
            || lower.ends_with(".key")
            || lower.ends_with(".p12")
            || lower.ends_with(".pfx")
            || lower.ends_with(".kdbx")
            || lower.ends_with(".ppk")
            || lower.ends_with(".jks")
            || lower.ends_with(".ovpn")
            || lower.ends_with(".gpg")
            || lower == "id_rsa"
            || lower == "id_ed25519"
            || lower == "id_ecdsa"
            || lower == "id_dsa"
            || lower.contains("credentials.json")
            || lower.contains("credentials.toml")
        {
            return true;
        }
    }
    false
}

#[derive(Clone)]
pub struct PolicyMatcher {
    excludes: GlobSet,
    roots: Vec<(PathBuf, Sensitivity)>,
    default_sensitivity: Sensitivity,
}

impl PolicyMatcher {
    pub fn from_config(cfg: &OmafindConfig) -> Result<Self, String> {
        let mut builder = GlobSetBuilder::new();
        for pat in &cfg.indexer.exclude_globs {
            let glob = Glob::new(pat).map_err(|e| format!("Invalid exclude glob '{pat}': {e}"))?;
            builder.add(glob);
        }
        let excludes = builder
            .build()
            .map_err(|e| format!("Failed building exclude set: {e}"))?;

        let mut roots: Vec<(PathBuf, Sensitivity)> = cfg
            .indexer
            .roots
            .iter()
            .map(|r| {
                let expanded = expand_home(&r.path);
                let canon = canonicalize_with_existing_ancestor(&expanded);
                (canon, r.sensitivity)
            })
            .collect();
        // Longest prefix first so specific subfolders (e.g. ~/Documents/Taxes) override ~/Documents.
        roots.sort_by_key(|(p, _)| std::cmp::Reverse(p.as_os_str().len()));

        Ok(Self {
            excludes,
            roots,
            default_sensitivity: cfg.privacy.default_sensitivity,
        })
    }

    pub fn is_excluded(&self, path: &Path) -> bool {
        is_hard_excluded_path(path) || self.excludes.is_match(path)
    }

    pub fn is_within_roots(&self, path: &Path) -> bool {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.is_canon_within_roots(&canon)
    }

    pub fn is_canon_within_roots(&self, canon: &Path) -> bool {
        self.roots.iter().any(|(root, _)| canon.starts_with(root))
    }

    pub fn sensitivity_for_path(&self, path: &Path) -> Sensitivity {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.sensitivity_for_canon(&canon)
    }

    pub fn sensitivity_for_canon(&self, canon: &Path) -> Sensitivity {
        for (root, sens) in &self.roots {
            if canon.starts_with(root) {
                return *sens;
            }
        }
        // Files outside configured roots are never implicitly exposed to cloud tools/MCP.
        let _ = self.default_sensitivity;
        Sensitivity::PrivateLocal
    }

    pub fn resolved_roots(&self) -> &[(PathBuf, Sensitivity)] {
        &self.roots
    }
}

/// Validates email attachment paths at both draft-creation time and send time
/// so protected keys, dotfiles, or oversized blobs can never be attached.
pub fn validate_attachment_paths(
    policy: &PolicyMatcher,
    raw_paths: &[String],
    max_file_size_mb: u64,
) -> Result<Vec<String>, String> {
    let cap_mb = if max_file_size_mb == 0 {
        25
    } else {
        max_file_size_mb.min(25)
    };
    let max_bytes = cap_mb.saturating_mul(1024 * 1024);
    let mut resolved = Vec::with_capacity(raw_paths.len());

    for raw in raw_paths {
        let expanded = expand_home(raw.trim());
        let canon = fs::canonicalize(&expanded)
            .map_err(|_| format!("Attachment does not exist: {}", raw.trim()))?;
        if !canon.is_file() {
            return Err(format!(
                "Attachment is not a regular file: {}",
                canon.display()
            ));
        }
        if policy.is_excluded(&canon) {
            return Err(format!(
                "Security block: '{}' is protected by exclusion rules and cannot be attached.",
                canon.display()
            ));
        }
        if !policy.is_canon_within_roots(&canon) {
            return Err(format!(
                "Security block: '{}' is outside configured omafind roots and cannot be attached.",
                canon.display()
            ));
        }
        let meta = fs::metadata(&canon).map_err(|e| format!("Attachment stat failed: {e}"))?;
        if max_bytes > 0 && meta.len() > max_bytes {
            return Err(format!(
                "Attachment '{}' exceeds {cap_mb} MB limit.",
                canon.display()
            ));
        }
        resolved.push(canon.to_string_lossy().into_owned());
    }

    Ok(resolved)
}

/// Canonicalizes the longest existing ancestor of `path` and re-appends the non-existent tail
/// so a future `private_local` child root on a symlinked home (e.g. `/home -> /var/home`) still
/// matches canonicalized paths cleanly instead of silently downgrading to a parent `workspace` root.
fn canonicalize_with_existing_ancestor(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) {
        return c;
    }
    let mut tail = Vec::new();
    let mut cur = path;
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return path.to_path_buf();
        };
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for seg in tail.into_iter().rev() {
                canon.push(seg);
            }
            return canon;
        }
        cur = parent;
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RootConfig;

    #[test]
    fn hard_blocks_ssh_and_env() {
        assert!(is_hard_excluded_path(Path::new("/home/user/.ssh/id_ed25519")));
        assert!(is_hard_excluded_path(Path::new("/home/user/proj/.env.local")));
        assert!(is_hard_excluded_path(Path::new("/home/user/cert.pem")));
        assert!(is_hard_excluded_path(Path::new("/home/user/.cargo/credentials.toml")));
        assert!(is_hard_excluded_path(Path::new("/home/user/.config/gh/hosts.yml")));
        assert!(is_hard_excluded_path(Path::new("/home/user/.config/omafind/config.toml")));
        assert!(is_hard_excluded_path(Path::new("/home/user/.local/share/omafind/index.db")));
        assert!(!is_hard_excluded_path(Path::new("/home/user/Downloads/omafind/report.pdf")));
        assert!(!is_hard_excluded_path(Path::new("/home/user/Work/omafind/README.md")));
        assert!(!is_hard_excluded_path(Path::new(
            "/home/user/Documents/notes.md"
        )));
    }

    #[test]
    fn longest_root_sensitivity_wins() {
        let mut cfg = OmafindConfig::default();
        cfg.indexer.roots = vec![
            RootConfig {
                path: "/tmp/docs".into(),
                sensitivity: Sensitivity::Workspace,
            },
            RootConfig {
                path: "/tmp/docs/private".into(),
                sensitivity: Sensitivity::PrivateLocal,
            },
        ];
        let matcher = PolicyMatcher::from_config(&cfg).unwrap();
        assert_eq!(
            matcher.sensitivity_for_path(Path::new("/tmp/docs/private/tax.pdf")),
            Sensitivity::PrivateLocal
        );
        assert_eq!(
            matcher.sensitivity_for_path(Path::new("/tmp/docs/readme.md")),
            Sensitivity::Workspace
        );
        // Paths outside configured roots default to PrivateLocal so cloud tools cannot read them.
        assert_eq!(
            matcher.sensitivity_for_path(Path::new("/etc/hosts")),
            Sensitivity::PrivateLocal
        );
    }
}
