//! Native XDG `.desktop` application discovery, fuzzy + frecency search, and Omarchy-native
//! launching (`uwsm-app -- gtk-launch -- <id>.desktop`).
//!
//! Designed for sub-millisecond interactive search without IPC overhead or shell evaluation.

use crate::paths::{data_dir, ensure_secure_dir, home_dir};
use crate::util::{generate_random_hex, unix_secs};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const APP_CACHE_TTL: Duration = Duration::from_secs(30);
const MAX_FRECENCY_ENTRIES: usize = 512;

/// One launchable desktop or Omarchy web application parsed from an XDG `.desktop` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopApp {
    /// Desktop entry ID without `.desktop` suffix (e.g. `"Discord"`, `"foot"`, `"omarchy-browser"`).
    pub id: String,
    pub name: String,
    pub generic_name: String,
    pub comment: String,
    /// Display-cleaned `Exec` string (informational only; launching always goes through `gtk-launch`).
    pub exec: String,
    pub categories: Vec<String>,
    pub keywords: Vec<String>,
    pub terminal: bool,
    pub is_webapp: bool,
    pub path: String,
}

impl DesktopApp {
    pub fn kind_label(&self) -> &'static str {
        if self.is_webapp {
            "Web App"
        } else if self.terminal {
            "Terminal App"
        } else {
            "Desktop App"
        }
    }

    pub fn compact_badge(&self) -> &'static str {
        if self.is_webapp {
            "WEB "
        } else if self.terminal {
            "TERM"
        } else {
            "APP "
        }
    }
}

/// Ranked application match combining text relevance and local launch frecency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppMatch {
    pub app: DesktopApp,
    pub score: f64,
    pub launch_count: u32,
    pub last_launched: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct FrecencyEntry {
    count: u32,
    last_used: i64,
}

struct CachedCatalog {
    apps: Arc<Vec<DesktopApp>>,
    dir_sig: Vec<(PathBuf, Option<SystemTime>)>,
    built_at: Instant,
}

static APP_CATALOG_CACHE: OnceLock<Mutex<Option<CachedCatalog>>> = OnceLock::new();
static APP_FRECENCY_CACHE: OnceLock<Mutex<Option<HashMap<String, FrecencyEntry>>>> = OnceLock::new();

fn app_catalog_cache() -> &'static Mutex<Option<CachedCatalog>> {
    APP_CATALOG_CACHE.get_or_init(|| Mutex::new(None))
}

fn app_frecency_cache() -> &'static Mutex<Option<HashMap<String, FrecencyEntry>>> {
    APP_FRECENCY_CACHE.get_or_init(|| Mutex::new(None))
}

fn frecency_path() -> PathBuf {
    data_dir().join("app_frecency.json")
}

/// Validates a desktop entry ID before passing `<id>.desktop` to `gtk-launch`.
pub fn is_valid_desktop_id(id: &str) -> bool {
    let trimmed = id.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 240
        && !trimmed.starts_with('-')
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains("..")
        && !trimmed.chars().any(char::is_control)
}

/// Returns XDG `applications/` directories in descending priority order (user overrides first).
pub fn xdg_application_dirs() -> Vec<PathBuf> {
    let mut raw_dirs: Vec<PathBuf> = Vec::new();

    let data_home = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("share"));
    raw_dirs.push(data_home.join("applications"));

    let data_dirs_val = std::env::var_os("XDG_DATA_DIRS")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| std::ffi::OsString::from("/usr/local/share:/usr/share"));
    for dir in std::env::split_paths(&data_dirs_val) {
        if !dir.as_os_str().is_empty() {
            raw_dirs.push(dir.join("applications"));
        }
    }

    // Include Flatpak desktop exports if present and not already listed in XDG_DATA_DIRS.
    raw_dirs.push(
        home_dir()
            .join(".local/share/flatpak/exports/share/applications"),
    );
    raw_dirs.push(PathBuf::from("/var/lib/flatpak/exports/share/applications"));

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    for dir in raw_dirs {
        let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen.insert(key) {
            out.push(dir);
        }
    }
    out
}

fn compute_dir_signature(dirs: &[PathBuf]) -> Vec<(PathBuf, Option<SystemTime>)> {
    dirs.iter()
        .map(|d| {
            let mtime = fs::metadata(d).ok().and_then(|m| m.modified().ok());
            (d.clone(), mtime)
        })
        .collect()
}

fn current_desktops() -> Vec<String> {
    std::env::var("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .split(':')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn find_executable_in_path(bin: &str) -> Option<PathBuf> {
    let trimmed = bin.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    if p.is_absolute() || trimmed.contains('/') {
        let meta = fs::metadata(p).ok()?;
        if meta.is_file() && (meta.permissions().mode() & 0o111) != 0 {
            return Some(p.to_path_buf());
        }
        return None;
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(trimmed);
        if let Ok(meta) = fs::metadata(&cand) {
            if meta.is_file() && (meta.permissions().mode() & 0o111) != 0 {
                return Some(cand);
            }
        }
    }
    None
}

fn unescape_desktop_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('s') | Some('n') | Some('r') | Some('t') => out.push(' '),
                Some('\\') => out.push('\\'),
                Some(';') => out.push(';'),
                Some(other) => {
                    out.push(other);
                }
                None => {}
            }
        } else if !c.is_control() {
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn split_desktop_list(raw: &str) -> Vec<String> {
    raw.split(';')
        .map(unescape_desktop_value)
        .filter(|s| !s.is_empty())
        .collect()
}

fn strip_exec_field_codes(raw: &str) -> String {
    let mut parts = Vec::new();
    for tok in raw.split_whitespace() {
        if tok.len() == 2 && tok.starts_with('%') {
            let code = tok.as_bytes()[1] as char;
            if matches!(
                code,
                'f' | 'F' | 'u' | 'U' | 'd' | 'D' | 'n' | 'N' | 'i' | 'c' | 'k' | 'v' | 'm'
            ) {
                continue;
            }
        }
        parts.push(tok);
    }
    parts.join(" ")
}

enum ParsedEntry {
    Visible(DesktopApp),
    Hidden,
    Ignored,
}

fn parse_desktop_entry(
    id: &str,
    path: &Path,
    content: &str,
    desktops: &[String],
    check_try_exec: bool,
) -> ParsedEntry {
    if !is_valid_desktop_id(id) {
        return ParsedEntry::Ignored;
    }

    let mut in_main = false;
    let mut entry_type = String::new();
    let mut name = String::new();
    let mut generic_name = String::new();
    let mut comment = String::new();
    let mut exec = String::new();
    let mut try_exec = String::new();
    let mut categories = Vec::new();
    let mut keywords = Vec::new();
    let mut only_show_in = Vec::new();
    let mut not_show_in = Vec::new();
    let mut hidden = false;
    let mut no_display = false;
    let mut terminal = false;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line == "[Desktop Entry]" {
                in_main = true;
            } else if in_main {
                break;
            }
            continue;
        }
        if !in_main {
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            continue;
        };
        let key = k_raw.trim();
        // Skip localized overrides like `Name[fr]` so the canonical base entry wins cleanly.
        if key.contains('[') {
            continue;
        }
        let val = v_raw.trim();
        match key {
            "Type" => entry_type = val.to_string(),
            "Name" => name = unescape_desktop_value(val),
            "GenericName" => generic_name = unescape_desktop_value(val),
            "Comment" => comment = unescape_desktop_value(val),
            "Exec" => exec = unescape_desktop_value(val),
            "TryExec" => try_exec = unescape_desktop_value(val),
            "Categories" => categories = split_desktop_list(val),
            "Keywords" => keywords = split_desktop_list(val),
            "OnlyShowIn" => {
                only_show_in = split_desktop_list(val)
                    .into_iter()
                    .map(|s| s.to_ascii_lowercase())
                    .collect();
            }
            "NotShowIn" => {
                not_show_in = split_desktop_list(val)
                    .into_iter()
                    .map(|s| s.to_ascii_lowercase())
                    .collect();
            }
            "Hidden" => hidden = val.eq_ignore_ascii_case("true"),
            "NoDisplay" => no_display = val.eq_ignore_ascii_case("true"),
            "Terminal" => terminal = val.eq_ignore_ascii_case("true"),
            _ => {}
        }
    }

    if hidden || no_display {
        return ParsedEntry::Hidden;
    }
    if entry_type != "Application" || name.is_empty() || exec.is_empty() {
        return ParsedEntry::Ignored;
    }
    if !desktops.is_empty() {
        if !only_show_in.is_empty() && !desktops.iter().any(|d| only_show_in.contains(d)) {
            return ParsedEntry::Hidden;
        }
        if !not_show_in.is_empty() && desktops.iter().any(|d| not_show_in.contains(d)) {
            return ParsedEntry::Hidden;
        }
    }
    if check_try_exec && !try_exec.is_empty() && find_executable_in_path(&try_exec).is_none() {
        return ParsedEntry::Hidden;
    }

    let clean_exec = strip_exec_field_codes(&exec);
    let exec_low = clean_exec.to_ascii_lowercase();
    let is_webapp = exec_low.contains("omarchy-launch-webapp") || exec_low.contains("--app=http");

    ParsedEntry::Visible(DesktopApp {
        id: id.to_string(),
        name,
        generic_name,
        comment,
        exec: clean_exec,
        categories,
        keywords,
        terminal,
        is_webapp,
        path: path.to_string_lossy().into_owned(),
    })
}

fn collect_desktop_files_in_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    desktops: &[String],
    seen_ids: &mut HashSet<String>,
    out: &mut Vec<DesktopApp>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            if depth < 2 {
                collect_desktop_files_in_dir(root, &path, depth + 1, desktops, seen_ids, out);
            }
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("desktop") {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let Some(rel_str) = rel.to_str() else {
            continue;
        };
        let Some(stem) = rel_str.strip_suffix(".desktop") else {
            continue;
        };
        // XDG Desktop Entry Spec encodes subdirectories with `-` in the desktop file ID.
        let id = stem.replace('/', "-");
        if seen_ids.contains(&id) {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        match parse_desktop_entry(&id, &path, &content, desktops, true) {
            ParsedEntry::Visible(app) => {
                seen_ids.insert(id);
                out.push(app);
            }
            ParsedEntry::Hidden => {
                // Record hidden/NoDisplay user overrides so lower-priority system entries stay suppressed.
                seen_ids.insert(id);
            }
            ParsedEntry::Ignored => {}
        }
    }
}

/// Discovers all visible, launchable XDG `.desktop` applications across user and system directories.
pub fn discover_desktop_apps() -> Vec<DesktopApp> {
    discover_desktop_apps_in(&xdg_application_dirs(), &current_desktops())
}

fn discover_desktop_apps_in(dirs: &[PathBuf], desktops: &[String]) -> Vec<DesktopApp> {
    let mut seen_ids = HashSet::new();
    let mut apps = Vec::new();
    for dir in dirs {
        if dir.is_dir() {
            collect_desktop_files_in_dir(dir, dir, 0, desktops, &mut seen_ids, &mut apps);
        }
    }
    apps.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.id.cmp(&b.id))
    });
    apps
}

/// Returns the cached desktop application catalog, automatically invalidating when any XDG
/// `applications/` directory mtime changes or after `APP_CACHE_TTL`.
pub fn cached_desktop_apps() -> Arc<Vec<DesktopApp>> {
    let dirs = xdg_application_dirs();
    let sig = compute_dir_signature(&dirs);
    if let Ok(guard) = app_catalog_cache().lock() {
        if let Some(ref c) = *guard {
            if c.dir_sig == sig && c.built_at.elapsed() < APP_CACHE_TTL {
                return Arc::clone(&c.apps);
            }
        }
    }
    let fresh = Arc::new(discover_desktop_apps_in(&dirs, &current_desktops()));
    if let Ok(mut guard) = app_catalog_cache().lock() {
        *guard = Some(CachedCatalog {
            apps: Arc::clone(&fresh),
            dir_sig: sig,
            built_at: Instant::now(),
        });
    }
    fresh
}

fn load_frecency_map() -> HashMap<String, FrecencyEntry> {
    if let Ok(guard) = app_frecency_cache().lock() {
        if let Some(ref map) = *guard {
            return map.clone();
        }
    }
    let loaded = fs::read_to_string(frecency_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<HashMap<String, FrecencyEntry>>(&raw).ok())
        .unwrap_or_default();
    if let Ok(mut guard) = app_frecency_cache().lock() {
        *guard = Some(loaded.clone());
    }
    loaded
}

/// Records an app launch into the local frecency table (`0600` atomic write).
pub fn record_app_launch(app_id: &str) {
    if !is_valid_desktop_id(app_id) {
        return;
    }
    let now = unix_secs();
    let mut map = load_frecency_map();
    let entry = map.entry(app_id.to_string()).or_default();
    entry.count = entry.count.saturating_add(1);
    entry.last_used = now;

    if map.len() > MAX_FRECENCY_ENTRIES {
        let mut by_age: Vec<(String, i64)> = map
            .iter()
            .map(|(k, v)| (k.clone(), v.last_used))
            .collect();
        by_age.sort_by_key(|(_, ts)| *ts);
        let drop_n = map.len() - MAX_FRECENCY_ENTRIES;
        for (k, _) in by_age.into_iter().take(drop_n) {
            map.remove(&k);
        }
    }

    if let Ok(mut guard) = app_frecency_cache().lock() {
        *guard = Some(map.clone());
    }

    let path = frecency_path();
    let Some(parent) = path.parent() else {
        return;
    };
    if ensure_secure_dir(parent).is_err() {
        return;
    }
    let Ok(json) = serde_json::to_string(&map) else {
        return;
    };
    let tmp = parent.join(format!(".app_frecency.{}.tmp", generate_random_hex(6)));
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut f| f.write_all(json.as_bytes()));
    if written.is_ok() {
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

fn frecency_bonus(count: u32, last_used: i64, now: i64) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let age_days = (now.saturating_sub(last_used)).max(0) as f64 / 86_400.0;
    let decay = 1.0 / (1.0 + age_days / 14.0);
    ((count as f64).ln_1p() * 10.0 * decay).min(24.0)
}

fn acronym_of(name: &str) -> String {
    name.split(|c: char| !c.is_alphanumeric())
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn word_starts_with(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w.starts_with(needle))
}

/// Compact subsequence fuzzy matcher over `name` rewarding consecutive characters and word starts.
fn fuzzy_subsequence_score(name_low: &str, needle: &str) -> Option<f64> {
    let n_chars: Vec<char> = needle.chars().collect();
    if n_chars.len() < 2 {
        return None;
    }
    let h_chars: Vec<char> = name_low.chars().collect();
    if n_chars.len() > h_chars.len() {
        return None;
    }
    let mut ni = 0usize;
    let mut first_pos = None;
    let mut last_pos = 0usize;
    let mut prev_match: Option<usize> = None;
    let mut consecutive = 0usize;
    let mut word_hits = 0usize;

    for (hi, &hc) in h_chars.iter().enumerate() {
        if ni < n_chars.len() && hc == n_chars[ni] {
            if first_pos.is_none() {
                first_pos = Some(hi);
            }
            last_pos = hi;
            if prev_match == Some(hi.saturating_sub(1)) && hi > 0 {
                consecutive += 1;
            }
            if hi == 0 || !h_chars[hi - 1].is_alphanumeric() {
                word_hits += 1;
            }
            prev_match = Some(hi);
            ni += 1;
        }
    }
    if ni != n_chars.len() {
        return None;
    }
    let span = last_pos - first_pos.unwrap_or(0) + 1;
    // Reject overly loose matches scattered across a long unrelated title.
    if span > n_chars.len() * 3 + 2 {
        return None;
    }
    let density = (n_chars.len() as f64) / (span as f64);
    Some(34.0 + density * 10.0 + (consecutive as f64) * 1.2 + (word_hits as f64) * 2.5)
}

fn score_single_app(app: &DesktopApp, query_low: &str, tokens: &[&str]) -> Option<f64> {
    let name_low = app.name.to_ascii_lowercase();
    let id_low = app.id.to_ascii_lowercase();
    let generic_low = app.generic_name.to_ascii_lowercase();
    let comment_low = app.comment.to_ascii_lowercase();
    let kw_joined = app.keywords.join(" ").to_ascii_lowercase();
    let cat_joined = app.categories.join(" ").to_ascii_lowercase();
    let acro = acronym_of(&app.name);

    // Whole-query strong boosts (exact, prefix, acronym).
    if name_low == query_low || id_low == query_low {
        return Some(120.0);
    }
    if name_low.starts_with(query_low) {
        let len_penalty = (name_low.len().saturating_sub(query_low.len())).min(30) as f64 * 0.25;
        return Some(96.0 - len_penalty);
    }
    if query_low.len() >= 2 && acro == query_low {
        return Some(72.0);
    }

    let mut total = 0.0_f64;
    for &tok in tokens {
        let tok_score = if name_low == tok {
            110.0
        } else if name_low.starts_with(tok) {
            88.0
        } else if word_starts_with(&name_low, tok) {
            76.0
        } else if tok.len() >= 2 && acro.starts_with(tok) {
            66.0
        } else if name_low.contains(tok) {
            58.0
        } else if id_low.starts_with(tok) || word_starts_with(&id_low, tok) {
            54.0
        } else if id_low.contains(tok) {
            48.0
        } else if let Some(fz) = fuzzy_subsequence_score(&name_low, tok) {
            fz
        } else if word_starts_with(&generic_low, tok) || word_starts_with(&kw_joined, tok) {
            36.0
        } else if generic_low.contains(tok) || kw_joined.contains(tok) {
            28.0
        } else if word_starts_with(&cat_joined, tok) || word_starts_with(&comment_low, tok) {
            24.0
        } else if cat_joined.contains(tok) || comment_low.contains(tok) {
            18.0
        } else {
            return None;
        };
        total += tok_score;
    }

    let avg = total / (tokens.len().max(1) as f64);
    let len_tie = (name_low.len().min(40) as f64) * 0.05;
    Some((avg - len_tie).max(1.0))
}

/// Searches `apps` against `query` using exact/prefix/word/acronym/fuzzy scoring plus frecency.
pub fn search_desktop_apps(
    apps: &[DesktopApp],
    query: &str,
    limit: usize,
) -> Vec<AppMatch> {
    let frec = load_frecency_map();
    search_desktop_apps_with_frecency(apps, query, &frec, unix_secs(), limit)
}

fn search_desktop_apps_with_frecency(
    apps: &[DesktopApp],
    query: &str,
    frec: &HashMap<String, FrecencyEntry>,
    now: i64,
    limit: usize,
) -> Vec<AppMatch> {
    let q_low = query.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = q_low.split_whitespace().collect();

    let mut matches: Vec<AppMatch> = Vec::new();
    for app in apps {
        let (count, last_used) = frec
            .get(&app.id)
            .map(|e| (e.count, e.last_used))
            .unwrap_or((0, 0));
        let f_bonus = frecency_bonus(count, last_used, now);

        if tokens.is_empty() {
            matches.push(AppMatch {
                app: app.clone(),
                score: f_bonus,
                launch_count: count,
                last_launched: last_used,
            });
        } else if let Some(base) = score_single_app(app, &q_low, &tokens) {
            matches.push(AppMatch {
                app: app.clone(),
                score: base + f_bonus,
                launch_count: count,
                last_launched: last_used,
            });
        }
    }

    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.last_launched.cmp(&a.last_launched))
            .then_with(|| {
                a.app
                    .name
                    .to_ascii_lowercase()
                    .cmp(&b.app.name.to_ascii_lowercase())
            })
    });
    matches.truncate(limit);
    matches
}

/// Convenience helper: searches the live cached XDG desktop catalog with frecency ranking.
pub fn search_desktop_apps_cached(query: &str, limit: usize) -> Vec<AppMatch> {
    let catalog = cached_desktop_apps();
    search_desktop_apps(&catalog, query, limit)
}

/// Launches `app` natively using Omarchy's `uwsm-app -- gtk-launch -- <id>.desktop` convention
/// (detached in a new session so it runs in `app-graphical.slice` and survives HUD exit),
/// falling back cleanly to `gtk-launch -- <id>.desktop` on non-UWSM Linux desktops.
pub fn launch_desktop_app(app: &DesktopApp) -> Result<(), String> {
    if !is_valid_desktop_id(&app.id) {
        return Err(format!("Refused unsafe desktop entry ID '{}'", app.id));
    }
    let desktop_file = format!("{}.desktop", app.id);
    let has_gtk_launch = find_executable_in_path("gtk-launch").is_some();
    if !has_gtk_launch {
        return Err("`gtk-launch` not found in PATH (install `glib2`).".into());
    }
    let has_uwsm = find_executable_in_path("uwsm-app").is_some();
    let has_setsid = find_executable_in_path("setsid").is_some();

    let mut argv: Vec<&str> = Vec::with_capacity(6);
    if has_uwsm {
        argv.extend(["uwsm-app", "--", "gtk-launch", "--", &desktop_file]);
    } else {
        argv.extend(["gtk-launch", "--", &desktop_file]);
    }

    let mut cmd = if has_setsid {
        let mut c = Command::new("setsid");
        c.args(&argv);
        c
    } else {
        let mut c = Command::new(argv[0]);
        c.args(&argv[1..]);
        c
    };

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed launching {}: {e}", app.name))?;

    // Reap the short-lived launcher wrapper cleanly in the background.
    std::thread::spawn(move || {
        let _ = child.wait();
    });

    record_app_launch(&app.id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parses_desktop_entry_respecting_actions_overrides_and_webapp_detection() {
        let user_dir = tempdir().unwrap();
        let sys_dir = tempdir().unwrap();

        fs::write(
            sys_dir.path().join("foot.desktop"),
            "[Desktop Entry]\nType=Application\nName=System Foot\nExec=foot\nTerminal=false\nCategories=System;TerminalEmulator;\n\n[Desktop Action New]\nName=New Window\nExec=foot --new\n",
        )
        .unwrap();
        // User override with same ID wins over system entry.
        fs::write(
            user_dir.path().join("foot.desktop"),
            "[Desktop Entry]\nType=Application\nName=Foot\nGenericName=Terminal\nComment=Fast Wayland terminal\nExec=foot %u\nKeywords=shell;tty;\n",
        )
        .unwrap();
        // User Hidden=true override suppresses system entry completely.
        fs::write(
            sys_dir.path().join("unwanted.desktop"),
            "[Desktop Entry]\nType=Application\nName=Unwanted\nExec=unwanted\n",
        )
        .unwrap();
        fs::write(
            user_dir.path().join("unwanted.desktop"),
            "[Desktop Entry]\nType=Application\nName=Unwanted\nExec=unwanted\nNoDisplay=true\n",
        )
        .unwrap();
        // Omarchy webapp detection.
        fs::write(
            user_dir.path().join("Discord.desktop"),
            "[Desktop Entry]\nType=Application\nName=Discord\nExec=omarchy-launch-webapp https://discord.com/channels/@me\n",
        )
        .unwrap();
        // NotShowIn excludes matching desktop.
        fs::write(
            sys_dir.path().join("gnome_only.desktop"),
            "[Desktop Entry]\nType=Application\nName=GNOME Only\nExec=gnome-only\nOnlyShowIn=GNOME;\n",
        )
        .unwrap();

        let apps = discover_desktop_apps_in(
            &[user_dir.path().to_path_buf(), sys_dir.path().to_path_buf()],
            &["hyprland".to_string()],
        );
        assert_eq!(apps.len(), 2, "got: {apps:?}");
        let discord = apps.iter().find(|a| a.id == "Discord").expect("Discord");
        assert!(discord.is_webapp);
        let foot = apps.iter().find(|a| a.id == "foot").expect("Foot");
        assert_eq!(foot.name, "Foot");
        assert_eq!(foot.exec, "foot");
        assert!(!foot.is_webapp);
        assert!(apps.iter().all(|a| a.id != "unwanted" && a.id != "gnome_only"));
    }

    #[test]
    fn search_ranks_exact_prefix_acronym_fuzzy_and_frecency() {
        let mk = |id: &str, name: &str, kw: &[&str]| DesktopApp {
            id: id.into(),
            name: name.into(),
            generic_name: String::new(),
            comment: String::new(),
            exec: id.into(),
            categories: Vec::new(),
            keywords: kw.iter().map(|s| (*s).to_string()).collect(),
            terminal: false,
            is_webapp: false,
            path: format!("/usr/share/applications/{id}.desktop"),
        };
        let apps = vec![
            mk("Discord", "Discord", &["chat", "voice"]),
            mk("Game Vibes", "Game Vibes", &["arcade"]),
            mk("foot", "Foot", &["terminal"]),
            mk("footclient", "Foot Client", &["terminal"]),
        ];

        let now = 1_800_000_000;
        let mut frec = HashMap::new();
        frec.insert(
            "Game Vibes".to_string(),
            FrecencyEntry {
                count: 6,
                last_used: now - 60,
            },
        );

        // Empty query puts frequently launched app first.
        let empty = search_desktop_apps_with_frecency(&apps, "", &frec, now, 10);
        assert_eq!(empty[0].app.id, "Game Vibes");

        // Exact match beats longer prefix.
        let foot = search_desktop_apps_with_frecency(&apps, "foot", &frec, now, 10);
        assert_eq!(foot[0].app.id, "foot");

        // Acronym match (`gv` -> `Game Vibes`).
        let gv = search_desktop_apps_with_frecency(&apps, "gv", &frec, now, 10);
        assert_eq!(gv[0].app.id, "Game Vibes");

        // Fuzzy subsequence (`dscrd` -> `Discord`).
        let fz = search_desktop_apps_with_frecency(&apps, "dscrd", &frec, now, 10);
        assert_eq!(fz[0].app.id, "Discord");

        // Multi-word sentence that isn't an app returns empty.
        let sentence = search_desktop_apps_with_frecency(
            &apps,
            "check my latest kiran email",
            &frec,
            now,
            10,
        );
        assert!(sentence.is_empty());
    }

    #[test]
    fn desktop_id_validator_rejects_traversal_flags_and_control_chars() {
        assert!(is_valid_desktop_id("Discord"));
        assert!(is_valid_desktop_id("Game Vibes"));
        assert!(is_valid_desktop_id("org.gnome.Nautilus"));
        for bad in ["", "-v", "../evil", "a/b", "a\\b", "foo\nbar"] {
            assert!(!is_valid_desktop_id(bad), "must reject: {bad:?}");
        }
    }
}
