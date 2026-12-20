//! Native Rust Wayland/Hyprland screen context capture (4-layer architecture):
//! 1. Zero-flash per-window offscreen Wayland buffer capture (`hyprland_toplevel_export_manager_v1`)
//! 2. Exact-text-first extraction: primary selection, `tmux` pane scrollback, open local docs/PDFs
//!    via `/proc/<pid>/{fd,cmdline}` + `PolicyMatcher`-guarded `read_document_safe`, and clipboard
//! 3. Fast in-process grayscale/auto-invert PGM (`P5`) -> tuned Tesseract OCR fallback
//! 4. Interactive `slurp` + `grim` region OCR (`--region`) for isolating specific elements on screen

use crate::wayland_capture::{capture_hyprland_window_buffer, frame_to_ocr_pgm};
use omafind_core::config::load_or_init_config;
use omafind_core::paths::{ensure_secure_dir, ensure_secure_file, home_dir, screen_context_path};
use omafind_core::policy::PolicyMatcher;
use omafind_core::reader::read_document_safe;
use omafind_core::redact::{is_sensitive_window, redact_secrets};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TERMINAL_CLASSES: &[&str] = &[
    "foot",
    "footclient",
    "alacritty",
    "kitty",
    "com.mitchellh.ghostty",
    "ghostty",
    "org.wezfurlong.wezterm",
    "org.omarchy.agent",
    "org.omarchy.terminal",
];

const DOCUMENT_APP_CLASSES: &[&str] = &[
    "zathura",
    "org.pwmt.zathura",
    "evince",
    "org.gnome.evince",
    "okular",
    "mupdf",
    "folio",
    "com.omarchy.folio",
    "plain",
    "com.omarchy.plain",
    "omawrite",
    "com.omarchy.omawrite",
    "code",
    "code-oss",
    "codium",
    "zed",
    "dev.zed.zed",
    "kate",
    "gedit",
    "org.gnome.texteditor",
    "sublime_text",
    "emacs",
    "libreoffice",
    "soffice",
    "obsidian",
    "typora",
];

const TERMINAL_DOC_COMMANDS: &[&str] = &[
    "nvim", "vim", "vi", "hx", "helix", "nano", "micro", "less", "bat", "most", "emacs", "kak",
];

const READABLE_DOC_EXTS: &[&str] = &[
    "pdf", "md", "markdown", "txt", "rs", "py", "ts", "tsx", "js", "jsx", "json", "toml", "yaml",
    "yml", "sh", "bash", "zsh", "html", "htm", "css", "c", "h", "cpp", "hpp", "cc", "go", "java",
    "kt", "sql", "org", "tex", "csv", "log", "conf", "ini", "lua", "qml", "xml",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenWindowInfo {
    pub class_name: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerminalContextInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenContextPayload {
    pub blocked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub captured_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<ScreenWindowInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible_windows: Option<Vec<ScreenWindowInfo>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terminal: Option<TerminalContextInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub terminal_output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_excerpt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipboard: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_text: Option<String>,
}

impl ScreenContextPayload {
    pub fn format_for_prompt(&self) -> String {
        let mut lines = Vec::new();
        if self.blocked {
            if let Some(ref reason) = self.reason {
                lines.push(format!("Blocked: {reason}"));
            }
            return lines.join("\n");
        }
        if let Some(ref w) = self.window {
            lines.push(format!("Active Window: {} — {}", w.class_name, w.title));
        }
        if let Some(ref t) = self.terminal {
            if let Some(ref cwd) = t.cwd {
                lines.push(format!("Terminal CWD: {cwd}"));
            }
            if let Some(ref cmd) = t.command {
                lines.push(format!("Terminal Command: {cmd}"));
            }
        }
        if let Some(ref term_out) = self.terminal_output {
            lines.push(format!("Terminal Output (exact):\n{term_out}"));
        }
        if let Some(ref excerpt) = self.document_excerpt {
            let header = match self.document_path.as_deref() {
                Some(p) => format!("Open Document ({p}):"),
                None => "Open Document:".to_string(),
            };
            lines.push(format!("{header}\n{excerpt}"));
        }
        if let Some(ref sel) = self.selection {
            lines.push(format!("Selection:\n{sel}"));
        }
        if let Some(ref clip) = self.clipboard {
            lines.push(format!("Clipboard:\n{clip}"));
        }
        if let Some(ref ocr) = self.ocr_text {
            let label = if self.capture_method.as_deref() == Some("region_ocr") {
                "Region OCR"
            } else {
                "Window OCR"
            };
            lines.push(format!("{label}:\n{ocr}"));
        }
        lines.join("\n\n")
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn cmd_exists(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths).any(|dir| {
                let p = dir.join(bin);
                p.is_file()
                    && fs::metadata(&p)
                        .map(|m| m.permissions().mode() & 0o111 != 0)
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

/// Runs a child process with optional stdin and a strict wall-clock timeout,
/// guaranteeing Wayland clipboard (`wl-paste`), `tmux`, `slurp`, or OCR tools never hang `omafind`.
fn run_bytes_with_timeout(
    bin: &str,
    args: &[&str],
    input: Option<&[u8]>,
    timeout: Duration,
) -> Option<Vec<u8>> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    if let Some(bytes) = input {
        if let Some(mut stdin) = child.stdin.take() {
            let owned = bytes.to_vec();
            std::thread::spawn(move || {
                let _ = stdin.write_all(&owned);
            });
        }
    }

    let mut stdout_pipe = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(12));
            }
            Err(_) => break None,
        }
    };

    let st = status?;
    if !st.success() {
        return None;
    }
    reader.join().ok()
}

fn run_text_cmd_timeout(bin: &str, args: &[&str], timeout: Duration) -> String {
    run_bytes_with_timeout(bin, args, None, timeout)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default()
}

fn run_text_cmd(bin: &str, args: &[&str]) -> String {
    run_text_cmd_timeout(bin, args, Duration::from_millis(1500))
}

fn run_json_cmd(bin: &str, args: &[&str]) -> Option<Value> {
    let raw = run_text_cmd(bin, args);
    if raw.trim().is_empty() {
        return None;
    }
    serde_json::from_str(&raw).ok()
}

fn run_bytes_with_stdin(bin: &str, args: &[&str], input: &[u8]) -> Option<Vec<u8>> {
    run_bytes_with_timeout(bin, args, Some(input), Duration::from_millis(6000))
}

struct ProcTree {
    children: HashMap<i32, Vec<i32>>,
    tpgid: HashMap<i32, i32>,
}

fn scan_proc_tree() -> ProcTree {
    let mut children: HashMap<i32, Vec<i32>> = HashMap::new();
    let mut tpgid: HashMap<i32, i32> = HashMap::new();

    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() else {
                continue;
            };
            let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
                continue;
            };
            let Some(rparen) = stat.rfind(')') else {
                continue;
            };
            let fields: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
            // fields[0]=state, fields[1]=ppid, fields[2]=pgrp, fields[5]=tpgid
            if fields.len() >= 6 {
                if let Ok(ppid) = fields[1].parse::<i32>() {
                    children.entry(ppid).or_default().push(pid);
                }
                if let Ok(fg) = fields[5].parse::<i32>() {
                    if fg > 0 {
                        tpgid.insert(pid, fg);
                    }
                }
            }
        }
    }
    ProcTree { children, tpgid }
}

fn read_proc_cmdline_args(pid: i32) -> Vec<String> {
    let Ok(bytes) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return Vec::new();
    };
    bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

/// Inspects a terminal PID using `/proc` child tree + `tpgid` (foreground process group)
/// to accurately resolve the active foreground PID, working directory, and command.
fn inspect_terminal(root_pid: i32, tree: &ProcTree) -> Option<(i32, Vec<i32>, TerminalContextInfo)> {
    if root_pid <= 1 {
        return None;
    }

    let mut cur = root_pid;
    let mut chain = vec![root_pid];
    let mut visited = HashSet::from([cur]);
    for _ in 0..10 {
        let Some(kids) = tree.children.get(&cur) else {
            break;
        };
        let next = kids
            .iter()
            .copied()
            .filter(|k| !visited.contains(k))
            .max();
        let Some(child) = next else {
            break;
        };
        cur = child;
        visited.insert(cur);
        chain.push(cur);
        if let Some(&fg) = tree.tpgid.get(&cur) {
            if fg > 1 && fg != cur && Path::new(&format!("/proc/{fg}")).exists() {
                cur = fg;
                visited.insert(cur);
                chain.push(cur);
                break;
            }
        }
    }

    let cwd = fs::read_link(format!("/proc/{cur}/cwd"))
        .or_else(|_| fs::read_link(format!("/proc/{root_pid}/cwd")))
        .ok()
        .map(|p| p.to_string_lossy().into_owned());

    let args = read_proc_cmdline_args(cur);
    let command = if args.is_empty() {
        None
    } else {
        let s = args.join(" ");
        let clean: String = redact_secrets(&s).chars().take(200).collect();
        (!clean.is_empty()).then_some(clean)
    };

    if cwd.is_none() && command.is_none() {
        None
    } else {
        Some((cur, chain, TerminalContextInfo { cwd, command }))
    }
}

/// Extracts `(socket_path, pane_id)` if `pid` runs inside a `tmux` session.
fn parse_tmux_env(environ_bytes: &[u8]) -> (Option<String>, Option<String>) {
    let mut socket = None;
    let mut pane = None;
    for entry in environ_bytes.split(|&b| b == 0) {
        if let Ok(s) = std::str::from_utf8(entry) {
            if let Some(val) = s.strip_prefix("TMUX=") {
                if let Some(sock) = val.split(',').next().filter(|p| !p.is_empty()) {
                    socket = Some(sock.to_string());
                }
            } else if let Some(val) = s.strip_prefix("TMUX_PANE=") {
                if !val.is_empty() {
                    pane = Some(val.to_string());
                }
            }
        }
    }
    (socket, pane)
}

/// Layer 2 exact terminal capture: when the active terminal is attached to `tmux`,
/// pull the exact scrollback directly via `tmux capture-pane -p -S -80` (<20ms, zero OCR errors).
fn capture_tmux_scrollback(chain: &[i32]) -> Option<String> {
    if !cmd_exists("tmux") {
        return None;
    }

    let mut is_tmux = false;
    let mut socket: Option<String> = None;
    let mut pane: Option<String> = None;

    for &pid in chain.iter().rev() {
        let args = read_proc_cmdline_args(pid);
        if let Some(bin) = args.first() {
            let base = Path::new(bin)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if base == "tmux" || base.starts_with("tmux:") {
                is_tmux = true;
                // Check if client passed `-S <socket>`
                for win in args.windows(2) {
                    if win[0] == "-S" && !win[1].is_empty() {
                        socket = Some(win[1].clone());
                    }
                }
            }
        }
        if let Ok(env_bytes) = fs::read(format!("/proc/{pid}/environ")) {
            let (s, p) = parse_tmux_env(&env_bytes);
            if s.is_some() {
                is_tmux = true;
                socket = socket.or(s);
                pane = pane.or(p);
                break;
            }
        }
    }

    if !is_tmux {
        return None;
    }

    let mut args: Vec<String> = Vec::new();
    if let Some(ref s) = socket {
        args.push("-S".into());
        args.push(s.clone());
    }
    args.push("capture-pane".into());
    args.push("-p".into());
    args.push("-S".into());
    args.push("-80".into());
    if let Some(ref p) = pane {
        args.push("-t".into());
        args.push(p.clone());
    }

    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let raw = run_text_cmd_timeout("tmux", &arg_refs, Duration::from_millis(600));
    let non_empty: Vec<&str> = raw
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();
    if non_empty.is_empty() {
        return None;
    }
    let start = non_empty.len().saturating_sub(65);
    let joined = non_empty[start..].join("\n");
    let scrubbed = compact_screen_text(&joined, 2800);
    (!scrubbed.is_empty()).then_some(scrubbed)
}

/// Compacts raw terminal/OCR screen captures (MiniMax Code §3.6): drops empty/separator chrome,
/// collapses consecutive duplicate lines (`line (×N)`), redacts secrets, and appends an explicit
/// omission notice when exceeding `max_chars`.
fn compact_screen_text(raw: &str, max_chars: usize) -> String {
    let is_decorative = |l: &str| -> bool {
        l.chars().count() >= 6
            && l.chars().all(|c| {
                matches!(
                    c,
                    '-' | '=' | '_' | '~' | '─' | '━' | '═' | '│' | '┃' | '┌' | '┐' | '└' | '┘'
                        | '├' | '┤' | '┬' | '┴' | '┼' | '·' | '•' | ' '
                )
            })
    };
    let mut lines: Vec<(String, usize)> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim_end();
        let core = trimmed.trim();
        if core.is_empty() || is_decorative(core) {
            continue;
        }
        if let Some((prev, count)) = lines.last_mut() {
            if prev == trimmed {
                *count += 1;
                continue;
            }
        }
        lines.push((trimmed.to_string(), 1));
    }
    let rendered: Vec<String> = lines
        .into_iter()
        .map(|(l, n)| if n > 1 { format!("{l} (×{n})") } else { l })
        .collect();
    let scrubbed = redact_secrets(&rendered.join("\n"));
    let total_chars = scrubbed.chars().count();
    if total_chars <= max_chars {
        scrubbed
    } else {
        let head: String = scrubbed.chars().take(max_chars).collect();
        format!(
            "{head}\n[truncated — {} chars omitted]",
            total_chars - max_chars
        )
    }
}

fn is_readable_doc_path(path: &Path, home: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if !READABLE_DOC_EXTS.contains(&ext.as_str()) {
        return false;
    }
    // Restrict automatic screen-document reads to user files under $HOME or /tmp
    // (never system libraries, `/usr`, `/proc`, `/var`, or app cache dirs).
    let in_safe_root = path.starts_with(home) || path.starts_with("/tmp");
    if !in_safe_root {
        return false;
    }
    let path_str = path.to_string_lossy();
    !(path_str.contains("/.cache/")
        || path_str.contains("/.local/share/")
        || path_str.contains("/.local/state/")
        || path_str.contains("/.mozilla/")
        || path_str.contains("/.config/google-chrome/")
        || path_str.contains("/.config/chromium/")
        || path_str.contains("/.config/BraveSoftware/"))
}

/// Layer 2 exact document inspection: checks `/proc/<pid>/fd` (for PDF viewers like `zathura`,
/// `evince`, `folio`, `okular`, `mupdf`) and `/proc/<pid>/cmdline` + `cwd` (for editors like
/// `nvim`, `vim`, `hx`, `plain`, `zed`, `code`), then reads bounded text strictly via
/// `omafind_core::reader::read_document_safe` (enforcing `PolicyMatcher` exclusions & redaction).
/// Returns `(path, excerpt, is_complete_document)`.
fn inspect_open_document(
    root_pid: i32,
    class_lower: &str,
    terminal_fg_pid: Option<i32>,
    tree: &ProcTree,
    allow_private: bool,
) -> Option<(String, String, bool)> {
    if root_pid <= 1 {
        return None;
    }

    let is_doc_app = DOCUMENT_APP_CLASSES
        .iter()
        .any(|c| class_lower == *c || class_lower.contains(c));

    let fg_is_doc_cmd = terminal_fg_pid
        .and_then(|pid| read_proc_cmdline_args(pid).into_iter().next())
        .and_then(|bin| {
            Path::new(&bin)
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_ascii_lowercase)
        })
        .map(|base| TERMINAL_DOC_COMMANDS.contains(&base.as_str()))
        .unwrap_or(false);

    if !is_doc_app && !fg_is_doc_cmd {
        return None;
    }

    let home = home_dir();
    let mut candidate_pids = Vec::new();
    if let Some(fg) = terminal_fg_pid {
        candidate_pids.push(fg);
    }
    candidate_pids.push(root_pid);
    if let Some(kids) = tree.children.get(&root_pid) {
        candidate_pids.extend(kids.iter().copied().take(6));
    }

    let mut found_paths: Vec<PathBuf> = Vec::new();
    let mut seen = HashSet::new();

    for pid in candidate_pids {
        // 1. Check open file descriptors (PDF viewers keep their active `.pdf` open here)
        if let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) {
            for entry in fds.flatten().take(96) {
                if let Ok(target) = fs::read_link(entry.path()) {
                    if is_readable_doc_path(&target, &home) && seen.insert(target.clone()) {
                        found_paths.push(target);
                    }
                }
            }
        }
        // 2. Check command-line arguments resolved relative to `/proc/<pid>/cwd`
        let args = read_proc_cmdline_args(pid);
        let cwd = fs::read_link(format!("/proc/{pid}/cwd")).ok();
        for arg in args.iter().skip(1) {
            if arg.starts_with('-') || arg.len() > 320 {
                continue;
            }
            let raw = PathBuf::from(arg);
            let candidate = if raw.is_absolute() {
                raw
            } else if let Some(ref c) = cwd {
                c.join(raw)
            } else {
                continue;
            };
            let canon = fs::canonicalize(&candidate).unwrap_or(candidate);
            if is_readable_doc_path(&canon, &home) && seen.insert(canon.clone()) {
                found_paths.push(canon);
            }
        }
    }

    if found_paths.is_empty() {
        return None;
    }

    // Prefer `.pdf` files first (for PDF viewers), then markdown/text/code.
    found_paths.sort_by_key(|p| {
        let is_pdf = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("pdf"))
            .unwrap_or(false);
        if is_pdf { 0 } else { 1 }
    });

    let cfg = load_or_init_config().ok()?;
    let policy = PolicyMatcher::from_config(&cfg).ok()?;

    for path in found_paths.into_iter().take(3) {
        let path_str = path.to_string_lossy().into_owned();
        if let Ok(doc) = read_document_safe(
            &policy,
            &path_str,
            Some(1),
            Some(3500),
            true,
            allow_private,
            cfg.indexer.max_file_size_mb,
        ) {
            if !doc.content.trim().is_empty() {
                let is_complete = doc.end_line >= doc.total_lines;
                return Some((doc.path, doc.content, is_complete));
            }
        }
    }
    None
}

fn is_overlay_class(class_lower: &str) -> bool {
    class_lower.contains("omafind")
}

fn run_tuned_tesseract(image_bytes: &[u8]) -> Option<String> {
    if !cmd_exists("tesseract") {
        return None;
    }
    let lang = std::env::var("OMARCHY_OCR_LANGS").unwrap_or_else(|_| "eng".to_string());
    let tess_bytes = run_bytes_with_stdin(
        "tesseract",
        &[
            "stdin",
            "stdout",
            "--oem",
            "1",
            "--psm",
            "6",
            "-l",
            &lang,
            "--dpi",
            "300",
            "-c",
            "preserve_interword_spaces=1",
        ],
        image_bytes,
    )?;

    let raw_ocr = String::from_utf8_lossy(&tess_bytes);
    let scrubbed = compact_screen_text(&raw_ocr, 3000);
    (!scrubbed.is_empty()).then_some(scrubbed)
}

/// Layer 1 + Layer 3: Zero-flash native Wayland offscreen window capture via
/// `hyprland_toplevel_export_manager_v1` -> fast in-process grayscale/auto-invert PGM -> tuned Tesseract.
/// Falls back cleanly to `grim` (without moving windows) only if the compositor lacks toplevel export.
fn capture_window_ocr(
    target: &Value,
    focused_mon: Option<&Value>,
) -> Option<(String, &'static str)> {
    if !cmd_exists("tesseract") {
        return None;
    }

    // Primary path: zero-flash native Wayland offscreen compositor buffer (works even behind omafind!).
    if let Some(addr) = target.get("address").and_then(Value::as_str) {
        if let Ok(frame) = capture_hyprland_window_buffer(addr) {
            let pgm = frame_to_ocr_pgm(&frame);
            if let Some(text) = run_tuned_tesseract(&pgm) {
                return Some((text, "wayland_toplevel_ocr"));
            }
            // Capture succeeded cleanly; window simply had no readable text.
            return None;
        }
    }

    // Fallback path for non-Hyprland Wayland compositors: `grim` + tuned `tesseract` (no window hacks).
    if !cmd_exists("grim") {
        return None;
    }
    let at = target.get("at")?.as_array()?;
    let size = target.get("size")?.as_array()?;
    if at.len() < 2 || size.len() < 2 {
        return None;
    }

    let mut x = at[0].as_i64()?;
    let mut y = at[1].as_i64()?;
    let mut w = size[0].as_i64()?;
    let mut h = size[1].as_i64()?;

    if let Some(mon) = focused_mon {
        let mx = mon.get("x").and_then(Value::as_i64).unwrap_or(0);
        let my = mon.get("y").and_then(Value::as_i64).unwrap_or(0);
        let scale = mon
            .get("scale")
            .and_then(Value::as_f64)
            .filter(|&s| s > 0.1)
            .unwrap_or(1.0);
        let mw = (mon.get("width").and_then(Value::as_f64).unwrap_or(w as f64) / scale).round()
            as i64;
        let mh = (mon.get("height").and_then(Value::as_f64).unwrap_or(h as f64) / scale).round()
            as i64;
        let x2 = (x + w).min(mx + mw);
        let y2 = (y + h).min(my + mh);
        x = x.max(mx);
        y = y.max(my);
        w = (x2 - x).max(0);
        h = (y2 - y).max(0);
    }

    if w <= 10 || h <= 10 {
        return None;
    }

    let geom = format!("{x},{y} {w}x{h}");
    let png_bytes = run_bytes_with_timeout(
        "grim",
        &["-g", &geom, "-"],
        None,
        Duration::from_millis(2000),
    )?;
    run_tuned_tesseract(&png_bytes).map(|t| (t, "grim_ocr"))
}

fn client_is_omafind_overlay(c: &Value) -> bool {
    let cls = c
        .get("class")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let init_cls = c
        .get("initialClass")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    is_overlay_class(&cls) || is_overlay_class(&init_cls)
}

fn find_omafind_overlay(clients: &[Value], visible_ws_ids: &HashSet<i64>) -> Option<(String, i64)> {
    clients.iter().find_map(|c| {
        let ws_id = c
            .pointer("/workspace/id")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let mapped = c.get("mapped").and_then(Value::as_bool).unwrap_or(false);
        let hidden = c.get("hidden").and_then(Value::as_bool).unwrap_or(false);
        if mapped
            && !hidden
            && client_is_omafind_overlay(c)
            && ws_id > 0
            && (visible_ws_ids.is_empty() || visible_ws_ids.contains(&ws_id))
        {
            let addr = c.get("address").and_then(Value::as_str)?.to_string();
            Some((addr, ws_id))
        } else {
            None
        }
    })
}

/// Captures only the active primary selection (`wl-paste -p`), intentionally never reading the
/// general system clipboard (`wl-paste`) so previously copied passwords or secrets are never
/// silently attached to `/screen`, `ask --screen`, or MCP screen context payloads.
fn read_selection_and_clipboard() -> (Option<String>, Option<String>) {
    let selection = {
        let s = run_text_cmd_timeout(
            "wl-paste",
            &["-p", "--type", "text/plain", "--no-newline"],
            Duration::from_millis(600),
        )
        .trim()
        .to_string();
        if s.is_empty() {
            None
        } else {
            Some(redact_secrets(&s).chars().take(2000).collect::<String>())
        }
    };

    (selection, None)
}

/// Layer 4: Interactive region drag-select (`slurp` + `grim` -> tuned `tesseract`).
/// Temporarily hides `omafind` only while the user interactively drags the crosshair,
/// then restores & re-focuses `omafind` immediately before OCR runs.
pub fn capture_region_context() -> ScreenContextPayload {
    if !cmd_exists("slurp") || !cmd_exists("grim") || !cmd_exists("tesseract") {
        return ScreenContextPayload {
            blocked: true,
            reason: Some("Region capture requires slurp, grim, and tesseract.".into()),
            captured_at: now_ms(),
            capture_method: None,
            window: None,
            visible_windows: None,
            terminal: None,
            terminal_output: None,
            document_path: None,
            document_excerpt: None,
            selection: None,
            clipboard: None,
            ocr_text: None,
        };
    }

    let monitors = run_json_cmd("hyprctl", &["monitors", "-j"])
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let clients = run_json_cmd("hyprctl", &["clients", "-j"])
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();

    let focused_mon = monitors
        .iter()
        .find(|m| m.get("focused").and_then(Value::as_bool) == Some(true))
        .or_else(|| monitors.first());

    let mut visible_ws_ids = HashSet::new();
    if let Some(mon) = focused_mon {
        if let Some(aws) = mon
            .pointer("/activeWorkspace/id")
            .and_then(Value::as_i64)
            .filter(|&id| id != 0)
        {
            visible_ws_ids.insert(aws);
        }
    }

    let overlay = find_omafind_overlay(&clients, &visible_ws_ids);

    // Move omafind out of the way so the user can see and drag over the target region cleanly.
    if let Some((ref addr, _ws_id)) = overlay {
        let _ = run_text_cmd_timeout(
            "hyprctl",
            &[
                "dispatch",
                "movetoworkspacesilent",
                &format!("special:omafind_stash,address:{addr}"),
            ],
            Duration::from_millis(500),
        );
    }

    let geom = run_text_cmd_timeout("slurp", &[], Duration::from_secs(20))
        .trim()
        .to_string();

    let png_bytes = if !geom.is_empty() {
        run_bytes_with_timeout(
            "grim",
            &["-g", &geom, "-"],
            None,
            Duration::from_millis(2000),
        )
    } else {
        None
    };

    // Immediately restore and re-focus omafind before running OCR.
    if let Some((ref addr, ws_id)) = overlay {
        let _ = run_text_cmd_timeout(
            "hyprctl",
            &[
                "dispatch",
                "movetoworkspacesilent",
                &format!("{ws_id},address:{addr}"),
            ],
            Duration::from_millis(500),
        );
        let _ = run_text_cmd_timeout(
            "hyprctl",
            &["dispatch", "focuswindow", &format!("address:{addr}")],
            Duration::from_millis(500),
        );
    }

    if geom.is_empty() {
        return ScreenContextPayload {
            blocked: true,
            reason: Some("Region selection cancelled.".into()),
            captured_at: now_ms(),
            capture_method: None,
            window: None,
            visible_windows: None,
            terminal: None,
            terminal_output: None,
            document_path: None,
            document_excerpt: None,
            selection: None,
            clipboard: None,
            ocr_text: None,
        };
    }

    let Some(png) = png_bytes else {
        return ScreenContextPayload {
            blocked: true,
            reason: Some("Failed capturing selected screen region.".into()),
            captured_at: now_ms(),
            capture_method: None,
            window: None,
            visible_windows: None,
            terminal: None,
            terminal_output: None,
            document_path: None,
            document_excerpt: None,
            selection: None,
            clipboard: None,
            ocr_text: None,
        };
    };

    // Auto-invert dark-mode regions when `magick` is present, else feed raw PNG directly to Tesseract.
    let ocr_input = if cmd_exists("magick") {
        let mean = run_bytes_with_stdin(
            "magick",
            &["-", "-colorspace", "Gray", "-format", "%[fx:mean]", "info:"],
            &png,
        )
        .and_then(|b| String::from_utf8_lossy(&b).trim().parse::<f64>().ok())
        .unwrap_or(1.0);
        let mut m_args = vec!["-", "-colorspace", "Gray", "-resize", "150%"];
        if mean < 0.5 {
            m_args.push("-negate");
        }
        m_args.extend(["-normalize", "pgm:-"]);
        run_bytes_with_stdin("magick", &m_args, &png).unwrap_or(png)
    } else {
        png
    };

    let ocr_text = run_tuned_tesseract(&ocr_input);
    let (selection, clipboard) = read_selection_and_clipboard();

    ScreenContextPayload {
        blocked: false,
        reason: None,
        captured_at: now_ms(),
        capture_method: Some("region_ocr".into()),
        window: Some(ScreenWindowInfo {
            class_name: "region".into(),
            title: geom,
            workspace: None,
        }),
        visible_windows: None,
        terminal: None,
        terminal_output: None,
        document_path: None,
        document_excerpt: None,
        selection,
        clipboard,
        ocr_text,
    }
}

/// Captures on-demand Wayland screen context cleanly in native Rust across Layers 1–3:
/// - Zero-flash native Wayland offscreen window buffer capture (no window stashing or flicker!)
/// - Exact-text-first extraction (`tmux` scrollback, open local docs/PDFs, selection, clipboard)
/// - Tuned in-process PGM -> Tesseract OCR fallback when needed
///
/// Defaults to `allow_private = false` for open-document reads so private-local files are never
/// surfaced unless the caller explicitly authorizes local-private access.
pub fn capture_screen_context(behind_overlay: bool, do_ocr: bool) -> ScreenContextPayload {
    capture_screen_context_with_policy(behind_overlay, do_ocr, false)
}

/// Captures on-demand Wayland screen context with an explicit `allow_private` policy flag for
/// Layer 2 open-document reads.
pub fn capture_screen_context_with_policy(
    behind_overlay: bool,
    do_ocr: bool,
    allow_private: bool,
) -> ScreenContextPayload {
    let monitors = run_json_cmd("hyprctl", &["monitors", "-j"])
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let clients = run_json_cmd("hyprctl", &["clients", "-j"])
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let active_win = run_json_cmd("hyprctl", &["activewindow", "-j"]);

    let focused_mon = monitors
        .iter()
        .find(|m| m.get("focused").and_then(Value::as_bool) == Some(true))
        .or_else(|| monitors.first());

    let mut visible_ws_names = HashSet::new();
    let mut special_ws_name: Option<String> = None;
    if let Some(mon) = focused_mon {
        if let Some(aws) = mon
            .pointer("/activeWorkspace/name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            visible_ws_names.insert(aws.to_string());
        }
        if let Some(sws) = mon
            .pointer("/specialWorkspace/name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            visible_ws_names.insert(sws.to_string());
            special_ws_name = Some(sws.to_string());
        }
    }

    let mut visible_clients: Vec<&Value> = clients
        .iter()
        .filter(|c| {
            let mapped = c.get("mapped").and_then(Value::as_bool).unwrap_or(false);
            let hidden = c.get("hidden").and_then(Value::as_bool).unwrap_or(false);
            let ws_name = c
                .pointer("/workspace/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            mapped
                && !hidden
                && !client_is_omafind_overlay(c)
                && (visible_ws_names.is_empty() || visible_ws_names.contains(ws_name))
        })
        .collect();

    visible_clients.sort_by_key(|c| {
        let ws_name = c
            .pointer("/workspace/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let in_special = if special_ws_name.as_deref() == Some(ws_name) && !ws_name.is_empty() {
            0
        } else {
            1
        };
        let hist = c
            .get("focusHistoryID")
            .and_then(Value::as_i64)
            .unwrap_or(9999);
        (in_special, hist)
    });

    let target: Option<&Value> = if !behind_overlay {
        active_win
            .as_ref()
            .filter(|w| w.get("address").and_then(Value::as_str).is_some())
            .filter(|w| !client_is_omafind_overlay(w))
            .or_else(|| visible_clients.first().copied())
    } else {
        visible_clients.first().copied()
    };

    let cls = target
        .and_then(|t| t.get("class").or_else(|| t.get("initialClass")))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let cls_lower = cls.to_ascii_lowercase();
    let title = target
        .and_then(|t| t.get("title").or_else(|| t.get("initialTitle")))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let init_cls = target
        .and_then(|t| t.get("initialClass"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let init_title = target
        .and_then(|t| t.get("initialTitle"))
        .and_then(Value::as_str)
        .unwrap_or("");

    if is_sensitive_window(&cls, &title) || is_sensitive_window(init_cls, init_title) {
        let label = if !cls.is_empty() {
            cls.as_str()
        } else {
            "sensitive window"
        };
        return ScreenContextPayload {
            blocked: true,
            reason: Some(format!("Sensitive window protected ({label})")),
            captured_at: now_ms(),
            capture_method: None,
            window: Some(ScreenWindowInfo {
                class_name: cls,
                title: "[REDACTED SENSITIVE WINDOW]".to_string(),
                workspace: None,
            }),
            visible_windows: None,
            terminal: None,
            terminal_output: None,
            document_path: None,
            document_excerpt: None,
            selection: None,
            clipboard: None,
            ocr_text: None,
        };
    }

    let (selection, clipboard) = read_selection_and_clipboard();

    let target_pid = target
        .and_then(|t| t.get("pid"))
        .and_then(Value::as_i64)
        .map(|p| p as i32);

    let is_terminal = TERMINAL_CLASSES
        .iter()
        .any(|t| cls.eq_ignore_ascii_case(t));

    // Scan `/proc` once only if the target window is a terminal or a local doc/editor app.
    let needs_proc = is_terminal
        || DOCUMENT_APP_CLASSES
            .iter()
            .any(|c| cls_lower == *c || cls_lower.contains(c));
    let proc_tree = needs_proc.then(scan_proc_tree);

    let mut terminal_fg_pid: Option<i32> = None;
    let mut terminal_output: Option<String> = None;
    let terminal = if is_terminal {
        if let (Some(pid), Some(ref tree)) = (target_pid, &proc_tree) {
            inspect_terminal(pid, tree).map(|(fg_pid, chain, info)| {
                terminal_fg_pid = Some(fg_pid);
                terminal_output = capture_tmux_scrollback(&chain);
                info
            })
        } else {
            None
        }
    } else {
        None
    };

    // Layer 2: Exact local document/PDF extraction from open file descriptors & cmdline.
    let (document_path, document_excerpt, doc_is_complete) =
        if let (Some(pid), Some(ref tree)) = (target_pid, &proc_tree) {
            match inspect_open_document(pid, &cls_lower, terminal_fg_pid, tree, allow_private) {
                Some((p, excerpt, complete)) => (Some(p), Some(excerpt), complete),
                None => (None, None, false),
            }
        } else {
            (None, None, false)
        };

    // Skip pixel OCR when Layer 2 already captured 100% lossless exact screen content
    // (either exact `tmux` pane scrollback or a complete local file).
    // For multi-page PDFs / long scrolled files, browsers, and non-tmux terminals, run Layer 1
    // zero-flash native Wayland offscreen buffer OCR so the currently visible viewport is captured.
    let exact_covers_viewport = terminal_output.is_some() || doc_is_complete;

    let (ocr_text, mut capture_method) = if do_ocr && !exact_covers_viewport {
        match target.and_then(|t| capture_window_ocr(t, focused_mon)) {
            Some((text, method)) => (Some(text), Some(method.to_string())),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    if capture_method.is_none() {
        if terminal_output.is_some() {
            capture_method = Some("exact_tmux_pane".into());
        } else if document_excerpt.is_some() {
            capture_method = Some("exact_open_document".into());
        } else if selection.is_some() {
            capture_method = Some("selection".into());
        } else if clipboard.is_some() {
            capture_method = Some("clipboard".into());
        } else {
            capture_method = Some("window_metadata".into());
        }
    } else if document_excerpt.is_some() {
        capture_method = Some(format!(
            "exact_doc+{}",
            capture_method.as_deref().unwrap_or("ocr")
        ));
    }

    let target_addr = target.and_then(|t| t.get("address")).and_then(Value::as_str);
    let other_windows: Vec<ScreenWindowInfo> = visible_clients
        .iter()
        .filter(|c| c.get("address").and_then(Value::as_str) != target_addr)
        .filter_map(|c| {
            let c_cls = c.get("class").and_then(Value::as_str).unwrap_or("");
            let c_title = c.get("title").and_then(Value::as_str).unwrap_or("");
            let c_init_cls = c.get("initialClass").and_then(Value::as_str).unwrap_or("");
            let c_init_title = c.get("initialTitle").and_then(Value::as_str).unwrap_or("");
            if is_sensitive_window(c_cls, c_title)
                || is_sensitive_window(c_init_cls, c_init_title)
            {
                return None;
            }
            Some(ScreenWindowInfo {
                class_name: c_cls.to_string(),
                title: redact_secrets(c_title),
                workspace: None,
            })
        })
        .take(5)
        .collect();

    let window = if !cls.is_empty() || !title.is_empty() {
        Some(ScreenWindowInfo {
            class_name: cls,
            title: redact_secrets(&title),
            workspace: target
                .and_then(|t| t.pointer("/workspace/name"))
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    } else {
        None
    };

    ScreenContextPayload {
        blocked: false,
        reason: None,
        captured_at: now_ms(),
        capture_method,
        window,
        visible_windows: (!other_windows.is_empty()).then_some(other_windows),
        terminal,
        terminal_output,
        document_path,
        document_excerpt,
        selection,
        clipboard,
        ocr_text,
    }
}

pub fn write_screen_snapshot(payload: &ScreenContextPayload) -> Result<(), String> {
    let target = screen_context_path();
    if let Some(parent) = target.parent() {
        ensure_secure_dir(parent).map_err(|e| format!("Failed preparing runtime dir: {e}"))?;
    }
    let tmp = target.with_extension(format!("json.{}.tmp", std::process::id()));
    let body = serde_json::to_string(payload).map_err(|e| e.to_string())?;
    fs::write(&tmp, body).map_err(|e| format!("Failed writing screen snapshot: {e}"))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    fs::rename(&tmp, &target).map_err(|e| format!("Failed committing screen snapshot: {e}"))?;
    let _ = ensure_secure_file(&target);
    Ok(())
}

pub fn cmd_context(behind: bool, no_ocr: bool, region: bool, as_json: bool) -> Result<(), String> {
    let payload = if region {
        capture_region_context()
    } else {
        capture_screen_context(behind, !no_ocr)
    };
    if as_json || !std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        println!(
            "{}",
            serde_json::to_string(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", payload.format_for_prompt());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tmux_environ_socket_and_pane() {
        let env = b"PATH=/usr/bin\0TMUX=/tmp/tmux-1000/default,12345,0\0TMUX_PANE=%3\0HOME=/home/user\0";
        let (sock, pane) = parse_tmux_env(env);
        assert_eq!(sock.as_deref(), Some("/tmp/tmux-1000/default"));
        assert_eq!(pane.as_deref(), Some("%3"));
    }

    #[test]
    fn compact_screen_text_strips_chrome_collapses_dupes_and_notes_truncation() {
        let raw = "──────────\n\nline ok\nline ok\nline ok\n========\nend";
        let out = compact_screen_text(raw, 200);
        assert_eq!(out, "line ok (×3)\nend");

        let long = "abcdefghij".repeat(5);
        let clipped = compact_screen_text(&long, 12);
        assert!(clipped.starts_with("abcdefghijab\n[truncated — 38 chars omitted]"));
    }

    #[test]
    fn formats_exact_terminal_and_doc_fields() {
        let payload = ScreenContextPayload {
            blocked: false,
            reason: None,
            captured_at: 1,
            capture_method: Some("exact_tmux_pane".into()),
            window: Some(ScreenWindowInfo {
                class_name: "foot".into(),
                title: "demo-app".into(),
                workspace: None,
            }),
            visible_windows: None,
            terminal: Some(TerminalContextInfo {
                cwd: Some("/home/user/projects/demo-app".into()),
                command: Some("bash".into()),
            }),
            terminal_output: Some("ls: unrecognized option '--invalid-flag'".into()),
            document_path: Some("/home/user/projects/demo-app/README.md".into()),
            document_excerpt: Some("# Demo App".into()),
            selection: None,
            clipboard: None,
            ocr_text: None,
        };
        let prompt = payload.format_for_prompt();
        assert!(prompt.contains("Terminal CWD: /home/user/projects/demo-app"));
        assert!(prompt.contains("Terminal Output (exact):\nls: unrecognized option '--invalid-flag'"));
        assert!(prompt.contains("Open Document (/home/user/projects/demo-app/README.md):\n# Demo App"));
    }
}
