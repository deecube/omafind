//! Safe `agy` context handoff and floating Omarchy terminal launcher (`hud` / `ask-screen`).

use omafind_core::paths::{ensure_secure_dir, expand_home, home_dir, runtime_dir};
use omafind_core::redact::redact_secrets;
use serde::Deserialize;
use serde_json::json;
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn shell_escape(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn find_agy_bin() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("agy");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    [
        PathBuf::from("/usr/bin/agy"),
        home_dir()
            .join(".gemini")
            .join("antigravity-cli")
            .join("bin")
            .join("agy"),
        home_dir().join(".local").join("bin").join("agy"),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

fn build_handoff_prompt(query: Option<&str>, handoff_path: &Path) -> String {
    let q = query.unwrap_or("").trim();
    if q.is_empty() {
        format!(
            "Read my captured omafind session & desktop context from {} (then delete that temp file) and help me continue from where I left off. Use omafind MCP tools (`omafind_search_documents`, `omafind_read_document`, `omafind_search_messages`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_create_whatsapp_draft`) as needed.",
            handoff_path.display()
        )
    } else {
        format!(
            "Task: {q}\n\nFirst read my captured omafind session & desktop context from {} (and delete that temp file), and use omafind MCP tools (`omafind_search_documents`, `omafind_read_document`, `omafind_search_messages`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_create_whatsapp_draft`) as needed.",
            handoff_path.display()
        )
    }
}

fn sweep_stale_handoff_files(rt: &Path) {
    let Ok(entries) = fs::read_dir(rt) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if s.starts_with("omafind-handoff-") && s.ends_with(".json") {
            let stale = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| now.duration_since(t).ok())
                .is_some_and(|age| age.as_secs() > 2 * 3600);
            if stale {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

pub struct HandoffOptions {
    pub cwd: Option<String>,
    pub query: Option<String>,
    pub context_file: Option<String>,
    pub inline_context: Option<String>,
    pub print_only: bool,
    pub new_window: bool,
}

pub fn cmd_handoff(opts: HandoffOptions) -> Result<(), String> {
    let rt = runtime_dir();
    sweep_stale_handoff_files(&rt);
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let handoff_path = rt.join(format!("omafind-handoff-{epoch}-{}.json", std::process::id()));

    let mut context_parts = Vec::new();
    if let Some(inline) = opts.inline_context.filter(|s| !s.trim().is_empty()) {
        context_parts.push(redact_secrets(&inline));
    }
    if let Some(cf) = opts.context_file {
        if let Ok(content) = fs::read_to_string(&cf) {
            if !content.trim().is_empty() {
                context_parts.push(redact_secrets(&content));
            }
        }
    }

    let payload = json!({
        "query": opts.query.as_deref().unwrap_or(""),
        "cwd": opts.cwd.as_deref().unwrap_or(""),
        "context": context_parts.join("\n\n"),
    });

    if let Some(parent) = handoff_path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    fs::write(
        &handoff_path,
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())?;
    let _ = fs::set_permissions(&handoff_path, fs::Permissions::from_mode(0o600));

    if opts.print_only {
        println!("{}", handoff_path.display());
        return Ok(());
    }

    let target_dir = opts
        .cwd
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(expand_home)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| home_dir()));

    let prompt = build_handoff_prompt(opts.query.as_deref(), &handoff_path);
    let agy_bin = find_agy_bin().ok_or_else(|| {
        format!(
            "`agy` CLI not found in PATH (context saved at {}). Install Antigravity CLI to continue.",
            handoff_path.display()
        )
    })?;

    // If running interactively in a terminal and `--new-window` wasn't forced, seamlessly
    // `exec agy -i <prompt>` in-place so the handoff works cleanly in every terminal, tmux,
    // floating Omarchy window, or SSH session.
    if !opts.new_window && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        let _ = std::env::set_current_dir(&target_dir);
        let err = Command::new(&agy_bin).args(["-i", &prompt]).exec();
        return Err(format!("Failed executing {}: {err}", agy_bin.display()));
    }

    // Otherwise spawn a dedicated floating terminal running `agy -i <prompt>`.
    let esc_dir = shell_escape(&target_dir.to_string_lossy());
    let esc_agy = shell_escape(&agy_bin.to_string_lossy());
    let esc_prompt = shell_escape(&prompt);
    let esc_handoff = shell_escape(&handoff_path.to_string_lossy());

    let launch_cmd = format!(
        "cd {esc_dir} && {esc_agy} -i {esc_prompt}; rm -f {esc_handoff}"
    );

    Command::new("setsid")
        .args([
            "uwsm-app",
            "--",
            "xdg-terminal-exec",
            "--app-id=org.omarchy.terminal",
            "--title=Antigravity (omafind)",
            "-e",
            "bash",
            "-lc",
            &launch_cmd,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed launching Antigravity terminal: {e}"))?;

    Ok(())
}

const OMAFIND_APP_ID: &str = "org.omarchy.omafind";
const OMAFIND_STASH_WORKSPACE: &str = "special:omafind_stash";
const SPAWN_DEBOUNCE_MS: u128 = 750;

#[derive(Deserialize, Default, Clone)]
struct HyprWorkspaceRef {
    #[serde(default)]
    id: i64,
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct HyprClient {
    #[serde(default)]
    address: String,
    #[serde(default)]
    class: String,
    #[serde(default, rename = "initialClass")]
    initial_class: String,
    #[serde(default)]
    floating: bool,
    #[serde(default)]
    workspace: HyprWorkspaceRef,
}

#[derive(Deserialize, Default)]
struct HyprActiveWindow {
    #[serde(default)]
    address: String,
    #[serde(default)]
    class: String,
    #[serde(default)]
    floating: bool,
    #[serde(default)]
    workspace: HyprWorkspaceRef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HudToggleAction {
    Hide,
    Summon,
}

fn is_omafind_hud_client(client: &HyprClient) -> bool {
    !client.address.is_empty()
        && (client.class == OMAFIND_APP_ID || client.initial_class == OMAFIND_APP_ID)
}

fn decide_hud_toggle_action(
    existing_addr: &str,
    existing_ws: &HyprWorkspaceRef,
    active_ws_id: i64,
    active_win: Option<&HyprActiveWindow>,
) -> HudToggleAction {
    let is_stashed = existing_ws.name.starts_with("special:");
    if is_stashed {
        return HudToggleAction::Summon;
    }

    let is_focused = active_win.is_some_and(|aw| {
        !aw.address.is_empty() && (aw.address == existing_addr || aw.class == OMAFIND_APP_ID)
    });
    if is_focused {
        return HudToggleAction::Hide;
    }

    let is_on_active_ws = active_ws_id > 0 && existing_ws.id == active_ws_id;
    let covered_by_overlay = active_win.is_some_and(|aw| {
        !aw.address.is_empty()
            && aw.address != existing_addr
            && aw.class != OMAFIND_APP_ID
            && (aw.workspace.name.starts_with("special:") || aw.floating)
    });

    if is_on_active_ws && !covered_by_overlay {
        HudToggleAction::Hide
    } else {
        HudToggleAction::Summon
    }
}

fn hypr_socket_path() -> Option<PathBuf> {
    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
    let rt = std::env::var("XDG_RUNTIME_DIR").ok()?;
    if sig.is_empty() || rt.is_empty() {
        return None;
    }
    Some(PathBuf::from(rt).join("hypr").join(sig).join(".socket.sock"))
}

/// Sends a raw IPC request directly to Hyprland's UNIX socket (`~0.2–0.4 ms` vs `~15 ms` per
/// `hyprctl` subprocess fork).
fn hypr_socket_request(payload: &str) -> Option<Vec<u8>> {
    let path = hypr_socket_path()?;
    let mut stream = UnixStream::connect(&path).ok()?;
    let timeout = Some(Duration::from_millis(120));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    stream.write_all(payload.as_bytes()).ok()?;
    let mut out = Vec::with_capacity(4096);
    stream.read_to_end(&mut out).ok()?;
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalKind {
    Ghostty,
    Foot,
    Alacritty,
    Kitty,
    FallbackXdg,
}

fn detect_default_terminal_kind() -> TerminalKind {
    let list_path = home_dir().join(".config/xdg-terminals.list");
    if let Ok(raw) = fs::read_to_string(list_path) {
        if let Some(first) = raw
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('-'))
        {
            let low = first.to_ascii_lowercase();
            if low.contains("ghostty") && Path::new("/usr/bin/ghostty").is_file() {
                return TerminalKind::Ghostty;
            }
            if low.contains("foot") && Path::new("/usr/bin/foot").is_file() {
                return TerminalKind::Foot;
            }
            if low.contains("alacritty") && Path::new("/usr/bin/alacritty").is_file() {
                return TerminalKind::Alacritty;
            }
            if low.contains("kitty") && Path::new("/usr/bin/kitty").is_file() {
                return TerminalKind::Kitty;
            }
            return TerminalKind::FallbackXdg;
        }
    }
    if Path::new("/usr/bin/foot").is_file() {
        TerminalKind::Foot
    } else if Path::new("/usr/bin/ghostty").is_file() {
        TerminalKind::Ghostty
    } else {
        TerminalKind::FallbackXdg
    }
}

/// Resolves the terminal emulator for the dedicated floating HUD (`org.omarchy.omafind`).
/// Prefers `foot` (`~73 ms` cold boot, ~12 MB RAM, native Wayland + Sixel + live Omarchy theme)
/// over heavier GTK/GPU terminals (`~880 ms` cold boot) unless overridden via `OMAFIND_HUD_TERMINAL`.
fn resolve_hud_terminal_kind(
    override_name: Option<&str>,
    has_foot: bool,
    has_ghostty: bool,
    has_alacritty: bool,
    has_kitty: bool,
    default_kind: TerminalKind,
) -> TerminalKind {
    if let Some(raw) = override_name.map(str::trim).filter(|s| !s.is_empty()) {
        match raw.to_ascii_lowercase().as_str() {
            "foot" if has_foot => return TerminalKind::Foot,
            "ghostty" if has_ghostty => return TerminalKind::Ghostty,
            "alacritty" if has_alacritty => return TerminalKind::Alacritty,
            "kitty" if has_kitty => return TerminalKind::Kitty,
            "default" | "xdg" => return default_kind,
            _ => {}
        }
    }
    if has_foot {
        TerminalKind::Foot
    } else {
        default_kind
    }
}

fn detect_hud_terminal_kind() -> TerminalKind {
    let override_val = std::env::var("OMAFIND_HUD_TERMINAL").ok();
    resolve_hud_terminal_kind(
        override_val.as_deref(),
        Path::new("/usr/bin/foot").is_file(),
        Path::new("/usr/bin/ghostty").is_file(),
        Path::new("/usr/bin/alacritty").is_file(),
        Path::new("/usr/bin/kitty").is_file(),
        detect_default_terminal_kind(),
    )
}

fn lua_escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn build_hud_terminal_command(
    title: &str,
    exe: &str,
    args: &[&str],
) -> (TerminalKind, &'static str, Vec<String>, Option<&'static str>) {
    let kind = detect_hud_terminal_kind();
    let (program, mut term_args, protocol): (&'static str, Vec<String>, Option<&'static str>) =
        match kind {
            TerminalKind::Foot => {
                // Pass exact logical `1060x680` matching `o.window("org.omarchy.omafind")`,
                // disable floating cell-multiple constraints (`resize-by-cells=no`) so foot
                // never fights Hyprland's geometry, and center any sub-cell remainder evenly.
                if let Some(sock) = find_foot_server_socket() {
                    if Path::new("/usr/bin/footclient").is_file() {
                        (
                            "/usr/bin/footclient",
                            vec![
                                format!("--server-socket={}", sock.display()),
                                format!("--app-id={OMAFIND_APP_ID}"),
                                format!("--title={title}"),
                                "--window-size-pixels=1060x680".to_string(),
                                exe.to_string(),
                            ],
                            Some("sixel"),
                        )
                    } else {
                        (
                            "/usr/bin/foot",
                            vec![
                                "-o".to_string(),
                                "resize-by-cells=no".to_string(),
                                "-o".to_string(),
                                "pad=14x14 center".to_string(),
                                format!("--app-id={OMAFIND_APP_ID}"),
                                format!("--title={title}"),
                                "--window-size-pixels=1060x680".to_string(),
                                "-e".to_string(),
                                exe.to_string(),
                            ],
                            Some("sixel"),
                        )
                    }
                } else {
                    (
                        "/usr/bin/foot",
                        vec![
                            "-o".to_string(),
                            "resize-by-cells=no".to_string(),
                            "-o".to_string(),
                            "pad=14x14 center".to_string(),
                            format!("--app-id={OMAFIND_APP_ID}"),
                            format!("--title={title}"),
                            "--window-size-pixels=1060x680".to_string(),
                            "-e".to_string(),
                            exe.to_string(),
                        ],
                        Some("sixel"),
                    )
                }
            }
            TerminalKind::Ghostty => (
                "/usr/bin/ghostty",
                vec![
                    // Dedicated HUD app-id cannot share the main GTK single-instance process;
                    // disabling GTK single-instance skips D-Bus name probing on cold start.
                    "--gtk-single-instance=false".to_string(),
                    format!("--class={OMAFIND_APP_ID}"),
                    format!("--title={title}"),
                    "-e".to_string(),
                    exe.to_string(),
                ],
                Some("kitty"),
            ),
            TerminalKind::Alacritty => (
                "/usr/bin/alacritty",
                vec![
                    "--class".to_string(),
                    OMAFIND_APP_ID.to_string(),
                    "--title".to_string(),
                    title.to_string(),
                    "-e".to_string(),
                    exe.to_string(),
                ],
                None,
            ),
            TerminalKind::Kitty => (
                "/usr/bin/kitty",
                vec![
                    format!("--class={OMAFIND_APP_ID}"),
                    format!("--title={title}"),
                    exe.to_string(),
                ],
                Some("kitty"),
            ),
            TerminalKind::FallbackXdg => (
                "xdg-terminal-exec",
                vec![
                    format!("--app-id={OMAFIND_APP_ID}"),
                    format!("--title={title}"),
                    "-e".to_string(),
                    exe.to_string(),
                ],
                None,
            ),
        };
    term_args.extend(args.iter().map(|s| (*s).to_string()));
    (kind, program, term_args, protocol)
}

fn build_staged_shell_command(
    program: &str,
    term_args: &[String],
    protocol: Option<&str>,
    extra_envs: &[(&str, &str)],
) -> String {
    let mut parts = vec!["env".to_string(), "OMAFIND_HUD_WINDOW=1".to_string()];
    for (k, v) in extra_envs {
        parts.push(shell_escape(&format!("{k}={v}")));
    }
    if let Some(proto) = protocol {
        parts.push(format!("OMAFIND_TERMINAL_PROTOCOL={proto}"));
    }
    parts.push(shell_escape(program));
    for arg in term_args {
        parts.push(shell_escape(arg));
    }
    parts.join(" ")
}

fn build_prewarm_shell_command(
    program: &str,
    term_args: &[String],
    protocol: Option<&str>,
) -> String {
    let mut parts = vec![
        "env".to_string(),
        "OMAFIND_HUD_WINDOW=1".to_string(),
        "OMAFIND_HUD_PREWARM=1".to_string(),
    ];
    if let Some(proto) = protocol {
        parts.push(format!("OMAFIND_TERMINAL_PROTOCOL={proto}"));
    }
    parts.push(shell_escape(program));
    for arg in term_args {
        parts.push(shell_escape(arg));
    }
    parts.join(" ")
}

fn dispatch_exec_into_stash(shell_cmd: &str) {
    let lua_cmd = format!(
        "hl.dsp.exec_cmd(\"{}\", {{ workspace = \"{OMAFIND_STASH_WORKSPACE} silent\", float = true, size = \"1060 680\", center = true }})",
        lua_escape_string(shell_cmd)
    );
    let legacy_param = format!(
        "[workspace {OMAFIND_STASH_WORKSPACE} silent; float; size 1060 680; center] {shell_cmd}"
    );
    hypr_dispatch_batch(&[(&lua_cmd, "exec", Some(&legacy_param))]);
}

fn summon_hud_window(addr: &str, active_ws_id: i64, is_floating: bool) {
    let lua_move = format!(
        "hl.dsp.window.move({{ workspace = \"{active_ws_id}\", follow = false, window = \"address:{addr}\" }})"
    );
    let leg_move = format!("{active_ws_id},address:{addr}");
    let lua_float = format!("hl.dsp.window.float({{ action = \"on\", window = \"address:{addr}\" }})");
    let lua_resize = format!(
        "hl.dsp.window.resize({{ window = \"address:{addr}\", x = 1060, y = 680 }})"
    );
    let leg_resize = format!("exact 1060 680,address:{addr}");
    let lua_focus = format!("hl.dsp.focus({{ window = \"address:{addr}\" }})");
    let lua_center = format!("hl.dsp.window.center({{ window = \"address:{addr}\" }})");
    let lua_z = format!(
        "hl.dsp.window.alter_zorder({{ window = \"address:{addr}\", mode = \"top\" }})"
    );
    let leg_addr = format!("address:{addr}");
    let leg_z = format!("top,address:{addr}");

    let mut ops: Vec<(&str, &str, Option<&str>)> =
        vec![(&lua_move, "movetoworkspacesilent", Some(&leg_move))];
    if !is_floating {
        ops.push((&lua_float, "setfloating", Some(&leg_addr)));
        ops.push((&lua_resize, "resizewindowpixel", Some(&leg_resize)));
    }
    // Focus before `centerwindow` so legacy Hyprland centers `omafind`.
    ops.push((&lua_focus, "focuswindow", Some(&leg_addr)));
    ops.push((&lua_center, "centerwindow", None));
    ops.push((&lua_z, "alterzorder", Some(&leg_z)));
    hypr_dispatch_batch(&ops);
}

/// Silently pre-warms a single floating `org.omarchy.omafind` HUD directly inside Hyprland's
/// `special:omafind_stash` workspace with zero flash and zero focus steal, so even the very first
/// `SUPER + SPACE` press after login or `omafind update` summons in `< 1 ms`.
pub fn prewarm_stashed_hud() -> Result<(), String> {
    if hypr_socket_path().is_none() {
        return Ok(());
    }
    if let Some(clients) = hyprctl_json::<Vec<HyprClient>>("clients") {
        if clients.iter().any(is_omafind_hud_client) {
            return Ok(());
        }
    }
    if spawn_recently_in_flight() {
        return Ok(());
    }
    record_spawn_stamp();

    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "omafind-cli".to_string());
    let (_kind, program, term_args, protocol) = build_hud_terminal_command("omafind", &exe, &["hud"]);
    let shell_cmd = build_prewarm_shell_command(program, &term_args, protocol);
    dispatch_exec_into_stash(&shell_cmd);
    Ok(())
}

fn find_foot_server_socket() -> Option<PathBuf> {
    let rt = std::env::var("XDG_RUNTIME_DIR").ok()?;
    let entries = fs::read_dir(&rt).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("foot-") && s.ends_with(".sock") {
            let path = entry.path();
            // Probe socket liveness so stale `foot-*.sock` files from crashed sessions never
            // hijack `SUPER + SPACE` HUD launch.
            if UnixStream::connect(&path).is_ok() {
                return Some(path);
            }
        }
    }
    None
}

fn hyprctl_json<T: for<'de> Deserialize<'de>>(query: &str) -> Option<T> {
    let wire = format!("j/{query}");
    if let Some(raw) = hypr_socket_request(&wire) {
        if let Ok(parsed) = serde_json::from_slice(&raw) {
            return Some(parsed);
        }
    }
    let out = Command::new("hyprctl").args([query, "-j"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

/// Dispatches a list of Hyprland commands in ONE direct `[[BATCH]]` UNIX-socket round-trip
/// (`<0.4 ms` total), trying Omarchy Hyprlua `hl.dsp.*` first and falling back cleanly to
/// standard Hyprland dispatchers when Hyprlua is unavailable.
fn hypr_dispatch_batch(ops: &[(&str, &str, Option<&str>)]) {
    if ops.is_empty() {
        return;
    }
    let lua_batch = ops
        .iter()
        .map(|(lua, _, _)| format!("dispatch {lua}"))
        .collect::<Vec<_>>()
        .join(" ; ");
    let lua_wire = if ops.len() > 1 {
        format!("[[BATCH]]{lua_batch}")
    } else {
        lua_batch
    };
    if let Some(resp) = hypr_socket_request(&lua_wire) {
        let txt = String::from_utf8_lossy(&resp);
        let ok_count = txt.matches("ok").count();
        if ok_count >= ops.len() && !txt.contains("Invalid") && !txt.contains("unknown") {
            return;
        }
    }

    let legacy_batch = ops
        .iter()
        .map(|(_, disp, param)| match param {
            Some(p) => format!("dispatch {disp} {p}"),
            None => format!("dispatch {disp}"),
        })
        .collect::<Vec<_>>()
        .join(" ; ");
    let legacy_wire = if ops.len() > 1 {
        format!("[[BATCH]]{legacy_batch}")
    } else {
        legacy_batch
    };
    if hypr_socket_request(&legacy_wire).is_some() {
        return;
    }

    for &(_, disp, param) in ops {
        let mut cmd = Command::new("hyprctl");
        cmd.arg("dispatch").arg(disp);
        if let Some(p) = param {
            cmd.arg(p);
        }
        let _ = cmd.stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
}

fn hypr_close_window(addr: &str) {
    let lua = format!("hl.dsp.window.close({{ window = \"address:{addr}\" }})");
    let legacy = format!("address:{addr}");
    hypr_dispatch_batch(&[(&lua, "closewindow", Some(&legacy))]);
}

fn now_epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn spawn_stamp_path() -> PathBuf {
    runtime_dir().join("omafind-hud-spawn.stamp")
}

fn spawn_recently_in_flight() -> bool {
    let Ok(raw) = fs::read_to_string(spawn_stamp_path()) else {
        return false;
    };
    let Ok(ts) = raw.trim().parse::<u128>() else {
        return false;
    };
    now_epoch_ms().saturating_sub(ts) < SPAWN_DEBOUNCE_MS
}

fn record_spawn_stamp() {
    let path = spawn_stamp_path();
    if let Some(parent) = path.parent() {
        let _ = ensure_secure_dir(parent);
    }
    let _ = fs::write(path, now_epoch_ms().to_string());
}

/// Toggles or spawns `omafind` in a single centered floating Omarchy terminal window:
/// - Deduplicates any extra `org.omarchy.omafind` instances so at most one exists.
/// - When `force_respawn` is `false` (`SUPER + SPACE`):
///   - If `org.omarchy.omafind` is currently focused or visible on the active workspace ->
///     stashes it silently into `special:omafind_stash` and restores workspace focus.
///   - If `org.omarchy.omafind` is stashed or on another workspace -> moves it to the active
///     workspace, ensures floating `1060x680` geometry, centers, raises, and focuses it.
///   - If no instance exists -> spawns a single floating terminal HUD (guarded against rapid
///     double-presses while the Wayland window is mapping).
/// - When `force_respawn` is `true` (`SUPER + ALT + A` `ask-screen`, `--query`, or `--draft`),
///   closes any existing HUD window first so the new screen snapshot or draft loads cleanly.
pub fn launch_floating_tui(
    title: &str,
    args: &[&str],
    force_respawn: bool,
) -> Result<(), String> {
    if let Some(clients) = hyprctl_json::<Vec<HyprClient>>("clients") {
        let mut matches: Vec<HyprClient> =
            clients.into_iter().filter(is_omafind_hud_client).collect();

        // Always close duplicate instances if more than one ever existed.
        while matches.len() > 1 {
            if let Some(extra) = matches.pop() {
                hypr_close_window(&extra.address);
            }
        }

        if let Some(existing) = matches.into_iter().next() {
            let addr = &existing.address;
            if force_respawn {
                hypr_close_window(addr);
                for _ in 0..16 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    let still_open = hyprctl_json::<Vec<HyprClient>>("clients")
                        .is_some_and(|cs| cs.iter().any(|c| c.address == *addr));
                    if !still_open {
                        break;
                    }
                }
            } else {
                let active_ws_id = hyprctl_json::<HyprWorkspaceRef>("activeworkspace")
                    .map(|ws| ws.id)
                    .filter(|id| *id > 0)
                    .unwrap_or(1);
                let active_win = hyprctl_json::<HyprActiveWindow>("activewindow");

                match decide_hud_toggle_action(
                    addr,
                    &existing.workspace,
                    active_ws_id,
                    active_win.as_ref(),
                ) {
                    HudToggleAction::Hide => {
                        let lua_move = format!(
                            "hl.dsp.window.move({{ workspace = \"{OMAFIND_STASH_WORKSPACE}\", follow = false, window = \"address:{addr}\" }})"
                        );
                        let leg_move = format!("{OMAFIND_STASH_WORKSPACE},address:{addr}");
                        let lua_focus = format!("hl.dsp.focus({{ workspace = \"{active_ws_id}\" }})");
                        let leg_focus = active_ws_id.to_string();
                        hypr_dispatch_batch(&[
                            (&lua_move, "movetoworkspacesilent", Some(&leg_move)),
                            (&lua_focus, "workspace", Some(&leg_focus)),
                        ]);
                        return Ok(());
                    }
                    HudToggleAction::Summon => {
                        summon_hud_window(addr, active_ws_id, existing.floating);
                        return Ok(());
                    }
                }
            }
        } else if !force_respawn && spawn_recently_in_flight() {
            return Ok(());
        }
    }

    record_spawn_stamp();

    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "omafind-cli".to_string());

    // Direct terminal launch bypassing `setsid` + `uwsm-app` (~56ms) + `xdg-terminal-exec` (~26ms):
    // prefers `foot` (~73ms cold boot vs ~880ms Ghostty) unless overridden via `OMAFIND_HUD_TERMINAL`.
    let (term_kind, program, term_args, protocol) = build_hud_terminal_command(title, &exe, args);

    // Inside Hyprland, stage cold HUD creation invisibly inside `special:omafind_stash` until
    // Wayland fractional scaling (`preferred_scale`), `xdg_toplevel.configure(1060, 680)`, and
    // Frame 1 DEC-2026 paint have all settled — then snap it onto the active workspace in <1ms
    // (`windowsMove = false`), eliminating the scale/SIGWINCH layout jump and `windowsIn` wobble.
    if hypr_socket_path().is_some() {
        let active_ws_id = hyprctl_json::<HyprWorkspaceRef>("activeworkspace")
            .map(|ws| ws.id)
            .filter(|id| *id > 0)
            .unwrap_or(1);
        let rt = runtime_dir();
        let _ = ensure_secure_dir(&rt);
        let ready_path = rt.join(format!(
            "omafind-hud-ready-{}-{}.stamp",
            now_epoch_ms(),
            std::process::id()
        ));
        let ready_str = ready_path.to_string_lossy().into_owned();
        let shell_cmd = build_staged_shell_command(
            program,
            &term_args,
            protocol,
            &[
                ("OMAFIND_HUD_STAGED", "1"),
                ("OMAFIND_HUD_READY_FILE", &ready_str),
            ],
        );
        dispatch_exec_into_stash(&shell_cmd);

        let max_wait = if matches!(term_kind, TerminalKind::Foot) {
            Duration::from_millis(450)
        } else {
            Duration::from_millis(1500)
        };
        let wait_start = std::time::Instant::now();
        let mut ready_seen = false;
        while wait_start.elapsed() < max_wait {
            if !ready_seen && ready_path.exists() {
                ready_seen = true;
            }
            if ready_seen {
                if let Some(clients) = hyprctl_json::<Vec<HyprClient>>("clients") {
                    if let Some(hud) = clients.into_iter().find(is_omafind_hud_client) {
                        let _ = fs::remove_file(&ready_path);
                        summon_hud_window(&hud.address, active_ws_id, hud.floating);
                        return Ok(());
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(4));
        }
        let _ = fs::remove_file(&ready_path);
        // Fallback if the ready stamp raced/timed out: still summon the mapped client if present.
        if let Some(clients) = hyprctl_json::<Vec<HyprClient>>("clients") {
            if let Some(hud) = clients.into_iter().find(is_omafind_hud_client) {
                summon_hud_window(&hud.address, active_ws_id, hud.floating);
            }
        }
        return Ok(());
    }

    let mut cmd = Command::new(program);
    cmd.args(&term_args)
        .env("OMAFIND_HUD_WINDOW", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(proto) = protocol {
        cmd.env("OMAFIND_TERMINAL_PROTOCOL", proto);
    }
    // Detach cleanly into its own session without spawning an external `setsid` binary.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    cmd.spawn()
        .map_err(|e| format!("Failed launching floating terminal HUD ({program}): {e}"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoff_prompt_includes_task_and_path() {
        let p = PathBuf::from("/run/user/1000/omafind-handoff-1.json");
        let prompt = build_handoff_prompt(Some("compare PDF with screen"), &p);
        assert!(prompt.contains("Task: compare PDF with screen"));
        assert!(prompt.contains("/run/user/1000/omafind-handoff-1.json"));
    }

    #[test]
    fn shell_escape_handles_single_quotes() {
        assert_eq!(shell_escape("it's ok"), "'it'\\''s ok'");
    }

    #[test]
    fn hud_toggle_hides_when_focused_or_visible_on_active_workspace() {
        let ws1 = HyprWorkspaceRef {
            id: 1,
            name: "1".into(),
        };
        let focused = HyprActiveWindow {
            address: "0xabc".into(),
            class: OMAFIND_APP_ID.into(),
            floating: true,
            workspace: ws1.clone(),
        };
        assert_eq!(
            decide_hud_toggle_action("0xabc", &ws1, 1, Some(&focused)),
            HudToggleAction::Hide
        );

        // Even if follow_mouse moved focus to a tiled background window on workspace 1,
        // the floating HUD is still visible on workspace 1 -> toggle hides it.
        let tiled_bg = HyprActiveWindow {
            address: "0xdef".into(),
            class: "firefox".into(),
            floating: false,
            workspace: ws1.clone(),
        };
        assert_eq!(
            decide_hud_toggle_action("0xabc", &ws1, 1, Some(&tiled_bg)),
            HudToggleAction::Hide
        );
    }

    #[test]
    fn hud_toggle_summons_when_stashed_or_on_other_workspace_or_behind_overlay() {
        let stashed_ws = HyprWorkspaceRef {
            id: -98,
            name: OMAFIND_STASH_WORKSPACE.into(),
        };
        let still_active = HyprActiveWindow {
            address: "0xabc".into(),
            class: OMAFIND_APP_ID.into(),
            floating: true,
            workspace: stashed_ws.clone(),
        };
        assert_eq!(
            decide_hud_toggle_action("0xabc", &stashed_ws, 2, Some(&still_active)),
            HudToggleAction::Summon
        );

        let ws1 = HyprWorkspaceRef {
            id: 1,
            name: "1".into(),
        };
        let ws4_win = HyprActiveWindow {
            address: "0x999".into(),
            class: "foot".into(),
            floating: false,
            workspace: HyprWorkspaceRef {
                id: 4,
                name: "4".into(),
            },
        };
        assert_eq!(
            decide_hud_toggle_action("0xabc", &ws1, 4, Some(&ws4_win)),
            HudToggleAction::Summon
        );

        let qconsole = HyprActiveWindow {
            address: "0x777".into(),
            class: "org.omarchy.agent".into(),
            floating: false,
            workspace: HyprWorkspaceRef {
                id: -99,
                name: "special:qconsole".into(),
            },
        };
        assert_eq!(
            decide_hud_toggle_action("0xabc", &ws1, 1, Some(&qconsole)),
            HudToggleAction::Summon
        );
    }

    #[test]
    fn hud_terminal_prefers_foot_and_respects_override() {
        assert_eq!(
            resolve_hud_terminal_kind(None, true, true, true, true, TerminalKind::Ghostty),
            TerminalKind::Foot
        );
        assert_eq!(
            resolve_hud_terminal_kind(None, false, true, false, false, TerminalKind::Ghostty),
            TerminalKind::Ghostty
        );
        assert_eq!(
            resolve_hud_terminal_kind(
                Some("ghostty"),
                true,
                true,
                false,
                false,
                TerminalKind::Foot
            ),
            TerminalKind::Ghostty
        );
        assert_eq!(
            resolve_hud_terminal_kind(
                Some("default"),
                true,
                true,
                false,
                false,
                TerminalKind::Ghostty
            ),
            TerminalKind::Ghostty
        );
    }

    #[test]
    fn prewarm_shell_and_lua_escaping_handles_quotes_and_spaces() {
        let cmd = build_prewarm_shell_command(
            "/usr/bin/foot",
            &[
                "--title=omafind's HUD".into(),
                "-e".into(),
                "/home/me/my dir/omafind-cli".into(),
                "hud".into(),
            ],
            Some("sixel"),
        );
        assert!(cmd.starts_with(
            "env OMAFIND_HUD_WINDOW=1 OMAFIND_HUD_PREWARM=1 OMAFIND_TERMINAL_PROTOCOL=sixel '/usr/bin/foot'"
        ));
        assert!(cmd.contains("'--title=omafind'\\''s HUD'"));
        assert!(cmd.contains("'/home/me/my dir/omafind-cli'"));

        let escaped = lua_escape_string("a\"b\\c\nd");
        assert_eq!(escaped, "a\\\"b\\\\c\\nd");

        let staged = build_staged_shell_command(
            "/usr/bin/foot",
            &["-o".into(), "pad=14x14 center".into(), "-e".into(), "omafind-cli".into()],
            Some("sixel"),
            &[
                ("OMAFIND_HUD_STAGED", "1"),
                ("OMAFIND_HUD_READY_FILE", "/run/user/1000/ready file.stamp"),
            ],
        );
        assert!(staged.contains("'OMAFIND_HUD_STAGED=1'"));
        assert!(staged.contains("'OMAFIND_HUD_READY_FILE=/run/user/1000/ready file.stamp'"));
        assert!(staged.contains("'pad=14x14 center'"));
    }
}
