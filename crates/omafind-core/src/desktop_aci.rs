//! Agent S / OS Agents-inspired Desktop Agent-Computer Interface (ACI) for Omarchy / Hyprland.
//!
//! Provides:
//! 1. **Compact Desktop Perception (`DesktopStateSnapshot`)**: token-dense 1-line-per-window
//!    observation across Hyprland workspaces (`<15ms` via `hyprctl -j`), automatically redacting
//!    password managers and private browsing window titles.
//! 2. **Post-Action Semantic Diff (`diff_desktop_state`)**: reports only added, closed, moved,
//!    retitled, or refocused windows after an action (MiniMax Code §3.6 / Hybrid Computer Use).
//! 3. **Safe Gated Actions**: reversible navigation (`focus_window`, `switch_workspace`,
//!    `launch_app_with_diff`) runs cleanly with automatic post-action diff; destructive actions
//!    (`close_window`) fail closed unless explicitly confirmed.

use crate::apps::{launch_desktop_app, search_desktop_apps_cached};
use crate::redact::redact_secrets;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopWindow {
    pub ref_id: String,
    pub address: String,
    pub workspace_id: i32,
    pub workspace_name: String,
    pub class: String,
    pub title: String,
    pub focused: bool,
    pub floating: bool,
    pub hidden: bool,
    pub sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopStateSnapshot {
    pub active_workspace_id: i32,
    pub active_workspace_name: String,
    pub active_window_address: Option<String>,
    pub windows: Vec<DesktopWindow>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopDiff {
    pub workspace_changed: Option<(i32, i32)>,
    pub focus_changed: Option<(String, String)>,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<String>,
}

impl DesktopDiff {
    pub fn is_empty(&self) -> bool {
        self.workspace_changed.is_none()
            && self.focus_changed.is_none()
            && self.added.is_empty()
            && self.removed.is_empty()
            && self.changed.is_empty()
    }

    pub fn render_compact(&self) -> String {
        if self.is_empty() {
            return "No visible desktop changes.".to_string();
        }
        let mut lines = Vec::new();
        if let Some((a, b)) = self.workspace_changed {
            lines.push(format!("~ workspace: {a} -> {b}"));
        }
        if let Some((ref a, ref b)) = self.focus_changed {
            lines.push(format!("~ focus: {a} -> {b}"));
        }
        for line in &self.added {
            lines.push(format!("+ {line}"));
        }
        for line in &self.removed {
            lines.push(format!("- {line}"));
        }
        for line in &self.changed {
            lines.push(format!("~ {line}"));
        }
        lines.join("\n")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopActionResult {
    pub action: String,
    pub target: String,
    pub ok: bool,
    pub message: String,
    pub diff: DesktopDiff,
}

/// Returns `true` for password managers, auth prompts, and private/incognito browser windows
/// whose titles must never be exposed to LLMs or MCP clients (delegates to unified `redact::is_sensitive_window`).
pub fn is_sensitive_window(class: &str, title: &str) -> bool {
    crate::redact::is_sensitive_window(class, title)
}

fn sanitize_title(class: &str, title: &str) -> (String, bool) {
    if is_sensitive_window(class, title) {
        return ("[redacted sensitive window]".to_string(), true);
    }
    let clean: String = redact_secrets(title)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(96)
        .collect();
    (clean, false)
}

fn run_hyprctl_json(subcmd: &str) -> Result<Value, String> {
    let out = Command::new("hyprctl")
        .args(["-j", subcmd])
        .output()
        .map_err(|e| format!("Failed invoking hyprctl -j {subcmd}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("hyprctl -j {subcmd} failed: {}", stderr.trim()));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("Invalid JSON from hyprctl -j {subcmd}: {e}"))
}

/// Parses Hyprland `activeworkspace`, `activewindow`, and `clients` JSON into a compact,
/// privacy-scrubbed `DesktopStateSnapshot` (deterministic & testable offline).
pub fn parse_hyprland_snapshot(
    active_ws: &Value,
    active_win: &Value,
    clients: &Value,
) -> DesktopStateSnapshot {
    let active_workspace_id = active_ws
        .get("id")
        .and_then(Value::as_i64)
        .unwrap_or(1) as i32;
    let active_workspace_name = active_ws
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| active_workspace_id.to_string());
    let active_window_address = active_win
        .get("address")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "0x0")
        .map(String::from);

    let mut raw_windows: Vec<DesktopWindow> = Vec::new();
    if let Some(arr) = clients.as_array() {
        for item in arr {
            let mapped = item.get("mapped").and_then(Value::as_bool).unwrap_or(true);
            if !mapped {
                continue;
            }
            let address = item
                .get("address")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if address.is_empty() {
                continue;
            }
            let ws_id = item
                .pointer("/workspace/id")
                .and_then(Value::as_i64)
                .unwrap_or(0) as i32;
            let ws_name = item
                .pointer("/workspace/name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| ws_id.to_string());
            let class = item
                .get("class")
                .or_else(|| item.get("initialClass"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let raw_title = item
                .get("title")
                .or_else(|| item.get("initialTitle"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let (title, sensitive) = sanitize_title(&class, raw_title);
            let floating = item.get("floating").and_then(Value::as_bool).unwrap_or(false);
            let hidden = item.get("hidden").and_then(Value::as_bool).unwrap_or(false);
            let focused = active_window_address
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case(&address));

            raw_windows.push(DesktopWindow {
                ref_id: String::new(),
                address,
                workspace_id: ws_id,
                workspace_name: ws_name,
                class,
                title,
                focused,
                floating,
                hidden,
                sensitive,
            });
        }
    }

    // Deterministic order: active workspace first, then workspace ID ascending, focused first.
    raw_windows.sort_by(|a, b| {
        let a_act = a.workspace_id == active_workspace_id;
        let b_act = b.workspace_id == active_workspace_id;
        b_act
            .cmp(&a_act)
            .then_with(|| a.workspace_id.cmp(&b.workspace_id))
            .then_with(|| b.focused.cmp(&a.focused))
            .then_with(|| a.class.cmp(&b.class))
            .then_with(|| a.address.cmp(&b.address))
    });
    for (idx, w) in raw_windows.iter_mut().enumerate() {
        w.ref_id = format!("w{}", idx + 1);
    }

    DesktopStateSnapshot {
        active_workspace_id,
        active_workspace_name,
        active_window_address,
        windows: raw_windows,
    }
}

impl DesktopStateSnapshot {
    /// Compact MiniMax-style 1-line-per-window observation bounded to `max_windows`.
    pub fn render_compact(&self, max_windows: usize) -> String {
        let cap = max_windows.clamp(1, 40);
        let mut lines = vec![format!(
            "Desktop (Hyprland) | Active workspace: {} ({}) | Open windows: {}",
            self.active_workspace_id,
            self.active_workspace_name,
            self.windows.len()
        )];
        for w in self.windows.iter().take(cap) {
            let mut flags = Vec::new();
            if w.focused {
                flags.push("active");
            }
            if w.floating {
                flags.push("floating");
            }
            if w.hidden {
                flags.push("hidden");
            }
            let flag_str = if flags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", flags.join(","))
            };
            lines.push(format!(
                "{} [ws:{}] {} \"{}\"{} ({})",
                w.ref_id, w.workspace_name, w.class, w.title, flag_str, w.address
            ));
        }
        if self.windows.len() > cap {
            lines.push(format!(
                "[+{} more window(s) omitted]",
                self.windows.len() - cap
            ));
        }
        lines.join("\n")
    }

    /// Resolves a window target by `ref_id` (`w1`), exact `address` (`0x...`), or case-insensitive
    /// substring match against `class` or `title`.
    pub fn resolve_window(&self, target: &str) -> Option<&DesktopWindow> {
        let t = target.trim();
        if t.is_empty() {
            return None;
        }
        let tl = t.to_ascii_lowercase();
        self.windows
            .iter()
            .find(|w| w.ref_id.eq_ignore_ascii_case(t) || w.address.eq_ignore_ascii_case(t))
            .or_else(|| {
                self.windows.iter().find(|w| {
                    w.class.to_ascii_lowercase().contains(&tl)
                        || (!w.sensitive && w.title.to_ascii_lowercase().contains(&tl))
                })
            })
    }
}

/// Computes a compact semantic diff between two Hyprland desktop snapshots.
pub fn diff_desktop_state(
    before: &DesktopStateSnapshot,
    after: &DesktopStateSnapshot,
) -> DesktopDiff {
    let mut diff = DesktopDiff::default();
    if before.active_workspace_id != after.active_workspace_id {
        diff.workspace_changed = Some((before.active_workspace_id, after.active_workspace_id));
    }

    let b_map: HashMap<&str, &DesktopWindow> = before
        .windows
        .iter()
        .map(|w| (w.address.as_str(), w))
        .collect();
    let a_map: HashMap<&str, &DesktopWindow> = after
        .windows
        .iter()
        .map(|w| (w.address.as_str(), w))
        .collect();

    let fmt_win = |w: &DesktopWindow| format!("{} [ws:{}] {} \"{}\"", w.ref_id, w.workspace_name, w.class, w.title);

    if before.active_window_address != after.active_window_address {
        let from_lbl = before
            .active_window_address
            .as_deref()
            .and_then(|a| b_map.get(a))
            .map(|w| fmt_win(w))
            .unwrap_or_else(|| "(none)".into());
        let to_lbl = after
            .active_window_address
            .as_deref()
            .and_then(|a| a_map.get(a))
            .map(|w| fmt_win(w))
            .unwrap_or_else(|| "(none)".into());
        diff.focus_changed = Some((from_lbl, to_lbl));
    }

    for w in &after.windows {
        match b_map.get(w.address.as_str()) {
            None => diff.added.push(fmt_win(w)),
            Some(prev) => {
                if prev.workspace_id != w.workspace_id {
                    diff.changed.push(format!(
                        "{} {} moved ws:{} -> ws:{}",
                        w.ref_id, w.class, prev.workspace_name, w.workspace_name
                    ));
                } else if prev.title != w.title {
                    diff.changed.push(format!(
                        "{} {} title \"{}\" -> \"{}\"",
                        w.ref_id, w.class, prev.title, w.title
                    ));
                }
            }
        }
    }
    for w in &before.windows {
        if !a_map.contains_key(w.address.as_str()) {
            diff.removed.push(fmt_win(w));
        }
    }
    diff
}

/// Captures the live Hyprland desktop state snapshot (`<15ms`).
pub fn capture_desktop_state() -> Result<DesktopStateSnapshot, String> {
    let active_ws = run_hyprctl_json("activeworkspace")?;
    let active_win = run_hyprctl_json("activewindow").unwrap_or(Value::Null);
    let clients = run_hyprctl_json("clients")?;
    Ok(parse_hyprland_snapshot(&active_ws, &active_win, &clients))
}

fn hypr_dispatch(args: &[&str]) -> Result<(), String> {
    let mut cmd = Command::new("hyprctl");
    cmd.arg("dispatch");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed invoking hyprctl dispatch: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("hyprctl dispatch failed: {}", stderr.trim()));
    }
    // Hyprland `hyprctl dispatch` exits 0 even on errors like "Invalid dispatcher" / "Window not found".
    let stdout = String::from_utf8_lossy(&out.stdout);
    let trimmed = stdout.trim();
    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("ok") {
        return Err(format!("hyprctl dispatch rejected: {trimmed}"));
    }
    Ok(())
}

/// Focuses a window by `ref_id` (`w1`), `address` (`0x...`), or class/title match,
/// returning an automatic post-action semantic diff.
pub fn focus_window(target: &str) -> Result<DesktopActionResult, String> {
    let before = capture_desktop_state()?;
    let win = before
        .resolve_window(target)
        .ok_or_else(|| format!("No open window matched '{target}'."))?
        .clone();
    let addr_arg = format!("address:{}", win.address);
    hypr_dispatch(&["focuswindow", &addr_arg])?;
    std::thread::sleep(std::time::Duration::from_millis(120));
    let after = capture_desktop_state()?;
    let diff = diff_desktop_state(&before, &after);
    Ok(DesktopActionResult {
        action: "focus_window".into(),
        target: format!("{} ({})", win.class, win.address),
        ok: true,
        message: format!("Focused {} \"{}\"", win.class, win.title),
        diff,
    })
}

/// Switches to a Hyprland workspace by ID (`1..=20`), returning a post-action semantic diff.
pub fn switch_workspace(workspace_id: i32) -> Result<DesktopActionResult, String> {
    if !(1..=20).contains(&workspace_id) {
        return Err(format!(
            "Workspace ID {workspace_id} out of safe range (1..=20)."
        ));
    }
    let before = capture_desktop_state()?;
    let ws_str = workspace_id.to_string();
    hypr_dispatch(&["workspace", &ws_str])?;
    std::thread::sleep(std::time::Duration::from_millis(120));
    let after = capture_desktop_state()?;
    let diff = diff_desktop_state(&before, &after);
    Ok(DesktopActionResult {
        action: "switch_workspace".into(),
        target: ws_str.clone(),
        ok: true,
        message: format!("Switched to workspace {ws_str}"),
        diff,
    })
}

/// Moves a window to a target Hyprland workspace (`1..=20`), returning a post-action semantic diff.
pub fn move_window_to_workspace(
    target: &str,
    workspace_id: i32,
    follow: bool,
) -> Result<DesktopActionResult, String> {
    if !(1..=20).contains(&workspace_id) {
        return Err(format!(
            "Workspace ID {workspace_id} out of safe range (1..=20)."
        ));
    }
    let before = capture_desktop_state()?;
    let win = before
        .resolve_window(target)
        .ok_or_else(|| format!("No open window matched '{target}'."))?
        .clone();
    let dispatcher = if follow {
        "movetoworkspace"
    } else {
        "movetoworkspacesilent"
    };
    let arg = format!("{workspace_id},address:{}", win.address);
    hypr_dispatch(&[dispatcher, &arg])?;
    std::thread::sleep(std::time::Duration::from_millis(120));
    let after = capture_desktop_state()?;
    let diff = diff_desktop_state(&before, &after);
    Ok(DesktopActionResult {
        action: "move_window".into(),
        target: format!("{} -> ws:{workspace_id}", win.class),
        ok: true,
        message: format!("Moved {} \"{}\" to workspace {workspace_id}", win.class, win.title),
        diff,
    })
}

/// Toggles floating state on a Hyprland window, returning a post-action semantic diff.
pub fn toggle_window_floating(target: &str) -> Result<DesktopActionResult, String> {
    let before = capture_desktop_state()?;
    let win = before
        .resolve_window(target)
        .ok_or_else(|| format!("No open window matched '{target}'."))?
        .clone();
    let arg = format!("address:{}", win.address);
    hypr_dispatch(&["togglefloating", &arg])?;
    std::thread::sleep(std::time::Duration::from_millis(120));
    let after = capture_desktop_state()?;
    let diff = diff_desktop_state(&before, &after);
    Ok(DesktopActionResult {
        action: "toggle_floating".into(),
        target: format!("{} ({})", win.class, win.address),
        ok: true,
        message: format!("Toggled floating on {} \"{}\"", win.class, win.title),
        diff,
    })
}

/// Closes a Hyprland window by `ref_id`, `address`, or unambiguous class/title match.
/// High-stakes guardrail (MiniMax Code §4.1 / ESPA): fails closed unless `confirmed == true`,
/// refuses ambiguous substring matches, and refuses to close sensitive/password-manager windows.
pub fn close_window(target: &str, confirmed: bool) -> Result<DesktopActionResult, String> {
    let before = capture_desktop_state()?;
    let t = target.trim();
    let tl = t.to_ascii_lowercase();
    let exact = before
        .windows
        .iter()
        .find(|w| w.ref_id.eq_ignore_ascii_case(t) || w.address.eq_ignore_ascii_case(t));
    let win = if let Some(w) = exact {
        w.clone()
    } else {
        let matches: Vec<&DesktopWindow> = before
            .windows
            .iter()
            .filter(|w| {
                w.class.to_ascii_lowercase().contains(&tl)
                    || (!w.sensitive && w.title.to_ascii_lowercase().contains(&tl))
            })
            .collect();
        if matches.is_empty() {
            return Err(format!("No open window matched '{target}'."));
        }
        if matches.len() > 1 {
            let refs: Vec<String> = matches
                .iter()
                .map(|w| format!("{} ({} {})", w.address, w.class, w.ref_id))
                .collect();
            return Err(format!(
                "Ambiguous close target '{target}' matched {} windows ({}). Pass an exact window address (0x...).",
                matches.len(),
                refs.join(", ")
            ));
        }
        matches[0].clone()
    };
    if win.sensitive {
        return Err(format!(
            "Blocked: refusing to close sensitive/protected window ({}).",
            win.class
        ));
    }
    if !confirmed {
        return Err(format!(
            "Confirmation required to close {} \"{}\" ({}). Re-run with --confirm.",
            win.class, win.title, win.address
        ));
    }
    let addr_arg = format!("address:{}", win.address);
    hypr_dispatch(&["closewindow", &addr_arg])?;
    std::thread::sleep(std::time::Duration::from_millis(180));
    let after = capture_desktop_state()?;
    let diff = diff_desktop_state(&before, &after);
    Ok(DesktopActionResult {
        action: "close_window".into(),
        target: format!("{} ({})", win.class, win.address),
        ok: true,
        message: format!("Closed {} \"{}\"", win.class, win.title),
        diff,
    })
}

/// Launches an installed Omarchy desktop or web app via `apps.rs` (`uwsm-app` + `gtk-launch`)
/// and returns a post-action semantic desktop diff.
pub fn launch_app_with_diff(query: &str) -> Result<DesktopActionResult, String> {
    let matches = search_desktop_apps_cached(query, 1);
    let top = matches
        .first()
        .ok_or_else(|| format!("No installed app matched '{query}'."))?;
    let before = capture_desktop_state().ok();
    launch_desktop_app(&top.app)?;
    std::thread::sleep(std::time::Duration::from_millis(350));
    let diff = match (before, capture_desktop_state().ok()) {
        (Some(b), Some(a)) => diff_desktop_state(&b, &a),
        _ => DesktopDiff::default(),
    };
    Ok(DesktopActionResult {
        action: "launch_app".into(),
        target: top.app.name.clone(),
        ok: true,
        message: format!("Launched {} ({})", top.app.name, top.app.id),
        diff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_sensitive_windows_and_computes_semantic_diff() {
        let ws1 = json!({"id": 1, "name": "1"});
        let aw1 = json!({"address": "0x1"});
        let c1 = json!([
            {"address": "0x1", "mapped": true, "workspace": {"id": 1, "name": "1"}, "class": "ghostty", "title": "omafind", "floating": false, "hidden": false},
            {"address": "0x2", "mapped": true, "workspace": {"id": 2, "name": "2"}, "class": "1Password", "title": "Vault - Secret", "floating": false, "hidden": false}
        ]);
        let s1 = parse_hyprland_snapshot(&ws1, &aw1, &c1);
        assert_eq!(s1.windows.len(), 2);
        assert!(s1.windows[0].focused);
        assert!(s1.windows[1].sensitive);
        assert_eq!(s1.windows[1].title, "[redacted sensitive window]");
        assert!(!s1.render_compact(10).contains("Vault - Secret"));

        let ws2 = json!({"id": 2, "name": "2"});
        let aw2 = json!({"address": "0x3"});
        let c2 = json!([
            {"address": "0x1", "mapped": true, "workspace": {"id": 1, "name": "1"}, "class": "ghostty", "title": "omafind — updated", "floating": false, "hidden": false},
            {"address": "0x3", "mapped": true, "workspace": {"id": 2, "name": "2"}, "class": "firefox", "title": "Docs", "floating": false, "hidden": false}
        ]);
        let s2 = parse_hyprland_snapshot(&ws2, &aw2, &c2);
        let diff = diff_desktop_state(&s1, &s2);
        let rendered = diff.render_compact();
        assert!(rendered.contains("~ workspace: 1 -> 2"), "got: {rendered}");
        assert!(rendered.contains("+ w1 [ws:2] firefox \"Docs\""), "got: {rendered}");
        assert!(rendered.contains("- w2 [ws:2] 1Password"), "got: {rendered}");
        assert!(rendered.contains("title \"omafind\" -> \"omafind — updated\""), "got: {rendered}");
    }
}
