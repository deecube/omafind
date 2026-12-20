//! Conversational Claude Code / `agy`-style Rust TUI for `omafind` (`ratatui` + `crossterm`).

mod clipboard;
mod code_render;
mod email_render;
mod img_render;
mod input;
mod link_preview;
mod render;
mod sources_nav;
pub mod state;
mod theme;
mod worker;

use crossterm::event::{
    self, DisableFocusChange, DisableMouseCapture, EnableFocusChange, EnableMouseCapture, Event,
    KeyEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use state::{AppAction, AppState, ChatTurn, ToolStep, TuiLaunchOptions, UiMode};
use std::io::{self, Write};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use worker::{spawn_status_refresh, WorkerEvent};

pub use state::{EditorOutcome, EditorTarget, ScopeTab, TuiLaunchOptions as LaunchOptions};

/// Outcome returned when the user exits or hands off the session to Antigravity CLI (`agy`).
pub enum TuiExitAction {
    Done,
    HandoffAgy {
        query: String,
        transcript: String,
        screen_context: Option<String>,
    },
}

/// RAII terminal guard guaranteeing raw mode + alternate screen are always restored,
/// even on panic or early error.
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self, String> {
        enable_raw_mode().map_err(|e| format!("Failed enabling raw mode: {e}"))?;
        let mut stdout = io::stdout();
        execute!(
            stdout,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableFocusChange,
            crossterm::cursor::Hide
        )
        .map_err(|e| format!("Failed entering alternate screen: {e}"))?;
        let backend = CrosstermBackend::new(stdout);
        let terminal =
            Terminal::new(backend).map_err(|e| format!("Failed initializing terminal: {e}"))?;
        Ok(Self { terminal })
    }

    fn leave(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            self.terminal.backend_mut(),
            DisableFocusChange,
            DisableMouseCapture,
            LeaveAlternateScreen
        );
        let _ = self.terminal.show_cursor();
    }

    fn reenter(&mut self) -> Result<(), String> {
        enable_raw_mode().map_err(|e| format!("Failed re-enabling raw mode: {e}"))?;
        execute!(
            self.terminal.backend_mut(),
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableFocusChange
        )
        .map_err(|e| format!("Failed re-entering alternate screen: {e}"))?;
        self.terminal
            .clear()
            .map_err(|e| format!("Failed clearing terminal: {e}"))?;
        let _ = self.terminal.hide_cursor();
        Ok(())
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        self.leave();
    }
}

/// Runs the interactive conversational `omafind` TUI until exit or `agy` handoff.
/// `edit_draft_cb` is invoked with the terminal cleanly restored so `$EDITOR` runs natively.
pub async fn run_tui<F, Fut>(
    opts: TuiLaunchOptions,
    mut edit_cb: F,
) -> Result<TuiExitAction, String>
where
    F: FnMut(EditorTarget) -> Fut,
    Fut: std::future::Future<Output = Result<EditorOutcome, String>>,
{
    let mut app = AppState::new(opts);
    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();

    // Kick off daemon status + top recent chats + live Omarchy theme watcher BEFORE entering raw
    // mode and probing terminal graphics capabilities so IPC & keyring work overlap with startup.
    spawn_status_refresh(tx.clone());
    worker::spawn_load_recent_chat_history(tx.clone());
    worker::spawn_omarchy_theme_watcher(tx.clone(), app.theme);
    if app.mode == UiMode::Search || !app.query.trim().is_empty() {
        input::trigger_search(&mut app, &tx);
    }

    let mut guard = TerminalGuard::enter()?;
    app.image_picker = img_render::init_terminal_picker();

    // Coalesce initial StatusLoaded + ChatHistoryLoaded + pre-warmed AttentionDigest AND (for
    // floating Wayland HUD terminals under fractional scaling) hold Frame 1 until `foot`'s initial
    // `preferred_scale` + `xdg_toplevel.configure` SIGWINCH settles so Frame 1 paints ONCE at exact
    // final geometry in a single DEC Mode 2026 frame with zero resize or font-scale jitter.
    let start_at = Instant::now();
    let is_hud = std::env::var_os("OMAFIND_HUD_WINDOW").is_some();
    let mut ready_file: Option<std::path::PathBuf> = std::env::var_os("OMAFIND_HUD_READY_FILE")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from);
    let mut initial_paint_pending = true;
    let initial_data_deadline = start_at + Duration::from_millis(55);
    let initial_geom_deadline = start_at + Duration::from_millis(130);
    let mut initial_cell_px = img_render::query_terminal_cell_pixels();
    let mut saw_scale_settle = !is_hud;
    let mut last_resize_at: Option<Instant> = None;
    let mut window_focused = std::env::var_os("OMAFIND_HUD_PREWARM").is_none()
        && std::env::var_os("OMAFIND_HUD_STAGED").is_none();
    let mut last_focus_refresh = Instant::now();
    let mut focus_refresh_coalesce: Option<Instant> = None;
    let mut focus_refresh_dirty = false;
    let mut needs_redraw = false;
    let mut token_redraw_pending = false;
    let mut last_reveal_at = Instant::now();
    let mut last_anim_tick = Instant::now();

    loop {
        while let Ok(ev) = rx.try_recv() {
            let is_tok = matches!(ev, WorkerEvent::AiToken { .. });
            let is_focus_bg_ev = matches!(
                ev,
                WorkerEvent::StatusLoaded(_)
                    | WorkerEvent::AttentionDigestUpdated(_)
                    | WorkerEvent::ChatHistoryLoaded { .. }
            );
            let is_plan_milestone = matches!(
                ev,
                WorkerEvent::AiPlanPlanningStarted { .. }
                    | WorkerEvent::AiPlanCreated { .. }
                    | WorkerEvent::AiPlanAbandoned { .. }
                    | WorkerEvent::AiPlanStepUpdated { .. }
                    | WorkerEvent::AiPlanSynthesisUpdated { .. }
            );
            apply_worker_event(&mut app, ev, &tx);
            if initial_paint_pending {
                continue;
            }
            if is_focus_bg_ev && focus_refresh_coalesce.is_some() {
                focus_refresh_dirty = true;
                continue;
            }
            if is_tok {
                token_redraw_pending = true;
            } else {
                needs_redraw = true;
            }
            // Flush an immediate atomic frame on each DAG plan transition so fast local steps
            // visibly animate `Pending -> Running -> Completed` instead of coalescing unseen.
            if is_plan_milestone {
                break;
            }
        }
        if let Some(draft) = app.pending_edit_draft.take() {
            guard.leave();
            let res = edit_cb(EditorTarget::Draft(draft)).await;
            guard.reenter()?;
            match res {
                Ok(EditorOutcome::Draft(updated)) => {
                    app.status_banner = Some(format!(
                        "Saved draft {} — open /drafts (Ctrl+S to send).",
                        updated.draft_id
                    ));
                    spawn_status_refresh(tx.clone());
                }
                Ok(EditorOutcome::File { .. }) => {}
                Err(err) => {
                    app.status_banner = Some(format!("Edit error: {err}"));
                }
            }
            needs_redraw = true;
        }

        if let Some(deadline) = focus_refresh_coalesce {
            if Instant::now() >= deadline {
                focus_refresh_coalesce = None;
                if std::mem::take(&mut focus_refresh_dirty) {
                    needs_redraw = true;
                }
            }
        }
        while let Ok((cache_key, proto)) = app.sixel_rx.try_recv() {
            app.pending_sixel_keys.remove(&cache_key);
            if !app.chat_image_protocols.contains_key(&cache_key) {
                if app.chat_image_protocols.len() >= 128 {
                    let mut evicted = false;
                    for _ in 0..app.chat_image_order.len() {
                        if let Some(old) = app.chat_image_order.pop_front() {
                            if !app.active_sixel_keys.contains(&old) {
                                app.chat_image_protocols.remove(&old);
                                evicted = true;
                                break;
                            }
                            app.chat_image_order.push_back(old);
                        }
                    }
                    if !evicted {
                        app.chat_image_protocols.clear();
                        app.chat_image_order.clear();
                    }
                }
                app.chat_image_order.push_back(cache_key.clone());
            }
            app.chat_image_protocols.insert(cache_key.clone(), proto);
            if !initial_paint_pending && app.active_sixel_keys.contains(&cache_key) {
                needs_redraw = true;
            }
        }

        if initial_paint_pending {
            let now = Instant::now();
            let digest_settled = !app.status.running || app.status.attention_digest.is_some();
            let data_ready = (app.status.loaded
                && app.history_loaded
                && digest_settled
                && (app.mode != UiMode::Search || !app.search_in_flight))
                || now >= initial_data_deadline;
            let quiet_after_resize = last_resize_at
                .is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_millis(10));
            let geom_ready = !is_hud
                || now >= initial_geom_deadline
                || (saw_scale_settle && quiet_after_resize)
                || (img_render::query_terminal_cell_pixels().is_some()
                    && now.saturating_duration_since(start_at) >= Duration::from_millis(85)
                    && quiet_after_resize);
            if data_ready && geom_ready {
                app.image_picker = img_render::init_terminal_picker();
                initial_paint_pending = false;
                needs_redraw = true;
            }
        }

        const STREAM_FRAME_MS: u64 = 8;
        const SPINNER_FRAME_MS: u64 = 55;
        let is_streaming = app.is_ai_streaming();
        let has_unrevealed = app
            .active_streaming_turn()
            .is_some_and(state::ChatTurn::has_unrevealed_text);

        if !initial_paint_pending && is_streaming {
            let since_reveal = last_reveal_at.elapsed();
            if (has_unrevealed || token_redraw_pending)
                && since_reveal >= Duration::from_millis(STREAM_FRAME_MS)
            {
                let advanced = app
                    .active_streaming_turn_mut()
                    .is_some_and(|t| t.advance_reveal(since_reveal.as_millis() as u64));
                last_reveal_at = Instant::now();
                token_redraw_pending = false;
                if advanced {
                    needs_redraw = true;
                }
                if app
                    .active_streaming_turn()
                    .is_some_and(|t| t.streaming && t.generation_finished && !t.has_unrevealed_text())
                {
                    if let Some(turn) = app.active_streaming_turn_mut() {
                        turn.streaming = false;
                        turn.invalidate_cache();
                    }
                    needs_redraw = true;
                }
            } else if !has_unrevealed {
                if app
                    .active_streaming_turn()
                    .is_some_and(|t| t.streaming && t.generation_finished)
                {
                    if let Some(turn) = app.active_streaming_turn_mut() {
                        turn.streaming = false;
                        turn.invalidate_cache();
                    }
                    needs_redraw = true;
                } else if last_anim_tick.elapsed() >= Duration::from_millis(SPINNER_FRAME_MS) {
                    needs_redraw = true;
                }
            }
        } else if !initial_paint_pending && token_redraw_pending {
            needs_redraw = true;
            token_redraw_pending = false;
        }

        if needs_redraw {
            // DEC Mode 2026 synchronized output: makes every frame update 100% atomic in `foot`
            // and modern terminals, eliminating mid-frame cursor jumps, spinner flicker, and
            // stale Sixel pixels when graphics scroll or load.
            let _ = io::stdout().write_all(b"\x1b[?2026h");
            if app.sixel_dirty {
                let _ = guard.terminal.clear();
                app.sixel_dirty = false;
            }
            let draw_res = guard
                .terminal
                .draw(|f| render::draw_ui(f, &mut app))
                .map(|_| ())
                .map_err(|e| format!("Render error: {e}"));
            if draw_res.is_ok() && app.sixel_dirty {
                let _ = guard.terminal.clear();
                app.sixel_dirty = false;
                let _ = guard.terminal.draw(|f| render::draw_ui(f, &mut app));
            }
            let _ = io::stdout().write_all(b"\x1b[?2026l");
            let _ = io::stdout().flush();
            draw_res?;
            if let Some(path) = ready_file.take() {
                // Give the terminal emulator one brief tick to read the flushed DEC-2026 frame
                // and commit its Wayland surface before the launcher snaps it onto the active
                // workspace, ensuring Frame 0 on screen is already fully painted.
                std::thread::sleep(Duration::from_millis(6));
                let _ = std::fs::write(path, b"1");
            }
            needs_redraw = false;
            token_redraw_pending = false;
            let now = Instant::now();
            last_anim_tick = now;
        }

        // Flush debounced live search (0ms for in-memory Apps catalog, 120ms for daemon IPC).
        if let Some(dirty_at) = app.search_dirty_at {
            let debounce_ms = if app.mode == UiMode::Search && app.scope == ScopeTab::Apps {
                0
            } else {
                120
            };
            if dirty_at.elapsed() >= Duration::from_millis(debounce_ms) {
                input::trigger_search(&mut app, &tx);
                if !initial_paint_pending {
                    needs_redraw = true;
                }
            }
        }

        // Advance poll pacing only while streaming (120 FPS text glide / ~18 FPS spinner) — 0 idle redraws.
        // When hidden/unfocused in `special:omafind_stash`, drop idle wakeups to ~3 Hz (~0.0% CPU)
        // while `poll(2)` still wakes in microseconds on `FocusGained` or keypress.
        let poll_ms = if needs_redraw {
            0
        } else if initial_paint_pending {
            initial_geom_deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(2) as u64
        } else if let Some(deadline) = focus_refresh_coalesce {
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(2) as u64
        } else if has_unrevealed || token_redraw_pending {
            Duration::from_millis(STREAM_FRAME_MS)
                .saturating_sub(last_reveal_at.elapsed())
                .as_millis()
                .max(1) as u64
        } else if app.search_in_flight
            || app.preview_task.as_ref().is_some_and(|h| !h.is_finished())
            || !app.pending_sixel_keys.is_empty()
        {
            6
        } else if is_streaming {
            Duration::from_millis(SPINNER_FRAME_MS)
                .saturating_sub(last_anim_tick.elapsed())
                .as_millis()
                .clamp(1, u128::from(STREAM_FRAME_MS)) as u64
        } else if app.search_dirty_at.is_some() {
            16
        } else if !window_focused {
            300
        } else {
            60
        };

        if event::poll(Duration::from_millis(poll_ms)).map_err(|e| e.to_string())? {
            loop {
                match event::read().map_err(|e| e.to_string())? {
                    Event::FocusGained => {
                        window_focused = true;
                        // When a stashed HUD window is re-summoned, refresh status, attention
                        // digest, and recent chats quietly in background (<2ms from daemon cache),
                        // coalescing all 3 responses into one atomic frame.
                        if last_focus_refresh.elapsed() >= Duration::from_millis(250) {
                            last_focus_refresh = Instant::now();
                            focus_refresh_coalesce =
                                Some(Instant::now() + Duration::from_millis(12));
                            focus_refresh_dirty = false;
                            spawn_status_refresh(tx.clone());
                            if app.turns.is_empty() && app.mode == UiMode::Chat {
                                worker::spawn_load_recent_chat_history(tx.clone());
                            }
                        }
                    }
                    Event::FocusLost => {
                        window_focused = false;
                    }
                    Event::Resize(_, _) => {
                        last_resize_at = Some(Instant::now());
                        let cur_px = img_render::query_terminal_cell_pixels();
                        if initial_paint_pending {
                            if let (Some(old), Some(cur)) = (initial_cell_px, cur_px) {
                                if cur != old {
                                    saw_scale_settle = true;
                                }
                            } else if initial_cell_px.is_none() && cur_px.is_some() {
                                initial_cell_px = cur_px;
                            }
                        } else {
                            app.image_picker = img_render::init_terminal_picker();
                            needs_redraw = true;
                        }
                    }
                    Event::Mouse(mouse) => {
                        input::handle_mouse_event(&mut app, mouse, &tx);
                        initial_paint_pending = false;
                        needs_redraw = true;
                    }
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        initial_paint_pending = false;
                        needs_redraw = true;
                        let action = input::handle_key_event(&mut app, key, &tx);
                        // The Sources inspector list only lives while Search mode shows it.
                        if app.mode != UiMode::Search {
                            app.sources_view = false;
                        }
                        match action {
                            AppAction::None => {}
                            AppAction::Quit => {
                                if let Some(jh) = app.save_task.take() {
                                    let _ = tokio::time::timeout(Duration::from_millis(500), jh).await;
                                }
                                return Ok(TuiExitAction::Done);
                            }
                            AppAction::StashHud => {
                                app.clear_query();
                                app.recall_expanded = false;
                                app.status_banner = None;
                                if !stash_floating_hud_window() {
                                    if let Some(jh) = app.save_task.take() {
                                        let _ = tokio::time::timeout(Duration::from_millis(500), jh)
                                            .await;
                                    }
                                    return Ok(TuiExitAction::Done);
                                }
                                window_focused = false;
                            }
                            AppAction::LaunchApp(desktop_app) => {
                                match omafind_core::apps::launch_desktop_app(&desktop_app) {
                                    Ok(()) => {
                                        if app.is_hud_window && stash_floating_hud_window() {
                                            window_focused = false;
                                            app.mode = UiMode::Chat;
                                            app.clear_query();
                                            app.recall_expanded = false;
                                            app.status_banner = None;
                                        } else {
                                            if let Some(jh) = app.save_task.take() {
                                                let _ = tokio::time::timeout(
                                                    Duration::from_millis(500),
                                                    jh,
                                                )
                                                .await;
                                            }
                                            return Ok(TuiExitAction::Done);
                                        }
                                    }
                                    Err(err) => {
                                        app.status_banner = Some(format!("Launch failed: {err}"));
                                    }
                                }
                            }
                            AppAction::HandoffAgy {
                                query,
                                transcript,
                                screen_context,
                            } => {
                                if let Some(jh) = app.save_task.take() {
                                    let _ = tokio::time::timeout(Duration::from_millis(500), jh).await;
                                }
                                return Ok(TuiExitAction::HandoffAgy {
                                    query,
                                    transcript,
                                    screen_context,
                                });
                            }
                            AppAction::EditDraftInEditor(draft) => {
                                guard.leave();
                                let res = edit_cb(EditorTarget::Draft(draft)).await;
                                guard.reenter()?;
                                match res {
                                    Ok(EditorOutcome::Draft(updated)) => {
                                        let updated = *updated;
                                        for turn in &mut app.turns {
                                            if let Some(ref mut d) = turn.created_draft {
                                                if d.draft_id == updated.draft_id {
                                                    *d = updated.clone();
                                                    turn.invalidate_cache();
                                                }
                                            }
                                        }
                                        for item in &mut app.items {
                                            if let state::ResultItem::Draft(ref mut entry) = item {
                                                if entry.draft.draft_id == updated.draft_id {
                                                    entry.draft = updated.clone();
                                                }
                                            }
                                        }
                                        if let state::PreviewContent::Draft(ref mut entry) =
                                            app.preview
                                        {
                                            if entry.draft.draft_id == updated.draft_id {
                                                entry.draft = updated.clone();
                                            }
                                        }
                                        app.preview_key = None;
                                        app.status_banner =
                                            Some(format!("Updated draft {}.", updated.draft_id));
                                        if app.mode == UiMode::Search || app.is_live_recall_open() {
                                            input::trigger_search(&mut app, &tx);
                                        }
                                    }
                                    Ok(EditorOutcome::File { .. }) => {}
                                    Err(err) => {
                                        app.status_banner = Some(format!("Edit error: {err}"));
                                    }
                                }
                            }
                            AppAction::EditProtocolInEditor { name, path } => {
                                guard.leave();
                                let res = edit_cb(EditorTarget::File {
                                    name: name.clone(),
                                    path: path.clone(),
                                })
                                .await;
                                guard.reenter()?;
                                match res {
                                    Ok(EditorOutcome::File {
                                        name,
                                        changed,
                                        validation_error,
                                        ..
                                    }) => {
                                        if let Some(err) = validation_error {
                                            app.status_banner = Some(format!(
                                                "TOML error in `{name}`: {err} (Ctrl+E to fix)"
                                            ));
                                        } else if changed {
                                            app.status_banner = Some(format!(
                                                "Saved & validated protocol `{name}`."
                                            ));
                                        } else {
                                            app.status_banner =
                                                Some(format!("Closed `{name}` (unchanged)."));
                                        }
                                        worker::spawn_load_protocols_view(tx.clone());
                                    }
                                    Ok(EditorOutcome::Draft(_)) => {}
                                    Err(err) => {
                                        app.status_banner = Some(format!("Edit error: {err}"));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if !event::poll(Duration::ZERO).map_err(|e| e.to_string())? {
                    break;
                }
            }
        }
    }
}

fn find_turn_mut(app: &mut AppState, gen: u64) -> Option<&mut ChatTurn> {
    app.turns.iter_mut().rev().find(|t| t.gen == gen)
}

/// Moves the live floating `org.omarchy.omafind` HUD window into Hyprland's `special:omafind_stash`
/// workspace via a direct UNIX socket round-trip (`<0.5 ms`) so the next `Super+Space` summon is
/// instantaneous without cold-booting Ghostty/foot again. Returns `false` outside Hyprland.
fn stash_floating_hud_window() -> bool {
    use std::io::Read;
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;

    let (Ok(sig), Ok(rt)) = (
        std::env::var("HYPRLAND_INSTANCE_SIGNATURE"),
        std::env::var("XDG_RUNTIME_DIR"),
    ) else {
        return false;
    };
    if sig.is_empty() || rt.is_empty() {
        return false;
    }
    let sock_path = PathBuf::from(rt)
        .join("hypr")
        .join(sig)
        .join(".socket.sock");

    let query = |payload: &[u8]| -> Option<Vec<u8>> {
        let mut s = UnixStream::connect(&sock_path).ok()?;
        let t = Some(Duration::from_millis(80));
        let _ = s.set_read_timeout(t);
        let _ = s.set_write_timeout(t);
        s.write_all(payload).ok()?;
        let mut out = Vec::with_capacity(2048);
        s.read_to_end(&mut out).ok()?;
        Some(out)
    };

    let clients: Vec<serde_json::Value> = query(b"j/clients")
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let Some(addr) = clients.into_iter().find_map(|c| {
        let cls = c.get("class").and_then(|v| v.as_str()).unwrap_or("");
        let icls = c.get("initialClass").and_then(|v| v.as_str()).unwrap_or("");
        let addr = c.get("address").and_then(|v| v.as_str()).unwrap_or("");
        ((cls == "org.omarchy.omafind" || icls == "org.omarchy.omafind") && !addr.is_empty())
            .then(|| addr.to_string())
    }) else {
        return false;
    };
    let active_ws_id = query(b"j/activeworkspace")
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("id").and_then(serde_json::Value::as_i64))
        .filter(|id| *id > 0)
        .unwrap_or(1);

    let lua_wire = format!(
        "[[BATCH]]dispatch hl.dsp.window.move({{ workspace = \"special:omafind_stash\", follow = false, window = \"address:{addr}\" }}) ; dispatch hl.dsp.focus({{ workspace = \"{active_ws_id}\" }})"
    );
    if let Some(resp) = query(lua_wire.as_bytes()) {
        let txt = String::from_utf8_lossy(&resp);
        if txt.matches("ok").count() >= 2 && !txt.contains("Invalid") && !txt.contains("unknown") {
            return true;
        }
    }
    let legacy_wire = format!(
        "[[BATCH]]dispatch movetoworkspacesilent special:omafind_stash,address:{addr} ; dispatch workspace {active_ws_id}"
    );
    query(legacy_wire.as_bytes()).is_some()
}

fn apply_worker_event(
    app: &mut AppState,
    ev: WorkerEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    match ev {
        WorkerEvent::ThemeUpdated(new_theme) => {
            app.theme = new_theme;
            for turn in &mut app.turns {
                turn.invalidate_cache();
            }
            app.preview_render_cache = None;
        }
        WorkerEvent::StatusLoaded(mut snap) => {
            snap.attention_digest = snap
                .attention_digest
                .or_else(|| app.status.attention_digest.take());
            app.status = snap;
        }
        WorkerEvent::SearchResults {
            gen,
            items,
            elapsed_ms,
            mail_meta,
            mail_unread_ids,
        } => {
            if gen == app.search_gen {
                app.search_in_flight = false;
                app.mail_loading_more = false;
                app.last_search_ms = Some(elapsed_ms);
                app.mail_unread_ids = mail_unread_ids.into_iter().collect();
                if let Some((cursor, total, has_more)) = mail_meta {
                    app.mail_next_cursor = cursor;
                    app.mail_total_count = total;
                    app.mail_has_more = has_more;
                } else {
                    app.mail_next_cursor = None;
                    app.mail_total_count = items.len();
                    app.mail_has_more = false;
                }
                app.set_items(items);
                if std::mem::take(&mut app.select_first_hit_on_results) {
                    if let Some(i) = app
                        .items
                        .iter()
                        .position(|it| !matches!(it, state::ResultItem::AskAi { .. }))
                    {
                        app.selected = i;
                    }
                }
                if app.mode == UiMode::Search || app.is_live_recall_open() {
                    input::maybe_load_selected_preview(app, tx);
                }
            }
        }
        WorkerEvent::MailPageAppended {
            gen,
            hits,
            next_cursor,
            total_count,
            has_more,
            unread_ids,
        } => {
            if gen == app.search_gen {
                app.mail_loading_more = false;
                app.mail_next_cursor = next_cursor;
                app.mail_total_count = total_count;
                app.mail_has_more = has_more;
                app.mail_unread_ids.extend(unread_ids);
                app.append_mail_page_hits(hits);
            }
        }
        WorkerEvent::MailActionApplied {
            message_id,
            remove_from_list,
            is_read,
            summary,
        } => {
            app.status_banner = Some(summary);
            if let Some(read) = is_read {
                if read {
                    app.mail_unread_ids.remove(&message_id);
                } else {
                    app.mail_unread_ids.insert(message_id.clone());
                }
            }
            if remove_from_list
                && app.mode == UiMode::Search
                && app.scope == state::ScopeTab::Mail
                && app.mail_filter != state::MailFilterTab::All
            {
                app.items.retain(|it| {
                    !matches!(it, state::ResultItem::Message(m) if m.id == message_id)
                });
                if app.selected >= app.items.len() {
                    app.selected = app.items.len().saturating_sub(1);
                }
                app.preview_key = None;
                input::maybe_load_selected_preview(app, tx);
            }
            spawn_status_refresh(tx.clone());
        }
        WorkerEvent::MailUnsubscribeInfo {
            message_id,
            mode,
            url,
            confirmed,
            executed,
            summary,
        } => {
            if executed {
                app.confirm_unsub_msg_id = None;
                app.status_banner = Some(summary);
                if app.mode == UiMode::Search && app.scope == state::ScopeTab::Mail {
                    input::trigger_search(app, tx);
                }
                spawn_status_refresh(tx.clone());
            } else if !confirmed {
                if mode == "none" {
                    app.confirm_unsub_msg_id = None;
                } else {
                    app.confirm_unsub_msg_id = Some(message_id);
                }
                app.status_banner = Some(summary);
            } else {
                app.confirm_unsub_msg_id = None;
                if mode == "browser" {
                    if let Some(ref u) = url {
                        app.status_banner = Some(match crate::sources_nav::open_external(u, true) {
                            Ok(()) => format!(
                                "Opened unsubscribe page: {}",
                                crate::link_preview::clean_display_url(u)
                            ),
                            Err(e) => format!("Unsubscribe link blocked: {e}"),
                        });
                    } else {
                        app.status_banner = Some(summary);
                    }
                } else if mode == "mailto" {
                    if let Some(ref raw) = url {
                        let stripped = raw.trim().strip_prefix("mailto:").unwrap_or(raw);
                        let (addr, query_part) =
                            stripped.split_once('?').unwrap_or((stripped, ""));
                        let subj = query_part
                            .split('&')
                            .find_map(|kv| kv.strip_prefix("subject="))
                            .unwrap_or("Unsubscribe")
                            .replace("%20", " ");
                        if !addr.trim().is_empty() {
                            worker::spawn_create_quick_reply_draft(
                                tx.clone(),
                                "email".into(),
                                vec![addr.trim().to_string()],
                                subj,
                                Some(message_id),
                            );
                            app.status_banner =
                                Some(format!("Creating unsubscribe draft to {}…", addr.trim()));
                        } else {
                            app.status_banner = Some(summary);
                        }
                    } else {
                        app.status_banner = Some(summary);
                    }
                } else {
                    app.status_banner = Some(summary);
                }
            }
        }
        WorkerEvent::QuickDraftCreated(draft) => {
            app.pending_edit_draft = Some(Box::new(draft));
        }
        WorkerEvent::MailFeedbackDone {
            message,
            refresh_mail,
        } => {
            app.status_banner = Some(message);
            if refresh_mail && app.mode == UiMode::Search && app.scope == state::ScopeTab::Mail {
                app.preview_cache.clear();
                app.preview_cache_order.clear();
                input::trigger_search(app, tx);
            }
        }
        WorkerEvent::PreviewLoaded { key, content } => {
            if let state::PreviewContent::Thread {
                thread_id,
                messages,
                ..
            } = &content
            {
                if let Some(latest) = messages.last() {
                    for it in &mut app.items {
                        if let state::ResultItem::Message(m) = it {
                            if &m.thread_id == thread_id {
                                if m.sent_at <= 0 {
                                    m.sent_at = latest.sent_at;
                                }
                                if m.sender.trim().is_empty() {
                                    m.sender = latest.sender.clone();
                                }
                                if m.snippet.is_empty() {
                                    m.snippet = latest.body_text.chars().take(240).collect();
                                }
                            }
                        }
                    }
                }
            }
            if !matches!(content, state::PreviewContent::Error(_)) {
                app.insert_preview_cache(key.clone(), content.clone());
            }
            if app.preview_key.as_deref() == Some(key.as_str()) {
                app.set_preview(content);
            }
        }
        WorkerEvent::AiToolStarted { gen, id, tool, arg } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.tool_steps.push(ToolStep {
                        id,
                        tool,
                        arg,
                        summary: None,
                        elapsed_ms: None,
                        ok: true,
                    });
                }
            }
        }
        WorkerEvent::AiToolFinished {
            gen,
            id,
            summary,
            elapsed_ms,
            ok,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    if let Some(step) = turn.tool_steps.iter_mut().find(|s| s.id == id) {
                        step.summary = Some(summary);
                        step.elapsed_ms = Some(elapsed_ms);
                        step.ok = ok;
                    }
                }
            }
        }
        WorkerEvent::AiPlanPlanningStarted {
            gen,
            planner_label,
            zero_pii,
            synth_model,
            fallback_note,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.plan = Some(omafind_core::agent::PlanSnapshot {
                        planner_label,
                        zero_pii,
                        intent_label: String::new(),
                        compile_ms: None,
                        compiling: true,
                        steps: Vec::new(),
                        blueprint: Vec::new(),
                        synth_model,
                        synth_status: omafind_core::agent::PlanStepStatus::Pending,
                        synth_ms: None,
                        fallback_note,
                    });
                    turn.invalidate_cache();
                }
            }
        }
        WorkerEvent::AiPlanCreated { gen, plan } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.plan = Some(plan);
                    turn.invalidate_cache();
                }
            }
        }
        WorkerEvent::SourcesResolved {
            chat_id,
            turn_idx,
            open_idx,
            resolved,
        } => {
            if app.chat_id != chat_id {
                return;
            }
            let mut changed = false;
            if let Some(turn) = app.turns.get_mut(turn_idx) {
                for (i, thread_id) in resolved {
                    if let Some(src) = turn.local_sources.get_mut(i) {
                        if !src.is_actionable() {
                            src.target = thread_id;
                            changed = true;
                        }
                    }
                }
                turn.invalidate_cache();
            }
            // Persist the upgraded links so this chat opens instantly next time.
            if changed {
                if let Some(snapshot) = app.build_persisted_chat_thread() {
                    app.save_task = Some(worker::spawn_save_chat_thread(snapshot));
                }
            }
            sources_nav::after_resolve(app, turn_idx, open_idx, tx);
        }
        WorkerEvent::AiPlanAbandoned { gen } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.plan = None;
                    turn.invalidate_cache();
                }
            }
        }
        WorkerEvent::AiPlanStepUpdated {
            gen,
            step_id,
            status,
            summary,
            elapsed_ms,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    if let Some(ref mut plan) = turn.plan {
                        if let Some(step) = plan.steps.iter_mut().find(|s| s.id == step_id) {
                            step.status = status;
                            if summary.is_some() {
                                step.summary = summary;
                            }
                            if elapsed_ms.is_some() {
                                step.elapsed_ms = elapsed_ms;
                            }
                        }
                    }
                }
            }
        }
        WorkerEvent::AiPlanSynthesisUpdated {
            gen,
            status,
            elapsed_ms,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    if let Some(ref mut plan) = turn.plan {
                        plan.synth_status = status;
                        if elapsed_ms.is_some() {
                            plan.synth_ms = elapsed_ms;
                        }
                    }
                }
            }
        }
        WorkerEvent::AiStarted {
            gen,
            query,
            route_label,
            model_label,
            local_sources,
            sources,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.query = query;
                    turn.route_label = route_label;
                    turn.model_label = model_label;
                    turn.local_sources = local_sources;
                    turn.web_sources = sources;
                    turn.streaming = true;
                }
            }
        }
        WorkerEvent::AiToken { gen, token } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.push_stream_token(&token);
                }
            }
        }
        WorkerEvent::AiDraftCreated { gen, draft } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.created_draft = Some(draft);
                }
            }
        }
        WorkerEvent::AiImagesAttached {
            gen,
            local_images,
            web_images,
        } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    for p in local_images {
                        if !turn.images.iter().any(|img| img.source == p) {
                            let caption = std::path::Path::new(&p)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(&p)
                                .to_string();
                            turn.images.push(state::ChatTurnImage {
                                source: p,
                                caption,
                                is_remote: false,
                                loaded: None,
                                error: None,
                            });
                        }
                    }
                    for url in web_images {
                        if !turn.images.iter().any(|img| img.source == url) {
                            let caption = url
                                .split('?')
                                .next()
                                .and_then(|u| u.rsplit('/').next())
                                .filter(|s| !s.is_empty())
                                .unwrap_or("web image")
                                .to_string();
                            turn.images.push(state::ChatTurnImage {
                                source: url,
                                caption,
                                is_remote: true,
                                loaded: None,
                                error: None,
                            });
                        }
                    }
                    turn.invalidate_cache();
                }
            }
        }
        WorkerEvent::ChatImageLoaded {
            gen,
            source,
            result,
        } => {
            let mut any_updated = false;
            for turn in &mut app.turns {
                if gen != 0 && turn.gen != gen {
                    continue;
                }
                let mut turn_updated = false;
                for img in &mut turn.images {
                    if img.source == source {
                        match &result {
                            Ok(loaded) => {
                                img.loaded = Some(loaded.clone());
                                img.error = None;
                            }
                            Err(err) => {
                                img.error = Some(err.clone());
                            }
                        }
                        turn_updated = true;
                    }
                }
                if turn_updated {
                    turn.invalidate_cache();
                    any_updated = true;
                }
            }
            if any_updated {
                app.sixel_dirty = true;
            }
        }
        WorkerEvent::ImageInspectLoaded {
            path,
            title,
            ocr_text,
            result,
        } => {
            let (loaded, error) = match result {
                Ok(l) => (Some(l), None),
                Err(e) => (None, Some(e)),
            };
            let img = state::ChatTurnImage {
                source: path.clone(),
                caption: title.clone(),
                is_remote: false,
                loaded,
                error,
            };
            let body = if ocr_text.trim().is_empty() {
                format!("Path: `{path}`\n\nTip: ask `/img \"{path}\" <question>` to analyze OCR text with AI.")
            } else {
                format!("Path: `{path}`\n\n{ocr_text}")
            };
            app.turns
                .push(ChatTurn::image_note(format!("Image · {title}"), body, img));
            app.chat_auto_scroll = true;
            app.sixel_dirty = true;
        }
        WorkerEvent::AiFinished {
            gen,
            elapsed_ms,
            final_answer,
            route_label,
            model_label,
            local_sources,
            web_sources,
            created_draft,
            memory,
        } => {
            if gen == app.ai_gen {
                app.memory = memory;
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.generation_finished = true;
                    turn.elapsed_ms = Some(elapsed_ms);
                    if let Some(ref mut plan) = turn.plan {
                        plan.synth_status = omafind_core::agent::PlanStepStatus::Completed;
                    }
                    if !route_label.is_empty() {
                        turn.route_label = route_label;
                    }
                    if !model_label.is_empty() {
                        turn.model_label = model_label;
                    }
                    if !local_sources.is_empty() {
                        turn.local_sources = local_sources;
                    }
                    if !web_sources.is_empty() {
                        turn.web_sources = web_sources;
                    }
                    // Reconcile the post-processed authoritative answer (phantom citations
                    // stripped, inline draft block removed, fallback summary populated) so UI
                    // rendering and SQLCipher persistence stay 100% consistent with agent audit.
                    if !final_answer.is_empty() || created_draft.is_some() {
                        let clean_final = omafind_core::ai::strip_inline_draft(&final_answer);
                        if clean_final != turn.answer {
                            turn.answer = clean_final;
                            // Clamp `revealed_bytes` safely on a UTF-8 char boundary.
                            let mut rev = turn.revealed_bytes.min(turn.answer.len());
                            while rev > 0 && !turn.answer.is_char_boundary(rev) {
                                rev -= 1;
                            }
                            turn.revealed_bytes = rev;
                            turn.invalidate_cache();
                        }
                    } else if turn.answer.contains("<omafind_draft>") {
                        turn.answer = omafind_core::ai::strip_inline_draft(&turn.answer);
                        let mut rev = turn.revealed_bytes.min(turn.answer.len());
                        while rev > 0 && !turn.answer.is_char_boundary(rev) {
                            rev -= 1;
                        }
                        turn.revealed_bytes = rev;
                        turn.invalidate_cache();
                    }
                    if created_draft.is_some() {
                        turn.created_draft = created_draft;
                    }
                    if !turn.has_unrevealed_text()
                        || (turn.revealed_bytes == 0 && turn.answer.len() > 400)
                    {
                        turn.streaming = false;
                        turn.revealed_bytes = turn.answer.len();
                        turn.invalidate_cache();
                    }
                }
                // Persist immediately once generation completes so exiting mid-reveal never loses the turn.
                if let Some(snapshot) = app.build_persisted_chat_thread() {
                    app.save_task = Some(worker::spawn_save_chat_thread(snapshot));
                }
            }
        }
        WorkerEvent::AiError { gen, message } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.streaming = false;
                    turn.generation_finished = true;
                    turn.revealed_bytes = turn.answer.len();
                    turn.error = Some(message);
                }
            }
        }
        WorkerEvent::SystemNote { title, body } => {
            app.turns.push(ChatTurn::system_note(title, body));
            app.chat_auto_scroll = true;
        }
        WorkerEvent::ScreenCaptured {
            gen,
            label,
            body,
            capture_method,
            followup_query,
        } => {
            if gen != app.screen_gen {
                return;
            }
            app.screen_window_label = Some(label.clone());
            app.screen_context_text = Some(body.clone());
            let mut details = Vec::new();
            let method_desc = match capture_method.as_deref() {
                Some("wayland_toplevel_ocr") => "Native Wayland offscreen buffer + OCR (zero-flash)",
                Some("exact_tmux_pane") => "Exact tmux pane scrollback",
                Some("exact_open_document") => "Exact open local document",
                Some("exact_doc+wayland_toplevel_ocr") => {
                    "Exact open document + native Wayland viewport OCR"
                }
                Some("region_ocr") => "Selected screen region + OCR",
                Some("grim_ocr") => "Wayland screenshot + OCR",
                Some("selection") => "Highlighted selection",
                Some("clipboard") => "Clipboard text",
                _ => "Window metadata",
            };
            details.push(format!("- Source: {method_desc}"));
            if let Some(cwd) = body.lines().find(|l| l.starts_with("Terminal CWD:")) {
                details.push(format!("- {cwd}"));
            }
            if let Some(doc_hdr) = body.lines().find(|l| l.starts_with("Open Document (")) {
                details.push(format!("- {}", doc_hdr.trim_end_matches(':')));
            }
            if let Some((_, term_out)) = body.split_once("Terminal Output (exact):\n") {
                let section = term_out.split("\n\n").next().unwrap_or(term_out);
                details.push(format!(
                    "- Terminal lines: {} (exact, redacted)",
                    section.lines().count()
                ));
            }
            let ocr_lines = body
                .split_once("Window OCR:\n")
                .or_else(|| body.split_once("Region OCR:\n"))
                .map(|(_, o)| o.lines().count())
                .unwrap_or(0);
            if ocr_lines > 0 {
                details.push(format!("- OCR captured: {ocr_lines} lines (redacted)"));
            }
            app.turns.push(ChatTurn::system_note(
                format!("Screen Captured · {label}"),
                format!(
                    "{}\n\nUse `/screen region` to grab a specific area, `/screen clear` to detach, or `Ctrl+G` to hand off to `agy`.",
                    details.join("\n")
                ),
            ));
            app.chat_auto_scroll = true;
            app.status_banner = Some(format!("Attached screen: {label}"));
            if let Some(q) = followup_query {
                app.mode = UiMode::Chat;
                app.record_input_history(&q);
                input::trigger_ai(app, q, false, tx);
            }
        }
        WorkerEvent::DraftResolved {
            draft_id,
            outcome,
            message,
        } => {
            if let Some(ref status) = outcome {
                for turn in &mut app.turns {
                    if let Some(ref mut d) = turn.created_draft {
                        if d.draft_id == draft_id {
                            d.status = status.clone();
                            turn.invalidate_cache();
                        }
                    }
                }
                app.items.retain(|it| {
                    !matches!(it, state::ResultItem::Draft(e) if e.draft.draft_id == draft_id)
                });
                if app.selected >= app.items.len() {
                    app.selected = app.items.len().saturating_sub(1);
                }
                if matches!(
                    &app.preview,
                    state::PreviewContent::Draft(e) if e.draft.draft_id == draft_id
                ) {
                    app.set_preview(state::PreviewContent::Empty);
                    app.preview_key = None;
                }
            }
            app.status_banner = Some(message);
            if app.mode == UiMode::Search || app.is_live_recall_open() {
                input::trigger_search(app, tx);
            }
        }
        WorkerEvent::ChatHistoryLoaded { threads } => {
            app.history_threads = threads;
            app.history_loaded = true;
            let len = app.filtered_history_threads().len();
            if len == 0 {
                app.history_selected = 0;
            } else {
                app.history_selected = app.history_selected.min(len - 1);
            }
            app.history_preview_scroll = 0;
        }
        WorkerEvent::RemoteAuditLoaded { entries } => {
            let prev_id = app.selected_audit_entry().map(|e| e.id.clone());
            app.audit_entries = entries;
            app.audit_loaded = true;
            let filtered = app.filtered_audit_entries();
            if filtered.is_empty() {
                app.audit_selected = 0;
                app.audit_preview_scroll = 0;
            } else if let Some(ref pid) = prev_id {
                if let Some(pos) = filtered.iter().position(|e| &e.id == pid) {
                    app.audit_selected = pos;
                } else {
                    app.audit_selected = app.audit_selected.min(filtered.len() - 1);
                    app.audit_preview_scroll = 0;
                }
            } else {
                app.audit_selected = app.audit_selected.min(filtered.len() - 1);
            }
        }
        WorkerEvent::ContactsLoaded { contacts } => {
            let prev_key = app.selected_contact().map(AppState::contact_primary_key);
            app.contacts_list = contacts;
            app.contacts_loaded = true;
            let filtered = app.filtered_contacts();
            if filtered.is_empty() {
                app.contacts_selected = 0;
                app.contacts_preview_scroll = 0;
            } else if let Some(ref pk) = prev_key {
                if let Some(pos) = filtered
                    .iter()
                    .position(|c| AppState::contact_primary_key(c) == *pk)
                {
                    app.contacts_selected = pos;
                } else {
                    app.contacts_selected = app.contacts_selected.min(filtered.len() - 1);
                    app.contacts_preview_scroll = 0;
                }
            } else {
                app.contacts_selected = app.contacts_selected.min(filtered.len() - 1);
            }
            input::maybe_load_selected_contact_messages(app, tx);
        }
        WorkerEvent::ContactRecentMessages { key, hits, dossier } => {
            if app.contacts_recent_key.as_deref() == Some(key.as_str()) {
                app.contacts_recent_messages = hits;
                app.contacts_dossier = dossier;
                app.contacts_recent_loading = false;
            }
        }
        WorkerEvent::ProtocolsLoaded {
            protocols,
            runs,
            raw_tomls,
        } => {
            let prev_name = app.selected_protocol().map(|p| p.name.clone());
            app.protocols_list = protocols;
            app.protocols_runs = runs;
            app.protocols_raw_tomls = raw_tomls;
            app.protocols_loaded = true;
            let filtered = app.filtered_protocols();
            if filtered.is_empty() {
                app.protocols_selected = 0;
                app.protocols_preview_scroll = 0;
            } else if let Some(ref pn) = prev_name {
                if let Some(pos) = filtered.iter().position(|p| &p.name == pn) {
                    app.protocols_selected = pos;
                } else {
                    app.protocols_selected = app.protocols_selected.min(filtered.len() - 1);
                    app.protocols_preview_scroll = 0;
                }
            } else {
                app.protocols_selected = app.protocols_selected.min(filtered.len() - 1);
            }
        }
        WorkerEvent::MemoryFactsLoaded { facts } => {
            let prev_id = app.selected_memory_fact().map(|f| f.id.clone());
            app.memory_facts = facts;
            app.memory_loaded = true;
            let filtered = app.filtered_memory_facts();
            if filtered.is_empty() {
                app.memory_selected = 0;
                app.memory_preview_scroll = 0;
            } else if let Some(ref pid) = prev_id {
                if let Some(pos) = filtered.iter().position(|f| &f.id == pid) {
                    app.memory_selected = pos;
                } else {
                    app.memory_selected = app.memory_selected.min(filtered.len() - 1);
                    app.memory_preview_scroll = 0;
                }
            } else {
                app.memory_selected = app.memory_selected.min(filtered.len() - 1);
            }
        }
        WorkerEvent::MemoryConsolidated { summary } => {
            app.status_banner = Some(summary);
        }
        WorkerEvent::DesktopStateLoaded { result } => {
            let prev_addr = app.selected_desktop_window().map(|w| w.address.clone());
            app.desktop_loaded = true;
            match result {
                Ok(snap) => {
                    app.desktop_snapshot = Some(snap);
                    app.desktop_error = None;
                }
                Err(err) => {
                    app.desktop_snapshot = None;
                    app.desktop_error = Some(err);
                }
            }
            let filtered = app.filtered_desktop_windows();
            if filtered.is_empty() {
                app.desktop_selected = 0;
                app.desktop_preview_scroll = 0;
            } else if let Some(ref addr) = prev_addr {
                if let Some(pos) = filtered.iter().position(|w| &w.address == addr) {
                    app.desktop_selected = pos;
                } else {
                    app.desktop_selected = app.desktop_selected.min(filtered.len() - 1);
                    app.desktop_preview_scroll = 0;
                }
            } else {
                app.desktop_selected = app.desktop_selected.min(filtered.len() - 1);
            }
        }
        WorkerEvent::DailyBriefLoaded { brief } => {
            app.daily_brief = Some(brief);
            app.brief_loaded = true;
            let n = app.filtered_brief_items().len();
            if n == 0 {
                app.brief_selected = 0;
            } else {
                app.brief_selected = app.brief_selected.min(n - 1);
            }
            app.brief_preview_scroll = 0;
        }
        WorkerEvent::MailDigestLoaded { digest } => {
            let hits = digest.to_message_hits();
            let mut local_sources = Vec::new();
            for (idx, hit) in hits
                .iter()
                .take(omafind_core::db::DIGEST_SOURCE_CAP)
                .enumerate()
            {
                local_sources.push(omafind_core::sources::SourceRef::from_message(idx + 1, hit));
            }
            let has_sources = !local_sources.is_empty();
            let turn = state::ChatTurn {
                gen: 0,
                query: format!("/digest {}d", digest.since_days),
                route_label: "digest".into(),
                model_label: "zero-llm".into(),
                streaming: false,
                started_at: None,
                tool_steps: Vec::new(),
                plan: None,
                answer: digest.format_markdown(),
                revealed_bytes: usize::MAX,
                reveal_accum: 0.0,
                stream_ema_bps: 85.0,
                last_token_at: None,
                generation_finished: true,
                local_sources,
                web_sources: Vec::new(),
                images: Vec::new(),
                created_draft: None,
                elapsed_ms: Some(0),
                error: None,
                is_system_note: false,
                rendered_cache: std::cell::RefCell::new(None),
            };
            app.mode = UiMode::Chat;
            app.turns.push(turn);
            if has_sources {
                // Auto-reveal the clickable/Ctrl+S Sources drawer beneath `/digest` so every
                // `[1]`..`[N]` digest item opens directly into the editorial split-pane reader.
                app.show_sources = true;
            }
            app.chat_auto_scroll = true;
            if let Some(snapshot) = app.build_persisted_chat_thread() {
                app.save_task = Some(worker::spawn_save_chat_thread(snapshot));
            }
        }
        WorkerEvent::AttentionDigestUpdated(digest) => {
            app.status.attention_digest = Some(digest);
        }
        WorkerEvent::Banner(msg) => {
            app.status_banner = Some(msg);
            if app.mode == UiMode::Search {
                input::trigger_search(app, tx);
            }
        }
    }
}
