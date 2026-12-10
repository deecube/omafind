//! Conversational Claude Code / `agy`-style Rust TUI for `omafind` (`ratatui` + `crossterm`).

mod code_render;
mod input;
mod render;
pub mod state;
mod theme;
mod worker;

use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use omafind_core::db::DraftRecord;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use state::{AppAction, AppState, ChatTurn, ToolStep, TuiLaunchOptions, UiMode};
use std::io::{self, Write};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use worker::{spawn_status_refresh, WorkerEvent};

pub use state::{ScopeTab, TuiLaunchOptions as LaunchOptions};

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
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)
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
            EnableMouseCapture
        )
        .map_err(|e| format!("Failed re-entering alternate screen: {e}"))?;
        self.terminal
            .clear()
            .map_err(|e| format!("Failed clearing terminal: {e}"))?;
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
    mut edit_draft_cb: F,
) -> Result<TuiExitAction, String>
where
    F: FnMut(DraftRecord) -> Fut,
    Fut: std::future::Future<Output = Result<DraftRecord, String>>,
{
    let mut guard = TerminalGuard::enter()?;
    let mut app = AppState::new(opts);
    let (tx, mut rx) = mpsc::unbounded_channel::<WorkerEvent>();

    spawn_status_refresh(tx.clone());
    if app.mode == UiMode::Search || !app.query.trim().is_empty() {
        input::trigger_search(&mut app, &tx);
    }

    let mut needs_redraw = true;
    let mut last_anim_tick = Instant::now();

    loop {
        if needs_redraw {
            // DEC Mode 2026 synchronized output: makes every frame update 100% atomic in `foot`
            // and modern terminals, eliminating mid-frame cursor jumps and spinner flicker.
            let _ = io::stdout().write_all(b"\x1b[?2026h");
            let draw_res = guard
                .terminal
                .draw(|f| render::draw_ui(f, &mut app))
                .map_err(|e| format!("Render error: {e}"));
            let _ = io::stdout().write_all(b"\x1b[?2026l");
            let _ = io::stdout().flush();
            draw_res?;
            needs_redraw = false;
            last_anim_tick = Instant::now();
        }

        while let Ok(ev) = rx.try_recv() {
            apply_worker_event(&mut app, ev, &tx);
            needs_redraw = true;
        }

        // Flush debounced live search after 120ms of typing quiet.
        if let Some(dirty_at) = app.search_dirty_at {
            if dirty_at.elapsed() >= Duration::from_millis(120) {
                input::trigger_search(&mut app, &tx);
                needs_redraw = true;
            }
        }

        // Silky 65ms (~15 FPS) animation cadence ONLY while actively streaming (wrapped in
        // DEC Mode 2026 synchronized output for zero flicker) — 0 idle redraws.
        if app.is_ai_streaming() && last_anim_tick.elapsed() >= Duration::from_millis(65) {
            needs_redraw = true;
        }

        let poll_ms = if needs_redraw {
            0
        } else if app.is_ai_streaming() || app.search_dirty_at.is_some() {
            20
        } else {
            60
        };

        if event::poll(Duration::from_millis(poll_ms)).map_err(|e| e.to_string())? {
            loop {
                match event::read().map_err(|e| e.to_string())? {
                    Event::Resize(_, _) => {
                        needs_redraw = true;
                    }
                    Event::Mouse(mouse) => {
                        input::handle_mouse_event(&mut app, mouse, &tx);
                        needs_redraw = true;
                    }
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        needs_redraw = true;
                        match input::handle_key_event(&mut app, key, &tx) {
                            AppAction::None => {}
                            AppAction::Quit => return Ok(TuiExitAction::Done),
                            AppAction::HandoffAgy {
                                query,
                                transcript,
                                screen_context,
                            } => {
                                return Ok(TuiExitAction::HandoffAgy {
                                    query,
                                    transcript,
                                    screen_context,
                                });
                            }
                            AppAction::EditDraftInEditor(draft) => {
                                guard.leave();
                                let res = edit_draft_cb(*draft).await;
                                guard.reenter()?;
                                match res {
                                    Ok(updated) => {
                                        for turn in &mut app.turns {
                                            if let Some(ref mut d) = turn.created_draft {
                                                if d.draft_id == updated.draft_id {
                                                    *d = updated.clone();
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

fn apply_worker_event(
    app: &mut AppState,
    ev: WorkerEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    match ev {
        WorkerEvent::StatusLoaded(snap) => {
            app.status = snap;
        }
        WorkerEvent::SearchResults {
            gen,
            items,
            elapsed_ms,
        } => {
            if gen == app.search_gen {
                app.last_search_ms = Some(elapsed_ms);
                app.set_items(items);
                if app.mode == UiMode::Search || app.is_live_recall_open() {
                    input::maybe_load_selected_preview(app, tx);
                }
            }
        }
        WorkerEvent::PreviewLoaded { key, content } => {
            if app.preview_key.as_deref() == Some(key.as_str()) {
                app.preview = content;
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
                    turn.answer.push_str(&token);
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
        WorkerEvent::AiFinished {
            gen,
            elapsed_ms,
            created_draft,
            memory,
        } => {
            if gen == app.ai_gen {
                app.memory = memory;
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.streaming = false;
                    turn.elapsed_ms = Some(elapsed_ms);
                    if created_draft.is_some() || turn.answer.contains("<omafind_draft>") {
                        turn.answer = omafind_core::ai::strip_inline_draft(&turn.answer);
                    }
                    if created_draft.is_some() {
                        turn.created_draft = created_draft;
                    }
                }
                if let Some(snapshot) = app.build_persisted_chat_thread() {
                    worker::spawn_save_chat_thread(snapshot);
                }
            }
        }
        WorkerEvent::AiError { gen, message } => {
            if gen == app.ai_gen {
                if let Some(turn) = find_turn_mut(app, gen) {
                    turn.streaming = false;
                    turn.error = Some(message);
                }
            }
        }
        WorkerEvent::SystemNote { title, body } => {
            app.turns.push(ChatTurn::system_note(title, body));
            app.chat_auto_scroll = true;
        }
        WorkerEvent::ScreenCaptured {
            label,
            body,
            capture_method,
            followup_query,
        } => {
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
                app.record_input_history(&q);
                input::trigger_ai(app, q, false, tx);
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
        WorkerEvent::Banner(msg) => {
            app.status_banner = Some(msg);
            if app.mode == UiMode::Search {
                input::trigger_search(app, tx);
            }
        }
    }
}
