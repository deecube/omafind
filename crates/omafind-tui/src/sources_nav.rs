//! Keyboard & mouse actions for a chat turn's Sources drawer: select, open in-app
//! (thread / document / image inspector), open externally (browser / default app), and copy.

use crate::clipboard::copy_to_clipboard;
use crate::input::maybe_load_selected_preview;
use crate::state::{AppAction, AppState, PreviewContent, ResultItem, ScopeTab, UiMode};
use crate::worker::WorkerEvent;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use omafind_core::db::{DocumentHit, MessageHit};
use omafind_core::sources::{SourceKind, SourceRef};
use std::process::{Command, Stdio};
use tokio::sync::mpsc;

/// Latest turn that has a visible, non-empty Sources list.
fn latest_turn_with_sources(app: &AppState) -> Option<usize> {
    app.turns
        .iter()
        .enumerate()
        .rev()
        .find(|(_, t)| {
            !t.is_system_note
                && (!t.streaming || !t.answer.is_empty())
                && !t.source_entries().is_empty()
        })
        .map(|(i, _)| i)
}

fn set_focus(app: &mut AppState, focus: Option<(usize, usize)>) {
    let prev = app.source_focus;
    app.source_focus = focus;
    for (ti, _) in [prev, focus].into_iter().flatten() {
        if let Some(t) = app.turns.get(ti) {
            t.invalidate_cache();
        }
    }
    app.source_scroll_pending = focus.is_some();
}

/// `Ctrl+S`: open the drawer and focus the latest turn's sources; pressing it again closes it.
pub fn toggle(app: &mut AppState) {
    if app.show_sources && app.source_focus.is_some() {
        set_focus(app, None);
        app.show_sources = false;
        return;
    }
    let Some(ti) = latest_turn_with_sources(app) else {
        app.status_banner = Some("No sources for this conversation yet.".into());
        return;
    };
    app.show_sources = true;
    set_focus(app, Some((ti, 0)));
}

/// Handles a key while the Sources drawer has focus. Returns `None` when the key is not a
/// navigation key, after releasing focus so it falls through to the normal input handler.
pub fn handle_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> Option<AppAction> {
    let (ti, si) = app.source_focus?;
    let count = app.turns.get(ti).map(|t| t.source_entries().len()).unwrap_or(0);
    if count == 0 {
        set_focus(app, None);
        return None;
    }
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    match key.code {
        KeyCode::Down | KeyCode::Char('j') if !ctrl || key.code == KeyCode::Down => {
            set_focus(app, Some((ti, (si + 1) % count)));
        }
        KeyCode::Char('n') if ctrl => set_focus(app, Some((ti, (si + 1) % count))),
        KeyCode::Up | KeyCode::Char('k') if !ctrl || key.code == KeyCode::Up => {
            set_focus(app, Some((ti, (si + count - 1) % count)));
        }
        KeyCode::Char('p') if ctrl => set_focus(app, Some((ti, (si + count - 1) % count))),
        KeyCode::Home => set_focus(app, Some((ti, 0))),
        KeyCode::End => set_focus(app, Some((ti, count - 1))),
        KeyCode::Enter => open(app, ti, si, false, tx),
        KeyCode::Char('o') if !ctrl => open(app, ti, si, true, tx),
        KeyCode::Char('y') if !ctrl => copy(app, ti, si),
        KeyCode::Char(d @ '1'..='9') if !ctrl => {
            let n = (d as usize) - ('1' as usize);
            if n < count {
                set_focus(app, Some((ti, n)));
                open(app, ti, n, false, tx);
            }
        }
        KeyCode::Esc => set_focus(app, None),
        KeyCode::Char('s') if ctrl => toggle(app),
        _ => {
            // Any other key (typing a new question, slash commands, …) returns to the input.
            set_focus(app, None);
            return None;
        }
    }
    Some(AppAction::None)
}

/// Mouse click on a screen row: focus and open the source drawn there, if any.
pub fn click(app: &mut AppState, row: u16, tx: &mpsc::UnboundedSender<WorkerEvent>) -> bool {
    let Some(&(_, ti, si)) = app.source_hitboxes.iter().find(|(r, _, _)| *r == row) else {
        return false;
    };
    set_focus(app, Some((ti, si)));
    open(app, ti, si, false, tx);
    true
}

fn source_at(app: &AppState, ti: usize, si: usize) -> Option<SourceRef> {
    app.turns.get(ti)?.source_entries().into_iter().nth(si)
}

fn to_result_item(src: &SourceRef) -> Option<ResultItem> {
    if !src.is_actionable() {
        return None;
    }
    match src.kind {
        SourceKind::Doc | SourceKind::Img => Some(ResultItem::Document(DocumentHit {
            path: src.target.clone(),
            title: src.title.clone(),
            source_type: if src.kind == SourceKind::Img {
                "image".into()
            } else {
                String::new()
            },
            sensitivity: String::new(),
            start_line: src.line.unwrap_or(1),
            end_line: src.line.unwrap_or(1),
            snippet: String::new(),
            score: 0.0,
        })),
        SourceKind::Mail | SourceKind::Wa => Some(ResultItem::Message(MessageHit {
            id: src.target.clone(),
            connector: if src.kind == SourceKind::Wa {
                "whatsapp".into()
            } else {
                "email".into()
            },
            chat_or_folder: src.title.clone(),
            thread_id: src.target.clone(),
            sender: src.subtitle.clone(),
            subject: if src.kind == SourceKind::Mail {
                src.title.clone()
            } else {
                String::new()
            },
            sent_at: 0,
            sensitivity: String::new(),
            snippet: String::new(),
            attachments: Vec::new(),
            score: 0.0,
            archived: false,
            mail_category: if src.kind == SourceKind::Mail {
                "personal".into()
            } else {
                String::new()
            },
        })),
        SourceKind::Web => None,
    }
}

/// Opens a source.
/// - In-app (`Enter`): threads, documents, and images open in the split-pane inspector with the
///   turn's other local sources listed alongside (↑↓ to browse, Esc returns to the chat).
/// - External (`o`, or `Enter` on web pages): default browser / application via `xdg-open`.
/// - Legacy sources without a target fall back to a search for their title.
pub fn open(
    app: &mut AppState,
    ti: usize,
    si: usize,
    external: bool,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    let Some(src) = source_at(app, ti, si) else {
        return;
    };
    if !src.is_actionable() {
        if src.kind.is_message() {
            // Older chats stored message sources without thread IDs: re-link them precisely
            // (connector + sender + exact subject), then open — see `after_resolve`.
            app.status_banner = Some(format!("Locating {} …", src.cite));
            let chat_id = app.chat_id.clone();
            let locals = app.turns[ti].local_sources.clone();
            crate::worker::spawn_resolve_sources(tx.clone(), chat_id, ti, si, locals);
        } else {
            fallback_search(app, &src, tx);
        }
        return;
    }
    // Web pages always open in the browser; files open in their default app on `o`.
    // Threads have no external client, so `o` on mail/WhatsApp opens the in-app inspector.
    if src.kind == SourceKind::Web || (external && src.kind.is_file()) {
        app.status_banner = Some(match open_external(&src.target, src.kind == SourceKind::Web) {
            Ok(()) if src.kind == SourceKind::Web => format!("Opened {} in browser", src.cite),
            Ok(()) => format!("Opened {} in default app", src.cite),
            Err(e) => format!("Open failed: {e}"),
        });
        return;
    }

    // In-app inspector with all of this turn's openable local sources.
    let entries = app.turns[ti].source_entries();
    let mut items = Vec::new();
    let mut selected = 0;
    for (i, e) in entries.iter().enumerate() {
        if let Some(item) = to_result_item(e) {
            if i == si {
                selected = items.len();
            }
            items.push(item);
        }
    }
    if items.is_empty() {
        return;
    }
    // Clear any leftover input bar text before installing `items` + `selected`, so `Esc` in the
    // Sources inspector returns straight to Chat on the first press.
    app.clear_query();
    app.items = items;
    app.selected = selected;
    app.sources_view = true;
    app.nav_back = Some(UiMode::Chat);
    app.mode = UiMode::Search;
    app.cancel_search();
    app.set_preview(PreviewContent::Empty);
    app.preview_key = None;
    app.preview_scroll = 0;
    maybe_load_selected_preview(app, tx);
}

/// Called once legacy message sources were re-linked: open the requested one, or fall back to
/// a scoped search when it no longer exists in the local index.
pub fn after_resolve(
    app: &mut AppState,
    ti: usize,
    si: usize,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    match source_at(app, ti, si) {
        Some(src) if src.is_actionable() => {
            app.status_banner = None;
            open(app, ti, si, false, tx);
        }
        Some(src) => {
            app.status_banner = Some(format!(
                "{} is no longer in the local index — showing closest matches",
                src.cite
            ));
            fallback_search(app, &src, tx);
        }
        None => {}
    }
}

/// Scoped search for a source that can't be opened directly, selecting the first real hit
/// (never the `Ask AI` row) so `Enter` / the preview act on the item itself.
fn fallback_search(app: &mut AppState, src: &SourceRef, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    app.mode = UiMode::Search;
    app.sources_view = false;
    app.scope = match src.kind {
        SourceKind::Mail => ScopeTab::Mail,
        SourceKind::Wa => ScopeTab::WhatsApp,
        SourceKind::Img => ScopeTab::Images,
        SourceKind::Doc => ScopeTab::Docs,
        SourceKind::Web => ScopeTab::All,
    };
    app.select_first_hit_on_results = true;
    app.set_query_text(src.title.clone());
    crate::input::trigger_search(app, tx);
}

/// `y`: copy the URL, file path, or `subject — sender` for messages.
pub fn copy(app: &mut AppState, ti: usize, si: usize) {
    let Some(src) = source_at(app, ti, si) else {
        return;
    };
    let text = match src.kind {
        SourceKind::Web | SourceKind::Doc | SourceKind::Img if src.is_actionable() => {
            src.target.clone()
        }
        _ if src.subtitle.is_empty() => src.title.clone(),
        _ => format!("{} — {}", src.title, src.subtitle),
    };
    app.status_banner = Some(match copy_to_clipboard(&text) {
        Ok(_) => format!("Copied {} · {}", src.cite, text),
        Err(e) => format!("Copy failed: {e}"),
    });
}

pub(crate) fn open_external(target: &str, is_web: bool) -> Result<(), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err("Invalid external target".into());
    }
    if is_web {
        if !trimmed.starts_with("https://") && !trimmed.starts_with("http://") {
            return Err("Blocked non-HTTP(S) web URL".into());
        }
    } else if trimmed.starts_with('-') || trimmed.contains("://") {
        return Err("Blocked unsafe local target".into());
    }
    let mut child = Command::new("xdg-open")
        .arg(trimmed)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("xdg-open: {e}"))?;
    // Reap in the background so no zombie lingers while the HUD stays open.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}
