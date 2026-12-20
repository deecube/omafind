//! Keyboard handlers for split-pane subviews (`/history`, `/audit`, `/contacts`,
//! `/protocols`, `/memory`, and `/desktop`).

use super::slash::open_search_scope;
use super::{leave_subview, on_query_edited, trigger_ai};
use crate::state::{AppAction, AppState, ScopeTab, UiMode};
use crate::worker::{
    spawn_consolidate_memory, spawn_delete_chat_thread, spawn_focus_desktop_window,
    spawn_load_contact_messages, spawn_load_contacts, spawn_load_daily_brief,
    spawn_load_desktop_state, spawn_load_memory_facts, spawn_load_protocols_view,
    spawn_load_remote_audit, spawn_move_desktop_window, spawn_toggle_desktop_float, WorkerEvent,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::sync::mpsc;

pub fn maybe_load_selected_contact_messages(
    app: &mut AppState,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    if app.mode != UiMode::Contacts {
        return;
    }
    let Some(c) = app.selected_contact().cloned() else {
        app.cancel_contacts_recent();
        app.contacts_recent_key = None;
        app.contacts_recent_messages.clear();
        app.contacts_dossier = None;
        return;
    };
    let key = AppState::contact_primary_key(&c);
    if app.contacts_recent_key.as_deref() == Some(key.as_str()) {
        return;
    }
    app.cancel_contacts_recent();
    app.contacts_recent_key = Some(key.clone());
    app.contacts_recent_messages.clear();
    app.contacts_dossier = None;
    app.contacts_recent_loading = true;
    app.contacts_recent_task = Some(spawn_load_contact_messages(
        tx.clone(),
        key,
        c.raw_senders.clone(),
        c.emails.clone(),
        c.display_name.clone(),
        AppState::contact_lookup_token(&c),
    ));
}


pub(super) fn handle_history_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if app.confirm_delete_chat_id.is_some() {
                app.confirm_delete_chat_id = None;
            } else if !app.query.is_empty() {
                app.clear_query();
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            app.move_history_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_history_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_history_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_history_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
            if let Some(th) = app.selected_history_thread().cloned() {
                let id = th.id.clone();
                if app.confirm_delete_chat_id.as_deref() == Some(id.as_str()) {
                    app.confirm_delete_chat_id = None;
                    app.history_threads.retain(|t| t.id != id);
                    let len = app.filtered_history_threads().len();
                    if len == 0 {
                        app.history_selected = 0;
                    } else {
                        app.history_selected = app.history_selected.min(len - 1);
                    }
                    app.history_preview_scroll = 0;
                    spawn_delete_chat_thread(tx.clone(), id);
                } else {
                    app.confirm_delete_chat_id = Some(id);
                }
            }
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            if let Some(th) = app.selected_history_thread().cloned() {
                app.load_chat_thread(&th);
                app.chat_origin = Some(UiMode::History);
                app.nav_back = None;
                for turn in &app.turns {
                    for img in &turn.images {
                        if !img.is_remote && img.loaded.is_none() {
                            crate::worker::spawn_chat_image_load(
                                tx.clone(),
                                0,
                                img.source.clone(),
                                false,
                            );
                        }
                    }
                }
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            app.history_selected = 0;
            app.history_preview_scroll = 0;
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_audit_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.audit_selected = 0;
                app.audit_preview_scroll = 0;
            } else if app.audit_status_filter_idx != 0 {
                app.audit_status_filter_idx = 0;
                app.audit_selected = 0;
                app.audit_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Tab, _) => {
            app.cycle_audit_status_filter(1);
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            app.cycle_audit_status_filter(-1);
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            app.move_audit_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_audit_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_audit_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_audit_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            spawn_load_remote_audit(tx.clone());
            app.status_banner = Some("Refreshing Command Centre audit log…".into());
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            app.audit_selected = 0;
            app.audit_preview_scroll = 0;
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_contacts_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.contacts_selected = 0;
                app.contacts_preview_scroll = 0;
                maybe_load_selected_contact_messages(app, tx);
            } else if app.contacts_filter_idx != 0 {
                app.contacts_filter_idx = 0;
                app.contacts_selected = 0;
                app.contacts_preview_scroll = 0;
                maybe_load_selected_contact_messages(app, tx);
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Tab, _) => {
            app.cycle_contacts_filter(1);
            maybe_load_selected_contact_messages(app, tx);
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            app.cycle_contacts_filter(-1);
            maybe_load_selected_contact_messages(app, tx);
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            app.move_contacts_selection(1);
            maybe_load_selected_contact_messages(app, tx);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_contacts_selection(-1);
            maybe_load_selected_contact_messages(app, tx);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_contacts_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_contacts_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            app.contacts_recent_key = None;
            app.contacts_loaded = false;
            spawn_load_contacts(tx.clone());
            app.status_banner = Some("Refreshing contacts…".into());
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::ALT) => {
            if let Some(c) = app.selected_contact().cloned() {
                let target = c
                    .emails
                    .first()
                    .or_else(|| c.handles.first())
                    .cloned()
                    .unwrap_or_else(|| c.display_name.clone());
                let via = if c.emails.is_empty() && !c.handles.is_empty() {
                    "WhatsApp message"
                } else {
                    "email"
                };
                let prompt = format!(
                    "Draft a concise {via} to {} ({target}) following up on our latest thread.",
                    c.display_name
                );
                app.mode = UiMode::Chat;
                app.clear_query();
                app.record_input_history(&prompt);
                trigger_ai(app, prompt, false, tx);
            }
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            if let Some(c) = app.selected_contact().cloned() {
                let has_mail = c.channels.iter().any(|ch| ch == "email");
                let has_wa = c.channels.iter().any(|ch| ch == "whatsapp");
                let scope = match (has_mail, has_wa) {
                    (true, false) => ScopeTab::Mail,
                    (false, true) => ScopeTab::WhatsApp,
                    _ => ScopeTab::All,
                };
                let query = AppState::contact_lookup_token(&c);
                open_search_scope(app, scope, query, tx);
                app.select_first_hit_on_results = true;
            }
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            on_query_edited(app, tx);
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_protocols_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.protocols_selected = 0;
                app.protocols_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
            app.move_protocols_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_protocols_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_protocols_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_protocols_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            app.protocols_loaded = false;
            spawn_load_protocols_view(tx.clone());
            app.status_banner = Some("Reloading protocol recipes…".into());
            AppAction::None
        }
        (KeyCode::Char('n'), KeyModifiers::CONTROL) => {
            let candidate = app.query.trim().to_string();
            if candidate.is_empty() {
                app.status_banner = Some(
                    "Type a protocol name in the filter bar, then press Ctrl+N (or use /p new <name>).".into(),
                );
                return AppAction::None;
            }
            match omafind_core::protocols::write_protocol_scaffold(&candidate) {
                Ok(path) => {
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&candidate)
                        .to_string();
                    app.clear_query();
                    spawn_load_protocols_view(tx.clone());
                    AppAction::EditProtocolInEditor { name, path }
                }
                Err(e) => {
                    app.status_banner = Some(e);
                    AppAction::None
                }
            }
        }
        (KeyCode::Enter, _) | (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            if let Some(p) = app.selected_protocol().cloned() {
                if p.file_path.trim().is_empty() {
                    app.status_banner =
                        Some(format!("Protocol `{}` has no backing file path.", p.name));
                    return AppAction::None;
                }
                return AppAction::EditProtocolInEditor {
                    name: p.name,
                    path: std::path::PathBuf::from(p.file_path),
                };
            }
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            on_query_edited(app, tx);
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_memory_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.memory_selected = 0;
                app.memory_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
            app.move_memory_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_memory_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_memory_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_memory_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            app.memory_loaded = false;
            spawn_load_memory_facts(tx.clone());
            app.status_banner = Some("Reloading episodic memory facts…".into());
            AppAction::None
        }
        (KeyCode::Char('c'), KeyModifiers::ALT) => {
            spawn_consolidate_memory(tx.clone(), false);
            app.status_banner = Some("Consolidating episodic memory facts…".into());
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            on_query_edited(app, tx);
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_desktop_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.desktop_selected = 0;
                app.desktop_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
            app.move_desktop_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_desktop_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_desktop_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_desktop_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            app.desktop_loaded = false;
            spawn_load_desktop_state(tx.clone());
            app.status_banner = Some("Refreshing Hyprland desktop state…".into());
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            if let Some(w) = app.selected_desktop_window().cloned() {
                let label = if w.class.is_empty() {
                    w.address.clone()
                } else {
                    format!("{} (ws {})", w.class, w.workspace_name)
                };
                spawn_focus_desktop_window(tx.clone(), w.address, label);
            }
            AppAction::None
        }
        (KeyCode::Char('f'), KeyModifiers::ALT) => {
            if let Some(w) = app.selected_desktop_window().cloned() {
                let label = if w.class.is_empty() {
                    w.address.clone()
                } else {
                    w.class.clone()
                };
                spawn_toggle_desktop_float(tx.clone(), w.address, label);
            }
            AppAction::None
        }
        (KeyCode::Char('m'), KeyModifiers::ALT) => {
            if let (Some(snap), Some(w)) = (
                app.desktop_snapshot.as_ref(),
                app.selected_desktop_window().cloned(),
            ) {
                let ws_id = snap.active_workspace_id;
                let label = if w.class.is_empty() {
                    w.address.clone()
                } else {
                    w.class.clone()
                };
                spawn_move_desktop_window(tx.clone(), w.address, ws_id, label);
            }
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            on_query_edited(app, tx);
            AppAction::None
        }
        _ => AppAction::None,
    }
}

pub(super) fn handle_brief_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.brief_selected = 0;
                app.brief_preview_scroll = 0;
            } else {
                leave_subview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
            app.move_brief_selection(1);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_brief_selection(-1);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_brief_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_brief_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            app.brief_loaded = false;
            spawn_load_daily_brief(tx.clone(), 14);
            app.status_banner = Some("Refreshing daily brief…".into());
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::ALT) => {
            let prompt = if let Some(ref b) = app.daily_brief {
                format!(
                    "Summarize my proactive brief into 3 crisp priority actions:\n\n{}",
                    b.render_markdown()
                )
            } else {
                "Summarize my unanswered emails, upcoming deadlines, and pending drafts.".into()
            };
            app.mode = UiMode::Chat;
            app.clear_query();
            trigger_ai(app, prompt, true, tx);
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            on_query_edited(app, tx);
            AppAction::None
        }
        _ => AppAction::None,
    }
}
