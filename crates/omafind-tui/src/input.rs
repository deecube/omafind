//! Keyboard & slash-command handler for conversational `Chat` mode and `Search` drawer.

use crate::state::{
    new_chat_session_id, AppAction, AppState, ChatTurn, LayoutRegions, PreviewContent, ResultItem,
    ScopeTab, UiMode,
};
use crate::worker::{
    spawn_ai_turn, spawn_contacts_command, spawn_delete_chat_thread, spawn_load_chat_history,
    spawn_preview, spawn_reindex, spawn_resolve_draft, spawn_roots_command, spawn_screen_capture,
    spawn_search, WorkerEvent,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use tokio::sync::mpsc;

pub fn handle_mouse_event(
    app: &mut AppState,
    mouse: MouseEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    if app.show_observability {
        return;
    }

    let delta: i8 = match mouse.kind {
        MouseEventKind::ScrollUp => -1,
        MouseEventKind::ScrollDown => 1,
        _ => return,
    };

    match app.mode {
        UiMode::Chat => {
            if app.is_live_recall_open() {
                if LayoutRegions::contains(
                    app.last_layout.recall_preview,
                    mouse.column,
                    mouse.row,
                ) {
                    if delta < 0 {
                        app.scroll_preview_up(3);
                    } else {
                        app.scroll_preview_down(3);
                    }
                    return;
                }
                if LayoutRegions::contains(app.last_layout.recall_list, mouse.column, mouse.row)
                    && app.items.len() > 1
                {
                    app.move_selection(delta as isize);
                    maybe_load_selected_preview(app, tx);
                    return;
                }
            }
            if delta < 0 {
                app.scroll_chat_up(3);
            } else {
                app.scroll_chat_down(3);
            }
        }
        UiMode::Search => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_selection(delta as isize);
                maybe_load_selected_preview(app, tx);
            } else if delta < 0 {
                app.scroll_preview_up(3);
            } else {
                app.scroll_preview_down(3);
            }
        }
        UiMode::History => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_history_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_history_preview_up(3);
            } else {
                app.scroll_history_preview_down(3);
            }
        }
    }
}

pub fn handle_key_event(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    app.status_banner = None;

    if app.show_observability {
        match (key.code, key.modifiers) {
            (KeyCode::Esc, _)
            | (KeyCode::Char('o'), KeyModifiers::CONTROL)
            | (KeyCode::Char('q'), _) => {
                app.show_observability = false;
            }
            (KeyCode::Char('c'), KeyModifiers::CONTROL) => return AppAction::Quit,
            _ => {}
        }
        return AppAction::None;
    }

    match (key.code, key.modifiers) {
        (KeyCode::Char('c'), KeyModifiers::CONTROL) => return AppAction::Quit,
        (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
            app.show_observability = true;
            return AppAction::None;
        }
        (KeyCode::Char('g'), KeyModifiers::CONTROL) => {
            return make_handoff_action(app, None);
        }
        (KeyCode::Char('f'), KeyModifiers::CONTROL) => {
            toggle_mode(app, tx);
            return AppAction::None;
        }
        (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
            app.show_tool_details = !app.show_tool_details;
            app.status_banner = Some(if app.show_tool_details {
                "Tool trace & sources: expanded".into()
            } else {
                "Tool trace & sources: compact".into()
            });
            return AppAction::None;
        }
        (KeyCode::Left, KeyModifiers::CONTROL) | (KeyCode::Char('b'), KeyModifiers::ALT) => {
            app.move_word_left();
            return AppAction::None;
        }
        (KeyCode::Right, KeyModifiers::CONTROL) | (KeyCode::Char('f'), KeyModifiers::ALT) => {
            app.move_word_right();
            return AppAction::None;
        }
        (KeyCode::Left, _) => {
            app.move_cursor_left();
            return AppAction::None;
        }
        (KeyCode::Right, _) => {
            app.move_cursor_right();
            return AppAction::None;
        }
        (KeyCode::Home, _) | (KeyCode::Char('a'), KeyModifiers::CONTROL) => {
            app.move_cursor_home();
            return AppAction::None;
        }
        (KeyCode::End, _) => {
            app.move_cursor_end();
            return AppAction::None;
        }
        (KeyCode::Delete, _) => {
            app.delete_forward();
            if app.mode == UiMode::History {
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                schedule_search(app);
            }
            return AppAction::None;
        }
        (KeyCode::Backspace, _) => {
            app.backspace();
            if app.mode == UiMode::History {
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                schedule_search(app);
            }
            return AppAction::None;
        }
        (KeyCode::Char('w'), KeyModifiers::CONTROL) => {
            app.delete_word_backward();
            if app.mode == UiMode::History {
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                schedule_search(app);
            }
            return AppAction::None;
        }
        (KeyCode::Char('u'), KeyModifiers::CONTROL) if !app.query.is_empty() => {
            app.clear_query();
            if app.mode == UiMode::History {
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                schedule_search(app);
            }
            return AppAction::None;
        }
        (KeyCode::Char('k'), KeyModifiers::CONTROL) if !app.query.is_empty() => {
            app.kill_to_end();
            if app.mode == UiMode::History {
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                schedule_search(app);
            }
            return AppAction::None;
        }
        _ => {}
    }

    match app.mode {
        UiMode::Chat => handle_chat_key(app, key, tx),
        UiMode::Search => handle_search_key(app, key, tx),
        UiMode::History => handle_history_key(app, key, tx),
    }
}

fn handle_chat_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    let slash_matches = app.matching_slash_commands();
    let recall_open = app.is_live_recall_open();

    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if app.confirm_send_draft_id.is_some() {
                app.confirm_send_draft_id = None;
                return AppAction::None;
            }
            if app.is_ai_streaming() {
                if let Some(last) = app.turns.last_mut() {
                    last.streaming = false;
                }
                app.cancel_ai();
                app.status_banner = Some("AI request cancelled.".into());
                return AppAction::None;
            }
            if app.recall_expanded {
                app.recall_expanded = false;
                app.selected = 0;
                return AppAction::None;
            }
            if !app.query.is_empty() {
                app.clear_query();
                app.preview = PreviewContent::Empty;
                app.preview_key = None;
                schedule_search(app);
                return AppAction::None;
            }
            if app.turns.is_empty() {
                return AppAction::Quit;
            }
            app.status_banner = Some("Press Ctrl+C or type /quit to exit.".into());
            AppAction::None
        }
        (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            if recall_open {
                if let Some(ResultItem::Draft(entry)) = app.selected_item() {
                    return AppAction::EditDraftInEditor(Box::new(entry.draft.clone()));
                }
            }
            if let Some(draft) = app
                .turns
                .iter()
                .rev()
                .find_map(|t| t.created_draft.clone())
            {
                return AppAction::EditDraftInEditor(Box::new(draft));
            }
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::CONTROL) if recall_open => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                let id = entry.draft.draft_id.clone();
                if app.confirm_send_draft_id.as_deref() == Some(id.as_str()) {
                    app.confirm_send_draft_id = None;
                    spawn_resolve_draft(tx.clone(), id, true, entry.challenge);
                    app.status_banner = Some("Sending email via SMTP...".into());
                } else {
                    app.confirm_send_draft_id = Some(id);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('x'), KeyModifiers::CONTROL) if recall_open => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                app.confirm_send_draft_id = None;
                spawn_resolve_draft(tx.clone(), entry.draft.draft_id, false, None);
                app.status_banner = Some("Discarding draft...".into());
            }
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            if let Some(last_q) = app
                .turns
                .iter()
                .rev()
                .find(|t| !t.is_system_note)
                .map(|t| t.query.clone())
            {
                trigger_ai(app, last_q, true, tx);
            } else {
                spawn_reindex(tx.clone());
            }
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            if recall_open && app.selected > 0 {
                app.scroll_preview_up(8);
            } else {
                app.scroll_chat_up(10);
            }
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            if recall_open && app.selected > 0 {
                app.scroll_preview_down(8);
            } else {
                app.scroll_chat_down(10);
            }
            AppAction::None
        }
        (KeyCode::Up, KeyModifiers::SHIFT | KeyModifiers::ALT) => {
            app.scroll_chat_up(3);
            AppAction::None
        }
        (KeyCode::Down, KeyModifiers::SHIFT | KeyModifiers::ALT) => {
            app.scroll_chat_down(3);
            AppAction::None
        }
        (KeyCode::Up, _) => {
            if !slash_matches.is_empty() {
                let len = slash_matches.len();
                app.slash_selected = (app.slash_selected + len - 1) % len;
            } else if recall_open && app.items.len() > 1 {
                app.move_selection(-1);
                maybe_load_selected_preview(app, tx);
            } else if app.query.is_empty() && app.chat_max_scroll > 0 {
                app.scroll_chat_up(3);
            } else {
                app.recall_prev_history();
            }
            AppAction::None
        }
        (KeyCode::Down, _) => {
            if !slash_matches.is_empty() {
                let len = slash_matches.len();
                app.slash_selected = (app.slash_selected + 1) % len;
            } else if recall_open && app.items.len() > 1 {
                app.move_selection(1);
                maybe_load_selected_preview(app, tx);
            } else if app.query.is_empty() && app.chat_max_scroll > 0 {
                app.scroll_chat_down(3);
            } else {
                app.recall_next_history();
            }
            AppAction::None
        }
        (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            if !slash_matches.is_empty() {
                let len = slash_matches.len();
                app.slash_selected = (app.slash_selected + len - 1) % len;
            } else if recall_open && app.items.len() > 1 {
                app.move_selection(-1);
                maybe_load_selected_preview(app, tx);
            } else {
                app.recall_prev_history();
            }
            AppAction::None
        }
        (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            if !slash_matches.is_empty() {
                let len = slash_matches.len();
                app.slash_selected = (app.slash_selected + 1) % len;
            } else if recall_open && app.items.len() > 1 {
                app.move_selection(1);
                maybe_load_selected_preview(app, tx);
            } else {
                app.recall_next_history();
            }
            AppAction::None
        }
        (KeyCode::Tab, _) => {
            if !slash_matches.is_empty() {
                let idx = app.slash_selected.min(slash_matches.len() - 1);
                let cmd = slash_matches[idx].0;
                app.set_query_text(format!("{cmd} "));
            } else if recall_open {
                app.scope = app.scope.next();
                app.sync_live_ask_row();
                trigger_search(app, tx);
            } else if app.is_live_recall_peek() {
                app.recall_expanded = true;
                if app.items.len() > 1 && app.selected == 0 {
                    app.selected = 1;
                }
                maybe_load_selected_preview(app, tx);
            } else {
                toggle_mode(app, tx);
            }
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            if recall_open {
                app.scope = app.scope.prev();
                app.sync_live_ask_row();
                trigger_search(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            let trimmed = app.query.trim().to_string();
            if trimmed.is_empty() {
                return AppAction::None;
            }
            if trimmed.starts_with('/') {
                return execute_slash_command(app, &trimmed, tx);
            }
            // If user navigated down onto a live local document/message/draft, open it cleanly
            // in full Search & Preview view; if on row 0 (`AskAi`), submit to Chat!
            if recall_open {
                if let Some(item) = app.selected_item().cloned() {
                    if !matches!(item, ResultItem::AskAi { .. }) {
                        app.mode = UiMode::Search;
                        app.cancel_preview();
                        app.preview_key = Some(item.key());
                        app.preview = PreviewContent::Loading(item.key());
                        app.preview_task = Some(spawn_preview(tx.clone(), item));
                        return AppAction::None;
                    }
                }
            }
            app.record_input_history(&trimmed);
            trigger_ai(app, trimmed, false, tx);
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            if !app.query.starts_with('/') {
                schedule_search(app);
            }
            AppAction::None
        }
        _ => AppAction::None,
    }
}

fn handle_search_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if app.confirm_send_draft_id.is_some() {
                app.confirm_send_draft_id = None;
                return AppAction::None;
            }
            if !app.query.is_empty() {
                app.clear_query();
                schedule_search(app);
                return AppAction::None;
            }
            app.mode = UiMode::Chat;
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            spawn_reindex(tx.clone());
            AppAction::None
        }
        (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item() {
                return AppAction::EditDraftInEditor(Box::new(entry.draft.clone()));
            }
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                let id = entry.draft.draft_id.clone();
                if app.confirm_send_draft_id.as_deref() == Some(id.as_str()) {
                    app.confirm_send_draft_id = None;
                    spawn_resolve_draft(tx.clone(), id, true, entry.challenge);
                    app.status_banner = Some("Sending email via SMTP...".into());
                } else {
                    app.confirm_send_draft_id = Some(id);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                app.confirm_send_draft_id = None;
                spawn_resolve_draft(tx.clone(), entry.draft.draft_id, false, None);
                app.status_banner = Some("Discarding draft...".into());
            }
            AppAction::None
        }
        (KeyCode::Tab, _) => {
            app.scope = app.scope.next();
            app.sync_live_ask_row();
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            app.scope = app.scope.prev();
            app.sync_live_ask_row();
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            app.move_selection(1);
            maybe_load_selected_preview(app, tx);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.move_selection(-1);
            maybe_load_selected_preview(app, tx);
            AppAction::None
        }
        (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            app.scroll_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            app.scroll_preview_up(10);
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            let live_query = app.query.trim().to_string();
            if let Some(item) = app.selected_item().cloned() {
                match item {
                    ResultItem::AskAi { .. } => {
                        if !live_query.is_empty() {
                            app.mode = UiMode::Chat;
                            app.record_input_history(&live_query);
                            trigger_ai(app, live_query, false, tx);
                        }
                    }
                    other => {
                        app.cancel_preview();
                        app.preview_key = Some(other.key());
                        app.preview = PreviewContent::Loading(other.key());
                        app.preview_task = Some(spawn_preview(tx.clone(), other));
                    }
                }
            } else if !live_query.is_empty() {
                app.mode = UiMode::Chat;
                app.record_input_history(&live_query);
                trigger_ai(app, live_query, false, tx);
            }
            AppAction::None
        }
        (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.insert_char(ch);
            schedule_search(app);
            AppAction::None
        }
        _ => AppAction::None,
    }
}

fn handle_history_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if !app.query.is_empty() {
                app.clear_query();
                app.history_selected = 0;
                app.history_preview_scroll = 0;
            } else {
                app.mode = UiMode::Chat;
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
        (KeyCode::PageDown, _) => {
            app.scroll_history_preview_down(10);
            AppAction::None
        }
        (KeyCode::PageUp, _) => {
            app.scroll_history_preview_up(10);
            AppAction::None
        }
        (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            if let Some(th) = app.selected_history_thread().cloned() {
                let id = th.id.clone();
                app.history_threads.retain(|t| t.id != id);
                let len = app.filtered_history_threads().len();
                if len == 0 {
                    app.history_selected = 0;
                } else {
                    app.history_selected = app.history_selected.min(len - 1);
                }
                app.history_preview_scroll = 0;
                spawn_delete_chat_thread(tx.clone(), id);
            }
            AppAction::None
        }
        (KeyCode::Enter, _) => {
            if let Some(th) = app.selected_history_thread().cloned() {
                app.load_chat_thread(&th);
            } else {
                app.mode = UiMode::Chat;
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

fn toggle_mode(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    match app.mode {
        UiMode::Chat => {
            app.mode = UiMode::Search;
            app.sync_live_ask_row();
            trigger_search(app, tx);
        }
        UiMode::Search | UiMode::History => {
            app.mode = UiMode::Chat;
            app.clear_query();
        }
    }
}

fn execute_slash_command(
    app: &mut AppState,
    raw: &str,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    let mut parts = raw.splitn(2, char::is_whitespace);
    let mut cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim().to_string();

    // If user typed a partial slash prefix (e.g. `/dr`) and pressed Enter, resolve selected match.
    let matches = app.matching_slash_commands();
    if !matches.is_empty() && !matches.iter().any(|(c, _)| *c == cmd) {
        let idx = app.slash_selected.min(matches.len() - 1);
        cmd = matches[idx].0.to_string();
    }

    app.clear_query();

    match cmd.as_str() {
        "/history" | "/chats" | "/resume" => {
            app.mode = UiMode::History;
            app.set_query_text(rest);
            app.history_selected = 0;
            app.history_preview_scroll = 0;
            app.history_loaded = false;
            spawn_load_chat_history(tx.clone());
            AppAction::None
        }
        "/screen" => {
            if rest.eq_ignore_ascii_case("clear") || rest.eq_ignore_ascii_case("off") {
                app.screen_context_text = None;
                app.screen_window_label = None;
                app.status_banner = Some("Screen context cleared.".into());
            } else if rest.eq_ignore_ascii_case("region") {
                spawn_screen_capture(tx.clone(), true, None);
            } else if let Some(after_region) = rest
                .strip_prefix("region ")
                .or_else(|| rest.strip_prefix("REGION "))
            {
                let q = after_region.trim();
                spawn_screen_capture(tx.clone(), true, (!q.is_empty()).then(|| q.to_string()));
            } else {
                let followup = (!rest.is_empty()).then_some(rest);
                spawn_screen_capture(tx.clone(), false, followup);
            }
            AppAction::None
        }
        "/search" => {
            open_search_scope(app, ScopeTab::All, rest, tx);
            AppAction::None
        }
        "/contacts" => {
            spawn_contacts_command(tx.clone(), rest);
            AppAction::None
        }
        "/docs" => {
            open_search_scope(app, ScopeTab::Docs, rest, tx);
            AppAction::None
        }
        "/mail" => {
            open_search_scope(app, ScopeTab::Mail, rest, tx);
            AppAction::None
        }
        "/wa" => {
            open_search_scope(app, ScopeTab::WhatsApp, rest, tx);
            AppAction::None
        }
        "/drafts" => {
            open_search_scope(app, ScopeTab::Drafts, rest, tx);
            AppAction::None
        }
        "/deep" => {
            if rest.is_empty() {
                app.status_banner = Some("Usage: /deep <question>".into());
            } else {
                app.record_input_history(&rest);
                trigger_ai(app, rest, true, tx);
            }
            AppAction::None
        }
        "/roots" => {
            spawn_roots_command(tx.clone(), rest);
            AppAction::None
        }
        "/reindex" => {
            spawn_reindex(tx.clone());
            AppAction::None
        }
        "/stats" => {
            app.show_observability = true;
            AppAction::None
        }
        "/agy" => make_handoff_action(app, (!rest.is_empty()).then_some(rest)),
        "/clear" | "/new" => {
            app.cancel_ai();
            app.chat_id = new_chat_session_id();
            app.turns.clear();
            app.memory.clear();
            app.chat_scroll = 0;
            app.chat_auto_scroll = true;
            app.status_banner = Some("Fresh conversation started.".into());
            AppAction::None
        }
        "/help" => {
            app.turns.push(ChatTurn::system_note(
                "/help",
                "Commands:\n\
                 - `/history [q]` (`/chats`) — browse, filter, resume, or delete previous chats\n\
                 - `/screen [region|clear|question]` — zero-flash window, exact doc/tmux, or region capture\n\
                 - `/search [q]`, `/docs`, `/mail`, `/wa`, `/drafts` — full-screen index browser (`Ctrl+F`)\n\
                 - `/contacts [q]` — inspect unified Email + WhatsApp contact graph & aliases\n\
                 - `/deep <q>` — force full LLM reasoning (`Ctrl+R` re-runs last turn deeply)\n\
                 - `/roots` | `/roots add ~/path` | `/roots remove ~/path` — manage indexed folders\n\
                 - `/reindex` — scan configured folders now\n\
                 - `/stats` — observability & index health (`Ctrl+O`)\n\
                 - `/agy [task]` — hand off full session to Antigravity CLI (`Ctrl+G`)\n\
                 - `/new` | `/clear` — reset transcript & working memory   ·   `/quit` — exit (`Ctrl+C`)\n\n\
                 Shortcuts:\n\
                 - `Enter` ask   ·   `Tab` expand live recall   ·   `Ctrl+T` toggle tool details\n\
                 - `↑`/`↓` scroll / history   ·   `Ctrl+←`/`→` jump word   ·   `Ctrl+W` delete word   ·   `Esc` fold/cancel",
            ));
            app.chat_auto_scroll = true;
            AppAction::None
        }
        "/quit" | "/exit" => AppAction::Quit,
        _ => {
            app.status_banner = Some(format!("Unknown command '{cmd}'. Type /help."));
            AppAction::None
        }
    }
}

fn open_search_scope(
    app: &mut AppState,
    scope: ScopeTab,
    query: String,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    app.mode = UiMode::Search;
    app.scope = scope;
    app.set_query_text(query);
    trigger_search(app, tx);
}

fn make_handoff_action(app: &AppState, override_query: Option<String>) -> AppAction {
    let query = override_query
        .or_else(|| {
            let trimmed = app.query.trim();
            (!trimmed.is_empty() && !trimmed.starts_with('/')).then(|| trimmed.to_string())
        })
        .or_else(|| {
            app.turns
                .iter()
                .rev()
                .find(|t| !t.is_system_note)
                .map(|t| t.query.clone())
        })
        .unwrap_or_default();

    AppAction::HandoffAgy {
        query,
        transcript: app.format_transcript_for_handoff(),
        screen_context: app.screen_context_text.clone(),
    }
}

pub fn schedule_search(app: &mut AppState) {
    app.cancel_search();
    app.search_gen += 1;
    app.search_dirty_at = Some(std::time::Instant::now());
}

pub fn trigger_search(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    app.cancel_search();
    app.search_dirty_at = None;
    app.search_gen += 1;
    app.search_task = Some(spawn_search(
        tx.clone(),
        app.search_gen,
        app.query.clone(),
        app.scope,
    ));
}

pub fn trigger_ai(
    app: &mut AppState,
    query: String,
    force_llm: bool,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    app.cancel_search();
    app.search_dirty_at = None;
    if let Some(last) = app.turns.last_mut() {
        last.streaming = false;
    }
    app.cancel_ai();
    app.clear_query();

    let memory = app.memory.clone();
    let gen = app.ai_gen;
    app.turns.push(ChatTurn::pending(gen, query.clone()));
    app.chat_auto_scroll = true;
    app.ai_task = Some(spawn_ai_turn(
        tx.clone(),
        gen,
        query,
        memory,
        app.screen_context_text.clone(),
        force_llm,
    ));
}

pub fn maybe_load_selected_preview(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    if app.mode != UiMode::Search && !app.is_live_recall_open() {
        return;
    }
    let Some(item) = app.selected_item().cloned() else {
        return;
    };
    if matches!(item, ResultItem::AskAi { .. }) {
        return;
    }
    let key = item.key();
    if app.preview_key.as_deref() == Some(key.as_str()) {
        return;
    }
    app.cancel_preview();
    app.preview_key = Some(key);
    app.preview_task = Some(spawn_preview(tx.clone(), item));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TuiLaunchOptions;
    use crossterm::event::KeyEvent;

    #[tokio::test]
    async fn typing_second_query_directly_after_first_enter_appends_clean_second_turn() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "who was the first president of united states?".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert!(app.query.is_empty());
        assert_eq!(app.turns.len(), 1);
        assert_eq!(
            app.turns[0].query,
            "who was the first president of united states?"
        );

        for ch in "can you find the lattice paper on my machine?".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.turns.len(), 2);
        assert_eq!(
            app.turns[1].query,
            "can you find the lattice paper on my machine?"
        );
        assert!(!app.turns[0].streaming);
        assert!(app.turns[1].streaming);
    }

    #[tokio::test]
    async fn slash_commands_switch_modes_and_handoff() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "/drafts".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Search);
        assert_eq!(app.scope, ScopeTab::Drafts);

        // Esc returns to Chat mode
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);

        // /agy returns HandoffAgy action
        for ch in "/agy compare pdf".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        let act = handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        match act {
            AppAction::HandoffAgy { query, .. } => assert_eq!(query, "compare pdf"),
            other => panic!("expected HandoffAgy, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn scrolling_ai_transcript_does_not_open_live_recall_or_jump_to_top() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        app.record_input_history("summarize the architecture");
        app.turns.push(ChatTurn::system_note("turn", "long answer"));
        app.chat_max_scroll = 40;
        app.chat_scroll = 40;
        app.chat_auto_scroll = true;

        // Trackpad/mouse scroll up moves smoothly from bottom (40 -> 37) and keeps query empty.
        let scroll_up = MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 10,
            row: 5,
            modifiers: KeyModifiers::NONE,
        };
        handle_mouse_event(&mut app, scroll_up, &tx);
        assert!(app.query.is_empty());
        assert!(!app.is_live_recall_open());
        assert!(!app.chat_auto_scroll);
        assert_eq!(app.chat_scroll, 37);

        // Plain Up arrow while reading a scrollable AI answer also scrolls instead of opening recall.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Up), &tx);
        assert!(app.query.is_empty());
        assert!(!app.is_live_recall_open());
        assert_eq!(app.chat_scroll, 34);

        // PageUp scrolls by 10 lines instead of teleporting to 0.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::PageUp), &tx);
        assert_eq!(app.chat_scroll, 24);

        // PageDown back to bottom clamps at 40 and re-engages auto-scroll.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::PageDown), &tx);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::PageDown), &tx);
        assert_eq!(app.chat_scroll, 40);
        assert!(app.chat_auto_scroll);

        // Ctrl+P recalls prompt history without popping open the Live Recall drawer.
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.query, "summarize the architecture");
        assert!(!app.is_live_recall_open());
    }

    #[tokio::test]
    async fn history_command_filters_and_resumes_saved_chat_with_memory() {
        use crate::state::{PersistedChatThread, PersistedChatTurn};
        use omafind_core::agent::ConversationMemory;

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "/history".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::History);

        let mut mem = ConversationMemory::default();
        mem.active_contacts.push("Alex Rivera".into());
        app.history_loaded = true;
        app.history_threads = vec![
            PersistedChatThread {
                id: "chat-1".into(),
                title: "Lattice paper summary".into(),
                updated_at: 1_700_000_001_000,
                turns: vec![PersistedChatTurn {
                    query: "summarize lattice paper".into(),
                    answer: "Lattice is declarative analytics.".into(),
                    route_label: "local".into(),
                    model_label: "qwen2.5:3b".into(),
                    elapsed_ms: Some(420),
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                }],
                memory: None,
            },
            PersistedChatThread {
                id: "chat-2".into(),
                title: "Latest message from Alex".into(),
                updated_at: 1_700_000_002_000,
                turns: vec![PersistedChatTurn {
                    query: "find latest message from Alex".into(),
                    answer: "Alex sent a WhatsApp update.".into(),
                    route_label: "zero-llm".into(),
                    model_label: String::new(),
                    elapsed_ms: Some(12),
                    local_sources: Vec::new(),
                    web_sources: Vec::new(),
                }],
                memory: Some(mem),
            },
        ];

        // Type filter "alex" to narrow to chat-2
        for ch in "alex".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        assert_eq!(app.filtered_history_threads().len(), 1);

        // Press Enter to resume chat-2 into Chat mode with restored memory
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert_eq!(app.chat_id, "chat-2");
        assert_eq!(app.turns.len(), 1);
        assert_eq!(app.memory.active_contacts, vec!["Alex Rivera".to_string()]);
    }
}
