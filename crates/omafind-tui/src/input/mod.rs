//! Keyboard & slash-command handler for conversational `Chat` mode and `Search` drawer.

use crate::state::{
    new_chat_session_id, AppAction, AppState, ChatTurn, MailFilterTab, PreviewContent, ResultItem,
    ScopeTab, UiMode,
};
use crate::worker::{
    spawn_ai_turn, spawn_audit_watcher, spawn_create_quick_reply_draft, spawn_load_chat_history,
    spawn_load_daily_brief, spawn_load_desktop_state, spawn_load_memory_facts,
    spawn_load_more_mail, spawn_load_protocols_view, spawn_load_remote_audit, spawn_mail_archive,
    spawn_mail_digest, spawn_mail_feedback, spawn_mail_implicit_signal, spawn_mail_move_category,
    spawn_mail_set_read, spawn_mail_snooze, spawn_mail_undo, spawn_mail_unsubscribe,
    spawn_preview, spawn_preview_debounced, spawn_prune_promo_emails, spawn_reindex,
    spawn_resolve_draft, spawn_search, WorkerEvent,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

mod mouse;
mod slash;
mod subviews;

pub use mouse::handle_mouse_event;
pub use subviews::maybe_load_selected_contact_messages;

use mouse::copy_current_context;
use slash::{execute_slash_command, make_handoff_action};
use subviews::{
    handle_audit_key, handle_brief_key, handle_contacts_key, handle_desktop_key,
    handle_history_key, handle_memory_key, handle_protocols_key,
};

pub fn handle_key_event(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    app.status_banner = None;

    if app.show_observability {
        match (key.code, key.modifiers) {
            (KeyCode::Char('h'), KeyModifiers::ALT) | (KeyCode::F(1), _) => {
                app.show_inline_hints = !app.show_inline_hints;
                app.preview_render_cache = None;
            }
            (KeyCode::Char('y'), KeyModifiers::CONTROL) => {
                copy_current_context(app, None);
            }
            (KeyCode::Char('q'), KeyModifiers::CONTROL) => {
                return AppAction::Quit;
            }
            (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                if app.selection.is_some_and(|s| s.has_span) {
                    copy_current_context(app, None);
                    app.clear_selection();
                    app.status_banner = Some("Copied selection (Ctrl+C again to quit)".into());
                } else {
                    return AppAction::Quit;
                }
            }
            (KeyCode::Esc, _) => {
                if app.selection.is_some_and(|s| s.has_span) {
                    app.clear_selection();
                } else {
                    app.show_observability = false;
                }
            }
            (KeyCode::Char('o'), KeyModifiers::CONTROL) | (KeyCode::Char('q'), _) => {
                app.clear_selection();
                app.show_observability = false;
            }
            _ => {}
        }
        return AppAction::None;
    }

    match (key.code, key.modifiers) {
        (KeyCode::Char('y'), KeyModifiers::CONTROL) => {
            copy_current_context(app, None);
            return AppAction::None;
        }
        (KeyCode::Char('c' | 'C'), m)
            if m.contains(KeyModifiers::CONTROL | KeyModifiers::SHIFT) =>
        {
            copy_current_context(app, None);
            return AppAction::None;
        }
        (KeyCode::Char('q'), KeyModifiers::CONTROL) => {
            return AppAction::Quit;
        }
        (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
            if app.selection.is_some_and(|s| s.has_span) {
                copy_current_context(app, None);
                app.clear_selection();
                app.status_banner = Some("Copied selection (Ctrl+C again to quit)".into());
                return AppAction::None;
            }
            return AppAction::Quit;
        }
        (KeyCode::Esc, _) if app.selection.is_some_and(|s| s.has_span) => {
            app.clear_selection();
            return AppAction::None;
        }
        _ => {}
    }

    // Any normal typing/navigation clears stale visual highlight coordinates.
    app.clear_selection();

    match (key.code, key.modifiers) {
        (KeyCode::Char('h'), KeyModifiers::ALT) | (KeyCode::F(1), _) => {
            app.show_inline_hints = !app.show_inline_hints;
            app.preview_render_cache = None;
            return AppAction::None;
        }
        (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
            app.show_observability = true;
            return AppAction::None;
        }
        (KeyCode::Char('g'), KeyModifiers::CONTROL) => {
            return make_handoff_action(app, None);
        }
        (KeyCode::Char('l'), KeyModifiers::CONTROL) => {
            reset_to_landing_clean(app, tx);
            return AppAction::None;
        }
        (KeyCode::Left, KeyModifiers::ALT) => {
            navigate_back(app, tx);
            return AppAction::None;
        }
        (KeyCode::Char('f'), KeyModifiers::CONTROL) => {
            toggle_mode(app, tx);
            return AppAction::None;
        }
        (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
            app.show_tool_details = !app.show_tool_details;
            app.status_banner = Some(if app.show_tool_details {
                "Tool trace & plan: expanded (Ctrl+T to collapse)".into()
            } else {
                "Tool trace & plan: compact (Ctrl+T to expand)".into()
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
            if app.mode == UiMode::Search
                && app.scope == ScopeTab::Mail
                && app.query.is_empty()
            {
                app.sources_view = false;
                app.confirm_prune_promo = false;
                app.mail_filter = app.mail_filter.prev();
                trigger_search(app, tx);
            } else {
                app.move_cursor_left();
            }
            return AppAction::None;
        }
        (KeyCode::Right, _) => {
            if app.mode == UiMode::Search
                && app.scope == ScopeTab::Mail
                && app.query.is_empty()
            {
                app.sources_view = false;
                app.confirm_prune_promo = false;
                app.mail_filter = app.mail_filter.next();
                trigger_search(app, tx);
            } else {
                app.move_cursor_right();
            }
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
            on_query_edited(app, tx);
            return AppAction::None;
        }
        (KeyCode::Backspace, _) => {
            app.backspace();
            on_query_edited(app, tx);
            return AppAction::None;
        }
        (KeyCode::Char('w'), KeyModifiers::CONTROL) => {
            app.delete_word_backward();
            on_query_edited(app, tx);
            return AppAction::None;
        }
        _ => {}
    }

    match app.mode {
        UiMode::Chat => handle_chat_key(app, key, tx),
        UiMode::Search => handle_search_key(app, key, tx),
        UiMode::History => handle_history_key(app, key, tx),
        UiMode::Audit => handle_audit_key(app, key, tx),
        UiMode::Contacts => handle_contacts_key(app, key, tx),
        UiMode::Protocols => handle_protocols_key(app, key, tx),
        UiMode::Memory => handle_memory_key(app, key, tx),
        UiMode::Desktop => handle_desktop_key(app, key, tx),
        UiMode::Brief => handle_brief_key(app, key, tx),
    }
}

pub(super) fn on_query_edited(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    if app.mode == UiMode::History {
        app.history_selected = 0;
        app.history_preview_scroll = 0;
        app.confirm_delete_chat_id = None;
    } else if app.mode == UiMode::Audit {
        app.audit_selected = 0;
        app.audit_preview_scroll = 0;
    } else if app.mode == UiMode::Contacts {
        app.contacts_selected = 0;
        app.contacts_preview_scroll = 0;
        maybe_load_selected_contact_messages(app, tx);
    } else if app.mode == UiMode::Protocols {
        app.protocols_selected = 0;
        app.protocols_preview_scroll = 0;
    } else if app.mode == UiMode::Memory {
        app.memory_selected = 0;
        app.memory_preview_scroll = 0;
    } else if app.mode == UiMode::Desktop {
        app.desktop_selected = 0;
        app.desktop_preview_scroll = 0;
    } else if app.mode == UiMode::Brief {
        app.brief_selected = 0;
        app.brief_preview_scroll = 0;
    } else {
        schedule_search(app);
    }
}


fn latest_pending_chat_draft(app: &AppState) -> Option<omafind_core::db::DraftRecord> {
    app.turns
        .iter()
        .rev()
        .find_map(|t| t.created_draft.clone())
        .filter(|d| matches!(d.status.as_str(), "pending" | "awaiting_ui"))
}

fn chat_has_sources(app: &AppState) -> bool {
    app.turns.iter().any(|turn| {
        let is_zero = turn.route_label.contains("zero-llm");
        !turn.web_sources.is_empty() || (!is_zero && !turn.local_sources.is_empty())
    })
}

fn handle_inline_chat_draft_shortcut(
    app: &mut AppState,
    code: KeyCode,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> bool {
    let Some(draft) = latest_pending_chat_draft(app) else {
        return false;
    };
    let id = draft.draft_id.clone();
    match code {
        KeyCode::Char('s') => {
            if draft.status == "awaiting_ui" {
                app.status_banner = Some(
                    "Open /drafts to approve this external awaiting_ui draft.".into(),
                );
                return true;
            }
            if app.confirm_send_draft_id.as_deref() == Some(id.as_str()) {
                app.confirm_send_draft_id = None;
                spawn_resolve_draft(tx.clone(), id, true, None);
                app.status_banner = Some(if draft.connector == "whatsapp" {
                    "Sending WhatsApp message...".into()
                } else {
                    "Sending email via SMTP...".into()
                });
            } else {
                app.confirm_send_draft_id = Some(id);
                let target = if draft.connector == "whatsapp" {
                    format!("WhatsApp message to {}", draft.display_title())
                } else {
                    format!("email to {}", draft.to.join(", "))
                };
                app.status_banner = Some(format!(
                    "Press Alt+S or Ctrl+S again to send {target} (Esc to cancel)."
                ));
            }
            true
        }
        KeyCode::Char('x') => {
            app.confirm_send_draft_id = None;
            spawn_resolve_draft(tx.clone(), id, false, None);
            app.status_banner = Some("Discarding draft...".into());
            true
        }
        _ => false,
    }
}

fn handle_draft_shortcut(
    app: &mut AppState,
    code: KeyCode,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> bool {
    match code {
        KeyCode::Char('s') => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                if !matches!(entry.draft.status.as_str(), "pending" | "awaiting_ui") {
                    return true;
                }
                let id = entry.draft.draft_id.clone();
                if app.confirm_send_draft_id.as_deref() == Some(id.as_str()) {
                    app.confirm_send_draft_id = None;
                    spawn_resolve_draft(tx.clone(), id, true, entry.challenge);
                    app.status_banner = Some(if entry.draft.connector == "whatsapp" {
                        "Sending WhatsApp message...".into()
                    } else {
                        "Sending email via SMTP...".into()
                    });
                } else {
                    app.confirm_send_draft_id = Some(id);
                }
                return true;
            }
            false
        }
        KeyCode::Char('x') => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item().cloned() {
                if !matches!(entry.draft.status.as_str(), "pending" | "awaiting_ui") {
                    return true;
                }
                app.confirm_send_draft_id = None;
                spawn_resolve_draft(tx.clone(), entry.draft.draft_id, false, None);
                app.status_banner = Some("Discarding draft...".into());
                return true;
            }
            false
        }
        _ => false,
    }
}

pub(super) fn finalize_cancelled_streaming_turn(app: &mut AppState) {
    let record_mem = if let Some(turn) = app.active_streaming_turn_mut() {
        let was_unfinished = !turn.generation_finished;
        turn.streaming = false;
        turn.generation_finished = true;
        turn.revealed_bytes = turn.answer.len();
        if let Some(ref mut plan) = turn.plan {
            plan.compiling = false;
            for step in &mut plan.steps {
                if step.status == omafind_core::agent::PlanStepStatus::Running {
                    step.status = omafind_core::agent::PlanStepStatus::Failed;
                    if step.summary.is_none() {
                        step.summary = Some("cancelled".into());
                    }
                }
            }
            if plan.synth_status == omafind_core::agent::PlanStepStatus::Running {
                plan.synth_status = omafind_core::agent::PlanStepStatus::Failed;
            }
        }
        for ts in &mut turn.tool_steps {
            if ts.summary.is_none() {
                ts.summary = Some("cancelled".into());
                ts.ok = false;
            }
        }
        turn.invalidate_cache();
        if was_unfinished {
            if !turn.answer.trim().is_empty() {
                let clean = omafind_core::ai::strip_inline_draft(&turn.answer);
                Some((turn.query.clone(), clean))
            } else {
                if turn.error.is_none() {
                    turn.error = Some("Cancelled.".into());
                }
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    if let Some((q, clean)) = record_mem {
        app.memory.record_turn(&q, &clean);
    }
    app.cancel_ai();
}

fn handle_chat_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    if app.source_focus.is_some() {
        if let Some(action) = crate::sources_nav::handle_key(app, key, tx) {
            return action;
        }
    }
    let slash_matches = app.matching_slash_commands();
    let recall_open = app.is_live_recall_open();

    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if app.confirm_prune_promo {
                app.confirm_prune_promo = false;
                return AppAction::None;
            }
            if app.confirm_unsub_msg_id.is_some() {
                app.confirm_unsub_msg_id = None;
                return AppAction::None;
            }
            if app.confirm_send_draft_id.is_some() {
                app.confirm_send_draft_id = None;
                return AppAction::None;
            }
            if app.is_ai_streaming() {
                finalize_cancelled_streaming_turn(app);
                app.status_banner = Some("AI request cancelled.".into());
                return AppAction::None;
            }
            if app.recall_expanded {
                app.recall_expanded = false;
                app.scope = ScopeTab::All;
                app.selected = 0;
                return AppAction::None;
            }
            if !app.query.is_empty() {
                app.clear_query();
                app.scope = ScopeTab::All;
                app.set_preview(PreviewContent::Empty);
                app.preview_key = None;
                schedule_search(app);
                return AppAction::None;
            }
            if app.chat_origin == Some(UiMode::History) {
                return_to_history(app, tx);
                return AppAction::None;
            }
            if app.turns.is_empty() {
                return if app.is_hud_window {
                    AppAction::StashHud
                } else {
                    AppAction::Quit
                };
            }
            app.status_banner = Some(
                "Type /clear (Ctrl+L) for home, /history for chats, or Ctrl+C to quit.".into(),
            );
            AppAction::None
        }
        (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            if recall_open {
                if let Some(ResultItem::Draft(entry)) = app.selected_item() {
                    return AppAction::EditDraftInEditor(Box::new(entry.draft.clone()));
                }
            }
            if let Some(draft) = latest_pending_chat_draft(app) {
                return AppAction::EditDraftInEditor(Box::new(draft));
            }
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::ALT) => {
            if handle_inline_chat_draft_shortcut(app, KeyCode::Char('s'), tx) {
                return AppAction::None;
            }
            AppAction::None
        }
        (KeyCode::Char(c @ ('s' | 'x')), KeyModifiers::CONTROL) if recall_open => {
            handle_draft_shortcut(app, KeyCode::Char(c), tx);
            AppAction::None
        }
        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
            handle_inline_chat_draft_shortcut(app, KeyCode::Char('x'), tx);
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
            if (app.confirm_send_draft_id.is_some() || !chat_has_sources(app))
                && handle_inline_chat_draft_shortcut(app, KeyCode::Char('s'), tx)
            {
                return AppAction::None;
            }
            crate::sources_nav::toggle(app);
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
        (KeyCode::Char(d @ '1'..='4'), KeyModifiers::ALT)
            if app.turns.is_empty() && !recall_open && slash_matches.is_empty() =>
        {
            let idx = (d as usize) - ('1' as usize);
            if let Some(th) = app.history_threads.get(idx).cloned() {
                app.load_chat_thread(&th);
                app.chat_origin = None;
                app.history_from_landing = false;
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
            }
            AppAction::None
        }
        (KeyCode::Char('d'), KeyModifiers::ALT)
            if !recall_open && slash_matches.is_empty() =>
        {
            app.status_banner = Some("Generating 14d cross-channel digest…".into());
            spawn_mail_digest(tx.clone(), 14);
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
                maybe_load_selected_preview_debounced(app, tx);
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
                maybe_load_selected_preview_debounced(app, tx);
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
                maybe_load_selected_preview_debounced(app, tx);
            } else if key.code == KeyCode::Char('k')
                && !app.query.is_empty()
                && app.cursor_pos < app.query.chars().count()
            {
                app.kill_to_end();
                on_query_edited(app, tx);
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
                maybe_load_selected_preview_debounced(app, tx);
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
                app.cancel_preview();
                app.preview_key = None;
                app.set_preview(crate::state::PreviewContent::Empty);
                app.items.retain(|it| matches!(it, crate::state::ResultItem::AskAi { .. }));
                app.sync_live_ask_row();
                trigger_search(app, tx);
            } else if app.is_live_recall_peek() {
                app.recall_expanded = true;
                if app.items.len() > 1 && app.selected == 0 {
                    app.selected = 1;
                }
                maybe_load_selected_preview(app, tx);
            }
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            if recall_open {
                app.scope = app.scope.prev();
                app.cancel_preview();
                app.preview_key = None;
                app.set_preview(crate::state::PreviewContent::Empty);
                app.items.retain(|it| matches!(it, crate::state::ResultItem::AskAi { .. }));
                app.sync_live_ask_row();
                trigger_search(app, tx);
            }
            AppAction::None
        }
        (KeyCode::Enter, KeyModifiers::ALT) => {
            if recall_open {
                if let Some(ResultItem::App(m)) = app.selected_item() {
                    return AppAction::LaunchApp(m.app.clone());
                }
            }
            if app.is_live_recall_peek() {
                if let Some(m) = app.top_app_match().cloned() {
                    return AppAction::LaunchApp(m.app);
                }
                let q = app.query.trim();
                if !q.is_empty() && !q.starts_with('/') && q.split_whitespace().count() <= 4 {
                    if let Some(top) = omafind_core::apps::search_desktop_apps_cached(q, 1)
                        .into_iter()
                        .find(|m| m.score >= 50.0)
                    {
                        return AppAction::LaunchApp(top.app);
                    }
                }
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
            if let Some(trig) = omafind_core::protocols::parse_protocol_trigger(&trimmed) {
                app.record_input_history(&trimmed);
                app.clear_query();
                match trig {
                    omafind_core::protocols::ProtocolTrigger::List => {
                        crate::worker::spawn_list_protocols(tx.clone());
                    }
                    omafind_core::protocols::ProtocolTrigger::Run {
                        name,
                        note,
                        dry_run,
                    } => {
                        crate::worker::spawn_run_protocol(tx.clone(), name, note, dry_run);
                    }
                    omafind_core::protocols::ProtocolTrigger::Resume { run_id } => {
                        crate::worker::spawn_resume_protocol(tx.clone(), run_id);
                    }
                }
                return AppAction::None;
            }
            // If user navigated down onto a live local document/message/draft/app, launch apps
            // directly or open local items cleanly in Search & Preview view; row 0 (`AskAi`) submits to Chat.
            if recall_open {
                if let Some(item) = app.selected_item().cloned() {
                    match item {
                        ResultItem::AskAi { .. } => {}
                        ResultItem::App(m) => {
                            return AppAction::LaunchApp(m.app);
                        }
                        other => {
                            app.mode = UiMode::Search;
                            app.cancel_preview();
                            app.preview_key = Some(other.key());
                            app.preview = PreviewContent::Loading(other.key());
                            app.preview_task = Some(spawn_preview(tx.clone(), other));
                            return AppAction::None;
                        }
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

fn flush_mail_dwell_signal(app: &mut AppState) {
    if let Some((msg_id, opened_at)) = app.mail_preview_opened_at.take() {
        let elapsed = opened_at.elapsed();
        if !app.mail_preview_dwell_recorded && elapsed >= Duration::from_secs(12) {
            let skipped = collect_skipped_above_ids(app, &msg_id);
            spawn_mail_implicit_signal(msg_id, "dwell_read", skipped);
        } else if !app.mail_preview_dwell_recorded
            && elapsed < Duration::from_secs(2)
            && matches!(
                app.mail_filter,
                MailFilterTab::AwaitReply | MailFilterTab::Core
            )
        {
            spawn_mail_implicit_signal(msg_id, "quick_bounce", Vec::new());
        }
    }
    app.mail_preview_dwell_recorded = false;
}

fn collect_skipped_above_ids(app: &AppState, engaged_id: &str) -> Vec<String> {
    let mut skipped = Vec::new();
    for it in &app.items {
        if let ResultItem::Message(m) = it {
            if m.id == engaged_id || m.thread_id == engaged_id {
                break;
            }
            if m.connector == "email" && !m.id.is_empty() {
                skipped.push(m.id.clone());
                if skipped.len() >= 4 {
                    break;
                }
            }
        }
    }
    skipped
}

pub(super) fn record_selected_mail_opened(app: &mut AppState) {
    flush_mail_dwell_signal(app);
    if app.scope == ScopeTab::Mail {
        if let Some(ResultItem::Message(m)) = app.selected_item() {
            if m.connector == "email" && !m.id.is_empty() {
                app.mail_preview_opened_at = Some((m.id.clone(), Instant::now()));
                app.mail_preview_dwell_recorded = false;
            }
        }
    }
}

pub(super) fn maybe_prefetch_more_mail(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    if app.scope != ScopeTab::Mail
        || app.mail_filter == MailFilterTab::AwaitReply
        || !app.mail_has_more
        || app.mail_loading_more
    {
        return;
    }
    if app.selected.saturating_add(18) >= app.items.len() {
        if let Some(cursor) = app.mail_next_cursor {
            app.mail_loading_more = true;
            spawn_load_more_mail(
                tx.clone(),
                app.search_gen,
                app.query.clone(),
                app.mail_filter,
                app.mail_account_filter.clone(),
                cursor,
            );
        }
    }
}

fn extract_primary_email_link(preview: &PreviewContent) -> Option<(String, String)> {
    let PreviewContent::Thread {
        connector,
        messages,
        ..
    } = preview
    else {
        return None;
    };
    if connector != "email" {
        return None;
    }
    let latest = messages.last()?;
    // 1. Prefer `[1] https://...` footnote link extracted by our HTML/plain sanitizer.
    for line in latest.body_text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("[1]") {
            let u = rest.trim();
            if u.starts_with("https://") || u.starts_with("http://") {
                return Some((latest.id.clone(), u.to_string()));
            }
        }
    }
    // 2. Fall back to first public https:// URL in the latest message body.
    if let Some(u) = crate::link_preview::extract_public_https_urls(&latest.body_text)
        .into_iter()
        .next()
    {
        return Some((latest.id.clone(), u));
    }
    None
}

fn handle_search_key(
    app: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    // When the 1-keystroke `/mail` triage bar (`Alt+C`) is active, capture `1..5`, `v`, `m`, `Esc`.
    if app.scope == ScopeTab::Mail && app.mail_triage_bar_open {
        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                app.mail_triage_bar_open = false;
                return AppAction::None;
            }
            (KeyCode::Char(ch @ ('1' | '2' | '3' | '4' | '5' | 'v' | 'm')), KeyModifiers::NONE) => {
                app.mail_triage_bar_open = false;
                if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                    if msg.connector == "email" {
                        match ch {
                            '1' => spawn_mail_move_category(tx.clone(), msg.id, "personal", true),
                            '2' => spawn_mail_move_category(tx.clone(), msg.id, "receipt", true),
                            '3' => spawn_mail_move_category(tx.clone(), msg.id, "automated", true),
                            '4' => spawn_mail_move_category(tx.clone(), msg.id, "newsletter", true),
                            '5' => spawn_mail_move_category(tx.clone(), msg.id, "promo", true),
                            'v' => spawn_mail_feedback(tx.clone(), msg.sender, true, "personal"),
                            'm' => spawn_mail_feedback(tx.clone(), msg.sender, false, "promo"),
                            _ => {}
                        }
                    }
                }
                return AppAction::None;
            }
            _ => {
                app.mail_triage_bar_open = false;
            }
        }
    }

    match (key.code, key.modifiers) {
        (KeyCode::Esc, _) => {
            if app.confirm_prune_promo {
                app.confirm_prune_promo = false;
                return AppAction::None;
            }
            if app.confirm_unsub_msg_id.is_some() {
                app.confirm_unsub_msg_id = None;
                return AppAction::None;
            }
            if app.confirm_send_draft_id.is_some() {
                app.confirm_send_draft_id = None;
                return AppAction::None;
            }
            if !app.query.is_empty() {
                app.clear_query();
                schedule_search(app);
                return AppAction::None;
            }
            flush_mail_dwell_signal(app);
            leave_subview(app, tx);
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
            spawn_reindex(tx.clone());
            AppAction::None
        }
        (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            if let Some(ResultItem::Draft(entry)) = app.selected_item() {
                if matches!(entry.draft.status.as_str(), "pending" | "awaiting_ui") {
                    return AppAction::EditDraftInEditor(Box::new(entry.draft.clone()));
                }
            }
            AppAction::None
        }
        (KeyCode::Char('b'), KeyModifiers::CONTROL) | (KeyCode::F(2), _)
            if app.scope == ScopeTab::Mail =>
        {
            flush_mail_dwell_signal(app);
            app.sources_view = false;
            app.confirm_prune_promo = false;
            app.mail_triage_bar_open = false;
            app.mail_filter = app.mail_filter.next();
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::Char('a'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            flush_mail_dwell_signal(app);
            app.cycle_mail_account_filter();
            let lbl = app.mail_account_filter_label();
            app.status_banner = Some(format!("Mail account filter: {lbl}"));
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::Char('c'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.connector == "email")
            {
                app.mail_triage_bar_open = !app.mail_triage_bar_open;
            }
            AppAction::None
        }
        (KeyCode::Char('z'), KeyModifiers::CONTROL) if app.scope == ScopeTab::Mail => {
            spawn_mail_undo(tx.clone());
            AppAction::None
        }
        (KeyCode::Char('q'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            app.mail_expand_quotes = !app.mail_expand_quotes;
            app.preview_seq = app.preview_seq.wrapping_add(1);
            app.preview_render_cache = None;
            app.status_banner = Some(if app.mail_expand_quotes {
                "Expanded quoted history & footers".into()
            } else {
                "Folded quoted history & footers".into()
            });
            AppAction::None
        }
        (KeyCode::Char('o'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if let Some((msg_id, url)) = extract_primary_email_link(&app.preview) {
                match crate::sources_nav::open_external(&url, true) {
                    Ok(()) => {
                        app.mail_preview_dwell_recorded = true;
                        let skipped = collect_skipped_above_ids(app, &msg_id);
                        spawn_mail_implicit_signal(msg_id, "copy_or_open_link", skipped);
                        app.status_banner = Some(format!(
                            "Opened link: {}",
                            crate::link_preview::clean_display_url(&url)
                        ));
                    }
                    Err(e) => {
                        app.status_banner = Some(format!("Link blocked: {e}"));
                    }
                }
            } else {
                app.status_banner = Some("No actionable link found in this email.".into());
            }
            AppAction::None
        }
        (KeyCode::Char('e'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    app.confirm_unsub_msg_id = None;
                    app.status_banner = Some("Archiving email…".into());
                    spawn_mail_archive(tx.clone(), msg.id);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('k'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    let currently_unread = app.mail_unread_ids.contains(&msg.id);
                    let target_read = currently_unread;
                    if target_read {
                        app.mail_unread_ids.remove(&msg.id);
                    } else {
                        app.mail_unread_ids.insert(msg.id.clone());
                    }
                    app.status_banner = Some(if target_read {
                        "Marking read…".into()
                    } else {
                        "Marking unread…".into()
                    });
                    spawn_mail_set_read(tx.clone(), msg.id, target_read);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('s'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    // Cycle quick snooze presets: 2h -> 24h -> 7d -> clear
                    let next_step = match app.mail_snooze_step {
                        Some((ref id, step)) if id == &msg.id => (step + 1) % 4,
                        _ => 0,
                    };
                    app.mail_snooze_step = Some((msg.id.clone(), next_step));
                    let (secs, lbl) = match next_step {
                        0 => (2 * 3600, "2h"),
                        1 => (24 * 3600, "24h"),
                        2 => (7 * 86_400, "7d"),
                        _ => (0, "cleared"),
                    };
                    let title = if msg.subject.trim().is_empty() {
                        msg.sender.clone()
                    } else {
                        msg.subject.clone()
                    };
                    app.status_banner = Some(format!("Snooze ({lbl})…"));
                    spawn_mail_snooze(tx.clone(), msg.id, msg.thread_id, secs, title);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('u'), KeyModifiers::ALT) if app.scope == ScopeTab::Mail => {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    let confirmed = app.confirm_unsub_msg_id.as_deref() == Some(msg.id.as_str());
                    app.status_banner = Some(if confirmed {
                        "Executing unsubscribe…".into()
                    } else {
                        "Checking List-Unsubscribe header…".into()
                    });
                    spawn_mail_unsubscribe(tx.clone(), msg.id, confirmed);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('n'), KeyModifiers::ALT)
            if matches!(app.scope, ScopeTab::Mail | ScopeTab::WhatsApp) =>
        {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    let to_addr = msg
                        .sender
                        .find('<')
                        .and_then(|s| msg.sender[s + 1..].split('>').next())
                        .map(str::trim)
                        .filter(|s| s.contains('@'))
                        .unwrap_or(msg.sender.trim())
                        .to_string();
                    let subj = if msg.subject.trim().to_ascii_lowercase().starts_with("re:") {
                        msg.subject.trim().to_string()
                    } else if msg.subject.trim().is_empty() {
                        "Re:".to_string()
                    } else {
                        format!("Re: {}", msg.subject.trim())
                    };
                    app.status_banner = Some(format!("Opening reply draft to {to_addr}…"));
                    spawn_create_quick_reply_draft(
                        tx.clone(),
                        "email".into(),
                        vec![to_addr],
                        subj,
                        Some(msg.id),
                    );
                } else if msg.connector == "whatsapp" {
                    let jid = msg
                        .thread_id
                        .strip_prefix("wa:")
                        .unwrap_or(&msg.thread_id)
                        .to_string();
                    app.status_banner = Some(format!(
                        "Opening WhatsApp draft to {}…",
                        msg.chat_or_folder
                    ));
                    spawn_create_quick_reply_draft(
                        tx.clone(),
                        "whatsapp".into(),
                        vec![jid],
                        msg.chat_or_folder,
                        Some(msg.id),
                    );
                }
            }
            AppAction::None
        }
        (KeyCode::Char('r'), KeyModifiers::ALT)
            if matches!(app.scope, ScopeTab::Mail | ScopeTab::WhatsApp) =>
        {
            if let Some(ResultItem::Message(msg)) = app.selected_item().cloned() {
                if msg.connector == "email" {
                    app.mail_preview_dwell_recorded = true;
                    let skipped = collect_skipped_above_ids(app, &msg.id);
                    spawn_mail_implicit_signal(msg.id.clone(), "reply_or_action", skipped);
                    let subj = if msg.subject.trim().is_empty() {
                        "this email".to_string()
                    } else {
                        msg.subject.clone()
                    };
                    let prompt = format!(
                        "Draft a concise reply to {} regarding \"{}\"",
                        msg.sender, subj
                    );
                    app.mode = UiMode::Chat;
                    app.record_input_history(&prompt);
                    trigger_ai(app, prompt, false, tx);
                } else if msg.connector == "whatsapp" {
                    let chat_lbl = if msg.chat_or_folder.trim().is_empty() {
                        msg.sender.clone()
                    } else {
                        msg.chat_or_folder.clone()
                    };
                    let prompt = format!(
                        "Draft a concise WhatsApp reply to \"{chat_lbl}\" responding to the latest message."
                    );
                    app.mode = UiMode::Chat;
                    app.record_input_history(&prompt);
                    trigger_ai(app, prompt, false, tx);
                }
            }
            AppAction::None
        }
        (KeyCode::Char('x'), KeyModifiers::CONTROL)
            if app.scope == ScopeTab::Mail && app.mail_filter == MailFilterTab::Promo =>
        {
            if app.confirm_prune_promo {
                app.confirm_prune_promo = false;
                spawn_prune_promo_emails(tx.clone(), 90);
            } else {
                app.confirm_prune_promo = true;
            }
            AppAction::None
        }
        (KeyCode::Char('m'), KeyModifiers::ALT)
            if matches!(app.scope, ScopeTab::Mail | ScopeTab::WhatsApp) =>
        {
            if let Some(ResultItem::Message(msg)) = app.selected_item() {
                if msg.connector == "whatsapp" && !msg.thread_id.trim().is_empty() {
                    spawn_mail_feedback(tx.clone(), format!("wa:{}", msg.thread_id), false, "promo");
                } else if msg.connector == "email" && !msg.sender.trim().is_empty() {
                    spawn_mail_feedback(tx.clone(), msg.sender.clone(), false, "promo");
                }
            }
            AppAction::None
        }
        (KeyCode::Char('v'), KeyModifiers::ALT)
            if matches!(app.scope, ScopeTab::Mail | ScopeTab::WhatsApp) =>
        {
            if let Some(ResultItem::Message(msg)) = app.selected_item() {
                if msg.connector == "whatsapp" && !msg.thread_id.trim().is_empty() {
                    spawn_mail_feedback(
                        tx.clone(),
                        format!("wa:{}", msg.thread_id),
                        true,
                        "personal",
                    );
                } else if msg.connector == "email" && !msg.sender.trim().is_empty() {
                    spawn_mail_feedback(tx.clone(), msg.sender.clone(), true, "personal");
                }
            }
            AppAction::None
        }
        (KeyCode::Char(c @ ('s' | 'x')), KeyModifiers::CONTROL) => {
            handle_draft_shortcut(app, KeyCode::Char(c), tx);
            AppAction::None
        }
        (KeyCode::Tab, _) => {
            app.sources_view = false;
            app.select_first_hit_on_results = false;
            app.scope = app.scope.next();
            app.cancel_preview();
            app.preview_key = None;
            app.set_preview(crate::state::PreviewContent::Empty);
            app.items
                .retain(|it| matches!(it, crate::state::ResultItem::AskAi { .. }));
            app.sync_live_ask_row();
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::BackTab, _) => {
            app.sources_view = false;
            app.select_first_hit_on_results = false;
            app.scope = app.scope.prev();
            app.cancel_preview();
            app.preview_key = None;
            app.set_preview(crate::state::PreviewContent::Empty);
            app.items
                .retain(|it| matches!(it, crate::state::ResultItem::AskAi { .. }));
            app.sync_live_ask_row();
            trigger_search(app, tx);
            AppAction::None
        }
        (KeyCode::Down, _) | (KeyCode::Char('n' | 'j'), KeyModifiers::CONTROL) => {
            app.confirm_unsub_msg_id = None;
            app.move_selection(1);
            record_selected_mail_opened(app);
            maybe_prefetch_more_mail(app, tx);
            maybe_load_selected_preview_debounced(app, tx);
            AppAction::None
        }
        (KeyCode::Up, _) | (KeyCode::Char('p' | 'k'), KeyModifiers::CONTROL) => {
            app.confirm_unsub_msg_id = None;
            app.move_selection(-1);
            record_selected_mail_opened(app);
            maybe_load_selected_preview_debounced(app, tx);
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
                    ResultItem::App(m) => {
                        return AppAction::LaunchApp(m.app);
                    }
                    other => {
                        record_selected_mail_opened(app);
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


pub(super) fn leave_subview(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    let was_history = app.mode == UiMode::History;
    app.cancel_audit_watch();
    app.cancel_contacts_recent();
    app.search_dirty_at = None;
    app.cancel_search();
    app.sources_view = false;
    app.select_first_hit_on_results = false;
    app.confirm_send_draft_id = None;
    app.confirm_delete_chat_id = None;
    let target = app.nav_back.take().unwrap_or(UiMode::Chat);
    // If `/history` was opened from Landing (`turns` originally empty) and user exits back out,
    // return cleanly to Landing rather than getting stuck inside a thread they only peeked at.
    if was_history && app.history_from_landing {
        app.history_from_landing = false;
        reset_to_landing(app, tx, false);
        return;
    }
    app.clear_query();
    app.mode = target;
    if target == UiMode::Chat {
        app.scope = ScopeTab::All;
        app.recall_expanded = false;
    } else if target == UiMode::History {
        spawn_load_chat_history(tx.clone());
    } else if target == UiMode::Contacts {
        maybe_load_selected_contact_messages(app, tx);
    } else if target == UiMode::Protocols {
        spawn_load_protocols_view(tx.clone());
    } else if target == UiMode::Memory {
        spawn_load_memory_facts(tx.clone());
    } else if target == UiMode::Desktop {
        spawn_load_desktop_state(tx.clone());
    } else if target == UiMode::Brief {
        spawn_load_daily_brief(tx.clone(), 14);
    } else if target == UiMode::Audit {
        app.audit_watch_task = Some(spawn_audit_watcher(tx.clone()));
        spawn_load_remote_audit(tx.clone());
    }
}

fn return_to_history(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    app.chat_origin = None;
    app.nav_back = Some(UiMode::Chat);
    app.source_focus = None;
    app.show_sources = false;
    app.sources_view = false;
    app.clear_query();
    app.mode = UiMode::History;
    app.history_selected = 0;
    app.history_preview_scroll = 0;
    spawn_load_chat_history(tx.clone());
}

fn reset_to_landing(
    app: &mut AppState,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
    clear_screen: bool,
) {
    app.cancel_ai();
    app.cancel_audit_watch();
    app.cancel_contacts_recent();
    app.cancel_search();
    app.cancel_preview();
    if clear_screen {
        app.cancel_screen();
        app.screen_context_text = None;
        app.screen_window_label = None;
    }
    app.chat_id = new_chat_session_id();
    app.turns.clear();
    app.memory.clear();
    app.source_focus = None;
    app.show_sources = false;
    app.sources_view = false;
    app.select_first_hit_on_results = false;
    app.confirm_send_draft_id = None;
    app.confirm_delete_chat_id = None;
    app.chat_origin = None;
    app.nav_back = None;
    app.history_from_landing = false;
    app.set_preview(PreviewContent::Empty);
    app.preview_key = None;
    app.preview_scroll = 0;
    app.chat_scroll = 0;
    app.chat_max_scroll = 0;
    app.chat_auto_scroll = true;
    app.mode = UiMode::Chat;
    app.scope = ScopeTab::All;
    app.recall_expanded = false;
    app.clear_query();
    spawn_load_chat_history(tx.clone());
}

pub(super) fn reset_to_landing_clean(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    let from_saved_chat =
        app.mode == UiMode::Chat && app.turns.iter().any(|t| !t.is_system_note);
    reset_to_landing(app, tx, true);
    if from_saved_chat {
        app.status_banner = Some("Cleared to home (chat saved in /history).".into());
    }
}

fn navigate_back(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    match app.mode {
        UiMode::Search
        | UiMode::History
        | UiMode::Audit
        | UiMode::Contacts
        | UiMode::Protocols
        | UiMode::Memory
        | UiMode::Desktop
        | UiMode::Brief => {
            leave_subview(app, tx);
        }
        UiMode::Chat => {
            if app.chat_origin == Some(UiMode::History) {
                return_to_history(app, tx);
            } else if !app.turns.is_empty() {
                reset_to_landing_clean(app, tx);
            }
        }
    }
}

fn toggle_mode(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    if app.mode == UiMode::Search {
        leave_subview(app, tx);
    } else {
        app.cancel_audit_watch();
        app.cancel_contacts_recent();
        app.nav_back = Some(app.mode);
        app.sources_view = false;
        app.select_first_hit_on_results = false;
        app.mode = UiMode::Search;
        app.sync_live_ask_row();
        trigger_search(app, tx);
    }
}


pub fn schedule_search(app: &mut AppState) {
    // Typing in Search turns the pinned Sources list back into a normal live search.
    app.sources_view = false;
    app.select_first_hit_on_results = false;
    app.cancel_search();
    app.search_gen += 1;
    if app.mode == UiMode::Chat && (app.query.trim().is_empty() || app.query.starts_with('/')) {
        app.search_dirty_at = None;
        app.recall_expanded = false;
        app.scope = ScopeTab::All;
        return;
    }
    app.search_dirty_at = Some(std::time::Instant::now());
}

pub fn trigger_search(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    if app.sources_view && app.mode == UiMode::Search && app.query.trim().is_empty() {
        return;
    }
    // Live Recall Peek on the Landing/Chat screen hides the scope tab bar, so never allow a
    // stale scope (e.g. from a prior `/mail` or `/apps` visit) to silently filter landing search.
    if app.mode == UiMode::Chat && !app.recall_expanded {
        app.scope = ScopeTab::All;
    }
    app.cancel_search();
    app.search_dirty_at = None;
    app.search_in_flight = true;
    app.mail_loading_more = false;
    app.mail_next_cursor = None;
    app.mail_has_more = false;
    app.search_gen += 1;
    app.search_task = Some(spawn_search(
        tx.clone(),
        app.search_gen,
        app.query.clone(),
        app.scope,
        app.mail_filter,
        app.mail_account_filter.clone(),
    ));
}


pub fn trigger_ai(
    app: &mut AppState,
    query: String,
    force_llm: bool,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    trigger_ai_opts(app, query, force_llm, false, false, tx);
}

pub fn trigger_ai_opts(
    app: &mut AppState,
    query: String,
    force_llm: bool,
    force_plan: bool,
    deep_plan: bool,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    app.cancel_search();
    app.search_dirty_at = None;
    if app.is_ai_streaming() {
        finalize_cancelled_streaming_turn(app);
    } else {
        app.cancel_ai();
    }
    app.clear_query();

    let memory = app.memory.clone();
    let gen = app.ai_gen;
    app.turns.push(ChatTurn::pending(gen, query.clone()));
    app.chat_auto_scroll = true;
    app.ai_task = Some(spawn_ai_turn(
        tx.clone(),
        gen,
        memory,
        omafind_core::agent::AgentTurnOptions {
            query,
            extra_context: app.screen_context_text.clone(),
            force_llm,
            force_plan,
            deep_plan,
            ..Default::default()
        },
    ));
}

pub fn maybe_load_selected_preview(app: &mut AppState, tx: &mpsc::UnboundedSender<WorkerEvent>) {
    load_selected_preview_inner(app, tx, false);
}

pub fn maybe_load_selected_preview_debounced(
    app: &mut AppState,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    load_selected_preview_inner(app, tx, true);
}

fn load_selected_preview_inner(
    app: &mut AppState,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
    debounce: bool,
) {
    if app.mode != UiMode::Search && !app.is_live_recall_open() {
        return;
    }
    let Some(item) = app.selected_item().cloned() else {
        app.cancel_preview();
        app.set_preview(PreviewContent::Empty);
        app.preview_key = None;
        app.preview_scroll = 0;
        return;
    };
    if matches!(item, ResultItem::AskAi { .. }) {
        app.cancel_preview();
        app.set_preview(PreviewContent::Empty);
        app.preview_key = None;
        app.preview_scroll = 0;
        return;
    }
    let key = item.key();
    if app.preview_key.as_deref() == Some(key.as_str()) {
        return;
    }
    if let ResultItem::App(m) = item {
        app.cancel_preview();
        app.preview_scroll = 0;
        app.preview_key = Some(key);
        app.set_preview(PreviewContent::App(m));
        return;
    }
    app.cancel_preview();
    app.preview_scroll = 0;
    app.preview_key = Some(key.clone());
    if let Some(cached) = app.preview_cache.get(&key).cloned() {
        app.set_preview(cached);
    }
    app.preview_task = Some(if debounce {
        spawn_preview_debounced(tx.clone(), item)
    } else {
        spawn_preview(tx.clone(), item)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TuiLaunchOptions;
    use crossterm::event::{KeyEvent, MouseEvent, MouseEventKind};

    #[tokio::test]
    async fn sources_drawer_keyboard_focus_opens_thread_inspector_and_releases_on_typing() {
        use omafind_core::sources::{SourceKind, SourceRef};
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());
        let mut turn = crate::state::ChatTurn::pending(1, "latest KIRAN email".into());
        turn.streaming = false;
        turn.answer = "Pending form per [M1].".into();
        turn.local_sources = vec![
            SourceRef {
                cite: "M1".into(),
                kind: SourceKind::Mail,
                title: "Ticket 380".into(),
                subtitle: "kiran papv3".into(),
                target: "thread-380".into(),
                line: None,
            },
            SourceRef {
                cite: "D1".into(),
                kind: SourceKind::Doc,
                title: "consent.pdf".into(),
                subtitle: "KIRAN/".into(),
                target: "/home/u/KIRAN/consent.pdf".into(),
                line: Some(3),
            },
        ];
        app.turns.push(turn);
        let ctrl_s = KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL);

        // Ctrl+S opens the drawer focused on the first source; ↓ / Esc navigate and release.
        handle_key_event(&mut app, ctrl_s, &tx);
        assert!(app.show_sources);
        assert_eq!(app.source_focus, Some((0, 0)));
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Down), &tx);
        assert_eq!(app.source_focus, Some((0, 1)));
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.source_focus, None);
        assert!(app.show_sources, "Esc releases focus but keeps the drawer open");

        // Enter on a mail source clears any stale input bar text and opens the split-pane inspector
        // listing this answer's sources; Tab leaves sources_view cleanly.
        app.set_query_text("stale query".into());
        handle_key_event(&mut app, ctrl_s, &tx);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Search);
        assert!(app.sources_view);
        assert!(app.query.is_empty());
        assert_eq!(app.items.len(), 2);
        assert!(matches!(app.selected_item(), Some(ResultItem::Message(m)) if m.thread_id == "thread-380"));
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert_eq!(app.source_focus, Some((0, 0)), "focus survives the round-trip");

        // Tab inside sources_view switches scope cleanly and clears sources_view.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert!(app.sources_view);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert!(!app.sources_view);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);

        // Typing any other character releases focus and goes into the input box.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Char('x')), &tx);
        assert_eq!(app.source_focus, None);
        assert_eq!(app.query, "x");

        // Ctrl+S on an open, focused drawer closes it.
        app.clear_query();
        handle_key_event(&mut app, ctrl_s, &tx);
        handle_key_event(&mut app, ctrl_s, &tx);
        assert!(!app.show_sources);
        assert_eq!(app.source_focus, None);
    }

    /// Live check against a running `omafind-d` (skipped when the daemon socket is absent):
    /// legacy, link-less email sources from older chats re-link to their exact threads.
    #[tokio::test]
    async fn legacy_mail_sources_relink_to_exact_threads_via_daemon() {
        use omafind_core::sources::SourceRef;
        if !omafind_core::paths::socket_path().exists() {
            return;
        }
        let legacy: Vec<SourceRef> = serde_json::from_str(
            r#"["[M1 · MAIL] RE : [Ticket No:380] Re: SPS1861314 Keytruda InJ PAP Order Details — kiran papv3 <kiranpapv3@medybizpharma.com>",
                "[M3 · MAIL] icf — kiran papv3 <kiranpapv3@medybizpharma.com>"]"#,
        )
        .unwrap();
        assert!(legacy.iter().all(|s| !s.is_actionable()));
        let (tx, mut rx) = mpsc::unbounded_channel();
        crate::worker::spawn_resolve_sources(tx, "test-chat".into(), 0, 0, legacy)
            .await
            .unwrap();
        let Some(WorkerEvent::SourcesResolved { resolved, .. }) = rx.recv().await else {
            panic!("expected SourcesResolved");
        };
        if resolved.is_empty() {
            return; // Daemon index without these messages (e.g. CI).
        }
        assert_eq!(resolved.len(), 2, "both legacy emails re-link: {resolved:?}");
        assert!(resolved.iter().all(|(_, tid)| !tid.is_empty()));
    }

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
                    tool_steps: Vec::new(),
                    plan: None,
                    local_images: Vec::new(),
                }],
                memory: None,
                search_blob_lower: String::new(),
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
                    tool_steps: Vec::new(),
                    plan: None,
                    local_images: Vec::new(),
                }],
                memory: Some(mem),
                search_blob_lower: String::new(),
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

    #[tokio::test]
    async fn ctrl_j_k_and_ctrl_u_in_search_and_recall_preserve_query() {
        use crate::state::ResultItem;
        use omafind_core::db::DocumentHit;

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());
        app.mode = UiMode::Search;
        app.query = "lattice".into();
        app.cursor_pos = app.query.len();
        app.items = vec![
            ResultItem::AskAi {
                query: "lattice".into(),
            },
            ResultItem::Document(DocumentHit {
                path: "/tmp/lattice.md".into(),
                title: "Lattice".into(),
                source_type: "markdown".into(),
                sensitivity: "workspace".into(),
                start_line: 1,
                end_line: 10,
                snippet: "Declarative lattice".into(),
                score: 1.0,
            }),
        ];
        app.preview_max_scroll = 50;
        app.preview_scroll = 25;

        // Ctrl+J moves selection down to 1, Ctrl+K moves selection back up to 0 without erasing query!
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.selected, 1);
        app.preview_max_scroll = 50;
        app.preview_scroll = 25;

        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.query, "lattice", "Ctrl+U must scroll preview, not wipe query");
        assert_eq!(app.preview_scroll, 15);

        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.selected, 0);
        assert_eq!(app.query, "lattice", "Ctrl+K must move selection up, not kill line");
    }

    #[tokio::test]
    async fn history_mode_ctrl_d_scrolls_preview_and_ctrl_x_confirms_delete() {
        use crate::state::{PersistedChatThread, PersistedChatTurn};

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());
        app.mode = UiMode::History;
        app.history_loaded = true;
        app.history_preview_max_scroll = 50;
        app.history_threads = vec![PersistedChatThread {
            id: "chat-keep".into(),
            title: "Keep me on Ctrl+D".into(),
            updated_at: 1_700_000_003_000,
            turns: vec![PersistedChatTurn {
                query: "hello".into(),
                answer: "world".into(),
                route_label: "local".into(),
                model_label: "qwen2.5:3b".into(),
                elapsed_ms: Some(100),
                local_sources: Vec::new(),
                web_sources: Vec::new(),
                tool_steps: Vec::new(),
                plan: None,
                local_images: Vec::new(),
            }],
            memory: None,
            search_blob_lower: String::new(),
        }];

        // Ctrl+D scrolls history preview down by 10 lines and NEVER deletes the thread!
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.history_threads.len(), 1);
        assert_eq!(app.history_preview_scroll, 10);

        // First Ctrl+X arms confirmation without deleting yet
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('x'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(
            app.confirm_delete_chat_id.as_deref(),
            Some("chat-keep")
        );
        assert_eq!(app.history_threads.len(), 1);
    }

    #[tokio::test]
    async fn audit_command_filters_cycles_status_and_copies_trace() {
        use omafind_core::db::RemoteAuditRecord;

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "/audit".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Audit);
        app.cancel_audit_watch(); // avoid hanging background task in unit test

        app.audit_loaded = true;
        app.audit_entries = vec![
            RemoteAuditRecord {
                id: "aud-1".into(),
                wa_message_id: "wa-1".into(),
                verb: "/ask".into(),
                command_text: "/ask latest KIRAN email".into(),
                status: "completed".into(),
                challenge_code: None,
                confirm_msg_id: None,
                job_id: None,
                conversation_id: None,
                trace_steps: vec!["search_local: 3 msg · 0 doc (14ms)".into()],
                response_text: "Latest email from KIRAN arrived Dec 9.".into(),
                created_at: 1_700_000_100,
                updated_at: 1_700_000_102,
                elapsed_ms: Some(1840),
            },
            RemoteAuditRecord {
                id: "aud-2".into(),
                wa_message_id: "wa-2".into(),
                verb: "/sh".into(),
                command_text: "/sh systemctl --user status omafind-d".into(),
                status: "awaiting_confirm".into(),
                challenge_code: Some("9K2P".into()),
                confirm_msg_id: None,
                job_id: None,
                conversation_id: None,
                trace_steps: vec!["Awaiting 2-step confirmation (/ok 9K2P)".into()],
                response_text: "Confirm /sh with /ok 9K2P".into(),
                created_at: 1_700_000_200,
                updated_at: 1_700_000_200,
                elapsed_ms: None,
            },
        ];
        assert_eq!(app.filtered_audit_entries().len(), 2);

        // Tab twice: All (0) -> running (1) -> awaiting_confirm (2)
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert_eq!(app.audit_status_filter(), Some("running"));
        assert_eq!(app.filtered_audit_entries().len(), 0);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert_eq!(app.audit_status_filter(), Some("awaiting_confirm"));
        assert_eq!(app.filtered_audit_entries().len(), 1);
        assert_eq!(app.selected_audit_entry().unwrap().id, "aud-2");

        // Ctrl+Y copyable context text includes trigger, gate code, trace, and response
        let (copied, lbl) = app.copyable_context_text(None).expect("audit copy text");
        assert_eq!(lbl, "audit entry");
        assert!(copied.contains("/ok 9K2P"));
        assert!(copied.contains("systemctl --user status omafind-d"));

        // Esc resets status filter first, then returns to Chat
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.audit_status_filter(), None);
        assert_eq!(app.mode, UiMode::Audit);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
    }

    #[tokio::test]
    async fn unified_navigation_stack_clear_ctrl_l_and_history_backtrack() {
        use crate::state::{PersistedChatThread, PersistedChatTurn};

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        // Empty Tab on Landing stays in Chat (never surprises into Search).
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert!(app.turns.is_empty());

        // Open /history from Landing -> Enter into chat -> Esc returns to History -> Esc returns to Landing.
        for ch in "/history".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::History);
        assert!(app.history_from_landing);

        app.history_loaded = true;
        app.history_threads = vec![PersistedChatThread {
            id: "chat-h1".into(),
            title: "KIRAN status".into(),
            updated_at: 1_700_000_001_000,
            turns: vec![PersistedChatTurn {
                query: "latest kiran".into(),
                answer: "Pending ICF".into(),
                route_label: "local".into(),
                model_label: "qwen3.5:2b".into(),
                elapsed_ms: Some(120),
                local_sources: Vec::new(),
                web_sources: Vec::new(),
                tool_steps: Vec::new(),
                plan: None,
                local_images: Vec::new(),
            }],
            memory: None,
            search_blob_lower: String::new(),
        }];

        // Ctrl+F from History opens Search, and Esc returns back to History (not Chat!).
        handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL), &tx);
        assert_eq!(app.mode, UiMode::Search);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::History);

        // Resume chat from History -> chat_origin = History.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert_eq!(app.chat_origin, Some(UiMode::History));
        assert_eq!(app.turns.len(), 1);

        // Esc in a History-resumed chat returns to History; next Esc returns cleanly to Landing.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::History);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert!(app.turns.is_empty(), "backtracking all the way returns cleanly to Landing");

        // Direct active chat: Esc stays safely in chat; /clear or Ctrl+L resets to Landing; Esc on Landing quits.
        app.turns.push(ChatTurn::system_note("hi", "hello"));
        let orig_id = app.chat_id.clone();
        let esc_act = handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert!(matches!(esc_act, AppAction::None));
        assert_eq!(app.turns.len(), 1);
        assert!(app.status_banner.as_deref().unwrap_or("").contains("/clear"));

        handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert!(app.turns.is_empty());
        assert_ne!(app.chat_id, orig_id);
        assert!(
            app.status_banner.is_none(),
            "system-note only clear should not claim chat saved in /history"
        );

        // Clearing from a non-chat sub-view (e.g. Search) never shows the chat-saved banner.
        app.mode = UiMode::Search;
        handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert!(app.status_banner.is_none());

        // Clearing an actual conversation DOES show `(chat saved in /history).`.
        let mut real_turn = ChatTurn::system_note("test question", "test answer");
        real_turn.is_system_note = false;
        app.turns.push(real_turn);
        handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert!(app.turns.is_empty());
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Cleared to home (chat saved in /history).")
        );
        app.status_banner = None;
        let quit_act = handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert!(matches!(quit_act, AppAction::Quit));
    }

    #[tokio::test]
    async fn contacts_split_pane_filters_cycles_and_opens_messages() {
        use omafind_core::db::ContactSummary;

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "/contacts priya".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Contacts);
        assert_eq!(app.query, "priya");

        app.contacts_loaded = true;
        app.contacts_list = vec![
            ContactSummary {
                display_name: "Priya Sharma".into(),
                channels: vec!["email".into(), "whatsapp".into()],
                emails: vec!["priya@studio.example".into()],
                handles: vec!["Priya".into()],
                raw_senders: vec!["Priya Sharma <priya@studio.example>".into()],
                aliases: vec!["design".into()],
                message_count: 18,
                last_seen: 2_000_000,
                match_score: 3.0,
            },
            ContactSummary {
                display_name: "Acme Updates".into(),
                channels: vec!["email".into()],
                emails: vec!["no-reply@acme.example".into()],
                handles: vec![],
                raw_senders: vec!["Acme Updates <no-reply@acme.example>".into()],
                aliases: vec![],
                message_count: 42,
                last_seen: 1_900_000,
                match_score: 1.0,
            },
        ];

        assert_eq!(app.filtered_contacts().len(), 1);
        assert_eq!(app.selected_contact().unwrap().display_name, "Priya Sharma");

        // Esc clears filter text first, keeping us inside Contacts.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Contacts);
        assert_eq!(app.query, "");
        assert_eq!(app.filtered_contacts().len(), 2);

        // Tab -> "People" excludes automated no-reply senders.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert_eq!(app.contacts_filter_label(), "People");
        assert_eq!(app.filtered_contacts().len(), 1);
        assert_eq!(app.filtered_contacts()[0].display_name, "Priya Sharma");

        // Copyable context returns formatted contact details.
        let (copied, kind) = app.copyable_context_text(None).unwrap();
        assert_eq!(kind, "contact");
        assert!(copied.contains("priya@studio.example"));

        // Enter opens Search scoped for that contact's messages, and Alt+Left / double-Esc steps back to Contacts.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Search);
        assert_eq!(app.query, "priya@studio.example");
        assert_eq!(app.nav_back, Some(UiMode::Contacts));

        handle_key_event(&mut app, KeyEvent::new(KeyCode::Left, KeyModifiers::ALT), &tx);
        assert_eq!(app.mode, UiMode::Contacts);
        // First Esc clears non-default People filter tab -> All; second Esc returns to Chat.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.contacts_filter_idx, 0);
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
    }

    #[tokio::test]
    async fn protocols_split_pane_opens_editor_and_supports_slash_edit() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        for ch in "/protocols".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Protocols);

        let raw_toml = r#"
name = "sunshine"
description = "Archive media and prepare KIRAN email draft"
triggers = ["sunshine"]

[[steps]]
id = "save"
op = "save_media"
label = "Save batch"
dest = "~/Documents/KIRAN/{{date:%Y-%m-%d}}/"
"#;
        let mut spec = omafind_core::protocols::validate_protocol_toml(raw_toml).unwrap();
        spec.file_path = "/tmp/sunshine.toml".into();
        app.protocols_loaded = true;
        app.protocols_list = vec![spec];
        app.protocols_raw_tomls
            .insert("/tmp/sunshine.toml".into(), raw_toml.into());

        let (copied, kind) = app.copyable_context_text(None).unwrap();
        assert_eq!(kind, "protocol TOML");
        assert!(copied.contains("sunshine"));

        // Ctrl+E hands off the selected TOML file path to `$EDITOR`.
        let act = handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('e'), KeyModifiers::CONTROL),
            &tx,
        );
        match act {
            AppAction::EditProtocolInEditor { name, path } => {
                assert_eq!(name, "sunshine");
                assert_eq!(path, std::path::PathBuf::from("/tmp/sunshine.toml"));
            }
            other => panic!("Expected EditProtocolInEditor, got {other:?}"),
        }

        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
    }

    #[tokio::test]
    async fn apps_launcher_supports_alt_enter_live_recall_tab_picker_and_slash_apps() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut app = AppState::new(TuiLaunchOptions::default());

        let discord = omafind_core::apps::DesktopApp {
            id: "Discord".into(),
            name: "Discord".into(),
            generic_name: "Chat".into(),
            comment: "Voice and text chat".into(),
            exec: "omarchy-launch-webapp https://discord.com/channels/@me".into(),
            categories: vec!["Network".into()],
            keywords: vec!["chat".into()],
            terminal: false,
            is_webapp: true,
            path: "/home/tester/.local/share/applications/Discord.desktop".into(),
        };
        let app_hit = omafind_core::apps::AppMatch {
            app: discord.clone(),
            score: 120.0,
            launch_count: 3,
            last_launched: 1_800_000_000,
        };

        // 1. Typing "discord" on home keeps Live Recall non-intrusive: Alt+Enter launches immediately.
        app.set_query_text("discord".into());
        app.set_items(vec![
            ResultItem::AskAi {
                query: "discord".into(),
            },
            ResultItem::App(app_hit.clone()),
        ]);
        let act = handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT),
            &tx,
        );
        match act {
            AppAction::LaunchApp(a) => assert_eq!(a.id, "Discord"),
            other => panic!("Expected Alt+Enter to launch Discord, got {other:?}"),
        }

        // 2. Tab expands Live Recall selecting row 1 (Discord) and renders PreviewContent::App synchronously; Enter launches it.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Tab), &tx);
        assert!(app.is_live_recall_open());
        assert_eq!(app.selected, 1);
        assert!(matches!(app.preview, PreviewContent::App(ref m) if m.app.id == "Discord"));
        let act2 = handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        match act2 {
            AppAction::LaunchApp(a) => assert_eq!(a.id, "Discord"),
            other => panic!("Expected Tab -> Enter to launch Discord, got {other:?}"),
        }

        // 3. Plain Enter on empty/collapsed Live Recall peek STILL asks AI (never hijacks chat).
        app.recall_expanded = false;
        app.selected = 0;
        let act3 = handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert!(matches!(act3, AppAction::None));
        assert_eq!(app.turns.len(), 1);
        assert_eq!(app.turns[0].query, "discord");

        // 4. `/apps` opens Search mode scoped to Apps with no AskAi row and launches selected app on Enter.
        app.clear_query();
        for ch in "/apps".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Search);
        assert_eq!(app.scope, ScopeTab::Apps);
        app.set_items(vec![ResultItem::App(app_hit)]);
        let act4 = handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        match act4 {
            AppAction::LaunchApp(a) => assert_eq!(a.id, "Discord"),
            other => panic!("Expected /apps Enter to launch Discord, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn leaving_scoped_subview_resets_landing_live_recall_scope_to_all() {
        let mut app = AppState::new(TuiLaunchOptions::default());
        let (tx, _rx) = mpsc::unbounded_channel();

        // Enter `/mail` (sets ScopeTab::Mail), then press Esc back to Landing (`UiMode::Chat`).
        for ch in "/mail".chars() {
            handle_key_event(&mut app, KeyEvent::from(KeyCode::Char(ch)), &tx);
        }
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Enter), &tx);
        assert_eq!(app.mode, UiMode::Search);
        assert_eq!(app.scope, ScopeTab::Mail);

        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert_eq!(app.mode, UiMode::Chat);
        assert_eq!(
            app.scope,
            ScopeTab::All,
            "Returning from /mail to Landing must reset scope back to All so Live Recall searches docs/messages/apps"
        );

        // Even if scope were mutated while collapsed in Chat, trigger_search must enforce All.
        app.scope = ScopeTab::Mail;
        app.set_query_text("lattice_architecture_paper".into());
        trigger_search(&mut app, &tx);
        assert_eq!(app.scope, ScopeTab::All);
    }

    #[tokio::test]
    async fn inline_chat_draft_supports_two_step_ctrl_s_and_alt_s_without_sources_conflict() {
        let mut app = AppState::new(TuiLaunchOptions::default());
        let (tx, _rx) = mpsc::unbounded_channel();

        let draft = omafind_core::db::DraftRecord {
            draft_id: "dr_test_self".into(),
            connector: "whatsapp".into(),
            to: vec!["917022252128@s.whatsapp.net".into()],
            cc: Vec::new(),
            subject: "Me (Self)".into(),
            body: "https://example.com/article".into(),
            attachments: Vec::new(),
            reply_to_message_id: None,
            status: "pending".into(),
            sent_message_id: None,
            created_at: 100,
            expires_at: 1000,
        };
        let mut turn = crate::state::ChatTurn::pending(1, "save url to self".into());
        turn.streaming = false;
        turn.answer = "Prepared a WhatsApp note.".into();
        turn.created_draft = Some(draft);
        app.turns.push(turn);

        // 1. With 0 sources, Ctrl+S arms 2-step draft send instead of failing with "No sources".
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &tx,
        );
        assert_eq!(app.confirm_send_draft_id.as_deref(), Some("dr_test_self"));
        assert!(!app.show_sources);

        // Esc cancels confirmation cleanly.
        handle_key_event(&mut app, KeyEvent::from(KeyCode::Esc), &tx);
        assert!(app.confirm_send_draft_id.is_none());

        // 2. When sources exist on the turn, Ctrl+S still toggles Sources while Alt+S arms draft send.
        app.turns[0].web_sources.push(omafind_core::ai::WebSource {
            title: "Example".into(),
            url: "https://example.com".into(),
            content: "body".into(),
            score: 0.9,
        });
        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &tx,
        );
        assert!(app.show_sources);
        assert!(app.confirm_send_draft_id.is_none());

        handle_key_event(
            &mut app,
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::ALT),
            &tx,
        );
        assert_eq!(app.confirm_send_draft_id.as_deref(), Some("dr_test_self"));
    }
}
