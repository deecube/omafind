//! Mouse drag/double-click text selection, pane-clamped copy helpers, and scroll handling.

use super::slash::open_search_scope;
use super::subviews::maybe_load_selected_contact_messages;
use super::{
    maybe_load_selected_preview_debounced, maybe_prefetch_more_mail, record_selected_mail_opened,
    trigger_search,
};
use crate::clipboard::{copy_to_clipboard, expand_word_selection, extract_selected_text};
use crate::state::{
    AppState, LandingJumpAction, LayoutRegions, MailFilterTab, ScopeTab, TextSelection, UiMode,
};
use crate::worker::{spawn_mail_digest, WorkerEvent};
use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const DOUBLE_CLICK_MS: u64 = 400;

pub(super) fn copy_text_with_banner(app: &mut AppState, text: &str, label: &str) {
    match copy_to_clipboard(text) {
        Ok(chars) => {
            let line_count = text.lines().count();
            app.status_banner = Some(if line_count > 1 {
                format!("Copied {label} ({line_count} lines · {chars} chars)")
            } else {
                format!("Copied {label} ({chars} chars)")
            });
        }
        Err(err) => {
            app.status_banner = Some(format!("Copy failed: {err}"));
        }
    }
}

pub(super) fn copy_current_context(app: &mut AppState, mode_arg: Option<&str>) {
    match app.copyable_context_text(mode_arg) {
        Some((text, label)) => copy_text_with_banner(app, &text, label),
        None => {
            app.status_banner = Some("Nothing to copy in current view.".into());
        }
    }
}

pub fn handle_mouse_event(
    app: &mut AppState,
    mouse: MouseEvent,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    if app.show_observability {
        return;
    }
    match mouse.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            let bounds = app.last_layout.pane_for_point(
                mouse.column,
                mouse.row,
                app.show_observability,
            );
            let now = Instant::now();
            let is_double_click = app.last_click.is_some_and(|(at, lc, lr)| {
                now.duration_since(at) <= Duration::from_millis(DOUBLE_CLICK_MS)
                    && lr == mouse.row
                    && lc.abs_diff(mouse.column) <= 1
            });
            if is_double_click {
                app.last_click = None;
                if let Some((a, b)) = expand_word_selection(
                    &app.last_frame_snapshot,
                    mouse.column,
                    mouse.row,
                    bounds,
                ) {
                    app.selection = Some(TextSelection {
                        anchor: a,
                        cursor: b,
                        bounds,
                        dragging: false,
                        has_span: true,
                    });
                    let text = extract_selected_text(&app.last_frame_snapshot, a, b, bounds);
                    if !text.trim().is_empty() {
                        copy_text_with_banner(app, &text, "selection");
                    }
                    return;
                }
            }
            app.last_click = Some((now, mouse.column, mouse.row));
            app.selection = Some(TextSelection {
                anchor: (mouse.column, mouse.row),
                cursor: (mouse.column, mouse.row),
                bounds,
                dragging: true,
                has_span: false,
            });
            return;
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            if let Some(ref mut sel) = app.selection {
                if sel.dragging {
                    sel.cursor = (mouse.column, mouse.row);
                    if sel.cursor != sel.anchor {
                        sel.has_span = true;
                    }
                }
            }
            return;
        }
        MouseEventKind::Up(MouseButton::Left) => {
            if let Some(mut sel) = app.selection {
                if sel.dragging {
                    sel.dragging = false;
                    sel.cursor = (mouse.column, mouse.row);
                    if sel.has_span || sel.cursor != sel.anchor {
                        sel.has_span = true;
                        app.selection = Some(sel);
                        let text = extract_selected_text(
                            &app.last_frame_snapshot,
                            sel.anchor,
                            sel.cursor,
                            sel.bounds,
                        );
                        if !text.trim().is_empty() {
                            copy_text_with_banner(app, &text, "selection");
                        }
                    } else {
                        app.selection = None;
                        if app.mode == UiMode::Search && app.scope == ScopeTab::Mail {
                            if let Some(&(_, _, _, tab)) =
                                app.mail_filter_hitboxes.iter().find(|&&(r, x0, x1, _)| {
                                    mouse.row == r && mouse.column >= x0 && mouse.column < x1
                                })
                            {
                                app.sources_view = false;
                                app.confirm_prune_promo = false;
                                app.mail_filter = tab;
                                trigger_search(app, tx);
                                return;
                            }
                        }
                        if app.mode == UiMode::Chat && !app.show_observability {
                            if app.turns.is_empty() {
                                if let Some(&(_, action)) =
                                    app.landing_hitboxes.iter().find(|&&(r, _)| r == mouse.row)
                                {
                                    match action {
                                        LandingJumpAction::Digest => {
                                            app.status_banner =
                                                Some("Generating 14d cross-channel digest…".into());
                                            spawn_mail_digest(tx.clone(), 14);
                                        }
                                        LandingJumpAction::MailAwaitReply => {
                                            app.mail_filter = MailFilterTab::AwaitReply;
                                            open_search_scope(app, ScopeTab::Mail, String::new(), tx);
                                        }
                                        LandingJumpAction::MailReceipts => {
                                            app.mail_filter = MailFilterTab::Receipts;
                                            open_search_scope(app, ScopeTab::Mail, String::new(), tx);
                                        }
                                        LandingJumpAction::Drafts => {
                                            open_search_scope(app, ScopeTab::Drafts, String::new(), tx);
                                        }
                                        LandingJumpAction::QuickCopy(idx) => {
                                            if let Some(qa) = app
                                                .status
                                                .attention_digest
                                                .as_ref()
                                                .and_then(|d| d.quick_actions.get(idx))
                                                .cloned()
                                            {
                                                copy_text_with_banner(
                                                    app,
                                                    &qa.value,
                                                    &format!("{} {}", qa.kind.badge(), qa.value),
                                                );
                                            }
                                        }
                                        LandingJumpAction::QuickOpen(idx) => {
                                            if let Some(qa) = app
                                                .status
                                                .attention_digest
                                                .as_ref()
                                                .and_then(|d| d.quick_actions.get(idx))
                                                .cloned()
                                            {
                                                app.status_banner = Some(
                                                    match crate::sources_nav::open_external(
                                                        &qa.value, true,
                                                    ) {
                                                        Ok(()) => format!(
                                                            "Opened {}: {}",
                                                            qa.kind.badge(),
                                                            qa.label
                                                        ),
                                                        Err(e) => format!("Link blocked: {e}"),
                                                    },
                                                );
                                            }
                                        }
                                    }
                                    return;
                                }
                            }
                            crate::sources_nav::click(app, mouse.row, tx);
                        }
                    }
                }
            }
            return;
        }
        _ => {}
    }

    if app.show_observability {
        return;
    }

    let delta: i8 = match mouse.kind {
        MouseEventKind::ScrollUp => -1,
        MouseEventKind::ScrollDown => 1,
        _ => return,
    };
    app.clear_selection();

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
                    maybe_load_selected_preview_debounced(app, tx);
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
                record_selected_mail_opened(app);
                maybe_prefetch_more_mail(app, tx);
                maybe_load_selected_preview_debounced(app, tx);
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
        UiMode::Audit => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_audit_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_audit_preview_up(3);
            } else {
                app.scroll_audit_preview_down(3);
            }
        }
        UiMode::Contacts => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_contacts_selection(delta as isize);
                maybe_load_selected_contact_messages(app, tx);
            } else if delta < 0 {
                app.scroll_contacts_preview_up(3);
            } else {
                app.scroll_contacts_preview_down(3);
            }
        }
        UiMode::Protocols => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_protocols_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_protocols_preview_up(3);
            } else {
                app.scroll_protocols_preview_down(3);
            }
        }
        UiMode::Memory => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_memory_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_memory_preview_up(3);
            } else {
                app.scroll_memory_preview_down(3);
            }
        }
        UiMode::Desktop => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_desktop_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_desktop_preview_up(3);
            } else {
                app.scroll_desktop_preview_down(3);
            }
        }
        UiMode::Brief => {
            if LayoutRegions::contains(app.last_layout.search_list, mouse.column, mouse.row) {
                app.move_brief_selection(delta as isize);
            } else if delta < 0 {
                app.scroll_brief_preview_up(3);
            } else {
                app.scroll_brief_preview_down(3);
            }
        }
    }
}
