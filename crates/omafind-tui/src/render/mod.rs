//! Polished Claude Code / `agy`-style `ratatui` renderer with live Omarchy true-color
//! palette (`ThemePalette`), open-sided hairline chrome, auto-expanding Live Recall Drawer,
//! and structured inline Email Draft Cards.

mod chat;
mod chrome;
mod helpers;
mod landing;
mod markdown;
mod modals;
mod split_search;
mod split_views;
#[cfg(test)]
mod tests;

use self::chat::draw_chat_transcript;
use self::chrome::{draw_footer, draw_prompt_bar, draw_slash_drawer, draw_top_bar};
use self::helpers::draw_inset_hairline;
use self::modals::draw_observability_modal;
use self::split_search::{draw_live_recall_drawer, draw_live_recall_peek, draw_main_split};
use self::split_views::{
    draw_audit_split, draw_brief_split, draw_contacts_split, draw_desktop_split,
    draw_history_split, draw_memory_split, draw_protocols_split,
};
use crate::clipboard::{is_cell_selected, ScreenSnapshot};
use crate::state::{AppState, LayoutRegions, ResultItem, UiMode};
use crate::theme::ThemePalette;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::Block;
use ratatui::Frame;

pub fn draw_ui(frame: &mut Frame<'_>, app: &mut AppState) {
    let area = frame.area();
    // Paint the entire canvas with the active Omarchy background so dark/light live theme swaps
    // and non-matching terminal defaults render with zero surface seams.
    frame.render_widget(
        Block::default().style(Style::default().bg(app.theme.bg).fg(app.theme.fg)),
        area,
    );
    app.last_layout = LayoutRegions {
        full_screen: area,
        ..LayoutRegions::default()
    };
    match app.mode {
        UiMode::Chat => draw_chat_layout(frame, app, area),
        UiMode::Search => draw_search_layout(frame, app, area),
        UiMode::History => draw_history_layout(frame, app, area),
        UiMode::Audit => draw_audit_layout(frame, app, area),
        UiMode::Contacts => draw_contacts_layout(frame, app, area),
        UiMode::Protocols => draw_protocols_layout(frame, app, area),
        UiMode::Memory => draw_memory_layout(frame, app, area),
        UiMode::Desktop => draw_desktop_layout(frame, app, area),
        UiMode::Brief => draw_brief_layout(frame, app, area),
    }

    if app.show_observability {
        draw_observability_modal(frame, app, area);
    }

    // Snapshot clean frame characters BEFORE applying selection highlight so drag/double-click
    // copy always extracts exact unstyled text from any split pane, chat turn, or modal.
    app.last_frame_snapshot = ScreenSnapshot::from_buffer(frame.buffer_mut());
    if let Some(sel) = app.selection.filter(|s| s.has_span) {
        apply_selection_highlight(frame.buffer_mut(), sel, &app.theme);
    }
}

fn apply_selection_highlight(
    buf: &mut ratatui::buffer::Buffer,
    sel: crate::state::TextSelection,
    t: &ThemePalette,
) {
    let max_x = sel
        .bounds
        .x
        .saturating_add(sel.bounds.width)
        .min(buf.area.x.saturating_add(buf.area.width));
    let max_y = sel
        .bounds
        .y
        .saturating_add(sel.bounds.height)
        .min(buf.area.y.saturating_add(buf.area.height));
    for y in sel.bounds.y..max_y {
        for x in sel.bounds.x..max_x {
            if is_cell_selected(x, y, sel.anchor, sel.cursor, sel.bounds) {
                let cell = &mut buf[(x, y)];
                cell.set_bg(t.accent);
                cell.set_fg(t.accent_fg);
            }
        }
    }
}

fn draw_chat_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let slash_matches = app.matching_slash_commands();
    let slash_height = if !slash_matches.is_empty() {
        (slash_matches.len().min(8) + 2) as u16
    } else {
        0
    };

    let recall_open = slash_height == 0 && app.is_live_recall_open();
    let recall_peek = slash_height == 0 && !recall_open && app.is_live_recall_peek();
    let recall_height = if recall_open {
        let has_preview = app
            .selected_item()
            .is_some_and(|it| !matches!(it, ResultItem::AskAi { .. }));
        if has_preview {
            (area.height / 2).clamp(12, 20)
        } else {
            let row_count = app.items.len().clamp(3, 9) as u16;
            (row_count + 2).min(area.height.saturating_sub(10).max(5))
        }
    } else if recall_peek {
        1
    } else {
        0
    };

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),                            // Top breathing space
            Constraint::Length(1),                            // Clean header bar
            Constraint::Length(1),                            // Subtle inset hairline
            Constraint::Min(5),                               // Padded transcript / welcome
            Constraint::Length(slash_height + recall_height), // Slash menu OR Live Recall Peek / Drawer
            Constraint::Length(3),                            // Recessed 3-row prompt card
            Constraint::Length(1),                            // Breathing space above command hints
            Constraint::Length(1),                            // Minimal footer command hints
            Constraint::Length(1),                            // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    app.last_layout.transcript = outer[3];
    draw_chat_transcript(frame, app, outer[3]);
    if slash_height > 0 {
        draw_slash_drawer(frame, app, &slash_matches, outer[4]);
    } else if recall_open {
        draw_live_recall_drawer(frame, app, outer[4]);
    } else if recall_peek {
        draw_live_recall_peek(frame, app, outer[4]);
    }
    app.last_layout.prompt = outer[5];
    draw_prompt_bar(frame, app, outer[5]);
    draw_footer(frame, app, outer[7]);
}

/// Shared layout skeleton for all split-pane views (`Search`, `History`, `Audit`, `Contacts`, `Protocols`)
/// with uniform breathing gaps above the split panes and above the footer command hints.
fn draw_split_mode_layout<F>(frame: &mut Frame<'_>, app: &mut AppState, area: Rect, draw_split: F)
where
    F: FnOnce(&mut Frame<'_>, &mut AppState, Rect),
{
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top breathing space
            Constraint::Length(1), // Top header & scope bar
            Constraint::Length(1), // Inset hairline
            Constraint::Length(1), // Slim 1-row filter bar
            Constraint::Length(1), // Breathing space above split panes
            Constraint::Min(6),    // Split results / list | preview
            Constraint::Length(1), // Breathing space above command hints
            Constraint::Length(1), // Footer command hints
            Constraint::Length(1), // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    app.last_layout.prompt = outer[3];
    draw_prompt_bar(frame, app, outer[3]);
    draw_split(frame, app, outer[5]);
    draw_footer(frame, app, outer[7]);
}

fn draw_search_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_main_split);
}

fn draw_history_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_history_split);
}

fn draw_audit_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_audit_split);
}

fn draw_contacts_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_contacts_split);
}

fn draw_protocols_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_protocols_split);
}

fn draw_memory_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_memory_split);
}

fn draw_desktop_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_desktop_split);
}

fn draw_brief_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    draw_split_mode_layout(frame, app, area, draw_brief_split);
}
