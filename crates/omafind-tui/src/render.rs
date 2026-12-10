//! Polished Claude Code / `agy`-style `ratatui` renderer with live Omarchy true-color
//! palette (`ThemePalette`), open-sided hairline chrome, auto-expanding Live Recall Drawer,
//! and structured inline Email Draft Cards.

use crate::state::{
    AppState, ChatTurn, LayoutRegions, PreviewContent, ResultItem, ScopeTab, UiMode,
};
use crate::theme::ThemePalette;
use omafind_core::util::format_unix_local;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Padding, Paragraph, Wrap,
};
use ratatui::Frame;

pub fn draw_ui(frame: &mut Frame<'_>, app: &mut AppState) {
    let area = frame.area();
    app.last_layout = LayoutRegions::default();
    match app.mode {
        UiMode::Chat => draw_chat_layout(frame, app, area),
        UiMode::Search => draw_search_layout(frame, app, area),
        UiMode::History => draw_history_layout(frame, app, area),
    }

    if app.show_observability {
        draw_observability_modal(frame, app, area);
    }
}

fn draw_chat_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let slash_matches = app.matching_slash_commands();
    let slash_height = if !slash_matches.is_empty() {
        (slash_matches.len().min(7) + 2) as u16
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
            Constraint::Length(3),                            // Sculpted prompt bar
            Constraint::Length(1),                            // Minimal footer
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
    draw_prompt_bar(frame, app, outer[5]);
    draw_footer(frame, app, outer[6]);
}

fn draw_search_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top breathing space
            Constraint::Length(1), // Top scope & status bar
            Constraint::Length(1), // Inset hairline
            Constraint::Length(3), // Open-sided search bar
            Constraint::Min(6),    // Clean split results | preview
            Constraint::Length(1), // Footer
            Constraint::Length(1), // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    draw_prompt_bar(frame, app, outer[3]);
    draw_main_split(frame, app, outer[4]);
    draw_footer(frame, app, outer[5]);
}

fn draw_history_layout(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Top breathing space
            Constraint::Length(1), // Top header bar
            Constraint::Length(1), // Inset hairline
            Constraint::Length(3), // Filter bar
            Constraint::Min(6),    // Split: sessions list | live chat preview
            Constraint::Length(1), // Footer
            Constraint::Length(1), // Bottom breathing space
        ])
        .split(area);

    draw_top_bar(frame, app, outer[1]);
    draw_inset_hairline(frame, outer[2], app.theme.border_muted, 3);
    draw_prompt_bar(frame, app, outer[3]);
    draw_history_split(frame, app, outer[4]);
    draw_footer(frame, app, outer[5]);
}

fn draw_inset_hairline(
    frame: &mut Frame<'_>,
    area: Rect,
    color: ratatui::style::Color,
    inset: usize,
) {
    let w = area.width as usize;
    let pad = inset.min(w / 4);
    let rule_w = w.saturating_sub(pad * 2);
    let line = Line::from(vec![
        Span::raw(" ".repeat(pad)),
        Span::styled("─".repeat(rule_w), Style::default().fg(color)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

fn draw_top_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let mut left_spans = vec![
        Span::raw("   "),
        Span::styled(
            "✦ omafind",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ·  ", Style::default().fg(t.border_muted)),
    ];

    match app.mode {
        UiMode::Chat => {
            left_spans.push(Span::styled(
                "Chat",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            if let Some(contact) = app.memory.active_contacts.first() {
                left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                left_spans.push(Span::styled(
                    format!("ctx: {contact}"),
                    Style::default().fg(t.cyan),
                ));
            } else if let Some(doc) = app.memory.active_docs.first() {
                let name = std::path::Path::new(doc)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(doc.as_str());
                left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                left_spans.push(Span::styled(
                    format!("ctx: {name}"),
                    Style::default().fg(t.accent),
                ));
            }
            if let Some(ref s) = app.status.stats {
                if s.pending_drafts_count > 0 {
                    left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
                    left_spans.push(Span::styled(
                        format!("{} draft{}", s.pending_drafts_count, if s.pending_drafts_count == 1 { "" } else { "s" }),
                        Style::default().fg(t.yellow),
                    ));
                }
            }
        }
        UiMode::Search => {
            for tab in ScopeTab::ALL {
                let active = tab == app.scope;
                let style = if active {
                    Style::default()
                        .fg(t.fg_bright)
                        .bg(t.bg_selection)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(t.fg_dim)
                };
                left_spans.push(Span::styled(format!(" {} ", tab.label()), style));
                left_spans.push(Span::raw(" "));
            }
        }
        UiMode::History => {
            left_spans.push(Span::styled(
                "Previous Chats",
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
            let count = app.filtered_history_threads().len();
            left_spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            left_spans.push(Span::styled(
                format!("{count} saved"),
                Style::default().fg(t.fg_dim),
            ));
        }
    }

    if app.screen_context_text.is_some() {
        left_spans.push(Span::raw("  "));
        left_spans.push(Span::styled(
            " screen ",
            Style::default()
                .fg(t.magenta)
                .bg(t.bg_surface)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let (dot, right_text, right_color) = if !app.status.loaded {
        ("◌ ", "connecting...".to_string(), t.fg_dim)
    } else if !app.status.running {
        ("○ ", "daemon offline".to_string(), t.red)
    } else if let Some(ref o) = app.status.ollama {
        let web_tag = if app.status.has_tavily_key {
            " + web"
        } else {
            ""
        };
        if app.status.has_cloud_key {
            (
                "● ",
                format!("hybrid · {}{web_tag}", app.status.ai_provider_label),
                t.green,
            )
        } else if o.reachable {
            ("● ", format!("local · {}{web_tag}", o.chat_model), t.green)
        } else {
            ("● ", "daemon · ollama offline".to_string(), t.yellow)
        }
    } else {
        ("● ", "daemon online".to_string(), t.green)
    };

    let right_w = (right_text.chars().count() + 6) as u16;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(right_w)])
        .split(area);

    frame.render_widget(Paragraph::new(Line::from(left_spans)), cols[0]);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(dot, Style::default().fg(right_color)),
            Span::styled(format!("{right_text}   "), Style::default().fg(t.fg_dim)),
        ]))
        .right_aligned(),
        cols[1],
    );
}

fn draw_chat_transcript(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    // Unified 3-cell horizontal + 1-row vertical inner padding so EVERY line (including wrapped
    // lines of long paragraphs) aligns cleanly to the exact same left & right typographic grid.
    let pad_x: u16 = 3;
    let inner_width = area.width.saturating_sub(pad_x * 2).max(1) as usize;
    let mut lines: Vec<Line<'_>> = Vec::new();

    if app.turns.is_empty() {
        lines.extend(build_welcome_lines(app));
    } else {
        for (idx, turn) in app.turns.iter().enumerate() {
            if idx > 0 {
                lines.push(Line::raw(""));
                lines.push(Line::styled(
                    "─".repeat(inner_width.min(96)),
                    Style::default().fg(t.border_muted),
                ));
                lines.push(Line::raw(""));
            }
            append_turn_lines(
                &mut lines,
                turn,
                &t,
                inner_width,
                app.show_tool_details,
            );
        }
        lines.push(Line::raw(""));
    }

    let wrapped_total: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let visible_height = area.height.saturating_sub(2).max(1) as usize;
    let max_scroll = wrapped_total.saturating_sub(visible_height) as u16;
    app.chat_max_scroll = max_scroll;
    let scroll_y = if app.chat_auto_scroll {
        app.chat_scroll = max_scroll;
        max_scroll
    } else {
        app.chat_scroll = app.chat_scroll.min(max_scroll);
        app.chat_scroll
    };

    let block = Block::default().padding(Padding::new(pad_x, pad_x, 1, 1));
    let para = Paragraph::new(lines)
        .block(block)
        .style(Style::default().fg(t.fg))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, area);
}

fn build_welcome_lines(app: &AppState) -> Vec<Line<'static>> {
    let t = &app.theme;
    let mut out = vec![
        Line::raw(""),
        Line::from(vec![Span::styled(
            "Local-first personal knowledge & AI workspace",
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        )]),
        Line::raw(""),
    ];

    if let Some(ref s) = app.status.stats {
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(t.accent)),
            Span::styled(
                format!("{} docs", s.document_count),
                Style::default().fg(t.fg),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                format!("{} emails", s.email_count),
                Style::default().fg(t.fg),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                format!("{} WhatsApp", s.whatsapp_count),
                Style::default().fg(t.fg),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                format!("{} drafts", s.pending_drafts_count),
                Style::default().fg(if s.pending_drafts_count > 0 {
                    t.yellow
                } else {
                    t.fg_dim
                }),
            ),
        ]));
        if !app.status.roots.is_empty() {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.border_muted)),
                Span::styled(app.status.roots.join("  ·  "), Style::default().fg(t.fg_dim)),
            ]));
        }
        out.push(Line::raw(""));
        out.push(Line::raw(""));
    }

    let cmds = [
        ("Ask anything", "Instant zero-LLM lookup or privacy-routed AI  ·  Tab inspects live hits"),
        ("/history [q]", "Browse, filter, resume, or delete previous chats"),
        ("/screen [q]", "Zero-flash behind-window, exact doc/tmux, or region capture"),
        ("/contacts", "Unified cross-channel contacts & aliases (Email + WhatsApp)"),
        ("/drafts", "Review, edit in $EDITOR, or confirm SMTP send"),
        ("/agy [task]", "Hand off session & screen context to Antigravity CLI (Ctrl+G)"),
    ];
    for (cmd, desc) in cmds {
        out.push(Line::from(vec![
            Span::styled(format!("{cmd:<15}"), Style::default().fg(t.accent)),
            Span::styled(desc, Style::default().fg(t.fg_dim)),
        ]));
    }

    out
}

fn append_turn_lines(
    out: &mut Vec<Line<'_>>,
    turn: &ChatTurn,
    t: &ThemePalette,
    width: usize,
    show_tool_details: bool,
) {
    if turn.is_system_note {
        out.push(Line::from(vec![Span::styled(
            format!("● {}", turn.query),
            Style::default()
                .fg(t.magenta)
                .add_modifier(Modifier::BOLD),
        )]));
        out.push(Line::raw(""));
        render_markdown_lines(out, &turn.answer, t, width);
        return;
    }

    // Clean, borderless typographic user prompt with hanging indent (zero clunky background box).
    let max_text_w = width.saturating_sub(4).max(16);
    let wrapped_q = wrap_words(&turn.query, max_text_w);
    for (idx, q_line) in wrapped_q.iter().enumerate() {
        let prefix_span = if idx == 0 {
            Span::styled(
                "❯  ",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("   ")
        };
        out.push(Line::from(vec![
            prefix_span,
            Span::styled(
                q_line.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    // Live step visualization while running, or expanded on demand (`Ctrl+T`).
    let has_running_step = turn.tool_steps.iter().any(|s| s.summary.is_none());
    let show_steps = !turn.tool_steps.is_empty() && (turn.streaming || show_tool_details);
    if show_steps {
        out.push(Line::raw(""));
        for step in &turn.tool_steps {
            let mut spans = vec![Span::raw(" ")];
            let (done_verb, run_verb) = human_tool_label(&step.tool);
            match (&step.summary, step.elapsed_ms) {
                (Some(sum), Some(ms)) => {
                    let (icon, icon_col) = if step.ok {
                        ("✓ ", t.green)
                    } else {
                        ("✗ ", t.red)
                    };
                    spans.push(Span::styled(icon, Style::default().fg(icon_col)));
                    spans.push(Span::styled(done_verb, Style::default().fg(t.fg_dim)));
                    spans.push(Span::styled(
                        format!("  {sum}"),
                        Style::default().fg(if step.ok { t.fg } else { t.red }),
                    ));
                    if ms > 0 {
                        spans.push(Span::styled(
                            format!("  {ms}ms"),
                            Style::default().fg(t.border_muted),
                        ));
                    }
                }
                _ => {
                    spans.extend(flat_braille_lattice_spans(turn.started_at, 3, t));
                    spans.push(Span::raw("  "));
                    spans.extend(shimmer_text_spans(run_verb, turn.started_at, t));
                    if !step.arg.is_empty() {
                        let arg_trim = truncate_line(&step.arg, width.saturating_sub(36).max(14));
                        spans.push(Span::styled(
                            format!("  {arg_trim}"),
                            Style::default().fg(t.fg_dim),
                        ));
                    }
                    spans.push(Span::styled(
                        format!("  {}", format_elapsed_live(turn.started_at)),
                        Style::default().fg(t.border_muted),
                    ));
                }
            }
            out.push(Line::from(spans));
        }
    }

    out.push(Line::raw(""));

    if let Some(ref err) = turn.error {
        for l in err.lines() {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.red)),
                Span::styled(l.to_string(), Style::default().fg(t.red)),
            ]));
        }
    } else if turn.streaming && turn.answer.is_empty() {
        if !has_running_step {
            let label = if turn.model_label.is_empty() {
                "Thinking".to_string()
            } else {
                format!("Synthesizing · {}", turn.model_label)
            };
            let mut spans = vec![Span::raw(" ")];
            spans.extend(flat_braille_lattice_spans(turn.started_at, 3, t));
            spans.push(Span::raw("  "));
            spans.extend(shimmer_text_spans(&label, turn.started_at, t));
            spans.push(Span::styled(
                format!("  {}  ·  Esc cancel", format_elapsed_live(turn.started_at)),
                Style::default().fg(t.fg_dim),
            ));
            out.push(Line::from(spans));
        }
    } else if !turn.answer.trim().is_empty() {
        render_markdown_lines(out, &turn.answer, t, width);
    }

    // Structured inline Email Draft Card.
    if let Some(ref draft) = turn.created_draft {
        out.push(Line::raw(""));
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(t.yellow)),
            Span::styled(
                "Email Draft Ready",
                Style::default()
                    .fg(t.yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  ·  {}", draft.draft_id),
                Style::default().fg(t.fg_dim),
            ),
        ]));
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(t.yellow)),
            Span::styled("To       ", Style::default().fg(t.fg_dim)),
            Span::styled(draft.to.join(", "), Style::default().fg(t.fg_bright)),
        ]));
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(t.yellow)),
            Span::styled("Subject  ", Style::default().fg(t.fg_dim)),
            Span::styled(
                draft.subject.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        out.push(Line::from(vec![Span::styled(
            "▎ ",
            Style::default().fg(t.border_muted),
        )]));
        for line in draft.body.lines() {
            out.push(Line::from(vec![
                Span::styled("▎ ", Style::default().fg(t.border_muted)),
                Span::styled(line.to_string(), Style::default().fg(t.fg)),
            ]));
        }
        out.push(Line::from(vec![Span::styled(
            "▎ ",
            Style::default().fg(t.border_muted),
        )]));
        out.push(Line::from(vec![
            Span::styled("▎ ", Style::default().fg(t.yellow)),
            Span::styled(
                "Ctrl+E edit in $EDITOR  ·  /drafts review & send",
                Style::default().fg(t.accent),
            ),
        ]));
    }

    // Clean, single-line, zero-redundancy Sources rail.
    let is_zero_llm = turn.route_label.contains("zero-llm");
    let show_local_sources = !is_zero_llm && !turn.local_sources.is_empty();
    let show_web_sources = !turn.web_sources.is_empty();
    if (!turn.streaming || !turn.answer.is_empty()) && (show_local_sources || show_web_sources) {
        let max_row_w = width.saturating_sub(10).max(24);
        out.push(Line::raw(""));
        if show_local_sources {
            for src in turn.local_sources.iter().take(4) {
                if let Some((tag, col, primary, secondary)) = format_local_source_row(src, t) {
                    let sec_w = if secondary.is_empty() {
                        0
                    } else {
                        secondary.chars().count() + 3
                    };
                    let pri = truncate_line(&primary, max_row_w.saturating_sub(sec_w).max(16));
                    let mut spans = vec![
                        Span::styled("▎ ", Style::default().fg(t.border_muted)),
                        Span::styled(format!("{tag:<5} "), Style::default().fg(col)),
                        Span::styled(pri, Style::default().fg(t.fg)),
                    ];
                    if !secondary.is_empty() {
                        spans.push(Span::styled(
                            format!(" · {}", truncate_line(&secondary, 28)),
                            Style::default().fg(t.fg_dim),
                        ));
                    }
                    out.push(Line::from(spans));
                }
            }
        }
        if show_web_sources {
            for (i, s) in turn.web_sources.iter().take(4).enumerate() {
                let domain = extract_domain(&s.url);
                let dom_w = if domain.is_empty() {
                    0
                } else {
                    domain.chars().count() + 3
                };
                let title = truncate_line(
                    s.title.trim(),
                    max_row_w.saturating_sub(dom_w + 4).max(16),
                );
                let mut spans = vec![
                    Span::styled("▎ ", Style::default().fg(t.border_muted)),
                    Span::styled(format!("WEB{}  ", i + 1), Style::default().fg(t.accent)),
                    Span::styled(title, Style::default().fg(t.fg)),
                ];
                if !domain.is_empty() {
                    spans.push(Span::styled(
                        format!(" · {domain}"),
                        Style::default().fg(t.fg_dim),
                    ));
                }
                out.push(Line::from(spans));
            }
        }
    }

    // Quiet single-line metadata footer below the answer.
    if !turn.streaming || !turn.answer.is_empty() {
        let mut meta = vec![
            Span::styled("✦ ", Style::default().fg(t.border_muted)),
            Span::styled(turn.route_label.clone(), Style::default().fg(t.fg_dim)),
        ];
        if !turn.model_label.is_empty() && !is_zero_llm {
            meta.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            meta.push(Span::styled(
                turn.model_label.clone(),
                Style::default().fg(t.fg_dim),
            ));
        }
        if !turn.tool_steps.is_empty() && !turn.streaming {
            let n = turn.tool_steps.len();
            meta.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            meta.push(Span::styled(
                format!("{n} step{}", if n == 1 { "" } else { "s" }),
                Style::default().fg(t.fg_dim),
            ));
        }
        if let Some(ms) = turn.elapsed_ms {
            let label = if ms >= 1000 {
                format!(" · {:.1}s", ms as f64 / 1000.0)
            } else {
                format!(" · {ms}ms")
            };
            meta.push(Span::styled(label, Style::default().fg(t.fg_dim)));
        } else if turn.streaming {
            meta.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            meta.extend(flat_braille_lattice_spans(turn.started_at, 2, t));
            meta.push(Span::styled(
                format!(" {}", format_elapsed_live(turn.started_at)),
                Style::default().fg(t.fg_dim),
            ));
        }
        if !turn.streaming && !turn.tool_steps.is_empty() {
            let hint = if show_tool_details {
                "  ·  Ctrl+T hide trace"
            } else {
                "  ·  Ctrl+T trace"
            };
            meta.push(Span::styled(hint, Style::default().fg(t.border_muted)));
        }
        out.push(Line::raw(""));
        out.push(Line::from(meta));
    }
}

fn human_tool_label(tool: &str) -> (&'static str, &'static str) {
    match tool {
        "search_local" => ("Searched local index", "Searching local index"),
        "plan_query" => ("Planned query", "Planning query"),
        "get_thread" => ("Read thread", "Reading thread"),
        "search_web" => ("Searched web", "Searching web"),
        "search_contacts" => ("Resolved contact", "Resolving contact"),
        "search_messages" => ("Searched messages", "Searching messages"),
        "search_documents" => ("Searched files", "Searching files"),
        "read_document" => ("Read file", "Reading file"),
        "resolve_context" => ("Resolved context", "Resolving context"),
        "create_email_draft" => ("Created draft", "Creating draft"),
        _ => ("Ran tool", "Running tool"),
    }
}

fn truncate_line(s: &str, max_chars: usize) -> String {
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        return clean;
    }
    let mut out: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn extract_domain(url: &str) -> String {
    let rest = url
        .trim()
        .strip_prefix("https://")
        .or_else(|| url.trim().strip_prefix("http://"))
        .unwrap_or(url.trim());
    let host = rest.split('/').next().unwrap_or("");
    host.strip_prefix("www.").unwrap_or(host).to_string()
}

/// Parses `[DOC] title (/a/b/c:1)`, `[MAIL] subject — Sender <a@b>`, `[WA] chat — sender`
/// into clean `(tag, accent_color, primary, secondary)` components for single-line rendering.
fn format_local_source_row(
    raw: &str,
    t: &ThemePalette,
) -> Option<(&'static str, ratatui::style::Color, String, String)> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("[DOC] ") {
        let (title, loc) = match rest.rfind(" (") {
            Some(idx) if rest.ends_with(')') => {
                let path_part = &rest[idx + 2..rest.len() - 1];
                let parent = std::path::Path::new(path_part.split(':').next().unwrap_or(path_part))
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(|n| format!("{n}/"))
                    .unwrap_or_default();
                (rest[..idx].trim().to_string(), parent)
            }
            _ => (rest.to_string(), String::new()),
        };
        return Some(("DOC", t.accent, title, loc));
    }
    if let Some(rest) = trimmed.strip_prefix("[MAIL] ") {
        let (subj, sender) = rest
            .split_once(" — ")
            .map(|(a, b)| {
                let clean_sender = b
                    .split('<')
                    .next()
                    .unwrap_or(b)
                    .trim()
                    .trim_matches('"')
                    .to_string();
                (a.trim().to_string(), clean_sender)
            })
            .unwrap_or_else(|| (rest.to_string(), String::new()));
        return Some(("MAIL", t.cyan, subj, sender));
    }
    if let Some(rest) = trimmed.strip_prefix("[WA] ") {
        let (chat, sender) = rest
            .split_once(" — ")
            .map(|(a, b)| {
                let clean_b = b.split(" (").next().unwrap_or(b).trim().to_string();
                let clean_a = a.split(" (").next().unwrap_or(a).trim().to_string();
                if clean_a.eq_ignore_ascii_case(&clean_b) {
                    (clean_a, String::new())
                } else {
                    (clean_a, clean_b)
                }
            })
            .unwrap_or_else(|| (rest.to_string(), String::new()));
        return Some(("WA", t.green, chat, sender));
    }
    None
}

fn render_markdown_lines(
    out: &mut Vec<Line<'_>>,
    text: &str,
    t: &ThemePalette,
    width: usize,
) {
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut code_fence_indent = 0usize;
    let mut code_lines: Vec<String> = Vec::new();

    for (idx, raw) in text.lines().enumerate() {
        let trimmed_start = raw.trim_start();
        if let Some(after_fence) = trimmed_start.strip_prefix("```") {
            if !in_code {
                in_code = true;
                code_lang = after_fence.trim().to_string();
                code_fence_indent = raw.len() - trimmed_start.len();
                code_lines.clear();
            } else {
                crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
                in_code = false;
                code_lang.clear();
                code_lines.clear();
            }
            continue;
        }
        if in_code {
            let line = if code_fence_indent > 0 {
                let lead_spaces = raw.bytes().take_while(|&b| b == b' ').count();
                let strip = lead_spaces.min(code_fence_indent);
                raw[strip..].to_string()
            } else {
                raw.to_string()
            };
            code_lines.push(line);
            continue;
        }
        if trimmed_start == "---" || trimmed_start == "***" {
            out.push(Line::styled(
                "────────────────────────────────",
                Style::default().fg(t.border_muted),
            ));
        } else if let Some(h) = trimmed_start
            .strip_prefix("### ")
            .or_else(|| trimmed_start.strip_prefix("## "))
            .or_else(|| trimmed_start.strip_prefix("# "))
        {
            if idx > 0 && out.last().is_some_and(|l| l.width() > 0) {
                out.push(Line::raw(""));
            }
            out.push(Line::styled(
                h.to_string(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ));
        } else if let Some(quote) = trimmed_start.strip_prefix("> ") {
            let indent = if raw.starts_with("  ") { "  " } else { "" };
            out.push(Line::from(vec![
                Span::raw(indent),
                Span::styled("▎ ", Style::default().fg(t.border_muted)),
                Span::styled(quote.to_string(), Style::default().fg(t.fg_dim)),
            ]));
        } else if let Some(item) = trimmed_start
            .strip_prefix("- ")
            .or_else(|| trimmed_start.strip_prefix("* "))
        {
            let indent_spaces = raw.len() - trimmed_start.len();
            let pad = " ".repeat(indent_spaces.min(6));
            let mut spans = vec![
                Span::raw(pad),
                Span::styled("• ", Style::default().fg(t.accent)),
            ];
            spans.extend(parse_inline_markdown(item, t));
            out.push(Line::from(spans));
        } else if let Some((num_prefix, rest)) = parse_numbered_list_item(trimmed_start) {
            let indent_spaces = raw.len() - trimmed_start.len();
            let pad = " ".repeat(indent_spaces.min(6));
            let mut spans = vec![
                Span::raw(pad),
                Span::styled(
                    format!("{num_prefix} "),
                    Style::default().fg(t.accent),
                ),
            ];
            spans.extend(parse_inline_markdown(rest, t));
            out.push(Line::from(spans));
        } else {
            // Avoid double blank lines right after a code block's trailing spacer.
            if trimmed_start.is_empty() && out.last().is_some_and(|l| l.width() == 0) {
                continue;
            }
            out.push(Line::from(parse_inline_markdown(raw, t)));
        }
    }

    // Flush live unclosed code blocks cleanly while tokens are still streaming.
    if in_code && !code_lines.is_empty() {
        crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
    }
}

fn parse_numbered_list_item(s: &str) -> Option<(&str, &str)> {
    let dot = s.find(". ")?;
    if dot == 0 || dot > 3 {
        return None;
    }
    let digits = &s[..dot];
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((&s[..=dot], &s[dot + 2..]))
}

fn parse_inline_markdown(line: &str, t: &ThemePalette) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let next_bold = rest.find("**");
        let next_code = rest.find('`');
        let next_italic = rest
            .char_indices()
            .find(|(i, c)| *c == '*' && !rest[*i..].starts_with("**"))
            .map(|(i, _)| i);

        // Pick whichever inline marker comes earliest in `rest`.
        let mut earliest: Option<(usize, u8)> = None;
        for (pos, kind) in [(next_bold, 0u8), (next_code, 1u8), (next_italic, 2u8)] {
            if let Some(p) = pos {
                if earliest.is_none_or(|(ep, _)| p < ep) {
                    earliest = Some((p, kind));
                }
            }
        }

        match earliest {
            Some((b, 0)) => {
                if b > 0 {
                    spans.push(Span::styled(rest[..b].to_string(), Style::default().fg(t.fg)));
                }
                let after = &rest[b + 2..];
                if let Some(end) = after.find("**") {
                    spans.push(Span::styled(
                        after[..end].to_string(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ));
                    rest = &after[end + 2..];
                } else {
                    spans.push(Span::styled(rest[b..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((c, 1)) => {
                if c > 0 {
                    spans.push(Span::styled(rest[..c].to_string(), Style::default().fg(t.fg)));
                }
                let after = &rest[c + 1..];
                if let Some(end) = after.find('`') {
                    spans.push(Span::styled(
                        format!(" {} ", &after[..end]),
                        Style::default().fg(t.accent).bg(t.bg_dark),
                    ));
                    rest = &after[end + 1..];
                } else {
                    spans.push(Span::styled(rest[c..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((it, 2)) => {
                if it > 0 {
                    spans.push(Span::styled(rest[..it].to_string(), Style::default().fg(t.fg)));
                }
                let after = &rest[it + 1..];
                if let Some(end) = after.find('*') {
                    spans.push(Span::styled(
                        after[..end].to_string(),
                        Style::default()
                            .fg(t.fg_dim)
                            .add_modifier(Modifier::ITALIC),
                    ));
                    rest = &after[end + 1..];
                } else {
                    spans.push(Span::styled(rest[it..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            _ => {
                spans.push(Span::styled(rest.to_string(), Style::default().fg(t.fg)));
                break;
            }
        }
    }
    spans
}

fn lerp_color(
    a: ratatui::style::Color,
    b: ratatui::style::Color,
    t: f32,
) -> ratatui::style::Color {
    let t = t.clamp(0.0, 1.0);
    match (a, b) {
        (ratatui::style::Color::Rgb(r1, g1, b1), ratatui::style::Color::Rgb(r2, g2, b2)) => {
            let mix = |x: u8, y: u8| -> u8 {
                (x as f32 + (y as f32 - x as f32) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            ratatui::style::Color::Rgb(mix(r1, r2), mix(g1, g2), mix(b1, b2))
        }
        _ => b,
    }
}

/// Clean word-wrapper preserving readability for compact user query pills.
fn wrap_words(text: &str, max_width: usize) -> Vec<String> {
    let w = max_width.max(8);
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut cur_len = 0usize;

    for word in text.split_whitespace() {
        let wl = word.chars().count();
        if cur_len == 0 {
            if wl <= w {
                current.push_str(word);
                cur_len = wl;
            } else {
                for ch in word.chars() {
                    if cur_len >= w {
                        lines.push(std::mem::take(&mut current));
                        cur_len = 0;
                    }
                    current.push(ch);
                    cur_len += 1;
                }
            }
        } else if cur_len + 1 + wl <= w {
            current.push(' ');
            current.push_str(word);
            cur_len += 1 + wl;
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(word);
            cur_len = wl;
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

/// Compact 2D flat Braille sub-pixel interference lattice (`cells` chars wide = `cells*2 x 4`
/// independently modulated micro-dots with 24-bit RGB theme interpolation).
/// E.g., 3 cells pack a 6×4 flat micro-field of 24 sub-pixels into just 3 characters.
fn flat_braille_lattice_spans(
    started_at: Option<std::time::Instant>,
    cells: usize,
    t: &ThemePalette,
) -> Vec<Span<'static>> {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    flat_braille_lattice_at(secs, cells, t)
}

fn flat_braille_lattice_at(secs: f32, cells: usize, t: &ThemePalette) -> Vec<Span<'static>> {
    // Unicode Braille bit layout: [col 0..2][row 0..4]
    const DOT_BITS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];
    let n = cells.max(2);
    let mut out = Vec::with_capacity(n);

    for cell in 0..n {
        let mut mask: u8 = 0;
        let mut energy_sum = 0.0_f32;
        for col in 0..2 {
            let x = (cell * 2 + col) as f32;
            for row in 0..4 {
                let y = row as f32;
                // Dual incommensurate 2D wave interference field across the sub-pixel lattice.
                let w1 = (x * 0.92 - secs * 4.4).cos();
                let w2 = (y * 1.18 + x * 0.52 + secs * 2.85).sin();
                let v = 0.5 + 0.5 * (0.62 * w1 + 0.38 * w2);
                energy_sum += v;
                if v >= 0.54 {
                    mask |= DOT_BITS[col][row];
                }
            }
        }
        // Keep at least one quiet anchor dot so no cell ever flickers completely blank.
        if mask == 0 {
            mask = DOT_BITS[0][1] | DOT_BITS[1][2];
        }
        let avg = (energy_sum / 8.0).clamp(0.0, 1.0);
        let color = if avg < 0.52 {
            lerp_color(t.border_muted, t.accent, avg / 0.52)
        } else {
            let crest = lerp_color(t.cyan, t.fg_bright, 0.45);
            lerp_color(t.accent, crest, (avg - 0.52) / 0.48)
        };
        let ch = char::from_u32(0x2800 + mask as u32).unwrap_or('⠶');
        out.push(Span::styled(ch.to_string(), Style::default().fg(color)));
    }
    out
}

/// Subtle flat luminous highlight sweeping softly across an active step label.
fn shimmer_text_spans(
    text: &str,
    started_at: Option<std::time::Instant>,
    t: &ThemePalette,
) -> Vec<Span<'static>> {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let len = chars.len() as f32;
    // Sweep smoothly across the text + a short quiet pause between passes.
    let cycle = (secs * 1.15) % 1.8;
    let center = cycle * (len + 6.0) - 3.0;
    let mut out = Vec::with_capacity(chars.len());
    for (i, ch) in chars.into_iter().enumerate() {
        let dist = (i as f32 - center).abs();
        let glow = (-dist * dist / 9.0).exp();
        let col = if glow > 0.08 {
            lerp_color(t.fg, t.fg_bright, glow)
        } else {
            t.fg
        };
        out.push(Span::styled(ch.to_string(), Style::default().fg(col)));
    }
    out
}

fn format_elapsed_live(started_at: Option<std::time::Instant>) -> String {
    let secs = started_at.map(|s| s.elapsed().as_secs_f32()).unwrap_or(0.0);
    format!("{secs:.1}s")
}

/// Calm 1-line Live Recall Peek Bar right above the prompt while typing in Chat.
/// Gives instant `<15ms` recall visibility without stealing vertical space from the transcript;
/// press `Tab` to expand into the full split-pane inspector.
fn draw_live_recall_peek(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let hits = app.non_ask_hits();
    let mut left_spans = vec![
        Span::raw("   "),
        Span::styled("↳ ", Style::default().fg(t.accent)),
    ];
    if hits.is_empty() {
        left_spans.push(Span::styled(
            "searching local index…",
            Style::default().fg(t.fg_dim),
        ));
    } else {
        left_spans.push(Span::styled(
            format!("{} match{}", hits.len(), if hits.len() == 1 { "" } else { "es" }),
            Style::default().fg(t.fg_bright).add_modifier(Modifier::BOLD),
        ));
        left_spans.push(Span::styled("  ", Style::default().fg(t.fg_dim)));
        for (idx, item) in hits.iter().take(3).enumerate() {
            if idx > 0 {
                left_spans.push(Span::styled(" · ", Style::default().fg(t.border_muted)));
            }
            let (tag, col) = match item {
                ResultItem::Document(_) => ("DOC", t.accent),
                ResultItem::Message(m) if m.connector == "whatsapp" => ("WA", t.green),
                ResultItem::Message(_) => ("MAIL", t.cyan),
                ResultItem::Draft(_) => ("DRAFT", t.yellow),
                ResultItem::Artifact(_) => ("CHAT", t.magenta),
                ResultItem::AskAi { .. } => ("AI", t.magenta),
            };
            let lbl: String = item.short_label().chars().take(24).collect();
            left_spans.push(Span::styled(format!("[{tag}] "), Style::default().fg(col)));
            left_spans.push(Span::styled(lbl, Style::default().fg(t.fg_dim)));
        }
    }

    let ms_tag = app
        .last_search_ms
        .map(|ms| format!("{ms}ms · "))
        .unwrap_or_default();
    let right_hint = format!("{ms_tag}Tab inspect   ");
    let right_w = (right_hint.chars().count() as u16).min(area.width / 2);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(16), Constraint::Length(right_w)])
        .split(area);

    frame.render_widget(Paragraph::new(Line::from(left_spans)), cols[0]);
    frame.render_widget(
        Paragraph::new(Line::styled(right_hint, Style::default().fg(t.fg_dim))).right_aligned(),
        cols[1],
    );
}

/// Clean borderless Live Recall Drawer (subtle top hairline + optional vertical divider for preview).
fn draw_live_recall_drawer(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(2)])
        .split(area);

    // Drawer header bar: scope tabs on left, hit count + latency on right.
    let mut h_spans = vec![
        Span::styled("   Live Recall  ", Style::default().fg(t.fg_dim).add_modifier(Modifier::BOLD)),
    ];
    for tab in ScopeTab::ALL {
        let active = tab == app.scope;
        let st = if active {
            Style::default()
                .fg(t.fg_bright)
                .bg(t.bg_selection)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg_dim)
        };
        h_spans.push(Span::styled(format!(" {} ", tab.label()), st));
        h_spans.push(Span::raw(" "));
    }

    let hit_count = app.non_ask_hits().len();
    let meta = match app.last_search_ms {
        Some(ms) => format!("{hit_count} hits · {ms}ms  "),
        None => format!("{hit_count} hits  "),
    };
    let h_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length((meta.len() + 2) as u16)])
        .split(rows[0]);

    frame.render_widget(
        Paragraph::new(Line::from(h_spans)).style(Style::default().bg(t.bg_dark)),
        h_cols[0],
    );
    frame.render_widget(
        Paragraph::new(Line::styled(meta, Style::default().fg(t.fg_dim)))
            .right_aligned()
            .style(Style::default().bg(t.bg_dark)),
        h_cols[1],
    );

    let has_preview = app
        .selected_item()
        .is_some_and(|it| !matches!(it, ResultItem::AskAi { .. }));

    if has_preview && rows[1].width >= 76 {
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
            .split(rows[1]);
        app.last_layout.recall_list = panes[0];
        app.last_layout.recall_preview = panes[1];
        draw_results_list(frame, app, panes[0], true);
        draw_preview_pane(frame, app, panes[1], true);
    } else {
        app.last_layout.recall_list = rows[1];
        draw_results_list(frame, app, rows[1], true);
    }
}

fn draw_slash_drawer(
    frame: &mut Frame<'_>,
    app: &AppState,
    matches: &[(&'static str, &'static str)],
    area: Rect,
) {
    let t = &app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1)])
        .split(area);

    frame.render_widget(
        Paragraph::new(Line::styled(
            "   Commands  ·  Tab complete  ·  Enter run",
            Style::default().fg(t.fg_dim),
        ))
        .style(Style::default().bg(t.bg_dark)),
        rows[0],
    );

    let items: Vec<ListItem<'_>> = matches
        .iter()
        .take(7)
        .map(|(cmd, desc)| {
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("   {cmd:<11} "),
                    Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(*desc, Style::default().fg(t.fg_dim)),
            ]))
        })
        .collect();

    let mut state = ListState::default();
    if !items.is_empty() {
        state.select(Some(app.slash_selected.min(items.len() - 1)));
    }

    let list = List::new(items)
        .style(Style::default().bg(t.bg_dark))
        .highlight_style(
            Style::default()
                .bg(t.bg_selection)
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        );
    frame.render_stateful_widget(list, rows[1], &mut state);
}

/// Sculpted inset prompt bar: aligned cleanly to the 3-cell horizontal grid with inset
/// top/bottom hairlines and an elevated input strip.
fn draw_prompt_bar(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(area);

    let top_color = if !app.query.is_empty() {
        t.accent
    } else {
        t.border_muted
    };
    draw_inset_hairline(frame, rows[0], top_color, 3);

    let right_hint = match app.mode {
        UiMode::Chat if app.is_live_recall_open() => " ↑↓ browse · Esc fold ".to_string(),
        UiMode::Chat if app.is_live_recall_peek() => " Enter ask ".to_string(),
        UiMode::Chat if !app.chat_auto_scroll && app.chat_max_scroll > 0 => {
            format!(" ↑ {}/{} · PgDn bottom ", app.chat_scroll, app.chat_max_scroll)
        }
        UiMode::Chat if !app.turns.is_empty() => format!(" {} turns · / help ", app.turns.len()),
        UiMode::Chat => " / commands ".to_string(),
        UiMode::Search => match app.last_search_ms {
            Some(ms) => format!(" {} hits · {ms}ms ", app.items.len()),
            None => format!(" {} hits ", app.items.len()),
        },
        UiMode::History => {
            let n = app.filtered_history_threads().len();
            format!(" {n} chat{} ", if n == 1 { "" } else { "s" })
        }
    };
    let inset_w: u16 = 3;
    let inner_bar = Rect {
        x: rows[1].x.saturating_add(inset_w),
        y: rows[1].y,
        width: rows[1].width.saturating_sub(inset_w * 2),
        height: 1,
    };
    let hint_w = (right_hint.chars().count() as u16).min(inner_bar.width / 3);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(12), Constraint::Length(hint_w)])
        .split(inner_bar);

    let inner_width = cols[0].width.saturating_sub(4) as usize;
    let chars: Vec<char> = app.query.chars().collect();
    let scroll_x = if inner_width > 0 && app.cursor_pos >= inner_width {
        app.cursor_pos + 1 - inner_width
    } else {
        0
    };
    let visible_query: String = chars.iter().skip(scroll_x).take(inner_width).collect();

    let placeholder = match app.mode {
        UiMode::Chat => {
            if app.turns.is_empty() {
                "Search files, emails & WhatsApp — or ask anything…"
            } else {
                "Ask a follow-up, search live, or type /help…"
            }
        }
        UiMode::Search => "Filter docs, emails, WhatsApp, drafts (Esc returns to Chat)…",
        UiMode::History => "Filter previous chats by title, prompt, or answer (Enter resumes, Esc returns)…",
    };

    let input_line = if app.query.is_empty() {
        Line::from(vec![
            Span::styled(
                " ❯ ",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(placeholder, Style::default().fg(t.fg_dim)),
        ])
    } else {
        Line::from(vec![
            Span::styled(
                " ❯ ",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(visible_query, Style::default().fg(t.fg_bright)),
        ])
    };

    frame.render_widget(
        Paragraph::new(input_line).style(Style::default().bg(t.bg_surface)),
        cols[0],
    );
    frame.render_widget(
        Paragraph::new(Line::styled(right_hint, Style::default().fg(t.fg_dim)))
            .right_aligned()
            .style(Style::default().bg(t.bg_surface)),
        cols[1],
    );

    draw_inset_hairline(frame, rows[2], t.border_muted, 3);

    if !app.show_observability {
        let rel_cursor = app.cursor_pos.saturating_sub(scroll_x) as u16;
        let x = (cols[0].x + 3 + rel_cursor).min(cols[0].x + cols[0].width.saturating_sub(1));
        let y = cols[0].y;
        frame.set_cursor_position((x, y));
    }
}

fn draw_history_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let t = app.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(38),
            Constraint::Length(1),
            Constraint::Percentage(62),
        ])
        .split(area);

    app.last_layout.search_list = cols[0];
    app.last_layout.search_preview = cols[2];

    let filtered: Vec<_> = app.filtered_history_threads().into_iter().cloned().collect();
    let selected_idx = if filtered.is_empty() {
        0
    } else {
        app.history_selected.min(filtered.len() - 1)
    };
    let selected_thread = filtered.get(selected_idx).cloned();

    // Left pane: saved sessions list
    let list_w = cols[0].width.saturating_sub(6).max(14) as usize;
    let list_items: Vec<ListItem<'_>> = if !app.history_loaded {
        vec![ListItem::new(Line::styled(
            " Loading saved chats…",
            Style::default().fg(t.fg_dim),
        ))]
    } else if filtered.is_empty() {
        vec![ListItem::new(Line::styled(
            if app.query.trim().is_empty() {
                " No saved chats yet. Ask a question to create one."
            } else {
                " No saved chats match that filter."
            },
            Style::default().fg(t.fg_dim),
        ))]
    } else {
        filtered
            .iter()
            .map(|th| {
                let date_label: String = format_unix_local(th.updated_secs())
                    .chars()
                    .take(16)
                    .collect();
                let is_current = th.id == app.chat_id;
                let title = truncate_line(&th.title, list_w);
                let mut meta = vec![
                    Span::styled(format!("  {date_label}"), Style::default().fg(t.fg_dim)),
                    Span::styled(" · ", Style::default().fg(t.border_muted)),
                    Span::styled(
                        format!(
                            "{} turn{}",
                            th.turns.len(),
                            if th.turns.len() == 1 { "" } else { "s" }
                        ),
                        Style::default().fg(t.fg_dim),
                    ),
                ];
                if is_current {
                    meta.push(Span::styled(" · active", Style::default().fg(t.green)));
                }
                ListItem::new(vec![
                    Line::from(vec![
                        Span::raw(" "),
                        Span::styled(title, Style::default().fg(t.fg_bright)),
                    ]),
                    Line::from(meta),
                ])
            })
            .collect()
    };

    let mut list_state = ListState::default();
    if !filtered.is_empty() {
        list_state.select(Some(selected_idx));
    }
    let list_block = Block::default()
        .padding(Padding::new(2, 2, 1, 1))
        .style(Style::default().bg(t.bg));
    let list = List::new(list_items)
        .block(list_block)
        .highlight_style(
            Style::default()
                .bg(t.bg_selection)
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸");
    frame.render_stateful_widget(list, cols[0], &mut list_state);

    // Center architectural hairline
    let divider_lines: Vec<Line<'_>> = (0..cols[1].height)
        .map(|_| Line::styled("│", Style::default().fg(t.border_muted)))
        .collect();
    frame.render_widget(Paragraph::new(divider_lines), cols[1]);

    // Right pane: full rendered conversation preview (including syntax-highlighted shell blocks)
    let pad_x: u16 = 3;
    let inner_w = cols[2].width.saturating_sub(pad_x * 2).max(16) as usize;
    let mut preview_lines: Vec<Line<'_>> = Vec::new();
    if let Some(ref th) = selected_thread {
        let date_full = format_unix_local(th.updated_secs());
        preview_lines.push(Line::from(vec![
            Span::styled(
                th.title.clone(),
                Style::default()
                    .fg(t.fg_bright)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        preview_lines.push(Line::from(vec![
            Span::styled(date_full, Style::default().fg(t.fg_dim)),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled(
                format!(
                    "{} turn{}",
                    th.turns.len(),
                    if th.turns.len() == 1 { "" } else { "s" }
                ),
                Style::default().fg(t.fg_dim),
            ),
            Span::styled("  ·  ", Style::default().fg(t.border_muted)),
            Span::styled("Enter to resume", Style::default().fg(t.accent)),
        ]));
        preview_lines.push(Line::styled(
            "─".repeat(inner_w.min(96)),
            Style::default().fg(t.border_muted),
        ));
        preview_lines.push(Line::raw(""));

        for (idx, turn) in th.turns.iter().enumerate() {
            if idx > 0 {
                preview_lines.push(Line::raw(""));
                preview_lines.push(Line::styled(
                    "─".repeat(inner_w.min(72)),
                    Style::default().fg(t.border_muted),
                ));
                preview_lines.push(Line::raw(""));
            }
            preview_lines.push(Line::from(vec![
                Span::styled(
                    "❯  ",
                    Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    turn.query.clone(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            preview_lines.push(Line::raw(""));
            render_markdown_lines(&mut preview_lines, &turn.answer, &t, inner_w);
        }
    } else {
        preview_lines.push(Line::raw(""));
        preview_lines.push(Line::styled(
            "Select a saved conversation to preview or press Enter to resume it.",
            Style::default().fg(t.fg_dim),
        ));
        preview_lines.push(Line::styled(
            "Every completed chat is encrypted at rest in SQLCipher index.db.",
            Style::default().fg(t.fg_dim),
        ));
    }

    let wrapped_total: usize = preview_lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_w)
            }
        })
        .sum();
    let vis_h = cols[2].height.saturating_sub(2).max(1) as usize;
    let max_scroll = wrapped_total.saturating_sub(vis_h) as u16;
    app.history_preview_max_scroll = max_scroll;
    let scroll_y = app.history_preview_scroll.min(max_scroll);
    app.history_preview_scroll = scroll_y;

    let preview_block = Block::default().padding(Padding::new(pad_x, pad_x, 1, 1));
    let para = Paragraph::new(preview_lines)
        .block(preview_block)
        .style(Style::default().fg(t.fg))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    frame.render_widget(para, cols[2]);
}

fn draw_main_split(frame: &mut Frame<'_>, app: &mut AppState, area: Rect) {
    let panes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(44), Constraint::Percentage(56)])
        .split(area);

    app.last_layout.search_list = panes[0];
    app.last_layout.search_preview = panes[1];
    draw_results_list(frame, app, panes[0], false);
    draw_preview_pane(frame, app, panes[1], false);
}

fn draw_results_list(frame: &mut Frame<'_>, app: &AppState, area: Rect, inline_recall: bool) {
    let t = &app.theme;
    let show_snippets = !inline_recall || area.width >= 68;

    let list_items: Vec<ListItem<'_>> = app
        .items
        .iter()
        .map(|item| match item {
            ResultItem::AskAi { query } => ListItem::new(Line::from(vec![
                Span::styled(
                    " ✦ AI  ",
                    Style::default()
                        .fg(t.magenta)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("Ask: \"{query}\""),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
            ])),
            ResultItem::Draft(entry) => ListItem::new(Line::from(vec![
                Span::styled(
                    " DRAFT ",
                    Style::default()
                        .fg(t.yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    entry.draft.subject.clone(),
                    Style::default().fg(t.fg_bright),
                ),
                Span::styled(
                    format!("  → {}", entry.draft.to.join(", ")),
                    Style::default().fg(t.fg_dim),
                ),
            ])),
            ResultItem::Document(doc) => {
                let mut spans = vec![
                    Span::styled(" DOC   ", Style::default().fg(t.accent)),
                    Span::styled(doc.title.clone(), Style::default().fg(t.fg_bright)),
                    Span::styled(format!(":{}", doc.start_line), Style::default().fg(t.fg_dim)),
                ];
                if show_snippets {
                    let snip = item.inline_excerpt();
                    if !snip.is_empty() {
                        spans.push(Span::styled(
                            format!("  {snip}"),
                            Style::default().fg(t.fg_dim),
                        ));
                    }
                }
                ListItem::new(Line::from(spans))
            }
            ResultItem::Message(msg) => {
                let (badge, color) = if msg.connector == "whatsapp" {
                    (" WA    ", t.green)
                } else {
                    (" MAIL  ", t.cyan)
                };
                let title = if msg.subject.trim().is_empty() {
                    &msg.chat_or_folder
                } else {
                    &msg.subject
                };
                let date_short: String = format_unix_local(msg.sent_at).chars().take(10).collect();
                let mut spans = vec![
                    Span::styled(badge, Style::default().fg(color)),
                    Span::styled(title.to_string(), Style::default().fg(t.fg_bright)),
                    Span::styled(
                        format!(" · {date_short} · {}", msg.sender),
                        Style::default().fg(t.fg_dim),
                    ),
                ];
                if show_snippets {
                    let snip = item.inline_excerpt();
                    if !snip.is_empty() {
                        spans.push(Span::styled(
                            format!("  {snip}"),
                            Style::default().fg(t.fg_dim),
                        ));
                    }
                }
                ListItem::new(Line::from(spans))
            }
            ResultItem::Artifact(art) => ListItem::new(Line::from(vec![
                Span::styled(" CHAT  ", Style::default().fg(t.magenta)),
                Span::styled(art.title.clone(), Style::default().fg(t.fg_bright)),
            ])),
        })
        .collect();

    let mut list_state = ListState::default();
    if !app.items.is_empty() {
        list_state.select(Some(app.selected.min(app.items.len() - 1)));
    }

    let bg = if inline_recall { t.bg_dark } else { t.bg };
    let block = Block::default()
        .padding(Padding::new(2, 2, 1, 1))
        .style(Style::default().bg(bg));

    let list = List::new(list_items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(t.bg_selection)
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸");

    frame.render_stateful_widget(list, area, &mut list_state);
}

fn draw_preview_pane(frame: &mut Frame<'_>, app: &mut AppState, area: Rect, inline_recall: bool) {
    let t = app.theme;
    let lines: Vec<Line<'_>> = match &app.preview {
        PreviewContent::Empty => vec![
            Line::raw(""),
            Line::styled(
                "Select any document, email, WhatsApp thread, or draft to inspect it.",
                Style::default().fg(t.fg_dim),
            ),
            Line::styled(
                "Press Esc or Ctrl+F to return to conversational Chat.",
                Style::default().fg(t.fg_dim),
            ),
        ],
        PreviewContent::Loading(label) => vec![Line::styled(
            format!("Loading {label}..."),
            Style::default().fg(t.fg_dim),
        )],
        PreviewContent::Document {
            title,
            path,
            sensitivity,
            start_line,
            end_line,
            total_lines,
            body,
        } => {
            let mut out = vec![
                Line::from(vec![
                    Span::styled(
                        title.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  [{sensitivity}]"),
                        Style::default().fg(t.yellow),
                    ),
                ]),
                Line::styled(
                    format!("{path}  (L{start_line}-{end_line} / {total_lines})"),
                    Style::default().fg(t.fg_dim),
                ),
                Line::raw(""),
            ];
            for (i, l) in body.lines().enumerate() {
                out.push(Line::from(vec![
                    Span::styled(
                        format!("{:>4} │ ", start_line + i),
                        Style::default().fg(t.fg_dim),
                    ),
                    Span::styled(l.to_string(), Style::default().fg(t.fg)),
                ]));
            }
            out
        }
        PreviewContent::Thread {
            connector,
            title,
            messages,
            ..
        } => {
            let mut out = vec![
                Line::from(vec![
                    Span::styled(
                        format!("[{}] ", connector.to_uppercase()),
                        Style::default()
                            .fg(t.accent)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        title.clone(),
                        Style::default()
                            .fg(t.fg_bright)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  ({} msgs)", messages.len()),
                        Style::default().fg(t.fg_dim),
                    ),
                ]),
                Line::raw(""),
            ];
            for m in messages.iter().rev() {
                out.push(Line::from(vec![
                    Span::styled(
                        m.sender.clone(),
                        Style::default()
                            .fg(t.green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  ·  {}", format_unix_local(m.sent_at)),
                        Style::default().fg(t.fg_dim),
                    ),
                ]));
                for bl in m.body_text.lines() {
                    out.push(Line::styled(format!("  {bl}"), Style::default().fg(t.fg)));
                }
                out.push(Line::raw(""));
            }
            out
        }
        PreviewContent::Draft(entry) => {
            let d = &entry.draft;
            let mut out = vec![
                Line::from(vec![
                    Span::styled("Draft    ", Style::default().fg(t.fg_dim)),
                    Span::styled(
                        d.draft_id.clone(),
                        Style::default()
                            .fg(t.accent)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("  [{}]", d.status), Style::default().fg(t.yellow)),
                ]),
                Line::from(vec![
                    Span::styled("To       ", Style::default().fg(t.fg_dim)),
                    Span::styled(d.to.join(", "), Style::default().fg(t.fg_bright)),
                ]),
            ];
            if !d.cc.is_empty() {
                out.push(Line::from(vec![
                    Span::styled("Cc       ", Style::default().fg(t.fg_dim)),
                    Span::styled(d.cc.join(", "), Style::default().fg(t.fg)),
                ]));
            }
            if !d.attachments.is_empty() {
                out.push(Line::from(vec![
                    Span::styled("Files    ", Style::default().fg(t.fg_dim)),
                    Span::styled(d.attachments.join(", "), Style::default().fg(t.fg)),
                ]));
            }
            out.push(Line::from(vec![
                Span::styled("Subject  ", Style::default().fg(t.fg_dim)),
                Span::styled(
                    d.subject.clone(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            out.push(Line::raw(""));
            for l in d.body.lines() {
                out.push(Line::styled(l.to_string(), Style::default().fg(t.fg)));
            }
            out.push(Line::raw(""));
            if app.confirm_send_draft_id.as_deref() == Some(d.draft_id.as_str()) {
                out.push(Line::styled(
                    "Press Ctrl+S again to CONFIRM SMTP send, or Esc to cancel.",
                    Style::default()
                        .fg(t.yellow)
                        .add_modifier(Modifier::BOLD),
                ));
            } else {
                out.push(Line::styled(
                    "Ctrl+E edit in $EDITOR  ·  Ctrl+S send  ·  Ctrl+X discard",
                    Style::default().fg(t.accent),
                ));
            }
            out
        }
        PreviewContent::Artifact(art) => {
            let mut out = vec![
                Line::styled(
                    art.title.clone(),
                    Style::default()
                        .fg(t.fg_bright)
                        .add_modifier(Modifier::BOLD),
                ),
                Line::styled(
                    format!("{} · {}", art.kind, art.sensitivity),
                    Style::default().fg(t.fg_dim),
                ),
                Line::raw(""),
            ];
            for l in art.snippet.lines() {
                out.push(Line::styled(l.to_string(), Style::default().fg(t.fg)));
            }
            out
        }
        PreviewContent::ScreenContext { label, body } => {
            let mut out = vec![
                Line::styled(
                    label.clone(),
                    Style::default()
                        .fg(t.magenta)
                        .add_modifier(Modifier::BOLD),
                ),
                Line::raw(""),
            ];
            for l in body.lines() {
                out.push(Line::styled(l.to_string(), Style::default().fg(t.fg)));
            }
            out
        }
        PreviewContent::Error(err) => {
            vec![Line::styled(err.clone(), Style::default().fg(t.red))]
        }
    };

    // Single subtle left vertical divider (no colliding double boxes).
    let bg = if inline_recall { t.bg_dark } else { t.bg };
    let block = Block::default()
        .borders(Borders::LEFT)
        .border_style(Style::default().fg(t.border_muted))
        .style(Style::default().bg(bg))
        .padding(Padding::new(3, 3, 1, 1));

    let inner_width = area.width.saturating_sub(5).max(1) as usize;
    let wrapped_total: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let visible_height = area.height.saturating_sub(1) as usize;
    app.preview_max_scroll = wrapped_total.saturating_sub(visible_height) as u16;
    app.preview_scroll = app.preview_scroll.min(app.preview_max_scroll);

    let para = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((app.preview_scroll, 0));
    frame.render_widget(para, area);
}

fn draw_footer(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let line = if let Some(ref banner) = app.status_banner {
        Line::styled(
            format!("   {banner}"),
            Style::default().fg(t.green).add_modifier(Modifier::BOLD),
        )
    } else {
        let pairs: &[(&str, &str)] = match app.mode {
            UiMode::Chat if app.is_live_recall_open() => &[
                ("Enter", "open"),
                ("↑↓", "select"),
                ("Tab", "scope"),
                ("Esc", "fold"),
                ("Ctrl+G", "agy"),
            ],
            UiMode::Chat if app.is_live_recall_peek() => &[
                ("Enter", "ask"),
                ("Tab", "inspect hits"),
                ("Ctrl+W", "del word"),
                ("Esc", "clear"),
            ],
            UiMode::Chat if app.chat_max_scroll > 0 => &[
                ("↑↓/Wheel", "scroll"),
                ("Enter", "ask"),
                ("Ctrl+T", "trace"),
                ("Ctrl+F", "browse"),
                ("Ctrl+G", "agy"),
            ],
            UiMode::Chat => &[
                ("Enter", "ask"),
                ("/", "commands"),
                ("Ctrl+F", "browse"),
                ("Ctrl+T", "trace"),
                ("Ctrl+G", "agy"),
            ],
            UiMode::Search => &[
                ("↑↓", "nav"),
                ("Tab", "scope"),
                ("Enter", "open/ask"),
                ("Ctrl+E", "edit"),
                ("Esc", "chat"),
            ],
            UiMode::History => &[
                ("Enter", "resume"),
                ("↑↓", "select"),
                ("PgUp/Dn", "preview"),
                ("Ctrl+D", "delete"),
                ("Esc", "back"),
            ],
        };
        let mut spans = vec![Span::raw("   ")];
        for (i, (k, desc)) in pairs.iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled("  ·  ", Style::default().fg(t.border_muted)));
            }
            spans.push(Span::styled(*k, Style::default().fg(t.fg)));
            spans.push(Span::styled(
                format!(" {desc}"),
                Style::default().fg(t.fg_dim),
            ));
        }
        Line::from(spans)
    };
    frame.render_widget(Paragraph::new(line), area);
}

fn draw_observability_modal(frame: &mut Frame<'_>, app: &AppState, area: Rect) {
    let t = &app.theme;
    let popup = centered_rect(72, 70, area);
    frame.render_widget(Clear, popup);

    let mut lines = vec![
        Line::styled(
            "omafind Observability & Health",
            Style::default()
                .fg(t.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Line::raw(""),
    ];

    if app.status.running {
        lines.push(Line::raw(format!(
            "Daemon:     running (pid {})",
            app.status.pid.unwrap_or(0)
        )));
    } else {
        lines.push(Line::styled(
            "Daemon:     offline (start: systemctl --user start omafind-d.service)",
            Style::default().fg(t.red),
        ));
    }

    if let Some(ref s) = app.status.stats {
        let pct = (s.embedded_chunks_count * 100)
            .checked_div(s.chunk_count)
            .unwrap_or(0);
        lines.push(Line::raw(format!(
            "Documents:  {} ({} chunks, {} embedded · {pct}%)",
            s.document_count, s.chunk_count, s.embedded_chunks_count
        )));
        lines.push(Line::raw(format!(
            "Messages:   {} total ({} email, {} WhatsApp)",
            s.message_count, s.email_count, s.whatsapp_count
        )));
        lines.push(Line::raw(format!(
            "Drafts:     {} pending | Artifacts: {} | DB: {} KiB",
            s.pending_drafts_count,
            s.artifact_count,
            s.db_size_bytes / 1024
        )));
    }

    if let Some(ref o) = app.status.ollama {
        lines.push(Line::raw(format!(
            "Ollama:     {} ({}) — chat:{} embed:{}",
            if o.reachable { "online" } else { "offline" },
            o.url,
            o.chat_model,
            o.embed_model
        )));
    }

    lines.push(Line::raw(format!(
        "Cloud AI:   {} (key={}) · Tavily web={}",
        if app.status.ai_provider_label.is_empty() {
            "ollama"
        } else {
            &app.status.ai_provider_label
        },
        app.status.has_cloud_key,
        app.status.has_tavily_key
    )));
    lines.push(Line::raw(format!(
        "Connectors: email={} ({}) · whatsapp={}",
        app.status.email_enabled,
        app.status.email_address.as_deref().unwrap_or("unset"),
        app.status.whatsapp_enabled
    )));
    if !app.status.roots.is_empty() {
        lines.push(Line::raw(format!("Roots:      {}", app.status.roots.join(", "))));
    }
    if let Some(ms) = app.last_search_ms {
        lines.push(Line::raw(format!("Last query: {ms} ms")));
    }

    lines.push(Line::raw(""));
    lines.push(Line::styled(
        "Press Ctrl+O or Esc to close.",
        Style::default().fg(t.fg_dim),
    ));

    let block = Block::default()
        .title(Span::styled(" Observability ", Style::default().fg(t.fg_dim)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(t.accent))
        .style(Style::default().bg(t.bg_surface).fg(t.fg))
        .padding(Padding::uniform(1));

    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        popup,
    );
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}
