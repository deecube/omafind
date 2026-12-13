//! Markdown block, table, inline span, and citation rendering helpers.

use super::helpers::{
    push_prewrapped_spans_with_tail, wrap_inline_spans_words_with_tail, wrap_words,
};
use crate::theme::ThemePalette;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

pub(super) fn render_markdown_lines(
    out: &mut Vec<Line<'_>>,
    text: &str,
    t: &ThemePalette,
    width: usize,
) {
    render_markdown_lines_with_mode(out, text, t, width, false, 0);
}

fn trim_streaming_dangling_tail(text: &str) -> &str {
    let last_nl = text.rfind('\n').map(|p| p + 1).unwrap_or(0);
    let tail = &text[last_nl..];
    let trim = tail.trim_start();
    if matches!(
        trim,
        "#" | "##" | "###" | "####" | "-" | "*" | "`" | "``" | "```" | "**" | "_"
    ) {
        &text[..last_nl]
    } else {
        text
    }
}

fn parse_md_table_row(line: &str) -> Vec<String> {
    let mut s = line.trim();
    if let Some(rest) = s.strip_prefix('|') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('|') {
        s = rest;
    }
    s.split('|').map(|c| c.trim().to_string()).collect()
}

fn is_md_table_separator(line: &str) -> bool {
    let t = line.trim();
    if !t.starts_with('|') || !t.contains('-') {
        return false;
    }
    let cells = parse_md_table_row(t);
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')))
}

fn render_markdown_table(
    out: &mut Vec<Line<'_>>,
    rows: &[&str],
    t: &ThemePalette,
    width: usize,
) {
    let header = parse_md_table_row(rows[0]);
    let body: Vec<Vec<String>> = rows[2..].iter().map(|r| parse_md_table_row(r)).collect();
    let ncols = header
        .len()
        .max(body.iter().map(Vec::len).max().unwrap_or(0))
        .max(1);
    let mut col_w = vec![3usize; ncols];
    for (ci, cell) in header.iter().enumerate() {
        col_w[ci] = col_w[ci].max(cell.chars().count());
    }
    for row in &body {
        for (ci, cell) in row.iter().enumerate() {
            col_w[ci] = col_w[ci].max(cell.chars().count());
        }
    }
    let sep_budget = ncols.saturating_sub(1) * 3;
    let avail = width.saturating_sub(sep_budget).max(ncols * 4);
    let sum_w: usize = col_w.iter().sum();
    if sum_w > avail {
        let mut remaining = avail;
        for (i, w) in col_w.iter_mut().enumerate() {
            let scaled = if i + 1 == ncols {
                remaining.max(4)
            } else {
                ((*w * avail) / sum_w.max(1)).clamp(4, remaining.saturating_sub((ncols - i - 1) * 4))
            };
            *w = scaled;
            remaining = remaining.saturating_sub(scaled);
        }
    }

    let push_table_row = |out: &mut Vec<Line<'_>>, cells: &[String], is_hdr: bool| {
        let wrapped_cols: Vec<Vec<String>> = (0..ncols)
            .map(|ci| {
                let raw = cells.get(ci).map(String::as_str).unwrap_or("");
                if raw.is_empty() {
                    vec![String::new()]
                } else {
                    wrap_words(raw, col_w[ci])
                }
            })
            .collect();
        let row_h = wrapped_cols.iter().map(Vec::len).max().unwrap_or(1);
        let cell_style = if is_hdr {
            Style::default()
                .fg(t.fg_bright)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.fg)
        };
        let sep_style = Style::default().fg(t.border_muted);
        for sub_r in 0..row_h {
            let mut spans = Vec::with_capacity(ncols * 2);
            for (ci, lines) in wrapped_cols.iter().enumerate() {
                if ci > 0 {
                    spans.push(Span::styled(" │ ", sep_style));
                }
                let text = lines.get(sub_r).map(String::as_str).unwrap_or("");
                let pad = col_w[ci].saturating_sub(text.chars().count());
                spans.push(Span::styled(format!("{text}{}", " ".repeat(pad)), cell_style));
            }
            out.push(Line::from(spans));
        }
    };

    push_table_row(out, &header, true);
    let mut div = String::new();
    for (ci, w) in col_w.iter().enumerate() {
        if ci > 0 {
            div.push_str("─┼─");
        }
        div.push_str(&"─".repeat(*w));
    }
    out.push(Line::styled(div, Style::default().fg(t.border_muted)));
    for r in &body {
        push_table_row(out, r, false);
    }
}

pub(super) fn render_markdown_lines_with_mode(
    out: &mut Vec<Line<'_>>,
    text: &str,
    t: &ThemePalette,
    width: usize,
    streaming: bool,
    tail_reserve: usize,
) {
    let source = if streaming {
        trim_streaming_dangling_tail(text)
    } else {
        text
    };
    let lines: Vec<&str> = source.lines().collect();
    let last_idx = lines.len().saturating_sub(1);
    let mut in_code = false;
    let mut code_fence_len = 0usize;
    let mut code_lang = String::new();
    let mut code_fence_indent = 0usize;
    let mut code_lines: Vec<String> = Vec::new();

    let mut idx = 0usize;
    while idx < lines.len() {
        let raw = lines[idx];
        let is_tail = streaming && idx == last_idx;
        let trimmed_start = raw.trim_start();
        let fence_ticks = trimmed_start.bytes().take_while(|&b| b == b'`').count();
        if fence_ticks >= 3 {
            let after_fence = &trimmed_start[fence_ticks..];
            if !in_code {
                in_code = true;
                code_fence_len = fence_ticks;
                code_lang = after_fence.trim().to_string();
                code_fence_indent = raw.len() - trimmed_start.len();
                code_lines.clear();
                idx += 1;
                continue;
            } else if fence_ticks >= code_fence_len && after_fence.trim().is_empty() {
                crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
                in_code = false;
                code_fence_len = 0;
                code_lang.clear();
                code_lines.clear();
                idx += 1;
                continue;
            }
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
            idx += 1;
            continue;
        }
        if trimmed_start.starts_with('|')
            && trimmed_start.matches('|').count() >= 2
            && lines.get(idx + 1).is_some_and(|n| is_md_table_separator(n))
        {
            let mut end = idx + 2;
            while end < lines.len() {
                let nt = lines[end].trim_start();
                if nt.starts_with('|') && nt.matches('|').count() >= 2 {
                    end += 1;
                } else {
                    break;
                }
            }
            render_markdown_table(out, &lines[idx..end], t, width);
            idx = end;
            continue;
        }
        if trimmed_start == "---" || trimmed_start == "***" {
            out.push(Line::styled(
                "─".repeat(width.min(32)),
                Style::default().fg(t.border_muted),
            ));
        } else if let Some(h) = strip_markdown_heading(trimmed_start) {
            if idx > 0 && out.last().is_some_and(|l| l.width() > 0) {
                out.push(Line::raw(""));
            }
            let heading_spans: Vec<Span<'static>> =
                parse_inline_markdown(h, t, is_tail)
                    .into_iter()
                    .map(|sp| {
                        Span::styled(
                            sp.content,
                            sp.style.fg(t.fg_bright).add_modifier(Modifier::BOLD),
                        )
                    })
                    .collect();
            let row_tail = if is_tail { tail_reserve } else { 0 };
            push_prewrapped_spans_with_tail(out, heading_spans, width, 0, row_tail);
        } else if trimmed_start == ">" || trimmed_start.starts_with("> ") {
            let quote = trimmed_start.strip_prefix("> ").unwrap_or("");
            let indent: &'static str = if raw.starts_with("  ") { "  " } else { "" };
            let prefix_w = indent.len() + 2;
            if quote.trim().is_empty() {
                out.push(Line::from(vec![
                    Span::raw(indent),
                    Span::styled("▎ ", Style::default().fg(t.border_muted)),
                ]));
            } else {
                let q_spans: Vec<Span<'static>> =
                    parse_inline_markdown(quote, t, is_tail)
                        .into_iter()
                        .map(|sp| Span::styled(sp.content, sp.style.fg(t.fg_dim)))
                        .collect();
                let row_tail = if is_tail { tail_reserve } else { 0 };
                for row in wrap_inline_spans_words_with_tail(
                    q_spans,
                    width.saturating_sub(prefix_w).max(10),
                    0,
                    row_tail,
                ) {
                    let mut line_spans = vec![
                        Span::raw(indent),
                        Span::styled("▎ ", Style::default().fg(t.border_muted)),
                    ];
                    line_spans.extend(row);
                    out.push(Line::from(line_spans));
                }
            }
        } else if let Some(item) = trimmed_start
            .strip_prefix("- ")
            .or_else(|| trimmed_start.strip_prefix("* "))
            .or_else(|| trimmed_start.strip_prefix("• "))
            .or_else(|| trimmed_start.strip_prefix("▪ "))
        {
            let indent_spaces = (raw.len() - trimmed_start.len()).min(6);
            let pad = " ".repeat(indent_spaces);
            let row_tail = if is_tail { tail_reserve } else { 0 };
            if let Some((num_prefix, rest)) = parse_numbered_list_item(item.trim_start()) {
                let bullet = format!("{num_prefix} ");
                let hang = indent_spaces + bullet.len();
                let mut spans = vec![
                    Span::raw(pad),
                    Span::styled(bullet, Style::default().fg(t.accent)),
                ];
                spans.extend(parse_inline_markdown(rest, t, is_tail));
                push_prewrapped_spans_with_tail(out, spans, width, hang, row_tail);
            } else {
                let mut spans = vec![
                    Span::raw(pad),
                    Span::styled("• ", Style::default().fg(t.accent)),
                ];
                spans.extend(parse_inline_markdown(item.trim_start(), t, is_tail));
                push_prewrapped_spans_with_tail(out, spans, width, indent_spaces + 2, row_tail);
            }
        } else if let Some((num_prefix, rest)) = parse_numbered_list_item(trimmed_start) {
            let indent_spaces = (raw.len() - trimmed_start.len()).min(6);
            let pad = " ".repeat(indent_spaces);
            let bullet = format!("{num_prefix} ");
            let hang = indent_spaces + bullet.len();
            let row_tail = if is_tail { tail_reserve } else { 0 };
            let mut spans = vec![
                Span::raw(pad),
                Span::styled(bullet, Style::default().fg(t.accent)),
            ];
            spans.extend(parse_inline_markdown(rest, t, is_tail));
            push_prewrapped_spans_with_tail(out, spans, width, hang, row_tail);
        } else {
            if trimmed_start.is_empty() && out.last().is_some_and(|l| l.width() == 0) {
                idx += 1;
                continue;
            }
            if trimmed_start.is_empty() {
                out.push(Line::raw(""));
            } else {
                let row_tail = if is_tail { tail_reserve } else { 0 };
                push_prewrapped_spans_with_tail(
                    out,
                    parse_inline_markdown(raw, t, is_tail),
                    width,
                    0,
                    row_tail,
                );
            }
        }
        idx += 1;
    }

    // Flush live unclosed code blocks cleanly while tokens are still streaming.
    if in_code && !code_lines.is_empty() {
        crate::code_render::render_code_block(out, &code_lang, &code_lines, t, width);
    }
}

fn strip_markdown_heading(trimmed_start: &str) -> Option<&str> {
    let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && trimmed_start[hashes..].starts_with(' ') {
        Some(trimmed_start[hashes + 1..].trim())
    } else {
        None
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

fn is_citation_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 2 || bytes.len() > 5 {
        return false;
    }
    let letters = bytes.iter().take_while(|b| b.is_ascii_uppercase()).count();
    if !(1..=2).contains(&letters) || letters == bytes.len() {
        return false;
    }
    let suffix = &tok[letters..];
    suffix == "N" || suffix.bytes().all(|b| b.is_ascii_digit())
}

fn find_next_citation(s: &str) -> Option<(usize, usize)> {
    let mut from = 0usize;
    while let Some(rel) = s[from..].find('[') {
        let open = from + rel;
        let prev_ok = open == 0
            || s[..open]
                .chars()
                .next_back()
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        if prev_ok {
            if let Some(close_rel) = s[open + 1..].find(']').filter(|&c| (2..=5).contains(&c)) {
                let inner = &s[open + 1..open + 1 + close_rel];
                let after = &s[open + 2 + close_rel..];
                if !after.starts_with('(') && is_citation_token(inner) {
                    return Some((open, close_rel + 2));
                }
            }
        }
        from = open + 1;
    }
    None
}

fn parse_inline_markdown(
    line: &str,
    t: &ThemePalette,
    provisional_unclosed: bool,
) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let next_bold = rest.find("**");
        let next_code = rest.find('`');
        let next_italic = rest
            .char_indices()
            .find(|&(i, c)| {
                if (c != '*' && c != '_') || (c == '*' && rest[i..].starts_with("**")) {
                    return false;
                }
                let prev_ok = i == 0
                    || rest[..i]
                        .chars()
                        .next_back()
                        .is_some_and(|p| p.is_whitespace() || matches!(p, '(' | '[' | '"'));
                let next_ok = rest[i + 1..]
                    .chars()
                    .next()
                    .is_some_and(|n| !n.is_whitespace() && n != '.' && n != '/' && n != c);
                prev_ok && next_ok
            })
            .map(|(i, _)| i);
        let next_cite = find_next_citation(rest);

        // Pick whichever inline marker comes earliest in `rest`.
        let mut earliest: Option<(usize, u8)> = None;
        for (pos, kind) in [
            (next_bold, 0u8),
            (next_code, 1u8),
            (next_italic, 2u8),
            (next_cite.map(|(p, _)| p), 3u8),
        ] {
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
                } else if provisional_unclosed {
                    if !after.is_empty() {
                        spans.push(Span::styled(
                            after.to_string(),
                            Style::default()
                                .fg(t.fg_bright)
                                .add_modifier(Modifier::BOLD),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(rest[b..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((c, 1)) => {
                if c > 0 {
                    spans.push(Span::styled(rest[..c].to_string(), Style::default().fg(t.fg)));
                }
                let tick_len = rest[c..].bytes().take_while(|&b| b == b'`').count();
                let delim = &rest[c..c + tick_len];
                let after = &rest[c + tick_len..];
                if let Some(end) = after.find(delim) {
                    spans.push(Span::styled(
                        after[..end].trim().to_string(),
                        Style::default().fg(t.accent).bg(t.bg_surface),
                    ));
                    rest = &after[end + tick_len..];
                } else if provisional_unclosed {
                    let body = after.trim_start();
                    if !body.is_empty() {
                        spans.push(Span::styled(
                            body.to_string(),
                            Style::default().fg(t.accent).bg(t.bg_surface),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(rest[c..].to_string(), Style::default().fg(t.fg)));
                    break;
                }
            }
            Some((it, 2)) => {
                if it > 0 {
                    spans.push(Span::styled(rest[..it].to_string(), Style::default().fg(t.fg)));
                }
                let delim_ch = rest.as_bytes()[it] as char;
                let after = &rest[it + 1..];
                let close_pos = after.char_indices().find(|&(j, ch)| {
                    if ch != delim_ch || j == 0 {
                        return false;
                    }
                    let tail = &after[j + 1..];
                    tail.is_empty()
                        || tail
                            .chars()
                            .next()
                            .is_some_and(|n| n.is_whitespace() || matches!(n, ')' | ']' | '.' | ',' | ';' | ':'))
                });
                if let Some((end, _)) = close_pos {
                    spans.push(Span::styled(
                        after[..end].to_string(),
                        Style::default()
                            .fg(t.fg_dim)
                            .add_modifier(Modifier::ITALIC),
                    ));
                    rest = &after[end + 1..];
                } else if provisional_unclosed {
                    if !after.is_empty() {
                        spans.push(Span::styled(
                            after.to_string(),
                            Style::default()
                                .fg(t.fg_dim)
                                .add_modifier(Modifier::ITALIC),
                        ));
                    }
                    break;
                } else {
                    spans.push(Span::styled(
                        rest[it..it + 1].to_string(),
                        Style::default().fg(t.fg),
                    ));
                    rest = &rest[it + 1..];
                }
            }
            Some((cp, 3)) => {
                let len = next_cite.map(|(_, l)| l).unwrap_or(0);
                if cp > 0 {
                    spans.push(Span::styled(rest[..cp].to_string(), Style::default().fg(t.fg)));
                }
                spans.push(Span::styled(
                    rest[cp..cp + len].to_string(),
                    Style::default().fg(t.cyan),
                ));
                rest = &rest[cp + len..];
            }
            _ => {
                spans.push(Span::styled(rest.to_string(), Style::default().fg(t.fg)));
                break;
            }
        }
    }
    spans
}
