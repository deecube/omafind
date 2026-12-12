//! Deterministic CommonMark / GitHub-Flavored Markdown -> WhatsApp native formatting converter.
//!
//! WhatsApp supports only a strict subset of lightweight markup:
//! - `*bold*` (single `*`, no space immediately inside `*`)
//! - `_italic_` (single `_`, no space immediately inside `_`)
//! - `~strikethrough~` (single `~`)
//! - `` `inline code` `` and ```` ```\ncode block\n``` ```` (NO language tag after ```` ``` ````!)
//! - `> blockquote` and clean bullet/numbered lists
//!
//! Standard LLM Markdown (`**bold**`, `*italic*`, `### Heading`, `[Label](url)`, ```` ```rust ````,
//! `| Col A | Col B |` pipe tables, `- [x]` checkboxes, `---` rules) otherwise leaks raw syntax
//! or wraps horribly on narrow mobile viewports. This module converts Markdown into clean, native
//! WhatsApp typography in a single deterministic pass while keeping code spans verbatim.

/// Compact horizontal rule sized so narrow mobile viewports never wrap it onto two lines.
pub const WA_DIVIDER: &str = "────────────";

/// Converts CommonMark / GFM text into clean native WhatsApp markup.
pub fn markdown_to_whatsapp(input: &str) -> String {
    if input.trim().is_empty() {
        return String::new();
    }

    let normalized = input.replace("\r\n", "\n");
    let raw_lines: Vec<&str> = normalized.lines().collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(raw_lines.len());

    let mut i = 0usize;
    let mut in_fence = false;
    let mut fence_marker = "```";

    while i < raw_lines.len() {
        let line = raw_lines[i];
        let trimmed_start = line.trim_start();

        // 1. Fenced code blocks (` ```lang ` or ` ~~~lang `) -> strip language tag & preserve body verbatim.
        if !in_fence {
            if let Some(marker) = detect_fence_open(trimmed_start) {
                in_fence = true;
                fence_marker = marker;
                out_lines.push("```".to_string());
                i += 1;
                continue;
            }
        } else {
            if is_fence_close(trimmed_start, fence_marker) {
                in_fence = false;
                out_lines.push("```".to_string());
            } else {
                out_lines.push(line.to_string());
            }
            i += 1;
            continue;
        }

        // 2. Markdown pipe table block (`| H1 | H2 |\n|---|---|\n| V1 | V2 |`) -> mobile-friendly cards.
        if is_table_row(trimmed_start)
            && i + 1 < raw_lines.len()
            && is_table_separator_row(raw_lines[i + 1].trim())
        {
            let headers = split_table_cells(trimmed_start);
            i += 2; // skip header + separator
            let mut rows: Vec<Vec<String>> = Vec::new();
            while i < raw_lines.len() && is_table_row(raw_lines[i].trim_start()) {
                let row_trim = raw_lines[i].trim();
                if !is_table_separator_row(row_trim) {
                    rows.push(split_table_cells(row_trim));
                }
                i += 1;
            }
            render_table_for_whatsapp(&headers, &rows, &mut out_lines);
            continue;
        }

        // 3. Horizontal rules (`---`, `***`, `___`, `───`)
        if is_horizontal_rule(trimmed_start) {
            out_lines.push(WA_DIVIDER.to_string());
            i += 1;
            continue;
        }

        // 4. ATX Headings (`# Title` .. `###### Subheading`) -> blank line + `*Title*`
        if let Some(heading_body) = strip_atx_heading(trimmed_start) {
            if out_lines
                .last()
                .is_some_and(|prev| !prev.trim().is_empty() && prev.trim() != WA_DIVIDER)
            {
                out_lines.push(String::new());
            }
            let formatted = convert_inline_markdown_to_wa(heading_body.trim());
            let bold_heading = wrap_wa_bold(&formatted);
            if !bold_heading.is_empty() {
                out_lines.push(bold_heading);
            }
            i += 1;
            continue;
        }

        // 5. Blockquotes (`> quote`)
        if let Some(rest) = trimmed_start.strip_prefix('>') {
            let body = rest.strip_prefix(' ').unwrap_or(rest);
            out_lines.push(format!("> {}", convert_inline_markdown_to_wa(body)));
            i += 1;
            continue;
        }

        // 6. Task checkboxes & unordered / ordered list items
        let indent_spaces = line.len() - trimmed_start.len();
        if let Some(list_line) = convert_list_item(trimmed_start, indent_spaces) {
            out_lines.push(list_line);
            i += 1;
            continue;
        }

        // 7. Standard paragraph line
        out_lines.push(convert_inline_markdown_to_wa(line.trim_end()));
        i += 1;
    }

    if in_fence {
        out_lines.push("```".to_string());
    }

    collapse_blank_lines(&out_lines)
}

fn detect_fence_open(trimmed_start: &str) -> Option<&'static str> {
    if let Some(after) = trimmed_start.strip_prefix("```") {
        (!after.contains("```")).then_some("```")
    } else if let Some(after) = trimmed_start.strip_prefix("~~~") {
        (!after.contains("~~~")).then_some("~~~")
    } else {
        None
    }
}

fn is_fence_close(trimmed_start: &str, marker: &str) -> bool {
    trimmed_start
        .strip_prefix(marker)
        .is_some_and(|rest| rest.trim().is_empty())
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let t = trimmed.trim();
    if t.chars().count() < 3 {
        return false;
    }
    for ch in ['-', '*', '_', '─', '━'] {
        if t.chars().all(|c| c == ch || c == ' ') && t.chars().filter(|&c| c == ch).count() >= 3 {
            return true;
        }
    }
    false
}

fn strip_atx_heading(trimmed_start: &str) -> Option<&str> {
    let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let after = &trimmed_start[hashes..];
        if after.starts_with(' ') || after.starts_with('\t') {
            return Some(after.trim().trim_end_matches('#').trim());
        }
    }
    None
}

fn strip_outer_strong(s: &str) -> &str {
    if s.len() >= 4
        && ((s.starts_with("**") && s.ends_with("**") && !s[2..s.len() - 2].contains("**"))
            || (s.starts_with("__") && s.ends_with("__") && !s[2..s.len() - 2].contains("__")))
    {
        s[2..s.len() - 2].trim()
    } else {
        s
    }
}

fn convert_list_item(trimmed_start: &str, indent_spaces: usize) -> Option<String> {
    // Task checkboxes (`- [x] `, `- [ ] `, `* [x] `)
    for prefix in ["- ", "* ", "+ "] {
        if let Some(after_bullet) = trimmed_start.strip_prefix(prefix) {
            let sub_indent = if indent_spaces >= 2 { "  " } else { "" };
            if let Some(task) = after_bullet
                .strip_prefix("[x] ")
                .or_else(|| after_bullet.strip_prefix("[X] "))
            {
                return Some(format!(
                    "{sub_indent}☑ {}",
                    convert_inline_markdown_to_wa(task.trim_end())
                ));
            }
            if let Some(task) = after_bullet.strip_prefix("[ ] ") {
                return Some(format!(
                    "{sub_indent}☐ {}",
                    convert_inline_markdown_to_wa(task.trim_end())
                ));
            }
            let bullet = if indent_spaces >= 2 { "  ◦" } else { "•" };
            return Some(format!(
                "{bullet} {}",
                convert_inline_markdown_to_wa(after_bullet.trim_end())
            ));
        }
    }

    // Existing `• ` bullet lines
    if let Some(after) = trimmed_start.strip_prefix("• ") {
        let sub_indent = if indent_spaces >= 2 { "  " } else { "" };
        return Some(format!(
            "{sub_indent}• {}",
            convert_inline_markdown_to_wa(after.trim_end())
        ));
    }

    // Numbered list (`1. item`, `12) item`)
    let digits = trimmed_start
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if (1..=3).contains(&digits) {
        let rest = &trimmed_start[digits..];
        if let Some(after_sep) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            let num = &trimmed_start[..digits];
            let sub_indent = if indent_spaces >= 2 { "  " } else { "" };
            return Some(format!(
                "{sub_indent}{num}. {}",
                convert_inline_markdown_to_wa(after_sep.trim_end())
            ));
        }
    }

    None
}

fn is_table_row(trimmed: &str) -> bool {
    trimmed
        .trim()
        .strip_prefix('|')
        .is_some_and(|after| after.len() >= 2 && after.contains('|'))
}

fn is_table_separator_row(trimmed: &str) -> bool {
    if !is_table_row(trimmed) {
        return false;
    }
    let cells = split_table_cells(trimmed);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let t = c.trim();
            !t.is_empty()
                && t.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
                && t.chars().any(|ch| ch == '-')
        })
}

fn split_table_cells(trimmed: &str) -> Vec<String> {
    let mut s = trimmed.trim();
    if let Some(r) = s.strip_prefix('|') {
        s = r;
    }
    if let Some(r) = s.strip_suffix('|') {
        if !r.ends_with('\\') {
            s = r;
        }
    }
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && chars.peek() == Some(&'|') {
            cur.push('|');
            chars.next();
        } else if ch == '|' {
            cells.push(replace_html_br(&cur).trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    cells.push(replace_html_br(&cur).trim().to_string());
    cells
}

fn replace_html_br(s: &str) -> String {
    let mut out = s.to_string();
    for tag in ["<br/>", "<br />", "<br>", "<BR/>", "<BR>"] {
        if out.contains(tag) {
            out = out.replace(tag, " · ");
        }
    }
    out
}

fn render_table_for_whatsapp(
    headers: &[String],
    rows: &[Vec<String>],
    out_lines: &mut Vec<String>,
) {
    if rows.is_empty() {
        return;
    }
    let clean_headers: Vec<String> = headers
        .iter()
        .map(|h| {
            strip_paired_wa_bold_outside_code(&convert_inline_markdown_to_wa(h.trim()))
                .trim()
                .to_string()
        })
        .collect();

    for row in rows {
        if row.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let formatted_cells: Vec<String> = row
            .iter()
            .map(|c| convert_inline_markdown_to_wa(strip_outer_strong(c.trim())))
            .collect();

        let first_bold = formatted_cells
            .first()
            .map(|s| wrap_wa_bold(s))
            .unwrap_or_default();

        if formatted_cells.len() == 2 {
            let second_val = formatted_cells[1].trim();
            if !first_bold.is_empty() && !second_val.is_empty() {
                out_lines.push(format!("• {first_bold}: {second_val}"));
                continue;
            }
        }

        if !first_bold.is_empty() {
            out_lines.push(format!("• {first_bold}"));
        }
        let mut details = Vec::new();
        for (col_idx, val) in formatted_cells.iter().enumerate().skip(1) {
            let v = val.trim();
            if v.is_empty() || v == "-" || v == "—" {
                continue;
            }
            let hdr = clean_headers
                .get(col_idx)
                .map(String::as_str)
                .filter(|h| !h.is_empty());
            match hdr {
                Some(h) => details.push(format!("_{h}_: {v}")),
                None => details.push(v.to_string()),
            }
        }
        if !details.is_empty() {
            out_lines.push(format!("  {}", details.join(" · ")));
        }
    }
}

/// Converts inline Markdown (`**bold**`, `*italic*`, `~~strike~~`, `` `code` ``, `[label](url)`)
/// to native WhatsApp inline syntax in a single left-to-right pass.
pub fn convert_inline_markdown_to_wa(input: &str) -> String {
    let cleaned_br = replace_html_br(input);
    let s = cleaned_br.as_str();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0usize;
    let mut prev_char: Option<char> = None;

    while i < bytes.len() {
        let rest = &s[i..];

        // 1. Inline code span (`` `...` `` or ```` ``...`` ````) — copy verbatim!
        if bytes[i] == b'`' {
            let tick_len = rest.bytes().take_while(|&b| b == b'`').count();
            let delim = &rest[..tick_len];
            let after_open = &rest[tick_len..];
            if let Some(rel_end) = after_open.find(delim) {
                let total_len = tick_len + rel_end + tick_len;
                let span = &rest[..total_len];
                out.push_str(span);
                prev_char = Some('`');
                i += total_len;
                continue;
            }
        }

        // 2. Autolink `<https://...>` -> bare `https://...`
        if bytes[i] == b'<'
            && (rest.starts_with("<https://")
                || rest.starts_with("<http://")
                || rest.starts_with("<mailto:"))
        {
            if let Some(gt) = rest.find('>') {
                let inner = rest[1..gt].trim();
                let clean = inner.strip_prefix("mailto:").unwrap_or(inner);
                out.push_str(clean);
                prev_char = clean.chars().next_back();
                i += gt + 1;
                continue;
            }
        }

        // 3. Markdown image `![alt](url)` or link `[label](url)`
        if bytes[i] == b'!' && rest.starts_with("![") {
            if let Some((alt, url, consumed)) = parse_markdown_link(&rest[1..]) {
                let alt_clean = strip_outer_strong(alt.trim()).trim_matches('*').trim();
                let rendered = if alt_clean.is_empty() {
                    url.to_string()
                } else {
                    format!("*{alt_clean}* — {url}")
                };
                prev_char = rendered.chars().next_back();
                out.push_str(&rendered);
                i += 1 + consumed;
                continue;
            }
        }
        if bytes[i] == b'[' {
            if let Some((label, url, consumed)) = parse_markdown_link(rest) {
                let rendered = format_wa_link(label, url);
                prev_char = rendered.chars().next_back();
                out.push_str(&rendered);
                i += consumed;
                continue;
            }
        }

        // 4. Bold + Italic `***text***` or `___text___` -> `*_text_*`
        if rest.starts_with("***") || rest.starts_with("___") {
            let delim = &rest[..3];
            let after = &rest[3..];
            if let Some(end) = find_closing_delim(after, delim) {
                let inner = convert_inline_markdown_to_wa(after[..end].trim());
                if !inner.is_empty() {
                    out.push_str("*_");
                    out.push_str(&inner);
                    out.push_str("_*");
                    prev_char = Some('*');
                    i += 3 + end + 3;
                    continue;
                }
            }
        }

        // 5. Bold `**text**` or `__text__` -> `*text*`
        if rest.starts_with("**") || (rest.starts_with("__") && is_left_flanking_boundary(prev_char))
        {
            let delim = &rest[..2];
            let after = &rest[2..];
            if let Some(end) = find_closing_delim(after, delim) {
                let inner_raw = after[..end].trim();
                if !inner_raw.is_empty() {
                    let inner = convert_inline_markdown_to_wa(inner_raw);
                    let bolded = wrap_wa_bold(&inner);
                    if !bolded.is_empty() {
                        prev_char = bolded.chars().next_back();
                        out.push_str(&bolded);
                        i += 2 + end + 2;
                        continue;
                    }
                }
            }
        }

        // 6. Strikethrough `~~text~~` -> `~text~`
        if let Some(after) = rest.strip_prefix("~~") {
            if let Some(end) = find_closing_delim(after, "~~") {
                let inner_raw = after[..end].trim();
                if !inner_raw.is_empty() {
                    let inner = convert_inline_markdown_to_wa(inner_raw);
                    out.push('~');
                    out.push_str(&inner);
                    out.push('~');
                    prev_char = Some('~');
                    i += 2 + end + 2;
                    continue;
                }
            }
        }

        // 7. Single-asterisk Italic `*text*` -> `_text_`
        //    Wait: preserve intentional WhatsApp bold on `*◆ omafind*` or when already native!
        //    For standard Markdown `*italic*` (left-flanking boundary, non-space after `*`,
        //    matching single `*` before newline, not `**`), convert to `_italic_` UNLESS the
        //    span starts with `◆` (`*◆ omafind*`), which is intentional WhatsApp bold!
        if bytes[i] == b'*' && !rest.starts_with("**") && is_left_flanking_boundary(prev_char) {
            let after = &rest[1..];
            if after
                .chars()
                .next()
                .is_some_and(|c| !c.is_whitespace() && c != '*')
            {
                if let Some(end) = find_single_star_close(after) {
                    let inner_raw = &after[..end];
                    if inner_raw.starts_with('◆') {
                        out.push('*');
                        out.push_str(inner_raw);
                        out.push('*');
                        prev_char = Some('*');
                    } else {
                        let inner = convert_inline_markdown_to_wa(inner_raw.trim());
                        out.push('_');
                        out.push_str(&inner);
                        out.push('_');
                        prev_char = Some('_');
                    }
                    i += 1 + end + 1;
                    continue;
                }
            }
        }

        // 8. Regular character advance
        let ch = rest.chars().next().expect("i < bytes.len()");
        out.push(ch);
        prev_char = Some(ch);
        i += ch.len_utf8();
    }

    out
}

fn is_left_flanking_boundary(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(c) => c.is_whitespace() || matches!(c, '(' | '[' | '{' | '"' | '\'' | '—' | '–' | ':' | '/'),
    }
}

/// Finds `delim` (`**`, `__`, `***`, `~~`) on the same line without crossing unclosed backticks.
fn find_closing_delim(s: &str, delim: &str) -> Option<usize> {
    let mut i = 0usize;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return None;
        }
        if bytes[i] == b'`' {
            let ticks = s[i..].bytes().take_while(|&b| b == b'`').count();
            let d = &s[i..i + ticks];
            if let Some(close) = s[i + ticks..].find(d) {
                i += ticks + close + ticks;
                continue;
            }
            return None;
        }
        if s[i..].starts_with(delim) {
            return Some(i);
        }
        let ch = s[i..].chars().next()?;
        i += ch.len_utf8();
    }
    None
}

/// Finds a matching single `*` (not `**`) preceded by non-whitespace and not followed by alphanumeric word continuation.
fn find_single_star_close(after_open: &str) -> Option<usize> {
    let bytes = after_open.as_bytes();
    let mut i = 0usize;
    let mut prev: Option<char> = None;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return None;
        }
        if bytes[i] == b'`' {
            let ticks = after_open[i..].bytes().take_while(|&b| b == b'`').count();
            let d = &after_open[i..i + ticks];
            if let Some(close) = after_open[i + ticks..].find(d) {
                prev = Some('`');
                i += ticks + close + ticks;
                continue;
            }
            return None;
        }
        if after_open[i..].starts_with("**") {
            let ch = '*';
            prev = Some(ch);
            i += 2;
            continue;
        }
        if bytes[i] == b'*' {
            let prev_ok = prev.is_some_and(|p| !p.is_whitespace());
            let next_ok = after_open[i + 1..]
                .chars()
                .next()
                .is_none_or(|n| !n.is_alphanumeric());
            if prev_ok && next_ok {
                return Some(i);
            }
        }
        let ch = after_open[i..].chars().next()?;
        prev = Some(ch);
        i += ch.len_utf8();
    }
    None
}

/// Parses `[label](url)` with balanced parentheses support inside `url` (e.g. Wikipedia links).
fn parse_markdown_link(s: &str) -> Option<(&str, &str, usize)> {
    if !s.starts_with('[') {
        return None;
    }
    let mut idx = 1usize;
    let bytes = s.as_bytes();
    let mut bracket_depth = 1usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\n' => return None,
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        let ch = s[idx..].chars().next()?;
        idx += ch.len_utf8();
    }
    if bracket_depth != 0 || idx + 1 >= bytes.len() || bytes[idx + 1] != b'(' {
        return None;
    }
    let label = &s[1..idx];
    let url_start = idx + 2;
    let mut u_idx = url_start;
    let mut paren_depth = 1usize;
    while u_idx < bytes.len() {
        match bytes[u_idx] {
            b'\n' | b' ' | b'\t' if paren_depth == 1 => {
                // Optional markdown link title `[lbl](url "title")`: stop URL before space and advance to `)`.
                let url = s[url_start..u_idx].trim();
                let close_rel = s[u_idx..].find(')')?;
                if s[u_idx..u_idx + close_rel].contains('\n') {
                    return None;
                }
                if url.is_empty() {
                    return None;
                }
                return Some((label, url, u_idx + close_rel + 1));
            }
            b'(' => paren_depth += 1,
            b')' => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    let url = s[url_start..u_idx].trim();
                    if url.is_empty() {
                        return None;
                    }
                    return Some((label, url, u_idx + 1));
                }
            }
            _ => {}
        }
        let ch = s[u_idx..].chars().next()?;
        u_idx += ch.len_utf8();
    }
    None
}

fn format_wa_link(raw_label: &str, raw_url: &str) -> String {
    let url = raw_url.strip_prefix("mailto:").unwrap_or(raw_url).trim();
    let label_clean =
        strip_paired_wa_bold_outside_code(&convert_inline_markdown_to_wa(raw_label.trim()))
            .trim_matches('_')
            .trim()
            .to_string();

    if label_clean.is_empty() {
        return url.to_string();
    }
    let url_no_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url)
        .trim_end_matches('/');
    let lbl_no_scheme = label_clean
        .strip_prefix("https://")
        .or_else(|| label_clean.strip_prefix("http://"))
        .unwrap_or(&label_clean)
        .trim_end_matches('/');

    if label_clean.eq_ignore_ascii_case(url)
        || lbl_no_scheme.eq_ignore_ascii_case(url_no_scheme)
    {
        url.to_string()
    } else {
        // Space-delimited bare URL (never wrapped in `(...)`) so iOS/Android/Web WhatsApp
        // auto-links the full URL cleanly without trailing `)` corruption!
        format!("*{label_clean}* — {url}")
    }
}

/// Strips paired WhatsApp `*bold*` markers outside inline backtick spans so an outer `*...*`
/// wrapper never collides with nested `*...*` spans.
fn strip_paired_wa_bold_outside_code(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut prev_char: Option<char> = None;

    while i < bytes.len() {
        let rest = &s[i..];
        if bytes[i] == b'`' {
            let ticks = rest.bytes().take_while(|&b| b == b'`').count();
            let delim = &rest[..ticks];
            if let Some(close) = rest[ticks..].find(delim) {
                let total = ticks + close + ticks;
                out.push_str(&rest[..total]);
                prev_char = Some('`');
                i += total;
                continue;
            }
        }
        if bytes[i] == b'*' && !rest.starts_with("**") && is_left_flanking_boundary(prev_char) {
            let after = &rest[1..];
            if after
                .chars()
                .next()
                .is_some_and(|c| !c.is_whitespace() && c != '*')
            {
                if let Some(end) = find_single_star_close(after) {
                    let inner = &after[..end];
                    out.push_str(inner);
                    prev_char = inner.chars().next_back();
                    i += 1 + end + 1;
                    continue;
                }
            }
        }
        let ch = rest.chars().next().expect("i < bytes.len()");
        out.push(ch);
        prev_char = Some(ch);
        i += ch.len_utf8();
    }
    out
}

/// Wraps already-inline-converted WhatsApp text in `*...*` bold, flattening any nested `*...*`
/// spans and keeping trailing bare URLs outside `*...*` so mobile link auto-detection stays clean.
fn wrap_wa_bold(formatted_inner: &str) -> String {
    let stripped = strip_paired_wa_bold_outside_code(formatted_inner.trim());
    let clean = stripped.trim();
    if clean.is_empty() {
        return String::new();
    }
    if (clean.starts_with("https://") || clean.starts_with("http://"))
        && !clean.chars().any(char::is_whitespace)
    {
        return clean.to_string();
    }
    for (connector, scheme) in [
        (" — ", "https://"),
        (" — ", "http://"),
        (" ", "https://"),
        (" ", "http://"),
    ] {
        let pat = format!("{connector}{scheme}");
        if let Some(pos) = clean.rfind(&pat) {
            let tail_url = &clean[pos + connector.len()..];
            if !tail_url.chars().any(char::is_whitespace) {
                let head = clean[..pos].trim();
                if !head.is_empty() {
                    return format!("*{head}*{connector}{tail_url}");
                }
            }
        }
    }
    format!("*{clean}*")
}

fn collapse_blank_lines(lines: &[String]) -> String {
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    let mut prev_blank = true; // trim leading blank lines
    for line in lines {
        let trimmed_end = line.trim_end();
        if trimmed_end.is_empty() {
            if !prev_blank {
                out.push("");
                prev_blank = true;
            }
        } else {
            out.push(trimmed_end);
            prev_blank = false;
        }
    }
    while out.last() == Some(&"") {
        out.pop();
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_headings_bold_italic_strike_and_preserves_math_and_snake_case() {
        let md = "\
# Main **Summary**
Here is **bold text**, *italic text*, ***both***, and ~~old value~~.
Math 3 * 4 = 12 and identifier `foo_bar` or my_var_name stay intact.";
        let wa = markdown_to_whatsapp(md);
        assert!(wa.starts_with("*Main Summary*\n"));
        assert!(wa.contains("*bold text*"));
        assert!(wa.contains("_italic text_"));
        assert!(wa.contains("*_both_*"));
        assert!(wa.contains("~old value~"));
        assert!(wa.contains("3 * 4 = 12"));
        assert!(wa.contains("my_var_name"));
    }

    #[test]
    fn strips_code_fence_language_tags_and_protects_code_interiors() {
        let md = "\
Run this:
```rust
fn main() {
    let x = \"**do not touch** [link](https://a.b)\";
}
```
And inline `**also_untouched**`.";
        let wa = markdown_to_whatsapp(md);
        assert!(
            wa.contains("```\nfn main()"),
            "Fence language tag `rust` must be stripped for WhatsApp: {wa}"
        );
        assert!(wa.contains("\"**do not touch** [link](https://a.b)\""));
        assert!(wa.contains("`**also_untouched**`"));
    }

    #[test]
    fn formats_links_and_pipe_tables_cleanly_for_mobile_screens() {
        let md = "\
### Portal [KIRAN](https://kiran.example.org)
Check [Merck Access Program](https://www.merckaccessprogram.com/keytruda/) or [https://example.org](https://example.org).

| Field | Value | Notes |
| --- | --- | --- |
| **Helpline** | 1800-555-0199 | Toll-free |
| **Status** | Approved | - |
";
        let wa = markdown_to_whatsapp(md);
        assert!(wa.contains("*Portal KIRAN* — https://kiran.example.org"));
        assert!(wa.contains("*Merck Access Program* — https://www.merckaccessprogram.com/keytruda/"));
        assert!(
            !wa.contains("*https://example.org*"),
            "Redundant URL label should collapse to bare URL: {wa}"
        );
        assert!(wa.contains("• *Helpline*\n  _Value_: 1800-555-0199 · _Notes_: Toll-free"));
        assert!(wa.contains("• *Status*\n  _Value_: Approved"));
    }

    #[test]
    fn converts_lists_checkboxes_and_preserves_command_centre_swipe_markers() {
        let bubble = "\
*◆ omafind* · local [9f3c12a0] · qwen2.5:3b · 1.4s
### Eligibility Details
- [x] Prescription submitted
- [ ] Call **KIRAN Helpline**
  * Ask about *cycle 4*

---
Chat Session: `9f3c12a0` · turn 1 · reply directly to follow up";
        let wa = markdown_to_whatsapp(bubble);
        assert!(wa.starts_with("*◆ omafind* · local [9f3c12a0]"));
        assert!(wa.contains("*Eligibility Details*"));
        assert!(wa.contains("☑ Prescription submitted"));
        assert!(wa.contains("☐ Call *KIRAN Helpline*"));
        assert!(wa.contains("  ◦ Ask about _cycle 4_"));
        assert!(wa.contains(WA_DIVIDER));
        assert!(wa.contains("Chat Session: `9f3c12a0`"));
    }
}
