//! Clean, zero-dependency syntax-highlighted code block renderer for `omafind-tui`.
//!
//! Renders fenced code blocks as uniform-width, recessed true-color panels (`bg_dark`) with:
//! - Architectural left rail (`▎`) + subtle language header hairline (no jagged line highlights)
//! - First-class POSIX/Bash/Zsh shell syntax highlighting (shebangs, comments, keywords,
//!   commands, flags, strings with `$VAR` interpolation, env assignments, pipes & redirections)
//! - Lightweight generic highlighting for Rust/Python/JSON/TOML/YAML/SQL
//! - Smart word/token soft-wrapping inside the panel so long shell pipelines stay cleanly aligned
//!   inside the left rail and copy-paste cleanly without line-number clutter.

use crate::theme::ThemePalette;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

const SHELL_LANGS: &[&str] = &[
    "sh", "bash", "zsh", "shell", "fish", "console", "terminal", "shellsession", "posix",
];

const SHELL_KEYWORDS: &[&str] = &[
    "if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while", "until", "case",
    "esac", "function", "return", "exit", "export", "local", "readonly", "declare", "typeset",
    "unset", "set", "shopt", "source", "eval", "exec", "trap", "shift", "break", "continue",
    "select", "time", "coproc",
];

const SHELL_PREFIX_CMDS: &[&str] = &["sudo", "doas", "env", "nohup", "command", "builtin", "xargs"];

const SHELL_HEURISTIC_HEADS: &[&str] = &[
    "cd", "ls", "cat", "grep", "rg", "fd", "find", "sed", "awk", "echo", "printf", "export",
    "chmod", "chown", "mkdir", "rm", "cp", "mv", "ln", "tar", "curl", "wget", "git", "cargo",
    "rustc", "npm", "pnpm", "bun", "python", "python3", "pip", "uv", "docker", "podman",
    "kubectl", "systemctl", "journalctl", "hyprctl", "omafind", "omarchy", "pacman", "yay",
    "paru", "sudo", "ssh", "scp", "rsync", "tmux", "nvim", "vim", "make", "cmake", "just", "nix",
];

const GENERIC_KEYWORDS: &[&str] = &[
    "fn", "let", "mut", "const", "static", "pub", "struct", "enum", "impl", "trait", "type",
    "match", "if", "else", "for", "while", "loop", "return", "async", "await", "use", "mod",
    "where", "self", "Self", "true", "false", "None", "Some", "Ok", "Err", "def", "class",
    "import", "from", "as", "with", "try", "except", "finally", "raise", "yield", "lambda",
    "pass", "break", "continue", "and", "or", "not", "in", "is", "null", "undefined", "var",
    "function", "export", "default", "interface", "SELECT", "FROM", "WHERE", "JOIN", "ORDER",
    "GROUP", "BY", "LIMIT", "INSERT", "UPDATE", "DELETE", "CREATE", "TABLE",
];

const CODE_FILE_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "json", "toml", "yaml", "yml", "sql", "c", "h", "cpp",
    "hpp", "cc", "go", "java", "kt", "lua", "qml", "css", "html", "xml", "conf", "ini",
];

/// Highlights a single source line based on file extension (used by the split-pane document inspector).
/// Returns `None` for plain text / markdown / prose files so callers can render them normally.
pub fn highlight_line_for_path(
    path: &str,
    line: &str,
    t: &ThemePalette,
) -> Option<Vec<(String, Style)>> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)?;
    if SHELL_LANGS.contains(&ext.as_str()) {
        Some(highlight_shell_line(&expand_tabs(line, 4), t, false))
    } else if CODE_FILE_EXTS.contains(&ext.as_str()) {
        Some(highlight_generic_line(&expand_tabs(line, 4), t))
    } else {
        None
    }
}

/// Renders a fenced code block into `out` as a crisp, uniform-width recessed card.
pub fn render_code_block(
    out: &mut Vec<Line<'_>>,
    lang: &str,
    raw_lines: &[String],
    t: &ThemePalette,
    avail_width: usize,
) {
    let block_w = avail_width.min(104).max(avail_width.min(20));
    // Layout per code row: "▎" (1) + "  " (2) + code (code_w) + " " (1) = block_w
    let left_chrome_w = 3usize;
    let right_pad_w = 1usize;
    let code_w = block_w.saturating_sub(left_chrome_w + right_pad_w).max(12);

    let bg = t.bg_dark;
    let clean_lang = normalize_lang(lang);
    let is_shell = is_shell_block(&clean_lang, raw_lines);
    let display_lang = if !clean_lang.is_empty() {
        clean_lang.as_str()
    } else if is_shell {
        "sh"
    } else {
        "code"
    };

    let rail_color = if is_shell { t.accent } else { t.border_muted };
    let rail_style = Style::default().fg(rail_color).bg(bg);
    let pad_style = Style::default().bg(bg);

    // Subtle breathing space before the block when following prose.
    if out.last().is_some_and(|l| l.width() > 0) {
        out.push(Line::raw(""));
    }

    // Top architectural header row inside the recessed surface:
    //   ▎  bash ─────────────────────────────────────────────────
    let header_rule_color = ThemePalette::lerp(bg, t.border_muted, 0.55);
    let lang_w = Span::raw(display_lang).width();
    let rule_len = block_w.saturating_sub(left_chrome_w + lang_w + 2);
    let mut header_spans = vec![
        Span::styled("▎", rail_style),
        Span::styled("  ", pad_style),
        Span::styled(
            display_lang.to_string(),
            Style::default().fg(t.fg_dim).bg(bg),
        ),
    ];
    if rule_len > 0 {
        header_spans.push(Span::styled(" ", pad_style));
        header_spans.push(Span::styled(
            "─".repeat(rule_len),
            Style::default().fg(header_rule_color).bg(bg),
        ));
    }
    let header_used = left_chrome_w + lang_w + if rule_len > 0 { 1 + rule_len } else { 0 };
    if header_used < block_w {
        header_spans.push(Span::styled(" ".repeat(block_w - header_used), pad_style));
    }
    out.push(Line::from(header_spans));

    // Strip trailing blank lines inside the block so there's no ugly empty bottom stretch.
    let mut end_idx = raw_lines.len();
    while end_idx > 0 && raw_lines[end_idx - 1].trim().is_empty() {
        end_idx -= 1;
    }

    // Track whether the previous line ended with a shell line continuation (`\`),
    // so multi-line shell commands keep argument highlighting on continuation lines.
    let mut continued_shell_cmd = false;

    for raw in &raw_lines[..end_idx] {
        let expanded = expand_tabs(raw, 4);
        if expanded.trim().is_empty() {
            continued_shell_cmd = false;
            out.push(Line::from(vec![
                Span::styled("▎", rail_style),
                Span::styled(" ".repeat(block_w.saturating_sub(1)), pad_style),
            ]));
            continue;
        }

        let styled_tokens = if is_shell {
            let trimmed_end = expanded.trim_end();
            let next_cont = trimmed_end.ends_with('\\') && !trimmed_end.ends_with("\\\\");
            let toks = highlight_shell_line(&expanded, t, continued_shell_cmd);
            continued_shell_cmd = next_cont;
            toks
        } else {
            highlight_generic_line(&expanded, t)
        };

        // Soft-wrap long lines cleanly inside the panel so they stay inside the `▎` rail.
        let wrapped_rows = wrap_styled_spans(styled_tokens, code_w, 2);
        for row in wrapped_rows {
            let mut spans = Vec::with_capacity(row.len() + 3);
            spans.push(Span::styled("▎", rail_style));
            spans.push(Span::styled("  ", pad_style));
            let mut row_w = left_chrome_w;
            for (text, style) in row {
                row_w += Span::raw(&text).width();
                spans.push(Span::styled(text, style.bg(bg)));
            }
            if row_w < block_w {
                spans.push(Span::styled(" ".repeat(block_w - row_w), pad_style));
            }
            out.push(Line::from(spans));
        }
    }

    // Subtle 1-row quiet bottom breathing strip inside the panel? No — keep it crisp and tight,
    // just a clean blank line below separating from following prose.
    out.push(Line::raw(""));
}

fn normalize_lang(raw: &str) -> String {
    let first = raw
        .trim()
        .split(|c: char| c.is_whitespace() || c == ',' || c == '{')
        .next()
        .unwrap_or("")
        .trim_start_matches('.')
        .to_ascii_lowercase();
    match first.as_str() {
        "shell" | "shellsession" | "console" | "terminal" => "sh".into(),
        "rs" => "rust".into(),
        "py" => "python".into(),
        "yml" => "yaml".into(),
        "js" => "javascript".into(),
        "ts" => "typescript".into(),
        other => other.to_string(),
    }
}

fn is_shell_block(clean_lang: &str, lines: &[String]) -> bool {
    if SHELL_LANGS.contains(&clean_lang) {
        return true;
    }
    if !clean_lang.is_empty() {
        return false;
    }
    let Some(first) = lines.iter().map(|l| l.trim()).find(|l| !l.is_empty()) else {
        return false;
    };
    if first.starts_with("#!/") || first.starts_with("$ ") || first.starts_with("./") {
        return true;
    }
    let head = first.split_whitespace().next().unwrap_or("");
    SHELL_HEURISTIC_HEADS.contains(&head)
}

fn expand_tabs(s: &str, tab_width: usize) -> String {
    if !s.contains('\t') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 8);
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let spaces = tab_width - (col % tab_width);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    out
}

/// Tokenizes and highlights a single POSIX/Bash/Zsh shell line into `(text, Style)` segments.
fn highlight_shell_line(
    line: &str,
    t: &ThemePalette,
    is_continuation: bool,
) -> Vec<(String, Style)> {
    let mut out: Vec<(String, Style)> = Vec::new();
    let trimmed = line.trim_start();

    // Shebang (`#!/usr/bin/env bash`)
    if trimmed.starts_with("#!") {
        out.push((
            line.to_string(),
            Style::default()
                .fg(t.magenta)
                .add_modifier(Modifier::ITALIC),
        ));
        return out;
    }

    // Pure comment line (`# ...`)
    if trimmed.starts_with('#') {
        out.push((
            line.to_string(),
            Style::default().fg(t.fg_dim).add_modifier(Modifier::ITALIC),
        ));
        return out;
    }

    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut i = 0usize;
    let mut expect_cmd = !is_continuation;

    // Leading whitespace
    while i < chars.len() && chars[i].1.is_whitespace() {
        i += 1;
    }
    if i > 0 {
        let ws_end = slice_end(&chars, i, line.len());
        out.push((line[..ws_end].to_string(), Style::default().fg(t.fg)));
    }

    // Optional interactive prompt prefix (`$ `)
    if !is_continuation && i + 1 < chars.len() && chars[i].1 == '$' && chars[i + 1].1 == ' ' {
        let end = chars[i + 1].0 + 1;
        out.push((
            line[chars[i].0..end].to_string(),
            Style::default().fg(t.fg_dim),
        ));
        i += 2;
        while i < chars.len() && chars[i].1.is_whitespace() {
            let start = chars[i].0;
            let next_i = i + 1;
            let end_b = if next_i < chars.len() {
                chars[next_i].0
            } else {
                line.len()
            };
            out.push((line[start..end_b].to_string(), Style::default().fg(t.fg)));
            i = next_i;
        }
    }

    while i < chars.len() {
        let (byte_start, ch) = chars[i];

        // Whitespace run
        if ch.is_whitespace() {
            let mut j = i + 1;
            while j < chars.len() && chars[j].1.is_whitespace() {
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.fg),
            ));
            i = j;
            continue;
        }

        // Inline comment `# ...` (only starts a comment when preceded by start or whitespace)
        if ch == '#' && (i == 0 || chars[i - 1].1.is_whitespace()) {
            out.push((
                line[byte_start..].to_string(),
                Style::default().fg(t.fg_dim).add_modifier(Modifier::ITALIC),
            ));
            break;
        }

        // Single-quoted literal string `'...'`
        if ch == '\'' {
            let mut j = i + 1;
            while j < chars.len() {
                if chars[j].1 == '\'' {
                    j += 1;
                    break;
                }
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.green),
            ));
            expect_cmd = false;
            i = j;
            continue;
        }

        // Double-quoted string `"..."` with live `$VAR` / `${VAR}` interpolation highlighting
        if ch == '"' {
            let mut j = i + 1;
            while j < chars.len() {
                if chars[j].1 == '\\' && j + 1 < chars.len() {
                    j += 2;
                    continue;
                }
                if chars[j].1 == '"' {
                    j += 1;
                    break;
                }
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            highlight_double_quoted(&line[byte_start..byte_end], t, &mut out);
            expect_cmd = false;
            i = j;
            continue;
        }

        // Backslash line continuation at EOL (`\`)
        if ch == '\\' && i + 1 == chars.len() {
            out.push((
                "\\".to_string(),
                Style::default().fg(t.yellow),
            ));
            break;
        }

        // Pipes, logical operators, subshell parens, redirections (`&&`, `||`, `|`, `;`, `>`, `>>`, `<`, `<<`, `&`)
        if matches!(ch, '|' | '&' | ';' | '>' | '<' | '(' | ')') {
            let mut j = i + 1;
            if matches!(ch, '|' | '&' | '>' | '<')
                && j < chars.len()
                && (chars[j].1 == ch || (ch == '>' && chars[j].1 == '&'))
            {
                j += 1;
                if ch == '>' && j < chars.len() && chars[j].1.is_ascii_digit() {
                    j += 1;
                }
            }
            let byte_end = slice_end(&chars, j, line.len());
            let op = &line[byte_start..byte_end];
            out.push((op.to_string(), Style::default().fg(t.yellow)));
            if matches!(op, "|" | "&&" | "||" | ";" | "(") {
                expect_cmd = true;
            }
            i = j;
            continue;
        }

        // Fd redirection prefix like `2>&1` or `2>/dev/null`
        if ch.is_ascii_digit()
            && i + 1 < chars.len()
            && matches!(chars[i + 1].1, '>' | '<')
            && (i == 0 || chars[i - 1].1.is_whitespace())
        {
            let mut j = i + 2;
            if j < chars.len() && matches!(chars[j].1, '>' | '&') {
                j += 1;
                if j < chars.len() && chars[j].1.is_ascii_digit() {
                    j += 1;
                }
            }
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.yellow),
            ));
            i = j;
            continue;
        }

        // Variables (`$VAR`, `${VAR:-x}`, `$?`, `$1`, `$(`)
        if ch == '$' {
            if i + 1 < chars.len() && chars[i + 1].1 == '(' {
                let byte_end = slice_end(&chars, i + 2, line.len());
                out.push((
                    line[byte_start..byte_end].to_string(),
                    Style::default().fg(t.yellow),
                ));
                expect_cmd = true;
                i += 2;
                continue;
            }
            let j = consume_shell_var(&chars, i);
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.orange),
            ));
            expect_cmd = false;
            i = j;
            continue;
        }

        // Word token (until whitespace or operator/quote/comment)
        let mut j = i;
        while j < chars.len() {
            let c = chars[j].1;
            if c.is_whitespace() || matches!(c, '|' | '&' | ';' | '>' | '<' | '(' | ')' | '"' | '\'')
            {
                break;
            }
            if c == '$' && j > i {
                break;
            }
            j += 1;
        }
        let byte_end = slice_end(&chars, j, line.len());
        let word = &line[byte_start..byte_end];

        if SHELL_KEYWORDS.contains(&word) {
            out.push((
                word.to_string(),
                Style::default()
                    .fg(t.magenta)
                    .add_modifier(Modifier::BOLD),
            ));
            expect_cmd = matches!(word, "then" | "do" | "else" | "elif" | "if" | "while" | "until" | "time");
        } else if let Some((var_name, rhs)) = split_env_assignment(word) {
            // `FOO=bar` or `PATH=...`
            out.push((var_name.to_string(), Style::default().fg(t.orange)));
            out.push(("=".to_string(), Style::default().fg(t.fg_dim)));
            if !rhs.is_empty() {
                out.push((rhs.to_string(), style_shell_arg(rhs, t)));
            }
            // Env assignments before a command keep `expect_cmd` true (e.g. `RUST_LOG=debug cargo run`).
        } else if expect_cmd {
            if SHELL_PREFIX_CMDS.contains(&word) {
                out.push((
                    word.to_string(),
                    Style::default()
                        .fg(t.magenta)
                        .add_modifier(Modifier::BOLD),
                ));
                expect_cmd = true;
            } else {
                out.push((
                    word.to_string(),
                    Style::default()
                        .fg(t.accent)
                        .add_modifier(Modifier::BOLD),
                ));
                expect_cmd = false;
            }
        } else if word.starts_with('-') && word.len() > 1 {
            // Flags like `-la`, `--invalid-flag`, or `--env=prod`
            if let Some((flag, val)) = word.split_once('=') {
                out.push((flag.to_string(), Style::default().fg(t.cyan)));
                out.push(("=".to_string(), Style::default().fg(t.fg_dim)));
                if !val.is_empty() {
                    out.push((val.to_string(), style_shell_arg(val, t)));
                }
            } else {
                out.push((word.to_string(), Style::default().fg(t.cyan)));
            }
        } else {
            out.push((word.to_string(), style_shell_arg(word, t)));
        }

        i = j;
    }

    out
}

fn style_shell_arg(word: &str, t: &ThemePalette) -> Style {
    if word.chars().all(|c| c.is_ascii_digit()) {
        Style::default().fg(t.orange)
    } else if word.starts_with("~/")
        || word.starts_with("./")
        || word.starts_with("../")
        || word.starts_with('/')
        || word.contains('/')
    {
        Style::default().fg(t.fg_bright)
    } else {
        Style::default().fg(t.fg)
    }
}

fn split_env_assignment(word: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = word.split_once('=')?;
    if lhs.is_empty() || lhs.starts_with('-') {
        return None;
    }
    let mut chars = lhs.chars();
    let first = chars.next()?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((lhs, rhs))
}

fn consume_shell_var(chars: &[(usize, char)], start: usize) -> usize {
    let mut j = start + 1;
    if j >= chars.len() {
        return j;
    }
    if chars[j].1 == '{' {
        j += 1;
        while j < chars.len() {
            if chars[j].1 == '}' {
                return j + 1;
            }
            j += 1;
        }
        return j;
    }
    if matches!(chars[j].1, '?' | '$' | '#' | '@' | '*' | '!' | '-')
        || chars[j].1.is_ascii_digit()
    {
        return j + 1;
    }
    while j < chars.len() && (chars[j].1.is_ascii_alphanumeric() || chars[j].1 == '_') {
        j += 1;
    }
    j
}

fn highlight_double_quoted(s: &str, t: &ThemePalette, out: &mut Vec<(String, Style)>) {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    let str_style = Style::default().fg(t.green);
    let var_style = Style::default().fg(t.orange);

    while i < chars.len() {
        let (byte_pos, ch) = chars[i];
        if ch == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if ch == '$'
            && i + 1 < chars.len()
            && (chars[i + 1].1 == '{'
                || chars[i + 1].1.is_ascii_alphanumeric()
                || chars[i + 1].1 == '_'
                || matches!(chars[i + 1].1, '?' | '@' | '*' | '#'))
        {
            if byte_pos > seg_start {
                out.push((s[seg_start..byte_pos].to_string(), str_style));
            }
            let end_i = consume_shell_var(&chars, i);
            let byte_end = slice_end(&chars, end_i, s.len());
            out.push((s[byte_pos..byte_end].to_string(), var_style));
            i = end_i;
            seg_start = byte_end;
            continue;
        }
        i += 1;
    }
    if seg_start < s.len() {
        out.push((s[seg_start..].to_string(), str_style));
    }
}

/// Lightweight generic syntax highlighter for non-shell fenced blocks (Rust, Python, JSON, TOML, SQL, etc.).
fn highlight_generic_line(line: &str, t: &ThemePalette) -> Vec<(String, Style)> {
    let mut out = Vec::new();
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with("-- ") {
        out.push((
            line.to_string(),
            Style::default().fg(t.fg_dim).add_modifier(Modifier::ITALIC),
        ));
        return out;
    }

    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let (byte_start, ch) = chars[i];
        if ch == '/' && i + 1 < chars.len() && chars[i + 1].1 == '/' {
            out.push((
                line[byte_start..].to_string(),
                Style::default().fg(t.fg_dim).add_modifier(Modifier::ITALIC),
            ));
            break;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut j = i + 1;
            while j < chars.len() {
                if chars[j].1 == '\\' && j + 1 < chars.len() {
                    j += 2;
                    continue;
                }
                if chars[j].1 == quote {
                    j += 1;
                    break;
                }
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.green),
            ));
            i = j;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut j = i + 1;
            while j < chars.len() && (chars[j].1.is_ascii_alphanumeric() || chars[j].1 == '_') {
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            let word = &line[byte_start..byte_end];
            let style = if GENERIC_KEYWORDS.contains(&word) {
                Style::default().fg(t.magenta)
            } else {
                Style::default().fg(t.fg_bright)
            };
            out.push((word.to_string(), style));
            i = j;
            continue;
        }
        if ch.is_ascii_digit() {
            let mut j = i + 1;
            while j < chars.len()
                && (chars[j].1.is_ascii_alphanumeric() || chars[j].1 == '.' || chars[j].1 == '_')
            {
                j += 1;
            }
            let byte_end = slice_end(&chars, j, line.len());
            out.push((
                line[byte_start..byte_end].to_string(),
                Style::default().fg(t.orange),
            ));
            i = j;
            continue;
        }
        let byte_end = slice_end(&chars, i + 1, line.len());
        let style = if matches!(ch, '{' | '}' | '[' | ']' | '(' | ')' | ':' | '=' | ';' | ',') {
            Style::default().fg(t.fg_dim)
        } else {
            Style::default().fg(t.fg)
        };
        out.push((line[byte_start..byte_end].to_string(), style));
        i += 1;
    }
    out
}

/// Soft-wraps styled tokens to `max_w` terminal display cells per row, preserving syntax colors
/// and adding a subtle `cont_indent`-space continuation indent on wrapped rows.
pub(crate) fn wrap_styled_spans(
    tokens: Vec<(String, Style)>,
    max_w: usize,
    cont_indent: usize,
) -> Vec<Vec<(String, Style)>> {
    wrap_styled_spans_with_tail(tokens, max_w, cont_indent, 0)
}

pub(crate) fn wrap_styled_spans_with_tail(
    tokens: Vec<(String, Style)>,
    max_w: usize,
    cont_indent: usize,
    tail_reserve: usize,
) -> Vec<Vec<(String, Style)>> {
    let max_w = max_w.max(8);
    let cont_pad = cont_indent.min(max_w / 3);
    let mut rows: Vec<Vec<(String, Style)>> = Vec::new();
    let mut cur_row: Vec<(String, Style)> = Vec::new();
    let mut cur_w = 0usize;
    let last_non_ws = (tail_reserve > 0)
        .then(|| {
            tokens
                .iter()
                .rposition(|(tok, _)| !tok.chars().all(char::is_whitespace))
        })
        .flatten();

    let push_new_row = |rows: &mut Vec<Vec<(String, Style)>>,
                        cur_row: &mut Vec<(String, Style)>,
                        cur_w: &mut usize| {
        rows.push(std::mem::take(cur_row));
        if cont_pad > 0 {
            cur_row.push((" ".repeat(cont_pad), Style::default()));
            *cur_w = cont_pad;
        } else {
            *cur_w = 0;
        }
    };

    for (idx, (tok, style)) in tokens.into_iter().enumerate() {
        let tok_w = Span::raw(&tok).width();
        let extra = if Some(idx) == last_non_ws {
            tail_reserve
        } else {
            0
        };
        if cur_w + tok_w + extra <= max_w {
            cur_row.push((tok, style));
            cur_w += tok_w;
            continue;
        }

        // If token fits on a fresh continuation line and current row already has content, wrap cleanly before it.
        let is_whitespace = tok.chars().all(char::is_whitespace);
        if is_whitespace {
            // Don't carry trailing spaces onto the next wrapped line.
            if cur_w > cont_pad {
                push_new_row(&mut rows, &mut cur_row, &mut cur_w);
            }
            continue;
        }
        if cur_w > cont_pad && cont_pad + tok_w + extra <= max_w {
            push_new_row(&mut rows, &mut cur_row, &mut cur_w);
            cur_row.push((tok, style));
            cur_w += tok_w;
            continue;
        }

        // Very long single token (e.g. long URL or path): split gracefully by char width.
        let mut chunk = String::new();
        let mut chunk_w = 0usize;
        for ch in tok.chars() {
            let mut buf = [0u8; 4];
            let cw = Span::raw(&*ch.encode_utf8(&mut buf)).width().max(1);
            if cur_w + chunk_w + cw > max_w {
                if !chunk.is_empty() {
                    cur_row.push((std::mem::take(&mut chunk), style));
                    cur_w += chunk_w;
                    chunk_w = 0;
                }
                if cur_w > 0 {
                    push_new_row(&mut rows, &mut cur_row, &mut cur_w);
                }
            }
            chunk.push(ch);
            chunk_w += cw;
        }
        if !chunk.is_empty() {
            cur_row.push((chunk, style));
            cur_w += chunk_w;
        }
    }

    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}

fn slice_end(chars: &[(usize, char)], idx: usize, total_len: usize) -> usize {
    if idx < chars.len() {
        chars[idx].0
    } else {
        total_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_shell_commands_flags_strings_vars_and_pipes() {
        let t = ThemePalette::default();
        let line = r#"export ENV="prod:$HOME" && ./lattice.sh --run=fast -v | grep -i "ready" 2>&1 # check"#;
        let toks = highlight_shell_line(line, &t, false);

        let find_fg = |needle: &str| {
            toks.iter()
                .find(|(s, _)| s == needle)
                .and_then(|(_, st)| st.fg)
        };
        assert_eq!(find_fg("export"), Some(t.magenta));
        assert_eq!(find_fg("ENV"), Some(t.orange));
        assert_eq!(find_fg("$HOME"), Some(t.orange));
        assert_eq!(find_fg("&&"), Some(t.yellow));
        assert_eq!(find_fg("./lattice.sh"), Some(t.accent));
        assert_eq!(find_fg("--run"), Some(t.cyan));
        assert_eq!(find_fg("-v"), Some(t.cyan));
        assert_eq!(find_fg("|"), Some(t.yellow));
        assert_eq!(find_fg("grep"), Some(t.accent));
        assert_eq!(find_fg("\"ready\""), Some(t.green));
        assert_eq!(find_fg("2>&1"), Some(t.yellow));
        assert_eq!(find_fg("# check"), Some(t.fg_dim));
    }

    #[test]
    fn code_block_has_uniform_rectangular_width_and_wraps_cleanly() {
        let t = ThemePalette::default();
        let mut out = Vec::new();
        let lines = vec![
            "#!/usr/bin/env bash".to_string(),
            "".to_string(),
            "cd ~/Projects/demo-app && ./lattice.sh --mode full --output /tmp/very-long-output-path-for-wrapping-test.log".to_string(),
        ];
        let avail_w = 52;
        render_code_block(&mut out, "bash", &lines, &t, avail_w);

        // Trailing blank line is outside the panel; every panel line must have exact width `avail_w` and start with `▎`.
        let panel_lines: Vec<&Line<'_>> = out.iter().filter(|l| l.width() > 0).collect();
        assert!(panel_lines.len() >= 4, "expected header + wrapped rows");
        for line in &panel_lines {
            assert_eq!(line.width(), avail_w, "every code panel row must have uniform width");
            assert_eq!(line.spans[0].content.as_ref(), "▎");
        }
    }

    #[test]
    fn autodetects_untagged_shell_script_with_utf8_comment() {
        let t = ThemePalette::default();
        let mut out = Vec::new();
        let lines = vec![
            "./lattice.sh --help  # café — verify flags".to_string(),
        ];
        render_code_block(&mut out, "", &lines, &t, 72);
        let header_text: String = out[0].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(header_text.contains("sh"));
        assert_eq!(out[0].width(), 72);
    }

    #[test]
    fn whitespace_only_shell_line_does_not_panic() {
        let t = ThemePalette::default();
        let toks = highlight_shell_line("   \t  ", &t, false);
        let joined: String = toks.into_iter().map(|(s, _)| s).collect();
        assert_eq!(joined, "   \t  ");
    }
}
