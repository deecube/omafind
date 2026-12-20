//! Cross-terminal clipboard utility (`wl-copy` on Wayland + OSC 52 + `xclip`/`xsel` fallback)
//! and pane-aware buffer text extraction for drag-to-select & double-click copying.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use std::io::{self, Write};
use std::process::{Command, Stdio};

/// Snapshot of the last rendered frame's text grid (captured before selection highlighting)
/// so mouse drag/double-click selection can extract exact text from any split pane or overlay.
#[derive(Debug, Clone, Default)]
pub struct ScreenSnapshot {
    pub width: u16,
    pub height: u16,
    pub cells: Vec<String>,
}

impl ScreenSnapshot {
    pub fn from_buffer(buf: &Buffer) -> Self {
        let area = buf.area;
        let total = usize::from(area.width) * usize::from(area.height);
        let mut cells = Vec::with_capacity(total);
        for y in area.y..area.y.saturating_add(area.height) {
            for x in area.x..area.x.saturating_add(area.width) {
                let sym = buf[(x, y)].symbol();
                cells.push(sym.to_string());
            }
        }
        Self {
            width: area.width,
            height: area.height,
            cells,
        }
    }

    pub fn symbol_at(&self, col: u16, row: u16) -> &str {
        if col >= self.width || row >= self.height {
            return "";
        }
        let idx = usize::from(row) * usize::from(self.width) + usize::from(col);
        self.cells.get(idx).map(String::as_str).unwrap_or("")
    }
}

/// Normalizes `(anchor, cursor)` into top-left-to-bottom-right reading order clamped inside `bounds`.
pub fn ordered_selection_endpoints(
    anchor: (u16, u16),
    cursor: (u16, u16),
    bounds: Rect,
) -> ((u16, u16), (u16, u16)) {
    let clamp = |(c, r): (u16, u16)| {
        let max_x = bounds.x.saturating_add(bounds.width.saturating_sub(1));
        let max_y = bounds.y.saturating_add(bounds.height.saturating_sub(1));
        (c.clamp(bounds.x, max_x), r.clamp(bounds.y, max_y))
    };
    let a = clamp(anchor);
    let b = clamp(cursor);
    if a.1 < b.1 || (a.1 == b.1 && a.0 <= b.0) {
        (a, b)
    } else {
        (b, a)
    }
}

/// True when `(col, row)` falls inside the ordered selection span constrained to `bounds`.
pub fn is_cell_selected(
    col: u16,
    row: u16,
    anchor: (u16, u16),
    cursor: (u16, u16),
    bounds: Rect,
) -> bool {
    if bounds.width == 0 || bounds.height == 0 {
        return false;
    }
    let min_x = bounds.x;
    let max_x = bounds.x.saturating_add(bounds.width.saturating_sub(1));
    if col < min_x || col > max_x {
        return false;
    }
    let ((sc, sr), (ec, er)) = ordered_selection_endpoints(anchor, cursor, bounds);
    if row < sr || row > er {
        return false;
    }
    if sr == er {
        col >= sc && col <= ec
    } else if row == sr {
        col >= sc
    } else if row == er {
        col <= ec
    } else {
        true
    }
}

/// Extracts clean, paste-ready text from `snapshot` across the selection range within `bounds`,
/// trimming trailing spaces per line and stripping decorative left-rail prefixes (`▎ `, `│ `).
pub fn extract_selected_text(
    snapshot: &ScreenSnapshot,
    anchor: (u16, u16),
    cursor: (u16, u16),
    bounds: Rect,
) -> String {
    if snapshot.width == 0 || snapshot.height == 0 || bounds.width == 0 || bounds.height == 0 {
        return String::new();
    }
    let ((sc, sr), (ec, er)) = ordered_selection_endpoints(anchor, cursor, bounds);
    let min_x = bounds.x;
    let max_x = bounds.x.saturating_add(bounds.width.saturating_sub(1));
    let mut lines: Vec<String> = Vec::new();

    for row in sr..=er {
        let row_start = usize::from(if row == sr { sc } else { min_x });
        let row_end = usize::from(if row == er { ec } else { max_x });
        let mut line = String::new();
        let mut col = row_start;
        while col <= row_end {
            let sym = snapshot.symbol_at(col as u16, row);
            if !sym.is_empty() {
                line.push_str(sym);
                let cell_w = ratatui::text::Span::raw(sym).width();
                if cell_w > 1 {
                    col += cell_w;
                    continue;
                }
            }
            col += 1;
        }
        let cleaned = strip_decorative_rail(line.trim_end());
        lines.push(cleaned);
    }

    // Trim leading/trailing all-empty lines while keeping intentional internal blank lines.
    while lines.first().is_some_and(|l| l.is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// Expands a double-click at `(col, row)` within `bounds` to the surrounding token/word/URL/path.
pub fn expand_word_selection(
    snapshot: &ScreenSnapshot,
    col: u16,
    row: u16,
    bounds: Rect,
) -> Option<((u16, u16), (u16, u16))> {
    if snapshot.width == 0 || snapshot.height == 0 || bounds.width == 0 || bounds.height == 0 {
        return None;
    }
    let min_x = bounds.x;
    let max_x = bounds.x.saturating_add(bounds.width.saturating_sub(1));
    if col < min_x || col > max_x || row < bounds.y || row >= bounds.y.saturating_add(bounds.height)
    {
        return None;
    }
    let is_token_cell = |c: u16| -> bool {
        let sym = snapshot.symbol_at(c, row);
        if sym.is_empty() || sym.chars().all(char::is_whitespace) {
            return false;
        }
        !matches!(
            sym,
            "│" | "─" | "▎" | "├" | "└" | "┌" | "┐" | "┘" | "╰" | "╮" | "╭" | "╯" | "·" | "✦" | "❯"
        )
    };
    if !is_token_cell(col) {
        return None;
    }
    let mut left = col;
    while left > min_x && is_token_cell(left - 1) {
        left -= 1;
    }
    let mut right = col;
    while right < max_x && is_token_cell(right + 1) {
        right += 1;
    }
    Some(((left, row), (right, row)))
}

fn strip_decorative_rail(raw: &str) -> String {
    let trimmed_start = raw.trim_start();
    for prefix in ["▎ ", "│ ", "▎", "│"] {
        if let Some(rest) = trimmed_start.strip_prefix(prefix) {
            // Only strip if this looks like a left chrome rail (prefix at start of row with small indent).
            let leading_spaces = raw.len().saturating_sub(trimmed_start.len());
            if leading_spaces <= 4 {
                return rest.trim_end().to_string();
            }
        }
    }
    raw.to_string()
}

/// Extracts the last fenced code block (` ```...``` `) from markdown text, if any.
pub fn extract_last_code_block(markdown: &str) -> Option<String> {
    let mut in_fence = false;
    let mut current = Vec::<&str>::new();
    let mut last: Option<String> = None;
    for line in markdown.lines() {
        if line.trim_start().starts_with("```") {
            if in_fence {
                let block = current.join("\n");
                if !block.trim().is_empty() {
                    last = Some(block);
                }
                current.clear();
                in_fence = false;
            } else {
                current.clear();
                in_fence = true;
            }
        } else if in_fence {
            current.push(line);
        }
    }
    last
}

/// Copies `text` to the system clipboard using Wayland `wl-copy` (primary), falling back to
/// `xclip`/`xsel`, AND emits an OSC 52 terminal clipboard sequence for SSH/tmux/modern terminals.
pub fn copy_to_clipboard(text: &str) -> Result<usize, String> {
    if text.is_empty() {
        return Err("Nothing to copy.".into());
    }
    let char_count = text.chars().count();

    let native_ok = try_pipe_clipboard("wl-copy", &["--type", "text/plain;charset=utf-8"], text)
        || try_pipe_clipboard("xclip", &["-selection", "clipboard"], text)
        || try_pipe_clipboard("xsel", &["--clipboard", "--input"], text);

    let osc_ok = write_osc52(text);

    if native_ok || osc_ok {
        Ok(char_count)
    } else {
        Err("No clipboard tool available (install `wl-clipboard` for `wl-copy`).".into())
    }
}

fn try_pipe_clipboard(bin: &str, args: &[&str], text: &str) -> bool {
    let bin_owned = bin.to_string();
    let args_owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let bytes = text.as_bytes().to_vec();
    let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
    std::thread::spawn(move || {
        let ok = (|| {
            let Ok(mut child) = Command::new(&bin_owned)
                .args(&args_owned)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            else {
                return false;
            };
            if let Some(mut stdin) = child.stdin.take() {
                if stdin.write_all(&bytes).is_err() {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                drop(stdin);
            }
            // Clipboard daemons (`wl-copy`, `xclip`, `xsel`) intentionally stay alive after
            // reading stdin to serve X11/Wayland paste requests until another owner takes over.
            // Wait briefly to catch immediate exit failures (missing display / invalid flags);
            // if still running cleanly after 80ms, report success and let this thread reap it
            // naturally when ownership ends rather than killing our own clipboard content!
            let probe_deadline = std::time::Instant::now() + std::time::Duration::from_millis(80);
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => return status.success(),
                    Ok(None) => {
                        if std::time::Instant::now() >= probe_deadline {
                            std::thread::spawn(move || {
                                let _ = child.wait();
                            });
                            return true;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return false;
                    }
                }
            }
        })();
        let _ = tx.send(ok);
    });
    rx.recv_timeout(std::time::Duration::from_millis(300))
        .unwrap_or(false)
}

fn write_osc52(text: &str) -> bool {
    // Keep OSC 52 payloads under typical 100KB terminal limits (`wl-copy` handles larger text natively).
    if text.len() > 70_000 {
        return false;
    }
    let b64 = encode_base64(text.as_bytes());
    let mut stdout = io::stdout();
    let ok = write!(stdout, "\x1b]52;c;{b64}\x07").is_ok() && stdout.flush().is_ok();
    ok
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::buffer::Buffer;

    fn make_buf(lines: &[&str], width: u16) -> ScreenSnapshot {
        let height = lines.len() as u16;
        let mut buf = Buffer::empty(Rect::new(0, 0, width, height));
        for (y, line) in lines.iter().enumerate() {
            for (x, ch) in line.chars().enumerate() {
                if (x as u16) < width {
                    buf[(x as u16, y as u16)].set_char(ch);
                }
            }
        }
        ScreenSnapshot::from_buffer(&buf)
    }

    #[test]
    fn extracts_pane_clamped_selection_and_strips_left_rail() {
        let snap = make_buf(
            &[
                "LeftItem │ ▎ Hello world     ",
                "Other    │ ▎ Second line     ",
            ],
            30,
        );
        let right_pane = Rect::new(11, 0, 19, 2);
        let extracted = extract_selected_text(&snap, (11, 0), (28, 1), right_pane);
        assert_eq!(extracted, "Hello world\nSecond line");
        assert!(!extracted.contains("LeftItem"));
        assert!(!extracted.contains("Other"));
    }

    #[test]
    fn double_click_expands_url_token_within_pane_bounds() {
        let snap = make_buf(&["Left │ Check https://example.com/foo now"], 40);
        let right_pane = Rect::new(7, 0, 33, 1);
        let (a, b) = expand_word_selection(&snap, 18, 0, right_pane).expect("word span");
        let text = extract_selected_text(&snap, a, b, right_pane);
        assert_eq!(text, "https://example.com/foo");
    }

    #[test]
    fn base64_and_code_block_extraction_work() {
        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
        assert_eq!(encode_base64(b"omafind"), "b21hZmluZA==");

        let md = "Try:\n```bash\necho hi\n```\nOr:\n```rust\nfn main() {}\n```\n";
        assert_eq!(
            extract_last_code_block(md).as_deref(),
            Some("fn main() {}")
        );
    }

    #[test]
    fn extract_selected_text_skips_wide_char_continuation_cells() {
        let mut buf = Buffer::empty(Rect::new(0, 0, 12, 1));
        buf.set_string(0, 0, "A中B", ratatui::style::Style::default());
        let snap = ScreenSnapshot::from_buffer(&buf);
        let extracted = extract_selected_text(&snap, (0, 0), (11, 0), Rect::new(0, 0, 12, 1));
        assert_eq!(extracted, "A中B");
    }
}
