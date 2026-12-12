//! Line-aware overlapping chunker for Markdown, text, code, and PDF extracts.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkInput {
    pub chunk_index: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
}

/// Splits `content` into overlapping UTF-8 chunks bounded near `chunk_chars`,
/// preserving 1-based `start_line` and `end_line` spans for citations.
pub fn chunk_text(content: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<ChunkInput> {
    let normalized: std::borrow::Cow<'_, str> = if content.contains("\r\n") {
        std::borrow::Cow::Owned(content.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(content)
    };
    if normalized.trim().is_empty() {
        return Vec::new();
    }

    let max_chars = chunk_chars.max(200);
    let overlap = overlap_chars.min(max_chars / 2);

    let lines: Vec<&str> = normalized.split('\n').collect();
    let mut chunks = Vec::new();
    let mut start_idx = 0usize;

    while start_idx < lines.len() {
        let first_line = lines[start_idx];
        let first_len = first_line.chars().count();

        // Split oversized single lines (e.g. minified JSON/CSV) into overlapping sub-chunks
        // instead of silently discarding everything after `max_chars`.
        if first_len > max_chars {
            let chars: Vec<char> = first_line.chars().collect();
            let step = (max_chars - overlap).max(1);
            let mut offset = 0usize;
            while offset < chars.len() {
                let end = (offset + max_chars).min(chars.len());
                let slice: String = chars[offset..end].iter().collect();
                if !slice.trim().is_empty() {
                    chunks.push(ChunkInput {
                        chunk_index: chunks.len(),
                        start_line: start_idx + 1,
                        end_line: start_idx + 1,
                        text: slice,
                    });
                }
                if end >= chars.len() {
                    break;
                }
                offset += step;
            }
            start_idx += 1;
            continue;
        }

        let mut end_idx = start_idx;
        let mut acc_chars = 0usize;
        let mut chunk_buf = String::new();

        while end_idx < lines.len() {
            let line = lines[end_idx];
            let line_len = line.chars().count() + 1;

            if end_idx > start_idx && acc_chars + line_len > max_chars {
                break;
            }

            if !chunk_buf.is_empty() {
                chunk_buf.push('\n');
            }
            chunk_buf.push_str(line);
            acc_chars += line_len;
            end_idx += 1;
        }

        if !chunk_buf.trim().is_empty() {
            chunks.push(ChunkInput {
                chunk_index: chunks.len(),
                start_line: start_idx + 1,
                end_line: end_idx,
                text: chunk_buf,
            });
        }

        if end_idx >= lines.len() {
            break;
        }

        let mut next_start = end_idx;
        let mut back_chars = 0usize;
        while next_start > start_idx + 1 && back_chars < overlap {
            next_start -= 1;
            back_chars += lines[next_start].chars().count() + 1;
        }
        start_idx = next_start.max(start_idx + 1);
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_lines_and_overlaps() {
        let text = (1..=30)
            .map(|i| format!("Line {i:02}: example content for full text indexing"))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = chunk_text(&text, 350, 80);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].start_line, 1);
        assert!(chunks[1].start_line <= chunks[0].end_line);
        assert_eq!(chunks.last().unwrap().end_line, 30);
    }

    #[test]
    fn splits_long_single_line_without_data_loss() {
        let tail = "TAIL_MARKER_999";
        let long_line = format!("{} {tail}", "a".repeat(520));
        let chunks = chunk_text(&long_line, 200, 40);
        assert!(chunks.len() >= 3);
        assert!(chunks.iter().any(|c| c.text.contains(tail)));
        assert!(chunks.iter().all(|c| c.start_line == 1 && c.end_line == 1));
    }
}
