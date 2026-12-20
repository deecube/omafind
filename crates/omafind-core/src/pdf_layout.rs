//! Poppler `-tsv` 2D Spatial PDF Layout, Multi-Column XY-Cut & GFM Table Reconstructor.
//!
//! Replaces flat `pdftotext -layout` extraction with bounding-box geometry:
//! 1. **XY-Cut Multi-Column De-interleaving**: detects vertical whitespace gutters on 2-column
//!    academic papers, statements, and contracts so left-column text never merges with right-column
//!    text on the same line.
//! 2. **2D Spatial Table Detector & GFM Pipe-Table Synthesizer**: clusters consecutive aligned
//!    rows/columns into clean GitHub-Flavored Markdown tables (`| Col A | Col B |`) so BM25,
//!    rerankers, and local SLMs preserve exact row-column bindings.
//! 3. **Scanned-PDF Bounded OCR Rescue**: when `pdftotext` yields `< 32` alphanumeric chars,
//!    renders up to 4 pages via `pdftoppm -gray -r 150` and runs bounded `tesseract` OCR.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_EXTRACTED_TEXT_BYTES: u64 = 8 * 1024 * 1024;
const PDFTOTEXT_TIMEOUT: Duration = Duration::from_secs(15);
const SCANNED_PDF_MAX_PAGES: usize = 4;
const OCR_PAGE_TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Debug, Clone)]
pub struct PdfWord {
    pub page: usize,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub text: String,
}

impl PdfWord {
    fn x_end(&self) -> f32 {
        self.x + self.w.max(0.0)
    }
}

/// Parses Poppler `pdftotext -tsv` output into positioned `PdfWord` items (level == 5).
pub fn parse_poppler_tsv(tsv: &str) -> Vec<PdfWord> {
    let mut out = Vec::new();
    for (idx, line) in tsv.lines().enumerate() {
        if idx == 0 && line.starts_with("level\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 12 {
            continue;
        }
        // Level 5 = word in Poppler TSV schema:
        // level page_num block_num par_num line_num word_num left top width height conf text
        if cols[0].trim() != "5" {
            continue;
        }
        let text = cols[11].trim();
        if text.is_empty() {
            continue;
        }
        let Ok(page) = cols[1].trim().parse::<usize>() else {
            continue;
        };
        let (Ok(x), Ok(y), Ok(w), Ok(h)) = (
            cols[6].trim().parse::<f32>(),
            cols[7].trim().parse::<f32>(),
            cols[8].trim().parse::<f32>(),
            cols[9].trim().parse::<f32>(),
        ) else {
            continue;
        };
        out.push(PdfWord {
            page,
            x,
            y,
            w,
            h: h.max(6.0),
            text: text.to_string(),
        });
    }
    out
}

/// Groups words into visual horizontal lines (`y`-rows) sorted top-to-bottom, left-to-right.
fn cluster_into_rows(mut words: Vec<PdfWord>) -> Vec<Vec<PdfWord>> {
    if words.is_empty() {
        return Vec::new();
    }
    let mut heights: Vec<f32> = words.iter().map(|w| w.h).collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_h = heights[heights.len() / 2].clamp(6.0, 24.0);
    let y_tol = med_h * 0.55;

    words.sort_by(|a, b| {
        a.y.partial_cmp(&b.y)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut rows: Vec<(f32, Vec<PdfWord>)> = Vec::new();
    for w in words {
        if let Some((row_y, row_words)) = rows.last_mut() {
            if (w.y - *row_y).abs() <= y_tol {
                let n = row_words.len() as f32;
                *row_y = (*row_y * n + w.y) / (n + 1.0);
                row_words.push(w);
                continue;
            }
        }
        rows.push((w.y, vec![w]));
    }
    rows.into_iter()
        .map(|(_, mut rw)| {
            rw.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
            rw
        })
        .collect()
}

/// Detects a clean 2-column vertical gutter on a page using 1D horizontal interval projection.
/// Returns `Some(split_x)` if a clean gutter (`>= 14pt`) separates left & right body columns.
fn detect_two_column_gutter(words: &[PdfWord]) -> Option<f32> {
    if words.len() < 24 {
        return None;
    }
    let min_x = words.iter().map(|w| w.x).fold(f32::INFINITY, f32::min);
    let max_x = words.iter().map(PdfWord::x_end).fold(0.0_f32, f32::max);
    let page_w = max_x - min_x;
    if page_w < 260.0 {
        return None;
    }
    // Search middle 32%..68% of page width for a clean vertical whitespace gutter.
    let bins = 120usize;
    let bin_w = page_w / bins as f32;
    let mut occ = vec![0usize; bins];
    for w in words {
        // Ignore very wide single words or spanning headers covering >45% of page width.
        if w.w > page_w * 0.45 {
            continue;
        }
        let b0 = (((w.x - min_x) / bin_w).floor() as isize).clamp(0, bins as isize - 1) as usize;
        let b1 =
            (((w.x_end() - min_x) / bin_w).ceil() as isize).clamp(0, bins as isize - 1) as usize;
        for b in b0..=b1 {
            occ[b] += 1;
        }
    }

    let search_lo = (bins as f32 * 0.34) as usize;
    let search_hi = (bins as f32 * 0.66) as usize;
    let mut best_run: Option<(usize, usize)> = None;
    let mut cur_start: Option<usize> = None;
    for b in search_lo..=search_hi {
        // Allow <=1 stray spanning word crossing the gutter.
        if occ[b] <= 1 {
            if cur_start.is_none() {
                cur_start = Some(b);
            }
        } else if let Some(s) = cur_start.take() {
            if best_run.is_none_or(|(bs, be)| (b - s) > (be - bs)) {
                best_run = Some((s, b));
            }
        }
    }
    if let Some(s) = cur_start {
        if best_run.is_none_or(|(bs, be)| (search_hi + 1 - s) > (be - bs)) {
            best_run = Some((s, search_hi + 1));
        }
    }

    let (gs, ge) = best_run?;
    let gutter_pt = (ge - gs) as f32 * bin_w;
    if gutter_pt < 14.0 {
        return None;
    }
    let split_x = min_x + ((gs + ge) as f32 * 0.5) * bin_w;

    // Require substantial multi-row content on BOTH sides with strong vertical overlap so a
    // regular 2-column table (which is handled better by the table synthesizer!) isn't split
    // into disconnected columns unless each side has prose-length lines.
    let left_words: Vec<&PdfWord> = words.iter().filter(|w| w.x_end() <= split_x + 4.0).collect();
    let right_words: Vec<&PdfWord> = words.iter().filter(|w| w.x >= split_x - 4.0).collect();
    if left_words.len() < 12 || right_words.len() < 12 {
        return None;
    }
    // Distinguish 2-column prose from a 2-column key-value table: in 2-column prose, rows on
    // BOTH sides average >= 4 words per visual line.
    let left_rows = cluster_into_rows(left_words.iter().map(|w| (*w).clone()).collect());
    let right_rows = cluster_into_rows(right_words.iter().map(|w| (*w).clone()).collect());
    if left_rows.len() < 4 || right_rows.len() < 4 {
        return None;
    }
    let avg_left = left_words.len() as f32 / left_rows.len() as f32;
    let avg_right = right_words.len() as f32 / right_rows.len() as f32;
    if avg_left < 3.5 || avg_right < 3.5 {
        return None;
    }
    Some(split_x)
}

#[derive(Debug, Clone)]
struct RowCell {
    x_start: f32,
    text: String,
}

/// Splits one visual row into horizontal cells whenever the gap between consecutive words exceeds
/// `col_gap_threshold` (classic tabular column whitespace).
fn split_row_into_cells(row: &[PdfWord]) -> Vec<RowCell> {
    if row.is_empty() {
        return Vec::new();
    }
    let avg_char_w: f32 = {
        let mut tot_w = 0.0_f32;
        let mut tot_c = 0usize;
        for w in row {
            tot_w += w.w;
            tot_c += w.text.chars().count().max(1);
        }
        (tot_w / tot_c.max(1) as f32).clamp(3.0, 12.0)
    };
    let gap_thresh = (avg_char_w * 2.4).max(12.0);

    let mut cells: Vec<RowCell> = Vec::new();
    let mut cur_x = row[0].x;
    let mut cur_txt = row[0].text.clone();
    let mut prev_end = row[0].x_end();

    for w in &row[1..] {
        let gap = w.x - prev_end;
        if gap >= gap_thresh {
            cells.push(RowCell {
                x_start: cur_x,
                text: cur_txt,
            });
            cur_x = w.x;
            cur_txt = w.text.clone();
        } else {
            cur_txt.push(' ');
            cur_txt.push_str(&w.text);
        }
        prev_end = prev_end.max(w.x_end());
    }
    cells.push(RowCell {
        x_start: cur_x,
        text: cur_txt,
    });
    cells
}

/// Renders a contiguous run of tabular rows into a clean GFM Markdown pipe table by clustering
/// cell `x_start` coordinates into canonical column anchors.
fn render_gfm_table(rows_cells: &[Vec<RowCell>]) -> String {
    let mut xs: Vec<f32> = rows_cells
        .iter()
        .flat_map(|r| r.iter().map(|c| c.x_start))
        .collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Cluster `x_start` positions within 18pt into column anchors (capped at 10 columns).
    let mut anchors: Vec<f32> = Vec::new();
    for x in xs {
        if let Some(last) = anchors.last_mut() {
            if (x - *last).abs() <= 18.0 {
                *last = (*last + x) * 0.5;
                continue;
            }
        }
        if anchors.len() < 10 {
            anchors.push(x);
        }
    }
    let ncols = anchors.len().max(2);

    let mut out = String::new();
    for (ridx, cells) in rows_cells.iter().enumerate() {
        let mut cols = vec![String::new(); ncols];
        for cell in cells {
            let best_col = anchors
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (cell.x_start - **a)
                        .abs()
                        .partial_cmp(&(cell.x_start - **b).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let safe = cell.text.replace('|', "\\|");
            if cols[best_col].is_empty() {
                cols[best_col] = safe;
            } else {
                cols[best_col].push(' ');
                cols[best_col].push_str(&safe);
            }
        }
        out.push_str("| ");
        out.push_str(&cols.join(" | "));
        out.push_str(" |\n");
        if ridx == 0 {
            out.push_str("| ");
            out.push_str(&vec!["---"; ncols].join(" | "));
            out.push_str(" |\n");
        }
    }
    out
}

/// Converts a single column/region of words into clean Markdown paragraphs + GFM tables.
fn reconstruct_region_markdown(words: Vec<PdfWord>) -> String {
    let rows = cluster_into_rows(words);
    if rows.is_empty() {
        return String::new();
    }
    let split_rows: Vec<Vec<RowCell>> = rows.iter().map(|r| split_row_into_cells(r)).collect();

    let mut out = String::new();
    let mut i = 0usize;
    while i < split_rows.len() {
        // Detect tabular runs: >= 3 consecutive rows each containing >= 2 separated cells.
        if split_rows[i].len() >= 2 {
            let mut j = i;
            while j < split_rows.len() && split_rows[j].len() >= 2 {
                j += 1;
            }
            if j - i >= 3 {
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                out.push_str(&render_gfm_table(&split_rows[i..j]));
                out.push('\n');
                i = j;
                continue;
            }
        }
        let line: String = rows[i]
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&line);
        out.push('\n');
        i += 1;
    }
    out.trim().to_string()
}

/// Reconstructs an entire PDF document's Poppler `-tsv` word boxes into reading-order Markdown
/// with XY-cut 2-column de-interleaving and GFM pipe tables.
pub fn reconstruct_pdf_markdown_from_tsv(tsv: &str) -> String {
    let words = parse_poppler_tsv(tsv);
    if words.is_empty() {
        return String::new();
    }
    let mut by_page: std::collections::BTreeMap<usize, Vec<PdfWord>> =
        std::collections::BTreeMap::new();
    for w in words {
        by_page.entry(w.page).or_default().push(w);
    }

    let mut pages_out = Vec::with_capacity(by_page.len());
    for (_page_num, page_words) in by_page {
        if let Some(split_x) = detect_two_column_gutter(&page_words) {
            // Separate top full-width title/header rows above the 2-column region, then left col -> right col.
            let rows = cluster_into_rows(page_words);
            let mut top_spanning = Vec::new();
            let mut left_col = Vec::new();
            let mut right_col = Vec::new();
            let mut entered_columns = false;

            for row in rows {
                let row_min_x = row.iter().map(|w| w.x).fold(f32::INFINITY, f32::min);
                let row_max_x = row.iter().map(PdfWord::x_end).fold(0.0_f32, f32::max);
                let crosses_gutter = row_min_x < split_x - 10.0 && row_max_x > split_x + 10.0;
                // Check if there is actually a word bridging across `split_x` (true spanning title/banner).
                let has_bridging_word = row
                    .iter()
                    .any(|w| w.x < split_x - 2.0 && w.x_end() > split_x + 2.0);
                if !entered_columns && crosses_gutter && has_bridging_word {
                    top_spanning.extend(row);
                } else {
                    entered_columns = true;
                    for w in row {
                        if w.x + w.w * 0.5 < split_x {
                            left_col.push(w);
                        } else {
                            right_col.push(w);
                        }
                    }
                }
            }
            let mut parts = Vec::new();
            if !top_spanning.is_empty() {
                parts.push(reconstruct_region_markdown(top_spanning));
            }
            if !left_col.is_empty() {
                parts.push(reconstruct_region_markdown(left_col));
            }
            if !right_col.is_empty() {
                parts.push(reconstruct_region_markdown(right_col));
            }
            pages_out.push(parts.join("\n\n"));
        } else {
            pages_out.push(reconstruct_region_markdown(page_words));
        }
    }
    pages_out.join("\n\n")
}

fn run_bounded_cmd_stdout(cmd: &mut Command, timeout: Duration, max_bytes: u64) -> Option<Vec<u8>> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader_handle = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::new();
        (&mut stdout).take(max_bytes).read_to_end(&mut buf)?;
        let _ = std::io::copy(&mut stdout, &mut std::io::sink());
        Ok(buf)
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let bytes = reader_handle.join().ok()?.ok()?;
    status.success().then_some(bytes)
}

/// Bounded OCR fallback for image-only scanned PDFs (renders pages 1..=4 via `pdftoppm` and runs
/// `tesseract` with `OMP_THREAD_LIMIT=1`).
fn ocr_scanned_pdf_pages(path: &Path) -> Option<String> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!(
        "omafind-pdf-ocr-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).ok()?;
    let prefix = tmp_dir.join("page");
    let last_page = SCANNED_PDF_MAX_PAGES.to_string();

    let rendered = run_bounded_cmd_stdout(
        Command::new("pdftoppm")
            .args(["-gray", "-png", "-r", "150", "-f", "1", "-l", &last_page])
            .arg(path)
            .arg(&prefix),
        Duration::from_secs(10),
        64 * 1024,
    );
    if rendered.is_none() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return None;
    }

    let mut pngs: Vec<std::path::PathBuf> = std::fs::read_dir(&tmp_dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    pngs.sort();

    let mut combined = Vec::new();
    for png in pngs.into_iter().take(SCANNED_PDF_MAX_PAGES) {
        if let Some(bytes) = run_bounded_cmd_stdout(
            Command::new("tesseract")
                .env("OMP_THREAD_LIMIT", "1")
                .arg(&png)
                .arg("stdout")
                .args(["--oem", "1", "--psm", "6"]),
            OCR_PAGE_TIMEOUT,
            256 * 1024,
        ) {
            let txt = String::from_utf8_lossy(&bytes).trim().to_string();
            if !txt.is_empty() {
                combined.push(txt);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if combined.is_empty() {
        None
    } else {
        Some(combined.join("\n\n"))
    }
}

/// Full spatial PDF extraction pipeline:
/// 1. Poppler `pdftotext -tsv` -> XY-cut 2-column de-interleaving + GFM Markdown tables.
/// 2. Fallback to `pdftotext -layout` if `-tsv` is unsupported or yields empty text.
/// 3. Bounded `pdftoppm` -> `tesseract` OCR rescue for scanned image-only PDFs (`< 32` chars).
pub fn extract_pdf_text_spatial(path: &Path, allow_scanned_ocr: bool) -> Result<String, String> {
    if let Some(tsv_bytes) = run_bounded_cmd_stdout(
        Command::new("pdftotext")
            .args(["-tsv", "-nopgbrk"])
            .arg(path)
            .arg("-"),
        PDFTOTEXT_TIMEOUT,
        MAX_EXTRACTED_TEXT_BYTES,
    ) {
        let tsv = String::from_utf8_lossy(&tsv_bytes);
        let md = reconstruct_pdf_markdown_from_tsv(&tsv);
        if md.chars().filter(|c| c.is_alphanumeric()).count() >= 32 {
            return Ok(md);
        }
    }

    // Fallback to classic `-layout` if `-tsv` yielded sparse output.
    if let Some(raw_bytes) = run_bounded_cmd_stdout(
        Command::new("pdftotext")
            .args(["-layout", "-nopgbrk"])
            .arg(path)
            .arg("-"),
        PDFTOTEXT_TIMEOUT,
        MAX_EXTRACTED_TEXT_BYTES,
    ) {
        let text = String::from_utf8_lossy(&raw_bytes).into_owned();
        if text.chars().filter(|c| c.is_alphanumeric()).count() >= 32 {
            return Ok(text);
        }
    }

    // Scanned image-only PDF rescue via bounded `pdftoppm` + `tesseract`.
    if allow_scanned_ocr {
        if let Some(ocr) = ocr_scanned_pdf_pages(path) {
            return Ok(ocr);
        }
    }
    Ok(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tsv_word(page: usize, x: f32, y: f32, w: f32, text: &str) -> String {
        format!("5\t{page}\t1\t1\t1\t1\t{x:.1}\t{y:.1}\t{w:.1}\t10.0\t-1\t{text}\n")
    }

    #[test]
    fn reconstructs_aligned_pdf_table_into_gfm_markdown_pipe_table() {
        let mut tsv = String::from("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n");
        let rows = [
            (100.0, ["Service", "Period", "Amount"]),
            (116.0, ["CloudOne", "Dec2026", "$1200"]),
            (132.0, ["Northstar", "Jan2027", "$1850"]),
            (148.0, ["Storage", "Feb2027", "$420"]),
        ];
        for (y, cols) in rows {
            tsv.push_str(&tsv_word(1, 50.0, y, 50.0, cols[0]));
            tsv.push_str(&tsv_word(1, 210.0, y, 45.0, cols[1]));
            tsv.push_str(&tsv_word(1, 360.0, y, 40.0, cols[2]));
        }
        let md = reconstruct_pdf_markdown_from_tsv(&tsv);
        assert!(md.contains("| Service | Period | Amount |"), "got:\n{md}");
        assert!(md.contains("| --- | --- | --- |"), "got:\n{md}");
        assert!(md.contains("| CloudOne | Dec2026 | $1200 |"), "got:\n{md}");
        assert!(md.contains("| Northstar | Jan2027 | $1850 |"), "got:\n{md}");
    }

    #[test]
    fn xy_cut_deinterleaves_two_column_academic_paper() {
        let mut tsv = String::from("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n");
        for row_i in 0..6 {
            let y = 100.0 + row_i as f32 * 14.0;
            // Left column (x = 40..250)
            for (wi, tok) in ["LEFT_COL", "alpha", "beta", "gamma", "delta"].iter().enumerate() {
                tsv.push_str(&tsv_word(1, 40.0 + wi as f32 * 38.0, y, 32.0, tok));
            }
            // Right column (x = 320..530), clean 70pt vertical gutter!
            for (wi, tok) in ["RIGHT_COL", "one", "two", "three", "four"].iter().enumerate() {
                tsv.push_str(&tsv_word(1, 320.0 + wi as f32 * 38.0, y, 32.0, tok));
            }
        }
        let md = reconstruct_pdf_markdown_from_tsv(&tsv);
        let last_left = md.rfind("LEFT_COL").unwrap();
        let first_right = md.find("RIGHT_COL").unwrap();
        assert!(
            last_left < first_right,
            "all left-column text must precede right-column text:\n{md}"
        );
    }
}
