//! Document & image text extraction for Markdown, PDF (`pdftotext`), plain text, source code,
//! and local images (header-only dimensions + bounded `tesseract` OCR).

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_EXTRACTED_TEXT_BYTES: u64 = 8 * 1024 * 1024;
const MAX_IMAGE_OCR_TEXT_BYTES: u64 = 256 * 1024;
const MAX_IMAGE_OCR_FILE_BYTES: u64 = 12 * 1024 * 1024;
const PDFTOTEXT_TIMEOUT: Duration = Duration::from_secs(15);
const TESSERACT_TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Debug, Clone)]
pub struct ExtractedDocument {
    pub source_type: &'static str,
    pub title: String,
    pub text: String,
}

fn classify_extension(ext_lower: &str) -> Option<&'static str> {
    match ext_lower {
        "md" | "markdown" | "mdx" => Some("markdown"),
        "pdf" => Some("pdf"),
        "tex" => Some("latex"),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" => Some("image"),
        "txt" | "org" | "rst" | "csv" | "tsv" | "json" | "toml" | "yaml" | "yml" | "ini"
        | "conf" => Some("text"),
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "sh" | "bash" | "lua" | "go" | "c"
        | "cpp" | "cc" | "h" | "hpp" | "css" | "html" | "sql" | "java" | "rb" => Some("code"),
        _ => None,
    }
}

pub fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| classify_extension(&e.to_ascii_lowercase()) == Some("image"))
}

pub fn is_supported_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| classify_extension(&e.to_ascii_lowercase()).is_some())
        .unwrap_or(false)
}

fn format_human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Runs `tesseract` with a strict 4s wall-clock timeout and 256 KiB output cap so indexing
/// screenshots/receipts/diagrams never stalls the daemon even on large photo directories.
fn run_bounded_tesseract(path: &Path) -> Option<String> {
    let mut child = Command::new("tesseract")
        .env("OMP_THREAD_LIMIT", "1")
        .arg(path)
        .arg("stdout")
        .args(["--oem", "1", "--psm", "6"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let mut stdout = child.stdout.take()?;
    let reader_handle = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::new();
        (&mut stdout)
            .take(MAX_IMAGE_OCR_TEXT_BYTES)
            .read_to_end(&mut buf)?;
        let _ = std::io::copy(&mut stdout, &mut std::io::sink());
        Ok(buf)
    });

    let deadline = Instant::now() + TESSERACT_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };

    let bytes = reader_handle.join().ok()?.ok()?;
    if !status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&bytes);
    let cleaned_lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty() && l.chars().any(|c| c.is_alphanumeric())
        })
        .collect();
    if cleaned_lines.is_empty() {
        None
    } else {
        Some(cleaned_lines.join("\n"))
    }
}

/// Extracts header-only dimensions, searchable filename/folder tokens, and optional bounded OCR
/// text from a local image file. Always returns a structured metadata document even without OCR.
pub fn extract_image_text(
    path: &Path,
    size_bytes: u64,
    ext_lower: &str,
    run_ocr: bool,
) -> String {
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image");
    let stem = path
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or(filename);
    let dims = image::image_dimensions(path).ok();
    let dims_label = match dims {
        Some((w, h)) => format!("{w}x{h}"),
        None => "unknown".to_string(),
    };

    // Split `_`/`-`/`.` so FTS5 unicode61 matches natural queries like "lattice diagram"
    // against snake_case/kebab-case filenames like `lattice_diagram_v2.png`.
    let keywords: Vec<&str> = stem
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .collect();

    let folder_hint: Vec<&str> = path
        .parent()
        .into_iter()
        .flat_map(|p| p.components())
        .rev()
        .take(3)
        .filter_map(|c| c.as_os_str().to_str())
        .filter(|s| !s.is_empty() && *s != "/" && *s != "home")
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let mut out = format!(
        "Image: {filename}\nDimensions: {dims_label} · Format: {} · Size: {}\n",
        ext_lower.to_ascii_uppercase(),
        format_human_bytes(size_bytes)
    );
    if !folder_hint.is_empty() {
        out.push_str(&format!("Folder: {}\n", folder_hint.join(" / ")));
    }
    if !keywords.is_empty() {
        out.push_str(&format!("Keywords: {}\n", keywords.join(" ")));
    }

    // Skip OCR on tiny UI icons (<120px) or huge raw images (>12 MB) to keep indexing snappy.
    let should_ocr = run_ocr
        && size_bytes <= MAX_IMAGE_OCR_FILE_BYTES
        && dims.is_none_or(|(w, h)| w >= 120 || h >= 120);
    if should_ocr {
        if let Some(ocr) = run_bounded_tesseract(path) {
            out.push_str("\nOCR Text:\n");
            out.push_str(&ocr);
            out.push('\n');
        }
    }
    out
}

fn infer_title(path: &Path, source_type: &str, text: &str) -> String {
    if source_type == "markdown" {
        for line in text.lines().take(20) {
            let trimmed = line.trim();
            if let Some(heading) = trimmed.strip_prefix("# ") {
                let h = heading.trim();
                if !h.is_empty() {
                    return h.chars().take(140).collect();
                }
            }
        }
    } else if source_type == "latex" {
        for line in text.lines().take(60) {
            let trimmed = line.trim();
            if let Some(after) = trimmed.strip_prefix("\\title{") {
                if let Some(end) = after.find('}') {
                    let h = after[..end].trim();
                    if !h.is_empty() && !h.contains('\\') {
                        return h.chars().take(140).collect();
                    }
                }
            }
        }
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Untitled")
        .to_string()
}

pub fn extract_document_text(
    path: &Path,
    max_file_size_mb: u64,
) -> Result<Option<ExtractedDocument>, String> {
    extract_document_text_with_opts(path, max_file_size_mb, true)
}

pub fn extract_document_text_with_opts(
    path: &Path,
    max_file_size_mb: u64,
    run_image_ocr: bool,
) -> Result<Option<ExtractedDocument>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat failed: {e}"))?;
    if !meta.is_file() {
        return Ok(None);
    }

    let effective_mb = if max_file_size_mb == 0 {
        25
    } else {
        max_file_size_mb
    };
    let max_bytes = effective_mb.saturating_mul(1024 * 1024);
    if meta.len() > max_bytes {
        return Ok(None);
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let Some(source_type) = classify_extension(&ext) else {
        return Ok(None);
    };

    let text = if source_type == "image" {
        extract_image_text(path, meta.len(), &ext, run_image_ocr)
    } else if source_type == "pdf" {
        let mut child = Command::new("pdftotext")
            .arg("-layout")
            .arg("-nopgbrk")
            .arg(path)
            .arg("-")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("pdftotext failed: {e}"))?;

        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "pdftotext stdout pipe missing".to_string())?;
        let reader_handle = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
            let mut buf = Vec::new();
            (&mut stdout)
                .take(MAX_EXTRACTED_TEXT_BYTES)
                .read_to_end(&mut buf)?;
            // Drain any excess output so `pdftotext` never blocks on a full pipe.
            let _ = std::io::copy(&mut stdout, &mut std::io::sink());
            Ok(buf)
        });

        let deadline = Instant::now() + PDFTOTEXT_TIMEOUT;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Ok(None);
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("pdftotext wait failed: {e}"));
                }
            }
        };

        let out_bytes = reader_handle
            .join()
            .map_err(|_| "pdftotext reader panicked".to_string())?
            .map_err(|e| format!("pdftotext read failed: {e}"))?;
        if !status.success() {
            return Ok(None);
        }
        String::from_utf8_lossy(&out_bytes).into_owned()
    } else {
        // Sniff the first 8 KiB for NUL bytes before reading large files into RAM.
        let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let mut head = [0u8; 8192];
        let n = file.read(&mut head).map_err(|e| format!("read failed: {e}"))?;
        if head[..n].contains(&0) {
            return Ok(None);
        }
        let read_cap = max_bytes.min(MAX_EXTRACTED_TEXT_BYTES);
        let mut bytes = Vec::with_capacity(meta.len().min(read_cap) as usize);
        bytes.extend_from_slice(&head[..n]);
        let remaining = read_cap.saturating_sub(n as u64);
        (&mut file)
            .take(remaining)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("read failed: {e}"))?;
        String::from_utf8_lossy(&bytes).into_owned()
    };

    if text.trim().is_empty() {
        return Ok(None);
    }

    let title = infer_title(path, source_type, &text);
    Ok(Some(ExtractedDocument {
        source_type,
        title,
        text,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_local_image_metadata_dimensions_and_keywords() {
        let dir = std::env::temp_dir().join(format!("omafind_img_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let img_path = dir.join("lattice_architecture_diagram.png");
        let img = image::RgbImage::from_fn(48, 32, |x, y| {
            image::Rgb([(x * 5) as u8, (y * 7) as u8, 128])
        });
        img.save(&img_path).expect("write test png");

        assert!(is_supported_file(&img_path));
        assert!(is_image_file(&img_path));
        let extracted = extract_document_text(&img_path, 25)
            .expect("extract ok")
            .expect("image extracted");
        assert_eq!(extracted.source_type, "image");
        assert_eq!(extracted.title, "lattice_architecture_diagram.png");
        assert!(extracted.text.contains("Dimensions: 48x32"));
        assert!(extracted.text.contains("Format: PNG"));
        assert!(extracted
            .text
            .contains("Keywords: lattice architecture diagram"));

        let _ = fs::remove_dir_all(&dir);
    }
}
