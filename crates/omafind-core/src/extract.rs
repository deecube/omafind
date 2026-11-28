use std::fs;
use std::path::Path;
use std::process::Command;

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
        "txt" | "org" | "rst" | "csv" | "tsv" | "log" | "json" | "toml" | "yaml" | "yml"
        | "ini" | "conf" => Some("text"),
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "sh" | "bash" | "lua" | "go" | "c"
        | "cpp" | "cc" | "h" | "hpp" | "css" | "html" | "sql" | "java" | "rb" => Some("code"),
        _ => None,
    }
}

pub fn is_supported_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| classify_extension(&e.to_ascii_lowercase()).is_some())
        .unwrap_or(false)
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
    let meta = fs::metadata(path).map_err(|e| format!("stat failed: {e}"))?;
    if !meta.is_file() {
        return Ok(None);
    }

    let max_bytes = max_file_size_mb.saturating_mul(1024 * 1024);
    if max_bytes > 0 && meta.len() > max_bytes {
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

    let text = if source_type == "pdf" {
        let output = Command::new("pdftotext")
            .arg("-layout")
            .arg("-nopgbrk")
            .arg(path)
            .arg("-")
            .output()
            .map_err(|e| format!("pdftotext failed: {e}"))?;
        if !output.status.success() {
            return Ok(None);
        }
        String::from_utf8_lossy(&output.stdout).into_owned()
    } else {
        let bytes = fs::read(path).map_err(|e| format!("read failed: {e}"))?;
        // Reject binary payloads containing NUL bytes
        if bytes.iter().take(8192).any(|&b| b == 0) {
            return Ok(None);
        }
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
