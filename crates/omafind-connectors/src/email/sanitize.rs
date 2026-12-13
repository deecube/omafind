//! Re-exports the single-source-of-truth HTML-to-Markdown-lite email sanitizer from `omafind-core`.

pub(crate) use omafind_core::email_html::{normalize_subject_for_thread, select_best_mime_body};
