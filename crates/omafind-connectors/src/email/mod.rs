//! Standard IMAP + SMTP email connector.

pub mod actions;
pub mod idle;
pub mod mailbox;
pub mod parse;
mod sanitize;
pub mod smtp;
pub mod sync;
pub mod transport;

/// Compatibility facade re-exporting IMAP entrypoints cleanly.
pub mod imap {
    pub use super::actions::{
        archive_email_imap, execute_one_click_unsubscribe, set_email_seen_imap,
    };
    pub use super::idle::run_email_idle_listener;
    pub use super::sync::{
        enrich_email_headers_account, refetch_truncated_html_emails_account, sync_email_account,
    };
    pub use super::transport::verify_imap_login;
    pub use crate::ChangeCallback as EmailChangeCallback;
}

/// Shared archive-folder heuristic used across IMAP folder discovery and message parsing.
pub fn is_archive_folder(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "archive"
        || lower == "archives"
        || lower.ends_with("/archive")
        || lower == "[gmail]/all mail"
        || lower == "[google mail]/all mail"
}
