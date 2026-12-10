//! External data connectors (IMAP/SMTP email and opt-in read-only WhatsApp Multi-Device).

use std::sync::Arc;

pub mod email;
pub mod whatsapp;

/// Shared notification callback invoked by connectors when new messages or state changes commit.
pub type ChangeCallback = Arc<dyn Fn(&str) + Send + Sync>;
