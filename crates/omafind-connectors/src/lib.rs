//! External data connectors (IMAP/SMTP email and opt-in read-only WhatsApp Multi-Device).

use std::sync::{Arc, Mutex};

pub mod email;
pub mod whatsapp;

/// Shared notification callback invoked by connectors when new messages or state changes commit.
pub type ChangeCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Shared live health slot for a background connector (`None` = healthy or starting up normally;
/// `Some(reason)` = startup, auth, or connection failure). Follows the Unix Rule of Silence:
/// surfaces diagnostics only when something is actually broken.
#[derive(Clone, Default)]
pub struct ConnectorHealthSlot {
    error: Arc<Mutex<Option<String>>>,
}

impl ConnectorHealthSlot {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_ok(&self) {
        if let Ok(mut guard) = self.error.lock() {
            *guard = None;
        }
    }

    pub fn set_error(&self, message: impl Into<String>) {
        if let Ok(mut guard) = self.error.lock() {
            *guard = Some(message.into());
        }
    }

    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }
}
