//! IMAP mailbox mirroring for omafind-composed mail.
//!
//! SMTP submission only *delivers* a message; it never files a copy anywhere (Gmail is the
//! exception). Native clients (Apple Mail, iOS Mail, Outlook) `APPEND` their own copies into the
//! account's Drafts / Sent folders, which is why mail sent by omafind was invisible in iCloud
//! Mail. This module provides the primitives the daemon's mirror reconciler uses to:
//!
//! - `APPEND` a pending draft into the provider's Drafts folder (`\Draft \Seen`),
//! - replace / remove that copy by its content-addressed `Message-ID`,
//! - `APPEND` the sent message into the Sent folder (`\Seen`) with its real `Message-ID`, so
//!   the regular IMAP sync later de-duplicates it against the locally indexed sent copy.

use super::smtp::build_draft_message;
use super::transport::{connect_imap_session, ImapSession};
use async_imap::types::NameAttribute;
use futures::TryStreamExt;
use omafind_core::config::EmailConnectorConfig;
use omafind_core::db::DraftRecord;
use omafind_core::policy::PolicyMatcher;
use omafind_core::vault::EmailCredentials;
use std::time::Duration;

const IMAP_OP_TIMEOUT: Duration = Duration::from_secs(30);

/// Well-known mailbox roles (RFC 6154 SPECIAL-USE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialFolder {
    Drafts,
    Sent,
}

impl SpecialFolder {
    fn name_candidates(self) -> &'static [&'static str] {
        match self {
            // iCloud: `Drafts`; Gmail: `[Gmail]/Drafts`; Courier/Dovecot namespaces: `INBOX.Drafts`.
            SpecialFolder::Drafts => &[
                "Drafts",
                "[Gmail]/Drafts",
                "[Google Mail]/Drafts",
                "INBOX.Drafts",
                "INBOX/Drafts",
                "Draft",
            ],
            // iCloud: `Sent Messages`; Gmail: `[Gmail]/Sent Mail`; Outlook: `Sent Items`.
            SpecialFolder::Sent => &[
                "Sent Messages",
                "Sent",
                "[Gmail]/Sent Mail",
                "[Google Mail]/Sent Mail",
                "Sent Items",
                "Sent Mail",
                "INBOX.Sent",
                "INBOX/Sent",
            ],
        }
    }

    fn matches_attr(self, attr: &NameAttribute<'_>) -> bool {
        matches!(
            (self, attr),
            (SpecialFolder::Drafts, NameAttribute::Drafts) | (SpecialFolder::Sent, NameAttribute::Sent)
        )
    }
}

/// Content-addressed `Message-ID` for a draft revision: a changed subject/body/recipients/
/// attachments yields a new ID, letting the reconciler detect stale server copies precisely.
pub fn draft_mirror_message_id(cfg: &EmailConnectorConfig, draft_id: &str, digest: &str) -> String {
    let domain = cfg
        .email_address
        .rsplit_once('@')
        .map(|(_, d)| d.trim())
        .filter(|d| !d.is_empty())
        .unwrap_or("omafind.local");
    let short: String = digest.chars().filter(char::is_ascii_alphanumeric).take(16).collect();
    format!("<omafind-draft.{draft_id}.{short}@{domain}>")
}

/// Renders the exact RFC 5322 bytes for `draft` with the given `Message-ID`.
pub async fn render_draft_rfc822(
    cfg: &EmailConnectorConfig,
    policy: &PolicyMatcher,
    max_attachment_mb: u64,
    draft: &DraftRecord,
    message_id: &str,
) -> Result<Vec<u8>, String> {
    let built = build_draft_message(cfg, policy, max_attachment_mb, draft, message_id).await?;
    Ok(built.message.formatted())
}

fn sanitize_message_id_for_search(message_id: &str) -> Result<String, String> {
    let bare = message_id.trim().trim_start_matches('<').trim_end_matches('>').trim();
    if bare.is_empty()
        || !bare.contains('@')
        || bare.bytes().any(|b| !(33..=126).contains(&b) || matches!(b, b'"' | b'\\' | b'<' | b'>'))
    {
        return Err(format!("Refusing unsafe Message-ID for IMAP SEARCH: {message_id:?}"));
    }
    Ok(bare.to_string())
}

/// One authenticated IMAP connection reused across a batch of mirror operations.
pub struct MailboxMirrorSession {
    session: ImapSession,
    uidplus: bool,
    mailboxes: Option<Vec<(String, Vec<SpecialFolder>)>>,
    selected: Option<String>,
}

impl MailboxMirrorSession {
    pub async fn connect(cfg: &EmailConnectorConfig, creds: &EmailCredentials) -> Result<Self, String> {
        let mut session = connect_imap_session(
            &cfg.imap_host,
            cfg.imap_port,
            cfg.imap_username(),
            &creds.imap_password,
        )
        .await?;
        let caps = tokio::time::timeout(Duration::from_secs(10), session.capabilities())
            .await
            .ok()
            .and_then(Result::ok);
        let uidplus = caps.as_ref().is_some_and(|c| c.has_str("UIDPLUS"));
        Ok(Self {
            session,
            uidplus,
            mailboxes: None,
            selected: None,
        })
    }

    async fn load_mailboxes(&mut self) -> Result<&[(String, Vec<SpecialFolder>)], String> {
        if self.mailboxes.is_none() {
            let stream = tokio::time::timeout(IMAP_OP_TIMEOUT, self.session.list(Some(""), Some("*")))
                .await
                .map_err(|_| "IMAP LIST timed out".to_string())?
                .map_err(|e| format!("IMAP LIST failed: {e}"))?;
            let names = tokio::time::timeout(IMAP_OP_TIMEOUT, stream.try_collect::<Vec<_>>())
                .await
                .map_err(|_| "IMAP LIST read timed out".to_string())?
                .map_err(|e| format!("IMAP LIST read failed: {e}"))?;
            let boxes = names
                .iter()
                .filter(|n| !n.attributes().iter().any(|a| matches!(a, NameAttribute::NoSelect)))
                .map(|n| {
                    let roles = [SpecialFolder::Drafts, SpecialFolder::Sent]
                        .into_iter()
                        .filter(|r| n.attributes().iter().any(|a| r.matches_attr(a)))
                        .collect();
                    (n.name().to_string(), roles)
                })
                .collect();
            self.mailboxes = Some(boxes);
        }
        Ok(self.mailboxes.as_deref().unwrap_or_default())
    }

    /// Resolves the account's Drafts / Sent mailbox: SPECIAL-USE attribute first, then
    /// well-known provider names (case-insensitive). Never creates folders.
    pub async fn resolve_folder(&mut self, kind: SpecialFolder) -> Result<String, String> {
        let boxes = self.load_mailboxes().await?;
        if let Some((name, _)) = boxes.iter().find(|(_, roles)| roles.contains(&kind)) {
            return Ok(name.clone());
        }
        for cand in kind.name_candidates() {
            if let Some((name, _)) = boxes.iter().find(|(n, _)| n.eq_ignore_ascii_case(cand)) {
                return Ok(name.clone());
            }
        }
        Err(format!("No {kind:?} mailbox found on the IMAP server."))
    }

    async fn select(&mut self, folder: &str) -> Result<(), String> {
        if self.selected.as_deref() == Some(folder) {
            return Ok(());
        }
        tokio::time::timeout(IMAP_OP_TIMEOUT, self.session.select(folder))
            .await
            .map_err(|_| format!("IMAP SELECT {folder} timed out"))?
            .map_err(|e| format!("IMAP SELECT {folder} failed: {e}"))?;
        self.selected = Some(folder.to_string());
        Ok(())
    }

    /// `APPEND`s raw RFC 5322 bytes into `folder` with the given flag list (e.g. `(\Seen \Draft)`).
    pub async fn append(&mut self, folder: &str, flags: &str, raw: &[u8]) -> Result<(), String> {
        if folder.contains('"')
            || folder.contains('\\')
            || folder.contains('\r')
            || folder.contains('\n')
        {
            return Err(format!("Refusing to APPEND into unsafe mailbox name {folder:?}"));
        }
        let timeout = Duration::from_secs(30 + (raw.len() as u64 / (256 * 1024)) * 5);
        tokio::time::timeout(timeout, self.session.append(folder, Some(flags), None, raw))
            .await
            .map_err(|_| format!("IMAP APPEND to {folder} timed out"))?
            .map_err(|e| format!("IMAP APPEND to {folder} failed: {e}"))
    }

    /// UIDs in `folder` whose `Message-ID` header equals `message_id`.
    pub async fn find_message_id(&mut self, folder: &str, message_id: &str) -> Result<Vec<u32>, String> {
        let bare = sanitize_message_id_for_search(message_id)?;
        self.select(folder).await?;
        let uids = tokio::time::timeout(
            IMAP_OP_TIMEOUT,
            self.session.uid_search(format!("HEADER Message-ID \"{bare}\"")),
        )
        .await
        .map_err(|_| "IMAP UID SEARCH timed out".to_string())?
        .map_err(|e| format!("IMAP UID SEARCH failed: {e}"))?;
        let mut v: Vec<u32> = uids.into_iter().collect();
        v.sort_unstable();
        Ok(v)
    }

    /// Permanently removes every message in `folder` whose `Message-ID` equals `message_id`.
    /// Uses `UID EXPUNGE` (UIDPLUS) so unrelated `\Deleted` messages are never purged; without
    /// UIDPLUS a plain `EXPUNGE` is only issued in the Drafts folder. Returns the count removed.
    pub async fn delete_message_id(
        &mut self,
        folder: &str,
        message_id: &str,
        allow_plain_expunge: bool,
    ) -> Result<usize, String> {
        let uids = self.find_message_id(folder, message_id).await?;
        if uids.is_empty() {
            return Ok(0);
        }
        let uid_set = uids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        let store = tokio::time::timeout(
            IMAP_OP_TIMEOUT,
            self.session.uid_store(&uid_set, "+FLAGS.SILENT (\\Deleted)"),
        )
        .await
        .map_err(|_| "IMAP UID STORE \\Deleted timed out".to_string())?
        .map_err(|e| format!("IMAP UID STORE \\Deleted failed: {e}"))?;
        let _ = tokio::time::timeout(IMAP_OP_TIMEOUT, store.try_collect::<Vec<_>>()).await;
        if self.uidplus {
            let exp = tokio::time::timeout(IMAP_OP_TIMEOUT, self.session.uid_expunge(&uid_set))
                .await
                .map_err(|_| "IMAP UID EXPUNGE timed out".to_string())?
                .map_err(|e| format!("IMAP UID EXPUNGE failed: {e}"))?;
            let _ = tokio::time::timeout(IMAP_OP_TIMEOUT, exp.try_collect::<Vec<_>>()).await;
        } else if allow_plain_expunge {
            let exp = tokio::time::timeout(IMAP_OP_TIMEOUT, self.session.expunge())
                .await
                .map_err(|_| "IMAP EXPUNGE timed out".to_string())?
                .map_err(|e| format!("IMAP EXPUNGE failed: {e}"))?;
            let _ = tokio::time::timeout(IMAP_OP_TIMEOUT, exp.try_collect::<Vec<_>>()).await;
        }
        Ok(uids.len())
    }

    pub async fn logout(mut self) {
        let _ = tokio::time::timeout(Duration::from_secs(5), self.session.logout()).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_mirror_ids_are_content_addressed_and_search_safe() {
        let cfg = EmailConnectorConfig {
            email_address: "me@icloud.com".into(),
            ..Default::default()
        };
        let a = draft_mirror_message_id(&cfg, "dr_1", "abc123def456ffff0000");
        let b = draft_mirror_message_id(&cfg, "dr_1", "0000abc123def456ffff");
        assert_eq!(a, "<omafind-draft.dr_1.abc123def456ffff@icloud.com>");
        assert_ne!(a, b);
        assert!(sanitize_message_id_for_search(&a).is_ok());
        assert!(sanitize_message_id_for_search("<x\"y@z>").is_err());
        assert!(sanitize_message_id_for_search("no-at-sign").is_err());
    }
}
