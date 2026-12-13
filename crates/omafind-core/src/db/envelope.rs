//! Lossless RFC 5322 / 2919 / 2369 / 8058 / 3834 email envelope metadata and ESP fingerprinting.
//!
//! Persisted as compact JSON in `messages.envelope_json` so classification, online FTRL-Proximal
//! preference learning, and the right-pane editorial reader operate on ground-truth transport
//! signals rather than brittle body-substring guesses.

use serde::{Deserialize, Serialize};

/// Recipient topology relative to the user's configured email addresses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipientRole {
    /// User is the sole direct recipient in `To:` (1:1 human correspondence signal).
    DirectSoleTo,
    /// User is explicitly in `To:` alongside other recipients.
    DirectMultiTo,
    /// User appears only in `Cc:` (informational / FYI).
    CcOnly,
    /// User is not listed in `To:`/`Cc:` (BCC, mailing list, or bulk blast).
    ListOrBcc,
    #[default]
    Unknown,
}

impl RecipientRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DirectSoleTo => "sole_to",
            Self::DirectMultiTo => "multi_to",
            Self::CcOnly => "cc_only",
            Self::ListOrBcc => "list_or_bcc",
            Self::Unknown => "unknown",
        }
    }
}

/// Compact transport, RFC header, and IMAP flag metadata attached to each indexed email.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EmailEnvelopeMeta {
    pub account: String,
    pub from_addr: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub to_addrs: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cc_addrs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_to_addr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_path_domain: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub list_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unsubscribe_url: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub has_list_unsubscribe: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub one_click_unsub: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_submitted: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precedence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub esp: Option<String>,
    pub recipient_role: RecipientRole,
    pub recipient_count: u16,
    #[serde(skip_serializing_if = "is_false")]
    pub has_in_reply_to: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub imap_answered: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub imap_flagged: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub imap_seen: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl EmailEnvelopeMeta {
    pub fn from_json(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "{}" {
            return Self::default();
        }
        serde_json::from_str(trimmed).unwrap_or_default()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn is_populated(&self) -> bool {
        !self.from_addr.is_empty()
            || !self.account.is_empty()
            || self.list_id.is_some()
            || self.has_list_unsubscribe
            || self.auto_submitted.is_some()
            || self.precedence.is_some()
            || self.esp.is_some()
            || self.recipient_role != RecipientRole::Unknown
    }

    /// True if `Reply-To` points to a different organizational domain or automated bounce address
    /// than `From:` (common in human-named corporate marketing blasts).
    pub fn has_reply_to_domain_mismatch(&self) -> bool {
        let Some(ref rt) = self.reply_to_addr else {
            return false;
        };
        let from_dom = domain_of(&self.from_addr);
        let rt_dom = domain_of(rt);
        !from_dom.is_empty() && !rt_dom.is_empty() && from_dom != rt_dom
    }
}

fn domain_of(addr: &str) -> &str {
    addr.trim()
        .rsplit_once('@')
        .map(|(_, d)| d.trim())
        .unwrap_or("")
}

/// Identifies common Email Service Providers (ESPs) and editorial newsletter platforms from
/// `Return-Path` domain, `Message-ID` domain, `Feedback-ID`, or `X-Mailer` headers.
pub fn detect_esp_fingerprint(
    return_path_domain: Option<&str>,
    message_id: Option<&str>,
    feedback_id: Option<&str>,
    x_mailer: Option<&str>,
    list_id: Option<&str>,
) -> Option<String> {
    let mut hay = String::new();
    for v in [
        return_path_domain,
        message_id,
        feedback_id,
        x_mailer,
        list_id,
    ]
    .into_iter()
    .flatten()
    {
        hay.push_str(&v.to_ascii_lowercase());
        hay.push(' ');
    }
    if hay.is_empty() {
        return None;
    }
    const ESP_RULES: &[(&str, &str)] = &[
        ("substack.com", "substack"),
        ("beehiiv.com", "beehiiv"),
        ("buttondown.email", "buttondown"),
        ("ghost.io", "ghost"),
        ("convertkit", "convertkit"),
        ("ck.page", "convertkit"),
        ("sendgrid.net", "sendgrid"),
        ("amazonses.com", "amazonses"),
        ("mcsv.net", "mailchimp"),
        ("mcdlv.net", "mailchimp"),
        ("mandrillapp.com", "mandrill"),
        ("mailgun.org", "mailgun"),
        ("mailgun.net", "mailgun"),
        ("postmarkapp.com", "postmark"),
        ("sparkpostmail.com", "sparkpost"),
        ("klaviyo", "klaviyo"),
        ("hubspot", "hubspot"),
        ("hs-send.com", "hubspot"),
        ("mktomail.com", "marketo"),
        ("marketo", "marketo"),
        ("salesforce.com", "salesforce"),
        ("exacttarget.com", "salesforce"),
        ("braze", "braze"),
        ("customer.io", "customerio"),
        ("intercom-mail.com", "intercom"),
        ("zendesk.com", "zendesk"),
        ("freshdesk.com", "freshdesk"),
        ("brevo.com", "brevo"),
        ("sendinblue.com", "brevo"),
        ("mailjet.com", "mailjet"),
        ("constantcontact", "constantcontact"),
        ("rsgsv.net", "mailchimp"),
        ("cmail19.com", "campaignmonitor"),
        ("cmail20.com", "campaignmonitor"),
        ("sailthru.com", "sailthru"),
        ("iterable.com", "iterable"),
        ("cleverTap", "clevertap"),
        ("clevertap", "clevertap"),
        ("netcoresmartech.com", "netcore"),
        ("pepipost.com", "netcore"),
        ("gupshup", "gupshup"),
        ("moengage", "moengage"),
    ];
    for (needle, label) in ESP_RULES {
        if hay.contains(needle) {
            return Some((*label).to_string());
        }
    }
    None
}

/// Computes the user's recipient topology (`DirectSoleTo`, `DirectMultiTo`, `CcOnly`, `ListOrBcc`)
/// given raw `To:` and `Cc:` email addresses and the account's own address.
pub fn compute_recipient_role(
    to_addrs: &[String],
    cc_addrs: &[String],
    account_email: &str,
) -> RecipientRole {
    let own = account_email.trim().to_ascii_lowercase();
    if own.is_empty() {
        if to_addrs.len() == 1 && cc_addrs.is_empty() {
            return RecipientRole::DirectSoleTo;
        }
        return RecipientRole::Unknown;
    }
    let in_to = to_addrs.iter().any(|a| a.eq_ignore_ascii_case(&own));
    let in_cc = cc_addrs.iter().any(|a| a.eq_ignore_ascii_case(&own));
    if in_to {
        if to_addrs.len() <= 1 && cc_addrs.is_empty() {
            RecipientRole::DirectSoleTo
        } else {
            RecipientRole::DirectMultiTo
        }
    } else if in_cc {
        RecipientRole::CcOnly
    } else {
        RecipientRole::ListOrBcc
    }
}
