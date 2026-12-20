//! Deterministic zero-LLM email hygiene classifier, sender rollup, receipt finder,
//! awaiting-reply detector, and safe local promo/spam pruning.

use super::attention::{is_draft_folder, is_sent_folder};
use super::contacts::{is_automated_email_address, parse_identity, unwrap_privacy_relay_email};
use super::query::{escape_like, trim_snippet};
use super::{IndexDb, MessageHit};
use crate::redact::redact_secrets;
use crate::util::{format_unix_local, unix_secs};
use rusqlite::{params, params_from_iter, types::Value, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MailCategory {
    Personal,
    Receipt,
    Newsletter,
    Automated,
    Promo,
}

impl MailCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Personal => "personal",
            Self::Receipt => "receipt",
            Self::Newsletter => "newsletter",
            Self::Automated => "automated",
            Self::Promo => "promo",
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "receipt" | "invoice" => Self::Receipt,
            "newsletter" | "digest" => Self::Newsletter,
            "automated" | "otp" | "alert" => Self::Automated,
            "promo" | "spam" | "marketing" => Self::Promo,
            _ => Self::Personal,
        }
    }

    /// Relative ranking boost/penalty applied to FTS5 hits so personal & receipt emails
    /// naturally outrank incidental marketing or newsletter matches without hiding them when directly queried.
    pub fn search_bonus(raw: &str) -> f64 {
        match raw.trim() {
            "personal" | "" => 2.2,
            "receipt" => 1.8,
            "newsletter" => -0.4,
            "automated" => -1.0,
            "promo" => -2.5,
            _ => 0.0,
        }
    }
}

pub(crate) fn is_verified_editorial_domain(addr: &str) -> bool {
    domain_matches(addr, "substack.com")
        || domain_matches(addr, "beehiiv.com")
        || domain_matches(addr, "buttondown.email")
        || domain_matches(addr, "ghost.io")
        || domain_matches(addr, "ck.page")
        || domain_matches(addr, "finshots.in")
        || domain_matches(addr, "thejuggernaut.com")
        || domain_matches(addr, "morningbrew.com")
        || domain_matches(addr, "tldrnewsletter.com")
        || domain_matches(addr, "stratechery.com")
        || domain_matches(addr, "every.to")
        || domain_matches(addr, "bytebytego.com")
        || domain_matches(addr, "pragmaticengineer.com")
        || domain_matches(addr, "lennysnewsletter.com")
        || domain_matches(addr, "ben-evans.com")
        || domain_matches(addr, "the-ken.com")
        || domain_matches(addr, "theken.com")
        || addr == "thebatch@deeplearning.ai"
        || addr.starts_with("newsletters-noreply@linkedin.com")
}

/// Deterministic zero-LLM email classifier operating on sender, subject, bounded body,
/// and attachment filenames (~0.01ms per message — classifies 13k+ emails in <200ms).
pub fn classify_email_message(
    sender: &str,
    subject: &str,
    body: &str,
    attachments_json: &str,
    folder: &str,
) -> MailCategory {
    let sender_l = sender.trim().to_ascii_lowercase();
    let subj_l = subject.trim().to_ascii_lowercase();
    let folder_l = folder.trim().to_ascii_lowercase();
    let body_head: String = body.chars().take(3500).collect();
    let total_chars = body.chars().count();
    let body_tail: String = if total_chars > 3500 {
        body.chars()
            .skip(total_chars.saturating_sub(2800))
            .collect()
    } else {
        String::new()
    };
    let has_preheader_pad = body_head.contains("            ");
    let body_l = if body_tail.is_empty() {
        body_head.to_ascii_lowercase()
    } else {
        format!(
            "{}\n{}",
            body_head.to_ascii_lowercase(),
            body_tail.to_ascii_lowercase()
        )
    };
    let att_l = attachments_json.to_ascii_lowercase();

    let id = parse_identity(sender);
    let unwrapped_relay = unwrap_privacy_relay_email(&id.email_addr);
    let addr = unwrapped_relay
        .as_deref()
        .unwrap_or(id.email_addr.as_str());
    let auto_addr = is_automated_email_address(&id.email_addr)
        || is_automated_email_address(addr)
        || sender_l.contains("noreply")
        || sender_l.contains("no-reply")
        || sender_l.contains("do-not-reply");

    let has_unsubscribe = body_l.contains("unsubscribe")
        || body_l.contains("manage preferences")
        || body_l.contains("update your preferences")
        || body_l.contains("update preferences")
        || body_l.contains("email preferences")
        || body_l.contains("subscription preferences")
        || body_l.contains("you are receiving this")
        || body_l.contains("you're receiving this")
        || body_l.contains("do not wish to receive")
        || body_l.contains("don't wish to receive")
        || body_l.contains("no longer wish to receive")
        || body_l.contains("stop receiving")
        || body_l.contains("opt out")
        || body_l.contains("opt-out")
        || body_l.contains("view in browser")
        || body_l.contains("view in web browser")
        || body_l.contains("view this email in your browser")
        || body_l.contains("view this in web browser")
        || body_l.contains("view this message in html");

    let has_esp_tracking = body_l.contains("convertkit")
        || body_l.contains("list-manage.com")
        || body_l.contains("sendgrid")
        || body_l.contains("klaviyo")
        || body_l.contains("hubspot")
        || body_l.contains("awstrack.me")
        || body_l.contains("campaign-archive")
        || body_l.contains("mailchimp");

    let receipt_kw = [
        "invoice",
        "tax invoice",
        "receipt",
        "payment confirmation",
        "payment received",
        "order confirmation",
        "order #",
        "booking confirmed",
        "e-ticket",
        "boarding pass",
        "itinerary",
        "statement is ready",
        "account statement",
        "e-bill",
        "ebill",
        "billing statement",
        "bill payment",
        "transaction alert",
        "payout",
        "salary slip",
        "payslip",
    ];
    let has_receipt_subj = receipt_kw.iter().any(|k| subj_l.contains(k));
    let has_receipt_att = att_l.contains("invoice")
        || att_l.contains("receipt")
        || att_l.contains("statement")
        || att_l.contains("ticket")
        || att_l.contains("itinerary");
    let has_receipt_body = body_l.contains("invoice #")
        || body_l.contains("invoice number")
        || body_l.contains("receipt #")
        || body_l.contains("amount paid")
        || body_l.contains("total paid")
        || body_l.contains("order total");

    let promo_kw = [
        "% off",
        "percent off",
        "flash sale",
        "limited time offer",
        "limited-time offer",
        "limited period offer",
        "new year offer",
        "festive offer",
        "festive special",
        "christmas special",
        "diwali offer",
        "exclusive offer",
        "exclusive deal",
        "special offer",
        "special offers",
        "banking privileges",
        "exclusive privileges",
        "complimentary access",
        "pre-approved",
        "preapproved",
        "instant loan",
        "credit card offer",
        "deal of the day",
        "deals for you",
        "shop now",
        "buy now",
        "claim your",
        "redeem now",
        "upgrade to pro",
        "upgrade to premium",
        "upgrade your plan",
        "start your free trial",
        "promo code",
        "coupon",
        "discount code",
        "black friday",
        "cyber monday",
        "clearance sale",
        "big billion",
        "great indian festival",
        "save up to",
        "last chance",
        "ends tonight",
        "flat 50%",
        "flat 40%",
        "flat 30%",
        "free shipping",
        "win a ",
        "prize",
        "you've been selected",
        "come back to netflix",
        "restart your membership",
    ];
    let has_promo_subj = promo_kw.iter().any(|k| subj_l.contains(k));
    let has_promo_body = promo_kw.iter().any(|k| body_l.contains(k));
    let is_pipe_marketing = !subj_l.starts_with("re:")
        && subj_l.contains(" | ")
        && [
            "special",
            "privileges",
            "offer",
            "exclusive",
            "complimentary",
            "discount",
            "sale",
        ]
        .iter()
        .any(|w| subj_l.contains(w));
    let promo_domain = addr.contains("@marketing.")
        || addr.contains("@promo.")
        || addr.contains("@offers.")
        || addr.contains("@deals.")
        || addr.contains("@mailer.")
        || addr.contains("@campaigns.")
        || addr.contains("@join.")
        || domain_matches(addr, "agoda-emails.com")
        || domain_matches(addr, "email.vixen.com")
        || domain_matches(addr, "xconfessions.com")
        || domain_matches(addr, "erikalust.com");
    let promo_sender = promo_domain
        || addr.starts_with("demand@")
        || addr.starts_with("offers@")
        || addr.starts_with("promo@")
        || addr.starts_with("promotions@")
        || addr.starts_with("marketing@")
        || addr.starts_with("mailers@")
        || addr.starts_with("deals@")
        || addr.starts_with("sales@")
        || sender_l.contains("offers@")
        || sender_l.contains("promo@")
        || sender_l.contains("promotions@")
        || sender_l.contains("marketing@")
        || sender_l.contains("mailers@")
        || sender_l.contains("deals@")
        || sender_l.contains("sales@")
        || sender_l.contains("special offers")
        || (sender_l.contains("newsletter@") && has_promo_subj);

    let is_role_blast = (addr.starts_with("talk@")
        || addr.starts_with("hello@")
        || addr.starts_with("updates@")
        || addr.starts_with("team@")
        || addr.starts_with("digest@"))
        && (has_unsubscribe || has_preheader_pad || has_esp_tracking);

    if folder_l.contains("spam") || folder_l.contains("junk") {
        return MailCategory::Promo;
    }

    // Receipts/invoices win before automated/promo (unless obvious hard-sell spam subject).
    if (has_receipt_subj || has_receipt_att || has_receipt_body)
        && !has_promo_subj
        && !is_pipe_marketing
    {
        return MailCategory::Receipt;
    }

    if promo_sender
        || has_promo_subj
        || is_pipe_marketing
        || (has_unsubscribe && has_promo_body)
        || (has_preheader_pad && has_promo_body)
    {
        return MailCategory::Promo;
    }

    let otp_or_notice_kw = [
        "verification code",
        "verify your email",
        "verify your account",
        "confirm your email",
        "one-time password",
        "one time password",
        "security code",
        "otp is",
        "your otp",
        "here's your pin",
        "here is your pin",
        "your pin ",
        "login code",
        "passcode",
        "reset your password",
        "password reset",
        "password was successfully reset",
        "password has been reset",
        "your password was",
        "new sign-in",
        "sign-in alert",
        "security alert",
        "two-factor",
        "2fa",
        "out for delivery",
        "has shipped",
        "tracking number",
        "rules and regulations",
        "terms of service",
        "quarterly notice",
        "annual notice",
        "legal notice",
        "policy update",
        "your feedback is valuable",
        "share your feedback",
        "rate your experience",
        "how did we do",
        "customer satisfaction",
    ];
    let is_survey_or_social_auto = addr.starts_with("csat@")
        || addr.starts_with("survey@")
        || addr.starts_with("security-noreply@")
        || addr.starts_with("notifications-noreply@")
        || addr.starts_with("messages-noreply@")
        || addr.starts_with("updates-noreply@")
        || addr.starts_with("jobalerts-noreply@")
        || (domain_matches(addr, "linkedin.com") && !addr.starts_with("newsletters-noreply@"))
        || domain_matches(addr, "github.com")
        || addr.contains("@custcomm.")
        || addr.contains("@customercomm.")
        || addr.starts_with("services@customer.");
    if is_survey_or_social_auto
        || otp_or_notice_kw
            .iter()
            .any(|k| subj_l.contains(k) || body_l.contains(k))
    {
        return MailCategory::Automated;
    }

    // Strict editorial Newsletter classification: reserved for genuine publications, Substack/Beehiiv/
    // ConvertKit/Medium/Quora/Juggernaut/Batch digests, and explicit newsletter/digest editions —
    // never a catch-all for generic automated or ESP-tracked commercial notifications.
    let editorial_subj_kw = [
        "daily digest",
        "weekly digest",
        "monthly digest",
        "weekly roundup",
        "weekly briefing",
        "morning briefing",
        "issue #",
        "edition #",
        "substack",
        "changelog",
    ];
    let is_editorial_platform = is_verified_editorial_domain(addr)
        || (domain_matches(addr, "medium.com")
            && (subj_l.contains("digest")
                || sender_l.contains("digest")
                || subj_l.contains("stories")))
        || (domain_matches(addr, "quora.com")
            && (subj_l.contains("digest") || sender_l.contains("digest")))
        || (domain_matches(addr, "readwise.io")
            && (subj_l.contains("wise") || subj_l.contains("weekly") || sender_l.contains("readwise")))
        || body_l.contains("convertkit");
    let is_corporate_notice_domain = domain_matches(addr, "e.zoom.us")
        || domain_matches(addr, "zoom.us")
        || domain_matches(addr, "insideapple.apple.com")
        || domain_matches(addr, "email.apple.com")
        || domain_matches(addr, "mail.adobe.com")
        || domain_matches(addr, "netflix.com");
    let is_editorial_sender = !is_corporate_notice_domain
        && (addr.starts_with("newsletter@")
            || addr.starts_with("digest@")
            || addr.starts_with("daily@")
            || addr.starts_with("weekly@")
            || addr.contains("@newsletter.")
            || sender_l.contains("newsletter")
            || sender_l.contains("weekly")
            || sender_l.contains("daily digest")
            || sender_l.contains("digest")
            || sender_l.contains("bulletin"));

    if is_editorial_platform
        || is_editorial_sender
        || (!is_corporate_notice_domain && editorial_subj_kw.iter().any(|k| subj_l.contains(k)))
    {
        if has_promo_body || promo_sender {
            return MailCategory::Promo;
        }
        return MailCategory::Newsletter;
    }

    if auto_addr
        || has_unsubscribe
        || has_esp_tracking
        || is_role_blast
        || (has_preheader_pad && !subj_l.starts_with("re:"))
    {
        return MailCategory::Automated;
    }

    MailCategory::Personal
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailCursor {
    pub sent_at: i64,
    pub rowid: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailPageResult {
    pub hits: Vec<MessageHit>,
    pub next_cursor: Option<MailCursor>,
    pub total_count: usize,
    pub has_more: bool,
    /// Message IDs within `hits` that currently have `is_read == 0` (unread).
    #[serde(default)]
    pub unread_ids: Vec<String>,
}

/// Metadata required by the daemon to perform IMAP write-back (archive / mark-read) or
/// RFC 8058 unsubscribe / snooze on a specific synced email.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmailActionTarget {
    pub id: String,
    pub thread_id: String,
    pub chat_or_folder: String,
    pub sender: String,
    pub subject: String,
    pub imap_uid: u32,
    pub imap_uid_validity: u32,
    pub is_read: bool,
    pub archived: bool,
    pub snoozed_until: i64,
    pub envelope_json: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailTriageStats {
    pub total_emails: usize,
    pub personal: usize,
    pub receipt: usize,
    pub newsletter: usize,
    pub automated: usize,
    pub promo: usize,
    pub embedded_emails: usize,
    pub embed_eligible_remaining: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MailSenderStat {
    pub sender: String,
    pub email_addr: String,
    pub primary_category: String,
    pub count: usize,
    pub promo_count: usize,
    pub receipt_count: usize,
    pub last_sent_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailAwaitReplyItem {
    pub thread_id: String,
    #[serde(default)]
    pub latest_message_id: String,
    #[serde(default)]
    pub channel: String,
    pub sender: String,
    pub subject: String,
    pub sent_at: i64,
    pub days_waiting: i64,
    pub snippet: String,
    pub category: String,
    #[serde(default)]
    pub signal_score: f64,
    #[serde(default)]
    pub signal_reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailAffinityRecord {
    pub target_key: String,
    pub affinity_score: f64,
    pub forced_category: String,
    pub positive_events: usize,
    pub negative_events: usize,
    pub last_event_at: i64,
    pub last_reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailPruneResult {
    pub matched: usize,
    pub deleted: usize,
    pub dry_run: bool,
    /// Estimated raw payload + FTS overhead bytes recoverable for matched rows.
    #[serde(default)]
    pub estimated_bytes: u64,
}

/// Shared cap on sources exposed by `/digest` (used by both markdown `[M#]` formatting and the
/// TUI Sources drawer so the drawer never silently clips digest items).
pub const DIGEST_SOURCE_CAP: usize = 24;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MailDigest {
    pub since_days: u32,
    pub generated_at: i64,
    pub stats: MailTriageStats,
    #[serde(default)]
    pub whatsapp_total: usize,
    pub awaiting_reply: Vec<MailAwaitReplyItem>,
    #[serde(default)]
    pub wa_highlights: Vec<MessageHit>,
    pub recent_receipts: Vec<MessageHit>,
    pub recent_personal: Vec<MessageHit>,
    pub notable_newsletters: Vec<MessageHit>,
    #[serde(default)]
    pub quick_actions: Vec<crate::quick_extract::QuickActionItem>,
}

impl MailDigest {
    /// Returns the prioritized list of representative messages referenced by this digest
    /// across Email & WhatsApp (`awaiting_reply -> wa_highlights -> recent_receipts -> recent_personal`)
    /// so TUI `/digest` & AI `/ask` turn every item into clickable `[M#]` sources.
    pub fn to_message_hits(&self) -> Vec<MessageHit> {
        let mut seen_threads = HashSet::new();
        let mut hits = Vec::new();
        for w in &self.awaiting_reply {
            if seen_threads.insert(w.thread_id.clone()) {
                let conn = if w.channel.eq_ignore_ascii_case("whatsapp") {
                    "whatsapp"
                } else {
                    "email"
                };
                hits.push(MessageHit {
                    id: w.thread_id.clone(),
                    connector: conn.into(),
                    chat_or_folder: if conn == "whatsapp" {
                        w.subject.clone()
                    } else {
                        "INBOX".into()
                    },
                    thread_id: w.thread_id.clone(),
                    sender: w.sender.clone(),
                    subject: w.subject.clone(),
                    sent_at: w.sent_at,
                    sensitivity: "private_local".into(),
                    snippet: w.snippet.clone(),
                    attachments: Vec::new(),
                    score: 10.0,
                    archived: false,
                    mail_category: if conn == "whatsapp" {
                        "whatsapp".into()
                    } else {
                        "personal".into()
                    },
                });
            }
        }
        for w in &self.wa_highlights {
            if seen_threads.insert(w.thread_id.clone()) {
                hits.push(w.clone());
            }
        }
        for r in &self.recent_receipts {
            if seen_threads.insert(r.thread_id.clone()) {
                hits.push(r.clone());
            }
        }
        for p in &self.recent_personal {
            if seen_threads.insert(p.thread_id.clone()) {
                hits.push(p.clone());
            }
        }
        for n in &self.notable_newsletters {
            if seen_threads.insert(n.thread_id.clone()) {
                hits.push(n.clone());
            }
        }
        hits
    }

    /// Concise cross-channel markdown digest shared by TUI `/digest`, AI `/ask`, and WhatsApp.
    /// Annotates each item with its 1-based `[#]` source index matching `to_message_hits()` so
    /// users can jump directly into any thread via `Ctrl+S` or clicking a source row.
    pub fn format_markdown(&self) -> String {
        let mut src_idx_by_thread: HashMap<&str, usize> = HashMap::new();
        let ordered_hits = self.to_message_hits();
        for (i, h) in ordered_hits.iter().take(DIGEST_SOURCE_CAP).enumerate() {
            src_idx_by_thread.entry(h.thread_id.as_str()).or_insert(i + 1);
        }
        let tag_for = |tid: &str| -> String {
            src_idx_by_thread
                .get(tid)
                .map(|n| format!("`[M{n}]` "))
                .unwrap_or_default()
        };

        let wa_part = if self.whatsapp_total > 0 {
            format!(" · **{} WhatsApp**", self.whatsapp_total)
        } else {
            String::new()
        };
        let mut lines = vec![
            format!("### High-Signal Cross-Channel Digest *(last {}d)*", self.since_days.max(1)),
            format!(
                "**Pulse:** {} email (**{} core** · {} receipts · {} newsletters · {} auto · {} promo){wa_part}",
                self.stats.total_emails,
                self.stats.personal,
                self.stats.receipt,
                self.stats.newsletter,
                self.stats.automated,
                self.stats.promo,
            ),
            String::new(),
        ];

        if !self.quick_actions.is_empty() {
            lines.push(format!("#### Quick Actions ({})", self.quick_actions.len()));
            for qa in &self.quick_actions {
                lines.push(format!(
                    "• **[{}]** {} — `{}`",
                    qa.kind.badge(),
                    qa.label,
                    qa.value
                ));
            }
            lines.push(String::new());
        }

        lines.push(format!(
            "#### Needs Your Reply — Email & WhatsApp ({})",
            self.awaiting_reply.len()
        ));
        if self.awaiting_reply.is_empty() {
            lines.push("• No unanswered messages needing a reply in this window.".into());
        } else {
            for item in &self.awaiting_reply {
                let age = if item.days_waiting <= 0 {
                    "today".to_string()
                } else {
                    format!("{}d", item.days_waiting)
                };
                let ch = if item.channel.eq_ignore_ascii_case("whatsapp") {
                    "WA"
                } else {
                    "Email"
                };
                let subj = if item.subject.trim().is_empty() {
                    "(chat)"
                } else {
                    item.subject.trim()
                };
                let why = if item.signal_reason.is_empty() {
                    String::new()
                } else {
                    format!(" *({})*", item.signal_reason)
                };
                let idx_tag = tag_for(&item.thread_id);
                if ch == "WA" {
                    lines.push(format!(
                        "• {idx_tag}**[{ch} · {age}]** **{}**{why}",
                        item.sender.trim()
                    ));
                } else {
                    lines.push(format!(
                        "• {idx_tag}**[{ch} · {age}]** {} — **{}**{why}",
                        item.sender.trim(),
                        subj
                    ));
                }
                let snip = item.snippet.replace('\n', " ");
                let snip = snip.trim();
                if !snip.is_empty() {
                    lines.push(format!("  > {}", trim_snippet(snip, 140)));
                }
            }
        }
        lines.push(String::new());

        if !self.wa_highlights.is_empty() {
            lines.push(format!(
                "#### Active WhatsApp Signal ({})",
                self.wa_highlights.len()
            ));
            for w in &self.wa_highlights {
                let idx_tag = tag_for(&w.thread_id);
                lines.push(format!(
                    "• {idx_tag}**{}** · {} — {}",
                    fmt_ymd(w.sent_at),
                    w.chat_or_folder.trim(),
                    trim_snippet(&w.snippet.replace('\n', " "), 120)
                ));
            }
            lines.push(String::new());
        }

        lines.push(format!("#### Receipts, Bills & Bookings ({})", self.recent_receipts.len()));
        if self.recent_receipts.is_empty() {
            lines.push("• No recent receipts or invoices found.".into());
        } else {
            for r in &self.recent_receipts {
                let att = if r.attachments.is_empty() {
                    String::new()
                } else {
                    format!(" `[{}]`", r.attachments.join(", "))
                };
                let idx_tag = tag_for(&r.thread_id);
                lines.push(format!(
                    "• {idx_tag}**{}** · {} — {}{att}",
                    fmt_ymd(r.sent_at),
                    r.sender.trim(),
                    r.subject.trim()
                ));
            }
        }
        lines.push(String::new());

        if !self.recent_personal.is_empty() {
            lines.push(format!("#### Other Human Mail ({})", self.recent_personal.len()));
            for p in &self.recent_personal {
                let idx_tag = tag_for(&p.thread_id);
                lines.push(format!(
                    "• {idx_tag}**{}** · {} — {}",
                    fmt_ymd(p.sent_at),
                    p.sender.trim(),
                    p.subject.trim()
                ));
            }
            lines.push(String::new());
        }

        if !self.notable_newsletters.is_empty() {
            lines.push(format!(
                "#### High-Signal Reads — Newsletters ({})",
                self.notable_newsletters.len()
            ));
            for n in &self.notable_newsletters {
                let idx_tag = tag_for(&n.thread_id);
                lines.push(format!(
                    "• {idx_tag}**{}** · {} — **{}**",
                    fmt_ymd(n.sent_at),
                    n.sender.trim(),
                    n.subject.trim()
                ));
            }
            lines.push(String::new());
        }

        lines.push(
            "_Tip: Press `Ctrl+S` (or click any numbered source below) to open the full thread directly; `Esc` returns here._"
                .into(),
        );
        lines.join("\n")
    }
}

fn fmt_ymd(ts: i64) -> String {
    let full = format_unix_local(ts);
    full.split_whitespace().next().unwrap_or(&full).to_string()
}

fn has_like_wildcards_or_ctrl(s: &str) -> bool {
    // Allow `_` (valid in RFC 5322 email local-parts like `john_doe@corp.com`) because all SQL
    // `LIKE` queries escape `_`, `%`, and `\` via `escape_sql_like` + `ESCAPE '\'`.
    s.chars()
        .any(|c| matches!(c, '%' | '\\') || c.is_control())
}

pub fn normalize_affinity_key(target: &str) -> Option<(String, bool)> {
    let t = target.trim();
    if t.is_empty() {
        return None;
    }
    let tl = t.to_ascii_lowercase();
    if let Some(addr) = tl.strip_prefix("addr:") {
        let addr = addr.trim();
        return (!addr.is_empty()
            && addr.contains('@')
            && !addr.contains(char::is_whitespace)
            && !has_like_wildcards_or_ctrl(addr))
        .then(|| (format!("addr:{addr}"), false));
    }
    if let Some(dom) = tl.strip_prefix("domain:") {
        let dom = dom.trim().trim_start_matches('@');
        return (!dom.is_empty()
            && dom.contains('.')
            && !dom.contains('@')
            && !dom.contains(char::is_whitespace)
            && !has_like_wildcards_or_ctrl(dom))
        .then(|| (format!("domain:{dom}"), true));
    }
    if let Some(tok) = tl.strip_prefix("topic:") {
        let clean: String = tok
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        return (clean.len() >= 3).then(|| (format!("topic:{clean}"), false));
    }
    if let Some(wa) = tl.strip_prefix("wa:") {
        let mut clean = wa.trim();
        while let Some(rest) = clean.strip_prefix("wa:") {
            clean = rest.trim();
        }
        return (!clean.is_empty() && !has_like_wildcards_or_ctrl(clean))
            .then(|| (format!("wa:{clean}"), false));
    }
    let id = parse_identity(t);
    if !id.email_addr.is_empty()
        && id.email_addr.contains('@')
        && !has_like_wildcards_or_ctrl(&id.email_addr)
    {
        return Some((format!("addr:{}", id.email_addr), false));
    }
    let dom = tl.trim_start_matches('@');
    if dom.contains('.')
        && !dom.contains(char::is_whitespace)
        && !dom.contains('@')
        && !has_like_wildcards_or_ctrl(dom)
    {
        return Some((format!("domain:{dom}"), true));
    }
    None
}

/// Extracts clean, non-stopword interest topic tokens (`>= 4` chars, max 5) reusing FTS search tokenization.
pub(crate) fn extract_interest_topics(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for term in super::query::extract_search_terms(text) {
        if term.len() < 4 || term.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if matches!(
            term.as_str(),
            "dear" | "sir" | "madam" | "greetings" | "kindly" | "please" | "regards" | "thanks"
                | "ticket" | "order" | "details" | "form" | "subject" | "gmail" | "icloud"
        ) {
            continue;
        }
        if !out.contains(&term) {
            out.push(term);
            if out.len() >= 5 {
                break;
            }
        }
    }
    out
}

/// Normalizes an email subject down to its core conversation topic for reliable thread/reply
/// verification across clients and ticketing systems.
///
/// Strips repeated leading `Re:`, `RE :`, `Fwd:`, `FW :`, `Aw:`, `Sv:` prefixes (including
/// spaces before `:`) as well as nested reply prefixes immediately following a leading bracketed
/// ticket/list tag (e.g. `"RE : [Ticket No:380] Re: Order Details"` -> `"[ticket no:380] order details"`).
pub fn normalize_email_subject_core(subject: &str) -> String {
    fn strip_reply_prefixes(mut s: &str) -> &str {
        loop {
            let trimmed = s.trim_start();
            let lower = trimmed.to_ascii_lowercase();
            let mut stripped = None;
            for pfx in ["re", "fwd", "fw", "aw", "sv", "antw", "rv"] {
                if let Some(rest) = lower.strip_prefix(pfx) {
                    let ws_len = rest.len() - rest.trim_start().len();
                    if rest[ws_len..].starts_with(':') {
                        let cut = pfx.len() + ws_len + 1;
                        stripped = Some(trimmed[cut..].trim_start());
                        break;
                    }
                }
            }
            if let Some(next) = stripped {
                s = next;
            } else {
                return trimmed;
            }
        }
    }

    let first = strip_reply_prefixes(subject.trim());
    let cleaned = if first.starts_with('[') {
        if let Some(close) = first.find(']') {
            let tag = &first[..=close];
            let tail = strip_reply_prefixes(&first[close + 1..]);
            if tail.is_empty() {
                tag.to_string()
            } else {
                format!("{tag} {tail}")
            }
        } else {
            first.to_string()
        }
    } else {
        first.to_string()
    };

    let collapsed = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if collapsed.is_empty() || collapsed == "(no subject)" || collapsed == "no subject" {
        String::new()
    } else {
        collapsed
    }
}

pub(crate) fn email_domain_of(addr: &str) -> &str {
    addr.rsplit_once('@').map(|(_, d)| d).unwrap_or("")
}

pub(crate) fn domain_matches(addr: &str, root: &str) -> bool {
    let dom = email_domain_of(addr);
    dom == root
        || (dom.len() > root.len()
            && dom.ends_with(root)
            && dom.as_bytes()[dom.len() - root.len() - 1] == b'.')
}

pub(crate) fn is_shared_webmail_domain(dom: &str) -> bool {
    matches!(
        dom,
        "gmail.com"
            | "googlemail.com"
            | "icloud.com"
            | "me.com"
            | "mac.com"
            | "outlook.com"
            | "hotmail.com"
            | "live.com"
            | "yahoo.com"
            | "yahoo.co.in"
            | "proton.me"
            | "protonmail.com"
    )
}

pub(crate) fn load_affinity_map_conn(conn: &Connection) -> HashMap<String, (f64, String)> {
    let mut out = HashMap::new();
    let Ok(mut stmt) =
        conn.prepare("SELECT target_key, affinity_score, forced_category FROM mail_affinity")
    else {
        return out;
    };
    let Ok(rows) = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, f64>(1)?,
            r.get::<_, String>(2)?,
        ))
    }) else {
        return out;
    };
    for row in rows.flatten() {
        out.insert(row.0, (row.1, row.2));
    }
    out
}

pub(crate) fn affinity_bonus_for_message(
    affinities: &HashMap<String, (f64, String)>,
    sender: &str,
    subject: &str,
    body_snippet: &str,
) -> f64 {
    if affinities.is_empty() {
        return 0.0;
    }
    let id = parse_identity(sender);
    let sender_bonus = if id.email_addr.is_empty() {
        0.0
    } else {
        let addr_score = affinities
            .get(&format!("addr:{}", id.email_addr))
            .map(|(s, _)| *s)
            .unwrap_or(0.0);
        let dom = email_domain_of(&id.email_addr);
        let dom_score = if dom.is_empty() {
            0.0
        } else {
            affinities
                .get(&format!("domain:{dom}"))
                .map(|(s, _)| *s)
                .unwrap_or(0.0)
        };
        (addr_score + 0.4 * dom_score).clamp(-12.0, 12.0) * 0.25
    };
    let mut topic_bonus = 0.0_f64;
    let hay = format!("{subject} {body_snippet}").to_ascii_lowercase();
    let mut hits = 0usize;
    for (k, (sc, _)) in affinities {
        if let Some(tok) = k.strip_prefix("topic:") {
            if sc.abs() >= 0.5 && hay.contains(tok) {
                topic_bonus += sc.clamp(-4.0, 5.0) * 0.15;
                hits += 1;
                if hits >= 3 {
                    break;
                }
            }
        }
    }
    sender_bonus + topic_bonus.clamp(-1.5, 2.0)
}

pub(crate) fn classify_email_with_learned_overrides(
    affinities: &HashMap<String, (f64, String)>,
    sender: &str,
    subject: &str,
    body: &str,
    attachments_json: &str,
    folder: &str,
) -> MailCategory {
    let id = parse_identity(sender);
    if !id.email_addr.is_empty() {
        if let Some((_, forced)) = affinities.get(&format!("addr:{}", id.email_addr)) {
            if !forced.is_empty() {
                return MailCategory::from_str_loose(forced);
            }
        }
        let dom = email_domain_of(&id.email_addr);
        if !dom.is_empty() {
            if let Some((_, forced)) = affinities.get(&format!("domain:{dom}")) {
                if !forced.is_empty() {
                    return MailCategory::from_str_loose(forced);
                }
            }
        }
    }
    classify_email_message(sender, subject, body, attachments_json, folder)
}

pub(crate) fn backfill_unclassified_emails(conn: &Connection) -> Result<(), String> {
    let affinities = load_affinity_map_conn(conn);
    let rows_vec: Vec<(String, String, String, String, String, String)> = {
        let mut stmt = conn
            .prepare(
                "SELECT id, sender, subject, body_text, attachments_json, chat_or_folder
                 FROM messages WHERE connector = 'email' AND mail_category = ''",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?
    };
    if rows_vec.is_empty() {
        return Ok(());
    }
    let tx = conn
        .unchecked_transaction()
        .map_err(|e| e.to_string())?;
    {
        let mut upd = tx
            .prepare("UPDATE messages SET mail_category = ?1 WHERE id = ?2")
            .map_err(|e| e.to_string())?;
        for (id, sender, subj, body, att, folder) in rows_vec {
            let cat =
                classify_email_with_learned_overrides(&affinities, &sender, &subj, &body, &att, &folder);
            upd.execute(params![cat.as_str(), &id])
                .map_err(|e| e.to_string())?;
        }
    }
    tx.commit().map_err(|e| e.to_string())
}

impl IndexDb {
    pub fn mail_triage_stats(&self) -> Result<MailTriageStats, String> {
        let mut stats = MailTriageStats::default();
        // Single 100% covering-index scan over `idx_messages_cat_embedded(connector, mail_category,
        // (embedding IS NOT NULL))` — never touches table pages carrying `body_text` or `embedding`.
        let mut stmt = self
            .conn
            .prepare(
                "SELECT mail_category, COUNT(*), SUM(embedding IS NOT NULL)
                 FROM messages
                 WHERE connector = 'email'
                 GROUP BY mail_category",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, i64>(2).unwrap_or(0) as usize,
                ))
            })
            .map_err(|e| e.to_string())?;

        for row in rows {
            let (raw_cat, cnt, emb) = row.map_err(|e| e.to_string())?;
            stats.total_emails += cnt;
            stats.embedded_emails += emb;
            match raw_cat.as_str() {
                "receipt" => {
                    stats.receipt += cnt;
                    stats.embed_eligible_remaining += cnt.saturating_sub(emb);
                }
                "newsletter" => {
                    stats.newsletter += cnt;
                }
                "automated" => stats.automated += cnt,
                "promo" => stats.promo += cnt,
                _ => {
                    stats.personal += cnt;
                    stats.embed_eligible_remaining += cnt.saturating_sub(emb);
                }
            }
        }
        Ok(stats)
    }

    /// Re-runs deterministic zero-LLM classification across unclassified (`force_all = false`)
    /// or all (`force_all = true`) email rows inside a single transaction, and strips unneeded
    /// embeddings from `promo` / `automated` noise to keep vector sweeps lean.
    pub fn triage_all_emails(&mut self, force_all: bool) -> Result<MailTriageStats, String> {
        let _ = self.bootstrap_affinity_from_history();
        let _ = self.seed_ftrl_from_legacy_affinities();
        let affinities = load_affinity_map_conn(&self.conn);
        let ftrl = super::preference_model::FtrlModelCache::load(&self.conn);
        let (replied_addrs, wa_compact) = super::preference_model::build_reciprocity_sets(&self.conn);
        // Quick behavioral counts per email address so repeated 0-reply blasts refine cleanly.
        let mut inbound_counts: HashMap<String, usize> = HashMap::new();
        if force_all {
            if let Ok(mut gstmt) = self
                .conn
                .prepare("SELECT chat_or_folder, sender FROM messages WHERE connector = 'email'")
            {
                if let Ok(grows) = gstmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                }) {
                    for (folder, sender) in grows.flatten() {
                        if !is_sent_folder(&folder) {
                            let sid = parse_identity(&sender);
                            let eff = unwrap_privacy_relay_email(&sid.email_addr)
                                .unwrap_or(sid.email_addr);
                            if !eff.is_empty() {
                                *inbound_counts.entry(eff).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        struct TriageEmailRow {
            id: String,
            sender: String,
            subj: String,
            body: String,
            att: String,
            folder: String,
            old_cat: String,
            env_json: String,
        }
        let items: Vec<TriageEmailRow> = {
            let sql = if force_all {
                "SELECT id, sender, subject, body_text, attachments_json, chat_or_folder, mail_category, envelope_json
                 FROM messages WHERE connector = 'email'"
            } else {
                "SELECT id, sender, subject, body_text, attachments_json, chat_or_folder, mail_category, envelope_json
                 FROM messages WHERE connector = 'email' AND mail_category = ''"
            };
            let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok(TriageEmailRow {
                        id: r.get::<_, String>(0)?,
                        sender: r.get::<_, String>(1)?,
                        subj: r.get::<_, String>(2)?,
                        body: r.get::<_, String>(3)?,
                        att: r.get::<_, String>(4)?,
                        folder: r.get::<_, String>(5)?,
                        old_cat: r.get::<_, String>(6)?,
                        env_json: r.get::<_, String>(7).unwrap_or_else(|_| "{}".into()),
                    })
                })
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?
        };

        if !items.is_empty() {
            let tx = self
                .conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .map_err(|e| e.to_string())?;
            {
                let mut upd = tx
                    .prepare("UPDATE messages SET mail_category = ?1, category_reason = ?2 WHERE id = ?3")
                    .map_err(|e| e.to_string())?;
                let mut upd_clear_emb = tx
                    .prepare("UPDATE messages SET mail_category = ?1, category_reason = ?2, embedding = NULL WHERE id = ?3")
                    .map_err(|e| e.to_string())?;
                for TriageEmailRow {
                    id,
                    sender,
                    subj,
                    body,
                    att,
                    folder,
                    old_cat,
                    env_json,
                } in items
                {
                    let env = super::envelope::EmailEnvelopeMeta::from_json(&env_json);
                    let sid = parse_identity(&sender);
                    let eff_addr = if !env.from_addr.is_empty() {
                        env.from_addr.clone()
                    } else {
                        unwrap_privacy_relay_email(&sid.email_addr).unwrap_or(sid.email_addr.clone())
                    };
                    let user_replied = env.imap_answered
                        || (!eff_addr.is_empty() && replied_addrs.contains(&eff_addr));
                    let wa_match = !sid.compact_key.is_empty() && wa_compact.contains(&sid.compact_key);
                    let one_way_bulk = force_all
                        && !is_sent_folder(&folder)
                        && !user_replied
                        && !eff_addr.is_empty()
                        && inbound_counts.get(&eff_addr).copied().unwrap_or(0) >= 4;
                    let outcome = super::preference_model::classify_email_calibrated(
                        &affinities,
                        &ftrl,
                        &sender,
                        &subj,
                        &body,
                        &att,
                        &folder,
                        &env,
                        super::preference_model::CorrespondentReciprocity {
                            user_replied,
                            one_way_bulk,
                            wa_contact_match: wa_match,
                        },
                    );
                    let new_cat = outcome.category;
                    if new_cat.as_str() != old_cat || force_all {
                        if matches!(
                            new_cat,
                            MailCategory::Promo
                                | MailCategory::Automated
                                | MailCategory::Newsletter
                        ) {
                            upd_clear_emb
                                .execute(params![new_cat.as_str(), &outcome.reason, &id])
                                .map_err(|e| e.to_string())?;
                        } else {
                            upd.execute(params![new_cat.as_str(), &outcome.reason, &id])
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
                if force_all {
                    tx.execute(
                        "UPDATE messages
                            SET embedding = NULL
                          WHERE connector = 'email'
                            AND mail_category IN ('promo', 'automated', 'newsletter')
                            AND embedding IS NOT NULL",
                        [],
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            tx.commit().map_err(|e| e.to_string())?;
        }
        self.mail_triage_stats()
    }

    pub fn mail_sender_rollup(
        &self,
        promo_only: bool,
        limit: usize,
    ) -> Result<Vec<MailSenderStat>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT sender,
                        CASE WHEN mail_category = '' THEN 'personal' ELSE mail_category END AS cat,
                        sent_at
                 FROM messages
                 WHERE connector = 'email'",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })
            .map_err(|e| e.to_string())?;

        struct Agg {
            display_sender: String,
            email_addr: String,
            count: usize,
            promo_count: usize,
            receipt_count: usize,
            cat_counts: HashMap<String, usize>,
            last_sent_at: i64,
        }

        let mut by_key: HashMap<String, Agg> = HashMap::new();
        for row in rows {
            let (sender, cat, sent_at) = row.map_err(|e| e.to_string())?;
            let id = parse_identity(&sender);
            let key = if !id.email_addr.is_empty() {
                id.email_addr.clone()
            } else {
                sender.trim().to_ascii_lowercase()
            };
            let entry = by_key.entry(key).or_insert_with(|| Agg {
                display_sender: sender.clone(),
                email_addr: id.email_addr.clone(),
                count: 0,
                promo_count: 0,
                receipt_count: 0,
                cat_counts: HashMap::new(),
                last_sent_at: sent_at,
            });
            entry.count += 1;
            if cat == "promo" {
                entry.promo_count += 1;
            } else if cat == "receipt" {
                entry.receipt_count += 1;
            }
            *entry.cat_counts.entry(cat).or_insert(0) += 1;
            if sent_at > entry.last_sent_at {
                entry.last_sent_at = sent_at;
                entry.display_sender = sender;
            }
        }

        let mut out: Vec<MailSenderStat> = by_key
            .into_values()
            .filter(|a| !promo_only || a.promo_count > 0)
            .map(|a| {
                let primary_category = a
                    .cat_counts
                    .into_iter()
                    .max_by_key(|(_, n)| *n)
                    .map(|(k, _)| k)
                    .unwrap_or_else(|| "personal".into());
                MailSenderStat {
                    sender: a.display_sender,
                    email_addr: a.email_addr,
                    primary_category,
                    count: a.count,
                    promo_count: a.promo_count,
                    receipt_count: a.receipt_count,
                    last_sent_at: a.last_sent_at,
                }
            })
            .collect();

        out.sort_by(|a, b| {
            if promo_only {
                b.promo_count.cmp(&a.promo_count)
            } else {
                b.count.cmp(&a.count)
            }
            .then_with(|| b.last_sent_at.cmp(&a.last_sent_at))
        });
        out.truncate(limit.clamp(1, 200));
        Ok(out)
    }

    pub fn mail_receipts(
        &self,
        since_days: Option<u32>,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        let mut sql = String::from(
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject,
                    sent_at, sensitivity, body_text, attachments_json, archived
             FROM messages
             WHERE connector = 'email' AND mail_category = 'receipt'",
        );
        let mut bind: Vec<Value> = Vec::new();
        if let Some(days) = since_days {
            let cutoff = unix_secs().saturating_sub((days as i64) * 86_400);
            sql.push_str(" AND sent_at >= ?");
            bind.push(Value::Integer(cutoff));
        }
        sql.push_str(" ORDER BY sent_at DESC LIMIT ?");
        bind.push(Value::Integer(limit.clamp(1, 200) as i64));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params_from_iter(bind), |r| {
                let body: String = r.get(8)?;
                let att_raw: String = r.get(9)?;
                let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
                Ok(MessageHit {
                    id: r.get(0)?,
                    connector: r.get(1)?,
                    chat_or_folder: r.get(2)?,
                    thread_id: r.get(3)?,
                    sender: r.get(4)?,
                    subject: r.get(5)?,
                    sent_at: r.get(6)?,
                    sensitivity: r.get(7)?,
                    snippet: trim_snippet(&redact_secrets(&body), 240),
                    attachments,
                    score: 1.0,
                    archived: r.get::<_, i64>(10)? != 0,
                    mail_category: "receipt".into(),
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    /// Records explicit or implicit behavioral feedback on a sender address or domain, updating
    /// `mail_affinity` (`-12.0 ..= 12.0`) and immediately re-tagging matching indexed emails when
    /// `forced_category` (`"personal" | "receipt" | "newsletter" | "automated" | "promo"`) is set.
    pub fn record_mail_feedback(
        &mut self,
        target: &str,
        positive: bool,
        delta: f64,
        forced_category: Option<&str>,
        reason: &str,
    ) -> Result<MailAffinityRecord, String> {
        let (target_key, is_domain) = normalize_affinity_key(target)
            .ok_or_else(|| format!("Invalid sender or domain for feedback: '{target}'"))?;
        let now = unix_secs();
        let clean_forced = forced_category
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| MailCategory::from_str_loose(s).as_str().to_string())
            .unwrap_or_default();

        let prev: Option<(f64, String, i64, i64)> = self
            .conn
            .query_row(
                "SELECT affinity_score, forced_category, positive_events, negative_events
                 FROM mail_affinity WHERE target_key = ?1",
                params![&target_key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .ok();

        let signed_delta = if positive { delta.abs() } else { -delta.abs() };
        let (prev_score, prev_forced, prev_pos, prev_neg) = prev.unwrap_or((0.0, String::new(), 0, 0));
        // Passive opens cap out at +6.0 so browsing never swamps an explicit +10 VIP or -10 mute.
        let new_score = if clean_forced.is_empty() && signed_delta.abs() < 1.5 {
            (prev_score + signed_delta).clamp(-8.0, 6.0)
        } else {
            (prev_score + signed_delta).clamp(-12.0, 12.0)
        };
        let new_forced = if !clean_forced.is_empty() {
            clean_forced.clone()
        } else {
            prev_forced
        };
        let new_pos = prev_pos + i64::from(positive);
        let new_neg = prev_neg + i64::from(!positive);

        self.conn
            .execute(
                "INSERT INTO mail_affinity
                    (target_key, affinity_score, forced_category, positive_events, negative_events, last_event_at, last_reason)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(target_key) DO UPDATE SET
                    affinity_score = excluded.affinity_score,
                    forced_category = excluded.forced_category,
                    positive_events = excluded.positive_events,
                    negative_events = excluded.negative_events,
                    last_event_at = excluded.last_event_at,
                    last_reason = excluded.last_reason",
                params![&target_key, new_score, &new_forced, new_pos, new_neg, now, reason],
            )
            .map_err(|e| e.to_string())?;

        // Propagate partial domain affinity on non-webmail domains for explicit feedback so future
        // aliases from the same marketing domain inherit the signal automatically.
        if !is_domain && delta.abs() >= 2.5 {
            if let Some(addr) = target_key.strip_prefix("addr:") {
                let dom = email_domain_of(addr);
                if !dom.is_empty() && !is_shared_webmail_domain(dom) {
                    let dom_key = format!("domain:{dom}");
                    let dom_delta = if positive { 2.5 } else { -3.5 };
                    let _ = self.conn.execute(
                        "INSERT INTO mail_affinity
                            (target_key, affinity_score, forced_category, positive_events, negative_events, last_event_at, last_reason)
                         VALUES (?1, ?2, '', ?3, ?4, ?5, ?6)
                         ON CONFLICT(target_key) DO UPDATE SET
                            affinity_score = MAX(-12.0, MIN(12.0, mail_affinity.affinity_score + ?2)),
                            positive_events = mail_affinity.positive_events + ?3,
                            negative_events = mail_affinity.negative_events + ?4,
                            last_event_at = ?5,
                            last_reason = ?6",
                        params![
                            &dom_key,
                            dom_delta,
                            i64::from(positive),
                            i64::from(!positive),
                            now,
                            reason
                        ],
                    );
                }
            }
        }

        // Apply explicit forced category immediately across existing emails from this target
        // with escaped LIKE wildcards and exact address/domain boundary matching.
        if !clean_forced.is_empty() {
            let clear_emb = matches!(clean_forced.as_str(), "promo" | "automated");
            let set_clause = if clear_emb {
                "mail_category = ?1, embedding = NULL"
            } else {
                "mail_category = ?1"
            };
            if is_domain {
                if let Some(dom) = target_key.strip_prefix("domain:") {
                    let esc = escape_like(dom);
                    let pat_end = format!("%@{esc}");
                    let pat_angle = format!("%@{esc}>%");
                    let pat_space = format!("%@{esc} %");
                    let sql = format!(
                        "UPDATE messages SET {set_clause}
                         WHERE connector = 'email'
                           AND (LOWER(sender) LIKE ?2 ESCAPE '\\'
                                OR LOWER(sender) LIKE ?3 ESCAPE '\\'
                                OR LOWER(sender) LIKE ?4 ESCAPE '\\')"
                    );
                    let _ = self
                        .conn
                        .execute(&sql, params![&clean_forced, &pat_end, &pat_angle, &pat_space]);
                }
            } else if let Some(addr) = target_key.strip_prefix("addr:") {
                let esc = escape_like(addr);
                let pat_angle = format!("%<{esc}>%");
                let pat_space = format!("% {esc}");
                let sql = format!(
                    "UPDATE messages SET {set_clause}
                     WHERE connector = 'email'
                       AND (LOWER(TRIM(sender)) = ?2
                            OR LOWER(sender) LIKE ?3 ESCAPE '\\'
                            OR LOWER(sender) LIKE ?4 ESCAPE '\\')"
                );
                let _ = self
                    .conn
                    .execute(&sql, params![&clean_forced, addr, &pat_angle, &pat_space]);
            }
        }

        Ok(MailAffinityRecord {
            target_key,
            affinity_score: new_score,
            forced_category: new_forced,
            positive_events: new_pos as usize,
            negative_events: new_neg as usize,
            last_event_at: now,
            last_reason: reason.to_string(),
        })
    }

    pub fn list_mail_affinities(&self, limit: usize) -> Result<Vec<MailAffinityRecord>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT target_key, affinity_score, forced_category, positive_events, negative_events, last_event_at, last_reason
                 FROM mail_affinity
                 ORDER BY ABS(affinity_score) DESC, last_event_at DESC
                 LIMIT ?1",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit.clamp(1, 200) as i64], |r| {
                Ok(MailAffinityRecord {
                    target_key: r.get(0)?,
                    affinity_score: r.get(1)?,
                    forced_category: r.get(2)?,
                    positive_events: r.get::<_, i64>(3).unwrap_or(0) as usize,
                    negative_events: r.get::<_, i64>(4).unwrap_or(0) as usize,
                    last_event_at: r.get(5)?,
                    last_reason: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }

    pub fn clear_mail_feedback(&mut self, target: &str) -> Result<bool, String> {
        let Some((target_key, _)) = normalize_affinity_key(target) else {
            return Ok(false);
        };
        let n = self
            .conn
            .execute(
                "DELETE FROM mail_affinity WHERE target_key = ?1",
                params![&target_key],
            )
            .map_err(|e| e.to_string())?;
        if n > 0 {
            let _ = self.triage_all_emails(true);
        }
        Ok(n > 0)
    }

    /// Smoothly updates learned affinity on both engaged senders (`addr:` / `domain:`) and
    /// meaningful topic keywords (`topic:<kw>`) from intentional user queries, opens, or drafts.
    pub fn record_engagement_signal(
        &mut self,
        topic_text: &str,
        senders: &[String],
        weight: f64,
        reason: &str,
    ) {
        let w = weight.clamp(0.05, 4.0);
        for s in senders.iter().take(6) {
            let _ = self.record_mail_feedback(s, true, w, None, reason);
        }
        let now = unix_secs();
        for tok in extract_interest_topics(topic_text) {
            let key = format!("topic:{tok}");
            let delta = (w * 0.6).min(1.5);
            let _ = self.conn.execute(
                "INSERT INTO mail_affinity
                    (target_key, affinity_score, forced_category, positive_events, negative_events, last_event_at, last_reason)
                 VALUES (?1, ?2, '', 1, 0, ?3, ?4)
                 ON CONFLICT(target_key) DO UPDATE SET
                    affinity_score = MIN(5.0, mail_affinity.affinity_score + ?2),
                    positive_events = mail_affinity.positive_events + 1,
                    last_event_at = ?3,
                    last_reason = ?4",
                params![&key, delta, now, reason],
            );
        }
    }

    /// Cold-start bootstrap: runs once when `mail_affinity` is empty to seed real correspondents
    /// and topic interests directly from existing `Sent` mail, `drafts`, and saved `chat_threads`.
    pub fn bootstrap_affinity_from_history(&mut self) -> Result<usize, String> {
        let existing: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM mail_affinity", [], |r| r.get(0))
            .unwrap_or(0);
        if existing > 0 {
            return Ok(0);
        }
        let mut added = 0usize;

        // 1. Correspondents you've already emailed in Sent folders.
        let mut sent_counts: HashMap<String, usize> = HashMap::new();
        if let Ok(mut stmt) = self.conn.prepare(
            "SELECT chat_or_folder, recipients_json FROM messages
             WHERE connector = 'email'
               AND (LOWER(chat_or_folder) LIKE '%sent%' OR LOWER(chat_or_folder) LIKE '%outbox%')",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            }) {
                for (folder, raw) in rows.flatten() {
                    if !is_sent_folder(&folder) {
                        continue;
                    }
                    if let Ok(recips) = serde_json::from_str::<Vec<String>>(&raw) {
                        for rec in recips {
                            let id = parse_identity(&rec);
                            if !id.email_addr.is_empty() && !is_automated_email_address(&id.email_addr) {
                                *sent_counts.entry(id.email_addr).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        for (addr, cnt) in sent_counts {
            let delta = (2.5 + (cnt.min(5) as f64) * 0.6).min(6.0);
            if self
                .record_mail_feedback(&addr, true, delta, Some("personal"), "sent_history")
                .is_ok()
            {
                added += 1;
            }
        }

        // 2. Topics from recent AI chat history titles (excluding default scratch chats).
        let titles: Vec<String> = {
            if let Ok(mut cstmt) = self
                .conn
                .prepare("SELECT title FROM chat_threads ORDER BY updated_at DESC LIMIT 30")
            {
                cstmt
                    .query_map([], |r| r.get::<_, String>(0))
                    .map(|rows| rows.flatten().collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        };
        for t in titles {
            self.record_engagement_signal(&t, &[], 0.9, "chat_history");
            added += 1;
        }
        Ok(added)
    }

    /// Cross-channel Relationship, Pragmatic Speech-Act & Temporal Signal Intelligence across
    /// Email and WhatsApp (`IndexDb::unified_awaiting_reply`).
    pub fn mail_awaiting_reply(
        &self,
        user_email: &str,
        since_days: u32,
        limit: usize,
    ) -> Result<Vec<MailAwaitReplyItem>, String> {
        self.unified_awaiting_reply(user_email, since_days, limit)
    }

    /// Safely deletes matching `promo` (and optionally `automated`) email rows from local `index.db`
    /// only — NEVER modifies emails on the remote IMAP server.
    pub fn prune_promo_emails(
        &mut self,
        sender_filter: Option<&str>,
        older_than_days: Option<u32>,
        include_automated: bool,
        dry_run: bool,
    ) -> Result<MailPruneResult, String> {
        let mut where_sql = if include_automated {
            String::from("connector = 'email' AND mail_category IN ('promo', 'automated')")
        } else {
            String::from("connector = 'email' AND mail_category = 'promo'")
        };
        let mut bind: Vec<Value> = Vec::new();
        if let Some(sf) = sender_filter.map(str::trim).filter(|s| !s.is_empty()) {
            where_sql.push_str(" AND LOWER(sender) LIKE ? ESCAPE '\\'");
            bind.push(Value::Text(format!("%{}%", escape_like(&sf.to_ascii_lowercase()))));
        }
        if let Some(days) = older_than_days {
            let cutoff = unix_secs().saturating_sub((days as i64) * 86_400);
            where_sql.push_str(" AND sent_at <= ?");
            bind.push(Value::Integer(cutoff));
        }

        let stats_sql = format!(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(body_text) + LENGTH(subject) + LENGTH(envelope_json) + 512), 0) FROM messages WHERE {where_sql}"
        );
        let (matched, raw_bytes) = self
            .conn
            .query_row(&stats_sql, params_from_iter(bind.clone()), |r| {
                Ok((
                    r.get::<_, i64>(0)?.max(0) as usize,
                    r.get::<_, i64>(1)?.max(0) as u64,
                ))
            })
            .map_err(|e| e.to_string())?;
        // Include ~1.33x FTS5 inverted-index + B-tree page overhead estimate.
        let estimated_bytes = raw_bytes.saturating_add(raw_bytes / 3);

        if dry_run || matched == 0 {
            return Ok(MailPruneResult {
                matched,
                deleted: 0,
                dry_run,
                estimated_bytes,
            });
        }

        let del_sql = format!("DELETE FROM messages WHERE {where_sql}");
        let deleted = self
            .conn
            .execute(&del_sql, params_from_iter(bind))
            .map_err(|e| e.to_string())?;
        if deleted > 0 {
            let _ = self
                .conn
                .execute("INSERT INTO messages_fts(messages_fts) VALUES('optimize')", []);
            let _ = self.rebuild_contact_identities();
            let auto_vac: i64 = self
                .conn
                .query_row("PRAGMA auto_vacuum", [], |r| r.get(0))
                .unwrap_or(0);
            if auto_vac == 2 {
                let _ = self.conn.execute_batch("PRAGMA incremental_vacuum(4096);");
            }
            let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        }
        Ok(MailPruneResult {
            matched,
            deleted,
            dry_run: false,
            estimated_bytes,
        })
    }

    /// O(log N) keyset-paginated email query supporting true chronological `All`, any category
    /// (`personal`, `receipt`, `automated`, `newsletter`, `promo`), optional account filter
    /// (`primary`, `gmail`, ...), and optional FTS5 keyword query.
    pub fn query_mail_page(
        &self,
        query: &str,
        category: Option<&str>,
        account: Option<&str>,
        before_cursor: Option<MailCursor>,
        allow_private: bool,
        limit: usize,
    ) -> Result<MailPageResult, String> {
        let page_size = limit.clamp(1, 200);
        let cat = category
            .map(|c| c.trim().to_ascii_lowercase())
            .filter(|c| !c.is_empty() && c != "all");
        let acct = account
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| !a.is_empty() && a != "all");
        let q = query.trim();

        let (mut base_where, mut base_bind, is_fts) = if q.is_empty() {
            (String::from("WHERE m.connector = 'email'"), Vec::new(), false)
        } else {
            let Some(fts_expr) = super::query::build_fts_match(q, false) else {
                return Ok(MailPageResult::default());
            };
            (
                String::from("WHERE messages_fts MATCH ? AND m.connector = 'email'"),
                vec![Value::Text(fts_expr)],
                true,
            )
        };

        if !allow_private {
            base_where.push_str(" AND m.sensitivity != 'private_local'");
        }
        if let Some(ref c) = cat {
            if c == "personal" {
                base_where.push_str(" AND (m.mail_category = 'personal' OR m.mail_category = '')");
            } else {
                base_where.push_str(" AND m.mail_category = ?");
                base_bind.push(Value::Text(c.clone()));
            }
            // Active triage tabs exclude archived and actively snoozed emails; `All` and
            // keyword search keep full history searchable.
            if q.is_empty() {
                let now = unix_secs();
                base_where.push_str(" AND m.archived = 0 AND (m.snoozed_until = 0 OR m.snoozed_until <= ?)");
                base_bind.push(Value::Integer(now));
            }
        }
        if let Some(ref a) = acct {
            base_where.push_str(" AND m.id LIKE ? ESCAPE '\\'");
            base_bind.push(Value::Text(format!("email:{}:%", escape_like(a))));
        }

        let from_clause = if is_fts {
            "FROM messages_fts JOIN messages m ON messages_fts.rowid = m.rowid"
        } else {
            "FROM messages m"
        };

        let count_sql = format!("SELECT COUNT(*) {from_clause} {base_where}");
        let total_count = self
            .conn
            .query_row(&count_sql, params_from_iter(base_bind.clone()), |r| {
                r.get::<_, i64>(0)
            })
            .unwrap_or(0) as usize;

        let mut page_where = base_where;
        let mut page_bind = base_bind;
        if let Some(cur) = before_cursor {
            if !is_fts {
                page_where.push_str(" AND (m.sent_at < ? OR (m.sent_at = ? AND m.rowid < ?))");
                page_bind.push(Value::Integer(cur.sent_at));
                page_bind.push(Value::Integer(cur.sent_at));
                page_bind.push(Value::Integer(cur.rowid));
            }
        }

        let order_sql = if is_fts {
            format!("ORDER BY {} ASC, m.sent_at DESC, m.rowid DESC", super::schema::MESSAGES_BM25)
        } else {
            "ORDER BY m.sent_at DESC, m.rowid DESC".to_string()
        };

        let scan_cap = (page_size * 4).clamp(120, 600) as i64;
        let sql = format!(
            "SELECT m.id, m.connector, m.chat_or_folder, m.thread_id, m.sender, m.subject,
                    m.sent_at, m.sensitivity, m.body_text, m.attachments_json, m.archived,
                    m.mail_category, m.rowid, m.is_read
             {from_clause}
             {page_where}
             {order_sql}
             LIMIT ?"
        );
        page_bind.push(Value::Integer(scan_cap));

        let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
        let mut rows = stmt.query(params_from_iter(page_bind)).map_err(|e| e.to_string())?;
        let mut seen_threads = HashSet::with_capacity(page_size * 2);
        let mut hits = Vec::with_capacity(page_size);
        let mut unread_ids = Vec::new();
        let mut last_cursor: Option<MailCursor> = None;
        let mut has_more = false;

        while let Some(r) = rows.next().map_err(|e| e.to_string())? {
            let sent_at: i64 = r.get(6).map_err(|e| e.to_string())?;
            let rowid: i64 = r.get(12).map_err(|e| e.to_string())?;
            let is_read: i64 = r.get(13).unwrap_or(1);
            let thread_id: String = r.get(3).map_err(|e| e.to_string())?;
            if !seen_threads.insert(thread_id.clone()) {
                continue;
            }
            if hits.len() >= page_size {
                has_more = true;
                break;
            }
            let id: String = r.get(0).map_err(|e| e.to_string())?;
            if is_read == 0 {
                unread_ids.push(id.clone());
            }
            let body: String = r.get(8).map_err(|e| e.to_string())?;
            let att_raw: String = r.get(9).map_err(|e| e.to_string())?;
            let mail_cat: String = r.get(11).map_err(|e| e.to_string())?;
            let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();
            last_cursor = Some(MailCursor { sent_at, rowid });
            hits.push(MessageHit {
                id,
                connector: r.get(1).map_err(|e| e.to_string())?,
                chat_or_folder: r.get(2).map_err(|e| e.to_string())?,
                thread_id,
                sender: r.get(4).map_err(|e| e.to_string())?,
                subject: r.get(5).map_err(|e| e.to_string())?,
                sent_at,
                sensitivity: r.get(7).map_err(|e| e.to_string())?,
                snippet: trim_snippet(&redact_secrets(&body), 420),
                attachments,
                score: 1.0 + MailCategory::search_bonus(&mail_cat),
                archived: r.get::<_, i64>(10).map_err(|e| e.to_string())? != 0,
                mail_category: if mail_cat.is_empty() {
                    "personal".into()
                } else {
                    mail_cat
                },
            });
        }

        if is_fts {
            has_more = false;
            last_cursor = None;
        }

        Ok(MailPageResult {
            hits,
            next_cursor: if has_more { last_cursor } else { None },
            total_count,
            has_more,
            unread_ids,
        })
    }

    pub fn get_email_action_target(
        &self,
        message_id: &str,
    ) -> Result<Option<EmailActionTarget>, String> {
        self.conn
            .query_row(
                "SELECT id, thread_id, chat_or_folder, sender, subject,
                        imap_uid, imap_uid_validity, is_read, archived, snoozed_until, envelope_json
                 FROM messages
                 WHERE id = ?1 AND connector = 'email'",
                params![message_id],
                |r| {
                    Ok(EmailActionTarget {
                        id: r.get(0)?,
                        thread_id: r.get(1)?,
                        chat_or_folder: r.get(2)?,
                        sender: r.get(3)?,
                        subject: r.get(4)?,
                        imap_uid: r.get::<_, i64>(5).unwrap_or(0).max(0) as u32,
                        imap_uid_validity: r.get::<_, i64>(6).unwrap_or(0).max(0) as u32,
                        is_read: r.get::<_, i64>(7).unwrap_or(1) != 0,
                        archived: r.get::<_, i64>(8).unwrap_or(0) != 0,
                        snoozed_until: r.get::<_, i64>(9).unwrap_or(0),
                        envelope_json: r.get::<_, String>(10).unwrap_or_else(|_| "{}".into()),
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn mark_email_archived_local(
        &mut self,
        message_id: &str,
        archive_folder: &str,
    ) -> Result<bool, String> {
        let updated = self
            .conn
            .execute(
                "UPDATE messages SET archived = 1, chat_or_folder = ?1, imap_uid = 0 WHERE id = ?2",
                params![archive_folder, message_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(updated > 0)
    }

    pub fn set_email_read_local(&mut self, message_id: &str, is_read: bool) -> Result<bool, String> {
        let env_raw: Option<String> = self
            .conn
            .query_row(
                "SELECT envelope_json FROM messages WHERE id = ?1",
                params![message_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(raw) = env_raw else {
            return Ok(false);
        };
        let mut meta = super::envelope::EmailEnvelopeMeta::from_json(&raw);
        meta.imap_seen = is_read;
        let updated = self
            .conn
            .execute(
                "UPDATE messages SET is_read = ?1, envelope_json = ?2 WHERE id = ?3",
                params![if is_read { 1_i64 } else { 0_i64 }, meta.to_json(), message_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(updated > 0)
    }

    pub fn set_message_snooze(
        &mut self,
        message_id: &str,
        thread_id: &str,
        snoozed_until: i64,
    ) -> Result<usize, String> {
        let updated = if !thread_id.trim().is_empty() {
            self.conn
                .execute(
                    "UPDATE messages SET snoozed_until = ?1 WHERE thread_id = ?2 OR id = ?3",
                    params![snoozed_until, thread_id, message_id],
                )
                .map_err(|e| e.to_string())?
        } else {
            self.conn
                .execute(
                    "UPDATE messages SET snoozed_until = ?1 WHERE id = ?2",
                    params![snoozed_until, message_id],
                )
                .map_err(|e| e.to_string())?
        };
        Ok(updated)
    }

    /// Queries indexed emails filtered by `mail_category` (`personal`, `receipt`, `newsletter`,
    /// `automated`, `promo`, or `None`/`"all"`). Empty query returns newest threads in that bucket.
    pub fn search_emails_by_category(
        &self,
        query: &str,
        category: Option<&str>,
        allow_private: bool,
        limit: usize,
    ) -> Result<Vec<MessageHit>, String> {
        Ok(self
            .query_mail_page(query, category, None, None, allow_private, limit)?
            .hits)
    }

    /// Generates an instant zero-LLM cross-channel high-signal digest across Email AND WhatsApp
    /// (awaiting replies via Hawkes + speech-act + reciprocity + MMR, WhatsApp highlights,
    /// recent receipts, other human mail excluding own Sent copies, and notable newsletters).
    pub fn mail_digest(
        &self,
        user_email: &str,
        since_days: u32,
        limit_per_section: usize,
    ) -> Result<MailDigest, String> {
        let now = unix_secs();
        let days = since_days.clamp(1, 365);
        let cap = limit_per_section.clamp(1, 15);
        let cutoff = now.saturating_sub((days as i64) * 86_400);
        let own_emails = crate::config::parse_own_email_list(user_email);

        let stats = self.mail_triage_stats()?;
        let whatsapp_total: usize = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE connector = 'whatsapp'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize;
        let awaiting_reply = self.unified_awaiting_reply(user_email, days, cap)?;
        let raw_receipts = self.mail_receipts(Some(days), cap * 3)?;
        let mut receipt_per_sender: HashMap<String, usize> = HashMap::new();
        let mut recent_receipts = Vec::with_capacity(cap);
        for r in raw_receipts {
            let sid = parse_identity(&r.sender);
            let key = if !sid.email_addr.is_empty() {
                sid.email_addr
            } else {
                r.sender.trim().to_ascii_lowercase()
            };
            let n = receipt_per_sender.entry(key).or_insert(0);
            if *n < 2 {
                *n += 1;
                recent_receipts.push(r);
                if recent_receipts.len() >= cap {
                    break;
                }
            }
        }

        let await_threads: HashSet<String> = awaiting_reply
            .iter()
            .map(|a| a.thread_id.clone())
            .collect();
        let affinities = load_affinity_map_conn(&self.conn);
        let wa_highlights = super::attention::collect_whatsapp_highlights(
            &self.conn,
            days,
            &await_threads,
            &affinities,
            cap.min(4),
        )
        .unwrap_or_default();

        let personal_all = self.search_emails_by_category("", Some("personal"), true, cap * 6)?;
        let mut seen_personal_threads: HashSet<String> = HashSet::new();
        let mut scored_personal: Vec<(f64, MessageHit)> = Vec::new();
        for m in personal_all {
            let sl = m.sender.to_ascii_lowercase();
            if m.sent_at < cutoff
                || await_threads.contains(&m.thread_id)
                || is_sent_folder(&m.chat_or_folder)
                || is_draft_folder(&m.chat_or_folder)
                || own_emails.iter().any(|u| sl.contains(u.as_str()))
            {
                continue;
            }
            let sid = parse_identity(&m.sender);
            let unwrapped = unwrap_privacy_relay_email(&sid.email_addr);
            let eff_addr = unwrapped.as_deref().unwrap_or(sid.email_addr.as_str());
            let (addr_aff, forced) = affinities
                .get(&format!("addr:{}", sid.email_addr))
                .cloned()
                .unwrap_or((0.0, String::new()));
            let is_vip = forced == "personal" || addr_aff >= 2.0;
            if !is_vip
                && (matches!(forced.as_str(), "promo" | "automated" | "newsletter")
                    || addr_aff <= -1.0
                    || is_automated_email_address(&sid.email_addr)
                    || is_automated_email_address(eff_addr))
            {
                continue;
            }
            if !seen_personal_threads.insert(m.thread_id.clone()) {
                continue;
            }
            let bonus = affinity_bonus_for_message(&affinities, &m.sender, &m.subject, &m.snippet);
            scored_personal.push((bonus, m));
        }
        scored_personal.sort_by(|a, b| {
            let a_tier = (a.0 >= 0.4) as u8;
            let b_tier = (b.0 >= 0.4) as u8;
            b_tier
                .cmp(&a_tier)
                .then_with(|| b.1.sent_at.cmp(&a.1.sent_at))
        });
        let recent_personal: Vec<MessageHit> = scored_personal
            .into_iter()
            .map(|(_, m)| m)
            .take(cap)
            .collect();

        // Personalized High-Signal Reads (strictly FTRL + semantic prototype + editorial-platform gated;
        // max 3 items, max 1 per publication, zero muted/commercial noise).
        let notable_newsletters = self.select_high_signal_newsletters(&affinities, cutoff, cap.min(3))?;
        let quick_actions = self.extract_recent_quick_actions(now, 4).unwrap_or_default();

        Ok(MailDigest {
            since_days: days,
            generated_at: now,
            stats,
            whatsapp_total,
            awaiting_reply,
            wa_highlights,
            recent_receipts,
            recent_personal,
            notable_newsletters,
            quick_actions,
        })
    }

    fn extract_recent_quick_actions(
        &self,
        now: i64,
        max_items: usize,
    ) -> Result<Vec<crate::quick_extract::QuickActionItem>, String> {
        let cutoff = now.saturating_sub(14 * 86_400);
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, connector, sender, subject, body_text, sent_at
                 FROM messages
                 WHERE sent_at >= ?1
                   AND archived = 0
                   AND (connector != 'email' OR mail_category != 'promo')
                 ORDER BY sent_at DESC
                 LIMIT 60",
            )
            .map_err(|e| e.to_string())?;
        struct QaRow {
            id: String,
            connector: String,
            sender: String,
            subject: String,
            body: String,
            sent_at: i64,
        }
        let rows: Vec<QaRow> = stmt
            .query_map(params![cutoff], |r| {
                Ok(QaRow {
                    id: r.get(0)?,
                    connector: r.get(1)?,
                    sender: r.get(2)?,
                    subject: r.get(3)?,
                    body: r.get(4)?,
                    sent_at: r.get(5)?,
                })
            })
            .map_err(|e| e.to_string())?
            .filter_map(Result::ok)
            .collect();
        let inputs: Vec<crate::quick_extract::QuickExtractInput<'_>> = rows
            .iter()
            .map(|r| crate::quick_extract::QuickExtractInput {
                message_id: &r.id,
                channel: &r.connector,
                sender: &r.sender,
                subject: &r.subject,
                body: &r.body,
                sent_at: r.sent_at,
            })
            .collect();
        Ok(crate::quick_extract::extract_quick_actions(&inputs, now, max_items))
    }

    fn select_high_signal_newsletters(
        &self,
        affinities: &HashMap<String, (f64, String)>,
        cutoff: i64,
        max_items: usize,
    ) -> Result<Vec<MessageHit>, String> {
        if max_items == 0 {
            return Ok(Vec::new());
        }
        let ftrl = super::preference_model::FtrlModelCache::load(&self.conn);
        let prototypes = super::preference_model::MailPrototypeCentroids::load(&self.conn);

        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at,
                        sensitivity, body_text, attachments_json, archived, envelope_json, embedding
                 FROM messages
                 WHERE connector = 'email'
                   AND mail_category = 'newsletter'
                   AND sent_at >= ?1
                 ORDER BY sent_at DESC, rowid DESC
                 LIMIT 120",
            )
            .map_err(|e| e.to_string())?;
        struct NlRow {
            id: String,
            connector: String,
            folder: String,
            thread_id: String,
            sender: String,
            subject: String,
            sent_at: i64,
            sensitivity: String,
            body: String,
            att_json: String,
            archived: bool,
            env_json: String,
            emb_blob: Option<Vec<u8>>,
        }
        let rows: Vec<NlRow> = stmt
            .query_map(params![cutoff], |r| {
                Ok(NlRow {
                    id: r.get(0)?,
                    connector: r.get(1)?,
                    folder: r.get(2)?,
                    thread_id: r.get(3)?,
                    sender: r.get(4)?,
                    subject: r.get(5)?,
                    sent_at: r.get(6)?,
                    sensitivity: r.get(7)?,
                    body: r.get(8)?,
                    att_json: r.get(9)?,
                    archived: r.get::<_, i64>(10).unwrap_or(0) != 0,
                    env_json: r.get::<_, String>(11).unwrap_or_else(|_| "{}".into()),
                    emb_blob: r.get(12).unwrap_or(None),
                })
            })
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();

        let mut seen_senders: HashSet<String> = HashSet::new();
        let mut learned_picks: Vec<(f64, MessageHit)> = Vec::new();
        let mut editorial_cold_picks: Vec<(f64, MessageHit)> = Vec::new();

        for r in rows {
            let sid = parse_identity(&r.sender);
            let eff_addr = unwrap_privacy_relay_email(&sid.email_addr)
                .unwrap_or_else(|| sid.email_addr.clone());
            let dom = email_domain_of(&eff_addr);

            let (addr_aff, addr_forced) = affinities
                .get(&format!("addr:{eff_addr}"))
                .cloned()
                .unwrap_or((0.0, String::new()));
            let (dom_aff, dom_forced) = if !dom.is_empty() {
                affinities
                    .get(&format!("domain:{dom}"))
                    .cloned()
                    .unwrap_or((0.0, String::new()))
            } else {
                (0.0, String::new())
            };
            if addr_aff <= -1.0
                || dom_aff <= -1.0
                || matches!(addr_forced.as_str(), "promo" | "automated")
                || matches!(dom_forced.as_str(), "promo" | "automated")
            {
                continue;
            }
            let sender_key = if !eff_addr.is_empty() {
                eff_addr.clone()
            } else {
                r.sender.trim().to_ascii_lowercase()
            };
            if !seen_senders.insert(sender_key) {
                continue;
            }

            let env = super::envelope::EmailEnvelopeMeta::from_json(&r.env_json);
            let feats = super::preference_model::extract_email_features(
                &r.sender,
                &r.subject,
                &r.body,
                &r.att_json,
                &r.folder,
                &env,
                super::preference_model::CorrespondentReciprocity::default(),
            );
            let ftrl_raw = ftrl.dot(super::preference_model::HEAD_ATTN, &feats);
            if ftrl_raw <= -0.35 {
                // Learned negative preference (muted / quick-bounced / skipped) — never surface.
                continue;
            }
            let emb_vec: Option<Vec<f32>> = r.emb_blob.as_deref().and_then(|b| {
                if b.is_empty() || !b.len().is_multiple_of(4) {
                    None
                } else {
                    Some(
                        b.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect(),
                    )
                }
            });
            let proto_sim = emb_vec
                .as_deref()
                .map(|e| prototypes.similarity_delta(e))
                .unwrap_or(0.0);
            let aff_bonus = affinity_bonus_for_message(affinities, &r.sender, &r.subject, &r.body);
            let flagged_bonus = if env.imap_flagged { 1.2 } else { 0.0 };
            let learned_score = ftrl_raw * 2.5 + proto_sim + aff_bonus + flagged_bonus;

            let is_verified_editorial = is_verified_editorial_domain(&eff_addr)
                || env.esp.as_deref().is_some_and(|e| {
                    matches!(
                        e,
                        "substack" | "beehiiv" | "buttondown" | "ghost" | "convertkit"
                    )
                });

            let hit = MessageHit {
                id: r.id,
                connector: r.connector,
                chat_or_folder: r.folder,
                thread_id: r.thread_id,
                sender: r.sender,
                subject: r.subject,
                sent_at: r.sent_at,
                sensitivity: r.sensitivity,
                snippet: trim_snippet(&redact_secrets(&r.body), 240),
                attachments: serde_json::from_str(&r.att_json).unwrap_or_default(),
                score: learned_score,
                archived: r.archived,
                mail_category: "newsletter".into(),
            };

            if learned_score >= 0.35 {
                learned_picks.push((learned_score, hit));
            } else if is_verified_editorial {
                editorial_cold_picks.push((r.sent_at as f64, hit));
            }
        }

        if !learned_picks.is_empty() {
            learned_picks.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.sent_at.cmp(&a.1.sent_at))
            });
            Ok(learned_picks
                .into_iter()
                .map(|(_, h)| h)
                .take(max_items)
                .collect())
        } else {
            // Cold-start exploration: surface at most 2 verified editorial publications so you can
            // open (`Alt+O`), dwell, or mute (`Alt+M`) them to train your personalized newsletter taste.
            editorial_cold_picks.sort_by(|a, b| b.0.total_cmp(&a.0));
            Ok(editorial_cold_picks
                .into_iter()
                .map(|(_, h)| h)
                .take(max_items.min(2))
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::MessageInput;
    use crate::policy::Sensitivity;

    #[test]
    fn classifies_promos_receipts_otps_newsletters_and_personal_accurately() {
        assert_eq!(
            classify_email_message(
                "Swiggy <offers@swiggy.in>",
                "Flash Sale: Flat 50% OFF your next order!",
                "Shop now and use promo code SAVE50. Unsubscribe anytime.",
                "[]",
                "INBOX"
            ),
            MailCategory::Promo
        );
        assert_eq!(
            classify_email_message(
                "AWS Billing <no-reply-aws@amazon.com>",
                "Your AWS Invoice #99218 is available",
                "Total paid: $42.10",
                "[\"invoice_jan.pdf\"]",
                "INBOX"
            ),
            MailCategory::Receipt
        );
        assert_eq!(
            classify_email_message(
                "GitHub <noreply@github.com>",
                "Your verification code",
                "Your one-time password OTP is 492817.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );
        assert_eq!(
            classify_email_message(
                "Pragmatic Engineer <newsletter@substack.com>",
                "Weekly Issue #142: Distributed Systems",
                "Welcome to this week's engineering digest. Unsubscribe.",
                "[]",
                "INBOX"
            ),
            MailCategory::Newsletter
        );
        assert_eq!(
            classify_email_message(
                "Priya Sharma <priya@acme.org>",
                "Re: Architecture review tomorrow?",
                "Hey, can we move our sync to 3pm?",
                "[]",
                "INBOX"
            ),
            MailCategory::Personal
        );
        assert_eq!(
            classify_email_message(
                "IndiGo <mailers@marketing.goindigo.in>",
                "Limited period offer",
                "Travel with a single hand bag. To view this message in HTML format, click here.",
                "[]",
                "INBOX"
            ),
            MailCategory::Promo
        );
        assert_eq!(
            classify_email_message(
                "Founder Digest <dan@example.com>",
                "4 Minute Fridays: Best tips",
                "Read this on https://click.convertkit-mail4.com/abc",
                "[]",
                "INBOX"
            ),
            MailCategory::Newsletter
        );
        assert_eq!(
            classify_email_message(
                "Brand Co <trust@brand.example>",
                "We finally launched it.",
                "If you do not wish to receive any further communication, please click here.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );
        assert_eq!(
            classify_email_message(
                "Team Jio <Team-Jio@mailer.jio.com>",
                "New Year Offer: Unlimited Data",
                "Click here to view in web browser.",
                "[]",
                "INBOX"
            ),
            MailCategory::Promo
        );
        assert_eq!(
            classify_email_message(
                "The Juggernaut Weekly <editor@juggernaut.example>",
                "Drop #403",
                "Stories from South Asia.",
                "[]",
                "INBOX"
            ),
            MailCategory::Newsletter
        );
    }

    #[test]
    fn triage_stats_rollup_await_reply_and_safe_prune_work_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_file = dir.path().join("triage.db");
        let mut db = IndexDb::open_with_key(
            &db_file,
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        )
        .expect("test db");
        let now = unix_secs();
        db.upsert_messages_batch(&[
            MessageInput {
                id: "m1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-priya".into(),
                sender: "Priya <priya@acme.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Contract question".into(),
                sent_at: now - 2 * 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Could you share the revised terms?".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "m2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-receipt".into(),
                sender: "Stripe <receipts@stripe.com>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Your Stripe receipt #441".into(),
                sent_at: now - 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Amount paid: $29.00".into(),
                attachments: vec!["receipt.pdf".into()],
                archived: false,
            },
            MessageInput {
                id: "m3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-promo".into(),
                sender: "MegaStore <offers@megastore.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Flash Sale 60% OFF everything!".into(),
                sent_at: now - 10 * 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Buy now! Unsubscribe here.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert");

        let stats = db.mail_triage_stats().expect("stats");
        assert_eq!(stats.total_emails, 3);
        assert_eq!(stats.personal, 1);
        assert_eq!(stats.receipt, 1);
        assert_eq!(stats.promo, 1);

        // Embeddings queue skips `promo` and keeps personal/receipt!
        let missing = db.list_messages_missing_embeddings(10).expect("missing emb");
        let missing_ids: Vec<&str> = missing.iter().map(|(id, _)| id.as_str()).collect();
        assert!(!missing_ids.contains(&"m3"));
        assert!(missing_ids.contains(&"m1"));
        assert!(missing_ids.contains(&"m2"));

        let receipts = db.mail_receipts(Some(30), 10).expect("receipts");
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].id, "m2");

        let waiting = db
            .mail_awaiting_reply("me@acme.org", 30, 10)
            .expect("awaiting");
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].thread_id, "t-priya");

        let dry = db
            .prune_promo_emails(None, None, false, true)
            .expect("dry prune");
        assert_eq!(dry.matched, 1);
        assert_eq!(dry.deleted, 0);

        let real = db
            .prune_promo_emails(None, None, false, false)
            .expect("real prune");
        assert_eq!(real.deleted, 1);
        assert_eq!(db.mail_triage_stats().unwrap().total_emails, 2);

        let digest = db.mail_digest("me@acme.org", 30, 5).expect("digest");
        assert_eq!(digest.awaiting_reply.len(), 1);
        assert_eq!(digest.recent_receipts.len(), 1);
        let md = digest.format_markdown();
        assert!(md.contains("High-Signal Cross-Channel Digest"));
        assert!(md.contains("Priya"));
        assert!(md.contains("Stripe"));
        assert_eq!(
            db.search_emails_by_category("", Some("receipt"), true, 5)
                .expect("cat search")
                .len(),
            1
        );

        // Sender-scoped recent lookup strictly preserves chronology even if the latest message
        // from that sender happens to look `automated`.
        db.upsert_messages_batch(&[MessageInput {
            id: "m4".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-priya-auto".into(),
            sender: "Priya <priya@acme.org>".into(),
            recipients: vec!["me@acme.org".into()],
            subject: "Automatic reply: Out of office".into(),
            sent_at: now - 60,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Unsubscribe or manage preferences.".into(),
            attachments: vec![],
            archived: false,
        }])
        .expect("upsert auto");
        let sender_recent = db
            .search_messages_by_filter(
                "",
                &crate::db::MessageFilter {
                    connector: Some("email"),
                    sender: Some("priya@acme.org"),
                    since_ts: None,
                    archived: None,
                    allow_private: true,
                    limit: 5,
                    order: Default::default(),
                },
            )
            .expect("sender recent");
        assert_eq!(sender_recent[0].id, "m4");
    }

    #[test]
    fn behavioral_graph_and_adaptive_feedback_suppress_blasts_and_rank_signal() {
        // 1. Preheader space padding + footer unsubscribe past char 4000 is caught automatically.
        let padded_body = format!(
            "Place orders, set trading rules.{}Copy, paste, done. {} Click here to unsubscribe.",
            " ".repeat(40),
            "word ".repeat(900)
        );
        assert_ne!(
            classify_email_message(
                "Tickertape Global <talk@tickertape.example>",
                "5 ways to put your AI to work",
                &padded_body,
                "[]",
                "INBOX"
            ),
            MailCategory::Personal
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let db_file = dir.path().join("adapt.db");
        let mut db = IndexDb::open_with_key(
            &db_file,
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        )
        .expect("test db");
        let now = unix_secs();

        db.upsert_messages_batch(&[
            // Unsolicited one-way sender with >=3 inbound mails & 0 user replies
            MessageInput {
                id: "b1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-blast-1".into(),
                sender: "Marketing Bot <news@blast.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "AI stocks today".into(),
                sent_at: now - 300,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Read our latest note on markets.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "b2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-blast-2".into(),
                sender: "Marketing Bot <news@blast.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Why rupee moved".into(),
                sent_at: now - 600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Markets note.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "b3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-blast-3".into(),
                sender: "Marketing Bot <news@blast.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "US portfolio ideas".into(),
                sent_at: now - 900,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Explore stocks.".into(),
                attachments: vec![],
                archived: false,
            },
            // User previously sent an email to Kiran -> proven bilateral correspondent!
            MessageInput {
                id: "k_sent".into(),
                connector: "email".into(),
                chat_or_folder: "Sent".into(),
                thread_id: "t-kiran".into(),
                sender: "Me <me@acme.org>".into(),
                recipients: vec!["kiranpapv3@medybiz.example".into()],
                subject: "Re: Keytruda PAP".into(),
                sent_at: now - 5 * 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Sharing details.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "k_in".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-kiran".into(),
                sender: "kiran papv3 <kiranpapv3@medybiz.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "RE: Keytruda PAP".into(),
                sent_at: now - 2 * 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Kindly share the Infusion Confirmation Form.".into(),
                attachments: vec![],
                archived: false,
            },
            // Cold one-off human email (only 1 inbound, newer timestamp than Kiran)
            MessageInput {
                id: "c1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-cold".into(),
                sender: "Alex <alex@partner.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Quick question".into(),
                sent_at: now - 3600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Can we meet Friday?".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert");

        let waiting = db
            .mail_awaiting_reply("me@acme.org", 30, 10)
            .expect("awaiting");
        let tids: Vec<&str> = waiting.iter().map(|w| w.thread_id.as_str()).collect();
        // Proven correspondent Kiran outranks cold Alex despite being older; 3-email one-way blast is suppressed!
        assert_eq!(tids, vec!["t-kiran", "t-cold"]);
        assert!(waiting[0].signal_score > waiting[1].signal_score);
        assert!(waiting[0].signal_reason.contains("correspondent"));

        // Explicit negative feedback muting Alex immediately drops Alex from Awaiting Reply & sets promo!
        let rec = db
            .record_mail_feedback("alex@partner.example", false, 10.0, Some("promo"), "tui_mute")
            .expect("mute");
        assert_eq!(rec.forced_category, "promo");
        let waiting2 = db
            .mail_awaiting_reply("me@acme.org", 30, 10)
            .expect("awaiting after mute");
        assert_eq!(waiting2.len(), 1);
        assert_eq!(waiting2[0].thread_id, "t-kiran");

        // Re-triaging all emails preserves learned override!
        db.triage_all_emails(true).expect("retriage");
        let promos = db
            .search_emails_by_category("", Some("promo"), true, 10)
            .expect("promo search");
        assert!(promos.iter().any(|m| m.thread_id == "t-cold"));

        // Forget restores cleanly.
        assert!(db.clear_mail_feedback("alex@partner.example").expect("forget"));
        let waiting3 = db
            .mail_awaiting_reply("me@acme.org", 30, 10)
            .expect("awaiting restored");
        assert_eq!(waiting3.len(), 2);

        // Topic interest learning boosts emails from unseen senders matching the user's interests.
        db.record_engagement_signal("Keytruda infusion schedule", &[], 2.5, "ask_query");
        db.upsert_messages_batch(&[MessageInput {
            id: "doc_new".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-doc-new".into(),
            sender: "Dr Sharma <sharma@hospital.example>".into(),
            recipients: vec!["me@acme.org".into()],
            subject: "Updated Keytruda infusion timing".into(),
            sent_at: now - 7200,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Confirmed infusion slot for Monday.".into(),
            attachments: vec![],
            archived: false,
        }])
        .expect("upsert topic");
        let waiting4 = db
            .mail_awaiting_reply("me@acme.org", 30, 10)
            .expect("awaiting with topic");
        let doc_item = waiting4
            .iter()
            .find(|w| w.thread_id == "t-doc-new")
            .expect("topic match");
        assert!(doc_item.signal_reason.contains("topic interest"));
    }

    #[test]
    fn feedback_escapes_like_wildcards_and_domain_matches_exact_boundaries() {
        assert!(domain_matches("ops@github.com", "github.com"));
        assert!(domain_matches("ops@sub.github.com", "github.com"));
        assert!(!domain_matches("ops@evilgithub.com", "github.com"));
        assert!(normalize_affinity_key("%@example.com").is_none());
        assert!(normalize_affinity_key("domain:foo%bar.com").is_none());

        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open_with_key(&dir.path().join("like.db"), None).expect("db");
        let now = unix_secs();
        db.upsert_messages_batch(&[
            MessageInput {
                id: "u1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-u1".into(),
                sender: "User One <user_1@corp.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Hello 1".into(),
                sent_at: now - 100,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Ping".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "u2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-u2".into(),
                sender: "User X <userx1@corp.example>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Hello X".into(),
                sent_at: now - 90,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Ping".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert");

        // Underscore in `user_1@corp.example` must be escaped so `userx1@corp.example` is NOT mutated.
        db.record_mail_feedback("user_1@corp.example", false, 8.0, Some("promo"), "mute")
            .expect("mute user_1");
        let promos = db
            .search_emails_by_category("", Some("promo"), true, 10)
            .expect("promos");
        assert!(promos.iter().any(|m| m.thread_id == "t-u1"));
        assert!(
            !promos.iter().any(|m| m.thread_id == "t-u2"),
            "LIKE wildcard '_' must not match unrelated sender userx1@corp.example"
        );
    }

    #[test]
    fn unwraps_apple_private_relay_and_keeps_automated_notifications_out_of_newsletters_and_digest() {
        assert_eq!(
            unwrap_privacy_relay_email(
                "demand_at_mail_adobe_com_8cj4bqehi2_86c89eee@privaterelay.appleid.com"
            )
            .as_deref(),
            Some("demand@mail.adobe.com")
        );
        assert_eq!(
            unwrap_privacy_relay_email(
                "team_at_team_sanctuaryworld_co_wufcfwrucb_0f35155b@privaterelay.appleid.com"
            )
            .as_deref(),
            Some("team@team.sanctuaryworld.co")
        );
        assert_eq!(
            unwrap_privacy_relay_email(
                "teamzoom_at_e_zoom_us_rqfjfzyrsd_10d07235@privaterelay.appleid.com"
            )
            .as_deref(),
            Some("teamzoom@e.zoom.us")
        );

        // LinkedIn security PIN, password reset, and profile-search pings -> Automated (never Newsletter).
        assert_eq!(
            classify_email_message(
                "LinkedIn <security-noreply@linkedin.com>",
                "Agnee, here's your PIN 926946",
                "Enter this PIN to verify. Unsubscribe.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );
        assert_eq!(
            classify_email_message(
                "LinkedIn <security-noreply@linkedin.com>",
                "Agnee, your password was successfully reset",
                "Your LinkedIn password was changed.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );
        assert_eq!(
            classify_email_message(
                "LinkedIn <notifications-noreply@linkedin.com>",
                "You appeared in 3 searches",
                "See who searched for you. Unsubscribe.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );

        // Zoom legal notice via Apple Private Relay -> Automated (never Newsletter).
        assert_eq!(
            classify_email_message(
                "Zoom <teamzoom_at_e_zoom_us_rqfjfzyrsd_10d07235@privaterelay.appleid.com>",
                "Quarterly notice about Zoom’s rules and regulations of service",
                "You are receiving this legal notice. Unsubscribe.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );

        // Bank relationship-manager sales blast & CSAT survey -> never leak into Personal!
        assert_eq!(
            classify_email_message(
                "MAHENDRA S <prasad.i@icici.bank.in>",
                "CHRISTMAS Special | Banking Privileges for GCC Employees - ICICI",
                "Enjoy exclusive banking benefits.",
                "[]",
                "INBOX"
            ),
            MailCategory::Promo
        );
        assert_eq!(
            classify_email_message(
                "CSAT@hdfcergo.com",
                "Your feedback is valuable",
                "Please rate our service.",
                "[]",
                "INBOX"
            ),
            MailCategory::Automated
        );
        assert_eq!(
            classify_email_message(
                "Adobe Special Offers <demand_at_mail_adobe_com_8cj4bqehi2_86c89eee@privaterelay.appleid.com>",
                "Creative Cloud update for you",
                "Unsubscribe from Adobe emails.",
                "[]",
                "INBOX"
            ),
            MailCategory::Promo
        );

        // Genuine editorial digest via Private Relay STILL classifies as Newsletter,
        // and `MailDigest` never renders a noisy Notable Newsletters section.
        assert_eq!(
            classify_email_message(
                "Quora Digest <english-personalized-digest_at_quora_com_5zxnrzmfgc_2015444c@privaterelay.appleid.com>",
                "What makes Rust memory safe?",
                "Top stories for you today. Unsubscribe.",
                "[]",
                "INBOX"
            ),
            MailCategory::Newsletter
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open_with_key(&dir.path().join("dig.db"), None).expect("db");
        let now = unix_secs();
        db.upsert_messages_batch(&[MessageInput {
            id: "nl1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-nl1".into(),
            sender: "Pragmatic Engineer <newsletter@substack.com>".into(),
            recipients: vec!["me@acme.org".into()],
            subject: "Weekly Issue #150".into(),
            sent_at: now - 3600,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Engineering notes. Unsubscribe.".into(),
            attachments: vec![],
            archived: false,
        }])
        .expect("upsert");
        let dig = db.mail_digest("me@acme.org", 7, 5).expect("digest");
        // Verified editorial publication (`substack.com`) surfaces cleanly under High-Signal Reads
        // and maps 1-to-1 into `to_message_hits()` clickable sources.
        assert_eq!(dig.notable_newsletters.len(), 1);
        assert!(dig.format_markdown().contains("High-Signal Reads — Newsletters"));
        assert!(dig.to_message_hits().iter().any(|h| h.id == "nl1"));

        // Muting that publication immediately removes it from `/digest`.
        db.record_mail_feedback("newsletter@substack.com", false, 5.0, None, "test_mute")
            .expect("mute");
        let dig_after = db.mail_digest("me@acme.org", 7, 5).expect("digest2");
        assert!(dig_after.notable_newsletters.is_empty());
        assert!(!dig_after.format_markdown().contains("High-Signal Reads"));
    }

    #[test]
    fn mail_stats_graph_and_sender_rollup_use_covering_indexes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = IndexDb::open_with_key(&dir.path().join("cov.db"), None).expect("db");
        let explain = |sql: &str| -> String {
            let mut stmt = db
                .conn
                .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
                .expect("prepare");
            stmt.query_map([], |r| r.get::<_, String>(3))
                .expect("query")
                .flatten()
                .collect::<Vec<_>>()
                .join(" | ")
        };

        let p_stats = explain(
            "SELECT mail_category, COUNT(*), SUM(embedding IS NOT NULL) FROM messages WHERE connector = 'email' GROUP BY mail_category",
        );
        assert!(
            p_stats.contains("COVERING INDEX"),
            "mail_triage_stats must use covering index, got: {p_stats}"
        );

        let p_graph = explain(
            "SELECT id, thread_id, chat_or_folder, sender, recipients_json, subject, sent_at FROM messages WHERE connector = 'email'",
        );
        assert!(
            p_graph.contains("COVERING INDEX"),
            "unified_awaiting_reply graph scan must use covering index, got: {p_graph}"
        );

        let p_rollup = explain(
            "SELECT sender, CASE WHEN mail_category = '' THEN 'personal' ELSE mail_category END AS cat, sent_at FROM messages WHERE connector = 'email'",
        );
        assert!(
            p_rollup.contains("COVERING INDEX"),
            "mail_sender_rollup must use covering index, got: {p_rollup}"
        );
    }

    #[test]
    fn mail_triage_archive_read_snooze_and_quick_actions_work_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("triage_actions.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();
        let now = unix_secs();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "email:primary:m1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "thr_1".into(),
                sender: "Alice <alice@example.org>".into(),
                recipients: vec!["me@example.org".into()],
                subject: "Can you confirm the meeting?".into(),
                sent_at: now - 120,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please join https://meet.google.com/xyz-abcd-efg at 3pm?".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:gmail:m2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "thr_2".into(),
                sender: "Security <noreply@service.example>".into(),
                recipients: vec!["me@example.org".into()],
                subject: "Your login verification code".into(),
                sent_at: now - 60,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Your one-time verification code is 739104.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        // 1. Mark unread -> shows in page.unread_ids; mark read -> clears it
        assert!(db.set_email_read_local("email:primary:m1", false).unwrap());
        let page = db
            .query_mail_page("", Some("personal"), None, None, true, 20)
            .unwrap();
        assert!(page.unread_ids.contains(&"email:primary:m1".to_string()));
        assert!(db.set_email_read_local("email:primary:m1", true).unwrap());
        let page2 = db
            .query_mail_page("", Some("personal"), None, None, true, 20)
            .unwrap();
        assert!(!page2.unread_ids.contains(&"email:primary:m1".to_string()));

        // 2. Quick actions in MailDigest extract both fresh OTP and Meet link
        let dig = db.mail_digest("me@example.org", 7, 6).unwrap();
        assert!(
            dig.quick_actions
                .iter()
                .any(|q| q.kind == crate::quick_extract::QuickActionKind::Otp && q.value == "739104")
        );
        assert!(
            dig.quick_actions
                .iter()
                .any(|q| q.kind == crate::quick_extract::QuickActionKind::Meeting)
        );

        // 3. Snoozing hides thread from active personal tab; clearing restores it
        db.set_message_snooze("email:primary:m1", "thr_1", now + 3600)
            .unwrap();
        let snoozed_page = db
            .query_mail_page("", Some("personal"), None, None, true, 20)
            .unwrap();
        assert!(!snoozed_page.hits.iter().any(|h| h.id == "email:primary:m1"));
        db.set_message_snooze("email:primary:m1", "thr_1", 0).unwrap();

        // 4. Archiving hides from active personal tab while remaining searchable in All
        assert!(db
            .mark_email_archived_local("email:primary:m1", "Archive")
            .unwrap());
        let after_arch = db
            .query_mail_page("", Some("personal"), None, None, true, 20)
            .unwrap();
        assert!(!after_arch.hits.iter().any(|h| h.id == "email:primary:m1"));
        let all_page = db.query_mail_page("", None, None, None, true, 20).unwrap();
        assert!(all_page.hits.iter().any(|h| h.id == "email:primary:m1" && h.archived));
    }
}
