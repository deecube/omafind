//! Zero-LLM structural extraction of high-utility actionable items from recent Email & WhatsApp:
//! - Active OTP / verification codes (last 30 minutes, strict context guards against false positives)
//! - Upcoming meeting join links (Zoom / Google Meet / Microsoft Teams / Webex, last 48 hours)
//! - Package tracking links (FedEx / UPS / DHL / BlueDart / Delhivery / Amazon / India Post, last 14 days)

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::net::{IpAddr, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuickActionKind {
    Otp,
    Meeting,
    Tracking,
}

impl QuickActionKind {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Otp => "OTP",
            Self::Meeting => "MEET",
            Self::Tracking => "TRACK",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuickActionItem {
    pub kind: QuickActionKind,
    pub label: String,
    /// Copyable OTP code OR openable `https://...` URL.
    pub value: String,
    pub sender: String,
    pub channel: String,
    pub message_id: String,
    pub sent_at: i64,
}

pub struct QuickExtractInput<'a> {
    pub message_id: &'a str,
    pub channel: &'a str,
    pub sender: &'a str,
    pub subject: &'a str,
    pub body: &'a str,
    pub sent_at: i64,
}

const OTP_MAX_AGE_SECS: i64 = 30 * 60;
const MEETING_MAX_AGE_SECS: i64 = 48 * 3600;
const TRACKING_MAX_AGE_SECS: i64 = 14 * 86_400;

fn clean_sender_short(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(lt) = trimmed.find('<') {
        let name = trimmed[..lt].trim().trim_matches('"').trim();
        if !name.is_empty() {
            return name.chars().take(26).collect();
        }
        let addr = trimmed[lt + 1..].trim_end_matches('>').trim();
        if let Some(at) = addr.find('@') {
            return addr[..at].chars().take(26).collect();
        }
    }
    trimmed.chars().take(26).collect()
}

fn is_likely_year(code: &str) -> bool {
    code.len() == 4 && code.parse::<u32>().is_ok_and(|y| (1900..=2099).contains(&y))
}

fn extract_otp_from_text(subject: &str, body: &str) -> Option<String> {
    let combined = format!("{subject}\n{}", body.chars().take(1200).collect::<String>());
    let low = combined.to_ascii_lowercase();
    let otp_context = [
        "otp",
        "one-time",
        "one time",
        "verification code",
        "verify your",
        "security code",
        "passcode",
        "login code",
        "sign-in code",
        "signin code",
        "2fa",
        "authentication code",
        "confirm your",
    ];
    let has_ctx = otp_context.iter().any(|kw| low.contains(kw));
    if !has_ctx {
        return None;
    }

    // Scan tokens and pick the first clean 4–8 digit numeric code near an OTP keyword,
    // rejecting currency amounts (`$1234`, `₹1234`), years (`2026`), or long order numbers.
    let mut best: Option<(usize, String)> = None;
    let kw_positions: Vec<usize> = otp_context
        .iter()
        .filter_map(|kw| low.find(kw))
        .collect();

    let bytes = combined.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let len = i - start;
            if !(4..=8).contains(&len) {
                continue;
            }
            // Must be bounded by non-alphanumeric (reject inside hashes/URLs/words)
            let prev_char = combined[..start].chars().next_back();
            let next_char = combined[i..].chars().next();
            if prev_char.is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '$' | '₹' | '€' | '£' | '.' | '/' | '_' | '+')) {
                continue;
            }
            if next_char.is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '%' | '_'))
                || (next_char == Some('.')
                    && combined[i + 1..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit()))
            {
                continue;
            }
            let code = &combined[start..i];
            if is_likely_year(code) {
                continue;
            }
            let dist = kw_positions
                .iter()
                .map(|&kp| kp.abs_diff(start))
                .min()
                .unwrap_or(usize::MAX);
            if dist <= 160 {
                // Prefer 6-digit codes and closest proximity to the OTP keyword.
                let penalty = if len == 6 { 0 } else { 20 };
                let score = dist + penalty;
                if best.as_ref().is_none_or(|(b, _)| score < *b) {
                    best = Some((score, code.to_string()));
                }
            }
        } else {
            i += 1;
        }
    }
    best.map(|(_, c)| c)
}

fn extract_https_urls(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("https://") {
        let slice = &rest[pos..];
        let end = slice
            .find(|c: char| {
                c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | '<' | '`')
            })
            .unwrap_or(slice.len());
        let url = slice[..end].trim_end_matches(['.', ',', ';', '!']);
        if url.len() >= 14 {
            out.push(url.to_string());
        }
        rest = &slice[end.max(8)..];
        if out.len() >= 16 {
            break;
        }
    }
    out
}

fn classify_meeting_url(url: &str) -> Option<&'static str> {
    let low = url.to_ascii_lowercase();
    if low.starts_with("https://meet.google.com/") && url.len() > "https://meet.google.com/".len() + 3 {
        return Some("Google Meet");
    }
    if (low.contains(".zoom.us/j/") || low.starts_with("https://zoom.us/j/"))
        || low.contains(".zoom.us/w/")
    {
        return Some("Zoom");
    }
    if low.starts_with("https://teams.microsoft.com/l/meetup-join/")
        || low.starts_with("https://teams.live.com/meet/")
    {
        return Some("Teams");
    }
    if low.contains(".webex.com/meet/") || low.contains(".webex.com/join/") {
        return Some("Webex");
    }
    None
}

fn classify_tracking_url(url: &str) -> Option<&'static str> {
    let low = url.to_ascii_lowercase();
    let carriers: &[(&str, &str)] = &[
        ("fedex.com/fedextrack", "FedEx"),
        ("fedex.com/apps/fedextrack", "FedEx"),
        ("ups.com/track", "UPS"),
        ("dhl.com/", "DHL"),
        ("bluedart.com/tracking", "BlueDart"),
        ("delhivery.com/track", "Delhivery"),
        ("shiprocket.co/tracking", "Shiprocket"),
        ("tools.usps.com/go/track", "USPS"),
        ("indiapost.gov.in/", "India Post"),
        ("dtdc.in/tracking", "DTDC"),
        ("amazon.in/progress-tracker", "Amazon"),
        ("amazon.com/progress-tracker", "Amazon"),
    ];
    for &(pat, name) in carriers {
        if low.contains(pat) {
            if pat == "dhl.com/" && !low.contains("track") {
                continue;
            }
            if pat == "indiapost.gov.in/" && !low.contains("track") {
                continue;
            }
            return Some(name);
        }
    }
    None
}

/// Extracts up to `max_items` deduplicated, time-bounded quick actions (OTPs first, then Meetings,
/// then Package Tracking links) from messages sorted newest-first.
pub fn extract_quick_actions(
    messages: &[QuickExtractInput<'_>],
    now_secs: i64,
    max_items: usize,
) -> Vec<QuickActionItem> {
    let cap = max_items.clamp(1, 8);
    let mut otps = Vec::new();
    let mut meetings = Vec::new();
    let mut trackings = Vec::new();
    let mut seen: HashSet<(QuickActionKind, String)> = HashSet::new();

    for m in messages {
        let age = now_secs.saturating_sub(m.sent_at);
        let sender_short = clean_sender_short(m.sender);

        // 1. Active OTPs (<= 30 minutes old)
        if age <= OTP_MAX_AGE_SECS && otps.len() < 2 {
            if let Some(code) = extract_otp_from_text(m.subject, m.body) {
                if seen.insert((QuickActionKind::Otp, code.clone())) {
                    otps.push(QuickActionItem {
                        kind: QuickActionKind::Otp,
                        label: format!("{code} · {sender_short}"),
                        value: code,
                        sender: sender_short.clone(),
                        channel: m.channel.to_string(),
                        message_id: m.message_id.to_string(),
                        sent_at: m.sent_at,
                    });
                }
            }
        }

        // 2. Meeting links (<= 48h) and Package tracking links (<= 14d)
        if age <= TRACKING_MAX_AGE_SECS && (meetings.len() < 2 || trackings.len() < 2) {
            let urls = extract_https_urls(m.body);
            for url in urls {
                if age <= MEETING_MAX_AGE_SECS && meetings.len() < 2 {
                    if let Some(platform) = classify_meeting_url(&url) {
                        if seen.insert((QuickActionKind::Meeting, url.clone())) {
                            let subj = m.subject.trim();
                            let title = if subj.is_empty() {
                                format!("{platform} · {sender_short}")
                            } else {
                                format!("{platform} · {}", subj.chars().take(42).collect::<String>())
                            };
                            meetings.push(QuickActionItem {
                                kind: QuickActionKind::Meeting,
                                label: title,
                                value: url.clone(),
                                sender: sender_short.clone(),
                                channel: m.channel.to_string(),
                                message_id: m.message_id.to_string(),
                                sent_at: m.sent_at,
                            });
                            continue;
                        }
                    }
                }
                if trackings.len() < 2 {
                    if let Some(carrier) = classify_tracking_url(&url) {
                        if seen.insert((QuickActionKind::Tracking, url.clone())) {
                            let subj = m.subject.trim();
                            let title = if subj.is_empty() {
                                format!("{carrier} · {sender_short}")
                            } else {
                                format!("{carrier} · {}", subj.chars().take(42).collect::<String>())
                            };
                            trackings.push(QuickActionItem {
                                kind: QuickActionKind::Tracking,
                                label: title,
                                value: url,
                                sender: sender_short.clone(),
                                channel: m.channel.to_string(),
                                message_id: m.message_id.to_string(),
                                sent_at: m.sent_at,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cap);
    for item in otps.into_iter().chain(meetings).chain(trackings) {
        out.push(item);
        if out.len() >= cap {
            break;
        }
    }
    out
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || (v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64)
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
                || v6.to_ipv4_mapped().is_some_and(|v4| is_disallowed_ip(IpAddr::V4(v4)))
        }
    }
}

/// Validates an RFC 8058 one-click unsubscribe URL against SSRF (requires `https://`, rejects
/// credentials, control chars, localhost, and private/CGNAT IP literals).
pub fn validate_unsubscribe_https_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("https://") {
        return Err("One-click unsubscribe requires an https:// URL.".into());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("Unsubscribe URL contains invalid whitespace or control characters.".into());
    }
    let after_scheme = &trimmed["https://".len()..];
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("Unsubscribe URL authority is invalid or contains userinfo.".into());
    }
    let host = if authority.starts_with('[') {
        let Some((h, _)) = authority[1..].split_once(']') else {
            return Err("Unsubscribe URL has unclosed IPv6 literal.".into());
        };
        h
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host_low = host.to_ascii_lowercase();
    if host_low.is_empty()
        || host_low == "localhost"
        || host_low.ends_with(".localhost")
        || host_low.ends_with(".local")
        || host_low.ends_with(".internal")
    {
        return Err(format!("Blocked local/private unsubscribe host `{host}`."));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_disallowed_ip(ip) {
            return Err(format!("Blocked private IP unsubscribe target `{host}`."));
        }
    }
    Ok(trimmed.to_string())
}

/// Executes an RFC 8058 one-click `List-Unsubscribe` HTTP POST (`List-Unsubscribe=One-Click`)
/// with strict HTTPS + DNS-pinned SSRF protection and disabled cross-host redirects.
pub async fn execute_one_click_unsubscribe(raw_url: &str) -> Result<u16, String> {
    let url = validate_unsubscribe_https_url(raw_url)?;
    let authority = url["https://".len()..]
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let (host, port): (&str, u16) = if authority.starts_with('[') {
        let (h, rest) = authority[1..]
            .split_once(']')
            .ok_or_else(|| "Unsubscribe URL has unclosed IPv6 literal.".to_string())?;
        let p = rest
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(443);
        (h, p)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let p = p_str
            .parse::<u16>()
            .map_err(|_| "Unsubscribe URL contains invalid port.".to_string())?;
        (h, p)
    } else {
        (authority, 443)
    };

    let host_owned = host.to_string();
    let addrs: Vec<std::net::SocketAddr> =
        tokio::task::spawn_blocking(move || (host_owned.as_str(), port).to_socket_addrs())
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("DNS resolution failed for unsubscribe host: {e}"))?
            .collect();
    if addrs.is_empty() {
        return Err("Unsubscribe host did not resolve to any address.".into());
    }
    for sa in &addrs {
        if is_disallowed_ip(sa.ip()) {
            return Err(format!(
                "Blocked RFC 8058 unsubscribe pointing to private IP {}",
                sa.ip()
            ));
        }
    }

    // Pin DNS resolution to the validated socket address (eliminates DNS-rebinding TOCTOU)
    // and disable env proxies so HTTP_PROXY cannot bypass SSRF checks.
    let client = reqwest::Client::builder()
        .no_proxy()
        .resolve_to_addrs(host, &addrs)
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| format!("HTTP client init failed: {e}"))?;
    let resp = client
        .post(&url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body("List-Unsubscribe=One-Click")
        .send()
        .await
        .map_err(|e| format!("RFC 8058 unsubscribe request failed: {e}"))?;
    let status = resp.status().as_u16();
    if (200..400).contains(&status) {
        Ok(status)
    } else {
        Err(format!(
            "Remote server returned HTTP {status} for one-click unsubscribe."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_fresh_otp_meeting_and_tracking_while_rejecting_false_positives() {
        let now = 1_800_000_000;
        let msgs = vec![
            QuickExtractInput {
                message_id: "m1",
                channel: "email",
                sender: "GitHub <noreply@github.com>",
                subject: "Your GitHub verification code",
                body: "Use security code 482910 to sign in. Valid in 2026 for 10 minutes.",
                sent_at: now - 120,
            },
            // Stale OTP (> 30m) must be ignored
            QuickExtractInput {
                message_id: "m2",
                channel: "email",
                sender: "Bank <alerts@bank.example>",
                subject: "Your OTP",
                body: "Your OTP is 998877.",
                sent_at: now - 3600,
            },
            // Non-OTP invoice price must NOT trigger OTP
            QuickExtractInput {
                message_id: "m3",
                channel: "email",
                sender: "Store <orders@shop.example>",
                subject: "Invoice 2026 confirmed",
                body: "Total paid: $4500. Track package at https://www.delhivery.com/track/package/123456",
                sent_at: now - 200,
            },
            QuickExtractInput {
                message_id: "m4",
                channel: "whatsapp",
                sender: "Alice",
                subject: "Design Sync",
                body: "Joining here: https://meet.google.com/abc-defg-hij",
                sent_at: now - 600,
            },
        ];

        let items = extract_quick_actions(&msgs, now, 6);
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].kind, QuickActionKind::Otp);
        assert_eq!(items[0].value, "482910");
        assert_eq!(items[1].kind, QuickActionKind::Meeting);
        assert_eq!(items[1].value, "https://meet.google.com/abc-defg-hij");
        assert_eq!(items[2].kind, QuickActionKind::Tracking);
        assert_eq!(
            items[2].value,
            "https://www.delhivery.com/track/package/123456"
        );

        // Sentence-ending OTP must be extracted, while decimal amounts must be rejected.
        assert_eq!(
            extract_otp_from_text("Verification", "Your one-time verification code is 739104."),
            Some("739104".to_string())
        );
        assert_eq!(
            extract_otp_from_text("OTP alert", "Please confirm your amount 1234.56 today."),
            None
        );
        assert!(validate_unsubscribe_https_url("https://mail.example.com/unsub?id=1").is_ok());
        assert!(validate_unsubscribe_https_url("http://mail.example.com/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://127.0.0.1/unsub").is_err());
        assert!(validate_unsubscribe_https_url("https://localhost/unsub").is_err());
    }
}
