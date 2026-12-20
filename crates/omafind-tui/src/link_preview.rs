//! On-demand public HTTPS link metadata preview resolver for WhatsApp thread previews:
//! - Extracts safe public `https://` URLs (SSRF-guarded against localhost/LAN/private hosts).
//! - Resolves YouTube links (`watch?v=`, `live/`, `shorts/`, `embed/`, `youtu.be/`) directly via
//!   lightweight YouTube oEmbed JSON (title + channel, zero image downloads).
//! - Resolves general public webpages via fast `<head>`-only OpenGraph (`og:title`, `og:site_name`,
//!   `og:description`, `<title>`) parsing without fetching heavy image payloads.
//! - Disk- & memory-caches JSON metadata under `$XDG_CACHE_HOME/omafind/link_thumbs`
//!   (`0700` / `0600`) so revisited chats render instantaneously.

use crate::state::ThreadLinkThumb;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type CachedMetaVal = Option<(String, Option<String>)>;

static LINK_META_MEMO: OnceLock<Mutex<HashMap<String, CachedMetaVal>>> = OnceLock::new();

fn link_meta_memo() -> &'static Mutex<HashMap<String, CachedMetaVal>> {
    LINK_META_MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

const MAX_HTML_PEEK_BYTES: usize = 96 * 1024;
const MAX_OEMBED_JSON_BYTES: usize = 64 * 1024;
const MAX_PUBLIC_REDIRECTS: usize = 4;
const CACHE_TTL_SECS: i64 = 7 * 86_400;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CachedLinkMeta {
    url: String,
    domain: String,
    title: Option<String>,
    #[serde(default)]
    site_name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    thumb_ext: Option<String>,
    fetched_at: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenGraphMeta {
    pub title: Option<String>,
    pub site_name: Option<String>,
    pub description: Option<String>,
    pub image_url: Option<String>,
}

fn cache_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| omafind_core::paths::home_dir().join(".cache"));
    base.join("omafind").join("link_thumbs")
}

fn url_cache_stem(url: &str) -> String {
    omafind_core::util::sha256_hex(url)[..32].to_string()
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Extracts unique, public, SSRF-safe `https://` URLs from message body text.
pub fn extract_public_https_urls(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let Some(pos) = raw.find("https://") else {
            continue;
        };
        let mut candidate = &raw[pos..];
        while let Some(last) = candidate.chars().last() {
            if matches!(
                last,
                ')' | ']' | '>' | '"' | '\'' | ',' | '.' | ';' | '!' | '`'
            ) {
                candidate = &candidate[..candidate.len() - last.len_utf8()];
            } else {
                break;
            }
        }
        if candidate.len() <= "https://a.co".len() || !is_safe_public_https_url(candidate) {
            continue;
        }
        let s = candidate.to_string();
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

pub fn url_host(url: &str) -> Option<&str> {
    let rest = url.strip_prefix("https://")?;
    let auth = rest.split(['/', '?', '#']).next()?;
    if auth.is_empty()
        || auth.contains('@')
        || auth.contains('\\')
        || auth.chars().any(char::is_control)
    {
        return None;
    }
    if let Some(bracketed) = auth.strip_prefix('[') {
        return bracketed.split(']').next();
    }
    Some(auth.split(':').next().unwrap_or(auth))
}

pub fn url_domain_display(url: &str) -> String {
    url_host(url)
        .unwrap_or("link")
        .strip_prefix("www.")
        .unwrap_or_else(|| url_host(url).unwrap_or("link"))
        .to_string()
}

fn is_public_ipv4(v4: Ipv4Addr) -> bool {
    let [a, b, c, _] = v4.octets();
    let is_cgnat = a == 100 && (64..=127).contains(&b); // 100.64.0.0/10
    let is_this_network = a == 0; // 0.0.0.0/8
    let is_benchmark = a == 198 && (b == 18 || b == 19); // 198.18.0.0/15
    let is_reserved = a >= 240; // 240.0.0.0/4 + broadcast
    let is_ietf_protocol = a == 192 && b == 0 && c == 0; // 192.0.0.0/24
    !v4.is_private()
        && !v4.is_loopback()
        && !v4.is_link_local()
        && !v4.is_unspecified()
        && !v4.is_broadcast()
        && !v4.is_multicast()
        && !v4.is_documentation()
        && !is_cgnat
        && !is_this_network
        && !is_benchmark
        && !is_reserved
        && !is_ietf_protocol
}

/// True only when `ip` is a globally routable public unicast IPv4/IPv6 address.
/// Blocks loopback, RFC1918, CGNAT, link-local (`169.254.0.0/16`, `fe80::/10`), ULA (`fc00::/7`),
/// IPv4-mapped IPv6 (`::ffff:127.0.0.1`), NAT64 (`64:ff9b::/96`), documentation, and multicast ranges.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_public_ipv4(mapped);
            }
            let segs = v6.segments();
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
            let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
            let is_doc = segs[0] == 0x2001 && segs[1] == 0x0db8;
            let is_discard = segs[0] == 0x0100 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0;
            let is_teredo = segs[0] == 0x2001 && segs[1] == 0x0000;
            // IPv4-compatible IPv6 (`::a.b.c.d`, deprecated) — check embedded IPv4!
            if segs[0] == 0 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0 && segs[4] == 0 && segs[5] == 0
                && (segs[6] != 0 || segs[7] > 1)
            {
                let embedded = Ipv4Addr::new(
                    (segs[6] >> 8) as u8,
                    (segs[6] & 0xff) as u8,
                    (segs[7] >> 8) as u8,
                    (segs[7] & 0xff) as u8,
                );
                return is_public_ipv4(embedded);
            }
            // 6to4 (`2002:aabb:ccdd::/48`) — check embedded IPv4!
            if segs[0] == 0x2002 {
                let embedded = Ipv4Addr::new(
                    (segs[1] >> 8) as u8,
                    (segs[1] & 0xff) as u8,
                    (segs[2] >> 8) as u8,
                    (segs[2] & 0xff) as u8,
                );
                return is_public_ipv4(embedded);
            }
            let is_nat64_well_known = segs[0] == 0x0064
                && segs[1] == 0xff9b
                && segs[2] == 0
                && segs[3] == 0
                && segs[4] == 0
                && segs[5] == 0;
            if is_nat64_well_known {
                let embedded = Ipv4Addr::new(
                    (segs[6] >> 8) as u8,
                    (segs[6] & 0xff) as u8,
                    (segs[7] >> 8) as u8,
                    (segs[7] & 0xff) as u8,
                );
                return is_public_ipv4(embedded);
            }
            !v6.is_loopback()
                && !v6.is_unspecified()
                && !v6.is_unique_local()
                && !v6.is_multicast()
                && !is_link_local
                && !is_site_local
                && !is_doc
                && !is_discard
                && !is_teredo
        }
    }
}

pub fn is_safe_public_https_url(url: &str) -> bool {
    if url.contains('\\') || url.chars().any(char::is_control) {
        return false;
    }
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if parsed.scheme() != "https" || !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(raw_host) = parsed.host_str() else {
        return false;
    };
    let unbracketed = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host);
    let host = unbracketed.trim().trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".localhost")
        || host.ends_with(".home.arpa")
    {
        return false;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return is_public_ip(ip);
    }
    host.contains('.')
}

/// Performs an SSRF-hardened HTTPS `GET` with manual redirect validation and DNS-pinned socket
/// addresses: every redirect hop and every DNS-resolved IP must pass `is_safe_public_https_url`
/// and `is_public_ip`, preventing DNS rebinding and private-network redirects.
pub(crate) async fn fetch_public_https_checked(
    start_url: &str,
    accept: &str,
    user_agent: &str,
    timeout: Duration,
) -> Result<(reqwest::Response, String), String> {
    let mut current_url = start_url.trim().to_string();
    for hop in 0..=MAX_PUBLIC_REDIRECTS {
        if !is_safe_public_https_url(&current_url) {
            return Err("Blocked unsafe or non-public HTTPS URL.".into());
        }
        let parsed =
            reqwest::Url::parse(&current_url).map_err(|e| format!("Invalid URL: {e}"))?;
        let raw_host = parsed
            .host_str()
            .ok_or_else(|| "URL missing host.".to_string())?;
        let host_unbracketed = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host);
        let port = parsed.port_or_known_default().unwrap_or(443);

        let mut builder = reqwest::Client::builder()
            .timeout(timeout)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(user_agent);

        if let Ok(ip) = host_unbracketed.parse::<IpAddr>() {
            if !is_public_ip(ip) {
                return Err("Blocked non-public IP address.".into());
            }
        } else {
            let resolved = tokio::time::timeout(
                timeout,
                tokio::net::lookup_host((host_unbracketed, port)),
            )
            .await
            .map_err(|_| "DNS lookup timed out.".to_string())?
            .map_err(|e| format!("DNS lookup failed: {e}"))?;
            let addrs: Vec<std::net::SocketAddr> = resolved.collect();
            if addrs.is_empty() {
                return Err("DNS returned no addresses.".into());
            }
            if !addrs.iter().all(|a| is_public_ip(a.ip())) {
                return Err("Blocked URL resolving to a private or non-public IP.".into());
            }
            builder = builder.resolve_to_addrs(host_unbracketed, &addrs);
        }

        let client = builder
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;
        let resp = client
            .get(&current_url)
            .header(reqwest::header::ACCEPT, accept)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {e}"))?;

        if resp.status().is_redirection() {
            if hop >= MAX_PUBLIC_REDIRECTS {
                return Err("Too many HTTP redirects.".into());
            }
            let Some(loc) = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            else {
                return Err(format!("Redirect {} missing Location header.", resp.status()));
            };
            let next = parsed
                .join(loc.trim())
                .map_err(|e| format!("Invalid redirect target: {e}"))?;
            current_url = next.to_string();
            continue;
        }
        return Ok((resp, current_url));
    }
    Err("Too many HTTP redirects.".into())
}

/// Extracts a clean YouTube video ID from `youtube.com/watch?v=`, `/live/`, `/shorts/`,
/// `/embed/`, or `youtu.be/` URLs.
pub fn parse_youtube_video_id(url: &str) -> Option<String> {
    let host = url_host(url)?.to_ascii_lowercase();
    let rest = url.strip_prefix("https://")?;
    let path_and_q = rest.split_once('/')?.1;
    let (path, query) = match path_and_q.split_once('?') {
        Some((p, q)) => (p, Some(q.split('#').next().unwrap_or(q))),
        None => (path_and_q.split('#').next().unwrap_or(path_and_q), None),
    };

    let candidate = if host == "youtu.be" || host == "www.youtu.be" {
        path.split('/').next().unwrap_or("")
    } else if host == "youtube.com"
        || host == "www.youtube.com"
        || host == "m.youtube.com"
        || host == "music.youtube.com"
    {
        let mut segs = path.split('/');
        match segs.next().unwrap_or("") {
            "shorts" | "live" | "embed" | "v" => segs.next().unwrap_or(""),
            "watch" => query?
                .split('&')
                .find_map(|kv| kv.strip_prefix("v="))
                .unwrap_or(""),
            _ => return None,
        }
    } else {
        return None;
    };

    let clean = candidate.trim();
    if (6..=20).contains(&clean.len())
        && clean
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        Some(clean.to_string())
    } else {
        None
    }
}

fn is_direct_image_url(url: &str) -> bool {
    let base = url.split(['?', '#']).next().unwrap_or(url);
    let ext = Path::new(base)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp" | "gif")
}

pub fn decode_html_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(semi) = after.find(';').filter(|&s| s <= 12) {
            let ent = &after[1..semi];
            let decoded_char: Option<char> = if let Some(hex) =
                ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X"))
            {
                u32::from_str_radix(hex, 16)
                    .ok()
                    .and_then(char::from_u32)
            } else if let Some(dec) = ent.strip_prefix('#') {
                dec.parse::<u32>().ok().and_then(char::from_u32)
            } else {
                match ent {
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "nbsp" => Some(' '),
                    "middot" => Some('·'),
                    "ndash" => Some('–'),
                    "mdash" => Some('—'),
                    "lsquo" => Some('‘'),
                    "rsquo" => Some('’'),
                    "ldquo" => Some('“'),
                    "rdquo" => Some('”'),
                    "hellip" => Some('…'),
                    "copy" => Some('©'),
                    _ => None,
                }
            };
            if let Some(ch) = decoded_char {
                out.push(if ch == '\u{a0}' { ' ' } else { ch });
                rest = &after[semi + 1..];
                continue;
            }
        } else if let Some(digits) = after
            .strip_prefix("&#x")
            .or_else(|| after.strip_prefix("&#X"))
        {
            let hex_len = digits
                .bytes()
                .take(8)
                .take_while(|b| b.is_ascii_hexdigit())
                .count();
            let tail = &digits[hex_len..];
            if tail.is_empty() || tail.starts_with('…') || tail.starts_with("...") {
                rest = tail;
                continue;
            }
        } else if let Some(digits) = after.strip_prefix("&#") {
            let dec_len = digits
                .bytes()
                .take(8)
                .take_while(|b| b.is_ascii_digit())
                .count();
            let tail = &digits[dec_len..];
            if tail.is_empty() || tail.starts_with('…') || tail.starts_with("...") {
                rest = tail;
                continue;
            }
        }
        out.push('&');
        rest = &after[1..];
    }
    out.push_str(rest);
    let cleaned: String = out
        .chars()
        .filter_map(|ch| match ch {
            '\u{a0}' | '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect();
    cleaned.trim().to_string()
}

pub fn clean_link_title(raw: &str, site_name: Option<&str>) -> String {
    let mut s = decode_html_entities(raw);
    // Strip Facebook / social metric prefixes like "3.2K views · 4.1K reactions | Actual Title"
    if let Some((head, tail)) = s.split_once(" | ") {
        let head_t = head.trim();
        let starts_num = head_t.chars().next().is_some_and(|c| c.is_ascii_digit());
        if starts_num && head_t.contains('·') && head_t.chars().count() < 56 {
            let t_clean = tail.trim();
            if t_clean.is_empty() {
                return String::new();
            }
            s = t_clean.to_string();
        }
    } else {
        let trimmed = s.trim();
        let starts_num = trimmed.chars().next().is_some_and(|c| c.is_ascii_digit());
        if starts_num && trimmed.contains('·') && trimmed.chars().count() < 64 {
            return String::new();
        }
    }
    if let Some(site) = site_name {
        let site_short = site.split(" · ").next().unwrap_or(site).trim();
        for sep in [" | ", " - ", " — "] {
            let suf = format!("{sep}{site_short}");
            if s.ends_with(&suf) {
                let candidate = s[..s.len() - suf.len()].trim();
                if !candidate.is_empty() {
                    s = candidate.to_string();
                }
                break;
            }
        }
    }
    s
}

fn html_unescape_basic(raw: &str) -> String {
    decode_html_entities(raw)
}

fn resolve_https_ref(raw_ref: &str, base_url: &str) -> Option<String> {
    let trimmed = html_unescape_basic(raw_ref);
    if trimmed.is_empty() {
        return None;
    }
    let abs = if trimmed.starts_with("https://") {
        trimmed
    } else if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else if trimmed.starts_with('/') {
        let host = url_host(base_url)?;
        format!("https://{host}{trimmed}")
    } else {
        return None;
    };
    is_safe_public_https_url(&abs).then_some(abs)
}

fn extract_attr(tag_lower: &str, tag_orig: &str, attr_name: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr_name}={quote}");
        if let Some(pos) = tag_lower.find(&pat) {
            let after = &tag_orig[pos + pat.len()..];
            if let Some(end) = after.find(quote) {
                return Some(html_unescape_basic(&after[..end]));
            }
        }
    }
    None
}

fn clean_meta_text(raw: &str, max_chars: usize) -> Option<String> {
    let decoded = decode_html_entities(raw);
    let collapsed = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() <= max_chars {
        Some(trimmed.to_string())
    } else {
        let cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        Some(format!("{}…", cut.trim_end()))
    }
}

/// Parses OpenGraph / Twitter card metadata and fallback `<title>` cleanly from HTML.
pub fn parse_opengraph_metadata(html: &str, base_url: &str) -> OpenGraphMeta {
    let mut meta = OpenGraphMeta::default();
    let mut og_title: Option<String> = None;
    let mut tw_title: Option<String> = None;
    let mut og_site: Option<String> = None;
    let mut og_desc: Option<String> = None;
    let mut tw_desc: Option<String> = None;
    let mut std_desc: Option<String> = None;
    let mut og_image: Option<String> = None;
    let mut tw_image: Option<String> = None;

    let lower = html.to_ascii_lowercase();
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find("<meta") {
        let start = cursor + rel_start;
        let Some(rel_end) = lower[start..].find('>') else {
            break;
        };
        let end = start + rel_end + 1;
        let tag_orig = &html[start..end];
        let tag_low = &lower[start..end];

        let key = extract_attr(tag_low, tag_orig, "property")
            .or_else(|| extract_attr(tag_low, tag_orig, "name"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if let Some(content) = extract_attr(tag_low, tag_orig, "content") {
            match key.as_str() {
                "og:title" if og_title.is_none() => {
                    og_title = clean_meta_text(&content, 120);
                }
                "twitter:title" if tw_title.is_none() => {
                    tw_title = clean_meta_text(&content, 120);
                }
                "og:site_name" if og_site.is_none() => {
                    og_site = clean_meta_text(&content, 48);
                }
                "og:description" if og_desc.is_none() => {
                    og_desc = clean_meta_text(&content, 150);
                }
                "twitter:description" if tw_desc.is_none() => {
                    tw_desc = clean_meta_text(&content, 150);
                }
                "description" if std_desc.is_none() => {
                    std_desc = clean_meta_text(&content, 150);
                }
                "og:image" | "og:image:secure_url" if og_image.is_none() => {
                    og_image = resolve_https_ref(&content, base_url);
                }
                "twitter:image" | "twitter:image:src" if tw_image.is_none() => {
                    tw_image = resolve_https_ref(&content, base_url);
                }
                _ => {}
            }
        }
        cursor = end;
        if og_title.is_some() && og_desc.is_some() && og_site.is_some() && og_image.is_some() {
            break;
        }
    }

    let fallback_title = lower.find("<title").and_then(|s| {
        let open_end = lower[s..].find('>')? + s + 1;
        let rel_end = lower[open_end..].find("</title>")?;
        let t = html_unescape_basic(&html[open_end..open_end + rel_end]);
        clean_meta_text(&t, 120)
    });

    meta.site_name = og_site;
    meta.description = og_desc.or(tw_desc).or(std_desc);
    meta.title = og_title
        .or(tw_title)
        .or(fallback_title)
        .map(|t| clean_link_title(&t, meta.site_name.as_deref()))
        .filter(|t| !t.is_empty())
        .or_else(|| meta.description.clone());
    meta.image_url = og_image.or(tw_image);
    meta
}

/// Strips `https://`, `www.`, and noisy share/tracking query params (`si`, `mibextid`, `fbclid`,
/// `igshid`, `utm_*`, `trk*`, `lipi`, `midToken`, `qs`) so links read cleanly in minimal UI layouts.
pub fn clean_display_url(url: &str) -> String {
    let trimmed = url.trim();
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let without_www = without_scheme
        .strip_prefix("www.")
        .unwrap_or(without_scheme);
    let (base, query_opt) = match without_www.split_once('?') {
        Some((b, q)) => (b.trim_end_matches('/'), Some(q)),
        None => (without_www.trim_end_matches('/'), None),
    };
    let Some(q) = query_opt else {
        return base.to_string();
    };
    let kept: Vec<&str> = q
        .split('&')
        .filter(|kv| {
            let k = kv.split('=').next().unwrap_or("").to_ascii_lowercase();
            !k.is_empty()
                && !matches!(
                    k.as_str(),
                    "si" | "mibextid"
                        | "fbclid"
                        | "igshid"
                        | "feature"
                        | "gclid"
                        | "lipi"
                        | "midtoken"
                        | "midsig"
                        | "trk"
                        | "trkemail"
                        | "eid"
                        | "otptoken"
                        | "mc_cid"
                        | "mc_eid"
                        | "qs"
                )
                && !k.starts_with("utm_")
        })
        .collect();
    if kept.is_empty() {
        base.to_string()
    } else {
        format!("{base}?{}", kept.join("&"))
    }
}

/// Fast JSON-only cache lookup returning `(domain, title)` without decoding image bytes.
/// Uses a bounded in-memory lookup table so per-frame card rendering never hits disk.
pub fn load_cached_link_meta(url: &str) -> Option<(String, Option<String>)> {
    if let Ok(memo) = link_meta_memo().lock() {
        if let Some(hit) = memo.get(url) {
            return hit.clone();
        }
    }
    let meta_path = cache_dir().join(format!("{}.json", url_cache_stem(url)));
    let computed = fs::read_to_string(&meta_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<CachedLinkMeta>(&raw).ok())
        .filter(|meta| {
            meta.url == url && now_unix_secs().saturating_sub(meta.fetched_at) <= CACHE_TTL_SECS
        })
        .map(|meta| {
            let site_ref = meta.site_name.as_deref();
            let clean_t = meta
                .title
                .map(|t| clean_link_title(&t, site_ref))
                .filter(|t| !t.is_empty())
                .or_else(|| meta.description.as_deref().and_then(|d| clean_meta_text(d, 140)));
            (meta.domain, clean_t)
        });
    if let Ok(mut memo) = link_meta_memo().lock() {
        if memo.len() >= 512 {
            memo.clear();
        }
        memo.insert(url.to_string(), computed.clone());
    }
    computed
}

/// Checks only the local JSON metadata cache (`0ms`) without decoding any images or hitting network.
pub fn load_cached_link_thumbnail(url: &str) -> Option<ThreadLinkThumb> {
    let dir = cache_dir();
    let stem = url_cache_stem(url);
    let meta_path = dir.join(format!("{stem}.json"));
    let raw = fs::read_to_string(&meta_path).ok()?;
    let meta: CachedLinkMeta = serde_json::from_str(&raw).ok()?;
    if meta.url != url || now_unix_secs().saturating_sub(meta.fetched_at) > CACHE_TTL_SECS {
        return None;
    }
    let site_name = meta.site_name.as_deref().map(decode_html_entities);
    let description = meta.description.and_then(|d| clean_meta_text(&d, 150));
    let title = meta
        .title
        .map(|t| clean_link_title(&t, site_name.as_deref()))
        .filter(|t| !t.is_empty())
        .or_else(|| description.clone());
    if title.is_none() && description.is_none() {
        return None;
    }
    if let Ok(mut memo) = link_meta_memo().lock() {
        if memo.len() >= 512 {
            memo.clear();
        }
        memo.insert(
            url.to_string(),
            Some((meta.domain.clone(), title.clone())),
        );
    }
    Some(ThreadLinkThumb {
        url: meta.url,
        domain: meta.domain,
        title,
        site_name,
        description,
    })
}

fn persist_link_meta(
    url: &str,
    domain: &str,
    title: Option<&str>,
    site_name: Option<&str>,
    description: Option<&str>,
) {
    let dir = cache_dir();
    if omafind_core::paths::ensure_secure_dir(&dir).is_err() {
        return;
    }
    let stem = url_cache_stem(url);
    let meta = CachedLinkMeta {
        url: url.to_string(),
        domain: domain.to_string(),
        title: title.map(ToString::to_string),
        site_name: site_name.map(ToString::to_string),
        description: description.map(ToString::to_string),
        thumb_ext: None,
        fetched_at: now_unix_secs(),
    };
    if let Ok(json) = serde_json::to_string(&meta) {
        let meta_path = dir.join(format!("{stem}.json"));
        let tmp_path = dir.join(format!(
            ".{stem}.{}.tmp",
            omafind_core::util::generate_random_hex(6)
        ));
        let write_res = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .and_then(|mut f| f.write_all(json.as_bytes()));
        let renamed = match write_res {
            Ok(()) => match fs::rename(&tmp_path, &meta_path) {
                Ok(()) => true,
                Err(_) => {
                    let _ = fs::remove_file(&tmp_path);
                    false
                }
            },
            Err(_) => {
                let _ = fs::remove_file(&tmp_path);
                false
            }
        };
        if renamed {
            if let Ok(mut memo) = link_meta_memo().lock() {
                if memo.len() >= 512 {
                    memo.clear();
                }
                memo.insert(
                    url.to_string(),
                    Some((domain.to_string(), title.map(ToString::to_string))),
                );
            }
        }
    }
}

/// Resolves lightweight URL metadata (title, site/channel, clean description) using local cache ->
/// YouTube oEmbed JSON -> fast `<head>`-only OpenGraph HTML peek (zero image downloads).
pub async fn resolve_link_thumbnail(url: String) -> Option<ThreadLinkThumb> {
    if !is_safe_public_https_url(&url) {
        return None;
    }
    if let Some(cached) = load_cached_link_thumbnail(&url) {
        return Some(cached);
    }

    let domain = url_domain_display(&url);
    if let Some(yt_id) = parse_youtube_video_id(&url) {
        let oembed_url = format!(
            "https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={yt_id}&format=json"
        );
        if let Ok((mut resp, _)) = fetch_public_https_checked(
            &oembed_url,
            "application/json",
            "omafind/0.6 (Linux desktop assistant; +https://omarchy.org)",
            Duration::from_secs(3),
        )
        .await
        {
            if resp.status().is_success() {
                let mut body = Vec::new();
                let mut truncated = false;
                while let Ok(Some(chunk)) = resp.chunk().await {
                    if body.len().saturating_add(chunk.len()) > MAX_OEMBED_JSON_BYTES {
                        truncated = true;
                        break;
                    }
                    body.extend_from_slice(&chunk);
                }
                if !truncated {
                    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&body) {
                        let title = val
                            .get("title")
                            .and_then(|v| v.as_str())
                            .and_then(|s| clean_meta_text(s, 120));
                        let author = val
                            .get("author_name")
                            .and_then(|v| v.as_str())
                            .and_then(|s| clean_meta_text(s, 48));
                        let site_name = author.map(|a| format!("YouTube · {a}"));
                        if title.is_some() {
                            persist_link_meta(
                                &url,
                                &domain,
                                title.as_deref(),
                                site_name.as_deref(),
                                None,
                            );
                            return Some(ThreadLinkThumb {
                                url,
                                domain,
                                title,
                                site_name,
                                description: None,
                            });
                        }
                    }
                }
            }
        }
        return None;
    }

    if is_direct_image_url(&url) {
        return None;
    }

    let (mut resp, final_url) = fetch_public_https_checked(
        &url,
        "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
        "Mozilla/5.0 (X11; Linux x86_64) omafind/0.6",
        Duration::from_secs(4),
    )
    .await
    .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !ct.is_empty() && !ct.contains("html") && !ct.contains("xhtml") {
        return None;
    }

    let mut html_bytes = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        let prev_len = html_bytes.len();
        let remaining = MAX_HTML_PEEK_BYTES.saturating_sub(prev_len);
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        html_bytes.extend_from_slice(&chunk[..take]);
        if html_bytes.len() >= MAX_HTML_PEEK_BYTES {
            break;
        }
        // Only scan the newly appended tail (+7 bytes overlap for `</head>` split across chunks).
        let scan_start = prev_len.saturating_sub(7);
        let tail = String::from_utf8_lossy(&html_bytes[scan_start..]);
        if tail.to_ascii_lowercase().contains("</head>") {
            break;
        }
    }
    let html = String::from_utf8_lossy(&html_bytes);
    let og = parse_opengraph_metadata(&html, &final_url);
    if og.title.is_some() || og.description.is_some() {
        persist_link_meta(
            &url,
            &domain,
            og.title.as_deref(),
            og.site_name.as_deref(),
            og.description.as_deref(),
        );
        return Some(ThreadLinkThumb {
            url,
            domain,
            title: og.title,
            site_name: og.site_name,
            description: og.description,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_youtube_ids_across_watch_shorts_live_and_youtu_be() {
        assert_eq!(
            parse_youtube_video_id("https://youtube.com/shorts/pAHC9A6qi08?si=mLyBI_aaYqJ0esZj")
                .as_deref(),
            Some("pAHC9A6qi08")
        );
        assert_eq!(
            parse_youtube_video_id(
                "https://www.youtube.com/live/r8nDp5oXC1Q?si=Lei6j3sbGvysycMl"
            )
            .as_deref(),
            Some("r8nDp5oXC1Q")
        );
        assert_eq!(
            parse_youtube_video_id("https://youtu.be/Gh_NDW6c7Qc?si=azQNuyvpBMwS4I9q").as_deref(),
            Some("Gh_NDW6c7Qc")
        );
        assert_eq!(
            parse_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s").as_deref(),
            Some("dQw4w9WgXcQ")
        );
        assert_eq!(parse_youtube_video_id("https://github.com/rust-lang/rust"), None);
        assert_eq!(
            clean_display_url("https://youtube.com/shorts/pAHC9A6qi08?si=mLyBI_aaYqJ0esZj"),
            "youtube.com/shorts/pAHC9A6qi08"
        );
        assert_eq!(
            clean_display_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&si=xyz&t=42s"),
            "youtube.com/watch?v=dQw4w9WgXcQ&t=42s"
        );
        assert_eq!(
            clean_display_url(
                "https://www.linkedin.com/comm/me/search-appearances/?lipi=abc&midToken=xyz&trk=eml&eid=1&otpToken=99"
            ),
            "linkedin.com/comm/me/search-appearances"
        );
    }

    #[test]
    fn extracts_public_https_urls_and_blocks_private_hosts() {
        let urls = extract_public_https_urls(
            "Check https://youtu.be/Gh_NDW6c7Qc, http://insecure.example, https://127.0.0.1/secret and https://localhost:8080/x",
        );
        assert_eq!(urls, vec!["https://youtu.be/Gh_NDW6c7Qc"]);
    }

    #[test]
    fn parses_opengraph_title_and_resolves_relative_image_urls() {
        let html = r#"
            <html><head>
              <meta property="og:title" content="Keytruda &amp; Oncology Update" />
              <meta property="og:image" content="/assets/thumb.jpg" />
              <title>Fallback</title>
            </head></html>
        "#;
        let og = parse_opengraph_metadata(html, "https://example.org/news/123");
        assert_eq!(og.title.as_deref(), Some("Keytruda & Oncology Update"));
        assert_eq!(
            og.image_url.as_deref(),
            Some("https://example.org/assets/thumb.jpg")
        );
    }

    #[test]
    fn decodes_numeric_entities_and_strips_facebook_stat_noise() {
        assert_eq!(
            decode_html_entities("3.2&#xa0;K &#xb7; &#x2764; &#x9b9;&#x9be;&#x9be…"),
            "3.2 K · ❤ হা…"
        );
        assert_eq!(
            clean_link_title(
                "3.2K views &#xb7; 4.1K reactions | Real Headline Title | Facebook",
                Some("Facebook"),
            ),
            "Real Headline Title"
        );
        assert_eq!(
            clean_link_title(
                "3.2&#xa0;&#xcb2; &#xcb5;&#xcc0;&#xc95; &#xb7; 4.1&#xcb8;&#xcbe; &#xcaa…",
                None,
            ),
            ""
        );
    }

    #[test]
    fn ssrf_guard_blocks_private_ipv6_mapped_cgnat_userinfo_and_control_chars() {
        for bad_ip in [
            "127.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.1",
            "198.18.0.1",
            "240.0.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "fe80::1",
            "fc00::1",
            "64:ff9b::127.0.0.1",
            "2001:db8::1",
        ] {
            let ip: IpAddr = bad_ip.parse().unwrap();
            assert!(!is_public_ip(ip), "must block non-public IP: {bad_ip}");
        }
        assert!(is_public_ip("1.1.1.1".parse().unwrap()));
        assert!(is_public_ip("2606:4700:4700::1111".parse().unwrap()));

        for bad_url in [
            "https://user:pass@example.com/a",
            "https://localhost./secret",
            "https://printer.local./status",
            "https://router.home.arpa/admin",
            "https://[::ffff:127.0.0.1]/meta",
            "https://[fe80::1]/meta",
            "https://0x7f000001/meta",
            "https://example.com\\evil/x",
            "https://example.com/a\nb",
            "http://example.com/insecure",
        ] {
            assert!(
                !is_safe_public_https_url(bad_url),
                "must block unsafe URL: {bad_url}"
            );
        }
        assert!(is_safe_public_https_url("https://example.org/news/123"));

        // Terminal escape / control characters (literal or entity-encoded) must be stripped.
        assert_eq!(
            decode_html_entities("Title\x1b]52;c;abc\x07&#x1b;\tLine2\nEnd"),
            "Title]52;c;abc Line2 End"
        );
    }
}
