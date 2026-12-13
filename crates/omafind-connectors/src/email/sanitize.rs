//! Safe HTML-to-text sanitization and subject normalization for indexed emails.

use omafind_core::redact::is_zero_width_filler;

const MAX_BODY_CHARS: usize = 16_000;

fn decode_html_entity(entity: &str) -> String {
    match entity {
        "amp" => "&".into(),
        "lt" => "<".into(),
        "gt" => ">".into(),
        "quot" => "\"".into(),
        "apos" | "#39" => "'".into(),
        "nbsp" => " ".into(),
        "zwnj" | "zwj" | "shy" => String::new(),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
                .unwrap_or_default()
        }
        _ if entity.starts_with('#') => entity[1..]
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .map(|c| c.to_string())
            .unwrap_or_default(),
        _ => format!("&{entity};"),
    }
}

/// Converts HTML email bodies into clean readable text while dropping `<script>`,
/// `<style>`, `<head>`, and tracking tags in O(N) time without mid-UTF8 slicing.
pub(crate) fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(MAX_BODY_CHARS));
    let mut out_chars = 0usize;
    let mut chars = html.char_indices().peekable();
    let mut skip_tag_depth: Option<&'static str> = None;
    let mut in_head = false;

    while let Some((idx, ch)) = chars.next() {
        if out_chars >= MAX_BODY_CHARS {
            break;
        }
        if ch == '<' {
            // Inside `<script>` / `<style>` / `<noscript>`, scan raw bytes directly for the
            // matching closing tag (avoiding UTF-8 char-boundary panics and tag-prefix bypasses).
            if let Some(skip_name) = skip_tag_depth {
                let rest = &html[idx..];
                let rb = rest.as_bytes();
                let end_off = 2 + skip_name.len();
                let is_closing_match = rb.get(1) == Some(&b'/')
                    && rb
                        .get(2..end_off)
                        .is_some_and(|b| b.eq_ignore_ascii_case(skip_name.as_bytes()))
                    && rb
                        .get(end_off)
                        .is_none_or(|b| matches!(*b, b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n'));
                if is_closing_match {
                    let after_name = idx + end_off;
                    if let Some(gt_rel) = html[after_name..].find('>') {
                        let end_pos = after_name + gt_rel + 1;
                        while let Some(&(j, _)) = chars.peek() {
                            if j >= end_pos {
                                break;
                            }
                            chars.next();
                        }
                        skip_tag_depth = None;
                    }
                    continue;
                }
                continue;
            }

            // HTML comments `<!-- ... -->` (only outside `<script>`/`<style>`).
            if html[idx..].starts_with("<!--") {
                let after_open = idx + 4;
                if let Some(rel) = html[after_open..].find("-->") {
                    let skip_until = after_open + rel + 3;
                    while let Some(&(j, _)) = chars.peek() {
                        if j >= skip_until {
                            break;
                        }
                        chars.next();
                    }
                }
                continue;
            }

            let mut inner_end = idx + 1;
            let mut closed = false;
            let mut in_quote: Option<char> = None;
            for (j, c) in chars.by_ref() {
                if let Some(q) = in_quote {
                    if c == q {
                        in_quote = None;
                    }
                } else if c == '"' || c == '\'' {
                    in_quote = Some(c);
                } else if c == '>' {
                    inner_end = j;
                    closed = true;
                    break;
                }
                inner_end = j + c.len_utf8();
            }
            if !closed {
                // Unclosed trailing `<...` at EOF — treat safely without panicking on multi-byte UTF-8.
                continue;
            }
            let raw_tag = &html[idx + 1..inner_end];
            let tag_trimmed = raw_tag.trim();
            let tag_name = tag_trimmed
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let is_closing = tag_trimmed.starts_with('/');

            if tag_name == "head" {
                in_head = !is_closing && !tag_trimmed.ends_with('/');
                continue;
            }

            if !is_closing && matches!(tag_name.as_str(), "script" | "style" | "noscript") {
                if !tag_trimmed.ends_with('/') {
                    skip_tag_depth = Some(match tag_name.as_str() {
                        "script" => "script",
                        "style" => "style",
                        _ => "noscript",
                    });
                }
                continue;
            }

            // Per HTML5, `<head>` implicitly closes when any non-metadata body element opens.
            if in_head {
                if !is_closing
                    && !tag_name.is_empty()
                    && !matches!(
                        tag_name.as_str(),
                        "title" | "base" | "link" | "meta" | "template" | "html" | "!doctype"
                    )
                {
                    in_head = false;
                } else {
                    continue;
                }
            }

            if matches!(
                tag_name.as_str(),
                "p" | "br"
                    | "div"
                    | "tr"
                    | "li"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "blockquote"
            ) {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                    out_chars += 1;
                }
                if tag_name == "li" && !is_closing {
                    out.push_str("- ");
                    out_chars += 2;
                }
            }
            continue;
        }

        if skip_tag_depth.is_some() || in_head {
            continue;
        }

        if ch == '&' {
            let mut entity = String::new();
            let mut found_semi = false;
            let mut look = chars.clone();
            for _ in 0..10 {
                if let Some((_, ec)) = look.next() {
                    if ec == ';' {
                        found_semi = true;
                        break;
                    }
                    if ec.is_whitespace() || ec == '<' {
                        break;
                    }
                    entity.push(ec);
                } else {
                    break;
                }
            }
            if found_semi && !entity.is_empty() {
                for _ in 0..=entity.chars().count() {
                    chars.next();
                }
                let decoded = decode_html_entity(&entity);
                for dc in decoded.chars() {
                    if dc == '\0' || is_zero_width_filler(dc) {
                        continue;
                    }
                    out.push(dc);
                    out_chars += 1;
                }
                continue;
            }
        }

        if ch == '\0' || is_zero_width_filler(ch) {
            continue;
        }

        out.push(ch);
        out_chars += 1;
    }

    normalize_whitespace(&out)
}

pub(crate) fn normalize_whitespace(text: &str) -> String {
    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    for line in text.replace("\r\n", "\n").lines() {
        let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(collapsed);
        }
    }
    let joined = lines.join("\n").trim().to_string();
    if joined.chars().count() <= MAX_BODY_CHARS {
        joined
    } else {
        let trunc: String = joined.chars().take(MAX_BODY_CHARS).collect();
        format!("{trunc}...")
    }
}

pub(crate) fn normalize_subject_for_thread(subject: &str) -> String {
    let core = omafind_core::db::normalize_email_subject_core(subject);
    if core.is_empty() {
        subject.trim().to_ascii_lowercase()
    } else {
        core
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_scripts_tracking_and_decodes_entities() {
        let html = "<html><head><style>.a{color:red}</style></head><body><script>alert(1)</script><p>Hi\u{034f}\u{200c} &amp; Welcome &quot;Team&quot;!</p><ul><li>Item 1</li><li>Item 2</li></ul><img src=\"https://track.example/open.gif\" width=\"1\"/></body></html>";
        let txt = html_to_text(html);
        assert!(!txt.contains("alert(1)"));
        assert!(!txt.contains("color:red"));
        assert!(!txt.contains('\u{034f}'));
        assert!(!txt.contains('\u{200c}'));
        assert!(txt.contains("Hi & Welcome \"Team\"!"));
        assert!(txt.contains("- Item 1"));
    }

    #[test]
    fn handles_unclosed_tag_with_multibyte_utf8_at_eof() {
        let html = "<p>Hello</p><é";
        assert_eq!(html_to_text(html), "Hello");
    }

    #[test]
    fn handles_utf8_close_tag_in_head_and_implicit_body() {
        let html = "<html><head><title>Meta</title></aaaé><p>Implicit body text</p></html>";
        let txt = html_to_text(html);
        assert!(txt.contains("Implicit body text"), "got: {txt}");
        assert!(!txt.contains("Meta"), "head title should be skipped: {txt}");
    }

    #[test]
    fn normalizes_reply_subject_chain() {
        assert_eq!(
            normalize_subject_for_thread("Re: Fwd: Re: Q4 Pricing Proposal"),
            "q4 pricing proposal"
        );
        assert_eq!(
            normalize_subject_for_thread("RE : [Ticket No:380] Re: SPS1861314 Keytruda InJ PAP Order Details"),
            "[ticket no:380] sps1861314 keytruda inj pap order details"
        );
    }
}
