/// Safe HTML-to-text sanitization and subject normalization for indexed emails.

const MAX_BODY_CHARS: usize = 16_000;

fn decode_html_entity(entity: &str) -> String {
    match entity {
        "amp" => "&".into(),
        "lt" => "<".into(),
        "gt" => ">".into(),
        "quot" => "\"".into(),
        "apos" | "#39" => "'".into(),
        "nbsp" => " ".into(),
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
/// `<style>`, `<head>`, and tracking tags.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(MAX_BODY_CHARS));
    let mut chars = html.char_indices().peekable();
    let mut skip_tag_depth: Option<&'static str> = None;

    while let Some((idx, ch)) = chars.next() {
        if out.chars().count() >= MAX_BODY_CHARS {
            break;
        }
        if ch == '<' {
            let mut end = idx + 1;
            while let Some((j, c)) = chars.next() {
                end = j + c.len_utf8();
                if c == '>' {
                    break;
                }
            }
            let raw_tag = &html[idx + 1..end.saturating_sub(1)];
            let tag_trimmed = raw_tag.trim();
            let tag_name = tag_trimmed
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let is_closing = tag_trimmed.starts_with('/');

            if let Some(skip_name) = skip_tag_depth {
                if is_closing && tag_name == skip_name {
                    skip_tag_depth = None;
                }
                continue;
            }

            if !is_closing && matches!(tag_name.as_str(), "script" | "style" | "head" | "noscript") {
                if !tag_trimmed.ends_with('/') {
                    skip_tag_depth = Some(match tag_name.as_str() {
                        "script" => "script",
                        "style" => "style",
                        "head" => "head",
                        _ => "noscript",
                    });
                }
                continue;
            }

            if matches!(
                tag_name.as_str(),
                "p" | "br" | "div" | "tr" | "li" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "blockquote"
            ) {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                if tag_name == "li" && !is_closing {
                    out.push_str("- ");
                }
            }
            continue;
        }

        if skip_tag_depth.is_some() {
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
                out.push_str(&decode_html_entity(&entity));
                continue;
            }
        }

        if is_zero_width_filler(ch) {
            continue;
        }

        out.push(ch);
    }

    normalize_whitespace(&out)
}

fn is_zero_width_filler(ch: char) -> bool {
    matches!(
        ch,
        '\u{034f}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{00ad}'
    )
}

pub fn normalize_whitespace(text: &str) -> String {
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

pub fn normalize_subject_for_thread(subject: &str) -> String {
    let mut s = subject.trim();
    loop {
        let lower = s.to_ascii_lowercase();
        if let Some(pos) = lower
            .strip_prefix("re:")
            .or_else(|| lower.strip_prefix("fwd:"))
            .or_else(|| lower.strip_prefix("fw:"))
        {
            let offset = lower.len() - pos.len();
            s = s[offset..].trim_start();
        } else {
            break;
        }
    }
    s.to_ascii_lowercase()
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
    fn normalizes_reply_subject_chain() {
        assert_eq!(
            normalize_subject_for_thread("Re: Fwd: Re: Q4 Pricing Proposal"),
            "q4 pricing proposal"
        );
    }
}
