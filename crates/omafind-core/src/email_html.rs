//! Structure-preserving HTML-to-Markdown-lite sanitization, smart MIME selection,
//! raw-HTML detection, link footnote extraction, and subject normalization for indexed emails.

use crate::redact::is_zero_width_filler;

pub const MAX_BODY_CHARS: usize = 16_000;
const MAX_FOOTNOTE_LINKS: usize = 12;

fn decode_html_entity(entity: &str) -> String {
    match entity {
        "amp" => "&".into(),
        "lt" => "<".into(),
        "gt" => ">".into(),
        "quot" => "\"".into(),
        "apos" | "#39" => "'".into(),
        "nbsp" => " ".into(),
        "mdash" => "—".into(),
        "ndash" => "–".into(),
        "rsquo" | "lsquo" => "'".into(),
        "rdquo" | "ldquo" => "\"".into(),
        "hellip" => "…".into(),
        "bull" | "middot" => "·".into(),
        "copy" => "©".into(),
        "reg" => "®".into(),
        "trade" => "™".into(),
        "euro" => "€".into(),
        "pound" => "£".into(),
        "yen" => "¥".into(),
        "rarr" => "→".into(),
        "larr" => "←".into(),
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

fn decode_entities_inline(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.char_indices().peekable();
    while let Some((_, ch)) = chars.next() {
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
        out.push(ch);
    }
    out
}

/// Returns `true` when `raw` looks like an HTML email document rather than human plain text
/// (e.g., an HTML-only email misrouted as plain text, or an ESP sending HTML inside `text/plain`).
pub fn looks_like_raw_html(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    if trimmed.len() < 24 || !trimmed.contains('<') || !trimmed.contains('>') {
        return false;
    }
    // Inspect at most the first 2,048 bytes on a clean UTF-8 boundary for O(1) cost.
    let head_end = trimmed
        .char_indices()
        .nth(2048)
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    let head = trimmed[..head_end].to_ascii_lowercase();
    if head.starts_with("<!doctype html")
        || head.starts_with("<html")
        || head.starts_with("<!--")
        || head.starts_with("<head")
        || head.starts_with("<style")
        || head.starts_with("<meta ")
        || head.starts_with("<table")
        || head.starts_with("<div ")
        || head.starts_with("<center")
    {
        return true;
    }
    // Structural tag density check (avoids false positives on `<user@domain.com>` or a lone code snippet).
    const MARKERS: [&str; 12] = [
        "<!doctype html",
        "<html",
        "<head>",
        "<style",
        "</style>",
        "<body",
        "<table",
        "</table>",
        "<div ",
        "</div>",
        "<td ",
        "</p>",
    ];
    let mut hits = 0usize;
    for m in MARKERS {
        if head.contains(m) {
            hits += 1;
            if hits >= 3 {
                return true;
            }
        }
    }
    false
}

/// Extracts an HTML attribute value (case-insensitive name, single/double/unquoted).
fn extract_html_attr(raw_tag: &str, attr_name: &str) -> Option<String> {
    let lower = raw_tag.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&needle) {
        let pos = search_from + rel;
        let prev_ok = pos == 0
            || raw_tag.as_bytes()[pos - 1].is_ascii_whitespace()
            || raw_tag.as_bytes()[pos - 1] == b'/';
        if !prev_ok {
            search_from = pos + needle.len();
            continue;
        }
        let val_start = pos + needle.len();
        let rest = raw_tag[val_start..].trim_start();
        if let Some(after_q) = rest.strip_prefix('"') {
            let end = after_q.find('"')?;
            return Some(decode_entities_inline(&after_q[..end]).trim().to_string());
        }
        if let Some(after_q) = rest.strip_prefix('\'') {
            let end = after_q.find('\'')?;
            return Some(decode_entities_inline(&after_q[..end]).trim().to_string());
        }
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(rest.len());
        return Some(decode_entities_inline(&rest[..end]).trim().to_string());
    }
    None
}

/// Returns true if an HTML opening tag carries hidden-preheader CSS (`display:none`,
/// `visibility:hidden`, `max-height:0`, `mso-hide:all`, `font-size:0`, `opacity:0`).
fn is_hidden_preheader_tag(raw_tag: &str) -> bool {
    let Some(style) = extract_html_attr(raw_tag, "style") else {
        return false;
    };
    let compact: String = style
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect::<String>()
        .replace("!important", "");
    compact.contains("display:none")
        || compact.contains("visibility:hidden")
        || compact.contains("mso-hide:all")
        || compact.contains("max-height:0px")
        || compact.contains("max-height:0;")
        || compact.ends_with("max-height:0")
        || compact.contains("font-size:0px")
        || compact.contains("font-size:0;")
        || compact.contains("opacity:0;")
        || compact.ends_with("opacity:0")
}

/// Strips noisy tracking query parameters (`utm_*`, `fbclid`, `gclid`, `mc_*`, etc.) from a URL.
pub fn clean_tracking_url(url: &str) -> Option<String> {
    let trimmed = url.trim().trim_matches(|c| matches!(c, '<' | '>' | '"' | '\''));
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return None;
    }
    let (base, rest) = match trimmed.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (trimmed, None),
    };
    let Some(query_and_frag) = rest else {
        return Some(base.to_string());
    };
    let (query, frag) = match query_and_frag.split_once('#') {
        Some((q, f)) => (q, Some(f)),
        None => (query_and_frag, None),
    };
    let kept: Vec<&str> = query
        .split('&')
        .filter(|pair| {
            let key = pair
                .split_once('=')
                .map(|(k, _)| k)
                .unwrap_or(pair)
                .to_ascii_lowercase();
            !(key.is_empty()
                || key.starts_with("utm_")
                || key.starts_with("mc_")
                || matches!(
                    key.as_str(),
                    "fbclid"
                        | "gclid"
                        | "dclid"
                        | "msclkid"
                        | "igshid"
                        | "trk"
                        | "trkemail"
                        | "lipi"
                        | "midtoken"
                        | "midsig"
                        | "otp"
                        | "ref_src"
                        | "s_cid"
                        | "vero_id"
                        | "vero_conv"
                        | "_hsenc"
                        | "_hsmi"
                        | "mkt_tok"
                ))
        })
        .collect();
    let mut out = base.to_string();
    if !kept.is_empty() {
        out.push('?');
        out.push_str(&kept.join("&"));
    }
    if let Some(f) = frag {
        if !f.is_empty() {
            out.push('#');
            out.push_str(f);
        }
    }
    Some(out)
}

fn is_utility_noise_link_label(label: &str) -> bool {
    let l = label.trim().to_ascii_lowercase();
    l.is_empty()
        || l.len() <= 1
        || l.starts_with("http://")
        || l.starts_with("https://")
        || matches!(
            l.as_str(),
            "unsubscribe"
                | "opt out"
                | "manage preferences"
                | "email preferences"
                | "update preferences"
                | "view in browser"
                | "view online"
                | "view as a web page"
                | "privacy policy"
                | "terms of service"
                | "terms"
                | "privacy"
                | "help center"
                | "facebook"
                | "twitter"
                | "x"
                | "instagram"
                | "linkedin"
                | "youtube"
        )
}

fn register_footnote(links: &mut Vec<String>, raw_url: &str) -> Option<usize> {
    let clean = clean_tracking_url(raw_url)?;
    // Skip pure ESP open-tracking pixels or tiny blank targets.
    let low = clean.to_ascii_lowercase();
    if low.contains("/open?")
        || low.contains("/pixel")
        || low.contains("unsubscribe")
        || low.ends_with(".gif")
        || low.ends_with(".png")
        || low.ends_with(".jpg")
    {
        return None;
    }
    if let Some(idx) = links.iter().position(|u| u == &clean) {
        return Some(idx + 1);
    }
    if links.len() >= MAX_FOOTNOTE_LINKS {
        return None;
    }
    links.push(clean);
    Some(links.len())
}

/// Converts HTML email bodies into structured Markdown-lite text:
/// - Drops `<script>`, `<style>`, `<noscript>`, `<head>`, comments, and hidden preheader/mobile blocks
///   using tag-matched depth tracking (immune to unclosed `<p>`/`<span>` tags inside `display:none`)
/// - Formats compact 2–5 column data tables as pipe-delimited rows while unwrapping 1-col layout tables
/// - Extracts `<a href>` targets into numbered `[1]` footnotes so raw tracking URLs never pollute prose
/// - Preserves headings, paragraph spacing, bullet lists, blockquotes, horizontal rules, and UTF-8 safety in O(N) time.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(MAX_BODY_CHARS));
    let mut out_chars = 0usize;
    let mut chars = html.char_indices().peekable();
    let mut skip_tag_depth: Option<&'static str> = None;
    let mut in_head = false;
    // Tag-matched hidden container tracking `(root_tag_name, nesting_depth)` so unclosed `<p>`
    // or `<span>` tags inside `<div style="display:none">` never swallow subsequent body prose.
    let mut hidden_root: Option<(String, usize)> = None;

    // Active anchor capture (`<a href="...">visible text</a>`).
    let mut active_href: Option<String> = None;
    let mut active_anchor_text = String::new();
    let mut footnotes: Vec<String> = Vec::new();

    // Active compact table-row capture (`<tr><td>...</td><td>...</td></tr>`).
    let mut in_tr = false;
    let mut in_cell = false;
    let mut tr_cells: Vec<String> = Vec::new();
    let mut current_cell = String::new();
    let mut nested_table_in_tr: usize = 0;

    let push_text = |dest: &mut String,
                     dest_chars: &mut usize,
                     in_cell: bool,
                     current_cell: &mut String,
                     active_href: &Option<String>,
                     active_anchor_text: &mut String,
                     s: &str| {
        if active_href.is_some() {
            if active_anchor_text.len() < 4_096 {
                active_anchor_text.push_str(s);
            }
            return;
        }
        if in_cell {
            if current_cell.len() < 8_192 {
                current_cell.push_str(s);
            }
            return;
        }
        for c in s.chars() {
            if *dest_chars >= MAX_BODY_CHARS {
                break;
            }
            dest.push(c);
            *dest_chars += 1;
        }
    };

    let flush_row = |dest: &mut String, dest_chars: &mut usize, cells: &mut Vec<String>| {
        let non_empty: Vec<String> = cells
            .drain(..)
            .map(|c| c.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|c| !c.is_empty())
            .collect();
        if non_empty.is_empty() {
            return;
        }
        if !dest.ends_with('\n') && !dest.is_empty() {
            dest.push('\n');
            *dest_chars += 1;
        }
        let is_compact_data_row = non_empty.len() >= 2
            && non_empty.len() <= 5
            && non_empty.iter().all(|c| c.chars().count() <= 72);
        let line = if is_compact_data_row {
            format!("| {} |", non_empty.join(" | "))
        } else {
            non_empty.join("\n")
        };
        for c in line.chars() {
            if *dest_chars >= MAX_BODY_CHARS {
                break;
            }
            dest.push(c);
            *dest_chars += 1;
        }
        if !dest.ends_with('\n') && *dest_chars < MAX_BODY_CHARS {
            dest.push('\n');
            *dest_chars += 1;
        }
    };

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
                // Unclosed trailing `<...` at EOF — safe without panicking on multi-byte UTF-8.
                continue;
            }
            let raw_tag = &html[idx + 1..inner_end];
            let tag_trimmed = raw_tag.trim();
            let is_closing = tag_trimmed.starts_with('/');
            let is_self_closing = tag_trimmed.ends_with('/');
            let tag_name = tag_trimmed
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            if tag_name == "head" {
                in_head = !is_closing && !is_self_closing;
                continue;
            }

            if !is_closing && matches!(tag_name.as_str(), "script" | "style" | "noscript") {
                if !is_self_closing {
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

            // Tag-matched hidden block skipping (`display:none`, `max-height:0`, etc.).
            if let Some((ref root_tag, ref mut depth)) = hidden_root {
                if is_closing {
                    if tag_name == *root_tag {
                        *depth = depth.saturating_sub(1);
                        if *depth == 0 {
                            hidden_root = None;
                        }
                    } else if tag_name == "body"
                        || (matches!(
                            root_tag.as_str(),
                            "p" | "span" | "a" | "font" | "b" | "i" | "em" | "strong"
                        ) && matches!(tag_name.as_str(), "div" | "td" | "tr" | "table"))
                    {
                        hidden_root = None;
                    }
                } else if !is_self_closing && tag_name == *root_tag {
                    *depth += 1;
                }
                continue;
            } else if !is_closing
                && !is_self_closing
                && !matches!(
                    tag_name.as_str(),
                    "br" | "hr" | "img" | "meta" | "link" | "input" | "col" | "area" | "wbr"
                )
                && is_hidden_preheader_tag(raw_tag)
            {
                hidden_root = Some((tag_name, 1));
                continue;
            }

            // Anchor `<a href="...">` handling.
            if tag_name == "a" {
                if !is_closing && !is_self_closing {
                    if let Some(href) = extract_html_attr(raw_tag, "href") {
                        active_href = Some(href);
                        active_anchor_text.clear();
                    }
                } else if is_closing {
                    if let Some(href) = active_href.take() {
                        let label = active_anchor_text
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ");
                        active_anchor_text.clear();
                        if !label.is_empty() {
                            let rendered = if !is_utility_noise_link_label(&label) {
                                if let Some(n) = register_footnote(&mut footnotes, &href) {
                                    format!("{label} [{n}]")
                                } else {
                                    label
                                }
                            } else {
                                label
                            };
                            push_text(
                                &mut out,
                                &mut out_chars,
                                in_cell,
                                &mut current_cell,
                                &None,
                                &mut active_anchor_text,
                                &rendered,
                            );
                        }
                    }
                }
                continue;
            }

            // Table / row / cell structure handling (unwrap nested layout tables cleanly).
            match tag_name.as_str() {
                "table" => {
                    if !is_closing && !is_self_closing {
                        if in_tr {
                            // Nested layout table inside a `<td>` — flush outer buffered cell text
                            // directly so we don't jam nested layout content into one pipe row.
                            // Flush any unclosed `<a>` label at EOF so trailing link prose is never dropped.
    if active_href.is_some() && !active_anchor_text.trim().is_empty() {
        let label = active_anchor_text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        active_anchor_text.clear();
        active_href = None;
        push_text(
            &mut out,
            &mut out_chars,
            in_cell,
            &mut current_cell,
            &active_href,
            &mut active_anchor_text,
            &label,
        );
    }

    if in_cell && !current_cell.trim().is_empty() {
                                tr_cells.push(std::mem::take(&mut current_cell));
                            }
                            flush_row(&mut out, &mut out_chars, &mut tr_cells);
                            in_cell = false;
                            in_tr = false;
                            nested_table_in_tr += 1;
                        }
                    } else if is_closing {
                        nested_table_in_tr = nested_table_in_tr.saturating_sub(1);
                    }
                    continue;
                }
                "tr" => {
                    if !is_closing && !is_self_closing {
                        if in_tr {
                            // Flush any unclosed `<a>` label at EOF so trailing link prose is never dropped.
    if active_href.is_some() && !active_anchor_text.trim().is_empty() {
        let label = active_anchor_text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        active_anchor_text.clear();
        active_href = None;
        push_text(
            &mut out,
            &mut out_chars,
            in_cell,
            &mut current_cell,
            &active_href,
            &mut active_anchor_text,
            &label,
        );
    }

    if in_cell && !current_cell.trim().is_empty() {
                                tr_cells.push(std::mem::take(&mut current_cell));
                            }
                            flush_row(&mut out, &mut out_chars, &mut tr_cells);
                        }
                        in_tr = true;
                        in_cell = false;
                        tr_cells.clear();
                        current_cell.clear();
                    } else if is_closing {
                        if in_cell {
                            tr_cells.push(std::mem::take(&mut current_cell));
                            in_cell = false;
                        }
                        flush_row(&mut out, &mut out_chars, &mut tr_cells);
                        in_tr = false;
                    }
                    continue;
                }
                "td" | "th" => {
                    if in_tr {
                        if !is_closing && !is_self_closing {
                            if in_cell {
                                tr_cells.push(std::mem::take(&mut current_cell));
                            }
                            in_cell = true;
                            current_cell.clear();
                        } else if is_closing && in_cell {
                            tr_cells.push(std::mem::take(&mut current_cell));
                            in_cell = false;
                        }
                        continue;
                    }
                }
                "hr" => {
                    if !in_cell && !out.is_empty() {
                        if !out.ends_with('\n') {
                            out.push('\n');
                            out_chars += 1;
                        }
                        out.push_str("\n---\n\n");
                        out_chars += 6;
                    }
                    continue;
                }
                _ => {}
            }

            if matches!(
                tag_name.as_str(),
                "p" | "br" | "div" | "li" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "blockquote"
            ) {
                if in_cell {
                    if !current_cell.is_empty() && !current_cell.ends_with(' ') {
                        current_cell.push(' ');
                    }
                } else if active_href.is_some() {
                    if !active_anchor_text.is_empty() && !active_anchor_text.ends_with(' ') {
                        active_anchor_text.push(' ');
                    }
                } else {
                    let is_paragraph_block = matches!(
                        tag_name.as_str(),
                        "p" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "blockquote"
                    );
                    if !out.is_empty() {
                        if is_paragraph_block {
                            if !out.ends_with("\n\n") {
                                if !out.ends_with('\n') {
                                    out.push_str("\n\n");
                                    out_chars += 2;
                                } else {
                                    out.push('\n');
                                    out_chars += 1;
                                }
                            }
                        } else if !out.ends_with('\n') {
                            out.push('\n');
                            out_chars += 1;
                        }
                    }
                    if !is_closing {
                        match tag_name.as_str() {
                            "li" => {
                                out.push_str("- ");
                                out_chars += 2;
                            }
                            "h1" | "h2" => {
                                out.push_str("## ");
                                out_chars += 3;
                            }
                            "h3" => {
                                out.push_str("### ");
                                out_chars += 4;
                            }
                            "blockquote" => {
                                out.push_str("> ");
                                out_chars += 2;
                            }
                            _ => {}
                        }
                    }
                }
            }
            continue;
        }

        if skip_tag_depth.is_some() || in_head || hidden_root.is_some() {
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
                let filtered: String = decoded
                    .chars()
                    .filter(|&dc| dc != '\0' && !is_zero_width_filler(dc))
                    .collect();
                push_text(
                    &mut out,
                    &mut out_chars,
                    in_cell,
                    &mut current_cell,
                    &active_href,
                    &mut active_anchor_text,
                    &filtered,
                );
                continue;
            }
        }

        if ch == '\0' || is_zero_width_filler(ch) {
            continue;
        }

        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        push_text(
            &mut out,
            &mut out_chars,
            in_cell,
            &mut current_cell,
            &active_href,
            &mut active_anchor_text,
            s,
        );
    }

    // Flush any unclosed `<a>` label at EOF so trailing link prose is never dropped.
    if active_href.is_some() && !active_anchor_text.trim().is_empty() {
        let label = active_anchor_text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        active_anchor_text.clear();
        active_href = None;
        push_text(
            &mut out,
            &mut out_chars,
            in_cell,
            &mut current_cell,
            &active_href,
            &mut active_anchor_text,
            &label,
        );
    }

    if in_cell && !current_cell.trim().is_empty() {
        tr_cells.push(current_cell);
    }
    if !tr_cells.is_empty() {
        flush_row(&mut out, &mut out_chars, &mut tr_cells);
    }
    let _ = nested_table_in_tr;

    let mut normalized = normalize_whitespace(&out);
    if !footnotes.is_empty() && normalized.chars().count() + 120 < MAX_BODY_CHARS {
        normalized.push_str("\n\nLinks:\n");
        for (idx, u) in footnotes.iter().enumerate() {
            normalized.push_str(&format!("[{}] {u}\n", idx + 1));
        }
        normalized = normalized.trim_end().to_string();
    }
    normalized
}

/// Cleans long inline raw URLs (`[https://click.esp.com/3s/400-char-blob...]`) in `text/plain`
/// emails by collapsing them into clean `[n]` footnotes while preserving human prose.
pub fn clean_plain_body(raw: &str) -> String {
    if looks_like_raw_html(raw) {
        return html_to_text(raw);
    }
    let mut footnotes: Vec<String> = Vec::new();
    let mut out_lines = Vec::new();
    for line in raw.replace("\r\n", "\n").lines() {
        let trimmed = line.trim_end();
        if trimmed.len() >= 80
            && (trimmed.contains("https://") || trimmed.contains("http://"))
        {
            let mut rewritten = String::with_capacity(trimmed.len());
            let mut rest = trimmed;
            while let Some(pos) = rest.find("https://").or_else(|| rest.find("http://")) {
                let prefix = &rest[..pos];
                let url_tail = &rest[pos..];
                let url_end = url_tail
                    .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\''))
                    .unwrap_or(url_tail.len());
                let raw_url = &url_tail[..url_end];
                let after = &url_tail[url_end..];
                // Only collapse noisy tracking URLs (> 68 chars) into numbered footnotes;
                // keep short human URLs readable inline.
                if raw_url.len() >= 68 {
                    let clean_prefix = prefix.trim_end_matches(['(', '[', '<']);
                    let clean_after = if prefix.ends_with('(') {
                        after.strip_prefix(')').unwrap_or(after)
                    } else if prefix.ends_with('[') {
                        after.strip_prefix(']').unwrap_or(after)
                    } else if prefix.ends_with('<') {
                        after.strip_prefix('>').unwrap_or(after)
                    } else {
                        after
                    };
                    rewritten.push_str(clean_prefix);
                    if let Some(n) = register_footnote(&mut footnotes, raw_url) {
                        if !rewritten.is_empty() && !rewritten.ends_with(' ') {
                            rewritten.push(' ');
                        }
                        rewritten.push_str(&format!("[{n}]"));
                    }
                    rest = clean_after;
                } else {
                    rewritten.push_str(prefix);
                    rewritten.push_str(raw_url);
                    rest = after;
                }
            }
            rewritten.push_str(rest);
            out_lines.push(rewritten);
        } else {
            out_lines.push(trimmed.to_string());
        }
    }
    let mut normalized = normalize_whitespace(&out_lines.join("\n"));
    if !footnotes.is_empty() && normalized.chars().count() + 120 < MAX_BODY_CHARS {
        normalized.push_str("\n\nLinks:\n");
        for (idx, u) in footnotes.iter().enumerate() {
            normalized.push_str(&format!("[{}] {u}\n", idx + 1));
        }
        normalized = normalized.trim_end().to_string();
    }
    normalized
}

fn raw_url_char_ratio(text: &str) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let mut url_chars = 0usize;
    for tok in text.split_whitespace() {
        if tok.contains("https://") || tok.contains("http://") {
            url_chars += tok.len();
        }
    }
    (url_chars as f32) / (text.len().max(1) as f32)
}

/// Smart MIME fidelity selector: picks between `text/plain` and `text/html` instead of blindly
/// preferring broken/URL-polluted `text/plain` stubs or HTML-stuffed `text/plain` parts.
pub fn select_best_mime_body(plain_raw: Option<&str>, html_raw: Option<&str>) -> String {
    let plain_norm = plain_raw.map(str::trim).filter(|s| !s.is_empty());
    let html_norm = html_raw.map(str::trim).filter(|s| !s.is_empty());

    match (plain_norm, html_norm) {
        (None, None) => String::new(),
        (Some(p), None) => clean_plain_body(p),
        (None, Some(h)) => html_to_text(h),
        (Some(p), Some(h)) => {
            if looks_like_raw_html(p) {
                return html_to_text(h);
            }
            let p_low = p.to_ascii_lowercase();
            let plain_is_stub = p.chars().count() < 80
                || p_low.contains("view this email in your browser")
                || p_low.contains("html-compatible email")
                || p_low.contains("does not support html");
            let plain_url_heavy = raw_url_char_ratio(p) > 0.22;
            let html_converted = html_to_text(h);
            let html_has_tables = html_converted
                .lines()
                .any(|l| l.starts_with("| ") && l.ends_with(" |"));
            let html_richer = !html_converted.is_empty()
                && (plain_is_stub || plain_url_heavy || (html_has_tables && !p.contains('|')));
            if html_richer {
                html_converted
            } else {
                clean_plain_body(p)
            }
        }
    }
}

/// Validated, HTML-free email body boundary guaranteed not to contain raw HTML/CSS markup.
/// Enforces at ingest time that third-party MIME parsers (e.g. `mail-parser` returning HTML parts
/// from `text_contents()`) can never silently store raw HTML into SQLite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedEmailBody(String);

impl SanitizedEmailBody {
    pub fn from_mime(plain_raw: Option<&str>, html_raw: Option<&str>) -> Self {
        let mut text = select_best_mime_body(plain_raw, html_raw);
        if looks_like_raw_html(&text) {
            text = html_to_text(&text);
        }
        debug_assert!(
            !looks_like_raw_html(&text),
            "SanitizedEmailBody invariant violated: raw HTML remained after sanitization"
        );
        Self(text)
    }

    pub fn into_string(self) -> String {
        self.0
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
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
    let core = crate::db::normalize_email_subject_core(subject);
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
        let html = "<html><head><style>body{color:red}</style></head><body>\
            <p>Hello&nbsp;<b>World</b> &amp; friends!</p>\
            <script>alert('xss')</script>\
            <div>Line&#32;2 &#x2014; ok</div></body></html>";
        let txt = html_to_text(html);
        assert!(txt.contains("Hello World & friends!"));
        assert!(txt.contains("Line 2 — ok"));
        assert!(!txt.contains("alert"));
        assert!(!txt.contains("color:red"));
    }

    #[test]
    fn handles_unclosed_tag_with_multibyte_utf8_at_eof() {
        let html = "<p>Café — résumé</p><broken éàü";
        let txt = html_to_text(html);
        assert!(txt.contains("Café — résumé"));
    }

    #[test]
    fn handles_utf8_close_tag_in_head_and_implicit_body() {
        let html = "<head><title>Meta</title></aaaé><p>Implicit body text</p>";
        let txt = html_to_text(html);
        assert_eq!(txt, "Implicit body text");
    }

    #[test]
    fn unclosed_p_inside_hidden_mobile_header_does_not_swallow_newsletter_body() {
        // Mirrors The Ken's real Listmonk HTML structure: unclosed `<p>` tags inside a
        // `display:none` mobile header followed by visible newsletter prose.
        let html = r#"<!DOCTYPE html>
<head><style type="text/css">#email-template{margin:auto;}</style></head>
<body>
<div class="for_preview" style="display: none !important">Hidden preview text</div>
<div class="mobile-only" style="padding-bottom: 30px;display:none;">
  <table><tr><td><p>Mobile Date<div></div><p>Mobile Link</td></tr></table>
</div>
<p>Good Morning Debdeep,</p>
<p>Kalyan Krishnamurthy spent more than 11 years at Flipkart.</p>
<p><a href="https://the-ken.com/story/walmart-flipkart/?utm_source=daily">Read the full story</a></p>
</body>"#;
        let txt = html_to_text(html);
        assert!(!txt.contains("#email-template"), "CSS leaked: {txt}");
        assert!(!txt.contains("Hidden preview text"), "preheader leaked: {txt}");
        assert!(!txt.contains("Mobile Date"), "hidden mobile header leaked: {txt}");
        assert!(txt.contains("Good Morning Debdeep,\n\nKalyan Krishnamurthy"), "paragraph spacing missing: {txt}");
        assert!(txt.contains("Read the full story [1]"), "footnote missing: {txt}");
        assert!(txt.contains("[1] https://the-ken.com/story/walmart-flipkart/"));
    }

    #[test]
    fn detects_raw_html_and_sanitizes_even_when_passed_as_plain() {
        let raw_html = "<!DOCTYPE html><head><style>p{color:#333}</style></head><body><p>Actual newsletter story.</p></body>";
        assert!(looks_like_raw_html(raw_html));
        assert!(!looks_like_raw_html("Hi Debdeep, please reach out to <alice@example.com> tomorrow."));
        let cleaned = select_best_mime_body(Some(raw_html), None);
        assert_eq!(cleaned, "Actual newsletter story.");
    }

    #[test]
    fn strips_hidden_preheader_formats_tables_and_footnotes_links() {
        let html = r#"
            <div style="display: none; max-height: 0px;">Hidden inbox preheader noise</div>
            <h2>Policy Payment</h2>
            <table>
              <tr><td>Proposal No</td><td>23112094812</td></tr>
              <tr><td>Amount Due</td><td>₹18,450.00</td></tr>
            </table>
            <p>Please <a href="https://hdfcergo.com/pay?id=99&utm_source=email&fbclid=xyz">Complete Payment</a> today.</p>
        "#;
        let txt = html_to_text(html);
        assert!(!txt.contains("Hidden inbox preheader"));
        assert!(txt.contains("## Policy Payment"));
        assert!(txt.contains("| Proposal No | 23112094812 |"));
        assert!(txt.contains("| Amount Due | ₹18,450.00 |"));
        assert!(txt.contains("Complete Payment [1]"));
        assert!(txt.contains("[1] https://hdfcergo.com/pay?id=99"));
        assert!(!txt.contains("utm_source"));
    }

    #[test]
    fn smart_mime_prefers_structured_html_over_url_polluted_plain_stub() {
        let plain = "View this email in your browser https://track.example.com/click/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let html = "<table><tr><td>Order</td><td>#8821</td></tr><tr><td>Total</td><td>$49.00</td></tr></table>";
        let chosen = select_best_mime_body(Some(plain), Some(html));
        assert!(chosen.contains("| Order | #8821 |"));
        assert!(chosen.contains("| Total | $49.00 |"));
    }

    #[test]
    fn normalizes_reply_subject_chain() {
        assert_eq!(
            normalize_subject_for_thread("Re: Fwd: Re: Q4 Planning"),
            "q4 planning"
        );
    }

    #[test]
    fn prop_html_sanitizer_never_leaks_markup_or_panics_across_250_fuzz_cases() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn pick<'a, T>(&mut self, s: &'a [T]) -> &'a T {
                &s[(self.next_u64() as usize) % s.len()]
            }
        }

        let hidden_styles = [
            "display: none !important",
            "display:none;max-height:0px",
            "visibility: hidden; opacity: 0",
            "mso-hide:all;font-size:0;",
        ];
        let inner_garbage = [
            "<p>Unclosed paragraph inside hidden mobile header",
            "<table><tr><td><p>Unclosed A<div></div><p>Unclosed B</td></tr></table>",
            "<span>Hidden span without close",
            "<!-- comment <div style='display:none'> -->",
        ];
        let utf8_tails = ["", "<broken éàü", "<!-- unclosed comment — ₹", "<a href='https://x.com'>é"];

        let mut rng = Rng(0x55aa_1337_dead_beef);
        for trial in 0..250usize {
            let hstyle = *rng.pick(&hidden_styles);
            let inner = *rng.pick(&inner_garbage);
            let tail = *rng.pick(&utf8_tails);
            let marker = format!("Editorial story body number {trial} — ₹18,450");
            let html = format!(
                "<!DOCTYPE html><head><style type=\"text/css\">#tmpl_{trial}{{color:#321F1F;font-family:Georgia;}}</style></head>\
                 <body>\
                 <div class=\"preheader\" style=\"{hstyle}\">SECRET_HIDDEN_{trial}{inner}</div>\
                 <script>var leak_{trial} = 1;</script>\
                 <p>{marker}</p>\
                 <p><a href=\"https://example.org/story/{trial}?utm_source=nl&fbclid=abc\">Read Story {trial}</a></p>\
                 {tail}</body>"
            );

            // Both HTML-only and mislabeled HTML-inside-text/plain must satisfy SanitizedEmailBody invariants.
            let body_from_html = SanitizedEmailBody::from_mime(None, Some(&html));
            let body_from_mislabeled_plain = SanitizedEmailBody::from_mime(Some(&html), None);

            for (kind, body) in [
                ("html_only", body_from_html.as_str()),
                ("html_in_plain", body_from_mislabeled_plain.as_str()),
            ] {
                assert!(
                    !looks_like_raw_html(body),
                    "trial {trial} ({kind}): raw HTML survived: {body}"
                );
                assert!(
                    !body.contains(&format!("#tmpl_{trial}")),
                    "trial {trial} ({kind}): CSS leaked: {body}"
                );
                assert!(
                    !body.contains(&format!("leak_{trial}")),
                    "trial {trial} ({kind}): script leaked: {body}"
                );
                assert!(
                    !body.contains(&format!("SECRET_HIDDEN_{trial}")),
                    "trial {trial} ({kind}): hidden block leaked: {body}"
                );
                assert!(
                    body.contains(&marker),
                    "trial {trial} ({kind}): visible prose lost (hidden depth wedged?): {body}"
                );
                assert!(
                    body.contains(&format!("Read Story {trial} [1]")),
                    "trial {trial} ({kind}): clean link footnote missing: {body}"
                );
                assert!(
                    !body.contains("utm_source"),
                    "trial {trial} ({kind}): tracking query leaked: {body}"
                );
            }
        }
    }
}
