//! Email body structure for search indexing.
//!
//! Reply chains repeat every earlier message as quoted history. Indexing that history at full
//! weight lets long old threads dominate BM25 for any topic they ever touched, and makes the
//! newest *quoting* message look like the best match for facts stated months earlier. This module
//! splits a body into the text the sender actually **authored** and the **quoted** history, so
//! the index can weight them differently, and normalises tokens so glued numbers stay findable.
//!
//! Display and thread reading always keep the original body; these derived fields are for
//! indexing and snippet selection only.

/// Authored vs quoted parts of an email body.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SplitBody {
    pub authored: String,
    pub quoted: String,
}

fn is_separator_line(t: &str) -> bool {
    let t = t.trim();
    (t.len() >= 8 && t.chars().all(|c| c == '_'))
        || t.eq_ignore_ascii_case("-----original message-----")
        || t.eq_ignore_ascii_case("----- original message -----")
        || (t.starts_with("_____") && t.contains("From:"))
}

/// `On <date>, <someone> wrote:` — possibly wrapped over two lines, possibly `>`-prefixed.
fn is_attribution(line: &str, next: Option<&str>) -> bool {
    let l = line.trim().trim_start_matches('>').trim();
    let starts = l.starts_with("On ") || l.starts_with("on ");
    if !starts {
        return false;
    }
    if l.ends_with("wrote:") {
        return true;
    }
    next.map(|n| n.trim().trim_start_matches('>').trim())
        .is_some_and(|n| n.ends_with("wrote:") && n.len() < 160 && l.len() < 200)
}

/// Outlook / Exchange style header block: `From:` followed shortly by `Sent:`/`Date:` and
/// `To:`/`Subject:` lines (or the same fields flattened onto one line by HTML sanitising).
fn is_header_block(lines: &[&str], i: usize) -> bool {
    let first = lines[i].trim().trim_start_matches('>').trim();
    if !first.starts_with("From:") {
        return false;
    }
    let inline = first.contains("Sent:") || first.contains("Date:");
    if inline && (first.contains("Subject:") || first.contains("To:")) {
        return true;
    }
    let window: Vec<&str> = lines
        .iter()
        .skip(i + 1)
        .take(5)
        .map(|l| l.trim().trim_start_matches('>').trim())
        .collect();
    let has_date = window.iter().any(|l| l.starts_with("Sent:") || l.starts_with("Date:"));
    let has_dest = window.iter().any(|l| l.starts_with("To:") || l.starts_with("Subject:"));
    has_date && has_dest
}

/// Splits an email body into authored text and quoted history.
///
/// Everything from the first history boundary (attribution line, separator, or header block)
/// onward is quoted; `>`-prefixed lines before it are quoted too (inline quoting). If nothing
/// authored remains (pure forward / empty reply), the whole body is treated as authored so no
/// content is ever lost from the primary index.
pub fn split_email_body(body: &str) -> SplitBody {
    let normalized = body.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.lines().collect();
    let boundary = (0..lines.len()).find(|&i| {
        is_separator_line(lines[i])
            || is_attribution(lines[i], lines.get(i + 1).copied())
            || is_header_block(&lines, i)
    });
    let head_end = boundary.unwrap_or(lines.len());
    let mut authored: Vec<&str> = Vec::new();
    let mut quoted: Vec<&str> = Vec::new();
    for l in &lines[..head_end] {
        if l.trim_start().starts_with('>') {
            quoted.push(l);
        } else {
            authored.push(l);
        }
    }
    quoted.extend_from_slice(&lines[head_end..]);
    let authored = authored.join("\n").trim().to_string();
    let quoted = quoted.join("\n").trim().to_string();
    if authored.is_empty() {
        return SplitBody {
            authored: normalized.trim().to_string(),
            quoted: String::new(),
        };
    }
    SplitBody { authored, quoted }
}

/// Splits a token at letter↔digit boundaries (`15has` → `15 has`, `Cycle16` → `Cycle 16`).
fn split_alnum_boundaries(tok: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_digit: Option<bool> = None;
    for c in tok.chars() {
        let d = c.is_ascii_digit();
        if cur_digit.is_some_and(|p| p != d) {
            parts.push(std::mem::take(&mut cur));
        }
        cur.push(c);
        cur_digit = Some(d);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    (parts.len() > 1).then(|| parts.join(" "))
}

/// Returns `text` plus an alias line containing the split forms of mixed letter/digit tokens,
/// so `Number 15has` is findable as `15` while `SPS1861314` still matches as one exact token.
/// Intended for FTS input only (never displayed).
pub fn searchable_text(text: &str) -> String {
    let mut aliases: Vec<String> = Vec::new();
    for tok in text.split(|c: char| !c.is_alphanumeric()) {
        if tok.len() < 3 || tok.len() > 32 {
            continue;
        }
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let has_alpha = tok.chars().any(char::is_alphabetic);
        if !(has_digit && has_alpha) {
            continue;
        }
        if let Some(split) = split_alnum_boundaries(tok) {
            if !aliases.contains(&split) {
                aliases.push(split);
            }
        }
        if aliases.len() >= 256 {
            break;
        }
    }
    if aliases.is_empty() {
        text.to_string()
    } else {
        format!("{text}\n{}", aliases.join(" "))
    }
}

/// Derived FTS fields `(search_body, search_quoted)` for a stored message.
pub fn derive_search_fields(connector: &str, body: &str) -> (String, String) {
    if connector == "email" {
        let split = split_email_body(body);
        (searchable_text(&split.authored), searchable_text(&split.quoted))
    } else {
        (searchable_text(body), String::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_reply_quotes_are_history() {
        let body = "Please find attached the new prescription:\n\n> On 19 Jun 2026, at 16:44, support@clinic.example wrote:\n> \n> Dear Sir/Ma'am,\n> Biologic infusion cycle details";
        let s = split_email_body(body);
        assert_eq!(s.authored, "Please find attached the new prescription:");
        assert!(s.quoted.contains("Biologic infusion cycle details"));
    }

    #[test]
    fn gmail_two_line_attribution() {
        let body = "Thanks, noted.\n\nOn Tue, 4 Aug 2026 at 13:25, Clinic Support <support@clinic.example>\nwrote:\nOld text about Biologic therapy";
        let s = split_email_body(body);
        assert_eq!(s.authored, "Thanks, noted.");
        assert!(s.quoted.starts_with("On Tue"));
    }

    #[test]
    fn outlook_separator_and_header_block() {
        let body = "Dear Sir/Madam,\n\nWe would like to kindly remind you that the Infusion Confirmation Form Cycle Number 15has not yet been shared.\n\nThanks and Regards,\nPriya\n\n________________________________\nFrom: Alex Rivera <alex.rivera@example.com>\nSent: Monday, 4 May 2026 12:33\nTo: Clinic Support\nSubject: Re: ORD-90421 Biologic Therapy Order Details\n\nOlder Biologic cycle text";
        let s = split_email_body(body);
        assert!(s.authored.contains("Cycle Number 15has"));
        assert!(!s.authored.contains("Older Biologic"));
        assert!(s.quoted.contains("Older Biologic cycle text"));

        let flattened = "Short reply\nFrom: X <x@y.com> Sent: Monday To: Z Subject: Re: old\nold body";
        let s2 = split_email_body(flattened);
        assert_eq!(s2.authored, "Short reply");
    }

    #[test]
    fn pure_quote_keeps_content_authored() {
        let body = "> only quoted\n> lines";
        let s = split_email_body(body);
        assert_eq!(s.authored, body);
        assert!(s.quoted.is_empty());
    }

    #[test]
    fn glued_numbers_get_aliases_without_losing_ids() {
        let t = searchable_text("Form Cycle Number 15has not yet been shared for SPS1861314");
        assert!(t.contains("\n"));
        assert!(t.contains("15 has"));
        assert!(t.contains("SPS 1861314"));
        assert!(t.contains("SPS1861314"));
        assert_eq!(searchable_text("plain words only"), "plain words only");
    }
}
