//! Query-intent signals shared by every search entry point (live recall, agent tools, IPC).

fn words(lower: &str) -> Vec<&str> {
    lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect()
}

/// True when the user asks for the *newest* matching item ("latest", "most recent", "newest",
/// "last email", "current cycle"). Word-boundary matching only, so "elastic" or "lastly"
/// never trigger it. This is the single definition used for temporal ranking everywhere.
pub fn wants_newest(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let w = words(&lower);
    let has = |t: &str| w.contains(&t);
    if has("latest") || has("newest") || has("recent") || has("recently") || has("current") {
        return true;
    }
    // "last" only as a temporal modifier ("last email", "the last cycle"), not "at last" /
    // "last name".
    has("last")
        && !w.windows(2).any(|p| (p[0] == "at" && p[1] == "last") || (p[0] == "last" && p[1].starts_with("name")))
}

#[cfg(test)]
mod tests {
    use super::wants_newest;

    #[test]
    fn temporal_cues_use_word_boundaries() {
        assert!(wants_newest("what was the latest cycle number for biologic infusions for jordan taylor?"));
        assert!(wants_newest("most recent email from clinic support"));
        assert!(wants_newest("when was the last infusion"));
        assert!(wants_newest("current cycle"));
        assert!(!wants_newest("elasticsearch tuning notes"));
        assert!(!wants_newest("lastly, the therapy form"));
        assert!(!wants_newest("finally at last"));
        assert!(!wants_newest("biologic cycle 14 details"));
    }
}
