//! LightMem / SimpleMem-inspired deterministic episodic memory extractor.
//!
//! Distills high-signal, dated, provenance-linked facts from personal emails, workspace notes,
//! JSON records, and persisted chat constraints into compact canonical slots without invoking
//! an LLM or risking hallucination. Secrets, OTPs, and auth tokens are never stored.

use crate::agent::PersistedChatThread;
use crate::db::MemoryFactInput;
use crate::redact::redact_secrets;

/// High-signal structured field labels recognized across emails, Markdown notes, and JSON files.
/// Deliberately excludes transient/sensitive fields like OTPs, passwords, or CVVs.
const HIGH_SIGNAL_KEYS: &[(&str, &str)] = &[
    ("patient name", "patient_name"),
    ("patient", "patient_name"),
    ("patient id", "patient_id"),
    ("hospital id", "hospital_id"),
    ("hospital", "hospital"),
    ("lead oncologist", "lead_oncologist"),
    ("oncologist", "lead_oncologist"),
    ("primary diagnosis", "diagnosis"),
    ("diagnosis", "diagnosis"),
    ("cycle number", "latest_cycle"),
    ("delivery date", "delivery_date"),
    ("distributor name", "distributor"),
    ("account manager", "account_manager"),
    ("account_manager", "account_manager"),
    ("contact", "account_manager"),
    ("sla uptime", "sla_uptime"),
    ("sla_uptime", "sla_uptime"),
    ("sla", "sla_uptime"),
    ("renewal date", "renewal_date"),
    ("renewal_date", "renewal_date"),
    ("renewal", "renewal_date"),
    ("policy no", "policy_number"),
    ("policy number", "policy_number"),
    ("loan a/c no", "loan_account"),
    ("order id", "order_id"),
    ("booking reference", "booking_reference"),
    ("pnr", "pnr"),
    ("tracking number", "tracking_number"),
    ("next date of infusion", "next_infusion_date"),
    ("current phase", "current_phase"),
];

fn clean_val(raw: &str) -> String {
    let stripped = redact_secrets(raw)
        .replace("**", "")
        .replace('`', "")
        .trim()
        .trim_matches(|c: char| matches!(c, ':' | '"' | '\'' | ',' | ';'))
        .trim()
        .to_string();
    // Keep facts compact & single-line for token-lean SLM prompts.
    let single: String = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    let capped: String = single.chars().take(160).collect();
    capped.trim().to_string()
}

fn is_sensitive_key_or_val(key_lower: &str, val_lower: &str) -> bool {
    let blocked = [
        "otp",
        "password",
        "passcode",
        "secret",
        "token",
        "api_key",
        "private key",
        "cvv",
        "pin",
    ];
    blocked
        .iter()
        .any(|b| key_lower.contains(b) || val_lower.contains(b))
}

fn canonical_fact_key(raw_key: &str) -> Option<&'static str> {
    let cleaned = raw_key
        .replace("**", "")
        .replace('*', "")
        .replace('`', "")
        .replace('_', " ")
        .trim()
        .trim_start_matches(['-', '•', '>'])
        .trim()
        .trim_end_matches(':')
        .trim()
        .to_ascii_lowercase();
    for &(needle, canonical) in HIGH_SIGNAL_KEYS {
        if cleaned == needle {
            return Some(canonical);
        }
    }
    None
}

/// Extracts dated, provenance-linked structured facts from a message body + subject.
pub fn extract_facts_from_message(
    subject: &str,
    sender: &str,
    body_text: &str,
    sent_at: i64,
    source_ref: &str,
    sensitivity: &str,
) -> Vec<MemoryFactInput> {
    let mut kv_pairs: Vec<(&'static str, String)> = Vec::new();
    for line in body_text.lines().take(80) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.len() > 240 {
            continue;
        }
        // Handle `Key : Value` or `Key: Value` (including `Patient Name : Jordan Taylor`)
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.to_ascii_lowercase();
            let vl = v.to_ascii_lowercase();
            if is_sensitive_key_or_val(&kl, &vl) {
                continue;
            }
            if let Some(ckey) = canonical_fact_key(k) {
                let val = clean_val(v);
                if val.len() >= 2 && !val.starts_with('[') {
                    // Trim trailing boilerplate clauses like ", please note you shall be..."
                    let concise = val
                        .split(", please note")
                        .next()
                        .unwrap_or(&val)
                        .trim()
                        .to_string();
                    if concise.len() >= 2 && !kv_pairs.iter().any(|(ek, _)| *ek == ckey) {
                        kv_pairs.push((ckey, concise));
                    }
                }
            }
        }
    }
    if kv_pairs.is_empty() {
        return Vec::new();
    }

    // Anchor entity: prefer explicit `patient_name`, otherwise clean subject/sender.
    let entity = kv_pairs
        .iter()
        .find(|(k, _)| *k == "patient_name")
        .map(|(_, v)| v.clone())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            let s = subject.trim();
            if !s.is_empty() {
                s.chars().take(64).collect()
            } else {
                sender.trim().chars().take(64).collect()
            }
        });
    let clean_subject = subject
        .trim()
        .trim_start_matches("Re:")
        .trim_start_matches("RE:")
        .trim_start_matches("Fwd:")
        .trim();

    let mut out = Vec::new();
    for (k, v) in kv_pairs {
        if k == "patient_name" && v.eq_ignore_ascii_case(&entity) {
            continue;
        }
        // Preserve subject topic cue on order/cycle/delivery facts so topic searches
        // (e.g. "biologic cycle") hit the consolidated memory slot directly.
        let enriched_val = if matches!(k, "latest_cycle" | "delivery_date")
            && !clean_subject.is_empty()
            && !v.to_ascii_lowercase().contains(&clean_subject.to_ascii_lowercase())
        {
            let short_subj: String = clean_subject.chars().take(48).collect();
            format!("{v} ({short_subj})")
        } else {
            v
        };
        out.push(MemoryFactInput {
            entity: entity.clone(),
            fact_key: k.to_string(),
            fact_value: enriched_val,
            source_ref: source_ref.to_string(),
            source_date: sent_at,
            sensitivity: sensitivity.to_string(),
        });
    }
    out
}

/// Extracts structured facts from a Markdown, YAML-frontmatter, or JSON workspace document.
pub fn extract_facts_from_document(
    path: &str,
    title: &str,
    source_type: &str,
    content: &str,
    mtime: i64,
    sensitivity: &str,
) -> Vec<MemoryFactInput> {
    let is_json = path.to_ascii_lowercase().ends_with(".json");
    if source_type == "code" && !is_json {
        return Vec::new();
    }
    // JSON vendor/contact arrays (`{"vendors": [{"name": ..., "account_manager": ...}]}`).
    if is_json {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(content) {
            let mut out = Vec::new();
            extract_json_object_facts(&val, title, path, mtime, sensitivity, &mut out);
            return out;
        }
    }

    let mut kv_pairs: Vec<(&'static str, String)> = Vec::new();
    let mut doc_date = mtime;
    for line in content.lines().take(90) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.len() > 260 {
            continue;
        }
        // Handle pipe-delimited summary bullets like `* **Patient:** Jordan Taylor | **Hospital ID:** MRN-004921`
        for segment in trimmed.split('|') {
            if let Some((k, v)) = segment.split_once(':') {
                let kl = k.to_ascii_lowercase();
                let vl = v.to_ascii_lowercase();
                if is_sensitive_key_or_val(&kl, &vl) {
                    continue;
                }
                if kl.trim() == "date" {
                    if let Some(ts) = parse_iso_date_to_unix(v.trim()) {
                        doc_date = ts;
                    }
                    continue;
                }
                if let Some(ckey) = canonical_fact_key(k) {
                    let val = clean_val(v);
                    if val.len() >= 2 && !kv_pairs.iter().any(|(ek, _)| *ek == ckey) {
                        kv_pairs.push((ckey, val));
                    }
                }
            }
        }
    }

    if kv_pairs.is_empty() {
        return Vec::new();
    }

    let entity = kv_pairs
        .iter()
        .find(|(k, _)| *k == "patient_name")
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| title.trim().chars().take(64).collect());

    kv_pairs
        .into_iter()
        .filter(|(k, v)| !(*k == "patient_name" && v.eq_ignore_ascii_case(&entity)))
        .map(|(k, v)| MemoryFactInput {
            entity: entity.clone(),
            fact_key: k.to_string(),
            fact_value: v,
            source_ref: path.to_string(),
            source_date: doc_date,
            sensitivity: sensitivity.to_string(),
        })
        .collect()
}

fn extract_json_object_facts(
    val: &serde_json::Value,
    fallback_entity: &str,
    path: &str,
    mtime: i64,
    sensitivity: &str,
    out: &mut Vec<MemoryFactInput>,
) {
    match val {
        serde_json::Value::Object(map) => {
            let entity = map
                .get("name")
                .or_else(|| map.get("title"))
                .or_else(|| map.get("vendor"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback_entity);
            for (k, v) in map {
                if let Some(s) = v.as_str() {
                    if is_sensitive_key_or_val(&k.to_ascii_lowercase(), &s.to_ascii_lowercase()) {
                        continue;
                    }
                    if let Some(ckey) = canonical_fact_key(&k.replace('_', " ")) {
                        let cleaned = clean_val(s);
                        if !cleaned.is_empty() {
                            out.push(MemoryFactInput {
                                entity: entity.chars().take(64).collect(),
                                fact_key: ckey.to_string(),
                                fact_value: cleaned,
                                source_ref: path.to_string(),
                                source_date: mtime,
                                sensitivity: sensitivity.to_string(),
                            });
                        }
                    }
                } else {
                    extract_json_object_facts(v, entity, path, mtime, sensitivity, out);
                }
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr.iter().take(25) {
                extract_json_object_facts(item, fallback_entity, path, mtime, sensitivity, out);
            }
        }
        _ => {}
    }
}

/// Extracts standing user constraints and explicit `"remember that ..."` preferences from a
/// saved `PersistedChatThread` so preferences compound across sessions (LightMem Writer role).
pub fn extract_facts_from_chat_thread(thread: &PersistedChatThread) -> Vec<MemoryFactInput> {
    let mut out = Vec::new();
    let ts = thread.updated_secs();
    let src = format!("chat:{}", thread.id);
    if let Some(ref mem) = thread.memory {
        for (idx, c) in mem.active_constraints.iter().take(4).enumerate() {
            let cleaned = clean_val(c);
            if cleaned.len() >= 8 && !is_sensitive_key_or_val("constraint", &cleaned.to_ascii_lowercase())
            {
                out.push(MemoryFactInput {
                    entity: "User Preference".into(),
                    fact_key: format!("standing_constraint_{}", idx + 1),
                    fact_value: cleaned,
                    source_ref: src.clone(),
                    source_date: ts,
                    sensitivity: "private_local".into(),
                });
            }
        }
    }
    for turn in &thread.turns {
        let q = turn.query.trim();
        let ql = q.to_ascii_lowercase();
        if let Some(pos) = ql.find("remember that ") {
            let fact = clean_val(&q[pos + "remember that ".len()..]);
            if fact.len() >= 8 && !is_sensitive_key_or_val("remember", &fact.to_ascii_lowercase()) {
                let slot = format!(
                    "note_{}",
                    &crate::util::sha256_hex(&fact.to_ascii_lowercase())[..8]
                );
                out.push(MemoryFactInput {
                    entity: "User Note".into(),
                    fact_key: slot,
                    fact_value: fact,
                    source_ref: src.clone(),
                    source_date: ts,
                    sensitivity: "private_local".into(),
                });
            }
        }
    }
    out
}

fn parse_iso_date_to_unix(raw: &str) -> Option<i64> {
    let s = raw.trim().trim_matches('"').trim_matches('\'');
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let y: i32 = parts[0].parse().ok()?;
    let m: u32 = parts[1].parse().ok()?;
    let d: u32 = parts[2].chars().take(2).collect::<String>().parse().ok()?;
    if !(2000..=2100).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Simple days-since-epoch approximation (UTC noon) accurate to the calendar day.
    let y_adj = if m <= 2 { y - 1 } else { y } as i64;
    let m_adj = if m <= 2 { m + 9 } else { m - 3 } as i64;
    let era = y_adj.div_euclid(400);
    let yoe = y_adj.rem_euclid(400);
    let doy = (153 * m_adj + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + 43_200)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_dated_clinical_facts_and_never_stores_otps() {
        let body = "\
Patient ID : ORD-90421
Patient Name : Jordan Taylor
Cycle Number : 16 of 35 cycles, please note you shall be eligible for only 35 cycles
Delivery Date : 2026-12-07
OTP1 : 40806443
OTP2 : 70329846";
        let facts = extract_facts_from_message(
            "ORD-90421 Biologic Therapy PAP Order Details",
            "support@clinic.example",
            body,
            1_796_295_530,
            "email:primary:msg16",
            "private_local",
        );
        assert!(facts.iter().all(|f| !f.fact_value.contains("40806443")));
        let cyc = facts.iter().find(|f| f.fact_key == "latest_cycle").unwrap();
        assert_eq!(cyc.entity, "Jordan Taylor");
        assert!(cyc.fact_value.starts_with("16 of 35 cycles"));
        assert!(cyc.fact_value.contains("Biologic"));
        assert_eq!(cyc.source_date, 1_796_295_530);
    }

    #[test]
    fn extracts_vendor_json_and_markdown_frontmatter_facts() {
        let json = r#"{
            "vendors": [
                {"name": "CloudOne Hosting", "account_manager": "Alex Rivera", "sla_uptime": "99.95%", "renewal_date": "2026-12-15"}
            ]
        }"#;
        let jf = extract_facts_from_document(
            "/docs/vendor_contacts.json",
            "vendor_contacts.json",
            "text",
            json,
            1_796_000_000,
            "workspace",
        );
        assert!(jf
            .iter()
            .any(|f| f.entity == "CloudOne Hosting" && f.fact_key == "sla_uptime" && f.fact_value == "99.95%"));
        assert!(jf
            .iter()
            .any(|f| f.entity == "CloudOne Hosting" && f.fact_key == "renewal_date" && f.fact_value == "2026-12-15"));
    }
}
