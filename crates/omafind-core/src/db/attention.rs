//! SOTA Cross-Channel Attention, Behavioral Reciprocity, Hawkes Decay,
//! Speech-Act Reply Obligation, UCB Exploration & MMR Diversification.
//!
//! Operates strictly locally in SQLCipher (`<20ms` across Email + WhatsApp) with zero cloud calls.

use super::contacts::{is_automated_email_address, parse_identity};
use super::query::{extract_search_terms, trim_snippet};
use super::{IndexDb, MailAwaitReplyItem, MessageHit};
use crate::redact::redact_secrets;
use crate::util::unix_secs;
use rusqlite::{params, Connection};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionChannel {
    Email,
    WhatsApp,
}

#[derive(Debug, Clone, Copy)]
pub struct SpeechActObligation {
    pub score: f64,
    pub is_closing: bool,
    pub has_deadline: bool,
    pub label: &'static str,
}

/// Exact segment-based Sent-folder matcher so folders like `"Presentations"` or `"Consent"`
/// are never misclassified as Sent mail.
pub(crate) fn is_sent_folder(folder: &str) -> bool {
    let lower = folder.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower.split(['/', '.']).any(|seg| {
        matches!(
            seg.trim(),
            "sent" | "sent items" | "sent mail" | "sent messages" | "outbox"
        )
    })
}

/// Exact segment-based Draft-folder matcher.
pub(crate) fn is_draft_folder(folder: &str) -> bool {
    let lower = folder.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower
        .split(['/', '.'])
        .any(|seg| matches!(seg.trim(), "draft" | "drafts"))
}

/// Multi-variate Hawkes self-exciting temporal intensity for asynchronous (Email) vs synchronous
/// (WhatsApp) conversation streams:
///   `lambda(t) = sum_i alpha * exp(-beta * (now - t_i))`
/// Active multi-turn bursts right before digest generation spike intensity cleanly while stale
/// threads decay exponentially according to channel half-life.
pub fn hawkes_thread_intensity(now: i64, event_timestamps: &[i64], channel: AttentionChannel) -> f64 {
    if event_timestamps.is_empty() {
        return 0.0;
    }
    let (alpha, half_life_secs) = match channel {
        AttentionChannel::WhatsApp => (0.85_f64, 18.0 * 3600.0), // fast 18h conversational half-life
        AttentionChannel::Email => (0.65_f64, 7.0 * 86_400.0),   // deliberate 7d async half-life
    };
    let beta = std::f64::consts::LN_2 / half_life_secs;
    let mut sum = 0.0_f64;
    if event_timestamps.len() <= 12 {
        for &ts in event_timestamps {
            let dt = (now - ts).max(0) as f64;
            sum += alpha * (-beta * dt).exp();
        }
    } else {
        let mut sorted = event_timestamps.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        for &ts in sorted.iter().take(12) {
            let dt = (now - ts).max(0) as f64;
            sum += alpha * (-beta * dt).exp();
        }
    }
    sum.min(4.5)
}

/// Pragmatic speech-act & reply-obligation detector: separates genuine directives/questions/
/// deadlines from low-obligation closings ("thanks, got it"), single reactions, or bare URL drops.
pub fn classify_speech_act_obligation(
    subject: &str,
    body: &str,
    is_group_chat: bool,
) -> SpeechActObligation {
    let body_trimmed = body.trim();
    let lower_body: String = body_trimmed
        .chars()
        .take(1200)
        .collect::<String>()
        .to_ascii_lowercase();
    let lower_subj = subject.trim().to_ascii_lowercase();
    let combined = if lower_subj.is_empty() {
        lower_body.clone()
    } else {
        format!("{lower_subj} {lower_body}")
    };

    let bare_media_or_url = lower_body == "[image]"
        || lower_body == "[video]"
        || lower_body == "[audio]"
        || lower_body == "[sticker]"
        || (!lower_body.contains(char::is_whitespace)
            && (lower_body.starts_with("http://") || lower_body.starts_with("https://")));
    if bare_media_or_url {
        return SpeechActObligation {
            score: 0.05,
            is_closing: true,
            has_deadline: false,
            label: "closing",
        };
    }

    // Ignore `?query=param` inside URLs when checking whether subject or body asks a question.
    let has_q = subject
        .split_whitespace()
        .chain(body_trimmed.split_whitespace())
        .filter(|tok| {
            let t = tok.to_ascii_lowercase();
            !t.starts_with("http://") && !t.starts_with("https://")
        })
        .any(|tok| tok.contains('?'));

    let directive_cues = [
        "please ",
        "kindly ",
        "could you",
        "can you",
        "would you",
        "will you",
        "let me know",
        "share the",
        "send the",
        "send me",
        "confirm",
        "awaiting",
        "waiting for",
        "waiting on",
        "not received",
        "not yet",
        "reminder",
        "update me",
        "when are",
        "where are",
        "are you",
        "did you",
        "have you",
        "do you",
    ];
    let has_directive = directive_cues.iter().any(|c| combined.contains(c));

    let deadline_cues = [
        "urgent",
        "asap",
        "today",
        "tomorrow",
        "by eod",
        "deadline",
        "on priority",
        "at the earliest",
        "delay",
        "cancellation",
        "scheduled",
    ];
    let has_deadline = deadline_cues.iter().any(|c| combined.contains(c));

    let closing_phrases = [
        "sounds good",
        "no problem",
        "thank you",
        "got it",
        "alright",
        "thanks",
        "agreed",
        "noted",
        "great",
        "okay",
        "cool",
        "nice",
        "done",
        "sure",
        "haha",
        "fine",
        "thx",
        "yep",
        "yea",
        "yeah",
        "yes",
        "lol",
        "np",
        "ty",
        "kk",
        "ok",
        "k",
    ];
    let stripped_punct: String = lower_body
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let norm_words: Vec<&str> = stripped_punct.split_whitespace().collect();
    let word_count = norm_words.len();
    let norm_joined = norm_words.join(" ");
    let mut residual = norm_joined.as_str().to_string();
    for phrase in &closing_phrases {
        // Consume full-word occurrences so "thanks got it" / "ok thanks" / "ok ok" reduce to empty.
        let target = format!(" {phrase} ");
        loop {
            let padded = format!(" {residual} ");
            if !padded.contains(&target) {
                break;
            }
            residual = padded
                .replace(&target, " ")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
        }
    }
    let only_closings = !norm_joined.is_empty() && residual.is_empty();
    let is_short_closing = !has_q
        && !has_directive
        && !has_deadline
        && (bare_media_or_url
            || (word_count <= 5 && only_closings)
            || (word_count == 0 && body_trimmed.chars().count() <= 6));

    if is_short_closing {
        return SpeechActObligation {
            score: 0.05,
            is_closing: true,
            has_deadline: false,
            label: "closing",
        };
    }

    let mut score: f64 = if has_q && has_directive {
        0.95
    } else if has_directive {
        0.85
    } else if has_q {
        if is_group_chat && word_count > 40 {
            0.55
        } else {
            0.78
        }
    } else if is_group_chat {
        0.25
    } else {
        0.45
    };

    if has_deadline {
        score = (score + 0.25).min(1.0);
    }

    let label = if has_deadline {
        "urgent ask"
    } else if has_q || has_directive {
        "direct ask"
    } else {
        "message"
    };

    SpeechActObligation {
        score,
        is_closing: false,
        has_deadline,
        label,
    }
}

/// Bidirectional communication reciprocity ratio in `[0.0, 1.0]`:
/// `0.0` for strictly one-way senders, high (`0.6..1.0`) when both parties reply evenly.
pub fn compute_reciprocity(inbound: usize, outbound: usize) -> f64 {
    if outbound == 0 {
        return 0.0;
    }
    let min_side = inbound.min(outbound) as f64;
    let total = (inbound + outbound) as f64;
    ((2.0 * min_side + 0.5) / (total + 1.0)).clamp(0.0, 1.0)
}

/// Bayesian / UCB exploration bonus for unseen cold contacts (`n == 0` gets a gentle shot
/// in attention before falling back cleanly if ignored/muted).
pub fn ucb_exploration_bonus(pos_obs: usize, neg_obs: usize) -> f64 {
    let n = pos_obs + neg_obs;
    1.15 / ((1 + n) as f64).sqrt()
}

pub(crate) fn token_jaccard_similarity(a_tokens: &[String], b_tokens: &[String]) -> f64 {
    if a_tokens.is_empty() || b_tokens.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<&str> = a_tokens.iter().map(String::as_str).collect();
    let set_b: HashSet<&str> = b_tokens.iter().map(String::as_str).collect();
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub(crate) struct MmrCandidate<T> {
    pub item: T,
    pub score: f64,
    pub group_key: String,
    pub sim_tokens: Vec<String>,
}

/// Maximal Marginal Relevance (MMR) greedy selection balancing relevance (`lambda = 0.72`)
/// against sender/thread and topical redundancy so digests surface diverse signals instead of
/// packing multiple reminders from the exact same sender into every top slot.
pub(crate) fn mmr_select_diverse<T>(
    mut candidates: Vec<MmrCandidate<T>>,
    limit: usize,
    lambda: f64,
) -> Vec<T> {
    if candidates.is_empty() || limit == 0 {
        return Vec::new();
    }
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let max_score = candidates
        .iter()
        .map(|c| c.score)
        .fold(1.0_f64, f64::max)
        .max(1.0);

    let mut selected: Vec<MmrCandidate<T>> = Vec::with_capacity(limit);
    while selected.len() < limit && !candidates.is_empty() {
        let mut best_idx = 0usize;
        let mut best_mmr = f64::NEG_INFINITY;

        for (i, cand) in candidates.iter().enumerate() {
            let norm_rel = (cand.score / max_score).clamp(-1.0, 2.0);
            let max_sim = selected
                .iter()
                .map(|chosen| {
                    let sender_sim: f64 =
                        if !cand.group_key.is_empty() && cand.group_key == chosen.group_key {
                            0.72
                        } else {
                            0.0
                        };
                    let lex_sim = token_jaccard_similarity(&cand.sim_tokens, &chosen.sim_tokens);
                    sender_sim.max(lex_sim)
                })
                .fold(0.0_f64, f64::max);

            let mmr = lambda * norm_rel - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = i;
            }
        }
        selected.push(candidates.swap_remove(best_idx));
    }

    selected.into_iter().map(|c| c.item).collect()
}

/// Normalizes a WhatsApp thread or name to the canonical `mail_affinity` key (`wa:<clean>`).
pub(crate) fn wa_affinity_key(thread_or_name: &str) -> String {
    let raw = thread_or_name.trim().to_ascii_lowercase();
    let mut clean = raw.as_str();
    while let Some(rest) = clean.strip_prefix("wa:") {
        clean = rest.trim();
    }
    format!("wa:{clean}")
}

/// Maps normalized display names -> `(max_email_reciprocity, max_email_affinity)` so active
/// WhatsApp friends inherit correspondence trust when sending Email (and vice versa).
pub(crate) fn load_cross_channel_contact_map(
    conn: &Connection,
    replied_addrs: &HashSet<String>,
    affinities: &HashMap<String, (f64, String)>,
) -> HashMap<String, (bool, f64)> {
    let mut name_map: HashMap<String, (bool, f64)> = HashMap::new();
    let Ok(mut stmt) = conn.prepare(
        "SELECT LOWER(TRIM(display_name)), LOWER(TRIM(email_addr))
         FROM contact_identities
         WHERE TRIM(display_name) != '' AND TRIM(email_addr) != ''",
    ) else {
        return name_map;
    };
    let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
    else {
        return name_map;
    };
    for (name, addr) in rows.flatten() {
        if is_automated_email_address(&addr) {
            continue;
        }
        let has_reply = replied_addrs.contains(&addr);
        let aff = affinities
            .get(&format!("addr:{addr}"))
            .map(|(s, _)| *s)
            .unwrap_or(0.0);
        name_map
            .entry(name)
            .and_modify(|(r, a)| {
                *r = *r || has_reply;
                *a = a.max(aff);
            })
            .or_insert((has_reply, aff));
    }
    name_map
}

/// Self-calibrates whether the user uses WhatsApp's Archive folder as a curated VIP vault
/// (keeping important contacts archived away from unarchived inbox noise) by comparing
/// engaged thread rates between `archived = 1` and `archived = 0`.
pub(crate) fn infer_wa_archive_as_signal(conn: &Connection) -> bool {
    let Ok(mut stmt) = conn.prepare(
        "SELECT MAX(archived) AS is_arch,
                SUM(CASE WHEN LOWER(TRIM(sender)) IN ('me', 'you') THEN 1 ELSE 0 END) AS me_cnt
         FROM messages
         WHERE connector = 'whatsapp'
           AND LOWER(TRIM(chat_or_folder)) != 'me (self)'
         GROUP BY thread_id",
    ) else {
        return false;
    };
    let mut arch_threads = 0usize;
    let mut arch_bilateral = 0usize;
    let mut unarch_threads = 0usize;
    let mut unarch_bilateral = 0usize;
    if let Ok(rows) = stmt.query_map([], |r| {
        Ok((r.get::<_, i64>(0)? != 0, r.get::<_, i64>(1)? > 0))
    }) {
        for (is_arch, has_me) in rows.flatten() {
            if is_arch {
                arch_threads += 1;
                if has_me {
                    arch_bilateral += 1;
                }
            } else {
                unarch_threads += 1;
                if has_me {
                    unarch_bilateral += 1;
                }
            }
        }
    }
    if arch_threads == 0 {
        return false;
    }
    let arch_rate = (arch_bilateral as f64) / (arch_threads as f64);
    let unarch_rate = if unarch_threads > 0 {
        (unarch_bilateral as f64) / (unarch_threads as f64)
    } else {
        0.0
    };
    arch_bilateral >= 2 && arch_rate >= unarch_rate * 0.75
}

/// Collects WhatsApp conversations that legitimately owe a reply (DMs where counterparty spoke
/// last, or direct asks/deadlines in engaged/curated groups), adapting automatically when the
/// user keeps VIP chats archived to separate them from unarchived inbox noise.
pub(crate) fn collect_whatsapp_attention_candidates(
    conn: &Connection,
    since_days: u32,
    affinities: &HashMap<String, (f64, String)>,
    cross_contacts: &HashMap<String, (bool, f64)>,
) -> Result<(Vec<MmrCandidate<MailAwaitReplyItem>>, usize), String> {
    let now = unix_secs();
    let days = since_days.max(1);
    let cutoff = now.saturating_sub((days as i64) * 86_400);
    let archive_as_signal = infer_wa_archive_as_signal(conn);

    let wa_total: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM messages WHERE connector = 'whatsapp'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0) as usize;

    let mut stmt = conn
        .prepare(
            "SELECT m.id, m.thread_id, m.chat_or_folder, m.sender, m.sent_at, m.body_text, m.archived
             FROM messages m
             WHERE m.connector = 'whatsapp'
               AND m.sent_at >= ?1
             ORDER BY m.sent_at DESC, m.rowid DESC
             LIMIT 1200",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![cutoff], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)? != 0,
            ))
        })
        .map_err(|e| e.to_string())?;

    struct WaThreadAgg {
        latest_message_id: String,
        thread_id: String,
        chat_label: String,
        latest_sender: String,
        latest_sent_at: i64,
        latest_body: String,
        latest_is_me: bool,
        archived: bool,
        timestamps: Vec<i64>,
        me_count: usize,
        other_count: usize,
    }

    let mut by_thread: HashMap<String, WaThreadAgg> = HashMap::new();
    for r in rows {
        let (msg_id, tid, chat_label, sender, sent_at, body, archived) =
            r.map_err(|e| e.to_string())?;
        if chat_label.eq_ignore_ascii_case("Me (Self)") || body.contains("◆ omafind") {
            continue;
        }
        let is_me = sender.trim().eq_ignore_ascii_case("me")
            || sender.trim().eq_ignore_ascii_case("you");
        let entry = by_thread.entry(tid.clone()).or_insert_with(|| WaThreadAgg {
            latest_message_id: msg_id,
            thread_id: tid,
            chat_label: chat_label.clone(),
            latest_sender: sender.clone(),
            latest_sent_at: sent_at,
            latest_body: body.clone(),
            latest_is_me: is_me,
            archived,
            timestamps: Vec::new(),
            me_count: 0,
            other_count: 0,
        });
        entry.archived = entry.archived || archived;
        entry.timestamps.push(sent_at);
        if is_me {
            entry.me_count += 1;
        } else {
            entry.other_count += 1;
        }
    }

    let mut candidates = Vec::new();
    for th in by_thread.into_values() {
        // Skip threads where YOU already spoke last! Note: archived chats are NEVER blind-dropped
        // because many users keep core VIP chats archived to separate them from inbox noise.
        if th.latest_is_me {
            continue;
        }
        let is_curated_archived = th.archived && archive_as_signal;
        if th.archived && !archive_as_signal && th.me_count == 0 {
            continue;
        }

        let wa_key_tid = wa_affinity_key(&th.thread_id);
        let wa_key_chat = wa_affinity_key(&th.chat_label);
        let (aff_score, forced) = affinities
            .get(&wa_key_tid)
            .or_else(|| affinities.get(&wa_key_chat))
            .cloned()
            .unwrap_or((0.0, String::new()));
        if matches!(forced.as_str(), "promo" | "automated" | "newsletter") || aff_score <= -3.0 {
            continue;
        }

        let is_group = th.thread_id.ends_with("@g.us");
        let obligation = classify_speech_act_obligation("", &th.latest_body, is_group);
        if obligation.is_closing {
            continue;
        }
        // Group chats require clear addressee/direct-ask obligation + either recent user
        // participation, archived-vault status, or explicit VIP boost.
        if is_group
            && (obligation.score < 0.72
                || (th.me_count == 0 && !is_curated_archived && aff_score < 2.0))
        {
            continue;
        }

        let lower_wa = th.latest_body.to_ascii_lowercase();
        let is_bot_welcome = lower_wa.contains("welcome to ")
            || lower_wa.contains("reply stop")
            || lower_wa.contains("opt out")
            || lower_wa.contains("opt-out")
            || lower_wa.contains("do not reply");
        if is_bot_welcome && aff_score < 2.0 {
            continue;
        }

        let reciprocity = compute_reciprocity(th.other_count, th.me_count);
        let intensity = hawkes_thread_intensity(now, &th.timestamps, AttentionChannel::WhatsApp);

        let clean_chat_key = parse_identity(&th.chat_label).display_name.to_ascii_lowercase();
        let clean_sender_key = parse_identity(&th.latest_sender)
            .display_name
            .to_ascii_lowercase();
        let (cross_reply, cross_aff) = cross_contacts
            .get(&clean_chat_key)
            .or_else(|| cross_contacts.get(&clean_sender_key))
            .copied()
            .unwrap_or((false, 0.0));

        // One-way unknown WhatsApp chats/DMs with no reply history, no archived-vault curation,
        // and no explicit ask or deadline are notifications/spam rather than awaiting your reply.
        if !is_group
            && th.me_count == 0
            && !is_curated_archived
            && !cross_reply
            && aff_score < 2.0
            && obligation.score < 0.72
        {
            continue;
        }

        let mut score = 0.0_f64;
        let mut reasons: Vec<&str> = Vec::new();
        score += reciprocity * 5.0 + intensity * 1.1 + obligation.score * 4.0;

        if is_curated_archived {
            score += 3.5;
            reasons.push("archived VIP");
        } else if th.archived {
            score -= 1.5;
        } else if archive_as_signal && th.me_count == 0 && !cross_reply && aff_score < 2.0 {
            // When the user isolates VIPs in Archive, unarchived cold DMs start slightly penalized.
            score -= 1.5;
        }

        if th.me_count > 0 || cross_reply {
            reasons.push(if is_group { "active group" } else { "WhatsApp chat" });
        } else {
            // Cold DM exploration bonus via UCB (dampened if inbox is noisy vs archive)
            let bonus = ucb_exploration_bonus(0, 0);
            score += if archive_as_signal && !th.archived {
                bonus * 0.4
            } else {
                bonus
            };
            reasons.push("WhatsApp DM");
        }
        if obligation.has_deadline || obligation.score >= 0.75 {
            reasons.push(obligation.label);
        }
        if aff_score.abs() >= 0.2 || cross_aff.abs() >= 0.5 {
            score += aff_score + 0.35 * cross_aff;
        }

        let sender_display = if is_group {
            format!("{} (in {})", th.latest_sender.trim(), th.chat_label.trim())
        } else {
            th.chat_label.trim().to_string()
        };
        let snippet_clean = trim_snippet(&redact_secrets(&th.latest_body), 200);
        let sim_tokens = extract_search_terms(&format!("{} {}", sender_display, snippet_clean));

        candidates.push(MmrCandidate {
            item: MailAwaitReplyItem {
                thread_id: th.thread_id.clone(),
                latest_message_id: th.latest_message_id.clone(),
                channel: "whatsapp".into(),
                sender: sender_display,
                subject: th.chat_label.trim().to_string(),
                sent_at: th.latest_sent_at,
                days_waiting: ((now - th.latest_sent_at).max(0)) / 86_400,
                snippet: snippet_clean,
                category: "whatsapp".into(),
                signal_score: (score * 10.0).round() / 10.0,
                signal_reason: reasons.join(" · "),
            },
            score,
            group_key: th.thread_id,
            sim_tokens,
        });
    }

    Ok((candidates, wa_total))
}

/// Returns diverse high-signal WhatsApp highlights (favoring curated/bilateral chats while
/// excluding `Me (Self)`, muted threads, noise bots, and threads already in `skip_threads`).
pub(crate) fn collect_whatsapp_highlights(
    conn: &Connection,
    since_days: u32,
    skip_threads: &HashSet<String>,
    affinities: &HashMap<String, (f64, String)>,
    limit: usize,
) -> Result<Vec<MessageHit>, String> {
    let now = unix_secs();
    let cutoff = now.saturating_sub((since_days.max(1) as i64) * 86_400);
    let archive_as_signal = infer_wa_archive_as_signal(conn);
    let bilateral_threads: HashSet<String> = conn
        .prepare(
            "SELECT DISTINCT thread_id FROM messages
             WHERE connector = 'whatsapp' AND LOWER(TRIM(sender)) IN ('me', 'you')",
        )
        .ok()
        .and_then(|mut s| {
            s.query_map([], |r| r.get::<_, String>(0))
                .ok()
                .map(|rows| rows.flatten().collect())
        })
        .unwrap_or_default();

    let mut stmt = conn
        .prepare(
            "SELECT id, connector, chat_or_folder, thread_id, sender, subject,
                    sent_at, sensitivity, body_text, attachments_json, archived
             FROM messages
             WHERE connector = 'whatsapp' AND sent_at >= ?1
             ORDER BY sent_at DESC, rowid DESC
             LIMIT 400",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![cutoff], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
                r.get::<_, i64>(10)? != 0,
            ))
        })
        .map_err(|e| e.to_string())?;

    let mut seen = HashSet::new();
    let mut cands = Vec::new();
    for r in rows {
        let (id, conn_name, chat, tid, sender, subj, sent_at, sens, body, att_raw, archived) =
            r.map_err(|e| e.to_string())?;
        if skip_threads.contains(&tid) || !seen.insert(tid.clone()) {
            continue;
        }
        let body_l = body.trim().to_ascii_lowercase();
        if chat.eq_ignore_ascii_case("Me (Self)")
            || sender.trim().eq_ignore_ascii_case("me")
            || sender.trim().eq_ignore_ascii_case("you")
            || body.contains("◆ omafind")
            || body_l.contains("welcome to ")
            || body_l.contains("reply stop")
            || body_l.contains("opt out")
            || body_l.contains("opt-out")
            || body_l.contains("do not reply")
        {
            continue;
        }
        let wa_k1 = wa_affinity_key(&tid);
        let wa_k2 = wa_affinity_key(&chat);
        let (aff, forced) = affinities
            .get(&wa_k1)
            .or_else(|| affinities.get(&wa_k2))
            .cloned()
            .unwrap_or((0.0, String::new()));
        if matches!(forced.as_str(), "promo" | "automated" | "newsletter") || aff <= -3.0 {
            continue;
        }
        let is_group = tid.ends_with("@g.us");
        let is_bilateral = bilateral_threads.contains(&tid);
        let ob = classify_speech_act_obligation(&subj, &body, is_group);
        let is_curated_media = (archived && archive_as_signal || is_bilateral)
            && matches!(
                body_l.as_str(),
                "[image]" | "[document]" | "[pdf]" | "[video]"
            );
        if ob.is_closing && !is_curated_media {
            continue;
        }

        let age_days = ((now - sent_at).max(0) as f64) / 86_400.0;
        let vault_prior = if archived && archive_as_signal {
            3.5
        } else if archived {
            -1.0
        } else if archive_as_signal && !is_bilateral && aff < 1.5 {
            -1.2
        } else {
            0.0
        };
        let bilateral_prior = if is_bilateral { 1.2 } else { 0.0 };
        let base_ob = if is_curated_media { 0.55 } else { ob.score };
        let score =
            base_ob * 4.0 + (2.0 / (1.0 + age_days)) + vault_prior + bilateral_prior + aff * 0.5;
        let snippet = trim_snippet(&redact_secrets(&body), 200);
        let sim_tokens = extract_search_terms(&format!("{chat} {snippet}"));
        let attachments: Vec<String> = serde_json::from_str(&att_raw).unwrap_or_default();

        cands.push(MmrCandidate {
            item: MessageHit {
                id,
                connector: conn_name,
                chat_or_folder: chat.clone(),
                thread_id: tid.clone(),
                sender,
                subject: subj,
                sent_at,
                sensitivity: sens,
                snippet,
                attachments,
                score,
                archived,
                mail_category: "whatsapp".into(),
            },
            score,
            group_key: tid,
            sim_tokens,
        });
    }

    Ok(mmr_select_diverse(cands, limit, 0.72))
}

const REPLY_CLOCK_SKEW_SECS: i64 = 45;

fn normalize_thread_key(raw: &str) -> String {
    raw.trim()
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim()
        .to_ascii_lowercase()
}

/// Extracts the bare RFC 5322 Message-ID from an indexed email row `id` (`email:<acct>:<msg_id>`).
fn extract_email_msg_id(id: &str) -> Option<String> {
    let rest = id.strip_prefix("email:")?;
    let (_, raw_msg_id) = rest.split_once(':')?;
    let norm = normalize_thread_key(raw_msg_id);
    if norm.is_empty() || norm.starts_with("imap:") || !norm.contains('@') {
        None
    } else {
        Some(norm)
    }
}

/// Verified per-user reply index built from Sent messages and sent `drafts` so awaiting-reply
/// views never surface emails the user has already answered — even when IMAP clients split
/// `thread_id` (`subj:...` vs RFC 5322 `In-Reply-To`), alter `Re:`/`RE :` prefixes, or reply
/// via a corporate team alias.
#[derive(Default)]
struct UserReplyIndex {
    latest_by_thread: HashMap<String, i64>,
    latest_by_recip_subj: HashMap<(String, String), i64>,
    latest_by_domain_subj: HashMap<(String, String), i64>,
    latest_by_bare_subj: HashMap<String, i64>,
    sent_draft_reply_ids: HashSet<String>,
}

impl UserReplyIndex {
    fn bump(map: &mut HashMap<String, i64>, key: String, ts: i64) {
        if key.is_empty() {
            return;
        }
        map.entry(key)
            .and_modify(|prev| *prev = (*prev).max(ts))
            .or_insert(ts);
    }

    fn bump_pair(map: &mut HashMap<(String, String), i64>, k1: String, k2: String, ts: i64) {
        if k1.is_empty() || k2.is_empty() {
            return;
        }
        map.entry((k1, k2))
            .and_modify(|prev| *prev = (*prev).max(ts))
            .or_insert(ts);
    }

    fn record_sent_email(
        &mut self,
        msg_id: &str,
        thread_id: &str,
        subject: &str,
        recip_addrs: &[String],
        had_only_self_recips: bool,
        sent_at: i64,
    ) {
        let tid_k = normalize_thread_key(thread_id);
        Self::bump(&mut self.latest_by_thread, tid_k, sent_at);
        if let Some(raw_id) = extract_email_msg_id(msg_id) {
            Self::bump(&mut self.latest_by_thread, raw_id, sent_at);
        }

        let norm_subj = super::mail_triage::normalize_email_subject_core(subject);
        if norm_subj.is_empty() {
            return;
        }
        if recip_addrs.is_empty() {
            // Only fall back to bare-subject matching when recipients were genuinely absent,
            // never when the user merely sent a self-note to their own address.
            if !had_only_self_recips && norm_subj.len() >= 8 {
                Self::bump(&mut self.latest_by_bare_subj, norm_subj, sent_at);
            }
            return;
        }
        for addr in recip_addrs {
            Self::bump_pair(
                &mut self.latest_by_recip_subj,
                addr.clone(),
                norm_subj.clone(),
                sent_at,
            );
            let dom = super::mail_triage::email_domain_of(addr);
            if norm_subj.len() >= 8
                && !dom.is_empty()
                && !super::mail_triage::is_shared_webmail_domain(dom)
            {
                Self::bump_pair(
                    &mut self.latest_by_domain_subj,
                    dom.to_string(),
                    norm_subj.clone(),
                    sent_at,
                );
            }
        }
    }

    fn record_sent_draft(
        &mut self,
        reply_to_message_id: Option<&str>,
        subject: &str,
        recip_addrs: &[String],
        sent_at: i64,
    ) {
        if let Some(rid) = reply_to_message_id.map(str::trim).filter(|s| !s.is_empty()) {
            self.sent_draft_reply_ids.insert(rid.to_ascii_lowercase());
            let norm_rid = normalize_thread_key(rid);
            if !norm_rid.is_empty() {
                self.sent_draft_reply_ids.insert(norm_rid.clone());
            }
            if let Some(raw_id) = extract_email_msg_id(rid) {
                self.sent_draft_reply_ids.insert(raw_id.clone());
                Self::bump(&mut self.latest_by_thread, raw_id, sent_at);
            } else {
                Self::bump(&mut self.latest_by_thread, norm_rid, sent_at);
            }
        }
        let norm_subj = super::mail_triage::normalize_email_subject_core(subject);
        if norm_subj.is_empty() {
            return;
        }
        for addr in recip_addrs {
            Self::bump_pair(
                &mut self.latest_by_recip_subj,
                addr.clone(),
                norm_subj.clone(),
                sent_at,
            );
            let dom = super::mail_triage::email_domain_of(addr);
            if norm_subj.len() >= 8
                && !dom.is_empty()
                && !super::mail_triage::is_shared_webmail_domain(dom)
            {
                Self::bump_pair(
                    &mut self.latest_by_domain_subj,
                    dom.to_string(),
                    norm_subj.clone(),
                    sent_at,
                );
            }
        }
    }

    /// Returns `true` if the user has already sent a verified reply to this inbound email
    /// (at or after `incoming_sent_at`, within `REPLY_CLOCK_SKEW_SECS` clock-skew tolerance).
    fn has_user_replied(
        &self,
        msg_id: &str,
        thread_id: &str,
        sender_addr: &str,
        sender_dom: &str,
        norm_subj: &str,
        incoming_sent_at: i64,
    ) -> bool {
        let threshold = incoming_sent_at.saturating_sub(REPLY_CLOCK_SKEW_SECS);
        if self.sent_draft_reply_ids.contains(&msg_id.to_ascii_lowercase()) {
            return true;
        }
        let tid_k = normalize_thread_key(thread_id);
        if self
            .latest_by_thread
            .get(&tid_k)
            .is_some_and(|&ts| ts >= threshold)
        {
            return true;
        }
        if let Some(raw_id) = extract_email_msg_id(msg_id) {
            if self.sent_draft_reply_ids.contains(&raw_id)
                || self
                    .latest_by_thread
                    .get(&raw_id)
                    .is_some_and(|&ts| ts >= threshold)
            {
                return true;
            }
        }
        if !norm_subj.is_empty() {
            if !sender_addr.is_empty()
                && self
                    .latest_by_recip_subj
                    .get(&(sender_addr.to_string(), norm_subj.to_string()))
                    .is_some_and(|&ts| ts >= threshold)
            {
                return true;
            }
            if norm_subj.len() >= 8
                && !sender_dom.is_empty()
                && !super::mail_triage::is_shared_webmail_domain(sender_dom)
                && self
                    .latest_by_domain_subj
                    .get(&(sender_dom.to_string(), norm_subj.to_string()))
                    .is_some_and(|&ts| ts >= threshold)
            {
                return true;
            }
            if norm_subj.len() >= 8
                && self
                    .latest_by_bare_subj
                    .get(norm_subj)
                    .is_some_and(|&ts| ts >= threshold)
            {
                return true;
            }
        }
        false
    }

    /// True if the user participated in this conversation earlier (even if a newer inbound email
    /// has since arrived and reopened the thread).
    fn has_prior_user_participation(
        &self,
        thread_id: &str,
        sender_addr: &str,
        norm_subj: &str,
    ) -> bool {
        let tid_k = normalize_thread_key(thread_id);
        if self.latest_by_thread.contains_key(&tid_k) {
            return true;
        }
        !sender_addr.is_empty()
            && !norm_subj.is_empty()
            && self
                .latest_by_recip_subj
                .contains_key(&(sender_addr.to_string(), norm_subj.to_string()))
    }
}

impl IndexDb {
    /// Unified cross-channel attention ranking (`Email + WhatsApp`), fusing behavioral
    /// reciprocity, Hawkes temporal bursts, speech-act reply obligation, contextual UCB
    /// affinity, and greedy MMR diversification.
    pub fn unified_awaiting_reply(
        &self,
        user_email: &str,
        since_days: u32,
        limit: usize,
    ) -> Result<Vec<MailAwaitReplyItem>, String> {
        let now = unix_secs();
        let days = since_days.max(1);
        let cutoff = now.saturating_sub((days as i64) * 86_400);
        let own_emails = crate::config::parse_own_email_list(user_email);
        let is_own_addr = |addr: &str| !addr.is_empty() && own_emails.iter().any(|u| u == addr);

        // 1. Build cross-channel reciprocity graph + verified reply index (Email Sent + Drafts + Inbound).
        let mut replied_addrs: HashSet<String> = HashSet::new();
        let mut replied_domains: HashSet<String> = HashSet::new();
        let mut reply_index = UserReplyIndex::default();
        let mut inbound_addr_counts: HashMap<String, usize> = HashMap::new();
        let mut outbound_addr_counts: HashMap<String, usize> = HashMap::new();
        let mut inbound_dom_counts: HashMap<String, usize> = HashMap::new();
        let mut thread_timestamps: HashMap<String, Vec<i64>> = HashMap::new();

        {
            let mut graph_stmt = self
                .conn
                .prepare(
                    "SELECT id, thread_id, chat_or_folder, sender, recipients_json, subject, sent_at
                     FROM messages WHERE connector = 'email'",
                )
                .map_err(|e| e.to_string())?;
            let grows = graph_stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, i64>(6)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for r in grows {
                let (id, tid, folder, sender, recips_json, subject, sent_at) =
                    r.map_err(|e| e.to_string())?;
                if sent_at >= cutoff {
                    thread_timestamps.entry(tid.clone()).or_default().push(sent_at);
                }
                let s_id = parse_identity(&sender);
                let is_user_msg = is_sent_folder(&folder)
                    || (is_own_addr(&s_id.email_addr) && !is_draft_folder(&folder));
                if is_user_msg {
                    let mut parsed_recips = Vec::new();
                    let mut saw_any_recip = false;
                    if let Ok(recips) = serde_json::from_str::<Vec<String>>(&recips_json) {
                        for rec in recips {
                            let rid = parse_identity(&rec);
                            if !rid.email_addr.is_empty() {
                                saw_any_recip = true;
                                if !is_own_addr(&rid.email_addr) {
                                    let dom = super::mail_triage::email_domain_of(&rid.email_addr)
                                        .to_string();
                                    parsed_recips.push(rid.email_addr.clone());
                                    replied_addrs.insert(rid.email_addr.clone());
                                    *outbound_addr_counts.entry(rid.email_addr).or_insert(0) += 1;
                                    if !dom.is_empty()
                                        && !super::mail_triage::is_shared_webmail_domain(&dom)
                                    {
                                        replied_domains.insert(dom);
                                    }
                                }
                            }
                        }
                    }
                    let had_only_self = saw_any_recip && parsed_recips.is_empty();
                    reply_index.record_sent_email(
                        &id,
                        &tid,
                        &subject,
                        &parsed_recips,
                        had_only_self,
                        sent_at,
                    );
                } else if !is_draft_folder(&folder) && !s_id.email_addr.is_empty() {
                    let dom = super::mail_triage::email_domain_of(&s_id.email_addr).to_string();
                    *inbound_addr_counts.entry(s_id.email_addr).or_insert(0) += 1;
                    if !dom.is_empty() && !super::mail_triage::is_shared_webmail_domain(&dom) {
                        *inbound_dom_counts.entry(dom).or_insert(0) += 1;
                    }
                }
            }
        }

        if let Ok(mut dstmt) = self.conn.prepare(
            "SELECT to_json, cc_json, subject, status, reply_to_message_id, created_at
             FROM drafts WHERE connector = 'email'",
        ) {
            if let Ok(drows) = dstmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, i64>(5)?,
                ))
            }) {
                for (raw_to, raw_cc, subject, status, reply_to_id, created_at) in drows.flatten() {
                    if !status.eq_ignore_ascii_case("sent") {
                        continue;
                    }
                    let mut draft_recips = Vec::new();
                    let to_list = serde_json::from_str::<Vec<String>>(&raw_to).unwrap_or_default();
                    let cc_list = serde_json::from_str::<Vec<String>>(&raw_cc).unwrap_or_default();
                    for addr_raw in to_list.into_iter().chain(cc_list) {
                        let rid = parse_identity(&addr_raw);
                        if !rid.email_addr.is_empty() && !is_own_addr(&rid.email_addr) {
                            let dom =
                                super::mail_triage::email_domain_of(&rid.email_addr).to_string();
                            draft_recips.push(rid.email_addr.clone());
                            replied_addrs.insert(rid.email_addr.clone());
                            *outbound_addr_counts.entry(rid.email_addr).or_insert(0) += 1;
                            if !dom.is_empty()
                                && !super::mail_triage::is_shared_webmail_domain(&dom)
                            {
                                replied_domains.insert(dom);
                            }
                        }
                    }
                    let ts = if created_at > 0 { created_at } else { now };
                    reply_index.record_sent_draft(
                        reply_to_id.as_deref(),
                        &subject,
                        &draft_recips,
                        ts,
                    );
                }
            }
        }

        let affinities = super::mail_triage::load_affinity_map_conn(&self.conn);
        let ftrl = super::preference_model::FtrlModelCache::load(&self.conn);
        let prototypes = super::preference_model::MailPrototypeCentroids::load(&self.conn);
        let cross_contacts =
            load_cross_channel_contact_map(&self.conn, &replied_addrs, &affinities);

        // 2. Gather Email attention candidates, filtering to personal/unclassified mail in SQL
        //    so promo/automated blasts cannot starve real personal emails out of the LIMIT window,
        //    and excluding any thread/email the user has already replied to.
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, thread_id, chat_or_folder, sender, subject, sent_at, body_text, mail_category, attachments_json, envelope_json, embedding
                 FROM messages
                 WHERE connector = 'email'
                   AND archived = 0
                   AND (snoozed_until = 0 OR snoozed_until <= ?2)
                   AND sent_at >= ?1
                   AND (mail_category = 'personal' OR mail_category = '')
                 ORDER BY sent_at DESC, rowid DESC
                 LIMIT 1500",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![cutoff, now], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8).unwrap_or_else(|_| "[]".into()),
                    r.get::<_, String>(9).unwrap_or_else(|_| "{}".into()),
                    r.get::<_, Option<Vec<u8>>>(10).unwrap_or(None),
                ))
            })
            .map_err(|e| e.to_string())?;

        let mut seen_threads = HashSet::new();
        let mut seen_sender_subjects: HashSet<(String, String)> = HashSet::new();
        let mut all_candidates: Vec<MmrCandidate<MailAwaitReplyItem>> = Vec::new();
        for row in rows {
            let (msg_id, thread_id, folder, sender, subject, sent_at, body, cat, att_json, env_json, emb_blob) =
                row.map_err(|e| e.to_string())?;
            if cat != "personal" && !cat.is_empty() {
                continue;
            }
            if is_sent_folder(&folder) || is_draft_folder(&folder) {
                continue;
            }
            let env = super::envelope::EmailEnvelopeMeta::from_json(&env_json);
            if env.imap_answered {
                // Mail server confirms `\Answered` flag — user already replied externally.
                continue;
            }
            let sender_id = parse_identity(&sender);
            if is_own_addr(&sender_id.email_addr) {
                continue;
            }
            let dom = super::mail_triage::email_domain_of(&sender_id.email_addr);
            let (addr_aff, addr_forced) = affinities
                .get(&format!("addr:{}", sender_id.email_addr))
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
            let effective_forced = if !addr_forced.is_empty() {
                addr_forced.as_str()
            } else {
                dom_forced.as_str()
            };
            let explicit_vip = addr_aff >= 3.0 || effective_forced == "personal";
            if !explicit_vip && is_automated_email_address(&sender_id.email_addr) {
                continue;
            }
            if !seen_threads.insert(thread_id.clone()) {
                continue;
            }

            let norm_subj = super::mail_triage::normalize_email_subject_core(&subject);
            if !norm_subj.is_empty()
                && !sender_id.email_addr.is_empty()
                && !seen_sender_subjects.insert((sender_id.email_addr.clone(), norm_subj.clone()))
            {
                continue;
            }
            if reply_index.has_user_replied(
                &msg_id,
                &thread_id,
                &sender_id.email_addr,
                dom,
                &norm_subj,
                sent_at,
            ) {
                continue;
            }
            if matches!(
                effective_forced,
                "promo" | "automated" | "newsletter" | "receipt"
            ) {
                continue;
            }
            let combined_aff = addr_aff + 0.5 * dom_aff;
            if combined_aff <= -3.0 {
                continue;
            }

            let inbound_addr = inbound_addr_counts
                .get(&sender_id.email_addr)
                .copied()
                .unwrap_or(1);
            let outbound_addr = outbound_addr_counts
                .get(&sender_id.email_addr)
                .copied()
                .unwrap_or(0);
            let inbound_dom = inbound_dom_counts.get(dom).copied().unwrap_or(1);
            let replied_addr = outbound_addr > 0 || replied_addrs.contains(&sender_id.email_addr);
            let replied_dom = !dom.is_empty() && replied_domains.contains(dom);
            let is_bilateral =
                reply_index.has_prior_user_participation(&thread_id, &sender_id.email_addr, &norm_subj);

            let subj_l = subject.trim().to_ascii_lowercase();
            let is_re_thread = subj_l.starts_with("re:")
                || subj_l.starts_with("re :")
                || subj_l.starts_with("fwd:")
                || subj_l.contains("[ticket");

            if !replied_addr
                && !replied_dom
                && !is_bilateral
                && !is_re_thread
                && addr_aff < 1.5
                && (inbound_addr >= 3 || inbound_dom >= 4)
            {
                continue;
            }

            let obligation = classify_speech_act_obligation(&subject, &body, false);
            if obligation.is_closing && !is_bilateral {
                continue;
            }

            let reciprocity = compute_reciprocity(inbound_addr, outbound_addr);
            let ts_list = thread_timestamps
                .get(&thread_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let hawkes = hawkes_thread_intensity(now, ts_list, AttentionChannel::Email);

            let mut score = 0.0_f64;
            let mut reasons: Vec<&str> = Vec::new();
            if replied_addr {
                score += 4.5 + reciprocity * 3.5;
                reasons.push("correspondent");
            } else if replied_dom {
                score += 3.0;
                reasons.push("known domain");
            } else {
                // UCB exploration bonus for genuine unseen 1-off human contacts.
                score += ucb_exploration_bonus(0, inbound_addr.saturating_sub(1));
            }
            if is_bilateral {
                score += 3.0;
                reasons.push("replied thread");
            } else if is_re_thread {
                score += 2.2;
                reasons.push("reply thread");
            }
            score += hawkes * 0.9 + obligation.score * 2.5;
            if obligation.has_deadline || obligation.score >= 0.75 {
                reasons.push(obligation.label);
            }
            if combined_aff.abs() >= 0.2 {
                score += combined_aff;
                if combined_aff >= 3.0 {
                    reasons.push("learned interest");
                }
            }
            let snippet_clean = trim_snippet(&redact_secrets(&body), 200);
            let hay_l = format!("{subject} {snippet_clean}").to_ascii_lowercase();
            let mut topic_boost = 0.0_f64;
            for (k, (sc, _)) in &affinities {
                if let Some(tok) = k.strip_prefix("topic:") {
                    if *sc >= 0.6 && hay_l.contains(tok) {
                        topic_boost += (*sc).min(4.0) * 0.4;
                    }
                }
            }
            if topic_boost >= 0.5 {
                score += topic_boost.min(3.5);
                reasons.push("topic interest");
            }
            if env.imap_flagged {
                score += 2.5;
                reasons.push("starred");
            }
            let ftrl_feats = super::preference_model::extract_email_features(
                &sender,
                &subject,
                &body,
                &att_json,
                &folder,
                &env,
                super::preference_model::CorrespondentReciprocity {
                    user_replied: replied_addr,
                    one_way_bulk: inbound_addr >= 4 && !replied_addr,
                    wa_contact_match: !sender_id.display_name.trim().is_empty()
                        && cross_contacts
                            .contains_key(&sender_id.display_name.trim().to_ascii_lowercase()),
                },
            );
            let emb_vec: Option<Vec<f32>> = emb_blob.as_deref().and_then(|b| {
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
            let ftrl_boost = IndexDb::compute_ftrl_attention_boost(
                &ftrl,
                &prototypes,
                &ftrl_feats,
                emb_vec.as_deref(),
                !is_automated_email_address(&sender_id.email_addr),
            );
            if ftrl_boost.abs() >= 0.15 {
                score += ftrl_boost;
                if ftrl_boost >= 1.2 {
                    reasons.push("learned priority");
                }
            }
            if inbound_addr >= 2 && !replied_addr && !is_re_thread {
                score -= 2.0;
            }

            let sim_tokens = extract_search_terms(&format!("{sender} {subject} {snippet_clean}"));
            let group_key = if !sender_id.email_addr.is_empty() {
                sender_id.email_addr
            } else {
                sender.to_ascii_lowercase()
            };

            all_candidates.push(MmrCandidate {
                item: MailAwaitReplyItem {
                    thread_id,
                    latest_message_id: msg_id,
                    channel: "email".into(),
                    sender,
                    subject,
                    sent_at,
                    days_waiting: ((now - sent_at).max(0)) / 86_400,
                    snippet: snippet_clean,
                    category: if cat.is_empty() {
                        "personal".into()
                    } else {
                        cat
                    },
                    signal_score: (score * 10.0).round() / 10.0,
                    signal_reason: reasons.join(" · "),
                },
                score,
                group_key,
                sim_tokens,
            });
        }

        // 3. Gather WhatsApp attention candidates into the exact same pool!
        if let Ok((wa_cands, _)) =
            collect_whatsapp_attention_candidates(&self.conn, days, &affinities, &cross_contacts)
        {
            all_candidates.extend(wa_cands);
        }

        // 4. Greedy MMR selection (`lambda = 0.72`) ensures high relevance + sender/channel diversity.
        Ok(mmr_select_diverse(all_candidates, limit.clamp(1, 100), 0.72))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hawkes_intensity_spikes_on_active_burst_and_decays_over_time() {
        let now = 2_000_000;
        let fresh_burst = vec![now - 300, now - 900, now - 1800];
        let stale_single = vec![now - 10 * 86_400];
        let h_fresh = hawkes_thread_intensity(now, &fresh_burst, AttentionChannel::WhatsApp);
        let h_stale = hawkes_thread_intensity(now, &stale_single, AttentionChannel::WhatsApp);
        assert!(h_fresh > 2.0 && h_fresh <= 4.5, "got {h_fresh}");
        assert!(h_stale < 0.05, "stale WA burst must decay near zero: {h_stale}");
    }

    #[test]
    fn speech_act_distinguishes_urgent_requests_from_closings() {
        let closing = classify_speech_act_obligation("", "Thanks, got it!", false);
        assert!(closing.is_closing);
        assert!(closing.score < 0.15);

        let url_with_query = classify_speech_act_obligation(
            "",
            "https://www.youtube.com/live/r8nDp5oXC1Q?si=Lei6j3sbGvysycMl",
            false,
        );
        assert!(url_with_query.is_closing);
        assert!(url_with_query.score < 0.15);

        let ask = classify_speech_act_obligation(
            "Keytruda ICF",
            "Kindly share the form by tomorrow to avoid cancellation.",
            false,
        );
        assert!(!ask.is_closing);
        assert!(ask.has_deadline);
        assert!(ask.score >= 0.9);
    }

    #[test]
    fn mmr_diversifies_senders_while_preserving_top_signal() {
        let make = |id: &str, grp: &str, sc: f64, txt: &str| MmrCandidate {
            item: id.to_string(),
            score: sc,
            group_key: grp.to_string(),
            sim_tokens: extract_search_terms(txt),
        };
        let picked = mmr_select_diverse(
            vec![
                make("k1", "kiran@m.org", 14.0, "keytruda infusion form ticket 380"),
                make("k2", "kiran@m.org", 13.5, "keytruda infusion form ticket 380 reminder"),
                make("w1", "wa:aravind", 11.5, "meeting dinner reservation friday evening"),
            ],
            2,
            0.72,
        );
        assert_eq!(picked, vec!["k1", "w1"]);
    }

    #[test]
    fn cross_channel_digest_surfaces_wa_dm_while_filtering_self_closing_and_bystander_group() {
        use crate::db::MessageInput;
        use crate::policy::Sensitivity;

        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open(&dir.path().join("idx.db")).expect("open db");
        let now = unix_secs();

        db.upsert_messages_batch(&[
            // 1. Bilateral email needing reply
            MessageInput {
                id: "em-out".into(),
                connector: "email".into(),
                chat_or_folder: "Sent".into(),
                thread_id: "t-kiran".into(),
                sender: "Me <me@acme.org>".into(),
                recipients: vec!["kiran@partner.org".into()],
                subject: "Re: Protocol review".into(),
                sent_at: now - 3600 * 12,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Sending draft shortly.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em-in".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-kiran".into(),
                sender: "Kiran <kiran@partner.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Re: Protocol review".into(),
                sent_at: now - 1800,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Could you confirm the dosage table by tomorrow?".into(),
                attachments: vec![],
                archived: false,
            },
            // 2. Bilateral WhatsApp DM with a direct ask
            MessageInput {
                id: "wa-dm-me".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Aravind".into(),
                thread_id: "wa:919999000001@s.whatsapp.net".into(),
                sender: "Me".into(),
                recipients: vec!["Aravind".into()],
                subject: "WhatsApp: Aravind".into(),
                sent_at: now - 7200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Checking in on the release.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa-dm-in".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Aravind".into(),
                thread_id: "wa:919999000001@s.whatsapp.net".into(),
                sender: "Aravind".into(),
                recipients: vec![],
                subject: "WhatsApp: Aravind".into(),
                sent_at: now - 900,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Can you review the deployment checklist before 5pm?".into(),
                attachments: vec![],
                archived: false,
            },
            // 3. Pure closing WhatsApp DM (must NOT demand reply)
            MessageInput {
                id: "wa-close".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Neha".into(),
                thread_id: "wa:919999000002@s.whatsapp.net".into(),
                sender: "Neha".into(),
                recipients: vec![],
                subject: "WhatsApp: Neha".into(),
                sent_at: now - 600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Ok thanks!".into(),
                attachments: vec![],
                archived: false,
            },
            // 4. WhatsApp self-chat Command Centre (must be excluded)
            MessageInput {
                id: "wa-self".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Me (Self)".into(),
                thread_id: "wa:919999000000@s.whatsapp.net".into(),
                sender: "Me (Self)".into(),
                recipients: vec![],
                subject: "WhatsApp: Me (Self)".into(),
                sent_at: now - 300,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please check this?".into(),
                attachments: vec![],
                archived: false,
            },
            // 5. Bystander WhatsApp group chatter (no user participation)
            MessageInput {
                id: "wa-grp".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Apartment Updates".into(),
                thread_id: "wa:120363000001@g.us".into(),
                sender: "Neighbor".into(),
                recipients: vec![],
                subject: "WhatsApp Group: Apartment Updates".into(),
                sent_at: now - 500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Good morning everyone, water tanker arrived.".into(),
                attachments: vec![],
                archived: false,
            },
            // 6. Active bilateral WhatsApp project group (no urgent question, should appear in Active WhatsApp Signal)
            MessageInput {
                id: "wa-proj-me".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Design Sync".into(),
                thread_id: "wa:120363000002@g.us".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: "WhatsApp Group: Design Sync".into(),
                sent_at: now - 3600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Shared the v2 layout mockup.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa-proj-in".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Design Sync".into(),
                thread_id: "wa:120363000002@g.us".into(),
                sender: "Rohan".into(),
                recipients: vec![],
                subject: "WhatsApp Group: Design Sync".into(),
                sent_at: now - 400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Published the updated API contract spec for Monday integration."
                    .into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert batch");

        let digest = db.mail_digest("me@acme.org", 14, 6).expect("digest");
        assert!(digest.whatsapp_total >= 5);
        assert!(digest
            .awaiting_reply
            .iter()
            .any(|x| x.channel == "email" && x.thread_id == "t-kiran"));
        assert!(
            digest
                .awaiting_reply
                .iter()
                .any(|x| x.channel == "whatsapp" && x.thread_id == "wa:919999000001@s.whatsapp.net"),
            "got awaiting_reply: {:?}",
            digest.awaiting_reply
        );
        assert!(!digest
            .awaiting_reply
            .iter()
            .any(|x| x.thread_id == "wa:919999000002@s.whatsapp.net"));
        assert!(!digest
            .awaiting_reply
            .iter()
            .any(|x| x.thread_id == "wa:919999000000@s.whatsapp.net"));
        assert!(!digest
            .awaiting_reply
            .iter()
            .any(|x| x.thread_id == "wa:120363000001@g.us"));
        assert!(
            digest
                .wa_highlights
                .iter()
                .any(|h| h.thread_id == "wa:120363000002@g.us"),
            "expected Design Sync in wa_highlights: {:?}",
            digest.wa_highlights
        );
        // Active threads already surfaced in awaiting_reply are not duplicated into wa_highlights.
        assert!(!digest
            .wa_highlights
            .iter()
            .any(|h| h.thread_id == "wa:919999000001@s.whatsapp.net"));

        let md = digest.format_markdown();
        assert!(md.contains("[WA · "), "md was:\n{md}");
        assert!(md.contains("[Email · "), "md was:\n{md}");
        assert!(md.contains("Active WhatsApp Signal"));

        // Muting a WhatsApp chat removes it from cross-channel attention.
        db.record_mail_feedback(
            "wa:919999000001@s.whatsapp.net",
            false,
            10.0,
            Some("promo"),
            "tui_mute",
        )
        .expect("mute wa");
        let after_mute = db.mail_digest("me@acme.org", 14, 6).expect("digest after mute");
        assert!(
            !after_mute
                .awaiting_reply
                .iter()
                .any(|x| x.thread_id == "wa:919999000001@s.whatsapp.net")
        );
    }

    #[test]
    fn wa_archive_as_signal_prioritizes_archived_vips_over_unarchived_spam() {
        use crate::db::MessageInput;
        use crate::policy::Sensitivity;

        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open(&dir.path().join("idx.db")).expect("open db");
        let now = unix_secs();

        db.upsert_messages_batch(&[
            // Archived VIP #1: Family (bilateral)
            MessageInput {
                id: "arch-fam-me".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Mukta".into(),
                thread_id: "wa:910000000001@s.whatsapp.net".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 7200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Reached home safely?".into(),
                attachments: vec![],
                archived: true,
            },
            MessageInput {
                id: "arch-fam-in".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Mukta".into(),
                thread_id: "wa:910000000001@s.whatsapp.net".into(),
                sender: "Mukta".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Can you call after your meeting tomorrow?".into(),
                attachments: vec![],
                archived: true,
            },
            // Archived VIP #2: Clinic sending lab report image (bilateral)
            MessageInput {
                id: "arch-med-me".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "manipaloncology".into(),
                thread_id: "wa:910000000002@s.whatsapp.net".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 86_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please send the infusion report.".into(),
                attachments: vec![],
                archived: true,
            },
            MessageInput {
                id: "arch-med-img".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "manipaloncology".into(),
                thread_id: "wa:910000000002@s.whatsapp.net".into(),
                sender: "manipaloncology".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 1200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "[Image]".into(),
                attachments: vec![],
                archived: true,
            },
            // Unarchived inbox noise (1-way spam/welcome)
            MessageInput {
                id: "unarch-spam-1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Loan Offers".into(),
                thread_id: "wa:910000000099@s.whatsapp.net".into(),
                sender: "Loan Offers".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 300,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "WELCOME TO INSTANT CREDIT! Reply STOP to opt out.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "unarch-spam-2".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "Promo Alerts".into(),
                thread_id: "wa:910000000098@s.whatsapp.net".into(),
                sender: "Promo Alerts".into(),
                recipients: vec![],
                subject: String::new(),
                sent_at: now - 200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Flash sale live today only.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert");

        let digest = db.mail_digest("me@acme.org", 14, 6).expect("digest");
        assert!(
            digest
                .awaiting_reply
                .iter()
                .any(|x| x.thread_id == "wa:910000000001@s.whatsapp.net"
                    && x.signal_reason.contains("archived VIP")),
            "expected archived VIP Mukta in awaiting_reply: {:?}",
            digest.awaiting_reply
        );
        assert!(
            !digest
                .awaiting_reply
                .iter()
                .any(|x| x.thread_id == "wa:910000000099@s.whatsapp.net"
                    || x.thread_id == "wa:910000000098@s.whatsapp.net"),
            "unarchived spam must stay filtered: {:?}",
            digest.awaiting_reply
        );
        assert!(
            digest
                .wa_highlights
                .iter()
                .any(|h| h.thread_id == "wa:910000000002@s.whatsapp.net"),
            "expected archived clinic [Image] in wa_highlights: {:?}",
            digest.wa_highlights
        );
    }

    #[test]
    fn verifies_email_replies_across_split_threads_subject_prefixes_clock_skew_and_sent_drafts() {
        use crate::db::{DraftInput, MessageInput};
        use crate::policy::Sensitivity;

        let tmp = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open_with_key(&tmp.path().join("idx.db"), None).expect("open db");
        let now = unix_secs();

        db.upsert_messages_batch(&[
            // 1. Legacy `subj:icf` incoming message whose RFC Message-ID is referenced by Sent `thread_id`.
            MessageInput {
                id: "email:primary:OSNPR04MB9449@outlook.com".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:icf".into(),
                sender: "Kiran <kiran@clinic.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "icf".into(),
                sent_at: now - 7200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please share the infusion confirmation form urgently.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:primary:REPLY-ICF@icloud.com".into(),
                connector: "email".into(),
                chat_or_folder: "Sent Messages".into(),
                thread_id: "OSNPR04MB9449@outlook.com".into(),
                sender: "Me <me@acme.org>".into(),
                recipients: vec!["kiran@clinic.org".into()],
                subject: "Re: icf".into(),
                sent_at: now - 3600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Attached the filled form.".into(),
                attachments: vec!["scan.pdf".into()],
                archived: false,
            },
            // 2. Ticketing subject with `RE : [Ticket No:380] Re:` replied to (with slight clock skew),
            //    so the answered message is excluded.
            MessageInput {
                id: "email:primary:TICKET-OLD@outlook.com".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:re : [ticket no:380] re: order details".into(),
                sender: "Kiran <kiran@clinic.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "RE : [Ticket No:380] Re: Order Details".into(),
                sent_at: now - 5400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Can you confirm the order details today?".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:primary:TICKET-REPLY@icloud.com".into(),
                connector: "email".into(),
                chat_or_folder: "Sent Messages".into(),
                thread_id: "DIFFERENT-THREAD-ID@icloud.com".into(),
                sender: "Me <me@acme.org>".into(),
                recipients: vec!["kiran@clinic.org".into()],
                subject: "Re: [Ticket No:380] Order Details".into(),
                // 30s clock skew earlier than inbound Date header — still counts as replied!
                sent_at: now - 5430,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Confirmed!".into(),
                attachments: vec![],
                archived: false,
            },
            // 3. Thread that WAS replied to earlier, then received a BRAND-NEW follow-up hours later
            //    -> MUST re-open and appear in awaiting_reply!
            MessageInput {
                id: "email:primary:REOPEN-1@partner.org".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-reopen".into(),
                sender: "Priya <priya@partner.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Q4 Budget Review".into(),
                sent_at: now - 10_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Sending the draft budget.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:primary:REOPEN-MY-REPLY@icloud.com".into(),
                connector: "email".into(),
                chat_or_folder: "Sent Messages".into(),
                thread_id: "t-reopen".into(),
                sender: "Me <me@acme.org>".into(),
                recipients: vec!["priya@partner.org".into()],
                subject: "Re: Q4 Budget Review".into(),
                sent_at: now - 8000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Looks good, one question on Q4 travel.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:primary:REOPEN-2@partner.org".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-reopen".into(),
                sender: "Priya <priya@partner.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Re: Q4 Budget Review".into(),
                sent_at: now - 1200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Could you approve the updated travel line by EOD?".into(),
                attachments: vec![],
                archived: false,
            },
            // 4. Inbound email answered via a sent omafind draft before IMAP Sent sync arrives.
            MessageInput {
                id: "email:primary:DRAFT-ANSWERED@partner.org".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t-draft-answered".into(),
                sender: "Sam <sam@partner.org>".into(),
                recipients: vec!["me@acme.org".into()],
                subject: "Contract Signature Needed".into(),
                sent_at: now - 2400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please confirm once signed.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .expect("upsert");

        let draft = db
            .create_draft(
                &DraftInput {
                    connector: "email".into(),
                    to: vec!["sam@partner.org".into()],
                    cc: vec![],
                    subject: "Re: Contract Signature Needed".into(),
                    body: "Signed and attached.".into(),
                    attachments: vec![],
                    reply_to_message_id: Some("email:primary:DRAFT-ANSWERED@partner.org".into()),
                },
                3600,
            )
            .expect("create draft");
        db.mark_draft_sent(&draft.draft_id, "smtp-id-1")
            .expect("mark sent");

        let await_items = db
            .mail_awaiting_reply("me@acme.org", 14, 10)
            .expect("awaiting_reply");
        let digest = db.mail_digest("me@acme.org", 14, 10).expect("digest");

        for (label, list) in [("await_reply", &await_items), ("digest", &digest.awaiting_reply)] {
            assert!(
                !list.iter().any(|x| x.thread_id == "subj:icf"),
                "{label}: split-thread replied 'icf' must be excluded: {list:?}"
            );
            assert!(
                !list
                    .iter()
                    .any(|x| x.thread_id == "subj:re : [ticket no:380] re: order details"),
                "{label}: RE :-prefixed replied ticket must be excluded: {list:?}"
            );
            assert!(
                !list.iter().any(|x| x.thread_id == "t-draft-answered"),
                "{label}: email answered via sent omafind draft must be excluded: {list:?}"
            );
            assert!(
                list.iter().any(|x| x.thread_id == "t-reopen"),
                "{label}: reopened thread with newer inbound follow-up must surface: {list:?}"
            );
        }
    }

    #[test]
    fn sent_folder_avoids_false_substrings_and_vip_overrides_role_address_skip() {
        assert!(!is_sent_folder("Presentations"));
        assert!(!is_sent_folder("Essentials/Tax"));
        assert!(is_sent_folder("Sent"));
        assert!(is_sent_folder("Sent Messages"));
        assert!(is_sent_folder("[Gmail]/Sent Mail"));
        assert!(is_sent_folder("INBOX.Sent"));

        use crate::db::MessageInput;
        use crate::policy::Sensitivity;
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = IndexDb::open_with_key(&dir.path().join("vip.db"), None).expect("db");
        let now = unix_secs();
        db.upsert_messages_batch(&[MessageInput {
            id: "vip_role_1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-vip-role".into(),
            sender: "Billing Team <billing@hospital.example>".into(),
            recipients: vec!["me@acme.org".into()],
            subject: "Patient copay clearance needed".into(),
            sent_at: now - 1800,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Please reply with your updated approval code.".into(),
            attachments: vec![],
            archived: false,
        }])
        .expect("upsert");

        // Mark the role sender explicitly as VIP personal -> must surface in awaiting reply!
        db.record_mail_feedback(
            "billing@hospital.example",
            true,
            10.0,
            Some("personal"),
            "tui_vip",
        )
        .expect("vip");
        let waiting = db
            .mail_awaiting_reply("me@acme.org", 14, 10)
            .expect("awaiting");
        assert!(
            waiting.iter().any(|w| w.thread_id == "t-vip-role"),
            "VIP-overridden role address must not be skipped as automated: {waiting:?}"
        );
    }
}
