//! Unified cross-channel Contact & Entity Resolution across Email, WhatsApp, and user aliases.
//!
//! Materializes sender/chat identities into `contact_identities` (`<30ms` full rebuild on 5k+ msgs,
//! incremental on upsert) and clusters them into unified contacts via shared email local-parts,
//! compact name overlap, and `[contacts.aliases]`, with typo-tolerant Levenshtein matching.

use super::IndexDb;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactSummary {
    pub display_name: String,
    pub channels: Vec<String>,
    pub emails: Vec<String>,
    pub handles: Vec<String>,
    pub raw_senders: Vec<String>,
    pub aliases: Vec<String>,
    pub message_count: usize,
    pub last_seen: i64,
    pub match_score: f64,
}

#[derive(Debug, Clone)]
struct IdentityRow {
    connector: String,
    raw_value: String,
    display_name: String,
    email_addr: String,
    local_part: String,
    compact_key: String,
    msg_count: usize,
    last_seen: i64,
}

pub(crate) struct ParsedIdentity {
    pub display_name: String,
    pub email_addr: String,
    pub local_part: String,
    pub compact_key: String,
}

fn compact_alnum(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn clean_display_name(raw: &str) -> String {
    let normalized = raw
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    // Strip trailing WhatsApp LID/JID suffix like `alexrivera99 (100000000000001)`
    if let Some(paren) = normalized.rfind(" (") {
        if normalized.ends_with(')') {
            let inner = &normalized[paren + 2..normalized.len() - 1];
            if inner.len() >= 6 && inner.chars().all(|c| c.is_ascii_digit() || c == '+' || c == '@') {
                return normalized[..paren].trim().to_string();
            }
        }
    }
    normalized
}

fn is_generic_role_token(raw: &str) -> bool {
    let compact = compact_alnum(raw);
    if compact.is_empty() {
        return false;
    }
    if matches!(
        compact.as_str(),
        "noreply"
            | "donotreply"
            | "hello"
            | "hi"
            | "info"
            | "contact"
            | "support"
            | "help"
            | "helpdesk"
            | "service"
            | "services"
            | "customercare"
            | "customerservice"
            | "customersupport"
            | "sales"
            | "marketing"
            | "news"
            | "newsletter"
            | "newsletters"
            | "updates"
            | "update"
            | "notifications"
            | "notification"
            | "notify"
            | "alerts"
            | "alert"
            | "billing"
            | "invoice"
            | "invoices"
            | "payments"
            | "payment"
            | "receipt"
            | "receipts"
            | "orders"
            | "order"
            | "shipping"
            | "delivery"
            | "account"
            | "accounts"
            | "admin"
            | "administrator"
            | "team"
            | "community"
            | "events"
            | "event"
            | "mailer"
            | "mailerdaemon"
            | "mail"
            | "email"
            | "postmaster"
            | "daemon"
            | "bounce"
            | "bounces"
            | "feedback"
            | "csat"
            | "survey"
            | "surveys"
            | "nps"
            | "estatement"
            | "estatements"
            | "demand"
            | "security"
            | "verify"
            | "verification"
            | "auth"
            | "otp"
            | "automated"
            | "auto"
            | "reply"
            | "announcements"
            | "announcement"
            | "digest"
            | "concierge"
            | "care"
            | "careers"
            | "jobs"
            | "hr"
            | "recruiting"
            | "talent"
            | "press"
            | "media"
            | "legal"
            | "privacy"
            | "compliance"
            | "statements"
            | "statement"
            | "reports"
            | "report"
            | "system"
            | "bot"
            | "store"
            | "shop"
            | "reservations"
            | "booking"
            | "bookings"
            | "tickets"
            | "members"
            | "membership"
            | "rewards"
            | "offers"
            | "promo"
            | "promotions"
            | "storefront"
            | "communications"
            | "agreements"
            | "enquiries"
            | "inquiry"
            | "office"
            | "desk"
            | "welcome"
            | "onboarding"
            | "editors"
            | "editorial"
            | "webmaster"
            | "hostmaster"
            | "abuse"
            | "root"
    ) {
        return true;
    }
    compact.starts_with("noreply")
        || compact.ends_with("noreply")
        || compact.starts_with("donotreply")
        || compact.ends_with("donotreply")
        || compact.starts_with("mailerdaemon")
        || compact.starts_with("notifications")
        || compact.starts_with("newsletter")
        || compact.starts_with("custcomm")
        || compact.starts_with("customercomm")
}

/// Unwraps Apple Hide-My-Email (`<local>_at_<domain_parts>_<10alnum>_<8hex>@privaterelay.appleid.com`)
/// and DuckDuckGo (`<local>_at_<domain>_<user>@duck.com`) relay addresses into their real underlying
/// `local@domain` sender so classification and hygiene rules see the actual origin domain.
pub fn unwrap_privacy_relay_email(email: &str) -> Option<String> {
    let lower = email.trim().to_ascii_lowercase();
    if let Some(local_all) = lower.strip_suffix("@privaterelay.appleid.com") {
        let (orig_local, rest) = local_all.split_once("_at_")?;
        if orig_local.is_empty() || rest.is_empty() {
            return None;
        }
        let mut segs: Vec<&str> = rest.split('_').filter(|s| !s.is_empty()).collect();
        if segs.len() >= 4 {
            let last = segs[segs.len() - 1];
            let prev = segs[segs.len() - 2];
            let is_apple_tail = last.len() == 8
                && last.bytes().all(|b| b.is_ascii_hexdigit())
                && prev.len() == 10
                && prev.bytes().all(|b| b.is_ascii_alphanumeric());
            if is_apple_tail {
                segs.truncate(segs.len() - 2);
            }
        } else if segs.len() >= 3 {
            let last = segs[segs.len() - 1];
            if (last.len() == 8 && last.bytes().all(|b| b.is_ascii_hexdigit()))
                || (last.len() == 10
                    && last.bytes().all(|b| b.is_ascii_alphanumeric())
                    && last.bytes().any(|b| b.is_ascii_digit()))
            {
                segs.pop();
            }
        }
        if segs.len() >= 2 {
            return Some(format!("{orig_local}@{}", segs.join(".")));
        }
    }
    if let Some(local_all) = lower.strip_suffix("@duck.com") {
        let (orig_local, rest) = local_all.split_once("_at_")?;
        if let Some((dom, _user)) = rest.rsplit_once('_') {
            if !orig_local.is_empty() && dom.contains('.') {
                return Some(format!("{orig_local}@{dom}"));
            }
        }
    }
    None
}

fn is_relay_email(email: &str) -> bool {
    email.ends_with("privaterelay.appleid.com")
}

/// Multi-user platform notification/relay addresses (e.g. `notifications@github.com`,
/// `noreply@github.com`) send on behalf of thousands of unrelated humans with different
/// display names and must NEVER be unioned into one contact mega-cluster by email alone.
fn is_multi_user_platform_sender(email: &str) -> bool {
    let lower = email.trim().to_ascii_lowercase();
    if is_relay_email(&lower) {
        return true;
    }
    let Some((lp, _)) = lower.split_once('@') else {
        return false;
    };
    let compact = compact_alnum(lp);
    matches!(
        compact.as_str(),
        "notifications"
            | "notification"
            | "notify"
            | "noreply"
            | "donotreply"
            | "commentsnoreply"
            | "drivesharesnoreply"
            | "bounce"
            | "bounces"
            | "mailerdaemon"
            | "postmaster"
    )
}

fn email_domain(email: &str) -> Option<&str> {
    email.split_once('@').map(|(_, d)| d)
}

pub fn is_automated_email_address(email: &str) -> bool {
    let lower = email.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if is_relay_email(&lower) {
        return true;
    }
    lower
        .split_once('@')
        .is_some_and(|(lp, _)| is_generic_role_token(lp))
}

fn is_automated_identity(id: &IdentityRow) -> bool {
    if is_relay_email(&id.email_addr) {
        return true;
    }
    if !id.email_addr.is_empty()
        && (is_generic_role_token(&id.local_part) || is_generic_role_token(&id.compact_key))
    {
        return true;
    }
    false
}

pub(crate) fn parse_identity(raw: &str) -> ParsedIdentity {
    let trimmed = raw.trim();
    let mut email_addr = String::new();
    let mut display_name = String::new();

    if let (Some(lt), Some(gt)) = (trimmed.find('<'), trimmed.rfind('>')) {
        if gt > lt + 1 {
            let candidate = trimmed[lt + 1..gt].trim();
            if candidate.contains('@') {
                email_addr = candidate.to_ascii_lowercase();
                display_name = clean_display_name(&trimmed[..lt]);
            }
        }
    }

    if email_addr.is_empty() && trimmed.contains('@') && !trimmed.contains(' ') {
        email_addr = trimmed.to_ascii_lowercase();
    } else if email_addr.is_empty() {
        display_name = clean_display_name(trimmed);
    }

    let local_part = if let Some((lp, _)) = email_addr.split_once('@') {
        lp.to_ascii_lowercase()
    } else {
        compact_alnum(&display_name)
    };

    let compact_source = if !display_name.is_empty() {
        display_name.as_str()
    } else {
        local_part.as_str()
    };
    let compact_key = compact_alnum(compact_source);

    ParsedIdentity {
        display_name,
        email_addr,
        local_part,
        compact_key,
    }
}

/// Bounded Damerau-Levenshtein (Optimal String Alignment) distance where adjacent
/// character transpositions (`"alxe"` <-> `"alex"`) cost 1 instead of 2.
pub fn levenshtein_bounded(a: &str, b: &str, max_dist: usize) -> Option<usize> {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let (m, n) = (av.len(), bv.len());
    if m.abs_diff(n) > max_dist {
        return None;
    }
    if m == 0 {
        return Some(n);
    }
    if n == 0 {
        return Some(m);
    }
    let mut prev2 = vec![0usize; n + 1];
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        let mut row_min = curr[0];
        for j in 1..=n {
            let cost = usize::from(av[i - 1] != bv[j - 1]);
            let mut val = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && av[i - 1] == bv[j - 2] && av[i - 2] == bv[j - 1] {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
            row_min = row_min.min(val);
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut curr);
    }
    (prev[n] <= max_dist).then_some(prev[n])
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

fn is_noise_sender(raw_lower: &str) -> bool {
    raw_lower.is_empty()
        || raw_lower == "me"
        || raw_lower == "you"
        || raw_lower == "unknown"
        || raw_lower == "inbox"
        || raw_lower == "sent"
        || raw_lower == "archive"
        || raw_lower.starts_with("[gmail]/")
}

impl IndexDb {
    /// Rebuilds `contact_identities` from all indexed messages if empty or explicitly requested.
    pub fn rebuild_contact_identities(&mut self) -> Result<usize, String> {
        let rows: Vec<(String, String, i64, i64)> = {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT connector, sender, COUNT(*), MAX(sent_at)
                     FROM messages
                     WHERE TRIM(sender) != ''
                     GROUP BY connector, sender
                     UNION ALL
                     SELECT connector, chat_or_folder, COUNT(*), MAX(sent_at)
                     FROM messages
                     WHERE connector = 'whatsapp' AND TRIM(chat_or_folder) != ''
                     GROUP BY connector, chat_or_folder",
                )
                .map_err(|e| e.to_string())?;
            let mapped = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            mapped.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
        };

        let mut merged: HashMap<(String, String), (i64, i64)> = HashMap::new();
        for (conn, raw, cnt, ts) in rows {
            let clean = raw.trim().to_string();
            if is_noise_sender(&clean.to_ascii_lowercase()) {
                continue;
            }
            merged
                .entry((conn, clean))
                .and_modify(|(c, t)| {
                    *c = (*c).max(cnt);
                    *t = (*t).max(ts);
                })
                .or_insert((cnt, ts));
        }

        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM contact_identities", [])
            .map_err(|e| e.to_string())?;
        let mut inserted = 0usize;
        {
            let mut ins = tx
                .prepare(
                    "INSERT INTO contact_identities
                        (connector, raw_value, display_name, email_addr, local_part, compact_key, msg_count, last_seen)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                )
                .map_err(|e| e.to_string())?;
            for ((connector, raw_value), (cnt, ts)) in merged {
                let p = parse_identity(&raw_value);
                ins.execute(params![
                    connector,
                    raw_value,
                    p.display_name,
                    p.email_addr,
                    p.local_part,
                    p.compact_key,
                    cnt,
                    ts,
                ])
                .map_err(|e| e.to_string())?;
                inserted += 1;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(inserted)
    }

    pub fn ensure_contact_identities_populated(&mut self) -> Result<usize, String> {
        let existing: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM contact_identities", [], |r| r.get(0))
            .unwrap_or(0);
        if existing > 0 {
            return Ok(existing as usize);
        }
        let msg_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0))
            .unwrap_or(0);
        if msg_count == 0 {
            return Ok(0);
        }
        self.rebuild_contact_identities()
    }

    /// Resolves a free-form person/handle/alias query into unified cross-channel contact clusters.
    pub fn resolve_contacts(
        &self,
        query: &str,
        config_aliases: &HashMap<String, Vec<String>>,
        limit: usize,
    ) -> Result<Vec<ContactSummary>, String> {
        let clamped_limit = limit.clamp(1, 5000);
        let identities = self.load_all_contact_identities()?;
        if identities.is_empty() {
            return Ok(Vec::new());
        }

        let mut uf = UnionFind::new(identities.len());
        let mut by_email: HashMap<&str, usize> = HashMap::new();
        let mut by_local: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut by_compact: HashMap<&str, Vec<usize>> = HashMap::new();

        for (i, id) in identities.iter().enumerate() {
            if !id.email_addr.is_empty() && !is_multi_user_platform_sender(&id.email_addr) {
                if let Some(&prev) = by_email.get(id.email_addr.as_str()) {
                    uf.union(prev, i);
                } else {
                    by_email.insert(id.email_addr.as_str(), i);
                }
            }
            if id.local_part.len() >= 5
                && !is_generic_role_token(&id.local_part)
                && !is_relay_email(&id.email_addr)
            {
                by_local.entry(id.local_part.as_str()).or_default().push(i);
            }
            if id.compact_key.len() >= 5
                && !is_generic_role_token(&id.compact_key)
                && !is_relay_email(&id.email_addr)
            {
                by_compact.entry(id.compact_key.as_str()).or_default().push(i);
            }
        }

        // Cross-channel linking by exact local_part ONLY when at least one identity is non-email
        // (e.g., WhatsApp handle) and at most one distinct email domain shares that local_part
        // (prevents unrelated `alex@companyA` and `alex@companyB` from transitively chaining).
        for bucket in by_local.values() {
            if bucket.len() < 2 {
                continue;
            }
            let email_domains: HashSet<&str> = bucket
                .iter()
                .filter_map(|&idx| email_domain(&identities[idx].email_addr))
                .collect();
            let has_non_email = bucket.iter().any(|&idx| identities[idx].email_addr.is_empty());
            if has_non_email && email_domains.len() <= 1 {
                let first = bucket[0];
                for &other in &bucket[1..] {
                    uf.union(first, other);
                }
            }
        }

        // Link identities sharing an exact non-generic display-name compact_key, keeping
        // distinct automated/role senders at different email domains separate.
        for bucket in by_compact.values() {
            if bucket.len() < 2 {
                continue;
            }
            for a_pos in 0..bucket.len() {
                let i = bucket[a_pos];
                let a = &identities[i];
                for &j in &bucket[a_pos + 1..] {
                    let b = &identities[j];
                    let any_auto_diff_domain = (is_automated_identity(a)
                        || is_automated_identity(b))
                        && email_domain(&a.email_addr) != email_domain(&b.email_addr);
                    if !any_auto_diff_domain {
                        uf.union(i, j);
                    }
                }
            }
        }

        // O(N) prefix-bucket cross-channel linking: bucket identities by their 5-char prefix
        // so `alexrivera` (Email display) links with `alexrivera99` (WhatsApp handle) in <1ms
        // without falsely bridging distinct people sharing only a first name (`michael` !-> `michaelscott` + `michaelchen`).
        let mut prefix_buckets: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, id) in identities.iter().enumerate() {
            if is_automated_identity(id) || is_generic_role_token(&id.local_part) || is_generic_role_token(&id.compact_key) {
                continue;
            }
            for key in [id.compact_key.as_str(), id.local_part.as_str()] {
                if key.len() >= 5 && key.is_ascii() {
                    let bucket = prefix_buckets.entry(&key[..5]).or_default();
                    if bucket.last() != Some(&i) {
                        bucket.push(i);
                    }
                }
            }
        }
        for bucket in prefix_buckets.values() {
            if bucket.len() < 2 || bucket.len() > 64 {
                continue;
            }
            for &i in bucket {
                let a = &identities[i];
                if a.compact_key.len() < 6 {
                    continue;
                }
                for &j in bucket {
                    if i == j || a.connector == identities[j].connector {
                        continue;
                    }
                    let b = &identities[j];
                    let numeric_suffix_match = |longer: &str, base: &str| -> bool {
                        longer
                            .strip_prefix(base)
                            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()))
                    };
                    if numeric_suffix_match(&b.local_part, &a.compact_key)
                        || numeric_suffix_match(&b.compact_key, &a.compact_key)
                    {
                        uf.union(i, j);
                    }
                }
            }
        }

        // Apply user-configured `[contacts.aliases]` links first, then map to final union-find roots
        // so subsequent unions never orphan an earlier alias under a stale root.
        let mut pending_alias_links: Vec<(usize, String)> = Vec::new();
        for (alias, targets) in config_aliases {
            let mut matched_indices = Vec::new();
            for t in targets {
                let tc = compact_alnum(t);
                let tl = t.trim().to_ascii_lowercase();
                if tc.is_empty() {
                    continue;
                }
                for (i, id) in identities.iter().enumerate() {
                    if id.email_addr == tl
                        || id.local_part == tl
                        || id.compact_key == tc
                        || id.raw_value.to_ascii_lowercase().contains(&tl)
                    {
                        matched_indices.push(i);
                    }
                }
            }
            if let Some(&first) = matched_indices.first() {
                for &other in matched_indices.iter().skip(1) {
                    uf.union(first, other);
                }
                pending_alias_links.push((first, alias.clone()));
            }
        }
        let mut cluster_aliases: HashMap<usize, BTreeSet<String>> = HashMap::new();
        for (member_idx, alias) in pending_alias_links {
            let root = uf.find(member_idx);
            cluster_aliases.entry(root).or_default().insert(alias);
        }

        // Group rows by union-find root.
        let mut groups: HashMap<usize, Vec<&IdentityRow>> = HashMap::new();
        for (i, id) in identities.iter().enumerate() {
            let root = uf.find(i);
            groups.entry(root).or_default().push(id);
        }

        let q_trim = query.trim().to_ascii_lowercase();
        let q_compact = compact_alnum(&q_trim);
        let q_tokens: Vec<&str> = q_trim
            .split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.' && c != '_' && c != '-')
            .filter(|t| !t.is_empty())
            .collect();

        // Also check direct alias hit in config_aliases for scoring.
        let mut alias_boost_roots: HashSet<usize> = HashSet::new();
        if !q_trim.is_empty() {
            for (root, aliases) in &cluster_aliases {
                if aliases.iter().any(|a| {
                    let al = a.to_ascii_lowercase();
                    al == q_trim || compact_alnum(&al) == q_compact || q_tokens.contains(&al.as_str())
                }) {
                    alias_boost_roots.insert(*root);
                }
            }
        }

        let mut results = Vec::new();
        for (root, members) in groups {
            let mut channels = BTreeSet::new();
            let mut emails = BTreeSet::new();
            let mut handles = BTreeSet::new();
            let mut raw_senders = BTreeSet::new();
            let mut best_display = String::new();
            let mut msg_count = 0usize;
            let mut last_seen = 0i64;

            for m in &members {
                channels.insert(m.connector.clone());
                if !m.email_addr.is_empty() {
                    emails.insert(m.email_addr.clone());
                } else if !m.display_name.is_empty() {
                    handles.insert(m.display_name.clone());
                }
                raw_senders.insert(m.raw_value.clone());
                msg_count += m.msg_count;
                last_seen = last_seen.max(m.last_seen);
                if !m.display_name.is_empty() {
                    // Prefer human-readable multi-word display names over bare handles.
                    let is_better = best_display.is_empty()
                        || (m.display_name.contains(' ') && !best_display.contains(' '))
                        || (m.display_name.contains(' ') == best_display.contains(' ')
                            && m.display_name.len() > best_display.len());
                    if is_better {
                        best_display = m.display_name.clone();
                    }
                }
            }
            if best_display.is_empty() {
                best_display = emails
                    .iter()
                    .next()
                    .or_else(|| handles.iter().next())
                    .or_else(|| raw_senders.iter().next())
                    .cloned()
                    .unwrap_or_default();
            }

            let mut aliases: Vec<String> = cluster_aliases
                .get(&root)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            let is_self_cluster = members
                .iter()
                .any(|m| m.raw_value.eq_ignore_ascii_case("Me (Self)"));
            if is_self_cluster {
                for builtin in [
                    "myself",
                    "self",
                    "note to self",
                    "message yourself",
                    "saved messages",
                ] {
                    if !aliases.iter().any(|a| a.eq_ignore_ascii_case(builtin)) {
                        aliases.push(builtin.to_string());
                    }
                }
            }

            let is_automated = !channels.contains("whatsapp")
                && !is_self_cluster
                && aliases.is_empty()
                && members.iter().all(|m| is_automated_identity(m));

            let score = if q_trim.is_empty() {
                if is_automated {
                    1.0
                } else if channels.len() > 1 || is_self_cluster || !aliases.is_empty() {
                    3.0
                } else {
                    2.0
                }
            } else {
                score_contact_cluster(
                    &q_trim,
                    &q_compact,
                    &q_tokens,
                    &members,
                    &aliases,
                    alias_boost_roots.contains(&root),
                )
            };

            if score > 0.0 {
                results.push(ContactSummary {
                    display_name: best_display,
                    channels: channels.into_iter().collect(),
                    emails: emails.into_iter().collect(),
                    handles: handles.into_iter().collect(),
                    raw_senders: raw_senders.into_iter().collect(),
                    aliases,
                    message_count: msg_count,
                    last_seen,
                    match_score: score,
                });
            }
        }

        results.sort_by(|a, b| {
            b.match_score
                .partial_cmp(&a.match_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.last_seen.cmp(&a.last_seen))
                .then_with(|| b.message_count.cmp(&a.message_count))
        });
        results.truncate(clamped_limit);
        Ok(results)
    }

    fn load_all_contact_identities(&self) -> Result<Vec<IdentityRow>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT connector, raw_value, display_name, email_addr, local_part, compact_key, msg_count, last_seen
                 FROM contact_identities
                 ORDER BY last_seen DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                let raw_display: String = r.get(2)?;
                Ok(IdentityRow {
                    connector: r.get(0)?,
                    raw_value: r.get(1)?,
                    display_name: clean_display_name(&raw_display),
                    email_addr: r.get(3)?,
                    local_part: r.get(4)?,
                    compact_key: r.get(5)?,
                    msg_count: r.get::<_, i64>(6)?.max(0) as usize,
                    last_seen: r.get(7)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
    }
}

fn contains_word_token(hay_lower: &str, tok: &str) -> bool {
    hay_lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == tok)
}

fn score_contact_cluster(
    q_trim: &str,
    q_compact: &str,
    q_tokens: &[&str],
    members: &[&IdentityRow],
    aliases: &[String],
    alias_exact: bool,
) -> f64 {
    let mut best: f64 = if alias_exact { 10.0 } else { 0.0 };

    for a in aliases {
        let al = a.to_ascii_lowercase();
        if al == q_trim {
            best = best.max(10.0);
        } else if al.contains(q_trim) && q_trim.len() >= 3 {
            best = best.max(7.0);
        }
    }

    for m in members {
        let disp_l = m.display_name.to_ascii_lowercase();
        let raw_l = m.raw_value.to_ascii_lowercase();

        if m.email_addr == q_trim || disp_l == q_trim || m.local_part == q_trim {
            best = best.max(10.0);
            continue;
        }
        if !q_compact.is_empty() && q_compact.len() >= 4 {
            if m.compact_key == q_compact || m.local_part == q_compact {
                best = best.max(9.5);
                continue;
            }
            if m.compact_key.starts_with(q_compact) || m.local_part.starts_with(q_compact) {
                best = best.max(8.5);
                continue;
            }
            if m.compact_key.contains(q_compact) || m.local_part.contains(q_compact) {
                best = best.max(7.5);
                continue;
            }
        }
        if q_tokens.len() >= 2 {
            // Exact word-boundary match on all query tokens (e.g. `"tea group"` -> `"The Tea Group"`).
            if q_tokens
                .iter()
                .all(|tok| contains_word_token(&disp_l, tok) || contains_word_token(&raw_l, tok))
            {
                best = best.max(9.5);
                continue;
            }
            // Substring match ONLY when short <=3-char tokens still match whole words
            // (prevents `"tea group"` from matching `"teaching@group-prep.example"`).
            if q_tokens.iter().all(|tok| {
                if tok.len() <= 3 {
                    contains_word_token(&disp_l, tok) || contains_word_token(&raw_l, tok)
                } else {
                    disp_l.contains(tok) || raw_l.contains(tok)
                }
            }) {
                best = best.max(8.0);
                continue;
            }
        }
        if q_trim.len() >= 4 && (disp_l.contains(q_trim) || raw_l.contains(q_trim)) {
            best = best.max(7.0);
            continue;
        }
        if q_trim.len() == 3
            && (contains_word_token(&disp_l, q_trim) || contains_word_token(&raw_l, q_trim))
        {
            best = best.max(8.5);
            continue;
        }

        // Typo-tolerant Levenshtein fallback (e.g., `"alxe rivera"` -> `"alex rivera"`).
        if q_compact.len() >= 4 {
            let max_d = if q_compact.len() >= 6 { 2 } else { 1 };
            if !m.compact_key.is_empty() {
                if let Some(d) = levenshtein_bounded(q_compact, &m.compact_key, max_d) {
                    let s = 6.5 - (d as f64) * 1.2;
                    best = best.max(s);
                }
            }
            // Per-word fuzzy match for multi-word display names (`"alxe rivera"` vs `"alex rivera"`).
            if q_tokens.len() >= 2 && !disp_l.is_empty() {
                let d_words: Vec<&str> = disp_l.split_whitespace().collect();
                if d_words.len() >= q_tokens.len() {
                    let mut total_dist = 0usize;
                    let mut all_ok = true;
                    for qt in q_tokens {
                        let tol = if qt.len() >= 5 { 2 } else if qt.len() >= 3 { 1 } else { 0 };
                        if let Some(min_d) = d_words
                            .iter()
                            .filter_map(|dw| levenshtein_bounded(qt, dw, tol))
                            .min()
                        {
                            total_dist += min_d;
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && total_dist <= 2 {
                        best = best.max(6.8 - (total_dist as f64) * 1.0);
                    }
                }
            }
        }
    }

    best
}

fn account_label_from_message_id(connector: &str, id: &str) -> Option<String> {
    if connector == "whatsapp" {
        return Some("WhatsApp".to_string());
    }
    if connector != "email" {
        return None;
    }
    let rest = id.strip_prefix("email:")?;
    let acct = rest.split(':').next().unwrap_or("").trim();
    if acct.is_empty() {
        return Some("Email".to_string());
    }
    let low = acct.to_ascii_lowercase();
    if low == "primary" {
        Some("Primary Mail".to_string())
    } else if low.contains("gmail") {
        Some("Gmail".to_string())
    } else if low.contains("icloud") {
        Some("iCloud".to_string())
    } else {
        let mut chars = acct.chars();
        let label = match chars.next() {
            Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
            None => "Email".to_string(),
        };
        Some(label)
    }
}

impl IndexDb {
    /// Builds a unified cross-channel Contact Dossier linking inbound + outbound messages
    /// across Gmail, iCloud, and WhatsApp (matched directly by cluster `raw_senders` & `emails`),
    /// open awaiting-reply threads involving the contact, account provenance, and related local docs.
    pub fn contact_dossier(
        &self,
        raw_senders: &[String],
        emails: &[String],
        display_name: &str,
        user_email: &str,
        limit: usize,
    ) -> Result<super::ContactDossier, String> {
        use super::query::escape_like;
        use rusqlite::{params_from_iter, types::Value};

        let lim = limit.clamp(1, 30);
        let mut sender_keys: Vec<String> = Vec::new();
        let mut seen_sk: HashSet<String> = HashSet::new();
        for s in raw_senders.iter().chain(emails.iter()) {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            let low = trimmed.to_ascii_lowercase();
            if seen_sk.insert(low.clone()) {
                sender_keys.push(low);
            }
        }
        if sender_keys.is_empty() && !display_name.trim().is_empty() {
            sender_keys.push(display_name.trim().to_ascii_lowercase());
        }

        let mut email_needles: Vec<String> = Vec::new();
        let mut seen_em: HashSet<String> = HashSet::new();
        for e in emails {
            let low = e.trim().to_ascii_lowercase();
            if low.contains('@') && seen_em.insert(low.clone()) {
                email_needles.push(low);
            }
        }

        let mut recent_messages = Vec::new();
        if !sender_keys.is_empty() || !email_needles.is_empty() {
            let mut clauses: Vec<String> = Vec::new();
            let mut bind: Vec<Value> = Vec::new();
            for sk in sender_keys.iter().take(24) {
                clauses.push("LOWER(sender) = ? OR LOWER(chat_or_folder) = ?".to_string());
                bind.push(Value::Text(sk.clone()));
                bind.push(Value::Text(sk.clone()));
            }
            for em in email_needles.iter().take(8) {
                let pat = format!("%{}%", escape_like(em));
                clauses.push(
                    "(LOWER(sender) LIKE ? ESCAPE '\\' OR LOWER(recipients_json) LIKE ? ESCAPE '\\')"
                        .to_string(),
                );
                bind.push(Value::Text(pat.clone()));
                bind.push(Value::Text(pat));
            }
            bind.push(Value::Integer(lim as i64));

            let sql = format!(
                "SELECT id, connector, chat_or_folder, thread_id, sender, subject, sent_at,
                        sensitivity, body_text, attachments_json, archived, mail_category
                 FROM messages
                 WHERE ({})
                 ORDER BY sent_at DESC
                 LIMIT ?",
                clauses.join(" OR ")
            );
            let mut stmt = self.conn.prepare(&sql).map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params_from_iter(bind), |row| {
                    let body: String = row.get(8)?;
                    let att_json: String = row.get(9)?;
                    let attachments: Vec<String> =
                        serde_json::from_str(&att_json).unwrap_or_default();
                    let snippet: String = body.chars().take(240).collect();
                    Ok(super::MessageHit {
                        id: row.get(0)?,
                        connector: row.get(1)?,
                        chat_or_folder: row.get(2)?,
                        thread_id: row.get(3)?,
                        sender: row.get(4)?,
                        subject: row.get(5)?,
                        sent_at: row.get(6)?,
                        sensitivity: row.get(7)?,
                        snippet,
                        attachments,
                        score: 10.0,
                        archived: row.get::<_, i64>(10)? != 0,
                        mail_category: row.get(11)?,
                    })
                })
                .map_err(|e| e.to_string())?;
            for r in rows {
                recent_messages.push(r.map_err(|e| e.to_string())?);
            }
        }

        // Distinct accounts (iCloud / Gmail / WhatsApp) seen across recent messages.
        let mut accounts: Vec<String> = Vec::new();
        let mut seen_accts: HashSet<String> = HashSet::new();
        for m in &recent_messages {
            if let Some(lbl) = account_label_from_message_id(&m.connector, &m.id) {
                if seen_accts.insert(lbl.clone()) {
                    accounts.push(lbl);
                }
            }
        }

        // Surface any open awaiting-reply threads involving this contact (fast covering-index scan).
        let mut awaiting_reply = Vec::new();
        if let Ok(all_await) = self.unified_awaiting_reply(user_email, 30, 40) {
            let disp_low = display_name.trim().to_ascii_lowercase();
            for item in all_await {
                let s_low = item.sender.to_ascii_lowercase();
                let subj_low = item.subject.to_ascii_lowercase();
                let matched = sender_keys
                    .iter()
                    .any(|k| s_low == *k || subj_low == *k || s_low.contains(k.as_str()))
                    || email_needles.iter().any(|e| s_low.contains(e.as_str()))
                    || (disp_low.len() >= 4
                        && (s_low.contains(&disp_low) || subj_low.contains(&disp_low)));
                if matched {
                    awaiting_reply.push(item);
                    if awaiting_reply.len() >= 4 {
                        break;
                    }
                }
            }
        }

        // Surface up to 4 local documents mentioning this contact's name or email.
        let mut related_docs = Vec::new();
        let doc_query = if display_name.trim().len() >= 4
            && !display_name.trim().eq_ignore_ascii_case("me (self)")
        {
            Some(display_name.trim().to_string())
        } else {
            email_needles.first().cloned()
        };
        if let Some(dq) = doc_query {
            if let Ok(docs) = self.search_documents(&dq, None, None, true, 4) {
                related_docs = docs;
            }
        }

        Ok(super::ContactDossier {
            accounts,
            awaiting_reply,
            recent_messages,
            related_docs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::MessageInput;
    use crate::policy::Sensitivity;

    #[test]
    fn clusters_email_and_whatsapp_and_matches_typos_and_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("contacts.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "em1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_em1".into(),
                sender: "Alex Rivera <alexrivera99@example.com>".into(),
                recipients: vec![],
                subject: "Reports".into(),
                sent_at: 1000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Attached reports.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "alexrivera99 (100000000000001)".into(),
                thread_id: "t_wa1".into(),
                sender: "alexrivera99".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 2000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Reached safely".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa_tea".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "t_tea".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 3000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "I'll give it a listen".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_spam".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_spam".into(),
                sender: "Prep Teaching Exams <teaching@group-prep.example>".into(),
                recipients: vec![],
                subject: "Teaching exams".into(),
                sent_at: 2500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Career in teaching".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let mut aliases = HashMap::new();
        aliases.insert("father".into(), vec!["Alex Rivera".into()]);

        // Spaced name resolves BOTH Email and WhatsApp in one cluster!
        let hits = db.resolve_contacts("alex rivera", &aliases, 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].display_name, "Alex Rivera");
        assert!(hits[0].channels.contains(&"email".to_string()));
        assert!(hits[0].channels.contains(&"whatsapp".to_string()));
        assert!(hits[0].raw_senders.len() >= 2);

        // Typo `"alxe rivera"` still resolves the exact same contact!
        let typo = db.resolve_contacts("alxe rivera", &aliases, 5).unwrap();
        assert_eq!(typo.len(), 1);
        assert_eq!(typo[0].display_name, "Alex Rivera");

        // User-configured alias `"father"` resolves both channels!
        let rel = db.resolve_contacts("father", &aliases, 5).unwrap();
        assert_eq!(rel.len(), 1);
        assert_eq!(rel[0].display_name, "Alex Rivera");

        // `"tea group"` must match `"The Tea Group"` and NEVER false-match `"teaching@group-prep.example"`.
        let tea = db.resolve_contacts("tea group", &aliases, 5).unwrap();
        assert_eq!(tea.len(), 1);
        assert_eq!(tea[0].display_name, "The Tea Group");

        // Verify read-only WAL connection runs list_drafts + resolve_contacts + search without write locks.
        let ro = IndexDb::open_readonly_with_key(&db_path, None).unwrap();
        assert!(ro.list_drafts(false).unwrap().is_empty());
        let ro_hits = ro.resolve_contacts("alex rivera", &aliases, 5).unwrap();
        assert_eq!(ro_hits.len(), 1);
        let ro_msgs = ro
            .search_messages_by_senders(&ro_hits[0].raw_senders, None, true, 10)
            .unwrap();
        assert_eq!(ro_msgs.len(), 2);

        // Distinct people sharing a first name must NEVER transitively merge via a bare first-name WA handle!
        db.upsert_messages_batch(&[
            MessageInput {
                id: "em_m1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_m1".into(),
                sender: "Michael Scott <mscott@dunder.example>".into(),
                recipients: vec![],
                subject: "Paper".into(),
                sent_at: 4000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Order details".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_m2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_m2".into(),
                sender: "Michael Chen <mchen@lab.example>".into(),
                recipients: vec![],
                subject: "Lab".into(),
                sent_at: 4100,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Lab notes".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "wa_m3".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "michael".into(),
                thread_id: "wa:m3".into(),
                sender: "michael".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 4200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Hey".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let scott = db.resolve_contacts("michael scott", &aliases, 5).unwrap();
        assert!(!scott.is_empty());
        assert_eq!(scott[0].display_name, "Michael Scott");
        assert!(!scott[0].emails.contains(&"mchen@lab.example".to_string()));
    }

    #[test]
    fn merges_split_lid_threads_and_resolves_myself_to_self_chat() {
        let tmp = std::env::temp_dir().join(format!(
            "omafind_self_merge_test_{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let mut db = IndexDb::open_with_key(&tmp, None).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "whatsapp:277068541632594@lid:MSG1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "277068541632594".into(),
                thread_id: "wa:277068541632594@lid".into(),
                sender: "Me".into(),
                recipients: vec!["277068541632594@lid".into()],
                subject: String::new(),
                sent_at: 1000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Hello world".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "whatsapp:919800000001@s.whatsapp.net:MSG0".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "919800000001".into(),
                thread_id: "wa:919800000001@s.whatsapp.net".into(),
                sender: "Me".into(),
                recipients: vec!["919800000001@s.whatsapp.net".into()],
                subject: String::new(),
                sent_at: 900,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Earlier self note".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "whatsapp:277068541632594@lid:MSG0".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "277068541632594".into(),
                thread_id: "wa:277068541632594@lid".into(),
                sender: "Me".into(),
                recipients: vec!["277068541632594@lid".into()],
                subject: String::new(),
                sent_at: 900,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Earlier self note".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let moved = db
            .merge_connector_thread_alias(
                "whatsapp",
                "wa:277068541632594@lid",
                "wa:919800000001@s.whatsapp.net",
            )
            .unwrap();
        assert_eq!(moved, 2); // 1 deduped + 1 migrated

        let relabeled = db
            .update_connector_thread_label(
                "whatsapp",
                "wa:919800000001@s.whatsapp.net",
                "Me (Self)",
            )
            .unwrap();
        assert_eq!(relabeled, 2);

        let thread = db
            .get_thread("wa:919800000001@s.whatsapp.net", true, 10)
            .unwrap();
        assert_eq!(thread.len(), 2);
        assert!(thread.iter().all(|m| m.chat_or_folder == "Me (Self)"));
        assert!(db
            .get_thread("wa:277068541632594@lid", true, 10)
            .unwrap()
            .is_empty());

        let aliases = HashMap::new();
        let resolved = db.resolve_contacts("myself", &aliases, 5).unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].display_name, "Me (Self)");
        let msgs = db
            .search_messages_by_senders(&resolved[0].raw_senders, Some("whatsapp"), true, 10)
            .unwrap();
        assert_eq!(msgs.len(), 1); // deduplicated latest-per-thread
        assert_eq!(msgs[0].chat_or_folder, "Me (Self)");

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn never_mega_clusters_generic_noreply_senders_and_sanitizes_multiline_names() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("noreply.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "em_a".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_a".into(),
                sender: "\"MicroMasters® Program in Data, \r\n Economics, and Design of Policy\" <no-reply@edx.example>".into(),
                recipients: vec![],
                subject: "Welcome".into(),
                sent_at: 1000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Course updates".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_b".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_b".into(),
                sender: "Acme Corp <no-reply@acme.example>".into(),
                recipients: vec![],
                subject: "Invoice".into(),
                sent_at: 2000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Receipt".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_c".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_c".into(),
                sender: "Newsletter <hello@newsletter.example>".into(),
                recipients: vec![],
                subject: "Weekly".into(),
                sent_at: 3000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Digest".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_human".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t_h".into(),
                sender: "Priya Sharma <priya.sharma@studio.example>".into(),
                recipients: vec![],
                subject: "Design review".into(),
                sent_at: 2500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Notes attached".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let aliases = HashMap::new();
        let all = db.resolve_contacts("", &aliases, 50).unwrap();
        assert_eq!(all.len(), 4, "unrelated no-reply/hello senders must remain distinct");

        // Real named personal contact should outrank automated bots on empty query.
        assert_eq!(all[0].display_name, "Priya Sharma");

        let edx = all.iter().find(|c| c.emails.contains(&"no-reply@edx.example".to_string())).unwrap();
        assert!(!edx.display_name.contains('\r') && !edx.display_name.contains('\n'));
        assert_eq!(
            edx.display_name,
            "MicroMasters® Program in Data, Economics, and Design of Policy"
        );
        assert_eq!(edx.emails, vec!["no-reply@edx.example"]);
    }

    #[test]
    fn contact_dossier_links_inbound_outbound_docs_and_db_compacts_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("dossier.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        let chunks = vec![crate::chunker::ChunkInput {
            chunk_index: 0,
            start_line: 1,
            end_line: 3,
            text: "Contract notes reviewed with Priya Sharma for Q4 delivery.".into(),
        }];
        db.upsert_document(&crate::db::DocumentUpsert {
            path: "/ws/priya_contract.md",
            source_type: "markdown",
            sensitivity: Sensitivity::Workspace,
            title: "Priya Contract",
            mtime_ns: 1_796_900_000_000_000_000,
            size_bytes: 60,
            content_hash: "h1",
            chunks: &chunks,
        })
        .unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "email:gmail:m_in".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "thr_priya".into(),
                sender: "Priya Sharma <priya@studio.example>".into(),
                recipients: vec!["me@example.com".into()],
                subject: "Contract question".into(),
                sent_at: 1_796_800_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Can you confirm the start date?".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "email:primary:m_out".into(),
                connector: "email".into(),
                chat_or_folder: "Sent Messages".into(),
                thread_id: "thr_priya_out".into(),
                sender: "Me <me@example.com>".into(),
                recipients: vec!["Priya Sharma <priya@studio.example>".into()],
                subject: "Following up".into(),
                sent_at: 1_796_850_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Sent the draft over.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let dos = db
            .contact_dossier(
                &["Priya Sharma <priya@studio.example>".into()],
                &["priya@studio.example".into()],
                "Priya Sharma",
                "me@example.com",
                10,
            )
            .unwrap();
        assert_eq!(dos.recent_messages.len(), 2, "must match both inbound and outbound");
        assert!(dos.accounts.contains(&"Gmail".to_string()));
        assert!(dos.accounts.contains(&"Primary Mail".to_string()));
        assert_eq!(dos.related_docs.len(), 1);
        assert!(dos.related_docs[0].path.ends_with("priya_contract.md"));

        let stats = db.compact_database(Some(&db_path), true).unwrap();
        assert!(stats.fts_optimized);
        assert!(stats.full_vacuum);
        assert_eq!(stats.auto_vacuum_mode, 2);
    }

    #[test]
    fn github_notifications_never_mega_cluster_or_bridge_human_email() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("gh_cluster.db");
        let mut db = IndexDb::open_with_key(&db_path, None).unwrap();

        db.upsert_messages_batch(&[
            MessageInput {
                id: "gh1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t1".into(),
                sender: "Alex Rivera <notifications@github.com>".into(),
                recipients: vec![],
                subject: "PR #1".into(),
                sent_at: 1_796_000_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "merged".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "gh2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t2".into(),
                sender: "Kenji <notifications@github.com>".into(),
                recipients: vec![],
                subject: "PR #2".into(),
                sent_at: 1_796_000_100,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "review".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "gh3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t3".into(),
                sender: "$yscall <notifications@github.com>".into(),
                recipients: vec![],
                subject: "PR #3".into(),
                sent_at: 1_796_000_200,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "patch".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "me1".into(),
                connector: "email".into(),
                chat_or_folder: "Sent".into(),
                thread_id: "t4".into(),
                sender: "Alex Rivera <alex.rivera@example.com>".into(),
                recipients: vec![],
                subject: "Hi".into(),
                sent_at: 1_796_000_300,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "hello".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "ken1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t5".into(),
                sender: "The Ken <info@the-ken.com>".into(),
                recipients: vec![],
                subject: "Daily Story".into(),
                sent_at: 1_796_000_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "insights".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "ken2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "t6".into(),
                sender: "Inciting Incident by The Ken <info@the-ken.com>".into(),
                recipients: vec![],
                subject: "Newsletter".into(),
                sent_at: 1_796_000_500,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "deep dive".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

        let ken_hits = db.resolve_contacts("Ken", &HashMap::new(), 5).unwrap();
        assert!(!ken_hits.is_empty());
        assert_eq!(ken_hits[0].emails, vec!["info@the-ken.com"]);
        assert_eq!(ken_hits[0].raw_senders.len(), 2);

        let all = db.resolve_contacts("", &HashMap::new(), 20).unwrap();
        let human_me = all
            .iter()
            .find(|c| c.emails.contains(&"alex.rivera@example.com".to_string()))
            .unwrap();
        assert!(
            !human_me.emails.contains(&"notifications@github.com".to_string()),
            "human email must never merge with notifications@github.com: {:?}",
            human_me.emails
        );
        assert!(
            !human_me
                .raw_senders
                .iter()
                .any(|s| s.contains("$yscall")),
            "unrelated GitHub users must never mega-cluster"
        );
    }
}
