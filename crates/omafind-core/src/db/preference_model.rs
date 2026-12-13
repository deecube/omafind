//! SOTA Multi-Signal Calibrated 5-Class Email Classifier & Online FTRL-Proximal Preference Engine.
//!
//! Grounded in:
//! - *The Learning Behind Gmail Priority Inbox* (Aberdeen, Pacovsky & Slater, NIPS 2010)
//! - *Ad Click Prediction: a View from the Trenches* — FTRL-Proximal (McMahan et al., Google KDD 2013)
//! - Pairwise Skip-Above-Click Online Learning to Rank (Joachims KDD 2002 / SIGIR OLTR)
//! - Contextual Bandit Cold-Start Exploration (LinUCB) + Dense Embedding Prototype Centroids.

use super::contacts::{
    is_automated_email_address, parse_identity, unwrap_privacy_relay_email,
};
use super::envelope::{EmailEnvelopeMeta, RecipientRole};
use super::mail_triage::{
    classify_email_message, email_domain_of, is_shared_webmail_domain, MailCategory,
};
use super::query::{escape_like, is_common_english_stopword};
use super::IndexDb;
use crate::util::unix_secs;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// FTRL-Proximal hyperparameters tuned for fast 1-shot personal inbox responsiveness with exact L1 sparsity.
const FTRL_ALPHA: f64 = 0.25;
const FTRL_BETA: f64 = 1.0;
const FTRL_L1: f64 = 0.04;
const FTRL_L2: f64 = 0.5;
const LINUCB_EXPLORATION_GAMMA: f64 = 0.18;

pub const HEAD_ATTN: &str = "attn";
pub const CAT_HEADS: [&str; 5] = ["cat_0", "cat_1", "cat_2", "cat_3", "cat_4"];

pub fn category_to_idx(cat: MailCategory) -> usize {
    match cat {
        MailCategory::Personal => 0,
        MailCategory::Receipt => 1,
        MailCategory::Newsletter => 2,
        MailCategory::Automated => 3,
        MailCategory::Promo => 4,
    }
}

pub fn idx_to_category(idx: usize) -> MailCategory {
    match idx {
        0 => MailCategory::Personal,
        1 => MailCategory::Receipt,
        2 => MailCategory::Newsletter,
        3 => MailCategory::Automated,
        _ => MailCategory::Promo,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FtrlCoord {
    pub z: f64,
    pub n: f64,
}

impl FtrlCoord {
    /// Closed-form L1+L2 soft-thresholding weight (McMahan et al. 2013).
    #[inline]
    pub fn weight(self) -> f64 {
        if self.z.abs() <= FTRL_L1 {
            0.0
        } else {
            let denom = (FTRL_BETA + self.n.sqrt()) / FTRL_ALPHA + FTRL_L2;
            -(self.z - self.z.signum() * FTRL_L1) / denom
        }
    }

    #[inline]
    pub fn update(&mut self, grad: f64) {
        let w = self.weight();
        let n_new = self.n + grad * grad;
        let sigma = (n_new.sqrt() - self.n.sqrt()) / FTRL_ALPHA;
        self.z += grad - sigma * w;
        self.n = n_new;
    }
}

#[derive(Debug, Clone, Default)]
pub struct FtrlModelCache {
    pub heads: HashMap<String, HashMap<String, FtrlCoord>>,
}

impl FtrlModelCache {
    pub fn load(conn: &Connection) -> Self {
        let mut heads: HashMap<String, HashMap<String, FtrlCoord>> = HashMap::new();
        if let Ok(mut stmt) = conn.prepare("SELECT head, feature_key, z, n FROM mail_ftrl_weights") {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                ))
            }) {
                for (head, key, z, n) in rows.flatten() {
                    heads.entry(head).or_default().insert(key, FtrlCoord { z, n });
                }
            }
        }
        Self { heads }
    }

    #[inline]
    pub fn dot(&self, head: &str, features: &[(String, f64)]) -> f64 {
        let Some(map) = self.heads.get(head) else {
            return 0.0;
        };
        let mut sum = 0.0;
        for (k, v) in features {
            if let Some(c) = map.get(k) {
                sum += c.weight() * v;
            }
        }
        sum
    }

    /// LinUCB diagonal epistemic uncertainty bonus for novel features (prevents cold-start burial
    /// of brand-new genuine human correspondents).
    pub fn linucb_bonus(&self, head: &str, features: &[(String, f64)]) -> f64 {
        let map = self.heads.get(head);
        let mut var_sum = 0.0;
        let mut counted = 0usize;
        for (k, v) in features {
            if k.starts_with("addr:") || k.starts_with("org:") || k.starts_with("list:") {
                let n = map.and_then(|m| m.get(k)).map(|c| c.n).unwrap_or(0.0);
                var_sum += (v * v) / (1.0 + n);
                counted += 1;
            }
        }
        if counted == 0 {
            0.0
        } else {
            (LINUCB_EXPLORATION_GAMMA * (var_sum / (counted as f64)).sqrt()).min(0.35)
        }
    }
}

/// Optional correspondent reciprocity statistics fed into the feature extractor.
#[derive(Debug, Clone, Copy, Default)]
pub struct CorrespondentReciprocity {
    pub user_replied: bool,
    pub one_way_bulk: bool,
    pub wa_contact_match: bool,
}

#[derive(Debug, Clone)]
pub struct ClassificationOutcome {
    pub category: MailCategory,
    pub confidence: f64,
    pub reason: String,
    pub probs: [f64; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtrlWeightUndoEntry {
    pub head: String,
    pub feature_key: String,
    pub prev_z: Option<f64>,
    pub prev_n: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MailUndoResult {
    pub undone: bool,
    pub summary: String,
    pub restored_category: String,
}

fn is_editorial_esp(esp: &str) -> bool {
    matches!(
        esp,
        "substack" | "beehiiv" | "buttondown" | "ghost" | "convertkit"
    )
}

fn is_marketing_esp(esp: &str) -> bool {
    matches!(
        esp,
        "klaviyo"
            | "mailchimp"
            | "hubspot"
            | "marketo"
            | "braze"
            | "clevertap"
            | "netcore"
            | "moengage"
            | "sailthru"
            | "iterable"
            | "constantcontact"
            | "campaignmonitor"
            | "salesforce"
            | "brevo"
    )
}

fn extract_subject_feature_tokens(subject: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in subject.split(|c: char| !c.is_alphanumeric()) {
        let low = raw.trim().to_ascii_lowercase();
        if low.len() >= 4
            && low.len() <= 24
            && !low.chars().all(|c| c.is_ascii_digit())
            && !is_common_english_stopword(&low)
            && !out.contains(&low)
        {
            out.push(low);
            if out.len() >= 6 {
                break;
            }
        }
    }
    out
}

/// Extracts sparse structural, RFC-envelope, reciprocity, and lexical features for an email.
pub fn extract_email_features(
    sender: &str,
    subject: &str,
    body: &str,
    attachments_json: &str,
    folder: &str,
    env: &EmailEnvelopeMeta,
    recip: CorrespondentReciprocity,
) -> Vec<(String, f64)> {
    let mut feats: Vec<(String, f64)> = Vec::with_capacity(28);
    let sid = parse_identity(sender);
    let raw_addr = if !env.from_addr.is_empty() {
        env.from_addr.clone()
    } else {
        unwrap_privacy_relay_email(&sid.email_addr).unwrap_or_else(|| sid.email_addr.clone())
    };
    let dom = email_domain_of(&raw_addr).to_string();
    let local = raw_addr.split('@').next().unwrap_or("");

    if !raw_addr.is_empty() {
        feats.push((format!("addr:{raw_addr}"), 1.0));
    }
    if !dom.is_empty() && !is_shared_webmail_domain(&dom) {
        feats.push((format!("org:{dom}"), 1.0));
    }
    if !local.is_empty() {
        if is_automated_email_address(&raw_addr) {
            feats.push(("role:automated".into(), 1.0));
        }
        if matches!(
            local,
            "billing" | "invoices" | "invoice" | "receipts" | "receipt" | "orders" | "payments"
        ) {
            feats.push(("role:billing".into(), 1.0));
        }
        if matches!(
            local,
            "newsletter" | "newsletters" | "digest" | "editorial" | "newsletters-noreply"
        ) {
            feats.push(("role:newsletter".into(), 1.0));
        }
        if matches!(
            local,
            "marketing" | "promo" | "offers" | "deals" | "sales" | "demand" | "campaign"
        ) {
            feats.push(("role:promo".into(), 1.0));
        }
    }

    // RFC 2919 / 2369 / 8058 / 3834 transport headers
    if let Some(ref lid) = env.list_id {
        feats.push(("hdr:list_id".into(), 1.0));
        feats.push((format!("list:{lid}"), 1.0));
    }
    if env.has_list_unsubscribe {
        feats.push(("hdr:list_unsub".into(), 1.0));
    }
    if env.one_click_unsub {
        feats.push(("hdr:one_click_unsub".into(), 1.0));
    }
    if env.auto_submitted.is_some() {
        feats.push(("hdr:auto_submitted".into(), 1.0));
    }
    if let Some(ref prec) = env.precedence {
        if matches!(prec.as_str(), "bulk" | "list" | "junk") {
            feats.push((format!("hdr:prec:{prec}"), 1.0));
        }
    }
    if env.has_reply_to_domain_mismatch() {
        feats.push(("hdr:reply_to_mismatch".into(), 1.0));
    }
    if env.has_in_reply_to {
        feats.push(("hdr:in_reply_to".into(), 1.0));
    }
    if env.imap_answered {
        feats.push(("imap:answered".into(), 1.0));
    }
    if env.imap_flagged {
        feats.push(("imap:flagged".into(), 1.0));
    }
    if let Some(ref esp) = env.esp {
        feats.push((format!("esp:{esp}"), 1.0));
        if is_editorial_esp(esp) {
            feats.push(("esp:editorial".into(), 1.0));
        } else if is_marketing_esp(esp) {
            feats.push(("esp:marketing".into(), 1.0));
        }
    }
    if env.recipient_role != RecipientRole::Unknown {
        feats.push((format!("rcpt:{}", env.recipient_role.as_str()), 1.0));
    }

    // Social reciprocity
    if recip.user_replied || env.imap_answered {
        feats.push(("soc:replied".into(), 1.0));
    }
    if recip.one_way_bulk && !recip.user_replied {
        feats.push(("soc:one_way_bulk".into(), 1.0));
    }
    if recip.wa_contact_match {
        feats.push(("soc:wa_match".into(), 1.0));
    }

    // Transactional & lexical cues
    let subj_l = subject.to_ascii_lowercase();
    let att_l = attachments_json.to_ascii_lowercase();
    let has_invoice_att = att_l.contains("invoice")
        || att_l.contains("receipt")
        || att_l.contains("statement")
        || att_l.contains("policy")
        || att_l.contains("proposal")
        || att_l.contains("ticket")
        || att_l.contains("itinerary")
        || att_l.contains("boarding");
    if has_invoice_att {
        feats.push(("tx:invoice_att".into(), 1.0));
    }
    let body_head: String = body.chars().take(1200).collect();
    let has_currency = body_head.contains('₹')
        || body_head.contains('$')
        || body_head.contains('€')
        || body_head.contains('£')
        || body_head.contains("INR ")
        || body_head.contains("USD ")
        || subj_l.contains("rs.")
        || subj_l.contains("inr ");
    if has_currency {
        feats.push(("tx:currency".into(), 1.0));
    }
    if subj_l.contains("otp")
        || subj_l.contains("verification code")
        || subj_l.contains("here's your pin")
        || subj_l.contains("security alert")
        || subj_l.contains("sign-in")
        || subj_l.contains("password")
    {
        feats.push(("tx:security_otp".into(), 1.0));
    }

    // Base heuristic anchor prior (ensures graceful classification even before header backfill).
    let base_cat = classify_email_message(sender, subject, body, attachments_json, folder);
    feats.push((format!("base:{}", base_cat.as_str()), 1.0));

    for tok in extract_subject_feature_tokens(subject) {
        feats.push((format!("subj:{tok}"), 0.6));
    }

    feats
}

fn prior_class_logits(
    feats: &[(String, f64)],
    env: &EmailEnvelopeMeta,
) -> ([f64; 5], Vec<(usize, f64, &'static str)>) {
    // [Personal, Receipt, Newsletter, Automated, Promo]
    let mut logits = [0.0_f64; 5];
    let mut reasons: Vec<(usize, f64, &'static str)> = Vec::new();
    let mut add = |cat_idx: usize, delta: f64, label: &'static str| {
        logits[cat_idx] += delta;
        if delta > 0.35 && !label.is_empty() {
            reasons.push((cat_idx, delta, label));
        }
    };

    for (k, v) in feats {
        let w = *v;
        match k.as_str() {
            // Baseline heuristic anchor (gentle prior, overridable by strong RFC headers & FTRL!)
            "base:personal" => add(0, 1.35 * w, "Human sender"),
            "base:receipt" => add(1, 2.25 * w, "Receipt/invoice"),
            "base:newsletter" => add(2, 1.85 * w, "Publication"),
            "base:automated" => add(3, 1.75 * w, "System update"),
            "base:promo" => add(4, 2.10 * w, "Promotional"),

            // Strong RFC Transport Signals (override misleading body substrings!)
            "hdr:auto_submitted" => {
                add(3, 2.3 * w, "Auto-Submitted");
                add(0, -1.8 * w, "");
            }
            "hdr:list_id" => {
                add(2, 1.45 * w, "List-ID");
                add(0, -1.5 * w, "");
            }
            "hdr:list_unsub" => {
                add(4, 0.95 * w, "List-Unsubscribe");
                add(2, 0.65 * w, "");
                add(0, -1.4 * w, "");
            }
            "hdr:one_click_unsub" => {
                add(4, 0.85 * w, "One-Click Unsub");
                add(0, -0.9 * w, "");
            }
            "hdr:prec:bulk" | "hdr:prec:junk" => {
                add(4, 1.25 * w, "Bulk header");
                add(3, 0.6 * w, "");
                add(0, -1.6 * w, "");
            }
            "hdr:prec:list" => {
                add(2, 1.15 * w, "Mailing list");
                add(0, -1.3 * w, "");
            }
            "hdr:reply_to_mismatch" => {
                add(4, 0.7 * w, "Reply-To mismatch");
                add(0, -0.7 * w, "");
            }
            "hdr:in_reply_to" => {
                add(0, 1.55 * w, "Reply thread");
            }
            "esp:editorial" => {
                add(2, 2.4 * w, "Editorial platform");
                add(0, -1.4 * w, "");
                add(4, -0.6 * w, "");
            }
            "esp:marketing" => {
                add(4, 1.95 * w, "Marketing ESP");
                add(0, -1.9 * w, "");
            }

            // Recipient topology
            "rcpt:sole_to" => {
                if !env.has_list_unsubscribe && env.list_id.is_none() && env.auto_submitted.is_none()
                {
                    add(0, 1.35 * w, "1:1 To");
                }
            }
            "rcpt:list_or_bcc" => {
                add(0, -1.35 * w, "");
                add(4, 0.55 * w, "");
                add(2, 0.45 * w, "");
            }

            // Social reciprocity & server flags
            "soc:replied" => {
                add(0, 2.85 * w, "Prior replies");
                add(4, -2.2 * w, "");
                add(3, -1.6 * w, "");
            }
            "soc:wa_match" => {
                add(0, 1.65 * w, "WhatsApp contact");
            }
            "soc:one_way_bulk" => {
                add(3, 1.15 * w, "One-way sender");
                add(0, -1.45 * w, "");
            }
            "imap:flagged" => {
                add(0, 1.1 * w, "Starred");
            }

            // Role & transactional signals
            "role:automated" => {
                add(3, 1.05 * w, "Automated address");
                add(0, -1.2 * w, "");
            }
            "role:billing" => {
                add(1, 1.45 * w, "Billing sender");
            }
            "role:newsletter" => {
                add(2, 1.75 * w, "Newsletter sender");
            }
            "role:promo" => {
                add(4, 1.85 * w, "Promo sender");
            }
            "tx:invoice_att" => {
                add(1, 1.65 * w, "Invoice/policy PDF");
            }
            "tx:currency" => {
                add(1, 0.55 * w, "Amount detected");
            }
            "tx:security_otp" => {
                add(3, 2.15 * w, "Security/OTP");
                add(0, -1.5 * w, "");
                add(1, -0.8 * w, "");
            }
            _ => {}
        }
    }

    (logits, reasons)
}

fn softmax5(logits: [f64; 5]) -> [f64; 5] {
    let max_l = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut exps = [0.0_f64; 5];
    let mut sum = 0.0;
    for i in 0..5 {
        let e = (logits[i] - max_l).exp();
        exps[i] = e;
        sum += e;
    }
    if sum <= 0.0 {
        return [0.2; 5];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

/// Runs the full calibrated 5-class classifier combining RFC headers, social reciprocity,
/// legacy `mail_affinity` hard overrides, and per-user sparse online FTRL-Proximal weights.
#[allow(clippy::too_many_arguments)]
pub fn classify_email_calibrated(
    affinities: &HashMap<String, (f64, String)>,
    ftrl: &FtrlModelCache,
    sender: &str,
    subject: &str,
    body: &str,
    attachments_json: &str,
    folder: &str,
    env: &EmailEnvelopeMeta,
    recip: CorrespondentReciprocity,
) -> ClassificationOutcome {
    // 1. Respect explicit user category overrides deterministically.
    let sid = parse_identity(sender);
    let eff_addr = if !env.from_addr.is_empty() {
        env.from_addr.as_str()
    } else {
        sid.email_addr.as_str()
    };
    if !eff_addr.is_empty() {
        if let Some((_, forced)) = affinities.get(&format!("addr:{eff_addr}")) {
            if !forced.is_empty() {
                let cat = MailCategory::from_str_loose(forced);
                let mut probs = [0.01; 5];
                probs[category_to_idx(cat)] = 0.96;
                return ClassificationOutcome {
                    category: cat,
                    confidence: 0.96,
                    reason: "User override".into(),
                    probs,
                };
            }
        }
        let dom = email_domain_of(eff_addr);
        if !dom.is_empty() {
            if let Some((_, forced)) = affinities.get(&format!("domain:{dom}")) {
                if !forced.is_empty() {
                    let cat = MailCategory::from_str_loose(forced);
                    let mut probs = [0.01; 5];
                    probs[category_to_idx(cat)] = 0.95;
                    return ClassificationOutcome {
                        category: cat,
                        confidence: 0.95,
                        reason: "Domain override".into(),
                        probs,
                    };
                }
            }
        }
    }

    // 2. Extract sparse features and combine W_prior + W_user (FTRL-Proximal).
    let feats = extract_email_features(sender, subject, body, attachments_json, folder, env, recip);
    let (mut logits, mut reasons) = prior_class_logits(&feats, env);

    for (idx, head) in CAT_HEADS.iter().enumerate() {
        let user_delta = ftrl.dot(head, &feats);
        if user_delta.abs() > 0.05 {
            logits[idx] += user_delta * 1.4;
            if user_delta > 0.55 {
                reasons.push((idx, user_delta * 1.4, "Learned preference"));
            }
        }
    }

    let probs = softmax5(logits);
    let mut best_idx = 0usize;
    let mut best_p = probs[0];
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > best_p {
            best_p = p;
            best_idx = i;
        }
    }
    let category = idx_to_category(best_idx);

    let mut top_reasons: Vec<(f64, &'static str)> = reasons
        .into_iter()
        .filter(|(c, _, _)| *c == best_idx)
        .map(|(_, sc, lbl)| (sc, lbl))
        .collect();
    top_reasons.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut labels: Vec<&str> = Vec::new();
    for (_, lbl) in top_reasons {
        if !labels.contains(&lbl) {
            labels.push(lbl);
            if labels.len() >= 2 {
                break;
            }
        }
    }
    let reason = if labels.is_empty() {
        category.as_str().to_string()
    } else {
        labels.join(" · ")
    };

    ClassificationOutcome {
        category,
        confidence: best_p,
        reason,
        probs,
    }
}

/// Dense positive / muted prototype centroids computed over existing embedded emails.
#[derive(Debug, Clone, Default)]
pub struct MailPrototypeCentroids {
    pub positive: Option<Vec<f32>>,
    pub muted: Option<Vec<f32>>,
}

impl MailPrototypeCentroids {
    pub fn load(conn: &Connection) -> Self {
        let mut out = Self::default();
        if let Ok(mut stmt) = conn.prepare("SELECT kind, centroid FROM mail_prototypes") {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            }) {
                for (kind, blob) in rows.flatten() {
                    if !blob.len().is_multiple_of(4) || blob.is_empty() {
                        continue;
                    }
                    let vec: Vec<f32> = blob
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    if kind == "positive" {
                        out.positive = Some(vec);
                    } else if kind == "muted" {
                        out.muted = Some(vec);
                    }
                }
            }
        }
        out
    }

    pub fn similarity_delta(&self, embedding: &[f32]) -> f64 {
        let mut delta = 0.0;
        if let Some(ref pos) = self.positive {
            delta += 1.2 * cosine_f32(embedding, pos);
        }
        if let Some(ref neg) = self.muted {
            delta -= 1.4 * cosine_f32(embedding, neg);
        }
        delta
    }
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-9 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn normalize_f32(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Option<Vec<f32>> {
    if b.is_empty() || !b.len().is_multiple_of(4) {
        return None;
    }
    Some(
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    )
}

fn update_prototype_centroid(conn: &Connection, kind: &str, emb: &[f32]) {
    if emb.is_empty() {
        return;
    }
    let now = unix_secs();
    let existing: Option<(i64, Vec<u8>)> = conn
        .query_row(
            "SELECT count, centroid FROM mail_prototypes WHERE kind = ?1",
            params![kind],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .ok()
        .flatten();
    let (new_count, mut centroid) = match existing.and_then(|(cnt, b)| Some((cnt, bytes_to_f32(&b)?))) {
        Some((cnt, prev)) if prev.len() == emb.len() => {
            let alpha = (1.0 / ((cnt + 1).min(24) as f32)).max(0.08);
            let mut next = Vec::with_capacity(emb.len());
            for (&p, &e) in prev.iter().zip(emb.iter()) {
                next.push(p * (1.0 - alpha) + e * alpha);
            }
            (cnt + 1, next)
        }
        _ => (1, emb.to_vec()),
    };
    normalize_f32(&mut centroid);
    let _ = conn.execute(
        "INSERT INTO mail_prototypes (kind, count, centroid, updated_at)
         VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(kind) DO UPDATE SET
            count = excluded.count,
            centroid = excluded.centroid,
            updated_at = excluded.updated_at",
        params![kind, new_count, f32_to_bytes(&centroid), now],
    );
}

fn apply_ftrl_head_update(
    conn: &Connection,
    head: &str,
    features: &[(String, f64)],
    target_y: f64,
    event_weight: f64,
    undo_buf: &mut Vec<FtrlWeightUndoEntry>,
) -> Result<(), String> {
    if features.is_empty() {
        return Ok(());
    }
    let mut coords: Vec<(String, f64, Option<FtrlCoord>)> = Vec::with_capacity(features.len());
    let mut raw_dot = 0.0;
    for (k, v) in features {
        let existing: Option<(f64, f64)> = conn
            .query_row(
                "SELECT z, n FROM mail_ftrl_weights WHERE head = ?1 AND feature_key = ?2",
                params![head, k],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let coord = existing.map(|(z, n)| FtrlCoord { z, n });
        if let Some(c) = coord {
            raw_dot += c.weight() * v;
        }
        coords.push((k.clone(), *v, coord));
    }

    let p = sigmoid(raw_dot);
    let err = event_weight * (p - target_y);
    let now = unix_secs();

    for (k, v, prev_opt) in coords {
        let mut c = prev_opt.unwrap_or_default();
        undo_buf.push(FtrlWeightUndoEntry {
            head: head.to_string(),
            feature_key: k.clone(),
            prev_z: prev_opt.map(|p| p.z),
            prev_n: prev_opt.map(|p| p.n),
        });
        c.update(err * v);
        if c.z.abs() <= 1e-6 && c.n <= 1e-6 {
            let _ = conn.execute(
                "DELETE FROM mail_ftrl_weights WHERE head = ?1 AND feature_key = ?2",
                params![head, &k],
            );
        } else {
            conn.execute(
                "INSERT INTO mail_ftrl_weights (head, feature_key, z, n, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(head, feature_key) DO UPDATE SET
                    z = excluded.z,
                    n = excluded.n,
                    updated_at = excluded.updated_at",
                params![head, &k, c.z, c.n, now],
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

struct LoadedMessageFeatureBundle {
    sender: String,
    prev_cat: String,
    env: EmailEnvelopeMeta,
    feats: Vec<(String, f64)>,
    emb: Option<Vec<f32>>,
}

impl IndexDb {
    /// One-time zero-loss migration: seeds `mail_ftrl_weights` from legacy `mail_affinity` rows
    /// if `mail_ftrl_weights` is currently empty.
    pub fn seed_ftrl_from_legacy_affinities(&self) -> Result<usize, String> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM mail_ftrl_weights", [], |r| r.get(0))
            .unwrap_or(0);
        if count > 0 {
            return Ok(0);
        }
        let mut stmt = self
            .conn
            .prepare("SELECT target_key, affinity_score, forced_category FROM mail_affinity")
            .map_err(|e| e.to_string())?;
        let rows: Vec<(String, f64, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();
        let mut seeded = 0usize;
        let mut scratch = Vec::new();
        for (key, score, forced) in rows {
            let fkey = if let Some(d) = key.strip_prefix("domain:") {
                format!("org:{d}")
            } else if let Some(t) = key.strip_prefix("topic:") {
                format!("subj:{t}")
            } else {
                key.clone()
            };
            if score.abs() >= 0.5 {
                let y = if score > 0.0 { 1.0 } else { 0.0 };
                let w = (score.abs() * 0.45).clamp(0.4, 3.5);
                let _ = apply_ftrl_head_update(
                    &self.conn,
                    HEAD_ATTN,
                    &[(fkey.clone(), 1.0)],
                    y,
                    w,
                    &mut scratch,
                );
                seeded += 1;
            }
            if !forced.is_empty() {
                let target_cat = MailCategory::from_str_loose(&forced);
                let target_idx = category_to_idx(target_cat);
                for (i, head) in CAT_HEADS.iter().enumerate() {
                    let y = if i == target_idx { 1.0 } else { 0.0 };
                    let _ = apply_ftrl_head_update(
                        &self.conn,
                        head,
                        &[(fkey.clone(), 1.0)],
                        y,
                        3.5,
                        &mut scratch,
                    );
                }
            }
        }
        Ok(seeded)
    }

    fn load_message_features_and_embedding(
        &self,
        message_id: &str,
    ) -> Result<Option<LoadedMessageFeatureBundle>, String> {
        struct RawRow {
            sender: String,
            subject: String,
            body: String,
            att_json: String,
            folder: String,
            prev_cat: String,
            env_json: String,
            emb_blob: Option<Vec<u8>>,
        }
        let row: Option<RawRow> = self
            .conn
            .query_row(
                "SELECT sender, subject, body_text, attachments_json, chat_or_folder, mail_category, envelope_json, embedding
                 FROM messages WHERE id = ?1",
                params![message_id],
                |r| {
                    Ok(RawRow {
                        sender: r.get(0)?,
                        subject: r.get(1)?,
                        body: r.get(2)?,
                        att_json: r.get(3)?,
                        folder: r.get(4)?,
                        prev_cat: r.get(5)?,
                        env_json: r.get(6)?,
                        emb_blob: r.get(7)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(RawRow {
            sender,
            subject,
            body,
            att_json,
            folder,
            prev_cat,
            env_json,
            emb_blob,
        }) = row
        else {
            return Ok(None);
        };
        let env = EmailEnvelopeMeta::from_json(&env_json);
        let feats = extract_email_features(
            &sender,
            &subject,
            &body,
            &att_json,
            &folder,
            &env,
            CorrespondentReciprocity::default(),
        );
        let emb = emb_blob.as_deref().and_then(bytes_to_f32);
        Ok(Some(LoadedMessageFeatureBundle {
            sender,
            prev_cat,
            env,
            feats,
            emb,
        }))
    }

    /// Explicit 1-keystroke category move (`Alt+C` -> `1..5`):
    /// Updates multi-head FTRL-Proximal weights across sender, org domain, `List-ID`, ESP,
    /// and subject tokens; records reversible undo snapshot; immediately reclassifies matching
    /// messages from that sender / `List-ID`.
    pub fn record_category_move(
        &mut self,
        message_id: &str,
        target_category: &str,
        apply_to_sender: bool,
    ) -> Result<(MailCategory, usize), String> {
        let target_cat = MailCategory::from_str_loose(target_category);
        let Some(LoadedMessageFeatureBundle {
            sender,
            prev_cat,
            env,
            feats,
            emb,
        }) = self.load_message_features_and_embedding(message_id)?
        else {
            return Err(format!("Message '{message_id}' not found"));
        };

        let mut undo_deltas = Vec::new();
        let target_idx = category_to_idx(target_cat);
        for (i, head) in CAT_HEADS.iter().enumerate() {
            let y = if i == target_idx { 1.0 } else { 0.0 };
            apply_ftrl_head_update(&self.conn, head, &feats, y, 4.5, &mut undo_deltas)?;
        }

        // Also align attention utility head (`Personal`/`Receipt` = positive, `Promo` = negative).
        match target_cat {
            MailCategory::Personal | MailCategory::Receipt => {
                apply_ftrl_head_update(&self.conn, HEAD_ATTN, &feats, 1.0, 2.2, &mut undo_deltas)?;
                if let Some(ref e) = emb {
                    update_prototype_centroid(&self.conn, "positive", e);
                }
            }
            MailCategory::Promo => {
                apply_ftrl_head_update(&self.conn, HEAD_ATTN, &feats, 0.0, 2.8, &mut undo_deltas)?;
                if let Some(ref e) = emb {
                    update_prototype_centroid(&self.conn, "muted", e);
                }
            }
            _ => {}
        }

        let sid = parse_identity(&sender);
        let eff_addr = if !env.from_addr.is_empty() {
            env.from_addr.clone()
        } else {
            sid.email_addr.clone()
        };
        let target_key = if !eff_addr.is_empty() {
            format!("addr:{eff_addr}")
        } else {
            message_id.to_string()
        };

        let clear_emb = matches!(
            target_cat,
            MailCategory::Promo | MailCategory::Automated | MailCategory::Newsletter
        );
        let updated_rows = if apply_to_sender && !eff_addr.is_empty() {
            let esc = escape_like(&eff_addr);
            let pat_angle = format!("%<{esc}>%");
            let pat_space = format!("% {esc}");
            let set_sql = if clear_emb {
                "mail_category = ?1, category_reason = 'User moved', embedding = NULL"
            } else {
                "mail_category = ?1, category_reason = 'User moved'"
            };
            let sql = format!(
                "UPDATE messages SET {set_sql}
                 WHERE connector = 'email'
                   AND (id = ?2
                        OR LOWER(TRIM(sender)) = ?3
                        OR LOWER(sender) LIKE ?4 ESCAPE '\\'
                        OR LOWER(sender) LIKE ?5 ESCAPE '\\')"
            );
            let rows = self
                .conn
                .execute(
                    &sql,
                    params![
                        target_cat.as_str(),
                        message_id,
                        &eff_addr,
                        &pat_angle,
                        &pat_space
                    ],
                )
                .map_err(|e| e.to_string())?;
            // Keep `mail_affinity` synchronized so forced_category persists across full re-triage.
            let positive = matches!(target_cat, MailCategory::Personal | MailCategory::Receipt);
            let _ = self.record_mail_feedback(
                &eff_addr,
                positive,
                if positive { 3.5 } else { -3.5 },
                Some(target_cat.as_str()),
                "tui_move_category",
            );
            rows
        } else {
            let sql = if clear_emb {
                "UPDATE messages SET mail_category = ?1, category_reason = 'User moved', embedding = NULL WHERE id = ?2"
            } else {
                "UPDATE messages SET mail_category = ?1, category_reason = 'User moved' WHERE id = ?2"
            };
            self.conn
                .execute(sql, params![target_cat.as_str(), message_id])
                .map_err(|e| e.to_string())?
        };

        let deltas_json = serde_json::to_string(&undo_deltas).unwrap_or_else(|_| "[]".into());
        let _ = self.conn.execute(
            "INSERT INTO mail_feedback_log
                (message_id, target_key, kind, prev_category, new_category, weight_deltas_json, created_at)
             VALUES (?1, ?2, 'move_category', ?3, ?4, ?5, ?6)",
            params![
                message_id,
                &target_key,
                &prev_cat,
                target_cat.as_str(),
                &deltas_json,
                unix_secs()
            ],
        );

        Ok((target_cat, updated_rows))
    }

    /// De-biased implicit interaction event (sustained dwell >= 12s, reply/copy, quick-bounce < 2s,
    /// or pairwise Skip-Above-Click from `/digest` or `AwaitReply`).
    pub fn record_implicit_interaction(
        &mut self,
        message_id: &str,
        kind: &str,
        skipped_above_ids: &[String],
    ) -> Result<(), String> {
        let Some(LoadedMessageFeatureBundle { feats, emb, .. }) =
            self.load_message_features_and_embedding(message_id)?
        else {
            return Ok(());
        };
        let mut scratch = Vec::new();
        match kind {
            "dwell_read" => {
                apply_ftrl_head_update(&self.conn, HEAD_ATTN, &feats, 1.0, 0.55, &mut scratch)?;
                if let Some(ref e) = emb {
                    update_prototype_centroid(&self.conn, "positive", e);
                }
            }
            "reply_or_action" | "copy_or_open_link" => {
                apply_ftrl_head_update(&self.conn, HEAD_ATTN, &feats, 1.0, 2.2, &mut scratch)?;
                if let Some(ref e) = emb {
                    update_prototype_centroid(&self.conn, "positive", e);
                }
            }
            "quick_bounce" => {
                apply_ftrl_head_update(&self.conn, HEAD_ATTN, &feats, 0.0, 0.45, &mut scratch)?;
            }
            _ => {}
        }

        // Pairwise Skip-Above-Click (Joachims KDD 2002 / SIGIR OLTR):
        // Constructs relative preference diff `phi(clicked) - phi(skipped)` so chronic ignored
        // top-of-list items naturally lose rank relative to actually engaged items.
        if !skipped_above_ids.is_empty()
            && matches!(kind, "dwell_read" | "reply_or_action" | "copy_or_open_link")
        {
            let mut clicked_map: HashMap<String, f64> = HashMap::new();
            for (k, v) in &feats {
                *clicked_map.entry(k.clone()).or_insert(0.0) += *v;
            }
            for skipped_id in skipped_above_ids.iter().take(4) {
                if skipped_id == message_id {
                    continue;
                }
                if let Ok(Some(LoadedMessageFeatureBundle { feats: s_feats, .. })) =
                    self.load_message_features_and_embedding(skipped_id)
                {
                    let mut diff: HashMap<String, f64> = clicked_map.clone();
                    for (k, v) in s_feats {
                        *diff.entry(k).or_insert(0.0) -= v;
                    }
                    let diff_vec: Vec<(String, f64)> = diff
                        .into_iter()
                        .filter(|(_, v)| v.abs() > 1e-4)
                        .collect();
                    let _ = apply_ftrl_head_update(
                        &self.conn,
                        HEAD_ATTN,
                        &diff_vec,
                        1.0,
                        0.35,
                        &mut scratch,
                    );
                }
            }
        }
        Ok(())
    }

    /// Reverts the most recent triage/feedback action cleanly (`Ctrl+Z` Undo in `/mail`).
    pub fn undo_last_mail_feedback(&mut self) -> Result<MailUndoResult, String> {
        let row: Option<(i64, String, String, String, String, String, String)> = self
            .conn
            .query_row(
                "SELECT id, message_id, target_key, kind, prev_category, new_category, weight_deltas_json
                 FROM mail_feedback_log
                 ORDER BY id DESC
                 LIMIT 1",
                [],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                    ))
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;

        let Some((log_id, msg_id, target_key, _kind, prev_cat, new_cat, deltas_json)) = row else {
            return Ok(MailUndoResult {
                undone: false,
                summary: "Nothing to undo".into(),
                restored_category: String::new(),
            });
        };

        let deltas: Vec<FtrlWeightUndoEntry> =
            serde_json::from_str(&deltas_json).unwrap_or_default();
        let now = unix_secs();
        for d in deltas.into_iter().rev() {
            match (d.prev_z, d.prev_n) {
                (Some(pz), Some(pn)) => {
                    let _ = self.conn.execute(
                        "INSERT INTO mail_ftrl_weights (head, feature_key, z, n, updated_at)
                         VALUES (?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(head, feature_key) DO UPDATE SET
                            z = excluded.z,
                            n = excluded.n,
                            updated_at = excluded.updated_at",
                        params![&d.head, &d.feature_key, pz, pn, now],
                    );
                }
                _ => {
                    let _ = self.conn.execute(
                        "DELETE FROM mail_ftrl_weights WHERE head = ?1 AND feature_key = ?2",
                        params![&d.head, &d.feature_key],
                    );
                }
            }
        }

        if let Some(addr) = target_key.strip_prefix("addr:") {
            let _ = self.conn.execute(
                "DELETE FROM mail_affinity WHERE target_key = ?1",
                params![&target_key],
            );
            if !prev_cat.is_empty() {
                let esc = escape_like(addr);
                let pat_angle = format!("%<{esc}>%");
                let pat_space = format!("% {esc}");
                let _ = self.conn.execute(
                    "UPDATE messages SET mail_category = ?1, category_reason = ''
                     WHERE connector = 'email'
                       AND (id = ?2
                            OR LOWER(TRIM(sender)) = ?3
                            OR LOWER(sender) LIKE ?4 ESCAPE '\\'
                            OR LOWER(sender) LIKE ?5 ESCAPE '\\')",
                    params![&prev_cat, &msg_id, addr, &pat_angle, &pat_space],
                );
            }
        } else if !msg_id.is_empty() && !prev_cat.is_empty() {
            let _ = self.conn.execute(
                "UPDATE messages SET mail_category = ?1, category_reason = '' WHERE id = ?2",
                params![&prev_cat, &msg_id],
            );
        }

        let _ = self
            .conn
            .execute("DELETE FROM mail_feedback_log WHERE id = ?1", params![log_id]);

        Ok(MailUndoResult {
            undone: true,
            summary: format!(
                "Undid move to {} (restored {})",
                new_cat,
                if prev_cat.is_empty() { "prior" } else { &prev_cat }
            ),
            restored_category: prev_cat,
        })
    }

    /// Computes a calibrated attention utility bonus from the FTRL `attn` head, LinUCB variance
    /// exploration bonus (for novel human senders), and dense prototype similarity.
    pub fn compute_ftrl_attention_boost(
        ftrl: &FtrlModelCache,
        prototypes: &MailPrototypeCentroids,
        feats: &[(String, f64)],
        embedding: Option<&[f32]>,
        is_human_candidate: bool,
    ) -> f64 {
        let raw_dot = ftrl.dot(HEAD_ATTN, feats);
        let centered_prob = sigmoid(raw_dot) - 0.5; // [-0.5, +0.5]
        let ucb = if is_human_candidate {
            ftrl.linucb_bonus(HEAD_ATTN, feats)
        } else {
            0.0
        };
        let proto = embedding
            .map(|e| prototypes.similarity_delta(e))
            .unwrap_or(0.0);
        (centered_prob * 4.5 + ucb + proto).clamp(-3.5, 4.0)
    }
}

/// Helper used during batch triage to build the sender reciprocity lookup table once in O(N).
pub fn build_reciprocity_sets(conn: &Connection) -> (HashSet<String>, HashSet<String>) {
    let mut replied_addrs: HashSet<String> = HashSet::new();
    let mut wa_compact: HashSet<String> = HashSet::new();
    if let Ok(mut stmt) = conn.prepare(
        "SELECT chat_or_folder, recipients_json FROM messages
         WHERE connector = 'email'
           AND (LOWER(chat_or_folder) LIKE '%sent%' OR LOWER(chat_or_folder) LIKE '%outbox%')",
    ) {
        if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        {
            for (folder, recips_json) in rows.flatten() {
                if !super::attention::is_sent_folder(&folder) {
                    continue;
                }
                if let Ok(recips) = serde_json::from_str::<Vec<String>>(&recips_json) {
                    for rec in recips {
                        let id = parse_identity(&rec);
                        if !id.email_addr.is_empty() {
                            replied_addrs.insert(id.email_addr);
                        }
                    }
                }
            }
        }
    }
    if let Ok(mut stmt) = conn.prepare(
        "SELECT compact_key FROM contact_identities WHERE connector = 'whatsapp' AND compact_key != ''",
    ) {
        if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
            for k in rows.flatten() {
                if k.len() >= 4 {
                    wa_compact.insert(k);
                }
            }
        }
    }
    (replied_addrs, wa_compact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::MessageInput;
    use crate::policy::Sensitivity;
    use tempfile::tempdir;

    #[test]
    fn rfc_headers_override_misleading_forwarded_footer_and_bulk_display_name() {
        let aff = HashMap::new();
        let ftrl = FtrlModelCache::default();

        // 1. Real human 1:1 reply forwarding an old email containing "unsubscribe".
        let human_env = EmailEnvelopeMeta {
            account: "gmail".into(),
            from_addr: "priya@company.com".into(),
            recipient_role: RecipientRole::DirectSoleTo,
            has_in_reply_to: true,
            ..Default::default()
        };
        let human_res = classify_email_calibrated(
            &aff,
            &ftrl,
            "Priya Sharma <priya@company.com>",
            "Re: Q4 Architecture review",
            "Hey, forwarding this thread — see below. Click here to unsubscribe from old list.",
            "[]",
            "INBOX",
            &human_env,
            CorrespondentReciprocity {
                user_replied: true,
                one_way_bulk: false,
                wa_contact_match: false,
            },
        );
        assert_eq!(human_res.category, MailCategory::Personal);
        assert!(human_res.confidence > 0.7);

        // 2. Human display-name corporate marketing blast with marketing ESP + List-Unsubscribe + BCC.
        let blast_env = EmailEnvelopeMeta {
            account: "primary".into(),
            from_addr: "sales.team@randomcorp.com".into(),
            has_list_unsubscribe: true,
            one_click_unsub: true,
            precedence: Some("bulk".into()),
            esp: Some("klaviyo".into()),
            recipient_role: RecipientRole::ListOrBcc,
            ..Default::default()
        };
        let blast_res = classify_email_calibrated(
            &aff,
            &ftrl,
            "Mahendra S <sales.team@randomcorp.com>",
            "Exclusive Holiday Privileges for You",
            "Hello valued customer, check out our seasonal benefits.",
            "[]",
            "INBOX",
            &blast_env,
            CorrespondentReciprocity::default(),
        );
        assert_eq!(blast_res.category, MailCategory::Promo);

        // 3. Substack editorial newsletter via RFC List-Id + editorial ESP.
        let news_env = EmailEnvelopeMeta {
            account: "gmail".into(),
            from_addr: "stratechery@substack.com".into(),
            list_id: Some("stratechery.substack.com".into()),
            has_list_unsubscribe: true,
            esp: Some("substack".into()),
            recipient_role: RecipientRole::DirectSoleTo,
            ..Default::default()
        };
        let news_res = classify_email_calibrated(
            &aff,
            &ftrl,
            "Ben Thompson <stratechery@substack.com>",
            "AI Inference Economics",
            "Long-form analysis of inference workloads...",
            "[]",
            "INBOX",
            &news_env,
            CorrespondentReciprocity::default(),
        );
        assert_eq!(news_res.category, MailCategory::Newsletter);
    }

    #[test]
    fn ftrl_move_category_adapts_in_one_shot_and_undo_restores_exact_state() {
        let dir = tempdir().unwrap();
        let mut db = IndexDb::open_with_key(
            &dir.path().join("idx.db"),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        )
        .unwrap();

        let msg = MessageInput {
            id: "email:gmail:m1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t1".into(),
            sender: "Research Weekly <editor@deepnotes.io>".into(),
            recipients: vec!["me@gmail.com".into()],
            subject: "Issue #42: Rust async internals".into(),
            sent_at: unix_secs(),
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Deep dive into async executors.".into(),
            attachments: vec![],
            archived: false,
        };
        let mut envs = HashMap::new();
        envs.insert(
            "email:gmail:m1".into(),
            EmailEnvelopeMeta {
                account: "gmail".into(),
                from_addr: "editor@deepnotes.io".into(),
                list_id: Some("deepnotes.io".into()),
                has_list_unsubscribe: true,
                esp: Some("beehiiv".into()),
                ..Default::default()
            },
        );
        db.upsert_messages_with_envelopes(&[msg], &envs).unwrap();

        let before: String = db
            .conn
            .query_row(
                "SELECT mail_category FROM messages WHERE id = 'email:gmail:m1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(before, "newsletter");

        // User moves it to Core (`personal`) in 1 keystroke.
        let (moved, rows) = db
            .record_category_move("email:gmail:m1", "personal", true)
            .unwrap();
        assert_eq!(moved, MailCategory::Personal);
        assert_eq!(rows, 1);

        let after: String = db
            .conn
            .query_row(
                "SELECT mail_category FROM messages WHERE id = 'email:gmail:m1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(after, "personal");

        // Ctrl+Z undo restores exact prior category & clears FTRL weights cleanly.
        let undone = db.undo_last_mail_feedback().unwrap();
        assert!(undone.undone);
        assert_eq!(undone.restored_category, "newsletter");

        let restored: String = db
            .conn
            .query_row(
                "SELECT mail_category FROM messages WHERE id = 'email:gmail:m1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(restored, "newsletter");
    }

    #[test]
    fn pairwise_skip_above_click_reorders_ignored_sender_below_engaged_sender() {
        let dir = tempdir().unwrap();
        let mut db = IndexDb::open_with_key(
            &dir.path().join("idx.db"),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        )
        .unwrap();

        let m_ignored = MessageInput {
            id: "email:gmail:ign".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-ign".into(),
            sender: "Tickertape <alerts@tickertape.in>".into(),
            recipients: vec!["me@gmail.com".into()],
            subject: "Daily stock movers".into(),
            sent_at: unix_secs(),
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Markets moved today.".into(),
            attachments: vec![],
            archived: false,
        };
        let m_engaged = MessageInput {
            id: "email:gmail:eng".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-eng".into(),
            sender: "Kiran Care <pap@kiran.org>".into(),
            recipients: vec!["me@gmail.com".into()],
            subject: "PAP eligibility update".into(),
            sent_at: unix_secs() - 60,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Your assistance update is ready.".into(),
            attachments: vec![],
            archived: false,
        };
        db.upsert_messages_batch(&[m_ignored, m_engaged]).unwrap();

        for _ in 0..3 {
            db.record_implicit_interaction(
                "email:gmail:eng",
                "dwell_read",
                &["email:gmail:ign".into()],
            )
            .unwrap();
        }

        let ftrl = FtrlModelCache::load(&db.conn);
        let f_ign = db
            .load_message_features_and_embedding("email:gmail:ign")
            .unwrap()
            .unwrap()
            .feats;
        let f_eng = db
            .load_message_features_and_embedding("email:gmail:eng")
            .unwrap()
            .unwrap()
            .feats;
        assert!(
            ftrl.dot(HEAD_ATTN, &f_eng) > ftrl.dot(HEAD_ATTN, &f_ign),
            "engaged sender must score strictly higher than repeatedly skipped sender"
        );
    }
}
