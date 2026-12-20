//! Intelligent local email hygiene & analytics CLI (`omafind mail ...`):
//! category stats, sender volume rollup, receipts/invoices finder, awaiting-reply radar,
//! zero-LLM re-triage, and dry-run-default local promo pruning.

use crate::output::{bold, cyan, dim, green, yellow};
use clap::Subcommand;
use omafind_core::config::load_or_init_config;
use omafind_core::db::IndexDb;
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::paths::db_path;
use omafind_core::util::format_unix_local;

#[derive(Subcommand)]
pub enum MailSubcommand {
    /// Show email breakdown (personal, receipt, newsletter, automated, promo) & vector status
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Rank top email senders by volume (or --promo-only bulk marketing volume)
    Senders {
        #[arg(long)]
        promo_only: bool,
        #[arg(long, default_value_t = 25)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// List recent invoices, bills, bookings, and receipts across indexed mail
    Receipts {
        #[arg(long)]
        days: Option<u32>,
        #[arg(long, default_value_t = 25)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// List recent personal emails where someone else sent the last message (awaiting your reply)
    AwaitReply {
        #[arg(long, default_value_t = 30)]
        days: u32,
        #[arg(long, default_value_t = 25)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Re-run zero-LLM email classification across all indexed emails
    Triage {
        #[arg(long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
    /// Fast zero-body RFC header + IMAP flag enrichment across enabled email accounts, then re-triage
    Enrich {
        #[arg(long)]
        json: bool,
    },
    /// Undo the most recent triage or category-move feedback action
    Undo,
    /// Generate an instant zero-LLM cross-channel high-signal digest (Email + WhatsApp)
    Digest {
        #[arg(long, default_value_t = 7)]
        days: u32,
        #[arg(long, default_value_t = 6)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Remove promo/spam emails from local index.db (dry-run by default; never touches IMAP)
    PrunePromo {
        #[arg(long)]
        sender: Option<String>,
        #[arg(long)]
        older_than_days: Option<u32>,
        #[arg(long)]
        include_automated: bool,
        /// Actually delete matched rows from local index.db (omit to preview dry-run counts & MB savings)
        #[arg(long)]
        apply: bool,
        /// Run full SQLCipher VACUUM + FTS5 optimize after deleting to immediately shrink index.db on disk
        #[arg(long)]
        vacuum: bool,
        #[arg(long)]
        json: bool,
    },
    /// Optimize FTS5 segments, rebuild contact graph, checkpoint WAL, and reclaim SQLCipher free pages
    Compact {
        /// Run full in-place SQLCipher VACUUM (enables incremental auto_vacuum and shrinks file immediately)
        #[arg(long)]
        full_vacuum: bool,
        #[arg(long)]
        json: bool,
    },
    /// Teach omafind to mute a sender or domain as promo/noise (lowers affinity & updates index)
    Mute {
        /// Sender email address or domain (e.g. talk@tickertape.in or tickertape.in)
        target: String,
        #[arg(long)]
        json: bool,
    },
    /// Teach omafind that a sender or domain is high-signal VIP (boosts search & Await Reply)
    Boost {
        /// Sender email address or domain (e.g. billing@acme.example or acme.example)
        target: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect learned sender/domain preferences & adaptive engagement scores
    Prefs {
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Reset learned preference overrides for a sender or domain
    Forget {
        target: String,
    },
}

pub async fn cmd_mail(sub: MailSubcommand) -> Result<(), String> {
    match sub {
        MailSubcommand::Stats { json } => {
            let stats = match send_ipc_request(&DaemonRequest::MailStats).await {
                Ok(DaemonResponse::MailStats(s)) => s,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.mail_triage_stats()?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).unwrap_or_else(|_| "{}".into())
                );
                return Ok(());
            }
            println!("{}", bold("Email Index Hygiene"));
            println!("-------------------");
            println!("  Total indexed:       {}", bold(&stats.total_emails.to_string()));
            println!("  Personal (human):    {}", green(&stats.personal.to_string()));
            println!("  Receipts & bills:    {}", cyan(&stats.receipt.to_string()));
            println!("  Newsletters:         {}", stats.newsletter);
            println!("  Automated & OTPs:    {}", dim(&stats.automated.to_string()));
            println!("  Promos & bulk spam:  {}", yellow(&stats.promo.to_string()));
            println!(
                "  Vectors embedded:    {} ({} high-signal remaining)",
                stats.embedded_emails, stats.embed_eligible_remaining
            );
            Ok(())
        }
        MailSubcommand::Senders {
            promo_only,
            limit,
            json,
        } => {
            let senders = match send_ipc_request(&DaemonRequest::MailSenders { promo_only, limit })
                .await
            {
                Ok(DaemonResponse::MailSenders { senders }) => senders,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.mail_sender_rollup(promo_only, limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&senders).unwrap_or_else(|_| "[]".into())
                );
                return Ok(());
            }
            if senders.is_empty() {
                println!("No matching email senders found.");
                return Ok(());
            }
            println!(
                "{}",
                bold(if promo_only {
                    "Top Promo / Bulk Senders"
                } else {
                    "Top Email Senders by Volume"
                })
            );
            println!("---------------------------");
            for s in senders {
                let ts = format_unix_local(s.last_sent_at);
                println!(
                    "  {:>5}  [{:<10}]  {}  {}",
                    s.count,
                    s.primary_category,
                    bold(&s.sender),
                    dim(&format!("(last: {ts})"))
                );
            }
            Ok(())
        }
        MailSubcommand::Receipts { days, limit, json } => {
            let hits = match send_ipc_request(&DaemonRequest::MailReceipts {
                since_days: days,
                limit,
            })
            .await
            {
                Ok(DaemonResponse::MessageResults { hits }) => hits,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.mail_receipts(days, limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hits).unwrap_or_else(|_| "[]".into())
                );
                return Ok(());
            }
            if hits.is_empty() {
                println!("No receipts or invoices found.");
                return Ok(());
            }
            println!("{}", bold("Receipts, Invoices & Bookings"));
            println!("-----------------------------");
            for h in hits {
                let ts = format_unix_local(h.sent_at);
                let att = if h.attachments.is_empty() {
                    String::new()
                } else {
                    format!(" [att: {}]", h.attachments.join(", "))
                };
                println!("  {} · {} — {}{}", cyan(&ts), h.sender, bold(&h.subject), dim(&att));
            }
            Ok(())
        }
        MailSubcommand::AwaitReply { days, limit, json } => {
            let cfg = load_or_init_config()?;
            let items = match send_ipc_request(&DaemonRequest::MailAwaitReply {
                since_days: days,
                limit,
            })
            .await
            {
                Ok(DaemonResponse::MailAwaitReply { items }) => items,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .mail_awaiting_reply(&cfg.connectors.own_emails_csv(), days, limit)?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".into())
                );
                return Ok(());
            }
            if items.is_empty() {
                println!(
                    "No unanswered Email or WhatsApp threads needing a reply in the last {days} day(s)."
                );
                return Ok(());
            }
            println!(
                "{}",
                bold(&format!(
                    "Cross-Channel Threads Awaiting Reply — Email & WhatsApp (last {days}d)"
                ))
            );
            println!("------------------------------------------");
            for item in items {
                let ch = if item.channel.eq_ignore_ascii_case("whatsapp") {
                    green("[WA]")
                } else {
                    cyan("[Email]")
                };
                let reason = if item.signal_reason.is_empty() {
                    String::new()
                } else {
                    format!("  {}", dim(&format!("[{}]", item.signal_reason)))
                };
                println!(
                    "  {} {}d  {} — {}{}",
                    ch,
                    yellow(&item.days_waiting.to_string()),
                    bold(&item.sender),
                    item.subject,
                    reason
                );
                if !item.snippet.is_empty() {
                    println!("      {}", dim(&item.snippet));
                }
            }
            Ok(())
        }
        MailSubcommand::Triage { force, json } => {
            let stats = match send_ipc_request(&DaemonRequest::MailTriage { force_all: force }).await
            {
                Ok(DaemonResponse::MailStats(s)) => s,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.triage_all_emails(force)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "[omafind] Triaged {} emails: {} personal, {} receipts, {} newsletters, {} automated, {} promo.",
                    stats.total_emails,
                    stats.personal,
                    stats.receipt,
                    stats.newsletter,
                    stats.automated,
                    stats.promo
                );
            }
            Ok(())
        }
        MailSubcommand::Digest { days, limit, json } => {
            let cfg = load_or_init_config()?;
            let digest = match send_ipc_request(&DaemonRequest::MailDigest {
                since_days: days,
                limit,
            })
            .await
            {
                Ok(DaemonResponse::MailDigest(d)) => d,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .mail_digest(&cfg.connectors.own_emails_csv(), days, limit)?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&digest).unwrap_or_else(|_| "{}".into())
                );
                return Ok(());
            }
            println!(
                "{} {}",
                bold("High-Signal Cross-Channel Digest"),
                dim(&format!("(last {}d)", digest.since_days))
            );
            println!("------------------------------------------");
            let wa_pulse = if digest.whatsapp_total > 0 {
                format!(" · {} WA", green(&digest.whatsapp_total.to_string()))
            } else {
                String::new()
            };
            println!(
                "  Pulse: {} core · {} receipts · {} newsletters · {} auto · {} promo{wa_pulse}",
                green(&digest.stats.personal.to_string()),
                cyan(&digest.stats.receipt.to_string()),
                digest.stats.newsletter,
                dim(&digest.stats.automated.to_string()),
                yellow(&digest.stats.promo.to_string())
            );
            println!();
            println!(
                "{}",
                bold(&format!(
                    "Needs Your Reply — Email & WhatsApp ({})",
                    digest.awaiting_reply.len()
                ))
            );
            if digest.awaiting_reply.is_empty() {
                println!("  {}", dim("No unanswered Email or WhatsApp threads in this window."));
            } else {
                for item in &digest.awaiting_reply {
                    let ch = if item.channel.eq_ignore_ascii_case("whatsapp") {
                        green("[WA]")
                    } else {
                        cyan("[Email]")
                    };
                    let reason = if item.signal_reason.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", dim(&format!("[{}]", item.signal_reason)))
                    };
                    println!(
                        "  {} {}d  {} — {}{}",
                        ch,
                        yellow(&item.days_waiting.to_string()),
                        bold(&item.sender),
                        item.subject,
                        reason
                    );
                }
            }
            if !digest.wa_highlights.is_empty() {
                println!();
                println!(
                    "{}",
                    bold(&format!(
                        "Active WhatsApp Signal ({})",
                        digest.wa_highlights.len()
                    ))
                );
                for w in &digest.wa_highlights {
                    let ts = format_unix_local(w.sent_at);
                    let chat_label = if w.chat_or_folder.is_empty() {
                        &w.subject
                    } else {
                        &w.chat_or_folder
                    };
                    println!("  {} · {} ({}) — {}", green(&ts), bold(&w.sender), chat_label, dim(&w.snippet));
                }
            }
            println!();
            println!(
                "{}",
                bold(&format!(
                    "Receipts, Bills & Bookings ({})",
                    digest.recent_receipts.len()
                ))
            );
            if digest.recent_receipts.is_empty() {
                println!("  {}", dim("No recent receipts or invoices found."));
            } else {
                for r in &digest.recent_receipts {
                    let ts = format_unix_local(r.sent_at);
                    let att = if r.attachments.is_empty() {
                        String::new()
                    } else {
                        format!(" [att: {}]", r.attachments.join(", "))
                    };
                    println!("  {} · {} — {}{}", cyan(&ts), r.sender, bold(&r.subject), dim(&att));
                }
            }
            if !digest.recent_personal.is_empty() {
                println!();
                println!(
                    "{}",
                    bold(&format!(
                        "Other Human Mail ({})",
                        digest.recent_personal.len()
                    ))
                );
                for p in &digest.recent_personal {
                    let ts = format_unix_local(p.sent_at);
                    println!("  {} · {} — {}", dim(&ts), p.sender, p.subject);
                }
            }
            if !digest.notable_newsletters.is_empty() {
                println!();
                println!(
                    "{}",
                    bold(&format!(
                        "High-Signal Reads — Newsletters ({})",
                        digest.notable_newsletters.len()
                    ))
                );
                for n in &digest.notable_newsletters {
                    let ts = format_unix_local(n.sent_at);
                    println!("  {} · {} — {}", cyan(&ts), n.sender, bold(&n.subject));
                }
            }
            Ok(())
        }
        MailSubcommand::PrunePromo {
            sender,
            older_than_days,
            include_automated,
            apply,
            vacuum,
            json,
        } => {
            let dry_run = !apply;
            let res = match send_ipc_request(&DaemonRequest::MailPrunePromo {
                sender_filter: sender.clone(),
                older_than_days,
                include_automated,
                dry_run,
            })
            .await
            {
                Ok(DaemonResponse::MailPruned(r)) => r,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .prune_promo_emails(
                        sender.as_deref(),
                        older_than_days,
                        include_automated,
                        dry_run,
                    )?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            let compaction = if !dry_run && vacuum && res.deleted > 0 {
                let c = match send_ipc_request(&DaemonRequest::CompactDb { full_vacuum: true }).await
                {
                    Ok(DaemonResponse::DbCompacted(s)) => s,
                    Ok(DaemonResponse::Error { message }) => return Err(message),
                    Err(e) if e.starts_with("Daemon offline") => {
                        IndexDb::open(&db_path())?.compact_database(Some(&db_path()), true)?
                    }
                    Err(e) => return Err(e),
                    Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
                };
                Some(c)
            } else {
                None
            };
            if json {
                let payload = if let Some(ref c) = compaction {
                    serde_json::json!({ "prune": res, "compaction": c })
                } else {
                    serde_json::to_value(&res).unwrap_or_else(|_| serde_json::json!({}))
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into())
                );
            } else if res.dry_run {
                let est_mb = res.estimated_bytes as f64 / (1024.0 * 1024.0);
                let cur_mb = std::fs::metadata(db_path())
                    .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                    .unwrap_or(0.0);
                println!(
                    "[dry-run] Matched {} local promo/noise email(s) (~{est_mb:.1} MiB estimated savings; current index.db: {cur_mb:.1} MiB; remote IMAP untouched).\nRe-run with `--apply --vacuum` to prune and reclaim disk space.",
                    res.matched
                );
            } else {
                println!(
                    "[omafind] Deleted {} promo/noise email(s) from local index.db (remote IMAP untouched).",
                    res.deleted
                );
                if let Some(c) = compaction {
                    let before_mb = c.size_before_bytes as f64 / (1024.0 * 1024.0);
                    let after_mb = c.size_after_bytes as f64 / (1024.0 * 1024.0);
                    let saved_mb = c.reclaimed_bytes as f64 / (1024.0 * 1024.0);
                    println!(
                        "[omafind] Compacted index.db in {}ms: {before_mb:.1} MiB → {after_mb:.1} MiB (reclaimed {saved_mb:.1} MiB, {} contacts rebuilt).",
                        c.duration_ms, c.contacts_rebuilt
                    );
                }
            }
            Ok(())
        }
        MailSubcommand::Compact { full_vacuum, json } => {
            let stats = match send_ipc_request(&DaemonRequest::CompactDb { full_vacuum }).await {
                Ok(DaemonResponse::DbCompacted(s)) => s,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.compact_database(Some(&db_path()), full_vacuum)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).unwrap_or_else(|_| "{}".into())
                );
            } else {
                let before_mb = stats.size_before_bytes as f64 / (1024.0 * 1024.0);
                let after_mb = stats.size_after_bytes as f64 / (1024.0 * 1024.0);
                let saved_mb = stats.reclaimed_bytes as f64 / (1024.0 * 1024.0);
                println!(
                    "[omafind] Compacted index.db in {}ms ({}): {before_mb:.1} MiB → {after_mb:.1} MiB (reclaimed {saved_mb:.1} MiB · freelist {} → {} · {} contacts rebuilt).",
                    stats.duration_ms,
                    if stats.full_vacuum { "full VACUUM + incremental enabled" } else { "incremental + FTS optimize" },
                    stats.freelist_before,
                    stats.freelist_after,
                    stats.contacts_rebuilt
                );
            }
            Ok(())
        }
        MailSubcommand::Mute { target, json } => {
            let rec = match send_ipc_request(&DaemonRequest::MailFeedback {
                target: target.clone(),
                positive: false,
                delta: 10.0,
                forced_category: Some("promo".into()),
                reason: "cli_mute".into(),
            })
            .await
            {
                Ok(DaemonResponse::MailAffinity(r)) => r,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .record_mail_feedback(&target, false, 10.0, Some("promo"), "cli_mute")?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rec).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "[omafind] Learned mute for {} -> category={} (score: {:.1})",
                    bold(&rec.target_key),
                    yellow(&rec.forced_category),
                    rec.affinity_score
                );
            }
            Ok(())
        }
        MailSubcommand::Boost { target, json } => {
            let rec = match send_ipc_request(&DaemonRequest::MailFeedback {
                target: target.clone(),
                positive: true,
                delta: 10.0,
                forced_category: Some("personal".into()),
                reason: "cli_boost".into(),
            })
            .await
            {
                Ok(DaemonResponse::MailAffinity(r)) => r,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => IndexDb::open(&db_path())?
                    .record_mail_feedback(&target, true, 10.0, Some("personal"), "cli_boost")?,
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rec).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "[omafind] Learned VIP boost for {} -> category={} (score: +{:.1})",
                    bold(&rec.target_key),
                    green(&rec.forced_category),
                    rec.affinity_score
                );
            }
            Ok(())
        }
        MailSubcommand::Prefs { limit, json } => {
            let items = match send_ipc_request(&DaemonRequest::MailAffinities { limit }).await {
                Ok(DaemonResponse::MailAffinities { items }) => items,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.list_mail_affinities(limit)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".into())
                );
                return Ok(());
            }
            if items.is_empty() {
                println!("No learned sender preferences yet (omafind learns from opens, drafts & mute/boost).");
                return Ok(());
            }
            println!("{}", bold("Learned Mail Preferences & Behavioral Affinity"));
            println!("------------------------------------------------");
            for it in items {
                let cat = if it.forced_category.is_empty() {
                    "auto".into()
                } else {
                    it.forced_category.clone()
                };
                println!(
                    "  {:>+6.1}  [{:<8}]  +{} -{}  {}  {}",
                    it.affinity_score,
                    cat,
                    it.positive_events,
                    it.negative_events,
                    bold(&it.target_key),
                    dim(&format!("({})", it.last_reason))
                );
            }
            Ok(())
        }
        MailSubcommand::Forget { target } => {
            let removed = match send_ipc_request(&DaemonRequest::MailClearFeedback {
                target: target.clone(),
            })
            .await
            {
                Ok(DaemonResponse::MailFeedbackCleared { removed }) => removed,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.clear_mail_feedback(&target)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if removed {
                println!("[omafind] Forgot learned affinity override for {target}.");
            } else {
                println!("No learned preference entry matched '{target}'.");
            }
            Ok(())
        }
        MailSubcommand::Enrich { json } => {
            match send_ipc_request(&DaemonRequest::MailEnrichHeaders).await? {
                DaemonResponse::MailEnriched {
                    enriched_count,
                    stats,
                } => {
                    if json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "enrichedCount": enriched_count,
                                "stats": stats,
                            })
                        );
                    } else {
                        println!(
                            "[omafind] Enriched {} email header envelope(s) and re-triaged {} emails: {} core, {} receipts, {} updates, {} newsletters, {} promo.",
                            enriched_count,
                            stats.total_emails,
                            stats.personal,
                            stats.receipt,
                            stats.automated,
                            stats.newsletter,
                            stats.promo
                        );
                    }
                    Ok(())
                }
                DaemonResponse::Error { message } => Err(message),
                _ => Err("Unexpected response from omafind-d while enriching headers".into()),
            }
        }
        MailSubcommand::Undo => {
            let res = match send_ipc_request(&DaemonRequest::MailUndoFeedback).await {
                Ok(DaemonResponse::MailUndone(r)) => r,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(e) if e.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.undo_last_mail_feedback()?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            println!("[omafind] {}", res.summary);
            Ok(())
        }
    }
}
