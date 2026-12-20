//! Read-only latency benchmark for the hot search paths against the real local index.
//!
//! Usage:
//!   cargo run --release -p omafind-core --example bench_search
//!   BENCH_PRAGMAS="PRAGMA cache_size=-65536;" cargo run --release -p omafind-core --example bench_search
//!
//! Opens `index.db` read-only with the same keyring-backed SQLCipher key the daemon uses, embeds the
//! probe queries once via Ollama, then reports min / p50 / max per stage over several iterations.

use omafind_core::config::load_or_init_config;
use omafind_core::db::{IndexDb, MessageFilter};
use omafind_core::ollama::OllamaClient;
use omafind_core::paths::db_path;
use omafind_core::vault::SecretVault;
use std::time::Instant;

const ITERS: usize = 6;

fn stat(label: &str, mut samples: Vec<f64>) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{label:<46} min={:8.1}  p50={:8.1}  max={:8.1} ms",
        samples[0],
        samples[samples.len() / 2],
        samples[samples.len() - 1]
    );
}

fn time<T>(label: &str, mut f: impl FnMut() -> T) {
    let mut samples = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        std::hint::black_box(f());
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    stat(label, samples);
}

fn main() -> Result<(), String> {
    let key = SecretVault::Keyring.get_or_create_db_key_blocking()?;
    let open_t = Instant::now();
    let db = IndexDb::open_readonly_with_key(&db_path(), Some(&key))?;
    println!("open_readonly: {:.1} ms", open_t.elapsed().as_secs_f64() * 1000.0);
    if let Ok(extra) = std::env::var("BENCH_PRAGMAS") {
        db.apply_pragmas(&extra)?;
        println!("applied: {extra}");
    }

    let probes = [
        "lattice architecture paper transaction cost economics",
        "keytruda infusion confirmation form",
        "rust tokio joinset best practices",
        "who was the first president of united states",
    ];
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let ollama = OllamaClient::new("http://127.0.0.1:11434")?;
    let vecs: Vec<Option<Vec<f32>>> = probes
        .iter()
        .map(|q| rt.block_on(ollama.embed("nomic-embed-text", q)).ok())
        .collect();

    for (q, v) in probes.iter().zip(&vecs) {
        println!("\n# {q}");
        time("search_documents (fts)", || {
            db.search_documents(q, None, None, true, 16).map(|h| h.len())
        });
        time("search_documents_hybrid (fts+vec)", || {
            db.search_documents_hybrid(q, v.as_deref(), None, None, true, 8)
                .map(|h| h.len())
        });
        let filter = MessageFilter {
            connector: None,
            sender: None,
            since_ts: None,
            archived: None,
            allow_private: true,
            limit: 8,
            order: Default::default(),
        };
        time("search_messages_by_filter (fts)", || {
            db.search_messages_by_filter(q, &filter).map(|h| h.len())
        });
        time("search_messages_hybrid (fts+vec)", || {
            db.search_messages_hybrid_by_filter(q, v.as_deref(), &filter)
                .map(|h| h.len())
        });
    }

    let owner_email = std::env::var("BENCH_EMAIL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            load_or_init_config()
                .ok()
                .map(|c| c.connectors.email.email_address)
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "user@example.com".to_string());

    println!("\n# triage ({owner_email})");
    time("mail_digest(7d)", || {
        db.mail_digest(&owner_email, 7, 6)
            .map(|d| d.awaiting_reply.len())
    });
    time("mail_triage_stats", || db.mail_triage_stats().map(|s| s.total_emails));
    time("  unified_awaiting_reply", || {
        db.unified_awaiting_reply(&owner_email, 7, 6)
            .map(|v| v.len())
    });
    time("  mail_receipts", || db.mail_receipts(Some(7), 6).map(|v| v.len()));
    time("  search_emails_by_category(personal)", || {
        db.search_emails_by_category("", Some("personal"), true, 24).map(|v| v.len())
    });
    time("  search_emails_by_category(newsletter)", || {
        db.search_emails_by_category("", Some("newsletter"), true, 12).map(|v| v.len())
    });
    Ok(())
}
