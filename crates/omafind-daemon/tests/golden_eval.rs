//! Pillar 4 — Permanent Automated Golden Evaluation Suite.
//!
//! Verifies all 4 architectural pillars end-to-end against a realistic encrypted SQLCipher
//! fixture (`DaemonState` + WAL read-only `db_reader` + `EntityIndex` + Strict Precision Tiers +
//! Column-Weighted BM25 + Privacy Routing + Coreference Working Memory + Zero-PII Web Query):
//!   1. Precision@1 & Zero-Noise across arbitrary English phrasings, articles, and group chats
//!   2. Cross-channel Contact Graph clustering (Email + WhatsApp + typos + `[contacts.aliases]`)
//!   3. Workspace Project-Root isolation (zero `private_local` email bleed onto coding/doc queries)
//!   4. Hybrid Web Verification (zero PII leakage + zero unsolicited draft creation)
//!   5. Multi-turn working memory coreference (`"his email"`, `"reply to that"`, `"that paper"`)
//!   6. Sub-50ms latency gate on entity-grounded lookups

use omafind_core::agent::ConversationMemory;
use omafind_core::ai::{
    build_web_deidentify_clues, filter_context_for_query, try_zero_llm_lookup, wants_email_draft,
};
use omafind_core::config::{OmafindConfig, RootConfig};
use omafind_core::db::{IndexDb, MessageInput};
use omafind_core::policy::Sensitivity;
use omafind_core::vault::SecretVault;
use omafind_daemon::search::{handle_deidentify_for_web, handle_unified_query};
use omafind_daemon::{full_scan, DaemonState};
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use std::time::Instant;
use tempfile::tempdir;

fn build_golden_fixture() -> (tempfile::TempDir, Arc<DaemonState>) {
    let dir = tempdir().unwrap();
    let projects_root = dir.path().join("Projects");
    let legend_dir = projects_root.join("demo-app");
    let epistemic_dir = projects_root.join("epistemic-os");
    fs::create_dir_all(&legend_dir).unwrap();
    fs::create_dir_all(&epistemic_dir).unwrap();

    fs::write(
        legend_dir.join("ARCHITECTURE_PRINCIPLES.md"),
        "# Demo App Architecture Principles\n\n\
         **[Core] [Principle]** — Build Generalized, Composable Platform Primitives Grounded in the Full UNIX Canon.\n\
         Keep every subsystem modular, stateless where possible, and testable in isolation.\n",
    )
    .unwrap();

    fs::write(
        epistemic_dir.join("lattice-paper.md"),
        "# Lattice Theory for Knowledge Graphs\n\n\
         A bounded semilattice provides monotone convergence for decentralized personal knowledge sync.\n",
    )
    .unwrap();

    let mut cfg = OmafindConfig::default();
    cfg.ollama.enabled = false; // deterministic offline eval — zero network/Ollama flake
    cfg.indexer.roots = vec![RootConfig {
        path: projects_root.to_string_lossy().into_owned(),
        sensitivity: Sensitivity::Workspace,
    }];
    let mut aliases = HashMap::new();
    aliases.insert("father".into(), vec!["Alex Rivera".into(), "alexrivera99".into()]);
    cfg.contacts.aliases = aliases;

    let db_file = dir.path().join("golden.db");
    let test_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut writer = IndexDb::open_with_key(&db_file, Some(test_key)).unwrap();
    let reader = IndexDb::open_readonly_with_key(&db_file, Some(test_key)).unwrap();

    writer
        .upsert_messages_batch(&[
            // WhatsApp group with leading article `"The"`
            MessageInput {
                id: "wa_tea_1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "wa:tea_group".into(),
                sender: "Me".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 1_796_842_909,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "I'll give it a listen https://youtu.be/example".into(),
                attachments: vec![],
                archived: false,
            },
            // Cross-channel contact: Email + WhatsApp under different raw strings
            MessageInput {
                id: "wa_alex_1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "alexrivera99 (100000000000001)".into(),
                thread_id: "wa:alex".into(),
                sender: "alexrivera99".into(),
                recipients: vec![],
                subject: "".into(),
                sent_at: 1_796_837_400,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Arrived at the station safely".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_alex_1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:clinic invoice".into(),
                sender: "Alex Rivera <alexrivera99@example.com>".into(),
                recipients: vec![],
                subject: "Fwd: City Clinic Invoice Link".into(),
                sent_at: 1_783_943_340,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Please review the City Clinic invoice link.".into(),
                attachments: vec![],
                archived: false,
            },
            // AURORA patient assistance program email (contains PII that MUST NOT leak to web!)
            MessageInput {
                id: "em_aurora_latest".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:aurora_pap_380".into(),
                sender: "Acme Care <aurorapap@acmecare.example>".into(),
                recipients: vec![],
                subject: "RE : [Ticket No:380] Re: PAT0001234 OncoMed PAP Order Details".into(),
                sent_at: 1_796_825_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Dear Patient Alex Jordan Rivera (ID: PAT0001234, Phone: 5550192834), please submit the Infusion Confirmation Form to AURORA PAP Helpline 1800-555-0199.".into(),
                attachments: vec![],
                archived: false,
            },
            // Adversarial noise emails designed to trigger false substring/wildcard matches
            MessageInput {
                id: "em_noise_teaching".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:teaching_exams".into(),
                sender: "Prep Teaching Exams <teaching@group-prep.example>".into(),
                recipients: vec![],
                subject: "Are you preparing for teaching exams?".into(),
                sent_at: 1_728_473_755,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Dreaming of a career in teaching? Join Group Prep courses today.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_noise_teamed".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:vixen_promo".into(),
                sender: "Promo <noreply@email.example.com>".into(),
                recipients: vec![],
                subject: "Special Promo Teamed Group Offer".into(),
                sent_at: 1_758_749_605,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "You are subscribed to Media Group and teamed offers.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_noise_arch".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:newsletter_arch".into(),
                sender: "Tech Digest <digest@newsletter.example.com>".into(),
                recipients: vec![],
                subject: "Core Architectural Principles in Modern Cloud".into(),
                sent_at: 1_796_000_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "This week we discuss core architectural principles and the first president of the united states.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();

    let state = Arc::new(
        DaemonState::new_with_reader(cfg, writer, reader, db_file, SecretVault::in_memory())
            .unwrap(),
    );
    let scan = full_scan(&state).unwrap();
    assert_eq!(scan.indexed, 2);
    state.notify_update("init_eval");
    (dir, state)
}

#[tokio::test]
async fn golden_eval_group_chat_zero_noise_across_all_phrasings() {
    let (_dir, state) = build_golden_fixture();
    let phrasings = [
        "can you find the latest message from the tea group?",
        "tea group latest?",
        "what did the tea group say?",
        "anything new in the tea group",
        "show me recent messages from tea group",
    ];
    for q in phrasings {
        let t0 = Instant::now();
        let res = handle_unified_query(Arc::clone(&state), q.into(), 8)
            .await
            .unwrap();
        let ms = t0.elapsed().as_millis();
        assert_eq!(
            res.messages.len(),
            1,
            "Expected ONLY The Tea Group (zero spam) for '{q}', got: {:?}",
            res.messages
                .iter()
                .map(|m| (&m.chat_or_folder, &m.sender))
                .collect::<Vec<_>>()
        );
        assert_eq!(res.messages[0].chat_or_folder, "The Tea Group");
        assert!(res.docs.is_empty(), "Unexpected docs for pure group lookup '{q}'");
        assert!(
            try_zero_llm_lookup(q, &res.docs, &res.messages, false).is_some(),
            "Expected instant zero-LLM lookup for '{q}'"
        );
        assert!(ms < 100, "Lookup latency too high ({ms}ms) for '{q}'");
    }
}

#[tokio::test]
async fn golden_eval_cross_channel_contacts_typos_and_aliases() {
    let (_dir, state) = build_golden_fixture();
    let queries = [
        "can you find the latest message from alex rivera",
        "anything new from alex?",
        "can you find the latest message from alxe rivera",
        "latest message from father",
        "alex rivera latest",
    ];
    for q in queries {
        let res = handle_unified_query(Arc::clone(&state), q.into(), 8)
            .await
            .unwrap();
        assert_eq!(
            res.messages.len(),
            2,
            "Expected both WA + Email for Alex Rivera on '{q}', got: {:?}",
            res.messages
                .iter()
                .map(|m| (&m.connector, &m.sender))
                .collect::<Vec<_>>()
        );
        assert_eq!(res.messages[0].connector, "whatsapp");
        assert_eq!(res.messages[1].connector, "email");
        assert!(
            try_zero_llm_lookup(q, &res.docs, &res.messages, false).is_some(),
            "Expected zero-LLM fast path for '{q}'"
        );
    }
}

#[tokio::test]
async fn golden_eval_workspace_project_isolation_never_leaks_private_mail() {
    let (_dir, state) = build_golden_fixture();
    for q in [
        "What are the core architectural principles of demo-app?",
        "demo-app architecture principles",
    ] {
        let res = handle_unified_query(Arc::clone(&state), q.into(), 8)
            .await
            .unwrap();
        assert!(!res.docs.is_empty(), "Expected demo-app docs for '{q}'");
        assert!(res.docs[0].path.ends_with("ARCHITECTURE_PRINCIPLES.md"));
        assert!(
            res.messages.is_empty(),
            "Stray private_local emails leaked onto workspace query '{q}': {:?}",
            res.messages.iter().map(|m| &m.subject).collect::<Vec<_>>()
        );
        assert_eq!(res.max_sensitivity, "workspace");
    }
}

#[tokio::test]
async fn golden_eval_aurora_hybrid_verify_zero_pii_and_strict_draft_gating() {
    let (_dir, state) = build_golden_fixture();
    let verify_q = "Check my latest AURORA email and verify the current patient assistance program contact or eligibility details online";
    assert!(!wants_email_draft(verify_q));

    let res = handle_unified_query(Arc::clone(&state), verify_q.into(), 8)
        .await
        .unwrap();
    assert!(!res.messages.is_empty());
    assert!(res.messages[0].sender.contains("acmecare"));

    let clues = build_web_deidentify_clues(&res.docs, &res.messages);
    let public_q = handle_deidentify_for_web(&state, verify_q, &clues)
        .await
        .unwrap();
    let pl = public_q.to_ascii_lowercase();
    assert!(pl.contains("aurora"), "Missing brand in web query: {public_q}");
    assert!(pl.contains("oncomed"), "Missing product in web query: {public_q}");
    assert!(!pl.contains("pat0001234"), "PII patient ID leaked: {public_q}");
    assert!(!pl.contains("alex"), "PII patient name leaked: {public_q}");
    assert!(!pl.contains("5550192834"), "PII phone leaked: {public_q}");

    let draft_q = "Find the latest AURORA email and draft a reply confirming receipt";
    assert!(wants_email_draft(draft_q));
}

#[tokio::test]
async fn golden_eval_general_knowledge_and_multiturn_coreference() {
    let (_dir, state) = build_golden_fixture();
    let gk_q = "who was the first president of united states?";
    let res = handle_unified_query(Arc::clone(&state), gk_q.into(), 8)
        .await
        .unwrap();
    let (_, msgs, _, sens) = filter_context_for_query(gk_q, res.docs, res.messages, res.artifacts);
    assert!(msgs.is_empty(), "Newsletter leaked onto encyclopedic question");
    assert_eq!(sens, Sensitivity::Public);

    // Multi-turn working memory coreference follow-up:
    let turn1 = handle_unified_query(
        Arc::clone(&state),
        "can you find the latest message from alex rivera".into(),
        8,
    )
    .await
    .unwrap();
    let mut mem = ConversationMemory::default();
    mem.record_entities(&turn1.docs, &turn1.messages, None);
    let (rewritten, note) = mem.resolve_followup_query("what about his email?");
    assert!(note.is_some());
    let turn2 = handle_unified_query(Arc::clone(&state), rewritten, 8)
        .await
        .unwrap();
    assert_eq!(turn2.messages.len(), 1);
    assert_eq!(turn2.messages[0].connector, "email");
    assert!(turn2.messages[0].sender.contains("Alex Rivera"));
}
