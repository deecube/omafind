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

#[tokio::test]
async fn golden_eval_recency_distractor_and_contraction_immunity() {
    let (_dir, state) = build_golden_fixture();
    {
        let mut db = state.db.lock().unwrap();
        db.upsert_messages_batch(&[
            // 4 newer high-DF "Bank" distractors (newest at 1_800_000_999)
            MessageInput {
                id: "em_bank_1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:bank_1".into(),
                sender: "ICICI Bank <alerts@icicibank.example>".into(),
                recipients: vec![],
                subject: "Loan Against Shares, just for you!".into(),
                sent_at: 1_800_000_999,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Instant credit line contact information inside.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_bank_2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:bank_2".into(),
                sender: "HDFC Bank <alerts@hdfcbank.example>".into(),
                recipients: vec![],
                subject: "Monthly Statement".into(),
                sent_at: 1_800_000_800,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Statement available.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_bank_3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:bank_3".into(),
                sender: "Axis Bank <alerts@axisbank.example>".into(),
                recipients: vec![],
                subject: "Card Update".into(),
                sent_at: 1_800_000_700,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Card update.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_bank_4".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:bank_4".into(),
                sender: "State Bank <alerts@sbi.example>".into(),
                recipients: vec![],
                subject: "UPI Alert".into(),
                sent_at: 1_800_000_600,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "UPI alert.".into(),
                attachments: vec![],
                archived: false,
            },
            // Older target sender (`kiran papv3`), MUST win rank #1 despite newer bank distractors!
            MessageInput {
                id: "em_kiran_1".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:kiran_infusion".into(),
                sender: "kiran papv3 <kiranpapv3@msdpap.example>".into(),
                recipients: vec![],
                subject: "Re: Infusion confirmation form".into(),
                sent_at: 1_796_810_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Thank you for submitting the form. Call Helpline 1800-555-0144.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_kiran_2".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:kiran_rx".into(),
                sender: "kiran papv3 <kiranpapv3@msdpap.example>".into(),
                recipients: vec![],
                subject: "Re: Prescription".into(),
                sent_at: 1_796_700_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Received prescription for cycle 4.".into(),
                attachments: vec![],
                archived: false,
            },
            MessageInput {
                id: "em_kiran_3".into(),
                connector: "email".into(),
                chat_or_folder: "INBOX".into(),
                thread_id: "subj:kiran_keytruda".into(),
                sender: "kiran papv3 <kiranpapv3@msdpap.example>".into(),
                recipients: vec![],
                subject: "Re: Keytruda Patient Assistance Program Enrollment".into(),
                sent_at: 1_796_600_000,
                sensitivity: Sensitivity::PrivateLocal,
                body_text: "Approved under KIRAN Keytruda PAP for patient Alex Jordan Rivera.".into(),
                attachments: vec![],
                archived: false,
            },
        ])
        .unwrap();
    }
    state.notify_update("add_kiran_and_banks");

    for q in [
        "Whats the latest email from KIRAN and Whats their contact information?",
        "whats the latest kiran email?",
        "check my latest Kiran email and verify the current patient assistance program contact",
    ] {
        let res = handle_unified_query(Arc::clone(&state), q.into(), 8)
            .await
            .unwrap();
        assert!(!res.messages.is_empty(), "No messages returned for '{q}'");
        assert!(
            res.messages[0].sender.to_ascii_lowercase().contains("kiran"),
            "Distractor hijacked rank #1 for '{q}': got {:?}",
            res.messages[0].sender
        );
        assert!(
            !res.messages
                .iter()
                .any(|m| m.sender.to_ascii_lowercase().contains("icici")),
            "ICICI Bank distractor leaked into results for '{q}'"
        );
    }

    // Generic workflow subjects (`Re: Infusion confirmation form`, `Re: Prescription`) must be
    // cleaned while preserving the org brand & product (`Keytruda`) from the 3rd email!
    let verify_q = "check my latest Kiran email and verify the current patient assistance program contact";
    let res = handle_unified_query(Arc::clone(&state), verify_q.into(), 8)
        .await
        .unwrap();
    let clues = build_web_deidentify_clues(&res.docs, &res.messages);
    let public_q = handle_deidentify_for_web(&state, verify_q, &clues)
        .await
        .unwrap();
    let pl = public_q.to_ascii_lowercase();
    assert!(pl.contains("kiran"), "Missing brand kiran in: {public_q}");
    assert!(
        pl.contains("keytruda"),
        "Missing product keytruda from deeper thread clue in: {public_q}"
    );
    assert!(
        !pl.contains("infusion") && !pl.contains("prescription"),
        "Workflow subject noise leaked into web query: {public_q}"
    );
    assert!(
        !pl.contains("alex"),
        "Personal PII name leaked into web query: {public_q}"
    );
}

#[tokio::test]
async fn golden_eval_self_chat_recall_via_myself_alias() {
    let (_dir, state) = build_golden_fixture();
    {
        let mut db = state.db.lock().unwrap();
        db.upsert_messages_batch(&[MessageInput {
            id: "wa_self_1".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "Me (Self)".into(),
            thread_id: "wa:self".into(),
            sender: "Me (Self)".into(),
            recipients: vec![],
            subject: "".into(),
            sent_at: 1_796_900_000,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Remember to benchmark Qwen 3B context cache".into(),
            attachments: vec![],
            archived: false,
        }])
        .unwrap();
    }
    state.notify_update("add_self_chat");

    for q in [
        "what message did I send to myself earlier?",
        "latest whatsapp to myself",
    ] {
        let res = handle_unified_query(Arc::clone(&state), q.into(), 8)
            .await
            .unwrap();
        assert!(!res.messages.is_empty(), "Self-chat missed for '{q}'");
        assert_eq!(res.messages[0].chat_or_folder, "Me (Self)");
        assert!(res.messages[0].snippet.contains("benchmark Qwen 3B"));
    }
}

#[tokio::test]
async fn golden_eval_remote_audit_log_lifecycle_and_secret_redaction() {
    use omafind_core::db::{RemoteAuditRecord, RemoteAuditUpdate};

    let (_dir, state) = build_golden_fixture();
    {
        let db = state.db.lock().unwrap();
        let rec = RemoteAuditRecord {
            id: "aud-eval-1".into(),
            wa_message_id: "wa-msg-99".into(),
            verb: "/sh".into(),
            command_text: "/sh export TOKEN=ghp_1234567890abcdefghijklmnopqrstuvwx && uptime".into(),
            status: "awaiting_confirm".into(),
            challenge_code: Some("7X4M".into()),
            confirm_msg_id: None,
            job_id: None,
            conversation_id: None,
            trace_steps: vec!["Awaiting /ok 7X4M".into()],
            response_text: "Reply /ok 7X4M to run.".into(),
            created_at: 1_796_950_000,
            updated_at: 1_796_950_000,
            elapsed_ms: None,
        };
        db.upsert_remote_audit(&rec).unwrap();
        db.update_remote_audit_state(
            "aud-eval-1",
            &RemoteAuditUpdate {
                status: "completed",
                trace_note: Some("Job j-42 exited 0"),
                confirm_msg_id: Some("wa-confirm-100"),
                job_id: Some("j-42"),
                response_text: Some(
                    "up 3 days, load average: 0.12 (key sk-ant-api03-secretvalue1234567890)",
                ),
                elapsed_ms: Some(850),
                ..Default::default()
            },
        )
        .unwrap();
    }

    let reader = state.db_reader.lock().unwrap();
    let entries = reader.list_remote_audit(10, Some("completed")).unwrap();
    assert_eq!(entries.len(), 1);
    let e = &entries[0];
    assert_eq!(e.verb, "/sh");
    assert_eq!(e.challenge_code.as_deref(), Some("7X4M"));
    assert_eq!(e.confirm_msg_id.as_deref(), Some("wa-confirm-100"));
    assert_eq!(e.job_id.as_deref(), Some("j-42"));
    assert_eq!(e.trace_steps.len(), 2);
    assert_eq!(e.elapsed_ms, Some(850));
    assert!(
        !e.command_text.contains("ghp_123456"),
        "GitHub token was not redacted in audit log!"
    );
    assert!(
        !e.response_text.contains("sk-ant-api03-secretvalue"),
        "API key was not redacted in audit response!"
    );
}

#[tokio::test]
async fn golden_eval_paper_excludes_build_logs_strips_fts_brackets_and_pins_followup() {
    let (dir, state) = build_golden_fixture();
    let paper_dir = dir.path().join("Projects/demo-app/docs/paper");
    let distractor_dir = dir.path().join("Projects/epistemic-os");
    fs::create_dir_all(&paper_dir).unwrap();

    // 1. Write a noisy LaTeX `.log` build artifact alongside the authored `.tex` paper and distractors.
    fs::write(
        paper_dir.join("lattice_architecture_paper.log"),
        "This is pdfTeX, Version 3.141592653\n\
         (./lattice_architecture_paper.tex lattice architecture paper Overfull \\hbox)\n"
            .repeat(40),
    )
    .unwrap();
    let tex_path = paper_dir.join("lattice_architecture_paper.tex");
    let middle_filler = "Section 2 details transaction cost economics and governed Alloy semantic compilation across multi-engine deployments.\n".repeat(26);
    fs::write(
        &tex_path,
        format!(
            "\\title{{Composable, Semantic-Driven BI with Lattice}}\n\
             \\author{{Debdeep Dey \\and Rajkiran Kokatnur}}\n\
             \\begin{{abstract}}\n\
             Enterprise business intelligence in regulated banks faces an economic and architectural impasse. \
             Firms invest heavily in governed semantic modeling with FINOS Legend and Alloy lakehouse storage. \
             Generative AI has broken that equilibrium by collapsing upfront dashboard build costs toward zero. \
             Analysts now prompt language models to build standalone views in minutes while the firm absorbs governance risk. \
             This paper presents the economic case, design philosophy, and technical architecture of Lattice.\n\
             \\end{{abstract}}\n\n\
             {middle_filler}\n\
             \\section{{Product and Technical Philosophy}}\n\
             Engineering discussions often reduce the UNIX philosophy to three slogans: do one thing well, use pipes, stay minimal. \
             The underlying systems canon—spanning McIlroy, Pike, Gancarz, and Raymond—shapes Lattice's day-to-day product mechanics in five concrete ways.\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("Projects/demo-app/PRODUCT_DESIGN_PHILOSOPHY.md"),
        "# Lattice + ENTITLE // IAM — Product & Systems Design Philosophy\n\
         Most engineering write-ups reduce UNIX to modularity + pipes + minimalism.\n",
    )
    .unwrap();
    fs::write(
        distractor_dir.join("Generate table of contents.md"),
        "# Generate table of contents\nExtract the actual text contents from chapters and sections.\n",
    )
    .unwrap();

    full_scan(&state).unwrap();

    // Turn 1: `"can you get me the top 5 sentences from the lattice architecture paper?"`
    let q1 = "can you get me the top 5 sentences from the lattice architecture paper?";
    assert!(
        try_zero_llm_lookup(q1, &[], &[], false).is_none(),
        "Sentence extraction must NEVER short-circuit to zero-LLM file listing!"
    );
    let res1 = handle_unified_query(Arc::clone(&state), q1.into(), 8)
        .await
        .unwrap();
    assert!(!res1.docs.is_empty());
    assert!(
        res1.docs
            .iter()
            .all(|d| !d.path.ends_with(".log")),
        "Compiler/runtime `.log` files must never pollute document search results: {:?}",
        res1.docs.iter().map(|d| &d.path).collect::<Vec<_>>()
    );
    let top_doc = &res1.docs[0];
    assert!(
        top_doc.path.ends_with("lattice_architecture_paper.tex"),
        "Expected authored lattice_architecture_paper at #1, got {}",
        top_doc.path
    );
    assert!(
        !top_doc.snippet.contains("[Lattice]") && !top_doc.snippet.contains("[paper]"),
        "FTS highlight brackets leaked into snippet: {}",
        top_doc.snippet
    );
    assert!(
        top_doc
            .snippet
            .contains("Enterprise business intelligence in regulated banks faces an economic"),
        "Full centered chunk prose (not a 36-token truncation) must be preserved in snippet: {}",
        top_doc.snippet
    );

    // Turn 2A: Swipe-reply `"I want the text from the actual contents of the paper"`
    let mut mem = ConversationMemory::default();
    mem.record_entities(&res1.docs, &res1.messages, None);
    mem.record_turn(q1, "Initial summary");

    let q2a = "I want the text from the actual contents of the paper";
    let followup_a = mem.resolve_followup(q2a, true);
    assert_eq!(
        followup_a.pinned_doc_path.as_deref(),
        Some(top_doc.path.as_str()),
        "Turn 2A `'the paper'` must pin Turn 1's active paper instead of running a noisy global search!"
    );

    // Turn 2B: Exact WhatsApp swipe-reply `"Can you get me the section where the product philosophy is mentioned?"`
    // Must pin `lattice_architecture_paper.tex` (NOT `PRODUCT_DESIGN_PHILOSOPHY.md`), never trigger
    // unrequested web search, and rank the dedicated `\section{Product and Technical Philosophy}` chunk #1!
    let q2b = "Can you get me the section where the product philosophy is mentioned?";
    let decision_b = omafind_core::dialogue::resolve_structural_fallback(q2b, &mem, true);
    assert_eq!(
        decision_b.pinned_doc_path.as_deref(),
        Some(top_doc.path.as_str())
    );
    assert_eq!(decision_b.search_keywords, "product philosophy");
    assert!(!decision_b.needs_web);
    assert_eq!(
        omafind_core::ai::classify_privacy_route(q2b, Sensitivity::PrivateLocal, true, true),
        omafind_core::ai::PrivacyRoute::LocalOllama,
        "Local section inquiry must NEVER trigger unrequested HybridSplit Tavily web search!"
    );

    let fake_vec = vec![0.25_f32; 8];
    let section_hits = state
        .db_reader
        .lock()
        .unwrap()
        .search_documents_hybrid(
            &decision_b.search_keywords,
            Some(&fake_vec),
            decision_b.pinned_doc_path.as_deref(),
            None,
            true,
            4,
        )
        .unwrap();
    assert!(
        !section_hits.is_empty(),
        "In-document chunk search returned 0 sections"
    );
    assert!(
        section_hits[0].start_line > 1,
        "Expected interior section chunk (> L1), got L{}",
        section_hits[0].start_line
    );
    assert!(
        section_hits[0]
            .snippet
            .contains("Product and Technical Philosophy")
            && section_hits[0].snippet.contains("five concrete ways"),
        "Expected dedicated Product and Technical Philosophy section at #1, got: {}",
        section_hits[0].snippet
    );
}

#[tokio::test]
async fn golden_noisy_newsletter_inbox_never_corrupts_technical_plan_queries() {
    let (_dir, state) = build_golden_fixture();
    let projects_root = std::path::PathBuf::from(&state.config.indexer.roots[0].path);
    let omafind_agent_dir = projects_root.join("omafind").join("agent");
    fs::create_dir_all(&omafind_agent_dir).unwrap();
    fs::write(
        omafind_agent_dir.join("react.rs"),
        "//! omafind bounded ReAct agent loop with structured error recovery and tool dedup.\n\
         pub fn run_react_loop() { /* bounded retries + compaction */ }\n",
    )
    .unwrap();
    full_scan(&state).unwrap();

    // Seed 60 realistic noisy newsletter/brand/bank senders with role email local-parts.
    let mut noisy_msgs = Vec::new();
    let role_senders = [
        ("Canva Design School", "design@canva.example"),
        ("Signal Research Daily", "research@signal.example"),
        ("Acme Security Digest", "security@acme.example"),
        ("Cloud Systems Weekly", "system@cloud.example"),
        ("Rust Error Recovery Lab", "recovery@rustlab.example"),
        ("Studio Pattern Editorial", "editorial@pattern.example"),
    ];
    for (i, (name, addr)) in role_senders.iter().enumerate() {
        noisy_msgs.push(MessageInput {
            id: format!("noise_role_{i}"),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: format!("t_noise_{i}"),
            sender: format!("{name} <{addr}>"),
            recipients: vec![],
            subject: format!("Weekly issue #{i}"),
            sent_at: 1_796_900_000 + i as i64,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Newsletter body content.".into(),
            attachments: vec![],
            archived: false,
        });
    }
    for i in 0..54 {
        noisy_msgs.push(MessageInput {
            id: format!("noise_bulk_{i}"),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: format!("t_bulk_{i}"),
            sender: format!("Brand{i} Product Updates <updates@brand{i}.example>"),
            recipients: vec![],
            subject: format!("Update {i}"),
            sent_at: 1_796_000_000 + i as i64,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: "Product newsletter.".into(),
            attachments: vec![],
            archived: false,
        });
    }
    state
        .db
        .lock()
        .unwrap()
        .upsert_messages_batch(&noisy_msgs)
        .unwrap();
    state.notify_update("email");

    let query = "compare the design of omafind's agent loop with standard ReAct error recovery and check latest Rust tokio JoinSet best practices";
    let idx = state.entity_index();
    let pseudo = omafind_core::planner::pseudonymize_for_cloud_planner(query, &idx, &[], &[]);
    assert!(
        pseudo.verify_roundtrip_invariant(query).is_ok(),
        "roundtrip invariant violated: {:?}",
        pseudo.verify_roundtrip_invariant(query)
    );
    assert_eq!(pseudo.rehydrate(&pseudo.sanitized_query), query);
    assert!(
        !pseudo.sanitized_query.contains("PERSON_"),
        "technical query falsely masked as PERSON: {}",
        pseudo.sanitized_query
    );

    let res = handle_unified_query(Arc::clone(&state), "omafind agent loop error recovery".into(), 6)
        .await
        .unwrap();
    assert!(
        res.docs
            .iter()
            .any(|d| d.path.ends_with("omafind/agent/react.rs")),
        "expected omafind/agent/react.rs in doc hits, got: {:?}",
        res.docs.iter().map(|d| &d.path).collect::<Vec<_>>()
    );
}

#[test]
fn golden_real_world_html_only_emails_sanitize_cleanly_without_raw_css() {
    let ken_html = concat!(
        "<!DOCTYPE html><head><style type=\"text/css\">#email-template{margin:auto;} p{font-family:Georgia;}</style></head>",
        "<body><div class=\"for_preview\" style=\"display: none !important\">Hidden preheader preview</div>",
        "<div class=\"mobile-only\" style=\"padding-bottom:30px;display:none;\"><table><tr><td><p>Mobile header<div></div><p>View</td></tr></table></div>",
        "<p>Good Morning Reader,</p>",
        "<p>Months before the CEO resigned, the parent board created three new committees.</p>",
        "<p><a href=\"https://example.org/story/board-overhaul?utm_source=daily&fbclid=xyz\">Read the full story</a></p>",
        "</body>"
    );

    let clean = omafind_core::email_html::SanitizedEmailBody::from_mime(None, Some(ken_html));
    assert!(!omafind_core::email_html::looks_like_raw_html(clean.as_str()));
    assert!(!clean.as_str().contains("#email-template"));
    assert!(!clean.as_str().contains("Hidden preheader"));
    assert!(!clean.as_str().contains("Mobile header"));
    assert!(clean.as_str().contains("Good Morning Reader,\n\nMonths before the CEO resigned"));
    assert!(clean.as_str().contains("Read the full story [1]"));
    assert!(clean.as_str().contains("[1] https://example.org/story/board-overhaul"));

    // Verify DB self-healing cleans any legacy raw-HTML row and refreshes FTS5.
    let (_dir, state) = build_golden_fixture();
    {
        let mut db = state.db.lock().unwrap();
        db.upsert_messages_batch(&[MessageInput {
            id: "legacy_html_1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t_legacy_html".into(),
            sender: "The Editorial <info@editorial.example>".into(),
            recipients: vec![],
            subject: "Board Overhaul".into(),
            sent_at: 1_796_950_000,
            sensitivity: Sensitivity::PrivateLocal,
            body_text: ken_html.into(),
            attachments: vec![],
            archived: false,
        }])
        .unwrap();
        let repaired = db.repair_raw_html_email_bodies().unwrap();
        assert_eq!(repaired, 1);
        let thread = db.get_thread("t_legacy_html", true, 5).unwrap();
        assert_eq!(thread.len(), 1);
        assert!(!omafind_core::email_html::looks_like_raw_html(&thread[0].body_text));
        assert!(thread[0].body_text.contains("Months before the CEO resigned"));
    }
}

#[test]
fn golden_digest_source_parity_and_citation_grounding() {
    use omafind_core::agent::audit_grounded_citations;
    use omafind_core::db::{MailAwaitReplyItem, MailDigest, MessageHit, DIGEST_SOURCE_CAP};
    use omafind_core::sources::SourceRef;

    let make_hit = |i: usize, connector: &str, cat: &str| MessageHit {
        id: format!("id_{i}"),
        connector: connector.into(),
        chat_or_folder: "INBOX".into(),
        thread_id: format!("thr_{i}"),
        sender: format!("Sender {i} <s{i}@example.org>"),
        subject: format!("Digest item {i}"),
        sent_at: 1_797_000_000 + i as i64,
        sensitivity: "private_local".into(),
        snippet: format!("Important snippet {i}"),
        attachments: vec![],
        score: 1.0,
        archived: false,
        mail_category: cat.into(),
    };

    let digest = MailDigest {
        since_days: 7,
        awaiting_reply: vec![MailAwaitReplyItem {
            thread_id: "thr_0".into(),
            latest_message_id: "email:primary:<kiran-0>".into(),
            channel: "email".into(),
            sender: "Kiran <kiran@clinic.example>".into(),
            subject: "Pending Form".into(),
            sent_at: 1_797_000_000,
            days_waiting: 2,
            snippet: "Please send the signed form.".into(),
            category: "personal".into(),
            signal_reason: "urgent ask".into(),
            signal_score: 0.95,
        }],
        wa_highlights: (1..=3).map(|i| make_hit(i, "whatsapp", "")).collect(),
        recent_receipts: (4..=8).map(|i| make_hit(i, "email", "receipt")).collect(),
        recent_personal: (9..=12).map(|i| make_hit(i, "email", "personal")).collect(),
        notable_newsletters: (13..=15).map(|i| make_hit(i, "email", "newsletter")).collect(),
        ..Default::default()
    };

    let hits = digest.to_message_hits();
    assert_eq!(hits.len(), 16);
    assert!(hits.len() <= DIGEST_SOURCE_CAP);

    let sources: Vec<SourceRef> = hits
        .iter()
        .take(DIGEST_SOURCE_CAP)
        .enumerate()
        .map(|(idx, h)| SourceRef::from_message(idx + 1, h))
        .collect();
    assert_eq!(sources.len(), 16, "Sources drawer must expose all 16 digest items");

    let md = digest.format_markdown();
    for n in 1..=16 {
        assert!(md.contains(&format!("[M{n}]")), "digest markdown missing [M{n}]");
    }
    let phantom = audit_grounded_citations(&md, &sources, &[]);
    assert!(
        phantom.is_empty(),
        "digest markdown contained phantom citations: {phantom:?}"
    );
}

#[test]
fn golden_interactive_backpressure_defers_background_work() {
    let (_dir, state) = build_golden_fixture();
    assert!(
        state.is_interactive_quiet(60),
        "fresh daemon should allow background embedding/backfill when idle"
    );
    state.mark_interactive_activity();
    assert!(
        !state.is_interactive_quiet(60),
        "active interactive turn must immediately defer background work"
    );
    assert!(
        state.is_interactive_quiet(0),
        "zero-second window should always be quiet"
    );
}
