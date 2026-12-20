use super::chat::render_plan_progress_card;
use super::draw_ui;
use super::helpers::{clean_preview_excerpt, format_compact_date, wrap_words};
use crate::state::{AppState, MailFilterTab, PreviewContent, ResultItem, ScopeTab, UiMode};
use crate::theme::ThemePalette;
use ratatui::text::Line;
use omafind_core::agent::{PlanSnapshot, PlanStepStatus, PlanStepView};

fn line_text(line: &Line<'_>) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

#[test]
fn plan_progress_card_renders_live_collapsed_and_expanded_blueprint() {
    let theme = ThemePalette::default();
    let mut plan = PlanSnapshot {
        planner_label: "neon-low".into(),
        zero_pii: true,
        intent_label: "web verify".into(),
        compile_ms: Some(3800),
        compiling: true,
        steps: vec![
            PlanStepView {
                id: "s1".into(),
                label: "Search AURORA emails".into(),
                tool: "search_messages".into(),
                depends_on: Vec::new(),
                status: PlanStepStatus::Completed,
                summary: Some("1 message(s)".into()),
                elapsed_ms: Some(42),
            },
            PlanStepView {
                id: "s2".into(),
                label: "Verify eligibility online".into(),
                tool: "search_web".into(),
                depends_on: vec!["s1".into()],
                status: PlanStepStatus::Running,
                summary: None,
                elapsed_ms: None,
            },
        ],
        blueprint: vec![
            "Summarize AURORA email dates.".into(),
            "Compare against verified online rules.".into(),
        ],
        synth_model: "qwen2.5:3b".into(),
        synth_status: PlanStepStatus::Pending,
        synth_ms: None,
        fallback_note: None,
    };

    // Phase 0 (`compiling = true`) shows immediate compilation card.
    let mut compiling_lines = Vec::new();
    render_plan_progress_card(&mut compiling_lines, &plan, true, false, true, None, &theme, 96);
    let comp_joined: String = compiling_lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(comp_joined.contains("compiling"));
    assert!(comp_joined.contains("Pseudonymizing entities"));

    // Live streaming state shows full DAG, zero-PII badge, progress 1/3, and `← s1` dep arrow.
    plan.compiling = false;
    let mut live_lines = Vec::new();
    render_plan_progress_card(&mut live_lines, &plan, true, false, true, None, &theme, 96);
    let live_joined: String = live_lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
    assert!(live_joined.contains("Plan · neon-low"));
    assert!(live_joined.contains("zero-PII"));
    assert!(live_joined.contains("1/3"));
    assert!(live_joined.contains("← s1"));
    assert!(live_joined.contains("Synthesize locally · qwen2.5:3b"));

    // Completed collapsed state reduces to a crisp single summary line with compile time.
    plan.steps[1].status = PlanStepStatus::Completed;
    plan.synth_status = PlanStepStatus::Completed;
    let mut collapsed_quiet = Vec::new();
    render_plan_progress_card(&mut collapsed_quiet, &plan, false, false, false, None, &theme, 96);
    let col_quiet_joined: String = collapsed_quiet
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(col_quiet_joined.contains("✓ 3/3 steps (3.8s plan)"));
    assert!(!col_quiet_joined.contains("Ctrl+T inspect"));

    let mut collapsed = Vec::new();
    render_plan_progress_card(&mut collapsed, &plan, false, false, true, None, &theme, 96);
    let col_joined: String = collapsed.iter().map(line_text).collect::<Vec<_>>().join("\n");
    assert!(col_joined.contains("✓ 3/3 steps (3.8s plan)"));
    assert!(col_joined.contains("Ctrl+T inspect"));
    assert!(!col_joined.contains("Blueprint"));

    // Expanded (`Ctrl+T`) reveals full completed DAG + Blueprint instructions.
    let mut expanded = Vec::new();
    render_plan_progress_card(&mut expanded, &plan, false, true, true, None, &theme, 96);
    let exp_joined: String = expanded.iter().map(line_text).collect::<Vec<_>>().join("\n");
    assert!(exp_joined.contains("Blueprint"));
    assert!(exp_joined.contains("Compare against verified online rules."));
    assert!(!exp_joined.contains("fallback"));

    // Secondary cloud planner (Claude Opus 5.5 Low) shows an explicit `↻ fallback` chip + reason
    // in both collapsed and expanded cards.
    plan.planner_label = "opus-low".into();
    plan.fallback_note = Some("neon-low quota exhausted".into());
    let mut fb_col = Vec::new();
    render_plan_progress_card(&mut fb_col, &plan, false, false, true, None, &theme, 120);
    let fb_col_joined: String = fb_col.iter().map(line_text).collect::<Vec<_>>().join("\n");
    assert!(fb_col_joined.contains("Plan · opus-low"));
    assert!(fb_col_joined.contains("↻ fallback"));
    assert!(!fb_col_joined.contains("quota"));
    let mut fb_exp = Vec::new();
    render_plan_progress_card(&mut fb_exp, &plan, false, true, true, None, &theme, 120);
    let fb_exp_joined: String = fb_exp.iter().map(line_text).collect::<Vec<_>>().join("\n");
    assert!(fb_exp_joined.contains("↻ fallback"));
    assert!(!fb_exp_joined.contains("neon-low"));
}

#[test]
fn split_pane_left_cards_align_rails_strip_markdown_and_never_overflow() {
    use crate::state::{TuiLaunchOptions, UiMode};
    use omafind_core::agent::{PersistedChatThread, PersistedChatTurn};
    use omafind_core::db::{DocumentHit, MessageHit, RemoteAuditRecord};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    let mut app = AppState::new(TuiLaunchOptions::default());
    let theme = app.theme;

    // 1. Clean preview excerpt sanitizer strips Markdown, headers, fences, and `*◆ omafind*` prefixes.
    let dirty = "*◆ omafind* · local [e6433a59]\n────────────\n### 4.1 **Five Governing Axioms**\n> *Axiom 1:* Zero `semantic` drift across [Alloy](https://example.org).\n```rust\nlet x = 1;\n```";
    let cleaned = clean_preview_excerpt(dirty);
    assert_eq!(
        cleaned,
        "4.1 Five Governing Axioms Axiom 1: Zero semantic drift across Alloy."
    );

    // 2. `/search` split-pane left cards: full-height 2-row `▎` rail + uniform rectangular selection bg.
    app.mode = UiMode::Search;
    app.items = vec![
        ResultItem::Document(DocumentHit {
            path: "/home/user/Projects/demo/lattice_architecture_paper.pdf".into(),
            title: "lattice_architecture_paper.pdf".into(),
            source_type: "pdf".into(),
            sensitivity: "workspace".into(),
            start_line: 459,
            end_line: 506,
            snippet: "### 4 **Product and Technical Philosophy**\nFive governing axioms.".into(),
            score: 29.8,
        }),
        ResultItem::Message(MessageHit {
            id: "wa1".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "The Tea Group".into(),
            thread_id: "wa:tea".into(),
            sender: "Alex Rivera (10000000001)".into(),
            subject: String::new(),
            sent_at: 1_796_900_000,
            sensitivity: "private_local".into(),
            snippet: "[2026-12-10 18:00:00] Alex: Meeting at **7pm**!".into(),
            attachments: Vec::new(),
            score: 12.0,
            archived: false,
            mail_category: String::new(),
        }),
    ];
    app.selected = 0;

    let mut term = Terminal::new(TestBackend::new(120, 28)).unwrap();
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let search_rect = app.last_layout.search_list;
    assert!(search_rect.width >= 40);

    // Count rows in the left pane that begin with `   ▎` (3-cell grid + continuous 2-row selection rail).
    let buf = term.backend().buffer();
    let mut rail_rows = Vec::new();
    let mut left_text = String::new();
    for y in search_rect.y..search_rect.y + search_rect.height {
        let row_str: String = (search_rect.x..search_rect.x + search_rect.width)
            .map(|x| buf[(x, y)].symbol())
            .collect();
        if row_str.contains('▎') {
            rail_rows.push((y, row_str.clone()));
            // Verify uniform rectangular `bg_selection` across the selected card interior.
            assert_eq!(buf[(search_rect.x + 3, y)].bg, theme.bg_selection);
            assert_eq!(
                buf[(search_rect.x + search_rect.width - 3, y)].bg,
                theme.bg_selection
            );
        }
        left_text.push_str(&row_str);
        left_text.push('\n');
    }
    assert!(
        rail_rows.len() >= 4 && rail_rows.windows(2).all(|w| w[1].0 == w[0].0 + 1),
        "Selected wrapped card must render a continuous full-height ▎ rail across pad + text rows:\n{left_text}"
    );
    // Top and bottom rows of the highlighted card should be clean vertical padding inside `bg_selection`.
    assert_eq!(rail_rows.first().unwrap().1.replace('▎', " ").trim(), "");
    assert_eq!(rail_rows.last().unwrap().1.replace('▎', " ").trim(), "");
    assert!(left_text.contains("PDF "));
    assert!(left_text.contains("L459"));
    assert!(left_text.contains("Five governing"));
    assert!(left_text.contains("WA  "));
    assert!(!left_text.contains("**Product"));

    // 3. `/history` split-pane strips raw `[WA]` prefix into clean `WA  ` badge and strips Markdown in preview.
    app.mode = UiMode::History;
    app.history_loaded = true;
    app.history_threads = vec![PersistedChatThread {
        id: "wa-e6433a59".into(),
        title: "[WA] can you get me the top 5 lines from the lattice paper?".into(),
        updated_at: 1_796_909_353_000,
        turns: vec![PersistedChatTurn {
            query: "top 5 lines".into(),
            answer: "### Summary\n1. **Enterprise** BI faces an impasse.".into(),
            route_label: "local · ollama".into(),
            model_label: "qwen2.5:3b".into(),
            elapsed_ms: Some(12000),
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            tool_steps: Vec::new(),
            plan: None,
            local_images: Vec::new(),
        }],
        memory: None,
        search_blob_lower: String::new(),
    }];
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let hist_buf = term.backend().buffer();
    let hist_rect = app.last_layout.search_list;
    let hist_dump: String = (hist_rect.y..hist_rect.y + hist_rect.height)
        .map(|y| {
            (hist_rect.x..hist_rect.x + hist_rect.width)
                .map(|x| hist_buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(hist_dump.contains("WA   can you get me"));
    assert!(!hist_dump.contains("[WA]"));
    assert!(!hist_dump.contains("### Summary"));

    // 4. `/audit` split-pane clamps long metadata strips cleanly and shows verb badge + human status.
    app.mode = UiMode::Audit;
    app.audit_loaded = true;
    app.audit_entries = vec![RemoteAuditRecord {
        id: "aud1".into(),
        wa_message_id: "3A1".into(),
        verb: "/agy".into(),
        command_text: "/agy let's start up the lattice stack".into(),
        status: "awaiting_confirm".into(),
        challenge_code: Some("B4AMQT".into()),
        confirm_msg_id: None,
        job_id: Some("j1".into()),
        conversation_id: Some("10078710-d710-4228-8511-330c5cd1988e".into()),
        trace_steps: vec!["s1".into(), "s2".into(), "s3".into()],
        response_text: "Reply /ok B4AMQT".into(),
        created_at: 1_796_904_828,
        updated_at: 1_796_904_828,
        elapsed_ms: Some(10721),
    }];
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let aud_buf = term.backend().buffer();
    let aud_rect = app.last_layout.search_list;
    let aud_dump: String = (aud_rect.y..aud_rect.y + aud_rect.height)
        .map(|y| {
            (aud_rect.x..aud_rect.x + aud_rect.width)
                .map(|x| aud_buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(aud_dump.contains("◆ AGY  let's start up"));
    assert!(aud_dump.contains("Awaiting /ok"));
    assert!(!aud_dump.contains("awaiting_confirm"));

    // 5. `/contacts` split-pane renders clean channel pills, single-line names, emails & recent messages.
    use omafind_core::db::ContactSummary;
    app.mode = UiMode::Contacts;
    app.contacts_loaded = true;
    app.contacts_list = vec![ContactSummary {
        display_name: "MicroMasters Program in Data, Economics, and Design".into(),
        channels: vec!["email".into()],
        emails: vec!["no-reply@edx.example".into()],
        handles: vec![],
        raw_senders: vec!["no-reply@edx.example".into()],
        aliases: vec![],
        message_count: 14,
        last_seen: 1_796_904_828,
        match_score: 1.0,
    }];
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let c_buf = term.backend().buffer();
    let c_rect = app.last_layout.search_list;
    let c_dump: String = (c_rect.y..c_rect.y + c_rect.height)
        .map(|y| {
            (c_rect.x..c_rect.x + c_rect.width)
                .map(|x| c_buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(c_dump.contains("CONTACTS"));
    assert!(c_dump.contains("AUTO"));
    assert!(c_dump.contains("MicroMasters"));

    // 6. `/protocols` split-pane renders recipe card & TOML pipeline inspector cleanly.
    let raw_toml = r#"
name = "sunshine"
description = "Archive media and prepare draft"
triggers = ["sunshine"]

[[steps]]
id = "save"
op = "save_media"
label = "Save batch"
dest = "~/Documents/KIRAN/"
"#;
    let mut proto_spec = omafind_core::protocols::validate_protocol_toml(raw_toml).unwrap();
    proto_spec.file_path = "/tmp/sunshine.toml".into();
    app.mode = UiMode::Protocols;
    app.protocols_loaded = true;
    app.protocols_list = vec![proto_spec];
    app.protocols_raw_tomls
        .insert("/tmp/sunshine.toml".into(), raw_toml.into());
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let p_buf = term.backend().buffer();
    let p_rect = app.last_layout.search_list;
    let p_dump: String = (p_rect.y..p_rect.y + p_rect.height)
        .map(|y| {
            (p_rect.x..p_rect.x + p_rect.width)
                .map(|x| p_buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(p_dump.contains("PROTOCOLS"));
    assert!(p_dump.contains("sunshine"));
}

#[test]
fn renders_image_inspector_and_inline_chat_halfblock_cards_cleanly() {
    use crate::img_render::LoadedImage;
    use crate::state::{
        AppState, ChatTurn, ChatTurnImage, PreviewContent, TuiLaunchOptions, UiMode,
    };
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use std::sync::Arc;

    let dyn_img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(48, 24, |x, y| {
        image::Rgb([(x * 5) as u8, (y * 10) as u8, 180])
    }));
    let loaded = LoadedImage {
        image: Arc::new(dyn_img),
        orig_width: 48,
        orig_height: 24,
        format_label: "PNG".into(),
        size_bytes: 2048,
    };

    let mut term = Terminal::new(TestBackend::new(100, 32)).unwrap();
    let mut app = AppState::new(TuiLaunchOptions::default());

    // 1. Chat inline image card
    app.mode = UiMode::Chat;
    app.turns.push(ChatTurn::image_note(
        "Image · architecture.png",
        "OCR Text:\nLattice Core",
        ChatTurnImage {
            source: "/tmp/architecture.png".into(),
            caption: "architecture.png".into(),
            is_remote: false,
            loaded: Some(loaded.clone()),
            error: None,
        },
    ));
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let chat_buf = term.backend().buffer();
    let chat_dump: String = (0..32)
        .map(|y| (0..100).map(|x| chat_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(chat_dump.contains("IMG architecture.png"));
    assert!(chat_dump.contains("▀"));

    // 2. Search split-pane graphical image inspector
    app.mode = UiMode::Search;
    app.preview = PreviewContent::Image {
        title: "architecture.png".into(),
        path: "/tmp/architecture.png".into(),
        sensitivity: "workspace".into(),
        loaded: loaded.clone(),
        ocr_text: "OCR Text:\nLattice Core".into(),
    };
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let search_buf = term.backend().buffer();
    let search_dump: String = (0..32)
        .map(|y| (0..100).map(|x| search_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(search_dump.contains("IMAGE"));
    assert!(search_dump.contains("48x24 · PNG"));
    assert!(search_dump.contains("Lattice Core"));

    // 2b. WhatsApp thread split-pane preview renders clean attachment indicators without bitmap lag
    app.preview = PreviewContent::Thread {
        thread_id: "wa:120363423987276876@g.us".into(),
        connector: "whatsapp".into(),
        title: "DMDA Blr".into(),
        messages: vec![omafind_core::db::MessageRecord {
            id: "whatsapp:120363423987276876@g.us:m1".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "DMDA Blr".into(),
            thread_id: "wa:120363423987276876@g.us".into(),
            sender: "Raj".into(),
            recipients: vec![],
            subject: String::new(),
            sent_at: 1_797_056_091,
            sensitivity: "private_local".into(),
            body_text: "[Image]".into(),
            attachments: vec!["/tmp/wa_photo.png".into()],
            archived: true,
            mail_category: String::new(),
            category_reason: String::new(),
            envelope_json: String::new(),
        }],
        images: Vec::new(),
        link_thumbs: Vec::new(),
    };
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let wa_buf = term.backend().buffer();
    let wa_dump: String = (0..32)
        .map(|y| (0..100).map(|x| wa_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(wa_dump.contains("WHATSAPP"));
    assert!(wa_dump.contains("wa_photo.png"));
    assert!(!wa_dump.contains("▀"));

    // 2c. WhatsApp URL messages render metadata preview cards cleanly (title, site, description, clean URL)
    app.preview = PreviewContent::Thread {
        thread_id: "wa:919434607136@s.whatsapp.net".into(),
        connector: "whatsapp".into(),
        title: "Mukta".into(),
        messages: vec![omafind_core::db::MessageRecord {
            id: "whatsapp:919434607136@s.whatsapp.net:m2".into(),
            connector: "whatsapp".into(),
            chat_or_folder: "Mukta".into(),
            thread_id: "wa:919434607136@s.whatsapp.net".into(),
            sender: "Mukta".into(),
            recipients: vec![],
            subject: String::new(),
            sent_at: 1_797_056_100,
            sensitivity: "private_local".into(),
            body_text: "https://youtu.be/Gh_NDW6c7Qc?si=xyz".into(),
            attachments: vec![],
            archived: true,
            mail_category: String::new(),
            category_reason: String::new(),
            envelope_json: String::new(),
        }],
        images: Vec::new(),
        link_thumbs: vec![crate::state::ThreadLinkThumb {
            url: "https://youtu.be/Gh_NDW6c7Qc?si=xyz".into(),
            domain: "youtu.be".into(),
            title: Some("Sample Video Title".into()),
            site_name: Some("YouTube · Fireship".into()),
            description: Some("Fast systems walkthrough.".into()),
        }],
    };
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let url_buf = term.backend().buffer();
    let url_dump: String = (0..32)
        .map(|y| (0..100).map(|x| url_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(url_dump.contains("Sample Video Title"));
    assert!(url_dump.contains("YouTube · Fireship"));
    assert!(url_dump.contains("youtu.be/Gh_NDW6c7Qc"));
    assert!(url_dump.contains("Fast systems walkthrough."));
    assert!(!url_dump.contains("si=xyz"));
    assert!(!url_dump.contains("▀"));
    assert!(!app.sixel_dirty);

    // 3. Sources collapsed by default (`Ctrl+S` expands architectural Sources drawer)
    let mut s_app = AppState::new(TuiLaunchOptions::default());
    s_app.mode = UiMode::Chat;
    let mut t_src = ChatTurn::pending(1, "pictures of george washington".into());
    t_src.streaming = false;
    t_src.route_label = "web · tavily".into();
    t_src.model_label = "qwen2.5:3b".into();
    t_src.answer = "Four historical portraits of George Washington.".into();
    t_src.web_sources = vec![
        omafind_core::ai::WebSource {
            title: "Portraits of George".into(),
            url: "https://encyclopediavirginia.org/portraits-of-george".into(),
            content: String::new(),
            score: 0.9,
        },
        omafind_core::ai::WebSource {
            title: "George Washington Paintings".into(),
            url: "https://en.wikipedia.org/wiki/List_of_George_Washington_paintings".into(),
            content: String::new(),
            score: 0.8,
        },
    ];
    s_app.turns.push(t_src);

    term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
    let col_buf = term.backend().buffer();
    let col_dump: String = (0..32)
        .map(|y| (0..100).map(|x| col_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    // Default (`show_inline_hints = false`) hides inline `· Ctrl+S` while showing `Alt+H hints` in footer.
    assert!(col_dump.contains("▸ 2 sources"));
    assert!(!col_dump.contains("▸ 2 sources · Ctrl+S"));
    assert!(col_dump.contains("Alt+H hints"));
    assert!(!col_dump.contains("▾ SOURCES"));

    s_app.show_inline_hints = true;
    term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
    let col_h_buf = term.backend().buffer();
    let col_h_dump: String = (0..32)
        .map(|y| (0..100).map(|x| col_h_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(col_h_dump.contains("▸ 2 sources · Ctrl+S"));
    assert!(col_h_dump.contains("Alt+H hide hints"));

    s_app.show_sources = true;
    term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
    let exp_buf = term.backend().buffer();
    let exp_dump: String = (0..32)
        .map(|y| (0..100).map(|x| exp_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(exp_dump.contains("SOURCES"));
    assert!(exp_dump.contains("W1  WEB"));
    assert!(exp_dump.contains("Portraits of George"));
    assert!(exp_dump.contains("encyclopediavirginia.org"));
    assert!(exp_dump.contains("Ctrl+S select"));
    assert!(!s_app.source_hitboxes.is_empty(), "visible source rows publish click targets");

    // Keyboard focus highlights a row with `›`, shows what Enter does, and the action hints.
    let ti = s_app.turns.len() - 1;
    s_app.source_focus = Some((ti, 0));
    s_app.turns[ti].invalidate_cache();
    term.draw(|f| draw_ui(f, &mut s_app)).unwrap();
    let foc_buf = term.backend().buffer();
    let foc_dump: String = (0..32)
        .map(|y| (0..100).map(|x| foc_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(foc_dump.contains("› W1"));
    assert!(foc_dump.contains("↵ open in browser"));
    assert!(foc_dump.contains("Enter open"));

    // 4. Slash command drawer: inset alignment, category tags, shortcut chips, and scrolling window
    let mut c_app = AppState::new(TuiLaunchOptions::default());
    c_app.mode = UiMode::Chat;
    c_app.query = "/".into();
    c_app.cursor_pos = 1;
    c_app.slash_selected = 10; // past first 8 rows -> verifies windowed scrolling
    term.draw(|f| draw_ui(f, &mut c_app)).unwrap();
    let cmd_buf = term.backend().buffer();
    let cmd_dump: String = (0..32)
        .map(|y| (0..100).map(|x| cmd_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(cmd_dump.contains("COMMANDS"));
    assert!(cmd_dump.contains("11 /"));
    assert!(cmd_dump.contains("▎ "));

    // 5. Empty landing screen: no pointless Ctrl+S / Ctrl+T in footer; live RECENT + Alt+1–4 resume
    let mut land_app = AppState::new(TuiLaunchOptions::default());
    land_app.mode = UiMode::Chat;
    land_app.history_threads = vec![omafind_core::agent::PersistedChatThread {
        id: "chat-recent-1".into(),
        title: "can you get me a few pictures of george washington?".into(),
        updated_at: 1_796_915_280_000,
        turns: vec![omafind_core::agent::PersistedChatTurn {
            query: "pictures".into(),
            answer: "portraits".into(),
            route_label: "web · tavily".into(),
            model_label: "qwen2.5:3b".into(),
            elapsed_ms: Some(12000),
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            tool_steps: Vec::new(),
            plan: None,
            local_images: Vec::new(),
        }],
        memory: None,
        search_blob_lower: String::new(),
    }];
    term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
    let land_buf = term.backend().buffer();
    let land_dump: String = (0..32)
        .map(|y| (0..100).map(|x| land_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(land_dump.contains("RECENT"));
    assert!(land_dump.contains("Alt+1–4 resume"));
    assert!(land_dump.contains("JUMP"));
    assert!(land_dump.contains("/protocols   Composable"));
    assert!(!land_dump.contains("Ctrl+S"));
    assert!(!land_dump.contains("Ctrl+T"));

    // 6. Email/WA cards with unset timestamp (`0`) never show bogus `Jan 1`.
    assert_eq!(format_compact_date(0, false), "");
    assert_eq!(format_compact_date(0, true), "");

    // 7. Landing screen stays top-anchored (`INDEX` visible) even on compact 80x24 terminals.
    let mut small_term = Terminal::new(TestBackend::new(80, 24)).unwrap();
    land_app.status.loaded = true;
    land_app.status.running = true;
    land_app.status.stats = Some(omafind_core::db::IndexStats {
        document_count: 100,
        chunk_count: 500,
        message_count: 50,
        email_count: 30,
        email_personal_count: 12,
        email_promo_count: 15,
        whatsapp_count: 20,
        pending_drafts_count: 0,
        embedded_chunks_count: 500,
        artifact_count: 10,
        db_size_bytes: 1024,
    });
    let home_str = omafind_core::paths::home_dir().to_string_lossy().into_owned();
    land_app.status.roots = vec![
        format!("{home_str}/Desktop (workspace)"),
        format!("{home_str}/Documents (workspace)"),
    ];
    land_app.status.email_enabled = true;
    land_app.status.whatsapp_enabled = true;
    small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
    let small_buf = small_term.backend().buffer();
    let small_dump: String = (0..24)
        .map(|y| (0..80).map(|x| small_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(small_dump.contains("INDEX"));
    assert!(small_dump.contains("100 docs"));
    assert!(small_dump.contains("~/Desktop · ~/Documents"));
    // Unix Rule of Silence: healthy connectors stay silent on the landing screen.
    assert!(!small_dump.contains("IMAP"));
    assert!(!small_dump.contains("WA live"));

    // Connector failure indicators surface ONLY when startup/connection fails.
    land_app.status.email_error = Some("auth failed".into());
    small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
    let err_buf = small_term.backend().buffer();
    let err_dump: String = (0..24)
        .map(|y| (0..80).map(|x| err_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(err_dump.contains("IMAP failed — auth failed"));
    assert!(!err_dump.contains("WA failed"));

    land_app.status.whatsapp_error = Some("logged out".into());
    small_term.draw(|f| draw_ui(f, &mut land_app)).unwrap();
    let both_buf = small_term.backend().buffer();
    let both_dump: String = (0..24)
        .map(|y| (0..80).map(|x| both_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(both_dump.contains("IMAP failed"));
    assert!(both_dump.contains("WA failed"));

    // 8. Brand-new install landing shows compact GETTING STARTED checklist when unconfigured.
    let mut fresh_app = AppState::new(TuiLaunchOptions::default());
    fresh_app.mode = UiMode::Chat;
    fresh_app.status.loaded = true;
    fresh_app.status.running = true;
    fresh_app.status.stats = Some(omafind_core::db::IndexStats::default());
    term.draw(|f| draw_ui(f, &mut fresh_app)).unwrap();
    let fresh_buf = term.backend().buffer();
    let fresh_dump: String = (0..32)
        .map(|y| (0..100).map(|x| fresh_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(fresh_dump.contains("GETTING STARTED"));
    assert!(fresh_dump.contains("omafind setup"));

    // 9. Compact Search top bar preserves all scope tabs cleanly alongside condensed status pill.
    let mut search_app = AppState::new(TuiLaunchOptions::default());
    search_app.mode = UiMode::Search;
    search_app.status.loaded = true;
    search_app.status.running = true;
    search_app.status.has_cloud_key = true;
    search_app.status.has_tavily_key = true;
    search_app.status.ai_provider_label = "groq/llama-3.3-70b-versatile".into();
    search_app.status.ollama = Some(omafind_core::ollama::OllamaHealth {
        enabled: true,
        url: "http://127.0.0.1:11434".into(),
        reachable: true,
        chat_model: "qwen3.5:2b".into(),
        embed_model: "nomic-embed-text".into(),
        has_chat_model: true,
        has_embed_model: true,
        available_models: Vec::new(),
    });
    small_term.draw(|f| draw_ui(f, &mut search_app)).unwrap();
    let sr_buf = small_term.backend().buffer();
    let top_row: String = (0..80).map(|x| sr_buf[(x, 1)].symbol()).collect();
    assert!(top_row.contains("Drafts"));
    assert!(top_row.contains("hybrid"));
    assert!(top_row.contains("web"));

    // 10. Observability modal renders vector progress bar and structured status rows.
    search_app.status.stats = land_app.status.stats.clone();
    search_app.show_observability = true;
    term.draw(|f| draw_ui(f, &mut search_app)).unwrap();
    let obs_buf = term.backend().buffer();
    let obs_dump: String = (0..32)
        .map(|y| (0..100).map(|x| obs_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(obs_dump.contains("Observability & Health"));
    assert!(obs_dump.contains("██████████"));
    assert!(obs_dump.contains("100%"));

    // 11. Prompt card renders full-height 3-row left rail on recessed surface with exact cursor alignment.
    let mut p_app = AppState::new(TuiLaunchOptions::default());
    p_app.mode = UiMode::Chat;
    p_app.query = "/pr".into();
    p_app.cursor_pos = 3;
    term.draw(|f| draw_ui(f, &mut p_app)).unwrap();
    let p_buf = term.backend().buffer();
    let py = p_app.last_layout.prompt.y;
    for row_y in py..py + 3 {
        assert_eq!(p_buf[(3, row_y)].symbol(), "▎");
        assert_eq!(p_buf[(3, row_y)].fg, p_app.theme.accent);
    }
    assert_eq!(p_buf[(6, py + 1)].symbol(), "❯");
    assert_eq!(p_buf[(8, py + 1)].symbol(), "/");
    // Spacer row directly below prompt card is blank before footer command hints (`py + 4`).
    let spacer_row: String = (0..100).map(|x| p_buf[(x, py + 3)].symbol()).collect();
    assert!(spacer_row.trim().is_empty());
    let footer_row: String = (0..100).map(|x| p_buf[(x, py + 4)].symbol()).collect();
    assert!(footer_row.contains("Enter run"));

    // 12. `/mail` view renders MailFilterTab sub-rail and semantic category tags (`CORE`, `RCPT`).
    let mut m_app = AppState::new(TuiLaunchOptions::default());
    m_app.mode = UiMode::Search;
    m_app.scope = ScopeTab::Mail;
    m_app.mail_filter = MailFilterTab::AwaitReply;
    m_app.items = vec![
        ResultItem::Message(omafind_core::db::MessageHit {
            id: "em-core".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-core".into(),
            sender: "Priya <priya@acme.org>".into(),
            subject: "Updated infusion date".into(),
            sent_at: 1_796_900_000,
            sensitivity: "private_local".into(),
            snippet: "Confirmed for next Tuesday.".into(),
            attachments: Vec::new(),
            score: 10.0,
            archived: false,
            mail_category: "personal".into(),
        }),
        ResultItem::Message(omafind_core::db::MessageHit {
            id: "em-rcpt".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "t-rcpt".into(),
            sender: "Stripe <receipts@stripe.com>".into(),
            subject: "Receipt #441".into(),
            sent_at: 1_796_890_000,
            sensitivity: "private_local".into(),
            snippet: "Amount paid $29".into(),
            attachments: vec!["receipt.pdf".into()],
            score: 9.0,
            archived: false,
            mail_category: "receipt".into(),
        }),
    ];
    term.draw(|f| draw_ui(f, &mut m_app)).unwrap();
    let m_buf = term.backend().buffer();
    let m_dump: String = (0..32)
        .map(|y| (0..100).map(|x| m_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(m_dump.contains("Reply"));
    assert!(m_dump.contains("Rcpt") || m_dump.contains("Receipts"));
    assert!(m_dump.contains("Updates"));
    assert!(m_dump.contains("Promo"));
    assert!(m_dump.contains("CORE"));
    assert!(m_dump.contains("RCPT"));
    assert_eq!(m_app.mail_filter_hitboxes.len(), MailFilterTab::ALL.len());

    // 13. Landing renders ATTENTION digest block when awaiting_reply or receipts are present.
    let mut att_app = AppState::new(TuiLaunchOptions::default());
    att_app.mode = UiMode::Chat;
    att_app.status.loaded = true;
    att_app.status.stats = Some(omafind_core::db::IndexStats {
        document_count: 100,
        email_count: 500,
        email_personal_count: 80,
        email_promo_count: 200,
        whatsapp_count: 40,
        ..Default::default()
    });
    att_app.status.attention_digest = Some(omafind_core::db::MailDigest {
        since_days: 7,
        generated_at: 1_796_900_000,
        stats: omafind_core::db::MailTriageStats::default(),
        awaiting_reply: vec![omafind_core::db::MailAwaitReplyItem {
            thread_id: "t1".into(),
            sender: "Kiran PAP <kiran@example.org>".into(),
            subject: "Keytruda ICF Pending".into(),
            sent_at: 1_796_800_000,
            days_waiting: 2,
            snippet: "Share form.".into(),
            category: "personal".into(),
            ..Default::default()
        }],
        recent_receipts: Vec::new(),
        recent_personal: Vec::new(),
        notable_newsletters: Vec::new(),
        ..Default::default()
    });
    term.draw(|f| draw_ui(f, &mut att_app)).unwrap();
    let a_buf = term.backend().buffer();
    let a_dump: String = (0..32)
        .map(|y| (0..100).map(|x| a_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(a_dump.contains("ATTENTION"));
    assert!(a_dump.contains("1 awaiting reply"));
    assert!(a_dump.contains("Kiran PAP"));
    assert!(!a_dump.contains("Alt+D digest"));
    assert!(!att_app.landing_hitboxes.is_empty());

    att_app.show_inline_hints = true;
    term.draw(|f| draw_ui(f, &mut att_app)).unwrap();
    let a_h_buf = term.backend().buffer();
    let a_h_dump: String = (0..32)
        .map(|y| (0..100).map(|x| a_h_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(a_h_dump.contains("Alt+D digest"));

    // 14. WhatsApp quoted links do not duplicate link cards, long URL titles wrap with indent,
    // uncached images collapse to `◻ photo`, and scope header reads `WHATSAPP`.
    let mut wa_q_app = AppState::new(TuiLaunchOptions::default());
    wa_q_app.mode = UiMode::Search;
    wa_q_app.scope = ScopeTab::WhatsApp;
    wa_q_app.last_search_ms = Some(4);
    wa_q_app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
        id: "wa-q".into(),
        connector: "whatsapp".into(),
        chat_or_folder: "The Tea Group".into(),
        thread_id: "t-tea".into(),
        sender: "Aravind".into(),
        subject: "The Tea Group".into(),
        sent_at: 1_796_900_000,
        sensitivity: "private_local".into(),
        snippet: "3.2&#xa0;K views | Clean clip".into(),
        attachments: Vec::new(),
        score: 10.0,
        archived: false,
        mail_category: String::new(),
    })];
    wa_q_app.set_preview(PreviewContent::Thread {
        thread_id: "t-tea".into(),
        connector: "whatsapp".into(),
        title: "The Tea Group".into(),
        messages: vec![
            omafind_core::db::MessageRecord {
                id: "m1".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "t-tea".into(),
                sender: "Rishi".into(),
                recipients: Vec::new(),
                subject: String::new(),
                sent_at: 1_796_899_000,
                sensitivity: "private_local".into(),
                body_text: "[Image]".into(),
                attachments: Vec::new(),
                archived: false,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            },
            omafind_core::db::MessageRecord {
                id: "m2".into(),
                connector: "whatsapp".into(),
                chat_or_folder: "The Tea Group".into(),
                thread_id: "t-tea".into(),
                sender: "Aravind".into(),
                recipients: Vec::new(),
                subject: String::new(),
                sent_at: 1_796_900_000,
                sensitivity: "private_local".into(),
                body_text: "> https://youtu.be/Gh_NDW6c7Qc?si=abc\nhttps://youtu.be/RealLink99\nLong thoughtful commentary about systems programming."
                    .into(),
                attachments: Vec::new(),
                archived: false,
                mail_category: String::new(),
                category_reason: String::new(),
                envelope_json: String::new(),
            },
        ],
        images: Vec::new(),
        link_thumbs: vec![crate::state::ThreadLinkThumb {
            url: "https://youtu.be/RealLink99".into(),
            domain: "youtu.be".into(),
            title: Some(
                "Very Long YouTube Title That Should Wrap Cleanly With Hanging Indentation Inside Right Pane"
                    .into(),
            ),
            description: None,
            site_name: Some("YouTube".into()),
        }],
    });
    term.draw(|f| draw_ui(f, &mut wa_q_app)).unwrap();
    let wq_buf = term.backend().buffer();
    let wq_dump: String = (0..32)
        .map(|y| (0..100).map(|x| wq_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(wq_dump.contains("WHATSAPP"), "expected WHATSAPP header:\n{wq_dump}");
    assert!(wq_dump.contains("3.2 K views | Clean clip"), "expected decoded entities:\n{wq_dump}");
    assert!(wq_dump.contains("◻ photo"), "expected single quiet photo tag:\n{wq_dump}");
    assert!(!wq_dump.contains("image unavailable"), "must not render verbose unavailable msg:\n{wq_dump}");
    assert!(!wq_dump.contains("si=abc"), "must strip tracking query inside quote:\n{wq_dump}");
    assert_eq!(wq_dump.matches("↗ ").count(), 1, "must not duplicate quoted URL cards:\n{wq_dump}");
    assert!(!wq_dump.contains("1 hits"), "slim bar must not duplicate hit count:\n{wq_dump}");

    // 15. Right-pane code gutters, email tracking cleanup, and Protocols/Contacts metadata wrap
    // keep aligned columns instead of spilling wrapped text back to column 0.
    let mut proto_app = AppState::new(TuiLaunchOptions::default());
    proto_app.mode = UiMode::Protocols;
    proto_app.protocols_loaded = true;
    let raw_toml = concat!(
        "name = \"sunshine\"\n",
        "description = \"Archive dropped KIRAN files into dated folders and prepare draft email for review inside workspace\"\n",
        "triggers = [\"sunshine\", \"kiran submit\"]\n",
        "\n[[steps]]\n",
        "id = \"s1\"\n",
        "op = \"save_media\"\n",
        "label = \"Archive attachments safely into workspace\"\n",
        "dest = \"~/Documents/Medical/KIRAN/{{date:%Y-%m-%d}}/\"\n",
        "comment_extra = \"A very long protocol TOML field value that should wrap cleanly inside the code gutter without spilling back\"\n",
    );
    let mut spec = omafind_core::protocols::validate_protocol_toml(raw_toml).unwrap();
    spec.file_path = "/home/tester/.config/omafind/protocols/sunshine.toml".into();
    proto_app.protocols_list = vec![spec];
    proto_app.protocols_raw_tomls.insert(
        "/home/tester/.config/omafind/protocols/sunshine.toml".into(),
        raw_toml.to_string(),
    );
    term.draw(|f| draw_ui(f, &mut proto_app)).unwrap();
    let p_buf = term.backend().buffer();
    let p_dump: String = (0..32)
        .map(|y| (0..100).map(|x| p_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(p_dump.contains("PROTOCOL DETAIL"), "expected PROTOCOL DETAIL:\n{p_dump}");
    assert!(!p_dump.contains("PROTOCOL   sunshine"), "must use quiet inline separator instead of bg box:\n{p_dump}");
    let right_half: Vec<String> = p_dump
        .lines()
        .map(|l| l.chars().skip(37).collect::<String>())
        .collect();
    assert!(
        right_half.iter().any(|l| l.contains("│           ") && l.contains("draft email")),
        "expected hanging indent under Summary column:\n{p_dump}"
    );

    // 16. Streaming markdown suppresses raw unclosed `**`, shows slim live caret `▍`,
    // renders pipe tables cleanly, and highlights inline citations like [M1].
    let mut s_stream = AppState::new(TuiLaunchOptions::default());
    s_stream.mode = UiMode::Chat;
    let mut st_turn = ChatTurn::pending(1, "compare local models".into());
    st_turn.route_label = "local".into();
    st_turn.answer = concat!(
        "| Model | Latency |\n",
        "|---|---|\n",
        "| qwen3.5:2b | Fast |\n\n",
        "- Evidence from [M1] and **Clone"
    )
    .into();
    st_turn.revealed_bytes = st_turn.answer.len();
    s_stream.turns.push(st_turn);
    term.draw(|f| draw_ui(f, &mut s_stream)).unwrap();
    let st_buf = term.backend().buffer();
    let st_dump: String = (0..32)
        .map(|y| (0..100).map(|x| st_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(st_dump.contains("─┼─"), "expected formatted markdown table divider:\n{st_dump}");
    assert!(st_dump.contains("• Evidence from [M1] and Clone▍"), "expected provisional bold + live caret without raw `**`:\n{st_dump}");
    assert!(!st_dump.contains("**Clone"), "raw unclosed bold marker must not flash during streaming:\n{st_dump}");

    // 17. Streaming word lookahead wraps partial trailing words (`da` -> `datasets.`) onto the
    // next line proactively so words never bounce across the right edge mid-stream.
    let mut wrap_app = AppState::new(TuiLaunchOptions::default());
    wrap_app.mode = UiMode::Chat;
    let mut wt = ChatTurn::pending(2, "test".into());
    let prefix = "Smooth rendering prevents words from jumping around near the margin while typing technical ";
    let full = format!("{prefix}datasets.");
    wt.answer = full;
    wt.revealed_bytes = prefix.len() + 2; // reveals up to `da` in a 100-col terminal (`inner_width` = 94)
    wrap_app.turns.push(wt);
    term.draw(|f| draw_ui(f, &mut wrap_app)).unwrap();
    let w_buf = term.backend().buffer();
    let w_dump: String = (0..18)
        .map(|y| (0..100).map(|x| w_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !w_dump.contains("technical da"),
        "partial word `da` for `datasets.` must wrap cleanly onto line 2 instead of line 1:\n{w_dump}"
    );
    assert!(w_dump.contains("   da▍"), "expected wrapped `da▍` cleanly aligned on line 2:\n{w_dump}");
}

#[test]
fn wrap_words_splits_overlong_words_and_narrow_widths() {
    let wrapped = wrap_words("hi supercalifragilistic", 6);
    assert!(
        wrapped.iter().all(|l| l.chars().count() <= 6),
        "every wrapped row must respect max width 6: {wrapped:?}"
    );
    assert_eq!(wrapped.first().map(String::as_str), Some("hi"));
    assert_eq!(wrap_words("abcdef", 3), vec!["abc", "def"]);
}

#[test]
fn apps_split_pane_and_live_recall_peek_render_cleanly() {
    use crate::state::TuiLaunchOptions;
    use ratatui::{backend::TestBackend, Terminal};

    let backend = TestBackend::new(100, 28);
    let mut term = Terminal::new(backend).unwrap();
    let discord = omafind_core::apps::AppMatch {
        app: omafind_core::apps::DesktopApp {
            id: "Discord".into(),
            name: "Discord".into(),
            generic_name: "Chat".into(),
            comment: "Voice and text chat".into(),
            exec: "omarchy-launch-webapp https://discord.com/channels/@me".into(),
            categories: vec!["Network".into()],
            keywords: vec![],
            terminal: false,
            is_webapp: true,
            path: "/home/tester/.local/share/applications/Discord.desktop".into(),
        },
        score: 120.0,
        launch_count: 4,
        last_launched: 1_800_000_000,
    };

    // 1. Live Recall peek shows `[WEB] Discord` and `Alt+Enter launch` hint.
    let mut chat_app = AppState::new(TuiLaunchOptions::default());
    chat_app.set_query_text("discord".into());
    chat_app.set_items(vec![
        ResultItem::AskAi {
            query: "discord".into(),
        },
        ResultItem::App(discord.clone()),
    ]);
    term.draw(|f| draw_ui(f, &mut chat_app)).unwrap();
    let peek_buf = term.backend().buffer();
    let peek_dump: String = (0..28)
        .map(|y| (0..100).map(|x| peek_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(peek_dump.contains("[WEB] Discord"), "got:\n{peek_dump}");
    assert!(peek_dump.contains("Alt+Enter launch"), "got:\n{peek_dump}");

    // 2. `/apps` split-pane view renders APPS list + WEB APP preview card cleanly.
    // Inline `launch via uwsm-app` footer inside the card is hidden until Alt+H toggles hints on.
    let mut apps_view = AppState::new(TuiLaunchOptions::default());
    apps_view.mode = UiMode::Search;
    apps_view.scope = ScopeTab::Apps;
    apps_view.set_items(vec![ResultItem::App(discord.clone())]);
    apps_view.set_preview(PreviewContent::App(discord));
    term.draw(|f| draw_ui(f, &mut apps_view)).unwrap();
    let apps_buf = term.backend().buffer();
    let apps_dump: String = (0..28)
        .map(|y| (0..100).map(|x| apps_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(apps_dump.contains("APPS"), "got:\n{apps_dump}");
    assert!(apps_dump.contains("WEB APP"), "got:\n{apps_dump}");
    assert!(!apps_dump.contains("launch via uwsm-app"), "got:\n{apps_dump}");
    assert!(apps_dump.contains("Alt+H hints"), "got:\n{apps_dump}");

    apps_view.show_inline_hints = true;
    term.draw(|f| draw_ui(f, &mut apps_view)).unwrap();
    let apps_h_buf = term.backend().buffer();
    let apps_h_dump: String = (0..28)
        .map(|y| (0..100).map(|x| apps_h_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(apps_h_dump.contains("launch via uwsm-app"), "got:\n{apps_h_dump}");
    assert!(apps_h_dump.contains("Alt+H hide hints"), "got:\n{apps_h_dump}");
}

#[test]
fn alt_h_and_f1_toggle_inline_hints_globally() {
    use crate::input::handle_key_event;
    use crate::state::TuiLaunchOptions;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    let (tx, _rx) = mpsc::unbounded_channel();
    let mut app = AppState::new(TuiLaunchOptions::default());
    assert!(!app.show_inline_hints);
    handle_key_event(&mut app, KeyEvent::new(KeyCode::Char('h'), KeyModifiers::ALT), &tx);
    assert!(app.show_inline_hints);
    handle_key_event(&mut app, KeyEvent::new(KeyCode::F(1), KeyModifiers::NONE), &tx);
    assert!(!app.show_inline_hints);
}

#[test]
fn omarchy_design_principles_invariants_hold_across_light_and_dark_themes() {
    use crate::state::TuiLaunchOptions;
    use ratatui::{backend::TestBackend, Terminal};

    let latte = ThemePalette::parse_colors_toml(
        r##"
mode = "light"
accent = "#1e66f5"
selection = "#ccd0da"
muted = "#acb0be"
background = "#eff1f5"
dark_background = "#e3e4e8"
lighter_background = "#dce0e8"
foreground = "#4c4f69"
dark_foreground = "#9ca0b0"
light_foreground = "#5c5f77"
bright_foreground = "#4c4f69"
red = "#d20f39"
"##,
    );

    let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
    let mut app = AppState::new(TuiLaunchOptions::default());
    app.theme = latte;
    app.status.loaded = true;
    app.status.running = true;
    app.status.has_cloud_key = true;
    app.status.has_tavily_key = true;
    app.status.ai_provider_label = "groq".into();
    app.status.ollama = Some(omafind_core::ollama::OllamaHealth {
        enabled: true,
        url: "http://127.0.0.1:11434".into(),
        reachable: true,
        chat_model: "qwen3.5:2b".into(),
        embed_model: "nomic-embed-text".into(),
        has_chat_model: true,
        has_embed_model: true,
        available_models: Vec::new(),
    });
    app.status.stats = Some(omafind_core::db::IndexStats {
        document_count: 100,
        chunk_count: 200,
        embedded_chunks_count: 200,
        email_count: 40,
        whatsapp_count: 12,
        ..Default::default()
    });

    // 1. Landing canvas fills light theme background uniformly, omits `✦` sparkles,
    // omits decorative `▎` rails on static Home rows, and stays silent (no green LED dot).
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let buf = term.backend().buffer();
    assert_eq!(buf[(0, 0)].bg, latte.bg);
    assert_eq!(buf[(79, 23)].bg, latte.bg);
    let top_row: String = (0..80).map(|x| buf[(x, 1)].symbol()).collect();
    assert!(top_row.contains("hybrid"));
    assert!(!top_row.contains('●'), "healthy top bar must not show LED dot:\n{top_row}");
    let body_dump: String = (3..app.last_layout.prompt.y)
        .map(|y| (0..80).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!body_dump.contains('✦'), "must not render AI sparkle glyphs:\n{body_dump}");
    assert!(
        !body_dump.contains('▎'),
        "static landing rows must not carry decorative ▎ rails:\n{body_dump}"
    );

    // 2. Observability modal matches Hyprland rounding (`false` -> sharp `┌`, `true` -> `╭`)
    // and carries no `✦` or `▎` row spam.
    app.show_observability = true;
    app.theme.rounded_corners = false;
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let m_sharp = term.backend().buffer();
    let modal_rect = app.last_layout.modal;
    let sharp_dump: String = (modal_rect.y..modal_rect.y + modal_rect.height)
        .map(|y| {
            (modal_rect.x..modal_rect.x + modal_rect.width)
                .map(|x| m_sharp[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(sharp_dump.contains('┌') && sharp_dump.contains('┐'), "expected sharp modal border:\n{sharp_dump}");
    assert!(!sharp_dump.contains('╭'), "must not force rounded corners when rounding=0:\n{sharp_dump}");
    assert!(!sharp_dump.contains('✦') && !sharp_dump.contains('▎'), "modal must not contain ✦ or ▎:\n{sharp_dump}");

    app.theme.rounded_corners = true;
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let m_round = term.backend().buffer();
    let round_dump: String = (0..24)
        .map(|y| (0..80).map(|x| m_round[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(round_dump.contains('╭') && round_dump.contains('╮'), "expected rounded modal border when rounding>0:\n{round_dump}");

    // 3. Narrow 80-col `/mail` footer never clips `Esc back` or right-aligned `Alt+H hints`.
    app.show_observability = false;
    app.mode = UiMode::Search;
    app.scope = ScopeTab::Mail;
    app.configured_mail_accounts = vec![
        ("primary".into(), "iCloud".into()),
        ("gmail".into(), "Gmail".into()),
    ];
    app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
        id: "em-1".into(),
        connector: "email".into(),
        chat_or_folder: "INBOX".into(),
        thread_id: "t-1".into(),
        sender: "Alice <alice@example.org>".into(),
        subject: "Quick question".into(),
        sent_at: 1_796_900_000,
        sensitivity: "private_local".into(),
        snippet: "Can we sync tomorrow?".into(),
        attachments: Vec::new(),
        score: 10.0,
        archived: false,
        mail_category: "personal".into(),
    })];
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    let mail_buf = term.backend().buffer();
    let footer_row: String = (0..80).map(|x| mail_buf[(x, 22)].symbol()).collect();
    assert!(
        footer_row.contains("Esc back") && footer_row.contains("Alt+H hints"),
        "narrow /mail footer must keep Esc back and right-aligned Alt+H hints visible:\n{footer_row}"
    );
}

fn normalize_snapshot_times(s: &str) -> String {
    // Replace local-timezone `· HH:MM` timestamps with `· --:--` so snapshots are 100% TZ-agnostic.
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 5 <= bytes.len()
            && bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2] == b':'
            && bytes[i + 3].is_ascii_digit()
            && bytes[i + 4].is_ascii_digit()
            && out.ends_with("· ")
        {
            out.push_str("--:--");
            i += 5;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn buffer_to_snapshot_text(buf: &ratatui::buffer::Buffer) -> String {
    (0..buf.area.height)
        .map(|y| {
            let row: String = (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect();
            normalize_snapshot_times(row.trim_end())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_frame_snapshot(name: &str, buf: &ratatui::buffer::Buffer) {
    let snap_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots");
    let snap_path = snap_dir.join(format!("{name}.txt"));
    let actual = buffer_to_snapshot_text(buf);
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::fs::write(&snap_path, format!("{actual}\n")).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&snap_path).unwrap_or_else(|_| {
        panic!(
            "Missing snapshot {}. Run `UPDATE_GOLDEN=1 cargo test -p omafind-tui` to generate.",
            snap_path.display()
        )
    });
    assert_eq!(
        actual.trim_end_matches('\n'),
        expected.trim_end_matches('\n'),
        "Golden frame snapshot `{name}` drifted! Re-run with UPDATE_GOLDEN=1 if intentional."
    );
}

#[test]
fn golden_frame_snapshots_capture_core_views_deterministically() {
    use crate::state::TuiLaunchOptions;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    let fixed_theme = ThemePalette::parse_colors_toml(
        "background = \"#0b0c16\"\nforeground = \"#ddf7ff\"\naccent = \"#7cf8f7\"\n",
    );

    // 1. Populated Landing at 120x32
    let mut app = AppState::new(TuiLaunchOptions::default());
    app.theme = fixed_theme;
    app.status.loaded = true;
    app.status.running = true;
    app.status.stats = Some(omafind_core::db::IndexStats {
        document_count: 5959,
        chunk_count: 51966,
        embedded_chunks_count: 4935,
        message_count: 43197,
        email_count: 41731,
        email_personal_count: 4363,
        email_promo_count: 27026,
        whatsapp_count: 1466,
        artifact_count: 44,
        pending_drafts_count: 0,
        db_size_bytes: 548_302_848,
    });
    app.status.roots = vec!["/home/user/Work/omafind (workspace)".into()];
    app.status.ollama = Some(omafind_core::ollama::OllamaHealth {
        enabled: true,
        reachable: true,
        url: "http://127.0.0.1:11434".into(),
        chat_model: "qwen3.5:2b".into(),
        embed_model: "nomic-embed-text".into(),
        has_chat_model: true,
        has_embed_model: true,
        available_models: vec!["qwen3.5:2b".into(), "nomic-embed-text".into()],
    });
    app.status.has_tavily_key = true;
    app.status.attention_digest = Some(omafind_core::db::MailDigest {
        since_days: 14,
        generated_at: 1_797_000_000,
        stats: omafind_core::db::MailTriageStats::default(),
        awaiting_reply: vec![omafind_core::db::MailAwaitReplyItem {
            thread_id: "thr-1".into(),
            sender: "Alice Chen <alice@example.org>".into(),
            subject: "Q4 Architecture Review".into(),
            sent_at: 1_796_900_000,
            days_waiting: 1,
            snippet: "Can you confirm the timeline?".into(),
            category: "personal".into(),
            signal_reason: "direct question".into(),
            ..Default::default()
        }],
        ..Default::default()
    });
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    assert_frame_snapshot("landing_120x32", term.backend().buffer());

    // 2. /mail split view at 120x32
    app.mode = UiMode::Search;
    app.scope = ScopeTab::Mail;
    app.mail_filter = MailFilterTab::Core;
    app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
        id: "em-1".into(),
        connector: "email".into(),
        chat_or_folder: "INBOX".into(),
        thread_id: "thr-1".into(),
        sender: "Alice Chen <alice@example.org>".into(),
        subject: "Q4 Architecture Review".into(),
        sent_at: 1_796_900_000,
        sensitivity: "private_local".into(),
        snippet: "Can you confirm the timeline before Thursday?".into(),
        attachments: vec!["spec.pdf".into()],
        score: 12.0,
        archived: false,
        mail_category: "personal".into(),
    })];
    app.set_preview(PreviewContent::Thread {
        title: "Q4 Architecture Review".into(),
        connector: "email".into(),
        thread_id: "thr-1".into(),
        messages: vec![omafind_core::db::MessageRecord {
            id: "em-1".into(),
            connector: "email".into(),
            chat_or_folder: "INBOX".into(),
            thread_id: "thr-1".into(),
            sender: "Alice Chen <alice@example.org>".into(),
            recipients: vec!["me@example.org".into()],
            subject: "Q4 Architecture Review".into(),
            sent_at: 1_796_900_000,
            sensitivity: "private_local".into(),
            body_text: "Hi,\n\nCan you confirm the timeline before Thursday?\n\nThanks,\nAlice".into(),
            attachments: vec!["spec.pdf".into()],
            archived: false,
            mail_category: "personal".into(),
            category_reason: "direct".into(),
            envelope_json: "{}".into(),
        }],
        images: Vec::new(),
        link_thumbs: Vec::new(),
    });
    term.draw(|f| draw_ui(f, &mut app)).unwrap();
    assert_frame_snapshot("mail_split_120x32", term.backend().buffer());

    // 3. Observability modal at 100x30
    app.mode = UiMode::Chat;
    app.show_observability = true;
    app.theme.rounded_corners = false;
    let mut modal_term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    modal_term.draw(|f| draw_ui(f, &mut app)).unwrap();
    assert_frame_snapshot("observability_modal_100x30", modal_term.backend().buffer());
}

#[test]
fn layout_invariant_sweep_holds_across_viewports_modes_scopes_and_themes() {
    use crate::state::TuiLaunchOptions;
    use ratatui::backend::TestBackend;
    use ratatui::style::Color;
    use ratatui::Terminal;
    use std::time::Instant;

    let dark = ThemePalette::parse_colors_toml(
        "background = \"#0b0c16\"\nforeground = \"#ddf7ff\"\naccent = \"#7cf8f7\"\n",
    );
    let light = ThemePalette::parse_colors_toml(
        "background = \"#eff1f5\"\nforeground = \"#4c4f69\"\naccent = \"#1e66f5\"\n",
    );
    let viewports = [(60_u16, 18_u16), (80, 24), (100, 32), (160, 48)];
    let modes = [
        UiMode::Chat,
        UiMode::Search,
        UiMode::History,
        UiMode::Audit,
        UiMode::Contacts,
        UiMode::Protocols,
        UiMode::Memory,
        UiMode::Desktop,
        UiMode::Brief,
    ];

    let mut app = AppState::new(TuiLaunchOptions::default());
    app.brief_loaded = true;
    app.daily_brief = Some(omafind_core::db::DailyBrief {
        generated_at: 1_796_900_000,
        horizon_days: 14,
        upcoming_deadlines: vec![omafind_core::db::BriefItem {
            category: "deadline".into(),
            title: "CloudOne Hosting: renewal date".into(),
            subtitle: "2026-12-25".into(),
            detail: "Renewal due in 5 days".into(),
            badge: "in 5d".into(),
            source_ref: "doc:vendor_contacts.json".into(),
            timestamp: 1_797_336_000,
        }],
        ..Default::default()
    });
    app.memory_loaded = true;
    app.memory_facts = vec![omafind_core::db::MemoryFactRecord {
        id: "mf_1".into(),
        entity: "CloudOne Hosting".into(),
        fact_key: "renewal_date".into(),
        fact_value: "2026-12-15".into(),
        source_ref: "doc:vendor_contacts.json".into(),
        source_date: 1_796_900_000,
        sensitivity: "workspace".into(),
        updated_at: 1_796_900_000,
        score: 1.0,
        kind: "deadline".into(),
        valid_at: Some(1_797_336_000),
        invalid_at: None,
        superseded_by: None,
        confidence: 1.0,
        extractor: "rule".into(),
    }];
    app.desktop_loaded = true;
    app.desktop_snapshot = Some(omafind_core::desktop_aci::DesktopStateSnapshot {
        active_workspace_id: 1,
        active_workspace_name: "1".into(),
        active_window_address: Some("0x1234".into()),
        windows: vec![omafind_core::desktop_aci::DesktopWindow {
            ref_id: "W1".into(),
            address: "0x1234".into(),
            workspace_id: 1,
            workspace_name: "1".into(),
            class: "foot".into(),
            title: "omafind — bash".into(),
            focused: true,
            floating: false,
            hidden: false,
            sensitive: false,
        }],
    });
    app.status.loaded = true;
    app.status.running = true;
    app.status.stats = Some(omafind_core::db::IndexStats {
        document_count: 100,
        chunk_count: 800,
        embedded_chunks_count: 600,
        message_count: 250,
        email_count: 200,
        email_personal_count: 80,
        email_promo_count: 120,
        whatsapp_count: 50,
        artifact_count: 5,
        pending_drafts_count: 1,
        db_size_bytes: 12_000_000,
    });
    app.items = vec![ResultItem::Message(omafind_core::db::MessageHit {
        id: "m1".into(),
        connector: "email".into(),
        chat_or_folder: "INBOX".into(),
        thread_id: "t1".into(),
        sender: "Bob <bob@example.com>".into(),
        subject: "Status check".into(),
        sent_at: 1_796_900_000,
        sensitivity: "private_local".into(),
        snippet: "All good here.".into(),
        attachments: vec![],
        score: 5.0,
        archived: false,
        mail_category: "personal".into(),
    })];

    let rect_in_bounds = |r: ratatui::layout::Rect, bounds: ratatui::layout::Rect| -> bool {
        if r.width == 0 || r.height == 0 {
            return true;
        }
        r.x >= bounds.x
            && r.y >= bounds.y
            && r.x.saturating_add(r.width) <= bounds.x.saturating_add(bounds.width)
            && r.y.saturating_add(r.height) <= bounds.y.saturating_add(bounds.height)
    };

    for &(w, h) in &viewports {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        for theme in [&dark, &light] {
            app.theme = *theme;
            for show_hints in [false, true] {
                app.show_inline_hints = show_hints;
                for mode in modes {
                    app.mode = mode;
                    let scopes: &[ScopeTab] = if mode == UiMode::Search {
                        &ScopeTab::ALL
                    } else {
                        &[ScopeTab::All]
                    };
                    for &scope in scopes {
                        app.scope = scope;
                        let t0 = Instant::now();
                        term.draw(|f| draw_ui(f, &mut app)).unwrap();
                        let draw_ms = t0.elapsed().as_millis();
                        assert!(
                            draw_ms < 100,
                            "draw_ui took {draw_ms}ms at {w}x{h} mode={mode:?} scope={scope:?}"
                        );
                        let buf = term.backend().buffer();
                        let area = buf.area;
                        assert!(rect_in_bounds(app.last_layout.prompt, area));
                        assert!(rect_in_bounds(app.last_layout.transcript, area));
                        assert!(rect_in_bounds(app.last_layout.search_list, area));
                        assert!(rect_in_bounds(app.last_layout.search_preview, area));
                        assert!(rect_in_bounds(app.last_layout.recall_list, area));
                        assert!(rect_in_bounds(app.last_layout.recall_preview, area));
                        for &(y, _) in &app.landing_hitboxes {
                            assert!(y < h, "landing hitbox y={y} out of bounds h={h}");
                        }
                        for &(y, _, _) in &app.source_hitboxes {
                            assert!(y < h, "source hitbox y={y} out of bounds h={h}");
                        }
                        for y in 0..h {
                            for x in 0..w {
                                let cell = &buf[(x, y)];
                                assert_ne!(cell.bg, Color::Reset, "unpainted cell at ({x},{y})");
                                assert_ne!(cell.symbol(), "✦", "forbidden sparkle at ({x},{y})");
                            }
                        }
                    }
                }
            }
        }
    }
}
