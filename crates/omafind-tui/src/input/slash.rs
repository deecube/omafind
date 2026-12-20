//! Slash-command dispatcher (`/mail`, `/memory`, `/desktop`, `/protocols`, `/screen`, `/copy`, ...).

use super::mouse::copy_current_context;
use super::{reset_to_landing_clean, trigger_ai, trigger_ai_opts, trigger_search};
use crate::state::{AppAction, AppState, ChatTurn, MailFilterTab, ScopeTab, UiMode};
use crate::worker::{
    spawn_audit_watcher, spawn_consolidate_memory, spawn_load_chat_history, spawn_load_contacts,
    spawn_load_daily_brief, spawn_load_desktop_state, spawn_load_memory_facts,
    spawn_load_protocols_view, spawn_load_remote_audit, spawn_mail_digest, spawn_reindex,
    spawn_roots_command, spawn_screen_capture, WorkerEvent,
};
use tokio::sync::mpsc;

pub(super) fn execute_slash_command(
    app: &mut AppState,
    raw: &str,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> AppAction {
    let mut parts = raw.splitn(2, char::is_whitespace);
    let mut cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim().to_string();

    // If user typed a partial slash prefix (e.g. `/dr`) and pressed Enter, resolve selected match.
    let matches = app.matching_slash_commands();
    if !matches.is_empty() && !matches.iter().any(|(c, _)| *c == cmd) {
        let idx = app.slash_selected.min(matches.len() - 1);
        cmd = matches[idx].0.to_string();
    }

    app.clear_query();

    match cmd.as_str() {
        "/audit" => {
            app.cancel_audit_watch();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::Audit;
            app.set_query_text(rest);
            app.audit_selected = 0;
            app.audit_preview_scroll = 0;
            app.audit_status_filter_idx = 0;
            app.audit_loaded = false;
            spawn_load_remote_audit(tx.clone());
            app.audit_watch_task = Some(spawn_audit_watcher(tx.clone()));
            AppAction::None
        }
        "/memory" => {
            app.cancel_audit_watch();
            app.cancel_contacts_recent();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::Memory;
            if rest.eq_ignore_ascii_case("consolidate") || rest.eq_ignore_ascii_case("--full") {
                let full = rest.eq_ignore_ascii_case("--full");
                app.clear_query();
                app.memory_loaded = false;
                spawn_consolidate_memory(tx.clone(), full);
                app.status_banner = Some("Consolidating episodic memory facts…".into());
            } else {
                app.set_query_text(rest);
                app.memory_selected = 0;
                app.memory_preview_scroll = 0;
                app.memory_loaded = false;
                spawn_load_memory_facts(tx.clone());
            }
            AppAction::None
        }
        "/brief" | "/today" => {
            app.cancel_audit_watch();
            app.cancel_contacts_recent();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::Brief;
            let days = rest.trim().parse::<u32>().unwrap_or(14).clamp(1, 90);
            if rest.trim().parse::<u32>().is_err() {
                app.set_query_text(rest);
            } else {
                app.clear_query();
            }
            app.brief_selected = 0;
            app.brief_preview_scroll = 0;
            app.brief_loaded = false;
            spawn_load_daily_brief(tx.clone(), days);
            AppAction::None
        }
        "/desktop" => {
            app.cancel_audit_watch();
            app.cancel_contacts_recent();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::Desktop;
            app.set_query_text(rest);
            app.desktop_selected = 0;
            app.desktop_preview_scroll = 0;
            app.desktop_loaded = false;
            spawn_load_desktop_state(tx.clone());
            AppAction::None
        }
        "/p" | "/proto" | "/protocol" | "/protocols" => {
            let trimmed_rest = rest.trim();
            let mut rest_parts = trimmed_rest.splitn(2, char::is_whitespace);
            let sub = rest_parts.next().unwrap_or("").to_ascii_lowercase();
            let arg = rest_parts.next().unwrap_or("").trim();

            if matches!(sub.as_str(), "edit" | "new" | "create") {
                if arg.is_empty() {
                    app.cancel_audit_watch();
                    app.cancel_contacts_recent();
                    app.nav_back = Some(app.mode);
                    app.mode = UiMode::Protocols;
                    app.clear_query();
                    app.protocols_selected = 0;
                    app.protocols_preview_scroll = 0;
                    app.protocols_loaded = false;
                    spawn_load_protocols_view(tx.clone());
                    app.status_banner = Some(if sub == "edit" {
                        "Select a protocol and press Enter or Ctrl+E to edit in $EDITOR.".into()
                    } else {
                        "Type a protocol name and press Ctrl+N to create & edit.".into()
                    });
                    return AppAction::None;
                }
                let target_path = if sub == "edit" {
                    if let Some(spec) = omafind_core::protocols::find_protocol(arg) {
                        Ok(std::path::PathBuf::from(spec.file_path))
                    } else {
                        omafind_core::protocols::write_protocol_scaffold(arg)
                    }
                } else {
                    omafind_core::protocols::write_protocol_scaffold(arg)
                };
                return match target_path {
                    Ok(path) => {
                        let name = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or(arg)
                            .to_string();
                        AppAction::EditProtocolInEditor { name, path }
                    }
                    Err(e) => {
                        app.status_banner = Some(e);
                        AppAction::None
                    }
                };
            }

            let full = if trimmed_rest.is_empty() {
                cmd.to_string()
            } else {
                format!("{cmd} {trimmed_rest}")
            };
            if cmd == "/protocols"
                || trimmed_rest.is_empty()
                || sub == "list"
                || sub == "ls"
            {
                app.cancel_audit_watch();
                app.cancel_contacts_recent();
                app.nav_back = Some(app.mode);
                app.mode = UiMode::Protocols;
                let filter_q = if matches!(sub.as_str(), "list" | "ls") {
                    arg.to_string()
                } else {
                    trimmed_rest.to_string()
                };
                app.set_query_text(filter_q);
                app.protocols_selected = 0;
                app.protocols_preview_scroll = 0;
                app.protocols_loaded = false;
                spawn_load_protocols_view(tx.clone());
                return AppAction::None;
            }

            app.mode = UiMode::Chat;
            match omafind_core::protocols::parse_protocol_trigger(&full) {
                Some(omafind_core::protocols::ProtocolTrigger::Run {
                    name,
                    note,
                    dry_run,
                }) => {
                    crate::worker::spawn_run_protocol(tx.clone(), name, note, dry_run);
                }
                Some(omafind_core::protocols::ProtocolTrigger::Resume { run_id }) => {
                    crate::worker::spawn_resume_protocol(tx.clone(), run_id);
                }
                _ => {
                    crate::worker::spawn_list_protocols(tx.clone());
                }
            }
            AppAction::None
        }
        "/history" | "/chats" | "/resume" => {
            app.history_from_landing = app.mode == UiMode::Chat && app.turns.is_empty();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::History;
            app.set_query_text(rest);
            app.history_selected = 0;
            app.history_preview_scroll = 0;
            app.history_loaded = false;
            spawn_load_chat_history(tx.clone());
            AppAction::None
        }
        "/screen" => {
            app.cancel_screen();
            let gen = app.screen_gen;
            if rest.eq_ignore_ascii_case("clear") || rest.eq_ignore_ascii_case("off") {
                app.screen_context_text = None;
                app.screen_window_label = None;
                app.status_banner = Some("Screen context cleared.".into());
            } else if rest.eq_ignore_ascii_case("region") {
                app.screen_task = Some(spawn_screen_capture(tx.clone(), gen, true, None));
            } else if let Some(after_region) = rest
                .strip_prefix("region ")
                .or_else(|| rest.strip_prefix("REGION "))
            {
                let q = after_region.trim();
                app.screen_task = Some(spawn_screen_capture(
                    tx.clone(),
                    gen,
                    true,
                    (!q.is_empty()).then(|| q.to_string()),
                ));
            } else {
                let followup = (!rest.is_empty()).then_some(rest);
                app.screen_task = Some(spawn_screen_capture(tx.clone(), gen, false, followup));
            }
            AppAction::None
        }
        "/search" => {
            open_search_scope(app, ScopeTab::All, rest, tx);
            AppAction::None
        }
        "/contacts" => {
            app.cancel_audit_watch();
            app.cancel_contacts_recent();
            app.nav_back = Some(app.mode);
            app.mode = UiMode::Contacts;
            app.set_query_text(rest);
            app.contacts_selected = 0;
            app.contacts_preview_scroll = 0;
            app.contacts_filter_idx = 0;
            app.contacts_recent_key = None;
            app.contacts_recent_messages.clear();
            app.contacts_loaded = false;
            spawn_load_contacts(tx.clone());
            AppAction::None
        }
        "/apps" | "/app" => {
            open_search_scope(app, ScopeTab::Apps, rest, tx);
            AppAction::None
        }
        "/open" => {
            let trimmed = rest.trim();
            if trimmed.is_empty() {
                open_search_scope(app, ScopeTab::Apps, String::new(), tx);
                return AppAction::None;
            }
            let hits = omafind_core::apps::search_desktop_apps_cached(trimmed, 5);
            if let Some(top) = hits.first() {
                if top.score >= 50.0 {
                    app.record_input_history(&format!("/open {trimmed}"));
                    app.clear_query();
                    return AppAction::LaunchApp(top.app.clone());
                }
                open_search_scope(app, ScopeTab::Apps, trimmed.to_string(), tx);
            } else {
                app.status_banner = Some(format!("No app matching \"{trimmed}\"."));
            }
            AppAction::None
        }
        "/docs" => {
            open_search_scope(app, ScopeTab::Docs, rest, tx);
            AppAction::None
        }
        "/images" => {
            open_search_scope(app, ScopeTab::Images, rest, tx);
            AppAction::None
        }
        "/img" | "/image" => {
            let trimmed = rest.trim();
            if trimmed.is_empty() {
                app.status_banner =
                    Some("Usage: /img <path> [question]  (or /images to browse indexed images)".into());
            } else {
                let (raw_path, followup) = split_first_path_token(trimmed);
                let expanded = omafind_core::paths::expand_home(&raw_path);
                if !expanded.is_file() {
                    app.status_banner = Some(format!("Image not found: {}", expanded.display()));
                } else if !omafind_core::extract::is_image_file(&expanded) {
                    app.status_banner = Some(format!(
                        "Unsupported image format: {} (png/jpg/webp/gif/bmp)",
                        expanded.display()
                    ));
                } else {
                    let canon = std::fs::canonicalize(&expanded)
                        .unwrap_or(expanded)
                        .to_string_lossy()
                        .into_owned();
                    app.mode = UiMode::Chat;
                    if followup.is_empty() {
                        app.clear_query();
                        crate::worker::spawn_local_image_inspect(tx.clone(), canon);
                    } else {
                        let prompt = format!("\"{canon}\" {followup}");
                        trigger_ai_opts(app, prompt, false, false, false, tx);
                    }
                }
            }
            AppAction::None
        }
        "/mail" => {
            if let Some((tab, q)) = MailFilterTab::from_arg(&rest) {
                app.mail_filter = tab;
                open_search_scope(app, ScopeTab::Mail, q, tx);
            } else {
                app.mail_filter = MailFilterTab::All;
                open_search_scope(app, ScopeTab::Mail, rest, tx);
            }
            AppAction::None
        }
        "/receipts" => {
            app.mail_filter = MailFilterTab::Receipts;
            open_search_scope(app, ScopeTab::Mail, rest, tx);
            AppAction::None
        }
        "/digest" => {
            let days = rest
                .trim()
                .trim_end_matches('d')
                .parse::<u32>()
                .unwrap_or(7)
                .clamp(1, 90);
            app.status_banner = Some(format!("Generating {days}d cross-channel digest…"));
            spawn_mail_digest(tx.clone(), days);
            AppAction::None
        }
        "/wa" => {
            open_search_scope(app, ScopeTab::WhatsApp, rest, tx);
            AppAction::None
        }
        "/drafts" => {
            open_search_scope(app, ScopeTab::Drafts, rest, tx);
            AppAction::None
        }
        "/copy" => {
            let arg = (!rest.is_empty()).then_some(rest.as_str());
            copy_current_context(app, arg);
            AppAction::None
        }
        "/plan" => {
            if rest.is_empty() {
                app.status_banner = Some("Usage: /plan [--high] <question>".into());
            } else {
                let (deep, clean_q) = if let Some(after) = rest
                    .strip_prefix("--high ")
                    .or_else(|| rest.strip_prefix("--deep "))
                    .or_else(|| rest.strip_prefix("deep "))
                {
                    (true, after.trim().to_string())
                } else {
                    (false, rest.clone())
                };
                if clean_q.is_empty() {
                    app.status_banner = Some("Usage: /plan [--high] <question>".into());
                } else {
                    app.record_input_history(&format!("/plan {rest}"));
                    trigger_ai_opts(app, clean_q, true, true, deep, tx);
                }
            }
            AppAction::None
        }
        "/deep" => {
            if rest.is_empty() {
                app.status_banner = Some("Usage: /deep <question>".into());
            } else {
                app.record_input_history(&rest);
                trigger_ai(app, rest, true, tx);
            }
            AppAction::None
        }
        "/roots" => {
            spawn_roots_command(tx.clone(), rest);
            AppAction::None
        }
        "/reindex" => {
            spawn_reindex(tx.clone());
            AppAction::None
        }
        "/stats" => {
            app.show_observability = true;
            AppAction::None
        }
        "/agy" => make_handoff_action(app, (!rest.is_empty()).then_some(rest)),
        "/clear" | "/new" => {
            reset_to_landing_clean(app, tx);
            AppAction::None
        }
        "/help" => {
            app.turns.push(ChatTurn::system_note(
                "/help",
                "Commands:\n\
                 - `/audit [q]` — live monitor of WhatsApp Command Centre triggers, `/ok` gates, traces & responses\n\
                 - `/history [q]` (`/chats`) — browse, filter, resume, or delete previous chats\n\
                 - `/screen [region|clear|question]` — zero-flash window, exact doc/tmux, or region capture\n\
                 - `/apps [q]` | `/open <name>` — fuzzy-search & launch desktop and Omarchy web apps (`Alt+Enter` from Live Recall)\n\
                 - `/search [q]`, `/docs`, `/mail [core|reply|receipts|promo]`, `/receipts`, `/wa`, `/drafts` — full-screen index browser (`Ctrl+F`)\n\
                 - `/digest [days]` — zero-LLM cross-channel digest across Email & WhatsApp (awaiting replies, active chats, receipts)\n\
                 - `/contacts [q]` — inspect unified Email + WhatsApp contact graph & aliases\n\
                 - `/protocols [q]` (`/p edit <name>`, `/p new <name>`) — browse, edit (`$EDITOR`), or create TOML recipes\n\
                 - `/p [--dry-run] <name> [note]` — execute or dry-run a composable TOML protocol\n\
                 - `/drafts` — review, edit (`$EDITOR`), or send pending email & WhatsApp drafts\n\
                 - `/copy [code|all]` — copy selection, active split pane, latest answer, code block, or full chat (`Ctrl+Y`)\n\
                 - `/plan [--high] <q>` — zero-PII Gemini 4 Neon DAG planning + local Qwen execution\n\
                 - `/deep <q>` — force full LLM reasoning (`Ctrl+R` re-runs last turn deeply)\n\
                 - `/roots` | `/roots add ~/path` | `/roots remove ~/path` — manage indexed folders\n\
                 - `/reindex` — scan configured folders now\n\
                 - `/stats` — observability & index health (`Ctrl+O`)\n\
                 - `/agy [task]` — hand off full session to Antigravity CLI (`Ctrl+G`)\n\
                 - `/new` | `/clear` — clear back to home (`Ctrl+L`)   ·   `/quit` — exit (`Ctrl+C`)\n\n\
                 Shortcuts:\n\
                 - `Ctrl+L` clear to home   ·   `Alt+←` back   ·   `Esc` fold/back/quit (on home)\n\
                 - `Drag` / `Double-click` select & copy   ·   `Ctrl+Y` copy view   ·   `Ctrl+S` sources\n\
                 - `Ctrl+T` trace/plan   ·   `Ctrl+F` browse   ·   `Alt+H` / `F1` inline hints   ·   `↑`/`↓` scroll/history   ·   `Ctrl+W` del word",
            ));
            app.chat_auto_scroll = true;
            AppAction::None
        }
        "/quit" | "/exit" => AppAction::Quit,
        _ => {
            app.status_banner = Some(format!("Unknown command '{cmd}'. Type /help."));
            AppAction::None
        }
    }
}

pub(super) fn open_search_scope(
    app: &mut AppState,
    scope: ScopeTab,
    query: String,
    tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    app.sources_view = false;
    app.confirm_prune_promo = false;
    app.mail_triage_bar_open = false;
    app.select_first_hit_on_results = false;
    app.nav_back = Some(app.mode);
    app.mode = UiMode::Search;
    app.scope = scope;
    app.set_query_text(query);
    trigger_search(app, tx);
}

pub(super) fn make_handoff_action(app: &AppState, override_query: Option<String>) -> AppAction {
    let query = override_query
        .or_else(|| {
            let trimmed = app.query.trim();
            (!trimmed.is_empty() && !trimmed.starts_with('/')).then(|| trimmed.to_string())
        })
        .or_else(|| {
            app.turns
                .iter()
                .rev()
                .find(|t| !t.is_system_note)
                .map(|t| t.query.clone())
        })
        .unwrap_or_default();

    AppAction::HandoffAgy {
        query,
        transcript: app.format_transcript_for_handoff(),
        screen_context: app.screen_context_text.clone(),
    }
}

pub(super) fn split_first_path_token(s: &str) -> (String, String) {
    let trimmed = s.trim_start();
    if let Some(q) = trimmed.chars().next().filter(|&c| c == '"' || c == '\'') {
        let inner = &trimmed[q.len_utf8()..];
        if let Some(end) = inner.find(q) {
            return (
                inner[..end].to_string(),
                inner[end + q.len_utf8()..].trim().to_string(),
            );
        }
    }
    match trimmed.find(char::is_whitespace) {
        Some(idx) => (trimmed[..idx].to_string(), trimmed[idx..].trim().to_string()),
        None => (trimmed.to_string(), String::new()),
    }
}
