//! Deterministic slash-command parser for the WhatsApp `Me (Self)` Workstation Command Centre.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SessionTarget {
    /// Default smart behavior: swipe-reply resumes the quoted bubble's session; otherwise
    /// `/agy` starts fresh and `/ask` continues active context (forking automatically on topic switch).
    #[default]
    Auto,
    /// Explicitly forces a brand-new session (`--new` / `-n`), ignoring any quoted reply or active context.
    ForceNew,
    /// Explicitly continues the most recently active session (`-c` / `--continue`).
    ContinueLast,
    /// Resumes a specific session by full ID or `>= 4`-char prefix (`-r <id>` / `--resume <id>`).
    ResumeId(String),
}

pub type AgySessionTarget = SessionTarget;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteCommand {
    Help,
    Status,
    Digest {
        since_days: u32,
    },
    NewSession,
    Drafts,
    Jobs,
    Kill {
        job_id: String,
    },
    Confirm {
        code: Option<String>,
    },
    Cancel {
        target: Option<String>,
    },
    AskSessions,
    AskClean {
        target: String,
    },
    Ask {
        query: String,
        force_plan: bool,
        deep_plan: bool,
        force_web: bool,
        local_only: bool,
        session: SessionTarget,
    },
    Run {
        name: String,
        extra_args: Vec<String>,
    },
    AgySessions,
    AgyClean {
        target: String,
    },
    Agy {
        prompt: String,
        cwd: Option<String>,
        model: Option<String>,
        plan_only: bool,
        ephemeral: bool,
        session: AgySessionTarget,
    },
    Shell {
        command: String,
        cwd: Option<String>,
    },
    SaveMedia {
        dest: Option<String>,
        overwrite: bool,
    },
    Tray {
        clear: bool,
    },
    ProtocolList,
    ProtocolRun {
        name: String,
        note: Option<String>,
        dry_run: bool,
    },
    ProtocolRevise {
        run_id: String,
        instruction: String,
    },
    ProtocolResume {
        run_id: Option<String>,
    },
    Unknown {
        verb: String,
        hint: String,
    },
}

/// Tokenizes whitespace-separated arguments while respecting single and double quotes (`\"...\"`, `'...'`).
pub fn split_quoted_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if ch == '\\' && q == '"' {
                    if let Some(&next) = chars.peek() {
                        if next == '"' || next == '\\' {
                            cur.push(chars.next().unwrap_or(ch));
                            continue;
                        }
                    }
                    cur.push(ch);
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                } else if ch.is_whitespace() {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                } else {
                    cur.push(ch);
                }
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Extracts a 6-character challenge code from a quoted WhatsApp reply bubble containing `/ok <CODE>`.
pub fn extract_code_from_quoted_reply(quoted: &str) -> Option<String> {
    let lower = quoted.to_ascii_lowercase();
    for marker in ["/ok ", "/approve "] {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(marker) {
            let after = search_from + rel + marker.len();
            let token: String = quoted[after..]
                .trim_start_matches(|c: char| c.is_whitespace() || c == '`')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if is_challenge_code_shape(&token) {
                return Some(token.to_ascii_uppercase());
            }
            search_from = after;
        }
    }
    None
}

pub fn is_challenge_code_shape(s: &str) -> bool {
    s.len() == 6 && s.chars().all(|c| c.is_ascii_alphanumeric())
}

/// Extracts an `agy` conversation UUID (or >=6-char hex prefix) from a quoted WhatsApp `/agy`
/// reply bubble — checking both the top header (`◆ omafind · agy [68f2e6cc]`) so truncated quotes
/// still resolve cleanly and the full footer (`agy -r 68f2e6cc-abf7-4b22-9056-fb64bd2c9682`).
pub fn extract_agy_session_from_quoted_reply(quoted: &str) -> Option<String> {
    let lower = quoted.to_ascii_lowercase();
    for marker in ["agy -r ", "agy --resume ", "*agy session:* ", "agy session: "] {
        if let Some(pos) = lower.find(marker) {
            let after = &quoted[pos + marker.len()..];
            let cand: String = after
                .trim_start_matches(|c: char| c.is_whitespace() || c == '`' || c == '*')
                .chars()
                .take_while(|c| c.is_ascii_hexdigit() || *c == '-')
                .collect();
            let trimmed = cand.trim_matches('-');
            if trimmed.len() >= 6 && trimmed.chars().any(|c| c.is_ascii_hexdigit()) {
                return Some(trimmed.to_ascii_lowercase());
            }
        }
    }
    if let Some(first_line) = lower.lines().next() {
        if first_line.contains("· agy") {
            if let (Some(lb), Some(rb)) = (first_line.find('['), first_line.find(']')) {
                if rb > lb + 6 {
                    let inner = first_line[lb + 1..rb].trim();
                    if inner.len() >= 6
                        && inner.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
                    {
                        return Some(inner.to_string());
                    }
                }
            }
        }
    }
    None
}

/// Extracts an `/ask` chat session ID (or `>= 6`-char prefix) from a quoted WhatsApp `/ask`
/// reply bubble — checking both `"Chat Session: `9f3c12a0`"` and line 1 (`◆ omafind · local [9f3c12a0]`).
pub fn extract_ask_session_from_quoted_reply(quoted: &str) -> Option<String> {
    let lower = quoted.to_ascii_lowercase();
    if lower.lines().next().is_some_and(|fl| fl.contains("· agy")) {
        return None;
    }
    for marker in ["*chat session:* ", "chat session: ", "/ask -r "] {
        if let Some(pos) = lower.find(marker) {
            let after = &quoted[pos + marker.len()..];
            let cand: String = after
                .trim_start_matches(|c: char| c.is_whitespace() || c == '`' || c == '*')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
                .collect();
            let trimmed = cand.trim_matches('-');
            if trimmed.len() >= 6 {
                return Some(trimmed.to_ascii_lowercase());
            }
        }
    }
    if let Some(first_line) = lower.lines().next() {
        if first_line.contains("zero-llm")
            || first_line.contains("· local")
            || first_line.contains("· hybrid")
            || first_line.contains("· cloud")
        {
            if let (Some(lb), Some(rb)) = (first_line.find('['), first_line.find(']')) {
                if rb > lb + 6 {
                    let inner = first_line[lb + 1..rb].trim();
                    if inner.len() >= 6
                        && inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
                    {
                        return Some(inner.to_string());
                    }
                }
            }
        }
    }
    None
}

/// Interprets a plain-text (non-slash) WhatsApp swipe-reply onto an outbound `◆ omafind` bubble:
/// 1. Swipe-replying `ok`/`cancel` onto a `/ok <CODE>` challenge bubble confirms/cancels it.
/// 2. Swipe-replying onto any `◆ omafind · agy` bubble continues that exact `agy` session!
/// 3. Swipe-replying onto any `◆ omafind` `/ask` AI answer bubble continues that exact `/ask` session!
pub fn parse_quoted_daemon_followup(
    raw_reply: &str,
    quoted_text: Option<&str>,
    stanza_agy_id: Option<&str>,
    stanza_ask_id: Option<&str>,
) -> Option<RemoteCommand> {
    let trimmed = raw_reply.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') {
        return None;
    }

    // 1. Challenge confirmation/cancellation bubble
    if let Some(code) = quoted_text.and_then(extract_code_from_quoted_reply) {
        let word = trimmed.trim_matches('`').to_ascii_lowercase();
        if matches!(word.as_str(), "ok" | "yes" | "approve" | "confirm") {
            return Some(RemoteCommand::Confirm { code: Some(code) });
        }
        if matches!(word.as_str(), "cancel" | "no" | "abort" | "deny" | "discard") {
            return Some(RemoteCommand::Cancel { target: Some(code) });
        }
    }

    // 2. Direct reply onto an `/agy` session bubble (resolved via stanza ID or quoted text)
    let agy_cid = stanza_agy_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| quoted_text.and_then(extract_agy_session_from_quoted_reply));
    if let Some(cid) = agy_cid {
        let mut plan_only = false;
        let mut ephemeral = false;
        let mut remaining = trimmed;
        while let Some(first) = remaining.split_whitespace().next() {
            match first {
                "--plan" => {
                    plan_only = true;
                    remaining = remaining[first.len()..].trim_start();
                }
                "--ephemeral" | "--rm" => {
                    ephemeral = true;
                    remaining = remaining[first.len()..].trim_start();
                }
                _ => break,
            }
        }
        if !remaining.is_empty() {
            return Some(RemoteCommand::Agy {
                prompt: remaining.to_string(),
                cwd: None,
                model: None,
                plan_only,
                ephemeral,
                session: SessionTarget::ResumeId(cid),
            });
        }
    }

    // 3. Direct reply onto an `/ask` AI answer bubble (exact session via stanza ID / badge, or ContinueLast)
    let ask_cid = stanza_ask_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| quoted_text.and_then(extract_ask_session_from_quoted_reply));
    let is_ask_header = quoted_text
        .and_then(|q| q.lines().next())
        .is_some_and(|fl| {
            let l = fl.to_ascii_lowercase();
            l.contains("zero-llm")
                || l.contains("· local")
                || l.contains("· hybrid")
                || l.contains("· cloud")
        });
    if ask_cid.is_some() || is_ask_header {
        let mut force_plan = false;
        let mut deep_plan = false;
        let mut force_web = false;
        let mut local_only = false;
        let mut remaining = trimmed;
        while let Some(first) = remaining.split_whitespace().next() {
            match first {
                "--plan" => force_plan = true,
                "--deep" | "--high" => {
                    force_plan = true;
                    deep_plan = true;
                }
                "--web" => force_web = true,
                "--local" => local_only = true,
                _ => break,
            }
            remaining = remaining[first.len()..].trim_start();
        }
        if !remaining.is_empty() {
            let session = match ask_cid {
                Some(id) => SessionTarget::ResumeId(id),
                None => SessionTarget::ContinueLast,
            };
            return Some(RemoteCommand::Ask {
                query: remaining.to_string(),
                force_plan,
                deep_plan,
                force_web,
                local_only,
                session,
            });
        }
    }

    None
}

/// Parses a leading-slash command OR deterministic natural protocol trigger (`implement protocol <name>`)
/// from WhatsApp `Me (Self)`. Returns `None` for ordinary notes.
pub fn parse_remote_command(raw: &str) -> Option<RemoteCommand> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with("//") {
        return None;
    }

    if let Some(pt) = omafind_core::protocols::parse_protocol_trigger(trimmed) {
        return Some(match pt {
            omafind_core::protocols::ProtocolTrigger::List => RemoteCommand::ProtocolList,
            omafind_core::protocols::ProtocolTrigger::Run {
                name,
                note,
                dry_run,
            } => RemoteCommand::ProtocolRun {
                name,
                note,
                dry_run,
            },
            omafind_core::protocols::ProtocolTrigger::Resume { run_id } => {
                RemoteCommand::ProtocolResume { run_id }
            }
        });
    }

    if !trimmed.starts_with('/') {
        return None;
    }

    let (verb_raw, rest_raw) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[1..idx], trimmed[idx..].trim()),
        None => (&trimmed[1..], ""),
    };
    let verb = verb_raw.to_ascii_lowercase();
    if verb.is_empty() {
        return Some(RemoteCommand::Help);
    }

    match verb.as_str() {
        "help" | "h" | "?" => Some(RemoteCommand::Help),
        "status" | "stat" | "ping" => Some(RemoteCommand::Status),
        "digest" => {
            let days = rest_raw
                .split_whitespace()
                .next()
                .and_then(|tok| tok.trim_end_matches('d').parse::<u32>().ok())
                .unwrap_or(7)
                .clamp(1, 90);
            Some(RemoteCommand::Digest { since_days: days })
        }
        "new" | "reset" | "clear" => Some(RemoteCommand::NewSession),
        "drafts" => Some(RemoteCommand::Drafts),
        "jobs" | "ps" => Some(RemoteCommand::Jobs),
        "kill" | "abort" | "stop" => {
            let id = rest_raw.split_whitespace().next().unwrap_or("").trim();
            if id.is_empty() {
                Some(RemoteCommand::Unknown {
                    verb,
                    hint: "Usage: `/kill <job_id>` (see `/jobs` for active IDs).".into(),
                })
            } else {
                Some(RemoteCommand::Kill {
                    job_id: id.to_ascii_lowercase(),
                })
            }
        }
        "ok" | "approve" | "yes" | "confirm" => {
            let code = rest_raw
                .split_whitespace()
                .next()
                .map(|s| s.trim_matches('`').to_ascii_uppercase())
                .filter(|s| !s.is_empty());
            Some(RemoteCommand::Confirm { code })
        }
        "cancel" | "deny" | "no" | "discard" => {
            let target = rest_raw
                .split_whitespace()
                .next()
                .map(|s| s.trim_matches('`').to_ascii_uppercase())
                .filter(|s| !s.is_empty());
            Some(RemoteCommand::Cancel { target })
        }
        "chats" => Some(RemoteCommand::AskSessions),
        "ask" | "q" | "plan" => {
            let ask_usage = "Usage:\n• `/ask [--plan] [--deep] [--web] [--local] [-c | -r <id> | --new] <question>`\n• `/ask sessions` (`/chats`) — list saved `/ask` sessions\n• `/ask clean <id|all>` — delete WhatsApp `/ask` session(s)";
            if verb == "ask" {
                let first_word = rest_raw.split_whitespace().next().unwrap_or("");
                if first_word.eq_ignore_ascii_case("sessions")
                    || first_word.eq_ignore_ascii_case("list")
                    || first_word.eq_ignore_ascii_case("ls")
                {
                    let after = rest_raw[first_word.len()..].trim();
                    if after.is_empty() {
                        return Some(RemoteCommand::AskSessions);
                    }
                }
                if first_word.eq_ignore_ascii_case("clean") {
                    let target = rest_raw[first_word.len()..].trim().trim_matches('`');
                    if target.is_empty() {
                        return Some(RemoteCommand::Unknown {
                            verb,
                            hint: "Usage: `/ask clean <session_id|all>` (see `/ask sessions`)."
                                .into(),
                        });
                    }
                    return Some(RemoteCommand::AskClean {
                        target: target.to_string(),
                    });
                }
            }

            let mut force_plan = verb == "plan";
            let mut deep_plan = false;
            let mut force_web = false;
            let mut local_only = false;
            let mut session = SessionTarget::Auto;
            let mut remaining = rest_raw;

            while let Some(first) = remaining.split_whitespace().next() {
                match first {
                    "--plan" => {
                        force_plan = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "--deep" | "--high" => {
                        force_plan = true;
                        deep_plan = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "--web" => {
                        force_web = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "--local" => {
                        local_only = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-c" | "--continue" => {
                        session = SessionTarget::ContinueLast;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-n" | "--new" => {
                        session = SessionTarget::ForceNew;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-r" | "--resume" | "--conversation" => {
                        let after_flag = remaining[first.len()..].trim_start();
                        let Some((val, rest)) = take_one_arg(after_flag) else {
                            return Some(RemoteCommand::Unknown {
                                verb,
                                hint: ask_usage.into(),
                            });
                        };
                        session = SessionTarget::ResumeId(val.trim_matches('`').to_string());
                        remaining = rest;
                    }
                    _ => break,
                }
            }

            if remaining.is_empty() {
                Some(RemoteCommand::Unknown {
                    verb,
                    hint: ask_usage.into(),
                })
            } else {
                Some(RemoteCommand::Ask {
                    query: remaining.to_string(),
                    force_plan,
                    deep_plan,
                    force_web,
                    local_only,
                    session,
                })
            }
        }
        "run" => {
            let mut tokens = split_quoted_tokens(rest_raw);
            if tokens.is_empty() {
                Some(RemoteCommand::Unknown {
                    verb,
                    hint: "Usage: `/run <action> [args...]` (built-ins: `reindex`, `sync-mail`, `doctor`).".into(),
                })
            } else {
                let name = tokens.remove(0);
                Some(RemoteCommand::Run {
                    name,
                    extra_args: tokens,
                })
            }
        }
        "agy" => {
            let agy_usage = "Usage:\n• `/agy [--cwd <dir>] [--model <m>] [--plan] [--ephemeral] [-c | -r <id> | --new] <task>`\n• `/agy sessions` — list WhatsApp `agy` sessions\n• `/agy clean <id|all>` — delete remote `agy` session(s) from disk";
            let first_word = rest_raw.split_whitespace().next().unwrap_or("");
            if first_word.eq_ignore_ascii_case("sessions")
                || first_word.eq_ignore_ascii_case("list")
                || first_word.eq_ignore_ascii_case("ls")
            {
                let after = rest_raw[first_word.len()..].trim();
                if after.is_empty() {
                    return Some(RemoteCommand::AgySessions);
                }
            }
            if first_word.eq_ignore_ascii_case("clean") {
                let target = rest_raw[first_word.len()..].trim().trim_matches('`');
                if target.is_empty() {
                    return Some(RemoteCommand::Unknown {
                        verb,
                        hint: "Usage: `/agy clean <session_id|all>` (see `/agy sessions`).".into(),
                    });
                }
                return Some(RemoteCommand::AgyClean {
                    target: target.to_string(),
                });
            }

            let mut cwd: Option<String> = None;
            let mut model: Option<String> = None;
            let mut plan_only = false;
            let mut ephemeral = false;
            let mut session = AgySessionTarget::Auto;
            let mut remaining = rest_raw;

            while let Some(first) = remaining.split_whitespace().next() {
                match first {
                    "--plan" => {
                        plan_only = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "--ephemeral" | "--rm" => {
                        ephemeral = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-c" | "--continue" => {
                        session = AgySessionTarget::ContinueLast;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-n" | "--new" => {
                        session = AgySessionTarget::ForceNew;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    "-r" | "--resume" | "--conversation" => {
                        let after_flag = remaining[first.len()..].trim_start();
                        let Some((val, rest)) = take_one_arg(after_flag) else {
                            return Some(RemoteCommand::Unknown {
                                verb,
                                hint: agy_usage.into(),
                            });
                        };
                        session = AgySessionTarget::ResumeId(val.trim_matches('`').to_string());
                        remaining = rest;
                    }
                    "--cwd" | "-C" => {
                        let after_flag = remaining[first.len()..].trim_start();
                        let Some((val, rest)) = take_one_arg(after_flag) else {
                            return Some(RemoteCommand::Unknown {
                                verb,
                                hint: agy_usage.into(),
                            });
                        };
                        cwd = Some(val);
                        remaining = rest;
                    }
                    "--model" => {
                        let after_flag = remaining[first.len()..].trim_start();
                        let Some((val, rest)) = take_one_arg(after_flag) else {
                            return Some(RemoteCommand::Unknown {
                                verb,
                                hint: agy_usage.into(),
                            });
                        };
                        model = Some(val);
                        remaining = rest;
                    }
                    _ => break,
                }
            }

            if remaining.is_empty() {
                Some(RemoteCommand::Unknown {
                    verb,
                    hint: agy_usage.into(),
                })
            } else {
                Some(RemoteCommand::Agy {
                    prompt: remaining.to_string(),
                    cwd,
                    model,
                    plan_only,
                    ephemeral,
                    session,
                })
            }
        }
        "save" | "drop" => {
            let mut overwrite = false;
            let mut remaining = rest_raw;
            while let Some(first) = remaining.split_whitespace().next() {
                match first {
                    "--overwrite" | "-f" | "--force" => {
                        overwrite = true;
                        remaining = remaining[first.len()..].trim_start();
                    }
                    _ => break,
                }
            }
            let dest = if remaining.is_empty() {
                None
            } else if let Some((val, _)) = take_one_arg(remaining) {
                Some(val)
            } else {
                Some(remaining.to_string())
            };
            Some(RemoteCommand::SaveMedia { dest, overwrite })
        }
        "tray" => {
            let clear = matches!(
                rest_raw.split_whitespace().next().map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("clear" | "reset" | "empty")
            );
            Some(RemoteCommand::Tray { clear })
        }
        "sh" | "shell" => {
            let mut cwd: Option<String> = None;
            let mut remaining = rest_raw;
            if let Some(first) = remaining.split_whitespace().next() {
                if first == "--cwd" || first == "-C" {
                    let after_flag = remaining[first.len()..].trim_start();
                    let Some((val, rest)) = take_one_arg(after_flag) else {
                        return Some(RemoteCommand::Unknown {
                            verb,
                            hint: "Usage: `/sh [--cwd <dir>] <shell command>`".into(),
                        });
                    };
                    cwd = Some(val);
                    remaining = rest;
                }
            }
            if remaining.is_empty() {
                Some(RemoteCommand::Unknown {
                    verb,
                    hint: "Usage: `/sh [--cwd <dir>] <shell command>`".into(),
                })
            } else {
                Some(RemoteCommand::Shell {
                    command: remaining.to_string(),
                    cwd,
                })
            }
        }
        _ => Some(RemoteCommand::Unknown {
            verb: verb.clone(),
            hint: format!("Unknown command `/{verb}`. Send `/help` to list all Command Centre commands."),
        }),
    }
}

fn take_one_arg(s: &str) -> Option<(String, &str)> {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(quote) = trimmed.chars().next().filter(|&c| c == '"' || c == '\'') {
        let inner = &trimmed[quote.len_utf8()..];
        let end = inner.find(quote)?;
        let val = inner[..end].to_string();
        let rest = inner[end + quote.len_utf8()..].trim_start();
        Some((val, rest))
    } else {
        let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let val = trimmed[..end].to_string();
        let rest = trimmed[end..].trim_start();
        Some((val, rest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_notes_and_urls_return_none() {
        assert_eq!(parse_remote_command("Buy milk and eggs"), None);
        assert_eq!(parse_remote_command("https://example.com/foo"), None);
        assert_eq!(parse_remote_command("// comment note"), None);
    }

    #[test]
    fn parses_all_four_command_centre_verbs_and_flags() {
        assert_eq!(
            parse_remote_command("/ask --plan --web check my latest KIRAN email"),
            Some(RemoteCommand::Ask {
                query: "check my latest KIRAN email".into(),
                force_plan: true,
                deep_plan: false,
                force_web: true,
                local_only: false,
                session: SessionTarget::Auto,
            })
        );
        assert_eq!(
            parse_remote_command("/ask -r 9f3c12a0 draft a short reply"),
            Some(RemoteCommand::Ask {
                query: "draft a short reply".into(),
                force_plan: false,
                deep_plan: false,
                force_web: false,
                local_only: false,
                session: SessionTarget::ResumeId("9f3c12a0".into()),
            })
        );
        assert_eq!(
            parse_remote_command("/ask sessions"),
            Some(RemoteCommand::AskSessions)
        );
        assert_eq!(
            parse_remote_command("/chats"),
            Some(RemoteCommand::AskSessions)
        );
        assert_eq!(
            parse_remote_command("/digest 14d"),
            Some(RemoteCommand::Digest { since_days: 14 })
        );
        assert_eq!(
            parse_remote_command("/run backup \"~/Documents/notes\" --fast"),
            Some(RemoteCommand::Run {
                name: "backup".into(),
                extra_args: vec!["~/Documents/notes".into(), "--fast".into()],
            })
        );
        assert_eq!(
            parse_remote_command("/agy --cwd ~/Work/omafind --plan audit planner latency"),
            Some(RemoteCommand::Agy {
                prompt: "audit planner latency".into(),
                cwd: Some("~/Work/omafind".into()),
                model: None,
                plan_only: true,
                ephemeral: false,
                session: AgySessionTarget::Auto,
            })
        );
        assert_eq!(
            parse_remote_command("/agy -r 68f2e6cc now implement step 2"),
            Some(RemoteCommand::Agy {
                prompt: "now implement step 2".into(),
                cwd: None,
                model: None,
                plan_only: false,
                ephemeral: false,
                session: AgySessionTarget::ResumeId("68f2e6cc".into()),
            })
        );
        assert_eq!(
            parse_remote_command("/agy -c run the tests"),
            Some(RemoteCommand::Agy {
                prompt: "run the tests".into(),
                cwd: None,
                model: None,
                plan_only: false,
                ephemeral: false,
                session: AgySessionTarget::ContinueLast,
            })
        );
        assert_eq!(
            parse_remote_command("/agy sessions"),
            Some(RemoteCommand::AgySessions)
        );
        assert_eq!(
            parse_remote_command("/agy clean 68f2e6cc"),
            Some(RemoteCommand::AgyClean {
                target: "68f2e6cc".into(),
            })
        );
        assert_eq!(
            parse_remote_command("/sh --cwd \"~/Projects/legend-lab\" git status -sb"),
            Some(RemoteCommand::Shell {
                command: "git status -sb".into(),
                cwd: Some("~/Projects/legend-lab".into()),
            })
        );
        assert_eq!(
            parse_remote_command("/save"),
            Some(RemoteCommand::SaveMedia {
                dest: None,
                overwrite: false,
            })
        );
        assert_eq!(
            parse_remote_command("/drop --overwrite \"~/Pictures/My Shots/board.jpg\""),
            Some(RemoteCommand::SaveMedia {
                dest: Some("~/Pictures/My Shots/board.jpg".into()),
                overwrite: true,
            })
        );
        assert_eq!(
            parse_remote_command("implement protocol sunshine December infusion"),
            Some(RemoteCommand::ProtocolRun {
                name: "sunshine".into(),
                note: Some("December infusion".into()),
                dry_run: false,
            })
        );
        assert_eq!(
            parse_remote_command("/p --dry-run sunshine"),
            Some(RemoteCommand::ProtocolRun {
                name: "sunshine".into(),
                note: None,
                dry_run: true,
            })
        );
        assert_eq!(
            parse_remote_command("/tray clear"),
            Some(RemoteCommand::Tray { clear: true })
        );
        assert_eq!(
            parse_remote_command("/ok `k7m4p9`"),
            Some(RemoteCommand::Confirm {
                code: Some("K7M4P9".into())
            })
        );
    }

    #[test]
    fn extracts_challenge_code_from_mobile_swipe_reply_quote() {
        let bubble = "◆ omafind · confirm required\nAction: /sh git status\nReply `/ok K7M4P9` to execute or `/cancel K7M4P9` to abort.";
        assert_eq!(
            extract_code_from_quoted_reply(bubble).as_deref(),
            Some("K7M4P9")
        );

        let agy_bubble = "◆ omafind · agy · plan · ✓ 4.2s\nPlan ready.\n\nAgy Session: `68f2e6cc` · Desktop: `agy -r 68f2e6cc-abf7-4b22-9056-fb64bd2c9682`";
        assert_eq!(
            extract_agy_session_from_quoted_reply(agy_bubble).as_deref(),
            Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682")
        );

        // Truncated WhatsApp quote preview (header line only) still resolves session prefix!
        let truncated_quote = "◆ omafind · agy [68f2e6cc] · ✓ 4.2s\nHere is the long architecture...";
        assert_eq!(
            extract_agy_session_from_quoted_reply(truncated_quote).as_deref(),
            Some("68f2e6cc")
        );

        // Plain-text swipe-reply onto an agy bubble continues that exact session without typing `/agy`!
        assert_eq!(
            parse_quoted_daemon_followup("now implement step 1", Some(truncated_quote), None, None),
            Some(RemoteCommand::Agy {
                prompt: "now implement step 1".into(),
                cwd: None,
                model: None,
                plan_only: false,
                ephemeral: false,
                session: AgySessionTarget::ResumeId("68f2e6cc".into()),
            })
        );
        assert_eq!(
            parse_quoted_daemon_followup("--plan what files does step 2 touch?", None, Some("68f2e6cc-abf7-4b22-9056-fb64bd2c9682"), None),
            Some(RemoteCommand::Agy {
                prompt: "what files does step 2 touch?".into(),
                cwd: None,
                model: None,
                plan_only: true,
                ephemeral: false,
                session: AgySessionTarget::ResumeId("68f2e6cc-abf7-4b22-9056-fb64bd2c9682".into()),
            })
        );

        // Plain-text swipe-reply onto a local `/ask` bubble continues that exact `/ask` chat session!
        let ask_bubble = "◆ omafind · local [9f3c12a0] · qwen2.5:3b · 1.4s\nLatest email from KIRAN...\n\n───\nChat Session: `9f3c12a0` · turn 1 · reply directly to follow up";
        assert_eq!(
            extract_ask_session_from_quoted_reply(ask_bubble).as_deref(),
            Some("9f3c12a0")
        );
        assert!(
            extract_agy_session_from_quoted_reply(ask_bubble).is_none(),
            "/ask bubble must never be misclassified as /agy"
        );
        assert_eq!(
            parse_quoted_daemon_followup("what is their helpline phone number?", Some(ask_bubble), None, None),
            Some(RemoteCommand::Ask {
                query: "what is their helpline phone number?".into(),
                force_plan: false,
                deep_plan: false,
                force_web: false,
                local_only: false,
                session: SessionTarget::ResumeId("9f3c12a0".into()),
            })
        );

        // Plain-text swipe-reply "ok" onto a challenge bubble confirms it!
        assert_eq!(
            parse_quoted_daemon_followup("ok", Some(bubble), None, None),
            Some(RemoteCommand::Confirm {
                code: Some("K7M4P9".into())
            })
        );
    }
}
