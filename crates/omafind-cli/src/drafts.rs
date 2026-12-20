//! Email draft CLI commands: `list`, `show`, `edit` (`$EDITOR`), `review`/`confirm`, and `discard`.

use crate::output::{bold, cyan, dim, green, yellow};
use clap::Subcommand;
use omafind_core::db::{DraftRecord, IndexDb};
use omafind_core::ipc::{send_ipc_request, DaemonRequest, DaemonResponse};
use omafind_core::paths::{db_path, ensure_secure_dir, runtime_dir};
use serde_json::json;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

#[derive(Subcommand)]
pub enum DraftsSubcommand {
    /// List pending (or all recent) drafts
    List {
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Display full details of a draft
    Show {
        draft_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Edit a pending draft in `$EDITOR` (updates recipients, subject, attachments, and body)
    Edit { draft_id: String },
    /// Interactively review, optionally edit in `$EDITOR`, and approve/discard a pending draft
    Review { draft_id: String },
    /// Alias for `review` (backward compatible)
    Confirm { draft_id: String },
    /// Discard a pending draft
    Discard { draft_id: String },
}

fn render_draft_header(d: &DraftRecord) {
    let is_wa = d.connector == "whatsapp";
    println!("{} {}", bold("Draft:"), cyan(&d.draft_id));
    println!(
        "{} {}",
        bold("Channel:"),
        if is_wa { green("whatsapp") } else { cyan("email") }
    );
    println!("{} {}", bold("Status:"), yellow(&d.status));
    if is_wa {
        println!("{} {}", bold("Chat:"), bold(&d.display_title()));
        println!("{} {}", bold("JID:"), d.to.join(", "));
    } else {
        println!("{} {}", bold("To:"), d.to.join(", "));
        if !d.cc.is_empty() {
            println!("{} {}", bold("Cc:"), d.cc.join(", "));
        }
        if !d.attachments.is_empty() {
            println!("{} {}", bold("Attachments:"), d.attachments.join(", "));
        }
        println!("{} {}", bold("Subject:"), bold(&d.display_title()));
    }
    println!("{}", dim("────────────────────────────────────────────────────────────"));
    println!("{}", d.body);
    println!("{}", dim("────────────────────────────────────────────────────────────"));
}

/// Formats a draft as a channel-appropriate editable text file for `$EDITOR`.
fn format_editable_draft(d: &DraftRecord) -> String {
    if d.connector == "whatsapp" {
        format!(
            "Channel: whatsapp\nJID: {}\nChat: {}\n---\n{}\n",
            d.to.join(", "),
            d.subject,
            d.body
        )
    } else {
        format!(
            "To: {}\nCc: {}\nSubject: {}\nAttachments: {}\n---\n{}\n",
            d.to.join(", "),
            d.cc.join(", "),
            d.subject,
            d.attachments.join(", "),
            d.body
        )
    }
}

struct EditedDraftFields {
    to: Vec<String>,
    cc: Vec<String>,
    subject: String,
    attachments: Vec<String>,
    body: String,
}

/// Splits comma-separated recipients or attachment paths while preserving commas inside `"..."`
/// (e.g. RFC-5322 `"Rivera, Alex" <alex@example.com>`).
fn split_quote_aware_csv(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                cur.push(ch);
            }
            '\\' if in_quotes => {
                cur.push(ch);
                if let Some(nxt) = chars.next() {
                    cur.push(nxt);
                }
            }
            ',' if !in_quotes => {
                let trimmed = cur.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

fn parse_editable_draft(raw: &str) -> Result<EditedDraftFields, String> {
    let normalized = raw.replace("\r\n", "\n");
    let (headers_part, body_part) = normalized
        .split_once("\n---\n")
        .ok_or_else(|| "Missing `---` separator between headers and body.".to_string())?;

    let mut to = Vec::new();
    let mut cc = Vec::new();
    let mut subject = String::new();
    let mut attachments = Vec::new();

    for line in headers_part.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let val = v.trim();
        match k.trim().to_ascii_lowercase().as_str() {
            "to" | "jid" => to = split_quote_aware_csv(val),
            "cc" => cc = split_quote_aware_csv(val),
            "subject" | "chat" => subject = val.to_string(),
            "attachments" => attachments = split_quote_aware_csv(val),
            _ => {}
        }
    }
    if to.is_empty() {
        return Err("Draft requires at least one recipient in `To:` or `JID:`.".into());
    }
    Ok(EditedDraftFields {
        to,
        cc,
        subject,
        attachments,
        body: body_part.trim_end().to_string(),
    })
}

/// Splits a `$VISUAL` / `$EDITOR` command string (such as `"omarchy-launch-editor --inline"` or
/// `"\"/opt/My Editor/edit\" --wait"`) into `(program, args)`. Returns `None` if unclosed quotes
/// or shell control operators (`|`, `;`, `&`, `$`, `>`, `<`, `` ` ``) require `/bin/sh -c`.
fn split_editor_command(raw: &str) -> Option<(String, Vec<String>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, '|' | ';' | '&' | '$' | '>' | '<' | '`'))
    {
        return None;
    }

    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = trimmed.chars();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => {
                    if let Some(nxt) = chars.next() {
                        cur.push(nxt);
                    }
                }
                _ => cur.push(ch),
            }
        } else {
            match ch {
                c if c.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                '\'' => {
                    in_single = true;
                    in_token = true;
                }
                '"' => {
                    in_double = true;
                    in_token = true;
                }
                '\\' => {
                    in_token = true;
                    if let Some(nxt) = chars.next() {
                        cur.push(nxt);
                    }
                }
                _ => {
                    in_token = true;
                    cur.push(ch);
                }
            }
        }
    }

    if in_single || in_double {
        return None;
    }
    if in_token {
        tokens.push(cur);
    }
    let mut iter = tokens.into_iter();
    let prog = iter.next()?;
    if prog.contains('=') && !prog.contains('/') {
        return None;
    }
    Some((prog, iter.collect()))
}

fn resolve_editor_binary(prog: &str) -> PathBuf {
    let p = Path::new(prog);
    if p.components().count() > 1 {
        return p.to_path_buf();
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(prog);
            if cand.is_file() {
                return cand;
            }
        }
    }
    let omarchy_cand = Path::new("/usr/share/omarchy/bin").join(prog);
    if omarchy_cand.is_file() {
        return omarchy_cand;
    }
    PathBuf::from(prog)
}

fn spawn_user_editor(editor_cmd: &str, file: &Path) -> Result<ExitStatus, String> {
    if let Some((prog, mut args)) = split_editor_command(editor_cmd) {
        let resolved = resolve_editor_binary(&prog);
        let base = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&prog)
            .to_ascii_lowercase();
        if matches!(
            base.as_str(),
            "code" | "code-oss" | "codium" | "cursor" | "zed" | "zeditor" | "subl"
        ) && !args.iter().any(|a| a == "--wait" || a == "-w")
        {
            args.push("--wait".to_string());
        }
        Command::new(&resolved)
            .args(&args)
            .arg(file)
            .status()
            .map_err(|e| format!("Failed launching editor '{editor_cmd}': {e}"))
    } else {
        // POSIX fallback (matches `git commit`) passing `file` safely via positional `$1`.
        Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("{editor_cmd} \"$1\""))
            .arg("sh")
            .arg(file)
            .status()
            .map_err(|e| format!("Failed launching editor '{editor_cmd}': {e}"))
    }
}

pub fn preferred_user_editor() -> String {
    std::env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("EDITOR").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "vi".to_string())
}

/// Opens an existing file (such as a `~/.config/omafind/protocols/<name>.toml` recipe) directly
/// in `$VISUAL`/`$EDITOR` and reports whether the contents changed.
pub fn open_path_in_editor(path: &Path) -> Result<bool, String> {
    let before = fs::read_to_string(path).unwrap_or_default();
    let editor = preferred_user_editor();
    let status = spawn_user_editor(&editor, path)?;
    if !status.success() {
        return Err(format!("Editor '{editor}' exited with non-zero status"));
    }
    let after = fs::read_to_string(path).unwrap_or_default();
    Ok(after != before)
}

pub async fn edit_draft_in_editor(draft: &DraftRecord) -> Result<DraftRecord, String> {
    let dir = runtime_dir();
    let _ = ensure_secure_dir(&dir);
    let ext = if draft.connector == "whatsapp" {
        "txt"
    } else {
        "eml"
    };
    let tmp = dir.join(format!(
        "omafind-draft-{}-{}.{ext}",
        draft.draft_id,
        std::process::id()
    ));
    let initial = format_editable_draft(draft);
    fs::write(&tmp, &initial).map_err(|e| format!("Failed creating temp draft file: {e}"))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));

    let editor = preferred_user_editor();
    let status = spawn_user_editor(&editor, &tmp)?;

    let edited = fs::read_to_string(&tmp).unwrap_or_default();

    if !status.success() {
        return Err(format!(
            "Editor '{editor}' exited with non-zero status (draft preserved at {})",
            tmp.display()
        ));
    }
    if edited == initial {
        let _ = fs::remove_file(&tmp);
        return Ok(draft.clone());
    }

    let parsed = parse_editable_draft(&edited).map_err(|e| {
        format!(
            "{e} (your edits are preserved at {})",
            tmp.display()
        )
    })?;
    let updated = match send_ipc_request(&DaemonRequest::UpdateDraft {
        draft_id: draft.draft_id.clone(),
        to: parsed.to.clone(),
        cc: parsed.cc.clone(),
        subject: parsed.subject.clone(),
        body: parsed.body.clone(),
        attachments: Some(parsed.attachments.clone()),
    })
    .await
    {
        Ok(DaemonResponse::DraftUpdated { draft }) => draft,
        Ok(DaemonResponse::Error { message }) => {
            return Err(format!(
                "{message} (your edits are preserved at {})",
                tmp.display()
            ));
        }
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
            let db = IndexDb::open(&db_path()).map_err(|e| {
                format!("{e} (your edits are preserved at {})", tmp.display())
            })?;
            db.update_draft(
                &draft.draft_id,
                &parsed.to,
                &parsed.cc,
                &parsed.subject,
                &parsed.body,
                Some(&parsed.attachments),
            )
            .map_err(|e| format!("{e} (your edits are preserved at {})", tmp.display()))?
        }
        Err(e) => {
            return Err(format!(
                "{e} (your edits are preserved at {})",
                tmp.display()
            ));
        }
        Ok(other) => {
            return Err(format!(
                "Unexpected daemon response: {other:?} (your edits are preserved at {})",
                tmp.display()
            ));
        }
    };
    let _ = fs::remove_file(&tmp);
    Ok(updated)
}

async fn load_draft(draft_id: &str) -> Result<DraftRecord, String> {
    let drafts = match send_ipc_request(&DaemonRequest::ListDrafts {
        include_closed: true,
    })
    .await
    {
        Ok(DaemonResponse::DraftsList { drafts }) => drafts,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
            IndexDb::open(&db_path())?.list_drafts(true)?
        }
        Err(e) => return Err(e),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };
    drafts
        .into_iter()
        .find(|d| d.draft_id == draft_id)
        .ok_or_else(|| format!("Draft '{draft_id}' not found"))
}

async fn review_draft(draft_id: String) -> Result<(), String> {
    let entries = match send_ipc_request(&DaemonRequest::ListPendingApprovals).await {
        Ok(DaemonResponse::PendingApprovals { entries }) => entries,
        Ok(DaemonResponse::Error { message }) => return Err(message),
        Err(e) => return Err(format!("omafind-d must be running to dispatch drafts: {e}")),
        Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
    };
    let mut entry = entries
        .into_iter()
        .find(|e| e.draft.draft_id == draft_id)
        .ok_or_else(|| format!("Pending draft '{draft_id}' not found"))?;

    loop {
        render_draft_header(&entry.draft);
        let send_label = if entry.draft.connector == "whatsapp" {
            "[s] Send WhatsApp now  [e] Edit in $EDITOR  [d] Discard  [q] Cancel:"
        } else {
            "[s] Send email now  [e] Edit in $EDITOR  [d] Discard  [q] Cancel:"
        };
        print!("{} ", bold(send_label));
        io::stdout().flush().map_err(|e| e.to_string())?;
        let mut ans = String::new();
        io::stdin().read_line(&mut ans).map_err(|e| e.to_string())?;
        match ans.trim().to_ascii_lowercase().as_str() {
            "e" | "edit" => {
                entry.draft = edit_draft_in_editor(&entry.draft).await?;
                println!("{}", green("Draft updated."));
            }
            "s" | "send" | "y" | "yes" => {
                return resolve_and_print(draft_id, true, entry.challenge).await;
            }
            "d" | "discard" => {
                return resolve_and_print(draft_id, false, None).await;
            }
            "q" | "quit" | "" => {
                println!("{}", dim("Cancelled (draft remains pending)."));
                return Ok(());
            }
            _ => println!("{}", yellow("Choose s (send), e (edit), d (discard), or q (cancel).")),
        }
    }
}

async fn resolve_and_print(
    draft_id: String,
    approve: bool,
    challenge: Option<String>,
) -> Result<(), String> {
    match send_ipc_request(&DaemonRequest::ResolveDraft {
        draft_id,
        approve,
        challenge,
    })
    .await?
    {
        DaemonResponse::SendOutcome(out) => {
            println!(
                "{} {} {}",
                green("Result:"),
                bold(&out.outcome),
                dim(out.sent_message_id.as_deref().unwrap_or(""))
            );
            Ok(())
        }
        DaemonResponse::Error { message } => Err(message),
        other => Err(format!("Unexpected daemon response: {other:?}")),
    }
}

pub async fn cmd_drafts(sub: DraftsSubcommand) -> Result<(), String> {
    match sub {
        DraftsSubcommand::List { all, json } => {
            let drafts = match send_ipc_request(&DaemonRequest::ListDrafts {
                include_closed: all,
            })
            .await
            {
                Ok(DaemonResponse::DraftsList { drafts }) => drafts,
                Ok(DaemonResponse::Error { message }) => return Err(message),
                Err(ipc_err) if ipc_err.starts_with("Daemon offline") => {
                    IndexDb::open(&db_path())?.list_drafts(all)?
                }
                Err(e) => return Err(e),
                Ok(other) => return Err(format!("Unexpected daemon response: {other:?}")),
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "drafts": drafts }))
                        .map_err(|e| e.to_string())?
                );
            } else if drafts.is_empty() {
                println!("{}", dim("No drafts."));
            } else {
                for d in drafts {
                    let chan = if d.connector == "whatsapp" {
                        green("[whatsapp]")
                    } else {
                        cyan("[email]")
                    };
                    println!(
                        "{} {} {} -> {} | {}",
                        cyan(&d.draft_id),
                        chan,
                        yellow(&format!("[{}]", d.status)),
                        d.to.join(", "),
                        bold(&d.display_title())
                    );
                }
            }
            Ok(())
        }
        DraftsSubcommand::Show { draft_id, json } => {
            let draft = load_draft(&draft_id).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&draft).map_err(|e| e.to_string())?
                );
            } else {
                render_draft_header(&draft);
            }
            Ok(())
        }
        DraftsSubcommand::Edit { draft_id } => {
            let draft = load_draft(&draft_id).await?;
            let updated = edit_draft_in_editor(&draft).await?;
            println!(
                "{} Updated draft {} ({})",
                green("[ok]"),
                cyan(&updated.draft_id),
                updated.display_title()
            );
            Ok(())
        }
        DraftsSubcommand::Review { draft_id } | DraftsSubcommand::Confirm { draft_id } => {
            review_draft(draft_id).await
        }
        DraftsSubcommand::Discard { draft_id } => resolve_and_print(draft_id, false, None).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editable_draft_roundtrip_preserves_fields() {
        let draft = DraftRecord {
            draft_id: "dr_123456".into(),
            connector: "email".into(),
            to: vec!["a@example.com".into(), "b@example.com".into()],
            cc: vec!["c@example.com".into()],
            subject: "Q4 Update".into(),
            body: "Line 1\n\nLine 2".into(),
            attachments: vec!["/tmp/report.pdf".into()],
            reply_to_message_id: None,
            status: "pending".into(),
            created_at: 0,
            expires_at: 0,
            sent_message_id: None,
        };
        let rendered = format_editable_draft(&draft);
        let parsed = parse_editable_draft(&rendered).unwrap();
        assert_eq!(parsed.to, draft.to);
        assert_eq!(parsed.cc, draft.cc);
        assert_eq!(parsed.subject, draft.subject);
        assert_eq!(parsed.attachments, draft.attachments);
        assert_eq!(parsed.body, draft.body);
    }

    #[test]
    fn editable_draft_preserves_quoted_display_names_and_whatsapp_headers() {
        let email_draft = DraftRecord {
            draft_id: "dr_quoted".into(),
            connector: "email".into(),
            to: vec![
                "\"Rivera, Alex\" <alex@example.com>".into(),
                "b@example.com".into(),
            ],
            cc: Vec::new(),
            subject: "Re: Status".into(),
            body: "Sounds good.".into(),
            attachments: Vec::new(),
            reply_to_message_id: None,
            status: "pending".into(),
            created_at: 0,
            expires_at: 0,
            sent_message_id: None,
        };
        let parsed_email = parse_editable_draft(&format_editable_draft(&email_draft)).unwrap();
        assert_eq!(parsed_email.to, email_draft.to);

        let wa_draft = DraftRecord {
            draft_id: "dr_wa".into(),
            connector: "whatsapp".into(),
            to: vec!["15550109999@s.whatsapp.net".into()],
            cc: Vec::new(),
            subject: "Alex Rivera".into(),
            body: "On my way!".into(),
            attachments: Vec::new(),
            reply_to_message_id: None,
            status: "pending".into(),
            created_at: 0,
            expires_at: 0,
            sent_message_id: None,
        };
        let rendered_wa = format_editable_draft(&wa_draft);
        assert!(rendered_wa.contains("Channel: whatsapp\nJID: 15550109999@s.whatsapp.net\nChat: Alex Rivera\n---\n"));
        let parsed_wa = parse_editable_draft(&rendered_wa).unwrap();
        assert_eq!(parsed_wa.to, wa_draft.to);
        assert_eq!(parsed_wa.subject, "Alex Rivera");
        assert_eq!(parsed_wa.body, "On my way!");
    }

    #[test]
    fn splits_editor_commands_with_flags_and_quotes() {
        let (bin, args) = split_editor_command("omarchy-launch-editor --inline").unwrap();
        assert_eq!(bin, "omarchy-launch-editor");
        assert_eq!(args, vec!["--inline"]);

        let (bin2, args2) =
            split_editor_command("\"/opt/My Editor/bin/edit\" --wait -n").unwrap();
        assert_eq!(bin2, "/opt/My Editor/bin/edit");
        assert_eq!(args2, vec!["--wait", "-n"]);

        // Shell pipelines/variables fall back to `/bin/sh -c` (`None`).
        assert!(split_editor_command("EDITOR_WRAPPER=1 nvim").is_none());
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("draft test.eml");
        fs::write(&f, "hello").unwrap();
        let st = spawn_user_editor("sed -i 's/hello/edited/'", &f).unwrap();
        assert!(st.success());
        assert_eq!(fs::read_to_string(&f).unwrap(), "edited");
    }
}
