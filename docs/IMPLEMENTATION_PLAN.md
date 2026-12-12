# omafind Implementation & Robustness Plan

**Status:** Phases 1–6 Complete · Phase 7 (Optional Polishing & Remaining Connectors) Open  
**Architecture:** [TECHNICAL_ARCHITECTURE.md](./TECHNICAL_ARCHITECTURE.md) · [README.md](../README.md)

---

## 1. Historical Context: Original `v0.2.0` Root Causes (Resolved)

The initial implementation fixed three foundational desktop integration gaps on Omarchy Linux:
1. **Shortcut Collision (`SUPER + CTRL + A` → Audio Settings):** Rebound to conflict-free `SUPER + ALT + A` invoking `~/.local/bin/omafind ask-screen` explicitly so Hyprland never misses `~/.local/bin` on dispatcher `PATH`.
2. **Mis-targeted Hidden Workspaces:** Workspace filtering inspects `hyprctl monitors -j` and `hyprctl clients -j` for active + open special workspaces so closed special workspaces never hijack screen capture.
3. **Dark-Theme OCR & Non-OCR Context:** Replaced external dark-theme loss with 4-layer native Wayland offscreen capture + exact `tmux`/open-doc/selection extraction + auto-inverted in-memory PGM (`P5`) `tesseract` OCR.

---

## 2. Completed Phases (`v0.3.0` – Present Pure-Rust Stack)

### Phase 1 (`v0.3.0`) — Robust `Ask Screen` & Rich Context
- [x] Conflict-free `SUPER + ALT + A` binding & `~/.config/hypr/hyprland.lua` floating HUD rules.
- [x] Multi-window visibility filtering, simultaneous clipboard + selection capture, terminal `cwd`/process inspection, sensitive-window blocking (`1password`, `bitwarden`, `keepassxc`, `seahorse`, `incognito`, `private browsing`), and credential redaction (`redact_secrets`).

### Phase 2 (`v0.4.0`) — `omafind-d` Rust Knowledge Daemon & MCP Bridge
- [x] Rust Cargo workspace + `systemd --user` `omafind-d.service` indexing Markdown/PDF/text/code into `0600` SQLite WAL FTS5 via `inotify` + `pdftotext`.
- [x] `0600` `SO_PEERCRED` Unix socket RPC (`<25ms` retrieval) + `omafind mcp` stdio JSON-RPC server + `omafind mcp-setup`.

### Phase 3 (`v0.5.0`) — IMAP/SMTP Email & Out-of-Band Confirmation Gate
- [x] `SecretVault` (`org.freedesktop.secrets`), incremental IMAP `BODY.PEEK[]` IDLE/poll sync, HTML sanitization, and `lettre` TLS/STARTTLS SMTP dispatch.
- [x] Email MCP tools (`omafind_search_messages`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_send_email_draft`), attachments validation (`validate_attachment_paths`), `$EDITOR` draft editing, and cryptographic `approval_nonce_hash` confirmation gate + `audit.log`.

### Phase 4 (`v0.6.0`) — Sensitivity Router, `EntityIndex` & Linked-Device Sync
- [x] Zero-LLM `<25ms` fast-path (`try_zero_llm_lookup`), deterministic web de-identification (`handle_deidentify_for_web`), `omafind_query_private` MCP local distillation, and fail-closed `PrivateLocal` Ollama isolation (`thinking = false` default, static KV-prefix pinning).
- [x] Calibrated hybrid `nomic-embed-text` dense vector + stopword-free prefix FTS5 RRF ranking, `EntityIndex` fuzzy contact/group resolution (`/contacts`), and `whatsapp-rust` `0.7` Multi-Device QR sync (`omafind auth add-whatsapp`).

### Phase 5 — Pure-Rust `omafind-tui` HUD & SQLCipher Encryption
- [x] Replaced the external Vicinae/TypeScript UI entirely with native Ratatui **`omafind-tui`**: live Omarchy `colors.toml` palette theming, serene Landing (`JUMP` + `RECENT`), unified `/` command drawer, `/search` (`Ctrl+F`) with `All | Docs | Images | Mail | WA | Drafts` scopes, `/history` session browser, `/contacts`, `/drafts`, `/stats` (`Ctrl+O`) observability, actionable numbered sources, clipboard copy, and `/clear` navigation.
- [x] Upgraded `index.db` and `whatsapp.db` to AES-256 **SQLCipher** (`bundled-sqlcipher`) with keys managed in Linux Secret Service (`SecretVault`) and automatic plaintext migration.
- [x] Replaced external `grim | magick` screen capture with native **4-layer Wayland capture**: `hyprland_toplevel_export_manager_v1` offscreen SHM buffer + exact `tmux` / `/proc` open-doc extraction + in-process grayscale/inverted PGM `tesseract` + `/screen region` (`slurp`).
- [x] Indexed local images (`png`, `jpg`, `jpeg`, `webp`, `gif`, `bmp`) with bounded `tesseract` OCR + `/images` / `/img` TUI preview (Sixel/halfblock).

### Phase 6 — Blind Cloud Planner, WhatsApp Command Centre & Composable Protocols
- [x] **Zero-PII Blind Cloud DAG Planner (`planner.rs` + `agy_planner.rs`):** Locally pseudonymizes entities/paths/emails/phones/quoted text (`pseudonymize_for_cloud_planner`) before `agy` (`gemini-4-neon-low`/`high` with `claude-opus-5-5-low` quota fallback and local Ollama timeout fallback), live-visualized plan steps, and persisted trace history.
- [x] **Two-Way WhatsApp & Workstation Command Centre (`command_centre/`):** Opt-in `read_only = false` WhatsApp drafts (`omafind_create_whatsapp_draft`) plus authenticated `Me (Self)` remote commands (`/ask`, `/agy`, `/sh`, `/run`, `/save`, `/tray`, `/drafts`, `/jobs`, `/kill`, `/new`, `/status`, `/help`), 6-char `/ok <CODE>` confirmation challenges, swipe-reply session continuation, WhatsApp Markdown formatting, and real-time `/audit` + `omafind audit -f` monitor.
- [x] **Composable TOML Protocols (`protocols.rs` + `protocol_executor.rs`):** Declarative recipe DAGs (`save_media`, `get_latest_thread`, `search_messages`, `search_docs`, `template`, `llm_draft`, `create_email_draft`, `create_whatsapp_draft`, `approve_draft`, `run_action`, `agy`, nested `protocol`), durable `protocol_runs` pause/resume across `/ok`, `$to`/`$attachments`-locked swipe-reply local `qwen` revision, and `/protocols` / `/p edit` `$EDITOR` management.

---

## 3. Phase 7 — Remaining Open Tracked Gaps

- [ ] **Structured Active Browser Tab / URL Context (`Flow 4`):** Browser extension tab extraction (`BrowserExtension.getTabs()`) was removed alongside Vicinae; open browser pages currently use window title, selection, and offscreen OCR/region capture unless a native browser companion or CDP integration is added.
- [ ] **`.docx` Extraction & Optional `~/Downloads` Default:** Add Office Open XML (`.docx`) text extraction in `crates/omafind-core/src/extract.rs` (and optionally expose `~/Downloads` root setup prompts).
- [ ] **Multi-Account Email & XOAUTH2 (`[connectors.email]`):** Extend `EmailConnectorConfig` from a single account table to multi-account IMAP/SMTP + XOAUTH2 token refresh.

---

## 4. Verification Baseline

- [x] `cargo test --workspace --locked` and `cargo clippy --workspace --all-targets -- -D warnings` enforced on workspace changes.
- [x] `omafind doctor` and `omafind eval` validate live `omafind-d`, Ollama, SQLCipher vault, MCP wiring, and search precision/latency.
- [x] Automated unit & E2E suites cover `command_centre`, `protocol_executor`, `agy_planner`, `pseudonymize_for_cloud_planner`, TUI rendering/navigation, and zero-send draft gates.
