# omafind Implementation & Robustness Plan

**Status:** Phases 1–4 Complete (`v0.3.0`–`v0.6.0` shipped & deployed); Phase 5 (`v0.7.0`) Planned  
**Target Version:** `v0.7.0` (Next) · [TECHNICAL_ARCHITECTURE.md](./TECHNICAL_ARCHITECTURE.md)

---

## 1. Diagnosed Root Causes (Current `v0.2.0`)

1. **Shortcut Collision (`SUPER + CTRL + A` → Audio Settings):**
   * `/usr/share/omarchy/default/hypr/bindings/utilities.lua#L113` already binds `SUPER + CTRL + A` to `Audio` (`{ panel = "omarchy.audio" }`).
   * Because `omafind` used `o.bind` instead of a conflict-free chord, Hyprland kept both bindings and fired the Omarchy Audio panel.
   * Additionally, `/usr/share/omarchy/default/hypr/envs.lua` does not guarantee `~/.local/bin` is on Hyprland's keybind dispatcher `PATH`, so bindings must invoke the explicit `~/.local/bin/omafind` path.

2. **Incomplete / Mis-targeted Screen Context (`omafind context`):**
   * **Hidden-workspace bug:** When `--behind-vicinae` inspects `hyprctl clients -j`, closed special workspaces (such as `special:qconsole`) still report `mapped: true`, causing capture to target a hidden window instead of the visible window on the active monitor.
   * **Dark-theme OCR loss:** Feeding dark-mode Hyprland screenshots (e.g., Tokyo Night `#a9b1d6` on `#1a1b26`) directly from `grim` into `tesseract` with `--psm 6` misses most low-contrast UI text, headings, and sparse elements.
   * **Missing high-signal non-OCR context:** Current capture omits other visible windows on the active workspace, separates/loses either clipboard or primary selection when both exist, lacks terminal `cwd`/foreground command inspection, and does not pull active browser tab title/URL via Vicinae's `BrowserExtension` API.

---

## 2. Phase 1 — Robust `Ask Screen` & Rich Context (`v0.3.0`)

### 2.1 Conflict-Free Keybinding & Dispatcher Path
- [x] Replace `SUPER + CTRL + A` with **`SUPER + ALT + A`** (verified unbound across `/usr/share/omarchy/default/hypr/bindings/`).
- [x] Invoke `os.getenv("HOME") .. "/.local/bin/omafind ask-screen"` directly in `~/.config/hypr/bindings.lua` so Hyprland never fails on `PATH`.
- [x] Clean up any stale `SUPER + CTRL + A` entry during `omafind install` and reload + verify `hyprctl configerrors`.

### 2.2 Accurate Visible-Window & Workspace Discovery (`bin/omafind`)
- [x] Query `hyprctl monitors -j`, `hyprctl activewindow -j`, and `hyprctl clients -j`.
- [x] Resolve visible workspace IDs on the focused monitor (`specialWorkspace.id` if open, plus `activeWorkspace.id`) so `--behind-vicinae` never selects a hidden special-workspace window.
- [x] Collect metadata for **all visible windows** on the active monitor (`visibleWindows`), not just one window.
- [x] Capture **both** primary selection (`wl-paste -p`) and clipboard (`wl-paste`) separately when they differ.
- [x] **Terminal enrichment:** When the active window is a terminal (`foot`, `alacritty`, `kitty`, `ghostty`, `org.omarchy.agent`) with a PID, inspect `/proc/<pid>` to include the foreground child process name and working directory (`cwd`).

### 2.3 High-Recall In-Memory OCR Pipeline (`grim` + `magick` + `tesseract`)
- [x] Pipe `grim -g "<x,y wxh>" -` through ImageMagick (`magick`) in memory (zero temp screenshots on disk):
  * Detect mean luma; if dark background (`mean < 0.5`), `-negate` to dark-on-white.
  * Apply `-colorspace Gray -resize 150% -normalize` and pass to `tesseract stdin stdout --oem 1 --psm 3`.
  * Fall back gracefully to direct `grim | tesseract` if `magick` is unavailable.
- [x] Validate geometry bounds against the focused monitor so scaled (`1.6x`) or edge-snapped windows never fail `grim -g`.

### 2.4 Browser Tab Enrichment (`extension/src/context.ts`)
- [x] Query `BrowserExtension.getTabs()` (when available/active and not blocked by privacy rules) to attach the active browser tab's `title` and `url`.

### 2.5 Security & Privacy Guardrails
- [x] Check sensitive-window deny-list (`1password`, `bitwarden`, `keepassxc`, `polkit`, `pinentry`, `seahorse`, `private browsing`, `incognito`, `inprivate`) against the target window **before** running `wl-paste`, `grim`, or `BrowserExtension`.
- [x] Redact credential/token patterns (`tvly-`, `gsk_`, `sk-`, `gho_`, `ghp_`, `AIza`, `AKIA`, `Bearer `) across `bin/omafind` and `extension/src/api.ts`.
- [x] Keep zero screenshot files on disk; store runtime handoff JSON under `$XDG_RUNTIME_DIR` with `0600` (`umask 077`) and unlink immediately on read.

### 2.6 `Ask Screen` UI & `omafind doctor` Polish
- [x] Display structured context summary in `Ask Screen` preview (`Window`, `Terminal CWD`, `Active Tab`, `Visible Windows`, `Selection`, `Clipboard`, `OCR` char/line count).
- [x] Update `omafind doctor` to check `magick` (OCR preprocessing) and inspect `settings.json` for configured AI providers (`antigravity` / `groqApiKey`) instead of false-warning when `vicinae ai models` prints empty.

---

## 3. Future Phases (Tracked Roadmap)

### Phase 2 (`v0.4.0`) — `omafind-d` Rust Knowledge Daemon & MCP Bridge (Shipped)
- [x] Rust Cargo workspace (`omafind-core`, `omafind-daemon`, `omafind-cli` → `omafind-engine`) + `systemd --user` `omafind-d.service` indexing Markdown/PDF/text/code into `0600` SQLite WAL FTS5 via `inotify`.
- [x] Expose `0600` same-UID Unix socket RPC (`<25ms` retrieval) and `omafind mcp` stdio server (`omafind_get_screen_context`, `omafind_search_documents`, `omafind_read_document`) + `omafind mcp-setup`.
- [x] Vicinae **`Search Personal Context`** command & **`Continue in agy` (`Ctrl + Shift + G`)** handoff.

### Phase 3 (`v0.5.0`) — Standard IMAP/SMTP Email & Out-of-Band Send Gate (Shipped)
- [x] Linux Secret Service (`org.freedesktop.secrets`) vault (`omafind auth add-email` / `status` / `remove-email`), incremental IMAP `BODY.PEEK[]` sync (`messages_fts`), HTML sanitizer, and `lettre` TLS/STARTTLS SMTP dispatch.
- [x] MCP tools (`omafind_search_messages`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_send_email_draft`), `audit.log`, and Vicinae **`Review Drafts`** view with cryptographic out-of-band confirmation nonce.

### Phase 4 (`v0.6.0`) — Unified HUD UX, Graceful Ollama Router, CPU Optimizations & WhatsApp Connector (Shipped)
- [x] **Direct `SUPER + SPACE` Unified HUD:** Rebound `SUPER + SPACE` → `omafind hud` (toggling `@deecube/ai-web-search:ask` directly with live `Pending Drafts`, `Documents`, `Emails`, `WhatsApp`, `Recent Chats` + Ollama pre-warm) and moved native Vicinae App Launcher to `SUPER + ALT + Q` (hydrating `unifiedQuery` on fallback).
- [x] **Sensitivity Privacy Router + Split-Synthesis:** Local `/api/chat` NDJSON streaming (`qwen2.5:3b`, `keep_alive: "15m"`, `num_ctx: 2048`, `STATIC_SYSTEM_PROMPT` KV-prefix reuse), `< 20ms` zero-LLM lookup fast-path, `0.22ms` deterministic `fast_deidentify_query`, `omafind_query_private` MCP distillation, and calm offline Choice Cards.
- [x] **Calibrated Hybrid Recall & WhatsApp:** Async `nomic-embed-text` batch embedder, stopword-free prefix FTS5 (`"term"*`), calibrated cosine gates (`>= 0.62` / `>= 0.44`), centered snippets, HTML filler stripping, and opt-in read-only WhatsApp Multi-Device connector (`omafind auth add-whatsapp`).

### Phase 5 (`v0.7.0`, In Progress) — Spatial HUD, Live Type-Ahead Artifacts, Attachments & Multi-Account Mail
- [x] Streamline HUD question display, add interactive `EditDraftForm` (`To`, `Cc`, `Subject`, `Body`), in-place AI draft revision (`Ctrl+E`), hardened `<omafind_draft>` parsing, and programmatic zero-send E2E tests.
- [x] Adopt Omarchy-inspired idle drill-down navigation (`Menu`: `Email Drafts`, `Ask Screen`, `Personal Context`, `Chat History`), full-width answer layout with compact italicized prompt captions, and menu-driven **Observability Inspector (`Actions → Advanced` / `Ctrl+Shift+O`)**.
- [x] Merge `documents_fts` filename matches with `chunks_fts` body hits (`q4_vendor_proposal.pdf` + `cloud_pricing_2026.csv`), add adaptive `10s`/`60s` background embedder polling, `omafind reindex --messages` (`messages_cleaned: 192`), and `Open App Launcher` (`Ctrl + L`).
- [ ] **Generous Vicinae HUD Window Sizing:** Configure `launcher_window.size` (`~1040 × 660` scaled cleanly to monitor resolution via `omafind install` / `~/.config/vicinae/settings.json`) to replace Vicinae's cramped `770 × 480` default.
- [ ] **Live Type-Ahead Local Recall Across Files, Messages & Artifacts (`ask.tsx` + `omafind-core`):** Keep idle serene (`Menu` + top 3 `Recent`), then run `100%` local `unified_query` whenever `query.length >= 2` to display compact matching `Documents`, `Emails & WhatsApp`, `Drafts`, and **SQLite FTS5/vector-indexed Past Chats & Created Artifacts** beneath `Ask AI`.
- [ ] **Strict Boundary Enforcement (`Vicinae Core` vs `omafind`):** Keep OS apps, clipboard history, calculator, snippets, and quick filename picks inside Vicinae (`SUPER + ALT + Q` + `Ctrl + L`), while unifying live personal-context search cleanly inside `omafind` (`SUPER + SPACE`) with deep scoped browsing remaining available in `Personal Context`.
- [ ] **End-to-End Email Draft Attachments:** Extend `update_draft` (`db.rs`, `ipc.rs`, `omafind-daemon`) with `validate_attachment_paths` support for editing attachments, add an `Attachments` field/file picker to `EditDraftForm` (`extension/src/components.tsx`), expose optional `"attachments"` paths in `buildUserContextPrompt` (`extension/src/api.ts`), and consider optional `~/Downloads` root + `.docx` extraction in `extract.rs`.
- [ ] Run interactive `omafind auth add-whatsapp` QR pairing + Chromium/incognito `Ask Screen` (`SUPER + ALT + A`) checks and add clickable desktop draft notifications + optional XOAUTH2 / multi-account `[connectors.email]`.

---

## 4. Verification Criteria (`v0.3.0` – `v0.7.0`)
- [x] `omarchy menu keybindings --print` shows `SUPER ALT + A → Ask Screen (omafind)` with **zero** duplicate `SUPER CTRL + A` entry.
- [ ] Interactive UI check (`v0.7.0`): Larger Vicinae window renders cleanly without text clipping; typing `>= 2` chars streams local files/emails/artifacts beneath `Ask AI`; `Actions → Advanced → Observability Inspector` opens telemetry on demand; Chromium/incognito `Ask Screen` works cleanly.
- [x] `omafind context --json` & `--behind-vicinae --json` verified against dark terminal (`foot`); programmatic E2E draft creation/revision/edit/discard suite passed with zero emails sent.
- [x] `npm run lint`, `npx tsc --noEmit`, `npm run build`, `cargo test --workspace --locked`, and `omafind doctor` all pass cleanly.
- [x] Tagged `v0.3.0`–`v0.6.0` on `deecube/omafind` and synced `extension/` to `deecube/extensions` (`feat/ai-web-search`).
