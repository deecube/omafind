# omafind

**Spotlight, AI Web Search, and On-Screen Context for [Omarchy Linux](https://omarchy.org/)** — powered by [Vicinae](https://vicinae.com/), styled to match Omarchy's sharp design language, and synced automatically with `omarchy theme set` and `omarchy font set`.

---

## Features

* **Single-Surface Unified Spotlight + AI HUD (`SUPER + SPACE`):**
  * Instant app/file/clipboard/calculator launcher (Vicinae) with Omarchy's `0px` sharp corners, `2px` accent borders, `0.95` surface opacity, and active Omarchy font.
  * Typing in the primary launcher fuses live **`Pending Email Drafts`**, **`Documents & Notes`**, **`Emails & WhatsApp`**, and **`Recent Chats`** alongside **`Ask AI`** with inline **Draft Action Cards** right inside answers (`Enter` to approve & send over SMTP or discard without leaving the HUD).
  * Multi-turn follow-up conversations, 3-column `<Grid>` image gallery (`Ctrl + I`), source snippets (`Ctrl + S`), and persistent local chat history (`AI Search History` / `Ctrl + H`).
* **Graceful Sensitivity Privacy Router + Hybrid Split-Synthesis:**
  * Every source carries a sensitivity tier (`public`, `workspace`, `private_local`). Queries touching only public/workspace context route via cloud LLMs + Tavily; queries touching `private_local` context automatically route to on-device **Ollama** (`qwen2.5:3b` over `127.0.0.1:11434/api/chat` with `keep_alive: "15m"` and uniform `num_ctx: 2048`), or execute a 3-stage **Hybrid Split-Synthesis** (`Local De-identify → Anon Web Search → Local Final Synthesis`) when live web verification is needed.
  * **CPU-Friendly Edge Optimizations:** Static system-prompt KV-prefix pinning, HUD pre-warming, zero-LLM lookup cards (`< 20ms` for simple inbox/file checks, `Ctrl + R` to synthesize deeply), `0.2ms` deterministic query scrubbing ahead of LLM fallback, compact query-centered snippets, and zero-width HTML preheader stripping.
  * If local Ollama is offline, `omafind` fails closed with an inline Choice Card (`Show Local Excerpts` / `Setup Ollama` / `Allow Cloud Once`) — never leaking raw private messages unexpectedly.
* **On-Demand Screen Context (`SUPER + ALT + A` → `Ask Screen`):**
  * Captures active Hyprland window info, terminal `cwd`/process, active browser tab, primary selection / clipboard, and dark-mode in-memory window OCR (`grim` → `magick` → `tesseract`) *only* when triggered — zero background recording and no temp screenshots saved to disk.
  * **Privacy gates:** Automatically blocks capture on password managers (`1password`, `bitwarden`, `keepassxc`), polkit/pinentry prompts, and private/incognito browsers, and redacts API keys/tokens before any prompt leaves the machine.
* **Local Knowledge Daemon, Hybrid Vector Recall & `agy` MCP Bridge (`omafind-d` + `omafind mcp`):**
  * Native Rust `systemd --user` daemon (`omafind-d`) continuously indexes Markdown notes, PDFs (`pdftotext`), text, and code files across `~/Desktop` and `~/Documents` into a `0600` SQLite WAL FTS5 index via kernel `inotify`, enriched asynchronously via `/api/embed` batches (`nomic-embed-text`) + Reciprocal Rank Fusion (RRF).
  * Stopword-free prefix FTS5 matching (`"term"*`), calibrated cosine vector gates (`>= 0.62` standalone / `>= 0.44` corroborating), intent-scoped routing (`email` / `whatsapp` / `docs`), and query-centered snippets prevent unrelated hits in natural-language queries.
  * **`Search Personal Context`** Vicinae command delivers sub-25ms hybrid recall across documents, emails, and WhatsApp messages over a same-UID Unix socket, plus **`Continue in Antigravity (agy)` (`Ctrl + Shift + G`)** to escalate context into a floating terminal agent session.
  * **`omafind mcp`** + **`vicinae mcp`** (wired automatically via `omafind mcp-setup` / `--with-mcp`) give Antigravity CLI and compatible agents screen context, document/message recall, local Ollama private distillation (`omafind_query_private`), and two-phase email drafting with hard secret-path blocking.
* **IMAP/SMTP Email & Opt-In Read-Only WhatsApp Connectors (`Review Drafts`):**
  * Configure Gmail, Fastmail, iCloud, Outlook, Proton Bridge, or custom IMAP/SMTP cleanly via `omafind auth add-email` — passwords are stored in Linux Secret Service (`org.freedesktop.secrets`), never in plain text config files.
  * Link WhatsApp Read-Only Multi-Device cleanly via terminal QR code (`omafind auth add-whatsapp`, persisted in `whatsapp.db`, `sensitivity = "private_local"`, live/history sync with newsletter/status filtering and exclusion rules).
  * Calling `omafind_send_email_draft` opens Vicinae's **`Review Drafts`** view (or surfaces an inline Draft Card) with a cryptographic out-of-band confirmation challenge before dispatching over TLS/STARTTLS SMTP (`lettre`) and logging to `audit.log`.
* **Dynamic Omarchy Sync & CLI (`omafind`):**
  * Automatically re-themes Vicinae on `omarchy theme set` and updates fonts on `omarchy font set`.
  * `omafind doctor` verifies `vicinae.service`, `omafind-d.service`, local Ollama readiness, extension commands, AI models, MCP wiring, hooks, context tools, and Hyprland bindings.

---

## Quick Install (One Command)

```bash
git clone https://github.com/deecube/omafind.git
cd omafind
./install.sh
```

Or run the CLI directly:

```bash
./bin/omafind install
```

### Options

* `--dry-run` — Preview every action without modifying files or packages.
* `--keep-shortcuts` — Keep existing `SUPER + SPACE`, `SUPER + ALT + SPACE`, and `SUPER + ALT + A` Hyprland bindings untouched.
* `--skip-extension` — Skip building `extension/` locally (e.g. if installing **AI Web Search** from the Vicinae Store).
* `--skip-engine` — Skip compiling/installing the native Rust `omafind-engine` daemon/MCP binary.
* `--with-mcp` — Register `vicinae` and `omafind` MCP servers in `~/.gemini/config/mcp_config.json` (also runs automatically when `~/.gemini/config` already exists).

---

## Post-Install Setup

1. Press **`SUPER + SPACE`** → **`Ctrl + ,`** → **Extensions** → **AI Web Search** and enter your **Tavily API Key** (`tvly-...`).
2. Under **AI** in Vicinae Settings, add your model provider (e.g. **Antigravity**, **Groq**, **OpenAI**, or **Ollama**), or paste a **Groq API Key** (`gsk_...`) directly in the extension preferences.
3. Run diagnostics anytime:
   ```bash
   omafind doctor
   ```

---

## Shortcuts & Commands

| Shortcut / Command | Action |
| :--- | :--- |
| `SUPER + SPACE` | Toggle unified **omafind HUD** (`Pending Drafts`, `Documents`, `Emails`, `WhatsApp`, `Recent Chats` & `Ask AI`) |
| `SUPER + ALT + Q` | Toggle **Vicinae App/Command Launcher** (`vicinae toggle`, with unified-context fallback) |
| `SUPER + ALT + A` | **Ask Screen** (captures active window, terminal/browser context, selection, clipboard & OCR) |
| `SUPER + ALT + SPACE` | Open the Omarchy system menu |
| `omafind doctor` | Verify services (`vicinae`, `omafind-d`), local Ollama, extension, AI models, MCP, hooks, and tools |
| `omafind status [--json]` | Inspect `omafind-d` socket health, Ollama status, and indexed file/message & draft counts |
| `omafind search <query>` | Query the local SQLite FTS5 knowledge index from the terminal |
| `omafind auth add-email` | Configure & verify IMAP/SMTP credentials in Linux Secret Service |
| `omafind auth add-whatsapp` | Opt-in QR linking for read-only WhatsApp Web ingestion (`whatsapp.db`) |
| `omafind sync [--json]` | Trigger incremental IMAP email sync now |
| `omafind drafts list` | Inspect pending email drafts from terminal (or use Vicinae **Review Drafts**) |
| `omafind mcp-setup` | Register `vicinae` + `omafind` MCP servers for Antigravity CLI (`agy`) |
| `omafind update` | Rebuild Rust engine + extension, re-render theme, restart services |
| `omafind context --json` | Inspect captured on-demand context payload |
| `omafind uninstall` | Cleanly remove hooks, `omafind-d` service, binaries, bindings, and reset theme |

Inside `AI Web Search` / `Ask Screen` / `Search Personal Context`:
* `Enter` — Ask a follow-up question (or open selected document)
* `Ctrl + Shift + G` — **Continue in Antigravity (`agy`)** with captured context
* `Ctrl + I` — Browse images (`<Grid>`)
* `Ctrl + S` — Browse full source snippets
* `Ctrl + H` — Browse/resume/delete saved chat history
* `Ctrl + R` — Regenerate answer / Reindex local files
* `Ctrl + N` — Start a new search

---

## Architecture

```text
omafind/
├── Cargo.toml               # Rust workspace (omafind-core, omafind-connectors, omafind-daemon, omafind-cli)
├── crates/                  # Keyring vault, SQLite FTS5, IMAP/SMTP connectors, IPC daemon, stdio MCP server
├── bin/omafind              # Unified CLI dispatcher & Omarchy installer/hooks
├── extension/               # Vicinae TypeScript extension (ask, history, screen, personal, drafts)
├── integration/             # Hyprland bindings, themed/vicinae.toml.tpl, systemd unit, theme/font hooks
├── docs/                    # TECHNICAL_ARCHITECTURE.md & IMPLEMENTATION_PLAN.md
├── scripts/export-store.sh  # Exports extension/ cleanly to vicinaehq/extensions
└── PKGBUILD                 # Arch/AUR packaging definition
```

---

## Uninstall

```bash
omafind uninstall   # or ./uninstall.sh
```

Cleanly removes the managed Hyprland bindings block, `theme-set` and `font-set` hooks, theme template, and CLI symlink, and resets Vicinae's theme back to `vicinae-dark` / `vicinae-light` while keeping your personal API settings and chat history intact.
