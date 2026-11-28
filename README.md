# omafind

**Spotlight, AI Web Search, and On-Screen Context for [Omarchy Linux](https://omarchy.org/)** — powered by [Vicinae](https://vicinae.com/), styled to match Omarchy's sharp design language, and synced automatically with `omarchy theme set` and `omarchy font set`.

---

## Features

* **Unified Spotlight + AI Web Search (`SUPER + SPACE`):**
  * Instant app/file/clipboard/calculator launcher (Vicinae) with Omarchy's `0px` sharp corners, `2px` accent borders, `0.95` surface opacity, and active Omarchy font.
  * Root fallback searches the web with **Tavily** and streams a cited Markdown answer right inside a full-width Siri-style `<Detail>` panel via Vicinae AI (**Antigravity**, **Groq**, **OpenAI**, **Ollama**, etc.) or a direct Groq key.
  * Multi-turn follow-up conversations, 3-column `<Grid>` image gallery (`Ctrl + I`), source snippets (`Ctrl + S`), and persistent local chat history (`AI Search History` / `Ctrl + H`).
* **On-Demand Screen Context (`SUPER + ALT + A` → `Ask Screen`):**
  * Captures active Hyprland window info, terminal `cwd`/process, active browser tab, primary selection / clipboard, and dark-mode in-memory window OCR (`grim` → `magick` → `tesseract`) *only* when triggered — zero background recording and no temp screenshots saved to disk.
  * **Privacy gates:** Automatically blocks capture on password managers (`1password`, `bitwarden`, `keepassxc`), polkit/pinentry prompts, and private/incognito browsers, and redacts API keys/tokens before any prompt leaves the machine.
* **Local Knowledge Daemon & `agy` MCP Bridge (`omafind-d` + `omafind mcp`):**
  * Native Rust `systemd --user` daemon (`omafind-d`) continuously indexes Markdown notes, PDFs (`pdftotext`), text, and code files across `~/Desktop` and `~/Documents` into a `0600` SQLite WAL FTS5 index via kernel `inotify`.
  * **`Search Personal Context`** Vicinae command delivers sub-25ms full-text recall across documents and synced emails over a same-UID Unix socket, plus **`Continue in Antigravity (agy)` (`Ctrl + Shift + G`)** to escalate context into a floating terminal agent session.
  * **`omafind mcp`** + **`vicinae mcp`** (wired automatically via `omafind mcp-setup` / `--with-mcp`) give Antigravity CLI and compatible agents screen context, document recall, email search/threading, and two-phase email drafting with hard secret-path blocking.
* **Standard IMAP/SMTP Email Connector & Two-Phase Send Gate (`Review Drafts`):**
  * Configure Gmail, Fastmail, iCloud, Outlook, Proton Bridge, or custom IMAP/SMTP cleanly via `omafind auth add-email` — passwords are stored in Linux Secret Service (`org.freedesktop.secrets`), never in plain text config files.
  * Incremental `BODY.PEEK[]` sync (never marks unread emails read) indexes sanitized email bodies into SQLite FTS5.
  * Calling `omafind_send_email_draft` opens Vicinae's **`Review Drafts`** view with a cryptographic out-of-band confirmation challenge before dispatching over TLS/STARTTLS SMTP (`lettre`) and logging to `audit.log`.
* **Dynamic Omarchy Sync & CLI (`omafind`):**
  * Automatically re-themes Vicinae on `omarchy theme set` and updates fonts on `omarchy font set`.
  * `omafind doctor` verifies `vicinae.service`, `omafind-d.service`, extension commands, AI models, MCP wiring, hooks, context tools, and Hyprland bindings.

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
| `SUPER + SPACE` | Launch Vicinae / Spotlight & AI Web Search fallback |
| `SUPER + ALT + A` | **Ask Screen** (captures active window, terminal/browser context, selection, clipboard & OCR) |
| `SUPER + ALT + SPACE` | Open the Omarchy system menu |
| `omafind doctor` | Verify services (`vicinae`, `omafind-d`), extension, AI models, MCP, hooks, and tools |
| `omafind status [--json]` | Inspect `omafind-d` socket health and indexed file/message & draft counts |
| `omafind search <query>` | Query the local SQLite FTS5 knowledge index from the terminal |
| `omafind auth add-email` | Configure & verify IMAP/SMTP credentials in Linux Secret Service |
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
