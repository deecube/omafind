# omafind

**Privacy-first personal knowledge engine, native Rust TUI/CLI, zero-flash Wayland screen capture, and MCP server for [Omarchy Linux](https://omarchy.org/).**

Live-themed directly from your active Omarchy palette (`colors.toml`) with zero Electron, zero Node/npm, and zero external launcher dependencies.

## Highlights

* **Native Rust Split-Pane TUI HUD (`SUPER + SPACE`):**
  * Instant conversational AI & sub-25ms hybrid local recall across documents, PDFs, IMAP emails, WhatsApp messages, and saved chats.
  * **True-color syntax-highlighted code & shell blocks** rendered in uniform recessed panels.
  * **Encrypted Previous Chats (`/history`, `/chats`):** Every conversation auto-saves into AES-256 encrypted SQLCipher (`index.db`) with full working memory; browse, filter, preview, resume, or delete past sessions at any time.
  * **Live Recall Peek & Drawer (`Tab` / `Ctrl+F`):** Inspect files, threads, and pending email drafts directly.
* **4-Layer Zero-Flash Screen Context (`/screen`, `SUPER + ALT + A`):**
  * **Layer 1:** Direct Hyprland `hyprland_toplevel_export_manager_v1` offscreen buffer capture — reads the window behind `omafind` with zero flicker and zero window movement.
  * **Layer 2:** Exact-text-first extraction (`wl-paste -p`, `tmux capture-pane`, open local docs & PDFs via `/proc/<pid>/{fd,cmdline}` gated by `PolicyMatcher`).
  * **Layer 3:** Fast in-process Rust auto-inverted PGM → tuned `tesseract` OCR fallback.
  * **Layer 4:** `/screen region [question]` interactive `slurp` drag-select for isolating a specific error, paragraph, or table on dense pages.
* **Privacy-Routed Multi-Turn Agent Engine:**
  * **Zero-LLM Fast-Path (`<25ms`):** Index-grounded `EntityIndex` + unified Email/WhatsApp contact graph with typo tolerance & `[contacts.aliases]`.
  * **Local `private_local` Isolation:** Sensitive folders, IMAP emails, and WhatsApp messages stay strictly on-device via local Ollama (`qwen2.5:3b` + `nomic-embed-text`).
  * **Cloud + Web Hybrid:** Optional Groq/OpenAI + Tavily synthesis for workspace/public queries with strict PII de-identification.
  * **Two-Phase Email Draft Gate:** Inline Draft Cards + `$EDITOR` editing (`Ctrl+E`) + out-of-band confirmation challenge before TLS/STARTTLS SMTP dispatch.
* **Antigravity (`agy`) Integration:**
  * `Ctrl+G` / `/agy` hands off screen context, terminal `cwd`, and conversation transcript straight into `agy`.
  * `omafind mcp` exposes hardened JSON-RPC 2.0 tools (`omafind_get_screen_context`, `omafind_search_documents`, `omafind_read_document`, `omafind_search_messages`, `omafind_query_private`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_create_whatsapp_draft`, `omafind_send_email_draft`).
* **WhatsApp Command Centre & Composable Protocols:**
  * Opt-in `read_only = false` enables confirmed WhatsApp drafts plus authenticated `Me (Self)` remote workstation commands (`/ask`, `/agy`, `/sh`, `/run`, `/save`, `/p`) behind a 2-step `/ok <CODE>` gate and real-time `/audit` monitor.
  * Declarative TOML protocol DAGs (`~/.config/omafind/protocols/<name>.toml`) can be scaffolded, edited in `$EDITOR` via `/protocols`, and triggered from WhatsApp or TUI.

## Quick Start

```bash
git clone https://github.com/deecube/omafind.git
cd omafind
./install.sh        # Installs binaries (or release archive bins), systemd service, and Hyprland bindings
omafind setup       # Guided wizard: Ollama models, indexed folders, Email, WhatsApp, Cloud/MCP
```

### Shortcuts & Key Commands

| Binding / Command | Action |
|---|---|
| `SUPER + SPACE` | Toggle floating **omafind TUI HUD** |
| `SUPER + ALT + A` | Capture active screen & open **Ask Screen** |
| `/history [q]` | Browse, filter, preview, resume, or delete previous chats |
| `/screen [region\|clear\|q]` | Zero-flash behind-window, exact doc/tmux, or region capture |
| `/contacts [q]` | Inspect unified cross-channel contacts & aliases |
| `/drafts` | Review, edit (`Ctrl+E`), or send pending email & WhatsApp drafts |
| `/protocols` (`/p edit <name>`) | Browse, edit (`$EDITOR`), or run composable TOML protocol recipes |
| `/audit` | Monitor WhatsApp Command Centre triggers, `/ok` gates & responses |
| `/agy [task]` (`Ctrl+G`) | Hand off session & screen context to Antigravity CLI |
| `omafind setup` | Guided interactive setup (Ollama, folders, Email, WhatsApp, MCP) |
| `omafind doctor` | Verify daemon, Ollama, API keys, MCP, context tools, and bindings |
| `omafind eval` | Live search latency & retrieval precision benchmark |

## Repository Layout

```text
omafind/
├── bin/omafind               # Thin CLI wrapper & install/update/uninstall orchestrator
├── crates/
│   ├── omafind-core/         # SQLCipher index, EntityIndex, contact graph, privacy router, agent
│   ├── omafind-connectors/   # IMAP/SMTP email & WhatsApp Multi-Device + Command Centre connectors
│   ├── omafind-daemon/       # Background indexer, WAL reader/writer, Unix-socket IPC daemon
│   ├── omafind-tui/          # Native Ratatui TUI HUD, /history browser, shell code renderer
│   └── omafind-cli/          # CLI, Wayland toplevel capture, MCP server, agy handoff
├── integration/systemd/      # User systemd unit for omafind-d.service
├── docs/                     # Architecture & threat model documentation
├── PKGBUILD                  # Arch Linux package recipe (pure Rust, zero Node/Vicinae)
├── install.sh / uninstall.sh
```

## Uninstall

```bash
omafind uninstall
```

Removes the `omafind-d` systemd service, CLI symlinks, and managed Hyprland bindings while preserving your encrypted personal index and keyring credentials.
