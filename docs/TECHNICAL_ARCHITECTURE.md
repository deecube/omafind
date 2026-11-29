# `omafind` Technical Implementation & Product Architecture

**Status:** Implemented through Phase 4 (`v0.6.0` shipped & deployed) · Phase 5 Planned  
**Baseline:** [README.md](../README.md) · [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md)  
**Target Platform:** Omarchy Linux (Arch + Hyprland + Wayland) with Vicinae (`v0.30.1+`) and MCP clients (`agy`, Claude Code, Codex)

---

## 0. Locked Architectural Decisions

| Area | Decision | Rationale |
|---|---|---|
| **1. Core Runtime** | **Rust** (`omafind-d` + `omafind` Cargo workspace) | Single fast static/dynamic native binary (`<15 MB` idle RSS, sub-5ms socket/FTS5 latency), bundled SQLite FTS5, true zero-dependency installation via prebuilt `x86_64` GitHub Release binaries + source-built Arch `PKGBUILD` |
| **2. Email Connector** | **Standard IMAP + SMTP** (`async-imap` + `mail-parser` + `lettre`) | Broadest compatibility across Gmail (App Password / XOAUTH2), Fastmail, Proton Mail Bridge, iCloud, Zoho, and self-hosted Maildir/IMAP servers |
| **3. Send Confirmation UX** | **Vicinae-Native Out-of-Band Gate** (`@deecube/ai-web-search:drafts` + `draft.approve` IPC) | Cohesive Omarchy-themed Vicinae UI modal/view launched automatically when sending from `agy` or `SUPER + SPACE` — keeps `send` physically impossible for prompt injection while feeling native |
| **4. Messaging Connector** | **WhatsApp** (Multi-Device Linked-Device Sync, opt-in read-only) | Captures live + synced chats/groups (`whatsapp-rust` + `qr2term`), persisted in `whatsapp.db` (`0600`) |
| **5. Local AI & Vectors** | **Ollama** (`127.0.0.1:11434`, `/api/embed` batch + `/api/chat`) | Hybrid semantic + BM25 document/message recall (`nomic-embed-text`) and on-device `qwen2.5:3b` synthesis with KV-prefix pinning (`keep_alive: "15m"`, `num_ctx: 2048`) |

---

## 1. Entry Points, Shortcuts & Positioning Alongside `agy`

### Shortcuts & Entry Flow (Current Deployment)
| Shortcut | Command | Purpose |
|---|---|---|
| **`SUPER + SPACE`** | `~/.local/bin/omafind hud` (`vicinae state open` → close if open, else `vicinae cmd launch @deecube/ai-web-search:ask`) | Primary **Personal Context & AI HUD** (`omafind`): shows a calm Omarchy-style navigation menu when idle, streams 100% local FTS5/vector matches across files, emails, messages, drafts, and prior artifacts as you type, and synthesizes answers or drafts safely |
| **`SUPER + ALT + Q`** | `vicinae toggle` | Native **Vicinae OS Launcher**: app launching, window/focus, calculator, clipboard history, filename search (`files_search`), and system commands (falls back to `AI Web Search` with `unifiedQuery` hydration) |
| **`SUPER + ALT + A`** | `~/.local/bin/omafind ask-screen` | Captures visible window / terminal `cwd` / browser tab / dark-aware OCR before toggling `@deecube/ai-web-search:screen` |
| **`SUPER + ALT + SPACE`** | `{ menu = "root" }` | Omarchy system menu |

### Separation of Concerns: Vicinae Core vs `omafind` vs `agy`
Trying to rebuild OS launcher primitives that Vicinae already owns (or autonomous multi-step coding agents that `agy` already owns) fragments the desktop. At the same time, Vicinae's root search cannot execute live async queries against custom SQLite FTS5 + Ollama vector indexes without launching an extension command. The boundary is therefore deliberate:

| Capability | Vicinae Core + `vicinae mcp` *(Already Exists — Do Not Rebuild)* | `agy` CLI *(Agent Runtime)* | `omafind` (`omafind-d` + HUD) *(What We Own)* |
|---|---|---|---|
| **OS Launcher & Quick Utilities (`SUPER + ALT + Q`)** | **Apps**, **filename search (`files_search`)**, **clipboard history (`clipboard_search_history`)**, snippets, calculator, **`system_open`** | Interactive terminal/IDE sessions | **Never duplicates** apps, clipboard history, or generic filename picking; exposes `Ctrl + L` quick pivot if user wants Vicinae Launcher |
| **Personal Context & Artifact Search (`SUPER + SPACE`)** | None for full-text PDF/email/message/semantic recall | On-demand `rg`/`fd` (no persistent personal index) | **100% local live type-ahead search** (`< 25ms` FTS5 + `nomic-embed-text` vectors) across **document/PDF content, IMAP emails, WhatsApp, pending drafts, and previously created AI chats/artifacts** |
| **Desktop & Screen Awareness** | None (beyond own window state) | Sees repo files, not Wayland desktop behind terminal | Active monitor/workspace/window geometry, terminal `cwd`/process, browser tab metadata, dark-mode in-memory `grim + magick + tesseract` OCR (`SUPER + ALT + A`) |
| **Personal Comms & Safe Send** | None | None | IMAP sync + SMTP (`lettre`), opt-in read-only WhatsApp Multi-Device sync, Linux Secret Service (`org.freedesktop.secrets`), and out-of-band Draft Edit & Send gate |
| **Privacy Firewall & Observability** | Caller-managed | General workspace permissions | `public` / `workspace` / `private_local` sensitivity tiers, zero-LLM fast-path, hybrid split-synthesis, and menu-accessible **Observability Inspector (`Advanced → Ctrl+Shift+O`)** |

### What We Deliberately Reuse From Vicinae (`v0.30.1+`)
* **MCP Coexistence:** `omafind install --with-mcp` registers **both** `vicinae` (`clipboard_search_history`, `clipboard_read_entry`, `files_search`, `system_open`) and `omafind` side-by-side so `omafind mcp` never duplicates Vicinae primitives.
* **Window Sizing & Canvas Allocation:** Vicinae defaults `launcher_window.size` to `770 × 480`, which cramps Markdown answers, inline drafts, and master-detail previews into narrow truncated columns. `omafind install` / `~/.config/vicinae/settings.json` should size `launcher_window.size` generously (e.g., `1040 × 660` scaled cleanly to the active display while preserving Vicinae's ~`1.6:1` aspect ratio) so answers and type-ahead personal context hits have room to breathe.

---

## 2. System Architecture

```mermaid
flowchart LR
    User["User Shortcuts & CLI\n(SUPER+SPACE Unified HUD / SUPER+ALT+Q Launcher / SUPER+ALT+A Ask Screen)"]

    subgraph HUD["Instant Desktop HUD (Vicinae + Extension)"]
        VicUI["Vicinae Extension\n(ask / history / screen / search-context / drafts)"]
        VicMCP["vicinae mcp\n(files_search, clipboard, system_open)"]
    end

    subgraph RustEngine["omafind Native Rust Engine (systemd --user)"]
        CLI["omafind CLI & omafind mcp\n(stdio JSON-RPC 2.0)"]
        Daemon["omafind-d (Tokio Daemon)\n(Unix Socket: XDG_RUNTIME_DIR/omafind.sock)"]
        SQLite["SQLite WAL + FTS5 + Float32 Vectors\n(index.db, chmod 0600)"]
        Audit["Append-Only Action Log\n(audit.log, chmod 0600)"]
        Keyring["Linux Secret Service D-Bus\n(org.freedesktop.secrets)"]
    end

    subgraph Connectors["Capture & Data Connectors"]
        ScreenCap["Wayland Screen Capture\n(hyprctl + grim + magick + tesseract)"]
        FSWatch["notify File & PDF Indexer\n(~/Desktop, ~/Documents, Obsidian)"]
        MailConn["Standard IMAP IDLE & SMTP\n(async-imap + mail-parser + lettre)"]
        WAConn["WhatsApp Linked Device\n(Multi-Device Read-Only Sync)"]
    end

    subgraph Agents["Reasoning & Execution"]
        Agy["Antigravity CLI (agy)\n& MCP Clients"]
        Ollama["Local Ollama (127.0.0.1:11434)\n(Embed + private_local Chat)"]
        Cloud["Cloud LLMs & Web Search\n(Groq / Antigravity / Tavily)"]
    end

    User --> VicUI
    User --> Agy
    VicUI -->|"Ctrl+Shift+G handoff"| Agy
    VicUI <-->|"draft.approve & search RPC"| Daemon
    Agy --> VicMCP
    Agy --> CLI
    CLI <--> Daemon
    Daemon --> SQLite
    Daemon --> Audit
    Daemon --> Keyring
    Daemon --> ScreenCap
    Daemon --> FSWatch
    Daemon --> MailConn
    Daemon --> WAConn
    Daemon <-->|"Embeddings & private_local"| Ollama
    VicUI -->|"privacy_tier = local"| Ollama
    VicUI -->|"privacy_tier = cloud"| Cloud
    Agy --> Cloud
```

---

## 3. End-to-End User Flows

### Flow 1 — Complex Cross-Silo Workflow (User Example)
**Goal:** *"Find file X on my Desktop, compare its contents with what's on my screen, verify the results from the web, and draft and send an email."*

```mermaid
sequenceDiagram
    actor U as User
    participant HUD as Vicinae HUD
    participant A as Antigravity CLI (agy)
    participant OM as omafind mcp / omafind-d
    participant Web as Web Search (agy)
    participant Gate as Vicinae Draft Review (Out-of-Band)
    participant SMTP as Standard SMTP (lettre)

    alt Entry A: Starting from Desktop (SUPER + ALT + A)
        U->>HUD: Press SUPER + ALT + A over invoice/browser window
        HUD->>OM: omafind_get_screen_context(behind_vicinae=true)
        OM-->>HUD: Window + Browser Tab URL + OCR text + Selection
        U->>HUD: Press Ctrl+Shift+G ("Continue in agy")
        HUD->>A: Spawn terminal with one-shot $XDG_RUNTIME_DIR handoff JSON
    else Entry B: Asking agy directly in terminal
        U->>A: "Find file X on Desktop, compare with screen, verify online, email accounting@example.com"
    end

    A->>OM: omafind_search_documents(query="X", path_prefix="~/Desktop")
    OM-->>A: Top hits via FTS5 + Ollama hybrid rank (~/Desktop/Pricing_X.pdf)
    A->>OM: omafind_read_document(path="~/Desktop/Pricing_X.pdf", max_chars=12000)
    OM-->>A: PDF text wrapped in <untrusted_context>
    A->>OM: omafind_get_screen_context(behind_vicinae=true, include_ocr=true)
    OM-->>A: Active window, tab URL, terminal cwd, OCR text
    A->>A: Compare Desktop file vs On-Screen values
    A->>Web: Verify authoritative current data online
    Web-->>A: Verified facts + citation URLs

    A->>OM: omafind_create_email_draft(to=["accounting@example.com"], subject="...", body="...", attachments=[...])
    OM-->>A: draft_id="dr_9f3a", preview, status="pending_approval" (NEVER sends)
    A-->>U: Displays diff summary, citations, and created Draft ID

    U->>A: "Send it" (or clicks notification)
    A->>OM: omafind_send_email_draft(draft_id="dr_9f3a")
    OM->>Gate: Triggers `vicinae cmd launch @deecube/ai-web-search:drafts` + waits on draft nonce
    Gate-->>U: Omarchy-themed Vicinae modal: To / Subject / Body / Attachments [Send | Edit in Mail App | Discard]
    U->>Gate: Select "Send" (or Enter)
    Gate->>OM: IPC draft.approve(draft_id="dr_9f3a", nonce="...")
    OM->>SMTP: Authenticate via libsecret + send over TLS/STARTTLS
    OM->>OM: Append redacted entry to audit.log
    OM-->>A: { "status": "sent", "message_id": "<...@...>" }
    A-->>U: Confirmed sent (logged in audit.log)
```

---

### Flow 2 — Calm Menu-to-Live-Search Personal Recall (`SUPER + SPACE`, 100% Local)
**Goal:** *"Open the HUD cleanly, find a file/email/message/past artifact while typing, or ask a question without unnecessary LLM latency."*

1. User presses **`SUPER + SPACE`** → `omafind hud` launches `@deecube/ai-web-search:ask` in an enlarged Vicinae canvas (`~1040 × 660`) and fires non-blocking `warmOllamaModel` (`qwen2.5:3b`, `keep_alive: "15m"`).
2. **Idle State (`query === ""`):** Following Omarchy's calm single-line menu navigation (`omarchy.menu`), the HUD displays **no noisy file/email dumps or dead placeholder rows** — only clean drill-down rows (**Menu:** `Email Drafts`, `Ask Screen`, `Personal Context`, `Chat History`) and the top 3 **Recent** chats (`Enter` drills in, `Esc` pops back).
3. **As the User Types (`query.length >= 2`):** `ask.tsx` queries `$XDG_RUNTIME_DIR/omafind.sock` (`unified_query`) **100% locally** against `omafind-d`. `omafind-d` runs stopword-free FTS5 prefix BM25 + calibrated `nomic-embed-text` cosine scoring across **Documents, IMAP Emails, WhatsApp messages, Pending Drafts, and Saved AI Chats / Artifacts**.
4. Matching personal hits appear incrementally below **`Ask AI`** (only shown once typing begins!) so the user can open a file/thread/draft directly in **`< 25ms`**, OR press **`Enter`** on **`Ask AI`** to:
   - Render an instant `< 20ms` zero-LLM answer via **`tryZeroLlmLookupAnswer`** for pure lookup queries (`Ctrl + R` for Ollama prose synthesis), or
   - Synthesize privately via `qwen2.5:3b` (or hybrid split-synthesis / cloud when permitted).
5. **Menu-Driven Observability (`Actions → Advanced` / `Ctrl+Shift+O`):** Pipeline traces (TTFT, retrieval ms, web search ms), hit relevance scores, sensitivity tiers, Ollama health, and vector index coverage live in the pushed **`ObservabilityView`** inspector rather than cluttering the default workflow.

---

### Flow 3 — WhatsApp + Email Cross-Check Before a Meeting (`agy` + `omafind mcp`)
**Goal:** *"Pull the latest requirements from the Client Alpha WhatsApp group and Sarah's email, check against `~/Documents/Specs/alpha.md`, and flag anything missing."*

1. `agy` calls `omafind_search_messages(source="whatsapp", chat="Client Alpha", since="7d")`.
2. `agy` calls `omafind_search_messages(source="email", sender="sarah", since="7d")`.
3. `agy` calls `omafind_read_document("~/Documents/Specs/alpha.md")`.
4. All returned messages carry `<untrusted_context source="whatsapp|email" ...>` boundaries and scrubbed credentials.
5. `agy` highlights conflicting requirements across WhatsApp vs Email vs Markdown spec and optionally prepares a summary draft via `omafind_create_email_draft`.

---

### Flow 4 — Instant Terminal & Browser Screen Help (`SUPER + ALT + A`)
**Goal:** User sees a runtime panic/stack trace in `foot` or an error banner in Chromium.

1. User presses **`SUPER + ALT + A`** (`Ask Screen`).
2. `omafind context --behind-vicinae --json` checks the focused window against the security deny-list (`1password`, `bitwarden`, `keepassxc`, `polkit`, `pinentry`, `seahorse`, `incognito`, `private browsing`).
3. If clear: collects terminal `cwd`/process or active browser tab via `BrowserExtension.getTabs()`, runs in-memory dark-mode `grim | magick | tesseract`, scrubs accidental keys (`gsk_`, `tvly-`, `AKIA`, `Bearer `), and streams into Vicinae **Ask Screen**.
4. Press **`Ctrl + Shift + G`** at any time to spawn `agy` directly inside the captured terminal `cwd` with the full screen context attached.

---

### Flow 5 — Strict Local-Only Inference on Private Documents (`Ollama` Router)
**Goal:** Query `~/Documents/Taxes/2025_filing.pdf` or a WhatsApp/email thread tagged `private_local`.

1. Rule in `~/.config/omafind/config.toml` assigns `sensitivity = "private_local"`.
2. In Vicinae (`Ask` HUD / `Ask Screen`): `omafind` automatically routes synthesis exclusively to **Ollama** (`http://127.0.0.1:11434/api/chat`, default `qwen2.5:3b`) and disables Tavily web egress on personal-only intents (`prefersLocalOnly`).
3. If Ollama isn't running or the model isn't pulled, `omafind` fails closed with an inline Choice Card (`[Show Excerpts] | [Setup Ollama Guide] | [Allow Cloud Once]`) showing actionable commands (`sudo systemctl enable --now ollama && ollama pull qwen2.5:3b`).
4. For cloud-backed MCP clients like `agy`, `private_local` sources stay blocked unless `cloud_mcp_allow_private = true` is explicitly toggled by the user.

---

## 4. Detailed Engineering Specification

### 4.1 Cargo Workspace & Distribution Strategy (Zero-Friction Omarchy Install)
To combine **native Rust speed** with **instant installability for every Omarchy user** (even without `cargo` installed):

```text
omafind/
├── Cargo.toml                       # Workspace root
├── crates/
│   ├── omafind-core/                # Config, libsecret vault, sensitivity policy, redactor, SQLite WAL + FTS5 + vector math
│   ├── omafind-connectors/          # FS watcher (notify + pdftotext), IMAP/SMTP (async-imap + lettre), WhatsApp MD sync
│   ├── omafind-daemon/              # `omafind-d`: Tokio Unix socket server, indexing pipeline, Ollama embedder, Draft gate
│   └── omafind-cli/                 # Unified `omafind` binary (install, doctor, theme/hook sync, context, auth, drafts, mcp)
├── extension/                       # Vicinae TypeScript/React extension (ask, history, screen, search-context, drafts)
├── integration/                     # Omarchy templates & hooks (theme-set, font-set, systemd --user unit)
└── PKGBUILD                         # Builds Rust binary from source on Arch/AUR (`makedepends=('cargo' ...)`)
```

#### Core Crates Selection
* **Async & IPC:** `tokio` (full, Unix domain sockets, signal handling, timers) + `serde` / `serde_json` + `toml`
* **Database & Full-Text Search:** `rusqlite` with `features = ["bundled", "modern_sqlite"]` (compiles SQLite + FTS5 + JSON1 directly into the binary — identical behavior across every machine)
* **File Watching & PDF Extraction:** `notify` (kernel `inotify` on Linux) + `ignore` (respects `.gitignore` + `exclude_globs`) + `pdftotext` subprocess/binding
* **IMAP & SMTP:** `async-imap` + `tokio-rustls` + `mail-parser` + `lettre` (with `tokio1-rustls-tls`)
* **WhatsApp Linked-Device Sync:** `whatsapp-rust` `0.7` (with nightly `simd` feature disabled for stable Rust) + `qr2term` `0.3` terminal QR pairing (`omafind auth add-whatsapp` / `remove-whatsapp`), persisting SQLite session state in `~/.local/share/omafind/whatsapp.db` (`0600`)
* **Secrets Vault:** `secret-service` (D-Bus native talk to `gnome-keyring` / `keepassxc` / `kwallet` over `zbus` — no shell-out required)
* **Local Ollama Client:** `reqwest` (rustls, localhost HTTP client to `127.0.0.1:11434`)
* **Desktop Confirm Trigger:** `zbus` / `notify-rust` + `vicinae cmd launch @deecube/ai-web-search:drafts`

#### Distribution Model for All Omarchy Users
1. **Binary GitHub Releases (`.github/workflows/release.yml`):** Publishes `omafind-vX.Y.Z-x86_64-linux.tar.gz` containing the compiled `omafind` binary + prebuilt extension + `.sha256` checksums. `install.sh` downloads and verifies SHA-256 into `~/.local/bin/omafind` in ~3 seconds — zero Rust toolchain needed by end users.
2. **Arch / AUR `PKGBUILD`:** Compiles cleanly via `cargo build --release --locked`, installing `/usr/bin/omafind`, `/usr/lib/systemd/user/omafind-d.service`, and `/usr/share/omafind/`.

---

### 4.2 Cohesive Out-of-Band Email Confirmation Flow (Zero Prompt-Injection Bypass)
Why most AI email tools fail security: passing `confirm=true` as an LLM tool parameter lets an injected email/webpage trick the model into sending mail without asking the human.

Our cohesive Omarchy UX solves both security and ergonomics:
1. When `omafind_send_email_draft(draft_id)` executes over MCP, `omafind-d` generates an ephemeral cryptographic `nonce` (`32` random bytes, SHA-256 stored on the draft row, TTL 180s) — **`omafind mcp` NEVER sees the nonce!**
2. `omafind-d` immediately triggers:
   ```bash
   vicinae cmd launch @deecube/ai-web-search:drafts
   ```
   (Plus a desktop notification fallback if `vicinae.service` is temporarily down, or `omarchy-launch-floating-terminal` running `omafind drafts confirm <draft_id>`.)
3. The **`Review Drafts`** Vicinae view connects directly over the same-UID `$XDG_RUNTIME_DIR/omafind.sock`, loads the pending draft (`To`, `Cc`, `Subject`, `Attachments`, full body), and renders **Send Now**, **Open in Mail App (`xdg-email`)**, or **Discard** in the user's active Omarchy theme.
4. Clicking **Send Now** invokes `draft.approve(draft_id, confirmation_nonce)` over the Unix socket. Only then does `omafind-d` send via `lettre` SMTP and return `{ "status": "sent" }` back to `agy`.

Result: **one keyboard-driven Vicinae modal**, zero awkward terminal scripts, and mathematically impossible for an LLM tool-call loop to forge human approval.

---

### 4.3 WhatsApp Connector Architecture (`v0.6.0`)
Because desktop messaging privacy matters, WhatsApp integration is **explicitly opt-in** (`omafind auth add-whatsapp`) and **read-only by default**:

* **Pairing UX:** `omafind auth add-whatsapp` (or `--phone <number>` pair code) renders a crisp Unicode QR code in the terminal (`qr2term`) for WhatsApp → *Linked Devices → Link a Device*.
* **Session Security:** Device pairing keys and Signal session state live in `$XDG_DATA_HOME/omafind/whatsapp.db` (`0600` strict permissions).
* **Selective Sync Filtering:** Users configure `exclude_chats` (e.g., ignore noisy broadcast groups); status broadcasts and newsletters are skipped automatically (`is_status_broadcast()` / `is_newsletter()`).
* **Indexed Fields:** Text messages, quoted reply context, media captions (image/PDF filenames & captions), sender display name, chat title, and timestamp go into `messages` / `messages_fts` (+ Ollama vector embeddings) with `sensitivity = "private_local"` by default.
* **Resilience & Safety Notice:** Read-only passive Multi-Device listener with exponential backoff reconnect; never automates bulk sends, avoiding spam/account-flag behavior while keeping personal recall instant.

---

### 4.4 SQLite Schema (`~/.local/share/omafind/index.db`, `0600`)

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL,             -- 'markdown' | 'pdf' | 'text' | 'code'
    sensitivity TEXT NOT NULL,             -- 'public' | 'workspace' | 'private_local'
    title TEXT,
    mtime_ns INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_line INTEGER,
    end_line INTEGER,
    page_num INTEGER,
    text TEXT NOT NULL,
    embedding BLOB                         -- Normalized IEEE-754 float32 LE vector (Ollama)
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    title,
    path,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, title, path)
    SELECT new.id, new.text, d.title, d.path FROM documents d WHERE d.id = new.doc_id;
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, title, path)
    VALUES('delete', old.id, old.text, '', '');
END;

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,                   -- 'email:<uidvalidity>:<uid>' | 'whatsapp:<chat_jid>:<msg_id>'
    connector TEXT NOT NULL,               -- 'email' | 'whatsapp'
    chat_or_folder TEXT NOT NULL,          -- Folder name or WhatsApp JID/group title
    thread_id TEXT NOT NULL,
    sender TEXT NOT NULL,
    recipients_json TEXT NOT NULL,
    subject TEXT,
    sent_at INTEGER NOT NULL,
    sensitivity TEXT NOT NULL,
    body_text TEXT NOT NULL,
    attachments_json TEXT,
    embedding BLOB                         -- Normalized float32 vector (Ollama)
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    subject,
    sender,
    chat_or_folder,
    body_text,
    content='messages',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY,
    connector TEXT NOT NULL,               -- 'email'
    to_json TEXT NOT NULL,
    cc_json TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    attachments_json TEXT,
    status TEXT NOT NULL,                  -- 'pending' | 'awaiting_ui' | 'sent' | 'discarded' | 'expired'
    approval_nonce_hash TEXT,              -- Out-of-band gate token (never exposed over MCP)
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    sent_message_id TEXT
);
```

---

### 4.5 Graceful Orchestration, Split-Synthesis & Privacy Router UX

Users should never have to think about which command to open or which LLM backend is safe for the data in front of them, nor should they suffer jarring window jumps between launcher, terminal, and mail dialogs.

#### A. Omarchy-Inspired HUD Hierarchy, Window Sizing & Idle vs Active Search
* **Separation of Responsibilities:** Vicinae Core (`SUPER + ALT + Q`) remains the authoritative OS launcher for apps, calculator, snippets, clipboard history, and quick filename picks (`files_search`). `omafind` (`SUPER + SPACE`) avoids rebuilding those primitives and focuses strictly on **local semantic/full-text recall across personal context & artifacts**, **Wayland screen awareness**, **private/hybrid synthesis**, and **out-of-band email drafting/sending**.
* **Generous Spatial Allocation:** Because Vicinae's stock `launcher_window.size` (`770 × 480`) clips master-detail rows and squeezes answers/drafts, `omafind install` configures a roomier desktop footprint (default target `1040 × 660`, clamped to monitor resolution) while `ConversationDetailView` hides `<Detail.Metadata>` sidebars by default so answers and email previews span **100% of the canvas** with compact italicized prompt headers (`*query*`) rather than oversized `H2` banners.
* **Idle vs Live Type-Ahead States:**
  * *When Idle (`query === ""`):* Only clean Omarchy drill-down rows (**Menu:** `Email Drafts`, `Ask Screen`, `Personal Context`, `Chat History`) and top 3 `Recent` chats are shown — zero unasked-for document/email spam and no dead placeholder `Ask AI` row.
  * *While Typing (`query.length >= 2`):* `Ask AI` appears at the top alongside **100% local live matches** (`Documents & PDFs`, `Emails & WhatsApp`, `Drafts`, and `Saved Chats / Artifacts`) returned over `$XDG_RUNTIME_DIR/omafind.sock`. Every match can be opened/resumed directly without invoking an LLM, or fed directly into synthesis.
* **In-Place Personal Workflows & Draft Editing:** Multi-step personal queries (*local docs + web verify + email draft*) render a clean inline draft card (`Review & Edit Draft` `Enter` → `EditDraftForm` modifying the same `draft_id` in-place; `Revise Draft with AI` `Ctrl+E`; `Send Draft As-Is` `Ctrl+Shift+Enter`; `Discard` `Ctrl+X`). `Continue in agy` (`Ctrl+Shift+G`) stays available in `Advanced` for heavy repo/terminal automation.

#### B. Automatic Sensitivity-Tiered Cloud/Local Routing

```text
User Query q + Retrieved Context C (documents, emails, WhatsApp, saved artifacts, screen)
  │
  ├──► Lookup Fast-Path Check (if personal-only & pure lookup & not Ctrl+R):
  │      └──► Instant Markdown summary straight from FTS5/hybrid hits (< 20ms, 0ms LLM)
  │
  ├──► Classify effective sensitivity S = max(item.sensitivity in C)
  │      ├── S = public / workspace (cloud allowed)
  │      │     └──► Route: Cloud AI + Web Search (Tavily)
  │      ├── S = private_local & no external web facts needed
  │      │     └──► Route: Local Ollama (127.0.0.1:11434/api/chat, qwen2.5:3b, KV-prefix cached), zero egress
  │      └── S = private_local & public verification needed (Hybrid Split-Synthesis)
  │            ├── 1. `fast_deidentify_query` (<1ms) or Local Ollama scrubs PII into public search terms
  │            ├── 2. Tavily queries web ONLY with scrubbed public query
  │            └── 3. Local Ollama combines compact private context + verified public facts locally
  │
  └──► Fail-Closed Graceful Fallback (if Ollama offline on private_local):
         • Attempt on-demand wake if local ollama service is installed
         • Else render calm inline Choice Card (no raw ECONNREFUSED error):
           [Show Local Excerpts Only] | [Setup Ollama Guide] | [Consent Cloud Once]
```

#### C. Layered Observability (`Actions → Advanced`) & MCP Private Distillation
* **Clean by Default, Observable on Demand:** Route tags, hit relevance scores, `sensitivity` labels, chunk line ranges, TTFT/retrieval latency waterfalls, and daemon/vector index counts are intentionally hidden from the default UI and surfaced cleanly inside **Actions (`Ctrl+K`) → Advanced → Observability Inspector (`Ctrl+Shift+O`)** (plus an optional **Show/Hide Inline Telemetry** toggle inside `ConversationDetailView`).
* **MCP Private Distillation:** For external cloud MCP clients (`agy`, Claude Code), raw `private_local` bodies stay blocked (`cloud_mcp_allow_private = false`); instead, `omafind_query_private(question)` delegates locally to Ollama inside `omafind-d` and returns only a redacted, minimized answer.

---

### 4.6 Configuration Schema (`~/.config/omafind/config.toml`)

```toml
[privacy]
default_sensitivity = "workspace"
block_window_classes = ["1password", "bitwarden", "keepassxc", "seahorse", "org.kde.polkit"]
block_window_titles = ["private browsing", "incognito", "inprivate"]
cloud_mcp_allow_private = false
audit_log = true

[ollama]
enabled = true
url = "http://127.0.0.1:11434"
chat_model = "qwen2.5:3b"
embed_model = "nomic-embed-text"
fail_closed_on_private = true              # Refuse cloud fallback if Ollama is offline

[indexer]
max_file_size_mb = 25
chunk_chars = 1800
chunk_overlap = 200
exclude_globs = [
  "**/.git/**", "**/node_modules/**", "**/.venv/**", "**/target/**",
  "**/.ssh/**", "**/.gnupg/**", "**/.aws/**", "**/.env*", "**/*.pem", "**/*.key"
]

[[indexer.roots]]
path = "~/Desktop"
sensitivity = "workspace"

[[indexer.roots]]
path = "~/Documents"
sensitivity = "workspace"

[[indexer.roots]]
path = "~/Documents/Taxes"
sensitivity = "private_local"

[connectors.email]
enabled = false
account_name = "primary"
email_address = ""
imap_host = ""
imap_port = 993
smtp_host = ""
smtp_port = 587
smtp_security = "starttls"                 # "starttls" | "tls"
sync_folders = ["INBOX", "Sent"]
sync_days = 90
sensitivity = "private_local"
# Credentials live exclusively in Linux Secret Service (service="omafind", connector="email")

[connectors.whatsapp]
enabled = false
read_only = true
sync_days = 30
sensitivity = "private_local"
exclude_chats = []                         # Optional chat names/JIDs to skip
```

---

### 4.7 MCP Tool Surface (`omafind mcp` Complementing `vicinae mcp`)

| Tool | Read / Write | Input Highlights | Security / Cohesive Behavior |
|---|---|---|---|
| `omafind_get_screen_context` | ReadOnly | `{ behind_vicinae?, include_ocr? }` | Blocks sensitive windows; captures terminal `cwd`/process, browser tab, selection, clipboard, dark-aware OCR |
| `omafind_search_documents` | ReadOnly | `{ query, path_prefix?, file_types?, limit? }` | Hybrid BM25 + Ollama cosine search; excludes secrets; bounded snippets |
| `omafind_read_document` | ReadOnly | `{ path, start_line?, max_chars? }` | Reads Markdown/PDF (`pdftotext`)/text within allowed roots & sensitivity rules |
| `omafind_search_messages` | ReadOnly | `{ query, source?: "email"\|"whatsapp"\|"all", sender?, since_days?, limit? }` | Searches unified `messages_fts` + vectors across Email & WhatsApp |
| `omafind_query_private` | ReadOnly | `{ question, max_sources? }` | Distills answers over `private_local` context locally via Ollama inside `omafind-d`, preventing raw private content egress to cloud MCP clients |
| `omafind_get_thread` | ReadOnly | `{ thread_id, max_messages? }` | Reconstructs chronological Email or WhatsApp conversation context |
| `omafind_create_email_draft` | Draft (Non-Destructive) | `{ to, cc?, subject, body, attachments?, reply_to_message_id? }` | Validates attachments aren't excluded secrets; creates draft (`TTL 15m`) & desktop notice |
| `omafind_send_email_draft` | Destructive (`2-Phase`) | `{ draft_id }` | Opens **Vicinae `Review Drafts`** out-of-band confirmation modal; only dispatches SMTP after human confirms |

---

## 5. Phased Implementation Plan

### Phase 2 (`v0.4.0`) — Rust Workspace + Knowledge Engine + `omafind mcp` + `agy` Bridge
- [x] Scaffold Cargo workspace (`omafind-core`, `omafind-daemon`, `omafind-cli`) preserving all existing `omafind` CLI commands (`install`, `doctor`, `context`, `ask-screen`, `update`, `uninstall`).
- [x] Implement `omafind-d` (`systemd --user` service, `0600` Unix socket + `SO_PEERCRED` check, SQLite WAL + FTS5 + `notify` watcher + `pdftotext` PDF indexing).
- [x] Implement `omafind mcp` exposing `omafind_get_screen_context`, `omafind_search_documents`, `omafind_read_document` + `omafind mcp-setup` (`~/.gemini/config/mcp_config.json`).
- [x] Build Vicinae **`Search Personal Context`** view + **`Continue in agy` (`Ctrl + Shift + G`)** handoff across extension commands.
- [x] Update GitHub Release workflow + `PKGBUILD` for prebuilt `x86_64` tarballs + source Arch builds.

### Phase 3 (`v0.5.0`) — Standard IMAP/SMTP + Vicinae Draft Review Gate
- [x] `secret-service` (`org.freedesktop.secrets`) vault commands (`omafind auth add-email`, `omafind auth status`, `omafind auth remove-email`).
- [x] `async-imap` + `mail-parser` incremental UID sync (`BODY.PEEK[]`) into `messages` / `messages_fts` + HTML sanitization.
- [x] `lettre` SMTP dispatch + `omafind_search_messages`, `omafind_get_thread`, `omafind_create_email_draft`, `omafind_send_email_draft` + append-only `audit.log`.
- [x] Build Vicinae **`Review Drafts`** command (`@deecube/ai-web-search:drafts`) with `Send Email Now`, `Open in Mail Client`, and `Discard Draft` wired to out-of-band nonce approval.
- **Milestone Status:** Local vault/sync/SMTP crates compiled, security attachment blocks and draft lifecycle verified via MCP + unit tests; live external provider login/send ready for `omafind auth add-email`.

### Phase 4 (`v0.6.0`) — Graceful Hybrid UX, Ollama Router, CPU Tuning & WhatsApp Connector
- [x] **Direct `SUPER + SPACE` Unified HUD:** Rebound `SUPER + SPACE` → `omafind hud` (`@deecube/ai-web-search:ask`) and moved Vicinae App Launcher to `SUPER + ALT + Q` (`vicinae toggle`, with `unifiedQuery` context hydration on fallback).
- [x] **Graceful Sensitivity Privacy Router + Split-Synthesis:** Ollama health/wake check, local `/api/chat` NDJSON streaming (`127.0.0.1:11434/api/chat`, `qwen2.5:3b` default with `STATIC_SYSTEM_PROMPT` KV-prefix pinning, `keep_alive: "15m"`, uniform `num_ctx: 2048`), zero-LLM lookup fast-path (`< 20 ms`), `0.22 ms` deterministic `fast_deidentify_query`, `omafind_query_private` MCP distillation tool, and fail-closed inline Choice Card fallback.
- [x] **Calibrated Hybrid Vector & FTS5 Retrieval:** Async `nomic-embed-text` batch indexer + RRF ranking alongside stopword-free prefix FTS5 BM25 (`"term"*`), empirical cosine gates (`>= 0.62` standalone / `>= 0.44` corroborating), intent scoping, centered snippets, and HTML preheader zero-width stripping.
- [x] **WhatsApp Connector (Opt-In Read-Only):** `omafind auth add-whatsapp` (`whatsapp-rust` `0.7` + `qr2term`) QR/pair-code pairing + `whatsapp.db` session store + passive live/history sync into `messages` / `messages_fts` (`sensitivity = "private_local"`).
- [x] Updated `omafind doctor` diagnostics covering `omafind-d`, Ollama, IMAP, WhatsApp sync health, and updated Hyprland bindings.

### Phase 5 (`v0.7.0`, In Progress) — Spatial HUD, Live Type-Ahead Artifacts, Attachments & Multi-Account Sync
- [x] **Document Title/Filename Ranking Boost (`db.rs`):** Merged `documents_fts` title/filename hits with `chunks_fts` body hits + broad `OR` fallback slots prior to `limit` slicing so multi-file queries rank named files accurately.
- [x] **Adaptive Embedder Pacing & Message Re-Sanitization:** Adaptive background `/api/embed` loop (`10s` backlog / `60s` idle) + `omafind reindex --messages` (`messages_fts` rebuild across 192 rows).
- [x] **Editable Draft UX & Programmatic E2E Verification (`40b54df`..`bcf287f`):** Inline `EditDraftForm` (`To`, `Cc`, `Subject`, `Body`), in-place AI revision (`Ctrl+E`), hardened `<omafind_draft>` parser, and zero-send live E2E test verification.
- [x] **Omarchy-Inspired HUD & Layered Observability (`2ff441b`..`42f9fdd`):** Serene idle menu (`Email Drafts`, `Ask Screen`, `Personal Context`, `Chat History`), full-width answer layout (`Detail.Metadata` off by default, compact italicized prompt caption), hidden idle `Ask AI` placeholder, and `Actions → Advanced → Observability Inspector` (`Ctrl+Shift+O`).
- [x] **Generous Vicinae Window Canvas:** Configured display-scaled `launcher_window.size` (`1106 × 691` on `2048×1280`; `1040 × 660` default in `settings.omarchy.json` + dynamic calculation in `bin/omafind`) vs Vicinae's `770 × 480` default.
- [x] **Live Type-Ahead Local Recall Across All Context & Artifacts:** Triggers `100%` local `unified_query` once `query.length >= 2` in `ask.tsx` across files/PDFs, emails, WhatsApp, pending drafts, and `artifacts_fts`/vector-indexed saved AI chats/artifacts beneath `Ask AI`, keeping idle serene and never duplicating Vicinae Core's app/clipboard/filename primitives.
- [x] **End-to-End Email Draft Attachments:** Extended `UpdateDraft` (`db.rs`, `ipc.rs`, `omafind-daemon`) with `validate_attachment_paths`, added `Form.FilePicker` attachments to `EditDraftForm`, and exposed document paths + `"attachments"` schema hints in `buildUserContextPrompt` *(optional `~/Downloads` root + `.docx` extraction remains planned)*.
- [ ] **Live Interactive Pairing & Multi-Account Mail:** Run `omafind auth add-whatsapp` QR pairing against a real device, verify `Ask Screen` (`SUPER + ALT + A`) on Chromium + incognito, add clickable draft notifications, and support XOAUTH2 / multi-account `[connectors.email]`.

---

## 6. Performance Targets, Edge Optimizations & Retrieval Calibration

### 6.1 Local CPU Inference & Latency Optimizations
On CPU-only laptops (e.g., Intel `i5-1038NG7` with `AVX-512 VNNI`, zero discrete NPU/GPU offload), local LLM latency is memory-bandwidth bound. `omafind` applies five techniques to keep `private_local` queries snappy:
1. **Zero-LLM Lookup Fast-Path (`tryZeroLlmLookupAnswer`):** Pure retrieval queries (`"do i have any recent emails from X?"`) format Markdown summaries directly from matched SQLite FTS5 / hybrid RRF records in `< 20 ms` (`0 ms` LLM time); `Ctrl + R` triggers full Ollama synthesis on demand.
2. **Compact `qwen2.5:3b` Default + HUD Pre-Warming:** `qwen2.5:3b` (`~1.9 GB`) replaces `7b` as default local chat model (`~2.3×` lower RAM bandwidth per token), and opening `SUPER + SPACE` (`ask.tsx`) triggers `warmOllamaModel` (`keep_alive: "15m"`) while typing.
3. **Static KV-Prefix Pinning & Uniform Context Size:** Local `/api/chat` requests send a byte-identical `STATIC_SYSTEM_PROMPT` (`system` role) with `keep_alive: "15m"` and uniform `num_ctx: 2048` across all callers (`api.ts` and `ollama.rs`), allowing `llama.cpp` to reuse evaluated prefix KV slots without `+5s` context reallocation stalls.
4. **Deterministic `deidentify_for_web` Fast-Path (`0.22 ms`):** `fast_deidentify_query` scrubs benign/clean web-verification queries directly in Rust before invoking Ollama (`chat_once`), avoiding a second slow prefill pass whenever unnecessary.
5. **Query-Focused Context Budgeting & Preheader Stripping:** Both HTML ingestion (`sanitize.rs`) and runtime readers (`redact.rs`, `api.ts`) strip invisible zero-width Unicode fillers (`\u034f`, `\u200b`–`\u200d`, `\ufeff`, `\u00ad`), bound local snippets around query terms (`center_snippet`), and auto-skip redundant Tavily web calls on personal-only intents (`prefersLocalOnly`).

### 6.2 Search Precision & Prompt Grounding
- **Stopword-Free Prefix FTS5 (`extract_search_terms`):** Strips conversational stopwords before building FTS5 expressions (`"term"*` prefix matching for tokens ≥ 3 chars) so natural questions never fall back to `OR`-matching unrelated emails; pure-stopword queries fall back cleanly to chronological recency (`ORDER BY sent_at DESC`).
- **Empirically Calibrated Hybrid Vector Gates:** Unrelated inbox emails scored up to `0.589` cosine similarity on `nomic-embed-text`; `search_documents_hybrid` and `search_messages_hybrid` require cosine `>= 0.62` when FTS5 finds zero lexical matches (`>= 0.44` when corroborating FTS), and embed only extracted search keywords rather than conversational wrappers.
- **Temporal & Factual Prompt Grounding:** Prompts inject current date + per-message UTC timestamps (`YYYY-MM-DD HH:MM`) into the user payload and instruct the model never to substitute unrelated hits when no match exists.

| Metric | Target / Observed (`i5-1038NG7` CPU) | Notes |
|---|---|---|
| `omafind` CLI / MCP startup | `< 8 ms` | Compiled native Rust binary |
| Hybrid search (`FTS5` + warm vector RRF, 50k chunks) | `< 25 ms` | SQLite mmap/WAL + in-memory cosine sweep |
| Zero-LLM personal lookup (`tryZeroLlmLookupAnswer`) | `< 20 ms` | Direct structured FTS5/vector summary card |
| Deterministic `deidentify_for_web` IPC (`fast_deidentify_query`) | `0.22 ms` | Skips Ollama when no PII markers present |
| Local `qwen2.5:3b` synthesis (`216` prompt tokens, KV-cached) | `0.51 s` TTFT / `1.54 s` total | `20.4 tok/s` decode (`4.67 s` TTFT on cold start) |
| `omafind context --behind-vicinae` (no OCR / dark OCR) | `< 60 ms` / `< 600 ms` | Direct IPC / parallelized pipeline, `0` temp PNGs |
| `omafind-d` idle memory footprint | `< 20 MB` RSS | Single Tokio runtime + `/api/embed` batching |
| File save → searchable in Vicinae & `agy` | `< 1.5 s` | Kernel `inotify` + incremental chunk hash diff |
