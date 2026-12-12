# `omafind` Technical Architecture & User Workflows

**Status:** Pure-Rust Workspace Deployed (`omafind-core`, `omafind-connectors`, `omafind-daemon`, `omafind-tui`, `omafind-cli`)  
**Baseline:** [README.md](../README.md) · [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md)  
**Target Platform:** Omarchy Linux (Arch + Hyprland + Wayland) with native Ratatui HUD (`omafind-tui`) and MCP clients (`agy`, Claude Code, Codex)

---

## 0. Locked Architectural Decisions

| Area | Decision | Rationale |
|---|---|---|
| **1. Core Runtime & UI** | **100% Pure Rust Workspace** (`omafind-d`, `omafind` CLI/MCP, `omafind-tui`) | Zero Electron, zero Node/npm, zero external launcher dependencies; sub-25ms socket/FTS5 latency; live Omarchy palette theming via `colors.toml` |
| **2. Storage & Encryption** | **AES-256 SQLCipher WAL + FTS5 + Dense Vectors** (`bundled-sqlcipher`) | `index.db` and `whatsapp.db` (`chmod 0600`) encrypted at rest with keys stored in Linux Secret Service (`SecretVault` over `org.freedesktop.secrets`), transparent plaintext-to-SQLCipher migration on startup |
| **3. Email Connector** | **Standard IMAP IDLE + SMTP** (`async-imap` + `mail-parser` + `lettre`) | Incremental UID `BODY.PEEK[]` sync, HTML sanitizer, TLS/STARTTLS dispatch, and out-of-band human confirmation gate |
| **4. WhatsApp & Command Centre** | **`whatsapp-rust` `0.7` + `qr2term` (`read_only = true` default)** | Linked-Device Multi-Device sync into `whatsapp.db`; opt-in confirmed outbound drafts (`read_only = false`) + authenticated `Me (Self)` Workstation Command Centre (`/ask`, `/agy`, `/sh`, `/run`, `/save`, `/p`) |
| **5. Local AI, Vectors & Planning** | **Local Ollama + Optional Zero-PII Cloud Planner + Optional Cloud/Web** | Local `nomic-embed-text` dense embeddings + local synthesis (`fail_closed_on_private = true`); adaptive zero-PII pseudonymized cloud DAG planner (`gemini-4-neon-low`/`high`, fallback `claude-opus-5-5-low`, fallback local Ollama); optional Groq/OpenAI + Tavily for public/scrubbed queries |
| **6. Wayland Screen Context** | **4-Layer Native Hyprland Capture** (`hyprland_toplevel_export_manager_v1`) | Zero-flash offscreen window SHM capture, exact-text extraction (`tmux`, open docs via `/proc`, selection, clipboard), in-process PGM (`P5`) `tesseract` OCR fallback, and `slurp`+`grim` `/screen region` |

---

## 1. Entry Points, Shortcuts & Positioning Alongside `agy`

### Shortcuts & Entry Points

| Entry Point | Command | Purpose |
|---|---|---|
| **`SUPER + SPACE`** | `~/.local/bin/omafind hud --floating` | Primary **Pure-Rust Split-Pane TUI HUD**: serene Landing (`JUMP` + `RECENT`), unified `/` command drawer, live conversational AI, `/search` (`Ctrl+F`), `/history`, `/contacts`, `/images`, `/drafts`, `/protocols`, `/audit`, and `/stats` (`Ctrl+O`) |
| **`SUPER + ALT + A`** | `~/.local/bin/omafind ask-screen --floating` | Captures visible behind-window context via the 4-layer Wayland pipeline and opens **Ask Screen** in `omafind-tui` |
| **Terminal / CLI** | `omafind [tui\|search\|ask\|context\|drafts\|protocol\|audit\|auth\|roots\|eval\|doctor]` | Full headless/CLI access, automation, JSON/TSV scripting, and diagnostics |
| **Agent Bridge** | `omafind mcp` & `/agy` (`Ctrl+G`) | Stdio JSON-RPC 2.0 MCP server (9 tools) + structured session handoff into `agy` |

### Separation of Responsibilities: OS Launcher vs `omafind` vs `agy`

| Capability | System / Vicinae MCP *(Coexisting OS Utilities)* | `agy` CLI *(Autonomous Agent Runtime)* | `omafind` (`omafind-d` + `omafind-tui` + `omafind`) *(Personal Knowledge & Automation)* |
|---|---|---|---|
| **Personal Index & Retrieval** | OS filename search (`files_search`), clipboard history | Ad-hoc repo `rg`/`fd` | **Sub-25ms hybrid FTS5 + dense vector recall** across files, PDFs, OCR images, IMAP emails, WhatsApp, pending drafts, and saved AI chats |
| **Screen & Document Context** | None beyond launcher state | Sees repo files, not Wayland windows behind terminal | **4-layer capture**: offscreen Hyprland buffer, `tmux` scrollback, open local PDFs/files via `/proc`, selection/clipboard, PGM OCR, `/screen region` |
| **Personal Comms & Remote Ops** | None | None | IMAP/SMTP email sync & send, WhatsApp sync & drafts, **WhatsApp `Me (Self)` Command Centre**, **Composable TOML Protocols** |
| **Privacy & Out-of-Band Safety** | Caller-managed | General workspace rules | `Sensitivity` tiers, `PolicyMatcher`, **Zero-PII pseudonymized planner**, `omafind_query_private` distillation, non-forgeable draft & `/ok` gates |

---

## 2. System Architecture & Subsystem Diagrams

### 2.1 Overall Pure-Rust Architecture

```mermaid
flowchart LR
    User["User Entry Points\nSUPER+SPACE TUI / SUPER+ALT+A Screen / CLI"]

    subgraph TUI_CLI["omafind Binary & TUI HUD"]
        TUI["omafind-tui (Ratatui Split-Pane HUD)\nLanding / Chat / Search / History / Contacts / Audit / Protocols"]
        CLI["omafind CLI & Screen Context\n4-Layer Wayland Capture & Handoff"]
        MCP["omafind mcp\n9 Hardened JSON-RPC Tools"]
    end

    subgraph Daemon["omafind-d (Tokio Background Daemon)"]
        IPC["Unix Socket Server\nXDG_RUNTIME_DIR/omafind.sock (0600 + SO_PEERCRED)"]
        Search["Unified Query & EntityIndex\nFTS5 BM25 + RRF Vectors + Contact Graph"]
        PlannerHost["Zero-PII Blind Cloud Planner Host\nWarm agy Session Manager"]
        CC["WhatsApp Command Centre & Gate\nexecutors + protocol_executor + 2-step /ok Gate"]
    end

    subgraph Storage["Encrypted Persistence & Vault"]
        IndexDB["SQLCipher AES-256 index.db (0600)\ndocs, chunks, messages, drafts, history, remote_audit, protocol_runs"]
        WaDB["SQLCipher AES-256 whatsapp.db (0600)\nMulti-Device Signal Session"]
        Vault["SecretVault\nLinux Secret Service (org.freedesktop.secrets)"]
        AuditLog["Append-Only Action Log\naudit.log (0600)"]
    end

    subgraph Connectors["Local Watchers & External Connectors"]
        FS["inotify FS Indexer\npdftotext + tesseract Image OCR"]
        Mail["async-imap IDLE & lettre SMTP\nEncrypted Mail Sync & Dispatch"]
        WA["whatsapp-rust Multi-Device\nLive Chats, Media Tray & Self-Chat Commands"]
    end

    subgraph Models["Inference & Reasoning Backends"]
        Ollama["Local Ollama (127.0.0.1:11434)\nnomic-embed-text + Local Chat"]
        AgyPlanner["agy Cloud Planner (Zero-PII Only)\ngemini-4-neon -> claude-opus-5-5 fallback"]
        CloudWeb["Optional Groq/OpenAI + Tavily\nWorkspace / De-Identified Public Queries"]
    end

    User --> TUI
    User --> CLI
    TUI <-->|"Same-UID IPC"| IPC
    CLI <-->|"Same-UID IPC"| IPC
    MCP <-->|"Same-UID IPC"| IPC
    AgyClient["External agy / MCP Clients"] <-->|"stdio JSON-RPC"| MCP
    TUI -->|"Ctrl+G /agy handoff"| AgyClient

    IPC --> Search
    IPC --> PlannerHost
    IPC --> CC
    Search <--> IndexDB
    CC <--> IndexDB
    CC --> AuditLog
    Daemon --> Vault

    FS --> IndexDB
    Mail <--> IndexDB
    WA <--> IndexDB
    WA <--> WaDB
    WA -->|"Live Me (Self) Envelopes"| CC

    Daemon <-->|"Local Embeddings & Synthesis"| Ollama
    PlannerHost <-->|"Pseudonymized Prompt Only"| AgyPlanner
    TUI -->|"Public / Scrubbed Synthesis"| CloudWeb
    Search -->|"De-Identified Public Terms"| CloudWeb
```

---

### 2.2 Privacy Firewall, Zero-PII Cloud Planning & Split-Synthesis

Privacy is enforced across **five concentric control layers** rather than a single toggle: ingestion exclusion, rest encryption, capture filtering, query pseudonymization/split-synthesis, and non-forgeable execution gates.

```mermaid
flowchart TD
    subgraph L1["1. Ingestion & Filesystem Guardrails (omafind-core/policy.rs)"]
        RawFiles["Local Roots (~/Desktop, ~/Documents, Custom Roots)"] --> HardExcl{"is_hard_excluded_path & exclude_globs\n(.ssh, .gnupg, .aws, .env*, *.pem, *.key, .git)"}
        HardExcl -->|"Blocked"| DropFile["Never Indexed & Never Readable via MCP/Drafts"]
        HardExcl -->|"Allowed"| Extract["Extract Text/PDF/Image OCR\n+ Strip Zero-Width Fillers"]
        Extract --> TierTag["Assign Sensitivity Tier\n(public / workspace / private_local)"]
    end

    subgraph L2["2. At-Rest Encryption & Secret Custody (vault.rs + db/sqlcipher.rs)"]
        Keyring["SecretVault (org.freedesktop.secrets)\nDB Key, IMAP/SMTP Passwords, API Keys"] --> Cipher["SQLCipher AES-256 Page Encryption\nindex.db + whatsapp.db (chmod 0600)"]
        TierTag --> Cipher
        PeerCred["IPC Auth: Unix Socket 0600\n+ SO_PEERCRED UID Match"] --> Cipher
    end

    subgraph L3["3. Screen & Outbound Scrubbing (redact.rs + context.rs)"]
        ScreenReq["Screen Context Request (/screen, MCP)"] --> WinBlock{"is_sensitive_window?\n(1password, bitwarden, keepassxc,\nincognito, private browsing, seahorse)"}
        WinBlock -->|"Sensitive Window Detected"| DenyScreen["Return blocked=true\nSkip wl-paste, Wayland Buffer & OCR"]
        WinBlock -->|"Safe Window"| CleanScreen["4-Layer Capture -> redact_secrets()\nStrips API Keys, Tokens & PEM Blocks"]
    end

    subgraph L4["4. Query Privacy Router & Zero-PII Planner (planner.rs + search.rs)"]
        UserQ["User Query + Retrieved Context C\n(Docs, Mail, WhatsApp, Screen)"] --> FastPath{"Pure Lookup\n(try_zero_llm_lookup)?"}
        FastPath -->|"Yes (sub-25ms)"| LocalCard["Zero-LLM Grounded Summary\nZero Model Egress"]
        FastPath -->|"No"| PlanCheck{"PlannerMode\n(Adaptive / Always / Explicit)?"}

        PlanCheck -->|"LocalOnly / --local"| LocalPlan["Local Ollama Micro-Planner\n(plan_query_local)"]
        PlanCheck -->|"Blind Cloud Plan Allowed"| Mask["pseudonymize_for_cloud_planner()\n[USER_TEXT_N], [EMAIL_N], [PATH_N],\n[PHONE_N], [NUM_N], [PERSON_N], [GROUP_N], [DOC_N]\n+ redact_secrets()"]
        Mask -->|"Zero PII Leaves Device"| AgyCloud["agy Cloud Planner (gemini-4-neon)\nQuota Fallback: claude-opus-5-5-low\nTimeout Fallback: Local Ollama"]
        AgyCloud --> Rehydrate["Local rehydrate_plan()\nRestores Exact IDs/Entities Locally"]

        Rehydrate --> TierRouter{"max(sensitivity in C)\nor --local Flag?"}
        LocalPlan --> TierRouter

        TierRouter -->|"private_local (No Web Needed)"| LocalSynth{"Ollama Reachable?"}
        LocalSynth -->|"Yes"| OllamaRun["100% Local Ollama Synthesis\n(keep_alive=15m, thinking=false default)"]
        LocalSynth -->|"No & fail_closed_on_private=true"| FailClosed["Fail-Closed Choice Card\n[Local Excerpts | Setup Ollama | Consent Cloud Once]"]

        TierRouter -->|"private_local + Public Web Needed\n(Hybrid Split-Synthesis)"| ScrubWeb["handle_deidentify_for_web()\nEntityIndex PII Token Removal"]
        ScrubWeb -->|"Scrubbed Public Terms Only"| Tavily["Tavily Public Web Search -> [W#]"]
        Tavily --> HybridLocal["Local Ollama Combines\nPrivate [D#]/[M#] + Public [W#]"]

        TierRouter -->|"public / workspace"| CloudSynth["Groq/OpenAI + Tavily\n(Requires User Config)"]
    end

    subgraph L5["5. External MCP & Action Confirmation Boundaries"]
        McpClient["Cloud MCP Client (agy / Claude Code)"] -->|"omafind_query_private"| McpDistill["On-Device Ollama Distillation\nBlocks Raw private_local Body Egress"]
        McpClient -->|"omafind_search_* / get_screen_context"| UntrustedWrap["wrap_untrusted() Delimiters\n+ redact_secrets()"]
        McpClient -->|"omafind_send_email_draft"| NonceGate["32-Byte Out-of-Band Approval Nonce\nMCP Never Sees Nonce; Human Confirms in UI/CLI"]
    end
```

---

### 2.3 WhatsApp Workstation Command Centre & Composable Protocols

When WhatsApp is paired (`omafind auth add-whatsapp`) and explicitly opted into interactive mode (`[connectors.whatsapp] read_only = false` and `[remote] enabled = true`), the `Me (Self)` chat acts as an authenticated, fail-closed mobile command centre monitored live in `/audit`.

```mermaid
flowchart LR
    WAUser["Phone: WhatsApp Me (Self) Chat\nText Commands, Quoted Replies, File/Image Drops"] -->|"whatsapp-rust Live Sync"| Guard["Origin & Replay Guard\n1. is_from_me and self_chat and Live batch\n2. Not DAEMON_REPLY_PREFIX and not in sent_ids\n3. Freshness: within max_command_age_secs and after boot_time\n4. Idempotent: seen_ids ring + SQLCipher kv_state"]

    Guard -->|"Media Attachment Present"| Tray["Stage in WA Media Tray\n(WA_MEDIA_TRAY_KV_KEY)\nAttach Note Caption if Included"]
    Guard -->|"Text / Command Envelope"| Parse["parser.rs + Reply Session Resolver\n1. Explicit Slash Command\n2. Quoted Swipe-Reply Lookup:\n   wa_reply_ask: | wa_reply_agy: | wa_reply_proto_draft:"]

    Parse -->|"Read-Only Immediate Lane"| RO["/ask, /status, /help, /jobs, /drafts,\n/ask sessions, /agy sessions, /p list,\n/agy --plan, confirm=false /run"]
    RO -->|"ask_supervisor: ConversationMemory\n+ Local Ollama / Planner"| ReplyPipe

    Parse -->|"Media Save Lane"| SaveEx["/save [dest]\nsave_executor.rs: Path Traversal Block,\nStrict Root Check and Auto-Dedupe"] --> ReplyPipe

    Parse -->|"Mutating Gated Lane"| Gate["2-Step CommandGate (gate.rs)\nMint 6-Char Code (Unambiguous Alphabet)\nPersist Challenge (confirm_ttl_secs=300s)\nEmit notify-send Desktop Alert"]
    Gate -->|"Phone Replies /ok CODE"| ExecMut["Execute Gated Action:\n- /sh cmd (Bounded Timeout)\n- /agy task (--sandbox, per-repo workspace_lock)\n- /run action (Direct execve, No sh -c)\n- Draft Send (SMTP Email / WhatsApp)"]
    Gate -->|"Phone Replies /cancel or TTL Expires"| CancelMut["Invalidate Challenge and Mark Audit Cancelled"]

    Parse -->|"Composable Protocol Lane"| Proto["/p name [note]\nprotocol_executor.rs (Max Depth 4)\nDeterministic Routing, Recipients and Attachments"]
    Proto -->|"ProtocolOp DAG"| ProtoOps["save_media -> get_latest_thread / search_*\n-> template / llm_draft (Local Ollama Only)\n-> create_email_draft / create_whatsapp_draft"]
    ProtoOps -->|"approve_draft Step"| ProtoPause["Persist Paused Run in SQLCipher protocol_runs\nSend Preview Card + /ok CODE to Phone"]
    ProtoPause -->|"Swipe-Reply Text to Card"| Revise["protocol_executor: Local Ollama Revises\nONLY subject/body (to: and attachments: Immutable)"]
    Revise --> ProtoPause
    ProtoPause -->|"/ok CODE"| Dispatch["Dispatch SMTP / WhatsApp and Resume Remaining DAG Steps"]

    ExecMut --> ReplyPipe["Outbound Sanitizer & Formatter\nredact_secrets() -> markdown_to_whatsapp()\nTag DAEMON_REPLY_PREFIX & Track sent_ids"]
    Dispatch --> ReplyPipe
    CancelMut --> ReplyPipe

    ReplyPipe -->|"WhatsApp Reply + Quoted Reply Key KV"| WAUser
    Guard -.->|"Live Lifecycle Updates"| AuditStore["SQLCipher remote_audit + audit.log (0600)\nViewed Live in TUI /audit & CLI omafind audit"]
    Gate -.-> AuditStore
    ExecMut -.-> AuditStore
    Proto -.-> AuditStore
```

#### WhatsApp Draft-to-Send & Protocol Approval Sequence

```mermaid
sequenceDiagram
    participant Phone as User Phone (WhatsApp Me)
    participant Daemon as omafind-d Command Centre
    participant Vault as SQLCipher & Local Ollama
    participant Gate as CommandGate + Desktop Alert
    participant Out as SMTP / WhatsApp Outbound

    Phone->>Daemon: Drop 2 PDFs + caption, then "/p sunshine"
    Daemon->>Vault: Load ~/.config/omafind/protocols/sunshine.toml
    Daemon->>Vault: save_media -> deterministic ~/Documents/KIRAN/YYYY-MM-DD/
    Daemon->>Vault: search_messages / llm_draft (local Ollama only; to & attachments locked)
    Daemon->>Vault: Insert Email Draft + Save Paused Run in protocol_runs
    Daemon->>Gate: Issue 6-char /ok CODE + send desktop notify-send
    Daemon-->>Phone: Send formatted review card (To, Attachments, Draft Body) + "Reply /ok 9K2P"
    opt Optional Swipe-Reply Revision
        Phone->>Daemon: Swipe-reply card: "make tone slightly warmer"
        Daemon->>Vault: Re-draft ONLY subject & body locally (to & attachments immutable)
        Daemon-->>Phone: Send updated review card + same /ok gate
    end
    Phone->>Daemon: Reply "/ok 9K2P"
    Daemon->>Gate: Verify code + TTL + origin
    Daemon->>Out: Dispatch draft via lettre SMTP (or WA)
    Daemon->>Vault: Mark protocol_runs completed + log remote_audit & audit.log
    Daemon-->>Phone: "Sent draft_... (2 attachments) & finished protocol sunshine"
```

---

## 3. End-to-End User Workflows

### Flow 1 — Cross-Silo Desktop + Screen + Web Verification + Draft & Send Email
*Goal: "Compare file X on my Desktop with what's on my screen, verify details online, and draft and send an email."*

```mermaid
sequenceDiagram
    participant User
    participant TUI as omafind-tui (HUD)
    participant Cap as 4-Layer Screen Capture
    participant Daemon as omafind-d
    participant Planner as Blind Cloud Planner (Zero-PII)
    participant Ollama as Local Ollama
    participant SMTP as lettre SMTP

    User->>TUI: Press SUPER+ALT+A (or type /screen then ask)
    TUI->>Cap: Capture window behind omafind (Wayland SHM / exact doc / OCR)
    Cap-->>TUI: ScreenContextPayload (blocked=false, redact_secrets applied)
    User->>TUI: Submit cross-silo query with optional /plan
    TUI->>Daemon: UnifiedQuery + pseudonymized blind plan request
    Daemon->>Planner: Send ONLY [DOC_1], [PERSON_1], [USER_TEXT_1] tokens
    Planner-->>Daemon: Rehydrated DAG plan steps (visualized live in TUI)
    Daemon->>Daemon: Hybrid FTS5 + dense vector recall ([D1], [M1])
    Daemon->>Daemon: handle_deidentify_for_web() -> scrubbed Tavily query -> [W1]
    Daemon-->>TUI: Context + Web Results
    TUI->>Ollama: Local synthesis (zero raw PII leaves machine) -> response + draft XML payload
    TUI->>User: Render answer, numbered sources, and inline Draft Card
    User->>TUI: Review / edit in $EDITOR (Ctrl+E) -> Send Now
    TUI->>Daemon: draft.approve(draft_id, confirmation_nonce)
    Daemon->>SMTP: Dispatch email + write audit.log
```

### Flow 2 — Serene Landing to Instant Local Recall (`SUPER + SPACE`)
1. `SUPER + SPACE` opens `omafind-tui` directly in the user's active Omarchy palette (`colors.toml`), showing the **Landing** view (`JUMP` quick-routes + clickable `RECENT` chats from AES-256 SQLCipher `index.db`).
2. Pressing `/` opens the unified command drawer (`/search`, `/history`, `/contacts`, `/drafts`, `/images`, `/protocols`, `/audit`, `/screen`, `/stats`, `/agy`, `/plan`, `/deep`).
3. Pressing `Ctrl+F` (or `/search`) opens full split-pane recall across **`All | Docs | Images | Mail | WA | Drafts`** in `<25 ms` without waking any LLM.
4. Navigating back from `/history`, `/contacts`, `/drafts`, `/audit`, or `/protocols` uses `Esc` cleanly; inside an active conversation, `/clear` (or `Ctrl+L`) returns to Landing while keeping the chat persisted in `/history`.

### Flow 3 — `agy` Agent Cross-Silo Check (`omafind mcp`)
1. Inside `agy`, the user asks: *"Check my latest WhatsApp and email threads with Alex, inspect the PDF in ~/Documents, and stage a reply."*
2. `agy` invokes `omafind_search_messages`, `omafind_search_documents`, `omafind_read_document`, and `omafind_get_thread` over `omafind mcp`. Raw `private_local` content is blocked if `cloud_mcp_allow_private = false`; `agy` uses `omafind_query_private` so `omafind-d` distills an answer locally via Ollama instead of leaking private text.
3. `agy` calls `omafind_create_email_draft` (or `omafind_create_whatsapp_draft`) and `omafind_send_email_draft(draft_id)`. `omafind-d` generates an out-of-band confirmation gate and launches human review before SMTP/WhatsApp dispatch is possible.

### Flow 4 — Instant Zero-Flash Screen & Region Help (`SUPER + ALT + A` & `/screen`)
1. **Layer 1 (`wayland_capture.rs`):** Connects directly to `hyprland_toplevel_export_manager_v1` to copy the behind-window texture into an anonymous `memfd` SHM buffer with zero flicker and zero window movement.
2. **Layer 2 (`context.rs`):** Extracts exact text before falling back to OCR: primary selection (`wl-paste -p`), `tmux` pane scrollback, open local files/PDFs discovered via `/proc/<pid>/{fd,cmdline}` (checked against `PolicyMatcher`), and clipboard (`wl-paste`).
3. **Layer 3 (`context.rs` / `wayland_capture.rs`):** Converts dark/light SHM buffers in-process to auto-inverted PGM (`P5`) and runs tuned `tesseract` OCR in memory (no temp PNGs).
4. **Layer 4 (`/screen region`):** Runs `slurp` + `grim` for targeted region OCR on dense dashboards or browsers.

### Flow 5 — Strict `private_local` Isolation & Fail-Closed Routing
1. Folders marked `private_local` (e.g., `~/Documents/Taxes`), synced IMAP mail, and WhatsApp chats default to `Sensitivity::PrivateLocal`.
2. Pure retrieval lookups (`try_zero_llm_lookup`) resolve directly in `<25 ms` with zero LLM execution.
3. Analytical local queries run locally on Ollama (`127.0.0.1:11434`, `thinking = false` default, static KV-prefix pinning). If Ollama is unreachable while `fail_closed_on_private = true`, `omafind` refuses silent cloud fallback and surfaces explicit local/consent actions.
4. When cloud web verification is required alongside private context (`HybridSplit`), `handle_deidentify_for_web` strips personal PII tokens before querying Tavily, and local Ollama merges `[D#]`/`[M#]` with `[W#]` locally.

### Flow 6 — WhatsApp `Me (Self)` Command Centre & `/audit` Monitor
1. From mobile WhatsApp (`Me (Self)`), send `/ask <question>` (with persistent `ConversationMemory` + swipe-reply thread isolation), `/agy <task>` (sandboxed headless `agy` with workspace locks and `-c` session continuation), `/sh <cmd>`, or `/run <name>`.
2. Mutating actions issue a 6-character `/ok <CODE>` confirmation challenge (`confirm_ttl_secs = 300s`) and trigger a local desktop notification; read-only queries execute immediately.
3. On the workstation, `/audit` in `omafind-tui` or `omafind audit -f` displays every trigger, parsed verb, challenge code, execution trace, duration, and outbound WhatsApp reply in real time.

### Flow 7 — Composable TOML Protocols (`/protocols` & `/p`)
1. Protocols are declarative DAG recipes stored in `~/.config/omafind/protocols/<name>.toml`, inspectable and editable in `$EDITOR` directly from `/protocols` or `/p edit <name>` with live TOML validation on save.
2. Example end-to-end flow: drop receipts/PDFs into WhatsApp `Me (Self)` -> run `/p sunshine` -> `save_media` writes files deterministically to `~/Documents/KIRAN/<YYYY-MM-DD>/` -> `llm_draft` composes email body locally on Ollama -> `create_email_draft` attaches saved files to the locked recipient -> `approve_draft` pauses durably in SQLCipher `protocol_runs` and sends a phone review card -> swipe-reply to tweak phrasing (without changing recipient/attachments) -> reply `/ok <CODE>` to send via SMTP and complete the protocol.

---

## 4. Core Technical Modules, Configuration & Schemas

### 4.1 Cargo Workspace Layout

```text
omafind/
├── Cargo.toml                           # Pure-Rust workspace + opt-level profiles (release & dist)
├── bin/omafind                          # Thin CLI wrapper & install/update/doctor/Hyprland manager
├── crates/
│   ├── omafind-core/                    # SQLCipher index & history, EntityIndex, contact graph, privacy policy, redact, planner, protocols, vault, Ollama/AI clients
│   ├── omafind-connectors/              # async-imap IDLE + mail-parser + lettre SMTP, whatsapp-rust MD sync + media tray
│   ├── omafind-daemon/                  # omafind-d: Tokio socket IPC, notify/OCR/pdftotext indexer, embedder, blind agy_planner, WhatsApp command_centre
│   ├── omafind-tui/                     # Native Ratatui split-pane HUD (Landing, Chat, Search, History, Contacts, Audit, Protocols, Sixel/halfblock image preview)
│   └── omafind-cli/                     # omafind CLI, 4-layer Wayland capture, 9-tool stdio MCP server, agy handoff
├── integration/systemd/                 # systemd --user unit (omafind-d.service)
├── docs/                                # Architecture, threat model & roadmap documentation
└── PKGBUILD                             # Source-built Arch Linux recipe
```

### 4.2 Out-of-Band Confirmation Gate (Email, WhatsApp & Remote Actions)

Passing `confirm = true` as an LLM tool parameter lets prompt injection inside untrusted documents or emails forge outbound actions. `omafind` enforces cryptographic out-of-band confirmation everywhere:

* **MCP Email & WhatsApp Drafts (`omafind_send_email_draft`):** `omafind-d` generates an ephemeral 32-byte random nonce (SHA-256 `approval_nonce_hash` stored on the `drafts` row in `index.db`). `omafind mcp` never receives this nonce. Only a separate same-UID confirmation call from the desktop `/drafts` HUD, `omafind drafts confirm`, or an explicit WhatsApp `/ok <CODE>` challenge completes `lettre` SMTP or `whatsapp-rust` dispatch.
* **WhatsApp Command Centre (`/sh`, `/agy`, `confirm = true` `/run`, draft sends):** `CommandGate` mints a single-use 6-character code (`ABCDEFGHJKLMNPQRSTUVWXYZ23456789` omitting `0/O/1/I`), binds it to `PendingAction` + `origin_msg_id` + `expires_at`, emits a desktop `notify-send` alert, and requires the user to send `/ok <CODE>` before execution.

### 4.3 Configuration Schema (`~/.config/omafind/config.toml`)

```toml
[privacy]
default_sensitivity = "workspace"
cloud_mcp_allow_private = false
audit_log = true

[ollama]
enabled = true
url = "http://127.0.0.1:11434"
chat_model = "qwen2.5:3b"                  # Override locally (e.g. "qwen3.5:2b")
embed_model = "nomic-embed-text"
fail_closed_on_private = true
thinking = false                           # Keeps local CPU synthesis low-latency

[ai]
provider = "groq"                          # "groq" | "openai" | "ollama"
base_url = "https://api.groq.com/openai/v1"
model = "llama-3.3-70b-versatile"
web_search_max_results = 5

[planner]
mode = "adaptive"                          # "adaptive" | "always" | "explicit" | "local_only" | "off"
fast_model = "gemini-4-neon-low"
model = "gemini-4-neon-high"
fallback_model = "claude-opus-5-5-low"     # Used automatically during primary quota cooldown
quota_cooldown_secs = 900
timeout_secs = 45
max_turns_per_session = 16
idle_ttl_secs = 600

[indexer]
max_file_size_mb = 25
chunk_chars = 1800
chunk_overlap = 200
exclude_globs = [
  "**/.git/**", "**/.obsidian/**", "**/node_modules/**", "**/.venv/**", "**/target/**",
  "**/.ssh/**", "**/.gnupg/**", "**/.aws/**", "**/.env*", "**/*.pem", "**/*.key"
]

[[indexer.roots]]
path = "~/Desktop"
sensitivity = "workspace"

[[indexer.roots]]
path = "~/Documents"
sensitivity = "workspace"

[connectors.email]
enabled = false
account_name = "primary"
imap_port = 993
smtp_port = 587
smtp_security = "starttls"                 # "starttls" | "tls"
sync_folders = ["INBOX", "Archive", "Sent"]
sync_archived = true
sync_days = 0
sync_interval_secs = 120
sensitivity = "private_local"
allow_send = true

[connectors.whatsapp]
enabled = false
read_only = true                           # Set false to enable confirmed WA drafts & Command Centre
sync_days = 0
sensitivity = "private_local"
exclude_chats = []

[contacts.aliases]
# example = ["Full Name", "handle"]

[remote]
enabled = true
enable_agy = true
agy_sandbox = true
agy_skip_permissions = false
agy_model = ""
enable_shell = true
confirm_ttl_secs = 300
max_command_age_secs = 120
default_timeout_secs = 300
default_cwd = "~"
notify_desktop = true
# [[remote.actions]] blocks define custom /run <name> shortcuts executed directly via execve
```

### 4.4 MCP Tool Surface (`omafind mcp`)

| Tool | Read / Write | Input Highlights | Security / Cohesive Behavior |
|---|---|---|---|
| `omafind_get_screen_context` | ReadOnly | `{ behind?, include_ocr? }` | Blocks password managers & private windows; runs 4-layer capture + `redact_secrets` + `<untrusted_context>` wrapping |
| `omafind_search_documents` | ReadOnly | `{ query, path_prefix?, file_types?, limit? }` | Hybrid BM25 + dense vector search across Markdown/PDF/text/code; enforces exclusions & `<untrusted_context>` |
| `omafind_read_document` | ReadOnly | `{ path, start_line?, max_chars? }` | Reads bounded text or `pdftotext` slice within allowed roots & sensitivity rules |
| `omafind_search_messages` | ReadOnly | `{ query, source?, sender?, since_days?, limit? }` | Hybrid search across synced IMAP Email & WhatsApp with redacted snippets |
| `omafind_query_private` | ReadOnly | `{ question, max_sources? }` | Distills answers over `private_local` context locally via Ollama inside `omafind-d`, blocking raw private egress |
| `omafind_get_thread` | ReadOnly | `{ thread_id, max_messages? }` | Reconstructs chronological Email or WhatsApp thread history |
| `omafind_create_email_draft` | Draft (Non-Destructive) | `{ to, cc?, subject, body, attachments?, reply_to_message_id? }` | Validates attachments via `validate_attachment_paths`; returns `draft_id` (`TTL 15m`) |
| `omafind_create_whatsapp_draft` | Draft (Non-Destructive) | `{ jid, chat_name?, body, reply_to_message_id? }` | Requires `[connectors.whatsapp] read_only = false`; stages un-sent draft for human review |
| `omafind_send_email_draft` | Destructive (`2-Phase`) | `{ draft_id }` | Initiates confirmation gate for Email or WhatsApp `draft_id`; dispatches only after out-of-band human approval |

### 4.5 SQLCipher Schema Highlights (`~/.local/share/omafind/index.db`, `0600`)

Core encrypted tables include `documents`, `chunks` (+ `chunks_fts`, `documents_fts`), `messages` (+ `messages_fts`), `drafts` (supporting both `email` and `whatsapp` connectors + `approval_nonce_hash`), `artifacts` (+ `artifacts_fts` & saved chat histories with working memory), `remote_audit` (WhatsApp Command Centre triggers, gate codes, traces, and responses), `remote_agy_sessions`, `protocol_runs` (resumable protocol DAG state), and `kv_state` (replay-prevention ledger, media tray, and swipe-reply thread pointers).

---

## 5. Implementation Status & Remaining Roadmap

See [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) for the complete milestone checklist:
* **Shipped:** Native Pure-Rust TUI HUD + Omarchy live palette (`omafind-tui`), AES-256 SQLCipher encryption (`index.db` + `whatsapp.db`), 4-layer zero-flash Wayland screen capture, IMAP/SMTP email sync + attachments + out-of-band gate, WhatsApp two-way sync + Workstation Command Centre + `/audit`, Composable TOML Protocols + `$EDITOR` editing (`/protocols`), Image OCR indexing & TUI preview (`/images`), `EntityIndex` + unified cross-channel contact graph (`/contacts`), and Zero-PII Blind Cloud DAG Planner (`gemini-4-neon` + `claude-opus-5-5-low` fallback).
* **Open Tracked Gaps:** Optional `.docx` text extraction in `extract.rs` (+ optional `~/Downloads` root), structured active browser tab URL/DOM capture (lost when the deprecated Vicinae browser extension was removed), and multi-account / XOAUTH2 support in `[connectors.email]`.

---

## 6. Performance Targets & Retrieval Calibration

* **Zero-LLM Fast-Path (`try_zero_llm_lookup`):** Pure personal lookups return grounded Markdown answers directly from SQLite FTS5 + dense vectors in `<25 ms` with `0 ms` LLM inference.
* **Local CPU Inference Efficiency:** `OllamaConfig.thinking` defaults to `false`, requests reuse a byte-identical `STATIC_SYSTEM_PROMPT` (`keep_alive: "15m"`), HTML preheaders strip invisible zero-width fillers (`\u034f`, `\u200b`–`\u200d`, `\ufeff`, `\u00ad`), and fast deterministic web-query de-identification (`handle_deidentify_for_web`) avoids redundant local LLM prefill passes.
* **Release Build Speed:** Workspace `[profile.release]` uses `opt-level = 1` + `codegen-units = 256` for I/O-bound crates while compiling `libsqlite3-sys`, `ring`, and `omafind-core` at `opt-level = 2` (with `[profile.dist]` reserved for packaged release tarballs).
