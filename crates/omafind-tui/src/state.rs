//! Pure TUI state model supporting conversational Claude Code / `agy`-style Chat mode
//! plus a toggleable live Search & Drafts split-pane drawer.

use crate::clipboard::{extract_last_code_block, extract_selected_text, ScreenSnapshot};
use crate::img_render::{default_headless_picker, ComposedGallery, LoadedImage};
use crate::theme::ThemePalette;
use omafind_core::agent::{ConversationMemory, PlanSnapshot};
pub use omafind_core::agent::{PersistedChatThread, PersistedChatTurn, ToolStep};
use omafind_core::ai::WebSource;
use omafind_core::db::{
    ArtifactHit, BriefItem, ContactSummary, DailyBrief, DocumentHit, DraftRecord, IndexStats,
    MemoryFactRecord, MessageHit, MessageRecord, RemoteAuditRecord,
};
use omafind_core::desktop_aci::{DesktopStateSnapshot, DesktopWindow};
use omafind_core::ipc::PendingApprovalEntry;
use omafind_core::ollama::OllamaHealth;
use omafind_core::protocols::{ProtocolRunRecord, ProtocolSpec};
use ratatui::layout::Rect;
use ratatui::style::Color;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, Default)]
pub struct LayoutRegions {
    pub full_screen: Rect,
    pub transcript: Rect,
    pub recall_list: Rect,
    pub recall_preview: Rect,
    pub search_list: Rect,
    pub search_preview: Rect,
    pub prompt: Rect,
    pub modal: Rect,
}

impl LayoutRegions {
    pub fn contains(rect: Rect, col: u16, row: u16) -> bool {
        rect.width > 0
            && rect.height > 0
            && col >= rect.x
            && col < rect.x.saturating_add(rect.width)
            && row >= rect.y
            && row < rect.y.saturating_add(rect.height)
    }

    /// Returns the tightest active split-pane rect enclosing `(col, row)` so mouse drag selection
    /// inside a split pane never bleeds across the divider into the sibling pane.
    pub fn pane_for_point(&self, col: u16, row: u16, modal_open: bool) -> Rect {
        if modal_open && Self::contains(self.modal, col, row) {
            return self.modal;
        }
        for pane in [
            self.recall_preview,
            self.recall_list,
            self.search_preview,
            self.search_list,
            self.transcript,
            self.prompt,
        ] {
            if Self::contains(pane, col, row) {
                return pane;
            }
        }
        self.full_screen
    }
}

/// Active mouse drag or double-click text selection constrained to a single pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSelection {
    pub anchor: (u16, u16),
    pub cursor: (u16, u16),
    pub bounds: Rect,
    pub dragging: bool,
    pub has_span: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TuiLaunchOptions {
    pub initial_query: Option<String>,
    pub screen_context_text: Option<String>,
    pub screen_window_label: Option<String>,
    pub initial_scope: ScopeTab,
    pub focus_draft_id: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UiMode {
    #[default]
    Chat,
    Search,
    History,
    Audit,
    Contacts,
    Protocols,
    Memory,
    Desktop,
    Brief,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LandingJumpAction {
    Digest,
    MailAwaitReply,
    MailReceipts,
    Drafts,
    QuickCopy(usize),
    QuickOpen(usize),
}

pub const CONTACTS_FILTER_TABS: &[&str] = &["All", "People", "Mail", "WA", "Both"];

pub const AUDIT_STATUS_FILTERS: &[Option<&str>] = &[
    None,
    Some("running"),
    Some("awaiting_confirm"),
    Some("completed"),
    Some("failed"),
    Some("cancelled"),
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScopeTab {
    #[default]
    All,
    Apps,
    Docs,
    Images,
    Mail,
    WhatsApp,
    Drafts,
}

impl ScopeTab {
    pub const ALL: [ScopeTab; 7] = [
        Self::All,
        Self::Apps,
        Self::Docs,
        Self::Images,
        Self::Mail,
        Self::WhatsApp,
        Self::Drafts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Apps => "Apps",
            Self::Docs => "Docs",
            Self::Images => "Images",
            Self::Mail => "Mail",
            Self::WhatsApp => "WA",
            Self::Drafts => "Drafts",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::All => Self::Apps,
            Self::Apps => Self::Docs,
            Self::Docs => Self::Images,
            Self::Images => Self::Mail,
            Self::Mail => Self::WhatsApp,
            Self::WhatsApp => Self::Drafts,
            Self::Drafts => Self::All,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::All => Self::Drafts,
            Self::Apps => Self::All,
            Self::Docs => Self::Apps,
            Self::Images => Self::Docs,
            Self::Mail => Self::Images,
            Self::WhatsApp => Self::Mail,
            Self::Drafts => Self::WhatsApp,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MailFilterTab {
    #[default]
    All,
    Core,
    AwaitReply,
    Receipts,
    Updates,
    Newsletter,
    Promo,
}

impl MailFilterTab {
    pub const ALL: [MailFilterTab; 7] = [
        Self::All,
        Self::Core,
        Self::AwaitReply,
        Self::Receipts,
        Self::Updates,
        Self::Newsletter,
        Self::Promo,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Core => "Core",
            Self::AwaitReply => "Await Reply",
            Self::Receipts => "Receipts",
            Self::Updates => "Updates",
            Self::Newsletter => "News",
            Self::Promo => "Promo",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Core => "Core",
            Self::AwaitReply => "Reply",
            Self::Receipts => "Rcpt",
            Self::Updates => "Updates",
            Self::Newsletter => "News",
            Self::Promo => "Promo",
        }
    }

    pub fn db_category(self) -> Option<&'static str> {
        match self {
            Self::Core => Some("personal"),
            Self::Receipts => Some("receipt"),
            Self::Updates => Some("automated"),
            Self::Newsletter => Some("newsletter"),
            Self::Promo => Some("promo"),
            Self::All | Self::AwaitReply => None,
        }
    }

    pub fn from_arg(arg: &str) -> Option<(Self, String)> {
        let mut parts = arg.splitn(2, char::is_whitespace);
        let first = parts.next()?.trim().to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim().to_string();
        let tab = match first.as_str() {
            "core" | "personal" | "human" => Self::Core,
            "reply" | "await" | "await-reply" | "awaiting" | "pending" => Self::AwaitReply,
            "receipt" | "receipts" | "invoice" | "invoices" | "bills" => Self::Receipts,
            "update" | "updates" | "auto" | "automated" | "alerts" | "otp" => Self::Updates,
            "news" | "newsletter" | "newsletters" => Self::Newsletter,
            "promo" | "promos" | "spam" => Self::Promo,
            _ => return None,
        };
        Some((tab, rest))
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|t| *t == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|t| *t == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Debug, Clone)]
pub enum ResultItem {
    AskAi { query: String },
    App(omafind_core::apps::AppMatch),
    Draft(PendingApprovalEntry),
    Document(DocumentHit),
    Message(MessageHit),
    Artifact(ArtifactHit),
}

impl ResultItem {
    /// Preview cache key (includes `start_line` for documents so line-targeted hits reload cleanly,
    /// and `thread_id` for messages since the inspector renders the whole thread).
    pub fn key(&self) -> String {
        match self {
            Self::AskAi { query } => format!("ask:{query}"),
            Self::App(m) => format!("app:{}", m.app.id),
            Self::Draft(e) => format!("draft:{}", e.draft.draft_id),
            Self::Document(d) => format!("doc:{}:{}", d.path, d.start_line),
            Self::Message(m) => format!("msg:{}", m.thread_id),
            Self::Artifact(a) => format!("art:{}", a.id),
        }
    }

    /// Unique list-row identity (uses `m.id` for messages so multi-hit threads in Mail/WA tabs
    /// never snap cursor selection back to the first row).
    pub fn selection_key(&self) -> String {
        match self {
            Self::Message(m) => format!("msgid:{}", m.id),
            other => other.key(),
        }
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::AskAi { query } => format!("Ask: {query}"),
            Self::App(m) => m.app.name.clone(),
            Self::Draft(e) => format!("Draft: {}", e.draft.display_title()),
            Self::Document(d) => d.title.clone(),
            Self::Message(m) => {
                if m.subject.trim().is_empty() {
                    m.chat_or_folder.clone()
                } else {
                    m.subject.clone()
                }
            }
            Self::Artifact(a) => a.title.clone(),
        }
    }

    pub fn inline_excerpt(&self) -> String {
        let raw = match self {
            Self::AskAi { .. } => return String::new(),
            Self::App(m) => {
                if !m.app.comment.is_empty() {
                    m.app.comment.as_str()
                } else if !m.app.generic_name.is_empty() {
                    m.app.generic_name.as_str()
                } else {
                    m.app.exec.as_str()
                }
            }
            Self::Draft(e) => e.draft.body.as_str(),
            Self::Document(d) => d.snippet.as_str(),
            Self::Message(m) => m.snippet.as_str(),
            Self::Artifact(a) => a.snippet.as_str(),
        };
        raw.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(90)
            .collect()
    }
}

#[derive(Debug, Clone, Default)]
pub enum PreviewContent {
    #[default]
    Empty,
    Loading(String),
    Document {
        title: String,
        path: String,
        sensitivity: String,
        start_line: usize,
        end_line: usize,
        total_lines: usize,
        body: String,
    },
    Image {
        title: String,
        path: String,
        sensitivity: String,
        loaded: LoadedImage,
        ocr_text: String,
    },
    Thread {
        thread_id: String,
        connector: String,
        title: String,
        messages: Vec<MessageRecord>,
        images: Vec<(String, LoadedImage)>,
        link_thumbs: Vec<ThreadLinkThumb>,
    },
    Draft(PendingApprovalEntry),
    App(omafind_core::apps::AppMatch),
    Artifact(ArtifactHit),
    ScreenContext {
        label: String,
        body: String,
    },
    Error(String),
}

/// Resolved URL metadata preview (title, site/channel, clean description) attached inside `PreviewContent::Thread`.
#[derive(Debug, Clone)]
pub struct ThreadLinkThumb {
    pub url: String,
    pub domain: String,
    pub title: Option<String>,
    pub site_name: Option<String>,
    pub description: Option<String>,
}

/// One local or web image attached to a Chat turn and rendered inline via 24-bit half-blocks.
#[derive(Debug, Clone)]
pub struct ChatTurnImage {
    pub source: String,
    pub caption: String,
    pub is_remote: bool,
    pub loaded: Option<LoadedImage>,
    pub error: Option<String>,
}

/// Layout slot reserved inside a Chat turn for native Sixel/Kitty graphics overlay rendering.
#[derive(Clone)]
pub struct ChatImageSlot {
    pub cache_key: String,
    pub image: std::sync::Arc<image::DynamicImage>,
    pub rel_line_idx: usize,
    pub col_offset: u16,
    pub slot_cols: u16,
    pub slot_rows: u16,
}

impl std::fmt::Debug for ChatImageSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatImageSlot")
            .field("cache_key", &self.cache_key)
            .field("rel_line_idx", &self.rel_line_idx)
            .field("col_offset", &self.col_offset)
            .field("slot_cols", &self.slot_cols)
            .field("slot_rows", &self.slot_rows)
            .finish()
    }
}

/// Cached line + slot layout for `draw_preview_pane` so scroll & list moves stay sub-millisecond.
#[derive(Clone)]
pub struct PreviewRenderCache {
    pub seq: u64,
    pub fast_sig: u64,
    pub inner_width: usize,
    pub use_sixel: bool,
    pub font_size: (u16, u16),
    pub bg: Color,
    pub inline_recall: bool,
    pub header_kind: &'static str,
    pub header_detail: String,
    pub lines: Vec<ratatui::text::Line<'static>>,
    pub preview_slots: Vec<ChatImageSlot>,
    pub preview_slot_ys: Vec<usize>,
    pub wrapped_total: usize,
}

/// Cached rendered lines + native graphics slots for a completed `ChatTurn`.
#[derive(Debug, Clone)]
pub struct RenderedTurnCache {
    pub width: usize,
    pub show_tools: bool,
    pub show_sources: bool,
    pub show_hints: bool,
    pub use_sixel: bool,
    /// Index of the keyboard-focused source row in this turn's drawer (part of the cache key).
    pub focused_src: Option<usize>,
    pub lines: Vec<ratatui::text::Line<'static>>,
    pub image_slots: Vec<ChatImageSlot>,
    /// `(relative line index, source index)` for each rendered Sources row (click targets).
    pub source_rows: Vec<(usize, usize)>,
}

/// One conversational turn in the Claude Code / `agy`-style transcript.
#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub gen: u64,
    pub query: String,
    pub route_label: String,
    pub model_label: String,
    pub streaming: bool,
    pub started_at: Option<Instant>,
    pub tool_steps: Vec<ToolStep>,
    /// Live DAG execution plan card (populated when the blind cloud/local planner runs).
    pub plan: Option<PlanSnapshot>,
    pub answer: String,
    pub revealed_bytes: usize,
    pub reveal_accum: f64,
    pub stream_ema_bps: f64,
    pub last_token_at: Option<Instant>,
    pub generation_finished: bool,
    pub local_sources: Vec<omafind_core::sources::SourceRef>,
    pub web_sources: Vec<WebSource>,
    pub images: Vec<ChatTurnImage>,
    pub created_draft: Option<DraftRecord>,
    pub elapsed_ms: Option<u64>,
    pub error: Option<String>,
    pub is_system_note: bool,
    pub rendered_cache: std::cell::RefCell<Option<RenderedTurnCache>>,
}

impl ChatTurn {
    pub fn invalidate_cache(&self) {
        *self.rendered_cache.borrow_mut() = None;
    }

    /// Returns the currently visible slice of `answer` cleanly on a UTF-8 char boundary,
    /// hiding any incomplete trailing `<omafind_draft` tag while streaming.
    pub fn visible_answer(&self) -> &str {
        if !self.streaming {
            return &self.answer;
        }
        let mut end = self.revealed_bytes.min(self.answer.len());
        while end > 0 && !self.answer.is_char_boundary(end) {
            end -= 1;
        }
        if let Some(draft_start) = self.answer[..end].find("<omafind_draft") {
            end = draft_start;
        }
        &self.answer[..end]
    }

    pub fn has_unrevealed_text(&self) -> bool {
        self.streaming && self.revealed_bytes < self.answer.len()
    }

    /// Records a newly streamed token chunk and updates the exponential moving average byte rate
    /// so the playout buffer paces characters smoothly across uneven token arrival intervals.
    pub fn push_stream_token(&mut self, token: &str) {
        if token.is_empty() {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.last_token_at {
            let dt = now.duration_since(prev).as_secs_f64().clamp(0.012, 1.0);
            let inst_bps = (token.len() as f64 / dt).clamp(25.0, 2500.0);
            self.stream_ema_bps = self.stream_ema_bps * 0.72 + inst_bps * 0.28;
        }
        self.last_token_at = Some(now);
        self.answer.push_str(token);
    }

    /// Advances smooth sub-token streaming reveal using an EMA playout cushion so characters
    /// flow continuously between token chunks without stalling empty or surging in jerks.
    pub fn advance_reveal(&mut self, dt_ms: u64) -> bool {
        if !self.streaming || self.revealed_bytes >= self.answer.len() {
            return false;
        }
        let backlog = self.answer.len() - self.revealed_bytes;
        let rate = if self.generation_finished {
            if self.revealed_bytes == 0 && backlog > 400 {
                // Non-streamed instant text arrived all at once: reveal briskly without sluggish crawl.
                (backlog as f64 / 0.08).max(1600.0)
            } else {
                (backlog as f64 / 0.055).max(260.0)
            }
        } else {
            let cushion_target = self.stream_ema_bps * 0.11;
            if (backlog as f64) > cushion_target {
                let pressure = ((backlog as f64) - cushion_target) / 0.085;
                self.stream_ema_bps + pressure
            } else {
                // Gently taper as backlog approaches 0 so we bridge the ~50ms inter-token gap seamlessly.
                (self.stream_ema_bps * 0.88).min((backlog as f64) * 9.5).max(18.0)
            }
        };
        let dt_secs = (dt_ms.clamp(2, 32) as f64) / 1000.0;
        self.reveal_accum = (self.reveal_accum + rate * dt_secs).min(backlog as f64);
        if self.reveal_accum < 1.0 {
            return false;
        }
        let want_bytes = self.reveal_accum.floor() as usize;
        let mut next = (self.revealed_bytes + want_bytes).min(self.answer.len());
        while next < self.answer.len() && !self.answer.is_char_boundary(next) {
            next += 1;
        }
        let actual = next.saturating_sub(self.revealed_bytes);
        if actual == 0 {
            return false;
        }
        self.reveal_accum = (self.reveal_accum - actual as f64).max(0.0);
        self.revealed_bytes = next;
        true
    }

    /// Unified, ordered, actionable source list for this turn's Sources drawer: local documents
    /// and messages (`D#`, `M#`) followed by web pages (`W#`). Zero-LLM lookups list no local
    /// sources because the answer *is* the retrieved item.
    pub fn source_entries(&self) -> Vec<omafind_core::sources::SourceRef> {
        let mut out: Vec<omafind_core::sources::SourceRef> = Vec::new();
        if !self.route_label.contains("zero-llm") {
            let local_cap = if self.route_label == "digest" {
                omafind_core::db::DIGEST_SOURCE_CAP
            } else {
                6
            };
            out.extend(self.local_sources.iter().take(local_cap).cloned());
        }
        out.extend(
            self.web_sources
                .iter()
                .take(6)
                .enumerate()
                .map(|(i, w)| omafind_core::sources::SourceRef::from_web(i + 1, w)),
        );
        out
    }

    /// True when the answer text cites `cite` (e.g. `[M1]` or `M1`) as a standalone token.
    pub fn answer_cites(&self, cite: &str) -> bool {
        if cite.is_empty() {
            return false;
        }
        let bytes = self.answer.as_bytes();
        let mut from = 0;
        while let Some(pos) = self.answer[from..].find(cite) {
            let start = from + pos;
            let end = start + cite.len();
            let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
            let after_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
            from = end;
        }
        false
    }

    pub fn pending(gen: u64, query: String) -> Self {
        Self {
            gen,
            query,
            route_label: "searching".into(),
            model_label: String::new(),
            streaming: true,
            started_at: Some(Instant::now()),
            tool_steps: Vec::new(),
            plan: None,
            answer: String::new(),
            revealed_bytes: 0,
            reveal_accum: 0.0,
            stream_ema_bps: 85.0,
            last_token_at: None,
            generation_finished: false,
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            images: Vec::new(),
            created_draft: None,
            elapsed_ms: None,
            error: None,
            is_system_note: false,
            rendered_cache: std::cell::RefCell::new(None),
        }
    }

    pub fn system_note(title: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            gen: 0,
            query: title.into(),
            route_label: "omafind".into(),
            model_label: String::new(),
            streaming: false,
            started_at: None,
            tool_steps: Vec::new(),
            plan: None,
            answer: body.into(),
            revealed_bytes: usize::MAX,
            reveal_accum: 0.0,
            stream_ema_bps: 85.0,
            last_token_at: None,
            generation_finished: true,
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            images: Vec::new(),
            created_draft: None,
            elapsed_ms: None,
            error: None,
            is_system_note: true,
            rendered_cache: std::cell::RefCell::new(None),
        }
    }

    pub fn image_note(title: impl Into<String>, body: impl Into<String>, img: ChatTurnImage) -> Self {
        let mut turn = Self::system_note(title, body);
        turn.images.push(img);
        turn
    }
}

pub fn new_chat_session_id() -> String {
    static CHAT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = CHAT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("chat-{ms}-{seq}")
}

pub fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Default)]
pub struct DaemonStatusSnapshot {
    pub loaded: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub stats: Option<IndexStats>,
    pub roots: Vec<String>,
    pub email_enabled: bool,
    pub email_address: Option<String>,
    pub email_error: Option<String>,
    pub whatsapp_enabled: bool,
    pub whatsapp_error: Option<String>,
    pub ollama: Option<OllamaHealth>,
    pub has_cloud_key: bool,
    pub has_tavily_key: bool,
    pub ai_provider_label: String,
    pub attention_digest: Option<omafind_core::db::MailDigest>,
}

#[derive(Debug, Clone)]
pub enum EditorTarget {
    Draft(Box<DraftRecord>),
    File { name: String, path: PathBuf },
}

#[derive(Debug, Clone)]
pub enum EditorOutcome {
    Draft(Box<DraftRecord>),
    File {
        name: String,
        path: PathBuf,
        changed: bool,
        validation_error: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub enum AppAction {
    None,
    Quit,
    /// Hides the floating HUD window into `special:omafind_stash` (falling back to Quit if
    /// outside Hyprland) so the next `Super+Space` summons in <2ms without cold-booting the terminal.
    StashHud,
    LaunchApp(omafind_core::apps::DesktopApp),
    EditDraftInEditor(Box<DraftRecord>),
    EditProtocolInEditor { name: String, path: PathBuf },
    HandoffAgy {
        query: String,
        transcript: String,
        screen_context: Option<String>,
    },
}

pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/apps", "Search & launch desktop and Omarchy web apps"),
    ("/open", "Launch a desktop or web app directly (/open <name>)"),
    ("/audit", "Monitor WhatsApp Command Centre triggers, traces & responses"),
    ("/protocols", "Browse, edit ($EDITOR), or create TOML protocol recipes"),
    ("/p", "Run or edit a protocol (/p <name>, /p edit <name>, /p new <name>)"),
    ("/brief", "Proactive daily brief: deadlines, awaiting replies, commitments & drafts"),
    ("/memory", "Browse, search & consolidate encrypted episodic memory facts"),
    ("/desktop", "Inspect Hyprland workspaces & windows and jump directly"),
    ("/history", "Browse, search, resume, or delete previous chats (/history [q])"),
    ("/screen", "Capture screen behind omafind (/screen [region|clear|question])"),
    ("/search", "Browse docs, mail, WhatsApp & drafts"),
    ("/contacts", "Search unified contacts across Email, WhatsApp & aliases"),
    ("/docs", "Search indexed local documents & PDFs"),
    ("/images", "Browse and preview indexed local images & screenshots"),
    ("/img", "Inspect or ask about a local image (/img <path> [question])"),
    ("/mail", "Search emails · filters: core, reply, receipts, promo"),
    ("/receipts", "Browse indexed invoices, bills, statements & bookings"),
    ("/digest", "Zero-LLM cross-channel digest: Email & WhatsApp (/digest [days])"),
    ("/wa", "Search synced WhatsApp messages"),
    ("/drafts", "Review, edit ($EDITOR), or send pending email & WhatsApp drafts"),
    ("/copy", "Copy active pane, latest answer, code block (/copy code), or chat (/copy all)"),
    ("/plan", "Plan via zero-PII Gemini 4 Neon DAG + execute locally on Qwen"),
    ("/deep", "Ask with full LLM reasoning (bypass zero-LLM fast-path)"),
    ("/roots", "List, add, or remove indexed folders (/roots add ~/path)"),
    ("/reindex", "Rescan local folders into FTS5 index now"),
    ("/stats", "Open observability & health inspector"),
    ("/agy", "Hand off full session context to Antigravity CLI"),
    ("/new", "Start a fresh conversation and reset working memory"),
    ("/clear", "Clear conversation transcript and working memory"),
    ("/help", "Show all commands and keyboard shortcuts"),
    ("/quit", "Exit omafind"),
];

pub struct AppState {
    pub theme: ThemePalette,
    /// True when launched inside the dedicated floating Hyprland HUD (`OMAFIND_HUD_WINDOW=1`).
    pub is_hud_window: bool,
    pub mode: UiMode,
    pub query: String,
    pub cursor_pos: usize,
    pub input_history: Vec<String>,
    pub history_nav_idx: Option<usize>,
    pub slash_selected: usize,

    // Conversational transcript & stateful working memory (Chat mode)
    pub chat_id: String,
    pub turns: Vec<ChatTurn>,
    pub memory: ConversationMemory,
    pub show_tool_details: bool,
    pub show_sources: bool,
    /// Keyboard focus inside a turn's Sources drawer: `(turn index, source index)`.
    pub source_focus: Option<(usize, usize)>,
    /// Scroll the focused source row into view on the next frame.
    pub source_scroll_pending: bool,
    /// Screen click targets for visible Sources rows: `(row, turn index, source index)`.
    pub source_hitboxes: Vec<(u16, usize, usize)>,
    /// Screen click targets on Landing `ATTENTION` rows: `(row, action)`.
    pub landing_hitboxes: Vec<(u16, LandingJumpAction)>,
    /// Search split-pane is showing a turn's sources (suppresses background re-search).
    pub sources_view: bool,
    /// Select the first real hit (skipping the `Ask AI` row) when the next results arrive.
    pub select_first_hit_on_results: bool,
    /// Where sub-views (`Search`, `History`, `Audit`) return when closed via `Esc` or `Alt+Left`.
    pub nav_back: Option<UiMode>,
    /// Set to `Some(UiMode::History)` when a chat was opened from `/history`, so `Esc` /
    /// `Alt+Left` steps back to the history list cleanly.
    pub chat_origin: Option<UiMode>,
    /// True when `/history` was opened from the Landing screen so backing out of a previewed
    /// chat and pressing `Esc` again lands cleanly back on Landing.
    pub history_from_landing: bool,
    pub chat_scroll: u16,
    pub chat_max_scroll: u16,
    pub chat_auto_scroll: bool,

    // Previous Chats browser (`UiMode::History`)
    pub history_threads: Vec<PersistedChatThread>,
    pub history_loaded: bool,
    pub history_selected: usize,
    pub history_preview_scroll: u16,
    pub history_preview_max_scroll: u16,

    // WhatsApp Command Centre live Audit monitor (`UiMode::Audit`)
    pub audit_entries: Vec<RemoteAuditRecord>,
    pub audit_loaded: bool,
    pub audit_selected: usize,
    pub audit_preview_scroll: u16,
    pub audit_preview_max_scroll: u16,
    pub audit_status_filter_idx: usize,
    pub audit_watch_task: Option<tokio::task::JoinHandle<()>>,

    // Unified Contacts browser (`UiMode::Contacts`)
    pub contacts_list: Vec<ContactSummary>,
    pub contacts_loaded: bool,
    pub contacts_selected: usize,
    pub contacts_filter_idx: usize,
    pub contacts_preview_scroll: u16,
    pub contacts_preview_max_scroll: u16,
    pub contacts_recent_key: Option<String>,
    pub contacts_recent_messages: Vec<MessageHit>,
    pub contacts_dossier: Option<omafind_core::db::ContactDossier>,
    pub contacts_recent_loading: bool,
    pub contacts_recent_task: Option<tokio::task::JoinHandle<()>>,

    // Protocol recipes browser & $EDITOR launcher (`UiMode::Protocols`)
    pub protocols_list: Vec<ProtocolSpec>,
    pub protocols_runs: Vec<ProtocolRunRecord>,
    pub protocols_raw_tomls: HashMap<String, String>,
    pub protocols_loaded: bool,
    pub protocols_selected: usize,
    pub protocols_preview_scroll: u16,
    pub protocols_preview_max_scroll: u16,

    // Encrypted episodic memory browser (`UiMode::Memory`)
    pub memory_facts: Vec<MemoryFactRecord>,
    pub memory_loaded: bool,
    pub memory_selected: usize,
    pub memory_preview_scroll: u16,
    pub memory_preview_max_scroll: u16,

    // Live Hyprland desktop ACI inspector (`UiMode::Desktop`)
    pub desktop_snapshot: Option<DesktopStateSnapshot>,
    pub desktop_error: Option<String>,
    pub desktop_loaded: bool,
    pub desktop_selected: usize,
    pub desktop_preview_scroll: u16,
    pub desktop_preview_max_scroll: u16,

    // Grounded proactive daily brief (`UiMode::Brief`)
    pub daily_brief: Option<DailyBrief>,
    pub brief_loaded: bool,
    pub brief_selected: usize,
    pub brief_preview_scroll: u16,
    pub brief_preview_max_scroll: u16,

    // Live Recall Peek Strip + expandable split drawer (Tab to expand, Esc to fold)
    pub recall_expanded: bool,
    pub scope: ScopeTab,
    pub mail_filter: MailFilterTab,
    pub mail_filter_hitboxes: Vec<(u16, u16, u16, MailFilterTab)>,
    pub mail_account_filter: Option<String>,
    pub configured_mail_accounts: Vec<(String, String)>,
    pub mail_next_cursor: Option<omafind_core::db::MailCursor>,
    pub mail_total_count: usize,
    pub mail_has_more: bool,
    pub mail_loading_more: bool,
    pub mail_triage_bar_open: bool,
    pub mail_expand_quotes: bool,
    pub mail_preview_opened_at: Option<(String, Instant)>,
    pub mail_preview_dwell_recorded: bool,
    pub confirm_prune_promo: bool,
    pub mail_unread_ids: std::collections::HashSet<String>,
    pub confirm_unsub_msg_id: Option<String>,
    pub mail_snooze_step: Option<(String, u8)>,
    pub pending_edit_draft: Option<Box<DraftRecord>>,
    pub items: Vec<ResultItem>,
    pub selected: usize,
    pub preview: PreviewContent,
    pub preview_seq: u64,
    pub preview_scroll: u16,
    pub preview_max_scroll: u16,
    pub preview_key: Option<String>,
    pub preview_render_cache: Option<PreviewRenderCache>,
    pub preview_cache: HashMap<String, PreviewContent>,
    pub preview_cache_order: VecDeque<String>,
    pub composed_galleries: HashMap<String, ComposedGallery>,
    pub image_picker: ratatui_image::picker::Picker,
    pub preview_image_state: Option<(String, ratatui_image::protocol::StatefulProtocol)>,
    pub chat_image_protocols:
        std::collections::HashMap<String, ratatui_image::protocol::StatefulProtocol>,
    pub chat_image_order: VecDeque<String>,
    pub pending_sixel_keys: HashSet<String>,
    pub active_sixel_keys: HashSet<String>,
    pub sixel_tx:
        tokio::sync::mpsc::UnboundedSender<(String, ratatui_image::protocol::StatefulProtocol)>,
    pub sixel_rx:
        tokio::sync::mpsc::UnboundedReceiver<(String, ratatui_image::protocol::StatefulProtocol)>,
    pub sixel_dirty: bool,
    pub last_sixel_signature: u64,
    pub last_layout: LayoutRegions,
    pub selection: Option<TextSelection>,
    pub last_click: Option<(Instant, u16, u16)>,
    pub last_frame_snapshot: ScreenSnapshot,

    // Shared telemetry, screen context, and background task handles
    pub show_observability: bool,
    pub show_inline_hints: bool,
    pub status: DaemonStatusSnapshot,
    pub status_banner: Option<String>,
    pub last_search_ms: Option<u64>,
    pub screen_context_text: Option<String>,
    pub screen_window_label: Option<String>,
    pub search_gen: u64,
    pub search_dirty_at: Option<Instant>,
    pub search_in_flight: bool,
    pub ai_gen: u64,
    pub screen_gen: u64,
    pub search_task: Option<tokio::task::JoinHandle<()>>,
    pub preview_task: Option<tokio::task::JoinHandle<()>>,
    pub ai_task: Option<tokio::task::JoinHandle<()>>,
    pub screen_task: Option<tokio::task::JoinHandle<()>>,
    pub save_task: Option<tokio::task::JoinHandle<()>>,
    pub pending_draft_focus: Option<String>,
    pub confirm_send_draft_id: Option<String>,
    pub confirm_delete_chat_id: Option<String>,
}

impl Drop for AppState {
    fn drop(&mut self) {
        self.abort_all_tasks();
    }
}

impl AppState {
    pub fn new(opts: TuiLaunchOptions) -> Self {
        let initial_query = opts.initial_query.unwrap_or_default();
        let cursor_pos = initial_query.chars().count();
        let mode = if opts.focus_draft_id.is_some()
            || matches!(opts.initial_scope, ScopeTab::Drafts | ScopeTab::Apps)
        {
            UiMode::Search
        } else {
            UiMode::Chat
        };
        let preview = match (&opts.screen_context_text, &opts.screen_window_label) {
            (Some(body), label) => PreviewContent::ScreenContext {
                label: label
                    .clone()
                    .unwrap_or_else(|| "Captured Wayland Screen".into()),
                body: body.clone(),
            },
            _ => PreviewContent::Empty,
        };
        let mut turns = Vec::new();
        if let Some(ref body) = opts.screen_context_text {
            let label = opts
                .screen_window_label
                .clone()
                .unwrap_or_else(|| "Captured Wayland Screen".into());
            let preview_snip: String = body.chars().take(500).collect();
            turns.push(ChatTurn::system_note(
                format!("Screen Context Attached: {label}"),
                preview_snip,
            ));
        }

        let (sixel_tx, sixel_rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            theme: ThemePalette::load_live(),
            is_hud_window: std::env::var_os("OMAFIND_HUD_WINDOW").is_some(),
            mode,
            query: initial_query,
            cursor_pos,
            input_history: Vec::new(),
            history_nav_idx: None,
            slash_selected: 0,
            chat_id: new_chat_session_id(),
            turns,
            memory: ConversationMemory::default(),
            show_tool_details: false,
            show_sources: false,
            source_focus: None,
            source_scroll_pending: false,
            source_hitboxes: Vec::new(),
            landing_hitboxes: Vec::new(),
            sources_view: false,
            select_first_hit_on_results: false,
            nav_back: None,
            chat_origin: None,
            history_from_landing: false,
            chat_scroll: 0,
            chat_max_scroll: 0,
            chat_auto_scroll: true,
            history_threads: Vec::new(),
            history_loaded: false,
            history_selected: 0,
            history_preview_scroll: 0,
            history_preview_max_scroll: 0,
            audit_entries: Vec::new(),
            audit_loaded: false,
            audit_selected: 0,
            audit_preview_scroll: 0,
            audit_preview_max_scroll: 0,
            audit_status_filter_idx: 0,
            audit_watch_task: None,
            contacts_list: Vec::new(),
            contacts_loaded: false,
            contacts_selected: 0,
            contacts_filter_idx: 0,
            contacts_preview_scroll: 0,
            contacts_preview_max_scroll: 0,
            contacts_recent_key: None,
            contacts_recent_messages: Vec::new(),
            contacts_dossier: None,
            contacts_recent_loading: false,
            contacts_recent_task: None,
            protocols_list: Vec::new(),
            protocols_runs: Vec::new(),
            protocols_raw_tomls: HashMap::new(),
            protocols_loaded: false,
            protocols_selected: 0,
            protocols_preview_scroll: 0,
            protocols_preview_max_scroll: 0,
            memory_facts: Vec::new(),
            memory_loaded: false,
            memory_selected: 0,
            memory_preview_scroll: 0,
            memory_preview_max_scroll: 0,
            desktop_snapshot: None,
            desktop_error: None,
            desktop_loaded: false,
            desktop_selected: 0,
            desktop_preview_scroll: 0,
            desktop_preview_max_scroll: 0,
            daily_brief: None,
            brief_loaded: false,
            brief_selected: 0,
            brief_preview_scroll: 0,
            brief_preview_max_scroll: 0,
            recall_expanded: false,
            scope: opts.initial_scope,
            mail_filter: MailFilterTab::All,
            mail_filter_hitboxes: Vec::new(),
            mail_account_filter: None,
            configured_mail_accounts: omafind_core::config::load_or_init_config()
                .map(|c| {
                    c.connectors
                        .enabled_email_accounts()
                        .into_iter()
                        .map(|a| (a.account_name.clone(), a.email_address.clone()))
                        .collect()
                })
                .unwrap_or_default(),
            mail_next_cursor: None,
            mail_total_count: 0,
            mail_has_more: false,
            mail_loading_more: false,
            mail_triage_bar_open: false,
            mail_expand_quotes: false,
            mail_preview_opened_at: None,
            mail_preview_dwell_recorded: false,
            confirm_prune_promo: false,
            mail_unread_ids: std::collections::HashSet::new(),
            confirm_unsub_msg_id: None,
            mail_snooze_step: None,
            pending_edit_draft: None,
            items: Vec::new(),
            selected: 0,
            preview,
            preview_seq: 0,
            preview_scroll: 0,
            preview_max_scroll: 0,
            preview_key: None,
            preview_render_cache: None,
            preview_cache: HashMap::new(),
            preview_cache_order: VecDeque::new(),
            composed_galleries: HashMap::new(),
            image_picker: default_headless_picker(),
            preview_image_state: None,
            chat_image_protocols: std::collections::HashMap::new(),
            chat_image_order: VecDeque::new(),
            pending_sixel_keys: HashSet::new(),
            active_sixel_keys: HashSet::new(),
            sixel_tx,
            sixel_rx,
            sixel_dirty: false,
            last_sixel_signature: 0,
            last_layout: LayoutRegions::default(),
            selection: None,
            last_click: None,
            last_frame_snapshot: ScreenSnapshot::default(),
            show_observability: false,
            show_inline_hints: false,
            status: DaemonStatusSnapshot::default(),
            status_banner: None,
            last_search_ms: None,
            screen_context_text: opts.screen_context_text,
            screen_window_label: opts.screen_window_label,
            search_gen: 0,
            search_dirty_at: None,
            search_in_flight: false,
            ai_gen: 0,
            screen_gen: 0,
            search_task: None,
            preview_task: None,
            ai_task: None,
            screen_task: None,
            save_task: None,
            pending_draft_focus: opts.focus_draft_id,
            confirm_send_draft_id: None,
            confirm_delete_chat_id: None,
        }
    }

    pub fn is_ai_streaming(&self) -> bool {
        self.turns.iter().any(|t| t.streaming)
    }

    pub fn active_streaming_turn(&self) -> Option<&ChatTurn> {
        self.turns.iter().rev().find(|t| t.streaming)
    }

    pub fn active_streaming_turn_mut(&mut self) -> Option<&mut ChatTurn> {
        self.turns.iter_mut().rev().find(|t| t.streaming)
    }

    /// True while typing a non-slash query in Chat mode — shows a quiet 1-line Live Recall Peek
    /// strip above the prompt without intruding on the conversation transcript.
    pub fn is_live_recall_peek(&self) -> bool {
        self.mode == UiMode::Chat
            && self.history_nav_idx.is_none()
            && !self.query.trim().is_empty()
            && !self.query.starts_with('/')
    }

    /// True only when the user explicitly expanded the Live Recall split drawer (`Tab` while typing).
    pub fn is_live_recall_open(&self) -> bool {
        self.is_live_recall_peek() && self.recall_expanded
    }

    pub fn scroll_chat_up(&mut self, lines: u16) {
        let current = if self.chat_auto_scroll {
            self.chat_max_scroll
        } else {
            self.chat_scroll.min(self.chat_max_scroll)
        };
        self.chat_auto_scroll = false;
        self.chat_scroll = current.saturating_sub(lines);
    }

    pub fn scroll_chat_down(&mut self, lines: u16) {
        if self.chat_auto_scroll {
            self.chat_scroll = self.chat_max_scroll;
            return;
        }
        let next = self
            .chat_scroll
            .saturating_add(lines)
            .min(self.chat_max_scroll);
        self.chat_scroll = next;
        if next >= self.chat_max_scroll {
            self.chat_auto_scroll = true;
        }
    }

    pub fn scroll_preview_up(&mut self, lines: u16) {
        let current = self.preview_scroll.min(self.preview_max_scroll);
        self.preview_scroll = current.saturating_sub(lines);
    }

    pub fn scroll_preview_down(&mut self, lines: u16) {
        self.preview_scroll = self
            .preview_scroll
            .saturating_add(lines)
            .min(self.preview_max_scroll);
    }

    pub fn matching_slash_commands(&self) -> Vec<(&'static str, &'static str)> {
        if self.mode != UiMode::Chat || !self.query.starts_with('/') {
            return Vec::new();
        }
        let prefix = self
            .query
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|(cmd, _)| cmd.starts_with(&prefix))
            .collect()
    }

    pub fn cycle_mail_account_filter(&mut self) {
        if self.configured_mail_accounts.len() <= 1 {
            self.mail_account_filter = None;
            return;
        }
        let next = match self.mail_account_filter.as_deref() {
            None => self.configured_mail_accounts.first().map(|(a, _)| a.clone()),
            Some(cur) => {
                let idx = self
                    .configured_mail_accounts
                    .iter()
                    .position(|(a, _)| a.eq_ignore_ascii_case(cur));
                match idx {
                    Some(i) if i + 1 < self.configured_mail_accounts.len() => {
                        Some(self.configured_mail_accounts[i + 1].0.clone())
                    }
                    _ => None,
                }
            }
        };
        self.mail_account_filter = next;
    }

    pub fn mail_account_filter_label(&self) -> String {
        match self.mail_account_filter.as_deref() {
            None => "All Accounts".into(),
            Some(acct) => {
                if acct.eq_ignore_ascii_case("primary") {
                    if let Some((_, addr)) = self
                        .configured_mail_accounts
                        .iter()
                        .find(|(a, _)| a.eq_ignore_ascii_case(acct))
                    {
                        if addr.to_ascii_lowercase().contains("icloud") {
                            return "iCloud".into();
                        }
                        if addr.to_ascii_lowercase().contains("gmail") {
                            return "Gmail".into();
                        }
                    }
                    "Primary".into()
                } else if acct.eq_ignore_ascii_case("gmail") {
                    "Gmail".into()
                } else {
                    acct.to_string()
                }
            }
        }
    }

    pub fn append_mail_page_hits(&mut self, hits: Vec<MessageHit>) {
        let mut seen: HashSet<String> = self
            .items
            .iter()
            .filter_map(|it| match it {
                ResultItem::Message(m) => Some(m.thread_id.clone()),
                _ => None,
            })
            .collect();
        for hit in hits {
            if seen.insert(hit.thread_id.clone()) {
                self.items.push(ResultItem::Message(hit));
            }
        }
    }

    pub fn build_persisted_chat_thread(&self) -> Option<PersistedChatThread> {
        let turns: Vec<PersistedChatTurn> = self
            .turns
            .iter()
            .filter(|t| {
                !t.is_system_note
                    && (!t.streaming || t.generation_finished)
                    && t.error.is_none()
                    && !t.answer.trim().is_empty()
            })
            .map(|t| {
                let plan = t.plan.clone().map(|mut p| {
                    p.compiling = false;
                    p
                });
                let local_images: Vec<String> = t
                    .images
                    .iter()
                    .filter(|img| !img.is_remote)
                    .map(|img| img.source.clone())
                    .collect();
                PersistedChatTurn {
                    query: t.query.clone(),
                    answer: t.answer.clone(),
                    route_label: t.route_label.clone(),
                    model_label: t.model_label.clone(),
                    elapsed_ms: t.elapsed_ms,
                    local_sources: t.local_sources.clone(),
                    web_sources: t.web_sources.clone(),
                    tool_steps: t.tool_steps.clone(),
                    plan,
                    local_images,
                }
            })
            .collect();
        if turns.is_empty() {
            return None;
        }
        let first_q = turns[0].query.split_whitespace().collect::<Vec<_>>().join(" ");
        let title: String = if first_q.chars().count() > 72 {
            let mut s: String = first_q.chars().take(71).collect();
            s.push('…');
            s
        } else {
            first_q
        };
        let mut persisted = PersistedChatThread {
            id: self.chat_id.clone(),
            title: if title.is_empty() {
                "Untitled Chat".into()
            } else {
                title
            },
            updated_at: now_unix_ms(),
            turns,
            memory: Some(self.memory.clone()),
            search_blob_lower: String::new(),
        };
        persisted.populate_search_blob();
        Some(persisted)
    }

    pub fn load_chat_thread(&mut self, thread: &PersistedChatThread) {
        self.cancel_ai();
        self.cancel_screen();
        self.confirm_delete_chat_id = None;
        self.source_focus = None;
        self.mail_triage_bar_open = false;
        self.chat_id = thread.id.clone();
        self.turns = thread
            .turns
            .iter()
            .map(|pt| ChatTurn {
                gen: 0,
                query: pt.query.clone(),
                route_label: if pt.route_label.is_empty() {
                    "saved".into()
                } else {
                    pt.route_label.clone()
                },
                model_label: pt.model_label.clone(),
                streaming: false,
                started_at: None,
                tool_steps: pt.tool_steps.clone(),
                plan: pt.plan.clone().map(|mut p| {
                    p.compiling = false;
                    p
                }),
                answer: pt.answer.clone(),
                revealed_bytes: pt.answer.len(),
                reveal_accum: 0.0,
                stream_ema_bps: 85.0,
                last_token_at: None,
                generation_finished: true,
                local_sources: pt.local_sources.clone(),
                web_sources: pt.web_sources.clone(),
                images: pt
                    .local_images
                    .iter()
                    .map(|p| ChatTurnImage {
                        caption: std::path::Path::new(p)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(p)
                            .to_string(),
                        source: p.clone(),
                        is_remote: false,
                        loaded: None,
                        error: None,
                    })
                    .collect(),
                created_draft: None,
                elapsed_ms: pt.elapsed_ms,
                error: None,
                is_system_note: false,
                rendered_cache: std::cell::RefCell::new(None),
            })
            .collect();
        if let Some(ref mem) = thread.memory {
            self.memory = mem.clone();
        } else {
            self.memory.clear();
            for pt in &thread.turns {
                self.memory
                    .turns
                    .push((pt.query.clone(), pt.answer.clone()));
            }
        }
        self.mode = UiMode::Chat;
        self.clear_query();
        self.chat_auto_scroll = true;
        self.chat_scroll = 0;
        self.status_banner = Some(format!("Resumed chat: {}", thread.title));
    }

    pub fn filtered_history_threads(&self) -> Vec<&PersistedChatThread> {
        let needle = self.query.trim().to_ascii_lowercase();
        self.history_threads
            .iter()
            .filter(|th| th.matches_filter(&needle))
            .collect()
    }

    pub fn selected_history_thread(&self) -> Option<&PersistedChatThread> {
        let filtered = self.filtered_history_threads();
        if filtered.is_empty() {
            None
        } else {
            filtered.get(self.history_selected.min(filtered.len() - 1)).copied()
        }
    }

    pub fn move_history_selection(&mut self, delta: isize) {
        let len = self.filtered_history_threads().len();
        if len == 0 {
            self.history_selected = 0;
            return;
        }
        let next = (self.history_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.history_selected {
            self.history_selected = next;
            self.history_preview_scroll = 0;
            self.confirm_delete_chat_id = None;
        }
    }

    pub fn scroll_history_preview_up(&mut self, lines: u16) {
        let cur = self.history_preview_scroll.min(self.history_preview_max_scroll);
        self.history_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_history_preview_down(&mut self, lines: u16) {
        self.history_preview_scroll = self
            .history_preview_scroll
            .saturating_add(lines)
            .min(self.history_preview_max_scroll);
    }

    pub fn audit_status_filter(&self) -> Option<&'static str> {
        AUDIT_STATUS_FILTERS
            .get(self.audit_status_filter_idx)
            .copied()
            .flatten()
    }

    pub fn cycle_audit_status_filter(&mut self, delta: isize) {
        let len = AUDIT_STATUS_FILTERS.len() as isize;
        self.audit_status_filter_idx =
            (self.audit_status_filter_idx as isize + delta).rem_euclid(len) as usize;
        self.audit_selected = 0;
        self.audit_preview_scroll = 0;
    }

    pub fn filtered_audit_entries(&self) -> Vec<&RemoteAuditRecord> {
        let needle = self.query.trim().to_ascii_lowercase();
        let status_filter = self.audit_status_filter();
        self.audit_entries
            .iter()
            .filter(|rec| {
                if let Some(st) = status_filter {
                    let matches_st = if st == "failed" {
                        matches!(rec.status.as_str(), "failed" | "timed_out" | "killed")
                    } else if st == "cancelled" {
                        matches!(rec.status.as_str(), "cancelled" | "ignored")
                    } else {
                        rec.status == st
                    };
                    if !matches_st {
                        return false;
                    }
                }
                if needle.is_empty() {
                    return true;
                }
                rec.verb.to_ascii_lowercase().contains(&needle)
                    || rec.command_text.to_ascii_lowercase().contains(&needle)
                    || rec.status.to_ascii_lowercase().contains(&needle)
                    || rec.response_text.to_ascii_lowercase().contains(&needle)
                    || rec
                        .challenge_code
                        .as_deref()
                        .is_some_and(|c| c.to_ascii_lowercase().contains(&needle))
                    || rec
                        .job_id
                        .as_deref()
                        .is_some_and(|j| j.to_ascii_lowercase().contains(&needle))
                    || rec
                        .conversation_id
                        .as_deref()
                        .is_some_and(|c| c.to_ascii_lowercase().contains(&needle))
                    || rec
                        .trace_steps
                        .iter()
                        .any(|s| s.to_ascii_lowercase().contains(&needle))
            })
            .collect()
    }

    pub fn selected_audit_entry(&self) -> Option<&RemoteAuditRecord> {
        let filtered = self.filtered_audit_entries();
        if filtered.is_empty() {
            None
        } else {
            filtered
                .get(self.audit_selected.min(filtered.len() - 1))
                .copied()
        }
    }

    pub fn move_audit_selection(&mut self, delta: isize) {
        let len = self.filtered_audit_entries().len();
        if len == 0 {
            self.audit_selected = 0;
            return;
        }
        let next = (self.audit_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.audit_selected {
            self.audit_selected = next;
            self.audit_preview_scroll = 0;
        }
    }

    pub fn scroll_audit_preview_up(&mut self, lines: u16) {
        let cur = self.audit_preview_scroll.min(self.audit_preview_max_scroll);
        self.audit_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_audit_preview_down(&mut self, lines: u16) {
        self.audit_preview_scroll = self
            .audit_preview_scroll
            .saturating_add(lines)
            .min(self.audit_preview_max_scroll);
    }

    pub fn contacts_filter_label(&self) -> &'static str {
        CONTACTS_FILTER_TABS
            .get(self.contacts_filter_idx)
            .copied()
            .unwrap_or("All")
    }

    pub fn cycle_contacts_filter(&mut self, delta: isize) {
        let n = CONTACTS_FILTER_TABS.len() as isize;
        self.contacts_filter_idx = ((self.contacts_filter_idx as isize + delta).rem_euclid(n)) as usize;
        self.contacts_selected = 0;
        self.contacts_preview_scroll = 0;
    }

    pub fn is_automated_contact(c: &ContactSummary) -> bool {
        let has_wa = c.channels.iter().any(|ch| ch == "whatsapp");
        let is_self = c.raw_senders.iter().any(|r| r.eq_ignore_ascii_case("Me (Self)"));
        if has_wa || is_self || !c.aliases.is_empty() || c.emails.is_empty() {
            return false;
        }
        c.emails
            .iter()
            .all(|email| omafind_core::db::is_automated_email_address(email))
    }

    pub fn contact_primary_key(c: &ContactSummary) -> String {
        if let Some(em) = c.emails.first() {
            format!("email:{em}")
        } else if let Some(h) = c.handles.first() {
            format!("handle:{h}")
        } else if let Some(r) = c.raw_senders.first() {
            format!("raw:{r}")
        } else {
            format!("name:{}", c.display_name)
        }
    }

    pub fn contact_lookup_token(c: &ContactSummary) -> String {
        c.emails
            .first()
            .or_else(|| c.handles.first())
            .cloned()
            .unwrap_or_else(|| c.display_name.clone())
    }

    pub fn filtered_contacts(&self) -> Vec<&ContactSummary> {
        let q = self.query.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q.split_whitespace().collect();
        let filter_idx = self.contacts_filter_idx;

        self.contacts_list
            .iter()
            .filter(|c| {
                let has_mail = c.channels.iter().any(|ch| ch == "email");
                let has_wa = c.channels.iter().any(|ch| ch == "whatsapp");
                let tab_ok = match filter_idx {
                    1 => !Self::is_automated_contact(c),
                    2 => has_mail,
                    3 => has_wa,
                    4 => c.channels.len() > 1,
                    _ => true,
                };
                if !tab_ok {
                    return false;
                }
                if tokens.is_empty() {
                    return true;
                }
                let disp = c.display_name.to_ascii_lowercase();
                tokens.iter().all(|tok| {
                    disp.contains(tok)
                        || c.emails.iter().any(|e| e.to_ascii_lowercase().contains(tok))
                        || c.handles.iter().any(|h| h.to_ascii_lowercase().contains(tok))
                        || c.aliases.iter().any(|a| a.to_ascii_lowercase().contains(tok))
                        || c.channels.iter().any(|ch| ch.to_ascii_lowercase().contains(tok))
                })
            })
            .collect()
    }

    pub fn selected_contact(&self) -> Option<&ContactSummary> {
        let filtered = self.filtered_contacts();
        if filtered.is_empty() {
            None
        } else {
            filtered
                .get(self.contacts_selected.min(filtered.len() - 1))
                .copied()
        }
    }

    pub fn move_contacts_selection(&mut self, delta: isize) {
        let len = self.filtered_contacts().len();
        if len == 0 {
            self.contacts_selected = 0;
            return;
        }
        let next = (self.contacts_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.contacts_selected {
            self.contacts_selected = next;
            self.contacts_preview_scroll = 0;
        }
    }

    pub fn scroll_contacts_preview_up(&mut self, lines: u16) {
        let cur = self
            .contacts_preview_scroll
            .min(self.contacts_preview_max_scroll);
        self.contacts_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_contacts_preview_down(&mut self, lines: u16) {
        self.contacts_preview_scroll = self
            .contacts_preview_scroll
            .saturating_add(lines)
            .min(self.contacts_preview_max_scroll);
    }

    pub fn cancel_contacts_recent(&mut self) {
        self.contacts_recent_loading = false;
        if let Some(h) = self.contacts_recent_task.take() {
            h.abort();
        }
    }

    pub fn filtered_protocols(&self) -> Vec<&ProtocolSpec> {
        let q = self.query.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.protocols_list
            .iter()
            .filter(|p| {
                if tokens.is_empty() {
                    return true;
                }
                let name = p.name.to_ascii_lowercase();
                let desc = p.description.to_ascii_lowercase();
                let path = p.file_path.to_ascii_lowercase();
                tokens.iter().all(|tok| {
                    name.contains(tok)
                        || desc.contains(tok)
                        || path.contains(tok)
                        || p.triggers.iter().any(|t| t.to_ascii_lowercase().contains(tok))
                        || p.steps.iter().any(|s| {
                            s.id.to_ascii_lowercase().contains(tok)
                                || s.op.as_str().contains(tok)
                        })
                })
            })
            .collect()
    }

    pub fn selected_protocol(&self) -> Option<&ProtocolSpec> {
        let filtered = self.filtered_protocols();
        if filtered.is_empty() {
            None
        } else {
            filtered
                .get(self.protocols_selected.min(filtered.len() - 1))
                .copied()
        }
    }

    pub fn move_protocols_selection(&mut self, delta: isize) {
        let len = self.filtered_protocols().len();
        if len == 0 {
            self.protocols_selected = 0;
            return;
        }
        let next = (self.protocols_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.protocols_selected {
            self.protocols_selected = next;
            self.protocols_preview_scroll = 0;
        }
    }

    pub fn scroll_protocols_preview_up(&mut self, lines: u16) {
        let cur = self
            .protocols_preview_scroll
            .min(self.protocols_preview_max_scroll);
        self.protocols_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_protocols_preview_down(&mut self, lines: u16) {
        self.protocols_preview_scroll = self
            .protocols_preview_scroll
            .saturating_add(lines)
            .min(self.protocols_preview_max_scroll);
    }

    pub fn filtered_memory_facts(&self) -> Vec<&MemoryFactRecord> {
        let q = self.query.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.memory_facts
            .iter()
            .filter(|f| {
                if tokens.is_empty() {
                    return true;
                }
                let ent = f.entity.to_ascii_lowercase();
                let key = f.fact_key.to_ascii_lowercase();
                let val = f.fact_value.to_ascii_lowercase();
                let src = f.source_ref.to_ascii_lowercase();
                tokens
                    .iter()
                    .all(|tok| ent.contains(tok) || key.contains(tok) || val.contains(tok) || src.contains(tok))
            })
            .collect()
    }

    pub fn selected_memory_fact(&self) -> Option<&MemoryFactRecord> {
        let filtered = self.filtered_memory_facts();
        if filtered.is_empty() {
            None
        } else {
            filtered
                .get(self.memory_selected.min(filtered.len() - 1))
                .copied()
        }
    }

    pub fn move_memory_selection(&mut self, delta: isize) {
        let len = self.filtered_memory_facts().len();
        if len == 0 {
            self.memory_selected = 0;
            return;
        }
        let next = (self.memory_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.memory_selected {
            self.memory_selected = next;
            self.memory_preview_scroll = 0;
        }
    }

    pub fn scroll_memory_preview_up(&mut self, lines: u16) {
        let cur = self.memory_preview_scroll.min(self.memory_preview_max_scroll);
        self.memory_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_memory_preview_down(&mut self, lines: u16) {
        self.memory_preview_scroll = self
            .memory_preview_scroll
            .saturating_add(lines)
            .min(self.memory_preview_max_scroll);
    }

    pub fn format_selected_memory_text(&self) -> Option<String> {
        let f = self.selected_memory_fact()?;
        Some(format!(
            "{}: {} = {}\nSource: {} ({})",
            f.entity, f.fact_key, f.fact_value, f.source_ref, f.sensitivity
        ))
    }

    pub fn filtered_brief_items(&self) -> Vec<&BriefItem> {
        let Some(ref brief) = self.daily_brief else {
            return Vec::new();
        };
        let q = self.query.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q.split_whitespace().collect();
        brief
            .all_items()
            .into_iter()
            .filter(|it| {
                if tokens.is_empty() {
                    return true;
                }
                let hay = format!(
                    "{} {} {} {} {}",
                    it.category, it.title, it.subtitle, it.detail, it.badge
                )
                .to_ascii_lowercase();
                tokens.iter().all(|tok| hay.contains(tok))
            })
            .collect()
    }

    pub fn selected_brief_item(&self) -> Option<&BriefItem> {
        let items = self.filtered_brief_items();
        if items.is_empty() {
            None
        } else {
            items.get(self.brief_selected.min(items.len() - 1)).copied()
        }
    }

    pub fn move_brief_selection(&mut self, delta: isize) {
        let len = self.filtered_brief_items().len();
        if len == 0 {
            self.brief_selected = 0;
            return;
        }
        let next = (self.brief_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.brief_selected {
            self.brief_selected = next;
            self.brief_preview_scroll = 0;
        }
    }

    pub fn scroll_brief_preview_up(&mut self, lines: u16) {
        let cur = self.brief_preview_scroll.min(self.brief_preview_max_scroll);
        self.brief_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_brief_preview_down(&mut self, lines: u16) {
        self.brief_preview_scroll = self
            .brief_preview_scroll
            .saturating_add(lines)
            .min(self.brief_preview_max_scroll);
    }

    pub fn format_selected_brief_text(&self) -> Option<String> {
        let it = self.selected_brief_item()?;
        Some(format!(
            "[{}] {} ({})\n{}\n\n{}\nSource: {}",
            it.category, it.title, it.badge, it.subtitle, it.detail, it.source_ref
        ))
    }

    pub fn filtered_desktop_windows(&self) -> Vec<&DesktopWindow> {
        let Some(ref snap) = self.desktop_snapshot else {
            return Vec::new();
        };
        let q = self.query.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q.split_whitespace().collect();
        snap.windows
            .iter()
            .filter(|w| {
                if tokens.is_empty() {
                    return true;
                }
                let cls = w.class.to_ascii_lowercase();
                let title = w.title.to_ascii_lowercase();
                let ws = w.workspace_name.to_ascii_lowercase();
                let addr = w.address.to_ascii_lowercase();
                tokens
                    .iter()
                    .all(|tok| cls.contains(tok) || title.contains(tok) || ws.contains(tok) || addr.contains(tok))
            })
            .collect()
    }

    pub fn selected_desktop_window(&self) -> Option<&DesktopWindow> {
        let filtered = self.filtered_desktop_windows();
        if filtered.is_empty() {
            None
        } else {
            filtered
                .get(self.desktop_selected.min(filtered.len() - 1))
                .copied()
        }
    }

    pub fn move_desktop_selection(&mut self, delta: isize) {
        let len = self.filtered_desktop_windows().len();
        if len == 0 {
            self.desktop_selected = 0;
            return;
        }
        let next = (self.desktop_selected as isize + delta).rem_euclid(len as isize) as usize;
        if next != self.desktop_selected {
            self.desktop_selected = next;
            self.desktop_preview_scroll = 0;
        }
    }

    pub fn scroll_desktop_preview_up(&mut self, lines: u16) {
        let cur = self
            .desktop_preview_scroll
            .min(self.desktop_preview_max_scroll);
        self.desktop_preview_scroll = cur.saturating_sub(lines);
    }

    pub fn scroll_desktop_preview_down(&mut self, lines: u16) {
        self.desktop_preview_scroll = self
            .desktop_preview_scroll
            .saturating_add(lines)
            .min(self.desktop_preview_max_scroll);
    }

    pub fn format_selected_desktop_text(&self) -> Option<String> {
        let w = self.selected_desktop_window()?;
        Some(format!(
            "{} {} — {} (ws {} · {})",
            w.ref_id, w.class, w.title, w.workspace_name, w.address
        ))
    }

    pub fn cancel_audit_watch(&mut self) {
        if let Some(h) = self.audit_watch_task.take() {
            h.abort();
        }
        if let Some(h) = self.contacts_recent_task.take() {
            h.abort();
        }
    }

    pub fn format_transcript_for_handoff(&self) -> String {
        let mut out = String::new();
        for t in self.turns.iter().filter(|t| !t.is_system_note) {
            out.push_str(&format!("User: {}\n", t.query));
            if !t.answer.trim().is_empty() {
                out.push_str(&format!("Assistant ({}):\n{}\n", t.route_label, t.answer.trim()));
            }
            if !t.local_sources.is_empty() {
                out.push_str("Local sources:\n");
                for s in &t.local_sources {
                    out.push_str(&format!("- {}\n", s.label()));
                }
            }
            out.push('\n');
        }
        out
    }

    pub fn insert_char(&mut self, ch: char) {
        let byte_idx = self.char_to_byte_idx(self.cursor_pos);
        self.query.insert(byte_idx, ch);
        self.cursor_pos += 1;
        self.history_nav_idx = None;
        self.slash_selected = 0;
        self.sync_live_ask_row();
    }

    pub fn backspace(&mut self) {
        if self.cursor_pos == 0 {
            return;
        }
        let end = self.char_to_byte_idx(self.cursor_pos);
        let start = self.char_to_byte_idx(self.cursor_pos - 1);
        self.query.replace_range(start..end, "");
        self.cursor_pos -= 1;
        self.history_nav_idx = None;
        self.slash_selected = 0;
        self.sync_live_ask_row();
    }

    pub fn delete_forward(&mut self) {
        let len = self.query.chars().count();
        if self.cursor_pos >= len {
            return;
        }
        let start = self.char_to_byte_idx(self.cursor_pos);
        let end = self.char_to_byte_idx(self.cursor_pos + 1);
        self.query.replace_range(start..end, "");
        self.history_nav_idx = None;
        self.slash_selected = 0;
        self.sync_live_ask_row();
    }

    pub fn move_cursor_left(&mut self) {
        self.cursor_pos = self.cursor_pos.saturating_sub(1);
    }

    pub fn move_cursor_right(&mut self) {
        let max = self.query.chars().count();
        if self.cursor_pos < max {
            self.cursor_pos += 1;
        }
    }

    pub fn move_cursor_home(&mut self) {
        self.cursor_pos = 0;
    }

    pub fn move_cursor_end(&mut self) {
        self.cursor_pos = self.query.chars().count();
    }

    pub fn move_word_left(&mut self) {
        let chars: Vec<char> = self.query.chars().collect();
        let mut pos = self.cursor_pos.min(chars.len());
        while pos > 0 && chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        while pos > 0 && !chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        self.cursor_pos = pos;
    }

    pub fn move_word_right(&mut self) {
        let chars: Vec<char> = self.query.chars().collect();
        let len = chars.len();
        let mut pos = self.cursor_pos.min(len);
        while pos < len && !chars[pos].is_whitespace() {
            pos += 1;
        }
        while pos < len && chars[pos].is_whitespace() {
            pos += 1;
        }
        self.cursor_pos = pos;
    }

    pub fn delete_word_backward(&mut self) {
        if self.cursor_pos == 0 {
            return;
        }
        let end = self.char_to_byte_idx(self.cursor_pos);
        self.move_word_left();
        let start = self.char_to_byte_idx(self.cursor_pos);
        self.query.replace_range(start..end, "");
        self.history_nav_idx = None;
        self.slash_selected = 0;
        if self.query.trim().is_empty() {
            self.recall_expanded = false;
        }
        self.sync_live_ask_row();
    }

    pub fn kill_to_end(&mut self) {
        let start = self.char_to_byte_idx(self.cursor_pos);
        if start < self.query.len() {
            self.query.truncate(start);
            self.history_nav_idx = None;
            self.slash_selected = 0;
            self.sync_live_ask_row();
        }
    }

    pub fn set_query_text(&mut self, text: String) {
        self.query = text;
        self.cursor_pos = self.query.chars().count();
        self.slash_selected = 0;
        if self.query.trim().is_empty() {
            self.recall_expanded = false;
        }
        self.sync_live_ask_row();
    }

    pub fn clear_query(&mut self) {
        self.query.clear();
        self.cursor_pos = 0;
        self.history_nav_idx = None;
        self.slash_selected = 0;
        self.recall_expanded = false;
        self.sync_live_ask_row();
    }

    pub fn record_input_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.input_history.last().map(String::as_str) != Some(trimmed) {
            self.input_history.push(trimmed.to_string());
        }
        self.history_nav_idx = None;
    }

    pub fn recall_prev_history(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let next = match self.history_nav_idx {
            None => self.input_history.len() - 1,
            Some(i) => i.saturating_sub(1),
        };
        self.history_nav_idx = Some(next);
        self.query = self.input_history[next].clone();
        self.cursor_pos = self.query.chars().count();
    }

    pub fn recall_next_history(&mut self) {
        let Some(curr) = self.history_nav_idx else {
            return;
        };
        if curr + 1 >= self.input_history.len() {
            self.history_nav_idx = None;
            self.query.clear();
            self.cursor_pos = 0;
        } else {
            let next = curr + 1;
            self.history_nav_idx = Some(next);
            self.query = self.input_history[next].clone();
            self.cursor_pos = self.query.chars().count();
        }
    }

    /// Synchronously keeps row 0 (`AskAi`) aligned with the live input buffer in Search mode.
    pub fn sync_live_ask_row(&mut self) {
        let trimmed = self.query.trim().to_string();
        self.selected = 0;
        self.confirm_send_draft_id = None;
        if matches!(self.scope, ScopeTab::Drafts | ScopeTab::Apps) || trimmed.starts_with('/') {
            if matches!(self.items.first(), Some(ResultItem::AskAi { .. })) {
                self.items.remove(0);
            }
            return;
        }
        match (self.items.first_mut(), trimmed.is_empty()) {
            (Some(ResultItem::AskAi { query }), false) => {
                *query = trimmed;
            }
            (Some(ResultItem::AskAi { .. }), true) => {
                self.items.remove(0);
            }
            (_, false) => {
                self.items.insert(0, ResultItem::AskAi { query: trimmed });
            }
            (_, true) => {}
        }
    }

    pub fn move_selection(&mut self, delta: isize) {
        if self.items.is_empty() {
            self.selected = 0;
            return;
        }
        let len = self.items.len() as isize;
        let next = (self.selected as isize + delta).rem_euclid(len) as usize;
        self.selected = next;
        self.preview_scroll = 0;
        self.confirm_send_draft_id = None;
    }

    pub fn selected_item(&self) -> Option<&ResultItem> {
        self.items.get(self.selected)
    }

    pub fn non_ask_hits(&self) -> Vec<&ResultItem> {
        self.items
            .iter()
            .filter(|i| !matches!(i, ResultItem::AskAi { .. }))
            .collect()
    }

    pub fn top_app_match(&self) -> Option<&omafind_core::apps::AppMatch> {
        self.items.iter().find_map(|i| match i {
            ResultItem::App(m) => Some(m),
            _ => None,
        })
    }

    pub fn set_items(&mut self, new_items: Vec<ResultItem>) {
        let prev_sel_key = self.selected_item().map(ResultItem::selection_key);
        let prev_preview_key = self.selected_item().map(ResultItem::key);
        self.items = new_items;
        let mut found = false;
        if let Some(target_draft) = self.pending_draft_focus.take() {
            if let Some(idx) = self.items.iter().position(|it| {
                matches!(it, ResultItem::Draft(e) if e.draft.draft_id == target_draft)
            }) {
                self.selected = idx;
                found = true;
            }
        }
        if !found {
            if let Some(ref sk) = prev_sel_key {
                if let Some(idx) = self.items.iter().position(|it| &it.selection_key() == sk) {
                    self.selected = idx;
                    found = true;
                }
            }
        }
        if !found && self.selected >= self.items.len() {
            self.selected = 0;
        }
        let new_preview_key = self.selected_item().map(ResultItem::key);
        if new_preview_key != prev_preview_key {
            self.preview_scroll = 0;
        }
    }

    pub fn cancel_search(&mut self) {
        self.search_in_flight = false;
        if let Some(h) = self.search_task.take() {
            h.abort();
        }
    }

    pub fn cancel_preview(&mut self) {
        if let Some(h) = self.preview_task.take() {
            h.abort();
        }
    }

    pub fn set_preview(&mut self, content: PreviewContent) {
        let had_img = matches!(self.preview, PreviewContent::Image { .. });
        let has_img = matches!(content, PreviewContent::Image { .. });
        self.preview = content;
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.preview_render_cache = None;
        if had_img && !has_img {
            self.sixel_dirty = true;
            self.last_sixel_signature = 0;
        }
    }

    pub fn insert_preview_cache(&mut self, key: String, content: PreviewContent) {
        const MAX_PREVIEW_CACHE: usize = 24;
        if let Some(pos) = self.preview_cache_order.iter().position(|k| k == &key) {
            self.preview_cache_order.remove(pos);
        } else if self.preview_cache_order.len() >= MAX_PREVIEW_CACHE {
            if let Some(evicted) = self.preview_cache_order.pop_front() {
                self.preview_cache.remove(&evicted);
            }
        }
        self.preview_cache_order.push_back(key.clone());
        self.preview_cache.insert(key, content);
    }

    pub fn cancel_ai(&mut self) {
        if let Some(h) = self.ai_task.take() {
            h.abort();
        }
        self.ai_gen += 1;
    }

    pub fn cancel_screen(&mut self) {
        if let Some(h) = self.screen_task.take() {
            h.abort();
        }
        self.screen_gen += 1;
    }

    pub fn abort_all_tasks(&mut self) {
        if let Some(h) = self.search_task.take() {
            h.abort();
        }
        if let Some(h) = self.preview_task.take() {
            h.abort();
        }
        if let Some(h) = self.ai_task.take() {
            h.abort();
        }
        if let Some(h) = self.screen_task.take() {
            h.abort();
        }
        if let Some(h) = self.audit_watch_task.take() {
            h.abort();
        }
        if let Some(h) = self.contacts_recent_task.take() {
            h.abort();
        }
    }

    pub fn clear_selection(&mut self) {
        self.selection = None;
    }

    /// Resolves the best text to copy for `Ctrl+Y` or `/copy [code|all]` across every TUI mode
    /// and split pane (highlighted mouse selection, active preview pane, history preview, latest
    /// answer, code block, full conversation, or observability overlay).
    pub fn copyable_context_text(&self, mode_arg: Option<&str>) -> Option<(String, &'static str)> {
        let arg = mode_arg.map(|s| s.trim().to_ascii_lowercase());

        if arg.is_none() {
            if let Some(sel) = self.selection.filter(|s| s.has_span) {
                let text = extract_selected_text(
                    &self.last_frame_snapshot,
                    sel.anchor,
                    sel.cursor,
                    sel.bounds,
                );
                if !text.trim().is_empty() {
                    return Some((text, "selection"));
                }
            }
        }

        if arg.as_deref() == Some("code") {
            let latest_ans = self
                .turns
                .iter()
                .rev()
                .find(|t| !t.is_system_note && !t.answer.trim().is_empty())
                .map(|t| t.answer.as_str())?;
            let code = extract_last_code_block(latest_ans)?;
            return Some((code, "code block"));
        }

        if arg.as_deref() == Some("all") {
            if self.mode == UiMode::History {
                return self.format_selected_history_text().map(|s| (s, "saved chat"));
            }
            if self.mode == UiMode::Audit {
                return self.format_selected_audit_text().map(|s| (s, "audit entry"));
            }
            if self.mode == UiMode::Contacts {
                return self.format_selected_contact_text().map(|s| (s, "contact"));
            }
            if self.mode == UiMode::Protocols {
                return self.format_selected_protocol_text().map(|s| (s, "protocol TOML"));
            }
            if self.mode == UiMode::Memory {
                return self.format_selected_memory_text().map(|s| (s, "memory fact"));
            }
            if self.mode == UiMode::Desktop {
                return self.format_selected_desktop_text().map(|s| (s, "window info"));
            }
            if self.mode == UiMode::Brief {
                return self.format_selected_brief_text().map(|s| (s, "brief item"));
            }
            let transcript = self.format_active_transcript_text();
            if !transcript.is_empty() {
                return Some((transcript, "conversation"));
            }
        }

        if self.show_observability {
            let mut lines = vec![format!(
                "Daemon: {} (pid {})",
                if self.status.running {
                    "running"
                } else {
                    "offline"
                },
                self.status.pid.unwrap_or(0)
            )];
            if let Some(ref s) = self.status.stats {
                lines.push(format!(
                    "Documents: {} ({} chunks, {} embedded)",
                    s.document_count, s.chunk_count, s.embedded_chunks_count
                ));
                lines.push(format!(
                    "Messages: {} ({} email, {} WhatsApp)",
                    s.message_count, s.email_count, s.whatsapp_count
                ));
                lines.push(format!("Pending drafts: {}", s.pending_drafts_count));
            }
            return Some((lines.join("\n"), "diagnostics"));
        }

        match self.mode {
            UiMode::Search => self
                .format_preview_or_selected_item_text()
                .map(|s| (s, "preview")),
            UiMode::History => self
                .format_selected_history_text()
                .map(|s| (s, "saved chat")),
            UiMode::Audit => self
                .format_selected_audit_text()
                .map(|s| (s, "audit entry")),
            UiMode::Contacts => self
                .format_selected_contact_text()
                .map(|s| (s, "contact")),
            UiMode::Protocols => self
                .format_selected_protocol_text()
                .map(|s| (s, "protocol TOML")),
            UiMode::Memory => self
                .format_selected_memory_text()
                .map(|s| (s, "memory fact")),
            UiMode::Desktop => self
                .format_selected_desktop_text()
                .map(|s| (s, "window info")),
            UiMode::Brief => self
                .format_selected_brief_text()
                .map(|s| (s, "brief item")),
            UiMode::Chat => {
                if self.is_live_recall_open() {
                    if let Some(text) = self.format_preview_or_selected_item_text() {
                        return Some((text, "preview"));
                    }
                }
                if let Some(turn) = self
                    .turns
                    .iter()
                    .rev()
                    .find(|t| !t.answer.trim().is_empty() || t.error.is_some())
                {
                    let body = if !turn.answer.trim().is_empty() {
                        turn.answer.trim().to_string()
                    } else {
                        turn.error.clone().unwrap_or_default()
                    };
                    if !body.is_empty() {
                        return Some((body, "answer"));
                    }
                }
                if !self.query.trim().is_empty() {
                    return Some((self.query.trim().to_string(), "prompt"));
                }
                None
            }
        }
    }

    fn format_active_transcript_text(&self) -> String {
        let mut blocks = Vec::new();
        for t in &self.turns {
            if t.is_system_note {
                continue;
            }
            let mut block = format!("Q: {}", t.query.trim());
            if !t.answer.trim().is_empty() {
                block.push_str("\n\n");
                block.push_str(t.answer.trim());
            } else if let Some(ref err) = t.error {
                block.push_str("\n\nError: ");
                block.push_str(err.trim());
            }
            blocks.push(block);
        }
        blocks.join("\n\n---\n\n")
    }

    fn format_selected_history_text(&self) -> Option<String> {
        let filtered = self.filtered_history_threads();
        let idx = self.history_selected.min(filtered.len().saturating_sub(1));
        let th = filtered.get(idx)?;
        let mut blocks = Vec::new();
        for t in &th.turns {
            blocks.push(format!("Q: {}\n\n{}", t.query.trim(), t.answer.trim()));
        }
        let joined = blocks.join("\n\n---\n\n");
        (!joined.trim().is_empty()).then_some(joined)
    }

    pub fn format_selected_audit_text(&self) -> Option<String> {
        let rec = self.selected_audit_entry()?;
        let mut out = Vec::new();
        let ts = omafind_core::util::format_unix_local(rec.created_at);
        let dur = rec
            .elapsed_ms
            .map(|ms| format!(" · {ms}ms"))
            .unwrap_or_default();
        out.push(format!(
            "[{}] {}  ({}{})",
            rec.status.to_uppercase(),
            rec.verb,
            ts,
            dur
        ));
        out.push(format!("Command: {}", rec.command_text.trim()));
        if let Some(ref code) = rec.challenge_code {
            out.push(format!("Challenge: /ok {code}"));
        }
        if let Some(ref job) = rec.job_id {
            out.push(format!("Job: {job}"));
        }
        if let Some(ref cid) = rec.conversation_id {
            if cid.starts_with("wa-")
                || cid.starts_with("chat-")
                || rec.verb.starts_with("/ask")
            {
                out.push(format!("Chat Session: {cid} (resumable in /history)"));
            } else {
                out.push(format!("Agy Session: agy -r {cid}"));
            }
        }
        if !rec.trace_steps.is_empty() {
            out.push(String::new());
            out.push("Trace:".into());
            for step in &rec.trace_steps {
                out.push(format!("  - {step}"));
            }
        }
        if !rec.response_text.trim().is_empty() {
            out.push(String::new());
            out.push("Response:".into());
            out.push(rec.response_text.trim().to_string());
        }
        Some(out.join("\n"))
    }

    pub fn format_selected_contact_text(&self) -> Option<String> {
        let c = self.selected_contact()?;
        let mut out = vec![c.display_name.clone()];
        if !c.aliases.is_empty() {
            out.push(format!("Aliases: {}", c.aliases.join(", ")));
        }
        if !c.emails.is_empty() {
            out.push(format!("Email: {}", c.emails.join(", ")));
        }
        if !c.handles.is_empty() {
            out.push(format!("WhatsApp: {}", c.handles.join(", ")));
        }
        out.push(format!(
            "Channels: {} · Messages: {}",
            c.channels.join(", "),
            c.message_count
        ));
        if c.last_seen > 0 {
            out.push(format!(
                "Last seen: {}",
                omafind_core::util::format_unix_local(c.last_seen)
            ));
        }
        Some(out.join("\n"))
    }

    pub fn format_selected_protocol_text(&self) -> Option<String> {
        let p = self.selected_protocol()?;
        if let Some(raw) = self.protocols_raw_tomls.get(&p.file_path) {
            if !raw.trim().is_empty() {
                return Some(raw.clone());
            }
        }
        Some(format!(
            "name = \"{}\"\ndescription = \"{}\"\n# path: {}\n",
            p.name, p.description, p.file_path
        ))
    }

    fn format_preview_or_selected_item_text(&self) -> Option<String> {
        match &self.preview {
            PreviewContent::Document { body, .. } if !body.trim().is_empty() => {
                return Some(body.clone());
            }
            PreviewContent::Image {
                path, ocr_text, ..
            } => {
                if !ocr_text.trim().is_empty() {
                    return Some(format!("{path}\n\n{}", ocr_text.trim()));
                }
                return Some(path.clone());
            }
            PreviewContent::Thread {
                title, messages, ..
            } if !messages.is_empty() => {
                let mut out = vec![title.clone()];
                for m in messages {
                    let ts = omafind_core::util::format_unix_local(m.sent_at);
                    out.push(format!("[{ts}] {}: {}", m.sender.trim(), m.body_text.trim()));
                }
                return Some(out.join("\n\n"));
            }
            PreviewContent::Draft(entry) => {
                let d = &entry.draft;
                let mut out = Vec::new();
                if !d.to.is_empty() {
                    out.push(format!("To: {}", d.to.join(", ")));
                }
                if !d.subject.trim().is_empty() {
                    out.push(format!("Subject: {}", d.subject.trim()));
                }
                if !d.body.trim().is_empty() {
                    if !out.is_empty() {
                        out.push(String::new());
                    }
                    out.push(d.body.clone());
                }
                if !out.is_empty() {
                    return Some(out.join("\n"));
                }
            }
            PreviewContent::App(m) => {
                return Some(format!(
                    "{}\n{}\n{}",
                    m.app.name, m.app.id, m.app.exec
                ));
            }
            PreviewContent::Artifact(a) if !a.snippet.trim().is_empty() => {
                return Some(format!("{}\n\n{}", a.title.trim(), a.snippet.trim()));
            }
            PreviewContent::ScreenContext { body, .. } if !body.trim().is_empty() => {
                return Some(body.clone());
            }
            _ => {}
        }

        match self.selected_item()? {
            ResultItem::Document(d) => Some(format!("{}\n{}", d.path, d.snippet.trim())),
            ResultItem::Message(m) => {
                let header = if !m.subject.trim().is_empty() {
                    format!("{} — {}", m.sender.trim(), m.subject.trim())
                } else {
                    format!("{} ({})", m.sender.trim(), m.chat_or_folder.trim())
                };
                Some(format!("{header}\n{}", m.snippet.trim()))
            }
            ResultItem::App(m) => Some(format!("{}\n{}", m.app.name, m.app.exec)),
            ResultItem::Draft(entry) => Some(entry.draft.body.clone()),
            ResultItem::Artifact(a) => Some(format!("{}\n{}", a.title.trim(), a.snippet.trim())),
            ResultItem::AskAi { query } => (!query.trim().is_empty()).then(|| query.clone()),
        }
    }

    pub fn query_byte_idx(&self, char_idx: usize) -> usize {
        self.char_to_byte_idx(char_idx)
    }

    fn char_to_byte_idx(&self, char_idx: usize) -> usize {
        self.query
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.query.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_tab_cycles_cleanly() {
        assert_eq!(ScopeTab::All.next(), ScopeTab::Apps);
        assert_eq!(ScopeTab::Apps.next(), ScopeTab::Docs);
        assert_eq!(ScopeTab::Drafts.next(), ScopeTab::All);
        assert_eq!(ScopeTab::All.prev(), ScopeTab::Drafts);
    }

    #[test]
    fn query_edit_and_selection_wrap() {
        let mut st = AppState::new(TuiLaunchOptions::default());
        st.insert_char('h');
        st.insert_char('i');
        assert_eq!(st.query, "hi");
        st.backspace();
        assert_eq!(st.query, "h");

        st.set_items(vec![
            ResultItem::AskAi { query: "h".into() },
            ResultItem::AskAi { query: "x".into() },
        ]);
        st.move_selection(-1);
        assert_eq!(st.selected, 1);
        st.move_selection(1);
        assert_eq!(st.selected, 0);
    }

    #[test]
    fn sync_live_ask_row_keeps_row_zero_fresh_and_resets_selection() {
        let mut st = AppState::new(TuiLaunchOptions::default());
        st.set_items(vec![
            ResultItem::AskAi {
                query: "first president".into(),
            },
            ResultItem::AskAi {
                query: "other".into(),
            },
        ]);
        st.selected = 1;

        st.clear_query();
        assert!(st.query.is_empty());
        assert_eq!(st.selected, 0);

        for ch in "lattice paper".chars() {
            st.insert_char(ch);
        }
        assert_eq!(st.selected, 0);
        match st.selected_item() {
            Some(ResultItem::AskAi { query }) => assert_eq!(query, "lattice paper"),
            other => panic!("expected AskAi row 0, got {other:?}"),
        }
    }

    #[test]
    fn slash_command_filtering_and_history_recall_work() {
        let mut st = AppState::new(TuiLaunchOptions::default());
        st.set_query_text("/dr".into());
        let matches = st.matching_slash_commands();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].0, "/drafts");

        st.record_input_history("first question");
        st.record_input_history("second question");
        st.clear_query();
        st.recall_prev_history();
        assert_eq!(st.query, "second question");
        st.recall_prev_history();
        assert_eq!(st.query, "first question");
        st.recall_next_history();
        assert_eq!(st.query, "second question");
        st.recall_next_history();
        assert!(st.query.is_empty());
    }

    #[test]
    fn persisted_chat_thread_roundtrips_plan_steps_and_handles_legacy_json() {
        use omafind_core::agent::{PlanStepStatus, PlanStepView};
        let mut st = AppState::new(TuiLaunchOptions::default());
        let mut turn = ChatTurn::pending(1, "Compare my KIRAN email and online eligibility".into());
        turn.streaming = false;
        turn.answer = "Verified against official Merck Access Program.".into();
        turn.route_label = "hybrid · split-synthesis".into();
        turn.model_label = "qwen2.5:3b (plan: neon-low)".into();
        turn.tool_steps = vec![ToolStep {
            id: 1,
            tool: "search_local".into(),
            arg: "KIRAN".into(),
            summary: Some("6 msg · 0 doc".into()),
            elapsed_ms: Some(18),
            ok: true,
        }];
        turn.plan = Some(PlanSnapshot {
            planner_label: "neon-low".into(),
            zero_pii: true,
            intent_label: "web verify".into(),
            compile_ms: Some(4120),
            compiling: false,
            steps: vec![
                PlanStepView {
                    id: "s1".into(),
                    label: "Find latest KIRAN email".into(),
                    tool: "search_messages".into(),
                    depends_on: vec![],
                    status: PlanStepStatus::Completed,
                    summary: Some("6 message(s)".into()),
                    elapsed_ms: Some(120),
                },
                PlanStepView {
                    id: "s2".into(),
                    label: "Verify eligibility online".into(),
                    tool: "search_web".into(),
                    depends_on: vec!["s1".into()],
                    status: PlanStepStatus::Completed,
                    summary: Some("5 web result(s)".into()),
                    elapsed_ms: Some(1400),
                },
            ],
            blueprint: vec!["Compare email facts against online eligibility.".into()],
            synth_model: "qwen2.5:3b".into(),
            synth_status: PlanStepStatus::Completed,
            synth_ms: Some(4200),
            fallback_note: Some("neon-low quota exhausted".into()),
        });
        st.turns.push(turn);

        let persisted = st.build_persisted_chat_thread().expect("persisted thread");
        assert!(persisted.matches_filter("verify eligibility online"));
        let json = serde_json::to_string(&persisted).expect("serialize thread");
        let decoded: PersistedChatThread = serde_json::from_str(&json).expect("deserialize thread");

        let mut restored = AppState::new(TuiLaunchOptions::default());
        restored.load_chat_thread(&decoded);
        let plan = restored.turns[0]
            .plan
            .as_ref()
            .expect("restored plan snapshot");
        assert_eq!(plan.planner_label, "neon-low");
        assert_eq!(plan.fallback_note.as_deref(), Some("neon-low quota exhausted"));
        assert_eq!(plan.compile_ms, Some(4120));
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].depends_on, vec!["s1"]);
        assert_eq!(plan.blueprint.len(), 1);
        assert!(!plan.compiling);
        assert_eq!(restored.turns[0].tool_steps.len(), 1);
        assert_eq!(restored.turns[0].tool_steps[0].tool, "search_local");

        // Legacy saved chat JSON without `plan` or `toolSteps` keys must still deserialize cleanly.
        let legacy_json = r#"{"id":"chat-old","title":"Old","updatedAt":1700000000,"turns":[{"query":"hi","answer":"hello"}]}"#;
        let legacy: PersistedChatThread =
            serde_json::from_str(legacy_json).expect("deserialize legacy");
        assert!(legacy.turns[0].plan.is_none());
        assert!(legacy.turns[0].tool_steps.is_empty());
    }

    #[test]
    fn copyable_context_text_covers_split_panes_history_answers_and_code_blocks() {
        let mut st = AppState::new(TuiLaunchOptions::default());

        // 1. Chat mode: latest answer & `/copy code`
        let mut turn = ChatTurn::pending(1, "How to check status?".into());
        turn.streaming = false;
        turn.answer = "Run this:\n```bash\nsystemctl --user status omafind-d\n```".into();
        st.turns.push(turn);
        let (ans, lbl) = st.copyable_context_text(None).expect("chat answer");
        assert_eq!(lbl, "answer");
        assert!(ans.contains("systemctl --user status omafind-d"));
        let (code, code_lbl) = st.copyable_context_text(Some("code")).expect("code block");
        assert_eq!(code_lbl, "code block");
        assert_eq!(code, "systemctl --user status omafind-d");

        // 2. Search split pane: right preview Document & Thread
        st.mode = UiMode::Search;
        st.preview = PreviewContent::Document {
            path: "/tmp/readme.md".into(),
            title: "readme.md".into(),
            sensitivity: "workspace".into(),
            start_line: 1,
            end_line: 5,
            total_lines: 5,
            body: "Full document preview body".into(),
        };
        let (doc_txt, doc_lbl) = st.copyable_context_text(None).expect("doc preview");
        assert_eq!(doc_lbl, "preview");
        assert_eq!(doc_txt, "Full document preview body");

        // 3. History split pane: selected saved conversation
        st.mode = UiMode::History;
        st.history_threads = vec![PersistedChatThread {
            id: "c1".into(),
            title: "Saved Chat".into(),
            updated_at: 1_700_000_000_000,
            turns: vec![PersistedChatTurn {
                query: "hello".into(),
                answer: "world".into(),
                route_label: "local".into(),
                model_label: "qwen2.5:3b".into(),
                elapsed_ms: Some(50),
                local_sources: vec![],
                web_sources: vec![],
                tool_steps: vec![],
                plan: None,
                local_images: vec![],
            }],
            memory: None,
            search_blob_lower: String::new(),
        }];
        let (hist_txt, hist_lbl) = st.copyable_context_text(None).expect("history preview");
        assert_eq!(hist_lbl, "saved chat");
        assert!(hist_txt.contains("Q: hello"));
        assert!(hist_txt.contains("world"));
    }

    #[test]
    fn visible_answer_hides_inline_draft_while_streaming_and_active_turn_survives_system_notes() {
        let mut st = AppState::new(TuiLaunchOptions::default());
        let mut turn = ChatTurn::pending(1, "draft reply".into());
        turn.answer = "Prepared reply.\n<omafind_draft>{\"to\":[\"a@b.com\"]}</omafind_draft>".into();
        turn.revealed_bytes = turn.answer.len();
        assert_eq!(turn.visible_answer(), "Prepared reply.\n");

        st.turns.push(turn);
        st.turns.push(ChatTurn::system_note("Notice", "Background update"));
        assert!(st.is_ai_streaming());
        assert_eq!(st.active_streaming_turn().map(|t| t.gen), Some(1));

        // Once generation finishes (even if smooth reveal hasn't finished), persistence includes the turn.
        st.active_streaming_turn_mut().unwrap().generation_finished = true;
        let persisted = st.build_persisted_chat_thread().expect("persisted thread");
        assert_eq!(persisted.turns.len(), 1);
    }
}
