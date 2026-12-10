//! Pure TUI state model supporting conversational Claude Code / `agy`-style Chat mode
//! plus a toggleable live Search & Drafts split-pane drawer.

use crate::theme::ThemePalette;
use omafind_core::agent::ConversationMemory;
use omafind_core::ai::WebSource;
use omafind_core::db::{ArtifactHit, DocumentHit, DraftRecord, IndexStats, MessageHit, MessageRecord};
use omafind_core::ipc::PendingApprovalEntry;
use omafind_core::ollama::OllamaHealth;
use ratatui::layout::Rect;
use serde::{Deserialize, Serialize};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, Default)]
pub struct LayoutRegions {
    pub transcript: Rect,
    pub recall_list: Rect,
    pub recall_preview: Rect,
    pub search_list: Rect,
    pub search_preview: Rect,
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
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScopeTab {
    #[default]
    All,
    Docs,
    Mail,
    WhatsApp,
    Drafts,
}

impl ScopeTab {
    pub const ALL: [ScopeTab; 5] = [
        Self::All,
        Self::Docs,
        Self::Mail,
        Self::WhatsApp,
        Self::Drafts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Docs => "Docs",
            Self::Mail => "Mail",
            Self::WhatsApp => "WA",
            Self::Drafts => "Drafts",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::All => Self::Docs,
            Self::Docs => Self::Mail,
            Self::Mail => Self::WhatsApp,
            Self::WhatsApp => Self::Drafts,
            Self::Drafts => Self::All,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::All => Self::Drafts,
            Self::Docs => Self::All,
            Self::Mail => Self::Docs,
            Self::WhatsApp => Self::Mail,
            Self::Drafts => Self::WhatsApp,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ResultItem {
    AskAi { query: String },
    Draft(PendingApprovalEntry),
    Document(DocumentHit),
    Message(MessageHit),
    Artifact(ArtifactHit),
}

impl ResultItem {
    pub fn key(&self) -> String {
        match self {
            Self::AskAi { query } => format!("ask:{query}"),
            Self::Draft(e) => format!("draft:{}", e.draft.draft_id),
            Self::Document(d) => format!("doc:{}", d.path),
            Self::Message(m) => format!("msg:{}", m.thread_id),
            Self::Artifact(a) => format!("art:{}", a.id),
        }
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::AskAi { query } => format!("Ask: {query}"),
            Self::Draft(e) => format!("Draft: {}", e.draft.subject),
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
    Thread {
        thread_id: String,
        connector: String,
        title: String,
        messages: Vec<MessageRecord>,
    },
    Draft(PendingApprovalEntry),
    Artifact(ArtifactHit),
    ScreenContext {
        label: String,
        body: String,
    },
    Error(String),
}

/// One live tool execution step rendered inline above an assistant turn (Claude Code / `agy` style).
#[derive(Debug, Clone)]
pub struct ToolStep {
    pub id: usize,
    pub tool: String,
    pub arg: String,
    pub summary: Option<String>,
    pub elapsed_ms: Option<u64>,
    pub ok: bool,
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
    pub answer: String,
    pub local_sources: Vec<String>,
    pub web_sources: Vec<WebSource>,
    pub created_draft: Option<DraftRecord>,
    pub elapsed_ms: Option<u64>,
    pub error: Option<String>,
    pub is_system_note: bool,
}

impl ChatTurn {
    pub fn pending(gen: u64, query: String) -> Self {
        Self {
            gen,
            query,
            route_label: "searching".into(),
            model_label: String::new(),
            streaming: true,
            started_at: Some(Instant::now()),
            tool_steps: Vec::new(),
            answer: String::new(),
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            created_draft: None,
            elapsed_ms: None,
            error: None,
            is_system_note: false,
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
            answer: body.into(),
            local_sources: Vec::new(),
            web_sources: Vec::new(),
            created_draft: None,
            elapsed_ms: None,
            error: None,
            is_system_note: true,
        }
    }
}

/// Serializable snapshot of one completed conversational turn stored in SQLCipher `chat_threads`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedChatTurn {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub route_label: String,
    #[serde(default)]
    pub model_label: String,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub local_sources: Vec<String>,
    #[serde(default)]
    pub web_sources: Vec<WebSource>,
}

/// Serializable conversation session persisted in encrypted SQLCipher `chat_threads`
/// (backward-compatible with older migrated chat JSON rows).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedChatThread {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub turns: Vec<PersistedChatTurn>,
    #[serde(default)]
    pub memory: Option<ConversationMemory>,
}

impl PersistedChatThread {
    pub fn updated_secs(&self) -> i64 {
        if self.updated_at > 10_000_000_000 {
            self.updated_at / 1000
        } else {
            self.updated_at
        }
    }

    pub fn matches_filter(&self, filter_lower: &str) -> bool {
        if filter_lower.is_empty() {
            return true;
        }
        if self.title.to_ascii_lowercase().contains(filter_lower) {
            return true;
        }
        self.turns.iter().any(|t| {
            t.query.to_ascii_lowercase().contains(filter_lower)
                || t.answer.to_ascii_lowercase().contains(filter_lower)
        })
    }
}

pub fn new_chat_session_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("chat-{ms}")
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
    pub whatsapp_enabled: bool,
    pub ollama: Option<OllamaHealth>,
    pub has_cloud_key: bool,
    pub has_tavily_key: bool,
    pub ai_provider_label: String,
}

#[derive(Debug, Clone)]
pub enum AppAction {
    None,
    Quit,
    EditDraftInEditor(Box<DraftRecord>),
    HandoffAgy {
        query: String,
        transcript: String,
        screen_context: Option<String>,
    },
}

pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/history", "Browse, search, resume, or delete previous chats (/history [q])"),
    ("/screen", "Capture screen behind omafind (/screen [region|clear|question])"),
    ("/search", "Browse docs, mail, WhatsApp & drafts (Ctrl+F)"),
    ("/contacts", "Search unified contacts across Email, WhatsApp & aliases"),
    ("/docs", "Search indexed local documents & PDFs"),
    ("/mail", "Search synced IMAP emails"),
    ("/wa", "Search synced WhatsApp messages"),
    ("/drafts", "Review, edit ($EDITOR), or send pending email drafts"),
    ("/deep", "Ask with full LLM reasoning (bypass zero-LLM fast-path)"),
    ("/roots", "List, add, or remove indexed folders (/roots add ~/path)"),
    ("/reindex", "Rescan local folders into FTS5 index now"),
    ("/stats", "Open observability & health inspector (Ctrl+O)"),
    ("/agy", "Hand off full session context to Antigravity CLI (Ctrl+G)"),
    ("/new", "Start a fresh conversation and reset working memory"),
    ("/clear", "Clear conversation transcript and working memory"),
    ("/help", "Show all commands and keyboard shortcuts"),
    ("/quit", "Exit omafind"),
];

pub struct AppState {
    pub theme: ThemePalette,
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
    pub chat_scroll: u16,
    pub chat_max_scroll: u16,
    pub chat_auto_scroll: bool,

    // Previous Chats browser (`UiMode::History`)
    pub history_threads: Vec<PersistedChatThread>,
    pub history_loaded: bool,
    pub history_selected: usize,
    pub history_preview_scroll: u16,
    pub history_preview_max_scroll: u16,

    // Live Recall Peek Strip + expandable split drawer (Tab to expand, Esc to fold)
    pub recall_expanded: bool,
    pub scope: ScopeTab,
    pub items: Vec<ResultItem>,
    pub selected: usize,
    pub preview: PreviewContent,
    pub preview_scroll: u16,
    pub preview_max_scroll: u16,
    pub preview_key: Option<String>,
    pub last_layout: LayoutRegions,

    // Shared telemetry, screen context, and background task handles
    pub show_observability: bool,
    pub status: DaemonStatusSnapshot,
    pub status_banner: Option<String>,
    pub last_search_ms: Option<u64>,
    pub screen_context_text: Option<String>,
    pub screen_window_label: Option<String>,
    pub search_gen: u64,
    pub search_dirty_at: Option<Instant>,
    pub ai_gen: u64,
    pub search_task: Option<tokio::task::JoinHandle<()>>,
    pub preview_task: Option<tokio::task::JoinHandle<()>>,
    pub ai_task: Option<tokio::task::JoinHandle<()>>,
    pub pending_draft_focus: Option<String>,
    pub confirm_send_draft_id: Option<String>,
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
        let mode = if opts.focus_draft_id.is_some() || opts.initial_scope == ScopeTab::Drafts {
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

        Self {
            theme: ThemePalette::load_live(),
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
            chat_scroll: 0,
            chat_max_scroll: 0,
            chat_auto_scroll: true,
            history_threads: Vec::new(),
            history_loaded: false,
            history_selected: 0,
            history_preview_scroll: 0,
            history_preview_max_scroll: 0,
            recall_expanded: false,
            scope: opts.initial_scope,
            items: Vec::new(),
            selected: 0,
            preview,
            preview_scroll: 0,
            preview_max_scroll: 0,
            preview_key: None,
            last_layout: LayoutRegions::default(),
            show_observability: false,
            status: DaemonStatusSnapshot::default(),
            status_banner: None,
            last_search_ms: None,
            screen_context_text: opts.screen_context_text,
            screen_window_label: opts.screen_window_label,
            search_gen: 0,
            search_dirty_at: None,
            ai_gen: 0,
            search_task: None,
            preview_task: None,
            ai_task: None,
            pending_draft_focus: opts.focus_draft_id,
            confirm_send_draft_id: None,
        }
    }

    pub fn is_ai_streaming(&self) -> bool {
        self.turns.last().is_some_and(|t| t.streaming)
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

    pub fn completed_history_pairs(&self) -> Vec<(String, String)> {
        self.turns
            .iter()
            .filter(|t| !t.is_system_note && !t.streaming && t.error.is_none() && !t.answer.trim().is_empty())
            .map(|t| (t.query.clone(), t.answer.clone()))
            .collect()
    }

    pub fn build_persisted_chat_thread(&self) -> Option<PersistedChatThread> {
        let turns: Vec<PersistedChatTurn> = self
            .turns
            .iter()
            .filter(|t| {
                !t.is_system_note
                    && !t.streaming
                    && t.error.is_none()
                    && !t.answer.trim().is_empty()
            })
            .map(|t| PersistedChatTurn {
                query: t.query.clone(),
                answer: t.answer.clone(),
                route_label: t.route_label.clone(),
                model_label: t.model_label.clone(),
                elapsed_ms: t.elapsed_ms,
                local_sources: t.local_sources.clone(),
                web_sources: t.web_sources.clone(),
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
        Some(PersistedChatThread {
            id: self.chat_id.clone(),
            title: if title.is_empty() {
                "Untitled Chat".into()
            } else {
                title
            },
            updated_at: now_unix_ms(),
            turns,
            memory: Some(self.memory.clone()),
        })
    }

    pub fn load_chat_thread(&mut self, thread: &PersistedChatThread) {
        self.cancel_ai();
        self.chat_id = thread.id.clone();
        self.turns = thread
            .turns
            .iter()
            .enumerate()
            .map(|(i, pt)| ChatTurn {
                gen: (i + 1) as u64,
                query: pt.query.clone(),
                route_label: if pt.route_label.is_empty() {
                    "saved".into()
                } else {
                    pt.route_label.clone()
                },
                model_label: pt.model_label.clone(),
                streaming: false,
                started_at: None,
                tool_steps: Vec::new(),
                answer: pt.answer.clone(),
                local_sources: pt.local_sources.clone(),
                web_sources: pt.web_sources.clone(),
                created_draft: None,
                elapsed_ms: pt.elapsed_ms,
                error: None,
                is_system_note: false,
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
                    out.push_str(&format!("- {s}\n"));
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
        if self.scope == ScopeTab::Drafts || trimmed.starts_with('/') {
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

    pub fn set_items(&mut self, new_items: Vec<ResultItem>) {
        let prev_key = self.selected_item().map(ResultItem::key);
        self.items = new_items;
        if let Some(target_draft) = self.pending_draft_focus.take() {
            if let Some(idx) = self.items.iter().position(|it| {
                matches!(it, ResultItem::Draft(e) if e.draft.draft_id == target_draft)
            }) {
                self.selected = idx;
                return;
            }
        }
        if let Some(pk) = prev_key {
            if let Some(idx) = self.items.iter().position(|it| it.key() == pk) {
                self.selected = idx;
                return;
            }
        }
        if self.selected >= self.items.len() {
            self.selected = 0;
        }
    }

    pub fn cancel_search(&mut self) {
        if let Some(h) = self.search_task.take() {
            h.abort();
        }
    }

    pub fn cancel_preview(&mut self) {
        if let Some(h) = self.preview_task.take() {
            h.abort();
        }
    }

    pub fn cancel_ai(&mut self) {
        if let Some(h) = self.ai_task.take() {
            h.abort();
        }
        self.ai_gen += 1;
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
        assert_eq!(ScopeTab::All.next(), ScopeTab::Docs);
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
}
