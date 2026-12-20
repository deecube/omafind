//! Warm, air-gapped blind cloud planner worker (`agy` / Gemini 4 Neon) with a secondary cloud
//! fallback model (default Claude Opus 5.5 Low via `agy`) for quota/rate-limit/provider failures,
//! and automatic local Ollama fallback as the final tier.
//!
//! Privacy invariants:
//! - Only pseudonymized placeholder queries (`[PERSON_1]`, `[GROUP_1]`, `[USER_TEXT_1]`, ...) ever reach `agy`
//!   (the fallback model receives the byte-identical blind prompt; nothing is re-sanitized or widened).
//! - `agy` runs in an empty `0700` sandbox directory with `--mode plan --disable-slash-commands`.
//! - Any attempted tool call inside `step_update` immediately aborts the cloud turn, kills the
//!   worker session, and falls back to local Ollama (never retried on another cloud model).
//! - Re-hydration happens strictly on-device inside `omafind-d` before returning `ExecutionPlan`.

use crate::state::DaemonState;
use omafind_core::audit::append_audit;
use omafind_core::config::{PlannerConfig, PlannerMode};
use omafind_core::paths::{ensure_secure_dir, home_dir, runtime_dir};
use omafind_core::planner::{
    build_blind_planner_prompt, compile_deterministic_plan, execution_plan_from_local_query_plan,
    parse_and_validate_execution_plan, plan_query_local, pseudonymize_for_cloud_planner,
    ExecutionPlan,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;

pub fn find_agy_binary() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("agy");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    [
        PathBuf::from("/usr/bin/agy"),
        home_dir()
            .join(".gemini")
            .join("antigravity-cli")
            .join("bin")
            .join("agy"),
        home_dir().join(".local").join("bin").join("agy"),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

struct WarmAgySession {
    model: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    turns: usize,
    last_used: Instant,
}

impl WarmAgySession {
    async fn kill_quietly(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.child.id().filter(|&p| p > 1) {
            unsafe {
                let _ = libc::kill(-(pid as i32), libc::SIGKILL);
            }
        }
        let _ = self.child.kill().await;
        let _ = tokio::time::timeout(Duration::from_millis(300), self.child.wait()).await;
    }
}

/// Typed failure of a single blind planning turn, so the worker can decide deterministically
/// whether a secondary cloud model may be tried (provider failures) or not (safety/latency).
#[derive(Debug)]
enum PlanTurnError {
    /// `agy` binary could not be launched — a different model would fail identically.
    Spawn(String),
    /// Tool-call tripwire fired: treat as a safety signal and go strictly local.
    SafetyAbort(String),
    /// Turn exceeded `timeout_secs`: retrying another cloud model would double user latency.
    Timeout(String),
    /// Provider/model-level failure (quota exhausted, rate-limited, model unavailable, crashed
    /// stream, empty/non-SUCCESS result) — eligible for the secondary cloud model.
    Provider(String),
}

impl PlanTurnError {
    fn message(&self) -> &str {
        match self {
            Self::Spawn(m) | Self::SafetyAbort(m) | Self::Timeout(m) | Self::Provider(m) => m,
        }
    }
}

/// Heuristically detects usage-quota / rate-limit / capacity exhaustion in provider error text.
fn is_quota_error(msg: &str) -> bool {
    let l = msg.to_ascii_lowercase();
    [
        "quota",
        "resource_exhausted",
        "resource exhausted",
        "rate limit",
        "rate-limit",
        "ratelimit",
        "too many requests",
        "429",
        "usage limit",
        "limit reached",
        "limit exceeded",
        "exhausted",
        "out of credits",
        "insufficient credits",
        "capacity",
        "overloaded",
    ]
    .iter()
    .any(|needle| l.contains(needle))
}

/// Describes a secondary-model planning turn so callers can surface it in audit logs and UIs.
#[derive(Debug, Clone)]
pub struct PlannerFallback {
    /// Primary model slug that was skipped or failed (e.g. `gemini-4-neon-low`).
    pub from_model: String,
    /// `quota` | `cooldown` | `unavailable`.
    pub kind: &'static str,
    /// Truncated provider error text (audit only; never shown verbatim in chat UIs).
    pub detail: String,
}

pub struct AgyPlannerWorker {
    fast_session: AsyncMutex<Option<WarmAgySession>>,
    deep_session: AsyncMutex<Option<WarmAgySession>>,
    fallback_session: AsyncMutex<Option<WarmAgySession>>,
    /// Live warm-session PIDs tracked outside the async turn mutexes so `shutdown()` can kill
    /// active process groups immediately without deadlocking on an in-flight planning turn.
    active_pids: StdMutex<std::collections::HashSet<u32>>,
    /// Primary models currently in quota cooldown (`model -> skip until`).
    exhausted_until: StdMutex<HashMap<String, Instant>>,
    /// Account-compatible substitutes auto-discovered when `agy` rejects a model with
    /// `Available models: ...` (e.g. switching Google accounts): `configured_model -> (override_model, expires_at)`.
    account_overrides: StdMutex<HashMap<String, (String, Instant)>>,
}

impl Default for AgyPlannerWorker {
    fn default() -> Self {
        Self::new()
    }
}

const OVERRIDE_KV_PREFIX: &str = "agy_planner_override:";

impl AgyPlannerWorker {
    pub fn new() -> Self {
        Self {
            fast_session: AsyncMutex::new(None),
            deep_session: AsyncMutex::new(None),
            fallback_session: AsyncMutex::new(None),
            active_pids: StdMutex::new(std::collections::HashSet::new()),
            exhausted_until: StdMutex::new(HashMap::new()),
            account_overrides: StdMutex::new(HashMap::new()),
        }
    }

    fn register_pid(&self, sess: &WarmAgySession) {
        if let Some(pid) = sess.child.id().filter(|&p| p > 1) {
            if let Ok(mut set) = self.active_pids.lock() {
                set.insert(pid);
            }
        }
    }

    fn unregister_pid(&self, sess: &WarmAgySession) {
        if let Some(pid) = sess.child.id() {
            if let Ok(mut set) = self.active_pids.lock() {
                set.remove(&pid);
            }
        }
    }

    pub async fn shutdown(&self) {
        // 1. Immediately SIGKILL every tracked `agy` process group without waiting on turn mutexes,
        //    so an in-flight turn unblocks instantly instead of deadlocking shutdown.
        let pids: Vec<u32> = self
            .active_pids
            .lock()
            .map(|mut s| s.drain().collect())
            .unwrap_or_default();
        #[cfg(unix)]
        for pid in pids {
            if pid > 1 {
                unsafe {
                    let _ = libc::kill(-(pid as i32), libc::SIGKILL);
                }
            }
        }
        // 2. Reap any idle or newly-unblocked session handles concurrently under a short budget.
        async fn reap_slot(slot: &AsyncMutex<Option<WarmAgySession>>) {
            if let Ok(mut guard) =
                tokio::time::timeout(Duration::from_millis(400), slot.lock()).await
            {
                if let Some(mut sess) = guard.take() {
                    sess.kill_quietly().await;
                }
            }
        }
        tokio::join!(
            reap_slot(&self.fast_session),
            reap_slot(&self.deep_session),
            reap_slot(&self.fallback_session),
        );
    }

    fn is_in_cooldown(&self, model: &str) -> bool {
        let Ok(mut map) = self.exhausted_until.lock() else {
            return false;
        };
        match map.get(model) {
            Some(until) if Instant::now() < *until => true,
            Some(_) => {
                map.remove(model);
                false
            }
            None => false,
        }
    }

    fn mark_exhausted(&self, model: &str, cooldown: Duration) {
        if let Ok(mut map) = self.exhausted_until.lock() {
            map.insert(model.to_string(), Instant::now() + cooldown);
        }
    }

    fn active_override(&self, model: &str) -> Option<String> {
        let mut map = self.account_overrides.lock().ok()?;
        match map.get(model) {
            Some((resolved, until)) if Instant::now() < *until => Some(resolved.clone()),
            Some(_) => {
                map.remove(model);
                None
            }
            None => None,
        }
    }

    fn set_override(&self, configured: &str, resolved: &str, ttl: Duration) {
        if let Ok(mut map) = self.account_overrides.lock() {
            map.insert(
                configured.to_string(),
                (resolved.to_string(), Instant::now() + ttl),
            );
        }
    }

    fn clear_override(&self, configured: &str) {
        if let Ok(mut map) = self.account_overrides.lock() {
            map.remove(configured);
        }
    }

    /// Loads any previously discovered account-model overrides from SQLCipher `kv_state` so
    /// `prewarm_if_enabled()` spawns the actual working model immediately after daemon restart
    /// instead of wasting a cold fail+fallback cycle. Honors persisted timestamps so stale
    /// overrides expire cleanly instead of sticking across restarts forever.
    pub fn load_persisted_overrides(&self, db: &omafind_core::db::IndexDb, cfg: &PlannerConfig) {
        let ttl_secs = cfg.quota_cooldown_secs.clamp(1800, 86_400);
        let now = omafind_core::util::unix_secs();
        for configured in [cfg.fast_model.trim(), cfg.model.trim()] {
            if configured.is_empty() {
                continue;
            }
            let key = format!("{OVERRIDE_KV_PREFIX}{configured}");
            if let Ok(Some(raw)) = db.get_kv(&key) {
                let raw_t = raw.trim();
                if raw_t.is_empty() {
                    continue;
                }
                let (resolved, remaining_secs) = match raw_t.rsplit_once('|') {
                    Some((m, ts_s)) => match ts_s.parse::<i64>() {
                        Ok(saved_ts) => {
                            let age = now.saturating_sub(saved_ts).max(0) as u64;
                            if age >= ttl_secs {
                                continue;
                            }
                            (m.trim(), ttl_secs.saturating_sub(age))
                        }
                        Err(_) => (raw_t, ttl_secs),
                    },
                    None => (raw_t, ttl_secs),
                };
                if !resolved.is_empty() && !resolved.eq_ignore_ascii_case(configured) {
                    self.set_override(configured, resolved, Duration::from_secs(remaining_secs.max(60)));
                }
            }
        }
    }

    /// Pre-spawns the fast `agy` language-server session in the background after daemon startup
    /// so the user's very first planned query skips the ~6s cold-start penalty. Honors any
    /// persisted `account_override` or quota cooldown so we never pre-warm an invalid model.
    pub async fn prewarm_if_enabled(&self, cfg: &PlannerConfig) {
        if !matches!(cfg.mode, PlannerMode::Adaptive | PlannerMode::Always) {
            return;
        }
        let Some(agy_bin) = find_agy_binary() else {
            return;
        };
        let fast = cfg.fast_model.trim();
        let fallback = cfg.fallback_model.trim();
        let (slot, model) = if let Some(alt) = self.active_override(fast) {
            (&self.fallback_session, alt)
        } else if !fast.is_empty() && self.is_in_cooldown(fast) && !fallback.is_empty() {
            (&self.fallback_session, fallback.to_string())
        } else {
            (&self.fast_session, fast.to_string())
        };
        if model.is_empty() {
            return;
        }
        let mut guard = slot.lock().await;
        if guard.is_none() {
            if let Ok(fresh) = spawn_warm_session(&agy_bin, &model) {
                self.register_pid(&fresh);
                *guard = Some(fresh);
            }
        }
    }

    /// Reaps any idle warm `agy` worker that has exceeded `idle_ttl_secs` without stalling on busy slots.
    pub async fn reap_if_idle(&self, idle_ttl_secs: u64) {
        let ttl = Duration::from_secs(idle_ttl_secs.max(60));
        for slot in [&self.fast_session, &self.deep_session, &self.fallback_session] {
            let Ok(mut guard) = slot.try_lock() else {
                continue;
            };
            let expired = guard
                .as_ref()
                .is_some_and(|s| s.last_used.elapsed() >= ttl);
            if expired {
                if let Some(mut sess) = guard.take() {
                    self.unregister_pid(&sess);
                    sess.kill_quietly().await;
                }
            }
        }
    }

    /// Predicts (without any network call) which model the next blind plan will use, so UIs can
    /// label the live Plan card truthfully: `(model, Some((bypassed_primary, kind)))`.
    pub fn predicted_route(
        &self,
        cfg: &PlannerConfig,
        deep_plan: bool,
    ) -> (String, Option<(String, &'static str)>) {
        let primary = primary_model(cfg, deep_plan);
        if let Some(alt) = self.active_override(primary) {
            return (alt, Some((primary.to_string(), "unavailable")));
        }
        let fallback = cfg.fallback_model.trim();
        if !fallback.is_empty() && fallback != primary && self.is_in_cooldown(primary) {
            return (fallback.to_string(), Some((primary.to_string(), "cooldown")));
        }
        (primary.to_string(), None)
    }

    /// Executes a single zero-PII planning turn: primary model first (fast or deep), then the
    /// configured secondary cloud model or account-available substitute on provider-level failure.
    /// Returns `(raw_response, used_model, fallback)`.
    pub async fn run_blind_plan(
        &self,
        cfg: &PlannerConfig,
        blind_prompt: &str,
        deep_plan: bool,
    ) -> Result<(String, String, Option<PlannerFallback>), String> {
        let agy_bin = find_agy_binary()
            .ok_or_else(|| "`agy` binary not found in PATH for cloud planning".to_string())?;
        let primary = primary_model(cfg, deep_plan);
        if primary.is_empty() {
            return Err("Planner model is empty in config.toml".into());
        }
        let fallback = cfg.fallback_model.trim();
        let has_fallback = !fallback.is_empty() && fallback != primary;
        let primary_slot = if deep_plan {
            &self.deep_session
        } else {
            &self.fast_session
        };

        // If this account previously mapped `primary` to an available model, reuse it cleanly;
        // if that cached model fails (e.g. account switched again), clear and fall through to normal probe.
        if let Some(alt) = self.active_override(primary) {
            match self
                .run_on_slot(&self.fallback_session, &agy_bin, &alt, cfg, blind_prompt)
                .await
            {
                Ok(resp) => {
                    return Ok((
                        resp,
                        alt.clone(),
                        Some(PlannerFallback {
                            from_model: primary.to_string(),
                            kind: "unavailable",
                            detail: format!("{primary} mapped to {alt}"),
                        }),
                    ));
                }
                Err(PlanTurnError::Provider(_)) => {
                    self.clear_override(primary);
                }
                Err(non_provider) => {
                    return Err(non_provider.message().to_string());
                }
            }
        }

        // Skip a primary that recently reported quota exhaustion (no wasted round-trip).
        if has_fallback && self.is_in_cooldown(primary) {
            if self.is_in_cooldown(fallback) {
                return Err(format!(
                    "both primary {primary} and fallback {fallback} are in quota cooldown"
                ));
            }
            let info = PlannerFallback {
                from_model: primary.to_string(),
                kind: "cooldown",
                detail: format!("{primary} in quota cooldown"),
            };
            return match self
                .run_on_slot(&self.fallback_session, &agy_bin, fallback, cfg, blind_prompt)
                .await
            {
                Ok(resp) => Ok((resp, fallback.to_string(), Some(info))),
                Err(e) => {
                    if let PlanTurnError::Provider(ref msg) = e {
                        if is_quota_error(&msg.replace(fallback, "")) {
                            self.mark_exhausted(
                                fallback,
                                Duration::from_secs(cfg.quota_cooldown_secs.max(60)),
                            );
                        }
                    }
                    Err(format!("fallback {fallback} failed: {}", e.message()))
                }
            };
        }

        let primary_err = match self
            .run_on_slot(primary_slot, &agy_bin, primary, cfg, blind_prompt)
            .await
        {
            Ok(resp) => return Ok((resp, primary.to_string(), None)),
            Err(e) => e,
        };

        let PlanTurnError::Provider(ref msg) = primary_err else {
            return Err(primary_err.message().to_string());
        };

        let available_from_primary = parse_available_models_from_agy_error(msg);
        let fallback_is_possible = has_fallback
            && (available_from_primary.is_empty()
                || model_in_available_list(fallback, &available_from_primary));

        let quota = is_quota_error(&msg.replace(primary, ""));
        if quota {
            self.mark_exhausted(primary, Duration::from_secs(cfg.quota_cooldown_secs.max(60)));
        }

        let mut last_err = msg.clone();
        if fallback_is_possible && !self.is_in_cooldown(fallback) {
            let detail: String = msg.chars().take(160).collect();
            let info = PlannerFallback {
                from_model: primary.to_string(),
                kind: if quota { "quota" } else { "unavailable" },
                detail: detail.clone(),
            };
            eprintln!(
                "[omafind-d] agy planner primary {primary} failed ({}: {detail}); retrying blind plan on {fallback}",
                info.kind
            );
            match self
                .run_on_slot(&self.fallback_session, &agy_bin, fallback, cfg, blind_prompt)
                .await
            {
                Ok(resp) => return Ok((resp, fallback.to_string(), Some(info))),
                Err(PlanTurnError::Provider(fb_msg)) => {
                    if is_quota_error(&fb_msg.replace(fallback, "")) {
                        self.mark_exhausted(
                            fallback,
                            Duration::from_secs(cfg.quota_cooldown_secs.max(60)),
                        );
                    }
                    last_err = fb_msg;
                }
                Err(non_provider) => {
                    return Err(non_provider.message().to_string());
                }
            }
        }

        // Last cloud resort before local Ollama: if `agy` told us the current account's
        // `Available models:` list (e.g. logged into another Google account without Neon/Opus),
        // dynamically pick the closest effort-matched model and cache it temporarily.
        let mut available = parse_available_models_from_agy_error(&last_err);
        if available.is_empty() {
            available = available_from_primary;
        }
        if let Some(alt) = pick_compatible_model(&available, deep_plan, &[primary, fallback]) {
            let detail: String = msg.chars().take(160).collect();
            eprintln!(
                "[omafind-d] agy planner auto-adapted {primary} -> {alt} from account Available models"
            );
            match self
                .run_on_slot(&self.fallback_session, &agy_bin, &alt, cfg, blind_prompt)
                .await
            {
                Ok(resp) => {
                    self.set_override(
                        primary,
                        &alt,
                        Duration::from_secs(cfg.quota_cooldown_secs.clamp(300, 1800)),
                    );
                    return Ok((
                        resp,
                        alt,
                        Some(PlannerFallback {
                            from_model: primary.to_string(),
                            kind: "unavailable",
                            detail,
                        }),
                    ));
                }
                Err(alt_err) => {
                    last_err = alt_err.message().to_string();
                }
            }
        }

        Err(format!("primary {primary} failed ({msg}); recovery failed: {last_err}"))
    }

    async fn run_on_slot(
        &self,
        slot: &AsyncMutex<Option<WarmAgySession>>,
        agy_bin: &PathBuf,
        model: &str,
        cfg: &PlannerConfig,
        blind_prompt: &str,
    ) -> Result<String, PlanTurnError> {
        let max_turns = cfg.max_turns_per_session.max(1);
        let idle_ttl = Duration::from_secs(cfg.idle_ttl_secs.max(60));
        let timeout = Duration::from_secs(cfg.timeout_secs.clamp(10, 120));

        let mut guard = slot.lock().await;
        let needs_respawn = match guard.as_mut() {
            None => true,
            Some(sess) => {
                let exited = matches!(sess.child.try_wait(), Ok(Some(_)) | Err(_));
                exited
                    || sess.model != model
                    || sess.turns >= max_turns
                    || sess.last_used.elapsed() >= idle_ttl
            }
        };
        if needs_respawn {
            if let Some(mut old) = guard.take() {
                self.unregister_pid(&old);
                old.kill_quietly().await;
            }
            let fresh = spawn_warm_session(agy_bin, model).map_err(PlanTurnError::Spawn)?;
            self.register_pid(&fresh);
            *guard = Some(fresh);
        }

        let sess = guard.as_mut().ok_or_else(|| {
            PlanTurnError::Spawn("Failed initializing warm agy planner session".to_string())
        })?;

        let outcome =
            tokio::time::timeout(timeout, run_single_stream_turn(sess, blind_prompt)).await;
        match outcome {
            Ok(Ok(response_text)) => {
                sess.turns += 1;
                sess.last_used = Instant::now();
                Ok(response_text)
            }
            Ok(Err(err)) => {
                if let Some(mut broken) = guard.take() {
                    self.unregister_pid(&broken);
                    broken.kill_quietly().await;
                }
                Err(err)
            }
            Err(_) => {
                if let Some(mut stalled) = guard.take() {
                    self.unregister_pid(&stalled);
                    stalled.kill_quietly().await;
                }
                Err(PlanTurnError::Timeout(format!(
                    "agy planner ({model}) timed out after {}s",
                    timeout.as_secs()
                )))
            }
        }
    }
}

fn primary_model(cfg: &PlannerConfig, deep_plan: bool) -> &str {
    if deep_plan {
        return cfg.model.trim();
    }
    let fm = cfg.fast_model.trim();
    if fm.is_empty() {
        cfg.model.trim()
    } else {
        fm
    }
}

fn parse_available_models_from_agy_error(err: &str) -> Vec<String> {
    let mut collecting = false;
    let mut out = Vec::new();
    for line in err.lines() {
        let trimmed = line.trim();
        if let Some(after) = trimmed.strip_prefix("Available models:") {
            collecting = true;
            if !after.trim().is_empty() {
                out.push(after.trim().to_string());
            }
            continue;
        }
        if collecting {
            if trimmed.is_empty() {
                break;
            }
            out.push(trimmed.to_string());
        }
    }
    out
}

fn model_in_available_list(model: &str, available: &[String]) -> bool {
    let want = model.trim().to_ascii_lowercase();
    let want_norm = want.replace(['(', ')', '-', ' '], "");
    available.iter().any(|cand| {
        let c = cand.trim().to_ascii_lowercase();
        c == want || c.replace(['(', ')', '-', ' '], "") == want_norm
    })
}

fn pick_compatible_model(
    available: &[String],
    deep_plan: bool,
    exclude: &[&str],
) -> Option<String> {
    let candidates: Vec<&String> = available
        .iter()
        .filter(|m| {
            let ml = m.trim().to_ascii_lowercase();
            !ml.is_empty() && !exclude.iter().any(|ex| ex.trim().eq_ignore_ascii_case(&ml))
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }

    let effort_tiers: &[&str] = if deep_plan {
        &["(high)", "high", "(medium)", "medium", "(xhigh)", "xhigh"]
    } else {
        &["(low)", "low", "(medium)", "medium", "flash", "fast"]
    };
    for &tier in effort_tiers {
        if let Some(hit) = candidates
            .iter()
            .find(|m| {
                let l = m.to_ascii_lowercase();
                l.contains(tier) && l.contains("gemini")
            })
            .or_else(|| candidates.iter().find(|m| m.to_ascii_lowercase().contains(tier)))
        {
            return Some((*hit).clone());
        }
    }
    candidates.first().map(|m| (*m).clone())
}

/// Removes omafind and AI/cloud secret environment variables before spawning child processes.
pub(crate) fn scrub_sensitive_child_env(cmd: &mut Command) {
    for var in [
        "OMAFIND_SQLCIPHER_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "TAVILY_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN",
        "NPM_TOKEN",
        "PYPI_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GITLAB_TOKEN",
    ] {
        cmd.env_remove(var);
    }
}

fn spawn_warm_session(agy_bin: &PathBuf, model: &str) -> Result<WarmAgySession, String> {
    let sandbox_dir = runtime_dir().join("planner_sandbox");
    ensure_secure_dir(&sandbox_dir)
        .map_err(|e| format!("Failed preparing planner sandbox dir: {e}"))?;

    let mut cmd = Command::new(agy_bin);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd.args([
        "--model",
        model,
        "--mode",
        "plan",
        "--sandbox",
        "--disable-slash-commands",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--print",
        "",
    ])
    .current_dir(&sandbox_dir)
    .env("NO_COLOR", "1")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    scrub_sensitive_child_env(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning agy planner ({}): {e}", agy_bin.display()))?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Failed attaching stdin to agy planner".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed attaching stdout to agy planner".to_string())?;

    Ok(WarmAgySession {
        model: model.to_string(),
        child,
        stdin,
        stdout: BufReader::new(stdout),
        turns: 0,
        last_used: Instant::now(),
    })
}

fn detect_planner_tool_violation(ev: &Value) -> Option<String> {
    let event_name = ev
        .get("event")
        .and_then(Value::as_str)
        .or_else(|| ev.get("type").and_then(Value::as_str))
        .unwrap_or("");
    if event_name == "tool_call"
        || event_name == "tool_use"
        || event_name.to_ascii_lowercase().contains("tool")
    {
        return Some("Aborted blind planner turn: unexpected tool call event".into());
    }
    if event_name == "step_update" {
        let su = ev
            .get("step_update")
            .or_else(|| ev.get("step"))
            .unwrap_or(ev);
        let step_type = su
            .get("step_type")
            .or_else(|| su.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let has_tool_payload = su.get("tool_name").is_some() || su.get("tool_info").is_some();
        let st_upper = step_type.to_ascii_uppercase();
        if has_tool_payload || (st_upper.contains("TOOL") && !st_upper.contains("PLANNER")) {
            return Some(format!(
                "Aborted blind planner turn: unexpected tool step ({step_type})"
            ));
        }
    }
    None
}

async fn run_single_stream_turn(
    sess: &mut WarmAgySession,
    prompt: &str,
) -> Result<String, PlanTurnError> {
    use PlanTurnError::{Provider, SafetyAbort};
    let frame = json!({
        "event": "user",
        "message": { "content": prompt }
    });
    let mut line = serde_json::to_string(&frame).map_err(|e| Provider(e.to_string()))?;
    line.push('\n');
    sess.stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|e| Provider(format!("Failed writing prompt to agy planner: {e}")))?;
    sess.stdin
        .flush()
        .await
        .map_err(|e| Provider(format!("Failed flushing agy planner stdin: {e}")))?;

    let mut raw = String::new();
    loop {
        raw.clear();
        let n = sess
            .stdout
            .read_line(&mut raw)
            .await
            .map_err(|e| Provider(format!("Failed reading agy planner stdout: {e}")))?;
        if n == 0 {
            return Err(Provider("agy planner process closed stdout unexpectedly".into()));
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let event_name = ev
            .get("event")
            .and_then(Value::as_str)
            .or_else(|| ev.get("type").and_then(Value::as_str))
            .unwrap_or("");

        // Safety tripwire: blind planner must NEVER execute tools during planning.
        if let Some(reason) = detect_planner_tool_violation(&ev) {
            return Err(SafetyAbort(reason));
        }

        if event_name == "error" {
            let msg = ev
                .get("error")
                .and_then(Value::as_str)
                .or_else(|| ev.pointer("/error/message").and_then(Value::as_str))
                .or_else(|| ev.pointer("/result/error").and_then(Value::as_str))
                .or_else(|| ev.get("message").and_then(Value::as_str))
                .unwrap_or("unknown agy planner error");
            return Err(Provider(msg.to_string()));
        }

        if event_name == "result" {
            let status = ev
                .pointer("/result/status")
                .or_else(|| ev.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("SUCCESS");
            if !status.eq_ignore_ascii_case("SUCCESS") {
                let err = ev
                    .pointer("/result/error")
                    .or_else(|| ev.get("error"))
                    .and_then(Value::as_str)
                    .unwrap_or(status);
                return Err(Provider(format!("agy planner returned status={status}: {err}")));
            }
            let response = ev
                .pointer("/result/response")
                .and_then(Value::as_str)
                .or_else(|| ev.get("response").and_then(Value::as_str))
                .unwrap_or("")
                .trim()
                .to_string();
            if response.is_empty() {
                return Err(Provider("agy planner returned an empty response".into()));
            }
            return Ok(response);
        }
    }
}

/// Top-level daemon handler for `DaemonRequest::PlanQuery`:
/// 1. Pseudonymizes `query` + working-memory labels on-device against live `EntityIndex`.
/// 2. Calls the warm blind `agy` primary (Gemini 4 Neon) worker unless `force_local` / `LocalOnly` / `Off`,
///    retrying the identical blind prompt on `fallback_model` (Claude Opus 5.5 Low) on quota/provider failure.
/// 3. Validates & re-hydrates placeholders strictly on-device.
/// 4. Falls back cleanly to local Ollama (`plan_query_local`) on any remaining cloud error/timeout/offline.
pub struct PlanQueryInput {
    pub query: String,
    pub working_memory_contacts: Vec<String>,
    pub working_memory_docs: Vec<String>,
    pub allow_web: bool,
    pub can_send_whatsapp: bool,
    pub force_local: bool,
    pub deep_plan: bool,
}

pub async fn handle_plan_query(
    state: Arc<DaemonState>,
    input: PlanQueryInput,
) -> Result<(ExecutionPlan, String), String> {
    let PlanQueryInput {
        query,
        working_memory_contacts,
        working_memory_docs,
        allow_web,
        can_send_whatsapp,
        force_local,
        deep_plan,
    } = input;
    let cfg = state.config.clone();
    if cfg.planner.mode == PlannerMode::Off {
        return Err("Planner is disabled (`[planner] mode = \"off\"`).".into());
    }

    // Tier-0 Deterministic Structural Plan Compiler (<0.5ms, zero cloud latency, zero PII):
    // handles structurally unambiguous multi-file & cross-channel (inbox/WA + file) queries.
    if let Some(plan) = compile_deterministic_plan(&query, allow_web, deep_plan) {
        return Ok((plan, "deterministic".to_string()));
    }

    let allow_cloud = !force_local && cfg.planner.mode != PlannerMode::LocalOnly;

    if allow_cloud {
        let st_clone = Arc::clone(&state);
        let q_clone = query.clone();
        let mem_c = working_memory_contacts.clone();
        let mem_d = working_memory_docs.clone();
        let pseudo = tokio::task::spawn_blocking(move || {
            let entity_index = st_clone.entity_index();
            pseudonymize_for_cloud_planner(&q_clone, &entity_index, &mem_c, &mem_d)
        })
        .await
        .map_err(|e| e.to_string())?;

        let blind_prompt = build_blind_planner_prompt(
            &pseudo.sanitized_query,
            pseudo.memory_summary.as_deref(),
            allow_web,
            can_send_whatsapp,
        );

        let audit_model = if deep_plan {
            cfg.planner.model.as_str()
        } else {
            cfg.planner.fast_model.as_str()
        };
        if cfg.privacy.audit_log {
            append_audit(
                "agy_plan",
                &format!(
                    "model={} placeholders={} sanitized_query={}",
                    audit_model,
                    pseudo.placeholder_count(),
                    pseudo.sanitized_query
                ),
            );
        }

        match state
            .agy_planner
            .run_blind_plan(&cfg.planner, &blind_prompt, deep_plan)
            .await
        {
            Ok((raw_json, used_model, fallback)) => {
                if let Some(ref fb) = fallback {
                    if fb.kind == "unavailable" {
                        let key = format!("{OVERRIDE_KV_PREFIX}{}", fb.from_model);
                        let val = format!("{used_model}|{}", omafind_core::util::unix_secs());
                        let st_kv = Arc::clone(&state);
                        let _ = tokio::task::spawn_blocking(move || {
                            if let Ok(db) = st_kv.db.lock() {
                                let _ = db.set_kv(&key, &val);
                            }
                        })
                        .await;
                    }
                    if cfg.privacy.audit_log {
                        append_audit(
                            "agy_plan_fallback",
                            &format!(
                                "from_model={} used_model={used_model} kind={} detail={}",
                                fb.from_model, fb.kind, fb.detail
                            ),
                        );
                    }
                } else {
                    // Primary model succeeded directly: clear any stale persisted override in DB.
                    let key = format!("{OVERRIDE_KV_PREFIX}{used_model}");
                    let st_kv = Arc::clone(&state);
                    let _ = tokio::task::spawn_blocking(move || {
                        if let Ok(db) = st_kv.db.lock() {
                            if db.get_kv(&key).ok().flatten().is_some_and(|v| !v.is_empty()) {
                                let _ = db.set_kv(&key, "");
                            }
                        }
                    })
                    .await;
                }
                let source = format!("agy:{used_model}");
                match parse_and_validate_execution_plan(&raw_json, source) {
                    Ok(mut plan) => {
                        if let Some(fb) = fallback {
                            plan.fallback_from = Some(fb.from_model);
                            plan.fallback_kind = Some(fb.kind.to_string());
                        }
                        pseudo.rehydrate_plan(&mut plan);
                        return Ok((plan, pseudo.sanitized_query));
                    }
                    Err(parse_err) => {
                        eprintln!(
                            "[omafind-d] agy planner JSON validation failed (falling back to local Ollama): {parse_err}"
                        );
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "[omafind-d] agy planner unavailable (falling back to local Ollama): {err}"
                );
            }
        }
    }

    // Local Ollama fallback (strictly on-device).
    let mut mem_parts = Vec::new();
    if !working_memory_contacts.is_empty() {
        mem_parts.push(format!(
            "- Contacts: {}",
            working_memory_contacts.join(", ")
        ));
    }
    if !working_memory_docs.is_empty() {
        mem_parts.push(format!("- Files: {}", working_memory_docs.join(", ")));
    }
    let mem_hint = (!mem_parts.is_empty()).then(|| mem_parts.join("\n"));
    let qp = plan_query_local(
        &state.ollama,
        &cfg.ollama.chat_model,
        &query,
        mem_hint.as_deref(),
    )
    .await?;
    let plan = execution_plan_from_local_query_plan(&qp, &cfg.ollama.chat_model);
    Ok((plan, "local".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_quota_and_rate_limit_errors_but_not_generic_failures() {
        for msg in [
            "RESOURCE_EXHAUSTED: Quota exceeded for model gemini-4-neon-low",
            "agy planner returned status=ERROR: 429 Too Many Requests",
            "You have reached your usage limit for Gemini 4 Neon",
            "rate limit exceeded, retry later",
            "model is overloaded",
        ] {
            assert!(is_quota_error(msg), "expected quota classification: {msg}");
        }
        for msg in [
            "agy planner process closed stdout unexpectedly",
            "agy planner returned an empty response",
            "invalid JSON",
        ] {
            assert!(!is_quota_error(msg), "unexpected quota classification: {msg}");
        }
    }

    #[test]
    fn quota_cooldown_expires_and_is_per_model() {
        let w = AgyPlannerWorker::new();
        assert!(!w.is_in_cooldown("gemini-4-neon-low"));
        w.mark_exhausted("gemini-4-neon-low", Duration::from_secs(60));
        assert!(w.is_in_cooldown("gemini-4-neon-low"));
        assert!(!w.is_in_cooldown("gemini-4-neon-high"));
        w.mark_exhausted("gemini-4-neon-high", Duration::from_millis(0));
        assert!(!w.is_in_cooldown("gemini-4-neon-high"));
    }

    #[test]
    fn predicted_route_reports_fallback_only_during_primary_cooldown() {
        let w = AgyPlannerWorker::new();
        let cfg = PlannerConfig::default();
        let (m, fb) = w.predicted_route(&cfg, false);
        assert_eq!(m, "gemini-4-neon-low");
        assert!(fb.is_none());

        w.mark_exhausted("gemini-4-neon-low", Duration::from_secs(60));
        let (m, fb) = w.predicted_route(&cfg, false);
        assert_eq!(m, "claude-opus-5-5-low");
        assert_eq!(fb, Some(("gemini-4-neon-low".to_string(), "cooldown")));

        // Deep planning uses its own primary, unaffected by the fast model's cooldown.
        let (m, fb) = w.predicted_route(&cfg, true);
        assert_eq!(m, "gemini-4-neon-high");
        assert!(fb.is_none());

        // Disabled fallback never reroutes.
        let off = PlannerConfig {
            fallback_model: String::new(),
            ..PlannerConfig::default()
        };
        assert_eq!(w.predicted_route(&off, false).0, "gemini-4-neon-low");
    }

    #[test]
    fn parses_available_models_and_adapts_effort_tier_on_account_mismatch() {
        let err = r#"agy planner returned status=ERROR: invalid model selection (--model "gemini-4-neon-low" --effort ""): model gemini-4-neon-low is not recognized
Available models:
  Gemini 4 Hydrogen (High)
  Gemini 4 Hydrogen (XHigh)
  Gemini 4 Hydrogen (Medium)
  Gemini 4 Hydrogen (Low)"#;
        let models = parse_available_models_from_agy_error(err);
        assert_eq!(models.len(), 4);
        assert_eq!(
            pick_compatible_model(&models, false, &["gemini-4-neon-low"]),
            Some("Gemini 4 Hydrogen (Low)".to_string())
        );
        assert_eq!(
            pick_compatible_model(&models, true, &["gemini-4-neon-high"]),
            Some("Gemini 4 Hydrogen (High)".to_string())
        );
        assert!(!model_in_available_list("claude-opus-5-5-low", &models));
        assert!(model_in_available_list("Gemini 4 Hydrogen (Low)", &models));
    }

    #[test]
    fn safety_tripwire_catches_lowercase_tool_steps_and_allows_planner_steps() {
        assert!(detect_planner_tool_violation(&json!({
            "event": "step_update",
            "step_update": { "step_type": "tool", "tool_name": "run_command" }
        }))
        .is_some());
        assert!(detect_planner_tool_violation(&json!({
            "event": "step_update",
            "step": { "type": "tool_execution" }
        }))
        .is_some());
        assert!(detect_planner_tool_violation(&json!({
            "event": "tool_call",
            "name": "read_file"
        }))
        .is_some());
        assert!(detect_planner_tool_violation(&json!({
            "event": "step_update",
            "step_update": { "step_type": "planner_thought" }
        }))
        .is_none());
        assert!(detect_planner_tool_violation(&json!({
            "event": "result",
            "result": { "status": "SUCCESS", "response": "{}" }
        }))
        .is_none());
    }
}
