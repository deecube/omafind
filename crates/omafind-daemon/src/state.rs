//! Shared daemon state, approval registry, cached Ollama health, and update pub/sub bus.

use crate::agy_planner::AgyPlannerWorker;
use crate::command_centre::CommandCentre;
use omafind_connectors::whatsapp::WaSender;
use omafind_connectors::ConnectorHealthSlot;
use omafind_core::config::OmafindConfig;
use omafind_core::db::{EntityIndex, IndexDb, IndexStats, MailDigest};
use omafind_core::ipc::SendOutcomePayload;
use omafind_core::ollama::{OllamaClient, OllamaHealth};
use omafind_core::policy::PolicyMatcher;
use omafind_core::vault::SecretVault;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Mutex as AsyncMutex, Notify};

const OLLAMA_HEALTH_CACHE_TTL: Duration = Duration::from_secs(20);
const STATS_CACHE_TTL: Duration = Duration::from_secs(20);
const MAIL_DIGEST_CACHE_TTL: Duration = Duration::from_secs(60);
const AI_CRED_FLAGS_TTL: Duration = Duration::from_secs(60);
const QUERY_EMBED_CACHE_CAP: usize = 256;

type MailDigestCacheKey = (u32, usize);
type MailDigestCacheEntry = (u64, Instant, MailDigest);

pub(crate) struct PendingApprovalState {
    pub(crate) waiter: Option<oneshot::Sender<SendOutcomePayload>>,
    pub(crate) challenge: String,
}

/// Concurrent SQLite WAL read connection pool sharing one quantized in-memory `VectorCache`.
/// Interactive search, MCP, and WhatsApp queries immediately acquire any idle WAL reader via
/// non-blocking `try_lock` scan so background digest/stats refreshes never stall interactive turns.
pub struct DbReadPool {
    readers: Vec<Arc<Mutex<IndexDb>>>,
    cursor: AtomicUsize,
}

impl DbReadPool {
    pub fn new(readers: Vec<IndexDb>) -> Self {
        assert!(!readers.is_empty(), "DbReadPool requires at least one reader");
        Self {
            readers: readers.into_iter().map(|r| Arc::new(Mutex::new(r))).collect(),
            cursor: AtomicUsize::new(0),
        }
    }

    pub fn from_shared(shared: Arc<Mutex<IndexDb>>) -> Self {
        Self {
            readers: vec![shared],
            cursor: AtomicUsize::new(0),
        }
    }

    pub fn len(&self) -> usize {
        self.readers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.readers.is_empty()
    }

    /// Acquires an idle WAL reader connection immediately when available, or blocks on the
    /// round-robin slot if all connections are currently saturated.
    pub fn lock(&self) -> Result<MutexGuard<'_, IndexDb>, String> {
        let n = self.readers.len();
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % n;
        for off in 0..n {
            let slot = &self.readers[(start + off) % n];
            if let Ok(guard) = slot.try_lock() {
                return Ok(guard);
            }
        }
        self.readers[start].lock().map_err(|e| e.to_string())
    }
}

pub struct DaemonState {
    pub config: OmafindConfig,
    pub policy: PolicyMatcher,
    pub db: Arc<Mutex<IndexDb>>,
    /// Concurrent read-only SQLite WAL connection pool sharing ONE in-memory vector cache so
    /// interactive search, MCP, digest refresh, and embedder scans never serialize on one lock.
    pub db_reader: Arc<DbReadPool>,
    pub db_file: PathBuf,
    pub vault: SecretVault,
    pub ollama: OllamaClient,
    pub wa_sender: WaSender,
    pub email_healths: Mutex<HashMap<String, ConnectorHealthSlot>>,
    pub whatsapp_health: ConnectorHealthSlot,
    pub agy_planner: AgyPlannerWorker,
    pub command_centre: CommandCentre,
    pub(crate) pending_approvals: Mutex<HashMap<String, PendingApprovalState>>,
    pub(crate) email_sync_locks: Mutex<HashMap<String, Arc<AsyncMutex<()>>>>,
    pub(crate) embedding_busy: AtomicBool,
    pub(crate) embed_warming: Arc<AtomicBool>,
    /// Unix timestamp (seconds) of the latest interactive search / AI / planner request so
    /// background embedder and historical IMAP backfill automatically defer during active turns.
    pub(crate) interactive_activity_secs: Arc<AtomicU64>,
    /// Active interactive chat leases + self-healing TTL expiry + preemption generation counter
    /// so in-flight background Ollama jobs can be aborted immediately (`HTTP 499`) on turn start.
    pub(crate) interactive_lease_count: AtomicUsize,
    pub(crate) interactive_lease_until: AtomicU64,
    pub(crate) preempt_seq: AtomicU64,
    pub(crate) preempt_notify: Arc<Notify>,
    query_embed_cache: Mutex<VecDeque<(String, Vec<f32>)>>,
    health_cache: Mutex<Option<(Instant, OllamaHealth)>>,
    health_refresh_in_flight: Arc<AtomicBool>,
    stats_cache: Mutex<Option<(u64, Instant, IndexStats)>>,
    stats_refresh_in_flight: Arc<AtomicBool>,
    mail_digest_cache: Mutex<HashMap<MailDigestCacheKey, MailDigestCacheEntry>>,
    mail_digest_refresh_in_flight: Arc<AtomicBool>,
    recent_threads_cache: Mutex<Option<Vec<String>>>,
    recent_threads_gen: AtomicU64,
    ai_cred_flags_cache: Mutex<Option<(Instant, bool, bool)>>,
    ai_cred_flags_refresh_in_flight: Arc<AtomicBool>,
    entity_index_cache: RwLock<(u64, Arc<EntityIndex>)>,
    entity_rebuild_lock: Mutex<()>,
    update_seq: AtomicU64,
    pub(crate) update_tx: watch::Sender<(u64, String)>,
}

impl DaemonState {
    pub fn new(
        config: OmafindConfig,
        db: IndexDb,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        let db_arc = Arc::new(Mutex::new(db));
        let pool = Arc::new(DbReadPool::from_shared(Arc::clone(&db_arc)));
        Self::new_inner(config, db_arc, pool, db_file, vault)
    }

    pub fn new_with_reader(
        config: OmafindConfig,
        db: IndexDb,
        db_reader: IndexDb,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        Self::new_with_readers(config, db, vec![db_reader], db_file, vault)
    }

    pub fn new_with_readers(
        config: OmafindConfig,
        db: IndexDb,
        db_readers: Vec<IndexDb>,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        Self::new_inner(
            config,
            Arc::new(Mutex::new(db)),
            Arc::new(DbReadPool::new(db_readers)),
            db_file,
            vault,
        )
    }

    fn new_inner(
        config: OmafindConfig,
        db: Arc<Mutex<IndexDb>>,
        db_reader: Arc<DbReadPool>,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        let policy = PolicyMatcher::from_config(&config)?;
        let ollama = OllamaClient::new(&config.ollama.url)?
            .with_thinking(config.ollama.thinking)
            .with_keep_alive(config.ollama.effective_keep_alive())
            .with_embed_keep_alive(config.ollama.effective_embed_keep_alive())
            .with_embed_threads(config.ollama.effective_embed_threads());
        let (update_tx, _) = watch::channel((1u64, "init".to_string()));
        Ok(Self {
            config,
            policy,
            db,
            db_reader,
            db_file,
            vault,
            ollama,
            wa_sender: WaSender::new(),
            email_healths: Mutex::new(HashMap::new()),
            whatsapp_health: ConnectorHealthSlot::new(),
            agy_planner: AgyPlannerWorker::new(),
            command_centre: CommandCentre::new(),
            pending_approvals: Mutex::new(HashMap::new()),
            email_sync_locks: Mutex::new(HashMap::new()),
            embedding_busy: AtomicBool::new(false),
            embed_warming: Arc::new(AtomicBool::new(false)),
            interactive_activity_secs: Arc::new(AtomicU64::new(0)),
            interactive_lease_count: AtomicUsize::new(0),
            interactive_lease_until: AtomicU64::new(0),
            preempt_seq: AtomicU64::new(0),
            preempt_notify: Arc::new(Notify::new()),
            query_embed_cache: Mutex::new(VecDeque::with_capacity(QUERY_EMBED_CACHE_CAP)),
            health_cache: Mutex::new(None),
            health_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            stats_cache: Mutex::new(None),
            stats_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            mail_digest_cache: Mutex::new(HashMap::new()),
            mail_digest_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            recent_threads_cache: Mutex::new(None),
            recent_threads_gen: AtomicU64::new(1),
            ai_cred_flags_cache: Mutex::new(None),
            ai_cred_flags_refresh_in_flight: Arc::new(AtomicBool::new(false)),
            entity_index_cache: RwLock::new((0, Arc::new(EntityIndex::default()))),
            entity_rebuild_lock: Mutex::new(()),
            update_seq: AtomicU64::new(1),
            update_tx,
        })
    }

    /// Records interactive user activity and immediately signals preemptible background workers.
    pub fn mark_interactive_activity(&self) {
        let now = omafind_core::util::unix_secs().max(0) as u64;
        self.interactive_activity_secs.store(now, Ordering::Relaxed);
        self.preempt_seq.fetch_add(1, Ordering::Release);
        self.preempt_notify.notify_waiters();
    }

    /// Acquires (or refreshes) a self-healing interactive QoS lease and preempts any in-flight
    /// background Ollama request (`embedder`, SLM memory writer, vision captioner).
    pub fn acquire_interactive_lease(&self, ttl_secs: u32) {
        let now = omafind_core::util::unix_secs().max(0) as u64;
        let ttl = (ttl_secs as u64).clamp(5, 180);
        let until = now.saturating_add(ttl);
        let prev = self.interactive_lease_count.load(Ordering::Acquire);
        if prev < 64 {
            self.interactive_lease_count.fetch_add(1, Ordering::AcqRel);
        }
        self.interactive_lease_until.fetch_max(until, Ordering::AcqRel);
        self.mark_interactive_activity();
    }

    /// Releases one interactive QoS lease; keeps `interactive_activity_secs` warm so idle
    /// cooldown still applies smoothly after the turn ends.
    pub fn release_interactive_lease(&self) {
        loop {
            let cur = self.interactive_lease_count.load(Ordering::Acquire);
            if cur == 0 {
                break;
            }
            if self
                .interactive_lease_count
                .compare_exchange(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        if self.interactive_lease_count.load(Ordering::Acquire) == 0 {
            self.interactive_lease_until.store(0, Ordering::Release);
        }
    }

    /// True while any interactive chat turn holds an unexpired Libra QoS lease.
    pub fn has_active_interactive_lease(&self) -> bool {
        let until = self.interactive_lease_until.load(Ordering::Acquire);
        if until == 0 {
            return false;
        }
        let now = omafind_core::util::unix_secs().max(0) as u64;
        if now >= until {
            // Self-heal expired lease (e.g. crashed CLI process).
            self.interactive_lease_count.store(0, Ordering::Release);
            self.interactive_lease_until.store(0, Ordering::Release);
            return false;
        }
        true
    }

    /// Returns the current preemption generation counter for racing background Ollama futures.
    pub fn preempt_generation(&self) -> u64 {
        self.preempt_seq.load(Ordering::Acquire)
    }

    /// Resolves as soon as an interactive turn preempts background workers after `since_gen`.
    pub async fn wait_for_preemption(&self, since_gen: u64) {
        loop {
            let notified = self.preempt_notify.notified();
            if self.preempt_seq.load(Ordering::Acquire) != since_gen {
                return;
            }
            notified.await;
            if self.preempt_seq.load(Ordering::Acquire) != since_gen {
                return;
            }
        }
    }

    /// Returns `true` when no interactive lease is held and no query/AI turn fired within `quiet_secs`.
    pub fn is_interactive_quiet(&self, quiet_secs: u64) -> bool {
        if self.has_active_interactive_lease() {
            return false;
        }
        let last = self.interactive_activity_secs.load(Ordering::Relaxed);
        if last == 0 {
            return true;
        }
        let now = omafind_core::util::unix_secs().max(0) as u64;
        now.saturating_sub(last) >= quiet_secs
    }

    pub fn interactive_activity_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.interactive_activity_secs)
    }

    pub fn email_sync_lock_for(&self, account_name: &str) -> Arc<AsyncMutex<()>> {
        let key = account_name.trim().to_ascii_lowercase();
        let mut guard = self.email_sync_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    pub fn email_health_for(&self, account_name: &str) -> ConnectorHealthSlot {
        let key = account_name.trim().to_ascii_lowercase();
        let mut guard = self.email_healths.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(key).or_default().clone()
    }

    pub fn combined_email_error(&self) -> Option<String> {
        let enabled = self.config.connectors.enabled_email_accounts();
        if enabled.is_empty() {
            return None;
        }
        let multi = enabled.len() > 1;
        let guard = self.email_healths.lock().ok()?;
        let mut errs = Vec::new();
        for acct in enabled {
            let key = acct.account_name.trim().to_ascii_lowercase();
            if let Some(err) = guard.get(&key).and_then(ConnectorHealthSlot::error) {
                if multi {
                    errs.push(format!("{}: {err}", acct.account_name));
                } else {
                    errs.push(err);
                }
            }
        }
        (!errs.is_empty()).then(|| errs.join("; "))
    }

    /// Returns the cached in-memory `EntityIndex` in `<50ns` when fresh, or lazily rebuilds it
    /// from `db_reader` under a single-flight rebuild lock whenever `update_seq` advances.
    pub fn entity_index(&self) -> Arc<EntityIndex> {
        let cur_seq = self.update_seq.load(Ordering::Acquire);
        if let Ok(guard) = self.entity_index_cache.read() {
            if guard.0 >= cur_seq && guard.0 != 0 {
                return Arc::clone(&guard.1);
            }
        }

        let _single_flight = self.entity_rebuild_lock.lock().ok();
        let cur_seq = self.update_seq.load(Ordering::Acquire);
        if let Ok(guard) = self.entity_index_cache.read() {
            if guard.0 >= cur_seq && guard.0 != 0 {
                return Arc::clone(&guard.1);
            }
        }

        let root_paths: Vec<String> = self
            .config
            .indexer
            .roots
            .iter()
            .map(|r| r.path.clone())
            .collect();
        let rebuilt = self
            .db_reader
            .lock()
            .ok()
            .and_then(|db| EntityIndex::build(&db, &self.config.contacts.aliases, &root_paths).ok())
            .map(Arc::new);
        if let Some(fresh) = rebuilt {
            if let Ok(mut guard) = self.entity_index_cache.write() {
                if cur_seq >= guard.0 {
                    *guard = (cur_seq, Arc::clone(&fresh));
                } else {
                    return Arc::clone(&guard.1);
                }
            }
            return fresh;
        }
        self.entity_index_cache
            .read()
            .map(|g| Arc::clone(&g.1))
            .unwrap_or_else(|_| Arc::new(EntityIndex::default()))
    }

    pub fn notify_update(&self, kind: &str) {
        let seq = self.update_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.update_tx.send((seq, kind.to_string()));
    }

    pub(crate) fn cached_health(&self) -> Option<OllamaHealth> {
        let guard = self.health_cache.lock().ok()?;
        let (at, health) = guard.as_ref()?;
        if at.elapsed() < OLLAMA_HEALTH_CACHE_TTL {
            Some(health.clone())
        } else {
            None
        }
    }

    pub(crate) fn cached_health_stale_ok(&self) -> Option<(OllamaHealth, bool)> {
        let guard = self.health_cache.lock().ok()?;
        let (at, health) = guard.as_ref()?;
        Some((health.clone(), at.elapsed() < OLLAMA_HEALTH_CACHE_TTL))
    }

    pub(crate) fn try_begin_health_refresh(&self) -> Option<ArcBusyFlagGuard> {
        self.health_refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ArcBusyFlagGuard(Arc::clone(&self.health_refresh_in_flight)))
    }

    pub(crate) fn store_health(&self, health: &OllamaHealth) {
        if let Ok(mut guard) = self.health_cache.lock() {
            *guard = Some((Instant::now(), health.clone()));
        }
    }

    pub(crate) fn cached_stats_stale_ok(&self) -> Option<(IndexStats, bool)> {
        let cur_seq = self.update_seq.load(Ordering::Acquire);
        let guard = self.stats_cache.lock().ok()?;
        let (seq, at, stats) = guard.as_ref()?;
        let fresh = *seq == cur_seq && at.elapsed() < STATS_CACHE_TTL;
        Some((stats.clone(), fresh))
    }

    pub(crate) fn store_stats_at_seq(&self, seq_before: u64, stats: &IndexStats) {
        if let Ok(mut guard) = self.stats_cache.lock() {
            if guard.as_ref().is_none_or(|(prev_seq, _, _)| seq_before >= *prev_seq) {
                *guard = Some((seq_before, Instant::now(), stats.clone()));
            }
        }
    }

    pub(crate) fn refresh_stats_blocking(&self) -> Result<IndexStats, String> {
        let seq_before = self.update_seq.load(Ordering::Acquire);
        let db = self.db_reader.lock().map_err(|e| e.to_string())?;
        let stats = db.stats(Some(&self.db_file))?;
        self.store_stats_at_seq(seq_before, &stats);
        Ok(stats)
    }

    pub(crate) fn spawn_stats_refresh_if_needed(self: &Arc<Self>) {
        if self
            .stats_refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let guard = ArcBusyFlagGuard(Arc::clone(&self.stats_refresh_in_flight));
        let st = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let _ = st.refresh_stats_blocking();
        });
    }

    /// Returns a cached `MailDigest` for `(since_days, limit)` when `update_seq` still matches.
    /// `fresh == false` means the entry exceeded `MAIL_DIGEST_CACHE_TTL` (stale-while-revalidate),
    /// whereas a DB write (`seq != cur_seq`) misses so explicit mutations reflect immediately.
    pub(crate) fn cached_mail_digest(&self, since_days: u32, limit: usize) -> Option<(MailDigest, bool)> {
        let cur_seq = self.update_seq.load(Ordering::Acquire);
        let guard = self.mail_digest_cache.lock().ok()?;
        let (seq, at, digest) = guard.get(&(since_days, limit))?;
        if *seq != cur_seq {
            return None;
        }
        Some((digest.clone(), at.elapsed() < MAIL_DIGEST_CACHE_TTL))
    }

    pub(crate) fn refresh_mail_digest_blocking(
        &self,
        since_days: u32,
        limit: usize,
    ) -> Result<MailDigest, String> {
        let seq_before = self.update_seq.load(Ordering::Acquire);
        let user_email = self.config.connectors.own_emails_csv();
        let digest = {
            let db = self.db_reader.lock().map_err(|e| e.to_string())?;
            db.mail_digest(&user_email, since_days, limit)?
        };
        if let Ok(mut guard) = self.mail_digest_cache.lock() {
            let replace = guard
                .get(&(since_days, limit))
                .is_none_or(|(prev_seq, _, _)| seq_before >= *prev_seq);
            if replace {
                if guard.len() >= 8 && !guard.contains_key(&(since_days, limit)) {
                    guard.clear();
                }
                guard.insert((since_days, limit), (seq_before, Instant::now(), digest.clone()));
            }
        }
        Ok(digest)
    }

    pub(crate) fn invalidate_mail_digest_cache(&self) {
        if let Ok(mut guard) = self.mail_digest_cache.lock() {
            guard.clear();
        }
    }

    pub(crate) fn spawn_mail_digest_refresh_if_needed(
        self: &Arc<Self>,
        since_days: u32,
        limit: usize,
    ) {
        if self
            .mail_digest_refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let guard = ArcBusyFlagGuard(Arc::clone(&self.mail_digest_refresh_in_flight));
        let st = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let _ = st.refresh_mail_digest_blocking(since_days, limit);
        });
    }

    pub(crate) fn recent_threads_gen(&self) -> u64 {
        self.recent_threads_gen.load(Ordering::Acquire)
    }

    pub(crate) fn cached_recent_threads(&self, limit: usize) -> Option<Vec<String>> {
        if limit > 10 {
            return None;
        }
        let guard = self.recent_threads_cache.lock().ok()?;
        let cached = guard.as_ref()?;
        Some(cached.iter().take(limit).cloned().collect())
    }

    pub(crate) fn store_recent_threads(&self, gen_before: u64, threads: &[String]) {
        if let Ok(mut guard) = self.recent_threads_cache.lock() {
            if self.recent_threads_gen.load(Ordering::Acquire) == gen_before {
                *guard = Some(threads.iter().take(10).cloned().collect());
            }
        }
    }

    pub(crate) fn invalidate_recent_threads(&self) {
        self.recent_threads_gen.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.recent_threads_cache.lock() {
            *guard = None;
        }
    }

    pub(crate) fn cached_ai_cred_flags(self: &Arc<Self>) -> (bool, bool) {
        if let Ok(guard) = self.ai_cred_flags_cache.lock() {
            if let Some((at, cloud, tavily)) = *guard {
                if at.elapsed() >= AI_CRED_FLAGS_TTL {
                    self.spawn_ai_cred_flags_refresh();
                }
                return (cloud, tavily);
            }
        }
        self.spawn_ai_cred_flags_refresh();
        (false, false)
    }

    pub(crate) fn store_ai_cred_flags(&self, has_cloud: bool, has_tavily: bool) {
        if let Ok(mut guard) = self.ai_cred_flags_cache.lock() {
            *guard = Some((Instant::now(), has_cloud, has_tavily));
        }
    }

    pub(crate) fn cached_query_embedding(&self, norm_query: &str) -> Option<Vec<f32>> {
        let mut cache = self.query_embed_cache.lock().ok()?;
        let pos = cache.iter().position(|(k, _)| k == norm_query)?;
        let entry = cache.remove(pos)?;
        let vec = entry.1.clone();
        cache.push_front(entry);
        Some(vec)
    }

    pub(crate) fn store_query_embedding(&self, norm_query: String, vec: Vec<f32>) {
        if let Ok(mut cache) = self.query_embed_cache.lock() {
            if let Some(pos) = cache.iter().position(|(k, _)| k == &norm_query) {
                cache.remove(pos);
            }
            cache.push_front((norm_query, vec));
            while cache.len() > QUERY_EMBED_CACHE_CAP {
                cache.pop_back();
            }
        }
    }

    pub(crate) fn spawn_ai_cred_flags_refresh(self: &Arc<Self>) {
        if self
            .ai_cred_flags_refresh_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let guard = ArcBusyFlagGuard(Arc::clone(&self.ai_cred_flags_refresh_in_flight));
        let st = Arc::clone(self);
        tokio::spawn(async move {
            let _guard = guard;
            let creds = st.vault.load_ai_credentials().await;
            let has_cloud = creds
                .api_key_for_provider(&st.config.ai.provider)
                .is_some();
            let has_tavily = creds.tavily_api_key.is_some();
            st.store_ai_cred_flags(has_cloud, has_tavily);
        });
    }
}

pub(crate) struct BusyFlagGuard<'a>(pub(crate) &'a AtomicBool);

impl Drop for BusyFlagGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

pub(crate) struct ArcBusyFlagGuard(pub(crate) Arc<AtomicBool>);

impl Drop for ArcBusyFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn db_read_pool_serves_three_concurrent_readers_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("pool_test.sqlite");
        let key_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let (_writer, readers) =
            IndexDb::open_writer_and_readers_with_key(&db_path, Some(key_hex), 3).unwrap();
        assert_eq!(readers.len(), 3);
        let pool = Arc::new(DbReadPool::new(readers));
        assert_eq!(pool.len(), 3);

        // All 3 worker threads must acquire distinct WAL reader guards simultaneously and meet at
        // the barrier while holding their guards — if any two serialized on a single mutex, this
        // barrier would deadlock.
        let barrier = Arc::new(Barrier::new(3));
        let mut handles = Vec::new();
        for _ in 0..3 {
            let pool_c = Arc::clone(&pool);
            let bar_c = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let guard = pool_c.lock().expect("acquire reader slot");
                bar_c.wait();
                let stats = guard.stats(None).expect("stats on concurrent WAL reader");
                stats.document_count
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), 0);
        }
    }

    #[tokio::test]
    async fn libra_preemptive_lease_wakes_waiters_immediately_and_blocks_quiet_window() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = OmafindConfig::default();
        let db_path = dir.path().join("qos.sqlite");
        let db = IndexDb::open_with_key(&db_path, None).unwrap();
        let state = Arc::new(
            DaemonState::new(
                cfg,
                db,
                db_path,
                omafind_core::vault::SecretVault::in_memory(),
            )
            .unwrap(),
        );
        assert!(state.is_interactive_quiet(30));

        let start_gen = state.preempt_generation();
        let st_wait = Arc::clone(&state);
        let waiter = tokio::spawn(async move {
            st_wait.wait_for_preemption(start_gen).await;
            true
        });

        // Yield once so waiter registers its Notify listener, then acquire lease.
        tokio::task::yield_now().await;
        state.acquire_interactive_lease(30);
        assert!(state.has_active_interactive_lease());
        assert!(!state.is_interactive_quiet(1));

        let woken = tokio::time::timeout(Duration::from_millis(250), waiter)
            .await
            .expect("preemption notify must wake within 250ms")
            .unwrap();
        assert!(woken);

        state.release_interactive_lease();
        assert!(!state.has_active_interactive_lease());
    }
}
