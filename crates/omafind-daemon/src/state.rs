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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Mutex as AsyncMutex};

const OLLAMA_HEALTH_CACHE_TTL: Duration = Duration::from_secs(20);
const STATS_CACHE_TTL: Duration = Duration::from_secs(20);
const MAIL_DIGEST_CACHE_TTL: Duration = Duration::from_secs(60);
const AI_CRED_FLAGS_TTL: Duration = Duration::from_secs(60);
const QUERY_EMBED_CACHE_CAP: usize = 64;

type MailDigestCacheKey = (u32, usize);
type MailDigestCacheEntry = (u64, Instant, MailDigest);

pub(crate) struct PendingApprovalState {
    pub(crate) waiter: Option<oneshot::Sender<SendOutcomePayload>>,
    pub(crate) challenge: String,
}

pub struct DaemonState {
    pub config: OmafindConfig,
    pub policy: PolicyMatcher,
    pub db: Arc<Mutex<IndexDb>>,
    /// Dedicated read-only SQLite WAL connection so interactive search/IPC reads never
    /// stall behind background indexing, IMAP/WhatsApp sync, or embedding write locks.
    pub db_reader: Arc<Mutex<IndexDb>>,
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
        Self::new_inner(config, Arc::clone(&db_arc), db_arc, db_file, vault)
    }

    pub fn new_with_reader(
        config: OmafindConfig,
        db: IndexDb,
        db_reader: IndexDb,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        Self::new_inner(
            config,
            Arc::new(Mutex::new(db)),
            Arc::new(Mutex::new(db_reader)),
            db_file,
            vault,
        )
    }

    fn new_inner(
        config: OmafindConfig,
        db: Arc<Mutex<IndexDb>>,
        db_reader: Arc<Mutex<IndexDb>>,
        db_file: PathBuf,
        vault: SecretVault,
    ) -> Result<Self, String> {
        let policy = PolicyMatcher::from_config(&config)?;
        let ollama = OllamaClient::new(&config.ollama.url)?.with_thinking(config.ollama.thinking);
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

    /// Records interactive user activity so background embedding & historical IMAP backfill yield.
    pub fn mark_interactive_activity(&self) {
        let now = omafind_core::util::unix_secs().max(0) as u64;
        self.interactive_activity_secs.store(now, Ordering::Relaxed);
    }

    /// Returns `true` when no interactive query/AI turn has fired within the last `quiet_secs`.
    pub fn is_interactive_quiet(&self, quiet_secs: u64) -> bool {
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
