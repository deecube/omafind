//! Shared daemon state, approval registry, cached Ollama health, and update pub/sub bus.

use omafind_core::config::OmafindConfig;
use omafind_core::db::{EntityIndex, IndexDb};
use omafind_core::ipc::SendOutcomePayload;
use omafind_core::ollama::{OllamaClient, OllamaHealth};
use omafind_core::policy::PolicyMatcher;
use omafind_core::vault::SecretVault;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Mutex as AsyncMutex};

const OLLAMA_HEALTH_CACHE_TTL: Duration = Duration::from_secs(5);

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
    pub(crate) pending_approvals: Mutex<HashMap<String, PendingApprovalState>>,
    pub(crate) email_sync_lock: Arc<AsyncMutex<()>>,
    pub(crate) embedding_busy: AtomicBool,
    health_cache: Mutex<Option<(Instant, OllamaHealth)>>,
    entity_index_cache: RwLock<(u64, Arc<EntityIndex>)>,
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
        let ollama = OllamaClient::new(&config.ollama.url)?;
        let (update_tx, _) = watch::channel((1u64, "init".to_string()));
        Ok(Self {
            config,
            policy,
            db,
            db_reader,
            db_file,
            vault,
            ollama,
            pending_approvals: Mutex::new(HashMap::new()),
            email_sync_lock: Arc::new(AsyncMutex::new(())),
            embedding_busy: AtomicBool::new(false),
            health_cache: Mutex::new(None),
            entity_index_cache: RwLock::new((0, Arc::new(EntityIndex::default()))),
            update_seq: AtomicU64::new(1),
            update_tx,
        })
    }

    /// Returns the cached in-memory `EntityIndex` in `<50ns` when fresh, or lazily rebuilds it
    /// from `db_reader` whenever `update_seq` advances (startup / new email / WhatsApp / file).
    pub fn entity_index(&self) -> Arc<EntityIndex> {
        let cur_seq = self.update_seq.load(Ordering::Acquire);
        if let Ok(guard) = self.entity_index_cache.read() {
            if guard.0 == cur_seq {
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
                *guard = (cur_seq, Arc::clone(&fresh));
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

    pub(crate) fn store_health(&self, health: &OllamaHealth) {
        if let Ok(mut guard) = self.health_cache.lock() {
            *guard = Some((Instant::now(), health.clone()));
        }
    }
}

pub(crate) struct BusyFlagGuard<'a>(pub(crate) &'a AtomicBool);

impl Drop for BusyFlagGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}
