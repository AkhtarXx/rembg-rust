//! Bounded LRU session cache with single-flight construction.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rembg_core::Result;
use rembg_core::error::RembgError;
use rembg_core::session::{BoxSession, SessionFactory, SessionOptions};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;

/// Outcome broadcast to every caller waiting on one shared build.
type BuildOutcome = std::result::Result<BoxSession, String>;

/// Canonical key used inside the cache. `model` and `options` stay separate
/// fields so no string concatenation ambiguity can collide two requests.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    model: String,
    options: String,
}

impl CacheKey {
    fn new(model: &str, options: &SessionOptions) -> Self {
        Self {
            model: model.to_owned(),
            options: options_value(options).to_string(),
        }
    }
}

/// Format a float deterministically, including non-finite values that
/// `serde_json::Number` cannot represent.
fn json_number(value: f64) -> Value {
    serde_json::Number::from_f64(value)
        .map_or_else(|| Value::String(value.to_string()), Value::Number)
}

/// Hash a secret so cache keys remain distinct without retaining the raw key.
fn hash_secret(secret: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    hex::encode(hasher.finalize())
}

/// Canonical JSON value for every `SessionOptions` field.
///
/// Object keys are written in sorted order, so the serialization is
/// deterministic whether `serde_json`'s map is a `BTreeMap` or an insertion
/// ordered map. API keys are represented by their SHA-256 digest.
fn options_value(options: &SessionOptions) -> Value {
    json!({
        "api_key": options.api_key.as_deref().map(hash_secret),
        "model": &options.model,
        "model_path": options
            .model_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        "poll_timeout": options.poll_timeout.map(json_number),
        "providers": &options.providers,
        "sam_model": &options.sam_model,
        "sam_quant": options.sam_quant,
        "threads": options.threads,
        "timeout": options.timeout.map(json_number),
    })
}

/// Deterministic cache key incorporating the model name and all
/// [`SessionOptions`] fields.
pub fn cache_key(model: &str, options: &SessionOptions) -> String {
    json!({
        "model": model,
        "options": options_value(options),
    })
    .to_string()
}

/// Bounded LRU cache of model sessions.
pub struct SessionCache {
    max_size: usize,
    state: Mutex<CacheState>,
    builds: Semaphore,
}

impl fmt::Debug for SessionCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock_state();
        formatter
            .debug_struct("SessionCache")
            .field("max_size", &self.max_size)
            .field("len", &state.sessions.len())
            .field("pending_len", &state.pending.len())
            .finish()
    }
}

struct CacheState {
    sessions: HashMap<CacheKey, BoxSession>,
    order: VecDeque<CacheKey>,
    pending: HashMap<CacheKey, Arc<watch::Sender<Option<BuildOutcome>>>>,
}

impl CacheState {
    fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            order: VecDeque::new(),
            pending: HashMap::new(),
        }
    }

    /// Look up a cached session, marking it most-recently-used on a hit.
    fn get(&mut self, key: &CacheKey) -> Option<BoxSession> {
        let session = self.sessions.get(key).cloned()?;
        self.touch(key);
        Some(session)
    }

    fn touch(&mut self, key: &CacheKey) {
        self.order.retain(|existing| existing != key);
        self.order.push_back(key.clone());
    }

    /// Insert a freshly built session and evict least-recently-used entries
    /// until the cache fits within `max_size`.
    fn insert(&mut self, key: CacheKey, session: BoxSession, max_size: usize) {
        self.sessions.insert(key.clone(), session);
        self.touch(&key);
        while self.sessions.len() > max_size {
            let Some(evicted) = self.order.pop_front() else {
                break;
            };
            self.sessions.remove(&evicted);
        }
    }
}

impl SessionCache {
    pub fn new(max_size: usize) -> Self {
        let max_size = max_size.max(1);
        Self {
            max_size,
            state: Mutex::new(CacheState::new()),
            builds: Semaphore::new(max_size),
        }
    }

    pub fn max_size(&self) -> usize {
        self.max_size
    }

    pub fn len(&self) -> usize {
        self.lock_state().sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn pending_len(&self) -> usize {
        self.lock_state().pending.len()
    }

    fn lock_state(&self) -> MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Remove a pending entry and deliver an error to any remaining waiters.
    fn fail_pending(&self, key: &CacheKey, message: &str) {
        let sender = {
            let mut state = self.lock_state();
            state.pending.remove(key)
        };
        if let Some(sender) = sender {
            let _ = sender.send(Some(Err(message.to_owned())));
        }
    }

    /// Return a cached session or build it through `factory`.
    ///
    /// Concurrent misses for the same key share one build; at most `max_size`
    /// builds run at once; failed builds are delivered to every waiter and are
    /// not cached, so the next call retries.
    pub async fn get(
        self: &Arc<Self>,
        factory: Arc<dyn SessionFactory>,
        model: String,
        options: SessionOptions,
    ) -> Result<BoxSession> {
        let key = CacheKey::new(&model, &options);

        enum Action {
            Ready(BoxSession),
            Waiter(watch::Receiver<Option<BuildOutcome>>),
            Owner(JoinHandle<Result<BoxSession>>),
        }

        let action = {
            let mut state = self.lock_state();
            if let Some(session) = state.get(&key) {
                Action::Ready(session)
            } else if let Some(sender) = state.pending.get(&key) {
                Action::Waiter(sender.subscribe())
            } else {
                let (sender, _) = watch::channel(None);
                let sender = Arc::new(sender);
                state.pending.insert(key.clone(), Arc::clone(&sender));
                drop(state);

                // The build runs in a detached task so dropping or cancelling
                // any caller (including the owner) cannot strand waiters or
                // leak a pending entry.
                let handle = tokio::spawn(run_build(
                    Arc::clone(self),
                    key.clone(),
                    factory,
                    model,
                    options,
                    sender,
                ));
                Action::Owner(handle)
            }
        };

        match action {
            Action::Ready(session) => Ok(session),
            Action::Waiter(receiver) => wait_for_outcome(receiver).await,
            Action::Owner(handle) => match handle.await {
                Ok(result) => result,
                Err(join_error) => {
                    let message = format!("session build task failed: {join_error}");
                    self.fail_pending(&key, &message);
                    Err(RembgError::Other(message))
                }
            },
        }
    }
}

async fn wait_for_outcome(
    mut receiver: watch::Receiver<Option<BuildOutcome>>,
) -> Result<BoxSession> {
    let outcome = loop {
        let current = (*receiver.borrow_and_update()).clone();
        if let Some(outcome) = current {
            break outcome;
        }
        if receiver.changed().await.is_err() {
            return Err(RembgError::Other(
                "session build cancelled before producing a result".to_owned(),
            ));
        }
    };

    match outcome {
        Ok(session) => Ok(session),
        Err(message) => Err(RembgError::Other(message)),
    }
}

/// Publishes the build outcome and removes the pending entry in every path,
/// including cancellation or panic of the orchestrating task.
struct PendingGuard {
    cache: Arc<SessionCache>,
    key: CacheKey,
    sender: Arc<watch::Sender<Option<BuildOutcome>>>,
    finished: bool,
}

impl PendingGuard {
    fn succeed(&mut self, session: &BoxSession) {
        {
            let mut state = self.cache.lock_state();
            state.pending.remove(&self.key);
            state.insert(self.key.clone(), session.clone(), self.cache.max_size);
        }
        let _ = self.sender.send(Some(Ok(session.clone())));
        self.finished = true;
    }

    fn fail(&mut self, message: String) {
        {
            let mut state = self.cache.lock_state();
            state.pending.remove(&self.key);
        }
        let _ = self.sender.send(Some(Err(message)));
        self.finished = true;
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.fail("session build was cancelled".to_owned());
        }
    }
}

async fn run_build(
    cache: Arc<SessionCache>,
    key: CacheKey,
    factory: Arc<dyn SessionFactory>,
    model: String,
    options: SessionOptions,
    sender: Arc<watch::Sender<Option<BuildOutcome>>>,
) -> Result<BoxSession> {
    let mut guard = PendingGuard {
        cache: Arc::clone(&cache),
        key,
        sender,
        finished: false,
    };

    // Wait for a build slot before starting the blocking construction. Waiting
    // here still counts as pending, but not as an active build.
    let permit = match cache.builds.acquire().await {
        Ok(permit) => permit,
        Err(error) => {
            let message = format!("session build semaphore closed: {error}");
            guard.fail(message.clone());
            return Err(RembgError::Other(message));
        }
    };

    let build_result = tokio::task::spawn_blocking(move || factory.create(&model, &options)).await;
    drop(permit);

    let result = match build_result {
        Ok(result) => result,
        Err(join_error) => Err(RembgError::Other(format!(
            "session build task failed: {join_error}"
        ))),
    };

    match result {
        Ok(session) => {
            guard.succeed(&session);
            Ok(session)
        }
        Err(error) => {
            guard.fail(error.to_string());
            Err(error)
        }
    }
}
