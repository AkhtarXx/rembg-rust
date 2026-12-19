//! Bounded LRU session cache with single-flight construction.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use rembg_core::Result;
use rembg_core::error::RembgError;
use rembg_core::session::{BoxSession, SessionFactory, SessionOptions};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;
use tracing::Instrument;

/// Error detail returned when the pending-build queue is full.
pub const BUILD_QUEUE_FULL: &str = "session build queue is full";

/// Classification of a failed session build preserved for waiters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildErrorKind {
    InvalidInput,
    UnsupportedModel,
    ModelPathRequired,
    ModelPathOutside,
    MissingApiKey,
    InvalidPrompt,
    Extras,
    Image,
    Other,
}

/// Lightweight, cloneable error shared with every waiter of a failed build.
///
/// `RembgError` is not `Clone` (it can hold `std::io::Error`), so the cache
/// keeps the variant kind and its inner message and reconstructs an equivalent
/// `RembgError` for the owner and every waiter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildError {
    pub kind: BuildErrorKind,
    pub message: String,
}

impl BuildError {
    pub fn from_error(error: &RembgError) -> Self {
        let kind = match error {
            RembgError::InvalidInput(_) => BuildErrorKind::InvalidInput,
            RembgError::UnsupportedModel(_) => BuildErrorKind::UnsupportedModel,
            RembgError::ModelPathRequired => BuildErrorKind::ModelPathRequired,
            RembgError::ModelPathOutside(_) => BuildErrorKind::ModelPathOutside,
            RembgError::MissingApiKey(_) => BuildErrorKind::MissingApiKey,
            RembgError::InvalidPrompt(_) => BuildErrorKind::InvalidPrompt,
            RembgError::Extras(_) => BuildErrorKind::Extras,
            RembgError::Image(_) => BuildErrorKind::Image,
            _ => BuildErrorKind::Other,
        };
        let message = match error {
            RembgError::InvalidInput(message)
            | RembgError::UnsupportedModel(message)
            | RembgError::MissingApiKey(message)
            | RembgError::InvalidPrompt(message)
            | RembgError::Extras(message) => message.clone(),
            RembgError::ModelPathRequired => "model_path is required".to_owned(),
            RembgError::ModelPathOutside(path) => path.to_string_lossy().into_owned(),
            RembgError::Image(_) => "Invalid image data.".to_owned(),
            other => other.to_string(),
        };
        Self { kind, message }
    }

    pub fn other(message: impl Into<String>) -> Self {
        Self {
            kind: BuildErrorKind::Other,
            message: message.into(),
        }
    }

    pub fn to_error(&self) -> RembgError {
        match self.kind {
            BuildErrorKind::InvalidInput => RembgError::InvalidInput(self.message.clone()),
            BuildErrorKind::UnsupportedModel => RembgError::UnsupportedModel(self.message.clone()),
            BuildErrorKind::ModelPathRequired => RembgError::ModelPathRequired,
            BuildErrorKind::ModelPathOutside => {
                RembgError::ModelPathOutside(PathBuf::from(&self.message))
            }
            BuildErrorKind::MissingApiKey => RembgError::MissingApiKey(self.message.clone()),
            BuildErrorKind::InvalidPrompt => RembgError::InvalidPrompt(self.message.clone()),
            BuildErrorKind::Extras => RembgError::Extras(self.message.clone()),
            BuildErrorKind::Image => RembgError::InvalidInput(self.message.clone()),
            BuildErrorKind::Other => RembgError::Other(self.message.clone()),
        }
    }
}

/// Outcome broadcast to every caller waiting on one shared build.
type BuildOutcome = std::result::Result<BoxSession, BuildError>;

/// Canonical key used inside the cache. `model` and `options` stay separate
/// fields so no string concatenation ambiguity can collide two requests.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    model: String,
    options: String,
}

impl CacheKey {
    fn new(model: &str, options: &SessionOptions) -> Self {
        let normalized = options.cache_key_options(model);
        Self {
            model: model.to_owned(),
            options: options_value(&normalized).to_string(),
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
        "session_replicas": options.session_replicas,
        "threads": options.threads,
        "timeout": options.timeout.map(json_number),
    })
}

/// Deterministic cache key incorporating the model name and only the
/// [`SessionOptions`] fields relevant to that model.
///
/// See [`SessionOptions::cache_key_options`] for the per-model projection:
/// local models ignore remote/API/SAM fields, custom models include the
/// canonical `model_path`, SAM includes its checkpoint options, and remote
/// models include their API key digest and timeout/model settings.
pub fn cache_key(model: &str, options: &SessionOptions) -> String {
    let normalized = options.cache_key_options(model);
    json!({
        "model": model,
        "options": options_value(&normalized),
    })
    .to_string()
}

/// Bounded LRU cache of model sessions.
pub struct SessionCache {
    max_size: usize,
    max_pending: usize,
    state: Mutex<CacheState>,
    builds: Semaphore,
}

impl fmt::Debug for SessionCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock_state();
        formatter
            .debug_struct("SessionCache")
            .field("max_size", &self.max_size)
            .field("max_pending", &self.max_pending)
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
        let max_pending = max_size.saturating_mul(8).max(64);
        Self::with_max_pending(max_size, max_pending)
    }

    /// Create a cache with explicit session and pending-build limits.
    ///
    /// `max_pending` bounds the number of distinct in-flight session builds
    /// (including builds waiting for a construction slot) so a client cannot
    /// exhaust memory by cycling through unique keys.
    pub fn with_max_pending(max_size: usize, max_pending: usize) -> Self {
        let max_size = max_size.max(1);
        let max_pending = max_pending.max(1);
        Self {
            max_size,
            max_pending,
            state: Mutex::new(CacheState::new()),
            builds: Semaphore::new(max_size),
        }
    }

    pub fn max_size(&self) -> usize {
        self.max_size
    }

    pub fn max_pending(&self) -> usize {
        self.max_pending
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
    fn fail_pending(&self, key: &CacheKey, error: BuildError) {
        let sender = {
            let mut state = self.lock_state();
            state.pending.remove(key)
        };
        if let Some(sender) = sender {
            let _ = sender.send(Some(Err(error)));
        }
    }

    /// Return a cached session or build it through `factory`.
    ///
    /// Concurrent misses for the same key share one build; at most `max_size`
    /// builds run at once and at most `max_pending` distinct keys may be
    /// pending, otherwise [`BUILD_QUEUE_FULL`] is returned without spawning a
    /// task. Failed builds are delivered to every waiter and are not cached,
    /// so the next call retries.
    pub async fn get(
        self: &Arc<Self>,
        factory: Arc<dyn SessionFactory>,
        model: String,
        options: SessionOptions,
    ) -> Result<BoxSession> {
        // Custom model paths are canonicalized with a filesystem call. Keep
        // that blocking work off async worker threads for request paths.
        let key = if rembg_core::session::cache_key_needs_blocking(&model, &options) {
            let key_model = model.clone();
            let key_options = options.clone();
            match tokio::task::spawn_blocking(move || CacheKey::new(&key_model, &key_options)).await
            {
                Ok(key) => key,
                Err(error) => {
                    return Err(RembgError::Other(format!(
                        "cache key computation task failed: {error}"
                    )));
                }
            }
        } else {
            CacheKey::new(&model, &options)
        };

        enum Action {
            Ready(BoxSession),
            Waiter(watch::Receiver<Option<BuildOutcome>>),
            Owner(JoinHandle<Result<BoxSession>>),
            Full,
        }

        let action = {
            let mut state = self.lock_state();
            if let Some(session) = state.get(&key) {
                Action::Ready(session)
            } else if let Some(sender) = state.pending.get(&key) {
                Action::Waiter(sender.subscribe())
            } else if state.pending.len() >= self.max_pending {
                Action::Full
            } else {
                let (sender, _) = watch::channel(None);
                let sender = Arc::new(sender);
                state.pending.insert(key.clone(), Arc::clone(&sender));
                drop(state);

                // The build runs in a detached task so dropping or cancelling
                // any caller (including the owner) cannot strand waiters or
                // leak a pending entry.
                let build_span = tracing::Span::current();
                let handle = tokio::spawn(
                    run_build(
                        Arc::clone(self),
                        key.clone(),
                        factory,
                        model,
                        options,
                        sender,
                    )
                    .instrument(build_span),
                );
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
                    self.fail_pending(&key, BuildError::other(message.clone()));
                    Err(RembgError::Other(message))
                }
            },
            Action::Full => Err(RembgError::Other(BUILD_QUEUE_FULL.to_owned())),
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
        Err(error) => Err(error.to_error()),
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

    fn fail(&mut self, error: BuildError) {
        {
            let mut state = self.cache.lock_state();
            state.pending.remove(&self.key);
        }
        let _ = self.sender.send(Some(Err(error)));
        self.finished = true;
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.fail(BuildError::other("session build was cancelled"));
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
    let started = Instant::now();

    // Wait for a build slot before starting the blocking construction. Waiting
    // here still counts as pending, but not as an active build.
    let permit = match cache.builds.acquire().await {
        Ok(permit) => permit,
        Err(error) => {
            let message = format!("session build semaphore closed: {error}");
            guard.fail(BuildError::other(message.clone()));
            return Err(RembgError::Other(message));
        }
    };

    tracing::debug!(model = %model, "building session");
    let log_model = model.clone();
    let build_result = tokio::task::spawn_blocking(move || {
        rembg_core::onnx::with_replica_override(options.session_replicas, || {
            factory.create(&model, &options)
        })
    })
    .await;
    drop(permit);

    let result = match build_result {
        Ok(result) => result,
        Err(join_error) => Err(RembgError::Other(format!(
            "session build task failed: {join_error}"
        ))),
    };

    match result {
        Ok(session) => {
            tracing::debug!(
                model = %log_model,
                elapsed_ms = started.elapsed().as_millis(),
                "session built"
            );
            guard.succeed(&session);
            Ok(session)
        }
        Err(error) => {
            tracing::warn!(
                model = %log_model,
                elapsed_ms = started.elapsed().as_millis(),
                %error,
                "session build failed"
            );
            guard.fail(BuildError::from_error(&error));
            Err(error)
        }
    }
}
