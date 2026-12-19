//! Session trait and shared option types.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use image::{DynamicImage, GrayImage};

use crate::error::Result;

/// A single-channel 8-bit mask, matching Pillow's `L` mode.
pub type Mask = GrayImage;

/// Options used to construct a session.
///
/// The fields mirror the kwargs accepted by the Python implementation. Unknown
/// keys are rejected by [`crate::extras::parse_extras`] before they get here.
#[derive(Clone, Default)]
pub struct SessionOptions {
    /// Path to a custom ONNX model. Must live under the rembg model directories.
    pub model_path: Option<PathBuf>,
    /// Requested execution providers, e.g. `CUDAExecutionProvider`.
    pub providers: Vec<String>,
    /// SAM checkpoint name (allowlisted in `sam::SAM_MODELS`).
    pub sam_model: Option<String>,
    /// Use the quantized SAM encoder/decoder.
    pub sam_quant: bool,
    /// API key for remote sessions. Falls back to the session's environment variable.
    pub api_key: Option<String>,
    /// Remote model id (Atlas Cloud).
    pub model: Option<String>,
    /// HTTP timeout in seconds for remote sessions.
    pub timeout: Option<f64>,
    /// Poll timeout in seconds for Atlas Cloud.
    pub poll_timeout: Option<f64>,
    /// Inference threads (falls back to `OMP_NUM_THREADS`).
    pub threads: Option<usize>,
    /// Maximum number of ONNX session replicas per loaded local model.
    /// `None` uses the memory-aware automatic policy.
    pub session_replicas: Option<usize>,
}

impl std::fmt::Debug for SessionOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionOptions")
            .field("model_path", &self.model_path)
            .field("providers", &self.providers)
            .field("sam_model", &self.sam_model)
            .field("sam_quant", &self.sam_quant)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .field("poll_timeout", &self.poll_timeout)
            .field("threads", &self.threads)
            .field("session_replicas", &self.session_replicas)
            .finish()
    }
}

/// Models that load a user-supplied ONNX file via `model_path`.
const CUSTOM_MODEL_NAMES: &[&str] = &["u2net_custom", "dis_custom", "ben_custom"];

/// Normalize a custom model path for cache keys without requiring the file to
/// exist. Existing paths are canonicalized (resolving symlinks and `..`);
/// missing paths are expanded and normalized lexically.
fn canonical_model_path(path: &Path) -> PathBuf {
    let expanded = match path.to_str() {
        Some(text) => crate::paths::expand_user(text),
        None => path.to_path_buf(),
    };
    if let Ok(canonical) = std::fs::canonicalize(&expanded) {
        return canonical;
    }
    let absolute = if expanded.is_absolute() {
        expanded
    } else if let Ok(current_dir) = std::env::current_dir() {
        current_dir.join(expanded)
    } else {
        expanded
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

impl SessionOptions {
    /// Return a copy containing only the options that affect a session for
    /// `model`.
    ///
    /// Cache keys use this projection so model-irrelevant extras (for example
    /// an `api_key` passed with a local ONNX model) cannot thrash the session
    /// cache. Local regular models use providers/threads, custom models also
    /// use the canonical `model_path`, SAM uses `sam_model`/`sam_quant`, and
    /// remote models use their API key/timeouts plus the Atlas Cloud remote
    /// model id (withoutBG ignores the unused remote model field).
    pub fn cache_key_options(&self, model: &str) -> Self {
        let mut normalized = Self {
            providers: self.providers.clone(),
            threads: self.threads,
            session_replicas: self.session_replicas,
            ..Self::default()
        };
        if model == "sam" {
            normalized.sam_model = self.sam_model.clone();
            normalized.sam_quant = self.sam_quant;
        } else if crate::models::model_requires_credentials(model) {
            normalized.api_key = self.api_key.clone();
            normalized.timeout = self.timeout;
            if model != "withoutbg" {
                normalized.model = self.model.clone();
                normalized.poll_timeout = self.poll_timeout;
            }
        } else if CUSTOM_MODEL_NAMES.contains(&model) {
            normalized.model_path = self.model_path.as_deref().map(canonical_model_path);
        }
        normalized
    }
}

/// Whether computing a cache key for this model may touch the filesystem
/// (custom ONNX paths are canonicalized). Callers on async worker threads can
/// use this to offload key computation to a blocking thread.
pub fn cache_key_needs_blocking(model: &str, options: &SessionOptions) -> bool {
    CUSTOM_MODEL_NAMES.contains(&model) && options.model_path.is_some()
}

/// Per-prediction options that do not affect which session is built.
#[derive(Debug, Clone, Default)]
pub struct PredictOptions {
    /// JSON prompt for SAM: an array of point/rectangle marks.
    pub sam_prompt: Option<serde_json::Value>,
    /// Cloth category alias used by `u2net_cloth_seg`.
    pub cc: Option<String>,
    /// Cloth category used by `u2net_cloth_seg`.
    pub cloth_category: Option<String>,
    /// `ViTMatte` checkpoint variant.
    pub vitmatte_model: Option<String>,
}

/// Options controlling background removal and edge handling.
#[derive(Debug, Clone)]
pub struct RemoveOptions {
    pub alpha_matting: bool,
    pub alpha_matting_foreground_threshold: i32,
    pub alpha_matting_background_threshold: i32,
    pub alpha_matting_erode_size: i32,
    pub only_mask: bool,
    pub post_process_mask: bool,
    pub decontaminate: bool,
    pub vitmatte: bool,
    pub vitmatte_model: Option<String>,
    pub bgcolor: Option<[u8; 4]>,
    pub putalpha: bool,
    pub predict: PredictOptions,
}

impl Default for RemoveOptions {
    fn default() -> Self {
        Self {
            alpha_matting: false,
            alpha_matting_foreground_threshold: 240,
            alpha_matting_background_threshold: 10,
            alpha_matting_erode_size: 10,
            only_mask: false,
            post_process_mask: false,
            decontaminate: false,
            vitmatte: false,
            vitmatte_model: None,
            bgcolor: None,
            putalpha: false,
            predict: PredictOptions::default(),
        }
    }
}

/// A background-removal model session.
///
/// Implementations must be safe to share across request threads. Sessions that
/// own an ONNX Runtime session use interior mutability because `ort::Session::run`
/// requires `&mut self`.
pub trait Session: Send + Sync {
    /// Registered model name, e.g. `"u2net"` or `"bria-rmbg"`.
    fn model_name(&self) -> &str;

    /// Predict one or more masks matching the input image dimensions.
    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<Mask>>;

    /// Whether inference runs on this machine (false for cloud APIs).
    fn is_local(&self) -> bool {
        true
    }

    /// Whether constructing the session needs a credential.
    fn requires_credentials(&self) -> bool {
        false
    }

    /// Whether each prediction bills the user.
    fn has_usage_cost(&self) -> bool {
        false
    }
}

/// Shared handle to a session.
pub type BoxSession = Arc<dyn Session>;

/// Creates sessions by model name. The server uses this seam for its bounded
/// session cache and for deterministic tests.
pub trait SessionFactory: Send + Sync {
    fn create(&self, model: &str, options: &SessionOptions) -> Result<BoxSession>;
}

/// Production factory backed by [`crate::new_session`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultSessionFactory;

impl SessionFactory for DefaultSessionFactory {
    fn create(&self, model: &str, options: &SessionOptions) -> Result<BoxSession> {
        crate::new_session(model, options)
    }
}
