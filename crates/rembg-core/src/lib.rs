//! `rembg-core` — remove image backgrounds with ONNX models.
//!
//! This crate is a complete Rust port of the Python `rembg` library. It keeps
//! the same model registry, path layout, download verification, preprocessing,
//! post-processing, matting and remote API behaviour.

pub mod cutout;
pub mod download;
pub mod error;
pub mod extras;
pub mod image_ops;
pub mod matting;
pub mod models;
pub mod onnx;
pub mod onnx_convert;
pub mod paths;
pub mod postprocess;
pub mod remote;
pub mod remove;
pub mod resize;
pub mod sam;
pub mod session;
pub(crate) mod url_guard;
pub mod vitmatte;

pub use error::{RembgError, Result};
pub use extras::{ParsedExtras, parse_bgcolor, parse_extras};
pub use models::{
    download_model, downloadable_model_names, model_has_usage_cost, model_is_local, model_names,
    model_requires_credentials, new_session, no_credentials_model_names, normalize_image,
};
pub use remove::{remove_bytes, remove_image, remove_to_png};
pub use session::{
    BoxSession, DefaultSessionFactory, Mask, PredictOptions, RemoveOptions, Session,
    SessionFactory, SessionOptions,
};

/// Library version reported by the CLI and HTTP API.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
