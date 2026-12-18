//! Error types for the rembg core library.

use std::path::PathBuf;

use thiserror::Error;

/// Every fallible operation in rembg returns this error type.
#[derive(Debug, Error)]
pub enum RembgError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("No session class found for model '{0}'")]
    UnsupportedModel(String),

    #[error("model_path is required")]
    ModelPathRequired,

    #[error("model_path must be within the models directory: {0}")]
    ModelPathOutside(PathBuf),

    #[error("{0}")]
    MissingApiKey(String),

    #[error("invalid SAM prompt: {0}")]
    InvalidPrompt(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    #[error("download error: {0}")]
    Download(String),

    #[error("{0}")]
    HashMismatch(String),

    #[error("{0}")]
    UnsupportedHash(String),

    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    #[error("HTTP error: {0}")]
    Http(String),

    #[error("{0}")]
    Remote(String),

    #[error("matting failed: {0}")]
    Matting(String),

    #[error("invalid extras: {0}")]
    Extras(String),

    #[error("{0}")]
    Other(String),
}

/// Convenient result alias used across the workspace.
pub type Result<T> = std::result::Result<T, RembgError>;
