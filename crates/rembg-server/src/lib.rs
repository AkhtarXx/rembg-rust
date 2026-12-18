//! Axum HTTP server exposing rembg's `/api/remove` endpoint, docs and UI.

pub mod cache;
pub mod ssrf;

use std::sync::Arc;

use axum::Router;
use rembg_core::session::{DefaultSessionFactory, SessionFactory};

pub use cache::SessionCache;

/// Runtime configuration for the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Serve cloud models that may bill the server's environment API key.
    pub allow_remote_models: bool,
    /// Maximum number of sessions kept in memory.
    pub max_sessions: usize,
    /// Largest accepted image, whether uploaded or fetched from a URL.
    pub max_image_bytes: usize,
    /// Room for multipart boundaries and form fields around the upload.
    pub max_form_overhead_bytes: usize,
    /// Serve the browser UI at `/`.
    pub enable_ui: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            allow_remote_models: false,
            max_sessions: 8,
            max_image_bytes: 50 * 1024 * 1024,
            max_form_overhead_bytes: 1024 * 1024,
            enable_ui: true,
        }
    }
}

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub cache: Arc<SessionCache>,
    pub factory: Arc<dyn SessionFactory>,
}

/// Build the router with the production session factory.
pub fn build_app(config: ServerConfig) -> Router {
    build_app_with_factory(config, Arc::new(DefaultSessionFactory))
}

/// Build the router with an injected session factory.
pub fn build_app_with_factory(config: ServerConfig, factory: Arc<dyn SessionFactory>) -> Router {
    let _ = factory;
    let state = AppState {
        cache: Arc::new(SessionCache::new(config.max_sessions)),
        config: Arc::new(config),
        factory,
    };
    Router::new().with_state(state)
}

/// Bind `host:port` and serve the rembg HTTP API until the process is stopped.
pub async fn serve(config: ServerConfig, host: &str, port: u16) -> std::io::Result<()> {
    let app = build_app(config);
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, app).await
}
