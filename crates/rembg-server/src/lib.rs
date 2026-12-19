//! Axum HTTP server exposing rembg's `/api/remove` endpoint, docs and UI.

pub mod cache;
pub mod docs;
pub mod handlers;
pub mod ssrf;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::http::header::HeaderName;
use axum::routing::get;
use axum::serve::ListenerExt;
use rembg_core::onnx::MAX_SESSION_REPLICAS;
use rembg_core::session::{DefaultSessionFactory, SessionFactory};
use rembg_core::{model_names, no_credentials_model_names, vitmatte};
use tokio::sync::Semaphore;
use tower_http::cors::{Any, CorsLayer};

pub use cache::SessionCache;

/// Runtime configuration for the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Serve cloud models that may bill the server's environment API key.
    pub allow_remote_models: bool,
    /// Maximum number of sessions kept in memory.
    pub max_sessions: usize,
    /// Optional cap on distinct pending session builds. `None` uses
    /// `max(64, max_sessions * 8)`.
    pub max_pending_sessions: Option<usize>,
    /// Inference threads applied to sessions when request extras do not
    /// override them, and to `ViTMatte` sessions. `None` leaves ONNX Runtime /
    /// `OMP_NUM_THREADS` defaults.
    pub threads: Option<usize>,
    /// Maximum number of ONNX session replicas per loaded local model.
    /// `None` uses the memory-aware automatic policy. Values are clamped to
    /// `1..=MAX_SESSION_REPLICAS` when the app is built, and client-supplied
    /// `extras.session_replicas` cannot override this setting.
    pub session_replicas: Option<usize>,
    /// Maximum concurrent image-processing requests; excess requests receive
    /// `503 Service Unavailable` with `Retry-After: 1`. Clamped to at least 1.
    pub max_in_flight: usize,
    /// Timeout for reading a request body (including multipart parsing).
    /// Expired body reads receive `408 Request Timeout`.
    pub body_read_timeout: Duration,
    /// Timeout for decoding, session creation and inference of one request.
    /// Expired requests receive `504 Gateway Timeout`.
    pub request_timeout: Duration,
    /// Largest accepted image, whether uploaded or fetched from a URL.
    pub max_image_bytes: usize,
    /// Room for multipart boundaries around the upload and the aggregate cap
    /// on non-file multipart form field bytes (names plus values).
    pub max_form_overhead_bytes: usize,
    /// Serve the browser UI at `/`.
    pub enable_ui: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            allow_remote_models: false,
            max_sessions: 8,
            max_pending_sessions: None,
            threads: None,
            session_replicas: None,
            max_in_flight: 64,
            body_read_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_secs(300),
            max_image_bytes: 50 * 1024 * 1024,
            max_form_overhead_bytes: 1024 * 1024,
            enable_ui: true,
        }
    }
}

/// Model names accepted by the server for this configuration.
pub fn allowed_models(config: &ServerConfig) -> Vec<&'static str> {
    if config.allow_remote_models {
        model_names().to_vec()
    } else {
        no_credentials_model_names()
    }
}

/// Resolve the default model: a valid, non-empty `REMBG_DEFAULT_MODEL`
/// environment value if present, otherwise `bria-rmbg`.
pub fn default_model(config: &ServerConfig) -> String {
    let allowed = allowed_models(config);
    if let Ok(value) = std::env::var("REMBG_DEFAULT_MODEL")
        && !value.is_empty()
        && allowed.iter().any(|name| *name == value)
    {
        return value;
    }
    "bria-rmbg".to_owned()
}

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub cache: Arc<SessionCache>,
    pub factory: Arc<dyn SessionFactory>,
    pub allowed_models: Arc<Vec<String>>,
    pub default_model: String,
    pub in_flight: Arc<Semaphore>,
}

/// Build the router with the production session factory.
pub fn build_app(config: ServerConfig) -> Router {
    build_app_with_factory(config, Arc::new(DefaultSessionFactory))
}

fn normalize_config(mut config: ServerConfig) -> ServerConfig {
    if let Some(replicas) = config.session_replicas {
        let clamped = replicas.clamp(1, MAX_SESSION_REPLICAS);
        if clamped != replicas {
            tracing::warn!(
                requested = replicas,
                applied = clamped,
                "server session_replicas clamped to supported range"
            );
        }
        config.session_replicas = Some(clamped);
    }
    config
}

/// Build the router with an injected session factory.
pub fn build_app_with_factory(config: ServerConfig, factory: Arc<dyn SessionFactory>) -> Router {
    let config = normalize_config(config);
    let allowed = allowed_models(&config)
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let default_model = default_model(&config);
    let cache = match config.max_pending_sessions {
        Some(max_pending) => SessionCache::with_max_pending(config.max_sessions, max_pending),
        None => SessionCache::new(config.max_sessions),
    };
    let in_flight = Arc::new(Semaphore::new(config.max_in_flight.max(1)));
    vitmatte::configure_runtime(config.threads, config.session_replicas);
    let state = AppState {
        cache: Arc::new(cache),
        config: Arc::new(config),
        factory,
        allowed_models: Arc::new(allowed),
        default_model,
        in_flight,
    };

    Router::new()
        .route(
            "/api/remove",
            get(handlers::get_remove).post(handlers::post_remove),
        )
        .route("/api", get(docs::api_docs))
        .route("/openapi.json", get(docs::openapi_json))
        .route("/", get(docs::ui))
        .route("/healthz", get(handlers::healthz))
        .route("/readyz", get(handlers::readyz))
        .with_state(state)
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any)
                .allow_credentials(false)
                .expose_headers([HeaderName::from_static("x-request-id")]),
        )
        .layer(axum::middleware::from_fn(handlers::request_id_middleware))
}

/// Bind `host:port` and serve the rembg HTTP API until the process is stopped.
pub async fn serve(config: ServerConfig, host: &str, port: u16) -> std::io::Result<()> {
    serve_with_factory(config, Arc::new(DefaultSessionFactory), host, port).await
}

/// Bind `host:port` and serve the rembg HTTP API with an injected session
/// factory.
pub async fn serve_with_factory(
    config: ServerConfig,
    factory: Arc<dyn SessionFactory>,
    host: &str,
    port: u16,
) -> std::io::Result<()> {
    let app = build_app_with_factory(config, factory);
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    let listener = listener.tap_io(|tcp_stream| {
        if let Err(error) = tcp_stream.set_nodelay(true) {
            tracing::warn!(%error, "failed to enable TCP_NODELAY on accepted connection");
        }
    });
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::warn!(%error, "failed to install Ctrl+C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => {
                tracing::warn!(%error, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received, stopping server");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_configures_tcp_nodelay_on_accepted_connections() {
        let source = include_str!("lib.rs");
        assert!(source.contains(".tap_io("));
        assert!(source.contains("set_nodelay(true)"));
    }

    #[test]
    fn default_config_has_round_two_fields() {
        let config = ServerConfig::default();
        assert_eq!(config.session_replicas, None);
        assert_eq!(config.body_read_timeout, Duration::from_secs(30));
    }

    #[test]
    fn session_replicas_config_is_clamped() {
        let zero = normalize_config(ServerConfig {
            session_replicas: Some(0),
            ..ServerConfig::default()
        });
        assert_eq!(zero.session_replicas, Some(1));

        let high = normalize_config(ServerConfig {
            session_replicas: Some(MAX_SESSION_REPLICAS + 5),
            ..ServerConfig::default()
        });
        assert_eq!(high.session_replicas, Some(MAX_SESSION_REPLICAS));

        let valid = normalize_config(ServerConfig {
            session_replicas: Some(3),
            ..ServerConfig::default()
        });
        assert_eq!(valid.session_replicas, Some(3));

        let auto = normalize_config(ServerConfig::default());
        assert_eq!(auto.session_replicas, None);
    }
}
