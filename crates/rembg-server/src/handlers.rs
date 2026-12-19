//! HTTP handlers for background removal, health checks and shared parameter
//! validation.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::{StreamExt, stream};
use multer::Multipart;
use rembg_core::error::RembgError;
use rembg_core::{
    ParsedExtras, RemoveOptions, VERSION, parse_bgcolor, parse_extras, remove_to_png,
};
use serde_json::json;
use tokio::sync::oneshot;
use tracing::Instrument;

use crate::AppState;
use crate::ssrf::{self, FetchError};

const MAX_IMAGE_ERROR: &str = "Image exceeds maximum size.";
const MAX_FORM_FIELDS_ERROR: &str = "Too many multipart form fields.";
const MAX_FORM_OVERHEAD_ERROR: &str = "Form fields exceed maximum size.";
const MAX_EXTRAS_SIZE_ERROR: &str = "The extras field exceeds maximum size.";
const MAX_CLIENT_DETAIL_CHARS: usize = 128;

/// Maximum number of multipart fields accepted in one upload request.
const MAX_FORM_FIELDS: usize = 32;
/// Maximum size of the `extras` form field (independent of total body size).
const MAX_EXTRAS_FIELD_BYTES: usize = 256 * 1024;

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// After an upload crosses the limit we drain a bounded amount of the rest of
/// the request body so clients that are still sending a chunked upload can
/// receive the 413 response instead of a connection reset.
const MAX_DRAIN_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
struct RequestId(String);

fn request_id_from(request: &Request) -> String {
    request
        .extensions()
        .get::<RequestId>()
        .map(|id| id.0.clone())
        .unwrap_or_default()
}

/// `GET /healthz` — liveness probe with the crate version.
pub async fn healthz() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok", "version": VERSION }))
}

/// `GET /readyz` — readiness probe once the HTTP listener is serving.
pub async fn readyz() -> Json<serde_json::Value> {
    Json(json!({ "status": "ready" }))
}

/// Assign a unique `x-request-id` response header and log request completion.
pub async fn request_id_middleware(mut request: Request, next: Next) -> Response {
    let request_id = format!("{:016x}", REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed));
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let started = Instant::now();
    request
        .extensions_mut()
        .insert(RequestId(request_id.clone()));
    let span = tracing::info_span!(
        "request",
        request_id = %request_id,
        method = %method,
        path = %path
    );
    let mut response = next.run(request).instrument(span).await;
    let status = response.status();
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response.headers_mut().insert("x-request-id", value);
    }
    let elapsed_ms = started.elapsed().as_millis();
    if status.is_server_error() {
        tracing::warn!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status.as_u16(),
            elapsed_ms,
            "request failed"
        );
    } else {
        tracing::info!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status.as_u16(),
            elapsed_ms,
            "request completed"
        );
    }
    response
}

/// `GET /api/remove` — fetch an image from a validated URL and remove its
/// background.
pub async fn get_remove(State(state): State<AppState>, request: Request) -> Response {
    let request_id = request_id_from(&request);
    let query = parse_query(request.uri().query());

    let Some(url) = query.get("url").cloned() else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Missing required query parameter: url.",
        );
    };

    let prepared = match parse_params(&state, &query, None) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let state_for_task = state.clone();
    let task_request_id = request_id.clone();
    run_admitted(&state, &request_id, async move {
        let image = match ssrf::fetch_url(&url, state_for_task.config.max_image_bytes).await {
            Ok(bytes) => Bytes::from(bytes),
            Err(error) => {
                tracing::warn!(
                    request_id = %task_request_id,
                    %error,
                    "remote image fetch failed"
                );
                let status = fetch_error_status(&error);
                return json_error(status, fetch_error_detail(&error));
            }
        };
        process_image_inner(&state_for_task, prepared, image, &task_request_id).await
    })
    .await
}

/// `POST /api/remove` — parse a multipart upload and remove its background.
pub async fn post_remove(State(state): State<AppState>, request: Request) -> Response {
    let request_id = request_id_from(&request);
    let query = parse_query(request.uri().query());
    let headers = request.headers().clone();

    let Some(boundary) = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|content_type| multer::parse_boundary(content_type).ok())
    else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Expected multipart/form-data with a valid boundary.",
        );
    };

    let total_limit = state
        .config
        .max_image_bytes
        .saturating_add(state.config.max_form_overhead_bytes);
    let limit_u64 = u64::try_from(total_limit).unwrap_or(u64::MAX);
    if let Some(content_length) = headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        && content_length > limit_u64
    {
        return too_large();
    }

    let body = request.into_body();
    let state_for_task = state.clone();
    let task_request_id = request_id.clone();
    run_admitted(&state, &request_id, async move {
        let multipart_result = tokio::time::timeout(
            state_for_task.config.body_read_timeout,
            read_multipart(&state_for_task, boundary, body, &task_request_id),
        )
        .await;
        let (fields, file) = match multipart_result {
            Ok(Ok(data)) => data,
            Ok(Err(response)) => return response,
            Err(_) => {
                tracing::warn!(
                    request_id = %task_request_id,
                    "request body read timed out"
                );
                return json_error(StatusCode::REQUEST_TIMEOUT, "Request body read timed out.");
            }
        };

        let prepared = match parse_params(&state_for_task, &query, Some(&fields)) {
            Ok(prepared) => prepared,
            Err(response) => return response,
        };

        process_image_inner(&state_for_task, prepared, file, &task_request_id).await
    })
    .await
}

/// Run an admitted request task while holding an in-flight permit for the
/// entire lifetime of the task (including detached blocking work after a
/// timeout). On timeout the client receives 504 immediately, while the permit
/// stays held until the background task actually finishes.
async fn run_admitted<F>(state: &AppState, request_id: &str, work: F) -> Response
where
    F: std::future::Future<Output = Response> + Send + 'static,
{
    let permit = match Arc::clone(&state.in_flight).try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => return busy_response(),
    };
    let timeout = state.config.request_timeout;
    let (sender, receiver) = oneshot::channel();
    let span = tracing::Span::current();
    tokio::spawn(
        async move {
            let _permit = permit;
            let response = work.await;
            let _ = sender.send(response);
        }
        .instrument(span),
    );

    match tokio::time::timeout(timeout, receiver).await {
        Ok(Ok(response)) => response,
        Ok(Err(_)) => {
            tracing::warn!(request_id = %request_id, "request task failed");
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "request failed")
        }
        Err(_) => {
            tracing::warn!(request_id = %request_id, "request processing timed out");
            json_error(StatusCode::GATEWAY_TIMEOUT, "Request timed out.")
        }
    }
}

fn multipart_error(error: multer::Error, exceeded: &AtomicBool, request_id: &str) -> Response {
    if exceeded.load(Ordering::SeqCst) {
        too_large()
    } else {
        tracing::warn!(request_id = %request_id, %error, "invalid multipart request");
        json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Invalid multipart/form-data request.",
        )
    }
}

/// Stream the multipart body directly into `multer`, enforcing the total body
/// limit, bounded draining, per-field and aggregate form overhead limits, the
/// extras field size cap and the field count cap without double buffering.
async fn read_multipart(
    state: &AppState,
    boundary: String,
    body: Body,
    request_id: &str,
) -> Result<(HashMap<String, String>, Bytes), Response> {
    let total_limit = state
        .config
        .max_image_bytes
        .saturating_add(state.config.max_form_overhead_bytes);
    let exceeded = Arc::new(AtomicBool::new(false));
    let exceeded_for_stream = Arc::clone(&exceeded);
    let mapped = body
        .into_data_stream()
        .map(|result| result.map_err(io::Error::other))
        .boxed();
    let limited = stream::unfold(
        (mapped, 0usize, false),
        move |(mut inner, mut seen, mut finished)| {
            let exceeded = Arc::clone(&exceeded_for_stream);
            async move {
                if finished {
                    return None;
                }
                match inner.next().await {
                    None => None,
                    Some(Err(error)) => {
                        finished = true;
                        Some((Err(error), (inner, seen, finished)))
                    }
                    Some(Ok(chunk)) => {
                        let next_seen = seen.saturating_add(chunk.len());
                        if next_seen <= total_limit {
                            seen = next_seen;
                            return Some((Ok(chunk), (inner, seen, finished)));
                        }
                        exceeded.store(true, Ordering::SeqCst);
                        // Stop immediately when the crossing chunk already
                        // exceeds the drain budget instead of waiting for
                        // another chunk to arrive.
                        let mut drained = chunk.len();
                        while drained < MAX_DRAIN_BYTES {
                            match inner.next().await {
                                Some(Ok(extra)) => {
                                    drained = drained.saturating_add(extra.len());
                                }
                                Some(Err(_)) | None => break,
                            }
                        }
                        finished = true;
                        Some((
                            Err(io::Error::other("request body exceeds maximum size")),
                            (inner, seen, finished),
                        ))
                    }
                }
            }
        },
    );

    let mut multipart = Multipart::new(limited, boundary);
    let mut fields: HashMap<String, String> = HashMap::new();
    let mut file: Option<Bytes> = None;
    let mut field_count = 0usize;
    let mut overhead_bytes = 0usize;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(error) => return Err(multipart_error(error, &exceeded, request_id)),
        };
        field_count += 1;
        if field_count > MAX_FORM_FIELDS {
            return Err(json_error(StatusCode::BAD_REQUEST, MAX_FORM_FIELDS_ERROR));
        }
        let field_name = field.name().map(ToOwned::to_owned);
        match field_name.as_deref() {
            Some("file") => {
                let mut field = field;
                let mut bytes = Vec::new();
                loop {
                    match field.chunk().await {
                        Ok(Some(chunk)) => {
                            if bytes.len().saturating_add(chunk.len())
                                > state.config.max_image_bytes
                            {
                                return Err(too_large());
                            }
                            bytes.extend_from_slice(&chunk);
                        }
                        Ok(None) => break,
                        Err(error) => {
                            return Err(multipart_error(error, &exceeded, request_id));
                        }
                    }
                }
                file = Some(Bytes::from(bytes));
            }
            name => {
                let label = name.unwrap_or("");
                let is_extras = label == "extras";
                overhead_bytes = overhead_bytes.saturating_add(label.len());
                if overhead_bytes > state.config.max_form_overhead_bytes {
                    return Err(form_overhead_too_large());
                }
                let mut field = field;
                let mut bytes = Vec::new();
                loop {
                    match field.chunk().await {
                        Ok(Some(chunk)) => {
                            overhead_bytes = overhead_bytes.saturating_add(chunk.len());
                            if overhead_bytes > state.config.max_form_overhead_bytes {
                                return Err(form_overhead_too_large());
                            }
                            if is_extras
                                && bytes.len().saturating_add(chunk.len()) > MAX_EXTRAS_FIELD_BYTES
                            {
                                return Err(form_overhead_too_large());
                            }
                            bytes.extend_from_slice(&chunk);
                        }
                        Ok(None) => break,
                        Err(error) => {
                            return Err(multipart_error(error, &exceeded, request_id));
                        }
                    }
                }
                if let Some(name) = name {
                    fields.insert(
                        name.to_owned(),
                        String::from_utf8_lossy(&bytes).into_owned(),
                    );
                }
            }
        }
    }

    let Some(file) = file else {
        return Err(json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Missing required multipart field: file.",
        ));
    };
    Ok((fields, file))
}

/// Parsed and validated request parameters, ready to be used for one
/// background-removal request.
#[derive(Debug)]
struct PreparedRequest {
    model: String,
    session_options: rembg_core::SessionOptions,
    remove_options: RemoveOptions,
}

fn parse_query(raw: Option<&str>) -> HashMap<String, String> {
    let mut params = HashMap::new();
    if let Some(raw) = raw {
        for (key, value) in url::form_urlencoded::parse(raw.as_bytes()) {
            params.insert(key.into_owned(), value.into_owned());
        }
    }
    params
}

fn form_or_query<'a>(
    query: &'a HashMap<String, String>,
    form: Option<&'a HashMap<String, String>>,
    key: &str,
) -> Option<&'a str> {
    form.and_then(|fields| fields.get(key))
        .or_else(|| query.get(key))
        .map(String::as_str)
}

fn query_or_form<'a>(
    query: &'a HashMap<String, String>,
    form: Option<&'a HashMap<String, String>>,
    key: &str,
) -> Option<&'a str> {
    query
        .get(key)
        .or_else(|| form.and_then(|fields| fields.get(key)))
        .map(String::as_str)
}

fn checked_extras(raw: Option<&str>) -> Result<Option<&str>, Response> {
    if raw.is_some_and(|value| value.len() > MAX_EXTRAS_FIELD_BYTES) {
        return Err(json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            MAX_EXTRAS_SIZE_ERROR,
        ));
    }
    Ok(raw)
}

fn parse_params(
    state: &AppState,
    query: &HashMap<String, String>,
    form: Option<&HashMap<String, String>>,
) -> Result<PreparedRequest, Response> {
    let model = form_or_query(query, form, "model")
        .unwrap_or(&state.default_model)
        .to_owned();
    if !state.allowed_models.iter().any(|allowed| allowed == &model) {
        return Err(json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Invalid model: {model}"),
        ));
    }

    let alpha_matting = parse_bool_param("a", form_or_query(query, form, "a"))
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let af = parse_u8_param("af", form_or_query(query, form, "af"), 240)
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let ab = parse_u8_param("ab", form_or_query(query, form, "ab"), 10)
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let ae = parse_u8_param("ae", form_or_query(query, form, "ae"), 10)
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let only_mask = parse_bool_param("om", form_or_query(query, form, "om"))
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let post_process_mask = parse_bool_param("ppm", form_or_query(query, form, "ppm"))
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let decontaminate = parse_bool_param("dc", form_or_query(query, form, "dc"))
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;
    let vitmatte = parse_bool_param("vm", form_or_query(query, form, "vm"))
        .map_err(|detail| json_error(StatusCode::UNPROCESSABLE_ENTITY, detail))?;

    let bgcolor = parse_bgcolor(query_or_form(query, form, "bgc"))
        .map_err(|error| json_error(StatusCode::BAD_REQUEST, rembg_error_detail(&error)))?;
    let raw_extras = checked_extras(query_or_form(query, form, "extras"))?;
    let parsed_extras = parse_extras(raw_extras)
        .map_err(|error| json_error(StatusCode::BAD_REQUEST, rembg_error_detail(&error)))?;

    let ParsedExtras {
        session: mut session_options,
        predict,
        putalpha,
        ..
    } = parsed_extras;
    if session_options.threads.is_none() {
        session_options.threads = state.config.threads;
    }
    // Client extras are validated for compatibility but never allowed to
    // control server resource usage or churn session cache keys.
    session_options.session_replicas = state.config.session_replicas;

    let remove_options = RemoveOptions {
        alpha_matting,
        alpha_matting_foreground_threshold: i32::from(af),
        alpha_matting_background_threshold: i32::from(ab),
        alpha_matting_erode_size: i32::from(ae),
        only_mask,
        post_process_mask,
        decontaminate,
        vitmatte,
        vitmatte_model: predict.vitmatte_model.clone(),
        bgcolor,
        putalpha,
        predict,
    };

    Ok(PreparedRequest {
        model,
        session_options,
        remove_options,
    })
}

fn parse_bool_param(name: &str, raw: Option<&str>) -> Result<bool, String> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" | "t" | "y" => Ok(true),
        "false" | "0" | "off" | "no" | "f" | "n" | "" => Ok(false),
        _ => Err(format!("Invalid boolean value for '{name}': {raw}")),
    }
}

fn parse_u8_param(name: &str, raw: Option<&str>, default: u8) -> Result<u8, String> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value = raw
        .trim()
        .parse::<i64>()
        .map_err(|_| format!("Invalid integer value for '{name}': {raw}"))?;
    if !(0..=255).contains(&value) {
        return Err(format!(
            "Value for '{name}' must be between 0 and 255: {raw}"
        ));
    }
    Ok(value as u8)
}

async fn process_image_inner(
    state: &AppState,
    prepared: PreparedRequest,
    image: Bytes,
    request_id: &str,
) -> Response {
    // Decode and validate the image before touching the session cache so a
    // malformed upload cannot trigger a model download or session build.
    let decode_input = image.clone();
    let decoded = match tokio::task::spawn_blocking(move || {
        rembg_core::image_ops::load_image(decode_input.as_ref())
    })
    .await
    {
        Ok(Ok(image)) => image,
        Ok(Err(error)) => {
            tracing::warn!(request_id = %request_id, %error, "image decode failed");
            return error_response(&error);
        }
        Err(error) => {
            tracing::warn!(request_id = %request_id, %error, "image decoding task failed");
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "request failed");
        }
    };

    let session = match state
        .cache
        .get(
            state.factory.clone(),
            prepared.model,
            prepared.session_options,
        )
        .await
    {
        Ok(session) => session,
        Err(error) => {
            tracing::warn!(request_id = %request_id, %error, "session creation failed");
            return error_response(&error);
        }
    };

    let options = prepared.remove_options;
    let result =
        tokio::task::spawn_blocking(move || remove_to_png(&decoded, session.as_ref(), &options))
            .await;

    match result {
        Ok(Ok(bytes)) => png_response(bytes),
        Ok(Err(error)) => {
            tracing::warn!(request_id = %request_id, %error, "background removal failed");
            error_response(&error)
        }
        Err(error) => {
            tracing::warn!(request_id = %request_id, %error, "image processing task failed");
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "request failed")
        }
    }
}

fn png_response(bytes: Vec<u8>) -> Response {
    let mut response = Response::new(axum::body::Body::from(bytes));
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("image/png"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn too_large() -> Response {
    (StatusCode::PAYLOAD_TOO_LARGE, MAX_IMAGE_ERROR).into_response()
}

fn form_overhead_too_large() -> Response {
    json_error(StatusCode::PAYLOAD_TOO_LARGE, MAX_FORM_OVERHEAD_ERROR)
}

fn busy_response() -> Response {
    let mut response = json_error(StatusCode::SERVICE_UNAVAILABLE, "Server is busy");
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn fetch_error_status(error: &FetchError) -> StatusCode {
    match error {
        FetchError::TooLarge
        | FetchError::Blocked(_)
        | FetchError::InvalidUrl(_)
        | FetchError::TooManyRedirects
        | FetchError::RedirectWithoutLocation => StatusCode::BAD_REQUEST,
        FetchError::Http(_) => StatusCode::BAD_GATEWAY,
    }
}

fn fetch_error_detail(error: &FetchError) -> String {
    match error {
        FetchError::InvalidUrl(message) | FetchError::Blocked(message) => message.clone(),
        FetchError::TooLarge => MAX_IMAGE_ERROR.to_owned(),
        FetchError::TooManyRedirects => "Too many redirects.".to_owned(),
        FetchError::RedirectWithoutLocation => "Redirect without Location header.".to_owned(),
        FetchError::Http(_) => "Failed to fetch remote image.".to_owned(),
    }
}

fn error_status(error: &RembgError) -> StatusCode {
    match error {
        RembgError::InvalidInput(_)
        | RembgError::Extras(_)
        | RembgError::InvalidPrompt(_)
        | RembgError::ModelPathOutside(_)
        | RembgError::MissingApiKey(_)
        | RembgError::Image(_) => StatusCode::BAD_REQUEST,
        RembgError::ModelPathRequired | RembgError::UnsupportedModel(_) => {
            StatusCode::UNPROCESSABLE_ENTITY
        }
        RembgError::Other(message) if message == crate::cache::BUILD_QUEUE_FULL => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_response(error: &RembgError) -> Response {
    let status = error_status(error);
    let mut response = json_error(status, rembg_error_detail(error));
    if status == StatusCode::SERVICE_UNAVAILABLE {
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    }
    response
}

fn truncate_client_detail(detail: &str) -> String {
    if detail.chars().count() <= MAX_CLIENT_DETAIL_CHARS {
        return detail.to_owned();
    }
    let mut truncated: String = detail
        .chars()
        .take(MAX_CLIENT_DETAIL_CHARS.saturating_sub(3))
        .collect();
    truncated.push_str("...");
    truncated
}

fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    let detail = truncate_client_detail(&detail.into());
    (status, Json(json!({ "detail": detail }))).into_response()
}

fn rembg_error_detail(error: &RembgError) -> String {
    let detail = match error {
        RembgError::InvalidInput(message)
        | RembgError::Extras(message)
        | RembgError::InvalidPrompt(message)
        | RembgError::MissingApiKey(message)
        | RembgError::UnsupportedModel(message) => message.clone(),
        RembgError::ModelPathRequired => "model_path is required".to_owned(),
        RembgError::ModelPathOutside(_) => {
            "model_path must be inside the model directory".to_owned()
        }
        RembgError::Image(_) => "Invalid image data.".to_owned(),
        RembgError::Matting(_) => "model processing failed".to_owned(),
        RembgError::Other(message) if message == crate::cache::BUILD_QUEUE_FULL => {
            crate::cache::BUILD_QUEUE_FULL.to_owned()
        }
        _ => "internal server error".to_owned(),
    };
    truncate_client_detail(&detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ServerConfig;
    use rembg_core::onnx::MAX_SESSION_REPLICAS;

    fn test_state(config: ServerConfig) -> AppState {
        AppState {
            config: Arc::new(config),
            cache: Arc::new(crate::SessionCache::new(1)),
            factory: Arc::new(rembg_core::session::DefaultSessionFactory),
            allowed_models: Arc::new(vec!["u2net".to_owned()]),
            default_model: "u2net".to_owned(),
            in_flight: Arc::new(tokio::sync::Semaphore::new(1)),
        }
    }

    #[test]
    fn extras_size_cap_applies_to_query_and_form_values() {
        assert_eq!(checked_extras(None).expect("missing extras"), None);
        let small = r#"{"putalpha":true}"#;
        assert_eq!(
            checked_extras(Some(small)).expect("small extras"),
            Some(small)
        );

        let at_limit = "x".repeat(MAX_EXTRAS_FIELD_BYTES);
        let checked = checked_extras(Some(&at_limit)).expect("extras at limit");
        assert_eq!(checked.map(str::len), Some(MAX_EXTRAS_FIELD_BYTES));

        let oversized = "x".repeat(MAX_EXTRAS_FIELD_BYTES + 1);
        let response = checked_extras(Some(&oversized)).expect_err("oversized extras rejected");
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn parse_params_rejects_oversized_query_extras() {
        let state = test_state(ServerConfig::default());
        let mut query = HashMap::new();
        query.insert("extras".to_owned(), "x".repeat(MAX_EXTRAS_FIELD_BYTES + 1));
        let response = parse_params(&state, &query, None).expect_err("oversized query extras");
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let mut query = HashMap::new();
        query.insert("extras".to_owned(), r#"{"putalpha":true}"#.to_owned());
        let prepared = parse_params(&state, &query, None).expect("normal query extras");
        assert!(prepared.remove_options.putalpha);
    }

    #[test]
    fn parse_params_ignores_client_session_replicas() {
        let state = test_state(ServerConfig {
            session_replicas: Some(1),
            ..ServerConfig::default()
        });
        let mut query = HashMap::new();
        query.insert("extras".to_owned(), r#"{"session_replicas":2}"#.to_owned());
        let prepared = parse_params(&state, &query, None).expect("valid extras");
        assert_eq!(prepared.session_options.session_replicas, Some(1));

        let state = test_state(ServerConfig::default());
        let prepared = parse_params(&state, &query, None).expect("valid extras");
        assert_eq!(prepared.session_options.session_replicas, None);

        query.insert(
            "extras".to_owned(),
            format!(r#"{{"session_replicas":{}}}"#, MAX_SESSION_REPLICAS + 1),
        );
        let response = parse_params(&state, &query, None).expect_err("above cap rejected");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
