//! HTTP handlers for background removal, health checks and shared parameter
//! validation.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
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

use crate::AppState;
use crate::ssrf::{self, FetchError};

const MAX_IMAGE_ERROR: &str = "Image exceeds maximum size.";

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// After an upload crosses the limit we drain a bounded amount of the rest of
/// the request body so clients that are still sending a chunked upload can
/// receive the 413 response instead of a connection reset.
const MAX_DRAIN_BYTES: usize = 8 * 1024 * 1024;

/// `GET /healthz` — liveness probe with the crate version.
pub async fn healthz() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok", "version": VERSION }))
}

/// `GET /readyz` — readiness probe once the HTTP listener is serving.
pub async fn readyz() -> Json<serde_json::Value> {
    Json(json!({ "status": "ready" }))
}

/// Assign a unique `x-request-id` response header and log request completion.
pub async fn request_id_middleware(request: Request, next: Next) -> Response {
    let request_id = format!("{:016x}", REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed));
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let started = Instant::now();
    let mut response = next.run(request).await;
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
    let query = parse_query(request.uri().query());

    let Some(url) = query.get("url").map(String::as_str) else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Missing required query parameter: url.",
        );
    };

    let prepared = match parse_params(&state, &query, None) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let image = match ssrf::fetch_url(url, state.config.max_image_bytes).await {
        Ok(bytes) => Bytes::from(bytes),
        Err(error) => {
            tracing::warn!(%error, "remote image fetch failed");
            let status = fetch_error_status(&error);
            return json_error(status, error.to_string());
        }
    };

    process_image(&state, prepared, image).await
}

/// `POST /api/remove` — parse a multipart upload and remove its background.
pub async fn post_remove(State(state): State<AppState>, request: Request) -> Response {
    let query = parse_query(request.uri().query());
    let headers = request.headers().clone();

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

    // Enforce the body limit while reading. Stopping immediately at the limit
    // can reset the connection before a chunked client reads the 413, so a
    // bounded remainder of the stream is drained before responding.
    let mut body_stream = request.into_body().into_data_stream();
    let mut collected = Vec::new();
    let mut exceeded = false;
    let mut drained = 0usize;

    while let Some(chunk) = body_stream.next().await {
        match chunk {
            Ok(chunk) => {
                if exceeded {
                    drained = drained.saturating_add(chunk.len());
                    if drained >= MAX_DRAIN_BYTES {
                        break;
                    }
                } else if collected.len().saturating_add(chunk.len()) > total_limit {
                    exceeded = true;
                    collected.clear();
                    drained = chunk.len();
                } else {
                    collected.extend_from_slice(&chunk);
                }
            }
            Err(error) => {
                if exceeded {
                    break;
                }
                return json_error(
                    StatusCode::BAD_REQUEST,
                    format!("Failed to read request body: {error}"),
                );
            }
        }
    }

    if exceeded {
        return too_large();
    }
    let body_bytes = Bytes::from(collected);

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

    let body_stream = stream::once(async move { Ok::<Bytes, io::Error>(body_bytes) });
    let mut multipart = Multipart::new(body_stream, boundary);

    let mut fields: HashMap<String, String> = HashMap::new();
    let mut file: Option<Bytes> = None;

    loop {
        let next_field = match multipart.next_field().await {
            Ok(field) => field,
            Err(error) => {
                return json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("Invalid multipart/form-data request: {error}"),
                );
            }
        };
        let Some(field) = next_field else {
            break;
        };

        let field_name = field.name().map(ToOwned::to_owned);
        match field_name.as_deref() {
            Some("file") => {
                let bytes = match field.bytes().await {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        return json_error(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            format!("Invalid multipart/form-data request: {error}"),
                        );
                    }
                };
                if bytes.len() > state.config.max_image_bytes {
                    return too_large();
                }
                file = Some(bytes);
            }
            Some(name) => {
                let bytes = match field.bytes().await {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        return json_error(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            format!("Invalid multipart/form-data request: {error}"),
                        );
                    }
                };
                fields.insert(
                    name.to_owned(),
                    String::from_utf8_lossy(&bytes).into_owned(),
                );
            }
            None => {
                if let Err(error) = field.bytes().await {
                    return json_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("Invalid multipart/form-data request: {error}"),
                    );
                }
            }
        }
    }

    let Some(file) = file else {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Missing required multipart field: file.",
        );
    };

    let prepared = match parse_params(&state, &query, Some(&fields)) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    process_image(&state, prepared, file).await
}

/// Parsed and validated request parameters, ready to be used for one
/// background-removal request.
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
    let parsed_extras = parse_extras(query_or_form(query, form, "extras"))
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

async fn process_image(state: &AppState, prepared: PreparedRequest, image: Bytes) -> Response {
    let _permit = match Arc::clone(&state.in_flight).try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => return busy_response(),
    };

    match tokio::time::timeout(
        state.config.request_timeout,
        process_image_inner(state, prepared, image),
    )
    .await
    {
        Ok(response) => response,
        Err(_) => {
            tracing::warn!("request processing timed out");
            json_error(StatusCode::GATEWAY_TIMEOUT, "Request timed out.")
        }
    }
}

async fn process_image_inner(
    state: &AppState,
    prepared: PreparedRequest,
    image: Bytes,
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
            tracing::warn!(%error, "image decode failed");
            return error_response(&error);
        }
        Err(error) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Image decoding task failed: {error}"),
            );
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
            tracing::warn!(%error, "session creation failed");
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
            tracing::warn!(%error, "background removal failed");
            error_response(&error)
        }
        Err(error) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Image processing task failed: {error}"),
        ),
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

fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(json!({ "detail": detail.into() }))).into_response()
}

fn rembg_error_detail(error: &RembgError) -> String {
    match error {
        RembgError::InvalidInput(message) | RembgError::Extras(message) => message.clone(),
        other => other.to_string(),
    }
}
