#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::OsStr;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use image::{DynamicImage, Luma, Rgb, RgbImage};
use rembg_core::onnx::MAX_SESSION_REPLICAS;
use rembg_core::{
    BoxSession, Mask, PredictOptions, RembgError, Result, Session, SessionFactory, SessionOptions,
    VERSION,
};
use rembg_server::{ServerConfig, build_app, build_app_with_factory};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone)]
struct CreatedSession {
    model: String,
    options: SessionOptions,
}

#[derive(Clone, Default)]
struct RecordingFactory {
    created: Arc<Mutex<Vec<CreatedSession>>>,
    predictions: Arc<Mutex<Vec<PredictOptions>>>,
}

impl RecordingFactory {
    fn created(&self) -> Vec<CreatedSession> {
        self.created
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn prediction_options(&self) -> Vec<PredictOptions> {
        self.predictions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct FakeSession {
    model_name: String,
    predictions: Arc<Mutex<Vec<PredictOptions>>>,
}

impl Session for FakeSession {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<Mask>> {
        self.predictions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(options.clone());
        Ok(vec![Mask::from_pixel(
            image.width(),
            image.height(),
            Luma([255u8]),
        )])
    }
}

impl SessionFactory for RecordingFactory {
    fn create(&self, model: &str, options: &SessionOptions) -> Result<BoxSession> {
        self.created
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(CreatedSession {
                model: model.to_owned(),
                options: options.clone(),
            });
        Ok(Arc::new(FakeSession {
            model_name: model.to_owned(),
            predictions: Arc::clone(&self.predictions),
        }))
    }
}

fn recording_factory() -> (RecordingFactory, Arc<dyn SessionFactory>) {
    let factory = RecordingFactory::default();
    let trait_factory: Arc<dyn SessionFactory> = Arc::new(factory.clone());
    (factory, trait_factory)
}

/// A factory that blocks inside `create` until released, used to test
/// admission control, request timeouts and pending-build limits.
#[derive(Default)]
struct BlockingFactory {
    state: Arc<(Mutex<bool>, Condvar)>,
    started: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
}

impl BlockingFactory {
    fn new() -> Self {
        Self::default()
    }

    fn started(&self) -> bool {
        self.started.load(Ordering::SeqCst)
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn release(&self) {
        let (lock, condvar) = &*self.state;
        let mut released = lock.lock().unwrap_or_else(PoisonError::into_inner);
        *released = true;
        drop(released);
        condvar.notify_all();
    }
}

impl SessionFactory for BlockingFactory {
    fn create(&self, model: &str, _options: &SessionOptions) -> Result<BoxSession> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.store(true, Ordering::SeqCst);
        let (lock, condvar) = &*self.state;
        let released = lock.lock().unwrap_or_else(PoisonError::into_inner);
        let (released, _) = condvar
            .wait_timeout_while(released, Duration::from_secs(10), |done| !*done)
            .unwrap_or_else(PoisonError::into_inner);
        let _ = *released;
        Ok(Arc::new(FakeSession {
            model_name: model.to_owned(),
            predictions: Arc::new(Mutex::new(Vec::new())),
        }))
    }
}

/// A factory that returns the same typed validation errors as real sessions
/// before any network or model loading, and validates SAM prompts during
/// prediction like `SamSession`.
struct TypedValidationFactory;

struct ValidatingSession {
    model_name: String,
}

impl Session for ValidatingSession {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<Mask>> {
        if self.model_name == "sam" {
            rembg_core::sam::validate_prompt(
                options.sam_prompt.as_ref(),
                (image.height(), image.width()),
            )?;
        }
        Ok(vec![Mask::from_pixel(
            image.width(),
            image.height(),
            Luma([255u8]),
        )])
    }
}

impl SessionFactory for TypedValidationFactory {
    fn create(&self, model: &str, options: &SessionOptions) -> Result<BoxSession> {
        match model {
            "u2net_custom" => {
                let Some(path) = options.model_path.as_deref() else {
                    return Err(RembgError::ModelPathRequired);
                };
                if path.to_string_lossy().contains("outside") {
                    return Err(RembgError::ModelPathOutside(PathBuf::from("/models")));
                }
            }
            "sam" => {
                if let Some(sam_model) = options.sam_model.as_deref()
                    && !matches!(
                        sam_model,
                        "sam_vit_b_01ec64" | "sam_vit_l_0b3195" | "sam_vit_h_4b8939"
                    )
                {
                    return Err(RembgError::InvalidInput(format!(
                        "unknown sam_model {sam_model:?}; expected one of sam_vit_b_01ec64, sam_vit_l_0b3195, sam_vit_h_4b8939"
                    )));
                }
            }
            "atlascloud" | "withoutbg" => {
                if options.api_key.as_deref().is_none_or(str::is_empty) {
                    return Err(RembgError::MissingApiKey(format!(
                        "{model} requires an API key"
                    )));
                }
            }
            _ => {}
        }
        Ok(Arc::new(ValidatingSession {
            model_name: model.to_owned(),
        }))
    }
}

async fn wait_until(label: &str, predicate: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        if predicate() {
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            assert!(false, "condition not reached: {label}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn spawn_server(
    config: ServerConfig,
    factory: Arc<dyn SessionFactory>,
) -> (String, JoinHandle<()>) {
    let app = build_app_with_factory(config, factory);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

fn tiny_png() -> Vec<u8> {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 4, Rgb([20, 40, 60])));
    let mut cursor = Cursor::new(Vec::new());
    image
        .write_to(&mut cursor, image::ImageFormat::Png)
        .unwrap();
    cursor.into_inner()
}

fn url_with_query(base: &str, query: &[(&str, &str)]) -> String {
    if query.is_empty() {
        return base.to_owned();
    }
    let encoded = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(query.iter().copied())
        .finish();
    format!("{base}?{encoded}")
}

fn multipart(fields: &[(&str, &str)], file: Option<(&str, &[u8])>) -> reqwest::multipart::Form {
    let mut form = reqwest::multipart::Form::new();
    for (key, value) in fields {
        form = form.text((*key).to_owned(), (*value).to_owned());
    }
    if let Some((filename, bytes)) = file {
        let part = reqwest::multipart::Part::bytes(bytes.to_vec())
            .file_name(filename.to_owned())
            .mime_str("image/png")
            .unwrap();
        form = form.part("file", part);
    }
    form
}

async fn post_form(
    client: &reqwest::Client,
    base: &str,
    fields: &[(&str, &str)],
    file: Option<(&str, &[u8])>,
    query: &[(&str, &str)],
) -> reqwest::Response {
    let url = url_with_query(&format!("{base}/api/remove"), query);
    client
        .post(url)
        .multipart(multipart(fields, file))
        .send()
        .await
        .unwrap()
}

async fn post(
    client: &reqwest::Client,
    base: &str,
    png: &[u8],
    model: &str,
    query: &[(&str, &str)],
) -> reqwest::Response {
    post_form(
        client,
        base,
        &[("model", model)],
        Some(("image.png", png)),
        query,
    )
    .await
}

async fn json_detail(response: reqwest::Response) -> String {
    let value: Value = response.json().await.unwrap();
    value["detail"]
        .as_str()
        .map(ToOwned::to_owned)
        .unwrap_or_default()
}

fn raw_multipart_body(
    boundary: &str,
    fields: &[(&str, &str)],
    file: Option<(&str, &[u8])>,
) -> Vec<u8> {
    let mut body = Vec::new();
    for (key, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some((filename, bytes)) = file {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

async fn raw_post_with_query(base: &str, query: &str, boundary: &str, body: &[u8]) -> String {
    let addr = base.strip_prefix("http://").unwrap();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /api/remove?{query} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body).await.unwrap();
    let mut response = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response)).await;
    String::from_utf8_lossy(&response).into_owned()
}

async fn raw_chunked_post(base: &str, boundary: &str, chunks: &[Vec<u8>]) -> String {
    let addr = base.strip_prefix("http://").unwrap();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /api/remove HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).await.unwrap();

    for chunk in chunks {
        let frame_head = format!("{:x}\r\n", chunk.len());
        if stream.write_all(frame_head.as_bytes()).await.is_err() {
            break;
        }
        if stream.write_all(chunk).await.is_err() {
            break;
        }
        if stream.write_all(b"\r\n").await.is_err() {
            break;
        }
    }
    let _ = stream.write_all(b"0\r\n\r\n").await;

    let mut response = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response)).await;
    String::from_utf8_lossy(&response).into_owned()
}

async fn assert_healthy(client: &reqwest::Client, base: &str) {
    let response = client.get(format!("{base}/healthz")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["version"], VERSION);
}

// ---------------------------------------------------------------------------
// Ported from tests/test_server_hardening.py
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_models_are_refused_by_default() {
    let png = tiny_png();
    let client = client();
    for model in ["atlascloud", "withoutbg"] {
        let (factory, trait_factory) = recording_factory();
        let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;
        let response = post(&client, &base, &png, model, &[]).await;
        assert_eq!(response.status().as_u16(), 422, "model {model}");
        let detail = json_detail(response).await;
        assert!(detail.contains(model), "unexpected detail: {detail}");
        assert!(factory.created().is_empty(), "factory built for {model}");
        handle.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_models_can_be_enabled() {
    let png = tiny_png();
    let client = client();
    for model in ["atlascloud", "withoutbg"] {
        let (factory, trait_factory) = recording_factory();
        let config = ServerConfig {
            allow_remote_models: true,
            ..ServerConfig::default()
        };
        let (base, handle) = spawn_server(config, trait_factory).await;
        let response = post(&client, &base, &png, model, &[]).await;
        assert_eq!(response.status().as_u16(), 200, "model {model}");
        let created = factory.created();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].model, model);
        handle.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn model_name_must_match_exactly() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for model in [
        "zzz-u2net-zzz",
        "u2net.*",
        "u2net|atlascloud",
        "U2NET",
        "u2net ",
    ] {
        let response = post(&client, &base, &png, model, &[]).await;
        assert_eq!(response.status().as_u16(), 422, "model {model:?}");
        let detail = json_detail(response).await;
        assert_ne!(detail, "");
    }
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_cache_is_bounded() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_sessions: 2,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    for name in ["a", "b", "c", "a"] {
        let extras = json!({ "model_path": name }).to_string();
        let response = post(
            &client,
            &base,
            &png,
            "u2net_custom",
            &[("extras", extras.as_str())],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200, "model_path {name}");
    }

    let paths: Vec<String> = factory
        .created()
        .into_iter()
        .map(|created| {
            created
                .options
                .model_path
                .expect("model_path recorded")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(paths, ["a", "b", "c", "a"]);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn predict_extras_reuse_the_cached_session() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for index in 0..5 {
        let extras = json!({
            "sam_prompt": [{ "type": "point", "data": [index, index] }]
        })
        .to_string();
        let response = post(
            &client,
            &base,
            &png,
            "u2net",
            &[("extras", extras.as_str())],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200);
    }

    assert_eq!(factory.created().len(), 1);
    let predictions = factory.prediction_options();
    assert_eq!(predictions.len(), 5);
    assert_eq!(
        predictions[4].sam_prompt.as_ref().unwrap()[0]["data"][1],
        json!(4)
    );

    // Other predict-only extras must also reuse the cached session.
    for extras in [
        json!({ "cc": "upper" }).to_string(),
        json!({ "cloth_category": "lower" }).to_string(),
        json!({ "vitmatte_model": "base-distinctions-646" }).to_string(),
        json!({ "putalpha": true }).to_string(),
    ] {
        let response = post(
            &client,
            &base,
            &png,
            "u2net",
            &[("extras", extras.as_str())],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200);
    }
    assert_eq!(factory.created().len(), 1);

    let predictions = factory.prediction_options();
    assert_eq!(predictions[5].cc.as_deref(), Some("upper"));
    assert_eq!(predictions[6].cloth_category.as_deref(), Some("lower"));
    assert_eq!(
        predictions[7].vitmatte_model.as_deref(),
        Some("base-distinctions-646")
    );
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unsupported_extras_are_rejected() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for extras in [
        r#"{"providers": ["CPUExecutionProvider"]}"#,
        r#"{"sess_opts": 1}"#,
        r#"{"session": 1}"#,
        r#"{"x": 1}"#,
        "not json",
        "[1, 2]",
        r#"{"putalpha": "yes"}"#,
        r#"{"model_path": 123}"#,
        r#"{"sam_prompt": "not-an-array"}"#,
    ] {
        let response = post(&client, &base, &png, "u2net", &[("extras", extras)]).await;
        assert_eq!(response.status().as_u16(), 400, "extras {extras}");
        let detail = json_detail(response).await;
        assert_ne!(detail, "");
    }
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_bgcolor_is_a_client_error() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for bgc in ["abc", "1,2", "1,2,3,4,5", "0,0,0,256", "-1,0,0"] {
        let response = post(&client, &base, &png, "u2net", &[("bgc", bgc)]).await;
        assert_eq!(response.status().as_u16(), 400, "bgc {bgc}");
        let detail = json_detail(response).await;
        assert_ne!(detail, "");
    }
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn valid_bgcolor_is_accepted() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for bgc in ["255,255,255", "0,0,0,255"] {
        let response = post(&client, &base, &png, "u2net", &[("bgc", bgc)]).await;
        assert_eq!(response.status().as_u16(), 200, "bgc {bgc}");
    }
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn erode_size_is_bounded() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for ae in ["255", "0"] {
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", "true"), ("ae", ae)],
            Some(("image.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200, "ae {ae}");
    }
    for ae in ["100000", "256", "-1", "abc", "1.5", ""] {
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", "true"), ("ae", ae)],
            Some(("image.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 422, "ae {ae:?}");
    }
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn boolean_parameters_follow_pydantic_parsing() {
    let png = tiny_png();
    let client = client();
    let (_factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for value in ["true", "1", "on", "yes", "t", "y", "TRUE", "On"] {
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", value)],
            Some(("image.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200, "bool {value}");
    }
    for value in ["false", "0", "off", "no", "f", "n", "", "FALSE"] {
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", value)],
            Some(("image.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200, "bool {value:?}");
    }
    for value in ["maybe", "2", "truthy"] {
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", value)],
            Some(("image.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 422, "bool {value}");
    }
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upload_within_limit_is_accepted() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_image_bytes: 1024,
        max_form_overhead_bytes: 1024,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_upload_with_content_length_is_rejected() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_image_bytes: 1024,
        max_form_overhead_bytes: 0,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let big = vec![0u8; 2048];
    let body = raw_multipart_body("x", &[("model", "u2net")], Some(("a.png", &big)));
    let response = client
        .post(format!("{base}/api/remove"))
        .header("content-type", "multipart/form-data; boundary=x")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 413);
    assert_eq!(
        response.text().await.unwrap(),
        "Image exceeds maximum size."
    );
    assert!(factory.created().is_empty());
    assert_healthy(&client, &base).await;
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_chunked_upload_is_rejected() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_image_bytes: 1024,
        max_form_overhead_bytes: 0,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let mut chunks = vec![
        b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n".to_vec(),
    ];
    for _ in 0..4 {
        chunks.push(vec![0u8; 1024]);
    }
    chunks.push(b"\r\n--x--\r\n".to_vec());

    let response_text = raw_chunked_post(&base, "x", &chunks).await;
    assert!(
        response_text.starts_with("HTTP/1.1 413") || response_text.starts_with("HTTP/1.0 413"),
        "unexpected response: {response_text}"
    );
    assert!(response_text.contains("Image exceeds maximum size."));
    assert!(factory.created().is_empty());
    assert_healthy(&client, &base).await;
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_streamed_upload_is_rejected() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_image_bytes: 1024,
        max_form_overhead_bytes: 0,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let mut chunks: Vec<std::result::Result<bytes::Bytes, std::io::Error>> = vec![Ok(
        bytes::Bytes::from_static(
            b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n",
        ),
    )];
    for _ in 0..4 {
        chunks.push(Ok(bytes::Bytes::from(vec![0u8; 1024])));
    }
    chunks.push(Ok(bytes::Bytes::from_static(b"\r\n--x--\r\n")));

    let body = reqwest::Body::wrap_stream(futures_util::stream::iter(chunks));
    let response = client
        .post(format!("{base}/api/remove"))
        .header("content-type", "multipart/form-data; boundary=x")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 413);
    assert_eq!(
        response.text().await.unwrap(),
        "Image exceeds maximum size."
    );
    assert!(factory.created().is_empty());
    assert_healthy(&client, &base).await;
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn body_limit_is_inclusive_at_the_boundary() {
    let png = tiny_png();
    let client = client();
    let body = raw_multipart_body("limit", &[], Some(("a.png", &png)));
    let limit = body.len();
    let config = ServerConfig {
        max_image_bytes: limit,
        max_form_overhead_bytes: 0,
        ..ServerConfig::default()
    };
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(config, trait_factory).await;

    let response = client
        .post(url_with_query(
            &format!("{base}/api/remove"),
            &[("model", "u2net")],
        ))
        .header("content-type", "multipart/form-data; boundary=limit")
        .body(body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(factory.created().len(), 1);

    // One byte over the limit is rejected before the model is built.
    let mut over = raw_multipart_body("limit", &[], Some(("a.png", &png)));
    over.extend_from_slice(b" ");
    assert!(over.len() > limit);
    let response = client
        .post(url_with_query(
            &format!("{base}/api/remove"),
            &[("model", "u2netp")],
        ))
        .header("content-type", "multipart/form-data; boundary=limit")
        .body(over)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 413);
    assert_eq!(
        response.text().await.unwrap(),
        "Image exceeds maximum size."
    );
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn file_larger_than_image_limit_is_rejected() {
    let png = tiny_png();
    assert!(png.len() > 32);
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_image_bytes: 32,
        max_form_overhead_bytes: 4096,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 413);
    assert_eq!(
        response.text().await.unwrap(),
        "Image exceeds maximum size."
    );
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn empty_and_malformed_multipart_requests_are_client_errors() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    // Empty body with a multipart content type -> missing file.
    let response = client
        .post(format!("{base}/api/remove"))
        .header("content-type", "multipart/form-data; boundary=x")
        .body(Vec::new())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 422);

    // Empty body with no content type -> missing boundary.
    let response = client
        .post(format!("{base}/api/remove"))
        .body(Vec::new())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 422);

    // Malformed multipart body -> client error, not a panic.
    let response = client
        .post(format!("{base}/api/remove"))
        .header("content-type", "multipart/form-data; boundary=x")
        .body("this is not multipart data")
        .send()
        .await
        .unwrap();
    assert!(matches!(response.status().as_u16(), 400 | 422));
    assert_healthy(&client, &base).await;

    // Missing file field with a valid multipart body.
    let response = post_form(&client, &base, &[("model", "u2net")], None, &[]).await;
    assert_eq!(response.status().as_u16(), 422);
    let detail = json_detail(response).await;
    assert_ne!(detail, "");
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_image_bytes_are_a_client_error() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    let response = post_form(
        &client,
        &base,
        &[("model", "u2net")],
        Some(("bad.png", b"not an image")),
        &[],
    )
    .await;
    assert_eq!(response.status().as_u16(), 400);
    let detail = json_detail(response).await;
    assert_ne!(detail, "");
    assert_eq!(factory.created().len(), 0);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn post_falls_back_to_query_and_query_wins_for_bgc_and_extras() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    // No model form field: query fallback supplies model.
    let response = post_form(
        &client,
        &base,
        &[],
        Some(("image.png", &png)),
        &[("model", "u2netp")],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].model, "u2netp");

    // Query bgc wins over an invalid form bgc.
    let response = post_form(
        &client,
        &base,
        &[("model", "u2netp"), ("bgc", "not-a-color")],
        Some(("image.png", &png)),
        &[("bgc", "255,255,255")],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);

    // Form fallback works when query bgc is absent.
    let response = post_form(
        &client,
        &base,
        &[("model", "u2netp"), ("bgc", "0,0,0,255")],
        Some(("image.png", &png)),
        &[],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);

    // Repeated query parameters: last wins.
    let response = post_form(
        &client,
        &base,
        &[],
        Some(("image.png", &png)),
        &[("model", "atlascloud"), ("model", "u2netp")],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn default_model_is_used_when_omitted() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    let response = post_form(&client, &base, &[], Some(("image.png", &png)), &[]).await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].model, "bria-rmbg");
    handle.abort();
}

// ---------------------------------------------------------------------------
// GET /api/remove validation
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn get_remove_validates_url_and_parameters() {
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    // Missing url -> 422.
    let response = client
        .get(format!("{base}/api/remove"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 422);
    let detail = json_detail(response).await;
    assert_ne!(detail, "");

    // Invalid scheme -> 400.
    let response = client
        .get(url_with_query(
            &format!("{base}/api/remove"),
            &[("url", "ftp://example.com/image.png")],
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 400);
    let detail = json_detail(response).await;
    assert!(detail.contains("http and https"), "detail: {detail}");

    // Private/loopback addresses are blocked before any network access.
    for url in [
        "http://127.0.0.1/x",
        "http://localhost/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/x",
    ] {
        let response = client
            .get(url_with_query(
                &format!("{base}/api/remove"),
                &[("url", url)],
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 400, "url {url}");
        let detail = json_detail(response).await;
        assert_ne!(detail, "");
    }

    // Unknown model on GET -> 422.
    let response = client
        .get(url_with_query(
            &format!("{base}/api/remove"),
            &[
                ("url", "ftp://example.com/image.png"),
                ("model", "atlascloud"),
            ],
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 422);

    // Invalid extras on GET -> 400.
    let response = client
        .get(url_with_query(
            &format!("{base}/api/remove"),
            &[
                ("url", "ftp://example.com/image.png"),
                ("extras", r#"{"x": 1}"#),
            ],
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 400);

    assert!(factory.created().is_empty());
    handle.abort();
}

// ---------------------------------------------------------------------------
// CORS
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cors_headers_and_preflight_are_present() {
    let png = tiny_png();
    let client = client();
    let (_factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    // Simple GET request with Origin.
    let response = client
        .get(format!("{base}/healthz"))
        .header("Origin", "https://example.test")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    assert!(
        response
            .headers()
            .contains_key("access-control-allow-origin")
    );
    assert!(
        !response
            .headers()
            .contains_key("access-control-allow-credentials")
    );

    // Simple POST request with Origin.
    let response = client
        .post(format!("{base}/api/remove"))
        .header("Origin", "https://example.test")
        .multipart(multipart(&[("model", "u2net")], Some(("image.png", &png))))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    assert!(
        response
            .headers()
            .contains_key("access-control-allow-origin")
    );
    assert!(
        !response
            .headers()
            .contains_key("access-control-allow-credentials")
    );

    // Preflight request.
    let response = client
        .request(reqwest::Method::OPTIONS, format!("{base}/api/remove"))
        .header("Origin", "https://example.test")
        .header("Access-Control-Request-Method", "POST")
        .header("Access-Control-Request-Headers", "content-type")
        .send()
        .await
        .unwrap();
    assert!(matches!(response.status().as_u16(), 200 | 204));
    let allow_origin = response
        .headers()
        .get("access-control-allow-origin")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    assert!(allow_origin == "*" || allow_origin == "https://example.test");
    assert!(
        response
            .headers()
            .contains_key("access-control-allow-methods")
    );
    assert!(
        response
            .headers()
            .contains_key("access-control-allow-headers")
    );
    assert!(
        !response
            .headers()
            .contains_key("access-control-allow-credentials")
    );
    handle.abort();
}

// ---------------------------------------------------------------------------
// Docs, OpenAPI, UI and health
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn docs_openapi_ui_and_health_match_contract() {
    let client = client();
    let (_factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    // Health check.
    let response = client.get(format!("{base}/healthz")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let health: Value = response.json().await.unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["version"], VERSION);

    // API docs page.
    let response = client.get(format!("{base}/api")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    assert!(
        content_type.starts_with("text/html"),
        "content-type: {content_type}"
    );
    let html = response.text().await.unwrap();
    assert!(html.contains("/api/remove"));
    assert!(html.contains("/openapi.json"));
    assert!(html.contains("bria-rmbg"));
    assert!(html.contains("u2net"));
    assert!(!html.contains("atlascloud"));
    assert!(!html.contains("<script src=\"http"));
    assert!(!html.contains("<link rel=\"stylesheet\" href=\"http"));

    // OpenAPI document.
    let response = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let doc: Value = response.json().await.unwrap();
    assert!(doc["openapi"].as_str().unwrap().starts_with("3.1"));
    assert_eq!(doc["info"]["title"], "Rembg");
    assert_eq!(doc["info"]["version"], VERSION);
    assert!(
        doc["info"]["license"]["name"]
            .as_str()
            .unwrap()
            .contains("MIT")
    );
    let paths = &doc["paths"]["/api/remove"];
    assert!(paths["get"].is_object());
    assert!(paths["post"].is_object());

    let schema = &paths["post"]["requestBody"]["content"]["multipart/form-data"]["schema"];
    assert_eq!(schema["properties"]["file"]["format"], "binary");
    let required = schema["required"].as_array().unwrap();
    assert!(required.iter().any(|value| value == "file"));
    let post_model_enum: Vec<&str> = schema["properties"]["model"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(post_model_enum.contains(&"u2net"));
    assert!(!post_model_enum.contains(&"atlascloud"));
    assert_eq!(schema["properties"]["model"]["default"], "bria-rmbg");

    let get_params = paths["get"]["parameters"].as_array().unwrap();
    let get_model = get_params
        .iter()
        .find(|param| param["name"] == "model")
        .unwrap();
    let get_model_enum: Vec<&str> = get_model["schema"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(get_model_enum.contains(&"u2net"));
    assert!(!get_model_enum.contains(&"atlascloud"));
    assert_eq!(get_model["schema"]["default"], "bria-rmbg");
    let url_param = get_params
        .iter()
        .find(|param| param["name"] == "url")
        .unwrap();
    assert_eq!(url_param["required"], true);

    for status in ["200", "400", "413", "422", "500"] {
        assert!(
            paths["post"]["responses"].get(status).is_some(),
            "missing response {status}"
        );
        assert!(paths["get"]["responses"].get(status).is_some());
    }
    assert!(paths["post"]["responses"]["200"]["content"]["image/png"].is_object());

    // Browser UI.
    let response = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    assert!(
        content_type.starts_with("text/html"),
        "content-type: {content_type}"
    );
    let ui = response.text().await.unwrap();
    assert!(ui.contains("<form"));
    assert!(ui.contains("type=\"file\""));
    assert!(ui.contains("<option value=\"u2net\""));
    assert!(ui.contains("<option value=\"bria-rmbg\" selected"));
    assert!(!ui.contains("<option value=\"atlascloud\""));
    assert!(ui.contains("Alpha matting"));
    assert!(ui.contains("ViTMatte"));
    assert!(ui.contains("/api/remove"));
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_models_and_ui_flag_reflect_in_docs_and_ui() {
    let client = client();
    let (_factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        allow_remote_models: true,
        enable_ui: false,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let doc: Value = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let schema = &doc["paths"]["/api/remove"]["post"]["requestBody"]["content"]["multipart/form-data"]
        ["schema"];
    let post_model_enum: Vec<&str> = schema["properties"]["model"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(post_model_enum.contains(&"atlascloud"));
    assert!(post_model_enum.contains(&"withoutbg"));

    let response = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 404);

    // Docs remain available even when the UI is disabled.
    let response = client.get(format!("{base}/api")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);

    // UI HTML itself lists remote models when enabled.
    let ui_enabled = ServerConfig {
        allow_remote_models: true,
        enable_ui: true,
        ..ServerConfig::default()
    };
    let (_factory2, trait_factory2) = recording_factory();
    let (base2, handle2) = spawn_server(ui_enabled, trait_factory2).await;
    let ui = client
        .get(format!("{base2}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(ui.contains("<option value=\"atlascloud\""));
    assert!(ui.contains("<option value=\"withoutbg\""));
    handle2.abort();
    handle.abort();
}

// ---------------------------------------------------------------------------
// Cache key normalization, typed error mapping, readiness and backpressure
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_model_ignores_irrelevant_extras_for_cache_key() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    for extras in [
        json!({}).to_string(),
        json!({ "api_key": "random-1" }).to_string(),
        json!({
            "api_key": "random-2",
            "model_path": "a",
            "model": "some-remote-model",
            "timeout": 1.0,
            "poll_timeout": 2.0
        })
        .to_string(),
        json!({ "sam_model": "sam_vit_b_01ec64", "sam_quant": true }).to_string(),
    ] {
        let response = post(
            &client,
            &base,
            &png,
            "u2net",
            &[("extras", extras.as_str())],
        )
        .await;
        assert_eq!(response.status().as_u16(), 200, "extras {extras}");
    }
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn configured_threads_are_applied_to_session_options() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        threads: Some(3),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    for _ in 0..2 {
        let response = post(&client, &base, &png, "u2net", &[]).await;
        assert_eq!(response.status().as_u16(), 200);
    }
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].options.threads, Some(3));
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_build_and_prompt_errors_map_to_client_errors() {
    let png = tiny_png();
    let client = client();
    let factory: Arc<dyn SessionFactory> = Arc::new(TypedValidationFactory);
    let config = ServerConfig {
        allow_remote_models: true,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, factory).await;

    // Missing custom model_path -> 422 (not 500).
    let response = post(&client, &base, &png, "u2net_custom", &[]).await;
    assert_eq!(response.status().as_u16(), 422);
    assert_ne!(json_detail(response).await, "");

    // Outside custom model_path -> 400 (not 500).
    let extras = json!({ "model_path": "/outside/model.onnx" }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "u2net_custom",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 400);
    assert!(json_detail(response).await.contains("model_path"));

    // Invalid SAM checkpoint -> 400 (not 500).
    let extras = json!({ "sam_model": "not-a-sam-model" }).to_string();
    let response = post(&client, &base, &png, "sam", &[("extras", extras.as_str())]).await;
    assert_eq!(response.status().as_u16(), 400);
    assert_ne!(json_detail(response).await, "");

    // Invalid SAM prompt -> 400 (not 500), validated during prediction.
    let extras = json!({ "sam_prompt": [{ "type": "point", "data": [1] }] }).to_string();
    let response = post(&client, &base, &png, "sam", &[("extras", extras.as_str())]).await;
    assert_eq!(response.status().as_u16(), 400);
    assert!(!json_detail(response).await.is_empty());

    // Valid SAM prompt still succeeds.
    let extras =
        json!({ "sam_prompt": [{ "type": "point", "data": [2, 2], "label": 1 }] }).to_string();
    let response = post(&client, &base, &png, "sam", &[("extras", extras.as_str())]).await;
    assert_eq!(response.status().as_u16(), 200);

    // Remote models without an API key -> 400 (not 500).
    for model in ["atlascloud", "withoutbg"] {
        let response = post(&client, &base, &png, model, &[]).await;
        assert_eq!(response.status().as_u16(), 400, "model {model}");
        assert_ne!(json_detail(response).await, "");
    }

    // Valid remote request with an API key still works.
    let extras = json!({ "api_key": "test-key" }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "atlascloud",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn readyz_and_request_id_headers_are_present() {
    let client = client();
    let (_factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    let response = client.get(format!("{base}/readyz")).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let ready_id = response
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    assert!(ready_id.is_some());
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["status"], "ready");

    let first = client.get(format!("{base}/healthz")).send().await.unwrap();
    let first_id = first
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    assert!(first_id.is_some());
    let second = client.get(format!("{base}/healthz")).send().await.unwrap();
    let second_id = second
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    assert!(second_id.is_some());
    assert_ne!(first_id, second_id);

    // Error responses also carry a request id.
    let response = client
        .post(format!("{base}/api/remove"))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_client_error());
    assert!(response.headers().get("x-request-id").is_some());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_in_flight_rejects_excess_requests_with_503_and_retry_after() {
    let png = tiny_png();
    let client = client();
    let blocking = Arc::new(BlockingFactory::new());
    let trait_factory: Arc<dyn SessionFactory> = blocking.clone();
    let config = ServerConfig {
        max_in_flight: 1,
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let first = {
        let client = client.clone();
        let base = base.clone();
        let png = png.clone();
        tokio::spawn(async move { post(&client, &base, &png, "u2net", &[]).await })
    };
    wait_until("first request entered factory", || blocking.started()).await;

    let response = post(&client, &base, &png, "u2netp", &[]).await;
    assert_eq!(response.status().as_u16(), 503);
    assert_eq!(
        response
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );
    assert_eq!(json_detail(response).await, "Server is busy");
    assert_eq!(blocking.calls(), 1);

    blocking.release();
    let first_response = first.await.unwrap();
    assert_eq!(first_response.status().as_u16(), 200);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_timeout_returns_504() {
    let png = tiny_png();
    let client = client();
    let blocking = Arc::new(BlockingFactory::new());
    let trait_factory: Arc<dyn SessionFactory> = blocking.clone();
    let config = ServerConfig {
        request_timeout: Duration::from_millis(100),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 504);
    assert!(!json_detail(response).await.is_empty());
    blocking.release();
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_pending_build_queue_returns_503() {
    let png = tiny_png();
    let client = client();
    let blocking = Arc::new(BlockingFactory::new());
    let trait_factory: Arc<dyn SessionFactory> = blocking.clone();
    let config = ServerConfig {
        max_sessions: 2,
        max_pending_sessions: Some(1),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let first = {
        let client = client.clone();
        let base = base.clone();
        let png = png.clone();
        tokio::spawn(async move {
            let extras = json!({ "model_path": "a" }).to_string();
            post(
                &client,
                &base,
                &png,
                "u2net_custom",
                &[("extras", extras.as_str())],
            )
            .await
        })
    };
    wait_until("first pending build started", || blocking.started()).await;

    let extras = json!({ "model_path": "b" }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "u2net_custom",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 503);
    assert!(
        json_detail(response)
            .await
            .contains("session build queue is full")
    );
    assert_eq!(blocking.calls(), 1);

    blocking.release();
    let first_response = first.await.unwrap();
    assert_eq!(first_response.status().as_u16(), 200);
    handle.abort();
}

// ---------------------------------------------------------------------------
// Round-2 hardening: admission permits, timeouts, multipart limits, sanitization
// ---------------------------------------------------------------------------

struct FailingFactory {
    kind: &'static str,
}

impl SessionFactory for FailingFactory {
    fn create(&self, _model: &str, _options: &SessionOptions) -> Result<BoxSession> {
        match self.kind {
            "io" => Err(RembgError::Io(std::io::Error::other(
                "secret path C:\\models\\private.onnx",
            ))),
            "download" => Err(RembgError::Download(
                "https://internal.example/secret".into(),
            )),
            "ort" => Err(RembgError::Ort(
                "secret ort failure /tmp/private/model.onnx".into(),
            )),
            "remote" => Err(RembgError::Remote("upstream body secret".into())),
            "http" => Err(RembgError::Http("https://upstream.example/secret".into())),
            "matting" => Err(RembgError::Matting("secret matting".into())),
            "other" => Err(RembgError::Other("secret other".into())),
            "image" => Err(RembgError::Image(image::ImageError::IoError(
                std::io::Error::other("secret image"),
            ))),
            "long_input" => Err(RembgError::InvalidInput(format!(
                "prefix {}",
                "x".repeat(500)
            ))),
            _ => Err(RembgError::Other("secret unknown".into())),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn timed_out_work_keeps_admission_permit_until_blocking_finishes() {
    let png = tiny_png();
    let client = client();
    let blocking = Arc::new(BlockingFactory::new());
    let trait_factory: Arc<dyn SessionFactory> = blocking.clone();
    let config = ServerConfig {
        max_in_flight: 1,
        request_timeout: Duration::from_millis(100),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let first = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(first.status().as_u16(), 504);
    wait_until("first request entered factory", || blocking.started()).await;

    // The timed-out request's blocking build is still running, so its permit
    // must still be held and the next request must be rejected as busy.
    let second = post(&client, &base, &png, "u2netp", &[]).await;
    assert_eq!(second.status().as_u16(), 503);
    assert_eq!(
        second
            .headers()
            .get("retry-after")
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );
    assert_eq!(json_detail(second).await, "Server is busy");
    assert_eq!(blocking.calls(), 1);

    blocking.release();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let response = post(&client, &base, &png, "u2net", &[]).await;
        let status = response.status().as_u16();
        if status != 503 {
            assert_eq!(status, 200);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "admission permit was not released after blocking work finished"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admission_permit_covers_slow_upload_body_read() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        max_in_flight: 1,
        body_read_timeout: Duration::from_millis(300),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let addr = base.strip_prefix("http://").unwrap().to_owned();
    let mut stream = TcpStream::connect(&addr).await.unwrap();
    let head = format!(
        "POST /api/remove HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary=x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    // Give the server time to admit the request and start waiting on the body.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 503);
    assert_eq!(json_detail(response).await, "Server is busy");
    assert!(factory.created().is_empty());

    drop(stream);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let response = post(&client, &base, &png, "u2net", &[]).await;
        let status = response.status().as_u16();
        if status != 503 {
            assert_eq!(status, 200);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "slow upload did not release its admission permit"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stalled_chunked_body_returns_408_after_body_read_timeout() {
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        body_read_timeout: Duration::from_millis(100),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let addr = base.strip_prefix("http://").unwrap().to_owned();
    let mut stream = TcpStream::connect(&addr).await.unwrap();
    let head = format!(
        "POST /api/remove HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary=x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).await.unwrap();

    let mut response = Vec::new();
    let read =
        tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response)).await;
    assert!(
        read.is_ok(),
        "timed out waiting for body-read timeout response"
    );
    let text = String::from_utf8_lossy(&response);
    assert!(
        text.starts_with("HTTP/1.1 408") || text.starts_with("HTTP/1.0 408"),
        "unexpected response: {text}"
    );
    assert!(
        text.contains("Request body read timed out."),
        "unexpected response: {text}"
    );
    assert!(factory.created().is_empty());
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multipart_extras_overhead_and_field_count_limits_are_enforced() {
    let png = tiny_png();
    let client = client();

    // Oversized extras field (> 256 KiB) with default aggregate overhead.
    {
        let (factory, trait_factory) = recording_factory();
        let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;
        let big_extras = format!("{{\"api_key\":\"{}\"}}", "x".repeat(300 * 1024));
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("extras", big_extras.as_str())],
            Some(("a.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 413);
        assert!(!json_detail(response).await.is_empty());
        assert!(factory.created().is_empty());
        handle.abort();
    }

    // Independent non-file form field overhead cap.
    {
        let (factory, trait_factory) = recording_factory();
        let config = ServerConfig {
            max_image_bytes: 64 * 1024,
            max_form_overhead_bytes: 64,
            ..ServerConfig::default()
        };
        let (base, handle) = spawn_server(config, trait_factory).await;
        let large_value = "x".repeat(200);
        let response = post_form(
            &client,
            &base,
            &[("model", "u2net"), ("a", large_value.as_str())],
            Some(("a.png", &png)),
            &[],
        )
        .await;
        assert_eq!(response.status().as_u16(), 413);
        assert!(!json_detail(response).await.is_empty());
        assert!(factory.created().is_empty());
        handle.abort();
    }

    // Field count cap (32 fields max, including the file field).
    {
        let (factory, trait_factory) = recording_factory();
        let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;
        let mut form = reqwest::multipart::Form::new();
        for index in 0..33 {
            form = form.text(format!("f{index}"), "1".to_owned());
        }
        form = form.part(
            "file",
            reqwest::multipart::Part::bytes(png.clone())
                .file_name("a.png")
                .mime_str("image/png")
                .unwrap(),
        );
        let response = client
            .post(format!("{base}/api/remove"))
            .multipart(form)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 400);
        assert!(!json_detail(response).await.is_empty());
        assert!(factory.created().is_empty());
        handle.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn server_session_replicas_config_wins_over_client_extras() {
    let png = tiny_png();
    let client = client();

    // Server config 2: client extras cannot override it or churn the cache.
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        session_replicas: Some(2),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;

    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].options.session_replicas, Some(2));

    // A valid client value is accepted syntactically but ignored; the
    // overridden option matches the cached session, so it is reused.
    let extras = json!({ "session_replicas": 3 }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "u2net",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].options.session_replicas, Some(2));

    // Invalid extras values, including values above the hard cap, are rejected.
    for bad in ["0", "-1", "\"two\"", "1.5", "1000"] {
        let extras = format!("{{\"session_replicas\": {bad}}}");
        let response = post(
            &client,
            &base,
            &png,
            "u2net",
            &[("extras", extras.as_str())],
        )
        .await;
        assert_eq!(response.status().as_u16(), 400, "extras {extras}");
        let detail = json_detail(response).await;
        assert!(
            detail.contains("session_replicas"),
            "detail for {extras}: {detail}"
        );
    }
    handle.abort();

    // Server config 1: a client requesting 2 still gets 1.
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        session_replicas: Some(1),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;
    let extras = json!({ "session_replicas": 2 }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "u2net",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].options.session_replicas, Some(1));
    handle.abort();

    // Server config None (automatic): a client value cannot force replicas.
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;
    let extras = json!({ "session_replicas": 2 }).to_string();
    let response = post(
        &client,
        &base,
        &png,
        "u2net",
        &[("extras", extras.as_str())],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].options.session_replicas, None);
    handle.abort();

    // Out-of-range server config is clamped when the app is built.
    let (factory, trait_factory) = recording_factory();
    let config = ServerConfig {
        session_replicas: Some(usize::MAX),
        ..ServerConfig::default()
    };
    let (base, handle) = spawn_server(config, trait_factory).await;
    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 200);
    let created = factory.created();
    assert_eq!(created.len(), 1);
    assert_eq!(
        created[0].options.session_replicas,
        Some(MAX_SESSION_REPLICAS)
    );
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_query_extras_are_rejected() {
    let png = tiny_png();
    let client = client();
    let (factory, trait_factory) = recording_factory();
    let (base, handle) = spawn_server(ServerConfig::default(), trait_factory).await;

    let oversized = "x".repeat(256 * 1024 + 1);
    let body = raw_multipart_body("x", &[("model", "u2net")], Some(("a.png", &png)));
    let response = raw_post_with_query(&base, &format!("extras={oversized}"), "x", &body).await;
    // Hyper rejects very long request targets with 414 before routing; a
    // request that reaches the handler with oversized extras gets 413. Either
    // way the request is refused before any session is built.
    assert!(
        response.starts_with("HTTP/1.1 413") || response.starts_with("HTTP/1.1 414"),
        "unexpected response: {}",
        response.chars().take(200).collect::<String>()
    );
    assert!(factory.created().is_empty());

    // Normal extras passed through the query string still work.
    let response = post_form(
        &client,
        &base,
        &[("model", "u2net")],
        Some(("a.png", &png)),
        &[("extras", r#"{"putalpha": true}"#)],
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(factory.created().len(), 1);
    handle.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn internal_errors_are_sanitized_and_client_details_are_truncated() {
    let png = tiny_png();
    let client = client();
    let cases: &[(&str, u16, &str)] = &[
        ("io", 500, "internal server error"),
        ("download", 500, "internal server error"),
        ("ort", 500, "internal server error"),
        ("remote", 500, "internal server error"),
        ("http", 500, "internal server error"),
        ("matting", 500, "model processing failed"),
        ("other", 500, "internal server error"),
        ("image", 400, "Invalid image data."),
    ];
    for (kind, status, expected) in cases {
        let factory: Arc<dyn SessionFactory> = Arc::new(FailingFactory { kind });
        let (base, handle) = spawn_server(ServerConfig::default(), factory).await;
        let response = post(&client, &base, &png, "u2net", &[]).await;
        assert_eq!(response.status().as_u16(), *status, "kind {kind}");
        let detail = json_detail(response).await;
        assert_eq!(&detail, expected, "kind {kind}");
        assert!(!detail.contains("secret"), "leak for {kind}: {detail}");
        assert!(
            !detail.contains("https://") && !detail.contains("C:\\"),
            "leak for {kind}: {detail}"
        );
        handle.abort();
    }

    let factory: Arc<dyn SessionFactory> = Arc::new(FailingFactory { kind: "long_input" });
    let (base, handle) = spawn_server(ServerConfig::default(), factory).await;
    let response = post(&client, &base, &png, "u2net", &[]).await;
    assert_eq!(response.status().as_u16(), 400);
    let detail = json_detail(response).await;
    assert!(
        detail.chars().count() <= 128,
        "detail too long: {} chars",
        detail.chars().count()
    );
    assert!(detail.starts_with("prefix"), "detail: {detail}");
    handle.abort();
}

// ---------------------------------------------------------------------------
// Real end-to-end ONNX inference over an actual TCP listener
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn fixture(relative: &str) -> PathBuf {
    repo_root().join("tests").join("fixtures").join(relative)
}

#[test]
fn real_onnx_end_to_end_over_http() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let model_dir = home.join("models").join("custom");
    std::fs::create_dir_all(&model_dir).unwrap();
    let model_path = model_dir.join("tiny.onnx");
    std::fs::copy(fixture("onnx/tiny_u2net.onnx"), &model_path).unwrap();
    let png = std::fs::read(fixture("tiny.png")).unwrap();

    temp_env::with_vars(
        [
            ("REMBG_HOME", Some(home.as_os_str())),
            ("U2NET_HOME", Some(OsStr::new(""))),
            ("XDG_DATA_HOME", Some(OsStr::new(""))),
            ("MODEL_CHECKSUM_DISABLED", None),
            ("REMBG_DEFAULT_MODEL", None),
        ],
        || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let app = build_app(ServerConfig::default());
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let server = tokio::spawn(async move {
                    let _ = axum::serve(listener, app).await;
                });

                let extras = json!({
                    "model_path": model_path.to_string_lossy()
                })
                .to_string();
                let form = reqwest::multipart::Form::new()
                    .text("model", "u2net_custom")
                    .part(
                        "file",
                        reqwest::multipart::Part::bytes(png.clone())
                            .file_name("tiny.png")
                            .mime_str("image/png")
                            .unwrap(),
                    );
                let response = client()
                    .post(url_with_query(
                        &format!("http://{addr}/api/remove"),
                        &[("extras", extras.as_str())],
                    ))
                    .multipart(form)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status().as_u16(), 200);
                let content_type = response
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                assert!(
                    content_type.starts_with("image/png"),
                    "content-type: {content_type}"
                );
                let bytes = response.bytes().await.unwrap();
                assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
                let decoded = image::load_from_memory(&bytes).unwrap();
                assert_eq!(decoded.width(), 8);
                assert_eq!(decoded.height(), 8);
                let rgba = decoded.to_rgba8();
                assert!(
                    rgba.pixels().any(|pixel| pixel[3] > 0),
                    "expected some foreground alpha"
                );
                server.abort();
            });
        },
    );
}
