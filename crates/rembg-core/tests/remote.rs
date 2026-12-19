#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::{
    DynamicImage, GenericImageView, GrayAlphaImage, GrayImage, Luma, LumaA, Rgb, RgbImage, Rgba,
    RgbaImage,
};
use rembg_core::error::RembgError;
use rembg_core::image_ops::{encode_png, load_image};
use rembg_core::remote::atlascloud::{
    API_BASE, AtlasCloudSession, DEFAULT_MODEL, DEFAULT_TIMEOUT, GENERATE_URL, MAX_MODEL_ID_LEN,
    MAX_POLL_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS as ATLASCLOUD_MAX_TIMEOUT, MAX_UPLOAD_BYTES,
    POLL_INTERVAL, POLL_TIMEOUT, PREDICTION_URL, USER_AGENT,
};
use rembg_core::remote::withoutbg::{
    API_URL, DEFAULT_TIMEOUT as WITHOUTBG_DEFAULT_TIMEOUT,
    MAX_TIMEOUT_SECONDS as WITHOUTBG_MAX_TIMEOUT, MAX_UPLOAD_BYTES as WITHOUTBG_MAX_UPLOAD_BYTES,
    USER_AGENT as WITHOUTBG_USER_AGENT, WithoutBgSession,
};
use rembg_core::session::{PredictOptions, Session, SessionOptions};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Minimal blocking HTTP/1.1 test server (real sockets, no reqwest mocking).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl RecordedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }
}

struct TestResponse {
    status: u16,
    content_type: String,
    body: Vec<u8>,
}

impl TestResponse {
    fn json(status: u16, value: Value) -> Self {
        Self {
            status,
            content_type: "application/json".to_owned(),
            body: serde_json::to_vec(&value).unwrap(),
        }
    }

    fn raw(status: u16, content_type: &str, body: &[u8]) -> Self {
        Self {
            status,
            content_type: content_type.to_owned(),
            body: body.to_vec(),
        }
    }

    fn png(status: u16, image: &DynamicImage) -> Self {
        Self::raw(status, "image/png", &encode_png(image).unwrap())
    }
}

struct TestServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

impl TestServer {
    fn start<F>(build_responses: F) -> Self
    where
        F: FnOnce(&str) -> Vec<TestResponse>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let responses = build_responses(&base_url);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);

        thread::spawn(move || {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
                if let Some(request) = read_request(&mut stream) {
                    recorded.lock().unwrap().push(request);
                    let _ = write_response(&mut stream, &response);
                }
                let _ = stream.flush();
            }
        });

        Self { base_url, requests }
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().unwrap().clone()
    }
}

fn read_request(stream: &mut TcpStream) -> Option<RecordedRequest> {
    let mut header_bytes = Vec::new();
    let mut byte = [0u8; 1];
    while !header_bytes.ends_with(b"\r\n\r\n") {
        let read = stream.read(&mut byte).ok()?;
        if read == 0 {
            return None;
        }
        header_bytes.push(byte[0]);
        if header_bytes.len() > 64 * 1024 {
            return None;
        }
    }
    let header_text = String::from_utf8_lossy(&header_bytes[..header_bytes.len() - 4]);
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
        }
    }

    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        stream.read_exact(&mut body).ok()?;
    }

    Some(RecordedRequest {
        method,
        path,
        headers,
        body,
    })
}

fn write_response(stream: &mut TcpStream, response: &TestResponse) -> std::io::Result<()> {
    let reason = match response.status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Status",
    };
    let head = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.status,
        response.content_type,
        response.body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&response.body)
}

// ---------------------------------------------------------------------------
// Test helpers.
// ---------------------------------------------------------------------------

fn with_env<T>(
    withoutbg_key: Option<&str>,
    atlascloud_key: Option<&str>,
    atlascloud_model: Option<&str>,
    f: impl FnOnce() -> T,
) -> T {
    temp_env::with_vars(
        [
            ("WITHOUTBG_API_KEY", withoutbg_key),
            ("ATLASCLOUD_API_KEY", atlascloud_key),
            ("ATLASCLOUD_MODEL", atlascloud_model),
        ],
        f,
    )
}

fn png_bytes(image: &DynamicImage) -> Vec<u8> {
    encode_png(image).unwrap()
}

fn rgb_image(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([255, 0, 0])))
}

fn gray_mask_image(width: u32, height: u32, value: u8) -> DynamicImage {
    DynamicImage::ImageLuma8(GrayImage::from_pixel(width, height, Luma([value])))
}

fn noisy_rgb_image(width: u32, height: u32) -> DynamicImage {
    let mut image = RgbImage::new(width, height);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for pixel in image.pixels_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *pixel = Rgb([
            (state >> 24) as u8,
            (state >> 40) as u8,
            (state >> 56) as u8,
        ]);
    }
    DynamicImage::ImageRgb8(image)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn multipart_file_payload<'a>(request: &'a RecordedRequest, content_type: &str) -> &'a [u8] {
    let boundary = content_type
        .split("boundary=")
        .nth(1)
        .expect("multipart boundary");
    let header_end = find_subslice(&request.body, b"\r\n\r\n").expect("part headers") + 4;
    let closing = format!("\r\n--{boundary}--\r\n");
    let payload_end = find_subslice(&request.body[header_end..], closing.as_bytes())
        .expect("closing boundary")
        + header_end;
    &request.body[header_end..payload_end]
}

fn closed_local_url() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{address}")
}

// ---------------------------------------------------------------------------
// WithoutBG tests.
// ---------------------------------------------------------------------------

#[test]
fn withoutbg_missing_api_key_raises() {
    with_env(None, Some("apikey_test"), None, || {
        let err = WithoutBgSession::new(&SessionOptions::default()).unwrap_err();
        assert!(matches!(err, RembgError::MissingApiKey(_)), "{err:?}");
        assert!(err.to_string().contains("API key"), "{err}");

        let options = SessionOptions {
            api_key: Some(String::new()),
            ..SessionOptions::default()
        };
        let err = WithoutBgSession::new(&options).unwrap_err();
        assert!(matches!(err, RembgError::MissingApiKey(_)), "{err:?}");
    });
}

#[test]
fn withoutbg_api_key_from_env_and_override() {
    with_env(Some("sk_from_env"), Some("apikey_test"), None, || {
        let from_env = WithoutBgSession::new(&SessionOptions::default()).unwrap();
        assert_eq!(from_env.api_key(), "sk_from_env");

        let options = SessionOptions {
            api_key: Some("sk_kwarg".to_owned()),
            ..SessionOptions::default()
        };
        let overridden = WithoutBgSession::new(&options).unwrap();
        assert_eq!(overridden.api_key(), "sk_kwarg");

        let empty = SessionOptions {
            api_key: Some(String::new()),
            ..SessionOptions::default()
        };
        let fallback = WithoutBgSession::new(&empty).unwrap();
        assert_eq!(fallback.api_key(), "sk_from_env");
    });
}

#[test]
fn withoutbg_invalid_timeout_is_rejected() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let options = SessionOptions {
                timeout: Some(bad),
                ..SessionOptions::default()
            };
            let err = WithoutBgSession::new(&options).unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("timeout"), "{err}");
        }
    });
}

#[test]
fn withoutbg_flags_constants_and_registry() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let session = WithoutBgSession::new(&SessionOptions::default()).unwrap();
        assert_eq!(session.model_name(), "withoutbg");
        assert!(!session.is_local());
        assert!(session.requires_credentials());
        assert!(session.has_usage_cost());
        assert_eq!(session.api_url(), API_URL);
        assert_eq!(session.timeout(), Duration::from_secs_f64(60.0));
        assert_eq!(API_URL, "https://api.withoutbg.com/v1.0/alpha-channel");
        assert_eq!(WITHOUTBG_DEFAULT_TIMEOUT, 60.0);
        assert_eq!(WITHOUTBG_MAX_UPLOAD_BYTES, 20 * 1024 * 1024);
        assert_eq!(MAX_UPLOAD_BYTES, 20 * 1024 * 1024);
        assert!(WITHOUTBG_USER_AGENT.starts_with("rembg/"));
        assert_eq!(WITHOUTBG_USER_AGENT, USER_AGENT);

        assert!(rembg_core::models::model_names().contains(&"withoutbg"));
        assert!(rembg_core::models::model_requires_credentials("withoutbg"));
        assert!(rembg_core::models::model_has_usage_cost("withoutbg"));
        assert!(!rembg_core::models::model_is_local("withoutbg"));
        assert!(!rembg_core::models::downloadable_model_names().contains(&"withoutbg"));
        assert!(!rembg_core::models::no_credentials_model_names().contains(&"withoutbg"));

        let parsed =
            rembg_core::parse_extras(Some(r#"{"api_key":"k","timeout":5,"poll_timeout":1}"#))
                .unwrap();
        assert_eq!(parsed.session.api_key.as_deref(), Some("k"));
        assert_eq!(parsed.session.timeout, Some(5.0));
    });
}

#[test]
fn withoutbg_predict_multipart_and_resize() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server =
            TestServer::start(|_| vec![TestResponse::png(200, &gray_mask_image(20, 15, 200))]);
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/v1.0/alpha-channel", server.base_url()));
        let image = rgb_image(40, 30);

        let masks = session.predict(&image, &PredictOptions::default()).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].dimensions(), (40, 30));
        let center = masks[0].get_pixel(20, 15)[0];
        assert!(
            (i16::from(center) - 200).abs() <= 3,
            "expected resized alpha near 200, got {center}"
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1.0/alpha-channel");
        assert_eq!(request.header("x-api-key"), Some("sk_test"));
        assert_eq!(request.header("user-agent"), Some(USER_AGENT));
        let content_type = request.header("content-type").expect("content-type");
        assert!(content_type.starts_with("multipart/form-data; boundary=----rembg"));
        let boundary = content_type.split("boundary=").nth(1).unwrap();
        assert!(boundary.starts_with("----rembg"));
        assert_eq!(
            request.header("content-length"),
            Some(request.body.len().to_string().as_str())
        );
        assert!(
            request
                .body
                .starts_with(format!("--{boundary}\r\n").as_bytes())
        );
        assert!(
            find_subslice(
                &request.body,
                b"Content-Disposition: form-data; name=\"file\"; filename=\"image.png\"\r\n"
            )
            .is_some()
        );
        assert!(
            find_subslice(
                &request.body,
                b"Content-Type: image/png\r\n\r\n\x89PNG\r\n\x1a\n"
            )
            .is_some()
        );
        let payload = multipart_file_payload(request, content_type);
        assert!(payload.starts_with(b"\x89PNG\r\n\x1a\n"));
        let uploaded = load_image(payload).unwrap();
        assert_eq!(uploaded.dimensions(), (40, 30));
        assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));
    });
}

#[test]
fn withoutbg_non_rgb_input_uploads_png() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::png(200, &gray_mask_image(40, 30, 200)),
                TestResponse::png(200, &gray_mask_image(40, 30, 200)),
            ]
        });
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/alpha", server.base_url()));

        let luma = DynamicImage::ImageLuma8(GrayImage::from_pixel(40, 30, Luma([100])));
        let masks = session.predict(&luma, &PredictOptions::default()).unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));

        let luma_alpha =
            DynamicImage::ImageLumaA8(GrayAlphaImage::from_pixel(40, 30, LumaA([100, 128])));
        let masks = session
            .predict(&luma_alpha, &PredictOptions::default())
            .unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));

        let requests = server.requests();
        assert_eq!(requests.len(), 2);

        let content_type = requests[0].header("content-type").unwrap();
        let payload = multipart_file_payload(&requests[0], content_type);
        assert!(payload.starts_with(b"\x89PNG\r\n\x1a\n"));
        let uploaded = load_image(payload).unwrap();
        assert_eq!(uploaded.dimensions(), (40, 30));
        assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));

        let content_type = requests[1].header("content-type").unwrap();
        let payload = multipart_file_payload(&requests[1], content_type);
        assert!(payload.starts_with(b"\x89PNG\r\n\x1a\n"));
        let uploaded = load_image(payload).unwrap();
        assert_eq!(uploaded.dimensions(), (40, 30));
        assert!(matches!(uploaded, DynamicImage::ImageRgba8(_)));
    });
}

#[test]
fn withoutbg_oversized_upload_rejected_before_request() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| Vec::new());
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/alpha", server.base_url()));
        let image = noisy_rgb_image(3000, 3000);

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        let message = err.to_string();
        assert!(message.contains("20 MB limit"), "{message}");
        assert!(message.contains("withoutbg upload exceeds"), "{message}");
        assert!(server.requests().is_empty());
    });
}

#[test]
fn withoutbg_http_error_parses_detail() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(401, json!({"detail": "Invalid API Key"})),
                TestResponse::raw(500, "text/plain", b"boom"),
            ]
        });
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/alpha", server.base_url()));
        let image = rgb_image(10, 10);

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            "withoutbg API error (401): Invalid API Key"
        );

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(err.to_string(), "withoutbg API error (500): boom");
        assert_eq!(server.requests().len(), 2);
    });
}

#[test]
fn withoutbg_transport_error_is_wrapped() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/alpha", closed_local_url()));
        let err = session
            .predict(&rgb_image(8, 8), &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert!(
            err.to_string().contains("withoutbg API request failed:"),
            "{err}"
        );
    });
}

// ---------------------------------------------------------------------------
// Atlas Cloud tests.
// ---------------------------------------------------------------------------

#[test]
fn atlascloud_missing_api_key_raises() {
    with_env(Some("sk_test"), None, None, || {
        let err = AtlasCloudSession::new(&SessionOptions::default()).unwrap_err();
        assert!(matches!(err, RembgError::MissingApiKey(_)), "{err:?}");
        assert!(err.to_string().contains("API key"), "{err}");

        let options = SessionOptions {
            api_key: Some(String::new()),
            ..SessionOptions::default()
        };
        let err = AtlasCloudSession::new(&options).unwrap_err();
        assert!(matches!(err, RembgError::MissingApiKey(_)), "{err:?}");
    });
}

#[test]
fn atlascloud_credentials_and_model_resolution() {
    with_env(Some("sk_test"), Some("apikey_from_env"), None, || {
        let session = AtlasCloudSession::new(&SessionOptions::default()).unwrap();
        assert_eq!(session.api_key(), "apikey_from_env");
        assert_eq!(session.model(), DEFAULT_MODEL);
        assert_eq!(DEFAULT_MODEL, "midjourney/v8.2/remove-background");
        assert_eq!(session.timeout(), Duration::from_secs(60));
        assert_eq!(session.poll_timeout(), 180.0);
        assert_eq!(session.generate_url(), GENERATE_URL);
        assert_eq!(session.prediction_url(), PREDICTION_URL);
    });

    with_env(
        Some("sk_test"),
        Some("apikey_from_env"),
        Some("youchuan/v8.1/remove-background"),
        || {
            let from_env = AtlasCloudSession::new(&SessionOptions::default()).unwrap();
            assert_eq!(from_env.model(), "youchuan/v8.1/remove-background");

            let options = SessionOptions {
                model: Some("other/model".to_owned()),
                ..SessionOptions::default()
            };
            let overridden = AtlasCloudSession::new(&options).unwrap();
            assert_eq!(overridden.model(), "other/model");

            let empty = SessionOptions {
                model: Some(String::new()),
                ..SessionOptions::default()
            };
            let fallback = AtlasCloudSession::new(&empty).unwrap();
            assert_eq!(fallback.model(), "youchuan/v8.1/remove-background");

            let options = SessionOptions {
                api_key: Some("apikey_kwarg".to_owned()),
                ..SessionOptions::default()
            };
            let key_override = AtlasCloudSession::new(&options).unwrap();
            assert_eq!(key_override.api_key(), "apikey_kwarg");
        },
    );

    with_env(Some("sk_test"), Some("apikey_from_env"), Some(""), || {
        let session = AtlasCloudSession::new(&SessionOptions::default()).unwrap();
        assert_eq!(session.model(), DEFAULT_MODEL);
    });
}

#[test]
fn atlascloud_invalid_timeouts_are_rejected() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let options = SessionOptions {
                timeout: Some(bad),
                ..SessionOptions::default()
            };
            let err = AtlasCloudSession::new(&options).unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("timeout"), "{err}");
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let options = SessionOptions {
                poll_timeout: Some(bad),
                ..SessionOptions::default()
            };
            let err = AtlasCloudSession::new(&options).unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("poll_timeout"), "{err}");
        }
        let options = SessionOptions {
            poll_timeout: Some(0.0),
            ..SessionOptions::default()
        };
        let session = AtlasCloudSession::new(&options).unwrap();
        assert_eq!(session.poll_timeout(), 0.0);
    });
}

#[test]
fn atlascloud_flags_constants_and_registry() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let session = AtlasCloudSession::new(&SessionOptions::default()).unwrap();
        assert_eq!(session.model_name(), "atlascloud");
        assert!(!session.is_local());
        assert!(session.requires_credentials());
        assert!(session.has_usage_cost());

        assert_eq!(API_BASE, "https://api.atlascloud.ai");
        assert_eq!(
            GENERATE_URL,
            "https://api.atlascloud.ai/api/v1/model/generateImage"
        );
        assert_eq!(
            PREDICTION_URL,
            "https://api.atlascloud.ai/api/v1/model/prediction"
        );
        assert_eq!(DEFAULT_MODEL, "midjourney/v8.2/remove-background");
        assert_eq!(DEFAULT_TIMEOUT, 60.0);
        assert_eq!(POLL_INTERVAL, 2.0);
        assert_eq!(POLL_TIMEOUT, 180.0);
        assert_eq!(MAX_UPLOAD_BYTES, 20 * 1024 * 1024);
        assert!(USER_AGENT.starts_with("rembg/"));

        assert!(rembg_core::models::model_names().contains(&"atlascloud"));
        assert!(rembg_core::models::model_requires_credentials("atlascloud"));
        assert!(rembg_core::models::model_has_usage_cost("atlascloud"));
        assert!(!rembg_core::models::model_is_local("atlascloud"));
        assert!(!rembg_core::models::downloadable_model_names().contains(&"atlascloud"));
        assert!(!rembg_core::models::no_credentials_model_names().contains(&"atlascloud"));

        let parsed =
            rembg_core::parse_extras(Some(r#"{"api_key":"k","model":"m","poll_timeout":2}"#))
                .unwrap();
        assert_eq!(parsed.session.model.as_deref(), Some("m"));
        assert_eq!(parsed.session.poll_timeout, Some(2.0));
    });
}

#[test]
fn atlascloud_polls_and_downloads_alpha() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let cutout = DynamicImage::ImageRgba8(RgbaImage::from_pixel(20, 15, Rgba([1, 2, 3, 200])));
        let cutout_png = png_bytes(&cutout);
        let server = TestServer::start(|base| {
            vec![
                TestResponse::json(
                    200,
                    json!({"data": {"id": "req-1", "status": "processing"}}),
                ),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "processing", "outputs": null}}),
                ),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/out.png")]}}),
                ),
                TestResponse::raw(200, "image/png", &cutout_png),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO)
            .with_allow_http_output(true);
        let image = rgb_image(40, 30);

        let masks = session.predict(&image, &PredictOptions::default()).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].dimensions(), (40, 30));
        let center = masks[0].get_pixel(20, 15)[0];
        assert!(
            (i16::from(center) - 200).abs() <= 3,
            "expected resized alpha near 200, got {center}"
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 4);

        let submit = &requests[0];
        assert_eq!(submit.method, "POST");
        assert_eq!(submit.path, "/api/v1/model/generateImage");
        assert_eq!(submit.header("authorization"), Some("Bearer apikey_test"));
        assert_eq!(submit.header("user-agent"), Some(USER_AGENT));
        assert_eq!(submit.header("content-type"), Some("application/json"));
        let body: Value = serde_json::from_slice(&submit.body).unwrap();
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert_eq!(body["enable_base64_output"], false);
        let data_uri = body["image"].as_str().unwrap();
        let encoded = data_uri
            .strip_prefix("data:image/png;base64,")
            .expect("data URI prefix");
        let png = STANDARD.decode(encoded).unwrap();
        let uploaded = load_image(&png).unwrap();
        assert_eq!(uploaded.dimensions(), (40, 30));
        assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));

        for request in &requests[1..3] {
            assert_eq!(request.method, "GET");
            assert_eq!(request.path, "/api/v1/model/prediction/req-1");
            assert_eq!(request.header("authorization"), Some("Bearer apikey_test"));
            assert_eq!(request.header("user-agent"), Some(USER_AGENT));
        }

        let download = &requests[3];
        assert_eq!(download.method, "GET");
        assert_eq!(download.path, "/out.png");
        assert_eq!(download.header("user-agent"), Some(USER_AGENT));
        assert_eq!(download.header("authorization"), None);
    });
}

#[test]
fn atlascloud_output_without_alpha_is_opaque() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let gray_png = png_bytes(&gray_mask_image(20, 15, 77));
        let rgb_png = png_bytes(&DynamicImage::ImageRgb8(RgbImage::from_pixel(
            20,
            15,
            Rgb([10, 20, 30]),
        )));
        let server = TestServer::start(|base| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/gray.png")]}}),
                ),
                TestResponse::raw(200, "image/png", &gray_png),
                TestResponse::json(200, json!({"data": {"id": "req-2"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/rgb.png")]}}),
                ),
                TestResponse::raw(200, "image/png", &rgb_png),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO)
            .with_allow_http_output(true);
        let image = rgb_image(40, 30);

        let masks = session.predict(&image, &PredictOptions::default()).unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));
        assert!(masks[0].pixels().all(|pixel| pixel[0] == 255));

        let masks = session.predict(&image, &PredictOptions::default()).unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));
        assert!(masks[0].pixels().all(|pixel| pixel[0] == 255));
        assert_eq!(server.requests().len(), 6);
    });
}

#[test]
fn atlascloud_non_rgb_input_uploads_png() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let cutout_png = png_bytes(&DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            40,
            30,
            Rgba([1, 2, 3, 200]),
        )));
        let server = TestServer::start(|base| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/out.png")]}}),
                ),
                TestResponse::raw(200, "image/png", &cutout_png),
                TestResponse::json(200, json!({"data": {"id": "req-2"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/out.png")]}}),
                ),
                TestResponse::raw(200, "image/png", &cutout_png),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO)
            .with_allow_http_output(true);

        let luma = DynamicImage::ImageLuma8(GrayImage::from_pixel(40, 30, Luma([100])));
        let masks = session.predict(&luma, &PredictOptions::default()).unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));

        let luma_alpha =
            DynamicImage::ImageLumaA8(GrayAlphaImage::from_pixel(40, 30, LumaA([100, 128])));
        let masks = session
            .predict(&luma_alpha, &PredictOptions::default())
            .unwrap();
        assert_eq!(masks[0].dimensions(), (40, 30));

        let requests = server.requests();
        assert_eq!(requests.len(), 6);
        for (index, expected_rgb) in [(0, true), (3, false)] {
            let body: Value = serde_json::from_slice(&requests[index].body).unwrap();
            let encoded = body["image"]
                .as_str()
                .unwrap()
                .strip_prefix("data:image/png;base64,")
                .unwrap();
            let png = STANDARD.decode(encoded).unwrap();
            let uploaded = load_image(&png).unwrap();
            assert_eq!(uploaded.dimensions(), (40, 30));
            if expected_rgb {
                assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));
            } else {
                assert!(matches!(uploaded, DynamicImage::ImageRgba8(_)));
            }
        }
    });
}

#[test]
fn atlascloud_failed_and_cancelled_statuses() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "FAILED", "error": "upstream rejected"}}),
                ),
                TestResponse::json(200, json!({"data": {"id": "req-2"}})),
                TestResponse::json(200, json!({"data": {"status": "cancelled"}})),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO);
        let image = rgb_image(10, 10);

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            "atlascloud prediction failed: upstream rejected"
        );

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            "atlascloud prediction cancelled: no error detail returned"
        );
        assert_eq!(server.requests().len(), 4);
    });
}

#[test]
fn atlascloud_poll_timeout() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(200, json!({"data": {"status": "processing"}})),
            ]
        });
        let options = SessionOptions {
            poll_timeout: Some(0.0),
            ..SessionOptions::default()
        };
        let session = AtlasCloudSession::new(&options)
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO);

        let err = session
            .predict(&rgb_image(10, 10), &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        let message = err.to_string();
        assert!(message.contains("did not finish within"), "{message}");
        assert_eq!(
            message,
            "atlascloud prediction req-1 did not finish within 0s (last status: processing)"
        );
        assert_eq!(server.requests().len(), 2);
    });
}

#[test]
fn atlascloud_http_errors_parse_message() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(401, json!({"message": "invalid api key"})),
                TestResponse::raw(400, "text/plain", b"bad request"),
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(500, json!({"message": "poll exploded"})),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO);
        let image = rgb_image(10, 10);

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            "atlascloud API error (401): invalid api key"
        );

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(err.to_string(), "atlascloud API error (400): bad request");

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(err.to_string(), "atlascloud API error (500): poll exploded");
        assert_eq!(server.requests().len(), 4);
    });
}

#[test]
fn atlascloud_missing_request_id() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(200, json!({"data": {"status": "processing"}})),
                TestResponse::json(200, json!({"data": null})),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url());
        let image = rgb_image(10, 10);

        for _ in 0..2 {
            let err = session
                .predict(&image, &PredictOptions::default())
                .unwrap_err();
            assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
            assert!(
                err.to_string().contains("did not contain a request id"),
                "{err}"
            );
        }
        assert_eq!(server.requests().len(), 2);
    });
}

#[test]
fn atlascloud_non_https_output_urls_rejected() {
    for output_url in ["file:///etc/passwd", "http://cdn/x.png", "ftp://cdn/x.png"] {
        with_env(Some("sk_test"), Some("apikey_test"), None, || {
            let server = TestServer::start(|_| {
                vec![
                    TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                    TestResponse::json(
                        200,
                        json!({"data": {"status": "completed", "outputs": [output_url]}}),
                    ),
                ]
            });
            let session = AtlasCloudSession::new(&SessionOptions::default())
                .unwrap()
                .with_api_base(server.base_url())
                .with_poll_interval(Duration::ZERO);

            let err = session
                .predict(&rgb_image(8, 8), &PredictOptions::default())
                .unwrap_err();
            assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
            assert!(
                err.to_string().contains("non-https output URL"),
                "{output_url}: {err}"
            );
            assert_eq!(server.requests().len(), 2, "{output_url}");
        });
    }
}

#[test]
fn atlascloud_output_download_http_error() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|base| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": [format!("{base}/missing.png")]}}),
                ),
                TestResponse::raw(404, "text/plain", b"nope"),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO)
            .with_allow_http_output(true);

        let err = session
            .predict(&rgb_image(8, 8), &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert_eq!(
            err.to_string(),
            format!(
                "atlascloud output download failed (404): {}/missing.png",
                server.base_url()
            )
        );
        assert_eq!(server.requests().len(), 3);
    });
}

#[test]
fn atlascloud_custom_generate_and_prediction_urls() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(
                    200,
                    json!({"data": {"status": "completed", "outputs": ["http://cdn/x.png"]}}),
                ),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_generate_url(&format!("{}/custom/generate", server.base_url()))
            .with_prediction_url(&format!("{}/custom/predict", server.base_url()))
            .with_poll_interval(Duration::ZERO);

        let err = session
            .predict(&rgb_image(8, 8), &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].path, "/custom/generate");
        assert_eq!(requests[1].path, "/custom/predict/req-1");
    });
}

#[test]
fn atlascloud_transport_error_is_wrapped() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(&closed_local_url());
        let err = session
            .predict(&rgb_image(8, 8), &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::Remote(_)), "{err:?}");
        assert!(
            err.to_string().contains("atlascloud API request failed:"),
            "{err}"
        );
    });
}

#[test]
fn atlascloud_rejects_private_output_urls() {
    let private_urls = [
        "https://127.0.0.1/x.png",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/x.png",
        "https://172.16.0.1/x.png",
        "https://192.168.1.1/x.png",
        "https://[::1]/x.png",
        "https://[::ffff:127.0.0.1]/x.png",
        "https://[::ffff:169.254.169.254]/x.png",
        "https://[2002:7f00:1::]/x.png",
        "https://[64:ff9b::7f00:1]/x.png",
        "https://localhost/x.png",
    ];
    for output_url in private_urls {
        with_env(Some("sk_test"), Some("apikey_test"), None, || {
            let server = TestServer::start(|_| {
                vec![
                    TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                    TestResponse::json(
                        200,
                        json!({"data": {"status": "completed", "outputs": [output_url]}}),
                    ),
                ]
            });
            let session = AtlasCloudSession::new(&SessionOptions::default())
                .unwrap()
                .with_api_base(server.base_url())
                .with_poll_interval(Duration::ZERO);

            let err = session
                .predict(&rgb_image(8, 8), &PredictOptions::default())
                .unwrap_err();
            assert!(
                matches!(err, RembgError::Remote(_)),
                "{output_url}: {err:?}"
            );
            assert_eq!(server.requests().len(), 2, "{output_url}");
        });
    }
}

#[test]
fn atlascloud_allow_http_output_does_not_bypass_ssrf_guard() {
    for output_url in [
        "https://127.0.0.1/x.png",
        "http://169.254.169.254/x.png",
        "http://10.0.0.1/x.png",
    ] {
        with_env(Some("sk_test"), Some("apikey_test"), None, || {
            let server = TestServer::start(|_| {
                vec![
                    TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                    TestResponse::json(
                        200,
                        json!({"data": {"status": "completed", "outputs": [output_url]}}),
                    ),
                ]
            });
            let session = AtlasCloudSession::new(&SessionOptions::default())
                .unwrap()
                .with_api_base(server.base_url())
                .with_poll_interval(Duration::ZERO)
                .with_allow_http_output(true);

            let err = session
                .predict(&rgb_image(8, 8), &PredictOptions::default())
                .unwrap_err();
            assert!(
                matches!(err, RembgError::Remote(_)),
                "{output_url}: {err:?}"
            );
            assert_eq!(server.requests().len(), 2, "{output_url}");
        });
    }
}

#[test]
fn remote_timeout_and_poll_timeout_bounds_are_enforced() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let ok = WithoutBgSession::new(&SessionOptions {
            timeout: Some(WITHOUTBG_MAX_TIMEOUT),
            ..SessionOptions::default()
        })
        .unwrap();
        assert_eq!(ok.timeout(), Duration::from_secs_f64(WITHOUTBG_MAX_TIMEOUT));
        let err = WithoutBgSession::new(&SessionOptions {
            timeout: Some(WITHOUTBG_MAX_TIMEOUT + 0.1),
            ..SessionOptions::default()
        })
        .unwrap_err();
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("timeout"), "{err}");

        let ok = AtlasCloudSession::new(&SessionOptions {
            timeout: Some(ATLASCLOUD_MAX_TIMEOUT),
            ..SessionOptions::default()
        })
        .unwrap();
        assert_eq!(
            ok.timeout(),
            Duration::from_secs_f64(ATLASCLOUD_MAX_TIMEOUT)
        );
        for bad in [ATLASCLOUD_MAX_TIMEOUT + 0.1, 600.0, 1e9] {
            let err = AtlasCloudSession::new(&SessionOptions {
                timeout: Some(bad),
                ..SessionOptions::default()
            })
            .unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("timeout"), "{bad}: {err}");
        }

        let ok = AtlasCloudSession::new(&SessionOptions {
            poll_timeout: Some(MAX_POLL_TIMEOUT_SECONDS),
            ..SessionOptions::default()
        })
        .unwrap();
        assert_eq!(ok.poll_timeout(), MAX_POLL_TIMEOUT_SECONDS);
        for bad in [MAX_POLL_TIMEOUT_SECONDS + 0.1, 3600.0, 1e9] {
            let err = AtlasCloudSession::new(&SessionOptions {
                poll_timeout: Some(bad),
                ..SessionOptions::default()
            })
            .unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("poll_timeout"), "{bad}: {err}");
        }
    });
}

#[test]
fn atlascloud_model_id_validation_bounds_length_and_charset() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let longest = "a".repeat(MAX_MODEL_ID_LEN);
        let session = AtlasCloudSession::new(&SessionOptions {
            model: Some(longest.clone()),
            ..SessionOptions::default()
        })
        .unwrap();
        assert_eq!(session.model(), longest);

        let valid_chars = "vendor/model_v1.2-beta";
        let session = AtlasCloudSession::new(&SessionOptions {
            model: Some(valid_chars.to_owned()),
            ..SessionOptions::default()
        })
        .unwrap();
        assert_eq!(session.model(), valid_chars);

        let too_long = "a".repeat(MAX_MODEL_ID_LEN + 1);
        for bad in [
            too_long.as_str(),
            "bad model",
            "bad;model",
            "model?x",
            "mod\u{e9}l",
            "vendor//model",
            "../evil",
            "vendor/../evil",
            "vendor/",
        ] {
            let err = AtlasCloudSession::new(&SessionOptions {
                model: Some(bad.to_owned()),
                ..SessionOptions::default()
            })
            .unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{bad}: {err:?}");
            assert!(err.to_string().contains("model"), "{bad}: {err}");
        }
    });

    with_env(
        Some("sk_test"),
        Some("apikey_test"),
        Some("bad model"),
        || {
            let err = AtlasCloudSession::new(&SessionOptions::default()).unwrap_err();
            assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
            assert!(err.to_string().contains("model"), "{err}");
        },
    );
}

fn rgb16_image(width: u32, height: u32) -> DynamicImage {
    let buffer: image::ImageBuffer<Rgb<u16>, Vec<u16>> =
        image::ImageBuffer::from_fn(width, height, |x, y| {
            Rgb([
                (x * 1000) as u16,
                (y * 2000) as u16,
                if (x + y) % 2 == 0 { 65535 } else { 32768 },
            ])
        });
    DynamicImage::ImageRgb16(buffer)
}

fn rgba16_image(width: u32, height: u32) -> DynamicImage {
    let buffer: image::ImageBuffer<Rgba<u16>, Vec<u16>> =
        image::ImageBuffer::from_fn(width, height, |x, y| {
            Rgba([
                (x * 1000) as u16,
                (y * 2000) as u16,
                32768,
                if (x + y) % 2 == 0 { 65535 } else { 16384 },
            ])
        });
    DynamicImage::ImageRgba16(buffer)
}

#[test]
fn withoutbg_16bit_inputs_upload_as_8bit_png() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| {
            vec![
                TestResponse::png(200, &gray_mask_image(40, 30, 200)),
                TestResponse::png(200, &gray_mask_image(40, 30, 200)),
            ]
        });
        let session = WithoutBgSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_url(&format!("{}/alpha", server.base_url()));

        for (image, expected_rgba) in [(rgb16_image(40, 30), false), (rgba16_image(40, 30), true)] {
            let masks = session.predict(&image, &PredictOptions::default()).unwrap();
            assert_eq!(masks[0].dimensions(), (40, 30));
            let requests = server.requests();
            let request = requests.last().expect("upload request");
            let content_type = request.header("content-type").unwrap();
            let payload = multipart_file_payload(request, content_type);
            let uploaded = load_image(payload).unwrap();
            assert_eq!(uploaded.dimensions(), (40, 30));
            if expected_rgba {
                assert!(matches!(uploaded, DynamicImage::ImageRgba8(_)));
            } else {
                assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));
            }
        }
    });
}

#[test]
fn atlascloud_16bit_inputs_upload_as_8bit_png() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let cutout_png = png_bytes(&DynamicImage::ImageRgba8(RgbaImage::from_pixel(
            40,
            30,
            Rgba([1, 2, 3, 200]),
        )));
        let server = TestServer::start(|base| {
            let output = format!("{base}/out.png");
            let completed = json!({"data": {"status": "completed", "outputs": [output]}});
            vec![
                TestResponse::json(200, json!({"data": {"id": "req-1"}})),
                TestResponse::json(200, completed.clone()),
                TestResponse::raw(200, "image/png", &cutout_png),
                TestResponse::json(200, json!({"data": {"id": "req-2"}})),
                TestResponse::json(200, completed),
                TestResponse::raw(200, "image/png", &cutout_png),
            ]
        });
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url())
            .with_poll_interval(Duration::ZERO)
            .with_allow_http_output(true);

        for (image, expected_rgba) in [(rgb16_image(40, 30), false), (rgba16_image(40, 30), true)] {
            let masks = session.predict(&image, &PredictOptions::default()).unwrap();
            assert_eq!(masks[0].dimensions(), (40, 30));
            let requests = server.requests();
            let submit = &requests[requests.len() - 3];
            let body: Value = serde_json::from_slice(&submit.body).unwrap();
            let encoded = body["image"]
                .as_str()
                .unwrap()
                .strip_prefix("data:image/png;base64,")
                .unwrap();
            let png = STANDARD.decode(encoded).unwrap();
            let uploaded = load_image(&png).unwrap();
            assert_eq!(uploaded.dimensions(), (40, 30));
            if expected_rgba {
                assert!(matches!(uploaded, DynamicImage::ImageRgba8(_)));
            } else {
                assert!(matches!(uploaded, DynamicImage::ImageRgb8(_)));
            }
        }
    });
}

#[test]
fn atlascloud_oversized_upload_rejected_before_request() {
    with_env(Some("sk_test"), Some("apikey_test"), None, || {
        let server = TestServer::start(|_| Vec::new());
        let session = AtlasCloudSession::new(&SessionOptions::default())
            .unwrap()
            .with_api_base(server.base_url());
        let image = noisy_rgb_image(3000, 3000);

        let err = session
            .predict(&image, &PredictOptions::default())
            .unwrap_err();
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("atlascloud upload exceeds the 20 MB limit"),
            "{message}"
        );
        assert!(server.requests().is_empty());
    });
}
