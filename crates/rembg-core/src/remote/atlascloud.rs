//! Atlas Cloud asynchronous background-removal session.

use std::io::Read;
use std::time::{Duration, Instant};

use base64::Engine as _;
use image::{DynamicImage, GrayImage, Luma};
use reqwest::blocking::{Client, Response};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, USER_AGENT as USER_AGENT_HEADER};
use serde_json::{Value, json};

use crate::error::{RembgError, Result};
use crate::image_ops::{
    encode_png, extract_alpha, load_image_no_orientation, resize_mask_lanczos, to_rgb8, to_rgba8,
};
use crate::session::{PredictOptions, Session, SessionOptions};
use crate::url_guard;

pub const API_BASE: &str = "https://api.atlascloud.ai";
pub const GENERATE_URL: &str = "https://api.atlascloud.ai/api/v1/model/generateImage";
pub const PREDICTION_URL: &str = "https://api.atlascloud.ai/api/v1/model/prediction";
pub const DEFAULT_MODEL: &str = "midjourney/v8.2/remove-background";
pub const DEFAULT_TIMEOUT: f64 = 60.0;
pub const POLL_INTERVAL: f64 = 2.0;
pub const POLL_TIMEOUT: f64 = 180.0;
pub const MAX_TIMEOUT_SECONDS: f64 = 300.0;
pub const MAX_POLL_TIMEOUT_SECONDS: f64 = 1_800.0;
pub const MAX_MODEL_ID_LEN: usize = 128;
pub const MAX_UPLOAD_BYTES: usize = 20 * 1024 * 1024;
pub const USER_AGENT: &str = concat!("rembg/", env!("CARGO_PKG_VERSION"));

const ENV_API_KEY: &str = "ATLASCLOUD_API_KEY";
const ENV_MODEL: &str = "ATLASCLOUD_MODEL";
const MAX_ERROR_BODY_BYTES: usize = 4096;
const MAX_JSON_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_OUTPUT_RESPONSE_BYTES: usize = 50 * 1024 * 1024;

fn read_limited(mut response: Response, limit: usize) -> std::result::Result<Vec<u8>, String> {
    let mut body = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        if body.len().saturating_add(read) > limit {
            return Err(format!("response exceeds {limit} byte limit"));
        }
        body.extend_from_slice(&buffer[..read]);
    }
    Ok(body)
}

#[derive(serde::Serialize)]
struct GenerateRequest<'a> {
    model: &'a str,
    image: String,
    enable_base64_output: bool,
}

pub struct AtlasCloudSession {
    api_key: String,
    model: String,
    timeout: Duration,
    poll_timeout: f64,
    poll_duration: Duration,
    poll_interval: Duration,
    generate_url: String,
    prediction_url: String,
    client: Client,
    allow_http_output: bool,
}

impl AtlasCloudSession {
    pub fn new(options: &SessionOptions) -> Result<Self> {
        let api_key = resolve_api_key(options)?;
        let model = resolve_model(options)?;
        let timeout = resolve_positive_timeout(options.timeout, "timeout")?;
        let poll_timeout = options.poll_timeout.unwrap_or(POLL_TIMEOUT);
        let poll_duration = resolve_non_negative_duration(poll_timeout, "poll_timeout")?;
        if Instant::now().checked_add(poll_duration).is_none() {
            return Err(RembgError::InvalidInput(
                "atlascloud poll_timeout is too large".into(),
            ));
        }
        let poll_interval = Duration::from_secs_f64(POLL_INTERVAL);
        let client = Client::builder()
            .timeout(timeout)
            // Never follow redirects: API credentials and output URLs are
            // attacker-influenced and must not cross origins silently.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| {
                RembgError::Remote(format!("failed to create atlascloud HTTP client: {e}"))
            })?;

        Ok(Self {
            api_key,
            model,
            timeout,
            poll_timeout,
            poll_duration,
            poll_interval,
            generate_url: GENERATE_URL.to_owned(),
            prediction_url: PREDICTION_URL.to_owned(),
            client,
            allow_http_output: false,
        })
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    pub fn poll_timeout(&self) -> f64 {
        self.poll_timeout
    }

    pub fn generate_url(&self) -> &str {
        &self.generate_url
    }

    pub fn prediction_url(&self) -> &str {
        &self.prediction_url
    }

    /// Override the API base URL, primarily for tests and self-hosted proxies.
    pub fn with_api_base(mut self, base: &str) -> Self {
        let base = base.trim_end_matches('/');
        self.generate_url = format!("{base}/api/v1/model/generateImage");
        self.prediction_url = format!("{base}/api/v1/model/prediction");
        self
    }

    pub fn with_generate_url(mut self, url: &str) -> Self {
        self.generate_url = url.to_owned();
        self
    }

    pub fn with_prediction_url(mut self, url: &str) -> Self {
        self.prediction_url = url.to_owned();
        self
    }

    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// Test-only escape hatch that lets local plain-HTTP test servers serve
    /// prediction outputs. Production behaviour still requires HTTPS.
    #[doc(hidden)]
    pub fn with_allow_http_output(mut self, allow: bool) -> Self {
        self.allow_http_output = allow;
        self
    }

    fn headers(
        &self,
        request: reqwest::blocking::RequestBuilder,
    ) -> reqwest::blocking::RequestBuilder {
        request
            .header(AUTHORIZATION, format!("Bearer {}", self.api_key))
            .header(USER_AGENT_HEADER, USER_AGENT)
    }

    fn request_json(&self, url: &str, data: Option<&[u8]>) -> Result<Value> {
        let request = if data.is_some() {
            self.client.post(url)
        } else {
            self.client.get(url)
        };
        let mut request = self.headers(request);
        if let Some(body) = data {
            request = request
                .header(CONTENT_TYPE, "application/json")
                .body(body.to_vec());
        }

        let response = request
            .send()
            .map_err(|e| RembgError::Remote(format!("atlascloud API request failed: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let raw = read_limited(response, MAX_ERROR_BODY_BYTES).unwrap_or_default();
            let raw = String::from_utf8_lossy(&raw);
            let detail = parse_error_detail(&raw);
            return Err(RembgError::Remote(format!(
                "atlascloud API error ({}): {detail}",
                status.as_u16()
            )));
        }
        let bytes = read_limited(response, MAX_JSON_RESPONSE_BYTES)
            .map_err(|e| RembgError::Remote(format!("atlascloud API request failed: {e}")))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| RembgError::Remote(format!("atlascloud API returned invalid JSON: {e}")))
    }

    fn predict_inner(&self, image: &DynamicImage) -> Result<GrayImage> {
        let image_bytes = encode_upload_png(image)?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&image_bytes);
        let request_body = GenerateRequest {
            model: &self.model,
            image: format!("data:image/png;base64,{encoded}"),
            enable_base64_output: false,
        };
        let payload = serde_json::to_vec(&request_body)
            .map_err(|e| RembgError::Remote(format!("failed to encode atlascloud request: {e}")))?;

        let response = self.request_json(&self.generate_url, Some(&payload))?;
        let submitted = response
            .get("data")
            .filter(|value| !value.is_null())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let request_id = submitted
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(ToOwned::to_owned);
        let Some(request_id) = request_id else {
            return Err(RembgError::Remote(format!(
                "atlascloud response did not contain a request id: {submitted}"
            )));
        };

        let output_url = self.poll(&request_id)?;
        let cutout_bytes = self.fetch(&output_url)?;
        let cutout = load_image_no_orientation(&cutout_bytes)?;
        let mask = if has_alpha(&cutout) {
            extract_alpha(&cutout)
        } else {
            GrayImage::from_pixel(cutout.width(), cutout.height(), Luma([255]))
        };
        Ok(resize_mask_lanczos(&mask, image.width(), image.height()))
    }

    fn poll(&self, request_id: &str) -> Result<String> {
        let deadline = Instant::now()
            .checked_add(self.poll_duration)
            .ok_or_else(|| {
                RembgError::InvalidInput("atlascloud poll_timeout is too large".into())
            })?;

        loop {
            let url = self.prediction_url_for(request_id)?;
            let response = self.request_json(&url, None)?;
            let result = response
                .get("data")
                .filter(|value| !value.is_null())
                .cloned()
                .unwrap_or_else(|| json!({}));

            if let Some(outputs) = result.get("outputs").and_then(Value::as_array)
                && !outputs.is_empty()
            {
                if let Some(url) = outputs.iter().find_map(Value::as_str) {
                    return Ok(url.to_owned());
                }
                return Err(RembgError::Remote(
                    "atlascloud prediction outputs did not contain an output URL".into(),
                ));
            }

            let status = result
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_lowercase();
            if matches!(
                status.as_str(),
                "failed" | "error" | "canceled" | "cancelled"
            ) {
                let detail = match result.get("error") {
                    Some(Value::String(message)) if !message.is_empty() => message.clone(),
                    None | Some(Value::Null | Value::Bool(false)) => {
                        "no error detail returned".to_owned()
                    }
                    Some(other) => other.to_string(),
                };
                return Err(RembgError::Remote(format!(
                    "atlascloud prediction {status}: {detail}"
                )));
            }

            if Instant::now() >= deadline {
                let last_status = if status.is_empty() {
                    "unknown"
                } else {
                    status.as_str()
                };
                return Err(RembgError::Remote(format!(
                    "atlascloud prediction {request_id} did not finish within {}s \
                     (last status: {last_status})",
                    self.poll_timeout
                )));
            }

            std::thread::sleep(self.poll_interval);
        }
    }

    /// Build `prediction_url/<request_id>` with the id percent-encoded as one
    /// path segment, so `?`, `#`, `/` or control characters in a server-provided
    /// id cannot alter the request target.
    fn prediction_url_for(&self, request_id: &str) -> Result<String> {
        let mut url = url::Url::parse(&self.prediction_url).map_err(|e| {
            RembgError::InvalidInput(format!("invalid atlascloud prediction URL: {e}"))
        })?;
        {
            let mut segments = url.path_segments_mut().map_err(|()| {
                RembgError::InvalidInput("invalid atlascloud prediction URL".into())
            })?;
            segments.pop_if_empty();
            segments.push(request_id);
        }
        Ok(url.to_string())
    }

    fn fetch(&self, url: &str) -> Result<Vec<u8>> {
        // Output URLs come from the remote service, so they are untrusted:
        // require HTTPS (except explicit localhost test servers), reject
        // private/internal IPs and DNS answers, and pin the connection to the
        // validated addresses to prevent DNS rebinding.
        let (validated_url, addrs) = url_guard::validate_output_url(url, self.allow_http_output)
            .map_err(RembgError::Remote)?;
        let mut builder = Client::builder()
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy();
        if let Some(url::Host::Domain(domain)) = validated_url.host() {
            builder = builder.resolve_to_addrs(domain, &addrs);
        }
        let client = builder.build().map_err(|e| {
            RembgError::Remote(format!(
                "failed to create atlascloud output HTTP client: {e}"
            ))
        })?;

        let response = client
            .get(validated_url.as_str())
            .header(USER_AGENT_HEADER, USER_AGENT)
            .send()
            .map_err(|e| RembgError::Remote(format!("atlascloud output download failed: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            return Err(RembgError::Remote(format!(
                "atlascloud output download failed ({}): {url}",
                status.as_u16()
            )));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_OUTPUT_RESPONSE_BYTES as u64)
        {
            return Err(RembgError::Remote(format!(
                "atlascloud output download failed: response exceeds {MAX_OUTPUT_RESPONSE_BYTES} byte limit"
            )));
        }
        read_limited(response, MAX_OUTPUT_RESPONSE_BYTES)
            .map_err(|e| RembgError::Remote(format!("atlascloud output download failed: {e}")))
    }
}

impl std::fmt::Debug for AtlasCloudSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtlasCloudSession")
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .field("poll_timeout", &self.poll_timeout)
            .field("generate_url", &self.generate_url)
            .field("prediction_url", &self.prediction_url)
            .finish_non_exhaustive()
    }
}

impl Session for AtlasCloudSession {
    fn model_name(&self) -> &'static str {
        "atlascloud"
    }

    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<GrayImage>> {
        let _ = options;
        Ok(vec![self.predict_inner(image)?])
    }

    fn is_local(&self) -> bool {
        false
    }

    fn requires_credentials(&self) -> bool {
        true
    }

    fn has_usage_cost(&self) -> bool {
        true
    }
}

fn resolve_api_key(options: &SessionOptions) -> Result<String> {
    options
        .api_key
        .as_deref()
        .filter(|key| !key.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var(ENV_API_KEY)
                .ok()
                .filter(|key| !key.is_empty())
        })
        .ok_or_else(|| {
            RembgError::MissingApiKey(
                "atlascloud requires an API key. Pass api_key=... to new_session() or set the \
                 ATLASCLOUD_API_KEY environment variable. Keys are created at \
                 https://www.atlascloud.ai"
                    .into(),
            )
        })
}

fn validate_model_id(model: &str) -> Result<()> {
    if model.is_empty() || model.len() > MAX_MODEL_ID_LEN {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud model must be between 1 and {MAX_MODEL_ID_LEN} characters"
        )));
    }
    if !model
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'/'))
    {
        return Err(RembgError::InvalidInput(
            "atlascloud model may only contain ASCII letters, digits, '.', '_', '-', and '/'"
                .into(),
        ));
    }
    if model
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(RembgError::InvalidInput(
            "atlascloud model must not contain empty or relative path segments".into(),
        ));
    }
    Ok(())
}

fn resolve_model(options: &SessionOptions) -> Result<String> {
    let model = options
        .model
        .as_deref()
        .filter(|model| !model.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var(ENV_MODEL)
                .ok()
                .filter(|model| !model.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    validate_model_id(&model)?;
    Ok(model)
}

fn resolve_positive_timeout(value: Option<f64>, name: &str) -> Result<Duration> {
    let seconds = value.unwrap_or(DEFAULT_TIMEOUT);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud {name} must be a finite positive number of seconds"
        )));
    }
    if seconds > MAX_TIMEOUT_SECONDS {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud {name} must be at most {MAX_TIMEOUT_SECONDS} seconds"
        )));
    }
    Duration::try_from_secs_f64(seconds).map_err(|_| {
        RembgError::InvalidInput(format!(
            "atlascloud {name} must be a finite positive number of seconds"
        ))
    })
}

fn resolve_non_negative_duration(seconds: f64, name: &str) -> Result<Duration> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud {name} must be a finite non-negative number of seconds"
        )));
    }
    if seconds > MAX_POLL_TIMEOUT_SECONDS {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud {name} must be at most {MAX_POLL_TIMEOUT_SECONDS} seconds"
        )));
    }
    Duration::try_from_secs_f64(seconds).map_err(|_| {
        RembgError::InvalidInput(format!(
            "atlascloud {name} must be a finite non-negative number of seconds"
        ))
    })
}

fn has_alpha(image: &DynamicImage) -> bool {
    matches!(
        image,
        DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgba8(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageRgba32F(_)
    )
}

fn normalize_for_upload(image: &DynamicImage) -> DynamicImage {
    match image {
        DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_) => image.clone(),
        _ if has_alpha(image) => DynamicImage::ImageRgba8(to_rgba8(image)),
        _ => DynamicImage::ImageRgb8(to_rgb8(image)),
    }
}

fn encode_upload_png(image: &DynamicImage) -> Result<Vec<u8>> {
    let normalized = normalize_for_upload(image);
    let bytes = encode_png(&normalized)?;
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(RembgError::InvalidInput(format!(
            "atlascloud upload exceeds the {} MB limit ({} bytes after PNG encode). \
             Resize or compress the image and try again.",
            MAX_UPLOAD_BYTES / (1024 * 1024),
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn parse_error_detail(raw: &str) -> String {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw)
        && let Some(Value::String(message)) = map.get("message")
        && !message.is_empty()
    {
        return message.clone();
    }
    raw.to_owned()
}
