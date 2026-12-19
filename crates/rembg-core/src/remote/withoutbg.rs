//! withoutBG cloud API session.

use std::io::Read;
use std::time::Duration;

use image::{DynamicImage, GrayImage};
use reqwest::blocking::{Client, Response};
use reqwest::header::{CONTENT_LENGTH, CONTENT_TYPE, USER_AGENT as USER_AGENT_HEADER};
use serde_json::Value;
use uuid::Uuid;

use crate::error::{RembgError, Result};
use crate::image_ops::{
    encode_png, load_image_no_orientation, resize_mask_lanczos, to_luma8_pillow, to_rgb8, to_rgba8,
};
use crate::session::{PredictOptions, Session, SessionOptions};

pub const API_URL: &str = "https://api.withoutbg.com/v1.0/alpha-channel";
pub const DEFAULT_TIMEOUT: f64 = 60.0;
pub const MAX_TIMEOUT_SECONDS: f64 = 300.0;
pub const MAX_UPLOAD_BYTES: usize = 20 * 1024 * 1024;
pub const USER_AGENT: &str = concat!("rembg/", env!("CARGO_PKG_VERSION"));

const ENV_API_KEY: &str = "WITHOUTBG_API_KEY";
const MAX_ERROR_BODY_BYTES: usize = 4096;
const MAX_MASK_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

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

pub struct WithoutBgSession {
    api_key: String,
    api_url: String,
    timeout: Duration,
    client: Client,
}

impl WithoutBgSession {
    pub fn new(options: &SessionOptions) -> Result<Self> {
        let api_key = resolve_api_key(options)?;
        let timeout = resolve_timeout(options)?;
        let client = Client::builder()
            .timeout(timeout)
            // Never follow redirects: the X-API-Key header must not be
            // forwarded to another host.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| {
                RembgError::Remote(format!("failed to create withoutbg HTTP client: {e}"))
            })?;

        Ok(Self {
            api_key,
            api_url: API_URL.to_owned(),
            timeout,
            client,
        })
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    pub fn api_url(&self) -> &str {
        &self.api_url
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Override the endpoint, primarily for tests and self-hosted proxies.
    pub fn with_api_url(mut self, url: &str) -> Self {
        self.api_url = url.to_owned();
        self
    }

    fn predict_inner(&self, image: &DynamicImage) -> Result<GrayImage> {
        let image_bytes = encode_upload_png(image)?;

        let boundary = format!("----rembg{}", Uuid::new_v4().simple());
        let mut body = Vec::with_capacity(image_bytes.len() + 256);
        body.extend_from_slice(
            format!(
                "--{boundary}\r\n\
                 Content-Disposition: form-data; name=\"file\"; filename=\"image.png\"\r\n\
                 Content-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&image_bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let response = self
            .client
            .post(&self.api_url)
            .header("X-API-Key", self.api_key.as_str())
            .header(USER_AGENT_HEADER, USER_AGENT)
            .header(
                CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .header(CONTENT_LENGTH, body.len().to_string())
            .body(body)
            .send()
            .map_err(|e| RembgError::Remote(format!("withoutbg API request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let raw = read_limited(response, MAX_ERROR_BODY_BYTES).unwrap_or_default();
            let raw = String::from_utf8_lossy(&raw);
            let detail = parse_error_detail(&raw);
            return Err(RembgError::Remote(format!(
                "withoutbg API error ({}): {detail}",
                status.as_u16()
            )));
        }

        let mask_bytes = read_limited(response, MAX_MASK_RESPONSE_BYTES)
            .map_err(|e| RembgError::Remote(format!("withoutbg API request failed: {e}")))?;
        let mask_image = load_image_no_orientation(&mask_bytes)?;
        let mask = to_luma8_pillow(&mask_image);
        Ok(resize_mask_lanczos(&mask, image.width(), image.height()))
    }
}

impl std::fmt::Debug for WithoutBgSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WithoutBgSession")
            .field("api_url", &self.api_url)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl Session for WithoutBgSession {
    fn model_name(&self) -> &'static str {
        "withoutbg"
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
                "withoutbg requires an API key. Pass api_key=... to new_session() or set the \
                 WITHOUTBG_API_KEY environment variable. Get 50 free credits at \
                 https://withoutbg.com/signup?ref=rembg"
                    .into(),
            )
        })
}

fn resolve_timeout(options: &SessionOptions) -> Result<Duration> {
    let seconds = options.timeout.unwrap_or(DEFAULT_TIMEOUT);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(RembgError::InvalidInput(
            "withoutbg timeout must be a finite positive number of seconds".into(),
        ));
    }
    if seconds > MAX_TIMEOUT_SECONDS {
        return Err(RembgError::InvalidInput(format!(
            "withoutbg timeout must be at most {MAX_TIMEOUT_SECONDS} seconds"
        )));
    }
    Duration::try_from_secs_f64(seconds).map_err(|_| {
        RembgError::InvalidInput(
            "withoutbg timeout must be a finite positive number of seconds".into(),
        )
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
            "withoutbg upload exceeds the {} MB limit ({} bytes after PNG encode). \
             Resize or compress the image and try again.",
            MAX_UPLOAD_BYTES / (1024 * 1024),
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn parse_error_detail(raw: &str) -> String {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw)
        && let Some(Value::String(detail)) = map.get("detail")
    {
        return detail.clone();
    }
    raw.to_owned()
}
