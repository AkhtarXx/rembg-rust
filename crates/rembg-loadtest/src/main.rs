//! Real HTTP load generator for verifying rembg at scale.
//!
//! Sends real `multipart/form-data` HTTP POST requests to the rembg server's
//! `/api/remove` endpoint, verifies every `200` response carries a PNG payload,
//! and prints a machine-readable JSON report to stdout.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use clap::{ArgAction, Parser};
use reqwest::Client;
use reqwest::header::{CONTENT_TYPE, HeaderValue};
use serde::Serialize;
use tokio::time::Instant;

const DEFAULT_URL: &str = "http://127.0.0.1:7000/api/remove";
const DEFAULT_MODEL: &str = "bria-rmbg";
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// A real, valid 2x2 RGB PNG (solid red, 73 bytes), generated with zlib and
/// embedded so `--generate-image` needs no image decoding crate.
const EMBEDDED_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
    0x73, 0x00, 0x00, 0x00, 0x10, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x44, 0x0c, 0x10, 0x0a, 0x00, 0x1f, 0xee, 0x03, 0xfd, 0x63, 0x5e, 0xbb, 0x5b, 0x00, 0x00, 0x00,
    0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[derive(Debug, Parser)]
#[command(
    name = "rembg-loadtest",
    about = "Real HTTP load generator for verifying rembg at 1,000,000 requests"
)]
struct Cli {
    /// Target endpoint URL.
    #[arg(long, default_value = DEFAULT_URL)]
    url: String,
    /// Number of measured requests to send (warmup excluded).
    #[arg(long, default_value_t = 1_000_000)]
    requests: u64,
    /// Number of concurrent workers (clamped to at least 1).
    #[arg(long, default_value_t = 64)]
    concurrency: usize,
    /// PNG/JPEG image to upload. Defaults to the embedded 2x2 PNG.
    #[arg(long)]
    image: Option<PathBuf>,
    /// Use the embedded 2x2 red PNG instead of --image.
    #[arg(long)]
    generate_image: bool,
    /// Model name sent as the multipart model field.
    #[arg(long, default_value = DEFAULT_MODEL)]
    model: String,
    /// Extra multipart form field as KEY=VALUE (repeatable).
    #[arg(long = "field", value_name = "KEY=VALUE")]
    field: Vec<String>,
    /// Extra query parameter as KEY=VALUE (repeatable; values are sent as-is,
    /// so URL-encode reserved characters such as JSON braces and quotes).
    #[arg(long = "query", value_name = "KEY=VALUE")]
    query: Vec<String>,
    /// Per-request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    timeout_secs: u64,
    /// Print progress to stderr every N completed requests (0 disables).
    #[arg(long, default_value_t = 100_000)]
    progress_every: u64,
    /// Verify that every 200 response starts with the PNG signature (default true).
    #[arg(
        long,
        default_value_t = true,
        action = ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    verify_png: bool,
    /// Disable PNG signature verification.
    #[arg(long)]
    no_verify_png: bool,
    /// Optional path to write the JSON report to.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Warmup requests sent before the measured run (not counted in the report).
    #[arg(long, default_value_t = 100)]
    warmup: u64,
    /// Allow warmup failures without failing the run (warmup is still excluded
    /// from the measured report totals).
    #[arg(long)]
    allow_warmup_errors: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FailureKind {
    InvalidPng,
    Other,
    Status(u16),
    Transport,
}

impl FailureKind {
    fn label(self) -> String {
        match self {
            Self::InvalidPng => "invalid_png".to_owned(),
            Self::Other => "other".to_owned(),
            Self::Status(code) => format!("status_{code}"),
            Self::Transport => "transport".to_owned(),
        }
    }
}

#[derive(Debug, Serialize)]
struct LatencyMs {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
}

#[derive(Debug, Serialize)]
struct Report {
    requested: u64,
    completed: u64,
    successes: u64,
    failures: BTreeMap<String, u64>,
    elapsed_secs: f64,
    requests_per_sec: f64,
    bytes_received: u64,
    latency_ms: LatencyMs,
}

struct RequestSpec {
    url: String,
    content_type: HeaderValue,
    body: Bytes,
}

#[derive(Debug, Clone, Copy)]
struct Outcome {
    latency_micros: u64,
    bytes_received: u64,
    failure: Option<FailureKind>,
}

#[derive(Default)]
struct WorkerStats {
    successes: u64,
    failures: BTreeMap<FailureKind, u64>,
    bytes_received: u64,
    latencies_micros: Vec<u64>,
}

#[derive(Debug, Default)]
struct WarmupStats {
    attempted: u64,
    ok: u64,
    non_200: u64,
    errors: u64,
}

impl WarmupStats {
    fn failures(&self) -> u64 {
        self.non_200.saturating_add(self.errors)
    }
}

struct Shared {
    client: Client,
    spec: RequestSpec,
    total: u64,
    next_index: AtomicU64,
    completed: AtomicU64,
    successes: AtomicU64,
    failures: AtomicU64,
    stop: Arc<AtomicBool>,
    verify_png: bool,
    progress_every: u64,
    run_start: Instant,
    logged_error: AtomicBool,
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::from(2)
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode> {
    let concurrency = cli.concurrency.max(1);
    let verify_png = cli.verify_png && !cli.no_verify_png;
    let spec = build_request_spec(&cli)?;

    let client = Client::builder()
        .pool_max_idle_per_host(concurrency.saturating_add(8))
        .tcp_nodelay(true)
        .http1_only()
        .timeout(Duration::from_secs(cli.timeout_secs.max(1)))
        .build()
        .context("failed to build HTTP client")?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_signal = Arc::clone(&stop);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            stop_signal.store(true, Ordering::SeqCst);
            eprintln!(
                "interrupt received: finishing in-flight requests and writing partial report"
            );
        }
    });

    let warmup_stats = run_warmup(&client, &spec, cli.warmup, &stop).await;
    let warmup_failures = warmup_stats.failures();

    let per_worker_hint = usize::try_from(cli.requests / concurrency as u64)
        .unwrap_or(usize::MAX)
        .min(1_000_000);
    let shared = Arc::new(Shared {
        client,
        spec,
        total: cli.requests,
        next_index: AtomicU64::new(0),
        completed: AtomicU64::new(0),
        successes: AtomicU64::new(0),
        failures: AtomicU64::new(0),
        stop: Arc::clone(&stop),
        verify_png,
        progress_every: cli.progress_every,
        run_start: Instant::now(),
        logged_error: AtomicBool::new(false),
    });

    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let shared = Arc::clone(&shared);
        handles.push(tokio::spawn(async move {
            worker_loop(shared, per_worker_hint).await
        }));
    }

    let mut worker_stats = Vec::with_capacity(concurrency);
    let mut worker_errors = 0u64;
    for handle in handles {
        match handle.await {
            Ok(stats) => worker_stats.push(stats),
            Err(error) => {
                worker_errors += 1;
                eprintln!("worker task failed: {error}");
            }
        }
    }
    let elapsed = shared.run_start.elapsed();
    let elapsed_secs = elapsed.as_secs_f64();

    let completed = shared.completed.load(Ordering::SeqCst);
    let mut successes = 0u64;
    let mut bytes_received = 0u64;
    let mut failure_counts: BTreeMap<FailureKind, u64> = BTreeMap::new();
    let latency_len: usize = worker_stats
        .iter()
        .map(|stats| stats.latencies_micros.len())
        .sum();
    let mut latencies_micros = Vec::with_capacity(latency_len);
    for stats in worker_stats {
        successes = successes.saturating_add(stats.successes);
        bytes_received = bytes_received.saturating_add(stats.bytes_received);
        for (kind, count) in stats.failures {
            *failure_counts.entry(kind).or_insert(0) += count;
        }
        latencies_micros.extend(stats.latencies_micros);
    }

    let failures: BTreeMap<String, u64> = failure_counts
        .into_iter()
        .filter(|&(_, count)| count > 0)
        .map(|(kind, count)| (kind.label(), count))
        .collect();
    let failure_total: u64 = failures.values().copied().sum();
    let requests_per_sec = if elapsed_secs > 0.0 {
        completed as f64 / elapsed_secs
    } else {
        0.0
    };

    let report = Report {
        requested: cli.requests,
        completed,
        successes,
        failures,
        elapsed_secs: round3(elapsed_secs),
        requests_per_sec: round3(requests_per_sec),
        bytes_received,
        latency_ms: latency_report(latencies_micros),
    };

    let json = serde_json::to_string_pretty(&report).context("failed to serialize report")?;
    let mut report_write_failed = false;
    if let Some(path) = &cli.output {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            eprintln!(
                "warning: failed to create report directory {}: {error}",
                parent.display()
            );
            report_write_failed = true;
        }
        if !report_write_failed && let Err(error) = std::fs::write(path, format!("{json}\n")) {
            eprintln!(
                "warning: failed to write report to {}: {error}",
                path.display()
            );
            report_write_failed = true;
        }
    }
    println!("{json}");

    let warmup_failed = warmup_failures > 0 && !cli.allow_warmup_errors;
    let ok = completed == cli.requests
        && successes == cli.requests
        && failure_total == 0
        && worker_errors == 0
        && !warmup_failed
        && !report_write_failed;
    eprintln!(
        "result: completed={completed}/{} successes={successes} failures={failure_total} elapsed={elapsed_secs:.3}s rps={requests_per_sec:.1} bytes={bytes_received}",
        cli.requests
    );
    if ok {
        eprintln!("load test PASSED");
        Ok(ExitCode::SUCCESS)
    } else {
        if completed != cli.requests {
            eprintln!(
                "load test FAILED: completed {} of {} requested requests",
                completed, cli.requests
            );
        }
        if failure_total > 0 {
            eprintln!("load test FAILED: {failure_total} request failures");
        }
        if warmup_failed {
            eprintln!(
                "load test FAILED: {warmup_failures} warmup failures (pass --allow-warmup-errors to ignore warmup failures)"
            );
        }
        if report_write_failed {
            eprintln!("load test FAILED: could not write the report file");
        }
        Ok(ExitCode::from(1))
    }
}

async fn worker_loop(shared: Arc<Shared>, hint: usize) -> WorkerStats {
    let mut stats = WorkerStats {
        latencies_micros: Vec::with_capacity(hint),
        ..WorkerStats::default()
    };

    loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        let index = shared.next_index.fetch_add(1, Ordering::Relaxed);
        if index >= shared.total {
            break;
        }

        let outcome = perform_request(&shared).await;
        let failed = outcome.failure.is_some();
        match outcome.failure {
            None => stats.successes += 1,
            Some(kind) => *stats.failures.entry(kind).or_insert(0) += 1,
        }
        stats.bytes_received = stats.bytes_received.saturating_add(outcome.bytes_received);
        stats.latencies_micros.push(outcome.latency_micros);

        if failed {
            shared.failures.fetch_add(1, Ordering::Relaxed);
        } else {
            shared.successes.fetch_add(1, Ordering::Relaxed);
        }
        let done = shared.completed.fetch_add(1, Ordering::Relaxed) + 1;
        if shared.progress_every > 0 && done.is_multiple_of(shared.progress_every) {
            let elapsed = shared.run_start.elapsed().as_secs_f64();
            let rps = if elapsed > 0.0 {
                done as f64 / elapsed
            } else {
                0.0
            };
            let successes = shared.successes.load(Ordering::Relaxed);
            let failures = shared.failures.load(Ordering::Relaxed);
            let percent = if shared.total > 0 {
                done as f64 / shared.total as f64 * 100.0
            } else {
                100.0
            };
            eprintln!(
                "progress: {done}/{} ({percent:.1}%) completed | {rps:.1} req/s | successes={successes} failures={failures} | elapsed={elapsed:.2}s",
                shared.total
            );
        }
    }

    stats
}

async fn perform_request(shared: &Shared) -> Outcome {
    let start = Instant::now();
    let response = shared
        .client
        .post(&shared.spec.url)
        .header(CONTENT_TYPE, shared.spec.content_type.clone())
        .body(shared.spec.body.clone())
        .send()
        .await;

    let response = match response {
        Ok(response) => response,
        Err(error) => {
            if !shared.logged_error.swap(true, Ordering::Relaxed) {
                eprintln!("warning: first request transport error: {error}");
            }
            return Outcome {
                latency_micros: elapsed_micros(start.elapsed()),
                bytes_received: 0,
                failure: Some(FailureKind::Transport),
            };
        }
    };

    let status = response.status().as_u16();
    let body = match response.bytes().await {
        Ok(body) => body,
        Err(error) => {
            if !shared.logged_error.swap(true, Ordering::Relaxed) {
                eprintln!("warning: first response body read error: {error}");
            }
            return Outcome {
                latency_micros: elapsed_micros(start.elapsed()),
                bytes_received: 0,
                failure: Some(FailureKind::Other),
            };
        }
    };
    let latency_micros = elapsed_micros(start.elapsed());
    let bytes_received = body.len() as u64;
    let failure = if status != 200 {
        Some(FailureKind::Status(status))
    } else if shared.verify_png && !is_valid_png(&body) {
        Some(FailureKind::InvalidPng)
    } else {
        None
    };

    Outcome {
        latency_micros,
        bytes_received,
        failure,
    }
}

async fn run_warmup(
    client: &Client,
    spec: &RequestSpec,
    warmup: u64,
    stop: &AtomicBool,
) -> WarmupStats {
    if warmup == 0 {
        return WarmupStats::default();
    }
    let start = Instant::now();
    let mut stats = WarmupStats::default();

    for _ in 0..warmup {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        stats.attempted += 1;
        let result = client
            .post(&spec.url)
            .header(CONTENT_TYPE, spec.content_type.clone())
            .body(spec.body.clone())
            .send()
            .await;
        match result {
            Ok(response) => {
                let status = response.status().as_u16();
                match response.bytes().await {
                    Ok(_) => {
                        if status == 200 {
                            stats.ok += 1;
                        } else {
                            stats.non_200 += 1;
                        }
                    }
                    Err(error) => {
                        stats.errors += 1;
                        if stats.errors <= 3 {
                            eprintln!("warmup: response read error: {error}");
                        }
                        if stats.errors >= 3 {
                            eprintln!(
                                "warmup: stopping early after {} transport errors",
                                stats.errors
                            );
                            break;
                        }
                    }
                }
            }
            Err(error) => {
                stats.errors += 1;
                if stats.errors <= 3 {
                    eprintln!("warmup: request error: {error}");
                }
                if stats.errors >= 3 {
                    eprintln!(
                        "warmup: stopping early after {} transport errors",
                        stats.errors
                    );
                    break;
                }
            }
        }
    }

    eprintln!(
        "warmup: {} ok, {} non-200, {} transport errors ({}/{} attempted) in {:.3}s",
        stats.ok,
        stats.non_200,
        stats.errors,
        stats.attempted,
        warmup,
        start.elapsed().as_secs_f64()
    );
    stats
}

fn build_request_spec(cli: &Cli) -> Result<RequestSpec> {
    let url = build_target_url(&cli.url, &cli.query)?;
    validate_fields(&cli.field)?;
    validate_value(&cli.model, "--model")?;
    for pair in &cli.field {
        if let Some((_, value)) = pair.split_once('=') {
            validate_value(value, "--field value")?;
        }
    }

    let (image_bytes, source_name) = load_image(cli)?;
    let (file_content_type, extension) = detect_content_type(&image_bytes, source_name.as_deref());
    let filename = format!("input.{extension}");

    let boundary = make_boundary();
    let body = build_multipart(
        &boundary,
        &cli.model,
        &cli.field,
        &image_bytes,
        file_content_type,
        &filename,
    );
    let content_type = HeaderValue::from_str(&format!("multipart/form-data; boundary={boundary}"))
        .context("failed to build multipart Content-Type header")?;

    Ok(RequestSpec {
        url,
        content_type,
        body: Bytes::from(body),
    })
}

fn build_target_url(base: &str, queries: &[String]) -> Result<String> {
    let parsed = reqwest::Url::parse(base).with_context(|| format!("invalid --url '{base}'"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!("--url must use http or https, got '{}'", parsed.scheme());
    }
    if parsed.host_str().is_none() {
        bail!("--url must include a host");
    }
    for pair in queries {
        let Some((key, _)) = pair.split_once('=') else {
            bail!("--query expects KEY=VALUE, got '{pair}'");
        };
        if key.is_empty() {
            bail!("--query key must not be empty: '{pair}'");
        }
        if pair.contains('#') {
            bail!("--query must not contain '#': '{pair}'");
        }
    }
    if queries.is_empty() {
        return Ok(base.to_owned());
    }
    let mut url = base.to_owned();
    let separator = if url.contains('?') {
        if url.ends_with('?') || url.ends_with('&') {
            ""
        } else {
            "&"
        }
    } else {
        "?"
    };
    url.push_str(separator);
    url.push_str(&queries.join("&"));
    Ok(url)
}

fn validate_fields(fields: &[String]) -> Result<()> {
    for pair in fields {
        let Some((key, _)) = pair.split_once('=') else {
            bail!("--field expects KEY=VALUE, got '{pair}'");
        };
        if key.is_empty() {
            bail!("--field key must not be empty: '{pair}'");
        }
        if key.contains('"') || key.contains('\r') || key.contains('\n') {
            bail!("--field key contains an invalid character: '{key}'");
        }
    }
    Ok(())
}

fn validate_value(value: &str, flag: &str) -> Result<()> {
    if value.contains('\r') || value.contains('\n') {
        bail!("{flag} must not contain CR or LF characters");
    }
    Ok(())
}

fn load_image(cli: &Cli) -> Result<(Vec<u8>, Option<String>)> {
    if !cli.generate_image
        && let Some(path) = &cli.image
    {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read image {}", path.display()))?;
        if bytes.is_empty() {
            bail!("image {} is empty", path.display());
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("input")
            .to_owned();
        return Ok((bytes, Some(name)));
    }
    Ok((EMBEDDED_PNG.to_vec(), None))
}

fn detect_content_type(bytes: &[u8], source_name: Option<&str>) -> (&'static str, &'static str) {
    if bytes.starts_with(PNG_SIGNATURE) {
        return ("image/png", "png");
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return ("image/jpeg", "jpg");
    }
    let extension = source_name
        .and_then(|name| name.rsplit_once('.'))
        .map(|(_, ext)| ext.to_ascii_lowercase());
    match extension.as_deref() {
        Some("png") => ("image/png", "png"),
        Some("jpg" | "jpeg") => ("image/jpeg", "jpg"),
        _ => ("application/octet-stream", "bin"),
    }
}

fn make_boundary() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    format!("----rembg-loadtest-{}-{nanos}", std::process::id())
}

fn build_multipart(
    boundary: &str,
    model: &str,
    fields: &[String],
    image: &[u8],
    file_content_type: &str,
    filename: &str,
) -> Vec<u8> {
    let mut body = Vec::with_capacity(image.len() + 512 + fields.len() * 64);
    push_text_field(&mut body, boundary, "model", model);
    for pair in fields {
        if let Some((key, value)) = pair.split_once('=') {
            push_text_field(&mut body, boundary, key, value);
        }
    }
    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(
        format!(
            "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {file_content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(image);
    body.extend_from_slice(b"\r\n--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");
    body
}

fn push_text_field(out: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    out.extend_from_slice(b"--");
    out.extend_from_slice(boundary.as_bytes());
    out.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(b"\"\r\n\r\n");
    out.extend_from_slice(value.as_bytes());
    out.extend_from_slice(b"\r\n");
}

fn is_valid_png(body: &[u8]) -> bool {
    body.len() > PNG_SIGNATURE.len() && body.starts_with(PNG_SIGNATURE)
}

fn elapsed_micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn latency_report(mut micros: Vec<u64>) -> LatencyMs {
    if micros.is_empty() {
        return LatencyMs {
            mean: 0.0,
            p50: 0.0,
            p95: 0.0,
            p99: 0.0,
            max: 0.0,
        };
    }
    micros.sort_unstable();
    let count = micros.len();
    let sum: u128 = micros.iter().map(|&value| u128::from(value)).sum();
    let mean_ms = sum as f64 / count as f64 / 1000.0;
    let percentile = |percent: f64| -> f64 {
        let rank = ((percent / 100.0) * count as f64).ceil() as usize;
        let index = rank.saturating_sub(1).min(count - 1);
        micros[index] as f64 / 1000.0
    };
    LatencyMs {
        mean: round3(mean_ms),
        p50: round3(percentile(50.0)),
        p95: round3(percentile(95.0)),
        p99: round3(percentile(99.0)),
        max: round3(micros[count - 1] as f64 / 1000.0),
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}
