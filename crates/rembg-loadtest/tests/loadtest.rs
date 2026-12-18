//! Integration tests for the load generator against a real local HTTP/1.1
//! keep-alive server (no mocks of reqwest or of the HTTP transport).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

/// Same real 2x2 red PNG embedded in the load generator.
const VALID_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
    0x73, 0x00, 0x00, 0x00, 0x10, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x44, 0x0c, 0x10, 0x0a, 0x00, 0x1f, 0xee, 0x03, 0xfd, 0x63, 0x5e, 0xbb, 0x5b, 0x00, 0x00, 0x00,
    0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

const BIN: &str = env!("CARGO_BIN_EXE_rembg-loadtest");

struct TestRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl TestRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

struct TestResponse {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
}

impl TestResponse {
    fn ok_png() -> Self {
        Self {
            status: 200,
            content_type: "image/png",
            body: VALID_PNG.to_vec(),
        }
    }

    fn status(status: u16) -> Self {
        Self {
            status,
            content_type: "text/plain",
            body: format!("status {status}").into_bytes(),
        }
    }
}

struct TestServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    connections: Arc<AtomicUsize>,
    accept_thread: Option<JoinHandle<()>>,
    conn_threads: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl TestServer {
    fn start<F>(handler: F) -> Result<Self>
    where
        F: Fn(&TestRequest) -> TestResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let connections = Arc::new(AtomicUsize::new(0));
        let conn_threads: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<dyn Fn(&TestRequest) -> TestResponse + Send + Sync> = Arc::new(handler);
        let stop_accept = Arc::clone(&stop);
        let connections_accept = Arc::clone(&connections);
        let threads_accept = Arc::clone(&conn_threads);

        let accept_thread = thread::spawn(move || {
            while !stop_accept.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        connections_accept.fetch_add(1, Ordering::SeqCst);
                        let handler = Arc::clone(&handler);
                        let handle = thread::spawn(move || {
                            let _ = handle_connection(stream, handler.as_ref());
                        });
                        if let Ok(mut threads) = threads_accept.lock() {
                            threads.push(handle);
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            connections,
            accept_thread: Some(accept_thread),
            conn_threads,
        })
    }

    fn url(&self) -> String {
        format!("http://{}/api/remove", self.addr)
    }

    fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        if let Ok(mut threads) = self.conn_threads.lock() {
            for handle in threads.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

fn handle_connection(
    stream: TcpStream,
    handler: &(dyn Fn(&TestRequest) -> TestResponse + Send + Sync),
) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let reader_stream = stream.try_clone()?;
    let mut reader = BufReader::new(reader_stream);
    let mut writer = stream;

    loop {
        let mut request_line = String::new();
        match reader.read_line(&mut request_line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if request_line == "\r\n" || request_line == "\n" {
            continue;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let target = parts.next().unwrap_or("").to_owned();

        let mut headers = Vec::new();
        let mut content_length = 0usize;
        let mut close = false;
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => return Ok(()),
                Ok(_) => {}
            }
            if line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                let name = name.trim().to_owned();
                let value = value.trim().to_owned();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().unwrap_or(0);
                }
                if name.eq_ignore_ascii_case("connection") && value.eq_ignore_ascii_case("close") {
                    close = true;
                }
                headers.push((name, value));
            }
        }

        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }

        let request = TestRequest {
            method,
            target,
            headers,
            body,
        };
        let response = handler(&request);
        let reason = match response.status {
            200 => "OK",
            400 => "Bad Request",
            500 => "Internal Server Error",
            _ => "Status",
        };
        let connection = if close { "close" } else { "keep-alive" };
        let head = format!(
            "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {connection}\r\n\r\n",
            response.status,
            response.content_type,
            response.body.len()
        );
        writer.write_all(head.as_bytes())?;
        writer.write_all(&response.body)?;
        writer.flush()?;
        if close {
            break;
        }
    }
    Ok(())
}

fn boundary_from_content_type(content_type: &str) -> Option<&str> {
    content_type.split(';').find_map(|part| {
        let part = part.trim();
        part.strip_prefix("boundary=")
            .map(|boundary| boundary.trim_matches('"'))
    })
}

fn multipart_body(req: &TestRequest) -> Option<String> {
    let content_type = req.header("content-type")?;
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return None;
    }
    let boundary = boundary_from_content_type(content_type)?;
    let start = format!("--{boundary}\r\n");
    let end = format!("--{boundary}--\r\n");
    if !req.body.starts_with(start.as_bytes()) || !req.body.ends_with(end.as_bytes()) {
        return None;
    }
    Some(String::from_utf8_lossy(&req.body).into_owned())
}

fn has_text_field(body: &str, name: &str, value: &str) -> bool {
    body.contains(&format!(
        "Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
    ))
}

fn validate_standard_request(req: &TestRequest, model: &str) -> bool {
    if req.method != "POST" || !req.target.starts_with("/api/remove") {
        return false;
    }
    let Some(body) = multipart_body(req) else {
        return false;
    };
    has_text_field(&body, "model", model)
        && body.contains("Content-Disposition: form-data; name=\"file\"; filename=\"")
        && req
            .body
            .windows(VALID_PNG.len())
            .any(|window| window == VALID_PNG)
}

fn run_loadtest(args: &[&str]) -> Result<Output> {
    Command::new(BIN)
        .args(args)
        .output()
        .with_context(|| format!("failed to run {BIN}"))
}

fn parse_report(output: &Output) -> Result<Value> {
    serde_json::from_slice(&output.stdout).with_context(|| {
        format!(
            "stdout was not valid JSON: {:?}; stderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn assert_latency_fields(report: &Value) {
    for key in ["mean", "p50", "p95", "p99", "max"] {
        assert!(
            report["latency_ms"][key].is_number(),
            "latency_ms.{key} should be a number, got {:?}",
            report["latency_ms"][key]
        );
    }
}

#[test]
fn successful_load_test_reports_all_successes() -> Result<()> {
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_handler = Arc::clone(&seen);
    let server = TestServer::start(move |req| {
        seen_handler.fetch_add(1, Ordering::SeqCst);
        if validate_standard_request(req, "bria-rmbg") {
            TestResponse::ok_png()
        } else {
            TestResponse::status(400)
        }
    })?;
    let url = server.url();

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "200",
        "--concurrency",
        "8",
        "--generate-image",
        "--warmup",
        "5",
        "--progress-every",
        "100",
    ])?;

    ensure!(
        output.status.success(),
        "loadtest exited with {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_report(&output)?;
    assert_eq!(report["requested"], 200);
    assert_eq!(report["completed"], 200);
    assert_eq!(report["successes"], 200);
    assert_eq!(report["failures"], json!({}));
    assert!(
        report["requests_per_sec"].as_f64().unwrap_or(0.0) > 0.0,
        "requests_per_sec should be positive: {report}"
    );
    assert!(
        report["elapsed_secs"].as_f64().unwrap_or(0.0) > 0.0,
        "elapsed_secs should be positive: {report}"
    );
    assert!(
        report["bytes_received"].as_u64().unwrap_or(0) >= 200 * VALID_PNG.len() as u64,
        "bytes_received too small: {report}"
    );
    assert_latency_fields(&report);

    // Warmup (5) + measured (200) all reached the server and passed validation.
    assert_eq!(seen.load(Ordering::SeqCst), 205);
    // Keep-alive should reuse connections rather than opening one per request.
    assert!(
        server.connections() > 0 && server.connections() < 205,
        "expected connection reuse, saw {} connections for 205 requests",
        server.connections()
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("progress: 100/200"),
        "expected progress output on stderr, got: {stderr}"
    );
    Ok(())
}

#[test]
fn server_500_failures_are_reported_and_exit_nonzero() -> Result<()> {
    let server = TestServer::start(|_req| TestResponse::status(500))?;
    let url = server.url();

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "200",
        "--concurrency",
        "8",
        "--generate-image",
        "--warmup",
        "5",
        "--progress-every",
        "100",
    ])?;

    assert!(!output.status.success(), "expected non-zero exit for 500s");
    assert_eq!(output.status.code(), Some(1));
    let report = parse_report(&output)?;
    assert_eq!(report["requested"], 200);
    assert_eq!(report["completed"], 200);
    assert_eq!(report["successes"], 0);
    assert_eq!(report["failures"]["status_500"], 200);
    assert_eq!(
        report["failures"]
            .as_object()
            .map_or(0, serde_json::Map::len),
        1,
        "only status_500 should be recorded: {report}"
    );
    assert!(report["requests_per_sec"].as_f64().unwrap_or(0.0) > 0.0);
    assert_latency_fields(&report);
    Ok(())
}

#[test]
fn invalid_png_responses_fail_unless_verification_is_disabled() -> Result<()> {
    let server = TestServer::start(|_req| TestResponse {
        status: 200,
        content_type: "image/png",
        body: b"not a png".to_vec(),
    })?;
    let url = server.url();

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "50",
        "--concurrency",
        "4",
        "--generate-image",
        "--warmup",
        "0",
        "--progress-every",
        "25",
    ])?;
    assert!(
        !output.status.success(),
        "invalid PNG bodies must fail verification"
    );
    assert_eq!(output.status.code(), Some(1));
    let report = parse_report(&output)?;
    assert_eq!(report["completed"], 50);
    assert_eq!(report["successes"], 0);
    assert_eq!(report["failures"]["invalid_png"], 50);

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "50",
        "--concurrency",
        "4",
        "--generate-image",
        "--warmup",
        "0",
        "--progress-every",
        "25",
        "--no-verify-png",
    ])?;
    ensure!(
        output.status.success(),
        "--no-verify-png should accept non-PNG 200 bodies; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_report(&output)?;
    assert_eq!(report["completed"], 50);
    assert_eq!(report["successes"], 50);
    assert_eq!(report["failures"], json!({}));
    Ok(())
}

#[test]
fn custom_fields_query_image_and_report_file_are_sent() -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rembg-loadtest-test-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
    let image_path: PathBuf = dir.join("fixture.png");
    std::fs::write(&image_path, VALID_PNG)?;
    let report_path: PathBuf = dir.join("report.json");
    let seen = Arc::new(AtomicUsize::new(0));
    let seen_handler = Arc::clone(&seen);
    let server = TestServer::start(move |req| {
        seen_handler.fetch_add(1, Ordering::SeqCst);
        if req.method != "POST" {
            return TestResponse::status(400);
        }
        if !req
            .target
            .contains("extras=%7B%22model_path%22%3A%22tiny.onnx%22%7D")
            || !req.target.contains("bgc=255,0,0")
        {
            return TestResponse::status(400);
        }
        let Some(body) = multipart_body(req) else {
            return TestResponse::status(400);
        };
        let file_ok = body
            .contains("Content-Disposition: form-data; name=\"file\"; filename=\"input.png\"")
            && body.contains("Content-Type: image/png")
            && req
                .body
                .windows(VALID_PNG.len())
                .any(|window| window == VALID_PNG);
        if has_text_field(&body, "model", "test-model")
            && has_text_field(&body, "om", "true")
            && file_ok
        {
            TestResponse::ok_png()
        } else {
            TestResponse::status(400)
        }
    })?;
    let url = server.url();
    let image_arg = image_path.to_string_lossy().into_owned();
    let report_arg = report_path.to_string_lossy().into_owned();

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "20",
        "--concurrency",
        "4",
        "--warmup",
        "2",
        "--progress-every",
        "10",
        "--model",
        "test-model",
        "--field",
        "om=true",
        "--query",
        "extras=%7B%22model_path%22%3A%22tiny.onnx%22%7D",
        "--query",
        "bgc=255,0,0",
        "--image",
        &image_arg,
        "--output",
        &report_arg,
    ])?;

    ensure!(
        output.status.success(),
        "loadtest exited with {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_report(&output)?;
    assert_eq!(report["completed"], 20);
    assert_eq!(report["successes"], 20);
    assert_eq!(report["failures"], json!({}));
    assert_eq!(seen.load(Ordering::SeqCst), 22);
    let report_bytes = std::fs::read(&report_path).context("report file missing")?;
    let report_file: Value = serde_json::from_slice(&report_bytes)?;
    assert_eq!(report_file, report);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn warmup_failures_fail_the_run_unless_allowed() -> Result<()> {
    fn start_flaky_server() -> Result<TestServer> {
        let seen = Arc::new(AtomicUsize::new(0));
        TestServer::start(move |_req| {
            if seen.fetch_add(1, Ordering::SeqCst) < 3 {
                TestResponse::status(500)
            } else {
                TestResponse::ok_png()
            }
        })
    }

    let server = start_flaky_server()?;
    let url = server.url();
    let args = [
        "--url",
        &url,
        "--requests",
        "20",
        "--concurrency",
        "4",
        "--generate-image",
        "--warmup",
        "3",
        "--progress-every",
        "0",
    ];
    let output = run_loadtest(&args)?;
    assert_eq!(
        output.status.code(),
        Some(1),
        "warmup failures should fail by default; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("warmup failures"),
        "expected warmup failure message, got: {stderr}"
    );
    let report = parse_report(&output)?;
    assert_eq!(report["requested"], 20);
    assert_eq!(report["completed"], 20);
    assert_eq!(report["successes"], 20);
    assert_eq!(report["failures"], json!({}));

    let server = start_flaky_server()?;
    let url = server.url();
    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "20",
        "--concurrency",
        "4",
        "--generate-image",
        "--warmup",
        "3",
        "--progress-every",
        "0",
        "--allow-warmup-errors",
    ])?;
    ensure!(
        output.status.success(),
        "--allow-warmup-errors should accept warmup failures; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_report(&output)?;
    assert_eq!(report["requested"], 20);
    assert_eq!(report["completed"], 20);
    assert_eq!(report["successes"], 20);
    assert_eq!(report["failures"], json!({}));
    Ok(())
}

#[test]
fn default_embedded_png_is_used_when_no_image_or_flag_is_given() -> Result<()> {
    let server = TestServer::start(|req| {
        let filename_ok = multipart_body(req).is_some_and(|body| {
            body.contains("Content-Disposition: form-data; name=\"file\"; filename=\"input.png\"")
        });
        if filename_ok && validate_standard_request(req, "bria-rmbg") {
            TestResponse::ok_png()
        } else {
            TestResponse::status(400)
        }
    })?;
    let url = server.url();

    let output = run_loadtest(&[
        "--url",
        &url,
        "--requests",
        "10",
        "--concurrency",
        "2",
        "--warmup",
        "0",
        "--progress-every",
        "0",
    ])?;

    ensure!(
        output.status.success(),
        "loadtest exited with {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let report = parse_report(&output)?;
    assert_eq!(report["completed"], 10);
    assert_eq!(report["successes"], 10);
    assert_eq!(report["failures"], json!({}));
    Ok(())
}
