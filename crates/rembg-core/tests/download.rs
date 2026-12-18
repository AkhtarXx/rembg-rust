#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use md5::{Digest, Md5};
use rembg_core::RembgError;
use rembg_core::download::{
    HashAlgorithm, MAX_DOWNLOAD_BYTES, MAX_REDIRECTS, file_hash, parse_hash, retrieve,
    retrieve_with_limit, ssl_ca_bundle_path,
};
use sha2::Sha256;

const PAYLOAD_REPEAT: usize = 1000;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn payload() -> Vec<u8> {
    b"model weights ".repeat(PAYLOAD_REPEAT)
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

fn md5_hex(data: &[u8]) -> String {
    let mut hasher = Md5::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

fn leftovers(path: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(path)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.ends_with(".part"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[derive(Clone)]
struct Route {
    status: u16,
    body: Vec<u8>,
    content_length: Option<usize>,
    location: Option<String>,
    omit_content_length: bool,
}

struct TestServer {
    addr: SocketAddr,
    routes: Arc<Mutex<HashMap<String, Route>>>,
    hits: Arc<Mutex<Vec<String>>>,
    shutdown: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl TestServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local test server");
        listener
            .set_nonblocking(true)
            .expect("set listener nonblocking");
        let addr = listener.local_addr().expect("listener local addr");

        let routes = Arc::new(Mutex::new(HashMap::new()));
        let hits = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let thread_routes = Arc::clone(&routes);
        let thread_hits = Arc::clone(&hits);
        let thread_shutdown = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !thread_shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let routes = Arc::clone(&thread_routes);
                        let hits = Arc::clone(&thread_hits);
                        thread::spawn(move || handle_connection(stream, &routes, &hits));
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            routes,
            hits,
            shutdown,
            thread: Some(handle),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    fn insert_route(&self, path: &str, route: Route) {
        self.routes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_string(), route);
    }

    fn route(&self, path: &str, status: u16, body: &[u8], content_length: Option<usize>) {
        self.insert_route(
            path,
            Route {
                status,
                body: body.to_vec(),
                content_length,
                location: None,
                omit_content_length: false,
            },
        );
    }

    fn redirect(&self, path: &str, location: &str) {
        self.insert_route(
            path,
            Route {
                status: 302,
                body: Vec::new(),
                content_length: Some(0),
                location: Some(location.to_string()),
                omit_content_length: false,
            },
        );
    }

    fn route_without_content_length(&self, path: &str, body: &[u8]) {
        self.insert_route(
            path,
            Route {
                status: 200,
                body: body.to_vec(),
                content_length: None,
                location: None,
                omit_content_length: true,
            },
        );
    }

    fn hits(&self) -> Vec<String> {
        self.hits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    routes: &Mutex<HashMap<String, Route>>,
    hits: &Mutex<Vec<String>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut request = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => {
                request.extend_from_slice(&buf[..read]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
                if request.len() > 64 * 1024 {
                    break;
                }
            }
            Err(_) => return,
        }
    }

    let request_text = String::from_utf8_lossy(&request);
    let Some(first_line) = request_text.lines().next() else {
        return;
    };
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    if method != "GET" {
        let response =
            "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
        return;
    }

    hits.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(path.to_string());

    let route = routes
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(path)
        .cloned()
        .unwrap_or_else(|| Route {
            status: 404,
            body: b"missing".to_vec(),
            content_length: None,
            location: None,
            omit_content_length: false,
        });

    let reason = match route.status {
        200 => "OK",
        302 => "Found",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Status",
    };
    let mut header = format!("HTTP/1.1 {} {reason}\r\n", route.status);
    if let Some(location) = &route.location {
        header.push_str(&format!("Location: {location}\r\n"));
    }
    if !route.omit_content_length {
        let length = route.content_length.unwrap_or(route.body.len());
        header.push_str(&format!("Content-Length: {length}\r\n"));
    }
    header.push_str("Connection: close\r\n\r\n");
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&route.body);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}

#[test]
fn downloads_and_checks_hash() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data, None);

    let cases = [
        format!("sha256:{}", sha256_hex(&data)),
        sha256_hex(&data),
        format!("md5:{}", md5_hex(&data)),
        format!("SHA256:{}", sha256_hex(&data).to_uppercase()),
    ];

    for (index, known_hash) in cases.iter().enumerate() {
        let temp = tempfile::tempdir().expect("create temp dir");
        let dir = temp.path().join(format!("d{index}"));

        let target = retrieve(
            &server.url("/m.onnx"),
            Some(known_hash),
            "m.onnx",
            &dir,
            false,
        )
        .expect("download should succeed");

        assert_eq!(target, dir.join("m.onnx"));
        assert_eq!(std::fs::read(&target).expect("read target"), data);
        assert!(leftovers(&dir).is_empty(), "no .part files should remain");
    }
}

#[test]
fn downloads_without_hash() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data, None);
    let temp = tempfile::tempdir().expect("create temp dir");

    let target = retrieve(&server.url("/m.onnx"), None, "m.onnx", temp.path(), true)
        .expect("download without hash should succeed");

    assert_eq!(target, temp.path().join("m.onnx"));
    assert_eq!(std::fs::read(&target).expect("read target"), data);
    assert_eq!(server.hits(), vec!["/m.onnx".to_string()]);
}

#[test]
fn existing_file_with_matching_hash_is_not_fetched() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    let temp = tempfile::tempdir().expect("create temp dir");
    std::fs::write(temp.path().join("m.onnx"), &data).expect("write existing file");

    let target = retrieve(
        &server.url("/m.onnx"),
        Some(&format!("sha256:{}", sha256_hex(&data))),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect("existing matching file should be accepted");

    assert_eq!(target, temp.path().join("m.onnx"));
    assert!(
        server.hits().is_empty(),
        "matching file must not be fetched"
    );
}

#[test]
fn existing_file_is_kept_when_no_hash_is_given() {
    let _guard = env_lock();
    let server = TestServer::start();
    let temp = tempfile::tempdir().expect("create temp dir");
    std::fs::write(temp.path().join("m.onnx"), b"whatever is there").expect("write existing file");

    let target = retrieve(&server.url("/m.onnx"), None, "m.onnx", temp.path(), false)
        .expect("existing file should be kept");

    assert_eq!(target, temp.path().join("m.onnx"));
    assert!(server.hits().is_empty());
    assert_eq!(
        std::fs::read(&target).expect("read target"),
        b"whatever is there"
    );
}

#[test]
fn corrupted_file_is_downloaded_again() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data, None);
    let temp = tempfile::tempdir().expect("create temp dir");
    std::fs::write(temp.path().join("m.onnx"), b"corrupted").expect("write corrupt file");

    let target = retrieve(
        &server.url("/m.onnx"),
        Some(&format!("sha256:{}", sha256_hex(&data))),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect("corrupted file should be redownloaded");

    assert_eq!(server.hits(), vec!["/m.onnx".to_string()]);
    assert_eq!(std::fs::read(&target).expect("read target"), data);
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn hash_mismatch_leaves_no_file() {
    let _guard = env_lock();
    let data = payload();
    let tampered = b"tampered";
    let expected = sha256_hex(&data);
    let got = sha256_hex(tampered);
    let server = TestServer::start();
    server.route("/m.onnx", 200, tampered, None);
    let temp = tempfile::tempdir().expect("create temp dir");

    let err = retrieve(
        &server.url("/m.onnx"),
        Some(&format!("sha256:{expected}")),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect_err("hash mismatch should fail");

    match err {
        RembgError::HashMismatch(message) => {
            assert!(
                message.contains("does not match the known hash"),
                "unexpected message: {message}"
            );
            assert!(message.contains(&expected), "unexpected message: {message}");
            assert!(message.contains(&got), "unexpected message: {message}");
        }
        other => panic!("expected HashMismatch, got {other:?}"),
    }

    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn hash_mismatch_keeps_the_previous_file() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, b"tampered", None);
    let temp = tempfile::tempdir().expect("create temp dir");
    std::fs::write(temp.path().join("m.onnx"), b"old").expect("write previous file");

    let err = retrieve(
        &server.url("/m.onnx"),
        Some(&format!("sha256:{}", sha256_hex(&data))),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect_err("hash mismatch should fail");

    assert!(matches!(err, RembgError::HashMismatch(_)));
    assert_eq!(
        std::fs::read(temp.path().join("m.onnx")).expect("read previous file"),
        b"old"
    );
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn truncated_download_is_rejected() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data[..100], Some(data.len()));
    let temp = tempfile::tempdir().expect("create temp dir");

    let err = retrieve(&server.url("/m.onnx"), None, "m.onnx", temp.path(), false)
        .expect_err("truncated download should fail");

    match err {
        RembgError::Download(message) => {
            assert!(
                message.contains("ended early"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected Download error, got {other:?}"),
    }

    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn http_error_leaves_no_file() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    let temp = tempfile::tempdir().expect("create temp dir");
    let url = server.url("/missing.onnx");

    let err = retrieve(
        &url,
        Some(&format!("sha256:{}", sha256_hex(&data))),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect_err("HTTP 404 should fail");

    match err {
        RembgError::Download(message) => {
            assert!(message.contains("404"), "unexpected message: {message}");
            assert!(message.contains(&url), "unexpected message: {message}");
        }
        other => panic!("expected Download error, got {other:?}"),
    }

    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn unknown_hash_algorithm_is_rejected_before_io() {
    let _guard = env_lock();
    let temp = tempfile::tempdir().expect("create temp dir");
    let dir = temp.path().join("d");

    let err = retrieve(
        "http://127.0.0.1:1/m.onnx",
        Some("nope:abc"),
        "m.onnx",
        &dir,
        false,
    )
    .expect_err("unsupported algorithm should fail");

    match err {
        RembgError::UnsupportedHash(message) => {
            assert!(
                message.contains("Unsupported hash algorithm"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected UnsupportedHash, got {other:?}"),
    }
    assert!(!dir.exists(), "no directory should be created");
}

#[test]
fn parse_hash_handles_supported_forms() {
    let digest = sha256_hex(b"data");
    let md5_digest = md5_hex(b"data");

    let bare = parse_hash(&digest).expect("bare sha256 should parse");
    assert_eq!(bare.algorithm, HashAlgorithm::Sha256);
    assert_eq!(bare.digest, digest);

    let prefixed = parse_hash(&format!("sha256:{}", digest.to_uppercase()))
        .expect("uppercase prefixed sha256 should parse");
    assert_eq!(prefixed.algorithm, HashAlgorithm::Sha256);
    assert_eq!(prefixed.digest, digest);

    let md5 = parse_hash(&format!("MD5:{}", md5_digest.to_uppercase()))
        .expect("uppercase md5 should parse");
    assert_eq!(md5.algorithm, HashAlgorithm::Md5);
    assert_eq!(md5.digest, md5_digest);
    assert_eq!(md5.algorithm.as_str(), "md5");
    assert_eq!(prefixed.algorithm.as_str(), "sha256");
}

#[test]
fn invalid_digests_are_rejected() {
    let long_non_hex = "z".repeat(64);
    let short_md5 = "a".repeat(31);
    let long_sha256 = "a".repeat(65);

    let cases = [
        String::new(),
        "sha256:".to_string(),
        "md5:".to_string(),
        "sha256:abc".to_string(),
        long_non_hex,
        format!("md5:{short_md5}"),
        format!("sha256:{long_sha256}"),
        format!("sha256:{}g", "a".repeat(63)),
    ];
    for invalid in &cases {
        let err = parse_hash(invalid).expect_err("invalid digest should fail");
        assert!(
            matches!(err, RembgError::InvalidInput(_)),
            "unexpected error for '{invalid}': {err:?}"
        );
    }
}

#[test]
fn invalid_digest_is_rejected_before_io() {
    let _guard = env_lock();
    let temp = tempfile::tempdir().expect("create temp dir");
    let dir = temp.path().join("d");

    let err = retrieve(
        "http://127.0.0.1:1/m.onnx",
        Some("sha256:abc"),
        "m.onnx",
        &dir,
        false,
    )
    .expect_err("invalid digest should fail");

    assert!(matches!(err, RembgError::InvalidInput(_)));
    assert!(!dir.exists(), "no directory should be created");
}

#[test]
fn filename_traversal_is_rejected() {
    let _guard = env_lock();
    let temp = tempfile::tempdir().expect("create temp dir");
    let dir = temp.path().join("d");

    let cases = [
        "../evil.onnx",
        "sub/evil.onnx",
        "sub\\evil.onnx",
        "a\0b",
        "..",
        ".",
        "/abs/evil.onnx",
        "C:\\evil.onnx",
        "",
    ];

    for fname in cases {
        let err = retrieve("http://127.0.0.1:1/m.onnx", None, fname, &dir, false)
            .expect_err("unsafe filename should be rejected");
        assert!(
            matches!(err, RembgError::InvalidInput(_)),
            "unexpected error for filename '{fname}': {err:?}"
        );
        assert!(
            !dir.exists(),
            "no directory should be created for '{fname}'"
        );
    }
}

#[test]
fn non_loopback_http_and_other_schemes_are_rejected() {
    let _guard = env_lock();
    let temp = tempfile::tempdir().expect("create temp dir");

    let cases = [
        ("http://example.com/m.onnx", "loopback"),
        ("http://192.168.1.10/m.onnx", "loopback"),
        ("file:///etc/passwd", "scheme"),
        ("ftp://example.com/m.onnx", "scheme"),
    ];

    for (index, (url, expected)) in cases.iter().enumerate() {
        let dir = temp.path().join(format!("d{index}"));
        let err = retrieve(url, None, "m.onnx", &dir, false)
            .expect_err("unsafe URL scheme should be rejected");
        match err {
            RembgError::Download(message) => {
                assert!(
                    message.contains(expected),
                    "unexpected message for {url}: {message}"
                );
            }
            other => panic!("expected Download error for {url}, got {other:?}"),
        }
        assert!(
            !dir.exists(),
            "no directory should be created for rejected URL {url}"
        );
    }
}

#[test]
fn redirects_within_limit_are_followed() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/final", 200, &data, None);
    for index in (0..MAX_REDIRECTS).rev() {
        let target = if index + 1 == MAX_REDIRECTS {
            "/final".to_string()
        } else {
            format!("/r{}", index + 1)
        };
        server.redirect(&format!("/r{index}"), &target);
    }
    let temp = tempfile::tempdir().expect("create temp dir");

    let target = retrieve(
        &server.url("/r0"),
        Some(&format!("sha256:{}", sha256_hex(&data))),
        "m.onnx",
        temp.path(),
        false,
    )
    .expect("redirect chain at the limit should succeed");

    assert_eq!(std::fs::read(&target).expect("read target"), data);
    let hits = server.hits();
    assert_eq!(hits.len(), MAX_REDIRECTS + 1);
    assert_eq!(hits.last().map(String::as_str), Some("/final"));
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn redirects_beyond_limit_are_rejected() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/final", 200, &data, None);
    for index in (0..=MAX_REDIRECTS).rev() {
        let target = if index + 1 > MAX_REDIRECTS {
            "/final".to_string()
        } else {
            format!("/r{}", index + 1)
        };
        server.redirect(&format!("/r{index}"), &target);
    }
    let temp = tempfile::tempdir().expect("create temp dir");

    let err = retrieve(&server.url("/r0"), None, "m.onnx", temp.path(), false)
        .expect_err("redirect chain over the limit should fail");

    match err {
        RembgError::Download(message) => {
            assert!(
                message.contains("too many redirects"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected Download error, got {other:?}"),
    }
    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn redirect_to_non_loopback_http_is_rejected() {
    let _guard = env_lock();
    let server = TestServer::start();
    server.redirect("/start", "http://example.com/m.onnx");
    let temp = tempfile::tempdir().expect("create temp dir");

    let err = retrieve(&server.url("/start"), None, "m.onnx", temp.path(), false)
        .expect_err("redirect to insecure non-loopback HTTP should fail");

    match err {
        RembgError::Download(message) => {
            assert!(
                message.contains("loopback") || message.contains("redirect"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected Download error, got {other:?}"),
    }
    assert_eq!(server.hits(), vec!["/start".to_string()]);
    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn content_length_over_limit_is_rejected() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data, None);
    let temp = tempfile::tempdir().expect("create temp dir");
    let limit = data.len() as u64 - 1;

    let err = retrieve_with_limit(
        &server.url("/m.onnx"),
        None,
        "m.onnx",
        temp.path(),
        false,
        limit,
    )
    .expect_err("Content-Length over limit should fail");

    match err {
        RembgError::Download(message) => {
            assert!(message.contains("Content-Length"), "{message}");
            assert!(message.contains(&limit.to_string()), "{message}");
        }
        other => panic!("expected Download error, got {other:?}"),
    }
    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn streaming_download_over_limit_is_rejected() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route_without_content_length("/m.onnx", &data);
    let temp = tempfile::tempdir().expect("create temp dir");
    let limit = data.len() as u64 - 1;

    let err = retrieve_with_limit(
        &server.url("/m.onnx"),
        None,
        "m.onnx",
        temp.path(),
        false,
        limit,
    )
    .expect_err("streamed body over limit should fail");

    match err {
        RembgError::Download(message) => {
            assert!(message.contains("maximum size"), "{message}");
            assert!(message.contains(&limit.to_string()), "{message}");
        }
        other => panic!("expected Download error, got {other:?}"),
    }
    assert!(!temp.path().join("m.onnx").exists());
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn download_at_exact_limit_succeeds() {
    let _guard = env_lock();
    let data = payload();
    let server = TestServer::start();
    server.route("/m.onnx", 200, &data, None);
    let temp = tempfile::tempdir().expect("create temp dir");

    let target = retrieve_with_limit(
        &server.url("/m.onnx"),
        None,
        "m.onnx",
        temp.path(),
        false,
        data.len() as u64,
    )
    .expect("download exactly at the limit should succeed");

    assert_eq!(std::fs::read(&target).expect("read target"), data);
    assert!(leftovers(temp.path()).is_empty());
}

#[test]
fn default_download_limit_is_four_gibibytes() {
    assert_eq!(MAX_DOWNLOAD_BYTES, 4 * 1024 * 1024 * 1024);
}

#[test]
fn file_hash_computes_lowercase_hex() {
    let data = payload();
    let temp = tempfile::tempdir().expect("create temp dir");
    let file = temp.path().join("m.onnx");
    std::fs::write(&file, &data).expect("write file");

    assert_eq!(
        file_hash(&file, HashAlgorithm::Sha256).expect("sha256"),
        sha256_hex(&data)
    );
    assert_eq!(
        file_hash(&file, HashAlgorithm::Md5).expect("md5"),
        md5_hex(&data)
    );
}

fn with_ca_vars<R>(
    requests: Option<&str>,
    curl: Option<&str>,
    ssl_cert: Option<&str>,
    f: impl FnOnce() -> R,
) -> R {
    temp_env::with_vars(
        [
            ("REQUESTS_CA_BUNDLE", requests),
            ("CURL_CA_BUNDLE", curl),
            ("SSL_CERT_FILE", ssl_cert),
        ],
        f,
    )
}

#[test]
fn ssl_ca_bundle_path_defaults_to_none() {
    let _guard = env_lock();
    with_ca_vars(None, None, None, || {
        assert_eq!(ssl_ca_bundle_path(), None);
    });
}

#[test]
fn ssl_ca_bundle_path_honors_each_variable() {
    let _guard = env_lock();

    with_ca_vars(Some("/etc/requests.pem"), None, None, || {
        assert_eq!(
            ssl_ca_bundle_path(),
            Some(PathBuf::from("/etc/requests.pem"))
        );
    });
    with_ca_vars(None, Some("/etc/curl.pem"), None, || {
        assert_eq!(ssl_ca_bundle_path(), Some(PathBuf::from("/etc/curl.pem")));
    });
    with_ca_vars(None, None, Some("/etc/ssl.pem"), || {
        assert_eq!(ssl_ca_bundle_path(), Some(PathBuf::from("/etc/ssl.pem")));
    });
}

#[test]
fn ssl_ca_bundle_path_precedence_and_empty_values() {
    let _guard = env_lock();

    with_ca_vars(
        Some("/etc/requests.pem"),
        Some("/etc/curl.pem"),
        Some("/etc/ssl.pem"),
        || {
            assert_eq!(
                ssl_ca_bundle_path(),
                Some(PathBuf::from("/etc/requests.pem"))
            );
        },
    );

    with_ca_vars(
        Some(""),
        Some("/etc/curl.pem"),
        Some("/etc/ssl.pem"),
        || {
            assert_eq!(ssl_ca_bundle_path(), Some(PathBuf::from("/etc/curl.pem")));
        },
    );

    with_ca_vars(Some(""), Some(""), Some("/etc/ssl.pem"), || {
        assert_eq!(ssl_ca_bundle_path(), Some(PathBuf::from("/etc/ssl.pem")));
    });

    with_ca_vars(Some(""), Some(""), Some(""), || {
        assert_eq!(ssl_ca_bundle_path(), None);
    });
}
