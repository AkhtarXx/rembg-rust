//! HTTPS model download with digest verification and atomic replacement.

use std::fs::File;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use indicatif::ProgressBar;
use md5::Digest;
use reqwest::blocking::Client;
use reqwest::redirect::Policy as RedirectPolicy;
use tempfile::Builder as TempFileBuilder;
use url::{Host, Url};

use crate::error::{RembgError, Result};

const CHUNK_SIZE: usize = 1024 * 1024;
const USER_AGENT: &str = "rembg";

/// Maximum number of redirects followed while downloading a model.
pub const MAX_REDIRECTS: usize = 5;

/// Maximum accepted download size (4 GiB).
pub const MAX_DOWNLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Timeout for establishing the TCP/TLS connection.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Timeout for waiting on response headers and for each body read.
///
/// reqwest's blocking client applies its timeout to each blocking wait and
/// body read rather than as a cumulative deadline for the whole response, so
/// large model files (which can take many minutes) keep downloading as long as
/// data continues to arrive, while a stalled connection still times out.
pub const READ_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashAlgorithm {
    Md5,
    Sha256,
}

impl HashAlgorithm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Md5 => "md5",
            Self::Sha256 => "sha256",
        }
    }

    fn expected_digest_len(self) -> usize {
        match self {
            Self::Md5 => 32,
            Self::Sha256 => 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashSpec {
    pub algorithm: HashAlgorithm,
    pub digest: String,
}

/// Split `alg:digest` into its parts; a bare digest is SHA-256.
pub fn parse_hash(known_hash: &str) -> Result<HashSpec> {
    let (alg, digest) = match known_hash.split_once(':') {
        Some((alg, digest)) => (alg, digest),
        None => ("sha256", known_hash),
    };

    let algorithm = match alg.to_ascii_lowercase().as_str() {
        "md5" => HashAlgorithm::Md5,
        "sha256" => HashAlgorithm::Sha256,
        _ => {
            return Err(RembgError::UnsupportedHash(format!(
                "Unsupported hash algorithm: {}",
                alg.to_ascii_lowercase()
            )));
        }
    };

    let digest = digest.to_ascii_lowercase();
    let expected_len = algorithm.expected_digest_len();
    if digest.len() != expected_len || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(RembgError::InvalidInput(format!(
            "invalid {} digest: expected {expected_len} hexadecimal characters, got '{digest}'",
            algorithm.as_str()
        )));
    }

    Ok(HashSpec { algorithm, digest })
}

/// Compute a file digest as lowercase hex.
pub fn file_hash(path: &Path, algorithm: HashAlgorithm) -> Result<String> {
    let mut file = File::open(path)?;
    match algorithm {
        HashAlgorithm::Md5 => hash_reader::<md5::Md5>(&mut file),
        HashAlgorithm::Sha256 => hash_reader::<sha2::Sha256>(&mut file),
    }
}

fn hash_reader<D: Digest>(reader: &mut impl Read) -> Result<String> {
    let mut hasher = D::new();
    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Resolve the CA bundle configured through environment variables.
///
/// Honours `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE` and `SSL_CERT_FILE` in that
/// order. Returns `None` when the platform/default trust store should be used.
pub fn ssl_ca_bundle_path() -> Option<PathBuf> {
    ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"]
        .into_iter()
        .filter_map(std::env::var_os)
        .find(|value| !value.is_empty())
        .map(PathBuf::from)
}

enum StreamHasher {
    Md5(md5::Md5),
    Sha256(sha2::Sha256),
}

impl StreamHasher {
    fn new(algorithm: HashAlgorithm) -> Self {
        match algorithm {
            HashAlgorithm::Md5 => Self::Md5(md5::Md5::new()),
            HashAlgorithm::Sha256 => Self::Sha256(sha2::Sha256::new()),
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Md5(hasher) => hasher.update(data),
            Self::Sha256(hasher) => hasher.update(data),
        }
    }

    fn finalize_hex(self) -> String {
        match self {
            Self::Md5(hasher) => hex::encode(hasher.finalize()),
            Self::Sha256(hasher) => hex::encode(hasher.finalize()),
        }
    }
}

fn validate_fname(fname: &str) -> Result<()> {
    let single_normal_component = {
        let mut components = Path::new(fname).components();
        matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        )
    };

    let invalid = fname.is_empty()
        || fname.contains('\0')
        || fname.contains('/')
        || fname.contains('\\')
        || fname.contains("..")
        || Path::new(fname).is_absolute()
        || !single_normal_component;

    if invalid {
        return Err(RembgError::InvalidInput(format!(
            "invalid download filename: '{fname}'"
        )));
    }
    Ok(())
}

fn is_loopback_url(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

fn validate_parsed_url(url: &Url) -> std::result::Result<(), String> {
    match url.scheme() {
        "https" => Ok(()),
        "http" => {
            if is_loopback_url(url) {
                Ok(())
            } else {
                Err(format!(
                    "insecure HTTP URL is only allowed for loopback hosts \
                     (127.0.0.1, localhost, ::1): '{url}'"
                ))
            }
        }
        scheme => Err(format!(
            "unsupported URL scheme '{scheme}': only https (or http for loopback hosts) \
             is allowed: '{url}'"
        )),
    }
}

fn validate_url(url: &str) -> Result<()> {
    let parsed = Url::parse(url)
        .map_err(|err| RembgError::Download(format!("invalid download URL '{url}': {err}")))?;
    validate_parsed_url(&parsed).map_err(RembgError::Download)
}

fn validate_redirect_target(previous: &[Url], next: &Url) -> std::result::Result<(), String> {
    if next.scheme() == "http" && previous.iter().any(|url| url.scheme() == "https") {
        return Err(format!(
            "refusing redirect downgrade from HTTPS to HTTP: '{next}'"
        ));
    }
    validate_parsed_url(next)
}

fn check_redirect(previous: &[Url], next: &Url) -> std::result::Result<(), String> {
    // `previous` includes the initial URL, matching reqwest's own
    // `Policy::limited` accounting: at most `MAX_REDIRECTS` hops are followed.
    if previous.len() > MAX_REDIRECTS {
        return Err(format!("too many redirects (limit is {MAX_REDIRECTS})"));
    }
    validate_redirect_target(previous, next)
}

fn redirect_policy() -> RedirectPolicy {
    RedirectPolicy::custom(
        |attempt| match check_redirect(attempt.previous(), attempt.url()) {
            Ok(()) => attempt.follow(),
            Err(reason) => attempt.error(reason),
        },
    )
}

fn build_client() -> Result<Client> {
    let mut builder = Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(READ_TIMEOUT)
        .redirect(redirect_policy())
        .user_agent(USER_AGENT);

    if let Some(ca_path) = ssl_ca_bundle_path() {
        let pem = std::fs::read(&ca_path).map_err(|err| {
            RembgError::Download(format!(
                "failed to read CA bundle '{}': {err}",
                ca_path.display()
            ))
        })?;
        let certs = reqwest::Certificate::from_pem_bundle(&pem).map_err(|err| {
            RembgError::Download(format!(
                "failed to load CA bundle '{}': {err}",
                ca_path.display()
            ))
        })?;
        if certs.is_empty() {
            return Err(RembgError::Download(format!(
                "CA bundle '{}' contains no certificates",
                ca_path.display()
            )));
        }
        for cert in certs {
            builder = builder.add_root_certificate(cert);
        }
    }

    builder
        .build()
        .map_err(|err| RembgError::Download(format!("failed to build HTTP client: {err}")))
}

fn format_reqwest_error(url: &str, err: &reqwest::Error) -> String {
    let mut message = format!("failed to download from '{url}': {err}");
    let mut source = std::error::Error::source(err);
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !message.contains(&cause_text) {
            message.push_str(": ");
            message.push_str(&cause_text);
        }
        source = std::error::Error::source(cause);
    }
    message
}

/// Return `path/fname`, downloading it from `url` if needed.
pub fn retrieve(
    url: &str,
    known_hash: Option<&str>,
    fname: &str,
    path: &Path,
    progressbar: bool,
) -> Result<PathBuf> {
    retrieve_with_limit(
        url,
        known_hash,
        fname,
        path,
        progressbar,
        MAX_DOWNLOAD_BYTES,
    )
}

/// Like [`retrieve`], but rejects downloads larger than `max_bytes`.
pub fn retrieve_with_limit(
    url: &str,
    known_hash: Option<&str>,
    fname: &str,
    path: &Path,
    progressbar: bool,
    max_bytes: u64,
) -> Result<PathBuf> {
    let hash = known_hash.map(parse_hash).transpose()?;
    validate_fname(fname)?;
    validate_url(url)?;

    std::fs::create_dir_all(path)?;
    let target = path.join(fname);

    if target.exists() {
        match &hash {
            None => return Ok(target),
            Some(spec) if file_hash(&target, spec.algorithm)? == spec.digest => return Ok(target),
            Some(_) => {}
        }
    }

    if progressbar {
        eprintln!(
            "Downloading data from '{url}' to file '{}'.",
            target.display()
        );
    }

    let progress = if progressbar {
        ProgressBar::new(0)
    } else {
        ProgressBar::hidden()
    };

    let client = build_client()?;
    let mut response = client
        .get(url)
        .send()
        .map_err(|err| RembgError::Download(format_reqwest_error(url, &err)))?;

    let status = response.status();
    if !status.is_success() {
        return Err(RembgError::Download(format!(
            "failed to download from '{url}': server returned HTTP {status}"
        )));
    }

    let total = response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok());

    if let Some(total) = total {
        if total > max_bytes {
            return Err(RembgError::Download(format!(
                "download from '{url}' is too large: Content-Length {total} exceeds the \
                 maximum size of {max_bytes} bytes"
            )));
        }
        progress.set_length(total);
    }

    let mut temp = TempFileBuilder::new()
        .prefix(&format!(".{fname}."))
        .suffix(".part")
        .tempfile_in(path)?;

    let mut hasher = hash.as_ref().map(|spec| StreamHasher::new(spec.algorithm));
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut received: u64 = 0;

    loop {
        let read = match response.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => read,
            Err(err) => {
                if let Some(total) = total
                    && received < total
                {
                    return Err(RembgError::Download(format!(
                        "Download of {url} ended early: got {received} of {total} bytes: {err}"
                    )));
                }
                return Err(RembgError::Download(format!(
                    "failed to read download from '{url}': {err}"
                )));
            }
        };

        let new_received = received.checked_add(read as u64).ok_or_else(|| {
            RembgError::Download(format!(
                "download from '{url}' exceeded the maximum size of {max_bytes} bytes"
            ))
        })?;
        if new_received > max_bytes {
            return Err(RembgError::Download(format!(
                "download from '{url}' exceeded the maximum size of {max_bytes} bytes"
            )));
        }

        let chunk = &buf[..read];
        temp.write_all(chunk)?;
        if let Some(hasher) = hasher.as_mut() {
            hasher.update(chunk);
        }
        received = new_received;
        progress.inc(read as u64);
    }

    if let Some(total) = total
        && received != total
    {
        return Err(RembgError::Download(format!(
            "Download of {url} ended early: got {received} of {total} bytes."
        )));
    }

    progress.finish_and_clear();

    if let Some(spec) = &hash {
        let Some(hasher) = hasher.take() else {
            return Err(RembgError::Download(
                "internal error: missing digest hasher".to_string(),
            ));
        };
        let got = hasher.finalize_hex();
        if got != spec.digest {
            return Err(RembgError::HashMismatch(format!(
                "{} hash of downloaded file ({fname}) does not match the known hash: \
                 expected {}, got {got}. The file may be corrupted or the download \
                 incomplete; try again.",
                spec.algorithm.as_str().to_ascii_uppercase(),
                spec.digest
            )));
        }
    }

    temp.flush()?;
    temp.persist(&target).map_err(|err| {
        RembgError::Download(format!(
            "failed to replace '{}' with downloaded file: {}",
            target.display(),
            err.error
        ))
    })?;

    Ok(target)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn parse(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    #[test]
    fn validate_url_allows_https_and_loopback_http() {
        for allowed in [
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
            "http://127.0.0.1:8080/model.onnx",
            "http://localhost:8080/model.onnx",
            "http://[::1]:8080/model.onnx",
        ] {
            assert!(validate_url(allowed).is_ok(), "should allow {allowed}");
        }
    }

    #[test]
    fn validate_url_rejects_insecure_and_unsupported_schemes() {
        for rejected in [
            "http://example.com/model.onnx",
            "http://192.168.1.10/model.onnx",
            "file:///etc/passwd",
            "ftp://example.com/model.onnx",
            "not a url",
        ] {
            let err = validate_url(rejected).expect_err("should reject");
            assert!(
                matches!(err, RembgError::Download(_)),
                "unexpected error for {rejected}: {err:?}"
            );
        }
    }

    #[test]
    fn redirect_policy_rejects_https_to_http_downgrade() {
        let previous = vec![parse("https://github.com/rembg/model.onnx")];
        let next = parse("http://127.0.0.1:8080/model.onnx");
        let err = check_redirect(&previous, &next).expect_err("downgrade must be rejected");
        assert!(err.contains("downgrade"), "{err}");

        let same_scheme = parse("https://objects.githubusercontent.com/model.onnx");
        assert!(check_redirect(&previous, &same_scheme).is_ok());
    }

    #[test]
    fn redirect_policy_rejects_redirect_to_non_loopback_http() {
        let previous = vec![parse("http://127.0.0.1:8080/start")];
        let next = parse("http://example.com/model.onnx");
        let err = check_redirect(&previous, &next).expect_err("non-loopback http must fail");
        assert!(err.contains("loopback"), "{err}");

        let loopback = parse("http://127.0.0.1:8080/model.onnx");
        assert!(check_redirect(&previous, &loopback).is_ok());
    }

    #[test]
    fn redirect_policy_limits_redirect_hops() {
        let next = parse("https://example.com/next");
        let at_limit: Vec<Url> = (0..MAX_REDIRECTS)
            .map(|index| parse(&format!("https://example.com/{index}")))
            .collect();
        assert!(check_redirect(&at_limit, &next).is_ok());

        let over_limit: Vec<Url> = (0..=MAX_REDIRECTS)
            .map(|index| parse(&format!("https://example.com/{index}")))
            .collect();
        let err = check_redirect(&over_limit, &next).expect_err("over limit must fail");
        assert!(err.contains("too many redirects"), "{err}");
    }

    #[test]
    fn transport_limits_are_configured() {
        assert_eq!(MAX_DOWNLOAD_BYTES, 4 * 1024 * 1024 * 1024);
        assert_eq!(MAX_REDIRECTS, 5);
        assert_eq!(CONNECT_TIMEOUT, Duration::from_secs(30));
        assert_eq!(READ_TIMEOUT, Duration::from_secs(60));
        temp_env::with_vars(
            [
                ("REQUESTS_CA_BUNDLE", None::<&str>),
                ("CURL_CA_BUNDLE", None::<&str>),
                ("SSL_CERT_FILE", None::<&str>),
            ],
            || {
                build_client().expect("client should build");
            },
        );
    }
}
