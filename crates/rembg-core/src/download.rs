//! HTTPS model download with digest verification and atomic replacement.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use indicatif::ProgressBar;
use md5::Digest;
use reqwest::blocking::Client;
use tempfile::Builder as TempFileBuilder;

use crate::error::{RembgError, Result};

const CHUNK_SIZE: usize = 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(30);
const USER_AGENT: &str = "rembg";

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

fn build_client() -> Result<Client> {
    let mut builder = Client::builder().timeout(TIMEOUT).user_agent(USER_AGENT);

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

/// Return `path/fname`, downloading it from `url` if needed.
pub fn retrieve(
    url: &str,
    known_hash: Option<&str>,
    fname: &str,
    path: &Path,
    progressbar: bool,
) -> Result<PathBuf> {
    let hash = known_hash.map(parse_hash).transpose()?;
    validate_fname(fname)?;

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
        .map_err(|err| RembgError::Download(format!("failed to download from '{url}': {err}")))?;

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
                if let Some(total) = total {
                    if received < total {
                        return Err(RembgError::Download(format!(
                            "Download of {url} ended early: got {received} of {total} bytes: {err}"
                        )));
                    }
                }
                return Err(RembgError::Download(format!(
                    "failed to read download from '{url}': {err}"
                )));
            }
        };

        let chunk = &buf[..read];
        temp.write_all(chunk)?;
        if let Some(hasher) = hasher.as_mut() {
            hasher.update(chunk);
        }
        received += read as u64;
        progress.inc(read as u64);
    }

    if let Some(total) = total {
        if received != total {
            return Err(RembgError::Download(format!(
                "Download of {url} ended early: got {received} of {total} bytes."
            )));
        }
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
