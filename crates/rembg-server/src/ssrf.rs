//! SSRF protection for URL-based background removal.
//!
//! Mirrors the Python reference (`rembg/commands/s_command.py`): IPv6
//! transition addresses are unwrapped to the IPv4 address they carry, every
//! resolved address must be public, and outbound requests are pinned to the
//! validated addresses so DNS rebinding cannot redirect them internally.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use url::{Host, Url};

const ERR_SCHEME: &str = "Only http and https URLs are allowed.";
const ERR_MISSING_HOST: &str = "Invalid URL: missing hostname.";
const ERR_RESOLVE: &str = "Could not resolve hostname.";
const ERR_BLOCKED: &str = "Requests to private/internal addresses are not allowed.";

const MAX_REDIRECTS: usize = 5;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum time spent resolving a hostname before treating it as unresolved.
pub const RESOLVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Unwrap an IPv6 transition address to the IPv4 address it carries, if any.
///
/// Handles IPv4-mapped (`::ffff:0:0/96`), 6to4 (`2002::/16`), Teredo
/// (`2001::/32`) and NAT64 (`64:ff9b::/96`). Plain addresses are returned
/// unchanged.
pub fn unwrap_ipv6(ip: IpAddr) -> IpAddr {
    let IpAddr::V6(v6) = ip else {
        return ip;
    };

    // IPv4-mapped: ::ffff:a.b.c.d
    if let Some(v4) = v6.to_ipv4_mapped() {
        return IpAddr::V4(v4);
    }

    let segments = v6.segments();

    // 6to4: 2002:AABB:CCDD::/48 embeds A.B.C.D in segments 1 and 2.
    if segments[0] == 0x2002 {
        let octets = [
            (segments[1] >> 8) as u8,
            segments[1] as u8,
            (segments[2] >> 8) as u8,
            segments[2] as u8,
        ];
        return IpAddr::V4(Ipv4Addr::from(octets));
    }

    // Teredo: 2001:0000::/32. The client address is the last 32 bits, inverted.
    if segments[0] == 0x2001 && segments[1] == 0x0000 {
        let raw = (u32::from(segments[6]) << 16) | u32::from(segments[7]);
        return IpAddr::V4(Ipv4Addr::from(!raw));
    }

    // NAT64: 64:ff9b::/96 embeds the IPv4 address in the low 32 bits.
    if segments[0] == 0x0064
        && segments[1] == 0xff9b
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0
        && segments[5] == 0
    {
        let raw = (u32::from(segments[6]) << 16) | u32::from(segments[7]);
        return IpAddr::V4(Ipv4Addr::from(raw));
    }

    ip
}

/// Whether an IP is private, loopback, link-local, reserved, multicast or
/// unspecified. Both the address and any embedded IPv4 address must be public.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    if is_blocked_single(ip) {
        return true;
    }
    let embedded = unwrap_ipv6(ip);
    embedded != ip && is_blocked_single(embedded)
}

fn is_blocked_single(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_v4(v4),
        IpAddr::V6(v6) => is_blocked_v6(v6),
    }
}

fn is_blocked_v4(ip: Ipv4Addr) -> bool {
    // Non-global IPv4 ranges: unspecified, private, shared, loopback,
    // link-local, documentation, benchmarking, deprecated 6to4 relay,
    // multicast and reserved.
    const BLOCKED: &[(u32, u32)] = &[
        (0x0000_0000, 8),  // 0.0.0.0/8
        (0x0a00_0000, 8),  // 10.0.0.0/8
        (0x6440_0000, 10), // 100.64.0.0/10
        (0x7f00_0000, 8),  // 127.0.0.0/8
        (0xa9fe_0000, 16), // 169.254.0.0/16
        (0xac10_0000, 12), // 172.16.0.0/12
        (0xc000_0000, 24), // 192.0.0.0/24
        (0xc000_0200, 24), // 192.0.2.0/24
        (0xc058_6300, 24), // 192.88.99.0/24
        (0xc0a8_0000, 16), // 192.168.0.0/16
        (0xc612_0000, 15), // 198.18.0.0/15
        (0xc633_6400, 24), // 198.51.100.0/24
        (0xcb00_7100, 24), // 203.0.113.0/24
        (0xe000_0000, 4),  // 224.0.0.0/4
        (0xf000_0000, 4),  // 240.0.0.0/4
        (0xffff_ffff, 32), // 255.255.255.255/32
    ];

    let bits = u32::from(ip);
    BLOCKED
        .iter()
        .any(|&(prefix, prefix_len)| v4_in_prefix(bits, prefix, prefix_len))
}

fn is_blocked_v6(ip: Ipv6Addr) -> bool {
    // IPv4-mapped addresses are allowed when the embedded IPv4 is public and
    // rejected by `is_blocked_ip` otherwise.
    if ip.to_ipv4_mapped().is_some() {
        return false;
    }
    // Allowlist global unicast (2000::/3) only. This rejects IPv4-compatible
    // (::/96), local-use NAT64 (64:ff9b:1::/48), and all unallocated or
    // reserved space outside global unicast, matching Python's conservative
    // `is_private`/`is_reserved` classification.
    let first_segment = ip.segments()[0];
    if (first_segment & 0xe000) != 0x2000 {
        return true;
    }
    const BLOCKED: &[(Ipv6Addr, u32)] = &[
        (Ipv6Addr::UNSPECIFIED, 128),                          // ::/128
        (Ipv6Addr::LOCALHOST, 128),                            // ::1/128
        (Ipv6Addr::new(0xff00, 0, 0, 0, 0, 0, 0, 0), 8),       // ff00::/8
        (Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0), 10),      // fe80::/10
        (Ipv6Addr::new(0xfec0, 0, 0, 0, 0, 0, 0, 0), 10),      // fec0::/10
        (Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0), 7),       // fc00::/7
        (Ipv6Addr::new(0x0100, 0, 0, 0, 0, 0, 0, 0), 64),      // 100::/64
        (Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0), 23), // 2001::/23 (Teredo, benchmarking, ORCHID)
        (Ipv6Addr::new(0x2001, 0x0002, 0, 0, 0, 0, 0, 0), 48), // 2001:2::/48
        (Ipv6Addr::new(0x2001, 0x0010, 0, 0, 0, 0, 0, 0), 28), // 2001:10::/28
        (Ipv6Addr::new(0x2001, 0x0020, 0, 0, 0, 0, 0, 0), 28), // 2001:20::/28
        (Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 0), 32), // 2001:db8::/32
        (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16), // 2002::/16 (6to4)
        (Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0), 20), // 3fff::/20
        (Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, 0, 0), 96), // 64:ff9b::/96 (NAT64)
    ];

    let bits = u128::from(ip);
    BLOCKED
        .iter()
        .any(|&(prefix, prefix_len)| v6_in_prefix(bits, prefix, prefix_len))
}

fn v4_in_prefix(bits: u32, prefix: u32, prefix_len: u32) -> bool {
    if prefix_len == 0 {
        return true;
    }
    let mask = u32::MAX << (32 - prefix_len);
    (bits & mask) == prefix
}

fn v6_in_prefix(bits: u128, prefix: Ipv6Addr, prefix_len: u32) -> bool {
    if prefix_len == 0 {
        return true;
    }
    let mask = u128::MAX << (128 - prefix_len);
    (bits & mask) == (u128::from(prefix) & mask)
}

/// Validate URL syntax and return the parsed URL.
pub fn validate_url_syntax(raw: &str) -> Result<Url, String> {
    let parsed = Url::parse(raw).map_err(|err| match err {
        url::ParseError::EmptyHost => ERR_MISSING_HOST.to_string(),
        _ => "Invalid URL.".to_string(),
    })?;

    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ERR_SCHEME.to_string());
    }

    if parsed.host_str().is_none() {
        return Err(ERR_MISSING_HOST.to_string());
    }

    Ok(parsed)
}

/// Resolve a hostname to IPs, rejecting the request if any resolved address is
/// private/internal. Literal IPs are checked directly without DNS.
pub async fn resolve_public_ips(host: &str, port: u16) -> Result<Vec<IpAddr>, String> {
    let literal = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);

    if let Ok(ip) = literal.parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(ERR_BLOCKED.to_string());
        }
        return Ok(vec![ip]);
    }

    let resolved = tokio::time::timeout(RESOLVE_TIMEOUT, tokio::net::lookup_host((literal, port)))
        .await
        .map_err(|_| ERR_RESOLVE.to_string())?
        .map_err(|_| ERR_RESOLVE.to_string())?;

    let mut ips = Vec::new();
    for addr in resolved {
        let ip = addr.ip();
        if is_blocked_ip(ip) {
            return Err(ERR_BLOCKED.to_string());
        }
        ips.push(ip);
    }

    if ips.is_empty() {
        return Err(ERR_RESOLVE.to_string());
    }

    Ok(ips)
}

/// Validate URL syntax and resolve its host to public IPs.
pub async fn validate_url(raw: &str) -> Result<(Url, Vec<IpAddr>), String> {
    let url = validate_url_syntax(raw)?;
    validate_parsed_url(url).await
}

async fn validate_parsed_url(url: Url) -> Result<(Url, Vec<IpAddr>), String> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(ERR_SCHEME.to_string());
    }

    let host = match url.host() {
        Some(Host::Ipv4(ip)) => ip.to_string(),
        Some(Host::Ipv6(ip)) => ip.to_string(),
        Some(Host::Domain(domain)) => domain.to_string(),
        None => return Err(ERR_MISSING_HOST.to_string()),
    };

    let port = url
        .port_or_known_default()
        .unwrap_or_else(|| if url.scheme() == "https" { 443 } else { 80 });

    let ips = resolve_public_ips(&host, port).await?;
    Ok((url, ips))
}

/// Errors produced while fetching a remote image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// The URL is malformed or uses a disallowed scheme.
    InvalidUrl(String),
    /// The URL resolves to a private/internal address.
    Blocked(String),
    /// The response body exceeds the configured size limit.
    TooLarge,
    /// The redirect chain exceeded the allowed number of hops.
    TooManyRedirects,
    /// A redirect response did not carry a `Location` header.
    RedirectWithoutLocation,
    /// The HTTP request failed or returned a non-success status.
    Http(String),
}

impl fmt::Display for FetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(message) | Self::Blocked(message) | Self::Http(message) => {
                write!(f, "{message}")
            }
            Self::TooLarge => write!(f, "Image exceeds maximum size."),
            Self::TooManyRedirects => write!(f, "Too many redirects."),
            Self::RedirectWithoutLocation => {
                write!(f, "Redirect without Location header.")
            }
        }
    }
}

impl std::error::Error for FetchError {}

fn map_validation_error(message: String) -> FetchError {
    if message == ERR_BLOCKED {
        FetchError::Blocked(message)
    } else {
        FetchError::InvalidUrl(message)
    }
}

async fn validate_for_fetch(raw: &str) -> Result<(Url, Vec<IpAddr>), FetchError> {
    let url = validate_url_syntax(raw).map_err(FetchError::InvalidUrl)?;
    validate_parsed_url(url).await.map_err(map_validation_error)
}

/// Fetch a remote URL, validating every hop and pinning connections to the
/// validated public IPs. The response body is limited to `max_bytes`.
pub async fn fetch_url(url: &str, max_bytes: usize) -> Result<Vec<u8>, FetchError> {
    let mut current = validate_for_fetch(url).await?;

    for _ in 0..MAX_REDIRECTS {
        let response = send_pinned(&current.0, &current.1)
            .await
            .map_err(FetchError::Http)?;

        let status = response.status();
        if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .filter(|value| !value.is_empty())
                .ok_or(FetchError::RedirectWithoutLocation)?;

            let next = current
                .0
                .join(location)
                .map_err(|_| FetchError::InvalidUrl("Invalid URL.".to_string()))?;
            current = validate_parsed_url(next)
                .await
                .map_err(map_validation_error)?;
            continue;
        }

        if !status.is_success() {
            return Err(FetchError::Http(format!("HTTP status {status}")));
        }

        if response
            .content_length()
            .is_some_and(|length| length > max_bytes as u64)
        {
            return Err(FetchError::TooLarge);
        }

        return read_limited(response, max_bytes).await;
    }

    Err(FetchError::TooManyRedirects)
}

async fn send_pinned(url: &Url, ips: &[IpAddr]) -> Result<reqwest::Response, String> {
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(REQUEST_TIMEOUT)
        .user_agent("rembg")
        .no_proxy();

    if let Some(Host::Domain(domain)) = url.host() {
        let port = url
            .port_or_known_default()
            .unwrap_or_else(|| if url.scheme() == "https" { 443 } else { 80 });
        let addrs: Vec<SocketAddr> = ips.iter().map(|ip| SocketAddr::new(*ip, port)).collect();
        builder = builder.resolve_to_addrs(domain, &addrs);
    }

    let client = builder.build().map_err(|err| err.to_string())?;
    client
        .get(url.as_str())
        .send()
        .await
        .map_err(|err| err.to_string())
}

async fn read_limited(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, FetchError> {
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| FetchError::Http(err.to_string()))?
    {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(FetchError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}
