//! Blocking SSRF guard for remote output URLs.
//!
//! Mirrors the server's URL validation policy: every resolved address must be
//! public, IPv6 transition addresses are unwrapped and checked, and callers
//! pin connections to the validated addresses so DNS rebinding cannot redirect
//! an output download to an internal service.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::time::Duration;

use url::{Host, Url};

const RESOLVE_ERROR: &str = "atlascloud output hostname could not be resolved";
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Validate an output URL and resolve it to public socket addresses.
///
/// When `allow_loopback_http` is true, plain-HTTP URLs whose host is loopback
/// (`127.0.0.0/8`, `::1`, or `localhost`) are accepted for local test servers;
/// every other host must use HTTPS and resolve exclusively to public IPs.
pub(crate) fn validate_output_url(
    raw: &str,
    allow_loopback_http: bool,
) -> Result<(Url, Vec<SocketAddr>), String> {
    let url =
        Url::parse(raw).map_err(|_| "atlascloud returned an invalid output URL".to_owned())?;
    let scheme = url.scheme();
    let loopback_http = scheme == "http" && allow_loopback_http && is_loopback_host(&url);
    if scheme != "https" && !loopback_http {
        return Err(format!("atlascloud returned a non-https output URL: {url}"));
    }

    let host = url
        .host()
        .ok_or_else(|| "atlascloud output URL is missing a hostname".to_owned())?;
    let port = url
        .port_or_known_default()
        .unwrap_or_else(|| if scheme == "https" { 443 } else { 80 });

    let ips: Vec<IpAddr> = match host {
        Host::Ipv4(ip) => vec![IpAddr::V4(ip)],
        Host::Ipv6(ip) => vec![IpAddr::V6(ip)],
        Host::Domain(domain) => {
            let resolved = resolve_socket_addrs(domain, port)?;
            let mut ips = Vec::new();
            for addr in resolved {
                let ip = addr.ip();
                if !ips.contains(&ip) {
                    ips.push(ip);
                }
            }
            if ips.is_empty() {
                return Err("atlascloud output hostname resolved to no addresses".to_owned());
            }
            ips
        }
    };

    if loopback_http {
        if !ips.iter().all(IpAddr::is_loopback) {
            return Err(format!(
                "atlascloud output URL is not allowed: loopback test URLs must resolve only to loopback addresses ({url})"
            ));
        }
    } else if ips.iter().any(|ip| is_blocked_ip(*ip)) {
        return Err(format!(
            "atlascloud output URL is not allowed: private or internal address ({url})"
        ));
    }

    let addrs = ips
        .into_iter()
        .map(|ip| SocketAddr::new(ip, port))
        .collect();
    Ok((url, addrs))
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        None => false,
    }
}

/// Resolve `host:port` on a helper thread with a bounded wait so a hung system
/// resolver cannot block the caller forever.
fn resolve_socket_addrs(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    let host = host.to_owned();
    resolve_with_timeout(RESOLVE_TIMEOUT, move || {
        (host.as_str(), port)
            .to_socket_addrs()
            .map(std::iter::Iterator::collect)
    })
}

fn resolve_with_timeout<F>(timeout: Duration, resolve: F) -> Result<Vec<SocketAddr>, String>
where
    F: FnOnce() -> std::io::Result<Vec<SocketAddr>> + Send + 'static,
{
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("rembg-output-dns".to_owned())
        .spawn(move || {
            let result = resolve().map_err(|_| RESOLVE_ERROR.to_owned());
            let _ = sender.send(result);
        })
        .map_err(|_| RESOLVE_ERROR.to_owned())?;
    receiver
        .recv_timeout(timeout)
        .unwrap_or_else(|_| Err(RESOLVE_ERROR.to_owned()))
}

/// Unwrap an IPv6 transition address to the IPv4 address it carries, if any.
///
/// Handles IPv4-mapped (`::ffff:0:0/96`), 6to4 (`2002::/16`), Teredo
/// (`2001::/32`) and NAT64 (`64:ff9b::/96`). Plain addresses are returned
/// unchanged.
pub(crate) fn unwrap_ipv6(ip: IpAddr) -> IpAddr {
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
pub(crate) fn is_blocked_ip(ip: IpAddr) -> bool {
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
    // reserved space outside global unicast.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_with_timeout_returns_immediate_result() {
        let expected = vec![SocketAddr::from(([127, 0, 0, 1], 443))];
        let expected_clone = expected.clone();
        let addrs = resolve_with_timeout(Duration::from_secs(1), move || Ok(expected_clone))
            .expect("immediate resolution");
        assert_eq!(addrs, expected);
    }

    #[test]
    fn resolve_with_timeout_errors_when_resolver_hangs() {
        let result = resolve_with_timeout(Duration::from_millis(20), || {
            std::thread::sleep(Duration::from_millis(200));
            Ok(vec![SocketAddr::from(([127, 0, 0, 1], 443))])
        });
        assert_eq!(result, Err(RESOLVE_ERROR.to_owned()));
    }

    #[test]
    fn resolve_socket_addrs_handles_ip_literals() {
        let addrs = resolve_socket_addrs("127.0.0.1", 443).expect("literal resolution");
        assert!(addrs.contains(&SocketAddr::from(([127, 0, 0, 1], 443))));
    }

    #[test]
    fn validate_output_url_still_checks_literals_without_dns() {
        let error = validate_output_url("https://127.0.0.1/x.png", false)
            .expect_err("private literal rejected");
        assert!(error.contains("private or internal address"), "{error}");
        let (_, addrs) = validate_output_url("http://127.0.0.1:8080/x.png", true)
            .expect("loopback test URL accepted");
        assert_eq!(addrs, vec![SocketAddr::from(([127, 0, 0, 1], 8080))]);
    }
}
