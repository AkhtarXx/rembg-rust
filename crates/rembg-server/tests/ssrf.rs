#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::{IpAddr, Ipv6Addr};
use std::time::Duration;

use rembg_server::ssrf::{
    FetchError, RESOLVE_TIMEOUT, fetch_url, is_blocked_ip, resolve_public_ips, unwrap_ipv6,
    validate_url, validate_url_syntax,
};
use url::Host;

const BLOCKED_MESSAGE: &str = "Requests to private/internal addresses are not allowed.";

fn ip(raw: &str) -> IpAddr {
    raw.parse().expect("test input must be a valid IP literal")
}

// ---------------------------------------------------------------------------
// Ported from tests/test_ssrf_ipv6_transition.py
// ---------------------------------------------------------------------------

#[test]
fn transition_addresses_wrapping_internal_v4_are_blocked() {
    for (addr, embedded) in [
        ("2002:c0a8:0101::", "192.168.1.1"),
        ("2002:7f00:0001::", "127.0.0.1"),
        ("2002:a9fe:a9fe::", "169.254.169.254"),
        ("2002:0a00:0001::", "10.0.0.1"),
        ("64:ff9b::c0a8:101", "192.168.1.1"),
        ("64:ff9b::a9fe:a9fe", "169.254.169.254"),
        ("::ffff:127.0.0.1", "127.0.0.1"),
        ("::ffff:169.254.169.254", "169.254.169.254"),
    ] {
        assert!(
            is_blocked_ip(ip(addr)),
            "{addr} wrapping {embedded} should be blocked"
        );
    }
}

#[test]
fn plain_internal_addresses_stay_blocked() {
    for addr in [
        "192.168.1.1",
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "::1",
        "fe80::1",
        "fc00::1",
        "0.0.0.0",
    ] {
        assert!(is_blocked_ip(ip(addr)), "{addr} should be blocked");
    }
}

#[test]
fn public_addresses_are_allowed() {
    for addr in [
        "8.8.8.8",
        "1.1.1.1",
        "93.184.216.34",
        "2606:4700:4700::1111",
        "2001:4860:4860::8888",
    ] {
        assert!(!is_blocked_ip(ip(addr)), "{addr} should be allowed");
    }
}

#[test]
fn sixtofour_is_refused_even_when_it_wraps_a_public_v4() {
    assert!(is_blocked_ip(ip("2002:0808:0808::")));
    assert!(is_blocked_ip(ip("2002:0101:0101::")));
}

#[test]
fn unwrap_extracts_embedded_v4() {
    assert_eq!(unwrap_ipv6(ip("2002:c0a8:0101::")), ip("192.168.1.1"));
    assert_eq!(unwrap_ipv6(ip("::ffff:127.0.0.1")), ip("127.0.0.1"));
    assert_eq!(unwrap_ipv6(ip("64:ff9b::c0a8:101")), ip("192.168.1.1"));
    assert_eq!(unwrap_ipv6(ip("64:ff9b::a9fe:a9fe")), ip("169.254.169.254"));
    // Teredo client is the inverted last 32 bits, matching Python's
    // `IPv6Address.teredo[1]`:
    // ipaddress.ip_address('2001:0000:4136:e378:8000:63bf:3fff:fdd2').teredo
    // == (IPv4Address('65.54.227.120'), IPv4Address('192.0.2.45'))
    assert_eq!(
        unwrap_ipv6(ip("2001:0000:4136:e378:8000:63bf:3fff:fdd2")),
        ip("192.0.2.45")
    );
}

#[test]
fn unwrap_passes_through_plain_addresses() {
    for addr in ["8.8.8.8", "2606:4700:4700::1111", "::1"] {
        let parsed = ip(addr);
        assert_eq!(unwrap_ipv6(parsed), parsed);
    }
}

// ---------------------------------------------------------------------------
// Additional edge cases
// ---------------------------------------------------------------------------

#[test]
fn additional_non_global_ipv4_ranges_are_blocked() {
    for addr in [
        "100.64.0.1",
        "100.127.255.255",
        "192.0.0.1",
        "192.0.2.1",
        "192.88.99.1",
        "198.18.0.1",
        "198.51.100.1",
        "203.0.113.1",
        "224.0.0.1",
        "240.0.0.1",
        "255.255.255.255",
        "172.16.0.1",
        "172.31.255.255",
        "0.1.2.3",
    ] {
        assert!(is_blocked_ip(ip(addr)), "{addr} should be blocked");
    }
}

#[test]
fn reserved_and_ipv4_compatible_ipv6_ranges_are_blocked() {
    for addr in [
        "::7f00:1",     // IPv4-compatible 127.0.0.1
        "::a00:1",      // IPv4-compatible 10.0.0.1
        "64:ff9b:1::1", // RFC 8215 local-use NAT64
        "5f00::1",      // unallocated
        "200::1",       // unallocated
        "400::1",       // unallocated
        "1000::1",      // unallocated
        "fe00::1",      // not global unicast
    ] {
        let ip: IpAddr = addr.parse().expect("valid ip");
        assert!(is_blocked_ip(ip), "{addr} must be blocked");
    }
}

#[test]
fn adjacent_public_ipv4_ranges_are_allowed() {
    for addr in [
        "172.15.255.255",
        "172.32.0.1",
        "192.169.0.1",
        "100.128.0.1",
        "198.17.255.255",
        "198.20.0.1",
    ] {
        assert!(!is_blocked_ip(ip(addr)), "{addr} should be allowed");
    }
}

#[test]
fn non_global_ipv6_ranges_are_blocked() {
    for addr in [
        "::",
        "::1",
        "2001:db8::1",
        "2001::1",
        "2001:2::1",
        "2001:10::1",
        "2001:20::1",
        "3fff::1",
        "100::1",
        "ff02::1",
        "fd12:3456:789a::1",
        "fc00::1",
        "fe80::1",
        "fec0::1",
        "2002:808:808::",
        "64:ff9b::808:808",
        "::ffff:10.0.0.1",
        "::ffff:192.168.1.1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
    ] {
        assert!(is_blocked_ip(ip(addr)), "{addr} should be blocked");
    }
}

#[test]
fn public_ipv6_and_public_mapped_addresses_are_allowed() {
    for addr in [
        "2001:4860:4860::8888",
        "2606:4700:4700::1111",
        "::ffff:8.8.8.8",
        "::ffff:93.184.216.34",
    ] {
        assert!(!is_blocked_ip(ip(addr)), "{addr} should be allowed");
    }
}

// ---------------------------------------------------------------------------
// URL syntax validation
// ---------------------------------------------------------------------------

#[test]
fn validate_url_syntax_rejects_non_http_schemes() {
    for raw in [
        "ftp://example.com/image.png",
        "file:///etc/passwd",
        "data:image/png;base64,AAAA",
        "gopher://example.com/",
        "javascript:alert(1)",
    ] {
        let err = validate_url_syntax(raw).unwrap_err();
        assert_eq!(err, "Only http and https URLs are allowed.", "for {raw}");
    }
}

#[test]
fn validate_url_syntax_rejects_missing_host_and_malformed_urls() {
    for raw in ["http://", "https://"] {
        let err = validate_url_syntax(raw).unwrap_err();
        assert_eq!(err, "Invalid URL: missing hostname.", "for {raw}");
    }
    for raw in ["not a url", "http://[::1"] {
        assert!(validate_url_syntax(raw).is_err(), "for {raw}");
    }
}

#[test]
fn validate_url_syntax_accepts_http_and_https() {
    let url = validate_url_syntax("http://example.com/path?q=1").unwrap();
    assert_eq!(url.scheme(), "http");
    assert_eq!(url.host_str(), Some("example.com"));

    let url = validate_url_syntax("HTTPS://Example.COM/a").unwrap();
    assert_eq!(url.scheme(), "https");
    assert_eq!(url.host_str(), Some("example.com"));
}

#[test]
fn validate_url_syntax_parses_ipv6_literals() {
    let url = validate_url_syntax("http://[::1]:8080/img.png").unwrap();
    assert_eq!(url.host(), Some(Host::Ipv6(Ipv6Addr::LOCALHOST)));
    assert_eq!(url.port(), Some(8080));
}

// ---------------------------------------------------------------------------
// Resolution and full URL validation
// ---------------------------------------------------------------------------

#[test]
fn dns_resolution_timeout_is_bounded() {
    assert!(RESOLVE_TIMEOUT >= Duration::from_secs(1));
    assert!(RESOLVE_TIMEOUT <= Duration::from_secs(30));
}

#[tokio::test]
async fn resolve_public_ips_blocks_localhost_and_internal_literals() {
    let err = resolve_public_ips("localhost", 80).await.unwrap_err();
    assert_eq!(err, BLOCKED_MESSAGE);

    for host in [
        "127.0.0.1",
        "169.254.169.254",
        "10.0.0.1",
        "::1",
        "[::1]",
        "::ffff:127.0.0.1",
        "2002:c0a8:0101::",
    ] {
        let err = resolve_public_ips(host, 80).await.unwrap_err();
        assert_eq!(err, BLOCKED_MESSAGE, "for {host}");
    }
}

#[tokio::test]
async fn resolve_public_ips_accepts_public_literals_without_dns() {
    assert_eq!(
        resolve_public_ips("8.8.8.8", 443).await.unwrap(),
        vec![ip("8.8.8.8")]
    );
    assert_eq!(
        resolve_public_ips("2001:4860:4860::8888", 443)
            .await
            .unwrap(),
        vec![ip("2001:4860:4860::8888")]
    );
}

#[tokio::test]
async fn validate_url_rejects_bad_schemes_and_internal_hosts() {
    assert_eq!(
        validate_url("ftp://example.com/x").await.unwrap_err(),
        "Only http and https URLs are allowed."
    );
    for raw in [
        "http://127.0.0.1/x",
        "http://localhost/x",
        "http://[::1]:8080/x",
        "http://[2002:c0a8:0101::]/x",
        "http://[64:ff9b::c0a8:101]/x",
        "http://[::ffff:127.0.0.1]/x",
    ] {
        assert_eq!(
            validate_url(raw).await.unwrap_err(),
            BLOCKED_MESSAGE,
            "for {raw}"
        );
    }
}

#[tokio::test]
async fn validate_url_accepts_public_literal() {
    let (url, ips) = validate_url("http://8.8.8.8:8080/img.png").await.unwrap();
    assert_eq!(url.port(), Some(8080));
    assert_eq!(ips, vec![ip("8.8.8.8")]);
}

// ---------------------------------------------------------------------------
// fetch_url
// ---------------------------------------------------------------------------

#[tokio::test]
async fn fetch_url_rejects_invalid_schemes_and_malformed_urls() {
    for raw in [
        "ftp://example.com/image.png",
        "file:///etc/passwd",
        "data:image/png;base64,AAAA",
    ] {
        let err = fetch_url(raw, 1024).await.unwrap_err();
        assert!(
            matches!(err, FetchError::InvalidUrl(_)),
            "for {raw}: {err:?}"
        );
        assert_eq!(err.to_string(), "Only http and https URLs are allowed.");
    }

    let err = fetch_url("not a url", 1024).await.unwrap_err();
    assert!(matches!(err, FetchError::InvalidUrl(_)));
}

#[tokio::test]
async fn fetch_url_blocks_private_addresses_before_network() {
    for raw in [
        "http://127.0.0.1:1/x",
        "http://localhost:1/x",
        "http://[::1]:1/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://[2002:c0a8:0101::]/x",
        "http://[64:ff9b::c0a8:101]/x",
        "http://[::ffff:127.0.0.1]/x",
    ] {
        let err = fetch_url(raw, 1024).await.unwrap_err();
        assert!(matches!(err, FetchError::Blocked(_)), "for {raw}: {err:?}");
        assert_eq!(err.to_string(), BLOCKED_MESSAGE, "for {raw}");
    }
}

#[tokio::test]
async fn fetch_url_does_not_connect_to_local_server() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{port}/image.png");

    let err = fetch_url(&url, 1024).await.unwrap_err();
    assert!(matches!(err, FetchError::Blocked(_)));

    let accepted = tokio::time::timeout(Duration::from_millis(100), listener.accept()).await;
    assert!(
        accepted.is_err(),
        "fetch_url must not connect to a blocked address"
    );
}

#[test]
fn fetch_error_display_messages() {
    assert_eq!(
        FetchError::TooLarge.to_string(),
        "Image exceeds maximum size."
    );
    assert_eq!(
        FetchError::TooManyRedirects.to_string(),
        "Too many redirects."
    );
    assert_eq!(
        FetchError::RedirectWithoutLocation.to_string(),
        "Redirect without Location header."
    );
    assert_eq!(
        FetchError::Http("HTTP status 404 Not Found".to_string()).to_string(),
        "HTTP status 404 Not Found"
    );
}
