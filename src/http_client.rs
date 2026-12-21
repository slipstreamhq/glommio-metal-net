//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` outbound HTTP/1.1,
//! TLS 1.3 HTTPS, and RFC 1035 UDP DNS A-record client over [`MetalNetStack`]
//! and [`MetalTlsClientSession`].
//!
//! Designed for bare-metal Glommio unikernels talking to EC2 IMDSv2
//! (`http://169.254.169.254`), Amazon S3 (`https://s3.<region>.amazonaws.com`),
//! OAuth2/OIDC issuers, and internal cluster HTTP endpoints:
//!
//! - **Zero automatic redirects** (prevents SSRF and credential-leakage attacks)
//! - **Strict response size and header limits** (`MAX_HTTP_RESPONSE_HEADER_BYTES`,
//!   per-request `max_response_bytes`)
//! - **Strict CRLF / NUL header-injection validation**
//! - **S3 dot-segment preservation** (never normalizes `/../` or `/./` in paths)
//! - **Cancellation-safe RAII `smoltcp` socket cleanup** (dropping an in-flight
//!   future never leaks TCP or UDP sockets from `SocketSet`)

#![forbid(unsafe_code)]

use alloc::{
    borrow::ToOwned,
    collections::BTreeMap,
    format,
    rc::Rc,
    string::{String, ToString},
    sync::Arc,
    vec,
    vec::Vec,
};
use core::{
    cell::RefCell,
    fmt,
    sync::atomic::{AtomicI64, Ordering},
    time::Duration,
};

use glommio_metal_runtime::{current_executor_id, now, sleep, yield_now};
use rustls::{ClientConfig, time_provider::TimeProvider};
use rustls_pki_types::{ServerName, UnixTime};
use smoltcp::{
    iface::SocketHandle,
    socket::tcp::{self, State as TcpState},
    wire::{IpAddress, IpEndpoint, Ipv4Address},
};

use crate::{
    net_stack::{MetalNetStack, MetalUdpSocket, configure_low_latency_tcp},
    tls::{MetalTlsClientSession, fill_metal_random},
};

/// Maximum HTTP response header section size permitted (`64 KiB`).
pub const MAX_HTTP_RESPONSE_HEADER_BYTES: usize = 64 * 1024;

/// Default per-connection TCP receive buffer size (`64 KiB`).
pub const DEFAULT_HTTP_CLIENT_TCP_RX_BYTES: usize = 64 * 1024;

/// Default per-connection TCP transmit buffer size (`64 KiB`).
pub const DEFAULT_HTTP_CLIENT_TCP_TX_BYTES: usize = 64 * 1024;

/// Link-local AWS AmazonProvidedDNS IPv4 address reachable from EC2 VPC instances.
pub const AWS_VPC_LINK_LOCAL_DNS: Ipv4Address = Ipv4Address::new(169, 254, 169, 253);

const DNS_PORT: u16 = 53;
const DNS_RETRY_INTERVAL: Duration = Duration::from_millis(250);
const MIN_DNS_TTL_SECS: u64 = 10;
const MAX_DNS_TTL_SECS: u64 = 300;
const MAX_DNS_CACHE_ENTRIES: usize = 64;
const MAX_DNS_POINTER_JUMPS: usize = 16;
const MAX_INTERIM_RESPONSES: usize = 4;

/// Errors returned by [`MetalHttpClient`], [`ParsedUrl`], HTTP/1.1 decoding, or DNS resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpClientError {
    /// Target URL was malformed or used an unsupported scheme.
    InvalidUrl(String),
    /// Outbound HTTP method, header, or configuration was invalid (for example CRLF injection).
    InvalidRequest(String),
    /// UDP DNS A-record resolution failed or returned no A record.
    DnsFailed(String),
    /// Outbound TCP connection failed or was refused before completing.
    ConnectFailed(String),
    /// TLS 1.3 configuration, certificate verification, or record error.
    TlsError(String),
    /// Request exceeded its configured timeout budget.
    Timeout,
    /// Response headers or body exceeded configured byte limits.
    ResponseTooLarge(String),
    /// Remote peer sent malformed HTTP/1.1 framing or closed prematurely.
    MalformedResponse(String),
    /// Underlying socket or transport I/O error.
    Io(String),
}

impl HttpClientError {
    /// Returns `true` if this error represents a transient network, DNS, or timeout condition.
    #[inline]
    pub const fn is_transient(&self) -> bool {
        matches!(
            self,
            Self::DnsFailed(_) | Self::ConnectFailed(_) | Self::Timeout | Self::Io(_)
        )
    }
}

impl fmt::Display for HttpClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(msg) => write!(f, "invalid HTTP URL: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid HTTP request: {msg}"),
            Self::DnsFailed(msg) => write!(f, "DNS resolution failed: {msg}"),
            Self::ConnectFailed(msg) => write!(f, "TCP connect failed: {msg}"),
            Self::TlsError(msg) => write!(f, "TLS 1.3 error: {msg}"),
            Self::Timeout => f.write_str("HTTP request timed out"),
            Self::ResponseTooLarge(msg) => write!(f, "HTTP response too large: {msg}"),
            Self::MalformedResponse(msg) => write!(f, "malformed HTTP response: {msg}"),
            Self::Io(msg) => write!(f, "HTTP I/O error: {msg}"),
        }
    }
}

impl core::error::Error for HttpClientError {}

// ---------------------------------------------------------------------------
// Calibrated Bare-Metal Clock (Monotonic + UTC Wall Time)
// ---------------------------------------------------------------------------

#[inline]
fn runtime_monotonic_nanos() -> u64 {
    if current_executor_id().is_some() {
        now().as_nanos()
    } else {
        0
    }
}

/// Shared bare-metal monotonic and calibrated UTC wall clock backed by
/// [`glommio_metal_runtime::now`] (or a caller-supplied monotonic nanosecond
/// reader).
///
/// Safe to construct before entering `MetalExecutor::run` (returns `0`
/// monotonic uptime until an executor is active on the current core).
/// Implements [`rustls::time_provider::TimeProvider`] (and, under the `aws-s3`
/// feature, both `cloud_auth_core::AuthClock` and `s3_core::S3Clock`). Call
/// [`Self::calibrate_from_unix_secs`] or [`Self::calibrate_from_http_date`]
/// after reading UEFI RTC time or an authoritative HTTP `Date` header (such as
/// an AWS IMDSv2 response) to keep TLS certificate checks and SigV4 signing
/// timestamps accurate.
#[derive(Clone)]
pub struct MetalWallClock {
    unix_offset_secs: Arc<AtomicI64>,
    monotonic_nanos: fn() -> u64,
}

impl fmt::Debug for MetalWallClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalWallClock")
            .field("unix_now_secs", &self.unix_now_secs())
            .finish_non_exhaustive()
    }
}

impl MetalWallClock {
    /// Creates a [`MetalWallClock`] anchored so that the current monotonic
    /// uptime corresponds to `current_unix_secs` UTC seconds since
    /// `1970-01-01T00:00:00Z`.
    #[must_use]
    pub fn from_unix_now_secs(current_unix_secs: u64) -> Self {
        Self::with_monotonic_source(current_unix_secs, runtime_monotonic_nanos)
    }

    /// Creates a [`MetalWallClock`] backed by an explicit monotonic nanosecond
    /// source `monotonic_nanos`.
    #[must_use]
    pub fn with_monotonic_source(current_unix_secs: u64, monotonic_nanos: fn() -> u64) -> Self {
        let up = (monotonic_nanos() / 1_000_000_000) as i64;
        let offset = (current_unix_secs as i64).saturating_sub(up);
        Self {
            unix_offset_secs: Arc::new(AtomicI64::new(offset)),
            monotonic_nanos,
        }
    }

    /// Re-calibrates the shared UTC wall-clock offset so the current instant
    /// maps to `current_unix_secs`.
    pub fn calibrate_from_unix_secs(&self, current_unix_secs: u64) {
        let up = ((self.monotonic_nanos)() / 1_000_000_000) as i64;
        let offset = (current_unix_secs as i64).saturating_sub(up);
        self.unix_offset_secs.store(offset, Ordering::Release);
    }

    /// Parses an RFC 9110 IMF-fixdate HTTP `Date` header value (for example
    /// `"Mon, 21 Dec 2026 14:30:00 GMT"`) and updates the calibrated UTC clock,
    /// returning the parsed Unix timestamp on success.
    pub fn calibrate_from_http_date(&self, date_header: &str) -> Option<u64> {
        let secs = parse_http_date_unix_secs(date_header)?;
        self.calibrate_from_unix_secs(secs);
        Some(secs)
    }

    /// Returns monotonic uptime elapsed since kernel boot.
    #[inline]
    #[must_use]
    pub fn monotonic_now(&self) -> Duration {
        Duration::from_nanos((self.monotonic_nanos)())
    }

    /// Returns the calibrated UTC wall clock as Unix epoch seconds.
    #[inline]
    #[must_use]
    pub fn unix_now_secs(&self) -> u64 {
        let up = ((self.monotonic_nanos)() / 1_000_000_000) as i64;
        let offset = self.unix_offset_secs.load(Ordering::Acquire);
        offset.saturating_add(up).max(0) as u64
    }
}

impl TimeProvider for MetalWallClock {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(Duration::from_secs(
            self.unix_now_secs(),
        )))
    }
}

/// Parses an RFC 9110 IMF-fixdate HTTP `Date` header (`"Sun, 06 Nov 1994 08:49:37 GMT"`)
/// into Unix epoch seconds using Howard Hinnant's exact civil-to-days formula.
#[must_use]
pub fn parse_http_date_unix_secs(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    // Format: "Day, DD Mon YYYY HH:MM:SS GMT"
    let (_, rest) = trimmed.split_once(',')?;
    let mut parts = rest.split_ascii_whitespace();
    let day_str = parts.next()?;
    let mon_str = parts.next()?;
    let year_str = parts.next()?;
    let time_str = parts.next()?;
    let tz_str = parts.next()?;
    if parts.next().is_some() || !tz_str.eq_ignore_ascii_case("GMT") {
        return None;
    }

    let day: u32 = day_str.parse().ok()?;
    let month: u32 = match mon_str {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = year_str.parse().ok()?;
    if year < 1970 || !(1..=31).contains(&day) {
        return None;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if day > max_day {
        return None;
    }

    let mut tparts = time_str.split(':');
    let hour: u64 = tparts.next()?.parse().ok()?;
    let min: u64 = tparts.next()?.parse().ok()?;
    let sec: u64 = tparts.next()?.parse().ok()?;
    if tparts.next().is_some() || hour > 23 || min > 59 || sec > 60 {
        return None;
    }
    let sec = sec.min(59);

    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = if month > 2 {
        u64::from(month - 3)
    } else {
        u64::from(month + 9)
    };
    let doy = (153 * mp + 2) / 5 + u64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86_400 + hour * 3_600 + min * 60 + sec)
}

// ---------------------------------------------------------------------------
// URL Parser (Preserving S3 Dot Segments Verbatim)
// ---------------------------------------------------------------------------

/// Parsed `http://` or `https://` target URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    /// `true` for `https://`, `false` for `http://`.
    pub is_https: bool,
    /// Lowercase ASCII host (IPv4 literal or DNS hostname).
    pub host: String,
    /// Parsed IPv4 address if `host` is a dotted-quad literal.
    pub ipv4: Option<Ipv4Address>,
    /// Target TCP port (`80` / `443` by default).
    pub port: u16,
    /// Canonical `Host` header value (omitting default port `80` / `443`).
    pub host_header: String,
    /// Exact origin-form request target (`path` + optional `?query`), preserving
    /// dot segments verbatim for S3 SigV4 compatibility.
    pub target: String,
}

impl ParsedUrl {
    /// Parses and validates an `http://` or `https://` URL.
    pub fn parse(raw: &str) -> Result<Self, HttpClientError> {
        if raw.is_empty() || raw.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'#') {
            return Err(HttpClientError::InvalidUrl(String::from(
                "URL is empty or contains whitespace, control bytes, or fragment",
            )));
        }
        let (is_https, default_port, rest) = if let Some(r) = raw.strip_prefix("https://") {
            (true, 443u16, r)
        } else if let Some(r) = raw.strip_prefix("http://") {
            (false, 80u16, r)
        } else {
            return Err(HttpClientError::InvalidUrl(String::from(
                "URL scheme must be http:// or https://",
            )));
        };

        let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let tail = &rest[authority_end..];
        if authority.is_empty() || authority.contains('@') {
            return Err(HttpClientError::InvalidUrl(String::from(
                "URL authority is empty or contains userinfo",
            )));
        }

        let (host_raw, port_opt) = if let Some(colon) = authority.rfind(':') {
            if authority[..colon].contains(':') || authority.starts_with('[') {
                return Err(HttpClientError::InvalidUrl(String::from(
                    "IPv6 literals are not supported by the IPv4 metal stack",
                )));
            }
            let h = &authority[..colon];
            let p_str = &authority[colon + 1..];
            if h.is_empty() || p_str.is_empty() || !p_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpClientError::InvalidUrl(String::from(
                    "malformed host:port authority",
                )));
            }
            let p = p_str
                .parse::<u16>()
                .map_err(|_| HttpClientError::InvalidUrl(String::from("port out of range")))?;
            if p == 0 {
                return Err(HttpClientError::InvalidUrl(String::from(
                    "port must be non-zero",
                )));
            }
            (h, Some(p))
        } else {
            if authority.starts_with('[') {
                return Err(HttpClientError::InvalidUrl(String::from(
                    "IPv6 literals are not supported by the IPv4 metal stack",
                )));
            }
            (authority, None)
        };

        if host_raw.is_empty()
            || !host_raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        {
            return Err(HttpClientError::InvalidUrl(String::from(
                "invalid host characters",
            )));
        }

        let host = host_raw.to_ascii_lowercase();
        let ipv4 = parse_ipv4_literal(&host);
        let port = port_opt.unwrap_or(default_port);
        let host_header = if port == default_port {
            host.clone()
        } else {
            format!("{host}:{port}")
        };
        let target = if tail.is_empty() {
            String::from("/")
        } else if tail.starts_with('?') {
            format!("/{tail}")
        } else {
            tail.to_owned()
        };

        Ok(Self {
            is_https,
            host,
            ipv4,
            port,
            host_header,
            target,
        })
    }
}

fn parse_ipv4_literal(host: &str) -> Option<Ipv4Address> {
    let mut octets = [0u8; 4];
    let mut parts = host.split('.');
    for slot in &mut octets {
        let seg = parts.next()?;
        if seg.is_empty() || (seg.len() > 1 && seg.starts_with('0')) {
            return None;
        }
        *slot = seg.parse::<u8>().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(Ipv4Address::from_octets(octets))
}

// ---------------------------------------------------------------------------
// Outbound Request / Response Types & Pure HTTP/1.1 Wire Codec
// ---------------------------------------------------------------------------

/// Outbound HTTP/1.1 request submitted to [`MetalHttpClient::send`].
#[derive(Clone, PartialEq, Eq)]
pub struct MetalHttpRequest {
    /// Uppercase HTTP method (for example `"GET"`, `"PUT"`, `"POST"`, `"HEAD"`, `"DELETE"`).
    pub method: String,
    /// Full `http://` or `https://` target URL.
    pub url: String,
    /// HTTP `(name, value)` request headers.
    pub headers: Vec<(String, String)>,
    /// Optional request body bytes.
    pub body: Vec<u8>,
    /// Per-request deadline budget.
    pub timeout: Duration,
    /// Hard maximum response body size accepted in bytes.
    pub max_response_bytes: usize,
}

impl fmt::Debug for MetalHttpRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalHttpRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field(
                "header_names",
                &self
                    .headers
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("body_len", &self.body.len())
            .field("timeout", &self.timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish()
    }
}

/// Decoded HTTP/1.1 response returned by [`MetalHttpClient::send`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalHttpResponse {
    /// HTTP status code (for example `200`, `204`, `206`, `404`, `503`).
    pub status: u16,
    /// Lowercase response headers (duplicate headers joined with `", "`).
    pub headers: BTreeMap<String, String>,
    /// Response body bytes (always empty for `HEAD`, `204`, `304`).
    pub body: Vec<u8>,
}

/// Serializes an outbound HTTP/1.1 request to wire bytes with strict
/// header-injection validation, explicit `Host`, `Connection: close`, and
/// `Content-Length` framing.
pub fn encode_http1_request(
    method: &str,
    parsed: &ParsedUrl,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Vec<u8>, HttpClientError> {
    if method.is_empty()
        || !method
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b == b'-' || b == b'_')
    {
        return Err(HttpClientError::InvalidRequest(format!(
            "invalid HTTP method `{method}`"
        )));
    }

    let mut has_host = false;
    let mut has_connection = false;
    let mut has_content_length = false;

    for (name, val) in headers {
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(HttpClientError::InvalidRequest(format!(
                "invalid HTTP header name `{name}`"
            )));
        }
        if val.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(HttpClientError::InvalidRequest(format!(
                "HTTP header `{name}` value contains forbidden CR/LF/NUL bytes"
            )));
        }
        if name.eq_ignore_ascii_case("host") {
            has_host = true;
        } else if name.eq_ignore_ascii_case("connection") {
            has_connection = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        }
    }

    let mut out = Vec::with_capacity(256 + body.len());
    out.extend_from_slice(method.as_bytes());
    out.push(b' ');
    out.extend_from_slice(parsed.target.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\n");

    if !has_host {
        out.extend_from_slice(b"host: ");
        out.extend_from_slice(parsed.host_header.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    for (name, val) in headers {
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(val.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if !has_connection {
        out.extend_from_slice(b"connection: close\r\n");
    }
    let needs_content_length = !body.is_empty() || matches!(method, "PUT" | "POST");
    if !has_content_length && needs_content_length {
        out.extend_from_slice(b"content-length: ");
        out.extend_from_slice(body.len().to_string().as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(body);
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyMode {
    Empty,
    ContentLength(usize),
    Chunked(ChunkState),
    CloseDelimited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkState {
    SizeLine,
    Data(usize),
    DataCrLf,
    Trailers,
}

/// Incremental, bounded HTTP/1.1 wire response parser supporting `1xx` interim
/// skipping, `HEAD`/`204`/`304` empty bodies, `Content-Length`, RFC 9112
/// `Transfer-Encoding: chunked`, and close-delimited responses.
#[derive(Debug)]
pub struct Http1ResponseDecoder {
    is_head: bool,
    max_body_bytes: usize,
    interim_seen: usize,
    buf: Vec<u8>,
    status: Option<u16>,
    headers: BTreeMap<String, String>,
    body_mode: Option<BodyMode>,
    body: Vec<u8>,
    complete: bool,
}

impl Http1ResponseDecoder {
    /// Creates a new decoder for a request with HTTP `method` and hard
    /// `max_body_bytes` response payload ceiling.
    #[must_use]
    pub fn new(method: &str, max_body_bytes: usize) -> Self {
        Self {
            is_head: method.eq_ignore_ascii_case("HEAD"),
            max_body_bytes,
            interim_seen: 0,
            buf: Vec::with_capacity(2048),
            status: None,
            headers: BTreeMap::new(),
            body_mode: None,
            body: Vec::new(),
            complete: false,
        }
    }

    /// Returns `true` once the complete response (headers and body) has been decoded.
    #[inline]
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Feeds raw plaintext response bytes into the decoder. Returns `Ok(true)`
    /// once the complete response is ready to extract via [`Self::into_response`].
    pub fn feed(&mut self, bytes: &[u8]) -> Result<bool, HttpClientError> {
        if self.complete {
            return Ok(true);
        }
        if !bytes.is_empty() {
            self.buf.extend_from_slice(bytes);
        }

        loop {
            if self.body_mode.is_none() {
                let Some(hdr_end) = find_crlf_crlf(&self.buf) else {
                    if self.buf.len() > MAX_HTTP_RESPONSE_HEADER_BYTES {
                        return Err(HttpClientError::ResponseTooLarge(String::from(
                            "HTTP response headers exceed 64 KiB limit",
                        )));
                    }
                    return Ok(false);
                };
                if hdr_end > MAX_HTTP_RESPONSE_HEADER_BYTES {
                    return Err(HttpClientError::ResponseTooLarge(String::from(
                        "HTTP response headers exceed 64 KiB limit",
                    )));
                }

                let head_str = core::str::from_utf8(&self.buf[..hdr_end]).map_err(|_| {
                    HttpClientError::MalformedResponse(String::from(
                        "HTTP response headers are not valid UTF-8",
                    ))
                })?;
                let (status, headers, mode) =
                    parse_response_head(head_str, self.is_head, self.max_body_bytes)?;
                self.buf.drain(..hdr_end + 4);

                // RFC 9110 §15.2: skip 1xx interim informational responses (except 101).
                if (100..200).contains(&status) && status != 101 {
                    self.interim_seen += 1;
                    if self.interim_seen > MAX_INTERIM_RESPONSES {
                        return Err(HttpClientError::MalformedResponse(String::from(
                            "too many 1xx interim HTTP responses",
                        )));
                    }
                    continue;
                }

                self.status = Some(status);
                self.headers = headers;
                if let BodyMode::ContentLength(n) = mode {
                    self.body.reserve(n.min(64 * 1024));
                }
                self.body_mode = Some(mode);
            }

            match self.body_mode.expect("body_mode initialized") {
                BodyMode::Empty => {
                    self.complete = true;
                    return Ok(true);
                }
                BodyMode::ContentLength(expected) => {
                    let remaining = expected.saturating_sub(self.body.len());
                    let take = remaining.min(self.buf.len());
                    if take > 0 {
                        self.body.extend_from_slice(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    if self.body.len() >= expected {
                        self.complete = true;
                        return Ok(true);
                    }
                    return Ok(false);
                }
                BodyMode::CloseDelimited => {
                    if !self.buf.is_empty() {
                        let new_len = self.body.len().saturating_add(self.buf.len());
                        if new_len > self.max_body_bytes {
                            return Err(HttpClientError::ResponseTooLarge(format!(
                                "HTTP response body exceeds {} byte limit",
                                self.max_body_bytes
                            )));
                        }
                        self.body.extend_from_slice(&self.buf);
                        self.buf.clear();
                    }
                    return Ok(false);
                }
                BodyMode::Chunked(mut state) => {
                    let done = self.advance_chunked(&mut state)?;
                    self.body_mode = Some(BodyMode::Chunked(state));
                    if done {
                        self.complete = true;
                        return Ok(true);
                    }
                    return Ok(false);
                }
            }
        }
    }

    fn advance_chunked(&mut self, state: &mut ChunkState) -> Result<bool, HttpClientError> {
        let mut pos = 0usize;
        let result = loop {
            match *state {
                ChunkState::SizeLine => {
                    let Some(line_end) = find_crlf(&self.buf[pos..]) else {
                        if self.buf.len().saturating_sub(pos) > 4096 {
                            break Err(HttpClientError::MalformedResponse(String::from(
                                "chunk size line too long",
                            )));
                        }
                        break Ok(false);
                    };
                    let line =
                        core::str::from_utf8(&self.buf[pos..pos + line_end]).map_err(|_| {
                            HttpClientError::MalformedResponse(String::from(
                                "chunk size line is not UTF-8",
                            ))
                        })?;
                    let hex_part = line.split(';').next().unwrap_or("").trim();
                    if hex_part.is_empty() {
                        break Err(HttpClientError::MalformedResponse(String::from(
                            "empty chunk size",
                        )));
                    }
                    let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
                        HttpClientError::MalformedResponse(format!(
                            "invalid hex chunk size `{hex_part}`"
                        ))
                    })?;
                    pos += line_end + 2;
                    if chunk_len == 0 {
                        *state = ChunkState::Trailers;
                    } else {
                        let projected =
                            self.body.len().checked_add(chunk_len).ok_or_else(|| {
                                HttpClientError::ResponseTooLarge(String::from(
                                    "chunk length overflow",
                                ))
                            })?;
                        if projected > self.max_body_bytes {
                            break Err(HttpClientError::ResponseTooLarge(format!(
                                "chunked response exceeds {} byte limit",
                                self.max_body_bytes
                            )));
                        }
                        *state = ChunkState::Data(chunk_len);
                    }
                }
                ChunkState::Data(rem) => {
                    let avail = self.buf.len().saturating_sub(pos);
                    if avail == 0 {
                        break Ok(false);
                    }
                    let take = rem.min(avail);
                    self.body.extend_from_slice(&self.buf[pos..pos + take]);
                    pos += take;
                    let left = rem - take;
                    if left == 0 {
                        *state = ChunkState::DataCrLf;
                    } else {
                        *state = ChunkState::Data(left);
                        break Ok(false);
                    }
                }
                ChunkState::DataCrLf => {
                    if self.buf.len().saturating_sub(pos) < 2 {
                        break Ok(false);
                    }
                    if &self.buf[pos..pos + 2] != b"\r\n" {
                        break Err(HttpClientError::MalformedResponse(String::from(
                            "missing CRLF after chunk payload",
                        )));
                    }
                    pos += 2;
                    *state = ChunkState::SizeLine;
                }
                ChunkState::Trailers => {
                    let rem = &self.buf[pos..];
                    if rem.starts_with(b"\r\n") {
                        pos += 2;
                        break Ok(true);
                    }
                    if let Some(end) = find_crlf_crlf(rem) {
                        pos += end + 4;
                        break Ok(true);
                    }
                    if rem.len() > MAX_HTTP_RESPONSE_HEADER_BYTES {
                        break Err(HttpClientError::ResponseTooLarge(String::from(
                            "chunked trailers exceed 64 KiB limit",
                        )));
                    }
                    break Ok(false);
                }
            }
        };
        if pos > 0 {
            self.buf.drain(..pos);
        }
        result
    }

    /// Signals transport EOF (TCP FIN or TLS `close_notify`) and extracts the
    /// finalized [`MetalHttpResponse`] if framing is complete or close-delimited.
    pub fn finish_eof(&mut self) -> Result<MetalHttpResponse, HttpClientError> {
        if self.complete {
            return self.take_response();
        }
        match self.body_mode {
            Some(BodyMode::CloseDelimited | BodyMode::Empty) => {
                self.complete = true;
                self.take_response()
            }
            _ => Err(HttpClientError::MalformedResponse(String::from(
                "peer closed connection before HTTP response completed",
            ))),
        }
    }

    /// Extracts the decoded [`MetalHttpResponse`] from a completed decoder.
    pub fn take_response(&mut self) -> Result<MetalHttpResponse, HttpClientError> {
        if !self.complete {
            return Err(HttpClientError::MalformedResponse(String::from(
                "HTTP response is incomplete",
            )));
        }
        let status = self.status.take().ok_or_else(|| {
            HttpClientError::MalformedResponse(String::from("missing HTTP status"))
        })?;
        Ok(MetalHttpResponse {
            status,
            headers: core::mem::take(&mut self.headers),
            body: core::mem::take(&mut self.body),
        })
    }

    /// Consumes a completed decoder and returns the decoded [`MetalHttpResponse`].
    pub fn into_response(mut self) -> Result<MetalHttpResponse, HttpClientError> {
        self.take_response()
    }
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn find_crlf_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_response_head(
    head: &str,
    is_head_req: bool,
    max_body_bytes: usize,
) -> Result<(u16, BTreeMap<String, String>, BodyMode), HttpClientError> {
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        HttpClientError::MalformedResponse(String::from("empty HTTP status line"))
    })?;
    let mut status_parts = status_line.split_ascii_whitespace();
    let version = status_parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(HttpClientError::MalformedResponse(format!(
            "unsupported HTTP response version `{version}`"
        )));
    }
    let code_str = status_parts.next().ok_or_else(|| {
        HttpClientError::MalformedResponse(String::from("missing HTTP status code"))
    })?;
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HttpClientError::MalformedResponse(format!(
            "invalid HTTP status code `{code_str}`"
        )));
    }
    let status = code_str.parse::<u16>().map_err(|_| {
        HttpClientError::MalformedResponse(format!("invalid HTTP status code `{code_str}`"))
    })?;

    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (raw_name, raw_val) = line.split_once(':').ok_or_else(|| {
            HttpClientError::MalformedResponse(String::from("malformed HTTP response header line"))
        })?;
        let name = raw_name.trim().to_ascii_lowercase();
        let val = raw_val.trim();
        if name.is_empty() {
            return Err(HttpClientError::MalformedResponse(String::from(
                "empty HTTP response header name",
            )));
        }

        if name == "content-length" {
            let parsed = val.parse::<usize>().map_err(|_| {
                HttpClientError::MalformedResponse(format!("invalid Content-Length `{val}`"))
            })?;
            if let Some(prev) = content_length
                && prev != parsed
            {
                return Err(HttpClientError::MalformedResponse(String::from(
                    "conflicting duplicate Content-Length headers",
                )));
            }
            content_length = Some(parsed);
        } else if name == "transfer-encoding" {
            for coding in val.split(',').map(str::trim) {
                if coding.eq_ignore_ascii_case("chunked") {
                    is_chunked = true;
                }
            }
        }

        headers
            .entry(name)
            .and_modify(|existing| {
                existing.push_str(", ");
                existing.push_str(val);
            })
            .or_insert_with(|| val.to_owned());
    }

    let mode = if is_head_req || status == 204 || status == 304 || (100..200).contains(&status) {
        BodyMode::Empty
    } else if is_chunked {
        BodyMode::Chunked(ChunkState::SizeLine)
    } else if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(HttpClientError::ResponseTooLarge(format!(
                "Content-Length {len} exceeds {max_body_bytes} byte limit"
            )));
        }
        if len == 0 {
            BodyMode::Empty
        } else {
            BodyMode::ContentLength(len)
        }
    } else {
        BodyMode::CloseDelimited
    };

    Ok((status, headers, mode))
}

// ---------------------------------------------------------------------------
// Minimal RFC 1035 UDP DNS A-Record Codec
// ---------------------------------------------------------------------------

/// Decoded IPv4 A-record answer returned by [`decode_dns_a_response`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DnsAnswer {
    /// Resolved IPv4 address.
    pub ip: Ipv4Address,
    /// Authoritative TTL in seconds.
    pub ttl_secs: u32,
}

/// Encodes a standard recursion-desired RFC 1035 UDP DNS `IN A` query for `host`.
pub fn encode_dns_a_query(host: &str, tx_id: u16) -> Result<Vec<u8>, HttpClientError> {
    let trimmed = host.trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(HttpClientError::DnsFailed(format!(
            "invalid DNS hostname length `{host}`"
        )));
    }
    let mut pkt = Vec::with_capacity(12 + trimmed.len() + 6);
    pkt.extend_from_slice(&tx_id.to_be_bytes());
    pkt.extend_from_slice(&0x0100u16.to_be_bytes()); // Standard query, RD=1
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT = 1
    pkt.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT = 0
    pkt.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT = 0
    pkt.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT = 0

    for label in trimmed.split('.') {
        if label.is_empty()
            || label.len() > 63
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(HttpClientError::DnsFailed(format!(
                "invalid DNS label `{label}` in `{host}`"
            )));
        }
        pkt.push(label.len() as u8);
        pkt.extend_from_slice(label.as_bytes());
    }
    pkt.push(0); // Root label
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QTYPE = A
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QCLASS = IN
    Ok(pkt)
}

/// Decodes a UDP RFC 1035 DNS response matching `expected_tx_id`, returning the
/// first `IN A` IPv4 answer and its TTL.
pub fn decode_dns_a_response(
    pkt: &[u8],
    expected_tx_id: u16,
) -> Result<DnsAnswer, HttpClientError> {
    if pkt.len() < 12 {
        return Err(HttpClientError::DnsFailed(String::from(
            "DNS response shorter than 12-byte header",
        )));
    }
    let tx_id = u16::from_be_bytes([pkt[0], pkt[1]]);
    if tx_id != expected_tx_id {
        return Err(HttpClientError::DnsFailed(String::from(
            "DNS response transaction ID mismatch",
        )));
    }
    let flags = u16::from_be_bytes([pkt[2], pkt[3]]);
    if (flags & 0x8000) == 0 {
        return Err(HttpClientError::DnsFailed(String::from(
            "DNS packet is not a response (QR=0)",
        )));
    }
    let rcode = flags & 0x000F;
    if rcode != 0 {
        return Err(HttpClientError::DnsFailed(format!(
            "DNS server returned error RCODE={rcode}"
        )));
    }
    if (flags & 0x0200) != 0 {
        return Err(HttpClientError::DnsFailed(String::from(
            "DNS response truncated (TC=1)",
        )));
    }

    let qdcount = u16::from_be_bytes([pkt[4], pkt[5]]) as usize;
    let ancount = u16::from_be_bytes([pkt[6], pkt[7]]) as usize;

    let mut off = 12usize;
    for _ in 0..qdcount {
        off = skip_dns_name(pkt, off)?;
        if off + 4 > pkt.len() {
            return Err(HttpClientError::DnsFailed(String::from(
                "truncated DNS question",
            )));
        }
        off += 4;
    }

    for _ in 0..ancount {
        off = skip_dns_name(pkt, off)?;
        if off + 10 > pkt.len() {
            return Err(HttpClientError::DnsFailed(String::from(
                "truncated DNS answer header",
            )));
        }
        let rtype = u16::from_be_bytes([pkt[off], pkt[off + 1]]);
        let rclass = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]);
        let ttl = u32::from_be_bytes([pkt[off + 4], pkt[off + 5], pkt[off + 6], pkt[off + 7]]);
        let rdlen = u16::from_be_bytes([pkt[off + 8], pkt[off + 9]]) as usize;
        off += 10;
        if off + rdlen > pkt.len() {
            return Err(HttpClientError::DnsFailed(String::from(
                "truncated DNS answer rdata",
            )));
        }
        if rtype == 1 && rclass == 1 && rdlen == 4 {
            let ip = Ipv4Address::from_octets([pkt[off], pkt[off + 1], pkt[off + 2], pkt[off + 3]]);
            return Ok(DnsAnswer { ip, ttl_secs: ttl });
        }
        off += rdlen;
    }

    Err(HttpClientError::DnsFailed(String::from(
        "DNS response contained no IPv4 A record",
    )))
}

fn skip_dns_name(pkt: &[u8], start: usize) -> Result<usize, HttpClientError> {
    let mut cur = start;
    let mut jumped = false;
    let mut after_first_ptr = 0usize;
    let mut jumps = 0usize;

    loop {
        let Some(&len) = pkt.get(cur) else {
            return Err(HttpClientError::DnsFailed(String::from(
                "unexpected EOF while skipping DNS name",
            )));
        };
        if len == 0 {
            return Ok(if jumped { after_first_ptr } else { cur + 1 });
        }
        if (len & 0xC0) == 0xC0 {
            let Some(&lo) = pkt.get(cur + 1) else {
                return Err(HttpClientError::DnsFailed(String::from(
                    "truncated DNS compression pointer",
                )));
            };
            jumps += 1;
            if jumps > MAX_DNS_POINTER_JUMPS {
                return Err(HttpClientError::DnsFailed(String::from(
                    "DNS compression pointer loop detected",
                )));
            }
            if !jumped {
                after_first_ptr = cur + 2;
                jumped = true;
            }
            let target = ((usize::from(len & 0x3F)) << 8) | usize::from(lo);
            if target >= pkt.len() {
                return Err(HttpClientError::DnsFailed(String::from(
                    "DNS compression pointer out of bounds",
                )));
            }
            cur = target;
        } else if (len & 0xC0) == 0 {
            let next = cur + 1 + usize::from(len);
            if next > pkt.len() {
                return Err(HttpClientError::DnsFailed(String::from(
                    "DNS label extends past packet end",
                )));
            }
            cur = next;
        } else {
            return Err(HttpClientError::DnsFailed(String::from(
                "reserved DNS label flags",
            )));
        }
    }
}

// ---------------------------------------------------------------------------
// Async Bare-Metal HTTP/1.1 + TLS 1.3 Client over MetalNetStack
// ---------------------------------------------------------------------------

/// Configuration for [`MetalHttpClient`].
#[derive(Clone)]
pub struct MetalHttpClientConfig {
    /// Optional TLS 1.3 [`ClientConfig`] required for `https://` endpoints.
    ///
    /// Build via [`crate::build_tls13_client_config_webpki`] (for AWS S3 /
    /// public HTTPS) or [`crate::build_tls13_client_config_with_roots`] (for
    /// private / self-signed Ed25519 cluster CAs).
    pub tls_config: Option<Arc<ClientConfig>>,
    /// Optional explicit IPv4 DNS server overriding DHCPv4 and AWS link-local DNS.
    pub dns_server: Option<Ipv4Address>,
    /// Per-request TCP receive buffer size (default `64 KiB`).
    pub tcp_rx_buf_bytes: usize,
    /// Per-request TCP transmit buffer size (default `64 KiB`).
    pub tcp_tx_buf_bytes: usize,
}

impl Default for MetalHttpClientConfig {
    fn default() -> Self {
        Self {
            tls_config: None,
            dns_server: None,
            tcp_rx_buf_bytes: DEFAULT_HTTP_CLIENT_TCP_RX_BYTES,
            tcp_tx_buf_bytes: DEFAULT_HTTP_CLIENT_TCP_TX_BYTES,
        }
    }
}

impl fmt::Debug for MetalHttpClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalHttpClientConfig")
            .field("has_tls_config", &self.tls_config.is_some())
            .field("dns_server", &self.dns_server)
            .field("tcp_rx_buf_bytes", &self.tcp_rx_buf_bytes)
            .field("tcp_tx_buf_bytes", &self.tcp_tx_buf_bytes)
            .finish()
    }
}

impl MetalHttpClientConfig {
    /// Creates a default [`MetalHttpClientConfig`] (plaintext HTTP only until
    /// [`Self::with_tls_config`] is called).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables TLS 1.3 `https://` requests using `tls_config`.
    #[must_use]
    pub fn with_tls_config(mut self, tls_config: Arc<ClientConfig>) -> Self {
        self.tls_config = Some(tls_config);
        self
    }

    /// Overrides the IPv4 DNS resolver address.
    #[must_use]
    pub const fn with_dns_server(mut self, dns_server: Ipv4Address) -> Self {
        self.dns_server = Some(dns_server);
        self
    }

    /// Overrides per-request TCP RX/TX socket buffer sizes.
    #[must_use]
    pub const fn with_tcp_buffers(mut self, rx_bytes: usize, tx_bytes: usize) -> Self {
        self.tcp_rx_buf_bytes = rx_bytes;
        self.tcp_tx_buf_bytes = tx_bytes;
        self
    }
}

struct DnsCacheEntry {
    ip: Ipv4Address,
    expires_at_ns: u64,
}

struct HttpClientState {
    next_ephemeral_port: u16,
    dns_cache: BTreeMap<String, DnsCacheEntry>,
}

/// RAII guard guaranteeing that temporary TCP or UDP client sockets are always
/// removed from `MetalNetStack`'s `SocketSet`, even when an async request future
/// is dropped or cancelled mid-flight.
struct SocketRemoveGuard {
    stack: Rc<RefCell<MetalNetStack<'static>>>,
    handle: SocketHandle,
    abort_tcp: bool,
}

impl Drop for SocketRemoveGuard {
    fn drop(&mut self) {
        if let Ok(mut st) = self.stack.try_borrow_mut() {
            if self.abort_tcp {
                let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.handle);
                sock.abort();
            }
            let _ = st.sockets_mut().remove(self.handle);
        }
    }
}

/// Core-local (`!Send`) pure-Rust `#![no_std]` HTTP/1.1 + TLS 1.3 outbound
/// client backed by a shared [`MetalNetStack`].
///
/// Cloning is cheap (bumps `Rc` refcounts) and shares the same network stack,
/// ephemeral port counter, and TTL-bounded DNS cache. Never holds a `RefMut`
/// borrow across any `.await` point so inbound server tasks and concurrent
/// outbound requests coexist safely on the same core.
#[derive(Clone)]
pub struct MetalHttpClient {
    stack: Rc<RefCell<MetalNetStack<'static>>>,
    config: MetalHttpClientConfig,
    state: Rc<RefCell<HttpClientState>>,
}

impl fmt::Debug for MetalHttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalHttpClient")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl MetalHttpClient {
    /// Creates a new [`MetalHttpClient`] sharing `stack` with `config`.
    #[must_use]
    pub fn new(stack: Rc<RefCell<MetalNetStack<'static>>>, config: MetalHttpClientConfig) -> Self {
        let mut seed_bytes = [0u8; 2];
        fill_metal_random(&mut seed_bytes);
        let start_port = 49_152u16 + (u16::from_le_bytes(seed_bytes) % 16_000);
        Self {
            stack,
            config,
            state: Rc::new(RefCell::new(HttpClientState {
                next_ephemeral_port: start_port,
                dns_cache: BTreeMap::new(),
            })),
        }
    }

    /// Borrows the underlying shared [`MetalNetStack`] handle.
    #[inline]
    #[must_use]
    pub const fn stack(&self) -> &Rc<RefCell<MetalNetStack<'static>>> {
        &self.stack
    }

    /// Inserts a static hostname-to-IPv4 mapping into the client's DNS cache
    /// for `ttl` (useful for tests or air-gapped cluster peers).
    pub fn insert_dns_override(&self, host: &str, ip: Ipv4Address, ttl: Duration) {
        let expires_at_ns = now()
            .as_nanos()
            .saturating_add(u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX));
        let mut st = self.state.borrow_mut();
        if st.dns_cache.len() >= MAX_DNS_CACHE_ENTRIES {
            st.dns_cache.clear();
        }
        st.dns_cache.insert(
            host.to_ascii_lowercase(),
            DnsCacheEntry { ip, expires_at_ns },
        );
    }

    fn alloc_ephemeral_port(&self) -> u16 {
        let mut st = self.state.borrow_mut();
        let port = st.next_ephemeral_port;
        st.next_ephemeral_port = if port == 65_535 { 49_152 } else { port + 1 };
        port
    }

    async fn wait_for_ipv4(&self, deadline_ns: u64) -> Result<(), HttpClientError> {
        loop {
            let ready = {
                let mut st = self.stack.borrow_mut();
                st.poll();
                st.leased_ip().is_some()
            };
            if ready {
                return Ok(());
            }
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(HttpClientError::ConnectFailed(String::from(
                    "network stack did not acquire an IPv4 address before timeout",
                )));
            }
            let rem_ns = deadline_ns.saturating_sub(cur);
            sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(5))).await;
        }
    }

    /// Resolves `host` to an IPv4 address using literal parsing, the client's
    /// TTL cache, or an RFC 1035 UDP A-record query over [`MetalNetStack`].
    pub async fn resolve_ipv4(
        &self,
        host: &str,
        deadline_ns: u64,
    ) -> Result<Ipv4Address, HttpClientError> {
        let lower = host.to_ascii_lowercase();
        if let Some(ip) = parse_ipv4_literal(&lower) {
            return Ok(ip);
        }

        let cur_ns = now().as_nanos();
        if let Some(entry) = self.state.borrow().dns_cache.get(&lower)
            && cur_ns < entry.expires_at_ns
        {
            return Ok(entry.ip);
        }

        self.wait_for_ipv4(deadline_ns).await?;

        let dns_server = self
            .config
            .dns_server
            .or_else(|| self.stack.borrow().dns_server())
            .unwrap_or(AWS_VPC_LINK_LOCAL_DNS);

        let mut id_bytes = [0u8; 2];
        fill_metal_random(&mut id_bytes);
        let tx_id = u16::from_be_bytes(id_bytes);
        let query = encode_dns_a_query(&lower, tx_id)?;

        let local_port = self.alloc_ephemeral_port();
        let udp_sock = {
            let mut st = self.stack.borrow_mut();
            MetalUdpSocket::bind(st.sockets_mut(), local_port, 4, 2).map_err(|err| {
                HttpClientError::DnsFailed(format!("failed to bind ephemeral UDP socket: {err:?}"))
            })?
        };
        let mut udp_sock = udp_sock;
        let _guard = SocketRemoveGuard {
            stack: Rc::clone(&self.stack),
            handle: udp_sock.handle(),
            abort_tcp: false,
        };

        let dest = IpEndpoint::new(IpAddress::Ipv4(dns_server), DNS_PORT);
        let mut next_send_ns = 0u64;
        let retry_ns = u64::try_from(DNS_RETRY_INTERVAL.as_nanos()).unwrap_or(250_000_000);

        loop {
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(HttpClientError::Timeout);
            }

            let answer = {
                let mut st = self.stack.borrow_mut();
                if cur >= next_send_ns {
                    let _ = udp_sock.try_send(st.sockets_mut(), dest, &query);
                    next_send_ns = cur.saturating_add(retry_ns);
                }
                st.poll();
                let mut found: Option<Result<DnsAnswer, HttpClientError>> = None;
                while let Some(res) =
                    udp_sock.try_recv_in_place(st.sockets_mut(), |payload, remote| {
                        if remote.port != DNS_PORT {
                            return None;
                        }
                        match decode_dns_a_response(payload, tx_id) {
                            Ok(ans) => Some(Ok(ans)),
                            Err(HttpClientError::DnsFailed(ref m))
                                if m.contains("transaction ID mismatch") =>
                            {
                                None
                            }
                            Err(e) => Some(Err(e)),
                        }
                    })
                {
                    if let Some(decoded) = res {
                        found = Some(decoded);
                        break;
                    }
                }
                st.flush_egress();
                found
            };

            if let Some(res) = answer {
                let ans = res?;
                let ttl_secs = u64::from(ans.ttl_secs).clamp(MIN_DNS_TTL_SECS, MAX_DNS_TTL_SECS);
                let expires_at_ns = now()
                    .as_nanos()
                    .saturating_add(ttl_secs.saturating_mul(1_000_000_000));
                let mut st = self.state.borrow_mut();
                if st.dns_cache.len() >= MAX_DNS_CACHE_ENTRIES {
                    st.dns_cache.clear();
                }
                st.dns_cache.insert(
                    lower,
                    DnsCacheEntry {
                        ip: ans.ip,
                        expires_at_ns,
                    },
                );
                return Ok(ans.ip);
            }

            let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
            sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(2))).await;
        }
    }

    /// Sends one outbound HTTP/1.1 (or TLS 1.3 HTTPS) request without following
    /// redirects, enforcing `req.timeout` and `req.max_response_bytes`.
    pub async fn send(&self, req: MetalHttpRequest) -> Result<MetalHttpResponse, HttpClientError> {
        let parsed = ParsedUrl::parse(&req.url)?;
        let wire_req = encode_http1_request(&req.method, &parsed, &req.headers, &req.body)?;

        let mut tls_session = if parsed.is_https {
            let tls_cfg = self.config.tls_config.as_ref().ok_or_else(|| {
                HttpClientError::TlsError(String::from(
                    "https:// request attempted without a configured TLS ClientConfig",
                ))
            })?;
            let server_name = ServerName::try_from(parsed.host.clone()).map_err(|_| {
                HttpClientError::InvalidUrl(format!("invalid TLS SNI host `{}`", parsed.host))
            })?;
            Some(
                MetalTlsClientSession::new(Arc::clone(tls_cfg), server_name)
                    .map_err(|e| HttpClientError::TlsError(format!("{e}")))?,
            )
        } else {
            None
        };

        let start_ns = now().as_nanos();
        let timeout_ns = u64::try_from(req.timeout.as_nanos()).unwrap_or(u64::MAX);
        let deadline_ns = start_ns.saturating_add(timeout_ns);

        self.wait_for_ipv4(deadline_ns).await?;

        let remote_ip = match parsed.ipv4 {
            Some(ip) => ip,
            None => self.resolve_ipv4(&parsed.host, deadline_ns).await?,
        };

        let local_port = self.alloc_ephemeral_port();
        let handle = {
            let mut st = self.stack.borrow_mut();
            let rx_buf = tcp::SocketBuffer::new(vec![0u8; self.config.tcp_rx_buf_bytes.max(4096)]);
            let tx_buf = tcp::SocketBuffer::new(vec![0u8; self.config.tcp_tx_buf_bytes.max(4096)]);
            let mut sock = tcp::Socket::new(rx_buf, tx_buf);
            configure_low_latency_tcp(&mut sock);
            let h = st.sockets_mut().add(sock);
            let (cx, sockets) = st.context_and_sockets_mut();
            let tcp_sock = sockets.get_mut::<tcp::Socket<'_>>(h);
            if let Err(err) = tcp_sock.connect(
                cx,
                IpEndpoint::new(IpAddress::Ipv4(remote_ip), parsed.port),
                local_port,
            ) {
                let _ = sockets.remove(h);
                return Err(HttpClientError::ConnectFailed(format!(
                    "smoltcp TCP connect error: {err:?}"
                )));
            }
            st.flush_egress();
            h
        };
        let _guard = SocketRemoveGuard {
            stack: Rc::clone(&self.stack),
            handle,
            abort_tcp: true,
        };

        if let Some(ref mut tls) = tls_session {
            tls.queue_plaintext(&wire_req);
        }

        let mut plain_tx_off = 0usize;
        let mut decoder = Http1ResponseDecoder::new(&req.method, req.max_response_bytes);
        let mut tls_plain_scratch = Vec::<u8>::with_capacity(4096);
        let mut io_buf = [0u8; 4096];
        let mut connected_once = false;

        loop {
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(HttpClientError::Timeout);
            }

            enum StepOutcome {
                Continue { made_progress: bool },
                Done(MetalHttpResponse),
            }

            let step: Result<StepOutcome, HttpClientError> = {
                let mut st = self.stack.borrow_mut();
                st.poll();

                let mut made_progress = false;
                let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(handle);
                let tcp_state = sock.state();
                if matches!(
                    tcp_state,
                    TcpState::Established | TcpState::CloseWait | TcpState::FinWait1
                ) {
                    connected_once = true;
                }

                let mut peer_eof = false;
                let mut result: Option<Result<StepOutcome, HttpClientError>> = None;

                if let Some(ref mut tls) = tls_session {
                    if sock.can_recv() {
                        loop {
                            let cap = tls.rx_capacity_remaining().min(io_buf.len());
                            if cap == 0 {
                                break;
                            }
                            match sock.recv_slice(&mut io_buf[..cap]) {
                                Ok(0) => break,
                                Ok(n) => {
                                    made_progress = true;
                                    tls.feed_ciphertext(&io_buf[..n]);
                                    tls_plain_scratch.clear();
                                    match tls.poll(&mut tls_plain_scratch) {
                                        Ok(poll_st) => {
                                            if !tls_plain_scratch.is_empty() {
                                                match decoder.feed(&tls_plain_scratch) {
                                                    Ok(true) => {
                                                        tls.queue_close_notify();
                                                        let _ = tls.poll(&mut tls_plain_scratch);
                                                        if sock.can_send() {
                                                            while !tls
                                                                .pending_ciphertext()
                                                                .is_empty()
                                                            {
                                                                match sock.send_slice(
                                                                    tls.pending_ciphertext(),
                                                                ) {
                                                                    Ok(0) | Err(_) => break,
                                                                    Ok(n) => {
                                                                        tls.consume_ciphertext(n)
                                                                    }
                                                                }
                                                            }
                                                        }
                                                        sock.close();
                                                        result = Some(
                                                            decoder
                                                                .take_response()
                                                                .map(StepOutcome::Done),
                                                        );
                                                        break;
                                                    }
                                                    Ok(false) => {}
                                                    Err(e) => {
                                                        result = Some(Err(e));
                                                        break;
                                                    }
                                                }
                                            }
                                            if poll_st.peer_closed || poll_st.closed {
                                                peer_eof = true;
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            result = Some(Err(HttpClientError::TlsError(format!(
                                                "{e}"
                                            ))));
                                            break;
                                        }
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }

                    if result.is_none() && !peer_eof && connected_once {
                        tls_plain_scratch.clear();
                        match tls.poll(&mut tls_plain_scratch) {
                            Ok(poll_st) => {
                                if !tls_plain_scratch.is_empty() {
                                    made_progress = true;
                                    match decoder.feed(&tls_plain_scratch) {
                                        Ok(true) => {
                                            tls.queue_close_notify();
                                            let _ = tls.poll(&mut tls_plain_scratch);
                                            if sock.can_send() {
                                                while !tls.pending_ciphertext().is_empty() {
                                                    match sock.send_slice(tls.pending_ciphertext())
                                                    {
                                                        Ok(0) | Err(_) => break,
                                                        Ok(n) => tls.consume_ciphertext(n),
                                                    }
                                                }
                                            }
                                            sock.close();
                                            result = Some(
                                                decoder.take_response().map(StepOutcome::Done),
                                            );
                                        }
                                        Ok(false) => {}
                                        Err(e) => {
                                            result = Some(Err(e));
                                        }
                                    }
                                }
                                if poll_st.peer_closed || poll_st.closed {
                                    peer_eof = true;
                                }
                            }
                            Err(e) => {
                                result = Some(Err(HttpClientError::TlsError(format!("{e}"))));
                            }
                        }
                    }

                    if result.is_none() && sock.can_send() {
                        while !tls.pending_ciphertext().is_empty() {
                            match sock.send_slice(tls.pending_ciphertext()) {
                                Ok(0) => break,
                                Ok(n) => {
                                    made_progress = true;
                                    tls.consume_ciphertext(n);
                                }
                                Err(_) => break,
                            }
                        }
                    }
                } else {
                    if sock.can_send() && plain_tx_off < wire_req.len() {
                        while plain_tx_off < wire_req.len() {
                            match sock.send_slice(&wire_req[plain_tx_off..]) {
                                Ok(0) => break,
                                Ok(n) => {
                                    made_progress = true;
                                    plain_tx_off += n;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    if sock.can_recv() {
                        loop {
                            match sock.recv_slice(&mut io_buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    made_progress = true;
                                    match decoder.feed(&io_buf[..n]) {
                                        Ok(true) => {
                                            sock.close();
                                            result = Some(
                                                decoder.take_response().map(StepOutcome::Done),
                                            );
                                            break;
                                        }
                                        Ok(false) => {}
                                        Err(e) => {
                                            result = Some(Err(e));
                                            break;
                                        }
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                }

                let state_after = sock.state();
                if result.is_none()
                    && (peer_eof
                        || matches!(
                            state_after,
                            TcpState::CloseWait
                                | TcpState::Closed
                                | TcpState::TimeWait
                                | TcpState::Closing
                                | TcpState::LastAck
                        ))
                {
                    if !connected_once && state_after == TcpState::Closed {
                        result = Some(Err(HttpClientError::ConnectFailed(format!(
                            "TCP connection to {}:{} refused or reset",
                            remote_ip, parsed.port
                        ))));
                    } else if !sock.can_recv() {
                        sock.close();
                        result = Some(decoder.finish_eof().map(StepOutcome::Done));
                    }
                }

                st.flush_egress();
                result.unwrap_or(Ok(StepOutcome::Continue { made_progress }))
            };

            match step? {
                StepOutcome::Done(resp) => return Ok(resp),
                StepOutcome::Continue { made_progress } => {
                    if made_progress {
                        yield_now().await;
                    } else {
                        let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
                        sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(1))).await;
                    }
                }
            }
        }
    }
}
