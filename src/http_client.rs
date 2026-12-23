//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` outbound HTTP/1.1,
//! TLS 1.3 HTTPS, and RFC 1035 UDP DNS A-record client over [`MetalNetStack`],
//! [`MetalDnsResolver`], and [`MetalClientStream`].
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
    collections::BTreeMap,
    format,
    rc::Rc,
    string::{String, ToString},
    sync::Arc,
    vec::Vec,
};
use core::{
    cell::RefCell,
    fmt,
    sync::atomic::{AtomicI64, Ordering},
    time::Duration,
};

use glommio_metal_runtime::{current_executor_id, now};
use http1_core::Http1Error;
pub use http1_core::parse_http_date_unix_secs;
use rustls::{ClientConfig, time_provider::TimeProvider};
use rustls_pki_types::{ServerName, UnixTime};
use smoltcp::wire::{IpAddress, Ipv4Address, Ipv6Address};

use crate::{
    net_stack::MetalNetStack,
    tcp_client::{
        AWS_VPC_DNS_SERVER, MetalClientStream, MetalDnsResolver, MetalNetError, MetalTcpStream,
        decode_dns_a_answer, encode_dns_query_bytes, parse_ipv6_address,
    },
};

/// Maximum HTTP response header section size permitted (`64 KiB`).
pub const MAX_HTTP_RESPONSE_HEADER_BYTES: usize = http1_core::DEFAULT_MAX_HEADER_BYTES;

/// Default per-connection TCP receive buffer size (`64 KiB`).
pub const DEFAULT_HTTP_CLIENT_TCP_RX_BYTES: usize = 64 * 1024;

/// Default per-connection TCP transmit buffer size (`64 KiB`).
pub const DEFAULT_HTTP_CLIENT_TCP_TX_BYTES: usize = 64 * 1024;

/// Link-local AWS AmazonProvidedDNS IPv4 address reachable from EC2 VPC instances.
pub const AWS_VPC_LINK_LOCAL_DNS: Ipv4Address = AWS_VPC_DNS_SERVER;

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

fn map_http1_error(err: Http1Error) -> HttpClientError {
    match err {
        Http1Error::InvalidUrl(msg) => HttpClientError::InvalidUrl(msg),
        Http1Error::InvalidRequest(msg) => HttpClientError::InvalidRequest(msg),
        Http1Error::HeaderTooLarge { .. } | Http1Error::BodyTooLarge { .. } => {
            HttpClientError::ResponseTooLarge(err.to_string())
        }
        Http1Error::Malformed(msg) => HttpClientError::MalformedResponse(msg),
        Http1Error::Incomplete => HttpClientError::MalformedResponse(String::from(
            "peer closed connection before HTTP response completed",
        )),
    }
}

// ---------------------------------------------------------------------------
// URL Parser (Delegated to `http1-core`, Preserving S3 Dot Segments Verbatim)
// ---------------------------------------------------------------------------

/// Parsed `http://` or `https://` target URL for the dual-stack IPv4/IPv6 metal stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedUrl {
    /// `true` for `https://`, `false` for `http://`.
    pub is_https: bool,
    /// Lowercase ASCII host (IPv4 literal, unbracketed IPv6 literal, or DNS hostname).
    pub host: String,
    /// Parsed IPv4 address if `host` is a dotted-quad literal.
    pub ipv4: Option<Ipv4Address>,
    /// Parsed IPv6 address if `host` was a bracketed IPv6 literal.
    pub ipv6: Option<Ipv6Address>,
    /// Target TCP port (`80` / `443` by default).
    pub port: u16,
    /// Canonical `Host` header value (omitting default port `80` / `443`).
    pub host_header: String,
    /// Exact origin-form request target (`path` + optional `?query`), preserving
    /// dot segments verbatim for S3 SigV4 compatibility.
    pub target: String,
}

impl ParsedUrl {
    /// Parses and validates an IPv4/IPv6/DNS `http://` or `https://` URL via [`http1_core::ParsedUrl`].
    pub fn parse(raw: &str) -> Result<Self, HttpClientError> {
        let core = http1_core::ParsedUrl::parse(raw).map_err(map_http1_error)?;
        let ipv6 = if core.is_ipv6 {
            Some(parse_ipv6_address(&core.host).ok_or_else(|| {
                HttpClientError::InvalidUrl(format!("invalid IPv6 literal `{}`", core.host))
            })?)
        } else {
            None
        };
        Ok(Self {
            is_https: core.is_https,
            host: core.host,
            ipv4: core.ipv4.map(Ipv4Address::from_octets),
            ipv6,
            port: core.port,
            host_header: core.host_header,
            target: core.target,
        })
    }

    /// Returns the parsed literal IPv4 or IPv6 address, if the URL host is an IP literal.
    #[inline]
    #[must_use]
    pub const fn ip(&self) -> Option<IpAddress> {
        if let Some(v4) = self.ipv4 {
            Some(IpAddress::Ipv4(v4))
        } else if let Some(v6) = self.ipv6 {
            Some(IpAddress::Ipv6(v6))
        } else {
            None
        }
    }

    fn to_core(&self) -> http1_core::ParsedUrl {
        http1_core::ParsedUrl {
            is_https: self.is_https,
            host: self.host.clone(),
            ipv4: self.ipv4.map(|ip| ip.octets()),
            is_ipv6: self.ipv6.is_some(),
            port: self.port,
            host_header: self.host_header.clone(),
            authority: self.host_header.clone(),
            target: self.target.clone(),
        }
    }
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

/// Serializes an outbound HTTP/1.1 request to wire bytes via [`http1_core::encode_request`].
pub fn encode_http1_request(
    method: &str,
    parsed: &ParsedUrl,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Vec<u8>, HttpClientError> {
    http1_core::encode_request(method, &parsed.to_core(), headers, body).map_err(map_http1_error)
}

/// Incremental, bounded HTTP/1.1 wire response parser delegating to
/// [`http1_core::Http1ResponseDecoder`].
#[derive(Debug)]
pub struct Http1ResponseDecoder {
    inner: http1_core::Http1ResponseDecoder,
}

impl Http1ResponseDecoder {
    /// Creates a new decoder for a request with HTTP `method` and hard
    /// `max_body_bytes` response payload ceiling.
    #[must_use]
    pub fn new(method: &str, max_body_bytes: usize) -> Self {
        Self {
            inner: http1_core::Http1ResponseDecoder::new(method, max_body_bytes)
                .with_max_header_bytes(MAX_HTTP_RESPONSE_HEADER_BYTES),
        }
    }

    /// Returns `true` once the complete response (headers and body) has been decoded.
    #[inline]
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Feeds raw plaintext response bytes into the decoder. Returns `Ok(true)`
    /// once the complete response is ready to extract via [`Self::into_response`].
    pub fn feed(&mut self, bytes: &[u8]) -> Result<bool, HttpClientError> {
        self.inner.feed(bytes).map_err(map_http1_error)
    }

    /// Signals transport EOF (TCP FIN or TLS `close_notify`) and extracts the
    /// finalized [`MetalHttpResponse`] if framing is complete or close-delimited.
    pub fn finish_eof(&mut self) -> Result<MetalHttpResponse, HttpClientError> {
        let resp = self.inner.finish_eof().map_err(map_http1_error)?;
        Ok(MetalHttpResponse {
            status: resp.status,
            headers: resp.headers,
            body: resp.body,
        })
    }

    /// Extracts the decoded [`MetalHttpResponse`] from a completed decoder.
    pub fn take_response(&mut self) -> Result<MetalHttpResponse, HttpClientError> {
        let resp = self.inner.take_response().map_err(map_http1_error)?;
        Ok(MetalHttpResponse {
            status: resp.status,
            headers: resp.headers,
            body: resp.body,
        })
    }

    /// Consumes a completed decoder and returns the decoded [`MetalHttpResponse`].
    pub fn into_response(mut self) -> Result<MetalHttpResponse, HttpClientError> {
        self.take_response()
    }
}

// ---------------------------------------------------------------------------
// RFC 1035 UDP DNS A-Record Codec (delegated to `tcp_client`)
// ---------------------------------------------------------------------------

fn map_metal_net_err(err: MetalNetError) -> HttpClientError {
    match err {
        MetalNetError::DnsFailed(msg) => HttpClientError::DnsFailed(msg),
        MetalNetError::ConnectFailed(msg) => HttpClientError::ConnectFailed(msg),
        MetalNetError::TlsError(msg) => HttpClientError::TlsError(msg),
        MetalNetError::Timeout => HttpClientError::Timeout,
        MetalNetError::UnexpectedEof => {
            HttpClientError::MalformedResponse(String::from("unexpected EOF from remote peer"))
        }
        MetalNetError::Closed => HttpClientError::Io(String::from("stream closed")),
        MetalNetError::Io(msg) => HttpClientError::Io(msg),
    }
}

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
    encode_dns_query_bytes(host, tx_id).map_err(map_metal_net_err)
}

/// Decodes a UDP RFC 1035 DNS response matching `expected_tx_id`, returning the
/// first `IN A` IPv4 answer and its TTL.
pub fn decode_dns_a_response(
    pkt: &[u8],
    expected_tx_id: u16,
) -> Result<DnsAnswer, HttpClientError> {
    decode_dns_a_answer(pkt, expected_tx_id)
        .map(|(ip, ttl_secs)| DnsAnswer { ip, ttl_secs })
        .map_err(map_metal_net_err)
}

// ---------------------------------------------------------------------------
// Async Bare-Metal HTTP/1.1 + TLS 1.3 Client over `MetalDnsResolver` & `MetalClientStream`
// ---------------------------------------------------------------------------

/// Configuration for [`MetalHttpClient`].
#[derive(Clone)]
pub struct MetalHttpClientConfig {
    /// Optional TLS 1.3 [`ClientConfig`] required for `https://` endpoints.
    ///
    /// Build via [`crate::build_tls13_client_config_webpki`] (for AWS S3 /
    /// public HTTPS), [`crate::build_tls13_client_config_with_roots`], or
    /// [`crate::build_tls13_mtls_client_config`] (for private Ed25519 mTLS CAs).
    pub tls_config: Option<Arc<ClientConfig>>,
    /// Optional explicit TLS SNI [`ServerName`] overriding the URL host during
    /// certificate verification (enables encrypted mTLS VPC forwarding to
    /// dynamic IP literals using a shared cluster DNS SAN).
    pub tls_server_name_override: Option<ServerName<'static>>,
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
            tls_server_name_override: None,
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
            .field("tls_server_name_override", &self.tls_server_name_override)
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

    /// Overrides the TLS SNI [`ServerName`] verified on outbound `https://` requests.
    #[must_use]
    pub fn with_tls_server_name(mut self, server_name: ServerName<'static>) -> Self {
        self.tls_server_name_override = Some(server_name);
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

fn remaining_timeout(deadline_ns: u64) -> Result<Duration, HttpClientError> {
    let cur = now().as_nanos();
    if cur >= deadline_ns {
        return Err(HttpClientError::Timeout);
    }
    Ok(Duration::from_nanos(deadline_ns - cur))
}

/// Core-local (`!Send`) pure-Rust `#![no_std]` HTTP/1.1 + TLS 1.3 outbound
/// client backed by a shared [`MetalNetStack`], composing [`MetalDnsResolver`]
/// and [`MetalClientStream`].
///
/// Cloning is cheap (bumps `Rc` refcounts) and shares the same network stack,
/// ephemeral port counter, and TTL-bounded DNS cache. Never holds a `RefMut`
/// borrow across any `.await` point so inbound server tasks and concurrent
/// outbound requests coexist safely on the same core.
#[derive(Clone)]
pub struct MetalHttpClient {
    resolver: MetalDnsResolver,
    config: MetalHttpClientConfig,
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
        let resolver = MetalDnsResolver::new(stack, config.dns_server);
        Self { resolver, config }
    }

    /// Borrows the underlying shared [`MetalNetStack`] handle.
    #[inline]
    #[must_use]
    pub const fn stack(&self) -> &Rc<RefCell<MetalNetStack<'static>>> {
        self.resolver.stack()
    }

    /// Borrows the underlying [`MetalDnsResolver`].
    #[inline]
    #[must_use]
    pub const fn resolver(&self) -> &MetalDnsResolver {
        &self.resolver
    }

    /// Inserts a static hostname-to-IPv4 mapping into the client's DNS cache
    /// for `ttl` (useful for tests or air-gapped cluster peers).
    pub fn insert_dns_override(&self, host: &str, ip: Ipv4Address, ttl: Duration) {
        self.resolver.insert_override(host, ip, ttl);
    }

    /// Resolves `host` to an IPv4 address using literal parsing, the client's
    /// TTL cache, or an RFC 1035 UDP A-record query over [`MetalNetStack`].
    pub async fn resolve_ipv4(
        &self,
        host: &str,
        deadline_ns: u64,
    ) -> Result<Ipv4Address, HttpClientError> {
        let rem = remaining_timeout(deadline_ns)?;
        self.resolver
            .resolve_ipv4(host, rem)
            .await
            .map_err(map_metal_net_err)
    }

    /// Sends one outbound HTTP/1.1 (or TLS 1.3 HTTPS) request without following
    /// redirects, enforcing `req.timeout` and `req.max_response_bytes`.
    pub async fn send(&self, req: MetalHttpRequest) -> Result<MetalHttpResponse, HttpClientError> {
        let parsed = ParsedUrl::parse(&req.url)?;
        let wire_req = encode_http1_request(&req.method, &parsed, &req.headers, &req.body)?;

        let tls_sni = if parsed.is_https {
            let tls_cfg = self.config.tls_config.as_ref().ok_or_else(|| {
                HttpClientError::TlsError(String::from(
                    "https:// request attempted without a configured TLS ClientConfig",
                ))
            })?;
            let server_name = match &self.config.tls_server_name_override {
                Some(sni) => sni.clone(),
                None => ServerName::try_from(parsed.host.clone()).map_err(|_| {
                    HttpClientError::InvalidUrl(format!("invalid TLS SNI host `{}`", parsed.host))
                })?,
            };
            Some((Arc::clone(tls_cfg), server_name))
        } else {
            None
        };

        let start_ns = now().as_nanos();
        let timeout_ns = u64::try_from(req.timeout.as_nanos()).unwrap_or(u64::MAX);
        let deadline_ns = start_ns.saturating_add(timeout_ns);

        let remote_ip = match parsed.ip() {
            Some(ip) => ip,
            None => self
                .resolver
                .resolve_ip(&parsed.host, remaining_timeout(deadline_ns)?)
                .await
                .map_err(map_metal_net_err)?,
        };

        let local_port = self.resolver.alloc_ephemeral_port();
        let tcp = MetalTcpStream::connect_ip(
            Rc::clone(self.resolver.stack()),
            remote_ip,
            parsed.port,
            local_port,
            self.config.tcp_rx_buf_bytes,
            self.config.tcp_tx_buf_bytes,
            remaining_timeout(deadline_ns)?,
        )
        .await
        .map_err(map_metal_net_err)?;

        let mut stream = if let Some((tls_cfg, server_name)) = tls_sni {
            MetalClientStream::Plain(tcp)
                .upgrade_tls(tls_cfg, server_name, remaining_timeout(deadline_ns)?)
                .await
                .map_err(map_metal_net_err)?
        } else {
            MetalClientStream::Plain(tcp)
        };

        stream
            .write_all(&wire_req, Some(remaining_timeout(deadline_ns)?))
            .await
            .map_err(map_metal_net_err)?;

        let mut decoder = Http1ResponseDecoder::new(&req.method, req.max_response_bytes);
        let mut io_buf = [0u8; 4096];
        loop {
            let n = stream
                .read(&mut io_buf, Some(remaining_timeout(deadline_ns)?))
                .await
                .map_err(map_metal_net_err)?;
            if n == 0 {
                stream.close();
                return decoder.finish_eof();
            }
            if decoder.feed(&io_buf[..n])? {
                stream.close();
                return decoder.into_response();
            }
        }
    }
}
