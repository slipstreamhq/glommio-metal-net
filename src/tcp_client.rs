//! Reusable `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` outbound TCP,
//! TLS 1.3 client stream (supporting both direct TLS and STARTTLS upgrades such
//! as PostgreSQL `SSLRequest`), and UDP DNS A-record resolver over
//! [`MetalNetStack`].
//!
//! Designed as the shared Layer 3 transport foundation for outbound bare-metal
//! protocols (PostgreSQL, HTTP/HTTPS, S3, Kafka, Redis, gRPC) without coupling
//! callers to HTTP or cluster internals:
//! - Never holds a `RefCell` borrow across `.await` points.
//! - Removes temporary `smoltcp` sockets via RAII `Drop` guards even on future
//!   cancellation.
//! - Allocates ephemeral ports in `49_152..=65_535` to align automatically with
//!   Layer 3 [`crate::RssSteerConfig::default_client_steering`].

#![forbid(unsafe_code)]

use alloc::{format, rc::Rc, string::String, vec, vec::Vec};
#[cfg(feature = "tls-client")]
use alloc::{boxed::Box, sync::Arc};
use core::{cell::RefCell, fmt, time::Duration};

use dns_core::{
    DnsCache, DnsCacheConfig, DnsCacheLookup, DnsClass, DnsError, DnsRecordData, RecordType,
    ResponseCode, decode_response as dns_decode_response, encode_query as dns_encode_query,
};
use glommio_metal_runtime::{now, sleep, yield_now};
#[cfg(feature = "tls-client")]
use rustls::ClientConfig;
#[cfg(feature = "tls-client")]
use rustls_pki_types::ServerName;
use smoltcp::{
    iface::SocketHandle,
    socket::tcp::{self, State as TcpState},
    wire::{IpAddress, IpEndpoint, Ipv4Address, Ipv6Address},
};

use crate::net_stack::{MetalNetStack, MetalUdpSocket, configure_low_latency_tcp};
#[cfg(feature = "tls-client")]
use crate::tls::{MetalTlsClientSession, fill_metal_random};

/// Link-local AWS AmazonProvidedDNS IPv4 address reachable from EC2 VPC instances.
pub const AWS_VPC_DNS_SERVER: Ipv4Address = Ipv4Address::new(169, 254, 169, 253);

/// Default per-connection outbound TCP receive buffer size (`64 KiB`).
pub const DEFAULT_TCP_CLIENT_RX_BYTES: usize = 64 * 1024;

/// Default per-connection outbound TCP transmit buffer size (`64 KiB`).
pub const DEFAULT_TCP_CLIENT_TX_BYTES: usize = 64 * 1024;

const DNS_PORT: u16 = 53;
const DNS_RETRY_INTERVAL: Duration = Duration::from_millis(250);
const MIN_DNS_TTL_SECS: u32 = 10;
const MAX_DNS_TTL_SECS: u32 = 300;
const MAX_DNS_CACHE_ENTRIES: usize = 128;

/// Errors returned by [`MetalTcpStream`], [`MetalTlsClientStream`], and [`MetalDnsResolver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalNetError {
    /// DNS resolution failed or hostname was invalid.
    DnsFailed(String),
    /// Outbound TCP connect failed or was refused/reset by the peer.
    ConnectFailed(String),
    /// TLS 1.3 configuration, certificate verification, or record error.
    TlsError(String),
    /// Operation exceeded its configured timeout budget.
    Timeout,
    /// Peer closed the connection before the expected bytes arrived.
    UnexpectedEof,
    /// Attempted I/O on a closed or aborted stream.
    Closed,
    /// Generic transport I/O error.
    Io(String),
}

impl fmt::Display for MetalNetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DnsFailed(msg) => write!(f, "DNS resolution failed: {msg}"),
            Self::ConnectFailed(msg) => write!(f, "TCP connect failed: {msg}"),
            Self::TlsError(msg) => write!(f, "TLS 1.3 error: {msg}"),
            Self::Timeout => f.write_str("network operation timed out"),
            Self::UnexpectedEof => f.write_str("unexpected EOF from remote peer"),
            Self::Closed => f.write_str("stream closed"),
            Self::Io(msg) => write!(f, "network I/O error: {msg}"),
        }
    }
}

impl core::error::Error for MetalNetError {}

/// Parses a strict dotted-quad IPv4 literal (`"10.0.42.1"`) without leading-zero ambiguity.
#[must_use]
pub fn parse_ipv4_address(host: &str) -> Option<Ipv4Address> {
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

/// Parses an RFC 4291 IPv6 literal (with optional surrounding `[` `]` brackets).
#[must_use]
pub fn parse_ipv6_address(host: &str) -> Option<Ipv6Address> {
    let trimmed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    let parsed: core::net::Ipv6Addr = trimmed.parse().ok()?;
    Some(Ipv6Address::from_octets(parsed.octets()))
}

/// Parses either a strict dotted-quad IPv4 literal or an IPv6 literal.
#[must_use]
pub fn parse_ip_address(host: &str) -> Option<IpAddress> {
    if let Some(v4) = parse_ipv4_address(host) {
        return Some(IpAddress::Ipv4(v4));
    }
    parse_ipv6_address(host).map(IpAddress::Ipv6)
}

pub(crate) fn encode_dns_query_bytes(host: &str, tx_id: u16) -> Result<Vec<u8>, MetalNetError> {
    dns_encode_query(tx_id, host, RecordType::A)
        .map_err(|err| MetalNetError::DnsFailed(format!("{err}")))
}

/// Encodes an RFC 3596 DNS `AAAA` (`QTYPE = 28`) query packet via [`dns_core`].
pub fn encode_dns_aaaa_query_bytes(host: &str, tx_id: u16) -> Result<Vec<u8>, MetalNetError> {
    dns_encode_query(tx_id, host, RecordType::Aaaa)
        .map_err(|err| MetalNetError::DnsFailed(format!("{err}")))
}

pub(crate) fn decode_dns_a_answer(
    pkt: &[u8],
    expected_tx_id: u16,
) -> Result<(Ipv4Address, u32), MetalNetError> {
    let msg = dns_decode_response(pkt, expected_tx_id)
        .map_err(|err| MetalNetError::DnsFailed(format!("{err}")))?;
    if msg.header.truncated {
        return Err(MetalNetError::DnsFailed(String::from(
            "DNS response truncated (TC=1)",
        )));
    }
    for rr in &msg.answers {
        if rr.rclass == DnsClass::In
            && let DnsRecordData::A(octets) = rr.data
        {
            return Ok((Ipv4Address::from_octets(octets), rr.ttl));
        }
    }
    Err(MetalNetError::DnsFailed(String::from(
        "DNS response contained no IPv4 A record",
    )))
}

/// Decodes the first RFC 3596 IPv6 `AAAA` (`RTYPE = 28`) answer record and its
/// TTL from a raw UDP DNS response packet via [`dns_core`].
pub fn decode_dns_aaaa_answer(
    pkt: &[u8],
    expected_tx_id: u16,
) -> Result<(Ipv6Address, u32), MetalNetError> {
    let msg = dns_decode_response(pkt, expected_tx_id)
        .map_err(|err| MetalNetError::DnsFailed(format!("{err}")))?;
    if msg.header.truncated {
        return Err(MetalNetError::DnsFailed(String::from(
            "DNS response truncated (TC=1)",
        )));
    }
    for rr in &msg.answers {
        if rr.rclass == DnsClass::In
            && let DnsRecordData::Aaaa(octets) = rr.data
        {
            return Ok((Ipv6Address::from_octets(octets), rr.ttl));
        }
    }
    Err(MetalNetError::DnsFailed(String::from(
        "DNS response contained no IPv6 AAAA record",
    )))
}

struct ResolverState {
    port_start: u16,
    port_end: u16,
    next_ephemeral_port: u16,
    next_tx_id: u16,
    dns_cache: DnsCache,
}

struct UdpRemoveGuard {
    stack: Rc<RefCell<MetalNetStack<'static>>>,
    handle: SocketHandle,
}

impl Drop for UdpRemoveGuard {
    fn drop(&mut self) {
        if let Ok(mut st) = self.stack.try_borrow_mut() {
            let _ = st.sockets_mut().remove(self.handle);
        }
    }
}

/// Core-local (`!Send`) IPv4 DNS A-record resolver and ephemeral port allocator
/// sharing a [`MetalNetStack`].
///
/// Ephemeral ports are always allocated in `49_152..=65_535`, matching
/// [`crate::RssSteerConfig::default_client_steering`].
#[derive(Clone)]
pub struct MetalDnsResolver {
    stack: Rc<RefCell<MetalNetStack<'static>>>,
    dns_server: Option<Ipv4Address>,
    state: Rc<RefCell<ResolverState>>,
}

impl fmt::Debug for MetalDnsResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDnsResolver")
            .field("dns_server", &self.dns_server)
            .finish_non_exhaustive()
    }
}

impl MetalDnsResolver {
    /// Creates a new [`MetalDnsResolver`] over `stack` with an optional
    /// explicit IPv4 `dns_server` (defaulting to DHCPv4 DNS or `169.254.169.253`),
    /// automatically inheriting `stack.ephemeral_port_range()` so per-core RSS
    /// ephemeral port partitioning works without manual configuration.
    #[must_use]
    pub fn new(stack: Rc<RefCell<MetalNetStack<'static>>>, dns_server: Option<Ipv4Address>) -> Self {
        let range = stack.borrow().ephemeral_port_range();
        Self::with_ephemeral_range(stack, dns_server, range)
    }

    /// Creates a [`MetalDnsResolver`] over `stack` restricted to an explicit
    /// inclusive outbound ephemeral port `range` (`(start, end)`).
    #[must_use]
    pub fn with_ephemeral_range(
        stack: Rc<RefCell<MetalNetStack<'static>>>,
        dns_server: Option<Ipv4Address>,
        range: (u16, u16),
    ) -> Self {
        #[cfg(feature = "tls-client")]
        let seed_u16 = {
            let mut b = [0u8; 2];
            fill_metal_random(&mut b);
            u16::from_le_bytes(b)
        };
        #[cfg(not(feature = "tls-client"))]
        let seed_u16 = (now().as_nanos() & 0xFFFF) as u16;
        let (port_start, port_end) = if range.0 > 0 && range.0 <= range.1 {
            range
        } else {
            (49_152, 65_535)
        };
        let span = usize::from(port_end - port_start) + 1;
        let start_port = port_start + ((usize::from(seed_u16)) % span) as u16;
        Self {
            stack,
            dns_server,
            state: Rc::new(RefCell::new(ResolverState {
                port_start,
                port_end,
                next_ephemeral_port: start_port,
                next_tx_id: seed_u16 ^ 0x5A3C,
                dns_cache: DnsCache::new(DnsCacheConfig {
                    max_entries: MAX_DNS_CACHE_ENTRIES,
                    min_ttl_secs: 1,
                    max_ttl_secs: 86_400,
                    negative_ttl_secs: 30,
                }),
            })),
        }
    }

    /// Inclusive outbound ephemeral port range used by [`Self::alloc_ephemeral_port`].
    #[inline]
    #[must_use]
    pub fn ephemeral_port_range(&self) -> (u16, u16) {
        let st = self.state.borrow();
        (st.port_start, st.port_end)
    }

    /// Borrows the underlying shared [`MetalNetStack`].
    #[inline]
    #[must_use]
    pub const fn stack(&self) -> &Rc<RefCell<MetalNetStack<'static>>> {
        &self.stack
    }

    /// Allocates the next outbound ephemeral port strictly within this
    /// resolver's configured range (default `stack.ephemeral_port_range()`).
    pub fn alloc_ephemeral_port(&self) -> u16 {
        let mut st = self.state.borrow_mut();
        let port = st.next_ephemeral_port;
        st.next_ephemeral_port = if port >= st.port_end {
            st.port_start
        } else {
            port + 1
        };
        port
    }

    /// Inserts a static hostname-to-IPv4 mapping into the TTL cache.
    pub fn insert_override(&self, host: &str, ip: Ipv4Address, ttl: Duration) {
        let ttl_secs = u32::try_from(ttl.as_secs()).unwrap_or(u32::MAX).max(1);
        let now_ns = now().as_nanos();
        self.state.borrow_mut().dns_cache.insert_records(
            host,
            RecordType::A,
            vec![DnsRecordData::A(ip.octets())],
            ttl_secs,
            now_ns,
        );
    }

    /// Inserts a static hostname-to-IPv6 mapping into the TTL cache.
    pub fn insert_override_v6(&self, host: &str, ip: Ipv6Address, ttl: Duration) {
        let ttl_secs = u32::try_from(ttl.as_secs()).unwrap_or(u32::MAX).max(1);
        let now_ns = now().as_nanos();
        self.state.borrow_mut().dns_cache.insert_records(
            host,
            RecordType::Aaaa,
            vec![DnsRecordData::Aaaa(ip.octets())],
            ttl_secs,
            now_ns,
        );
    }

    /// Waits until the shared [`MetalNetStack`] has an active IPv4 lease.
    pub async fn wait_for_ipv4(&self, timeout: Duration) -> Result<(), MetalNetError> {
        let deadline_ns = now()
            .as_nanos()
            .saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));
        self.wait_for_ipv4_deadline(deadline_ns).await
    }

    async fn wait_for_ipv4_deadline(&self, deadline_ns: u64) -> Result<(), MetalNetError> {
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
                return Err(MetalNetError::ConnectFailed(String::from(
                    "network stack did not acquire an IPv4 address before timeout",
                )));
            }
            let rem_ns = deadline_ns.saturating_sub(cur);
            sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(5))).await;
        }
    }

    /// Resolves `host` to an IPv4 address via literal parsing, TTL cache, or
    /// RFC 1035 UDP A-record query within `timeout`.
    pub async fn resolve_ipv4(&self, host: &str, timeout: Duration) -> Result<Ipv4Address, MetalNetError> {
        let lower = host.to_ascii_lowercase();
        if let Some(ip) = parse_ipv4_address(&lower) {
            return Ok(ip);
        }
        let cur_ns = now().as_nanos();
        match self.state.borrow().dns_cache.get(&lower, RecordType::A, cur_ns) {
            DnsCacheLookup::Hit(records) => {
                if let Some(DnsRecordData::A(octets)) = records.first() {
                    return Ok(Ipv4Address::from_octets(*octets));
                }
            }
            DnsCacheLookup::NegativeHit => {
                return Err(MetalNetError::DnsFailed(format!(
                    "negative cached NXDOMAIN for `{lower}`"
                )));
            }
            DnsCacheLookup::Miss => {}
        }

        let deadline_ns = cur_ns.saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));
        self.wait_for_ipv4_deadline(deadline_ns).await?;

        let dns_server = self
            .dns_server
            .or_else(|| self.stack.borrow().dns_server())
            .unwrap_or(AWS_VPC_DNS_SERVER);

        let tx_id = {
            let mut st = self.state.borrow_mut();
            st.next_tx_id = st.next_tx_id.wrapping_add(1).max(1);
            st.next_tx_id
        };
        let query = encode_dns_query_bytes(&lower, tx_id)?;
        let local_port = self.alloc_ephemeral_port();
        let mut udp_sock = {
            let mut st = self.stack.borrow_mut();
            MetalUdpSocket::bind(st.sockets_mut(), local_port, 4, 2).map_err(|err| {
                MetalNetError::DnsFailed(format!("failed to bind ephemeral UDP socket: {err:?}"))
            })?
        };
        let _guard = UdpRemoveGuard {
            stack: Rc::clone(&self.stack),
            handle: udp_sock.handle(),
        };

        let dest = IpEndpoint::new(IpAddress::Ipv4(dns_server), DNS_PORT);
        let mut next_send_ns = 0u64;
        let retry_ns = u64::try_from(DNS_RETRY_INTERVAL.as_nanos()).unwrap_or(250_000_000);

        loop {
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(MetalNetError::Timeout);
            }
            let answer = {
                let mut st = self.stack.borrow_mut();
                if cur >= next_send_ns {
                    let _ = udp_sock.try_send(st.sockets_mut(), dest, &query);
                    next_send_ns = cur.saturating_add(retry_ns);
                }
                st.poll();
                let mut found: Option<Result<(Ipv4Address, u32), (bool, MetalNetError)>> = None;
                while let Some(res) =
                    udp_sock.try_recv_in_place(st.sockets_mut(), |payload, remote| {
                        if remote.port != DNS_PORT {
                            return None;
                        }
                        match dns_decode_response(payload, tx_id) {
                            Err(DnsError::TransactionIdMismatch { .. }) => None,
                            Err(DnsError::ResponseError(ResponseCode::NxDomain)) => {
                                Some(Err((true, MetalNetError::DnsFailed(String::from("NXDOMAIN")))))
                            }
                            Err(err) => {
                                Some(Err((false, MetalNetError::DnsFailed(format!("{err}")))))
                            }
                            Ok(msg) if msg.header.truncated => Some(Err((
                                false,
                                MetalNetError::DnsFailed(String::from(
                                    "DNS response truncated (TC=1)",
                                )),
                            ))),
                            Ok(msg) => {
                                for rr in &msg.answers {
                                    if rr.rclass == DnsClass::In
                                        && let DnsRecordData::A(octets) = rr.data
                                    {
                                        return Some(Ok((Ipv4Address::from_octets(octets), rr.ttl)));
                                    }
                                }
                                Some(Err((
                                    false,
                                    MetalNetError::DnsFailed(String::from(
                                        "DNS response contained no IPv4 A record",
                                    )),
                                )))
                            }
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
                match res {
                    Ok((ip, raw_ttl)) => {
                        let ttl_secs = raw_ttl.clamp(MIN_DNS_TTL_SECS, MAX_DNS_TTL_SECS);
                        self.state.borrow_mut().dns_cache.insert_records(
                            &lower,
                            RecordType::A,
                            vec![DnsRecordData::A(ip.octets())],
                            ttl_secs,
                            now().as_nanos(),
                        );
                        return Ok(ip);
                    }
                    Err((is_nxdomain, err)) => {
                        if is_nxdomain {
                            self.state.borrow_mut().dns_cache.insert_negative(
                                &lower,
                                RecordType::A,
                                now().as_nanos(),
                            );
                        }
                        return Err(err);
                    }
                }
            }

            let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
            sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(2))).await;
        }
    }

    /// Resolves `host` to an IPv6 address via literal parsing, TTL cache, or
    /// RFC 3596 UDP `AAAA` query within `timeout`.
    pub async fn resolve_ipv6(
        &self,
        host: &str,
        timeout: Duration,
    ) -> Result<Ipv6Address, MetalNetError> {
        let lower = host.to_ascii_lowercase();
        if let Some(ip) = parse_ipv6_address(&lower) {
            return Ok(ip);
        }
        let cur_ns = now().as_nanos();
        match self.state.borrow().dns_cache.get(&lower, RecordType::Aaaa, cur_ns) {
            DnsCacheLookup::Hit(records) => {
                if let Some(DnsRecordData::Aaaa(octets)) = records.first() {
                    return Ok(Ipv6Address::from_octets(*octets));
                }
            }
            DnsCacheLookup::NegativeHit => {
                return Err(MetalNetError::DnsFailed(format!(
                    "negative cached NXDOMAIN for `{lower}`"
                )));
            }
            DnsCacheLookup::Miss => {}
        }

        let deadline_ns =
            cur_ns.saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));
        self.wait_for_ipv4_deadline(deadline_ns).await?;

        let dns_server = self
            .dns_server
            .or_else(|| self.stack.borrow().dns_server())
            .unwrap_or(AWS_VPC_DNS_SERVER);

        let tx_id = {
            let mut st = self.state.borrow_mut();
            st.next_tx_id = st.next_tx_id.wrapping_add(1).max(1);
            st.next_tx_id
        };
        let query = encode_dns_aaaa_query_bytes(&lower, tx_id)?;
        let local_port = self.alloc_ephemeral_port();
        let mut udp_sock = {
            let mut st = self.stack.borrow_mut();
            MetalUdpSocket::bind(st.sockets_mut(), local_port, 4, 2).map_err(|err| {
                MetalNetError::DnsFailed(format!("failed to bind ephemeral UDP socket: {err:?}"))
            })?
        };
        let _guard = UdpRemoveGuard {
            stack: Rc::clone(&self.stack),
            handle: udp_sock.handle(),
        };

        let dest = IpEndpoint::new(IpAddress::Ipv4(dns_server), DNS_PORT);
        let mut next_send_ns = 0u64;
        let retry_ns = u64::try_from(DNS_RETRY_INTERVAL.as_nanos()).unwrap_or(250_000_000);

        loop {
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(MetalNetError::Timeout);
            }
            let answer = {
                let mut st = self.stack.borrow_mut();
                if cur >= next_send_ns {
                    let _ = udp_sock.try_send(st.sockets_mut(), dest, &query);
                    next_send_ns = cur.saturating_add(retry_ns);
                }
                st.poll();
                let mut found: Option<Result<(Ipv6Address, u32), (bool, MetalNetError)>> = None;
                while let Some(res) =
                    udp_sock.try_recv_in_place(st.sockets_mut(), |payload, remote| {
                        if remote.port != DNS_PORT {
                            return None;
                        }
                        match dns_decode_response(payload, tx_id) {
                            Err(DnsError::TransactionIdMismatch { .. }) => None,
                            Err(DnsError::ResponseError(ResponseCode::NxDomain)) => {
                                Some(Err((true, MetalNetError::DnsFailed(String::from("NXDOMAIN")))))
                            }
                            Err(err) => {
                                Some(Err((false, MetalNetError::DnsFailed(format!("{err}")))))
                            }
                            Ok(msg) if msg.header.truncated => Some(Err((
                                false,
                                MetalNetError::DnsFailed(String::from(
                                    "DNS response truncated (TC=1)",
                                )),
                            ))),
                            Ok(msg) => {
                                for rr in &msg.answers {
                                    if rr.rclass == DnsClass::In
                                        && let DnsRecordData::Aaaa(octets) = rr.data
                                    {
                                        return Some(Ok((
                                            Ipv6Address::from_octets(octets),
                                            rr.ttl,
                                        )));
                                    }
                                }
                                Some(Err((
                                    false,
                                    MetalNetError::DnsFailed(String::from(
                                        "DNS response contained no IPv6 AAAA record",
                                    )),
                                )))
                            }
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
                match res {
                    Ok((ip, raw_ttl)) => {
                        let ttl_secs = raw_ttl.clamp(MIN_DNS_TTL_SECS, MAX_DNS_TTL_SECS);
                        self.state.borrow_mut().dns_cache.insert_records(
                            &lower,
                            RecordType::Aaaa,
                            vec![DnsRecordData::Aaaa(ip.octets())],
                            ttl_secs,
                            now().as_nanos(),
                        );
                        return Ok(ip);
                    }
                    Err((is_nxdomain, err)) => {
                        if is_nxdomain {
                            self.state.borrow_mut().dns_cache.insert_negative(
                                &lower,
                                RecordType::Aaaa,
                                now().as_nanos(),
                            );
                        }
                        return Err(err);
                    }
                }
            }

            let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
            sleep(Duration::from_nanos(rem_ns).min(Duration::from_millis(2))).await;
        }
    }

    /// Resolves `host` to either an IPv4 or IPv6 [`IpAddress`].
    pub async fn resolve_ip(&self, host: &str, timeout: Duration) -> Result<IpAddress, MetalNetError> {
        if let Some(ip) = parse_ip_address(host) {
            return Ok(ip);
        }
        let start_ns = now().as_nanos();
        let deadline_ns =
            start_ns.saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));
        match self.resolve_ipv4(host, timeout).await {
            Ok(v4) => Ok(IpAddress::Ipv4(v4)),
            Err(v4_err) => {
                let has_v6 = self.stack.borrow().leased_ipv6().is_some();
                let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
                if has_v6 && rem_ns > 0 {
                    self.resolve_ipv6(host, Duration::from_nanos(rem_ns))
                        .await
                        .map(IpAddress::Ipv6)
                        .or(Err(v4_err))
                } else {
                    Err(v4_err)
                }
            }
        }
    }
}

/// Core-local (`!Send`) cancel-safe outbound TCP stream backed by a shared
/// [`MetalNetStack`].
///
/// Automatically aborts and removes its `smoltcp` socket from `SocketSet` on
/// drop. Supports in-place STARTTLS upgrade via [`Self::into_tls`] (for
/// protocols such as PostgreSQL `SSLRequest`).
pub struct MetalTcpStream {
    stack: Rc<RefCell<MetalNetStack<'static>>>,
    handle: SocketHandle,
    remote_addr: IpAddress,
    remote_port: u16,
    local_port: u16,
    closed: bool,
    armed_drop: bool,
}

impl fmt::Debug for MetalTcpStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTcpStream")
            .field("remote_addr", &self.remote_addr)
            .field("remote_port", &self.remote_port)
            .field("local_port", &self.local_port)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl Drop for MetalTcpStream {
    fn drop(&mut self) {
        if !self.armed_drop {
            return;
        }
        if let Ok(mut st) = self.stack.try_borrow_mut() {
            let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.handle);
            sock.abort();
            let _ = st.sockets_mut().remove(self.handle);
            let _ = st.flush_egress();
        }
    }
}

impl MetalTcpStream {
    /// Connects a new outbound TCP stream to IPv4 `remote_ip:remote_port` from
    /// `local_port`, completing the 3-way TCP handshake within `timeout`.
    pub async fn connect(
        stack: Rc<RefCell<MetalNetStack<'static>>>,
        remote_ip: Ipv4Address,
        remote_port: u16,
        local_port: u16,
        rx_buf_bytes: usize,
        tx_buf_bytes: usize,
        timeout: Duration,
    ) -> Result<Self, MetalNetError> {
        Self::connect_ip(
            stack,
            IpAddress::Ipv4(remote_ip),
            remote_port,
            local_port,
            rx_buf_bytes,
            tx_buf_bytes,
            timeout,
        )
        .await
    }

    /// Connects a new outbound dual-stack TCP stream to IPv4 or IPv6
    /// `remote_addr:remote_port` from `local_port` within `timeout`.
    pub async fn connect_ip(
        stack: Rc<RefCell<MetalNetStack<'static>>>,
        remote_addr: IpAddress,
        remote_port: u16,
        local_port: u16,
        rx_buf_bytes: usize,
        tx_buf_bytes: usize,
        timeout: Duration,
    ) -> Result<Self, MetalNetError> {
        let deadline_ns = now()
            .as_nanos()
            .saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));

        loop {
            let ready = {
                let mut st = stack.borrow_mut();
                st.poll();
                match remote_addr {
                    IpAddress::Ipv4(_) => st.leased_ip().is_some(),
                    IpAddress::Ipv6(v6) => {
                        v6.is_unicast_link_local() || st.leased_ipv6().is_some()
                    }
                }
            };
            if ready {
                break;
            }
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(MetalNetError::Timeout);
            }
            let rem = Duration::from_nanos(deadline_ns.saturating_sub(cur));
            sleep(rem.min(Duration::from_millis(2))).await;
        }

        let handle = {
            let mut st = stack.borrow_mut();
            let rx_buf = tcp::SocketBuffer::new(vec![0u8; rx_buf_bytes.max(4096)]);
            let tx_buf = tcp::SocketBuffer::new(vec![0u8; tx_buf_bytes.max(4096)]);
            let mut sock = tcp::Socket::new(rx_buf, tx_buf);
            configure_low_latency_tcp(&mut sock);
            let h = st.sockets_mut().add(sock);
            let (cx, sockets) = st.context_and_sockets_mut();
            let tcp_sock = sockets.get_mut::<tcp::Socket<'_>>(h);
            if let Err(err) =
                tcp_sock.connect(cx, IpEndpoint::new(remote_addr, remote_port), local_port)
            {
                let _ = sockets.remove(h);
                return Err(MetalNetError::ConnectFailed(format!(
                    "smoltcp TCP connect error: {err:?}"
                )));
            }
            st.flush_egress();
            h
        };

        let stream = Self {
            stack: Rc::clone(&stack),
            handle,
            remote_addr,
            remote_port,
            local_port,
            closed: false,
            armed_drop: true,
        };

        loop {
            let state = {
                let mut st = stream.stack.borrow_mut();
                st.poll();
                let s = st.sockets_mut().get_mut::<tcp::Socket<'_>>(stream.handle).state();
                st.flush_egress();
                s
            };
            match state {
                TcpState::Established | TcpState::CloseWait => return Ok(stream),
                TcpState::Closed | TcpState::TimeWait => {
                    return Err(MetalNetError::ConnectFailed(format!(
                        "TCP connection to {remote_addr}:{remote_port} refused or reset"
                    )));
                }
                _ => {}
            }
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(MetalNetError::Timeout);
            }
            let rem = Duration::from_nanos(deadline_ns.saturating_sub(cur));
            sleep(rem.min(Duration::from_millis(1))).await;
        }
    }

    /// Resolves `host` via `resolver` and connects an outbound dual-stack TCP
    /// stream to `host:port` with default `64 KiB` RX/TX buffers.
    pub async fn connect_host(
        resolver: &MetalDnsResolver,
        host: &str,
        port: u16,
        timeout: Duration,
    ) -> Result<Self, MetalNetError> {
        let start_ns = now().as_nanos();
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        let deadline_ns = start_ns.saturating_add(timeout_ns);
        let ip = resolver.resolve_ip(host, timeout).await?;
        let rem_ns = deadline_ns.saturating_sub(now().as_nanos());
        if rem_ns == 0 {
            return Err(MetalNetError::Timeout);
        }
        let local_port = resolver.alloc_ephemeral_port();
        Self::connect_ip(
            Rc::clone(resolver.stack()),
            ip,
            port,
            local_port,
            DEFAULT_TCP_CLIENT_RX_BYTES,
            DEFAULT_TCP_CLIENT_TX_BYTES,
            Duration::from_nanos(rem_ns),
        )
        .await
    }

    /// Remote IPv4 endpoint address (`0.0.0.0` if connected over IPv6; prefer [`Self::remote_addr`]).
    #[inline]
    #[must_use]
    pub const fn remote_ip(&self) -> Ipv4Address {
        match self.remote_addr {
            IpAddress::Ipv4(v4) => v4,
            IpAddress::Ipv6(_) => Ipv4Address::UNSPECIFIED,
        }
    }

    /// Remote IPv4 or IPv6 endpoint address.
    #[inline]
    #[must_use]
    pub const fn remote_addr(&self) -> IpAddress {
        self.remote_addr
    }

    /// Remote TCP port.
    #[inline]
    #[must_use]
    pub const fn remote_port(&self) -> u16 {
        self.remote_port
    }

    /// Local ephemeral TCP port.
    #[inline]
    #[must_use]
    pub const fn local_port(&self) -> u16 {
        self.local_port
    }

    /// Reads up to `buf.len()` bytes from the peer, returning `Ok(0)` on clean
    /// remote EOF (after draining all buffered bytes).
    pub async fn read(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<usize, MetalNetError> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.closed {
            return Err(MetalNetError::Closed);
        }
        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });

        loop {
            let outcome = {
                let mut st = self.stack.borrow_mut();
                st.poll();
                let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.handle);
                let out = if sock.can_recv() {
                    match sock.recv_slice(buf) {
                        Ok(n) if n > 0 => Some(Ok(n)),
                        _ => None,
                    }
                } else {
                    None
                };
                let final_out = match out {
                    Some(r) => Some(r),
                    None => match sock.state() {
                        TcpState::CloseWait
                        | TcpState::Closed
                        | TcpState::TimeWait
                        | TcpState::Closing
                        | TcpState::LastAck => Some(Ok(0)),
                        _ => None,
                    },
                };
                st.flush_egress();
                final_out
            };

            if let Some(res) = outcome {
                return res;
            }
            if let Some(dl) = deadline_ns {
                let cur = now().as_nanos();
                if cur >= dl {
                    return Err(MetalNetError::Timeout);
                }
                let rem = Duration::from_nanos(dl.saturating_sub(cur));
                sleep(rem.min(Duration::from_millis(1))).await;
            } else {
                sleep(Duration::from_millis(1)).await;
            }
        }
    }

    /// Reads exactly `buf.len()` bytes from the peer, returning
    /// [`MetalNetError::UnexpectedEof`] if the peer closes early.
    pub async fn read_exact(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });
        let mut off = 0usize;
        while off < buf.len() {
            let rem = deadline_ns.map(|dl| Duration::from_nanos(dl.saturating_sub(now().as_nanos())));
            if matches!(rem, Some(d) if d.is_zero()) {
                return Err(MetalNetError::Timeout);
            }
            let n = self.read(&mut buf[off..], rem).await?;
            if n == 0 {
                return Err(MetalNetError::UnexpectedEof);
            }
            off += n;
        }
        Ok(())
    }

    /// Writes `data` completely into the TCP transmit ring and flushes egress.
    pub async fn write_all(
        &mut self,
        data: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        if self.closed {
            return Err(MetalNetError::Closed);
        }
        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });
        let mut off = 0usize;

        while off < data.len() {
            let (wrote, dead) = {
                let mut st = self.stack.borrow_mut();
                st.poll();
                let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.handle);
                let mut written = 0usize;
                let mut is_dead = false;
                if sock.can_send() {
                    while off + written < data.len() {
                        match sock.send_slice(&data[off + written..]) {
                            Ok(0) => break,
                            Ok(n) => written += n,
                            Err(_) => {
                                is_dead = true;
                                break;
                            }
                        }
                    }
                } else if matches!(
                    sock.state(),
                    TcpState::Closed
                        | TcpState::Closing
                        | TcpState::FinWait1
                        | TcpState::FinWait2
                        | TcpState::LastAck
                        | TcpState::TimeWait
                ) {
                    is_dead = true;
                }
                st.flush_egress();
                (written, is_dead)
            };

            if dead {
                return Err(MetalNetError::Closed);
            }
            off += wrote;
            if off >= data.len() {
                return Ok(());
            }
            if let Some(dl) = deadline_ns {
                let cur = now().as_nanos();
                if cur >= dl {
                    return Err(MetalNetError::Timeout);
                }
                let rem = Duration::from_nanos(dl.saturating_sub(cur));
                if wrote > 0 {
                    yield_now().await;
                } else {
                    sleep(rem.min(Duration::from_millis(1))).await;
                }
            } else if wrote > 0 {
                yield_now().await;
            } else {
                sleep(Duration::from_millis(1)).await;
            }
        }
        Ok(())
    }

    /// Flushes queued outbound TCP segments onto the NIC TX ring.
    pub fn flush(&mut self) -> Result<(), MetalNetError> {
        if self.closed {
            return Err(MetalNetError::Closed);
        }
        let mut st = self.stack.borrow_mut();
        let _ = st.flush_egress();
        Ok(())
    }

    /// Sends a graceful TCP `FIN` and flushes egress.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Ok(mut st) = self.stack.try_borrow_mut() {
            let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.handle);
            sock.close();
            let _ = st.flush_egress();
        }
    }

    /// Upgrades this established TCP stream in place to a verified TLS 1.3
    /// client session (`MetalTlsClientStream`), completing the TLS handshake
    /// within `timeout`.
    ///
    /// Works both immediately after [`Self::connect`] (direct TLS / HTTPS /
    /// PostgreSQL 17 `sslnegotiation=direct`) and after a plaintext STARTTLS
    /// preamble (such as PostgreSQL `SSLRequest` -> `'S'`).
    #[cfg(feature = "tls-client")]
    pub async fn into_tls(
        self,
        tls_config: Arc<ClientConfig>,
        server_name: ServerName<'static>,
        timeout: Duration,
    ) -> Result<MetalTlsClientStream, MetalNetError> {
        let mut tls_stream = MetalTlsClientStream::new(self, tls_config, server_name)?;
        tls_stream.handshake(timeout).await?;
        Ok(tls_stream)
    }
}

/// Core-local (`!Send`) pure-Rust `#![no_std]` TLS 1.3 client stream over
/// [`MetalTcpStream`] and [`MetalTlsClientSession`].
#[cfg(feature = "tls-client")]
pub struct MetalTlsClientStream {
    tcp: MetalTcpStream,
    tls: MetalTlsClientSession,
    plain_buf: Vec<u8>,
    plain_off: usize,
    peer_eof: bool,
    closed: bool,
}

#[cfg(feature = "tls-client")]
impl fmt::Debug for MetalTlsClientStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTlsClientStream")
            .field("tcp", &self.tcp)
            .field("buffered_plain", &self.plain_buf.len().saturating_sub(self.plain_off))
            .field("peer_eof", &self.peer_eof)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "tls-client")]
impl MetalTlsClientStream {
    fn new(
        tcp: MetalTcpStream,
        tls_config: Arc<ClientConfig>,
        server_name: ServerName<'static>,
    ) -> Result<Self, MetalNetError> {
        let tls = MetalTlsClientSession::new(tls_config, server_name)
            .map_err(|e| MetalNetError::TlsError(format!("{e}")))?;
        Ok(Self {
            tcp,
            tls,
            plain_buf: Vec::with_capacity(4096),
            plain_off: 0,
            peer_eof: false,
            closed: false,
        })
    }

    fn compact_plain_buf(&mut self) {
        if self.plain_off == self.plain_buf.len() {
            self.plain_buf.clear();
            self.plain_off = 0;
        } else if self.plain_off >= 4096 {
            self.plain_buf.drain(..self.plain_off);
            self.plain_off = 0;
        }
    }

    /// Drives one synchronous poll step on `self.tcp`'s socket: reads incoming
    /// TLS records into `self.tls`, runs `self.tls.poll(&mut self.plain_buf)`,
    /// and flushes outgoing ciphertext onto the TCP socket.
    fn drive_step(&mut self) -> Result<(bool, bool), MetalNetError> {
        let mut st = self.tcp.stack.borrow_mut();
        st.poll();
        let sock = st.sockets_mut().get_mut::<tcp::Socket<'_>>(self.tcp.handle);
        let mut made_progress = false;
        let mut io_buf = [0u8; 4096];

        if sock.can_recv() {
            loop {
                let cap = self.tls.rx_capacity_remaining().min(io_buf.len());
                if cap == 0 {
                    break;
                }
                match sock.recv_slice(&mut io_buf[..cap]) {
                    Ok(0) => break,
                    Ok(n) => {
                        made_progress = true;
                        self.tls.feed_ciphertext(&io_buf[..n]);
                        let poll_st = self
                            .tls
                            .poll(&mut self.plain_buf)
                            .map_err(|e| MetalNetError::TlsError(format!("{e}")))?;
                        if poll_st.peer_closed || poll_st.closed {
                            self.peer_eof = true;
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        let poll_st = self
            .tls
            .poll(&mut self.plain_buf)
            .map_err(|e| MetalNetError::TlsError(format!("{e}")))?;
        if poll_st.peer_closed || poll_st.closed {
            self.peer_eof = true;
        }

        if sock.can_send() {
            while !self.tls.pending_ciphertext().is_empty() {
                match sock.send_slice(self.tls.pending_ciphertext()) {
                    Ok(0) => break,
                    Ok(n) => {
                        made_progress = true;
                        self.tls.consume_ciphertext(n);
                    }
                    Err(_) => break,
                }
            }
        }

        if matches!(
            sock.state(),
            TcpState::CloseWait
                | TcpState::Closed
                | TcpState::TimeWait
                | TcpState::Closing
                | TcpState::LastAck
        ) && !sock.can_recv()
        {
            self.peer_eof = true;
        }

        st.flush_egress();
        Ok((made_progress, poll_st.handshake_complete))
    }

    async fn handshake(&mut self, timeout: Duration) -> Result<(), MetalNetError> {
        let deadline_ns = now()
            .as_nanos()
            .saturating_add(u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX));
        loop {
            let (made_progress, complete) = self.drive_step()?;
            if complete && self.tls.pending_ciphertext().is_empty() {
                return Ok(());
            }
            if self.peer_eof && !complete {
                return Err(MetalNetError::UnexpectedEof);
            }
            let cur = now().as_nanos();
            if cur >= deadline_ns {
                return Err(MetalNetError::Timeout);
            }
            if made_progress {
                yield_now().await;
            } else {
                let rem = Duration::from_nanos(deadline_ns.saturating_sub(cur));
                sleep(rem.min(Duration::from_millis(1))).await;
            }
        }
    }

    /// Reads decrypted plaintext bytes into `buf`, returning `Ok(0)` on clean EOF.
    pub async fn read(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<usize, MetalNetError> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.plain_off < self.plain_buf.len() {
            let avail = self.plain_buf.len() - self.plain_off;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.plain_buf[self.plain_off..self.plain_off + n]);
            self.plain_off += n;
            self.compact_plain_buf();
            return Ok(n);
        }
        if self.closed {
            return Err(MetalNetError::Closed);
        }
        if self.peer_eof {
            return Ok(0);
        }

        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });

        loop {
            let (made_progress, _) = self.drive_step()?;
            if self.plain_off < self.plain_buf.len() {
                let avail = self.plain_buf.len() - self.plain_off;
                let n = avail.min(buf.len());
                buf[..n].copy_from_slice(&self.plain_buf[self.plain_off..self.plain_off + n]);
                self.plain_off += n;
                self.compact_plain_buf();
                return Ok(n);
            }
            if self.peer_eof {
                return Ok(0);
            }
            if let Some(dl) = deadline_ns {
                let cur = now().as_nanos();
                if cur >= dl {
                    return Err(MetalNetError::Timeout);
                }
                if made_progress {
                    yield_now().await;
                } else {
                    let rem = Duration::from_nanos(dl.saturating_sub(cur));
                    sleep(rem.min(Duration::from_millis(1))).await;
                }
            } else if made_progress {
                yield_now().await;
            } else {
                sleep(Duration::from_millis(1)).await;
            }
        }
    }

    /// Reads exactly `buf.len()` decrypted bytes, returning [`MetalNetError::UnexpectedEof`]
    /// if the peer closes early.
    pub async fn read_exact(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });
        let mut off = 0usize;
        while off < buf.len() {
            let rem = deadline_ns.map(|dl| Duration::from_nanos(dl.saturating_sub(now().as_nanos())));
            if matches!(rem, Some(d) if d.is_zero()) {
                return Err(MetalNetError::Timeout);
            }
            let n = self.read(&mut buf[off..], rem).await?;
            if n == 0 {
                return Err(MetalNetError::UnexpectedEof);
            }
            off += n;
        }
        Ok(())
    }

    /// Encrypts and writes all of `data` onto the underlying TCP connection.
    pub async fn write_all(
        &mut self,
        data: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        if self.closed {
            return Err(MetalNetError::Closed);
        }
        self.tls.queue_plaintext(data);
        let deadline_ns = timeout.map(|d| {
            now()
                .as_nanos()
                .saturating_add(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        });
        loop {
            let (made_progress, _) = self.drive_step()?;
            if self.tls.tx_flushed() {
                return Ok(());
            }
            if self.peer_eof {
                return Err(MetalNetError::Closed);
            }
            if let Some(dl) = deadline_ns {
                let cur = now().as_nanos();
                if cur >= dl {
                    return Err(MetalNetError::Timeout);
                }
                if made_progress {
                    yield_now().await;
                } else {
                    let rem = Duration::from_nanos(dl.saturating_sub(cur));
                    sleep(rem.min(Duration::from_millis(1))).await;
                }
            } else if made_progress {
                yield_now().await;
            } else {
                sleep(Duration::from_millis(1)).await;
            }
        }
    }

    /// Queues a TLS `close_notify` alert, flushes ciphertext, and closes the TCP socket.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        self.tls.queue_close_notify();
        let _ = self.drive_step();
        self.tcp.close();
    }
}

/// Unified outbound client byte stream supporting plaintext TCP and in-place
/// TLS 1.3 upgrade (`upgrade_tls`).
#[derive(Debug)]
pub enum MetalClientStream {
    /// Plaintext [`MetalTcpStream`].
    Plain(MetalTcpStream),
    /// Encrypted [`MetalTlsClientStream`].
    #[cfg(feature = "tls-client")]
    Tls(Box<MetalTlsClientStream>),
}

impl MetalClientStream {
    /// Returns `true` if this stream is currently encrypted with TLS 1.3.
    #[inline]
    #[must_use]
    pub const fn is_tls(&self) -> bool {
        match self {
            Self::Plain(_) => false,
            #[cfg(feature = "tls-client")]
            Self::Tls(_) => true,
        }
    }

    /// Reads available bytes into `buf`, returning `Ok(0)` on clean EOF.
    pub async fn read(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<usize, MetalNetError> {
        match self {
            Self::Plain(s) => s.read(buf, timeout).await,
            #[cfg(feature = "tls-client")]
            Self::Tls(s) => s.read(buf, timeout).await,
        }
    }

    /// Reads exactly `buf.len()` bytes.
    pub async fn read_exact(
        &mut self,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        match self {
            Self::Plain(s) => s.read_exact(buf, timeout).await,
            #[cfg(feature = "tls-client")]
            Self::Tls(s) => s.read_exact(buf, timeout).await,
        }
    }

    /// Writes all of `data` to the peer.
    pub async fn write_all(
        &mut self,
        data: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(), MetalNetError> {
        match self {
            Self::Plain(s) => s.write_all(data, timeout).await,
            #[cfg(feature = "tls-client")]
            Self::Tls(s) => s.write_all(data, timeout).await,
        }
    }

    /// Closes the stream cleanly.
    pub fn close(&mut self) {
        match self {
            Self::Plain(s) => s.close(),
            #[cfg(feature = "tls-client")]
            Self::Tls(s) => s.close(),
        }
    }

    /// Upgrades a [`Self::Plain`] stream in place to [`Self::Tls`].
    #[cfg(feature = "tls-client")]
    pub async fn upgrade_tls(
        self,
        tls_config: Arc<ClientConfig>,
        server_name: ServerName<'static>,
        timeout: Duration,
    ) -> Result<Self, MetalNetError> {
        match self {
            Self::Plain(tcp) => Ok(Self::Tls(Box::new(
                tcp.into_tls(tls_config, server_name, timeout).await?,
            ))),
            Self::Tls(tls) => Ok(Self::Tls(tls)),
        }
    }
}
