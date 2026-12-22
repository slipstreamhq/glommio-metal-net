//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` reusable Layer 3
//! multi-connection HTTP/1.1 (with persistent Keep-Alive), TLS 1.3 HTTPS, and
//! RFC 6455 WebSocket (`WS`/`WSS`) server over [`smoltcp`] TCP sockets,
//! [`MetalTlsSession`], and [`ws_core`], featuring 64-bit active-slot bitmask
//! scanning, deferred `TimeWait` socket recycling, and Slowloris idle eviction.

#![forbid(unsafe_code)]

use alloc::{string::String, sync::Arc, vec, vec::Vec};
use core::fmt;

use bytes::BytesMut;
use rustls::ServerConfig;
use smoltcp::{
    iface::{SocketHandle, SocketSet},
    socket::tcp::{self, State as TcpState},
};
use ws_core::{
    OPCODE_CLOSE, OPCODE_PING, OPCODE_PONG, OPCODE_TEXT, decode_ws_frame, encode_ws_frame,
    find_http_header_end, validate_client_handshake_headers,
};

use crate::{
    net_stack::{ConnTimeoutConfig, configure_low_latency_tcp},
    tls::MetalTlsSession,
};

/// Formats an unsigned 64-bit integer into `out` in decimal ASCII without
/// invoking `core::fmt` machinery.
#[inline]
pub fn push_u64_ascii_str(out: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(digits) = core::str::from_utf8(&tmp[i..]) {
        out.push_str(digits);
    }
}

/// Parses an integer query parameter `key=N` from `raw_path`, returning
/// `default` if absent or non-numeric.
pub fn parse_query_usize(raw_path: &str, key: &str, default: usize) -> usize {
    let Some((_, qs)) = raw_path.split_once('?') else {
        return default;
    };
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
            && let Ok(n) = v.parse::<usize>()
        {
            return n;
        }
    }
    default
}

/// Configuration for [`MetalHttpWsServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpServerConfig {
    /// Plaintext HTTP/1.1 + WS listening port (default `8080`).
    pub http_port: u16,
    /// TLS 1.3 HTTPS + WSS listening port (default `8443`).
    pub tls_port: u16,
    /// Number of concurrent plaintext TCP listener slots (`http_slots + tls_slots <= 64`).
    pub http_slots: usize,
    /// Number of concurrent TLS 1.3 TCP listener slots (active when `tls_config.is_some()`).
    pub tls_slots: usize,
    /// Per-socket TCP receive buffer size in bytes (default `32 KiB`).
    pub tcp_rx_buf_bytes: usize,
    /// Per-socket TCP transmit buffer size in bytes (default `64 KiB`).
    pub tcp_tx_buf_bytes: usize,
    /// Maximum HTTP request header or body length accepted before `400`/`413` (default `4 KiB`).
    pub max_req_bytes: usize,
    /// Maximum outbound WebSocket frame backlog per client before dropping broadcasts (default `32 KiB`).
    pub max_ws_tx_backlog: usize,
    /// Per-phase TLS/HTTP/WS idle and Slowloris eviction timeouts.
    pub timeouts: ConnTimeoutConfig,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            http_port: 8080,
            tls_port: 8443,
            http_slots: 32,
            tls_slots: 8,
            tcp_rx_buf_bytes: 32_768,
            tcp_tx_buf_bytes: 65_536,
            max_req_bytes: 4096,
            max_ws_tx_backlog: 32_768,
            timeouts: ConnTimeoutConfig::default(),
        }
    }
}

/// Summary returned by [`MetalHttpWsServer::poll`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HttpPollOutcome {
    /// Number of HTTP/HTTPS requests handled during this poll tick.
    pub requests_served: u64,
    /// `true` if at least one connection still has unsent outbound data or
    /// pipelined inbound data requiring another immediate poll pass.
    pub has_pending_work: bool,
}

/// Incoming HTTP/1.1 request passed to [`MetalHttpWsServer::poll`].
#[derive(Debug, Clone, Copy)]
pub struct HttpRequest<'a> {
    /// HTTP method (`GET`, `POST`, etc.).
    pub method: &'a str,
    /// Raw request target including optional query string.
    pub raw_path: &'a str,
    /// Path component before `?`.
    pub path: &'a str,
    /// Full HTTP request header block (including request line, without trailing `\r\n\r\n`).
    pub headers_raw: &'a str,
    /// Raw request body bytes (binary-safe; use [`Self::body_str`] for UTF-8 text).
    pub body: &'a [u8],
    /// Whether the client requested HTTP/1.1 persistent keep-alive.
    pub keep_alive: bool,
    /// `true` when received over TLS 1.3 (`HTTPS`/`WSS`).
    pub is_tls: bool,
    /// Projected total HTTP/HTTPS requests served including this request.
    pub total_requests_now: u64,
    /// Projected total TLS 1.3 requests served including this request.
    pub tls_requests_now: u64,
    /// Current count of evicted idle/Slowloris connections.
    pub timed_out_connections: u64,
    /// Current count of active upgraded WebSocket clients.
    pub ws_clients: usize,
}

impl<'a> HttpRequest<'a> {
    /// Returns [`Self::body`] decoded as UTF-8 if it is valid UTF-8.
    #[inline]
    #[must_use]
    pub fn body_str(&self) -> Option<&'a str> {
        core::str::from_utf8(self.body).ok()
    }
}

/// Generation-checked handle identifying an HTTP connection awaiting an
/// asynchronous response (for example cross-node VPC request forwarding or
/// async S3 reads), created by [`HttpResponder::defer`] and completed by
/// [`MetalHttpWsServer::complete_deferred`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpDeferredToken {
    slot_index: usize,
    generation: u64,
    keep_alive: bool,
}

/// Zero-allocation response builder passed to the [`MetalHttpWsServer::poll`]
/// HTTP callback.
pub struct HttpResponder<'a> {
    slot_index: usize,
    slot: &'a mut ConnSlot,
    /// Reusable formatting scratch buffer. Write dynamic bodies here and call
    /// [`Self::respond_scratch`] to avoid per-request heap allocation.
    pub scratch: &'a mut String,
    responded: bool,
}

impl fmt::Debug for HttpResponder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpResponder")
            .field("responded", &self.responded)
            .finish_non_exhaustive()
    }
}

impl HttpResponder<'_> {
    /// Queues an HTTP/1.1 response with `status` (for example `"200 OK"`),
    /// `content_type`, `body`, and `keep_alive`.
    pub fn respond(&mut self, status: &str, content_type: &str, body: &[u8], keep_alive: bool) {
        self.responded = true;
        queue_http_response(self.slot, status, content_type, body, keep_alive);
    }

    /// Queues the contents currently formatted in [`Self::scratch`] as an
    /// HTTP/1.1 response.
    pub fn respond_scratch(&mut self, status: &str, content_type: &str, keep_alive: bool) {
        self.responded = true;
        queue_http_response(
            self.slot,
            status,
            content_type,
            self.scratch.as_bytes(),
            keep_alive,
        );
    }

    /// Validates an RFC 6455 WebSocket upgrade request (`headers_raw`), queues
    /// `101 Switching Protocols`, transitions the connection to WebSocket mode,
    /// and optionally queues an initial UTF-8 text frame (`initial_text`).
    ///
    /// Returns `true` if upgraded, or `false` (queuing `400 Bad Request`) if
    /// handshake headers were invalid.
    pub fn upgrade_websocket(&mut self, headers_raw: &str, initial_text: Option<&[u8]>) -> bool {
        self.responded = true;
        let hdrs = headers_raw.lines().filter_map(|line| {
            if line.contains(" HTTP/") {
                return None;
            }
            let (k, v) = line.split_once(':')?;
            Some((k.trim(), v.trim()))
        });
        let Ok(accept_key) = validate_client_handshake_headers(hdrs) else {
            queue_http_response(
                self.slot,
                "400 Bad Request",
                "text/plain",
                b"invalid WebSocket upgrade headers\n",
                false,
            );
            return false;
        };
        let mut resp = String::with_capacity(192);
        resp.push_str(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: ",
        );
        resp.push_str(&accept_key);
        resp.push_str("\r\n\r\n");
        self.slot.tx_buf.extend_from_slice(resp.as_bytes());
        if let Some(msg) = initial_text {
            let frame = encode_ws_frame(true, OPCODE_TEXT, None, msg);
            self.slot.tx_buf.extend_from_slice(&frame);
        }
        self.slot.mode = ConnMode::WebSocket;
        true
    }

    /// Defers the HTTP response so an asynchronous task (for example cross-node
    /// forwarding via [`crate::MetalHttpClient`]) can supply the reply later
    /// via [`MetalHttpWsServer::complete_deferred`].
    ///
    /// If the client disconnects or times out before completion, the returned
    /// [`HttpDeferredToken`]'s generation check guarantees the stale reply is
    /// safely discarded.
    pub fn defer(&mut self, keep_alive: bool) -> HttpDeferredToken {
        self.responded = true;
        self.slot.mode = ConnMode::HttpDeferred;
        HttpDeferredToken {
            slot_index: self.slot_index,
            generation: self.slot.generation,
            keep_alive,
        }
    }
}

/// Outbound reply handle passed to the [`MetalHttpWsServer::poll`] WebSocket
/// text-message callback.
pub struct WsReply<'a> {
    tx_buf: &'a mut Vec<u8>,
}

impl fmt::Debug for WsReply<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WsReply").finish_non_exhaustive()
    }
}

impl WsReply<'_> {
    /// Encodes and queues an RFC 6455 unmasked server text frame.
    pub fn send_text(&mut self, text: &[u8]) {
        let frame = encode_ws_frame(true, OPCODE_TEXT, None, text);
        self.tx_buf.extend_from_slice(&frame);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnMode {
    HttpRead,
    HttpDeferred,
    HttpWriteKeepAlive,
    HttpWriteClose,
    WebSocket,
}

struct ConnSlot {
    handle: SocketHandle,
    port: u16,
    tls_enabled: bool,
    tls: Option<MetalTlsSession>,
    mode: ConnMode,
    generation: u64,
    was_active: bool,
    pending_recycle: bool,
    last_activity_ms: u64,
    rx_buf: BytesMut,
    tx_buf: Vec<u8>,
    tx_off: usize,
}

impl ConnSlot {
    fn reset(&mut self) {
        self.tls = None;
        self.mode = ConnMode::HttpRead;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.was_active = false;
        self.pending_recycle = false;
        self.last_activity_ms = 0;
        self.rx_buf.clear();
        self.tx_buf.clear();
        self.tx_off = 0;
    }
}

/// Reusable multi-connection HTTP/1.1 + TLS 1.3 HTTPS + WebSocket (`WS`/`WSS`)
/// server backed by fixed pools of `smoltcp` TCP sockets, 64-bit active-slot
/// bitmask tracking, deferred `TimeWait` recycling, and idle timeout eviction.
pub struct MetalHttpWsServer {
    slots: Vec<ConnSlot>,
    active_mask: u64,
    ws_clients: usize,
    tls_config: Option<Arc<ServerConfig>>,
    cfg: HttpServerConfig,
    timed_out_connections: u64,
    total_requests_served: u64,
    tls_requests_served: u64,
    tls_scratch: Vec<u8>,
    body_scratch: String,
}

impl fmt::Debug for MetalHttpWsServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalHttpWsServer")
            .field("slots", &self.slots.len())
            .field("active_slots", &self.active_mask.count_ones())
            .field("ws_clients", &self.ws_clients)
            .field("tls_enabled", &self.tls_config.is_some())
            .field("total_requests_served", &self.total_requests_served)
            .field("tls_requests_served", &self.tls_requests_served)
            .field("timed_out_connections", &self.timed_out_connections)
            .finish()
    }
}

impl MetalHttpWsServer {
    /// Allocates plaintext TCP listener slots on `cfg.http_port` and (when
    /// `tls_config` is `Some`) TLS 1.3 slots on `cfg.tls_port`.
    ///
    /// Panics if `cfg.http_slots + active_tls_slots > 64`.
    pub fn new(
        sockets: &mut SocketSet<'_>,
        tls_config: Option<Arc<ServerConfig>>,
        cfg: HttpServerConfig,
    ) -> Self {
        let active_tls_slots = if tls_config.is_some() {
            cfg.tls_slots
        } else {
            0
        };
        assert!(
            cfg.http_slots + active_tls_slots <= 64,
            "MetalHttpWsServer supports at most 64 total TCP slots"
        );
        let mut slots = Vec::with_capacity(cfg.http_slots + active_tls_slots);
        for _ in 0..cfg.http_slots {
            slots.push(Self::alloc_slot(
                sockets,
                cfg.http_port,
                false,
                cfg.tcp_rx_buf_bytes,
                cfg.tcp_tx_buf_bytes,
            ));
        }
        for _ in 0..active_tls_slots {
            slots.push(Self::alloc_slot(
                sockets,
                cfg.tls_port,
                true,
                cfg.tcp_rx_buf_bytes,
                cfg.tcp_tx_buf_bytes,
            ));
        }
        Self {
            slots,
            active_mask: 0,
            ws_clients: 0,
            tls_config,
            cfg,
            timed_out_connections: 0,
            total_requests_served: 0,
            tls_requests_served: 0,
            tls_scratch: Vec::with_capacity(8192),
            body_scratch: String::with_capacity(4096),
        }
    }

    fn alloc_slot(
        sockets: &mut SocketSet<'_>,
        port: u16,
        tls_enabled: bool,
        rx_bytes: usize,
        tx_bytes: usize,
    ) -> ConnSlot {
        let rx_buf = tcp::SocketBuffer::new(vec![0u8; rx_bytes]);
        let tx_buf = tcp::SocketBuffer::new(vec![0u8; tx_bytes]);
        let mut sock = tcp::Socket::new(rx_buf, tx_buf);
        configure_low_latency_tcp(&mut sock);
        sock.listen(port).expect("listen on TCP port");
        let handle = sockets.add(sock);
        ConnSlot {
            handle,
            port,
            tls_enabled,
            tls: None,
            mode: ConnMode::HttpRead,
            generation: 1,
            was_active: false,
            pending_recycle: false,
            last_activity_ms: 0,
            rx_buf: BytesMut::with_capacity(4096),
            tx_buf: Vec::with_capacity(4096),
            tx_off: 0,
        }
    }

    /// Active upgraded WebSocket client count.
    #[inline]
    pub const fn ws_client_count(&self) -> usize {
        self.ws_clients
    }

    /// Returns `true` when TLS 1.3 HTTPS/WSS slots are active.
    #[inline]
    pub fn tls_enabled(&self) -> bool {
        self.tls_config.is_some()
    }

    /// Total HTTP/HTTPS requests served on this instance.
    #[inline]
    pub const fn total_requests_served(&self) -> u64 {
        self.total_requests_served
    }

    /// Total TLS 1.3 HTTPS/WSS requests served on this instance.
    #[inline]
    pub const fn tls_requests_served(&self) -> u64 {
        self.tls_requests_served
    }

    /// Total idle or Slowloris connections evicted.
    #[inline]
    pub const fn timed_out_connections(&self) -> u64 {
        self.timed_out_connections
    }

    /// Completes a previously deferred HTTP request ([`HttpResponder::defer`])
    /// by queuing the HTTP/1.1 response if the connection is still open with a
    /// matching slot generation. Returns `true` if queued, or `false` if the
    /// client disconnected or timed out.
    pub fn complete_deferred(
        &mut self,
        token: HttpDeferredToken,
        status: &str,
        content_type: &str,
        body: &[u8],
    ) -> bool {
        let Some(slot) = self.slots.get_mut(token.slot_index) else {
            return false;
        };
        if slot.generation != token.generation || slot.mode != ConnMode::HttpDeferred {
            return false;
        }
        queue_http_response(slot, status, content_type, body, token.keep_alive);
        true
    }

    /// Broadcasts a UTF-8 text WebSocket frame to all upgraded WS/WSS clients.
    pub fn broadcast_ws_text(&mut self, text: &str) {
        if self.ws_clients == 0 {
            return;
        }
        let frame = encode_ws_frame(true, OPCODE_TEXT, None, text.as_bytes());
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot = &mut self.slots[idx];
            if slot.mode == ConnMode::WebSocket
                && slot.tx_buf.len().saturating_sub(slot.tx_off) <= self.cfg.max_ws_tx_backlog
            {
                slot.tx_buf.extend_from_slice(&frame);
            }
        }
    }

    /// Polls active (and, when `scan_listeners` is `true`, listening) TCP/TLS
    /// slots, invoking `on_http` for each complete HTTP/1.1 request and
    /// `on_ws_text` for each inbound WebSocket text message.
    pub fn poll(
        &mut self,
        sockets: &mut SocketSet<'_>,
        now_ms: u64,
        scan_listeners: bool,
        mut on_http: impl FnMut(HttpRequest<'_>, &mut HttpResponder<'_>),
        mut on_ws_text: impl FnMut(&str, &mut WsReply<'_>),
    ) -> HttpPollOutcome {
        let mut outcome = HttpPollOutcome::default();
        let mut tmp = [0u8; 4096];
        let num_slots = self.slots.len();
        let all_slots_mask = if num_slots >= 64 {
            u64::MAX
        } else {
            (1u64 << num_slots) - 1
        };

        let mut scan_mask = if scan_listeners {
            all_slots_mask
        } else {
            self.active_mask
        };

        while scan_mask != 0 {
            let idx = scan_mask.trailing_zeros() as usize;
            scan_mask &= scan_mask - 1;
            let bit = 1u64 << idx;
            let slot = &mut self.slots[idx];
            let sock = sockets.get_mut::<tcp::Socket<'_>>(slot.handle);

            if slot.pending_recycle {
                if slot.mode == ConnMode::WebSocket {
                    self.ws_clients = self.ws_clients.saturating_sub(1);
                }
                sock.abort();
                slot.reset();
                configure_low_latency_tcp(sock);
                let _ = sock.listen(slot.port);
                self.active_mask &= !bit;
                continue;
            }

            let state = sock.state();
            if state == TcpState::Listen {
                if slot.was_active {
                    if slot.mode == ConnMode::WebSocket {
                        self.ws_clients = self.ws_clients.saturating_sub(1);
                    }
                    slot.reset();
                }
                self.active_mask &= !bit;
                continue;
            }
            if state == TcpState::Closed {
                if slot.mode == ConnMode::WebSocket {
                    self.ws_clients = self.ws_clients.saturating_sub(1);
                }
                slot.reset();
                configure_low_latency_tcp(sock);
                let _ = sock.listen(slot.port);
                self.active_mask &= !bit;
                continue;
            }
            if state == TcpState::TimeWait {
                slot.pending_recycle = true;
                self.active_mask |= bit;
                continue;
            }

            self.active_mask |= bit;
            if !slot.was_active {
                slot.was_active = true;
                slot.last_activity_ms = now_ms;
                if slot.tls_enabled
                    && let Some(cfg) = &self.tls_config
                {
                    match MetalTlsSession::new(Arc::clone(cfg)) {
                        Ok(sess) => slot.tls = Some(sess),
                        Err(_) => {
                            sock.abort();
                            slot.reset();
                            continue;
                        }
                    }
                }
            }

            let mut tls_failed = false;
            let mut tls_peer_closed = false;

            if sock.can_recv() {
                loop {
                    let max_read = if slot.tls.is_some() {
                        tmp.len()
                    } else {
                        let avail = (self.cfg.max_req_bytes * 2).saturating_sub(slot.rx_buf.len());
                        if avail == 0 {
                            break;
                        }
                        avail.min(tmp.len())
                    };
                    match sock.recv_slice(&mut tmp[..max_read]) {
                        Ok(0) => break,
                        Ok(n) => {
                            slot.last_activity_ms = now_ms;
                            if let Some(tls) = &mut slot.tls {
                                tls.feed_ciphertext(&tmp[..n]);
                            } else {
                                slot.rx_buf.extend_from_slice(&tmp[..n]);
                            }
                        }
                        Err(_) => break,
                    }
                }
            }

            if let Some(tls) = &mut slot.tls {
                self.tls_scratch.clear();
                match tls.poll(&mut self.tls_scratch) {
                    Ok(st) => {
                        if !self.tls_scratch.is_empty() {
                            slot.last_activity_ms = now_ms;
                            let avail =
                                (self.cfg.max_req_bytes * 2).saturating_sub(slot.rx_buf.len());
                            let take = self.tls_scratch.len().min(avail);
                            slot.rx_buf.extend_from_slice(&self.tls_scratch[..take]);
                        }
                        if st.peer_closed || st.closed {
                            tls_peer_closed = true;
                        }
                    }
                    Err(_) => {
                        tls_failed = true;
                    }
                }
            }

            if tls_failed {
                if slot.mode == ConnMode::WebSocket {
                    self.ws_clients = self.ws_clients.saturating_sub(1);
                }
                sock.abort();
                slot.reset();
                continue;
            }

            let idle_ms = now_ms.saturating_sub(slot.last_activity_ms);
            let timed_out = if slot
                .tls
                .as_ref()
                .is_some_and(|t| !t.is_handshake_complete())
            {
                idle_ms >= self.cfg.timeouts.tls_handshake_ms
            } else {
                match slot.mode {
                    ConnMode::HttpRead => idle_ms >= self.cfg.timeouts.http_header_ms,
                    ConnMode::HttpDeferred
                    | ConnMode::HttpWriteKeepAlive
                    | ConnMode::HttpWriteClose => idle_ms >= self.cfg.timeouts.write_stall_ms,
                    ConnMode::WebSocket => idle_ms >= self.cfg.timeouts.ws_idle_ms,
                }
            };
            if timed_out {
                if slot.mode == ConnMode::WebSocket {
                    self.ws_clients = self.ws_clients.saturating_sub(1);
                }
                self.timed_out_connections = self.timed_out_connections.saturating_add(1);
                sock.abort();
                slot.reset();
                continue;
            }

            match slot.mode {
                ConnMode::HttpRead => {
                    if let Some(hdr_end) = find_http_header_end(&slot.rx_buf) {
                        let content_len = {
                            let req_head =
                                core::str::from_utf8(&slot.rx_buf[..hdr_end]).unwrap_or("");
                            parse_content_length(req_head)
                        };
                        if content_len > self.cfg.max_req_bytes {
                            queue_http_response(
                                slot,
                                "413 Payload Too Large",
                                "text/plain",
                                b"request body too large\n",
                                false,
                            );
                            slot.rx_buf.clear();
                        } else {
                            let body_start = hdr_end + 4;
                            let total_needed = body_start + content_len;
                            if slot.rx_buf.len() >= total_needed {
                                let raw = slot.rx_buf.split_to(total_needed).freeze();
                                let req_head = core::str::from_utf8(&raw[..hdr_end]).unwrap_or("");
                                let body: &[u8] = if content_len > 0 {
                                    &raw[body_start..total_needed]
                                } else {
                                    &[]
                                };
                                let req_line = req_head.split("\r\n").next().unwrap_or("");
                                let mut parts = req_line.split_whitespace();
                                let method = parts.next().unwrap_or("");
                                let raw_path = parts.next().unwrap_or("/");
                                let version = parts.next().unwrap_or("HTTP/1.1");
                                let path = raw_path.split('?').next().unwrap_or(raw_path);
                                let keep_alive = should_keep_alive(req_head, version);

                                outcome.requests_served = outcome.requests_served.saturating_add(1);
                                self.total_requests_served =
                                    self.total_requests_served.saturating_add(1);
                                if slot.tls_enabled {
                                    self.tls_requests_served =
                                        self.tls_requests_served.saturating_add(1);
                                }

                                let was_ws = slot.mode == ConnMode::WebSocket;
                                self.body_scratch.clear();
                                let req = HttpRequest {
                                    method,
                                    raw_path,
                                    path,
                                    headers_raw: req_head,
                                    body,
                                    keep_alive,
                                    is_tls: slot.tls_enabled,
                                    total_requests_now: self.total_requests_served,
                                    tls_requests_now: self.tls_requests_served,
                                    timed_out_connections: self.timed_out_connections,
                                    ws_clients: self.ws_clients,
                                };
                                let mut responder = HttpResponder {
                                    slot_index: idx,
                                    slot,
                                    scratch: &mut self.body_scratch,
                                    responded: false,
                                };
                                on_http(req, &mut responder);
                                if !responder.responded {
                                    responder.respond(
                                        "404 Not Found",
                                        "text/plain",
                                        b"not found\n",
                                        keep_alive,
                                    );
                                }
                                if !was_ws && slot.mode == ConnMode::WebSocket {
                                    self.ws_clients = self.ws_clients.saturating_add(1);
                                }
                            }
                        }
                    } else if slot.rx_buf.len() >= self.cfg.max_req_bytes {
                        queue_http_response(
                            slot,
                            "400 Bad Request",
                            "text/plain",
                            b"request header too large\n",
                            false,
                        );
                        slot.rx_buf.clear();
                    } else if sock.state() == TcpState::CloseWait || tls_peer_closed {
                        sock.close();
                    }
                }
                ConnMode::HttpDeferred => {
                    if sock.state() == TcpState::CloseWait || tls_peer_closed {
                        sock.close();
                    }
                }
                ConnMode::HttpWriteKeepAlive | ConnMode::HttpWriteClose => {}
                ConnMode::WebSocket => {
                    while let Ok(Some(frame)) = decode_ws_frame(&mut slot.rx_buf, true, 4096) {
                        slot.last_activity_ms = now_ms;
                        match frame.opcode {
                            OPCODE_PING => {
                                let pong = encode_ws_frame(true, OPCODE_PONG, None, &frame.payload);
                                slot.tx_buf.extend_from_slice(&pong);
                            }
                            OPCODE_CLOSE => {
                                let close = encode_ws_frame(true, OPCODE_CLOSE, None, &[]);
                                slot.tx_buf.extend_from_slice(&close);
                                slot.mode = ConnMode::HttpWriteClose;
                                self.ws_clients = self.ws_clients.saturating_sub(1);
                                break;
                            }
                            OPCODE_TEXT => {
                                if let Ok(text) = core::str::from_utf8(&frame.payload) {
                                    let mut reply = WsReply {
                                        tx_buf: &mut slot.tx_buf,
                                    };
                                    on_ws_text(text, &mut reply);
                                }
                            }
                            _ => {}
                        }
                    }
                    if sock.state() == TcpState::CloseWait || tls_peer_closed {
                        sock.close();
                    }
                }
            }

            if let Some(tls) = &mut slot.tls {
                if slot.tx_off < slot.tx_buf.len() {
                    if slot.tx_off == 0 {
                        tls.queue_plaintext_buf(&mut slot.tx_buf);
                    } else {
                        tls.queue_plaintext(&slot.tx_buf[slot.tx_off..]);
                        slot.tx_buf.clear();
                        slot.tx_off = 0;
                    }
                }
                if slot.mode == ConnMode::HttpWriteClose && slot.tx_buf.is_empty() {
                    tls.queue_close_notify();
                }
                self.tls_scratch.clear();
                if tls.poll(&mut self.tls_scratch).is_err() {
                    if slot.mode == ConnMode::WebSocket {
                        self.ws_clients = self.ws_clients.saturating_sub(1);
                    }
                    sock.abort();
                    slot.reset();
                    continue;
                }
                if !self.tls_scratch.is_empty() {
                    let avail = (self.cfg.max_req_bytes * 2).saturating_sub(slot.rx_buf.len());
                    let take = self.tls_scratch.len().min(avail);
                    slot.rx_buf.extend_from_slice(&self.tls_scratch[..take]);
                }
                if sock.can_send() {
                    while !tls.pending_ciphertext().is_empty() {
                        match sock.send_slice(tls.pending_ciphertext()) {
                            Ok(0) => break,
                            Ok(n) => {
                                slot.last_activity_ms = now_ms;
                                tls.consume_ciphertext(n);
                            }
                            Err(_) => break,
                        }
                    }
                }
                if tls.pending_ciphertext().is_empty() {
                    if slot.mode == ConnMode::HttpWriteClose {
                        sock.close();
                    } else if slot.mode == ConnMode::HttpWriteKeepAlive {
                        slot.mode = ConnMode::HttpRead;
                    }
                } else {
                    outcome.has_pending_work = true;
                }
            } else {
                if sock.can_send() && slot.tx_off < slot.tx_buf.len() {
                    match sock.send_slice(&slot.tx_buf[slot.tx_off..]) {
                        Ok(n) if n > 0 => {
                            slot.last_activity_ms = now_ms;
                            slot.tx_off += n;
                        }
                        _ => {}
                    }
                }
                if slot.tx_off >= slot.tx_buf.len() {
                    slot.tx_buf.clear();
                    slot.tx_off = 0;
                    if slot.mode == ConnMode::HttpWriteClose {
                        sock.close();
                    } else if slot.mode == ConnMode::HttpWriteKeepAlive {
                        slot.mode = ConnMode::HttpRead;
                    }
                } else {
                    outcome.has_pending_work = true;
                }
            }

            if slot.mode == ConnMode::HttpRead && !slot.rx_buf.is_empty() {
                outcome.has_pending_work = true;
            }
        }

        outcome
    }
}

fn push_usize_ascii(buf: &mut Vec<u8>, mut n: usize) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    buf.extend_from_slice(&tmp[i..]);
}

fn queue_http_response(
    slot: &mut ConnSlot,
    status: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) {
    slot.tx_buf.reserve(128 + body.len());
    slot.tx_buf.extend_from_slice(b"HTTP/1.1 ");
    slot.tx_buf.extend_from_slice(status.as_bytes());
    slot.tx_buf.extend_from_slice(b"\r\nContent-Type: ");
    slot.tx_buf.extend_from_slice(content_type.as_bytes());
    slot.tx_buf.extend_from_slice(b"\r\nContent-Length: ");
    push_usize_ascii(&mut slot.tx_buf, body.len());
    if keep_alive {
        slot.tx_buf
            .extend_from_slice(b"\r\nCache-Control: no-store\r\nConnection: keep-alive\r\n\r\n");
        slot.mode = ConnMode::HttpWriteKeepAlive;
    } else {
        slot.tx_buf
            .extend_from_slice(b"\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
        slot.mode = ConnMode::HttpWriteClose;
    }
    slot.tx_buf.extend_from_slice(body);
}

pub(crate) fn should_keep_alive(req_head: &str, version: &str) -> bool {
    for line in req_head.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("connection")
        {
            for token in v.split(',') {
                let tok = token.trim();
                if tok.eq_ignore_ascii_case("close") {
                    return false;
                }
                if tok.eq_ignore_ascii_case("keep-alive") {
                    return true;
                }
            }
        }
    }
    !version.eq_ignore_ascii_case("HTTP/1.0")
}

pub(crate) fn parse_content_length(req_head: &str) -> usize {
    for line in req_head.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(n) = v.trim().parse::<usize>()
        {
            return n;
        }
    }
    0
}
