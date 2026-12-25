//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` reusable Layer 3
//! multi-connection TCP and TLS 1.3 (including mutual-TLS) byte-stream acceptor
//! pool over [`smoltcp`] TCP sockets and [`MetalTlsSession`].
//!
//! Protocol-agnostic building block for bare-metal binary stream protocols
//! (cluster mux, gRPC, custom RPC) featuring:
//! - Pre-handshake peer admission callback (reject disallowed CIDRs before TLS!)
//! - Bounded fixed slot pools (`<= 64` TCP slots) with 64-bit active bitmask
//! - Slowloris TLS handshake timeout & idle eviction
//! - Deferred `TimeWait` socket recycling so aborted/closed peers never leak slots

#![forbid(unsafe_code)]

#[cfg(feature = "tls")]
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::fmt;

#[cfg(feature = "tls")]
use rustls::ServerConfig;
use smoltcp::{
    iface::{SocketHandle, SocketSet},
    socket::tcp::{self, State as TcpState},
    wire::IpEndpoint,
};

use crate::net_stack::configure_low_latency_tcp;
#[cfg(feature = "tls")]
use crate::tls::MetalTlsSession;

/// Maximum concurrent TCP/TLS slots supported by [`MetalStreamServer`] per
/// core (backed by a 256-bit `[u64; 4]` active-slot bitmask).
pub const MAX_STREAM_SERVER_SLOTS: usize = 256;

/// Configuration for [`MetalStreamServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamServerConfig {
    /// Listening TCP port.
    pub port: u16,
    /// Number of concurrent listening TCP slots (`1..=256`).
    pub slots: usize,
    /// Per-socket TCP receive buffer size in bytes (default `32 KiB`).
    pub tcp_rx_buf_bytes: usize,
    /// Per-socket TCP transmit buffer size in bytes (default `32 KiB`).
    pub tcp_tx_buf_bytes: usize,
    /// Maximum TLS 1.3 handshake duration in milliseconds before Slowloris eviction.
    pub handshake_timeout_ms: u64,
    /// Maximum idle duration in milliseconds before evicting a quiet stream (`0` disables).
    pub idle_timeout_ms: u64,
}

impl Default for StreamServerConfig {
    fn default() -> Self {
        Self {
            port: 7948,
            slots: 16,
            tcp_rx_buf_bytes: 32_768,
            tcp_tx_buf_bytes: 32_768,
            handshake_timeout_ms: 3_000,
            idle_timeout_ms: 60_000,
        }
    }
}

/// Summary returned by [`MetalStreamServer::poll`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StreamPollOutcome {
    /// Number of plaintext data chunks delivered to the callback.
    pub chunks_received: usize,
    /// Number of connections rejected by `allow_peer` before TLS handshake.
    pub rejected_peers: usize,
    /// `true` if at least one slot still has pending TLS/TCP work.
    pub has_pending_work: bool,
}

struct StreamSlot {
    handle: SocketHandle,
    #[cfg(feature = "tls")]
    tls: Option<MetalTlsSession>,
    remote: Option<IpEndpoint>,
    was_active: bool,
    pending_recycle: bool,
    connected_at_ms: u64,
    last_activity_ms: u64,
}

impl StreamSlot {
    fn reset(&mut self) {
        #[cfg(feature = "tls")]
        {
            self.tls = None;
        }
        self.remote = None;
        self.was_active = false;
        self.pending_recycle = false;
        self.connected_at_ms = 0;
        self.last_activity_ms = 0;
    }
}

/// Multi-connection non-blocking TCP / TLS 1.3 (or mTLS) byte-stream acceptor
/// over fixed `smoltcp` TCP socket slots (up to `256` slots per core).
pub struct MetalStreamServer {
    slots: Vec<StreamSlot>,
    active_mask: [u64; 4],
    #[cfg(feature = "tls")]
    tls_config: Option<Arc<ServerConfig>>,
    cfg: StreamServerConfig,
    timed_out_connections: u64,
    rejected_connections: u64,
    #[cfg(feature = "tls")]
    rx_scratch: Vec<u8>,
    plain_scratch: Vec<u8>,
}

impl fmt::Debug for MetalStreamServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "tls")]
        let tls_enabled = self.tls_config.is_some();
        #[cfg(not(feature = "tls"))]
        let tls_enabled = false;
        f.debug_struct("MetalStreamServer")
            .field("port", &self.cfg.port)
            .field("slots", &self.slots.len())
            .field("active_slots", &self.active_slots())
            .field("tls_enabled", &tls_enabled)
            .field("timed_out_connections", &self.timed_out_connections)
            .field("rejected_connections", &self.rejected_connections)
            .finish()
    }
}

#[inline]
const fn full_stream_mask_256(num_slots: usize) -> [u64; 4] {
    let mut mask = [0u64; 4];
    let mut w = 0usize;
    while w < 4 {
        let base = w * 64;
        if num_slots > base {
            let rem = num_slots - base;
            mask[w] = if rem >= 64 { u64::MAX } else { (1u64 << rem) - 1 };
        }
        w += 1;
    }
    mask
}

impl MetalStreamServer {
    /// Allocates `cfg.slots` (`1..=256`) listening TCP sockets on `cfg.port`,
    /// optionally enforcing TLS 1.3 / mTLS via `tls_config`.
    ///
    /// # Panics
    /// Panics if `cfg.slots == 0` or `cfg.slots > MAX_STREAM_SERVER_SLOTS` (`256`).
    #[cfg(feature = "tls")]
    pub fn new(
        sockets: &mut SocketSet<'_>,
        tls_config: Option<Arc<ServerConfig>>,
        cfg: StreamServerConfig,
    ) -> Self {
        assert!(
            (1..=MAX_STREAM_SERVER_SLOTS).contains(&cfg.slots),
            "MetalStreamServer requires 1..=256 slots"
        );
        let mut slots = Vec::with_capacity(cfg.slots);
        for _ in 0..cfg.slots {
            slots.push(Self::alloc_slot(
                sockets,
                cfg.port,
                cfg.tcp_rx_buf_bytes,
                cfg.tcp_tx_buf_bytes,
            ));
        }
        Self {
            slots,
            active_mask: [0; 4],
            tls_config,
            cfg,
            timed_out_connections: 0,
            rejected_connections: 0,
            rx_scratch: Vec::with_capacity(8192),
            plain_scratch: Vec::with_capacity(8192),
        }
    }

    /// Allocates `cfg.slots` (`1..=256`) plaintext listening TCP sockets on `cfg.port`.
    ///
    /// # Panics
    /// Panics if `cfg.slots == 0` or `cfg.slots > MAX_STREAM_SERVER_SLOTS` (`256`).
    #[cfg(not(feature = "tls"))]
    pub fn new_plain(sockets: &mut SocketSet<'_>, cfg: StreamServerConfig) -> Self {
        assert!(
            (1..=MAX_STREAM_SERVER_SLOTS).contains(&cfg.slots),
            "MetalStreamServer requires 1..=256 slots"
        );
        let mut slots = Vec::with_capacity(cfg.slots);
        for _ in 0..cfg.slots {
            slots.push(Self::alloc_slot(
                sockets,
                cfg.port,
                cfg.tcp_rx_buf_bytes,
                cfg.tcp_tx_buf_bytes,
            ));
        }
        Self {
            slots,
            active_mask: [0; 4],
            cfg,
            timed_out_connections: 0,
            rejected_connections: 0,
            plain_scratch: Vec::with_capacity(8192),
        }
    }

    fn alloc_slot(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_bytes: usize,
        tx_bytes: usize,
    ) -> StreamSlot {
        let rx_buf = tcp::SocketBuffer::new(vec![0u8; rx_bytes.max(4096)]);
        let tx_buf = tcp::SocketBuffer::new(vec![0u8; tx_bytes.max(4096)]);
        let mut sock = tcp::Socket::new(rx_buf, tx_buf);
        configure_low_latency_tcp(&mut sock);
        sock.listen(port).expect("listen on TCP stream port");
        let handle = sockets.add(sock);
        StreamSlot {
            handle,
            #[cfg(feature = "tls")]
            tls: None,
            remote: None,
            was_active: false,
            pending_recycle: false,
            connected_at_ms: 0,
            last_activity_ms: 0,
        }
    }

    /// Number of currently active client connections.
    #[inline]
    #[must_use]
    pub const fn active_slots(&self) -> u32 {
        self.active_mask[0].count_ones()
            + self.active_mask[1].count_ones()
            + self.active_mask[2].count_ones()
            + self.active_mask[3].count_ones()
    }

    /// Total connections evicted due to handshake or idle timeouts.
    #[inline]
    #[must_use]
    pub const fn timed_out_connections(&self) -> u64 {
        self.timed_out_connections
    }

    /// Total inbound connections rejected pre-handshake by `allow_peer`.
    #[inline]
    #[must_use]
    pub const fn rejected_connections(&self) -> u64 {
        self.rejected_connections
    }

    /// Forcibly aborts and recycles `slot_idx`.
    pub fn close_slot(&mut self, sockets: &mut SocketSet<'_>, slot_idx: usize) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            let sock = sockets.get_mut::<tcp::Socket<'_>>(slot.handle);
            sock.abort();
            let _ = sock.listen(self.cfg.port);
            slot.reset();
            self.active_mask[slot_idx / 64] &= !(1u64 << (slot_idx % 64));
        }
    }

    /// Polls all listening and active TCP/TLS slots.
    ///
    /// - `allow_peer(remote)` runs **before** TLS session creation; returning
    ///   `false` aborts the connection immediately.
    /// - `on_data(slot_idx, remote, plaintext_bytes)` delivers decrypted (or
    ///   plaintext) bytes; returning `false` immediately aborts the slot.
    /// - `on_closed(slot_idx)` notifies the caller whenever a slot resets so
    ///   per-slot decoders can be cleared cleanly.
    pub fn poll(
        &mut self,
        sockets: &mut SocketSet<'_>,
        now_ms: u64,
        scan_listeners: bool,
        allow_peer: impl Fn(IpEndpoint) -> bool,
        mut on_data: impl FnMut(usize, IpEndpoint, &[u8]) -> bool,
        mut on_closed: impl FnMut(usize),
    ) -> StreamPollOutcome {
        let mut outcome = StreamPollOutcome::default();
        let slot_count = self.slots.len();

        let scan_masks = if scan_listeners {
            full_stream_mask_256(slot_count)
        } else {
            self.active_mask
        };

        for (word_idx, mut mask) in scan_masks.into_iter().enumerate() {
        while mask != 0 {
            let bit_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let idx = word_idx * 64 + bit_idx;
            let bit = 1u64 << bit_idx;

            let slot = &mut self.slots[idx];
            let sock = sockets.get_mut::<tcp::Socket<'_>>(slot.handle);
            let state = sock.state();

            if matches!(state, TcpState::Listen) {
                if slot.was_active {
                    slot.reset();
                    self.active_mask[word_idx] &= !bit;
                    on_closed(idx);
                }
                continue;
            }

            if matches!(state, TcpState::Closed | TcpState::TimeWait) {
                if slot.was_active || slot.pending_recycle {
                    sock.abort();
                    let _ = sock.listen(self.cfg.port);
                    slot.reset();
                    self.active_mask[word_idx] &= !bit;
                    on_closed(idx);
                }
                continue;
            }

            // Transition from Listen -> active connection.
            if !slot.was_active {
                let Some(remote) = sock.remote_endpoint() else {
                    continue;
                };
                if !allow_peer(remote) {
                    sock.abort();
                    let _ = sock.listen(self.cfg.port);
                    slot.reset();
                    self.active_mask[word_idx] &= !bit;
                    self.rejected_connections = self.rejected_connections.saturating_add(1);
                    outcome.rejected_peers += 1;
                    continue;
                }
                slot.was_active = true;
                slot.remote = Some(remote);
                slot.connected_at_ms = now_ms;
                slot.last_activity_ms = now_ms;
                self.active_mask[word_idx] |= bit;

                #[cfg(feature = "tls")]
                if let Some(ref tls_cfg) = self.tls_config {
                    match MetalTlsSession::new(Arc::clone(tls_cfg)) {
                        Ok(sess) => slot.tls = Some(sess),
                        Err(_) => {
                            sock.abort();
                            let _ = sock.listen(self.cfg.port);
                            slot.reset();
                            self.active_mask[word_idx] &= !bit;
                            on_closed(idx);
                            continue;
                        }
                    }
                }
            }

            let remote = slot.remote.unwrap_or_else(|| {
                sock.remote_endpoint()
                    .expect("active tcp socket has remote endpoint")
            });

            // Slowloris handshake & idle eviction.
            #[cfg(feature = "tls")]
            let handshake_stalled = slot.tls.as_ref().is_some_and(|t| {
                !t.is_handshake_complete()
                    && self.cfg.handshake_timeout_ms > 0
                    && now_ms.saturating_sub(slot.connected_at_ms) >= self.cfg.handshake_timeout_ms
            });
            #[cfg(not(feature = "tls"))]
            let handshake_stalled = false;

            let idle_stalled = self.cfg.idle_timeout_ms > 0
                && now_ms.saturating_sub(slot.last_activity_ms) >= self.cfg.idle_timeout_ms;

            if handshake_stalled || idle_stalled {
                sock.abort();
                let _ = sock.listen(self.cfg.port);
                slot.reset();
                self.active_mask[word_idx] &= !bit;
                self.timed_out_connections = self.timed_out_connections.saturating_add(1);
                on_closed(idx);
                continue;
            }

            let mut abort_slot = false;

            #[cfg(feature = "tls")]
            if let Some(ref mut tls) = slot.tls {
                // 1. Read inbound ciphertext into TLS session.
                while sock.can_recv() && tls.rx_capacity_remaining() > 0 {
                    let cap = tls.rx_capacity_remaining().min(8192);
                    self.rx_scratch.resize(cap, 0);
                    match sock.recv_slice(&mut self.rx_scratch) {
                        Ok(0) => break,
                        Ok(n) => {
                            tls.feed_ciphertext(&self.rx_scratch[..n]);
                            slot.last_activity_ms = now_ms;
                        }
                        Err(_) => {
                            abort_slot = true;
                            break;
                        }
                    }
                }

                // 2. Poll TLS state machine (handshake + decryption).
                self.plain_scratch.clear();
                let tls_res = if abort_slot {
                    Err(rustls::Error::General("tcp recv error".into()))
                } else {
                    tls.poll(&mut self.plain_scratch)
                };

                match tls_res {
                    Ok(status) => {
                        // 3. Flush outbound TLS handshake/alert records back to peer.
                        while sock.can_send() && !tls.pending_ciphertext().is_empty() {
                            match sock.send_slice(tls.pending_ciphertext()) {
                                Ok(0) => break,
                                Ok(n) => {
                                    tls.consume_ciphertext(n);
                                    slot.last_activity_ms = now_ms;
                                }
                                Err(_) => {
                                    abort_slot = true;
                                    break;
                                }
                            }
                        }
                        if !tls.pending_ciphertext().is_empty() {
                            outcome.has_pending_work = true;
                        }

                        if !abort_slot && !self.plain_scratch.is_empty() {
                            outcome.chunks_received += 1;
                            if !on_data(idx, remote, &self.plain_scratch) {
                                abort_slot = true;
                            }
                        }
                        if status.peer_closed || status.closed || matches!(state, TcpState::CloseWait)
                        {
                            if tls.tx_flushed() {
                                sock.close();
                                slot.pending_recycle = true;
                            } else {
                                outcome.has_pending_work = true;
                            }
                        }
                    }
                    Err(_) => {
                        // Flush any TLS alert record before aborting.
                        if sock.can_send() && !tls.pending_ciphertext().is_empty() {
                            let _ = sock.send_slice(tls.pending_ciphertext());
                        }
                        abort_slot = true;
                    }
                }
            } else {
                // Plaintext TCP stream read.
                while sock.can_recv() {
                    self.plain_scratch.resize(8192, 0);
                    match sock.recv_slice(&mut self.plain_scratch) {
                        Ok(0) => break,
                        Ok(n) => {
                            slot.last_activity_ms = now_ms;
                            outcome.chunks_received += 1;
                            if !on_data(idx, remote, &self.plain_scratch[..n]) {
                                abort_slot = true;
                                break;
                            }
                        }
                        Err(_) => {
                            abort_slot = true;
                            break;
                        }
                    }
                }
                if !abort_slot && matches!(state, TcpState::CloseWait) {
                    sock.close();
                    slot.pending_recycle = true;
                }
            }

            #[cfg(not(feature = "tls"))]
            {
                while sock.can_recv() {
                    self.plain_scratch.resize(8192, 0);
                    match sock.recv_slice(&mut self.plain_scratch) {
                        Ok(0) => break,
                        Ok(n) => {
                            slot.last_activity_ms = now_ms;
                            outcome.chunks_received += 1;
                            if !on_data(idx, remote, &self.plain_scratch[..n]) {
                                abort_slot = true;
                                break;
                            }
                        }
                        Err(_) => {
                            abort_slot = true;
                            break;
                        }
                    }
                }
                if !abort_slot && matches!(state, TcpState::CloseWait) {
                    sock.close();
                    slot.pending_recycle = true;
                }
            }

            if abort_slot {
                sock.abort();
                let _ = sock.listen(self.cfg.port);
                slot.reset();
                self.active_mask[word_idx] &= !bit;
                on_closed(idx);
            }
        }
        }

        outcome
    }
}
