//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` reusable Layer 3
//! bare-metal HTTP/3 (QUIC v1 RFC 9000/9001/9002 + RFC 9114/9204) server over
//! [`MetalQuicEndpoint`] and [`quic_core::H3Connection`].

#![forbid(unsafe_code)]

use alloc::{collections::BTreeMap, string::String, vec, vec::Vec};
use core::fmt;

use quic_core::{ConnId, H3_ALPN, H3Connection, H3Event, QuicConnection};
use smoltcp::iface::SocketSet;

use crate::quic_net::{MetalQuicBindError, MetalQuicEndpoint};

/// Incoming HTTP/3 request passed to the [`MetalH3Server::poll`] callback.
#[derive(Debug, Clone, Copy)]
pub struct H3Request<'a> {
    /// QUIC connection handle.
    pub conn_id: ConnId,
    /// Client-initiated bidirectional QUIC stream ID.
    pub stream_id: u64,
    /// HTTP method (`GET`, `POST`, etc.).
    pub method: &'a str,
    /// Raw `:path` pseudo-header including optional query string.
    pub raw_path: &'a str,
    /// Path component before `?`.
    pub path: &'a str,
}

/// Zero-allocation response builder passed to the [`MetalH3Server::poll`]
/// callback.
pub struct H3Responder<'a> {
    conn: &'a mut QuicConnection,
    h3: &'a mut H3Connection,
    stream_id: u64,
    /// Reusable per-server formatting buffer (write dynamic responses here and
    /// call [`Self::respond_scratch`] to avoid per-request heap allocation).
    pub scratch: &'a mut String,
    responded: bool,
}

impl fmt::Debug for H3Responder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("H3Responder")
            .field("stream_id", &self.stream_id)
            .field("responded", &self.responded)
            .finish_non_exhaustive()
    }
}

impl H3Responder<'_> {
    /// Sends an HTTP/3 response (`HEADERS` + `DATA` + `FIN`) with `status`,
    /// `content_type`, and `body`.
    pub fn respond(&mut self, status: u16, content_type: &str, body: &[u8]) {
        self.responded = true;
        let _ = self.h3.send_response(
            self.conn,
            self.stream_id,
            status,
            &[("content-type", content_type)],
            body,
            true,
        );
    }

    /// Sends the contents currently formatted in [`Self::scratch`] as an HTTP/3
    /// response (`HEADERS` + `DATA` + `FIN`).
    pub fn respond_scratch(&mut self, status: u16, content_type: &str) {
        self.responded = true;
        let _ = self.h3.send_response(
            self.conn,
            self.stream_id,
            status,
            &[("content-type", content_type)],
            self.scratch.as_bytes(),
            true,
        );
    }
}

/// Reusable core-local HTTP/3 server bound to a UDP port over
/// [`MetalQuicEndpoint`], automatically managing per-connection [`H3Connection`]
/// state and closed-connection reaping.
pub struct MetalH3Server {
    quic: MetalQuicEndpoint,
    conns: BTreeMap<ConnId, H3Connection>,
    requests_served: u64,
    scratch: String,
}

impl fmt::Debug for MetalH3Server {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalH3Server")
            .field("quic", &self.quic)
            .field("h3_sessions", &self.conns.len())
            .field("requests_served", &self.requests_served)
            .finish()
    }
}

impl MetalH3Server {
    /// Binds an HTTP/3 server on UDP `port` for logical RSS core `core_id`
    /// using an Ed25519 X.509 DER certificate and PKCS#8 private key.
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
        core_id: u8,
        max_connections: usize,
        cert_der: Vec<u8>,
        pkcs8_key_der: &[u8],
    ) -> Result<Self, MetalQuicBindError> {
        let quic = MetalQuicEndpoint::bind_server(
            sockets,
            port,
            rx_slots,
            tx_slots,
            core_id,
            max_connections,
            vec![cert_der],
            pkcs8_key_der,
            vec![H3_ALPN.to_vec()],
        )?;
        Ok(Self {
            quic,
            conns: BTreeMap::new(),
            requests_served: 0,
            scratch: String::with_capacity(512),
        })
    }

    /// Underlying [`MetalQuicEndpoint`].
    #[inline]
    pub const fn endpoint(&self) -> &MetalQuicEndpoint {
        &self.quic
    }

    /// Total HTTP/3 requests served on this core.
    #[inline]
    pub const fn requests_served(&self) -> u64 {
        self.requests_served
    }

    /// Earliest QUIC timer deadline (`us`) across active connections, if any.
    #[inline]
    pub fn next_timeout_us(&self, now_us: u64) -> Option<u64> {
        self.quic.next_timeout_us(now_us)
    }

    /// Processes inbound QUIC datagrams, invokes `on_request` for every
    /// completed HTTP/3 request, drives QUIC timers, flushes outbound datagrams,
    /// and reaps closed HTTP/3 sessions.
    ///
    /// Returns `(rx_datagrams, tx_datagrams)`.
    pub fn poll(
        &mut self,
        sockets: &mut SocketSet<'_>,
        now_us: u64,
        mut on_request: impl FnMut(H3Request<'_>, &mut H3Responder<'_>),
    ) -> (usize, usize) {
        let conns = &mut self.conns;
        let requests_served = &mut self.requests_served;
        let scratch = &mut self.scratch;

        let rx = self.quic.poll_ingress(sockets, now_us, |cid, conn| {
            let h3 = conns.entry(cid).or_insert_with(|| H3Connection::new(true));
            while let Ok(Some(ev)) = h3.poll(conn) {
                if let H3Event::Request {
                    stream_id,
                    method,
                    path,
                    ..
                } = ev
                {
                    *requests_served = requests_served.saturating_add(1);
                    let route = path.split('?').next().unwrap_or(path.as_str());
                    scratch.clear();
                    let req = H3Request {
                        conn_id: cid,
                        stream_id,
                        method: &method,
                        raw_path: &path,
                        path: route,
                    };
                    let mut responder = H3Responder {
                        conn,
                        h3,
                        stream_id,
                        scratch,
                        responded: false,
                    };
                    on_request(req, &mut responder);
                    if !responder.responded {
                        responder.respond(404, "text/plain", b"not found\n");
                    }
                }
            }
        });

        let tx = self.quic.flush_egress(sockets, now_us);
        if !self.conns.is_empty() {
            let ep = self.quic.endpoint();
            self.conns.retain(|cid, _| ep.get(*cid).is_some());
        }
        (rx, tx)
    }
}
