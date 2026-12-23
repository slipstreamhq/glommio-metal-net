//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` bare-metal
//! QUIC v1 (RFC 9000/9001/9002) and HTTP/3 (RFC 9114/9204) integration over
//! [`quic_core`], [`MetalUdpSocket`], and hardware-accelerated crypto kernels
//! ([`HwAes128Gcm`], [`HwAes128Ecb`], [`HwChaCha20Poly1305`], [`HwChaCha20Hp`],
//! [`HwSha256`], [`HwHmacSha256`]).

#![forbid(unsafe_code)]

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::fmt;

use quic_core::{
    ConnId, Ed25519LeafCertVerifier, Ed25519TlsSigner, PeerAddr, QuicAeadKey, QuicCipherSuite,
    QuicConfig, QuicConnection, QuicCryptoProvider, QuicEndpoint, QuicError,
    QuicHeaderProtectionKey, Tls13CertVerifier,
};
use smoltcp::{
    iface::SocketSet,
    socket::udp::BindError as UdpBindError,
    wire::{IpAddress, IpEndpoint, Ipv4Address, Ipv6Address},
};

use crate::{
    crypto_hw::{
        HwAes128Ecb, HwAes128Gcm, HwChaCha20Hp, HwChaCha20Poly1305, HwHmacSha256, HwSha256,
    },
    net_stack::{DEFAULT_UDP_DATAGRAM_BYTES, MetalUdpSocket},
    tls::fill_metal_random,
};

// ---------------------------------------------------------------------------
// Hardware-accelerated QuicCryptoProvider
// ---------------------------------------------------------------------------

struct MetalAes128GcmKey(HwAes128Gcm);

impl QuicAeadKey for MetalAes128GcmKey {
    #[inline]
    fn encrypt_in_place_detached(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut [u8]) -> [u8; 16] {
        self.0.encrypt_in_place_detached(nonce, aad, buf)
    }

    #[inline]
    fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        self.0.decrypt_in_place_detached(nonce, aad, buf, tag)
    }
}

struct MetalChaChaKey(HwChaCha20Poly1305);

impl QuicAeadKey for MetalChaChaKey {
    #[inline]
    fn encrypt_in_place_detached(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut [u8]) -> [u8; 16] {
        self.0.encrypt_in_place_detached(nonce, aad, buf)
    }

    #[inline]
    fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        self.0.decrypt_in_place_detached(nonce, aad, buf, tag)
    }
}

struct MetalAes128HpKey(HwAes128Ecb);

impl QuicHeaderProtectionKey for MetalAes128HpKey {
    #[inline]
    fn mask(&self, sample: &[u8; 16]) -> [u8; 5] {
        let out = self.0.encrypt_block(*sample);
        [out[0], out[1], out[2], out[3], out[4]]
    }
}

struct MetalChaChaHpKey(HwChaCha20Hp);

impl QuicHeaderProtectionKey for MetalChaChaHpKey {
    #[inline]
    fn mask(&self, sample: &[u8; 16]) -> [u8; 5] {
        self.0.mask(sample)
    }
}

const PREFER_AES: [QuicCipherSuite; 2] = [
    QuicCipherSuite::Aes128GcmSha256,
    QuicCipherSuite::ChaCha20Poly1305Sha256,
];
const PREFER_CHACHA: [QuicCipherSuite; 2] = [
    QuicCipherSuite::ChaCha20Poly1305Sha256,
    QuicCipherSuite::Aes128GcmSha256,
];

/// Hardware-dispatched [`QuicCryptoProvider`] backed by this crate's pure-Rust
/// AES-NI/PCLMULQDQ/AVX2/SHA-NI (`x86_64`) and ARMv8 AES/PMULL/SHA2 (`aarch64`)
/// kernels plus the lock-free bare-metal SHA-256 CTR-DRBG ([`fill_metal_random`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct MetalQuicCryptoProvider;

impl MetalQuicCryptoProvider {
    /// Creates a hardware-dispatched [`MetalQuicCryptoProvider`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl QuicCryptoProvider for MetalQuicCryptoProvider {
    #[inline]
    fn preferred_suites(&self) -> &[QuicCipherSuite] {
        if HwAes128Gcm::is_hardware_supported() {
            &PREFER_AES
        } else {
            &PREFER_CHACHA
        }
    }

    #[inline]
    fn sha256(&self, data: &[u8]) -> [u8; 32] {
        HwSha256::digest(data)
    }

    #[inline]
    fn hmac_sha256(&self, key: &[u8], first: &[u8], second: &[u8]) -> [u8; 32] {
        HwHmacSha256::new(key).sign_concat(first, &[], second)
    }

    fn aead_key(&self, suite: QuicCipherSuite, key: &[u8]) -> Box<dyn QuicAeadKey> {
        match suite {
            QuicCipherSuite::Aes128GcmSha256 => {
                let k: &[u8; 16] = key.try_into().expect("16-byte AES-128 key");
                Box::new(MetalAes128GcmKey(HwAes128Gcm::new(k)))
            }
            QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let k: &[u8; 32] = key.try_into().expect("32-byte ChaCha20 key");
                Box::new(MetalChaChaKey(HwChaCha20Poly1305::new(k)))
            }
        }
    }

    fn hp_key(&self, suite: QuicCipherSuite, hp_key: &[u8]) -> Box<dyn QuicHeaderProtectionKey> {
        match suite {
            QuicCipherSuite::Aes128GcmSha256 => {
                let k: &[u8; 16] = hp_key.try_into().expect("16-byte AES-128 HP key");
                Box::new(MetalAes128HpKey(HwAes128Ecb::new(k)))
            }
            QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let k: &[u8; 32] = hp_key.try_into().expect("32-byte ChaCha20 HP key");
                Box::new(MetalChaChaHpKey(HwChaCha20Hp::new(k)))
            }
        }
    }

    #[inline]
    fn fill_random(&self, dst: &mut [u8]) {
        fill_metal_random(dst);
    }
}

// ---------------------------------------------------------------------------
// Bare-metal QUIC v1 Endpoint over MetalUdpSocket
// ---------------------------------------------------------------------------

/// Error returned when binding a [`MetalQuicEndpoint`].
#[derive(Debug)]
pub enum MetalQuicBindError {
    /// Failed to bind the underlying bare-metal UDP socket.
    Udp(UdpBindError),
    /// Invalid QUIC / TLS key or configuration.
    Quic(QuicError),
}

impl From<UdpBindError> for MetalQuicBindError {
    fn from(e: UdpBindError) -> Self {
        Self::Udp(e)
    }
}

impl From<QuicError> for MetalQuicBindError {
    fn from(e: QuicError) -> Self {
        Self::Quic(e)
    }
}

/// Core-local bare-metal QUIC v1 endpoint pairing a [`MetalUdpSocket`] with a
/// hardware-accelerated [`quic_core::QuicEndpoint`] and pre-allocated
/// ingress/egress datagram scratch buffers (zero per-packet heap allocation).
pub struct MetalQuicEndpoint {
    udp: MetalUdpSocket,
    endpoint: QuicEndpoint,
    rx_buf: [u8; DEFAULT_UDP_DATAGRAM_BYTES],
    tx_buf: [u8; DEFAULT_UDP_DATAGRAM_BYTES],
}

impl fmt::Debug for MetalQuicEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalQuicEndpoint")
            .field("local_port", &self.udp.local_port())
            .field("active_connections", &self.endpoint.connection_count())
            .field("rx_datagrams", &self.udp.rx_datagrams())
            .field("tx_datagrams", &self.udp.tx_datagrams())
            .finish()
    }
}

impl MetalQuicEndpoint {
    /// Binds a hardware-accelerated QUIC v1 server on UDP `port` using an
    /// Ed25519 PKCS#8 private key (`pkcs8_key_der`) and X.509 DER certificate
    /// chain (`cert_chain_der`).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_server(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
        core_id: u8,
        max_connections: usize,
        cert_chain_der: Vec<Vec<u8>>,
        pkcs8_key_der: &[u8],
        alpn_protocols: Vec<Vec<u8>>,
    ) -> Result<Self, MetalQuicBindError> {
        let signer = Arc::new(Ed25519TlsSigner::from_pkcs8_der(
            pkcs8_key_der,
            cert_chain_der,
        )?);
        let cfg = QuicConfig::server(
            Arc::new(MetalQuicCryptoProvider::new()),
            signer,
            alpn_protocols,
        );
        Self::bind_with_config(
            sockets,
            port,
            rx_slots,
            tx_slots,
            cfg,
            core_id,
            max_connections,
        )
        .map_err(MetalQuicBindError::Udp)
    }

    /// Binds a dual server + client hardware-accelerated QUIC v1 peer endpoint
    /// on a single UDP `port` (accepting inbound peer QUIC connections AND
    /// initiating outbound connections via [`Self::connect`]).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_peer(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
        core_id: u8,
        max_connections: usize,
        cert_chain_der: Vec<Vec<u8>>,
        pkcs8_key_der: &[u8],
        verifier: Arc<dyn Tls13CertVerifier>,
        alpn_protocols: Vec<Vec<u8>>,
    ) -> Result<Self, MetalQuicBindError> {
        let signer = Arc::new(Ed25519TlsSigner::from_pkcs8_der(
            pkcs8_key_der,
            cert_chain_der,
        )?);
        let mut cfg = QuicConfig::server(
            Arc::new(MetalQuicCryptoProvider::new()),
            signer,
            alpn_protocols,
        );
        cfg.client_verifier = Some(verifier);
        Self::bind_with_config(
            sockets,
            port,
            rx_slots,
            tx_slots,
            cfg,
            core_id,
            max_connections,
        )
        .map_err(MetalQuicBindError::Udp)
    }

    /// Binds a dual server + client QUIC v1 peer endpoint verifying peer leaf
    /// Ed25519 certificates (optionally pinned to `pinned_leaf_der`).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_peer_ed25519(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
        core_id: u8,
        max_connections: usize,
        cert_chain_der: Vec<Vec<u8>>,
        pkcs8_key_der: &[u8],
        pinned_leaf_der: Option<Vec<u8>>,
        alpn_protocols: Vec<Vec<u8>>,
    ) -> Result<Self, MetalQuicBindError> {
        let verifier: Arc<dyn Tls13CertVerifier> =
            Arc::new(Ed25519LeafCertVerifier { pinned_leaf_der });
        Self::bind_peer(
            sockets,
            port,
            rx_slots,
            tx_slots,
            core_id,
            max_connections,
            cert_chain_der,
            pkcs8_key_der,
            verifier,
            alpn_protocols,
        )
    }

    /// Initiates an outbound client QUIC v1 connection to `peer` on this endpoint.
    pub fn connect(
        &mut self,
        peer: PeerAddr,
        server_name: alloc::string::String,
        now_us: u64,
    ) -> Result<ConnId, QuicError> {
        self.endpoint.connect(peer, server_name, now_us)
    }

    /// Binds a QUIC v1 endpoint (server or client) with a custom [`QuicConfig`].
    pub fn bind_with_config(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
        cfg: QuicConfig,
        core_id: u8,
        max_connections: usize,
    ) -> Result<Self, UdpBindError> {
        let udp = MetalUdpSocket::bind(sockets, port, rx_slots, tx_slots)?;
        let endpoint = QuicEndpoint::new(cfg, core_id, max_connections);
        Ok(Self {
            udp,
            endpoint,
            rx_buf: [0u8; DEFAULT_UDP_DATAGRAM_BYTES],
            tx_buf: [0u8; DEFAULT_UDP_DATAGRAM_BYTES],
        })
    }

    /// Underlying [`MetalUdpSocket`].
    #[inline]
    pub const fn udp(&self) -> &MetalUdpSocket {
        &self.udp
    }

    /// Underlying sans-IO [`QuicEndpoint`].
    #[inline]
    pub const fn endpoint(&self) -> &QuicEndpoint {
        &self.endpoint
    }

    /// Mutable reference to the underlying sans-IO [`QuicEndpoint`].
    #[inline]
    pub fn endpoint_mut(&mut self) -> &mut QuicEndpoint {
        &mut self.endpoint
    }

    /// Drains all queued inbound UDP datagrams from `sockets`, decrypts and
    /// feeds them into [`QuicEndpoint`], and invokes `on_conn(conn_id, conn)`
    /// for each connection that processed a datagram.
    ///
    /// Returns the number of UDP datagrams consumed.
    pub fn poll_ingress(
        &mut self,
        sockets: &mut SocketSet<'_>,
        now_us: u64,
        on_conn: impl FnMut(ConnId, &mut QuicConnection),
    ) -> usize {
        self.poll_ingress_filtered(sockets, now_us, |_| true, on_conn)
    }

    /// Like [`Self::poll_ingress`], but enforces a pre-handshake peer filter
    /// `allow_peer(remote_endpoint)` before feeding any datagram into QUIC.
    pub fn poll_ingress_filtered(
        &mut self,
        sockets: &mut SocketSet<'_>,
        now_us: u64,
        allow_peer: impl Fn(IpEndpoint) -> bool,
        mut on_conn: impl FnMut(ConnId, &mut QuicConnection),
    ) -> usize {
        let mut count = 0usize;
        while let Some((len, remote)) = self.udp.try_recv_in_place(sockets, |data, ep| {
            let take = data.len().min(self.rx_buf.len());
            self.rx_buf[..take].copy_from_slice(&data[..take]);
            (take, ep)
        }) {
            if !allow_peer(remote) {
                continue;
            }
            count += 1;
            let peer = match remote.addr {
                IpAddress::Ipv4(v4) => PeerAddr::v4(v4.octets(), remote.port),
                IpAddress::Ipv6(v6) => PeerAddr::v6(v6.octets(), remote.port),
            };
            if let Ok(Some(cid)) =
                self.endpoint
                    .recv_datagram(now_us, peer, &mut self.rx_buf[..len])
                && let Some(conn) = self.endpoint.get_mut(cid)
            {
                on_conn(cid, conn);
            }
        }
        count
    }

    /// Drives expired QUIC loss/PTO/idle timers and flushes all ready outbound
    /// QUIC datagrams onto the bound [`MetalUdpSocket`].
    ///
    /// Returns the number of UDP datagrams transmitted.
    pub fn flush_egress(&mut self, sockets: &mut SocketSet<'_>, now_us: u64) -> usize {
        self.endpoint.handle_timeout(now_us);
        let mut sent = 0usize;
        while let Some((_cid, peer, n)) = self.endpoint.poll_transmit(now_us, &mut self.tx_buf) {
            let ip = if peer.is_v6 {
                IpAddress::Ipv6(Ipv6Address::from_octets(peer.ip))
            } else if let Some(v4) = peer.as_v4() {
                IpAddress::Ipv4(Ipv4Address::from_octets(v4))
            } else {
                continue;
            };
            let dest = IpEndpoint::new(ip, peer.port);
            if self.udp.try_send(sockets, dest, &self.tx_buf[..n]).is_err() {
                break;
            }
            sent += 1;
        }
        sent
    }

    /// Earliest QUIC timer deadline (`us`) across all active connections.
    #[inline]
    pub fn next_timeout_us(&self, now_us: u64) -> Option<u64> {
        self.endpoint.next_timeout_us(now_us)
    }
}

#[cfg(test)]
mod tests {
    use alloc::{string::ToString as _, vec};

    use quic_core::{Ed25519LeafCertVerifier, H3_ALPN, H3Connection, H3Event};

    use super::*;
    use crate::tls::{generate_self_signed_ed25519, seed_metal_rng};

    #[test]
    fn metal_quic_crypto_provider_runs_full_h3_handshake_and_16k_bulk() {
        seed_metal_rng(b"metal-quic-unit-test-seed");
        let (cert_der, pkcs8_der) = generate_self_signed_ed25519("metal.local", &[[10, 0, 2, 15]]);
        let provider: Arc<dyn QuicCryptoProvider> = Arc::new(MetalQuicCryptoProvider::new());
        let signer = Arc::new(
            Ed25519TlsSigner::from_pkcs8_der(pkcs8_der.secret_der(), vec![cert_der.to_vec()])
                .expect("Ed25519 signer"),
        );
        let verifier = Arc::new(Ed25519LeafCertVerifier {
            pinned_leaf_der: Some(cert_der.to_vec()),
        });

        let mut server = QuicEndpoint::new(
            QuicConfig::server(Arc::clone(&provider), signer, vec![H3_ALPN.to_vec()]),
            2,
            8,
        );
        let mut client = QuicEndpoint::new(
            QuicConfig::client(provider, verifier, vec![H3_ALPN.to_vec()]),
            0,
            8,
        );
        let cli_addr = PeerAddr::v4([10, 0, 2, 2], 45_000);
        let srv_addr = PeerAddr::v4([10, 0, 2, 15], 8443);

        let mut now_us = 1_000u64;
        let cid = client
            .connect(srv_addr, "metal.local".to_string(), now_us)
            .unwrap();

        let mut h3_cli = H3Connection::new(false);
        let mut h3_srv = H3Connection::new(true);
        let mut req_sent = false;
        let mut req_sid = 0u64;
        let mut got_status = 0u16;
        let mut got_body = Vec::new();
        let bulk = vec![b'M'; 16_384];
        let mut tx_buf = [0u8; 1500];

        for _ in 0..80 {
            while let Some((_, _, n)) = client.poll_transmit(now_us, &mut tx_buf) {
                let _ = server.recv_datagram(now_us, cli_addr, &mut tx_buf[..n]);
            }
            if let Some(&srv_cid) = server.conn_ids().first()
                && let Some(conn) = server.get_mut(srv_cid)
            {
                while let Ok(Some(ev)) = h3_srv.poll(conn) {
                    if let H3Event::Request {
                        stream_id, path, ..
                    } = ev
                    {
                        assert_eq!(path, "/bench/bulk?bytes=16384");
                        h3_srv
                            .send_response(
                                conn,
                                stream_id,
                                200,
                                &[("content-type", "application/octet-stream")],
                                &bulk,
                                true,
                            )
                            .unwrap();
                    }
                }
            }
            while let Some((_, _, n)) = server.poll_transmit(now_us, &mut tx_buf) {
                let _ = client.recv_datagram(now_us, srv_addr, &mut tx_buf[..n]);
            }
            if let Some(conn) = client.get_mut(cid) {
                if conn.is_established() && !req_sent {
                    req_sent = true;
                    req_sid = h3_cli
                        .send_request(
                            conn,
                            "GET",
                            "/bench/bulk?bytes=16384",
                            "metal.local:8443",
                            &[],
                            &[],
                            true,
                        )
                        .unwrap();
                }
                while let Ok(Some(ev)) = h3_cli.poll(conn) {
                    match ev {
                        H3Event::Response {
                            stream_id, status, ..
                        } if stream_id == req_sid => {
                            got_status = status;
                        }
                        H3Event::Data {
                            stream_id, data, ..
                        } if stream_id == req_sid => {
                            got_body.extend_from_slice(&data);
                        }
                        _ => {}
                    }
                }
            }
            if got_body.len() == 16_384 {
                break;
            }
            now_us += 500;
            client.handle_timeout(now_us);
            server.handle_timeout(now_us);
        }

        assert_eq!(got_status, 200);
        assert_eq!(got_body, bulk);
        if HwAes128Gcm::is_hardware_supported() {
            assert_eq!(
                client.get(cid).unwrap().cipher_suite(),
                QuicCipherSuite::Aes128GcmSha256
            );
        }
    }
}
