//! # `glommio-metal-net`
//!
//! Pure-Rust `#![no_std]` + `alloc` Layer 3 networking, hardware cryptography,
//! TLS 1.3, QUIC v1, and reusable HTTP/1.1, WebSocket, and HTTP/3 servers for
//! bare-metal Glommio unikernels over [`glommio_metal_drivers`].

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

#[cfg(test)]
extern crate std;

#[cfg(feature = "tls")]
pub mod crypto_hw;
#[cfg(feature = "h3")]
pub mod h3_server;
#[cfg(feature = "http")]
pub mod http_server;
#[cfg(feature = "smoltcp")]
pub mod net_smoltcp;
#[cfg(feature = "metal-net")]
pub mod net_stack;
#[cfg(feature = "quic")]
pub mod quic_net;
#[cfg(test)]
mod tests;
#[cfg(feature = "tls")]
pub mod tls;

#[cfg(feature = "tls")]
pub use crate::crypto_hw::{
    HwAes128Ecb, HwAes128Gcm, HwChaCha20Hp, HwChaCha20Poly1305, HwHmacSha256, HwSha256,
    metal_crypto_features, refresh_crypto_features,
};
#[cfg(feature = "h3")]
pub use crate::h3_server::{H3Request, H3Responder, MetalH3Server};
#[cfg(feature = "http")]
pub use crate::http_server::{
    HttpPollOutcome, HttpRequest, HttpResponder, HttpServerConfig, MetalHttpWsServer, WsReply,
    parse_query_usize, push_u64_ascii_str,
};
#[cfg(feature = "smoltcp")]
pub use crate::net_smoltcp::{
    EnaRxToken, EnaSmoltcp, EnaTxToken, MetalNetSmoltcp, MetalRxToken, MetalTxToken,
    VirtioNetSmoltcp, VirtioRxToken, VirtioTxToken,
};
#[cfg(feature = "metal-net")]
pub use crate::net_stack::{
    ConnTimeoutConfig, DEFAULT_BUSY_POLL_WINDOW, DEFAULT_UDP_DATAGRAM_BYTES, IpChange,
    MetalNetPool, MetalNetStack, MetalNetWorkerSpec, MetalUdpSocket, NetPollOutcome,
    NetStackConfig, SharedIpConfig, StaticFallbackIpv4, configure_low_latency_tcp,
};
#[cfg(feature = "quic")]
pub use crate::quic_net::{MetalQuicBindError, MetalQuicCryptoProvider, MetalQuicEndpoint};
#[cfg(feature = "tls")]
pub use crate::tls::{
    MetalTimeProvider, MetalTlsSession, TLS13_AES_128_GCM_SHA256, TLS13_CHACHA20_POLY1305_SHA256,
    TlsPollStatus, build_tls13_server_config, fill_metal_random, generate_self_signed_ed25519,
    metal_crypto_provider, seed_metal_rng,
};

#[cfg(feature = "http")]
pub use bytes;
pub use glommio_metal_drivers;
pub use glommio_metal_hal;
#[cfg(feature = "metal-net")]
pub use glommio_metal_runtime;
#[cfg(feature = "quic")]
pub use quic_core;
#[cfg(feature = "tls")]
pub use rustls;
#[cfg(feature = "tls")]
pub use rustls_pki_types;
#[cfg(feature = "smoltcp")]
pub use smoltcp;
#[cfg(feature = "http")]
pub use ws_core;
