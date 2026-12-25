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

#[cfg(feature = "aws-s3")]
pub mod aws_s3;
#[cfg(feature = "tls")]
pub mod crypto_hw;
#[cfg(feature = "h3")]
pub mod h3_server;
#[cfg(feature = "http-client")]
pub mod http_client;
#[cfg(feature = "http")]
pub mod http_server;
#[cfg(feature = "smoltcp")]
pub mod net_smoltcp;
#[cfg(feature = "metal-net")]
pub mod net_stack;
#[cfg(feature = "quic")]
pub mod quic_net;
#[cfg(feature = "tcp-client")]
pub mod tcp_client;
#[cfg(feature = "metal-net")]
pub mod tcp_server;
#[cfg(test)]
mod tests;
#[cfg(feature = "tls")]
pub mod tls;

#[cfg(feature = "aws-s3")]
pub use crate::aws_s3::{
    AwsTokenRefresher, MetalAwsTokenRefresher, aws_credentials_reader_to_s3_provider,
    aws_credentials_to_s3_provider, calibrate_clock_from_response_date, map_http_client_error,
};
#[cfg(feature = "tls")]
pub use crate::crypto_hw::{
    HwAes128Ecb, HwAes128Gcm, HwChaCha20Hp, HwChaCha20Poly1305, HwHmacSha256, HwSha256,
    metal_crypto_features, refresh_crypto_features,
};
#[cfg(feature = "h3")]
pub use crate::h3_server::{H3Request, H3Responder, MetalH3Server};
#[cfg(feature = "http-client")]
pub use crate::http_client::{
    AWS_VPC_LINK_LOCAL_DNS, DEFAULT_HTTP_CLIENT_TCP_RX_BYTES, DEFAULT_HTTP_CLIENT_TCP_TX_BYTES,
    DnsAnswer, Http1ResponseDecoder, HttpClientError, MAX_HTTP_RESPONSE_HEADER_BYTES,
    MetalHttpClient, MetalHttpClientConfig, MetalHttpRequest, MetalHttpResponse, MetalWallClock,
    ParsedUrl, decode_dns_a_response, encode_dns_a_query, encode_http1_request,
    parse_http_date_unix_secs,
};
#[cfg(feature = "http")]
pub use crate::http_server::{
    HttpDeferredToken, HttpPollOutcome, HttpRequest, HttpResponder, HttpServerConfig,
    MAX_HTTP_SERVER_SLOTS, MetalHttpWsServer, WsReply, parse_query_usize, push_u64_ascii_str,
};
#[cfg(feature = "smoltcp")]
pub use crate::net_smoltcp::{
    EnaRxToken, EnaSmoltcp, EnaTxToken, MetalNetSmoltcp, MetalRxToken, MetalTxToken,
    VirtioNetSmoltcp, VirtioRxToken, VirtioTxToken,
};
#[cfg(feature = "metal-net")]
pub use crate::net_stack::{
    ConnTimeoutConfig, DEFAULT_ARP_HOL_COOLDOWN_MS, DEFAULT_BUSY_POLL_WINDOW,
    DEFAULT_EPHEMERAL_PORT_RANGE, DEFAULT_UDP_DATAGRAM_BYTES, IpChange, MetalNetPool,
    MetalNetStack, MetalNetWorkerSpec, MetalUdpArpGuard, MetalUdpSocket, NetPollOutcome,
    NetStackConfig, RSS_STEER_QUEUE_CAP, RssSteerConfig, SharedIpConfig, SharedRssSteer,
    SlaacRouterAdvert, StaticFallbackIpv4, StaticIpv6Config, build_icmpv6_router_solicit,
    configure_low_latency_tcp, eui64_link_local, eui64_slaac_address, parse_icmpv6_router_advert,
};
#[cfg(feature = "quic")]
pub use crate::quic_net::{MetalQuicBindError, MetalQuicCryptoProvider, MetalQuicEndpoint};
#[cfg(feature = "tcp-client")]
pub use crate::tcp_client::{
    AWS_VPC_DNS_SERVER, DEFAULT_TCP_CLIENT_RX_BYTES, DEFAULT_TCP_CLIENT_TX_BYTES,
    MetalClientStream, MetalDnsResolver, MetalNetError, MetalTcpStream, decode_dns_aaaa_answer,
    encode_dns_aaaa_query_bytes, parse_ip_address, parse_ipv4_address, parse_ipv6_address,
};
#[cfg(all(feature = "tcp-client", feature = "tls-client"))]
pub use crate::tcp_client::MetalTlsClientStream;
#[cfg(feature = "metal-net")]
pub use crate::tcp_server::{
    MAX_STREAM_SERVER_SLOTS, MetalStreamServer, StreamPollOutcome, StreamServerConfig,
};
#[cfg(feature = "tls-client")]
pub use crate::tls::build_tls13_client_config_webpki;
#[cfg(feature = "tls")]
pub use crate::tls::{
    MetalTimeProvider, MetalTlsClientSession, MetalTlsConfig, MetalTlsSession,
    TLS13_AES_128_GCM_SHA256, TLS13_CHACHA20_POLY1305_SHA256, TlsPollStatus,
    build_tls13_client_config_with_roots, build_tls13_mtls_client_config,
    build_tls13_mtls_server_config, build_tls13_server_config, fill_metal_random,
    generate_ed25519_ca, generate_self_signed_ed25519, issue_ed25519_leaf_cert,
    metal_crypto_provider, parse_pem_or_der_certs, parse_pem_or_der_private_key, seed_metal_rng,
};

#[cfg(feature = "http")]
pub use bytes;
#[cfg(feature = "aws-s3")]
pub use cloud_auth_core;
#[cfg(feature = "tcp-client")]
pub use dns_core;
pub use glommio_metal_drivers;
pub use glommio_metal_hal;
#[cfg(feature = "metal-net")]
pub use glommio_metal_runtime;
#[cfg(any(feature = "http", feature = "http-client"))]
pub use http1_core;
#[cfg(feature = "quic")]
pub use quic_core;
#[cfg(feature = "tls")]
pub use rustls;
#[cfg(feature = "tls")]
pub use rustls_pki_types;
#[cfg(feature = "aws-s3")]
pub use s3_core;
#[cfg(feature = "smoltcp")]
pub use smoltcp;
#[cfg(feature = "tls-client")]
pub use webpki_roots;
#[cfg(feature = "http")]
pub use ws_core;
