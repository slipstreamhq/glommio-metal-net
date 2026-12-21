# `glommio-metal-net`

Pure-Rust `#![no_std]` + `alloc` Layer 3 bare-metal networking, hardware cryptography, TLS 1.3, QUIC v1, and reusable HTTP/1.1, WebSocket, and HTTP/3 servers for Glommio unikernels.

## Components

- **`crypto_hw` (`tls` feature):** Runtime-dispatched pure-Rust `#![no_std]` hardware crypto kernels (`AES-NI` + `PCLMULQDQ`, `AVX2`/`SSE2` ChaCha20, `SHA-NI` on `x86_64`; ARMv8 `AES` + `PMULL` + `NEON` + `SHA2` on `aarch64`) plus constant-time software fallbacks. Zero C dependencies.
- **`net_smoltcp` (`smoltcp` feature):** Zero-copy `smoltcp::phy::Device` adapters over `glommio-metal-drivers::MetalNic` (`VirtioNet`, `EnaDevice`, `EnaQueuePair`).
- **`net_stack` (`metal-net` feature):** Per-core `MetalNetStack`, multi-queue RSS `MetalNetPool` with lock-free DHCPv4 + ARP snooping (`SharedIpConfig`), adaptive NAPI busy-poll + MSI-X `HLT`, and zero-copy `MetalUdpSocket`.
- **`tls` (`tls` feature, `#![forbid(unsafe_code)]`):** Pure-Rust `#![no_std]` TLS 1.3 server (`MetalTlsSession` over `rustls` `UnbufferedServerConnection`), lock-free SHA-256 CTR-DRBG CSPRNG, and on-boot self-signed Ed25519 X.509 v3 certificate minting.
- **`quic_net` (`quic` feature, `#![forbid(unsafe_code)]`):** Hardware-accelerated `MetalQuicCryptoProvider` and `MetalQuicEndpoint` bridging `quic-core` onto `MetalUdpSocket`.
- **`http_server` (`http` feature, `#![forbid(unsafe_code)]`):** Reusable multi-connection HTTP/1.1 keep-alive, TLS 1.3 HTTPS, and RFC 6455 WebSocket (`ws-core`) server with 64-bit active-slot bitmask scanning and Slowloris idle timeouts.
- **`h3_server` (`h3` feature, `#![forbid(unsafe_code)]`):** Reusable HTTP/3 server over `MetalQuicEndpoint` and `quic_core::H3Connection` with zero-alloc scratch formatting and automatic closed-connection reaping.

## License

Dual-licensed under `Apache-2.0 OR MIT`.
