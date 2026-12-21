//! Host unit tests for `glommio-metal-net` (TLS 1.3 handshake/bulk, SharedIpConfig
//! lock-free IPv4/ARP sync, and HTTP/1.1 keep-alive/query parsing).

#[cfg(feature = "tls")]
#[test]
fn pure_rust_no_std_tls13_handshake_x509_verification_and_data_exchange() {
    use alloc::{sync::Arc, vec, vec::Vec};
    use rustls::{
        ClientConfig, RootCertStore,
        client::UnbufferedClientConnection,
        unbuffered::{ConnectionState, EncodeError, EncryptError},
        version::TLS13,
    };
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsSession, build_tls13_server_config,
        generate_self_signed_ed25519, metal_crypto_provider, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-net-unit-test-entropy-2026");

    fn test_unix_secs() -> u64 {
        1_766_000_000
    }

    let (cert, key) =
        generate_self_signed_ed25519("metal.local", &[[127, 0, 0, 1], [10, 0, 2, 15]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_unix_secs));

    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("build TLS 1.3 ServerConfig");
    let mut server = MetalTlsSession::new(server_cfg).expect("MetalTlsSession::new");

    let mut roots = RootCertStore::empty();
    roots
        .add(cert)
        .expect("parse self-signed Ed25519 X.509 v3 DER");
    let client_cfg = Arc::new(
        ClientConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
            .with_protocol_versions(&[&TLS13])
            .expect("TLS 1.3 protocol version")
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let sni = ServerName::try_from("metal.local").expect("valid DNS name");
    let mut client =
        UnbufferedClientConnection::new(client_cfg, sni).expect("UnbufferedClientConnection::new");

    let mut c_rx = Vec::<u8>::new();
    let mut c_plain_rx = Vec::<u8>::new();
    let mut s_plain_rx = Vec::<u8>::new();
    let mut client_sent_req = false;
    let mut server_sent_resp = false;
    let mut scratch = [0u8; 4096];

    for _ in 0..64 {
        loop {
            let st = client.process_tls_records(&mut c_rx);
            let mut discard = st.discard;
            let state = st.state.expect("client TLS state");
            let mut again = false;
            match state {
                ConnectionState::EncodeTlsData(mut enc) => {
                    let n = match enc.encode(&mut scratch) {
                        Ok(n) => n,
                        Err(EncodeError::InsufficientSize(req)) => {
                            let mut big = vec![0u8; req.required_size];
                            let n = enc.encode(&mut big).unwrap();
                            server.feed_ciphertext(&big[..n]);
                            0
                        }
                        Err(EncodeError::AlreadyEncoded) => 0,
                    };
                    if n > 0 {
                        server.feed_ciphertext(&scratch[..n]);
                    }
                    again = true;
                }
                ConnectionState::TransmitTlsData(tx) => {
                    tx.done();
                    again = true;
                }
                ConnectionState::ReadTraffic(mut rt) => {
                    while let Some(rec) = rt.next_record() {
                        let rec = rec.expect("client decrypt");
                        discard += rec.discard;
                        c_plain_rx.extend_from_slice(rec.payload);
                    }
                    again = true;
                }
                ConnectionState::WriteTraffic(mut wt) => {
                    if !client_sent_req {
                        client_sent_req = true;
                        let req = b"GET /health HTTP/1.1\r\nHost: metal.local\r\n\r\n";
                        let n = match wt.encrypt(req, &mut scratch) {
                            Ok(n) => n,
                            Err(EncryptError::InsufficientSize(e)) => panic!("unexpected {e:?}"),
                            Err(e) => panic!("encrypt error {e:?}"),
                        };
                        server.feed_ciphertext(&scratch[..n]);
                    }
                }
                ConnectionState::BlockedHandshake
                | ConnectionState::PeerClosed
                | ConnectionState::Closed => {}
                _ => {}
            }
            if discard > 0 {
                c_rx.drain(..discard);
                if !c_rx.is_empty() {
                    again = true;
                }
            }
            if !again {
                break;
            }
        }

        let s_status = server.poll(&mut s_plain_rx).expect("server TLS poll");
        if s_status.handshake_complete
            && !server_sent_resp
            && s_plain_rx.starts_with(b"GET /health")
        {
            server_sent_resp = true;
            server.queue_plaintext(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n");
            server.queue_close_notify();
            let _ = server
                .poll(&mut s_plain_rx)
                .expect("server encrypt response");
        }
        let pending = server.pending_ciphertext().to_vec();
        if !pending.is_empty() {
            c_rx.extend_from_slice(&pending);
            server.consume_ciphertext(pending.len());
        }
        if c_plain_rx == b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n" {
            break;
        }
    }

    assert_eq!(
        s_plain_rx,
        b"GET /health HTTP/1.1\r\nHost: metal.local\r\n\r\n"
    );
    assert_eq!(
        c_plain_rx,
        b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n"
    );
}

#[cfg(feature = "tls")]
#[test]
fn pure_rust_tls13_bulk_16k_both_aes128_gcm_and_chacha20_poly1305() {
    use alloc::{sync::Arc, vec, vec::Vec};
    use rustls::{
        ClientConfig, RootCertStore,
        client::UnbufferedClientConnection,
        unbuffered::{ConnectionState, EncodeError, EncryptError},
        version::TLS13,
    };
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsSession, TLS13_AES_128_GCM_SHA256,
        TLS13_CHACHA20_POLY1305_SHA256, build_tls13_server_config, generate_self_signed_ed25519,
        metal_crypto_provider, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-net-bulk-cipher-test-2026");

    fn test_unix_secs() -> u64 {
        1_766_000_000
    }

    let (cert, key) = generate_self_signed_ed25519("metal.local", &[[127, 0, 0, 1]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_unix_secs));
    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("build TLS 1.3 ServerConfig");

    let bulk_payload: Vec<u8> = (0..16_384).map(|i| ((i * 37) ^ 0x5A) as u8).collect();

    for (suite_name, suite) in [
        ("TLS_AES_128_GCM_SHA256", TLS13_AES_128_GCM_SHA256),
        (
            "TLS_CHACHA20_POLY1305_SHA256",
            TLS13_CHACHA20_POLY1305_SHA256,
        ),
    ] {
        let mut server = MetalTlsSession::new(Arc::clone(&server_cfg)).expect("server session");
        let mut roots = RootCertStore::empty();
        roots.add(cert.clone()).expect("root cert");

        let mut client_provider = metal_crypto_provider();
        client_provider.cipher_suites = vec![suite];
        let client_cfg = Arc::new(
            ClientConfig::builder_with_details(
                Arc::new(client_provider),
                Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
            )
            .with_protocol_versions(&[&TLS13])
            .expect("TLS 1.3")
            .with_root_certificates(roots)
            .with_no_client_auth(),
        );
        let sni = ServerName::try_from("metal.local").expect("SNI");
        let mut client =
            UnbufferedClientConnection::new(client_cfg, sni).expect("client connection");

        let mut c_rx = Vec::<u8>::new();
        let mut c_plain_rx = Vec::<u8>::new();
        let mut s_plain_rx = Vec::<u8>::new();
        let mut client_sent_req = false;
        let mut server_sent_resp = false;
        let mut scratch = vec![0u8; 24_576];

        for _ in 0..128 {
            loop {
                let st = client.process_tls_records(&mut c_rx);
                let mut discard = st.discard;
                let state = st.state.expect("client state");
                let mut again = false;
                match state {
                    ConnectionState::EncodeTlsData(mut enc) => {
                        let n = match enc.encode(&mut scratch) {
                            Ok(n) => n,
                            Err(EncodeError::InsufficientSize(req)) => {
                                let mut big = vec![0u8; req.required_size];
                                let n = enc.encode(&mut big).unwrap();
                                server.feed_ciphertext(&big[..n]);
                                0
                            }
                            Err(EncodeError::AlreadyEncoded) => 0,
                        };
                        if n > 0 {
                            server.feed_ciphertext(&scratch[..n]);
                        }
                        again = true;
                    }
                    ConnectionState::TransmitTlsData(tx) => {
                        tx.done();
                        again = true;
                    }
                    ConnectionState::ReadTraffic(mut rt) => {
                        while let Some(rec) = rt.next_record() {
                            let rec = rec.expect("client decrypt");
                            discard += rec.discard;
                            c_plain_rx.extend_from_slice(rec.payload);
                        }
                        again = true;
                    }
                    ConnectionState::WriteTraffic(mut wt) if !client_sent_req => {
                        client_sent_req = true;
                        let n = match wt.encrypt(&bulk_payload[..4096], &mut scratch) {
                            Ok(n) => n,
                            Err(EncryptError::InsufficientSize(e)) => panic!("{e:?}"),
                            Err(e) => panic!("{e:?}"),
                        };
                        server.feed_ciphertext(&scratch[..n]);
                    }
                    _ => {}
                }
                if discard > 0 {
                    c_rx.drain(..discard);
                    if !c_rx.is_empty() {
                        again = true;
                    }
                }
                if !again {
                    break;
                }
            }

            let s_status = server.poll(&mut s_plain_rx).expect("server poll");
            if s_status.handshake_complete && !server_sent_resp && s_plain_rx.len() == 4096 {
                server_sent_resp = true;
                server.queue_plaintext(&bulk_payload);
                server.queue_close_notify();
                let _ = server.poll(&mut s_plain_rx).expect("server encrypt bulk");
            }
            let pending = server.pending_ciphertext().to_vec();
            if !pending.is_empty() {
                c_rx.extend_from_slice(&pending);
                server.consume_ciphertext(pending.len());
            }
            if c_plain_rx.len() == bulk_payload.len() {
                break;
            }
        }

        assert_eq!(
            s_plain_rx.as_slice(),
            &bulk_payload[..4096],
            "server rx mismatch for {suite_name}"
        );
        assert_eq!(
            c_plain_rx, bulk_payload,
            "client 16 KiB bulk rx mismatch for {suite_name}"
        );
    }
}

#[cfg(feature = "metal-net")]
#[test]
fn shared_ip_config_publishes_and_clears_lock_free_for_rss_workers() {
    use smoltcp::wire::{Ipv4Address, Ipv4Cidr};

    use crate::SharedIpConfig;

    let shared = SharedIpConfig::new();
    assert_eq!(shared.version(), 0);
    assert_eq!(shared.snapshot(), (0, None));

    let cidr = Ipv4Cidr::new(Ipv4Address::new(10, 0, 2, 15), 24);
    let gw = Some(Ipv4Address::new(10, 0, 2, 2));
    shared.publish(cidr, gw);
    assert_eq!(shared.version(), 2);
    assert_eq!(shared.snapshot(), (2, Some((cidr, gw))));

    shared.clear();
    assert_eq!(shared.version(), 4);
    assert_eq!(shared.snapshot(), (4, None));
}

#[cfg(feature = "metal-net")]
#[test]
fn shared_ip_config_publishes_and_deduplicates_arp_peers_lock_free() {
    use smoltcp::wire::Ipv4Address;

    use crate::SharedIpConfig;

    let shared = SharedIpConfig::new();
    let gw = Ipv4Address::new(10, 0, 2, 2);
    let mac1 = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let mac2 = [0x52, 0x54, 0x00, 0x12, 0x34, 0x99];

    assert_eq!(shared.arp_version(), 0);
    assert!(shared.publish_arp(gw, mac1));
    assert_eq!(shared.arp_version(), 1);
    assert!(!shared.publish_arp(gw, mac1));
    assert_eq!(shared.arp_version(), 1);
    assert!(shared.publish_arp(gw, mac2));
    assert_eq!(shared.arp_version(), 2);

    let (ver, entries, count) = shared.arp_snapshot();
    assert_eq!(ver, 2);
    assert_eq!(count, 1);
    assert_eq!(entries[0], (gw, mac2));
}

#[cfg(feature = "http")]
#[test]
fn http_server_helpers_parse_keepalive_content_length_and_queries() {
    use crate::http_server::{
        parse_content_length, parse_query_usize, push_u64_ascii_str, should_keep_alive,
    };

    assert!(should_keep_alive(
        "GET /health HTTP/1.1\r\nHost: x\r\n",
        "HTTP/1.1"
    ));
    assert!(!should_keep_alive(
        "GET /health HTTP/1.1\r\nConnection: close\r\n",
        "HTTP/1.1"
    ));
    assert!(!should_keep_alive(
        "GET /health HTTP/1.0\r\nHost: x\r\n",
        "HTTP/1.0"
    ));
    assert!(should_keep_alive(
        "GET /health HTTP/1.0\r\nConnection: keep-alive\r\n",
        "HTTP/1.0"
    ));
    assert_eq!(
        parse_content_length("POST /api HTTP/1.1\r\nContent-Length: 42\r\n"),
        42
    );
    assert_eq!(
        parse_query_usize("/bench/bulk?bytes=16384", "bytes", 1024),
        16384
    );
    assert_eq!(parse_query_usize("/bench/wal?pages=256&qd=32", "qd", 1), 32);
    assert_eq!(parse_query_usize("/health", "qd", 7), 7);

    let mut s = alloc::string::String::new();
    push_u64_ascii_str(&mut s, 0);
    s.push(',');
    push_u64_ascii_str(&mut s, 987_654_321);
    assert_eq!(s, "0,987654321");
}
