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
    use crate::http_server::{parse_query_usize, push_u64_ascii_str};
    use http1_core::{parse_content_length, should_keep_alive};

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
        Ok(Some(42))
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

#[cfg(feature = "tls")]
#[test]
fn metal_tls_client_session_handshakes_and_exchanges_with_server_session() {
    use alloc::{sync::Arc, vec, vec::Vec};
    use rustls::RootCertStore;
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsClientSession, MetalTlsSession,
        build_tls13_client_config_with_roots, build_tls13_server_config,
        generate_self_signed_ed25519, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-net-tls-client-session-test");
    fn test_now() -> u64 {
        1_766_000_000
    }

    let (cert, key) = generate_self_signed_ed25519("s3.metal.local", &[[127, 0, 0, 1]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_now));

    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("server TLS config");
    let mut roots = RootCertStore::empty();
    roots.add(cert).expect("add Ed25519 root");
    let client_cfg =
        build_tls13_client_config_with_roots(roots, time_provider).expect("client cfg");

    let mut server = MetalTlsSession::new(server_cfg).expect("server session");
    let mut client = MetalTlsClientSession::new(
        client_cfg,
        ServerName::try_from("s3.metal.local").expect("SNI"),
    )
    .expect("client session");

    let req_payload =
        b"GET /bucket/obj HTTP/1.1\r\nHost: s3.metal.local\r\nConnection: close\r\n\r\n";
    let resp_payload = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
    client.queue_plaintext(req_payload);

    let mut s_plain = Vec::new();
    let mut c_plain = Vec::new();
    let mut replied = false;

    for _ in 0..64 {
        let _ = client.poll(&mut c_plain).expect("client poll");
        let c_tx = client.pending_ciphertext().to_vec();
        if !c_tx.is_empty() {
            server.feed_ciphertext(&c_tx);
            client.consume_ciphertext(c_tx.len());
        }

        let s_st = server.poll(&mut s_plain).expect("server poll");
        if s_st.handshake_complete && !replied && s_plain == req_payload {
            replied = true;
            server.queue_plaintext(resp_payload);
            server.queue_close_notify();
            let _ = server.poll(&mut s_plain).expect("server encrypt");
        }
        let s_tx = server.pending_ciphertext().to_vec();
        if !s_tx.is_empty() {
            client.feed_ciphertext(&s_tx);
            server.consume_ciphertext(s_tx.len());
        }
        if c_plain == resp_payload {
            break;
        }
    }

    assert!(client.is_handshake_complete());
    assert!(server.is_handshake_complete());
    assert_eq!(s_plain, req_payload);
    assert_eq!(c_plain, resp_payload);
}

#[cfg(feature = "tls-client")]
#[test]
fn webpki_client_config_and_ecdsa_p256_p384_verifiers_work() {
    use alloc::sync::Arc;
    use p256::ecdsa::signature::Signer as _;
    use rustls::SignatureScheme;

    use crate::tls::{MetalTimeProvider, build_tls13_client_config_webpki, metal_crypto_provider};

    fn test_now() -> u64 {
        1_766_000_000
    }
    let cfg = build_tls13_client_config_webpki(Arc::new(MetalTimeProvider::new(test_now)))
        .expect("build WebPKI TLS 1.3 client config");
    assert!(Arc::strong_count(&cfg) == 1);

    let provider = metal_crypto_provider();
    let p256_alg = provider
        .signature_verification_algorithms
        .mapping
        .iter()
        .find(|(scheme, _)| *scheme == SignatureScheme::ECDSA_NISTP256_SHA256)
        .expect("P-256 verifier registered")
        .1[0];
    let sk = p256::ecdsa::SigningKey::from_slice(&[7u8; 32]).expect("P-256 key");
    let vk_sec1 = sk.verifying_key().to_encoded_point(false);
    let msg = b"glommio-metal-net-tls13-ecdsa-verify";
    let sig: p256::ecdsa::DerSignature = sk.sign(msg);
    assert!(
        p256_alg
            .verify_signature(vk_sec1.as_bytes(), msg, sig.as_bytes())
            .is_ok()
    );
    assert!(
        p256_alg
            .verify_signature(vk_sec1.as_bytes(), b"tampered", sig.as_bytes())
            .is_err()
    );
    // Reject invalid SEC1 prefix byte.
    let mut bad_pk = vk_sec1.as_bytes().to_vec();
    bad_pk[0] = 0x05;
    assert!(
        p256_alg
            .verify_signature(&bad_pk, msg, sig.as_bytes())
            .is_err()
    );

    let p384_alg = provider
        .signature_verification_algorithms
        .mapping
        .iter()
        .find(|(scheme, _)| *scheme == SignatureScheme::ECDSA_NISTP384_SHA384)
        .expect("P-384 verifier registered")
        .1[0];
    let sk384 = p384::ecdsa::SigningKey::from_slice(&[9u8; 48]).expect("P-384 key");
    let vk384 = sk384.verifying_key().to_encoded_point(false);
    let sig384: p384::ecdsa::DerSignature = sk384.sign(msg);
    assert!(
        p384_alg
            .verify_signature(vk384.as_bytes(), msg, sig384.as_bytes())
            .is_ok()
    );
    assert!(
        p384_alg
            .verify_signature(vk384.as_bytes(), b"tampered", sig384.as_bytes())
            .is_err()
    );
}

#[cfg(feature = "http-client")]
#[test]
fn http_client_url_request_decoder_dns_and_http_date_codecs() {
    use alloc::{string::String, vec, vec::Vec};
    use smoltcp::wire::Ipv4Address;

    use crate::http_client::{
        Http1ResponseDecoder, HttpClientError, MetalWallClock, ParsedUrl, decode_dns_a_response,
        encode_dns_a_query, encode_http1_request, parse_http_date_unix_secs,
    };

    // URL parsing preserves S3 dot segments verbatim and detects IPv4 literals.
    let u1 =
        ParsedUrl::parse("https://S3.EU-NORTH-1.amazonaws.com:443/b/a/.././k?list-type=2").unwrap();
    assert!(u1.is_https);
    assert_eq!(u1.host, "s3.eu-north-1.amazonaws.com");
    assert_eq!(u1.ipv4, None);
    assert_eq!(u1.port, 443);
    assert_eq!(u1.host_header, "s3.eu-north-1.amazonaws.com");
    assert_eq!(u1.target, "/b/a/.././k?list-type=2");

    let u2 = ParsedUrl::parse("http://169.254.169.254/latest/api/token").unwrap();
    assert!(!u2.is_https);
    assert_eq!(u2.ipv4, Some(Ipv4Address::new(169, 254, 169, 254)));
    assert_eq!(u2.port, 80);
    assert_eq!(u2.host_header, "169.254.169.254");
    assert_eq!(u2.target, "/latest/api/token");

    for bad in [
        "",
        "ftp://example.com/",
        "http://user:pass@example.com/",
        "http://example.com:0/",
        "http://example.com/a#frag",
        "http://example.com/\r\n",
    ] {
        assert!(ParsedUrl::parse(bad).is_err(), "must reject `{bad}`");
    }

    // Request encoding rejects CRLF injection and emits Content-Length: 0 for PUT.
    let wire = encode_http1_request(
        "PUT",
        &u2,
        &[(
            String::from("x-aws-ec2-metadata-token-ttl-seconds"),
            String::from("21600"),
        )],
        &[],
    )
    .unwrap();
    let wire_str = core::str::from_utf8(&wire).unwrap();
    assert!(wire_str.starts_with("PUT /latest/api/token HTTP/1.1\r\n"));
    assert!(wire_str.contains("host: 169.254.169.254\r\n"));
    assert!(wire_str.contains("content-length: 0\r\n"));
    assert!(wire_str.contains("connection: close\r\n"));

    assert!(matches!(
        encode_http1_request(
            "GET",
            &u2,
            &[(String::from("x-bad"), String::from("ok\r\nEvil: 1"))],
            &[]
        ),
        Err(HttpClientError::InvalidRequest(_))
    ));

    // Streaming chunked decoding with 100 Continue interim response and 1-byte chunks.
    let raw_chunked = b"HTTP/1.1 100 Continue\r\n\r\n\
        HTTP/1.1 200 OK\r\n\
        Transfer-Encoding: chunked\r\n\
        ETag: \"abc\"\r\n\
        Date: Sun, 06 Nov 1994 08:49:37 GMT\r\n\
        \r\n\
        5;ext=1\r\nhello\r\n\
        6\r\n world\r\n\
        0\r\n\
        X-Trailer: done\r\n\
        \r\n";
    let mut dec = Http1ResponseDecoder::new("GET", 64);
    for b in raw_chunked {
        let _ = dec.feed(core::slice::from_ref(b)).unwrap();
    }
    assert!(dec.is_complete());
    let resp = dec.into_response().unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(resp.body, b"hello world");
    assert_eq!(
        resp.headers.get("etag").map(String::as_str),
        Some("\"abc\"")
    );

    // HEAD response ignores Content-Length body bytes and completes immediately.
    let mut head_dec = Http1ResponseDecoder::new("HEAD", 10);
    assert!(
        head_dec
            .feed(b"HTTP/1.1 200 OK\r\nContent-Length: 999999\r\nETag: \"h\"\r\n\r\n")
            .unwrap()
    );
    let head_resp = head_dec.into_response().unwrap();
    assert!(head_resp.body.is_empty());
    assert_eq!(
        head_resp.headers.get("content-length").map(String::as_str),
        Some("999999")
    );

    // Oversized Content-Length and conflicting Content-Length are rejected.
    let mut too_big = Http1ResponseDecoder::new("GET", 4);
    assert!(matches!(
        too_big.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"),
        Err(HttpClientError::ResponseTooLarge(_))
    ));
    let mut conflict = Http1ResponseDecoder::new("GET", 64);
    assert!(matches!(
        conflict.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n"),
        Err(HttpClientError::MalformedResponse(_))
    ));

    // HTTP Date IMF-fixdate parsing and MetalClock calibration.
    assert_eq!(
        parse_http_date_unix_secs("Sun, 06 Nov 1994 08:49:37 GMT"),
        Some(784_111_777)
    );
    assert_eq!(
        parse_http_date_unix_secs("Thu, 29 Feb 2024 12:34:56 GMT"),
        Some(1_709_210_096)
    );
    assert_eq!(
        parse_http_date_unix_secs("Fri, 29 Feb 2023 00:00:00 GMT"),
        None
    );
    let clock = MetalWallClock::from_unix_now_secs(1_700_000_000);
    assert_eq!(
        clock.calibrate_from_http_date("Thu, 29 Feb 2024 12:34:56 GMT"),
        Some(1_709_210_096)
    );
    assert!(clock.unix_now_secs() >= 1_709_210_096);

    // DNS A-record query encoding and compressed CNAME + A answer decoding.
    let tx_id = 0x42A1;
    let query = encode_dns_a_query("s3.eu-north-1.amazonaws.com", tx_id).unwrap();
    assert_eq!(&query[0..2], &tx_id.to_be_bytes());
    assert_eq!(&query[2..6], &[0x01, 0x00, 0x00, 0x01]);

    // Build a synthetic DNS response copying the Question and appending a CNAME
    // record followed by an A record with a 0xC00C compression pointer.
    let mut dns_resp: Vec<u8> = query.clone();
    dns_resp[2] = 0x81; // QR=1, RD=1
    dns_resp[3] = 0x80; // RA=1, RCODE=0
    dns_resp[7] = 0x02; // ANCOUNT = 2
    // Answer 1: CNAME pointing to 0x0C with 2-byte dummy rdata
    dns_resp.extend_from_slice(&[
        0xC0, 0x0C, 0x00, 0x05, 0x00, 0x01, 0, 0, 0, 60, 0, 2, 0xC0, 0x0C,
    ]);
    // Answer 2: A record -> 52.95.169.10, TTL=45
    dns_resp.extend_from_slice(&[
        0xC0, 0x0C, 0x00, 0x01, 0x00, 0x01, 0, 0, 0, 45, 0, 4, 52, 95, 169, 10,
    ]);
    let ans = decode_dns_a_response(&dns_resp, tx_id).unwrap();
    assert_eq!(ans.ip, Ipv4Address::new(52, 95, 169, 10));
    assert_eq!(ans.ttl_secs, 45);

    // Reject self-referential compression pointer loops safely.
    let loop_pkt = vec![
        0x42, 0xA1, 0x81, 0x80, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x0C, 0x00,
        0x01, 0x00, 0x01,
    ];
    assert!(matches!(
        decode_dns_a_response(&loop_pkt, tx_id),
        Err(HttpClientError::DnsFailed(_))
    ));
}

#[cfg(feature = "aws-s3")]
#[test]
fn end_to_end_no_std_imds_v2_and_s3_client_over_tls13_wire_codec() {
    use alloc::{collections::BTreeMap, format, rc::Rc, string::String, sync::Arc, vec, vec::Vec};
    use core::cell::RefCell;
    use core::time::Duration;
    use rustls::RootCertStore;
    use rustls_pki_types::ServerName;

    use cloud_auth_core::{
        AuthHttpClient, AuthHttpRequest, AuthHttpResponse, AwsAuthConfig, AwsCredentialsClient,
        HttpMethod as AuthMethod, fetch_imds_v2_path,
    };
    use s3_core::{
        ObjectStore, PutCondition, S3Client, S3CoreConfig, S3HttpClient, S3HttpRequest,
        S3HttpResponse,
    };

    use crate::{
        aws_s3::{MetalAwsTokenRefresher, aws_credentials_to_s3_provider, map_http_client_error},
        http_client::{Http1ResponseDecoder, MetalWallClock, ParsedUrl, encode_http1_request},
        tls::{
            MetalTlsClientSession, MetalTlsSession, build_tls13_client_config_with_roots,
            build_tls13_server_config, generate_self_signed_ed25519, seed_metal_rng,
        },
    };

    seed_metal_rng(b"glommio-metal-net-aws-s3-e2e-test");
    let clock = MetalWallClock::from_unix_now_secs(1_766_000_000);

    // 1. Verify IMDSv2 credentials + user-data over our HTTP/1.1 wire codec.
    #[derive(Clone, Debug)]
    struct LoopbackImdsHttp;

    impl AuthHttpClient for LoopbackImdsHttp {
        async fn send(&self, req: AuthHttpRequest) -> Result<AuthHttpResponse, String> {
            let parsed = ParsedUrl::parse(&req.url).map_err(|e| format!("{e}"))?;
            let method = match req.method {
                AuthMethod::Get => "GET",
                AuthMethod::Post => "POST",
                AuthMethod::Put => "PUT",
            };
            let wire_req = encode_http1_request(
                method,
                &parsed,
                &req.headers,
                req.body.as_deref().unwrap_or(&[]),
            )
            .map_err(|e| format!("{e}"))?;
            let wire_text = core::str::from_utf8(&wire_req).unwrap();

            let raw_resp = if wire_text.starts_with("PUT /latest/api/token ") {
                String::from("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nimds-tok-1")
            } else if wire_text.starts_with("GET /latest/meta-data/iam/security-credentials/ ") {
                assert!(wire_text.contains("x-aws-ec2-metadata-token: imds-tok-1\r\n"));
                String::from("HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\nmetal-s3-role")
            } else if wire_text
                .starts_with("GET /latest/meta-data/iam/security-credentials/metal-s3-role ")
            {
                let json = r#"{"Code":"Success","AccessKeyId":"ASIATEST123","SecretAccessKey":"secret-xyz","Token":"sts-tok-1","Expiration":"2026-12-20T00:00:00Z"}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{json}",
                    json.len()
                )
            } else if wire_text.starts_with("GET /latest/user-data ") {
                let ud = "seed=10.0.1.10,10.0.1.11\n\n";
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{ud}",
                    ud.len()
                )
            } else {
                String::from("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
            };

            let mut dec = Http1ResponseDecoder::new(method, req.max_response_bytes);
            assert!(dec.feed(raw_resp.as_bytes()).map_err(|e| format!("{e}"))?);
            let resp = dec.into_response().map_err(|e| format!("{e}"))?;
            Ok(AuthHttpResponse {
                status: resp.status,
                body: resp.body,
            })
        }
    }

    let (aws_client, user_data) = futures_lite::future::block_on(async {
        let client = AwsCredentialsClient::connect_with_clock(
            AwsAuthConfig::imds_v2(),
            LoopbackImdsHttp,
            clock.clone(),
        )
        .await
        .expect("IMDSv2 connect");
        let ud = fetch_imds_v2_path(
            &LoopbackImdsHttp,
            cloud_auth_core::DEFAULT_IMDS_ENDPOINT,
            "/latest/user-data",
            Duration::from_secs(2),
            4096,
        )
        .await
        .expect("IMDSv2 user-data");
        (client, ud)
    });
    assert_eq!(user_data, b"seed=10.0.1.10,10.0.1.11\n\n");

    // 2. Drive S3Client over a real TLS 1.3 encrypted pipe (MetalTlsClientSession <-> MetalTlsSession)!
    let (cert, key) = generate_self_signed_ed25519("s3.eu-north-1.local", &[[127, 0, 0, 1]]);
    let time_provider = Arc::new(clock.clone());
    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("S3 mock TLS server cfg");
    let mut roots = RootCertStore::empty();
    roots.add(cert).expect("add mock S3 root");
    let client_cfg =
        build_tls13_client_config_with_roots(roots, time_provider).expect("client cfg");

    #[derive(Clone, Debug)]
    struct TlsLoopbackS3Http {
        server_cfg: Arc<rustls::ServerConfig>,
        client_cfg: Arc<rustls::ClientConfig>,
        objects: Rc<RefCell<BTreeMap<String, Vec<u8>>>>,
    }

    impl S3HttpClient for TlsLoopbackS3Http {
        async fn send(
            &self,
            req: S3HttpRequest,
        ) -> Result<S3HttpResponse, s3_core::ObjectStoreError> {
            let parsed = ParsedUrl::parse(&req.url).map_err(map_http_client_error)?;
            assert!(parsed.is_https);
            let wire_req =
                encode_http1_request(req.method.as_str(), &parsed, &req.headers, &req.body)
                    .map_err(map_http_client_error)?;

            let mut server = MetalTlsSession::new(Arc::clone(&self.server_cfg)).unwrap();
            let mut client = MetalTlsClientSession::new(
                Arc::clone(&self.client_cfg),
                ServerName::try_from(parsed.host.clone()).unwrap(),
            )
            .unwrap();
            client.queue_plaintext(&wire_req);

            let mut s_plain = Vec::new();
            let mut c_plain = Vec::new();
            let mut dec = Http1ResponseDecoder::new(req.method.as_str(), req.max_response_bytes);
            let mut server_replied = false;

            for _ in 0..128 {
                let _ = client.poll(&mut c_plain).unwrap();
                if !c_plain.is_empty() {
                    let done = dec.feed(&c_plain).map_err(map_http_client_error)?;
                    c_plain.clear();
                    if done {
                        let resp = dec.into_response().map_err(map_http_client_error)?;
                        return Ok(S3HttpResponse {
                            status: resp.status,
                            headers: resp.headers,
                            body: resp.body,
                        });
                    }
                }
                let c_tx = client.pending_ciphertext().to_vec();
                if !c_tx.is_empty() {
                    server.feed_ciphertext(&c_tx);
                    client.consume_ciphertext(c_tx.len());
                }

                let s_st = server.poll(&mut s_plain).unwrap();
                if s_st.handshake_complete && !server_replied && s_plain.len() == wire_req.len() {
                    server_replied = true;
                    let hdr_end = s_plain
                        .windows(4)
                        .position(|w| w == b"\r\n\r\n")
                        .expect("request headers");
                    let head = core::str::from_utf8(&s_plain[..hdr_end]).unwrap();
                    let body = &s_plain[hdr_end + 4..];
                    assert!(
                        head.contains("authorization: AWS4-HMAC-SHA256 Credential=ASIATEST123/")
                    );
                    assert!(head.contains("x-amz-security-token: sts-tok-1\r\n"));

                    let req_line = head.split("\r\n").next().unwrap();
                    let mut parts = req_line.split_whitespace();
                    let m = parts.next().unwrap();
                    let target = parts.next().unwrap();
                    let resp_bytes = match m {
                        "PUT" => {
                            self.objects
                                .borrow_mut()
                                .insert(String::from(target), body.to_vec());
                            b"HTTP/1.1 200 OK\r\nETag: \"snap-etag-1\"\r\nContent-Length: 0\r\n\r\n"
                                .to_vec()
                        }
                        "GET" => {
                            let data = self.objects.borrow().get(target).cloned().unwrap();
                            let mut out = format!(
                                "HTTP/1.1 200 OK\r\nETag: \"snap-etag-1\"\r\nContent-Length: {}\r\n\r\n",
                                data.len()
                            )
                            .into_bytes();
                            out.extend_from_slice(&data);
                            out
                        }
                        "HEAD" => {
                            let len = self.objects.borrow().get(target).map(Vec::len).unwrap();
                            format!(
                                "HTTP/1.1 200 OK\r\nETag: \"snap-etag-1\"\r\nContent-Length: {len}\r\n\r\n"
                            )
                            .into_bytes()
                        }
                        _ => {
                            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n".to_vec()
                        }
                    };
                    server.queue_plaintext(&resp_bytes);
                    server.queue_close_notify();
                    let _ = server.poll(&mut s_plain).unwrap();
                }

                let s_tx = server.pending_ciphertext().to_vec();
                if !s_tx.is_empty() {
                    client.feed_ciphertext(&s_tx);
                    server.consume_ciphertext(s_tx.len());
                }
            }

            panic!("TLS 1.3 S3 loopback did not complete");
        }
    }

    let s3_http = TlsLoopbackS3Http {
        server_cfg,
        client_cfg,
        objects: Rc::new(RefCell::new(BTreeMap::new())),
    };
    let s3_cfg = S3CoreConfig::with_provider(
        "https://s3.eu-north-1.local",
        "cluster-snaps",
        aws_credentials_to_s3_provider(&aws_client),
    )
    .with_region("eu-north-1");
    let s3 = S3Client::with_refresher(
        s3_cfg,
        s3_http,
        clock,
        MetalAwsTokenRefresher::new(aws_client),
    )
    .expect("build S3Client");

    futures_lite::future::block_on(async {
        let meta = s3
            .put(
                "raft/shard-0/snap-0001.bin",
                b"snapshot-payload-v1".to_vec(),
                PutCondition::IfNotExists,
            )
            .await
            .expect("S3 PUT over TLS 1.3");
        assert_eq!(meta.etag, "snap-etag-1");
        assert_eq!(meta.size, 19);

        let head = s3
            .head("raft/shard-0/snap-0001.bin")
            .await
            .expect("S3 HEAD over TLS 1.3");
        assert_eq!(head.size, 19);
        assert_eq!(head.etag, "snap-etag-1");

        let got = s3
            .get("raft/shard-0/snap-0001.bin")
            .await
            .expect("S3 GET over TLS 1.3");
        assert_eq!(got.bytes, b"snapshot-payload-v1");
        assert_eq!(got.etag, "snap-etag-1");
    });
}

#[cfg(feature = "metal-net")]
#[test]
fn udp_arp_guard_tracks_cooldown_and_peer_recovery() {
    use crate::MetalUdpArpGuard;

    let mut guard = MetalUdpArpGuard::with_cooldown_ms(500);
    let dead = [10, 0, 42, 12];
    let live = [10, 0, 42, 11];
    assert!(!guard.is_cooled_down(dead, 1_000));
    guard.mark_stalled(dead, 1_000);
    assert!(guard.is_cooled_down(dead, 1_000));
    assert!(guard.is_cooled_down(dead, 1_499));
    assert!(!guard.is_cooled_down(dead, 1_500));
    assert!(!guard.is_cooled_down(live, 1_200));

    // Receiving a packet from the previously stalled peer clears cooldown immediately.
    guard.mark_stalled(dead, 2_000);
    assert!(guard.is_cooled_down(dead, 2_100));
    guard.note_peer_alive(dead);
    assert!(!guard.is_cooled_down(dead, 2_100));
}

#[cfg(feature = "metal-net")]
#[test]
fn rss_steer_classifies_dhcp_ephemeral_control_udp_and_survives_hostile_fuzz() {
    use alloc::vec::Vec;

    use crate::{RssSteerConfig, SharedRssSteer};

    fn make_ipv4_frame(proto: u8, ihl_words: u8, frag_off: u16, src_port: u16, dst_port: u16) -> Vec<u8> {
        let ihl = usize::from(ihl_words) * 4;
        let mut f = alloc::vec![0u8; 14 + ihl + 8];
        f[12] = 0x08;
        f[13] = 0x00; // IPv4
        f[14] = (4 << 4) | (ihl_words & 0x0F);
        f[20..22].copy_from_slice(&frag_off.to_be_bytes());
        f[23] = proto;
        let l4 = 14 + ihl;
        f[l4..l4 + 2].copy_from_slice(&src_port.to_be_bytes());
        f[l4 + 2..l4 + 4].copy_from_slice(&dst_port.to_be_bytes());
        f
    }

    let cfg = RssSteerConfig::default_client_steering().with_extra_udp_ports([7946, 7947, 0, 0]);
    let shared = SharedRssSteer::new(cfg);

    // DHCPv4 reply (UDP dst 68) -> steer to Core 0
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 67, 68)));
    // Outbound IMDSv2 / S3 / VPC forward TCP reply (dst in 49152..=65535) -> steer
    assert!(shared.should_steer(&make_ipv4_frame(6, 5, 0, 443, 52_100)));
    assert!(shared.should_steer(&make_ipv4_frame(6, 6, 0, 80, 49_152))); // with IPv4 options (IHL=6)
    // Outbound DNS UDP reply (dst in 49152..=65535) -> steer
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 53, 60_000)));
    // SWIM (:7946) and Raft (:7947) UDP -> steer to Core 0
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 7946, 7946)));
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 7947, 7947)));
    // Inbound client HTTP :8080, Admin :9644, TLS/H3 :8443 -> MUST stay local on AP core!
    assert!(!shared.should_steer(&make_ipv4_frame(6, 5, 0, 54_321, 8080)));
    assert!(!shared.should_steer(&make_ipv4_frame(6, 5, 0, 54_321, 9644)));
    assert!(!shared.should_steer(&make_ipv4_frame(6, 5, 0, 54_321, 8443)));
    assert!(!shared.should_steer(&make_ipv4_frame(17, 5, 0, 54_321, 8443)));
    // TCP packets to 7946 must NOT match extra_udp_ports
    assert!(!shared.should_steer(&make_ipv4_frame(6, 5, 0, 54_321, 7946)));
    // Non-initial IPv4 fragment must NOT match
    assert!(!shared.should_steer(&make_ipv4_frame(6, 5, 1, 443, 52_100)));
    // Non-IPv4 (ARP / IPv6) must NOT match
    let mut arp = make_ipv4_frame(17, 5, 0, 67, 68);
    arp[12] = 0x08;
    arp[13] = 0x06;
    assert!(!shared.should_steer(&arp));

    // Dynamic atomic port update (after IMDSv2 user_data loads custom ports)
    shared.set_extra_udp_ports([17946, 17947, 0, 0]);
    assert!(!shared.should_steer(&make_ipv4_frame(17, 5, 0, 7946, 7946)));
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 17946, 17946)));
    assert!(shared.should_steer(&make_ipv4_frame(17, 5, 0, 17947, 17947)));

    // Hostile fuzz: 10,000 arbitrary truncated/corrupt/random frames must never panic.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut buf = Vec::with_capacity(96);
    for i in 0..10_000usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let len = (seed as usize) % 96;
        buf.clear();
        for j in 0..len {
            seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493 ^ (i as u64) ^ (j as u64));
            buf.push((seed >> 24) as u8);
        }
        let _ = shared.should_steer(&buf);
    }
}

#[cfg(feature = "tcp-client")]
#[test]
fn tcp_client_ipv4_and_dns_wire_codec_and_hostile_fuzz() {
    use alloc::vec::Vec;
    use smoltcp::wire::Ipv4Address;

    use crate::{
        MetalNetError, parse_ipv4_address,
        tcp_client::{decode_dns_a_answer, encode_dns_query_bytes},
    };

    assert_eq!(parse_ipv4_address("10.0.42.1"), Some(Ipv4Address::new(10, 0, 42, 1)));
    assert_eq!(parse_ipv4_address("0.0.0.0"), Some(Ipv4Address::new(0, 0, 0, 0)));
    assert_eq!(parse_ipv4_address("255.255.255.255"), Some(Ipv4Address::new(255, 255, 255, 255)));
    assert_eq!(parse_ipv4_address("010.0.42.1"), None);
    assert_eq!(parse_ipv4_address("10.0.42"), None);
    assert_eq!(parse_ipv4_address("10.0.42.1.2"), None);
    assert_eq!(parse_ipv4_address("db.internal"), None);

    let q = encode_dns_query_bytes("db.internal", 0x1234).expect("encode DNS query");
    assert_eq!(&q[0..2], &[0x12, 0x34]);
    assert_eq!(&q[12..25], b"\x02db\x08internal\x00");
    assert!(encode_dns_query_bytes("", 1).is_err());
    assert!(encode_dns_query_bytes("bad host", 1).is_err());

    // Build a valid compressed DNS A response matching tx_id=0x1234 -> 10.0.42.9 TTL=120
    let mut resp = q.clone();
    resp[2] = 0x81; // QR=1, RD=1
    resp[3] = 0x80; // RA=1, RCODE=0
    resp[7] = 1; // ANCOUNT=1
    resp.extend_from_slice(&[
        0xC0, 0x0C, // compression pointer to QNAME at offset 12
        0x00, 0x01, // TYPE A
        0x00, 0x01, // CLASS IN
        0x00, 0x00, 0x00, 120, // TTL 120s
        0x00, 0x04, // RDLENGTH 4
        10, 0, 42, 9, // 10.0.42.9
    ]);
    assert_eq!(
        decode_dns_a_answer(&resp, 0x1234),
        Ok((Ipv4Address::new(10, 0, 42, 9), 120))
    );
    assert!(decode_dns_a_answer(&resp, 0x9999).is_err());

    // Hostile self-referencing DNS pointer loop must return Err, never hang/panic.
    let mut loop_pkt = q;
    loop_pkt[2] = 0x81;
    loop_pkt[3] = 0x80;
    loop_pkt[7] = 1;
    let ptr_off = loop_pkt.len() as u16;
    loop_pkt.extend_from_slice(&(0xC000u16 | ptr_off).to_be_bytes());
    assert!(matches!(
        decode_dns_a_answer(&loop_pkt, 0x1234),
        Err(MetalNetError::DnsFailed(_))
    ));

    // Hostile fuzz: 5,000 random byte slices must never panic.
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut fuzz = Vec::with_capacity(96);
    for i in 0..5_000usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let len = (seed as usize) % 96;
        fuzz.clear();
        for j in 0..len {
            seed = seed.wrapping_mul(2862933555777941757).wrapping_add((i ^ j) as u64 + 1);
            fuzz.push((seed >> 24) as u8);
        }
        let _ = decode_dns_a_answer(&fuzz, 0x1234);
    }
}

#[cfg(all(feature = "tls", feature = "tls-client"))]
#[test]
fn metal_tls_client_session_roundtrip_and_tx_flushed() {
    use alloc::{sync::Arc, vec, vec::Vec};
    use rustls::{ClientConfig, RootCertStore, version::TLS13};
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsClientSession, MetalTlsSession, build_tls13_server_config,
        generate_self_signed_ed25519, metal_crypto_provider, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-net-client-session-test-2026");

    fn test_unix_secs() -> u64 {
        1_766_000_000
    }

    let (cert, key) = generate_self_signed_ed25519("pg.metal.local", &[[10, 0, 42, 1]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_unix_secs));
    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("server TLS config");
    let mut server = MetalTlsSession::new(server_cfg).expect("server session");

    let mut roots = RootCertStore::empty();
    roots.add(cert).expect("add self-signed root");
    let client_cfg = Arc::new(
        ClientConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
            .with_protocol_versions(&[&TLS13])
            .expect("TLS 1.3")
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let sni = ServerName::try_from("pg.metal.local").expect("SNI");
    let mut client = MetalTlsClientSession::new(client_cfg, sni).expect("client session");
    assert!(client.tx_flushed());
    assert_eq!(client.pending_plaintext_len(), 0);

    client.queue_plaintext(b"SELECT 42;");
    assert!(!client.tx_flushed());
    assert_eq!(client.pending_plaintext_len(), 10);

    let mut c_plain = Vec::new();
    let mut s_plain = Vec::new();
    let mut replied = false;
    for _ in 0..64 {
        let _ = client.poll(&mut c_plain).expect("client poll");
        let c_out = client.pending_ciphertext().to_vec();
        if !c_out.is_empty() {
            server.feed_ciphertext(&c_out);
            client.consume_ciphertext(c_out.len());
        }
        let s_st = server.poll(&mut s_plain).expect("server poll");
        if s_st.handshake_complete && !replied && s_plain == b"SELECT 42;" {
            replied = true;
            server.queue_plaintext(b"42");
            server.queue_close_notify();
            let _ = server.poll(&mut s_plain).expect("server encrypt");
        }
        let s_out = server.pending_ciphertext().to_vec();
        if !s_out.is_empty() {
            client.feed_ciphertext(&s_out);
            server.consume_ciphertext(s_out.len());
        }
        if c_plain == b"42" && client.tx_flushed() {
            break;
        }
    }

    assert!(client.is_handshake_complete());
    assert!(client.tx_flushed());
    assert_eq!(client.pending_plaintext_len(), 0);
    assert_eq!(s_plain, b"SELECT 42;");
    assert_eq!(c_plain, b"42");
}

#[cfg(feature = "http")]
#[test]
fn http_server_preserves_non_utf8_binary_request_body_losslessly() {
    use alloc::{vec, vec::Vec};
    use smoltcp::{
        iface::{Config, Interface, SocketSet},
        phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken},
        socket::tcp,
        time::Instant,
        wire::{EthernetAddress, IpAddress, IpCidr, IpEndpoint, Ipv4Address},
    };

    use crate::http_server::{HttpRequest, HttpResponder, HttpServerConfig, MetalHttpWsServer};

    // Minimal in-memory L2 frame loopback pair connecting a client and server smoltcp stack.
    struct MemPhy {
        rx: Vec<Vec<u8>>,
        tx: Vec<Vec<u8>>,
    }
    struct MemRx(Vec<u8>);
    impl RxToken for MemRx {
        fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
            f(&self.0)
        }
    }
    struct MemTx<'a>(&'a mut Vec<Vec<u8>>);
    impl TxToken for MemTx<'_> {
        fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
            let mut buf = vec![0u8; len];
            let r = f(&mut buf);
            self.0.push(buf);
            r
        }
    }
    impl Device for MemPhy {
        type RxToken<'a> = MemRx;
        type TxToken<'a> = MemTx<'a>;
        fn receive(&mut self, _: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let pkt = self.rx.pop()?;
            Some((MemRx(pkt), MemTx(&mut self.tx)))
        }
        fn transmit(&mut self, _: Instant) -> Option<Self::TxToken<'_>> {
            Some(MemTx(&mut self.tx))
        }
        fn capabilities(&self) -> DeviceCapabilities {
            let mut caps = DeviceCapabilities::default();
            caps.medium = Medium::Ethernet;
            caps.max_transmission_unit = 1500;
            caps
        }
    }

    let mut srv_phy = MemPhy { rx: Vec::new(), tx: Vec::new() };
    let mut cli_phy = MemPhy { rx: Vec::new(), tx: Vec::new() };
    let mut srv_iface = Interface::new(
        Config::new(EthernetAddress([0x02, 0, 0, 0, 0, 1]).into()),
        &mut srv_phy,
        Instant::from_millis(0),
    );
    srv_iface.update_ip_addrs(|a| {
        a.push(IpCidr::new(IpAddress::v4(10, 0, 0, 1), 24)).unwrap();
    });
    let mut cli_iface = Interface::new(
        Config::new(EthernetAddress([0x02, 0, 0, 0, 0, 2]).into()),
        &mut cli_phy,
        Instant::from_millis(0),
    );
    cli_iface.update_ip_addrs(|a| {
        a.push(IpCidr::new(IpAddress::v4(10, 0, 0, 2), 24)).unwrap();
    });

    let mut srv_sockets = SocketSet::new(vec![]);
    let mut cli_sockets = SocketSet::new(vec![]);

    let mut server = MetalHttpWsServer::new(
        &mut srv_sockets,
        None,
        HttpServerConfig {
            http_port: 8080,
            http_slots: 2,
            tls_slots: 0,
            ..HttpServerConfig::default()
        },
    );

    let cli_sock = tcp::Socket::new(
        tcp::SocketBuffer::new(vec![0u8; 4096]),
        tcp::SocketBuffer::new(vec![0u8; 4096]),
    );
    let cli_h = cli_sockets.add(cli_sock);
    cli_sockets
        .get_mut::<tcp::Socket<'_>>(cli_h)
        .connect(
            cli_iface.context(),
            IpEndpoint::new(IpAddress::Ipv4(Ipv4Address::new(10, 0, 0, 1)), 8080),
            50_000,
        )
        .unwrap();

    let binary_payload: &[u8] = &[0xFF, 0xFE, 0x00, 0x80, 0xDE, 0xAD, 0xBE, 0xEF];
    let mut raw_req = b"POST /bin HTTP/1.1\r\nHost: srv\r\nContent-Length: 8\r\n\r\n".to_vec();
    raw_req.extend_from_slice(binary_payload);
    let mut sent = false;
    let mut observed_body: Option<Vec<u8>> = None;
    let mut observed_utf8: Option<bool> = None;
    let mut cli_resp = Vec::new();

    for tick in 0..64i64 {
        let now = Instant::from_millis(tick * 5);
        srv_iface.poll(now, &mut srv_phy, &mut srv_sockets);
        cli_iface.poll(now, &mut cli_phy, &mut cli_sockets);

        {
            let cs = cli_sockets.get_mut::<tcp::Socket<'_>>(cli_h);
            if !sent && cs.can_send() {
                cs.send_slice(&raw_req).unwrap();
                sent = true;
            }
            if cs.can_recv() {
                let mut buf = [0u8; 512];
                if let Ok(n) = cs.recv_slice(&mut buf) {
                    cli_resp.extend_from_slice(&buf[..n]);
                }
            }
        }

        let _ = server.poll(
            &mut srv_sockets,
            (tick as u64) * 5,
            true,
            |req: HttpRequest<'_>, resp: &mut HttpResponder<'_>| {
                observed_body = Some(req.body.to_vec());
                observed_utf8 = Some(req.body_str().is_some());
                resp.respond("200 OK", "application/octet-stream", req.body, req.keep_alive);
            },
            |_, _| {},
        );

        srv_iface.poll(now, &mut srv_phy, &mut srv_sockets);
        cli_iface.poll(now, &mut cli_phy, &mut cli_sockets);
        cli_phy.rx.append(&mut srv_phy.tx);
        srv_phy.rx.append(&mut cli_phy.tx);

        if !cli_resp.is_empty() && observed_body.is_some() {
            break;
        }
    }

    assert_eq!(observed_body.as_deref(), Some(binary_payload));
    assert_eq!(observed_utf8, Some(false));
    assert!(cli_resp.ends_with(binary_payload));
}

#[cfg(feature = "metal-net")]
#[test]
fn rss_steer_ephemeral_port_partitioning_is_bijective_across_cores() {
    use alloc::vec::Vec;

    use crate::{DEFAULT_EPHEMERAL_PORT_RANGE, RssSteerConfig, SharedRssSteer};

    fn make_ipv4_frame(proto: u8, src_port: u16, dst_port: u16) -> Vec<u8> {
        let mut f = alloc::vec![0u8; 14 + 20 + 8];
        f[12] = 0x08;
        f[13] = 0x00;
        f[14] = (4 << 4) | 5;
        f[23] = proto;
        let l4 = 14 + 20;
        f[l4..l4 + 2].copy_from_slice(&src_port.to_be_bytes());
        f[l4 + 2..l4 + 4].copy_from_slice(&dst_port.to_be_bytes());
        f
    }

    // Verify zero gaps and zero overlaps for 1..=16 RSS cores across the full ephemeral range.
    let (start, end) = DEFAULT_EPHEMERAL_PORT_RANGE;
    for num_cores in 1..=16usize {
        let mut prev_end = start - 1;
        for core_id in 0..num_cores {
            let (cs, ce) =
                RssSteerConfig::ephemeral_range_for_core(DEFAULT_EPHEMERAL_PORT_RANGE, core_id, num_cores);
            assert_eq!(cs, prev_end + 1, "gap/overlap at core {core_id}/{num_cores}");
            assert!(cs <= ce, "empty range at core {core_id}/{num_cores}");
            assert_eq!(
                RssSteerConfig::owner_core_for_port(DEFAULT_EPHEMERAL_PORT_RANGE, cs, num_cores),
                Some(core_id)
            );
            assert_eq!(
                RssSteerConfig::owner_core_for_port(DEFAULT_EPHEMERAL_PORT_RANGE, ce, num_cores),
                Some(core_id)
            );
            prev_end = ce;
        }
        assert_eq!(prev_end, end, "missing tail ports for num_cores={num_cores}");
    }

    // Verify 4-core SharedRssSteer routes DHCP/SWIM/Raft to Core 0, per-core ephemeral replies
    // directly to their owning core, and leaves server ports local (None).
    let cfg = RssSteerConfig::default_client_steering().with_extra_udp_ports([7946, 7947, 0, 0]);
    let shared = SharedRssSteer::with_core_count(cfg, 4);
    assert_eq!(shared.core_count(), 4);
    assert_eq!(shared.target_core(&make_ipv4_frame(17, 67, 68)), Some(0));
    assert_eq!(shared.target_core(&make_ipv4_frame(17, 7946, 7946)), Some(0));
    assert_eq!(shared.target_core(&make_ipv4_frame(17, 7947, 7947)), Some(0));
    assert_eq!(shared.target_core(&make_ipv4_frame(6, 54_321, 8080)), None);
    assert_eq!(shared.target_core(&make_ipv4_frame(6, 54_321, 9644)), None);

    for core_id in 0..4usize {
        let (cs, ce) = shared.ephemeral_range_for_core(core_id);
        let mid = cs + (ce - cs) / 2;
        assert_eq!(shared.target_core(&make_ipv4_frame(6, 5432, cs)), Some(core_id));
        assert_eq!(shared.target_core(&make_ipv4_frame(6, 443, mid)), Some(core_id));
        assert_eq!(shared.target_core(&make_ipv4_frame(17, 53, ce)), Some(core_id));
    }

    // Legacy Core-0-only mode routes all ephemeral ports to Core 0.
    let legacy = SharedRssSteer::with_core_count(cfg.with_partitioned_ephemeral_ports(false), 4);
    assert_eq!(legacy.ephemeral_range_for_core(0), DEFAULT_EPHEMERAL_PORT_RANGE);
    assert_eq!(legacy.target_core(&make_ipv4_frame(6, 5432, 65_500)), Some(0));
}

#[cfg(feature = "tls")]
#[test]
fn no_std_tls13_mtls_handshake_and_rogue_ca_rejection() {
    use alloc::{sync::Arc, vec, vec::Vec};

    use rustls::RootCertStore;
    use rustls_pki_types::{PrivateKeyDer, ServerName};

    use crate::tls::{
        MetalTimeProvider, MetalTlsClientSession, MetalTlsConfig, MetalTlsSession,
        build_tls13_client_config_with_roots, generate_ed25519_ca, issue_ed25519_leaf_cert,
        seed_metal_rng,
    };

    fn fixed_time() -> u64 {
        1_766_000_000
    }

    seed_metal_rng(b"metal-mtls-unit-test-seed");
    let tp: Arc<dyn rustls::time_provider::TimeProvider> = Arc::new(MetalTimeProvider::new(fixed_time));

    let (ca_cert, ca_key) = generate_ed25519_ca("metal-cluster-ca");
    let (node1_cert, node1_key) = issue_ed25519_leaf_cert(
        "metal-cluster-ca",
        &ca_key,
        "cluster.internal",
        &[[10, 0, 42, 11]],
        &[],
    )
    .expect("issue node1 cert");
    let (node2_cert, node2_key) = issue_ed25519_leaf_cert(
        "metal-cluster-ca",
        &ca_key,
        "cluster.internal",
        &[[10, 0, 42, 12]],
        &[],
    )
    .expect("issue node2 cert");

    let key1_der = match &node1_key {
        PrivateKeyDer::Pkcs8(k) => k.secret_pkcs8_der().to_vec(),
        _ => unreachable!(),
    };
    let key2_der = match &node2_key {
        PrivateKeyDer::Pkcs8(k) => k.secret_pkcs8_der().to_vec(),
        _ => unreachable!(),
    };

    let cfg1 = MetalTlsConfig::from_pem_or_der_mtls(
        ca_cert.as_ref(),
        node1_cert.as_ref(),
        &key1_der,
        "cluster.internal",
        vec![b"cluster-core-mux/1".to_vec()],
        Arc::clone(&tp),
    )
    .expect("node1 mtls config");
    let cfg2 = MetalTlsConfig::from_pem_or_der_mtls(
        ca_cert.as_ref(),
        node2_cert.as_ref(),
        &key2_der,
        "cluster.internal",
        vec![b"cluster-core-mux/1".to_vec()],
        Arc::clone(&tp),
    )
    .expect("node2 mtls config");

    // 1. Valid mutual-TLS handshake between node1 (server) and node2 (client).
    let mut srv = MetalTlsSession::new(Arc::clone(&cfg1.server_config)).expect("server sess");
    let mut cli = MetalTlsClientSession::new(
        Arc::clone(&cfg2.client_config),
        ServerName::try_from("cluster.internal").unwrap(),
    )
    .expect("client sess");

    let mut srv_rx = Vec::new();
    let mut cli_rx = Vec::new();
    let mut sent_msg = false;

    for _ in 0..32 {
        let cs = cli.poll(&mut cli_rx).expect("cli poll");
        if !cli.pending_ciphertext().is_empty() {
            let bytes = cli.pending_ciphertext().to_vec();
            cli.consume_ciphertext(bytes.len());
            srv.feed_ciphertext(&bytes);
        }
        let ss = srv.poll(&mut srv_rx).expect("srv poll");
        if !srv.pending_ciphertext().is_empty() {
            let bytes = srv.pending_ciphertext().to_vec();
            srv.consume_ciphertext(bytes.len());
            cli.feed_ciphertext(&bytes);
        }
        if cs.handshake_complete && ss.handshake_complete && !sent_msg {
            sent_msg = true;
            cli.queue_plaintext(b"hello-mtls-raft");
            srv.queue_plaintext(b"ack-mtls-swim");
        }
        if srv_rx == b"hello-mtls-raft" && cli_rx == b"ack-mtls-swim" {
            break;
        }
    }
    assert_eq!(srv_rx, b"hello-mtls-raft");
    assert_eq!(cli_rx, b"ack-mtls-swim");

    // 2. Client WITHOUT a client certificate MUST be rejected by mTLS server.
    let mut roots = RootCertStore::empty();
    roots.add(ca_cert.clone()).expect("add ca");
    let no_auth_client_cfg = build_tls13_client_config_with_roots(roots, Arc::clone(&tp)).unwrap();
    let mut srv_reject = MetalTlsSession::new(Arc::clone(&cfg1.server_config)).unwrap();
    let mut cli_noauth = MetalTlsClientSession::new(
        no_auth_client_cfg,
        ServerName::try_from("cluster.internal").unwrap(),
    )
    .unwrap();
    let mut rejected = false;
    for _ in 0..24 {
        let _ = cli_noauth.poll(&mut Vec::new());
        if !cli_noauth.pending_ciphertext().is_empty() {
            let bytes = cli_noauth.pending_ciphertext().to_vec();
            cli_noauth.consume_ciphertext(bytes.len());
            srv_reject.feed_ciphertext(&bytes);
        }
        if srv_reject.poll(&mut Vec::new()).is_err() {
            rejected = true;
            break;
        }
        if !srv_reject.pending_ciphertext().is_empty() {
            let bytes = srv_reject.pending_ciphertext().to_vec();
            srv_reject.consume_ciphertext(bytes.len());
            cli_noauth.feed_ciphertext(&bytes);
        }
    }
    assert!(rejected, "mTLS server must reject unauthenticated client");

    // 3. Client with certificate signed by a ROGUE CA MUST be rejected.
    let (rogue_ca, rogue_ca_key) = generate_ed25519_ca("rogue-ca");
    let (rogue_cert, rogue_key) = issue_ed25519_leaf_cert(
        "rogue-ca",
        &rogue_ca_key,
        "cluster.internal",
        &[[10, 0, 42, 99]],
        &[],
    )
    .expect("rogue cert");
    let rogue_key_der = match &rogue_key {
        PrivateKeyDer::Pkcs8(k) => k.secret_pkcs8_der().to_vec(),
        _ => unreachable!(),
    };
    // Rogue client trusts real CA (so it completes server verification) but presents rogue leaf.
    let mut real_roots = RootCertStore::empty();
    real_roots.add(ca_cert).unwrap();
    let rogue_cli_cfg = crate::tls::build_tls13_mtls_client_config(
        real_roots,
        vec![rogue_cert],
        PrivateKeyDer::Pkcs8(rustls_pki_types::PrivatePkcs8KeyDer::from(rogue_key_der)),
        vec![b"cluster-core-mux/1".to_vec()],
        Arc::clone(&tp),
    )
    .unwrap();
    let _ = rogue_ca;
    let mut srv_rogue = MetalTlsSession::new(Arc::clone(&cfg1.server_config)).unwrap();
    let mut cli_rogue = MetalTlsClientSession::new(
        rogue_cli_cfg,
        ServerName::try_from("cluster.internal").unwrap(),
    )
    .unwrap();
    let mut rogue_rejected = false;
    for _ in 0..24 {
        let _ = cli_rogue.poll(&mut Vec::new());
        if !cli_rogue.pending_ciphertext().is_empty() {
            let bytes = cli_rogue.pending_ciphertext().to_vec();
            cli_rogue.consume_ciphertext(bytes.len());
            srv_rogue.feed_ciphertext(&bytes);
        }
        if srv_rogue.poll(&mut Vec::new()).is_err() {
            rogue_rejected = true;
            break;
        }
        if !srv_rogue.pending_ciphertext().is_empty() {
            let bytes = srv_rogue.pending_ciphertext().to_vec();
            srv_rogue.consume_ciphertext(bytes.len());
            cli_rogue.feed_ciphertext(&bytes);
        }
    }
    assert!(rogue_rejected, "mTLS server must reject rogue CA client cert");
}

#[cfg(all(feature = "metal-net", feature = "http-client"))]
#[test]
fn ipv6_slaac_rss_dns_aaaa_url_and_dual_stack_smoltcp_work() {
    use alloc::{vec, vec::Vec};
    use smoltcp::wire::{IpAddress, IpCidr, Ipv4Address, Ipv4Cidr, Ipv6Address, Ipv6Cidr};

    use crate::{
        ParsedUrl, RssSteerConfig, SharedIpConfig, SharedRssSteer, build_icmpv6_router_solicit,
        decode_dns_aaaa_answer, encode_dns_aaaa_query_bytes, eui64_link_local, eui64_slaac_address,
        parse_icmpv6_router_advert, parse_ip_address, parse_ipv6_address,
    };

    // 1. EUI-64 link-local and SLAAC address derivation (RFC 4291).
    let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let ll = eui64_link_local(mac);
    assert_eq!(
        ll,
        Ipv6Address::new(0xFE80, 0, 0, 0, 0x5054, 0x00FF, 0xFE12, 0x3456)
    );
    let prefix = Ipv6Address::new(0x2001, 0x0DB8, 0xCAFE, 0x0001, 0, 0, 0, 0);
    let slaac = eui64_slaac_address(prefix, mac);
    assert_eq!(
        slaac,
        Ipv6Address::new(0x2001, 0x0DB8, 0xCAFE, 0x0001, 0x5054, 0x00FF, 0xFE12, 0x3456)
    );

    // 2. ICMPv6 Router Solicitation packet & RFC 8200 checksum verification.
    let rs = build_icmpv6_router_solicit(mac);
    assert_eq!(&rs[0..6], &[0x33, 0x33, 0x00, 0x00, 0x00, 0x02]);
    assert_eq!(&rs[12..14], &[0x86, 0xDD]);
    assert_eq!(rs[20], 58); // ICMPv6
    assert_eq!(rs[21], 255); // Hop Limit 255
    assert_eq!(rs[54], 133); // Router Solicitation
    let mut sum = 16u32 + 58u32;
    let mut off = 22usize;
    while off < 70 {
        sum += u32::from(u16::from_be_bytes([rs[off], rs[off + 1]]));
        off += 2;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    assert_eq!(sum as u16, 0xFFFF, "ICMPv6 RS checksum must verify");

    // 3. ICMPv6 Router Advertisement parsing (RFC 4861 §6.1.2).
    let mut ra = [0u8; 14 + 40 + 16 + 32];
    ra[12..14].copy_from_slice(&[0x86, 0xDD]);
    ra[14] = 0x60;
    ra[18..20].copy_from_slice(&(48u16).to_be_bytes());
    ra[20] = 58;
    ra[21] = 255;
    ra[22..38].copy_from_slice(&[0xFE, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    ra[54] = 134; // RA
    ra[60..62].copy_from_slice(&1800u16.to_be_bytes());
    // Prefix Information Option at offset 70 (32 bytes).
    ra[70] = 3; // Type = Prefix Information
    ra[71] = 4; // Length = 4 * 8 = 32B
    ra[72] = 64; // prefix_len = 64
    ra[73] = 0xC0; // L=1, A=1
    ra[74..78].copy_from_slice(&86_400u32.to_be_bytes());
    ra[86..102].copy_from_slice(&prefix.octets());
    let parsed_ra = parse_icmpv6_router_advert(&ra).expect("valid RA");
    assert_eq!(
        parsed_ra.router,
        Ipv6Address::new(0xFE80, 0, 0, 0, 0, 0, 0, 1)
    );
    assert_eq!(parsed_ra.router_lifetime_secs, 1800);
    assert_eq!(parsed_ra.prefix, Some(Ipv6Cidr::new(prefix, 64)));

    // Reject RA with hop_limit != 255 per RFC 4861 §6.1.2.
    let mut bad_ra = ra;
    bad_ra[21] = 64;
    assert!(parse_icmpv6_router_advert(&bad_ra).is_none());

    // 4. SharedIpConfig lock-free dual-stack IPv4 + IPv6 publish/clear independence.
    let shared = SharedIpConfig::new();
    let v4_cidr = Ipv4Cidr::new(Ipv4Address::new(10, 0, 1, 10), 24);
    let v6_cidr = Ipv6Cidr::new(slaac, 64);
    shared.publish(v4_cidr, Some(Ipv4Address::new(10, 0, 1, 1)));
    shared.publish_ipv6(v6_cidr, Some(parsed_ra.router));
    assert_eq!(
        shared.snapshot().1,
        Some((v4_cidr, Some(Ipv4Address::new(10, 0, 1, 1))))
    );
    assert_eq!(
        shared.ipv6_snapshot().1,
        Some((v6_cidr, Some(parsed_ra.router)))
    );
    shared.clear();
    assert!(shared.snapshot().1.is_none());
    assert_eq!(
        shared.ipv6_snapshot().1,
        Some((v6_cidr, Some(parsed_ra.router))),
        "clearing IPv4 must preserve IPv6 config"
    );

    // 5. Dual-stack RSS frame classification (IPv6 UDP, TCP extra ports, ephemeral, ICMPv6 RA).
    let steer = SharedRssSteer::with_core_count(
        RssSteerConfig::default_client_steering()
            .with_extra_udp_ports([7946, 7947, 0, 0])
            .with_extra_tcp_ports([7948, 0, 0, 0]),
        4,
    );
    assert_eq!(steer.target_core(&ra), Some(0)); // ICMPv6 RA -> Core 0
    let mut v6_tcp_mux = [0u8; 74];
    v6_tcp_mux[12..14].copy_from_slice(&[0x86, 0xDD]);
    v6_tcp_mux[14] = 0x60;
    v6_tcp_mux[20] = 6; // TCP
    v6_tcp_mux[56..58].copy_from_slice(&7948u16.to_be_bytes());
    assert_eq!(steer.target_core(&v6_tcp_mux), Some(0));
    v6_tcp_mux[56..58].copy_from_slice(&8080u16.to_be_bytes());
    assert_eq!(steer.target_core(&v6_tcp_mux), None); // App HTTP stays on RSS core
    let core2_range = steer.ephemeral_range_for_core(2);
    v6_tcp_mux[56..58].copy_from_slice(&core2_range.0.to_be_bytes());
    assert_eq!(steer.target_core(&v6_tcp_mux), Some(2));

    // 6. IPv6 URL parsing and DNS AAAA query/response round-trip.
    let v6_url = ParsedUrl::parse("https://[2001:db8::42]:8443/v1/key?x=1").expect("v6 url");
    assert!(v6_url.is_https);
    assert_eq!(v6_url.port, 8443);
    assert_eq!(v6_url.ipv4, None);
    assert_eq!(
        v6_url.ipv6,
        Some(Ipv6Address::new(0x2001, 0x0DB8, 0, 0, 0, 0, 0, 0x42))
    );
    assert_eq!(
        v6_url.ip(),
        Some(IpAddress::Ipv6(Ipv6Address::new(
            0x2001, 0x0DB8, 0, 0, 0, 0, 0, 0x42
        )))
    );
    assert_eq!(
        parse_ipv6_address("[fd00::1]"),
        Some(Ipv6Address::new(0xFD00, 0, 0, 0, 0, 0, 0, 1))
    );
    assert_eq!(
        parse_ip_address("fd00::2"),
        Some(IpAddress::Ipv6(Ipv6Address::new(0xFD00, 0, 0, 0, 0, 0, 0, 2)))
    );

    let q_aaaa = encode_dns_aaaa_query_bytes("s3.dualstack.eu-north-1.amazonaws.com", 0xBEEF)
        .expect("encode AAAA");
    assert_eq!(&q_aaaa[q_aaaa.len() - 4..], &[0, 28, 0, 1]); // QTYPE=28 (AAAA), QCLASS=1
    // Build matching DNS AAAA answer packet with compression pointer 0xC00C.
    let mut ans = q_aaaa.clone();
    ans[2..4].copy_from_slice(&0x8180u16.to_be_bytes()); // standard response, NOERROR
    ans[6..8].copy_from_slice(&1u16.to_be_bytes()); // ANCOUNT = 1
    ans.extend_from_slice(&[0xC0, 0x0C]); // name pointer
    ans.extend_from_slice(&28u16.to_be_bytes()); // RTYPE = AAAA
    ans.extend_from_slice(&1u16.to_be_bytes()); // RCLASS = IN
    ans.extend_from_slice(&300u32.to_be_bytes()); // TTL = 300s
    ans.extend_from_slice(&16u16.to_be_bytes()); // RDLENGTH = 16
    let expected_v6 = Ipv6Address::new(0x2600, 0x1FA0, 0x8000, 1, 0, 0, 0, 0x99);
    ans.extend_from_slice(&expected_v6.octets());
    let (decoded_ip, ttl) = decode_dns_aaaa_answer(&ans, 0xBEEF).expect("decode AAAA");
    assert_eq!(decoded_ip, expected_v6);
    assert_eq!(ttl, 300);

    // 7. Verify smoltcp Interface holds IPv4 + EUI-64 link-local + global IPv6 simultaneously,
    //    preserves IPv6 CIDRs across IPv4 renewals (`iface-max-addr-count-4`), and delivers live
    //    IPv6 UDP packets over NDP neighbor resolution.
    struct DummyTx<'a>(&'a mut Vec<Vec<u8>>);
    impl smoltcp::phy::TxToken for DummyTx<'_> {
        fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
            let mut b = vec![0u8; len];
            let r = f(&mut b);
            self.0.push(b);
            r
        }
    }
    struct DummyRx(Vec<u8>);
    impl smoltcp::phy::RxToken for DummyRx {
        fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
            f(&self.0)
        }
    }
    struct DummyPhy {
        rx: Vec<Vec<u8>>,
        tx: Vec<Vec<u8>>,
    }
    impl smoltcp::phy::Device for DummyPhy {
        type RxToken<'a> = DummyRx;
        type TxToken<'a> = DummyTx<'a>;
        fn receive(&mut self, _: smoltcp::time::Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let p = self.rx.pop()?;
            Some((DummyRx(p), DummyTx(&mut self.tx)))
        }
        fn transmit(&mut self, _: smoltcp::time::Instant) -> Option<Self::TxToken<'_>> {
            Some(DummyTx(&mut self.tx))
        }
        fn capabilities(&self) -> smoltcp::phy::DeviceCapabilities {
            let mut caps = smoltcp::phy::DeviceCapabilities::default();
            caps.medium = smoltcp::phy::Medium::Ethernet;
            caps.max_transmission_unit = 1500;
            caps
        }
    }

    let mut phy_a = DummyPhy { rx: Vec::new(), tx: Vec::new() };
    let mut iface = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(smoltcp::wire::EthernetAddress(mac).into()),
        &mut phy_a,
        smoltcp::time::Instant::from_millis(0),
    );
    iface.update_ip_addrs(|addrs| {
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(ll, 64))).unwrap();
        addrs.push(IpCidr::Ipv6(v6_cidr)).unwrap();
        addrs.push(IpCidr::Ipv4(v4_cidr)).unwrap();
    });
    // Simulate DHCPv4 renewal retaining non-IPv4 CIDRs.
    let renewed = Ipv4Cidr::new(Ipv4Address::new(10, 0, 1, 20), 24);
    iface.update_ip_addrs(|addrs| {
        addrs.retain(|c| !matches!(c, IpCidr::Ipv4(_)));
        addrs.push(IpCidr::Ipv4(renewed)).unwrap();
    });
    assert!(iface.has_ip_addr(IpAddress::Ipv6(ll)));
    assert!(iface.has_ip_addr(IpAddress::Ipv6(slaac)));
    assert!(iface.has_ip_addr(IpAddress::Ipv4(Ipv4Address::new(10, 0, 1, 20))));
    assert!(!iface.has_ip_addr(IpAddress::Ipv4(Ipv4Address::new(10, 0, 1, 10))));

    // Live IPv6 UDP datagram round-trip across two dual-stack smoltcp interfaces (NDP NS/NA + UDP).
    let mac_b = [0x52, 0x54, 0x00, 0x12, 0x34, 0x99];
    let slaac_b = eui64_slaac_address(prefix, mac_b);
    let mut phy_b = DummyPhy { rx: Vec::new(), tx: Vec::new() };
    let mut iface_b = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(smoltcp::wire::EthernetAddress(mac_b).into()),
        &mut phy_b,
        smoltcp::time::Instant::from_millis(0),
    );
    iface_b.update_ip_addrs(|addrs| {
        addrs
            .push(IpCidr::Ipv6(Ipv6Cidr::new(eui64_link_local(mac_b), 64)))
            .unwrap();
        addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(slaac_b, 64))).unwrap();
    });
    let mut socks_a = smoltcp::iface::SocketSet::new(vec![]);
    let mut socks_b = smoltcp::iface::SocketSet::new(vec![]);
    let mut udp_a = crate::MetalUdpSocket::bind(&mut socks_a, 7946, 4, 4).unwrap();
    let mut udp_b = crate::MetalUdpSocket::bind(&mut socks_b, 7946, 4, 4).unwrap();
    udp_a
        .try_send(
            &mut socks_a,
            smoltcp::wire::IpEndpoint::new(IpAddress::Ipv6(slaac_b), 7946),
            b"ipv6-raft-ping",
        )
        .unwrap();
    let mut got: Option<(Vec<u8>, IpAddress)> = None;
    for step in 0..20i64 {
        let ts = smoltcp::time::Instant::from_millis(step * 10);
        let _ = iface.poll(ts, &mut phy_a, &mut socks_a);
        phy_b.rx.append(&mut phy_a.tx);
        let _ = iface_b.poll(ts, &mut phy_b, &mut socks_b);
        phy_a.rx.append(&mut phy_b.tx);
        if let Some(pair) = udp_b.try_recv_in_place(&mut socks_b, |d, ep| (d.to_vec(), ep.addr)) {
            got = Some(pair);
            break;
        }
    }
    assert_eq!(got, Some((b"ipv6-raft-ping".to_vec(), IpAddress::Ipv6(slaac))));
}

#[cfg(feature = "http")]
#[test]
fn http_server_portable_request_response_headers_and_deferred_completion() {
    use alloc::{format, string::String, vec, vec::Vec};
    use http1_core::{HttpResponse, PortableRouter};
    use smoltcp::wire::{EthernetAddress, IpAddress, IpCidr, Ipv4Address, Ipv4Cidr};

    use crate::http_server::{HttpDeferredToken, HttpServerConfig, MetalHttpWsServer};

    struct DummyTx<'a>(&'a mut Vec<Vec<u8>>);
    impl smoltcp::phy::TxToken for DummyTx<'_> {
        fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
            let mut b = vec![0u8; len];
            let r = f(&mut b);
            self.0.push(b);
            r
        }
    }
    struct DummyRx(Vec<u8>);
    impl smoltcp::phy::RxToken for DummyRx {
        fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
            f(&self.0)
        }
    }
    struct DummyPhy {
        rx: Vec<Vec<u8>>,
        tx: Vec<Vec<u8>>,
    }
    impl smoltcp::phy::Device for DummyPhy {
        type RxToken<'a> = DummyRx;
        type TxToken<'a> = DummyTx<'a>;
        fn receive(
            &mut self,
            _: smoltcp::time::Instant,
        ) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let p = self.rx.pop()?;
            Some((DummyRx(p), DummyTx(&mut self.tx)))
        }
        fn transmit(&mut self, _: smoltcp::time::Instant) -> Option<Self::TxToken<'_>> {
            Some(DummyTx(&mut self.tx))
        }
        fn capabilities(&self) -> smoltcp::phy::DeviceCapabilities {
            let mut caps = smoltcp::phy::DeviceCapabilities::default();
            caps.medium = smoltcp::phy::Medium::Ethernet;
            caps.max_transmission_unit = 1500;
            caps
        }
    }

    let mac_srv = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
    let mac_cli = [0x02, 0x00, 0x00, 0x00, 0x00, 0x02];
    let ip_srv = Ipv4Address::new(10, 10, 0, 1);
    let ip_cli = Ipv4Address::new(10, 10, 0, 2);

    let mut phy_srv = DummyPhy {
        rx: Vec::new(),
        tx: Vec::new(),
    };
    let mut phy_cli = DummyPhy {
        rx: Vec::new(),
        tx: Vec::new(),
    };
    let mut iface_srv = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(EthernetAddress(mac_srv).into()),
        &mut phy_srv,
        smoltcp::time::Instant::from_millis(0),
    );
    iface_srv.update_ip_addrs(|a| {
        a.push(IpCidr::Ipv4(Ipv4Cidr::new(ip_srv, 24))).unwrap();
    });
    let mut iface_cli = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(EthernetAddress(mac_cli).into()),
        &mut phy_cli,
        smoltcp::time::Instant::from_millis(0),
    );
    iface_cli.update_ip_addrs(|a| {
        a.push(IpCidr::Ipv4(Ipv4Cidr::new(ip_cli, 24))).unwrap();
    });

    let mut socks_srv = smoltcp::iface::SocketSet::new(vec![]);
    let mut socks_cli = smoltcp::iface::SocketSet::new(vec![]);
    let mut server = MetalHttpWsServer::new(
        &mut socks_srv,
        None,
        HttpServerConfig {
            http_port: 8080,
            http_slots: 2,
            tls_slots: 0,
            ..HttpServerConfig::default()
        },
    );

    let cli_sock = smoltcp::socket::tcp::Socket::new(
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 8192]),
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 8192]),
    );
    let cli_h = socks_cli.add(cli_sock);
    socks_cli
        .get_mut::<smoltcp::socket::tcp::Socket<'_>>(cli_h)
        .connect(iface_cli.context(), (IpAddress::Ipv4(ip_srv), 8080), 40_001)
        .unwrap();

    let router = PortableRouter::<()>::new().get("/items/:id", |ctx, _| async move {
        let id = ctx.param("id").unwrap_or("");
        let tok = ctx.header("x-token").unwrap_or("");
        HttpResponse::ok_text(format!("{id}:{tok}"))
            .try_with_header("X-Served-By", "metal-net")
            .unwrap()
    });

    let mut sent_req = false;
    let mut deferred: Option<(HttpDeferredToken, http1_core::OwnedHttpRequest)> = None;
    let mut received = Vec::new();
    for step in 0..40u64 {
        let ts = smoltcp::time::Instant::from_millis((step * 10) as i64);
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut socks_cli);
        phy_srv.rx.append(&mut phy_cli.tx);
        let _ = iface_srv.poll(ts, &mut phy_srv, &mut socks_srv);
        server.poll(
            &mut socks_srv,
            step * 10,
            true,
            |req, resp| {
                let owned = req.to_owned_request();
                let tok = resp.defer(req.keep_alive);
                deferred = Some((tok, owned));
            },
            |_, _| {},
        );
        if let Some((tok, owned)) = deferred.take() {
            let reply = futures_lite::future::block_on(router.dispatch(owned, &()));
            assert!(server.complete_deferred_response(tok, &reply));
        }
        let _ = iface_srv.poll(ts, &mut phy_srv, &mut socks_srv);
        phy_cli.rx.append(&mut phy_srv.tx);
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut socks_cli);

        let cli = socks_cli.get_mut::<smoltcp::socket::tcp::Socket<'_>>(cli_h);
        if !sent_req && cli.can_send() {
            cli.send_slice(
                b"GET /items/77 HTTP/1.1\r\nHost: metal\r\nX-Token: abc\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            sent_req = true;
        }
        while cli.can_recv() {
            let mut buf = [0u8; 512];
            match cli.recv_slice(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => received.extend_from_slice(&buf[..n]),
            }
        }
    }

    let text = String::from_utf8(received).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "got: {text}");
    assert!(text.contains("X-Served-By: metal-net\r\n"), "got: {text}");
    assert!(text.ends_with("\r\n\r\n77:abc"), "got: {text}");
}

#[cfg(all(feature = "http", feature = "tcp-client"))]
#[test]
fn wave7d3_http_stream_256_slots_reno_window_scaling_and_dns_core() {
    use alloc::{vec, vec::Vec};
    use smoltcp::{
        socket::tcp::CongestionControl,
        wire::{EthernetAddress, IpAddress, IpCidr, Ipv4Address, Ipv4Cidr},
    };

    use crate::{
        HttpServerConfig, MAX_HTTP_SERVER_SLOTS, MAX_STREAM_SERVER_SLOTS, MetalHttpWsServer,
        MetalStreamServer, StreamServerConfig, decode_dns_aaaa_answer, encode_dns_aaaa_query_bytes,
    };

    assert_eq!(MAX_HTTP_SERVER_SLOTS, 256);
    assert_eq!(MAX_STREAM_SERVER_SLOTS, 256);

    // 1. Verify MetalHttpWsServer and MetalStreamServer support >64 slots (128 slots,
    //    spanning multiple u64 words in the 256-bit active mask) and serve slot #70 cleanly.
    struct DummyTx<'a>(&'a mut Vec<Vec<u8>>);
    impl smoltcp::phy::TxToken for DummyTx<'_> {
        fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
            let mut b = vec![0u8; len];
            let r = f(&mut b);
            self.0.push(b);
            r
        }
    }
    struct DummyRx(Vec<u8>);
    impl smoltcp::phy::RxToken for DummyRx {
        fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
            f(&self.0)
        }
    }
    struct DummyPhy {
        rx: Vec<Vec<u8>>,
        tx: Vec<Vec<u8>>,
    }
    impl smoltcp::phy::Device for DummyPhy {
        type RxToken<'a> = DummyRx;
        type TxToken<'a> = DummyTx<'a>;
        fn receive(
            &mut self,
            _: smoltcp::time::Instant,
        ) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
            let p = self.rx.pop()?;
            Some((DummyRx(p), DummyTx(&mut self.tx)))
        }
        fn transmit(&mut self, _: smoltcp::time::Instant) -> Option<Self::TxToken<'_>> {
            Some(DummyTx(&mut self.tx))
        }
        fn capabilities(&self) -> smoltcp::phy::DeviceCapabilities {
            let mut caps = smoltcp::phy::DeviceCapabilities::default();
            caps.medium = smoltcp::phy::Medium::Ethernet;
            caps.max_transmission_unit = 1500;
            caps
        }
    }

    let mut stream_socks = smoltcp::iface::SocketSet::new(vec![]);
    let stream_srv = MetalStreamServer::new(
        &mut stream_socks,
        None,
        StreamServerConfig {
            port: 7948,
            slots: 128,
            tcp_rx_buf_bytes: 4096,
            tcp_tx_buf_bytes: 4096,
            ..StreamServerConfig::default()
        },
    );
    assert_eq!(stream_srv.active_slots(), 0);

    let mut phy_srv = DummyPhy {
        rx: Vec::new(),
        tx: Vec::new(),
    };
    let mut phy_cli = DummyPhy {
        rx: Vec::new(),
        tx: Vec::new(),
    };
    let ip_srv = Ipv4Address::new(10, 20, 0, 1);
    let ip_cli = Ipv4Address::new(10, 20, 0, 2);
    let mut iface_srv = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(EthernetAddress([0x02, 0, 0, 0, 0, 1]).into()),
        &mut phy_srv,
        smoltcp::time::Instant::from_millis(0),
    );
    iface_srv.update_ip_addrs(|a| {
        a.push(IpCidr::Ipv4(Ipv4Cidr::new(ip_srv, 24))).unwrap();
    });
    let mut iface_cli = smoltcp::iface::Interface::new(
        smoltcp::iface::Config::new(EthernetAddress([0x02, 0, 0, 0, 0, 2]).into()),
        &mut phy_cli,
        smoltcp::time::Instant::from_millis(0),
    );
    iface_cli.update_ip_addrs(|a| {
        a.push(IpCidr::Ipv4(Ipv4Cidr::new(ip_cli, 24))).unwrap();
    });

    let mut socks_srv = smoltcp::iface::SocketSet::new(vec![]);
    let mut http_srv = MetalHttpWsServer::new(
        &mut socks_srv,
        None,
        HttpServerConfig {
            http_port: 8080,
            http_slots: 128,
            tls_slots: 0,
            tcp_rx_buf_bytes: 4096,
            tcp_tx_buf_bytes: 4096,
            ..HttpServerConfig::default()
        },
    );

    // Connect 70 concurrent clients so slot indices >= 64 (word 1) are actively used.
    let mut socks_cli = smoltcp::iface::SocketSet::new(vec![]);
    let mut cli_handles = Vec::with_capacity(70);
    for i in 0..70u16 {
        let s = smoltcp::socket::tcp::Socket::new(
            smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 4096]),
            smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 4096]),
        );
        assert_eq!(
            s.congestion_control(),
            CongestionControl::Reno,
            "smoltcp socket-tcp-reno must be active by default"
        );
        let h = socks_cli.add(s);
        socks_cli
            .get_mut::<smoltcp::socket::tcp::Socket<'_>>(h)
            .connect(iface_cli.context(), (IpAddress::Ipv4(ip_srv), 8080), 41_000 + i)
            .unwrap();
        cli_handles.push(h);
    }

    let mut sent = [false; 70];
    let mut done = [false; 70];
    for step in 0..80u64 {
        let ts = smoltcp::time::Instant::from_millis((step * 5) as i64);
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut socks_cli);
        phy_srv.rx.append(&mut phy_cli.tx);
        let _ = iface_srv.poll(ts, &mut phy_srv, &mut socks_srv);
        http_srv.poll(
            &mut socks_srv,
            step * 5,
            step < 40,
            |req, resp| {
                resp.respond("200 OK", "text/plain", b"ok", req.keep_alive);
            },
            |_, _| {},
        );
        let _ = iface_srv.poll(ts, &mut phy_srv, &mut socks_srv);
        phy_cli.rx.append(&mut phy_srv.tx);
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut socks_cli);

        for (i, &h) in cli_handles.iter().enumerate() {
            let cli = socks_cli.get_mut::<smoltcp::socket::tcp::Socket<'_>>(h);
            if !sent[i] && cli.can_send() {
                let _ = cli.send_slice(b"GET / HTTP/1.1\r\nHost: m\r\nConnection: close\r\n\r\n");
                sent[i] = true;
            }
            if !done[i] && cli.can_recv() {
                let mut buf = [0u8; 256];
                if let Ok(n) = cli.recv_slice(&mut buf)
                    && n > 0
                {
                    done[i] = true;
                }
            }
        }
        if done.iter().all(|&d| d) {
            break;
        }
    }
    assert!(
        done.iter().all(|&d| d),
        "all 70 concurrent HTTP connections (crossing 64-slot boundary) must complete"
    );
    assert_eq!(http_srv.total_requests_served(), 70);

    // 2. Verify RFC 7323 TCP window scaling (>64 KiB socket buffers) + Reno congestion control.
    let mut big_srv_socks = smoltcp::iface::SocketSet::new(vec![]);
    let mut big_cli_socks = smoltcp::iface::SocketSet::new(vec![]);
    let mut s_srv = smoltcp::socket::tcp::Socket::new(
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 131_072]),
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 131_072]),
    );
    s_srv.listen(9090).unwrap();
    let h_srv = big_srv_socks.add(s_srv);
    let s_cli = smoltcp::socket::tcp::Socket::new(
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 131_072]),
        smoltcp::socket::tcp::SocketBuffer::new(vec![0u8; 131_072]),
    );
    let h_cli = big_cli_socks.add(s_cli);
    big_cli_socks
        .get_mut::<smoltcp::socket::tcp::Socket<'_>>(h_cli)
        .connect(iface_cli.context(), (IpAddress::Ipv4(ip_srv), 9090), 50_001)
        .unwrap();

    let payload = vec![0xA5u8; 96 * 1024];
    let mut sent_off = 0usize;
    let mut recvd = 0usize;
    let mut buf = [0u8; 4096];
    for step in 0..200u64 {
        let ts = smoltcp::time::Instant::from_millis((step * 5) as i64);
        let cli = big_cli_socks.get_mut::<smoltcp::socket::tcp::Socket<'_>>(h_cli);
        if sent_off < payload.len()
            && cli.can_send()
            && let Ok(n) = cli.send_slice(&payload[sent_off..])
        {
            sent_off += n;
        }
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut big_cli_socks);
        phy_srv.rx.append(&mut phy_cli.tx);
        let _ = iface_srv.poll(ts, &mut phy_srv, &mut big_srv_socks);
        let srv = big_srv_socks.get_mut::<smoltcp::socket::tcp::Socket<'_>>(h_srv);
        while srv.can_recv() {
            match srv.recv_slice(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => recvd += n,
            }
        }
        phy_cli.rx.append(&mut phy_srv.tx);
        let _ = iface_cli.poll(ts, &mut phy_cli, &mut big_cli_socks);
        if recvd == payload.len() {
            break;
        }
    }
    assert_eq!(recvd, payload.len(), "96 KiB window-scaled Reno stream must complete");

    // 3. Verify dns-core delegates cleanly including TC=1 truncation rejection.
    let mut trunc = encode_dns_aaaa_query_bytes("example.internal", 0x4242).unwrap();
    trunc[2] = 0x83; // QR=1, TC=1, RD=1
    trunc[3] = 0x80;
    assert!(decode_dns_aaaa_answer(&trunc, 0x4242).is_err());
}
