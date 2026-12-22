//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` TLS 1.3 server
//! transport over [`rustls`] (`UnbufferedServerConnection`) and audited
//! RustCrypto / dalek primitives.
//!
//! ## Zero C Dependencies, Full RFC 8446 TLS 1.3
//!
//! - **Cipher suites**: Automatically prioritizes `TLS13_AES_128_GCM_SHA256`
//!   when hardware AES + carry-less multiply (`AES-NI` + `PCLMULQDQ` on `x86_64`,
//!   ARMv8 `AES` + `PMULL` on `aarch64`) is detected at runtime, or
//!   `TLS13_CHACHA20_POLY1305_SHA256` (SIMD `AVX2`/`SSE2`/`NEON`) on CPUs
//!   without hardware AES.
//! - **Hashing & HMAC**: Hardware `SHA-NI` (`x86_64`) / ARMv8 `SHA2` (`aarch64`)
//!   with transparent software fallback.
//! - **Key exchange**: `X25519` (`x25519-dalek`) with small-order contributory
//!   shared-secret rejection (`was_contributory()`).
//! - **Signatures & certificates**: `Ed25519` (`ed25519-dalek`) supporting both
//!   caller-supplied PKCS#8 DER keys + certificate chains AND on-boot self-signed
//!   X.509 v3 Ed25519 certificate generation ([`generate_self_signed_ed25519`]).
//! - **CSPRNG**: Lock-free, SMP-safe SHA-256 CTR-DRBG seeded via
//!   [`seed_metal_rng`] from `VirtioRng`, `RDRAND`/`RDTSC`, and NIC MAC entropy.

#![forbid(unsafe_code)]

use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use core::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use ed25519_dalek::{Signer as _, VerifyingKey};
use rustls::{
    CipherSuite, ClientConfig, ConnectionTrafficSecrets, ContentType, Error, NamedGroup,
    PeerMisbehaved, ProtocolVersion, RootCertStore, ServerConfig, SignatureAlgorithm,
    SignatureScheme, SupportedCipherSuite, Tls13CipherSuite,
    client::UnbufferedClientConnection,
    crypto::{
        ActiveKeyExchange, CipherSuiteCommon, CryptoProvider, GetRandomFailed, KeyProvider,
        SecureRandom, SharedSecret, SupportedKxGroup, WebPkiSupportedAlgorithms,
        cipher::{
            AeadKey, InboundOpaqueMessage, InboundPlainMessage, Iv, MessageDecrypter,
            MessageEncrypter, Nonce, OutboundOpaqueMessage, OutboundPlainMessage, PrefixedPayload,
            Tls13AeadAlgorithm, UnsupportedOperationError, make_tls13_aad,
        },
        hash::{self, HashAlgorithm},
        hmac as rustls_hmac,
        tls13::HkdfUsingHmac,
    },
    ffdhe_groups::FfdheGroup,
    server::{UnbufferedServerConnection, WebPkiClientVerifier},
    sign::{Signer, SigningKey},
    time_provider::TimeProvider,
    unbuffered::{ConnectionState, EncodeError, EncryptError, InsufficientSizeError},
    version::TLS13,
};
use rustls_pki_types::{
    AlgorithmIdentifier, CertificateDer, InvalidSignature, PrivateKeyDer, PrivatePkcs8KeyDer,
    ServerName, SignatureVerificationAlgorithm, SubjectPublicKeyInfoDer, UnixTime, alg_id,
    pem::PemObject,
};
use x25519_dalek::{PublicKey as X25519PublicKey, StaticSecret as X25519StaticSecret};
use zeroize::Zeroize as _;

use crate::crypto_hw::{HwAes128Gcm, HwChaCha20Poly1305, HwHmacSha256, HwSha256};

const AEAD_TAG_LEN: usize = 16;
const MAX_TLS_RX_BYTES: usize = 32 * 1024;
const MAX_TLS_TX_BYTES: usize = 64 * 1024;
const MAX_TLS_RECORD_PLAINTEXT: usize = 16 * 1024;
const MAX_POLL_STEPS: usize = 64;

// ---------------------------------------------------------------------------
// Lock-free SHA-256 CTR-DRBG CSPRNG
// ---------------------------------------------------------------------------

static RNG_KEY: [AtomicU64; 4] = [
    AtomicU64::new(0x243F_6A88_85A3_08D3),
    AtomicU64::new(0x1319_8A2E_0370_7344),
    AtomicU64::new(0xA409_3822_299F_31D0),
    AtomicU64::new(0x082E_FA98_EC4E_6C89),
];
static RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Mixes hardware entropy (for example `VirtioRng`, `RDRAND`, `RDTSC`, and NIC
/// MAC bytes) into the global bare-metal CSPRNG used by [`metal_crypto_provider`]
/// and [`generate_self_signed_ed25519`].
pub fn seed_metal_rng(entropy: &[u8]) {
    let mut hasher = HwSha256::new();
    hasher.update(b"glommio-metal-csprng-reseed-v1");
    for word in &RNG_KEY {
        hasher.update(&word.load(Ordering::Acquire).to_le_bytes());
    }
    hasher.update(&RNG_COUNTER.fetch_add(1, Ordering::AcqRel).to_le_bytes());
    hasher.update(entropy);
    let mut digest = hasher.finalize();
    for (i, chunk) in digest.as_chunks::<8>().0.iter().enumerate() {
        let w = u64::from_le_bytes(*chunk);
        RNG_KEY[i].store(w, Ordering::Release);
    }
    digest.zeroize();
}

/// Fills `buf` with cryptographically strong pseudo-random bytes from the
/// lock-free bare-metal SHA-256 CTR-DRBG.
pub fn fill_metal_random(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    let mut key = [0u8; 32];
    for (i, word) in RNG_KEY.iter().enumerate() {
        key[i * 8..(i + 1) * 8].copy_from_slice(&word.load(Ordering::Acquire).to_le_bytes());
    }
    let blocks = buf.len().div_ceil(32) as u64;
    let base_ctr = RNG_COUNTER.fetch_add(blocks, Ordering::Relaxed);
    for (idx, chunk) in buf.chunks_mut(32).enumerate() {
        let mut h = HwSha256::new();
        h.update(b"glommio-metal-csprng-block-v1");
        h.update(&key);
        h.update(&base_ctr.wrapping_add(idx as u64).to_le_bytes());
        let mut block = h.finalize();
        chunk.copy_from_slice(&block[..chunk.len()]);
        block.zeroize();
    }
    key.zeroize();
}

#[derive(Debug)]
struct MetalSecureRandom;

impl SecureRandom for MetalSecureRandom {
    fn fill(&self, buf: &mut [u8]) -> Result<(), GetRandomFailed> {
        fill_metal_random(buf);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Hash (SHA-256) & HMAC (HMAC-SHA256)
// ---------------------------------------------------------------------------

struct Sha256Hash;

impl hash::Hash for Sha256Hash {
    fn start(&self) -> Box<dyn hash::Context> {
        Box::new(Sha256Context(HwSha256::new()))
    }

    fn hash(&self, data: &[u8]) -> hash::Output {
        hash::Output::new(&HwSha256::digest(data))
    }

    fn output_len(&self) -> usize {
        32
    }

    fn algorithm(&self) -> HashAlgorithm {
        HashAlgorithm::SHA256
    }
}

struct Sha256Context(HwSha256);

impl hash::Context for Sha256Context {
    fn fork_finish(&self) -> hash::Output {
        hash::Output::new(&self.0.clone().finalize())
    }

    fn fork(&self) -> Box<dyn hash::Context> {
        Box::new(Self(self.0.clone()))
    }

    fn finish(self: Box<Self>) -> hash::Output {
        hash::Output::new(&self.0.finalize())
    }

    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}

struct HmacSha256;

impl rustls_hmac::Hmac for HmacSha256 {
    fn with_key(&self, key: &[u8]) -> Box<dyn rustls_hmac::Key> {
        Box::new(HmacSha256Key(HwHmacSha256::new(key)))
    }

    fn hash_output_len(&self) -> usize {
        32
    }
}

struct HmacSha256Key(HwHmacSha256);

impl rustls_hmac::Key for HmacSha256Key {
    fn sign_concat(&self, first: &[u8], middle: &[&[u8]], last: &[u8]) -> rustls_hmac::Tag {
        rustls_hmac::Tag::new(&self.0.sign_concat(first, middle, last))
    }

    fn tag_len(&self) -> usize {
        32
    }
}

// ---------------------------------------------------------------------------
// TLS 1.3 AEADs: Hardware AES-128-GCM & SIMD ChaCha20-Poly1305
// ---------------------------------------------------------------------------

struct ChaCha20Poly1305Aead;

impl Tls13AeadAlgorithm for ChaCha20Poly1305Aead {
    fn encrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageEncrypter> {
        let key_arr: &[u8; 32] = key.as_ref().try_into().expect("32-byte ChaCha20 key");
        Box::new(ChaChaCrypter {
            cipher: HwChaCha20Poly1305::new(key_arr),
            iv,
        })
    }

    fn decrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageDecrypter> {
        let key_arr: &[u8; 32] = key.as_ref().try_into().expect("32-byte ChaCha20 key");
        Box::new(ChaChaCrypter {
            cipher: HwChaCha20Poly1305::new(key_arr),
            iv,
        })
    }

    fn key_len(&self) -> usize {
        32
    }

    fn extract_keys(
        &self,
        key: AeadKey,
        iv: Iv,
    ) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        Ok(ConnectionTrafficSecrets::Chacha20Poly1305 { key, iv })
    }
}

struct ChaChaCrypter {
    cipher: HwChaCha20Poly1305,
    iv: Iv,
}

impl MessageEncrypter for ChaChaCrypter {
    fn encrypt(
        &mut self,
        msg: OutboundPlainMessage<'_>,
        seq: u64,
    ) -> Result<OutboundOpaqueMessage, Error> {
        let total_len = self.encrypted_payload_len(msg.payload.len());
        let mut payload = PrefixedPayload::with_capacity(total_len);
        payload.extend_from_chunks(&msg.payload);
        payload.extend_from_slice(&[u8::from(msg.typ)]);

        let nonce = Nonce::new(&self.iv, seq).0;
        let aad = make_tls13_aad(total_len);
        let tag = self
            .cipher
            .encrypt_in_place_detached(&nonce, &aad, payload.as_mut());
        payload.extend_from_slice(&tag);

        Ok(OutboundOpaqueMessage::new(
            ContentType::ApplicationData,
            ProtocolVersion::TLSv1_2,
            payload,
        ))
    }

    fn encrypted_payload_len(&self, payload_len: usize) -> usize {
        payload_len + 1 + AEAD_TAG_LEN
    }
}

impl MessageDecrypter for ChaChaCrypter {
    fn decrypt<'a>(
        &mut self,
        mut msg: InboundOpaqueMessage<'a>,
        seq: u64,
    ) -> Result<InboundPlainMessage<'a>, Error> {
        let payload = &mut msg.payload;
        if payload.len() < AEAD_TAG_LEN {
            return Err(Error::DecryptError);
        }
        let nonce = Nonce::new(&self.iv, seq).0;
        let aad = make_tls13_aad(payload.len());
        let ct_len = payload.len() - AEAD_TAG_LEN;
        let (ct, tag_slice) = payload.split_at_mut(ct_len);
        let tag: &[u8; 16] = (&*tag_slice).try_into().map_err(|_| Error::DecryptError)?;
        if !self.cipher.decrypt_in_place_detached(&nonce, &aad, ct, tag) {
            return Err(Error::DecryptError);
        }
        payload.truncate(ct_len);
        msg.into_tls13_unpadded_message()
    }
}

struct Aes128GcmAead;

impl Tls13AeadAlgorithm for Aes128GcmAead {
    fn encrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageEncrypter> {
        let key_arr: &[u8; 16] = key.as_ref().try_into().expect("16-byte AES-128 key");
        Box::new(Aes128GcmCrypter {
            cipher: HwAes128Gcm::new(key_arr),
            iv,
        })
    }

    fn decrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageDecrypter> {
        let key_arr: &[u8; 16] = key.as_ref().try_into().expect("16-byte AES-128 key");
        Box::new(Aes128GcmCrypter {
            cipher: HwAes128Gcm::new(key_arr),
            iv,
        })
    }

    fn key_len(&self) -> usize {
        16
    }

    fn extract_keys(
        &self,
        key: AeadKey,
        iv: Iv,
    ) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        Ok(ConnectionTrafficSecrets::Aes128Gcm { key, iv })
    }
}

struct Aes128GcmCrypter {
    cipher: HwAes128Gcm,
    iv: Iv,
}

impl MessageEncrypter for Aes128GcmCrypter {
    fn encrypt(
        &mut self,
        msg: OutboundPlainMessage<'_>,
        seq: u64,
    ) -> Result<OutboundOpaqueMessage, Error> {
        let total_len = self.encrypted_payload_len(msg.payload.len());
        let mut payload = PrefixedPayload::with_capacity(total_len);
        payload.extend_from_chunks(&msg.payload);
        payload.extend_from_slice(&[u8::from(msg.typ)]);

        let nonce = Nonce::new(&self.iv, seq).0;
        let aad = make_tls13_aad(total_len);
        let tag = self
            .cipher
            .encrypt_in_place_detached(&nonce, &aad, payload.as_mut());
        payload.extend_from_slice(&tag);

        Ok(OutboundOpaqueMessage::new(
            ContentType::ApplicationData,
            ProtocolVersion::TLSv1_2,
            payload,
        ))
    }

    fn encrypted_payload_len(&self, payload_len: usize) -> usize {
        payload_len + 1 + AEAD_TAG_LEN
    }
}

impl MessageDecrypter for Aes128GcmCrypter {
    fn decrypt<'a>(
        &mut self,
        mut msg: InboundOpaqueMessage<'a>,
        seq: u64,
    ) -> Result<InboundPlainMessage<'a>, Error> {
        let payload = &mut msg.payload;
        if payload.len() < AEAD_TAG_LEN {
            return Err(Error::DecryptError);
        }
        let nonce = Nonce::new(&self.iv, seq).0;
        let aad = make_tls13_aad(payload.len());
        let ct_len = payload.len() - AEAD_TAG_LEN;
        let (ct, tag_slice) = payload.split_at_mut(ct_len);
        let tag: &[u8; 16] = (&*tag_slice).try_into().map_err(|_| Error::DecryptError)?;
        if !self.cipher.decrypt_in_place_detached(&nonce, &aad, ct, tag) {
            return Err(Error::DecryptError);
        }
        payload.truncate(ct_len);
        msg.into_tls13_unpadded_message()
    }
}

/// Pure-Rust `TLS_CHACHA20_POLY1305_SHA256` cipher suite for [`metal_crypto_provider`].
pub static TLS13_CHACHA20_POLY1305_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls13(&Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS13_CHACHA20_POLY1305_SHA256,
            hash_provider: &Sha256Hash,
            confidentiality_limit: u64::MAX,
        },
        hkdf_provider: &HkdfUsingHmac(&HmacSha256),
        aead_alg: &ChaCha20Poly1305Aead,
        quic: None,
    });

/// Pure-Rust `TLS_AES_128_GCM_SHA256` cipher suite for [`metal_crypto_provider`].
pub static TLS13_AES_128_GCM_SHA256: SupportedCipherSuite =
    SupportedCipherSuite::Tls13(&Tls13CipherSuite {
        common: CipherSuiteCommon {
            suite: CipherSuite::TLS13_AES_128_GCM_SHA256,
            hash_provider: &Sha256Hash,
            confidentiality_limit: 1 << 24,
        },
        hkdf_provider: &HkdfUsingHmac(&HmacSha256),
        aead_alg: &Aes128GcmAead,
        quic: None,
    });

// ---------------------------------------------------------------------------
// X25519 Ephemeral Key Exchange
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct X25519Group;

impl SupportedKxGroup for X25519Group {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        let mut raw = [0u8; 32];
        fill_metal_random(&mut raw);
        let secret = X25519StaticSecret::from(raw);
        raw.zeroize();
        let pub_key = X25519PublicKey::from(&secret).to_bytes();
        Ok(Box::new(X25519ActiveKx { secret, pub_key }))
    }

    fn ffdhe_group(&self) -> Option<FfdheGroup<'static>> {
        None
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

struct X25519ActiveKx {
    secret: X25519StaticSecret,
    pub_key: [u8; 32],
}

impl ActiveKeyExchange for X25519ActiveKx {
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        let peer_arr: [u8; 32] = peer_pub_key
            .try_into()
            .map_err(|_| Error::from(PeerMisbehaved::InvalidKeyShare))?;
        let shared = self.secret.diffie_hellman(&X25519PublicKey::from(peer_arr));
        if !shared.was_contributory() {
            return Err(Error::from(PeerMisbehaved::InvalidKeyShare));
        }
        Ok(SharedSecret::from(shared.as_bytes().as_slice()))
    }

    fn pub_key(&self) -> &[u8] {
        &self.pub_key
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

// ---------------------------------------------------------------------------
// Ed25519 Signing, PKCS#8 Loading, Verification, and Self-Signed X.509 v3 DER
// ---------------------------------------------------------------------------

const OID_ED25519: &[u8] = &[0x2B, 0x65, 0x70]; // 1.3.101.112
const ED25519_SPKI_PREFIX: &[u8] = &[
    0x30, 0x2A, // SEQUENCE (42)
    0x30, 0x05, //   SEQUENCE (5)
    0x06, 0x03, 0x2B, 0x65, 0x70, // OID 1.3.101.112
    0x03, 0x21, 0x00, // BIT STRING (33 bytes, 0 unused bits)
];

#[derive(Debug)]
struct Ed25519VerifyAlg;

impl SignatureVerificationAlgorithm for Ed25519VerifyAlg {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let pk_arr: [u8; 32] = public_key.try_into().map_err(|_| InvalidSignature)?;
        let sig_arr: [u8; 64] = signature.try_into().map_err(|_| InvalidSignature)?;
        let vk = VerifyingKey::from_bytes(&pk_arr).map_err(|_| InvalidSignature)?;
        let sig = ed25519_dalek::Signature::from_bytes(&sig_arr);
        vk.verify_strict(message, &sig)
            .map_err(|_| InvalidSignature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ED25519
    }
}

#[cfg(not(feature = "tls-client"))]
static SUPPORTED_VERIFY_ALGS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[&Ed25519VerifyAlg],
    mapping: &[(SignatureScheme::ED25519, &[&Ed25519VerifyAlg])],
};

#[cfg(feature = "tls-client")]
mod client_verify {
    use p256::ecdsa::{
        DerSignature as P256DerSignature, VerifyingKey as P256VerifyingKey,
        signature::Verifier as _,
    };
    use p384::ecdsa::{DerSignature as P384DerSignature, VerifyingKey as P384VerifyingKey};
    use rsa::{
        RsaPublicKey, pkcs1::DecodeRsaPublicKey as _, pkcs1v15, pss, traits::PublicKeyParts as _,
    };
    use rustls::{SignatureScheme, crypto::WebPkiSupportedAlgorithms};
    use rustls_pki_types::{
        AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm, alg_id,
    };
    use sha2::{Sha256, Sha384, Sha512};

    use super::Ed25519VerifyAlg;

    const MIN_RSA_MODULUS_BYTES: usize = 2048 / 8;
    const MAX_RSA_MODULUS_BYTES: usize = 8192 / 8;

    fn parse_rsa_public_key(public_key: &[u8]) -> Result<RsaPublicKey, InvalidSignature> {
        let key = RsaPublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
        let size = key.size();
        if !(MIN_RSA_MODULUS_BYTES..=MAX_RSA_MODULUS_BYTES).contains(&size) {
            return Err(InvalidSignature);
        }
        Ok(key)
    }

    #[derive(Debug)]
    struct EcdsaP256Sha256VerifyAlg;

    impl SignatureVerificationAlgorithm for EcdsaP256Sha256VerifyAlg {
        fn verify_signature(
            &self,
            public_key: &[u8],
            message: &[u8],
            signature: &[u8],
        ) -> Result<(), InvalidSignature> {
            if !matches!(public_key.first(), Some(0x02..=0x04)) {
                return Err(InvalidSignature);
            }
            let vk = P256VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
            let sig = P256DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
            vk.verify(message, &sig).map_err(|_| InvalidSignature)
        }

        fn public_key_alg_id(&self) -> AlgorithmIdentifier {
            alg_id::ECDSA_P256
        }

        fn signature_alg_id(&self) -> AlgorithmIdentifier {
            alg_id::ECDSA_SHA256
        }
    }

    #[derive(Debug)]
    struct EcdsaP384Sha384VerifyAlg;

    impl SignatureVerificationAlgorithm for EcdsaP384Sha384VerifyAlg {
        fn verify_signature(
            &self,
            public_key: &[u8],
            message: &[u8],
            signature: &[u8],
        ) -> Result<(), InvalidSignature> {
            if !matches!(public_key.first(), Some(0x02..=0x04)) {
                return Err(InvalidSignature);
            }
            let vk = P384VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
            let sig = P384DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
            vk.verify(message, &sig).map_err(|_| InvalidSignature)
        }

        fn public_key_alg_id(&self) -> AlgorithmIdentifier {
            alg_id::ECDSA_P384
        }

        fn signature_alg_id(&self) -> AlgorithmIdentifier {
            alg_id::ECDSA_SHA384
        }
    }

    macro_rules! define_rsa_pkcs1_verify {
        ($name:ident, $digest:ty, $sig_alg_id:expr) => {
            #[derive(Debug)]
            struct $name;

            impl SignatureVerificationAlgorithm for $name {
                fn verify_signature(
                    &self,
                    public_key: &[u8],
                    message: &[u8],
                    signature: &[u8],
                ) -> Result<(), InvalidSignature> {
                    let key = parse_rsa_public_key(public_key)?;
                    let vk = pkcs1v15::VerifyingKey::<$digest>::new(key);
                    let sig =
                        pkcs1v15::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
                    vk.verify(message, &sig).map_err(|_| InvalidSignature)
                }

                fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                    alg_id::RSA_ENCRYPTION
                }

                fn signature_alg_id(&self) -> AlgorithmIdentifier {
                    $sig_alg_id
                }
            }
        };
    }

    macro_rules! define_rsa_pss_verify {
        ($name:ident, $digest:ty, $sig_alg_id:expr) => {
            #[derive(Debug)]
            struct $name;

            impl SignatureVerificationAlgorithm for $name {
                fn verify_signature(
                    &self,
                    public_key: &[u8],
                    message: &[u8],
                    signature: &[u8],
                ) -> Result<(), InvalidSignature> {
                    let key = parse_rsa_public_key(public_key)?;
                    let vk = pss::VerifyingKey::<$digest>::new(key);
                    let sig = pss::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
                    vk.verify(message, &sig).map_err(|_| InvalidSignature)
                }

                fn public_key_alg_id(&self) -> AlgorithmIdentifier {
                    alg_id::RSA_ENCRYPTION
                }

                fn signature_alg_id(&self) -> AlgorithmIdentifier {
                    $sig_alg_id
                }
            }
        };
    }

    define_rsa_pkcs1_verify!(RsaPkcs1Sha256VerifyAlg, Sha256, alg_id::RSA_PKCS1_SHA256);
    define_rsa_pkcs1_verify!(RsaPkcs1Sha384VerifyAlg, Sha384, alg_id::RSA_PKCS1_SHA384);
    define_rsa_pkcs1_verify!(RsaPkcs1Sha512VerifyAlg, Sha512, alg_id::RSA_PKCS1_SHA512);

    define_rsa_pss_verify!(RsaPssSha256VerifyAlg, Sha256, alg_id::RSA_PSS_SHA256);
    define_rsa_pss_verify!(RsaPssSha384VerifyAlg, Sha384, alg_id::RSA_PSS_SHA384);
    define_rsa_pss_verify!(RsaPssSha512VerifyAlg, Sha512, alg_id::RSA_PSS_SHA512);

    pub(super) static SUPPORTED_CLIENT_VERIFY_ALGS: WebPkiSupportedAlgorithms =
        WebPkiSupportedAlgorithms {
            all: &[
                &Ed25519VerifyAlg,
                &EcdsaP256Sha256VerifyAlg,
                &EcdsaP384Sha384VerifyAlg,
                &RsaPssSha256VerifyAlg,
                &RsaPssSha384VerifyAlg,
                &RsaPssSha512VerifyAlg,
                &RsaPkcs1Sha256VerifyAlg,
                &RsaPkcs1Sha384VerifyAlg,
                &RsaPkcs1Sha512VerifyAlg,
            ],
            mapping: &[
                (SignatureScheme::ED25519, &[&Ed25519VerifyAlg]),
                (
                    SignatureScheme::ECDSA_NISTP256_SHA256,
                    &[&EcdsaP256Sha256VerifyAlg],
                ),
                (
                    SignatureScheme::ECDSA_NISTP384_SHA384,
                    &[&EcdsaP384Sha384VerifyAlg],
                ),
                (SignatureScheme::RSA_PSS_SHA256, &[&RsaPssSha256VerifyAlg]),
                (SignatureScheme::RSA_PSS_SHA384, &[&RsaPssSha384VerifyAlg]),
                (SignatureScheme::RSA_PSS_SHA512, &[&RsaPssSha512VerifyAlg]),
                (
                    SignatureScheme::RSA_PKCS1_SHA256,
                    &[&RsaPkcs1Sha256VerifyAlg],
                ),
                (
                    SignatureScheme::RSA_PKCS1_SHA384,
                    &[&RsaPkcs1Sha384VerifyAlg],
                ),
                (
                    SignatureScheme::RSA_PKCS1_SHA512,
                    &[&RsaPkcs1Sha512VerifyAlg],
                ),
            ],
        };
}

#[cfg(feature = "tls-client")]
static SUPPORTED_VERIFY_ALGS: WebPkiSupportedAlgorithms =
    client_verify::SUPPORTED_CLIENT_VERIFY_ALGS;

struct Ed25519SigningKey {
    key: ed25519_dalek::SigningKey,
}

impl fmt::Debug for Ed25519SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519SigningKey").finish_non_exhaustive()
    }
}

impl SigningKey for Ed25519SigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        if offered.contains(&SignatureScheme::ED25519) {
            Some(Box::new(Ed25519Signer {
                key: self.key.clone(),
            }))
        } else {
            None
        }
    }

    fn public_key(&self) -> Option<SubjectPublicKeyInfoDer<'_>> {
        let mut der = Vec::with_capacity(ED25519_SPKI_PREFIX.len() + 32);
        der.extend_from_slice(ED25519_SPKI_PREFIX);
        der.extend_from_slice(self.key.verifying_key().as_bytes());
        Some(SubjectPublicKeyInfoDer::from(der))
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ED25519
    }
}

struct Ed25519Signer {
    key: ed25519_dalek::SigningKey,
}

impl fmt::Debug for Ed25519Signer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519Signer").finish_non_exhaustive()
    }
}

impl Signer for Ed25519Signer {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        Ok(self.key.sign(message).to_bytes().to_vec())
    }

    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ED25519
    }
}

#[derive(Debug)]
struct MetalKeyProvider;

impl KeyProvider for MetalKeyProvider {
    fn load_private_key(
        &self,
        key_der: PrivateKeyDer<'static>,
    ) -> Result<Arc<dyn SigningKey>, Error> {
        let PrivateKeyDer::Pkcs8(pkcs8) = key_der else {
            return Err(Error::General(
                "glommio-metal-drivers TLS expects PKCS#8 Ed25519 DER private key".into(),
            ));
        };
        let mut seed = parse_ed25519_pkcs8_seed(pkcs8.secret_pkcs8_der()).ok_or_else(|| {
            Error::General("invalid or unsupported PKCS#8 Ed25519 private key DER".into())
        })?;
        let key = ed25519_dalek::SigningKey::from_bytes(&seed);
        seed.zeroize();
        Ok(Arc::new(Ed25519SigningKey { key }))
    }
}

fn read_der_tlv(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, rest) = input.split_first()?;
    let (&len_b, rest) = rest.split_first()?;
    let (len, rest) = if (len_b & 0x80) == 0 {
        (len_b as usize, rest)
    } else {
        let n_octets = (len_b & 0x7F) as usize;
        if n_octets == 0 || n_octets > 4 || rest.len() < n_octets {
            return None;
        }
        let mut len = 0usize;
        for &b in &rest[..n_octets] {
            len = (len << 8) | (b as usize);
        }
        (len, &rest[n_octets..])
    };
    if rest.len() < len {
        return None;
    }
    Some((tag, &rest[..len], &rest[len..]))
}

fn parse_ed25519_pkcs8_seed(der: &[u8]) -> Option<[u8; 32]> {
    let (seq_tag, seq_val, trailing) = read_der_tlv(der)?;
    if seq_tag != 0x30 || !trailing.is_empty() {
        return None;
    }
    // version INTEGER (0 or 1)
    let (ver_tag, ver_val, rest) = read_der_tlv(seq_val)?;
    if ver_tag != 0x02 || ver_val.len() != 1 || (ver_val[0] != 0 && ver_val[0] != 1) {
        return None;
    }
    // algorithm AlgorithmIdentifier { OID 1.3.101.112 }
    let (alg_tag, alg_val, rest) = read_der_tlv(rest)?;
    if alg_tag != 0x30 {
        return None;
    }
    let (oid_tag, oid_val, alg_rest) = read_der_tlv(alg_val)?;
    if oid_tag != 0x06 || oid_val != OID_ED25519 || !alg_rest.is_empty() {
        return None;
    }
    // privateKey OCTET STRING wrapping CurvePrivateKey OCTET STRING (32 bytes)
    let (pk_tag, pk_val, _rest) = read_der_tlv(rest)?;
    if pk_tag != 0x04 {
        return None;
    }
    let (inner_tag, inner_val, inner_rest) = read_der_tlv(pk_val)?;
    if inner_tag != 0x04 || inner_val.len() != 32 || !inner_rest.is_empty() {
        return None;
    }
    let mut seed = [0u8; 32];
    seed.copy_from_slice(inner_val);
    Some(seed)
}

fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(content.len() + 6);
    out.push(tag);
    let len = content.len();
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xFF {
        out.push(0x81);
        out.push(len as u8);
    } else {
        out.push(0x82);
        out.push((len >> 8) as u8);
        out.push((len & 0xFF) as u8);
    }
    out.extend_from_slice(content);
    out
}

fn der_seq(items: &[&[u8]]) -> Vec<u8> {
    let total: usize = items.iter().map(|s| s.len()).sum();
    let mut body = Vec::with_capacity(total);
    for s in items {
        body.extend_from_slice(s);
    }
    der_tlv(0x30, &body)
}

fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(bytes.len() + 1);
    body.push(0); // 0 unused bits
    body.extend_from_slice(bytes);
    der_tlv(0x03, &body)
}

fn encode_ed25519_pkcs8_der(seed: &[u8; 32]) -> Vec<u8> {
    let version = der_tlv(0x02, &[0x00]);
    let oid = der_tlv(0x06, OID_ED25519);
    let alg_id = der_seq(&[&oid]);
    let inner_key = der_tlv(0x04, seed);
    let priv_key = der_tlv(0x04, &inner_key);
    der_seq(&[&version, &alg_id, &priv_key])
}

/// Generates a fresh, RFC 5280 / RFC 8410 self-signed X.509 v3 Ed25519 server
/// certificate and matching PKCS#8 private key DER using the bare-metal CSPRNG
/// (seeded via [`seed_metal_rng`]).
///
/// The certificate includes `BasicConstraints (CA:FALSE)`, `KeyUsage
/// (digitalSignature)`, `ExtKeyUsage (serverAuth)`, and `SubjectAltName`
/// entries for `common_name`, `"localhost"`, and every IPv4 address in
/// `san_ipv4s`. Valid from `2025-01-01T00:00:00Z` to `2035-12-31T23:59:59Z`.
pub fn generate_self_signed_ed25519(
    common_name: &str,
    san_ipv4s: &[[u8; 4]],
) -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
    let mut seed = [0u8; 32];
    fill_metal_random(&mut seed);
    let signing_key = ed25519_dalek::SigningKey::from_bytes(&seed);
    let pkcs8_der = encode_ed25519_pkcs8_der(&seed);
    seed.zeroize();

    let mut serial = [0u8; 8];
    fill_metal_random(&mut serial);
    // Ensure positive non-zero DER INTEGER without extra leading 0x00 byte.
    serial[0] = (serial[0] & 0x7F) | 0x01;

    let version_v3 = der_tlv(0xA0, &der_tlv(0x02, &[0x02]));
    let serial_der = der_tlv(0x02, &serial);
    let ed_oid = der_tlv(0x06, OID_ED25519);
    let alg_ed25519 = der_seq(&[&ed_oid]);

    // CN = common_name (OID 2.5.4.3)
    let cn_oid = der_tlv(0x06, &[0x55, 0x04, 0x03]);
    let cn_val = der_tlv(0x0C, common_name.as_bytes());
    let cn_attr = der_seq(&[&cn_oid, &cn_val]);
    let cn_rdn = der_tlv(0x31, &cn_attr);
    let name_der = der_seq(&[&cn_rdn]);

    // Validity: 2025-01-01 00:00:00Z .. 2035-12-31 23:59:59Z (UTCTime)
    let not_before = der_tlv(0x17, b"250101000000Z");
    let not_after = der_tlv(0x17, b"351231235959Z");
    let validity_der = der_seq(&[&not_before, &not_after]);

    // SubjectPublicKeyInfo
    let pub_bits = der_bit_string(signing_key.verifying_key().as_bytes());
    let spki_der = der_seq(&[&alg_ed25519, &pub_bits]);

    // Extension 1: BasicConstraints (2.5.29.19), critical, CA=false
    let ext_bc = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x13]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_seq(&[])),
    ]);

    // Extension 2: KeyUsage (2.5.29.15), critical, digitalSignature (bit 0)
    let ext_ku = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x0F]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_tlv(0x03, &[0x07, 0x80])),
    ]);

    // Extension 3: ExtendedKeyUsage (2.5.29.37), serverAuth (1.3.6.1.5.5.7.3.1)
    let eku_server_auth = der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]);
    let ext_eku = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x25]),
        &der_tlv(0x04, &der_seq(&[&eku_server_auth])),
    ]);

    // Extension 4: SubjectAltName (2.5.29.17)
    let mut san_entries = Vec::new();
    san_entries.extend_from_slice(&der_tlv(0x82, common_name.as_bytes()));
    if common_name != "localhost" {
        san_entries.extend_from_slice(&der_tlv(0x82, b"localhost"));
    }
    for ip in san_ipv4s {
        san_entries.extend_from_slice(&der_tlv(0x87, ip));
    }
    let ext_san = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x11]),
        &der_tlv(0x04, &der_tlv(0x30, &san_entries)),
    ]);

    let exts_seq = der_seq(&[&ext_bc, &ext_ku, &ext_eku, &ext_san]);
    let exts_tagged = der_tlv(0xA3, &exts_seq);

    let tbs_der = der_seq(&[
        &version_v3,
        &serial_der,
        &alg_ed25519,
        &name_der,
        &validity_der,
        &name_der,
        &spki_der,
        &exts_tagged,
    ]);

    let sig = signing_key.sign(&tbs_der).to_bytes();
    let sig_bits = der_bit_string(&sig);
    let cert_der = der_seq(&[&tbs_der, &alg_ed25519, &sig_bits]);

    (
        CertificateDer::from(cert_der),
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(pkcs8_der)),
    )
}

fn der_cn_name(common_name: &str) -> Vec<u8> {
    let cn_oid = der_tlv(0x06, &[0x55, 0x04, 0x03]);
    let cn_val = der_tlv(0x0C, common_name.as_bytes());
    let cn_attr = der_seq(&[&cn_oid, &cn_val]);
    let cn_rdn = der_tlv(0x31, &cn_attr);
    der_seq(&[&cn_rdn])
}

/// Generates a fresh, RFC 5280 / RFC 8410 Ed25519 root CA certificate
/// (`BasicConstraints CA:TRUE`, `KeyUsage keyCertSign | cRLSign`) and matching
/// PKCS#8 private key DER using the bare-metal CSPRNG.
pub fn generate_ed25519_ca(
    common_name: &str,
) -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
    let mut seed = [0u8; 32];
    fill_metal_random(&mut seed);
    let signing_key = ed25519_dalek::SigningKey::from_bytes(&seed);
    let pkcs8_der = encode_ed25519_pkcs8_der(&seed);
    seed.zeroize();

    let mut serial = [0u8; 8];
    fill_metal_random(&mut serial);
    serial[0] = (serial[0] & 0x7F) | 0x01;

    let version_v3 = der_tlv(0xA0, &der_tlv(0x02, &[0x02]));
    let serial_der = der_tlv(0x02, &serial);
    let ed_oid = der_tlv(0x06, OID_ED25519);
    let alg_ed25519 = der_seq(&[&ed_oid]);
    let name_der = der_cn_name(common_name);

    let not_before = der_tlv(0x17, b"250101000000Z");
    let not_after = der_tlv(0x17, b"351231235959Z");
    let validity_der = der_seq(&[&not_before, &not_after]);

    let pub_bits = der_bit_string(signing_key.verifying_key().as_bytes());
    let spki_der = der_seq(&[&alg_ed25519, &pub_bits]);

    // BasicConstraints (2.5.29.19), critical, CA=TRUE
    let ca_true = der_tlv(0x01, &[0xFF]);
    let ext_bc = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x13]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_seq(&[&ca_true])),
    ]);

    // KeyUsage (2.5.29.15), critical, keyCertSign (bit 5) + cRLSign (bit 6) -> 0x06, 1 unused bit
    let ext_ku = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x0F]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_tlv(0x03, &[0x01, 0x06])),
    ]);

    let exts_seq = der_seq(&[&ext_bc, &ext_ku]);
    let exts_tagged = der_tlv(0xA3, &exts_seq);

    let tbs_der = der_seq(&[
        &version_v3,
        &serial_der,
        &alg_ed25519,
        &name_der,
        &validity_der,
        &name_der,
        &spki_der,
        &exts_tagged,
    ]);

    let sig = signing_key.sign(&tbs_der).to_bytes();
    let sig_bits = der_bit_string(&sig);
    let cert_der = der_seq(&[&tbs_der, &alg_ed25519, &sig_bits]);

    (
        CertificateDer::from(cert_der),
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(pkcs8_der)),
    )
}

/// Issues a CA-signed X.509 v3 Ed25519 leaf certificate suitable for mutual TLS
/// (`serverAuth` + `clientAuth`, DNS + IPv4 + IPv6 `SubjectAltName`s) and a
/// freshly generated PKCS#8 private key DER.
pub fn issue_ed25519_leaf_cert(
    ca_common_name: &str,
    ca_key: &PrivateKeyDer<'_>,
    leaf_common_name: &str,
    san_ipv4s: &[[u8; 4]],
    san_ipv6s: &[[u8; 16]],
) -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>), Error> {
    let PrivateKeyDer::Pkcs8(ca_pkcs8) = ca_key else {
        return Err(Error::General(
            "CA private key must be PKCS#8 Ed25519 DER".into(),
        ));
    };
    let mut ca_seed = parse_ed25519_pkcs8_seed(ca_pkcs8.secret_pkcs8_der())
        .ok_or_else(|| Error::General("invalid CA PKCS#8 Ed25519 private key DER".into()))?;
    let issuer_key = ed25519_dalek::SigningKey::from_bytes(&ca_seed);
    ca_seed.zeroize();

    let mut leaf_seed = [0u8; 32];
    fill_metal_random(&mut leaf_seed);
    let leaf_key = ed25519_dalek::SigningKey::from_bytes(&leaf_seed);
    let leaf_pkcs8_der = encode_ed25519_pkcs8_der(&leaf_seed);
    leaf_seed.zeroize();

    let mut serial = [0u8; 8];
    fill_metal_random(&mut serial);
    serial[0] = (serial[0] & 0x7F) | 0x01;

    let version_v3 = der_tlv(0xA0, &der_tlv(0x02, &[0x02]));
    let serial_der = der_tlv(0x02, &serial);
    let ed_oid = der_tlv(0x06, OID_ED25519);
    let alg_ed25519 = der_seq(&[&ed_oid]);
    let issuer_name_der = der_cn_name(ca_common_name);
    let subject_name_der = der_cn_name(leaf_common_name);

    let not_before = der_tlv(0x17, b"250101000000Z");
    let not_after = der_tlv(0x17, b"351231235959Z");
    let validity_der = der_seq(&[&not_before, &not_after]);

    let pub_bits = der_bit_string(leaf_key.verifying_key().as_bytes());
    let spki_der = der_seq(&[&alg_ed25519, &pub_bits]);

    // BasicConstraints (CA=FALSE)
    let ext_bc = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x13]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_seq(&[])),
    ]);

    // KeyUsage: digitalSignature (bit 0)
    let ext_ku = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x0F]),
        &der_tlv(0x01, &[0xFF]),
        &der_tlv(0x04, &der_tlv(0x03, &[0x07, 0x80])),
    ]);

    // ExtendedKeyUsage: serverAuth (1.3.6.1.5.5.7.3.1) + clientAuth (1.3.6.1.5.5.7.3.2)
    let eku_server_auth = der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]);
    let eku_client_auth = der_tlv(0x06, &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02]);
    let ext_eku = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x25]),
        &der_tlv(0x04, &der_seq(&[&eku_server_auth, &eku_client_auth])),
    ]);

    // SubjectAltName: DNS common_name + optional localhost + IPv4 + IPv6 literals
    let mut san_entries = Vec::new();
    san_entries.extend_from_slice(&der_tlv(0x82, leaf_common_name.as_bytes()));
    if leaf_common_name != "localhost" {
        san_entries.extend_from_slice(&der_tlv(0x82, b"localhost"));
    }
    for ip in san_ipv4s {
        san_entries.extend_from_slice(&der_tlv(0x87, ip));
    }
    for ip6 in san_ipv6s {
        san_entries.extend_from_slice(&der_tlv(0x87, ip6));
    }
    let ext_san = der_seq(&[
        &der_tlv(0x06, &[0x55, 0x1D, 0x11]),
        &der_tlv(0x04, &der_tlv(0x30, &san_entries)),
    ]);

    let exts_seq = der_seq(&[&ext_bc, &ext_ku, &ext_eku, &ext_san]);
    let exts_tagged = der_tlv(0xA3, &exts_seq);

    let tbs_der = der_seq(&[
        &version_v3,
        &serial_der,
        &alg_ed25519,
        &issuer_name_der,
        &validity_der,
        &subject_name_der,
        &spki_der,
        &exts_tagged,
    ]);

    let sig = issuer_key.sign(&tbs_der).to_bytes();
    let sig_bits = der_bit_string(&sig);
    let cert_der = der_seq(&[&tbs_der, &alg_ed25519, &sig_bits]);

    Ok((
        CertificateDer::from(cert_der),
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_pkcs8_der)),
    ))
}

/// Parses one or more X.509 certificates from either PEM (`-----BEGIN ...`) or
/// raw DER bytes in `#![no_std]` + `alloc`.
pub fn parse_pem_or_der_certs(raw: &[u8]) -> Result<Vec<CertificateDer<'static>>, Error> {
    if raw.is_empty() {
        return Err(Error::General("empty certificate input".into()));
    }
    if raw.windows(11).any(|w| w == b"-----BEGIN ") {
        let mut out = Vec::new();
        for item in CertificateDer::pem_slice_iter(raw) {
            let cert = item.map_err(|_| Error::General("invalid certificate PEM".into()))?;
            out.push(cert);
        }
        if out.is_empty() {
            return Err(Error::General("PEM contained zero certificates".into()));
        }
        Ok(out)
    } else {
        Ok(vec![CertificateDer::from(raw.to_vec())])
    }
}

/// Parses a private key from either PEM (`-----BEGIN ...`) or raw PKCS#8 DER
/// bytes in `#![no_std]` + `alloc`.
pub fn parse_pem_or_der_private_key(raw: &[u8]) -> Result<PrivateKeyDer<'static>, Error> {
    if raw.is_empty() {
        return Err(Error::General("empty private key input".into()));
    }
    if raw.windows(11).any(|w| w == b"-----BEGIN ") {
        PrivateKeyDer::from_pem_slice(raw)
            .map_err(|_| Error::General("invalid private key PEM".into()))
    } else {
        Ok(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(raw.to_vec())))
    }
}

// ---------------------------------------------------------------------------
// CryptoProvider, TimeProvider, ServerConfig builder, and MetalTlsSession
// ---------------------------------------------------------------------------

/// Constructs the pure-Rust `#![no_std]` TLS 1.3 [`CryptoProvider`] backed by
/// runtime-detected hardware crypto (`AES-NI`/`PCLMULQDQ`/`AVX2`/`SHA-NI` on
/// `x86_64`, ARMv8 `AES`/`PMULL`/`SHA2` on `aarch64`), `X25519`, `Ed25519`,
/// and the lock-free bare-metal CSPRNG.
///
/// Automatically prioritizes `TLS13_AES_128_GCM_SHA256` when hardware AES +
/// carry-less multiply is present, or `TLS13_CHACHA20_POLY1305_SHA256` on CPUs
/// without hardware AES.
pub fn metal_crypto_provider() -> CryptoProvider {
    let cipher_suites = if HwAes128Gcm::is_hardware_supported() {
        vec![TLS13_AES_128_GCM_SHA256, TLS13_CHACHA20_POLY1305_SHA256]
    } else {
        vec![TLS13_CHACHA20_POLY1305_SHA256, TLS13_AES_128_GCM_SHA256]
    };
    CryptoProvider {
        cipher_suites,
        kx_groups: vec![&X25519Group],
        signature_verification_algorithms: SUPPORTED_VERIFY_ALGS,
        secure_random: &MetalSecureRandom,
        key_provider: &MetalKeyProvider,
    }
}

/// Bare-metal [`TimeProvider`] returning Unix wall seconds from a caller
/// callback (for example `base_epoch_secs + now().as_secs()`).
pub struct MetalTimeProvider {
    now_unix_secs: fn() -> u64,
}

impl fmt::Debug for MetalTimeProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTimeProvider").finish_non_exhaustive()
    }
}

impl MetalTimeProvider {
    /// Creates a [`MetalTimeProvider`] backed by `now_unix_secs`.
    #[inline]
    pub const fn new(now_unix_secs: fn() -> u64) -> Self {
        Self { now_unix_secs }
    }
}

impl TimeProvider for MetalTimeProvider {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(Duration::from_secs((self
            .now_unix_secs)(
        ))))
    }
}

/// Builds a `#![no_std]` TLS 1.3 [`ServerConfig`] using [`metal_crypto_provider`],
/// `time_provider`, certificate chain `cert_chain`, and PKCS#8 Ed25519 `private_key`.
pub fn build_tls13_server_config(
    cert_chain: Vec<CertificateDer<'static>>,
    private_key: PrivateKeyDer<'static>,
    time_provider: Arc<dyn TimeProvider>,
) -> Result<Arc<ServerConfig>, Error> {
    let mut cfg =
        ServerConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
            .with_protocol_versions(&[&TLS13])?
            .with_no_client_auth()
            .with_single_cert(cert_chain, private_key)?;
    // Pure single-server unikernel; disable stateful session tickets to avoid
    // requiring a separate ticket key rotation store on stateless nodes.
    cfg.send_tls13_tickets = 0;
    // Honor the server's hardware-capability cipher preference (AES-128-GCM
    // first on AES-NI/ARMv8-AES CPUs, ChaCha20-Poly1305 first otherwise).
    cfg.ignore_client_order = true;
    Ok(Arc::new(cfg))
}

/// Builds a `#![no_std]` TLS 1.3 [`ClientConfig`] verifying server certificates
/// against `roots` using [`metal_crypto_provider`] and `time_provider`.
pub fn build_tls13_client_config_with_roots(
    roots: RootCertStore,
    time_provider: Arc<dyn TimeProvider>,
) -> Result<Arc<ClientConfig>, Error> {
    let cfg = ClientConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
        .with_protocol_versions(&[&TLS13])?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

/// Builds a `#![no_std]` TLS 1.3 **mutual-TLS (mTLS)** [`ServerConfig`]
/// enforcing client certificate chain verification against `roots` via
/// [`WebPkiClientVerifier`], using [`metal_crypto_provider`] and `time_provider`.
pub fn build_tls13_mtls_server_config(
    roots: RootCertStore,
    cert_chain: Vec<CertificateDer<'static>>,
    private_key: PrivateKeyDer<'static>,
    alpn_protocols: Vec<Vec<u8>>,
    time_provider: Arc<dyn TimeProvider>,
) -> Result<Arc<ServerConfig>, Error> {
    let provider = Arc::new(metal_crypto_provider());
    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
            .build()
            .map_err(|_| Error::General("failed to build WebPkiClientVerifier".into()))?;
    let mut cfg = ServerConfig::builder_with_details(provider, time_provider)
        .with_protocol_versions(&[&TLS13])?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(cert_chain, private_key)?;
    cfg.send_tls13_tickets = 0;
    cfg.max_early_data_size = 0;
    cfg.ignore_client_order = true;
    cfg.alpn_protocols = alpn_protocols;
    Ok(Arc::new(cfg))
}

/// Builds a `#![no_std]` TLS 1.3 **mutual-TLS (mTLS)** [`ClientConfig`]
/// verifying server certificates against `roots` and presenting `(cert_chain,
/// private_key)` as this node's client identity.
pub fn build_tls13_mtls_client_config(
    roots: RootCertStore,
    cert_chain: Vec<CertificateDer<'static>>,
    private_key: PrivateKeyDer<'static>,
    alpn_protocols: Vec<Vec<u8>>,
    time_provider: Arc<dyn TimeProvider>,
) -> Result<Arc<ClientConfig>, Error> {
    let mut cfg =
        ClientConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
            .with_protocol_versions(&[&TLS13])?
            .with_root_certificates(roots)
            .with_client_auth_cert(cert_chain, private_key)?;
    cfg.alpn_protocols = alpn_protocols;
    Ok(Arc::new(cfg))
}

/// Reusable bare-metal TLS 1.3 mutual-TLS (`mTLS`) configuration bundle pairing
/// a client-cert-enforcing [`ServerConfig`], a client-auth [`ClientConfig`],
/// and the verified outbound [`ServerName`].
#[derive(Clone)]
pub struct MetalTlsConfig {
    /// Server-side [`ServerConfig`] authenticating inbound peers.
    pub server_config: Arc<ServerConfig>,
    /// Client-side [`ClientConfig`] authenticating outbound peers and presenting client auth.
    pub client_config: Arc<ClientConfig>,
    /// Verified server DNS or IP [`ServerName`] for outbound TLS handshakes.
    pub server_name: ServerName<'static>,
    /// `true` when mutual TLS client certificate verification is enforced.
    pub mutual_tls: bool,
}

impl fmt::Debug for MetalTlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTlsConfig")
            .field("server_name", &self.server_name)
            .field("mutual_tls", &self.mutual_tls)
            .finish()
    }
}

impl MetalTlsConfig {
    /// Builds a strict TLS 1.3 mutual-TLS [`MetalTlsConfig`] from PEM or DER CA,
    /// node certificate chain, and PKCS#8 private key bytes.
    pub fn from_pem_or_der_mtls(
        ca_bytes: &[u8],
        cert_bytes: &[u8],
        key_bytes: &[u8],
        server_name: &str,
        alpn_protocols: Vec<Vec<u8>>,
        time_provider: Arc<dyn TimeProvider>,
    ) -> Result<Self, Error> {
        let ca_certs = parse_pem_or_der_certs(ca_bytes)?;
        let cert_chain = parse_pem_or_der_certs(cert_bytes)?;
        let private_key = parse_pem_or_der_private_key(key_bytes)?;
        let sni = ServerName::try_from(alloc::string::String::from(server_name))
            .map_err(|_| Error::General("invalid TLS server_name".into()))?;

        let mut server_roots = RootCertStore::empty();
        let mut client_roots = RootCertStore::empty();
        for cert in ca_certs {
            server_roots
                .add(cert.clone())
                .map_err(|_| Error::General("failed to add CA cert to server root store".into()))?;
            client_roots
                .add(cert)
                .map_err(|_| Error::General("failed to add CA cert to client root store".into()))?;
        }

        let server_config = build_tls13_mtls_server_config(
            server_roots,
            cert_chain.clone(),
            private_key.clone_key(),
            alpn_protocols.clone(),
            Arc::clone(&time_provider),
        )?;
        let client_config = build_tls13_mtls_client_config(
            client_roots,
            cert_chain,
            private_key,
            alpn_protocols,
            time_provider,
        )?;
        Ok(Self {
            server_config,
            client_config,
            server_name: sni,
            mutual_tls: true,
        })
    }
}

/// Builds a `#![no_std]` TLS 1.3 [`ClientConfig`] verifying public HTTPS server
/// certificates (including AWS S3 and OIDC endpoints) against Mozilla's
/// compiled-in WebPKI roots ([`webpki_roots::TLS_SERVER_ROOTS`]) with pure-Rust
/// RSA (2048..=8192-bit PKCS#1/PSS), ECDSA (P-256/P-384), and Ed25519
/// verification.
#[cfg(feature = "tls-client")]
pub fn build_tls13_client_config_webpki(
    time_provider: Arc<dyn TimeProvider>,
) -> Result<Arc<ClientConfig>, Error> {
    let roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    build_tls13_client_config_with_roots(roots, time_provider)
}

/// Progress flags returned by [`MetalTlsSession::poll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TlsPollStatus {
    /// `true` once the TLS 1.3 handshake has completed and application data can flow.
    pub handshake_complete: bool,
    /// `true` if the remote peer sent a `close_notify` alert.
    pub peer_closed: bool,
    /// `true` if both ends have cleanly closed the TLS session.
    pub closed: bool,
    /// `true` if encrypted ciphertext is waiting in [`MetalTlsSession::pending_ciphertext`].
    pub has_tls_tx: bool,
}

/// Non-blocking, byte-oriented TLS 1.3 server session wrapping
/// [`UnbufferedServerConnection`] for direct use over `smoltcp` TCP sockets.
pub struct MetalTlsSession {
    conn: UnbufferedServerConnection,
    tls_rx: Vec<u8>,
    tls_tx: Vec<u8>,
    tls_tx_off: usize,
    plain_tx: Vec<u8>,
    plain_tx_off: usize,
    handshake_complete: bool,
    peer_closed: bool,
    closed: bool,
    close_notify_requested: bool,
    close_notify_sent: bool,
}

impl fmt::Debug for MetalTlsSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTlsSession")
            .field("handshake_complete", &self.handshake_complete)
            .field("peer_closed", &self.peer_closed)
            .field("closed", &self.closed)
            .field("tls_rx_len", &self.tls_rx.len())
            .field(
                "tls_tx_pending",
                &self.tls_tx.len().saturating_sub(self.tls_tx_off),
            )
            .field(
                "plain_tx_pending",
                &self.plain_tx.len().saturating_sub(self.plain_tx_off),
            )
            .finish()
    }
}

impl MetalTlsSession {
    /// Starts a new server-side TLS 1.3 session from `config`.
    pub fn new(config: Arc<ServerConfig>) -> Result<Self, Error> {
        let conn = UnbufferedServerConnection::new(config)?;
        Ok(Self {
            conn,
            tls_rx: Vec::with_capacity(4096),
            tls_tx: Vec::with_capacity(4096),
            tls_tx_off: 0,
            plain_tx: Vec::new(),
            plain_tx_off: 0,
            handshake_complete: false,
            peer_closed: false,
            closed: false,
            close_notify_requested: false,
            close_notify_sent: false,
        })
    }

    /// Returns `true` if the TLS 1.3 handshake has completed.
    #[inline]
    pub const fn is_handshake_complete(&self) -> bool {
        self.handshake_complete
    }

    /// Returns remaining inbound ciphertext capacity before backpressuring the TCP socket.
    #[inline]
    pub fn rx_capacity_remaining(&self) -> usize {
        MAX_TLS_RX_BYTES.saturating_sub(self.tls_rx.len())
    }

    /// Appends encrypted bytes read from the underlying TCP socket.
    pub fn feed_ciphertext(&mut self, bytes: &[u8]) {
        let cap = self.rx_capacity_remaining();
        let n = bytes.len().min(cap);
        if n > 0 {
            self.tls_rx.extend_from_slice(&bytes[..n]);
        }
    }

    /// Queues plaintext application bytes to be encrypted into TLS 1.3 records.
    pub fn queue_plaintext(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.plain_tx.extend_from_slice(bytes);
        }
    }

    /// Queues all bytes from `buf` for encryption, swapping buffer ownership in
    /// O(1) (zero copy, zero reallocation) when `self`'s internal plaintext
    /// queue is currently empty.
    pub fn queue_plaintext_buf(&mut self, buf: &mut Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        if self.plain_tx_off >= self.plain_tx.len() {
            self.plain_tx.clear();
            self.plain_tx_off = 0;
            core::mem::swap(&mut self.plain_tx, buf);
        } else {
            self.plain_tx.extend_from_slice(buf);
            buf.clear();
        }
    }

    /// Requests a TLS `close_notify` alert once all queued plaintext has been encrypted.
    pub fn queue_close_notify(&mut self) {
        self.close_notify_requested = true;
    }

    /// Returns encrypted bytes ready to transmit onto the underlying TCP socket.
    #[inline]
    pub fn pending_ciphertext(&self) -> &[u8] {
        &self.tls_tx[self.tls_tx_off..]
    }

    /// Advances the outbound ciphertext cursor by `n` bytes after a TCP write.
    pub fn consume_ciphertext(&mut self, n: usize) {
        self.tls_tx_off = self.tls_tx_off.saturating_add(n).min(self.tls_tx.len());
        if self.tls_tx_off >= self.tls_tx.len() {
            self.tls_tx.clear();
            self.tls_tx_off = 0;
        }
    }

    /// Returns the number of queued plaintext bytes not yet encrypted.
    #[inline]
    pub fn pending_plaintext_len(&self) -> usize {
        self.plain_tx.len().saturating_sub(self.plain_tx_off)
    }

    /// Returns `true` if no plaintext or ciphertext remains queued for transmission.
    #[inline]
    pub fn tx_flushed(&self) -> bool {
        self.plain_tx_off >= self.plain_tx.len() && self.tls_tx_off >= self.tls_tx.len()
    }

    /// Advances the TLS 1.3 state machine, appending any newly decrypted
    /// application data into `plain_rx_out` and staging outbound handshake or
    /// application ciphertext into [`Self::pending_ciphertext`].
    pub fn poll(&mut self, plain_rx_out: &mut Vec<u8>) -> Result<TlsPollStatus, Error> {
        for _ in 0..MAX_POLL_STEPS {
            let status = self.conn.process_tls_records(&mut self.tls_rx);
            let mut total_discard = status.discard;
            let state = match status.state {
                Ok(s) => s,
                Err(e) => {
                    if total_discard > 0 {
                        let d = total_discard.min(self.tls_rx.len());
                        self.tls_rx.drain(..d);
                    }
                    return Err(e);
                }
            };

            let mut keep_going = false;

            match state {
                ConnectionState::ReadTraffic(mut rt) => {
                    self.handshake_complete = true;
                    while let Some(rec) = rt.next_record() {
                        match rec {
                            Ok(app) => {
                                total_discard = total_discard.saturating_add(app.discard);
                                plain_rx_out.extend_from_slice(app.payload);
                            }
                            Err(e) => {
                                if total_discard > 0 {
                                    let d = total_discard.min(self.tls_rx.len());
                                    self.tls_rx.drain(..d);
                                }
                                return Err(e);
                            }
                        }
                    }
                    keep_going = true;
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let base = self.tls_tx.len();
                    self.tls_tx.resize(base + 2048, 0);
                    match enc.encode(&mut self.tls_tx[base..]) {
                        Ok(n) => self.tls_tx.truncate(base + n),
                        Err(EncodeError::InsufficientSize(InsufficientSizeError {
                            required_size,
                        })) => {
                            self.tls_tx.resize(base + required_size, 0);
                            if let Ok(n) = enc.encode(&mut self.tls_tx[base..]) {
                                self.tls_tx.truncate(base + n);
                            } else {
                                self.tls_tx.truncate(base);
                            }
                        }
                        Err(EncodeError::AlreadyEncoded) => self.tls_tx.truncate(base),
                    }
                    keep_going = true;
                }
                ConnectionState::TransmitTlsData(tx) => {
                    tx.done();
                    keep_going = true;
                }
                ConnectionState::BlockedHandshake => {}
                ConnectionState::WriteTraffic(mut wt) => {
                    self.handshake_complete = true;
                    while self.plain_tx_off < self.plain_tx.len()
                        && self.tls_tx.len().saturating_sub(self.tls_tx_off) < MAX_TLS_TX_BYTES
                    {
                        let remaining = &self.plain_tx[self.plain_tx_off..];
                        let chunk_len = remaining.len().min(MAX_TLS_RECORD_PLAINTEXT);
                        let chunk = &remaining[..chunk_len];
                        // TLS 1.3 ciphertext record = 5B header + payload + 1B type + 16B tag.
                        let base = self.tls_tx.len();
                        let initial = chunk_len + 22;
                        self.tls_tx.resize(base + initial, 0);
                        match wt.encrypt(chunk, &mut self.tls_tx[base..]) {
                            Ok(n) => {
                                self.tls_tx.truncate(base + n);
                                self.plain_tx_off += chunk_len;
                            }
                            Err(EncryptError::InsufficientSize(InsufficientSizeError {
                                required_size,
                            })) => {
                                self.tls_tx.resize(base + required_size, 0);
                                match wt.encrypt(chunk, &mut self.tls_tx[base..]) {
                                    Ok(n) => {
                                        self.tls_tx.truncate(base + n);
                                        self.plain_tx_off += chunk_len;
                                    }
                                    Err(_) => {
                                        self.tls_tx.truncate(base);
                                        return Err(Error::EncryptError);
                                    }
                                }
                            }
                            Err(EncryptError::EncryptExhausted) => {
                                self.tls_tx.truncate(base);
                                return Err(Error::EncryptError);
                            }
                        }
                    }
                    if self.plain_tx_off >= self.plain_tx.len() && !self.plain_tx.is_empty() {
                        self.plain_tx.clear();
                        self.plain_tx_off = 0;
                    }
                    if self.close_notify_requested
                        && !self.close_notify_sent
                        && self.plain_tx_off >= self.plain_tx.len()
                    {
                        let base = self.tls_tx.len();
                        self.tls_tx.resize(base + 64, 0);
                        match wt.queue_close_notify(&mut self.tls_tx[base..]) {
                            Ok(n) => {
                                self.tls_tx.truncate(base + n);
                                self.close_notify_sent = true;
                            }
                            Err(EncryptError::InsufficientSize(InsufficientSizeError {
                                required_size,
                            })) => {
                                self.tls_tx.resize(base + required_size, 0);
                                if let Ok(n) = wt.queue_close_notify(&mut self.tls_tx[base..]) {
                                    self.tls_tx.truncate(base + n);
                                    self.close_notify_sent = true;
                                } else {
                                    self.tls_tx.truncate(base);
                                }
                            }
                            Err(EncryptError::EncryptExhausted) => {
                                self.tls_tx.truncate(base);
                            }
                        }
                    }
                }
                ConnectionState::PeerClosed => {
                    self.peer_closed = true;
                    keep_going = true;
                }
                ConnectionState::Closed => {
                    self.peer_closed = true;
                    self.closed = true;
                }
                _ => {}
            }

            if total_discard > 0 {
                let d = total_discard.min(self.tls_rx.len());
                self.tls_rx.drain(..d);
                if !self.tls_rx.is_empty() {
                    keep_going = true;
                }
            }

            if !keep_going {
                break;
            }
        }

        Ok(TlsPollStatus {
            handshake_complete: self.handshake_complete,
            peer_closed: self.peer_closed,
            closed: self.closed,
            has_tls_tx: !self.pending_ciphertext().is_empty(),
        })
    }
}

/// Non-blocking, byte-oriented TLS 1.3 client session wrapping
/// [`UnbufferedClientConnection`] for outbound HTTPS connections over `smoltcp`
/// TCP sockets.
pub struct MetalTlsClientSession {
    conn: UnbufferedClientConnection,
    tls_rx: Vec<u8>,
    tls_tx: Vec<u8>,
    tls_tx_off: usize,
    plain_tx: Vec<u8>,
    plain_tx_off: usize,
    handshake_complete: bool,
    peer_closed: bool,
    closed: bool,
    close_notify_requested: bool,
    close_notify_sent: bool,
}

impl fmt::Debug for MetalTlsClientSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTlsClientSession")
            .field("handshake_complete", &self.handshake_complete)
            .field("peer_closed", &self.peer_closed)
            .field("closed", &self.closed)
            .field("tls_rx_len", &self.tls_rx.len())
            .field(
                "tls_tx_pending",
                &self.tls_tx.len().saturating_sub(self.tls_tx_off),
            )
            .field(
                "plain_tx_pending",
                &self.plain_tx.len().saturating_sub(self.plain_tx_off),
            )
            .finish()
    }
}

impl MetalTlsClientSession {
    /// Starts a new client-side TLS 1.3 session targeting `server_name`.
    pub fn new(config: Arc<ClientConfig>, server_name: ServerName<'static>) -> Result<Self, Error> {
        let conn = UnbufferedClientConnection::new(config, server_name)?;
        Ok(Self {
            conn,
            tls_rx: Vec::with_capacity(4096),
            tls_tx: Vec::with_capacity(4096),
            tls_tx_off: 0,
            plain_tx: Vec::new(),
            plain_tx_off: 0,
            handshake_complete: false,
            peer_closed: false,
            closed: false,
            close_notify_requested: false,
            close_notify_sent: false,
        })
    }

    /// Returns `true` if the TLS 1.3 handshake has completed.
    #[inline]
    pub const fn is_handshake_complete(&self) -> bool {
        self.handshake_complete
    }

    /// Returns remaining inbound ciphertext capacity before backpressuring the TCP socket.
    #[inline]
    pub fn rx_capacity_remaining(&self) -> usize {
        MAX_TLS_RX_BYTES.saturating_sub(self.tls_rx.len())
    }

    /// Appends encrypted bytes read from the underlying TCP socket.
    pub fn feed_ciphertext(&mut self, bytes: &[u8]) {
        let cap = self.rx_capacity_remaining();
        let n = bytes.len().min(cap);
        if n > 0 {
            self.tls_rx.extend_from_slice(&bytes[..n]);
        }
    }

    /// Queues plaintext application bytes to be encrypted into TLS 1.3 records.
    pub fn queue_plaintext(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.plain_tx.extend_from_slice(bytes);
        }
    }

    /// Requests a TLS `close_notify` alert once all queued plaintext has been encrypted.
    pub fn queue_close_notify(&mut self) {
        self.close_notify_requested = true;
    }

    /// Returns encrypted bytes ready to transmit onto the underlying TCP socket.
    #[inline]
    pub fn pending_ciphertext(&self) -> &[u8] {
        &self.tls_tx[self.tls_tx_off..]
    }

    /// Advances the outbound ciphertext cursor by `n` bytes after a TCP write.
    pub fn consume_ciphertext(&mut self, n: usize) {
        self.tls_tx_off = self.tls_tx_off.saturating_add(n).min(self.tls_tx.len());
        if self.tls_tx_off >= self.tls_tx.len() {
            self.tls_tx.clear();
            self.tls_tx_off = 0;
        }
    }

    /// Returns the number of queued plaintext bytes not yet encrypted.
    #[inline]
    pub fn pending_plaintext_len(&self) -> usize {
        self.plain_tx.len().saturating_sub(self.plain_tx_off)
    }

    /// Returns `true` if no plaintext or ciphertext remains queued for transmission.
    #[inline]
    pub fn tx_flushed(&self) -> bool {
        self.plain_tx_off >= self.plain_tx.len() && self.tls_tx_off >= self.tls_tx.len()
    }

    /// Advances the client TLS 1.3 state machine, appending decrypted server
    /// application bytes to `plain_rx_out` and staging outbound handshake or
    /// application ciphertext into [`Self::pending_ciphertext`].
    pub fn poll(&mut self, plain_rx_out: &mut Vec<u8>) -> Result<TlsPollStatus, Error> {
        for _ in 0..MAX_POLL_STEPS {
            let status = self.conn.process_tls_records(&mut self.tls_rx);
            let mut total_discard = status.discard;
            let state = match status.state {
                Ok(s) => s,
                Err(e) => {
                    if total_discard > 0 {
                        let d = total_discard.min(self.tls_rx.len());
                        self.tls_rx.drain(..d);
                    }
                    return Err(e);
                }
            };

            let mut keep_going = false;

            match state {
                ConnectionState::ReadTraffic(mut rt) => {
                    self.handshake_complete = true;
                    while let Some(rec) = rt.next_record() {
                        match rec {
                            Ok(app) => {
                                total_discard = total_discard.saturating_add(app.discard);
                                plain_rx_out.extend_from_slice(app.payload);
                            }
                            Err(e) => {
                                if total_discard > 0 {
                                    let d = total_discard.min(self.tls_rx.len());
                                    self.tls_rx.drain(..d);
                                }
                                return Err(e);
                            }
                        }
                    }
                    keep_going = true;
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let base = self.tls_tx.len();
                    self.tls_tx.resize(base + 2048, 0);
                    match enc.encode(&mut self.tls_tx[base..]) {
                        Ok(n) => self.tls_tx.truncate(base + n),
                        Err(EncodeError::InsufficientSize(InsufficientSizeError {
                            required_size,
                        })) => {
                            self.tls_tx.resize(base + required_size, 0);
                            if let Ok(n) = enc.encode(&mut self.tls_tx[base..]) {
                                self.tls_tx.truncate(base + n);
                            } else {
                                self.tls_tx.truncate(base);
                            }
                        }
                        Err(EncodeError::AlreadyEncoded) => self.tls_tx.truncate(base),
                    }
                    keep_going = true;
                }
                ConnectionState::TransmitTlsData(tx) => {
                    tx.done();
                    keep_going = true;
                }
                ConnectionState::BlockedHandshake => {}
                ConnectionState::WriteTraffic(mut wt) => {
                    self.handshake_complete = true;
                    while self.plain_tx_off < self.plain_tx.len()
                        && self.tls_tx.len().saturating_sub(self.tls_tx_off) < MAX_TLS_TX_BYTES
                    {
                        let remaining = &self.plain_tx[self.plain_tx_off..];
                        let chunk_len = remaining.len().min(MAX_TLS_RECORD_PLAINTEXT);
                        let chunk = &remaining[..chunk_len];
                        let base = self.tls_tx.len();
                        let initial = chunk_len + 22;
                        self.tls_tx.resize(base + initial, 0);
                        match wt.encrypt(chunk, &mut self.tls_tx[base..]) {
                            Ok(n) => {
                                self.tls_tx.truncate(base + n);
                                self.plain_tx_off += chunk_len;
                            }
                            Err(EncryptError::InsufficientSize(InsufficientSizeError {
                                required_size,
                            })) => {
                                self.tls_tx.resize(base + required_size, 0);
                                match wt.encrypt(chunk, &mut self.tls_tx[base..]) {
                                    Ok(n) => {
                                        self.tls_tx.truncate(base + n);
                                        self.plain_tx_off += chunk_len;
                                    }
                                    Err(_) => {
                                        self.tls_tx.truncate(base);
                                        return Err(Error::EncryptError);
                                    }
                                }
                            }
                            Err(EncryptError::EncryptExhausted) => {
                                self.tls_tx.truncate(base);
                                return Err(Error::EncryptError);
                            }
                        }
                    }
                    if self.plain_tx_off >= self.plain_tx.len() && !self.plain_tx.is_empty() {
                        self.plain_tx.clear();
                        self.plain_tx_off = 0;
                    }
                    if self.close_notify_requested
                        && !self.close_notify_sent
                        && self.plain_tx_off >= self.plain_tx.len()
                    {
                        let base = self.tls_tx.len();
                        self.tls_tx.resize(base + 64, 0);
                        match wt.queue_close_notify(&mut self.tls_tx[base..]) {
                            Ok(n) => {
                                self.tls_tx.truncate(base + n);
                                self.close_notify_sent = true;
                            }
                            Err(EncryptError::InsufficientSize(InsufficientSizeError {
                                required_size,
                            })) => {
                                self.tls_tx.resize(base + required_size, 0);
                                if let Ok(n) = wt.queue_close_notify(&mut self.tls_tx[base..]) {
                                    self.tls_tx.truncate(base + n);
                                    self.close_notify_sent = true;
                                } else {
                                    self.tls_tx.truncate(base);
                                }
                            }
                            Err(EncryptError::EncryptExhausted) => {
                                self.tls_tx.truncate(base);
                            }
                        }
                    }
                }
                ConnectionState::PeerClosed => {
                    self.peer_closed = true;
                    keep_going = true;
                }
                ConnectionState::Closed => {
                    self.peer_closed = true;
                    self.closed = true;
                }
                _ => {}
            }

            if total_discard > 0 {
                let d = total_discard.min(self.tls_rx.len());
                self.tls_rx.drain(..d);
                if !self.tls_rx.is_empty() {
                    keep_going = true;
                }
            }

            if !keep_going {
                break;
            }
        }

        Ok(TlsPollStatus {
            handshake_complete: self.handshake_complete,
            peer_closed: self.peer_closed,
            closed: self.closed,
            has_tls_tx: !self.pending_ciphertext().is_empty(),
        })
    }
}
