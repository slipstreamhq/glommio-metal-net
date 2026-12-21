//! Runtime-dispatched, pure-Rust `#![no_std]` hardware cryptography kernels
//! for bare-metal TLS 1.3 (`AES-128-GCM`, `ChaCha20-Poly1305`, `SHA-256`, and
//! `HMAC-SHA256`).
//!
//! Unlike `cpufeatures` (which hardcodes `false` on `target_os = "uefi"` and
//! `target_os = "none"`), this module queries hardware capabilities directly
//! via [`glommio_metal_hal::arch::detect_crypto_features`] (`CPUID`/`XGETBV` on
//! `x86_64`, `ID_AA64ISAR0_EL1` on `aarch64`) and dispatches:
//!
//! - **AES-128-GCM**:
//!   - `x86_64`: 4-block pipelined AES-NI CTR + 4-block aggregated Karatsuba
//!     `PCLMULQDQ` Montgomery GHASH (`naked_asm!` kernels, compatible with
//!     baseline `-sse` UEFI targets without custom `RUSTFLAGS`).
//!   - `aarch64`: 4-block pipelined ARMv8 `AESE`/`AESMC` CTR + 4-block
//!     aggregated Karatsuba `PMULL` Montgomery GHASH (`#[target_feature(enable = "aes")]`).
//!   - Fallback: pure-Rust constant-time tableless software AES-128-GCM.
//! - **ChaCha20-Poly1305**:
//!   - `x86_64` with AVX2: 4-block (256-byte) parallel AVX2 ChaCha20 + 64-bit
//!     radix-2^44 constant-time Poly1305.
//!   - `x86_64` baseline (SSE2): 2-block (128-byte) SSE2 ChaCha20 + 64-bit Poly1305.
//!   - `aarch64` baseline (NEON): 2-block (128-byte) NEON ChaCha20 + 64-bit Poly1305.
//! - **SHA-256 / HMAC-SHA256**:
//!   - `x86_64` with SHA-NI: hardware `SHA256RNDS2`/`SHA256MSG1`/`SHA256MSG2`.
//!   - `aarch64` with ARMv8 SHA2: hardware `SHA256H`/`SHA256H2`/`SHA256SU0`/`SHA256SU1`.
//!   - Fallback: pure-Rust software SHA-256 compression.
//!
//! All `unsafe` SIMD intrinsics are isolated in this module so [`crate::tls`]
//! remains `#![forbid(unsafe_code)]`.

use core::{
    fmt,
    sync::atomic::{AtomicU32, Ordering},
};

use glommio_metal_hal::{arch::detect_crypto_features, crypto_caps::CryptoFeatures};
use zeroize::Zeroize as _;

// ---------------------------------------------------------------------------
// Cached runtime CPU feature probe
// ---------------------------------------------------------------------------

static CACHED_FEATURES: AtomicU32 = AtomicU32::new(0);

#[inline]
const fn pack_features(f: CryptoFeatures) -> u32 {
    1u32 | ((f.ssse3 as u32) << 1)
        | ((f.sse41 as u32) << 2)
        | ((f.aes_ni as u32) << 3)
        | ((f.pclmulqdq as u32) << 4)
        | ((f.avx as u32) << 5)
        | ((f.avx2 as u32) << 6)
        | ((f.sha_ni as u32) << 7)
        | ((f.arm_aes as u32) << 8)
        | ((f.arm_pmull as u32) << 9)
        | ((f.arm_sha2 as u32) << 10)
}

#[inline]
const fn unpack_features(bits: u32) -> CryptoFeatures {
    CryptoFeatures {
        ssse3: (bits & (1 << 1)) != 0,
        sse41: (bits & (1 << 2)) != 0,
        aes_ni: (bits & (1 << 3)) != 0,
        pclmulqdq: (bits & (1 << 4)) != 0,
        avx: (bits & (1 << 5)) != 0,
        avx2: (bits & (1 << 6)) != 0,
        sha_ni: (bits & (1 << 7)) != 0,
        arm_aes: (bits & (1 << 8)) != 0,
        arm_pmull: (bits & (1 << 9)) != 0,
        arm_sha2: (bits & (1 << 10)) != 0,
    }
}

/// Returns the cached hardware crypto capabilities detected on the active CPU.
///
/// Probed lazily on first call via `CPUID`/`XGETBV` (`x86_64`) or
/// `ID_AA64ISAR0_EL1` (`aarch64`).
#[inline]
pub fn metal_crypto_features() -> CryptoFeatures {
    let bits = CACHED_FEATURES.load(Ordering::Relaxed);
    if bits != 0 {
        return unpack_features(bits);
    }
    refresh_crypto_features()
}

/// Re-probes hardware crypto capabilities (for example after enabling
/// `CR4.OSXSAVE` / `XCR0`) and updates the process-wide cache.
pub fn refresh_crypto_features() -> CryptoFeatures {
    let caps = detect_crypto_features();
    CACHED_FEATURES.store(pack_features(caps), Ordering::Relaxed);
    caps
}

/// Constant-time 16-byte authentication tag comparison.
#[inline]
fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    // Prevent branch-shortcutting optimizations on secret tag bytes.
    core::hint::black_box(diff) == 0
}

// ---------------------------------------------------------------------------
// Hardware-accelerated SHA-256 & HMAC-SHA256
// ---------------------------------------------------------------------------

const SHA256_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const SHA256_K: [u32; 64] = [
    0x428A_2F98,
    0x7137_4491,
    0xB5C0_FBCF,
    0xE9B5_DBA5,
    0x3956_C25B,
    0x59F1_11F1,
    0x923F_82A4,
    0xAB1C_5ED5,
    0xD807_AA98,
    0x1283_5B01,
    0x2431_85BE,
    0x550C_7DC3,
    0x72BE_5D74,
    0x80DE_B1FE,
    0x9BDC_06A7,
    0xC19B_F174,
    0xE49B_69C1,
    0xEFBE_4786,
    0x0FC1_9DC6,
    0x240C_A1CC,
    0x2DE9_2C6F,
    0x4A74_84AA,
    0x5CB0_A9DC,
    0x76F9_88DA,
    0x983E_5152,
    0xA831_C66D,
    0xB003_27C8,
    0xBF59_7FC7,
    0xC6E0_0BF3,
    0xD5A7_9147,
    0x06CA_6351,
    0x1429_2967,
    0x27B7_0A85,
    0x2E1B_2138,
    0x4D2C_6DFC,
    0x5338_0D13,
    0x650A_7354,
    0x766A_0ABB,
    0x81C2_C92E,
    0x9272_2C85,
    0xA2BF_E8A1,
    0xA81A_664B,
    0xC24B_8B70,
    0xC76C_51A3,
    0xD192_E819,
    0xD699_0624,
    0xF40E_3585,
    0x106A_A070,
    0x19A4_C116,
    0x1E37_6C08,
    0x2748_774C,
    0x34B0_BCB5,
    0x391C_0CB3,
    0x4ED8_AA4A,
    0x5B9C_CA4F,
    0x682E_6FF3,
    0x748F_82EE,
    0x78A5_636F,
    0x84C8_7814,
    0x8CC7_0208,
    0x90BE_FFFA,
    0xA450_6CEB,
    0xBEF9_A3F7,
    0xC671_78F2,
];

fn sha256_compress_soft(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_sha_ni {
    use core::arch::naked_asm;

    use super::SHA256_K;

    #[repr(C, align(16))]
    struct Align16([u8; 16]);

    static SHA256_BSWAP: Align16 = Align16([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);

    /// Hardware SHA-NI multi-block compression (`rdi=state`, `rsi=blocks`,
    /// `rdx=count`, `rcx=SHA256_K`, `r8=SHA256_BSWAP`).
    ///
    /// Implemented via `naked_asm!` so it compiles cleanly on `-sse` UEFI
    /// targets (`x86_64-unknown-uefi`) without triggering rustc#117938 while
    /// preserving full `sysv64` ABI safety across Linux and UEFI.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn sha256_shani_blocks(
        _state: *mut u32,
        _blocks: *const [u8; 64],
        _count: usize,
        _k: *const u32,
        _bswap: *const u8,
    ) {
        naked_asm!(
            "test rdx, rdx",
            "jz 9f",
            "movdqu xmm5, [r8]",
            // Load state `[a,b,c,d]` and `[e,f,g,h]`, shuffle into SHA-NI layout:
            // `xmm1 = abef = [f,e,b,a]`, `xmm2 = cdgh = [h,g,d,c]`.
            "movdqu xmm1, [rdi]",
            "movdqu xmm2, [rdi + 16]",
            "pshufd xmm11, xmm1, 0xB1",
            "pshufd xmm2, xmm2, 0x1B",
            "movdqa xmm1, xmm11",
            "palignr xmm1, xmm2, 8",
            "pblendw xmm2, xmm11, 0xF0",
            "2:",
            "movdqa xmm3, xmm1",
            "movdqa xmm4, xmm2",
            "movdqu xmm6, [rsi]",
            "pshufb xmm6, xmm5",
            "movdqu xmm7, [rsi + 16]",
            "pshufb xmm7, xmm5",
            "movdqu xmm8, [rsi + 32]",
            "pshufb xmm8, xmm5",
            "movdqu xmm9, [rsi + 48]",
            "pshufb xmm9, xmm5",
            // Rounds 0..3
            "movdqu xmm11, [rcx + 0]",
            "movdqa xmm0, xmm6",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // Rounds 4..7
            "movdqu xmm11, [rcx + 16]",
            "movdqa xmm0, xmm7",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // Rounds 8..11
            "movdqu xmm11, [rcx + 32]",
            "movdqa xmm0, xmm8",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // Rounds 12..15
            "movdqu xmm11, [rcx + 48]",
            "movdqa xmm0, xmm9",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // Rounds 16..63 (3 iterations of 16 rounds, advancing K pointer in r9)
            "lea r9, [rcx + 64]",
            "mov r10d, 3",
            "3:",
            // w0 <- schedule(w0, w1, w2, w3)
            "sha256msg1 xmm6, xmm7",
            "movdqa xmm10, xmm9",
            "palignr xmm10, xmm8, 4",
            "paddd xmm6, xmm10",
            "sha256msg2 xmm6, xmm9",
            "movdqu xmm11, [r9 + 0]",
            "movdqa xmm0, xmm6",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // w1 <- schedule(w1, w2, w3, w0)
            "sha256msg1 xmm7, xmm8",
            "movdqa xmm10, xmm6",
            "palignr xmm10, xmm9, 4",
            "paddd xmm7, xmm10",
            "sha256msg2 xmm7, xmm6",
            "movdqu xmm11, [r9 + 16]",
            "movdqa xmm0, xmm7",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // w2 <- schedule(w2, w3, w0, w1)
            "sha256msg1 xmm8, xmm9",
            "movdqa xmm10, xmm7",
            "palignr xmm10, xmm6, 4",
            "paddd xmm8, xmm10",
            "sha256msg2 xmm8, xmm7",
            "movdqu xmm11, [r9 + 32]",
            "movdqa xmm0, xmm8",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            // w3 <- schedule(w3, w0, w1, w2)
            "sha256msg1 xmm9, xmm6",
            "movdqa xmm10, xmm8",
            "palignr xmm10, xmm7, 4",
            "paddd xmm9, xmm10",
            "sha256msg2 xmm9, xmm8",
            "movdqu xmm11, [r9 + 48]",
            "movdqa xmm0, xmm9",
            "paddd xmm0, xmm11",
            "sha256rnds2 xmm2, xmm1, xmm0",
            "pshufd xmm0, xmm0, 0x0E",
            "sha256rnds2 xmm1, xmm2, xmm0",
            "add r9, 64",
            "dec r10d",
            "jnz 3b",
            "paddd xmm1, xmm3",
            "paddd xmm2, xmm4",
            "add rsi, 64",
            "dec rdx",
            "jnz 2b",
            // Unshuffle back to `[a,b,c,d]` and `[e,f,g,h]`.
            "pshufd xmm3, xmm1, 0x1B",
            "pshufd xmm4, xmm2, 0xB1",
            "movdqa xmm1, xmm3",
            "pblendw xmm1, xmm4, 0xF0",
            "palignr xmm4, xmm3, 8",
            "movdqu [rdi], xmm1",
            "movdqu [rdi + 16], xmm4",
            "9:",
            "ret",
        );
    }

    pub unsafe fn compress(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        // SAFETY: Caller verified `sha + sse4.1 + ssse3 + sse2` via `CPUID`.
        unsafe {
            sha256_shani_blocks(
                state.as_mut_ptr(),
                blocks.as_ptr(),
                blocks.len(),
                SHA256_K.as_ptr(),
                SHA256_BSWAP.0.as_ptr(),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn sha256_compress_x86_shani(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    // SAFETY: Caller verified `sha + sse4.1 + ssse3 + sse2` via `CPUID`.
    unsafe { x86_sha_ni::compress(state, blocks) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn sha256_compress_arm_sha2(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use core::arch::aarch64::*;

    // SAFETY: Caller guarantees ARMv8 SHA2 extensions are advertised in `ID_AA64ISAR0_EL1`.
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));

        for block in blocks {
            let abcd_orig = abcd;
            let efgh_orig = efgh;

            let mut s0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr())));
            let mut s1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16))));
            let mut s2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32))));
            let mut s3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48))));

            macro_rules! arm_rounds4 {
                ($s:expr, $k_idx:expr) => {{
                    let tmp = vaddq_u32($s, vld1q_u32(SHA256_K.as_ptr().add($k_idx)));
                    let abcd_prev = abcd;
                    abcd = vsha256hq_u32(abcd_prev, efgh, tmp);
                    efgh = vsha256h2q_u32(efgh, abcd_prev, tmp);
                }};
            }

            arm_rounds4!(s0, 0);
            arm_rounds4!(s1, 4);
            arm_rounds4!(s2, 8);
            arm_rounds4!(s3, 12);

            let mut t = 16usize;
            while t < 64 {
                s0 = vsha256su1q_u32(vsha256su0q_u32(s0, s1), s2, s3);
                arm_rounds4!(s0, t);

                s1 = vsha256su1q_u32(vsha256su0q_u32(s1, s2), s3, s0);
                arm_rounds4!(s1, t + 4);

                s2 = vsha256su1q_u32(vsha256su0q_u32(s2, s3), s0, s1);
                arm_rounds4!(s2, t + 8);

                s3 = vsha256su1q_u32(vsha256su0q_u32(s3, s0), s1, s2);
                arm_rounds4!(s3, t + 12);

                t += 16;
            }

            abcd = vaddq_u32(abcd, abcd_orig);
            efgh = vaddq_u32(efgh, efgh_orig);
        }

        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

#[inline]
fn sha256_compress(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    if blocks.is_empty() {
        return;
    }
    let caps = metal_crypto_features();
    #[cfg(target_arch = "x86_64")]
    if caps.has_hw_sha256() {
        // SAFETY: `caps.has_hw_sha256()` verified `sha + sse4.1 + ssse3`.
        unsafe { sha256_compress_x86_shani(state, blocks) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.has_hw_sha256() {
        // SAFETY: `caps.has_hw_sha256()` verified `ID_AA64ISAR0_EL1.SHA2 >= 1`.
        unsafe { sha256_compress_arm_sha2(state, blocks) };
        return;
    }
    let _ = caps;
    sha256_compress_soft(state, blocks);
}

/// Runtime-dispatched hardware-accelerated SHA-256 hasher (`SHA-NI` on
/// `x86_64`, ARMv8 `SHA2` on `aarch64`, software fallback elsewhere).
#[derive(Clone)]
pub struct HwSha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl fmt::Debug for HwSha256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwSha256")
            .field("total_bytes", &self.total_bytes)
            .finish_non_exhaustive()
    }
}

impl Default for HwSha256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HwSha256 {
    /// Creates a new SHA-256 context initialized to the FIPS 180-4 IV.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: SHA256_IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    /// Absorbs `data` into the SHA-256 hash state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                sha256_compress(&mut self.state, core::slice::from_ref(&block));
                self.buf_len = 0;
            }
        }

        let (chunks, rem) = data.as_chunks::<64>();
        if !chunks.is_empty() {
            sha256_compress(&mut self.state, chunks);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Finalizes the SHA-256 digest and returns the 32-byte output.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            sha256_compress(&mut self.state, core::slice::from_ref(&block));
            self.buf.fill(0);
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buf;
        sha256_compress(&mut self.state, core::slice::from_ref(&final_block));

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Computes the SHA-256 digest of `data` in a single call.
    #[inline]
    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

/// Hardware-accelerated RFC 2104 HMAC-SHA256 with precomputed `ipad`/`opad`
/// states (2 compressions per `sign_concat` instead of 4).
#[derive(Clone)]
pub struct HwHmacSha256 {
    ipad: HwSha256,
    opad: HwSha256,
}

impl fmt::Debug for HwHmacSha256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwHmacSha256").finish_non_exhaustive()
    }
}

impl HwHmacSha256 {
    /// Creates a precomputed HMAC-SHA256 key context for `key`.
    pub fn new(key: &[u8]) -> Self {
        let mut key_block = [0u8; 64];
        if key.len() > 64 {
            let digest = HwSha256::digest(key);
            key_block[..32].copy_from_slice(&digest);
        } else {
            key_block[..key.len()].copy_from_slice(key);
        }

        let mut ipad_block = [0x36u8; 64];
        let mut opad_block = [0x5Cu8; 64];
        for i in 0..64 {
            ipad_block[i] ^= key_block[i];
            opad_block[i] ^= key_block[i];
        }

        let mut ipad = HwSha256::new();
        ipad.update(&ipad_block);
        let mut opad = HwSha256::new();
        opad.update(&opad_block);

        key_block.zeroize();
        ipad_block.zeroize();
        opad_block.zeroize();

        Self { ipad, opad }
    }

    /// Computes `HMAC-SHA256(key, first || middle... || last)`.
    pub fn sign_concat(&self, first: &[u8], middle: &[&[u8]], last: &[u8]) -> [u8; 32] {
        let mut inner = self.ipad.clone();
        inner.update(first);
        for slice in middle {
            inner.update(slice);
        }
        inner.update(last);
        let inner_digest = inner.finalize();

        let mut outer = self.opad.clone();
        outer.update(&inner_digest);
        outer.finalize()
    }
}

impl Drop for HwHmacSha256 {
    fn drop(&mut self) {
        self.ipad.state.zeroize();
        self.ipad.buf.zeroize();
        self.opad.state.zeroize();
        self.opad.buf.zeroize();
    }
}

// ---------------------------------------------------------------------------
// Hardware-accelerated AES-128-GCM (4-block pipelined CTR + 4-block GHASH)
// ---------------------------------------------------------------------------

/// `mulX_POLYVAL(h_rev)` per RFC 8452 Appendix A, converting a byte-reversed
/// GHASH subkey `H` into the Montgomery POLYVAL domain.
#[inline]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn mulx_polyval(h_rev: [u8; 16]) -> [u8; 16] {
    let mut v = u128::from_le_bytes(h_rev);
    let carry = v >> 127;
    v <<= 1;
    v ^= carry ^ (carry << 127) ^ (carry << 126) ^ (carry << 121);
    v.to_le_bytes()
}

/// Constant-time GF(2^8) multiplication modulo `x^8 + x^4 + x^3 + x + 1` (`0x11B`).
#[inline]
const fn gf256_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    let mut i = 0;
    while i < 8 {
        let mask = 0u8.wrapping_sub(b & 1);
        p ^= a & mask;
        let hi = 0u8.wrapping_sub(a >> 7);
        a = (a << 1) ^ (0x1B & hi);
        b >>= 1;
        i += 1;
    }
    p
}

/// Constant-time tableless AES S-box via GF(2^8) inversion (`x^254`) + affine map.
#[inline]
const fn aes_sbox_ct(x: u8) -> u8 {
    let x2 = gf256_mul(x, x);
    let x3 = gf256_mul(x2, x);
    let x6 = gf256_mul(x3, x3);
    let x12 = gf256_mul(x6, x6);
    let x15 = gf256_mul(x12, x3);
    let x30 = gf256_mul(x15, x15);
    let x60 = gf256_mul(x30, x30);
    let x120 = gf256_mul(x60, x60);
    let x240 = gf256_mul(x120, x120);
    let x255_div_x = gf256_mul(gf256_mul(x240, x12), x2); // x^254 = x^{-1} (0 -> 0)
    x255_div_x
        ^ x255_div_x.rotate_left(1)
        ^ x255_div_x.rotate_left(2)
        ^ x255_div_x.rotate_left(3)
        ^ x255_div_x.rotate_left(4)
        ^ 0x63
}

/// FIPS 197 AES-128 key expansion producing 11 round keys (tableless, constant-time).
fn aes128_expand_key_fips197(key: &[u8; 16]) -> [[u8; 16]; 11] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];

    let mut rk = [[0u8; 16]; 11];
    rk[0] = *key;
    for r in 0..10 {
        let prev = rk[r];
        let mut next = [0u8; 16];
        next[0] = prev[0] ^ aes_sbox_ct(prev[13]) ^ RCON[r];
        next[1] = prev[1] ^ aes_sbox_ct(prev[14]);
        next[2] = prev[2] ^ aes_sbox_ct(prev[15]);
        next[3] = prev[3] ^ aes_sbox_ct(prev[12]);
        for i in 4..16 {
            next[i] = prev[i] ^ next[i - 4];
        }
        rk[r + 1] = next;
    }
    rk
}

/// Pure-Rust constant-time, tableless software AES-128-GCM fallback for CPUs
/// without hardware AES-NI / ARMv8 AES.
struct SoftAes128Gcm {
    rk: [[u8; 16]; 11],
    h: u128,
}

impl Drop for SoftAes128Gcm {
    fn drop(&mut self) {
        for k in &mut self.rk {
            k.zeroize();
        }
        self.h.zeroize();
    }
}

impl SoftAes128Gcm {
    fn new(key: &[u8; 16]) -> Self {
        let rk = aes128_expand_key_fips197(key);
        let h_bytes = Self::encrypt_block(&rk, [0u8; 16]);
        let h = u128::from_be_bytes(h_bytes);
        Self { rk, h }
    }

    #[inline]
    fn xtime(a: u8) -> u8 {
        let hi = 0u8.wrapping_sub(a >> 7);
        (a << 1) ^ (0x1B & hi)
    }

    fn encrypt_block(rk: &[[u8; 16]; 11], mut s: [u8; 16]) -> [u8; 16] {
        for i in 0..16 {
            s[i] ^= rk[0][i];
        }
        for (round, round_key) in rk.iter().enumerate().skip(1) {
            for b in &mut s {
                *b = aes_sbox_ct(*b);
            }
            // ShiftRows
            let t1 = s[1];
            s[1] = s[5];
            s[5] = s[9];
            s[9] = s[13];
            s[13] = t1;
            s.swap(2, 10);
            s.swap(6, 14);
            let t3 = s[15];
            s[15] = s[11];
            s[11] = s[7];
            s[7] = s[3];
            s[3] = t3;

            if round < 10 {
                // MixColumns
                for col in 0..4 {
                    let i = col * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    let t = a0 ^ a1 ^ a2 ^ a3;
                    s[i] = a0 ^ t ^ Self::xtime(a0 ^ a1);
                    s[i + 1] = a1 ^ t ^ Self::xtime(a1 ^ a2);
                    s[i + 2] = a2 ^ t ^ Self::xtime(a2 ^ a3);
                    s[i + 3] = a3 ^ t ^ Self::xtime(a3 ^ a0);
                }
            }
            for i in 0..16 {
                s[i] ^= round_key[i];
            }
        }
        s
    }

    /// Constant-time `GF(2^128)` multiplication per NIST SP 800-38D §6.3.
    #[inline]
    fn gf128_mul(x: u128, mut v: u128) -> u128 {
        const R: u128 = 0xE100_0000_0000_0000_0000_0000_0000_0000;
        let mut z = 0u128;
        for i in 0..128 {
            let bit = (x >> (127 - i)) & 1;
            let mask = 0u128.wrapping_sub(bit);
            z ^= v & mask;
            let lsb = v & 1;
            let r_mask = 0u128.wrapping_sub(lsb);
            v = (v >> 1) ^ (R & r_mask);
        }
        z
    }

    fn ctr_xor_in_place(&self, nonce: &[u8; 12], buf: &mut [u8]) {
        let mut j = [0u8; 16];
        j[..12].copy_from_slice(nonce);
        let mut ctr = 2u32;
        for chunk in buf.chunks_mut(16) {
            j[12..16].copy_from_slice(&ctr.to_be_bytes());
            ctr = ctr.wrapping_add(1);
            let ks = Self::encrypt_block(&self.rk, j);
            for (b, k) in chunk.iter_mut().zip(ks.iter()) {
                *b ^= *k;
            }
        }
    }

    fn ghash_update(&self, y: &mut u128, data: &[u8]) {
        let (chunks, rem) = data.as_chunks::<16>();
        for chunk in chunks {
            *y = Self::gf128_mul(*y ^ u128::from_be_bytes(*chunk), self.h);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 16];
            pad[..rem.len()].copy_from_slice(rem);
            *y = Self::gf128_mul(*y ^ u128::from_be_bytes(pad), self.h);
        }
    }

    fn compute_tag(&self, nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut y = 0u128;
        self.ghash_update(&mut y, aad);
        self.ghash_update(&mut y, ct);
        let len_word = (((aad.len() as u128) * 8) << 64) | ((ct.len() as u128) * 8);
        y = Self::gf128_mul(y ^ len_word, self.h);

        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(nonce);
        j0[15] = 1;
        let mask = u128::from_be_bytes(Self::encrypt_block(&self.rk, j0));
        (y ^ mask).to_be_bytes()
    }

    fn encrypt_in_place_detached(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut [u8]) -> [u8; 16] {
        self.ctr_xor_in_place(nonce, buf);
        self.compute_tag(nonce, aad, buf)
    }

    fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        let expected = self.compute_tag(nonce, aad, buf);
        if !ct_eq_16(&expected, tag) {
            return false;
        }
        self.ctr_xor_in_place(nonce, buf);
        true
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_aes_gcm {
    use core::arch::naked_asm;

    use zeroize::Zeroize as _;

    use super::{ct_eq_16, mulx_polyval};

    #[repr(C, align(16))]
    struct Align16([u8; 16]);

    static BSWAP128: Align16 = Align16([15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);

    #[repr(C, align(16))]
    pub struct X86Aes128Gcm {
        rk: [[u8; 16]; 11],
        /// Precomputed POLYVAL subkey powers `[H^1, H^2, H^3, H^4]`.
        h_pow: [[u8; 16]; 4],
    }

    impl Drop for X86Aes128Gcm {
        fn drop(&mut self) {
            for k in &mut self.rk {
                k.zeroize();
            }
            for h in &mut self.h_pow {
                h.zeroize();
            }
        }
    }

    /// Expands a 16-byte AES-128 key (`rdi`) into 11 round keys (`rsi`) via AES-NI.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn aes128_expand_key(_key: *const u8, _rk_out: *mut [u8; 16]) {
        naked_asm!(
            "movdqu xmm0, [rdi]",
            "movdqu [rsi], xmm0",
            // Round 1 (rcon=0x01)
            "aeskeygenassist xmm1, xmm0, 0x01",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 16], xmm0",
            // Round 2 (rcon=0x02)
            "aeskeygenassist xmm1, xmm0, 0x02",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 32], xmm0",
            // Round 3 (rcon=0x04)
            "aeskeygenassist xmm1, xmm0, 0x04",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 48], xmm0",
            // Round 4 (rcon=0x08)
            "aeskeygenassist xmm1, xmm0, 0x08",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 64], xmm0",
            // Round 5 (rcon=0x10)
            "aeskeygenassist xmm1, xmm0, 0x10",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 80], xmm0",
            // Round 6 (rcon=0x20)
            "aeskeygenassist xmm1, xmm0, 0x20",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 96], xmm0",
            // Round 7 (rcon=0x40)
            "aeskeygenassist xmm1, xmm0, 0x40",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 112], xmm0",
            // Round 8 (rcon=0x80)
            "aeskeygenassist xmm1, xmm0, 0x80",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 128], xmm0",
            // Round 9 (rcon=0x1B)
            "aeskeygenassist xmm1, xmm0, 0x1B",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 144], xmm0",
            // Round 10 (rcon=0x36)
            "aeskeygenassist xmm1, xmm0, 0x36",
            "pshufd xmm1, xmm1, 0xFF",
            "movdqa xmm2, xmm0",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pslldq xmm2, 4",
            "pxor xmm0, xmm2",
            "pxor xmm0, xmm1",
            "movdqu [rsi + 160], xmm0",
            "ret",
        );
    }

    /// Encrypts one 16-byte block (`rsi`) in place using expanded round keys (`rdi`).
    #[unsafe(naked)]
    unsafe extern "sysv64" fn aes128_ecb_block(_rk: *const [u8; 16], _block: *mut u8) {
        naked_asm!(
            "movdqu xmm0, [rsi]",
            "movdqu xmm1, [rdi]",
            "pxor xmm0, xmm1",
            "movdqu xmm1, [rdi + 16]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 32]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 48]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 64]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 80]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 96]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 112]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 128]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 144]",
            "aesenc xmm0, xmm1",
            "movdqu xmm1, [rdi + 160]",
            "aesenclast xmm0, xmm1",
            "movdqu [rsi], xmm0",
            "ret",
        );
    }

    /// 4-block pipelined AES-128-CTR XOR over `len & !15` full 16-byte blocks
    /// (`rdi=rk`, `rsi=j0_block`, `rdx=buf`, `rcx=len`), returning the next counter.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn aes128_ctr_xor_blocks(
        _rk: *const [u8; 16],
        _j0_block: *const u8,
        _buf: *mut u8,
        _len: usize,
    ) -> u32 {
        naked_asm!(
            "mov eax, 2",
            "cmp rcx, 16",
            "jb 9f",
            // Keep all 11 round keys hot in xmm5..xmm15 (zero memory loads in loop).
            "movdqu xmm5, [rdi]",
            "movdqu xmm6, [rdi + 16]",
            "movdqu xmm7, [rdi + 32]",
            "movdqu xmm8, [rdi + 48]",
            "movdqu xmm9, [rdi + 64]",
            "movdqu xmm10, [rdi + 80]",
            "movdqu xmm11, [rdi + 96]",
            "movdqu xmm12, [rdi + 112]",
            "movdqu xmm13, [rdi + 128]",
            "movdqu xmm14, [rdi + 144]",
            "movdqu xmm15, [rdi + 160]",
            // 4-block (64-byte) pipelined AES-NI loop
            "2:",
            "cmp rcx, 64",
            "jb 3f",
            "movdqu xmm0, [rsi]",
            "movdqa xmm1, xmm0",
            "movdqa xmm2, xmm0",
            "movdqa xmm3, xmm0",
            "mov r8d, eax",
            "bswap r8d",
            "pinsrd xmm0, r8d, 3",
            "lea r8d, [eax + 1]",
            "bswap r8d",
            "pinsrd xmm1, r8d, 3",
            "lea r8d, [eax + 2]",
            "bswap r8d",
            "pinsrd xmm2, r8d, 3",
            "lea r8d, [eax + 3]",
            "bswap r8d",
            "pinsrd xmm3, r8d, 3",
            "add eax, 4",
            "pxor xmm0, xmm5",
            "pxor xmm1, xmm5",
            "pxor xmm2, xmm5",
            "pxor xmm3, xmm5",
            "aesenc xmm0, xmm6",
            "aesenc xmm1, xmm6",
            "aesenc xmm2, xmm6",
            "aesenc xmm3, xmm6",
            "aesenc xmm0, xmm7",
            "aesenc xmm1, xmm7",
            "aesenc xmm2, xmm7",
            "aesenc xmm3, xmm7",
            "aesenc xmm0, xmm8",
            "aesenc xmm1, xmm8",
            "aesenc xmm2, xmm8",
            "aesenc xmm3, xmm8",
            "aesenc xmm0, xmm9",
            "aesenc xmm1, xmm9",
            "aesenc xmm2, xmm9",
            "aesenc xmm3, xmm9",
            "aesenc xmm0, xmm10",
            "aesenc xmm1, xmm10",
            "aesenc xmm2, xmm10",
            "aesenc xmm3, xmm10",
            "aesenc xmm0, xmm11",
            "aesenc xmm1, xmm11",
            "aesenc xmm2, xmm11",
            "aesenc xmm3, xmm11",
            "aesenc xmm0, xmm12",
            "aesenc xmm1, xmm12",
            "aesenc xmm2, xmm12",
            "aesenc xmm3, xmm12",
            "aesenc xmm0, xmm13",
            "aesenc xmm1, xmm13",
            "aesenc xmm2, xmm13",
            "aesenc xmm3, xmm13",
            "aesenc xmm0, xmm14",
            "aesenc xmm1, xmm14",
            "aesenc xmm2, xmm14",
            "aesenc xmm3, xmm14",
            "aesenclast xmm0, xmm15",
            "aesenclast xmm1, xmm15",
            "aesenclast xmm2, xmm15",
            "aesenclast xmm3, xmm15",
            "movdqu xmm4, [rdx]",
            "pxor xmm0, xmm4",
            "movdqu [rdx], xmm0",
            "movdqu xmm4, [rdx + 16]",
            "pxor xmm1, xmm4",
            "movdqu [rdx + 16], xmm1",
            "movdqu xmm4, [rdx + 32]",
            "pxor xmm2, xmm4",
            "movdqu [rdx + 32], xmm2",
            "movdqu xmm4, [rdx + 48]",
            "pxor xmm3, xmm4",
            "movdqu [rdx + 48], xmm3",
            "add rdx, 64",
            "sub rcx, 64",
            "jmp 2b",
            // 1-block (16-byte) tail loop
            "3:",
            "cmp rcx, 16",
            "jb 9f",
            "movdqu xmm0, [rsi]",
            "mov r8d, eax",
            "bswap r8d",
            "pinsrd xmm0, r8d, 3",
            "inc eax",
            "pxor xmm0, xmm5",
            "aesenc xmm0, xmm6",
            "aesenc xmm0, xmm7",
            "aesenc xmm0, xmm8",
            "aesenc xmm0, xmm9",
            "aesenc xmm0, xmm10",
            "aesenc xmm0, xmm11",
            "aesenc xmm0, xmm12",
            "aesenc xmm0, xmm13",
            "aesenc xmm0, xmm14",
            "aesenclast xmm0, xmm15",
            "movdqu xmm4, [rdx]",
            "pxor xmm0, xmm4",
            "movdqu [rdx], xmm0",
            "add rdx, 16",
            "sub rcx, 16",
            "jmp 3b",
            "9:",
            "ret",
        );
    }

    /// Single POLYVAL Montgomery multiply: `*a_inout = polyval_mul(*a_inout, *b)`.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn polyval_mul_block(_a_inout: *mut u8, _b: *const u8) {
        naked_asm!(
            "movdqu xmm5, [rdi]",
            "movdqu xmm6, [rsi]",
            // Karatsuba product (lo=xmm2, mid=xmm3, hi=xmm4)
            "movdqa xmm2, xmm5",
            "pclmulqdq xmm2, xmm6, 0x00",
            "movdqa xmm4, xmm5",
            "pclmulqdq xmm4, xmm6, 0x11",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "movdqa xmm3, xmm5",
            "pclmulqdq xmm3, xmm6, 0x00",
            // Combine Karatsuba & Montgomery reduce into xmm0
            "pxor xmm3, xmm2",
            "pxor xmm3, xmm4",
            "pshufd xmm7, xmm2, 0x0E",
            "pxor xmm7, xmm3",
            "pshufd xmm8, xmm3, 0x0E",
            "pxor xmm8, xmm4",
            "pshufd xmm9, xmm4, 0x0E",
            // Step 1: reduce v0 (xmm2) into v1 (xmm7) and v2 (xmm8)
            "movdqa xmm10, xmm2",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm2",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm2",
            "psrlq xmm12, 7",
            "pxor xmm8, xmm2",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "movdqa xmm10, xmm2",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm2",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm2",
            "psllq xmm12, 57",
            "pxor xmm7, xmm10",
            "pxor xmm7, xmm11",
            "pxor xmm7, xmm12",
            // Step 2: reduce v1 (xmm7) into v2 (xmm8) and v3 (xmm9)
            "movdqa xmm10, xmm7",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm7",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm7",
            "psrlq xmm12, 7",
            "pxor xmm9, xmm7",
            "pxor xmm9, xmm10",
            "pxor xmm9, xmm11",
            "pxor xmm9, xmm12",
            "movdqa xmm10, xmm7",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm7",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm7",
            "psllq xmm12, 57",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "punpcklqdq xmm8, xmm9",
            "movdqu [rdi], xmm8",
            "ret",
        );
    }

    /// 4-block aggregated Karatsuba PCLMULQDQ GHASH over `len` (multiple of 16) bytes
    /// (`rdi=y_inout`, `rsi=h_pow[4]`, `rdx=data`, `rcx=len`, `r8=BSWAP128`).
    #[unsafe(naked)]
    unsafe extern "sysv64" fn ghash_blocks(
        _y_inout: *mut u8,
        _h_pow: *const [u8; 16],
        _data: *const u8,
        _len: usize,
        _bswap: *const u8,
    ) {
        naked_asm!(
            "movdqu xmm0, [rdi]",
            "movdqu xmm1, [r8]",
            // 4-block (64-byte) aggregated Karatsuba loop (1 reduction per 64 bytes)
            "2:",
            "cmp rcx, 64",
            "jb 3f",
            // Block 0 * H^4 -> initialize acc (lo=xmm2, mid=xmm3, hi=xmm4)
            "movdqu xmm5, [rdx]",
            "pshufb xmm5, xmm1",
            "pxor xmm5, xmm0",
            "movdqu xmm6, [rsi + 48]",
            "movdqa xmm2, xmm5",
            "pclmulqdq xmm2, xmm6, 0x00",
            "movdqa xmm4, xmm5",
            "pclmulqdq xmm4, xmm6, 0x11",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "movdqa xmm3, xmm5",
            "pclmulqdq xmm3, xmm6, 0x00",
            // Block 1 * H^3 -> accumulate
            "movdqu xmm5, [rdx + 16]",
            "pshufb xmm5, xmm1",
            "movdqu xmm6, [rsi + 32]",
            "movdqa xmm7, xmm5",
            "pclmulqdq xmm7, xmm6, 0x00",
            "pxor xmm2, xmm7",
            "movdqa xmm8, xmm5",
            "pclmulqdq xmm8, xmm6, 0x11",
            "pxor xmm4, xmm8",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "pclmulqdq xmm5, xmm6, 0x00",
            "pxor xmm3, xmm5",
            // Block 2 * H^2 -> accumulate
            "movdqu xmm5, [rdx + 32]",
            "pshufb xmm5, xmm1",
            "movdqu xmm6, [rsi + 16]",
            "movdqa xmm7, xmm5",
            "pclmulqdq xmm7, xmm6, 0x00",
            "pxor xmm2, xmm7",
            "movdqa xmm8, xmm5",
            "pclmulqdq xmm8, xmm6, 0x11",
            "pxor xmm4, xmm8",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "pclmulqdq xmm5, xmm6, 0x00",
            "pxor xmm3, xmm5",
            // Block 3 * H^1 -> accumulate
            "movdqu xmm5, [rdx + 48]",
            "pshufb xmm5, xmm1",
            "movdqu xmm6, [rsi]",
            "movdqa xmm7, xmm5",
            "pclmulqdq xmm7, xmm6, 0x00",
            "pxor xmm2, xmm7",
            "movdqa xmm8, xmm5",
            "pclmulqdq xmm8, xmm6, 0x11",
            "pxor xmm4, xmm8",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "pclmulqdq xmm5, xmm6, 0x00",
            "pxor xmm3, xmm5",
            // Single Montgomery reduction for all 4 blocks -> xmm0
            "pxor xmm3, xmm2",
            "pxor xmm3, xmm4",
            "pshufd xmm7, xmm2, 0x0E",
            "pxor xmm7, xmm3",
            "pshufd xmm8, xmm3, 0x0E",
            "pxor xmm8, xmm4",
            "pshufd xmm9, xmm4, 0x0E",
            "movdqa xmm10, xmm2",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm2",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm2",
            "psrlq xmm12, 7",
            "pxor xmm8, xmm2",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "movdqa xmm10, xmm2",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm2",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm2",
            "psllq xmm12, 57",
            "pxor xmm7, xmm10",
            "pxor xmm7, xmm11",
            "pxor xmm7, xmm12",
            "movdqa xmm10, xmm7",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm7",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm7",
            "psrlq xmm12, 7",
            "pxor xmm9, xmm7",
            "pxor xmm9, xmm10",
            "pxor xmm9, xmm11",
            "pxor xmm9, xmm12",
            "movdqa xmm10, xmm7",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm7",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm7",
            "psllq xmm12, 57",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "punpcklqdq xmm8, xmm9",
            "movdqa xmm0, xmm8",
            "add rdx, 64",
            "sub rcx, 64",
            "jmp 2b",
            // 1-block (16-byte) loop
            "3:",
            "cmp rcx, 16",
            "jb 9f",
            "movdqu xmm5, [rdx]",
            "pshufb xmm5, xmm1",
            "pxor xmm5, xmm0",
            "movdqu xmm6, [rsi]",
            "movdqa xmm2, xmm5",
            "pclmulqdq xmm2, xmm6, 0x00",
            "movdqa xmm4, xmm5",
            "pclmulqdq xmm4, xmm6, 0x11",
            "pshufd xmm7, xmm5, 0x0E",
            "pxor xmm5, xmm7",
            "pshufd xmm8, xmm6, 0x0E",
            "pxor xmm6, xmm8",
            "movdqa xmm3, xmm5",
            "pclmulqdq xmm3, xmm6, 0x00",
            "pxor xmm3, xmm2",
            "pxor xmm3, xmm4",
            "pshufd xmm7, xmm2, 0x0E",
            "pxor xmm7, xmm3",
            "pshufd xmm8, xmm3, 0x0E",
            "pxor xmm8, xmm4",
            "pshufd xmm9, xmm4, 0x0E",
            "movdqa xmm10, xmm2",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm2",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm2",
            "psrlq xmm12, 7",
            "pxor xmm8, xmm2",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "movdqa xmm10, xmm2",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm2",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm2",
            "psllq xmm12, 57",
            "pxor xmm7, xmm10",
            "pxor xmm7, xmm11",
            "pxor xmm7, xmm12",
            "movdqa xmm10, xmm7",
            "psrlq xmm10, 1",
            "movdqa xmm11, xmm7",
            "psrlq xmm11, 2",
            "movdqa xmm12, xmm7",
            "psrlq xmm12, 7",
            "pxor xmm9, xmm7",
            "pxor xmm9, xmm10",
            "pxor xmm9, xmm11",
            "pxor xmm9, xmm12",
            "movdqa xmm10, xmm7",
            "psllq xmm10, 63",
            "movdqa xmm11, xmm7",
            "psllq xmm11, 62",
            "movdqa xmm12, xmm7",
            "psllq xmm12, 57",
            "pxor xmm8, xmm10",
            "pxor xmm8, xmm11",
            "pxor xmm8, xmm12",
            "punpcklqdq xmm8, xmm9",
            "movdqa xmm0, xmm8",
            "add rdx, 16",
            "sub rcx, 16",
            "jmp 3b",
            "9:",
            "movdqu [rdi], xmm0",
            "ret",
        );
    }

    impl X86Aes128Gcm {
        /// # Safety
        ///
        /// Caller must have verified `aes`, `pclmulqdq`, `ssse3`, and `sse4.1`.
        pub unsafe fn new(key: &[u8; 16]) -> Self {
            let mut rk = [[0u8; 16]; 11];
            let mut h_bytes = [0u8; 16];
            // SAFETY: Caller verified AES-NI + PCLMULQDQ + SSSE3 + SSE4.1.
            unsafe {
                aes128_expand_key(key.as_ptr(), rk.as_mut_ptr());
                aes128_ecb_block(rk.as_ptr(), h_bytes.as_mut_ptr());
            }
            h_bytes.reverse();
            let h1 = mulx_polyval(h_bytes);
            h_bytes.zeroize();

            let mut h2 = h1;
            // SAFETY: Caller verified PCLMULQDQ + SSE2.
            unsafe {
                polyval_mul_block(h2.as_mut_ptr(), h1.as_ptr());
            }
            let mut h3 = h2;
            let mut h4 = h2;
            // SAFETY: Caller verified PCLMULQDQ + SSE2.
            unsafe {
                polyval_mul_block(h3.as_mut_ptr(), h1.as_ptr());
                polyval_mul_block(h4.as_mut_ptr(), h2.as_ptr());
            }
            Self {
                rk,
                h_pow: [h1, h2, h3, h4],
            }
        }

        unsafe fn ctr32_xor_in_place(&self, nonce: &[u8; 12], buf: &mut [u8]) {
            let mut j = [0u8; 16];
            j[..12].copy_from_slice(nonce);
            let full_len = buf.len() & !15;
            // SAFETY: Caller verified AES-NI + SSE4.1.
            let next_ctr = unsafe {
                aes128_ctr_xor_blocks(self.rk.as_ptr(), j.as_ptr(), buf.as_mut_ptr(), full_len)
            };
            let rem = &mut buf[full_len..];
            if !rem.is_empty() {
                j[12..16].copy_from_slice(&next_ctr.to_be_bytes());
                // SAFETY: Caller verified AES-NI.
                unsafe { aes128_ecb_block(self.rk.as_ptr(), j.as_mut_ptr()) };
                for (b, k) in rem.iter_mut().zip(j.iter()) {
                    *b ^= *k;
                }
            }
        }

        unsafe fn ghash_update(&self, y: &mut [u8; 16], data: &[u8]) {
            let full_len = data.len() & !15;
            if full_len > 0 {
                // SAFETY: Caller verified PCLMULQDQ + SSSE3.
                unsafe {
                    ghash_blocks(
                        y.as_mut_ptr(),
                        self.h_pow.as_ptr(),
                        data.as_ptr(),
                        full_len,
                        BSWAP128.0.as_ptr(),
                    );
                }
            }
            let rem = &data[full_len..];
            if !rem.is_empty() {
                let mut pad = [0u8; 16];
                pad[..rem.len()].copy_from_slice(rem);
                // SAFETY: Caller verified PCLMULQDQ + SSSE3.
                unsafe {
                    ghash_blocks(
                        y.as_mut_ptr(),
                        self.h_pow.as_ptr(),
                        pad.as_ptr(),
                        16,
                        BSWAP128.0.as_ptr(),
                    );
                }
            }
        }

        unsafe fn compute_tag(&self, nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
            let mut y = [0u8; 16];
            // SAFETY: Caller verified AES-NI + PCLMULQDQ + SSSE3 + SSE4.1.
            unsafe {
                self.ghash_update(&mut y, aad);
                self.ghash_update(&mut y, ct);
                let mut len_block = [0u8; 16];
                len_block[0..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
                len_block[8..16].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
                ghash_blocks(
                    y.as_mut_ptr(),
                    self.h_pow.as_ptr(),
                    len_block.as_ptr(),
                    16,
                    BSWAP128.0.as_ptr(),
                );
            }
            y.reverse();

            let mut j0 = [0u8; 16];
            j0[..12].copy_from_slice(nonce);
            j0[15] = 1;
            // SAFETY: Caller verified AES-NI.
            unsafe { aes128_ecb_block(self.rk.as_ptr(), j0.as_mut_ptr()) };

            for i in 0..16 {
                y[i] ^= j0[i];
            }
            y
        }

        /// # Safety
        ///
        /// Caller must have verified `aes`, `pclmulqdq`, `ssse3`, and `sse4.1`.
        pub unsafe fn encrypt_in_place_detached(
            &self,
            nonce: &[u8; 12],
            aad: &[u8],
            buf: &mut [u8],
        ) -> [u8; 16] {
            // SAFETY: Caller verified target features.
            unsafe {
                self.ctr32_xor_in_place(nonce, buf);
                self.compute_tag(nonce, aad, buf)
            }
        }

        /// # Safety
        ///
        /// Caller must have verified `aes`, `pclmulqdq`, `ssse3`, and `sse4.1`.
        pub unsafe fn decrypt_in_place_detached(
            &self,
            nonce: &[u8; 12],
            aad: &[u8],
            buf: &mut [u8],
            tag: &[u8; 16],
        ) -> bool {
            // SAFETY: Caller verified target features.
            unsafe {
                let expected = self.compute_tag(nonce, aad, buf);
                if !ct_eq_16(&expected, tag) {
                    return false;
                }
                self.ctr32_xor_in_place(nonce, buf);
                true
            }
        }
    }

    #[repr(C, align(16))]
    pub struct X86Aes128Ecb {
        rk: [[u8; 16]; 11],
    }

    impl Drop for X86Aes128Ecb {
        fn drop(&mut self) {
            for k in &mut self.rk {
                k.zeroize();
            }
        }
    }

    impl X86Aes128Ecb {
        /// # Safety
        ///
        /// Caller must have verified `aes` and `sse4.1`.
        pub unsafe fn new(key: &[u8; 16]) -> Self {
            let mut rk = [[0u8; 16]; 11];
            // SAFETY: Caller verified AES-NI.
            unsafe { aes128_expand_key(key.as_ptr(), rk.as_mut_ptr()) };
            Self { rk }
        }

        /// # Safety
        ///
        /// Caller must have verified `aes`.
        pub unsafe fn encrypt_block(&self, mut block: [u8; 16]) -> [u8; 16] {
            // SAFETY: Caller verified AES-NI.
            unsafe { aes128_ecb_block(self.rk.as_ptr(), block.as_mut_ptr()) };
            block
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm_aes_gcm {
    use core::arch::aarch64::*;

    use zeroize::Zeroize as _;

    use super::{aes128_expand_key_fips197, ct_eq_16, mulx_polyval};

    #[repr(C, align(16))]
    pub struct ArmAes128Gcm {
        rk: [[u8; 16]; 11],
        h_pow: [[u8; 16]; 4],
    }

    impl Drop for ArmAes128Gcm {
        fn drop(&mut self) {
            for k in &mut self.rk {
                k.zeroize();
            }
            for h in &mut self.h_pow {
                h.zeroize();
            }
        }
    }

    #[inline]
    #[allow(unused_unsafe)]
    unsafe fn bswap128(v: uint8x16_t) -> uint8x16_t {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let r = vrev64q_u8(v);
            vextq_u8::<8>(r, r)
        }
    }

    #[inline(always)]
    unsafe fn load_rk(rk: &[[u8; 16]; 11]) -> [uint8x16_t; 11] {
        // SAFETY: `rk` holds 11 contiguous 16-byte round keys.
        unsafe {
            [
                vld1q_u8(rk[0].as_ptr()),
                vld1q_u8(rk[1].as_ptr()),
                vld1q_u8(rk[2].as_ptr()),
                vld1q_u8(rk[3].as_ptr()),
                vld1q_u8(rk[4].as_ptr()),
                vld1q_u8(rk[5].as_ptr()),
                vld1q_u8(rk[6].as_ptr()),
                vld1q_u8(rk[7].as_ptr()),
                vld1q_u8(rk[8].as_ptr()),
                vld1q_u8(rk[9].as_ptr()),
                vld1q_u8(rk[10].as_ptr()),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn aes128_encrypt_block(mut s: uint8x16_t, rk: &[uint8x16_t; 11]) -> uint8x16_t {
        // SAFETY: ARMv8 AES target feature enabled on this function.
        unsafe {
            s = vaesmcq_u8(vaeseq_u8(s, rk[0]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[1]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[2]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[3]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[4]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[5]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[6]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[7]));
            s = vaesmcq_u8(vaeseq_u8(s, rk[8]));
            veorq_u8(vaeseq_u8(s, rk[9]), rk[10])
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn pmull_lo(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let a0 = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(a));
            let b0 = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(b));
            vreinterpretq_u8_p128(vmull_p64(a0, b0))
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn pmull_hi(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let a1 = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(a));
            let b1 = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(b));
            vreinterpretq_u8_p128(vmull_p64(a1, b1))
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn pmull_karatsuba(
        x: uint8x16_t,
        y: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let m = pmull_lo(
                veorq_u8(x, vextq_u8::<8>(x, x)),
                veorq_u8(y, vextq_u8::<8>(y, y)),
            );
            let h = pmull_hi(x, y);
            let l = pmull_lo(x, y);
            (l, m, h)
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn polyval_reduce(l: uint8x16_t, m: uint8x16_t, h: uint8x16_t) -> uint8x16_t {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let t0 = veorq_u8(m, vextq_u8::<8>(l, h));
            let t1 = veorq_u8(h, l);
            let t = veorq_u8(t0, t1);
            let x01 = vextq_u8::<8>(vextq_u8::<8>(l, l), t);
            let x23 = vextq_u8::<8>(t, vextq_u8::<8>(h, h));

            let poly = vreinterpretq_u8_p128(
                (1u128 << 127)
                    | (1u128 << 126)
                    | (1u128 << 121)
                    | (1u128 << 63)
                    | (1u128 << 62)
                    | (1u128 << 57),
            );
            let a = pmull_lo(x01, poly);
            let b = veorq_u8(x01, vextq_u8::<8>(a, a));
            let c = pmull_hi(b, poly);
            veorq_u8(x23, veorq_u8(c, b))
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(unused_unsafe)]
    unsafe fn polyval_mul(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let (l, m, h) = pmull_karatsuba(a, b);
            polyval_reduce(l, m, h)
        }
    }

    #[target_feature(enable = "aes")]
    unsafe fn init_arm(key: &[u8; 16]) -> ArmAes128Gcm {
        let rk_bytes = aes128_expand_key_fips197(key);
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let rk = load_rk(&rk_bytes);
            let h_block = aes128_encrypt_block(vdupq_n_u8(0), &rk);
            let mut h_bytes = [0u8; 16];
            vst1q_u8(h_bytes.as_mut_ptr(), h_block);
            h_bytes.reverse();
            let h1_bytes = mulx_polyval(h_bytes);
            h_bytes.zeroize();

            let h1 = vld1q_u8(h1_bytes.as_ptr());
            let h2 = polyval_mul(h1, h1);
            let h3 = polyval_mul(h2, h1);
            let h4 = polyval_mul(h2, h2);

            let mut h_pow = [[0u8; 16]; 4];
            vst1q_u8(h_pow[0].as_mut_ptr(), h1);
            vst1q_u8(h_pow[1].as_mut_ptr(), h2);
            vst1q_u8(h_pow[2].as_mut_ptr(), h3);
            vst1q_u8(h_pow[3].as_mut_ptr(), h4);

            ArmAes128Gcm {
                rk: rk_bytes,
                h_pow,
            }
        }
    }

    #[target_feature(enable = "aes")]
    unsafe fn ghash_update_slice(
        mut y: uint8x16_t,
        h_pow: &[uint8x16_t; 4],
        data: &[u8],
    ) -> uint8x16_t {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let (chunks64, tail) = data.as_chunks::<64>();
            for chunk in chunks64 {
                let p = chunk.as_ptr();
                let x0 = veorq_u8(y, bswap128(vld1q_u8(p)));
                let x1 = bswap128(vld1q_u8(p.add(16)));
                let x2 = bswap128(vld1q_u8(p.add(32)));
                let x3 = bswap128(vld1q_u8(p.add(48)));

                let (l0, m0, h0) = pmull_karatsuba(x0, h_pow[3]);
                let (l1, m1, h1) = pmull_karatsuba(x1, h_pow[2]);
                let (l2, m2, h2) = pmull_karatsuba(x2, h_pow[1]);
                let (l3, m3, h3) = pmull_karatsuba(x3, h_pow[0]);

                let l = veorq_u8(veorq_u8(l0, l1), veorq_u8(l2, l3));
                let m = veorq_u8(veorq_u8(m0, m1), veorq_u8(m2, m3));
                let h = veorq_u8(veorq_u8(h0, h1), veorq_u8(h2, h3));
                y = polyval_reduce(l, m, h);
            }

            let (chunks16, rem) = tail.as_chunks::<16>();
            for chunk in chunks16 {
                let x = bswap128(vld1q_u8(chunk.as_ptr()));
                y = polyval_mul(veorq_u8(y, x), h_pow[0]);
            }

            if !rem.is_empty() {
                let mut pad = [0u8; 16];
                pad[..rem.len()].copy_from_slice(rem);
                let x = bswap128(vld1q_u8(pad.as_ptr()));
                y = polyval_mul(veorq_u8(y, x), h_pow[0]);
            }
            y
        }
    }

    #[target_feature(enable = "aes")]
    unsafe fn ctr32_xor_in_place(rk: &[uint8x16_t; 11], nonce: &[u8; 12], buf: &mut [u8]) {
        // SAFETY: ARMv8 AES target feature enabled on this function.
        unsafe {
            let mut j = [0u8; 16];
            j[..12].copy_from_slice(nonce);
            let mut ctr: u32 = 2;

            let (chunks64, tail) = buf.as_chunks_mut::<64>();
            for chunk in chunks64 {
                let mut b0 = j;
                let mut b1 = j;
                let mut b2 = j;
                let mut b3 = j;
                b0[12..16].copy_from_slice(&ctr.to_be_bytes());
                b1[12..16].copy_from_slice(&ctr.wrapping_add(1).to_be_bytes());
                b2[12..16].copy_from_slice(&ctr.wrapping_add(2).to_be_bytes());
                b3[12..16].copy_from_slice(&ctr.wrapping_add(3).to_be_bytes());
                ctr = ctr.wrapping_add(4);

                let mut s0 = vld1q_u8(b0.as_ptr());
                let mut s1 = vld1q_u8(b1.as_ptr());
                let mut s2 = vld1q_u8(b2.as_ptr());
                let mut s3 = vld1q_u8(b3.as_ptr());

                for &k in &rk[0..9] {
                    s0 = vaesmcq_u8(vaeseq_u8(s0, k));
                    s1 = vaesmcq_u8(vaeseq_u8(s1, k));
                    s2 = vaesmcq_u8(vaeseq_u8(s2, k));
                    s3 = vaesmcq_u8(vaeseq_u8(s3, k));
                }
                s0 = veorq_u8(vaeseq_u8(s0, rk[9]), rk[10]);
                s1 = veorq_u8(vaeseq_u8(s1, rk[9]), rk[10]);
                s2 = veorq_u8(vaeseq_u8(s2, rk[9]), rk[10]);
                s3 = veorq_u8(vaeseq_u8(s3, rk[9]), rk[10]);

                let p = chunk.as_mut_ptr();
                vst1q_u8(p, veorq_u8(vld1q_u8(p), s0));
                vst1q_u8(p.add(16), veorq_u8(vld1q_u8(p.add(16)), s1));
                vst1q_u8(p.add(32), veorq_u8(vld1q_u8(p.add(32)), s2));
                vst1q_u8(p.add(48), veorq_u8(vld1q_u8(p.add(48)), s3));
            }

            let (chunks16, rem) = tail.as_chunks_mut::<16>();
            for chunk in chunks16 {
                j[12..16].copy_from_slice(&ctr.to_be_bytes());
                ctr = ctr.wrapping_add(1);
                let ks = aes128_encrypt_block(vld1q_u8(j.as_ptr()), rk);
                let p = chunk.as_mut_ptr();
                vst1q_u8(p, veorq_u8(vld1q_u8(p), ks));
            }

            if !rem.is_empty() {
                j[12..16].copy_from_slice(&ctr.to_be_bytes());
                let ks = aes128_encrypt_block(vld1q_u8(j.as_ptr()), rk);
                let mut ks_bytes = [0u8; 16];
                vst1q_u8(ks_bytes.as_mut_ptr(), ks);
                for (b, k) in rem.iter_mut().zip(ks_bytes.iter()) {
                    *b ^= *k;
                }
            }
        }
    }

    #[target_feature(enable = "aes")]
    unsafe fn compute_tag(
        rk: &[uint8x16_t; 11],
        h_pow_bytes: &[[u8; 16]; 4],
        nonce: &[u8; 12],
        aad: &[u8],
        ct: &[u8],
    ) -> [u8; 16] {
        // SAFETY: ARMv8 AES+PMULL target feature enabled on this function.
        unsafe {
            let h_pow = [
                vld1q_u8(h_pow_bytes[0].as_ptr()),
                vld1q_u8(h_pow_bytes[1].as_ptr()),
                vld1q_u8(h_pow_bytes[2].as_ptr()),
                vld1q_u8(h_pow_bytes[3].as_ptr()),
            ];
            let mut y = ghash_update_slice(vdupq_n_u8(0), &h_pow, aad);
            y = ghash_update_slice(y, &h_pow, ct);

            let mut len_block = [0u8; 16];
            len_block[0..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
            len_block[8..16].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
            let len_x = bswap128(vld1q_u8(len_block.as_ptr()));
            y = polyval_mul(veorq_u8(y, len_x), h_pow[0]);
            let ghash = bswap128(y);

            let mut j0 = [0u8; 16];
            j0[..12].copy_from_slice(nonce);
            j0[15] = 1;
            let mask = aes128_encrypt_block(vld1q_u8(j0.as_ptr()), rk);
            let tag_v = veorq_u8(ghash, mask);

            let mut tag = [0u8; 16];
            vst1q_u8(tag.as_mut_ptr(), tag_v);
            tag
        }
    }

    impl ArmAes128Gcm {
        /// # Safety
        ///
        /// Caller must have verified ARMv8 `AES` and `PMULL` in `ID_AA64ISAR0_EL1`.
        pub unsafe fn new(key: &[u8; 16]) -> Self {
            // SAFETY: Caller verified target features.
            unsafe { init_arm(key) }
        }

        /// # Safety
        ///
        /// Caller must have verified ARMv8 `AES` and `PMULL`.
        pub unsafe fn encrypt_in_place_detached(
            &self,
            nonce: &[u8; 12],
            aad: &[u8],
            buf: &mut [u8],
        ) -> [u8; 16] {
            // SAFETY: Caller verified target features.
            unsafe {
                let rk = load_rk(&self.rk);
                ctr32_xor_in_place(&rk, nonce, buf);
                compute_tag(&rk, &self.h_pow, nonce, aad, buf)
            }
        }

        /// # Safety
        ///
        /// Caller must have verified ARMv8 `AES` and `PMULL`.
        pub unsafe fn decrypt_in_place_detached(
            &self,
            nonce: &[u8; 12],
            aad: &[u8],
            buf: &mut [u8],
            tag: &[u8; 16],
        ) -> bool {
            // SAFETY: Caller verified target features.
            unsafe {
                let rk = load_rk(&self.rk);
                let expected = compute_tag(&rk, &self.h_pow, nonce, aad, buf);
                if !ct_eq_16(&expected, tag) {
                    return false;
                }
                ctr32_xor_in_place(&rk, nonce, buf);
                true
            }
        }
    }

    #[repr(C, align(16))]
    pub struct ArmAes128Ecb {
        rk: [[u8; 16]; 11],
    }

    impl Drop for ArmAes128Ecb {
        fn drop(&mut self) {
            for k in &mut self.rk {
                k.zeroize();
            }
        }
    }

    impl ArmAes128Ecb {
        /// # Safety
        ///
        /// Caller must have verified ARMv8 `AES` in `ID_AA64ISAR0_EL1`.
        pub unsafe fn new(key: &[u8; 16]) -> Self {
            Self {
                rk: aes128_expand_key_fips197(key),
            }
        }

        /// # Safety
        ///
        /// Caller must have verified ARMv8 `AES`.
        pub unsafe fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
            // SAFETY: Caller verified ARMv8 AES.
            unsafe {
                let rk = load_rk(&self.rk);
                let out_v = aes128_encrypt_block(vld1q_u8(block.as_ptr()), &rk);
                let mut out = [0u8; 16];
                vst1q_u8(out.as_mut_ptr(), out_v);
                out
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum Aes128GcmInner {
    #[cfg(target_arch = "x86_64")]
    X86(x86_aes_gcm::X86Aes128Gcm),
    #[cfg(target_arch = "aarch64")]
    Arm(arm_aes_gcm::ArmAes128Gcm),
    Soft(alloc::boxed::Box<SoftAes128Gcm>),
}

/// Runtime-dispatched hardware-accelerated AES-128-GCM AEAD.
pub struct HwAes128Gcm {
    inner: Aes128GcmInner,
}

impl fmt::Debug for HwAes128Gcm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwAes128Gcm")
            .field("hw", &self.is_hardware())
            .finish()
    }
}

impl HwAes128Gcm {
    /// Initializes an AES-128-GCM instance, selecting hardware AES-NI+PCLMULQDQ
    /// (`x86_64`) or ARMv8 AES+PMULL (`aarch64`) when supported by the CPU.
    pub fn new(key: &[u8; 16]) -> Self {
        let caps = metal_crypto_features();
        #[cfg(target_arch = "x86_64")]
        if caps.has_hw_aes_gcm() && caps.sse41 {
            // SAFETY: Verified `aes + pclmulqdq + ssse3 + sse4.1` via `CPUID`.
            return Self {
                inner: Aes128GcmInner::X86(unsafe { x86_aes_gcm::X86Aes128Gcm::new(key) }),
            };
        }
        #[cfg(target_arch = "aarch64")]
        if caps.has_hw_aes_gcm() {
            // SAFETY: Verified ARMv8 `AES + PMULL` via `ID_AA64ISAR0_EL1`.
            return Self {
                inner: Aes128GcmInner::Arm(unsafe { arm_aes_gcm::ArmAes128Gcm::new(key) }),
            };
        }
        let _ = caps;
        Self {
            inner: Aes128GcmInner::Soft(alloc::boxed::Box::new(SoftAes128Gcm::new(key))),
        }
    }

    /// Returns `true` if the active CPU supports this crate's hardware
    /// AES-128-GCM path (`AES-NI + PCLMULQDQ + SSSE3 + SSE4.1` on `x86_64`, or
    /// ARMv8 `AES + PMULL` on `aarch64`).
    #[inline]
    pub fn is_hardware_supported() -> bool {
        let caps = metal_crypto_features();
        #[cfg(target_arch = "x86_64")]
        {
            caps.has_hw_aes_gcm() && caps.sse41
        }
        #[cfg(target_arch = "aarch64")]
        {
            caps.has_hw_aes_gcm()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = caps;
            false
        }
    }

    /// Returns `true` if this instance uses hardware AES + carry-less multiply.
    #[inline]
    pub fn is_hardware(&self) -> bool {
        !matches!(self.inner, Aes128GcmInner::Soft(_))
    }

    /// Encrypts `buf` in place and returns the 16-byte GCM authentication tag.
    pub fn encrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
    ) -> [u8; 16] {
        match &self.inner {
            #[cfg(target_arch = "x86_64")]
            Aes128GcmInner::X86(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.encrypt_in_place_detached(nonce, aad, buf) }
            }
            #[cfg(target_arch = "aarch64")]
            Aes128GcmInner::Arm(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.encrypt_in_place_detached(nonce, aad, buf) }
            }
            Aes128GcmInner::Soft(sw) => sw.encrypt_in_place_detached(nonce, aad, buf),
        }
    }

    /// Verifies `tag` in constant time and decrypts `buf` in place if authentic.
    ///
    /// Returns `false` without decrypting `buf` if authentication fails.
    pub fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        match &self.inner {
            #[cfg(target_arch = "x86_64")]
            Aes128GcmInner::X86(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.decrypt_in_place_detached(nonce, aad, buf, tag) }
            }
            #[cfg(target_arch = "aarch64")]
            Aes128GcmInner::Arm(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.decrypt_in_place_detached(nonce, aad, buf, tag) }
            }
            Aes128GcmInner::Soft(sw) => sw.decrypt_in_place_detached(nonce, aad, buf, tag),
        }
    }
}

enum Aes128EcbInner {
    #[cfg(target_arch = "x86_64")]
    X86(x86_aes_gcm::X86Aes128Ecb),
    #[cfg(target_arch = "aarch64")]
    Arm(arm_aes_gcm::ArmAes128Ecb),
    Soft([[u8; 16]; 11]),
}

impl Drop for Aes128EcbInner {
    fn drop(&mut self) {
        if let Self::Soft(rk) = self {
            for k in rk {
                k.zeroize();
            }
        }
    }
}

/// Runtime-dispatched hardware-accelerated single-block AES-128-ECB cipher
/// used for RFC 9001 §5.4.3 QUIC Header Protection masking.
pub struct HwAes128Ecb {
    inner: Aes128EcbInner,
}

impl fmt::Debug for HwAes128Ecb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwAes128Ecb")
            .field("hw", &self.is_hardware())
            .finish()
    }
}

impl HwAes128Ecb {
    /// Initializes an AES-128-ECB instance, selecting hardware AES-NI (`x86_64`)
    /// or ARMv8 `AESE`/`AESMC` (`aarch64`) when supported by the CPU.
    pub fn new(key: &[u8; 16]) -> Self {
        let caps = metal_crypto_features();
        #[cfg(target_arch = "x86_64")]
        if caps.aes_ni && caps.sse41 {
            // SAFETY: Verified `aes + sse4.1` via `CPUID`.
            return Self {
                inner: Aes128EcbInner::X86(unsafe { x86_aes_gcm::X86Aes128Ecb::new(key) }),
            };
        }
        #[cfg(target_arch = "aarch64")]
        if caps.arm_aes {
            // SAFETY: Verified ARMv8 `AES` via `ID_AA64ISAR0_EL1`.
            return Self {
                inner: Aes128EcbInner::Arm(unsafe { arm_aes_gcm::ArmAes128Ecb::new(key) }),
            };
        }
        let _ = caps;
        Self {
            inner: Aes128EcbInner::Soft(aes128_expand_key_fips197(key)),
        }
    }

    /// Returns `true` if this instance uses hardware AES instructions.
    #[inline]
    pub fn is_hardware(&self) -> bool {
        !matches!(self.inner, Aes128EcbInner::Soft(_))
    }

    /// Encrypts a single 16-byte block under AES-128-ECB.
    #[inline]
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        match &self.inner {
            #[cfg(target_arch = "x86_64")]
            Aes128EcbInner::X86(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.encrypt_block(block) }
            }
            #[cfg(target_arch = "aarch64")]
            Aes128EcbInner::Arm(hw) => {
                // SAFETY: Construction verified CPU features.
                unsafe { hw.encrypt_block(block) }
            }
            Aes128EcbInner::Soft(rk) => SoftAes128Gcm::encrypt_block(rk, block),
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD-accelerated RFC 8439 ChaCha20-Poly1305
// ---------------------------------------------------------------------------

const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646E, 0x7962_2D32, 0x6B20_6574];

/// Constant-time 64-bit radix-2^44 RFC 8439 Poly1305 authenticator (Donna-64).
struct Poly1305 {
    r0: u64,
    r1: u64,
    r2: u64,
    s1: u64,
    s2: u64,
    h0: u64,
    h1: u64,
    h2: u64,
    pad0: u64,
    pad1: u64,
}

impl Poly1305 {
    #[inline]
    fn new(key: &[u8; 32]) -> Self {
        let t0 = u64::from_le_bytes([
            key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        ]);
        let t1 = u64::from_le_bytes([
            key[8], key[9], key[10], key[11], key[12], key[13], key[14], key[15],
        ]);

        // Clamp `r` per RFC 8439 §2.5 and split into radix-2^44 limbs.
        let r0 = t0 & 0x0FFC_0FFF_FFFF;
        let r1 = ((t0 >> 44) | (t1 << 20)) & 0x0FFF_FFC0_FFFF;
        let r2 = (t1 >> 24) & 0x000F_FFFF_FC0F;

        let pad0 = u64::from_le_bytes([
            key[16], key[17], key[18], key[19], key[20], key[21], key[22], key[23],
        ]);
        let pad1 = u64::from_le_bytes([
            key[24], key[25], key[26], key[27], key[28], key[29], key[30], key[31],
        ]);

        Self {
            r0,
            r1,
            r2,
            s1: r1 * 20,
            s2: r2 * 20,
            h0: 0,
            h1: 0,
            h2: 0,
            pad0,
            pad1,
        }
    }

    #[inline(always)]
    fn block(&mut self, msg: &[u8; 16], hibit: u64) {
        let t0 = u64::from_le_bytes([
            msg[0], msg[1], msg[2], msg[3], msg[4], msg[5], msg[6], msg[7],
        ]);
        let t1 = u64::from_le_bytes([
            msg[8], msg[9], msg[10], msg[11], msg[12], msg[13], msg[14], msg[15],
        ]);

        let h0 = self.h0 + (t0 & 0x0FFF_FFFF_FFFF);
        let h1 = self.h1 + (((t0 >> 44) | (t1 << 20)) & 0x0FFF_FFFF_FFFF);
        let h2 = self.h2 + ((t1 >> 24) | hibit);

        let r0 = u128::from(self.r0);
        let r1 = u128::from(self.r1);
        let r2 = u128::from(self.r2);
        let s1 = u128::from(self.s1);
        let s2 = u128::from(self.s2);

        let d0 = u128::from(h0) * r0 + u128::from(h1) * s2 + u128::from(h2) * s1;
        let mut d1 = u128::from(h0) * r1 + u128::from(h1) * r0 + u128::from(h2) * s2;
        let mut d2 = u128::from(h0) * r2 + u128::from(h1) * r1 + u128::from(h2) * r0;

        let mut c = (d0 >> 44) as u64;
        self.h0 = (d0 as u64) & 0x0FFF_FFFF_FFFF;
        d1 += u128::from(c);
        c = (d1 >> 44) as u64;
        self.h1 = (d1 as u64) & 0x0FFF_FFFF_FFFF;
        d2 += u128::from(c);
        c = (d2 >> 42) as u64;
        self.h2 = (d2 as u64) & 0x03FF_FFFF_FFFF;

        self.h0 += c * 5;
        c = self.h0 >> 44;
        self.h0 &= 0x0FFF_FFFF_FFFF;
        self.h1 += c;
    }

    fn update_padded(&mut self, data: &[u8]) {
        let (chunks, rem) = data.as_chunks::<16>();
        for chunk in chunks {
            self.block(chunk, 1 << 40);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 16];
            pad[..rem.len()].copy_from_slice(rem);
            self.block(&pad, 1 << 40);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let mut c = self.h1 >> 44;
        self.h1 &= 0x0FFF_FFFF_FFFF;
        self.h2 += c;
        c = self.h2 >> 42;
        self.h2 &= 0x03FF_FFFF_FFFF;
        self.h0 += c * 5;
        c = self.h0 >> 44;
        self.h0 &= 0x0FFF_FFFF_FFFF;
        self.h1 += c;
        c = self.h1 >> 44;
        self.h1 &= 0x0FFF_FFFF_FFFF;
        self.h2 += c;
        c = self.h2 >> 42;
        self.h2 &= 0x03FF_FFFF_FFFF;
        self.h0 += c * 5;
        c = self.h0 >> 44;
        self.h0 &= 0x0FFF_FFFF_FFFF;
        self.h1 += c;

        // Compute `h + 5 - 2^130` to conditionally reduce mod `2^130 - 5`.
        let mut g0 = self.h0 + 5;
        c = g0 >> 44;
        g0 &= 0x0FFF_FFFF_FFFF;
        let mut g1 = self.h1 + c;
        c = g1 >> 44;
        g1 &= 0x0FFF_FFFF_FFFF;
        let g2 = (self.h2 + c).wrapping_sub(1 << 42);

        let mask = (g2 >> 63).wrapping_sub(1);
        g0 &= mask;
        g1 &= mask;
        let g2 = g2 & mask;
        let inv_mask = !mask;
        self.h0 = (self.h0 & inv_mask) | g0;
        self.h1 = (self.h1 & inv_mask) | g1;
        self.h2 = (self.h2 & inv_mask) | g2;

        // Convert 44/44/42-bit limbs to two 64-bit words and add `pad` mod 2^128.
        let f0 = u128::from(self.h0 | (self.h1 << 44)) + u128::from(self.pad0);
        let f1 = u128::from((self.h1 >> 20) | (self.h2 << 24)) + u128::from(self.pad1) + (f0 >> 64);

        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&(f0 as u64).to_le_bytes());
        out[8..16].copy_from_slice(&(f1 as u64).to_le_bytes());
        out
    }
}

#[inline]
fn chacha20_block_soft(key: &[u32; 8], ctr: u32, nonce: &[u32; 3]) -> [u8; 64] {
    let init = [
        CHACHA_CONSTANTS[0],
        CHACHA_CONSTANTS[1],
        CHACHA_CONSTANTS[2],
        CHACHA_CONSTANTS[3],
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        key[6],
        key[7],
        ctr,
        nonce[0],
        nonce[1],
        nonce[2],
    ];
    let mut x = init;

    macro_rules! qr {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(16);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(12);
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(8);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(7);
        };
    }

    for _ in 0..10 {
        qr!(0, 4, 8, 12);
        qr!(1, 5, 9, 13);
        qr!(2, 6, 10, 14);
        qr!(3, 7, 11, 15);
        qr!(0, 5, 10, 15);
        qr!(1, 6, 11, 12);
        qr!(2, 7, 8, 13);
        qr!(3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let w = x[i].wrapping_add(init[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod x86_chacha {
    use core::arch::naked_asm;

    use super::{CHACHA_CONSTANTS, chacha20_block_soft};

    #[repr(C, align(32))]
    struct ChaChaConsts {
        sigma: [u32; 4],
        _pad: [u32; 4],
        rot16: [u8; 32],
        rot8: [u8; 32],
    }

    static CONSTS: ChaChaConsts = ChaChaConsts {
        sigma: CHACHA_CONSTANTS,
        _pad: [0; 4],
        rot16: [
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11,
            8, 9, 14, 15, 12, 13,
        ],
        rot8: [
            3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9,
            10, 15, 12, 13, 14,
        ],
    };

    /// 4-block (256-byte) parallel AVX2 ChaCha20 XOR (`rdi=key`, `rsi=nonce`,
    /// `edx=ctr`, `rcx=buf`, `r8=chunks256`, `r9=CONSTS`).
    ///
    /// Allocates 64 bytes on stack (zero red zone!) for lane setup and ends
    /// with `vzeroupper` to avoid AVX-SSE transition penalties.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn chacha20_avx2_chunks256(
        _key: *const u32,
        _nonce: *const u32,
        _ctr: u32,
        _buf: *mut u8,
        _chunks256: usize,
        _consts: *const ChaChaConsts,
    ) {
        naked_asm!(
            "test r8, r8",
            "jz 9f",
            "sub rsp, 64",
            "vbroadcasti128 ymm8, [r9 + 0]",
            "vbroadcasti128 ymm9, [rdi]",
            "vbroadcasti128 ymm10, [rdi + 16]",
            "vmovdqu ymm13, [r9 + 32]",
            "vmovdqu ymm14, [r9 + 64]",
            // Pre-populate 4 nonce lanes in stack scratch `[rsp + 0..64]`.
            "mov r10d, [rsi]",
            "mov r11d, [rsi + 4]",
            "mov eax, [rsi + 8]",
            "mov [rsp + 4],  r10d",
            "mov [rsp + 8],  r11d",
            "mov [rsp + 12], eax",
            "mov [rsp + 20], r10d",
            "mov [rsp + 24], r11d",
            "mov [rsp + 28], eax",
            "mov [rsp + 36], r10d",
            "mov [rsp + 40], r11d",
            "mov [rsp + 44], eax",
            "mov [rsp + 52], r10d",
            "mov [rsp + 56], r11d",
            "mov [rsp + 60], eax",
            "2:",
            "mov [rsp + 0], edx",
            "lea eax, [edx + 1]",
            "mov [rsp + 16], eax",
            "lea eax, [edx + 2]",
            "mov [rsp + 32], eax",
            "lea eax, [edx + 3]",
            "mov [rsp + 48], eax",
            "add edx, 4",
            "vmovdqu ymm11, [rsp]",
            "vmovdqu ymm12, [rsp + 32]",
            "vmovdqa ymm0, ymm8",
            "vmovdqa ymm1, ymm9",
            "vmovdqa ymm2, ymm10",
            "vmovdqa ymm3, ymm11",
            "vmovdqa ymm4, ymm8",
            "vmovdqa ymm5, ymm9",
            "vmovdqa ymm6, ymm10",
            "vmovdqa ymm7, ymm12",
            "mov eax, 10",
            "3:",
            // Column round (a=ymm0..3, b=ymm4..7)
            "vpaddd ymm0, ymm0, ymm1",
            "vpxor ymm3, ymm3, ymm0",
            "vpshufb ymm3, ymm3, ymm13",
            "vpaddd ymm4, ymm4, ymm5",
            "vpxor ymm7, ymm7, ymm4",
            "vpshufb ymm7, ymm7, ymm13",
            "vpaddd ymm2, ymm2, ymm3",
            "vpxor ymm1, ymm1, ymm2",
            "vpslld ymm15, ymm1, 12",
            "vpsrld ymm1, ymm1, 20",
            "vpxor ymm1, ymm1, ymm15",
            "vpaddd ymm6, ymm6, ymm7",
            "vpxor ymm5, ymm5, ymm6",
            "vpslld ymm15, ymm5, 12",
            "vpsrld ymm5, ymm5, 20",
            "vpxor ymm5, ymm5, ymm15",
            "vpaddd ymm0, ymm0, ymm1",
            "vpxor ymm3, ymm3, ymm0",
            "vpshufb ymm3, ymm3, ymm14",
            "vpaddd ymm4, ymm4, ymm5",
            "vpxor ymm7, ymm7, ymm4",
            "vpshufb ymm7, ymm7, ymm14",
            "vpaddd ymm2, ymm2, ymm3",
            "vpxor ymm1, ymm1, ymm2",
            "vpslld ymm15, ymm1, 7",
            "vpsrld ymm1, ymm1, 25",
            "vpxor ymm1, ymm1, ymm15",
            "vpaddd ymm6, ymm6, ymm7",
            "vpxor ymm5, ymm5, ymm6",
            "vpslld ymm15, ymm5, 7",
            "vpsrld ymm5, ymm5, 25",
            "vpxor ymm5, ymm5, ymm15",
            // Align diagonals
            "vpshufd ymm1, ymm1, 0x39",
            "vpshufd ymm2, ymm2, 0x4E",
            "vpshufd ymm3, ymm3, 0x93",
            "vpshufd ymm5, ymm5, 0x39",
            "vpshufd ymm6, ymm6, 0x4E",
            "vpshufd ymm7, ymm7, 0x93",
            // Diagonal round
            "vpaddd ymm0, ymm0, ymm1",
            "vpxor ymm3, ymm3, ymm0",
            "vpshufb ymm3, ymm3, ymm13",
            "vpaddd ymm4, ymm4, ymm5",
            "vpxor ymm7, ymm7, ymm4",
            "vpshufb ymm7, ymm7, ymm13",
            "vpaddd ymm2, ymm2, ymm3",
            "vpxor ymm1, ymm1, ymm2",
            "vpslld ymm15, ymm1, 12",
            "vpsrld ymm1, ymm1, 20",
            "vpxor ymm1, ymm1, ymm15",
            "vpaddd ymm6, ymm6, ymm7",
            "vpxor ymm5, ymm5, ymm6",
            "vpslld ymm15, ymm5, 12",
            "vpsrld ymm5, ymm5, 20",
            "vpxor ymm5, ymm5, ymm15",
            "vpaddd ymm0, ymm0, ymm1",
            "vpxor ymm3, ymm3, ymm0",
            "vpshufb ymm3, ymm3, ymm14",
            "vpaddd ymm4, ymm4, ymm5",
            "vpxor ymm7, ymm7, ymm4",
            "vpshufb ymm7, ymm7, ymm14",
            "vpaddd ymm2, ymm2, ymm3",
            "vpxor ymm1, ymm1, ymm2",
            "vpslld ymm15, ymm1, 7",
            "vpsrld ymm1, ymm1, 25",
            "vpxor ymm1, ymm1, ymm15",
            "vpaddd ymm6, ymm6, ymm7",
            "vpxor ymm5, ymm5, ymm6",
            "vpslld ymm15, ymm5, 7",
            "vpsrld ymm5, ymm5, 25",
            "vpxor ymm5, ymm5, ymm15",
            // Unalign diagonals
            "vpshufd ymm1, ymm1, 0x93",
            "vpshufd ymm2, ymm2, 0x4E",
            "vpshufd ymm3, ymm3, 0x39",
            "vpshufd ymm5, ymm5, 0x93",
            "vpshufd ymm6, ymm6, 0x4E",
            "vpshufd ymm7, ymm7, 0x39",
            "dec eax",
            "jnz 3b",
            // Add initial state
            "vpaddd ymm0, ymm0, ymm8",
            "vpaddd ymm1, ymm1, ymm9",
            "vpaddd ymm2, ymm2, ymm10",
            "vpaddd ymm3, ymm3, ymm11",
            "vpaddd ymm4, ymm4, ymm8",
            "vpaddd ymm5, ymm5, ymm9",
            "vpaddd ymm6, ymm6, ymm10",
            "vpaddd ymm7, ymm7, ymm12",
            // XOR Block 0 (low 128-bit lanes of ymm0..3)
            "vpxor xmm15, xmm0, [rcx + 0]",
            "vmovdqu [rcx + 0],   xmm15",
            "vpxor xmm15, xmm1, [rcx + 16]",
            "vmovdqu [rcx + 16],  xmm15",
            "vpxor xmm15, xmm2, [rcx + 32]",
            "vmovdqu [rcx + 32],  xmm15",
            "vpxor xmm15, xmm3, [rcx + 48]",
            "vmovdqu [rcx + 48],  xmm15",
            // XOR Block 1 (high 128-bit lanes of ymm0..3)
            "vextracti128 xmm15, ymm0, 1",
            "vpxor xmm15, xmm15, [rcx + 64]",
            "vmovdqu [rcx + 64],  xmm15",
            "vextracti128 xmm15, ymm1, 1",
            "vpxor xmm15, xmm15, [rcx + 80]",
            "vmovdqu [rcx + 80],  xmm15",
            "vextracti128 xmm15, ymm2, 1",
            "vpxor xmm15, xmm15, [rcx + 96]",
            "vmovdqu [rcx + 96],  xmm15",
            "vextracti128 xmm15, ymm3, 1",
            "vpxor xmm15, xmm15, [rcx + 112]",
            "vmovdqu [rcx + 112], xmm15",
            // XOR Block 2 (low 128-bit lanes of ymm4..7)
            "vpxor xmm15, xmm4, [rcx + 128]",
            "vmovdqu [rcx + 128], xmm15",
            "vpxor xmm15, xmm5, [rcx + 144]",
            "vmovdqu [rcx + 144], xmm15",
            "vpxor xmm15, xmm6, [rcx + 160]",
            "vmovdqu [rcx + 160], xmm15",
            "vpxor xmm15, xmm7, [rcx + 176]",
            "vmovdqu [rcx + 176], xmm15",
            // XOR Block 3 (high 128-bit lanes of ymm4..7)
            "vextracti128 xmm15, ymm4, 1",
            "vpxor xmm15, xmm15, [rcx + 192]",
            "vmovdqu [rcx + 192], xmm15",
            "vextracti128 xmm15, ymm5, 1",
            "vpxor xmm15, xmm15, [rcx + 208]",
            "vmovdqu [rcx + 208], xmm15",
            "vextracti128 xmm15, ymm6, 1",
            "vpxor xmm15, xmm15, [rcx + 224]",
            "vmovdqu [rcx + 224], xmm15",
            "vextracti128 xmm15, ymm7, 1",
            "vpxor xmm15, xmm15, [rcx + 240]",
            "vmovdqu [rcx + 240], xmm15",
            "add rcx, 256",
            "dec r8",
            "jnz 2b",
            "add rsp, 64",
            "vzeroupper",
            "9:",
            "ret",
        );
    }

    /// Baseline SSE2 ChaCha20 XOR (`rdi=key`, `rsi=nonce`, `edx=ctr`, `rcx=buf`,
    /// `r8=blocks64`, `r9=CONSTS`). Works on every `x86_64` CPU without AVX2.
    #[unsafe(naked)]
    unsafe extern "sysv64" fn chacha20_sse2_blocks64(
        _key: *const u32,
        _nonce: *const u32,
        _ctr: u32,
        _buf: *mut u8,
        _blocks64: usize,
        _consts: *const ChaChaConsts,
    ) {
        naked_asm!(
            "test r8, r8",
            "jz 9f",
            "sub rsp, 16",
            "movdqu xmm4, [r9]",
            "movdqu xmm5, [rdi]",
            "movdqu xmm6, [rdi + 16]",
            "mov r10d, [rsi]",
            "mov r11d, [rsi + 4]",
            "mov eax, [rsi + 8]",
            "mov [rsp + 4],  r10d",
            "mov [rsp + 8],  r11d",
            "mov [rsp + 12], eax",
            "2:",
            "mov [rsp], edx",
            "inc edx",
            "movdqu xmm7, [rsp]",
            "movdqa xmm0, xmm4",
            "movdqa xmm1, xmm5",
            "movdqa xmm2, xmm6",
            "movdqa xmm3, xmm7",
            "mov eax, 10",
            "3:",
            // Column round
            "paddd xmm0, xmm1",
            "pxor xmm3, xmm0",
            "movdqa xmm8, xmm3",
            "pslld xmm8, 16",
            "psrld xmm3, 16",
            "pxor xmm3, xmm8",
            "paddd xmm2, xmm3",
            "pxor xmm1, xmm2",
            "movdqa xmm8, xmm1",
            "pslld xmm8, 12",
            "psrld xmm1, 20",
            "pxor xmm1, xmm8",
            "paddd xmm0, xmm1",
            "pxor xmm3, xmm0",
            "movdqa xmm8, xmm3",
            "pslld xmm8, 8",
            "psrld xmm3, 24",
            "pxor xmm3, xmm8",
            "paddd xmm2, xmm3",
            "pxor xmm1, xmm2",
            "movdqa xmm8, xmm1",
            "pslld xmm8, 7",
            "psrld xmm1, 25",
            "pxor xmm1, xmm8",
            // Align diagonals
            "pshufd xmm1, xmm1, 0x39",
            "pshufd xmm2, xmm2, 0x4E",
            "pshufd xmm3, xmm3, 0x93",
            // Diagonal round
            "paddd xmm0, xmm1",
            "pxor xmm3, xmm0",
            "movdqa xmm8, xmm3",
            "pslld xmm8, 16",
            "psrld xmm3, 16",
            "pxor xmm3, xmm8",
            "paddd xmm2, xmm3",
            "pxor xmm1, xmm2",
            "movdqa xmm8, xmm1",
            "pslld xmm8, 12",
            "psrld xmm1, 20",
            "pxor xmm1, xmm8",
            "paddd xmm0, xmm1",
            "pxor xmm3, xmm0",
            "movdqa xmm8, xmm3",
            "pslld xmm8, 8",
            "psrld xmm3, 24",
            "pxor xmm3, xmm8",
            "paddd xmm2, xmm3",
            "pxor xmm1, xmm2",
            "movdqa xmm8, xmm1",
            "pslld xmm8, 7",
            "psrld xmm1, 25",
            "pxor xmm1, xmm8",
            // Unalign diagonals
            "pshufd xmm1, xmm1, 0x93",
            "pshufd xmm2, xmm2, 0x4E",
            "pshufd xmm3, xmm3, 0x39",
            "dec eax",
            "jnz 3b",
            "paddd xmm0, xmm4",
            "paddd xmm1, xmm5",
            "paddd xmm2, xmm6",
            "paddd xmm3, xmm7",
            "movdqu xmm8, [rcx + 0]",
            "pxor xmm0, xmm8",
            "movdqu [rcx + 0],  xmm0",
            "movdqu xmm8, [rcx + 16]",
            "pxor xmm1, xmm8",
            "movdqu [rcx + 16], xmm1",
            "movdqu xmm8, [rcx + 32]",
            "pxor xmm2, xmm8",
            "movdqu [rcx + 32], xmm2",
            "movdqu xmm8, [rcx + 48]",
            "pxor xmm3, xmm8",
            "movdqu [rcx + 48], xmm3",
            "add rcx, 64",
            "dec r8",
            "jnz 2b",
            "add rsp, 16",
            "9:",
            "ret",
        );
    }

    pub unsafe fn xor_avx2(key: &[u32; 8], nonce: &[u32; 3], mut ctr: u32, mut buf: &mut [u8]) {
        let chunks256 = buf.len() / 256;
        if chunks256 > 0 {
            // SAFETY: Caller verified `avx2` + `OSXSAVE` + `XCR0[2:1]`.
            unsafe {
                chacha20_avx2_chunks256(
                    key.as_ptr(),
                    nonce.as_ptr(),
                    ctr,
                    buf.as_mut_ptr(),
                    chunks256,
                    &CONSTS,
                );
            }
            ctr = ctr.wrapping_add((chunks256 * 4) as u32);
            buf = &mut buf[chunks256 * 256..];
        }
        if !buf.is_empty() {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { xor_sse2(key, nonce, ctr, buf) };
        }
    }

    pub unsafe fn xor_sse2(key: &[u32; 8], nonce: &[u32; 3], mut ctr: u32, mut buf: &mut [u8]) {
        let blocks64 = buf.len() / 64;
        if blocks64 > 0 {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe {
                chacha20_sse2_blocks64(
                    key.as_ptr(),
                    nonce.as_ptr(),
                    ctr,
                    buf.as_mut_ptr(),
                    blocks64,
                    &CONSTS,
                );
            }
            ctr = ctr.wrapping_add(blocks64 as u32);
            buf = &mut buf[blocks64 * 64..];
        }
        if !buf.is_empty() {
            let ks = chacha20_block_soft(key, ctr, nonce);
            for (b, k) in buf.iter_mut().zip(ks.iter()) {
                *b ^= *k;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn chacha20_xor_avx2(key: &[u32; 8], nonce: &[u32; 3], ctr: u32, buf: &mut [u8]) {
    // SAFETY: Caller verified `avx2` + `OSXSAVE` + `XCR0[2:1]`.
    unsafe { x86_chacha::xor_avx2(key, nonce, ctr, buf) };
}

#[cfg(target_arch = "x86_64")]
unsafe fn chacha20_xor_sse2(key: &[u32; 8], nonce: &[u32; 3], ctr: u32, buf: &mut [u8]) {
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe { x86_chacha::xor_sse2(key, nonce, ctr, buf) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn chacha20_xor_neon(key: &[u32; 8], nonce: &[u32; 3], mut ctr: u32, buf: &mut [u8]) {
    use core::arch::aarch64::*;

    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let r0_init = vld1q_u32(CHACHA_CONSTANTS.as_ptr());
        let r1_init = vld1q_u32(key.as_ptr());
        let r2_init = vld1q_u32(key.as_ptr().add(4));

        macro_rules! neon_round {
            ($a:ident, $b:ident, $c:ident, $d:ident) => {
                $a = vaddq_u32($a, $b);
                $d = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32($d, $a))));
                $c = vaddq_u32($c, $d);
                let t = veorq_u32($b, $c);
                $b = vsriq_n_u32::<20>(vshlq_n_u32::<12>(t), t);
                $a = vaddq_u32($a, $b);
                let t = veorq_u32($d, $a);
                $d = vsriq_n_u32::<24>(vshlq_n_u32::<8>(t), t);
                $c = vaddq_u32($c, $d);
                let t = veorq_u32($b, $c);
                $b = vsriq_n_u32::<25>(vshlq_n_u32::<7>(t), t);
            };
        }

        let (chunks128, tail) = buf.as_chunks_mut::<128>();
        for chunk in chunks128 {
            let r3_a_arr = [ctr, nonce[0], nonce[1], nonce[2]];
            let r3_b_arr = [ctr.wrapping_add(1), nonce[0], nonce[1], nonce[2]];
            ctr = ctr.wrapping_add(2);
            let r3_a_init = vld1q_u32(r3_a_arr.as_ptr());
            let r3_b_init = vld1q_u32(r3_b_arr.as_ptr());

            let (mut a0, mut a1, mut a2, mut a3) = (r0_init, r1_init, r2_init, r3_a_init);
            let (mut b0, mut b1, mut b2, mut b3) = (r0_init, r1_init, r2_init, r3_b_init);

            for _ in 0..10 {
                neon_round!(a0, a1, a2, a3);
                neon_round!(b0, b1, b2, b3);
                a1 = vextq_u32::<1>(a1, a1);
                a2 = vextq_u32::<2>(a2, a2);
                a3 = vextq_u32::<3>(a3, a3);
                b1 = vextq_u32::<1>(b1, b1);
                b2 = vextq_u32::<2>(b2, b2);
                b3 = vextq_u32::<3>(b3, b3);
                neon_round!(a0, a1, a2, a3);
                neon_round!(b0, b1, b2, b3);
                a1 = vextq_u32::<3>(a1, a1);
                a2 = vextq_u32::<2>(a2, a2);
                a3 = vextq_u32::<1>(a3, a3);
                b1 = vextq_u32::<3>(b1, b1);
                b2 = vextq_u32::<2>(b2, b2);
                b3 = vextq_u32::<1>(b3, b3);
            }

            a0 = vaddq_u32(a0, r0_init);
            a1 = vaddq_u32(a1, r1_init);
            a2 = vaddq_u32(a2, r2_init);
            a3 = vaddq_u32(a3, r3_a_init);
            b0 = vaddq_u32(b0, r0_init);
            b1 = vaddq_u32(b1, r1_init);
            b2 = vaddq_u32(b2, r2_init);
            b3 = vaddq_u32(b3, r3_b_init);

            let p = chunk.as_mut_ptr();
            vst1q_u8(p, veorq_u8(vld1q_u8(p), vreinterpretq_u8_u32(a0)));
            vst1q_u8(
                p.add(16),
                veorq_u8(vld1q_u8(p.add(16)), vreinterpretq_u8_u32(a1)),
            );
            vst1q_u8(
                p.add(32),
                veorq_u8(vld1q_u8(p.add(32)), vreinterpretq_u8_u32(a2)),
            );
            vst1q_u8(
                p.add(48),
                veorq_u8(vld1q_u8(p.add(48)), vreinterpretq_u8_u32(a3)),
            );
            vst1q_u8(
                p.add(64),
                veorq_u8(vld1q_u8(p.add(64)), vreinterpretq_u8_u32(b0)),
            );
            vst1q_u8(
                p.add(80),
                veorq_u8(vld1q_u8(p.add(80)), vreinterpretq_u8_u32(b1)),
            );
            vst1q_u8(
                p.add(96),
                veorq_u8(vld1q_u8(p.add(96)), vreinterpretq_u8_u32(b2)),
            );
            vst1q_u8(
                p.add(112),
                veorq_u8(vld1q_u8(p.add(112)), vreinterpretq_u8_u32(b3)),
            );
        }

        let (chunks64, rem) = tail.as_chunks_mut::<64>();
        for chunk in chunks64 {
            let ks = chacha20_block_soft(key, ctr, nonce);
            ctr = ctr.wrapping_add(1);
            for (b, k) in chunk.iter_mut().zip(ks.iter()) {
                *b ^= *k;
            }
        }
        if !rem.is_empty() {
            let ks = chacha20_block_soft(key, ctr, nonce);
            for (b, k) in rem.iter_mut().zip(ks.iter()) {
                *b ^= *k;
            }
        }
    }
}

fn chacha20_xor(key: &[u32; 8], nonce: &[u32; 3], ctr: u32, buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if metal_crypto_features().has_avx2() {
            // SAFETY: Verified `avx2` + `OSXSAVE` + `XCR0` via `CPUID`/`XGETBV`.
            unsafe { chacha20_xor_avx2(key, nonce, ctr, buf) };
        } else {
            // SAFETY: SSE2 is baseline on x86_64.
            unsafe { chacha20_xor_sse2(key, nonce, ctr, buf) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { chacha20_xor_neon(key, nonce, ctr, buf) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut c = ctr;
        for chunk in buf.chunks_mut(64) {
            let ks = chacha20_block_soft(key, c, nonce);
            c = c.wrapping_add(1);
            for (b, k) in chunk.iter_mut().zip(ks.iter()) {
                *b ^= *k;
            }
        }
    }
}

/// Runtime-dispatched SIMD RFC 8439 ChaCha20-Poly1305 AEAD (`AVX2` 4-block or
/// baseline `SSE2` on `x86_64`, `NEON` 2-block on `aarch64`, paired with
/// 64-bit constant-time radix-2^44 Poly1305).
pub struct HwChaCha20Poly1305 {
    key_words: [u32; 8],
}

impl fmt::Debug for HwChaCha20Poly1305 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwChaCha20Poly1305").finish_non_exhaustive()
    }
}

impl Drop for HwChaCha20Poly1305 {
    fn drop(&mut self) {
        self.key_words.zeroize();
    }
}

impl HwChaCha20Poly1305 {
    /// Creates a new SIMD ChaCha20-Poly1305 AEAD instance from a 32-byte key.
    pub fn new(key: &[u8; 32]) -> Self {
        let mut key_words = [0u32; 8];
        for (i, dst) in key_words.iter_mut().enumerate() {
            *dst = u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }
        Self { key_words }
    }

    #[inline]
    fn parse_nonce(nonce: &[u8; 12]) -> [u32; 3] {
        [
            u32::from_le_bytes([nonce[0], nonce[1], nonce[2], nonce[3]]),
            u32::from_le_bytes([nonce[4], nonce[5], nonce[6], nonce[7]]),
            u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]),
        ]
    }

    fn poly1305_tag(&self, nonce_words: &[u32; 3], aad: &[u8], ct: &[u8]) -> [u8; 16] {
        let mut otk_block = chacha20_block_soft(&self.key_words, 0, nonce_words);
        let mut otk = [0u8; 32];
        otk.copy_from_slice(&otk_block[..32]);
        otk_block.zeroize();

        let mut mac = Poly1305::new(&otk);
        otk.zeroize();

        mac.update_padded(aad);
        mac.update_padded(ct);
        let mut lens = [0u8; 16];
        lens[0..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
        lens[8..16].copy_from_slice(&(ct.len() as u64).to_le_bytes());
        mac.block(&lens, 1 << 40);
        mac.finalize()
    }

    /// Encrypts `buf` in place and returns the 16-byte Poly1305 tag.
    pub fn encrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
    ) -> [u8; 16] {
        let nonce_words = Self::parse_nonce(nonce);
        chacha20_xor(&self.key_words, &nonce_words, 1, buf);
        self.poly1305_tag(&nonce_words, aad, buf)
    }

    /// Verifies `tag` in constant time and decrypts `buf` in place if authentic.
    ///
    /// Returns `false` without decrypting `buf` if authentication fails.
    pub fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        let nonce_words = Self::parse_nonce(nonce);
        let expected = self.poly1305_tag(&nonce_words, aad, buf);
        if !ct_eq_16(&expected, tag) {
            return false;
        }
        chacha20_xor(&self.key_words, &nonce_words, 1, buf);
        true
    }
}

/// RFC 9001 §5.4.4 ChaCha20 Header Protection mask generator for QUIC v1.
pub struct HwChaCha20Hp {
    key_words: [u32; 8],
}

impl fmt::Debug for HwChaCha20Hp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HwChaCha20Hp").finish_non_exhaustive()
    }
}

impl Drop for HwChaCha20Hp {
    fn drop(&mut self) {
        self.key_words.zeroize();
    }
}

impl HwChaCha20Hp {
    /// Creates a new ChaCha20 QUIC Header Protection key from a 32-byte key.
    pub fn new(key: &[u8; 32]) -> Self {
        let mut key_words = [0u32; 8];
        for (i, dst) in key_words.iter_mut().enumerate() {
            *dst = u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }
        Self { key_words }
    }

    /// Computes the 5-byte RFC 9001 §5.4.4 Header Protection mask from a 16-byte sample.
    #[inline]
    pub fn mask(&self, sample: &[u8; 16]) -> [u8; 5] {
        let counter = u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
        let nonce = [
            u32::from_le_bytes([sample[4], sample[5], sample[6], sample[7]]),
            u32::from_le_bytes([sample[8], sample[9], sample[10], sample[11]]),
            u32::from_le_bytes([sample[12], sample[13], sample[14], sample[15]]),
        ];
        let block = chacha20_block_soft(&self.key_words, counter, &nonce);
        [block[0], block[1], block[2], block[3], block[4]]
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use aes_gcm::{Aes128Gcm, KeyInit as _, aead::AeadInPlace as _};
    use chacha20poly1305::ChaCha20Poly1305;
    use sha2::{Digest as _, Sha256};

    use super::*;

    #[test]
    fn hw_sha256_and_hmac_match_fips180_and_rustcrypto_across_lengths() {
        // FIPS 180-4 SHA-256("") and SHA-256("abc").
        assert_eq!(
            HwSha256::digest(b""),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55
            ]
        );
        assert_eq!(
            HwSha256::digest(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad
            ]
        );

        // Cross-check incremental updates across all 64-byte block boundaries and unaligned offsets.
        for &len in &[0usize, 1, 55, 56, 63, 64, 65, 119, 120, 128, 1024, 4097] {
            let backed: alloc::vec::Vec<u8> = (0..len + 7)
                .map(|i| (i.wrapping_mul(73) ^ 0xA5) as u8)
                .collect();
            let data = &backed[5..5 + len];
            let expected: [u8; 32] = Sha256::digest(data).into();
            assert_eq!(
                HwSha256::digest(data),
                expected,
                "digest mismatch len={len}"
            );

            let mut inc = HwSha256::new();
            for chunk in data.chunks(17) {
                inc.update(chunk);
            }
            assert_eq!(inc.finalize(), expected, "incremental mismatch len={len}");
        }

        // RFC 4231 HMAC-SHA256 Test Case 1 & long key (>64 bytes).
        let key = [0x0bu8; 20];
        let mac = HwHmacSha256::new(&key).sign_concat(b"Hi ", &[b"There"], b"");
        assert_eq!(
            mac,
            [
                0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53, 0x5c, 0xa8, 0xaf, 0xce, 0xaf, 0x0b,
                0xf1, 0x2b, 0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7, 0x26, 0xe9, 0x37, 0x6c,
                0x2e, 0x32, 0xcf, 0xf7
            ]
        );
        let long_key = [0xAAu8; 131];
        let mac_long = HwHmacSha256::new(&long_key).sign_concat(
            b"Test Using Larger Than Block-Size Key - Hash Key First",
            &[],
            b"",
        );
        assert_eq!(
            mac_long,
            [
                0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f, 0x0d, 0x8a, 0x26, 0xaa, 0xcb, 0xf5,
                0xb7, 0x7f, 0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14, 0x05, 0x46, 0x04, 0x0f,
                0x0e, 0xe3, 0x7f, 0x54
            ]
        );
    }

    #[test]
    fn hw_aes128_gcm_matches_nist_vectors_and_software_oracle_all_lengths() {
        // NIST SP 800-38D Test Case 4 (60-byte PT + 20-byte AAD).
        let key: [u8; 16] = [
            0xfe, 0xff, 0xe9, 0x92, 0x86, 0x65, 0x73, 0x1c, 0x6d, 0x6a, 0x8f, 0x94, 0x67, 0x30,
            0x83, 0x08,
        ];
        let nonce: [u8; 12] = [
            0xca, 0xfe, 0xba, 0xbe, 0xfa, 0xce, 0xdb, 0xad, 0xde, 0xca, 0xf8, 0x88,
        ];
        let aad: [u8; 20] = [
            0xfe, 0xed, 0xfa, 0xce, 0xde, 0xad, 0xbe, 0xef, 0xfe, 0xed, 0xfa, 0xce, 0xde, 0xad,
            0xbe, 0xef, 0xab, 0xad, 0xda, 0xd2,
        ];
        let pt: [u8; 60] = [
            0xd9, 0x31, 0x32, 0x25, 0xf8, 0x84, 0x06, 0xe5, 0xa5, 0x59, 0x09, 0xc5, 0xaf, 0xf5,
            0x26, 0x9a, 0x86, 0xa7, 0xa9, 0x53, 0x15, 0x34, 0xf7, 0xda, 0x2e, 0x4c, 0x30, 0x3d,
            0x8a, 0x31, 0x8a, 0x72, 0x1c, 0x3c, 0x0c, 0x95, 0x95, 0x68, 0x09, 0x53, 0x2f, 0xcf,
            0x0e, 0x24, 0x49, 0xa6, 0xb5, 0x25, 0xb1, 0x6a, 0xed, 0xf5, 0xaa, 0x0d, 0xe6, 0x57,
            0xba, 0x63, 0x7b, 0x39,
        ];
        let expected_ct: [u8; 60] = [
            0x42, 0x83, 0x1e, 0xc2, 0x21, 0x77, 0x74, 0x24, 0x4b, 0x72, 0x21, 0xb7, 0x84, 0xd0,
            0xd4, 0x9c, 0xe3, 0xaa, 0x21, 0x2f, 0x2c, 0x02, 0xa4, 0xe0, 0x35, 0xc1, 0x7e, 0x23,
            0x29, 0xac, 0xa1, 0x2e, 0x21, 0xd5, 0x14, 0xb2, 0x54, 0x66, 0x93, 0x1c, 0x7d, 0x8f,
            0x6a, 0x5a, 0xac, 0x84, 0xaa, 0x05, 0x1b, 0xa3, 0x0b, 0x39, 0x6a, 0x0a, 0xac, 0x97,
            0x3d, 0x58, 0xe0, 0x91,
        ];
        let expected_tag: [u8; 16] = [
            0x5b, 0xc9, 0x4f, 0xbc, 0x32, 0x21, 0xa5, 0xdb, 0x94, 0xfa, 0xe9, 0x5a, 0xe7, 0x12,
            0x1a, 0x47,
        ];

        let hw = HwAes128Gcm::new(&key);
        let mut buf = pt;
        let tag = hw.encrypt_in_place_detached(&nonce, &aad, &mut buf);
        assert_eq!(buf, expected_ct);
        assert_eq!(tag, expected_tag);

        // Also verify the pure-Rust constant-time software AES-128-GCM fallback directly.
        let soft_fb = SoftAes128Gcm::new(&key);
        let mut soft_buf = pt;
        let soft_tag = soft_fb.encrypt_in_place_detached(&nonce, &aad, &mut soft_buf);
        assert_eq!(soft_buf, expected_ct);
        assert_eq!(soft_tag, expected_tag);
        let mut bad_soft = soft_tag;
        bad_soft[0] ^= 1;
        assert!(!soft_fb.decrypt_in_place_detached(&nonce, &aad, &mut soft_buf, &bad_soft));
        assert_eq!(soft_buf, expected_ct);
        assert!(soft_fb.decrypt_in_place_detached(&nonce, &aad, &mut soft_buf, &soft_tag));
        assert_eq!(soft_buf, pt);

        // Forged tag must fail WITHOUT mutating `buf`.
        let mut bad_tag = tag;
        bad_tag[15] ^= 0x01;
        assert!(!hw.decrypt_in_place_detached(&nonce, &aad, &mut buf, &bad_tag));
        assert_eq!(buf, expected_ct);

        assert!(hw.decrypt_in_place_detached(&nonce, &aad, &mut buf, &tag));
        assert_eq!(buf, pt);

        // Cross-check against software `aes_gcm::Aes128Gcm` across all 4-block & tail boundaries.
        let sw = Aes128Gcm::new(&key.into());
        for &aad_len in &[0usize, 5, 16, 64, 71] {
            let aad_v: alloc::vec::Vec<u8> = (0..aad_len).map(|i| (i * 19 + 3) as u8).collect();
            for &len in &[
                0usize, 1, 15, 16, 17, 31, 32, 48, 63, 64, 65, 127, 128, 129, 255, 256, 1024, 4096,
                16384,
            ] {
                let orig: alloc::vec::Vec<u8> = (0..len)
                    .map(|i| (i.wrapping_mul(41) ^ 0x5C) as u8)
                    .collect();
                // Test at unaligned slice offset +5 (matching rustls 5-byte TLS record prefix!).
                let mut hw_backed = alloc::vec![0xEEu8; len + 9];
                hw_backed[5..5 + len].copy_from_slice(&orig);
                let mut sw_buf = orig.clone();
                let hw_tag =
                    hw.encrypt_in_place_detached(&nonce, &aad_v, &mut hw_backed[5..5 + len]);
                let sw_tag: [u8; 16] = sw
                    .encrypt_in_place_detached(&nonce.into(), &aad_v, &mut sw_buf)
                    .unwrap()
                    .into();
                assert_eq!(
                    &hw_backed[5..5 + len],
                    sw_buf.as_slice(),
                    "AES-GCM ct mismatch aad={aad_len} len={len}"
                );
                assert_eq!(
                    hw_tag, sw_tag,
                    "AES-GCM tag mismatch aad={aad_len} len={len}"
                );
                assert!(hw.decrypt_in_place_detached(
                    &nonce,
                    &aad_v,
                    &mut hw_backed[5..5 + len],
                    &hw_tag
                ));
                assert_eq!(&hw_backed[5..5 + len], orig.as_slice());
            }
        }
    }

    #[test]
    fn hw_chacha20_poly1305_matches_rfc8439_and_software_oracle_all_lengths() {
        // RFC 8439 §2.8.2 test vector.
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let hw = HwChaCha20Poly1305::new(&key);
        let sw = ChaCha20Poly1305::new(&key.into());
        let mut hw_buf = pt.to_vec();
        let mut sw_buf = pt.to_vec();
        let hw_tag = hw.encrypt_in_place_detached(&nonce, &aad, &mut hw_buf);
        let sw_tag: [u8; 16] = sw
            .encrypt_in_place_detached(&nonce.into(), &aad, &mut sw_buf)
            .unwrap()
            .into();
        assert_eq!(hw_buf, sw_buf);
        assert_eq!(hw_tag, expected_tag);
        assert_eq!(hw_tag, sw_tag);

        // Forged tag must fail without mutating `hw_buf`.
        let mut bad_tag = hw_tag;
        bad_tag[0] ^= 0x80;
        assert!(!hw.decrypt_in_place_detached(&nonce, &aad, &mut hw_buf, &bad_tag));
        assert_eq!(hw_buf, sw_buf);

        assert!(hw.decrypt_in_place_detached(&nonce, &aad, &mut hw_buf, &hw_tag));
        assert_eq!(hw_buf.as_slice(), pt);

        // Cross-check across all AVX2 (256B), NEON (128B), SSE2 (64B), and tail boundaries.
        for &len in &[
            0usize, 1, 15, 16, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024, 4096,
            16384,
        ] {
            let orig = vec![0x3Du8; len]
                .into_iter()
                .enumerate()
                .map(|(i, b)| b ^ (i.wrapping_mul(31) as u8))
                .collect::<alloc::vec::Vec<u8>>();
            // Test at unaligned slice offset +5 (matching rustls 5-byte TLS record prefix!).
            let mut h_backed = vec![0xCCu8; len + 9];
            h_backed[5..5 + len].copy_from_slice(&orig);
            let mut s = orig.clone();
            let ht = hw.encrypt_in_place_detached(&nonce, &aad, &mut h_backed[5..5 + len]);
            let st: [u8; 16] = sw
                .encrypt_in_place_detached(&nonce.into(), &aad, &mut s)
                .unwrap()
                .into();
            assert_eq!(
                &h_backed[5..5 + len],
                s.as_slice(),
                "ChaCha20 ct mismatch len={len}"
            );
            assert_eq!(ht, st, "ChaCha20 tag mismatch len={len}");
            assert!(hw.decrypt_in_place_detached(&nonce, &aad, &mut h_backed[5..5 + len], &ht));
            assert_eq!(&h_backed[5..5 + len], orig.as_slice());
        }
    }

    #[test]
    fn hw_aes128_ecb_and_chacha20_hp_match_rfc_vectors() {
        // FIPS 197 Appendix B AES-128 single-block test vector.
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let expected: [u8; 16] = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        let ecb = HwAes128Ecb::new(&key);
        assert_eq!(ecb.encrypt_block(pt), expected);

        // RFC 9001 Appendix A.5 ChaCha20 Header Protection mask vector.
        let hp_key: [u8; 32] = [
            0x25, 0xa2, 0x82, 0xb9, 0xe8, 0x2f, 0x06, 0xf2, 0x1f, 0x48, 0x89, 0x17, 0xa4, 0xfc,
            0x8f, 0x1b, 0x73, 0x57, 0x36, 0x85, 0x60, 0x85, 0x97, 0xd0, 0xef, 0xcb, 0x07, 0x6b,
            0x0a, 0xb7, 0xa7, 0xa4,
        ];
        let sample: [u8; 16] = [
            0x5e, 0x5c, 0xd5, 0x5c, 0x41, 0xf6, 0x90, 0x80, 0x57, 0x5d, 0x79, 0x99, 0xc2, 0x5a,
            0x5b, 0xfb,
        ];
        let hp = HwChaCha20Hp::new(&hp_key);
        assert_eq!(hp.mask(&sample), [0xae, 0xfe, 0xfe, 0x7d, 0x03]);
    }
}
