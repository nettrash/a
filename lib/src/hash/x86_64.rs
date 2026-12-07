//! SHA-256's compression function on the SHA extensions of x86_64 (`SHA256RNDS2`, `SHA256MSG1`,
//! `SHA256MSG2`), detected at run time; the portable function remains for the CPUs without them
//! and under Miri.
//!
//! The CPUs of this wave have no SHA-512 instructions; SHA-384 and SHA-512 take AVX2 and BMI2
//! instead, where the CPU has them, in the manner of OpenSSL's `sha512-x86_64` (its AVX2 path;
//! Gueron and Krasnov, "Simultaneous hashing of multiple messages", 2012, for the schedule in
//! vectors): the message schedule of two blocks at once, two words of each block to a 256-bit
//! register (`W[t]` and `W[t + 1]` depend on no word after `W[t − 2]`, so that a step makes both),
//! the words plus constants kept for the second block, whose 80 rounds then run with no
//! schedule; the rounds themselves stay in general registers, their rotations by `RORX`.
//!
//! The state is kept as the vectors `(a, b, e, f)` and `(c, d, g, h)` that `SHA256RNDS2` takes:
//! each call advances two rounds, and the second call of a group of four takes the upper half of
//! the words plus constants. `SHA256MSG1` and `SHA256MSG2` give four words of the schedule from
//! the sixteen before them, in two steps between which the words seven back are added.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi32, _mm_alignr_epi8, _mm_blend_epi16, _mm_loadu_si128,
    _mm_set_epi64x, _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32,
    _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_storeu_si128, _mm256_add_epi64, _mm256_alignr_epi8,
    _mm256_broadcastsi128_si256, _mm256_or_si256, _mm256_set_epi64x, _mm256_set_m128i,
    _mm256_shuffle_epi8, _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_si256,
    _mm256_xor_si256,
};

/// Whether this CPU has the SHA extensions and the SSSE3 and SSE4.1 shuffles and blends the
/// function also takes.
#[inline]
pub(super) fn has_sha() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("sha")
        && std::is_x86_feature_detected!("ssse3")
        && std::is_x86_feature_detected!("sse4.1")
}

/// SHA-256's compression of each block of 64 bytes of `blocks` into `state`.
///
/// # Safety
///
/// The CPU must have the SHA extensions, SSSE3 and SSE4.1 ([`has_sha`]).
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
pub(super) unsafe fn sha256(state: &mut [u32; 8], blocks: &[u8], k: &[u32; 64]) {
    // SAFETY: the unaligned loads and stores read and write the 8 words of `state`, 16 bytes at
    // a time of a block of 64 and 4 words of `k` at offsets below 64, all in bounds; the
    // instructions are those of the target features this function is compiled with.
    unsafe {
        // The bytes of each 32-bit word reversed: the message's words are big-endian.
        let swap = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
        let dcba = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().cast()), 0xb1);
        let efgh = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().add(4).cast()), 0x1b);
        let mut abef = _mm_alignr_epi8(dcba, efgh, 8);
        let mut cdgh = _mm_blend_epi16(efgh, dcba, 0xf0);
        for block in blocks.as_chunks::<64>().0 {
            let (abef0, cdgh0) = (abef, cdgh);
            let p = block.as_ptr().cast::<__m128i>();
            let mut m: [__m128i; 4] = [
                _mm_shuffle_epi8(_mm_loadu_si128(p), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p.add(2)), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(p.add(3)), swap),
            ];
            // Rounds 4i to 4i + 3 on the words m[i mod 4]. From i = 3 to 14 the words of group
            // i + 1 are completed (their first step was taken two groups before); from i = 1 to
            // 12 the first step of group i + 3 is taken.
            macro_rules! quad {
                // The last group, which updates no words.
                (last) => {{
                    let wk = _mm_add_epi32(m[3], _mm_loadu_si128(k.as_ptr().add(60).cast()));
                    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0e));
                }};
                ($i:expr) => {{
                    const I: usize = $i;
                    let wk = _mm_add_epi32(m[I % 4], _mm_loadu_si128(k.as_ptr().add(4 * I).cast()));
                    // (a, b, e, f) two rounds on, which is (c, d, g, h) two rounds later.
                    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                    if (3..=14).contains(&I) {
                        let seven = _mm_alignr_epi8(m[I % 4], m[(I + 3) % 4], 4);
                        m[(I + 1) % 4] =
                            _mm_sha256msg2_epu32(_mm_add_epi32(m[(I + 1) % 4], seven), m[I % 4]);
                    }
                    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0e));
                    if (1..=12).contains(&I) {
                        m[(I + 3) % 4] = _mm_sha256msg1_epu32(m[(I + 3) % 4], m[I % 4]);
                    }
                }};
            }
            quad!(0);
            quad!(1);
            quad!(2);
            quad!(3);
            quad!(4);
            quad!(5);
            quad!(6);
            quad!(7);
            quad!(8);
            quad!(9);
            quad!(10);
            quad!(11);
            quad!(12);
            quad!(13);
            quad!(14);
            quad!(last);
            abef = _mm_add_epi32(abef, abef0);
            cdgh = _mm_add_epi32(cdgh, cdgh0);
        }
        let feba = _mm_shuffle_epi32(abef, 0x1b);
        let dchg = _mm_shuffle_epi32(cdgh, 0xb1);
        _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_blend_epi16(feba, dchg, 0xf0));
        _mm_storeu_si128(
            state.as_mut_ptr().add(4).cast(),
            _mm_alignr_epi8(dchg, feba, 8),
        );
    }
}

/// Whether this CPU has AVX2, BMI1 and BMI2, which [`sha512`] takes.
#[inline]
pub(super) fn has_avx2_bmi2() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
}

/// SHA-512's compression of each block of 128 bytes of `blocks` into `state`, two blocks at a
/// time: their schedules together in 256-bit registers, their rounds one block after the other.
///
/// # Safety
///
/// The CPU must have AVX2, BMI1 and BMI2 ([`has_avx2_bmi2`]).
#[target_feature(enable = "avx,avx2,bmi1,bmi2")]
pub(super) unsafe fn sha512(state: &mut [u64; 8], blocks: &[u8], k: &[u64; 80]) {
    // The bytes of each 64-bit word reversed: the message's words are big-endian.
    let swap = _mm256_set_epi64x(
        0x0809_0a0b_0c0d_0e0f,
        0x0001_0203_0405_0607,
        0x0809_0a0b_0c0d_0e0f,
        0x0001_0203_0405_0607,
    );
    // The words plus constants of rounds 2s and 2s + 1: of the first block, then of the second.
    let mut wk = [[0u64; 4]; 40];
    let chunks = blocks.as_chunks::<128>().0;
    let mut at = 0;
    while at < chunks.len() {
        let first = &chunks[at];
        // A last block alone goes with itself; its copy's rounds are not run.
        let paired = at + 1 < chunks.len();
        let second = if paired { &chunks[at + 1] } else { first };
        let (p0, p1) = (
            first.as_ptr().cast::<__m128i>(),
            second.as_ptr().cast::<__m128i>(),
        );
        // w[j]: the words 2j and 2j + 1 of the last sixteen of the schedule, of the first block
        // in the low half and of the second in the high half.
        let mut w: [__m256i; 8] = [swap; 8];
        for (j, v) in w.iter_mut().enumerate() {
            // SAFETY: the unaligned loads read the 16 bytes at 16j of each block of 128, j < 8.
            let both =
                unsafe { _mm256_set_m128i(_mm_loadu_si128(p1.add(j)), _mm_loadu_si128(p0.add(j))) };
            *v = _mm256_shuffle_epi8(both, swap);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        // A round on the word plus constant `$wk`: `d += t1` and `h = t1 + t2`, the names turning.
        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
                let s1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
                let ch = ($e & $f) ^ (!$e & $g);
                let t1 = $h.wrapping_add($wk).wrapping_add(ch).wrapping_add(s1);
                let s0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
                let maj = ($a & $b) ^ ($c & ($a ^ $b));
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(s0.wrapping_add(maj));
            }};
        }
        // Step s: the words 2s and 2s + 1 of both blocks (from the sixteen before them, from
        // s = 8 on) plus their constants, kept, and the first block's two rounds on them.
        macro_rules! step {
            ($s:expr, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident) => {{
                const S: usize = $s;
                const J: usize = S % 8;
                if S >= 8 {
                    // The words 15 and 14 back, 7 and 6 back, 2 and 1 back.
                    let w15 = _mm256_alignr_epi8(w[(J + 1) % 8], w[J], 8);
                    let w7 = _mm256_alignr_epi8(w[(J + 5) % 8], w[(J + 4) % 8], 8);
                    let w2 = w[(J + 7) % 8];
                    // σ₀ = ROTR¹ + ROTR⁸ + SHR⁷ and σ₁ = ROTR¹⁹ + ROTR⁶¹ + SHR⁶, the rotations
                    // as two shifts each.
                    let s0 = _mm256_xor_si256(
                        _mm256_xor_si256(
                            _mm256_or_si256(
                                _mm256_srli_epi64(w15, 1),
                                _mm256_slli_epi64(w15, 63),
                            ),
                            _mm256_or_si256(
                                _mm256_srli_epi64(w15, 8),
                                _mm256_slli_epi64(w15, 56),
                            ),
                        ),
                        _mm256_srli_epi64(w15, 7),
                    );
                    let s1 = _mm256_xor_si256(
                        _mm256_xor_si256(
                            _mm256_or_si256(
                                _mm256_srli_epi64(w2, 19),
                                _mm256_slli_epi64(w2, 45),
                            ),
                            _mm256_or_si256(_mm256_srli_epi64(w2, 61), _mm256_slli_epi64(w2, 3)),
                        ),
                        _mm256_srli_epi64(w2, 6),
                    );
                    w[J] = _mm256_add_epi64(
                        _mm256_add_epi64(w[J], s0),
                        _mm256_add_epi64(w7, s1),
                    );
                }
                // SAFETY: the load reads the constants 2S and 2S + 1 of the 80, S < 40; the
                // store writes the four words of `wk[S]`.
                unsafe {
                    let kk = _mm256_broadcastsi128_si256(_mm_loadu_si128(k.as_ptr().add(2 * S).cast()));
                    _mm256_storeu_si256(wk[S].as_mut_ptr().cast(), _mm256_add_epi64(w[J], kk));
                }
                round!($a, $b, $c, $d, $e, $f, $g, $h, wk[S][0]);
                round!($h, $a, $b, $c, $d, $e, $f, $g, wk[S][1]);
            }};
        }
        macro_rules! four {
            ($s:expr) => {{
                step!($s, a, b, c, d, e, f, g, h);
                step!($s + 1, g, h, a, b, c, d, e, f);
                step!($s + 2, e, f, g, h, a, b, c, d);
                step!($s + 3, c, d, e, f, g, h, a, b);
            }};
        }
        four!(0);
        four!(4);
        four!(8);
        four!(12);
        four!(16);
        four!(20);
        four!(24);
        four!(28);
        four!(32);
        four!(36);
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
        at += 1;
        if !paired {
            break;
        }
        // The second block: its words plus constants are the upper halves kept above.
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for q in wk.as_chunks::<4>().0 {
            round!(a, b, c, d, e, f, g, h, q[0][2]);
            round!(h, a, b, c, d, e, f, g, q[0][3]);
            round!(g, h, a, b, c, d, e, f, q[1][2]);
            round!(f, g, h, a, b, c, d, e, q[1][3]);
            round!(e, f, g, h, a, b, c, d, q[2][2]);
            round!(d, e, f, g, h, a, b, c, q[2][3]);
            round!(c, d, e, f, g, h, a, b, q[3][2]);
            round!(b, c, d, e, f, g, h, a, q[3][3]);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
        at += 1;
    }
}
