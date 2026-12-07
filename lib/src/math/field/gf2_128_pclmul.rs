//! `GF(2¹²⁸)` and GHASH by `PCLMULQDQ` on x86_64, found at run time: the four products of the
//! 64-bit halves of two polynomials in vector registers (the schoolbook's, which needs no sums of
//! halves, each of them a shuffle that competes with the products for the same port on Intel's
//! CPUs), and a reduction of two more products.
//!
//! A product of two elements, which [`Gf2_128`](super::Gf2_128) holds in the natural order (bit
//! `i` the coefficient of `xⁱ`), is reduced by `x¹²⁸ = x⁷ + x² + x + 1` as the aarch64 kernel
//! reduces it: the top word times `0x87` folds onto the two words below it, and the word above
//! the low half, so made, once more onto the low half.
//!
//! GHASH works on GCM's blocks as they are, in the bit-reflected order, in the manner of Gueron
//! and Kounavis ("Intel Carry-Less Multiplication Instruction and its Usage for Computing the GCM
//! Mode", 2010) and of OpenSSL's `ghash-x86_64`: a block needs only its bytes reversed (one
//! `PSHUFB`, of SSSE3) to become the 128-bit integer whose bit `127 − i` is the coefficient of
//! `xⁱ`, where the natural order would take the bits of each byte reversed as well. The
//! carry-less product of two such reflected polynomials is the reflected 255-bit product, so that
//! one shift to the left by a bit makes it the reflected product of 256 bits, and the reduction
//! mirrors the natural one: a word `u` times `x⁷ + x² + x` is one product by the constant
//! `0xc2 · 2⁵⁶` (the reflected `x⁷ + x² + x`, shifted by that same bit), and its term `u · 1` is
//! the word itself. GHASH takes eight blocks at a time, then four (the aggregated reduction):
//! `Y ← (Y + X₁)H⁸ + X₂H⁷ + … + X₈H`, the eight products of 256 bits summed unreduced, shifted and
//! reduced once, with `H²…H⁸` made once per key and thread.
//!
//! The kernels are compiled with their target features enabled and are reached only after the
//! CPU has reported them ([`has_mul`], [`has_ghash`]).

use super::binary::Clmul;
use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_loadu_si128, _mm_or_si128, _mm_set_epi64x, _mm_shuffle_epi8,
    _mm_slli_epi64, _mm_slli_si128, _mm_srli_epi64, _mm_srli_si128, _mm_xor_si128,
};

/// `x¹²⁸ mod (x¹²⁸ + x⁷ + x² + x + 1)`.
const R: i64 = 0x87;

/// The reflected `x⁷ + x² + x`, shifted to the left by a bit.
const R_REFLECTED: i64 = 0xc200_0000_0000_0000_u64 as i64;

/// Whether the products of this module can run: the CPU has `PCLMULQDQ`.
#[inline]
pub(super) fn has_mul() -> bool {
    Clmul::Pclmulqdq.is_available()
}

/// Whether [`ghash`] can run: the CPU has `PCLMULQDQ` and SSSE3.
#[inline]
pub(super) fn has_ghash() -> bool {
    has_mul() && std::arch::is_x86_feature_detected!("ssse3")
}

/// The vector of the 128-bit integer `a`, its low word in lane 0.
#[inline(always)]
fn vec(a: u128) -> __m128i {
    // SAFETY: a plain reinterpretation of 16 bytes.
    unsafe { core::mem::transmute::<u128, __m128i>(a) }
}

/// The 128-bit integer of the vector `v`.
#[inline(always)]
fn int(v: __m128i) -> u128 {
    // SAFETY: a plain reinterpretation of 16 bytes.
    unsafe { core::mem::transmute::<__m128i, u128>(v) }
}

/// The 256-bit product, unreduced, as the schoolbook's three parts: low, middle (at the word
/// above the low one), high.
#[derive(Clone, Copy)]
struct Wide {
    lo: __m128i,
    mid: __m128i,
    hi: __m128i,
}

impl Wide {
    /// `a b`, four products of words.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    fn of(a: __m128i, b: __m128i) -> Wide {
        Wide {
            lo: _mm_clmulepi64_si128(a, b, 0x00),
            mid: _mm_xor_si128(
                _mm_clmulepi64_si128(a, b, 0x01),
                _mm_clmulepi64_si128(a, b, 0x10),
            ),
            hi: _mm_clmulepi64_si128(a, b, 0x11),
        }
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    fn add(self, o: Wide) -> Wide {
        Wide {
            lo: _mm_xor_si128(self.lo, o.lo),
            mid: _mm_xor_si128(self.mid, o.mid),
            hi: _mm_xor_si128(self.hi, o.hi),
        }
    }

    /// The two halves of the 256 bits: words 0 and 1, words 2 and 3.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    fn halves(self) -> (__m128i, __m128i) {
        (
            _mm_xor_si128(self.lo, _mm_slli_si128(self.mid, 8)),
            _mm_xor_si128(self.hi, _mm_srli_si128(self.mid, 8)),
        )
    }

    /// The product of polynomials in the natural order modulo `x¹²⁸ + x⁷ + x² + x + 1`.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    fn reduce(self) -> __m128i {
        let r = _mm_set_epi64x(0, R);
        // Words (p0, p1) and (p2, p3).
        let (mut x, mut y) = self.halves();
        // p3 x¹⁹² = p3 · 0x87 at word 1: its low word onto p1, its high one onto p2.
        let t = _mm_clmulepi64_si128(y, r, 0x01);
        x = _mm_xor_si128(x, _mm_slli_si128(t, 8));
        y = _mm_xor_si128(y, _mm_srli_si128(t, 8));
        // p2 x¹²⁸ = p2 · 0x87 onto (p0, p1).
        _mm_xor_si128(x, _mm_clmulepi64_si128(y, r, 0x00))
    }

    /// The product of reflected polynomials, reflected, modulo `x¹²⁸ + x⁷ + x² + x + 1`.
    #[inline]
    #[target_feature(enable = "pclmulqdq")]
    fn reduce_reflected(self) -> __m128i {
        let k = _mm_set_epi64x(0, R_REFLECTED);
        let (mut x, mut y) = self.halves();
        // The 255 bits to the left by one: the reflected product of 256 bits, whose words from
        // the low one are the reflected p3, p2, p1 and p0 of the natural order.
        let (cx, cy) = (_mm_srli_epi64(x, 63), _mm_srli_epi64(y, 63));
        x = _mm_or_si128(_mm_slli_epi64(x, 1), _mm_slli_si128(cx, 8));
        y = _mm_or_si128(
            _mm_or_si128(_mm_slli_epi64(y, 1), _mm_slli_si128(cy, 8)),
            _mm_srli_si128(cx, 8),
        );
        // p3 · 0x87 onto p2 and p1: the product by x⁷ + x² + x here, p3 itself with x below.
        let t = _mm_clmulepi64_si128(x, k, 0x00);
        x = _mm_xor_si128(x, _mm_slli_si128(t, 8));
        y = _mm_xor_si128(y, _mm_srli_si128(t, 8));
        // p2 · 0x87 onto p1 and p0, and the words p3 and p2 themselves.
        let u = _mm_clmulepi64_si128(x, k, 0x01);
        _mm_xor_si128(_mm_xor_si128(y, u), x)
    }
}

/// `a b` in `GF(2¹²⁸)`, the polynomials in the natural order.
///
/// # Safety
///
/// The CPU must have `PCLMULQDQ` ([`has_mul`]).
#[target_feature(enable = "pclmulqdq")]
pub(super) unsafe fn mul(a: u128, b: u128) -> u128 {
    int(Wide::of(vec(a), vec(b)).reduce())
}

/// `a²`: the two halves squared, and reduced; the cross terms of a square cancel.
///
/// # Safety
///
/// The CPU must have `PCLMULQDQ` ([`has_mul`]).
#[target_feature(enable = "pclmulqdq")]
pub(super) unsafe fn sqr(a: u128) -> u128 {
    let a = vec(a);
    let wide = Wide {
        lo: _mm_clmulepi64_si128(a, a, 0x00),
        mid: vec(0),
        hi: _mm_clmulepi64_si128(a, a, 0x11),
    };
    int(wide.reduce())
}

/// The product of two reflected polynomials, reflected.
#[inline]
#[target_feature(enable = "pclmulqdq")]
fn mul_reflected(a: __m128i, b: __m128i) -> __m128i {
    Wide::of(a, b).reduce_reflected()
}

/// The block at `p` (16 bytes) as a reflected polynomial: the big-endian integer of its bytes.
///
/// # Safety
///
/// `p` must point to 16 readable bytes.
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn block(p: *const u8) -> __m128i {
    let swap = _mm_set_epi64x(0x0001_0203_0405_0607, 0x0809_0a0b_0c0d_0e0f);
    // SAFETY: the caller's; `_mm_loadu_si128` has no alignment requirement.
    _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.cast()) }, swap)
}

/// GHASH's steps `Y ← (Y + Xᵢ) H` over the whole blocks of `x`, from `y`; `y`, `h` and the result
/// in the natural order.
///
/// # Safety
///
/// The CPU must have `PCLMULQDQ` and SSSE3 ([`has_ghash`]).
#[target_feature(enable = "pclmulqdq,ssse3")]
pub(super) unsafe fn ghash(y: u128, h: u128, x: &[u8]) -> u128 {
    debug_assert!(x.len().is_multiple_of(16));
    let n = x.len() / 16;
    let p = x.as_ptr();
    let hv = vec(h.reverse_bits());
    let mut y = vec(y.reverse_bits());
    let mut i = 0;
    // From eight blocks on: eight blocks a reduction, then four for what is left of four or more,
    // the bound of the aarch64 kernel (not measured on x86_64).
    if n >= 8 {
        // H, H², …, H⁸, reflected; the powers of the last key a thread used are kept, so that the
        // messages of one key make them once.
        let pw = powers(h);
        while i + 8 <= n {
            // SAFETY: blocks i to i + 7 are within `x`.
            let first = unsafe { block(p.add(16 * i)) };
            let mut acc = Wide::of(_mm_xor_si128(y, first), vec(pw[7]));
            for k in 1..8 {
                // SAFETY: as above.
                let xk = unsafe { block(p.add(16 * (i + k))) };
                acc = acc.add(Wide::of(xk, vec(pw[7 - k])));
            }
            y = acc.reduce_reflected();
            i += 8;
        }
        while i + 4 <= n {
            // SAFETY: blocks i to i + 3 are within `x`.
            let first = unsafe { block(p.add(16 * i)) };
            let mut acc = Wide::of(_mm_xor_si128(y, first), vec(pw[3]));
            for k in 1..4 {
                // SAFETY: as above.
                let xk = unsafe { block(p.add(16 * (i + k))) };
                acc = acc.add(Wide::of(xk, vec(pw[3 - k])));
            }
            y = acc.reduce_reflected();
            i += 4;
        }
    }
    while i < n {
        // SAFETY: block i is within `x`.
        let s = _mm_xor_si128(y, unsafe { block(p.add(16 * i)) });
        y = mul_reflected(s, hv);
        i += 1;
    }
    int(y).reverse_bits()
}

std::thread_local! {
    /// The last key of this thread and its reflected powers `H, H², …, H⁸`: a cache of one entry.
    static POWERS: core::cell::Cell<(u128, [u128; 8])> = const { core::cell::Cell::new((0, [0; 8])) };
}

/// `H, H², …, H⁸`, reflected, from the thread's cache when `h` (in the natural order) is its last
/// key.
#[target_feature(enable = "pclmulqdq")]
fn powers(h: u128) -> [u128; 8] {
    let cached = POWERS.with(|c| c.get());
    if cached.0 == h && h != 0 {
        return cached.1;
    }
    let hr = h.reverse_bits();
    let mut pw = [hr; 8];
    for k in 1..8 {
        pw[k] = int(mul_reflected(vec(pw[k - 1]), vec(hr)));
    }
    POWERS.with(|c| c.set((h, pw)));
    pw
}
