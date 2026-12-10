//! The x86-64 lanes of the transforms for the CPUs that have AVX2, chosen when the program runs:
//! vectors of four `i32`s for every pass, of eight for the passes whose twiddles are the same
//! for a whole block, and the Chinese remainder theorem of four coefficients in the four 64-bit
//! lanes of a vector. Each operation computes what the portable lanes compute for the same
//! values, so both give the same transforms, value by value.
//!
//! # The operations
//!
//! AVX2 has no high half of a product of 32-bit lanes: the products of 64 bits are taken for the
//! even lanes and for the odd ones (`vpmuldq`, twice, the odd lanes shifted down first), and the
//! 32 bits wanted of each are put back together (`vpblendd`).
//!
//! - A product by a constant, `a w - round(a w' / 2^31) q`: the rounded quotient is bits 31 to 62
//!   of `a w' + 2^30`, shifted down for the even lanes and up by one for the odd ones, whose
//!   upper halves are then in place; `a w` and the quotient times `q` are low products
//!   (`vpmulld`). 11 instructions, and one more where each lane has its own constant.
//! - A reduction, `a - floor((a v + 2^58) / 2^59) q`, which is the portable lanes' two shifts in
//!   one: the quotient is the top five bits of each sum, an arithmetic shift of the upper halves.
//!   10 instructions.
//! - A Montgomery product: `m q` has the low half of `a b`, so `(a b - m q) / 2^32` is the
//!   difference of the upper halves, which is what the portable lanes' halved difference of the
//!   doubled high products comes to. `m` is only read by a product of its low half, so it is
//!   the low half of an unsigned product (`vpmuludq`) rather than a low product. 12 instructions.
//!
//! The counts are of the instructions as written here, with the constants in registers.
//!
//! # Speed
//!
//! Measured on GitHub's x86-64 runners (`bench/tune`), a product by these lanes took 0.22 to
//! 0.28 of the time of one by the portable lanes at 16,000 limbs on EPYC 7763, 9V74 and 9V45, and
//! 0.21 to 0.26 at 130,000; against Toom's methods 0.27 to 0.30 and 0.15 to 0.17 there, and 0.43
//! and 0.24 on a Xeon 8573C. The thresholds of the transforms follow: see `FFT_MUL` in
//! `portable.rs`.
//!
//! # The lanes of eight
//!
//! The passes of two levels ([`Lanes::forward_pair`] and [`Lanes::inverse_pair`]) have one
//! twiddle for a block of at least 32 values, and the pointwise products none, so they run on
//! vectors of eight lanes, each lane as the vectors of four compute it. The last four levels,
//! whose vectors are transposed and take a twiddle a lane, the residues and the scaling stay on
//! vectors of four.

use super::{Crt, Lanes, Prime};
use core::arch::x86_64::*;

/// Whether the CPU has AVX2, which these lanes need: looked up once, by the standard library.
#[inline(always)]
pub(super) fn avx2() -> bool {
    !cfg!(a_baseline) && std::is_x86_feature_detected!("avx2")
}

/// A vector of four residues. Its operations are AVX2's: it is to be used only in what runs
/// after [`avx2`] has told that the CPU has them, inlined into functions compiled for them.
#[derive(Clone, Copy)]
pub(super) struct Avx(__m128i);

/// The constants of a prime, each in the eight lanes of a vector, whose lower half serves the
/// vectors of four.
#[derive(Clone, Copy)]
pub(super) struct Constants {
    q: __m256i,
    v: __m256i,
    qinv: __m256i,
}

impl Constants {
    /// `q` in four lanes.
    #[inline(always)]
    fn q(self) -> __m128i {
        // SAFETY: AVX2, as the type requires.
        unsafe { _mm256_castsi256_si128(self.q) }
    }

    /// `v` in four lanes.
    #[inline(always)]
    fn v(self) -> __m128i {
        // SAFETY: AVX2, as the type requires.
        unsafe { _mm256_castsi256_si128(self.v) }
    }

    /// `qinv` in four lanes.
    #[inline(always)]
    fn qinv(self) -> __m128i {
        // SAFETY: AVX2, as the type requires.
        unsafe { _mm256_castsi256_si128(self.qinv) }
    }
}

/// `a w - round(a wp / 2^31) q` in each lane, from the 64-bit products `e` of the even lanes of
/// `a` by their `wp` and `o` of the odd ones.
///
/// # Safety
///
/// The CPU must have AVX2.
#[inline(always)]
unsafe fn times(a: __m128i, w: __m128i, e: __m128i, o: __m128i, q: __m128i) -> __m128i {
    // SAFETY: AVX2, as the caller guarantees.
    unsafe {
        let half = _mm_set1_epi64x(1 << 30);
        // Bits 31 to 62 of each sum: in the lower half for the even lanes, the upper for the odd.
        let te = _mm_srli_epi64::<31>(_mm_add_epi64(e, half));
        let to = _mm_slli_epi64::<1>(_mm_add_epi64(o, half));
        let t = _mm_blend_epi32::<0b1010>(te, to);
        _mm_sub_epi32(_mm_mullo_epi32(a, w), _mm_mullo_epi32(t, q))
    }
}

/// The lane `L` of `v` in every lane.
///
/// # Safety
///
/// The CPU must have AVX2.
#[inline(always)]
unsafe fn lane<const L: i32>(v: __m128i) -> __m128i {
    // SAFETY: AVX2, as the caller guarantees.
    unsafe {
        match L {
            0 => _mm_shuffle_epi32::<0x00>(v),
            1 => _mm_shuffle_epi32::<0x55>(v),
            2 => _mm_shuffle_epi32::<0xAA>(v),
            _ => _mm_shuffle_epi32::<0xFF>(v),
        }
    }
}

impl Lanes for Avx {
    type C = Constants;

    #[inline(always)]
    fn consts(p: &Prime) -> Constants {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            Constants {
                q: _mm256_set1_epi32(p.q),
                v: _mm256_set1_epi32(p.v),
                qinv: _mm256_set1_epi32(p.qinv),
            }
        }
    }

    #[inline(always)]
    unsafe fn load(p: *const i32) -> Self {
        // SAFETY: as the caller guarantees.
        unsafe { Avx(_mm_loadu_si128(p.cast())) }
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut i32) {
        // SAFETY: as the caller guarantees.
        unsafe { _mm_storeu_si128(p.cast(), self.0) }
    }

    #[inline(always)]
    unsafe fn load2(p: *const i32) -> (Self, Self) {
        // SAFETY: as the caller guarantees.
        unsafe {
            let x0 = _mm_castsi128_ps(_mm_loadu_si128(p.cast()));
            let x1 = _mm_castsi128_ps(_mm_loadu_si128(p.add(4).cast()));
            (
                Avx(_mm_castps_si128(_mm_shuffle_ps::<0x88>(x0, x1))),
                Avx(_mm_castps_si128(_mm_shuffle_ps::<0xDD>(x0, x1))),
            )
        }
    }

    #[inline(always)]
    unsafe fn load4(p: *const i32) -> (Self, Self, Self, Self) {
        // SAFETY: as the caller guarantees. The values by their index modulo 4 are the transpose
        // of the four vectors as they lie.
        let [a, b, c, d] = unsafe {
            Self::transpose([
                Self::load(p),
                Self::load(p.add(4)),
                Self::load(p.add(8)),
                Self::load(p.add(12)),
            ])
        };
        (a, b, c, d)
    }

    #[inline(always)]
    unsafe fn store2(a: Self, b: Self, p: *mut i32) {
        // SAFETY: as the caller guarantees.
        unsafe {
            _mm_storeu_si128(p.cast(), _mm_unpacklo_epi32(a.0, b.0));
            _mm_storeu_si128(p.add(4).cast(), _mm_unpackhi_epi32(a.0, b.0));
        }
    }

    #[inline(always)]
    unsafe fn pair(p: *const i32) -> Self {
        // SAFETY: as the caller guarantees.
        unsafe { Avx(_mm_loadl_epi64(p.cast())) }
    }

    #[inline(always)]
    fn splat(x: i32) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe { Avx(_mm_set1_epi32(x)) }
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe { Avx(_mm_add_epi32(self.0, o.0)) }
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe { Avx(_mm_sub_epi32(self.0, o.0)) }
    }

    #[inline(always)]
    fn mul(self, w: Self, wp: Self, c: Constants) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let e = _mm_mul_epi32(self.0, wp.0);
            let o = _mm_mul_epi32(_mm_srli_epi64::<32>(self.0), _mm_srli_epi64::<32>(wp.0));
            Avx(times(self.0, w.0, e, o, c.q()))
        }
    }

    #[inline(always)]
    fn mul_lanes<const LW: i32, const LP: i32>(self, v: Self, c: Constants) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let (w, wp) = (lane::<LW>(v.0), lane::<LP>(v.0));
            let e = _mm_mul_epi32(self.0, wp);
            let o = _mm_mul_epi32(_mm_srli_epi64::<32>(self.0), wp);
            Avx(times(self.0, w, e, o, c.q()))
        }
    }

    #[inline(always)]
    fn reduce(self, c: Constants) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let (a, v) = (self.0, c.v());
            let bias = _mm_set1_epi64x(1 << 58);
            let e = _mm_add_epi64(_mm_mul_epi32(a, v), bias);
            let o = _mm_add_epi64(_mm_mul_epi32(_mm_srli_epi64::<32>(a), v), bias);
            // The upper halves of the sums, then their top five bits: floor(sum / 2^59).
            let t = _mm_blend_epi32::<0b1010>(_mm_srli_epi64::<32>(e), o);
            let t = _mm_srai_epi32::<27>(t);
            Avx(_mm_sub_epi32(a, _mm_mullo_epi32(t, c.q())))
        }
    }

    #[inline(always)]
    fn mont(self, o: Self, c: Constants) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let (a, b, q, qinv) = (self.0, o.0, c.q(), c.qinv());
            let pe = _mm_mul_epi32(a, b);
            let po = _mm_mul_epi32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b));
            // m = a b qinv mod 2^32, in the lower half of each product.
            let me = _mm_mul_epu32(pe, qinv);
            let mo = _mm_mul_epu32(po, qinv);
            // a b - m q, a multiple of 2^32: its upper half.
            let de = _mm_sub_epi64(pe, _mm_mul_epi32(me, q));
            let d_o = _mm_sub_epi64(po, _mm_mul_epi32(mo, q));
            Avx(_mm_blend_epi32::<0b1010>(_mm_srli_epi64::<32>(de), d_o))
        }
    }

    #[inline(always)]
    fn transpose(v: [Self; 4]) -> [Self; 4] {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let a0 = _mm_unpacklo_epi32(v[0].0, v[1].0);
            let a1 = _mm_unpackhi_epi32(v[0].0, v[1].0);
            let a2 = _mm_unpacklo_epi32(v[2].0, v[3].0);
            let a3 = _mm_unpackhi_epi32(v[2].0, v[3].0);
            [
                Avx(_mm_unpacklo_epi64(a0, a2)),
                Avx(_mm_unpackhi_epi64(a0, a2)),
                Avx(_mm_unpacklo_epi64(a1, a3)),
                Avx(_mm_unpackhi_epi64(a1, a3)),
            ]
        }
    }

    #[inline(always)]
    fn normalize(self, c: Constants) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let negative = _mm_srai_epi32::<31>(self.0);
            Avx(_mm_add_epi32(self.0, _mm_and_si128(negative, c.q())))
        }
    }

    #[inline(always)]
    fn constants(self, f: f64) -> Self {
        // SAFETY: AVX2, as the type requires. The conversion rounds to nearest, ties to even,
        // the rounding mode Rust's code runs in.
        unsafe {
            let x = _mm256_mul_pd(_mm256_cvtepi32_pd(self.0), _mm256_set1_pd(f));
            Avx(_mm256_cvtpd_epi32(x))
        }
    }

    #[inline(always)]
    fn rev(self) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe { Avx(_mm_shuffle_epi32::<0x1B>(self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: AVX2, as the type requires.
        unsafe { Avx(_mm_sub_epi32(_mm_setzero_si128(), self.0)) }
    }

    #[inline(always)]
    unsafe fn forward_pair(a: *mut i32, l: usize, s: u32, w: *const i32, c: Constants) {
        // SAFETY: as the caller guarantees; a quarter of a block of 32 or more is a multiple of 8.
        unsafe {
            if l >> s >= 32 {
                forward_pair(a, l, s, w, c);
            } else {
                super::fwd4::<Self>(a, l, s, w, c);
            }
        }
    }

    #[inline(always)]
    unsafe fn inverse_pair(a: *mut i32, l: usize, s: u32, w: *const i32, c: Constants) {
        // SAFETY: as the caller guarantees; a quarter of a block of 32 or more is a multiple of 8.
        unsafe {
            if l >> s >= 32 {
                inverse_pair(a, l, s, w, c);
            } else {
                super::inv4::<Self>(a, l, s, w, c);
            }
        }
    }

    #[inline(always)]
    unsafe fn products(a: *mut i32, b: *const i32, l: usize, c: Constants) {
        let wide = l & !7;
        // SAFETY: as the caller guarantees: the vectors of eight lie below `l`, and the four
        // values left of a multiple of 4 after them.
        unsafe {
            for i in (0..wide).step_by(8) {
                Wide::load(a.add(i))
                    .mont(Wide::load(b.add(i)), c)
                    .store(a.add(i));
            }
            if wide < l {
                Self::load(a.add(wide))
                    .mont(Self::load(b.add(wide)), c)
                    .store(a.add(wide));
            }
        }
    }

    #[inline(always)]
    unsafe fn four<const ND: usize>(
        res: &[*const i32; 8],
        j: usize,
        c: &Crt,
        out: &mut [[u64; 8]; 4],
        o: usize,
    ) {
        // SAFETY: forwarded.
        unsafe { four::<ND>(res, j, c, out, o) }
    }
}

/// A vector of eight residues, each lane as [`Avx`] computes it.
#[derive(Clone, Copy)]
struct Wide(__m256i);

/// A twiddle and its constant, each in every lane of a vector of eight.
#[derive(Clone, Copy)]
struct Twiddle(__m256i, __m256i);

impl Twiddle {
    /// The twiddle and the constant at `p`.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2; the 2 `i32`s at `p` must be valid for reads.
    #[inline(always)]
    unsafe fn at(p: *const i32) -> Twiddle {
        // SAFETY: as the caller guarantees.
        unsafe { Twiddle(_mm256_set1_epi32(*p), _mm256_set1_epi32(*p.add(1))) }
    }
}

impl Wide {
    /// Eight values at `p`.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2; the 8 `i32`s at `p` must be valid for reads.
    #[inline(always)]
    unsafe fn load(p: *const i32) -> Wide {
        // SAFETY: as the caller guarantees.
        unsafe { Wide(_mm256_loadu_si256(p.cast())) }
    }

    /// Stores the eight values at `p`.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2; the 8 `i32`s at `p` must be valid for writes.
    #[inline(always)]
    unsafe fn store(self, p: *mut i32) {
        // SAFETY: as the caller guarantees.
        unsafe { _mm256_storeu_si256(p.cast(), self.0) }
    }

    /// The sums, modulo `2^32`.
    #[inline(always)]
    fn add(self, o: Wide) -> Wide {
        // SAFETY: AVX2, as the type requires.
        unsafe { Wide(_mm256_add_epi32(self.0, o.0)) }
    }

    /// The differences, modulo `2^32`.
    #[inline(always)]
    fn sub(self, o: Wide) -> Wide {
        // SAFETY: AVX2, as the type requires.
        unsafe { Wide(_mm256_sub_epi32(self.0, o.0)) }
    }

    /// The products by the twiddle `z`, as [`Lanes::mul_lanes`] of four lanes.
    #[inline(always)]
    fn mul(self, z: Twiddle, c: Constants) -> Wide {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let a = self.0;
            let half = _mm256_set1_epi64x(1 << 30);
            let e = _mm256_mul_epi32(a, z.1);
            let o = _mm256_mul_epi32(_mm256_srli_epi64::<32>(a), z.1);
            let te = _mm256_srli_epi64::<31>(_mm256_add_epi64(e, half));
            let to = _mm256_slli_epi64::<1>(_mm256_add_epi64(o, half));
            let t = _mm256_blend_epi32::<0b1010_1010>(te, to);
            Wide(_mm256_sub_epi32(
                _mm256_mullo_epi32(a, z.0),
                _mm256_mullo_epi32(t, c.q),
            ))
        }
    }

    /// The values reduced, as [`Lanes::reduce`] of four lanes.
    #[inline(always)]
    fn reduce(self, c: Constants) -> Wide {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let a = self.0;
            let bias = _mm256_set1_epi64x(1 << 58);
            let e = _mm256_add_epi64(_mm256_mul_epi32(a, c.v), bias);
            let o = _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64::<32>(a), c.v), bias);
            let t = _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<32>(e), o);
            let t = _mm256_srai_epi32::<27>(t);
            Wide(_mm256_sub_epi32(a, _mm256_mullo_epi32(t, c.q)))
        }
    }

    /// The Montgomery products, as [`Lanes::mont`] of four lanes.
    #[inline(always)]
    fn mont(self, o: Wide, c: Constants) -> Wide {
        // SAFETY: AVX2, as the type requires.
        unsafe {
            let (a, b) = (self.0, o.0);
            let pe = _mm256_mul_epi32(a, b);
            let po = _mm256_mul_epi32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(b));
            let me = _mm256_mul_epu32(pe, c.qinv);
            let mo = _mm256_mul_epu32(po, c.qinv);
            let de = _mm256_sub_epi64(pe, _mm256_mul_epi32(me, c.q));
            let d_o = _mm256_sub_epi64(po, _mm256_mul_epi32(mo, c.q));
            Wide(_mm256_blend_epi32::<0b1010_1010>(
                _mm256_srli_epi64::<32>(de),
                d_o,
            ))
        }
    }
}

/// The forward levels `s` and `s + 1` as the transforms' `fwd4` runs them, eight lanes at a
/// time.
///
/// # Safety
///
/// As for `fwd4`, with `l >> s >= 32`, on a CPU that has AVX2.
#[inline(always)]
unsafe fn forward_pair(a: *mut i32, l: usize, s: u32, w: *const i32, c: Constants) {
    let m = l >> s;
    let qr = m >> 2;
    // SAFETY: as in `fwd4`; the twiddles `Z[2b]` and `Z[2b + 1]` are the two pairs at `4b`.
    unsafe {
        for b in 0..(1usize << s) {
            let z1 = Twiddle::at(w.add(2 * b));
            let (z2, z3) = (Twiddle::at(w.add(4 * b)), Twiddle::at(w.add(4 * b + 2)));
            let base = a.add(b * m);
            for j in (0..qr).step_by(8) {
                let p0 = base.add(j);
                let a0 = Wide::load(p0).reduce(c);
                let a1 = Wide::load(p0.add(qr));
                let t2 = Wide::load(p0.add(2 * qr)).mul(z1, c);
                let t3 = Wide::load(p0.add(3 * qr)).mul(z1, c);
                let (b0, b2) = (a0.add(t2), a0.sub(t2));
                let u1 = a1.add(t3).mul(z2, c);
                let u3 = a1.sub(t3).mul(z3, c);
                b0.add(u1).store(p0);
                b0.sub(u1).store(p0.add(qr));
                b2.add(u3).store(p0.add(2 * qr));
                b2.sub(u3).store(p0.add(3 * qr));
            }
        }
    }
}

/// The inverse levels `s + 1` and `s` as the transforms' `inv4` runs them, eight lanes at a
/// time.
///
/// # Safety
///
/// As for `inv4`, with `l >> s >= 32`, on a CPU that has AVX2.
#[inline(always)]
unsafe fn inverse_pair(a: *mut i32, l: usize, s: u32, w: *const i32, c: Constants) {
    let m = l >> s;
    let qr = m >> 2;
    // SAFETY: as in `forward_pair`.
    unsafe {
        for b in 0..(1usize << s) {
            let z1 = Twiddle::at(w.add(2 * b));
            let (z2, z3) = (Twiddle::at(w.add(4 * b)), Twiddle::at(w.add(4 * b + 2)));
            let base = a.add(b * m);
            for j in (0..qr).step_by(8) {
                let p0 = base.add(j);
                let a0 = Wide::load(p0);
                let a1 = Wide::load(p0.add(qr));
                let a2 = Wide::load(p0.add(2 * qr));
                let a3 = Wide::load(p0.add(3 * qr));
                let b0 = a0.add(a1).reduce(c);
                let b1 = a0.sub(a1).mul(z2, c);
                let b2 = a2.add(a3).reduce(c);
                let b3 = a2.sub(a3).mul(z3, c);
                b0.add(b2).store(p0);
                b1.add(b3).store(p0.add(qr));
                b0.sub(b2).mul(z1, c).store(p0.add(2 * qr));
                b1.sub(b3).mul(z1, c).store(p0.add(3 * qr));
            }
        }
    }
}

/// Sets `out[e][o..o + 4]` to limb `e` of the coefficients `j..j + 4` of the product, from their
/// residues in `[0, q_i)` at `res[i] + j`, as the portable lanes do: the `ND` digits of
/// `sum y_i (P / q_i) + k (-P)`, each accumulated in the four 64-bit lanes of a vector, a lane a
/// coefficient (`vpmuludq` by a digit of the constants in every lane), the carries moved up, and
/// pairs of digits made limbs.
///
/// # Safety
///
/// The residues `j..j + 4` of each prime must be valid for reads, on a CPU that has AVX2.
#[inline(always)]
unsafe fn four<const ND: usize>(
    res: &[*const i32; 8],
    j: usize,
    c: &Crt,
    out: &mut [[u64; 8]; 4],
    o: usize,
) {
    // SAFETY: as the caller guarantees; the limbs written are four of the eight of a row.
    unsafe {
        let zero = _mm256_setzero_si256();
        let (mut acc, mut f) = ([zero; 8], zero);
        for (i, r) in res.iter().enumerate().take(c.np) {
            let y = _mm256_cvtepu32_epi64(_mm_loadu_si128(r.add(j).cast()));
            f = _mm256_add_epi64(
                f,
                _mm256_mul_epu32(y, _mm256_set1_epi64x(i64::from(c.ci[i]))),
            );
            for (a, &m) in acc.iter_mut().zip(&c.m[i]).take(ND) {
                *a = _mm256_add_epi64(*a, _mm256_mul_epu32(y, _mm256_set1_epi64x(i64::from(m))));
            }
        }
        // k = floor((sum y_i floor(2^60 / q_i) + 2^58) / 2^60).
        let k = _mm256_srli_epi64::<60>(_mm256_add_epi64(f, _mm256_set1_epi64x(1 << 58)));
        for (a, &p) in acc.iter_mut().zip(&c.pneg).take(ND) {
            *a = _mm256_add_epi64(*a, _mm256_mul_epu32(k, _mm256_set1_epi64x(i64::from(p))));
        }
        for d in 1..ND {
            acc[d] = _mm256_add_epi64(acc[d], _mm256_srli_epi64::<32>(acc[d - 1]));
        }
        let low = _mm256_set1_epi64x(0xFFFF_FFFF);
        for e in 0..ND.div_ceil(2) {
            let mut limb = _mm256_and_si256(acc[2 * e], low);
            if 2 * e + 1 < ND {
                limb = _mm256_or_si256(limb, _mm256_slli_epi64::<32>(acc[2 * e + 1]));
            }
            _mm256_storeu_si256(out[e].as_mut_ptr().add(o).cast(), limb);
        }
    }
}
