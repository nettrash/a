//! Number-theoretic transforms on AVX2 lanes of `f64`, for the CPUs of x86-64 that have AVX2 and
//! FMA: the products of numbers take them there in place of the transforms on lanes of `i32`,
//! and so do the products of polynomials modulo a word and of polynomials of integers.
//!
//! # Why not the lanes of `i32`
//!
//! The NEON transforms hold a residue modulo a prime below `2^29` in a 32-bit lane and multiply
//! by a constant in three instructions (`sqrdmulh`, `mul`, `mls`). AVX2 has neither a rounding
//! doubling high product nor any high half of a 32-bit product on every lane: the same step
//! takes two `vpmuldq`, two shifts, a blend, two `vpmulld` (two operations each on Intel's
//! cores) and a subtraction, about ten operations for eight residues of 29 bits. A fused
//! multiply-add gives the exact low half of a product of two `f64`s, so a residue modulo a prime
//! below `2^50` in a lane of `f64` is multiplied by a constant in six operations for four
//! residues of 50 bits, and a product needs fewer primes: one where the lanes of `i32` take
//! two, two for three, three for six. This is the arithmetic of FLINT's `fft_small`.
//!
//! # The arithmetic
//!
//! A residue modulo a prime `p < 2^50` is an integer held exactly in an `f64`, of magnitude
//! below `8p < 2^53`. With a twiddle `w`, `|w| <= p / 2 + 1`, and `w' = w / p` rounded, the
//! product of `a` by `w` is `q = round(a w')`, `h = a w` rounded, `l = a w - h` (a fused
//! multiply-subtract, exact) and `r = (h - q p) + l`: for `|a| <= B p`, the computed `a w'` is
//! within `B / 8` of `a w / p` (`|a w / p| < B 2^49`, and two roundings of `2^-53` each), so
//! `|r| <= (1 / 2 + B / 8) p`, an integer that `h - q p` (fused, an integer below `2^53`) and
//! the sum give exactly. A reduction, `a - round(a / p) p`, leaves at most `p / 2` and a few
//! units. A product of two reduced variables takes `q = round(h / p)` from `h` itself.
//!
//! # The transforms
//!
//! As the transforms of the multiplication: Cooley and Tukey's butterflies forward and
//! Gentleman and Sande's back, on the roots in bit-reversed order (one table of `L / 2`
//! twiddles serves every level), two levels at a time on four vectors, the last four levels of
//! each block of 16 in registers with a transpose between, which leaves the transform in that
//! order. In units of `p`: the residues enter at most `0.53`; the forward step reduces the first
//! of its four vectors, which keeps every value at most `1.57 / (1 - 0.27) = 2.13` and the
//! operands of its products at most `2.9`; the pointwise product reduces both operands and
//! gives at most `0.6`; the inverse step reduces its two sums and stays at most `2`, the
//! operands of its products at most `4`. The first step of a transform, whose twiddles are 1
//! but for a fourth root of unity, skips the other products.
//!
//! # Three quarters of a transform
//!
//! Two of the five primes have no third root of unity, so a transform of `3 2^j` points is
//! not one of a radix of three. The points of `2^k` are the roots of
//! `x^L - 1 = (x^(L / 2) - 1) (x^(L / 4) - i) (x^(L / 4) + i)` for the fourth root of unity `i`,
//! and the transforms split a polynomial by these factors at their first two levels: a
//! product of up to `3 L / 4` coefficients is known by its values at the roots of the first two,
//! a transform of half the length and one of a quarter, the third block of the second level
//! ([`forward_short`]). The inverses give the product modulo each, and one pass joins them
//! ([`inverse_short`]). A product whose coefficients are past a power of two by less than a half
//! takes these, for three quarters of the cost, where it took the whole transform of the next
//! power or the next cut.
//!
//! # The products of numbers
//!
//! A number is cut into coefficients of 64 bits for three primes, of 88 for four or of 112 for
//! five ([`CUTS`]), whichever takes the fewest points of transforms for the operands, of a power
//! of two or of three quarters of one: a limb a coefficient needs no cutting, and the others
//! take the lengths between.
//! The last pass multiplies each residue by `mu = L^-1 (P / p_i)^-1` and moves it to
//! `[0, p_i)`: `y_i`. A coefficient of the product is `c = sum y_i (P / p_i) - k P` for
//! `k = floor(sum y_i / p_i)`, which a sum of `f64`s and a quarter give as `c < P / 2`, and the
//! coefficients are added `w` bits apart, the carries kept in a sum of three or four limbs.
//! The residues modulo a word and the integer coefficients of the polynomials are with them.
//!
//! # The working memory
//!
//! The rows of residues, the transform of the second operand, the twiddles of a long transform
//! and the digits of the operands are one buffer, and a thread keeps the buffer of its last
//! product for the next one, up to 512 MiB ([`KEEP`]); a longer one is freed with the product,
//! and all of it with the thread. Memory taken from the system at every product is paid for in
//! the faults of its pages: glibc gives back what is past 32 MiB at once, and on an EPYC 9V74 a
//! fresh buffer was 20 to 30 % of every product of numbers from 393,216 limbs each (12 ms of
//! 57 ms there, 183 ms of 849 ms at `2^22` limbs), 0.2 % below. On Linux a new buffer of 32 MiB
//! or more is also given to the kernel as one to back by huge pages (`madvise`, the one call
//! of the library into the C library, which the standard library links): a seventh of the
//! faults' time, for the buffers a thread does not keep and for the first product of one that
//! it does.

use core::arch::x86_64::*;
use core::cell::Cell;
use std::sync::OnceLock;

// Products of polynomials of coefficients of several limbs, cut into pieces.
#[path = "fma/pieces.rs"]
pub(crate) mod pieces;

/// The longest transform, `2^24` points: of a product of numbers of 29.3 million limbs together,
/// 14.6 million each. The products of polynomials stop at `2^21` points, as the transforms on
/// the other lanes.
pub(crate) const MAX_K: u32 = 24;

/// The shortest transform, `2^4` points: the last four levels run on blocks of 16.
pub(crate) const MIN_K: u32 = 4;

/// The points of a block that the transforms finish before the next one: 64 KiB, inside the
/// second level of the cache. Not measured on x86-64.
pub(crate) const BLOCK: usize = 1 << 13;

/// Up to transforms of `2^TWIDDLE_K` points, the twiddles of a prime are read from a table built
/// once for it (256 KiB): a longer transform builds its own.
pub(crate) const TWIDDLE_K: u32 = 14;

/// The primes, the five largest of the form `c 2^25 + 1` below `2^50`, the largest first, and a
/// generator of the multiplicative group of each: up to four for a product modulo a word, and
/// five for the largest integer coefficients.
pub(crate) const PRIMES: [(u64, u64); 5] = [
    (1_125_899_437_080_577, 5),
    (1_125_899_302_862_849, 3),
    (1_125_898_195_566_593, 3),
    (1_125_897_625_141_249, 29),
    (1_125_896_819_834_881, 14),
];

/// `a b mod q`.
pub(crate) const fn mul_mod(a: u64, b: u64, q: u64) -> u64 {
    ((a as u128 * b as u128) % q as u128) as u64
}

/// `b^e mod q`.
pub(crate) const fn pow_mod(b: u64, mut e: u64, q: u64) -> u64 {
    let (mut r, mut x) = (1, b % q);
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, x, q);
        }
        x = mul_mod(x, x, q);
        e >>= 1;
    }
    r
}

/// `x mod q` as the representative of least magnitude.
pub(crate) const fn centred(x: u64, q: u64) -> f64 {
    let x = x % q;
    if x > q / 2 {
        -((q - x) as f64)
    } else {
        x as f64
    }
}

/// The constants of a prime.
pub(crate) struct Prime {
    /// The prime.
    pub(crate) q: u64,
    /// The prime and its reciprocal.
    pub(crate) p: f64,
    pub(crate) pinv: f64,
    /// A root of unity of order `2^j`, for `j <= 24`.
    pub(crate) roots: [f64; MAX_K as usize + 1],
    /// `2^-k mod p`, for `k <= 24`.
    pub(crate) inv2k: [f64; MAX_K as usize + 1],
    /// `2^32 mod p`.
    pub(crate) t32: f64,
    /// `(P / p)^-1 mod p` for the product `P` of the first `np` primes, at `np`.
    pub(crate) crt: [f64; 6],
}

/// The constants of prime `i`.
pub(crate) const fn prime(i: usize) -> Prime {
    let (q, g) = PRIMES[i];
    let root = pow_mod(g, (q - 1) >> MAX_K, q);
    let mut roots = [0.0; MAX_K as usize + 1];
    let mut inv2k = [0.0; MAX_K as usize + 1];
    let mut j = 0;
    while j <= MAX_K as usize {
        roots[j] = centred(pow_mod(root, 1 << (MAX_K as usize - j), q), q);
        inv2k[j] = centred(pow_mod(q.div_ceil(2), j as u64, q), q);
        j += 1;
    }
    let mut crt = [0.0; 6];
    let mut np = i + 1;
    while np <= 5 {
        let mut rem = 1;
        let mut j = 0;
        while j < np {
            if j != i {
                rem = mul_mod(rem, PRIMES[j].0 % q, q);
            }
            j += 1;
        }
        crt[np] = centred(pow_mod(rem, q - 2, q), q);
        np += 1;
    }
    Prime {
        q,
        p: q as f64,
        pinv: 1.0 / q as f64,
        roots,
        inv2k,
        t32: centred(1 << 32, q),
        crt,
    }
}

/// The constants of the primes, computed when the crate is compiled.
pub(crate) static DATA: [Prime; 5] = [prime(0), prime(1), prime(2), prime(3), prime(4)];

/// The first prime, and the product of the first two.
pub(crate) const P1: u128 = PRIMES[0].0 as u128;
pub(crate) const P2: u128 = PRIMES[0].0 as u128 * PRIMES[1].0 as u128;

/// The primes a product takes for a shorter operand of `m` coefficients modulo `n`: the fewest
/// whose product is more than `2 m (n - 1)^2`, twice the largest sum of products.
pub(crate) fn primes(m: usize, n: u64) -> usize {
    let sq = u128::from(n - 1) * u128::from(n - 1);
    if let Some(bound) = sq.checked_mul(2 * m as u128) {
        if bound < P1 {
            return 1;
        }
        if bound < P2 {
            return 2;
        }
    }
    // The product of three primes, less a part in 2^30 for the roundings here.
    let p3 = DATA[0].p * DATA[1].p * DATA[2].p * (1.0 - 1.0 / (1u64 << 30) as f64);
    let b = (n - 1) as f64;
    if b * b * (2 * m) as f64 * (1.0 + 1.0 / (1u64 << 30) as f64) < p3 {
        3
    } else {
        4
    }
}

/// A prime and its reciprocal in every lane.
#[derive(Clone, Copy)]
pub(crate) struct Lanes {
    pub(crate) p: __m256d,
    pub(crate) pinv: __m256d,
}

/// `2^52`, whose sum with an integer below it holds the integer in the low bits.
pub(crate) const MAGIC: f64 = 4_503_599_627_370_496.0;

/// The nearest integers.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn round(x: __m256d) -> __m256d {
    _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
}

/// `a - round(a / p) p`: at most `p / 2` and a few units, for `|a| <= 8p`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn reduce(a: __m256d, c: Lanes) -> __m256d {
    _mm256_fnmadd_pd(round(_mm256_mul_pd(a, c.pinv)), c.p, a)
}

/// `a w mod p` for the twiddle `w` and `wp = w / p`: at most `(1 / 2 + B / 8) p` for
/// `|a| <= B p`, `B <= 4`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn mulw(a: __m256d, w: __m256d, wp: __m256d, c: Lanes) -> __m256d {
    let q = round(_mm256_mul_pd(a, wp));
    let h = _mm256_mul_pd(a, w);
    let l = _mm256_fmsub_pd(a, w, h);
    _mm256_add_pd(_mm256_fnmadd_pd(q, c.p, h), l)
}

/// `a b mod p` for `|a|, |b|` at most `p / 2` and a few units: at most `0.6 p`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn mulmod(a: __m256d, b: __m256d, c: Lanes) -> __m256d {
    let h = _mm256_mul_pd(a, b);
    let q = round(_mm256_mul_pd(h, c.pinv));
    let l = _mm256_fmsub_pd(a, b, h);
    _mm256_add_pd(_mm256_fnmadd_pd(q, c.p, h), l)
}

/// `a b mod p` of two values, as [`mulmod`], reduced.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn mulmod1(a: f64, b: f64, d: &Prime) -> f64 {
    let c = Lanes {
        p: _mm256_set1_pd(d.p),
        pinv: _mm256_set1_pd(d.pinv),
    };
    let r = reduce(mulmod(_mm256_set1_pd(a), _mm256_set1_pd(b), c), c);
    _mm256_cvtsd_f64(r)
}

/// The integers below `2^52` of the 64-bit lanes as `f64`s.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn to_f64(v: __m256i) -> __m256d {
    let m = _mm256_set1_pd(MAGIC);
    _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(v, _mm256_castpd_si256(m))),
        m,
    )
}

/// The integers in `[0, 2^52)` of the lanes of `f64` as 64-bit integers.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn to_u64(x: __m256d) -> __m256i {
    let m = _mm256_set1_pd(MAGIC);
    _mm256_xor_si256(
        _mm256_castpd_si256(_mm256_add_pd(x, m)),
        _mm256_castpd_si256(m),
    )
}

/// The values of `(-p, p)` moved to `[0, p)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn normalize(x: __m256d, p: __m256d) -> __m256d {
    let negative = _mm256_cmp_pd::<_CMP_LT_OQ>(x, _mm256_setzero_pd());
    _mm256_add_pd(x, _mm256_and_pd(negative, p))
}

/// A twiddle and its quotient by `p` in every lane.
#[derive(Clone, Copy)]
pub(crate) struct Tw {
    pub(crate) w: __m256d,
    pub(crate) wp: __m256d,
}

/// The forward step of two levels on four vectors: the first reduced; `z1` the twiddle of the
/// block, `z2` and `z3` those of its halves.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn fwd(a: [__m256d; 4], z1: Tw, z2: Tw, z3: Tw, c: Lanes) -> [__m256d; 4] {
    let a0 = reduce(a[0], c);
    let t2 = mulw(a[2], z1.w, z1.wp, c);
    let t3 = mulw(a[3], z1.w, z1.wp, c);
    let (b0, b2) = (_mm256_add_pd(a0, t2), _mm256_sub_pd(a0, t2));
    let u1 = mulw(_mm256_add_pd(a[1], t3), z2.w, z2.wp, c);
    let u3 = mulw(_mm256_sub_pd(a[1], t3), z3.w, z3.wp, c);
    [
        _mm256_add_pd(b0, u1),
        _mm256_sub_pd(b0, u1),
        _mm256_add_pd(b2, u3),
        _mm256_sub_pd(b2, u3),
    ]
}

/// The inverse step of two levels on four vectors, with the inverse twiddles: the two sums of
/// the first level reduced.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn inv(a: [__m256d; 4], z1: Tw, z2: Tw, z3: Tw, c: Lanes) -> [__m256d; 4] {
    let b0 = reduce(_mm256_add_pd(a[0], a[1]), c);
    let b1 = mulw(_mm256_sub_pd(a[0], a[1]), z2.w, z2.wp, c);
    let b2 = reduce(_mm256_add_pd(a[2], a[3]), c);
    let b3 = mulw(_mm256_sub_pd(a[2], a[3]), z3.w, z3.wp, c);
    [
        _mm256_add_pd(b0, b2),
        _mm256_add_pd(b1, b3),
        mulw(_mm256_sub_pd(b0, b2), z1.w, z1.wp, c),
        mulw(_mm256_sub_pd(b1, b3), z1.w, z1.wp, c),
    ]
}

/// The 4 by 4 transpose: lane `e` of vector `j` becomes lane `j` of vector `e`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn transpose(v: [__m256d; 4]) -> [__m256d; 4] {
    let t0 = _mm256_unpacklo_pd(v[0], v[1]);
    let t1 = _mm256_unpackhi_pd(v[0], v[1]);
    let t2 = _mm256_unpacklo_pd(v[2], v[3]);
    let t3 = _mm256_unpackhi_pd(v[2], v[3]);
    [
        _mm256_permute2f128_pd::<0x20>(t0, t2),
        _mm256_permute2f128_pd::<0x20>(t1, t3),
        _mm256_permute2f128_pd::<0x31>(t0, t2),
        _mm256_permute2f128_pd::<0x31>(t1, t3),
    ]
}

/// The tables of the twiddles of a prime: `Z[b]` and `Z[b] / p` for `b < L / 2`, and the same of
/// the inverses.
#[derive(Clone, Copy)]
pub(crate) struct Twiddles {
    pub(crate) w: *const f64,
    pub(crate) wp: *const f64,
    pub(crate) iw: *const f64,
    pub(crate) iwp: *const f64,
}

impl Twiddles {
    /// The forward twiddle `Z[b]` in every lane.
    ///
    /// # Safety
    ///
    /// `b` must lie in the tables.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn fw(&self, b: usize) -> Tw {
        // SAFETY: as the caller guarantees.
        unsafe {
            Tw {
                w: _mm256_broadcast_sd(&*self.w.add(b)),
                wp: _mm256_broadcast_sd(&*self.wp.add(b)),
            }
        }
    }

    /// The inverse twiddle of block `b` in every lane.
    ///
    /// # Safety
    ///
    /// `b` must lie in the tables.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn bw(&self, b: usize) -> Tw {
        // SAFETY: as the caller guarantees.
        unsafe {
            Tw {
                w: _mm256_broadcast_sd(&*self.iw.add(b)),
                wp: _mm256_broadcast_sd(&*self.iwp.add(b)),
            }
        }
    }
}

/// The four twiddles at `w + b` and their quotients at `wp + b`, a lane each.
///
/// # Safety
///
/// The four values at each must be valid for reads.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn four(w: *const f64, wp: *const f64, b: usize) -> Tw {
    // SAFETY: as the caller guarantees.
    unsafe {
        Tw {
            w: _mm256_loadu_pd(w.add(b)),
            wp: _mm256_loadu_pd(wp.add(b)),
        }
    }
}

/// The eight twiddles at `w + b` by their parity: the even ones, a lane each, then the odd
/// ones, with their quotients.
///
/// # Safety
///
/// The eight values at each must be valid for reads.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn eight(w: *const f64, wp: *const f64, b: usize) -> (Tw, Tw) {
    // SAFETY: as the caller guarantees.
    unsafe {
        let (w0, w1) = (_mm256_loadu_pd(w.add(b)), _mm256_loadu_pd(w.add(b + 4)));
        let (p0, p1) = (_mm256_loadu_pd(wp.add(b)), _mm256_loadu_pd(wp.add(b + 4)));
        let even = Tw {
            w: _mm256_permute4x64_pd::<0xd8>(_mm256_unpacklo_pd(w0, w1)),
            wp: _mm256_permute4x64_pd::<0xd8>(_mm256_unpacklo_pd(p0, p1)),
        };
        let odd = Tw {
            w: _mm256_permute4x64_pd::<0xd8>(_mm256_unpackhi_pd(w0, w1)),
            wp: _mm256_permute4x64_pd::<0xd8>(_mm256_unpackhi_pd(p0, p1)),
        };
        (even, odd)
    }
}

/// Builds the twiddles of transforms of up to `2h` points modulo the prime `d`: `Z[b]` at
/// `t[b]`, `Z[b] / p` at `t[h + b]`, the inverses at `t[2h + b]` and their quotients at
/// `t[3h + b]`, for `b < h`. `Z[0] = 1` and `Z[2^i + c] = Z[c] w` for a root `w` of order
/// `2^(i+2)`; `Z[b]^-1 = -Z[3 2^i - 1 - b]` for `b` in `[2^i, 2^(i+1))`.
///
/// # Safety
///
/// `h` is a power of two, at least 8 and at most `2^23`; the `4h` values at `t` must be valid
/// for writes.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn twiddles(t: *mut f64, h: usize, d: &Prime) {
    let c = Lanes {
        p: _mm256_set1_pd(d.p),
        pinv: _mm256_set1_pd(d.pinv),
    };
    // SAFETY: every access lies in the four tables of `h` values at `t`.
    unsafe {
        let (w4, w8) = (d.roots[2], d.roots[3]);
        *t = 1.0;
        *t.add(1) = w4;
        *t.add(2) = w8;
        *t.add(3) = mulmod1(w4, w8, d);
        let (mut n, mut i) = (4, 2);
        while n < h {
            let w = _mm256_set1_pd(d.roots[i + 2]);
            let wp = _mm256_set1_pd(d.roots[i + 2] / d.p);
            for j in (0..n).step_by(4) {
                let z = reduce(mulw(_mm256_loadu_pd(t.add(j)), w, wp, c), c);
                _mm256_storeu_pd(t.add(n + j), z);
            }
            n *= 2;
            i += 1;
        }
        for j in (0..h).step_by(4) {
            let z = _mm256_loadu_pd(t.add(j));
            _mm256_storeu_pd(t.add(h + j), _mm256_div_pd(z, c.p));
        }
        let (iw, iwp) = (t.add(2 * h), t.add(3 * h));
        *iw = 1.0;
        *iwp = *t.add(h);
        let mut n = 1;
        while n < h {
            for j in 0..n {
                *iw.add(n + j) = -*t.add(2 * n - 1 - j);
                *iwp.add(n + j) = -*t.add(h + 2 * n - 1 - j);
            }
            n *= 2;
        }
    }
}

/// The most values of a buffer that a thread keeps between products: 512 MiB, which the square
/// of a number of `2^22` limbs and the product of two of 3 million limbs each need; the product
/// of two of `2^22` limbs each, with the digits of both, is past it.
pub(crate) const KEEP: usize = 1 << 26;

thread_local! {
    /// The buffer of the last product of this thread, of up to [`KEEP`] values, empty while a
    /// product has it.
    static KEPT: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
}

/// The values from which a new buffer asks the kernel for huge pages: 32 MiB, from where glibc
/// takes every allocation from the system.
const HUGE: usize = 1 << 22;

/// Room for `len` values, not set; from [`HUGE`] on Linux the kernel is asked to back it by
/// huge pages, one fault for 2 MiB in place of one for 4 KiB, where transparent huge pages
/// are on or left to `madvise`. Measured on an EPYC 9V45, a buffer written once took 0.13 to
/// 0.17 of the time without, 50 ms against 386 ms for 1 GiB. The advice changes nothing of
/// the memory, and a kernel that refuses it leaves the pages as they were.
fn room(len: usize) -> Vec<f64> {
    let v: Vec<f64> = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    if len >= HUGE {
        unsafe extern "C" {
            /// `madvise(2)` of the C library that the standard library links.
            fn madvise(
                addr: *mut core::ffi::c_void,
                len: usize,
                advice: core::ffi::c_int,
            ) -> core::ffi::c_int;
        }
        /// `MADV_HUGEPAGE` of Linux.
        const HUGE_PAGES: core::ffi::c_int = 14;
        let from = v.as_ptr() as usize;
        let (start, end) = (from.next_multiple_of(4096), (from + 8 * len) & !4095);
        if end > start {
            // SAFETY: whole pages inside the allocation, which the advice neither reads nor
            // writes; its result is of no use, as the buffer serves without it.
            unsafe { madvise(start as *mut core::ffi::c_void, end - start, HUGE_PAGES) };
        }
    }
    v
}

/// A buffer of `f64`s that starts at a multiple of 64 bytes, so that no vector of it lies across
/// two lines of the cache.
pub(crate) struct Buffer {
    pub(crate) v: Vec<f64>,
    pub(crate) off: usize,
    /// Whether the thread keeps the buffer when it is dropped.
    kept: bool,
}

impl Buffer {
    /// Room for `len` values, not set.
    pub(crate) fn new(len: usize) -> Buffer {
        let v = room(len + 8);
        let off = v.as_ptr().align_offset(64).min(8);
        Buffer {
            v,
            off,
            kept: false,
        }
    }

    /// Room for `len` values, not set, in the buffer the thread kept from its last product when
    /// that one is long enough, which the thread keeps again when this one is dropped: memory
    /// that the allocator takes from the system at every call costs a fifth to a third of a
    /// long product in the faults of its pages.
    pub(crate) fn lent(len: usize) -> Buffer {
        let mut v = KEPT.try_with(Cell::take).unwrap_or_default();
        if v.capacity() < len + 8 {
            // The shorter one is freed first, so that the two are never held together.
            drop(v);
            v = room(len + 8);
        }
        let off = v.as_ptr().align_offset(64).min(8);
        Buffer { v, off, kept: true }
    }

    /// The values of the buffer this thread keeps, for the tests.
    pub(crate) fn kept() -> usize {
        KEPT.try_with(|c| {
            let v = c.take();
            let n = v.capacity();
            c.set(v);
            n
        })
        .unwrap_or(0)
    }

    /// The first value.
    pub(crate) fn ptr(&mut self) -> *mut f64 {
        // SAFETY: `off <= 8`, inside the capacity.
        unsafe { self.v.as_mut_ptr().add(self.off) }
    }

    /// The first value, to read.
    pub(crate) fn const_ptr(&self) -> *const f64 {
        // SAFETY: `off <= 8`, inside the capacity.
        unsafe { self.v.as_ptr().add(self.off) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.kept && self.v.capacity() <= KEEP + 8 {
            let v = core::mem::take(&mut self.v);
            // Freed with the closure where the thread is past its own end.
            let _ = KEPT.try_with(move |c| c.set(v));
        }
    }
}

/// The tables of [`TWIDDLE_K`], built at the first product that takes each prime.
pub(crate) static TABLES: [OnceLock<Buffer>; 5] = [const { OnceLock::new() }; 5];

/// The twiddles of the prime `i` for transforms of up to `2^TWIDDLE_K` points.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn cached(i: usize) -> Twiddles {
    let h = 1usize << (TWIDDLE_K - 1);
    let table = TABLES[i].get_or_init(|| {
        let mut b = Buffer::new(4 * h);
        // SAFETY: the buffer holds the `4h` values; AVX2 and FMA as the caller guarantees.
        unsafe { twiddles(b.ptr(), h, &DATA[i]) };
        b
    });
    let t = table.const_ptr();
    // SAFETY: the four tables of `h` values lie in the buffer.
    unsafe {
        Twiddles {
            w: t,
            wp: t.add(h),
            iw: t.add(2 * h),
            iwp: t.add(3 * h),
        }
    }
}

// The transforms

/// The first forward level of an odd number of them: sums and differences `l / 2` apart.
///
/// # Safety
///
/// `l >= 16`, a power of two; the `l` values at `a` must be valid for reads and writes.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwd2(a: *mut f64, l: usize) {
    let h = l / 2;
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..h).step_by(4) {
            let (x, y) = (_mm256_load_pd(a.add(j)), _mm256_load_pd(a.add(j + h)));
            _mm256_store_pd(a.add(j), _mm256_add_pd(x, y));
            _mm256_store_pd(a.add(j + h), _mm256_sub_pd(x, y));
        }
    }
}

/// The last inverse level of an odd number of them, reduced.
///
/// # Safety
///
/// As for [`fwd2`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn inv2(a: *mut f64, l: usize, c: Lanes) {
    let h = l / 2;
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..h).step_by(4) {
            let (x, y) = (_mm256_load_pd(a.add(j)), _mm256_load_pd(a.add(j + h)));
            _mm256_store_pd(a.add(j), reduce(_mm256_add_pd(x, y), c));
            _mm256_store_pd(a.add(j + h), reduce(_mm256_sub_pd(x, y), c));
        }
    }
}

/// The first two forward levels of an even number of them, on values of at most `0.53 p`: the
/// twiddles are 1 but for the fourth root of unity `Z[1]`, and nothing is reduced; at most
/// `2.12 p` is left.
///
/// # Safety
///
/// `l >= 64`, a power of two; the `l` values at `a` must be valid for reads and writes, and the
/// twiddles for reads.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwd_first(a: *mut f64, l: usize, t: Twiddles, c: Lanes) {
    let qr = l / 4;
    // SAFETY: as the caller guarantees.
    unsafe {
        let z = t.fw(1);
        for j in (0..qr).step_by(4) {
            let p0 = a.add(j);
            let (a0, a1) = (_mm256_load_pd(p0), _mm256_load_pd(p0.add(qr)));
            let (a2, a3) = (
                _mm256_load_pd(p0.add(2 * qr)),
                _mm256_load_pd(p0.add(3 * qr)),
            );
            let (b0, b2) = (_mm256_add_pd(a0, a2), _mm256_sub_pd(a0, a2));
            let b1 = _mm256_add_pd(a1, a3);
            let u3 = mulw(_mm256_sub_pd(a1, a3), z.w, z.wp, c);
            _mm256_store_pd(p0, _mm256_add_pd(b0, b1));
            _mm256_store_pd(p0.add(qr), _mm256_sub_pd(b0, b1));
            _mm256_store_pd(p0.add(2 * qr), _mm256_add_pd(b2, u3));
            _mm256_store_pd(p0.add(3 * qr), _mm256_sub_pd(b2, u3));
        }
    }
}

/// The last two inverse levels of an even number of them, as [`fwd_first`] runs them forward:
/// from values of at most `2 p`, the sums and the difference without a twiddle reduced, at most
/// `1.5 p` left.
///
/// # Safety
///
/// As for [`fwd_first`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn inv_first(a: *mut f64, l: usize, t: Twiddles, c: Lanes) {
    let qr = l / 4;
    // SAFETY: as the caller guarantees.
    unsafe {
        let z = t.bw(1);
        for j in (0..qr).step_by(4) {
            let p0 = a.add(j);
            let (a0, a1) = (_mm256_load_pd(p0), _mm256_load_pd(p0.add(qr)));
            let (a2, a3) = (
                _mm256_load_pd(p0.add(2 * qr)),
                _mm256_load_pd(p0.add(3 * qr)),
            );
            let b0 = reduce(_mm256_add_pd(a0, a1), c);
            let b1 = reduce(_mm256_sub_pd(a0, a1), c);
            let b2 = reduce(_mm256_add_pd(a2, a3), c);
            let b3 = mulw(_mm256_sub_pd(a2, a3), z.w, z.wp, c);
            _mm256_store_pd(p0, _mm256_add_pd(b0, b2));
            _mm256_store_pd(p0.add(qr), _mm256_add_pd(b1, b3));
            _mm256_store_pd(p0.add(2 * qr), _mm256_sub_pd(b0, b2));
            _mm256_store_pd(p0.add(3 * qr), _mm256_sub_pd(b1, b3));
        }
    }
}

/// The forward levels `s` and `s + 1` on the blocks `of.0..of.1` of the `l` values at `a`, each
/// of `m = l >> s`.
///
/// # Safety
///
/// `l >> s >= 64` and `of.1 <= 2^s`; the `l` values at `a` must be valid for reads and writes,
/// and the twiddles below `2^(s+1)` for reads.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwd4(
    a: *mut f64,
    l: usize,
    s: u32,
    of: (usize, usize),
    t: Twiddles,
    c: Lanes,
) {
    let m = l >> s;
    let qr = m >> 2;
    // SAFETY: block `b` is `a[b m..(b + 1) m]`; its twiddles `Z[b]`, `Z[2b]` and `Z[2b + 1]` lie
    // below `2^(s+1)`.
    unsafe {
        for b in of.0..of.1 {
            let (z1, z2, z3) = (t.fw(b), t.fw(2 * b), t.fw(2 * b + 1));
            let base = a.add(b * m);
            for j in (0..qr).step_by(4) {
                let p0 = base.add(j);
                let v = [
                    _mm256_load_pd(p0),
                    _mm256_load_pd(p0.add(qr)),
                    _mm256_load_pd(p0.add(2 * qr)),
                    _mm256_load_pd(p0.add(3 * qr)),
                ];
                let r = fwd(v, z1, z2, z3, c);
                _mm256_store_pd(p0, r[0]);
                _mm256_store_pd(p0.add(qr), r[1]);
                _mm256_store_pd(p0.add(2 * qr), r[2]);
                _mm256_store_pd(p0.add(3 * qr), r[3]);
            }
        }
    }
}

/// The inverse levels `s + 1` and `s`, as [`fwd4`] runs them forward.
///
/// # Safety
///
/// As for [`fwd4`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn inv4(
    a: *mut f64,
    l: usize,
    s: u32,
    of: (usize, usize),
    t: Twiddles,
    c: Lanes,
) {
    let m = l >> s;
    let qr = m >> 2;
    // SAFETY: as in `fwd4`.
    unsafe {
        for b in of.0..of.1 {
            let (z1, z2, z3) = (t.bw(b), t.bw(2 * b), t.bw(2 * b + 1));
            let base = a.add(b * m);
            for j in (0..qr).step_by(4) {
                let p0 = base.add(j);
                let v = [
                    _mm256_load_pd(p0),
                    _mm256_load_pd(p0.add(qr)),
                    _mm256_load_pd(p0.add(2 * qr)),
                    _mm256_load_pd(p0.add(3 * qr)),
                ];
                let r = inv(v, z1, z2, z3, c);
                _mm256_store_pd(p0, r[0]);
                _mm256_store_pd(p0.add(qr), r[1]);
                _mm256_store_pd(p0.add(2 * qr), r[2]);
                _mm256_store_pd(p0.add(3 * qr), r[3]);
            }
        }
    }
}

/// The last four forward levels on the blocks of 16 `of.0..of.1` of the values at `a`: two
/// levels as in [`fwd4`], the four vectors transposed, and two levels with a twiddle a lane.
/// The block is left transposed.
///
/// # Safety
///
/// The blocks of 16 values below `of.1` at `a` must be valid for reads and writes, and the
/// `8 of.1` twiddles for reads.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fwd_last(a: *mut f64, of: (usize, usize), t: Twiddles, c: Lanes) {
    // SAFETY: block `b` is `a[16b..16b + 16]`; its twiddles lie below `8b + 8 <= 8 of.1`.
    unsafe {
        for b in of.0..of.1 {
            let p0 = a.add(16 * b);
            let v = [
                _mm256_load_pd(p0),
                _mm256_load_pd(p0.add(4)),
                _mm256_load_pd(p0.add(8)),
                _mm256_load_pd(p0.add(12)),
            ];
            let r = transpose(fwd(v, t.fw(b), t.fw(2 * b), t.fw(2 * b + 1), c));
            // Lane `e` holds the block of four `4b + e`: twiddles `Z[4b + e]`, then
            // `Z[8b + 2e]` and `Z[8b + 2e + 1]`.
            let z1 = four(t.w, t.wp, 4 * b);
            let (z2, z3) = eight(t.w, t.wp, 8 * b);
            let r = fwd(r, z1, z2, z3, c);
            _mm256_store_pd(p0, r[0]);
            _mm256_store_pd(p0.add(4), r[1]);
            _mm256_store_pd(p0.add(8), r[2]);
            _mm256_store_pd(p0.add(12), r[3]);
        }
    }
}

/// The first four inverse levels on each block of 16, from the transposed order that
/// [`fwd_last`] leaves.
///
/// # Safety
///
/// As for [`fwd_last`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn inv_last(a: *mut f64, of: (usize, usize), t: Twiddles, c: Lanes) {
    // SAFETY: as in `fwd_last`.
    unsafe {
        for b in of.0..of.1 {
            let p0 = a.add(16 * b);
            let v = [
                _mm256_load_pd(p0),
                _mm256_load_pd(p0.add(4)),
                _mm256_load_pd(p0.add(8)),
                _mm256_load_pd(p0.add(12)),
            ];
            let z1 = four(t.iw, t.iwp, 4 * b);
            let (z2, z3) = eight(t.iw, t.iwp, 8 * b);
            let r = transpose(inv(v, z1, z2, z3, c));
            let r = inv(r, t.bw(b), t.bw(2 * b), t.bw(2 * b + 1), c);
            _mm256_store_pd(p0, r[0]);
            _mm256_store_pd(p0.add(4), r[1]);
            _mm256_store_pd(p0.add(8), r[2]);
            _mm256_store_pd(p0.add(12), r[3]);
        }
    }
}

/// The forward transform of the `2^k` values at `a`, each at most `0.53 p`, left in the order of
/// [`fwd_last`], at most `2.13 p`.
///
/// # Safety
///
/// `MIN_K <= k`; the `2^k` values at `a`, at a multiple of 32 bytes, must be valid for reads and
/// writes, and the twiddles of `2^k` points for reads.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn forward(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let l = 1usize << k;
    let mut s = 0;
    // SAFETY: as the caller guarantees; the levels left pair up, so that `l >> s >= 64` in `fwd4`.
    unsafe {
        if !k.is_multiple_of(2) {
            fwd2(a, l);
            s = 1;
        } else if k >= 6 {
            fwd_first(a, l, t, c);
            s = 2;
        }
        // Whole levels while a block is longer than `BLOCK`, then every level left on one block
        // after another, each in the cache.
        while s + 4 < k && l >> s > BLOCK {
            fwd4(a, l, s, (0, 1 << s), t, c);
            s += 2;
        }
        let s0 = s;
        for b in 0..(1usize << s0) {
            let mut s = s0;
            while s + 4 < k {
                fwd4(a, l, s, (b << (s - s0), (b + 1) << (s - s0)), t, c);
                s += 2;
            }
            fwd_last(a, (b << (s - s0), (b + 1) << (s - s0)), t, c);
        }
    }
}

/// The inverse transform of the `2^k` values at `a`, each at most `0.6 p`, but for the factor
/// `2^k`: at most `2 p` is left.
///
/// # Safety
///
/// As for [`forward`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn inverse(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let l = 1usize << k;
    let first: u32 = if !k.is_multiple_of(2) {
        1
    } else if k >= 6 {
        2
    } else {
        0
    };
    // SAFETY: as the caller guarantees.
    unsafe {
        // The levels that `forward` runs block by block, each block at once; then whole levels.
        let mut s0 = first;
        while s0 + 4 < k && l >> s0 > BLOCK {
            s0 += 2;
        }
        let last = k - 4;
        for b in 0..(1usize << s0) {
            inv_last(a, (b << (last - s0), (b + 1) << (last - s0)), t, c);
            let mut s = last;
            while s > s0 {
                s -= 2;
                inv4(a, l, s, (b << (s - s0), (b + 1) << (s - s0)), t, c);
            }
        }
        let mut s = s0;
        while s > first {
            s -= 2;
            inv4(a, l, s, (0, 1 << s), t, c);
        }
        if first == 1 {
            inv2(a, l, c);
        } else if first == 2 {
            inv_first(a, l, t, c);
        }
    }
}

/// The forward level `s` on the blocks `of.0..of.1` of the `l` values at `a`, each of `l >> s`,
/// from values of at most `2.13 p`: the lower half reduced, at most `1.3 p` left.
///
/// # Safety
///
/// `l >> s >= 8` and `of.1 <= 2^s`; the values of the blocks at `a` must be valid for reads and
/// writes, and the twiddles below `2^s` for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn fwd1(a: *mut f64, l: usize, s: u32, of: (usize, usize), t: Twiddles, c: Lanes) {
    let h = l >> (s + 1);
    // SAFETY: block `b` is `a[2 b h..2 (b + 1) h]`, its twiddle `Z[b]`.
    unsafe {
        for b in of.0..of.1 {
            let z = t.fw(b);
            let base = a.add(2 * b * h);
            for j in (0..h).step_by(4) {
                let x = reduce(_mm256_load_pd(base.add(j)), c);
                let y = mulw(_mm256_load_pd(base.add(j + h)), z.w, z.wp, c);
                _mm256_store_pd(base.add(j), _mm256_add_pd(x, y));
                _mm256_store_pd(base.add(j + h), _mm256_sub_pd(x, y));
            }
        }
    }
}

/// The inverse level `s`, as [`fwd1`] runs it forward: from values of at most `2 p`, the sum
/// reduced, at most `p` left.
///
/// # Safety
///
/// As for [`fwd1`].
#[target_feature(enable = "avx2,fma")]
unsafe fn inv1(a: *mut f64, l: usize, s: u32, of: (usize, usize), t: Twiddles, c: Lanes) {
    let h = l >> (s + 1);
    // SAFETY: as in `fwd1`.
    unsafe {
        for b in of.0..of.1 {
            let z = t.bw(b);
            let base = a.add(2 * b * h);
            for j in (0..h).step_by(4) {
                let (x, y) = (_mm256_load_pd(base.add(j)), _mm256_load_pd(base.add(j + h)));
                _mm256_store_pd(base.add(j), reduce(_mm256_add_pd(x, y), c));
                let d = mulw(_mm256_sub_pd(x, y), z.w, z.wp, c);
                _mm256_store_pd(base.add(j + h), d);
            }
        }
    }
}

/// The forward transform of the third quarter of the `2^k` points at `a`, block 2 of the four of
/// the second level: the values of a polynomial modulo `x^(L / 4) - Z[1]`, from coefficients of
/// at most `2.13 p`, in the order of [`fwd_last`].
///
/// # Safety
///
/// `6 <= k`; the values `a[2^(k-1)..3 2^(k-2)]`, at a multiple of 32 bytes, must be valid for
/// reads and writes, and the twiddles of `2^k` points for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn forward_third(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let l = 1usize << k;
    // The blocks of the quarter at level `s`.
    let of = |s: u32| (2usize << (s - 2), 3usize << (s - 2));
    let mut s = 2;
    // SAFETY: as the caller guarantees; the levels left pair up, so that `l >> s >= 64` in `fwd4`,
    // and every block and twiddle lies below three quarters of its level.
    unsafe {
        if !k.is_multiple_of(2) {
            fwd1(a, l, 2, of(2), t, c);
            s = 3;
        }
        while s + 4 < k && l >> s > BLOCK {
            fwd4(a, l, s, of(s), t, c);
            s += 2;
        }
        let s0 = s;
        let (lo, hi) = of(s0);
        for b in lo..hi {
            let mut s = s0;
            while s + 4 < k {
                fwd4(a, l, s, (b << (s - s0), (b + 1) << (s - s0)), t, c);
                s += 2;
            }
            fwd_last(a, (b << (s - s0), (b + 1) << (s - s0)), t, c);
        }
    }
}

/// The inverse of [`forward_third`], but for the factor `2^(k-2)`: from values of at most
/// `0.6 p`, at most `2 p` left.
///
/// # Safety
///
/// As for [`forward_third`].
#[target_feature(enable = "avx2,fma")]
unsafe fn inverse_third(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let l = 1usize << k;
    let of = |s: u32| (2usize << (s - 2), 3usize << (s - 2));
    let first: u32 = if k.is_multiple_of(2) { 2 } else { 3 };
    // SAFETY: as in `forward_third`.
    unsafe {
        let mut s0 = first;
        while s0 + 4 < k && l >> s0 > BLOCK {
            s0 += 2;
        }
        let last = k - 4;
        let (lo, hi) = of(s0);
        for b in lo..hi {
            inv_last(a, (b << (last - s0), (b + 1) << (last - s0)), t, c);
            let mut s = last;
            while s > s0 {
                s -= 2;
                inv4(a, l, s, (b << (s - s0), (b + 1) << (s - s0)), t, c);
            }
        }
        let mut s = s0;
        while s > first {
            s -= 2;
            inv4(a, l, s, of(s), t, c);
        }
        if first == 3 {
            inv1(a, l, 2, of(2), t, c);
        }
    }
}

/// The forward transform of three quarters of `2^k` points: from the `3 2^(k-2)` coefficients
/// at `a`, each at most `0.53 p`, the values of the polynomial at the roots of `x^(L / 2) - 1`
/// in the first half and at those of `x^(L / 4) - Z[1]` after it, which a product of that many
/// coefficients needs and no more. With the quarters `a0`, `a1` and `a2`, the polynomial is
/// `(a0 + a2) + a1 x^(L / 4)` modulo the first and `a0 - a2 + Z[1] a1` modulo the second.
///
/// # Safety
///
/// `6 <= k`; the `3 2^(k-2)` values at `a`, at a multiple of 32 bytes, must be valid for reads
/// and writes, and the twiddles of `2^k` points for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn forward_short(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let q = 1usize << (k - 2);
    // SAFETY: as the caller guarantees.
    unsafe {
        let z = t.fw(1);
        for j in (0..q).step_by(4) {
            let p0 = a.add(j);
            let (a0, a2) = (_mm256_load_pd(p0), _mm256_load_pd(p0.add(2 * q)));
            let u = mulw(_mm256_load_pd(p0.add(q)), z.w, z.wp, c);
            _mm256_store_pd(p0, reduce(_mm256_add_pd(a0, a2), c));
            _mm256_store_pd(p0.add(2 * q), _mm256_add_pd(_mm256_sub_pd(a0, a2), u));
        }
        forward(a, k - 1, t, c);
        forward_third(a, k, t, c);
    }
}

/// The inverse of [`forward_short`], but for the factor `2^k`: from values of at most `0.6 p`,
/// at most `2 p` left. The two inverses give `A = 2^(k-1) (c mod x^(L / 2) - 1)` and
/// `B = 2^(k-2) (c mod x^(L / 4) - Z[1])`, and `c = (c mod x^(L / 2) - 1) + (x^(L / 2) - 1) D`
/// for `D` of a quarter's length: modulo the second, where `x^(L / 2)` is -1, that is
/// `2^k D = A0 + Z[1] A1 - 2 B`, so that the quarters of `2^k c` are `A0 - Z[1] A1 + 2 B`,
/// `2 A1` and `2^k D`.
///
/// # Safety
///
/// As for [`forward_short`].
#[target_feature(enable = "avx2,fma")]
unsafe fn inverse_short(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
    let q = 1usize << (k - 2);
    // SAFETY: as the caller guarantees.
    unsafe {
        inverse(a, k - 1, t, c);
        inverse_third(a, k, t, c);
        let z = t.fw(1);
        for j in (0..q).step_by(4) {
            let p0 = a.add(j);
            let (a1, b) = (_mm256_load_pd(p0.add(q)), _mm256_load_pd(p0.add(2 * q)));
            let u = reduce(_mm256_load_pd(p0), c);
            let v = mulw(a1, z.w, z.wp, c);
            let w = reduce(_mm256_add_pd(b, b), c);
            _mm256_store_pd(p0, _mm256_add_pd(_mm256_sub_pd(u, v), w));
            _mm256_store_pd(p0.add(q), reduce(_mm256_add_pd(a1, a1), c));
            _mm256_store_pd(p0.add(2 * q), _mm256_sub_pd(_mm256_add_pd(u, v), w));
        }
    }
}

/// Multiplies the `l` values at `a` by those at `b`, or squares them when `b` is `a`, both
/// reduced first.
///
/// # Safety
///
/// `l` a multiple of 4; the `l` values at `a`, at a multiple of 32 bytes, must be valid for
/// reads and writes and those at `b` for reads.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn pointwise(a: *mut f64, b: *const f64, l: usize, c: Lanes) {
    // SAFETY: as the caller guarantees.
    unsafe {
        if core::ptr::eq(a.cast_const(), b) {
            for i in (0..l).step_by(4) {
                let x = reduce(_mm256_load_pd(a.add(i)), c);
                _mm256_store_pd(a.add(i), mulmod(x, x, c));
            }
            return;
        }
        for i in (0..l).step_by(4) {
            let x = reduce(_mm256_load_pd(a.add(i)), c);
            let y = reduce(_mm256_load_pd(b.add(i)), c);
            _mm256_store_pd(a.add(i), mulmod(x, y, c));
        }
    }
}

// Coefficients and residues

/// How the residues of the coefficients below `n` are formed: as they are when `n - 1 <= p / 2`,
/// reduced when `n <= 2^52`, and from the two halves of 32 bits above.
pub(crate) const DIRECT: u8 = 0;
pub(crate) const REDUCED: u8 = 1;
pub(crate) const HALVES: u8 = 2;

/// The residues of four coefficients.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn residues<const HOW: u8>(v: __m256i, t32: Tw, c: Lanes) -> __m256d {
    match HOW {
        DIRECT => to_f64(v),
        REDUCED => reduce(to_f64(v), c),
        _ => {
            let lo = _mm256_and_si256(v, _mm256_set1_epi64x(0xffff_ffff));
            let hi = _mm256_srli_epi64::<32>(v);
            let x = _mm256_add_pd(to_f64(lo), mulw(to_f64(hi), t32.w, t32.wp, c));
            reduce(x, c)
        }
    }
}

/// Sets the `l` values at `x` to the residues modulo the prime `d` of the coefficients `src`,
/// each at most `p / 2` and a few units, and zeros after them.
///
/// # Safety
///
/// `src.len() <= l`, `l` a multiple of 4; the `l` values at `x`, at a multiple of 32 bytes, must
/// be valid for writes.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn load<const HOW: u8>(x: *mut f64, l: usize, src: &[u64], d: &Prime, c: Lanes) {
    let t32 = Tw {
        w: _mm256_set1_pd(d.t32),
        wp: _mm256_set1_pd(d.t32 / d.p),
    };
    let (whole, rest) = src.as_chunks::<4>();
    // SAFETY: the vectors written lie below `src.len()` rounded up to 4, at most `l`.
    unsafe {
        for (j, v) in whole.iter().enumerate() {
            let v = _mm256_loadu_si256(v.as_ptr().cast());
            _mm256_store_pd(x.add(4 * j), residues::<HOW>(v, t32, c));
        }
        let mut done = 4 * whole.len();
        if !rest.is_empty() {
            let mut last = [0u64; 4];
            last[..rest.len()].copy_from_slice(rest);
            let v = _mm256_loadu_si256(last.as_ptr().cast());
            _mm256_store_pd(x.add(done), residues::<HOW>(v, t32, c));
            done += 4;
        }
        core::ptr::write_bytes(x.add(done), 0, l - done);
    }
}

/// Multiplies the `len` values at `x`, at most `2 p`, by `mu` and moves them to `[0, p)`.
///
/// # Safety
///
/// `len` a multiple of 4; the `len` values at `x`, at a multiple of 32 bytes, must be valid for
/// reads and writes.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn scale(x: *mut f64, len: usize, mu: f64, d: &Prime, c: Lanes) {
    let (w, wp) = (_mm256_set1_pd(mu), _mm256_set1_pd(mu / d.p));
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..len).step_by(4) {
            let y = mulw(_mm256_load_pd(x.add(j)), w, wp, c);
            _mm256_store_pd(x.add(j), normalize(y, c.p));
        }
    }
}

/// The residues modulo each of `np` primes of the cyclic convolution of `2^k` points of two
/// operands (of one with itself when `square`): `np` rows of `2^k` values at the start of the
/// buffer returned, each multiplied by `(P / p_i)^-1` and moved to `[0, p_i)` in the part
/// `part.0..part.1` of its row, the rest not meaningful. `load(x, second, d, c)` writes the
/// `2^k` residues modulo the prime `d` of the first operand, or of the second, at `x`.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; `MIN_K <= k <= MAX_K`, `np` at most 5, the part of whole
/// vectors inside a row, and `load` must set all the `2^k` values, each at most `0.53 p`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rows(
    k: u32,
    np: usize,
    square: bool,
    part: (usize, usize),
    mut load: impl FnMut(*mut f64, bool, &Prime, Lanes),
) -> Buffer {
    // SAFETY: as the caller guarantees.
    unsafe {
        rows_with(k, np, square, part, 0, |x, _, second, d, c| {
            load(x, second, d, c)
        })
    }
}

/// [`rows`] with `room` values more in the buffer, after all it holds itself, for `load` to
/// keep what it needs from one prime to the next: `load(x, room, second, d, c)` is given where
/// they start, a multiple of 64 bytes, and they are not set.
///
/// # Safety
///
/// As for [`rows`].
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rows_with(
    k: u32,
    np: usize,
    square: bool,
    part: (usize, usize),
    room: usize,
    load: impl FnMut(*mut f64, *mut f64, bool, &Prime, Lanes),
) -> Buffer {
    // SAFETY: as the caller guarantees.
    unsafe { rows_shaped((k, false), np, square, part, room, load) }
}

/// The points of the transforms of the shape `(k, short)`: `2^k`, or three quarters of them.
#[inline]
pub(crate) const fn points(shape: (u32, bool)) -> usize {
    if shape.1 {
        3 << (shape.0 - 2)
    } else {
        1 << shape.0
    }
}

/// [`rows_with`] by transforms of the shape `(k, short)`: of `2^k` points, or of three quarters
/// of them when `short` ([`forward_short`]), which give the product of polynomials, not a cyclic
/// one, of up to that many coefficients. The rows are of [`points`] values, and `load` sets as
/// many.
///
/// # Safety
///
/// As for [`rows`], and `6 <= k` when `short`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rows_shaped(
    (k, short): (u32, bool),
    np: usize,
    square: bool,
    part: (usize, usize),
    room: usize,
    mut load: impl FnMut(*mut f64, *mut f64, bool, &Prime, Lanes),
) -> Buffer {
    let (l, whole) = (points((k, short)), 1usize << k);
    let (other, own) = (
        if square { 0 } else { l },
        if k > TWIDDLE_K { 2 * whole } else { 0 },
    );
    let mut buffer = Buffer::lent(np * l + other + own + room);
    // SAFETY: the buffer holds the `np` rows of `l` residues, the transform of the second
    // operand and the twiddles of a long transform, each written before it is read, at multiples
    // of 64 bytes.
    unsafe {
        let res = buffer.ptr();
        let bt = res.add(np * l);
        let tw = bt.add(other);
        let kept = tw.add(own);
        for (i, d) in DATA.iter().enumerate().take(np) {
            let c = Lanes {
                p: _mm256_set1_pd(d.p),
                pinv: _mm256_set1_pd(d.pinv),
            };
            let t = if k <= TWIDDLE_K {
                cached(i)
            } else {
                let h = whole / 2;
                twiddles(tw, h, d);
                Twiddles {
                    w: tw,
                    wp: tw.add(h),
                    iw: tw.add(2 * h),
                    iwp: tw.add(3 * h),
                }
            };
            let transform = |x: *mut f64| {
                if short {
                    forward_short(x, k, t, c);
                } else {
                    forward(x, k, t, c);
                }
            };
            let x = res.add(i * l);
            load(x, kept, false, d, c);
            transform(x);
            if square {
                pointwise(x, x, l, c);
            } else {
                load(bt, kept, true, d, c);
                transform(bt);
                pointwise(x, bt, l, c);
            }
            if short {
                inverse_short(x, k, t, c);
            } else {
                inverse(x, k, t, c);
            }
            let mu = mulmod1(d.crt[np], d.inv2k[k as usize], d);
            scale(x.add(part.0), part.1 - part.0, mu, d, c);
        }
    }
    buffer
}

/// The `k` of the shortest transform of at least `len` points.
pub(crate) fn log_len(len: usize) -> u32 {
    (usize::BITS - (len - 1).leading_zeros()).max(MIN_K)
}

/// The product of the primes `0..np` but `skip`, in limbs (below `2^250`).
pub(crate) fn product(np: usize, skip: usize) -> [u64; 4] {
    let mut p = [1u64, 0, 0, 0];
    for (i, &(q, _)) in PRIMES.iter().enumerate().take(np) {
        if i == skip {
            continue;
        }
        let mut carry = 0u64;
        for d in p.iter_mut() {
            let t = u128::from(*d) * u128::from(q) + u128::from(carry);
            *d = t as u64;
            carry = (t >> 64) as u64;
        }
    }
    p
}

// Products of numbers

/// A way to cut numbers into the coefficients of a product: `np` primes for coefficients of `w`
/// bits, each read as `dn` digits of `db` bits.
///
/// With `P` the product of the primes, more than `2^(50 np - 1)`, the coefficients of the
/// product are exact, and below `P / 2`, while `2 m 2^(2w) <= 2^(50 np - 1)` for a shorter
/// operand of `m` coefficients: for every `m` up to `2^(50 np - 2 - 2w)` ([`Cut::reach`]), which
/// is `2^20` for the first cut, `2^22` for the second and `2^24` for the third.
struct Cut {
    np: usize,
    w: usize,
    dn: usize,
    db: usize,
}

impl Cut {
    /// The most coefficients of the shorter operand for which the product is exact.
    const fn reach(&self) -> usize {
        1 << (50 * self.np - 2 - 2 * self.w)
    }

    /// The shape of the transforms of a product of `cx` coefficients by `cy` (a square for `cy`
    /// 0), if the cut gives it exactly by a transform no longer than the longest: the `k` of
    /// the shortest of `2^k` points that hold its coefficients, and whether three quarters of
    /// them do.
    fn fits(&self, cx: usize, cy: usize) -> Option<(u32, bool)> {
        let (n, m) = if cy == 0 {
            (2 * cx - 1, cx)
        } else {
            (cx + cy - 1, cx.min(cy))
        };
        let k = log_len(n);
        (k <= MAX_K && m <= self.reach()).then_some((k, k >= SHORT_K && n <= 3 << (k - 2)))
    }
}

/// The shortest `2^k` of which a product takes three quarters: the quarter is a transform of
/// its own, of [`MIN_K`] levels at least.
const SHORT_K: u32 = MIN_K + 2;

/// The cuts: a limb by three primes, 88 bits by four and 112 by five. The lengths of their
/// transforms for the same numbers are as 1, 0.73 and 0.57, so that one of them is within a
/// third of the cost of a transform that the numbers fill.
const CUTS: [Cut; 3] = [
    Cut {
        np: 3,
        w: 64,
        dn: 2,
        db: 32,
    },
    Cut {
        np: 4,
        w: 88,
        dn: 2,
        db: 44,
    },
    Cut {
        np: 5,
        w: 112,
        dn: 3,
        db: 38,
    },
];

/// Whether the CPU has AVX2 and FMA, which the transforms need: looked up once, by the standard
/// library.
#[inline]
pub(crate) fn available() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
}

/// The most limbs of an operand: those of the `2^24` coefficients of the longest transform by
/// the widest cut, which the two operands of a product share.
const LIMBS: usize = (112 << MAX_K) / 64;

/// How a product is computed: the cut, the transforms' `k` and whether they are of three
/// quarters of the `2^k` points, and the coefficients of the operands.
#[derive(Clone, Copy)]
struct Cutting {
    cut: &'static Cut,
    k: u32,
    short: bool,
    cx: usize,
    cy: usize,
}

/// The cutting of least cost for operands of `nx` and `ny` limbs (`ny` 0 for a square), if any
/// gives the product exactly by transforms of up to `2^24` points: the cost is the points of the
/// transforms of all the primes, of `2^k` or of three quarters of them when the coefficients of
/// the product fit, and the fewer primes at the same cost. A limb a coefficient
/// reaches a shorter operand of `2^20` limbs, 88 bits one of some 5.7 million, and 112 bits
/// any operands of `2^24` coefficients together: 29.3 million limbs, 14.6 million each.
fn cutting(nx: usize, ny: usize) -> Option<Cutting> {
    if nx == 0 || nx > LIMBS || ny > LIMBS {
        return None;
    }
    let mut best: Option<(Cutting, usize)> = None;
    for cut in &CUTS {
        let (cx, cy) = ((64 * nx).div_ceil(cut.w), (64 * ny).div_ceil(cut.w));
        let Some((k, short)) = cut.fits(cx, cy) else {
            continue;
        };
        let cost = cut.np * points((k, short));
        if best.is_none_or(|(_, c)| cost < c) {
            let c = Cutting {
                cut,
                k,
                short,
                cx,
                cy,
            };
            best = Some((c, cost));
        }
    }
    best.map(|(c, _)| c)
}

/// Whether a product of operands of `nx` and `ny` limbs (`ny` 0 for a square) is computed here:
/// with AVX2 and FMA, up to the longest transform.
pub(crate) fn fits(nx: usize, ny: usize) -> bool {
    available() && cutting(nx, ny).is_some()
}

/// The `w <= 112` bits of `x` from bit `at`, zeros past its end.
#[inline]
fn bits_at(x: &[u64], at: usize, w: usize) -> u128 {
    let (i, s) = (at / 64, at % 64);
    let limb = |i: usize| u128::from(x.get(i).copied().unwrap_or(0));
    let mut v = (limb(i) | (limb(i + 1) << 64)) >> s;
    if s > 0 {
        v |= limb(i + 2) << (128 - s);
    }
    v & ((1 << w) - 1)
}

/// Writes digit `t` of each of the `cx` coefficients of `x` by the cut at `dg[t stride + j]`,
/// and zeros up to `stride`.
///
/// # Safety
///
/// The `dn stride` values at `dg` must be valid for writes, `cx <= stride`.
unsafe fn cut_digits(dg: *mut f64, stride: usize, x: &[u64], cx: usize, cut: &Cut) {
    let mask = (1u128 << cut.db) - 1;
    // SAFETY: every digit written lies below `dn stride`.
    unsafe {
        for j in 0..cx {
            let v = bits_at(x, j * cut.w, cut.w);
            for t in 0..cut.dn {
                *dg.add(t * stride + j) = ((v >> (t * cut.db)) & mask) as u64 as f64;
            }
        }
        for t in 0..cut.dn {
            for j in cx..stride {
                *dg.add(t * stride + j) = 0.0;
            }
        }
    }
}

/// Sets the `l` values at `x` to the residues modulo the prime `d` of the coefficients whose
/// `dn` digits are at `dg`, `stride` apart, by Horner's rule in `two = 2^db mod p`, reduced, and
/// zeros after them: at most `p / 2` and a few units.
///
/// # Safety
///
/// `stride <= l`, both multiples of 4; the values at `x`, at a multiple of 32 bytes, must be
/// valid for writes and the digits, below `2^44`, for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn cut_load(
    x: *mut f64,
    l: usize,
    dg: *const f64,
    (stride, dn): (usize, usize),
    two: f64,
    d: &Prime,
    c: Lanes,
) {
    let (w, wp) = (_mm256_set1_pd(two), _mm256_set1_pd(two / d.p));
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..stride).step_by(4) {
            let mut r = _mm256_loadu_pd(dg.add((dn - 1) * stride + j));
            for t in (0..dn - 1).rev() {
                r = _mm256_add_pd(mulw(r, w, wp, c), _mm256_loadu_pd(dg.add(t * stride + j)));
            }
            _mm256_store_pd(x.add(j), reduce(r, c));
        }
        core::ptr::write_bytes(x.add(stride), 0, l - stride);
    }
}

/// Sets `r` to the sum of the `n` coefficients, `w` bits apart, whose residues `y_i` in
/// `[0, p_i)`, each multiplied by `(P / p_i)^-1`, are the `np` rows of `l` values at `res`.
///
/// A coefficient is `c = sum y_i (P / p_i) - k P`, below `P / 2`, so that `k` is the whole part
/// of `sum y_i / p_i`, whose fraction is below a half: a sum of `f64`s and a quarter give it.
/// The coefficients are added in turn to a sum of `NL` limbs, enough for twice the product of
/// the primes, which gives its low `w` bits to the product and keeps the rest for the next.
#[inline(always)]
fn recompose<const NL: usize>(r: &mut [u64], res: &[f64], l: usize, n: usize, cut: &Cut) {
    let np = cut.np;
    let whole = product(np, usize::MAX);
    let pp: [u64; NL] = core::array::from_fn(|t| whole[t]);
    let mi: [[u64; NL]; 5] = core::array::from_fn(|i| {
        let m = if i < np { product(np, i) } else { [0; 4] };
        core::array::from_fn(|t| m[t])
    });
    let pinv: [f64; 5] = core::array::from_fn(|i| DATA[i].pinv);
    let s = (cut.w - 64) as u32;
    let top = if s == 0 { 0 } else { (1u64 << s) - 1 };
    let mut acc = [0u64; NL];
    // The limbs of the product written, and the bits below a limb that wait.
    let (mut at, mut cur, mut fill) = (0usize, 0u64, 0u32);
    let rn = r.len();
    let mut push = |x: u64, bits: u32| {
        let t = u128::from(cur) | (u128::from(x) << fill);
        fill += bits;
        if fill >= 64 {
            if at < rn {
                r[at] = t as u64;
            } else {
                debug_assert!(t as u64 == 0, "a product fits its limbs");
            }
            at += 1;
            cur = (t >> 64) as u64;
            fill -= 64;
        } else {
            cur = t as u64;
        }
        at
    };
    for j in 0..n {
        let mut sum = [0u64; NL];
        let mut kf = 0.25f64;
        for i in 0..np {
            let y = res[i * l + j];
            kf += y * pinv[i];
            let y = y as u64;
            let mut carry = 0u64;
            for (a, &m) in sum.iter_mut().zip(&mi[i]) {
                let v = u128::from(*a) + u128::from(y) * u128::from(m) + u128::from(carry);
                *a = v as u64;
                carry = (v >> 64) as u64;
            }
        }
        // sum - k P, and that added to the sum kept: the borrows and the carries of one pass.
        let kq = kf as u64;
        let (mut borrow, mut carry) = (0u64, 0u64);
        for t in 0..NL {
            let sub = u128::from(kq) * u128::from(pp[t]) + u128::from(borrow);
            let (c, under) = sum[t].overflowing_sub(sub as u64);
            borrow = ((sub >> 64) as u64) + u64::from(under);
            let v = u128::from(acc[t]) + u128::from(c) + u128::from(carry);
            acc[t] = v as u64;
            carry = (v >> 64) as u64;
        }
        debug_assert!(
            borrow == 0 && carry == 0,
            "a coefficient below the product of primes"
        );
        push(acc[0], 64);
        if s > 0 {
            push(acc[1] & top, s);
        }
        // The sum less its low `w` bits: a limb, and `s` bits more.
        for t in 0..NL {
            let (lo, hi) = (
                acc.get(t + 1).copied().unwrap_or(0),
                acc.get(t + 2).copied().unwrap_or(0),
            );
            acc[t] = if s == 0 {
                lo
            } else {
                (lo >> s) | (hi << (64 - s))
            };
        }
    }
    // The rest of the sum, to the last limb of the product.
    while push(acc[0], 64) < rn {
        for t in 0..NL {
            acc[t] = acc.get(t + 1).copied().unwrap_or(0);
        }
    }
}

/// Sets the `nx + ny` limbs at `r` to the product of the `nx` limbs at `x` and the `ny` limbs at
/// `y` (the `2 nx` limbs to the square of `x` when `ny` is 0), and returns whether it did: not
/// without AVX2 and FMA, nor past the longest transform, as [`fits`] says.
///
/// # Safety
///
/// `nx >= 1`; the limbs of `x` and `y` must be valid for reads and those of `r` for writes, `r`
/// apart from both.
pub(crate) unsafe fn mul(r: *mut u64, x: *const u64, nx: usize, y: *const u64, ny: usize) -> bool {
    if !available() {
        return false;
    }
    let Some(c) = cutting(nx, ny) else {
        return false;
    };
    // SAFETY: AVX2 and FMA were detected; the rest as the caller guarantees.
    unsafe { product_of(r, x, nx, y, ny, c) };
    true
}

/// [`mul`] by the cutting `p`.
///
/// # Safety
///
/// As for [`mul`], on a CPU with AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn product_of(r: *mut u64, x: *const u64, nx: usize, y: *const u64, ny: usize, p: Cutting) {
    let (cut, shape, square) = (p.cut, (p.k, p.short), ny == 0);
    let l = points(shape);
    let n = if square {
        2 * p.cx - 1
    } else {
        p.cx + p.cy - 1
    };
    let rn = if square { 2 * nx } else { nx + ny };
    // SAFETY: the operands are valid for reads and the product for writes, apart; the digits of
    // both operands are written before they are read, the operands fit the `2^k` points, and
    // `scale` writes the `n` residues of every row, rounded up to whole vectors, before the
    // slice is made of the rows.
    unsafe {
        let xs = core::slice::from_raw_parts(x, nx);
        let ys = if square {
            xs
        } else {
            core::slice::from_raw_parts(y, ny)
        };
        let part = (0, n.next_multiple_of(4));
        let buffer = if cut.w == 64 {
            rows_shaped(shape, cut.np, square, part, 0, |a, _, second, d, c| {
                load::<HALVES>(a, l, if second { ys } else { xs }, d, c);
            })
        } else {
            // The digits of both operands, in the buffer of the rows, written at the first prime.
            let (sx, sy) = (p.cx.next_multiple_of(4), p.cy.next_multiple_of(4));
            let room = cut.dn * (sx + sy);
            let mut written = false;
            rows_shaped(shape, cut.np, square, part, room, |a, dx, second, d, c| {
                let dy = dx.add(cut.dn * sx);
                if !written {
                    cut_digits(dx, sx, xs, p.cx, cut);
                    if !square {
                        cut_digits(dy, sy, ys, p.cy, cut);
                    }
                    written = true;
                }
                let two = centred(pow_mod(2, cut.db as u64, d.q), d.q);
                let (dg, stride) = if second { (dy, sy) } else { (dx, sx) };
                cut_load(a, l, dg, (stride, cut.dn), two, d, c);
            })
        };
        let res = core::slice::from_raw_parts(buffer.const_ptr(), cut.np * l);
        let r = core::slice::from_raw_parts_mut(r, rn);
        if cut.np == 3 {
            recompose::<3>(r, res, l, n, cut);
        } else {
            recompose::<4>(r, res, l, n, cut);
        }
    }
}

// Products that wrap around

/// The plan of a product modulo `B^n - 1` for `n = w 2^k / 64` limbs: a cyclic convolution of
/// `2^k` coefficients of the `w` bits of a cut, as the multiplication's `Cyclic` on the other
/// lanes. The cuts give `2^k`, `11 2^(k-3)` and `7 2^(k-2)` limbs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Wrap {
    cut: usize,
    k: u32,
}

impl Wrap {
    /// The limbs `n` of the modulus `B^n - 1`.
    pub(crate) fn limbs(self) -> usize {
        (CUTS[self.cut].w << self.k) / 64
    }

    /// The primes and the `k` of the transforms.
    pub(crate) fn shape(self) -> (usize, u32) {
        (CUTS[self.cut].np, self.k)
    }
}

/// The plan of the fewest points of transforms for products modulo `B^n - 1` with `n >= min`
/// limbs whose shorter operand has at most `shorter` limbs, if the CPU has AVX2 and FMA and a
/// cut gives them exactly: a coefficient of the cyclic convolution is a sum of at most as many
/// products as the shorter operand has coefficients, at most `2^k`, as [`Cut::reach`] counts.
pub(crate) fn wrap(min: usize, shorter: usize) -> Option<Wrap> {
    if !available() || min == 0 || min > LIMBS {
        return None;
    }
    let mut best: Option<(Wrap, usize)> = None;
    for (i, cut) in CUTS.iter().enumerate() {
        let k = log_len((64 * min).div_ceil(cut.w));
        let m = (64 * shorter).div_ceil(cut.w).min(1 << k);
        if k > MAX_K || m > cut.reach() {
            continue;
        }
        let cost = cut.np << k;
        if best.is_none_or(|(_, c)| cost < c) {
            best = Some((Wrap { cut: i, k }, cost));
        }
    }
    best.map(|(p, _)| p)
}

/// The twiddles of the prime `i` for transforms of `2^k` points: the cached ones, or built in
/// the `2^(k+1)` values at `tw` past [`TWIDDLE_K`].
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; the values at `tw` must be valid for writes when
/// `k > TWIDDLE_K`.
#[target_feature(enable = "avx2,fma")]
unsafe fn twiddles_at(i: usize, k: u32, tw: *mut f64) -> Twiddles {
    // SAFETY: as the caller guarantees.
    unsafe {
        if k <= TWIDDLE_K {
            return cached(i);
        }
        let h = 1usize << (k - 1);
        twiddles(tw, h, &DATA[i]);
        Twiddles {
            w: tw,
            wp: tw.add(h),
            iw: tw.add(2 * h),
            iwp: tw.add(3 * h),
        }
    }
}

/// Sets the `2^k` values at `a` to the transform modulo the prime `i` of the coefficients of
/// `x` by the cut of `p`, whose digits are at `dg` when a coefficient is not a limb.
///
/// # Safety
///
/// As for [`twiddles_at`]; `x` of at most the plan's limbs, its digits written by
/// [`cut_digits`] with the stride `sx`, and the values at `a`, at a multiple of 64 bytes, valid
/// for writes.
#[target_feature(enable = "avx2,fma")]
unsafe fn wrap_forward(
    a: *mut f64,
    p: Wrap,
    i: usize,
    x: &[u64],
    (dg, sx): (*const f64, usize),
    tw: *mut f64,
) -> (Twiddles, Lanes) {
    let (cut, d) = (&CUTS[p.cut], &DATA[i]);
    let l = 1usize << p.k;
    let c = Lanes {
        p: _mm256_set1_pd(d.p),
        pinv: _mm256_set1_pd(d.pinv),
    };
    // SAFETY: as the caller guarantees.
    unsafe {
        let t = twiddles_at(i, p.k, tw);
        if cut.w == 64 {
            load::<HALVES>(a, l, x, d, c);
        } else {
            let two = centred(pow_mod(2, cut.db as u64, d.q), d.q);
            cut_load(a, l, dg, (sx, cut.dn), two, d, c);
        }
        forward(a, p.k, t, c);
        (t, c)
    }
}

/// The values of the twiddles and of the digits of an operand of `cx` coefficients that a
/// transform by the plan `p` needs besides its rows, and the stride of the digits.
fn wrap_room(p: Wrap, cx: usize) -> (usize, usize, usize) {
    let cut = &CUTS[p.cut];
    let own = if p.k > TWIDDLE_K { 2usize << p.k } else { 0 };
    let sx = cx.next_multiple_of(4);
    (own, if cut.w == 64 { 0 } else { cut.dn * sx }, sx)
}

/// An operand transformed by a plan, for the products by it: the rows of its residues modulo
/// each prime, in the order the forward transform leaves.
pub(crate) struct Ready {
    plan: Wrap,
    res: Buffer,
    /// The operand's coefficients.
    nc: usize,
}

impl Clone for Ready {
    fn clone(&self) -> Ready {
        let len = CUTS[self.plan.cut].np << self.plan.k;
        let mut res = Buffer::new(len);
        // SAFETY: both buffers hold the `len` values of the rows, all written, apart.
        unsafe { core::ptr::copy_nonoverlapping(self.res.const_ptr(), res.ptr(), len) };
        Ready {
            plan: self.plan,
            res,
            nc: self.nc,
        }
    }
}

/// The limbs `x` transformed by the plan `p`.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; `1 <= x.len() <= p.limbs()`, at most the `shorter` of the
/// plan if it is the shorter operand of a product.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn ready(x: &[u64], p: Wrap) -> Ready {
    let cut = &CUTS[p.cut];
    let l = 1usize << p.k;
    let cx = (64 * x.len()).div_ceil(cut.w);
    debug_assert!(x.len() <= p.limbs() && cx <= l);
    let (own, digits, sx) = wrap_room(p, cx);
    let mut res = Buffer::new(cut.np * l);
    let mut work = Buffer::lent(own + digits);
    // SAFETY: the rows hold the transforms of the `np` primes and the work the twiddles and
    // the digits, each written before it is read, at multiples of 64 bytes.
    unsafe {
        let tw = work.ptr();
        let dg = tw.add(own);
        if digits > 0 {
            cut_digits(dg, sx, x, cx, cut);
        }
        for i in 0..cut.np {
            wrap_forward(res.ptr().add(i * l), p, i, x, (dg, sx), tw);
        }
    }
    Ready {
        plan: p,
        res,
        nc: cx,
    }
}

/// Sets the `n = p.limbs()` limbs at `r` to the product of `x` and the operand transformed as
/// `y` modulo `B^n - 1`: from 0 to `B^n - 1`, which stands for 0.
///
/// The `2^k` coefficients of the cyclic convolution, each below `2^(2w + 24)`, are added `w`
/// bits apart into `n` limbs and three more, which are below `2^137`; those are added at the
/// bottom, as `B^n = 1`, and so is the carry out of the top, which cannot carry again.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; `1 <= x.len() <= n`, `y` made by `p`, one of the two
/// operands of at most the plan's `shorter` limbs; the `n` limbs at `r` must be valid for
/// writes, apart from `x`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn mul_wrapped(r: *mut u64, p: Wrap, x: &[u64], y: &Ready) {
    let cut = &CUTS[p.cut];
    let (l, np, n) = (1usize << p.k, cut.np, p.limbs());
    let cx = (64 * x.len()).div_ceil(cut.w);
    debug_assert!(x.len() <= n && cx <= l && y.plan == p && cx.min(y.nc) <= cut.reach());
    let (own, digits, sx) = wrap_room(p, cx);
    let mut buffer = Buffer::lent(np * l + own + digits + n + 3);
    // SAFETY: the buffer holds the rows of the `np` primes, the twiddles, the digits of `x` and
    // the `n + 3` limbs of the sum, each written before it is read; the limbs, as `f64`s at
    // multiples of 8 bytes, are apart from the rows.
    unsafe {
        let res = buffer.ptr();
        let tw = res.add(np * l);
        let dg = tw.add(own);
        let sum = dg.add(digits).cast::<u64>();
        if digits > 0 {
            cut_digits(dg, sx, x, cx, cut);
        }
        for (i, d) in DATA.iter().enumerate().take(np) {
            let a = res.add(i * l);
            let (t, c) = wrap_forward(a, p, i, x, (dg, sx), tw);
            pointwise(a, y.res.const_ptr().add(i * l), l, c);
            inverse(a, p.k, t, c);
            let mu = mulmod1(d.crt[np], d.inv2k[p.k as usize], d);
            scale(a, l, mu, d, c);
        }
        let rows = core::slice::from_raw_parts(res.cast_const(), np * l);
        let s = core::slice::from_raw_parts_mut(sum, n + 3);
        if np == 3 {
            recompose::<3>(s, rows, l, l, cut);
        } else {
            recompose::<4>(s, rows, l, l, cut);
        }
        let r = core::slice::from_raw_parts_mut(r, n);
        r.copy_from_slice(&s[..n]);
        let mut carry = false;
        for (i, a) in r.iter_mut().enumerate() {
            let top = if i < 3 { s[n + i] } else { 0 };
            if i >= 3 && !carry {
                break;
            }
            let (v, c1) = a.overflowing_add(top);
            let (v, c2) = v.overflowing_add(u64::from(carry));
            *a = v;
            carry = c1 | c2;
        }
        if carry {
            for a in r.iter_mut() {
                let (v, o) = a.overflowing_add(1);
                *a = v;
                if !o {
                    break;
                }
            }
        }
    }
}

/// `r = x y` (`x^2` when `y` is empty) by the cut `cut` of the three, or the cutting of least
/// cost for `None`, for the tests: the primes, the bits of a coefficient and the `k` of the
/// transforms, and whether they are of three quarters of the `2^k` points, or `None`, and
/// nothing done, without AVX2 and FMA or past the longest transform.
pub(crate) fn testing(
    cut: Option<usize>,
    r: &mut [u64],
    x: &[u64],
    y: &[u64],
) -> Option<(usize, usize, u32, bool)> {
    let (nx, ny) = (x.len(), y.len());
    assert!(nx >= 1 && r.len() == if ny == 0 { 2 * nx } else { nx + ny });
    if !available() {
        return None;
    }
    let c = match cut {
        None => cutting(nx, ny)?,
        Some(i) => {
            let cut = &CUTS[i];
            let (cx, cy) = ((64 * nx).div_ceil(cut.w), (64 * ny).div_ceil(cut.w));
            if nx > LIMBS || ny > LIMBS {
                return None;
            }
            let (k, short) = cut.fits(cx, cy)?;
            Cutting {
                cut,
                k,
                short,
                cx,
                cy,
            }
        }
    };
    // SAFETY: AVX2 and FMA were detected; the limbs of the slices, `r` a unique borrow apart
    // from both.
    unsafe { product_of(r.as_mut_ptr(), x.as_ptr(), nx, y.as_ptr(), ny, c) };
    Some((c.cut.np, c.cut.w, c.k, c.short))
}
