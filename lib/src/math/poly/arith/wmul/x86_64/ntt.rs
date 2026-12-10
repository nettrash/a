//! Products of polynomials modulo a word by number-theoretic transforms on AVX2 lanes of `f64`:
//! the x86-64 counterpart of the transforms on NEON lanes of the multiplication, which the
//! products take on aarch64.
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
//! # The Chinese remainder theorem
//!
//! The last pass multiplies by `mu = L^-1 (P / p_i)^-1` and moves each residue to `[0, p_i)`:
//! `y_i`. With one prime the coefficient is `y_0`, reduced modulo `n` on the lanes. With more,
//! `c = sum y_i (P / p_i) - k P` for `k = floor(sum y_i / p_i)`, which a sum of `f64`s and a
//! quarter give as `c < P / 2`; modulo `n` that is `sum y_i ((P / p_i) mod n) + k (-P mod n)`,
//! at most five products of a word by 50 bits summed in 128 bits and divided once by the
//! normalized `n`.

use super::super::super::nmod::WordMod;
use crate::math::numbers::nat::div_2by1;
use core::arch::x86_64::*;
use std::sync::OnceLock;

/// The longest transform, `2^21` points, as the transforms of the multiplication.
pub(in super::super) const MAX_K: u32 = 21;

/// The shortest transform, `2^4` points: the last four levels run on blocks of 16.
const MIN_K: u32 = 4;

/// The points of a block that the transforms finish before the next one: 64 KiB, inside the
/// second level of the cache. Not measured on x86-64.
const BLOCK: usize = 1 << 13;

/// Up to transforms of `2^TWIDDLE_K` points, the twiddles of a prime are read from a table built
/// once for it (256 KiB): a longer transform builds its own.
const TWIDDLE_K: u32 = 14;

/// The primes, the five largest of the form `c 2^22 + 1` below `2^50`, the largest first, and a
/// generator of the multiplicative group of each: up to four for a product modulo a word, and
/// five for the largest integer coefficients.
const PRIMES: [(u64, u64); 5] = [
    (1_125_899_831_345_153, 3),
    (1_125_899_818_762_241, 3),
    (1_125_899_726_487_553, 5),
    (1_125_899_692_933_121, 3),
    (1_125_899_630_018_561, 7),
];

/// `a b mod q`.
const fn mul_mod(a: u64, b: u64, q: u64) -> u64 {
    ((a as u128 * b as u128) % q as u128) as u64
}

/// `b^e mod q`.
const fn pow_mod(b: u64, mut e: u64, q: u64) -> u64 {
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
const fn centred(x: u64, q: u64) -> f64 {
    let x = x % q;
    if x > q / 2 {
        -((q - x) as f64)
    } else {
        x as f64
    }
}

/// The constants of a prime.
struct Prime {
    /// The prime.
    q: u64,
    /// The prime and its reciprocal.
    p: f64,
    pinv: f64,
    /// A root of unity of order `2^j`, for `j <= 21`.
    roots: [f64; MAX_K as usize + 1],
    /// `2^-k mod p`, for `k <= 21`.
    inv2k: [f64; MAX_K as usize + 1],
    /// `2^32 mod p`.
    t32: f64,
    /// `(P / p)^-1 mod p` for the product `P` of the first `np` primes, at `np`.
    crt: [f64; 6],
}

/// The constants of prime `i`.
const fn prime(i: usize) -> Prime {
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
static DATA: [Prime; 5] = [prime(0), prime(1), prime(2), prime(3), prime(4)];

/// The first prime, and the product of the first two.
const P1: u128 = PRIMES[0].0 as u128;
const P2: u128 = PRIMES[0].0 as u128 * PRIMES[1].0 as u128;

/// The primes a product takes for a shorter operand of `m` coefficients modulo `n`: the fewest
/// whose product is more than `2 m (n - 1)^2`, twice the largest sum of products.
fn primes(m: usize, n: u64) -> usize {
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
struct Lanes {
    p: __m256d,
    pinv: __m256d,
}

/// `2^52`, whose sum with an integer below it holds the integer in the low bits.
const MAGIC: f64 = 4_503_599_627_370_496.0;

/// The nearest integers.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn round(x: __m256d) -> __m256d {
    _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
}

/// `a - round(a / p) p`: at most `p / 2` and a few units, for `|a| <= 8p`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn reduce(a: __m256d, c: Lanes) -> __m256d {
    _mm256_fnmadd_pd(round(_mm256_mul_pd(a, c.pinv)), c.p, a)
}

/// `a w mod p` for the twiddle `w` and `wp = w / p`: at most `(1 / 2 + B / 8) p` for
/// `|a| <= B p`, `B <= 4`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn mulw(a: __m256d, w: __m256d, wp: __m256d, c: Lanes) -> __m256d {
    let q = round(_mm256_mul_pd(a, wp));
    let h = _mm256_mul_pd(a, w);
    let l = _mm256_fmsub_pd(a, w, h);
    _mm256_add_pd(_mm256_fnmadd_pd(q, c.p, h), l)
}

/// `a b mod p` for `|a|, |b|` at most `p / 2` and a few units: at most `0.6 p`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn mulmod(a: __m256d, b: __m256d, c: Lanes) -> __m256d {
    let h = _mm256_mul_pd(a, b);
    let q = round(_mm256_mul_pd(h, c.pinv));
    let l = _mm256_fmsub_pd(a, b, h);
    _mm256_add_pd(_mm256_fnmadd_pd(q, c.p, h), l)
}

/// `a b mod p` of two values, as [`mulmod`], reduced.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn mulmod1(a: f64, b: f64, d: &Prime) -> f64 {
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
fn to_f64(v: __m256i) -> __m256d {
    let m = _mm256_set1_pd(MAGIC);
    _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(v, _mm256_castpd_si256(m))),
        m,
    )
}

/// The integers in `[0, 2^52)` of the lanes of `f64` as 64-bit integers.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn to_u64(x: __m256d) -> __m256i {
    let m = _mm256_set1_pd(MAGIC);
    _mm256_xor_si256(
        _mm256_castpd_si256(_mm256_add_pd(x, m)),
        _mm256_castpd_si256(m),
    )
}

/// The values of `(-p, p)` moved to `[0, p)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn normalize(x: __m256d, p: __m256d) -> __m256d {
    let negative = _mm256_cmp_pd::<_CMP_LT_OQ>(x, _mm256_setzero_pd());
    _mm256_add_pd(x, _mm256_and_pd(negative, p))
}

/// A twiddle and its quotient by `p` in every lane.
#[derive(Clone, Copy)]
struct Tw {
    w: __m256d,
    wp: __m256d,
}

/// The forward step of two levels on four vectors: the first reduced; `z1` the twiddle of the
/// block, `z2` and `z3` those of its halves.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn fwd(a: [__m256d; 4], z1: Tw, z2: Tw, z3: Tw, c: Lanes) -> [__m256d; 4] {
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
fn inv(a: [__m256d; 4], z1: Tw, z2: Tw, z3: Tw, c: Lanes) -> [__m256d; 4] {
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
fn transpose(v: [__m256d; 4]) -> [__m256d; 4] {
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
struct Twiddles {
    w: *const f64,
    wp: *const f64,
    iw: *const f64,
    iwp: *const f64,
}

impl Twiddles {
    /// The forward twiddle `Z[b]` in every lane.
    ///
    /// # Safety
    ///
    /// `b` must lie in the tables.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fw(&self, b: usize) -> Tw {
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
    unsafe fn bw(&self, b: usize) -> Tw {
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
unsafe fn four(w: *const f64, wp: *const f64, b: usize) -> Tw {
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
unsafe fn eight(w: *const f64, wp: *const f64, b: usize) -> (Tw, Tw) {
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
/// `h` is a power of two, at least 8 and at most `2^20`; the `4h` values at `t` must be valid
/// for writes.
#[target_feature(enable = "avx2,fma")]
unsafe fn twiddles(t: *mut f64, h: usize, d: &Prime) {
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

/// A buffer of `f64`s that starts at a multiple of 64 bytes, so that no vector of it lies across
/// two lines of the cache.
struct Buffer {
    v: Vec<f64>,
    off: usize,
}

impl Buffer {
    /// Room for `len` values, not set.
    fn new(len: usize) -> Buffer {
        let v: Vec<f64> = Vec::with_capacity(len + 8);
        let off = v.as_ptr().align_offset(64).min(8);
        Buffer { v, off }
    }

    /// The first value.
    fn ptr(&mut self) -> *mut f64 {
        // SAFETY: `off <= 8`, inside the capacity.
        unsafe { self.v.as_mut_ptr().add(self.off) }
    }

    /// The first value, to read.
    fn const_ptr(&self) -> *const f64 {
        // SAFETY: `off <= 8`, inside the capacity.
        unsafe { self.v.as_ptr().add(self.off) }
    }
}

/// The tables of [`TWIDDLE_K`], built at the first product that takes each prime.
static TABLES: [OnceLock<Buffer>; 5] = [const { OnceLock::new() }; 5];

/// The twiddles of the prime `i` for transforms of up to `2^TWIDDLE_K` points.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn cached(i: usize) -> Twiddles {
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
unsafe fn fwd2(a: *mut f64, l: usize) {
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
unsafe fn inv2(a: *mut f64, l: usize, c: Lanes) {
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
unsafe fn fwd_first(a: *mut f64, l: usize, t: Twiddles, c: Lanes) {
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
unsafe fn inv_first(a: *mut f64, l: usize, t: Twiddles, c: Lanes) {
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
unsafe fn fwd4(a: *mut f64, l: usize, s: u32, of: (usize, usize), t: Twiddles, c: Lanes) {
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
unsafe fn inv4(a: *mut f64, l: usize, s: u32, of: (usize, usize), t: Twiddles, c: Lanes) {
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
unsafe fn fwd_last(a: *mut f64, of: (usize, usize), t: Twiddles, c: Lanes) {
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
unsafe fn inv_last(a: *mut f64, of: (usize, usize), t: Twiddles, c: Lanes) {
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
unsafe fn forward(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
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
unsafe fn inverse(a: *mut f64, k: u32, t: Twiddles, c: Lanes) {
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

/// Multiplies the `l` values at `a` by those at `b`, or squares them when `b` is `a`, both
/// reduced first.
///
/// # Safety
///
/// `l` a multiple of 4; the `l` values at `a`, at a multiple of 32 bytes, must be valid for
/// reads and writes and those at `b` for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn pointwise(a: *mut f64, b: *const f64, l: usize, c: Lanes) {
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
const DIRECT: u8 = 0;
const REDUCED: u8 = 1;
const HALVES: u8 = 2;

/// The residues of four coefficients.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn residues<const HOW: u8>(v: __m256i, t32: Tw, c: Lanes) -> __m256d {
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
unsafe fn load<const HOW: u8>(x: *mut f64, l: usize, src: &[u64], d: &Prime, c: Lanes) {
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

/// [`load`] by the way the modulus `n` asks for.
///
/// # Safety
///
/// As for [`load`].
#[target_feature(enable = "avx2,fma")]
unsafe fn load_any(x: *mut f64, l: usize, src: &[u64], n: u64, d: &Prime, c: Lanes) {
    // SAFETY: as the caller guarantees.
    unsafe {
        if n - 1 <= d.q / 2 {
            load::<DIRECT>(x, l, src, d, c);
        } else if n <= 1 << 52 {
            load::<REDUCED>(x, l, src, d, c);
        } else {
            load::<HALVES>(x, l, src, d, c);
        }
    }
}

/// Multiplies the `len` values at `x`, at most `2 p`, by `mu` and moves them to `[0, p)`.
///
/// # Safety
///
/// `len` a multiple of 4; the `len` values at `x`, at a multiple of 32 bytes, must be valid for
/// reads and writes.
#[target_feature(enable = "avx2,fma")]
unsafe fn scale(x: *mut f64, len: usize, mu: f64, d: &Prime, c: Lanes) {
    let (w, wp) = (_mm256_set1_pd(mu), _mm256_set1_pd(mu / d.p));
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..len).step_by(4) {
            let y = mulw(_mm256_load_pd(x.add(j)), w, wp, c);
            _mm256_store_pd(x.add(j), normalize(y, c.p));
        }
    }
}

/// Sets `r` to the values of `[0, p)` at `y` modulo `n < 2^26`.
///
/// # Safety
///
/// The `r.len()` values at `y` must be valid for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn reduce_one(r: &mut [u64], y: *const f64, n: u64) {
    let (nv, ninv) = (_mm256_set1_pd(n as f64), _mm256_set1_pd(1.0 / n as f64));
    // `y / n` is below `2^50` and its computed value within a quarter of it: the remainder lies
    // in `(-n, n)`.
    let step = |v: __m256d| {
        let x = _mm256_fnmadd_pd(round(_mm256_mul_pd(v, ninv)), nv, v);
        to_u64(normalize(x, nv))
    };
    let (whole, rest) = r.as_chunks_mut::<4>();
    // SAFETY: the values read lie below `r.len()`; the last ones are copied before they are read
    // as a vector.
    unsafe {
        for (j, o) in whole.iter_mut().enumerate() {
            _mm256_storeu_si256(o.as_mut_ptr().cast(), step(_mm256_loadu_pd(y.add(4 * j))));
        }
        if !rest.is_empty() {
            let mut last = [0.0f64; 4];
            core::ptr::copy_nonoverlapping(y.add(4 * whole.len()), last.as_mut_ptr(), rest.len());
            let mut out = [0u64; 4];
            _mm256_storeu_si256(
                out.as_mut_ptr().cast(),
                step(_mm256_loadu_pd(last.as_ptr())),
            );
            rest.copy_from_slice(&out[..rest.len()]);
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
unsafe fn rows(
    k: u32,
    np: usize,
    square: bool,
    part: (usize, usize),
    mut load: impl FnMut(*mut f64, bool, &Prime, Lanes),
) -> Buffer {
    let l = 1usize << k;
    let (other, own) = (
        if square { 0 } else { l },
        if k > TWIDDLE_K { 2 * l } else { 0 },
    );
    let mut buffer = Buffer::new(np * l + other + own);
    // SAFETY: the buffer holds the `np` rows of `l` residues, the transform of the second
    // operand and the twiddles of a long transform, each written before it is read, at multiples
    // of 64 bytes.
    unsafe {
        let res = buffer.ptr();
        let bt = res.add(np * l);
        let tw = bt.add(other);
        for (i, d) in DATA.iter().enumerate().take(np) {
            let c = Lanes {
                p: _mm256_set1_pd(d.p),
                pinv: _mm256_set1_pd(d.pinv),
            };
            let t = if k <= TWIDDLE_K {
                cached(i)
            } else {
                let h = l / 2;
                twiddles(tw, h, d);
                Twiddles {
                    w: tw,
                    wp: tw.add(h),
                    iw: tw.add(2 * h),
                    iwp: tw.add(3 * h),
                }
            };
            let x = res.add(i * l);
            load(x, false, d, c);
            forward(x, k, t, c);
            if square {
                pointwise(x, x, l, c);
            } else {
                load(bt, true, d, c);
                forward(bt, k, t, c);
                pointwise(x, bt, l, c);
            }
            inverse(x, k, t, c);
            let mu = mulmod1(d.crt[np], d.inv2k[k as usize], d);
            scale(x.add(part.0), part.1 - part.0, mu, d, c);
        }
    }
    buffer
}

/// Sets `r` to the coefficients `lo..lo + r.len()` of the product of `a` and `b` (of `a` and `a`
/// when `b` is empty) modulo `x^(2^k) - 1` and `n`, by `np` primes.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; `MIN_K <= k <= MAX_K`, the operands of at most `2^k`
/// coefficients below `n`, `a` not empty, `lo + r.len() <= 2^k`, and the product of the `np`
/// primes more than twice the largest sum of products.
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve(r: &mut [u64], a: &[u64], b: &[u64], m: &WordMod, k: u32, np: usize, lo: usize) {
    let (l, square, n) = (1usize << k, b.is_empty(), m.n);
    let len = r.len();
    // The part of each row that is asked for, in whole vectors.
    let (from, to) = (lo & !3, (lo + len).next_multiple_of(4));
    // SAFETY: as the caller guarantees; the operands fit the rows, `from..to` lies in a row, and
    // `load_any` leaves at most `p / 2` and a few units.
    unsafe {
        let buffer = rows(k, np, square, (from, to), |x, second, d, c| {
            load_any(x, l, if second { b } else { a }, n, d, c);
        });
        let res = buffer.const_ptr();
        if np == 1 {
            reduce_one(r, res.add(lo), n);
            return;
        }
        // The constants of the theorem modulo n, times 2^s for the division by the normalized n.
        let s = m.s;
        let q: [u64; 4] = core::array::from_fn(|i| m.reduce1(PRIMES[i].0));
        let cm: [u64; 4] = core::array::from_fn(|i| {
            let mut v = 1 % n;
            for (j, &qj) in q.iter().enumerate().take(np) {
                if j != i {
                    v = m.mul(v, qj);
                }
            }
            v << s
        });
        let all = q[..np].iter().fold(1 % n, |v, &qj| m.mul(v, qj));
        let cp = m.neg(all) << s;
        let rows: [*const f64; 4] = core::array::from_fn(|i| res.add(i.min(np - 1) * l + lo));
        for (j, out) in r.iter_mut().enumerate() {
            let mut sum = 0u128;
            let mut kf = 0.25f64;
            for i in 0..np {
                let y = *rows[i].add(j);
                kf += y * DATA[i].pinv;
                sum += u128::from(y as u64) * u128::from(cm[i]);
            }
            sum += u128::from(kf as u64) * u128::from(cp);
            *out = div_2by1((sum >> 64) as u64, sum as u64, m.d, m.v).1 >> s;
        }
    }
}

/// A product wraps around a transform of half the length when it passes it by at most this share
/// of it, as in the transforms of the multiplication.
const WRAP_SHARE: usize = 4;

/// The `k` of the shortest transform of at least `len` points.
fn log_len(len: usize) -> u32 {
    (usize::BITS - (len - 1).leading_zeros()).max(MIN_K)
}

/// Sets `r` to the `la + lb - 1` coefficients of the product of `a` and `b` (of `a` and `a` when
/// `b` is empty, a square) modulo `m`, all coefficients below it, and returns whether it did: not
/// past `2^21` coefficients, nor without AVX2 and FMA.
///
/// A product that passes a power of two by at most a quarter of it takes the transform of that
/// length, and its low coefficients from the product of the low coefficients of the operands,
/// as in the transforms of the multiplication.
pub(in super::super) fn mul(r: &mut [u64], a: &[u64], b: &[u64], m: &WordMod) -> bool {
    let (la, lb, square) = (a.len(), b.len(), b.is_empty());
    let len = if square { 2 * la - 1 } else { la + lb - 1 };
    assert!(la >= 1 && r.len() == len);
    if len > 1 << MAX_K || !super::lanes() {
        return false;
    }
    let np = primes(if square { la } else { la.min(lb) }, m.n);
    let k = log_len(len);
    if k > MIN_K {
        let half = 1usize << (k - 1);
        let d = len - half.min(len);
        if d > 0 && d <= half / WRAP_SHARE && la <= half && lb <= half {
            // SAFETY: AVX2 and FMA were detected; the operands fit the `2^(k-1)` points.
            unsafe { convolve(&mut r[..half], a, b, m, k - 1, np, 0) };
            // The low `d` coefficients of the product: of the operands' low `d` alone.
            let al = &a[..d.min(la)];
            let mut low = if square {
                super::super::sqr(al, m)
            } else {
                super::super::mul(al, &b[..d.min(lb)], m)
            };
            low.resize(d, 0);
            for (i, &c) in low.iter().enumerate() {
                // c_(i + 2^(k-1)) = (c_i + c_(i + 2^(k-1))) - c_i.
                r[half + i] = m.sub(r[i], c);
                r[i] = c;
            }
            return true;
        }
    }
    // SAFETY: AVX2 and FMA were detected; the product fits the `2^k` points.
    unsafe { convolve(r, a, b, m, k, np, 0) };
    true
}

/// Sets `r` to the coefficients `lo..lo + r.len()` of the product of `a` and `b` (of `a` and `a`
/// when `b` is empty) modulo `x^(2^k) - 1` and `m`, and returns whether it did: not for a `k`
/// outside the transforms, nor without AVX2 and FMA.
///
/// # Panics
///
/// Panics if `lo + r.len()` is more than `2^k`, `a` is empty, or an operand is longer.
pub(in super::super) fn mul_cyclic_range(
    r: &mut [u64],
    a: &[u64],
    b: &[u64],
    m: &WordMod,
    k: u32,
    lo: usize,
) -> bool {
    if !(MIN_K..=MAX_K).contains(&k) || !super::lanes() {
        return false;
    }
    let l = 1usize << k;
    assert!(!a.is_empty() && a.len() <= l && b.len() <= l && lo + r.len() <= l);
    let short = if b.is_empty() {
        a.len()
    } else {
        a.len().min(b.len())
    };
    // SAFETY: AVX2 and FMA were detected; the bounds were checked.
    unsafe { convolve(r, a, b, m, k, primes(short, m.n), lo) };
    true
}

/// Sets `r` to the coefficients `lo..lo + r.len()` of the product of `a` and `b` (of `a` and `a`
/// when `b` is empty) modulo `m`, by the transform of the fewest points that keeps them exact,
/// as the middle product of the transforms of the multiplication, and returns whether it did.
///
/// # Panics
///
/// Panics if `a` is empty.
pub(in super::super) fn mul_middle(
    r: &mut [u64],
    a: &[u64],
    b: &[u64],
    m: &WordMod,
    lo: usize,
) -> bool {
    let (la, lb) = (a.len(), b.len());
    assert!(la >= 1);
    if !super::lanes() {
        return false;
    }
    let lbb = if b.is_empty() { la } else { lb };
    let len = la + lbb - 1;
    // The coefficients from `top` on are past the product: zero.
    let top = lo.saturating_add(r.len()).min(len);
    if top <= lo {
        r.fill(0);
        return true;
    }
    let need = la.max(lbb).max(top).max(len - lo);
    let k = log_len(need);
    if k > MAX_K {
        return false;
    }
    r[top - lo..].fill(0);
    // SAFETY: AVX2 and FMA were detected; the operands and `top` fit the `2^k` points.
    unsafe { convolve(&mut r[..top - lo], a, b, m, k, primes(la.min(lbb), m.n), lo) };
    true
}

// Integer coefficients

/// The constants of the Chinese remainder theorem for integer coefficients by `np` primes.
struct IntCrt {
    /// The product `P` of the primes, in limbs.
    pp: [u64; 4],
    /// `H = floor(P / 2)`.
    h: [u64; 4],
    /// `P / p_i`.
    mi: [[u64; 4]; 5],
    /// `H (P / p_i)^-1 mod p_i`.
    hy: [f64; 5],
}

/// The constants of [`IntCrt`], built at the first product that takes each number of primes.
static INT_CRT: [OnceLock<IntCrt>; 6] = [const { OnceLock::new() }; 6];

/// The product of the primes `0..np` but `skip`, in limbs (below `2^250`).
fn product(np: usize, skip: usize) -> [u64; 4] {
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

/// The constants of the theorem for `np` primes.
fn int_crt(np: usize) -> &'static IntCrt {
    INT_CRT[np].get_or_init(|| {
        let pp = product(np, usize::MAX);
        let h: [u64; 4] =
            core::array::from_fn(|i| (pp[i] >> 1) | pp.get(i + 1).map_or(0, |x| x << 63));
        let mi: [[u64; 4]; 5] =
            core::array::from_fn(|i| if i < np { product(np, i) } else { [0; 4] });
        let hy: [f64; 5] = core::array::from_fn(|i| {
            if i >= np {
                return 0.0;
            }
            let d = &DATA[i];
            let hm = h
                .iter()
                .rev()
                .fold(0u128, |r, &l| ((r << 64) | u128::from(l)) % u128::from(d.q))
                as u64;
            let inv = if d.crt[np] < 0.0 {
                d.q - (-d.crt[np]) as u64
            } else {
                d.crt[np] as u64
            };
            mul_mod(hm, inv, d.q) as f64
        });
        IntCrt { pp, h, mi, hy }
    })
}

/// Writes digit `t`, of 32 bits, of each coefficient of `x` at `d[t stride + j]`, negated for a
/// negative coefficient, and zeros up to `stride`.
///
/// # Safety
///
/// The `dn stride` values at `d` must be valid for writes, `x.len() <= stride`.
unsafe fn int_digits(d: *mut f64, stride: usize, x: &[i128], dn: usize) {
    // SAFETY: every digit written lies below `dn stride`.
    unsafe {
        for t in 0..dn {
            let row = d.add(t * stride);
            for (j, &c) in x.iter().enumerate() {
                let m = ((c.unsigned_abs() >> (32 * t)) as u32) as f64;
                *row.add(j) = if c < 0 { -m } else { m };
            }
            for j in x.len()..stride {
                *row.add(j) = 0.0;
            }
        }
    }
}

/// Sets the `l` values at `x` to the residues modulo the prime `d` of the `nc` coefficients
/// whose `dn` digits are at `dg`, `stride` apart, by Horner's rule in `2^32`, and zeros after
/// them: at most `p / 2 + 2^33`.
///
/// # Safety
///
/// `nc <= stride <= l`, both multiples of 4; the values at `x`, at a multiple of 32 bytes, must
/// be valid for writes and the digits for reads.
#[target_feature(enable = "avx2,fma")]
unsafe fn int_load(
    x: *mut f64,
    l: usize,
    dg: *const f64,
    stride: usize,
    dn: usize,
    d: &Prime,
    c: Lanes,
) {
    let (w, wp) = (_mm256_set1_pd(d.t32), _mm256_set1_pd(d.t32 / d.p));
    // SAFETY: as the caller guarantees.
    unsafe {
        for j in (0..stride).step_by(4) {
            let mut r = _mm256_loadu_pd(dg.add((dn - 1) * stride + j));
            for t in (0..dn - 1).rev() {
                r = _mm256_add_pd(mulw(r, w, wp, c), _mm256_loadu_pd(dg.add(t * stride + j)));
            }
            _mm256_store_pd(x.add(j), r);
        }
        core::ptr::write_bytes(x.add(stride), 0, l - stride);
    }
}

/// The coefficients from the residues at `res`, `np` rows of `l`, in `NL` limbs, enough for the
/// product `P` of the primes: `c + H = sum y_i (P / p_i) - k P` for the residues `y_i` shifted by
/// those of `H = floor(P / 2)`, which lies between `P / 4` and `3 P / 4`, so that `k` is the
/// whole part of `sum y_i / p_i`; and `c` is that less `H`, its sign the top bit.
#[inline(always)]
fn int_out<const NL: usize>(out: &mut [([u64; 4], bool)], res: &[f64], l: usize, np: usize) {
    let crt = int_crt(np);
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc = [0u64; NL];
        let mut kf = 0.0f64;
        for i in 0..np {
            let mut y = res[i * l + j] + crt.hy[i];
            if y >= DATA[i].p {
                y -= DATA[i].p;
            }
            kf += y * DATA[i].pinv;
            let y = y as u64;
            let mut carry = 0u64;
            for (a, &m) in acc.iter_mut().zip(&crt.mi[i]) {
                let v = u128::from(*a) + u128::from(y) * u128::from(m) + u128::from(carry);
                *a = v as u64;
                carry = (v >> 64) as u64;
            }
        }
        let kq = kf as u64;
        // acc -= kq P + H.
        let mut borrow = 0u64;
        let mut c = [0u64; 4];
        for t in 0..NL {
            let sub =
                u128::from(kq) * u128::from(crt.pp[t]) + u128::from(crt.h[t]) + u128::from(borrow);
            let (v, under) = acc[t].overflowing_sub(sub as u64);
            c[t] = v;
            borrow = ((sub >> 64) as u64) + u64::from(under);
        }
        let negative = c[NL - 1] >> 63 == 1;
        if negative {
            let mut carry = true;
            for v in c[..NL].iter_mut() {
                let (s, over) = (!*v).overflowing_add(u64::from(carry));
                *v = s;
                carry = over;
            }
        }
        *o = (c, negative);
    }
}

/// The product of the polynomials of the integer coefficients `a` and `b` (a square when `b` is
/// empty), each of at most `coeff_bits <= 112` bits in magnitude, the product's coefficients
/// below `2^bound_bits` in magnitude: their magnitudes as four limbs and their signs into `out`,
/// of `la + lb - 1` entries. Returns whether it did: not past `2^21` coefficients or a bound of
/// 247 bits, nor without AVX2 and FMA.
pub(in super::super) fn mul_int(
    out: &mut [([u64; 4], bool)],
    a: &[i128],
    b: &[i128],
    coeff_bits: u32,
    bound_bits: u32,
) -> bool {
    let (la, lb, square) = (a.len(), b.len(), b.is_empty());
    let len = out.len();
    assert!(la >= 1 && len == if square { 2 * la - 1 } else { la + lb - 1 });
    // The fewest primes whose product, more than 2^(50 np - 1), is at least four times the bound.
    let np = (bound_bits as usize + 3).div_ceil(50);
    if len > 1 << MAX_K || np > 5 || coeff_bits == 0 || coeff_bits > 112 || !super::lanes() {
        return false;
    }
    let (k, dn) = (log_len(len), coeff_bits.div_ceil(32) as usize);
    let l = 1usize << k;
    let (sa, sb) = (la.next_multiple_of(4), lb.next_multiple_of(4));
    let mut digits = Buffer::new(dn * (sa + sb));
    // SAFETY: AVX2 and FMA were detected; the digits of both operands are written before they
    // are read, and the operands fit the `2^k` points; every row is written in full by `scale`
    // before the slice is made of it.
    unsafe {
        let (da, db) = (digits.ptr(), digits.ptr().add(dn * sa));
        int_digits(da, sa, a, dn);
        int_digits(db, sb, b, dn);
        let buffer = convolve_int(k, np, square, (da, sa), (db, sb), dn);
        let res = core::slice::from_raw_parts(buffer.const_ptr(), np * l);
        match np {
            1 | 2 => int_out::<2>(out, res, l, np),
            3 => int_out::<3>(out, res, l, np),
            _ => int_out::<4>(out, res, l, np),
        }
    }
    true
}

/// The rows of residues of [`mul_int`], whole.
///
/// # Safety
///
/// As for [`rows`], the digits of the operands at `a.0` and `b.0` with the strides `a.1` and
/// `b.1`, at most `2^k`.
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_int(
    k: u32,
    np: usize,
    square: bool,
    a: (*const f64, usize),
    b: (*const f64, usize),
    dn: usize,
) -> Buffer {
    let l = 1usize << k;
    // SAFETY: as the caller guarantees.
    unsafe {
        rows(k, np, square, (0, l), |x, second, d, c| {
            let (dg, stride) = if second { b } else { a };
            int_load(x, l, dg, stride, dn, d, c);
        })
    }
}
