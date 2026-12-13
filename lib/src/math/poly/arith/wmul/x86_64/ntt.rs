//! Products of polynomials modulo a word by number-theoretic transforms on AVX2 lanes of `f64`:
//! the x86-64 counterpart of the transforms on NEON lanes of the multiplication, which the
//! products take on aarch64.
//!
//! The arithmetic, the transforms and the rows of residues are those of the multiplication of
//! numbers on x86-64 (`numbers::mul::fft::fma`, where they are described); here are the residues
//! of coefficients below a word, and the Chinese remainder theorem modulo that word and for
//! integer coefficients.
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
use crate::math::numbers::fma::*;
use crate::math::numbers::nat::div_2by1;
use core::arch::x86_64::*;
use std::sync::OnceLock;

/// The longest transform of the products of polynomials, `2^21` points, as on the other lanes:
/// the transforms themselves reach further, for the products of numbers.
const MAX_K: u32 = 21;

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
