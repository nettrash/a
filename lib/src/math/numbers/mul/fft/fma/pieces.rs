//! Products of polynomials of coefficients of several limbs on the lanes of `f64`: each
//! coefficient is cut into `pieces` pieces of `wp <= 112` bits, each piece a polynomial of its
//! own, and the `2 pieces - 1` pieces of the product, `C_t = Σ_(s+u=t) A_s B_u`, come from one
//! transform of each piece modulo `np` primes: the sums of the pointwise products go back by one
//! inverse transform each, and a coefficient is `Σ c_t 2^(t wp)`, not reduced.
//!
//! This is the method of the transforms on the other lanes (`poly::mul_split`) with primes of 50
//! bits in place of those of 31: a piece of 64 bits takes three primes where they take five, and
//! the transforms are of `2^k` points or of three quarters of them.

use super::super::poly::add_shifted;
use super::*;

/// The longest transform of these products, `2^21` points, as on the other lanes.
const PIECES_K: u32 = 21;

/// How a product is computed: the primes, the shape of the transforms, the pieces of a
/// coefficient and the digits of a piece. One exists only where the CPU has AVX2 and FMA.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// The number of primes, 2 to 5.
    pub(crate) np: usize,
    /// The transforms' `k`, and whether they are of three quarters of the `2^k` points.
    pub(crate) k: u32,
    short: bool,
    /// The pieces of a coefficient, and their bits.
    pub(crate) pieces: usize,
    wp: usize,
    /// The digits of a piece, below `2^44`, and their bits.
    dn: usize,
    db: usize,
}

impl Plan {
    /// The limbs of a coefficient of the product before its reduction: `Σ c_t 2^(t wp)`, each
    /// `c_t` below half the product of the primes.
    pub(crate) fn out_limbs(&self) -> usize {
        (self.wp * (2 * self.pieces - 2) + 50 * self.np + 2).div_ceil(64)
    }

    /// The points of a transform.
    fn points(&self) -> usize {
        points((self.k, self.short))
    }

    /// The values from the transform of a piece to the next one: the points and a line of the
    /// cache, so that the same point of every piece, which a pointwise sum reads together, is in
    /// a set of the cache of its own. Rows a power of two apart share one set, and more pieces
    /// than the cache has ways there evict each other at every point.
    fn stride(&self) -> usize {
        self.points() + 8
    }
}

/// The plan of least estimated cost of a product of `la` by `lb` coefficients (`lb` 0 for a
/// square) of at most `bits` bits each, where the CPU has the lanes and the transforms take it:
/// the pieces from 1 to 16 and the fewest primes for each, the cost that of the transforms on the
/// other lanes (`pieces` of each operand forward, `2 pieces - 1` back, each `k` levels, and the
/// theorem's, about 6 a value and a prime).
///
/// A piece of the product is a sum of at most `m pieces` products below `2^(2 wp)`, `m` the
/// length of the shorter operand, and the product of `np` primes is more than `2^(50 np - 1)`:
/// it is exact, and below half that product, while `bits(m pieces) + 2 wp + 2 <= 50 np`.
pub(crate) fn plan(la: usize, lb: usize, bits: u32) -> Option<Plan> {
    if la == 0 || !available() {
        return None;
    }
    let (len, m) = if lb == 0 {
        (2 * la - 1, la)
    } else {
        (la + lb - 1, la.min(lb))
    };
    if len > 1 << PIECES_K {
        return None;
    }
    let k = log_len(len);
    let short = k >= SHORT_K && len <= 3 << (k - 2);
    let bits = (bits as usize).max(1);
    let mut best: Option<(Plan, usize)> = None;
    for pieces in 1..=16usize {
        let wp = bits.div_ceil(pieces);
        if wp > 112 || (pieces > 1 && wp * (pieces - 1) >= bits) {
            continue;
        }
        let need = (usize::BITS - (m * pieces).leading_zeros()) as usize + 2 * wp + 2;
        let Some(np) = (2..=5).find(|&np| 50 * np >= need) else {
            continue;
        };
        let forward = if lb == 0 { pieces } else { 2 * pieces };
        let cost = np * ((forward + 2 * pieces - 1) * k as usize + 6 * (2 * pieces - 1));
        if best.is_none_or(|(_, c)| cost < c) {
            let dn = wp.div_ceil(44);
            let p = Plan {
                np,
                k,
                short,
                pieces,
                wp,
                dn,
                db: wp.div_ceil(dn),
            };
            best = Some((p, cost));
        }
    }
    best.map(|(p, _)| p)
}

/// The `f <= 64` bits of the limbs `x` from bit `pos`, zeros past the end.
#[inline(always)]
fn bits_of(x: &[u64], pos: usize, f: usize) -> u64 {
    let (w, sh) = (pos / 64, pos % 64);
    let lo = x.get(w).copied().unwrap_or(0) >> sh;
    let hi = if sh != 0 && sh + f > 64 {
        x.get(w + 1).copied().unwrap_or(0) << (64 - sh)
    } else {
        0
    };
    let v = lo | hi;
    if f >= 64 { v } else { v & ((1u64 << f) - 1) }
}

/// Sets digit `t` of piece `piece` of coefficient `j` of the packed `x` (`kl` limbs a
/// coefficient) at `d[t stride + j]`, zeros up to `stride`.
///
/// # Safety
///
/// The `dn stride` digits at `d` must be valid for writes, `x.len() / kl <= stride`.
unsafe fn piece_digits(d: *mut f64, stride: usize, x: &[u64], kl: usize, piece: usize, p: &Plan) {
    let nc = x.len() / kl;
    // SAFETY: every digit written lies below `dn stride`.
    unsafe {
        for t in 0..p.dn {
            let row = d.add(t * stride);
            let pos = piece * p.wp + t * p.db;
            let f = p.db.min((piece * p.wp + p.wp).saturating_sub(pos));
            for j in 0..nc {
                let c = &x[j * kl..(j + 1) * kl];
                *row.add(j) = if f == 0 {
                    0.0
                } else {
                    bits_of(c, pos, f) as f64
                };
            }
            for j in nc..stride {
                *row.add(j) = 0.0;
            }
        }
    }
}

/// Transforms the `l` values at `x` by the plan and reduces them, for the pointwise products.
///
/// # Safety
///
/// As for [`forward`], `l` the points of the plan.
#[target_feature(enable = "avx2,fma")]
unsafe fn transform(x: *mut f64, l: usize, p: &Plan, t: Twiddles, c: Lanes) {
    // SAFETY: as the caller guarantees.
    unsafe {
        if p.short {
            forward_short(x, p.k, t, c);
        } else {
            forward(x, p.k, t, c);
        }
        for j in (0..l).step_by(4) {
            _mm256_store_pd(x.add(j), reduce(_mm256_load_pd(x.add(j)), c));
        }
    }
}

/// Sets the `l` values at `x` to the transform of the piece `tt` of a product, the sum for `s`
/// from `lo` to `hi` of the pointwise products of the rows `s` at `wa` and `tt - s` at `bt`, rows
/// of `l` reduced values `ls` apart: each product at most `0.6 p`, the sum reduced every four of
/// them and at the end. Of a square (`bt` is `wa`) the products of two different pieces are
/// computed once and their sum doubled, and the square of the middle piece added for an even
/// `tt`: about half the products.
///
/// # Safety
///
/// `lo <= hi <= tt`, `l` a multiple of 4; the rows `lo..=hi` at `wa` and `tt - hi..=tt - lo` at
/// `bt`, at multiples of 32 bytes, must be valid for reads and the `l` values at `x` for writes.
#[target_feature(enable = "avx2,fma")]
unsafe fn piece(
    x: *mut f64,
    wa: *const f64,
    bt: *const f64,
    (l, ls): (usize, usize),
    tt: usize,
    (lo, hi): (usize, usize),
    c: Lanes,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        // Of a square, the products of two different pieces come in equal pairs.
        let square = core::ptr::eq(wa, bt);
        let end = if square { tt.div_ceil(2) } else { hi + 1 };
        for j in (0..l).step_by(4) {
            let mut acc = _mm256_setzero_pd();
            for (cnt, s) in (lo..end).enumerate() {
                let u = tt - s;
                let prod = mulmod(
                    _mm256_load_pd(wa.add(s * ls + j)),
                    _mm256_load_pd(bt.add(u * ls + j)),
                    c,
                );
                acc = _mm256_add_pd(acc, prod);
                if cnt % 4 == 3 {
                    acc = reduce(acc, c);
                }
            }
            if square {
                // At most `2.3 p` before, `5.2 p` with the square of the middle piece.
                acc = _mm256_add_pd(acc, acc);
                if tt & 1 == 0 {
                    let m = _mm256_load_pd(wa.add(tt / 2 * ls + j));
                    acc = _mm256_add_pd(acc, mulmod(m, m, c));
                }
            }
            _mm256_store_pd(x.add(j), reduce(acc, c));
        }
    }
}

/// The pieces of an operand transformed by a plan, for products by it that skip its transforms
/// ([`mul_ready`]).
pub(crate) struct Transformed {
    p: Plan,
    /// The operand's coefficients.
    nb: usize,
    /// The transforms, reduced, piece after piece for each prime: `np pieces` rows, a
    /// [`Plan::stride`] apart.
    t: Buffer,
}

impl Transformed {
    /// The values of the transforms.
    fn len(&self) -> usize {
        self.p.np * self.p.pieces * self.p.stride()
    }
}

impl Clone for Transformed {
    fn clone(&self) -> Transformed {
        let len = self.len();
        let mut t = Buffer::new(len);
        // SAFETY: both buffers hold the `len` values, all set in the one copied.
        unsafe { core::ptr::copy_nonoverlapping(self.t.const_ptr(), t.ptr(), len) };
        Transformed {
            p: self.p,
            nb: self.nb,
            t,
        }
    }
}

impl core::fmt::Debug for Transformed {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Transformed")
            .field("p", &self.p)
            .field("nb", &self.nb)
            .finish_non_exhaustive()
    }
}

/// The operand `b` (packed, `kl` limbs a coefficient, not empty) transformed by the plan `p`,
/// for products by operands that the plan takes with it.
pub(crate) fn transformed(b: &[u64], kl: usize, p: &Plan) -> Transformed {
    let nb = b.len() / kl;
    let l = p.points();
    assert!(nb >= 1 && nb <= l);
    let (np, pc) = (p.np, p.pieces);
    let sb = nb.next_multiple_of(4);
    let own = if p.k > TWIDDLE_K { 2usize << p.k } else { 0 };
    let mut t = Buffer::new(np * pc * p.stride());
    let mut work = Buffer::lent(own + p.dn * pc * sb);
    // SAFETY: a plan exists only where the CPU has AVX2 and FMA; `t` holds the `np pc` rows of
    // `l` values, each written by `cut_load` and transformed, a stride apart; `work` the twiddles of a long
    // transform and the digits of the pieces, at multiples of 32 bytes.
    unsafe {
        let tw = work.ptr();
        let db = tw.add(own);
        for s in 0..pc {
            piece_digits(db.add(s * p.dn * sb), sb, b, kl, s, p);
        }
        forward_rows(t.ptr(), db, (sb, pc), tw, p);
    }
    Transformed { p: *p, nb, t }
}

/// Sets the rows at `t`, `pc` for each prime, to the transforms of the `pc` pieces whose digits
/// are at `dg` with the stride `stride`.
///
/// # Safety
///
/// The CPU must have AVX2 and FMA; the `np pc` rows at `t`, at a multiple of 64 bytes, must be
/// valid for writes, the digits for reads and the twiddles of a long transform at `tw` for
/// writes.
#[target_feature(enable = "avx2,fma")]
unsafe fn forward_rows(
    t: *mut f64,
    dg: *const f64,
    (stride, pc): (usize, usize),
    tw: *mut f64,
    p: &Plan,
) {
    let (l, ls) = (p.points(), p.stride());
    // SAFETY: as the caller guarantees.
    unsafe {
        for (i, d) in DATA.iter().enumerate().take(p.np) {
            let c = Lanes {
                p: _mm256_set1_pd(d.p),
                pinv: _mm256_set1_pd(d.pinv),
            };
            let tws = twiddles_at(i, p.k, tw);
            let two = centred(pow_mod(2, p.db as u64, d.q), d.q);
            for s in 0..pc {
                let x = t.add((i * pc + s) * ls);
                cut_load(x, l, dg.add(s * p.dn * stride), (stride, p.dn), two, d, c);
                transform(x, l, p, tws, c);
            }
        }
    }
}

/// The other operand of [`product_by`].
#[derive(Clone, Copy)]
enum Other<'a> {
    Square,
    Operand(&'a [u64]),
    Ready(&'a Transformed),
}

/// The product of the polynomials `a` and `b` of packed coefficients of `kl` limbs (`b` empty
/// for a square), by the plan `p`: each coefficient `j` of the product, the exact sum of products
/// of the coefficients, into `out[j ow..(j + 1) ow]` (`ow` at least [`Plan::out_limbs`]), not
/// reduced, for the first `out.len() / ow` coefficients.
///
/// # Panics
///
/// Panics if `out` is longer than the product or not a multiple of `ow`, or an operand is empty.
pub(crate) fn mul(out: &mut [u64], ow: usize, a: &[u64], b: &[u64], kl: usize, p: &Plan) {
    let other = if b.is_empty() {
        Other::Square
    } else {
        Other::Operand(b)
    };
    // SAFETY: a plan exists only where the CPU has AVX2 and FMA.
    unsafe { product_by(out, ow, a, kl, other, p) };
}

/// [`mul`] of `a` by the operand transformed as `y`: the first `out.len() / ow` coefficients of
/// the product, which must have at most the points of the plan's transforms, `a` at most as many
/// as the plan's shorter operand if `y`'s is longer.
pub(crate) fn mul_ready(out: &mut [u64], ow: usize, a: &[u64], kl: usize, y: &Transformed) {
    // SAFETY: a plan exists only where the CPU has AVX2 and FMA.
    unsafe { product_by(out, ow, a, kl, Other::Ready(y), &y.p) };
}

/// The products of [`mul`] and [`mul_ready`].
///
/// # Safety
///
/// The CPU must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn product_by(out: &mut [u64], ow: usize, a: &[u64], kl: usize, other: Other, p: &Plan) {
    let la = a.len() / kl;
    let lb = match other {
        Other::Square => la,
        Other::Operand(b) => b.len() / kl,
        Other::Ready(y) => y.nb,
    };
    let len = la + lb - 1;
    let n_out = out.len() / ow;
    assert!(la >= 1 && out.len() == n_out * ow && n_out <= len && ow >= p.out_limbs());
    let l = p.points();
    assert!(len <= l);
    let (np, k, pc) = (p.np, p.k, p.pieces);
    let nt = 2 * pc - 1;
    let sa = la.next_multiple_of(4);
    let (fb, sb) = match other {
        Other::Operand(_) => (pc, lb.next_multiple_of(4)),
        _ => (0, 0),
    };
    let own = if k > TWIDDLE_K { 2usize << k } else { 0 };
    let n4 = n_out.next_multiple_of(4);
    // The residues of the pieces of the product, nt rows for each prime; the transforms of the
    // pieces of a and b, the twiddles of a long transform, and the digits of every piece.
    let ls = p.stride();
    let mut buffer = Buffer::lent(np * nt * l + (pc + fb) * ls + own + p.dn * (pc * sa + fb * sb));
    // SAFETY: the buffer holds all of the above, at multiples of 32 bytes and the rows at
    // multiples of 64, each value written before it is read; the operands fit the points of the
    // transforms and their strides, multiples of 4. A ready transform has the plan's rows. The
    // first `n4 <= l` values of every row of residues are written by `scale` before the slice is
    // made of the rows, of which only those are read.
    unsafe {
        let res = buffer.ptr();
        let wa = res.add(np * nt * l);
        let wb = wa.add(pc * ls);
        let tw = wb.add(fb * ls);
        let da = tw.add(own);
        let db = da.add(p.dn * pc * sa);
        for s in 0..pc {
            piece_digits(da.add(s * p.dn * sa), sa, a, kl, s, p);
        }
        if let Other::Operand(b) = other {
            for s in 0..fb {
                piece_digits(db.add(s * p.dn * sb), sb, b, kl, s, p);
            }
        }
        for (i, d) in DATA.iter().enumerate().take(np) {
            let c = Lanes {
                p: _mm256_set1_pd(d.p),
                pinv: _mm256_set1_pd(d.pinv),
            };
            let tws = twiddles_at(i, k, tw);
            let two = centred(pow_mod(2, p.db as u64, d.q), d.q);
            for s in 0..pc {
                let x = wa.add(s * ls);
                cut_load(x, l, da.add(s * p.dn * sa), (sa, p.dn), two, d, c);
                transform(x, l, p, tws, c);
            }
            for s in 0..fb {
                let x = wb.add(s * ls);
                cut_load(x, l, db.add(s * p.dn * sb), (sb, p.dn), two, d, c);
                transform(x, l, p, tws, c);
            }
            let bt: *const f64 = match other {
                Other::Square => wa,
                Other::Operand(_) => wb,
                Other::Ready(y) => y.t.const_ptr().add(i * pc * ls),
            };
            let mu = mulmod1(d.crt[np], d.inv2k[k as usize], d);
            for tt in 0..nt {
                let x = res.add((i * nt + tt) * l);
                let (lo, hi) = (tt.saturating_sub(pc - 1), tt.min(pc - 1));
                piece(x, wa, bt, (l, ls), tt, (lo, hi), c);
                if p.short {
                    inverse_short(x, k, tws, c);
                } else {
                    inverse(x, k, tws, c);
                }
                scale(x, n4, mu, d, c);
            }
        }
        let res = core::slice::from_raw_parts(buffer.const_ptr(), np * nt * l);
        out.fill(0);
        match np {
            2 => recompose::<2>(out, ow, n_out, res, p),
            3 => recompose::<3>(out, ow, n_out, res, p),
            _ => recompose::<4>(out, ow, n_out, res, p),
        }
    }
}

/// Adds each piece `c_t` of each of the first `n_out` coefficients at bit `t wp` of the
/// coefficient, from its residues `y_i` in `[0, p_i)`, each multiplied by `(P / p_i)^-1`, in the
/// rows of `res`: `c_t = Σ y_i (P / p_i) - k P`, below `P / 2`, so that `k` is the whole part of
/// `Σ y_i / p_i`, whose fraction is below a half, which a sum of `f64`s and a quarter give. `NL`
/// limbs hold `np` times the product of the primes.
#[inline(always)]
fn recompose<const NL: usize>(out: &mut [u64], ow: usize, n_out: usize, res: &[f64], p: &Plan) {
    let (np, nt, l) = (p.np, 2 * p.pieces - 1, p.points());
    let whole = product(np, usize::MAX);
    let pp: [u64; NL] = core::array::from_fn(|t| whole[t]);
    let mi: [[u64; NL]; 5] = core::array::from_fn(|i| {
        let m = if i < np { product(np, i) } else { [0; 4] };
        core::array::from_fn(|t| m[t])
    });
    let pinv: [f64; 5] = core::array::from_fn(|i| DATA[i].pinv);
    for tt in 0..nt {
        let shift = tt * p.wp;
        for j in 0..n_out {
            let mut sum = [0u64; NL];
            let mut kf = 0.25f64;
            for i in 0..np {
                let y = res[(i * nt + tt) * l + j];
                kf += y * pinv[i];
                let y = y as u64;
                let mut carry = 0u64;
                for (a, &m) in sum.iter_mut().zip(&mi[i]) {
                    let v = u128::from(*a) + u128::from(y) * u128::from(m) + u128::from(carry);
                    *a = v as u64;
                    carry = (v >> 64) as u64;
                }
            }
            let kq = kf as u64;
            let mut borrow = 0u64;
            for (a, &m) in sum.iter_mut().zip(&pp) {
                let sub = u128::from(kq) * u128::from(m) + u128::from(borrow);
                let (v, under) = a.overflowing_sub(sub as u64);
                *a = v;
                borrow = ((sub >> 64) as u64) + u64::from(under);
            }
            debug_assert!(borrow == 0, "a piece below the product of the primes");
            add_shifted(&mut out[j * ow..(j + 1) * ow], &sum, shift);
        }
    }
}
