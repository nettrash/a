//! The null distributions of the Kolmogorov–Smirnov statistics: Kolmogorov's limiting
//! distribution, the exact distribution of the two-sided statistic `Dₙ` of `n` data, and the
//! exact distribution of the one-sided statistic `Dₙ⁺` (Smirnov's).
//!
//! The two-sided distribution follows the regions of Simard and L'Ecuyer (2011), with exact
//! methods carried further than theirs:
//!
//! * `n·d ≤ 1`: Ruben and Gambino's closed form `n!(2d − 1/n)ⁿ`;
//! * `d ≥ 1/2`, or `n·d² ≥ 6.5`: twice Smirnov's one-sided tail, which is exact from `d = 1/2`
//!   and below it is off by less than `e^(−6nd²)` of itself (Miller's approximation);
//! * elsewhere the distribution function is the middle element of the `n`-th power of Durbin's
//!   matrix (Marsaglia, Tsang and Wang 2003), `n!/nⁿ·(Hⁿ)ₖₖ`. Every entry of `H` is positive,
//!   so that nothing cancels, and the tail is one less the result. The power is taken as `n`
//!   products of a row vector with the matrix, whose entries `1/s!` are cut off where they no
//!   longer count: in double-double while that is cheap, so that the tail keeps its accuracy
//!   where it is small, then in `f64` (or by squaring the matrix, where that is cheaper);
//! * beyond the reach of those, Pelz and Good's asymptotic expansion.

use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{exp_to_dd, lgamma_dd};
use crate::math::stats::kernel::{LN_SQRT_2PI, exp};
use crate::math::stats::kernel_a::{LN_2, ldexp_round, ln, ln_of, ln_ratio};

use super::sums::{Acc, less, positive, pow2};

/// `π²/8`.
const PI2_8: Dd = Dd {
    hi: 1.233_700_550_136_169_7,
    lo: 7.831_619_385_924_639e-17,
};

/// `√(2π)`.
const SQRT_2PI: Dd = Dd {
    hi: 2.506_628_274_631_000_7,
    lo: -1.832_857_998_045_916_7e-16,
};

/// `π²`, `π⁴` and `π⁶`.
const PI2: f64 = 9.869_604_401_089_358;
const PI4: f64 = 97.409_091_034_002_44;
const PI6: f64 = 961.389_193_575_304_5;

/// The exact sum of Smirnov's formula has `n(1 − d)` terms: up to this `n`.
const SMIRNOV_EXACT: u64 = 100_000;

/// `n·d²` from which twice the one-sided tail is the two-sided one to the last bit
/// (`e^(−39) < 2⁻⁵⁶`).
const MILLER: f64 = 6.5;

/// The same where the distribution function is computed in `f64`: there the tail `1 − cdf`
/// has lost more than `e^(−24) = 4·10⁻¹¹` of itself.
const MILLER_F64: f64 = 4.0;

/// The same where the distribution function is Pelz and Good's approximation (Simard and
/// L'Ecuyer's choice).
const MILLER_ASYMPTOTIC: f64 = 2.65;

/// The entries `1/s!` of Durbin's matrix that are kept in a product, in double-double and in
/// `f64`: `1/61! = 2·10⁻⁸⁴` and `1/41! = 3·10⁻⁵⁰`.
const TERMS_DD: usize = 60;
const TERMS_F64: usize = 40;

/// The most products of two double-doubles that the exact distribution function may take
/// (some tens of milliseconds), and the most products of two floats.
const COST_DD: f64 = 3.0e6;
const COST_F64: f64 = 1.0e8;

/// `2²⁰⁰`, the size at which a vector or a matrix is scaled back.
const BIG: f64 = 1.606_938_044_258_990_3e60;

/// `(K(z), 1 − K(z))` of Kolmogorov's limiting distribution at a double-double `z`:
/// `K(z) = 1 − 2 Σ (−1)^(k−1) e^(−2k²z²) = √(2π)/z · Σ e^(−(2k−1)²π²/(8z²))`.
///
/// Below 1 it is the second series, whose terms are all positive, and from 1 the first, whose
/// first term is all but the whole tail; each in double-double, so that neither loses to the
/// subtraction from 1.
pub(super) fn limiting(z: Dd) -> (f64, f64) {
    if z.hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if !positive(z) {
        return (0.0, 1.0);
    }
    let zz = z.mul(z);
    if zz.hi < 1e-300 {
        return (0.0, 1.0);
    }
    if !zz.hi.is_finite() {
        return (1.0, 0.0);
    }
    let one = Dd::new(1.0);
    if z.hi < 1.0 {
        let a = PI2_8.div(zz);
        if a.hi >= 700.0 {
            // One term, from its logarithm.
            return (exp(LN_SQRT_2PI.sub(ln_of(z)).sub(a)), 1.0);
        }
        let mut s = one;
        for c in [8.0, 24.0, 48.0, 80.0] {
            let e = a.mul_f64(-c);
            if e.hi < -700.0 {
                break;
            }
            s = s.add(exp_to_dd(e));
        }
        let cdf = SQRT_2PI.div(z).mul(exp_to_dd(a.neg())).mul(s);
        (cdf.value(), one.sub(cdf).value())
    } else {
        let b = zz.mul_f64(2.0);
        if b.hi >= 700.0 {
            return (1.0, 2.0 * exp(b.neg()));
        }
        let mut s = one;
        let mut sign = -1.0;
        for c in [3.0, 8.0, 15.0, 24.0, 35.0, 48.0] {
            let e = b.mul_f64(-c);
            if e.hi < -700.0 {
                break;
            }
            s = s.add(exp_to_dd(e).mul_f64(sign));
            sign = -sign;
        }
        let sf = exp_to_dd(b.neg()).mul(s).mul_f64(2.0);
        (one.sub(sf).value(), sf.value())
    }
}

/// Smirnov's tail `P(Dₙ⁺ ≥ d)` for more data than the exact sum is taken for: the expansion
/// `e^(−z)·(1 − (2z² − 4z − 1)/(18n))` at `z = (6nd + 1)²/(18n)` (Simard and L'Ecuyer's form of
/// Smirnov's asymptotic series).
fn smirnov_asymptotic(n: f64, nd: Dd) -> f64 {
    let t = nd.mul_f64(6.0).add_f64(1.0);
    let z = t.mul(t).div(Dd::new(18.0 * n));
    let v = 1.0 - (2.0 * z.hi * z.hi - 4.0 * z.hi - 1.0) / (18.0 * n);
    if v <= 0.0 {
        return 0.0;
    }
    (v * exp(z.neg())).min(1.0)
}

/// Smirnov's tail `P(Dₙ⁺ ≥ d)` of the one-sided statistic of `n ≥ 1` data, at a double-double
/// `d`:
///
/// `d · Σⱼ C(n, j) (d + j/n)^(j−1) (1 − d − j/n)^(n−j)`, `j = 0, …, ⌊n(1 − d)⌋`
///
/// (Birnbaum and Tingey 1951). Every term is positive: each is the exponential of its
/// logarithm in double-double, and their sum is compensated.
pub(super) fn smirnov(n: u64, d: Dd) -> f64 {
    if d.hi.is_nan() {
        return f64::NAN;
    }
    if !positive(d) {
        return 1.0;
    }
    if !less(d, Dd::new(1.0)) {
        return 0.0;
    }
    let nf = n as f64;
    let nd = d.mul_f64(nf);
    if nd.hi < 1e-280 {
        return 1.0;
    }
    if n > SMIRNOV_EXACT {
        return smirnov_asymptotic(nf, nd);
    }
    // ln d − (n − 1) ln n, common to the terms.
    let base = ln_of(d).sub(ln(nf).mul_f64(nf - 1.0));
    // ln C(n, j).
    let mut ln_c = Dd::new(0.0);
    let mut sum = Acc::default();
    for j in 0..n {
        let jf = j as f64;
        // n(1 − d) − j, the numerator of the last factor.
        let b = Dd::new(nf - jf).sub(nd);
        if !positive(b) {
            break;
        }
        let a = nd.add_f64(jf);
        let l = base
            .add(ln_c)
            .add(ln_of(a).mul_f64(jf - 1.0))
            .add(ln_of(b).mul_f64(nf - jf));
        sum.add(exp(l));
        ln_c = ln_c.add(ln_ratio(nf - jf, jf + 1.0));
    }
    sum.total().value().min(1.0)
}

/// The arithmetic of Durbin's recursion: `f64`, or double-double.
trait Num: Copy {
    /// The entries `1/s!` kept in a product.
    const TERMS: usize;
    const ZERO: Self;
    fn of(x: Dd) -> Self;
    fn dd(self) -> Dd;
    /// The high part.
    fn top(self) -> f64;
    fn plus(self, b: Self) -> Self;
    fn times(self, b: Self) -> Self;
    /// `self · s` for a power of two `s`.
    fn scaled(self, s: f64) -> Self;
}

impl Num for f64 {
    const TERMS: usize = TERMS_F64;
    const ZERO: f64 = 0.0;
    #[inline]
    fn of(x: Dd) -> f64 {
        x.value()
    }
    #[inline]
    fn dd(self) -> Dd {
        Dd::new(self)
    }
    #[inline]
    fn top(self) -> f64 {
        self
    }
    #[inline]
    fn plus(self, b: f64) -> f64 {
        self + b
    }
    #[inline]
    fn times(self, b: f64) -> f64 {
        self * b
    }
    #[inline]
    fn scaled(self, s: f64) -> f64 {
        self * s
    }
}

impl Num for Dd {
    const TERMS: usize = TERMS_DD;
    const ZERO: Dd = Dd::new(0.0);
    #[inline]
    fn of(x: Dd) -> Dd {
        x
    }
    #[inline]
    fn dd(self) -> Dd {
        self
    }
    #[inline]
    fn top(self) -> f64 {
        self.hi
    }
    #[inline]
    fn plus(self, b: Dd) -> Dd {
        self.add(b)
    }
    #[inline]
    fn times(self, b: Dd) -> Dd {
        self.mul(b)
    }
    #[inline]
    fn scaled(self, s: f64) -> Dd {
        Dd {
            hi: self.hi * s,
            lo: self.lo * s,
        }
    }
}

/// The entries of Durbin's matrix `H` of the order `m = 2k − 1`, for `n·d = k − h` with
/// `0 < h ≤ 1`: `H[i][j] = 1/(i − j + 1)!` for `i − j + 1 ≥ 0` and 0 above, but for the first
/// column and the last row.
struct Durbin {
    m: usize,
    /// `1/s!`.
    w: Vec<Dd>,
    /// The first column, `H[i][0] = (1 − h^(i+1))/(i + 1)!`, the corner apart.
    first: Vec<Dd>,
    /// The last row by the distance from its end, `H[m−1][m−s] = (1 − h^s)/s!`, the corner
    /// apart.
    last: Vec<Dd>,
    /// `H[m−1][0] = (1 − 2hᵐ + max(0, 2h − 1)ᵐ)/m!`.
    corner: Dd,
}

impl Durbin {
    /// The entries up to `1/terms!`.
    fn new(nd: Dd, k: u64, terms: usize) -> Durbin {
        let m = 2 * k as usize - 1;
        let top = m.min(terms);
        // g = 1 − h, the fractional part of n·d.
        let g = nd.add_f64(-((k - 1) as f64));
        let one = Dd::new(1.0);
        let h = one.sub(g);
        let mut w = Vec::with_capacity(top + 1);
        w.push(one);
        for s in 1..=top {
            w.push(w[s - 1].div(Dd::new(s as f64)));
        }
        // 1 − h^s = g·(1 + h + … + h^(s−1)), which does not cancel.
        let mut edge = Vec::with_capacity(top + 1);
        edge.push(Dd::new(0.0));
        let (mut power, mut geometric) = (one, Dd::new(0.0));
        for wk in w.iter().skip(1) {
            geometric = geometric.add(power);
            power = power.mul(h);
            edge.push(g.mul(geometric).mul(*wk));
        }
        let first = edge[1..].to_vec();
        let corner = if m <= terms {
            let twice = one.sub(g.mul_f64(2.0));
            let (mut hm, mut tm) = (one, one);
            for _ in 0..m {
                hm = hm.mul(h);
                tm = tm.mul(twice);
            }
            let tm = if positive(twice) { tm } else { Dd::new(0.0) };
            one.sub(hm.mul_f64(2.0)).add(tm).mul(w[m])
        } else {
            Dd::new(0.0)
        };
        Durbin {
            m,
            w,
            first,
            last: edge,
            corner,
        }
    }

    /// `H[i][j]`.
    fn entry(&self, i: usize, j: usize) -> Dd {
        let m = self.m;
        if j > i + 1 {
            return Dd::new(0.0);
        }
        let s = i + 1 - j;
        if s >= self.w.len() {
            Dd::new(0.0)
        } else if i == m - 1 && j == 0 {
            self.corner
        } else if j == 0 {
            self.first[i]
        } else if i == m - 1 {
            self.last[s]
        } else {
            self.w[s]
        }
    }
}

/// A probability as a double-double times a power of two.
#[derive(Clone, Copy)]
struct Scaled {
    value: Dd,
    exp: i64,
}

impl Scaled {
    /// `(p, 1 − p)`.
    fn pair(self) -> (f64, f64) {
        if self.exp < -900 {
            let e = self.exp.max(-4000) as i32;
            return (ldexp_round(self.value, e), 1.0);
        }
        let s = pow2(self.exp.clamp(-900, 900) as i32);
        let p = Dd {
            hi: self.value.hi * s,
            lo: self.value.lo * s,
        };
        (
            p.value().clamp(0.0, 1.0),
            Dd::new(1.0).sub(p).value().clamp(0.0, 1.0),
        )
    }
}

/// `P(Dₙ < d)` as `n!/nⁿ·(Hⁿ)ₖₖ`, by `n` products of a row vector with `H`.
fn band<N: Num>(n: u64, nd: Dd, k: u64) -> Scaled {
    let h = Durbin::new(nd, k, N::TERMS);
    let m = h.m;
    let terms = N::TERMS;
    let w: Vec<N> = h.w.iter().map(|x| N::of(*x)).collect();
    let last: Vec<N> = h.last.iter().map(|x| N::of(*x)).collect();
    // The first column with its corner.
    let mut first: Vec<N> = h.first.iter().map(|x| N::of(*x)).collect();
    if m <= terms {
        first[m - 1] = N::of(h.corner);
    }
    let centre = k as usize - 1;
    let mut v = vec![N::ZERO; m];
    v[centre] = N::of(Dd::new(1.0));
    let mut next = vec![N::ZERO; m];
    let nf = n as f64;
    // The exponent of the vector, and the product of the i/n with its own.
    let mut exp = 0i64;
    let mut factor = Dd::new(1.0);
    let small = 1.0 / BIG;
    for step in 1..=n {
        let mut acc = N::ZERO;
        for (x, c) in v.iter().zip(&first) {
            acc = acc.plus(x.times(*c));
        }
        next[0] = acc;
        for j in 1..m {
            // The rows i = j − 1, …, of which the last of the matrix has its own entries.
            let end = (j + terms).min(m);
            let stop = if end == m { m - 1 } else { end };
            let mut acc = N::ZERO;
            for (x, c) in v[j - 1..stop].iter().zip(&w) {
                acc = acc.plus(x.times(*c));
            }
            if end == m {
                acc = acc.plus(v[m - 1].times(last[m - j]));
            }
            next[j] = acc;
        }
        core::mem::swap(&mut v, &mut next);
        let t = v[centre].top();
        if t > BIG {
            for x in v.iter_mut() {
                *x = x.scaled(small);
            }
            exp += 200;
        } else if t < small {
            for x in v.iter_mut() {
                *x = x.scaled(BIG);
            }
            exp -= 200;
        }
        factor = factor.mul_f64(step as f64).div(Dd::new(nf));
        if factor.hi < small {
            factor = factor.scaled(BIG);
            exp -= 200;
        }
    }
    Scaled {
        value: v[centre].dd().mul(factor),
        exp,
    }
}

/// `P(Dₙ < d)` as `n!/nⁿ·(Hⁿ)ₖₖ`, by squaring `H` (Marsaglia, Tsang and Wang's procedure),
/// in `f64`: for many data and a narrow matrix.
fn power(n: u64, nd: Dd, k: u64) -> Scaled {
    let h = Durbin::new(nd, k, usize::MAX);
    let m = h.m;
    let mut base: Vec<f64> = Vec::with_capacity(m * m);
    for i in 0..m {
        for j in 0..m {
            base.push(h.entry(i, j).value());
        }
    }
    let product = |a: &[f64], b: &[f64]| {
        let mut c = vec![0.0; m * m];
        for i in 0..m {
            for l in 0..m {
                let x = a[i * m + l];
                if x != 0.0 {
                    for j in 0..m {
                        c[i * m + j] += x * b[l * m + j];
                    }
                }
            }
        }
        c
    };
    let centre = (k as usize - 1) * (m + 1);
    let small = 1.0 / BIG;
    let settle = |a: &mut [f64], e: &mut i64| {
        if a[centre] > BIG {
            a.iter_mut().for_each(|x| *x *= small);
            *e += 200;
        } else if a[centre] < small {
            a.iter_mut().for_each(|x| *x *= BIG);
            *e -= 200;
        }
    };
    // The result and the running square, each with its exponent.
    let mut result: Option<(Vec<f64>, i64)> = None;
    let (mut square, mut square_exp) = (base, 0i64);
    let mut bits = n;
    loop {
        if bits & 1 == 1 {
            result = Some(match result {
                None => (square.clone(), square_exp),
                Some((r, e)) => {
                    let mut p = product(&r, &square);
                    let mut e = e + square_exp;
                    settle(&mut p, &mut e);
                    (p, e)
                }
            });
        }
        bits >>= 1;
        if bits == 0 {
            break;
        }
        square = product(&square, &square);
        square_exp *= 2;
        settle(&mut square, &mut square_exp);
    }
    let (r, e) = result.unwrap_or((vec![1.0; m * m], 0));
    // n!/nⁿ through its logarithm.
    let nf = n as f64;
    let l = lgamma_dd(nf + 1.0)
        .sub(ln(nf).mul_f64(nf))
        .add(LN_2.mul_f64(e as f64))
        .add(ln(r[centre]));
    Scaled {
        value: Dd::new(exp(l)),
        exp: 0,
    }
}

/// Pelz and Good's expansion of `P(Dₙ < d)` in powers of `1/√n` at `z = d√n` (1976), in the
/// form of its sums that converges fast for a small `z`:
/// `K₀(z) + K₁(z)/√n + K₂(z)/n + K₃(z)/n^(3/2)`.
fn pelz_good(n: f64, d: f64) -> f64 {
    let ex = |x: f64| exp(Dd::new(x));
    let z = n.sqrt() * d;
    let z2 = z * z;
    let z3 = z2 * z;
    let z4 = z2 * z2;
    let z6 = z4 * z2;
    let z8 = z4 * z4;
    let qlog = -PI2 / 8.0 / z2;
    if qlog < -745.0 {
        return 0.0;
    }
    let q = ex(qlog);
    let (k1a, k1b) = (-z2, PI2 / 4.0);
    let k2a = 6.0 * z6 + 2.0 * z4;
    let k2b = (2.0 * z4 - 5.0 * z2) * PI2 / 4.0;
    let k2c = PI4 * (1.0 - 2.0 * z2) / 16.0;
    let k3d = PI6 * (5.0 - 30.0 * z2) / 64.0;
    let k3c = PI4 * (-60.0 * z2 + 212.0 * z4) / 16.0;
    let k3b = PI2 * (135.0 * z4 - 96.0 * z6) / 4.0;
    let k3a = -30.0 * z6 - 90.0 * z8;
    let max_k = (16.0 * z / core::f64::consts::PI).ceil().max(1.0) as u32;
    // Σ c(2k − 1)·q^((2k−1)²), by Horner's rule in q⁸.
    let mut sums = [0.0f64; 4];
    for k in (1..=max_k).rev() {
        let o = (2 * k - 1) as f64;
        let o2 = o * o;
        let o4 = o2 * o2;
        let o6 = o4 * o2;
        let step = ex(8.0 * k as f64 * qlog);
        let c = [
            1.0,
            k1a + k1b * o2,
            k2a + k2b * o2 + k2c * o4,
            k3a + k3b * o2 + k3c * o4 + k3d * o6,
        ];
        for (s, c) in sums.iter_mut().zip(c) {
            *s = *s * step + c;
        }
    }
    let lead = q * SQRT_2PI.hi;
    let by = [z, 6.0 * z4, 72.0 * z4 * z3, 6480.0 * z8 * z2];
    for (s, b) in sums.iter_mut().zip(by) {
        *s = *s * lead / b;
    }
    // The sums over all the integers k, of K₂ and K₃.
    let q2log = -PI2 / 2.0 / z2;
    let root3z = 3.0f64.sqrt() * z;
    let (mut extra2, mut extra3) = (0.0, 0.0);
    for k in (1..=max_k).rev() {
        let kf = k as f64;
        let k2 = kf * kf;
        let p = ex(k2 * q2log);
        let kpi = core::f64::consts::PI * kf;
        extra2 += k2 * p;
        extra3 += (root3z + kpi) * (root3z - kpi) * k2 * p;
    }
    sums[2] += extra2 * PI2 * SQRT_2PI.hi / (-36.0 * z3);
    sums[3] += extra3 * PI2 * SQRT_2PI.hi / (216.0 * z6);
    let root = n.sqrt();
    let total = sums[0] + sums[1] / root + sums[2] / n + sums[3] / (n * root);
    total.clamp(0.0, 1.0)
}

/// `(P(Dₙ ≤ d), P(Dₙ > d))` of the two-sided statistic of `n ≥ 1` data, at a double-double
/// `d`.
pub(super) fn two_sided(n: u64, d: Dd) -> (f64, f64) {
    if d.hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let nf = n as f64;
    let one = Dd::new(1.0);
    let nd = d.mul_f64(nf);
    if !less(Dd::new(0.5), nd) {
        return (0.0, 1.0);
    }
    if !less(d, one) {
        return (1.0, 0.0);
    }
    if n == 1 {
        // 2d − 1 and 2(1 − d).
        return (
            d.mul_f64(2.0).add_f64(-1.0).value(),
            one.sub(d).mul_f64(2.0).value(),
        );
    }
    if !less(one, nd) {
        // n!/nⁿ·(2nd − 1)ⁿ, which is at most 1/2.
        let l = lgamma_dd(nf + 1.0)
            .sub(ln(nf).mul_f64(nf))
            .add(ln_of(nd.mul_f64(2.0).add_f64(-1.0)).mul_f64(nf));
        if l.hi < -700.0 {
            return (exp(l), 1.0);
        }
        let c = exp_to_dd(l);
        return (c.value(), one.sub(c).value());
    }
    let from_tail = |s: f64| {
        let s = s.min(1.0);
        (1.0 - s, s)
    };
    let u = nd.mul(d).hi;
    if d.hi >= 0.5 || u >= MILLER {
        return from_tail(2.0 * smirnov(n, d));
    }
    // ⌊nd⌋ + 1, and the order of the matrix.
    let floor = if nd.hi.floor() == nd.hi && nd.lo < 0.0 {
        nd.hi - 1.0
    } else {
        nd.hi.floor()
    };
    let k = floor as u64 + 1;
    let m = 2.0 * k as f64 - 1.0;
    if nf * m * m.min(TERMS_DD as f64) <= COST_DD {
        return band::<Dd>(n, nd, k).pair();
    }
    let by_vector = nf * m * m.min(TERMS_F64 as f64);
    let by_squares = 2.0 * (64 - n.leading_zeros()) as f64 * m * m * m;
    if by_vector.min(by_squares) <= COST_F64 {
        if u >= MILLER_F64 {
            return from_tail(2.0 * smirnov(n, d));
        }
        return if by_vector <= by_squares {
            band::<f64>(n, nd, k).pair()
        } else {
            power(n, nd, k).pair()
        };
    }
    if u >= MILLER_ASYMPTOTIC {
        return from_tail(2.0 * smirnov(n, d));
    }
    let c = pelz_good(nf, d.hi);
    (c, 1.0 - c)
}

/// The argument of a distribution function as a double-double.
#[inline]
fn arg<T: Real>(x: T) -> Dd {
    Dd::new(x.to_f64())
}

/// The distribution function `K(x)` of Kolmogorov's distribution, the limit of the
/// distribution of `√n·Dₙ` for the two-sided Kolmogorov–Smirnov statistic `Dₙ`:
/// `K(x) = 1 − 2 Σ (−1)^(k−1) e^(−2k²x²)`, for `x > 0` (0 below).
///
/// SciPy's `kstwobign.cdf` and `special.kolmogc`. Within 1 ulp, down to the
/// least subnormal: below 1 it is computed by the series of positive terms
/// `√(2π)/x · Σ e^(−(2k−1)²π²/(8x²))`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{kolmogorov_cdf, kolmogorov_sf};
///
/// assert!((kolmogorov_cdf(1.0_f64) - 0.7300003283226455).abs() < 1e-15);
/// // The 95% point.
/// assert!((kolmogorov_cdf(1.3580986393225505_f64) - 0.95).abs() < 1e-15);
/// assert_eq!(kolmogorov_cdf(0.0_f64), 0.0);
/// assert_eq!(kolmogorov_cdf(1.0_f64) + kolmogorov_sf(1.0_f64), 1.0);
/// ```
pub fn kolmogorov_cdf<T: Real>(x: T) -> T {
    T::from_f64(limiting(arg(x)).0)
}

/// The survival function `1 − K(x)` of Kolmogorov's distribution (see [`kolmogorov_cdf`]),
/// `2 Σ (−1)^(k−1) e^(−2k²x²)`, computed as such and not as `1 − cdf`.
///
/// SciPy's `kstwobign.sf` and `special.kolmogorov`. Within 1 ulp, down to the
/// least subnormal.
///
/// # Examples
///
/// ```
/// use a::math::stats::kolmogorov_sf;
///
/// assert!((kolmogorov_sf(1.0_f64) - 0.26999967167735456).abs() < 1e-16);
/// assert!((kolmogorov_sf(2.0_f64) - 0.0006709252557796953).abs() < 1e-18);
/// // The far tail.
/// assert!((kolmogorov_sf(18.0_f64) / 7.55449994472425e-282 - 1.0).abs() < 1e-14);
/// assert_eq!(kolmogorov_sf(-1.0_f64), 1.0);
/// ```
pub fn kolmogorov_sf<T: Real>(x: T) -> T {
    T::from_f64(limiting(arg(x)).1)
}

/// The distribution function `P(Dₙ ≤ d)` of the two-sided Kolmogorov–Smirnov statistic
/// `Dₙ = sup |Fₙ(x) − F(x)|` of `n` data from a continuous distribution `F`. NaN for `n = 0`.
///
/// SciPy's `kstwo.cdf(d, n)`. It is exact (the closed forms at the ends, Durbin's matrix in
/// between, twice Smirnov's tail above) wherever that takes no more than some tens of
/// milliseconds, which is every `d` for `n` up to about 7 000 and a small `d` beyond; Pelz and
/// Good's expansion takes over from there. The bounds, by region, are in the documentation of
/// the hypothesis tests.
///
/// # Examples
///
/// ```
/// use a::math::stats::{ks_cdf, ks_sf};
///
/// assert!((ks_cdf(10, 0.3_f64) - 0.7294644252).abs() < 1e-15);
/// assert!((ks_sf(10, 0.3_f64) - 0.2705355748).abs() < 1e-15);
/// // Nothing below 1/(2n), everything below 1.
/// assert_eq!(ks_cdf(10, 0.04_f64), 0.0);
/// assert_eq!(ks_cdf(10, 1.0_f64), 1.0);
/// assert!(ks_cdf(0, 0.5_f64).is_nan());
/// ```
pub fn ks_cdf<T: Real>(n: usize, d: T) -> T {
    if n == 0 {
        return T::NAN;
    }
    T::from_f64(two_sided(n as u64, arg(d)).0)
}

/// The survival function `P(Dₙ > d)` of the two-sided Kolmogorov–Smirnov statistic of `n` data
/// (see [`ks_cdf`]), computed as a tail: the p-value of the two-sided test. NaN for `n = 0`.
///
/// SciPy's `kstwo.sf(d, n)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::ks_sf;
///
/// assert!((ks_sf(10, 0.3_f64) - 0.2705355748).abs() < 1e-15);
/// // 2(1 − d)ⁿ from d = 1 − 1/n: here 2·10⁻²⁰⁰.
/// assert!((ks_sf(100, 0.99_f64) / 2e-200 - 1.0).abs() < 1e-13);
/// assert_eq!(ks_sf(100, 1.0_f64), 0.0);
/// ```
pub fn ks_sf<T: Real>(n: usize, d: T) -> T {
    if n == 0 {
        return T::NAN;
    }
    T::from_f64(two_sided(n as u64, arg(d)).1)
}

/// The survival function `P(Dₙ⁺ ≥ d)` of the one-sided Kolmogorov–Smirnov statistic
/// `Dₙ⁺ = sup (Fₙ(x) − F(x))` of `n` data, which is also that of `Dₙ⁻`: the p-value of the
/// one-sided tests. NaN for `n = 0`.
///
/// SciPy's `ksone.sf(d, n)` and `special.smirnov(n, d)`. It is the exact sum of Birnbaum and
/// Tingey for `n` up to 100 000 (within 2 ulps; 4 of its own where it is subnormal), and
/// Smirnov's asymptotic expansion beyond.
///
/// # Examples
///
/// ```
/// use a::math::stats::ks_one_sided_sf;
///
/// assert!((ks_one_sided_sf(10, 0.3_f64) - 0.1354635556).abs() < 1e-15);
/// assert_eq!(ks_one_sided_sf(10, 0.0_f64), 1.0);
/// assert_eq!(ks_one_sided_sf(10, 1.0_f64), 0.0);
/// ```
pub fn ks_one_sided_sf<T: Real>(n: usize, d: T) -> T {
    if n == 0 {
        return T::NAN;
    }
    T::from_f64(smirnov(n as u64, arg(d)))
}
