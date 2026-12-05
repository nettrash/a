//! The `f64` kernels of the gamma and beta families of distributions: the gamma density and
//! tails of a double-double argument, the incomplete beta function of a ratio, and the part
//! `ln Γ(z) − (z − k) ψ(z) + z` their entropies are sums of.

use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{
    beta_inc_pair, digamma_dd, expm1_of_dd, gamma_pq_of_dd, lbeta_dd, lgamma_dd, ln_beta_prefix,
    ln_dd, ln_gamma_prefix, stirling_rem,
};
use crate::math::special::{beta_inc, beta_inc_c, polygamma};
use crate::math::stats::kernel::{exp, sum};

/// `ln 2`.
pub(crate) const LN_2: Dd = Dd {
    hi: core::f64::consts::LN_2,
    lo: 2.319_046_813_846_299_6e-17,
};

/// `ln π`.
pub(crate) const LN_PI: Dd = Dd {
    hi: 1.144_729_885_849_400_2,
    lo: 1.026_595_116_270_782_6e-17,
};

/// `(1 + ln 2π)/2`.
const HALF_LN_2PI_PLUS_HALF: Dd = Dd {
    hi: 1.418_938_533_204_672_7,
    lo: 7.223_936_088_184_323e-17,
};

/// `2⁻⁹⁶⁰`: below it a product or a quotient has lost its low part to the subnormals, and above
/// its reciprocal it is about to overflow; the tails are then taken from logarithms.
pub(crate) const TINY: f64 = f64::from_bits(63 << 52);
/// `2⁹⁶⁰`.
pub(crate) const VAST: f64 = f64::from_bits(1983 << 52);

/// A tail whose logarithm is above `−2⁻¹⁰` is close to 1: its complement is not taken from that
/// logarithm where the kernel can give it.
const LN_NEAR_ONE: f64 = 0.000_976_562_5;

/// `2¹⁰²¹`: a ratio beyond it has no normal reciprocal.
const LAST: f64 = f64::from_bits(2044 << 52);

/// `2⁹⁰⁰`: from a parameter this large on, the double-double kernels of the incomplete beta
/// function give way to the functions of floats (and Student's distribution to the normal one).
pub(crate) const PLAIN: f64 = f64::from_bits(1923 << 52);

/// `n/d` of a double-double by a positive float, as a double-double; where the quotient leaves
/// the normal range, the rounded quotient.
#[inline]
pub(crate) fn quotient(n: Dd, d: f64) -> Dd {
    let q = n.hi / d;
    if !(q.abs() >= TINY && q.abs() <= VAST && (TINY..=VAST).contains(&d)) {
        return Dd::new(q);
    }
    n.div(Dd::new(d))
}

/// `−ln Γ(a + 1)` as a double-double, for `a > 0`.
#[inline]
fn neg_lgamma1p(a: f64) -> Dd {
    // The prefix x^a e^(−x)/Γ(a + 1) at x = 1.
    ln_gamma_prefix(a, 1.0).add_f64(1.0)
}

/// `ln(t^a e^(−t)/Γ(a + 1))` at a double-double `t` with a positive normal high part: the low
/// part to first order (the logarithm's derivative is `a/t − 1`).
#[inline]
fn ln_gamma_prefix_of_dd(a: f64, t: Dd) -> Dd {
    let l = ln_gamma_prefix(a, t.hi);
    if t.lo == 0.0 {
        l
    } else {
        l.add_f64((a - t.hi) * (t.lo / t.hi))
    }
}

/// The logarithm of the gamma density of shape `a` at a finite `x > 0`, where `t` is the scaled
/// argument (`x` times the rate) and `ln_rate` gives the logarithm of the rate:
/// `ln(rate) + (a − 1) ln t − t − ln Γ(a)`.
#[inline]
pub(crate) fn gamma_ln_pdf(a: f64, x: f64, t: Dd, ln_rate: impl Fn() -> Dd) -> Dd {
    if t.hi == f64::INFINITY {
        return Dd::new(f64::NEG_INFINITY);
    }
    if a == 1.0 {
        // The exponential distribution: no logarithm of the argument is left.
        return ln_rate().sub(t);
    }
    let lead = if t.hi >= f64::MIN_POSITIVE {
        ln_gamma_prefix_of_dd(a, t)
    } else {
        // The product is below the normal range: its logarithm from those of its factors.
        ln_rate()
            .add(ln_dd(x))
            .mul_f64(a)
            .sub(t)
            .add(neg_lgamma1p(a))
    };
    // t^a e^(−t)/Γ(a + 1) · a/x.
    lead.add(ln_dd(a)).sub(ln_dd(x))
}

/// `(P(a, t), Q(a, t))` of the scaled argument `t` of a finite `x > 0`, as [`gamma_ln_pdf`].
#[inline]
pub(crate) fn gamma_pq(a: f64, x: f64, t: Dd, ln_rate: impl Fn() -> Dd) -> (f64, f64) {
    if t.hi == f64::INFINITY {
        return (1.0, 0.0);
    }
    if t.hi < f64::MIN_POSITIVE {
        // P = t^a/Γ(a + 1) to a relative t: a small shape keeps it away from 0.
        let e = ln_rate().add(ln_dd(x)).mul_f64(a).add(neg_lgamma1p(a));
        return lower_from_ln(e);
    }
    gamma_pq_of_dd(a, t)
}

/// `(e^e, 1 − e^e)` for `e ≤ 0`, each computed as such.
#[inline]
fn lower_from_ln(e: Dd) -> (f64, f64) {
    let p = exp(e).min(1.0);
    let q = if e.hi < -700.0 {
        1.0
    } else {
        (-expm1_of_dd(e).value()).max(0.0)
    };
    (p, q)
}

/// The coefficients `B₂ₖ/(2k)`, `k = 1, …, 14`, of `ln z − 1/(2z) − ψ(z)` in `1/z²`.
const PSI_SERIES: [f64; 14] = [
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32_760.0,
    1.0 / 12.0,
    -3_617.0 / 8_160.0,
    43_867.0 / 14_364.0,
    -174_611.0 / 6_600.0,
    77_683.0 / 276.0,
    -236_364_091.0 / 65_520.0,
    657_931.0 / 12.0,
    -3_392_780_147.0 / 3_480.0,
];

/// `E_k(z) = ln Γ(z) − (z − k) ψ(z) + z` for `z > 0`, as a double-double: the entropies of the
/// gamma and beta families are sums of these.
///
/// From `z = 8` on in Stirling's form, where the large terms `z ln z` have cancelled on paper:
/// `(k − ½) ln z + (1 + ln 2π)/2 − k/(2z) + S(z) + (z − k) T(z)`, with `S` Stirling's remainder
/// of `ln Γ` and `T(z) = ln z − 1/(2z) − ψ(z) = Σ B₂ₖ/(2k z²ᵏ)`, whose fifteenth term is below
/// `2·10⁻²⁰` at 8.
pub(crate) fn entropy_part(z: f64, k: f64) -> Dd {
    if z >= 8.0 {
        let r = 1.0 / z;
        let u = r * r;
        let mut t = 0.0;
        for c in PSI_SERIES.iter().rev() {
            t = t * u + c;
        }
        let t = t * u;
        return ln_dd(z)
            .mul_f64(k - 0.5)
            .add(HALF_LN_2PI_PLUS_HALF)
            .sub(Dd::new(0.5 * k).div(Dd::new(z)))
            .add(stirling_rem(z))
            .add_f64((z - k) * t);
    }
    let psi = digamma_dd(z);
    if !psi.hi.is_finite() {
        // Below 2⁻¹⁰²⁴, where ψ = −1/z overflows.
        return Dd::new(if k > 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    lgamma_dd(z).sub(psi.mul(sum(z, -k))).add_f64(z)
}

/// [`entropy_part`] of a double-double `z`, its low part to first order:
/// `E_k′(z) = 1 − (z − k) ψ′(z)`.
pub(crate) fn entropy_part_of_dd(z: Dd, k: f64) -> Dd {
    let e = entropy_part(z.hi, k);
    if z.lo == 0.0 || !e.hi.is_finite() {
        return e;
    }
    e.add_f64(z.lo * (1.0 - (z.hi - k) * polygamma(1, z.hi)))
}

/// `(x, y)` with `x = r/(1 + r)` and `y = 1/(1 + r)` as double-doubles, the smaller as a
/// quotient and the other as its complement, for a normal `r` with a normal reciprocal.
#[inline]
fn split_ratio(r: Dd) -> (Dd, Dd) {
    if r.hi <= 1.0 {
        let x = r.div(r.add_f64(1.0));
        (x, Dd::new(1.0).sub(x))
    } else {
        let i = Dd::new(1.0).div(r);
        let y = i.div(i.add_f64(1.0));
        (Dd::new(1.0).sub(y), y)
    }
}

/// `(I_x(a, b), 1 − I_x(a, b))` at `x = r/(1 + r)` for a ratio `r ≥ 0` given as a double-double
/// (`ln_r` its logarithm, for a ratio beyond the normal range), as double-doubles.
///
/// The argument and its complement are formed in double-double from the ratio, so that neither
/// tail carries the rounding of an `x` beside 0 or 1. Where the ratio is below `2⁻⁹⁶⁰` (or above
/// `2⁹⁶⁰`), it is a rounded float, and the tail is the leading term of its series,
/// `x^a/(a B(a, b))` (or `y^b/(b B(a, b))`), from logarithms: a small parameter keeps it far from
/// zero where `x` itself underflows. Its complement is `−expm1` of that logarithm, which is good
/// to `2⁻⁶⁰` absolute: beside a tail close to 1 the kernel gives it instead, but for a ratio (or
/// reciprocal) below the normal range, where the complement is only as accurate as it is large.
pub(crate) fn beta_ratio_pair(a: f64, b: f64, r: Dd, ln_r: impl Fn() -> Dd) -> (Dd, Dd) {
    if r.hi.is_nan() {
        return (Dd::new(f64::NAN), Dd::new(f64::NAN));
    }
    if a.max(b) >= PLAIN {
        let x = r.hi / (1.0 + r.hi);
        let x = if x.is_nan() { 1.0 } else { x };
        return (Dd::new(beta_inc(a, b, x)), Dd::new(beta_inc_c(a, b, x)));
    }
    // Below TINY the ratio is a rounded float and x = r: the lower tail carries its rounding a
    // times over, and its logarithm does not. But for the complement of a tail close to 1 (a
    // tiny parameter), the kernel is the accurate one, while the ratio is a normal float.
    if r.hi < TINY {
        let l = ln_r();
        if r.hi == 0.0 && l.hi == f64::NEG_INFINITY {
            return (Dd::new(0.0), Dd::new(1.0));
        }
        let e = l.mul_f64(a).sub(ln_dd(a)).sub(lbeta_dd(a, b));
        if e.hi < -LN_NEAR_ONE || r.hi < f64::MIN_POSITIVE {
            let (p, q) = lower_from_ln(e);
            return (Dd::new(p), Dd::new(q));
        }
    }
    if r.hi > VAST {
        let l = ln_r();
        if r.hi == f64::INFINITY && l.hi == f64::INFINITY {
            return (Dd::new(1.0), Dd::new(0.0));
        }
        let e = l.mul_f64(-b).sub(ln_dd(b)).sub(lbeta_dd(a, b));
        if e.hi < -LN_NEAR_ONE || r.hi > LAST {
            let (q, p) = lower_from_ln(e);
            return (Dd::new(p), Dd::new(q));
        }
    }
    let (x, y) = split_ratio(r);
    beta_inc_pair(a, b, x, y)
}

/// `ln(x^a y^b / B(a, b))` at `x = r/(1 + r)`, `y = 1/(1 + r)`, for a ratio `r > 0` as in
/// [`beta_ratio_pair`], as a double-double.
pub(crate) fn beta_ratio_ln_prefix(a: f64, b: f64, r: Dd, ln_r: impl Fn() -> Dd) -> Dd {
    if a.max(b) >= PLAIN || r.hi < TINY || r.hi > VAST {
        // ln x = ln r − ln(1 + r) and ln y = −ln(1 + r), the logarithm of 1 + r from that of r
        // where the ratio is a rounded float (the power terms would carry its rounding a or b
        // times over).
        let l = ln_r();
        let l1 = if r.hi < TINY {
            Dd::new(r.hi)
        } else if r.hi > VAST {
            l
        } else {
            crate::math::special::gamma::kernels::ln_1p_of_dd(r)
        };
        return l
            .mul_f64(a)
            .sub(l1.mul_f64(a))
            .sub(l1.mul_f64(b))
            .sub(lbeta_dd(a, b));
    }
    let (x, y) = split_ratio(r);
    ln_beta_prefix(a, b, x, y)
}

/// The logarithm of the root `w` of `I_w(a, b) = t` (of `1 − I_w(a, b) = t` with `upper`) where
/// it is below the normal range, or with `of_complement` that of `1 − w` where that is: the
/// leading term of the tail's series inverted, `ln w = (ln(p a B(a, b)))/a` with `p` the lower
/// tail (`ln(1 − w) = (ln(q b B(a, b)))/b` with `q` the upper one), to a relative `w`.
pub(crate) fn beta_root_ln(a: f64, b: f64, t: f64, upper: bool, of_complement: bool) -> Dd {
    // The tail on the side of the root: t itself, or its complement (exact where it is small).
    let (par, tail) = if of_complement == upper {
        (if of_complement { b } else { a }, t)
    } else {
        (if of_complement { b } else { a }, 1.0 - t)
    };
    if tail <= 0.0 {
        return Dd::new(f64::NEG_INFINITY);
    }
    let l = ln_dd(tail).add(ln_dd(par)).add(lbeta_dd(a, b));
    let q = l.hi / par;
    if q.is_finite() && par >= TINY {
        l.div(Dd::new(par))
    } else {
        Dd::new(q)
    }
}
