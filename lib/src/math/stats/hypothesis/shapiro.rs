//! The Shapiro–Wilk test of normality, by Royston's approximations (1992, 1995: algorithm
//! AS R94).

use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::exp_to_dd;
use crate::math::stats::kernel::{norm_cdf, norm_quantile};
use crate::math::stats::kernel_a::{atan, ln, ln_of};

use super::sums::{
    Acc, Moments, any_nan, diff, max_abs, moments, positive, scale_for, sorted, values,
};

/// `6/π`.
const FRAC_6_PI: Dd = Dd {
    hi: 1.909_859_317_102_744,
    lo: -7.049_757_588_579_267e-18,
};

/// Royston's polynomials in `1/√n` for the last two coefficients, from the lowest power.
const LAST: [f64; 5] = [0.221157, -0.147981, -2.071190, 4.434685, -2.706056];
const LAST_BUT_ONE: [f64; 5] = [0.042981, -0.293762, -1.752461, 5.682633, -3.582633];

/// The result of the Shapiro–Wilk test.
///
/// # Examples
///
/// ```
/// use a::math::stats::shapiro_wilk;
///
/// let r = shapiro_wilk(&[2.1_f64, 3.4, 1.9, 5.6, 4.4, 3.8, 2.7, 3.1, 4.9, 3.3]).unwrap();
/// assert!((r.statistic - 0.9684644247094575).abs() < 1e-14);
/// assert!((r.p_value - 0.876253884698085).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapiroWilk<T> {
    /// The statistic `W`, between 0 and 1: close to 1 for data that look normal.
    pub statistic: T,
    /// The probability, for normal data, of a `W` no greater.
    pub p_value: T,
}

/// `c₀ + x·(c[0] + c[1]x + …)` in double-double.
fn poly(c0: Dd, c: &[f64], x: Dd) -> Dd {
    let mut p = Dd::new(0.0);
    for a in c.iter().rev() {
        p = p.mul(x).add_f64(*a);
    }
    p.mul(x).add(c0)
}

/// The coefficients `a` of the upper half of the sample, `a[n/2..]` of all `n`, least first
/// (those of the lower half are their negatives, and the middle one of an odd `n` is 0).
fn coefficients(n: usize) -> Vec<Dd> {
    if n == 3 {
        return vec![Dd::new(2.0).sqrt().mul_f64(0.5)];
    }
    let half = n / 2;
    let nf = n as f64;
    // The normal scores mᵢ = Φ⁻¹((i − 3/8)/(n + 1/4)) of the upper half.
    let m: Vec<Dd> = (n - half + 1..=n)
        .map(|i| norm_quantile((i as f64 - 0.375) / (nf + 0.25)))
        .collect();
    let mut sum = Acc::default();
    for x in &m {
        sum.add_dd(x.mul(*x));
    }
    let mtm = sum.total().mul_f64(2.0);
    let root = mtm.sqrt();
    let u = Dd::new(1.0).div(Dd::new(nf).sqrt());
    let (mn, mn1) = (m[half - 1], m[half - 2]);
    let an = poly(mn.div(root), &LAST, u);
    let an1 = poly(mn1.div(root), &LAST_BUT_ONE, u);
    let one = Dd::new(1.0);
    let phi = if n <= 5 {
        mtm.sub(mn.mul(mn).mul_f64(2.0))
            .div(one.sub(an.mul(an).mul_f64(2.0)))
    } else {
        mtm.sub(mn.mul(mn).mul_f64(2.0))
            .sub(mn1.mul(mn1).mul_f64(2.0))
            .div(
                one.sub(an.mul(an).mul_f64(2.0))
                    .sub(an1.mul(an1).mul_f64(2.0)),
            )
    };
    let scale = phi.sqrt();
    let mut a: Vec<Dd> = m.iter().map(|x| x.div(scale)).collect();
    a[half - 1] = an;
    if n > 5 {
        a[half - 2] = an1;
    }
    a
}

/// The p-value of `1 − W` for `n` data.
fn p_value(n: usize, w: Dd, rest: Dd) -> f64 {
    if !positive(rest) {
        return 1.0;
    }
    let nf = n as f64;
    if n == 3 {
        // 6/π·(asin √W − asin √(3/4)), the difference of the angles through its sine
        // √W/2 − √(3(1 − W))/2.
        let s = w.sqrt().sub(rest.mul_f64(3.0).sqrt()).mul_f64(0.5);
        if !positive(s) {
            return 0.0;
        }
        let tangent = s.div(Dd::new(1.0).sub(s.mul(s)).sqrt());
        return FRAC_6_PI.mul(atan(tangent)).value().clamp(0.0, 1.0);
    }
    let l = ln_of(rest);
    let (g, mu, sigma) = if n <= 11 {
        let gamma = -2.273 + 0.459 * nf;
        let t = Dd::new(gamma).sub(l);
        if !positive(t) {
            return 0.0;
        }
        let x = Dd::new(nf);
        (
            ln_of(t).neg(),
            poly(Dd::new(0.5440), &[-0.39978, 0.025054, -0.0006714], x),
            exp_to_dd(poly(Dd::new(1.3822), &[-0.77857, 0.062767, -0.0020322], x)),
        )
    } else {
        let x = ln(nf);
        (
            l,
            poly(Dd::new(-1.5861), &[-0.31082, -0.083751, 0.0038915], x),
            exp_to_dd(poly(Dd::new(-0.4803), &[-0.082676, 0.0030302], x)),
        )
    };
    norm_cdf(mu.sub(g).div(sigma))
}

/// The Shapiro–Wilk test of the null hypothesis that the data are a sample of a normal
/// distribution, of any mean and variance:
///
/// `W = (Σ aᵢ x₍ᵢ₎)²/Σ(xᵢ − x̄)²`,
///
/// the ratio of the best linear estimate of the variance from the ordered data to the sum of
/// squares. `None` for fewer than 3 data or more than 5 000 (the range of the approximations),
/// and for data that are all equal.
///
/// The coefficients `a` and the p-value are Royston's approximations (algorithm AS R94): the
/// coefficients from the normal scores `Φ⁻¹((i − 3/8)/(n + 1/4))` with his polynomial
/// corrections of the last two, and the p-value from his normalising transformations of
/// `1 − W` (exact for `n = 3`). SciPy's `shapiro`, and R's `shapiro.test`. The method is an
/// approximation: Royston gives the p-value as good to about two digits where it is below
/// 0.1. What is bounded here is the distance from that definition, computed with the normal
/// quantile and tail of this library and with the constants as `f64`s: the statistic within
/// 4 ulps, and the p-value as the definition gives it from a `1 − W` that is formed in
/// double-double but inherits the rounding of the coefficients, `W/(1 − W)` times over.
///
/// A NaN or an infinity among the data gives a NaN statistic and p-value.
///
/// # Examples
///
/// ```
/// use a::math::stats::shapiro_wilk;
///
/// let x = [2.1_f64, 3.4, 1.9, 5.6, 4.4, 3.8, 2.7, 3.1, 4.9, 3.3];
/// let r = shapiro_wilk(&x).unwrap();
/// assert!((r.statistic - 0.9684644247094575).abs() < 1e-14);
/// assert!((r.p_value - 0.876253884698085).abs() < 1e-12);
/// // Three data: the p-value is exact.
/// let r = shapiro_wilk(&[1.0_f64, 2.0, 4.0]).unwrap();
/// assert!((r.statistic - 0.9642857142857143).abs() < 1e-15);
/// assert!((r.p_value - 0.6368868450289705).abs() < 1e-14);
/// assert_eq!(shapiro_wilk(&[1.0_f64, 2.0]), None);
/// ```
pub fn shapiro_wilk<T: Real>(data: &[T]) -> Option<ShapiroWilk<T>> {
    let n = data.len();
    if !(3..=5000).contains(&n) {
        return None;
    }
    let nan = Some(ShapiroWilk {
        statistic: T::NAN,
        p_value: T::NAN,
    });
    if any_nan(data) {
        return nan;
    }
    let s = scale_for(max_abs(values(data)));
    let y = sorted(values(data).map(|x| x * s));
    let ss = match moments(y.iter().map(|x| Dd::new(*x))) {
        Moments::Nan => return nan,
        Moments::Flat(_) => return None,
        Moments::Spread { ss, .. } => ss,
    };
    let a = coefficients(n);
    // Σ aᵢ(x₍ᵢ₎ − x₍ₙ₊₁₋ᵢ₎) over the upper half: every term is positive.
    let mut sax = Acc::default();
    for (k, c) in a.iter().enumerate() {
        let i = n - a.len() + k;
        sax.add_dd(diff(y[i], y[n - 1 - i]).mul(*c));
    }
    let sax = sax.total();
    let one = Dd::new(1.0);
    let mut w = sax.mul(sax).div(ss);
    if positive(w.sub(one)) {
        w = one;
    }
    if n == 3 && positive(Dd::new(0.75).sub(w)) {
        w = Dd::new(0.75);
    }
    let p = p_value(n, w, one.sub(w));
    Some(ShapiroWilk {
        statistic: T::from_f64(w.value()),
        p_value: T::from_f64(p),
    })
}
