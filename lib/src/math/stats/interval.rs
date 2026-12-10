//! Confidence intervals: for a mean (Student's t, and the normal one for a known standard
//! deviation), for the difference of two means (Welch), for a variance (chi-squared), for a
//! proportion (Wilson, Clopper–Pearson, Agresti–Coull, Wald) and for a Poisson mean (Garwood).
//!
//! Everything is computed in `f64` and rounded once at the end, an `f32` result from the `f64`
//! one. A critical value is the inverse survival function of its distribution at the tail
//! `(1 − level)/2`, which is exact for a level of at least one half; the products and
//! quotients around it are double-doubles, so that an end carries the error of its critical
//! value and one rounding. The ends of Wilson's interval are computed in the form without a
//! subtraction, so that a lower end next to 0 keeps its relative accuracy.
//!
//! Everything here is re-exported from [`a::math::stats`](crate::math::stats).

use super::{Beta, ChiSquared, Continuous, Gamma, Normal, StudentT, mean, std_dev, variance};
use crate::math::special::Real;
use crate::math::special::dd::Dd;

/// An interval `[lower, upper]`: a confidence interval of an estimate.
///
/// A one-sided bound at the level `L` is the end of the two-sided interval at the level
/// `2L − 1`: the upper 95 % bound is the upper end of the 90 % interval.
///
/// # Examples
///
/// ```
/// use a::math::stats::Interval;
///
/// let i = Interval { lower: 1.0_f64, upper: 3.0 };
/// assert_eq!(i.width(), 2.0);
/// assert_eq!(i.midpoint(), 2.0);
/// assert!(i.contains(1.0) && i.contains(2.5) && !i.contains(3.5));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval<T> {
    /// The lower end.
    pub lower: T,
    /// The upper end.
    pub upper: T,
}

impl<T: Real> Interval<T> {
    /// `upper − lower`.
    ///
    /// ```
    /// use a::math::stats::Interval;
    ///
    /// assert_eq!(Interval { lower: -1.0_f32, upper: 0.5 }.width(), 1.5);
    /// ```
    pub fn width(&self) -> T {
        self.upper - self.lower
    }

    /// The middle, `lower + (upper − lower)/2`.
    ///
    /// ```
    /// use a::math::stats::Interval;
    ///
    /// assert_eq!(Interval { lower: -1.0_f64, upper: 0.5 }.midpoint(), -0.25);
    /// ```
    pub fn midpoint(&self) -> T {
        self.lower + (self.upper - self.lower) * T::HALF
    }

    /// Whether `lower ≤ x ≤ upper`; `false` for a NaN.
    ///
    /// ```
    /// use a::math::stats::Interval;
    ///
    /// let i = Interval { lower: 0.0_f64, upper: 1.0 };
    /// assert!(i.contains(0.0) && i.contains(1.0));
    /// assert!(!i.contains(1.5) && !i.contains(f64::NAN));
    /// ```
    pub fn contains(&self, x: T) -> bool {
        self.lower <= x && x <= self.upper
    }
}

/// The interval of the `f64` ends, in `T`.
#[inline]
fn made<T: Real>(lower: f64, upper: f64) -> Interval<T> {
    Interval {
        lower: T::from_f64(lower),
        upper: T::from_f64(upper),
    }
}

/// The tail `(1 − level)/2` of a two-sided interval, or `None` unless `0 < level < 1`.
///
/// The subtraction is exact for a level of at least one half, and rounded once below.
#[inline]
pub(super) fn tail<T: Real>(level: T) -> Option<f64> {
    let l = level.to_f64();
    (l > 0.0 && l < 1.0).then_some(0.5 * (1.0 - l))
}

/// The data as `f64`s.
fn widened<T: Real>(data: &[T]) -> Vec<f64> {
    data.iter().map(|x| x.to_f64()).collect()
}

/// `centre ± critical · scale`, each end rounded once.
#[inline]
pub(super) fn around(centre: Dd, critical: f64, scale: Dd) -> (f64, f64) {
    let half = scale.mul_f64(critical);
    (centre.sub(half).value(), centre.add(half).value())
}

/// `√(s²/n)` of a standard deviation `s` as a double-double.
#[inline]
fn standard_error(s: f64, n: usize) -> Dd {
    Dd::new(s).div(Dd::new(n as f64).sqrt())
}

/// The confidence interval of the mean of a normal sample whose variance is not known:
/// `m ± t·s/√n`, with the mean `m` and the standard deviation `s` of the data (divisor
/// `n − 1`) and `t` the upper `(1 − level)/2` point of Student's t distribution of `n − 1`
/// degrees of freedom.
///
/// `None` for fewer than two data, for a level that is not strictly between 0 and 1, and for
/// data whose mean or standard deviation is not finite (a NaN or an infinity among them).
/// Data that are all equal give the interval of no width.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_interval;
///
/// let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
/// let i = mean_interval(&x, 0.95).unwrap();
/// assert!((i.lower - 4.701377383741566).abs() < 1e-12);
/// assert!((i.upper - 5.948622616258434).abs() < 1e-12);
/// assert!(mean_interval(&[1.0_f64], 0.95).is_none());
/// assert!(mean_interval(&x, 1.0).is_none());
/// ```
pub fn mean_interval<T: Real>(data: &[T], level: T) -> Option<Interval<T>> {
    let x = widened(data);
    let i = mean_interval_from(x.len(), mean(&x)?, std_dev(&x)?, level.to_f64())?;
    Some(made(i.lower, i.upper))
}

/// As [`mean_interval`], from the number of data `n`, their mean and their standard deviation
/// (divisor `n − 1`).
///
/// `None` for `n < 2`, for a level that is not strictly between 0 and 1, for a mean that is
/// not finite and for a standard deviation that is negative or not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_interval_from;
///
/// let i = mean_interval_from(25, 10.0_f64, 2.0, 0.95).unwrap();
/// assert!((i.lower - 9.17444057534879).abs() < 1e-12);
/// assert!((i.upper - 10.82555942465121).abs() < 1e-12);
/// // One-sided: the upper 95 % bound is the upper end at 90 %.
/// let one = mean_interval_from(25, 10.0_f64, 2.0, 0.90).unwrap();
/// assert!((one.upper - 10.684352831963771).abs() < 1e-12);
/// ```
pub fn mean_interval_from<T: Real>(n: usize, mean: T, std_dev: T, level: T) -> Option<Interval<T>> {
    let (m, s) = (mean.to_f64(), std_dev.to_f64());
    let q = tail(level)?;
    if n < 2 || !m.is_finite() || !s.is_finite() || s < 0.0 {
        return None;
    }
    let t = StudentT::new((n - 1) as f64)?.isf(q);
    let (lower, upper) = around(Dd::new(m), t, standard_error(s, n));
    Some(made(lower, upper))
}

/// The confidence interval of the mean of a normal sample whose standard deviation `sigma`
/// is known: `m ± z·σ/√n`, with `z` the upper `(1 − level)/2` point of the standard normal
/// distribution.
///
/// `None` for no data, for a level that is not strictly between 0 and 1, for a `sigma` that
/// is negative or not finite, and for data whose mean is not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_interval_z;
///
/// let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
/// let i = mean_interval_z(&x, 0.75, 0.95).unwrap();
/// assert!((i.lower - 4.805286065868871).abs() < 1e-12);
/// assert!((i.upper - 5.844713934131129).abs() < 1e-12);
/// ```
pub fn mean_interval_z<T: Real>(data: &[T], sigma: T, level: T) -> Option<Interval<T>> {
    let x = widened(data);
    let i = mean_interval_z_from(x.len(), mean(&x)?, sigma.to_f64(), level.to_f64())?;
    Some(made(i.lower, i.upper))
}

/// As [`mean_interval_z`], from the number of data `n` and their mean.
///
/// `None` for `n = 0`, for a level that is not strictly between 0 and 1, for a mean that is
/// not finite and for a `sigma` that is negative or not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_interval_z_from;
///
/// let i = mean_interval_z_from(100, 50.0_f64, 5.0, 0.95).unwrap();
/// assert!((i.lower - 49.02001800772997).abs() < 1e-12);
/// assert!((i.upper - 50.97998199227003).abs() < 1e-12);
/// ```
pub fn mean_interval_z_from<T: Real>(n: usize, mean: T, sigma: T, level: T) -> Option<Interval<T>> {
    let (m, s) = (mean.to_f64(), sigma.to_f64());
    let q = tail(level)?;
    if n == 0 || !m.is_finite() || !s.is_finite() || s < 0.0 {
        return None;
    }
    let z = Normal::<f64>::standard().isf(q);
    let (lower, upper) = around(Dd::new(m), z, standard_error(s, n));
    Some(made(lower, upper))
}

/// The confidence interval of the difference `mean(x) − mean(y)` of the means of two
/// independent normal samples whose variances need not be equal (Welch): `d ± t·√(s₁²/n₁ +
/// s₂²/n₂)`, with `t` the upper `(1 − level)/2` point of Student's t distribution of the
/// Welch–Satterthwaite degrees of freedom
/// `ν = (s₁²/n₁ + s₂²/n₂)² / ((s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1))`.
///
/// `None` for a sample of fewer than two data, for a level that is not strictly between 0 and
/// 1, and for data whose mean or variance is not finite. Two samples of no variance give the
/// interval of no width.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_difference_interval;
///
/// let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
/// let y = [3.9_f64, 4.4, 5.1, 4.0, 4.6, 3.7];
/// let i = mean_difference_interval(&x, &y, 0.95).unwrap();
/// assert!((i.lower - 0.3042137051890633).abs() < 1e-12);
/// assert!((i.upper - 1.7791196281442705).abs() < 1e-12);
/// ```
pub fn mean_difference_interval<T: Real>(x: &[T], y: &[T], level: T) -> Option<Interval<T>> {
    let (x, y) = (widened(x), widened(y));
    let spread = |v: &[f64]| variance(v).filter(|v| v.is_finite()).map(Dd::new);
    let a = (x.len(), mean_of(&x)?, spread(&x)?);
    let b = (y.len(), mean_of(&y)?, spread(&y)?);
    let (lower, upper) = welch(a, b, tail(level)?)?;
    Some(made(lower, upper))
}

/// As [`mean_difference_interval`], from each sample's `(n, mean, standard deviation)`, the
/// standard deviations with the divisor `n − 1`.
///
/// `None` for an `n` below 2, for a level that is not strictly between 0 and 1, for a mean
/// that is not finite and for a standard deviation that is negative or not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean_difference_interval_from;
///
/// let i = mean_difference_interval_from((12, 5.0_f64, 1.5), (15, 4.0, 2.5), 0.95).unwrap();
/// assert!((i.lower - -0.6063975271054085).abs() < 1e-12);
/// assert!((i.upper - 2.6063975271054085).abs() < 1e-12);
/// ```
pub fn mean_difference_interval_from<T: Real>(
    x: (usize, T, T),
    y: (usize, T, T),
    level: T,
) -> Option<Interval<T>> {
    let q = tail(level)?;
    let sd = |s: T| {
        let s = s.to_f64();
        (s.is_finite() && s >= 0.0).then(|| Dd::new(s).mul_f64(s))
    };
    let a = (x.0, Dd::new(x.1.to_f64()), sd(x.2)?);
    let b = (y.0, Dd::new(y.1.to_f64()), sd(y.2)?);
    let (lower, upper) = welch(a, b, q)?;
    Some(made(lower, upper))
}

/// The mean of the data as a double-double, so that the difference of two means that are
/// close keeps its digits; `None` for no data or a mean that is not finite.
fn mean_of(data: &[f64]) -> Option<Dd> {
    let sum = data.iter().fold(Dd::new(0.0), |s, &x| s.add_f64(x));
    let m = sum.div(Dd::new(data.len() as f64));
    if m.hi.is_finite() {
        return Some(m);
    }
    // The sum left the range, or the data are not finite: the mean of the describing
    // statistics, which scales.
    mean(data).filter(|m| m.is_finite()).map(Dd::new)
}

/// Welch's interval from each sample's `(n, mean, variance)` and the tail.
fn welch(a: (usize, Dd, Dd), b: (usize, Dd, Dd), q: f64) -> Option<(f64, f64)> {
    if a.0 < 2 || b.0 < 2 || !a.1.hi.is_finite() || !b.1.hi.is_finite() {
        return None;
    }
    let (na, nb) = (a.0 as f64, b.0 as f64);
    let d = a.1.sub(b.1);
    let (va, vb) = (a.2.div(Dd::new(na)), b.2.div(Dd::new(nb)));
    let v = va.add(vb);
    if v.hi == 0.0 {
        let d = d.value();
        return Some((d, d));
    }
    // ν = v²/(va²/(na − 1) + vb²/(nb − 1)), between the smaller of the two `n − 1` and their
    // sum.
    let below = va
        .mul(va)
        .div(Dd::new(na - 1.0))
        .add(vb.mul(vb).div(Dd::new(nb - 1.0)));
    let nu = v.mul(v).div(below).value();
    let t = StudentT::new(nu)?.isf(q);
    Some(around(d, t, v.sqrt()))
}

/// The confidence interval of the variance of a normal sample:
/// `[(n − 1)s²/χ²₁, (n − 1)s²/χ²₀]`, with `s²` the variance of the data (divisor `n − 1`) and
/// `χ²₁` and `χ²₀` the upper and the lower `(1 − level)/2` points of the chi-squared
/// distribution of `n − 1` degrees of freedom. The square roots of its ends are the interval
/// of the standard deviation.
///
/// `None` for fewer than two data, for a level that is not strictly between 0 and 1, and for
/// data whose variance is not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::variance_interval;
///
/// let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
/// let i = variance_interval(&x, 0.95).unwrap();
/// assert!((i.lower - 0.24324344836395612).abs() < 1e-12);
/// assert!((i.upper - 2.3049121461808983).abs() < 1e-12);
/// ```
pub fn variance_interval<T: Real>(data: &[T], level: T) -> Option<Interval<T>> {
    let x = widened(data);
    let i = variance_interval_from(x.len(), variance(&x)?, level.to_f64())?;
    Some(made(i.lower, i.upper))
}

/// As [`variance_interval`], from the number of data `n` and their variance (divisor
/// `n − 1`).
///
/// `None` for `n < 2`, for a level that is not strictly between 0 and 1 and for a variance
/// that is negative or not finite.
///
/// # Examples
///
/// ```
/// use a::math::stats::variance_interval_from;
///
/// let i = variance_interval_from(20, 4.0_f64, 0.90).unwrap();
/// assert!((i.lower - 2.5212709674455254).abs() < 1e-12);
/// assert!((i.upper - 7.5120986323023).abs() < 1e-12);
/// ```
pub fn variance_interval_from<T: Real>(n: usize, variance: T, level: T) -> Option<Interval<T>> {
    let v = variance.to_f64();
    let q = tail(level)?;
    if n < 2 || !v.is_finite() || v < 0.0 {
        return None;
    }
    let df = (n - 1) as f64;
    let chi = ChiSquared::new(df)?;
    let total = Dd::new(df).mul_f64(v);
    let lower = total.div(Dd::new(chi.isf(q))).value();
    let upper = total.div(Dd::new(chi.quantile(q))).value();
    Some(made(lower, upper))
}

/// The method of a confidence interval of a binomial proportion, for
/// [`proportion_interval`]. In the formulae of the methods there are `k` successes in `n`
/// trials, `p̂ = k/n`, and `z` is the upper `(1 − level)/2` point of the standard normal
/// distribution.
///
/// # Examples
///
/// ```
/// use a::math::stats::{ProportionMethod, proportion_interval};
///
/// let wilson = proportion_interval(7, 20, 0.95_f64, ProportionMethod::Wilson).unwrap();
/// let exact = proportion_interval(7, 20, 0.95_f64, ProportionMethod::ClopperPearson).unwrap();
/// // The exact interval is the wider.
/// assert!(exact.lower < wilson.lower && wilson.upper < exact.upper);
/// assert_eq!(ProportionMethod::default(), ProportionMethod::Wilson);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProportionMethod {
    /// Wilson's score interval, the `p` that the score test does not reject:
    /// `(p̂ + z²/2n ± z√(p̂(1 − p̂)/n + z²/4n²))/(1 + z²/n)`. Close to the nominal coverage for
    /// every `n`, and the default.
    #[default]
    Wilson,
    /// Wilson's score interval with the continuity correction (Newcombe 1998, method 4):
    /// wider, and close to the exact interval.
    WilsonCorrected,
    /// The exact interval of Clopper and Pearson (1934), from the binomial distribution
    /// itself: the lower end is the `(1 − level)/2` quantile of `Beta(k, n − k + 1)` and the
    /// upper end the upper `(1 − level)/2` point of `Beta(k + 1, n − k)`. Its coverage is
    /// never below the level.
    ClopperPearson,
    /// The interval of Agresti and Coull (1998): Wald's about the centre of Wilson's,
    /// `p̃ ± z√(p̃(1 − p̃)/ñ)` with `ñ = n + z²` and `p̃ = (k + z²/2)/ñ`, cut to `[0, 1]`.
    AgrestiCoull,
    /// Wald's interval, the normal approximation `p̂ ± z√(p̂(1 − p̂)/n)` cut to `[0, 1]`. It
    /// has no width at `k = 0` and `k = n` and covers poorly for a small `n` or a `p` near 0
    /// or 1: it is here for comparison.
    Wald,
}

/// The confidence interval of the probability of success of a binomial distribution, from
/// `successes` in `trials`, by the `method`.
///
/// The lower end is 0 for no success and the upper end is 1 for no failure, by every method
/// but Wald's and Agresti and Coull's, which give what their formulae give, cut to
/// `[0, 1]`. `None` for no trial, for more successes than trials and for a level that is not
/// strictly between 0 and 1. The counts are taken as `f64`s, exact up to `2⁵³`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{ProportionMethod, proportion_interval};
///
/// let i = proportion_interval(7, 20, 0.95_f64, ProportionMethod::Wilson).unwrap();
/// assert!((i.lower - 0.1811918241010821).abs() < 1e-12);
/// assert!((i.upper - 0.5671457233147637).abs() < 1e-12);
/// let i = proportion_interval(7, 20, 0.95_f64, ProportionMethod::ClopperPearson).unwrap();
/// assert!((i.lower - 0.15390920478454118).abs() < 1e-12);
/// assert!((i.upper - 0.592188534532828).abs() < 1e-12);
/// // No success in 10 trials: the "rule of three" is the exact upper end at 95 % one-sided.
/// let i = proportion_interval(0, 10, 0.90_f64, ProportionMethod::ClopperPearson).unwrap();
/// assert_eq!(i.lower, 0.0);
/// assert!((i.upper - 0.2588655508930523).abs() < 1e-12);
/// assert!(proportion_interval(3, 2, 0.95_f64, ProportionMethod::Wilson).is_none());
/// ```
pub fn proportion_interval<T: Real>(
    successes: u64,
    trials: u64,
    level: T,
    method: ProportionMethod,
) -> Option<Interval<T>> {
    let q = tail(level)?;
    if trials == 0 || successes > trials {
        return None;
    }
    let (k, n) = (successes as f64, trials as f64);
    let m = (trials - successes) as f64;
    if method == ProportionMethod::ClopperPearson {
        let lower = if successes == 0 {
            0.0
        } else {
            Beta::new(k, m + 1.0)?.quantile(q)
        };
        let upper = if successes == trials {
            1.0
        } else {
            Beta::new(k + 1.0, m)?.isf(q)
        };
        return Some(made(lower, upper));
    }
    let z = Normal::<f64>::standard().isf(q);
    let z2 = Dd::new(z).mul_f64(z);
    let (lower, upper) = match method {
        ProportionMethod::Wilson => wilson(k, m, n, z, z2),
        ProportionMethod::WilsonCorrected => wilson_corrected(k, m, n, z, z2),
        ProportionMethod::AgrestiCoull => {
            let wide = z2.add_f64(n);
            let centre = z2.mul_f64(0.5).add_f64(k).div(wide);
            // 1 − p̃ from the failures, without the subtraction.
            let rest = z2.mul_f64(0.5).add_f64(m).div(wide);
            let (lower, upper) = around(centre, z, centre.mul(rest).div(wide).sqrt());
            (Dd::new(lower.max(0.0)), Dd::new(upper.min(1.0)))
        }
        ProportionMethod::Wald => {
            let centre = Dd::new(k).div(Dd::new(n));
            let rest = Dd::new(m).div(Dd::new(n));
            let (lower, upper) = around(centre, z, centre.mul(rest).div(Dd::new(n)).sqrt());
            (Dd::new(lower.max(0.0)), Dd::new(upper.min(1.0)))
        }
        ProportionMethod::ClopperPearson => unreachable!(),
    };
    Some(made(lower.value(), upper.value()))
}

/// The ends of Wilson's interval for `k` successes and `m` failures in `n` trials.
///
/// With `s = 2k + z² + z√(z² + 4km/n)`, a sum of positive terms, the upper end is
/// `s/(2(n + z²))`, and the lower end `(2k + z² − z√…)/(2(n + z²))` is `2k²/(n·s)`, since
/// `(2k + z²)² − z²(z² + 4km/n) = 4k²(1 + z²/n)`: neither has a subtraction.
fn wilson(k: f64, m: f64, n: f64, z: f64, z2: Dd) -> (Dd, Dd) {
    let root = z2
        .add(Dd::new(4.0 * k).mul_f64(m).div(Dd::new(n)))
        .sqrt()
        .mul_f64(z);
    let s = z2.add_f64(2.0 * k).add(root);
    let lower = Dd::new(2.0 * k).mul_f64(k).div(s.mul_f64(n));
    let upper = if m == 0.0 {
        Dd::new(1.0)
    } else {
        s.div(z2.add_f64(n).mul_f64(2.0))
    };
    (lower, upper)
}

/// As [`wilson`] with the continuity correction.
///
/// With `D = z² − 2 − 1/n + 4k(m + 1)/n` and `s = 2k − 1 + z² + z√D`, Newcombe's lower end
/// `(2k + z² − 1 − z√D)/(2(n + z²))` is `(2k − 1)²/(2n·s)`, since
/// `(2k − 1 + z²)² − z²D = (2k − 1)²(1 + z²/n)`: it is positive for every `k ≥ 1`, and 0 by
/// convention for `k = 0`. The upper end is `(2k + 1 + z² + z√D′)/(2(n + z²))` with
/// `D′ = z² − 2 − 1/n + 4(k + 1)m/n`, a sum of positive terms for `m ≥ 1` that is below 1 (it
/// is one less the lower end of the failures), and 1 by convention for `m = 0`.
fn wilson_corrected(k: f64, m: f64, n: f64, z: f64, z2: Dd) -> (Dd, Dd) {
    let base = z2.add_f64(-2.0).sub(Dd::new(1.0).div(Dd::new(n)));
    let lower = if k == 0.0 {
        Dd::new(0.0)
    } else {
        let d = base.add(Dd::new(4.0 * k).mul_f64(m + 1.0).div(Dd::new(n)));
        let s = z2.add_f64(2.0 * k - 1.0).add(d.sqrt().mul_f64(z));
        let odd = 2.0 * k - 1.0;
        Dd::new(odd).mul_f64(odd).div(s.mul_f64(2.0 * n))
    };
    let upper = if m == 0.0 {
        Dd::new(1.0)
    } else {
        let d = base.add(Dd::new(4.0 * (k + 1.0)).mul_f64(m).div(Dd::new(n)));
        let s = z2.add_f64(2.0 * k + 1.0).add(d.sqrt().mul_f64(z));
        s.div(z2.add_f64(n).mul_f64(2.0))
    };
    (lower, upper)
}

/// The exact confidence interval of the mean of a Poisson distribution from one observed
/// `count` (Garwood 1936): the lower end is the `(1 − level)/2` quantile of `Gamma(count, 1)`
/// (0 for a count of 0) and the upper end the upper `(1 − level)/2` point of
/// `Gamma(count + 1, 1)`; they are half the chi-squared points of `2·count` and
/// `2·count + 2` degrees of freedom. For a rate, divide both ends by the exposure.
///
/// `None` for a level that is not strictly between 0 and 1.
///
/// # Examples
///
/// ```
/// use a::math::stats::poisson_interval;
///
/// let i = poisson_interval(10, 0.95_f64).unwrap();
/// assert!((i.lower - 4.7953886961324335).abs() < 1e-12);
/// assert!((i.upper - 18.39035604201778).abs() < 1e-12);
/// let none = poisson_interval(0, 0.95_f64).unwrap();
/// assert_eq!(none.lower, 0.0);
/// assert!((none.upper - 3.6888794541139363).abs() < 1e-12);
/// ```
pub fn poisson_interval<T: Real>(count: u64, level: T) -> Option<Interval<T>> {
    let q = tail(level)?;
    let k = count as f64;
    let lower = if count == 0 {
        0.0
    } else {
        Gamma::new(k, 1.0)?.quantile(q)
    };
    let upper = Gamma::new(k + 1.0, 1.0)?.isf(q);
    Some(made(lower, upper))
}
