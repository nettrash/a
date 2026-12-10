//! Sums, means and moments of a slice.
//!
//! Everything is computed in `f64` on the exact values of the data and rounded once at the
//! end, an `f32` result from the `f64` one. Sums are accumulated in double-double ([`Acc`]), the
//! deviations from the mean are double-doubles too, and so are their powers, so that the error
//! of a statistic is that of its last few operations and not of its `n` additions.

use super::eft::{Acc, Dd, exponent, ldexp, pow2};
use crate::math::special::Real;
use crate::math::special::dd::Dd as KernelDd;
use crate::math::special::gamma::kernels::{exp_of_dd, ln_dd};

/// The values of a slice as `f64`s, exactly.
#[inline]
pub(super) fn values<T: Real>(data: &[T]) -> impl Iterator<Item = f64> + Clone + '_ {
    data.iter().map(|x| x.to_f64())
}

/// What one pass over the data finds: how many, the least and the greatest that are not NaN,
/// whether there is a NaN or an infinity, and the sum.
pub(super) struct Scan {
    pub n: usize,
    pub min: f64,
    pub max: f64,
    pub nan: bool,
    acc: Acc,
}

impl Scan {
    /// Whether every datum is finite.
    #[inline]
    pub(super) fn finite(&self) -> bool {
        !self.nan && self.min.is_finite() && self.max.is_finite()
    }
}

/// One pass over the data.
pub(super) fn scan(data: impl Iterator<Item = f64>) -> Scan {
    let mut s = Scan {
        n: 0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        nan: false,
        acc: Acc::default(),
    };
    for x in data {
        s.n += 1;
        s.nan |= x.is_nan();
        if x < s.min {
            s.min = x;
        }
        if x > s.max {
            s.max = x;
        }
        s.acc.add(x);
    }
    s
}

/// A sum: a double-double times a power of two, or what an infinity or a NaN makes of it.
pub(super) enum Total {
    /// `sum · 2^exp`.
    Finite(Dd, i32),
    /// An infinity or NaN.
    Special(f64),
}

/// The sum of the data that `s` is the scan of.
pub(super) fn total(data: impl Iterator<Item = f64>, s: &Scan) -> Total {
    if s.n == 0 {
        return Total::Finite(Dd::ZERO, 0);
    }
    if !s.finite() {
        // `∞ − ∞` and anything with a NaN are NaN; else the infinity.
        return Total::Special(if s.nan || s.min == -s.max {
            f64::NAN
        } else if s.max == f64::INFINITY {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        });
    }
    if !s.acc.broke() {
        return Total::Finite(s.acc.total(), 0);
    }
    // A partial sum overflowed, though the sum itself need not: once more, scaled down. What
    // the small terms lose by it is far below the error bound, which is relative to `Σ|x|`.
    let mut acc = Acc::default();
    let down = pow2(-64);
    for x in data {
        acc.add(x * down);
    }
    Total::Finite(acc.total(), 64)
}

/// A mean: a double-double, or an infinity or NaN.
pub(super) enum Mean {
    Finite(Dd),
    Special(f64),
}

impl Mean {
    /// The nearest `f64`.
    #[inline]
    pub(super) fn value(&self) -> f64 {
        match self {
            Mean::Finite(m) => m.value(),
            Mean::Special(v) => *v,
        }
    }
}

/// The mean of the data that `s` is the scan of, which is not empty.
pub(super) fn mean_of(data: impl Iterator<Item = f64>, s: &Scan) -> Mean {
    match total(data, s) {
        // The mean is no larger than the largest datum, so that scaling it back is exact.
        Total::Finite(t, e) => Mean::Finite(t.div_f64(s.n as f64).scaled(e)),
        Total::Special(v) => Mean::Special(v),
    }
}

/// The deviations from a mean, scaled by a power of two so that none of their powers
/// overflows or underflows: `z = (x − mean)·2^(−shift)`, below 1 in absolute value (below
/// `2²⁵` for a spread beyond `2¹⁰⁰⁰`).
pub(super) struct Centre {
    /// `2^(−shift)`.
    scale: f64,
    pub shift: i32,
    /// The mean times `scale`.
    mean: Dd,
}

impl Centre {
    /// The deviations of finite data between `min` and `max` from their mean
    /// `sum·2^exp/count`; `None` when the two ends are equal, and every deviation is zero.
    ///
    /// The mean is divided out after the scaling, so that the mean of subnormal data, which
    /// no double-double holds to more than the last bit of an `f64`, is as good as any other.
    pub(super) fn new(sum: Dd, exp: i32, count: Dd, min: f64, max: f64) -> Option<Centre> {
        let range = max - min;
        if range == 0.0 {
            return None;
        }
        let shift = if range.is_finite() {
            (exponent(range) + 1).clamp(-1000, 1000)
        } else {
            1000
        };
        Some(Centre {
            scale: pow2(-shift),
            shift,
            mean: sum.scaled(-shift).scaled(exp).div(count),
        })
    }

    /// The scaled deviation of `x`.
    #[inline]
    pub(super) fn z(&self, x: f64) -> Dd {
        let d = Dd::sum(x * self.scale, -self.mean.hi);
        Dd::sum(d.hi, d.lo - self.mean.lo)
    }
}

/// The sums of the second, third and fourth powers of scaled deviations.
pub(super) struct Powers {
    pub s2: Dd,
    pub s3: Dd,
    pub s4: Dd,
}

/// The power sums of the deviations of the data; the third and fourth only if `high`.
fn powers(data: impl Iterator<Item = f64>, c: &Centre, high: bool) -> Powers {
    let (mut a2, mut a3, mut a4) = (Acc::default(), Acc::default(), Acc::default());
    for x in data {
        let z = c.z(x);
        let z2 = z.sqr();
        a2.add_dd(z2);
        if high {
            a3.add_dd(z2.mul(z));
            a4.add_dd(z2.sqr());
        }
    }
    Powers {
        s2: a2.total(),
        s3: a3.total(),
        s4: a4.total(),
    }
}

/// The spread of the data about their mean.
pub(super) enum Spread {
    /// An infinity or a NaN among the data: every moment about the mean is NaN.
    Nan,
    /// All the data are equal.
    Flat,
    /// The power sums of `z = (x − mean)·2^(−shift)`.
    Sums(Powers, i32),
}

/// The number of data and their spread; `None` if there are none.
pub(super) fn spread<I>(data: I, high: bool) -> Option<(usize, Spread)>
where
    I: Iterator<Item = f64> + Clone,
{
    let s = scan(data.clone());
    if s.n == 0 {
        return None;
    }
    let Total::Finite(sum, exp) = total(data.clone(), &s) else {
        return Some((s.n, Spread::Nan));
    };
    let Some(c) = Centre::new(sum, exp, Dd::new(s.n as f64), s.min, s.max) else {
        return Some((s.n, Spread::Flat));
    };
    let p = powers(data, &c, high);
    Some((s.n, Spread::Sums(p, c.shift)))
}

/// The variance with the divisor `n − ddof`, and the same of the standard deviation if `root`.
pub(super) fn variance_of<I>(data: I, ddof: usize, root: bool) -> Option<f64>
where
    I: Iterator<Item = f64> + Clone,
{
    let (n, spread) = spread(data, false)?;
    if n <= ddof {
        return None;
    }
    Some(match spread {
        Spread::Nan => f64::NAN,
        Spread::Flat => 0.0,
        Spread::Sums(p, shift) => {
            let v = p.s2.div_f64((n - ddof) as f64);
            if root {
                ldexp(v.sqrt().value(), shift)
            } else {
                ldexp(v.value(), 2 * shift)
            }
        }
    })
}

/// The skewness `g₁ = m₃/m₂^(3/2)` of the power sums of `n` data.
fn g1(p: &Powers, n: usize) -> Dd {
    let n = Dd::new(n as f64);
    p.s3.mul(n.sqrt()).div(p.s2.mul(p.s2.sqrt()))
}

/// The excess kurtosis `g₂ = m₄/m₂² − 3` of the power sums of `n` data.
fn g2(p: &Powers, n: usize) -> Dd {
    p.s4.mul_f64(n as f64).div(p.s2.sqr()).add_f64(-3.0)
}

/// The skewness; bias-corrected if `corrected`.
fn skewness_of<I>(data: I, corrected: bool) -> Option<f64>
where
    I: Iterator<Item = f64> + Clone,
{
    let (n, spread) = spread(data, true)?;
    if corrected && n < 3 {
        return None;
    }
    let Spread::Sums(p, _) = spread else {
        return Some(f64::NAN);
    };
    let g = g1(&p, n);
    Some(if corrected {
        // G₁ = g₁·√(n(n − 1))/(n − 2).
        let nf = n as f64;
        g.mul(Dd::prod(nf, nf - 1.0).sqrt())
            .div_f64(nf - 2.0)
            .value()
    } else {
        g.value()
    })
}

/// The excess kurtosis; bias-corrected if `corrected`.
fn kurtosis_of<I>(data: I, corrected: bool) -> Option<f64>
where
    I: Iterator<Item = f64> + Clone,
{
    let (n, spread) = spread(data, true)?;
    if corrected && n < 4 {
        return None;
    }
    let Spread::Sums(p, _) = spread else {
        return Some(f64::NAN);
    };
    let g = g2(&p, n);
    Some(if corrected {
        // G₂ = (n − 1)/((n − 2)(n − 3))·((n + 1)·g₂ + 6).
        let nf = n as f64;
        g.mul_f64(nf + 1.0)
            .add_f64(6.0)
            .mul_f64(nf - 1.0)
            .div(Dd::prod(nf - 2.0, nf - 3.0))
            .value()
    } else {
        g.value()
    })
}

/// The sum of a slice, accumulated in double-double; 0 for an empty one.
///
/// Each addition's rounding error is recovered exactly and the errors are summed beside the
/// sum (Ogita, Rump and Oishi's `Sum2`, the Kahan–Babuška–Neumaier sum without its
/// comparisons). The result `s` of `n` terms is within
///
/// `|s − Σxᵢ| ≤ ε·|Σxᵢ| + γ²·Σ|xᵢ|`, with `ε = 2⁻⁵³` and `γ = nε/(1 − nε)`,
///
/// of the exact sum: the rounding of the exact sum to an `f64`, as long as the condition
/// number `Σ|xᵢ|/|Σxᵢ|` is below about `1/(n²ε)`, and as if computed in twice the precision
/// beyond. A plain sum is off by up to `nε·Σ|xᵢ|`. An `f32` sum is the `f64` one of the same
/// values rounded once.
///
/// A NaN among the data gives NaN, and so do infinities of both signs; an infinity gives
/// itself. A sum that overflows is that infinity, but partial sums that overflow on the way to
/// a finite sum do not spoil it.
///
/// # Examples
///
/// ```
/// use a::math::stats::sum;
///
/// assert_eq!(sum(&[1.0_f64, 2.0, 3.5]), 6.5);
/// // The small terms survive the large ones.
/// assert_eq!(sum(&[1e16_f64, 1.0, -1e16, 1.0]), 2.0);
/// assert_eq!([1e16_f64, 1.0, -1e16, 1.0].iter().sum::<f64>(), 1.0);
/// assert_eq!(sum::<f32>(&[]), 0.0);
/// // No overflow on the way.
/// assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
/// ```
pub fn sum<T: Real>(data: &[T]) -> T {
    let s = scan(values(data));
    T::from_f64(match total(values(data), &s) {
        Total::Finite(t, e) => ldexp(t.value(), e),
        Total::Special(v) => v,
    })
}

/// The arithmetic mean `Σxᵢ/n`; `None` for an empty slice.
///
/// The sum is accumulated in double-double (see [`sum`]) and divided there, so that the mean
/// is rounded once: within 0.5 ulp of the exact mean of the data, plus the sum's
/// `γ²·Σ|xᵢ|/n`, which is nothing unless the mean is `n²ε` times smaller than the data. A
/// large common offset costs nothing. The mean of data whose sum overflows is still finite.
///
/// A NaN among the data gives NaN (it is not skipped); infinities give themselves, or NaN if
/// both signs are there.
///
/// # Examples
///
/// ```
/// use a::math::stats::mean;
///
/// assert_eq!(mean(&[1.0_f64, 2.0, 4.5]), Some(2.5));
/// assert_eq!(mean::<f64>(&[]), None);
/// assert_eq!(mean(&[f64::MAX, f64::MAX]), Some(f64::MAX));
/// assert!(mean(&[1.0_f32, f32::NAN]).unwrap().is_nan());
/// ```
pub fn mean<T: Real>(data: &[T]) -> Option<T> {
    let s = scan(values(data));
    if s.n == 0 {
        return None;
    }
    Some(T::from_f64(mean_of(values(data), &s).value()))
}

/// The sample variance `Σ(xᵢ − x̄)²/(n − 1)`, the unbiased estimate; `None` for fewer than two
/// data.
///
/// Two passes: the mean in double-double, then the squares of the deviations from it, each a
/// double-double, summed in double-double. Nothing is lost to a large common offset: data
/// `10⁹ + k` have the variance of `k`, where the textbook `Σx² − (Σx)²/n` has no correct
/// digit. The result is within 0.51 ulp of the exact variance of the data (0.5 measured: it
/// was the correctly rounded one on every reference), over the whole range of the type: the
/// deviations are scaled by a power of two, so that their squares neither overflow nor
/// underflow. A subnormal result is rounded twice, and within 1 ulp.
///
/// A NaN or an infinity among the data gives NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::variance;
///
/// assert_eq!(variance(&[2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), Some(32.0 / 7.0));
/// assert_eq!(variance(&[1e9_f64 + 1.0, 1e9 + 2.0, 1e9 + 3.0]), Some(1.0));
/// assert_eq!(variance(&[1.0_f64]), None);
/// ```
pub fn variance<T: Real>(data: &[T]) -> Option<T> {
    variance_of(values(data), 1, false).map(T::from_f64)
}

/// The population variance `Σ(xᵢ − x̄)²/n`; `None` for an empty slice.
///
/// It is NumPy's `var` (`ddof = 0`), computed as [`variance`] is and to the same bound.
///
/// # Examples
///
/// ```
/// use a::math::stats::population_variance;
///
/// assert_eq!(population_variance(&[2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), Some(4.0));
/// assert_eq!(population_variance(&[3.0_f32]), Some(0.0));
/// ```
pub fn population_variance<T: Real>(data: &[T]) -> Option<T> {
    variance_of(values(data), 0, false).map(T::from_f64)
}

/// The sample standard deviation, the square root of [`variance`]; `None` for fewer than two
/// data.
///
/// The root is taken of the double-double variance, so that it is rounded once: within
/// 0.51 ulp (0.5 measured).
///
/// # Examples
///
/// ```
/// use a::math::stats::std_dev;
///
/// assert_eq!(std_dev(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]), Some(2.5_f64.sqrt()));
/// assert_eq!(std_dev::<f64>(&[]), None);
/// ```
pub fn std_dev<T: Real>(data: &[T]) -> Option<T> {
    variance_of(values(data), 1, true).map(T::from_f64)
}

/// The population standard deviation, the square root of [`population_variance`]; `None` for
/// an empty slice.
///
/// # Examples
///
/// ```
/// use a::math::stats::population_std_dev;
///
/// assert_eq!(population_std_dev(&[2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), Some(2.0));
/// ```
pub fn population_std_dev<T: Real>(data: &[T]) -> Option<T> {
    variance_of(values(data), 0, true).map(T::from_f64)
}

/// The skewness `g₁ = m₃/m₂^(3/2)` of the central moments `m_k = Σ(xᵢ − x̄)^k/n`; `None` for
/// an empty slice.
///
/// It is the biased estimate, SciPy's `skew` with its default `bias=True`. The third powers of
/// the deviations are double-doubles summed in double-double, and the ratio is computed there
/// too: the result is within 0.51 ulp (0.5 measured), plus `2⁻⁹⁸` of `Σ|xᵢ − x̄|³/(n·m₂^(3/2))`,
/// what is left of the cancellation of the cubes. That term is nothing unless the skewness
/// is `10¹³` times smaller than the sizes of the cubes allow, as for data that are symmetric
/// but for rounding.
///
/// NaN if the data are all equal (the variance is 0), and for a NaN or an infinity among them.
///
/// # Examples
///
/// ```
/// use a::math::stats::skewness;
///
/// assert_eq!(skewness(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]), Some(0.0));
/// let right = skewness(&[1.0_f64, 1.0, 1.0, 5.0]).unwrap();
/// assert!((right - 1.1547005383792515).abs() < 1e-15);
/// assert!(skewness(&[2.0_f64, 2.0]).unwrap().is_nan());
/// ```
pub fn skewness<T: Real>(data: &[T]) -> Option<T> {
    skewness_of(values(data), false).map(T::from_f64)
}

/// The bias-corrected skewness `G₁ = g₁·√(n(n − 1))/(n − 2)`, the adjusted
/// Fisher–Pearson coefficient; `None` for fewer than three data.
///
/// It is SciPy's `skew(bias=False)` and the `SKEW` of spreadsheets. Computed as [`skewness`]
/// is and to the same bound, the correction in double-double as well.
///
/// # Examples
///
/// ```
/// use a::math::stats::sample_skewness;
///
/// let g = sample_skewness(&[1.0_f64, 1.0, 1.0, 5.0]).unwrap();
/// assert!((g - 2.0).abs() < 1e-15);
/// assert_eq!(sample_skewness(&[1.0_f64, 2.0]), None);
/// ```
pub fn sample_skewness<T: Real>(data: &[T]) -> Option<T> {
    skewness_of(values(data), true).map(T::from_f64)
}

/// The excess kurtosis `g₂ = m₄/m₂² − 3`, 0 for a normal distribution; `None` for an empty
/// slice.
///
/// It is the biased estimate, SciPy's `kurtosis` with its defaults (`fisher=True`,
/// `bias=True`). The ratio and the subtraction of 3 are in double-double, so that a kurtosis
/// near 0 keeps its digits: within 0.51 ulp (0.5 measured), plus `2⁻⁹⁸` of `m₄/m₂² + 3`.
///
/// NaN if the data are all equal, and for a NaN or an infinity among them.
///
/// # Examples
///
/// ```
/// use a::math::stats::kurtosis;
///
/// assert_eq!(kurtosis(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]), Some(-1.3));
/// // Two values, each half of the time: the least there is.
/// assert_eq!(kurtosis(&[0.0_f64, 1.0, 0.0, 1.0]), Some(-2.0));
/// ```
pub fn kurtosis<T: Real>(data: &[T]) -> Option<T> {
    kurtosis_of(values(data), false).map(T::from_f64)
}

/// The bias-corrected excess kurtosis
/// `G₂ = (n − 1)/((n − 2)(n − 3))·((n + 1)·g₂ + 6)`; `None` for fewer than four data.
///
/// It is SciPy's `kurtosis(bias=False)` and the `KURT` of spreadsheets. Computed as
/// [`kurtosis`] is and to the same bound, the correction in double-double as well.
///
/// # Examples
///
/// ```
/// use a::math::stats::sample_kurtosis;
///
/// assert_eq!(sample_kurtosis(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]), Some(-1.2));
/// assert_eq!(sample_kurtosis(&[1.0_f64, 2.0, 3.0]), None);
/// ```
pub fn sample_kurtosis<T: Real>(data: &[T]) -> Option<T> {
    kurtosis_of(values(data), true).map(T::from_f64)
}

/// What the signs of the data make of a mean of positive numbers.
enum Signs {
    /// A NaN or a negative datum: NaN.
    Nan,
    /// A zero, and nothing negative: 0, unless there is an infinity as well.
    Zero,
    /// An infinity, and nothing that is not positive: the mean is decided by the caller.
    Infinite,
    /// All positive and finite.
    Positive,
}

/// The signs of the data, which are not empty.
fn signs(s: &Scan, zero_and_infinity_is_nan: bool) -> Signs {
    if s.nan || s.min < 0.0 {
        Signs::Nan
    } else if s.min == 0.0 {
        if s.max == f64::INFINITY && zero_and_infinity_is_nan {
            Signs::Nan
        } else {
            Signs::Zero
        }
    } else if s.max == f64::INFINITY {
        Signs::Infinite
    } else {
        Signs::Positive
    }
}

/// The geometric mean `(Πxᵢ)^(1/n)` of positive data; `None` for an empty slice.
///
/// It is `exp` of the mean of the logarithms, each a double-double from this crate's kernel
/// (good to `2⁻⁷²`), summed and divided in double-double, with one rounding in `exp`: within
/// 0.51 ulp (0.5 measured), and no product to overflow or underflow. The platform's `ln` and
/// `exp` are not used.
///
/// A zero among the data gives 0. A negative datum or a NaN gives NaN, and so do a zero and
/// an infinity together; an infinity otherwise gives infinity.
///
/// # Examples
///
/// ```
/// use a::math::stats::geometric_mean;
///
/// assert_eq!(geometric_mean(&[1.0_f64, 2.0, 4.0]), Some(2.0));
/// assert_eq!(geometric_mean(&[1e300_f64, 1e300, 1e300]), Some(1e300));
/// assert_eq!(geometric_mean(&[3.0_f64, 0.0]), Some(0.0));
/// assert!(geometric_mean(&[3.0_f64, -1.0]).unwrap().is_nan());
/// ```
pub fn geometric_mean<T: Real>(data: &[T]) -> Option<T> {
    let s = scan(values(data));
    if s.n == 0 {
        return None;
    }
    Some(T::from_f64(match signs(&s, true) {
        Signs::Nan => f64::NAN,
        Signs::Zero => 0.0,
        Signs::Infinite => f64::INFINITY,
        Signs::Positive => {
            let mut acc = Acc::default();
            for x in values(data) {
                let l = ln_dd(x);
                acc.add_dd(Dd { hi: l.hi, lo: l.lo });
            }
            let m = acc.total().div_f64(s.n as f64);
            exp_of_dd(KernelDd { hi: m.hi, lo: m.lo })
        }
    }))
}

/// The harmonic mean `n/Σ(1/xᵢ)` of positive data; `None` for an empty slice.
///
/// The reciprocals are double-doubles summed in double-double, and the division is there too:
/// within 0.51 ulp (0.5 measured). The data are scaled by a power of two first, so that the
/// reciprocal of a subnormal does not overflow.
///
/// A zero among the data gives 0 (the limit). A negative datum or a NaN gives NaN. An
/// infinity counts as a reciprocal of 0; data that are all infinite give infinity.
///
/// # Examples
///
/// ```
/// use a::math::stats::harmonic_mean;
///
/// assert_eq!(harmonic_mean(&[1.0_f64, 4.0, 4.0]), Some(2.0));
/// // The mean speed over two legs of the same length.
/// assert_eq!(harmonic_mean(&[40.0_f64, 60.0]), Some(48.0));
/// assert_eq!(harmonic_mean(&[2.0_f64, 0.0]), Some(0.0));
/// ```
pub fn harmonic_mean<T: Real>(data: &[T]) -> Option<T> {
    let s = scan(values(data));
    if s.n == 0 {
        return None;
    }
    Some(T::from_f64(match signs(&s, false) {
        Signs::Nan => f64::NAN,
        Signs::Zero => 0.0,
        Signs::Infinite | Signs::Positive => {
            // The least datum becomes about 1. A datum so much larger that its scaled value
            // overflows has a reciprocal below the precision of the sum, and counts as 0.
            let shift = (-exponent(s.min)).clamp(-1000, 1000);
            let scale = pow2(shift);
            let mut acc = Acc::default();
            for x in values(data) {
                let x = x * scale;
                if x.is_finite() {
                    let q = 1.0 / x;
                    let r = Dd::new(1.0).sub(Dd::prod(q, x));
                    acc.add_dd(Dd::sum(q, r.hi / x));
                }
            }
            let sum = acc.total();
            if sum.hi == 0.0 {
                f64::INFINITY
            } else {
                ldexp(Dd::new(s.n as f64).div(sum).value(), -shift)
            }
        }
    }))
}

/// What a set of weights is, beside the data they weigh.
pub(super) struct Weighted {
    /// The data, and the weights times `2^(−exp)`, as `f64`s: the greatest weight is in
    /// `[1, 2)`, so that no product of two weights overflows or underflows.
    pub x: Vec<f64>,
    pub w: Vec<f64>,
    pub exp: i32,
    /// The sum of the scaled weights.
    pub sum: Dd,
    /// Whether every datum and weight is finite.
    pub finite: bool,
}

/// The data with their weights: `None` if they are not as many, if there are none, if a weight
/// is negative or if the weights are all zero.
pub(super) fn weighted<T: Real>(data: &[T], weights: &[T]) -> Option<Weighted> {
    if data.len() != weights.len() || data.is_empty() {
        return None;
    }
    let x: Vec<f64> = values(data).collect();
    let mut w: Vec<f64> = values(weights).collect();
    if w.iter().any(|w| *w < 0.0) {
        return None;
    }
    let finite = x.iter().chain(&w).all(|v| v.is_finite());
    let greatest = w.iter().copied().fold(0.0, f64::max);
    let exp = if finite && greatest > 0.0 {
        exponent(greatest).clamp(-1000, 1000)
    } else {
        0
    };
    let down = pow2(-exp);
    for v in &mut w {
        *v *= down;
    }
    let mut acc = Acc::default();
    for v in &w {
        acc.add(*v);
    }
    let sum = acc.total();
    if finite && sum.hi <= 0.0 {
        return None;
    }
    Some(Weighted {
        x,
        w,
        exp,
        sum,
        finite,
    })
}

/// `Σwᵢxᵢ` of finite data and the scaled weights, in double-double.
fn weighted_sum(d: &Weighted) -> Dd {
    let mut acc = Acc::default();
    for (x, w) in d.x.iter().zip(&d.w) {
        acc.add_dd(Dd::prod(*x, *w));
    }
    acc.total()
}

/// The weighted mean `Σwᵢxᵢ/Σwᵢ`; `None` if the data and the weights are not as many, if
/// there are none, if a weight is negative or if the weights are all zero.
///
/// The products are exact double-doubles and both sums and the division are in
/// double-double: within 0.51 ulp (0.5 measured). The weights are scaled by a power of two
/// first, so that their size does not matter. It is NumPy's `average(x, weights=w)`.
///
/// A NaN among the data or the weights gives NaN, and so does an infinity among the weights;
/// an infinity among the data gives what the plain sum gives.
///
/// # Examples
///
/// ```
/// use a::math::stats::weighted_mean;
///
/// assert_eq!(weighted_mean(&[1.0_f64, 2.0, 4.0], &[2.0, 1.0, 1.0]), Some(2.0));
/// assert_eq!(weighted_mean(&[1.0_f64, 2.0], &[1.0]), None);
/// assert_eq!(weighted_mean(&[1.0_f64, 2.0], &[0.0, 0.0]), None);
/// assert_eq!(weighted_mean(&[1.0_f64, 2.0], &[1.0, -1.0]), None);
/// ```
pub fn weighted_mean<T: Real>(data: &[T], weights: &[T]) -> Option<T> {
    let d = weighted(data, weights)?;
    Some(T::from_f64(if d.finite {
        weighted_sum(&d).div(d.sum).value()
    } else {
        let wx: f64 = d.x.iter().zip(&d.w).map(|(x, w)| x * w).sum();
        let w: f64 = d.w.iter().sum();
        wx / w
    }))
}

/// What weights are, which decides the divisor of a weighted sample variance.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Weights, variance, weighted_sample_variance};
///
/// // A weight of 3 is the datum three times.
/// let v = weighted_sample_variance(&[1.0_f64, 2.0], &[3.0, 1.0], Weights::Frequency);
/// assert_eq!(v, variance(&[1.0_f64, 1.0, 1.0, 2.0]));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Weights {
    /// How many times each datum was seen: the divisor is `Σwᵢ − 1`. NumPy's `fweights`.
    Frequency,
    /// How much each datum is trusted, on any scale (inverse variances): the divisor is
    /// `Σwᵢ − Σwᵢ²/Σwᵢ`, which makes the estimate unbiased and does not change if every
    /// weight is multiplied by the same number. NumPy's `aweights`.
    Reliability,
}

/// The weighted sum of squared deviations from the weighted mean, as a double-double times
/// `2^(2·shift)`; `Err` with the value of the variance where that is decided already.
fn weighted_squares(d: &Weighted) -> Result<(Dd, i32), f64> {
    if !d.finite {
        return Err(f64::NAN);
    }
    let sum = weighted_sum(d);
    if !sum.hi.is_finite() {
        return Err(f64::NAN);
    }
    // The spread of the data that count.
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (x, w) in d.x.iter().zip(&d.w) {
        if *w > 0.0 {
            min = min.min(*x);
            max = max.max(*x);
        }
    }
    let Some(c) = Centre::new(sum, 0, d.sum, min, max) else {
        return Err(0.0);
    };
    let mut acc = Acc::default();
    for (x, w) in d.x.iter().zip(&d.w) {
        if *w > 0.0 {
            acc.add_dd(c.z(*x).sqr().mul_f64(*w));
        }
    }
    Ok((acc.total(), c.shift))
}

/// The weighted population variance `Σwᵢ(xᵢ − μ)²/Σwᵢ` about the weighted mean `μ`; `None`
/// where [`weighted_mean`] is.
///
/// It is NumPy's `cov(x, aweights=w, ddof=0)`, computed as [`variance`] is, within 0.51 ulp
/// (0.5 measured). A NaN or an infinity among the data or
/// the weights gives NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::{population_variance, weighted_variance};
///
/// let v = weighted_variance(&[1.0_f64, 2.0, 4.0], &[2.0, 1.0, 1.0]);
/// assert_eq!(v, population_variance(&[1.0_f64, 1.0, 2.0, 4.0]));
/// ```
pub fn weighted_variance<T: Real>(data: &[T], weights: &[T]) -> Option<T> {
    let d = weighted(data, weights)?;
    Some(T::from_f64(match weighted_squares(&d) {
        Ok((s, shift)) => ldexp(s.div(d.sum).value(), 2 * shift),
        Err(v) => v,
    }))
}

/// The weighted sample variance `Σwᵢ(xᵢ − μ)²/d`, with the divisor `d` of the kind of weights:
/// `Σwᵢ − 1` for [`Weights::Frequency`], `Σwᵢ − Σwᵢ²/Σwᵢ` for [`Weights::Reliability`].
///
/// `None` where [`weighted_mean`] is, and where the divisor is not positive: frequencies that
/// add up to 1 or less, or a single weight that is not zero. The divisor of the reliability
/// weights is computed as `2·Σ_{i<j} wᵢwⱼ/Σwᵢ`, a sum of positive terms, and not by the
/// subtraction. It is NumPy's `cov(x, fweights=w)` or `cov(x, aweights=w)`; within 0.51 ulp
/// (0.5 measured).
///
/// # Examples
///
/// ```
/// use a::math::stats::{Weights, variance, weighted_sample_variance};
///
/// let x = [1.0_f64, 2.0, 4.0];
/// // Equal weights of any size are no weights.
/// let v = weighted_sample_variance(&x, &[0.5, 0.5, 0.5], Weights::Reliability);
/// assert_eq!(v, variance(&x));
/// assert_eq!(weighted_sample_variance(&x, &[1.0, 0.0, 0.0], Weights::Reliability), None);
/// assert_eq!(weighted_sample_variance(&x, &[0.5, 0.5, 0.0], Weights::Frequency), None);
/// ```
pub fn weighted_sample_variance<T: Real>(data: &[T], weights: &[T], kind: Weights) -> Option<T> {
    let d = weighted(data, weights)?;
    if !d.finite {
        return Some(T::NAN);
    }
    // The divisor, times `2^(−exp)` as the weights are.
    let divisor = match kind {
        Weights::Frequency => d.sum.add_f64(-pow2(-d.exp)),
        Weights::Reliability => {
            // Σ_{i<j} wᵢwⱼ, each weight times the sum of those before it.
            let (mut before, mut cross) = (Acc::default(), Acc::default());
            for w in &d.w {
                cross.add_dd(before.total().mul_f64(*w));
                before.add(*w);
            }
            cross.total().mul_f64(2.0).div(d.sum)
        }
    };
    if divisor.hi.is_nan() || divisor.hi <= 0.0 {
        return None;
    }
    Some(T::from_f64(match weighted_squares(&d) {
        Ok((s, shift)) => ldexp(s.div(divisor).value(), 2 * shift),
        Err(v) => v,
    }))
}
