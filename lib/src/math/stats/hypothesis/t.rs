//! The t tests: of the mean of one sample, of the means of two (Student's with a pooled
//! variance, Welch's without), and of paired samples.

use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::stats::kernel::prod;

use super::Alternative;
use super::sums::{Moments, diff, max_abs, moments, scale_for, t_p_value, values};

/// The result of a t test.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, t_test};
///
/// let r = t_test(&[5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7], 5.0, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 3.2319936776748377).abs() < 1e-14);
/// assert!((r.p_value - 0.017865665064734675).abs() < 1e-16);
/// assert_eq!(r.df, 6.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTest<T> {
    /// The t statistic.
    pub statistic: T,
    /// The probability, under the null hypothesis, of a statistic at least as extreme in the
    /// direction of the alternative.
    pub p_value: T,
    /// The degrees of freedom of the t distribution the p-value is of (not an integer for
    /// Welch's test).
    pub df: T,
}

impl<T: Real> TTest<T> {
    #[inline]
    fn of(statistic: f64, p_value: f64, df: f64) -> Self {
        TTest {
            statistic: T::from_f64(statistic),
            p_value: T::from_f64(p_value),
            df: T::from_f64(df),
        }
    }

    /// The result for data with a NaN or an infinity.
    #[inline]
    fn nan(df: f64) -> Self {
        Self::of(f64::NAN, f64::NAN, df)
    }
}

/// The test of data given as scaled double-doubles against the scaled mean `mu`.
fn one<T: Real>(
    data: impl Iterator<Item = Dd> + Clone,
    n: usize,
    mu: f64,
    alternative: Alternative,
) -> Option<TTest<T>> {
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    match moments(data) {
        Moments::Flat(_) => None,
        Moments::Nan => Some(TTest::nan(nf - 1.0)),
        Moments::Spread { .. } if mu.is_nan() => Some(TTest::nan(nf - 1.0)),
        Moments::Spread { pivot, offset, ss } => {
            // x̄ − μ, the part of the pivot first: it may all but cancel.
            let num = pivot.add_f64(-mu).add(offset);
            // t = (x̄ − μ)·√(n(n − 1)/Σ(x − x̄)²), and t²/(n − 1) for the tails.
            let t = num.mul(prod(nf, nf - 1.0).div(ss).sqrt());
            let r = num.mul(num).mul_f64(nf).div(ss);
            Some(TTest::of(
                t.value(),
                t_p_value(num, r, nf - 1.0, alternative),
                nf - 1.0,
            ))
        }
    }
}

/// The one-sample t test of the null hypothesis that the mean of the population of `data` is
/// `mu`: `t = (x̄ − μ)/(s/√n)` with `n − 1` degrees of freedom, `s` the sample standard
/// deviation. `None` for fewer than two data, and for data that are all equal (no variance,
/// no statistic).
///
/// SciPy's `ttest_1samp(data, mu, alternative=…)`. The mean and the sum of squares are
/// accumulated in double-double on the exact values of the data, so that the statistic is
/// rounded once (within 0.51 ulp, whatever the offset of the data from their spread), and
/// the p-value is the tail of Student's distribution at the unrounded statistic:
/// within 4 ulps, down to the least subnormal.
///
/// A NaN among the data, or a `mu` that is NaN, gives a NaN statistic and p-value; so does an
/// infinity among the data.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, t_test};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let r = t_test(&x, 5.0, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 3.2319936776748377).abs() < 1e-14);
/// assert!((r.p_value - 0.017865665064734675).abs() < 1e-16);
/// assert_eq!(r.df, 6.0);
/// // The mean is above 5: half the two-sided p-value.
/// let g = t_test(&x, 5.0, Alternative::Greater).unwrap();
/// assert!((g.p_value - 0.008932832532367338).abs() < 1e-16);
/// assert_eq!(t_test(&[1.0_f64], 0.0, Alternative::TwoSided), None);
/// assert_eq!(t_test(&[2.0_f64, 2.0, 2.0], 0.0, Alternative::TwoSided), None);
/// ```
pub fn t_test<T: Real>(data: &[T], mu: T, alternative: Alternative) -> Option<TTest<T>> {
    let s = scale_for(max_abs(values(data)));
    one(
        values(data).map(|x| Dd::new(x * s)),
        data.len(),
        mu.to_f64() * s,
        alternative,
    )
}

/// The paired t test of the null hypothesis that the mean of the differences `x[i] − y[i]` is
/// zero: the one-sample test of the differences, with `n − 1` degrees of freedom. `None` if
/// the samples are not of the same length, for fewer than two pairs, and where all the
/// differences are equal.
///
/// SciPy's `ttest_rel(x, y, alternative=…)`. The differences are exact (double-doubles), and
/// the bounds are those of [`t_test`]. NaN for a NaN or an infinity among the data.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, paired_t_test};
///
/// let before = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let after = [5.0_f64, 4.7, 5.9, 5.5, 6.2, 5.1, 5.9];
/// let r = paired_t_test(&before, &after, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 0.15681251204679292).abs() < 1e-13);
/// assert!((r.p_value - 0.8805362023620869).abs() < 1e-14);
/// assert_eq!(r.df, 6.0);
/// assert_eq!(paired_t_test(&before, &after[1..], Alternative::TwoSided), None);
/// ```
pub fn paired_t_test<T: Real>(x: &[T], y: &[T], alternative: Alternative) -> Option<TTest<T>> {
    if x.len() != y.len() {
        return None;
    }
    let s = scale_for(max_abs(values(x)).max(max_abs(values(y))));
    let pairs = values(x).zip(values(y)).map(|(a, b)| diff(a * s, b * s));
    one(pairs, x.len(), 0.0, alternative)
}

/// The difference of the means of two samples and the sum of squared deviations of each, all
/// scaled by one power of two; `None` for a NaN or an infinity in either.
fn two<T: Real>(x: &[T], y: &[T]) -> Option<(Dd, Dd, Dd)> {
    let s = scale_for(max_abs(values(x)).max(max_abs(values(y))));
    // A mean as its pivot and the offset from it.
    let part = |d: &[T]| match moments(values(d).map(|v| Dd::new(v * s))) {
        Moments::Nan => None,
        Moments::Flat(value) => Some((value, Dd::new(0.0), Dd::new(0.0))),
        Moments::Spread { pivot, offset, ss } => Some((pivot, offset, ss)),
    };
    let ((p1, o1, s1), (p2, o2, s2)) = (part(x)?, part(y)?);
    Some((p1.sub(p2).add(o1.sub(o2)), s1, s2))
}

/// Student's two-sample t test of the null hypothesis that two populations of the same
/// variance have the same mean: `t = (x̄ − ȳ)/(s_p·√(1/n₁ + 1/n₂))` with the pooled variance
/// `s_p² = (Σ(x − x̄)² + Σ(y − ȳ)²)/(n₁ + n₂ − 2)` and `n₁ + n₂ − 2` degrees of freedom. `None`
/// if a sample is empty, for fewer than three data in all, and where the pooled variance is
/// zero.
///
/// SciPy's `ttest_ind(x, y, equal_var=True, alternative=…)`; [`Alternative::Greater`] is that
/// the mean of `x` is the greater. The bounds are those of [`t_test`]. NaN for a NaN or an
/// infinity among the data.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, t_test_two_sample};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let y = [4.8_f64, 5.2, 4.7, 5.0, 5.1, 4.6, 5.4, 4.9];
/// let r = t_test_two_sample(&x, &y, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 3.029822297500533).abs() < 1e-14);
/// assert!((r.p_value - 0.0096681151506454).abs() < 1e-16);
/// assert_eq!(r.df, 13.0);
/// ```
pub fn t_test_two_sample<T: Real>(x: &[T], y: &[T], alternative: Alternative) -> Option<TTest<T>> {
    let (n1, n2) = (x.len() as f64, y.len() as f64);
    if x.is_empty() || y.is_empty() || x.len() + y.len() < 3 {
        return None;
    }
    let df = n1 + n2 - 2.0;
    let Some((num, s1, s2)) = two(x, y) else {
        return Some(TTest::nan(df));
    };
    let ss = s1.add(s2);
    if ss.hi == 0.0 {
        return None;
    }
    // t² = (x̄ − ȳ)²·df·n₁n₂/((n₁ + n₂)·ss).
    let w = prod(n1, n2).div(ss.mul_f64(n1 + n2));
    let t = num.mul(w.mul_f64(df).sqrt());
    let r = num.mul(num).mul(w);
    Some(TTest::of(t.value(), t_p_value(num, r, df, alternative), df))
}

/// Welch's two-sample t test of the null hypothesis that two populations have the same mean,
/// whatever their variances: `t = (x̄ − ȳ)/√(s₁²/n₁ + s₂²/n₂)`, with the degrees of freedom of
/// Welch and Satterthwaite,
/// `(s₁²/n₁ + s₂²/n₂)²/((s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1))`. `None` for a sample of fewer
/// than two data, and where both samples have no variance.
///
/// SciPy's `ttest_ind(x, y, equal_var=False, alternative=…)`. The statistic and the degrees of
/// freedom are within 0.51 ulp, and the p-value is the tail of Student's distribution of the
/// returned (rounded) degrees of freedom at the unrounded statistic, within 4 ulps. NaN for a
/// NaN or an infinity among the data.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, welch_t_test};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let y = [4.8_f64, 5.2, 4.7, 5.0, 5.1, 4.6, 5.4, 4.9];
/// let r = welch_t_test(&x, &y, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 2.9483864658859167).abs() < 1e-14);
/// assert!((r.p_value - 0.014153619140902667).abs() < 1e-15);
/// assert!((r.df - 10.293165927615332).abs() < 1e-13);
/// ```
pub fn welch_t_test<T: Real>(x: &[T], y: &[T], alternative: Alternative) -> Option<TTest<T>> {
    let (n1, n2) = (x.len() as f64, y.len() as f64);
    if x.len() < 2 || y.len() < 2 {
        return None;
    }
    let Some((num, s1, s2)) = two(x, y) else {
        return Some(TTest::nan(f64::NAN));
    };
    // The squared standard errors of the two means.
    let a = s1.div(prod(n1, n1 - 1.0));
    let b = s2.div(prod(n2, n2 - 1.0));
    let se2 = a.add(b);
    if se2.hi == 0.0 {
        return None;
    }
    let t = num.div(se2.sqrt());
    let df = se2
        .mul(se2)
        .div(
            a.mul(a)
                .div(Dd::new(n1 - 1.0))
                .add(b.mul(b).div(Dd::new(n2 - 1.0))),
        )
        .value();
    let r = num.mul(num).div(se2.mul_f64(df));
    Some(TTest::of(t.value(), t_p_value(num, r, df, alternative), df))
}
