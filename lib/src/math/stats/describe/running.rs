//! The moments of a stream, one datum at a time, and of two streams merged.

use super::eft::Dd;
use crate::math::special::Real;

/// The count, mean, variance, skewness, kurtosis and extremes of a stream of data, kept up to
/// date one datum at a time in constant memory; two of them [`merge`](Running::merge) into the
/// one of both streams, for data in chunks or on several threads.
///
/// The first four central moments are updated by the one-pass formulas of Welford (1962) and
/// Terriberry (2007), and merged by those of Chan, Golub and LeVeque (1979) as Pébay (2008)
/// extended them. What makes the classical recurrences lose digits is the rounding of the
/// running mean, which enters every deviation: data with a mean `10⁹` times their spread lose
/// 9 digits of the variance. Here the mean is kept in double-double, and so are the deviations
/// from it and the sums of their squares, cubes and fourth powers, so that an offset costs
/// nothing and a long stream no more than a short one. On the reference samples, of up to
/// 120 data with means up to `10¹⁵` times the spread, and on samples of `10⁴` to `10⁵` data,
/// every statistic is that of the slice functions, rounded once (within 0.51 ulp; for the
/// skewness and the kurtosis `2⁻⁹⁸` of their condition besides, as there), fed one at a time
/// or cut in three streams and merged.
///
/// The slice functions ([`mean`](super::mean), [`variance`](super::variance),
/// [`skewness`](super::skewness), …) take two passes and are rounded once for any length; use
/// them when the data are in memory. Unlike them, this does not rescale: data whose
/// deviations' fourth powers overflow or underflow an `f64` (beyond about `10^±77`) lose the
/// kurtosis, and the variance beyond `10^±154`.
///
/// A NaN among the data makes every statistic NaN, and an infinity makes the mean that
/// infinity (NaN if both signs are there) and the others NaN; the extremes are those of the
/// data, NaN if one of them is NaN. Statistics of too few data are `None`, as those of the
/// slices are.
///
/// # Examples
///
/// ```
/// use a::math::stats::Running;
///
/// let mut r = Running::new();
/// for x in [2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
///     r.push(x);
/// }
/// assert_eq!(r.count(), 8);
/// assert_eq!(r.mean(), Some(5.0));
/// assert_eq!(r.population_variance(), Some(4.0));
/// assert_eq!((r.min(), r.max()), (Some(2.0), Some(9.0)));
///
/// // Two halves, merged.
/// let mut a: Running<f64> = [2.0, 4.0, 4.0, 4.0].into_iter().collect();
/// let b: Running<f64> = [5.0, 5.0, 7.0, 9.0].into_iter().collect();
/// a.merge(&b);
/// assert_eq!(a.population_variance(), Some(4.0));
/// assert!((a.skewness().unwrap() - r.skewness().unwrap()).abs() < 1e-15);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Running<T> {
    /// How many data.
    n: u64,
    /// The mean of the data, while they are all finite.
    mean: Dd,
    /// `Σ(x − mean)²`, `Σ(x − mean)³` and `Σ(x − mean)⁴`.
    m2: Dd,
    m3: Dd,
    m4: Dd,
    /// The extremes of the data that are not NaN.
    min: T,
    max: T,
    /// Whether a datum was NaN.
    nan: bool,
    /// The sum of the infinite and NaN data, if there are any.
    special: Option<f64>,
}

impl<T: Real> Default for Running<T> {
    fn default() -> Self {
        Running::new()
    }
}

impl<T: Real> Running<T> {
    /// The statistics of no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r = Running::<f64>::new();
    /// assert!(r.is_empty());
    /// assert_eq!(r.mean(), None);
    /// ```
    pub fn new() -> Self {
        Running {
            n: 0,
            mean: Dd::ZERO,
            m2: Dd::ZERO,
            m3: Dd::ZERO,
            m4: Dd::ZERO,
            min: T::INFINITY,
            max: -T::INFINITY,
            nan: false,
            special: None,
        }
    }

    /// Takes one more datum.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let mut r = Running::new();
    /// r.push(1.5_f32);
    /// r.push(2.5);
    /// assert_eq!((r.count(), r.mean()), (2, Some(2.0)));
    /// ```
    pub fn push(&mut self, x: T) {
        let n1 = self.n as f64;
        self.n += 1;
        if x.is_nan() {
            self.nan = true;
        } else {
            if x < self.min {
                self.min = x;
            }
            if x > self.max {
                self.max = x;
            }
        }
        let v = x.to_f64();
        if !v.is_finite() {
            self.special = Some(self.special.map_or(v, |s| s + v));
        }
        if self.special.is_some() {
            return;
        }
        let n = n1 + 1.0;
        // The deviation from the mean so far, and its share of the new mean.
        let d = Dd::sum(v, -self.mean.hi);
        let delta = Dd::sum(d.hi, d.lo - self.mean.lo);
        let delta_n = delta.div_f64(n);
        self.mean = self.mean.add(delta_n);
        let term = delta.mul(delta_n).mul_f64(n1);
        let dn2 = delta_n.sqr();
        // n² − 3n + 3, whose two parts are exact for any count that can be reached.
        let poly = Dd::prod(n, n).add_f64(3.0 - 3.0 * n);
        self.m4 = self
            .m4
            .add(term.mul(dn2).mul(poly))
            .add(dn2.mul(self.m2).mul_f64(6.0))
            .sub(delta_n.mul(self.m3).mul_f64(4.0));
        self.m3 = self
            .m3
            .add(term.mul(delta_n).mul_f64(n - 2.0))
            .sub(delta_n.mul(self.m2).mul_f64(3.0));
        self.m2 = self.m2.add(term);
    }

    /// Takes the data of `other` as well: the result is that of one stream with the data of
    /// both, up to rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let mut a: Running<f64> = [1.0, 2.0].into_iter().collect();
    /// let b: Running<f64> = [3.0, 4.0, 5.0].into_iter().collect();
    /// a.merge(&b);
    /// assert_eq!((a.count(), a.mean(), a.variance()), (5, Some(3.0), Some(2.5)));
    /// ```
    pub fn merge(&mut self, other: &Running<T>) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *other;
            return;
        }
        let (na, nb) = (self.n as f64, other.n as f64);
        self.n += other.n;
        self.nan |= other.nan;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.special = match (self.special, other.special) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
        if self.special.is_some() {
            return;
        }
        let n = na + nb;
        let delta = other.mean.sub(self.mean);
        let (a2, b2) = (self.m2, other.m2);
        let (a3, b3) = (self.m3, other.m3);
        let d_n = delta.div_f64(n);
        let d_n2 = d_n.sqr();
        // nₐ·n_b·δ, and the two polynomials in the counts.
        let shared = delta.mul_f64(na).mul_f64(nb);
        let square = Dd::prod(na, na).sub(Dd::prod(na, nb)).add(Dd::prod(nb, nb));
        self.m4 = self
            .m4
            .add(other.m4)
            .add(shared.mul(d_n).mul(d_n2).mul(square))
            .add(
                b2.mul(Dd::prod(na, na))
                    .add(a2.mul(Dd::prod(nb, nb)))
                    .mul(d_n2)
                    .mul_f64(6.0),
            )
            .add(b3.mul_f64(na).sub(a3.mul_f64(nb)).mul(d_n).mul_f64(4.0));
        self.m3 = self
            .m3
            .add(b3)
            .add(shared.mul(d_n2).mul_f64(na - nb))
            .add(b2.mul_f64(na).sub(a2.mul_f64(nb)).mul(d_n).mul_f64(3.0));
        self.m2 = self
            .m2
            .add(other.m2)
            .add(delta.sqr().mul_f64(na).mul_f64(nb).div_f64(n));
        self.mean = self.mean.add(delta.mul_f64(nb).div_f64(n));
    }

    /// How many data it has taken.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 2.0, 3.0].into_iter().collect();
    /// assert_eq!(r.count(), 3);
    /// ```
    #[inline]
    pub fn count(&self) -> u64 {
        self.n
    }

    /// Whether it has taken no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let mut r = Running::new();
    /// assert!(r.is_empty());
    /// r.push(1.0_f64);
    /// assert!(!r.is_empty());
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The value of a statistic that needs `least` data: `None` below that, NaN where a datum
    /// was infinite or NaN.
    fn moment(&self, least: u64, f: impl FnOnce(f64, f64) -> f64) -> Option<T> {
        if self.n < least {
            return None;
        }
        Some(T::from_f64(if self.special.is_some() {
            f64::NAN
        } else {
            f(self.n as f64, self.m2.value())
        }))
    }

    /// The mean; `None` of no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 4.5].into_iter().collect();
    /// assert_eq!(r.mean(), Some(1e9 + 2.5));
    /// ```
    pub fn mean(&self) -> Option<T> {
        if self.n == 0 {
            return None;
        }
        Some(T::from_f64(match self.special {
            Some(v) => v,
            None => self.mean.value(),
        }))
    }

    /// The sum of the data, as the mean times their number; 0 of no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 2.0, 3.5].into_iter().collect();
    /// assert_eq!(r.sum(), 6.5);
    /// ```
    pub fn sum(&self) -> T {
        T::from_f64(match self.special {
            Some(v) => v,
            None => self.mean.mul_f64(self.n as f64).value(),
        })
    }

    /// The sample variance, with the divisor `n − 1`; `None` of fewer than two data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0].into_iter().collect();
    /// assert_eq!(r.variance(), Some(1.0));
    /// ```
    pub fn variance(&self) -> Option<T> {
        self.moment(2, |n, _| self.m2.div_f64(n - 1.0).value())
    }

    /// The population variance, with the divisor `n`; `None` of no data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 3.0].into_iter().collect();
    /// assert_eq!(r.population_variance(), Some(1.0));
    /// ```
    pub fn population_variance(&self) -> Option<T> {
        self.moment(1, |n, _| self.m2.div_f64(n).value())
    }

    /// The sample standard deviation, the root of [`variance`](Running::variance).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().collect();
    /// assert_eq!(r.std_dev(), Some(2.5_f64.sqrt()));
    /// ```
    pub fn std_dev(&self) -> Option<T> {
        self.moment(2, |n, _| self.m2.div_f64(n - 1.0).sqrt().value())
    }

    /// The population standard deviation, the root of
    /// [`population_variance`](Running::population_variance).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 3.0].into_iter().collect();
    /// assert_eq!(r.population_std_dev(), Some(1.0));
    /// ```
    pub fn population_std_dev(&self) -> Option<T> {
        self.moment(1, |n, _| self.m2.div_f64(n).sqrt().value())
    }

    /// `g₁ = √n·M₃/M₂^(3/2)` of the sums of powers of the deviations.
    fn g1(&self, n: f64) -> Dd {
        self.m3
            .mul(Dd::sum(n, 0.0).sqrt())
            .div(self.m2.mul(self.m2.sqrt()))
    }

    /// `g₂ = n·M₄/M₂² − 3`.
    fn g2(&self, n: f64) -> Dd {
        self.m4.mul_f64(n).div(self.m2.sqr()).add_f64(-3.0)
    }

    /// The skewness `g₁ = m₃/m₂^(3/2)`, the biased estimate; `None` of no data, NaN of data
    /// that are all equal.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().collect();
    /// assert_eq!(r.skewness(), Some(0.0));
    /// ```
    pub fn skewness(&self) -> Option<T> {
        self.moment(1, |n, _| self.g1(n).value())
    }

    /// The bias-corrected skewness `G₁ = g₁·√(n(n − 1))/(n − 2)`; `None` of fewer than three
    /// data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 1.0, 1.0, 5.0].into_iter().collect();
    /// assert!((r.sample_skewness().unwrap() - 2.0).abs() < 1e-15);
    /// ```
    pub fn sample_skewness(&self) -> Option<T> {
        self.moment(3, |n, _| {
            self.g1(n)
                .mul(Dd::prod(n, n - 1.0).sqrt())
                .div_f64(n - 2.0)
                .value()
        })
    }

    /// The excess kurtosis `g₂ = m₄/m₂² − 3`, the biased estimate; `None` of no data, NaN of
    /// data that are all equal.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [0.0, 1.0, 0.0, 1.0].into_iter().collect();
    /// assert_eq!(r.kurtosis(), Some(-2.0));
    /// ```
    pub fn kurtosis(&self) -> Option<T> {
        self.moment(1, |n, _| self.g2(n).value())
    }

    /// The bias-corrected excess kurtosis
    /// `G₂ = (n − 1)/((n − 2)(n − 3))·((n + 1)·g₂ + 6)`; `None` of fewer than four data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().collect();
    /// assert!((r.sample_kurtosis().unwrap() + 1.2).abs() < 1e-14);
    /// ```
    pub fn sample_kurtosis(&self) -> Option<T> {
        self.moment(4, |n, _| {
            self.g2(n)
                .mul_f64(n + 1.0)
                .add_f64(6.0)
                .mul_f64(n - 1.0)
                .div(Dd::prod(n - 2.0, n - 3.0))
                .value()
        })
    }

    /// The least of the data; `None` of no data, NaN if one of them was NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [3.0, -1.0, 2.0].into_iter().collect();
    /// assert_eq!(r.min(), Some(-1.0));
    /// ```
    pub fn min(&self) -> Option<T> {
        self.extreme(self.min)
    }

    /// The greatest of the data; `None` of no data, NaN if one of them was NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Running;
    ///
    /// let r: Running<f64> = [3.0, -1.0, 2.0].into_iter().collect();
    /// assert_eq!(r.max(), Some(3.0));
    /// ```
    pub fn max(&self) -> Option<T> {
        self.extreme(self.max)
    }

    fn extreme(&self, e: T) -> Option<T> {
        if self.n == 0 {
            None
        } else if self.nan {
            Some(T::NAN)
        } else {
            Some(e)
        }
    }
}

impl<T: Real> Extend<T> for Running<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for x in iter {
            self.push(x);
        }
    }
}

impl<'a, T: Real> Extend<&'a T> for Running<T> {
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        for x in iter {
            self.push(*x);
        }
    }
}

impl<T: Real> FromIterator<T> for Running<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut r = Running::new();
        r.extend(iter);
        r
    }
}

impl<'a, T: Real> FromIterator<&'a T> for Running<T> {
    fn from_iter<I: IntoIterator<Item = &'a T>>(iter: I) -> Self {
        let mut r = Running::new();
        r.extend(iter);
        r
    }
}
