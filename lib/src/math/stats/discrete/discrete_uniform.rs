//! The discrete uniform distribution.

use core::marker::PhantomData;

use super::least;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::stats::kernel_c::{ln_of, wide};
use crate::math::stats::{Discrete, Moments};

/// The uniform distribution on the integers `a, a + 1, …, b`, each with the probability
/// `1/(b − a + 1)`.
///
/// The ends are integers, so the float type `T` of the probabilities is named with the type (or
/// comes from the use of a result): `DiscreteUniform::<f64>::new(1, 6)`. Any `a ≤ b` of an `i64`
/// is taken: the counts are exact integers up to `2⁶⁴`, and every quotient is rounded once.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Discrete, DiscreteUniform, Moments};
///
/// let die = DiscreteUniform::<f64>::new(1, 6).unwrap();
/// assert_eq!((die.pmf(3), die.pmf(7)), (1.0 / 6.0, 0.0));
/// assert_eq!((die.cdf(3), die.sf(3)), (0.5, 0.5));
/// assert_eq!((die.quantile(0.5), die.quantile(0.51)), (Some(3), Some(4)));
/// assert_eq!((die.mean(), die.variance()), (3.5, 35.0 / 12.0));
/// assert!(DiscreteUniform::<f64>::new(2, 1).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscreteUniform<T> {
    a: i64,
    b: i64,
    float: PhantomData<T>,
}

impl<T: Real> DiscreteUniform<T> {
    /// The distribution on `a..=b`, or `None` unless `a ≤ b`.
    ///
    /// ```
    /// use a::math::stats::DiscreteUniform;
    ///
    /// assert!(DiscreteUniform::<f32>::new(-3, -3).is_some());
    /// assert!(DiscreteUniform::<f32>::new(0, -1).is_none());
    /// ```
    pub fn new(a: i64, b: i64) -> Option<Self> {
        (a <= b).then_some(Self {
            a,
            b,
            float: PhantomData,
        })
    }

    /// The least value `a`.
    ///
    /// ```
    /// use a::math::stats::DiscreteUniform;
    ///
    /// assert_eq!(DiscreteUniform::<f64>::new(1, 6).unwrap().a(), 1);
    /// ```
    pub fn a(&self) -> i64 {
        self.a
    }

    /// The greatest value `b`.
    ///
    /// ```
    /// use a::math::stats::DiscreteUniform;
    ///
    /// assert_eq!(DiscreteUniform::<f64>::new(1, 6).unwrap().b(), 6);
    /// ```
    pub fn b(&self) -> i64 {
        self.b
    }

    /// The number of values, `b − a + 1`, up to `2⁶⁴`.
    #[inline]
    fn size(&self) -> u128 {
        (self.b as i128 - self.a as i128 + 1) as u128
    }

    /// `ln n` of the number of values.
    #[inline]
    fn ln_size(&self) -> f64 {
        let n = self.size();
        if n == 1 { 0.0 } else { ln_of(wide(n)).value() }
    }

    /// `m/n` of integers up to `2⁶⁴`, rounded once.
    #[inline]
    fn part(m: u128, n: u128) -> f64 {
        if m < (1 << 53) && n < (1 << 53) {
            m as f64 / n as f64
        } else {
            wide(m).div(wide(n)).value()
        }
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        if k < self.a {
            0.0
        } else if k >= self.b {
            1.0
        } else {
            Self::part((k as i128 - self.a as i128 + 1) as u128, self.size())
        }
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        if k < self.a {
            1.0
        } else if k >= self.b {
            0.0
        } else {
            Self::part((self.b as i128 - k as i128) as u128, self.size())
        }
    }

    /// `a + offset`, kept within `a..=b`.
    #[inline]
    fn at(&self, offset: f64) -> i64 {
        let span = (self.size() - 1) as f64;
        // (A NaN becomes 0.)
        let o = offset.clamp(0.0, span) as u128;
        (self.a as i128 + o.min(self.size() - 1) as i128) as i64
    }
}

impl<T: Real> Discrete<T> for DiscreteUniform<T> {
    fn pmf(&self, k: i64) -> T {
        T::from_f64(if k < self.a || k > self.b {
            0.0
        } else {
            Self::part(1, self.size())
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        if k < self.a || k > self.b {
            T::from_f64(f64::NEG_INFINITY)
        } else {
            T::from_f64(-self.ln_size())
        }
    }

    /// `(k − a + 1)/(b − a + 1)`.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// `(b − k)/(b − a + 1)`.
    fn sf(&self, k: i64) -> T {
        T::from_f64(self.sf_f64(k))
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        if p == 0.0 || p == 1.0 {
            // The ends of the support.
            return Some(if p == 0.0 { self.a } else { self.b });
        }
        let reached = |k: i64| T::from_f64(self.cdf_f64(k)).to_f64() >= p;
        least(
            self.a,
            self.b,
            self.at((p * self.size() as f64).ceil() - 1.0),
            reached,
        )
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        if q == 0.0 || q == 1.0 {
            return Some(if q == 1.0 { self.a } else { self.b });
        }
        let reached = |k: i64| T::from_f64(self.sf_f64(k)).to_f64() <= q;
        let n = self.size() as f64;
        least(self.a, self.b, self.at(n - 1.0 - (q * n).floor()), reached)
    }
}

impl<T: Real> Moments<T> for DiscreteUniform<T> {
    /// `(a + b)/2`.
    fn mean(&self) -> T {
        let s = self.a as i128 + self.b as i128;
        let m = wide(s.unsigned_abs()).mul_f64(0.5).value();
        T::from_f64(if s < 0 { -m } else { m })
    }

    /// `(n² − 1)/12` of the `n = b − a + 1` values.
    fn variance(&self) -> T {
        let n = self.size();
        T::from_f64(wide(n - 1).mul(wide(n + 1)).div(Dd::new(12.0)).value())
    }

    /// 0; NaN for a single value.
    fn skewness(&self) -> T {
        if self.a == self.b { T::NAN } else { T::ZERO }
    }

    /// `−6(n² + 1)/(5(n² − 1))`; NaN for a single value.
    fn kurtosis(&self) -> T {
        if self.a == self.b {
            return T::NAN;
        }
        let n = wide(self.size());
        let s = n.mul(n);
        let k = s
            .add_f64(1.0)
            .mul_f64(-6.0)
            .div(s.add_f64(-1.0).mul_f64(5.0));
        T::from_f64(k.value())
    }

    /// `ln n`.
    fn entropy(&self) -> T {
        T::from_f64(self.ln_size())
    }
}

use crate::math::random::Rng;
use crate::math::stats::Sample;

/// A draw is [`Rng::between`] of the ends: unbiased, by Lemire's method, over the whole range of
/// an `i64` too. Nothing is drawn for `a = b`.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{DiscreteUniform, Sample};
///
/// let mut rng = Xoshiro256::new(6);
/// let die = DiscreteUniform::<f64>::new(1, 6).unwrap();
/// let mut seen = [0u32; 7];
/// for _ in 0..6_000 {
///     seen[die.sample(&mut rng) as usize] += 1;
/// }
/// assert!(seen[1..].iter().all(|c| (850..1150).contains(c)));
/// ```
impl<T: Real> Sample for DiscreteUniform<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        if self.a == self.b {
            self.a
        } else {
            rng.between(self.a, self.b)
        }
    }
}
