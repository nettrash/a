//! The Bernoulli distribution.

use crate::math::special::Real;
use crate::math::stats::kernel_c::{comp, ln_comp, ln_prob, one_minus_6pq, ratio};
use crate::math::stats::{Discrete, Moments};

/// The Bernoulli distribution of one trial that succeeds with the probability `p`: 1 with the
/// probability `p` and 0 with `1 − p`.
///
/// `1 − p` is exact as a double-double, so the functions of it (the logarithm, the entropy, the
/// moments) are those of the `p` given, also for a `p` beside 0 or 1.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Bernoulli, Discrete, Moments};
///
/// let b = Bernoulli::new(0.25_f64).unwrap();
/// assert_eq!((b.pmf(0), b.pmf(1), b.pmf(2)), (0.75, 0.25, 0.0));
/// assert_eq!((b.cdf(0), b.sf(0)), (0.75, 0.25));
/// assert_eq!((b.quantile(0.75), b.quantile(0.8)), (Some(0), Some(1)));
/// assert_eq!((b.mean(), b.variance()), (0.25, 0.1875));
/// assert!(Bernoulli::new(1.5_f64).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bernoulli<T> {
    p: T,
}

impl<T: Real> Bernoulli<T> {
    /// The distribution of a trial that succeeds with the probability `p`, or `None` unless
    /// `0 ≤ p ≤ 1`.
    ///
    /// ```
    /// use a::math::stats::Bernoulli;
    ///
    /// assert!(Bernoulli::new(0.0_f32).is_some());
    /// assert!(Bernoulli::new(-0.1_f32).is_none());
    /// assert!(Bernoulli::new(f64::NAN).is_none());
    /// ```
    pub fn new(p: T) -> Option<Self> {
        (0.0..=1.0).contains(&p.to_f64()).then_some(Self { p })
    }

    /// The probability `p` of a success.
    ///
    /// ```
    /// use a::math::stats::Bernoulli;
    ///
    /// assert_eq!(Bernoulli::new(0.3_f64).unwrap().p(), 0.3);
    /// ```
    pub fn p(&self) -> T {
        self.p
    }

    /// `1 − p`, rounded once.
    #[inline]
    fn q(&self) -> T {
        T::from_f64(comp(self.p.to_f64()).value())
    }

    /// The least value with a positive probability.
    #[inline]
    fn first(&self) -> i64 {
        (self.p.to_f64() == 1.0) as i64
    }
}

impl<T: Real> Discrete<T> for Bernoulli<T> {
    fn pmf(&self, k: i64) -> T {
        match k {
            0 => self.q(),
            1 => self.p,
            _ => T::ZERO,
        }
    }

    fn ln_pmf(&self, k: i64) -> T {
        let p = self.p.to_f64();
        T::from_f64(match k {
            0 if p < 1.0 => ln_comp(p).value(),
            1 if p > 0.0 => ln_prob(p).value(),
            _ => f64::NEG_INFINITY,
        })
    }

    fn cdf(&self, k: i64) -> T {
        if k < 0 {
            T::ZERO
        } else if k == 0 {
            self.q()
        } else {
            T::ONE
        }
    }

    fn sf(&self, k: i64) -> T {
        if k < 0 {
            T::ONE
        } else if k == 0 {
            self.p
        } else {
            T::ZERO
        }
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        Some(if p == 0.0 {
            self.first()
        } else if p == 1.0 {
            // The greatest value with a positive probability.
            (self.p.to_f64() > 0.0) as i64
        } else {
            (self.q().to_f64() < p) as i64
        })
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        Some(if q == 1.0 {
            self.first()
        } else if q == 0.0 {
            (self.p.to_f64() > 0.0) as i64
        } else {
            (self.p.to_f64() > q) as i64
        })
    }
}

impl<T: Real> Moments<T> for Bernoulli<T> {
    fn mean(&self) -> T {
        self.p
    }

    /// `p(1 − p)`.
    fn variance(&self) -> T {
        let p = self.p.to_f64();
        T::from_f64(comp(p).mul_f64(p).value())
    }

    /// `(1 − 2p)/√(p(1 − p))`; NaN for `p` 0 or 1.
    fn skewness(&self) -> T {
        let p = self.p.to_f64();
        if p == 0.0 || p == 1.0 {
            return T::NAN;
        }
        let v = comp(p).mul_f64(p);
        T::from_f64(ratio(comp(p).add_f64(-p), v.sqrt()))
    }

    /// `(1 − 6p(1 − p))/(p(1 − p))`; NaN for `p` 0 or 1.
    fn kurtosis(&self) -> T {
        let p = self.p.to_f64();
        if p == 0.0 || p == 1.0 {
            return T::NAN;
        }
        T::from_f64(ratio(one_minus_6pq(p), comp(p).mul_f64(p)))
    }

    /// `−p ln p − (1 − p) ln(1 − p)`.
    fn entropy(&self) -> T {
        let p = self.p.to_f64();
        if p == 0.0 || p == 1.0 {
            return T::ZERO;
        }
        let h = ln_prob(p).mul_f64(p).add(ln_comp(p).mul(comp(p)));
        T::from_f64(-h.value())
    }
}

use crate::math::random::Rng;
use crate::math::stats::{Sample, sampler_d};

/// A draw is 1 with the probability `p` and 0 otherwise, exactly: the comparison `U < p` of a
/// uniform real `U` whose binary digits are the generator's words, as many as it takes to
/// decide. That is one word, but for one case in `2⁶⁴`; a `p` of 0 or 1 draws none. So a `p` of
/// `10⁻³⁰⁰` does succeed once in `10³⁰⁰` draws, where a comparison with a float of 53 bits never
/// would.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Bernoulli, Sample};
///
/// let coin = Bernoulli::new(0.25_f64).unwrap();
/// let mut rng = Xoshiro256::new(1);
/// let mut draws = [0i64; 10_000];
/// coin.fill(&mut rng, &mut draws);
/// let ones: i64 = draws.iter().sum();
/// assert!((2_300..2_700).contains(&ones));
/// // The same seed, the same draws.
/// assert_eq!(coin.sample(&mut Xoshiro256::new(1)), draws[0]);
/// ```
impl<T: Real> Sample for Bernoulli<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        sampler_d::bernoulli(rng, self.p.to_f64()) as i64
    }
}
