//! The geometric distribution.

use super::least;
use crate::math::special::Real;
use crate::math::special::dd::{Dd, two_sum};
use crate::math::special::gamma::kernels::expm1_of_dd;
use crate::math::stats::kernel::{exp, prod};
use crate::math::stats::kernel_c::{comp, count, ln_comp, ln_prob, ln1p, ratio};
use crate::math::stats::{Discrete, Moments};

/// The geometric distribution of the number of failures before the first success of trials that
/// succeed with the probability `p`: on `k = 0, 1, 2, …`, with the probabilities `p(1 − p)^k`.
///
/// This is the convention that starts at 0 (the number of failures); the number of trials up to
/// and including the first success is one more, `k + 1`. It is
/// [`NegativeBinomial`](super::NegativeBinomial) with `r = 1`.
///
/// Every function is a closed form in `ln(1 − p)`, which is computed from `p` itself (not from a
/// rounded `1 − p`) and multiplied by `k` in double-double: the upper tail is
/// `(1 − p)^(k + 1)` and the distribution function `−expm1((k + 1) ln(1 − p))`, for every `k` of
/// an `i64`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Discrete, Geometric, Moments};
///
/// let g = Geometric::new(0.25_f64).unwrap();
/// assert_eq!((g.pmf(0), g.pmf(-1)), (0.25, 0.0));
/// assert!((g.pmf(1) - 0.1875).abs() < 1e-16);
/// assert!((g.cdf(1) - 0.4375).abs() < 1e-16 && (g.sf(1) - 0.5625).abs() < 1e-16);
/// assert_eq!(g.quantile(0.5), Some(2));
/// assert_eq!((g.mean(), g.variance()), (3.0, 12.0));
/// // A success in a million million trials: the tail is still exact.
/// let rare = Geometric::new(1e-12_f64).unwrap();
/// assert!((rare.sf(1_000_000_000_000) - 0.3678794411708905).abs() < 1e-16);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometric<T> {
    p: T,
}

impl<T: Real> Geometric<T> {
    /// The distribution of the failures before a success of the probability `p`, or `None`
    /// unless `0 < p ≤ 1`.
    ///
    /// ```
    /// use a::math::stats::Geometric;
    ///
    /// assert!(Geometric::new(1.0_f64).is_some());
    /// assert!(Geometric::new(0.0_f64).is_none());
    /// ```
    pub fn new(p: T) -> Option<Self> {
        let v = p.to_f64();
        (v > 0.0 && v <= 1.0).then_some(Self { p })
    }

    /// The probability `p` of a success.
    ///
    /// ```
    /// use a::math::stats::Geometric;
    ///
    /// assert_eq!(Geometric::new(0.5_f32).unwrap().p(), 0.5);
    /// ```
    pub fn p(&self) -> T {
        self.p
    }

    /// `(k + 1) ln(1 − p)` for `k ≥ 0` and `p < 1`: the logarithm of the upper tail.
    #[inline]
    fn ln_sf(&self, k: i64) -> Dd {
        ln_comp(self.p.to_f64()).mul(count(k as u64 + 1))
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        if self.p.to_f64() == 1.0 {
            return 1.0;
        }
        let v = self.ln_sf(k);
        if v.hi < -50.0 {
            // 1 − e^(−50) is 1 to the last bit.
            return 1.0;
        }
        -expm1_of_dd(v).value()
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        if self.p.to_f64() == 1.0 {
            return 0.0;
        }
        exp(self.ln_sf(k))
    }

    /// The `k` at which the upper tail is `e^t`, less one, as a first guess.
    #[inline]
    fn guess(&self, t: f64) -> i64 {
        let g = t / ln_comp(self.p.to_f64()).hi - 1.0;
        if g.is_nan() || g <= 0.0 {
            0
        } else if g >= i64::MAX as f64 {
            i64::MAX
        } else {
            g.ceil() as i64
        }
    }
}

impl<T: Real> Discrete<T> for Geometric<T> {
    fn pmf(&self, k: i64) -> T {
        let p = self.p.to_f64();
        T::from_f64(if k < 0 {
            0.0
        } else if k == 0 {
            p
        } else if p == 1.0 {
            0.0
        } else {
            exp(ln_comp(p).mul(count(k as u64)).add(ln_prob(p)))
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        let p = self.p.to_f64();
        T::from_f64(if k < 0 || (p == 1.0 && k > 0) {
            f64::NEG_INFINITY
        } else if k == 0 {
            ln_prob(p).value()
        } else {
            ln_comp(p).mul(count(k as u64)).add(ln_prob(p)).value()
        })
    }

    /// `1 − (1 − p)^(k + 1)`.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// `(1 − p)^(k + 1)`.
    fn sf(&self, k: i64) -> T {
        T::from_f64(self.sf_f64(k))
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        if self.p.to_f64() == 1.0 || p == 0.0 {
            return Some(0);
        }
        if p == 1.0 {
            return None;
        }
        let reached = |k: i64| T::from_f64(self.cdf_f64(k)).to_f64() >= p;
        least(0, i64::MAX, self.guess(ln1p(Dd::new(-p)).hi), reached)
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        if self.p.to_f64() == 1.0 || q == 1.0 {
            return Some(0);
        }
        if q == 0.0 {
            return None;
        }
        let reached = |k: i64| T::from_f64(self.sf_f64(k)).to_f64() <= q;
        least(0, i64::MAX, self.guess(ln_prob(q).hi), reached)
    }
}

impl<T: Real> Moments<T> for Geometric<T> {
    /// `(1 − p)/p`.
    fn mean(&self) -> T {
        let p = self.p.to_f64();
        T::from_f64(ratio(comp(p), Dd::new(p)))
    }

    /// `(1 − p)/p²`.
    fn variance(&self) -> T {
        let p = self.p.to_f64();
        let estimate = comp(p).hi / p / p;
        T::from_f64(if estimate.is_finite() {
            comp(p).div(Dd::new(p)).div(Dd::new(p)).value()
        } else {
            estimate
        })
    }

    /// `(2 − p)/√(1 − p)`; NaN for `p = 1`.
    fn skewness(&self) -> T {
        let p = self.p.to_f64();
        if p == 1.0 {
            return T::NAN;
        }
        let (hi, lo) = two_sum(2.0, -p);
        T::from_f64(ratio(Dd { hi, lo }, comp(p).sqrt()))
    }

    /// `6 + p²/(1 − p)`; NaN for `p = 1`.
    fn kurtosis(&self) -> T {
        let p = self.p.to_f64();
        if p == 1.0 {
            return T::NAN;
        }
        T::from_f64(prod(p, p).div(comp(p)).add_f64(6.0).value())
    }

    /// `(−p ln p − (1 − p) ln(1 − p))/p`, as `−ln p − (1 − p)(ln(1 − p)/p)`.
    fn entropy(&self) -> T {
        let p = self.p.to_f64();
        if p == 1.0 {
            return T::ZERO;
        }
        let h = ln_comp(p).div(Dd::new(p)).mul(comp(p)).add(ln_prob(p));
        T::from_f64(-h.value())
    }
}

use crate::math::random::Rng;
use crate::math::stats::{Sample, sampler_d};

/// A draw is the number of failures before the first success, from 0 (the convention of the
/// type), by inversion: `⌊ln U / ln(1 − p)⌋` of one uniform number of the open `(0, 1)`, with
/// `ln(1 − p)` computed from `p` itself, so that the least positive `p` keeps its scale. A
/// quotient beyond an `i64` (which takes a `p` below some `10⁻¹⁷`) is `i64::MAX`; nothing is
/// drawn for `p = 1`. The draws of a seed are the same on every platform: see [`Sample`].
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Geometric, Sample};
///
/// let mut rng = Xoshiro256::new(5);
/// let g = Geometric::new(0.25_f64).unwrap();
/// let mean = (0..10_000).map(|_| g.sample(&mut rng)).sum::<i64>() as f64 / 1e4;
/// assert!((mean - 3.0).abs() < 0.15);
/// assert_eq!(Geometric::new(1.0_f64).unwrap().sample(&mut rng), 0);
/// ```
impl<T: Real> Sample for Geometric<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        sampler_d::geometric(rng, self.p.to_f64())
    }
}
