//! The negative binomial distribution.

use super::least;
use crate::math::random::Rng;
use crate::math::special::dd::Dd;
use crate::math::special::{Real, beta_inc, beta_inc_c};
use crate::math::stats::kernel::{exp, norm_isf, norm_quantile, prod, sum};
use crate::math::stats::kernel_c::{
    COUNT_MAX, LN_2PI, SERIES_SHAPE, SERIES_VARIANCE, comp, count, dev, entropy_series,
    entropy_sum, guess, ln_of, ln_prob, stirling,
};
use crate::math::stats::{Discrete, Moments, Sample, sampler_c, sampler_d};

/// The largest `k` the functions take as it is: above it `k` is not a float.
const K_MAX: i64 = COUNT_MAX as i64;

/// The most weights the entropy sums.
const ENTROPY_TERMS: f64 = 16_777_216.0;

/// The negative binomial distribution of the number of failures before the `r`-th success of
/// trials that succeed with the probability `p`: on `k = 0, 1, 2, …`, with the probabilities
/// `Γ(k + r)/(k! Γ(r)) p^r (1 − p)^k`. `r` is any positive real (the Pólya distribution); for
/// `r = 1` it is [`Geometric`](super::Geometric).
///
/// A probability is `r/(r + k)` times a binomial one of `r` successes in `r + k` trials, in
/// Loader's saddle-point form in double-double (see [`Binomial`](super::Binomial)), with the sum
/// `r + k`, the difference `1 − p` and the deviation `kp − r(1 − p)` exact. The distribution
/// functions are regularised incomplete beta functions of `p`: `P(X ≤ k) = I_p(r, k + 1)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Discrete, Moments, NegativeBinomial};
///
/// let nb = NegativeBinomial::new(3.0_f64, 0.5).unwrap();
/// // C(k + 2, 2)/2^(k + 3).
/// assert!((nb.pmf(0) - 0.125).abs() < 1e-16);
/// assert!((nb.pmf(2) - 0.1875).abs() < 1e-16);
/// assert!((nb.cdf(2) - 0.5).abs() < 1e-15);
/// assert_eq!((nb.quantile(0.4), nb.quantile(0.6)), (Some(2), Some(3)));
/// assert_eq!((nb.mean(), nb.variance()), (3.0, 6.0));
/// // A real r.
/// let polya = NegativeBinomial::new(0.5_f64, 0.5).unwrap();
/// assert!((polya.pmf(1) - 0.125 * 2f64.sqrt()).abs() < 1e-16);
/// // A mean of 2.5·10⁹ costs what a mean of 3 does.
/// let wide = NegativeBinomial::new(2.5_f64, 1e-9).unwrap();
/// assert!((wide.pmf(3_000_000_000) - 1.9460869314828322e-10).abs() < 1e-24);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NegativeBinomial<T> {
    r: T,
    p: T,
}

impl<T: Real> NegativeBinomial<T> {
    /// The distribution of the failures before the `r`-th success of the probability `p`, or
    /// `None` unless `r` is positive and finite and `0 < p ≤ 1`.
    ///
    /// ```
    /// use a::math::stats::NegativeBinomial;
    ///
    /// assert!(NegativeBinomial::new(2.5_f64, 1.0).is_some());
    /// assert!(NegativeBinomial::new(0.0_f64, 0.5).is_none());
    /// assert!(NegativeBinomial::new(2.0_f64, 0.0).is_none());
    /// ```
    pub fn new(r: T, p: T) -> Option<Self> {
        let (a, v) = (r.to_f64(), p.to_f64());
        (a > 0.0 && a.is_finite() && v > 0.0 && v <= 1.0).then_some(Self { r, p })
    }

    /// The number of successes `r` awaited.
    ///
    /// ```
    /// use a::math::stats::NegativeBinomial;
    ///
    /// assert_eq!(NegativeBinomial::new(2.5_f64, 0.5).unwrap().r(), 2.5);
    /// ```
    pub fn r(&self) -> T {
        self.r
    }

    /// The probability `p` of a success.
    ///
    /// ```
    /// use a::math::stats::NegativeBinomial;
    ///
    /// assert_eq!(NegativeBinomial::new(2.5_f64, 0.5).unwrap().p(), 0.5);
    /// ```
    pub fn p(&self) -> T {
        self.p
    }

    #[inline]
    fn parts(&self) -> (f64, f64) {
        (self.r.to_f64(), self.p.to_f64())
    }

    /// The logarithm of the probability of `k ≥ 0`, for `p < 1`.
    #[inline]
    fn ln_pmf_dd(&self, k: i64) -> Dd {
        let (r, p) = self.parts();
        if k == 0 {
            return ln_prob(p).mul_f64(r);
        }
        let k = k as f64;
        let q = comp(p);
        // The trials n = r + k, the expected successes np and failures n(1 − p) of them, and
        // d = np − r = kp − r(1 − p).
        let n = sum(r, k);
        let x = n.mul_f64(p);
        let y = n.mul(q);
        let d = prod(k, p).sub(q.mul_f64(r));
        // ln(r/n) + L(n) − L(r) − L(k) = (ln r − ln n − ln 2πk)/2 + S(n) − S(r) − S(k).
        let (rd, kd) = (Dd::new(r), Dd::new(k));
        ln_of(rd)
            .sub(ln_of(n))
            .sub(ln_of(kd))
            .sub(LN_2PI)
            .mul_f64(0.5)
            .add(stirling(n))
            .sub(stirling(rd))
            .sub(stirling(kd))
            .sub(dev(r, x, d))
            .sub(dev(k, y, d.neg()))
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        let (r, p) = self.parts();
        if k < 0 {
            0.0
        } else if p == 1.0 {
            1.0
        } else {
            beta_inc(r, k.min(K_MAX) as f64 + 1.0, p)
        }
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        let (r, p) = self.parts();
        if k < 0 {
            1.0
        } else if p == 1.0 {
            0.0
        } else {
            beta_inc_c(r, k.min(K_MAX) as f64 + 1.0, p)
        }
    }

    /// `r(1 − p)`.
    #[inline]
    fn rq(&self) -> Dd {
        let (r, p) = self.parts();
        comp(p).mul_f64(r)
    }

    /// The mean and the variance as double-doubles, where the variance is finite; else the
    /// rounded values.
    #[inline]
    fn mean_variance(&self) -> Result<(Dd, Dd), (f64, f64)> {
        let (r, p) = self.parts();
        let m = r * (comp(p).hi / p);
        let v = m / p;
        if !v.is_finite() || v < 1e-280 {
            return Err((m, v));
        }
        let m = self.rq().div(Dd::new(p));
        Ok((m, m.div(Dd::new(p))))
    }

    /// The skewness `(2 − p)/√(r(1 − p))` and the excess kurtosis `6/r + p²/(r(1 − p))`, for
    /// `p < 1`.
    #[inline]
    fn shape(&self) -> (f64, f64) {
        let (r, p) = self.parts();
        let rq = self.rq();
        if rq.hi < 1e-280 || 1.0 / r < 1e-280 {
            // Beyond the range of the double-double quotients.
            return ((2.0 - p) / rq.hi.sqrt(), 6.0 / r + p * p / rq.hi);
        }
        let g1 = sum(2.0, -p).div(rq.sqrt()).value();
        let g2 = Dd::new(6.0).div(Dd::new(r)).add(prod(p, p).div(rq));
        (g1, g2.value())
    }

    /// A first guess of a quantile from the normal one `z`.
    #[inline]
    fn guess(&self, z: f64) -> i64 {
        let (m, v) = match self.mean_variance() {
            Ok((m, v)) => (m.hi, v.hi),
            Err(mv) => mv,
        };
        guess(m, v.sqrt(), self.shape().0, z, 0, K_MAX)
    }
}

impl<T: Real> Discrete<T> for NegativeBinomial<T> {
    fn pmf(&self, k: i64) -> T {
        T::from_f64(if k < 0 {
            0.0
        } else if self.p.to_f64() == 1.0 {
            (k == 0) as u8 as f64
        } else {
            exp(self.ln_pmf_dd(k))
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        T::from_f64(if k < 0 {
            f64::NEG_INFINITY
        } else if self.p.to_f64() == 1.0 {
            if k == 0 { 0.0 } else { f64::NEG_INFINITY }
        } else {
            self.ln_pmf_dd(k).value()
        })
    }

    /// `I_p(r, k + 1)`.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// `1 − I_p(r, k + 1)`, computed as that complement.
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
        least(0, i64::MAX, self.guess(norm_quantile(p).value()), reached)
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
        least(0, i64::MAX, self.guess(norm_isf(q).value()), reached)
    }
}

impl<T: Real> Moments<T> for NegativeBinomial<T> {
    /// `r(1 − p)/p`.
    fn mean(&self) -> T {
        T::from_f64(match self.mean_variance() {
            Ok((m, _)) => m.value(),
            Err((m, _)) => m,
        })
    }

    /// `r(1 − p)/p²`.
    fn variance(&self) -> T {
        T::from_f64(match self.mean_variance() {
            Ok((_, v)) => v.value(),
            Err((_, v)) => v,
        })
    }

    /// `(2 − p)/√(r(1 − p))`; NaN for `p = 1`.
    fn skewness(&self) -> T {
        if self.p.to_f64() == 1.0 {
            return T::NAN;
        }
        T::from_f64(self.shape().0)
    }

    /// `6/r + p²/(r(1 − p))`; NaN for `p = 1`.
    fn kurtosis(&self) -> T {
        if self.p.to_f64() == 1.0 {
            return T::NAN;
        }
        T::from_f64(self.shape().1)
    }

    /// `−Σ p ln p`. Near the normal distribution (a variance from `2.5·10⁵` with
    /// `max(γ₁², γ₂) ≤ 4·10⁻⁶`, so an `r` from `1.5·10⁶`) the Edgeworth series of
    /// [`Binomial`](super::Binomial)'s entropy; else the sum itself in double-double, from the
    /// ratios of neighbouring probabilities outwards from the mode.
    ///
    /// The sum has about `12σ + 70/p` terms. Where that is above `2²⁴` (a small `p` beside an
    /// `r` too small for the series) the entropy is not computed, and the result is NaN.
    fn entropy(&self) -> T {
        let (r, p) = self.parts();
        if p == 1.0 {
            return T::ZERO;
        }
        let q = comp(p);
        let (g1, g2) = self.shape();
        let (mean, variance) = match self.mean_variance() {
            Ok((m, v)) => {
                if v.hi >= SERIES_VARIANCE && (g1 * g1).max(g2) <= SERIES_SHAPE {
                    return T::from_f64(entropy_series(v, g1, g2));
                }
                (m.hi, v.hi)
            }
            Err(mv) => mv,
        };
        // (An infinite variance is not below the bound either.)
        if 12.0 * variance.sqrt() + 70.0 / p > ENTROPY_TERMS || variance.is_infinite() {
            return T::NAN;
        }
        // p(k + 1)/p(k) = (k + r)(1 − p)/(k + 1).
        let up = |k: i64| sum(k as f64, r).mul(q).div(count(k as u64 + 1));
        let down = |k: i64| count(k as u64).div(sum(k as f64 - 1.0, r).mul(q));
        // The mode ⌊(r − 1)(1 − p)/p⌋, 0 for r ≤ 1.
        let mode = if r > 1.0 {
            (mean - q.hi / p).max(0.0) as i64
        } else {
            0
        };
        T::from_f64(entropy_sum(
            mode,
            0,
            i64::MAX,
            up,
            down,
            2 * ENTROPY_TERMS as u64,
        ))
    }
}

/// A Poisson variate whose mean is a gamma variate of the shape `r` and the scale `(1 − p)/p`
/// (the mixture that the distribution is): the gamma variate first, by Marsaglia and Tsang's
/// method, then the Poisson one by inversion or PTRS, each by operations that IEEE 754 fixes, so
/// that the draws of a seed are the same on every platform. `r` need not be an integer.
///
/// `p = 1` gives 0; a variate above `i64::MAX` is returned as `i64::MAX`.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{NegativeBinomial, Sample};
///
/// let mut rng = Xoshiro256::new(5);
/// let d = NegativeBinomial::new(3.0_f64, 0.25).unwrap();
/// // The mean is r(1 − p)/p = 9.
/// let mean = (0..20_000).map(|_| d.sample(&mut rng)).sum::<i64>() as f64 / 2e4;
/// assert!((mean - 9.0).abs() < 0.3);
/// assert_eq!(NegativeBinomial::new(3.0_f64, 1.0).unwrap().sample(&mut rng), 0);
/// ```
impl<T: Real> Sample for NegativeBinomial<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        let (r, p) = (self.r.to_f64(), self.p.to_f64());
        if p >= 1.0 {
            return 0;
        }
        let mean = sampler_c::gamma_scaled(rng, r, (1.0 - p) / p, false);
        if mean.is_finite() {
            sampler_d::poisson_draw(rng, mean)
        } else {
            i64::MAX
        }
    }
}
