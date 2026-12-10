//! The binomial distribution.

use super::least;
use crate::math::special::dd::Dd;
use crate::math::special::{Real, beta_inc, beta_inc_c};
use crate::math::stats::kernel::{exp, norm_isf, norm_quantile, prod};
use crate::math::stats::kernel_c::{
    COUNT_MAX, SERIES_VARIANCE, comp, count, dev, ell, entropy_series, entropy_sum, guess, ln_comp,
    ln_prob, one_minus_6pq, ratio,
};
use crate::math::stats::{Discrete, Moments};

/// The binomial distribution of the number of successes in `n` independent trials that each
/// succeed with the probability `p`: on `k = 0, 1, …, n`, with the probabilities
/// `C(n, k) p^k (1 − p)^(n − k)`.
///
/// A probability is in the saddle-point form of Loader ("Fast and accurate computation of
/// binomial probabilities", 2000), carried in double-double: `e^E` with
/// `E = L(n) − L(k) − L(n − k) − D(k, np) − D(n − k, n(1 − p))`, where `L` is the logarithm of
/// Stirling's factor and `D(a, x) = a ln(a/x) + x − a` the deviance of a count about its
/// expectation. `np` is an exact product, `1 − p` an exact difference, and `np − k` their exact
/// difference from `k`, so the probabilities keep their accuracy for `n` up to `2⁵³` and for a
/// `p` beside 0 or 1. The distribution functions are regularised incomplete beta functions of
/// `p`, each tail its own: `P(X > k) = I_p(k + 1, n − k)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Binomial, Discrete, Moments};
///
/// let b = Binomial::new(10, 0.5_f64).unwrap();
/// assert!((b.pmf(5) - 0.24609375).abs() < 1e-16);
/// assert!((b.cdf(5) - 0.623046875).abs() < 1e-15);
/// assert!((b.cdf(5) + b.sf(5) - 1.0).abs() < 1e-15);
/// assert_eq!((b.quantile(0.5), b.quantile(0.7)), (Some(5), Some(6)));
/// assert_eq!((b.mean(), b.variance()), (5.0, 2.5));
/// // A million million trials cost what ten do.
/// let big = Binomial::new(1_000_000_000_000, 1e-6_f64).unwrap();
/// assert!((big.pmf(1_000_000) - 3.989424466275172e-4).abs() < 1e-18);
/// assert_eq!(big.quantile(0.5), Some(1_000_000));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Binomial<T> {
    n: u64,
    p: T,
}

impl<T: Real> Binomial<T> {
    /// The distribution of the successes in `n` trials of the probability `p`, or `None` unless
    /// `0 ≤ p ≤ 1` and `n ≤ 2⁵³`.
    ///
    /// ```
    /// use a::math::stats::Binomial;
    ///
    /// assert!(Binomial::new(0, 0.5_f64).is_some());
    /// assert!(Binomial::new(10, 1.5_f64).is_none());
    /// assert!(Binomial::new(1 << 54, 0.5_f64).is_none());
    /// ```
    pub fn new(n: u64, p: T) -> Option<Self> {
        (n <= COUNT_MAX && (0.0..=1.0).contains(&p.to_f64())).then_some(Self { n, p })
    }

    /// The number of trials `n`.
    ///
    /// ```
    /// use a::math::stats::Binomial;
    ///
    /// assert_eq!(Binomial::new(10, 0.5_f64).unwrap().n(), 10);
    /// ```
    pub fn n(&self) -> u64 {
        self.n
    }

    /// The probability `p` of a success.
    ///
    /// ```
    /// use a::math::stats::Binomial;
    ///
    /// assert_eq!(Binomial::new(10, 0.5_f32).unwrap().p(), 0.5);
    /// ```
    pub fn p(&self) -> T {
        self.p
    }

    /// Whether all the probability is at one point (`n = 0`, or `p` 0 or 1), and the point.
    #[inline]
    fn point(&self) -> Option<i64> {
        let p = self.p.to_f64();
        if self.n == 0 || p == 0.0 {
            Some(0)
        } else if p == 1.0 {
            Some(self.n as i64)
        } else {
            None
        }
    }

    /// The logarithm of the probability of `0 ≤ k ≤ n`, for `0 < p < 1`.
    #[inline]
    fn ln_pmf_dd(&self, k: u64) -> Dd {
        let p = self.p.to_f64();
        let n = self.n as f64;
        if k == 0 {
            return ln_comp(p).mul_f64(n);
        }
        if k == self.n {
            return ln_prob(p).mul_f64(n);
        }
        let (a, b) = (k as f64, (self.n - k) as f64);
        let x = prod(n, p);
        let y = comp(p).mul_f64(n);
        let d = x.add_f64(-a);
        ell(Dd::new(n))
            .sub(ell(Dd::new(a)))
            .sub(ell(Dd::new(b)))
            .sub(dev(a, x, d))
            .sub(dev(b, y, d.neg()))
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        if k as u64 >= self.n {
            return 1.0;
        }
        match self.point() {
            Some(at) => (k >= at) as u8 as f64,
            None => beta_inc_c(k as f64 + 1.0, (self.n - k as u64) as f64, self.p.to_f64()),
        }
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        if k as u64 >= self.n {
            return 0.0;
        }
        match self.point() {
            Some(at) => (k < at) as u8 as f64,
            None => beta_inc(k as f64 + 1.0, (self.n - k as u64) as f64, self.p.to_f64()),
        }
    }

    /// `np(1 − p)`.
    #[inline]
    fn variance_dd(&self) -> Dd {
        let p = self.p.to_f64();
        comp(p).mul(prod(self.n as f64, p))
    }

    /// The skewness and the excess kurtosis, for a positive variance.
    #[inline]
    fn shape(&self) -> (f64, f64) {
        let p = self.p.to_f64();
        let v = self.variance_dd();
        (
            ratio(comp(p).add_f64(-p), v.sqrt()),
            ratio(one_minus_6pq(p), v),
        )
    }

    /// A first guess of a quantile from the normal one `z`.
    #[inline]
    fn guess(&self, z: f64) -> i64 {
        let v = self.variance_dd().hi;
        let (g1, _) = self.shape();
        guess(
            self.n as f64 * self.p.to_f64(),
            v.sqrt(),
            g1,
            z,
            0,
            self.n as i64,
        )
    }
}

impl<T: Real> Discrete<T> for Binomial<T> {
    fn pmf(&self, k: i64) -> T {
        T::from_f64(if k < 0 || k as u64 > self.n {
            0.0
        } else if let Some(at) = self.point() {
            (k == at) as u8 as f64
        } else {
            exp(self.ln_pmf_dd(k as u64))
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        T::from_f64(if k < 0 || k as u64 > self.n {
            f64::NEG_INFINITY
        } else if let Some(at) = self.point() {
            if k == at { 0.0 } else { f64::NEG_INFINITY }
        } else {
            self.ln_pmf_dd(k as u64).value()
        })
    }

    /// `1 − I_p(k + 1, n − k)`, computed as that complement.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// `I_p(k + 1, n − k)`.
    fn sf(&self, k: i64) -> T {
        T::from_f64(self.sf_f64(k))
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        if let Some(at) = self.point() {
            return Some(at);
        }
        if p == 0.0 || p == 1.0 {
            // The ends of the support.
            return Some(if p == 0.0 { 0 } else { self.n as i64 });
        }
        // The comparison is made in `T`: the quantile is that of the function `cdf` returns.
        let reached = |k: i64| T::from_f64(self.cdf_f64(k)).to_f64() >= p;
        least(
            0,
            self.n as i64,
            self.guess(norm_quantile(p).value()),
            reached,
        )
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        if let Some(at) = self.point() {
            return Some(at);
        }
        if q == 0.0 || q == 1.0 {
            return Some(if q == 1.0 { 0 } else { self.n as i64 });
        }
        let reached = |k: i64| T::from_f64(self.sf_f64(k)).to_f64() <= q;
        least(0, self.n as i64, self.guess(norm_isf(q).value()), reached)
    }
}

impl<T: Real> Moments<T> for Binomial<T> {
    /// `np`.
    fn mean(&self) -> T {
        T::from_f64(self.n as f64 * self.p.to_f64())
    }

    /// `np(1 − p)`.
    fn variance(&self) -> T {
        T::from_f64(self.variance_dd().value())
    }

    /// `(1 − 2p)/√(np(1 − p))`; NaN where the variance is 0.
    fn skewness(&self) -> T {
        if self.point().is_some() {
            return T::NAN;
        }
        T::from_f64(self.shape().0)
    }

    /// `(1 − 6p(1 − p))/(np(1 − p))`; NaN where the variance is 0.
    fn kurtosis(&self) -> T {
        if self.point().is_some() {
            return T::NAN;
        }
        T::from_f64(self.shape().1)
    }

    /// `−Σ p ln p`: the sum itself, in double-double, from the ratios of neighbouring
    /// probabilities outwards from the mode, below a variance of `2.5·10⁵` (some `10⁴` terms at
    /// most); from there the Edgeworth series
    /// `ln(2πe σ²)/2 − γ₁²/12 − γ₂²/48 − 7γ₁⁴/48 + γ₁²γ₂/8` of the skewness `γ₁` and the excess
    /// kurtosis `γ₂`, whose next term is below `10⁻¹⁷`.
    fn entropy(&self) -> T {
        if self.point().is_some() {
            return T::ZERO;
        }
        let v = self.variance_dd();
        if v.hi >= SERIES_VARIANCE {
            let (g1, g2) = self.shape();
            return T::from_f64(entropy_series(v, g1, g2));
        }
        let p = self.p.to_f64();
        let q = comp(p);
        let n = self.n;
        // p(k + 1)/p(k) = (n − k)p/((k + 1)(1 − p)).
        let up = |k: i64| {
            let k = k as u64;
            prod((n - k) as f64, p).div(q.mul(count(k + 1)))
        };
        let down = |k: i64| {
            let k = k as u64;
            q.mul(count(k)).div(prod((n - k + 1) as f64, p))
        };
        // The mode ⌊(n + 1)p⌋.
        let mode = (((n + 1) as f64 * p) as u64).min(n) as i64;
        T::from_f64(entropy_sum(mode, 0, n as i64, up, down, u64::MAX))
    }
}

use crate::math::random::Rng;
use crate::math::stats::{Sample, sampler_d};

/// A draw counts the rarer outcome, of the probability `r = min(p, 1 − p)`, and is taken from
/// `n` at the end when that is the failure:
///
/// * `nr < 10`: inversion (BINV), one uniform number and about `nr + 1` steps;
/// * `nr ≥ 10`: BTPE of Kachitvichyanukul and Schmeiser (1988), rejection from a hat of a
///   triangle, two parallelograms and two exponential tails, two uniform numbers a trial and a
///   bounded number of trials whatever `n` is, for every `n` up to `2⁵³`.
///
/// Nothing is drawn for `n = 0` or a `p` of 0 or 1. The draws of a seed are the same on every
/// platform: see [`Sample`].
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Binomial, Sample};
///
/// let mut rng = Xoshiro256::new(7);
/// let b = Binomial::new(100, 0.3_f64).unwrap();
/// let mean = (0..10_000).map(|_| b.sample(&mut rng)).sum::<i64>() as f64 / 1e4;
/// assert!((mean - 30.0).abs() < 0.3);
/// // 2⁵³ trials cost what a hundred do.
/// let big = Binomial::new(1 << 53, 0.5_f64).unwrap();
/// let k = big.sample(&mut rng);
/// assert!((k - (1i64 << 52)).abs() < 1 << 32);
/// ```
impl<T: Real> Sample for Binomial<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        sampler_d::binomial(rng, self.n, self.p.to_f64())
    }
}
