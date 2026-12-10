//! The Poisson distribution.

use super::least;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{gamma_prefix, ln_dd, ln_gamma_prefix};
use crate::math::special::{Real, gamma_p, gamma_q};
use crate::math::stats::kernel::{exp, norm_isf, norm_quantile, prod};
use crate::math::stats::{Discrete, Moments};

/// The largest `k` the distribution functions take as it is: above it `k + 1` is not a float.
const K_MAX: i64 = 1 << 53;

/// The mean from which the entropy is its asymptotic series.
const ENTROPY_SERIES: f64 = 5e4;

/// The Poisson distribution of mean `λ > 0`, on `k = 0, 1, 2, …`, with the probabilities
/// `λ^k e^(−λ)/k!`: the number of events in a unit of time of a process of `λ` events a unit.
///
/// The probabilities are the prefix of the incomplete gamma function, in double-double (in
/// Stirling's form with the exponent `k ln(λ/k) + k − λ` for a large `k`, which is Loader's
/// saddle-point form), so they keep their accuracy for means of `10⁹` and beyond; the
/// distribution functions are `Q(k + 1, λ)` and `P(k + 1, λ)`, at the cost of one incomplete gamma
/// function whatever `k` is.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Discrete, Moments, Poisson};
///
/// let p = Poisson::new(3.0_f64).unwrap();
/// assert!((p.pmf(0) - (-3.0f64).exp()).abs() < 1e-17);
/// assert!((p.pmf(3) - 0.22404180765538775).abs() < 1e-16);
/// assert!((p.cdf(3) - 0.6472318887822313).abs() < 1e-15);
/// assert!((p.cdf(3) + p.sf(3) - 1.0).abs() < 1e-15);
/// assert_eq!(p.quantile(0.6), Some(3));
/// assert_eq!(p.quantile(0.7), Some(4));
/// assert_eq!((p.mean(), p.variance()), (3.0, 3.0));
/// // A mean of a billion costs what a mean of three does.
/// let big = Poisson::new(1e9_f64).unwrap();
/// assert!((big.pmf(1_000_000_000) - 1.2615662609049495e-5).abs() < 1e-19);
/// assert_eq!(big.quantile(0.5), Some(1_000_000_000));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Poisson<T> {
    lambda: T,
}

impl<T: Real> Poisson<T> {
    /// The distribution of mean `lambda`, or `None` unless it is positive and finite.
    pub fn new(lambda: T) -> Option<Self> {
        let l = lambda.to_f64();
        (l.is_finite() && l > 0.0).then_some(Self { lambda })
    }

    /// The mean `λ`.
    pub fn lambda(&self) -> T {
        self.lambda
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        gamma_q(k.min(K_MAX) as f64 + 1.0, self.lambda.to_f64())
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        gamma_p(k.min(K_MAX) as f64 + 1.0, self.lambda.to_f64())
    }

    /// A first guess of a quantile from the normal one `z`, by the Cornish–Fisher expansion to
    /// its second term.
    #[inline]
    fn guess(&self, z: f64) -> i64 {
        let l = self.lambda.to_f64();
        let g = l + z * l.sqrt() + (z * z - 1.0) / 6.0;
        if g.is_nan() || g <= 0.0 {
            0
        } else if g >= K_MAX as f64 {
            K_MAX
        } else {
            g as i64
        }
    }
}

impl<T: Real> Discrete<T> for Poisson<T> {
    fn pmf(&self, k: i64) -> T {
        let l = self.lambda.to_f64();
        T::from_f64(if k < 0 {
            0.0
        } else if k == 0 {
            exp(Dd::new(-l))
        } else {
            gamma_prefix(k as f64, l)
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        let l = self.lambda.to_f64();
        T::from_f64(if k < 0 {
            f64::NEG_INFINITY
        } else if k == 0 {
            -l
        } else {
            ln_gamma_prefix(k as f64, l).value()
        })
    }

    /// `Q(k + 1, λ)`.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// `P(k + 1, λ)`.
    fn sf(&self, k: i64) -> T {
        T::from_f64(self.sf_f64(k))
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) || p == 1.0 {
            return None;
        }
        // The comparison is made in `T`: the quantile is that of the function `cdf` returns.
        let reached = |k: i64| T::from_f64(self.cdf_f64(k)).to_f64() >= p;
        least(0, i64::MAX, self.guess(norm_quantile(p).value()), reached)
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) || q == 0.0 {
            return None;
        }
        let reached = |k: i64| T::from_f64(self.sf_f64(k)).to_f64() <= q;
        least(0, i64::MAX, self.guess(norm_isf(q).value()), reached)
    }
}

impl<T: Real> Moments<T> for Poisson<T> {
    fn mean(&self) -> T {
        self.lambda
    }

    fn variance(&self) -> T {
        self.lambda
    }

    /// `1/√λ`.
    fn skewness(&self) -> T {
        T::from_f64(
            Dd::new(1.0)
                .div(Dd::new(self.lambda.to_f64()).sqrt())
                .value(),
        )
    }

    /// `1/λ`.
    fn kurtosis(&self) -> T {
        T::from_f64(1.0 / self.lambda.to_f64())
    }

    /// `−Σ p ln p`: the sum itself, in double-double, over the `k` whose probability is above `e⁻⁵⁰`, outwards from
    /// the mode, below a
    /// mean of `5·10⁴`; from there the series
    /// `ln(2πeλ)/2 − 1/(12λ) − 1/(24λ²) − 19/(360λ³)`, whose next term is below `10⁻¹⁹`.
    fn entropy(&self) -> T {
        let l = self.lambda.to_f64();
        if l >= ENTROPY_SERIES {
            let r = 1.0 / l;
            let tail = r * (1.0 / 12.0 + r * (1.0 / 24.0 + r * (19.0 / 360.0)));
            // ln(2πeλ)/2 = (1 + ln 2π)/2 + ln(λ)/2.
            const HALF_LN_2PIE: Dd = Dd {
                hi: 1.418_938_533_204_672_7,
                lo: 7.223_936_088_184_323e-17,
            };
            return T::from_f64(
                HALF_LN_2PIE
                    .add(ln_dd(l).mul_f64(0.5))
                    .add_f64(-tail)
                    .value(),
            );
        }
        // −p ln p of one k and ln p, the probability and the product in double-double.
        let term = |k: i64| {
            let lp = if k == 0 {
                Dd::new(-l)
            } else {
                ln_gamma_prefix(k as f64, l)
            };
            (prod(exp(lp), -lp.hi), lp.hi)
        };
        let mut s = Dd::new(0.0);
        let mut add = |t: Dd| s = s.add(t);
        let mode = l.floor() as i64;
        let mut k = mode;
        loop {
            let (t, lp) = term(k);
            add(t);
            if k == 0 || lp < -50.0 {
                break;
            }
            k -= 1;
        }
        let mut k = mode + 1;
        loop {
            let (t, lp) = term(k);
            add(t);
            if lp < -50.0 {
                break;
            }
            k += 1;
        }
        T::from_f64(s.value())
    }
}

use crate::math::random::Rng;
use crate::math::stats::{Sample, sampler_d};

/// A draw is
///
/// * for `λ < 10`, by inversion: one uniform number and about `λ + 1` steps;
/// * for `λ ≥ 10`, by PTRS of Hörmann (1993), the transformed rejection method: two uniform
///   numbers a trial and fewer than 1.2 trials a draw, whatever `λ` is.
///
/// A draw is an integer of full resolution for every mean (beyond `2⁵³` too). One above
/// `i64::MAX` is returned as `i64::MAX`: that takes a mean of some `2⁶³`, and from a mean of
/// `2⁶⁴` every draw is `i64::MAX` and nothing is drawn. The draws of a seed are the same on every
/// platform: see [`Sample`].
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Poisson, Sample};
///
/// let mut rng = Xoshiro256::new(3);
/// let p = Poisson::new(4.5_f64).unwrap();
/// let mean = (0..10_000).map(|_| p.sample(&mut rng)).sum::<i64>() as f64 / 1e4;
/// assert!((mean - 4.5).abs() < 0.1);
/// let big = Poisson::new(1e15_f64).unwrap();
/// let k = big.sample(&mut rng);
/// assert!((k as f64 - 1e15).abs() < 1e9);
/// assert_eq!(Poisson::new(1e300_f64).unwrap().sample(&mut rng), i64::MAX);
/// ```
impl<T: Real> Sample for Poisson<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        sampler_d::poisson_draw(rng, self.lambda.to_f64())
    }
}
