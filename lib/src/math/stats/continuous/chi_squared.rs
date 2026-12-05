//! The chi-squared distribution.

use crate::math::random::Rng;
use crate::math::special::dd::Dd;
use crate::math::special::{Real, gamma_p_inv, gamma_q_inv};
use crate::math::stats::Sample;
use crate::math::stats::kernel::exp;
use crate::math::stats::kernel_b::{LN_2, entropy_part, gamma_ln_pdf, gamma_pq};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The chi-squared distribution of `k > 0` degrees of freedom, on `x ≥ 0`, with the density
/// `x^(k/2−1) e^(−x/2)/(2^(k/2) Γ(k/2))`: the sum of the squares of `k` standard normal
/// variables, for any positive `k`. It is the gamma distribution of shape `k/2` and rate `1/2`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{ChiSquared, Continuous, Moments};
///
/// let c = ChiSquared::new(3.0_f64).unwrap();
/// assert!((c.pdf(2.0) - 0.20755374871029735).abs() < 1e-16);
/// assert!((c.cdf(2.0) - 0.42759329552912017).abs() < 1e-15);
/// assert!((c.quantile(0.95) - 7.814727903251178).abs() < 1e-14);
/// assert_eq!((c.mean(), c.variance()), (3.0, 6.0));
/// // The upper tail and its inverse, where 1 − cdf is 0.
/// assert!((c.sf(1400.0) - 2.9456193610163087e-303).abs() < 1e-317);
/// assert!((c.isf(1e-300) - 1388.3367738546858).abs() < 1e-11);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChiSquared<T> {
    k: T,
}

impl<T: Real> ChiSquared<T> {
    /// The distribution of `k` degrees of freedom, or `None` unless `k` is positive and finite.
    pub fn new(k: T) -> Option<Self> {
        let v = k.to_f64();
        (v.is_finite() && v > 0.0).then_some(Self { k })
    }

    /// The degrees of freedom `k`.
    ///
    /// ```
    /// use a::math::stats::ChiSquared;
    ///
    /// assert_eq!(ChiSquared::new(2.5_f64).unwrap().k(), 2.5);
    /// ```
    pub fn k(&self) -> T {
        self.k
    }

    /// The shape `k/2` (the least subnormal for a `k` whose half is below it).
    #[inline]
    fn half(&self) -> f64 {
        (0.5 * self.k.to_f64()).max(f64::from_bits(1))
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        let a = self.half();
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x < 0.0 || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        if x == 0.0 {
            return if a < 1.0 {
                Dd::new(f64::INFINITY)
            } else if a == 1.0 {
                LN_2.neg()
            } else {
                Dd::new(f64::NEG_INFINITY)
            };
        }
        gamma_ln_pdf(a, x, Dd::new(0.5 * x), || LN_2.neg())
    }

    /// `(cdf, sf)` at `x`.
    #[inline]
    fn pq(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if x <= 0.0 {
            return (0.0, 1.0);
        }
        if x == f64::INFINITY {
            return (1.0, 0.0);
        }
        gamma_pq(self.half(), x, Dd::new(0.5 * x), || LN_2.neg())
    }
}

impl<T: Real> Continuous<T> for ChiSquared<T> {
    /// `∞` at 0 for fewer than two degrees of freedom.
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `P(k/2, x/2)`.
    fn cdf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).0)
    }

    /// `Q(k/2, x/2)`.
    fn sf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).1)
    }

    fn quantile(&self, p: T) -> T {
        T::from_f64(2.0 * gamma_p_inv(self.half(), p.to_f64()))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(2.0 * gamma_q_inv(self.half(), q.to_f64()))
    }
}

impl<T: Real> Moments<T> for ChiSquared<T> {
    fn mean(&self) -> T {
        self.k
    }

    /// `2k`.
    fn variance(&self) -> T {
        T::from_f64(2.0 * self.k.to_f64())
    }

    /// `√(8/k)`.
    fn skewness(&self) -> T {
        T::from_f64(Dd::new(8.0).div(Dd::new(self.k.to_f64())).sqrt().value())
    }

    /// `12/k`.
    fn kurtosis(&self) -> T {
        T::from_f64(12.0 / self.k.to_f64())
    }

    /// `k/2 + ln 2 + ln Γ(k/2) + (1 − k/2) ψ(k/2)`.
    fn entropy(&self) -> T {
        T::from_f64(entropy_part(self.half(), 1.0).add(LN_2).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for ChiSquared<T> {
    type Value = T;

    /// Twice a gamma variate of shape `k/2` (Marsaglia and Tsang): 2.1 words of the generator on
    /// average for `k ≥ 2`, 3.1 below, where a draw may be 0 as a gamma variate of a small shape
    /// may.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{ChiSquared, Sample};
    ///
    /// let d = ChiSquared::new(3.0_f64).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::gamma_scaled(rng, self.half(), 2.0, false))
    }
}
