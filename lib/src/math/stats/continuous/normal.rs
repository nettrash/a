//! The normal distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::ln_dd;
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, norm_cdf, norm_isf, norm_ln_pdf, norm_quantile};
use crate::math::stats::kernel_a::{affine, standard};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The normal (Gaussian) distribution of mean `μ` and standard deviation `σ > 0`, with the
/// density `e^(−(x − μ)²/(2σ²))/(σ√(2π))`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Moments, Normal};
///
/// let n = Normal::new(1.0_f64, 2.0).unwrap();
/// assert_eq!(n.cdf(1.0), 0.5);
/// assert!((n.pdf(1.0) - 0.19947114020071635).abs() < 1e-16);
/// assert!((n.quantile(0.8413447460685429) - 3.0).abs() < 1e-14);
/// assert_eq!((n.mean(), n.variance()), (1.0, 4.0));
/// // The far tails, each computed as such.
/// let z = Normal::<f64>::standard();
/// assert!((z.cdf(-37.0) - 5.725571222524577e-300).abs() < 1e-314);
/// assert!((z.sf(37.0) - 5.725571222524577e-300).abs() < 1e-314);
/// assert!((z.isf(1e-300) - 37.0470962993612).abs() < 1e-13);
/// assert!(Normal::new(0.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normal<T> {
    mu: T,
    sigma: T,
}

impl<T: Real> Normal<T> {
    /// The distribution of mean `mu` and standard deviation `sigma`, or `None` unless `mu` is
    /// finite and `sigma` is positive and finite.
    pub fn new(mu: T, sigma: T) -> Option<Self> {
        let (m, s) = (mu.to_f64(), sigma.to_f64());
        (m.is_finite() && s.is_finite() && s > 0.0).then_some(Self { mu, sigma })
    }

    /// The standard normal distribution: mean 0, standard deviation 1.
    pub fn standard() -> Self {
        Self {
            mu: T::ZERO,
            sigma: T::ONE,
        }
    }

    /// The mean `μ`.
    pub fn mu(&self) -> T {
        self.mu
    }

    /// The standard deviation `σ`.
    pub fn sigma(&self) -> T {
        self.sigma
    }

    /// `(x − μ)/σ` in double-double, or the limit for an infinite `x`.
    #[inline]
    fn z(&self, x: f64) -> Dd {
        if x.is_finite() {
            standard(x, self.mu.to_f64(), self.sigma.to_f64())
        } else {
            Dd::new(x)
        }
    }

    /// `μ + σz` rounded once: `±∞` where it overflows or `z` is infinite, NaN for a NaN `z`.
    #[inline]
    fn at(&self, z: Dd) -> f64 {
        if z.hi.is_finite() {
            affine(self.mu.to_f64(), self.sigma.to_f64(), z)
        } else {
            z.hi
        }
    }

    /// `ln σ` as a double-double; exactly 0 for the standard distribution.
    #[inline]
    fn ln_sigma(&self) -> Dd {
        let s = self.sigma.to_f64();
        if s == 1.0 { Dd::new(0.0) } else { ln_dd(s) }
    }

    /// The logarithm of the density, as a double-double.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_infinite() {
            return Dd::new(f64::NEG_INFINITY);
        }
        let l = norm_ln_pdf(self.z(x));
        if l.hi.is_finite() {
            l.sub(self.ln_sigma())
        } else {
            l
        }
    }
}

impl<T: Real> Continuous<T> for Normal<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    fn cdf(&self, x: T) -> T {
        T::from_f64(norm_cdf(self.z(x.to_f64())))
    }

    fn sf(&self, x: T) -> T {
        T::from_f64(norm_cdf(self.z(x.to_f64()).neg()))
    }

    fn quantile(&self, p: T) -> T {
        T::from_f64(self.at(norm_quantile(p.to_f64())))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(self.at(norm_isf(q.to_f64())))
    }
}

impl<T: Real> Moments<T> for Normal<T> {
    fn mean(&self) -> T {
        self.mu
    }

    fn variance(&self) -> T {
        self.sigma * self.sigma
    }

    fn std_dev(&self) -> T {
        self.sigma
    }

    fn skewness(&self) -> T {
        T::ZERO
    }

    fn kurtosis(&self) -> T {
        T::ZERO
    }

    /// `ln(σ√(2πe))`.
    fn entropy(&self) -> T {
        /// `ln(2πe)/2`.
        const HALF_LN_2PIE: Dd = Dd {
            hi: 1.418_938_533_204_672_7,
            lo: 7.223_936_088_184_323e-17,
        };
        T::from_f64(HALF_LN_2PIE.add(self.ln_sigma()).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Normal<T> {
    type Value = T;

    /// `μ + σz` for a standard normal `z` by the ziggurat of 256 layers (Marsaglia and Tsang, with
    /// Doornik's corrections and the exact tail): one word of the generator 98.5% of the time,
    /// 1.02 on average.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Normal, Sample};
    ///
    /// let d = Normal::new(100.0_f64, 15.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(self.mu.to_f64() + self.sigma.to_f64() * sampler_c::normal(rng))
    }
}
