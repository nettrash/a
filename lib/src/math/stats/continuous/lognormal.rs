//! The log-normal distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::exp_to_dd;
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, norm_cdf, norm_isf, norm_ln_pdf, norm_quantile, prod};
use crate::math::stats::kernel_a::{HALF_LN_2PIE, expm1_small, ln, ln_of, quot};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The log-normal distribution: that of `e^Y` for a normal `Y` of mean `μ` and standard deviation
/// `σ > 0`, on `x > 0`, with the density `e^(−(ln x − μ)²/(2σ²))/(xσ√(2π))`.
///
/// `μ` and `σ` are the mean and the standard deviation of the logarithm, not of the distribution
/// itself: its mean is `e^(μ + σ²/2)` and its median `e^μ`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, LogNormal, Moments};
///
/// let d = LogNormal::new(0.5_f64, 0.75).unwrap();
/// assert!((d.pdf(2.0) - 0.25728666644678455).abs() < 1e-16);
/// assert!((d.cdf(2.0) - 0.6016150059161275).abs() < 1e-15);
/// assert!((d.sf(2.0) - 0.3983849940838725).abs() < 1e-15);
/// assert!((d.quantile(0.5) - 1.6487212707001282).abs() < 1e-15);
/// assert!((d.mean() - 2.184200810815618).abs() < 1e-15);
/// // The far tails, each computed as such.
/// let s = LogNormal::<f64>::standard();
/// assert!((s.cdf(1e-15) - 1.0505503171051645e-261).abs() < 1e-275);
/// assert!((s.sf(1e15) - 1.0505503171051618e-261).abs() < 1e-275);
/// assert!((s.isf(1e-300) - 1.2284273959249778e16).abs() < 1e3);
/// assert!(LogNormal::new(0.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogNormal<T> {
    mu: T,
    sigma: T,
}

impl<T: Real> LogNormal<T> {
    /// The distribution whose logarithm has the mean `mu` and the standard deviation `sigma`, or
    /// `None` unless `mu` is finite and `sigma` is positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::LogNormal;
    ///
    /// assert!(LogNormal::new(1.0_f64, 0.5).is_some());
    /// assert!(LogNormal::new(1.0_f64, -0.5).is_none());
    /// assert!(LogNormal::new(f64::INFINITY, 0.5).is_none());
    /// ```
    pub fn new(mu: T, sigma: T) -> Option<Self> {
        let (m, s) = (mu.to_f64(), sigma.to_f64());
        (m.is_finite() && s.is_finite() && s > 0.0).then_some(Self { mu, sigma })
    }

    /// The standard log-normal distribution: `μ = 0`, `σ = 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{Continuous, LogNormal};
    ///
    /// assert_eq!(LogNormal::<f64>::standard().cdf(1.0), 0.5);
    /// ```
    pub fn standard() -> Self {
        Self {
            mu: T::ZERO,
            sigma: T::ONE,
        }
    }

    /// The mean `μ` of the logarithm.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::LogNormal;
    ///
    /// assert_eq!(LogNormal::new(1.0_f64, 0.5).unwrap().mu(), 1.0);
    /// ```
    pub fn mu(&self) -> T {
        self.mu
    }

    /// The standard deviation `σ` of the logarithm.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::LogNormal;
    ///
    /// assert_eq!(LogNormal::new(1.0_f64, 0.5).unwrap().sigma(), 0.5);
    /// ```
    pub fn sigma(&self) -> T {
        self.sigma
    }

    /// `ln x` and `(ln x − μ)/σ` in double-double, for a finite `x > 0`.
    #[inline]
    fn z(&self, x: f64) -> (Dd, Dd) {
        let l = ln(x);
        (l, quot(l.add_f64(-self.mu.to_f64()), self.sigma.to_f64()))
    }

    /// `ln σ` as a double-double; exactly 0 for `σ = 1`.
    #[inline]
    fn ln_sigma(&self) -> Dd {
        ln(self.sigma.to_f64())
    }

    /// The logarithm of the density, as a double-double.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x <= 0.0 || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        let (l, z) = self.z(x);
        let n = norm_ln_pdf(z);
        if n.hi.is_finite() {
            n.sub(self.ln_sigma()).sub(l)
        } else {
            n
        }
    }

    /// `e^(μ + σz)` of a double-double `z`, rounded once.
    #[inline]
    fn at(&self, z: Dd) -> f64 {
        if z.hi.is_nan() {
            return f64::NAN;
        }
        if z.hi.is_infinite() {
            return if z.hi < 0.0 { 0.0 } else { f64::INFINITY };
        }
        let (mu, sigma) = (self.mu.to_f64(), self.sigma.to_f64());
        let p = z.mul_f64(sigma);
        if !(p.hi.is_finite() && p.lo.is_finite()) {
            return exp(Dd::new(mu + sigma * z.hi));
        }
        exp_sum(p, mu)
    }

    /// `σ²` as a double-double, `None` where it overflows.
    #[inline]
    fn s2(&self) -> Option<Dd> {
        let s = self.sigma.to_f64();
        let p = prod(s, s);
        (p.hi.is_finite() && p.lo.is_finite()).then_some(p)
    }

    /// The logarithm of the variance less `2μ`, `σ² + ln(e^(σ²) − 1)`, `None` where `σ²`
    /// overflows.
    #[inline]
    fn ln_variance(&self) -> Option<Dd> {
        let s2 = self.s2()?;
        let l = if s2.hi < TINY * TINY {
            // e^s − 1 = s (1 + s/2) to the square of s.
            self.ln_sigma().mul_f64(2.0).add_f64(0.5 * s2.hi)
        } else if s2.hi > 45.0 {
            s2
        } else {
            ln_of(expm1(s2))
        };
        Some(l.add(s2))
    }
}

/// `σ` below which `e^(σ²) − 1` is `σ²` to the last bit of a double-double: `2⁻⁶⁰`.
const TINY: f64 = 8.673_617_379_884_035e-19;

/// `e^(a + b)` of a finite double-double `a` and an `f64` `b` that may be infinite, rounded once:
/// `∞` or 0 where the sum is beyond the range.
#[inline]
fn exp_sum(a: Dd, b: f64) -> f64 {
    let rough = a.hi + b;
    if rough.is_nan() || rough.abs() >= 2000.0 {
        return if rough < 0.0 {
            0.0
        } else if rough.is_nan() {
            rough
        } else {
            f64::INFINITY
        };
    }
    exp(a.add_f64(b))
}

/// `e^s − 1` of a double-double `0 < s < 700`.
#[inline]
fn expm1(s: Dd) -> Dd {
    if s.hi <= 0.5 {
        expm1_small(s)
    } else {
        exp_to_dd(s).add_f64(-1.0)
    }
}

impl<T: Real> Continuous<T> for LogNormal<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `Φ((ln x − μ)/σ)`.
    fn cdf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= 0.0 {
            return T::ZERO;
        }
        if x == f64::INFINITY {
            return T::ONE;
        }
        T::from_f64(norm_cdf(self.z(x).1))
    }

    fn sf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= 0.0 {
            return T::ONE;
        }
        if x == f64::INFINITY {
            return T::ZERO;
        }
        T::from_f64(norm_cdf(self.z(x).1.neg()))
    }

    /// `e^(μ + σ Φ⁻¹(p))`.
    fn quantile(&self, p: T) -> T {
        T::from_f64(self.at(norm_quantile(p.to_f64())))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(self.at(norm_isf(q.to_f64())))
    }
}

impl<T: Real> Moments<T> for LogNormal<T> {
    /// `e^(μ + σ²/2)`.
    fn mean(&self) -> T {
        T::from_f64(match self.s2() {
            Some(s2) => exp_sum(s2.mul_f64(0.5), self.mu.to_f64()),
            None => f64::INFINITY,
        })
    }

    /// `(e^(σ²) − 1) e^(2μ + σ²)`.
    fn variance(&self) -> T {
        T::from_f64(match self.ln_variance() {
            Some(l) => exp_sum(l, 2.0 * self.mu.to_f64()),
            None => f64::INFINITY,
        })
    }

    fn std_dev(&self) -> T {
        T::from_f64(match self.ln_variance() {
            Some(l) => exp_sum(l.mul_f64(0.5), self.mu.to_f64()),
            None => f64::INFINITY,
        })
    }

    /// `(e^(σ²) + 2) √(e^(σ²) − 1)`.
    fn skewness(&self) -> T {
        let s = self.sigma.to_f64();
        if s < TINY {
            return T::from_f64(3.0 * s);
        }
        T::from_f64(match self.s2() {
            // Past 100 the factor is e^(3σ²/2) to the last bit.
            Some(s2) if s2.hi > 100.0 => exp(s2.mul_f64(1.5)),
            Some(s2) => {
                let y = expm1(s2);
                y.add_f64(3.0).mul(y.sqrt()).value()
            }
            None => f64::INFINITY,
        })
    }

    /// `e^(4σ²) + 2e^(3σ²) + 3e^(2σ²) − 6`, as the polynomial `y⁴ + 6y³ + 15y² + 16y` of
    /// `y = e^(σ²) − 1`, whose terms are all positive.
    fn kurtosis(&self) -> T {
        let s = self.sigma.to_f64();
        if s < TINY {
            return T::from_f64((4.0 * s) * (4.0 * s));
        }
        T::from_f64(match self.s2() {
            Some(s2) if s2.hi > 100.0 => exp(s2.mul_f64(4.0)),
            Some(s2) => {
                let y = expm1(s2);
                y.add_f64(6.0)
                    .mul(y)
                    .add_f64(15.0)
                    .mul(y)
                    .add_f64(16.0)
                    .mul(y)
                    .value()
            }
            None => f64::INFINITY,
        })
    }

    /// `μ + ln(σ√(2πe))`.
    fn entropy(&self) -> T {
        T::from_f64(
            HALF_LN_2PIE
                .add(self.ln_sigma())
                .add_f64(self.mu.to_f64())
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for LogNormal<T> {
    type Value = T;

    /// `e^(μ + σz)` for a standard normal `z` by the ziggurat: 1.02 words of the generator on
    /// average. The exponential is the samplers' own, the same on every platform and within one
    /// unit in the last place. A draw beyond the range of the type is 0 or `∞`.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{LogNormal, Sample};
    ///
    /// let d = LogNormal::new(0.5_f64, 0.75).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::exp(
            self.mu.to_f64() + self.sigma.to_f64() * sampler_c::normal(rng),
        ))
    }
}
