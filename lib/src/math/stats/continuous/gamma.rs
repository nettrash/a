//! The gamma distribution.

use crate::math::random::Rng;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::ln_dd;
use crate::math::special::{Real, gamma_p_inv, gamma_q_inv};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, prod};
use crate::math::stats::kernel_b::{entropy_part, gamma_ln_pdf, gamma_pq, quotient};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The gamma distribution of shape `α > 0` and rate `β > 0`, on `x ≥ 0`, with the density
/// `β^α x^(α−1) e^(−βx)/Γ(α)`: the waiting time to the `α`-th event of a Poisson process of `β`
/// events a unit of time. Its mean is `α/β`.
///
/// [`Gamma::new`] takes the rate and [`Gamma::with_scale`] the scale `θ = 1/β`; the parameter
/// given is the one kept, and the argument is scaled by it without a rounded reciprocal (two
/// distributions compare equal when they were made of the same parameters in the same way).
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Gamma, Moments};
///
/// let g = Gamma::new(2.0_f64, 0.5).unwrap();
/// assert!((g.pdf(3.0) - 0.16734762011132237).abs() < 1e-16);
/// assert!((g.cdf(3.0) - 0.4421745996289254).abs() < 1e-15);
/// assert!((g.sf(3.0) - 0.5578254003710746).abs() < 1e-15);
/// assert!((g.quantile(0.5) - 3.3566939800333213).abs() < 1e-14);
/// assert_eq!((g.mean(), g.variance()), (4.0, 8.0));
/// // The same distribution by its scale.
/// let s = Gamma::with_scale(2.0_f64, 2.0).unwrap();
/// assert_eq!(s.pdf(3.0), g.pdf(3.0));
/// // The upper tail, where 1 − cdf is 0.
/// assert!((g.sf(200.0) - 3.757276735781044e-42).abs() < 1e-56);
/// assert!(Gamma::new(0.0_f64, 1.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gamma<T> {
    shape: T,
    /// The rate, or the scale with `by_scale`.
    param: T,
    by_scale: bool,
}

impl<T: Real> Gamma<T> {
    /// The distribution of shape `shape` and rate `rate`, or `None` unless both are positive and
    /// finite.
    pub fn new(shape: T, rate: T) -> Option<Self> {
        Self::checked(shape, rate, false)
    }

    /// The distribution of shape `shape` and scale `scale` (the reciprocal of the rate), or
    /// `None` unless both are positive and finite.
    ///
    /// ```
    /// use a::math::stats::{Gamma, Moments};
    ///
    /// let g = Gamma::with_scale(3.0_f64, 2.0).unwrap();
    /// assert_eq!((g.scale(), g.rate(), g.mean()), (2.0, 0.5, 6.0));
    /// ```
    pub fn with_scale(shape: T, scale: T) -> Option<Self> {
        Self::checked(shape, scale, true)
    }

    fn checked(shape: T, param: T, by_scale: bool) -> Option<Self> {
        let (a, p) = (shape.to_f64(), param.to_f64());
        (a.is_finite() && a > 0.0 && p.is_finite() && p > 0.0).then_some(Self {
            shape,
            param,
            by_scale,
        })
    }

    /// The shape `α`.
    ///
    /// ```
    /// use a::math::stats::Gamma;
    ///
    /// assert_eq!(Gamma::new(2.5_f64, 4.0).unwrap().shape(), 2.5);
    /// ```
    pub fn shape(&self) -> T {
        self.shape
    }

    /// The rate `β`: the parameter given to [`new`](Gamma::new), or the reciprocal of the scale
    /// given to [`with_scale`](Gamma::with_scale), rounded.
    ///
    /// ```
    /// use a::math::stats::Gamma;
    ///
    /// assert_eq!(Gamma::new(2.5_f64, 4.0).unwrap().rate(), 4.0);
    /// ```
    pub fn rate(&self) -> T {
        if self.by_scale {
            T::from_f64(1.0 / self.param.to_f64())
        } else {
            self.param
        }
    }

    /// The scale `θ = 1/β`: the parameter given to [`with_scale`](Gamma::with_scale), or the
    /// reciprocal of the rate given to [`new`](Gamma::new), rounded.
    ///
    /// ```
    /// use a::math::stats::Gamma;
    ///
    /// assert_eq!(Gamma::new(2.5_f64, 4.0).unwrap().scale(), 0.25);
    /// ```
    pub fn scale(&self) -> T {
        if self.by_scale {
            self.param
        } else {
            T::from_f64(1.0 / self.param.to_f64())
        }
    }

    /// The scaled argument `βx = x/θ` of a finite `x > 0`, as a double-double: the product
    /// exactly, the quotient to `2⁻¹⁰⁰`.
    #[inline]
    fn t(&self, x: f64) -> Dd {
        let p = self.param.to_f64();
        if self.by_scale {
            quotient(Dd::new(x), p)
        } else {
            let t = prod(p, x);
            if t.hi.is_finite() && t.lo.is_finite() {
                t
            } else {
                Dd::new(t.hi)
            }
        }
    }

    /// `ln β` as a double-double; exactly 0 for a parameter of 1.
    #[inline]
    fn ln_rate(&self) -> Dd {
        let p = self.param.to_f64();
        if p == 1.0 {
            Dd::new(0.0)
        } else if self.by_scale {
            ln_dd(p).neg()
        } else {
            ln_dd(p)
        }
    }

    /// A quantile of the standard distribution (rate 1) to this one's scale.
    #[inline]
    fn unscale(&self, v: f64) -> f64 {
        let p = self.param.to_f64();
        if self.by_scale { v * p } else { v / p }
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        let a = self.shape.to_f64();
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
                self.ln_rate()
            } else {
                Dd::new(f64::NEG_INFINITY)
            };
        }
        gamma_ln_pdf(a, x, self.t(x), || self.ln_rate())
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
        gamma_pq(self.shape.to_f64(), x, self.t(x), || self.ln_rate())
    }
}

impl<T: Real> Continuous<T> for Gamma<T> {
    /// `∞` at 0 for a shape below 1.
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `P(α, βx)`, the regularised lower incomplete gamma function.
    fn cdf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).0)
    }

    /// `Q(α, βx)`, the regularised upper incomplete gamma function.
    fn sf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).1)
    }

    fn quantile(&self, p: T) -> T {
        T::from_f64(self.unscale(gamma_p_inv(self.shape.to_f64(), p.to_f64())))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(self.unscale(gamma_q_inv(self.shape.to_f64(), q.to_f64())))
    }
}

impl<T: Real> Moments<T> for Gamma<T> {
    /// `α/β`.
    fn mean(&self) -> T {
        T::from_f64(self.unscale(self.shape.to_f64()))
    }

    /// `α/β²`.
    fn variance(&self) -> T {
        let (a, p) = (Dd::new(self.shape.to_f64()), Dd::new(self.param.to_f64()));
        T::from_f64(if self.by_scale {
            a.mul(p).mul(p).value()
        } else {
            a.div(p).div(p).value()
        })
    }

    /// `2/√α`.
    fn skewness(&self) -> T {
        T::from_f64(
            Dd::new(2.0)
                .div(Dd::new(self.shape.to_f64()).sqrt())
                .value(),
        )
    }

    /// `6/α`.
    fn kurtosis(&self) -> T {
        T::from_f64(6.0 / self.shape.to_f64())
    }

    /// `α − ln β + ln Γ(α) + (1 − α) ψ(α)`.
    fn entropy(&self) -> T {
        T::from_f64(
            entropy_part(self.shape.to_f64(), 1.0)
                .sub(self.ln_rate())
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Gamma<T> {
    type Value = T;

    /// Marsaglia and Tsang's method (2000) for a shape of 1 and more: a normal and a uniform
    /// draw for each trial, of which more than 95% are kept, 2.1 words of the generator on
    /// average. A shape `α` below 1 takes a variate `g` of shape `α + 1` and an exponential `w`
    /// (3.1 words) and gives `g·e^(−w/α)/β`, the power in the exponent, so that a draw is 0 only
    /// where it is below half the least positive float. A small shape makes that likely: 47%
    /// of the draws at `α = 10⁻³` and unit rate, 93% at `10⁻⁴`.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Gamma, Sample};
    ///
    /// let d = Gamma::new(2.5_f64, 4.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::gamma_scaled(
            rng,
            self.shape.to_f64(),
            self.param.to_f64(),
            !self.by_scale,
        ))
    }
}
