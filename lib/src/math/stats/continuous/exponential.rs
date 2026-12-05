//! The exponential distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{expm1_of_dd, ln_1p_of_dd, ln_dd};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, prod};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The exponential distribution of rate `λ > 0`, on `x ≥ 0`, with the density `λ e^(−λx)`: the
/// waiting time of a Poisson process of `λ` events a unit of time. Its mean is `1/λ`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Exponential, Moments};
///
/// let e = Exponential::new(0.5_f64).unwrap();
/// assert!((e.cdf(2.0) - 0.6321205588285577).abs() < 1e-16);
/// assert!((e.sf(2.0) - 0.36787944117144233).abs() < 1e-16);
/// assert!((e.quantile(0.5) - 1.3862943611198906).abs() < 1e-15);
/// assert_eq!((e.mean(), e.variance()), (2.0, 4.0));
/// // The upper tail and its inverse, where 1 − cdf is 0.
/// assert!((e.sf(1400.0) - 9.859676543759770e-305).abs() < 1e-319);
/// assert!((e.isf(1e-300) - 1381.5510557964274).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exponential<T> {
    rate: T,
}

impl<T: Real> Exponential<T> {
    /// The distribution of rate `rate`, or `None` unless it is positive and finite.
    pub fn new(rate: T) -> Option<Self> {
        let r = rate.to_f64();
        (r.is_finite() && r > 0.0).then_some(Self { rate })
    }

    /// The rate `λ`.
    pub fn rate(&self) -> T {
        self.rate
    }

    /// `λx` as a double-double, for a finite `x ≥ 0` (rounded, the product would carry its error
    /// into the tail times `λx`).
    #[inline]
    fn lx(&self, x: f64) -> Dd {
        let p = prod(self.rate.to_f64(), x);
        if p.hi.is_finite() && p.lo.is_finite() {
            p
        } else {
            Dd::new(p.hi)
        }
    }

    /// `ln λ` as a double-double; exactly 0 for the rate 1.
    #[inline]
    fn ln_rate(&self) -> Dd {
        let r = self.rate.to_f64();
        if r == 1.0 { Dd::new(0.0) } else { ln_dd(r) }
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x < 0.0 || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        let p = self.lx(x);
        if p.hi == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        self.ln_rate().sub(p)
    }
}

impl<T: Real> Continuous<T> for Exponential<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `1 − e^(−λx)`, as `−expm1(−λx)` of the double-double product.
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
        let v = self.lx(x).neg();
        if v.hi < -700.0 {
            // 1 − e^(−700) is 1 to the last bit.
            return T::ONE;
        }
        T::from_f64(-expm1_of_dd(v).value())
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
        T::from_f64(exp(self.lx(x).neg()))
    }

    /// `−ln(1 − p)/λ`.
    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        if p == 1.0 {
            return T::INFINITY;
        }
        // 1 − p is exact from 1/2 up; below, ln(1 − p) is taken from −p itself.
        let l = if p >= 0.5 {
            ln_dd(1.0 - p)
        } else {
            ln_1p_of_dd(Dd::new(-p))
        };
        T::from_f64(l.neg().div(Dd::new(self.rate.to_f64())).value())
    }

    /// `−ln(q)/λ`.
    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        if q == 0.0 {
            return T::INFINITY;
        }
        if q == 1.0 {
            return T::ZERO;
        }
        T::from_f64(ln_dd(q).neg().div(Dd::new(self.rate.to_f64())).value())
    }
}

impl<T: Real> Moments<T> for Exponential<T> {
    /// `1/λ`.
    fn mean(&self) -> T {
        T::from_f64(1.0 / self.rate.to_f64())
    }

    /// `1/λ²`.
    fn variance(&self) -> T {
        let r = Dd::new(1.0).div(Dd::new(self.rate.to_f64()));
        T::from_f64(r.mul(r).value())
    }

    fn std_dev(&self) -> T {
        self.mean()
    }

    fn skewness(&self) -> T {
        T::TWO
    }

    fn kurtosis(&self) -> T {
        T::from_f64(6.0)
    }

    /// `1 − ln λ`.
    fn entropy(&self) -> T {
        T::from_f64(Dd::new(1.0).sub(self.ln_rate()).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Exponential<T> {
    type Value = T;

    /// `w/λ` for a standard exponential `w` by the ziggurat of 256 layers (Marsaglia and Tsang),
    /// whose tail is exact: one word of the generator 97.7% of the time, 1.03 on average. An
    /// `f64` draw is positive.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Exponential, Sample};
    ///
    /// let d = Exponential::new(0.5_f64).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::exponential(rng) / self.rate.to_f64())
    }
}
