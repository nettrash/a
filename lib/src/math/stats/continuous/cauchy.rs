//! The Cauchy distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::stats::Sample;
use crate::math::stats::kernel::exp;
use crate::math::stats::kernel_a::{
    FRAC_1_PI, LN_2, LN_4PI, LN_PI, Sd, atan, centred, ln, ln_of, ln1p, sin_cos_pi,
};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The Cauchy (Lorentz) distribution of location `x₀` and scale `γ > 0`, with the density
/// `1/(πγ(1 + ((x − x₀)/γ)²))`.
///
/// `x₀` is its median and its mode, and `γ` half the width of the density at half its height.
/// Its tails are so heavy that it has no mean: the moments are NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Cauchy, Continuous, Moments};
///
/// let c = Cauchy::new(1.0_f64, 2.0).unwrap();
/// assert_eq!(c.cdf(1.0), 0.5);
/// assert_eq!((c.cdf(3.0), c.sf(3.0)), (0.75, 0.25));
/// assert!((c.pdf(1.0) - 0.15915494309189535).abs() < 1e-16);
/// assert!((c.quantile(0.75) - 3.0).abs() < 1e-15);
/// assert!(c.mean().is_nan());
/// // The far tails, each computed as such.
/// let s = Cauchy::<f64>::standard();
/// assert!((s.sf(1e300) - 3.1830988618379065e-301).abs() < 1e-316);
/// assert!((s.isf(1e-300) - 3.1830988618379066e299).abs() < 1e284);
/// assert!(Cauchy::new(0.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cauchy<T> {
    location: T,
    scale: T,
}

/// The exponent from which `z` is so large that `atan(1/z)` is `1/z` and `1 + z²` is `z²` to the
/// last bit of a double-double.
const FAR: i32 = 60;

impl<T: Real> Cauchy<T> {
    /// The distribution of location `location` and scale `scale`, or `None` unless `location` is
    /// finite and `scale` is positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Cauchy;
    ///
    /// assert!(Cauchy::new(-1.0_f64, 0.5).is_some());
    /// assert!(Cauchy::new(-1.0_f64, 0.0).is_none());
    /// assert!(Cauchy::new(f64::NAN, 0.5).is_none());
    /// ```
    pub fn new(location: T, scale: T) -> Option<Self> {
        let (m, s) = (location.to_f64(), scale.to_f64());
        (m.is_finite() && s.is_finite() && s > 0.0).then_some(Self { location, scale })
    }

    /// The standard Cauchy distribution: location 0, scale 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{Cauchy, Continuous};
    ///
    /// assert_eq!(Cauchy::<f64>::standard().cdf(1.0), 0.75);
    /// ```
    pub fn standard() -> Self {
        Self {
            location: T::ZERO,
            scale: T::ONE,
        }
    }

    /// The location `x₀`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Cauchy;
    ///
    /// assert_eq!(Cauchy::new(-1.0_f64, 0.5).unwrap().location(), -1.0);
    /// ```
    pub fn location(&self) -> T {
        self.location
    }

    /// The scale `γ`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Cauchy;
    ///
    /// assert_eq!(Cauchy::new(-1.0_f64, 0.5).unwrap().scale(), 0.5);
    /// ```
    pub fn scale(&self) -> T {
        self.scale
    }

    /// `(x − x₀)/γ` with a separate exponent, for a finite `x`; `None` at `x = x₀`.
    #[inline]
    fn z(&self, x: f64) -> Option<Sd> {
        centred(x, self.location.to_f64(), self.scale.to_f64())
    }

    /// The logarithm of the density, as a double-double: `−ln π − ln γ − ln(1 + z²)`.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x.is_infinite() {
            return Dd::new(f64::NEG_INFINITY);
        }
        let l = match self.z(x) {
            None => Dd::new(0.0),
            // 1 + z² is z² to the last bit.
            Some(z) if z.e >= FAR => ln_of(if z.m.hi < 0.0 { z.m.neg() } else { z.m })
                .add(LN_2.mul_f64(z.e as f64))
                .mul_f64(2.0),
            Some(z) if z.e <= -FAR => Dd::new(0.0),
            Some(z) => {
                let z = z.to_dd();
                ln1p(z.mul(z))
            }
        };
        LN_PI.add(ln(self.scale.to_f64())).add(l).neg()
    }

    /// `P(Z > s)` of the standard distribution, `1/2 − atan(s)/π`, for `s = ±z`: the lower tail
    /// of `x` at `−z`, the upper one at `z`.
    #[inline]
    fn tail(&self, x: f64, upper: bool) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return if (x > 0.0) == upper { 0.0 } else { 1.0 };
        }
        let Some(z) = self.z(x) else {
            return 0.5;
        };
        let s = if upper { z } else { z.neg() };
        let positive = s.m.hi > 0.0;
        // The tail at |s|, then its complement for a negative s.
        let a = Sd {
            m: if positive { s.m } else { s.m.neg() },
            e: s.e,
        };
        if a.e >= FAR {
            // atan(1/a) is 1/a to the last bit: the quotient may be below the range of a
            // double-double with its exponent, and is rounded once.
            let t = Sd { m: FRAC_1_PI, e: 0 }.div(a);
            return if positive { t.value() } else { 1.0 };
        }
        let a = if a.e <= -FAR {
            Dd::new(a.value())
        } else {
            a.to_dd()
        };
        if a.hi >= 1.0 {
            let t = atan(Dd::new(1.0).div(a)).mul(FRAC_1_PI);
            if positive {
                t.value()
            } else {
                Dd::new(1.0).sub(t).value()
            }
        } else {
            let t = atan(a).mul(FRAC_1_PI);
            if positive {
                Dd::new(0.5).sub(t).value()
            } else {
                t.add_f64(0.5).value()
            }
        }
    }

    /// `x₀ ± γ tan(π(u − 1/2))`, the sign that of `sign`: the quantile at `u`, and the inverse
    /// survival function with the other sign.
    #[inline]
    fn at(&self, u: f64, sign: f64) -> f64 {
        if !(0.0..=1.0).contains(&u) {
            return f64::NAN;
        }
        if u == 0.0 || u == 1.0 {
            return if u == 0.0 {
                -sign * f64::INFINITY
            } else {
                sign * f64::INFINITY
            };
        }
        // tan(π(u − 1/2)): −cot(πu) below 1/4 and cot(π(1 − u)) above 3/4, each from the exact
        // distance to the end.
        let (v, flip) = if u < 0.25 {
            (u, -1.0)
        } else if u > 0.75 {
            (1.0 - u, 1.0)
        } else {
            (u - 0.5, 0.0)
        };
        let (t, flip) = if flip == 0.0 {
            if v == 0.0 {
                return self.location.to_f64();
            }
            let (s, c) = sin_cos_pi(v);
            (Sd::of_dd(s.div(c)), 1.0)
        } else if v < 1e-18 {
            // cot(πv) is 1/(πv) to the last bit, and may be beyond the range.
            (Sd { m: FRAC_1_PI, e: 0 }.div(Sd::of(v)), flip)
        } else {
            let (s, c) = sin_cos_pi(v);
            (Sd::of_dd(c.div(s)), flip)
        };
        let t = Sd::of(self.scale.to_f64()).mul(t);
        let t = if sign * flip < 0.0 { t.neg() } else { t };
        t.offset(self.location.to_f64())
    }
}

impl<T: Real> Continuous<T> for Cauchy<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `1/2 + atan((x − x₀)/γ)/π`, as `atan(γ/(x₀ − x))/π` in the lower tail.
    fn cdf(&self, x: T) -> T {
        T::from_f64(self.tail(x.to_f64(), false))
    }

    fn sf(&self, x: T) -> T {
        T::from_f64(self.tail(x.to_f64(), true))
    }

    /// `x₀ + γ tan(π(p − 1/2))`.
    fn quantile(&self, p: T) -> T {
        T::from_f64(self.at(p.to_f64(), 1.0))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(self.at(q.to_f64(), -1.0))
    }
}

/// The moments of a Cauchy distribution do not exist: each is NaN. Its entropy is `ln(4πγ)`.
impl<T: Real> Moments<T> for Cauchy<T> {
    /// NaN: the integral of `x f(x)` does not converge.
    fn mean(&self) -> T {
        T::NAN
    }

    /// NaN.
    fn variance(&self) -> T {
        T::NAN
    }

    /// NaN.
    fn std_dev(&self) -> T {
        T::NAN
    }

    /// NaN.
    fn skewness(&self) -> T {
        T::NAN
    }

    /// NaN.
    fn kurtosis(&self) -> T {
        T::NAN
    }

    /// `ln(4πγ)`.
    fn entropy(&self) -> T {
        T::from_f64(LN_4PI.add(ln(self.scale.to_f64())).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Cauchy<T> {
    type Value = T;

    /// `x₀ + γ·z₁/z₂` for two standard normal draws (the ziggurat), whose quotient is a standard
    /// Cauchy variate: 2.05 words of the generator on average, and no tangent. Neither draw is
    /// 0, so the quotient is finite.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Cauchy, Sample};
    ///
    /// let d = Cauchy::new(3.0_f64, 2.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let a = sampler_c::normal(rng);
        let b = sampler_c::normal(rng);
        T::from_f64(self.location.to_f64() + self.scale.to_f64() * (a / b))
    }
}
