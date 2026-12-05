//! The logistic distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{exp_of_dd, exp_to_dd};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, sum};
use crate::math::stats::kernel_a::{PI2_3, Sd, affine, ln, ln1p, standard};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The logistic distribution of location `μ` and scale `s > 0`, with the distribution function
/// `1/(1 + e^(−(x − μ)/s))` and the density `e^(−z)/(s(1 + e^(−z))²)`, `z = (x − μ)/s`.
///
/// It is symmetric about its mean `μ`, with tails heavier than a normal distribution's; its
/// quantile function is the logit, `μ + s ln(p/(1 − p))`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Logistic, Moments};
///
/// let d = Logistic::new(1.0_f64, 2.0).unwrap();
/// assert_eq!((d.cdf(1.0), d.pdf(1.0)), (0.5, 0.125));
/// assert!((d.cdf(3.0) - 0.7310585786300049).abs() < 1e-15);
/// assert!((d.sf(3.0) - 0.2689414213699951).abs() < 1e-15);
/// assert!((d.quantile(0.75) - 3.1972245773362196).abs() < 1e-14);
/// assert!((d.variance() - 13.159472534785811).abs() < 1e-14);
/// // The far tails, each computed as such.
/// let s = Logistic::<f64>::standard();
/// assert!((s.sf(700.0) - 9.85967654375977e-305).abs() < 1e-319);
/// assert!((s.isf(1e-300) - 690.7755278982137).abs() < 1e-12);
/// assert!(Logistic::new(0.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Logistic<T> {
    location: T,
    scale: T,
}

impl<T: Real> Logistic<T> {
    /// The distribution of location `location` and scale `scale`, or `None` unless `location` is
    /// finite and `scale` is positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Logistic;
    ///
    /// assert!(Logistic::new(-1.0_f64, 0.5).is_some());
    /// assert!(Logistic::new(-1.0_f64, -0.5).is_none());
    /// assert!(Logistic::new(f64::NAN, 0.5).is_none());
    /// ```
    pub fn new(location: T, scale: T) -> Option<Self> {
        let (m, s) = (location.to_f64(), scale.to_f64());
        (m.is_finite() && s.is_finite() && s > 0.0).then_some(Self { location, scale })
    }

    /// The standard logistic distribution: location 0, scale 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{Continuous, Logistic};
    ///
    /// assert_eq!(Logistic::<f64>::standard().pdf(0.0), 0.25);
    /// ```
    pub fn standard() -> Self {
        Self {
            location: T::ZERO,
            scale: T::ONE,
        }
    }

    /// The location `μ`, the mean.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Logistic;
    ///
    /// assert_eq!(Logistic::new(-1.0_f64, 0.5).unwrap().location(), -1.0);
    /// ```
    pub fn location(&self) -> T {
        self.location
    }

    /// The scale `s`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Logistic;
    ///
    /// assert_eq!(Logistic::new(-1.0_f64, 0.5).unwrap().scale(), 0.5);
    /// ```
    pub fn scale(&self) -> T {
        self.scale
    }

    /// `(x − μ)/s` in double-double, for a finite `x` (`±∞` where it overflows).
    #[inline]
    fn z(&self, x: f64) -> Dd {
        standard(x, self.location.to_f64(), self.scale.to_f64())
    }

    /// `ln(1/(1 + e^(−z)))` for a finite `z`, as a double-double: `min(z, 0) − ln(1 + e^(−|z|))`.
    #[inline]
    fn ln_cdf(z: Dd) -> Dd {
        let (a, l) = parts(z);
        if z.hi > 0.0 { l.neg() } else { a.sub(l) }
    }

    /// The distribution function of the standard distribution at a double-double `z`.
    #[inline]
    fn std_cdf(z: Dd) -> f64 {
        if z.hi.is_infinite() {
            return if z.hi < 0.0 { 0.0 } else { 1.0 };
        }
        exp(Self::ln_cdf(z))
    }

    /// The logarithm of the density, as a double-double: `−|z| − 2 ln(1 + e^(−|z|)) − ln s`.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x.is_infinite() {
            return Dd::new(f64::NEG_INFINITY);
        }
        let z = self.z(x);
        if z.hi.is_infinite() {
            return Dd::new(f64::NEG_INFINITY);
        }
        let (a, l) = parts(z);
        a.sub(l.mul_f64(2.0)).sub(ln(self.scale.to_f64()))
    }
}

/// `−|z|` and `ln(1 + e^(−|z|))` of a finite double-double `z`.
#[inline]
fn parts(z: Dd) -> (Dd, Dd) {
    let a = if z.hi > 0.0 { z.neg() } else { z };
    let l = if a.hi < -80.0 {
        // ln(1 + e) is e to the last bit of a double-double beside |z|.
        Dd::new(exp_of_dd(a))
    } else {
        ln1p(exp_to_dd(a))
    };
    (a, l)
}

/// `ln(p/(1 − p))` for `0 < p < 1`, as a double-double accurate relative to its value: about
/// `1/2` from the exact `2p − 1` and `1 − p`, as `ln(1 + (2p − 1)/(1 − p))`.
#[inline]
fn logit(p: f64) -> Dd {
    const THIRD: f64 = 1.0 / 3.0;
    if p < THIRD {
        ln(p).sub(ln1p(Dd::new(-p)))
    } else if p <= 2.0 * THIRD {
        ln1p(Dd::new(2.0 * p - 1.0).div(sum(1.0, -p)))
    } else {
        let q = 1.0 - p;
        ln1p(Dd::new(-q)).sub(ln(q))
    }
}

impl<T: Real> Continuous<T> for Logistic<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `1/(1 + e^(−z))`, as `e^(min(z, 0))/(1 + e^(−|z|))`.
    fn cdf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x.is_infinite() {
            return if x < 0.0 { T::ZERO } else { T::ONE };
        }
        T::from_f64(Self::std_cdf(self.z(x)))
    }

    fn sf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x.is_infinite() {
            return if x < 0.0 { T::ONE } else { T::ZERO };
        }
        T::from_f64(Self::std_cdf(self.z(x).neg()))
    }

    /// `μ + s ln(p/(1 − p))`.
    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        if p == 0.0 || p == 1.0 {
            return if p == 0.0 { -T::INFINITY } else { T::INFINITY };
        }
        T::from_f64(affine(
            self.location.to_f64(),
            self.scale.to_f64(),
            logit(p),
        ))
    }

    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        if q == 0.0 || q == 1.0 {
            return if q == 0.0 { T::INFINITY } else { -T::INFINITY };
        }
        T::from_f64(affine(
            self.location.to_f64(),
            self.scale.to_f64(),
            logit(q).neg(),
        ))
    }
}

impl<T: Real> Moments<T> for Logistic<T> {
    fn mean(&self) -> T {
        self.location
    }

    /// `s²π²/3`.
    fn variance(&self) -> T {
        let s = Sd::of(self.scale.to_f64());
        T::from_f64(s.mul(s).mul_dd(PI2_3).value())
    }

    /// `sπ/√3`.
    fn std_dev(&self) -> T {
        T::from_f64(Sd::of(self.scale.to_f64()).mul_dd(PI2_3.sqrt()).value())
    }

    fn skewness(&self) -> T {
        T::ZERO
    }

    /// `6/5`.
    fn kurtosis(&self) -> T {
        T::from_f64(1.2)
    }

    /// `ln s + 2`.
    fn entropy(&self) -> T {
        T::from_f64(ln(self.scale.to_f64()).add_f64(2.0).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Logistic<T> {
    type Value = T;

    /// By inversion, `μ + s·ln(u/(1 − u))` for a uniform `u` in the open `(0, 1)`: one word of
    /// the generator. `u` is an odd multiple of `2⁻⁵³`, so `1 − u` is exact and a standard draw
    /// is within `±36.8`, beyond which the distribution has `2⁻⁵³` on each side.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Logistic, Sample};
    ///
    /// let d = Logistic::new(1.0_f64, 2.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let u = sampler_c::open_unit(rng.next_u64());
        T::from_f64(self.location.to_f64() + self.scale.to_f64() * sampler_c::ln(u / (1.0 - u)))
    }
}
