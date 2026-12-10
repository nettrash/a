//! The Laplace distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::expm1_of_dd;
use crate::math::stats::Sample;
use crate::math::stats::kernel::exp;
use crate::math::stats::kernel_a::{LN_2, Sd, affine, ln, ln1p, standard};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The Laplace (double exponential) distribution of location `μ` and scale `b > 0`, with the
/// density `e^(−|x − μ|/b)/(2b)`: two exponential distributions back to back at `μ`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Laplace, Moments};
///
/// let d = Laplace::new(1.0_f64, 2.0).unwrap();
/// assert_eq!((d.cdf(1.0), d.pdf(1.0)), (0.5, 0.25));
/// assert!((d.cdf(3.0) - 0.8160602794142788).abs() < 1e-15);
/// assert!((d.sf(3.0) - 0.18393972058572117).abs() < 1e-16);
/// assert!((d.quantile(0.75) - 2.386294361119891).abs() < 1e-15);
/// assert_eq!((d.mean(), d.variance()), (1.0, 8.0));
/// // The far tails, each computed as such.
/// let s = Laplace::<f64>::standard();
/// assert!((s.sf(700.0) - 4.929838271879885e-305).abs() < 1e-319);
/// assert!((s.isf(1e-300) - 690.0823807176538).abs() < 1e-12);
/// assert!(Laplace::new(0.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Laplace<T> {
    location: T,
    scale: T,
}

impl<T: Real> Laplace<T> {
    /// The distribution of location `location` and scale `scale`, or `None` unless `location` is
    /// finite and `scale` is positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Laplace;
    ///
    /// assert!(Laplace::new(-1.0_f64, 0.5).is_some());
    /// assert!(Laplace::new(-1.0_f64, -0.5).is_none());
    /// assert!(Laplace::new(f64::NAN, 0.5).is_none());
    /// ```
    pub fn new(location: T, scale: T) -> Option<Self> {
        let (m, s) = (location.to_f64(), scale.to_f64());
        (m.is_finite() && s.is_finite() && s > 0.0).then_some(Self { location, scale })
    }

    /// The standard Laplace distribution: location 0, scale 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{Continuous, Laplace};
    ///
    /// assert_eq!(Laplace::<f64>::standard().pdf(0.0), 0.5);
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
    /// use a::math::stats::Laplace;
    ///
    /// assert_eq!(Laplace::new(-1.0_f64, 0.5).unwrap().location(), -1.0);
    /// ```
    pub fn location(&self) -> T {
        self.location
    }

    /// The scale `b`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Laplace;
    ///
    /// assert_eq!(Laplace::new(-1.0_f64, 0.5).unwrap().scale(), 0.5);
    /// ```
    pub fn scale(&self) -> T {
        self.scale
    }

    /// `(x − μ)/b` in double-double, for a finite `x` (`±∞` where it overflows).
    #[inline]
    fn z(&self, x: f64) -> Dd {
        standard(x, self.location.to_f64(), self.scale.to_f64())
    }

    /// `ln b` as a double-double.
    #[inline]
    fn ln_scale(&self) -> Dd {
        ln(self.scale.to_f64())
    }

    /// The logarithm of the density, as a double-double: `−|z| − ln 2 − ln b`.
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
        let a = if z.hi > 0.0 { z.neg() } else { z };
        a.sub(LN_2).sub(self.ln_scale())
    }

    /// `μ ± b ln(2u)` for `0 < u ≤ 1/2`, the sign that of `sign`.
    #[inline]
    fn at(&self, u: f64, sign: f64) -> f64 {
        // From 1/4 on the logarithm is taken of 1 + (2u − 1), the difference exact.
        let l = if u < 0.25 {
            ln(2.0 * u)
        } else {
            ln1p(Dd::new(2.0 * u - 1.0))
        };
        affine(self.location.to_f64(), sign * self.scale.to_f64(), l)
    }
}

/// The distribution function of the standard distribution at a double-double `z`: `e^z/2` below
/// 0, `1 − e^(−z)/2` above.
#[inline]
fn std_cdf(z: Dd) -> f64 {
    if z.hi.is_infinite() {
        return if z.hi < 0.0 { 0.0 } else { 1.0 };
    }
    if z.hi <= 0.0 {
        return exp(z.sub(LN_2));
    }
    let v = z.neg().sub(LN_2);
    if v.hi < -690.0 {
        // 1 − e^(−690) is 1 to the last bit.
        return 1.0;
    }
    -expm1_of_dd(v).value()
}

impl<T: Real> Continuous<T> for Laplace<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `e^z/2` for `z = (x − μ)/b ≤ 0`, `1 − e^(−z)/2` above.
    fn cdf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x.is_infinite() {
            return if x < 0.0 { T::ZERO } else { T::ONE };
        }
        T::from_f64(std_cdf(self.z(x)))
    }

    fn sf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x.is_infinite() {
            return if x < 0.0 { T::ONE } else { T::ZERO };
        }
        T::from_f64(std_cdf(self.z(x).neg()))
    }

    /// `μ + b ln(2p)` up to `p = 1/2`, `μ − b ln(2(1 − p))` above.
    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        if p == 0.0 || p == 1.0 {
            return if p == 0.0 { -T::INFINITY } else { T::INFINITY };
        }
        T::from_f64(if p <= 0.5 {
            self.at(p, 1.0)
        } else {
            self.at(1.0 - p, -1.0)
        })
    }

    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        if q == 0.0 || q == 1.0 {
            return if q == 0.0 { T::INFINITY } else { -T::INFINITY };
        }
        T::from_f64(if q <= 0.5 {
            self.at(q, -1.0)
        } else {
            self.at(1.0 - q, 1.0)
        })
    }
}

/// `√2`.
const SQRT_2: Dd = Dd {
    hi: core::f64::consts::SQRT_2,
    lo: -9.667_293_313_452_913e-17,
};

impl<T: Real> Moments<T> for Laplace<T> {
    fn mean(&self) -> T {
        self.location
    }

    /// `2b²`.
    fn variance(&self) -> T {
        let b = Sd::of(self.scale.to_f64());
        T::from_f64(b.mul(b).mul_dd(Dd::new(2.0)).value())
    }

    /// `b√2`.
    fn std_dev(&self) -> T {
        T::from_f64(Sd::of(self.scale.to_f64()).mul_dd(SQRT_2).value())
    }

    fn skewness(&self) -> T {
        T::ZERO
    }

    fn kurtosis(&self) -> T {
        T::from_f64(3.0)
    }

    /// `1 + ln(2b)`.
    fn entropy(&self) -> T {
        T::from_f64(self.ln_scale().add(LN_2).add_f64(1.0).value())
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Laplace<T> {
    type Value = T;

    /// `μ ± b·w` for a standard exponential `w` by the ziggurat, the sign from a bit of the same
    /// word that the ziggurat does not use: one word of the generator 97.7% of the time, 1.03 on
    /// average, and both tails exact.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Laplace, Sample};
    ///
    /// let d = Laplace::new(1.0_f64, 2.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let w = rng.next_u64();
        let e = sampler_c::exponential_from(rng, w);
        let e = if (w >> 8) & 1 == 1 { -e } else { e };
        T::from_f64(self.location.to_f64() + self.scale.to_f64() * e)
    }
}
