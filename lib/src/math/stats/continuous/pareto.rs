//! The Pareto distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::expm1_of_dd;
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, sum};
use crate::math::stats::kernel_a::{Sd, ln, ln_ratio, ln1p, quot};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The Pareto distribution (of the first kind) of scale `xₘ > 0` and shape `α > 0`, on
/// `x ≥ xₘ`, with the survival function `(xₘ/x)^α` and the density `α xₘ^α/x^(α + 1)`: a power
/// law above the least value `xₘ`.
///
/// Its moments exist only up to the order `α`: see [`Moments`] below.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Moments, Pareto};
///
/// let d = Pareto::new(1.0_f64, 3.0).unwrap();
/// assert_eq!((d.sf(2.0), d.cdf(2.0)), (0.125, 0.875));
/// assert_eq!(d.pdf(2.0), 0.1875);
/// assert_eq!(d.isf(0.125), 2.0);
/// assert_eq!((d.mean(), d.variance()), (1.5, 0.75));
/// assert_eq!((d.cdf(0.5), d.pdf(0.5)), (0.0, 0.0));
/// // The upper tail and its inverse, where 1 − cdf is 0.
/// assert!((d.sf(1e100) - 1e-300).abs() < 1e-314);
/// assert!((d.isf(1e-300) - 1e100).abs() < 1e85);
/// assert!(Pareto::new(0.0_f64, 3.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pareto<T> {
    scale: T,
    shape: T,
}

impl<T: Real> Pareto<T> {
    /// The distribution of scale `scale` (its least value) and shape `shape`, or `None` unless
    /// both are positive and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Pareto;
    ///
    /// assert!(Pareto::new(1.0_f64, 2.5).is_some());
    /// assert!(Pareto::new(1.0_f64, 0.0).is_none());
    /// assert!(Pareto::new(-1.0_f64, 2.5).is_none());
    /// ```
    pub fn new(scale: T, shape: T) -> Option<Self> {
        let (m, a) = (scale.to_f64(), shape.to_f64());
        (m.is_finite() && m > 0.0 && a.is_finite() && a > 0.0).then_some(Self { scale, shape })
    }

    /// The scale `xₘ`, the least value.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Pareto;
    ///
    /// assert_eq!(Pareto::new(1.0_f64, 2.5).unwrap().scale(), 1.0);
    /// ```
    pub fn scale(&self) -> T {
        self.scale
    }

    /// The shape `α`, the exponent of the tail.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Pareto;
    ///
    /// assert_eq!(Pareto::new(1.0_f64, 2.5).unwrap().shape(), 2.5);
    /// ```
    pub fn shape(&self) -> T {
        self.shape
    }

    /// `α ln(x/xₘ)` as a double-double, for a finite `x ≥ xₘ` (`∞` where it overflows).
    #[inline]
    fn al(&self, x: f64) -> Dd {
        let (m, a) = (self.scale.to_f64(), self.shape.to_f64());
        let p = ln_ratio(x, m).mul_f64(a);
        if p.hi.is_finite() && p.lo.is_finite() {
            p
        } else {
            Dd::new(f64::INFINITY)
        }
    }

    /// The logarithm of the density, as a double-double: `ln α − ln x − α ln(x/xₘ)`.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x < self.scale.to_f64() || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        let p = self.al(x);
        if p.hi == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        ln(self.shape.to_f64()).sub(ln(x)).sub(p)
    }

    /// `xₘ e^(−l/α)` for the logarithm `l ≤ 0` of an upper tail, rounded once.
    #[inline]
    fn at(&self, l: Dd) -> f64 {
        let e = quot(l, self.shape.to_f64());
        if !e.hi.is_finite() {
            return f64::INFINITY;
        }
        exp(ln(self.scale.to_f64()).sub(e))
    }

    /// `α − n` as a double-double, exactly.
    #[inline]
    fn less(&self, n: f64) -> Dd {
        sum(self.shape.to_f64(), -n)
    }
}

impl<T: Real> Continuous<T> for Pareto<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `1 − (xₘ/x)^α`, as `−expm1(−α ln(x/xₘ))`.
    fn cdf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= self.scale.to_f64() {
            return T::ZERO;
        }
        if x == f64::INFINITY {
            return T::ONE;
        }
        let v = self.al(x).neg();
        if v.hi < -690.0 {
            // 1 − e^(−690) is 1 to the last bit.
            return T::ONE;
        }
        T::from_f64(-expm1_of_dd(v).value())
    }

    /// `(xₘ/x)^α`, as `e^(−α ln(x/xₘ))`.
    fn sf(&self, x: T) -> T {
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= self.scale.to_f64() {
            return T::ONE;
        }
        if x == f64::INFINITY {
            return T::ZERO;
        }
        T::from_f64(exp(self.al(x).neg()))
    }

    /// `xₘ (1 − p)^(−1/α)`.
    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        if p == 0.0 {
            return self.scale;
        }
        if p == 1.0 {
            return T::INFINITY;
        }
        // 1 − p is exact from 1/2 up; below, ln(1 − p) is taken from −p itself.
        let l = if p >= 0.5 {
            ln(1.0 - p)
        } else {
            ln1p(Dd::new(-p))
        };
        T::from_f64(self.at(l))
    }

    /// `xₘ q^(−1/α)`.
    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        if q == 1.0 {
            return self.scale;
        }
        if q == 0.0 {
            return T::INFINITY;
        }
        T::from_f64(self.at(ln(q)))
    }
}

/// A moment of the order `n` exists for `α > n`. Below that the mean and the variance are `∞`
/// (`α ≤ 1` and `α ≤ 2`); the skewness and the kurtosis are `∞` where the variance is finite and
/// their own moment is not (`2 < α ≤ 3` and `2 < α ≤ 4`), and NaN where the variance is not
/// finite (`α ≤ 2`).
impl<T: Real> Moments<T> for Pareto<T> {
    /// `α xₘ/(α − 1)` for `α > 1`, else `∞`.
    fn mean(&self) -> T {
        let a = self.shape.to_f64();
        if a <= 1.0 {
            return T::INFINITY;
        }
        let r = Dd::new(a).div(self.less(1.0));
        T::from_f64(Sd::of(self.scale.to_f64()).mul_dd(r).value())
    }

    /// `xₘ² α/((α − 1)²(α − 2))` for `α > 2`, else `∞`.
    fn variance(&self) -> T {
        let a = self.shape.to_f64();
        if a <= 2.0 {
            return T::INFINITY;
        }
        let m = Sd::of(self.scale.to_f64());
        let a1 = Sd::of_dd(self.less(1.0));
        let a2 = Sd::of_dd(self.less(2.0));
        T::from_f64(m.mul(m).mul(Sd::of(a)).div(a1.mul(a1).mul(a2)).value())
    }

    /// `xₘ/(α − 1) · √(α/(α − 2))` for `α > 2`, else `∞`.
    fn std_dev(&self) -> T {
        let a = self.shape.to_f64();
        if a <= 2.0 {
            return T::INFINITY;
        }
        let r = Dd::new(a).div(self.less(2.0)).sqrt();
        T::from_f64(
            Sd::of(self.scale.to_f64())
                .div(Sd::of_dd(self.less(1.0)))
                .mul_dd(r)
                .value(),
        )
    }

    /// `2(1 + α)/(α − 3) · √((α − 2)/α)` for `α > 3`; `∞` for `2 < α ≤ 3`, NaN for `α ≤ 2`.
    fn skewness(&self) -> T {
        let a = self.shape.to_f64();
        if a <= 2.0 {
            return T::NAN;
        }
        if a <= 3.0 {
            return T::INFINITY;
        }
        let r = self.less(2.0).div(Dd::new(a)).sqrt();
        T::from_f64(sum(a, 1.0).div(self.less(3.0)).mul(r).mul_f64(2.0).value())
    }

    /// `6(α³ + α² − 6α − 2)/(α(α − 3)(α − 4))` for `α > 4`; `∞` for `2 < α ≤ 4`, NaN for
    /// `α ≤ 2`.
    fn kurtosis(&self) -> T {
        let a = self.shape.to_f64();
        if a <= 2.0 {
            return T::NAN;
        }
        if a <= 4.0 {
            return T::INFINITY;
        }
        let r = if a < 1_048_576.0 {
            let d = Dd::new(a);
            let n = d.add_f64(1.0).mul(d).add_f64(-6.0).mul(d).add_f64(-2.0);
            n.div(d.mul(self.less(3.0)).mul(self.less(4.0)))
        } else {
            // In 1/α, whose powers stay in the range: 1 − 3/α and 1 − 4/α do not cancel here.
            let t = Dd::new(1.0).div(Dd::new(a));
            let n = t
                .mul_f64(-2.0)
                .add_f64(-6.0)
                .mul(t)
                .add_f64(1.0)
                .mul(t)
                .add_f64(1.0);
            let d = t
                .mul_f64(-3.0)
                .add_f64(1.0)
                .mul(t.mul_f64(-4.0).add_f64(1.0));
            n.div(d)
        };
        T::from_f64(r.mul_f64(6.0).value())
    }

    /// `ln(xₘ/α) + 1 + 1/α`.
    fn entropy(&self) -> T {
        let a = self.shape.to_f64();
        let r = Dd::new(1.0).div(Dd::new(a));
        if !r.hi.is_finite() {
            return T::INFINITY;
        }
        T::from_f64(
            ln(self.scale.to_f64())
                .sub(ln(a))
                .add(r)
                .add_f64(1.0)
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Pareto<T> {
    type Value = T;

    /// By inversion with the uniform's logarithm drawn as such: `xₘ·e^(w/α)` for a standard
    /// exponential `w` by the ziggurat, 1.03 words of the generator on average. The tail is
    /// exact, a draw is never below `xₘ`, and one beyond the range of the type is `∞` (which a
    /// small shape makes likely).
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Pareto, Sample};
    ///
    /// let d = Pareto::new(1.0_f64, 3.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x >= 1.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let xm = self.scale.to_f64();
        let t = sampler_c::exponential(rng) / self.shape.to_f64();
        T::from_f64(sampler_c::scale_exp(1.0, xm, false, t).max(xm))
    }
}
