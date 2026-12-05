//! The continuous uniform distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::{Dd, two_prod};
use crate::math::special::gamma::kernels::ln_dd;
use crate::math::stats::kernel::sum;
use crate::math::stats::{Continuous, Moments, Sample};

/// The uniform distribution on `[a, b]`, `a < b`, with the density `1/(b − a)`.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Continuous, Moments, Sample, Uniform};
///
/// let u = Uniform::new(2.0_f64, 6.0).unwrap();
/// assert_eq!((u.pdf(3.0), u.pdf(7.0)), (0.25, 0.0));
/// assert_eq!((u.cdf(3.0), u.sf(3.0)), (0.25, 0.75));
/// assert_eq!(u.quantile(0.5), 4.0);
/// assert_eq!(u.mean(), 4.0);
/// let x = u.sample(&mut Xoshiro256::new(1));
/// assert!((2.0..=6.0).contains(&x));
/// assert!(Uniform::new(1.0_f64, 1.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uniform<T> {
    a: T,
    b: T,
}

impl<T: Real> Uniform<T> {
    /// The distribution on `[a, b]`, or `None` unless `a < b`, both are finite and `b − a` is
    /// finite in `T`.
    pub fn new(a: T, b: T) -> Option<Self> {
        let (x, y) = (a.to_f64(), b.to_f64());
        let width = T::from_f64(y - x).to_f64();
        (x.is_finite() && y.is_finite() && x < y && width.is_finite()).then_some(Self { a, b })
    }

    /// The standard uniform distribution, on `[0, 1]`.
    pub fn standard() -> Self {
        Self {
            a: T::ZERO,
            b: T::ONE,
        }
    }

    /// The lower end `a`.
    pub fn a(&self) -> T {
        self.a
    }

    /// The upper end `b`.
    pub fn b(&self) -> T {
        self.b
    }

    #[inline]
    fn ends(&self) -> (f64, f64) {
        (self.a.to_f64(), self.b.to_f64())
    }

    /// `(hi − lo)/(b − a)` for `a ≤ lo ≤ hi ≤ b`: both differences in double-double.
    #[inline]
    fn ratio(&self, lo: f64, hi: f64) -> f64 {
        let (a, b) = self.ends();
        sum(hi, -lo).div(sum(b, -a)).value()
    }

    /// `a + p(b − a)`, the difference and the product in double-double, kept within `[a, b]`.
    #[inline]
    fn at(&self, p: f64) -> f64 {
        let (a, b) = self.ends();
        sum(b, -a).mul_f64(p).add_f64(a).value().clamp(a, b)
    }

    /// [`at`](Self::at) for a draw: the same value but for the last place now and then, by
    /// operations whose results are those of IEEE 754 on every platform. The product of the low
    /// part is never fused, and ends below `2⁻⁴⁰⁰` are scaled up by `2⁵¹²` first, so that the
    /// error of the product is no subnormal number (which a fused and a split product round
    /// differently).
    #[inline]
    fn draw(&self, u: f64) -> f64 {
        const TINY: f64 = 3.872_591_914_849_318_3e-121; // 2^-400
        const UP: f64 = 1.340_780_792_994_259_7e154; // 2^512
        const DOWN: f64 = 7.458_340_731_200_207e-155; // 2^-512
        let (a, b) = self.ends();
        let (a, b, back) = if a.abs() < TINY && b.abs() < TINY {
            (a * UP, b * UP, DOWN)
        } else {
            (a, b, 1.0)
        };
        let d = sum(b, -a);
        let (p, e) = two_prod(d.hi, u);
        let lo = d.lo * u + e;
        Dd { hi: p, lo }.add_f64(a).value().clamp(a, b) * back
    }

    /// `b − q(b − a)`, likewise.
    #[inline]
    fn down_from_b(&self, q: f64) -> f64 {
        let (a, b) = self.ends();
        sum(b, -a).mul_f64(-q).add_f64(b).value().clamp(a, b)
    }
}

impl<T: Real> Continuous<T> for Uniform<T> {
    fn pdf(&self, x: T) -> T {
        let (a, b) = self.ends();
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x < a || x > b {
            return T::ZERO;
        }
        T::from_f64(Dd::new(1.0).div(sum(b, -a)).value())
    }

    fn ln_pdf(&self, x: T) -> T {
        let (a, b) = self.ends();
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x < a || x > b {
            return T::from_f64(f64::NEG_INFINITY);
        }
        T::from_f64(-ln_width(a, b))
    }

    fn cdf(&self, x: T) -> T {
        let (a, b) = self.ends();
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= a {
            return T::ZERO;
        }
        if x >= b {
            return T::ONE;
        }
        T::from_f64(self.ratio(a, x))
    }

    fn sf(&self, x: T) -> T {
        let (a, b) = self.ends();
        let x = x.to_f64();
        if x.is_nan() {
            return T::NAN;
        }
        if x <= a {
            return T::ONE;
        }
        if x >= b {
            return T::ZERO;
        }
        T::from_f64(self.ratio(x, b))
    }

    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        T::from_f64(self.at(p))
    }

    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        T::from_f64(self.down_from_b(q))
    }
}

/// `ln(b − a)`, the difference in double-double.
#[inline]
fn ln_width(a: f64, b: f64) -> f64 {
    let w = sum(b, -a);
    ln_dd(w.hi).add_f64(w.lo / w.hi).value()
}

impl<T: Real> Moments<T> for Uniform<T> {
    fn mean(&self) -> T {
        let (a, b) = self.ends();
        T::from_f64(0.5 * a + 0.5 * b)
    }

    /// `(b − a)²/12`.
    fn variance(&self) -> T {
        let (a, b) = self.ends();
        let w = sum(b, -a);
        T::from_f64(w.mul(w).mul_f64(1.0 / 12.0).value())
    }

    /// `(b − a)/√12`.
    fn std_dev(&self) -> T {
        let (a, b) = self.ends();
        T::from_f64(sum(b, -a).mul_f64(0.288_675_134_594_812_9).value())
    }

    fn skewness(&self) -> T {
        T::ZERO
    }

    /// `−6/5`.
    fn kurtosis(&self) -> T {
        T::from_f64(-1.2)
    }

    /// `ln(b − a)`.
    fn entropy(&self) -> T {
        let (a, b) = self.ends();
        T::from_f64(ln_width(a, b))
    }
}

impl<T: Real> Sample for Uniform<T> {
    type Value = T;

    /// `a + u(b − a)` of a uniform `u` in `[0, 1)` on the grid of `2⁻⁵³`, rounded once: the ends
    /// can both be reached, `b` by the rounding.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(self.draw(rng.f64()))
    }
}
