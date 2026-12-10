//! The beta distribution.

use crate::math::random::Rng;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{lbeta_dd, ln_beta_density, ln_dd};
use crate::math::special::{Real, beta_inc, beta_inc_c, beta_inc_c_inv, beta_inc_inv};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, sum};
use crate::math::stats::kernel_b::{PLAIN, entropy_part, entropy_part_of_dd};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The beta distribution of shapes `a > 0` and `b > 0`, on `0 ≤ x ≤ 1`, with the density
/// `x^(a−1) (1 − x)^(b−1)/B(a, b)`. Its mean is `a/(a + b)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Beta, Continuous, Moments};
///
/// let d = Beta::new(2.0_f64, 3.0).unwrap();
/// assert!((d.pdf(0.25) - 1.6875).abs() < 1e-15);
/// assert!((d.cdf(0.25) - 0.26171875).abs() < 1e-16);
/// assert!((d.sf(0.25) - 0.73828125).abs() < 1e-16);
/// assert!((d.quantile(0.26171875) - 0.25).abs() < 1e-16);
/// assert_eq!(d.mean(), 0.4);
/// assert!((d.variance() - 0.04).abs() < 1e-17);
/// // The upper tail beside 1, where 1 − cdf has few digits left.
/// assert!((d.sf(1.0 - 1e-9) - 3.999999657616832e-27).abs() < 1e-41);
/// assert!(Beta::new(1.0_f64, 0.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beta<T> {
    a: T,
    b: T,
}

impl<T: Real> Beta<T> {
    /// The distribution of shapes `a` and `b`, or `None` unless both are positive and finite.
    pub fn new(a: T, b: T) -> Option<Self> {
        let (x, y) = (a.to_f64(), b.to_f64());
        (x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0).then_some(Self { a, b })
    }

    /// The first shape `a`.
    ///
    /// ```
    /// use a::math::stats::Beta;
    ///
    /// assert_eq!(Beta::new(2.0_f64, 3.0).unwrap().a(), 2.0);
    /// ```
    pub fn a(&self) -> T {
        self.a
    }

    /// The second shape `b`.
    ///
    /// ```
    /// use a::math::stats::Beta;
    ///
    /// assert_eq!(Beta::new(2.0_f64, 3.0).unwrap().b(), 3.0);
    /// ```
    pub fn b(&self) -> T {
        self.b
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if !(0.0..=1.0).contains(&x) {
            return Dd::new(f64::NEG_INFINITY);
        }
        if x == 0.0 || x == 1.0 {
            // The end's own shape decides: a density of b at 0 for a = 1, of a at 1 for b = 1.
            let (own, other) = if x == 0.0 { (a, b) } else { (b, a) };
            return if own < 1.0 {
                Dd::new(f64::INFINITY)
            } else if own == 1.0 {
                ln_dd(other)
            } else {
                Dd::new(f64::NEG_INFINITY)
            };
        }
        let y = sum(1.0, -x);
        if a.max(b) >= PLAIN {
            // Beyond the kernel's parameters: the plain sum of the logarithms.
            return ln_dd(x)
                .mul(sum(a, -1.0))
                .add(ln_dd(y.hi).mul(sum(b, -1.0)))
                .sub(lbeta_dd(a, b));
        }
        ln_beta_density(a, b, Dd::new(x), y)
    }
}

impl<T: Real> Continuous<T> for Beta<T> {
    /// `∞` at 0 for `a < 1` and at 1 for `b < 1`.
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `I_x(a, b)`, the regularised incomplete beta function.
    fn cdf(&self, x: T) -> T {
        let x = x.to_f64();
        T::from_f64(if x.is_nan() {
            x
        } else {
            beta_inc(self.a.to_f64(), self.b.to_f64(), x.clamp(0.0, 1.0))
        })
    }

    /// `1 − I_x(a, b) = I_(1−x)(b, a)`.
    fn sf(&self, x: T) -> T {
        let x = x.to_f64();
        T::from_f64(if x.is_nan() {
            x
        } else {
            beta_inc_c(self.a.to_f64(), self.b.to_f64(), x.clamp(0.0, 1.0))
        })
    }

    fn quantile(&self, p: T) -> T {
        T::from_f64(beta_inc_inv(self.a.to_f64(), self.b.to_f64(), p.to_f64()))
    }

    fn isf(&self, q: T) -> T {
        T::from_f64(beta_inc_c_inv(self.a.to_f64(), self.b.to_f64(), q.to_f64()))
    }
}

impl<T: Real> Moments<T> for Beta<T> {
    /// `a/(a + b)`.
    fn mean(&self) -> T {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        T::from_f64(Dd::new(a).div(sum(a, b)).value())
    }

    /// `ab/((a + b)²(a + b + 1))`.
    fn variance(&self) -> T {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        let c = sum(a, b);
        T::from_f64(
            Dd::new(a)
                .div(c)
                .mul(Dd::new(b).div(c))
                .div(c.add_f64(1.0))
                .value(),
        )
    }

    /// `2(b − a)√(a + b + 1)/((a + b + 2)√(ab))`.
    fn skewness(&self) -> T {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        let c = sum(a, b);
        let root = c.add_f64(1.0).div(Dd::new(a)).div(Dd::new(b)).sqrt();
        T::from_f64(
            sum(b, -a)
                .mul_f64(2.0)
                .div(c.add_f64(2.0))
                .mul(root)
                .value(),
        )
    }

    /// `6((a − b)²(a + b + 1) − ab(a + b + 2))/(ab(a + b + 2)(a + b + 3))`.
    fn kurtosis(&self) -> T {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        let c = sum(a, b);
        let d = sum(a, -b);
        // (a − b)²(c + 1)/(ab) − (c + 2), each factor apart (the products may overflow).
        let n = d
            .div(Dd::new(a))
            .mul(d.div(Dd::new(b)))
            .mul(c.add_f64(1.0))
            .sub(c.add_f64(2.0));
        T::from_f64(
            n.mul_f64(6.0)
                .div(c.add_f64(2.0))
                .div(c.add_f64(3.0))
                .value(),
        )
    }

    /// `ln B(a, b) − (a − 1) ψ(a) − (b − 1) ψ(b) + (a + b − 2) ψ(a + b)`; never positive, and 0
    /// for the uniform distribution `a = b = 1`.
    fn entropy(&self) -> T {
        let (a, b) = (self.a.to_f64(), self.b.to_f64());
        T::from_f64(
            entropy_part(a, 1.0)
                .add(entropy_part(b, 1.0))
                .sub(entropy_part_of_dd(sum(a, b), 2.0))
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Beta<T> {
    type Value = T;

    /// `x/(x + y)` of gamma variates of the shapes `a` and `b` (Marsaglia and Tsang), drawn in
    /// that order: about 4.1 words of the generator on average, an exponential draw more for
    /// each shape below 1. With a shape below 1 the quotient is taken through `ln(x/y)`, in
    /// which the powers `u^(1/a)` are sums: two variates that both underflow never give `0/0`,
    /// and a draw beside 0 keeps its digits down to the subnormals. A draw rounds to 0 or to 1
    /// as often as the distribution has mass within half a unit in the last place of them, and
    /// for two small shapes nearly all do: the distribution is then close to a coin's.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Beta, Sample};
    ///
    /// let d = Beta::new(2.0_f64, 3.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!((0.0..=1.0).contains(&x));
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::beta(rng, self.a.to_f64(), self.b.to_f64()))
    }
}
