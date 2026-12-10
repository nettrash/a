//! Student's t distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::{Dd, two_prod};
use crate::math::special::gamma::kernels::{
    beta_inc_inv_pair, expm1_of_dd, lbeta_dd, ln_1p_of_dd, ln_dd,
};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, norm_cdf, norm_isf, norm_ln_pdf, sum};
use crate::math::stats::kernel_b::{
    LN_PI, PLAIN, TINY, VAST, beta_ratio_pair, beta_root_ln, entropy_part, entropy_part_of_dd,
    quotient,
};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// `2⁴⁴`: from this many degrees of freedom on, the distribution function is the normal one of
/// a deviate (see `deviate`).
const NORMAL: f64 = 17_592_186_044_416.0;

/// Student's t distribution of `ν > 0` degrees of freedom, with the density
/// `Γ((ν + 1)/2)/(√(νπ) Γ(ν/2)) · (1 + x²/ν)^(−(ν+1)/2)`: the ratio of a standard normal variable
/// to the root of an independent chi-squared one over its `ν` degrees of freedom, for any
/// positive `ν`. `ν = 1` is the Cauchy distribution, and `ν → ∞` the normal one.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Moments, StudentT};
///
/// let t = StudentT::new(5.0_f64).unwrap();
/// assert_eq!(t.cdf(0.0), 0.5);
/// assert!((t.pdf(1.0) - 0.21967979735098057).abs() < 1e-16);
/// assert!((t.cdf(2.0) - 0.9490302605850708).abs() < 1e-15);
/// assert!((t.quantile(0.975) - 2.5705818356363148).abs() < 1e-14);
/// assert_eq!(t.cdf(-2.0), t.sf(2.0));
/// assert!((t.variance() - 5.0 / 3.0).abs() < 1e-15);
/// // The upper tail, where 1 − cdf is 0.
/// assert!((t.sf(1e60) - 9.490167245562363e-300).abs() < 1e-314);
/// // No mean for the Cauchy distribution.
/// assert!(StudentT::new(1.0_f64).unwrap().mean().is_nan());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentT<T> {
    nu: T,
}

impl<T: Real> StudentT<T> {
    /// The distribution of `nu` degrees of freedom, or `None` unless `nu` is positive and finite.
    pub fn new(nu: T) -> Option<Self> {
        let v = nu.to_f64();
        (v.is_finite() && v > 0.0).then_some(Self { nu })
    }

    /// The degrees of freedom `ν`.
    ///
    /// ```
    /// use a::math::stats::StudentT;
    ///
    /// assert_eq!(StudentT::new(2.5_f64).unwrap().nu(), 2.5);
    /// ```
    pub fn nu(&self) -> T {
        self.nu
    }

    /// `ν/2` (the least subnormal for a `ν` whose half is below it).
    #[inline]
    fn half(&self) -> f64 {
        (0.5 * self.nu.to_f64()).max(f64::from_bits(1))
    }

    /// `x²/ν` for a finite `x`, as a double-double: the square exactly, where it is in range.
    #[inline]
    fn q(&self, x: f64) -> Dd {
        let nu = self.nu.to_f64();
        let a = x.abs();
        if a < 1e150 {
            let (h, l) = two_prod(a, a);
            quotient(Dd { hi: h, lo: l }, nu)
        } else {
            Dd::new(a / nu * a)
        }
    }

    /// `ln(x²/ν)` as a double-double, for a finite `x ≠ 0`.
    #[inline]
    fn ln_q(&self, x: f64) -> Dd {
        ln_dd(x.abs()).mul_f64(2.0).sub(ln_dd(self.nu.to_f64()))
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        let nu = self.nu.to_f64();
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x.is_infinite() {
            return Dd::new(f64::NEG_INFINITY);
        }
        if nu >= PLAIN {
            return norm_ln_pdf(Dd::new(x));
        }
        let h = self.half();
        // ln(1 + x²/ν): of the ratio itself, or its own logarithm where it has overflowed.
        let q = self.q(x);
        let l = if q.hi > VAST {
            self.ln_q(x)
        } else {
            ln_1p_of_dd(q)
        };
        // −ln B(1/2, ν/2) − ln(ν)/2 − (ν + 1)/2 · ln(1 + x²/ν).
        lbeta_dd(0.5, h)
            .add(ln_dd(nu).mul_f64(0.5))
            .add(l.mul(sum(h, 0.5)))
            .neg()
    }

    /// The normal deviate of `|x|` for `ν ≥ 2⁴⁴`: the `z ≥ 0` with `P(X > |x|) = Φ(−z)` to
    /// `2⁻⁶²`, `z² = (ν − 1/2) ln(1 + x²/ν)`.
    ///
    /// It is the leading term of the incomplete beta function's expansion in incomplete gamma
    /// functions for a large first parameter (DiDonato and Morris's BGRAT):
    /// `I_w(a, 1/2) = Q(1/2, u)(1 + O(u²/a²))` with `u = −(a − 1/4) ln w`, and
    /// `Q(1/2, u) = erfc(√u)`.
    #[inline]
    fn deviate(&self, x: f64) -> Dd {
        let nu = self.nu.to_f64();
        if nu >= PLAIN {
            return Dd::new(x.abs());
        }
        ln_1p_of_dd(self.q(x)).mul(sum(nu, -0.5)).sqrt()
    }

    /// `(P(X > |x|), P(X ≤ |x|))` for a finite `x ≠ 0`: half the incomplete beta function
    /// `I_(ν/(ν+x²))(ν/2, 1/2)`, and a half more than half its complement.
    #[inline]
    fn tails(&self, x: f64) -> (f64, f64) {
        let nu = self.nu.to_f64();
        if nu >= NORMAL {
            let z = self.deviate(x);
            return (norm_cdf(z.neg()), norm_cdf(z));
        }
        // With r = x²/ν: I_(r/(1+r))(1/2, ν/2) is the probability of |X| ≤ |x|.
        let (i, ic) = beta_ratio_pair(0.5, self.half(), self.q(x), || self.ln_q(x));
        (ic.mul_f64(0.5).value(), i.mul_f64(0.5).add_f64(0.5).value())
    }

    /// `(cdf, sf)` at `x`.
    #[inline]
    fn pq(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (x, x);
        }
        if x == 0.0 {
            return (0.5, 0.5);
        }
        if x.is_infinite() {
            return if x < 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
        }
        let (small, big) = self.tails(x);
        if x < 0.0 { (small, big) } else { (big, small) }
    }

    /// The `x ≥ 0` with `P(X > x) = u`, for `0 < u ≤ 1/2`.
    #[inline]
    fn root(&self, u: f64) -> f64 {
        let nu = self.nu.to_f64();
        if nu >= PLAIN {
            return norm_isf(u).value();
        }
        if nu >= NORMAL {
            // The inverse of `deviate`: x² = ν (e^(z²/(ν − 1/2)) − 1).
            let z = norm_isf(u);
            if !z.hi.is_finite() {
                return z.hi;
            }
            return expm1_of_dd(z.mul(z).div(sum(nu, -0.5)))
                .mul_f64(nu)
                .sqrt()
                .value();
        }
        // I_w(ν/2, 1/2) = 2u at w = ν/(ν + x²): x = √(ν(1 − w)/w), the smaller of w and 1 − w the
        // inverse's own variable.
        let (w, v) = beta_inc_inv_pair(self.half(), 0.5, 2.0 * u, false);
        if v == 0.0 || w.is_nan() {
            return v;
        }
        if w < TINY {
            // The root is below the normal range while x is not: from its logarithm, x² = ν/w.
            let lw = beta_root_ln(self.half(), 0.5, 2.0 * u, false, false);
            return exp(ln_dd(nu).sub(lw).mul_f64(0.5));
        }
        let r = v / w;
        if (TINY..=VAST).contains(&r) && (TINY..=VAST).contains(&nu) {
            Dd::new(v).div(Dd::new(w)).mul_f64(nu).sqrt().value()
        } else {
            v.sqrt() / w.sqrt() * nu.sqrt()
        }
    }
}

impl<T: Real> Continuous<T> for StudentT<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    fn cdf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).0)
    }

    /// `cdf(−x)`, to the bit.
    fn sf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).1)
    }

    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        T::from_f64(if !(0.0..=1.0).contains(&p) {
            f64::NAN
        } else if p == 0.0 {
            f64::NEG_INFINITY
        } else if p == 1.0 {
            f64::INFINITY
        } else if p <= 0.5 {
            -self.root(p)
        } else {
            // 1 − p is exact from 1/2 up.
            self.root(1.0 - p)
        })
    }

    /// `−quantile(q)`, to the bit.
    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        T::from_f64(if !(0.0..=1.0).contains(&q) {
            f64::NAN
        } else if q == 0.0 {
            f64::INFINITY
        } else if q == 1.0 {
            f64::NEG_INFINITY
        } else if q <= 0.5 {
            self.root(q)
        } else {
            -self.root(1.0 - q)
        })
    }
}

impl<T: Real> Moments<T> for StudentT<T> {
    /// 0 for `ν > 1`; NaN for `ν ≤ 1`, where there is no mean.
    fn mean(&self) -> T {
        if self.nu.to_f64() > 1.0 {
            T::ZERO
        } else {
            T::NAN
        }
    }

    /// `ν/(ν − 2)` for `ν > 2`; `∞` for `1 < ν ≤ 2`; NaN for `ν ≤ 1`.
    fn variance(&self) -> T {
        let nu = self.nu.to_f64();
        T::from_f64(if nu > 2.0 {
            Dd::new(nu).div(sum(nu, -2.0)).value()
        } else if nu > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        })
    }

    /// 0 for `ν > 3`; NaN for `ν ≤ 3`.
    fn skewness(&self) -> T {
        if self.nu.to_f64() > 3.0 {
            T::ZERO
        } else {
            T::NAN
        }
    }

    /// `6/(ν − 4)` for `ν > 4`; `∞` for `2 < ν ≤ 4`; NaN for `ν ≤ 2`.
    fn kurtosis(&self) -> T {
        let nu = self.nu.to_f64();
        T::from_f64(if nu > 4.0 {
            Dd::new(6.0).div(sum(nu, -4.0)).value()
        } else if nu > 2.0 {
            f64::INFINITY
        } else {
            f64::NAN
        })
    }

    /// `(ν + 1)/2 · (ψ((ν + 1)/2) − ψ(ν/2)) + ln(√ν B(ν/2, 1/2))`.
    fn entropy(&self) -> T {
        let nu = self.nu.to_f64();
        if nu >= PLAIN {
            // The normal distribution's, (1 + ln 2π)/2.
            return T::from_f64(1.418_938_533_204_672_7);
        }
        let h = self.half();
        // E₋½(ν/2) − E₀(ν/2 + 1/2) + 1/2 + ln(νπ)/2, in the terms of `entropy_part`.
        T::from_f64(
            entropy_part(h, -0.5)
                .sub(entropy_part_of_dd(sum(h, 0.5), 0.0))
                .add_f64(0.5)
                .add(ln_dd(nu).add(LN_PI).mul_f64(0.5))
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for StudentT<T> {
    type Value = T;

    /// `z/√(g/h)` for a standard normal `z` (the ziggurat) and a gamma variate `g` of shape
    /// `h = ν/2` (Marsaglia and Tsang), drawn in that order: 3.1 words of the generator on
    /// average for `ν ≥ 2`, 4.2 below, where the root is taken in the exponent and a draw is
    /// infinite only where it is beyond the range (which a small `ν` makes likely).
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Sample, StudentT};
    ///
    /// let d = StudentT::new(3.0_f64).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        T::from_f64(sampler_c::student_t(rng, self.half()))
    }
}
