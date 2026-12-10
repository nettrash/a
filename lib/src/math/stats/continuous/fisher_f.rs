//! Fisher's F distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{beta_inc_inv_pair, ln_1p_of_dd, ln_dd};
use crate::math::stats::Sample;
use crate::math::stats::kernel::{exp, prod, sum};
use crate::math::stats::kernel_b::{
    TINY, VAST, beta_ratio_ln_prefix, beta_ratio_pair, beta_root_ln, entropy_part,
    entropy_part_of_dd, quotient,
};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// Fisher's F distribution of `d₁ > 0` and `d₂ > 0` degrees of freedom, on `x ≥ 0`, with the
/// density `√((d₁x)^d₁ d₂^d₂/(d₁x + d₂)^(d₁+d₂))/(x B(d₁/2, d₂/2))`: the ratio of two independent
/// chi-squared variables, each over its degrees of freedom.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, FisherF, Moments};
///
/// let f = FisherF::new(5.0_f64, 2.0).unwrap();
/// assert!((f.pdf(1.0) - 0.3080008216940658).abs() < 1e-15);
/// assert!((f.cdf(1.0) - 0.4312011503716921).abs() < 1e-15);
/// assert!((f.sf(1.0) - 0.5687988496283079).abs() < 1e-15);
/// assert!((f.quantile(0.95) - 19.296409652017233).abs() < 1e-13);
/// assert!((FisherF::new(3.0_f64, 5.0).unwrap().mean() - 5.0 / 3.0).abs() < 1e-15);
/// // The mean is infinite for d₂ ≤ 2.
/// assert_eq!(f.mean(), f64::INFINITY);
/// // The upper tail, where 1 − cdf is 0.
/// assert!((f.sf(1e30) - 1e-30).abs() < 1e-44);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherF<T> {
    d1: T,
    d2: T,
}

impl<T: Real> FisherF<T> {
    /// The distribution of `d1` and `d2` degrees of freedom, or `None` unless both are positive
    /// and finite.
    pub fn new(d1: T, d2: T) -> Option<Self> {
        let (x, y) = (d1.to_f64(), d2.to_f64());
        (x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0).then_some(Self { d1, d2 })
    }

    /// The degrees of freedom of the numerator, `d₁`.
    ///
    /// ```
    /// use a::math::stats::FisherF;
    ///
    /// assert_eq!(FisherF::new(5.0_f64, 2.0).unwrap().d1(), 5.0);
    /// ```
    pub fn d1(&self) -> T {
        self.d1
    }

    /// The degrees of freedom of the denominator, `d₂`.
    ///
    /// ```
    /// use a::math::stats::FisherF;
    ///
    /// assert_eq!(FisherF::new(5.0_f64, 2.0).unwrap().d2(), 2.0);
    /// ```
    pub fn d2(&self) -> T {
        self.d2
    }

    /// The parameters `(d₁/2, d₂/2)` of the incomplete beta function.
    #[inline]
    fn halves(&self) -> (f64, f64) {
        let least = f64::from_bits(1);
        (
            (0.5 * self.d1.to_f64()).max(least),
            (0.5 * self.d2.to_f64()).max(least),
        )
    }

    /// `d₁x/d₂` for a finite `x > 0`, as a double-double: the product exactly, then the quotient.
    #[inline]
    fn ratio(&self, x: f64) -> Dd {
        let (d1, d2) = (self.d1.to_f64(), self.d2.to_f64());
        let p = prod(d1, x);
        if p.hi.is_finite() && p.hi >= TINY {
            quotient(p, d2)
        } else {
            Dd::new(d1 / d2 * x)
        }
    }

    /// `ln(d₁x/d₂)` as a double-double, for a finite `x > 0`.
    #[inline]
    fn ln_ratio(&self, x: f64) -> Dd {
        ln_dd(self.d1.to_f64())
            .add(ln_dd(x))
            .sub(ln_dd(self.d2.to_f64()))
    }

    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        let (a, b) = self.halves();
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x < 0.0 || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        if x == 0.0 {
            return Dd::new(if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                0.0
            } else {
                f64::NEG_INFINITY
            });
        }
        let r = self.ratio(x);
        if a == 1.0 && r.hi <= VAST {
            // d₁ = 2: the density is (1 + r)^(−(1 + d₂/2)), with no power of x left.
            return ln_1p_of_dd(r).mul(sum(b, 1.0)).neg();
        }
        // x^a y^b/B(a, b) at x = r/(1 + r), over the argument.
        beta_ratio_ln_prefix(a, b, r, || self.ln_ratio(x)).sub(ln_dd(x))
    }

    /// `(cdf, sf)` at `x`.
    #[inline]
    fn pq(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (x, x);
        }
        if x <= 0.0 {
            return (0.0, 1.0);
        }
        if x == f64::INFINITY {
            return (1.0, 0.0);
        }
        let (a, b) = self.halves();
        let (i, ic) = beta_ratio_pair(a, b, self.ratio(x), || self.ln_ratio(x));
        (i.value(), ic.value())
    }

    /// The argument of the root `(w, 1 − w)` of the incomplete beta function:
    /// `d₂w/(d₁(1 − w))`.
    #[inline]
    fn of_root(&self, (w, v): (f64, f64), t: f64, upper: bool) -> f64 {
        let (d1, d2) = (self.d1.to_f64(), self.d2.to_f64());
        if w.is_nan() || t == 0.0 || t == 1.0 {
            // (The ends of the support.)
            return if w.is_nan() || w == 0.0 {
                w
            } else {
                f64::INFINITY
            };
        }
        if w < TINY || v < TINY {
            // The root, or its complement, is below the normal range while the argument need not
            // be: from its logarithm, d₂w/d₁ or d₂/(d₁(1 − w)).
            let (a, b) = self.halves();
            let scale = ln_dd(d2).sub(ln_dd(d1));
            return exp(if w < TINY {
                scale.add(beta_root_ln(a, b, t, upper, false))
            } else {
                scale.sub(beta_root_ln(a, b, t, upper, true))
            });
        }
        let (r, s) = (w / v, d2 / d1);
        let ok = |t: f64| (TINY..=VAST).contains(&t);
        if ok(r) && ok(s) && ok(r * s) && ok(d1) && ok(d2) {
            Dd::new(w)
                .div(Dd::new(v))
                .mul(Dd::new(d2).div(Dd::new(d1)))
                .value()
        } else {
            r * s
        }
    }
}

impl<T: Real> Continuous<T> for FisherF<T> {
    /// `∞` at 0 for `d₁ < 2`.
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `I_w(d₁/2, d₂/2)` at `w = d₁x/(d₁x + d₂)`.
    fn cdf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).0)
    }

    /// `I_(1−w)(d₂/2, d₁/2)`.
    fn sf(&self, x: T) -> T {
        T::from_f64(self.pq(x.to_f64()).1)
    }

    fn quantile(&self, p: T) -> T {
        let (a, b) = self.halves();
        let p = p.to_f64();
        T::from_f64(self.of_root(beta_inc_inv_pair(a, b, p, false), p, false))
    }

    fn isf(&self, q: T) -> T {
        let (a, b) = self.halves();
        let q = q.to_f64();
        T::from_f64(self.of_root(beta_inc_inv_pair(a, b, q, true), q, true))
    }
}

impl<T: Real> Moments<T> for FisherF<T> {
    /// `d₂/(d₂ − 2)` for `d₂ > 2`; `∞` for `d₂ ≤ 2`.
    fn mean(&self) -> T {
        let d2 = self.d2.to_f64();
        T::from_f64(if d2 > 2.0 {
            Dd::new(d2).div(sum(d2, -2.0)).value()
        } else {
            f64::INFINITY
        })
    }

    /// `2d₂²(d₁ + d₂ − 2)/(d₁(d₂ − 2)²(d₂ − 4))` for `d₂ > 4`; `∞` for `2 < d₂ ≤ 4`; NaN for
    /// `d₂ ≤ 2`, where the mean is infinite.
    fn variance(&self) -> T {
        let (d1, d2) = (self.d1.to_f64(), self.d2.to_f64());
        if d2 <= 2.0 {
            return T::NAN;
        }
        if d2 <= 4.0 {
            return T::INFINITY;
        }
        let m = Dd::new(d2).div(sum(d2, -2.0));
        T::from_f64(
            m.mul(m)
                .mul_f64(2.0)
                .mul(sum(d1, d2).add_f64(-2.0).div(Dd::new(d1)))
                .div(sum(d2, -4.0))
                .value(),
        )
    }

    /// `(2d₁ + d₂ − 2)√(8(d₂ − 4))/((d₂ − 6)√(d₁(d₁ + d₂ − 2)))` for `d₂ > 6`; `∞` for
    /// `4 < d₂ ≤ 6`; NaN for `d₂ ≤ 4`, where the variance is not finite.
    fn skewness(&self) -> T {
        let (d1, d2) = (self.d1.to_f64(), self.d2.to_f64());
        if d2 <= 4.0 {
            return T::NAN;
        }
        if d2 <= 6.0 {
            return T::INFINITY;
        }
        let s = sum(d1, d2).add_f64(-2.0);
        let root = sum(d2, -4.0).mul_f64(8.0).div(Dd::new(d1)).div(s).sqrt();
        T::from_f64(
            sum(2.0 * d1, d2)
                .add_f64(-2.0)
                .div(sum(d2, -6.0))
                .mul(root)
                .value(),
        )
    }

    /// `12(d₁(5d₂ − 22)(d₁ + d₂ − 2) + (d₂ − 4)(d₂ − 2)²)/(d₁(d₂ − 6)(d₂ − 8)(d₁ + d₂ − 2))` for
    /// `d₂ > 8`; `∞` for `6 < d₂ ≤ 8`; NaN for `d₂ ≤ 6`.
    fn kurtosis(&self) -> T {
        let (d1, d2) = (self.d1.to_f64(), self.d2.to_f64());
        if d2 <= 6.0 {
            return T::NAN;
        }
        if d2 <= 8.0 {
            return T::INFINITY;
        }
        let s = sum(d1, d2).add_f64(-2.0);
        let den = sum(d2, -6.0).mul(sum(d2, -8.0));
        // (5d₂ − 22)/den + (d₂ − 4)(d₂ − 2)²/(d₁ den (d₁ + d₂ − 2)), each quotient apart.
        let first = prod(5.0, d2).add_f64(-22.0).div(den);
        let m = sum(d2, -2.0);
        let second = sum(d2, -4.0).div(den).mul(m.div(Dd::new(d1))).mul(m.div(s));
        T::from_f64(first.add(second).mul_f64(12.0).value())
    }

    /// `ln Γ(d₁/2) + ln Γ(d₂/2) − ln Γ((d₁ + d₂)/2) + (1 − d₁/2) ψ(d₁/2) − (1 + d₂/2) ψ(d₂/2)
    /// + ((d₁ + d₂)/2) ψ((d₁ + d₂)/2) + ln(d₂/d₁)`.
    fn entropy(&self) -> T {
        let (a, b) = self.halves();
        // E₁(d₁/2) + E₋₁(d₂/2) − E₀((d₁ + d₂)/2) + ln(d₂/d₁), in the terms of `entropy_part`.
        T::from_f64(
            entropy_part(a, 1.0)
                .add(entropy_part(b, -1.0))
                .sub(entropy_part_of_dd(sum(a, b), 0.0))
                .add(ln_dd(self.d2.to_f64()).sub(ln_dd(self.d1.to_f64())))
                .value(),
        )
    }
}

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for FisherF<T> {
    type Value = T;

    /// `(x/h₁)/(y/h₂)` of gamma variates of the shapes `h₁ = d₁/2` and `h₂ = d₂/2` (Marsaglia and
    /// Tsang), drawn in that order: about 4.2 words of the generator on average, an exponential
    /// draw more for each shape below 1, where the quotient is taken through `ln(x/y)` and is 0
    /// or infinite only where the draw is beyond the range.
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{FisherF, Sample};
    ///
    /// let d = FisherF::new(5.0_f64, 2.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let (h1, h2) = self.halves();
        T::from_f64(sampler_c::fisher_f(rng, h1, h2))
    }
}
