//! The Weibull distribution.

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::{exp_of_dd, exp_to_dd, expm1_of_dd};
use crate::math::stats::Sample;
use crate::math::stats::kernel::exp;
use crate::math::stats::kernel_a::{
    EULER, expm1_small, ln, ln_gamma_1p, ln_of, ln_ratio, ln1p, quot, series,
};
use crate::math::stats::sampler_c;
use crate::math::stats::{Continuous, Moments};

/// The Weibull distribution of shape `k > 0` and scale `λ > 0`, on `x ≥ 0`, with the survival
/// function `e^(−(x/λ)^k)` and the density `(k/λ)(x/λ)^(k − 1) e^(−(x/λ)^k)`.
///
/// The time to a failure whose rate grows as a power of the time: falling for `k < 1`, constant
/// for `k = 1` (the exponential distribution of rate `1/λ`), rising for `k > 1` (`k = 2` is the
/// Rayleigh distribution).
///
/// # Examples
///
/// ```
/// use a::math::stats::{Continuous, Moments, Weibull};
///
/// let d = Weibull::new(2.0_f64, 3.0).unwrap();
/// assert!((d.sf(3.0) - 0.36787944117144233).abs() < 1e-16);
/// assert!((d.cdf(3.0) - 0.6321205588285577).abs() < 1e-16);
/// assert!((d.pdf(3.0) - 0.24525296078096154).abs() < 1e-16);
/// assert!((d.quantile(0.5) - 2.4976638334730934).abs() < 1e-15);
/// assert!((d.mean() - 2.658680776358274).abs() < 1e-15);
/// // The upper tail and its inverse, where 1 − cdf is 0.
/// assert!((d.sf(78.0) - 2.6117417612840555e-294).abs() < 1e-308);
/// assert!((d.isf(1e-300) - 78.84782654635399).abs() < 1e-13);
/// assert!(Weibull::new(0.0_f64, 3.0).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weibull<T> {
    shape: T,
    scale: T,
}

/// The logarithm of `(x/λ)^k` below which `e^(−(x/λ)^k)` is 1 and `1 − e^(−(x/λ)^k)` is
/// `(x/λ)^k` to the last bit of a double-double.
const SMALL: f64 = -75.0;

/// The shape below which every moment is beyond the range of an `f64` whatever the scale.
const NO_MOMENTS: f64 = 1e-3;

/// The shape from which the moments are taken from their series in `1/k`.
const SERIES: f64 = 64.0;

impl<T: Real> Weibull<T> {
    /// The distribution of shape `shape` and scale `scale`, or `None` unless both are positive
    /// and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Weibull;
    ///
    /// assert!(Weibull::new(1.5_f64, 2.0).is_some());
    /// assert!(Weibull::new(1.5_f64, 0.0).is_none());
    /// assert!(Weibull::new(-1.5_f64, 2.0).is_none());
    /// ```
    pub fn new(shape: T, scale: T) -> Option<Self> {
        let (k, l) = (shape.to_f64(), scale.to_f64());
        (k.is_finite() && k > 0.0 && l.is_finite() && l > 0.0).then_some(Self { shape, scale })
    }

    /// The shape `k`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Weibull;
    ///
    /// assert_eq!(Weibull::new(1.5_f64, 2.0).unwrap().shape(), 1.5);
    /// ```
    pub fn shape(&self) -> T {
        self.shape
    }

    /// The scale `λ`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Weibull;
    ///
    /// assert_eq!(Weibull::new(1.5_f64, 2.0).unwrap().scale(), 2.0);
    /// ```
    pub fn scale(&self) -> T {
        self.scale
    }

    /// `k ln(x/λ)`, the logarithm of `(x/λ)^k`, as a double-double, for a finite `x > 0`
    /// (`±∞` where it overflows).
    #[inline]
    fn w(&self, x: f64) -> Dd {
        let (k, l) = (self.shape.to_f64(), self.scale.to_f64());
        let r = ln_ratio(x, l);
        let p = r.mul_f64(k);
        if p.hi.is_finite() && p.lo.is_finite() {
            p
        } else {
            Dd::new(k * r.hi)
        }
    }

    /// The logarithm of the density, as a double-double: `ln k − ln x + w − e^w`, with
    /// `w = k ln(x/λ)`.
    #[inline]
    fn ln_pdf_dd(&self, x: f64) -> Dd {
        if x.is_nan() {
            return Dd::new(f64::NAN);
        }
        if x < 0.0 || x == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        let k = self.shape.to_f64();
        if x == 0.0 {
            // The density at the end of the support: ∞, 1/λ or 0.
            return if k < 1.0 {
                Dd::new(f64::INFINITY)
            } else if k == 1.0 {
                ln(self.scale.to_f64()).neg()
            } else {
                Dd::new(f64::NEG_INFINITY)
            };
        }
        let w = self.w(x);
        if w.hi.is_infinite() {
            // (x/λ)^k is 0, with a density that is 0 (k > 1) or ∞, or it is ∞.
            return Dd::new(if w.hi < 0.0 && k < 1.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            });
        }
        // (x/λ)^k: rounded where it is far below or above the other terms.
        let t = if w.hi < SMALL || w.hi >= 700.0 {
            Dd::new(exp_of_dd(w))
        } else {
            exp_to_dd(w)
        };
        if t.hi == f64::INFINITY {
            return Dd::new(f64::NEG_INFINITY);
        }
        ln(k).sub(ln(x)).add(w).sub(t)
    }

    /// `λ e^(l/k)` for the logarithm `l` of `−ln` of an upper tail, rounded once.
    #[inline]
    fn at(&self, l: Dd) -> f64 {
        let e = quot(l, self.shape.to_f64());
        if e.hi.is_infinite() {
            return if e.hi < 0.0 { 0.0 } else { f64::INFINITY };
        }
        exp(ln(self.scale.to_f64()).add(e))
    }

    /// `1/k` as a double-double.
    #[inline]
    fn eps(&self) -> Dd {
        Dd::new(1.0).div(Dd::new(self.shape.to_f64()))
    }

    /// The logarithm of the variance as a double-double, for `k ≥ 10⁻³`:
    /// `2 ln λ + 2 ln Γ(1 + 1/k) + ln(e^A − 1)` with `A = ln Γ(1 + 2/k) − 2 ln Γ(1 + 1/k)`, or
    /// from the series.
    #[inline]
    fn ln_variance(&self) -> Dd {
        let (k, l) = (self.shape.to_f64(), self.scale.to_f64());
        let e = self.eps();
        let v = if k >= SERIES {
            ln_of(series(&VARIANCE, e)).sub(ln(k).mul_f64(2.0))
        } else {
            let k1 = ln_gamma_1p(e);
            let a = ln_gamma_1p(e.mul_f64(2.0)).sub(k1.mul_f64(2.0));
            let la = if a.hi <= 0.5 {
                ln_of(expm1_small(a))
            } else if a.hi < 45.0 {
                ln_of(exp_to_dd(a).add_f64(-1.0))
            } else {
                a
            };
            k1.mul_f64(2.0).add(la)
        };
        v.add(ln(l).mul_f64(2.0))
    }

    /// `A`, `B`, `C`: `ln Γ(1 + n/k) − n ln Γ(1 + 1/k)` for `n = 2, 3, 4`, the logarithms of the
    /// raw moments over the powers of the mean.
    #[inline]
    fn abc(&self) -> (Dd, Dd, Dd) {
        let e = self.eps();
        let k1 = ln_gamma_1p(e);
        let d = |n: f64| ln_gamma_1p(e.mul_f64(n)).sub(k1.mul_f64(n));
        (d(2.0), d(3.0), d(4.0))
    }
}

/// `e^v` of a double-double `v ≤ 0`, as a double-double (0 below the range).
#[inline]
fn e(v: Dd) -> Dd {
    if v.hi < -700.0 {
        Dd::new(0.0)
    } else {
        exp_to_dd(v)
    }
}

impl<T: Real> Continuous<T> for Weibull<T> {
    fn pdf(&self, x: T) -> T {
        T::from_f64(exp(self.ln_pdf_dd(x.to_f64())))
    }

    fn ln_pdf(&self, x: T) -> T {
        T::from_f64(self.ln_pdf_dd(x.to_f64()).value())
    }

    /// `1 − e^(−(x/λ)^k)`, as `−expm1(−e^w)` with `w = k ln(x/λ)`.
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
        let w = self.w(x);
        if w.hi < SMALL {
            return T::from_f64(exp(w));
        }
        if w.hi > 6.5 {
            // 1 − e^(−665) is 1 to the last bit.
            return T::ONE;
        }
        T::from_f64(-expm1_of_dd(exp_to_dd(w).neg()).value())
    }

    /// `e^(−(x/λ)^k)`.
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
        let w = self.w(x);
        if w.hi < SMALL {
            return T::ONE;
        }
        if w.hi > 6.7 {
            // e^(−812) is below the least positive float.
            return T::ZERO;
        }
        T::from_f64(exp_of_dd(exp_to_dd(w).neg()))
    }

    /// `λ (−ln(1 − p))^(1/k)`.
    fn quantile(&self, p: T) -> T {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return T::NAN;
        }
        if p == 0.0 {
            return T::ZERO;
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
        T::from_f64(self.at(ln_of(l.neg())))
    }

    /// `λ (−ln q)^(1/k)`.
    fn isf(&self, q: T) -> T {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return T::NAN;
        }
        if q == 1.0 {
            return T::ZERO;
        }
        if q == 0.0 {
            return T::INFINITY;
        }
        T::from_f64(self.at(ln_of(ln(q).neg())))
    }
}

/// The moments are those of `Γ(1 + n/k)`: for a shape below `10⁻³` each of them is beyond the
/// range of an `f64` whatever the scale, and is `∞`.
impl<T: Real> Moments<T> for Weibull<T> {
    /// `λ Γ(1 + 1/k)`.
    fn mean(&self) -> T {
        if self.shape.to_f64() < NO_MOMENTS {
            return T::INFINITY;
        }
        T::from_f64(exp(ln(self.scale.to_f64()).add(ln_gamma_1p(self.eps()))))
    }

    /// `λ² (Γ(1 + 2/k) − Γ(1 + 1/k)²)`.
    fn variance(&self) -> T {
        if self.shape.to_f64() < NO_MOMENTS {
            return T::INFINITY;
        }
        T::from_f64(exp(self.ln_variance()))
    }

    fn std_dev(&self) -> T {
        if self.shape.to_f64() < NO_MOMENTS {
            return T::INFINITY;
        }
        T::from_f64(exp(self.ln_variance().mul_f64(0.5)))
    }

    /// `(Γ₃ − 3Γ₁Γ₂ + 2Γ₁³)/(Γ₂ − Γ₁²)^(3/2)` with `Γₙ = Γ(1 + n/k)`.
    fn skewness(&self) -> T {
        let k = self.shape.to_f64();
        if k < NO_MOMENTS {
            return T::INFINITY;
        }
        if k >= SERIES {
            return T::from_f64(series(&SKEWNESS, self.eps()).value());
        }
        let (a, b, _) = self.abc();
        if k >= 4.0 {
            // (e^B − 3e^A + 2)/(e^A − 1)^(3/2), every exponential less its 1.
            let v = expm1_small(a);
            let n = expm1_small(b).sub(v.mul_f64(3.0));
            return T::from_f64(n.div(v.mul(v.sqrt())).value());
        }
        // The same over e^B, whose exponentials do not overflow.
        let d = Dd::new(1.0).sub(e(a.neg()));
        let n = e(a.sub(b))
            .mul_f64(-3.0)
            .add(e(b.neg()).mul_f64(2.0))
            .add_f64(1.0);
        let r = n.div(d.mul(d.sqrt()));
        let x = b.sub(a.mul_f64(1.5));
        T::from_f64(if x.hi < 690.0 {
            exp_to_dd(x).mul(r).value()
        } else {
            exp(x.add(ln_of(r)))
        })
    }

    /// `(Γ₄ − 4Γ₁Γ₃ + 6Γ₁²Γ₂ − 3Γ₁⁴)/(Γ₂ − Γ₁²)² − 3`.
    fn kurtosis(&self) -> T {
        let k = self.shape.to_f64();
        if k < NO_MOMENTS {
            return T::INFINITY;
        }
        if k >= SERIES {
            return T::from_f64(series(&KURTOSIS, self.eps()).value());
        }
        let (a, b, c) = self.abc();
        if k >= 4.0 {
            // (e^C − 4e^B + 6e^A − 3)/(e^A − 1)² − 3, every exponential less its 1.
            let v = expm1_small(a);
            let n = expm1_small(c)
                .sub(expm1_small(b).mul_f64(4.0))
                .add(v.mul_f64(6.0));
            return T::from_f64(n.div(v.mul(v)).add_f64(-3.0).value());
        }
        let d = Dd::new(1.0).sub(e(a.neg()));
        let n = e(b.sub(c))
            .mul_f64(-4.0)
            .add(e(a.sub(c)).mul_f64(6.0))
            .add(e(c.neg()).mul_f64(-3.0))
            .add_f64(1.0);
        let r = n.div(d.mul(d));
        let x = c.sub(a.mul_f64(2.0));
        T::from_f64(if x.hi < 690.0 {
            exp_to_dd(x).mul(r).add_f64(-3.0).value()
        } else {
            exp(x.add(ln_of(r)))
        })
    }

    /// `γ(1 − 1/k) + ln(λ/k) + 1`, `γ` Euler's constant.
    fn entropy(&self) -> T {
        let (k, l) = (self.shape.to_f64(), self.scale.to_f64());
        let e = self.eps();
        if !e.hi.is_finite() {
            return T::from_f64(f64::NEG_INFINITY);
        }
        T::from_f64(
            EULER
                .mul(Dd::new(1.0).sub(e))
                .add(ln(l))
                .sub(ln(k))
                .add_f64(1.0)
                .value(),
        )
    }
}

/// The variance of a Weibull distribution of scale 1 and shape `1/ε`, over `ε²`, as a series in `ε`.
const VARIANCE: [Dd; 20] = [
    Dd {
        hi: 1.6449340668482264,
        lo: 3.040672350398476e-17,
    },
    Dd {
        hi: -4.303077228549151,
        lo: -4.1908128496567327e-16,
    },
    Dd {
        hi: 11.718339177218882,
        lo: -4.859005680054106e-16,
    },
    Dd {
        hi: -26.53141916464012,
        lo: -1.9119310825687175e-16,
    },
    Dd {
        hi: 57.676112859609745,
        lo: 1.0227917557472892e-15,
    },
    Dd {
        hi: -120.6254077476928,
        lo: 6.257269118153408e-15,
    },
    Dd {
        hi: 247.65840041981136,
        lo: -7.086517398027429e-16,
    },
    Dd {
        hi: -502.649810616349,
        lo: 8.342080012283355e-15,
    },
    Dd {
        hi: 1013.6553090068471,
        lo: -3.847309012316245e-14,
    },
    Dd {
        hi: -2036.6542815160842,
        lo: 4.353972601174311e-15,
    },
    Dd {
        hi: 4083.6549298829505,
        lo: -1.6489666919874213e-13,
    },
    Dd {
        hi: -8178.65476684538,
        lo: -1.4515492366153512e-13,
    },
    Dd {
        hi: 16369.654755395653,
        lo: -2.949478835635704e-13,
    },
    Dd {
        hi: -32752.65467280418,
        lo: 1.722760513324969e-12,
    },
    Dd {
        hi: 65519.654613867395,
        lo: 2.512432239974896e-12,
    },
    Dd {
        hi: -131054.65456242379,
        lo: 6.418812500147581e-12,
    },
    Dd {
        hi: 262125.65452425514,
        lo: -4.187125523501461e-12,
    },
    Dd {
        hi: -524268.6544960786,
        lo: 1.491548625876273e-11,
    },
    Dd {
        hi: 1048555.6544760037,
        lo: -3.807143601110532e-12,
    },
    Dd {
        hi: -2097130.6544618995,
        lo: 4.9159416909455105e-11,
    },
];

/// The skewness of a Weibull distribution of shape `1/ε`, as a series in `ε`.
const SKEWNESS: [Dd; 20] = [
    Dd {
        hi: -1.1395470994046486,
        lo: -5.73078513768796e-17,
    },
    Dd {
        hi: 5.966612412667091,
        lo: 5.2078859293782304e-17,
    },
    Dd {
        hi: -12.27978665898371,
        lo: -8.876656763551486e-16,
    },
    Dd {
        hi: 36.22426785110785,
        lo: -3.2836812681047967e-15,
    },
    Dd {
        hi: -106.07709592394814,
        lo: 6.13104421549959e-15,
    },
    Dd {
        hi: 315.54882661360034,
        lo: -1.1241621113726492e-14,
    },
    Dd {
        hi: -942.5587779780091,
        lo: 2.427715820163035e-14,
    },
    Dd {
        hi: 2821.4944204247213,
        lo: -1.5983464397399665e-13,
    },
    Dd {
        hi: -8454.64662899483,
        lo: -4.614102099182644e-13,
    },
    Dd {
        hi: 25347.822283127814,
        lo: 9.19951574872505e-13,
    },
    Dd {
        hi: -76016.42238405555,
        lo: 4.02607396515405e-12,
    },
    Dd {
        hi: 228003.02573922276,
        lo: 6.018245645626208e-12,
    },
    Dd {
        hi: -683928.7923850839,
        lo: 5.176115759936534e-11,
    },
    Dd {
        hi: 2051645.2105818472,
        lo: 1.5077011673036227e-11,
    },
    Dd {
        hi: -6154684.769042498,
        lo: 3.696332877009454e-11,
    },
    Dd {
        hi: 18463604.479026984,
        lo: -1.7478550268752086e-09,
    },
    Dd {
        hi: -55390000.596580476,
        lo: 3.6641718453014966e-09,
    },
    Dd {
        hi: 166168523.15202808,
        lo: -4.790846112493481e-09,
    },
    Dd {
        hi: -498502863.95232207,
        lo: 5.2815508462578114e-09,
    },
    Dd {
        hi: 1495503616.0753307,
        lo: 9.914256459475896e-08,
    },
];

/// The excess kurtosis of a Weibull distribution of shape `1/ε`, as a series in `ε`.
const KURTOSIS: [Dd; 20] = [
    Dd {
        hi: 2.4,
        lo: 8.881784197001253e-17,
    },
    Dd {
        hi: -28.917688340799625,
        lo: 2.9976667663486413e-16,
    },
    Dd {
        hi: 152.61603300554222,
        lo: 1.2808803660288201e-14,
    },
    Dd {
        hi: -666.448329815961,
        lo: -4.24375064320743e-14,
    },
    Dd {
        hi: 2877.87676765926,
        lo: -1.805177870802266e-13,
    },
    Dd {
        hi: -12120.830749353447,
        lo: -3.6727441592610473e-13,
    },
    Dd {
        hi: 50326.42880216044,
        lo: 2.4708785360907516e-12,
    },
    Dd {
        hi: -206829.852749002,
        lo: 3.273943694512433e-12,
    },
    Dd {
        hi: 843896.1629971687,
        lo: 4.764118002810847e-11,
    },
    Dd {
        hi: -3425316.7692335546,
        lo: 7.611086750080714e-11,
    },
    Dd {
        hi: 13850467.808329621,
        lo: -2.5940679830498895e-10,
    },
    Dd {
        hi: -55849479.499548644,
        lo: 3.236187294626372e-09,
    },
    Dd {
        hi: 224740752.0370166,
        lo: 1.0196684482982602e-08,
    },
    Dd {
        hi: -902991524.0811332,
        lo: 1.847129412982212e-08,
    },
    Dd {
        hi: 3624051664.846375,
        lo: -1.0735711142458811e-07,
    },
    Dd {
        hi: -14532463396.01911,
        lo: -5.028930202869802e-07,
    },
    Dd {
        hi: 58238623840.56109,
        lo: -1.5629390579312147e-06,
    },
    Dd {
        hi: -233280806201.54907,
        lo: 9.7782421885948e-06,
    },
    Dd {
        hi: 934102157428.8534,
        lo: 2.3348405723025635e-05,
    },
    Dd {
        hi: -3739345427740.4556,
        lo: 6.639706652915738e-05,
    },
];

/// The draws are computed in `f64` and an `f32` draw is that one rounded once.
impl<T: Real> Sample for Weibull<T> {
    type Value = T;

    /// By inversion with the uniform's logarithm drawn as such: `λ·w^(1/k)` for a standard
    /// exponential `w` by the ziggurat, as `λ·exp(ln(w)/k)`: 1.03 words of the generator on
    /// average, both tails exact. A draw beyond the range of the type is 0 or `∞` (which a small
    /// shape makes likely).
    ///
    /// ```
    /// use a::math::random::Xoshiro256;
    /// use a::math::stats::{Sample, Weibull};
    ///
    /// let d = Weibull::new(2.0_f64, 3.0).unwrap();
    /// let x = d.sample(&mut Xoshiro256::new(1));
    /// assert!(x > 0.0 && x.is_finite());
    /// // The same seed, the same draw.
    /// assert_eq!(d.sample(&mut Xoshiro256::new(1)), x);
    /// ```
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T {
        let t = sampler_c::ln(sampler_c::exponential(rng)) / self.shape.to_f64();
        T::from_f64(sampler_c::scale_exp(1.0, self.scale.to_f64(), false, t))
    }
}
