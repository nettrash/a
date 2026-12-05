//! The kernels of the closed-form distributions (log-normal, Cauchy, logistic, Laplace, Pareto,
//! Weibull): logarithms accurate relative to their value, the arctangent and `sin`, `cos` of
//! `πt` in double-double, values with a separate exponent for the quotients that leave the range,
//! and `ln Γ(1 + x)` for the moments of the Weibull distribution.
//!
//! None of them calls a transcendental function of the platform: their results are the same on
//! every target.

use crate::math::special::dd::{Dd, two_sum};
use crate::math::special::gamma::kernels::ln_acc_of_dd;
use crate::math::stats::kernel::sum;

/// `2^e`, for `−1022 ≤ e ≤ 1023`.
#[inline]
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `x · 2^e`, in steps of `2^±1000`: exact where every step is representable.
#[inline]
pub(crate) fn scalb(x: f64, e: i32) -> f64 {
    let (mut x, mut e) = (x, e.clamp(-2200, 2200));
    while e > 1000 {
        x *= pow2(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= pow2(-1000);
        e += 1000;
    }
    x * pow2(e)
}

/// `(m, e)` with `x = m · 2^e` and `1 ≤ |m| < 2`, for a finite `x` that is not zero.
#[inline]
fn split(x: f64) -> (f64, i32) {
    let (x, k) = if x.abs() < f64::MIN_POSITIVE {
        (x * pow2(64), -64)
    } else {
        (x, 0)
    };
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32 - 1023;
    (f64::from_bits((b & !(0x7ff << 52)) | (1023 << 52)), e + k)
}

/// `(d.hi + d.lo) · 2^e` rounded once to an `f64`, also where the result is subnormal (`±∞` or a
/// zero beyond the range).
pub(crate) fn ldexp_round(d: Dd, e: i32) -> f64 {
    if d.hi == 0.0 || !d.hi.is_finite() {
        return d.hi;
    }
    let (h, k) = split(d.hi);
    let l = scalb(d.lo, -k);
    let e = e.saturating_add(k);
    if e > 1024 {
        return f64::INFINITY.copysign(h);
    }
    if e >= -1022 {
        let mut v = h + l;
        // Below 1 the sum has a bit more than the least normal binade holds.
        if e == -1022 && v.abs() < 1.0 {
            v = 1.0f64.copysign(h);
        }
        return if e == 1024 {
            v * pow2(1023) * 2.0
        } else {
            v * pow2(e)
        };
    }
    if e < -1076 {
        return 0.0f64.copysign(h);
    }
    // A subnormal result: |h + l| is rounded to a multiple of 2^(−1074 − e), the spacing of the
    // floats from c = 2^(−1022 − e) to 2c, by adding c (c ≥ 2 > |h|).
    let c = pow2(-1022 - e);
    let (a, b) = if h < 0.0 { (-h, -l) } else { (h, l) };
    let (s, t) = two_sum(c, a);
    let q = (s + (t + b)) - c;
    (q * pow2(e + 100) * pow2(-100)).copysign(h)
}

/// A double-double with a separate exponent, `m · 2^e`: for products and quotients whose value or
/// whose intermediate results leave the range of an `f64`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sd {
    pub m: Dd,
    pub e: i32,
}

impl Sd {
    /// A finite `x` that is not zero.
    #[inline]
    pub(crate) fn of(x: f64) -> Sd {
        let (m, e) = split(x);
        Sd { m: Dd::new(m), e }
    }

    /// A finite double-double that is not zero.
    #[inline]
    pub(crate) fn of_dd(d: Dd) -> Sd {
        let (m, e) = split(d.hi);
        Sd {
            m: Dd {
                hi: m,
                lo: scalb(d.lo, -e),
            },
            e,
        }
    }

    /// `self · b`.
    #[inline]
    pub(crate) fn mul(self, b: Sd) -> Sd {
        Sd {
            m: self.m.mul(b.m),
            e: self.e + b.e,
        }
    }

    /// `self / b`.
    #[inline]
    pub(crate) fn div(self, b: Sd) -> Sd {
        Sd {
            m: self.m.div(b.m),
            e: self.e - b.e,
        }
    }

    /// `self · d`, for a `d` of moderate size.
    #[inline]
    pub(crate) fn mul_dd(self, d: Dd) -> Sd {
        Sd {
            m: self.m.mul(d),
            e: self.e,
        }
    }

    /// `−self`.
    #[inline]
    pub(crate) fn neg(self) -> Sd {
        Sd {
            m: self.m.neg(),
            e: self.e,
        }
    }

    /// The value rounded once to an `f64`.
    #[inline]
    pub(crate) fn value(self) -> f64 {
        ldexp_round(self.m, self.e)
    }

    /// The value as a double-double: exact for an exponent within `±900`.
    #[inline]
    pub(crate) fn to_dd(self) -> Dd {
        Dd {
            hi: scalb(self.m.hi, self.e),
            lo: scalb(self.m.lo, self.e),
        }
    }

    /// The value as a double-double, `±∞` where it overflows and rounded once where it is below
    /// the normal range.
    #[inline]
    pub(crate) fn saturated(self) -> Dd {
        if self.e > 1020 {
            Dd::new(f64::INFINITY.copysign(self.m.hi))
        } else if self.e < -960 {
            Dd::new(self.value())
        } else {
            self.to_dd()
        }
    }

    /// `x0 + self` rounded once, for a finite `x0`.
    pub(crate) fn offset(self, x0: f64) -> f64 {
        if x0 == 0.0 {
            return self.value();
        }
        // The exponent of the value itself.
        let e = self.e + split(self.m.hi).1;
        if e > 1026 {
            return f64::INFINITY.copysign(self.m.hi);
        }
        if e > 900 {
            // Near the top of the range the sum is formed at 2⁻¹²⁸ of its size: it may be finite
            // where a term is not.
            let t = Sd {
                m: self.m,
                e: self.e - 128,
            }
            .to_dd()
            .add_f64(x0 * pow2(-128));
            return ldexp_round(t, 128);
        }
        if e < -900 {
            // A term far below a normal x0, or two values on the grid of the subnormals.
            return x0 + self.value();
        }
        self.to_dd().add_f64(x0).value()
    }
}

/// `Σ yʲ/(2j + 1)`, `j = 0, …, 11`, for `|y| ≤ 2⁻⁹·⁸`: `atanh(s)/s` of `y = s²`, `atan(r)/r` of
/// `y = −r²`, to `2⁻¹⁰⁴`.
#[inline]
fn odd_series(y: Dd) -> Dd {
    horner(y, &ODD_TAIL, &ODD).mul(y).add_f64(1.0)
}

/// `ln(1 + q)` of a double-double `|q| ≤ 1/16`, to `2⁻¹⁰⁰` of its value: `2 atanh(q/(2 + q))`.
#[inline]
fn ln1p_small(q: Dd) -> Dd {
    if q.hi.abs() < 1e-200 {
        // q itself to the last bit, and the quotient below would round a subnormal.
        return q;
    }
    let s = q.div(q.add_f64(2.0));
    s.mul(odd_series(s.mul(s))).mul_f64(2.0)
}

/// `ln(1 + q)` of a double-double `q > −1`: to `2⁻¹⁰⁰` of its value for a small `q`, and to
/// `2⁻¹⁰⁰` absolute beyond.
#[inline]
pub(crate) fn ln1p(q: Dd) -> Dd {
    if q.hi.abs() <= 0.0625 {
        ln1p_small(q)
    } else {
        ln_acc_of_dd(q.add_f64(1.0))
    }
}

/// `ln x` of a finite `x > 0`: to `2⁻¹⁰⁰` of its value beside 1, and to `2⁻¹⁰⁰` absolute beyond.
#[inline]
pub(crate) fn ln(x: f64) -> Dd {
    if (0.9375..=1.0625).contains(&x) {
        return ln1p_small(Dd::new(x - 1.0));
    }
    if x < f64::MIN_POSITIVE {
        return ln_acc_of_dd(Dd::new(x * pow2(64))).sub(LN_2.mul_f64(64.0));
    }
    ln_acc_of_dd(Dd::new(x))
}

/// `ln x` of a positive double-double, as [`ln`].
#[inline]
pub(crate) fn ln_of(x: Dd) -> Dd {
    if x.hi < 1e-290 {
        let up = Dd {
            hi: x.hi * pow2(128),
            lo: x.lo * pow2(128),
        };
        return ln_acc_of_dd(up).sub(LN_2.mul_f64(128.0));
    }
    if (0.9375..=1.0625).contains(&x.hi) {
        ln1p_small(x.add_f64(-1.0))
    } else {
        ln_acc_of_dd(x)
    }
}

/// `ln(x/s)` of finite `x > 0` and `s > 0`, to `2⁻¹⁰⁰` of its value where the two are close
/// (from the exact difference) and to `2⁻⁹⁹` absolute beyond.
#[inline]
pub(crate) fn ln_ratio(x: f64, s: f64) -> Dd {
    // Subnormals are scaled into the range of the exact products of the division.
    let (a, b) = if s < 1e-250 {
        (x * pow2(200), s * pow2(200))
    } else {
        (x, s)
    };
    let q = sum(a, -b).div(Dd::new(b));
    if q.hi.abs() <= 0.0625 {
        ln1p_small(q)
    } else {
        ln(x).sub(ln(s))
    }
}

/// `Σ c[j] uʲ` followed by `uⁿ Σ tail[j] uʲ`, `n` the length of `c`: the leading terms in
/// double-double, the tail (below `2⁻⁵³` of the sum) in `f64`.
#[inline]
fn horner(u: Dd, tail: &[f64], c: &[Dd]) -> Dd {
    let mut t = 0.0;
    for a in tail.iter().rev() {
        t = t * u.hi + a;
    }
    let mut p = Dd::new(t);
    for a in c.iter().rev() {
        p = p.mul(u).add(*a);
    }
    p
}

/// `d/s` of a double-double and a positive `f64`: the double-double quotient, or the rounded one
/// where the exact products of the division would leave the range.
#[inline]
pub(crate) fn quot(d: Dd, s: f64) -> Dd {
    let q = d.hi / s;
    if q.is_nan() || q.abs() >= 1e290 || q.abs() < 1e-290 {
        return Dd::new(q);
    }
    if d.hi.abs() > 1e250 {
        // The division's own product `q·s` is beside the top of the range, and the halves of an
        // exact product without a fused multiply-add pass it: 2⁻¹²⁸ of the dividend, exactly.
        const DOWN: f64 = 2.938_735_877_055_719e-39;
        const UP: f64 = 3.402_823_669_209_385e38;
        let t = Dd {
            hi: d.hi * DOWN,
            lo: d.lo * DOWN,
        }
        .div(Dd::new(s));
        return Dd {
            hi: t.hi * UP,
            lo: t.lo * UP,
        };
    }
    d.div(Dd::new(s))
}

/// `(x − mu)/s` with a separate exponent, for finite `x` and `mu` and a positive finite `s`;
/// `None` where `x = mu`.
#[inline]
pub(crate) fn centred(x: f64, mu: f64, s: f64) -> Option<Sd> {
    let mut d = sum(x, -mu);
    let mut e = 0;
    if !d.hi.is_finite() {
        // The difference overflowed: halves, which lose at most the last bit of a subnormal.
        d = sum(0.5 * x, -0.5 * mu);
        e = 1;
    }
    if d.hi == 0.0 {
        return None;
    }
    let z = Sd::of_dd(d).div(Sd::of(s));
    Some(Sd { m: z.m, e: z.e + e })
}

/// `(x − mu)/s` as a double-double, `±∞` where it overflows.
#[inline]
pub(crate) fn standard(x: f64, mu: f64, s: f64) -> Dd {
    match centred(x, mu, s) {
        None => Dd::new(0.0),
        Some(z) => z.saturated(),
    }
}

/// `mu + s·z` of a finite double-double `z`, rounded once: `±∞` where it overflows, and the sum
/// where only the product does.
#[inline]
pub(crate) fn affine(mu: f64, s: f64, z: Dd) -> f64 {
    if z.hi == 0.0 {
        return mu;
    }
    Sd::of(s).mul(Sd::of_dd(z)).offset(mu)
}

/// `e^v − 1` of a double-double `|v| ≤ 1/2`, to `2⁻¹⁰⁰` of its value, by its series.
pub(crate) fn expm1_small(v: Dd) -> Dd {
    let mut term = v;
    let mut s = v;
    let mut n = 2.0;
    while n < 40.0 {
        term = term.mul(v).div(Dd::new(n));
        s = s.add(term);
        if term.hi.abs() < 1e-34 * s.hi.abs() {
            break;
        }
        n += 1.0;
    }
    s
}

/// `atan x` of a double-double `0 ≤ x ≤ 1`, to `2⁻¹⁰⁰` of its value: `atan(k/16) + atan r` with
/// `r = (x − k/16)/(1 + x k/16)`, `|r| ≤ 1/32`.
pub(crate) fn atan(x: Dd) -> Dd {
    let k = ((16.0 * x.hi + 0.5) as usize).min(16);
    let r = if k == 0 {
        x
    } else {
        let c = k as f64 * 0.0625;
        x.add_f64(-c).div(x.mul_f64(c).add_f64(1.0))
    };
    ATAN_16[k].add(r.mul(odd_series(r.mul(r).neg())))
}

/// `sin(πt)` and `cos(πt)` for `|t| ≤ 1/4`, each to `2⁻¹⁰⁰` of its value.
pub(crate) fn sin_cos_pi(t: f64) -> (Dd, Dd) {
    let x = PI.mul_f64(t);
    let u = x.mul(x);
    (
        x.mul(horner(u, &SIN_TAIL, &SIN)),
        horner(u, &COS_TAIL, &COS),
    )
}

/// `ln Γ(1 + x)` of a double-double `x ≥ 0`, to about `2⁻⁹⁸` absolute for an `x` of moderate
/// size (to `2⁻¹⁰⁰` of `x ln x` for a large one): the argument is taken up to 32 by the
/// recurrence, to Stirling's series with twelve terms.
pub(crate) fn ln_gamma_1p(x: Dd) -> Dd {
    let mut z = x.add_f64(1.0);
    let mut p = Dd::new(1.0);
    let mut shifted = false;
    while z.hi < 32.0 {
        p = p.mul(z);
        z = z.add_f64(1.0);
        shifted = true;
    }
    let r = Dd::new(1.0).div(z);
    let t = horner(r.mul(r), &[], &STIRLING).mul(r);
    let s = z
        .add_f64(-0.5)
        .mul(ln_acc_of_dd(z))
        .sub(z)
        .add(HALF_LN_2PI)
        .add(t);
    if shifted { s.sub(ln_acc_of_dd(p)) } else { s }
}

/// `Σ c[j] εʲ` in double-double.
#[inline]
pub(crate) fn series(c: &[Dd], e: Dd) -> Dd {
    horner(e, &[], c)
}

/// `π`.
const PI: Dd = Dd {
    hi: core::f64::consts::PI,
    lo: 1.2246467991473532e-16,
};

/// `1/π`.
pub(crate) const FRAC_1_PI: Dd = Dd {
    hi: core::f64::consts::FRAC_1_PI,
    lo: -1.9678676675182486e-17,
};

/// `ln 2`.
pub(crate) const LN_2: Dd = Dd {
    hi: core::f64::consts::LN_2,
    lo: 2.3190468138462996e-17,
};

/// `ln π`.
pub(crate) const LN_PI: Dd = Dd {
    hi: 1.1447298858494002,
    lo: 1.0265951162707826e-17,
};

/// `ln 4π`.
pub(crate) const LN_4PI: Dd = Dd {
    hi: 2.5310242469692907,
    lo: 5.664688743963382e-17,
};

/// Euler's constant `γ`.
pub(crate) const EULER: Dd = Dd {
    hi: 0.5772156649015329,
    lo: -4.942915152430645e-18,
};

/// `π²/3`.
pub(crate) const PI2_3: Dd = Dd {
    hi: 3.289868133696453,
    lo: 6.081344700796952e-17,
};

/// `ln(2πe)/2`.
pub(crate) const HALF_LN_2PIE: Dd = Dd {
    hi: 1.4189385332046727,
    lo: 7.223936088184323e-17,
};

/// `ln(2π)/2`.
const HALF_LN_2PI: Dd = Dd {
    hi: 0.9189385332046728,
    lo: -3.8782941580672414e-17,
};

/// `1/(2j + 1)`, `j = 1, …, 5`.
const ODD: [Dd; 5] = [
    Dd {
        hi: 0.3333333333333333,
        lo: 1.850371707708594e-17,
    },
    Dd {
        hi: 0.2,
        lo: -1.1102230246251566e-17,
    },
    Dd {
        hi: 0.14285714285714285,
        lo: 7.93016446160826e-18,
    },
    Dd {
        hi: 0.1111111111111111,
        lo: 6.1679056923619804e-18,
    },
    Dd {
        hi: 0.09090909090909091,
        lo: -2.523234146875356e-18,
    },
];

/// `1/(2j + 1)`, `j = 6, …, 11`.
const ODD_TAIL: [f64; 6] = [
    0.07692307692307693,
    0.06666666666666667,
    0.058823529411764705,
    0.05263157894736842,
    0.047619047619047616,
    0.043478260869565216,
];

/// `atan(k/16)`, `k = 0, …, 16`.
const ATAN_16: [Dd; 17] = [
    Dd { hi: 0.0, lo: 0.0 },
    Dd {
        hi: 0.06241880999595735,
        lo: -1.5490756308295046e-18,
    },
    Dd {
        hi: 0.12435499454676144,
        lo: -3.1253241424539383e-18,
    },
    Dd {
        hi: 0.18534794999569476,
        lo: 4.180692268843079e-18,
    },
    Dd {
        hi: 0.24497866312686414,
        lo: 1.0698755618734451e-17,
    },
    Dd {
        hi: 0.3028848683749714,
        lo: -1.1010827903001369e-17,
    },
    Dd {
        hi: 0.35877067027057225,
        lo: -2.4623815582638635e-17,
    },
    Dd {
        hi: 0.4124104415973873,
        lo: -1.587652227770689e-17,
    },
    Dd {
        hi: 0.4636476090008061,
        lo: 2.2698777452961687e-17,
    },
    Dd {
        hi: 0.5123894603107377,
        lo: -2.5462781472855804e-17,
    },
    Dd {
        hi: 0.5585993153435624,
        lo: -5.4556305485916264e-18,
    },
    Dd {
        hi: 0.6022873461349642,
        lo: 2.950430737228402e-17,
    },
    Dd {
        hi: 0.6435011087932844,
        lo: 1.5834785051444286e-17,
    },
    Dd {
        hi: 0.6823165548747481,
        lo: 6.943223671560008e-18,
    },
    Dd {
        hi: 0.7188299996216245,
        lo: -2.1478388444456983e-17,
    },
    Dd {
        hi: 0.7531512809621944,
        lo: -2.4256934659182068e-17,
    },
    Dd {
        hi: core::f64::consts::FRAC_PI_4,
        lo: 3.061616997868383e-17,
    },
];

/// `(−1)ᵏ/(2k + 1)!`, `k = 0, …, 8`.
const SIN: [Dd; 9] = [
    Dd { hi: 1.0, lo: 0.0 },
    Dd {
        hi: -0.16666666666666666,
        lo: -9.25185853854297e-18,
    },
    Dd {
        hi: 0.008333333333333333,
        lo: 1.1564823173178714e-19,
    },
    Dd {
        hi: -0.0001984126984126984,
        lo: -1.7209558293420705e-22,
    },
    Dd {
        hi: 2.7557319223985893e-06,
        lo: -1.858393274046472e-22,
    },
    Dd {
        hi: -2.505210838544172e-08,
        lo: 1.448814070935912e-24,
    },
    Dd {
        hi: 1.6059043836821613e-10,
        lo: 1.2585294588752098e-26,
    },
    Dd {
        hi: -7.647163731819816e-13,
        lo: -7.03872877733453e-30,
    },
    Dd {
        hi: 2.8114572543455206e-15,
        lo: 1.6508842730861433e-31,
    },
];

/// `(−1)ᵏ/(2k + 1)!`, `k = 9, …, 14`.
const SIN_TAIL: [f64; 6] = [
    -8.22063524662433e-18,
    1.9572941063391263e-20,
    -3.868170170630684e-23,
    6.446950284384474e-26,
    -9.183689863795546e-29,
    1.1309962886447716e-31,
];

/// `(−1)ᵏ/(2k)!`, `k = 0, …, 8`.
const COS: [Dd; 9] = [
    Dd { hi: 1.0, lo: 0.0 },
    Dd { hi: -0.5, lo: 0.0 },
    Dd {
        hi: 0.041666666666666664,
        lo: 2.3129646346357427e-18,
    },
    Dd {
        hi: -0.001388888888888889,
        lo: 5.300543954373577e-20,
    },
    Dd {
        hi: 2.48015873015873e-05,
        lo: 2.1511947866775882e-23,
    },
    Dd {
        hi: -2.755731922398589e-07,
        lo: -2.3767714622250297e-23,
    },
    Dd {
        hi: 2.08767569878681e-09,
        lo: -1.20734505911326e-25,
    },
    Dd {
        hi: -1.1470745597729725e-11,
        lo: -2.0655512752830745e-28,
    },
    Dd {
        hi: 4.779477332387385e-14,
        lo: 4.399205485834081e-31,
    },
];

/// `(−1)ᵏ/(2k)!`, `k = 9, …, 14`.
const COS_TAIL: [f64; 6] = [
    -1.5619206968586225e-16,
    4.110317623312165e-19,
    -8.896791392450574e-22,
    1.6117375710961184e-24,
    -2.4795962632247976e-27,
    3.279889237069838e-30,
];

/// `B₂ₖ/(2k(2k − 1))`, `k = 1, …, 12`: Stirling's series of `ln Γ`.
const STIRLING: [Dd; 12] = [
    Dd {
        hi: 0.08333333333333333,
        lo: 4.625929269271485e-18,
    },
    Dd {
        hi: -0.002777777777777778,
        lo: 1.0601087908747154e-19,
    },
    Dd {
        hi: 0.0007936507936507937,
        lo: 6.883823317368282e-22,
    },
    Dd {
        hi: -0.0005952380952380953,
        lo: 5.36938218754726e-20,
    },
    Dd {
        hi: 0.0008417508417508417,
        lo: 3.6870174889237694e-20,
    },
    Dd {
        hi: -0.0019175269175269176,
        lo: 1.0675702776872475e-19,
    },
    Dd {
        hi: 0.00641025641025641,
        lo: 2.2240044563805217e-19,
    },
    Dd {
        hi: -0.029550653594771242,
        lo: 4.861760957508855e-19,
    },
    Dd {
        hi: 0.17964437236883057,
        lo: -6.401600482710946e-19,
    },
    Dd {
        hi: -1.3924322169059011,
        lo: 1.5837056989230303e-17,
    },
    Dd {
        hi: 13.402864044168393,
        lo: -6.154114101993966e-16,
    },
    Dd {
        hi: -156.84828462600203,
        lo: 9.391823141715389e-15,
    },
];
