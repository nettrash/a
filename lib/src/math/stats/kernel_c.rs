//! The kernels of the discrete distributions of counts: the pieces of Loader's saddle-point form
//! of a binomial probability ("Fast and accurate computation of binomial probabilities", 2000),
//! in double-double.
//!
//! `ln a! = a ln a − a + L(a)` with `L(a) = ln(2πa)/2 + S(a)`, `S` the remainder of Stirling's
//! series. A probability made of factorials and powers is then `e^E` with `E` a sum of `±L` and of
//! deviances `D(a, x) = a ln(a/x) + x − a ≥ 0` of a count `a` about its expectation `x`: no term is
//! large where the probability is not small, and each is computed relative to its own value.

use crate::math::special::dd::{Dd, two_sum};
use crate::math::special::digamma;
use crate::math::special::gamma::ddm::ln_acc_of_dd;
use crate::math::special::gamma::ibeta::stirling_rem;
use crate::math::special::gamma::kernels::ln_dd;

/// `ln 2π`.
pub(crate) const LN_2PI: Dd = Dd {
    hi: 1.837_877_066_409_345_6,
    lo: -7.756_588_316_134_483e-17,
};

/// `ln(2πe)/2`.
const HALF_LN_2PIE: Dd = Dd {
    hi: 1.418_938_533_204_672_7,
    lo: 7.223_936_088_184_323e-17,
};

/// `2/3`.
const TWO_THIRDS: Dd = Dd {
    hi: 0.666_666_666_666_666_6,
    lo: 3.700_743_415_417_188e-17,
};

/// `2/5`.
const TWO_FIFTHS: Dd = Dd {
    hi: 0.4,
    lo: -2.220_446_049_250_313_2e-17,
};

/// The largest count the distributions take as it is: `2⁵³`, to which every integer is an `f64`.
pub(crate) const COUNT_MAX: u64 = 1 << 53;

/// `S(k) = ln Γ(k) − ((k − 1/2) ln k − k + ln √(2π))` of the integers below 64 (mpmath, 400 bits;
/// the entry of 0 is not used).
static S_INT: [[f64; 2]; 64] = [
    [0.0, 0.0],
    [0.081_061_466_795_327_26, -2.850_421_842_770_954_6e-18],
    [0.041_340_695_955_409_3, -2.941_654_530_929_307e-18],
    [0.027_677_925_684_998_34, 7.917_435_820_236_853e-19],
    [0.020_790_672_103_765_093, -2.532_572_426_720_811_6e-19],
    [0.016_644_691_189_821_193, -9.759_029_781_538_585e-19],
    [0.013_876_128_823_070_748, -4.371_626_011_095_74e-19],
    [0.011_896_709_945_891_77, 5.674_518_257_356_195e-19],
    [0.010_411_265_261_972_096, 2.953_086_875_573_401e-19],
    [0.009_255_462_182_712_733, 6.290_071_715_112_313e-20],
    [0.008_330_563_433_362_87, 4.637_604_645_200_097e-19],
    [0.007_573_675_487_951_841, 2.046_770_746_049_083_7e-19],
    [0.006_942_840_107_209_53, -5.224_462_195_760_719e-20],
    [0.006_408_994_188_004_207, -7.471_039_504_395_375e-20],
    [0.005_951_370_112_758_847_5, 2.399_535_274_410_237e-19],
    [0.005_554_733_551_962_801, 3.185_347_414_196_856e-19],
    [0.005_207_655_919_609_640_4, -2.883_608_994_661_908_6e-21],
    [0.004_901_395_948_434_738, -2.344_395_084_739_242_5e-19],
    [0.004_629_153_749_334_028, 1.712_021_174_800_706_3e-19],
    [0.004_385_560_249_232_324, 1.007_201_603_365_582_9e-19],
    [0.004_166_319_691_996_922, 9.468_737_724_855_64e-20],
    [0.003_967_954_218_640_86, -2.391_274_894_093_46e-19],
    [0.003_787_618_068_444_434_6, 2.170_322_999_911_259e-20],
    [0.003_622_960_224_683_094_8, -6.077_986_404_058_504e-20],
    [0.003_472_021_382_978_767, 1.594_663_614_232_527_4e-19],
    [0.003_333_155_636_728_093, -9.010_768_573_090_097e-20],
    [0.003_204_970_228_055_038, -7.832_550_860_185_874e-20],
    [0.003_086_278_682_608_777_3, -1.899_483_269_892_740_3e-19],
    [0.002_976_063_983_550_409, 2.802_556_139_460_459_4e-20],
    [0.002_873_449_362_352_466_3, 7.101_873_466_993_789e-20],
    [0.002_777_674_929_752_693_6, -9.593_670_655_242_999e-21],
    [0.002_688_078_828_531_143, -1.263_494_378_651_499_3e-19],
    [0.002_604_081_919_251_656_4, 1.299_389_310_873_786_3e-20],
    [0.002_525_175_249_756_784_4, -6.302_741_961_291_68e-20],
    [0.002_450_909_735_438_118, 1.392_157_381_028_667_3e-19],
    [0.002_380_887_608_234_112, 1.040_335_438_658_760_3e-19],
    [0.002_314_755_290_514_684, 5.239_474_719_901_141e-21],
    [0.002_252_197_424_337_524, -1.970_891_029_211_415e-19],
    [0.002_192_931_843_287_834, 7.122_078_497_272_495e-21],
    [0.002_136_705_317_752_5, 7.476_043_712_363_107e-20],
    [0.002_083_289_938_302_421_8, -9.887_748_257_988_808e-21],
    [0.002_032_480_028_256_630_7, -1.029_012_865_107_040_2e-20],
    [0.001_984_089_497_245_795_4, 1.515_466_684_155_982_3e-19],
    [0.001_937_949_563_995_799_5, -4.514_354_064_995_477_5e-20],
    [0.001_893_906_789_600_634_5, -1.064_004_530_598_080_7e-20],
    [0.001_851_821_372_993_179_6, -3.459_024_128_951_977e-20],
    [0.001_811_565_668_719_630_7, -4.798_785_715_401_959_6e-20],
    [0.001_773_022_893_912_853_9, 6.995_867_118_842_115e-21],
    [0.001_736_085_996_876_597_4, -7.279_572_128_265_047e-20],
    [0.001_700_656_664_196_061_7, 1.679_805_688_639_712_6e-20],
    [0.001_666_644_446_983_365_6, -6.988_199_045_953_882e-20],
    [0.001_633_965_989_907_857_8, -5.589_723_633_713_768e-20],
    [0.001_602_544_349_176_320_7, -1.500_144_931_155_169_4e-20],
    [0.001_572_308_387_716_159_7, 5.427_812_415_002_795e-20],
    [0.001_543_192_237_554_763_7, -3.328_776_659_439_852e-20],
    [0.001_515_134_820_843_603, -3.361_183_962_684_621e-20],
    [0.001_488_079_422_197_137_3, 9.896_527_556_703_209e-20],
    [0.001_461_973_306_045_267_8, -6.395_619_443_323_038e-20],
    [0.001_436_767_373_567_119, 3.467_011_453_182_648_7e-20],
    [0.001_412_415_854_510_449, 9.630_515_244_272_14e-20],
    [0.001_388_876_029_827_013_3, -3.319_790_937_579_605_4e-20],
    [0.001_366_107_981_587_896_1, -7.062_856_093_716_145e-20],
    [0.001_344_074_367_099_040_4, 4.751_699_681_636_020_5e-20],
    [0.001_322_740_214_528_256, 7.857_420_816_529_993e-20],
];

/// The integer `x` as a double-double: exactly below `2¹⁰⁶`, to `2⁻¹⁰⁶` relative above.
#[inline]
pub(crate) fn wide(x: u128) -> Dd {
    let hi = x as f64;
    // The rounded value as an integer again, and the remainder, which is an f64 below 2¹⁰⁶.
    let back = hi as u128;
    let lo = if back >= x {
        -((back - x) as f64)
    } else {
        (x - back) as f64
    };
    Dd { hi, lo }
}

/// A count as a double-double, exactly.
#[inline]
pub(crate) fn count(k: u64) -> Dd {
    wide(k as u128)
}

/// `1 − p` of a probability, exactly.
#[inline]
pub(crate) fn comp(p: f64) -> Dd {
    let (hi, lo) = two_sum(1.0, -p);
    Dd { hi, lo }
}

/// `n/d` rounded once, of double-doubles with `d > 0`; the quotient of the high parts where
/// that is infinite, zero or NaN, or so small that the low parts are below the range.
#[inline]
pub(crate) fn ratio(n: Dd, d: Dd) -> f64 {
    let q = n.hi / d.hi;
    if !q.is_finite() || q.abs() < 1e-280 || !n.hi.is_finite() || !d.hi.is_finite() {
        return q;
    }
    n.div(d).value()
}

/// `ln x` of a positive finite double-double, to about `2⁻¹⁰⁰` absolute (`2⁻⁷²` for a subnormal).
#[inline]
pub(crate) fn ln_of(x: Dd) -> Dd {
    if x.hi >= f64::MIN_POSITIVE {
        ln_acc_of_dd(x)
    } else {
        ln_dd(x.hi).add_f64(x.lo / x.hi)
    }
}

/// `φ(r) = ln(1 + r) − r` for `|r| < 1/8`, from `r` alone, relative to its value (about `2⁻⁷⁵`).
///
/// With `w = r/(2 + r)`, `ln(1 + r) = 2 atanh w` and `2w − r = −rw`, so
/// `φ = −rw + (2/3)w³ + (2/5)w⁵ + w⁷ T(w²)`, the first three terms in double-double.
#[inline]
pub(crate) fn phi(r: Dd) -> Dd {
    let w = r.div(r.add_f64(2.0));
    let w2 = w.mul(w);
    let w3 = w2.mul(w);
    let w5 = w3.mul(w2);
    // 2/7 + 2/9 v + … + 2/21 v⁷, v = w² < 1/225.
    let v = w2.hi;
    let mut t = 2.0 / 21.0;
    for c in [
        2.0 / 19.0,
        2.0 / 17.0,
        2.0 / 15.0,
        2.0 / 13.0,
        2.0 / 11.0,
        2.0 / 9.0,
        2.0 / 7.0,
    ] {
        t = t * v + c;
    }
    let tail = w5.hi * v * t;
    r.mul(w)
        .neg()
        .add(w3.mul(TWO_THIRDS))
        .add(w5.mul(TWO_FIFTHS))
        .add_f64(tail)
}

/// `ln(1 + r)` of a double-double `r > −1`, relative to its value.
#[inline]
pub(crate) fn ln1p(r: Dd) -> Dd {
    if r.hi.abs() < 0.125 {
        phi(r).add(r)
    } else {
        ln_of(r.add_f64(1.0))
    }
}

/// `ln p` of a probability `0 < p ≤ 1`, relative to its value (beside 1 from `1 − p`, which is
/// exact).
#[inline]
pub(crate) fn ln_prob(p: f64) -> Dd {
    if p > 0.875 {
        ln1p(comp(p).neg())
    } else {
        ln_of(Dd::new(p))
    }
}

/// `ln(1 − p)` of a probability `0 ≤ p < 1`, relative to its value.
#[inline]
pub(crate) fn ln_comp(p: f64) -> Dd {
    if p < 0.125 {
        ln1p(Dd::new(-p))
    } else {
        ln_of(comp(p))
    }
}

/// The deviance `D = a ln(a/x) + x − a` of a count `a > 0` about `x > 0`, with `d = x − a` given
/// beside `x` (each is what the other loses: `d` beside `a`, `x` far below it), relative to its
/// value: `−a φ(d/a)` while `|d| < a/8`, and `d − a ln(x/a)` beyond.
#[inline]
pub(crate) fn dev(a: f64, x: Dd, d: Dd) -> Dd {
    if (d.hi / a).abs() < 0.125 {
        return phi(d.div(Dd::new(a))).mul_f64(-a);
    }
    let q = x.hi / a;
    let l = if q.is_finite() && q >= f64::MIN_POSITIVE {
        ln_acc_of_dd(x.div(Dd::new(a)))
    } else {
        // The quotient leaves the range: the difference of the logarithms.
        ln_of(x).sub(ln_of(Dd::new(a)))
    };
    l.mul_f64(-a).add(d)
}

/// The deviance of a cell of a table that may be empty: `x` for `a = 0`.
#[inline]
pub(crate) fn dev0(a: f64, x: Dd, d: Dd) -> Dd {
    if a == 0.0 { x } else { dev(a, x, d) }
}

/// Stirling's remainder `S(z) = ln Γ(z) − ((z − 1/2) ln z − z + ln √(2π))` of a positive
/// double-double: from the table for an integer below 64, the low part through
/// `S′(z) = ψ(z) − ln z + 1/(2z)` (`−1/(12z²)` from 8 on).
#[inline]
pub(crate) fn stirling(z: Dd) -> Dd {
    let h = z.hi;
    let base = if h < 64.0 && h == h.floor() {
        let [hi, lo] = S_INT[h as usize];
        Dd { hi, lo }
    } else {
        stirling_rem(h)
    };
    if z.lo == 0.0 {
        return base;
    }
    let ds = if h >= 8.0 {
        -1.0 / (12.0 * h * h)
    } else {
        digamma(h) - ln_dd(h).hi + 0.5 / h
    };
    base.add_f64(z.lo * ds)
}

/// `L(z) = ln z! − (z ln z − z) = ln(2πz)/2 + S(z)`, and 0 at 0.
#[inline]
pub(crate) fn ell(z: Dd) -> Dd {
    if z.hi == 0.0 {
        return Dd::new(0.0);
    }
    ln_of(z).add(LN_2PI).mul_f64(0.5).add(stirling(z))
}

/// The entropy of a distribution near the normal one, from its variance, skewness `g1` and excess
/// kurtosis `g2`: the Edgeworth expansion
/// `ln(2πe σ²)/2 − (g1²/12 + g2²/48 + 7g1⁴/48 − g1²g2/8)`, whose next terms are of the order of
/// `max(g1², |g2|)³` (for a lattice of span 1 and a variance well above 1, where the sum over the
/// lattice is the integral to far below a rounding).
#[inline]
pub(crate) fn entropy_series(variance: Dd, g1: f64, g2: f64) -> f64 {
    let s = g1 * g1;
    let c = s / 12.0 + g2 * g2 / 48.0 + 7.0 * s * s / 48.0 - s * g2 / 8.0;
    HALF_LN_2PIE
        .add(ln_of(variance).mul_f64(0.5))
        .add_f64(-c)
        .value()
}

/// Where the entropy is its series: a variance from `SERIES_VARIANCE` with `max(g1², |g2|)` to
/// `SERIES_SHAPE`, where the terms left out are below `10⁻¹⁷`.
pub(crate) const SERIES_VARIANCE: f64 = 2.5e5;
pub(crate) const SERIES_SHAPE: f64 = 4e-6;

/// The entropy `−Σ p ln p` of a unimodal distribution on `low..=high` from the ratios of its
/// neighbouring probabilities alone: with the weights `w(k) = p(k)/p(mode)`, `W = Σ w` and
/// `U = Σ w ln w`, it is `ln W − U/W`. `up(k)` is `p(k + 1)/p(k)` and `down(k)` is
/// `p(k − 1)/p(k)`; a side ends at the end of the support or where `ln w` falls below −60. NaN
/// when more than `budget` weights would be needed.
///
/// The sum of the weights is kept without the 1 of the mode, so that a distribution all but
/// concentrated at one point has its small entropy to its own precision.
pub(crate) fn entropy_sum(
    mode: i64,
    low: i64,
    high: i64,
    up: impl Fn(i64) -> Dd,
    down: impl Fn(i64) -> Dd,
    budget: u64,
) -> f64 {
    let mut rest = Dd::new(0.0);
    let mut u = Dd::new(0.0);
    let mut left = budget;
    for upwards in [true, false] {
        let mut w = Dd::new(1.0);
        let mut k = mode;
        loop {
            if (upwards && k >= high) || (!upwards && k <= low) {
                break;
            }
            if left == 0 {
                return f64::NAN;
            }
            left -= 1;
            if upwards {
                w = w.mul(up(k));
                k += 1;
            } else {
                w = w.mul(down(k));
                k -= 1;
            }
            // (A weight that has left the range has nothing to add.)
            if w.hi.is_nan() || w.hi <= 0.0 {
                break;
            }
            let lw = ln_dd(w.hi).add_f64(w.lo / w.hi);
            rest = rest.add(w);
            u = u.add(w.mul(lw));
            if lw.hi < -60.0 {
                break;
            }
        }
    }
    ln1p(rest).sub(u.div(rest.add_f64(1.0))).value()
}

/// A first guess of a quantile from the normal one `z`, by the Cornish–Fisher expansion to its
/// second term, within `low..=high`.
#[inline]
pub(crate) fn guess(mean: f64, sd: f64, skew: f64, z: f64, low: i64, high: i64) -> i64 {
    let g = mean + sd * (z + skew * (z * z - 1.0) / 6.0);
    if g.is_nan() || g <= low as f64 {
        low
    } else if g >= high as f64 {
        high
    } else {
        g as i64
    }
}

/// `1 − 6p(1 − p)`, the numerator of a Bernoulli trial's excess kurtosis, as `(3s² − 1)/2` of the
/// exact `s = 1 − 2p`.
#[inline]
pub(crate) fn one_minus_6pq(p: f64) -> Dd {
    let (hi, lo) = two_sum(1.0, -2.0 * p);
    let s = Dd { hi, lo };
    s.mul(s).mul_f64(1.5).add_f64(-0.5)
}
