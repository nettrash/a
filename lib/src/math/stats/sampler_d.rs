//! The kernels of the samplers of the discrete distributions: an exact Bernoulli trial,
//! inversion and BTPE for the binomial, inversion and PTRS for the Poisson, inversion for the
//! geometric, and inversion and HRUA for the hypergeometric distribution.
//!
//! # The same stream on every platform
//!
//! A sampler's draws are a function of the generator's words through operations whose results
//! the language fixes to the bit, and through nothing else:
//!
//! * integer arithmetic;
//! * `+`, `−`, `×`, `÷` and `√` of `f64`, each rounded once and to nearest by IEEE 754 on every
//!   target, in the order written (the compiler neither reorders nor fuses them), and the exact
//!   `floor`, `abs` and conversions;
//! * the logarithms and the exponential of this file, [`ln`], [`ln1p`], [`phi`] and [`exp`],
//!   which are made of those operations alone, as is Stirling's remainder [`stirling`].
//!
//! No function of the platform's mathematical library is called, and neither is the
//! double-double code of `a::math::special`, whose products are fused where the hardware can and
//! not elsewhere: an acceptance test that compared against it could fall on the other side on
//! another machine, and the streams would part there for good. The one product that has to be
//! exact (the binomial's `(n + 1)p`) is Dekker's, which is error-free with or without a fused
//! multiply-add and uses none.
//!
//! So a comparison such as `ln v ≤ ln f(k) − ln f(m)` has one outcome everywhere, whatever the
//! rounding of its two sides is; and since those sides are computed to some `10⁻¹⁵` of their
//! values (see [`cell`]), the outcome differs from that of the exact comparison with a
//! probability of that order, which is the whole of the departure from the distribution.
//!
//! # The differences of logarithms of factorials
//!
//! The acceptance tests of BTPE, PTRS and HRUA compare with the logarithm of a ratio of
//! probabilities. As a difference of `ln k!` it would lose everything for the large counts: at
//! `n = 2⁵³` each logarithm is near `10¹⁷`. Here each is the sum of terms that are small where
//! the probability is not, each computed relative to its own value: see [`cell`] and
//! [`poisson_ln_pmf`].

use crate::math::random::Rng;

// ---------------------------------------------------------------------------------------------
// Constants (`lib/tests/math/stats/data/gen_d2.py`, mpmath at 400 bits).
// ---------------------------------------------------------------------------------------------

/// The 42 high bits of `ln 2`, so that its product with a binary exponent is exact.
const LN2_HI: f64 = 0.693_147_180_559_890_3;

/// `ln 2 − LN2_HI`.
const LN2_LO: f64 = 5.497_923_018_708_371e-14;

/// `1/ln 2`.
const INV_LN2: f64 = core::f64::consts::LOG2_E;

/// `ln(2π)/2`.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// `2√(2/e)` and `3 − 2√(3/e)`, the constants of the hat of the ratio of uniforms (Stadlober).
const HAT_SCALE: f64 = 1.715_527_769_921_413_5;
const HAT_SHIFT: f64 = 0.898_916_162_058_898_8;

/// Stirling's remainder `S(k) = ln Γ(k) − ((k − 1/2) ln k − k + ln √(2π))` of the integers below
/// 32 (the entry of 0 is not used).
static STIRLING: [f64; 32] = [
    0.0,
    0.081_061_466_795_327_26,
    0.041_340_695_955_409_3,
    0.027_677_925_684_998_34,
    0.020_790_672_103_765_093,
    0.016_644_691_189_821_193,
    0.013_876_128_823_070_748,
    0.011_896_709_945_891_77,
    0.010_411_265_261_972_096,
    0.009_255_462_182_712_733,
    0.008_330_563_433_362_87,
    0.007_573_675_487_951_841,
    0.006_942_840_107_209_53,
    0.006_408_994_188_004_207,
    0.005_951_370_112_758_847_5,
    0.005_554_733_551_962_801,
    0.005_207_655_919_609_640_4,
    0.004_901_395_948_434_738,
    0.004_629_153_749_334_028,
    0.004_385_560_249_232_324,
    0.004_166_319_691_996_922,
    0.003_967_954_218_640_86,
    0.003_787_618_068_444_434_6,
    0.003_622_960_224_683_094_8,
    0.003_472_021_382_978_767,
    0.003_333_155_636_728_093,
    0.003_204_970_228_055_038,
    0.003_086_278_682_608_777_3,
    0.002_976_063_983_550_409,
    0.002_873_449_362_352_466_3,
    0.002_777_674_929_752_693_6,
    0.002_688_078_828_531_143,
];

/// The mean (of the reduced problem: `n·min(p, 1 − p)`, `λ`, `nK/N` after the symmetries) from
/// which a rejection method is used, and below which inversion from 0 is.
const REJECTION_MEAN: f64 = 10.0;

/// A term of an inversion below which the search stops: `2⁻⁷⁵`, far below the grid of the
/// uniform number, in the upper tail (the terms before the mode are above `10⁻¹³`).
const TAIL: f64 = 2.646_977_960_169_688_6e-23;

/// `2⁶⁴` and `2⁵⁴`.
const TWO_64: f64 = 18_446_744_073_709_551_616.0;
const TWO_54: f64 = 18_014_398_509_481_984.0;

// ---------------------------------------------------------------------------------------------
// The elementary functions, in `+ − × ÷` alone.
// ---------------------------------------------------------------------------------------------

/// `2 atanh(s) − 2s` over `s`, as a function of `z = s²` for `z ≤ 0.03`: the series
/// `(2/3)z + (2/5)z² + … + (2/25)z¹²`, whose remainder is below `10⁻¹⁹`.
#[inline]
fn atanh_tail(z: f64) -> f64 {
    const C: [f64; 12] = [
        2.0 / 25.0,
        2.0 / 23.0,
        2.0 / 21.0,
        2.0 / 19.0,
        2.0 / 17.0,
        2.0 / 15.0,
        2.0 / 13.0,
        2.0 / 11.0,
        2.0 / 9.0,
        2.0 / 7.0,
        2.0 / 5.0,
        2.0 / 3.0,
    ];
    let mut t = C[0];
    for c in &C[1..] {
        t = t * z + c;
    }
    t * z
}

/// `ln x` of a positive finite `x`, to about an ulp; `−∞` at 0.
///
/// `x = 2^e m` with `m` in `[√½, √2)`, and with `f = m − 1` and `s = f/(2 + f)`,
/// `ln m = 2 atanh s = f − s(f − R(s²))`.
pub(crate) fn ln(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    // A subnormal is scaled into the normal range first.
    let (x, mut e) = if x < f64::MIN_POSITIVE {
        (x * TWO_54, -54i64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    e += (bits >> 52) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let lm = f - s * (f - atanh_tail(s * s));
    let e = e as f64;
    (e * LN2_LO + lm) + e * LN2_HI
}

/// `ln(1 + r)` for `r > −1`, relative to its value (within 1.5 ulps): from `r` alone below
/// `1/4`, and beyond as `ln w + c/w` of the float `w = 1 + r` and what its rounding lost.
#[inline]
pub(crate) fn ln1p(r: f64) -> f64 {
    if r.abs() < 0.25 {
        let s = r / (2.0 + r);
        r - s * (r - atanh_tail(s * s))
    } else {
        let (w, c) = one_plus(r);
        ln(w) + c / w
    }
}

/// `1 + r` as the float `w` and what its rounding lost, `c`: `1 + r = w + c`.
#[inline]
fn one_plus(r: f64) -> (f64, f64) {
    let w = 1.0 + r;
    (
        w,
        if r > 1.0 {
            1.0 - (w - r)
        } else {
            r - (w - 1.0)
        },
    )
}

/// `φ(r) = ln(1 + r) − r ≤ 0` for `r > −1`, relative to its value: from `r` alone below `1/4`
/// (it is the correction of [`ln1p`] there, within 3 ulps), and the difference beyond, which
/// loses a digit at most (within 16 ulps).
#[inline]
pub(crate) fn phi(r: f64) -> f64 {
    if r.abs() < 0.25 {
        let s = r / (2.0 + r);
        -(s * (r - atanh_tail(s * s)))
    } else {
        let (w, c) = one_plus(r);
        (ln(w) - r) + c / w
    }
}

/// `e^x` for `x ≤ 0`, to about an ulp: `x = k ln 2 + r` with `|r| ≤ (ln 2)/2`, and Taylor's
/// polynomial of degree 13 in `r`.
pub(crate) fn exp(x: f64) -> f64 {
    debug_assert!(x <= 0.0);
    if x < -746.0 {
        return 0.0;
    }
    const C: [f64; 14] = [
        1.0 / 6_227_020_800.0,
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ];
    let k = (x * INV_LN2 + 0.5).floor();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut t = C[0];
    for c in &C[1..] {
        t = t * r + c;
    }
    let k = k as i64;
    if k >= -1022 {
        t * f64::from_bits(((k + 1023) as u64) << 52)
    } else {
        // Into the subnormals in two steps.
        t * f64::from_bits(((k + 54 + 1023) as u64) << 52) * (1.0 / TWO_54)
    }
}

/// Stirling's remainder `S(x) = ln Γ(x) − ((x − 1/2) ln x − x + ln √(2π))` of an integer
/// `x ≥ 1` (given as a float, which above `2⁵³` is the nearest one): the table below 32, and from
/// there the series `1/(12x) − 1/(360x³) + … + 1/(156x¹³)`, whose remainder is below `10⁻²⁴`.
#[inline]
pub(crate) fn stirling(x: f64) -> f64 {
    debug_assert!(x >= 1.0);
    if x < 32.0 {
        return STIRLING[x as usize];
    }
    let w = 1.0 / (x * x);
    let mut t = 1.0 / 156.0;
    t = 691.0 / 360_360.0 - w * t;
    t = 1.0 / 1_188.0 - w * t;
    t = 1.0 / 1_680.0 - w * t;
    t = 1.0 / 1_260.0 - w * t;
    t = 1.0 / 360.0 - w * t;
    t = 1.0 / 12.0 - w * t;
    t / x
}

/// `ln Γ(x) − ln Γ(x + d) + d ln x` for integers `x ≥ 1` and `x + d ≥ 1`: the logarithm of the
/// ratio of two factorials `(x − 1)!/(x + d − 1)!`, without its term `−d ln x`, which the caller
/// joins with those of the other cells into one `ln1p`.
///
/// From `ln Γ(x) = (x − 1/2) ln x − x + ln √(2π) + S(x)` and `ln(x + d) = ln x + ln(1 + d/x)`,
/// with `φ(r) = ln(1 + r) − r`,
///
/// `ln Γ(x) − ln Γ(x + d) + d ln x = −(x + d − 1/2) φ(d/x) − d(d − 1/2)/x + S(x) − S(x + d)`.
///
/// For `|d|` small beside `x` the first term is `d²/(2x)` and the second `−d²/x`: they are of
/// the size of the result and of opposite signs, so the sum keeps all but a bit or two, and no
/// term grows with `x`. The error is some `10⁻¹⁵` of the result.
#[inline]
fn cell(x: u64, d: i64) -> f64 {
    let y = x as i64 + d;
    debug_assert!(x >= 1 && y >= 1);
    let (xf, yf, df) = (x as f64, y as f64, d as f64);
    -(yf - 0.5) * phi(df / xf) - df * (df - 0.5) / xf + (stirling(xf) - stirling(yf))
}

/// `a + b = s + e` exactly (Knuth).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `a·b = p + e` exactly, by Dekker's product of Veltkamp's halves, for factors below `2⁹⁹⁶`
/// whose product does not underflow. No fused multiply-add: the result is the same where the
/// hardware has one.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let split = |x: f64| {
        let t = 134_217_729.0 * x; // 2²⁷ + 1
        let hi = t - (t - x);
        (hi, x - hi)
    };
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

// ---------------------------------------------------------------------------------------------
// Bernoulli
// ---------------------------------------------------------------------------------------------

/// A trial that succeeds with the probability `p` of `[0, 1]`, exactly: `U < p` of a uniform real
/// `U` whose binary digits are the generator's words, as many as the comparison needs.
///
/// `p·2⁶⁴` is `i + f` with an integer `i` and a fraction `f`, both exact. A word below `i`
/// succeeds and one above fails; a word equal to `i` (one case in `2⁶⁴`) leaves the question to
/// the next word and `f`. No word is drawn for a `p` of 0 or 1, and one word is but for that one
/// case.
#[inline]
pub(crate) fn bernoulli<R: Rng + ?Sized>(rng: &mut R, p: f64) -> bool {
    debug_assert!((0.0..=1.0).contains(&p));
    if p >= 1.0 {
        return true;
    }
    let mut p = p;
    // The fraction loses a bit at least at each turn (64 of them but for a subnormal), so the
    // loop ends.
    while p > 0.0 {
        let x = p * TWO_64;
        let i = x as u64;
        let w = rng.next_u64();
        if w != i {
            return w < i;
        }
        p = x - i as f64;
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Binomial
// ---------------------------------------------------------------------------------------------

/// A binomial variate of `n ≤ 2⁵³` trials of the probability `p` of `[0, 1]`.
///
/// With `r = min(p, 1 − p)` (the count is that of the rarer outcome, taken from `n` at the end
/// when that is the failure): inversion from 0 while `nr < 10`, BTPE from there. Nothing is
/// drawn where all the probability is at one point.
pub(crate) fn binomial<R: Rng + ?Sized>(rng: &mut R, n: u64, p: f64) -> i64 {
    debug_assert!((0.0..=1.0).contains(&p) && n <= 1 << 53);
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p == 1.0 {
        return n as i64;
    }
    // 1 − p is exact from 1/2 on.
    let flip = p > 0.5;
    let r = if flip { 1.0 - p } else { p };
    let x = if n as f64 * r < REJECTION_MEAN {
        binomial_inversion(rng, n, r)
    } else {
        btpe(rng, n, r)
    };
    if flip { n as i64 - x } else { x }
}

/// The binomial by inversion (BINV of Kachitvichyanukul and Schmeiser): one uniform number, and
/// a search upwards from 0 through the probabilities, each from the last by
/// `f(k) = f(k − 1) (r/q)(n − k + 1)/k`, from `f(0) = q^n = exp(n ln(1 − r))`.
fn binomial_inversion<R: Rng + ?Sized>(rng: &mut R, n: u64, r: f64) -> i64 {
    let q = 1.0 - r;
    let s = r / q;
    let mut f = exp(n as f64 * ln1p(-r));
    let mut u = rng.f64();
    let mut k = 0u64;
    loop {
        if u < f || k == n {
            return k as i64;
        }
        u -= f;
        k += 1;
        f *= s * ((n - k + 1) as f64 / k as f64);
        if f < TAIL {
            return k as i64;
        }
    }
}

/// The binomial by BTPE (Kachitvichyanukul and Schmeiser, "Binomial random variate generation",
/// CACM 31, 1988), for `r ≤ 1/2` and `nr ≥ 10`: rejection from a hat of a triangle, two
/// parallelograms and two exponential tails, two uniform numbers a trial.
///
/// It is the algorithm of the paper in a form that holds to `n = 2⁵³`:
///
/// * every abscissa is carried as its distance from the mode `m = ⌊(n + 1)r⌋`, which is a small
///   float, and the variate is `m` plus the floor of such a distance, in integers: at `2⁵²` a
///   float has no fraction left for the paper's `⌊x⌋`;
/// * `(n + 1)r` is an exact double-double (Dekker's product), so that `m` is the mode and the
///   fraction `e = (n + 1)r − m` is known, on which the exact test depends;
/// * the exact test of the paper's step 5.3, `ln v ≤ ln f(y) − ln f(m)`, has its right side from
///   [`cell`]: with `d = y − m`,
///   `cell(m + 1, d) + cell(n − m + 1, −d) − d ln(1 + (1 − e − r)/((n − m + 1) r))`.
fn btpe<R: Rng + ?Sized>(rng: &mut R, n: u64, r: f64) -> i64 {
    let nf = n as f64;
    let q = 1.0 - r;
    // fm = (n + 1) r = m + e0, exactly but for the rounding of the fraction.
    let (ph, pl) = two_prod(nf, r);
    let (fm, sl) = two_sum(ph, r);
    let lo = sl + pl;
    let mut mf = fm.floor();
    let mut e0 = (fm - mf) + lo;
    if e0 < 0.0 {
        mf -= 1.0;
        e0 += 1.0;
    } else if e0 >= 1.0 {
        mf += 1.0;
        e0 -= 1.0;
    }
    let m = mf as i64;
    let n = n as i64;

    let nrq = nf * r * q;
    let p1 = (2.195 * nrq.sqrt() - 4.6 * q).floor() + 0.5;
    // The ends of the parallelograms, from the mode: xl − m and xr − m.
    let dl = 0.5 - p1;
    let dr = 0.5 + p1;
    let c = 0.134 + 20.5 / (15.3 + mf);
    let al = (e0 - dl) / (fm - (mf + dl) * r);
    let laml = al * (1.0 + 0.5 * al);
    let ar = (dr - e0) / ((mf + dr) * q);
    let lamr = ar * (1.0 + 0.5 * ar);
    let p2 = p1 * (1.0 + 2.0 * c);
    let p3 = p2 + c / laml;
    let p4 = p3 + c / lamr;
    // (x1 q − x2 r)/(x2 r) of x1 = m + 1 and x2 = n − m + 1, whose numerator is 1 − e0 − r.
    let eps = (1.0 - e0 - r) / ((n - m + 1) as f64 * r);
    let s = r / q;

    loop {
        let u = rng.f64() * p4;
        let mut v = rng.open_f64();
        let d;
        if u <= p1 {
            // The triangle: accepted at once.
            return m + (0.5 - p1 * v + u).floor() as i64;
        } else if u <= p2 {
            // The parallelograms.
            let x = dl + (u - p1) / c;
            v = v * c + 1.0 - (0.5 - x).abs() / p1;
            if v > 1.0 {
                continue;
            }
            d = x.floor() as i64;
        } else if u <= p3 {
            // The left tail.
            let x = (dl + ln(v) / laml).floor();
            if x < -mf {
                continue;
            }
            d = x as i64;
            v = v * (u - p2) * laml;
        } else {
            // The right tail.
            let x = (dr - ln(v) / lamr).floor();
            if x > (n - m) as f64 {
                continue;
            }
            d = x as i64;
            v = v * (u - p3) * lamr;
        }
        let y = m + d;
        let k = d.unsigned_abs() as f64;
        if !(k > 20.0 && k < 0.5 * nrq - 1.0) {
            // Near the mode, or far out in a tail: f(y)/f(m) from the ratios of neighbours.
            let mut f = 1.0;
            if d > 0 {
                for i in m + 1..=y {
                    f *= s * ((n - i + 1) as f64 / i as f64);
                }
            } else {
                for i in y + 1..=m {
                    f /= s * ((n - i + 1) as f64 / i as f64);
                }
            }
            if v > f {
                continue;
            }
            return y;
        }
        // The squeeze, then the exact test.
        let rho = (k / nrq) * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / nrq + 0.5);
        let t = -(k * k) / (2.0 * nrq);
        let a = ln(v);
        if a < t - rho {
            return y;
        }
        if a > t + rho {
            continue;
        }
        let df = d as f64;
        let g = cell(m as u64 + 1, d) + cell((n - m) as u64 + 1, -d) - df * ln1p(eps);
        if a <= g {
            return y;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Poisson
// ---------------------------------------------------------------------------------------------

/// The logarithm of the Poisson probability of `k ≥ 0` at the mean `λ`, with `d = λ − k` given
/// (it is known more closely than the difference of the floats): `−λ` at 0, and
/// `k φ(d/k) − ln(2πk)/2 − S(k)` from 1 on, which is `k ln λ − λ − ln k!` with
/// `ln k! = k ln k − k + ln(2πk)/2 + S(k)`. No term is larger than the result.
#[inline]
fn poisson_ln_pmf(k: f64, mean: f64, d: f64) -> f64 {
    if k == 0.0 {
        return -mean;
    }
    k * phi(d / k) - (HALF_LN_2PI + 0.5 * ln(k)) - stirling(k)
}

/// A Poisson variate of the mean `mean`, for every finite `mean ≥ 0`:
///
/// * 0 for a mean of 0, and nothing drawn;
/// * below 10, inversion: one uniform number and a search upwards from 0 through the
///   probabilities, from `e^(−mean)` by this file's exponential;
/// * from 10, PTRS (Hörmann, "The transformed rejection method for generating Poisson random
///   variables", Insurance: Mathematics and Economics 12, 1993), two uniform numbers a trial and
///   about 1.2 trials a variate whatever the mean. The variate is `⌊mean⌋` plus an integer
///   offset, so that it is an integer of full resolution above `2⁵³` too, and the acceptance
///   test is [`poisson_ln_pmf`] of that offset;
/// * a variate above `i64::MAX` is returned as `i64::MAX`. That takes a mean of some `2⁶³`; from
///   a mean of `2⁶⁴` every variate is, and nothing is drawn.
///
/// The negative binomial sampler is this with a gamma variate for the mean.
pub(crate) fn poisson_draw<R: Rng + ?Sized>(rng: &mut R, mean: f64) -> i64 {
    debug_assert!(mean >= 0.0 && mean.is_finite());
    if mean < REJECTION_MEAN {
        if mean <= 0.0 {
            return 0;
        }
        let mut f = exp(-mean);
        let mut u = rng.f64();
        let mut k = 0i64;
        loop {
            if u < f {
                return k;
            }
            u -= f;
            k += 1;
            f *= mean / k as f64;
            if f < TAIL {
                return k;
            }
        }
    }
    if mean >= TWO_64 {
        return i64::MAX;
    }
    let base = mean.floor();
    let frac = mean - base;
    let base = base as i128;
    let b = 0.931 + 2.53 * mean.sqrt();
    let a = -0.059 + 0.024_83 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.open_f64() - 0.5;
        let v = rng.open_f64();
        let us = 0.5 - u.abs();
        // k − ⌊mean⌋ of the paper's k = ⌊(2a/us + b)u + mean + 0.43⌋.
        let j = ((2.0 * a / us + b) * u + (frac + 0.43)).floor();
        let k = base + j as i128;
        if us >= 0.07 && v <= vr {
            return clamp(k);
        }
        if k < 0 || (us < 0.013 && v > us) {
            continue;
        }
        let lhs = ln(v * inv_alpha / (a / (us * us) + b));
        if lhs <= poisson_ln_pmf(k as f64, mean, frac - j) {
            return clamp(k);
        }
    }
}

/// `k` as an `i64`, `i64::MAX` above it.
#[inline]
fn clamp(k: i128) -> i64 {
    if k > i64::MAX as i128 {
        i64::MAX
    } else {
        k as i64
    }
}

// ---------------------------------------------------------------------------------------------
// Geometric
// ---------------------------------------------------------------------------------------------

/// A geometric variate, the number of failures before a success of the probability `p` of
/// `(0, 1]`: `⌊ln U / ln(1 − p)⌋` of a uniform `U` of the open `(0, 1)`, with `ln(1 − p)` from
/// `p` itself (`ln1p`), so that a `p` down to the least positive float keeps its scale. A
/// quotient beyond an `i64` (`p` below some `10⁻¹⁷`) is `i64::MAX`. Nothing is drawn for
/// `p = 1`.
pub(crate) fn geometric<R: Rng + ?Sized>(rng: &mut R, p: f64) -> i64 {
    debug_assert!(p > 0.0 && p <= 1.0);
    if p >= 1.0 {
        return 0;
    }
    // Both logarithms are negative, and the conversion of the quotient is its floor, i64::MAX
    // from 2⁶³ on.
    (ln(rng.open_f64()) / ln1p(-p)) as i64
}

// ---------------------------------------------------------------------------------------------
// Hypergeometric
// ---------------------------------------------------------------------------------------------

/// A hypergeometric variate: the successes in `draws` draws without replacement from a
/// population of `population ≤ 2⁵³` with `successes` successes.
///
/// By the symmetries (the rarer kind for the successes, the smaller of the sample and what it
/// leaves for the draws, and the two exchanged so that the first is the smaller) the problem is
/// that of `g ≤ m ≤ N/2`, whose support starts at 0 and whose mean is `gm/N`: inversion from 0
/// while the mean is below 10, HRUA from there. Nothing is drawn where all the probability is at
/// one point.
pub(crate) fn hypergeometric<R: Rng + ?Sized>(
    rng: &mut R,
    population: u64,
    successes: u64,
    draws: u64,
) -> i64 {
    debug_assert!(population <= 1 << 53 && successes <= population && draws <= population);
    let failures = population - successes;
    let g = successes.min(failures);
    let m = draws.min(population - draws);
    let z = if g == 0 || m == 0 {
        0
    } else {
        let (g, m) = (g.min(m), g.max(m));
        if (g as u128 * m as u128) < 10 * population as u128 {
            hypergeometric_inversion(rng, population, g, m)
        } else {
            hrua(rng, population, g, m)
        }
    };
    // z counts the rarer kind among the smaller part: back to the successes among the draws.
    let z = if successes > failures { m - z } else { z };
    (if m < draws { successes - z } else { z }) as i64
}

/// The hypergeometric by inversion (HIN of Kachitvichyanukul and Schmeiser, "Computer generation
/// of hypergeometric random variates", 1985), for `1 ≤ g ≤ m ≤ N/2` and a mean below 10: one
/// uniform number and a search upwards from 0.
///
/// The first probability is `C(N − m, g)/C(N, g)`, whose logarithm is
/// `[ln Γ(v) − ln Γ(v − g)] − [ln Γ(t) − ln Γ(t − g)]` with `t = N + 1` and `v = N − m + 1`, that
/// is `cell(v, −g) − cell(t, −g) + g ln(1 − m/t)`: three terms of the size of the mean at most,
/// where the four logarithms of factorials are near `10¹⁷` for a large population.
fn hypergeometric_inversion<R: Rng + ?Sized>(rng: &mut R, nn: u64, g: u64, m: u64) -> u64 {
    let t = nn + 1;
    let v = nn - m + 1;
    let gi = g as i64;
    let l = cell(v, -gi) - cell(t, -gi) + g as f64 * ln1p(-(m as f64) / t as f64);
    let mut f = exp(l.min(0.0));
    let rest = nn - g - m;
    let mut u = rng.f64();
    let mut k = 0u64;
    loop {
        if u < f || k == g {
            return k;
        }
        u -= f;
        f *= ((g - k) as f64 * (m - k) as f64) / ((k + 1) as f64 * (rest + k + 1) as f64);
        k += 1;
        if f < TAIL {
            return k;
        }
    }
}

/// The hypergeometric by HRUA (Stadlober, "The ratio of uniforms approach for generating
/// discrete random variates", J. Comput. Appl. Math. 31, 1990), for `1 ≤ g ≤ m ≤ N/2` and a mean
/// of 10 or more: the ratio of uniforms under the hat of centre `μ + 1/2` and half-width
/// `(2√(2/e) √(σ² + 1/2) + 3 − 2√(3/e))/2`, two uniform numbers a trial.
///
/// As in [`btpe`], the abscissa is carried as its distance from `⌊μ⌋` (`μ = gm/N` is an exact
/// quotient with a remainder), and the test `2 ln X ≤ ln f(z) − ln f(mode)` has its right side
/// from [`cell`]: with the cells `x₁ = M + 1`, `x₂ = g − M + 1`, `x₃ = m − M + 1` and
/// `x₄ = N − g − m + M + 1` of the mode `M` and `d = z − M`,
/// `cell(x₁, d) + cell(x₂, −d) + cell(x₃, −d) + cell(x₄, d) − d ln(1 + (x₁x₄ − x₂x₃)/(x₂x₃))`,
/// the last numerator an exact integer.
fn hrua<R: Rng + ?Sized>(rng: &mut R, nn: u64, g: u64, m: u64) -> u64 {
    let prod = g as u128 * m as u128;
    let base = (prod / nn as u128) as i64;
    let frac = (prod % nn as u128) as f64 / nn as f64;
    let d4 = g as f64 / nn as f64;
    let var = (nn - m) as f64 * m as f64 * d4 * (1.0 - d4) / (nn - 1) as f64;
    let d7 = (var + 0.5).sqrt();
    let d8 = HAT_SCALE * d7 + HAT_SHIFT;
    let centre = frac + 0.5;
    // Nothing is taken from 16 standard deviations above the mean on.
    let cut = (centre + 16.0 * d7).floor();
    let mode = ((m as u128 + 1) * (g as u128 + 1) / (nn as u128 + 2)) as i64;
    let x = [
        mode as u64 + 1,
        g - mode as u64 + 1,
        m - mode as u64 + 1,
        nn - g - m + mode as u64 + 1,
    ];
    let den = x[1] as u128 * x[2] as u128;
    let num = (x[0] as u128 * x[3] as u128) as i128 - den as i128;
    let l = ln1p(num as f64 / den as f64);
    loop {
        let xu = rng.open_f64();
        let yu = rng.f64();
        let w = (centre + d8 * (yu - 0.5) / xu).floor();
        if w >= cut || w < -(base as f64) || w > (g as i64 - base) as f64 {
            continue;
        }
        let z = base + w as i64;
        let d = z - mode;
        let t = cell(x[0], d) + cell(x[1], -d) + cell(x[2], -d) + cell(x[3], d) - d as f64 * l;
        // The two squeezes of 2 ln X, then the logarithm itself.
        if xu * (4.0 - xu) - 3.0 <= t {
            return z as u64;
        }
        if xu * (xu - t) >= 1.0 {
            continue;
        }
        if 2.0 * ln(xu) <= t {
            return z as u64;
        }
    }
}
