//! What the tests share: sums and moments in double-double on the exact values of the data, the
//! data in order, and the tails of Student's, the chi-squared and the normal distributions at a
//! double-double argument.

use core::cmp::Ordering;

use crate::math::special::Real;
use crate::math::special::dd::{Dd, fast_two_sum, two_sum};
use crate::math::stats::kernel::norm_cdf;
use crate::math::stats::kernel_a::{LN_2, ln_of};
use crate::math::stats::kernel_b::{beta_ratio_pair, gamma_pq};
use crate::sort::quick;

use super::Alternative;

/// `2^e`, for `−1022 ≤ e ≤ 1023`.
#[inline]
pub(super) fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `⌊log₂ |x|⌋` of a finite `x` that is not zero.
#[inline]
pub(super) fn exponent(x: f64) -> i32 {
    let bits = x.to_bits() & (u64::MAX >> 1);
    let biased = (bits >> 52) as i32;
    if biased == 0 {
        // A subnormal: the place of its leading bit.
        -1011 - bits.leading_zeros() as i32
    } else {
        biased - 1023
    }
}

/// A sum accumulated in double-double: the rounding error of each addition is recovered
/// exactly and summed beside the sum.
#[derive(Clone, Copy, Default)]
pub(super) struct Acc {
    hi: f64,
    lo: f64,
}

impl Acc {
    /// Adds `x`.
    #[inline]
    pub(super) fn add(&mut self, x: f64) {
        let (s, e) = two_sum(self.hi, x);
        self.hi = s;
        self.lo += e;
    }

    /// Adds `x`.
    #[inline]
    pub(super) fn add_dd(&mut self, x: Dd) {
        self.add(x.hi);
        self.lo += x.lo;
    }

    /// The sum.
    #[inline]
    pub(super) fn total(&self) -> Dd {
        let (hi, lo) = two_sum(self.hi, self.lo);
        Dd { hi, lo }
    }
}

/// `a − b` of two floats as a double-double, exactly.
#[inline]
pub(super) fn diff(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_sum(a, -b);
    Dd { hi, lo }
}

/// Whether a double-double is positive.
#[inline]
pub(super) fn positive(x: Dd) -> bool {
    x.hi > 0.0 || (x.hi == 0.0 && x.lo > 0.0)
}

/// The order of two double-doubles (normalised, and neither a NaN).
#[inline]
pub(super) fn less(a: Dd, b: Dd) -> bool {
    a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo)
}

/// A float in the total order of the sorts; there is no NaN among those that are sorted.
#[derive(Clone, Copy, PartialEq)]
struct Ordered(f64);

impl Eq for Ordered {}
impl PartialOrd for Ordered {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ordered {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

/// The values of a slice as `f64`s, exactly.
#[inline]
pub(super) fn values<T: Real>(data: &[T]) -> impl Iterator<Item = f64> + Clone + '_ {
    data.iter().map(|x| x.to_f64())
}

/// Whether a datum is NaN.
#[inline]
pub(super) fn any_nan<T: Real>(data: &[T]) -> bool {
    data.iter().any(|x| x.is_nan())
}

/// The data in ascending order; none of them is NaN.
pub(super) fn sorted(data: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut v: Vec<Ordered> = data.map(Ordered).collect();
    quick(&mut v);
    v.into_iter().map(|x| x.0).collect()
}

/// The power of two that takes data of the largest absolute value `max` (finite) to about 1,
/// so that the squares of their deviations neither overflow nor underflow.
#[inline]
pub(super) fn scale_for(max: f64) -> f64 {
    if max == 0.0 || !max.is_finite() {
        1.0
    } else {
        pow2((-exponent(max)).clamp(-1000, 1000))
    }
}

/// The largest absolute value of the data (NaN is passed over, an infinity is the largest).
#[inline]
pub(super) fn max_abs(data: impl Iterator<Item = f64>) -> f64 {
    data.fold(0.0, |m, x| if x.abs() > m { x.abs() } else { m })
}

/// What the t tests need of a sample.
pub(super) enum Moments {
    /// A NaN or an infinity among the data.
    Nan,
    /// All the data are equal: their value, and no spread.
    Flat(Dd),
    /// The mean as `pivot + offset`, the pivot one of the data, and the sum of the squares of
    /// the deviations from the mean.
    Spread { pivot: Dd, offset: Dd, ss: Dd },
}

/// `a − b` of two double-doubles; exact where both are floats.
#[inline]
fn apart(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.hi, -b.hi);
    let (hi, lo) = fast_two_sum(s, e + (a.lo - b.lo));
    Dd { hi, lo }
}

/// The mean and the sum of squared deviations of data given as double-doubles, of which there
/// is at least one.
///
/// The data are taken from the first of them, exactly, before they are summed: a common
/// offset, however large, costs nothing.
pub(super) fn moments(data: impl Iterator<Item = Dd> + Clone) -> Moments {
    let mut acc = Acc::default();
    let mut n = 0usize;
    let mut pivot = Dd::new(0.0);
    let mut flat = true;
    for x in data.clone() {
        if n == 0 {
            pivot = x;
        }
        let d = apart(x, pivot);
        flat &= d.hi == 0.0 && d.lo == 0.0;
        acc.add_dd(d);
        n += 1;
    }
    let total = acc.total();
    if !(total.hi.is_finite() && total.lo.is_finite() && pivot.hi.is_finite()) {
        return Moments::Nan;
    }
    if flat {
        return Moments::Flat(pivot);
    }
    let offset = total.div(Dd::new(n as f64));
    let mut ss = Acc::default();
    for x in data {
        let d = apart(apart(x, pivot), offset);
        ss.add_dd(d.mul(d));
    }
    Moments::Spread {
        pivot,
        offset,
        ss: ss.total(),
    }
}

/// The p-value of a t statistic of the sign of `t` (a double-double, of which only the sign is
/// used) from `r = t²/ν` as a double-double: the tails of Student's distribution of `nu`
/// degrees of freedom, the upper one computed as such.
pub(super) fn t_p_value(t: Dd, r: Dd, nu: f64, alternative: Alternative) -> f64 {
    if r.hi.is_nan() || nu.is_nan() {
        return f64::NAN;
    }
    let ln_r = || {
        if r.hi == 0.0 {
            Dd::new(f64::NEG_INFINITY)
        } else if r.hi == f64::INFINITY {
            Dd::new(f64::INFINITY)
        } else {
            ln_of(r)
        }
    };
    // (P(|T| ≤ |t|), P(|T| > |t|)).
    let (inside, outside) = beta_ratio_pair(0.5, 0.5 * nu, r, ln_r);
    let far = outside.mul_f64(0.5).value();
    let near = inside.mul_f64(0.5).add_f64(0.5).value();
    let up = positive(t);
    let zero = t.hi == 0.0 && t.lo == 0.0;
    match alternative {
        Alternative::TwoSided => outside.value(),
        _ if zero => 0.5,
        Alternative::Greater => {
            if up {
                far
            } else {
                near
            }
        }
        Alternative::Less => {
            if up {
                near
            } else {
                far
            }
        }
    }
    .clamp(0.0, 1.0)
}

/// The upper tail of the chi-squared distribution of `df` degrees of freedom at a
/// double-double `x ≥ 0`.
pub(super) fn chi2_sf(x: Dd, df: f64) -> f64 {
    if x.hi.is_nan() {
        return f64::NAN;
    }
    if !positive(x) {
        return 1.0;
    }
    if x.hi == f64::INFINITY {
        return 0.0;
    }
    gamma_pq(0.5 * df, x.hi, x.mul_f64(0.5), || LN_2.neg()).1
}

/// The p-value of a standard normal deviate `z` given as a double-double.
pub(super) fn normal_p_value(z: Dd, alternative: Alternative) -> f64 {
    if z.hi.is_nan() {
        return f64::NAN;
    }
    match alternative {
        Alternative::Greater => norm_cdf(z.neg()),
        Alternative::Less => norm_cdf(z),
        Alternative::TwoSided => {
            let a = if z.hi > 0.0 { z.neg() } else { z };
            (2.0 * norm_cdf(a)).min(1.0)
        }
    }
}
