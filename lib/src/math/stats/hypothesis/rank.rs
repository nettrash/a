//! The rank tests: Mann and Whitney's U test of two samples, and Wilcoxon's signed-rank test
//! of one sample or of pairs.

use core::cmp::Ordering;

use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::stats::kernel::prod;
use crate::math::stats::kernel_c::{ratio, wide};
use crate::math::stats::{Ties, ranks};
use crate::sort::quick;

use super::Alternative;
use super::sums::{Acc, any_nan, diff, normal_p_value, pow2, sorted, values};

/// The most values of U for which its exact distribution is counted.
const U_CELLS: u128 = 1 << 18;

/// The most differences for which the exact distribution of the signed-rank statistic is
/// counted, and the most additions that may take.
const SIGNED_EXACT: usize = 100;
const SIGNED_COST: u128 = 50_000_000;

/// The result of the Mann–Whitney U test.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, mann_whitney_u};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let y = [4.8_f64, 5.2, 4.7, 5.0, 5.15, 4.6, 5.4, 4.95];
/// let r = mann_whitney_u(&x, &y, true, Alternative::TwoSided).unwrap();
/// assert_eq!(r.statistic, 47.0);
/// assert!(r.exact);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MannWhitney<T> {
    /// The U statistic of the first sample: the number of pairs `(x, y)` with `x > y`, a tied
    /// pair counting one half.
    pub statistic: T,
    /// The probability, under the null hypothesis, of a statistic at least as extreme in the
    /// direction of the alternative.
    pub p_value: T,
    /// Whether the p-value is of the exact distribution of U, and not of its normal
    /// approximation.
    pub exact: bool,
}

/// The result of Wilcoxon's signed-rank test.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Zeros, wilcoxon};
///
/// let d = [1.5_f64, -0.4, 2.1, 0.9, -0.2, 3.0, 1.1, 0.6];
/// let r = wilcoxon(&d, Zeros::Discard, false, Alternative::TwoSided).unwrap();
/// assert_eq!((r.statistic, r.minus, r.count), (33.0, 3.0, 8));
/// assert_eq!(r.p_value, 0.0390625);
/// assert!(r.exact);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wilcoxon<T> {
    /// `W⁺`, the sum of the ranks of the positive differences.
    pub statistic: T,
    /// `W⁻`, the sum of the ranks of the negative differences.
    pub minus: T,
    /// The probability, under the null hypothesis, of a statistic at least as extreme in the
    /// direction of the alternative.
    pub p_value: T,
    /// The number of differences that are not zero.
    pub count: usize,
    /// Whether the p-value is of the exact distribution of `W⁺` over the signs of the
    /// differences, and not of its normal approximation.
    pub exact: bool,
}

/// What Wilcoxon's signed-rank test does with the differences that are zero.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Zeros, wilcoxon};
///
/// let d = [0.0_f64, 1.0, -2.0, 3.0, 4.0];
/// let discard = wilcoxon(&d, Zeros::Discard, false, Alternative::TwoSided).unwrap();
/// let pratt = wilcoxon(&d, Zeros::Pratt, false, Alternative::TwoSided).unwrap();
/// // The ranks of 1, 2, 3, 4 without the zero, and 2, 3, 4, 5 with it.
/// assert_eq!((discard.statistic, discard.minus), (8.0, 2.0));
/// assert_eq!((pratt.statistic, pratt.minus), (11.0, 3.0));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Zeros {
    /// Wilcoxon's own method: the zeros are dropped before the ranking (SciPy's
    /// `zero_method='wilcox'`, and R's).
    #[default]
    Discard,
    /// Pratt's method: the zeros are ranked with the rest, at the bottom, and their ranks are
    /// then left out of both sums (SciPy's `zero_method='pratt'`).
    Pratt,
}

/// The sign that the continuity correction of a difference from its mean takes.
#[inline]
fn correction(num: Dd, alternative: Alternative) -> f64 {
    match alternative {
        Alternative::Greater => 0.5,
        Alternative::Less => -0.5,
        Alternative::TwoSided => {
            if num.hi > 0.0 {
                0.5
            } else if num.hi < 0.0 {
                -0.5
            } else {
                0.0
            }
        }
    }
}

/// `C(n1 + n2, n1)`, if it is below `2¹²⁶`.
fn orders(n1: usize, n2: usize) -> Option<u128> {
    let (m, other) = (n1.min(n2) as u128, n1.max(n2) as u128);
    let mut c: u128 = 1;
    for i in 1..=m {
        // c·(n + i)/i, the product divided before it is formed: it may not fit where the
        // quotient does.
        let (q, r) = (c / i, c % i);
        c = q.checked_mul(other + i)?.checked_add(r * (other + i) / i)?;
    }
    (c >> 126 == 0).then_some(c)
}

/// The number of the orders of two samples without ties that give each value of U: the
/// coefficients of the Gaussian binomial `Π (1 − q^(n+i))/(1 − q^i)`, `i = 1, …, m`, with `m`
/// the smaller size and `n` the larger.
fn u_counts(n1: usize, n2: usize) -> Vec<u128> {
    let (m, other) = (n1.min(n2), n1.max(n2));
    let len = m * other + 1;
    let mut c = vec![0u128; len];
    c[0] = 1;
    for i in 1..=m {
        // Up to the degree i·n of this step's polynomial: the division by 1 − q^i, a running
        // sum, then the product with 1 − q^(n+i).
        let top = i * other;
        for u in i..=top {
            c[u] += c[u - i];
        }
        let step = other + i;
        for u in (step..=top).rev() {
            c[u] = c[u].wrapping_sub(c[u - step]);
        }
    }
    c
}

/// The Mann–Whitney U test (Wilcoxon's rank-sum test) of the null hypothesis that two samples
/// are of the same distribution, against one of them tending to the larger values. The
/// statistic is `U₁ = R₁ − n₁(n₁ + 1)/2`, with `R₁` the sum of the ranks of `x` in the pooled
/// sample (ties share the mean of their ranks): the number of pairs with `x > y`.
/// [`Alternative::Greater`] is that `x` tends to the larger values. `None` if a sample is
/// empty.
///
/// SciPy's `mannwhitneyu(x, y, use_continuity=continuity, alternative=…)`, whose statistic
/// this is. The p-value is:
///
/// * exact where there are no ties, `C(n₁ + n₂, n₁) < 2¹²⁶` and `n₁n₂ < 2¹⁸` (sizes up to 64
///   and 65, or one of 8 and the other up to 32 767): the share of the orders of the pooled sample
///   with a statistic at least as extreme, from their exact counts in integers, rounded once
///   (SciPy's `method='exact'`; its `'auto'` takes the exact distribution only where a sample
///   has no more than 8 data). The two-sided p-value is twice the smaller tail, at most 1;
/// * otherwise of the normal approximation with the variance corrected for ties,
///   `n₁n₂/12·(N + 1 − Σ(t³ − t)/(N(N − 1)))` for `N = n₁ + n₂` and ties of the sizes `t`, and
///   with the continuity correction of 1/2 towards the mean if `continuity` (SciPy's
///   `method='asymptotic'`). The deviate is formed in double-double, and the p-value is the
///   normal tail at it, within 2 ulps of that definition. If all the data are equal, the
///   p-value is 1.
///
/// A NaN among the data gives a NaN statistic and p-value. Infinities are data like any
/// other.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, mann_whitney_u};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let y = [4.8_f64, 5.2, 4.7, 5.0, 5.15, 4.6, 5.4, 4.95];
/// let r = mann_whitney_u(&x, &y, true, Alternative::TwoSided).unwrap();
/// assert_eq!(r.statistic, 47.0);
/// assert!(r.exact);
/// // 186 of the 6435 orders.
/// assert!((r.p_value - 186.0 / 6435.0).abs() < 1e-16);
/// // With ties, the normal approximation.
/// let t = mann_whitney_u(
///     &[1.0_f64, 2.0, 2.0, 3.0, 5.0],
///     &[2.0, 4.0, 4.0, 6.0, 7.0, 8.0],
///     true,
///     Alternative::TwoSided,
/// )
/// .unwrap();
/// assert_eq!(t.statistic, 5.0);
/// assert!(!t.exact);
/// assert!((t.p_value - 0.07934368319771502).abs() < 1e-15);
/// ```
pub fn mann_whitney_u<T: Real>(
    x: &[T],
    y: &[T],
    continuity: bool,
    alternative: Alternative,
) -> Option<MannWhitney<T>> {
    let (n1, n2) = (x.len(), y.len());
    if n1 == 0 || n2 == 0 {
        return None;
    }
    if any_nan(x) || any_nan(y) {
        return Some(MannWhitney {
            statistic: T::NAN,
            p_value: T::NAN,
            exact: false,
        });
    }
    let pooled: Vec<f64> = values(x).chain(values(y)).collect();
    let rank = ranks(&pooled, Ties::Average);
    let mut r1 = Acc::default();
    for r in &rank[..n1] {
        r1.add(*r);
    }
    let (f1, f2) = (n1 as f64, n2 as f64);
    // U₁ = R₁ − n₁(n₁ + 1)/2.
    let u1 = r1.total().sub(prod(f1, f1 + 1.0).mul_f64(0.5));
    // Σ(t³ − t) over the ties.
    let order = sorted(pooled.into_iter());
    let mut tie_term = 0u128;
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && order[end] == order[start] {
            end += 1;
        }
        let t = (end - start) as u128;
        tie_term += t * t * t - t;
        start = end;
    }
    let cells = n1 as u128 * n2 as u128;
    let total = if tie_term == 0 && cells < U_CELLS {
        orders(n1, n2)
    } else {
        None
    };
    let (p, exact) = if let Some(total) = total {
        let counts = u_counts(n1, n2);
        let u = u1.value() as usize;
        let top = counts.len() - 1;
        // P(U ≥ v), and P(U ≤ v) which is P(U ≥ n₁n₂ − v).
        let upper = |v: usize| -> u128 { counts[v..].iter().sum() };
        let tail = match alternative {
            Alternative::Greater => upper(u),
            Alternative::Less => upper(top - u),
            Alternative::TwoSided => upper(u.max(top - u)),
        };
        let p = ratio(wide(tail), wide(total));
        if alternative == Alternative::TwoSided {
            ((2.0 * p).min(1.0), true)
        } else {
            (p, true)
        }
    } else {
        let nn = f1 + f2;
        let mean = prod(f1, f2).mul_f64(0.5);
        // n₁n₂/12·(N + 1 − Σ(t³ − t)/(N(N − 1))).
        let var = Dd::new(nn + 1.0)
            .sub(wide(tie_term).div(prod(nn, nn - 1.0)))
            .mul(prod(f1, f2))
            .div(Dd::new(12.0));
        let p = if var.hi <= 0.0 {
            1.0
        } else {
            let num = u1.sub(mean);
            let num = if continuity {
                num.add_f64(-correction(num, alternative))
            } else {
                num
            };
            normal_p_value(num.div(var.sqrt()), alternative)
        };
        (p, false)
    };
    Some(MannWhitney {
        statistic: T::from_f64(u1.value()),
        p_value: T::from_f64(p),
        exact,
    })
}

/// A difference with its absolute value, in the order of the absolute values.
#[derive(Clone, Copy)]
struct Item {
    abs: Dd,
    /// −1, 0 or 1.
    sign: i8,
}

impl PartialEq for Item {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Item {
    fn cmp(&self, other: &Self) -> Ordering {
        let (a, b) = (self.abs, other.abs);
        a.hi.partial_cmp(&b.hi)
            .unwrap_or(Ordering::Equal)
            .then(a.lo.partial_cmp(&b.lo).unwrap_or(Ordering::Equal))
    }
}

/// The test of differences given as double-doubles.
fn signed_rank<T: Real>(
    diffs: impl Iterator<Item = Dd>,
    zeros: Zeros,
    continuity: bool,
    alternative: Alternative,
) -> Option<Wilcoxon<T>> {
    let mut items = Vec::new();
    let (mut all, mut nan) = (0usize, false);
    for d in diffs {
        all += 1;
        nan |= d.hi.is_nan() || d.lo.is_nan();
        let sign = if d.hi > 0.0 {
            1
        } else if d.hi < 0.0 {
            -1
        } else {
            0
        };
        if sign != 0 || zeros == Zeros::Pratt {
            let abs = if sign < 0 { d.neg() } else { d };
            items.push(Item { abs, sign });
        }
    }
    if all == 0 {
        return None;
    }
    if nan {
        return Some(Wilcoxon {
            statistic: T::NAN,
            minus: T::NAN,
            p_value: T::NAN,
            count: 0,
            exact: false,
        });
    }
    quick(&mut items);
    // Twice the mean rank of each run of equal absolute values: integers.
    let n = items.len();
    let mut doubled = Vec::with_capacity(n);
    let (mut plus, mut minus) = (0u128, 0u128);
    let (mut tie_term, mut n_zero) = (0u128, 0u128);
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && items[end] == items[start] {
            end += 1;
        }
        let rank2 = (start + 1 + end) as u128;
        let t = (end - start) as u128;
        if items[start].sign == 0 {
            // Pratt's zeros: ranked, and counted neither in the sums nor among the ties.
            n_zero = t;
        } else {
            tie_term += t * t * t - t;
            for item in &items[start..end] {
                doubled.push(rank2 as usize);
                if item.sign > 0 {
                    plus += rank2;
                } else {
                    minus += rank2;
                }
            }
        }
        start = end;
    }
    let count = doubled.len();
    if count == 0 {
        return None;
    }
    let span: u128 = plus + minus;
    let (p, exact) = if count <= SIGNED_EXACT && span * count as u128 <= SIGNED_COST {
        // The number of the 2^count choices of signs that give each doubled sum.
        let span = span as usize;
        let mut c = vec![0u128; span + 1];
        c[0] = 1;
        let mut top = 0;
        for r in &doubled {
            top += r;
            for s in (*r..=top).rev() {
                c[s] += c[s - r];
            }
        }
        let w = plus as usize;
        let upper: u128 = c[w..].iter().sum();
        let lower: u128 = c[..=w].iter().sum();
        let tail = match alternative {
            Alternative::Greater => upper,
            Alternative::Less => lower,
            Alternative::TwoSided => upper.min(lower),
        };
        // Over 2^count, exactly.
        let s = pow2(-(count as i32));
        let t = wide(tail);
        let p = t.hi * s + t.lo * s;
        if alternative == Alternative::TwoSided {
            ((2.0 * p).min(1.0), true)
        } else {
            (p, true)
        }
    } else {
        // Four times the mean and 24 times the variance, as integers.
        let cube = |k: u128| k * (k + 1) * (2 * k + 1);
        let nu = n as u128;
        let mean4 = nu * (nu + 1) - n_zero * (n_zero + 1);
        let var24 = 2 * (cube(nu) - cube(n_zero)) - tie_term;
        // W⁺ − mean = (2·plus − mean4)/4.
        let num = wide(2 * plus).sub(wide(mean4)).mul_f64(0.25);
        let num = if continuity {
            num.add_f64(-correction(num, alternative))
        } else {
            num
        };
        let sd = wide(var24).div(Dd::new(48.0)).sqrt();
        (normal_p_value(num.div(sd), alternative), false)
    };
    Some(Wilcoxon {
        statistic: T::from_f64(wide(plus).mul_f64(0.5).value()),
        minus: T::from_f64(wide(minus).mul_f64(0.5).value()),
        p_value: T::from_f64(p),
        count,
        exact,
    })
}

/// Wilcoxon's signed-rank test of the null hypothesis that the distribution of the
/// differences `d` is symmetric about zero. The absolute values of the differences are ranked
/// (equal ones share the mean of their ranks), and the statistic is `W⁺`, the sum of the ranks
/// of the positive ones; `W⁻`, that of the negative ones, is returned beside it.
/// [`Alternative::Greater`] is that the differences tend to be positive. `None` for no
/// differences, and where all of them are zero.
///
/// SciPy's `wilcoxon(d, zero_method=…, correction=continuity, alternative=…)`. SciPy returns
/// `min(W⁺, W⁻)` as the statistic of the two-sided test and `W⁺` for the one-sided ones; R
/// returns `W⁺`, as here. The p-value is:
///
/// * exact for up to 100 differences that are not zero: the share of the `2ⁿ` choices of
///   their signs with a `W⁺` at least as extreme, from exact counts in integers and rounded
///   once. The ranks are the observed ones, so that it is exact with ties and with Pratt's
///   zeros too (the permutation distribution: SciPy's `method='exact'` without ties or zeros,
///   and what its `'auto'` computes with them for up to 13 differences). The two-sided p-value
///   is twice the smaller tail, at most 1;
/// * otherwise of the normal approximation with the mean `n(n + 1)/4` and the variance
///   `n(n + 1)(2n + 1)/24 − Σ(t³ − t)/48` (both less the part of Pratt's zeros), with the
///   continuity correction of 1/2 towards the mean if `continuity` (SciPy's
///   `method='asymptotic'`); within 2 ulps of that definition.
///
/// A NaN among the differences gives a NaN statistic and p-value.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Zeros, wilcoxon};
///
/// let d = [1.5_f64, -0.4, 2.1, 0.9, -0.2, 3.0, 1.1, 0.6];
/// let r = wilcoxon(&d, Zeros::Discard, false, Alternative::TwoSided).unwrap();
/// assert_eq!((r.statistic, r.minus), (33.0, 3.0));
/// // 10 of the 256 choices of signs are as far from the mean, 18.
/// assert_eq!(r.p_value, 10.0 / 256.0);
/// let g = wilcoxon(&d, Zeros::Discard, false, Alternative::Greater).unwrap();
/// assert_eq!(g.p_value, 5.0 / 256.0);
/// assert_eq!(wilcoxon(&[0.0_f64, 0.0], Zeros::Discard, false, Alternative::TwoSided), None);
/// ```
pub fn wilcoxon<T: Real>(
    d: &[T],
    zeros: Zeros,
    continuity: bool,
    alternative: Alternative,
) -> Option<Wilcoxon<T>> {
    signed_rank(values(d).map(Dd::new), zeros, continuity, alternative)
}

/// Wilcoxon's signed-rank test of paired samples: [`wilcoxon`] of the differences
/// `x[i] − y[i]`, which are formed exactly (two data that differ have a difference that is not
/// zero, and differences are tied only where they are equal). `None` if the samples are not
/// of the same length.
///
/// SciPy's `wilcoxon(x, y, …)`, which rounds the differences.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Zeros, wilcoxon_paired};
///
/// let before = [125.0_f64, 115.0, 130.0, 140.0, 140.0, 115.0, 140.0, 125.0, 140.0, 135.0];
/// let after = [110.0_f64, 122.0, 125.0, 120.0, 140.0, 124.0, 123.0, 137.0, 135.0, 145.0];
/// let r = wilcoxon_paired(&before, &after, Zeros::Discard, false, Alternative::TwoSided);
/// let r = r.unwrap();
/// assert_eq!((r.statistic, r.minus, r.count), (27.0, 18.0, 9));
/// assert!(r.p_value > 0.5);
/// ```
pub fn wilcoxon_paired<T: Real>(
    x: &[T],
    y: &[T],
    zeros: Zeros,
    continuity: bool,
    alternative: Alternative,
) -> Option<Wilcoxon<T>> {
    if x.len() != y.len() {
        return None;
    }
    let pairs = values(x).zip(values(y)).map(|(a, b)| {
        let d = diff(a, b);
        // An infinite difference is a datum like any other.
        if d.hi.is_infinite() { Dd::new(d.hi) } else { d }
    });
    signed_rank(pairs, zeros, continuity, alternative)
}
