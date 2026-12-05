//! The Kolmogorov–Smirnov tests: of one sample against a continuous distribution, and of two
//! samples against each other.

use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::stats::Continuous;
use crate::math::stats::kernel::{exp, prod};
use crate::math::stats::kernel_c::wide;

use super::Alternative;
use super::kolmogorov::{limiting, smirnov, two_sided};
use super::sums::{any_nan, less, sorted, values};

/// The most cells of the lattice for which the two-sample test counts paths, and the most for
/// which it does so in double-double.
const PATH_CELLS: u128 = 25_000_000;
const PATH_CELLS_DD: u128 = 1_000_000;

/// The result of a Kolmogorov–Smirnov test.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Uniform, ks_test};
///
/// let u = [0.02_f64, 0.11, 0.19, 0.33, 0.41, 0.52, 0.58, 0.71, 0.86, 0.95];
/// let r = ks_test(&u, &Uniform::new(0.0, 1.0).unwrap(), Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 0.12).abs() < 1e-15);
/// assert!((r.p_value - 0.9948566839762616).abs() < 1e-14);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KsTest<T> {
    /// The largest distance between the distribution functions: `D` for the two-sided test,
    /// `D⁺` for [`Alternative::Greater`] and `D⁻` for [`Alternative::Less`].
    pub statistic: T,
    /// The probability, under the null hypothesis, of a statistic at least as large.
    pub p_value: T,
}

impl<T: Real> KsTest<T> {
    #[inline]
    fn of(statistic: f64, p_value: f64) -> Self {
        KsTest {
            statistic: T::from_f64(statistic),
            p_value: T::from_f64(p_value),
        }
    }
}

/// The one-sample test, of a function that gives the distribution function and the survival
/// function at a datum (the second NaN where there is none).
fn one<T: Real>(
    data: &[T],
    f: impl Fn(T) -> (f64, f64),
    alternative: Alternative,
) -> Option<KsTest<T>> {
    let n = data.len();
    if n == 0 {
        return None;
    }
    if any_nan(data) {
        return Some(KsTest::of(f64::NAN, f64::NAN));
    }
    let nf = n as f64;
    let zero = Dd::new(0.0);
    // The largest n·(i/n − F(xᵢ)) and n·(F(xᵢ) − (i − 1)/n) over the data in order.
    let (mut above, mut below) = (zero, zero);
    for (i, x) in sorted(values(data)).into_iter().enumerate() {
        let (c, s) = f(T::from_f64(x));
        if c.is_nan() {
            return Some(KsTest::of(f64::NAN, f64::NAN));
        }
        let (rank, rest) = ((i + 1) as f64, (n - i - 1) as f64);
        let (up, down) = if c > 0.5 && !s.is_nan() {
            // From the upper tail, which is the accurate one there: F = 1 − S.
            let t = prod(nf, s);
            (t.add_f64(-rest), Dd::new(rest + 1.0).sub(t))
        } else {
            let t = prod(nf, c);
            (Dd::new(rank).sub(t), t.add_f64(1.0 - rank))
        };
        if less(above, up) {
            above = up;
        }
        if less(below, down) {
            below = down;
        }
    }
    let d = match alternative {
        Alternative::Greater => above,
        Alternative::Less => below,
        Alternative::TwoSided => {
            if less(above, below) {
                below
            } else {
                above
            }
        }
    }
    .div(Dd::new(nf));
    let p = match alternative {
        Alternative::TwoSided => two_sided(n as u64, d).1,
        _ => smirnov(n as u64, d),
    };
    Some(KsTest::of(d.value(), p))
}

/// The one-sample Kolmogorov–Smirnov test of the null hypothesis that the data are a sample
/// of the continuous distribution `dist`: the statistic is the largest distance between the
/// empirical distribution function `Fₙ` of the data and the distribution function `F`,
///
/// `D⁺ = max (i/n − F(x₍ᵢ₎))`, `D⁻ = max (F(x₍ᵢ₎) − (i − 1)/n)`, `D = max(D⁺, D⁻)`,
///
/// and the p-value is the tail of its exact distribution: of `Dₙ` ([`ks_sf`](super::ks_sf))
/// for the two-sided test, and of `Dₙ⁺` ([`ks_one_sided_sf`](super::ks_one_sided_sf)) for
/// [`Alternative::Greater`] (the data's distribution function is somewhere above `F`: `D⁺`)
/// and [`Alternative::Less`] (`D⁻`). `None` for no data.
///
/// SciPy's `kstest(data, dist.cdf, alternative=…, method='exact')`. The statistic is rounded
/// once from the values of the distribution's `cdf` (and of its `sf` above the median, where
/// that is the accurate one), and the p-value is the tail at the unrounded statistic. The
/// distribution's parameters must not have been estimated from the data: the null distribution
/// is not this one then (Lilliefors).
///
/// A NaN among the data gives a NaN statistic and p-value.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, Normal, Uniform, ks_test};
///
/// let u = [0.02_f64, 0.11, 0.19, 0.33, 0.41, 0.52, 0.58, 0.71, 0.86, 0.95];
/// let uniform = Uniform::new(0.0, 1.0).unwrap();
/// let r = ks_test(&u, &uniform, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 0.12).abs() < 1e-15);
/// assert!((r.p_value - 0.9948566839762616).abs() < 1e-14);
/// let g = ks_test(&u, &uniform, Alternative::Greater).unwrap();
/// assert!((g.p_value - 0.695350374250032).abs() < 1e-14);
/// // The same data are not a sample of a standard normal distribution.
/// let n = ks_test(&u, &Normal::standard(), Alternative::TwoSided).unwrap();
/// assert!(n.p_value < 0.01);
/// ```
pub fn ks_test<T: Real, D: Continuous<T>>(
    data: &[T],
    dist: &D,
    alternative: Alternative,
) -> Option<KsTest<T>> {
    one(
        data,
        |x| (dist.cdf(x).to_f64(), dist.sf(x).to_f64()),
        alternative,
    )
}

/// The one-sample Kolmogorov–Smirnov test against the distribution function `cdf`, a closure:
/// as [`ks_test`], for a distribution that is not one of this module's. `None` for no data.
///
/// The closure must be a continuous distribution function: not decreasing, from 0 to 1. A NaN
/// from it, or among the data, gives a NaN statistic and p-value.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, ks_test_cdf};
///
/// // Against the distribution function x² on [0, 1].
/// let x = [0.31_f64, 0.44, 0.59, 0.67, 0.72, 0.81, 0.88, 0.97];
/// let r = ks_test_cdf(&x, |t| (t * t).clamp(0.0, 1.0), Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 0.1066).abs() < 1e-12);
/// assert!(r.p_value > 0.9);
/// ```
pub fn ks_test_cdf<T: Real>(
    data: &[T],
    cdf: impl Fn(T) -> T,
    alternative: Alternative,
) -> Option<KsTest<T>> {
    one(data, |x| (cdf(x).to_f64(), f64::NAN), alternative)
}

/// The arithmetic of the path count: `f64`, or double-double.
trait Share: Copy {
    const ZERO: Self;
    const ONE: Self;
    /// `(i·up + j·left)/(i + j)`.
    fn mix(up: Self, i: f64, left: Self, j: f64) -> Self;
    fn value(self) -> f64;
}

impl Share for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    #[inline]
    fn mix(up: f64, i: f64, left: f64, j: f64) -> f64 {
        (i * up + j * left) / (i + j)
    }
    #[inline]
    fn value(self) -> f64 {
        self
    }
}

impl Share for Dd {
    const ZERO: Dd = Dd::new(0.0);
    const ONE: Dd = Dd::new(1.0);
    #[inline]
    fn mix(up: Dd, i: f64, left: Dd, j: f64) -> Dd {
        up.mul_f64(i).add(left.mul_f64(j)).div(Dd::new(i + j))
    }
    #[inline]
    fn value(self) -> f64 {
        Dd::value(self)
    }
}

/// The share of the lattice paths from `(0, 0)` to `(n1, n2)` that leave the band
/// `−h < i·a − j·b < h` (only its upper edge `i·a − j·b < h` unless `both`), where
/// `a = n2/gcd` and `b = n1/gcd`: the probability that the statistic is at least `h` in units
/// of `1/lcm(n1, n2)`.
///
/// The share `q(i, j)` of the paths to a point that have left the band is 1 outside it and
/// inside `(i·q(i − 1, j) + j·q(i, j − 1))/(i + j)`, since `i/(i + j)` of the paths to a point
/// come from the left: a mean of positive numbers, so that the tail is computed as such.
fn outside<S: Share>(n1: usize, n2: usize, a: u64, b: u64, h: u64, both: bool) -> f64 {
    let mut row = vec![S::ONE; n2 + 1];
    for i in 0..=n1 {
        let ia = i as u64 * a;
        // The j inside: (ia − h)/b < j < (ia + h)/b.
        let low = if ia >= h {
            ((ia - h) / b + 1) as usize
        } else {
            0
        };
        let high = if both {
            (((ia + h - 1) / b) as usize).min(n2)
        } else {
            n2
        };
        if low > 0 && low <= n2 + 1 {
            row[low - 1] = S::ONE;
        }
        let fi = i as f64;
        for j in low..=high {
            row[j] = if i == 0 && j == 0 {
                S::ZERO
            } else {
                let left = if j > 0 { row[j - 1] } else { S::ZERO };
                S::mix(row[j], fi, left, j as f64)
            };
        }
    }
    row[n2].value().clamp(0.0, 1.0)
}

/// The greatest common divisor.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The two-sample Kolmogorov–Smirnov test of the null hypothesis that two samples are of the
/// same continuous distribution: the statistic is the largest distance between their empirical
/// distribution functions, `D = max |F₁ − F₂|` (`D⁺ = max (F₁ − F₂)` for
/// [`Alternative::Greater`], `D⁻ = max (F₂ − F₁)` for [`Alternative::Less`], `F₁` that of
/// `x`). `None` if a sample is empty.
///
/// SciPy's `ks_2samp(x, y, alternative=…)`. The statistic is a ratio of integers, rounded once
/// (0.5 ulp). The p-value is exact where the product of the sizes is at most 25 000 000: the
/// share of the `C(n₁ + n₂, n₁)` orders of the pooled sample whose statistic is at least the
/// observed one (SciPy's `method='exact'`), counted as paths on a lattice, in double-double up
/// to a product of 1 000 000 (within 4 ulps) and in `f64` beyond. For larger samples it is
/// asymptotic: Kolmogorov's tail [`kolmogorov_sf`](super::kolmogorov_sf) at
/// `D·√(n₁n₂/(n₁ + n₂))` for the two-sided test, and for the one-sided ones Hodges'
/// `exp(−2z² − 2z(m + 2n)/(3√(mn(m + n))))` at the same `z`, with `m ≥ n` the sizes.
///
/// Ties are counted as the empirical distribution functions count them; the exact p-value is
/// that of data without ties. A NaN among the data gives a NaN statistic and p-value.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, ks_test_two_sample};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let y = [4.8_f64, 5.2, 4.7, 5.0, 5.1, 4.6, 5.4, 4.9];
/// let r = ks_test_two_sample(&x, &y, Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 0.5892857142857143).abs() < 1e-15);
/// assert!((r.p_value - 0.1181041181041181).abs() < 1e-15);
/// // The distribution function of x is nowhere above that of y.
/// let g = ks_test_two_sample(&x, &y, Alternative::Greater).unwrap();
/// assert_eq!((g.statistic, g.p_value), (0.0, 1.0));
/// ```
pub fn ks_test_two_sample<T: Real>(
    x: &[T],
    y: &[T],
    alternative: Alternative,
) -> Option<KsTest<T>> {
    let (n1, n2) = (x.len(), y.len());
    if n1 == 0 || n2 == 0 {
        return None;
    }
    if any_nan(x) || any_nan(y) {
        return Some(KsTest::of(f64::NAN, f64::NAN));
    }
    let (xs, ys) = (sorted(values(x)), sorted(values(y)));
    let g = gcd(n1 as u64, n2 as u64);
    // The steps of the two distribution functions in units of 1/lcm.
    let (a, b) = (n2 as u128 / g as u128, n1 as u128 / g as u128);
    let (mut i, mut j) = (0usize, 0usize);
    let (mut above, mut below) = (0u128, 0u128);
    while i < n1 || j < n2 {
        // Past every datum equal to the least one left.
        let v = if j == n2 || (i < n1 && xs[i] <= ys[j]) {
            xs[i]
        } else {
            ys[j]
        };
        while i < n1 && xs[i] == v {
            i += 1;
        }
        while j < n2 && ys[j] == v {
            j += 1;
        }
        let (p, q) = (i as u128 * a, j as u128 * b);
        if p > q {
            above = above.max(p - q);
        } else {
            below = below.max(q - p);
        }
    }
    let h = match alternative {
        Alternative::Greater => above,
        Alternative::Less => below,
        Alternative::TwoSided => above.max(below),
    };
    let lcm = a * n1 as u128;
    let d = wide(h).div(wide(lcm));
    let cells = n1 as u128 * n2 as u128;
    let p = if h == 0 {
        1.0
    } else if cells <= PATH_CELLS {
        let both = alternative == Alternative::TwoSided;
        // The lower edge is the upper one of the samples exchanged.
        let (n1, n2, a, b) = if alternative == Alternative::Less {
            (n2, n1, b as u64, a as u64)
        } else {
            (n1, n2, a as u64, b as u64)
        };
        if cells <= PATH_CELLS_DD {
            outside::<Dd>(n1, n2, a, b, h as u64, both)
        } else {
            outside::<f64>(n1, n2, a, b, h as u64, both)
        }
    } else {
        let (m, n) = (n1.max(n2) as f64, n1.min(n2) as f64);
        // z = d·√(mn/(m + n)).
        let mn = prod(m, n);
        let z = d.mul(mn.div(Dd::new(m + n)).sqrt());
        if alternative == Alternative::TwoSided {
            limiting(z).1
        } else {
            let slope = mn.mul_f64(m + n).sqrt().mul_f64(3.0);
            let e = z
                .mul(z)
                .mul_f64(-2.0)
                .sub(z.mul_f64(2.0 * (m + 2.0 * n)).div(slope));
            exp(e).min(1.0)
        }
    };
    Some(KsTest::of(d.value(), p))
}
