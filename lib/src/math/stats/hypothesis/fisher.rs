//! Fisher's exact test of a table of two rows and two columns.

use crate::math::special::Real;
use crate::math::stats::kernel::prod;
use crate::math::stats::kernel_c::ratio;
use crate::math::stats::{Discrete, Hypergeometric};

use super::Alternative;

/// The result of Fisher's exact test.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, fisher_exact};
///
/// let r = fisher_exact::<f64>([[8, 2], [1, 5]], Alternative::TwoSided).unwrap();
/// assert_eq!(r.statistic, 20.0);
/// assert!((r.p_value - 0.03496503496503497).abs() < 1e-16);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherExact<T> {
    /// The odds ratio of the sample, `ad/(bc)` of the table `[[a, b], [c, d]]` (the
    /// unconditional estimate): infinite where `bc = 0`, NaN where `ad = 0` too.
    pub statistic: T,
    /// The probability, with the margins of the table fixed, of a table at least as extreme
    /// in the direction of the alternative.
    pub p_value: T,
}

/// A relative allowance in the comparison of two probabilities that may be equal: SciPy's.
const ALLOWANCE: f64 = 1.0 + 1e-14;

/// Fisher's exact test of the null hypothesis that the rows and the columns of the table
/// `[[a, b], [c, d]]` of counts are independent (an odds ratio of 1). With the margins fixed,
/// `a` has the hypergeometric distribution of `a + c` draws from a population of
/// `a + b + c + d` with `a + b` successes, [`Hypergeometric`], and the p-value is:
///
/// * [`Alternative::Less`] (an odds ratio below 1): `P(X ≤ a)`;
/// * [`Alternative::Greater`] (above 1): `P(X ≥ a)`;
/// * [`Alternative::TwoSided`]: the sum of the probabilities of all the tables that are no
///   more probable than the observed one (the rule of R and of SciPy), each tail summed as
///   such; a probability counts as no greater if it is within `10⁻¹⁴` of the observed one,
///   as in SciPy.
///
/// The statistic is the sample odds ratio `ad/(bc)`. `None` if the sum of the counts is above
/// `2⁵³`. A table with an empty row or column has the p-value 1 and the statistic NaN.
///
/// SciPy's `fisher_exact(table, alternative=…)` and R's `fisher.test` (whose odds ratio is the
/// conditional estimate, not this one). The p-value is within 4 ulps, down to the least
/// subnormal.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, fisher_exact};
///
/// let table = [[8, 2], [1, 5]];
/// let r = fisher_exact::<f64>(table, Alternative::TwoSided).unwrap();
/// assert_eq!(r.statistic, 20.0);
/// assert!((r.p_value - 0.03496503496503497).abs() < 1e-16);
/// let g = fisher_exact::<f64>(table, Alternative::Greater).unwrap();
/// assert!((g.p_value - 0.024475524475524476).abs() < 1e-16);
/// let l = fisher_exact::<f64>(table, Alternative::Less).unwrap();
/// assert!((l.p_value - 0.9991258741258742).abs() < 1e-15);
/// ```
pub fn fisher_exact<T: Real>(
    table: [[u64; 2]; 2],
    alternative: Alternative,
) -> Option<FisherExact<T>> {
    let [[a, b], [c, d]] = table;
    let total = a.checked_add(b)?.checked_add(c)?.checked_add(d)?;
    let (successes, draws) = (a + b, a + c);
    let h = Hypergeometric::<f64>::new(total, successes, draws)?;
    let (af, bf, cf, df) = (a as f64, b as f64, c as f64, d as f64);
    let statistic = if successes == 0 || draws == 0 || c + d == 0 || b + d == 0 {
        f64::NAN
    } else {
        ratio(prod(af, df), prod(bf, cf))
    };
    let k = a as i64;
    let (low, high) = (
        (draws + successes).saturating_sub(total) as i64,
        draws.min(successes) as i64,
    );
    let p = match alternative {
        Alternative::Less => h.cdf(k),
        Alternative::Greater => h.sf(k - 1),
        Alternative::TwoSided => {
            let mode = ((draws as u128 + 1) * (successes as u128 + 1) / (total as u128 + 2)) as i64;
            let mode = mode.clamp(low, high);
            let observed = h.pmf(k);
            let at_mode = h.pmf(mode);
            let level = observed * ALLOWANCE;
            if (observed - at_mode).abs() <= 1e-14 * observed.max(at_mode) {
                1.0
            } else if k < mode {
                // The lower tail, and the part of the upper one that is no more probable.
                let lower = h.cdf(k);
                if h.pmf(high) > level {
                    lower
                } else {
                    // The least j above the mode with pmf(j) ≤ level.
                    let (mut below, mut above) = (mode, high);
                    while above - below > 1 {
                        let mid = below + (above - below) / 2;
                        if h.pmf(mid) <= level {
                            above = mid;
                        } else {
                            below = mid;
                        }
                    }
                    lower + h.sf(above - 1)
                }
            } else {
                let upper = h.sf(k - 1);
                if h.pmf(low) > level {
                    upper
                } else {
                    // The greatest j below the mode with pmf(j) ≤ level.
                    let (mut below, mut above) = (low, mode);
                    while above - below > 1 {
                        let mid = below + (above - below) / 2;
                        if h.pmf(mid) <= level {
                            below = mid;
                        } else {
                            above = mid;
                        }
                    }
                    upper + h.cdf(below)
                }
            }
        }
    };
    Some(FisherExact {
        statistic: T::from_f64(statistic),
        p_value: T::from_f64(p.min(1.0)),
    })
}
