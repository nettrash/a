//! Statistical hypothesis tests of samples of `f32` and `f64`: each gives its statistic and
//! its p-value, with the extras of the test (degrees of freedom, expected counts).
//!
//! Everything here is re-exported from [`a::math::stats`](crate::math::stats).
//!
//! A p-value is a tail computed as such, never as `1 − cdf`, and where the null distribution
//! has an exact form that can be afforded it is the exact one: Durbin's matrix and Smirnov's
//! sum for the Kolmogorov–Smirnov statistics, counts of lattice paths for two samples, exact
//! integer counts for the rank statistics, the hypergeometric distribution for Fisher's test.
//! The statistics are accumulated in double-double on the exact values of the data and rounded
//! once, and the p-value is taken at the unrounded statistic, so that a p-value of `10⁻³⁰⁰`
//! is as accurate as one of 0.05.
//!
//! What a test cannot answer is `None`: too few data, samples of lengths that do not match, a
//! negative count, no variance where the statistic divides by it. A NaN among the data is not
//! skipped: the statistic and the p-value are then NaN.

mod chi2;
mod fisher;
mod kolmogorov;
mod ks;
mod rank;
mod shapiro;
mod sums;
mod t;

pub use chi2::{ChiSquaredTest, Contingency, chi_squared_independence, chi_squared_test};
pub use fisher::{FisherExact, fisher_exact};
pub use kolmogorov::{kolmogorov_cdf, kolmogorov_sf, ks_cdf, ks_one_sided_sf, ks_sf};
pub use ks::{KsTest, ks_test, ks_test_cdf, ks_test_two_sample};
pub use rank::{MannWhitney, Wilcoxon, Zeros, mann_whitney_u, wilcoxon, wilcoxon_paired};
pub use shapiro::{ShapiroWilk, shapiro_wilk};
pub use t::{TTest, paired_t_test, t_test, t_test_two_sample, welch_t_test};

/// The alternative hypothesis of a test: which departures from the null hypothesis count as
/// extreme.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Alternative, t_test};
///
/// let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
/// let two = t_test(&x, 5.0, Alternative::TwoSided).unwrap().p_value;
/// let greater = t_test(&x, 5.0, Alternative::Greater).unwrap().p_value;
/// let less = t_test(&x, 5.0, Alternative::Less).unwrap().p_value;
/// assert!((two - 2.0 * greater).abs() < 1e-16);
/// assert!((greater + less - 1.0).abs() < 1e-15);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Alternative {
    /// A difference in either direction (SciPy's `'two-sided'`).
    #[default]
    TwoSided,
    /// The statistic tends to be smaller than under the null hypothesis: the mean is below
    /// the hypothetical one, the first sample tends to the smaller values (SciPy's `'less'`).
    Less,
    /// The statistic tends to be larger: the mean is above the hypothetical one, the first
    /// sample tends to the larger values (SciPy's `'greater'`).
    Greater,
}
