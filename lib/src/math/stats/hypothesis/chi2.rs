//! Pearson's chi-squared tests: of the fit of counts to expected ones, and of the independence
//! of the rows and columns of a table.

use crate::math::matrix::Matrix;
use crate::math::special::Real;
use crate::math::special::dd::Dd;

use super::sums::{Acc, chi2_sf, diff, values};

/// The result of a chi-squared test of fit.
///
/// # Examples
///
/// ```
/// use a::math::stats::chi_squared_test;
///
/// let r = chi_squared_test(&[16.0_f64, 18.0, 16.0, 14.0, 12.0, 12.0], None, 0).unwrap();
/// assert_eq!(r.statistic, 2.0);
/// assert_eq!(r.df, 5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChiSquaredTest<T> {
    /// Pearson's statistic `Σ(O − E)²/E`.
    pub statistic: T,
    /// The upper tail of the chi-squared distribution of `df` degrees of freedom at the
    /// statistic.
    pub p_value: T,
    /// The degrees of freedom.
    pub df: usize,
}

/// The result of a chi-squared test of independence.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::chi_squared_independence;
///
/// let table = Matrix::from_rows(&[[10.0_f64, 10.0, 20.0], [20.0, 20.0, 20.0]]);
/// let r = chi_squared_independence(&table, false).unwrap();
/// assert_eq!(r.df, 2);
/// assert_eq!(r.expected, Matrix::from_rows(&[[12.0, 12.0, 16.0], [18.0, 18.0, 24.0]]));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Contingency<T> {
    /// Pearson's statistic `Σ(O − E)²/E` (with Yates' correction where it was asked for and
    /// applies).
    pub statistic: T,
    /// The upper tail of the chi-squared distribution of `df` degrees of freedom at the
    /// statistic.
    pub p_value: T,
    /// The degrees of freedom `(r − 1)(c − 1)`.
    pub df: usize,
    /// The expected counts under independence, `rowᵢ·colⱼ/total`.
    pub expected: Matrix<T>,
}

/// Whether every count is finite and not negative.
#[inline]
fn counts(c: impl Iterator<Item = f64>) -> bool {
    let mut ok = true;
    for x in c {
        ok &= x.is_finite() && x >= 0.0;
    }
    ok
}

/// The sum of counts.
#[inline]
fn total(c: impl Iterator<Item = f64>) -> Dd {
    let mut acc = Acc::default();
    for x in c {
        acc.add(x);
    }
    acc.total()
}

/// `(|o − e| − shift)²/e`, the difference no less than 0.
#[inline]
fn term(o: f64, e: Dd, shift: f64) -> Dd {
    let d = diff(o, e.hi).add_f64(-e.lo);
    let d = if d.hi < 0.0 { d.neg() } else { d };
    let d = if shift == 0.0 {
        d
    } else if d.hi > shift {
        d.add_f64(-shift)
    } else {
        Dd::new(0.0)
    };
    d.mul(d).div(e)
}

/// Pearson's chi-squared test of the fit of the `observed` counts to the `expected` ones
/// (`None` for all categories equally likely, the expected count their mean): the statistic
/// `Σ(O − E)²/E`, and the upper tail of the chi-squared distribution of `k − 1 − ddof` degrees
/// of freedom, `k` the number of categories and `ddof` the number of parameters that were
/// estimated from the data.
///
/// `None` if there are no more than `1 + ddof` categories; if the two slices are not of the
/// same length; if a count is negative, infinite or NaN; if an expected count is not positive;
/// and if the sums of the observed and of the expected counts differ by more than `√ε = 2⁻²⁶`
/// of the smaller (the rule of SciPy, which raises an error there).
///
/// SciPy's `chisquare(observed, expected, ddof)`. The counts need not be integers. The
/// statistic is accumulated in double-double and rounded once (within 0.51 ulp), and the
/// p-value is the tail at the unrounded statistic, within 3 ulps down to the least subnormal.
///
/// # Examples
///
/// ```
/// use a::math::stats::chi_squared_test;
///
/// // A die thrown 88 times.
/// let seen = [16.0_f64, 18.0, 16.0, 14.0, 12.0, 12.0];
/// let fair = chi_squared_test(&seen, None, 0).unwrap();
/// assert_eq!(fair.statistic, 2.0);
/// assert_eq!(fair.df, 5);
/// assert!((fair.p_value - 0.8491450360846096).abs() < 1e-15);
/// // Against a die whose six comes half as often.
/// let loaded = [16.0_f64, 16.0, 16.0, 16.0, 16.0, 8.0];
/// let r = chi_squared_test(&seen, Some(&loaded), 0).unwrap();
/// assert_eq!(r.statistic, 3.5);
/// assert!((r.p_value - 0.6233876277495822).abs() < 1e-15);
/// // Sums that differ, and a negative count.
/// assert_eq!(chi_squared_test(&seen, Some(&[16.0; 6]), 0), None);
/// assert_eq!(chi_squared_test(&[3.0_f64, -1.0], None, 0), None);
/// ```
pub fn chi_squared_test<T: Real>(
    observed: &[T],
    expected: Option<&[T]>,
    ddof: usize,
) -> Option<ChiSquaredTest<T>> {
    let k = observed.len();
    if k <= ddof.checked_add(1)? || !counts(values(observed)) {
        return None;
    }
    let df = k - 1 - ddof;
    let sum = total(values(observed));
    let mut stat = Acc::default();
    match expected {
        None => {
            if sum.hi <= 0.0 {
                return None;
            }
            let e = sum.div(Dd::new(k as f64));
            for o in values(observed) {
                stat.add_dd(term(o, e, 0.0));
            }
        }
        Some(expected) => {
            if expected.len() != k || !counts(values(expected)) {
                return None;
            }
            if values(expected).any(|e| e <= 0.0) {
                return None;
            }
            let other = total(values(expected));
            let gap = sum.sub(other).hi.abs();
            // √ε of the smaller sum.
            if gap > 1.490_116_119_384_765_6e-8 * sum.hi.min(other.hi) {
                return None;
            }
            for (o, e) in values(observed).zip(values(expected)) {
                stat.add_dd(term(o, Dd::new(e), 0.0));
            }
        }
    }
    let stat = stat.total();
    Some(ChiSquaredTest {
        statistic: T::from_f64(stat.value()),
        p_value: T::from_f64(chi2_sf(stat, df as f64)),
        df,
    })
}

/// Pearson's chi-squared test of the independence of the rows and the columns of a table of
/// counts: the expected counts `rowᵢ·colⱼ/total`, the statistic `Σ(O − E)²/E` and the upper
/// tail of the chi-squared distribution of `(r − 1)(c − 1)` degrees of freedom.
///
/// With `yates`, a table of two rows and two columns has Yates' correction for continuity:
/// each `|O − E|` is reduced by 1/2, and by no more than itself. Other tables are not
/// corrected.
///
/// `None` for a table of fewer than two rows or two columns; if a count is negative, infinite
/// or NaN; and if a row or a column has the sum zero (an expected count is then zero).
///
/// SciPy's `chi2_contingency(table, correction=yates)`. The counts need not be integers. The
/// expected counts are within 0.51 ulp, and so is the statistic; the p-value is the tail at
/// the unrounded statistic, within 3 ulps.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::chi_squared_independence;
///
/// let table = Matrix::from_rows(&[[10.0_f64, 10.0, 20.0], [20.0, 20.0, 20.0]]);
/// let r = chi_squared_independence(&table, true).unwrap();
/// assert!((r.statistic - 2.7777777777777777).abs() < 1e-15);
/// assert!((r.p_value - 0.24935220877729622).abs() < 1e-15);
/// assert_eq!(r.df, 2);
/// assert_eq!(r.expected, Matrix::from_rows(&[[12.0, 12.0, 16.0], [18.0, 18.0, 24.0]]));
///
/// // Two by two, with Yates' correction and without.
/// let table = Matrix::from_rows(&[[12.0_f64, 5.0], [7.0, 9.0]]);
/// let yates = chi_squared_independence(&table, true).unwrap();
/// assert!((yates.statistic - 1.4559963788146837).abs() < 1e-14);
/// assert!((yates.p_value - 0.2275682145758098).abs() < 1e-15);
/// let plain = chi_squared_independence(&table, false).unwrap();
/// assert!((plain.statistic - 2.430575519681557).abs() < 1e-14);
/// assert!((plain.p_value - 0.11898920553214526).abs() < 1e-15);
/// ```
pub fn chi_squared_independence<T: Real>(table: &Matrix<T>, yates: bool) -> Option<Contingency<T>> {
    let (r, c) = (table.rows(), table.cols());
    let at = |i: usize, j: usize| table.get(i, j).map_or(f64::NAN, |x| x.to_f64());
    if r < 2 || c < 2 || !counts((0..r).flat_map(|i| (0..c).map(move |j| at(i, j)))) {
        return None;
    }
    let rows: Vec<Dd> = (0..r).map(|i| total((0..c).map(|j| at(i, j)))).collect();
    let cols: Vec<Dd> = (0..c).map(|j| total((0..r).map(|i| at(i, j)))).collect();
    if rows.iter().chain(&cols).any(|s| s.hi <= 0.0) {
        return None;
    }
    let mut all = Acc::default();
    for s in &rows {
        all.add_dd(*s);
    }
    let all = all.total();
    let shift = if yates && r == 2 && c == 2 { 0.5 } else { 0.0 };
    let mut stat = Acc::default();
    let mut expected = Vec::with_capacity(r * c);
    for (i, row) in rows.iter().enumerate() {
        for (j, col) in cols.iter().enumerate() {
            let e = row.mul(*col).div(all);
            expected.push(T::from_f64(e.value()));
            stat.add_dd(term(at(i, j), e, shift));
        }
    }
    let stat = stat.total();
    let df = (r - 1) * (c - 1);
    Some(Contingency {
        statistic: T::from_f64(stat.value()),
        p_value: T::from_f64(chi2_sf(stat, df as f64)),
        df,
        expected: Matrix::from_row_major(r, c, expected),
    })
}
