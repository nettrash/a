//! Linear regression by least squares, ordinary and weighted, on the QR decomposition of the
//! design matrix, with what is inferred from the fit: the standard errors of the
//! coefficients, their t statistics, p-values and confidence intervals, the covariance of the
//! estimates, R², the F statistic, the leverages and predictions with their intervals.
//!
//! # The method
//!
//! Everything is computed in `f64` and rounded once at the end, an `f32` result from the
//! `f64` one. The columns of the design and the response are first scaled by powers of two,
//! which is exact, so that the largest element of each is in `[1, 2)`: the fit does not
//! depend on the units of a variable, and data near the ends of the float range do not
//! overflow. A weighted fit multiplies the rows by the square roots of the weights.
//!
//! The scaled design `A` is decomposed by [`Matrix::qr`], `A = Q·R`, and the first estimate is
//! the solution of `R·β = Qᵀ·y`. It is then corrected: the residual `ρ = y − X·β` and the
//! gradient `g = Xᵀ·W·ρ` of the sum of squares are computed in double-double from the data
//! themselves, and `β` takes the step `R⁻¹·R⁻ᵀ·g`, until the step is below `2⁻⁸⁰` of the
//! coefficients or stops shrinking. A step multiplies the error by about `κ·2⁻⁵³`, with `κ`
//! the condition number of the scaled design, so that a few steps leave the coefficients,
//! the residuals and the sums of squares correct to the last place: measured within 0.5 ulps
//! for `κ` up to `10¹⁴`. Where the steps stop shrinking the coefficients are those of the
//! last step that did, the decomposition's own at worst, with an error of about `κ·2⁻⁵³`.
//!
//! The covariance of the estimates is `σ²·R⁻¹·R⁻ᵀ`, from the inverse of the triangle; the
//! product `Xᵀ·X` is never formed. Its relative error is about `κ·2⁻⁵³`, and so are those of
//! the standard errors, the t statistics and what follows from them. The leverages are the
//! sums of the squares of the rows of `Q`.
//!
//! Everything here is re-exported from [`a::math::stats`](crate::math::stats).

use super::interval::{Interval, around, tail};
use super::{Continuous, FisherF, StudentT, correlation};
use crate::math::matrix::{Matrix, Qr};
use crate::math::special::Real;
use crate::math::special::dd::Dd;

/// A column is taken to depend on those before it when its element on the diagonal of `R`,
/// the distance of the column from their span, is at most this times the number of rows (32
/// for fewer) times the length of the column: `max(n, 32)·2⁻⁵¹`.
///
/// For a column that depends on the others exactly the decomposition leaves there the
/// rounding of its sums, which grows with the number of rows. Over designs of 3 to 5000 rows
/// and 2 to 40 columns with a repeated column, a multiple of one, a sum of columns or two
/// constant columns, the largest left was `2⁻⁵¹·⁴` of the length for 3 rows, `2⁻⁵⁰·³` for
/// 100, `2⁻⁴⁶·⁵` for 2000 and `2⁻⁴⁵·⁰` for 5000: at most a sixteenth of the tolerance.
const DEPENDENT: f64 = 1.0 / (1u64 << 51) as f64;

/// The most steps of the correction of the coefficients.
const STEPS: usize = 8;

/// `2⁻⁸⁰`: a step below this fraction of its coefficient is the last.
const DONE: f64 = 1.0 / (1u128 << 80) as f64;

/// `2⁻⁹⁶`: a residual below this fraction of its terms is their rounding.
const ROUNDING: f64 = 1.0 / (1u128 << 96) as f64;

/// `2^e`, for `e` in `−1022..=1023`.
#[inline]
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `x · 2^e`, rounded once unless the result is subnormal.
fn ldexp(mut x: f64, mut e: i32) -> f64 {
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

/// `⌊log₂ x⌋` of a finite `x > 0`.
fn exponent(x: f64) -> i32 {
    let biased = (x.to_bits() >> 52) as i32 & 0x7ff;
    if biased == 0 {
        // A subnormal: scaled into the normal range first.
        ((x * pow2(64)).to_bits() >> 52) as i32 - 1023 - 64
    } else {
        biased - 1023
    }
}

/// The exponent of the largest absolute value of `data`, or `None` if all are zero.
fn top(data: impl Iterator<Item = f64>) -> Option<i32> {
    let max = data.fold(0.0f64, |m, x| m.max(x.abs()));
    (max > 0.0).then(|| exponent(max))
}

/// A double-double times a power of two.
#[inline]
fn scaled(x: Dd, e: i32) -> Dd {
    Dd {
        hi: ldexp(x.hi, e),
        lo: ldexp(x.lo, e),
    }
}

/// `Σ aᵢ` in double-double.
fn total(terms: impl Iterator<Item = Dd>) -> Dd {
    terms.fold(Dd::new(0.0), |s, t| s.add(t))
}

/// A linear model fitted by least squares: the coefficients `β` that make
/// `Σ wᵢ(yᵢ − xᵢᵀβ)²` the smallest, and what is inferred from them under the model
/// `y = xᵀβ + ε` with independent normal errors of variance `σ²/wᵢ`. From [`ols`] and
/// [`wls`].
///
/// # Conventions
///
/// * The coefficients are in the order of the columns of the design; a fitted intercept
///   comes first.
/// * `n` is the number of observations of positive weight, `p` the number of coefficients;
///   the residual degrees of freedom are `n − p`.
/// * The residuals and the fitted values are in the units of the response, not weighted:
///   `eᵢ = yᵢ − ŷᵢ`. The sums of squares are weighted: `RSS = Σ wᵢeᵢ²`.
/// * R² is `1 − RSS/TSS`. With a constant in the model (a fitted intercept, or a column of
///   the design whose elements are all equal and not zero) `TSS = Σ wᵢ(yᵢ − ȳ)²` about the
///   weighted mean `ȳ`; without one it is the uncentred `Σ wᵢyᵢ²`. These are the
///   definitions of statsmodels' `OLS` and `WLS`, and of R's `lm`.
/// * The F statistic tests all the coefficients but the constant (all of them without one):
///   `(TSS − RSS)/q` over `RSS/(n − p)`, with `q = p − 1` or `p`.
/// * The p-values are two-sided, from Student's t distribution of `n − p` degrees of
///   freedom, the tails computed as such.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::ols;
///
/// // y against two variables and an intercept.
/// let x = Matrix::from_rows(&[
///     [1.0_f64, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 6.0], [6.0, 5.0], [7.0, 9.0],
/// ]);
/// let y = [4.1_f64, 4.9, 9.2, 9.8, 14.1, 15.2, 20.9];
/// let fit = ols(&x, &y, true).unwrap();
/// let b = fit.coefficients();
/// assert!((b[0] - 0.46700280112035486).abs() < 1e-12);
/// assert!((b[1] - 1.6378711484593964).abs() < 1e-12);
/// assert!((b[2] - 0.969019607843137).abs() < 1e-12);
/// assert_eq!(fit.df_residual(), 4);
/// assert!((fit.r_squared() - 0.9987906399143139).abs() < 1e-12);
/// assert!(fit.p_values()[1] < 1e-3 && fit.f_p_value() < 1e-5);
/// assert!((fit.predict(&[8.0, 8.0]).unwrap() - 21.322128851540622).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct Regression<T> {
    /// Whether an intercept was fitted, as the first coefficient.
    intercept: bool,
    /// Whether the model has a constant, and the total sum of squares is about the mean.
    centred: bool,
    /// The observations of positive weight.
    used: usize,
    coefficients: Vec<T>,
    std_errors: Vec<T>,
    t_statistics: Vec<T>,
    p_values: Vec<T>,
    residuals: Vec<T>,
    fitted: Vec<T>,
    rss: f64,
    tss: f64,
    sigma: f64,
    r_squared: f64,
    adj_r_squared: f64,
    f_statistic: f64,
    f_p_value: f64,
    /// The coefficients, in the units of the data.
    beta: Vec<Dd>,
    /// The inverse of the `R` of the scaled design: upper triangular, column after column.
    rinv: Vec<f64>,
    /// The exponent each column of the design was scaled by.
    column_exp: Vec<i32>,
    /// The exponent the response was scaled by.
    y_exp: i32,
    /// The even exponent the weights were scaled by.
    w_exp: i32,
    /// The residual standard error of the scaled problem.
    sigma_scaled: f64,
    /// The decomposition of the scaled design, for the leverages.
    qr: Qr<f64>,
    /// The observations of weight 0, in ascending order.
    unused: Vec<usize>,
}

/// The fit of `y` on the columns of `x` by ordinary least squares: the coefficients that
/// make `Σ (yᵢ − xᵢᵀβ)²` the smallest. Each row of `x` is an observation and each column a
/// variable; with `intercept`, a column of ones is added before them and its coefficient
/// comes first.
///
/// `None` when no fit can be given:
///
/// * `y` has not as many elements as `x` has rows;
/// * there is no coefficient to fit (`x` has no column, and no intercept is asked for);
/// * there are not more observations than coefficients (`n ≤ p`: no degree of freedom is
///   left for the errors);
/// * a datum is NaN or infinite;
/// * the columns are linearly dependent, to the precision of the floats: a column of zeros,
///   a column repeated, a column of ones beside the intercept. The test is on the diagonal
///   of `R`, the distance of each column from the span of those before it: the design is
///   refused when one is within `max(n, 32)·2⁻⁵¹` of its column's length, after the scaling
///   of the columns. A design that passes may still be close to dependent: its standard
///   errors lose the digits of its condition number.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::ols;
///
/// let x = Matrix::from_columns(&[[1.0_f64, 2.0, 3.0, 4.0, 5.0]]);
/// let y = [2.1_f64, 3.9, 6.2, 7.8, 10.1];
/// let fit = ols(&x, &y, true).unwrap();
/// assert!((fit.coefficients()[0] - 0.05).abs() < 1e-12);
/// assert!((fit.coefficients()[1] - 1.99).abs() < 1e-12);
/// assert!((fit.std_errors()[1] - 0.05972157622389643).abs() < 1e-12);
/// // Through the origin: one coefficient, and the uncentred R².
/// let origin = ols(&x, &y, false).unwrap();
/// assert!((origin.coefficients()[0] - 2.0036363636363634).abs() < 1e-12);
/// assert!(origin.r_squared() > 0.999);
/// // A repeated column is refused.
/// let twice = Matrix::from_columns(&[[1.0_f64, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]]);
/// assert!(ols(&twice, &y, true).is_none());
/// ```
pub fn ols<T: Real>(x: &Matrix<T>, y: &[T], intercept: bool) -> Option<Regression<T>> {
    fit(x, y, None, intercept)
}

/// The fit of `y` on the columns of `x` by weighted least squares: the coefficients that make
/// `Σ wᵢ(yᵢ − xᵢᵀβ)²` the smallest. A weight is the reciprocal of the variance of its
/// observation, up to a common factor: the model is `Var(εᵢ) = σ²/wᵢ`. The rows of the design
/// and the response are multiplied by `√wᵢ` and fitted as by [`ols`], to which equal weights
/// reduce it.
///
/// An observation of weight 0 takes no part in the fit and is not counted in `n`; its fitted
/// value and its residual are still given, and its leverage is 0. Multiplying every weight
/// by a constant changes the residual standard error and the sums of squares by it, and
/// nothing else.
///
/// `None` as [`ols`], and when `weights` has not as many elements as `y` or a weight is
/// negative, NaN or infinite.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::wls;
///
/// let x = Matrix::from_columns(&[[1.0_f64, 2.0, 3.0, 4.0, 5.0]]);
/// let y = [2.1_f64, 3.9, 6.2, 7.8, 10.1];
/// let w = [1.0_f64, 2.0, 4.0, 2.0, 1.0];
/// let fit = wls(&x, &y, &w, true).unwrap();
/// assert!((fit.coefficients()[0] - 0.09).abs() < 1e-12);
/// assert!((fit.coefficients()[1] - 1.9833333333333334).abs() < 1e-12);
/// assert!((fit.r_squared() - 0.9945081184336199).abs() < 1e-12);
/// assert!(wls(&x, &y, &[1.0, 1.0, -1.0, 1.0, 1.0], true).is_none());
/// ```
pub fn wls<T: Real>(
    x: &Matrix<T>,
    y: &[T],
    weights: &[T],
    intercept: bool,
) -> Option<Regression<T>> {
    fit(x, y, Some(weights), intercept)
}

/// The inverse of the upper triangle of order `p` in the first `p` rows of `r` (leading
/// dimension `p`), column after column; the triangle has no zero on its diagonal.
fn inverse_of_triangle(r: &[f64], p: usize) -> Vec<f64> {
    let mut inv = vec![0.0; p * p];
    for j in 0..p {
        // Column j of the inverse: R·u = e_j, from the diagonal up.
        inv[j + j * p] = 1.0 / r[j + j * p];
        for i in (0..j).rev() {
            let mut s = 0.0;
            for k in i + 1..=j {
                s += r[i + k * p] * inv[k + j * p];
            }
            inv[i + j * p] = -s / r[i + i * p];
        }
    }
    inv
}

/// `R⁻ᵀ·v` for the inverse `rinv` of an upper triangle of order `p`.
fn times_transpose(rinv: &[f64], p: usize, v: &[f64]) -> Vec<f64> {
    (0..p)
        .map(|j| (0..=j).map(|i| rinv[i + j * p] * v[i]).sum())
        .collect()
}

/// `R⁻¹·v` for the inverse `rinv` of an upper triangle of order `p`.
fn times(rinv: &[f64], p: usize, v: &[f64]) -> Vec<f64> {
    (0..p)
        .map(|i| (i..p).map(|j| rinv[i + j * p] * v[j]).sum())
        .collect()
}

/// The length of row `j` of the inverse `rinv` of an upper triangle of order `p`.
fn row_length(rinv: &[f64], p: usize, j: usize) -> f64 {
    (j..p)
        .map(|k| rinv[j + k * p] * rinv[j + k * p])
        .sum::<f64>()
        .sqrt()
}

/// The scaled data of a fit: `n` observations of the columns of the design, the largest element of each
/// column, of the response and of the weights in `[1, 2)` (the weights in `[1, 4)`).
struct Data {
    n: usize,
    /// The design, column after column.
    x: Vec<f64>,
    y: Vec<f64>,
    /// The weights, `None` when all are 1.
    w: Option<Vec<f64>>,
}

impl Data {
    /// `ρ = y − X·β`.
    fn residuals(&self, beta: &[Dd]) -> Vec<Dd> {
        let mut rho: Vec<Dd> = self.y.iter().map(|&v| Dd::new(v)).collect();
        for (column, b) in self.x.chunks_exact(self.n).zip(beta) {
            for (r, &v) in rho.iter_mut().zip(column) {
                *r = r.sub(b.mul_f64(v));
            }
        }
        rho
    }

    /// Makes 0 of each residual that is within the rounding of its own evaluation: at most
    /// `2⁻⁹⁶` of `|yᵢ| + Σ |xᵢⱼ·βⱼ|`, where the double-double sum is good to about `2⁻¹⁰⁴`
    /// of it for each term. A fit without error then has no residual at all.
    fn clear_rounding(&self, beta: &[Dd], rho: &mut [Dd]) {
        let mut size: Vec<f64> = self.y.iter().map(|y| y.abs()).collect();
        for (column, b) in self.x.chunks_exact(self.n).zip(beta) {
            for (s, v) in size.iter_mut().zip(column) {
                *s += (v * b.hi).abs();
            }
        }
        for (r, s) in rho.iter_mut().zip(&size) {
            if r.hi.abs() <= ROUNDING * s {
                *r = Dd::new(0.0);
            }
        }
    }

    /// `ρᵢ·wᵢ`.
    fn weighted(&self, rho: &[Dd]) -> Vec<Dd> {
        match &self.w {
            Some(w) => rho.iter().zip(w).map(|(r, &w)| r.mul_f64(w)).collect(),
            None => rho.to_vec(),
        }
    }

    /// `Xᵀ·W·ρ`, the gradient of half the sum of squares with its sign changed.
    fn gradient(&self, rho: &[Dd]) -> Vec<f64> {
        let wr = self.weighted(rho);
        self.x
            .chunks_exact(self.n)
            .map(|column| total(wr.iter().zip(column).map(|(r, &v)| r.mul_f64(v))).value())
            .collect()
    }

    /// `Σ wᵢ·dᵢ²`.
    fn squares(&self, d: &[Dd]) -> Dd {
        match &self.w {
            Some(w) => total(d.iter().zip(w).map(|(d, &w)| d.mul(*d).mul_f64(w))),
            None => total(d.iter().map(|d| d.mul(*d))),
        }
    }

    /// The total sum of squares of the response: about its weighted mean, or about 0.
    fn total_squares(&self, centred: bool) -> Dd {
        let y: Vec<Dd> = self.y.iter().map(|&v| Dd::new(v)).collect();
        if !centred {
            return self.squares(&y);
        }
        let (sum, count) = match &self.w {
            Some(w) => (
                total(y.iter().zip(w).map(|(y, &w)| y.mul_f64(w))),
                total(w.iter().map(|&w| Dd::new(w))),
            ),
            None => (total(y.iter().copied()), Dd::new(self.n as f64)),
        };
        let mean = sum.div(count);
        let about: Vec<Dd> = y.iter().map(|y| y.sub(mean)).collect();
        self.squares(&about)
    }
}

/// The fit of [`ols`] and [`wls`].
fn fit<T: Real>(
    x: &Matrix<T>,
    y: &[T],
    weights: Option<&[T]>,
    intercept: bool,
) -> Option<Regression<T>> {
    let (n, columns) = x.shape();
    let p = columns + usize::from(intercept);
    if y.len() != n || p == 0 || weights.is_some_and(|w| w.len() != n) {
        return None;
    }
    if !x.as_slice().iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let weights: Option<Vec<f64>> = weights.map(|w| w.iter().map(|w| w.to_f64()).collect());
    if let Some(w) = &weights
        && !w.iter().all(|w| w.is_finite() && *w >= 0.0)
    {
        return None;
    }
    let used = weights
        .as_ref()
        .map_or(n, |w| w.iter().filter(|w| **w > 0.0).count());
    if used <= p {
        return None;
    }

    // The scaled data. A column of zeros has no largest element, and is dependent.
    let mut column_exp = Vec::with_capacity(p);
    let mut xs = Vec::with_capacity(n.checked_mul(p)?);
    let mut constant = intercept;
    if intercept {
        column_exp.push(0);
        xs.resize(n, 1.0);
    }
    for j in 0..columns {
        let column = x.column(j);
        let e = top(column.iter().map(|v| v.to_f64()))?;
        column_exp.push(e);
        xs.extend(column.iter().map(|v| ldexp(v.to_f64(), -e)));
        constant |= column.iter().all(|v| *v == column[0]);
    }
    let y_exp = top(y.iter().map(|v| v.to_f64())).unwrap_or(0);
    let ys: Vec<f64> = y.iter().map(|v| ldexp(v.to_f64(), -y_exp)).collect();
    let (w_exp, ws) = match &weights {
        Some(w) => {
            let e = top(w.iter().copied())?;
            let e = e - e.rem_euclid(2);
            (e, Some(w.iter().map(|w| ldexp(*w, -e)).collect::<Vec<_>>()))
        }
        None => (0, None),
    };
    let data = Data {
        n,
        x: xs,
        y: ys,
        w: ws,
    };

    // The design and the response with the square roots of the weights on their rows.
    let (a, b) = match &data.w {
        Some(w) => {
            let roots: Vec<f64> = w.iter().map(|w| w.sqrt()).collect();
            let mut a = data.x.clone();
            for column in a.chunks_exact_mut(n) {
                for (v, r) in column.iter_mut().zip(&roots) {
                    *v *= r;
                }
            }
            let b = data.y.iter().zip(&roots).map(|(y, r)| y * r).collect();
            (a, b)
        }
        None => (data.x.clone(), data.y.clone()),
    };
    let lengths: Vec<f64> = a
        .chunks_exact(n)
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let qr = Matrix::from_column_major(n, p, a).qr();
    let r = qr.r().into_vec();
    let tolerance = DEPENDENT * n.max(32) as f64;
    for (j, length) in lengths.iter().enumerate() {
        let d = r[j + j * p].abs();
        if !d.is_finite() || d <= tolerance * length {
            return None;
        }
    }
    let first = qr.solve(&Matrix::from_column_major(n, 1, b))?;
    let rinv = inverse_of_triangle(&r, p);

    // The correction of the coefficients by the gradient of the sum of squares.
    let mut beta: Vec<Dd> = first.as_slice().iter().map(|&v| Dd::new(v)).collect();
    let mut rho = data.residuals(&beta);
    let mut last = f64::INFINITY;
    for _ in 0..STEPS {
        let g = data.gradient(&rho);
        let step = times(&rinv, p, &times_transpose(&rinv, p, &g));
        let size = step.iter().fold(0.0f64, |m, s| m.max(s.abs()));
        // A step that is no smaller than the last one is noise, and so is a NaN.
        if size.is_nan() || size >= last || size == 0.0 {
            break;
        }
        for (b, s) in beta.iter_mut().zip(&step) {
            *b = b.add_f64(*s);
        }
        rho = data.residuals(&beta);
        let largest = beta.iter().fold(0.0f64, |m, b| m.max(b.hi.abs()));
        let small =
            |(b, s): (&Dd, &f64)| s.abs() <= DONE * b.hi.abs() || s.abs() <= DONE * DONE * largest;
        if beta.iter().zip(&step).all(small) {
            break;
        }
        last = size;
    }

    data.clear_rounding(&beta, &mut rho);

    // The sums of squares and what follows, of the scaled problem.
    let df = (used - p) as f64;
    let rss = data.squares(&rho);
    let tss = data.total_squares(constant);
    let explained = tss.sub(rss);
    let variance = rss.div(Dd::new(df));
    let sigma_scaled = variance.sqrt().value();
    let (r_squared, adj_r_squared) = if tss.hi > 0.0 {
        // 1 − (1 − R²)(n − c)/(n − p), with 1 − R² = RSS/TSS.
        let over = Dd::new((used - usize::from(constant)) as f64).div(Dd::new(df));
        let adjusted = Dd::new(1.0).sub(rss.div(tss).mul(over));
        (explained.div(tss).value().min(1.0), adjusted.value())
    } else {
        (f64::NAN, f64::NAN)
    };
    let model_df = (p - usize::from(constant)) as f64;
    let (f_statistic, f_p_value) = if model_df == 0.0 {
        (f64::NAN, f64::NAN)
    } else {
        let f = if rss.hi > 0.0 {
            let ratio = explained.div(Dd::new(model_df)).div(variance);
            ratio.value().max(0.0)
        } else if explained.hi > 0.0 {
            // A fit without error.
            f64::INFINITY
        } else {
            f64::NAN
        };
        let p_value = match FisherF::new(model_df, df) {
            Some(d) if !f.is_nan() => d.sf(f),
            _ => f64::NAN,
        };
        (f, p_value)
    };

    // Back in the units of the data.
    let student = StudentT::new(df)?;
    let mut std_errors = Vec::with_capacity(p);
    let mut t_statistics = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut coefficients = Vec::with_capacity(p);
    for (j, b) in beta.iter_mut().enumerate() {
        let se = sigma_scaled * row_length(&rinv, p, j);
        let t = b.value() / se;
        t_statistics.push(T::from_f64(t));
        p_values.push(T::from_f64(two_sided(&student, t)));
        let e = y_exp - column_exp[j];
        std_errors.push(T::from_f64(ldexp(se, e)));
        *b = scaled(*b, e);
        coefficients.push(T::from_f64(b.value()));
    }
    let residuals = rho
        .iter()
        .map(|r| T::from_f64(ldexp(r.value(), y_exp)))
        .collect();
    let fitted = rho
        .iter()
        .zip(&data.y)
        .map(|(r, &y)| T::from_f64(ldexp(Dd::new(y).sub(*r).value(), y_exp)))
        .collect();
    Some(Regression {
        intercept,
        centred: constant,
        used,
        coefficients,
        std_errors,
        t_statistics,
        p_values,
        residuals,
        fitted,
        rss: ldexp(rss.value(), 2 * y_exp + w_exp),
        tss: ldexp(tss.value(), 2 * y_exp + w_exp),
        sigma: ldexp(sigma_scaled, y_exp + w_exp / 2),
        r_squared,
        adj_r_squared,
        f_statistic,
        f_p_value,
        beta,
        rinv,
        column_exp,
        y_exp,
        w_exp,
        sigma_scaled,
        qr,
        unused: weights.map_or_else(Vec::new, |w| (0..n).filter(|&i| w[i] == 0.0).collect()),
    })
}

/// The two-sided p-value of a t statistic: twice the upper tail at `|t|`.
fn two_sided(student: &StudentT<f64>, t: f64) -> f64 {
    if t.is_nan() {
        f64::NAN
    } else {
        (2.0 * student.sf(t.abs())).min(1.0)
    }
}

impl<T: Real> Regression<T> {
    /// The coefficients, in the order of the columns of the design, the intercept first if
    /// one was fitted.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.coefficients()[0] - 0.9).abs() < 1e-12);
    /// assert!((fit.coefficients()[1] - 2.15).abs() < 1e-12);
    /// ```
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// The standard errors of the coefficients: the square roots of the diagonal of
    /// [`covariance`](Regression::covariance).
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.std_errors()[0] - 0.1620185174601965).abs() < 1e-12);
    /// assert!((fit.std_errors()[1] - 0.08660254037844387).abs() < 1e-12);
    /// ```
    pub fn std_errors(&self) -> &[T] {
        &self.std_errors
    }

    /// The t statistics of the coefficients, each over its standard error: what tests a
    /// coefficient of 0. For a fit without error they are infinite (NaN for a coefficient of
    /// 0).
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.t_statistics()[1] - 24.826061575153908).abs() < 1e-11);
    /// ```
    pub fn t_statistics(&self) -> &[T] {
        &self.t_statistics
    }

    /// The two-sided p-values of the t statistics, from Student's t distribution of
    /// [`df_residual`](Regression::df_residual) degrees of freedom: the probability of a
    /// statistic at least as far from 0 when the coefficient is 0.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.p_values()[0] - 0.03091257629530209).abs() < 1e-12);
    /// assert!((fit.p_values()[1] - 0.0016185605429700786).abs() < 1e-12);
    /// ```
    pub fn p_values(&self) -> &[T] {
        &self.p_values
    }

    /// The number of observations of the fit: those of positive weight.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::wls;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0, 4.0]]);
    /// let fit = wls(&x, &[1.0, 3.0, 5.0, 7.5, 0.0], &[1.0, 1.0, 1.0, 1.0, 0.0], true).unwrap();
    /// assert_eq!(fit.observations(), 4);
    /// assert_eq!(fit.residuals().len(), 5);
    /// ```
    pub fn observations(&self) -> usize {
        self.used
    }

    /// The number of coefficients, the intercept among them.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// assert_eq!(ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap().parameters(), 2);
    /// assert_eq!(ols(&x, &[1.0, 3.0, 5.0, 7.5], false).unwrap().parameters(), 1);
    /// ```
    pub fn parameters(&self) -> usize {
        self.coefficients.len()
    }

    /// Whether an intercept was fitted, as the first coefficient.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// assert!(ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap().has_intercept());
    /// ```
    pub fn has_intercept(&self) -> bool {
        self.intercept
    }

    /// The residual degrees of freedom, `n − p`.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// assert_eq!(ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap().df_residual(), 2);
    /// ```
    pub fn df_residual(&self) -> usize {
        self.used - self.coefficients.len()
    }

    /// The degrees of freedom of the model: the coefficients but the constant, `p − 1` with
    /// a fitted intercept or a constant column, and `p` without.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// assert_eq!(ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap().df_model(), 1);
    /// assert_eq!(ols(&x, &[1.0, 3.0, 5.0, 7.5], false).unwrap().df_model(), 1);
    /// ```
    pub fn df_model(&self) -> usize {
        self.coefficients.len() - usize::from(self.centred)
    }

    /// The residuals `yᵢ − ŷᵢ`, in the units of the response (not weighted).
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// let e = fit.residuals();
    /// assert!((e[0] - 0.1).abs() < 1e-14 && (e[3] - 0.15).abs() < 1e-12);
    /// // With an intercept they sum to nothing.
    /// assert!(e.iter().sum::<f64>().abs() < 1e-12);
    /// ```
    pub fn residuals(&self) -> &[T] {
        &self.residuals
    }

    /// The fitted values `ŷᵢ = xᵢᵀβ`.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.fitted()[2] - 5.2).abs() < 1e-12);
    /// ```
    pub fn fitted(&self) -> &[T] {
        &self.fitted
    }

    /// The residual sum of squares `Σ wᵢ(yᵢ − ŷᵢ)²`.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.rss() - 0.075).abs() < 1e-12);
    /// ```
    pub fn rss(&self) -> T {
        T::from_f64(self.rss)
    }

    /// The total sum of squares: `Σ wᵢ(yᵢ − ȳ)²` about the weighted mean with a constant in
    /// the model, `Σ wᵢyᵢ²` without.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let y = [1.0_f64, 3.0, 5.0, 7.5];
    /// assert!((ols(&x, &y, true).unwrap().tss() - 23.1875).abs() < 1e-12);
    /// assert!((ols(&x, &y, false).unwrap().tss() - 91.25).abs() < 1e-12);
    /// ```
    pub fn tss(&self) -> T {
        T::from_f64(self.tss)
    }

    /// The residual standard error `σ̂ = √(RSS/(n − p))`, the estimate of the standard
    /// deviation of an error of weight 1.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.sigma() - 0.19364916731037085).abs() < 1e-12);
    /// ```
    pub fn sigma(&self) -> T {
        T::from_f64(self.sigma)
    }

    /// The coefficient of determination `R² = 1 − RSS/TSS`, with the total sum of squares of
    /// [`tss`](Regression::tss): centred with a constant in the model, uncentred without.
    /// NaN when the total sum of squares is 0.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.r_squared() - 0.9967654986522911).abs() < 1e-12);
    /// ```
    pub fn r_squared(&self) -> T {
        T::from_f64(self.r_squared)
    }

    /// The adjusted R², `1 − (1 − R²)(n − c)/(n − p)`, with `c = 1` with a constant in the
    /// model and 0 without.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.adj_r_squared() - 0.9951482479784367).abs() < 1e-12);
    /// ```
    pub fn adj_r_squared(&self) -> T {
        T::from_f64(self.adj_r_squared)
    }

    /// The F statistic of the regression, `((TSS − RSS)/q)/(RSS/(n − p))` with `q` the
    /// [`df_model`](Regression::df_model): what tests that every coefficient but the constant
    /// is 0. NaN for a model of the constant alone, infinite for a fit without error.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.f_statistic() - 616.3333333333334).abs() < 1e-9);
    /// ```
    pub fn f_statistic(&self) -> T {
        T::from_f64(self.f_statistic)
    }

    /// The p-value of the [`f_statistic`](Regression::f_statistic): the upper tail of the F
    /// distribution of `q` and `n − p` degrees of freedom, computed as such.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// // One variable: the p-value of its t statistic.
    /// assert!((fit.f_p_value() - fit.p_values()[1]).abs() < 1e-12);
    /// ```
    pub fn f_p_value(&self) -> T {
        T::from_f64(self.f_p_value)
    }

    /// The covariance matrix of the estimates, `σ̂²·(XᵀWX)⁻¹`, computed as `σ̂²·R⁻¹·R⁻ᵀ` from
    /// the triangle of the decomposition: symmetric, of the order of the coefficients.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// let c = fit.covariance();
    /// assert!((c[(0, 0)] - 0.02625).abs() < 1e-12);
    /// assert!((c[(0, 1)] - -0.01125).abs() < 1e-12);
    /// assert!((c[(1, 1)] - 0.0075).abs() < 1e-12);
    /// assert_eq!(c[(0, 1)], c[(1, 0)]);
    /// ```
    pub fn covariance(&self) -> Matrix<T> {
        let p = self.coefficients.len();
        let s2 = self.sigma_scaled * self.sigma_scaled;
        let mut out = Matrix::from_fn(p, p, |_, _| T::ZERO);
        for j in 0..p {
            for i in 0..=j {
                let dot: f64 = (j..p)
                    .map(|k| self.rinv[i + k * p] * self.rinv[j + k * p])
                    .sum();
                let e = 2 * self.y_exp - self.column_exp[i] - self.column_exp[j];
                let v = T::from_f64(ldexp(s2 * dot, e));
                out[(i, j)] = v;
                out[(j, i)] = v;
            }
        }
        out
    }

    /// The confidence intervals of the coefficients at the `level`: `βⱼ ± t·seⱼ`, with `t`
    /// the upper `(1 − level)/2` point of Student's t distribution of `n − p` degrees of
    /// freedom. `None` for a level that is not strictly between 0 and 1.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// let ci = fit.confidence_intervals(0.95).unwrap();
    /// assert!((ci[1].lower - 1.7773793432374498).abs() < 1e-12);
    /// assert!((ci[1].upper - 2.522620656762549).abs() < 1e-12);
    /// assert!(fit.confidence_intervals(1.5).is_none());
    /// ```
    pub fn confidence_intervals(&self, level: T) -> Option<Vec<Interval<T>>> {
        let t = self.critical(level)?;
        let p = self.coefficients.len();
        Some(
            (0..p)
                .map(|j| {
                    let se = ldexp(
                        self.sigma_scaled * row_length(&self.rinv, p, j),
                        self.y_exp - self.column_exp[j],
                    );
                    let (lower, upper) = around(self.beta[j], t, Dd::new(se));
                    Interval {
                        lower: T::from_f64(lower),
                        upper: T::from_f64(upper),
                    }
                })
                .collect(),
        )
    }

    /// The upper `(1 − level)/2` point of Student's t distribution of the residual degrees
    /// of freedom.
    fn critical(&self, level: T) -> Option<f64> {
        Some(StudentT::new(self.df_residual() as f64)?.isf(tail(level)?))
    }

    /// The leverages: the diagonal of the hat matrix `H = X(XᵀWX)⁻¹XᵀW`, `hᵢ` the weight of
    /// `yᵢ` in its own fitted value. Each is between 0 and 1 and they sum to the number of
    /// coefficients. They are the sums of the squares of the rows of `Q`, which is formed
    /// for it; the hat matrix is not.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// let h = fit.leverage();
    /// assert!((h[0] - 0.7).abs() < 1e-15 && (h[1] - 0.3).abs() < 1e-12);
    /// assert!((h.iter().sum::<f64>() - 2.0).abs() < 1e-12);
    /// ```
    pub fn leverage(&self) -> Vec<T> {
        let q = self.qr.q();
        let n = q.rows();
        let mut h = vec![0.0f64; n];
        if n > 0 {
            for column in q.as_slice().chunks_exact(n) {
                for (h, v) in h.iter_mut().zip(column) {
                    *h += v * v;
                }
            }
        }
        // An observation of weight 0 has a row of zeros, and the rounding of `Q` in it.
        for &i in &self.unused {
            h[i] = 0.0;
        }
        h.into_iter().map(|h| T::from_f64(h.min(1.0))).collect()
    }

    /// The row of a new observation as the scaled design has it, the constant of the
    /// intercept before it; `None` unless it has as many elements as the design had columns.
    fn row(&self, x: &[T]) -> Option<Vec<f64>> {
        let lead = usize::from(self.intercept);
        if x.len() + lead != self.coefficients.len() {
            return None;
        }
        let mut row = Vec::with_capacity(x.len() + lead);
        if self.intercept {
            row.push(1.0);
        }
        row.extend(
            x.iter()
                .zip(&self.column_exp[lead..])
                .map(|(v, e)| ldexp(v.to_f64(), -e)),
        );
        Some(row)
    }

    /// `xᵀβ` for the new observation `x`.
    fn value_at(&self, x: &[T]) -> Dd {
        let lead = usize::from(self.intercept);
        let start = if self.intercept {
            self.beta[0]
        } else {
            Dd::new(0.0)
        };
        x.iter()
            .zip(&self.beta[lead..])
            .fold(start, |s, (v, b)| s.add(b.mul_f64(v.to_f64())))
    }

    /// The prediction `xᵀβ` for a new observation: `x` has the variables in the order of the
    /// columns of the design, without the constant of the intercept. `None` unless it has as
    /// many elements as the design had columns.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// assert!((fit.predict(&[4.0]).unwrap() - 9.5).abs() < 1e-12);
    /// assert!(fit.predict(&[4.0, 1.0]).is_none());
    /// ```
    pub fn predict(&self, x: &[T]) -> Option<T> {
        self.row(x)?;
        Some(T::from_f64(self.value_at(x).value()))
    }

    /// The prediction for a new observation with its standard error and its two intervals
    /// at the `level`: see [`Prediction`]. `None` unless `x` has as many elements as the
    /// design had columns and the level is strictly between 0 and 1.
    ///
    /// ```
    /// use a::math::matrix::Matrix;
    /// use a::math::stats::ols;
    ///
    /// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
    /// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
    /// let at = fit.predict_interval(&[4.0], 0.95).unwrap();
    /// assert!((at.value - 9.5).abs() < 1e-12);
    /// assert!((at.std_error - 0.23717082451262844).abs() < 1e-12);
    /// assert!((at.confidence.lower - 8.479536304493807).abs() < 1e-12);
    /// assert!((at.prediction.lower - 8.18258703396508).abs() < 1e-12);
    /// assert!(at.prediction.width() > at.confidence.width());
    /// ```
    pub fn predict_interval(&self, x: &[T], level: T) -> Option<Prediction<T>> {
        let row = self.row(x)?;
        let t = self.critical(level)?;
        let p = self.coefficients.len();
        let u = times_transpose(&self.rinv, p, &row);
        let spread: f64 = u.iter().map(|v| v * v).sum();
        let mean_error = ldexp(self.sigma_scaled * spread.sqrt(), self.y_exp);
        // The variance of a new observation of weight 1 is σ²: in the scaled units, 2^w_exp.
        let new_error = ldexp(
            self.sigma_scaled * (ldexp(1.0, self.w_exp) + spread).sqrt(),
            self.y_exp,
        );
        let value = self.value_at(x);
        let interval = |se: f64| {
            let (lower, upper) = around(value, t, Dd::new(se));
            Interval {
                lower: T::from_f64(lower),
                upper: T::from_f64(upper),
            }
        };
        Some(Prediction {
            value: T::from_f64(value.value()),
            std_error: T::from_f64(mean_error),
            confidence: interval(mean_error),
            prediction: interval(new_error),
        })
    }
}

/// The prediction of a [`Regression`] for a new observation `x`, from
/// [`Regression::predict_interval`].
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::ols;
///
/// let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
/// let fit = ols(&x, &[1.0, 3.0, 5.0, 7.5], true).unwrap();
/// let at = fit.predict_interval(&[1.5], 0.95).unwrap();
/// assert!((at.value - 4.125).abs() < 1e-12);
/// assert!(at.confidence.contains(at.value) && at.prediction.contains(at.value));
/// assert!(at.prediction.lower < at.confidence.lower);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction<T> {
    /// The predicted mean of the response, `xᵀβ`.
    pub value: T,
    /// The standard error of the predicted mean, `σ̂·√(xᵀ(XᵀWX)⁻¹x)`.
    pub std_error: T,
    /// The confidence interval of the mean of the response at `x`: `value ± t·std_error`.
    pub confidence: Interval<T>,
    /// The prediction interval of a new observation of weight 1 at `x`:
    /// `value ± t·σ̂·√(1 + xᵀ(XᵀWX)⁻¹x)`.
    pub prediction: Interval<T>,
}

/// The fit of a straight line `y = intercept + slope·x`, from [`simple_regression`].
///
/// # Examples
///
/// ```
/// use a::math::stats::simple_regression;
///
/// let fit = simple_regression(&[1.0_f64, 2.0, 3.0, 4.0], &[3.0, 5.0, 7.0, 9.0]).unwrap();
/// assert_eq!((fit.slope, fit.intercept, fit.r), (2.0, 1.0, 1.0));
/// assert_eq!((fit.slope_error, fit.p_value), (0.0, 0.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimpleRegression<T> {
    /// The slope of the line.
    pub slope: T,
    /// The value of the line at `x = 0`.
    pub intercept: T,
    /// The standard error of the slope.
    pub slope_error: T,
    /// The standard error of the intercept.
    pub intercept_error: T,
    /// Pearson's correlation coefficient of `x` and `y`; its square is the R² of the fit.
    pub r: T,
    /// The two-sided p-value of the slope, from Student's t distribution of `n − 2` degrees
    /// of freedom: the probability of a slope at least as far from 0 when there is none.
    pub p_value: T,
    /// The residual standard error, `√(RSS/(n − 2))`.
    pub sigma: T,
}

/// The straight line `y = intercept + slope·x` of least squares through the points
/// `(xᵢ, yᵢ)`, with the standard errors of its two coefficients, the correlation and the
/// p-value of the slope: SciPy's `linregress`. It is [`ols`] of `y` on the one column `x`
/// with an intercept, and [`correlation`] for `r`.
///
/// `None` for slices of different lengths, for fewer than three points (two points leave no
/// degree of freedom for the error), for a NaN or an infinity among the data and for `x` all
/// equal.
///
/// # Examples
///
/// ```
/// use a::math::stats::simple_regression;
///
/// let x = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
/// let y = [2.1_f64, 3.9, 6.2, 7.8, 10.1];
/// let fit = simple_regression(&x, &y).unwrap();
/// assert!((fit.slope - 1.99).abs() < 1e-12);
/// assert!((fit.intercept - 0.05).abs() < 1e-12);
/// assert!((fit.slope_error - 0.05972157622389643).abs() < 1e-12);
/// assert!((fit.intercept_error - 0.19807406022327453).abs() < 1e-12);
/// assert!((fit.r - 0.9986517555689656).abs() < 1e-12);
/// assert!((fit.p_value - 5.94153911175536e-5).abs() < 1e-16);
/// assert!(simple_regression(&[1.0_f64, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_none());
/// ```
pub fn simple_regression<T: Real>(x: &[T], y: &[T]) -> Option<SimpleRegression<T>> {
    if x.len() != y.len() {
        return None;
    }
    let design = Matrix::from_column_major(x.len(), 1, x.to_vec());
    let fit = ols(&design, y, true)?;
    Some(SimpleRegression {
        slope: fit.coefficients[1],
        intercept: fit.coefficients[0],
        slope_error: fit.std_errors[1],
        intercept_error: fit.std_errors[0],
        r: correlation(x, y)?,
        p_value: fit.p_values[1],
        sigma: fit.sigma(),
    })
}
