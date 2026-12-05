//! Covariance and correlation of two samples, ranks, and the covariance and correlation
//! matrices of the columns of a matrix.

use super::eft::{Acc, Dd, ldexp};
use super::moments::{Centre, Total as Sum, scan, total, values};
use super::order::Total;
use crate::math::matrix::Matrix;
use crate::math::special::Real;
use crate::sort::quick;

/// The deviations of one sample from its mean.
enum Deviations {
    /// An infinity or a NaN among the data.
    Nan,
    /// All the data are equal.
    Flat,
    /// The scaled deviations are `centre.z(x)`.
    About(Centre),
}

/// The deviations of the data, which are not empty.
fn deviations<I: Iterator<Item = f64> + Clone>(data: I) -> Deviations {
    let s = scan(data.clone());
    let Sum::Finite(sum, exp) = total(data, &s) else {
        return Deviations::Nan;
    };
    match Centre::new(sum, exp, Dd::new(s.n as f64), s.min, s.max) {
        Some(c) => Deviations::About(c),
        None => Deviations::Flat,
    }
}

/// The sums of products of the deviations of two samples.
enum Cross {
    /// An infinity or a NaN among the data.
    Nan,
    /// One of the samples has all its data equal.
    Flat,
    /// `Σzₓ²`, `Σzₓz_y` and `Σz_y²` of the scaled deviations, and their two shifts.
    Sums(Dd, Dd, Dd, i32, i32),
}

/// The sums of products of the deviations of two samples of the same length, not empty.
fn cross<I, J>(x: I, y: J) -> Cross
where
    I: Iterator<Item = f64> + Clone,
    J: Iterator<Item = f64> + Clone,
{
    let (dx, dy) = (deviations(x.clone()), deviations(y.clone()));
    let (cx, cy) = match (dx, dy) {
        (Deviations::Nan, _) | (_, Deviations::Nan) => return Cross::Nan,
        (Deviations::Flat, _) | (_, Deviations::Flat) => return Cross::Flat,
        (Deviations::About(cx), Deviations::About(cy)) => (cx, cy),
    };
    let (mut xx, mut xy, mut yy) = (Acc::default(), Acc::default(), Acc::default());
    for (x, y) in x.zip(y) {
        let (zx, zy) = (cx.z(x), cy.z(y));
        xx.add_dd(zx.mul(zx));
        xy.add_dd(zx.mul(zy));
        yy.add_dd(zy.mul(zy));
    }
    Cross::Sums(xx.total(), xy.total(), yy.total(), cx.shift, cy.shift)
}

/// The covariance with the divisor `n − ddof`.
fn covariance_of<T: Real>(x: &[T], y: &[T], ddof: usize) -> Option<T> {
    if x.len() != y.len() || x.len() <= ddof {
        return None;
    }
    Some(T::from_f64(match cross(values(x), values(y)) {
        Cross::Nan => f64::NAN,
        Cross::Flat => 0.0,
        Cross::Sums(_, xy, _, sx, sy) => {
            ldexp(xy.div_f64((x.len() - ddof) as f64).value(), sx + sy)
        }
    }))
}

/// Pearson's coefficient of two samples of the same length, at least 2.
fn pearson<I, J>(x: I, y: J) -> f64
where
    I: Iterator<Item = f64> + Clone,
    J: Iterator<Item = f64> + Clone,
{
    match cross(x, y) {
        Cross::Nan | Cross::Flat => f64::NAN,
        Cross::Sums(xx, xy, yy, _, _) => xy.div(xx.mul(yy).sqrt()).value().clamp(-1.0, 1.0),
    }
}

/// The sample covariance `Σ(xᵢ − x̄)(yᵢ − ȳ)/(n − 1)`; `None` if the samples are not of the
/// same length, or have fewer than two data.
///
/// The means are in double-double and so are the deviations, their products and the sum of
/// those: within 0.51 ulp of the exact covariance of the data (0.5 measured), plus `2⁻⁹⁸` of
/// `Σ|xᵢ − x̄||yᵢ − ȳ|/(n − 1)`, which is nothing unless the covariance is `10¹³` times smaller
/// than the spreads allow. Large common offsets cost nothing. It is NumPy's `cov(x, y)[0, 1]`.
///
/// A NaN or an infinity among the data gives NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::covariance;
///
/// assert_eq!(covariance(&[1.0_f64, 2.0, 3.0], &[2.0, 4.0, 9.0]), Some(3.5));
/// assert_eq!(covariance(&[1.0_f64, 2.0], &[1.0]), None);
/// ```
pub fn covariance<T: Real>(x: &[T], y: &[T]) -> Option<T> {
    covariance_of(x, y, 1)
}

/// The population covariance `Σ(xᵢ − x̄)(yᵢ − ȳ)/n`; `None` if the samples are not of the same
/// length, or are empty.
///
/// Computed as [`covariance`] is. NumPy's `cov(x, y, ddof=0)[0, 1]`.
///
/// # Examples
///
/// ```
/// use a::math::stats::population_covariance;
///
/// assert_eq!(population_covariance(&[1.0_f64, 3.0], &[2.0, 6.0]), Some(2.0));
/// ```
pub fn population_covariance<T: Real>(x: &[T], y: &[T]) -> Option<T> {
    covariance_of(x, y, 0)
}

/// Pearson's correlation coefficient
/// `r = Σ(xᵢ − x̄)(yᵢ − ȳ)/√(Σ(xᵢ − x̄)²·Σ(yᵢ − ȳ)²)`, in `[−1, 1]`; `None` if the samples are
/// not of the same length, or have fewer than two data.
///
/// The three sums are computed as [`covariance`] computes its own, and the ratio in
/// double-double: within 0.51 ulp (0.5 measured), plus the same `2⁻⁹⁸` of the products'
/// sizes. It is NumPy's `corrcoef(x, y)[0, 1]` and SciPy's `pearsonr`.
///
/// NaN if either sample has all its data equal (it has no spread to correlate), and for a NaN
/// or an infinity among the data.
///
/// # Examples
///
/// ```
/// use a::math::stats::correlation;
///
/// assert_eq!(correlation(&[1.0_f64, 2.0, 3.0], &[10.0, 20.0, 30.0]), Some(1.0));
/// assert_eq!(correlation(&[1.0_f64, 2.0, 3.0], &[3.0, 2.0, 1.0]), Some(-1.0));
/// assert!(correlation(&[1.0_f64, 2.0], &[5.0, 5.0]).unwrap().is_nan());
/// ```
pub fn correlation<T: Real>(x: &[T], y: &[T]) -> Option<T> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    Some(T::from_f64(pearson(values(x), values(y))))
}

/// What rank equal data get.
///
/// These are the `method`s of SciPy's `rankdata`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Ties, ranks};
///
/// let x = [10.0_f64, 20.0, 20.0, 30.0];
/// assert_eq!(ranks(&x, Ties::Average), [1.0, 2.5, 2.5, 4.0]);
/// assert_eq!(ranks(&x, Ties::Min), [1.0, 2.0, 2.0, 4.0]);
/// assert_eq!(ranks(&x, Ties::Max), [1.0, 3.0, 3.0, 4.0]);
/// assert_eq!(ranks(&x, Ties::Dense), [1.0, 2.0, 2.0, 3.0]);
/// assert_eq!(ranks(&x, Ties::Ordinal), [1.0, 2.0, 3.0, 4.0]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Ties {
    /// The mean of the ranks they span: the ranks of Spearman's correlation and of the rank
    /// tests.
    #[default]
    Average,
    /// The least of the ranks they span ("competition" ranking: 1, 2, 2, 4).
    Min,
    /// The greatest of the ranks they span.
    Max,
    /// As [`Ties::Min`], but with no gaps after the ties: the rank is the number of distinct
    /// values up to the datum.
    Dense,
    /// Every datum its own rank, equal ones in the order they come in.
    Ordinal,
}

/// The ranks of the data, from 1, as `f64`s; `None` if a datum is NaN.
fn ranks_of<T: Real>(data: &[T], ties: Ties) -> Option<Vec<f64>> {
    if data.iter().any(|x| x.is_nan()) {
        return None;
    }
    // By value, equal values by position.
    let mut order: Vec<(Total<T>, usize)> = data
        .iter()
        .enumerate()
        .map(|(i, x)| (Total(*x), i))
        .collect();
    quick(&mut order);
    let n = order.len();
    let mut ranks = vec![0.0; n];
    let (mut start, mut dense) = (0, 0);
    while start < n {
        let mut end = start + 1;
        while end < n && order[end].0 == order[start].0 {
            end += 1;
        }
        dense += 1;
        // The ranks `start + 1 ..= end` are shared.
        for (at, (_, i)) in order[start..end].iter().enumerate() {
            ranks[*i] = match ties {
                Ties::Average => (start + 1 + end) as f64 / 2.0,
                Ties::Min => (start + 1) as f64,
                Ties::Max => end as f64,
                Ties::Dense => dense as f64,
                Ties::Ordinal => (start + 1 + at) as f64,
            };
        }
        start = end;
    }
    Some(ranks)
}

/// The ranks of the data in ascending order, from 1: the rank of a datum is its place among
/// the sorted data, and equal data share theirs as `ties` says.
///
/// SciPy's `rankdata(x, method=…)`. One sort, `O(n log n)`. If a datum is NaN, every rank is
/// NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::{Ties, ranks};
///
/// assert_eq!(ranks(&[0.5_f64, -1.0, 7.0, 0.5], Ties::Average), [2.5, 1.0, 4.0, 2.5]);
/// assert!(ranks::<f64>(&[], Ties::Average).is_empty());
/// ```
pub fn ranks<T: Real>(data: &[T], ties: Ties) -> Vec<T> {
    match ranks_of(data, ties) {
        Some(r) => r.into_iter().map(T::from_f64).collect(),
        None => vec![T::NAN; data.len()],
    }
}

/// Spearman's rank correlation coefficient `ρ`: Pearson's [`correlation`] of the ranks of the
/// two samples, equal data sharing the mean of their ranks. `None` if the samples are not of
/// the same length, or have fewer than two data.
///
/// It is 1 if one sample is an increasing function of the other and −1 if a decreasing one,
/// whatever the function. SciPy's `spearmanr`; within 0.51 ulp (0.5 measured), the ranks being
/// exact.
///
/// NaN if either sample has all its data equal, and for a NaN among the data. Infinities are
/// data like any other.
///
/// # Examples
///
/// ```
/// use a::math::stats::spearman_rho;
///
/// // Monotone, not linear.
/// assert_eq!(spearman_rho(&[1.0_f64, 2.0, 3.0, 4.0], &[1.0, 8.0, 27.0, 1e9]), Some(1.0));
/// assert_eq!(spearman_rho(&[1.0_f64, 2.0, 3.0], &[2.0, 3.0, 1.0]), Some(-0.5));
/// ```
pub fn spearman_rho<T: Real>(x: &[T], y: &[T]) -> Option<T> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let (Some(rx), Some(ry)) = (ranks_of(x, Ties::Average), ranks_of(y, Ties::Average)) else {
        return Some(T::NAN);
    };
    Some(T::from_f64(pearson(rx.iter().copied(), ry.iter().copied())))
}

/// Sorts `v` by merging and returns the number of inversions it had: the pairs out of order,
/// equal ones not counted. `buffer` is as long as `v`.
fn inversions<T: Real>(v: &mut [Total<T>], buffer: &mut [Total<T>]) -> u128 {
    let n = v.len();
    if n < 2 {
        return 0;
    }
    let mid = n / 2;
    let mut count = {
        let (left, right) = v.split_at_mut(mid);
        let (left_buffer, right_buffer) = buffer.split_at_mut(mid);
        inversions(left, left_buffer) + inversions(right, right_buffer)
    };
    buffer.copy_from_slice(v);
    let (left, right) = buffer.split_at(mid);
    let (mut i, mut j) = (0, 0);
    for slot in v.iter_mut() {
        if j < right.len() && (i == left.len() || right[j] < left[i]) {
            // It passes every element still on the left.
            count += (left.len() - i) as u128;
            *slot = right[j];
            j += 1;
        } else {
            *slot = left[i];
            i += 1;
        }
    }
    count
}

/// `Σ t(t − 1)/2` over the runs of `t` equal neighbours of `v`: the pairs that are tied.
fn tied_pairs<E: PartialEq>(v: &[E]) -> u128 {
    let (mut pairs, mut start) = (0u128, 0);
    for i in 1..=v.len() {
        if i == v.len() || v[i] != v[start] {
            let t = (i - start) as u128;
            pairs += t * (t - 1) / 2;
            start = i;
        }
    }
    pairs
}

/// Kendall's rank correlation coefficient `τ_b`:
/// `(C − D)/√((n₀ − n₁)(n₀ − n₂))`, where of the `n₀ = n(n − 1)/2` pairs of observations `C`
/// are concordant (in the same order in both samples), `D` are discordant, `n₁` are tied in
/// `x` and `n₂` in `y`. `None` if the samples are not of the same length, or have fewer than
/// two data.
///
/// Computed by Knight's algorithm (1966) in `O(n log n)`: the pairs are sorted by `x` and
/// then `y`, and the discordant pairs are the exchanges that a merge sort by `y` then makes.
/// The counts are exact integers, and the ratio is computed in double-double: within
/// 0.51 ulp (0.5 measured), for up to `10⁸` data, whose pairs an `f64` still counts. It is SciPy's `kendalltau`.
///
/// NaN if either sample has all its data equal, and for a NaN among the data. Infinities are
/// data like any other.
///
/// # Examples
///
/// ```
/// use a::math::stats::kendall_tau;
///
/// // Five of the six pairs are in the same order.
/// let tau = kendall_tau(&[1.0_f64, 2.0, 3.0, 4.0], &[1.0, 3.0, 2.0, 4.0]).unwrap();
/// assert_eq!(tau, 4.0 / 6.0);
/// assert_eq!(kendall_tau(&[1.0_f64, 2.0, 3.0], &[9.0, 4.0, 1.0]), Some(-1.0));
/// ```
pub fn kendall_tau<T: Real>(x: &[T], y: &[T]) -> Option<T> {
    let n = x.len();
    if n != y.len() || n < 2 {
        return None;
    }
    if x.iter().chain(y).any(|v| v.is_nan()) {
        return Some(T::NAN);
    }
    let mut pairs: Vec<(Total<T>, Total<T>)> = x
        .iter()
        .zip(y)
        .map(|(x, y)| (Total(*x), Total(*y)))
        .collect();
    quick(&mut pairs);
    let joint = tied_pairs(&pairs);
    let mut ys: Vec<Total<T>> = pairs.iter().map(|p| p.1).collect();
    let xs: Vec<Total<T>> = pairs.into_iter().map(|p| p.0).collect();
    let tied_x = tied_pairs(&xs);
    let mut buffer = xs;
    let discordant = inversions(&mut ys, &mut buffer);
    let tied_y = tied_pairs(&ys);
    let all = n as u128 * (n as u128 - 1) / 2;
    // C − D = n₀ − n₁ − n₂ + n₃ − 2D, with n₃ the pairs tied in both.
    let difference = (all + joint) as i128 - (tied_x + tied_y + 2 * discordant) as i128;
    let (a, b) = ((all - tied_x) as f64, (all - tied_y) as f64);
    Some(T::from_f64(if a == 0.0 || b == 0.0 {
        f64::NAN
    } else {
        Dd::new(difference as f64)
            .div(Dd::prod(a, b).sqrt())
            .value()
            .clamp(-1.0, 1.0)
    }))
}

/// The scaled deviations of a column, kept.
enum Column {
    Nan,
    Flat,
    About(Vec<Dd>, i32),
}

/// The deviations of each column of `m`, which has rows.
fn columns<T: Real>(m: &Matrix<T>) -> Vec<Column> {
    (0..m.cols())
        .map(|j| {
            let column = m.column(j);
            match deviations(values(column)) {
                Deviations::Nan => Column::Nan,
                Deviations::Flat => Column::Flat,
                Deviations::About(c) => {
                    Column::About(values(column).map(|x| c.z(x)).collect(), c.shift)
                }
            }
        })
        .collect()
}

/// `Σ aᵢbᵢ`.
fn dot(a: &[Dd], b: &[Dd]) -> Dd {
    let mut acc = Acc::default();
    for (a, b) in a.iter().zip(b) {
        acc.add_dd(a.mul(*b));
    }
    acc.total()
}

/// The symmetric matrix of order `p` whose element `(i, j)`, `i ≤ j`, is `f(i, j)`.
fn pairwise<T: Real>(p: usize, f: impl Fn(usize, usize) -> f64) -> Matrix<T> {
    let mut out = Matrix::from_fn(p, p, |_, _| T::ZERO);
    for j in 0..p {
        for i in 0..=j {
            let v = T::from_f64(f(i, j));
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    out
}

/// The covariance matrix of the columns of `data`: each row is an observation and each
/// column a variable, and the element `(i, j)` is the sample [`covariance`] of columns `i`
/// and `j`, the diagonal being the variances. `None` for fewer than two rows, or no column.
///
/// It is NumPy's `cov(data, rowvar=False)`. Each element is what [`covariance`] returns for
/// the two columns, to the bit; the matrix is symmetric. A column with a NaN or an infinity
/// makes its row and column NaN.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::covariance_matrix;
///
/// let data = Matrix::from_rows(&[[1.0_f64, 2.0], [2.0, 4.0], [3.0, 9.0]]);
/// let c = covariance_matrix(&data).unwrap();
/// assert_eq!(c, Matrix::from_rows(&[[1.0, 3.5], [3.5, 13.0]]));
/// ```
pub fn covariance_matrix<T: Real>(data: &Matrix<T>) -> Option<Matrix<T>> {
    let n = data.rows();
    if n < 2 || data.cols() == 0 {
        return None;
    }
    let columns = columns(data);
    Some(pairwise(columns.len(), |i, j| {
        match (&columns[i], &columns[j]) {
            (Column::Nan, _) | (_, Column::Nan) => f64::NAN,
            (Column::Flat, _) | (_, Column::Flat) => 0.0,
            (Column::About(za, sa), Column::About(zb, sb)) => {
                ldexp(dot(za, zb).div_f64((n - 1) as f64).value(), sa + sb)
            }
        }
    }))
}

/// The correlation matrix of the columns of `data`: each row is an observation and each
/// column a variable, and the element `(i, j)` is Pearson's [`correlation`] of columns `i`
/// and `j`. `None` for fewer than two rows, or no column.
///
/// It is NumPy's `corrcoef(data, rowvar=False)`. Each element is what [`correlation`]
/// returns for the two columns, to the bit, and the diagonal is 1; the matrix is symmetric. A
/// column whose data are all equal, or with a NaN or an infinity, makes its row and column
/// NaN, the diagonal included.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
/// use a::math::stats::correlation_matrix;
///
/// let data = Matrix::from_rows(&[[1.0_f64, 6.0], [2.0, 4.0], [3.0, 2.0]]);
/// let r = correlation_matrix(&data).unwrap();
/// assert_eq!(r, Matrix::from_rows(&[[1.0, -1.0], [-1.0, 1.0]]));
/// ```
pub fn correlation_matrix<T: Real>(data: &Matrix<T>) -> Option<Matrix<T>> {
    if data.rows() < 2 || data.cols() == 0 {
        return None;
    }
    let columns = columns(data);
    let squares: Vec<Dd> = columns
        .iter()
        .map(|c| match c {
            Column::About(z, _) => dot(z, z),
            _ => Dd::ZERO,
        })
        .collect();
    Some(pairwise(columns.len(), |i, j| {
        match (&columns[i], &columns[j]) {
            (Column::About(za, _), Column::About(zb, _)) => dot(za, zb)
                .div(squares[i].mul(squares[j]).sqrt())
                .value()
                .clamp(-1.0, 1.0),
            _ => f64::NAN,
        }
    }))
}
