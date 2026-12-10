//! Order statistics: extremes, the median, quantiles by Hyndman and Fan's nine definitions, and
//! what is built on them. They are found by selection ([`select_nth`]), not by a full sort.

use core::cmp::Ordering;

use super::moments::{Mean, mean_of, scan};
use crate::math::special::Real;
use crate::sort::{quick, select_nth};

/// A float in a total order: by value, `−0` equal to `0`, every NaN equal to every other and
/// above all else.
#[derive(Clone, Copy, Debug)]
pub(super) struct Total<T>(pub T);

impl<T: Real> PartialEq for Total<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T: Real> Eq for Total<T> {}
impl<T: Real> PartialOrd for Total<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Real> Ord for Total<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match self.0.partial_cmp(&other.0) {
            Some(order) => order,
            None => self.0.is_nan().cmp(&other.0.is_nan()),
        }
    }
}

/// A copy of the data to reorder; `Err` if one of them is NaN.
pub(super) fn ordered<T: Real>(data: &[T]) -> Result<Vec<Total<T>>, ()> {
    if data.iter().any(|x| x.is_nan()) {
        return Err(());
    }
    Ok(data.iter().map(|x| Total(*x)).collect())
}

/// The data sorted; `Err` if one of them is NaN.
pub(super) fn sorted<T: Real>(data: &[T]) -> Result<Vec<Total<T>>, ()> {
    let mut v = ordered(data)?;
    quick(&mut v);
    Ok(v)
}

/// Puts the order statistics of the ranks `ks`, ascending and distinct, in their places in
/// `v`, whose first element has the rank `offset`.
pub(super) fn multiselect<T: Real>(v: &mut [Total<T>], offset: usize, ks: &[usize]) {
    if ks.is_empty() {
        return;
    }
    let m = ks.len() / 2;
    let k = ks[m] - offset;
    let (before, _, after) = select_nth(v, k);
    multiselect(before, offset, &ks[..m]);
    multiselect(after, offset + k + 1, &ks[m + 1..]);
}

/// The least of the data; `None` for an empty slice, NaN if one of them is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::min;
///
/// assert_eq!(min(&[3.0_f64, -1.5, 2.0]), Some(-1.5));
/// assert_eq!(min::<f64>(&[]), None);
/// assert!(min(&[3.0_f64, f64::NAN]).unwrap().is_nan());
/// ```
pub fn min<T: Real>(data: &[T]) -> Option<T> {
    extremes(data).map(|e| e.0)
}

/// The greatest of the data; `None` for an empty slice, NaN if one of them is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::max;
///
/// assert_eq!(max(&[3.0_f32, -1.5, 2.0]), Some(3.0));
/// assert_eq!(max::<f32>(&[]), None);
/// ```
pub fn max<T: Real>(data: &[T]) -> Option<T> {
    extremes(data).map(|e| e.1)
}

/// The range `max − min` of the data; `None` for an empty slice, NaN if one of them is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::range;
///
/// assert_eq!(range(&[3.0_f64, -1.5, 2.0]), Some(4.5));
/// assert_eq!(range(&[7.0_f64]), Some(0.0));
/// ```
pub fn range<T: Real>(data: &[T]) -> Option<T> {
    extremes(data).map(|(low, high)| high - low)
}

/// The least and the greatest, both NaN if a datum is.
fn extremes<T: Real>(data: &[T]) -> Option<(T, T)> {
    let (first, rest) = data.split_first()?;
    let (mut low, mut high) = (*first, *first);
    let mut nan = first.is_nan();
    for x in rest {
        nan |= x.is_nan();
        if *x < low {
            low = *x;
        }
        if *x > high {
            high = *x;
        }
    }
    Some(if nan { (T::NAN, T::NAN) } else { (low, high) })
}

/// The mean of two order statistics, `a ≤ b`: `(a + b)/2`, without the overflow of the sum.
#[inline]
fn midpoint<T: Real>(a: T, b: T) -> T {
    let sum = a + b;
    if sum.is_finite() {
        sum * T::HALF
    } else {
        a * T::HALF + b * T::HALF
    }
}

/// The median of data with no NaN, which are reordered; they are not empty.
pub(super) fn median_of<T: Real>(v: &mut [Total<T>]) -> T {
    let n = v.len();
    let (before, upper, _) = select_nth(v, n / 2);
    let upper = upper.0;
    if n % 2 == 1 {
        return upper;
    }
    // The greatest of the lower half.
    let lower = before
        .iter()
        .fold(before[0].0, |m, x| if x.0 > m { x.0 } else { m });
    midpoint(lower, upper)
}

/// The median: the middle of the sorted data, the mean of the two middle ones of an even
/// number; `None` for an empty slice.
///
/// Found by selection in `O(n)`, on a copy of the data. It is NumPy's `median`, to the bit,
/// except that the mean of two middle values whose sum overflows is still finite here.
///
/// NaN if one of the data is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::median;
///
/// assert_eq!(median(&[5.0_f64, 1.0, 3.0]), Some(3.0));
/// assert_eq!(median(&[5.0_f64, 1.0, 3.0, 4.0]), Some(3.5));
/// assert_eq!(median::<f64>(&[]), None);
/// ```
pub fn median<T: Real>(data: &[T]) -> Option<T> {
    if data.is_empty() {
        return None;
    }
    Some(match ordered(data) {
        Ok(mut v) => median_of(&mut v),
        Err(()) => T::NAN,
    })
}

/// The median absolute deviation: the median of `|xᵢ − m|` about the median `m`; `None` for an
/// empty slice.
///
/// It is not scaled (SciPy's `median_abs_deviation` with its default `scale=1.0`); multiply
/// it by 1.482602218505602 for a consistent estimate of a normal distribution's standard
/// deviation. Two selections, `O(n)`.
///
/// NaN if one of the data is NaN, or if the median is infinite.
///
/// # Examples
///
/// ```
/// use a::math::stats::mad;
///
/// // The median is 2 and the deviations are 1, 1, 0, 0, 2, 4, 7.
/// assert_eq!(mad(&[1.0_f64, 1.0, 2.0, 2.0, 4.0, 6.0, 9.0]), Some(1.0));
/// ```
pub fn mad<T: Real>(data: &[T]) -> Option<T> {
    if data.is_empty() {
        return None;
    }
    let Ok(mut v) = ordered(data) else {
        return Some(T::NAN);
    };
    let m = median_of(&mut v);
    for x in &mut v {
        x.0 = (x.0 - m).abs();
    }
    if v.iter().any(|x| x.0.is_nan()) {
        return Some(T::NAN);
    }
    Some(median_of(&mut v))
}

/// One of the nine definitions of a sample quantile of Hyndman and Fan (1996), which are R's
/// `type`s 1 to 9, under the names of NumPy's `method`.
///
/// With the sorted data `x₁ ≤ … ≤ xₙ`, a quantile of `p` is `x_j + γ·(x_{j+1} − x_j)`, where
/// `j` and `γ` are the whole and the fractional part of a position `h` that depends on `n`
/// and `p`. The first three definitions are discontinuous in `p` and return data (or the
/// mean of two); the others interpolate, with `h = (n + 1 − α − β)·p + α` for the plotting
/// position `(k − α)/(n + 1 − α − β)` of the `k`-th datum.
///
/// # Examples
///
/// ```
/// use a::math::stats::{QuantileMethod, quantile_by};
///
/// let x = [1.0_f64, 2.0, 3.0, 4.0];
/// assert_eq!(quantile_by(&x, 0.5, QuantileMethod::InvertedCdf), Some(2.0));
/// assert_eq!(quantile_by(&x, 0.5, QuantileMethod::Linear), Some(2.5));
/// assert_eq!(quantile_by(&x, 0.3, QuantileMethod::Weibull), Some(1.5));
/// assert_eq!(QuantileMethod::default(), QuantileMethod::Linear);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuantileMethod {
    /// Type 1: the inverse of the empirical distribution function, the least datum `x` with
    /// `F(x) ≥ p`. NumPy's `inverted_cdf`.
    InvertedCdf,
    /// Type 2: as type 1, but the mean of the two data at a step of the distribution
    /// function (where `np` is whole). NumPy's `averaged_inverted_cdf`.
    AveragedInvertedCdf,
    /// Type 3: the datum nearest to position `np`, the even one at a tie. NumPy's
    /// `closest_observation`.
    ClosestObservation,
    /// Type 4: linear interpolation of the empirical distribution function, `α = 0`, `β = 1`.
    /// NumPy's `interpolated_inverted_cdf`.
    InterpolatedInvertedCdf,
    /// Type 5: Hazen's, a piecewise linear function with knots at the middles of the steps,
    /// `α = β = 1/2`. NumPy's `hazen`.
    Hazen,
    /// Type 6: Weibull's, `α = β = 0`, the position `p(n + 1)`: the definition of Minitab and
    /// SPSS. NumPy's `weibull`.
    Weibull,
    /// Type 7, the default: `α = β = 1`, the position `1 + p(n − 1)`: the definition of R, S,
    /// NumPy and spreadsheets. NumPy's `linear`.
    #[default]
    Linear,
    /// Type 8: `α = β = 1/3`, about median-unbiased whatever the distribution; the one Hyndman
    /// and Fan recommend. NumPy's `median_unbiased`.
    MedianUnbiased,
    /// Type 9: `α = β = 3/8`, about unbiased for a normal distribution. NumPy's
    /// `normal_unbiased`.
    NormalUnbiased,
}

/// Where a quantile is among the sorted data: between the order statistics of the ranks `lower`
/// and `upper` (from 0), at the weight `gamma` of the upper one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub lower: usize,
    pub upper: usize,
    pub gamma: f64,
}

impl QuantileMethod {
    /// The place of the quantile of `p`, in `[0, 1]`, among `n ≥ 1` data, by the arithmetic of
    /// NumPy operation for operation.
    pub(super) fn place(self, n: usize, p: f64) -> Place {
        let nf = n as f64;
        // NumPy's `_compute_virtual_index`.
        let between = |alpha: f64, beta: f64| nf * p + (alpha + p * (1.0 - alpha - beta)) - 1.0;
        // NumPy's `_discrete_interpolation_to_boundaries`: the datum after the position, or
        // the one at it where `at` says so.
        let datum = |index: f64, at: bool| {
            let previous = index.floor();
            let rank = if at { previous } else { previous + 1.0 };
            let rank = if rank < 0.0 {
                0
            } else {
                (rank as usize).min(n - 1)
            };
            Place {
                lower: rank,
                upper: rank,
                gamma: 0.0,
            }
        };
        let index = match self {
            QuantileMethod::InvertedCdf => {
                let index = nf * p - 1.0;
                return datum(index, index - index.floor() == 0.0);
            }
            QuantileMethod::ClosestObservation => {
                let index = nf * p - 1.0 - 0.5;
                let previous = index.floor();
                let at = index - previous == 0.0 && previous.rem_euclid(2.0) == 1.0;
                return datum(index, at);
            }
            QuantileMethod::AveragedInvertedCdf => nf * p - 1.0,
            QuantileMethod::InterpolatedInvertedCdf => between(0.0, 1.0),
            QuantileMethod::Hazen => between(0.5, 0.5),
            QuantileMethod::Weibull => between(0.0, 0.0),
            QuantileMethod::Linear => (nf - 1.0) * p,
            QuantileMethod::MedianUnbiased => between(1.0 / 3.0, 1.0 / 3.0),
            QuantileMethod::NormalUnbiased => between(3.0 / 8.0, 3.0 / 8.0),
        };
        // NumPy's `_get_indexes`: a position past either end is that end.
        if index >= nf - 1.0 {
            return Place {
                lower: n - 1,
                upper: n - 1,
                gamma: 0.0,
            };
        }
        if index < 0.0 {
            return Place {
                lower: 0,
                upper: 0,
                gamma: 0.0,
            };
        }
        let previous = index.floor();
        let mut gamma = index - previous;
        if self == QuantileMethod::AveragedInvertedCdf {
            gamma = if gamma == 0.0 { 0.5 } else { 1.0 };
        }
        let lower = previous as usize;
        Place {
            lower,
            upper: lower + 1,
            gamma,
        }
    }
}

/// NumPy's `_lerp` between two order statistics `a ≤ b`, in `f64`: `a + (b − a)·t` below
/// `t = 1/2` and `b − (b − a)·(1 − t)` from there on. Where NumPy's is NaN for want of a
/// finite difference, this is the limit instead.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    if a == b || t == 0.0 {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    let d = b - a;
    if !d.is_finite() {
        return if a.is_infinite() && b.is_infinite() {
            // From −∞ to ∞.
            f64::NAN
        } else if a.is_infinite() {
            a
        } else if b.is_infinite() {
            b
        } else {
            // The difference of two finite data overflowed.
            a * (1.0 - t) + b * t
        };
    }
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// The quantile at `place` of data in which the order statistics of its two ranks are in
/// their places.
pub(super) fn at<T: Real>(v: &[Total<T>], place: Place) -> T {
    let a = v[place.lower].0;
    if place.upper == place.lower {
        return a;
    }
    T::from_f64(lerp(a.to_f64(), v[place.upper].0.to_f64(), place.gamma))
}

/// Whether `p` is a probability; a NaN is not.
#[inline]
pub(super) fn is_probability(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// The quantile of `p` by the default definition, [`QuantileMethod::Linear`] (type 7); `None`
/// for an empty slice and for a `p` that is NaN or outside `[0, 1]`.
///
/// See [`quantile_by`].
///
/// # Examples
///
/// ```
/// use a::math::stats::quantile;
///
/// let x = [7.0_f64, 1.0, 3.0, 5.0];
/// assert_eq!(quantile(&x, 0.5), Some(4.0));
/// assert_eq!(quantile(&x, 0.25), Some(2.5));
/// assert_eq!(quantile(&x, 0.0), Some(1.0));
/// assert_eq!(quantile(&x, 1.5), None);
/// ```
pub fn quantile<T: Real>(data: &[T], p: T) -> Option<T> {
    quantile_by(data, p, QuantileMethod::Linear)
}

/// The quantile of `p` by one of Hyndman and Fan's nine definitions; `None` for an empty
/// slice and for a `p` that is NaN or outside `[0, 1]`.
///
/// The one or two order statistics it needs are found by selection in `O(n)`, on a copy of
/// the data. The position and the interpolation are computed by NumPy's own operations in
/// NumPy's order, so that an `f64` result is NumPy's `quantile(x, p, method=…)` to the bit
/// (but for the sign of a zero), with one difference: where one of the two data is infinite,
/// or their difference overflows, NumPy's interpolation is NaN and this one is its limit. An
/// `f32` result is the `f64` computation on the same values, rounded once (NumPy computes it
/// in `f32`).
///
/// NaN if one of the data is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::{QuantileMethod, quantile_by};
///
/// let x = [1.0_f64, 2.0, 3.0, 4.0, 10.0];
/// assert_eq!(quantile_by(&x, 0.875, QuantileMethod::Linear), Some(7.0));
/// assert_eq!(quantile_by(&x, 0.875, QuantileMethod::InvertedCdf), Some(10.0));
/// assert_eq!(quantile_by(&x, 0.4, QuantileMethod::AveragedInvertedCdf), Some(2.5));
/// assert_eq!(quantile_by(&x, 0.5, QuantileMethod::MedianUnbiased), Some(3.0));
/// assert_eq!(quantile_by(&[] as &[f64], 0.5, QuantileMethod::Linear), None);
/// ```
pub fn quantile_by<T: Real>(data: &[T], p: T, method: QuantileMethod) -> Option<T> {
    quantile_at(data, p.to_f64(), method)
}

/// [`quantile_by`] of a `p` in `f64`.
fn quantile_at<T: Real>(data: &[T], p: f64, method: QuantileMethod) -> Option<T> {
    if data.is_empty() || !is_probability(p) {
        return None;
    }
    let Ok(mut v) = ordered(data) else {
        return Some(T::NAN);
    };
    let place = method.place(v.len(), p);
    if place.upper == place.lower {
        multiselect(&mut v, 0, &[place.lower]);
    } else {
        multiselect(&mut v, 0, &[place.lower, place.upper]);
    }
    Some(at(&v, place))
}

/// The quantiles of several `ps` at once, by one definition; `None` for an empty slice and if
/// one of the `ps` is NaN or outside `[0, 1]`.
///
/// Each is what [`quantile_by`] returns. The data are copied once and the order statistics
/// needed are found by repeated selection, each within the part that the ones before left it:
/// `O(n log k)` for `k` quantiles.
///
/// # Examples
///
/// ```
/// use a::math::stats::{QuantileMethod, quantiles};
///
/// let x = [9.0_f64, 1.0, 5.0, 3.0, 7.0];
/// let q = quantiles(&x, &[0.25, 0.5, 0.75], QuantileMethod::Linear);
/// assert_eq!(q, Some(vec![3.0, 5.0, 7.0]));
/// ```
pub fn quantiles<T: Real>(data: &[T], ps: &[T], method: QuantileMethod) -> Option<Vec<T>> {
    if data.is_empty() || !ps.iter().all(|p| is_probability(p.to_f64())) {
        return None;
    }
    let Ok(mut v) = ordered(data) else {
        return Some(vec![T::NAN; ps.len()]);
    };
    let places: Vec<Place> = ps
        .iter()
        .map(|p| method.place(v.len(), p.to_f64()))
        .collect();
    let mut ranks: Vec<usize> = places.iter().flat_map(|p| [p.lower, p.upper]).collect();
    ranks.sort_unstable();
    ranks.dedup();
    multiselect(&mut v, 0, &ranks);
    Some(places.into_iter().map(|place| at(&v, place)).collect())
}

/// The percentile of `q`, in `[0, 100]`: the [`quantile`] of `q/100`, by the default definition.
/// `None` for an empty slice and for a `q` that is NaN or outside `[0, 100]`.
///
/// NumPy's `percentile(x, q)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::percentile;
///
/// let x = [7.0_f64, 1.0, 3.0, 5.0];
/// assert_eq!(percentile(&x, 50.0), Some(4.0));
/// assert_eq!(percentile(&x, 100.0), Some(7.0));
/// assert_eq!(percentile(&x, 101.0), None);
/// ```
pub fn percentile<T: Real>(data: &[T], q: T) -> Option<T> {
    quantile_at(data, q.to_f64() / 100.0, QuantileMethod::Linear)
}

/// The interquartile range: the quantile of 3/4 less the quantile of 1/4, by the default
/// definition; `None` for an empty slice.
///
/// The difference of NumPy's `percentile(x, [75, 25])`, to the bit; SciPy's `iqr` interpolates
/// in another order and may differ from it in the last place. NaN if one of the data is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::iqr;
///
/// assert_eq!(iqr(&[1.0_f64, 2.0, 3.0, 4.0, 5.0]), Some(2.0));
/// ```
pub fn iqr<T: Real>(data: &[T]) -> Option<T> {
    let q = quantiles(
        data,
        &[T::from_f64(0.25), T::from_f64(0.75)],
        QuantileMethod::Linear,
    )?;
    Some(q[1] - q[0])
}

/// The mode, the value seen most often, with how many times it is seen; `None` for an empty
/// slice.
///
/// Of several values seen equally often it is the least, as SciPy's `mode` has it. It is meant
/// for discrete data: floats are the same value only if they are equal. The data are sorted,
/// `O(n log n)`.
///
/// If one of the data is NaN, the mode is NaN, seen 0 times.
///
/// # Examples
///
/// ```
/// use a::math::stats::mode;
///
/// assert_eq!(mode(&[3.0_f64, 1.0, 3.0, 2.0, 1.0, 3.0]), Some((3.0, 3)));
/// // A tie: the least.
/// assert_eq!(mode(&[2.0_f64, 1.0, 2.0, 1.0]), Some((1.0, 2)));
/// assert_eq!(mode::<f64>(&[]), None);
/// ```
pub fn mode<T: Real>(data: &[T]) -> Option<(T, usize)> {
    if data.is_empty() {
        return None;
    }
    let Ok(v) = sorted(data) else {
        return Some((T::NAN, 0));
    };
    let (mut best, mut most) = (v[0].0, 0);
    let mut start = 0;
    for i in 1..=v.len() {
        if i == v.len() || v[i] != v[start] {
            if i - start > most {
                (best, most) = (v[start].0, i - start);
            }
            start = i;
        }
    }
    Some((best, most))
}

/// How many data to cut at each end for a proportion: `⌊proportion·n⌋`, for a proportion in
/// `[0, 1/2)`.
fn cut<T: Real>(n: usize, proportion: T) -> Option<usize> {
    let p = proportion.to_f64();
    if !(0.0..0.5).contains(&p) {
        return None;
    }
    // Below n/2, so that at least one datum is left.
    Some(((p * n as f64) as usize).min((n - 1) / 2))
}

/// The data with the order statistics of the ranks `k` and `n − 1 − k` in their places, the
/// `k` least before them and the `k` greatest after.
fn cut_ends<T: Real>(data: &[T], k: usize) -> Result<Vec<Total<T>>, ()> {
    let mut v = ordered(data)?;
    let n = v.len();
    if k > 0 {
        if k == n - 1 - k {
            multiselect(&mut v, 0, &[k]);
        } else {
            multiselect(&mut v, 0, &[k, n - 1 - k]);
        }
    }
    Ok(v)
}

/// The mean of the `f64` values `data`, rounded once.
fn mean_f64<T: Real>(data: impl Iterator<Item = f64> + Clone) -> T {
    let s = scan(data.clone());
    T::from_f64(match mean_of(data, &s) {
        Mean::Finite(m) => m.value(),
        Mean::Special(v) => v,
    })
}

/// The trimmed mean: the mean of the data left when the `⌊proportion·n⌋` least and as many of
/// the greatest are cut. `None` for an empty slice and for a proportion that is NaN or not in
/// `[0, 1/2)`.
///
/// SciPy's `trim_mean(x, proportion)`. The two cuts are found by selection, `O(n)`, and the
/// mean is summed as [`mean`](super::mean) is.
///
/// NaN if one of the data is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::trimmed_mean;
///
/// let x = [100.0_f64, 2.0, 3.0, 4.0, -50.0];
/// assert_eq!(trimmed_mean(&x, 0.2), Some(3.0));
/// assert_eq!(trimmed_mean(&x, 0.0), Some(11.8));
/// assert_eq!(trimmed_mean(&x, 0.5), None);
/// ```
pub fn trimmed_mean<T: Real>(data: &[T], proportion: T) -> Option<T> {
    if data.is_empty() {
        return None;
    }
    let k = cut(data.len(), proportion)?;
    let Ok(v) = cut_ends(data, k) else {
        return Some(T::NAN);
    };
    let kept = &v[k..v.len() - k];
    Some(mean_f64(kept.iter().map(|x| x.0.to_f64())))
}

/// The winsorised mean: the mean of the data when the `⌊proportion·n⌋` least are replaced by
/// the least of the others, and as many of the greatest by the greatest of the others. `None`
/// for an empty slice and for a proportion that is NaN or not in `[0, 1/2)`.
///
/// The mean of SciPy's `mstats.winsorize(x, limits=(proportion, proportion))`. The two cuts
/// are found by selection, `O(n)`.
///
/// NaN if one of the data is NaN.
///
/// # Examples
///
/// ```
/// use a::math::stats::winsorised_mean;
///
/// // −50 becomes 2 and 100 becomes 4.
/// let x = [100.0_f64, 2.0, 3.0, 4.0, -50.0];
/// assert_eq!(winsorised_mean(&x, 0.2), Some(3.0));
/// assert_eq!(winsorised_mean(&x, 0.0), Some(11.8));
/// ```
pub fn winsorised_mean<T: Real>(data: &[T], proportion: T) -> Option<T> {
    if data.is_empty() {
        return None;
    }
    let k = cut(data.len(), proportion)?;
    let Ok(v) = cut_ends(data, k) else {
        return Some(T::NAN);
    };
    let n = v.len();
    let (low, high) = (v[k].0, v[n - 1 - k].0);
    Some(mean_f64(v.iter().enumerate().map(|(i, x)| {
        if i < k {
            low.to_f64()
        } else if i >= n - k {
            high.to_f64()
        } else {
            x.0.to_f64()
        }
    })))
}
