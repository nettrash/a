//! Histograms and the rules for the width of their bins.

use super::eft::Dd;
use super::moments::{scan, values, variance_of};
use super::order::{QuantileMethod, quantiles};
use crate::math::special::Real;
use crate::math::special::dd::Dd as KernelDd;
use crate::math::special::gamma::kernels::{exp_of_dd, ln_dd};

/// `ln x` of a finite `x > 0`, in double-double.
fn ln(x: f64) -> Dd {
    let l = ln_dd(x);
    Dd { hi: l.hi, lo: l.lo }
}

/// `x^y` of a finite `x > 0`, by this crate's kernels: the same float on every platform.
fn pow(x: f64, y: f64) -> f64 {
    let l = ln(x).mul_f64(y);
    exp_of_dd(KernelDd { hi: l.hi, lo: l.lo })
}

/// A rule for the width of the bins of a histogram, from the data alone.
///
/// Each is NumPy's estimator of the same name (`histogram_bin_edges(x, bins="…")`), computed
/// by the same formula: the number of bins is `⌈(max − min)/width⌉`, and 1 if the width is 0.
/// The logarithms and powers are this crate's own, so that the number of bins is the same on
/// every platform.
///
/// # Examples
///
/// ```
/// use a::math::stats::BinRule;
///
/// let x: Vec<f64> = (0..100).map(f64::from).collect();
/// // ⌈log₂ 100 + 1⌉ = 8 bins, √100 = 10 bins.
/// assert_eq!(BinRule::Sturges.bins(&x), Some(8));
/// assert_eq!(BinRule::Sqrt.bins(&x), Some(10));
/// assert_eq!(BinRule::Sqrt.width(&x), Some(9.9));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinRule {
    /// `(max − min)/√n`: the square-root rule of spreadsheets.
    Sqrt,
    /// Sturges' rule (1926), `(max − min)/(log₂ n + 1)`: right for normal data, too few bins
    /// for large or skewed samples.
    Sturges,
    /// The Rice rule, `(max − min)/(2·n^(1/3))`.
    Rice,
    /// Scott's rule (1979), `(24√π/n)^(1/3)·σ` with the population standard deviation `σ`:
    /// the width that minimises the integrated mean squared error for normal data.
    Scott,
    /// Freedman and Diaconis' rule (1981), `2·IQR·n^(−1/3)`: Scott's with the interquartile
    /// range for the standard deviation, which outliers do not move.
    FreedmanDiaconis,
}

/// The least and the greatest of the data and the width of the rule's bins, in `f64`; `None`
/// for no data and for data that are not all finite.
fn rule_width<T: Real>(rule: BinRule, data: &[T]) -> Option<(f64, f64, f64)> {
    let s = scan(values(data));
    if s.n == 0 || !s.finite() {
        return None;
    }
    let n = s.n as f64;
    let ptp = s.max - s.min;
    let width = match rule {
        BinRule::Sqrt => ptp / n.sqrt(),
        BinRule::Sturges => ptp / (ln(n).div(ln(2.0)).value() + 1.0),
        BinRule::Rice => ptp / (2.0 * pow(n, 1.0 / 3.0)),
        BinRule::Scott => {
            let sigma = variance_of(values(data), 0, true)?;
            pow(24.0 * core::f64::consts::PI.sqrt() / n, 1.0 / 3.0) * sigma
        }
        BinRule::FreedmanDiaconis => {
            let x: Vec<f64> = values(data).collect();
            let q = quantiles(&x, &[0.75, 0.25], QuantileMethod::Linear)?;
            2.0 * (q[0] - q[1]) * pow(n, -1.0 / 3.0)
        }
    };
    Some((s.min, s.max, width))
}

impl BinRule {
    /// The width of the bins the rule gives the data; `None` for an empty slice and for data
    /// that are not all finite.
    ///
    /// It is the rule's estimate; the bins of a histogram by the rule are a whole number of
    /// equal bins over the range of the data, and so no wider than this. 0 for data that are
    /// all equal, and where the interquartile range of [`BinRule::FreedmanDiaconis`] is 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::BinRule;
    ///
    /// let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
    /// // 2·IQR/∛8, with the quartiles 1.75 and 5.25.
    /// assert_eq!(BinRule::FreedmanDiaconis.width(&x), Some(3.5));
    /// assert_eq!(BinRule::Sqrt.width::<f64>(&[]), None);
    /// ```
    pub fn width<T: Real>(self, data: &[T]) -> Option<T> {
        rule_width(self, data).map(|w| T::from_f64(w.2))
    }

    /// The number of bins the rule gives the data: `⌈(max − min)/width⌉`, and 1 where the
    /// width is 0. `None` where [`width`](BinRule::width) is.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::BinRule;
    ///
    /// let x: Vec<f64> = (0..1000).map(f64::from).collect();
    /// assert_eq!(BinRule::Rice.bins(&x), Some(20));
    /// assert_eq!(BinRule::Scott.bins(&[5.0_f64, 5.0, 5.0]), Some(1));
    /// ```
    pub fn bins<T: Real>(self, data: &[T]) -> Option<usize> {
        let (min, max, width) = rule_width(self, data)?;
        if width == 0.0 {
            return Some(1);
        }
        let bins = ((max - min) / width).ceil();
        // A width that is nothing beside the range has no histogram.
        (1.0..9.0e15).contains(&bins).then_some(bins as usize)
    }
}

/// A histogram: bins, given by their edges in ascending order, and how many data are in each.
///
/// A bin holds the data from its left edge up to, but not including, its right edge; the
/// last bin holds its right edge as well, so that the greatest datum is counted. These are
/// the conventions of NumPy's `histogram`, and with a number of bins or a rule the edges are
/// NumPy's: the range of the data divided as `linspace` divides it, a range of zero width
/// widened by a half on either side. The edges of an `f32` histogram are those computed in
/// `f64` from the same values and rounded (NumPy computes them in `f32`).
///
/// Data outside the edges are not in any bin; they are counted apart, as
/// [`below`](Histogram::below) and [`above`](Histogram::above). A NaN cannot be put in a bin:
/// a histogram of data with a NaN is `None`.
///
/// # Examples
///
/// ```
/// use a::math::stats::{BinRule, Histogram};
///
/// let x = [1.0_f64, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0];
/// let h = Histogram::new(&x, 4).unwrap();
/// assert_eq!(h.edges(), [1.0, 2.0, 3.0, 4.0, 5.0]);
/// // The last bin holds 4 and 5.
/// assert_eq!(h.counts(), [1, 2, 3, 2]);
///
/// let h = Histogram::with_edges(&x, &[0.0, 2.5, 4.5]).unwrap();
/// assert_eq!((h.counts(), h.below(), h.above()), (&[3, 4][..], 0, 1));
///
/// let h = Histogram::with_rule(&x, BinRule::Sturges).unwrap();
/// assert_eq!(h.bins(), 4);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram<T> {
    edges: Vec<T>,
    counts: Vec<u64>,
    below: u64,
    above: u64,
}

/// `bins + 1` edges from `first` to `last`, as NumPy's `linspace` computes them; `None` if
/// they are not finite and strictly ascending as `T`s, or do not fit in memory.
fn linspace<T: Real>(first: f64, last: f64, bins: usize) -> Option<Vec<T>> {
    let mut edges: Vec<T> = Vec::new();
    edges.try_reserve_exact(bins.checked_add(1)?).ok()?;
    let div = bins as f64;
    let delta = last - first;
    let step = delta / div;
    for i in 0..bins {
        let i = i as f64;
        let y = if step == 0.0 {
            // A subnormal step.
            i / div * delta
        } else {
            i * step
        };
        edges.push(T::from_f64(y + first));
    }
    edges.push(T::from_f64(last));
    let ascending = edges.windows(2).all(|w| w[0] < w[1]);
    (ascending && edges[0].is_finite() && edges[bins].is_finite()).then_some(edges)
}

impl<T: Real> Histogram<T> {
    /// Counts the data, which have no NaN, in the bins of `edges`.
    fn count(data: &[T], edges: Vec<T>) -> Option<Self> {
        let bins = edges.len() - 1;
        let mut counts: Vec<u64> = Vec::new();
        counts.try_reserve_exact(bins).ok()?;
        counts.resize(bins, 0);
        let mut h = Histogram {
            edges,
            counts,
            below: 0,
            above: 0,
        };
        for x in data {
            match h.locate(*x) {
                Ok(bin) => h.counts[bin] += 1,
                Err(false) => h.below += 1,
                Err(true) => h.above += 1,
            }
        }
        Some(h)
    }

    /// The bin of `x`, which is not NaN; or whether it is above the last edge, below the
    /// first otherwise.
    fn locate(&self, x: T) -> Result<usize, bool> {
        // How many edges are not above `x`.
        let at = self.edges.partition_point(|e| *e <= x);
        if at == 0 {
            Err(false)
        } else if at < self.edges.len() {
            Ok(at - 1)
        } else if x == self.edges[at - 1] {
            // The last bin is closed on the right.
            Ok(at - 2)
        } else {
            Err(true)
        }
    }

    /// The histogram of `bins` equal bins from the least to the greatest of the data.
    ///
    /// `None` for an empty slice, for no bins, for data that are not all finite, and if
    /// there are more bins than floats between the two ends. If the data are all equal, the
    /// bins are over that value less a half to it plus a half.
    ///
    /// NumPy's `histogram(x, bins)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::new(&[0.0_f64, 0.5, 1.0, 2.0, 4.0], 2).unwrap();
    /// assert_eq!(h.edges(), [0.0, 2.0, 4.0]);
    /// assert_eq!(h.counts(), [3, 2]);
    /// assert!(Histogram::new(&[0.0_f64, 1.0], 0).is_none());
    /// assert!(Histogram::new(&[0.0_f64, f64::NAN], 2).is_none());
    /// ```
    pub fn new(data: &[T], bins: usize) -> Option<Self> {
        let s = scan(values(data));
        if s.n == 0 || !s.finite() {
            return None;
        }
        Self::uniform(data, bins, s.min, s.max)
    }

    /// The histogram of `bins` equal bins from `low` to `high`; the data outside are counted
    /// as [`below`](Histogram::below) and [`above`](Histogram::above).
    ///
    /// `None` for no bins, for data with a NaN, for ends that are not finite or not in order,
    /// and if there are more bins than floats between the two ends. The data may be empty.
    /// Equal ends are widened by a half on either side.
    ///
    /// NumPy's `histogram(x, bins, range=(low, high))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::in_range(&[-1.0_f64, 0.5, 1.5, 1.75, 9.0], 2, 0.0, 2.0).unwrap();
    /// assert_eq!(h.edges(), [0.0, 1.0, 2.0]);
    /// assert_eq!((h.counts(), h.below(), h.above()), (&[1, 2][..], 1, 1));
    /// ```
    pub fn in_range(data: &[T], bins: usize, low: T, high: T) -> Option<Self> {
        if data.iter().any(|x| x.is_nan()) || !(low.is_finite() && high.is_finite() && low <= high)
        {
            return None;
        }
        Self::uniform(data, bins, low.to_f64(), high.to_f64())
    }

    /// `bins` equal bins from `first` to `last`, both finite.
    fn uniform(data: &[T], bins: usize, mut first: f64, mut last: f64) -> Option<Self> {
        if bins == 0 {
            return None;
        }
        if first == last {
            first -= 0.5;
            last += 0.5;
        }
        Self::count(data, linspace(first, last, bins)?)
    }

    /// The histogram of the bins between the given edges, which need not be equal.
    ///
    /// `None` for fewer than two edges, for edges that are not in ascending order (equal
    /// edges are allowed, and make an empty bin unless it is the last) or have a NaN, and for
    /// data with a NaN. The data may be empty.
    ///
    /// NumPy's `histogram(x, bins=edges)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::with_edges(&[1.0_f64, 2.0, 5.0, 10.0, 50.0], &[1.0, 10.0, 100.0]).unwrap();
    /// assert_eq!(h.counts(), [3, 2]);
    /// assert!(Histogram::with_edges(&[1.0_f64], &[2.0, 1.0]).is_none());
    /// ```
    pub fn with_edges(data: &[T], edges: &[T]) -> Option<Self> {
        if edges.len() < 2
            || edges.iter().any(|e| e.is_nan())
            || edges.windows(2).any(|w| w[0] > w[1])
            || data.iter().any(|x| x.is_nan())
        {
            return None;
        }
        let mut own: Vec<T> = Vec::new();
        own.try_reserve_exact(edges.len()).ok()?;
        own.extend_from_slice(edges);
        Self::count(data, own)
    }

    /// The histogram of equal bins over the range of the data, as many as `rule` says.
    ///
    /// `None` for an empty slice, for data that are not all finite, and if the rule asks for
    /// more bins than there are floats between the two ends or than fit in memory (a width
    /// that is nothing beside the range: [`BinRule::FreedmanDiaconis`] on data with a far
    /// outlier).
    ///
    /// NumPy's `histogram(x, bins="sqrt")` and the like: the same number of bins, unless the
    /// range is a whole number of widths to the last bit, where the rounding of NumPy's own
    /// `log2`, `pow` and standard deviation decides; and then the same edges, to the bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{BinRule, Histogram};
    ///
    /// let x: Vec<f64> = (0..16).map(f64::from).collect();
    /// let h = Histogram::with_rule(&x, BinRule::Sqrt).unwrap();
    /// assert_eq!(h.counts(), [4, 4, 4, 4]);
    /// ```
    pub fn with_rule(data: &[T], rule: BinRule) -> Option<Self> {
        let bins = rule.bins(data)?;
        Self::new(data, bins)
    }

    /// The edges of the bins, in ascending order: one more than there are bins.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::new(&[0.0_f64, 3.0], 3).unwrap();
    /// assert_eq!(h.edges(), [0.0, 1.0, 2.0, 3.0]);
    /// ```
    #[inline]
    pub fn edges(&self) -> &[T] {
        &self.edges
    }

    /// How many data are in each bin.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::new(&[0.0_f64, 0.1, 3.0], 3).unwrap();
    /// assert_eq!(h.counts(), [2, 0, 1]);
    /// ```
    #[inline]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// The number of bins.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// assert_eq!(Histogram::new(&[0.0_f64, 3.0], 5).unwrap().bins(), 5);
    /// ```
    #[inline]
    pub fn bins(&self) -> usize {
        self.counts.len()
    }

    /// How many data are in the bins.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::in_range(&[0.5_f64, 1.5, 7.0], 2, 0.0, 2.0).unwrap();
    /// assert_eq!(h.total(), 2);
    /// ```
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// How many data are below the first edge, in no bin.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::in_range(&[-3.0_f64, 0.5, 1.5, 7.0], 2, 0.0, 2.0).unwrap();
    /// assert_eq!((h.below(), h.above()), (1, 1));
    /// ```
    #[inline]
    pub fn below(&self) -> u64 {
        self.below
    }

    /// How many data are above the last edge, in no bin.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::with_edges(&[0.5_f64, 2.0, 2.5], &[0.0, 1.0, 2.0]).unwrap();
    /// assert_eq!(h.above(), 1);
    /// ```
    #[inline]
    pub fn above(&self) -> u64 {
        self.above
    }

    /// The bin that `x` is in, counting from 0; `None` if it is outside the edges or NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::in_range(&[] as &[f64], 4, 0.0, 4.0).unwrap();
    /// assert_eq!(h.bin(0.0), Some(0));
    /// assert_eq!(h.bin(2.5), Some(2));
    /// // The last bin holds its right edge.
    /// assert_eq!(h.bin(4.0), Some(3));
    /// assert_eq!(h.bin(4.5), None);
    /// ```
    pub fn bin(&self, x: T) -> Option<usize> {
        if x.is_nan() {
            return None;
        }
        self.locate(x).ok()
    }

    /// The density of each bin: its share of the data in the bins, divided by its width, so
    /// that the densities times the widths add up to 1.
    ///
    /// NumPy's `histogram(…, density=True)`. NaN for every bin if no datum is in a bin; a bin
    /// of no width has no finite density.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Histogram;
    ///
    /// let h = Histogram::with_edges(&[0.5_f64, 1.5, 2.5, 3.5], &[0.0, 1.0, 4.0]).unwrap();
    /// assert_eq!(h.density(), [0.25, 0.25]);
    /// ```
    pub fn density(&self) -> Vec<T> {
        let total = self.total() as f64;
        self.counts
            .iter()
            .zip(self.edges.windows(2))
            .map(|(c, e)| {
                let width = e[1].to_f64() - e[0].to_f64();
                T::from_f64(*c as f64 / width / total)
            })
            .collect()
    }
}
