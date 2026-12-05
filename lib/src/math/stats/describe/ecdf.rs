//! The empirical distribution function.

use super::order::{QuantileMethod, Total, at, is_probability, sorted};
use crate::math::special::Real;

/// The empirical distribution function of a sample: `F(x)` is the share of the data that are
/// at most `x`, a step function that rises by `1/n` at each datum.
///
/// The data are sorted once, when it is made; each evaluation is then a binary search,
/// `O(log n)`.
///
/// # Examples
///
/// ```
/// use a::math::stats::Ecdf;
///
/// let f = Ecdf::new(&[3.0_f64, 1.0, 2.0, 2.0]).unwrap();
/// assert_eq!(f.len(), 4);
/// assert_eq!(f.cdf(0.5), 0.0);
/// assert_eq!(f.cdf(2.0), 0.75);
/// assert_eq!(f.cdf(2.5), 0.75);
/// assert_eq!(f.cdf(3.0), 1.0);
/// assert_eq!(f.sf(2.0), 0.25);
/// // The inverse: the least datum with F(x) ≥ p.
/// assert_eq!(f.quantile(0.75), Some(2.0));
/// assert_eq!(f.quantile(0.8), Some(3.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Ecdf<T> {
    /// The data in ascending order; not empty, no NaN.
    sorted: Vec<T>,
}

impl<T: Real> Ecdf<T> {
    /// The empirical distribution function of the data; `None` for an empty slice and for
    /// data with a NaN, which has no place in the order.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// assert!(Ecdf::new(&[1.0_f64, 2.0]).is_some());
    /// assert!(Ecdf::<f64>::new(&[]).is_none());
    /// assert!(Ecdf::new(&[1.0_f64, f64::NAN]).is_none());
    /// ```
    pub fn new(data: &[T]) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        let v = sorted(data).ok()?;
        Some(Ecdf {
            sorted: v.into_iter().map(|x| x.0).collect(),
        })
    }

    /// The number of data.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// assert_eq!(Ecdf::new(&[1.0_f64, 2.0, 2.0]).unwrap().len(), 3);
    /// ```
    #[inline]
    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    /// Whether there are no data: never, since one cannot be made of none.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// assert!(!Ecdf::new(&[1.0_f64]).unwrap().is_empty());
    /// ```
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    /// The data in ascending order.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// let f = Ecdf::new(&[3.0_f64, 1.0, 2.0]).unwrap();
    /// assert_eq!(f.values(), [1.0, 2.0, 3.0]);
    /// ```
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.sorted
    }

    /// `F(x)`: the share of the data that are at most `x`. NaN for a NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// let f = Ecdf::new(&[1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(f.cdf(2.0), 0.5);
    /// assert_eq!(f.cdf(f64::NEG_INFINITY), 0.0);
    /// assert_eq!(f.cdf(f64::INFINITY), 1.0);
    /// ```
    pub fn cdf(&self, x: T) -> T {
        if x.is_nan() {
            return T::NAN;
        }
        let at_most = self.sorted.partition_point(|v| *v <= x);
        T::from_f64(at_most as f64 / self.sorted.len() as f64)
    }

    /// The survival function `1 − F(x)`: the share of the data that are greater than `x`,
    /// counted as such. NaN for a NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// let f = Ecdf::new(&[1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(f.sf(3.0), 0.25);
    /// ```
    pub fn sf(&self, x: T) -> T {
        if x.is_nan() {
            return T::NAN;
        }
        let at_most = self.sorted.partition_point(|v| *v <= x);
        T::from_f64((self.sorted.len() - at_most) as f64 / self.sorted.len() as f64)
    }

    /// The quantile of `p`, the inverse of the function: the least datum `x` with `F(x) ≥ p`
    /// (the least datum at `p = 0`). `None` for a `p` that is NaN or outside `[0, 1]`.
    ///
    /// It is [`QuantileMethod::InvertedCdf`], Hyndman and Fan's type 1; see
    /// [`quantile_by`](Ecdf::quantile_by) for the others.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::Ecdf;
    ///
    /// let f = Ecdf::new(&[10.0_f64, 20.0, 30.0, 40.0]).unwrap();
    /// assert_eq!(f.quantile(0.5), Some(20.0));
    /// assert_eq!(f.quantile(0.51), Some(30.0));
    /// assert_eq!(f.quantile(0.0), Some(10.0));
    /// assert_eq!(f.quantile(1.1), None);
    /// ```
    pub fn quantile(&self, p: T) -> Option<T> {
        self.quantile_by(p, QuantileMethod::InvertedCdf)
    }

    /// The quantile of `p` by one of Hyndman and Fan's nine definitions: what
    /// [`quantile_by`](super::quantile_by) returns for the data, without the selection.
    /// `None` for a `p` that is NaN or outside `[0, 1]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::stats::{Ecdf, QuantileMethod};
    ///
    /// let f = Ecdf::new(&[10.0_f64, 20.0, 30.0, 40.0]).unwrap();
    /// assert_eq!(f.quantile_by(0.5, QuantileMethod::Linear), Some(25.0));
    /// ```
    pub fn quantile_by(&self, p: T, method: QuantileMethod) -> Option<T> {
        let p = p.to_f64();
        if !is_probability(p) {
            return None;
        }
        let place = method.place(self.sorted.len(), p);
        // The same interpolation, on the data as they are.
        let pair = [
            Total(self.sorted[place.lower]),
            Total(self.sorted[place.upper]),
        ];
        let local = super::order::Place {
            lower: 0,
            upper: usize::from(place.upper != place.lower),
            gamma: place.gamma,
        };
        Some(at(&pair, local))
    }
}
