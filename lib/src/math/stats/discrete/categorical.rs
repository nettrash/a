//! The categorical distribution: a finite discrete distribution given by its weights, sampled by
//! an alias table.

use core::marker::PhantomData;

use crate::math::random::Rng;
use crate::math::special::Real;
use crate::math::stats::Sample;

/// The categorical distribution on the indices `0, 1, …, len − 1` of a list of weights: the
/// index `k` with the probability `wₖ/Σw`. The weights need not sum to 1.
///
/// It is made once, in `O(len)`, into an alias table (Walker, "An efficient method for
/// generating discrete random variables with general distributions", ACM TOMS 3, 1977, built by
/// Vose's method, "A linear algorithm for generating random numbers with a given distribution",
/// IEEE TSE 17, 1991): a draw is then one uniform index and one uniform number, whatever the
/// length is. Unlike the other distributions the type owns memory (three words and a float an
/// index) and is not `Copy`.
///
/// A draw is a `usize`, an index into the caller's own list (`items[c.sample(&mut rng)]`), and
/// the type is not [`Discrete`](crate::math::stats::Discrete): its values are labels, not
/// counts, and a distribution function or a mean of labels would say nothing.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Categorical, Sample};
///
/// // Three outcomes with the odds 1 : 2 : 5.
/// let c = Categorical::new(&[1.0_f64, 2.0, 5.0]).unwrap();
/// assert_eq!((c.len(), c.pmf(2), c.pmf(3)), (3, 0.625, 0.0));
/// let mut rng = Xoshiro256::new(4);
/// let mut counts = [0u32; 3];
/// for _ in 0..8_000 {
///     counts[c.sample(&mut rng)] += 1;
/// }
/// assert!((900..1100).contains(&counts[0]));
/// assert!((1850..2150).contains(&counts[1]));
/// assert!((4800..5200).contains(&counts[2]));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Categorical<T> {
    /// The probabilities `wₖ/Σw`.
    p: Vec<f64>,
    /// The probability that a draw of the column `k` is `k` itself.
    accept: Vec<f64>,
    /// What it is otherwise.
    alias: Vec<usize>,
    float: PhantomData<T>,
}

/// `a + b = s + e` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

impl<T: Real> Categorical<T> {
    /// The distribution of the weights, or `None` unless there is a weight, every weight is
    /// finite and not negative, and their sum is positive and finite.
    ///
    /// The table is a function of the weights through integer arithmetic and single rounded
    /// additions, subtractions, multiplications and divisions in a fixed order: it is the same
    /// on every platform, and so are the draws.
    ///
    /// ```
    /// use a::math::stats::Categorical;
    ///
    /// assert!(Categorical::new(&[0.0_f32, 3.0]).is_some());
    /// assert!(Categorical::<f64>::new(&[]).is_none());
    /// assert!(Categorical::new(&[1.0_f64, -1.0]).is_none());
    /// assert!(Categorical::new(&[0.0_f64, 0.0]).is_none());
    /// assert!(Categorical::new(&[1.0_f64, f64::NAN]).is_none());
    /// assert!(Categorical::new(&[f64::MAX, f64::MAX]).is_none());
    /// ```
    pub fn new(weights: &[T]) -> Option<Self> {
        let n = weights.len();
        // The sum, with its rounding errors carried beside it.
        let (mut sum, mut err) = (0.0f64, 0.0f64);
        for w in weights {
            let w = w.to_f64();
            if !(w >= 0.0 && w.is_finite()) {
                return None;
            }
            let (s, e) = two_sum(sum, w);
            sum = s;
            err += e;
        }
        let total = sum + err;
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let p: Vec<f64> = weights.iter().map(|w| w.to_f64() / total).collect();
        // Vose: every column of the table has the height 1/n; one that its own index does not
        // fill is topped up from one that has more than its share.
        let mut scaled: Vec<f64> = p.iter().map(|q| q * n as f64).collect();
        let mut accept = vec![1.0f64; n];
        let mut alias: Vec<usize> = (0..n).collect();
        let mut large: Vec<usize> = Vec::new();
        let mut small: Vec<usize> = Vec::new();
        for (k, s) in scaled.iter().enumerate() {
            if *s >= 1.0 {
                large.push(k);
            } else if *s > 0.0 {
                small.push(k);
            }
        }
        // The indices of no weight last, so that they are taken first, while a column with more
        // than its share is sure to exist: none is left to the rounding at the end.
        small.extend((0..n).filter(|k| scaled[*k] == 0.0));
        while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
            small.pop();
            accept[s] = scaled[s];
            alias[s] = l;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0;
            if scaled[l] < 1.0 {
                large.pop();
                small.push(l);
            }
        }
        // What is left has its share to within the rounding: a full column of its own.
        Some(Self {
            p,
            accept,
            alias,
            float: PhantomData,
        })
    }

    /// The number of indices, those of weight 0 included. It is never 0.
    ///
    /// ```
    /// use a::math::stats::Categorical;
    ///
    /// assert_eq!(Categorical::new(&[1.0_f64, 0.0, 1.0]).unwrap().len(), 3);
    /// ```
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.p.len()
    }

    /// The probability `wₖ/Σw` of the index `k`, rounded once from a sum of the weights that
    /// carries its rounding errors; 0 from `len` on.
    ///
    /// ```
    /// use a::math::stats::Categorical;
    ///
    /// let c = Categorical::new(&[1.0_f64, 3.0]).unwrap();
    /// assert_eq!((c.pmf(0), c.pmf(1), c.pmf(2)), (0.25, 0.75, 0.0));
    /// ```
    pub fn pmf(&self, k: usize) -> T {
        T::from_f64(self.p.get(k).copied().unwrap_or(0.0))
    }
}

/// A draw is an index: a uniform column of the alias table ([`Rng::below`], unbiased), then a
/// uniform number that chooses between the column's own index and its alias. Two words a draw
/// (rarely a third, for the unbiased index), whatever the length. An index of weight 0 is never
/// drawn. The draws of a seed are the same on every platform, on those of 32 bits too.
///
/// The table's probabilities are those of [`pmf`](Categorical::pmf) to within the rounding of
/// its making, some `len·2⁻⁵³`.
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Categorical, Sample};
///
/// let colours = ["red", "green", "blue"];
/// let c = Categorical::new(&[0.5_f32, 0.0, 0.5]).unwrap();
/// let mut rng = Xoshiro256::new(8);
/// let mut picks = [0usize; 100];
/// c.fill(&mut rng, &mut picks);
/// assert!(picks.iter().all(|i| colours[*i] != "green"));
/// ```
impl<T: Real> Sample for Categorical<T> {
    type Value = usize;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let k = rng.below(self.p.len() as u64) as usize;
        if rng.f64() < self.accept[k] {
            k
        } else {
            self.alias[k]
        }
    }
}
