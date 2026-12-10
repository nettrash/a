[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Descriptive statistics

`a::math::stats` describes data: slices of `f32` or `f64`, streams, pairs of samples and the columns of a matrix. A statistic here is a function of the floats it is given, and its error is bounded in units in the last place (ulps) of its result and measured against exact rational arithmetic; the order statistics, the ranks and the histograms are those of NumPy and SciPy to the bit.

- Summaries of a slice: `sum`, `mean`, `variance` and `std_dev` (divisor `n − 1`), `population_variance` and `population_std_dev` (divisor `n`), `skewness` and `kurtosis` (the biased `g₁` and the excess `g₂`), `sample_skewness` and `sample_kurtosis` (the corrected `G₁` and `G₂`), `geometric_mean`, `harmonic_mean`.
- Order statistics: `min`, `max`, `range`, `median`, `mad` (the median absolute deviation, unscaled), `quantile` and `percentile`, `quantile_by` with one of the nine definitions of Hyndman and Fan in `QuantileMethod` (the default is type 7, `Linear`, as in NumPy and R), `quantiles` for several at once, `iqr`, `mode` (the least of the most frequent values, with its count), `trimmed_mean` and `winsorised_mean`. They are found by selection, [`a::sort::select_nth`](../sorting/select.md), in O(n), on a copy of the data.
- Weights: `weighted_mean`, `weighted_variance` (divisor `Σw`) and `weighted_sample_variance` with `Weights::Frequency` (divisor `Σw − 1`) or `Weights::Reliability` (divisor `Σw − Σw²/Σw`).
- `Running<T>`: the count, mean, variance, skewness, kurtosis and extremes of a stream, one `push` at a time in constant memory; two of them `merge` into the one of both streams.
- `Histogram<T>`: counts in bins given by their number (`new`, `in_range`), by their edges (`with_edges`) or by a rule (`with_rule` with `BinRule::{Sqrt, Sturges, Rice, Scott, FreedmanDiaconis}`); `edges`, `counts`, `density`, `bin`, and the data `below` and `above` the range.
- `Ecdf<T>`: the empirical distribution function, sorted once; `cdf`, `sf`, `quantile` (its inverse, type 1) and `quantile_by`.
- Pairs of samples: `covariance`, `population_covariance`, `correlation` (Pearson's r), `spearman_rho`, `kendall_tau` (τ-b, in O(n log n) by Knight's algorithm), and `ranks` with the tie rules of `Ties::{Average, Min, Max, Dense, Ordinal}`.
- Columns of a [`Matrix`](matrix.md), whose rows are the observations: `covariance_matrix` and `correlation_matrix`.

What a function cannot answer is `None`, never a panic: an empty slice, too few data for the divisor (`variance` of one datum, `sample_kurtosis` of three), samples or weights of different lengths, a probability outside `[0, 1]`, a negative weight. NaN is not skipped: a NaN among the data makes a moment NaN, and an order statistic NaN as well (it has no place in the order); `Ecdf::new` and a histogram of data with a NaN are `None`, and `ranks` are then all NaN. An infinity gives what the limit gives where there is one (the mean of data with `+∞` is `+∞`) and NaN where there is none.

## Examples

```rust
use a::math::stats::{
    QuantileMethod, kurtosis, mad, mean, median, quantile, quantile_by, skewness, std_dev,
    variance,
};

let x = [2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
assert_eq!(mean(&x), Some(5.0));
assert_eq!(variance(&x), Some(32.0 / 7.0));
assert_eq!(std_dev(&x), Some((32.0_f64 / 7.0).sqrt()));
assert_eq!(median(&x), Some(4.5));
assert_eq!(mad(&x), Some(0.5));
assert!(skewness(&x).unwrap() > 0.0);
assert!(kurtosis(&x).unwrap() < 0.0);

// Type 7 by default; the other eight by name.
assert_eq!(quantile(&x, 0.25), Some(4.0));
assert_eq!(quantile_by(&x, 0.5, QuantileMethod::InvertedCdf), Some(4.0));

// Nothing to describe.
assert_eq!(mean::<f64>(&[]), None);
assert_eq!(variance(&[1.0_f64]), None);
```

A mean far from the spread costs no digits:

```rust
use a::math::stats::{mean, variance};

let x = [1e15_f64 + 1.0, 1e15 + 2.0, 1e15 + 3.0];
assert_eq!(mean(&x), Some(1e15 + 2.0));
assert_eq!(variance(&x), Some(1.0));
```

A stream, in two halves:

```rust
use a::math::stats::Running;

let mut a: Running<f64> = [2.0, 4.0, 4.0, 4.0].into_iter().collect();
let b: Running<f64> = [5.0, 5.0, 7.0, 9.0].into_iter().collect();
a.merge(&b);
assert_eq!(a.count(), 8);
assert_eq!(a.mean(), Some(5.0));
assert_eq!(a.population_variance(), Some(4.0));
assert_eq!((a.min(), a.max()), (Some(2.0), Some(9.0)));
```

A histogram and the empirical distribution function:

```rust
use a::math::stats::{BinRule, Ecdf, Histogram};

let x = [1.0_f64, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0];
let h = Histogram::new(&x, 4).unwrap();
assert_eq!(h.edges(), [1.0, 2.0, 3.0, 4.0, 5.0]);
// Each bin holds its left edge; the last holds both.
assert_eq!(h.counts(), [1, 2, 3, 2]);
assert_eq!(h.bin(5.0), Some(3));
assert!(Histogram::with_rule(&x, BinRule::Sturges).is_some());

let f = Ecdf::new(&x).unwrap();
assert_eq!(f.cdf(3.0), 0.75);
assert_eq!(f.quantile(0.5), Some(3.0));
```

Two samples:

```rust
use a::math::stats::{Ties, correlation, covariance, kendall_tau, ranks, spearman_rho};

let x = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
let y = [2.0_f64, 4.0, 5.0, 4.0, 5.0];
assert_eq!(covariance(&x, &y), Some(1.5));
assert!((correlation(&x, &y).unwrap() - 0.7745966692414834).abs() < 1e-15);
assert!(spearman_rho(&x, &y).unwrap() > 0.7);
assert!(kendall_tau(&x, &y).unwrap() > 0.6);
assert_eq!(ranks(&y, Ties::Average), [1.0, 2.5, 4.5, 2.5, 4.5]);
// Lengths that differ have no answer.
assert_eq!(covariance(&x, &y[..4]), None);
```

## Accuracy

The bounds, and in brackets the largest error measured on the reference data (`f64` / `f32`), in ulps:

| Statistic | Bound | Measured |
| --- | --- | --- |
| `sum`, `mean` | 0.51 while `Σ\|x\|` is within `2⁹⁰` times the result; `ε\|s\| + γ²Σ\|x\|` in general, `γ = nε/(1 − nε)` | [0.50 / 0.50] |
| `variance`, `population_variance`, `std_dev`, `population_std_dev` | 0.51 | [0.50 / 0.50] |
| `skewness`, `sample_skewness`, `kurtosis`, `sample_kurtosis` | 0.51 + `2⁻⁹⁸ κ` | [0.50 / 0.50] |
| `geometric_mean`, `harmonic_mean` | 0.51 | [0.50 / 0.50] |
| `weighted_mean`, `weighted_variance`, `weighted_sample_variance` | 0.51 | [0.50 / 0.50] |
| `covariance`, `population_covariance`, `correlation`, `spearman_rho`, `kendall_tau` | 0.51 | [0.49 / 0.50] |
| `trimmed_mean`, `winsorised_mean` | 0.51 | [0.50 / 0.50] |
| `Running`: every statistic | as the slice functions | [0.50] |
| `min`, `max`, `median`, `mode`, `ranks` | exact (the median of an even number is one rounded sum) | exact |
| `quantile`, `percentile`, `iqr`, `range`, `mad` | NumPy's value to the bit, for `f64` | equal |
| `Histogram`: edges and counts | NumPy's to the bit, for `f64` | equal |

- Every moment is computed in `f64` from the exact values of the data, in double-double arithmetic, and rounded once to the type of the data: an `f32` statistic is the correctly rounded one in all but the rare case where the `f64` value is within `2⁻⁹⁸` of a tie.
- `κ` is the condition of the skewness or the kurtosis: how many times `Σ|x − x̄|³/(n·m₂^(3/2))`, or `m₄/m₂² + 6`, exceeds the result. The skewness of data that are nearly symmetric is a small difference of large sums, and the double-double sums hold it to `2⁻⁹⁸` of them.
- The sum of data that cancel is the double-double sum (Ogita, Rump and Oishi's Sum2): its error is at most `ε|s| + γ²Σ|x|`, where a plain sum is off by `nε·Σ|x|`. On the reference data with sums `10¹⁶` to `10³⁰` times below their terms it stays within that bound.
- The deviations from the mean are scaled by a power of two before their powers are summed, so that data near the ends of the range (`10³⁰⁰`, subnormal numbers) lose nothing: the variance of `[1e300, 3e300]` is `2e600` in exact arithmetic and `∞` only because that is its rounding.
- `Running` keeps the mean and the three sums of powers in double-double; on streams of `10⁴` to `10⁵` data it agrees with the exact values as the slice functions do. It does not rescale: data whose fourth powers overflow or underflow lose the kurtosis.
- The results do not depend on the platform: no step relies on a fused multiply-add or on the platform's `exp`, `ln` or `pow`. The logarithms of the geometric mean and of Sturges' and Rice's rules are those of `a::math::special`.

## Methods

- Moments: one pass for the extremes and the double-double sum, a second for the sums of the powers of the scaled deviations `(x − x̄)·2⁻ᵉ`, each deviation a double-double. The corrections `Σd` and its powers that the classical two-pass formulas subtract are zero here to the precision carried.
- The geometric mean is `exp` of the mean of `ln x` with both in double-double (`ln_dd`, `exp_of_dd` of `a::math::special`); the harmonic mean sums the reciprocals in double-double.
- Quantiles: the place `h` of a probability among the order statistics is computed as NumPy computes it, operation for operation (`n·p + m − 1` for the continuous types 4–9, with `m` that of the type; the discrete rules of types 1–3), and the result is NumPy's interpolation `a + (b − a)·γ`, taken from the upper end when `γ ≥ 0.5`. Only the two order statistics that are needed are selected, the second within the part the first left.
- `Running`: Welford's update of the mean and of `M₂`, Terriberry's of `M₃` and `M₄`, and Pébay's formulas for the merge, all in double-double.
- Histograms: NumPy's edges (`linspace`, its last edge exact), a bin found by a binary search among the edges, the last bin closed on the right. `Scott` is `(24√π/n)^(1/3)·σ`, as NumPy has it, `FreedmanDiaconis` `2·IQR·n^(−1/3)`, and the count of bins the ceiling of the range over the width.
- Ranks: one sort of the indices and one pass over the runs of equal values. Spearman's ρ is Pearson's r of the average ranks.
- Kendall's τ-b: sort by `x` then `y`, count the tied pairs in each and in both, sort by `y` by merging and count the exchanges, which are the discordant pairs (Knight, 1966). The counts are exact integers (`u128`); the result is one division and one square root in double-double.
- The matrices centre each column once and sum the products in double-double; the correlation matrix has an exact unit diagonal and is symmetric to the bit.

## Verification

- Exact references: Python's `fractions` on the exact values of the data for the sums, means, variances, covariances, the weighted and the trimmed statistics; mpmath at 400 bits for the roots, the skewness, the kurtosis, the geometric mean and the correlations. Each reference is the correctly rounded value with the next 53 bits, and the errors above are measured to a thousandth of an ulp. The generator, `lib/tests/math/stats/data/gen_e.py`, checks its own formulas against NumPy and SciPy (`scipy.stats.skew`, `kurtosis`, `gmean`, `hmean`, `trim_mean`, `winsorize`, `pearsonr`, `spearmanr`, `kendalltau`) to a relative `10⁻⁷` or better before it writes a line.
- The samples: normal, uniform, log-normal and heavy-tailed data of 1 to 120 values; integers and data of two values, for the ties; means up to `10¹⁵` times the spread; symmetric data with a few values added, whose skewness nearly cancels; sums that cancel by up to 30 digits; data scaled to `10^±300` and into the subnormal range. The same in `f32`.
- The quantiles of all nine types against `numpy.quantile(x, p, method=…)` (NumPy 2.3), bit for bit, at probabilities that include 0, 1, the places where a type changes its order statistic, and `k/n`; `median`, `min`, `max`, `ptp`, the percentiles, and the median absolute deviation against `scipy.stats.median_abs_deviation`.
- The ranks of all five tie rules against `scipy.stats.rankdata`; Kendall's τ by merging against the count over all pairs.
- The histograms against `numpy.histogram` and `numpy.histogram_bin_edges` with bin counts, ranges, given edges and the five rules, edges and counts bit for bit; data on the edges and on the last edge among them.
- `Running`, fed one datum at a time and cut in three streams and merged, against the same exact references, and against exact references of samples of `10⁴` to `10⁵` data (not kept in the repository for their size).

Where it differs from the references:

- `f32`: the quantiles and the histogram edges are the `f64` results rounded once, which is not always what NumPy's arithmetic in `float32` gives; the tests check them against the `f64` path.
- `iqr` is the difference of the two quantiles as NumPy computes them; `scipy.stats.iqr` rounds differently in the last place on some data.
- A quantile between an infinite and a finite order statistic is the limit (the infinity, or the finite one at `γ = 0`), where NumPy's interpolation gives NaN; so is one whose difference `b − a` overflows.
- Not there yet: the automatic and Doane's bin rules, weighted quantiles, weighted covariances, and the rank correlations as matrices.
