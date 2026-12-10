[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Confidence intervals

`a::math::stats` gives the confidence intervals of a mean, of the difference of two means, of a variance, of a binomial proportion and of a Poisson mean, for `f32` and `f64`. Each end is bounded in units in the last place (ulps) and measured against mpmath at 256 bits.

| Function | Interval |
| --- | --- |
| `mean_interval(data, level)`, `mean_interval_from(n, mean, std_dev, level)` | Of a mean, the variance not known: `m ± t·s/√n`, Student's t of `n − 1` degrees of freedom |
| `mean_interval_z(data, sigma, level)`, `mean_interval_z_from(n, mean, sigma, level)` | Of a mean, the standard deviation `σ` known: `m ± z·σ/√n` |
| `mean_difference_interval(x, y, level)`, `mean_difference_interval_from((n₁, m₁, s₁), (n₂, m₂, s₂), level)` | Of the difference of two means, the variances not taken to be equal (Welch): `m₁ − m₂ ± t·√(s₁²/n₁ + s₂²/n₂)` |
| `variance_interval(data, level)`, `variance_interval_from(n, variance, level)` | Of a variance: `[(n − 1)s²/χ²₁, (n − 1)s²/χ²₀]`, chi-squared of `n − 1` degrees of freedom |
| `proportion_interval(successes, trials, level, method)` | Of a binomial proportion, by `ProportionMethod::{Wilson, WilsonCorrected, ClopperPearson, AgrestiCoull, Wald}` |
| `poisson_interval(count, level)` | Of a Poisson mean, exact (Garwood) |
| `Interval<T>` | The ends `lower` and `upper`, with `width()`, `midpoint()` and `contains(x)` |

## Conventions

- **The level** is the coverage of the two-sided interval, strictly between 0 and 1: 0.95 for 95 %. Each end leaves the tail `(1 − level)/2` outside.
- **One-sided bounds.** A one-sided bound at the level `L` is the end of the two-sided interval at the level `2L − 1`: the upper 95 % bound is the upper end at 90 %.
- **Slices and summaries.** A function of a slice computes the mean and the variance of the data (divisor `n − 1`) with [`mean` and `variance`](stats_describe.md) and gives what its `_from` form gives for them; the `_from` forms take the standard deviation, `variance_interval_from` the variance.
- **`None`** for what has no interval: a level outside `(0, 1)` or NaN; fewer than two data (one is enough for a known `σ`); a mean, a standard deviation or a datum that is NaN or infinite; a negative standard deviation or variance; no trial, or more successes than trials.
- **Data that are all equal** have the interval of no width at their value, and the variance interval `[0, 0]`.

### Proportions

With `k` successes in `n` trials, `p̂ = k/n` and `z` the upper `(1 − level)/2` point of the standard normal distribution:

| Method | Interval | At `k = 0` and `k = n` |
| --- | --- | --- |
| `Wilson` (the default) | The `p` that the score test does not reject: `(p̂ + z²/2n ± z√(p̂(1 − p̂)/n + z²/4n²))/(1 + z²/n)` | lower end 0, upper end 1 |
| `WilsonCorrected` | Wilson's with the continuity correction: Newcombe's method 4 (1998), `(2np̂ + z² ∓ (z√(z² − 1/n + 4np̂(1 − p̂) ± (4p̂ − 2)) + 1))/(2(n + z²))` | lower end 0, upper end 1 (Newcombe's convention) |
| `ClopperPearson` | Exact (1934): the lower end is the `(1 − level)/2` quantile of `Beta(k, n − k + 1)`, the upper end the upper `(1 − level)/2` point of `Beta(k + 1, n − k)` | lower end 0, upper end 1; the other end is `1 − (α/2)^(1/n)` or its mirror image |
| `AgrestiCoull` | Wald's about the centre of Wilson's: `p̃ ± z√(p̃(1 − p̃)/ñ)`, `ñ = n + z²`, `p̃ = (k + z²/2)/ñ` | what the formula gives, cut to `[0, 1]` |
| `Wald` | The normal approximation `p̂ ± z√(p̂(1 − p̂)/n)`. For comparison: it covers poorly for a small `n` or a `p` near 0 or 1 | no width; cut to `[0, 1]` |

The exact interval's coverage is never below the level, at the price of width; Wilson's is close to the level on average for every `n`. The counts are taken as `f64`s, exact up to `2⁵³`.

### Poisson

For an observed count `k`, the lower end is the `(1 − level)/2` quantile of `Gamma(k, 1)` (0 for `k = 0`) and the upper end the upper `(1 − level)/2` point of `Gamma(k + 1, 1)`: half the chi-squared points of `2k` and `2k + 2` degrees of freedom (Garwood 1936). For a rate, divide both ends by the exposure.

## Examples

```rust
use a::math::stats::{
    ProportionMethod, mean_difference_interval, mean_interval, mean_interval_from,
    poisson_interval, proportion_interval, variance_interval,
};

let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
let i = mean_interval(&x, 0.95).unwrap();
assert!((i.lower - 4.701377383741566).abs() < 1e-12);
assert!((i.upper - 5.948622616258434).abs() < 1e-12);
assert!(i.contains(5.325) && (i.midpoint() - 5.325).abs() < 1e-12);

// From the summary, and the one-sided upper 95 % bound.
let i = mean_interval_from(25, 10.0_f64, 2.0, 0.95).unwrap();
assert!((i.lower - 9.17444057534879).abs() < 1e-12);
let upper = mean_interval_from(25, 10.0_f64, 2.0, 0.90).unwrap().upper;
assert!((upper - 10.684352831963771).abs() < 1e-12);

let y = [3.9_f64, 4.4, 5.1, 4.0, 4.6, 3.7];
let d = mean_difference_interval(&x, &y, 0.95).unwrap();
assert!((d.lower - 0.3042137051890633).abs() < 1e-12);
let v = variance_interval(&x, 0.95).unwrap();
assert!((v.lower - 0.24324344836395612).abs() < 1e-12);

let wilson = proportion_interval(7, 20, 0.95_f64, ProportionMethod::Wilson).unwrap();
assert!((wilson.lower - 0.1811918241010821).abs() < 1e-12);
assert!((wilson.upper - 0.5671457233147637).abs() < 1e-12);
let exact = proportion_interval(7, 20, 0.95_f64, ProportionMethod::ClopperPearson).unwrap();
assert!((exact.lower - 0.15390920478454118).abs() < 1e-12);
assert!((exact.upper - 0.592188534532828).abs() < 1e-12);
// No success in ten trials.
let none = proportion_interval(0, 10, 0.90_f64, ProportionMethod::ClopperPearson).unwrap();
assert_eq!(none.lower, 0.0);
assert!((none.upper - 0.2588655508930523).abs() < 1e-12);

let p = poisson_interval(10, 0.95_f64).unwrap();
assert!((p.lower - 4.7953886961324335).abs() < 1e-12);
assert!((p.upper - 18.39035604201778).abs() < 1e-12);
assert!(mean_interval(&x, 1.0).is_none());
```

## Accuracy

The bounds for levels from 0.5 to `1 − 10⁻⁹`, and in brackets the largest error measured on the reference data (`f64` / `f32`), in ulps:

| Interval | Bound | Measured |
| --- | --- | --- |
| `mean_interval_from` | 2.5, in ulps of the larger end | [1.62 / 0.50] |
| `mean_interval_z_from` | 2.5, in ulps of the larger end | [1.10 / 0.50] |
| `mean_difference_interval_from` | 2.5, in ulps of the larger end | [1.78 / 0.50] |
| `variance_interval_from` | 2 | [1.06 / 0.50] |
| `proportion_interval`: `Wilson`, `WilsonCorrected` | 4 | [2.82 / 0.50] |
| `proportion_interval`: `ClopperPearson` | 2.5 | [0.75 / 0.50] |
| `proportion_interval`: `AgrestiCoull`, `Wald` | 4, in ulps of the larger end | [2.03 / 0.50] |
| `poisson_interval` | 2.5 | [0.50 / 0.50] |
| `mean_interval`, `mean_interval_z`, `variance_interval` of a slice | 2.5 (the means in ulps of the larger end) | [1.32 / 0.50] |
| `mean_difference_interval` of two slices | 6, in ulps of the larger end | [3.52 / 0.49] |

- Everything is computed in `f64` and rounded once: an `f32` end is the correctly rounded one but for rare ties.
- An end is the centre plus or minus a critical value times a scale. The critical value is the inverse survival function of its distribution at `(1 − level)/2`, a subtraction and a halving that are exact for a level of at least one half, and carries that function's bound: 1.5 ulps for the normal distribution and Student's t (in units of their condition, which is below 1 for these tails), 0.6 for chi-squared, 1.5 for the beta and gamma quantiles. The products and quotients around it are double-doubles, so that an end adds one rounding to it.
- **Ends that are differences** (a mean minus a half-width, Agresti and Coull's and Wald's lower ends) are bounded in ulps of the larger end of the interval: an end that is next to 0 because the half-width is next to the mean has the absolute error of the half-width.
- **Wilson's ends are not differences.** With `s = 2k + z² + z√(z² + 4k(n − k)/n)`, the upper end is `s/(2(n + z²))` and the lower end is `2k²/(n·s)`, since `(2k + z²)² − z²(z² + 4k(n − k)/n) = 4k²(1 + z²/n)`; with the continuity correction the lower end is `(2k − 1)²/(2n(2k − 1 + z² + z√D))`, `D = z² − 2 − 1/n + 4k(n − k + 1)/n`, by the same identity. A lower end of `10⁻¹²` for one success in `10¹²` trials has the relative accuracy of any other. An end that is `z²/(n + z²)` carries the error of `z` twice, which is the bound of 4.
- **Slices.** The mean and the variance of the data are within 0.51 ulps (see [the descriptive statistics](stats_describe.md)); the difference of two means is taken of their double-double values, so that samples with close means lose nothing. Welch's degrees of freedom carry the rounding of the two variances, which a far tail at one or two degrees of freedom multiplies: hence the bound of 6.
- **Below a level of one half** the tail `(1 − level)/2` is rounded once, and the critical value is small and ill-conditioned in it (`z ≈ 1.25·level` for a small level). No bound is claimed there.
- The bounds are those of the reference data: `n` up to `10⁵` for the means and variances, counts up to `10¹²` for Wilson's, Agresti and Coull's and Wald's intervals and up to `10⁵` for the exact ones, where the references are affordable.
- No step calls the platform's `exp`, `ln` or `pow`. With a fused multiply-add (aarch64) and without one (x86-64 at its SSE2 baseline) the measured figures are the same.

## Edge cases

- `k = 0` and `k = n`: see the table of the methods. For `Wilson` at `k = 0` the upper end is `z²/(n + z²)`.
- `n = 1` data with a known `σ` have an interval; with an unknown one they do not (`None`).
- A standard deviation of 0 gives the interval `[m, m]`; two samples of no variance give `[m₁ − m₂, m₁ − m₂]`.
- A Poisson count of 0 has the interval `[0, −ln((1 − level)/2)]`.
- An end beyond the range of the type is infinite.

## Verification

| What | Against | How |
| --- | --- | --- |
| Every interval from summaries and counts | mpmath at 256 bits (`lib/tests/math/stats/data/gen_f1.py`): the quantiles as roots of the distribution functions, Wilson's and Newcombe's intervals from the formulae as they are usually written, with their subtractions | 780 intervals in each float type to the bounds above: `n` from 2 to `10⁵`, means of 0, of the order of the half-width and far from it, standard deviations of 0, counts from 1 to `10¹²` with `k` at 0, 1, `n − 1` and `n`, levels from 0.5 to `1 − 10⁻⁹` |
| The intervals of slices | The exact mean and variance of the floats in rational arithmetic, then mpmath | 80 pairs of samples of 2 to 40 data in each float type |
| The exact intervals | `Binomial` and `Poisson` | at the lower end the probability of at least `k` is `(1 − level)/2`, and at the upper end that of at most `k`, to `10⁻⁹` |
| The proportion methods | Each other | Wilson's ends solve the score equation; the correction widens Wilson's interval and the exact one holds it; `k` and `n − k` mirror each other; the ends are in `[0, 1]`, and 0 and 1 exactly where the conventions say |
| The doc examples | SciPy (`binomtest(...).proportion_ci` with `wilson` and `exact`, `ttest_ind(...).confidence_interval`, the t, chi-squared, normal and gamma quantiles) | to `10⁻¹²` |
| What has no interval | – | levels of 0, 1, beyond, NaN and infinite; too few data; NaN and infinities among the data and the summaries; negative spreads; counts that are no sample |

The tests are `cargo test --test math -- stats::intervals`.
