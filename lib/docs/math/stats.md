[A](../../../README.md) › [Math](../../../README.md#math)

# Statistics and probability

`a::math::stats` has probability distributions of `f32` and `f64`: their densities, distribution functions, quantiles, moments and samplers, with the accuracy contract of [`a::math::special`](special.md), on which they are built. Each function's error is bounded in units in the last place (ulps) of its result and measured against mpmath on grids that include the far tails.

- A distribution is a small `Copy` struct, generic over its float type: `Normal<f64>`, `Poisson<f32>`. Its constructor checks the parameters once and returns an `Option` (`Normal::new(mu, sigma)` is `None` unless `mu` is finite and `sigma` is positive and finite), so that no method checks anything.
- `Continuous<T>`: `pdf`, `ln_pdf`, `cdf`, `sf`, `quantile` and `isf`.
- `Discrete<T>`: `pmf`, `ln_pmf`, `cdf`, `sf`, `quantile` and `isf` on the integers (`i64`). `quantile(p)` is the least `k` with `P(X ≤ k) ≥ p`, an `Option`: `None` for a `p` outside `[0, 1]` and where there is no such `k`.
- `Moments<T>`: `mean`, `variance`, `std_dev`, `skewness`, `kurtosis` (the excess, 0 for a normal distribution) and `entropy` (in nats). A moment that does not exist is NaN.
- `Sample`: `sample(&mut rng)` and `fill(&mut rng, &mut [..])` from a generator of [`a::math::random`](random.md).
- `sf` is the upper tail `P(X > x)` computed as such, never as `1 − cdf`, and `isf` is its inverse: the standard normal's `sf(9.0)` is `1.13·10⁻¹⁹` and its `sf(37.0)` is `5.7·10⁻³⁰⁰`, where `1 − cdf` is 0.
- `ln_pdf` and `ln_pmf` are computed as logarithms, and hold where the density or the probability underflows.

This page has the traits and the first distributions, `Normal`, `Uniform`, `Exponential` and `Poisson`. The rest is on these pages:

| Page | Contents |
| --- | --- |
| [The closed-form continuous distributions](stats_continuous.md) | `LogNormal`, `Cauchy`, `Logistic`, `Laplace`, `Pareto`, `Weibull` |
| [The gamma and beta families](stats_gamma_beta.md) | `Gamma`, `ChiSquared`, `Beta`, `StudentT`, `FisherF` |
| [Discrete distributions of counts](stats_discrete.md) | `Bernoulli`, `Binomial`, `Geometric`, `NegativeBinomial`, `Hypergeometric`, `DiscreteUniform` |
| [Descriptive statistics](stats_describe.md) | means, variances and higher moments of data, quantiles of the nine definitions, a streaming accumulator, histograms, the empirical distribution function, covariance and correlations |
| [Sampling from the continuous distributions](stats_sampling_continuous.md) | the ziggurat for the normal and the exponential, Marsaglia and Tsang's method for the gamma and what is built on it, inversion for the rest |
| [Sampling from the discrete distributions](stats_sampling_discrete.md) | BTPE, PTRS and HRUA, inversion for small parameters, and `Categorical`, an alias table over weights |
| [Linear regression](stats_regression.md) | `ols`, `wls` and `simple_regression`, with standard errors, p-values, intervals and predictions |
| [Confidence intervals](stats_intervals.md) | of means, variances, proportions (Wilson, Clopper–Pearson) and Poisson rates |
| [Hypothesis tests](stats_tests.md) | t tests, χ² tests, Kolmogorov–Smirnov with its exact distribution, Mann–Whitney, Wilcoxon, Shapiro–Wilk and Fisher's exact test |

Every distribution implements `Sample`, and the draws of a seed are the same on every platform: a sampler uses only the operations whose results IEEE 754 fixes.

Parameters and arguments at the ends of the float range give the limit and never NaN: a normal distribution with `σ` of `f64::MAX` has the quantile `∞` at `p = 0.9`.

## Examples

```rust
use a::math::random::Xoshiro256;
use a::math::stats::{Continuous, Discrete, Exponential, Moments, Normal, Poisson, Sample, Uniform};

// The float type comes from the parameters: annotate one of them.
let iq = Normal::new(100.0_f64, 15.0).unwrap();
assert!((iq.cdf(130.0) - 0.9772498680518208).abs() < 1e-15);
assert!((iq.quantile(0.975) - 129.39945976810081).abs() < 1e-12);
assert_eq!((iq.mean(), iq.std_dev()), (100.0, 15.0));
assert!(Normal::new(0.0_f64, -1.0).is_none());

// The upper tail, where 1 − cdf is 0.
let z = Normal::<f64>::standard();
assert_eq!(1.0 - z.cdf(9.0), 0.0);
assert!((z.sf(9.0) - 1.1285884059538406e-19).abs() < 1e-34);
assert!((z.sf(37.0) - 5.725571222524577e-300).abs() < 1e-314);
assert!((z.isf(1e-300) - 37.0470962993612).abs() < 1e-13);

// Waiting times at half an event a unit of time.
let wait = Exponential::new(0.5_f64).unwrap();
assert!((wait.sf(2.0) - (-1.0f64).exp()).abs() < 1e-16);
assert!((wait.quantile(0.5) - 2.0 * 2f64.ln()).abs() < 1e-15);

// Counts: a mean of a billion costs what a mean of four does.
let calls = Poisson::new(4.0_f64).unwrap();
assert!((calls.pmf(2) - 0.14652511110987343).abs() < 1e-16);
assert!((calls.cdf(2) - 0.23810330555354437).abs() < 1e-16);
assert_eq!(calls.quantile(0.5), Some(4));
let big = Poisson::new(1e9_f64).unwrap();
assert!((big.pmf(1_000_000_000) - 1.2615662609049495e-5).abs() < 1e-19);
assert_eq!(big.quantile(0.5), Some(1_000_000_000));

// Draws from a seeded generator.
let mut rng = Xoshiro256::new(7);
let u = Uniform::new(-1.0_f64, 1.0).unwrap();
let mut draws = [0.0; 4];
u.fill(&mut rng, &mut draws);
assert!(draws.iter().all(|x| (-1.0..=1.0).contains(x)));

// Code over any distribution.
fn central<D: Continuous<f64>>(d: &D, level: f64) -> (f64, f64) {
    let tail = (1.0 - level) / 2.0;
    (d.quantile(tail), d.isf(tail))
}
let (lo, hi) = central(&z, 0.95);
assert!((lo + 1.959963984540054).abs() < 1e-14 && (hi - 1.959963984540054).abs() < 1e-14);
```

## Accuracy

A function here is a function of the floats it is given: the parameters and the argument. Its condition in the argument can be large (the lower tail of a normal distribution changes by `z²` ulps for one ulp of `z`), and an intermediate value rounded to an `f64` would carry that rounding into the result. So the standardised argument `(x − μ)/σ`, a product `λx`, a difference `b − a` are carried in double-double (about 106 bits) to the function that takes them, and the result is rounded once where that is possible. The `f32` forms are computed in `f64` and rounded once, to within half an ulp and the `f64` error.

The bounds, and in brackets the largest error measured on the reference data (`f64` / `f32`), in ulps:

| Distribution | `pdf` / `pmf` | `ln_pdf` / `ln_pmf` | `cdf` | `sf` | `quantile` | `isf` |
| --- | --- | --- | --- | --- | --- | --- |
| `Normal` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 1.1 [0.99 / 0.50] | 1.1 [1.00 / 0.50] | 1.5 κ [1.31 / 0.50] | 1.5 κ [1.31 / 0.50] |
| `Uniform` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.49] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Exponential` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Poisson`, means to `10⁶` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 1.0 [0.72 / 0.50] | 1.0 [0.60 / 0.50] | exact | exact |
| `Poisson`, means to `10¹⁵` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | – | – | – | – |

- The normal quantile is `μ + σz`, with `z` from the inverse error function. Where the two terms cancel, the rounding of `z` reaches the result times `κ = |σz/x|`, and the bound is in units of `max(1, κ)` ulps. For the standard normal `κ = 1`.
- A discrete quantile is exact with respect to the distribution's own `cdf`: the least `k` at which the value `cdf` returns reaches `p`, found by a search that starts from the Cornish–Fisher estimate.
- The references of the Poisson distribution functions cost `√λ` terms each, so they stop at means of `10⁶`; the functions themselves are `Q(k + 1, λ)` and `P(k + 1, λ)` of `a::math::special`, with its bounds.
- The moments are within 0.51 ulps (the variance of `Uniform` and the entropy of `Poisson` within 1.0).

The bounds are enforced by `cargo test --test math -- stats` on `lib/tests/math/stats/data`, made by `gen_stats.py` there with mpmath at 256 bits: 16,642 reference values in `f64` and 16,640 in `f32`.

## Methods

**Normal.** `z = (x − μ)/σ` is a double-double: the difference exactly (an error-free sum), then a double-double quotient. The distribution function is `erfc(−z/√2)/2`, with the low part of the argument applied to first order through `erfc′(t)/erfc(t) = −(2/√π)/erfcx(t)`; the upper tail is the same function of `−z`, so `sf(x)` and `cdf(2μ − x)` agree to the bit. The density is `exp(−z²/2 − ln σ − ln√(2π))`, the exponent summed in double-double and the exponential taken of it once. The quantile uses `erf_inv(2p − 1)` in the centre and `erfc_inv` of twice the smaller tail outside `[1/4, 3/4]`, each argument exact, and `μ + σz` is rounded once.

**Uniform.** The differences `x − a` and `b − a` are exact as double-doubles, and their quotient is rounded once; the quantile is `a + p(b − a)` in the same arithmetic, kept within `[a, b]`.

**Exponential.** `λx` is an exact product of two floats as a double-double. The upper tail is its exponential, taken once; the distribution function is `−expm1(−λx)` of that double-double; the density is `exp(ln λ − λx)`. The quantile is `−ln(1 − p)/λ`, with `1 − p` exact from `1/2` up and `log1p(−p)` from `−p` itself below, and `isf` is `−ln(q)/λ`; the logarithms and the quotient are double-doubles.

No function here calls the platform's `exp`, `ln`, `expm1` or `log1p`: the exponentials and logarithms are the double-double kernels of `a::math::special`, so the bounds do not rest on a C library, and the results are the same on every platform to the extent that those kernels' are.

**Poisson.** The probability `λᵏ e^(−λ)/k!` is the prefix of the incomplete gamma function. For `k ≥ 8` it is in Stirling's form, `e^(k ln(λ/k) + k − λ − S(k))/√(2πk)`, which is the saddle-point form of Loader ("Fast and accurate computation of binomial probabilities", 2000): the exponent is the small deviance term and not a difference of large logarithms. The logarithm is taken to `2⁻¹⁰⁰`, since its error reaches the result times `k`; the product and the difference are exact; the exponential is taken once. `ln_pmf` is the same exponent without the exponential. The distribution functions are the regularised incomplete gamma functions `Q(k + 1, λ)` and `P(k + 1, λ)`, so a mean of `10⁹` costs what a mean of 3 does. The entropy is the sum `−Σ p ln p` in double-double over the `k` whose probability is above `e⁻⁵⁰`, below a mean of `5·10⁴`, and from there the series `ln(2πeλ)/2 − 1/(12λ) − 1/(24λ²) − 19/(360λ³)`.

## Speed

Timed by [`bench/stats`](../../../bench/README.md) on an Apple M4 Max on one thread, in the default release profile, the median of 21 samples alternated with the reference in one process, against Boost.Math and Boost.Random 1.92, GSL 2.8, SciPy 1.18 and NumPy 2.3 (their functions over a whole array, the time divided by its length), statrs 0.18, rand 0.9, rand_distr 0.5, Rust's `select_nth_unstable` and libc++'s `nth_element`. A reference is the one a case is judged against only where it does the same work: within twice this library's error bound on the timed arguments, and with sums that are compensated where this library's are.

These are the times of the first version, before the pass that tunes them: 650 cases have a reference and 326 have one that does the same work, of which 75 take at most 1.05 times its time (the median of the 326 is 2.51).

| Group | Cases | Slower than 1.05 | Median | Fastest | Slowest |
| --- | ---: | ---: | ---: | --- | --- |
| Continuous distributions | 170 | 166 | 4.68 | 0.550, `Gamma::quantile` at shape 1000 (Boost) | 70.9, `Beta::isf` at shapes ½ (Boost) |
| Discrete distributions | 43 | 29 | 6.17 | 0.0106, `Poisson::quantile` at mean 10⁶ (Boost) | 232, `NegativeBinomial::quantile` in the lower tail (Boost) |
| Generators and draws | 13 | 2 | 1.00 | 0.331, `below` of 10¹² (Boost.Random) | 1.45, `Philox4x32::next_u64` (NumPy) |
| Samplers | 32 | 27 | 1.52 | 0.696, `Laplace` (Boost.Random) | 3.92, `Hypergeometric` by inversion (rand_distr) |
| Descriptive statistics | 20 | 11 | 1.16 | 0.00986, `variance` of 100 (Python's `statistics`) | 3.48, `quantile` of 100 (statrs) |
| Regression | 1 | 1 | 1.60 | | `ols` of 100×3 (GSL) |
| Tests and intervals | 32 | 5 | 0.067 | 0.000213, Wilson's interval (SciPy) | 26.8, `ks_test` of 1000 (SciPy) |
| `select_nth` | 15 | 10 | 1.16 | 0.512, a median-of-three killer of 10⁵ | 6.60, 10⁷ random `u64`s (`select_nth_unstable`) |

The distribution functions pay for their bounds: the references that are faster by the most are those within a few ulps in the centre, and the double-double steps are what holds 0.5 to 1.5 ulps in the tails. The discrete quantiles in the lower tail search from an approximation that is far off there. `ks_test` of 1000 data computes the exact distribution, within 2·10⁻¹¹ of it, where SciPy's value is an expansion that is off by up to 2·10⁻⁷. The samplers that lose are the inversions for small parameters and the gamma of a shape below 1, each of which computes its own logarithms and exponentials so that a seed gives the same draws on every platform.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| The functions of each distribution | mpmath at 256 bits (the incomplete gamma function by its series and Legendre's continued fraction at 320 bits) | the bounds above, on arguments over the whole range: both tails to the least positive float, tiny and huge parameters, intervals narrow beside their ends |
| Special values | – | NaN arguments, infinite arguments, the ends of a support, parameters at the ends of the float range, `quantile` and `isf` at 0 and 1 and outside `[0, 1]` |
| Identities | – | `cdf(quantile(p)) = p` and `sf(isf(p)) = p` to 4 ulps, relative in the tails down to `10⁻³⁰⁰`; `cdf + sf = 1`; the symmetry of the normal to the bit; a Poisson's probabilities summing to its distribution function |
| Quantiles, a second opinion | SciPy 1.18 and Boost.Math 1.92 (`gen_q.py`) | `quantile` and `isf` of every distribution at moderate parameters and probabilities from `10⁻¹²` to `1 − 10⁻¹²`, 5,344 values: the continuous ones within `2.2·10⁻¹⁴` relative of both (SciPy's `f.isf` apart, which is `10⁻⁵` off at `q = 10⁻¹²` where Boost and mpmath agree with this library), the discrete ones equal but for five, where mpmath shows this library's is the least `k` |
| Discrete quantiles | the definition | `cdf(k) ≥ p > cdf(k − 1)` and `sf(k) ≤ q < sf(k − 1)` for means from `10⁻⁹` to `4·10¹²`, in both float types |
