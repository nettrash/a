[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# The closed-form continuous distributions

`LogNormal`, `Cauchy`, `Logistic`, `Laplace`, `Pareto` and `Weibull`: six distributions whose functions are elementary, each generic over `f32` and `f64`, with `Continuous` and `Moments`. Their samplers are on the page of the [continuous samplers](stats_sampling_continuous.md).

| Distribution | Constructor | Support | Density | Survival function `sf(x)` |
| --- | --- | --- | --- | --- |
| `LogNormal` | `new(mu, sigma)`, `σ > 0` | `x > 0` | `e^(−(ln x − μ)²/(2σ²))/(xσ√(2π))` | `Φ(−(ln x − μ)/σ)` |
| `Cauchy` | `new(location, scale)`, `γ > 0` | all `x` | `1/(πγ(1 + z²))`, `z = (x − x₀)/γ` | `1/2 − atan(z)/π` |
| `Logistic` | `new(location, scale)`, `s > 0` | all `x` | `e^(−z)/(s(1 + e^(−z))²)`, `z = (x − μ)/s` | `1/(1 + e^z)` |
| `Laplace` | `new(location, scale)`, `b > 0` | all `x` | `e^(−|z|)/(2b)`, `z = (x − μ)/b` | `e^(−z)/2` for `z ≥ 0`, `1 − e^z/2` below |
| `Pareto` | `new(scale, shape)`, `xₘ > 0`, `α > 0` | `x ≥ xₘ` | `α xₘ^α/x^(α + 1)` | `(xₘ/x)^α` |
| `Weibull` | `new(shape, scale)`, `k > 0`, `λ > 0` | `x ≥ 0` | `(k/λ)(x/λ)^(k − 1) e^(−(x/λ)^k)` | `e^(−(x/λ)^k)` |

- A constructor returns `None` unless a location is finite and every scale and shape is positive and finite. The parameters are read back by `mu()` and `sigma()` (`LogNormal`: the mean and the standard deviation of the logarithm), `location()` and `scale()` (`Cauchy`, `Logistic`, `Laplace`), `scale()` and `shape()` (`Pareto`, `Weibull`).
- `LogNormal::standard()`, `Cauchy::standard()`, `Logistic::standard()` and `Laplace::standard()` are the distributions of location 0 and scale 1.
- Outside the support the density is 0 (`ln_pdf` is `−∞`), `cdf` is 0 and `sf` is 1. The least value `xₘ` of a Pareto distribution belongs to its support, with the density `α/xₘ`. The density of a Weibull distribution at 0 is `∞` for `k < 1`, `1/λ` for `k = 1` and 0 for `k > 1`.
- `quantile(0)` and `quantile(1)` are the ends of the support (`0` or `xₘ` and `∞`, or `−∞` and `∞`); a probability outside `[0, 1]` and a NaN argument give NaN.

## Examples

```rust
use a::math::stats::{Cauchy, Continuous, Laplace, LogNormal, Logistic, Moments, Pareto, Weibull};

// Incomes whose logarithm is normal: the median is e^μ, the mean e^(μ + σ²/2).
let income = LogNormal::new(0.5_f64, 0.75).unwrap();
assert!((income.quantile(0.5) - 1.6487212707001282).abs() < 1e-15);
assert!((income.mean() - 2.184200810815618).abs() < 1e-15);
assert!((income.cdf(2.0) - 0.6016150059161275).abs() < 1e-15);

// A Cauchy distribution has quartiles and no mean.
let c = Cauchy::new(3.0_f64, 2.0).unwrap();
assert_eq!((c.quantile(0.25), c.quantile(0.5), c.quantile(0.75)), (1.0, 3.0, 5.0));
assert!(c.mean().is_nan());
// Its tail as such, where 1 − cdf is 0.
assert!((Cauchy::<f64>::standard().sf(1e300) - 3.1830988618379065e-301).abs() < 1e-316);

// The logistic and the Laplace distributions, symmetric about their location.
let l = Logistic::new(1.0_f64, 2.0).unwrap();
assert_eq!((l.cdf(1.0), l.pdf(1.0)), (0.5, 0.125));
assert_eq!(l.sf(3.0), l.cdf(-1.0));
let d = Laplace::new(1.0_f64, 2.0).unwrap();
assert_eq!((d.mean(), d.variance(), d.kurtosis()), (1.0, 8.0, 3.0));
assert!((d.isf(1e-300) - (1.0 + 2.0 * 690.0823807176538)).abs() < 1e-11);

// A power law above 1: moments up to the order of the shape.
let p = Pareto::new(1.0_f64, 3.0).unwrap();
assert_eq!((p.sf(2.0), p.cdf(2.0), p.pdf(2.0)), (0.125, 0.875, 0.1875));
assert_eq!((p.mean(), p.variance()), (1.5, 0.75));
assert_eq!(p.skewness(), f64::INFINITY);

// Times to failure with a rising rate.
let w = Weibull::new(2.0_f64, 3.0).unwrap();
assert!((w.sf(3.0) - 0.36787944117144233).abs() < 1e-16);
assert!((w.quantile(0.5) - 2.4976638334730934).abs() < 1e-15);
assert!((w.mean() - 2.658680776358274).abs() < 1e-15);
assert!((w.isf(1e-300) - 78.84782654635399).abs() < 1e-13);
```

## Accuracy

The bounds, and in brackets the largest error measured on the reference data and on a harness of 25 times as many cases (`f64` / `f32`), in ulps:

| Distribution | `pdf` | `ln_pdf` | `cdf` | `sf` | `quantile` | `isf` |
| --- | --- | --- | --- | --- | --- | --- |
| `LogNormal` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 1.1 [1.02 / 0.50] | 1.1 [1.02 / 0.50] | 1.5 κ [1.05 / 0.50] | 1.5 κ [1.13 / 0.50] |
| `Cauchy` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Logistic` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Laplace` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Pareto` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |
| `Weibull` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] |

- The distribution functions of `LogNormal` are the standard normal's at `(ln x − μ)/σ`, with the bound of `Normal`.
- A log-normal quantile is `e^(μ + σz)` with `z` from the inverse error function, an `f64`: its rounding reaches the result `|σz|` times, and the bound is in units of `κ = max(1, |σz|)` ulps (`|σz| = |ln x − μ|` for the quantile `x`). The sum `μ + σz` is exact to a double-double, so that a `μ` that cancels against `σz` adds nothing.
- Every other function here is rounded once from a double-double value, and the inverses are too: a location that cancels against the scaled quantile (`μ + s·logit p` near 0) costs nothing, up to a cancellation of `2⁴⁰`.
- The moments and the entropy are within 0.51 ulps (measured 0.50 / 0.50): all of them, the skewness and the excess kurtosis of `Weibull` included, whose terms cancel to the third and the fourth power of `1/k`.
- The bounds hold for the parameters and arguments of the data: scales from `10⁻¹⁵⁰` to `10¹⁵⁰` (`10⁻³⁰⁰` to `10³⁰⁰` for `Pareto` and `Weibull`), shapes from `10⁻³` to `10¹²` (`Pareto`) and from `10⁻²` to `10⁹` (`Weibull`; its moments to `10¹⁵⁰`), `σ` from `10⁻⁶` to `10³` (the moments of `LogNormal` from `10⁻²⁰⁰`), both tails down to the least positive float and arguments beside the ends of a support. The `f32` ranges are those that fit the type.
- One limit is known. The functions of `LogNormal` take `ln x` to `2⁻¹⁰⁰` absolute. For `μ ≠ 0` and a `σ` below about `10⁻¹²` that is no longer enough for the far tails, where `(ln x − μ)/σ` then carries a relative error of `2⁻¹⁰⁰/(σ|z|)` into a function whose condition is `z²`. (For `μ = 0` the logarithm is accurate relative to its value beside 1, and there is no such limit.)

The bounds are enforced by `cargo test --test math -- stats::families_a` on `lib/tests/math/stats/data`, made by `gen_a.py` there with mpmath at 256 bits and more: 15,290 reference values in `f64` and 15,286 in `f32`.

## Methods

No function here calls the platform's `exp`, `ln`, `pow`, `tan` or `atan`: they are built on the double-double kernels of `a::math::special` and on a few of their own (`stats/kernel_a.rs`), so the bounds do not rest on a C library and the tests pass under Miri, which perturbs the platform's functions. The kernels:

- `ln x`, `ln(1 + q)` and `ln(x/s)` as double-doubles accurate *relative to their value* beside 1 (`2 atanh(q/(2 + q))` by its series for `|q| ≤ 1/16`, from the exact difference `x − s`), and to `2⁻¹⁰⁰` absolute beyond;
- `atan` on `[0, 1]` (a table of `atan(k/16)` and the series of the reduced argument) and `sin(πt)`, `cos(πt)` on `|t| ≤ 1/4` (their series in `(πt)²`), each to about `2⁻¹⁰⁰` of its value;
- a double-double with a separate exponent, for quotients such as `γ/(x − x₀)` whose value or whose intermediate results leave the range, rounded once to an `f64` also where the result is subnormal;
- `ln Γ(1 + x)` to about `2⁻⁹⁸` (the recurrence up to 32, then Stirling's series with twelve terms), for the moments of `Weibull`.

**LogNormal.** `z = (ln x − μ)/σ` is a double-double, and the functions are those of `Normal` at `z`: `Φ(z)` and `Φ(−z)`, and the density as `exp(−z²/2 − ln σ − ln x − ln√(2π))`, the exponent summed in double-double and the exponential taken once. The quantile is `exp(μ + σz)` of the double-double sum, with `z = Φ⁻¹(p)`. The moments are exponentials of double-double sums too; the variance is `exp(2μ + σ² + ln(e^(σ²) − 1))`, and the skewness and the kurtosis are polynomials with positive terms of `y = e^(σ²) − 1`, `(y + 3)√y` and `y⁴ + 6y³ + 15y² + 16y`, with `y` from the series of `expm1` for a small `σ²` (the textbook `e^(4σ²) + 2e^(3σ²) + 3e^(2σ²) − 6` cancels there).

**Cauchy.** `z` is kept with its exponent. The upper tail is `atan(1/z)/π` for `z ≥ 1`, `1/2 − atan(z)/π` for `0 ≤ z < 1`, and the complement of the tail at `−z` below 0; from `|z| = 2⁶⁰` it is `γ/(π(x − x₀))`, a quotient formed with its exponent and rounded once, so that the tail of a scale of `10⁻³⁰⁰` at `10¹⁵` is the subnormal it should be. `cdf(x)` is the upper tail at `−z`, so `sf(x)` and `cdf(2x₀ − x)` agree to the bit. The density is `exp(−ln π − ln γ − ln(1 + z²))`. The quantile is `x₀ + γ tan(π(p − 1/2))`: `sin/cos` of the exact `p − 1/2` in the middle half, `−cot(πp)` and `cot(π(1 − p))` from the exact distance to the nearer end outside it, and `1/(πp)` with its exponent below `10⁻¹⁸`; the product with `γ` and the sum with `x₀` are in double-double.

**Logistic.** With `a = −|z|` and `l = ln(1 + e^a)`, the smaller tail is `exp(a − l)` and the larger one `exp(−l)`: neither is a complement of the other, and the smaller one holds down to the subnormals. The density is `exp(a − 2l − ln s)`. The quantile is `μ + s·logit(p)`, the logit as `ln p − ln(1 − p)` below `1/3`, mirrored above `2/3`, and `ln(1 + (2p − 1)/(1 − p))` between, where `2p − 1` is exact: it is accurate relative to its value at `p = 1/2`.

**Laplace.** The smaller tail is `exp(−|z| − ln 2)` and the larger one `−expm1(−|z| − ln 2)`. The quantile is `μ + b ln(2p)` up to `1/2` and `μ − b ln(2(1 − p))` above, the logarithm of `1 + (2p − 1)` from `p = 1/4`.

**Pareto.** `L = ln(x/xₘ)` is accurate relative to its value beside `xₘ`, since a large shape multiplies it: `sf = exp(−αL)`, `cdf = −expm1(−αL)` and the density is `exp(ln α − ln x − αL)`. The quantile is `exp(ln xₘ − ln(1 − p)/α)`, with `ln(1 − p)` from `−p` itself below `1/2`. The moments are quotients of the exact differences `α − 1`, …, `α − 4`, formed with a separate exponent where `xₘ²` would leave the range.

**Weibull.** With `w = k ln(x/λ)` and `t = e^w = (x/λ)^k` in double-double, `sf = exp(−t)` and `cdf = −expm1(−t)` (below `t = 2⁻¹⁰⁸` the lower tail is `exp(w)`, rounded once down to the subnormals), and the density is `exp(ln k − ln x + w − t)`. The quantile is `exp(ln λ + ln(−ln(1 − p))/k)`, the inner logarithm accurate relative to its value where `−ln(1 − p)` is beside 1, since a small shape divides it. The moments are those of `Γₙ = Γ(1 + n/k)`. With `A`, `B`, `C` the differences `ln Γₙ − n ln Γ₁` for `n = 2, 3, 4`:

- the mean is `exp(ln λ + ln Γ₁)` and the variance `exp(2 ln λ + 2 ln Γ₁ + ln(e^A − 1))`;
- for `k ≥ 4` the skewness is `(expm1(B) − 3 expm1(A))/expm1(A)^(3/2)` and the excess kurtosis `(expm1(C) − 4 expm1(B) + 6 expm1(A))/expm1(A)² − 3`, each `expm1` to `2⁻¹⁰⁰` of its value by its series, which leaves the cancellation of the numerators (to `1/k³` and `1/k⁴`) well inside a double-double;
- for `k < 4` the same over `e^B` and `e^C`, whose exponentials are at most 1 and do not overflow where `Γ₄` does;
- for `k ≥ 64` the variance over `1/k²`, the skewness and the excess kurtosis are their power series in `1/k` (20 terms each, from `ln Γ(1 + x) = −γx + Σ ζ(n)(−x)ⁿ/n`), which tend to those of the Gumbel distribution: `π²/6`, `−1.1395…` and `2.4`;
- for `k < 10⁻³` every moment is beyond the range of an `f64` whatever the scale, and is `∞`.

## Moments that do not exist

| Distribution | Mean | Variance | Skewness | Excess kurtosis | Entropy |
| --- | --- | --- | --- | --- | --- |
| `LogNormal` | `e^(μ + σ²/2)` | `(e^(σ²) − 1) e^(2μ + σ²)` | `(e^(σ²) + 2)√(e^(σ²) − 1)` | `e^(4σ²) + 2e^(3σ²) + 3e^(2σ²) − 6` | `μ + ln(σ√(2πe))` |
| `Cauchy` | NaN | NaN | NaN | NaN | `ln(4πγ)` |
| `Logistic` | `μ` | `s²π²/3` | 0 | `6/5` | `ln s + 2` |
| `Laplace` | `μ` | `2b²` | 0 | 3 | `1 + ln(2b)` |
| `Pareto` | `α xₘ/(α − 1)`, `α > 1` | `xₘ² α/((α − 1)²(α − 2))`, `α > 2` | `2(1 + α)/(α − 3) · √((α − 2)/α)`, `α > 3` | `6(α³ + α² − 6α − 2)/(α(α − 3)(α − 4))`, `α > 4` | `ln(xₘ/α) + 1 + 1/α` |
| `Weibull` | `λ Γ₁` | `λ²(Γ₂ − Γ₁²)` | `(Γ₃ − 3Γ₁Γ₂ + 2Γ₁³)/(Γ₂ − Γ₁²)^(3/2)` | `(Γ₄ − 4Γ₁Γ₃ + 6Γ₁²Γ₂ − 3Γ₁⁴)/(Γ₂ − Γ₁²)² − 3` | `γ(1 − 1/k) + ln(λ/k) + 1` |

- The integrals of a Cauchy distribution's moments do not converge: each moment is NaN, `std_dev` too.
- A Pareto distribution has the moments of an order below its shape. The mean is `∞` for `α ≤ 1` and the variance for `α ≤ 2`. The skewness is `∞` for `2 < α ≤ 3` and the kurtosis for `2 < α ≤ 4`, where the variance is finite and the third or fourth moment is not; both are NaN for `α ≤ 2`, where the variance they are measured by is not finite.
- A moment beyond the range of the float type is `∞` (a log-normal variance from `μ + σ² ≈ 355`, the moments of a Weibull distribution of a small shape). `std_dev` is computed as such and may be finite where the variance is not.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| The functions and the moments of each distribution | mpmath at 256 bits and more (the moments of `Weibull` with ten more bits for each binary digit of `k`) | the bounds above, in both float types: both tails to the least positive float, arguments beside the ends of a support and beside the centre, scales and shapes over the ranges above |
| Special values | – | NaN and infinite arguments, the ends of each support, the density of `Weibull` at 0 by its shape, probabilities 0, 1 and outside `[0, 1]`, parameters that are not allowed |
| The ends of the range | – | no NaN, densities and tails within their bounds and `cdf + sf = 1` for every pair of parameters and every argument from `5·10⁻³²⁴` to `1.8·10³⁰⁸` |
| Tails | mpmath | values at arguments where the other tail is 0 or 1 and where a quotient or a power leaves the range, down to subnormal results |
| Identities | – | `cdf(quantile(p)) = p` and `sf(isf(p)) = p` relative to `p` down to `10⁻³⁰⁰`; medians, quartiles and the symmetry of `Cauchy`, `Logistic` and `Laplace` to the bit; `std_dev² = variance`; an `f32` result is the `f64` one rounded once |
| No dependence on the platform's functions | Miri | the tests of this section on a sample of the data |
