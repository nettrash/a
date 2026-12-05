[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Discrete distributions of counts

`a::math::stats` has six distributions on the integers beside `Poisson`: `Bernoulli`, `Binomial`, `Geometric`, `NegativeBinomial`, `Hypergeometric` and `DiscreteUniform`, each with `Discrete<T>` (`pmf`, `ln_pmf`, `cdf`, `sf`, `quantile`, `isf`) and `Moments<T>` (`mean`, `variance`, `std_dev`, `skewness`, `kurtosis`, `entropy`), for `T` of `f32` and `f64`.

| Distribution | Parameters | Support | Probability of `k` |
| --- | --- | --- | --- |
| `Bernoulli::new(p)` | `0 ≤ p ≤ 1` | `0, 1` | `p` for 1, `1 − p` for 0 |
| `Binomial::new(n, p)` | `n ≤ 2⁵³` trials, `0 ≤ p ≤ 1` | `0 … n` | `C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ` |
| `Geometric::new(p)` | `0 < p ≤ 1` | `0, 1, 2, …` | `p (1 − p)ᵏ` |
| `NegativeBinomial::new(r, p)` | real `r > 0`, `0 < p ≤ 1` | `0, 1, 2, …` | `Γ(k + r)/(k! Γ(r)) pʳ (1 − p)ᵏ` |
| `Hypergeometric::<T>::new(N, K, n)` | a population of `N ≤ 2⁵³`, `K ≤ N` successes in it, `n ≤ N` draws | `max(0, n + K − N) … min(n, K)` | `C(K, k) C(N − K, n − k)/C(N, n)` |
| `DiscreteUniform::<T>::new(a, b)` | integers `a ≤ b` of an `i64` | `a … b` | `1/(b − a + 1)` |

- **The geometric convention.** `Geometric` counts the failures before the first success, so its support starts at 0 and its mean is `(1 − p)/p`. The number of trials up to and including the first success is one more. `NegativeBinomial` likewise counts the failures before the `r`-th success, and `r` may be any positive real; `NegativeBinomial::new(1.0, p)` is `Geometric::new(p)`.
- **The float type.** `T` is the type of the probabilities and of the real parameters, and comes from them: `Binomial::new(10, 0.5_f64)`. `Hypergeometric` and `DiscreteUniform` have integer parameters only, so their `T` is named (`Hypergeometric::<f64>::new(50, 5, 10)`) or comes from the use of a result (`let p: f32 = die.cdf(2)`).
- **A distribution is defined by `p`.** `1 − p` is not rounded: it is the exact double-double difference, and every function is that of the float `p` given, for a `p` down to the least positive float and up to the last float below 1.
- **A single point.** With all the probability at one point (`p` of 0 or 1, `n = 0`, `K` or `n` of 0 or `N`, `a = b`) the functions are exact, the variance and the entropy are 0, and the skewness and the kurtosis are NaN.
- **Quantiles.** `quantile(p)` is the least `k` with `cdf(k) ≥ p` and `isf(q)` the least `k` with `sf(k) ≤ q`, for the values `cdf` and `sf` return in `T`. At `p = 0` (`q = 1`) they are the least value of the support, and at `p = 1` (`q = 0`) the greatest, or `None` on an unbounded support. `None` also for a `p` outside `[0, 1]` and where the answer is beyond an `i64`.
- `k` is an `i64`. `Geometric` takes every `k` exactly; `NegativeBinomial` takes `k` as a float, which is exact up to `2⁵³`.

## Examples

```rust
use a::math::stats::{
    Bernoulli, Binomial, Discrete, DiscreteUniform, Geometric, Hypergeometric, Moments,
    NegativeBinomial,
};

// Ten fair coins.
let b = Binomial::new(10, 0.5_f64).unwrap();
assert!((b.pmf(5) - 0.24609375).abs() < 1e-16);
assert!((b.cdf(5) - 0.623046875).abs() < 1e-15);
assert_eq!((b.quantile(0.5), b.quantile(0.7)), (Some(5), Some(6)));
assert_eq!((b.mean(), b.variance()), (5.0, 2.5));
// A million million trials cost what ten do.
let big = Binomial::new(1_000_000_000_000, 1e-6_f64).unwrap();
assert!((big.pmf(1_000_000) - 3.989424466275172e-4).abs() < 1e-18);
assert_eq!(big.quantile(0.5), Some(1_000_000));

// One trial.
let t = Bernoulli::new(0.25_f64).unwrap();
assert_eq!((t.pmf(0), t.pmf(1)), (0.75, 0.25));

// Failures before the first success, and before the third.
let g = Geometric::new(0.25_f64).unwrap();
assert_eq!((g.pmf(0), g.mean()), (0.25, 3.0));
assert_eq!(g.quantile(0.5), Some(2));
let rare = Geometric::new(1e-12_f64).unwrap();
assert!((rare.sf(1_000_000_000_000) - 0.3678794411708905).abs() < 1e-16);
let nb = NegativeBinomial::new(3.0_f64, 0.5).unwrap();
assert!((nb.pmf(2) - 0.1875).abs() < 1e-16);
assert_eq!((nb.mean(), nb.variance()), (3.0, 6.0));

// Ten draws from 50, of which 5 are marked; the float type is named.
let h = Hypergeometric::<f64>::new(50, 5, 10).unwrap();
assert!((h.pmf(1) - 0.43133719722856767).abs() < 1e-15);
assert!((h.cdf(1) - 0.7418999792331363).abs() < 1e-15);
assert_eq!(h.mean(), 1.0);

// A die.
let die = DiscreteUniform::<f64>::new(1, 6).unwrap();
assert_eq!((die.cdf(3), die.quantile(0.51)), (0.5, Some(4)));
assert_eq!(die.mean(), 3.5);
```

## Accuracy

The bounds, and in brackets the largest error measured on the reference data (`f64` / `f32`), in ulps:

| Distribution | `pmf` | `ln_pmf` | `cdf` | `sf` | `quantile`, `isf` |
| --- | --- | --- | --- | --- | --- |
| `Bernoulli` | 0.5 [0.50 / 0.50] | 0.51 [0.50 / 0.49] | 0.5 [0.50 / 0.50] | exact | exact |
| `Geometric`, `p` from `10⁻³⁰⁰`, `k` to `2⁶²` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | exact |
| `DiscreteUniform`, any `a ≤ b` | 0.51 [0.49 / 0.50] | 0.51 [0.50 / 0.49] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | exact |
| `Binomial`, `n` to `10¹⁰` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 1.5 [0.51 / 0.50] | 1.5 [0.50 / 0.50] | exact |
| `Binomial`, `n` to `2⁵³` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | – | – | – |
| `NegativeBinomial`, `r` from `10⁻⁵`, `r` and `k` to `10⁶`, `p` from `10⁻⁶` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 1.5 [0.66 / 0.50] | 1.5 [0.94 / 0.50] | exact |
| `NegativeBinomial`, `r` from `10⁻³⁰⁰` to `10¹⁸`, `k` to `2⁵³` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | – | – | – |
| `Hypergeometric`, variances to `10⁶` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | exact |
| `Hypergeometric`, `N` to `2⁵³` | 0.51 [0.50 / 0.50] | 0.51 [0.50 / 0.50] | – | – | – |

- `p` runs from `10⁻³⁰⁰` (`10⁻³⁷` in `f32`) to the last float below 1 in every row with a `p`.
- The distribution functions of `Binomial` and `NegativeBinomial` are the regularised incomplete beta functions `beta_inc` and `beta_inc_c` of [`a::math::special`](special.md), whose bound of 1.5 ulps is theirs. Their rows stop where the reference data of the incomplete beta function stop: both of its parameters up to `10¹⁰` about the mean, and up to `10⁶` over the whole range. The functions themselves take every `n`, `r` and `k`, and cost one incomplete beta function whatever `k` is.
- The distribution functions of `Hypergeometric` are sums of probabilities and cost up to about ten standard deviations of terms (see the methods). Their references cost the same in mpmath, so their row stops at a variance of `10⁶`.
- A quantile is exact with respect to the distribution's own `cdf` (or `sf`): the least `k` at which the value that function returns in `T` reaches `p`, found by a search from the Cornish–Fisher estimate (a closed form for `Geometric`, `Bernoulli` and `DiscreteUniform`).
- The moments are within 0.51 ulps. The entropy is within 0.51 ulps where it is a closed form or a sum, and where it is the series (see below) against the sum itself for variances from `2.5·10⁵` to `10⁷`; beyond, the reference is the same series in mpmath.

The bounds are enforced by `cargo test --test math -- stats::families_c` on `lib/tests/math/stats/data`, made by `gen_c.py` there with mpmath at 400 bits and more: 18,281 reference values in `f64` and 18,281 in `f32`. On a harness six times as large (`gen_c.py --big 6`, not in the repository) the largest errors are the same but for the incomplete beta function's: 0.69 and 0.64 for the binomial `cdf` and `sf`, 0.66 and 1.02 for the negative binomial's.

## Methods

All six are computed in `f64` from the double-double kernels of `a::math::special` (logarithm, exponential, `expm1`) and rounded once; none calls the platform's `exp`, `ln`, `expm1`, `log1p` or `pow`.

**Bernoulli, geometric, discrete uniform.** Closed forms. `ln(1 − p)` is `log1p(−p)` from `p` itself below `1/8` and the logarithm of the exact `1 − p` above; `ln p` beside 1 is `log1p` of the exact `−(1 − p)`. The geometric tail is `exp((k + 1) ln(1 − p))` with the product in double-double (and `k + 1` exact for every `i64`), the distribution function `−expm1` of the same, and the entropy `−ln p − (1 − p)(ln(1 − p)/p)`. The discrete uniform counts are exact integers up to `2⁶⁴`, and each quotient is rounded once.

**Binomial.** A probability is in the saddle-point form of Loader ("Fast and accurate computation of binomial probabilities", 2000). With `ln a! = a ln a − a + L(a)`, `L(a) = ln(2πa)/2 + S(a)` and `S` the remainder of Stirling's series,

`ln pmf(k) = L(n) − L(k) − L(n − k) − D(k, np) − D(n − k, n(1 − p))`,

where `D(a, x) = a ln(a/x) + x − a ≥ 0` is the deviance of a count about its expectation. Nothing here is a difference of large terms: `E` is small where the probability is not. Each piece is a double-double:

- `np` is an exact product and `1 − p` an exact difference, so `d = np − k` is exact, and it is the deviation of both counts (`n(1 − p) − (n − k) = −d`).
- `D(a, x) = −a φ(d/a)` with `φ(r) = ln(1 + r) − r` from `r` alone while `|d| < a/8`: by `w = r/(2 + r)`, `φ = −rw + (2/3)w³ + (2/5)w⁵ + …`, the first three terms in double-double, to about `2⁻⁷⁵` of its value. Beyond, `D = d − a ln(x/a)` with the logarithm to `2⁻¹⁰⁰`.
- `S` of an integer below 64 is a table of double-doubles; above, Stirling's series.
- `k = 0` and `k = n` are `n ln(1 − p)` and `n ln p`.

The exponential is taken once, and `ln_pmf` is the same sum without it. The distribution functions are `P(X > k) = I_p(k + 1, n − k)` and `P(X ≤ k)` its complement `beta_inc_c`, each computed as its own tail and both from `p`.

**Negative binomial.** `pmf(k) = r/(r + k)` times the binomial probability of `r` successes in `r + k` trials, in the same form with a real `r`: `(ln r − ln(r + k) − ln 2πk)/2 + S(r + k) − S(r) − S(k) − D(r, (r + k)p) − D(k, (r + k)(1 − p))`. The sum `r + k` is an exact double-double (so `S` and the logarithm take its low part), and the deviation is `kp − r(1 − p)` from exact products. The distribution functions are `P(X ≤ k) = I_p(r, k + 1)` and its complement.

**Hypergeometric.** The probability is a ratio of nine factorials: those of the four margins `K`, `N − K`, `n`, `N − n` over that of `N` and of the four cells `k`, `K − k`, `n − k`, `N − K − n + k` of the table. In Loader's form it is the `L` of the margins, less `L(N)` and the `L` of the cells, less the deviances of the four cells about their expectations (`Kn/N` and so on). All four deviations are `±(Kn − kN)/N`, an exact integer over `N`. A cell of 0 has `L = 0` and its expectation for a deviance; then the cells beside it are their margins and cancel exactly, and what is left is `ln(1 + (N − r)(N − c)/(N o))/2` of the two other margins `r`, `c` and the opposite cell `o`, computed as a `log1p`, so that a probability beside 1 keeps its logarithm.

The distribution functions are sums. From one probability, the ratios of neighbours (`(K − k)(n − k)/((k + 1)(N − K − n + k + 1))` upwards), each an exact product over an exact product in double-double, give the tail on the side of `k` away from the mode; the terms fall, and the sum stops at the end of the support or where what is left, bounded by the geometric series of the last ratio, is below `2⁻⁶⁴` of it. The result is `exp(ln pmf + ln sum)`, rounded once, and the other tail is `−expm1` of the same logarithm. **Cost:** one probability and at most about `10σ` terms (`σ` the standard deviation, at most `√N/4`), some nanoseconds each, with no cap: measured on an Apple M-series core, 0.1 ms at `σ = 500`, 1 ms at `σ = 1.6·10⁴`, 32 ms at `σ = 5·10⁵` and 1 s at `σ = 1.6·10⁷` (a population of `4·10¹⁵` with `K` and `n` both `N/2`). A quantile costs a handful of distribution functions.

**Moments and entropy.** The moments are their closed forms in double-double (the hypergeometric kurtosis with its integer factor `N(N + 1) − 6K(N − K) − 6n(N − n)` exact). The entropy of `Binomial`, `NegativeBinomial` and `Hypergeometric` is

- the sum `−Σ p ln p` itself, from the ratios of neighbouring probabilities alone: with the weights `w = p(k)/p(mode)`, `W = Σ w` and `U = Σ w ln w` in double-double, it is `ln W − U/W`, summed outwards from the mode to `ln w < −60`. No probability is computed and none is rounded;
- from a variance of `2.5·10⁵` (with `max(γ₁², |γ₂|) ≤ 4·10⁻⁶`), the Edgeworth series `ln(2πe σ²)/2 − γ₁²/12 − γ₂²/48 − 7γ₁⁴/48 + γ₁²γ₂/8` of the skewness `γ₁` and the excess kurtosis `γ₂`. Its next terms are of the third order in `1/σ²` (`19/(360λ³)` for a Poisson distribution, whose series this is to the second order), below `10⁻¹⁷` here.

**Not computed.** The entropy of `NegativeBinomial` is NaN where neither applies: where the sum would have more than `2²⁴` terms (about `12σ + 70/p` of them), and `r` is below the `1.5·10⁶` or so that the series needs. That is a small `p` beside a small or moderate `r`, such as `r = 3`, `p = 10⁻⁸`. (`Geometric`, `r = 1`, has its closed form.)

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| The functions of each distribution | mpmath at 400 bits and more: probabilities from `loggamma`, the tails as sums of probabilities by exact ratios (the smaller tail summed, the other its complement), the negative binomial's as the incomplete beta function by its continued fraction, checked against the sums; the hypergeometric also against exact rational arithmetic for `N ≤ 3000` (probabilities) and `N ≤ 300` (sums and moments) | the bounds above: `n` and `N` to `2⁵³`, `p` from `10⁻³⁰⁰` to the last float below 1, `r` from `10⁻³⁰⁰` to `10¹⁸`, both tails down to the least positive float |
| The entropy | the sum `−Σ p ln p` in mpmath | 0.51 ulps, the series included for variances to `10⁷` |
| Special values | – | the parameters each constructor refuses, `k` outside the support and at the ends of an `i64`, distributions of a single point, the whole range of an `i64` for `DiscreteUniform` |
| Quantiles | the definition | `cdf(k) ≥ p > cdf(k − 1)` and `sf(k) ≤ q < sf(k − 1)` for `p` from `5·10⁻³²⁴` to `1 − 10⁻¹⁰`, in both float types, for `n` to `4·10¹²` and populations to `4·10⁹`; the ends and the refusals |
| Identities | – | the running sum of the probabilities against `cdf` and `sf`; `cdf + sf = 1`; `Binomial(1, p)` against `Bernoulli`, `NegativeBinomial(1, p)` against `Geometric`; successes and failures exchanged in `Binomial` to the bit; draws and successes exchanged in `Hypergeometric` |
