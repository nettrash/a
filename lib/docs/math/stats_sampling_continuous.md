[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Sampling from the continuous distributions

Every continuous distribution of [`a::math::stats`](stats.md) implements `Sample`: `sample(&mut rng)` is one draw and `fill(&mut rng, &mut [..])` many, from any generator of [`a::math::random`](random.md) or of the caller's own. The draws of a seed are the same bits on every platform.

| Distribution | Method | Words of the generator a draw (measured mean) |
| --- | --- | --- |
| `Normal` | the ziggurat of 256 layers, with the exact tail | 1 for 98.5% of the trials; 1.022 |
| `Exponential` | the ziggurat of 256 layers, with the exact tail | 1 for 97.7% of the trials; 1.034 |
| `Gamma` | Marsaglia and Tsang for a shape of 1 and more; below 1 a variate of shape `α + 1` times `e^(−E/α)`, `E` exponential | 2.02 to 2.12 (shape 100 to 1); 3.11 at shape ½ |
| `ChiSquared` | twice a gamma variate of shape `k/2` | as `Gamma`: 2.08 at `k = 3` |
| `Beta` | `x/(x + y)` of two gamma variates; through `ln(x/y)` with a shape below 1 | 4.10 at (2, 3); 6.22 at (½, ½) |
| `StudentT` | `z/√(g/h)`, `z` normal and `g` a gamma variate of shape `h = ν/2` | 3.10 at `ν = 3` |
| `FisherF` | `(x/h₁)/(y/h₂)` of gamma variates of shapes `h₁ = d₁/2`, `h₂ = d₂/2` | 4.17 at (5, 2) |
| `LogNormal` | `e^(μ + σz)`, `z` normal | as `Normal` |
| `Cauchy` | `x₀ + γ z₁/z₂`, the quotient of two normal draws | 2.045 |
| `Logistic` | inversion: `μ + s ln(u/(1 − u))`, `u` in the open `(0, 1)` | 1, always |
| `Laplace` | `μ ± bE`, `E` exponential, the sign from a spare bit of the same word | as `Exponential` |
| `Pareto` | inversion with the logarithm drawn as such: `xₘ e^(E/α)` | as `Exponential` |
| `Weibull` | inversion with the logarithm drawn as such: `λ E^(1/k)` | as `Exponential` |

(`Uniform` is `a + u(b − a)` of one word, on the [main page](stats.md).)

- The number of words a draw takes is part of the stream. For the rejection methods it depends on the draw: the table has the means over 200,000 draws.
- A sampler takes the words of `Rng::next_u64` only. A generator that replaces `f64` or `open_f64` gives the same draws.
- `fill` is the default of the trait, the draws of `sample` in order: no sampler here has a batch form that would give the same values faster.
- The draws are computed in `f64`. An `f32` draw is the `f64` draw of the same parameters rounded once, and takes the same words.

## Examples

```rust
use a::math::random::{Pcg64, Xoshiro256};
use a::math::stats::{Beta, Continuous, Gamma, Moments, Normal, Sample, StudentT};

// One draw, and the same one again from the same seed.
let iq = Normal::new(100.0_f64, 15.0).unwrap();
let x = iq.sample(&mut Xoshiro256::new(7));
assert_eq!(iq.sample(&mut Xoshiro256::new(7)), x);

// Many draws: their mean is near the distribution's.
let mut rng = Xoshiro256::new(42);
let mut draws = [0.0_f64; 10_000];
iq.fill(&mut rng, &mut draws);
let mean = draws.iter().sum::<f64>() / 1e4;
assert!((mean - iq.mean()).abs() < 5.0 * iq.std_dev() / 100.0);

// Any generator, and both float types.
let g = Gamma::new(2.5_f32, 4.0).unwrap();
let y: f32 = g.sample(&mut Pcg64::new(1));
assert!(y > 0.0);

// A beta draw is in [0, 1], and about cdf(1/2) of the draws are below 1/2.
let b = Beta::new(0.5_f64, 2.0).unwrap();
let below = (0..10_000).filter(|_| b.sample(&mut rng) < 0.5).count();
assert!((below as f64 / 1e4 - b.cdf(0.5)).abs() < 0.03);

// Heavy tails: Student's t of one degree of freedom is the Cauchy distribution.
let t = StudentT::new(1.0_f64).unwrap();
assert!(t.sample(&mut rng).is_finite());
```

## The same stream on every platform

The trait promises that the draws of a seed are the same everywhere. A sampler compares floats to keep or drop a trial, and one comparison that falls the other way on another machine changes every draw after it, so the promise is a constraint on every operation of a sampler, the last bit included. The samplers keep it by construction:

- **Integers and exact conversions for the uniforms.** A word gives a layer (8 bits), a sign (1 bit) and a uniform number on a grid of `2⁻⁵³` (52 or 53 bits), all by shifts and an exact conversion.
- **Only the operations that IEEE 754 fixes to the bit**: `+`, `−`, `×`, `÷`, the square root, comparisons. Each is correctly rounded on every platform, and the samplers write every product and sum apart: there is no `mul_add`, and Rust does not fuse `a * b + c` on its own.
- **No function of the platform.** `exp`, `ln` and `powf` of the standard library call the C library, and C libraries differ in the last bit. The samplers have their own `exp` and `ln` (`stats/sampler_c.rs`): an argument reduction with `ln 2` in two parts and a polynomial in plain arithmetic (the series of `e^r` to `r¹³`; `2 atanh(s)` to `s²³`). They are within one unit in the last place of the true value (0.92 and 0.81 ulps at most, measured against mpmath on 400,000 arguments each, subnormal results apart), which a sampler does not need, and the same bits everywhere, which it does.
- **Not the double-double kernels of the rest of the module.** `a::math::special` forms its exact products with a fused multiply-add where the processor has one and by Dekker's method elsewhere, and its lesser terms likewise: the last bit of such a kernel may differ between an aarch64 and a baseline x86-64 build. That is inside the error bounds of the distribution functions and would not be inside a promise of identical draws, so no sampler calls them.
- **Tables as constants.** The ziggurats' tables are decimal literals in the source, made by `gen_d1.py` with mpmath at 320 bits; nothing is computed when the program starts.

How it is proved:

- `lib/tests/math/stats/data/gen_d1.py` has a **second implementation of every sampler, in Python**, whose floats are the same IEEE doubles: the generator, the ziggurats, `exp`, `ln`, the gamma variate and each distribution's transform, the same operations in the same order. It writes the known answers, `sampling_continuous_kat.txt`; the library did not make them.
- The answers: the first 24 draws of two seeds for 58 sets of parameters over the 13 distributions, as bits, in `f64` and in `f32`; 25 runs on **given words that force a branch** (the tail of each ziggurat, a wedge kept and one dropped, a gamma trial with `1 + cx ≤ 0`, one dropped and one kept by the logarithm, the ends of the uniform grid); 34 sets of parameters at the ends of the `f64` range (shapes of `5·10⁻³²⁴` and `1.7·10³⁰⁸`); and digests of the first 250 and 50,000 draws of every set (250 only at the ends of the range), with the number of words taken. The file ends with the count of each branch that its making went through, and none is 0: 28,035 wedge trials of the normal ziggurat kept and 21,445 dropped, 892 draws from its tail and 78 trials dropped there, 763 from the exponential's, 7,551 gamma trials with `1 + cx ≤ 0`, 64,083 dropped by the logarithm, 16,090 bounds by the series, 128,451 products through the logarithms, 755 pairs of infinite exponents.
- The same answers are asked of every build: the default one on aarch64 (fused multiply-add present), `--cfg a_baseline`, x86-64 in a container, and Miri on the host, on big-endian `s390x` and on 32-bit `i686` (Miri perturbs the platform's `exp` and `ln` on purpose, and executes every float operation by the standard).

## Methods

**The ziggurats** (Marsaglia and Tsang, 2000). The density, without its constant, is covered by 256 layers of equal area: a base, which is a rectangle and the tail beyond `r`, and 255 rectangles above it. The tables are the layers' right ends `X` and the density there `F`; `r` is 3.654152885361009 (normal) and 7.69711747013105 (exponential), which agree with the published values to every digit given. A draw:

1. One word. Bits 0 to 7 are the layer `i`, bit 8 the sign (normal), the 52 high bits a uniform `u` in `(0, 1)`, an odd multiple of `2⁻⁵³`. The layer and `u` share no bit, and the test of a wedge takes a new word: Doornik's corrections of the original, whose single 32-bit word did both.
2. `x = u·X[i]`. If `x < X[i + 1]` the point is under the density whatever its height: `±x` is the draw (98.5% of the trials of the normal ziggurat, 97.7% of the exponential's).
3. In a layer above the base, a second word gives a height `y` between `F[i]` and `F[i + 1]`, and `x` is kept if `y < f(x)`, with the samplers' own `exp`. Otherwise the draw starts again.
4. In the base, `x ≥ r` means the tail, which is sampled exactly. The tail of the exponential distribution is the distribution itself moved by `r`: the draw is `r` more than a new one. The tail of the normal distribution is Marsaglia's: `r + a` for exponential variates `a/r` and `b` (from the exponential ziggurat) with `2b > a²`.

`u` is never 0, so a normal draw is never 0 and an exponential draw is positive.

**Gamma** (Marsaglia and Tsang, "A simple method for generating gamma variables", 2000). For a shape `α ≥ 1`: `d = α − 1/3`, `c = 1/(3√d)`, a normal `x`, `v = (1 + cx)³`, a uniform `u`; `d·v` is kept if `u < 1 − 0.0331x⁴` or `ln u < x²/2 + d(1 − v + ln v)`. More than 95% of the trials are kept. Two details are this library's:

- For `|cx| ≤ 1/32` the bound is summed as `3d(−t⁴/4 + t⁵/5 − …)`, `t = cx`: its terms in `t²` and `t³` cancel against `x²/2` exactly, and the expression as written has no digits left from a shape of about `10¹⁴`. The sampler is right for any shape; at `10³⁰` a draw is the shape itself, since the spread is below the last place.
- For `α < 1` the variate is `g·u^(1/α)` for a variate `g` of shape `α + 1`. The power is taken as `e^(−E/α)` of an exponential variate `E` (its own draw, with an exact tail, where `u` on its grid stops at `2⁻⁵³`), and the product with the scale is formed so that nothing underflows before the end: `g·s·e^t` is the product for `|t| ≤ 700`, the scale's power of two applied last, and `exp(ln g + ln s + t)` beyond. **A draw is 0 only where the variate is below half the least positive float**, and it is 0 there as often as the distribution says: with the probability `(2⁻¹⁰⁷⁵β)^α/Γ(α + 1)`, which is 47% at `α = 10⁻³` and unit rate, and 93% at `10⁻⁴`.

**χ²** is the gamma variate of shape `k/2` and scale 2.

**Beta.** `x/(x + y)` of gamma variates of shapes `a` and `b`, drawn in that order, written `1 − y/(x + y)` where `x ≥ y`: the quotient itself has only half the digits of the distance to 1. With a shape below 1 both logarithms are kept as sums, `ln x = ln g − E/a`, and the draw is `w/(1 + w)` or `1 − w/(1 + w)` for `w = e^(−|ln x − ln y|)`. Two variates that would both underflow never meet as `0/0`, and a draw beside 0 keeps its digits down to the subnormals. For shapes so small that both exponents are infinite (below `10⁻³⁰⁶` or so) the two are compared after a scaling by `2⁻⁶⁰⁰`. A draw may round to 0 or to 1, as often as the distribution has mass within half a unit in the last place of them: for two tiny shapes nearly every draw does, 1 with the probability `a/(a + b)`. (Jöhnk's method answers the same question by rejection; the logarithms answer it without one, and for any pair of shapes.)

**Student's t.** `z/√(g/h)` for a normal `z` and a gamma variate `g` of shape `h = ν/2`, drawn in that order. For `ν < 2` it is `z·exp((ln h − ln g)/2)`, with `ln g` a sum as above: a draw is infinite only where the variate is beyond the range.

**F.** `(x/h₁)/(y/h₂)` of gamma variates of shapes `h₁ = d₁/2` and `h₂ = d₂/2`, drawn in that order; with a shape below 1, `exp(ln x − ln y − ln h₁ + ln h₂)`.

**The rest.**

- `LogNormal`: `e^(μ + σz)` with the samplers' `exp`, within one unit in the last place of the exponential of the rounded sum.
- `Cauchy`: the quotient of two independent standard normal variates is a standard Cauchy variate. It costs a second word and saves a tangent, which the platform would have to supply. Neither normal draw is 0.
- `Logistic`: `u` is an odd multiple of `2⁻⁵³`, so `1 − u` is exact, the quotient is rounded once, and a standard draw is within `±36.8`: the distribution has `2⁻⁵³` beyond on each side.
- `Laplace`: an exponential draw and a sign. The sign is bit 8 of the draw's first word, which the exponential ziggurat does not use, so both tails are exact and a draw takes the words of an exponential one.
- `Pareto` and `Weibull` are inversions, `xₘ u^(−1/α)` and `λ(−ln u)^(1/k)`, in which `−ln u` is drawn as an exponential variate `E` instead of being computed: `xₘ e^(E/α)` and `λ exp(ln(E)/k)`. The upper tails are exact (a uniform on a grid of `2⁻⁵³` stops at `E = 36.7`), and nothing is 0 or infinite because an end of the grid was hit. A Pareto draw is never below `xₘ`.

## An `f32` draw

An `f32` distribution draws in `f64` from its parameters (which are exact in `f64`) and rounds the result once. So the `f32` stream of a seed is the `f64` stream rounded, takes the same words, and is as reproducible; and its distribution is that of the exact variate rounded to the nearest `f32`. Rounding can reach an end of the support that the density does not: an `Exponential<f32>` or `Gamma<f32>` draw below `7·10⁻⁴⁶` is 0, a `Beta<f32>` draw within `3·10⁻⁸` of 1 is 1, a `LogNormal<f32>` draw beyond `3.4·10³⁸` is `∞`. Each happens as often as the distribution has mass there, which for ordinary parameters is never in practice (`e^(−10³⁸)` for the exponential's `∞`) and for extreme ones is the right answer.

## Edge cases

- No draw is NaN, for any parameters a constructor accepts: tested on a grid of parameters from `5·10⁻³²⁴` to `1.7·10³⁰⁸`.
- Every draw is in the closed support: `Beta` in `[0, 1]`, `Pareto` at `xₘ` or above, `Gamma`, `ChiSquared`, `FisherF`, `Weibull`, `LogNormal` and `Exponential` at 0 or above.
- A draw is 0 or `∞` where the variate is beyond the range of the type, and only there: a `Pareto` or `Weibull` distribution of a small shape, a `StudentT` of a small `ν`, a `LogNormal` of a large `σ`, an `Exponential` whose rate is subnormal.
- Where `|t| > 700` in `g·s·e^t` (a gamma variate of a small shape near the least positive float, a Pareto or Weibull draw of a small shape near an end of the range), the draw is the exponential of a sum of logarithms and carries its rounding `|t|` times: about `10⁻¹³` of the draw. A subnormal draw is rounded twice.
- A normal draw is never 0, and its tail has no end but that of the exponential variates of its method.

## Goodness of fit

`cargo test --test math stats::sampling_continuous` draws from fixed seeds and measures each sample against the distribution's own functions:

- the Kolmogorov–Smirnov statistic `√m·D` of the first `m` draws against `cdf`, and the same statistic of all `n` draws at the ends of the bins;
- a χ² statistic on bins of equal probability from `quantile`, with the probability of each bin from `cdf`;
- the counts below the quantiles of `10⁻²` to `10⁻⁵` and above the same upper ones, and beyond chosen arguments (the ends `±r` of the ziggurats, where the tail method takes over), each against `cdf` or `sf`;
- the sample's mean, where the variance is finite, and its variance, where the fourth moment is.

The thresholds are those a correct sampler passes with a probability above `1 − 10⁻⁶` for each statistic: `√n·D < 2.7`, a χ² upper tail above `10⁻⁶`, counts and moments within 5 standard errors. The `f64` run of each distribution has `n = 10⁷`, `m = 200,000` and 1,000 bins; further parameters have `n = 10⁶` and 500 bins, and each `f32` run `n = 400,000` and 200 bins. The whole file takes 20 seconds on four threads.

| Distribution (`f64`, `n = 10⁷`) | `√m·D` | `√n·D` at the bins | χ², 999 degrees of freedom | Its upper tail | Tails, standard errors | Mean | Variance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Normal(0, 1)` | 0.908 | 0.941 | 1065.0 | 0.072 | 2.81 | −1.51 | +0.25 |
| `Exponential(1)` | 0.819 | 1.065 | 992.5 | 0.552 | 2.00 | −0.73 | +0.22 |
| `Gamma(2.5, 4)` | 1.184 | 1.388 | 1028.8 | 0.250 | 1.70 | −1.47 | −0.47 |
| `Gamma(0.5, 1)` | 0.499 | 0.886 | 980.4 | 0.657 | 1.02 | +1.00 | −0.16 |
| `ChiSquared(3)` | 0.801 | 0.902 | 1008.5 | 0.411 | 2.21 | −1.31 | −1.42 |
| `Beta(2, 3)` | 0.876 | 0.563 | 917.7 | 0.968 | 1.52 | −0.37 | −0.87 |
| `Beta(0.5, 0.5)` | 1.135 | 0.932 | 1002.7 | 0.461 | 0.90 | −0.89 | +0.15 |
| `StudentT(3)` | 0.930 | 0.989 | 1012.4 | 0.377 | 2.18 | −0.55 | – |
| `FisherF(5, 2)` | 0.521 | 0.818 | 1012.9 | 0.373 | 3.61 | – | – |
| `LogNormal(0.5, 0.75)` | 0.891 | 0.845 | 1011.6 | 0.384 | 2.60 | +1.23 | +0.92 |
| `Cauchy(3, 2)` | 0.861 | 1.045 | 971.9 | 0.724 | 1.70 | – | – |
| `Logistic(1, 2)` | 1.040 | 0.705 | 1042.3 | 0.166 | 1.57 | −1.03 | −1.63 |
| `Laplace(1, 2)` | 0.845 | 0.674 | 1044.3 | 0.155 | 1.90 | −0.07 | −0.06 |
| `Pareto(1, 3)` | 1.245 | 0.665 | 1033.7 | 0.217 | 1.08 | +0.37 | – |
| `Weibull(2, 3)` | 0.712 | 0.783 | 954.7 | 0.839 | 2.62 | +0.27 | +1.08 |

- The mean and the variance are in standard errors of the sample's; a dash is a moment whose error has no finite measure (the variance of `StudentT(3)`, both for `FisherF(5, 2)` and `Cauchy`).
- "Tails" is the largest deviation among the tail counts of the run, eight and more each. The 3.61 of `FisherF(5, 2)` is its count above the upper quantile of `10⁻⁴` (1,114 for 1,000 expected); over 3.2·10⁸ draws of eight other seeds the same count is 1.41 standard errors from its expectation, and those at `10⁻³`, `10⁻⁵` and `10⁻⁶` within 0.3.
- The normal ziggurat's tail, beyond `±r`, has about 1,290 of the `10⁷` draws on each side: both counts are within the 2.81 standard errors above, as are the counts beyond −5 and 4.5, and the exponential's beyond `r` and `2r − 3` are within its 2.00.

- 72 further runs are in the same tests (30 in `f64` of `10⁶` or 400,000 draws, 42 in `f32`; shapes from 1/32 to `10¹²`, degrees of freedom from 1/8 to 60), within the same thresholds: `√m·D` is 1.77 at most, the χ² upper tail 0.014 at least, a tail count 2.53 standard errors at most, a mean 2.03 and a variance 2.62.
- A gamma distribution of shape `10⁻³`, `10⁻⁴` and `2·10⁻³` (scale `10⁻²⁰⁰`): the draws that are 0 are counted against `(2⁻¹⁰⁷⁵/θ)^α/Γ(α + 1)`, within 0.8 standard errors, and the rest fits the distribution above the least positive float.
- A beta distribution rounds to 1 as often as its upper tail at `1 − 2⁻⁵⁴` says (1.2% of the draws at (7, 1/8), 34% at (0.05, 0.02)), within 1.4 standard errors, and for shapes of `10⁻³¹⁰` a draw is 1 with the probability `a/(a + b)`.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| The ziggurats' tables | mpmath at 320 bits; the published `r` and `v` | every layer has the area `v` to `10⁻¹⁵`; `r` and `v` agree with Doornik's and Marsaglia and Tsang's values |
| The samplers' `exp` and `ln` | mpmath | within 0.92 and 0.81 ulps on 400,000 arguments each; `exp(x) ≥ 1` for `x ≥ 0` |
| Every draw, to the bit | the Python implementation of `gen_d1.py` | 175 runs of first draws and 150 digests, in `f64` and `f32`, with the words taken |
| The same bits on every platform | – | the known answers on aarch64 with and without `--cfg a_baseline`, on x86-64, and under Miri on the host, on `s390x` (big-endian) and on `i686` |
| The distributions | their own `cdf`, `sf`, `quantile` and moments | the statistics above, on `10⁷` draws for each distribution |
| The ends | – | no NaN and every draw in the support on a grid of parameters over the whole range; the atoms at 0 and at 1 counted |
| The trait | – | `fill` is `sample` in order; a trait object and a generator with its own `f64` give the same stream; an `f32` draw is the `f64` one rounded |

## References

- G. Marsaglia and W. W. Tsang, "The ziggurat method for generating random variables", Journal of Statistical Software 5(8), 2000.
- J. A. Doornik, "An improved ziggurat method to generate normal random samples", 2005.
- G. Marsaglia, "Generating a variable from the tail of the normal distribution", Technometrics 6(1), 1964.
- G. Marsaglia and W. W. Tsang, "A simple method for generating gamma variables", ACM Transactions on Mathematical Software 26(3), 2000.
- M. D. Jöhnk, "Erzeugung von betaverteilten und gammaverteilten Zufallszahlen", Metrika 8, 1964.
- L. Devroye, "Non-Uniform Random Variate Generation", Springer, 1986.
