[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Sampling from the discrete distributions

`Bernoulli`, `Binomial`, `Poisson`, `Geometric`, `Hypergeometric` and `DiscreteUniform` have `Sample` with `Value = i64`, for `T` of `f32` and `f64`; `Categorical`, a finite distribution given by its weights, has it with `Value = usize`. Each draws from any generator of [`a::math::random`](random.md), and the draws of a seed are the same on every platform, bit for bit.

| Distribution | Method | Uniform numbers a draw | Holds for |
| --- | --- | --- | --- |
| `Bernoulli` | the comparison `U < p`, exact | 1 word (a second once in `2⁶⁴`) | every `p`, down to the least positive float |
| `Binomial`, `n·min(p, 1 − p) < 10` | inversion (BINV) | 1 | every `n ≤ 2⁵³` |
| `Binomial`, `n·min(p, 1 − p) ≥ 10` | BTPE (Kachitvichyanukul and Schmeiser 1988) | 2 a trial, 1.3 trials | every `n ≤ 2⁵³` |
| `Poisson`, `λ < 10` | inversion | 1 | every `λ > 0` |
| `Poisson`, `λ ≥ 10` | PTRS (Hörmann 1993) | 2 a trial, 1.2 trials | every finite `λ`; `i64::MAX` beyond an `i64` |
| `Geometric` | inversion, `⌊ln U / ln(1 − p)⌋` | 1 | every `p`; `i64::MAX` beyond an `i64` |
| `Hypergeometric`, reduced mean below 10 | inversion (HIN) | 1 | every `N ≤ 2⁵³` |
| `Hypergeometric`, reduced mean from 10 | HRUA (Stadlober 1990) | 2 a trial, 1.5 trials | every `N ≤ 2⁵³` |
| `DiscreteUniform` | `Rng::between` (Lemire 2019) | 1 word (rarely a second) | any `a ≤ b` of an `i64` |
| `Categorical` | alias table (Walker 1977, Vose 1991) | 2 words (rarely a third) | any length |

The trials a draw are those measured on the reference cases below (1.33, 1.17 and 1.49 over 30,000 draws of each). Every method costs the same whatever the size of its parameters: no loop grows with `n`, `λ` or `N` (the inversions take about a mean of steps, and their mean is below 10).

`NegativeBinomial` is not here: it is a Poisson variate whose mean is a gamma variate, and comes with the gamma sampler.

Shuffles and samples without replacement are `Rng::shuffle` and `Rng::sample` of [`a::math::random`](random.md).

## Examples

```rust
use a::math::random::Xoshiro256;
use a::math::stats::{
    Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, Hypergeometric, Poisson, Sample,
};

let mut rng = Xoshiro256::new(2026);

// One draw, and many.
let b = Binomial::new(100, 0.3_f64).unwrap();
let k = b.sample(&mut rng);
assert!((0..=100).contains(&k));
let mut many = [0i64; 1000];
b.fill(&mut rng, &mut many);
let mean = many.iter().sum::<i64>() as f64 / 1e3;
assert!((mean - 30.0).abs() < 1.5);

// The size of the parameters costs nothing.
let big = Binomial::new(1 << 53, 0.5_f64).unwrap();
assert!((big.sample(&mut rng) - (1i64 << 52)).abs() < 1 << 32);
let calls = Poisson::new(1e15_f64).unwrap();
assert!((calls.sample(&mut rng) as f64 - 1e15).abs() < 1e9);
let cards = Hypergeometric::<f64>::new(52, 13, 13).unwrap();
assert!((0..=13).contains(&cards.sample(&mut rng)));

// Failures before the first success; a coin; a die.
assert!(Geometric::new(0.25_f64).unwrap().sample(&mut rng) >= 0);
assert!(Bernoulli::new(0.5_f32).unwrap().sample(&mut rng) <= 1);
assert!((1..=6).contains(&DiscreteUniform::<f64>::new(1, 6).unwrap().sample(&mut rng)));

// Weights: an index of the list, with the odds 1 : 2 : 5.
let colours = ["red", "green", "blue"];
let c = Categorical::new(&[1.0_f64, 2.0, 5.0]).unwrap();
assert_eq!((c.len(), c.pmf(2)), (3, 0.625));
let colour = colours[c.sample(&mut rng)];
assert!(colours.contains(&colour));

// The same seed, the same draws, on every platform.
let first = b.sample(&mut Xoshiro256::new(7));
assert_eq!(b.sample(&mut Xoshiro256::new(7)), first);
```

## The same stream on every platform

A rejection method ends in a comparison such as `ln v ≤ ln f(k) − ln f(m)`. If its two sides were computed to different last bits on two machines, the comparison would sooner or later fall on different sides, and from that draw on the two streams would have nothing in common. The platform's `exp` and `ln` differ between systems, and the double-double kernels of `a::math::special` use a fused multiply-add where the hardware has one and a separate product and sum elsewhere, so neither may decide a draw.

**The design.** A sampler is written in operations whose results are fixed to the bit, and in nothing else:

- integer arithmetic;
- `+`, `−`, `×`, `÷` and `√` of `f64`. IEEE 754 defines each as the exact result rounded once to nearest, every target of Rust computes them so, and the compiler neither reorders them nor fuses a product with a sum. `floor`, `abs` and the conversions between integers and floats are exact;
- the samplers' own `ln`, `ln1p`, `φ(r) = ln(1 + r) − r`, `exp` and Stirling's remainder (in `sampler_d.rs`), which are made of those operations alone: a reduction of the argument by the bits of the float, and a polynomial by Horner's rule. Their constants are literals;
- one exact product, the binomial's `(n + 1)p`, by Dekker's algorithm on Veltkamp's halves. It is error-free, so it gives what a fused multiply-add would give, and it uses none.

No function of the platform's library is called, and none of `a::math::special`. Every comparison then has one outcome everywhere, whatever the rounding of its two sides is. This is the simple one of the possible designs: there is no guard band around a comparison and no rule for near-ties, because there is nothing to resolve.

**Why it is still the right distribution.** The two sides of a comparison are not exact, but they are close: the samplers' logarithms are within 1.5 ulps and the logarithm of a ratio of probabilities within some `10⁻¹⁵` of its value (see the differences of factorials below). A comparison between a continuous uniform quantity and a threshold that is off by a relative `ε` decides wrongly with a probability of the order of `ε`. So a draw has the probabilities of its distribution to a relative `10⁻¹⁵` or so, far below what any sample can show, and well within the `2⁻⁵³` grid of the uniform numbers themselves.

**The proof.** `lib/tests/math/stats/data/sampling_discrete_kat.txt` holds the first 256 draws of 88 cases. The same file is checked by the default build on aarch64 (where the hardware fuses), with `--cfg a_baseline`, on x86-64 (where nothing is fused), and under Miri on the host, on big-endian s390x and on 32-bit i686. Miri perturbs the last bits of every platform function on purpose; the samplers call none.

## Methods

**Bernoulli.** `U < p` for a uniform real `U` whose binary digits are the generator's words. `p·2⁶⁴ = i + f` with an integer `i` and a fraction `f`, both exact; a word below `i` is a success and one above a failure, and a word equal to `i` leaves the decision to the next word and `f`. The probability of a success is `p` exactly, for a `p` of `10⁻³⁰⁰` too, where a comparison with a float of 53 bits would never succeed. One word a draw, but for one draw in `2⁶⁴`.

**Binomial.** The count is that of the rarer outcome, of the probability `r = min(p, 1 − p)` (`1 − p` is exact from `1/2` on), taken from `n` at the end if that is the failure.

- `nr < 10`: BINV. One uniform number, and a search upwards from 0 through the probabilities `f(k) = f(k − 1)·(r/q)(n − k + 1)/k` from `f(0) = exp(n ln(1 − r))`, the logarithm from `r` itself.
- `nr ≥ 10`: BTPE, the algorithm of the paper: a hat of a triangle (accepted at once: three draws in four on the reference cases), two parallelograms and two exponential tails; a comparison with a product of ratios near the mode (`|y − m| ≤ 20`) and far in the tails; elsewhere the squeeze `|ln v + k²/(2npq)| ≶ ρ(k)` and then the exact test. Three things differ from the paper, so that it holds to `n = 2⁵³`:
  - every abscissa is carried as its distance from the mode `m = ⌊(n + 1)r⌋`, and the variate is `m` plus the floor of a distance, in integers. At `2⁵²` a float has no fraction left for the paper's `⌊x⌋`;
  - `(n + 1)r` is an exact double-double, so that `m` is the mode and the fraction `e = (n + 1)r − m` is known, on which the exact test depends;
  - the exact test is computed as below, not as the paper's sum of four products of logarithms, which at `n = 2⁵³` loses eight digits.

**Poisson.**

- `λ < 10`: inversion from 0, with `f(0) = e^(−λ)` by the samplers' own exponential and `f(k) = f(k − 1)·λ/k`.
- `λ ≥ 10`: PTRS, the transformed rejection of the paper with its constants: `k = ⌊(2a/us + b)u + λ + 0.43⌋`, the quick acceptance `us ≥ 0.07 and v ≤ vr` (four draws in five on the reference cases), the quick rejection, and the test `ln(v α⁻¹/(a/us² + b)) ≤ ln f(k)`. Here `k` is `⌊λ⌋` plus an integer offset computed in floats, so that a draw is an integer of full resolution above `2⁵³` too, and `ln f(k) = k φ((λ − k)/k) − ln(2πk)/2 − S(k)` with `λ − k` from the offset.
- A draw above `i64::MAX` is returned as `i64::MAX`. That takes a mean of about `2⁶³` (at `2⁶³` exactly, half the draws); between `2⁶³` and `2⁶⁴` the trials are made and nearly all the draws are `i64::MAX`; from `2⁶⁴` every draw is, and nothing is drawn from the generator.

`poisson_draw(rng, mean)`, crate-internal, is this for any finite `mean ≥ 0` (0 gives 0 and draws nothing): the negative binomial sampler calls it with a gamma variate.

**Geometric.** `⌊ln U / ln(1 − p)⌋` of one uniform number of the open `(0, 1)`: the number of failures before the first success, from 0, as the type counts. `ln(1 − p)` is `ln1p(−p)` from `p` itself, so a `p` down to the least positive float keeps its scale. The quotient is within `2⁻⁵⁰` of the exact one, so its floor is the exact floor but for one draw in some `10¹⁵/k`; beyond `2⁵³` a draw is the nearest float's integer. A quotient of `2⁶³` or more (which takes a `p` below some `10⁻¹⁷`) is `i64::MAX`.

**Hypergeometric.** By the symmetries the problem is that of `g ≤ m ≤ N/2`: `g` the rarer kind (`min(K, N − K)`), `m` the smaller of the sample and what it leaves (`min(n, N − n)`), and the two exchanged if `g > m`, which leaves the distribution as it is. Its support starts at 0 and its mean is `gm/N`. The draw is mapped back at the end (`m − z` if the successes are the commoner kind, `K − z` if the sample is the larger part).

- `gm < 10N`: HIN, inversion from 0 with `f(k + 1) = f(k)·(g − k)(m − k)/((k + 1)(N − g − m + k + 1))`. The first probability `C(N − m, g)/C(N, g)` is the exponential of three terms of the size of the mean (below), not of four logarithms of factorials near `10¹⁷`.
- `gm ≥ 10N`: HRUA, the ratio of uniforms: `z = ⌊μ + 1/2 + s(Y − 1/2)/X⌋` with `s = 2√(2/e)·√(σ² + 1/2) + 3 − 2√(3/e)`, accepted if `X² ≤ f(z)/f(mode)`, by the two squeezes `X(4 − X) − 3 ≤ T` and `X(X − T) ≥ 1` of `2 ln X` against `T = ln f(z) − ln f(mode)` and then the logarithm. `μ = gm/N` is an exact quotient with a remainder and `z` is `⌊μ⌋` plus an integer offset, as for the binomial. Nothing is taken from 16 standard deviations above the mean on (a probability below `10⁻⁵⁰`).

**Discrete uniform.** `Rng::between(a, b)`: Lemire's method, unbiased, over the whole range of an `i64` too.

**Categorical.** `Categorical::new(&weights)` is `None` for an empty list, a negative, NaN or infinite weight, and a sum that is 0 or not finite. The sum carries its rounding errors (so `pmf(k) = wₖ/Σw` is rounded once), and the table is Vose's: every index is a column of height `1/len`, and one that its own probability does not fill is topped up by one index that has more than its share. A draw is a uniform column (`Rng::below`) and a uniform number against the column's own share. The table is made by single rounded operations in a fixed order (the indices of no weight first, so that none is left to the rounding at the end: an index of weight 0 is never drawn), so it is the same on every platform; its probabilities are those of `pmf` to within `len·2⁻⁵³`. A draw is a `usize`, an index into the caller's list, and the type is not `Discrete`: its values are labels, not counts.

### The differences of logarithms of factorials

The exact tests need `ln f(y) − ln f(m)`, a sum of differences `ln a! − ln b!`. Each logarithm is near `10¹⁷` at a count of `2⁵³`, and their difference of a few units would be lost entirely. With `ln Γ(x) = (x − 1/2) ln x − x + ln √(2π) + S(x)` (`S` Stirling's remainder: a table below 32, seven terms of the series from there) and `ln(x + d) = ln x + ln(1 + d/x)`,

`cell(x, d) = ln Γ(x) − ln Γ(x + d) + d ln x = −(x + d − 1/2) φ(d/x) − d(d − 1/2)/x + S(x) − S(x + d)`,

with `φ(r) = ln(1 + r) − r` computed from `r` alone. For `|d|` small beside `x` the first term is `d²/(2x)` and the second `−d²/x`: both of the size of the result, so nothing large is subtracted, and no term grows with `x`. The terms `d ln x` of the cells of a probability join into one `ln1p` of a quantity whose numerator is an exact small number:

- binomial, `d = y − m`: `cell(m + 1, d) + cell(n − m + 1, −d) − d ln1p((1 − e − r)/((n − m + 1) r))`;
- hypergeometric, with the cells `x₁ = M + 1`, `x₂ = g − M + 1`, `x₃ = m − M + 1`, `x₄ = N − g − m + M + 1` of the mode `M`: `cell(x₁, d) + cell(x₂, −d) + cell(x₃, −d) + cell(x₄, d) − d ln1p((x₁x₄ − x₂x₃)/(x₂x₃))`, the numerator an exact integer;
- the first hypergeometric probability, with `t = N + 1` and `v = N − m + 1`: `cell(v, −g) − cell(t, −g) + g ln1p(−m/t)`;
- Poisson: `ln f(k) = k φ((λ − k)/k) − ln(2πk)/2 − S(k)`.

`gen_d2.py cells` checks these identities in mpmath (to `10⁻¹³²` at 500 bits), and `gen_d2.py kernel` measures the functions themselves in a port, operation for operation, on 200,000 random arguments each: `ln` within 1.25 ulps, `ln1p` 1.41, `exp` 1.06, `S` 1.49, `φ` 8.8 (2.7 below `1/4`), and `cell` within `7·10⁻¹⁶` of the larger of its value and `d²/x`, for `x` to `2⁵³`.

## Edges

- **A single point** draws nothing from the generator: `Bernoulli` and `Binomial` with a `p` of 0 or 1, `Binomial` with `n = 0`, `Geometric` with `p = 1`, `Hypergeometric` with `K` or `n` of 0 or `N`, `DiscreteUniform` with `a = b`. (`Categorical` always draws its two words.)
- **The resolution of an inversion.** An inversion compares one uniform number of 53 bits with sums of probabilities, so it resolves probabilities down to `2⁻⁵³` and no further: a Poisson draw of mean `10⁻²⁰` is always 0. The search stops at the end of the support, or in the far upper tail where a term is below `2⁻⁷⁵`. (`Bernoulli` has no such limit.)
- **Beyond an `i64`.** `Poisson` and `Geometric` return `i64::MAX` for a draw above it, as described.
- **`f32`.** The parameter is taken as the `f64` of the same value: `Binomial::new(n, p)` of an `f32` `p` draws what the `f64` type of `p as f64` does.
- **`fill`** is the default of the trait, the draws of `sample` in order.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| Every draw of 88 cases × 256 draws (in the repository) and × 30,000 draws (2.64 million; `gen_d2.py kat 30000` and the ignored test `known_answers_long`, the file not in the repository) | `gen_d2.py`: a reimplementation in Python that takes every decision from the definition in mpmath at 500 bits. An inversion compares with the sums of the exact probabilities; BTPE, PTRS and HRUA accept by the exact inequality on probabilities from `loggamma`, with none of the squeezes or quick rejections; the logarithms of the exponential tails are mpmath's | every draw equal: each branch of each method (the four regions of BTPE, its products, both sides of its squeeze and its exact test; PTRS's quick acceptance, quick rejection and test; HRUA's two squeezes and test; both inversions; the reflections `p > 1/2`, `K > N/2`, `n > N/2`; the alias table), `n` and `N` to `2⁵³`, `λ` to `10¹⁹` and `10³⁰⁰` |
| The squeezes | the same run | over the 2.64 million draws no squeeze or quick step decided against the exact test (the reference asserts it at each trial) |
| The geometric quotient | mpmath's floor at each draw | within `2⁻⁵⁰` of the exact quotient; the reference's draws are made with a port of the samplers' own logarithms, since beyond `2⁵³` the floor is that of the float quotient |
| The hat of HRUA | `gen_d2.py hats`: `√(f(k)/f(mode))·max(|k − a|, |k + 1 − a|) ≤ s/2` for every `k`, in mpmath | 251 reduced problems from `N = 20` to `2⁵³`, 234,281 points; the least margin is `3·10⁻⁷` of the half-width, at `N = 2⁵³` (the hat is tight in the limit of a large variance) |
| The alias table | exact rational arithmetic in `gen_d2.py` | the table's probabilities within `len·2⁻⁵⁰` of the weights' for each reference case, and 0 for a weight of 0 |
| Goodness of fit | the type's own `pmf` (`cdf` on 64 bins of equal probability where the standard deviation is above 2000; the normal distribution where the type's `cdf` is out of reach) | see below |
| The platforms | the file of known answers | aarch64, `--cfg a_baseline`, x86-64 (Ubuntu, Docker), Miri on the host, on s390x and on i686 |

**Goodness of fit.** `cargo test --test math stats::sampling_discrete` makes 97 fits on `2.9·10⁸` draws with fixed seeds: `4·10⁶` a case (`10⁶` for the hypergeometric inversion and `Categorical`, `5·10⁵` for HRUA below a population of `2⁵³`). It takes about 13 s on four threads in the test profile. Each case is Pearson's χ² of the counts, the bins pooled until each expects 10 draws; a case fails below a p-value of `10⁻⁵`, and its sample mean and variance must be within 5 standard errors of the type's `mean` and `variance`.

| Distribution | Cases |
| --- | --- |
| `Bernoulli` | `p` of 0.25, 0.5, 0.999, `10⁻⁴`, `1/3` |
| `Binomial`, inversion | `(1, 0.3)`, `(1, 0.9)`, `(2, 0.5)`, `(10, 0.5)`, `(19, 0.5)`, `(100, 0.05)`, `(100, 0.95)`, `(2⁴⁰, 5·10⁻¹²)`, `(2⁵³, 10⁻¹⁶)`, `(2⁵³, 1 − 2⁻⁵⁰)` |
| `Binomial`, BTPE | `(20, 0.5)`, `(40, 0.5)`, `(64, 0.2)`, `(1000, 0.3)`, `(1000, 0.7)`, `(1000, 0.01)`, `(1000, 0.99)`, `(5000, 0.002)`, `(10⁵, 0.4)`, `(10⁶, 0.01)`, `(10¹², 10⁻⁶)`, `(2⁴⁰, 0.5)`, `(2⁴⁵, 0.999)`, `(2⁵³, 0.5)`, `(2⁵³, 3·10⁻¹³)`, `(2⁵³ − 1, 0.123456789)` |
| `Poisson`, inversion | `10⁻³`, 0.05, 0.5, 1, 3, 7.5, 9.99 |
| `Poisson`, PTRS | 10, 12.5, 30, 100, `10⁴`, `10⁶`, `10⁹ + 1/4`, `10¹²`, `10¹⁵`; against the normal distribution `2⁵³ + 2`, `10¹⁸`, `4·10¹⁸`, with the share of odd draws |
| `Geometric` | `p` of 0.5, 0.25, 0.01, 0.999, `10⁻⁴`, `10⁻⁹`, `10⁻¹⁵` |
| `Hypergeometric`, inversion | `(50, 5, 10)`, `(52, 13, 13)`, `(20, 10, 10)`, `(40, 19, 19)`, `(7, 3, 4)`, `(1000, 990, 995)`, `(1000, 3, 500)`, `(10¹⁵, 10⁷, 5·10⁸)`, `(2⁵³, 2²⁶, 2²⁸)`, `(2⁵³, 2⁵³ − 3, 2⁵²)` |
| `Hypergeometric`, HRUA | `(44, 22, 22)`, `(100, 40, 50)`, `(200, 21, 100)`, `(1000, 300, 400)`, `(1000, 700, 600)`, `(1000, 300, 600)`, `(1000, 700, 400)`, `(10⁶, 10³, 5·10⁵)`, `(10¹⁵, 4·10¹⁴, 10⁶)`, `(10¹⁵, 2·10⁷, 6·10⁸)`, `(2⁵³, 2³⁰, 2⁵²)`; against the normal distribution `(2⁵³, 2⁵², 2⁵²)` and `(2⁵³ − 2, 2⁵² − 1, 2⁵¹ + 777)` |
| `DiscreteUniform` | `(1, 6)`, `(−3, 3)`, `(0, 1)`, `(−1000, 1000)`, `(0, 2⁴⁰)`, `(i64::MIN, −5)`, the whole of an `i64` |
| `Categorical` | lengths 1 to 5000, weights of 0, weights from `10⁻³¹⁰` to `10³⁰⁰` |

**Result.** All 97 fits pass. Their p-values are spread as those of a true fit are: 7 below 0.05, 30 below 0.25, 56 below 0.5, 77 below 0.75, 4 above 0.95. The two least are 0.0018 (`Binomial(1000, 0.01)`) and 0.0024 (`DiscreteUniform(i64::MIN, −5)`, which is Lemire's method and nothing else); on `4·10⁷` draws from three other seeds these two cases give 0.049, 0.11, 0.96 and 0.059, 0.83, 0.12, so neither statistic grows with the sample, as that of a real misfit would. The largest departure of a sample mean or variance from the type's is 2.4 standard errors, over 81 cases.

## References

- V. Kachitvichyanukul and B. W. Schmeiser, "Binomial random variate generation", Communications of the ACM 31 (1988), 216–222 (BTPE and BINV).
- W. Hörmann, "The transformed rejection method for generating Poisson random variables", Insurance: Mathematics and Economics 12 (1993), 39–45 (PTRS).
- E. Stadlober, "The ratio of uniforms approach for generating discrete random variates", Journal of Computational and Applied Mathematics 31 (1990), 181–189 (HRUA).
- V. Kachitvichyanukul and B. W. Schmeiser, "Computer generation of hypergeometric random variates", Journal of Statistical Computation and Simulation 22 (1985), 127–145 (HIN).
- A. J. Walker, "An efficient method for generating discrete random variables with general distributions", ACM Transactions on Mathematical Software 3 (1977), 253–256.
- M. D. Vose, "A linear algorithm for generating random numbers with a given distribution", IEEE Transactions on Software Engineering 17 (1991), 972–975.
- D. Lemire, "Fast random integer generation in an interval", ACM Transactions on Modeling and Computer Simulation 29 (2019).
- C. Loader, "Fast and accurate computation of binomial probabilities" (2000), for the form of a probability without large terms.
- T. J. Dekker, "A floating-point technique for extending the available precision", Numerische Mathematik 18 (1971), 224–242.
