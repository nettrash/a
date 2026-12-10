[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# The gamma and beta families

Five continuous distributions of [`a::math::stats`](stats.md) built on the incomplete gamma and beta functions of [`a::math::special`](special.md): `Gamma`, `ChiSquared`, `Beta`, `StudentT` and `FisherF`. Each is a small `Copy` struct, generic over `f32` and `f64`, with `Continuous<T>` (`pdf`, `ln_pdf`, `cdf`, `sf`, `quantile`, `isf`) and `Moments<T>` (`mean`, `variance`, `std_dev`, `skewness`, `kurtosis`, `entropy`).

| Distribution | Constructor | Density | Support |
| --- | --- | --- | --- |
| `Gamma` | `new(shape, rate)`, `with_scale(shape, scale)` | `βᵅ xᵅ⁻¹ e^(−βx)/Γ(α)` | `x ≥ 0` |
| `ChiSquared` | `new(k)` | `x^(k/2−1) e^(−x/2)/(2^(k/2) Γ(k/2))` | `x ≥ 0` |
| `Beta` | `new(a, b)` | `xᵃ⁻¹(1 − x)ᵇ⁻¹/B(a, b)` | `0 ≤ x ≤ 1` |
| `StudentT` | `new(nu)` | `(1 + x²/ν)^(−(ν+1)/2)/(√ν B(½, ν/2))` | all `x` |
| `FisherF` | `new(d1, d2)` | `√((d₁x)^d₁ d₂^d₂/(d₁x + d₂)^(d₁+d₂))/(x B(d₁/2, d₂/2))` | `x ≥ 0` |

A constructor returns `None` unless every parameter is positive and finite. The parameters need not be integers: `ChiSquared::new(2.5)` and `StudentT::new(0.3)` are distributions.

These are the central forms. The noncentral χ², t and F come with [#60](https://github.com/nettrash/a/issues/60).

## Examples

```rust
use a::math::stats::{Beta, ChiSquared, Continuous, FisherF, Gamma, Moments, StudentT};

// A gamma distribution by its rate or by its scale.
let g = Gamma::new(3.0_f64, 2.0).unwrap();
let h = Gamma::with_scale(3.0_f64, 0.5).unwrap();
assert_eq!((g.mean(), g.variance()), (1.5, 0.75));
assert_eq!(g.cdf(1.25), h.cdf(1.25));

// The upper tail as such: 1 − cdf is 0 here.
let c = ChiSquared::new(4.0_f64).unwrap();
assert_eq!(1.0 - c.cdf(200.0), 0.0);
assert!(c.sf(200.0) > 0.0 && c.sf(200.0) < 1e-40);
assert!((c.cdf(c.quantile(0.95)) - 0.95).abs() < 1e-15);

// A beta distribution is symmetric under an exchange of its shapes.
let b = Beta::new(2.0_f64, 5.0).unwrap();
let r = Beta::new(5.0_f64, 2.0).unwrap();
assert!((b.cdf(0.25) - r.sf(0.75)).abs() < 1e-16);

// Student's t: a two-sided critical value, and a tail no subtraction reaches.
let t = StudentT::new(10.0_f64).unwrap();
assert!((t.cdf(t.isf(0.025)) - 0.975).abs() < 1e-15);
assert_eq!(t.cdf(-1.5), t.sf(1.5));
assert!(t.sf(1e30) > 0.0);

// F: the mean exists for d₂ > 2 only.
let f = FisherF::new(3.0_f64, 6.0).unwrap();
assert_eq!(f.mean(), 1.5);
assert_eq!(FisherF::new(3.0_f64, 2.0).unwrap().mean(), f64::INFINITY);
assert!(Gamma::new(0.0_f64, 1.0).is_none());
```

## Accuracy

The contract is that of [`stats.md`](stats.md): a function is a function of the floats it is given, its error is bounded in ulps of its result, and the `f32` forms are the `f64` results rounded once. The bounds, and in brackets the largest error measured (`f64` / `f32`) on the reference data of the repository and, for `f64`, on a set ten times as large made by the same generator with another seed, in ulps:

| Distribution | `pdf` | `ln_pdf` | `cdf` | `sf` | `quantile` | `isf` |
| --- | --- | --- | --- | --- | --- | --- |
| `Gamma` | 0.6 [0.54 / 0.50] | 1.0 [0.57 / 0.50] | 1.2 [0.69 / 0.50] | 1.2 [0.83 / 0.50] | 1.5 [1.15 / 0.50] | 1.5 [1.20 / 0.49] |
| `ChiSquared` | 0.6 [0.52 / 0.50] | 1.0 [0.50 / 0.50] | 1.2 [1.00 / 0.50] | 1.2 [0.89 / 0.50] | 0.6 [0.50 / 0.49] | 0.6 [0.50 / 0.50] |
| `Beta` | 0.6 [0.54 / 0.50] | 1.0 [0.78 / 0.50] | 1.5 [1.00 / 0.50] | 1.5 [1.01 / 0.50] | 1.5 κ [0.50 / 0.49] | 1.5 κ [0.65 / 0.47] |
| `StudentT` | 0.6 [0.52 / 0.50] | 1.0 [0.51 / 0.50] | 1.5 [1.31 / 0.50] | 1.5 [1.15 / 0.50] | 1.5 κ [1.07 / 0.50] | 1.5 κ [1.06 / 0.49] |
| `FisherF` | 0.6 [0.54 / 0.50] | 1.0 [1.00 / 0.50] | 1.5 [1.41 / 0.50] | 1.5 [1.13 / 0.50] | 2.5 κ [2.01 / 0.49] | 2.5 κ [2.00 / 0.47] |

- **Ranges.** `pdf` and `ln_pdf` are measured for parameters from `10⁻³⁰` to `10¹⁵` (and to the top of the float range for Student's `ν`); `cdf` and `sf` for parameters from `10⁻³` to `10⁶`, where the references are affordable; `quantile` and `isf` for parameters from `10⁻³` to `10⁵` (a tenth of Student's rows have `ν` from `10⁶` to `10¹⁵`); the moments for parameters from `10⁻³⁰` to `10¹⁵` (`10⁻²⁰` to `10¹²` for `Beta`). The arguments run over the whole support, both tails down to the least positive float of the type, and probabilities down to `10⁻³²⁰` (`10⁻⁴⁴` in `f32`).
- **κ.** The quantiles of `Gamma` and `ChiSquared` are bounded in plain ulps. Those of `Beta`, `StudentT` and `FisherF` are bounded in units of `max(1, κ)` ulps, where `κ = |p/(x f(x))|` is the condition of the quantile in its probability: a probability within half an ulp of 1 fixes the quantile no better than `κ/2` ulps, whatever the method. `κ ≤ 1` over most of the range; it is large where `p` is close to 1 (use `isf` of the small tail there) and for shapes far below 1.
- **`ln_pdf`** is bounded in ulps of the logarithm. Next to a zero of the logarithm (a density close to 1) the bound of 1.0 ulps still holds on the reference data, but the exponent is carried to about `2⁻¹⁰⁰` absolutely, so within `2⁻⁴⁷` of a zero the relative error can exceed it.
- **Subnormal results.** A result below the least normal float is rounded to the subnormal grid, to within 1 ulp of that grid. The one case measured beyond 0.6 ulps in `ln_pdf` is of this kind: `FisherF(2, 16).ln_pdf(5·10⁻³²⁴)` is `−0.0`, the true value being `−5.3·10⁻³²⁴`.
- **Moments.** `mean`, `variance`, `skewness` and `kurtosis` are within 0.51 ulps, each formula evaluated in double-double and rounded once. `entropy` is within 1.0 ulp [0.84 / 0.50]; next to a zero of the entropy the same caveat as for `ln_pdf` applies.
- **Out of the measured ranges** the functions return finite results, but no bound is claimed for: `cdf`, `sf` and the quantiles of `Gamma`, `ChiSquared`, `Beta` and `FisherF` with parameters above `10⁶` (the kernels of `special` are measured to `10⁶`); and parameters at or above `2⁹⁰⁰`, where products of the parameters leave the float range and a logarithmic form of lower accuracy is used. Student's `cdf` and `sf` are measured for `ν` up to the top of the float range, for `|x| ≤ 40` beyond `ν = 10⁶`; from `ν = 2⁴⁴` they use the normal form below.

The bounds are enforced by `cargo test --test math -- stats::families_b` on `lib/tests/math/stats/data`, made by `gen_b.py` there with mpmath at 256 bits or more: 6,139 reference rows in `f64` and 6,114 in `f32`, each with one to four values.

## Methods

Every function is computed in `f64` from the parameters widened exactly, with the badly conditioned intermediates in double-double. None calls the platform's `exp`, `ln`, `powf` or their relatives.

**Gamma.** With `t = βx` (an exact product as a double-double; a double-double quotient `x/θ` for a scale), the density is `D(α, t)·α/x`, where `D(a, t) = tᵃe⁻ᵗ/Γ(a + 1)` is the prefix of the incomplete gamma function in its saddle-point form; the low part of `t` enters to first order, as the factor `1 + (α − t)·t_lo/t`. For `α = 1` the density is `exp(ln β − t)`. Where `t` is below the normal range the logarithm `α ln t − t − lnΓ(α + 1)` is formed instead. The distribution functions are `P(α, t)` and `Q(α, t)` from the kernel of `special` that returns both, with the low part of `t` applied through the derivative `±D·α/t`; the smaller of the two is always computed directly. The quantile is `gamma_p_inv(α, p)/β`, and `isf` is `gamma_q_inv(α, q)/β`, the division (or the product with a scale) rounded once.

**Chi-squared.** `Gamma` with `α = k/2` and `β = 1/2`, both exact, and `t = x/2` exact: the functions are those of `Gamma` without the double-double argument, and the quantile is `2·gamma_p_inv(k/2, p)` with no further rounding.

**Beta.** The incomplete beta function of `special` takes the pair `(x, 1 − x)` in double-double; `1 − x` is an exact double-double for every float `x`. The distribution functions are `I_x(a, b)` and `I_{1−x}(b, a)`, the smaller one computed directly. The density is the function's own power term `xᵃ(1 − x)ᵇ/B(a, b)` with exponents `a − 1` and `b − 1`, in logarithmic form: `ln B` from the double-double `lnΓ` (Stirling's remainder for large shapes, so that the three logarithms do not cancel), and `a ln x + b ln(1 − x)` with logarithms to `2⁻¹⁰⁰`. The quantile is `beta_inc_inv`, which returns the root on the side where it is small, so a quantile next to 1 keeps its distance from 1.

**Student's t.** With `r = x²/ν` in double-double, `ln f = −ln B(½, ν/2) − ½ ln ν − ((ν + 1)/2)·log1p(r)`. The tails are `½ I_{ν/(ν+x²)}(ν/2, ½)`, computed from the ratio `r` itself: the pair `(r/(1 + r), 1/(1 + r))` is formed in double-double, so neither a small `x` nor a large one loses digits to `ν + x²`; `cdf(x)` and `sf(−x)` are the same computation and agree to the bit. Where `r` is below `2⁻⁹⁶⁰` or above `2⁹⁶⁰` the tail is taken from the leading term of the incomplete beta function in logarithmic form. For `ν ≥ 2⁴⁴` the tail is that of a normal deviate `z = √((ν − ½)·log1p(x²/ν))`, the leading term of the expansion of the incomplete beta function in a large first parameter; for `ν ≥ 2⁹⁰⁰`, `z = x`. The quantile inverts the same incomplete beta function for the pair `(w, 1 − w)`, `w = ν/(ν + x²)`, with the smaller of the two exact, and returns `±√(ν(1 − w)/w)`; a `w` below the normal range is found in logarithmic form, so that a quantile of `10²⁰⁰` is as accurate as one of 2.

**F.** With the double-double ratio `r = d₁x/d₂`, the tails are `I_{r/(1+r)}(d₁/2, d₂/2)` and its complement, from the same pair as Student's; the density is the power term of that function divided by `x`, and for `d₁ = 2` it is `exp(−(1 + d₂/2)·log1p(r))`. The quantile is `(d₂/d₁)·(w/v)` for the root pair `(w, v)`, `w + v = 1`, in double-double and rounded once, in logarithmic form where either is below the normal range.

**Moments.** The rational formulas are evaluated in double-double. The entropies are sums of `E_k(z) = lnΓ(z) − (z − k)ψ(z) + z`, which is smooth and of size `½ ln z` for large `z`: for `z ≥ 8` it is Stirling's series for `lnΓ` and for `ψ` combined term by term (14 terms), so that the parts of size `z ln z` never appear; below 8 it is formed from the double-double `lnΓ` and `ψ`.

| Distribution | Entropy |
| --- | --- |
| `Gamma` | `E₁(α) − ln β` |
| `ChiSquared` | `E₁(k/2) + ln 2` |
| `Beta` | `E₁(a) + E₁(b) − E₂(a + b)` |
| `StudentT` | `E₋½(ν/2) − E₀((ν + 1)/2) + ½ + ½ ln(νπ)` |
| `FisherF` | `E₁(d₁/2) + E₋₁(d₂/2) − E₀((d₁ + d₂)/2) + ln(d₂/d₁)` |

## Edge cases

- A NaN argument gives NaN. `quantile` and `isf` are NaN outside `[0, 1]`, and at 0 and 1 they return the ends of the support (`±∞` for Student's t, `∞` for the upper end of `Gamma`, `ChiSquared` and `FisherF`).
- Outside the support the density is 0, `ln_pdf` is `−∞`, and the distribution functions are 0 and 1.
- At an end of the support the density is its limit: `∞` at 0 for a `Gamma` shape below 1, for `k < 2` and for `d₁ < 2`, and at 0 or 1 for a `Beta` shape below 1; the finite value at a shape of exactly 1 (`k = 2`, `d₁ = 2`); 0 above.
- A moment that does not exist is NaN, and one that diverges is `∞`:

| Distribution | `mean` | `variance` | `skewness` | `kurtosis` |
| --- | --- | --- | --- | --- |
| `StudentT` | NaN for `ν ≤ 1` | `∞` for `1 < ν ≤ 2`, NaN for `ν ≤ 1` | NaN for `ν ≤ 3` | `∞` for `2 < ν ≤ 4`, NaN for `ν ≤ 2` |
| `FisherF` | `∞` for `d₂ ≤ 2` | `∞` for `2 < d₂ ≤ 4`, NaN for `d₂ ≤ 2` | `∞` for `4 < d₂ ≤ 6`, NaN for `d₂ ≤ 4` | `∞` for `6 < d₂ ≤ 8`, NaN for `d₂ ≤ 6` |

  The moments of `Gamma`, `ChiSquared` and `Beta` always exist; the entropy exists for every distribution here.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| The functions of each distribution | mpmath at 256 bits or more: the incomplete gamma function by its series and Legendre's continued fraction, the incomplete beta function by its continued fraction on the side where it converges, Student's tails beyond `ν = 10⁶` by the hypergeometric series | the bounds above |
| Quantiles | points chosen first, the probability being the correctly rounded tail there, and the root of that rounded probability then found by Newton's method at 256 bits | the bounds above, with `κ` from the reference |
| Special values | – | constructors, NaN and infinite arguments, the ends of the supports, `quantile` and `isf` at 0, 1 and outside `[0, 1]` |
| Moments that do not exist | the definitions | the table above, at and beside each threshold |
| Identities | – | `cdf(quantile(p)) = p` and `sf(isf(p)) = p` within the neighbouring floats' values; `cdf + sf = 1`; a `Gamma` by its rate and by its scale, and `ChiSquared(k)` against `Gamma(k/2, ½)`, to the bit; the mirror image of `Beta`; `FisherF(1, ν)` against the square of Student's t; Student's t at `ν ≥ 2⁹⁰⁰` against the normal, to the bit |
