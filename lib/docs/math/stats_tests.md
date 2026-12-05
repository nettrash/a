[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Hypothesis tests

`a::math::stats` tests hypotheses about samples of `f32` or `f64`: each test gives its statistic and its p-value in a small struct, with what else the test has to say (degrees of freedom, expected counts, whether the p-value is exact). A p-value is a tail computed as such, never `1 − cdf`, and it is taken at the statistic before that is rounded, so that a p-value of `10⁻³⁰⁰` is as accurate as one of 0.05. Where the null distribution has an exact form that can be afforded, it is the exact one.

| Test | Function | Result | SciPy |
| --- | --- | --- | --- |
| One-sample t | `t_test(data, mu, alternative)` | `TTest { statistic, p_value, df }` | `ttest_1samp` |
| Paired t | `paired_t_test(x, y, alternative)` | `TTest` | `ttest_rel` |
| Two-sample t, pooled variance | `t_test_two_sample(x, y, alternative)` | `TTest` | `ttest_ind(equal_var=True)` |
| Welch's t | `welch_t_test(x, y, alternative)` | `TTest` | `ttest_ind(equal_var=False)` |
| χ² goodness of fit | `chi_squared_test(observed, expected, ddof)` | `ChiSquaredTest { statistic, p_value, df }` | `chisquare` |
| χ² independence, r × c | `chi_squared_independence(&table, yates)` | `Contingency { statistic, p_value, df, expected }` | `chi2_contingency` |
| Kolmogorov–Smirnov, one sample | `ks_test(data, &dist, alternative)`, `ks_test_cdf(data, cdf, alternative)` | `KsTest { statistic, p_value }` | `kstest(method='exact')` |
| Kolmogorov–Smirnov, two samples | `ks_test_two_sample(x, y, alternative)` | `KsTest` | `ks_2samp` |
| Mann–Whitney U | `mann_whitney_u(x, y, continuity, alternative)` | `MannWhitney { statistic, p_value, exact }` | `mannwhitneyu` |
| Wilcoxon signed rank | `wilcoxon(d, zeros, continuity, alternative)`, `wilcoxon_paired(x, y, zeros, continuity, alternative)` | `Wilcoxon { statistic, minus, p_value, count, exact }` | `wilcoxon` |
| Shapiro–Wilk | `shapiro_wilk(data)` | `ShapiroWilk { statistic, p_value }` | `shapiro` |
| Fisher's exact, 2 × 2 | `fisher_exact(table, alternative)` | `FisherExact { statistic, p_value }` | `fisher_exact` |

The null distributions of the Kolmogorov–Smirnov statistics are functions of their own:

| Function | Is | SciPy |
| --- | --- | --- |
| `kolmogorov_cdf(x)`, `kolmogorov_sf(x)` | Kolmogorov's limiting distribution `K(x)` and `1 − K(x)` | `kstwobign.cdf`, `kstwobign.sf` |
| `ks_cdf(n, d)`, `ks_sf(n, d)` | `P(Dₙ ≤ d)` and `P(Dₙ > d)` of the two-sided statistic of `n` data | `kstwo.cdf`, `kstwo.sf` |
| `ks_one_sided_sf(n, d)` | `P(Dₙ⁺ ≥ d)` of the one-sided statistic | `ksone.sf`, `special.smirnov` |

`Alternative::{TwoSided, Less, Greater}` names the alternative hypothesis, as SciPy's `'two-sided'`, `'less'` and `'greater'`; `TwoSided` is the default. `Zeros::{Discard, Pratt}` is the rule for the zero differences of the signed-rank test.

What a test cannot answer is `None`, never a panic. A NaN among the data is not skipped: the statistic and the p-value are then NaN (in a `Some`), as the moments of the [descriptive statistics](stats_describe.md) are.

## Examples

```rust
use a::math::stats::{Alternative, t_test, welch_t_test};

let x = [5.1_f64, 4.9, 5.6, 5.8, 6.0, 5.3, 5.7];
let r = t_test(&x, 5.0, Alternative::TwoSided).unwrap();
assert_eq!(r.df, 6.0);
assert!(r.statistic > 0.0 && r.p_value < 0.05);

// One datum has no variance to test with.
assert!(t_test(&[1.0_f64], 0.0, Alternative::TwoSided).is_none());

let y = [4.8_f64, 5.2, 4.7, 5.0, 5.15, 4.6, 5.4, 4.95];
let w = welch_t_test(&x, &y, Alternative::Greater).unwrap();
assert!(w.df > 6.0 && w.df < 13.0);
```

Counts, in classes and in a table:

```rust
use a::math::matrix::Matrix;
use a::math::stats::{Alternative, chi_squared_independence, chi_squared_test, fisher_exact};

// Equal expected counts unless they are given.
let fit = chi_squared_test(&[16.0_f64, 18.0, 16.0, 14.0, 12.0, 12.0], None, 0).unwrap();
assert!((fit.statistic - 2.0).abs() < 1e-15);
assert_eq!(fit.df, 5);

let table = Matrix::from_rows(&[[10.0_f64, 10.0, 20.0], [20.0, 20.0, 20.0]]);
let r = chi_squared_independence(&table, true).unwrap();
assert_eq!(r.df, 2);
assert_eq!(r.expected, Matrix::from_rows(&[[12.0, 12.0, 16.0], [18.0, 18.0, 24.0]]));

let f = fisher_exact::<f64>([[8, 2], [1, 5]], Alternative::TwoSided).unwrap();
assert_eq!(f.statistic, 20.0);
assert!(f.p_value < 0.05);
```

Distributions and ranks:

```rust
use a::math::stats::{
    Alternative, Normal, Zeros, ks_sf, ks_test, ks_test_two_sample, mann_whitney_u, wilcoxon,
};

let x = [-1.2_f64, -0.6, -0.1, 0.2, 0.5, 0.9, 1.4, 2.1];
let normal = Normal::new(0.0_f64, 1.0).unwrap();
let r = ks_test(&x, &normal, Alternative::TwoSided).unwrap();
// The p-value is the exact tail of the statistic of eight data.
assert_eq!(r.p_value, ks_sf(8, r.statistic));

let y = [0.8_f64, 1.9, 2.4, 2.6, 3.0, 3.3];
let two = ks_test_two_sample(&x, &y, Alternative::TwoSided).unwrap();
assert!(two.statistic > 0.5);

// No ties and small samples: the exact distribution of U.
let u = mann_whitney_u(&x, &y, true, Alternative::Less).unwrap();
assert!(u.exact && u.p_value < 0.05);

let d = [1.5_f64, -0.4, 2.1, 0.9, -0.2, 3.0, 1.1, 0.6];
let w = wilcoxon(&d, Zeros::Discard, false, Alternative::TwoSided).unwrap();
assert_eq!((w.statistic, w.minus, w.count), (33.0, 3.0, 8));
```

## The tests

### t tests

- `t_test`: `t = (x̄ − μ)/(s/√n)` with `n − 1` degrees of freedom. `None` for fewer than two data and for data that are all equal.
- `paired_t_test`: the one-sample test of the differences `xᵢ − yᵢ` against zero; the differences are formed exactly. `None` for lengths that differ, fewer than two pairs, or differences that are all equal.
- `t_test_two_sample`: `t = (x̄ − ȳ)/(s_p·√(1/n₁ + 1/n₂))` with the pooled variance `s_p²` and `n₁ + n₂ − 2` degrees of freedom. `None` for an empty sample, fewer than three data in all, or no variance in the two together.
- `welch_t_test`: `t = (x̄ − ȳ)/√(s₁²/n₁ + s₂²/n₂)` with the degrees of freedom of Welch and Satterthwaite, `(a + b)²/(a²/(n₁ − 1) + b²/(n₂ − 1))` for `a = s₁²/n₁`, `b = s₂²/n₂`. `None` for a sample of fewer than two data and where both variances are zero. The p-value is of the degrees of freedom that are returned, the rounded ones.

`Alternative::Greater` is that the mean is above `μ` (the mean of `x` above that of `y`), and its p-value is the upper tail of Student's distribution at `t`; the two-sided one is twice the tail beyond `|t|`. An infinity among the data gives NaN, as a NaN does.

### χ² tests

- `chi_squared_test`: `Σ(O − E)²/E` over `k` classes, with `k − 1 − ddof` degrees of freedom (`ddof` the number of parameters estimated from the data, as SciPy's argument). Without expected counts they are equal, the mean of the observed ones. `None` for lengths that differ, `k ≤ 1 + ddof`, a negative or non-finite count, an expected count that is not positive, and sums of the observed and the expected counts that differ by more than `2⁻²⁶` of themselves (SciPy raises an error at `√ε` as well).
- `chi_squared_independence`: the expected counts `rowᵢ·colⱼ/total` of an r × c table (the rows of a [`Matrix`](matrix.md)), the statistic over its cells and `(r − 1)(c − 1)` degrees of freedom. With `yates` and one degree of freedom (a 2 × 2 table) each `|O − E|` is reduced by `min(1/2, |O − E|)`, as SciPy's `correction=True` does; for other tables the flag changes nothing. `None` for fewer than two rows or columns, a negative or non-finite count, and a row or a column whose sum is zero.

The counts need not be integers. A NaN count is not a count: `None`, where the other tests give NaN.

### Kolmogorov–Smirnov

- `ks_test` takes a distribution (any [`Continuous`](stats_continuous.md)), `ks_test_cdf` a closure. With `Fₙ` the empirical distribution function, `D⁺ = max(i/n − F(x₍ᵢ₎))`, `D⁻ = max(F(x₍ᵢ₎) − (i − 1)/n)` and `D = max(D⁺, D⁻)`. `Alternative::Greater` tests with `D⁺` (the data tend to be smaller than the distribution says: their distribution function lies above), `Less` with `D⁻`, as in SciPy. The differences are formed without rounding and the largest is rounded once. `None` for no data; NaN where a datum or a value of the distribution function is NaN.
- The p-value of the two-sided test is `ks_sf(n, D)`, exact as described below; that of a one-sided test is `ks_one_sided_sf(n, D)`. SciPy's `kstest` takes `kstwo.sf` as well, which is exact for up to 140 data and Pelz and Good's expansion over most of the range beyond.
- `ks_test_two_sample`: `D = max |F₁ − F₂|` over the pooled sample, an exact multiple of `1/lcm(n₁, n₂)`; `Greater` tests with `max(F₁ − F₂)`, `Less` with `max(F₂ − F₁)`. Ties are allowed (the functions are compared after each run of equal values). `None` for an empty sample.
- Its p-value is exact where `n₁·n₂ ≤ 25 000 000`: the share of the lattice paths from `(0, 0)` to `(n₁, n₂)` that leave the band `|i/n₁ − j/n₂| < D` (SciPy's `method='exact'`), by a recurrence that sums the tail directly, in double-double up to a product of 1 000 000 and in `f64` beyond. It costs `n₁·n₂` steps and memory of the smaller size. For larger samples the two-sided p-value is Kolmogorov's limit at `D·√(n₁n₂/(n₁ + n₂))` and the one-sided one is Hodges' `exp(−2z² − 2z(n₁ + 2n₂)/(3√(n₁n₂(n₁ + n₂))))`, `n₁` the larger size, as SciPy's `method='asymp'` has it.

The distribution of the two-sided statistic `Dₙ`, by region (after Simard and L'Ecuyer, with the exact methods carried further):

| Region | Method | Exact |
| --- | --- | --- |
| `n·d ≤ 1/2`; `d ≥ 1` | 0 and 1 | yes |
| `n·d ≤ 1` | Ruben and Gambino's `n!(2d − 1/n)ⁿ` | yes |
| `d ≥ 1/2` | twice Smirnov's one-sided tail | yes |
| `n·d² ≥ 6.5` | twice Smirnov's tail, off by less than `e^(−6nd²) < 2⁻⁵⁶` of itself | to the last bit |
| elsewhere, `n·m·min(m, 60) ≤ 3·10⁶` for `m = 2⌊nd⌋ + 1` | Durbin's matrix `n!/nⁿ·(Hⁿ)ₖₖ` (Marsaglia, Tsang and Wang) as `n` products of a row with `H`, in double-double | yes |
| elsewhere, `min(n·m·min(m, 40), 2·bits(n)·m³) ≤ 10⁸` | the same in `f64`, by rows or by squaring `H`, whichever is cheaper; twice Smirnov's tail from `n·d² ≥ 4` | yes, to the rounding of `f64` |
| beyond | Pelz and Good's expansion; twice Smirnov's tail from `n·d² ≥ 2.65` | no |

The double-double region is every `d` for `n` up to about 450; with the `f64` region the distribution is exact at every `d` for `n` up to about 7 000, and for a small `n·d` at any `n`. The cost of a value is bounded by those limits: some milliseconds in double-double and some tens of milliseconds in `f64`, in memory of a few rows of `m` numbers (a few matrices of `m²` numbers where the matrix is squared).

`ks_one_sided_sf` is Birnbaum and Tingey's sum `d·Σ C(n, j)(d + j/n)^(j−1)(1 − d − j/n)^(n−j)` for `n ≤ 100 000`, each term through logarithms in double-double (no more than `n(1 − d) + 1` terms), and Smirnov's asymptotic `e^(−z)(1 − (2z² − 4z − 1)/(18n))` at `z = (6nd + 1)²/(18n)` beyond.

### Mann–Whitney U

The statistic is `U₁ = R₁ − n₁(n₁ + 1)/2`, with `R₁` the sum of the ranks of `x` in the pooled sample and ties sharing the mean of their ranks: the number of pairs with `x > y`, a tie counting one half. It is SciPy's statistic (R's `wilcox.test` gives the same `W`). `Alternative::Greater` is that `x` tends to the larger values. `None` for an empty sample; infinities are data like any other.

- Exact where there are no ties, `C(n₁ + n₂, n₁) < 2¹²⁶` and `n₁·n₂ < 2¹⁸` (sizes up to 64 and 65, or 8 and 32 767): the counts of the orders of the pooled sample by their `U`, in integers, and one division. The two-sided p-value is twice the smaller tail, at most 1. SciPy's `method='exact'`; its `'auto'` takes the exact distribution only while a sample has no more than 8 data.
- Otherwise the normal approximation with the variance `n₁n₂/12·(N + 1 − Σ(t³ − t)/(N(N − 1)))` corrected for the ties of sizes `t`, and with the continuity correction of 1/2 towards the mean if `continuity` (SciPy's `method='asymptotic'` and `use_continuity`). Data that are all equal give the p-value 1.

The field `exact` says which it was.

### Wilcoxon signed rank

The absolute differences are ranked (ties share the mean rank); the statistic is `W⁺`, the sum of the ranks of the positive differences, and `minus` is `W⁻`. R returns `W⁺` too; SciPy returns `min(W⁺, W⁻)` for the two-sided test and `W⁺` for the one-sided ones. `count` is the number of differences that are not zero. `wilcoxon_paired` forms `xᵢ − yᵢ` exactly, so that two pairs whose rounded differences would tie are ranked as they are.

Differences of zero, by `Zeros`:

- `Discard` (Wilcoxon's rule, SciPy's `zero_method='wilcox'`, the default): they are dropped before the ranking.
- `Pratt` (SciPy's `'pratt'`): they are ranked with the others and their ranks then left out of both sums.
- SciPy's `'zsplit'` is not offered.

`None` for no differences, differences that are all zero, and lengths that differ.

- Exact for up to 100 differences that are not zero: the counts of the `2ⁿ` choices of signs by their `W⁺`, in integers, on the ranks as they are observed, so that it is the exact permutation distribution with ties and with Pratt's zeros as well. (With Pratt's zeros the sum of the doubled ranks times the count must stay within `5·10⁷`, which only thousands of zeros exceed.) SciPy's `method='exact'` where there are no ties or zeros, and what its `'auto'` enumerates with them for up to 13 differences; beyond 13 SciPy takes the normal approximation where there are ties or zeros, and this stays exact.
- Otherwise the normal approximation with the mean `n(n + 1)/4`, the variance `n(n + 1)(2n + 1)/24 − Σ(t³ − t)/48` (both less the part of Pratt's zeros) and the optional continuity correction; SciPy's `method='asymptotic'` and `correction`.

### Shapiro–Wilk

`W = (Σ aᵢ x₍ᵢ₎)²/Σ(xᵢ − x̄)²` by Royston's algorithm AS R94: the coefficients from the normal scores `Φ⁻¹((i − 3/8)/(n + 1/4))` with his polynomial corrections of the last two, and the p-value from his normalising transformations of `ln(1 − W)` (the exact `6/π·(asin √W − asin √(3/4))` for three data). It is SciPy's `shapiro` and R's `shapiro.test`. `None` for fewer than 3 data, more than 5 000 (the range of the approximations) and data that are all equal; NaN for a NaN or an infinity among the data.

The method is an approximation and is not made better here: Royston gives its p-value as good to about two digits where it is below 0.1. What the accuracy table bounds is the distance from that definition.

### Fisher's exact test

For the table `[[a, b], [c, d]]` with its margins fixed, `a` has the [`Hypergeometric`](stats_discrete.md) distribution of `a + c` draws from `a + b + c + d` with `a + b` successes. `Less` is `P(X ≤ a)`, `Greater` is `P(X ≥ a)`, and the two-sided p-value is the sum of the probabilities of the tables that are no more probable than the observed one (the rule of R and SciPy), each tail summed as a tail; a probability within a relative `10⁻¹⁴` of the observed one counts as equal, as in SciPy. The statistic is the sample odds ratio `ad/(bc)`, as SciPy's (R gives the conditional estimate). `None` for counts whose sum is above `2⁵³`; a table with an empty row or column has the p-value 1 and a NaN statistic.

## Accuracy

The bounds are in ulps of the result, and in brackets the largest error measured on the reference data (`f64` / `f32` where both are tested). For an approximate method the bound is to the method's own definition, and the last column says how far the method is from the truth.

| Result | Bound | Measured | The method itself |
| --- | --- | --- | --- |
| t statistics; Welch's degrees of freedom | 0.51 | [0.49 / 0.50]; the degrees of freedom correctly rounded on every case | exact |
| t p-values | 4 | [0.65 / 0.50] | exact |
| χ² statistics, expected counts | 0.51 | [0.50 / 0.50] | exact |
| χ² p-values | 3 | [0.50 / 0.50] | exact |
| `kolmogorov_cdf`, `kolmogorov_sf` | 1 | [0.50, 1.00 / 0.26, 0.44] | exact |
| `ks_cdf`, `ks_sf`, double-double region | 4 | [0.67, 0.82] | exact |
| `ks_cdf`, `ks_sf`, `f64` region | a relative `4.4·10⁻¹²` and `5.6·10⁻¹⁰` (`4·10⁴` and `5·10⁶` ulps) | [`1.9·10⁻¹²`, `2.7·10⁻¹⁰`] | exact, to the `n` roundings of the `f64` products: the tail is one less the distribution function where `n·d² < 4` |
| `ks_cdf`, `ks_sf`, Pelz and Good | 16 of the expansion, in ulps of the larger of the two | [3.84, 3.41] | within `8.1·10⁻¹¹` (absolute) of the exact values at `n = 12 000` and `20 000`, the five cases where both were computed |
| `ks_one_sided_sf`, `n ≤ 100 000` | 2 (4 of its own ulps where it is subnormal) | [1.00] | exact |
| `ks_one_sided_sf`, `n > 100 000` | 8 of the expansion | [1.38] | within a relative `3.1·10⁻⁸` of the exact tail at `n = 100 001`…`10⁶` on the reference cases, smaller as `n` grows |
| `ks_test`: `D`, p-value | 0.5, 4 | [0.50, 0.90 / 0.50, 0.50] | exact |
| `ks_test_two_sample`: `D` | 0.5 | [0.49] | exact |
| its p-value, `n₁n₂ ≤ 10⁶` | 4 | [0.50] | exact |
| its p-value, `n₁n₂ ≤ 2.5·10⁷` | 16 | [3.90] | exact |
| its p-value, larger samples | 4 of the formula | [0.47] | the limit: the first digits at these sizes |
| `mann_whitney_u`: `U` | exact | exact | |
| its p-value, exact or by the normal approximation | 2 (of the definition, for the approximation) | [0.98] | exact; approximate |
| `wilcoxon`: `W⁺`, `W⁻`, `count` | exact | exact | |
| its p-value, exact or by the normal approximation | 2 (of the definition, for the approximation) | [0.63] | exact; approximate |
| `shapiro_wilk`: `W` | 4 | [0.73 / 0.50] | exact given Royston's coefficients |
| its p-value | 8·max(1, `W/(1 − W)`) of Royston's definition | [1.20 / 0.05] in those units | about two digits |
| `fisher_exact`: odds ratio, p-value | 0.51, 4 | [0.47, 0.87] | exact |

- A statistic is accumulated in double-double on the exact values of the data, which are first taken from one of them and scaled by a power of two: a mean `10¹⁵` times the spread costs no digits, and data near `10^±300` or in the subnormal range lose nothing. An `f32` result is the `f64` one rounded once.
- The t and χ² p-values are the tails of Student's and the chi-squared distribution through the kernels of the regularised incomplete beta and gamma functions of `a::math::special`, entered with the statistic (or `t²/ν`) in double-double; the normal approximations of the rank tests use the normal tail at a double-double deviate. The bounds hold down to the least subnormal p-value.
- The exact p-values of the rank tests and of the two-sample Kolmogorov–Smirnov test are ratios of exact counts, or sums of positive terms, with no cancellation.
- The Shapiro–Wilk p-value inherits the rounding of `W`: `1 − W` is formed in double-double from the sums, but the coefficients are rounded, and an error of `W` is `W/(1 − W)` times larger in `1 − W`. For data that are close to normal (`W = 0.999`) that is some thousand ulps of a p-value whose method is good to two digits.
- No step relies on the platform's `exp`, `ln`, `pow` or `asin`, or on a fused multiply-add: the results are the same on every platform.

## Verification

- The references are computed by `lib/tests/math/stats/data/gen_f2.py` from the exact values of the data: the statistics in rational arithmetic (Python's `fractions`), the p-values with mpmath at 400 bits or more. The exact null distributions are counted in integers and rationals independently of the library's methods: Durbin's matrix in fixed point with hundreds of bits, Birnbaum and Tingey's sum, the lattice paths of the two-sample statistic in rationals, the distributions of `U` and of the signed ranks by their generating functions, the hypergeometric sums in rationals. Each reference is the correctly rounded value with the next 53 bits.
- The generator compares every reference with SciPy 1.18 before it writes a line, and prints the largest differences.
- The tests add what the data files do not hold: the alternatives against each other, p-values against the tails of the distributions of this library, the far tails, the thresholds between the exact and the approximate methods, data at both ends of the range of the type, and the rules for empty, short, mismatched, NaN and infinite input.

Where SciPy 1.18 differs from the references (relative differences of its `f64` results):

| SciPy | Largest difference | Why |
| --- | --- | --- |
| `kstwo.cdf`, `kstwo.sf` | `1.1·10⁻⁵` at `n = 300`, `2.1·10⁻⁶` at `n = 200`, `3.6·10⁻⁷` at `n = 6000`; `7.8·10⁻¹⁷⁴` for `2.1·10⁻¹⁷³` at `n = 300 000` | Pelz and Good's expansion from `n = 141`; the far lower tail is lost |
| `kstest(method='exact')` p-value | `4.3·10⁻⁷` at `n = 400` | the same |
| `ks_2samp(method='exact')` | `2.3·10⁻¹³` up to 150 × 120; 1.3% at 700 × 900 | its exact count fails for the larger samples and it switches to the asymptotic formula with a warning |
| `ks_2samp(method='asymp')`, two-sided | 6.4% at 30 000 × 20 000, where the p-value is `10⁻²⁶` | it takes the distribution of one sample of `n₁n₂/(n₁ + n₂)` data, this library Kolmogorov's limit; both are approximations |
| `ttest_1samp`, `ttest_rel`, `ttest_ind` | `3.9·10⁻⁷` in `t`, `9.2·10⁻⁷` in the p-value | data whose mean is far from their spread: SciPy's sums in `f64` lose the digits |
| Welch's degrees of freedom | `1.3·10⁻¹⁴` | rounding |
| `chisquare`, `chi2_contingency` | `6.4·10⁻¹⁴` and `8.7·10⁻¹⁴` in the p-value, `4.3·10⁻¹⁴` in the statistic of a table | rounding |
| `mannwhitneyu`, `wilcoxon` | `1.9·10⁻¹⁴` and `3.3·10⁻¹⁴` in the p-value; the statistics equal | rounding |
| `shapiro` | `6·10⁻¹⁶` in `W`; `3.2·10⁻¹⁴` in the p-value, `4.1·10⁻¹³` at `n = 5000` | rounding, times `W/(1 − W)` |
| `fisher_exact` | `2.7·10⁻¹⁵` | rounding |
| `kstwobign` | `6·10⁻¹⁵` | rounding |

Not there: the Kolmogorov–Smirnov distributions as distribution objects with a quantile, Lilliefors' and Anderson–Darling's tests, exact rank tests with ties for Mann–Whitney, `zsplit` for the signed ranks, Fisher's test of larger tables and its conditional odds ratio with a confidence interval.

## References

- Z. W. Birnbaum and F. H. Tingey, "One-sided confidence contours for probability distribution functions", *Annals of Mathematical Statistics* 22 (1951).
- J. Durbin, *Distribution Theory for Tests Based on the Sample Distribution Function*, SIAM (1973).
- G. Marsaglia, W. W. Tsang and J. Wang, "Evaluating Kolmogorov's distribution", *Journal of Statistical Software* 8(18) (2003).
- R. Simard and P. L'Ecuyer, "Computing the two-sided Kolmogorov–Smirnov distribution", *Journal of Statistical Software* 39(11) (2011).
- W. Pelz and I. J. Good, "Approximating the lower tail-areas of the Kolmogorov–Smirnov one-sample statistic", *Journal of the Royal Statistical Society B* 38 (1976).
- L. H. Miller, "Table of percentage points of Kolmogorov statistics", *Journal of the American Statistical Association* 51 (1956).
- J. L. Hodges, "The significance probability of the Smirnov two-sample test", *Arkiv för Matematik* 3 (1958).
- H. B. Mann and D. R. Whitney, "On a test of whether one of two random variables is stochastically larger than the other", *Annals of Mathematical Statistics* 18 (1947).
- F. Wilcoxon, "Individual comparisons by ranking methods", *Biometrics Bulletin* 1 (1945); J. W. Pratt, "Remarks on zeros and ties in the Wilcoxon signed rank procedures", *Journal of the American Statistical Association* 54 (1959).
- P. Royston, "Remark AS R94: a remark on algorithm AS 181: the W-test for normality", *Applied Statistics* 44 (1995).
- B. L. Welch, "The generalization of 'Student's' problem when several different population variances are involved", *Biometrika* 34 (1947).
- R. A. Fisher, "On the interpretation of χ² from contingency tables, and the calculation of P", *Journal of the Royal Statistical Society* 85 (1922).
