[A](../../../README.md) › [Math](../../../README.md#math) › [Statistics and probability](stats.md)

# Linear regression

`a::math::stats` fits linear models by least squares, ordinary and weighted, on the QR decomposition of [`Matrix`](matrix.md), and gives what is inferred from a fit: the standard errors of the coefficients, their t statistics, p-values and confidence intervals, the covariance of the estimates, R², the F statistic, the leverages, and predictions with their intervals. The data are `f32` or `f64`; the results are bounded in units in the last place (ulps) and measured against the normal equations solved in arithmetic of 600 bits.

| Item | What it is |
| --- | --- |
| `ols(x, y, intercept)` | The fit of `y` on the columns of the matrix `x` that makes `Σ (yᵢ − xᵢᵀβ)²` the smallest; `Option<Regression<T>>` |
| `wls(x, y, weights, intercept)` | The fit that makes `Σ wᵢ(yᵢ − xᵢᵀβ)²` the smallest |
| `Regression<T>` | A fit: `coefficients`, `std_errors`, `t_statistics`, `p_values`, `confidence_intervals(level)`, `covariance`, `residuals`, `fitted`, `leverage`, `rss`, `tss`, `sigma`, `r_squared`, `adj_r_squared`, `f_statistic`, `f_p_value`, `observations`, `parameters`, `df_residual`, `df_model`, `has_intercept`, `predict(x)`, `predict_interval(x, level)` |
| `Prediction<T>` | A prediction: `value`, `std_error`, and the intervals `confidence` (of the mean response) and `prediction` (of a new observation) |
| `simple_regression(x, y)` | The straight line through two slices; `Option<SimpleRegression<T>>` with `slope`, `intercept`, `slope_error`, `intercept_error`, `r`, `p_value`, `sigma`: SciPy's `linregress` |

The intervals are [`Interval<T>`](stats_intervals.md), with the ends `lower` and `upper`.

## Conventions

- **The design.** Each row of `x` is an observation and each column a variable, as for `covariance_matrix`. With `intercept = true` a column of ones is added before the others and its coefficient comes first; with `false` the model goes through the origin, unless the design has a constant column of its own.
- **Weights** are the reciprocals of the variances of the observations up to a common factor: the model is `Var(εᵢ) = σ²/wᵢ`. The rows of the design and the response are multiplied by `√wᵢ`. An observation of weight 0 takes no part in the fit and is not counted in `n` (as in R's `lm`; statsmodels counts it); its fitted value and residual are still given, and its leverage is 0. Multiplying every weight by a constant changes `sigma`, `rss` and `tss` by it and nothing else.
- **Degrees of freedom.** `n` is the number of observations of positive weight and `p` the number of coefficients, the intercept among them; `df_residual` is `n − p`, and `df_model` is `p − 1` with a constant in the model and `p` without.
- **Residuals** and fitted values are in the units of the response and not weighted, `eᵢ = yᵢ − ŷᵢ`. The sums of squares are weighted: `RSS = Σ wᵢeᵢ²`, and `sigma` is `√(RSS/(n − p))`.
- **R²** is `1 − RSS/TSS`. With a constant in the model (a fitted intercept, or a column of the design whose elements are all equal and not zero) the total sum of squares is centred, `TSS = Σ wᵢ(yᵢ − ȳ)²` about the weighted mean; without one it is the uncentred `Σ wᵢyᵢ²`. The adjusted R² is `1 − (1 − R²)(n − c)/(n − p)` with `c = 1` or 0 likewise. These are the definitions of statsmodels' `OLS` and `WLS` and of R's `lm`; a constant that is only in the span of several columns is not looked for, which statsmodels does.
- **The F statistic** is `((TSS − RSS)/df_model)/(RSS/(n − p))`, with its upper tail of the F distribution: the test of all the coefficients but the constant.
- **The p-values** are two-sided, `2·P(T > |t|)` for Student's t of `n − p` degrees of freedom, the tail computed as such: a p-value of `10⁻²⁰⁰` is given as such, not as 0.
- **The covariance of the estimates** is `σ̂²·(XᵀWX)⁻¹`, and the standard errors are the roots of its diagonal.
- **Predictions.** `predict(x)` takes the variables in the order of the columns of the design, without the constant of the intercept. The confidence interval of the mean response is `ŷ ± t·σ̂·√(xᵀ(XᵀWX)⁻¹x)`; the prediction interval of a new observation, taken to have the weight 1, is `ŷ ± t·σ̂·√(1 + xᵀ(XᵀWX)⁻¹x)`.
- **What has no fit is `None`**, never a panic or a fit of noise: a response or weights of another length than the design has rows; no coefficient to fit; not more observations than coefficients (`n ≤ p` leaves no degree of freedom); a NaN or an infinity among the data; a negative weight; and columns that are linearly dependent (see below). `simple_regression` needs three points at least and an `x` that varies.

## Examples

```rust
use a::math::matrix::Matrix;
use a::math::stats::{ols, simple_regression, wls};

let x = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0]]);
let y = [1.0_f64, 3.0, 5.0, 7.5];
let fit = ols(&x, &y, true).unwrap();
assert!((fit.coefficients()[0] - 0.9).abs() < 1e-12);
assert!((fit.coefficients()[1] - 2.15).abs() < 1e-12);
assert!((fit.std_errors()[1] - 0.08660254037844387).abs() < 1e-12);
assert!((fit.t_statistics()[1] - 24.826061575153908).abs() < 1e-10);
assert!((fit.p_values()[1] - 0.0016185605429700786).abs() < 1e-12);
assert!((fit.r_squared() - 0.9967654986522911).abs() < 1e-12);
assert!((fit.sigma() - 0.19364916731037085).abs() < 1e-12);
assert_eq!((fit.df_model(), fit.df_residual()), (1, 2));

// The covariance of the estimates, the intervals of the coefficients and a prediction.
let c = fit.covariance();
assert!((c[(0, 1)] - -0.01125).abs() < 1e-12);
let ci = fit.confidence_intervals(0.95).unwrap();
assert!((ci[1].lower - 1.7773793432374498).abs() < 1e-12);
let at = fit.predict_interval(&[4.0], 0.95).unwrap();
assert!((at.value - 9.5).abs() < 1e-12);
assert!((at.confidence.lower - 8.479536304493807).abs() < 1e-12);
assert!((at.prediction.lower - 8.18258703396508).abs() < 1e-12);

// Weights, and the same line from two slices.
let weighted = wls(&x, &y, &[1.0, 2.0, 2.0, 1.0], true).unwrap();
assert_eq!(weighted.observations(), 4);
let line = simple_regression(&[0.0_f64, 1.0, 2.0, 3.0], &y).unwrap();
assert_eq!(line.slope, fit.coefficients()[1]);
assert!((line.r * line.r - fit.r_squared()).abs() < 1e-12);

// Columns that depend on each other have no fit.
let twice = Matrix::from_columns(&[[0.0_f64, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0]]);
assert!(ols(&twice, &y, true).is_none());
```

## Accuracy

With `κ` the condition number of the design after its scaling (each column divided by the power of two that brings its largest element into `[1, 2)`, the rows multiplied by `√wᵢ`), the bounds, and in brackets the largest error measured on the reference data (`f64` / `f32`), in ulps:

| Result | Bound | Measured |
| --- | --- | --- |
| `coefficients`, `fitted`, `predict` | 1 (the prediction in ulps of the largest of its terms `xⱼβⱼ`) | [0.50 / 0.50] |
| `residuals` | 1, in ulps of the residual or of `2⁻³⁰` of the largest response where that is more | [0.50 / 0.50] |
| `rss`, `tss`, `sigma` | 1 | [0.50 / 0.50] |
| `r_squared`, `adj_r_squared` | 1 | [0.50 / 0.49] |
| `f_statistic` | 1 | [0.49 / 0.50] |
| `f_p_value` | `2(1 + c_F)`, `c_F` the condition of the tail in the statistic | [0.67 / 0.26] |
| `std_errors`, `t_statistics` | `2.5(1 + κ)` | [1.15 / 0.50] |
| `p_values` | `2.5(1 + κ)(1 + c_t)`, `c_t = \|t·f(t)/P(T > \|t\|)\|` | [0.60 / 0.38] |
| `covariance` | `4(1 + κ)`, in ulps of `√(cᵢᵢcⱼⱼ)` | [1.86 / 0.50] |
| `leverage` | `2.5(1 + κ)`, in ulps of 1 | [1.15 / 0.50] |
| `confidence_intervals` | `2.5(1 + κ)`, in ulps of the larger end | [0.43 / 0.50] |
| `predict_interval`: `std_error` and the ends | `2.5(1 + κ)`, the ends in ulps of the larger | [1.09 / 0.50] |

- The measured figures are in the units of the bound: 1.15 for the standard errors is 1.15 times `1 + κ` ulps. For an `f32` fit the unit is `1 + κ·2⁻²⁹` ulps of `f32`, since the fit is computed in `f64`: an `f32` result is the correctly rounded one unless `κ` is beyond `10⁸`.
- **The coefficients do not lose the digits of `κ`.** The first estimate from the decomposition has a relative error of about `κ·2⁻⁵³`; it is corrected with residuals computed in double-double from the data, each step multiplying the error by about `κ·2⁻⁵³` (see the methods). On the reference designs, whose `κ` runs from 1 to `1.2·10¹⁴`, every coefficient, fitted value, residual and sum of squares is within 0.50 ulps, the polynomial of degree 14 included, where the first estimate has about two digits.
- **The standard errors do lose them.** The covariance comes from the inverse of the triangle `R` of the decomposition, whose relative error is about `κ·2⁻⁵³`: the standard errors, the t statistics, the intervals and the leverages are good to about `16 − log₁₀ κ` digits in `f64`. Measured: 0.06 `κ` ulps for Wampler's polynomials (`κ = 2.9·10³`: 13 digits), 0.03 `κ` for the collinear trends (`κ = 7.4·10⁴`: 12 digits), 0.05 `κ` for the polynomial of degree 10 (`κ = 7·10⁹`: 7 digits); at degree 14 (`κ = 1.2·10¹⁴`) two or three digits are left.
- A p-value carries the error of its statistic times the condition of the tail, which grows like `t²` in the far tail: a p-value of `10⁻³⁰⁰` is given to a few hundred ulps, not to a few.
- The bounds are those of the reference designs: `κ` up to `1.2·10¹⁴`, up to 520 rows and 15 coefficients, weights over twenty decades, columns and responses from `2⁻⁹⁰⁰` to `2⁹⁰⁰`. As `κ` nears `2⁵³` the steps of the correction stop shrinking, and the coefficients are then those of the last step that did, the decomposition's own at worst, to about `κ·2⁻⁵³`.
- Without a fused multiply-add (x86-64 at its SSE2 baseline) the same bounds hold and the measured figures are the same but for the leverages (1.22) and the intervals of the coefficients (0.61); the results may differ in the last places from one platform to another, as those of `Matrix::qr` do.

## Methods

**Scaling.** Each column of the design, the response and the weights are scaled by a power of two, which is exact, so that the largest element of each is in `[1, 2)` (the weights by an even power into `[1, 4)`). The fit is that of the scaled problem and the results are scaled back at the end, each once: the units of a variable do not matter (a column in metres or in millimetres gives the same digits), and data near the ends of the float range do not overflow in the sums of squares. The condition number that matters is that of the scaled design.

**The decomposition.** The scaled design, its rows multiplied by `√wᵢ`, is decomposed by `Matrix::qr`, `A = Q·R`, in `f64` whatever the type of the data, and the first estimate is `Qr::solve`'s solution of `R·β = Qᵀ·y`.

**Dependent columns.** `Matrix` has no decomposition with column pivoting, so the rank is judged on the diagonal of `R`: `|rⱼⱼ|` is the distance of column `j` from the span of the columns before it, and a set of dependent columns has a first one that depends on its predecessors, where `rⱼⱼ` is the rounding of the decomposition. The design is refused when `|rⱼⱼ| ≤ max(n, 32)·2⁻⁵¹·‖aⱼ‖` for some column. Over designs of 3 to 5000 rows and 2 to 40 columns with a repeated column, a multiple of one, a sum of columns or two constant columns, the largest `|rⱼⱼ|/‖aⱼ‖` left by the decomposition was `2⁻⁵¹·⁴` for 3 rows and `2⁻⁴⁵·⁰` for 5000, at most a sixteenth of the tolerance. The test finds exact dependence; a design that is only close to it passes and loses the digits of its `κ` in the standard errors.

**The correction of the coefficients.** With the residual `ρ = y − X·β` and the gradient `g = Xᵀ·W·ρ` computed in double-double from the data themselves (not from the rounded `√wᵢ` rows), `β` takes the step `R⁻¹·R⁻ᵀ·g`: one step of the corrected semi-normal equations (Björck 1987). The exact solution is the fixed point, where `g = 0`; a step multiplies the error by about `κ·2⁻⁵³`. The steps stop when one is below `2⁻⁸⁰` of its coefficient, or no smaller than the one before (then it is not taken), or after eight: two or three for a well-conditioned design, more as `κ` grows. Each costs two passes over the design in double-double, against the `2np²` operations of the decomposition.

**Residuals and sums of squares.** The residuals are those of the corrected coefficients, in double-double; a residual within `2⁻⁹⁶` of the sum of the absolute values of its own terms, which is their rounding, is made 0, so that a fit without error has `rss = 0`, `sigma = 0` and `r_squared = 1` exactly. `RSS`, `TSS` (about the weighted mean, itself a double-double) and `TSS − RSS` are double-double sums.

**The covariance.** `(XᵀWX)⁻¹ = R⁻¹·R⁻ᵀ` from the inverse of the triangle, by back substitution; the product `XᵀX`, whose condition number is `κ²`, is never formed. A standard error is `σ̂` times the length of a row of `R⁻¹`.

**Leverages.** The sums of the squares of the rows of `Q`, which `Qr::q` forms (`n × p`); the `n × n` hat matrix is not. A fit keeps the decomposition for it, of the size of the design.

**Tails and critical values.** `StudentT::sf` and `FisherF::sf`, the upper tails computed as such, and `StudentT::isf` at `(1 − level)/2`; see [the distributions](stats_gamma_beta.md) for their bounds. An interval's end is `β ± t·se` with the coefficient in double-double and one rounding.

No step calls the platform's `exp`, `ln` or `pow`.

## Edge cases

- A fit without error (the response is in the span of the columns): `rss`, `sigma` and the standard errors are 0, `r_squared` is 1, the t statistics and the F statistic are infinite and their p-values 0, and the intervals have no width. A coefficient that is 0 in exact arithmetic comes out as the rounding of a double-double, far below the last place of the others, not as 0, and its t statistic means nothing.
- A response that does not vary (with a constant in the model) or is all zeros (without): the total sum of squares is 0 and `r_squared` and `adj_r_squared` are NaN.
- The model of the constant alone (a design of no column with `intercept = true`): the coefficient is the weighted mean, its standard error is that of the mean, `r_squared` is 0, and `f_statistic` and `f_p_value` are NaN, there being no coefficient to test.
- A constant column in the design together with `intercept = true` is a dependent design: `None`.
- A variance, a covariance or a sum of squares beyond the range of the type is infinite (a response of the order of `10²⁰⁰` has an `rss` of `10⁴⁰⁰`); `r_squared`, the F statistic and the t statistics, which are ratios, are still right, and so are the coefficients and standard errors that fit.
- `predict` and `predict_interval` are `None` for a row of another length than the design had columns, and `confidence_intervals` and `predict_interval` for a level that is not strictly between 0 and 1.

## Verification

| What | Against | How |
| --- | --- | --- |
| Every result of `ols` and `wls` | The normal equations `XᵀWX β = XᵀWy` solved in arithmetic of 600 bits on the exact values of the floats, the tails from continued fractions in mpmath (`lib/tests/math/stats/data/gen_f1.py`) | 66 fits in `f64` and 48 in `f32` to the bounds above: random designs of 3 to 64 rows and 1 to 8 columns, with and without intercept and weights; 520 rows by 8 columns, which the decomposition takes by blocks; weights over twenty decades, of `2⁻⁹⁰` and `2⁸¹`, and of zero; columns of `2⁹⁰⁰` and `2⁻⁹⁰⁰` and responses of `2⁸⁹⁶` and `2⁻⁸⁹⁶`; the constant alone; a constant column; no relation at all |
| Ill-conditioned designs | The same | Polynomials of degree 2 to 14 on `[−9, −3]` (as NIST's Filip, with abscissae and responses of our own; `κ` from 70 to `1.2·10¹⁴`); Wampler's polynomials 1 and 2 of the NIST StRD, generated from their definitions (`y = Σ xʲ` and `y = Σ (x/10)ʲ`, `x = 0 … 20`, degree 5), whose certified coefficients 1 and `10⁻ʲ` come out to the last place, and the same with errors of three sizes added; five trends that move together, as Longley's. The NIST data files themselves are not used |
| The doc examples | SciPy (`linregress`, the t and F distributions) and NumPy's normal equations | to `10⁻¹²` |
| Dependent columns | – | every design with a repeated column in other units, a sum of columns, a constant beside the intercept, two constants or a column of zeros is refused, for 3 to 2500 rows and 2 to 16 columns with columns of `10⁻⁷` to `10¹⁵⁰`; a column a millionth of its length from another is fitted |
| Identities | – | equal weights against `ols` and weights of 4 against weights of 1, to the bit; columns and response scaled by powers of two, to the bit; weights of 0 against the rows left out; leverages that sum to `p`; residuals orthogonal to the columns; the standard error of a fitted value from its leverage; `predict` of a row of the design against its fitted value; an interval at 95 % that holds 0 exactly when the p-value is above 5 %; `simple_regression` against `ols` and `correlation`; an `f32` fit against the `f64` fit of the same data, rounded |
| What has no fit | – | lengths that differ, `n ≤ p` for every `n`, NaN and infinities in the design, the response and the weights, negative weights, weights that are all 0 |

The tests are `cargo test --test math -- stats::regression`; under Miri they run on the fits of at most 12 rows.
