//! Statistics and probability: distributions of `f32` and `f64`, with their densities,
//! distribution functions, quantiles, moments and samplers.
//!
//! A distribution is a small `Copy` struct, made once with checked parameters
//! (`Normal::new(mu, sigma)` is `None` for a `sigma` that is not positive and finite), so that
//! its methods check nothing. What it can do comes from four traits:
//!
//! * [`Continuous`]: [`pdf`](Continuous::pdf), [`ln_pdf`](Continuous::ln_pdf),
//!   [`cdf`](Continuous::cdf), [`sf`](Continuous::sf), [`quantile`](Continuous::quantile) and
//!   [`isf`](Continuous::isf);
//! * [`Discrete`]: [`pmf`](Discrete::pmf), [`ln_pmf`](Discrete::ln_pmf),
//!   [`cdf`](Discrete::cdf), [`sf`](Discrete::sf), [`quantile`](Discrete::quantile) and
//!   [`isf`](Discrete::isf), on the integers;
//! * [`Moments`]: the mean, variance, standard deviation, skewness, excess kurtosis and entropy;
//! * [`Sample`]: draws from a generator of [`a::math::random`](crate::math::random).
//!
//! The survival function `sf` is the upper tail computed as such, never as `1 − cdf`: the
//! standard normal's `sf(9.0)` is `1.13·10⁻¹⁹` and its `sf(37.0)` is `5.7·10⁻³⁰⁰`, where `1 − cdf`
//! is 0. `isf` is its inverse, for the same reason.
//!
//! The accuracy contract is that of [`a::math::special`](crate::math::special): each function's
//! error is bounded in units in the last place of its result, measured against mpmath on dense
//! grids that include the far tails. The functions of the parameters and the argument are
//! computed as functions of those floats: where a standardised argument `(x − μ)/σ` or a product
//! `λx` would carry its rounding into a tail many times over, it is carried in double-double. The
//! `f32` forms are computed in `f64` and rounded once.
//!
//! # Examples
//!
//! ```
//! use a::math::stats::{Continuous, Discrete, Moments, Normal, Poisson};
//!
//! let iq = Normal::new(100.0_f64, 15.0).unwrap();
//! assert!((iq.cdf(130.0) - 0.9772498680518208).abs() < 1e-15);
//! assert!((iq.quantile(0.975) - 129.39945976810081).abs() < 1e-12);
//! // The upper tail, where 1 − cdf is 0.
//! let z = Normal::<f64>::standard();
//! assert_eq!(1.0 - z.cdf(9.0), 0.0);
//! assert!((z.sf(9.0) - 1.1285884059538406e-19).abs() < 1e-34);
//! assert_eq!((iq.mean(), iq.std_dev()), (100.0, 15.0));
//!
//! let calls = Poisson::new(4.0_f64).unwrap();
//! assert!((calls.pmf(2) - 0.14652511110987343).abs() < 1e-16);
//! assert!((calls.cdf(2) - 0.23810330555354437).abs() < 1e-16);
//! assert_eq!(calls.quantile(0.5), Some(4));
//! ```

mod continuous;
mod discrete;
mod kernel;
mod kernel_a;
mod kernel_b;
mod kernel_c;
mod sampler_c;
mod sampler_d;

pub use continuous::{
    Beta, Cauchy, ChiSquared, Exponential, FisherF, Gamma, Laplace, LogNormal, Logistic, Normal,
    Pareto, StudentT, Uniform, Weibull,
};
pub use discrete::{
    Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, Hypergeometric, NegativeBinomial,
    Poisson,
};

mod describe;

pub use describe::{
    BinRule, Ecdf, Histogram, QuantileMethod, Running, Ties, Weights, correlation,
    correlation_matrix, covariance, covariance_matrix, geometric_mean, harmonic_mean, iqr,
    kendall_tau, kurtosis, mad, max, mean, median, min, mode, percentile, population_covariance,
    population_std_dev, population_variance, quantile, quantile_by, quantiles, range, ranks,
    sample_kurtosis, sample_skewness, skewness, spearman_rho, std_dev, sum, trimmed_mean, variance,
    weighted_mean, weighted_sample_variance, weighted_variance, winsorised_mean,
};

mod hypothesis;

pub use hypothesis::{
    Alternative, ChiSquaredTest, Contingency, FisherExact, KsTest, MannWhitney, ShapiroWilk, TTest,
    Wilcoxon, Zeros, chi_squared_independence, chi_squared_test, fisher_exact, kolmogorov_cdf,
    kolmogorov_sf, ks_cdf, ks_one_sided_sf, ks_sf, ks_test, ks_test_cdf, ks_test_two_sample,
    mann_whitney_u, paired_t_test, shapiro_wilk, t_test, t_test_two_sample, welch_t_test, wilcoxon,
    wilcoxon_paired,
};

mod interval;
mod regression;

pub use interval::{
    Interval, ProportionMethod, mean_difference_interval, mean_difference_interval_from,
    mean_interval, mean_interval_from, mean_interval_z, mean_interval_z_from, poisson_interval,
    proportion_interval, variance_interval, variance_interval_from,
};
pub use regression::{Prediction, Regression, SimpleRegression, ols, simple_regression, wls};

use crate::math::random::Rng;
pub use crate::math::special::Real;

/// A distribution on the real line with a density.
///
/// `T` is `f32` or `f64`. No method checks its distribution's parameters, which were checked when
/// it was made. A NaN argument gives NaN. Outside the support the density is 0 (`ln_pdf` is
/// `−∞`), and `cdf` and `sf` are 0 and 1 below it, 1 and 0 above.
pub trait Continuous<T: Real> {
    /// The probability density at `x`.
    fn pdf(&self, x: T) -> T;

    /// The logarithm of the density at `x`, computed as such: it holds where the density
    /// underflows or overflows.
    fn ln_pdf(&self, x: T) -> T;

    /// The distribution function `P(X ≤ x)`.
    fn cdf(&self, x: T) -> T;

    /// The survival function `P(X > x)`, the upper tail computed as such and not as `1 − cdf`.
    fn sf(&self, x: T) -> T;

    /// The quantile function, the inverse of [`cdf`](Continuous::cdf): the `x` with
    /// `P(X ≤ x) = p`. The ends of the support at `p = 0` and `p = 1` (infinite where it is
    /// unbounded), NaN for a `p` outside `[0, 1]`.
    fn quantile(&self, p: T) -> T;

    /// The inverse survival function: the `x` with `P(X > x) = q`. It is `quantile(1 − q)`
    /// without the subtraction, which loses a small `q`.
    fn isf(&self, q: T) -> T;
}

/// A distribution on the integers.
///
/// `T`, the type of the probabilities and of the parameters, is `f32` or `f64`. The values are
/// `i64`: a `k` outside the support has the probability 0.
pub trait Discrete<T: Real> {
    /// The probability of `k`.
    fn pmf(&self, k: i64) -> T;

    /// The logarithm of the probability of `k`, computed as such; `−∞` outside the support.
    fn ln_pmf(&self, k: i64) -> T;

    /// The distribution function `P(X ≤ k)`.
    fn cdf(&self, k: i64) -> T;

    /// The survival function `P(X > k)`, the upper tail computed as such.
    fn sf(&self, k: i64) -> T;

    /// The quantile: the least `k` with `P(X ≤ k) ≥ p`. `None` for a `p` that is NaN or outside
    /// `[0, 1]`, and where no such `k` exists (`p = 1` on an unbounded support).
    fn quantile(&self, p: T) -> Option<i64>;

    /// The inverse survival function: the least `k` with `P(X > k) ≤ q`. `None` for a `q` that is
    /// NaN or outside `[0, 1]`, and where no such `k` exists (`q = 0` on an unbounded support).
    fn isf(&self, q: T) -> Option<i64>;
}

/// The moments of a distribution and its entropy.
///
/// A moment that does not exist is NaN (the mean of a Cauchy distribution), and one that is
/// infinite is `∞`.
pub trait Moments<T: Real> {
    /// The mean `E[X]`.
    fn mean(&self) -> T;

    /// The variance `E[(X − μ)²]`.
    fn variance(&self) -> T;

    /// The standard deviation, the square root of the variance.
    fn std_dev(&self) -> T {
        self.variance().sqrt()
    }

    /// The skewness `E[(X − μ)³]/σ³`.
    fn skewness(&self) -> T;

    /// The excess kurtosis `E[(X − μ)⁴]/σ⁴ − 3`: 0 for a normal distribution.
    fn kurtosis(&self) -> T;

    /// The entropy in nats: `−∫ f ln f` of a density (the differential entropy, which may be
    /// negative), `−Σ p ln p` of a discrete distribution.
    fn entropy(&self) -> T;
}

/// A distribution that can be sampled.
///
/// The draws of a seed are the same on every platform.
pub trait Sample {
    /// The type of a draw: the float type of a continuous distribution, `i64` for a discrete
    /// one, `usize` (an index) for [`Categorical`].
    type Value;

    /// One draw.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value;

    /// Fills `out` with draws: the same values, in order, as that many calls of
    /// [`sample`](Sample::sample).
    fn fill<R: Rng + ?Sized>(&self, rng: &mut R, out: &mut [Self::Value]) {
        for v in out {
            *v = self.sample(rng);
        }
    }
}
