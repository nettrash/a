//! Descriptive statistics of samples of `f32` and `f64`: sums and means, moments, order
//! statistics and quantiles, histograms, the empirical distribution function, covariance and
//! correlation, and the same for a stream.
//!
//! Everything here is re-exported from [`a::math::stats`](crate::math::stats).

mod correlation;
mod ecdf;
mod eft;
mod histogram;
mod moments;
mod order;
mod running;

pub use correlation::{
    Ties, correlation, correlation_matrix, covariance, covariance_matrix, kendall_tau,
    population_covariance, ranks, spearman_rho,
};
pub use ecdf::Ecdf;
pub use histogram::{BinRule, Histogram};
pub use moments::{
    Weights, geometric_mean, harmonic_mean, kurtosis, mean, population_std_dev,
    population_variance, sample_kurtosis, sample_skewness, skewness, std_dev, sum, variance,
    weighted_mean, weighted_sample_variance, weighted_variance,
};
pub use order::{
    QuantileMethod, iqr, mad, max, median, min, mode, percentile, quantile, quantile_by, quantiles,
    range, trimmed_mean, winsorised_mean,
};
pub use running::Running;
