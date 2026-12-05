//! The continuous distributions.

mod beta;
mod cauchy;
mod chi_squared;
mod exponential;
mod fisher_f;
mod gamma;
mod laplace;
mod logistic;
mod lognormal;
mod normal;
mod pareto;
mod student_t;
mod uniform;
mod weibull;

pub use beta::Beta;
pub use cauchy::Cauchy;
pub use chi_squared::ChiSquared;
pub use exponential::Exponential;
pub use fisher_f::FisherF;
pub use gamma::Gamma;
pub use laplace::Laplace;
pub use logistic::Logistic;
pub use lognormal::LogNormal;
pub use normal::Normal;
pub use pareto::Pareto;
pub use student_t::StudentT;
pub use uniform::Uniform;
pub use weibull::Weibull;
