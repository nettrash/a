// Boost references (header-only): Boost.Math's distributions, Boost.Random's generators and
// samplers, Boost.Accumulators.
//
// Distribution functions: batch loops over the harness's records, T[4] in and out. A record is
// the argument in x[0] and the distribution's parameters, as `a` takes them, in x[1..3] (the same
// for every record of a batch): the distribution is made once a batch, as ours is made once.
//
// Policy: no promotion of double to long double (on aarch64 macOS long double is double anyway),
// float promoted to double (Boost's default, and what the crate does for f32), every error
// ignored (NaN/inf results, no exceptions or errno), and a discrete quantile rounded up to the
// least k whose distribution function reaches p (`a`'s definition).
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <boost/accumulators/accumulators.hpp>
#include <boost/accumulators/statistics/kurtosis.hpp>
#include <boost/accumulators/statistics/mean.hpp>
#include <boost/accumulators/statistics/skewness.hpp>
#include <boost/accumulators/statistics/stats.hpp>
#include <boost/accumulators/statistics/variance.hpp>
#include <boost/math/distributions.hpp>
#include <boost/random/bernoulli_distribution.hpp>
#include <boost/random/beta_distribution.hpp>
#include <boost/random/binomial_distribution.hpp>
#include <boost/random/cauchy_distribution.hpp>
#include <boost/random/chi_squared_distribution.hpp>
#include <boost/random/discrete_distribution.hpp>
#include <boost/random/exponential_distribution.hpp>
#include <boost/random/fisher_f_distribution.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/geometric_distribution.hpp>
#include <boost/random/laplace_distribution.hpp>
#include <boost/random/lognormal_distribution.hpp>
#include <boost/random/negative_binomial_distribution.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/poisson_distribution.hpp>
#include <boost/random/splitmix64.hpp>
#include <boost/random/student_t_distribution.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/weibull_distribution.hpp>
#include <boost/random/xoshiro.hpp>

namespace bm = boost::math;
namespace br = boost::random;
using namespace boost::math::policies;

typedef policy<promote_double<false>, domain_error<ignore_error>, pole_error<ignore_error>,
               overflow_error<ignore_error>, evaluation_error<ignore_error>,
               rounding_error<ignore_error>, indeterminate_result_error<ignore_error>,
               discrete_quantile<integer_round_up>>
    Pol;

// The distributions' codes (src/lib.rs, `Dist`) and the operations' (`Op`).
enum { NORMAL, LOGNORMAL, EXPONENTIAL, GAMMA, CHISQ, BETA, STUDENT, FISHER, WEIBULL, CAUCHY,
       LOGISTIC, LAPLACE, PARETO, UNIFORM, BERNOULLI, BINOMIAL, POISSON, NEGBIN, GEOMETRIC,
       HYPERGEOMETRIC, DISCRETE_UNIFORM };
enum { PDF, LN_PDF, CDF, SF, QUANTILE, ISF };

template <class D, class T>
static int run(int op, const D &d, const T (*in)[4], T (*out)[4], std::size_t n) {
  switch (op) {
    case PDF: for (std::size_t i = 0; i < n; ++i) out[i][0] = pdf(d, in[i][0]); return 1;
    case LN_PDF: for (std::size_t i = 0; i < n; ++i) out[i][0] = logpdf(d, in[i][0]); return 1;
    case CDF: for (std::size_t i = 0; i < n; ++i) out[i][0] = cdf(d, in[i][0]); return 1;
    case SF:
      for (std::size_t i = 0; i < n; ++i) out[i][0] = cdf(bm::complement(d, in[i][0]));
      return 1;
    case QUANTILE: for (std::size_t i = 0; i < n; ++i) out[i][0] = quantile(d, in[i][0]); return 1;
    case ISF:
      for (std::size_t i = 0; i < n; ++i) out[i][0] = quantile(bm::complement(d, in[i][0]));
      return 1;
    default: return 0;
  }
}

template <class T>
static int dist_of(int dist, int op, const T (*in)[4], T (*out)[4], std::size_t n) {
  // The parameters (n == 0 only asks whether the function exists).
  static const T one[4] = {T(0.5), T(1), T(1), T(1)};
  const T *x = n ? in[0] : one;
  const T a = x[1], b = x[2], c = x[3];
  switch (dist) {
    case NORMAL: return run(op, bm::normal_distribution<T, Pol>(a, b), in, out, n);
    case LOGNORMAL: return run(op, bm::lognormal_distribution<T, Pol>(a, b), in, out, n);
    case EXPONENTIAL: return run(op, bm::exponential_distribution<T, Pol>(a), in, out, n);
    // a's Gamma is (shape, rate), Boost's (shape, scale)
    case GAMMA: return run(op, bm::gamma_distribution<T, Pol>(a, T(1) / b), in, out, n);
    case CHISQ: return run(op, bm::chi_squared_distribution<T, Pol>(a), in, out, n);
    case BETA: return run(op, bm::beta_distribution<T, Pol>(a, b), in, out, n);
    case STUDENT: return run(op, bm::students_t_distribution<T, Pol>(a), in, out, n);
    case FISHER: return run(op, bm::fisher_f_distribution<T, Pol>(a, b), in, out, n);
    case WEIBULL: return run(op, bm::weibull_distribution<T, Pol>(a, b), in, out, n);
    case CAUCHY: return run(op, bm::cauchy_distribution<T, Pol>(a, b), in, out, n);
    case LOGISTIC: return run(op, bm::logistic_distribution<T, Pol>(a, b), in, out, n);
    case LAPLACE: return run(op, bm::laplace_distribution<T, Pol>(a, b), in, out, n);
    case PARETO: return run(op, bm::pareto_distribution<T, Pol>(a, b), in, out, n);
    case UNIFORM: return run(op, bm::uniform_distribution<T, Pol>(a, b), in, out, n);
    case BINOMIAL: return run(op, bm::binomial_distribution<T, Pol>(a, b), in, out, n);
    case POISSON: return run(op, bm::poisson_distribution<T, Pol>(a), in, out, n);
    case NEGBIN: return run(op, bm::negative_binomial_distribution<T, Pol>(a, b), in, out, n);
    case GEOMETRIC: return run(op, bm::geometric_distribution<T, Pol>(a), in, out, n);
    // a's Hypergeometric is (population, successes, draws), Boost's (successes, draws, population)
    case HYPERGEOMETRIC:
      return run(op,
                 bm::hypergeometric_distribution<T, Pol>(static_cast<std::uint64_t>(b),
                                                         static_cast<std::uint64_t>(c),
                                                         static_cast<std::uint64_t>(a)),
                 in, out, n);
    default: return 0;
  }
}

extern "C" int r_boost_dist(int dist, int op, const double (*in)[4], double (*out)[4],
                            std::size_t n) {
  return dist_of<double>(dist, op, in, out, n);
}

extern "C" int r_boost_dist32(int dist, int op, const float (*in)[4], float (*out)[4],
                              std::size_t n) {
  return dist_of<float>(dist, op, in, out, n);
}

// ---------------------------------------------------------------- generators

typedef br::xoshiro256mm Xo; // xoshiro256**

extern "C" void *r_boost_xoshiro_new(std::uint64_t seed) { return new Xo(seed); }
extern "C" void *r_boost_splitmix_new(std::uint64_t seed) { return new br::splitmix64(seed); }

template <class E> static void words(E &e, std::uint64_t *out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) out[i] = e();
}
template <class E> static void reals(E &e, double *out, std::size_t n) {
  br::uniform_01<double> u;
  for (std::size_t i = 0; i < n; ++i) out[i] = u(e);
}

extern "C" void r_boost_xoshiro_u64(void *e, std::uint64_t *out, std::size_t n) {
  words(*static_cast<Xo *>(e), out, n);
}
extern "C" void r_boost_xoshiro_f64(void *e, double *out, std::size_t n) {
  reals(*static_cast<Xo *>(e), out, n);
}
extern "C" void r_boost_splitmix_u64(void *e, std::uint64_t *out, std::size_t n) {
  words(*static_cast<br::splitmix64 *>(e), out, n);
}
extern "C" void r_boost_splitmix_f64(void *e, double *out, std::size_t n) {
  reals(*static_cast<br::splitmix64 *>(e), out, n);
}
extern "C" void r_boost_xoshiro_below(void *e, std::uint64_t bound, std::uint64_t *out,
                                      std::size_t n) {
  Xo &g = *static_cast<Xo *>(e);
  br::uniform_int_distribution<std::uint64_t> d(0, bound - 1);
  for (std::size_t i = 0; i < n; ++i) out[i] = d(g);
}

// ---------------------------------------------------------------- samplers

#define DRAW(...) \
  { __VA_ARGS__; for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(d(g)); return 1; }

// Draws of xoshiro256** through Boost.Random's distributions; 0 for one it does not have.
extern "C" int r_boost_sample(void *e, int dist, double a, double b, double c, double *out,
                              std::size_t n) {
  Xo &g = *static_cast<Xo *>(e);
  (void)c;
  typedef std::int64_t I;
  switch (dist) {
    case NORMAL: DRAW(br::normal_distribution<double> d(a, b))
    case LOGNORMAL: DRAW(br::lognormal_distribution<double> d(a, b))
    case EXPONENTIAL: DRAW(br::exponential_distribution<double> d(a))
    case GAMMA: DRAW(br::gamma_distribution<double> d(a, 1.0 / b))
    case CHISQ: DRAW(br::chi_squared_distribution<double> d(a))
    case BETA: DRAW(br::beta_distribution<double> d(a, b))
    case STUDENT: DRAW(br::student_t_distribution<double> d(a))
    case FISHER: DRAW(br::fisher_f_distribution<double> d(a, b))
    case WEIBULL: DRAW(br::weibull_distribution<double> d(a, b))
    case CAUCHY: DRAW(br::cauchy_distribution<double> d(a, b))
    case LAPLACE: DRAW(br::laplace_distribution<double> d(a, b))
    case UNIFORM: DRAW(br::uniform_real_distribution<double> d(a, b))
    case BERNOULLI: DRAW(br::bernoulli_distribution<double> d(a))
    case BINOMIAL: DRAW(br::binomial_distribution<I, double> d(static_cast<I>(a), b))
    case POISSON: DRAW(br::poisson_distribution<I, double> d(a))
    case NEGBIN:
      // Boost.Random's takes an integer number of successes
      if (a != std::floor(a)) return 0;
      DRAW(br::negative_binomial_distribution<I, double> d(static_cast<I>(a), b))
    // the failures before a success, as a's
    case GEOMETRIC: DRAW(br::geometric_distribution<I, double> d(a))
    case DISCRETE_UNIFORM:
      DRAW(br::uniform_int_distribution<I> d(static_cast<I>(a), static_cast<I>(b)))
    default: return 0;
  }
}

// Alias tables of k weights.
extern "C" void *r_boost_discrete_new(const double *w, std::size_t k) {
  return new br::discrete_distribution<std::int64_t, double>(w, w + k);
}
extern "C" void r_boost_discrete(void *e, void *t, double *out, std::size_t n) {
  Xo &g = *static_cast<Xo *>(e);
  auto &d = *static_cast<br::discrete_distribution<std::int64_t, double> *>(t);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(d(g));
}

// ---------------------------------------------------------------- running statistics

// Boost.Accumulators: n pushes into mean, variance, skewness and kurtosis, then the variance
// (of the population, as the library defines it).
extern "C" double r_boost_accumulate(const double *x, std::size_t n) {
  using namespace boost::accumulators;
  accumulator_set<double, stats<tag::mean, tag::variance, tag::skewness, tag::kurtosis>> acc;
  for (std::size_t i = 0; i < n; ++i) acc(x[i]);
  return variance(acc);
}
