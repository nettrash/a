/* GSL references.
 *
 * Distribution functions: batch loops over the harness's records, double[4] in and out. A record
 * is the argument in x[0] and the distribution's parameters, as `a` takes them, in x[1..3] (the
 * same for every record of a batch). r_gsl_dist returns 0 for a function GSL does not have.
 * Generators, samplers and statistics: one call per batch or per data set.
 * The error handler is switched off (r_gsl_init); the plain forms return NaN on an error. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <gsl/gsl_cdf.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_fit.h>
#include <gsl/gsl_histogram.h>
#include <gsl/gsl_multifit.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_rstat.h>
#include <gsl/gsl_sort.h>
#include <gsl/gsl_statistics_double.h>

typedef double V[4];

void r_gsl_init(void) { gsl_set_error_handler_off(); }

/* The distributions' codes (src/lib.rs, `Dist`) and the operations' (`Op`). */
enum { NORMAL, LOGNORMAL, EXPONENTIAL, GAMMA, CHISQ, BETA, STUDENT, FISHER, WEIBULL, CAUCHY,
       LOGISTIC, LAPLACE, PARETO, UNIFORM, BERNOULLI, BINOMIAL, POISSON, NEGBIN, GEOMETRIC,
       HYPERGEOMETRIC, DISCRETE_UNIFORM };
enum { PDF, LN_PDF, CDF, SF, QUANTILE, ISF };

#define K(d, o) ((d) * 8 + (o))
#define LOOP(expr) \
  { for (size_t i = 0; i < n; ++i) { const double *x = in[i]; out[i][0] = (expr); } return 1; }
/* The five functions of a continuous distribution. */
#define FIVE(d, pdf, p, q, pinv, qinv) \
  case K(d, PDF): LOOP(pdf) \
  case K(d, CDF): LOOP(p) \
  case K(d, SF): LOOP(q) \
  case K(d, QUANTILE): LOOP(pinv) \
  case K(d, ISF): LOOP(qinv)
#define U(v) ((unsigned int)(v))

int r_gsl_dist(int dist, int op, const V *in, V *out, size_t n) {
  switch (K(dist, op)) {
    FIVE(NORMAL, gsl_ran_gaussian_pdf(x[0] - x[1], x[2]), gsl_cdf_gaussian_P(x[0] - x[1], x[2]),
         gsl_cdf_gaussian_Q(x[0] - x[1], x[2]), x[1] + gsl_cdf_gaussian_Pinv(x[0], x[2]),
         x[1] + gsl_cdf_gaussian_Qinv(x[0], x[2]))
    FIVE(LOGNORMAL, gsl_ran_lognormal_pdf(x[0], x[1], x[2]), gsl_cdf_lognormal_P(x[0], x[1], x[2]),
         gsl_cdf_lognormal_Q(x[0], x[1], x[2]), gsl_cdf_lognormal_Pinv(x[0], x[1], x[2]),
         gsl_cdf_lognormal_Qinv(x[0], x[1], x[2]))
    FIVE(EXPONENTIAL, gsl_ran_exponential_pdf(x[0], 1.0 / x[1]),
         gsl_cdf_exponential_P(x[0], 1.0 / x[1]), gsl_cdf_exponential_Q(x[0], 1.0 / x[1]),
         gsl_cdf_exponential_Pinv(x[0], 1.0 / x[1]), gsl_cdf_exponential_Qinv(x[0], 1.0 / x[1]))
    FIVE(GAMMA, gsl_ran_gamma_pdf(x[0], x[1], 1.0 / x[2]), gsl_cdf_gamma_P(x[0], x[1], 1.0 / x[2]),
         gsl_cdf_gamma_Q(x[0], x[1], 1.0 / x[2]), gsl_cdf_gamma_Pinv(x[0], x[1], 1.0 / x[2]),
         gsl_cdf_gamma_Qinv(x[0], x[1], 1.0 / x[2]))
    FIVE(CHISQ, gsl_ran_chisq_pdf(x[0], x[1]), gsl_cdf_chisq_P(x[0], x[1]),
         gsl_cdf_chisq_Q(x[0], x[1]), gsl_cdf_chisq_Pinv(x[0], x[1]), gsl_cdf_chisq_Qinv(x[0], x[1]))
    FIVE(BETA, gsl_ran_beta_pdf(x[0], x[1], x[2]), gsl_cdf_beta_P(x[0], x[1], x[2]),
         gsl_cdf_beta_Q(x[0], x[1], x[2]), gsl_cdf_beta_Pinv(x[0], x[1], x[2]),
         gsl_cdf_beta_Qinv(x[0], x[1], x[2]))
    FIVE(STUDENT, gsl_ran_tdist_pdf(x[0], x[1]), gsl_cdf_tdist_P(x[0], x[1]),
         gsl_cdf_tdist_Q(x[0], x[1]), gsl_cdf_tdist_Pinv(x[0], x[1]), gsl_cdf_tdist_Qinv(x[0], x[1]))
    FIVE(FISHER, gsl_ran_fdist_pdf(x[0], x[1], x[2]), gsl_cdf_fdist_P(x[0], x[1], x[2]),
         gsl_cdf_fdist_Q(x[0], x[1], x[2]), gsl_cdf_fdist_Pinv(x[0], x[1], x[2]),
         gsl_cdf_fdist_Qinv(x[0], x[1], x[2]))
    /* a's Weibull is (shape, scale), GSL's (scale, shape) */
    FIVE(WEIBULL, gsl_ran_weibull_pdf(x[0], x[2], x[1]), gsl_cdf_weibull_P(x[0], x[2], x[1]),
         gsl_cdf_weibull_Q(x[0], x[2], x[1]), gsl_cdf_weibull_Pinv(x[0], x[2], x[1]),
         gsl_cdf_weibull_Qinv(x[0], x[2], x[1]))
    FIVE(CAUCHY, gsl_ran_cauchy_pdf(x[0] - x[1], x[2]), gsl_cdf_cauchy_P(x[0] - x[1], x[2]),
         gsl_cdf_cauchy_Q(x[0] - x[1], x[2]), x[1] + gsl_cdf_cauchy_Pinv(x[0], x[2]),
         x[1] + gsl_cdf_cauchy_Qinv(x[0], x[2]))
    FIVE(LOGISTIC, gsl_ran_logistic_pdf(x[0] - x[1], x[2]), gsl_cdf_logistic_P(x[0] - x[1], x[2]),
         gsl_cdf_logistic_Q(x[0] - x[1], x[2]), x[1] + gsl_cdf_logistic_Pinv(x[0], x[2]),
         x[1] + gsl_cdf_logistic_Qinv(x[0], x[2]))
    FIVE(LAPLACE, gsl_ran_laplace_pdf(x[0] - x[1], x[2]), gsl_cdf_laplace_P(x[0] - x[1], x[2]),
         gsl_cdf_laplace_Q(x[0] - x[1], x[2]), x[1] + gsl_cdf_laplace_Pinv(x[0], x[2]),
         x[1] + gsl_cdf_laplace_Qinv(x[0], x[2]))
    /* a's Pareto is (scale, shape), GSL's (shape, scale) */
    FIVE(PARETO, gsl_ran_pareto_pdf(x[0], x[2], x[1]), gsl_cdf_pareto_P(x[0], x[2], x[1]),
         gsl_cdf_pareto_Q(x[0], x[2], x[1]), gsl_cdf_pareto_Pinv(x[0], x[2], x[1]),
         gsl_cdf_pareto_Qinv(x[0], x[2], x[1]))
    FIVE(UNIFORM, gsl_ran_flat_pdf(x[0], x[1], x[2]), gsl_cdf_flat_P(x[0], x[1], x[2]),
         gsl_cdf_flat_Q(x[0], x[1], x[2]), gsl_cdf_flat_Pinv(x[0], x[1], x[2]),
         gsl_cdf_flat_Qinv(x[0], x[1], x[2]))
    /* discrete: probabilities and distribution functions only; a's Binomial is (n, p) */
    case K(BINOMIAL, PDF): LOOP(gsl_ran_binomial_pdf(U(x[0]), x[2], U(x[1])))
    case K(BINOMIAL, CDF): LOOP(gsl_cdf_binomial_P(U(x[0]), x[2], U(x[1])))
    case K(BINOMIAL, SF): LOOP(gsl_cdf_binomial_Q(U(x[0]), x[2], U(x[1])))
    case K(POISSON, PDF): LOOP(gsl_ran_poisson_pdf(U(x[0]), x[1]))
    case K(POISSON, CDF): LOOP(gsl_cdf_poisson_P(U(x[0]), x[1]))
    case K(POISSON, SF): LOOP(gsl_cdf_poisson_Q(U(x[0]), x[1]))
    case K(NEGBIN, PDF): LOOP(gsl_ran_negative_binomial_pdf(U(x[0]), x[2], x[1]))
    case K(NEGBIN, CDF): LOOP(gsl_cdf_negative_binomial_P(U(x[0]), x[2], x[1]))
    case K(NEGBIN, SF): LOOP(gsl_cdf_negative_binomial_Q(U(x[0]), x[2], x[1]))
    /* GSL's geometric distribution counts the trials (k >= 1), a's the failures */
    case K(GEOMETRIC, PDF): LOOP(gsl_ran_geometric_pdf(U(x[0]) + 1, x[1]))
    case K(GEOMETRIC, CDF): LOOP(gsl_cdf_geometric_P(U(x[0]) + 1, x[1]))
    case K(GEOMETRIC, SF): LOOP(gsl_cdf_geometric_Q(U(x[0]) + 1, x[1]))
    /* a's Hypergeometric is (population, successes, draws), GSL's (successes, failures, draws) */
    case K(HYPERGEOMETRIC, PDF):
      LOOP(gsl_ran_hypergeometric_pdf(U(x[0]), U(x[2]), U(x[1] - x[2]), U(x[3])))
    case K(HYPERGEOMETRIC, CDF):
      LOOP(gsl_cdf_hypergeometric_P(U(x[0]), U(x[2]), U(x[1] - x[2]), U(x[3])))
    case K(HYPERGEOMETRIC, SF):
      LOOP(gsl_cdf_hypergeometric_Q(U(x[0]), U(x[2]), U(x[1] - x[2]), U(x[3])))
    default: return 0;
  }
}

/* ---------------------------------------------------------------- generators */

/* kind 0: mt19937 (GSL's default), 1: taus2. Both give 32 bits a call. */
void *r_gsl_rng_new(int kind, uint64_t seed) {
  gsl_rng *r = gsl_rng_alloc(kind == 1 ? gsl_rng_taus2 : gsl_rng_mt19937);
  gsl_rng_set(r, (unsigned long)seed);
  return r;
}

void r_gsl_rng_u64(void *r, uint64_t *out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint64_t hi = gsl_rng_get(r);
    out[i] = (hi << 32) | (uint64_t)gsl_rng_get(r);
  }
}

void r_gsl_rng_f64(void *r, double *out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = gsl_rng_uniform(r);
}

void r_gsl_rng_below(void *r, uint64_t bound, uint64_t *out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = gsl_rng_uniform_int(r, (unsigned long)bound);
}

void r_gsl_shuffle(void *r, uint64_t *a, size_t n) { gsl_ran_shuffle(r, a, n, sizeof(uint64_t)); }

/* ---------------------------------------------------------------- samplers */

#define DRAW(expr) { for (size_t i = 0; i < n; ++i) out[i] = (expr); return 1; }

int r_gsl_sample(void *rng, int dist, double a, double b, double c, double *out, size_t n) {
  gsl_rng *r = rng;
  switch (dist) {
    case NORMAL: DRAW(a + gsl_ran_gaussian_ziggurat(r, b))
    case LOGNORMAL: DRAW(gsl_ran_lognormal(r, a, b))
    case EXPONENTIAL: DRAW(gsl_ran_exponential(r, 1.0 / a))
    case GAMMA: DRAW(gsl_ran_gamma(r, a, 1.0 / b))
    case CHISQ: DRAW(gsl_ran_chisq(r, a))
    case BETA: DRAW(gsl_ran_beta(r, a, b))
    case STUDENT: DRAW(gsl_ran_tdist(r, a))
    case FISHER: DRAW(gsl_ran_fdist(r, a, b))
    case WEIBULL: DRAW(gsl_ran_weibull(r, b, a))
    case CAUCHY: DRAW(a + gsl_ran_cauchy(r, b))
    case LOGISTIC: DRAW(a + gsl_ran_logistic(r, b))
    case LAPLACE: DRAW(a + gsl_ran_laplace(r, b))
    case PARETO: DRAW(gsl_ran_pareto(r, b, a))
    case UNIFORM: DRAW(gsl_ran_flat(r, a, b))
    case BERNOULLI: DRAW((double)gsl_ran_bernoulli(r, a))
    case BINOMIAL: DRAW((double)gsl_ran_binomial(r, b, U(a)))
    case POISSON: DRAW((double)gsl_ran_poisson(r, a))
    case NEGBIN: DRAW((double)gsl_ran_negative_binomial(r, b, a))
    case GEOMETRIC: DRAW((double)(gsl_ran_geometric(r, a) - 1))
    case HYPERGEOMETRIC: DRAW((double)gsl_ran_hypergeometric(r, U(b), U(a - b), U(c)))
    case DISCRETE_UNIFORM: DRAW(a + (double)gsl_rng_uniform_int(r, (unsigned long)(b - a + 1.0)))
    default: return 0;
  }
  (void)c;
}

/* Walker's alias tables of k weights. */
void *r_gsl_discrete_new(const double *w, size_t k) { return gsl_ran_discrete_preproc(k, w); }

void r_gsl_discrete(void *rng, void *g, double *out, size_t n) {
  for (size_t i = 0; i < n; ++i) out[i] = (double)gsl_ran_discrete(rng, g);
}

/* ---------------------------------------------------------------- descriptive statistics */

double r_gsl_mean(const double *x, size_t n) { return gsl_stats_mean(x, 1, n); }
double r_gsl_variance(const double *x, size_t n) { return gsl_stats_variance(x, 1, n); }
double r_gsl_skew(const double *x, size_t n) { return gsl_stats_skew(x, 1, n); }
double r_gsl_kurtosis(const double *x, size_t n) { return gsl_stats_kurtosis(x, 1, n); }

/* Both reorder `work`, a copy of the data. */
double r_gsl_median(double *work, size_t n) { return gsl_stats_median(work, 1, n); }
double r_gsl_quantile(double *work, size_t n, double p) {
  gsl_sort(work, 1, n);
  return gsl_stats_quantile_from_sorted_data(work, 1, n, p);
}

double r_gsl_mad0(const double *x, size_t n, double *work) { return gsl_stats_mad0(x, 1, n, work); }
double r_gsl_correlation(const double *x, const double *y, size_t n) {
  return gsl_stats_correlation(x, 1, y, 1, n);
}
/* work: 2n doubles */
double r_gsl_spearman(const double *x, const double *y, size_t n, double *work) {
  return gsl_stats_spearman(x, 1, y, 1, n, work);
}

/* A histogram of `bins` equal bins from the least to the largest datum; the count of bin `at`. */
double r_gsl_histogram(const double *x, size_t n, size_t bins, size_t at) {
  double lo, hi;
  gsl_stats_minmax(&lo, &hi, x, 1, n);
  gsl_histogram *h = gsl_histogram_alloc(bins);
  /* GSL's ranges exclude their upper end: the largest datum goes into the last bin so */
  gsl_histogram_set_ranges_uniform(h, lo, nextafter(hi, INFINITY));
  for (size_t i = 0; i < n; ++i) gsl_histogram_increment(h, x[i]);
  double c = gsl_histogram_get(h, at);
  gsl_histogram_free(h);
  return c;
}

/* Running statistics: n pushes, then the variance. */
double r_gsl_rstat(const double *x, size_t n) {
  gsl_rstat_workspace *w = gsl_rstat_alloc();
  for (size_t i = 0; i < n; ++i) gsl_rstat_add(x[i], w);
  double v = gsl_rstat_variance(w);
  gsl_rstat_free(w);
  return v;
}

/* ---------------------------------------------------------------- regression */

/* y = c0 + c1 x; the slope. */
double r_gsl_fit_linear(const double *x, const double *y, size_t n) {
  double c0, c1, cov00, cov01, cov11, sumsq;
  gsl_fit_linear(x, 1, y, 1, n, &c0, &c1, &cov00, &cov01, &cov11, &sumsq);
  return c1;
}

/* Least squares of the n x p design `x` (row-major, its column of ones included) by GSL's
 * multifit (a Jacobi SVD): the coefficients into `coef`, the covariance computed too. */
int r_gsl_multifit(const double *x, const double *y, size_t n, size_t p, double *coef) {
  gsl_matrix_const_view xv = gsl_matrix_const_view_array(x, n, p);
  gsl_vector_const_view yv = gsl_vector_const_view_array(y, n);
  gsl_vector_view cv = gsl_vector_view_array(coef, p);
  gsl_matrix *cov = gsl_matrix_alloc(p, p);
  gsl_multifit_linear_workspace *w = gsl_multifit_linear_alloc(n, p);
  double chisq;
  int st = gsl_multifit_linear(&xv.matrix, &yv.vector, &cv.vector, cov, &chisq, w);
  gsl_multifit_linear_free(w);
  gsl_matrix_free(cov);
  return st;
}
