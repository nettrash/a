// Boost.Math's quantiles for gen_q.py: reads `name a b c p` (the floats as the 16 hex digits of
// their bits), writes `quantile isf` in the same form. A discrete quantile is the least `k` with
// `cdf(k) >= p`, and its complement the least `k` with `sf(k) <= q` (integer_round_up; the
// geometric distribution's come back as reals and are rounded up here).
#include <boost/math/distributions.hpp>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

using namespace boost::math;
using namespace boost::math::policies;
typedef policy<domain_error<ignore_error>, pole_error<ignore_error>, overflow_error<ignore_error>,
               policies::evaluation_error<ignore_error>, discrete_quantile<integer_round_up>>
    P;

static double from_bits(const std::string& s) {
    uint64_t u = std::strtoull(s.c_str(), nullptr, 16);
    double x;
    std::memcpy(&x, &u, 8);
    return x;
}

static void put(double q, double i) {
    uint64_t a, b;
    std::memcpy(&a, &q, 8);
    std::memcpy(&b, &i, 8);
    std::printf("%016" PRIx64 " %016" PRIx64 "\n", a, b);
}

template <class D> static void both(const D& d, double p) {
    put(quantile(d, p), quantile(complement(d, p)));
}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string name, t;
        double v[4];
        int n = 0;
        in >> name;
        while (n < 4 && in >> t) v[n++] = from_bits(t);
        double a = v[0], b = v[1], c = v[2], p = v[n - 1];
        if (name == "normal") both(normal_distribution<double, P>(a, b), p);
        else if (name == "lognormal") both(lognormal_distribution<double, P>(a, b), p);
        else if (name == "student_t") both(students_t_distribution<double, P>(a), p);
        else if (name == "chi_squared") both(chi_squared_distribution<double, P>(a), p);
        else if (name == "fisher_f") both(fisher_f_distribution<double, P>(a, b), p);
        else if (name == "gamma") both(gamma_distribution<double, P>(a, b), p);
        else if (name == "beta") both(beta_distribution<double, P>(a, b), p);
        else if (name == "exponential") both(exponential_distribution<double, P>(a), p);
        else if (name == "weibull") both(weibull_distribution<double, P>(a, b), p);
        else if (name == "cauchy") both(cauchy_distribution<double, P>(a, b), p);
        else if (name == "logistic") both(logistic_distribution<double, P>(a, b), p);
        else if (name == "laplace") both(laplace_distribution<double, P>(a, b), p);
        else if (name == "pareto") both(pareto_distribution<double, P>(a, b), p);
        else if (name == "uniform") both(uniform_distribution<double, P>(a, b), p);
        else if (name == "binomial") both(binomial_distribution<double, P>(a, b), p);
        else if (name == "poisson") both(poisson_distribution<double, P>(a), p);
        else if (name == "negative_binomial") both(negative_binomial_distribution<double, P>(a, b), p);
        else if (name == "geometric") {
            geometric_distribution<double, P> d(a);
            put(std::ceil(quantile(d, p)), std::ceil(quantile(complement(d, p))));
        }
        else if (name == "hypergeometric")
            both(hypergeometric_distribution<double, P>((uint64_t)b, (uint64_t)c, (uint64_t)a), p);
        else {
            std::fprintf(stderr, "no distribution %s\n", name.c_str());
            return 1;
        }
    }
    return 0;
}
