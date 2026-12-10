"""The reference data of the regression and the confidence intervals (mpmath).

Run from this directory: `python3 gen_f1.py` (or `python3 gen_f1.py regression` and
`python3 gen_f1.py intervals` for a part). It needs mpmath and, for the starting points of
the quantiles and the condition numbers of the designs, NumPy and SciPy. The data are
deterministic.

The intervals are in the format of the special-function data (`../../special/data/
gen_common.py`, read by `../../special/common.rs`), `arguments : references`, computed with
256 bits; a quantile is the root of its distribution function (the incomplete beta and gamma
functions of `gen_b.py` and `gen_stats.py`, continued fractions and series in mpmath's
arithmetic), found by Newton's iteration from SciPy's value and checked against the function:

* `interval_mean_<type>.txt`: `n mean sd level : t_lower t_upper z_lower z_upper`, Student's
  interval of the mean and the normal one with `sigma = sd`;
* `interval_variance_<type>.txt`: `n variance level : lower upper`;
* `interval_welch_<type>.txt`: `n1 mean1 sd1 n2 mean2 sd2 level : lower upper`;
* `interval_proportion_<type>.txt`: `k n level : ` the lower and the upper end by Wilson,
  by Wilson with the continuity correction (Newcombe's formula as he wrote it), by Agresti
  and Coull and by Wald;
* `interval_exact_<type>.txt`: `k n level : cp_lower cp_upper garwood_lower garwood_upper`,
  the interval of Clopper and Pearson for `k` successes in `n` trials and Garwood's for a
  Poisson count of `k`;
* `interval_data_<type>.txt`: `level sigma m x1 … xm y1 … : t_lower t_upper z_lower z_upper
  var_lower var_upper welch_lower welch_upper`, the intervals of the sample `x` (the normal
  one with the known `sigma`) and Welch's of `x` and `y`, from the exact mean and variance
  of the floats.

The regressions are in a format of their own, `regression_<type>.txt`, read by
`../regression.rs`: a case is the lines from `case <name>` to `end`, each `key words…`, a word
the 16 hexadecimal digits of the bits of an f64. `dims` has the integers `n k intercept
weighted exact` in decimal (`k` the columns of the design without the intercept, `exact` 1 for
a fit without error); `x` is the design row after row, `y` the response, `w` the weights (if
weighted), `level` the level of the intervals, `x0` a new observation and `kappa` the
condition number of the scaled design (the columns scaled to a largest element in `[1, 2)`,
the rows by the roots of the weights), from NumPy. Every other key is a list of reference
values as double-doubles `hi lo`: `beta`, `se`, `t`, `p` (the two-sided p-values), `pcond`
(the condition of each p-value in its t statistic, `|t f(t)/sf(t)|`), `scalars` (`rss tss
sigma r2 adj_r2 f f_p f_cond`), `cov` (row after row), `leverage`, `fitted`, `resid`, `ci`
(`lower upper` of each coefficient) and `pred` (`value std_error conf_lower conf_upper
pred_lower pred_upper` at `x0`). The references are the solution of the normal equations
`XᵀWX β = XᵀWy` in arithmetic of 600 bits on the exact values of the floats, which is exact
to far beyond a double-double for these designs, and the t and F tails from the incomplete
beta function of `gen_b.py`.

The designs: random ones of 3 to 64 rows and 1 to 8 columns; one of 520 rows, which the
decomposition takes by blocks; polynomials on `[-9, -3]`, as NIST's Filip
but with our own abscissae and responses, whose condition numbers run from 70 to `10¹⁴`
(degree 2 to 14);
Wampler's polynomials 1 and 2 of the NIST StRD (`y = Σ xʲ` and `y = Σ (x/10)ʲ` for `x = 0 …
20`, degree 5, both without error: the certified coefficients are 1 and `10⁻ʲ`) and the same
with errors added; a collinear design of trends as Longley's; data at the ends of the float
range; weights over twenty decades and weights of zero. The NIST files themselves are not
used: none was to hand offline.
"""

import math
import os
import random
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath
import numpy
import scipy.stats

from gen_b import ibeta_pair
from gen_common import bits, dd, to_f32, write
from gen_stats import gamma_pq

mp = mpmath.mp
mpf = mpmath.mpf

HERE = os.path.dirname(os.path.abspath(__file__))


def as_type(x, single):
    return to_f32(x) if single else float(x)


def suffix(single):
    return "f32" if single else "f64"


# ---------------------------------------------------------------------------------------------
# Tails and quantiles.


def norm_sf(x):
    return mpmath.erfc(x / mpmath.sqrt(2)) / 2


def norm_pdf(x):
    return mpmath.exp(-x * x / 2) / mpmath.sqrt(2 * mpmath.pi)


def t_sf(x, nu):
    """The upper tail of Student's t at x ≥ 0."""
    if x == 0:
        return mpf(1) / 2
    return ibeta_pair(nu / 2, mpf(1) / 2, nu / (nu + x * x), x * x / (nu + x * x))[0] / 2


def t_pdf(x, nu):
    return mpmath.exp(
        mpmath.loggamma((nu + 1) / 2)
        - mpmath.loggamma(nu / 2)
        - mpmath.log(nu * mpmath.pi) / 2
        - (nu + 1) / 2 * mpmath.log1p(x * x / nu)
    )


def f_sf(x, d1, d2):
    return ibeta_pair(d1 / 2, d2 / 2, d1 * x / (d2 + d1 * x), d2 / (d2 + d1 * x))[1]


def f_pdf(x, d1, d2):
    return mpmath.exp(
        (d1 / 2) * mpmath.log(d1)
        + (d2 / 2) * mpmath.log(d2)
        + (d1 / 2 - 1) * mpmath.log(x)
        - ((d1 + d2) / 2) * mpmath.log(d2 + d1 * x)
        - (mpmath.loggamma(d1 / 2) + mpmath.loggamma(d2 / 2) - mpmath.loggamma((d1 + d2) / 2))
    )


def gamma_cdf(x, a):
    return gamma_pq(a, x)[0]


def gamma_sf(x, a):
    return gamma_pq(a, x)[1]


def gamma_pdf(x, a):
    return mpmath.exp((a - 1) * mpmath.log(x) - x - mpmath.loggamma(a))


def beta_cdf(x, a, b):
    return ibeta_pair(a, b, x, 1 - x)[0]


def beta_sf(x, a, b):
    return ibeta_pair(a, b, x, 1 - x)[1]


def beta_pdf(x, a, b):
    return mpmath.exp(
        (a - 1) * mpmath.log(x)
        + (b - 1) * mpmath.log1p(-x)
        - (mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b))
    )


def root(tail, slope, target, start, lo, hi):
    """The x in (lo, hi) with tail(x) = target, by Newton's iteration from `start` (bisecting
    when a step leaves the interval), checked to 2⁻²⁰⁰ of the target."""
    x = mpf(start)
    if not (lo < x < hi):
        x = (lo + hi) / 2 if hi != mpmath.inf else lo + 1
    for _ in range(200):
        d = (tail(x) - target) / slope(x)
        y = x - d
        if y <= lo:
            y = (x + lo) / 2
        elif y >= hi:
            y = (x + hi) / 2
        if abs(y - x) <= abs(y) * mpf(2) ** -230:
            x = y
            break
        x = y
    assert abs(tail(x) - target) <= abs(target) * mpf(2) ** -200, (start, x, target)
    return x


def norm_isf(q):
    return root(norm_sf, lambda x: -norm_pdf(x), q, scipy.stats.norm.isf(float(q)), -mpmath.inf, mpmath.inf)


def t_isf(q, nu):
    """For q < 1/2."""
    return root(
        lambda x: t_sf(x, nu),
        lambda x: -t_pdf(x, nu),
        q,
        scipy.stats.t.isf(float(q), float(nu)),
        mpf(0),
        mpmath.inf,
    )


def chi2_points(q, k):
    """The lower and the upper q point of chi-squared of k degrees of freedom."""
    a = mpf(k) / 2
    lower = root(lambda x: gamma_cdf(x, a), lambda x: gamma_pdf(x, a), q, scipy.stats.gamma.ppf(float(q), float(a)), mpf(0), mpmath.inf)
    upper = root(lambda x: gamma_sf(x, a), lambda x: -gamma_pdf(x, a), q, scipy.stats.gamma.isf(float(q), float(a)), mpf(0), mpmath.inf)
    return 2 * lower, 2 * upper


def tail_of(level):
    """(1 − level)/2 of the float `level`, exactly."""
    return (1 - mpf(level)) / 2


LEVELS = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 0.6827, 0.9545, 0.75]


def level_of(rng, single):
    u = rng.random()
    if u < 0.6:
        level = rng.choice(LEVELS)
    elif u < 0.9:
        level = rng.uniform(0.5, 0.9999)
    else:
        level = 1 - 10 ** rng.uniform(-9, -3)
    level = as_type(level, single)
    return level if level < 1 else as_type(0.999, single)


def magnitude(rng, single, lo=-6, hi=6):
    return as_type(rng.choice([-1, 1]) * 10 ** rng.uniform(lo, hi), single)


# ---------------------------------------------------------------------------------------------
# The intervals from summaries.


def mean_ends(n, m, s, q, nu=None):
    t = t_isf(q, mpf(n - 1) if nu is None else nu)
    half = t * s / mpmath.sqrt(n)
    return m - half, m + half


def gen_mean(single):
    rng = random.Random(0xF101 + single)
    rows = []
    for i in range(80 if single else 160):
        n = rng.choice([2, 3, 4, 5, 8, 10, 20, 30, 61, 100, 1000, 10**4, 10**5])
        if i % 7 == 0:
            n = rng.randint(2, 500)
        s = abs(magnitude(rng, single, -4, 4))
        kind = i % 5
        if kind == 0:
            m = 0.0
        elif kind == 1:
            # A mean of the order of the half-width, so that an end is near 0.
            m = as_type(float(s) / math.sqrt(n) * rng.uniform(1.5, 3.0), single)
        else:
            m = magnitude(rng, single, -3, 5)
        if kind == 4 and i % 2 == 0:
            s = 0.0
        level = level_of(rng, single)
        q = tail_of(level)
        mm, ss = mpf(m), mpf(s)
        lo, hi = mean_ends(n, mm, ss, q)
        z = norm_isf(q) * ss / mpmath.sqrt(n)
        rows.append(([float(n), m, s, level], [lo, hi, mm - z, mm + z]))
    write(
        os.path.join(HERE, f"interval_mean_{suffix(single)}.txt"),
        "gen_f1.py: n mean sd level : t_lower t_upper z_lower z_upper",
        rows,
    )


def gen_variance(single):
    rng = random.Random(0xF102 + single)
    rows = []
    for i in range(60 if single else 120):
        n = rng.choice([2, 3, 4, 5, 8, 10, 20, 30, 61, 100, 1000, 10**4, 10**5])
        if i % 5 == 0:
            n = rng.randint(2, 300)
        v = abs(magnitude(rng, single, -8, 8))
        level = level_of(rng, single)
        q = tail_of(level)
        low, high = chi2_points(q, n - 1)
        total = (n - 1) * mpf(v)
        rows.append(([float(n), v, level], [total / high, total / low]))
    write(
        os.path.join(HERE, f"interval_variance_{suffix(single)}.txt"),
        "gen_f1.py: n variance level : lower upper",
        rows,
    )


def welch_ends(n1, m1, v1, n2, m2, v2, q):
    """Welch's interval from the means and the variances (mpmath values)."""
    a, b = v1 / n1, v2 / n2
    v = a + b
    d = m1 - m2
    if v == 0:
        return d, d
    nu = v * v / (a * a / (n1 - 1) + b * b / (n2 - 1))
    half = t_isf(q, nu) * mpmath.sqrt(v)
    return d - half, d + half


def gen_welch(single):
    rng = random.Random(0xF103 + single)
    rows = []
    for i in range(60 if single else 120):
        n1 = rng.choice([2, 3, 5, 8, 12, 30, 100, 1000])
        n2 = rng.choice([2, 3, 5, 9, 15, 40, 200, 5000])
        s1 = abs(magnitude(rng, single, -2, 3))
        s2 = as_type(float(s1) * 10 ** rng.uniform(-2, 2), single)
        m1 = magnitude(rng, single, -2, 4)
        m2 = as_type(float(m1) * rng.uniform(0.5, 1.5), single) if i % 3 else magnitude(rng, single, -2, 4)
        if i % 17 == 0:
            s2 = 0.0
        level = level_of(rng, single)
        q = tail_of(level)
        lo, hi = welch_ends(n1, mpf(m1), mpf(s1) ** 2, n2, mpf(m2), mpf(s2) ** 2, q)
        rows.append(([float(n1), m1, s1, float(n2), m2, s2, level], [lo, hi]))
    write(
        os.path.join(HERE, f"interval_welch_{suffix(single)}.txt"),
        "gen_f1.py: n1 mean1 sd1 n2 mean2 sd2 level : lower upper",
        rows,
    )


def counts(rng, top):
    """Successes and trials: small ones, the ends k = 0, 1, n − 1, n and large ones."""
    u = rng.random()
    if u < 0.35:
        n = rng.randint(1, 30)
    elif u < 0.7:
        n = rng.randint(31, 2000)
    else:
        n = int(10 ** rng.uniform(3.3, top))
    v = rng.random()
    if v < 0.1:
        k = 0
    elif v < 0.2:
        k = n
    elif v < 0.3:
        k = min(n, 1)
    elif v < 0.4:
        k = max(0, n - 1)
    elif v < 0.6:
        k = min(n, int(n * 10 ** rng.uniform(-4, 0)))
    else:
        k = rng.randint(0, n)
    return k, n


def gen_proportion(single):
    rng = random.Random(0xF104 + single)
    rows = []
    for _ in range(110 if single else 220):
        k, n = counts(rng, 12)
        level = level_of(rng, single)
        z = norm_isf(tail_of(level))
        kk, nn = mpf(k), mpf(n)
        p = kk / nn
        z2 = z * z
        # Wilson, as the root of the score equation is usually written.
        centre = (p + z2 / (2 * nn)) / (1 + z2 / nn)
        half = z / (1 + z2 / nn) * mpmath.sqrt(p * (1 - p) / nn + z2 / (4 * nn * nn))
        w_lo, w_hi = centre - half, centre + half
        # Newcombe (1998), method 4.
        if k == 0:
            c_lo = mpf(0)
        else:
            c_lo = (2 * nn * p + z2 - (z * mpmath.sqrt(z2 - 1 / nn + 4 * nn * p * (1 - p) + (4 * p - 2)) + 1)) / (2 * (nn + z2))
            c_lo = max(mpf(0), c_lo)
        if k == n:
            c_hi = mpf(1)
        else:
            c_hi = (2 * nn * p + z2 + (z * mpmath.sqrt(z2 - 1 / nn + 4 * nn * p * (1 - p) - (4 * p - 2)) + 1)) / (2 * (nn + z2))
            c_hi = min(mpf(1), c_hi)
        # Agresti and Coull.
        wide = nn + z2
        pt = (kk + z2 / 2) / wide
        h = z * mpmath.sqrt(pt * (1 - pt) / wide)
        a_lo, a_hi = max(mpf(0), pt - h), min(mpf(1), pt + h)
        # Wald.
        h = z * mpmath.sqrt(p * (1 - p) / nn)
        d_lo, d_hi = max(mpf(0), p - h), min(mpf(1), p + h)
        if k == 0:
            w_lo = mpf(0)
        if k == n:
            w_hi = mpf(1)
        rows.append(([float(k), float(n), level], [w_lo, w_hi, c_lo, c_hi, a_lo, a_hi, d_lo, d_hi]))
    write(
        os.path.join(HERE, f"interval_proportion_{suffix(single)}.txt"),
        "gen_f1.py: k n level : wilson_lower wilson_upper corrected_lower corrected_upper "
        "agresti_coull_lower agresti_coull_upper wald_lower wald_upper",
        rows,
    )


def gen_exact(single):
    rng = random.Random(0xF105 + single)
    rows = []
    for _ in range(80 if single else 160):
        k, n = counts(rng, 5)
        level = level_of(rng, single)
        q = tail_of(level)
        kk, mm = mpf(k), mpf(n - k)
        if k == 0:
            lo = mpf(0)
        else:
            a, b = kk, mm + 1
            lo = root(lambda x: beta_cdf(x, a, b), lambda x: beta_pdf(x, a, b), q, scipy.stats.beta.ppf(float(q), k, n - k + 1), mpf(0), mpf(1))
        if k == n:
            hi = mpf(1)
        else:
            a, b = kk + 1, mm
            hi = root(lambda x: beta_sf(x, a, b), lambda x: -beta_pdf(x, a, b), q, scipy.stats.beta.isf(float(q), k + 1, n - k), mpf(0), mpf(1))
        if k == 0:
            g_lo = mpf(0)
        else:
            g_lo = root(lambda x: gamma_cdf(x, kk), lambda x: gamma_pdf(x, kk), q, scipy.stats.gamma.ppf(float(q), k), mpf(0), mpmath.inf)
        g_hi = root(lambda x: gamma_sf(x, kk + 1), lambda x: -gamma_pdf(x, kk + 1), q, scipy.stats.gamma.isf(float(q), k + 1), mpf(0), mpmath.inf)
        rows.append(([float(k), float(n), level], [lo, hi, g_lo, g_hi]))
    write(
        os.path.join(HERE, f"interval_exact_{suffix(single)}.txt"),
        "gen_f1.py: k n level : clopper_pearson_lower clopper_pearson_upper garwood_lower garwood_upper",
        rows,
    )


def moments(x):
    """The exact mean and variance (divisor n − 1) of floats, as mpmath values."""
    f = [Fraction(v) for v in x]
    n = len(f)
    m = sum(f) / n
    v = sum((a - m) ** 2 for a in f) / (n - 1)
    return mpf(m.numerator) / m.denominator, mpf(v.numerator) / v.denominator


def gen_data(single):
    rng = random.Random(0xF106 + single)
    rows = []
    for i in range(40 if single else 80):
        m = rng.choice([2, 3, 4, 7, 12, 25, 40])
        k = rng.choice([2, 3, 5, 9, 20])
        centre = 10 ** rng.uniform(-3, 4) * rng.choice([-1, 1, 1])
        spread = abs(centre) * 10 ** rng.uniform(-3, 1)
        if i % 9 == 0:
            centre = 0.0
            spread = 1.0
        x = [as_type(rng.gauss(centre, spread), single) for _ in range(m)]
        y = [as_type(rng.gauss(centre * rng.uniform(0.8, 1.2), spread * 10 ** rng.uniform(-1, 1)), single) for _ in range(k)]
        sigma = as_type(spread * rng.uniform(0.5, 2.0), single)
        level = level_of(rng, single)
        q = tail_of(level)
        mx, vx = moments(x)
        my, vy = moments(y)
        t_lo, t_hi = mean_ends(m, mx, mpmath.sqrt(vx), q)
        z = norm_isf(q) * mpf(sigma) / mpmath.sqrt(m)
        low, high = chi2_points(q, m - 1)
        w_lo, w_hi = welch_ends(m, mx, vx, k, my, vy, q)
        rows.append(
            (
                [level, sigma, float(m)] + x + y,
                [t_lo, t_hi, mx - z, mx + z, (m - 1) * vx / high, (m - 1) * vx / low, w_lo, w_hi],
            )
        )
    write(
        os.path.join(HERE, f"interval_data_{suffix(single)}.txt"),
        "gen_f1.py: level sigma m x1 … xm y1 … : t_lower t_upper z_lower z_upper var_lower "
        "var_upper welch_lower welch_upper",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# The regressions.


def exponent(v):
    return math.frexp(abs(v))[1] - 1


def kappa_of(rows, w):
    """The condition number of the design as the library scales it."""
    a = numpy.array(rows, dtype=float)
    for j in range(a.shape[1]):
        a[:, j] = numpy.ldexp(a[:, j], -exponent(max(abs(a[:, j]))))
    if w is not None:
        top = max(w)
        e = exponent(top)
        e -= e % 2
        a = a * numpy.sqrt(numpy.ldexp(numpy.array(w), -e))[:, None]
    s = numpy.linalg.svd(a, compute_uv=False)
    return float(s[0] / s[-1])


def words(values):
    return " ".join(bits(float(v)) for v in values)


def pairs(values):
    return " ".join(bits(h) + " " + bits(l) for h, l in (dd(v) for v in values))


def regression_case(name, x, y, w, intercept, level, x0, exact=False):
    """The lines of one case: `x` the rows of the design (floats), `y`, `w` (or None)."""
    mp.prec = 600
    n, k = len(x), len(x[0]) if x else 0
    rows = [([1.0] if intercept else []) + list(r) for r in x]
    p = k + (1 if intercept else 0)
    ww = [mpf(1)] * n if w is None else [mpf(v) for v in w]
    used = sum(1 for v in ww if v > 0)
    xm = [[mpf(v) for v in r] for r in rows]
    ym = [mpf(v) for v in y]
    g = mpmath.matrix(p, p)
    b = mpmath.matrix(p, 1)
    for i in range(p):
        for j in range(i, p):
            g[i, j] = g[j, i] = mpmath.fsum(ww[r] * xm[r][i] * xm[r][j] for r in range(n))
        b[i] = mpmath.fsum(ww[r] * xm[r][i] * ym[r] for r in range(n))
    # The inverse of the matrix with its rows and columns scaled by powers of two, exactly:
    # mpmath takes a matrix of elements far apart in size for a singular one.
    e = [exponent(max(abs(r[j]) for r in rows)) for j in range(p)]
    ew = exponent(max(float(v) for v in ww))
    gs = mpmath.matrix(p, p)
    for i in range(p):
        for j in range(p):
            gs[i, j] = mpmath.ldexp(g[i, j], -e[i] - e[j] - ew)
    gsinv = mpmath.inverse(gs)
    ginv = mpmath.matrix(p, p)
    for i in range(p):
        for j in range(p):
            ginv[i, j] = mpmath.ldexp(gsinv[i, j], -e[i] - e[j] - ew)
    beta = ginv * b
    for i in range(p):
        size = mpmath.fsum(abs(g[i, j] * beta[j]) for j in range(p))
        assert abs(mpmath.fsum(g[i, j] * beta[j] for j in range(p)) - b[i]) <= size * mpf(2) ** -300, name
    fitted = [mpmath.fsum(xm[r][j] * beta[j] for j in range(p)) for r in range(n)]
    resid = [ym[r] - fitted[r] for r in range(n)]
    rss = mpf(0) if exact else mpmath.fsum(ww[r] * resid[r] ** 2 for r in range(n))
    constant = intercept or any(all(r[j] == rows[0][j] for r in rows) and rows[0][j] != 0 for j in range(p))
    if constant:
        mean = mpmath.fsum(ww[r] * ym[r] for r in range(n)) / mpmath.fsum(ww)
        tss = mpmath.fsum(ww[r] * (ym[r] - mean) ** 2 for r in range(n))
    else:
        tss = mpmath.fsum(ww[r] * ym[r] ** 2 for r in range(n))
    df = used - p
    s2 = rss / df
    sigma = mpmath.sqrt(s2)
    se = [sigma * mpmath.sqrt(ginv[j, j]) for j in range(p)]
    nan = mpf("nan")
    if exact:
        t = [nan] * p
        pv = [nan] * p
        pcond = [nan] * p
    else:
        t = [beta[j] / se[j] for j in range(p)]
        pv = [2 * t_sf(abs(v), mpf(df)) for v in t]
        pcond = [abs(v) * t_pdf(v, mpf(df)) / t_sf(abs(v), mpf(df)) for v in t]
    r2 = 1 - rss / tss if tss > 0 else nan
    c = 1 if constant else 0
    adj = 1 - (1 - r2) * mpf(used - c) / df if tss > 0 else nan
    q = p - c
    if q == 0 or exact:
        f = fp = fcond = nan
    else:
        f = ((tss - rss) / q) / s2
        fp = f_sf(f, mpf(q), mpf(df))
        fcond = f * f_pdf(f, mpf(q), mpf(df)) / fp
    cov = [s2 * ginv[i, j] for i in range(p) for j in range(p)]
    lev = [ww[r] * mpmath.fsum(xm[r][i] * ginv[i, j] * xm[r][j] for i in range(p) for j in range(p)) for r in range(n)]
    tq = t_isf(tail_of(level), mpf(df))
    ci = []
    for j in range(p):
        ci += [beta[j] - tq * se[j], beta[j] + tq * se[j]]
    r0 = [mpf(1)] * (1 if intercept else 0) + [mpf(v) for v in x0]
    value = mpmath.fsum(r0[j] * beta[j] for j in range(p))
    spread = mpmath.fsum(r0[i] * ginv[i, j] * r0[j] for i in range(p) for j in range(p))
    se_mean = sigma * mpmath.sqrt(spread)
    se_new = sigma * mpmath.sqrt(1 + spread)
    pred = [value, se_mean, value - tq * se_mean, value + tq * se_mean, value - tq * se_new, value + tq * se_new]
    out = [
        f"case {name}",
        f"dims {n} {k} {int(intercept)} {int(w is not None)} {int(exact)}",
        "x " + words(v for r in x for v in r),
        "y " + words(y),
    ]
    if w is not None:
        out.append("w " + words(w))
    out += [
        "level " + words([level]),
        "x0 " + words(x0),
        "kappa " + words([kappa_of(rows, w)]),
        "beta " + pairs(beta),
        "se " + pairs(se),
        "t " + pairs(t),
        "p " + pairs(pv),
        "pcond " + pairs(pcond),
        "scalars " + pairs([rss, tss, sigma, r2, adj, f, fp, fcond]),
        "cov " + pairs(cov),
        "leverage " + pairs(lev),
        "fitted " + pairs(fitted),
        "resid " + pairs(resid),
        "ci " + pairs(ci),
        "pred " + pairs(pred),
        "end",
    ]
    mp.prec = 256
    return out


def typed(values, single):
    return [as_type(v, single) for v in values]


def gen_regression(single):
    rng = random.Random(0xF107 + single)
    cases = []

    def add(name, x, y, w=None, intercept=True, level=0.95, x0=None, exact=False):
        x = [typed(r, single) for r in x]
        y = typed(y, single)
        w = None if w is None else typed(w, single)
        k = len(x[0]) if x else 0
        if x0 is None:
            x0 = [x[rng.randrange(len(x))][j] * rng.uniform(0.7, 1.3) for j in range(k)]
        x0 = typed(x0, single)
        cases.append(regression_case(name, x, y, w, intercept, as_type(level, single), x0, exact))

    # Random designs.
    shapes = [(3, 1), (4, 2), (5, 1), (6, 3), (8, 2), (10, 4), (12, 1), (15, 5), (20, 3), (30, 8), (50, 2), (64, 6)]
    for i, (n, k) in enumerate(shapes):
        if single and n > 20:
            continue
        for variant in range(4):
            # The larger ones in two of the four variants.
            if n > (8 if single else 15) and variant % 2 != i % 2:
                continue
            intercept = variant % 2 == 0
            weighted = variant >= 2
            if n <= k + int(intercept):
                continue
            scales = [10 ** rng.uniform(-2, 3) for _ in range(k)]
            shifts = [rng.uniform(-2, 2) * s for s in scales]
            x = [[rng.gauss(shifts[j], scales[j]) for j in range(k)] for _ in range(n)]
            coef = [rng.uniform(-3, 3) / s for s in scales]
            noise = 10 ** rng.uniform(-3, 1)
            y = [1.5 + sum(c * v for c, v in zip(coef, r)) + rng.gauss(0, noise) for r in x]
            w = [10 ** rng.uniform(-1, 1) for _ in range(n)] if weighted else None
            add(f"random-{n}x{k}-{variant}", x, y, w, intercept, rng.choice(LEVELS))

    # No relation at all: a small R² and p-values of the order of one.
    x = [[rng.gauss(0, 1), rng.gauss(5, 2)] for _ in range(24)]
    add("noise", x, [rng.gauss(3, 1) for _ in range(24)], level=0.9)
    # The constant alone, and a constant column given in the design.
    add("mean-only", [[] for _ in range(12)], [rng.gauss(7, 2) for _ in range(12)], x0=[])
    x = [[1.0, rng.gauss(0, 1)] for _ in range(15)]
    add("constant-column", x, [2 + 3 * r[1] + rng.gauss(0, 0.5) for r in x], intercept=False, x0=[1.0, 0.3])
    x = [[2.5, rng.gauss(0, 1), rng.gauss(0, 3)] for _ in range(25)]
    add("constant-column-weighted", x, [1 + r[1] - r[2] + rng.gauss(0, 0.5) for r in x], [rng.uniform(0.5, 2) for _ in x], intercept=False, x0=[2.5, 0.3, -1.0])
    # A response that is constant: no total sum of squares.
    x = [[float(i)] for i in range(8)]
    add("flat-response", x, [4.0] * 8, exact=True)

    # Weights over twenty decades, and weights of zero.
    n = 24
    x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(n)]
    y = [1 + 2 * r[0] - r[1] + rng.gauss(0, 0.3) for r in x]
    add("weights-wide", x, y, [10 ** rng.uniform(-10, 10) for _ in range(n)])
    w = [rng.choice([0.0, 1.0, 2.0, 0.5]) for _ in range(n)]
    add("weights-zero", x, y, w)
    add("weights-small", x, y, [v * 2.0 ** -90 for v in [rng.uniform(1, 2) for _ in range(n)]])
    add("weights-large", x, y, [v * 2.0 ** 81 for v in [rng.uniform(1, 2) for _ in range(n)]], intercept=False)

    # Units at the ends of the range of the type.
    big, small = (2.0 ** 100, 2.0 ** -100) if single else (2.0 ** 900, 2.0 ** -900)
    n = 20
    x = [[rng.gauss(0, 1) * big, rng.gauss(1, 1) * small] for _ in range(n)]
    y = [(0.5 + r[0] / big - 2 * r[1] / small + rng.gauss(0, 0.2)) for r in x]
    add("units-wide", x, y)
    add("response-large", [[r[0] / big, r[1] / small] for r in x], [v * (big / 16) for v in y])
    add("response-small", [[r[0] / big, r[1] / small] for r in x], [v * (small * 16) for v in y], intercept=False)

    # Polynomials on [-9, -3], as NIST's Filip.
    n = 40 if not single else 24
    xs = sorted(rng.uniform(-9, -3) for _ in range(n))
    xs = typed(xs, single)
    for degree in [2, 4, 6, 8, 10, 12, 14] if not single else [2, 3, 4]:
        ys = [math.sin(v) + 0.1 * v + rng.gauss(0, 0.003) for v in xs]
        x = [[float(Fraction(v) ** j) for j in range(1, degree + 1)] for v in xs]
        if all(math.isfinite(as_type(v, single)) for r in x for v in r):
            add(f"polynomial-{degree}", x, ys, level=0.95, x0=[float(Fraction(-5.5) ** j) for j in range(1, degree + 1)])

    # Wampler's polynomials of the NIST StRD: degree 5 on 0 … 20.
    xs = list(range(21))
    powers = [[float(v**j) for j in range(1, 6)] for v in xs]
    if not single:
        add("wampler-1", powers, [float(sum(v**j for j in range(6))) for v in xs], exact=True, x0=[float(7**j) for j in range(1, 6)])
        add("wampler-2", powers, [float(sum(Fraction(v, 10) ** j for j in range(6))) for v in xs], x0=[float(7**j) for j in range(1, 6)])
        for i, size in enumerate([1.0, 2000.0, 2000000.0]):
            y = [float(sum(v**j for j in range(6))) + size * rng.gauss(0, 1) for v in xs]
            add(f"wampler-errors-{i}", powers, y, x0=[float(7**j) for j in range(1, 6)])
    else:
        cubic = [[float(v**j) for j in range(1, 4)] for v in xs]
        add("cubic-exact", cubic, [float(sum(v**j for j in range(4))) for v in xs], exact=True, x0=[7.0, 49.0, 343.0])
        add("cubic-errors", cubic, [float(sum(v**j for j in range(4))) + 30 * rng.gauss(0, 1) for v in xs], x0=[7.0, 49.0, 343.0])

    # Trends that move together, as Longley's: a deflator, a product, the armed forces, a
    # population and the year.
    n = 16
    x = []
    for i in range(n):
        year = 1947 + i
        deflator = 83 + 2.2 * i + rng.gauss(0, 0.8)
        product = 234000 + 21000 * i + rng.gauss(0, 6000)
        forces = 1500 + 100 * i + rng.gauss(0, 500)
        population = 107600 + 1500 * i + rng.gauss(0, 150)
        x.append([round(deflator, 1), round(product), round(forces), round(population), float(year)])
    y = [round(60000 + 15 * r[0] + 0.035 * r[1] - 1.0 * r[2] - 0.05 * r[3] + 4.0 * (r[4] - 1947) + rng.gauss(0, 300)) for r in x]
    add("trends", x, [float(v) for v in y], x0=[115.0, 560000.0, 2900.0, 131000.0, 1963.0])

    if not single:
        # Enough elements for the decomposition by blocks.
        n, k = 520, 8
        x = [[rng.gauss(0, 1) + 0.3 * j for j in range(k)] for _ in range(n)]
        y = [0.7 + sum((j - 3) * v for j, v in enumerate(r)) + rng.gauss(0, 1.5) for r in x]
        add("blocks", x, y, [rng.uniform(0.2, 3) for _ in range(n)], level=0.99)

    path = os.path.join(HERE, f"regression_{suffix(single)}.txt")
    with open(path, "w") as f:
        f.write("# gen_f1.py: see its documentation for the format\n")
        for c in cases:
            f.write("\n".join(c) + "\n")
    print(f"{path}: {len(cases)} cases")


if __name__ == "__main__":
    # `python3 gen_f1.py regression` writes the regressions alone, `intervals` the intervals.
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for single in (False, True):
        mp.prec = 256
        if only != "regression":
            gen_mean(single)
            gen_variance(single)
            gen_welch(single)
            gen_proportion(single)
            gen_exact(single)
            gen_data(single)
        if only != "intervals":
            gen_regression(single)
