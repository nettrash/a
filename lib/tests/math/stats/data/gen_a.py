"""The reference data of the closed-form continuous distributions (mpmath, 256 bits and more):
log-normal, Cauchy, logistic, Laplace, Pareto and Weibull.

Run from this directory: `python3 gen_a.py` (the repository's files), with `--only NAMES` for
some distributions, or `--big K --out DIR` for K times as many cases in DIR (the larger harness,
not in the repository). `python3 gen_a.py --kernel` prints instead the tables of
`src/math/stats/kernel_a.rs` and of the Weibull moments' series, as Rust.

The files are those of `gen_stats.py`, in its format:

* `<name>_fn_<type>.txt`: `params… x : pdf ln_pdf cdf sf`;
* `<name>_inv_<type>.txt`: `params… p : quantile isf`, both at the same `p` (the log-normal's
  with a third value, `|σ Φ⁻¹(p)|`, the unit of its bound);
* `<name>_moments_<type>.txt`: `params… : mean variance skewness kurtosis entropy`.

The arguments are exact floats (f32 values in an `_f32` file) and every reference is a function
of those floats.
"""

import math
import random
import sys

sys.dont_write_bytecode = True

import mpmath

from gen_stats import NEG_INF, emit, log_uniform, n, probabilities, std_normal_quantile, wanted

from gen_common import to_f32

mp = mpmath.mp
mpf = mpmath.mpf
INF = math.inf
NAN = math.nan


def as_type(x, single):
    """`x` as a float of the type: itself, or the nearest f32 (an infinity beyond its range)."""
    if not single:
        return x
    try:
        return to_f32(x)
    except OverflowError:
        return math.copysign(INF, x)


def location_scale(rng, single):
    """A location and a scale: the standard pair, moderate ones, and scales over the range."""
    r = rng.random()
    if r < 0.3:
        return (0.0, 1.0)
    big = 1e15 if single else 1e150
    scale = log_uniform(rng, 1e-3, 1e3) if r < 0.9 else log_uniform(rng, 1 / big, big)
    loc = 0.0 if rng.random() < 0.2 else rng.choice([-1, 1]) * log_uniform(rng, 1e-3, 1e3)
    return (as_type(loc, single), as_type(scale, single))


def positive_scale(rng, single):
    r = rng.random()
    if r < 0.25:
        return 1.0
    big = 1e30 if single else 1e300
    return as_type(log_uniform(rng, 1e-3, 1e3) if r < 0.8 else log_uniform(rng, 1 / big, big), single)


def standard_points(rng, reach):
    """A standardised argument: the body, the tails to `reach` and past it, and beside 0."""
    r = rng.random()
    if r < 0.45:
        return rng.uniform(-reach, reach)
    if r < 0.8:
        return rng.uniform(-40, 40) if reach > 40 else rng.uniform(-6, 6)
    if r < 0.9:
        return rng.choice([-1, 1]) * log_uniform(rng, 1e-12, 1e-1)
    return rng.choice([-1, 1]) * rng.uniform(reach, reach * 1.2)


# ===== log-normal =====


def lognormal_fn(mu, sigma, x):
    if x <= 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    with mp.workprec(mp.prec + 128):
        lx = mpmath.log(mpf(x))
        z = (lx - mpf(mu)) / mpf(sigma)
        e = -z * z / 2 - mpmath.log(mpf(sigma)) - lx - mpmath.log(2 * mpmath.pi) / 2
        r2 = mpmath.sqrt(2)
        out = [mpmath.exp(e), e, mpmath.erfc(-z / r2) / 2, mpmath.erfc(z / r2) / 2]
    return [+v for v in out]


def lognormal_inv(mu, sigma, p):
    if p == 0.0:
        return [mpf(0), INF, mpf(1)]
    if p == 1.0:
        return [INF, mpf(0), mpf(1)]
    z = std_normal_quantile(mpf(p))
    sz = mpf(sigma) * z
    return [mpmath.exp(mpf(mu) + sz), mpmath.exp(mpf(mu) - sz), abs(sz)]


def lognormal_moments(mu, sigma):
    m, s = mpf(mu), mpf(sigma)
    # The kurtosis is a difference of 6 and a sum that is 6 + 16σ² for a small σ.
    with mp.workprec(mp.prec + 64 + max(0, int(-4 * math.log2(sigma)))):
        w = mpmath.exp(s * s)
        out = [
            mpmath.exp(m + s * s / 2),
            mpmath.expm1(s * s) * mpmath.exp(2 * m + s * s),
            (w + 2) * mpmath.sqrt(mpmath.expm1(s * s)),
            w**4 + 2 * w**3 + 3 * w**2 - 6,
            m + mpf(1) / 2 + mpmath.log(s * mpmath.sqrt(2 * mpmath.pi)),
        ]
    return [+v for v in out]


def lognormal_params(rng, single):
    r = rng.random()
    if r < 0.25:
        return (0.0, 1.0)
    if r < 0.85:
        sigma = log_uniform(rng, 1e-2, 1e1)
    else:
        sigma = log_uniform(rng, 1e-6, 1e-2) if rng.random() < 0.5 else log_uniform(rng, 1e1, 1e3)
    mu = 0.0 if rng.random() < 0.2 else rng.choice([-1, 1]) * log_uniform(rng, 1e-3, 30.0 if single else 300.0)
    return (as_type(mu, single), as_type(sigma, single))


def gen_lognormal(single):
    rng = random.Random(6101 + single)
    reach = 13.5 if single else 38.6
    # The logarithms of the floats: x itself must be one.
    top = 88.0 if single else 709.0
    bottom = -103.0 if single else -744.0
    rows = []
    while len(rows) < n(400):
        mu, sigma = lognormal_params(rng, single)
        z = standard_points(rng, reach)
        e = mu + sigma * z
        if not bottom < e < top:
            e = rng.uniform(bottom, top)
        x = as_type(math.exp(e), single)
        if not math.isfinite(x) or x == 0.0:
            continue
        rows.append(((mu, sigma, x), lognormal_fn(mu, sigma, x)))
    for x in [1.0, 2.0, 0.5, 1e-15, 1e15, 0.0, -1.0, 5e-324, 1e-300, 1e300]:
        x = as_type(x, single)
        if math.isfinite(x):
            rows.append(((0.0, 1.0, x), lognormal_fn(0.0, 1.0, x)))
    emit("lognormal", "fn", single, "The log-normal distribution: mu sigma x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        mu, sigma = lognormal_params(rng, single)
        rows.append(((mu, sigma, p), lognormal_inv(mu, sigma, p)))
    emit("lognormal", "inv", single, "The log-normal distribution: mu sigma p : quantile isf |sigma z|", rows)

    rows = []
    for _ in range(n(80)):
        mu, sigma = lognormal_params(rng, single)
        r = rng.random()
        if r < 0.2:
            sigma = as_type(log_uniform(rng, 1e-30 if single else 1e-200, 1e-6), single)
        elif r < 0.3:
            sigma = as_type(log_uniform(rng, 3.0, 40.0), single)
        rows.append(((mu, sigma), lognormal_moments(mu, sigma)))
    emit("lognormal", "moments", single, "The log-normal distribution: mu sigma : mean variance skewness kurtosis entropy", rows)


# ===== Cauchy =====


def cauchy_upper(z):
    """P(Z > z) of the standard Cauchy distribution."""
    if z == 0:
        return mpf(1) / 2
    t = mpmath.atan(1 / abs(z)) / mpmath.pi
    return t if z > 0 else 1 - t


def cauchy_fn(x0, g, x):
    with mp.workprec(mp.prec + 64):
        z = (mpf(x) - mpf(x0)) / mpf(g)
        d = mpmath.pi * mpf(g) * (1 + z * z)
        out = [1 / d, -mpmath.log(d), cauchy_upper(-z), cauchy_upper(z)]
    return [+v for v in out]


def cauchy_inv(x0, g, p):
    if p == 0.0:
        return [NEG_INF, INF]
    if p == 1.0:
        return [INF, NEG_INF]
    with mp.workprec(mp.prec + 64):
        # tan(π(p − 1/2)) from the exact distance to the nearer end.
        if p < 0.5:
            t = -1 / mpmath.tan(mpmath.pi * mpf(p))
        elif p > 0.5:
            t = 1 / mpmath.tan(mpmath.pi * (1 - mpf(p)))
        else:
            t = mpf(0)
        out = [mpf(x0) + mpf(g) * t, mpf(x0) - mpf(g) * t]
    return [+v for v in out]


def gen_cauchy(single):
    rng = random.Random(6111 + single)
    far = 1e38 if single else 1e300
    rows = []
    while len(rows) < n(400):
        x0, g = location_scale(rng, single)
        r = rng.random()
        if r < 0.35:
            x = x0 + g * rng.uniform(-6, 6)
        elif r < 0.5:
            x = x0 + g * rng.choice([-1, 1]) * log_uniform(rng, 1e-12, 1.0)
        elif r < 0.85:
            x = x0 + g * rng.choice([-1, 1]) * log_uniform(rng, 1.0, far)
        elif r < 0.97:
            # The tails to the least positive float: a small scale and a huge argument.
            g = as_type(log_uniform(rng, 1e-36 if single else 1e-300, 1e-6), single)
            x = rng.choice([-1, 1]) * log_uniform(rng, 1e6, far * 10)
        else:
            x = x0
        x = as_type(x, single)
        if not math.isfinite(x) or g == 0.0:
            continue
        rows.append(((x0, g, x), cauchy_fn(x0, g, x)))
    emit("cauchy", "fn", single, "The Cauchy distribution: location scale x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        x0, g = location_scale(rng, single)
        rows.append(((x0, g, p), cauchy_inv(x0, g, p)))
    emit("cauchy", "inv", single, "The Cauchy distribution: location scale p : quantile isf", rows)

    rows = []
    for _ in range(n(80)):
        x0, g = location_scale(rng, single)
        rows.append(((x0, g), [NAN, NAN, NAN, NAN, mpmath.log(4 * mpmath.pi * mpf(g))]))
    emit("cauchy", "moments", single, "The Cauchy distribution: location scale : mean variance skewness kurtosis entropy", rows)


# ===== logistic =====


def logistic_fn(mu, s, x):
    with mp.workprec(mp.prec + 64):
        z = (mpf(x) - mpf(mu)) / mpf(s)
        a = -abs(z)
        l = mpmath.log1p(mpmath.exp(a))
        e = a - 2 * l - mpmath.log(mpf(s))
        lower, upper = mpmath.exp(a - l), mpmath.exp(-l)
        out = [mpmath.exp(e), e] + ([upper, lower] if z > 0 else [lower, upper])
    return [+v for v in out]


def logit(p):
    p = mpf(p)
    return mpmath.log(p) - mpmath.log1p(-p)


def logistic_inv(mu, s, p):
    if p == 0.0:
        return [NEG_INF, INF]
    if p == 1.0:
        return [INF, NEG_INF]
    with mp.workprec(mp.prec + 64):
        l = logit(p)
        out = [mpf(mu) + mpf(s) * l, mpf(mu) - mpf(s) * l]
    return [+v for v in out]


def gen_logistic(single):
    rng = random.Random(6121 + single)
    reach = 104.0 if single else 745.0
    rows = []
    while len(rows) < n(400):
        mu, s = location_scale(rng, single)
        x = as_type(mu + s * standard_points(rng, reach), single)
        if not math.isfinite(x):
            continue
        rows.append(((mu, s, x), logistic_fn(mu, s, x)))
    emit("logistic", "fn", single, "The logistic distribution: location scale x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        mu, s = location_scale(rng, single)
        rows.append(((mu, s, p), logistic_inv(mu, s, p)))
    emit("logistic", "inv", single, "The logistic distribution: location scale p : quantile isf", rows)

    rows = []
    for _ in range(n(80)):
        mu, s = location_scale(rng, single)
        sm = mpf(s)
        rows.append(((mu, s), [mpf(mu), sm * sm * mpmath.pi**2 / 3, mpf(0), mpf(6) / 5, mpmath.log(sm) + 2]))
    emit("logistic", "moments", single, "The logistic distribution: location scale : mean variance skewness kurtosis entropy", rows)


# ===== Laplace =====


def laplace_fn(mu, b, x):
    with mp.workprec(mp.prec + 64):
        z = (mpf(x) - mpf(mu)) / mpf(b)
        a = -abs(z)
        e = a - mpmath.log(2 * mpf(b))
        lower, upper = mpmath.exp(a) / 2, 1 - mpmath.exp(a) / 2
        out = [mpmath.exp(e), e] + ([upper, lower] if z > 0 else [lower, upper])
    return [+v for v in out]


def laplace_inv(mu, b, p):
    if p == 0.0:
        return [NEG_INF, INF]
    if p == 1.0:
        return [INF, NEG_INF]
    with mp.workprec(mp.prec + 64):
        # ln(2p) below 1/2, −ln(2(1 − p)) above: 1 − p is exact there.
        t = mpmath.log(2 * mpf(p)) if p <= 0.5 else -mpmath.log(2 * (1 - mpf(p)))
        out = [mpf(mu) + mpf(b) * t, mpf(mu) - mpf(b) * t]
    return [+v for v in out]


def gen_laplace(single):
    rng = random.Random(6131 + single)
    reach = 104.0 if single else 745.0
    rows = []
    while len(rows) < n(400):
        mu, b = location_scale(rng, single)
        x = as_type(mu + b * standard_points(rng, reach), single)
        if not math.isfinite(x):
            continue
        rows.append(((mu, b, x), laplace_fn(mu, b, x)))
    emit("laplace", "fn", single, "The Laplace distribution: location scale x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        mu, b = location_scale(rng, single)
        rows.append(((mu, b, p), laplace_inv(mu, b, p)))
    emit("laplace", "inv", single, "The Laplace distribution: location scale p : quantile isf", rows)

    rows = []
    for _ in range(n(80)):
        mu, b = location_scale(rng, single)
        bm = mpf(b)
        rows.append(((mu, b), [mpf(mu), 2 * bm * bm, mpf(0), mpf(3), 1 + mpmath.log(2 * bm)]))
    emit("laplace", "moments", single, "The Laplace distribution: location scale : mean variance skewness kurtosis entropy", rows)


# ===== Pareto =====


def pareto_fn(xm, a, x):
    if x < xm:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    with mp.workprec(mp.prec + 128):
        al = mpf(a) * mpmath.log(mpf(x) / mpf(xm))
        e = mpmath.log(mpf(a)) - mpmath.log(mpf(x)) - al
        out = [mpmath.exp(e), e, -mpmath.expm1(-al), mpmath.exp(-al)]
    return [+v for v in out]


def pareto_inv(xm, a, p):
    lo = mpf(xm) * mpmath.exp(-mpmath.log1p(-mpf(p)) / mpf(a)) if p < 1.0 else INF
    hi = mpf(xm) * mpmath.exp(-mpmath.log(mpf(p)) / mpf(a)) if p > 0.0 else INF
    return [lo, hi]


def pareto_moments(xm, a):
    m, al = mpf(xm), mpf(a)
    with mp.workprec(mp.prec + 256):
        mean = al * m / (al - 1) if a > 1 else INF
        var = m * m * al / ((al - 1) ** 2 * (al - 2)) if a > 2 else INF
        if a > 3:
            skew = 2 * (1 + al) / (al - 3) * mpmath.sqrt((al - 2) / al)
        else:
            skew = INF if a > 2 else NAN
        if a > 4:
            kurt = 6 * (al**3 + al**2 - 6 * al - 2) / (al * (al - 3) * (al - 4))
        else:
            kurt = INF if a > 2 else NAN
        entropy = mpmath.log(m / al) + 1 + 1 / al
        out = [mean, var, skew, kurt, entropy]
    return [v if isinstance(v, float) else +v for v in out]


def pareto_shape(rng, single):
    r = rng.random()
    if r < 0.7:
        a = log_uniform(rng, 0.1, 20.0)
    elif r < 0.9:
        a = log_uniform(rng, 1e-3, 1e3)
    else:
        a = log_uniform(rng, 1e3, 1e6 if single else 1e12)
    return as_type(a, single)


def gen_pareto(single):
    rng = random.Random(6141 + single)
    reach = 104.0 if single else 745.0
    rows = []
    while len(rows) < n(400):
        xm, a = positive_scale(rng, single), pareto_shape(rng, single)
        r = rng.random()
        if r < 0.45:
            x = xm * math.exp(min(rng.uniform(0, reach) / a, 700.0))
        elif r < 0.75:
            x = xm * math.exp(min(rng.uniform(0, 10) / a, 700.0))
        elif r < 0.9:
            x = xm * math.exp(min(log_uniform(rng, 1e-18, 1.0) / a, 700.0))
        elif r < 0.95:
            x = xm * rng.uniform(0.1, 1.0)
        else:
            x = xm
        x = as_type(x, single)
        if not math.isfinite(x) or x == 0.0:
            continue
        rows.append(((xm, a, x), pareto_fn(xm, a, x)))
    emit("pareto", "fn", single, "The Pareto distribution: scale shape x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        xm, a = positive_scale(rng, single), pareto_shape(rng, single)
        rows.append(((xm, a, p), pareto_inv(xm, a, p)))
    emit("pareto", "inv", single, "The Pareto distribution: scale shape p : quantile isf", rows)

    rows = []
    for _ in range(n(80)):
        xm = positive_scale(rng, single)
        r = rng.random()
        if r < 0.55:
            a = rng.uniform(0.2, 8.0)
        elif r < 0.7:
            # Beside the orders at which a moment appears.
            a = rng.choice([1, 2, 3, 4]) + rng.choice([0, 1, -1]) * log_uniform(rng, 1e-6 if single else 1e-14, 1e-1)
        else:
            a = log_uniform(rng, 8.0, 1e30 if single else 1e200)
        a = as_type(a, single)
        rows.append(((xm, a), pareto_moments(xm, a)))
    emit("pareto", "moments", single, "The Pareto distribution: scale shape : mean variance skewness kurtosis entropy", rows)


# ===== Weibull =====

F64_TOP = mpf(2) ** 1024


def weibull_fn(k, lam, x):
    if x < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if x == 0:
        if k < 1:
            return [INF, INF, mpf(0), mpf(1)]
        if k == 1:
            return [1 / mpf(lam), -mpmath.log(mpf(lam)), mpf(0), mpf(1)]
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    with mp.workprec(mp.prec + 128):
        w = mpf(k) * mpmath.log(mpf(x) / mpf(lam))
        if w > 720:
            # (x/λ)^k is beyond the range, and so the logarithm of the density.
            return [mpf(0), NEG_INF, mpf(1), mpf(0)]
        t = mpmath.exp(w)
        e = mpmath.log(mpf(k)) - mpmath.log(mpf(x)) + w - t
        out = [mpmath.exp(e), e, -mpmath.expm1(-t), mpmath.exp(-t)]
    return [+v for v in out]


def weibull_inv(k, lam, p):
    with mp.workprec(mp.prec + 64):
        lo = mpf(lam) * mpmath.exp(mpmath.log(-mpmath.log1p(-mpf(p))) / mpf(k)) if 0.0 < p < 1.0 else (mpf(0) if p == 0.0 else INF)
        hi = mpf(lam) * mpmath.exp(mpmath.log(-mpmath.log(mpf(p))) / mpf(k)) if 0.0 < p < 1.0 else (mpf(0) if p == 1.0 else INF)
    return [lo if isinstance(lo, float) else +lo, hi if isinstance(hi, float) else +hi]


def weibull_moments(k, lam):
    # The central moments cancel to the fourth power of 1/k.
    with mp.workprec(mp.prec + 128 + max(0, int(10 * math.log2(k)))):
        e = 1 / mpf(k)
        g = [mpmath.gamma(1 + j * e) for j in range(5)]
        var = g[2] - g[1] ** 2
        out = [
            mpf(lam) * g[1],
            mpf(lam) ** 2 * var,
            (g[3] - 3 * g[1] * g[2] + 2 * g[1] ** 3) / var ** mpf("1.5"),
            (g[4] - 4 * g[1] * g[3] + 6 * g[1] ** 2 * g[2] - 3 * g[1] ** 4) / var**2 - 3,
            mpmath.euler * (1 - e) + mpmath.log(mpf(lam) / mpf(k)) + 1,
        ]
    return [+v for v in out]


def weibull_shape(rng, single):
    r = rng.random()
    if r < 0.1:
        k = 1.0
    elif r < 0.15:
        k = 2.0
    elif r < 0.7:
        k = log_uniform(rng, 0.2, 20.0)
    elif r < 0.9:
        k = log_uniform(rng, 1e-2, 1e3)
    else:
        k = log_uniform(rng, 1e3, 1e6 if single else 1e9)
    return as_type(k, single)


def gen_weibull(single):
    rng = random.Random(6151 + single)
    reach = 104.0 if single else 745.0
    rows = []
    while len(rows) < n(400):
        k, lam = weibull_shape(rng, single), positive_scale(rng, single)
        r = rng.random()
        if r < 0.3:
            t = rng.uniform(0, reach)
        elif r < 0.55:
            t = rng.uniform(0, 10)
        elif r < 0.8:
            # The lower tail, to the least positive float.
            t = math.exp(-rng.uniform(0, reach))
        elif r < 0.9:
            t = log_uniform(rng, 1e-18, 1.0)
        elif r < 0.93:
            t = None
            x = -lam * rng.random()
        elif r < 0.96:
            t = None
            x = 0.0
        else:
            t = rng.uniform(reach, 1.5 * reach)
        if t is not None:
            if t == 0.0:
                continue
            x = lam * math.exp(max(min(math.log(t) / k, 700.0), -740.0))
        x = as_type(x, single)
        if not math.isfinite(x):
            continue
        rows.append(((k, lam, x), weibull_fn(k, lam, x)))
    emit("weibull", "fn", single, "The Weibull distribution: shape scale x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(250), single):
        k, lam = weibull_shape(rng, single), positive_scale(rng, single)
        rows.append(((k, lam, p), weibull_inv(k, lam, p)))
    emit("weibull", "inv", single, "The Weibull distribution: shape scale p : quantile isf", rows)

    rows = []
    for _ in range(n(80)):
        lam = positive_scale(rng, single)
        r = rng.random()
        if r < 0.45:
            k = log_uniform(rng, 0.05, 64.0)
        elif r < 0.6:
            k = rng.uniform(1.0, 10.0)
        elif r < 0.8:
            k = log_uniform(rng, 64.0, 1e6)
        elif r < 0.92:
            k = log_uniform(rng, 1e6, 1e30 if single else 1e150)
        else:
            k = log_uniform(rng, 2e-4, 0.05)
        k = as_type(k, single)
        rows.append(((k, lam), weibull_moments(k, lam)))
    emit("weibull", "moments", single, "The Weibull distribution: shape scale : mean variance skewness kurtosis entropy", rows)


# ===== the tables of the kernels =====


def weibull_series(order):
    """The series in ε = 1/k of the variance over ε² (at the scale 1), the skewness and the excess
    kurtosis of a Weibull distribution, from ln Γ(1 + x) = −γx + Σ ζ(n)(−x)ⁿ/n."""

    def lg(m):
        c = [mpf(0)] * (order + 1)
        c[1] = -mpmath.euler * m
        for j in range(2, order + 1):
            c[j] = mpmath.zeta(j) * (-m) ** j / j
        return c

    def lin(a, b, sa, sb):
        return [sa * x + sb * y for x, y in zip(a, b)]

    def mul(a, b):
        c = [mpf(0)] * (order + 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b[: order + 1 - i]):
                c[i + j] += x * y
        return c

    def expm1(a):
        e = [mpf(1)] + [mpf(0)] * order
        for i in range(1, order + 1):
            e[i] = sum(j * a[j] * e[i - j] for j in range(1, i + 1)) / i
        e[0] = mpf(0)
        return e

    def power(a, r):
        b = [a[0] ** r] + [mpf(0)] * order
        for i in range(1, order + 1):
            b[i] = sum((r * j - (i - j)) * a[j] * b[i - j] for j in range(1, i + 1)) / (i * a[0])
        return b

    def shift(a, j):
        return a[j:] + [mpf(0)] * j

    k1 = lg(1)
    ea, eb, ec = (expm1(lin(lg(m), k1, 1, -m)) for m in (2, 3, 4))
    v = shift(ea, 2)
    g1 = expm1([2 * x for x in k1])
    g1[0] = mpf(1)
    variance = mul(g1, v)
    skewness = mul(shift(lin(eb, ea, 1, -3), 3), power(v, mpf(-3) / 2))
    kurtosis = mul(shift(lin(lin(ec, eb, 1, -4), ea, 1, 6), 4), power(v, -2))
    kurtosis[0] -= 3
    return variance, skewness, kurtosis


def kernel_tables():
    def dd(v):
        hi = float(v)
        return hi, float(v - mpf(hi))

    def one(name, v, doc):
        hi, lo = dd(v)
        print(f"/// {doc}\nconst {name}: Dd = Dd {{\n    hi: {hi!r},\n    lo: {lo!r},\n}};\n")

    def table(name, vals, doc):
        print(f"/// {doc}\nconst {name}: [Dd; {len(vals)}] = [")
        for v in vals:
            hi, lo = dd(v)
            print(f"    Dd {{\n        hi: {hi!r},\n        lo: {lo!r},\n    }},")
        print("];\n")

    def floats(name, vals, doc):
        print(f"/// {doc}\nconst {name}: [f64; {len(vals)}] = [")
        for v in vals:
            print(f"    {float(v)!r},")
        print("];\n")

    mp.prec = 600
    pi = mpmath.pi
    fact = mpmath.factorial
    one("PI", +pi, "`π`.")
    one("FRAC_1_PI", 1 / pi, "`1/π`.")
    one("LN_2", mpmath.log(2), "`ln 2`.")
    one("LN_PI", mpmath.log(pi), "`ln π`.")
    one("LN_4PI", mpmath.log(4 * pi), "`ln 4π`.")
    one("EULER", +mpmath.euler, "Euler's constant `γ`.")
    one("PI2_3", pi * pi / 3, "`π²/3`.")
    one("HALF_LN_2PIE", mpmath.log(2 * pi * mpmath.e) / 2, "`ln(2πe)/2`.")
    one("HALF_LN_2PI", mpmath.log(2 * pi) / 2, "`ln(2π)/2`.")
    table("ODD", [mpf(1) / (2 * j + 1) for j in range(1, 6)], "`1/(2j + 1)`, `j = 1, …, 5`.")
    floats("ODD_TAIL", [mpf(1) / (2 * j + 1) for j in range(6, 12)], "`1/(2j + 1)`, `j = 6, …, 11`.")
    table("ATAN_16", [mpmath.atan(mpf(j) / 16) for j in range(17)], "`atan(k/16)`, `k = 0, …, 16`.")
    table("SIN", [(-1) ** j / fact(2 * j + 1) for j in range(9)], "`(−1)ᵏ/(2k + 1)!`, `k = 0, …, 8`.")
    floats("SIN_TAIL", [(-1) ** j / fact(2 * j + 1) for j in range(9, 15)], "`(−1)ᵏ/(2k + 1)!`, `k = 9, …, 14`.")
    table("COS", [(-1) ** j / fact(2 * j) for j in range(9)], "`(−1)ᵏ/(2k)!`, `k = 0, …, 8`.")
    floats("COS_TAIL", [(-1) ** j / fact(2 * j) for j in range(9, 15)], "`(−1)ᵏ/(2k)!`, `k = 9, …, 14`.")
    table("STIRLING", [mpmath.bernoulli(2 * j) / (2 * j * (2 * j - 1)) for j in range(1, 13)], "`B₂ₖ/(2k(2k − 1))`, `k = 1, …, 12`: Stirling's series of `ln Γ`.")
    variance, skewness, kurtosis = weibull_series(44)
    table("VARIANCE", variance[:20], "The variance of a Weibull distribution of scale 1 and shape `1/ε`, over `ε²`, as a series in `ε`.")
    table("SKEWNESS", skewness[:20], "The skewness of a Weibull distribution of shape `1/ε`, as a series in `ε`.")
    table("KURTOSIS", kurtosis[:20], "The excess kurtosis of a Weibull distribution of shape `1/ε`, as a series in `ε`.")


GENERATORS = {
    "lognormal": gen_lognormal,
    "cauchy": gen_cauchy,
    "logistic": gen_logistic,
    "laplace": gen_laplace,
    "pareto": gen_pareto,
    "weibull": gen_weibull,
}

if __name__ == "__main__":
    if "--kernel" in sys.argv:
        kernel_tables()
    else:
        for name, gen in GENERATORS.items():
            if wanted(name):
                gen(False)
                gen(True)
