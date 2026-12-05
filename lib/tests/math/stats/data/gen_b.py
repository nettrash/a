"""The reference data of the gamma and beta families of distributions (mpmath, 256 bits and more).

Run from this directory: `python3 gen_b.py` (the repository's files), with `--only NAMES` for
some distributions (`gamma`, `chi_squared`, `beta`, `student_t`, `fisher_f`), or
`--big K --out DIR` for K times as many cases in DIR, as `gen_stats.py`.

A distribution writes these files of each float type, in the format of the special-function
data (`../../special/data/gen_common.py`, read by `../../special/common.rs`):

* `<name>_fn_<type>.txt`: `params… x : pdf ln_pdf cdf sf`;
* `<name>_pdf_<type>.txt`: `params… x : pdf ln_pdf`, for parameters beyond those the references
  of the distribution functions reach;
* `<name>_q_<type>.txt`: `params… p : quantile kappa`, and `<name>_isf_<type>.txt`:
  `params… q : isf kappa`, where `kappa = |p/(x f(x))|` is the condition number of the root in
  its probability;
* `<name>_moments_<type>.txt`: `params… : mean variance skewness kurtosis entropy`.

The arguments are exact floats (f32 values in an `_f32` file) and every reference is a function
of those floats. A probability of an inverse is the rounded distribution function of a chosen
point, and its root is found from that point by Newton's method on the logarithm of the tail, to
`2⁻²⁰⁰`. The incomplete gamma function is `gen_stats.gamma_pq`; the incomplete beta function is
its continued fraction on the side of the mean it converges on, at a precision widened by the
parameters; Student's distribution beyond `10⁶` degrees of freedom is the hypergeometric series
of its distribution function about 0, at a precision widened by the cancellation of its terms.
"""

import math
import os
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath

from gen_common import to_f32
from gen_stats import emit, gamma_pq, log_uniform, n, wanted

mp = mpmath.mp
mpf = mpmath.mpf

NEG_INF = -math.inf
INF = math.inf
NAN = math.nan


def as_type(x, single):
    """The float of the type nearest to `x` (an infinity beyond the range of an f32)."""
    if not single:
        return x
    try:
        return to_f32(x)
    except OverflowError:
        return math.copysign(math.inf, x)


def top_of(single):
    """The largest parameter of the widest cases."""
    return 1e30 if single else 1e300


def wide(*params):
    """A working precision that covers the cancellation of logarithms of gamma functions of
    these parameters."""
    top = max(max(abs(float(p)), 1 / abs(float(p))) for p in params)
    return 320 + int(2.2 * math.log2(top)) + 64


def exp(v):
    """e^v as a float, an infinity where it overflows."""
    return math.exp(v) if v < 709.0 else math.inf


def tiny_of(single):
    return 1e-44 if single else 1e-320


def reach_of(single):
    """−ln of the least tail probability worth a reference."""
    return 103.0 if single else 744.0


# ===== shared kernels =====


def _cf(a, b, x, eps):
    """The continued fraction of the incomplete beta function (Lentz)."""
    tiny = mpf(2) ** (-4 * mp.prec)
    f = mpf(1)
    c = mpf(1)
    d = mpf(0)
    m = 0
    while True:
        for k in (1, 2):
            if k == 1:
                num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            else:
                m1 = m + 1
                num = m1 * (b - m1) * x / ((a + 2 * m1 - 1) * (a + 2 * m1))
            d = 1 + num * d
            if d == 0:
                d = tiny
            c = 1 + num / c
            if c == 0:
                c = tiny
            d = 1 / d
            delta = c * d
            f *= delta
        m += 1
        if abs(delta - 1) < eps:
            return f
        assert m < 4_000_000


def lbeta(a, b):
    return mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b)


def ibeta_pair(a, b, x, y):
    """(I_x(a, b), 1 − I_x(a, b)) for exact mpmath values, x + y = 1, both in (0, 1)."""
    with mpmath.workprec(wide(a, b)):
        eps = mpf(2) ** (-mp.prec + 24)
        lpre = a * mpmath.log(x) + b * mpmath.log(y) - lbeta(a, b)
        if x < (a + 1) / (a + b + 2):
            i = mpmath.exp(lpre) / (a * _cf(a, b, x, eps))
            return +i, +(1 - i)
        ic = mpmath.exp(lpre) / (b * _cf(b, a, y, eps))
        return +(1 - ic), +ic


def newton(tail, slope, target, x0, support=(None, None)):
    """The x with tail(x) = target, by Newton's method on ln tail from x0; `slope` is the
    derivative of `tail`. A step that would leave the open `support` goes half the way to its
    end. It ends where a step is below 2⁻²⁰⁰ of x."""
    x = mpf(x0)
    t = mpf(target)
    lo, hi = support
    with mpmath.workprec(mp.prec + 64):
        for _ in range(200):
            v = tail(x)
            step = mpmath.log(v / t) * v / slope(x)
            y = x - step
            if lo is not None and y <= lo:
                y = (x + lo) / 2
            if hi is not None and y >= hi:
                y = (x + hi) / 2
            done = abs(y - x) <= abs(y) * mpf(2) ** -200
            x = y
            if done:
                return +x
    raise AssertionError(("no root", target, x0))


def bisect(tail, target, lo, hi, rising):
    """A float near the root of tail(x) = target between the positive lo and hi (geometric)."""
    t = mpf(target)
    for _ in range(70):
        mid = math.sqrt(lo) * math.sqrt(hi)
        if (tail(mpf(mid)) < t) == rising:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo) * math.sqrt(hi)


def kappa(p, x, f):
    """|p/(x f)|, the condition number of a root x in its probability p."""
    if x == 0 or f == 0:
        return mpf(1)
    return abs(mpf(p) / (x * f))


def inverse_rows(rng, single, count, params_of, point_of, cdf_sf, pdf, upper, fixed=(), avoid=None, support=(0, None)):
    """Rows `params p : root kappa` of the inverse of the distribution function (of the
    survival function with `upper`): the probability is the rounded tail of a chosen point.
    A probability `avoid` is left out (the one whose root is 0, which has no relative error).
    The root is found on the smaller of the two tails, from the exact complement of the
    probability where that is above 1/2."""

    def root_of(ps, p, x0):
        # The tail that falls to p (or to 1 − p), and the sign of its slope.
        use_upper = upper != (p > 0.5)
        target = 1 - mpf(p) if p > 0.5 else mpf(p)
        tail = (lambda t: cdf_sf(ps, t)[1]) if use_upper else (lambda t: cdf_sf(ps, t)[0])
        sign = -1 if use_upper else 1
        return newton(tail, lambda t: sign * pdf(ps, t), target, x0, support)

    rows = []
    tries = 0
    while len(rows) < count:
        tries += 1
        assert tries < 50 * count + 1000
        ps = params_of()
        x = point_of(ps)
        if x is None:
            continue
        c, s = cdf_sf(ps, mpf(x))
        p = as_type(float(s if upper else c), single)
        if not (0.0 < p < 1.0) or p == avoid:
            continue
        root = root_of(ps, p, x)
        rows.append((tuple(ps) + (p,), [root, kappa(p, root, pdf(ps, root))]))
    for ps, p, lo, hi in fixed:
        p = as_type(p, single)
        tail = (lambda t, ps=ps: cdf_sf(ps, t)[1]) if upper else (lambda t, ps=ps: cdf_sf(ps, t)[0])
        root = root_of(ps, p, bisect(tail, p, lo, hi, not upper))
        rows.append((tuple(ps) + (p,), [root, kappa(p, root, pdf(ps, root))]))
    return rows


def shape(rng, single, lo=1e-3, hi=1e6):
    """A shape parameter: small integers and half-integers, the ordinary range on a logarithmic
    scale, and both of its ends."""
    r = rng.random()
    if r < 0.12:
        v = float(rng.randint(1, 40))
    elif r < 0.2:
        v = rng.randint(1, 60) / 2
    elif r < 0.6:
        v = log_uniform(rng, 0.05, 200.0)
    elif r < 0.8:
        v = log_uniform(rng, 200.0, hi)
    else:
        v = log_uniform(rng, lo, 0.05)
    return as_type(v, single)


def psi(z):
    return mpmath.digamma(z)


# ===== gamma =====


def gamma_t(a, par, by_scale, x):
    return mpf(x) / mpf(par) if by_scale else mpf(par) * mpf(x)


def gamma_lnpdf(a, par, by_scale, x):
    a = mpf(a)
    t = gamma_t(a, par, by_scale, x)
    with mpmath.workprec(wide(a)):
        lr = -mpmath.log(mpf(par)) if by_scale else mpmath.log(mpf(par))
        return +(lr + (a - 1) * mpmath.log(t) - t - mpmath.loggamma(a))


def gamma_fn(a, par, by_scale, x):
    if x < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if x == 0:
        if a < 1:
            return [INF, INF, mpf(0), mpf(1)]
        if a == 1:
            r = 1 / mpf(par) if by_scale else mpf(par)
            return [r, mpmath.log(r), mpf(0), mpf(1)]
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    l = gamma_lnpdf(a, par, by_scale, x)
    p, q = gamma_pq(mpf(a), gamma_t(a, par, by_scale, x))
    return [mpmath.exp(l), l, p, q]


def gamma_point(rng, a, single, far=0.1):
    """A standard gamma argument of shape a: about the mean, in either tail down to the least
    float, or anywhere."""
    reach = reach_of(single)
    r = rng.random()
    if r < far:
        return log_uniform(rng, 1e-30, 1e3) * max(a, 1.0)
    if a >= 1.0:
        # Wilson and Hilferty's cube of a normal deviate.
        z = rng.uniform(-8, 8) if r < 0.55 else rng.uniform(-math.sqrt(2 * reach), math.sqrt(2 * reach))
        c = 1 - 1 / (9 * a) + z / (3 * math.sqrt(a))
        if c > 0:
            return a * c**3
        return a * math.exp(-rng.uniform(0, reach) / a)
    if r < 0.55:
        return math.exp(-rng.uniform(0, reach) / a) if rng.random() < 0.5 else rng.uniform(0, 5.0)
    if r < 0.8:
        return rng.uniform(0, reach + 5)
    return math.exp(-rng.uniform(0, reach) / a)


def rate_of(rng, single):
    r = rng.random()
    if r < 0.3:
        return 1.0
    return as_type(log_uniform(rng, 1e-3, 1e3) if r < 0.9 else log_uniform(rng, 1e-30, 1e30), single)


def gamma_moments(a, par, by_scale):
    a = mpf(a)
    b = 1 / mpf(par) if by_scale else mpf(par)
    with mpmath.workprec(wide(a)):
        h = a - mpmath.log(b) + mpmath.loggamma(a) + (1 - a) * psi(a)
        return [a / b, a / b**2, 2 / mpmath.sqrt(a), 6 / a, +h]


def gen_gamma(single):
    rng = random.Random(6101 + single)

    def params(hi=1e6):
        return (shape(rng, single, hi=hi), rate_of(rng, single), float(rng.random() < 0.3))

    def x_of(a, par, by_scale, t):
        x = as_type(t * par if by_scale else t / par, single)
        return x if math.isfinite(x) and x >= 0 else None

    rows = []
    while len(rows) < n(560):
        a, par, bs = params()
        if rng.random() < 0.04:
            x = as_type(rng.choice([0.0, -1.0, 5e-324, 1e-300]), single)
        else:
            x = x_of(a, par, bs, gamma_point(rng, a, single))
        if x is None:
            continue
        rows.append(((a, par, bs, x), gamma_fn(a, par, bs, x)))
    if not single:
        # Products and quotients of the argument and the scale beyond the normal range.
        for a, par, bs, x in [(1e-3, 1e-200, 0.0, 1e-200), (2.5, 1e-200, 0.0, 1e-150), (1e-3, 1e200, 1.0, 1e-200), (0.5, 1e200, 0.0, 1e200), (1.0, 1e-200, 0.0, 1e-200), (3.0, 1e-300, 1.0, 1e-290)]:
            rows.append(((a, par, bs, x), gamma_fn(a, par, bs, x)))
    emit("gamma", "fn", single, "The gamma distribution: shape param by_scale x : pdf ln_pdf cdf sf (param is the rate, or the scale with by_scale = 1)", rows)

    rows = []
    while len(rows) < n(150):
        a = as_type(log_uniform(rng, 1e6, 1e15) if rng.random() < 0.8 else log_uniform(rng, 1e-30, 1e-3), single)
        par, bs = rate_of(rng, single), float(rng.random() < 0.3)
        x = x_of(a, par, bs, gamma_point(rng, a, single, far=0.05))
        if x is None or x == 0:
            continue
        l = gamma_lnpdf(a, par, bs, x)
        rows.append(((a, par, bs, x), [mpmath.exp(l), l]))
    emit("gamma", "pdf", single, "The gamma distribution at shapes beyond 1e6 and below 1e-3: shape param by_scale x : pdf ln_pdf", rows)

    def point(ps):
        a, par, bs = ps
        x = x_of(a, par, bs, gamma_point(rng, a, single, far=0.0))
        return x if x else None

    cdf_sf = lambda ps, t: gamma_pq(mpf(ps[0]), gamma_t(ps[0], ps[1], ps[2], t))
    pdf = lambda ps, t: mpmath.exp(gamma_lnpdf(ps[0], ps[1], ps[2], t))
    fixed = [((a, 1.0, 0.0), p, 1e-300, 1e4) for a in (0.5, 1.0, 2.5, 30.0) for p in (0.5, 0.25, 0.75, 0.1)]
    small = lambda: params(hi=1e5)
    emit("gamma", "q", single, "The gamma distribution: shape param by_scale p : quantile kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, False, fixed))
    emit("gamma", "isf", single, "The gamma distribution: shape param by_scale q : isf kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, True, fixed))

    rows = []
    for _ in range(n(100)):
        a = shape(rng, single) if rng.random() < 0.8 else as_type(log_uniform(rng, 1e-30, 1e15), single)
        par, bs = rate_of(rng, single), float(rng.random() < 0.3)
        rows.append(((a, par, bs), gamma_moments(a, par, bs)))
    emit("gamma", "moments", single, "The gamma distribution: shape param by_scale : mean variance skewness kurtosis entropy", rows)


# ===== chi-squared =====


def chi_fn(k, x):
    return gamma_fn(mpf(k) / 2, 2.0, True, x)


def gen_chi_squared(single):
    rng = random.Random(6111 + single)

    def dof(hi=2e6):
        return as_type(2 * shape(rng, False, hi=hi / 2), single)

    def x_of(k, t):
        x = as_type(2 * t, single)
        return x if math.isfinite(x) and x >= 0 else None

    rows = []
    while len(rows) < n(560):
        k = dof()
        if rng.random() < 0.04:
            x = as_type(rng.choice([0.0, -1.0, 5e-324, 1e-300]), single)
        else:
            x = x_of(k, gamma_point(rng, k / 2, single))
        if x is None:
            continue
        rows.append(((k, x), chi_fn(k, x)))
    emit("chi_squared", "fn", single, "The chi-squared distribution: k x : pdf ln_pdf cdf sf", rows)

    rows = []
    while len(rows) < n(150):
        k = as_type(log_uniform(rng, 2e6, 1e15) if rng.random() < 0.8 else log_uniform(rng, 1e-30, 1e-3), single)
        x = x_of(k, gamma_point(rng, k / 2, single, far=0.05))
        if x is None or x == 0:
            continue
        l = gamma_lnpdf(mpf(k) / 2, 2.0, True, x)
        rows.append(((k, x), [mpmath.exp(l), l]))
    emit("chi_squared", "pdf", single, "The chi-squared distribution beyond 2e6 degrees of freedom and below 1e-3: k x : pdf ln_pdf", rows)

    def point(ps):
        x = x_of(ps[0], gamma_point(rng, ps[0] / 2, single, far=0.0))
        return x if x else None

    cdf_sf = lambda ps, t: gamma_pq(mpf(ps[0]) / 2, mpf(t) / 2)
    pdf = lambda ps, t: mpmath.exp(gamma_lnpdf(mpf(ps[0]) / 2, 2.0, True, t))
    fixed = [((k,), p, 1e-300, 1e4) for k in (1.0, 2.0, 5.0, 60.0) for p in (0.5, 0.25, 0.75, 0.1)]
    small = lambda: (dof(hi=2e5),)
    emit("chi_squared", "q", single, "The chi-squared distribution: k p : quantile kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, False, fixed))
    emit("chi_squared", "isf", single, "The chi-squared distribution: k q : isf kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, True, fixed))

    rows = []
    for _ in range(n(100)):
        k = dof() if rng.random() < 0.8 else as_type(log_uniform(rng, 1e-30, 1e15), single)
        kk = mpf(k)
        m = gamma_moments(kk / 2, 2.0, True)
        rows.append(((k,), [kk, 2 * kk, mpmath.sqrt(8 / kk), 12 / kk, m[4]]))
    emit("chi_squared", "moments", single, "The chi-squared distribution: k : mean variance skewness kurtosis entropy", rows)


# ===== beta =====


def beta_lnpdf(a, b, x):
    a, b, x = mpf(a), mpf(b), mpf(x)
    with mpmath.workprec(wide(a, b)):
        return +((a - 1) * mpmath.log(x) + (b - 1) * mpmath.log(1 - x) - lbeta(a, b))


def beta_fn(a, b, x):
    if x < 0 or x > 1:
        return [mpf(0), NEG_INF, mpf(0) if x < 0 else mpf(1), mpf(1) if x < 0 else mpf(0)]
    if x == 0 or x == 1:
        own, other = (a, b) if x == 0 else (b, a)
        tails = [mpf(0), mpf(1)] if x == 0 else [mpf(1), mpf(0)]
        if own < 1:
            return [INF, INF] + tails
        if own == 1:
            return [mpf(other), mpmath.log(mpf(other))] + tails
        return [mpf(0), NEG_INF] + tails
    l = beta_lnpdf(a, b, x)
    i, ic = ibeta_pair(mpf(a), mpf(b), mpf(x), 1 - mpf(x))
    return [mpmath.exp(l), l, i, ic]


def beta_point(rng, a, b, single, far=0.1):
    """An argument in (0, 1): about the mean on the scale of the logit, to either tail."""
    reach = reach_of(single)
    r = rng.random()
    if r < far:
        v = log_uniform(rng, tiny_of(single), 1.0)
        return v if rng.random() < 0.5 else 1 - v
    s = math.sqrt(1 / a + 1 / b)
    k = rng.uniform(-8, 8) if r < 0.6 else rng.uniform(-math.sqrt(2 * reach), math.sqrt(2 * reach))
    if a < 1 and rng.random() < 0.3:
        return math.exp(-rng.uniform(0, reach) / a)
    if b < 1 and rng.random() < 0.3:
        return 1 - math.exp(-rng.uniform(0, 36) / b)
    w = math.log(a / b) + k * s
    return 1 / (1 + exp(-w))


def beta_moments(a, b):
    a, b = mpf(a), mpf(b)
    c = a + b
    with mpmath.workprec(wide(a, b)):
        h = lbeta(a, b) - (a - 1) * psi(a) - (b - 1) * psi(b) + (c - 2) * psi(c)
        return [
            a / c,
            a * b / (c * c * (c + 1)),
            2 * (b - a) * mpmath.sqrt(c + 1) / ((c + 2) * mpmath.sqrt(a * b)),
            6 * ((a - b) ** 2 * (c + 1) - a * b * (c + 2)) / (a * b * (c + 2) * (c + 3)),
            +h,
        ]


def gen_beta(single):
    rng = random.Random(6121 + single)

    def params(hi=1e6):
        r = rng.random()
        if r < 0.08:
            return (1.0, shape(rng, single, hi=hi)) if rng.random() < 0.5 else (shape(rng, single, hi=hi), 1.0)
        a = shape(rng, single, hi=hi)
        b = as_type(a * log_uniform(rng, 0.2, 5.0), single) if r < 0.3 else shape(rng, single, hi=hi)
        return (a, b)

    def clean(x):
        x = as_type(x, single)
        return x if 0.0 < x < 1.0 else None

    rows = []
    while len(rows) < n(560):
        a, b = params()
        if rng.random() < 0.04:
            x = as_type(rng.choice([0.0, 1.0, -0.5, 1.5, 5e-324, 1e-300]), single)
        else:
            x = clean(beta_point(rng, a, b, single))
        if x is None:
            continue
        rows.append(((a, b, x), beta_fn(a, b, x)))
    emit("beta", "fn", single, "The beta distribution: a b x : pdf ln_pdf cdf sf", rows)

    rows = []
    while len(rows) < n(150):
        big = lambda: as_type(log_uniform(rng, 1e6, 1e15), single)
        small = lambda: as_type(log_uniform(rng, 1e-30, 1e-3), single)
        r = rng.random()
        a, b = (big(), big()) if r < 0.4 else (big(), shape(rng, single)) if r < 0.6 else (shape(rng, single), big()) if r < 0.8 else (small(), shape(rng, single)) if r < 0.9 else (shape(rng, single), small())
        x = clean(beta_point(rng, a, b, single, far=0.05))
        if x is None:
            continue
        l = beta_lnpdf(a, b, x)
        rows.append(((a, b, x), [mpmath.exp(l), l]))
    emit("beta", "pdf", single, "The beta distribution at shapes beyond 1e6 and below 1e-3: a b x : pdf ln_pdf", rows)

    point = lambda ps: clean(beta_point(rng, ps[0], ps[1], single, far=0.0))
    cdf_sf = lambda ps, t: ibeta_pair(mpf(ps[0]), mpf(ps[1]), t, 1 - t)
    pdf = lambda ps, t: mpmath.exp(beta_lnpdf(ps[0], ps[1], t))
    small = lambda: params(hi=1e5)
    emit("beta", "q", single, "The beta distribution: a b p : quantile kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, False, support=(0, 1)))
    emit("beta", "isf", single, "The beta distribution: a b q : isf kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, True, support=(0, 1)))

    rows = []
    for _ in range(n(100)):
        a, b = params() if rng.random() < 0.85 else (as_type(log_uniform(rng, 1e-20, 1e12), single), as_type(log_uniform(rng, 1e-20, 1e12), single))
        rows.append(((a, b), beta_moments(a, b)))
    emit("beta", "moments", single, "The beta distribution: a b : mean variance skewness kurtosis entropy", rows)


# ===== Student's t =====


def t_lnpdf(nu, x):
    nu, x = mpf(nu), mpf(x)
    h = nu / 2
    with mpmath.workprec(wide(nu) + 64):
        c = mpmath.loggamma(h + mpf(1) / 2) - mpmath.loggamma(h) - mpmath.log(mpmath.pi * nu) / 2
        return +(c - (h + mpf(1) / 2) * mpmath.log1p(x * x / nu))


# Up to this many degrees of freedom the distribution function is the incomplete beta
# function's continued fraction; beyond, the series about 0.
T_FRACTION = 1e6


def t_series(nu, x):
    """(P(X > |x|), P(X ≤ |x|)) by the series of the distribution function about 0,
    1/2 + x f(0) ₂F₁(1/2, (ν + 1)/2; 3/2; −x²/ν), for x² < ν/4; the precision covers the
    cancellation of the upper tail."""
    nu, x = mpf(nu), abs(mpf(x))
    assert x * x < nu / 4
    # The terms reach e^(x²/2) and the upper tail falls to e^(−x²/2).
    extra = int(float(x * x) * 1.5) + 64
    with mpmath.workprec(wide(nu) + 64 + extra):
        # (At this precision: the rounding of z reaches the upper tail in full.)
        z = -x * x / nu
        b = (nu + 1) / 2
        term = mpf(1)
        s = mpf(1)
        k = 0
        eps = mpf(2) ** (-mp.prec)
        while True:
            term *= (mpf(1) / 2 + k) * (b + k) / ((mpf(3) / 2 + k) * (k + 1)) * z
            s += term
            k += 1
            if abs(term) < eps and k > 4:
                break
        f0 = mpmath.exp(mpmath.loggamma(b) - mpmath.loggamma(nu / 2) - mpmath.log(mpmath.pi * nu) / 2)
        mid = x * f0 * s
        return +(mpf(1) / 2 - mid), +(mpf(1) / 2 + mid)


def t_tails(nu, x):
    """(P(X > |x|), P(X ≤ |x|)) for x ≠ 0."""
    nu, x = mpf(nu), abs(mpf(x))
    if nu > T_FRACTION:
        if x * x < nu / 4:
            return t_series(nu, x)
        # Below (5/4)^(−5·10⁵).
        return mpf(0), mpf(1)
    with mpmath.workprec(wide(nu) + 64):
        w = nu / (nu + x * x)
        v = x * x / (nu + x * x)
        i, ic = ibeta_pair(nu / 2, mpf(1) / 2, w, v)
        return +(i / 2), +(mpf(1) / 2 + ic / 2)


def t_cdf_sf(nu, x):
    if x == 0:
        return mpf(1) / 2, mpf(1) / 2
    small, big = t_tails(nu, x)
    return (small, big) if x < 0 else (big, small)


def t_fn(nu, x):
    l = t_lnpdf(nu, x)
    c, s = t_cdf_sf(nu, x)
    return [mpmath.exp(l), l, c, s]


def t_point(rng, nu, single, far=0.15):
    """An argument: about 0, and out to where the tail leaves the floats."""
    reach = reach_of(single)
    r = rng.random()
    sign = rng.choice([-1, 1])
    if r < far:
        return sign * log_uniform(rng, 1e-30, 1e30)
    if r < 0.25:
        return sign * log_uniform(rng, 1e-12, 1.0)
    # A normal deviate z stretched to the distribution: x² = ν(e^(z²/ν) − 1).
    z = rng.uniform(0, 8) if r < 0.65 else rng.uniform(0, math.sqrt(2 * reach))
    e = z * z / nu
    if e > 700:
        return sign * math.exp(min(e / 2, 340.0)) * math.sqrt(nu)
    return sign * math.sqrt(nu * math.expm1(e))


def t_dof(rng, single, hi=1e6):
    r = rng.random()
    if r < 0.12:
        return as_type(rng.choice([1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 30.0]), single)
    return shape(rng, single, hi=hi)


def t_moments(nu):
    v = mpf(nu)
    with mpmath.workprec(wide(v) + 64):
        h = (v + 1) / 2 * (psi((v + 1) / 2) - psi(v / 2)) + mpmath.log(v) / 2 + lbeta(v / 2, mpf(1) / 2)
        h = +h
    mean = mpf(0) if nu > 1 else NAN
    var = v / (v - 2) if nu > 2 else INF if nu > 1 else NAN
    skew = mpf(0) if nu > 3 else NAN
    kurt = 6 / (v - 4) if nu > 4 else INF if nu > 2 else NAN
    return [mean, var, skew, kurt, h]


def gen_student_t(single):
    rng = random.Random(6131 + single)

    def clean(x):
        x = as_type(x, single)
        return x if math.isfinite(x) else None

    rows = []
    while len(rows) < n(560):
        r = rng.random()
        nu = t_dof(rng, single) if r < 0.85 else as_type(log_uniform(rng, 1e6, 1e15) if r < 0.97 else log_uniform(rng, 1e15, top_of(single)), single)
        if rng.random() < 0.03:
            x = as_type(rng.choice([0.0, 5e-324, -1e-300, 1.0, -1.0]), single)
        else:
            x = clean(t_point(rng, nu, single))
        if x is None:
            continue
        if nu > T_FRACTION and abs(x) > 40:
            continue
        rows.append(((nu, x), t_fn(nu, x)))
    if not single:
        # Arguments whose square is beyond the range, beside few degrees of freedom.
        for nu, x in [(2e-3, 1e160), (2e-3, -1e160), (0.5, 1e300), (1e-3, 1e-200), (1.0, 1e200), (3.0, -1e100), (1e-2, 1e155), (1e-300, 1e10), (1e-300, -1e-10)]:
            rows.append(((nu, x), t_fn(nu, x)))
    emit("student_t", "fn", single, "Student's t distribution: nu x : pdf ln_pdf cdf sf", rows)

    rows = []
    while len(rows) < n(150):
        r = rng.random()
        nu = as_type(log_uniform(rng, 1e6, 1e15) if r < 0.6 else log_uniform(rng, 1e-30, 1e-3) if r < 0.85 else log_uniform(rng, 1e15, top_of(single)), single)
        x = clean(t_point(rng, nu, single, far=0.3))
        if x is None:
            continue
        l = t_lnpdf(nu, x)
        rows.append(((nu, x), [mpmath.exp(l), l]))
    emit("student_t", "pdf", single, "Student's t distribution, the density over the whole range: nu x : pdf ln_pdf", rows)

    def point(ps):
        x = clean(t_point(rng, ps[0], single, far=0.05))
        return x if x else None

    cdf_sf = lambda ps, t: t_cdf_sf(ps[0], t)
    pdf = lambda ps, t: mpmath.exp(t_lnpdf(ps[0], t))

    def dof():
        r = rng.random()
        return (t_dof(rng, single, hi=1e5) if r < 0.9 else as_type(log_uniform(rng, 1e6, 1e15), single),)

    def guarded(ps):
        x = point(ps)
        if x is None or (ps[0] > T_FRACTION and abs(x) > 30):
            return None
        return x

    emit("student_t", "q", single, "Student's t distribution: nu p : quantile kappa", inverse_rows(rng, single, n(200), dof, guarded, cdf_sf, pdf, False, avoid=0.5, support=(None, None)))
    emit("student_t", "isf", single, "Student's t distribution: nu q : isf kappa", inverse_rows(rng, single, n(200), dof, guarded, cdf_sf, pdf, True, avoid=0.5, support=(None, None)))

    rows = []
    for _ in range(n(100)):
        nu = t_dof(rng, single) if rng.random() < 0.8 else as_type(log_uniform(rng, 1e-20, 1e15), single)
        rows.append(((nu,), t_moments(nu)))
    emit("student_t", "moments", single, "Student's t distribution: nu : mean variance skewness kurtosis entropy", rows)


# ===== Fisher's F =====


def f_xy(d1, d2, x):
    d1, d2, x = mpf(d1), mpf(d2), mpf(x)
    den = d1 * x + d2
    return d1 * x / den, d2 / den


def f_lnpdf(d1, d2, x):
    a, b = mpf(d1) / 2, mpf(d2) / 2
    with mpmath.workprec(wide(a, b) + 64):
        if d1 == 2:
            # (1 + x/b)^(−(1 + b)): no power of x is left, and the logarithm vanishes with x.
            return +(-(1 + b) * mpmath.log1p(mpf(x) / b))
        w, v = f_xy(d1, d2, x)
        return +(a * mpmath.log(w) + b * mpmath.log(v) - lbeta(a, b) - mpmath.log(mpf(x)))


def f_cdf_sf(d1, d2, x):
    with mpmath.workprec(wide(d1, d2) + 64):
        w, v = f_xy(d1, d2, x)
        i, ic = ibeta_pair(mpf(d1) / 2, mpf(d2) / 2, w, v)
        return +i, +ic


def f_fn(d1, d2, x):
    if x < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if x == 0:
        if d1 < 2:
            return [INF, INF, mpf(0), mpf(1)]
        if d1 == 2:
            return [mpf(1), mpf(0), mpf(0), mpf(1)]
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    l = f_lnpdf(d1, d2, x)
    c, s = f_cdf_sf(d1, d2, x)
    return [mpmath.exp(l), l, c, s]


def f_point(rng, d1, d2, single, far=0.1):
    """An argument: the ratio of the beta variable's odds, about 1 on a logarithmic scale."""
    reach = reach_of(single)
    r = rng.random()
    if r < far:
        return log_uniform(rng, 1e-30, 1e30)
    a, b = d1 / 2, d2 / 2
    s = math.sqrt(1 / a + 1 / b)
    k = rng.uniform(-8, 8) if r < 0.6 else rng.uniform(-math.sqrt(2 * reach), math.sqrt(2 * reach))
    if a < 1 and rng.random() < 0.3:
        return math.exp(-rng.uniform(0, reach) / a)
    if b < 1 and rng.random() < 0.3:
        return exp(rng.uniform(0, reach) / b)
    w = k * s
    return math.exp(w) if abs(w) < 700 else None


def f_moments(d1, d2):
    p, q = mpf(d1), mpf(d2)
    a, b = p / 2, q / 2
    with mpmath.workprec(wide(a, b) + 64):
        h = mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b) + (1 - a) * psi(a) - (1 + b) * psi(b) + (a + b) * psi(a + b) + mpmath.log(q / p)
        h = +h
    mean = q / (q - 2) if d2 > 2 else INF
    var = 2 * q * q * (p + q - 2) / (p * (q - 2) ** 2 * (q - 4)) if d2 > 4 else INF if d2 > 2 else NAN
    skew = (2 * p + q - 2) * mpmath.sqrt(8 * (q - 4)) / ((q - 6) * mpmath.sqrt(p * (p + q - 2))) if d2 > 6 else INF if d2 > 4 else NAN
    kurt = 12 * (p * (5 * q - 22) * (p + q - 2) + (q - 4) * (q - 2) ** 2) / (p * (q - 6) * (q - 8) * (p + q - 2)) if d2 > 8 else INF if d2 > 6 else NAN
    return [mean, var, skew, kurt, h]


def gen_fisher_f(single):
    rng = random.Random(6141 + single)

    def dof(hi=2e6):
        r = rng.random()
        if r < 0.1:
            return as_type(rng.choice([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]), single)
        return as_type(2 * shape(rng, False, hi=hi / 2), single)

    def params(hi=2e6):
        return (dof(hi), dof(hi))

    def clean(x):
        if x is None:
            return None
        x = as_type(x, single)
        return x if math.isfinite(x) and x > 0 else None

    rows = []
    while len(rows) < n(560):
        d1, d2 = params()
        if rng.random() < 0.04:
            x = as_type(rng.choice([0.0, -1.0, 5e-324, 1e-300, 1e300]), single)
            if not math.isfinite(x):
                continue
        else:
            x = clean(f_point(rng, d1, d2, single))
        if x is None:
            continue
        rows.append(((d1, d2, x), f_fn(d1, d2, x)))
    if not single:
        # Ratios d₁x/d₂ beyond the normal range, beside few degrees of freedom.
        for d1, d2, x in [(2e-3, 3.0, 1e-320), (3.0, 2e-3, 1e305), (2e-3, 2e-3, 1e-300), (2e-3, 2e-3, 1e300), (1e-3, 1e200, 1e-150), (1e200, 1e-3, 1e150), (2.0, 5.0, 1e-300), (2.0, 1e-2, 1e300), (1e-300, 2.0, 1e-5), (4.0, 1e-300, 3.0)]:
            rows.append(((d1, d2, x), f_fn(d1, d2, x)))
    emit("fisher_f", "fn", single, "Fisher's F distribution: d1 d2 x : pdf ln_pdf cdf sf", rows)

    rows = []
    while len(rows) < n(150):
        big = lambda: as_type(log_uniform(rng, 2e6, 1e15), single)
        small = lambda: as_type(log_uniform(rng, 1e-30, 1e-3), single)
        r = rng.random()
        d1, d2 = (big(), big()) if r < 0.4 else (big(), dof()) if r < 0.6 else (dof(), big()) if r < 0.8 else (small(), dof()) if r < 0.9 else (dof(), small())
        x = clean(f_point(rng, d1, d2, single, far=0.05))
        if x is None:
            continue
        l = f_lnpdf(d1, d2, x)
        rows.append(((d1, d2, x), [mpmath.exp(l), l]))
    emit("fisher_f", "pdf", single, "Fisher's F distribution at degrees of freedom beyond 2e6 and below 1e-3: d1 d2 x : pdf ln_pdf", rows)

    point = lambda ps: clean(f_point(rng, ps[0], ps[1], single, far=0.0))
    cdf_sf = lambda ps, t: f_cdf_sf(ps[0], ps[1], t)
    pdf = lambda ps, t: mpmath.exp(f_lnpdf(ps[0], ps[1], t))
    small = lambda: params(hi=2e5)
    emit("fisher_f", "q", single, "Fisher's F distribution: d1 d2 p : quantile kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, False))
    emit("fisher_f", "isf", single, "Fisher's F distribution: d1 d2 q : isf kappa", inverse_rows(rng, single, n(200), small, point, cdf_sf, pdf, True))

    rows = []
    for _ in range(n(100)):
        d1, d2 = params() if rng.random() < 0.85 else (as_type(log_uniform(rng, 1e-20, 1e12), single), as_type(log_uniform(rng, 1e-20, 1e12), single))
        rows.append(((d1, d2), f_moments(d1, d2)))
    emit("fisher_f", "moments", single, "Fisher's F distribution: d1 d2 : mean variance skewness kurtosis entropy", rows)


GENERATORS = {
    "gamma": gen_gamma,
    "chi_squared": gen_chi_squared,
    "beta": gen_beta,
    "student_t": gen_student_t,
    "fisher_f": gen_fisher_f,
}

if __name__ == "__main__":
    for name, gen in GENERATORS.items():
        if wanted(name):
            gen(False)
            gen(True)
