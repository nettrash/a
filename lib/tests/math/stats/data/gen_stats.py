"""The reference data of the statistics tests (mpmath, 256 bits).

Run from this directory: `python3 gen_stats.py` (the repository's files), with `--only NAMES`
for some distributions, or `--big K --out DIR` for K times as many cases in DIR (the larger
harness, not in the repository).

A distribution writes up to three files of each float type, in the format of the
special-function data (`../../special/data/gen_common.py`, read by `../../special/common.rs`):

* `<name>_fn_<type>.txt`: `params… x : pdf ln_pdf cdf sf` (of a discrete one, `pmf ln_pmf cdf
  sf` at the integer `x`);
* `<name>_inv_<type>.txt`: `params… p : quantile isf`, both at the same `p`;
* `<name>_moments_<type>.txt`: `params… : mean variance skewness kurtosis entropy`.

The arguments are exact floats (f32 values in an `_f32` file) and every reference is a function
of those floats.
"""

import math
import os
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath

from gen_common import to_f32, write

mp = mpmath.mp
mpf = mpmath.mpf

BIG = 1
OUT = "."
ONLY = None
if "--big" in sys.argv:
    BIG = int(sys.argv[sys.argv.index("--big") + 1])
if "--out" in sys.argv:
    OUT = sys.argv[sys.argv.index("--out") + 1]
if "--only" in sys.argv:
    ONLY = sys.argv[sys.argv.index("--only") + 1].split(",")

NEG_INF = -math.inf


def n(k):
    return k * BIG


def wanted(name):
    return ONLY is None or name in ONLY


def as_type(x, single):
    return to_f32(x) if single else x


def ln(v):
    """ln of an mpmath value, −∞ at 0."""
    return mpmath.log(v) if v > 0 else NEG_INF


def invert(tail, target, x0, lower=None, upper=None):
    """The x with tail(x) = target for a monotone positive `tail`, by the secant method on
    logarithms from x0 (and a second point beside it), checked."""
    lt = mpmath.log(target)
    f = lambda x: mpmath.log(tail(x)) - lt
    with mpmath.workprec(mp.prec + 64):
        x = mpmath.findroot(f, (x0, x0 + (abs(x0) + 1) * mpf("1e-3")), solver="secant", tol=mpf(2) ** -(mp.prec), maxsteps=200)
        assert abs(f(x)) < mpf(2) ** -(mp.prec - 16), (target, x)
    return +x


def emit(name, kind, single, header, rows):
    if not wanted(name):
        return
    write(f"{OUT}/{name}_{kind}_{'f32' if single else 'f64'}.txt", header, rows)


def log_uniform(rng, a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))


def probabilities(rng, count, single):
    """Probabilities for the inverses: uniform, both ends on a logarithmic scale down to the
    least positive float, and a few exact ones."""
    tiny = 1e-44 if single else 1e-320
    ps = [0.5, 0.25, 0.75, 0.0, 1.0, tiny, 0.1, 0.9]
    while len(ps) < count:
        r = rng.random()
        if r < 0.4:
            p = rng.random()
        elif r < 0.7:
            p = log_uniform(rng, tiny * 10, 0.5)
        elif r < 0.9:
            p = 1.0 - log_uniform(rng, 1e-7 if single else 1e-16, 0.5)
        else:
            p = 0.5 + rng.uniform(-1, 1) * log_uniform(rng, 1e-7 if single else 1e-15, 0.1)
        p = as_type(p, single)
        if 0.0 <= p <= 1.0:
            ps.append(p)
    return [as_type(p, single) for p in ps]


# ===== normal =====


def normal_fn(mu, sigma, x):
    z = (mpf(x) - mpf(mu)) / mpf(sigma)
    e = -z * z / 2 - mpmath.log(mpf(sigma)) - mpmath.log(2 * mpmath.pi) / 2
    r2 = mpmath.sqrt(2)
    return [mpmath.exp(e), e, mpmath.erfc(-z / r2) / 2, mpmath.erfc(z / r2) / 2]


def std_normal_quantile(p):
    """Φ⁻¹(p) for 0 < p < 1 (p an exact mpmath value)."""
    r2 = mpmath.sqrt(2)
    if p == mpf(1) / 2:
        return mpf(0)
    if p < mpf(1) / 2:
        t0 = -mpmath.sqrt(-2 * mpmath.log(p)) if p < mpf("0.1") else mpf("-0.5")
        return invert(lambda x: mpmath.erfc(-x / r2) / 2, p, t0)
    q = 1 - p
    t0 = mpmath.sqrt(-2 * mpmath.log(q)) if q < mpf("0.1") else mpf("0.5")
    return invert(lambda x: mpmath.erfc(x / r2) / 2, q, t0)


def normal_inv(mu, sigma, p):
    if p == 0.0:
        return [NEG_INF, math.inf]
    if p == 1.0:
        return [math.inf, NEG_INF]
    z = std_normal_quantile(mpf(p))
    # The inverse survival function at p is the quantile at 1 − p: −z about the mean.
    return [mpf(mu) + mpf(sigma) * z, mpf(mu) - mpf(sigma) * z]


def normal_moments(mu, sigma):
    s = mpf(sigma)
    return [mpf(mu), s * s, mpf(0), mpf(0), mpmath.log(s) + mpmath.log(2 * mpmath.pi * mpmath.e) / 2]


def normal_params(rng, single):
    r = rng.random()
    if r < 0.3:
        return (0.0, 1.0)
    big = 1e15 if single else 1e150
    sigma = log_uniform(rng, 1e-3, 1e3) if r < 0.9 else log_uniform(rng, 1 / big, big)
    mu = 0.0 if rng.random() < 0.2 else rng.choice([-1, 1]) * log_uniform(rng, 1e-3, 1e3)
    return (as_type(mu, single), as_type(sigma, single))


def gen_normal(single):
    rng = random.Random(5701 + single)
    reach = 13.5 if single else 38.6
    rows = []
    for i in range(n(900)):
        mu, sigma = normal_params(rng, single)
        r = rng.random()
        if r < 0.45:
            z = rng.uniform(-reach, reach)
        elif r < 0.8:
            z = rng.uniform(-6, 6)
        elif r < 0.9:
            z = rng.choice([-1, 1]) * log_uniform(rng, 1e-12, 1e-1)
        else:
            z = rng.choice([-1, 1]) * rng.uniform(reach, reach * 1.2)
        x = as_type(mu + sigma * z, single)
        if not math.isfinite(x):
            continue
        rows.append(((mu, sigma, x), normal_fn(mu, sigma, x)))
    for x in [0.0, 1.0, -1.0, 9.0, -9.0, 37.0, -37.0, 38.5, -38.5, 5e-324, 1e-300]:
        x = as_type(x, single)
        rows.append(((0.0, 1.0, x), normal_fn(0.0, 1.0, x)))
    emit("normal", "fn", single, "The normal distribution: mu sigma x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(500), single):
        mu, sigma = normal_params(rng, single)
        rows.append(((mu, sigma, p), normal_inv(mu, sigma, p)))
    emit("normal", "inv", single, "The normal distribution: mu sigma p : quantile isf", rows)

    rows = []
    for _ in range(n(100)):
        mu, sigma = normal_params(rng, single)
        rows.append(((mu, sigma), normal_moments(mu, sigma)))
    emit("normal", "moments", single, "The normal distribution: mu sigma : mean variance skewness kurtosis entropy", rows)


# ===== uniform =====


def uniform_params(rng, single):
    r = rng.random()
    if r < 0.2:
        return (0.0, 1.0)
    a = rng.choice([-1, 1]) * log_uniform(rng, 1e-3, 1e3)
    if r < 0.6:
        b = a + log_uniform(rng, 1e-3, 1e3)
    else:
        # A narrow interval beside a large end: the differences cancel.
        b = a + abs(a) * log_uniform(rng, 1e-5 if single else 1e-13, 1e-1)
    a, b = as_type(a, single), as_type(b, single)
    return (a, b) if a < b else (0.0, 1.0)


def uniform_fn(a, b, x):
    w = mpf(b) - mpf(a)
    if x < a or x > b:
        return [mpf(0), NEG_INF, mpf(0) if x < a else mpf(1), mpf(1) if x < a else mpf(0)]
    return [1 / w, -mpmath.log(w), (mpf(x) - mpf(a)) / w, (mpf(b) - mpf(x)) / w]


def gen_uniform(single):
    rng = random.Random(5711 + single)
    rows = []
    for _ in range(n(500)):
        a, b = uniform_params(rng, single)
        r = rng.random()
        if r < 0.8:
            x = a + (b - a) * rng.random()
        elif r < 0.9:
            x = rng.choice([a, b])
        else:
            x = a + (b - a) * rng.uniform(-0.5, 1.5)
        x = as_type(x, single)
        rows.append(((a, b, x), uniform_fn(a, b, x)))
    emit("uniform", "fn", single, "The uniform distribution: a b x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(300), single):
        a, b = uniform_params(rng, single)
        w = mpf(b) - mpf(a)
        rows.append(((a, b, p), [mpf(a) + mpf(p) * w, mpf(b) - mpf(p) * w]))
    emit("uniform", "inv", single, "The uniform distribution: a b p : quantile isf", rows)

    rows = []
    for _ in range(n(100)):
        a, b = uniform_params(rng, single)
        w = mpf(b) - mpf(a)
        rows.append(((a, b), [(mpf(a) + mpf(b)) / 2, w * w / 12, mpf(0), mpf(-6) / 5, mpmath.log(w)]))
    emit("uniform", "moments", single, "The uniform distribution: a b : mean variance skewness kurtosis entropy", rows)


# ===== exponential =====


def exponential_fn(rate, x):
    if x < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    t = mpf(rate) * mpf(x)
    return [mpf(rate) * mpmath.exp(-t), mpmath.log(mpf(rate)) - t, -mpmath.expm1(-t), mpmath.exp(-t)]


def exponential_inv(rate, p):
    lo = -mpmath.log1p(-mpf(p)) / mpf(rate) if p < 1.0 else math.inf
    hi = -mpmath.log(mpf(p)) / mpf(rate) if p > 0.0 else math.inf
    return [lo, hi]


def gen_exponential(single):
    rng = random.Random(5721 + single)
    reach = 110.0 if single else 760.0

    def rate():
        r = rng.random()
        if r < 0.25:
            return 1.0
        return as_type(log_uniform(rng, 1e-3, 1e3) if r < 0.9 else log_uniform(rng, 1e-30, 1e30), single)

    rows = []
    for _ in range(n(800)):
        lam = rate()
        r = rng.random()
        if r < 0.5:
            t = rng.uniform(0, reach)
        elif r < 0.8:
            t = rng.uniform(0, 10)
        elif r < 0.95:
            t = log_uniform(rng, 1e-18, 1.0)
        else:
            t = -rng.uniform(0, 3)
        x = as_type(t / lam, single)
        if not math.isfinite(x):
            continue
        rows.append(((lam, x), exponential_fn(lam, x)))
    emit("exponential", "fn", single, "The exponential distribution: rate x : pdf ln_pdf cdf sf", rows)

    rows = []
    for p in probabilities(rng, n(400), single):
        lam = rate()
        rows.append(((lam, p), exponential_inv(lam, p)))
    emit("exponential", "inv", single, "The exponential distribution: rate p : quantile isf", rows)

    rows = []
    for _ in range(n(100)):
        lam = rate()
        l = mpf(lam)
        rows.append(((lam,), [1 / l, 1 / (l * l), mpf(2), mpf(6), 1 - mpmath.log(l)]))
    emit("exponential", "moments", single, "The exponential distribution: rate : mean variance skewness kurtosis entropy", rows)


# ===== Poisson =====


def gamma_pq(a, x):
    """(P(a, x), Q(a, x)) of exact mpmath values at 320 bits and more: the series of P below
    a + 1, Legendre's continued fraction of Q above, the other as the complement (mpmath's
    gammainc does not converge for large arguments). As `_pq` of the special-function data."""
    if x == 0:
        return mpf(0), mpf(1)
    extra = int(max(0, -mpmath.log(a, 2))) + 64 if a < 1 else 0
    wp = 320 + extra
    with mpmath.workprec(wp):
        lpre = a * mpmath.log(x) - x - mpmath.loggamma(a)
        if x < a + 1:
            t = 1 / a
            s = t
            k = 1
            while True:
                t *= x / (a + k)
                s += t
                if t < s * mpf(2) ** -(wp + 10):
                    break
                k += 1
            p = mpmath.exp(lpre) * s
            return +p, +(1 - p)
        if lpre < -2000:
            return mpf(1), mpf(0)
        tiny = mpf(2) ** -2000
        b0 = x - a + 1
        f = b0
        c = f
        d = mpf(0)
        k = 1
        while True:
            ak = k * (a - k)
            bk = b0 + 2 * k
            d = bk + ak * d
            if d == 0:
                d = tiny
            c = bk + ak / c
            if c == 0:
                c = tiny
            d = 1 / d
            delta = c * d
            f *= delta
            if abs(delta - 1) < mpf(2) ** -330:
                break
            k += 1
        q = mpmath.exp(lpre) / f
        return +(1 - q), +q


def poisson_pmf(lam, k):
    l = mpf(lam)
    if k < 0:
        return [mpf(0), NEG_INF]
    lp = k * mpmath.log(l) - l - mpmath.loggamma(k + 1)
    return [mpmath.exp(lp), lp]


def poisson_fn(lam, k):
    if k < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    # P(X ≤ k) = Q(k + 1, λ), P(X > k) = P(k + 1, λ).
    p, q = gamma_pq(mpf(k + 1), mpf(lam))
    return poisson_pmf(lam, k) + [q, p]


def poisson_entropy(lam):
    l = mpf(lam)
    mode = int(lam)
    total = mpf(0)

    def term(k):
        lp = k * mpmath.log(l) - l - mpmath.loggamma(k + 1)
        return -mpmath.exp(lp) * lp, lp

    k = mode
    while k >= 0:
        t, lp = term(k)
        total += t
        if lp < -200:
            break
        k -= 1
    k = mode + 1
    while True:
        t, lp = term(k)
        total += t
        if lp < -200:
            break
        k += 1
    return total


def gen_poisson(single):
    rng = random.Random(5731 + single)

    def lam(top):
        r = rng.random()
        if r < 0.15:
            v = float(rng.randint(1, 30))
        elif r < 0.6:
            v = log_uniform(rng, 1e-3, 1e3)
        elif r < 0.9:
            v = log_uniform(rng, 1e3, top)
        else:
            v = log_uniform(rng, 1e-30, 1e-3)
        return as_type(v, single)

    def k_of(l):
        sd = math.sqrt(l)
        r = rng.random()
        if r < 0.5:
            k = int(l + sd * rng.uniform(-8, 8))
        elif r < 0.8:
            k = int(l + sd * rng.uniform(-36, 36))
        elif r < 0.9:
            k = rng.randint(0, 20)
        else:
            k = int(l * log_uniform(rng, 1e-3, 1e3))
        return k if k >= 0 else rng.randint(-2, 3)

    # The distribution functions' references cost √λ terms: means to 10⁶ here.
    rows = []
    for _ in range(n(700)):
        l = lam(1e6)
        k = k_of(l)
        rows.append(((l, float(k)), poisson_fn(l, k)))
    emit("poisson", "fn", single, "The Poisson distribution: lambda k : pmf ln_pmf cdf sf", rows)

    # The probabilities alone, for means to 10¹⁵.
    rows = []
    for _ in range(n(400)):
        l = as_type(log_uniform(rng, 1e6, 1e15), single)
        k = k_of(l)
        if k > 2**52:
            continue
        rows.append(((l, float(k)), poisson_pmf(l, k)))
    emit("poisson", "pmf", single, "The Poisson distribution at large means: lambda k : pmf ln_pmf", rows)

    rows = []
    for _ in range(n(60)):
        r = rng.random()
        l = as_type(log_uniform(rng, 1e-3, 3e3) if r < 0.8 else log_uniform(rng, 5e4, 1e12), single)
        lm = mpf(l)
        rows.append(((l,), [lm, lm, 1 / mpmath.sqrt(lm), 1 / lm, poisson_entropy(l) if l < 4e3 else mpmath.log(2 * mpmath.pi * mpmath.e * lm) / 2 - 1 / (12 * lm) - 1 / (24 * lm**2) - mpf(19) / (360 * lm**3)]))
    emit("poisson", "moments", single, "The Poisson distribution: lambda : mean variance skewness kurtosis entropy", rows)


GENERATORS = {
    "normal": gen_normal,
    "uniform": gen_uniform,
    "exponential": gen_exponential,
    "poisson": gen_poisson,
}

if __name__ == "__main__":
    for name, gen in GENERATORS.items():
        if wanted(name):
            gen(False)
            gen(True)
