"""The reference data of the discrete distributions of counts (mpmath, 400 bits and more):
Bernoulli, binomial, geometric, negative binomial, hypergeometric and discrete uniform.

Run from this directory: `python3 gen_c.py` (the repository's files), with `--only NAMES` for
some distributions, or `--big K --out DIR` for K times as many cases in DIR (the larger harness,
not in the repository).

The files are those of `gen_stats.py`, in the format of the special-function data
(`../../special/data/gen_common.py`, read by `../../special/common.rs`):

* `<name>_fn_<type>.txt`: `params… k : pmf ln_pmf cdf sf`;
* `<name>_pmf_<type>.txt`: `params… k : pmf ln_pmf`, for parameters whose distribution functions
  have no reference here;
* `<name>_moments_<type>.txt`: `params… : mean variance skewness kurtosis entropy`.

The arguments are exact floats (f32 values of the probabilities and of `r` in an `_f32` file; the
integers are the same in both) and every reference is a function of those floats.

The references of the distribution functions are sums of probabilities: the tail on the side of
`k` away from the mode by the exact ratios of neighbouring probabilities, the other tail its
complement. Those of the negative binomial are the regularised incomplete beta function by its
continued fraction (as in `gen_gamma.py`), checked here against the sums.
"""

import math
import os
import random
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath

from gen_common import to_f32, write

mp = mpmath.mp
mpf = mpmath.mpf
mp.prec = 400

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
NAN = math.nan
EPS = mpf(2) ** -360


def n(k):
    return k * BIG


def wanted(name):
    return ONLY is None or name in ONLY


def as_type(x, single):
    return to_f32(x) if single else x


def emit(name, kind, single, header, rows):
    if not wanted(name):
        return
    write(f"{OUT}/{name}_{kind}_{'f32' if single else 'f64'}.txt", header, rows)


def log_uniform(rng, a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))


def ln(v):
    return mpmath.log(v) if v > 0 else NEG_INF


def wide(*values):
    """A precision that keeps 400 bits beside logarithms of gamma functions of the values."""
    top = max(abs(v) for v in values) + 2
    return 400 + 2 * int(math.log2(top)) + 64


def probability(rng, single):
    """A probability in (0, 1): uniform, beside 0 on a logarithmic scale down to 1e-300 (1e-38
    in f32), or beside 1 down to the last float below it."""
    r = rng.random()
    tiny = 1e-37 if single else 1e-300
    if r < 0.4:
        p = rng.uniform(0.01, 0.99)
    elif r < 0.6:
        p = log_uniform(rng, 1e-6, 0.1)
    elif r < 0.75:
        p = log_uniform(rng, tiny, 1e-6)
    elif r < 0.9:
        p = 1.0 - log_uniform(rng, 1e-7 if single else 1e-16, 0.1)
    else:
        p = rng.choice([0.5, 0.25, 0.75, 0.125, 1.0 - 2.0**-24 if single else 1.0 - 2.0**-53, tiny])
    p = as_type(p, single)
    if not 0.0 < p < 1.0:
        return 0.5
    return p


def tail_sum(ratio, start, step, end):
    """Σ w(j)/w(start) over j = start, start + step, … up to `end`, for the ratios
    `ratio(j) = w(j + step)/w(j)`, which fall: cut where what is left (bounded by the geometric
    series of the last ratio) is below 2^-360 of the sum."""
    s = t = mpf(1)
    j = start
    while j != end:
        r = ratio(j)
        t *= r
        s += t
        j += step
        if r < 1 and t < s * (1 - r) * EPS:
            break
    return s


def entropy_of(mode, low, high, up, down):
    """−Σ p ln p from the ratios of neighbouring probabilities: with w = p/p(mode), W = Σ w and
    U = Σ w ln w, it is ln W − U/W. A side is cut where w (1 − ln w) over 1 − ratio is below
    2^-300."""
    cut = mpf(2) ** -300
    W = mpf(1)
    U = mpf(0)
    for step, ratio, end in ((1, up, high), (-1, down, low)):
        w = mpf(1)
        j = mode
        while j != end:
            r = ratio(j)
            w *= r
            j += step
            if w == 0:
                break
            lw = mpmath.log(w)
            W += w
            U += w * lw
            if r < 1 and w * (1 - lw) < (1 - r) * cut:
                break
    return mpmath.log(W) - U / W


def edgeworth(variance, g1, g2):
    """The entropy's series near the normal distribution, to the second order."""
    return mpmath.log(2 * mpmath.pi * mpmath.e * variance) / 2 - (g1**2 / 12 + g2**2 / 48 + 7 * g1**4 / 48 - g1**2 * g2 / 8)


# ----- the regularised incomplete beta function, as in gen_gamma.py -----


def _cf(a, b, x, eps):
    # Lentz, d_{2m+1} = -(a+m)(a+b+m)x/((a+2m)(a+2m+1)), d_{2m} = m(b-m)x/((a+2m-1)(a+2m))
    tiny = mpf(10) ** (-mp.dps * 3)
    f = mpf(1)
    C = mpf(1)
    D = mpf(0)
    m = 0
    count = 0
    while True:
        for k in (1, 2):
            if k == 1:
                num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            else:
                m1 = m + 1
                num = m1 * (b - m1) * x / ((a + 2 * m1 - 1) * (a + 2 * m1))
            D = 1 + num * D
            if D == 0:
                D = tiny
            C = 1 + num / C
            if C == 0:
                C = tiny
            D = 1 / D
            delta = C * D
            f *= delta
            count += 1
        m += 1
        if abs(delta - 1) < eps:
            break
        assert count < 4000000, (a, b, x)
    return f


def ibeta_pair(a, b, x):
    """(I_x(a, b), 1 − I_x(a, b)) for exact a, b and x in (0, 1)."""
    with mpmath.workprec(wide(a, b)):
        a, b, x = mpf(a), mpf(b), mpf(x)
        y = 1 - x
        eps = mpf(2) ** -380
        lpre = a * mpmath.log(x) + b * mpmath.log(y) + mpmath.loggamma(a + b) - mpmath.loggamma(a) - mpmath.loggamma(b)
        if x < (a + 1) / (a + b + 2):
            small = mpmath.exp(lpre) / (a * _cf(a, b, x, eps))
            return +small, +(1 - small)
        small = mpmath.exp(lpre) / (b * _cf(b, a, y, eps))
        return +(1 - small), +small


# ===== Bernoulli =====


def bernoulli_fn(p, k):
    P = mpf(p)
    with mpmath.workprec(1400):
        Q = 1 - P
    if k < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if k == 0:
        return [Q, mpmath.log1p(-P), Q, P]
    if k == 1:
        return [P, ln(P), mpf(1), mpf(0)]
    return [mpf(0), NEG_INF, mpf(1), mpf(0)]


def bernoulli_moments(p):
    with mpmath.workprec(1400):
        P = mpf(p)
        Q = 1 - P
        v = P * Q
        return [P, +v, (Q - P) / mpmath.sqrt(v), (1 - 6 * v) / v, -P * mpmath.log(P) - Q * mpmath.log1p(-P)]


def gen_bernoulli(single):
    rng = random.Random(6101 + single)
    rows = []
    for _ in range(n(60)):
        p = probability(rng, single)
        for k in (-1, 0, 1, 2):
            rows.append(((p, float(k)), bernoulli_fn(p, k)))
    emit("bernoulli", "fn", single, "The Bernoulli distribution: p k : pmf ln_pmf cdf sf", rows)

    rows = []
    # The roots of the excess kurtosis, (3 ± √3)/6, and the floats beside them.
    for root in (0.21132486540518713, 0.7886751345948129):
        x = as_type(root, single)
        for _ in range(3):
            rows.append(((x,), bernoulli_moments(x)))
            x = as_type(math.nextafter(x, 1.0), single) if not single else to_f32(x * (1 + 2.0**-23))
    for _ in range(n(120)):
        p = probability(rng, single)
        rows.append(((p,), bernoulli_moments(p)))
    emit("bernoulli", "moments", single, "The Bernoulli distribution: p : mean variance skewness kurtosis entropy", rows)


# ===== geometric =====


def geometric_fn(p, k):
    if k < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    with mpmath.workprec(1400):
        P = mpf(p)
        lq = mpmath.log1p(-P)
        lp = mpmath.log(P) + k * lq
        t = (k + 1) * lq
        return [mpmath.exp(lp), +lp, -mpmath.expm1(t), mpmath.exp(t)]


def geometric_moments(p):
    with mpmath.workprec(1400):
        P = mpf(p)
        Q = 1 - P
        return [Q / P, Q / P**2, (2 - P) / mpmath.sqrt(Q), 6 + P**2 / Q, (-Q * mpmath.log(Q) - P * mpmath.log(P)) / P]


def gen_geometric(single):
    rng = random.Random(6111 + single)
    reach = 100.0 if single else 740.0
    rows = []
    for _ in range(n(500)):
        p = probability(rng, single)
        scale = -1.0 / math.log1p(-p)  # the k of a tail of 1/e
        r = rng.random()
        if r < 0.4:
            k = int(scale * rng.uniform(0, reach))
        elif r < 0.7:
            k = int(scale * rng.uniform(0, 5))
        elif r < 0.85:
            k = int(scale * log_uniform(rng, 1e-17, 1.0))
        elif r < 0.95:
            k = rng.randint(0, 20)
        else:
            k = rng.randint(-3, -1)
        if k > 2**62:
            k = rng.choice([2**62, 2**61, 2**60 + 2**20])
        rows.append(((p, float(k)), geometric_fn(p, int(float(k)))))
    emit("geometric", "fn", single, "The geometric distribution (failures before the first success): p k : pmf ln_pmf cdf sf", rows)

    rows = []
    for _ in range(n(120)):
        p = probability(rng, single)
        rows.append(((p,), geometric_moments(p)))
    emit("geometric", "moments", single, "The geometric distribution: p : mean variance skewness kurtosis entropy", rows)


# ===== discrete uniform =====


def uniform_fn(a, b, k):
    size = b - a + 1
    if k < a:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if k > b:
        return [mpf(0), NEG_INF, mpf(1), mpf(0)]
    return [mpf(1) / size, -mpmath.log(size), mpf(k - a + 1) / size, mpf(b - k) / size]


def uniform_moments(a, b):
    size = mpf(b - a + 1)
    one = b == a
    return [mpf(a + b) / 2, (size**2 - 1) / 12, NAN if one else mpf(0), NAN if one else -6 * (size**2 + 1) / (5 * (size**2 - 1)), mpmath.log(size)]


def exact_int(rng, top):
    """An integer of magnitude up to `top` that is an f64."""
    v = int(float(rng.choice([-1, 1]) * int(log_uniform(rng, 1, top))))
    return v


def uniform_ends(rng):
    r = rng.random()
    if r < 0.3:
        a = rng.randint(-20, 20)
        return a, a + rng.randint(0, 30)
    if r < 0.6:
        a = exact_int(rng, 1e6)
        return a, a + int(log_uniform(rng, 1, 1e9))
    if r < 0.8:
        a = exact_int(rng, 2.0**62)
        b = exact_int(rng, 2.0**62)
        return min(a, b), max(a, b)
    # The widest ranges: the size is above 2^53.
    return -(2**62) + rng.randint(0, 5) * 2**12, 2**62 - rng.randint(0, 5) * 2**12


def gen_uniform(single):
    rng = random.Random(6121 + single)
    rows = []
    for _ in range(n(300)):
        a, b = uniform_ends(rng)
        r = rng.random()
        if r < 0.7:
            k = rng.randint(a, b)
        elif r < 0.85:
            k = rng.choice([a, b, a - 1, b + 1])
        else:
            k = a + int((b - a) * rng.uniform(-0.5, 1.5))
        k = int(float(k))
        if abs(k) > 2**62:
            k = a
        rows.append(((float(a), float(b), float(k)), uniform_fn(a, b, k)))
    emit("discrete_uniform", "fn", single, "The discrete uniform distribution: a b k : pmf ln_pmf cdf sf", rows)

    rows = []
    for _ in range(n(80)):
        a, b = uniform_ends(rng)
        rows.append(((float(a), float(b)), uniform_moments(a, b)))
    rows.append(((3.0, 3.0), uniform_moments(3, 3)))
    emit("discrete_uniform", "moments", single, "The discrete uniform distribution: a b : mean variance skewness kurtosis entropy", rows)


# ===== binomial =====


def binomial_ln_pmf(nn, p, k):
    """ln of C(n, k) p^k (1 − p)^(n − k), 0 ≤ k ≤ n, 0 < p < 1 (in the caller's precision)."""
    P = mpf(p)
    return mpmath.loggamma(nn + 1) - mpmath.loggamma(k + 1) - mpmath.loggamma(nn - k + 1) + k * mpmath.log(P) + (nn - k) * mpmath.log1p(-P)


def binomial_pmf(nn, p, k):
    if k < 0 or k > nn:
        return [mpf(0), NEG_INF]
    with mpmath.workprec(wide(nn) + 100):
        lp = binomial_ln_pmf(nn, p, k)
        return [mpmath.exp(lp), +lp]


def binomial_fn(nn, p, k):
    if k < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if k > nn:
        return [mpf(0), NEG_INF, mpf(1), mpf(0)]
    P = mpf(p)
    Q = 1 - P
    odds = P / Q
    up = lambda j: (nn - j) * odds / (j + 1)
    down = lambda j: j / ((nn - j + 1) * odds)
    mode = min(nn, int((nn + 1) * P))
    with mpmath.workprec(wide(nn) + 100):
        if k < mode:
            low = mpmath.exp(binomial_ln_pmf(nn, p, k)) * tail_sum(down, k, -1, 0)
            pair = [low, 1 - low]
        elif k == nn:
            pair = [mpf(1), mpf(0)]
        else:
            high = mpmath.exp(binomial_ln_pmf(nn, p, k + 1)) * tail_sum(up, k + 1, 1, nn)
            pair = [1 - high, high]
        pair = [+pair[0], +pair[1]]
    return binomial_pmf(nn, p, k) + pair


def binomial_shape(nn, p):
    P = mpf(p)
    Q = 1 - P
    v = nn * P * Q
    return P, Q, v, (Q - P) / mpmath.sqrt(v), (1 - 6 * P * Q) / v


def binomial_moments(nn, p, summed):
    # (The weight of a neighbour of the mode is about p beside 1.)
    with mpmath.workprec(700 + int(-math.log2(min(p, 1 - p)))):
        P, Q, v, g1, g2 = binomial_shape(nn, p)
        if summed:
            odds = P / Q
            h = entropy_of(min(nn, int((nn + 1) * P)), 0, nn, lambda j: (nn - j) * odds / (j + 1), lambda j: j / ((nn - j + 1) * odds))
        else:
            h = edgeworth(v, g1, g2)
        return [nn * P, +v, +g1, +g2, +h]


def binomial_k(rng, nn, p):
    mean = nn * p
    sd = math.sqrt(nn * p * (1 - p))
    r = rng.random()
    if r < 0.45:
        k = int(mean + sd * rng.uniform(-8, 8))
    elif r < 0.75:
        k = int(mean + sd * rng.uniform(-36, 36))
    elif r < 0.85:
        k = rng.randint(0, 20)
    elif r < 0.95:
        k = nn - rng.randint(0, 20)
    else:
        k = int(nn * rng.random())
    return min(max(k, 0), nn) if rng.random() < 0.97 else rng.choice([-1, nn + 1])


def gen_binomial(single):
    rng = random.Random(6131 + single)

    def trials(top):
        r = rng.random()
        if r < 0.25:
            return rng.randint(1, 40)
        if r < 0.6:
            return int(log_uniform(rng, 1, 1e4))
        return int(log_uniform(rng, 1e4, top))

    # The distribution functions' references cost some 25σ terms: variances to about 10⁶, and a
    # few to 2.5·10⁹ (n to 10¹⁰, as far as the incomplete beta function's own data go).
    rows = []
    for i in range(n(660)):
        nn = trials(1e10)
        p = probability(rng, single)
        if nn * p * (1 - p) > 1e6:
            # Towards a Poisson: a mean of at most 10⁶.
            p = as_type(log_uniform(rng, 1.0, 1e6) / nn, single)
            if rng.random() < 0.5:
                p = as_type(1.0 - p, single)
            if not 0.0 < p < 1.0:
                p = 0.5
                nn = rng.randint(1, 4000000)
        k = binomial_k(rng, nn, p)
        rows.append(((float(nn), p, float(k)), binomial_fn(nn, p, k)))
    for i in range(n(24)):
        nn = int(log_uniform(rng, 1e7, 1e10))
        p = as_type(rng.uniform(0.02, 0.98), single)
        k = min(nn, max(0, int(nn * p + math.sqrt(nn * p * (1 - p)) * rng.uniform(-6, 6))))
        rows.append(((float(nn), p, float(k)), binomial_fn(nn, p, k)))
    emit("binomial", "fn", single, "The binomial distribution: n p k : pmf ln_pmf cdf sf", rows)

    # The probabilities alone, for n to 2^53.
    rows = []
    for _ in range(n(500)):
        r = rng.random()
        nn = int(log_uniform(rng, 1e10, 2.0**53)) if r < 0.85 else rng.choice([2**53, 2**53 - 1, 10**15, 2**52 + 1])
        r = rng.random()
        if r < 0.4:
            p = probability(rng, single)
        elif r < 0.7:
            p = as_type(log_uniform(rng, 1e-3, 1e9) / nn, single)
        else:
            p = as_type(1.0 - log_uniform(rng, 1e-3, 1e9) / nn, single)
        if not 0.0 < p < 1.0:
            p = as_type(0.3, single)
        k = int(float(binomial_k(rng, nn, p)))
        rows.append(((float(nn), p, float(k)), binomial_pmf(nn, p, k)))
    emit("binomial", "pmf", single, "The binomial distribution at large n: n p k : pmf ln_pmf", rows)

    rows = []
    for i in range(n(130)):
        r = rng.random()
        if r < 0.7:
            # The entropy by its sum.
            nn = trials(1e12)
            p = probability(rng, single)
            if nn * p * (1 - p) > 2.4e5:
                p = as_type(log_uniform(rng, 1e-2, 2e5) / nn, single)
                if not 0.0 < p < 1.0:
                    p = as_type(0.5, single)
                    nn = rng.randint(1, 900000)
            rows.append(((float(nn), p), binomial_moments(nn, p, True)))
        elif r < 0.8:
            # The series against the sum: variances from 2.5·10⁵ to 10⁷.
            p = as_type(rng.choice([0.5, rng.uniform(0.05, 0.95), log_uniform(rng, 1e-6, 0.05)]), single)
            nn = int(log_uniform(rng, 2.6e5, 1e7) / (p * (1 - p)))
            rows.append(((float(nn), p), binomial_moments(nn, p, True)))
        else:
            # Beyond the sum's reach: the series itself in mpmath.
            nn = int(log_uniform(rng, 1e9, 2.0**53))
            p = as_type(rng.uniform(0.001, 0.999), single)
            rows.append(((float(nn), p), binomial_moments(nn, p, False)))
    emit("binomial", "moments", single, "The binomial distribution: n p : mean variance skewness kurtosis entropy", rows)


# ===== negative binomial =====


def negbin_ln_pmf(r, p, k):
    R, P = mpf(r), mpf(p)
    return mpmath.loggamma(k + R) - mpmath.loggamma(k + 1) - mpmath.loggamma(R) + R * mpmath.log(P) + k * mpmath.log1p(-P)


def negbin_pmf(r, p, k):
    if k < 0:
        return [mpf(0), NEG_INF]
    with mpmath.workprec(wide(r, k, 1 / r) + 100):
        lp = negbin_ln_pmf(r, p, k)
        return [mpmath.exp(lp), +lp]


def negbin_sums(r, p, k):
    """(cdf, sf) at k ≥ 0 by the sums of the probabilities."""
    with mpmath.workprec(wide(r, k) + 100):
        R, P = mpf(r), mpf(p)
        Q = 1 - P
        up = lambda j: (j + R) * Q / (j + 1)
        down = lambda j: j / ((j - 1 + R) * Q)
        mode = int((R - 1) * Q / P) if r > 1 else 0
        if k < mode:
            low = mpmath.exp(negbin_ln_pmf(r, p, k)) * tail_sum(down, k, -1, 0)
            return +low, +(1 - low)
        high = mpmath.exp(negbin_ln_pmf(r, p, k + 1)) * tail_sum(up, k + 1, 1, None)
        return +(1 - high), +high


def negbin_fn(r, p, k, check):
    if k < 0:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    # P(X ≤ k) = I_p(r, k + 1).
    c, s = ibeta_pair(mpf(r), mpf(k + 1), mpf(p))
    if check:
        c2, s2 = negbin_sums(r, p, k)
        assert abs(c - c2) <= abs(c) * mpf(2) ** -300 and abs(s - s2) <= abs(s) * mpf(2) ** -300, (r, p, k)
    return negbin_pmf(r, p, k) + [c, s]


def negbin_shape(r, p):
    R, P = mpf(r), mpf(p)
    Q = 1 - P
    return R, P, Q, R * Q / P, R * Q / P**2, (2 - P) / mpmath.sqrt(R * Q), 6 / R + P**2 / (R * Q)


def negbin_moments(r, p, summed):
    with mpmath.workprec(700):
        R, P, Q, mean, v, g1, g2 = negbin_shape(r, p)
        if summed:
            mode = int((R - 1) * Q / P) if r > 1 else 0
            h = entropy_of(mode, 0, None, lambda j: (j + R) * Q / (j + 1), lambda j: j / ((j - 1 + R) * Q))
        else:
            h = edgeworth(v, g1, g2)
        return [+mean, +v, +g1, +g2, +h]


def negbin_k(rng, r, p):
    mean = r * (1 - p) / p
    sd = math.sqrt(r * (1 - p)) / p
    if not mean < 2.0**52:
        # A mean beyond the integers: the k that there are, far below it.
        return int(log_uniform(rng, 1, 2.0**53)) if rng.random() < 0.8 else rng.randint(0, 20)
    x = rng.random()
    if x < 0.4:
        k = int(mean + sd * rng.uniform(-8, 8))
    elif x < 0.6:
        k = int(mean + sd * rng.uniform(-30, 40))
    elif x < 0.75:
        k = rng.randint(0, 20)
    elif x < 0.9:
        k = int((mean + 1) * log_uniform(rng, 1e-3, 1e3))
    else:
        # The far upper tail: about (1 − p)^k.
        k = int(mean + rng.uniform(0, 700) / p)
    if k < 0:
        k = rng.randint(0, 3)
    return k if rng.random() < 0.97 else -rng.randint(1, 3)


def gen_negbin(single):
    rng = random.Random(6141 + single)

    def successes(low, top):
        x = rng.random()
        if x < 0.25:
            return float(rng.randint(1, 30))
        if x < 0.35:
            return rng.randint(1, 60) / 2
        if x < 0.5:
            return as_type(log_uniform(rng, low, 1.0), single)
        return as_type(log_uniform(rng, 1.0, top), single)

    # The distribution functions, in the ranges of the incomplete beta function's own data: r
    # from 10⁻⁵ and r, k to 10⁶, with p from 10⁻⁶.
    rows = []
    for i in range(n(700)):
        r = successes(1e-5, 1e6)
        x = rng.random()
        if x < 0.5:
            p = as_type(rng.uniform(0.01, 0.99), single)
        elif x < 0.8:
            p = as_type(log_uniform(rng, 1e-6, 0.1), single)
        else:
            p = as_type(1.0 - log_uniform(rng, 1e-7 if single else 1e-12, 0.1), single)
        if not 0.0 < p < 1.0:
            p = 0.5
        k = negbin_k(rng, r, p)
        if k > 2e6:
            k = int(log_uniform(rng, 1, 2e6))
        # The sums as a check where they are short.
        check = i % 4 == 0 and p > 1e-2 and r * (1 - p) / p**2 < 1e6
        rows.append(((r, p, float(k)), negbin_fn(r, p, k, check)))
    emit("negative_binomial", "fn", single, "The negative binomial distribution (failures before the r-th success): r p k : pmf ln_pmf cdf sf", rows)

    # The probabilities alone: any r, p and k.
    rows = []
    for _ in range(n(450)):
        x = rng.random()
        if x < 0.5:
            r = successes(1e-30 if single else 1e-300, 1e7 if single else 1e15)
        elif x < 0.8:
            r = as_type(log_uniform(rng, 1e6, 1e30 if single else 1e18), single)
        else:
            r = as_type(log_uniform(rng, 1e-30 if single else 1e-300, 1e-5), single)
        p = probability(rng, single)
        k = negbin_k(rng, r, p)
        if k > 2**53:
            k = int(log_uniform(rng, 1, 2.0**53))
        k = int(float(k))
        rows.append(((r, p, float(k)), negbin_pmf(r, p, k)))
    emit("negative_binomial", "pmf", single, "The negative binomial distribution, any parameters: r p k : pmf ln_pmf", rows)

    rows = []
    for i in range(n(130)):
        x = rng.random()
        if x < 0.7:
            # The entropy by its sum: some 12σ + 70/p terms.
            r = successes(1e-6, 1e5)
            p = as_type(rng.uniform(0.01, 0.99) if rng.random() < 0.7 else log_uniform(rng, 2e-3, 0.1), single)
            if math.sqrt(r * (1 - p)) / p > 5e3:
                r = as_type(log_uniform(rng, 0.1, 30.0), single)
            rows.append(((r, p), negbin_moments(r, p, True)))
        elif x < 0.8:
            # The series against the sum.
            r = as_type(log_uniform(rng, 1.6e6, 1e7), single)
            p = as_type(rng.uniform(0.3, 0.9), single)
            rows.append(((r, p), negbin_moments(r, p, True)))
        else:
            r = as_type(log_uniform(rng, 1e9, 1e15), single)
            p = as_type(rng.uniform(0.001, 0.999), single)
            rows.append(((r, p), negbin_moments(r, p, False)))
    emit("negative_binomial", "moments", single, "The negative binomial distribution: r p : mean variance skewness kurtosis entropy", rows)


# ===== hypergeometric =====


def hyper_support(N, K, d):
    return max(0, d + K - N), min(d, K)


def hyper_ln_pmf(N, K, d, k):
    lg = lambda v: mpmath.loggamma(v + 1)
    return lg(K) - lg(k) - lg(K - k) + lg(N - K) - lg(d - k) - lg(N - K - d + k) - lg(N) + lg(d) + lg(N - d)


def hyper_pmf(N, K, d, k):
    lo, hi = hyper_support(N, K, d)
    if k < lo or k > hi:
        return [mpf(0), NEG_INF]
    if lo == hi:
        return [mpf(1), mpf(0)]
    if N <= 3000:
        # Exactly.
        f = Fraction(math.comb(K, k) * math.comb(N - K, d - k), math.comb(N, d))
        with mpmath.workprec(700):
            v = mpf(f.numerator) / mpf(f.denominator)
            lp = mpmath.log(mpf(f.numerator)) - mpmath.log(mpf(f.denominator))
            with mpmath.workprec(wide(N) + 100):
                assert abs(hyper_ln_pmf(N, K, d, k) - lp) < mpf(2) ** -380, (N, K, d, k)
            return [+v, +lp]
    with mpmath.workprec(wide(N) + 100):
        lp = hyper_ln_pmf(N, K, d, k)
        return [mpmath.exp(lp), +lp]


def hyper_ratios(N, K, d):
    up = lambda j: mpf((K - j) * (d - j)) / ((j + 1) * (N - K - d + j + 1))
    down = lambda j: mpf(j * (N - K - d + j)) / ((K - j + 1) * (d - j + 1))
    return up, down


def hyper_fn(N, K, d, k):
    lo, hi = hyper_support(N, K, d)
    if k < lo:
        return [mpf(0), NEG_INF, mpf(0), mpf(1)]
    if k > hi:
        return [mpf(0), NEG_INF, mpf(1), mpf(0)]
    up, down = hyper_ratios(N, K, d)
    mode = min(hi, max(lo, (d + 1) * (K + 1) // (N + 2)))
    with mpmath.workprec(wide(N) + 100):
        if k == hi:
            pair = [mpf(1), mpf(0)]
        elif k < mode:
            low = mpmath.exp(hyper_ln_pmf(N, K, d, k)) * tail_sum(down, k, -1, lo)
            pair = [+low, +(1 - low)]
        else:
            high = mpmath.exp(hyper_ln_pmf(N, K, d, k + 1)) * tail_sum(up, k + 1, 1, hi)
            pair = [+(1 - high), +high]
    if N <= 300:
        total = Fraction(sum(math.comb(K, j) * math.comb(N - K, d - j) for j in range(lo, k + 1)), math.comb(N, d))
        assert abs(mpf(total.numerator) / total.denominator - pair[0]) < mpf(2) ** -380
    return hyper_pmf(N, K, d, k) + pair


def hyper_moments(N, K, d, summed):
    lo, hi = hyper_support(N, K, d)
    with mpmath.workprec(700):
        Nm, Km, dm = mpf(N), mpf(K), mpf(d)
        mean = dm * Km / Nm
        if lo == hi:
            return [mean, mpf(0), NAN, NAN, mpf(0)]
        v = dm * Km * (Nm - Km) * (Nm - dm) / (Nm**2 * (Nm - 1))
        if N <= 300:
            # From the probabilities themselves, exactly.
            total = math.comb(N, d)
            ps = {j: Fraction(math.comb(K, j) * math.comb(N - K, d - j), total) for j in range(lo, hi + 1)}
            m1 = sum(j * q for j, q in ps.items())
            central = lambda e: sum((j - m1) ** e * q for j, q in ps.items())
            frac = lambda f: mpf(f.numerator) / mpf(f.denominator)
            assert abs(frac(m1) - mean) < mpf(2) ** -600 and abs(frac(central(2)) - v) < mpf(2) ** -600
            g1 = frac(central(3)) / frac(central(2)) ** mpf(1.5)
            g2 = frac(central(4)) / frac(central(2)) ** 2 - 3
        else:
            g1 = (Nm - 2 * Km) * mpmath.sqrt(Nm - 1) * (Nm - 2 * dm) / (mpmath.sqrt(dm * Km * (Nm - Km) * (Nm - dm)) * (Nm - 2))
            g2 = ((Nm - 1) * Nm**2 * (Nm * (Nm + 1) - 6 * Km * (Nm - Km) - 6 * dm * (Nm - dm)) + 6 * dm * Km * (Nm - Km) * (Nm - dm) * (5 * Nm - 6)) / (dm * Km * (Nm - Km) * (Nm - dm) * (Nm - 2) * (Nm - 3))
        if summed:
            up, down = hyper_ratios(N, K, d)
            mode = min(hi, max(lo, (d + 1) * (K + 1) // (N + 2)))
            h = entropy_of(mode, lo, hi, up, down)
        else:
            h = edgeworth(v, g1, g2)
        return [+mean, +v, +g1, +g2, +h]


def hyper_params(rng, top):
    r = rng.random()
    if r < 0.2:
        N = rng.randint(1, 60)
    elif r < 0.5:
        N = int(log_uniform(rng, 10, 1e4))
    else:
        N = int(log_uniform(rng, 1e4, top))

    def part():
        x = rng.random()
        if x < 0.5:
            return int(N * rng.random())
        if x < 0.75:
            return min(N, int(log_uniform(rng, 1, N + 1)))
        if x < 0.95:
            return max(0, N - int(log_uniform(rng, 1, N + 1)))
        return rng.choice([0, 1, N, N - 1, N // 2])

    return N, part(), part()


def hyper_variance(N, K, d):
    return d * K * (N - K) * (N - d) / (N * N * max(N - 1, 1))


def hyper_k(rng, N, K, d):
    lo, hi = hyper_support(N, K, d)
    mean = d * K / N
    sd = math.sqrt(hyper_variance(N, K, d))
    r = rng.random()
    if r < 0.45:
        k = int(mean + sd * rng.uniform(-8, 8))
    elif r < 0.75:
        k = int(mean + sd * rng.uniform(-36, 36))
    elif r < 0.85:
        k = lo + rng.randint(0, 10)
    elif r < 0.95:
        k = hi - rng.randint(0, 10)
    else:
        k = rng.randint(lo, hi)
    return min(max(k, lo), hi) if rng.random() < 0.96 else rng.choice([lo - 1, hi + 1])


def gen_hyper(single):
    rng = random.Random(6151 + single)
    # The distribution functions' references cost some 25σ terms: variances to 10⁶.
    rows = []
    for _ in range(n(600)):
        while True:
            N, K, d = hyper_params(rng, 1e12)
            if hyper_variance(N, K, d) <= 1e6:
                break
        k = hyper_k(rng, N, K, d)
        rows.append(((float(N), float(K), float(d), float(k)), hyper_fn(N, K, d, k)))
    emit("hypergeometric", "fn", single, "The hypergeometric distribution: N K n k : pmf ln_pmf cdf sf", rows)

    # The probabilities alone, for populations to 2^53.
    rows = []
    for _ in range(n(400)):
        N, K, d = hyper_params(rng, 2.0**53)
        if rng.random() < 0.1:
            N = rng.choice([2**53, 2**53 - 1, 10**15])
            K = int(N * rng.random())
            d = int(N * rng.random())
        k = int(float(hyper_k(rng, N, K, d)))
        rows.append(((float(N), float(K), float(d), float(k)), hyper_pmf(N, K, d, k)))
    emit("hypergeometric", "pmf", single, "The hypergeometric distribution, populations to 2^53: N K n k : pmf ln_pmf", rows)

    rows = []
    for _ in range(n(110)):
        r = rng.random()
        if r < 0.7:
            while True:
                N, K, d = hyper_params(rng, 1e12)
                if hyper_variance(N, K, d) <= 2.4e5:
                    break
            rows.append(((float(N), float(K), float(d)), hyper_moments(N, K, d, True)))
        elif r < 0.82:
            # The series against the sum: variances from 2.5·10⁵ to 10⁷.
            N = int(log_uniform(rng, 2e7, 1e10))
            K = int(N * rng.uniform(0.1, 0.9))
            d = int(N * rng.uniform(0.1, 0.9))
            v = hyper_variance(N, K, d)
            if not 2.6e5 < v < 1e7:
                f = rng.uniform(4e6, 4e7) / N
                N, K, d = int(N * f), int(K * f), int(d * f)
            rows.append(((float(N), float(K), float(d)), hyper_moments(N, K, d, True)))
        else:
            N = int(log_uniform(rng, 1e11, 2.0**53))
            K = int(N * rng.uniform(0.01, 0.99))
            d = int(N * rng.uniform(0.01, 0.99))
            rows.append(((float(N), float(K), float(d)), hyper_moments(N, K, d, False)))
    emit("hypergeometric", "moments", single, "The hypergeometric distribution: N K n : mean variance skewness kurtosis entropy", rows)


GENERATORS = {
    "bernoulli": gen_bernoulli,
    "geometric": gen_geometric,
    "discrete_uniform": gen_uniform,
    "binomial": gen_binomial,
    "negative_binomial": gen_negbin,
    "hypergeometric": gen_hyper,
}

if __name__ == "__main__":
    for name, gen in GENERATORS.items():
        if wanted(name):
            gen(False)
            gen(True)
