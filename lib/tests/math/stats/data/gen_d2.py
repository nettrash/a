#!/usr/bin/env python3
"""The constants of the samplers of the discrete distributions (`src/math/stats/sampler_d.rs`)
and an independent reference for their draws (`sampling_discrete_kat.txt`).

    python3 gen_d2.py constants          the constants and the table of Stirling's remainder
    python3 gen_d2.py kat [draws] [out]  the known answers (256 draws a case, into this directory)
    python3 gen_d2.py hats               the hat of HRUA, checked on a grid
    python3 gen_d2.py cells              the differences of logarithms of factorials, checked
    python3 gen_d2.py kernel             the library's own ln, ln1p, exp and Stirling, measured

The reference draws come from a reimplementation whose decisions share nothing with the
library's but the definition of the method. The generator (xoshiro256** seeded by SplitMix64) and the uniform
numbers are integer arithmetic. The proposals (the abscissa a trial looks at) are the paper's
formulas in IEEE doubles, which Python's floats are, in the order the library writes them. But
every decision is made from the definition, at 500 bits in mpmath:

* an inversion compares the uniform number with the sums of the exact probabilities;
* a rejection method accepts when `v ≤ f(y)/f(mode)` (BTPE), `ln(v α⁻¹/(a/us² + b)) ≤ ln f(k)`
  (PTRS) or `X² ≤ f(z)/f(mode)` (HRUA), with `f` from `loggamma`, and with none of the squeezes
  and none of the quick rejections: that the library's draws are the same shows its squeezes
  and its own logarithms decide as the exact comparison does;
* a logarithm that makes a value (the exponential tails of BTPE) is mpmath's. The geometric
  variate alone is made with a port of the library's own logarithms, because beyond 2⁵³ the
  floor of a quotient of floats is that quotient's and no other's; the port is checked against
  mpmath's floor at every draw.

The library can differ from this reference only where a comparison is closer than the error of
its own arithmetic, some 1e-15: not in a file of this size.
"""

import math
import os
import struct
import sys
from fractions import Fraction

import mpmath as mp

mp.mp.prec = 500
M64 = (1 << 64) - 1


# ----------------------------------------------------------------------------------------------
# The generator and its uniform draws (`a::math::random`).
# ----------------------------------------------------------------------------------------------


class Xoshiro256:
    def __init__(self, seed):
        s = []
        state = seed & M64
        for _ in range(4):
            state = (state + 0x9E3779B97F4A7C15) & M64
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
            s.append(z ^ (z >> 31))
        self.s = s

    def next_u64(self):
        s = self.s
        r = (s[1] * 5) & M64
        r = ((r << 7) | (r >> 57)) & M64
        r = (r * 9) & M64
        t = (s[1] << 17) & M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = ((s[3] << 45) | (s[3] >> 19)) & M64
        return r

    def f64(self):
        return (self.next_u64() >> 11) * 2.0**-53

    def open_f64(self):
        return ((self.next_u64() >> 12) + 0.5) * 2.0**-52

    def below(self, n):
        if n == 0:
            return 0
        m = self.next_u64() * n
        if (m & M64) < n:
            threshold = ((1 << 64) - n) % n
            while (m & M64) < threshold:
                m = self.next_u64() * n
        return m >> 64

    def between(self, lo, hi):
        span = hi - lo
        if span == M64:
            w = self.next_u64()
            return w - (1 << 64) if w >> 63 else w
        return lo + self.below(span + 1)


def exact(x):
    """A float as an mpf, exactly."""
    return mp.mpf(x)


# ----------------------------------------------------------------------------------------------
# The library's own elementary functions (`sampler_d.rs`), operation for operation: a geometric
# variate is the floor of a quotient of two of them, which beyond 2⁵³ is theirs to the last bit
# and no other logarithm's. `kernel` measures them against mpmath.
# ----------------------------------------------------------------------------------------------

LN2_HI = float(mp.floor(mp.log(2) * mp.mpf(2) ** 42) / mp.mpf(2) ** 42)
LN2_LO = float(mp.log(2) - LN2_HI)
INV_LN2 = float(1 / mp.log(2))
HALF_LN_2PI = float(mp.log(2 * mp.pi) / 2)
ATANH = [2.0 / k for k in range(25, 1, -2)]
EXP = [1.0 / math.factorial(k) for k in range(13, -1, -1)]
STIRLING = [0.0] + [
    float(mp.loggamma(k) - ((mp.mpf(k) - 0.5) * mp.log(k) - k + mp.log(2 * mp.pi) / 2))
    for k in range(1, 32)
]


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def atanh_tail(z):
    t = ATANH[0]
    for c in ATANH[1:]:
        t = t * z + c
    return t * z


def k_ln(x):
    e = 0
    if x < 2.0**-1022:
        x *= 2.0**54
        e = -54
    b = bits(x)
    e += (b >> 52) - 1023
    m = from_bits((b & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000)
    if m > math.sqrt(2.0):
        m *= 0.5
        e += 1
    f = m - 1.0
    s = f / (2.0 + f)
    lm = f - s * (f - atanh_tail(s * s))
    e = float(e)
    return (e * LN2_LO + lm) + e * LN2_HI


def k_ln1p(r):
    if abs(r) < 0.25:
        s = r / (2.0 + r)
        return r - s * (r - atanh_tail(s * s))
    w, c = one_plus(r)
    return k_ln(w) + c / w


def one_plus(r):
    w = 1.0 + r
    return w, (1.0 - (w - r) if r > 1.0 else r - (w - 1.0))


def k_phi(r):
    if abs(r) < 0.25:
        s = r / (2.0 + r)
        return -(s * (r - atanh_tail(s * s)))
    w, c = one_plus(r)
    return (k_ln(w) - r) + c / w


def k_exp(x):
    if x < -746.0:
        return 0.0
    k = float(math.floor(x * INV_LN2 + 0.5))
    r = (x - k * LN2_HI) - k * LN2_LO
    t = EXP[0]
    for c in EXP[1:]:
        t = t * r + c
    k = int(k)
    if k >= -1022:
        return t * 2.0**k
    return t * 2.0 ** (k + 54) * 2.0**-54


def k_stirling(x):
    if x < 32.0:
        return STIRLING[int(x)]
    w = 1.0 / (x * x)
    t = 1.0 / 156.0
    for c in [691.0 / 360360.0, 1.0 / 1188.0, 1.0 / 1680.0, 1.0 / 1260.0, 1.0 / 360.0, 1.0 / 12.0]:
        t = c - w * t
    return t / x


def k_cell(x, d):
    xf, yf, df = float(x), float(x + d), float(d)
    return -(yf - 0.5) * k_phi(df / xf) - df * (df - 0.5) / xf + (k_stirling(xf) - k_stirling(yf))


def kernel():
    """The errors of the port against mpmath, on random arguments."""
    import random

    rnd = random.Random(57)

    def ulps(got, want):
        want_f = float(want)
        return float(abs(mp.mpf(got) - want) / mp.mpf(math.ulp(want_f)))

    worst = {"ln": 0.0, "ln1p": 0.0, "phi": 0.0, "exp": 0.0}
    for _ in range(200000):
        x = math.ldexp(rnd.uniform(1.0, 2.0), rnd.randint(-1060, 1000))
        worst["ln"] = max(worst["ln"], ulps(k_ln(x), mp.log(exact(x))))
        x = rnd.uniform(0.5, 2.0)
        worst["ln"] = max(worst["ln"], ulps(k_ln(x), mp.log(exact(x))))
        r = rnd.choice([-1, 1]) * math.ldexp(rnd.uniform(1.0, 2.0), rnd.randint(-60, 3))
        if r > -1.0:
            worst["ln1p"] = max(worst["ln1p"], ulps(k_ln1p(r), mp.log1p(exact(r))))
            worst["phi"] = max(worst["phi"], ulps(k_phi(r), mp.log1p(exact(r)) - exact(r)))
        x = -math.ldexp(rnd.uniform(1.0, 2.0), rnd.randint(-30, 9))
        if x > -700:
            worst["exp"] = max(worst["exp"], ulps(k_exp(x), mp.exp(exact(x))))
    print("largest errors in ulps:", {k: round(v, 3) for k, v in worst.items()})
    assert worst["ln"] < 1.5 and worst["ln1p"] < 1.5 and worst["exp"] < 1.5 and worst["phi"] < 16

    def stirling(x):
        x = mp.mpf(x)
        return mp.loggamma(x) - ((x - 0.5) * mp.log(x) - x + mp.log(2 * mp.pi) / 2)

    s_worst = 0.0
    for x in list(range(1, 200)) + [10**k for k in range(3, 16)] + [P53]:
        s_worst = max(s_worst, ulps(k_stirling(float(x)), stirling(x)))
    print(f"stirling: {s_worst:.3f} ulps")
    assert s_worst < 2
    # cell against ln Γ(x) − ln Γ(x + d) + d ln x, relative to the larger of the value and of
    # d²/x (the size of its two leading terms).
    c_worst = 0.0
    for _ in range(40000):
        x = int(math.ldexp(rnd.uniform(1.0, 2.0), rnd.randint(0, 52)))
        span = rnd.choice([3, 30, int(math.sqrt(x)) * 8 + 2, x])
        d = rnd.randint(-min(span, x - 1), span)
        want = mp.loggamma(x) - mp.loggamma(x + d) + d * mp.log(x)
        scale = max(abs(want), mp.mpf(d) * d / x, mp.mpf(10) ** -300)
        c_worst = max(c_worst, float(abs(mp.mpf(k_cell(x, d)) - want) / scale))
    print(f"cell: largest error {c_worst:.3e} of max(|value|, d²/x)")
    assert c_worst < 1e-14


# ----------------------------------------------------------------------------------------------
# The reference samplers.
# ----------------------------------------------------------------------------------------------

COVER = {}


def hit(name):
    COVER[name] = COVER.get(name, 0) + 1


def bernoulli(rng, p):
    p = Fraction(p)
    if p >= 1:
        return 1
    while p > 0:
        x = p * (1 << 64)
        i = x.numerator // x.denominator
        w = rng.next_u64()
        if w != i:
            return int(w < i)
        p = x - i
    return 0


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def two_prod(a, b):
    def split(x):
        t = 134217729.0 * x
        hi = t - (t - x)
        return hi, x - hi

    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def ln_binomial(n, r, k):
    """ln of C(n, k) r^k (1 − r)^(n − k), r a float taken exactly."""
    r = exact(r)
    return (
        mp.loggamma(n + 1)
        - mp.loggamma(k + 1)
        - mp.loggamma(n - k + 1)
        + k * mp.log(r)
        + (n - k) * mp.log1p(-r)
    )


def binomial(rng, n, p):
    if n == 0 or p == 0.0:
        return 0
    if p == 1.0:
        return n
    flip = p > 0.5
    r = 1.0 - p if flip else p
    if float(n) * r < 10.0:
        hit("binomial inversion")
        x = invert(rng, lambda k: mp.exp(ln_binomial(n, r, k)), n)
    else:
        x = btpe(rng, n, r)
    return n - x if flip else x


def invert(rng, pmf, last):
    """The least k with u < pmf(0) + … + pmf(k)."""
    u = exact(rng.f64())
    k = 0
    total = pmf(0)
    while u >= total and (last is None or k < last):
        k += 1
        total += pmf(k)
    return k


def btpe(rng, n, r):
    nf = float(n)
    q = 1.0 - r
    ph, pl = two_prod(nf, r)
    fm, sl = two_sum(ph, r)
    lo = sl + pl
    mf = float(math.floor(fm))
    e0 = (fm - mf) + lo
    if e0 < 0.0:
        mf -= 1.0
        e0 += 1.0
    elif e0 >= 1.0:
        mf += 1.0
        e0 -= 1.0
    m = int(mf)
    # The mode and the fraction against the exact product.
    fm_exact = Fraction(n + 1) * Fraction(r)
    assert abs(Fraction(m) + Fraction(e0) - fm_exact) < Fraction(1, 10**15), (n, r)
    nrq = nf * r * q
    p1 = math.floor(2.195 * math.sqrt(nrq) - 4.6 * q) + 0.5
    dl = 0.5 - p1
    dr = 0.5 + p1
    c = 0.134 + 20.5 / (15.3 + mf)
    al = (e0 - dl) / (fm - (mf + dl) * r)
    laml = al * (1.0 + 0.5 * al)
    ar = (dr - e0) / ((mf + dr) * q)
    lamr = ar * (1.0 + 0.5 * ar)
    p2 = p1 * (1.0 + 2.0 * c)
    p3 = p2 + c / laml
    p4 = p3 + c / lamr
    at_mode = ln_binomial(n, r, m)
    while True:
        u = rng.f64() * p4
        v = rng.open_f64()
        if u <= p1:
            hit("btpe triangle")
            return m + math.floor(0.5 - p1 * v + u)
        if u <= p2:
            x = dl + (u - p1) / c
            v = v * c + 1.0 - abs(0.5 - x) / p1
            if v > 1.0:
                hit("btpe parallelogram, outside")
                continue
            d = math.floor(x)
            region = "parallelogram"
        elif u <= p3:
            x = math.floor(dl + float(mp.log(exact(v))) / laml)
            if x < -mf:
                hit("btpe left tail, below 0")
                continue
            d = x
            v = v * (u - p2) * laml
            region = "left tail"
        else:
            x = math.floor(dr - float(mp.log(exact(v))) / lamr)
            if x > n - m:
                hit("btpe right tail, above n")
                continue
            d = x
            v = v * (u - p3) * lamr
            region = "right tail"
        y = m + d
        k = abs(d)
        accept = mp.log(exact(v)) <= ln_binomial(n, r, y) - at_mode
        # Which of the library's steps this trial takes (for the coverage only).
        if not (k > 20 and k < 0.5 * nrq - 1.0):
            step = "products"
        else:
            rho = (k / nrq) * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / nrq + 0.5)
            t = -(k * k) / (2.0 * nrq)
            a = math.log(v)
            if a < t - rho:
                step = "squeeze accepts"
                assert accept, ("the squeeze accepts what the test rejects", n, r, y)
            elif a > t + rho:
                step = "squeeze rejects"
                assert not accept, ("the squeeze rejects what the test accepts", n, r, y)
            else:
                step = "exact test"
        hit(f"btpe {region}, {step}, {'accepted' if accept else 'rejected'}")
        if accept:
            return y


def ln_poisson(mean, k):
    return k * mp.log(exact(mean)) - exact(mean) - mp.loggamma(k + 1)


def poisson(rng, mean):
    if mean < 10.0:
        if mean <= 0.0:
            return 0
        hit("poisson inversion")
        return invert(rng, lambda k: mp.exp(ln_poisson(mean, k)), None)
    if mean >= 2.0**64:
        return (1 << 63) - 1
    base = math.floor(mean)
    frac = mean - base
    b = 0.931 + 2.53 * math.sqrt(mean)
    a = -0.059 + 0.02483 * b
    inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = rng.open_f64() - 0.5
        v = rng.open_f64()
        us = 0.5 - abs(u)
        j = math.floor((2.0 * a / us + b) * u + (frac + 0.43))
        k = base + j
        if k < 0:
            hit("ptrs below 0")
            continue
        lhs = mp.log(exact(v * inv_alpha / (a / (us * us) + b)))
        accept = lhs <= ln_poisson(mean, k)
        if us >= 0.07 and v <= vr:
            step = "quick acceptance"
            assert accept, ("the quick acceptance accepts what the test rejects", mean, k)
        elif us < 0.013 and v > us:
            step = "quick rejection"
            assert not accept, ("the quick rejection rejects what the test accepts", mean, k)
        else:
            step = "exact test"
        hit(f"ptrs {step}, {'accepted' if accept else 'rejected'}")
        if accept:
            return min(k, (1 << 63) - 1)


def geometric(rng, p):
    if p >= 1.0:
        return 0
    u = rng.open_f64()
    want = mp.floor(mp.log(exact(u)) / mp.log1p(-exact(p)))
    # The library's quotient of its own logarithms: within 2⁻⁵⁰ of the exact one, so that its
    # floor is the exact floor but for a draw in some 10¹⁵/k.
    x = k_ln(u) / k_ln1p(-p)
    got = (1 << 63) - 1 if x >= 2.0**63 else int(x)
    if want >= 2**64:
        hit("geometric, beyond an i64")
        assert got == (1 << 63) - 1, (p, u)
    else:
        assert abs(mp.mpf(x) - want) <= 1 + want * mp.mpf(2) ** -50, (p, u)
        if got == want:
            hit("geometric, the exact floor")
        elif want < 2**53:
            hit("geometric, not the exact floor, below 2^53")
        else:
            hit("geometric, not the exact floor, from 2^53")
    return got


def ln_cells(nn, g, m, k):
    """ln of 1/(k! (g − k)! (m − k)! (N − g − m + k)!)."""
    return -(
        mp.loggamma(k + 1)
        + mp.loggamma(g - k + 1)
        + mp.loggamma(m - k + 1)
        + mp.loggamma(nn - g - m + k + 1)
    )


def ln_hypergeometric(nn, g, m, k):
    return (
        ln_cells(nn, g, m, k)
        + mp.loggamma(g + 1)
        + mp.loggamma(nn - g + 1)
        + mp.loggamma(m + 1)
        + mp.loggamma(nn - m + 1)
        - mp.loggamma(nn + 1)
    )


def hypergeometric(rng, nn, kk, n):
    bad = nn - kk
    g = min(kk, bad)
    m = min(n, nn - n)
    if g == 0 or m == 0:
        z = 0
    else:
        a, b = min(g, m), max(g, m)
        if a * b < 10 * nn:
            hit("hypergeometric inversion")
            z = invert(rng, lambda k: mp.exp(ln_hypergeometric(nn, a, b, k)), a)
        else:
            z = hrua(rng, nn, a, b)
    if kk > bad:
        z = m - z
    return kk - z if m < n else z


D1 = float(2 * mp.sqrt(2 / mp.e))
D2 = float(3 - 2 * mp.sqrt(3 / mp.e))


def hrua(rng, nn, g, m):
    prod = g * m
    base = prod // nn
    frac = float(prod % nn) / float(nn)
    d4 = float(g) / float(nn)
    var = float(nn - m) * float(m) * d4 * (1.0 - d4) / float(nn - 1)
    d7 = math.sqrt(var + 0.5)
    d8 = D1 * d7 + D2
    centre = frac + 0.5
    cut = math.floor(centre + 16.0 * d7)
    mode = (m + 1) * (g + 1) // (nn + 2)
    at_mode = ln_cells(nn, g, m, mode)
    while True:
        xu = rng.open_f64()
        yu = rng.f64()
        w = math.floor(centre + d8 * (yu - 0.5) / xu)
        if w >= cut or base + w < 0 or base + w > g:
            hit("hrua outside")
            continue
        z = base + w
        t = ln_cells(nn, g, m, z) - at_mode
        accept = 2 * mp.log(exact(xu)) <= t
        tf = float(t)
        if xu * (4.0 - xu) - 3.0 <= tf:
            step = "quick acceptance"
            assert accept
        elif xu * (xu - tf) >= 1.0:
            step = "quick rejection"
            assert not accept
        else:
            step = "exact test"
        hit(f"hrua {step}, {'accepted' if accept else 'rejected'}")
        if accept:
            return z


def uniform(rng, a, b):
    return a if a == b else rng.between(a, b)


class Categorical:
    """The alias table, by Vose's method in the order of the library."""

    def __init__(self, weights):
        n = len(weights)
        s, err = 0.0, 0.0
        for w in weights:
            s, e = two_sum(s, w)
            err += e
        total = s + err
        self.p = [w / total for w in weights]
        scaled = [q * float(n) for q in self.p]
        self.accept = [1.0] * n
        self.alias = list(range(n))
        large = [k for k in range(n) if scaled[k] >= 1.0]
        small = [k for k in range(n) if 0.0 < scaled[k] < 1.0]
        small += [k for k in range(n) if scaled[k] == 0.0]
        while small and large:
            s, l = small.pop(), large[-1]
            self.accept[s] = scaled[s]
            self.alias[s] = l
            scaled[l] = (scaled[l] + scaled[s]) - 1.0
            if scaled[l] < 1.0:
                large.pop()
                small.append(l)
        # The table's own probabilities against the weights', exactly.
        table = [Fraction(0)] * n
        for k in range(n):
            a = Fraction(self.accept[k])
            table[k] += a / n
            table[self.alias[k]] += (1 - a) / n
        exact_total = sum(Fraction(w) for w in weights)
        for k in range(n):
            want = Fraction(weights[k]) / exact_total
            assert abs(table[k] - want) <= Fraction(n, 2**50), (k, float(table[k]), float(want))
            assert weights[k] > 0 or table[k] == 0

    def sample(self, rng):
        k = rng.below(len(self.p))
        return k if rng.f64() < self.accept[k] else self.alias[k]


# ----------------------------------------------------------------------------------------------
# The cases: every branch of every method, and the ends of the parameters.
# ----------------------------------------------------------------------------------------------


I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
P53 = 1 << 53

CASES = [
    ("bernoulli", [0.25]),
    ("bernoulli", [0.999]),
    ("bernoulli", [1e-3]),
    ("bernoulli", [2.0**-80]),
    ("bernoulli", [0.0]),
    ("bernoulli", [1.0]),
    # Inversion.
    ("binomial", [1, 0.3]),
    ("binomial", [1, 0.9]),
    ("binomial", [10, 0.5]),
    ("binomial", [100, 0.05]),
    ("binomial", [100, 0.95]),
    ("binomial", [1 << 40, 5e-12]),
    ("binomial", [P53, 1e-16]),
    ("binomial", [P53, 1.0 - 2.0**-50]),
    ("binomial", [0, 0.5]),
    ("binomial", [7, 0.0]),
    ("binomial", [7, 1.0]),
    # BTPE.
    ("binomial", [20, 0.5]),
    ("binomial", [40, 0.5]),
    ("binomial", [1000, 0.3]),
    ("binomial", [1000, 0.7]),
    ("binomial", [1000, 0.01]),
    ("binomial", [100000, 0.4]),
    ("binomial", [10**6, 0.01]),
    ("binomial", [10**12, 1e-6]),
    ("binomial", [1 << 40, 0.5]),
    ("binomial", [P53, 0.5]),
    ("binomial", [P53, 3e-13]),
    ("binomial", [P53, 1.0 - 2.0**-40]),
    ("binomial", [P53 - 1, 0.123456789]),
    ("poisson", [1e-3]),
    ("poisson", [0.5]),
    ("poisson", [3.0]),
    ("poisson", [9.99]),
    ("poisson", [10.0]),
    ("poisson", [12.5]),
    ("poisson", [100.0]),
    ("poisson", [1e4]),
    ("poisson", [1e9 + 0.25]),
    ("poisson", [1e15]),
    ("poisson", [2.0**53 + 2.0]),
    ("poisson", [1e18]),
    ("poisson", [2.0**63]),
    ("poisson", [1e19]),
    ("poisson", [1e300]),
    ("geometric", [0.5]),
    ("geometric", [0.01]),
    ("geometric", [0.999]),
    ("geometric", [1e-9]),
    ("geometric", [1e-18]),
    ("geometric", [5e-324]),
    ("geometric", [1.0]),
    # Inversion.
    ("hypergeometric", [50, 5, 10]),
    ("hypergeometric", [52, 13, 13]),
    ("hypergeometric", [20, 10, 10]),
    ("hypergeometric", [40, 19, 19]),
    ("hypergeometric", [1000, 990, 995]),
    ("hypergeometric", [10**15, 10**7, 5 * 10**8]),
    ("hypergeometric", [P53, 1 << 26, 1 << 28]),
    ("hypergeometric", [P53, P53 - 3, 1 << 52]),
    ("hypergeometric", [10, 0, 5]),
    ("hypergeometric", [10, 10, 5]),
    ("hypergeometric", [10, 4, 10]),
    ("hypergeometric", [1, 1, 1]),
    # HRUA.
    ("hypergeometric", [44, 22, 22]),
    ("hypergeometric", [100, 40, 50]),
    ("hypergeometric", [1000, 300, 400]),
    ("hypergeometric", [1000, 700, 600]),
    ("hypergeometric", [1000, 300, 600]),
    ("hypergeometric", [1000, 700, 400]),
    ("hypergeometric", [10**6, 10**3, 5 * 10**5]),
    ("hypergeometric", [10**15, 4 * 10**14, 10**6]),
    ("hypergeometric", [P53, 1 << 30, 1 << 52]),
    ("hypergeometric", [P53, 1 << 52, 1 << 52]),
    ("hypergeometric", [P53 - 1, (1 << 52) + 12345, (1 << 51) + 777]),
    ("uniform", [1, 6]),
    ("uniform", [-3, 3]),
    ("uniform", [5, 5]),
    ("uniform", [0, 1 << 40]),
    ("uniform", [I64_MIN, I64_MAX]),
    ("uniform", [I64_MIN, I64_MIN + 2]),
    ("categorical", [1.0, 2.0, 5.0]),
    ("categorical", [1.0]),
    ("categorical", [0.0, 3.0, 0.0, 1.0, 0.0]),
    ("categorical", [0.1] * 10),
    ("categorical", [1e-300, 1.0, 1e300]),
    ("categorical", [float(k % 7) + 0.25 * (k % 3) for k in range(100)]),
    ("categorical", [1.0 / (k + 1.0) ** 2 for k in range(1000)]),
]


def reference(kind, params, seed, count):
    rng = Xoshiro256(seed)
    if kind == "bernoulli":
        return [bernoulli(rng, params[0]) for _ in range(count)]
    if kind == "binomial":
        return [binomial(rng, params[0], params[1]) for _ in range(count)]
    if kind == "poisson":
        return [poisson(rng, params[0]) for _ in range(count)]
    if kind == "geometric":
        return [geometric(rng, params[0]) for _ in range(count)]
    if kind == "hypergeometric":
        return [hypergeometric(rng, *params) for _ in range(count)]
    if kind == "uniform":
        return [uniform(rng, *params) for _ in range(count)]
    if kind == "categorical":
        table = Categorical(params)
        return [table.sample(rng) for _ in range(count)]
    raise ValueError(kind)


def kat(count, path):
    lines = [
        "# The first draws of the discrete samplers from Xoshiro256::new(seed), by gen_d2.py:",
        "# kind seed | parameters (a float as its bits) | draws",
    ]
    for i, (kind, params) in enumerate(CASES):
        seed = 1000 + i
        draws = reference(kind, params, seed, count)
        shown = " ".join(str(bits(p)) if isinstance(p, float) else str(p) for p in params)
        lines.append(f"{kind} {seed} | {shown} | {' '.join(str(d) for d in draws)}")
        print(kind, params, draws[:8], file=sys.stderr)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nbranches taken:", file=sys.stderr)
    for name in sorted(COVER):
        print(f"  {COVER[name]:8d}  {name}", file=sys.stderr)


# ----------------------------------------------------------------------------------------------
# Constants.
# ----------------------------------------------------------------------------------------------


def constants():
    ln2 = mp.log(2)
    hi = mp.floor(ln2 * mp.mpf(2) ** 42) / mp.mpf(2) ** 42
    print("LN2_HI     ", repr(float(hi)))
    print("LN2_LO     ", repr(float(ln2 - hi)))
    print("INV_LN2    ", repr(float(1 / ln2)), "(core::f64::consts::LOG2_E)")
    print("HALF_LN_2PI", repr(float(mp.log(2 * mp.pi) / 2)))
    print("HAT_SCALE  ", repr(D1))
    print("HAT_SHIFT  ", repr(D2))
    print("TAIL       ", repr(2.0**-75))
    print("STIRLING")
    for k in range(1, 32):
        x = mp.mpf(k)
        s = mp.loggamma(x) - ((x - 0.5) * mp.log(x) - x + mp.log(2 * mp.pi) / 2)
        print(f"    {float(s)!r},")


# ----------------------------------------------------------------------------------------------
# The hat of HRUA and the acceptance regions, on a grid.
# ----------------------------------------------------------------------------------------------


def hats():
    """For the ratio of uniforms to be exact, the region `X² ≤ f(⌊a + s(Y − 1/2)/X⌋)/f(mode)`
    has to lie in the unit square of `(X, Y)`: `√(f(k)/f(mode)) · max(|k − a|, |k + 1 − a|) ≤ s/2`
    for every `k`, with `a = μ + 1/2` and `s = D1 √(σ² + 1/2) + D2`. Checked here for every `k` of
    the support (within 16σ of the mean), for the reduced problems the library sends to HRUA."""
    worst = mp.mpf(0)
    checked = 0
    grid = []
    for nn in [20, 21, 40, 44, 50, 64, 100, 101, 128, 200, 257, 500, 1000, 4096, 10**4, 10**5]:
        for g in sorted({1, 2, 3, 5, 8, nn // 16, nn // 8, nn // 5, nn // 4, nn // 3, nn // 2}):
            for m in sorted({g, g + 1, 2 * g, nn // 8, nn // 4, nn // 3, nn // 2 - 1, nn // 2}):
                if 1 <= g <= m <= nn // 2 and g * m >= 10 * nn:
                    grid.append((nn, g, m))
    for nn in [10**7, 10**9, 10**12, 10**15, P53]:
        for g in [nn // 10**6, nn // 1000, nn // 7, nn // 2]:
            for m in [nn // 1000, nn // 7, nn // 2]:
                if 1 <= g <= m and g * m >= 10 * nn:
                    grid.append((nn, g, m))
    for nn, g, m in grid:
        mu = mp.mpf(g) * m / nn
        var = mp.mpf(nn - m) * m * g * (nn - g) / (mp.mpf(nn) ** 2 * (nn - 1))
        s = D1 * mp.sqrt(var + 0.5) + D2
        a = mu + 0.5
        mode = (m + 1) * (g + 1) // (nn + 2)
        top = ln_cells(nn, g, m, mode)
        sd = mp.sqrt(var)
        lo = max(0, int(mu - 16 * sd) - 1)
        hi = min(g, int(mu + 16 * sd) + 1)
        step = max(1, (hi - lo) // 4000)
        for k in range(lo, hi + 1, step):
            ratio = mp.exp((ln_cells(nn, g, m, k) - top) / 2)
            reach = max(abs(k - a), abs(k + 1 - a))
            if ratio * reach / (s / 2) > worst:
                worst, where = ratio * reach / (s / 2), (nn, g, m, k)
            checked += 1
    print(
        f"hrua: {len(grid)} problems, {checked} points, "
        f"least margin 1 - reach/half-width = {float(1 - worst):.3e} at {where}"
    )
    assert worst < 1


def cells():
    """The library's forms of the logarithms of ratios of probabilities, in mpmath, against the
    definition: the algebra of `cell`, not its rounding."""

    def phi(r):
        return mp.log1p(r) - r

    def stirling(x):
        x = mp.mpf(x)
        return mp.loggamma(x) - ((x - 0.5) * mp.log(x) - x + mp.log(2 * mp.pi) / 2)

    def cell(x, d):
        x = mp.mpf(x)
        return -(x + d - 0.5) * phi(d / x) - d * (d - 0.5) / x + stirling(x) - stirling(x + d)

    worst = mp.mpf(0)
    for n, r in [(40, 0.5), (1000, 0.3), (10**6, 0.01), (P53, 0.5), (P53, 3e-13)]:
        fm = Fraction(n + 1) * Fraction(r)
        m = fm.numerator // fm.denominator
        e0 = mp.mpf((fm - m).numerator) / (fm - m).denominator
        rr = exact(r)
        eps = (1 - e0 - rr) / ((n - m + 1) * rr)
        sd = math.sqrt(n * r * (1 - r))
        for d in [-int(6 * sd), -int(sd), -21, -1, 0, 1, 2, 21, int(sd), int(6 * sd)]:
            if not 0 <= m + d <= n:
                continue
            got = cell(m + 1, d) + cell(n - m + 1, -d) - d * mp.log1p(eps)
            want = ln_binomial(n, r, m + d) - ln_binomial(n, r, m)
            worst = max(worst, abs(got - want) / max(1, abs(want)))
    for mean in [10.0, 12.5, 1e4, 1e15, 2.0**60]:
        lam = exact(mean)
        for k in [1, 2, int(mean) // 2, int(mean), int(mean) + 7, 2 * int(mean)]:
            got = k * phi((lam - k) / k) - mp.log(2 * mp.pi * k) / 2 - stirling(k)
            worst = max(worst, abs(got - ln_poisson(mean, k)) / max(1, abs(ln_poisson(mean, k))))
    for nn, g, m in [(44, 22, 22), (1000, 300, 400), (10**15, 10**6, 4 * 10**14), (P53, 1 << 52, 1 << 52)]:
        mode = (m + 1) * (g + 1) // (nn + 2)
        x = [mode + 1, g - mode + 1, m - mode + 1, nn - g - m + mode + 1]
        l = mp.log1p(mp.mpf(x[0] * x[3] - x[1] * x[2]) / (x[1] * x[2]))
        sd = math.sqrt(m * g * (nn - g) * (nn - m) / nn**3)
        for d in [-int(5 * sd), -1, 0, 1, int(5 * sd)]:
            z = mode + d
            if not 0 <= z <= g:
                continue
            got = cell(x[0], d) + cell(x[1], -d) + cell(x[2], -d) + cell(x[3], d) - d * l
            want = ln_cells(nn, g, m, z) - ln_cells(nn, g, m, mode)
            worst = max(worst, abs(got - want) / max(1, abs(want)))
    for nn, g, m in [(50, 5, 10), (40, 19, 19), (10**15, 10**7, 5 * 10**8), (P53, 1 << 26, 1 << 28)]:
        t, v = nn + 1, nn - m + 1
        got = cell(v, -g) - cell(t, -g) + g * mp.log1p(-mp.mpf(m) / t)
        want = ln_hypergeometric(nn, g, m, 0)
        worst = max(worst, abs(got - want) / max(1, abs(want)))
    print(f"cells: largest difference from the definitions = {float(worst):.3e}")
    assert worst < mp.mpf(10) ** -100


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "constants"
    here = os.path.dirname(os.path.abspath(__file__))
    if what == "constants":
        constants()
    elif what == "kat":
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 256
        out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "sampling_discrete_kat.txt")
        kat(count, out)
    elif what == "hats":
        hats()
    elif what == "cells":
        cells()
    elif what == "kernel":
        kernel()
    else:
        sys.exit(__doc__)
