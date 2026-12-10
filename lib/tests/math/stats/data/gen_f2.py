"""The reference data of the hypothesis tests (`../hypothesis.rs`).

Run from this directory: `python3 gen_f2.py`. It needs mpmath, NumPy and SciPy (1.18 here), and
takes some minutes: the exact distribution of the Kolmogorov-Smirnov statistic of many data is
slow in Python.

The files (`hyp_*.txt`) are in the format of the special-function data
(`../../special/data/gen_common.py`, read by `../../special/common.rs`): a case a line,
`a1 a2 ... : hi1 lo1 hi2 lo2 ...`, every value the 16 hexadecimal digits of the bits of an f64,
each reference the double-double `hi + lo`. The arguments are exact floats (f32 values in an
`_f32` file); what they and the references are is said in the header of each file.

Every reference is the exact value of what the library defines, from the exact (rational) values
of the data:

* statistics in rational arithmetic (`fractions`), with mpmath at 400 bits or more for a root;
* the p-values of the t and chi-squared tests from mpmath's incomplete beta and gamma functions
  at the exact statistic;
* the exact null distributions in integers and rationals: Durbin's matrix for the
  Kolmogorov-Smirnov statistic (in fixed point with as many bits as the tail needs), Birnbaum
  and Tingey's sum for the one-sided one, counts of lattice paths for two samples, Gaussian
  binomials for Mann and Whitney's U, subset sums for Wilcoxon's signed ranks, binomial
  coefficients for Fisher's test;
* for the approximations (the normal ones of the rank tests, Royston's of the Shapiro-Wilk test,
  Pelz and Good's and the asymptotic tails of the Kolmogorov-Smirnov tests) the same formula at
  400 bits.

Each is also compared here with what SciPy computes, to a tolerance: the definitions are known to
be SciPy's. The largest differences are printed at the end: where SciPy is further from the exact
value than a few ulps, it shows there.
"""

import math
import os
import random
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath
import numpy as np
import scipy.special
import scipy.stats as st

from gen_common import to_f32, write

mp = mpmath.mp
mp.prec = 400
mpf = mpmath.mpf
NAN = math.nan

TWO_SIDED, LESS, GREATER = 0.0, 1.0, 2.0
ALT = {TWO_SIDED: "two-sided", LESS: "less", GREATER: "greater"}

# What `only` on the command line restricts the run to (a list of file stems); all otherwise.
ONLY = set(sys.argv[1:])


def wanted(stem):
    return not ONLY or stem in ONLY


def mpq(q):
    """The mpmath value of a fraction."""
    q = Fr(q)
    return mpf(q.numerator) / mpf(q.denominator)


# The largest relative difference from SciPy of each quantity, and where.
SCIPY = {}


def against(what, ours, theirs, tol, where=None):
    """Records the difference of a reference from SciPy's float, and checks it to `tol`."""
    ours_f = float(ours)
    theirs = float(theirs)
    if math.isnan(ours_f) or math.isnan(theirs):
        assert math.isnan(ours_f) and math.isnan(theirs), (what, ours_f, theirs, where)
        return
    scale = max(abs(ours_f), 1e-320)
    err = float(abs(mpf(theirs) - mpf(ours)) / mpf(scale)) if ours_f != theirs else 0.0
    if err > SCIPY.get(what, (0.0, None))[0]:
        SCIPY[what] = (err, (where, ours_f, theirs))
    else:
        SCIPY.setdefault(what, (0.0, None))
    assert err <= tol, (what, ours_f, theirs, err, where)


def cast(xs, single):
    return [to_f32(x) for x in xs] if single else list(xs)


def lcg(state):
    """The generator that the tests share for their large samples: the next state and a float
    in [0, 1)."""
    state = (state * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
    return state, (state >> 11) / 2.0**53


def bell(n, seed):
    """`n` data of a bell shape: sums of four of the generator's floats, less 2."""
    out = []
    s = seed
    for _ in range(n):
        t = 0.0
        for _ in range(4):
            s, u = lcg(s)
            t += u
        out.append(t - 2.0)
    return out


# ---------------------------------------------------------------------------------------------
# Kolmogorov's limiting distribution.


def kolmogorov(x):
    """(K(x), 1 - K(x)) of an mpmath x > 0."""
    if x <= 0:
        return mpf(0), mpf(1)
    with mp.workprec(2200):
        if x < 1:
            a = mp.pi**2 / (8 * x * x)
            c = mpmath.sqrt(2 * mp.pi) / x * mpmath.nsum(
                lambda k: mpmath.exp(-((2 * k - 1) ** 2) * a), [1, mp.inf]
            )
            return +c, 1 - c
        s = 2 * mpmath.nsum(lambda k: (-1) ** (int(k) - 1) * mpmath.exp(-2 * k * k * x * x), [1, mp.inf])
        return 1 - s, +s


def gen_kolmogorov():
    rng = random.Random(5701)
    xs = [0.0, -1.0, 1.0, 0.5, 2.0, 0.04, 0.03, 0.02, 18.0, 19.0, 19.3, 30.0, 1e-300, 1e300]
    xs += [math.exp(rng.uniform(math.log(0.03), math.log(20.0))) for _ in range(500)]
    xs += [rng.uniform(0.9, 1.1) for _ in range(60)]
    rows = []
    for x in xs:
        c, s = kolmogorov(mpf(x))
        if x > 0.2 and x < 5:
            against("kolmogorov cdf (kstwobign.cdf)", c, st.kstwobign.cdf(x), 1e-12, x)
            against("kolmogorov sf (kstwobign.sf)", s, st.kstwobign.sf(x), 1e-12, x)
        rows.append(([x], [c, s]))
    write("hyp_kolmogorov_f64.txt", "x : K(x), 1 - K(x) of Kolmogorov's limiting distribution", rows)


# ---------------------------------------------------------------------------------------------
# The exact distributions of the one-sample Kolmogorov-Smirnov statistics.


def smirnov(n, d, prec=400):
    """P(D+ >= d), d a fraction: Birnbaum and Tingey's sum."""
    d = Fr(d)
    if d <= 0:
        return mpf(1)
    if d >= 1:
        return mpf(0)
    with mp.workprec(prec):
        dm = mpq(d)
        total = mpf(0)
        comb = mpf(1)
        j = 0
        while True:
            b = 1 - d - Fr(j, n)
            if b <= 0 or j >= n:
                break
            a = dm + mpf(j) / n
            total += comb * a ** (j - 1) * mpq(b) ** (n - j)
            comb = comb * (n - j) / (j + 1)
            j += 1
        return total * dm


def ks_cdf(n, d, bits=None, terms=None):
    """P(D_n < d), d a fraction, as an mpmath value at the precision in force when it is used:
    n!/n^n (H^n)_kk by n products of a row vector with Durbin's matrix, in fixed point with
    `bits` fractional bits (enough for the tail 1 - cdf at the default). Every entry of H is
    positive. `terms` cuts the entries 1/s! off beyond s (for a wide matrix)."""
    d = Fr(d)
    nd = n * d
    if nd <= Fr(1, 2):
        return mpf(0)
    if d >= 1:
        return mpf(1)
    u = float(nd * d)
    if bits is None:
        bits = 420 + int(3 * u)
    if nd <= 1:
        with mp.workprec(bits + 64):
            return mpmath.factorial(n) / mpf(n) ** n * mpq(2 * nd - 1) ** n
    k = math.floor(nd) + 1
    m = 2 * k - 1
    h = k - nd
    top = m if terms is None else min(m, terms)
    one = 1 << bits

    def fixed(q):
        return (q.numerator << bits) // q.denominator

    fact = [1]
    for s in range(1, top + 1):
        fact.append(fact[-1] * s)
    w = [one // fact[s] for s in range(top + 1)]
    # h^s/s!, the part the first column and the last row lack.
    hw = [fixed(h**s / fact[s]) for s in range(top + 1)]
    corner = fixed((2 * h - 1) ** m / fact[m]) if (2 * h > 1 and top == m) else 0
    slot = 8 * ((2 * bits + 80 + 7) // 8)
    step_bytes = slot // 8
    wr = 0
    for s in range(top + 1):
        wr |= w[s] << (slot * (top - s))
    v = [0] * m
    v[k - 1] = one
    e = 0
    for step in range(1, n + 1):
        a = 0
        for i in range(m - 1, -1, -1):
            a = (a << slot) | v[i]
        prod = a * wr
        raw = prod.to_bytes((prod.bit_length() + 7) // 8 + step_bytes, "little")
        new = []
        for j in range(m):
            at = (j - 1 + top) * step_bytes
            x = int.from_bytes(raw[at : at + step_bytes], "little")
            # The rows beyond the cut contribute nothing; the first column and the last row
            # lack h^s/s!.
            if j == 0:
                for i in range(min(m, top)):
                    x -= v[i] * hw[i + 1]
            if m - j <= top and j >= 1:
                x -= v[m - 1] * hw[m - j]
            if j == 0 and top == m:
                x -= v[m - 1] * hw[m]
                x += v[m - 1] * corner
            new.append((x >> bits) * step // n)
        v = new
        shift = v[k - 1].bit_length() - bits
        if shift > 16:
            v = [x >> shift for x in v]
            e += shift
        elif shift < -16:
            v = [x << -shift for x in v]
            e += shift
    with mp.workprec(bits + 64):
        return mpf(v[k - 1]) * mpf(2) ** (e - bits)


def ks_pair(n, d, terms=None):
    """(P(D_n <= d), P(D_n > d)) exactly, d a fraction."""
    d = Fr(d)
    u = float(n * d * d)
    prec = 520 + int(3 * u)
    if d >= Fr(1, 2):
        with mp.workprec(prec):
            s = 2 * smirnov(n, d, prec) if d < 1 else mpf(0)
            return 1 - s, +s
    c = ks_cdf(n, d, terms=terms)
    with mp.workprec(prec):
        return +c, 1 - c


def pelz_good(n, d):
    """Pelz and Good's expansion of P(D_n < d), at the precision in force (d a float)."""
    n = mpf(n)
    z = mpmath.sqrt(n) * mpf(d)
    pi = mp.pi
    q = lambda e: mpmath.exp(-e * pi**2 / (8 * z * z))
    ks = range(1, 60)
    k0 = sum(q((2 * k - 1) ** 2) for k in ks)
    k1 = sum((pi**2 / 4 * (2 * k - 1) ** 2 - z**2) * q((2 * k - 1) ** 2) for k in ks)
    k2 = sum(
        (
            6 * z**6
            + 2 * z**4
            + pi**2 * (2 * z**4 - 5 * z**2) * (2 * k - 1) ** 2 / 4
            + pi**4 * (1 - 2 * z**2) * (2 * k - 1) ** 4 / 16
        )
        * q((2 * k - 1) ** 2)
        for k in ks
    )
    k2x = sum(pi**2 * k * k * q(4 * k * k) for k in ks)
    k3 = sum(
        (
            pi**6 * (2 * k - 1) ** 6 * (5 - 30 * z**2) / 64
            + pi**4 * (2 * k - 1) ** 4 * (-60 * z**2 + 212 * z**4) / 16
            + pi**2 * (2 * k - 1) ** 2 * (135 * z**4 - 96 * z**6) / 4
            - (30 * z**6 + 90 * z**8)
        )
        * q((2 * k - 1) ** 2)
        for k in ks
    )
    k3x = sum((-(pi**4) * k**4 + 3 * pi**2 * k * k * z * z) * q(4 * k * k) for k in ks)
    r = mpmath.sqrt(2 * pi)
    total = (
        r / z * k0
        + r / (6 * z**4) * k1 / mpmath.sqrt(n)
        + (r / (72 * z**7) * k2 - r / (36 * z**3) * k2x) / n
        + (r / (6480 * z**10) * k3 + r / (216 * z**6) * k3x) / n ** mpf(1.5)
    )
    return total


def smirnov_asymptotic(n, d):
    """The expansion the library takes for Smirnov's tail of very many data."""
    n = mpf(n)
    t = 6 * n * mpf(d) + 1
    z = t * t / (18 * n)
    v = 1 - (2 * z * z - 4 * z - 1) / (18 * n)
    return v * mpmath.exp(-z) if v > 0 else mpf(0)


def region_d(rng, n, lo_u, hi_u):
    """A float d with n d^2 uniform in [lo_u, hi_u]."""
    return math.sqrt(rng.uniform(lo_u, hi_u) / n)


def gen_ks_exact():
    """The two-sided distribution where the library is exact in double-double: n and d with
    n m min(m, 60) <= 3e6 (m the order of Durbin's matrix), the closed forms, and twice
    Smirnov's tail from n d^2 = 6.5."""
    rng = random.Random(5702)
    cases = []
    for n in [1, 2, 3, 4, 5, 7, 10, 16, 25, 40, 64, 100, 140, 200, 300]:
        # The closed forms and their edges.
        for t in [0.5, 0.5000001, 0.6, 0.75, 0.999, 1.0, 1.0000001, 1.5, 2.0, 2.5, 3.0]:
            cases.append((n, t / n))
        cases += [(n, 1.0 - 1.0 / n) for _ in range(1) if n > 2]
        cases += [(n, 0.5), (n, 0.49999), (n, 0.99), (n, 1.0)]
        reps = 12 if n <= 100 else 6
        for _ in range(reps):
            cases.append((n, region_d(rng, n, 0.02, 1.0)))
            cases.append((n, region_d(rng, n, 1.0, 6.5)))
        for _ in range(4):
            cases.append((n, region_d(rng, n, 6.5, 9.0)))
            cases.append((n, region_d(rng, n, 9.0, 300.0)))
        # Around the change to Smirnov's tail.
        cases += [(n, math.sqrt(6.49 / n)), (n, math.sqrt(6.51 / n))]
    # More data, where the matrix is still narrow enough.
    for n in [500, 1000, 3000, 10000]:
        for _ in range(4):
            m = math.sqrt(3.0e6 / n) if n < 800 else 3.0e6 / (60 * n)
            cases.append((n, rng.uniform(1.2, max(1.3, 0.45 * m)) / n))
        for _ in range(3):
            cases.append((n, region_d(rng, n, 9.0, 40.0)))
            cases.append((n, region_d(rng, n, 40.0, 340.0)))
        if n <= 1000:
            cases.append((n, region_d(rng, n, 6.5, 9.0)))
    rows = []
    for n, d in cases:
        if not 0.0 < d <= 1.0:
            continue
        nd = n * Fr(d)
        k = math.floor(nd) + 1
        m = 2 * k - 1
        u = float(nd * Fr(d))
        if not (d >= 0.5 or u >= 6.5 or nd <= 1 or n * m * min(m, 60) <= 3.0e6):
            continue
        if n >= 500 and u >= 9.0 and d < 0.5:
            # Twice the one-sided tail: it differs from the exact one by less than
            # e^(-6 n d^2) < 4e-24 of itself (checked with the matrix for n up to 300, below
            # and in `gen_ks_wide`), and the matrix would be thousands wide.
            with mp.workprec(600 + int(3 * u)):
                s = 2 * smirnov(n, d, 600 + int(3 * u))
                c = 1 - s
        else:
            c, s = ks_pair(n, d)
            if u >= 6.5 and d < 0.5:
                with mp.workprec(600 + int(3 * u)):
                    miller = 2 * smirnov(n, d, 600 + int(3 * u))
                    # The matrix is in fixed point: its own error is the second term.
                    slack = mpf(2) ** -(360 + int(3 * u))
                    assert abs(miller - s) <= s * mpmath.exp(-6 * u) + slack, (n, d)
        if 1e-6 < float(s) < 1 - 1e-6:
            against("ks_cdf (kstwo.cdf)", c, st.kstwo.cdf(d, n), 1e-3, (n, d))
            against("ks_sf (kstwo.sf)", s, st.kstwo.sf(d, n), 1e-3, (n, d))
        rows.append(([float(n), d], [c, s]))
    write(
        "hyp_ks_exact_f64.txt",
        "n d : P(D_n <= d), P(D_n > d) of the two-sided Kolmogorov-Smirnov statistic, exact",
        rows,
    )


def gen_ks_wide():
    """The two-sided distribution where the library computes it in f64: the matrix by a row
    vector (cut off at 1/40!) or by squaring, and twice Smirnov's tail from n d^2 = 4."""
    rng = random.Random(5703)
    cases = []
    for n in [600, 1000, 1500, 3000, 6000]:
        for lo, hi in [(0.3, 1.0), (1.0, 2.5), (2.5, 3.99), (4.0, 6.5)]:
            cases.append((n, region_d(rng, n, lo, hi)))
    # Many data and a narrow matrix: the squares.
    cases += [(100000, 55.3 / 100000), (300000, 30.2 / 300000)]
    cases += [(40000, 9.7 / 40000), (40000, 30.4 / 40000)]
    rows = []
    for n, d in cases:
        nd = n * Fr(d)
        m = 2 * (math.floor(nd) + 1) - 1
        u = float(nd * Fr(d))
        by_vector = n * m * min(m, 40)
        by_squares = 2 * n.bit_length() * m**3
        if n * m * min(m, 60) <= 3.0e6:
            continue
        assert min(by_vector, by_squares) <= 1.0e8, (n, d)
        if u >= 4.0:
            with mp.workprec(600):
                s = 2 * smirnov(n, Fr(d), 600)
                c = 1 - s
                # The exact tail, to say how far twice the one-sided one is from it.
                exact = 1 - ks_cdf(n, d, terms=140)
                against("2 smirnov against the exact tail, n d^2 >= 4", exact, s, 1e-9, (n, d))
                c, s = 1 - exact, exact
        else:
            c, s = ks_pair(n, d, terms=140 if by_vector <= by_squares else None)
        # SciPy loses the far lower tail.
        far = float(c) < 1e-12
        against("ks_cdf, n > 140" + (", cdf < 1e-12" if far else "") + " (kstwo.cdf)", c, st.kstwo.cdf(d, n), 1.0 if far else 1e-3, (n, d))
        if float(s) < 0.999999:
            against("ks_sf, n > 140 (kstwo.sf)", s, st.kstwo.sf(d, n), 1e-3, (n, d))
        rows.append(([float(n), d], [c, s]))
    write(
        "hyp_ks_wide_f64.txt",
        "n d : P(D_n <= d), P(D_n > d), exact, where the library computes them in f64",
        rows,
    )


def gen_ks_asymptotic():
    """Pelz and Good's expansion where the library takes it, with the exact values beside it
    for a few n: n d : the expansion's cdf and 1 - cdf, then the exact cdf and tail (NaN where
    they were not computed)."""
    rng = random.Random(5704)
    rows = []
    for n in [12000, 20000, 100000, 1000000, 10**8]:
        for lo, hi in [(0.05, 0.3), (0.3, 1.0), (1.0, 2.0), (2.0, 2.64)]:
            for rep in range(3):
                d = region_d(rng, n, lo, hi)
                nd = n * Fr(d)
                m = 2 * (math.floor(nd) + 1) - 1
                if min(n * m * min(m, 40), 2 * n.bit_length() * m**3) <= 1.0e8:
                    continue
                with mp.workprec(400):
                    c = pelz_good(n, d)
                    refs = [c, 1 - c]
                    if n <= 20000 and rep == 0:
                        refs += list(ks_pair(n, d, terms=140))
                    else:
                        refs += [NAN, NAN]
                    against("ks_cdf, Pelz-Good (kstwo.cdf)", c, st.kstwo.cdf(d, n), 1e-9, (n, d))
                    rows.append(([float(n), d], refs))
    write(
        "hyp_ks_asymptotic_f64.txt",
        "n d : Pelz and Good's P(D_n <= d) and its complement, then the exact two (or NaN)",
        rows,
    )


def gen_smirnov():
    """The one-sided distribution: n d : P(D_n^+ >= d), exact; then the same for n beyond
    100 000 with the asymptotic expansion's value first."""
    rng = random.Random(5705)
    rows = []
    for n in [1, 2, 3, 5, 10, 30, 100, 300, 1000, 3000, 10000, 100000]:
        ds = [0.5 / n, 1.0 / n, 0.999, 0.5, 1.0 - 1.0 / n] if n > 1 else [0.25, 0.5, 0.999]
        reps = 16 if n <= 300 else (6 if n <= 10000 else 2)
        for _ in range(reps):
            ds.append(region_d(rng, n, 0.0001, 1.0))
            ds.append(region_d(rng, n, 1.0, 20.0))
            ds.append(region_d(rng, n, 20.0, 350.0))
        ds += [1e-300, 5e-324, 1e-17, 1e-9]
        for d in ds:
            if not 0.0 < d < 1.0:
                continue
            s = smirnov(n, Fr(d))
            if float(s) > 1e-290:
                against("ks_one_sided_sf (ksone.sf)", s, st.ksone.sf(d, n), 1e-9, (n, d))
            rows.append(([float(n), d], [s]))
    write("hyp_smirnov_f64.txt", "n d : P(D_n^+ >= d) of the one-sided statistic, exact", rows)
    rows = []
    for n, us in [(200000, [0.05, 0.7, 3.0, 9.0]), (1000000, [0.7, 3.0])]:
        for u in us:
            d = math.sqrt(u / n)
            rows.append(([float(n), d], [smirnov_asymptotic(n, d), smirnov(n, Fr(d))]))
    for n in [10**7, 10**9, 10**12]:
        for u in [0.05, 0.7, 3.0, 9.0, 100.0]:
            d = math.sqrt(u / n)
            rows.append(([float(n), d], [smirnov_asymptotic(n, d), NAN]))
    write(
        "hyp_smirnov_asymptotic_f64.txt",
        "n d : the asymptotic expansion of P(D_n^+ >= d), then the exact tail (or NaN)",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# The Kolmogorov-Smirnov tests.


def ks_statistics(u):
    """(D+, D-) of data in [0, 1] against the uniform distribution, as fractions."""
    xs = sorted(Fr(x) for x in u)
    n = len(xs)
    plus = max(Fr(i + 1, n) - x for i, x in enumerate(xs))
    minus = max(x - Fr(i, n) for i, x in enumerate(xs))
    return plus, minus


def gen_ks_one(single):
    rng = random.Random(5706 + single)
    rows = []
    sizes = [1, 2, 3, 5, 8, 12, 20, 33, 50, 80] * 4 + [150, 400]
    for n in sizes:
        kind = rng.randrange(4)
        if kind == 0:
            u = [rng.random() for _ in range(n)]
        elif kind == 1:
            u = [rng.random() ** 2 for _ in range(n)]
        elif kind == 2:
            u = [rng.betavariate(0.3, 3.0) for _ in range(n)]
        else:
            u = [0.5 + 0.5 * rng.random() ** 0.2 for _ in range(n)]
        u = cast(u, single)
        u = [min(max(x, 0.0), 1.0) for x in u]
        plus, minus = ks_statistics(u)
        for alt in (TWO_SIDED, LESS, GREATER):
            d = max(plus, minus) if alt == TWO_SIDED else (plus if alt == GREATER else minus)
            with mp.workprec(600 + int(3 * n * d * d)):
                p = ks_pair(n, d)[1] if alt == TWO_SIDED else smirnov(n, d, 600)
                theirs = st.kstest(u, "uniform", alternative=ALT[alt], method="exact")
                against("ks_test statistic (kstest)", mpq(d), theirs.statistic, 1e-12, (n, alt))
                if float(p) > 1e-12:
                    against("ks_test p-value (kstest, exact)", p, theirs.pvalue, 1e-5, (n, alt))
                rows.append(([alt] + u, [mpq(d), p]))
    name = "hyp_ks_one_f32.txt" if single else "hyp_ks_one_f64.txt"
    write(name, "alternative (0 two-sided, 1 less, 2 greater), data in [0, 1] : D, p-value", rows)


def paths_outside(n1, n2, h, both):
    """The share of the lattice paths from (0, 0) to (n1, n2) that reach |i a - j b| >= h (only
    i a - j b >= h unless `both`), a = n2/g, b = n1/g: a fraction."""
    g = math.gcd(n1, n2)
    a, b = n2 // g, n1 // g
    row = [0] * (n2 + 1)
    for i in range(n1 + 1):
        new = [0] * (n2 + 1)
        for j in range(n2 + 1):
            t = i * a - j * b
            if t >= h or (both and -t >= h):
                continue
            if i == 0 and j == 0:
                new[j] = 1
            else:
                new[j] = (row[j] if i > 0 else 0) + (new[j - 1] if j > 0 else 0)
        row = new
    return 1 - Fr(row[n2], math.comb(n1 + n2, n1))


def ks2_statistics(x, y):
    """The largest i a - j b and j b - i a over the pooled data, in units of 1/lcm."""
    n1, n2 = len(x), len(y)
    g = math.gcd(n1, n2)
    a, b = n2 // g, n1 // g
    above = below = 0
    for v in sorted(set(x) | set(y)):
        i = sum(1 for t in x if t <= v)
        j = sum(1 for t in y if t <= v)
        above = max(above, i * a - j * b)
        below = max(below, j * b - i * a)
    return above, below, a * n1


def two_sample_p(n1, n2, h, lcm, alt):
    """The asymptotic p-value the library takes beyond the exact one."""
    m, n = max(n1, n2), min(n1, n2)
    z = mpf(h) / lcm * mpmath.sqrt(mpf(m) * n / (m + n))
    if alt == TWO_SIDED:
        return kolmogorov(z)[1]
    return min(mpf(1), mpmath.exp(-2 * z * z - 2 * z * (m + 2 * n) / (3 * mpmath.sqrt(mpf(m) * n * (m + n)))))


def ramp(n1, n2, shift):
    """The two large samples the tests build: i for the first, shift + j n1/n2 (in floats)
    for the second."""
    x = [float(i) for i in range(n1)]
    y = [shift + j * n1 / n2 for j in range(n2)]
    return x, y


def gen_ks_two():
    rng = random.Random(5708)
    rows = []
    sizes = [(1, 1), (1, 4), (3, 3), (4, 6), (5, 5), (7, 8), (9, 12), (10, 10), (13, 20)]
    sizes += [(25, 25), (30, 18), (40, 45), (64, 48), (17, 90), (100, 100), (150, 120)]
    for n1, n2 in sizes:
        for rep in range(3):
            shift = [0.0, 0.5, 1.5][rep]
            x = [rng.gauss(0.0, 1.0) for _ in range(n1)]
            y = [rng.gauss(shift, 1.0 + 0.3 * rep) for _ in range(n2)]
            if rep == 1 and n1 > 3:
                # Ties, within and across the samples.
                x = [round(v * 2) / 2 for v in x]
                y = [round(v * 2) / 2 for v in y]
            above, below, lcm = ks2_statistics(x, y)
            for alt in (TWO_SIDED, LESS, GREATER):
                h = max(above, below) if alt == TWO_SIDED else (above if alt == GREATER else below)
                if h == 0:
                    p = mpf(1)
                elif alt == LESS:
                    p = mpq(paths_outside(n2, n1, h, False))
                else:
                    p = mpq(paths_outside(n1, n2, h, alt == TWO_SIDED))
                theirs = st.ks_2samp(x, y, alternative=ALT[alt], method="exact")
                against("ks_test_two_sample statistic (ks_2samp)", mpq(Fr(h, lcm)), theirs.statistic, 1e-13, (n1, n2))
                against("ks_test_two_sample p-value (ks_2samp, exact)", p, theirs.pvalue, 1e-6, (n1, n2, alt, h))
                rows.append(([alt, float(n1)] + x + y, [mpq(Fr(h, lcm)), p]))
    write(
        "hyp_ks_two_f64.txt",
        "alternative, n1, the n1 data of x, the data of y : D, the exact p-value",
        rows,
    )
    # Large samples, built by the tests: exact up to 25 000 000 cells, asymptotic beyond.
    rows = []
    for n1, n2, shift in [(700, 900, 40.0), (1000, 1000, 55.5), (1300, 1100, 20.25), (2000, 1700, 60.5),
                          (4000, 3000, 90.5),
                          (6000, 5000, 80.5), (9000, 3000, 30.5), (10007, 10000, 200.5), (30000, 20000, 1500.5)]:
        x, y = ramp(n1, n2, shift)
        g = math.gcd(n1, n2)
        a, b = n2 // g, n1 // g
        lcm = a * n1
        # i a - j b at the steps of the pooled sample.
        fx, fy = [Fr(v) for v in x], [Fr(v) for v in y]
        above = below = 0
        i = j = 0
        while i < n1 or j < n2:
            v = fx[i] if j == n2 or (i < n1 and fx[i] <= fy[j]) else fy[j]
            while i < n1 and fx[i] == v:
                i += 1
            while j < n2 and fy[j] == v:
                j += 1
            above = max(above, i * a - j * b)
            below = max(below, j * b - i * a)
        for alt in (TWO_SIDED, LESS, GREATER):
            h = max(above, below) if alt == TWO_SIDED else (above if alt == GREATER else below)
            exact = n1 * n2 <= 25_000_000
            if h == 0:
                p = mpf(1)
            elif exact and alt == LESS:
                p = mpq(paths_outside(n2, n1, h, False))
            elif exact:
                p = mpq(paths_outside(n1, n2, h, alt == TWO_SIDED))
            else:
                p = two_sample_p(n1, n2, h, lcm, alt)
            if n1 * n2 <= 4_000_000 or not exact:
                theirs = st.ks_2samp(x, y, alternative=ALT[alt], method="exact" if exact else "asymp")
                what = "exact, large" if exact else "asymptotic"
                against(f"ks_test_two_sample p-value (ks_2samp, {what})", p, theirs.pvalue, 0.3, (n1, n2, alt))
            rows.append(([alt, float(n1), float(n2), shift], [mpq(Fr(h, lcm)), p]))
    write(
        "hyp_ks_two_large_f64.txt",
        "alternative, n1, n2, shift (x = 0, 1, ..., y = shift + j n1/n2) : D, the p-value",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# The t tests.


def t_tail(t2_over_nu, nu, positive, alt):
    """The p-value of a t statistic from t^2/nu (mpmath), nu and its sign."""
    r = t2_over_nu
    # P(|T| > |t|) = I_(1/(1+r))(nu/2, 1/2).
    if r == 0:
        outside = mpf(1)
    else:
        outside = mpmath.betainc(mpf(nu) / 2, mpf(1) / 2, 0, 1 / (1 + r), regularized=True)
    if alt == TWO_SIDED:
        return outside
    if r == 0:
        return mpf(1) / 2
    far, near = outside / 2, 1 - outside / 2
    if alt == GREATER:
        return far if positive else near
    return near if positive else far


def moments(xs):
    n = len(xs)
    mean = sum(xs, Fr(0)) / n
    return n, mean, sum((x - mean) ** 2 for x in xs)


def t_reference(kind, alt, mu, x, y):
    """(t, p, df) of the exact data, or None where the library answers None."""
    fx, fy = [Fr(v) for v in x], [Fr(v) for v in y]
    if kind in (0, 3):
        d = fx if kind == 0 else [a - b for a, b in zip(fx, fy)]
        n, mean, ss = moments(d)
        num = mean - Fr(mu)
        df = n - 1
        t2 = num * num * n * (n - 1) / ss
        r = mpq(t2 / df)
        dfm = mpf(df)
    elif kind == 1:
        (n1, m1, s1), (n2, m2, s2) = moments(fx), moments(fy)
        num = m1 - m2
        df = n1 + n2 - 2
        t2 = num * num * df * n1 * n2 / ((n1 + n2) * (s1 + s2))
        r = mpq(t2 / df)
        dfm = mpf(df)
    else:
        (n1, m1, s1), (n2, m2, s2) = moments(fx), moments(fy)
        num = m1 - m2
        a, b = s1 / (n1 * (n1 - 1)), s2 / (n2 * (n2 - 1))
        t2 = num * num / (a + b)
        exact = (a + b) ** 2 / (a * a / (n1 - 1) + b * b / (n2 - 1))
        # The p-value is of the degrees of freedom the library returns: the nearest float.
        dfm = mpf(float(mpq(exact)))
        r = mpq(t2) / dfm
    t = mpmath.sqrt(mpq(t2)) * (1 if num >= 0 else -1)
    return t, t_tail(r, dfm, num > 0, alt), dfm


def gen_t(single):
    rng = random.Random(5710 + single)
    rows = []
    for case in range(170):
        kind = case % 4
        alt = float(case // 4 % 3)
        n1 = rng.choice([2, 3, 4, 6, 9, 15, 24, 40])
        n2 = n1 if kind == 3 else rng.choice([2, 3, 5, 8, 13, 30])
        style = rng.randrange(6)
        centre = [0.0, 10.0, 1e6, -3.0, 1e-3, 100.0][style]
        spread = [1.0, 2.0, 1e-3, 0.5, 1e-5, 1e-4][style]
        # A difference of the means from none to many standard errors: p-values down to 1e-300.
        gap = rng.choice([0.0, 0.3, 1.0, 3.0, 30.0, 3e3, 1e6]) * spread
        x = [rng.gauss(centre + gap, spread) for _ in range(n1)]
        y = [rng.gauss(centre, spread * rng.choice([1.0, 1.0, 4.0])) for _ in range(n2)]
        mu = centre
        if style == 5:
            # Data on a coarse grid: exact ties and a small variance.
            x = [round(v, 4) for v in x]
            y = [round(v, 4) for v in y]
        x, y, mu = cast(x, single), cast(y, single), cast([mu], single)[0]
        if kind == 0:
            y = []
        if kind == 3:
            mu = 0.0
        try:
            t, p, df = t_reference(kind, alt, mu, x, y)
        except ZeroDivisionError:
            continue
        if not single:
            a, b = np.array(x), np.array(y)
            theirs = (
                st.ttest_1samp(a, mu, alternative=ALT[alt]) if kind == 0
                else st.ttest_ind(a, b, alternative=ALT[alt]) if kind == 1
                else st.ttest_ind(a, b, equal_var=False, alternative=ALT[alt]) if kind == 2
                else st.ttest_rel(a, b, alternative=ALT[alt])
            )
            cond = 1e-9 if style in (2, 4, 5) else 1e-11
            against("t statistic (ttest_*)", t, theirs.statistic, cond * 1e4, (kind, case))
            if float(p) > 1e-290:
                against("t p-value (ttest_*)", p, theirs.pvalue, 1e-4, (kind, case))
            against("t degrees of freedom (ttest_*)", df, theirs.df, 1e-8, (kind, case))
        rows.append(([float(kind), alt, mu, float(n1)] + x + y, [t, p, df]))
    name = "hyp_t_f32.txt" if single else "hyp_t_f64.txt"
    write(
        name,
        "kind (0 one sample, 1 pooled, 2 Welch, 3 paired), alternative, mu, n1, x, y : t, p, df",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# The chi-squared tests.


def chi2_sf(x, df):
    if x == 0:
        return mpf(1)
    return mpmath.gammainc(mpf(df) / 2, mpq(x) / 2, mp.inf, regularized=True)


def gen_chi2(single):
    rng = random.Random(5712 + single)
    fit, table = [], []
    for case in range(90):
        k = rng.choice([2, 3, 4, 6, 10, 25])
        scale = rng.choice([5, 30, 200, 5000])
        ddof = rng.choice([0, 0, 1]) if k > 2 else 0
        if case % 3 == 0:
            # Counts that are not integers.
            obs = [rng.uniform(0.0, 2.0 * scale) for _ in range(k)]
        else:
            lean = rng.choice([0.0, 0.2, 2.0])
            obs = [float(max(0, round(rng.gauss(scale * (1 + lean * i / k), math.sqrt(scale))))) for i in range(k)]
        obs = cast(obs, single)
        if sum(obs) == 0:
            continue
        fo = [Fr(v) for v in obs]
        if case % 2 == 0:
            exp, fe = [], [sum(fo) / k] * k
        else:
            # Expected counts as floats with the sum of the observed ones, to the rounding.
            w = [rng.uniform(0.5, 1.5) for _ in range(k)]
            exp = cast([float(sum(fo)) * v / sum(w) for v in w], single)
            fe = [Fr(v) for v in exp]
            gap = abs(sum(fo) - sum(fe)) / min(sum(fo), sum(fe))
            if gap > Fr(2) ** -27:
                continue
        stat = sum((o - e) ** 2 / e for o, e in zip(fo, fe))
        df = k - 1 - ddof
        p = chi2_sf(stat, df)
        if not single:
            theirs = st.chisquare(obs, exp if exp else None, ddof=ddof, sum_check=False)
            against("chi-squared statistic (chisquare)", mpq(stat), theirs.statistic, 1e-11, case)
            if float(p) > 1e-290:
                against("chi-squared p-value (chisquare)", p, theirs.pvalue, 1e-9, case)
        fit.append(([float(len(exp) > 0), float(ddof), float(k)] + obs + exp, [mpq(stat), p, float(df)]))
    for case in range(70):
        r, c = rng.choice([(2, 2), (2, 2), (2, 3), (3, 3), (4, 2), (5, 6)])
        scale = rng.choice([4, 20, 300, 20000])
        yates = float(case % 2)
        tilt = rng.choice([0.0, 0.5, 3.0])
        cells = [
            float(max(1 if rng.random() < 0.9 else 0, round(rng.gauss(scale * (1 + tilt * (i == j)), math.sqrt(scale)))))
            for i in range(r)
            for j in range(c)
        ]
        if case % 5 == 0:
            cells = [v + rng.random() for v in cells]
        cells = cast(cells, single)
        f = [[Fr(cells[i * c + j]) for j in range(c)] for i in range(r)]
        rows_, cols_ = [sum(row) for row in f], [sum(f[i][j] for i in range(r)) for j in range(c)]
        total = sum(rows_)
        if min(rows_) == 0 or min(cols_) == 0:
            continue
        shift = Fr(1, 2) if yates and (r, c) == (2, 2) else Fr(0)
        stat = Fr(0)
        expected = []
        for i in range(r):
            for j in range(c):
                e = rows_[i] * cols_[j] / total
                expected.append(mpq(e))
                stat += max(abs(f[i][j] - e) - shift, 0) ** 2 / e
        df = (r - 1) * (c - 1)
        p = chi2_sf(stat, df)
        if not single:
            theirs = st.chi2_contingency(np.array(cells).reshape(r, c), correction=bool(yates))
            against("independence statistic (chi2_contingency)", mpq(stat), theirs.statistic, 1e-10, case)
            if float(p) > 1e-290:
                against("independence p-value (chi2_contingency)", p, theirs.pvalue, 1e-8, case)
        table.append(([yates, float(r), float(c)] + cells, [mpq(stat), p, float(df)] + expected))
    suffix = "_f32.txt" if single else "_f64.txt"
    write("hyp_chi2_fit" + suffix, "expected given (0, 1), ddof, k, observed, expected : statistic, p, df", fit)
    write("hyp_chi2_table" + suffix, "yates, rows, columns, the table by rows : statistic, p, df, expected", table)


# ---------------------------------------------------------------------------------------------
# The rank tests.


def normal_tail(z, alt):
    """The p-value of a normal deviate (mpmath)."""
    if alt == GREATER:
        return mpmath.erfc(z / mpmath.sqrt(2)) / 2
    if alt == LESS:
        return mpmath.erfc(-z / mpmath.sqrt(2)) / 2
    return min(mpf(1), mpmath.erfc(abs(z) / mpmath.sqrt(2)))


def correction(num, alt):
    if alt == GREATER:
        return Fr(1, 2)
    if alt == LESS:
        return Fr(-1, 2)
    return Fr(1, 2) if num > 0 else (Fr(-1, 2) if num < 0 else Fr(0))


def tie_sizes(values):
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return list(counts.values())


def gaussian_binomial(m, n):
    """The coefficients of [m + n choose m]_q: the number of orders with each value of U. By
    Kronecker's substitution, one exact division of integers."""
    slot = (m + n) + 64
    q = 1 << slot
    num = den = 1
    for i in range(1, m + 1):
        num *= q ** (n + i) - 1
        den *= q**i - 1
    g, rem = divmod(num, den)
    assert rem == 0
    mask = q - 1
    out = []
    for _ in range(m * n + 1):
        out.append(g & mask)
        g >>= slot
    assert g == 0 and sum(out) == math.comb(m + n, m)
    return out


def mwu_reference(x, y, continuity, alt):
    """(U, p, exact) as the library defines them."""
    n1, n2 = len(x), len(y)
    fx, fy = [Fr(v) for v in x], [Fr(v) for v in y]
    u = sum(Fr(1) if a > b else (Fr(1, 2) if a == b else Fr(0)) for a in fx for b in fy)
    ties = tie_sizes(fx + fy)
    tie_term = sum(t**3 - t for t in ties)
    total = math.comb(n1 + n2, n1)
    if tie_term == 0 and n1 * n2 < 2**18 and total < 2**126:
        counts = gaussian_binomial(min(n1, n2), max(n1, n2))
        top = n1 * n2
        ui = int(u)
        upper = lambda v: sum(counts[v:])
        tail = upper(ui) if alt == GREATER else (upper(top - ui) if alt == LESS else upper(max(ui, top - ui)))
        p = Fr(tail, total)
        if alt == TWO_SIDED:
            p = min(Fr(1), 2 * p)
        return mpq(u), mpq(p), 1.0
    nn = n1 + n2
    var = Fr(n1 * n2, 12) * (nn + 1 - Fr(tie_term, nn * (nn - 1)))
    if var == 0:
        return mpq(u), mpf(1), 0.0
    num = u - Fr(n1 * n2, 2)
    if continuity:
        num -= correction(num, alt)
    z = mpq(num) / mpmath.sqrt(mpq(var))
    return mpq(u), normal_tail(z, alt), 0.0


def gen_mwu():
    rng = random.Random(5714)
    rows = []
    sizes = [(1, 1), (1, 5), (2, 3), (4, 4), (5, 9), (8, 8), (8, 30), (12, 17), (20, 20), (33, 41), (64, 64), (65, 65), (8, 120)]
    sizes += [(70, 66), (3, 90), (90, 80)]
    for n1, n2 in sizes:
        for rep in range(4):
            shift = [0.0, 0.7, 2.0, 6.0][rep]
            x = [rng.gauss(shift, 1.0) for _ in range(n1)]
            y = [rng.gauss(0.0, 1.5) for _ in range(n2)]
            if rep == 1 or (rep == 3 and n1 >= 20):
                x = [round(v * 3) / 3 for v in x]
                y = [round(v * 3) / 3 for v in y]
            if rep == 2 and n1 == 4:
                x, y = [1.0] * n1, [1.0] * n2
            for alt in (TWO_SIDED, LESS, GREATER):
                continuity = float((rep + int(alt)) % 2)
                u, p, exact = mwu_reference(x, y, continuity, alt)
                theirs = st.mannwhitneyu(
                    x, y, use_continuity=bool(continuity), alternative=ALT[alt],
                    method="exact" if exact else "asymptotic",
                )
                against("mann_whitney_u statistic (mannwhitneyu)", u, theirs.statistic, 0.0, (n1, n2))
                if not (x == y and x[0] == 1.0):
                    what = "exact" if exact else "asymptotic"
                    if float(p) > 1e-290:
                        against(f"mann_whitney_u p-value (mannwhitneyu, {what})", p, theirs.pvalue, 1e-9, (n1, n2, alt, rep))
                rows.append(([alt, continuity, float(n1)] + x + y, [u, p, exact]))
    write(
        "hyp_mwu_f64.txt",
        "alternative, continuity, n1, x, y : U, the p-value, whether it is exact",
        rows,
    )


def wilcoxon_reference(d, pratt, continuity, alt):
    """(W+, W-, p, exact, count) as the library defines them; None for no difference."""
    f = [Fr(v) for v in d]
    items = [v for v in f if v != 0 or pratt]
    order = sorted(abs(v) for v in items)
    n = len(order)
    # Twice the mean rank of each absolute value.
    rank2 = {}
    i = 0
    tie_term = 0
    n_zero = 0
    while i < n:
        j = i
        while j < n and order[j] == order[i]:
            j += 1
        rank2[order[i]] = i + 1 + j
        if order[i] == 0:
            n_zero = j - i
        else:
            tie_term += (j - i) ** 3 - (j - i)
        i = j
    plus = sum(rank2[abs(v)] for v in items if v > 0)
    minus = sum(rank2[abs(v)] for v in items if v < 0)
    ranks = [rank2[abs(v)] for v in items if v != 0]
    count = len(ranks)
    if count == 0:
        return None
    if count <= 100 and (plus + minus) * count <= 50_000_000:
        ways = {0: 1}
        for r in ranks:
            new = dict(ways)
            for s, c in ways.items():
                new[s + r] = new.get(s + r, 0) + c
            ways = new
        upper = sum(c for s, c in ways.items() if s >= plus)
        lower = sum(c for s, c in ways.items() if s <= plus)
        tail = upper if alt == GREATER else (lower if alt == LESS else min(upper, lower))
        p = Fr(tail, 2**count)
        if alt == TWO_SIDED:
            p = min(Fr(1), 2 * p)
        return Fr(plus, 2), Fr(minus, 2), mpq(p), 1.0, count
    cube = lambda k: k * (k + 1) * (2 * k + 1)
    mean = Fr(n * (n + 1) - n_zero * (n_zero + 1), 4)
    var = Fr(2 * (cube(n) - cube(n_zero)) - tie_term, 48)
    num = Fr(plus, 2) - mean
    if continuity:
        num -= correction(num, alt)
    z = mpq(num) / mpmath.sqrt(mpq(var))
    return Fr(plus, 2), Fr(minus, 2), normal_tail(z, alt), 0.0, count


def gen_wilcoxon():
    rng = random.Random(5716)
    rows = []
    for n in [1, 2, 3, 5, 8, 12, 13, 20, 35, 60, 100, 101, 130, 250]:
        for rep in range(4):
            shift = [0.0, 0.4, 1.0, 3.0][rep]
            d = [rng.gauss(shift, 1.0) for _ in range(n)]
            if rep in (1, 3):
                # Ties and zeros.
                d = [round(v * 2) / 2 for v in d]
            if all(v == 0 for v in d):
                d[0] = 1.0
            for alt in (TWO_SIDED, LESS, GREATER):
                for pratt in (0.0, 1.0):
                    continuity = float((rep + int(alt) + int(pratt)) % 2)
                    ref = wilcoxon_reference(d, pratt, continuity, alt)
                    if ref is None:
                        continue
                    plus, minus, p, exact, count = ref
                    zeros = any(v == 0 for v in d)
                    if pratt and not zeros and n > 13:
                        # Nothing for Pratt's rule to do: the case above again.
                        continue
                    ties = len(set(abs(v) for v in d if v != 0)) < count
                    plain = not zeros and not ties
                    if plain and exact and n <= 50:
                        theirs = st.wilcoxon(d, alternative=ALT[alt], method="exact")
                        against("wilcoxon p-value (wilcoxon, exact)", p, theirs.pvalue, 1e-12, (n, rep, alt))
                        want = min(plus, minus) if alt == TWO_SIDED else plus
                        against("wilcoxon statistic (wilcoxon)", mpq(want), theirs.statistic, 0.0, (n, rep))
                    elif exact and count <= 13 and n <= 13:
                        # SciPy's 'auto' enumerates the signs here, as the library does.
                        theirs = st.wilcoxon(d, zero_method="pratt" if pratt else "wilcox", alternative=ALT[alt])
                        against("wilcoxon p-value (wilcoxon, ties or zeros, n <= 13)", p, theirs.pvalue, 1e-12, (n, rep, alt, pratt))
                    elif not exact:
                        theirs = st.wilcoxon(
                            d, zero_method="pratt" if pratt else "wilcox", correction=bool(continuity),
                            alternative=ALT[alt], method="asymptotic",
                        )
                        if float(p) > 1e-290:
                            against("wilcoxon p-value (wilcoxon, asymptotic)", p, theirs.pvalue, 1e-9, (n, rep, alt, pratt))
                    rows.append(([alt, pratt, continuity] + d, [mpq(plus), mpq(minus), p, exact, float(count)]))
    write(
        "hyp_wilcoxon_f64.txt",
        "alternative, zeros (0 discard, 1 Pratt), continuity, differences : W+, W-, p, exact, count",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# The Shapiro-Wilk test.

ROYSTON_LAST = [0.221157, -0.147981, -2.071190, 4.434685, -2.706056]
ROYSTON_LAST_BUT_ONE = [0.042981, -0.293762, -1.752461, 5.682633, -3.582633]


def poly(c0, c, x):
    p = mpf(0)
    for a in reversed(c):
        p = p * x + mpf(a)
    return p * x + c0


SCORES = {}


def normal_scores(n):
    """The scores of the upper half, from the floats (i - 3/8)/(n + 1/4) the library forms."""
    if n not in SCORES:
        half = n // 2
        SCORES[n] = [
            mpmath.sqrt(2) * mpmath.erfinv(2 * mpf((i - 0.375) / (n + 0.25)) - 1)
            for i in range(n - half + 1, n + 1)
        ]
    return SCORES[n]


def shapiro_reference(x):
    """(W, p, the condition number of p in ulps of W) by Royston's algorithm, at 400 bits, with
    the constants as floats."""
    n = len(x)
    y = sorted(Fr(v) for v in x)
    mean = sum(y) / n
    ss = mpq(sum((v - mean) ** 2 for v in y))
    half = n // 2
    if n == 3:
        a = [mpmath.sqrt(2) / 2]
    else:
        m = normal_scores(n)
        mtm = 2 * sum(v * v for v in m)
        u = 1 / mpmath.sqrt(mpf(n))
        an = poly(m[-1] / mpmath.sqrt(mtm), ROYSTON_LAST, u)
        an1 = poly(m[-2] / mpmath.sqrt(mtm), ROYSTON_LAST_BUT_ONE, u)
        if n <= 5:
            phi = (mtm - 2 * m[-1] ** 2) / (1 - 2 * an**2)
        else:
            phi = (mtm - 2 * m[-1] ** 2 - 2 * m[-2] ** 2) / (1 - 2 * an**2 - 2 * an1**2)
        a = [v / mpmath.sqrt(phi) for v in m]
        a[-1] = an
        if n > 5:
            a[-2] = an1
    sax = sum(a[k] * mpq(y[n - len(a) + k] - y[len(a) - 1 - k]) for k in range(len(a)))
    w = min(mpf(1), sax * sax / ss)
    if n == 3:
        w = max(w, mpf(3) / 4)
        p = 6 / mp.pi * (mpmath.asin(mpmath.sqrt(w)) - mpmath.asin(mpmath.sqrt(mpf(3) / 4)))
        slope = 3 / mp.pi / mpmath.sqrt(w * (1 - w)) if 0 < p else mpf(0)
        return w, p, (w * slope / p if p > 0 else mpf(0))
    rest = 1 - w
    if n <= 11:
        gamma = mpf(-2.273) + mpf(0.459) * n
        inner = gamma - mpmath.log(rest)
        g = -mpmath.log(inner)
        mu = poly(mpf(0.5440), [-0.39978, 0.025054, -0.0006714], mpf(n))
        sigma = mpmath.exp(poly(mpf(1.3822), [-0.77857, 0.062767, -0.0020322], mpf(n)))
        dg = 1 / inner
    else:
        ln = mpmath.log(mpf(n))
        g = mpmath.log(rest)
        mu = poly(mpf(-1.5861), [-0.31082, -0.083751, 0.0038915], ln)
        sigma = mpmath.exp(poly(mpf(-0.4803), [-0.082676, 0.0030302], ln))
        dg = mpf(1)
    z = (g - mu) / sigma
    p = mpmath.erfc(z / mpmath.sqrt(2)) / 2
    # d ln p / d ln W.
    cond = w / rest * dg / sigma * mpmath.npdf(z) / p
    return w, p, cond


def gen_shapiro(single):
    rng = random.Random(5718 + single)
    rows = []
    sizes = list(range(3, 13)) * 3 + [15, 20, 30, 50, 75, 100] * 2
    for case, n in enumerate(sizes):
        kind = case % 5
        if kind == 0:
            x = [rng.gauss(10.0, 2.0) for _ in range(n)]
        elif kind == 1:
            x = [rng.expovariate(1.0) for _ in range(n)]
        elif kind == 2:
            x = [rng.random() for _ in range(n)]
        elif kind == 3:
            x = [rng.gauss(0.0, 1.0) ** 3 for _ in range(n)]
        else:
            x = [float(round(rng.gauss(0.0, 3.0))) for _ in range(n)]
        x = cast(x, single)
        if len(set(x)) < 2:
            continue
        w, p, cond = shapiro_reference(x)
        if not single:
            theirs = st.shapiro(x)
            against("shapiro_wilk statistic (shapiro)", w, theirs.statistic, 1e-10, (n, case))
            if float(p) > 1e-12 and n > 3:
                against("shapiro_wilk p-value (shapiro)", p, theirs.pvalue, 1e-6, (n, case))
            if n == 3 and float(p) > 1e-6:
                against("shapiro_wilk p-value, n = 3 (shapiro)", p, theirs.pvalue, 1e-6, (n, case))
        rows.append((x, [w, p, cond]))
    name = "hyp_shapiro_f32.txt" if single else "hyp_shapiro_f64.txt"
    write(name, "the data : W, the p-value, d ln p / d ln W", rows)
    if single:
        return
    # Large samples, built by the tests from their generator.
    rows = []
    for n, seed, power in [(200, 11, 1), (500, 12, 1), (1000, 13, 3), (2000, 14, 1), (5000, 15, 1), (4999, 16, 2)]:
        x = [v * v * v if power == 3 else (v * v if power == 2 else v) for v in bell(n, seed)]
        w, p, cond = shapiro_reference(x)
        theirs = st.shapiro(x)
        against("shapiro_wilk statistic (shapiro)", w, theirs.statistic, 1e-10, (n, seed))
        if float(p) > 1e-200:
            against("shapiro_wilk p-value, large n (shapiro)", p, theirs.pvalue, 1e-5, (n, seed))
        rows.append(([float(n), float(seed), float(power)], [w, p, cond]))
    write(
        "hyp_shapiro_large_f64.txt",
        "n, seed, power (the data are the powers of the tests' bell-shaped sample) : W, p, d ln p / d ln W",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# Fisher's exact test.


def fisher_reference(a, b, c, d, alt):
    total, k1, n = a + b + c + d, a + b, a + c
    low, high = max(0, n + k1 - total), min(n, k1)
    weight = lambda k: math.comb(k1, k) * math.comb(total - k1, n - k)
    all_ = math.comb(total, n)
    if alt == LESS:
        tail = sum(weight(k) for k in range(low, a + 1))
    elif alt == GREATER:
        tail = sum(weight(k) for k in range(a, high + 1))
    else:
        level = Fr(weight(a)) * (1 + Fr(1, 10**14))
        tail = sum(weight(k) for k in range(low, high + 1) if weight(k) <= level)
    return Fr(tail, all_)


def gen_fisher():
    rng = random.Random(5720)
    tables = [(8, 2, 1, 5), (1, 1, 1, 1), (0, 5, 5, 0), (5, 0, 0, 5), (3, 0, 2, 0), (0, 0, 4, 7), (10, 10, 10, 10)]
    tables += [(1, 9, 11, 3), (2, 7, 8, 2), (12, 3, 4, 15), (100, 2, 3, 100), (7, 7, 7, 8), (20, 0, 1, 30)]
    for _ in range(60):
        scale = rng.choice([3, 10, 40, 150, 600])
        tilt = rng.choice([1.0, 1.0, 2.0, 6.0])
        a = rng.randrange(0, int(scale * tilt) + 1)
        tables.append((a, rng.randrange(0, scale + 1), rng.randrange(0, scale + 1), rng.randrange(0, int(scale * tilt) + 1)))
    tables += [(3000, 2000, 2100, 3100), (5000, 40, 30, 7000), (900, 1100, 1000, 1000)]
    rows = []
    for a, b, c, d in tables:
        for alt in (TWO_SIDED, LESS, GREATER):
            empty = a + b == 0 or c + d == 0 or a + c == 0 or b + d == 0
            p = Fr(1) if empty else fisher_reference(a, b, c, d, alt)
            if empty:
                odds = NAN
            elif b * c == 0:
                odds = math.inf
            else:
                odds = mpq(Fr(a * d, b * c))
            theirs = st.fisher_exact([[a, b], [c, d]], alternative=ALT[alt])
            if float(p) > 1e-290:
                against("fisher_exact p-value (fisher_exact)", mpq(p), theirs.pvalue, 1e-7, (a, b, c, d, alt))
            rows.append(([alt, float(a), float(b), float(c), float(d)], [odds, mpq(p)]))
    write("hyp_fisher_f64.txt", "alternative, a, b, c, d : the odds ratio a d/(b c), the p-value", rows)


# ---------------------------------------------------------------------------------------------

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    steps = [
        ("kolmogorov", gen_kolmogorov),
        ("smirnov", gen_smirnov),
        ("ks_exact", gen_ks_exact),
        ("ks_wide", gen_ks_wide),
        ("ks_asymptotic", gen_ks_asymptotic),
        ("ks_one", lambda: (gen_ks_one(False), gen_ks_one(True))),
        ("ks_two", gen_ks_two),
        ("t", lambda: (gen_t(False), gen_t(True))),
        ("chi2", lambda: (gen_chi2(False), gen_chi2(True))),
        ("mwu", gen_mwu),
        ("wilcoxon", gen_wilcoxon),
        ("shapiro", lambda: (gen_shapiro(False), gen_shapiro(True))),
        ("fisher", gen_fisher),
    ]
    for stem, run in steps:
        if wanted(stem):
            run()
    print("The largest relative differences of SciPy's floats from the references:")
    for what in sorted(SCIPY):
        err, where = SCIPY[what]
        print(f"  {what}: {err:.3g}" + (f" at {where}" if where else ""))
