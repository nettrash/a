"""The reference data of the descriptive statistics (`../describe.rs`).

Run from this directory: `python3 gen_e.py`. It needs mpmath, NumPy and SciPy.

The files are in the format of the special-function data (`../../special/data/gen_common.py`,
read by `../../special/common.rs`): a case a line, `a1 a2 … : hi1 lo1 hi2 lo2 …`, every value
the 16 hexadecimal digits of the bits of an f64, each reference the double-double `hi + lo`.
The arguments are exact floats (f32 values in an `_f32` file). What the arguments and the
references of a line are is said in the header of its file.

There are two kinds of reference:

* exact ones, for the statistics with an error bound: computed in rational arithmetic
  (`fractions`) from the exact values of the data, and with mpmath at 400 bits where a root, a
  logarithm or an exponential is needed. Each is also compared here with what NumPy or SciPy
  computes, to a tolerance, so that the definitions are known to be theirs;
* NumPy's and SciPy's own floats, for the statistics that are theirs to the bit (quantiles,
  the median, histograms, ranks): `lo` is 0. For an `_f32` file these are computed in f64 from
  the f32 values and rounded once, as the library computes them.
"""

import math
import os
import random
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../special/data"))

import mpmath
import numpy as np
import scipy.stats
import scipy.stats.mstats

from gen_common import to_f32, write

mp = mpmath.mp
mp.prec = 400
mpf = mpmath.mpf
NAN = math.nan

METHODS = [
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
]
RULES = ["sqrt", "sturges", "rice", "scott", "fd"]
TIES = ["average", "min", "max", "dense", "ordinal"]


def mpq(q):
    """The mpmath value of a fraction."""
    return mpf(q.numerator) / mpf(q.denominator)


def close(ours, theirs, tol, what):
    """Checks an exact reference against NumPy's or SciPy's float."""
    ours = float(ours)
    theirs = float(theirs)
    if math.isnan(ours) or math.isnan(theirs):
        assert math.isnan(ours) and math.isnan(theirs), (what, ours, theirs)
        return
    assert abs(ours - theirs) <= tol * max(abs(ours), abs(theirs), 1e-300), (what, ours, theirs)


def cast(xs, single):
    return [to_f32(x) for x in xs] if single else list(xs)


# ---------------------------------------------------------------------------------------------
# The samples.


def samples(rng, single):
    """`(kind, data)`: kind 0 is plain data, 1 has a mean far below its terms (the sum's bound
    is relative to the sum of the absolute values), 2 has results at the ends of the range."""
    out = []

    def add(kind, xs):
        xs = cast(xs, single)
        if all(math.isfinite(x) for x in xs):
            out.append((kind, xs))

    # A few data.
    for n in [1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7]:
        add(0, [rng.gauss(0, 1) for _ in range(n)])
        add(0, [rng.uniform(1, 10) for _ in range(n)])
    # Normal, uniform and skewed data.
    for n in [10, 32, 64, 120]:
        add(0, [rng.gauss(0, 1) for _ in range(n)])
        add(0, [rng.gauss(5, 2) for _ in range(n)])
        add(0, [rng.uniform(0, 1) for _ in range(n)])
        add(0, [math.exp(rng.gauss(0, 1.5)) for _ in range(n)])
        add(0, [rng.expovariate(1.0) ** 2 for _ in range(n)])
    # A large offset and a small spread.
    offsets = [(1e3, 1.0), (1e5, 1e-2), (1e6, 1.0)] if single else [
        (1e9, 1.0),
        (1e12, 1.0),
        (1e15, 100.0),
        (1e6, 1e-3),
        (-1e10, 5.0),
        (1e9, 1e-4),
    ]
    for offset, spread in offsets:
        for n in [5, 20, 60]:
            add(0, [offset + rng.gauss(0, spread) for _ in range(n)])
            add(0, [offset + rng.uniform(0, spread) for _ in range(n)])
    # Integers and few distinct values.
    for n in [8, 30, 80]:
        add(0, [float(rng.randrange(0, 6)) for _ in range(n)])
        add(0, [float(rng.randrange(-50, 50)) for _ in range(n)])
        add(0, [rng.choice([1.5, 2.5]) for _ in range(n)])
    add(0, [3.25] * 7)
    add(0, [0.0, 1.0, 0.0, 1.0])
    add(0, [1.0, 2.0, 3.0, 4.0, 5.0])
    # Positive data with a zero, and with a negative one (for the means of positive numbers).
    add(0, [0.0, 1.0, 2.0, 5.0])
    add(0, [1.0, 2.0, -3.0, 5.0])
    # A mean far below the terms.
    scales = [1e4, 1e6] if single else [1e8, 1e12, 1e16, 1e20, 1e30]
    for scale in scales:
        for n in [6, 40, 100]:
            xs = [rng.gauss(0, 1) * scale for _ in range(n // 2)]
            xs = xs + [-x for x in xs] + [rng.gauss(0, 1) for _ in range(3)]
            rng.shuffle(xs)
            add(1, xs)
    # The ends of the range.
    scales = [1e-30, 1e-38, 3e-42, 1e30, 3e37] if single else [
        1e-150,
        1e-200,
        1e-300,
        1e-310,
        3e-320,
        1e150,
        1e200,
        1e300,
        1.5e307,
    ]
    for scale in scales:
        for n in [3, 10, 40]:
            add(2, [rng.uniform(1, 9) * scale for _ in range(n)])
            add(2, [rng.gauss(0, 3) * scale for _ in range(n)])
    return out


def moments(xs):
    """The exact statistics of the floats `xs`, as mpmath values or NaN."""
    n = len(xs)
    f = [Fraction(x) for x in xs]
    total = sum(f)
    mean = total / n
    d = [v - mean for v in f]
    s2 = sum(v * v for v in d)
    s3 = sum(v * v * v for v in d)
    s4 = sum(v * v * v * v for v in d)
    var = mpq(s2 / (n - 1)) if n > 1 else NAN
    pvar = mpq(s2 / n)
    std = mpmath.sqrt(var) if n > 1 else NAN
    pstd = mpmath.sqrt(pvar)
    if s2 == 0:
        skew = sskew = kurt = skurt = NAN
    else:
        m2 = mpq(s2 / n)
        skew = mpq(s3 / n) / (m2 * mpmath.sqrt(m2))
        kurt = mpq(s4 / n) / (m2 * m2) - 3
        sskew = skew * mpmath.sqrt(mpf(n) * (n - 1)) / (n - 2) if n > 2 else NAN
        skurt = (
            mpf(n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * kurt + 6) if n > 3 else NAN
        )
    # The means of positive numbers: 0 with a zero, NaN with a negative datum.
    if any(x < 0 for x in xs):
        gmean = hmean = NAN
    elif any(x == 0 for x in xs):
        gmean = hmean = mpf(0)
    else:
        gmean = mpmath.exp(sum(mpmath.log(mpf(x)) for x in xs) / n)
        hmean = mpq(n / sum(1 / v for v in f))
    return [mpq(total), mpq(mean), var, pvar, std, pstd, skew, sskew, kurt, skurt, gmean, hmean]


def check_moments(kind, xs, r):
    """The definitions are NumPy's and SciPy's: compared on the tame samples."""
    if kind != 0 or len(xs) < 4:
        return
    a = np.array(xs)
    spread = float(np.ptp(a))
    if spread == 0 or abs(float(np.mean(a))) > 1e3 * spread:
        return
    tol = 1e-9
    close(r[1], np.mean(a), tol, "mean")
    close(r[2], np.var(a, ddof=1), tol, "var")
    close(r[3], np.var(a), tol, "pvar")
    close(r[4], np.std(a, ddof=1), tol, "std")
    close(r[5], np.std(a), tol, "pstd")
    for i, theirs in [
        (6, scipy.stats.skew(a)),
        (7, scipy.stats.skew(a, bias=False)),
        (8, scipy.stats.kurtosis(a)),
        (9, scipy.stats.kurtosis(a, bias=False)),
    ]:
        if abs(float(r[i])) > 1e-3:
            close(r[i], theirs, 1e-7, i)
    if all(x > 0 for x in xs):
        close(r[10], scipy.stats.gmean(a), tol, "gmean")
        close(r[11], scipy.stats.hmean(a), tol, "hmean")


def gen_moments(single):
    rng = random.Random(5701 + single)
    rows = []
    for kind, xs in samples(rng, single):
        r = moments(xs)
        check_moments(kind, xs, r)
        rows.append(([float(kind)] + xs, r))
    write(
        f"describe_moments_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: kind x1 … xn : sum mean variance population_variance std_dev population_std_dev
skewness sample_skewness kurtosis sample_kurtosis geometric_mean harmonic_mean
Exact (fractions, mpmath at 400 bits). NaN where the statistic is None or NaN.
kind 0: plain; 1: a mean far below the terms; 2: results at the ends of the range.
""",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# Order statistics: NumPy's and SciPy's floats.


def order_samples(rng, single):
    out = []
    for n in list(range(1, 13)) + [15, 16, 20, 21, 30, 37, 50, 81]:
        out.append(cast([rng.gauss(0, 10) for _ in range(n)], single))
    for n in [5, 9, 24, 60]:
        out.append([float(rng.randrange(0, 8)) for _ in range(n)])
        out.append(cast([1e6 + rng.uniform(0, 1) for _ in range(n)], single))
    return out


def probabilities(rng, n, single):
    ps = [0.0, 1.0, 0.5, 0.25, 0.75, 1 / 3, 0.9]
    k = rng.randrange(0, n + 1)
    ps += [k / n, min(1.0, (k + 0.5) / n), rng.random(), rng.random()]
    return cast(ps, single)


def gen_quantiles(single):
    rng = random.Random(5702 + single)
    rows = []
    for xs in order_samples(rng, single):
        ps = probabilities(rng, len(xs), single)
        a = np.array(xs, dtype=np.float64)
        r = []
        for method in METHODS:
            for p in ps:
                q = float(np.quantile(a, p, method=method))
                r.append(to_f32(q) if single else q)
        rows.append(([float(len(ps))] + ps + xs, r))
    write(
        f"describe_quantile_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: m p1 … pm x1 … xn : for each of the nine methods, in Hyndman and Fan's order, the
quantile of each p. NumPy's `quantile(x, p, method=…)` in f64 (rounded once for f32).
""",
        rows,
    )


def gen_order(single):
    rng = random.Random(5703 + single)
    rows = []
    dtype = np.float32 if single else np.float64
    for xs in order_samples(rng, single):
        a = np.array(xs, dtype=dtype)
        a64 = np.array(xs, dtype=np.float64)
        q = [float(np.quantile(a64, p)) for p in (0.25, 0.75)]
        pct = [float(np.percentile(a64, p)) for p in (10.0, 62.5)]
        if single:
            q = [to_f32(v) for v in q]
            pct = [to_f32(v) for v in pct]
            iqr = to_f32(q[1] - q[0])
        else:
            iqr = q[1] - q[0]
            assert iqr == float(np.subtract(*np.percentile(a64, [75, 25])))
            assert abs(iqr - float(scipy.stats.iqr(a64))) <= 1e-14 * float(np.max(np.abs(a64)))
        r = [
            float(np.median(a)),
            float(scipy.stats.median_abs_deviation(a)),
            iqr,
            pct[0],
            pct[1],
            float(np.min(a)),
            float(np.max(a)),
            float(np.ptp(a)),
        ]
        rows.append((xs, r))
    write(
        f"describe_order_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: x1 … xn : median mad iqr percentile(10) percentile(62.5) min max range
NumPy's `median`, `percentile`, `min`, `max` and `ptp`, the difference of its percentiles of 75
and 25, and SciPy's `median_abs_deviation`.
""",
        rows,
    )


def gen_trim(single):
    rng = random.Random(5704 + single)
    rows = []
    for n in [1, 2, 3, 4, 5, 8, 10, 11, 20, 33, 50, 100]:
        for p in [0.0, 0.1, 0.2, 0.25, 0.3, 0.45, 0.49]:
            p = to_f32(p) if single else p
            if rng.random() < 0.5:
                xs = cast([rng.gauss(0, 5) for _ in range(n)], single)
            else:
                xs = [float(rng.randrange(0, 5)) for _ in range(n)]
            f = sorted(Fraction(x) for x in xs)
            k = int(p * n)
            assert 2 * k < n
            trimmed = sum(f[k : n - k]) / (n - 2 * k)
            wins = (k * f[k] + sum(f[k : n - k]) + k * f[n - 1 - k]) / n
            a = np.array(xs)
            close(mpq(trimmed), scipy.stats.trim_mean(a, p), 1e-12, "trim_mean")
            close(
                mpq(wins),
                scipy.stats.mstats.winsorize(a, limits=(p, p)).mean(),
                1e-12,
                "winsorize",
            )
            mode = scipy.stats.mode(a)
            rows.append(([p] + xs, [mpq(trimmed), mpq(wins), float(mode.mode), float(mode.count)]))
    write(
        f"describe_trim_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: proportion x1 … xn : trimmed_mean winsorised_mean mode count
The two means are exact (fractions); the mode and its count are SciPy's `mode`.
""",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# Two samples.


def pairs(rng, single):
    out = []
    for n in [2, 3, 4, 5, 8, 13, 30, 70]:
        for rho in [0.0, 0.5, -0.9, 0.999]:
            x = [rng.gauss(0, 1) for _ in range(n)]
            y = [rho * a + math.sqrt(1 - rho * rho) * rng.gauss(0, 1) for a in x]
            out.append((x, y))
        # Ties.
        out.append(
            ([float(rng.randrange(0, 5)) for _ in range(n)], [float(rng.randrange(0, 4)) for _ in range(n)])
        )
        x = [float(rng.randrange(0, 6)) for _ in range(n)]
        out.append((x, [a + rng.randrange(0, 3) for a in x]))
        # Offsets.
        off = 1e4 if single else 1e9
        x = [off + rng.gauss(0, 1) for _ in range(n)]
        out.append((x, [-off + 0.5 * (a - off) + rng.gauss(0, 1) for a in x]))
        # One an increasing function of the other, and a decreasing one.
        x = [rng.uniform(0, 3) for _ in range(n)]
        out.append((x, [math.exp(a) for a in x]))
        out.append((x, [-(a**3) for a in x]))
        # No spread in one.
        out.append((x, [2.5] * n))
    return [(cast(x, single), cast(y, single)) for x, y in out]


def average_ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [Fraction(0)] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j < len(xs) and xs[order[j]] == xs[order[i]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = Fraction(i + 1 + j, 2)
        i = j
    return ranks


def exact_pearson(fx, fy):
    n = len(fx)
    mx, my = sum(fx) / n, sum(fy) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(fx, fy))
    sxx = sum((a - mx) ** 2 for a in fx)
    syy = sum((b - my) ** 2 for b in fy)
    r = mpq(sxy) / mpmath.sqrt(mpq(sxx) * mpq(syy)) if sxx and syy else NAN
    return sxy, r


def exact_kendall(x, y):
    n = len(x)
    con = dis = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (x[i] > x[j]) - (x[i] < x[j])
            b = (y[i] > y[j]) - (y[i] < y[j])
            if a == 0:
                tx += 1
            if b == 0:
                ty += 1
            if a * b > 0:
                con += 1
            elif a * b < 0:
                dis += 1
    n0 = n * (n - 1) // 2
    if n0 == tx or n0 == ty:
        return NAN
    return mpf(con - dis) / mpmath.sqrt(mpf(n0 - tx) * (n0 - ty))


def gen_pairs(single):
    rng = random.Random(5705 + single)
    rows = []
    for x, y in pairs(rng, single):
        n = len(x)
        fx, fy = [Fraction(v) for v in x], [Fraction(v) for v in y]
        sxy, r = exact_pearson(fx, fy)
        _, rho = exact_pearson(average_ranks(x), average_ranks(y))
        tau = exact_kendall(x, y)
        cov, pcov = mpq(sxy / (n - 1)), mpq(sxy / n)
        a, b = np.array(x), np.array(y)
        tame = abs(float(np.mean(a))) < 100 and float(np.ptp(b)) > 0
        if tame:
            close(cov, np.cov(a, b)[0, 1], 1e-9, "cov")
            if abs(float(r)) > 1e-3:
                close(r, np.corrcoef(a, b)[0, 1], 1e-9, "corrcoef")
        if float(np.ptp(b)) > 0 and float(np.ptp(a)) > 0:
            close(rho, scipy.stats.spearmanr(a, b).statistic, 1e-9, "spearmanr")
            close(tau, scipy.stats.kendalltau(a, b).statistic, 1e-9, "kendalltau")
        rows.append(([float(n)] + x + y, [cov, pcov, r, rho, tau]))
    write(
        f"describe_pairs_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: n x1 … xn y1 … yn : covariance population_covariance correlation spearman_rho
kendall_tau. Exact (fractions, mpmath at 400 bits); Kendall's by counting the pairs.
NaN where a sample has no spread.
""",
        rows,
    )


def gen_weighted(single):
    rng = random.Random(5706 + single)
    rows = []
    for n in [1, 2, 3, 5, 10, 40, 120]:
        for kind in range(5):
            off = [0.0, 0.0, 1e4 if single else 1e9, 0.0, 5.0][kind]
            x = cast([off + rng.gauss(0, 2) for _ in range(n)], single)
            if kind == 1:
                w = [float(rng.randrange(0, 5)) for _ in range(n)]
            elif kind == 3:
                w = [math.exp(rng.gauss(0, 4)) for _ in range(n)]
            else:
                w = [rng.uniform(0.1, 3) for _ in range(n)]
            w = cast(w, single)
            if sum(w) == 0:
                w[0] = 1.0
            fx, fw = [Fraction(v) for v in x], [Fraction(v) for v in w]
            v1 = sum(fw)
            v2 = sum(v * v for v in fw)
            mean = sum(a * b for a, b in zip(fx, fw)) / v1
            s = sum(b * (a - mean) ** 2 for a, b in zip(fx, fw))
            freq = mpq(s / (v1 - 1)) if v1 > 1 else NAN
            rel_den = v1 - v2 / v1
            rel = mpq(s / rel_den) if rel_den > 0 else NAN
            a, b = np.array(x), np.array(w)
            close(mpq(mean), np.average(a, weights=b), 1e-7, "average")
            if kind != 2 and n > 1 and rel_den > 0:
                close(mpq(s / v1), np.cov(a, aweights=b, ddof=0), 1e-7, "cov ddof=0")
                close(rel, np.cov(a, aweights=b), 1e-7, "cov aweights")
            if kind == 1 and v1 > 1:
                close(freq, np.cov(a, fweights=b.astype(int)), 1e-9, "cov fweights")
            rows.append(([float(n)] + x + w, [mpq(mean), mpq(s / v1), freq, rel]))
    write(
        f"describe_weighted_{'f32' if single else 'f64'}.txt",
        """
gen_e.py: n x1 … xn w1 … wn : weighted_mean weighted_variance and the weighted sample variance
with frequency and with reliability weights. Exact (fractions). NaN where the divisor is not
positive (None).
""",
        rows,
    )


def gen_ranks():
    rng = random.Random(5707)
    rows = []
    for n in [1, 2, 3, 5, 10, 25]:
        for xs in (
            [rng.gauss(0, 1) for _ in range(n)],
            [float(rng.randrange(0, 4)) for _ in range(n)],
            [float(rng.randrange(-3, 30)) for _ in range(n)],
        ):
            for m, method in enumerate(TIES):
                r = [float(v) for v in scipy.stats.rankdata(xs, method=method)]
                rows.append(([float(m)] + xs, r))
    write(
        "describe_ranks_f64.txt",
        """
gen_e.py: method x1 … xn : rank1 … rankn. SciPy's `rankdata(x, method=…)`, the methods in the
order average, min, max, dense, ordinal.
""",
        rows,
    )


# ---------------------------------------------------------------------------------------------
# Histograms: NumPy's.


def histogram_ref(counts, edges):
    return [float(len(counts))] + [float(e) for e in edges] + [float(c) for c in counts]


def gen_histograms():
    rng = random.Random(5708)
    rows = []
    data = []
    for n in [1, 2, 3, 7, 10, 31, 64]:
        data.append([rng.gauss(0, 1) for _ in range(n)])
        data.append([math.exp(rng.gauss(0, 1)) for _ in range(n)])
        data.append([float(rng.randrange(0, 10)) for _ in range(n)])
        data.append([1e6 + rng.uniform(0, 1e-3) for _ in range(n)])
    data.append([2.5] * 6)
    data.append([0.1 * k for k in range(11)])
    data.append([k / 7 for k in range(50)])
    for xs in data:
        a = np.array(xs)
        # A number of bins.
        for bins in [1, 3, 10]:
            counts, edges = np.histogram(a, bins=bins)
            rows.append(([0.0, float(bins)] + xs, histogram_ref(counts, edges)))
        # A rule: all five on a line.
        r = []
        for rule in RULES:
            counts, edges = np.histogram(a, bins=rule)
            r += histogram_ref(counts, edges)
        rows.append(([1.0, 0.0] + xs, r))
        # A range that leaves data outside.
        lo, hi = float(np.quantile(a, 0.2)), float(np.quantile(a, 0.9))
        counts, edges = np.histogram(a, bins=5, range=(lo, hi))
        rows.append(([3.0, 5.0, lo, hi] + xs, histogram_ref(counts, edges)))
        # Edges of its own, with a datum on an edge and a bin of no width.
        s = sorted(xs)
        own = sorted({s[0] - 1.0, s[len(s) // 3], s[len(s) // 2], s[-1]})
        own = own[:2] + [own[1]] + own[2:] if len(own) > 2 else own
        if len(own) >= 2:
            counts, edges = np.histogram(a, bins=own)
            rows.append(([2.0, float(len(own))] + own + xs, histogram_ref(counts, edges)))
    write(
        "describe_histogram_f64.txt",
        """
gen_e.py: NumPy's `histogram`. The references are, for each histogram of the line, the number
of bins, the edges and the counts.
0 bins x1 … xn : histogram(x, bins)
1 0 x1 … xn : histogram(x, rule) for the rules sqrt, sturges, rice, scott and fd
2 m e1 … em x1 … xn : histogram(x, edges)
3 bins low high x1 … xn : histogram(x, bins, range=(low, high))
""",
        rows,
    )


if __name__ == "__main__":
    for single in (False, True):
        gen_moments(single)
        gen_quantiles(single)
        gen_order(single)
        gen_trim(single)
        gen_pairs(single)
        gen_weighted(single)
    gen_ranks()
    gen_histograms()
