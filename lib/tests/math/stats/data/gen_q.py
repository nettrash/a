"""The quantiles of SciPy and of Boost.Math: `quantile_refs.txt`, for `tests/math/stats/quantile_refs.rs`.

Run from this directory: `python3 gen_q.py` (needs SciPy, a C++17 compiler and Boost's headers;
`CXX` and `BOOST_INCLUDE` name them, the defaults being `c++` and Homebrew's prefix, /usr/local
or /usr). The values in the repository are SciPy 1.18's and Boost 1.92's on aarch64.

A line is `name params… p : scipy_quantile scipy_isf boost_quantile boost_isf`, every float as
the 16 hex digits of its bits and `-` where a library has no such distribution. The parameters are
this library's (`Gamma::with_scale`, the failures of `Geometric` and `NegativeBinomial`,
`Hypergeometric::new(population, successes, draws)`), and a discrete quantile is the least `k`
with `cdf(k) ≥ p`, its complement the least `k` with `sf(k) ≤ q`.

These are not the references of the bounds: those are mpmath's, in the other files. The two
libraries are a second opinion, moderate parameters and probabilities from `10⁻¹²` to
`1 − 10⁻¹²`, and the test's tolerances are theirs.
"""

import math
import os
import random
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

import scipy.stats as st

HERE = os.path.dirname(os.path.abspath(__file__))


def bits(x):
    return struct.pack(">d", float(x)).hex()


# name, the parameter sets, SciPy's frozen distribution, whether Boost is asked too
CASES = [
    ("normal", [(0.0, 1.0), (1.5, 0.25), (-300.0, 12.0), (1e6, 3.0)], lambda m, s: st.norm(m, s), True),
    ("lognormal", [(0.0, 1.0), (1.0, 0.25), (-2.0, 2.0), (0.0, 0.0625)],
     lambda m, s: st.lognorm(s, scale=math.exp(m)), True),
    ("student_t", [(1.0,), (2.5,), (7.0,), (30.0,), (1000.0,)], lambda n: st.t(n), True),
    ("chi_squared", [(1.0,), (2.0,), (7.5,), (40.0,), (1000.0,)], lambda k: st.chi2(k), True),
    ("fisher_f", [(1.0, 1.0), (3.0, 7.0), (10.0, 2.5), (40.0, 60.0), (200.0, 5.0)],
     lambda a, b: st.f(a, b), True),
    ("gamma", [(0.5, 1.0), (1.0, 2.0), (3.5, 0.25), (20.0, 1.0), (500.0, 0.125)],
     lambda a, s: st.gamma(a, scale=s), True),
    ("beta", [(0.5, 0.5), (1.0, 3.0), (2.0, 2.0), (7.5, 1.25), (40.0, 90.0)],
     lambda a, b: st.beta(a, b), True),
    ("exponential", [(1.0,), (0.25,), (8.0,), (1024.0,)], lambda r: st.expon(scale=1.0 / r), True),
    ("weibull", [(1.0, 1.0), (0.5, 2.0), (2.0, 0.25), (5.0, 10.0)],
     lambda c, s: st.weibull_min(c, scale=s), True),
    ("cauchy", [(0.0, 1.0), (2.0, 0.5), (-10.0, 3.0)], lambda m, s: st.cauchy(m, s), True),
    ("logistic", [(0.0, 1.0), (2.0, 0.5), (-10.0, 3.0)], lambda m, s: st.logistic(m, s), True),
    ("laplace", [(0.0, 1.0), (2.0, 0.5), (-10.0, 3.0)], lambda m, s: st.laplace(m, s), True),
    ("pareto", [(1.0, 1.0), (2.0, 3.0), (0.5, 0.25), (10.0, 20.0)],
     lambda s, b: st.pareto(b, scale=s), True),
    ("uniform", [(0.0, 1.0), (-1.0, 3.0), (10.0, 10.5)], lambda a, b: st.uniform(a, b - a), True),
    ("binomial", [(10, 0.5), (40, 0.1), (1000, 0.3), (100000, 0.999), (10**9, 1e-6)],
     lambda n, p: st.binom(n, p), True),
    ("poisson", [(0.1,), (1.0,), (7.5,), (100.0,), (1e6,)], lambda m: st.poisson(m), True),
    ("negative_binomial", [(1.0, 0.5), (3.0, 0.25), (0.5, 0.9), (40.0, 0.5), (2.5, 0.001)],
     lambda r, p: st.nbinom(r, p), True),
    ("geometric", [(0.5,), (0.25,), (0.9,), (0.001,)], lambda p: st.geom(p, loc=-1), True),
    ("hypergeometric", [(50, 5, 10), (52, 13, 13), (1000, 300, 400), (100000, 70, 50000)],
     lambda m, k, n: st.hypergeom(m, k, n), True),
    # Boost's complement of the Bernoulli quantile is 1 for every `q ≤ 1 − p`, which is not the
    # least `k` with `sf(k) ≤ q`: SciPy only.
    ("bernoulli", [(0.5,), (0.125,), (0.9,)], lambda p: st.bernoulli(p), False),
    ("discrete_uniform", [(0, 9), (-5, 5), (1, 6), (-1000, 100000)],
     lambda a, b: st.randint(a, b + 1), False),
]


def probabilities(rng, count):
    ps = [0.5, 0.25, 0.75, 0.1, 0.9]
    while len(ps) < count:
        r = rng.random()
        if r < 0.5:
            ps.append(rng.random())
        elif r < 0.8:
            ps.append(math.exp(rng.uniform(math.log(1e-12), math.log(0.5))))
        else:
            ps.append(1.0 - math.exp(rng.uniform(math.log(1e-12), math.log(0.5))))
    return ps


def boost_binary(tmp):
    exe = os.path.join(tmp, "gen_q_boost")
    cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2"]
    inc = os.environ.get("BOOST_INCLUDE")
    for d in [inc] if inc else ["/opt/homebrew/include", "/usr/local/include"]:
        if os.path.isdir(d):
            cmd.append("-I" + d)
    subprocess.run(cmd + [os.path.join(HERE, "gen_q_boost.cpp"), "-o", exe], check=True)
    return exe


def main():
    rng = random.Random(57_047)
    rows, asked, has_boost = [], [], []
    for name, sets, scipy, boost in CASES:
        for params in sets:
            d = scipy(*params)
            for p in probabilities(rng, 16):
                head = f"{name} {' '.join(bits(v) for v in params)} {bits(p)}"
                rows.append((head, bits(d.ppf(p)), bits(d.isf(p))))
                has_boost.append(boost)
                if boost:
                    asked.append(head)
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([boost_binary(tmp)], input="\n".join(asked) + "\n", text=True,
                             capture_output=True, check=True).stdout.split("\n")
    answers = iter(out)
    with open(os.path.join(HERE, "quantile_refs.txt"), "w") as f:
        f.write("# Quantiles of SciPy and Boost.Math (gen_q.py): name params… p : "
                "scipy_quantile scipy_isf boost_quantile boost_isf\n")
        for (head, q, i), b in zip(rows, has_boost):
            f.write(f"{head} : {q} {i} {next(answers) if b else '- -'}\n")
    print(len(rows), "lines")


main()
