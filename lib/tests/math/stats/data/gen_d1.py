"""The samplers of the continuous distributions: their tables and their known answers.

Run from this directory:

* `python3 gen_d1.py --kernel` prints the tables of `src/math/stats/sampler_c.rs` as Rust (the
  ziggurats of the normal and the exponential distributions, 256 layers each, from mpmath at 320
  bits);
* `python3 gen_d1.py --check` compares the tables' constants with the published ones and measures
  the errors of the samplers' `exp` and `ln` against mpmath;
* `python3 gen_d1.py` writes `sampling_continuous_kat.txt`, the known answers of
  `tests/math/stats/sampling_continuous.rs`.

The known answers are not made by the library. This file has a second implementation of every
sampler, in Python's floats: the same operations in the same order. An IEEE 754 double's `+`,
`−`, `×`, `÷` and square root are correctly rounded here as they are in Rust, nothing else is
used, and no product and sum are fused. The library has to give the same bits.

A line of the output is

    kat    <distribution> <parameters> <generator> <n> : <f64 bits>… | <f32 bits>… | <words>
    digest <distribution> <parameters> <generator> <n> : <f64 digest> <f32 digest> <words>

(`kat64` and `digest64` for parameters that only an `f64` distribution has, with `-` for the
`f32` part)

with the parameters as decimal floats that are `f32` values (the `f32` distribution has the same
ones), the generator `xoshiro:<seed>` or `words:<hex>,…+<seed>` (the given words, then
xoshiro256** of the seed), the draws as the hexadecimal bits of the floats, and `words` the
number of 64-bit words the `n` draws took. A digest folds the bits of the draws in order:
`h = (h XOR bits) · 0x100000001b3 mod 2^64` from `h = 0xcbf29ce484222325`.
"""

import math
import struct
import sys
from collections import Counter

sys.dont_write_bytecode = True

INF = math.inf
MASK = (1 << 64) - 1
LAYERS = 256

# ---------------------------------------------------------------------------------------------
# The tables (mpmath).
# ---------------------------------------------------------------------------------------------


def ziggurat(kind):
    """`(r, v, X, F)` of a ziggurat of 256 layers of equal area `v` under `f`, the density
    without its constant: `X[0] = v/f(r)`, `X[1] = r`, …, `X[256] = 0` and `F[i] = f(X[i])`.

    Layer 0 is the base, the rectangle `[0, r] × [0, f(r)]` and the tail beyond `r`; layer
    `i ≥ 1` is the rectangle `[0, X[i]] × [F[i], F[i + 1]]`.
    """
    import mpmath

    mp = mpmath.mp
    mp.prec = 320
    mpf = mpmath.mpf
    if kind == "normal":
        f = lambda x: mpmath.exp(-x * x / 2)
        inverse = lambda y: mpmath.sqrt(-2 * mpmath.log(y))
        tail = lambda r: mpmath.sqrt(mpmath.pi / 2) * mpmath.erfc(r / mpmath.sqrt(2))
        guess = mpf("3.65")
    else:
        f = lambda x: mpmath.exp(-x)
        inverse = lambda y: -mpmath.log(y)
        tail = lambda r: mpmath.exp(-r)
        guess = mpf("7.7")

    def build(r):
        v = r * f(r) + tail(r)
        xs = [v / f(r), r]
        fs = [f(r), f(r)]
        for i in range(1, LAYERS):
            top = fs[i] + v / xs[i]
            fs.append(top)
            if i + 1 < LAYERS:
                if top >= 1:
                    # The layers reach the mode too soon: `r` is too small.
                    return None
                xs.append(inverse(top))
        xs.append(mpf(0))
        return v, xs, fs

    # The top of the last layer is the mode, f = 1: by bisection, the excess falling with r.
    lo, hi = guess - mpf("0.1"), guess + mpf("0.1")
    while hi - lo > mpf(2) ** -300:
        r = (lo + hi) / 2
        built = build(r)
        if built is None or built[2][LAYERS] > 1:
            lo = r
        else:
            hi = r
    r = (lo + hi) / 2
    v, xs, fs = build(r)
    assert abs(fs[LAYERS] - 1) < mpf(2) ** -280
    xs[LAYERS], fs[LAYERS] = mpf(0), mpf(1)
    fs[0] = f(xs[0])
    assert all(xs[i] > xs[i + 1] for i in range(LAYERS))
    return float(r), float(v), [float(x) for x in xs], [float(y) for y in fs]


def ln2_parts():
    """`ln 2` as a high part of 32 bits and the rest."""
    import mpmath

    mpmath.mp.prec = 320
    ln2 = mpmath.log(2)
    hi = mpmath.floor(ln2 * 2**32) / 2**32
    return float(hi), float(ln2 - hi), float(1 / ln2)


_TABLES = {}


def tables():
    if not _TABLES:
        _TABLES["normal"] = ziggurat("normal")
        _TABLES["exponential"] = ziggurat("exponential")
        _TABLES["ln2"] = ln2_parts()
    return _TABLES


def rust_float(x):
    """A float as a Rust literal with its digits in groups of three."""
    s = repr(x)
    mantissa, _, exponent = s.partition("e")
    whole, _, frac = mantissa.partition(".")
    frac = frac or "0"
    frac = "_".join(frac[i : i + 3] for i in range(0, len(frac), 3))
    out = f"{whole}.{frac}"
    if exponent:
        out += f"e{int(exponent)}"
    assert float(out.replace("_", "")) == x
    return out


def print_kernel():
    t = tables()
    print("// The tables below are made by `tests/math/stats/data/gen_d1.py --kernel`.")
    hi, lo, inv = t["ln2"]
    print(f"\n/// The 32 high bits of `ln 2`.\nconst LN2_HI: f64 = {rust_float(hi)};")
    print(f"\n/// `ln 2 − LN2_HI`.\nconst LN2_LO: f64 = {rust_float(lo)};")
    # `1/ln 2` is `core::f64::consts::LOG2_E`.
    assert inv == 1.4426950408889634
    for kind, tag, density in (
        ("normal", "NORMAL", "e^(−x²/2)"),
        ("exponential", "EXPONENTIAL", "e^(−x)"),
    ):
        r, v, xs, fs = t[kind]
        print(f"\n/// Where the tail of the {kind} ziggurat begins.")
        print(f"const {tag}_R: f64 = {rust_float(r)};")
        print(f"\n/// The right ends of the layers of the {kind} ziggurat (area {v!r} each):")
        print("/// `v/f(r)`, `r`, …, 0.")
        print("#[rustfmt::skip]")
        print(f"static {tag}_X: [f64; 257] = [")
        for x in xs:
            print(f"    {rust_float(x)},")
        print("];")
        print(f"\n/// `{density}` at the ends above.")
        print("#[rustfmt::skip]")
        print(f"static {tag}_F: [f64; 257] = [")
        for y in fs:
            print(f"    {rust_float(y)},")
        print("];")


# ---------------------------------------------------------------------------------------------
# The generators.
# ---------------------------------------------------------------------------------------------


class Xoshiro:
    """xoshiro256**, seeded through SplitMix64 as `a::math::random::Xoshiro256::new`."""

    def __init__(self, seed):
        state = seed & MASK
        s = []
        for _ in range(4):
            state = (state + 0x9E3779B97F4A7C15) & MASK
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
            s.append(z ^ (z >> 31))
        self.s = s
        self.words = 0

    def next(self):
        self.words += 1
        s = self.s
        x = (s[1] * 5) & MASK
        x = ((x << 7) | (x >> 57)) & MASK
        result = (x * 9) & MASK
        t = (s[1] << 17) & MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = ((s[3] << 45) | (s[3] >> 19)) & MASK
        return result


class Words:
    """The given words, then xoshiro256** of the seed."""

    def __init__(self, given, seed):
        self.given = list(given)
        self.rest = Xoshiro(seed)
        self.words = 0

    def next(self):
        self.words += 1
        if self.given:
            return self.given.pop(0)
        return self.rest.next()


def unit(w):
    """`Rng::f64` of the word: in `[0, 1)`, a multiple of `2⁻⁵³`."""
    return (w >> 11) * 2.0**-53


def open_unit(w):
    """`Rng::open_f64` of the word: in `(0, 1)`, an odd multiple of `2⁻⁵³`."""
    return ((w >> 12) + 0.5) * 2.0**-52


# ---------------------------------------------------------------------------------------------
# The kernels, as in `sampler_c.rs`.
# ---------------------------------------------------------------------------------------------

HITS = Counter()


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def scalb(x, e):
    e = max(-2200, min(2200, e))
    while e > 1000:
        x *= 2.0**1000
        e -= 1000
    while e < -1000:
        x *= 2.0**-1000
        e += 1000
    return x * 2.0**e


def split(x):
    """`(m, e)` with `x = m · 2^e` and `1 ≤ m < 2`, for a finite `x > 0`."""
    k = 0
    if x < 2.2250738585072014e-308:
        x *= 2.0**54
        k = -54
    b = bits(x)
    e = ((b >> 52) & 0x7FF) - 1023
    return from_bits((b & 0x000FFFFFFFFFFFFF) | (1023 << 52)), e + k


EXP_C = [1.0 / math.factorial(n) for n in range(2, 14)]
LN_C = [2.0 / (2 * n + 1) for n in range(1, 12)]


def exp(x):
    if x != x:
        return x
    if x > 709.782712893384:
        return INF
    if x < -745.2:
        return 0.0
    hi, lo, inv = tables()["ln2"]
    k = math.floor(x * inv + 0.5)
    r = (x - k * hi) - k * lo
    q = EXP_C[-1]
    for c in reversed(EXP_C[:-1]):
        q = c + r * q
    y = 1.0 + (r + r * r * q)
    return scalb(y, k)


def ln(x):
    if x != x or x < 0.0:
        return math.nan
    if x == 0.0:
        return -INF
    if x == INF:
        return INF
    hi, lo, _ = tables()["ln2"]
    m, e = split(x)
    if m > 1.4142135623730951:
        m *= 0.5
        e += 1
    f = m - 1.0
    s = f / (2.0 + f)
    z = s * s
    p = LN_C[-1]
    for c in reversed(LN_C[:-1]):
        p = c + z * p
    p = z * p
    h = 0.5 * f * f
    k = float(e)
    return k * hi - ((h - (s * (h + p) + k * lo)) - f)


def exponential_from(rng, w):
    _, _, xs, fs = tables()["exponential"]
    r = tables()["exponential"][0]
    shift = 0.0
    while True:
        i = w & 0xFF
        x = open_unit(w) * xs[i]
        if x < xs[i + 1]:
            HITS["exponential: inside a layer"] += 1
            return shift + x
        if i == 0:
            HITS["exponential: the tail"] += 1
            shift += r
        else:
            y = fs[i + 1] + (fs[i] - fs[i + 1]) * unit(rng.next())
            if y < exp(-x):
                HITS["exponential: a wedge, kept"] += 1
                return shift + x
            HITS["exponential: a wedge, dropped"] += 1
        w = rng.next()


def exponential(rng):
    return exponential_from(rng, rng.next())


def normal(rng):
    r, _, xs, fs = tables()["normal"]
    while True:
        w = rng.next()
        i = w & 0xFF
        negative = (w >> 8) & 1 == 1
        x = open_unit(w) * xs[i]
        if x < xs[i + 1]:
            HITS["normal: inside a layer"] += 1
            return -x if negative else x
        if i == 0:
            while True:
                a = exponential(rng) / r
                b = exponential(rng)
                if b + b > a * a:
                    break
                HITS["normal: the tail, dropped"] += 1
            HITS["normal: the tail, kept"] += 1
            x = r + a
            return -x if negative else x
        y = fs[i + 1] + (fs[i] - fs[i + 1]) * unit(rng.next())
        if y < exp(-0.5 * x * x):
            HITS["normal: a wedge, kept"] += 1
            return -x if negative else x
        HITS["normal: a wedge, dropped"] += 1


THIRD = 1.0 / 3.0
SERIES = [1.0 / n for n in range(4, 13)]


def gamma_large(rng, a):
    """A standard gamma variate of shape `a ≥ 1` (Marsaglia and Tsang)."""
    d = a - THIRD
    c = THIRD / math.sqrt(d)
    while True:
        x = normal(rng)
        t = c * x
        v = 1.0 + t
        if v <= 0.0:
            HITS["gamma: v ≤ 0"] += 1
            continue
        v = v * v * v
        u = open_unit(rng.next())
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2:
            HITS["gamma: the squeeze"] += 1
            return d * v
        if abs(t) <= 0.03125:
            # 3d(−t⁴/4 + t⁵/5 − …): the bound's terms in t² and t³ cancel.
            q = SERIES[-1]
            for s in reversed(SERIES[:-1]):
                q = s - t * q
            t2 = t * t
            bound = -3.0 * d * t2 * t2 * q
            HITS["gamma: the logarithm, by series"] += 1
        else:
            bound = 0.5 * x2 + d * (1.0 - v + ln(v))
            HITS["gamma: the logarithm"] += 1
        if ln(u) < bound:
            return d * v
        HITS["gamma: dropped"] += 1


def gamma_parts(rng, a):
    """`(l, t)` with `l − t` the logarithm of a standard gamma variate of shape `a`."""
    if a >= 1.0:
        return ln(gamma_large(rng, a)), 0.0, 0.0
    g = gamma_large(rng, a + 1.0)
    e = exponential(rng)
    return ln(g), e / a, e


def scale_exp(g, m, k, inverse, ln_scale, t):
    """`g · s · e^t` for the scale `s = m · 2^k` (`1/s` with `inverse`)."""
    if abs(t) <= 700.0:
        HITS["scaled exponential: the product"] += 1
        if inverse:
            return scalb(g / m * exp(t), -k)
        return scalb(g * m * exp(t), k)
    HITS["scaled exponential: the logarithms"] += 1
    return exp((ln(g) + ln_scale) + t)


def scale_of(param, inverse):
    m, k = split(param)
    l = ln(param)
    return m, k, inverse, (-l if inverse else l)


def gamma_draw(rng, a):
    if a >= 1.0:
        return gamma_large(rng, a)
    g = gamma_large(rng, a + 1.0)
    e = exponential(rng)
    HITS["gamma: shape below 1"] += 1
    return scale_exp(g, 1.0, 0, False, 0.0, -(e / a))


def gamma_scaled(rng, a, param, inverse):
    if a >= 1.0:
        g = gamma_large(rng, a)
        return g / param if inverse else g * param
    g = gamma_large(rng, a + 1.0)
    e = exponential(rng)
    HITS["gamma: shape below 1"] += 1
    return scale_exp(g, *scale_of(param, inverse), -(e / a))


def ln_gamma_ratio(rng, a, b):
    la, ta, ea = gamma_parts(rng, a)
    lb, tb, eb = gamma_parts(rng, b)
    if ta == INF and tb == INF:
        HITS["gamma ratio: both exponents infinite"] += 1
        p = 2.0**600
        return (la - lb) + (eb / (b * p) - ea / (a * p)) * p
    return (la - ta) - (lb - tb)


LEAST = 5e-324

# ---------------------------------------------------------------------------------------------
# The distributions.
# ---------------------------------------------------------------------------------------------


def d_normal(rng, mu, sigma):
    return mu + sigma * normal(rng)


def d_exponential(rng, rate):
    return exponential(rng) / rate


def d_gamma(rng, shape, rate):
    return gamma_scaled(rng, shape, rate, True)


def d_gamma_scale(rng, shape, scale):
    return gamma_scaled(rng, shape, scale, False)


def d_chi_squared(rng, k):
    return gamma_scaled(rng, max(0.5 * k, LEAST), 2.0, False)


def d_beta(rng, a, b):
    if a >= 1.0 and b >= 1.0:
        x = 0.5 * gamma_large(rng, a)
        y = 0.5 * gamma_large(rng, b)
        if x >= y:
            return 1.0 - y / (x + y)
        return x / (x + y)
    d = ln_gamma_ratio(rng, a, b)
    if d <= 0.0:
        HITS["beta: logarithms, lower half"] += 1
        w = exp(d)
        return w / (1.0 + w)
    HITS["beta: logarithms, upper half"] += 1
    w = exp(-d)
    return 1.0 - w / (1.0 + w)


def d_student_t(rng, nu):
    h = max(0.5 * nu, LEAST)
    z = normal(rng)
    if h >= 1.0:
        return z / math.sqrt(gamma_large(rng, h) / h)
    l, t, _ = gamma_parts(rng, h)
    HITS["t: logarithms"] += 1
    return z * exp(0.5 * ((ln(h) - l) + t))


def d_fisher_f(rng, d1, d2):
    h1 = max(0.5 * d1, LEAST)
    h2 = max(0.5 * d2, LEAST)
    if h1 >= 1.0 and h2 >= 1.0:
        x = gamma_large(rng, h1)
        y = gamma_large(rng, h2)
        return (x / h1) / (y / h2)
    HITS["F: logarithms"] += 1
    d = ln_gamma_ratio(rng, h1, h2)
    return exp((d - ln(h1)) + ln(h2))


def d_lognormal(rng, mu, sigma):
    return exp(mu + sigma * normal(rng))


def d_cauchy(rng, location, scale):
    a = normal(rng)
    b = normal(rng)
    return location + scale * (a / b)


def d_logistic(rng, location, scale):
    u = open_unit(rng.next())
    return location + scale * ln(u / (1.0 - u))


def d_laplace(rng, location, scale):
    w = rng.next()
    e = exponential_from(rng, w)
    if (w >> 8) & 1 == 1:
        e = -e
    return location + scale * e


def d_pareto(rng, scale, shape):
    t = exponential(rng) / shape
    return max(scale_exp(1.0, *scale_of(scale, False), t), scale)


def d_weibull(rng, shape, scale):
    t = ln(exponential(rng)) / shape
    return scale_exp(1.0, *scale_of(scale, False), t)


DISTRIBUTIONS = {
    "normal": d_normal,
    "exponential": d_exponential,
    "gamma": d_gamma,
    "gamma_scale": d_gamma_scale,
    "chi_squared": d_chi_squared,
    "beta": d_beta,
    "student_t": d_student_t,
    "fisher_f": d_fisher_f,
    "lognormal": d_lognormal,
    "cauchy": d_cauchy,
    "logistic": d_logistic,
    "laplace": d_laplace,
    "pareto": d_pareto,
    "weibull": d_weibull,
}

# ---------------------------------------------------------------------------------------------
# The known answers.
# ---------------------------------------------------------------------------------------------


def to_f32(x):
    """The nearest `f32`, an infinity beyond its range."""
    if x != x:
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(INF, x)


def bits32(x):
    return struct.unpack("<I", struct.pack("<f", to_f32(x)))[0]


def is_f32(x):
    return to_f32(x) == x


def fold(h, b):
    return ((h ^ b) * 0x100000001B3) & MASK


def top(i, unit_bits, extra=0):
    """A word of layer `i` whose 52 high bits are `unit_bits`, with `extra` in bits 8 to 11."""
    return (unit_bits << 12) | (extra << 8) | i


ONES = (1 << 52) - 1

# The words that force a branch: the tail of a ziggurat is layer 0 with a large uniform, layer
# 255 always asks its wedge, and a wedge is dropped by a second word of zero (the top of the
# layer) and kept by one of ones (its bottom).
FORCED = [
    ("normal", (0.0, 1.0), [top(0, ONES)]),
    ("normal", (0.0, 1.0), [top(0, ONES, 1)]),
    ("normal", (0.0, 1.0), [top(255, ONES), 0]),
    ("normal", (0.0, 1.0), [top(255, ONES >> 1, 1), MASK]),
    ("normal", (0.0, 1.0), [top(0, ONES), top(0, ONES), top(0, ONES)]),
    ("normal", (1.5, 0.25), [top(17, ONES), 0, top(0, ONES)]),
    ("exponential", (1.0,), [top(0, ONES)]),
    ("exponential", (1.0,), [top(0, ONES), top(0, ONES), top(0, ONES), top(255, ONES), MASK]),
    ("exponential", (1.0,), [top(255, ONES), 0]),
    ("exponential", (0.5,), [top(255, ONES >> 2), MASK]),
    ("exponential", (4.0,), [top(1, ONES), 0, top(0, ONES)]),
    # Shape 1: v ≤ 0 for a normal draw below −√6 (the sign is bit 8), then a draw that fails the
    # squeeze and is dropped (a uniform beside 1), then one kept by its logarithm.
    ("gamma", (1.0, 1.0), [top(1, int(0.82 * 2**52), 1)]),
    ("gamma", (1.0, 1.0), [top(1, int(0.8 * 2**52)), MASK, top(1, int(0.8 * 2**52)), 1 << 50]),
    ("gamma", (2.5, 1.0), [top(1, int(0.7 * 2**52), 1), MASK]),
    ("gamma", (0.25, 2.0), [top(1, int(0.8 * 2**52)), 1 << 50, top(0, ONES)]),
    ("laplace", (0.0, 1.0), [top(0, ONES, 1)]),
    ("laplace", (0.0, 1.0), [top(255, ONES), MASK]),
    ("laplace", (-1.0, 2.0), [top(255, ONES, 1), 0]),
    ("logistic", (0.0, 1.0), [0]),
    ("logistic", (0.0, 1.0), [MASK]),
    ("logistic", (0.0, 1.0), [1 << 63]),
    ("pareto", (1.0, 3.0), [top(0, ONES)]),
    ("weibull", (2.0, 3.0), [top(0, ONES)]),
    ("cauchy", (0.0, 1.0), [top(0, ONES), top(0, ONES), top(0, ONES), top(255, 0)]),
    ("lognormal", (0.0, 1.0), [top(0, ONES, 1)]),
]

# The parameters of the seeded cases: each is rounded to an `f32` first.
SEEDED = [
    ("normal", (0.0, 1.0)),
    ("normal", (100.0, 15.0)),
    ("normal", (-2.5, 1e-3)),
    ("exponential", (1.0,)),
    ("exponential", (0.75,)),
    ("gamma", (1.0, 1.0)),
    ("gamma", (2.5, 4.0)),
    ("gamma", (0.5, 1.0)),
    ("gamma", (0.03125, 0.5)),
    ("gamma", (0.001, 1.0)),
    ("gamma", (1e-30, 1.0)),
    ("gamma", (1000.0, 1.0)),
    ("gamma", (1e12, 1.0)),
    ("gamma", (1e30, 1.0)),
    ("gamma", (0.01, 1e-30)),
    ("gamma_scale", (3.0, 2.0)),
    ("gamma_scale", (0.25, 3.0)),
    ("gamma_scale", (0.01, 1e30)),
    ("chi_squared", (1.0,)),
    ("chi_squared", (3.0,)),
    ("chi_squared", (0.125,)),
    ("chi_squared", (50.0,)),
    ("beta", (2.0, 3.0)),
    ("beta", (0.5, 0.5)),
    ("beta", (0.25, 4.0)),
    ("beta", (7.0, 0.125)),
    ("beta", (0.001, 0.002)),
    ("beta", (1e-30, 1e-30)),
    ("beta", (1e-45, 3e-45)),
    ("beta", (300.0, 500.0)),
    ("student_t", (1.0,)),
    ("student_t", (3.0,)),
    ("student_t", (0.5,)),
    ("student_t", (0.001,)),
    ("student_t", (30.0,)),
    ("fisher_f", (5.0, 2.0)),
    ("fisher_f", (1.0, 1.0)),
    ("fisher_f", (0.5, 7.0)),
    ("fisher_f", (12.0, 0.25)),
    ("fisher_f", (1e-45, 1e-45)),
    ("fisher_f", (40.0, 60.0)),
    ("lognormal", (0.0, 1.0)),
    ("lognormal", (0.5, 0.75)),
    ("lognormal", (-700.0, 20.0)),
    ("cauchy", (0.0, 1.0)),
    ("cauchy", (3.0, 2.0)),
    ("logistic", (0.0, 1.0)),
    ("logistic", (1.0, 2.0)),
    ("laplace", (0.0, 1.0)),
    ("laplace", (1.0, 2.0)),
    ("pareto", (1.0, 3.0)),
    ("pareto", (2.5, 0.5)),
    ("pareto", (1e-30, 0.001)),
    ("pareto", (1.0, 1e9)),
    ("weibull", (2.0, 3.0)),
    ("weibull", (0.5, 1.0)),
    ("weibull", (0.001, 1.0)),
    ("weibull", (1e6, 2.0)),
]

# Parameters at the ends of the `f64` range, which an `f32` distribution cannot have: `kat64`
# lines, with `-` for the `f32` draws.
EXTREME = [
    ("normal", (1e300, 1e308)),
    ("normal", (0.0, 5e-324)),
    ("exponential", (5e-324,)),
    ("exponential", (1.7e308,)),
    ("gamma", (1e-320, 1.0)),
    ("gamma", (0.001, 1e-300)),
    ("gamma", (1e-5, 1e300)),
    ("gamma", (1.7e308, 1.0)),
    ("gamma_scale", (0.001, 1.7e308)),
    ("gamma_scale", (0.5, 5e-324)),
    ("chi_squared", (1e-320,)),
    ("chi_squared", (1.7e308,)),
    ("beta", (1e-310, 3e-310)),
    ("beta", (5e-324, 5e-324)),
    ("beta", (1e-310, 2.0)),
    ("beta", (1.7e308, 1.7e308)),
    ("beta", (1e300, 0.5)),
    ("student_t", (1e-320,)),
    ("student_t", (1.7e308,)),
    ("fisher_f", (1e-310, 2e-309)),
    ("fisher_f", (5e-324, 1e300)),
    ("fisher_f", (1.7e308, 1.7e308)),
    ("lognormal", (700.0, 1e300)),
    ("cauchy", (1e308, 1e308)),
    ("logistic", (0.0, 1e308)),
    ("laplace", (-1e308, 1e308)),
    ("pareto", (5e-324, 1e-300)),
    ("pareto", (1e-300, 2.0)),
    ("pareto", (1.7e308, 1.7e308)),
    ("pareto", (1e300, 0.01)),
    ("weibull", (1e-300, 5e-324)),
    ("weibull", (0.01, 1e-300)),
    ("weibull", (1.7e308, 1.7e308)),
    ("weibull", (0.001, 1e300)),
]

SEEDS = (1, 0x5EED)
KAT_DRAWS = 24
DIGESTS = (250, 50_000)


def text_params(params, single=True):
    return ",".join(repr(float(to_f32(p) if single else p)) for p in params)


def run(name, params, rng, n, single=True):
    """`n` draws: the values, both digests and the words taken."""
    draw = DISTRIBUTIONS[name]
    if single:
        params = [to_f32(p) for p in params]
    values = []
    h64 = h32 = 0xCBF29CE484222325
    for _ in range(n):
        x = draw(rng, *params)
        assert x == x, (name, params)
        values.append(x)
        h64 = fold(h64, bits(x))
        h32 = fold(h32, bits32(x)) if single else 0
    return values, h64, h32, rng.words


def write_kat(path):
    lines = [
        "# The known answers of the continuous samplers: made by gen_d1.py, whose own",
        "# implementation of the samplers (Python floats) is independent of the library's.",
        "# kat <distribution> <parameters> <generator> <n> : <f64 bits> | <f32 bits> | <words>",
        "# digest <distribution> <parameters> <generator> <n> : <f64 digest> <f32 digest> <words>",
    ]
    for name, params, words in FORCED:
        spec = "words:" + ",".join(f"{w:x}" for w in words) + "+7"
        values, _, _, used = run(name, params, Words(words, 7), 4)
        lines.append(kat_line(name, params, spec, values, used))
    for name, params in SEEDED:
        for seed in SEEDS:
            values, _, _, used = run(name, params, Xoshiro(seed), KAT_DRAWS)
            lines.append(kat_line(name, params, f"xoshiro:{seed}", values, used))
    for name, params in SEEDED:
        for n in DIGESTS:
            _, h64, h32, used = run(name, params, Xoshiro(2026), n)
            lines.append(
                f"digest {name} {text_params(params)} xoshiro:2026 {n} : {h64:016x} {h32:016x} {used}"
            )
        print(name, params, file=sys.stderr)
    for name, params in EXTREME:
        values, _, _, used = run(name, params, Xoshiro(3), KAT_DRAWS, False)
        f64s = " ".join(f"{bits(x):016x}" for x in values)
        lines.append(
            f"kat64 {name} {text_params(params, False)} xoshiro:3 {KAT_DRAWS} : {f64s} | - | {used}"
        )
        _, h64, _, used = run(name, params, Xoshiro(2026), DIGESTS[0], False)
        lines.append(
            f"digest64 {name} {text_params(params, False)} xoshiro:2026 {DIGESTS[0]} : {h64:016x} - {used}"
        )
    lines.append("# The branches taken in making this file, and how often:")
    for branch in sorted(HITS):
        lines.append(f"#   {branch}: {HITS[branch]}")
    with open(path, "w", newline="\n") as out:
        out.write("\n".join(lines) + "\n")


def kat_line(name, params, spec, values, used):
    f64s = " ".join(f"{bits(x):016x}" for x in values)
    f32s = " ".join(f"{bits32(x):08x}" for x in values)
    return f"kat {name} {text_params(params)} {spec} {len(values)} : {f64s} | {f32s} | {used}"


# ---------------------------------------------------------------------------------------------
# The checks.
# ---------------------------------------------------------------------------------------------


def check():
    import random

    import mpmath

    t = tables()
    # Doornik, "An improved ziggurat method to generate normal random samples" (2005), for 256
    # layers, and Marsaglia and Tsang (2000) for the exponential.
    published = {
        "normal": (3.6541528853610088, 4.92867323399e-3),
        "exponential": (7.69711747013104972, 3.949659822581572e-3),
    }
    for kind, (r, v) in published.items():
        got_r, got_v = t[kind][0], t[kind][1]
        print(f"{kind}: r = {got_r!r} (published {r!r}), v = {got_v!r} (published {v!r})")
        assert abs(got_r - r) < 1e-14 * r, kind
        assert abs(got_v - v) < 1e-11 * v, kind
        xs, fs = t[kind][2], t[kind][3]
        assert xs[1] == got_r and xs[256] == 0.0 and fs[256] == 1.0
        # Every layer has the area v.
        for i in range(1, 256):
            assert abs(xs[i] * (fs[i + 1] - fs[i]) - got_v) < 1e-15, (kind, i)

    mpmath.mp.prec = 200
    rng = random.Random(57)

    def ulps(got, want):
        want_f = float(want)
        if want_f == 0.0 or math.isinf(want_f):
            return 0.0 if got == want_f else INF
        return float(abs(mpmath.mpf(got) - want) / mpmath.mpf(math.ulp(want_f)))

    worst_exp = worst_ln = 0.0
    for i in range(400_000):
        kind = i % 4
        if kind == 0:
            x = rng.uniform(-745.0, 709.7)
        elif kind == 1:
            x = rng.uniform(-40.0, 40.0)
        elif kind == 2:
            x = rng.uniform(-1.0, 1.0) * 10.0 ** rng.uniform(-20.0, 0.0)
        else:
            x = rng.uniform(-708.0, -745.0)
        want = mpmath.exp(mpmath.mpf(x))
        got = exp(x)
        if x > -708.0:
            worst_exp = max(worst_exp, ulps(got, want))
        else:
            # A subnormal result is rounded twice: within one unit of the subnormals.
            assert abs(mpmath.mpf(got) - want) <= mpmath.mpf(5e-324), x
        if kind == 0:
            y = 10.0 ** rng.uniform(-323.0, 308.0)
        elif kind == 1:
            y = rng.uniform(0.5, 2.0)
        elif kind == 2:
            y = 1.0 + rng.uniform(-1.0, 1.0) * 10.0 ** rng.uniform(-16.0, -1.0)
        else:
            y = rng.uniform(0.0, 1.0)
        if y > 0.0:
            worst_ln = max(worst_ln, ulps(ln(y), mpmath.log(mpmath.mpf(y))))
    print(f"exp: {worst_exp:.4f} ulps at most over 400,000 arguments")
    print(f"ln: {worst_ln:.4f} ulps at most over 400,000 arguments")
    assert worst_exp < 1.0 and worst_ln < 1.0
    assert exp(0.0) == 1.0 and ln(1.0) == 0.0 and exp(-INF) == 0.0 and exp(INF) == INF
    # exp is at least 1 for an argument that is not negative (the Pareto sampler's floor).
    for i in range(200_000):
        x = 10.0 ** rng.uniform(-320.0, 2.8)
        assert exp(x) >= 1.0
    print("ok")


if __name__ == "__main__":
    if "--kernel" in sys.argv:
        print_kernel()
    elif "--check" in sys.argv:
        check()
    else:
        write_kat("sampling_continuous_kat.txt")
