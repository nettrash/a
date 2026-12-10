#!/usr/bin/env python3
"""Makes f4_reference.txt: reduced Groebner bases of the Katsura, cyclic, eco and noon systems
by Singular (`std` with `option(redSB)`) and, for the graded reverse lexicographic order, by
msolve (`msolve -g 2`), which must agree with Singular's.

    python3 f4_reference.py > f4_reference.txt        # the data
    python3 f4_reference.py --times                   # the tools' times, to stderr, no data:
                                                      # the cases of the data, then larger sizes
    python3 f4_reference.py --times-large             # the larger sizes alone

A case is written as its leading monomials (the exponents of each, the monomials sorted as
tuples) and as two sums over the basis, of leading coefficients 1, taken modulo a prime q:

    h1 = sum of g(a),   h2 = sum of g(a) * g(b)        over the elements g

at the points a_i = 1000003 (i + 1) + 7 and b_i = 999983 (i + 1)^2 + 11, i from 0. Over GF(p)
q is p. Over the rationals there is a line for each of three primes q (a fraction is its residue;
"none" if q divides a denominator): a basis modulo q that has the same leading monomials is the
reduction of the rational one, so the lines of the two large primes are also references for the
bases modulo them, which Singular cannot compute. Small bases are written in full as well.
"""
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

P62 = 4611686018427387847
P64 = 18446744073709551557
M61 = 2**61 - 1
FULL_LIMIT = 900  # bytes of text below which a basis is written in full


def var(i):
    return f"x{i}"


class P(dict):
    """A polynomial with integer coefficients: exponents to coefficient."""

    def __add__(self, other):
        out = P(self)
        for e, c in other.items():
            out[e] = out.get(e, 0) + c
        return P({e: c for e, c in out.items() if c})

    def __mul__(self, other):
        out = P()
        for e, c in self.items():
            for f, d in other.items():
                k = tuple(x + y for x, y in zip(e, f))
                out[k] = out.get(k, 0) + c * d
        return P({e: c for e, c in out.items() if c})

    def text(self):
        """Expanded, each monomial once: msolve reads nothing else."""
        out = []
        for e, c in sorted(self.items(), reverse=True):
            m = "*".join(var(i) if k == 1 else f"{var(i)}^{k}" for i, k in enumerate(e) if k)
            out.append(f"{'+' if c > 0 else '-'}{abs(c)}" + (f"*{m}" if m else ""))
        return "".join(out).lstrip("+")


def gen(nvars, i):
    return P({tuple(int(j == i) for j in range(nvars)): 1})


def const(nvars, c):
    return P({(0,) * nvars: c})


def total(nvars, items):
    out = P()
    for x in items:
        out = out + x
    return out


def katsura(n):
    nv = n + 1
    x = [gen(nv, i) for i in range(nv)]
    out = []
    for m in range(n):
        s = [x[abs(l)] * x[abs(m - l)] for l in range(-n, n + 1) if abs(m - l) <= n]
        out.append(total(nv, s) + x[m] * const(nv, -1))
    out.append(total(nv, [x[0]] + [x[i] * const(nv, 2) for i in range(1, nv)]) + const(nv, -1))
    return nv, [p.text() for p in out]


def cyclic(n):
    x = [gen(n, i) for i in range(n)]
    out = []
    for k in range(1, n + 1):
        s = []
        for i in range(n if k < n else 1):
            t = const(n, 1)
            for j in range(k):
                t = t * x[(i + j) % n]
            s.append(t)
        out.append(total(n, s))
    out[-1] = out[-1] + const(n, -1)
    return n, [p.text() for p in out]


def eco(n):
    x = [gen(n, i) for i in range(n)]
    out = []
    for k in range(1, n):
        s = [x[k - 1]] + [x[i - 1] * x[i + k - 1] for i in range(1, n - k)]
        out.append(total(n, s) * x[n - 1] + const(n, -k))
    out.append(total(n, x[:n - 1]) + const(n, 1))
    return n, [p.text() for p in out]


def noon(n):
    x = [gen(n, i) for i in range(n)]
    out = []
    for i in range(n):
        s = total(n, [x[j] * x[j] for j in range(n) if j != i])
        out.append(x[i] * s * const(n, 10) + x[i] * const(n, -11) + const(n, 10))
    return n, [p.text() for p in out]


FAMILIES = {"katsura": katsura, "cyclic": cyclic, "eco": eco, "noon": noon}


def singular_order(spec):
    if ":" not in spec:
        return spec
    kind, values = spec.split(":")
    values = values.split(",")
    if kind == "wp":
        # The weighted degree, then the degree, then reverse lexicographic: `Order::Weighted`.
        # (Singular's own `wp` has no comparison of the degrees in the middle.)
        return f"a({','.join(values)}),dp"
    return ",".join(f"dp({v})" for v in values)


def parse_poly(text, nvars):
    """A list of (coefficient, exponents), the leading term first, as the tool wrote it."""
    text = text.replace(" ", "")
    terms = []
    for t in re.findall(r"[+-]?[^+-]+", text):
        c = Fraction(1)
        if t[0] == "-":
            c = Fraction(-1)
        t = t.lstrip("+-")
        e = [0] * nvars
        for f in t.split("*"):
            m = re.fullmatch(r"x(\d+)(?:\^(\d+))?", f)
            if m:
                e[int(m.group(1))] += int(m.group(2) or 1)
            else:
                c *= Fraction(f)
        terms.append((c, tuple(e)))
    return terms


def run_singular(nvars, system, spec, char):
    names = ",".join(var(i) for i in range(nvars))
    script = f"""ring r=({char}),({names}),({singular_order(spec)});
option(redSB);
ideal I={",".join(s.replace(" ", "") for s in system)};
system("--ticks-per-sec",1000);
int t=rtimer;
ideal G=std(I);
t=rtimer-t;
short=0;
print("time "+string(t));
int i;
for(i=1;i<=size(G);i++){{print("poly "+string(G[i]));}}
quit;
"""
    out = subprocess.run(["Singular", "-q"], input=script, capture_output=True, text=True,
                         timeout=LIMIT).stdout
    polys, ms = [], None
    for line in out.splitlines():
        if line.startswith("time "):
            ms = int(line[5:])
        elif line.startswith("poly "):
            polys.append(parse_poly(line[5:], nvars))
    assert polys and ms is not None, out
    return polys, ms / 1000


def run_msolve(nvars, system, char):
    with tempfile.TemporaryDirectory() as d:
        with open(f"{d}/in.ms", "w") as f:
            f.write(",".join(var(i) for i in range(nvars)) + "\n")
            f.write(f"{char}\n")
            f.write(",\n".join(s.replace(" ", "") for s in system) + "\n")
        t = time.time()
        r = subprocess.run(["msolve", "-t", "1", "-g", "2", "-f", f"{d}/in.ms", "-o", f"{d}/out.ms"],
                           capture_output=True, text=True, timeout=LIMIT)
        t = time.time() - t
        text = "".join(l for l in open(f"{d}/out.ms") if not l.startswith("#"))
    text = text.strip().rstrip(":").strip().lstrip("[").rstrip("]")
    return [parse_poly(p, nvars) for p in text.replace("\n", "").split(",") if p.strip()], t


def monic(polys, char):
    out = []
    for g in polys:
        lead = g[0][0]
        if char:
            inv = pow(int(lead) % char, -1, char)
            out.append([(Fraction(int(c) * inv % char), e) for c, e in g])
        else:
            out.append([(c / lead, e) for c, e in g])
    return out


def evaluate(g, point, q):
    total = 0
    for c, e in g:
        if c.denominator % q == 0:
            return None
        t = c.numerator * pow(c.denominator, -1, q) % q
        for x, k in zip(point, e):
            t = t * pow(x, k, q) % q
        total = (total + t) % q
    return total


def hashes(polys, nvars, q):
    a = [(1000003 * (i + 1) + 7) % q for i in range(nvars)]
    b = [(999983 * (i + 1) ** 2 + 11) % q for i in range(nvars)]
    h1 = h2 = 0
    for g in polys:
        x, y = evaluate(g, a, q), evaluate(g, b, q)
        if x is None or y is None:
            return None
        h1 = (h1 + x) % q
        h2 = (h2 + x * y) % q
    return h1, h2


def text_of(g, char):
    out = []
    for c, e in g:
        m = "*".join(var(i) if k == 1 else f"{var(i)}^{k}" for i, k in enumerate(e) if k)
        sign = "-" if c < 0 else "+"
        c = abs(c)
        body = m if (c == 1 and m) else (f"{c}*{m}" if m else f"{c}")
        out.append(f" {sign} {body}")
    s = "".join(out).strip()
    return s[2:] if s.startswith("+ ") else "-" + s[2:]


def canonical(polys):
    return sorted(tuple(sorted(g, key=lambda t: t[1])) for g in polys)


CASES = []
for p in (65521, 2147483647):
    for family, sizes in (("katsura", range(3, 8)), ("cyclic", range(4, 7)),
                          ("eco", range(5, 8)), ("noon", range(4, 7))):
        for n in sizes:
            CASES.append((family, n, "dp", p))
for family, n in (("katsura", 3), ("katsura", 4), ("cyclic", 4), ("cyclic", 5), ("eco", 5),
                  ("noon", 4)):
    nv = FAMILIES[family](n)[0]
    for spec in ("lp", "Dp", "wp:" + ",".join(str(1 + (i * 2) % 3) for i in range(nv)),
                 f"blocks:{nv // 2},{nv - nv // 2}", f"blocks:1,{nv - 2},1"):
        CASES.append((family, n, spec, 65521))
for family, n in (("katsura", 3), ("katsura", 4), ("katsura", 5), ("katsura", 6), ("katsura", 7),
                  ("cyclic", 4), ("cyclic", 5), ("cyclic", 6), ("eco", 5), ("eco", 6), ("eco", 7),
                  ("noon", 4), ("noon", 5), ("noon", 6)):
    CASES.append((family, n, "dp", 0))
for family, n, spec in (("katsura", 3, "lp"), ("cyclic", 4, "lp"), ("eco", 5, "lp"),
                        ("katsura", 4, "Dp"), ("cyclic", 5, "blocks:2,3"), ("noon", 4, "wp:1,2,3,1"),
                        ("katsura", 3, "blocks:1,2,1")):
    CASES.append((family, n, spec, 0))


# Larger sizes, for the times alone.
TIMES = [(f, n, "dp", p) for p in (65521, 2147483647, 0) for f, sizes in (
    ("katsura", (8, 9, 10, 11)), ("cyclic", (7, 8)), ("eco", (8, 9, 10, 11, 12)), ("noon", (7, 8)))
    for n in sizes if p or n <= {"katsura": 9, "cyclic": 7, "eco": 10, "noon": 7}[f]]
TIMES += [(f, n, "lp", 65521) for f, n in (("katsura", 5), ("cyclic", 6), ("eco", 7), ("noon", 5))]
LIMIT = 120  # seconds a tool may take


def time_only():
    for family, n, spec, char in TIMES:
        nvars, system = FAMILIES[family](n)
        note = f"{family}-{n} {spec} {char}:"
        try:
            polys, seconds = run_singular(nvars, system, spec, char)
            note += f" Singular {seconds:.3f} s ({len(polys)} elements)"
        except subprocess.TimeoutExpired:
            note += f" Singular more than {LIMIT} s"
        if spec == "dp":
            try:
                other, t = run_msolve(nvars, system, char)
                note += f", msolve {t:.3f} s ({len(other)} elements)"
            except subprocess.TimeoutExpired:
                note += f", msolve more than {LIMIT} s"
        print(note, file=sys.stderr, flush=True)


def main():
    times = "--times" in sys.argv
    if not times:
        print("# Made by f4_reference.py; see it for the format.")
    for family, n, spec, char in CASES:
        nvars, system = FAMILIES[family](n)
        polys, seconds = run_singular(nvars, system, spec, char)
        polys = monic(polys, char)
        tools = ["Singular"]
        note = f"{family}-{n} {spec} {char}: Singular {seconds:.3f} s"
        if spec == "dp":
            other, t = run_msolve(nvars, system, char)
            note += f", msolve {t:.3f} s"
            other = monic(other, char)
            assert canonical(other) == canonical(polys), (family, n, spec, char)
            tools.append("msolve")
        print(note, file=sys.stderr)
        if times:
            continue
        print(f"case {family} {n} {spec} {char}")
        print(f"tools {','.join(tools)}")
        print(f"count {len(polys)}")
        leads = sorted(g[0][1] for g in polys)
        print("leads " + ";".join(",".join(map(str, e)) for e in leads))
        for q in ([char] if char else [M61, P62, P64]):
            h = hashes(polys, nvars, q)
            print(f"hash {q} " + ("none" if h is None else f"{h[0]} {h[1]}"))
        full = [text_of(g, char) for g in polys]
        if sum(len(s) + 6 for s in full) <= FULL_LIMIT:
            for s in full:
                print(f"full {s}")
        print("end")
    if times:
        time_only()


if "--times-large" in sys.argv:
    time_only()
else:
    main()
