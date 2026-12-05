"""The SymPy rows of the mpoly scoreboard: one operation on the operands of a file, timed in
this process (the harness starts one for each case; the figures are not interleaved with ours).

usage: python3 sympy_bench.py SPEC > result

SPEC is lines of  key value : op (mul, div_exact, pow, gcd, groebner), vars (the number of
variables x0, x1, ...), order (lex, grlex, grevlex), domain (ZZ, QQ or a prime), k (the exponent
of pow), samples, and a line  poly TEXT  for each operand, expanded (+3*x0^2*x1-5/7).

The operands are elements of SymPy's sparse polynomial ring (sympy.polys.rings.ring), not of
Poly, whose dense recursive form cannot hold sparse operands of large exponents. groebner is
sympy.polys.groebnertools.groebner on the ring's elements (the default method, Buchberger's
algorithm), without the conversion from expressions that sympy.groebner does first.

Each sample is one call, or as many as fill 1 ms; `samples` samples at most, fewer when they
would take more than 10 s (3 at least, 1 when one call takes more than 5 s). The result is
the line  ns MEDIAN Q25 Q75 SAMPLES  and a line  poly TEXT  for each polynomial of the result.
"""
import re
import statistics
import sys
import time

from sympy import GF, QQ, ZZ
from sympy.polys import groebnertools
from sympy.polys.orderings import grevlex, grlex, lex
from sympy.polys.rings import ring

TERM = re.compile(r"[+-]?[^+-]+")


def parse(R, domain, nv, text):
    terms = {}
    for t in TERM.findall(text.strip()):
        sign = -1 if t[0] == "-" else 1
        e = [0] * nv
        c = domain(sign)
        for f in t.lstrip("+-").split("*"):
            if f[0] == "x":
                v, _, k = f[1:].partition("^")
                e[int(v)] += int(k or 1)
            elif "/" in f:
                n, d = f.split("/")
                c = c * domain(int(n), int(d))
            else:
                c = c * domain(int(f))
        if c:
            terms[tuple(e)] = c
    return R.from_dict(terms)


def show(p, rational):
    out = []
    for e, c in p.terms():
        if rational:
            n, d = int(c.numerator), int(c.denominator)
            c = f"{abs(n)}/{d}" if d != 1 else f"{abs(n)}"
            sign = "-" if n < 0 else "+"
        else:
            n = int(c)
            c, sign = f"{abs(n)}", "-" if n < 0 else "+"
        out.append(sign + c + "".join(f"*x{v}^{k}" for v, k in enumerate(e) if k))
    return "".join(out) or "0"


def main():
    spec, polys = {}, []
    for line in open(sys.argv[1]):
        key, _, value = line.rstrip("\n").partition(" ")
        if key == "poly":
            polys.append(value)
        else:
            spec[key] = value
    nv = int(spec["vars"])
    rational = spec["domain"] == "QQ"
    domain = ZZ if spec["domain"] == "ZZ" else QQ if rational else GF(int(spec["domain"]))
    order = {"lex": lex, "grlex": grlex, "grevlex": grevlex}[spec["order"]]
    R = ring([f"x{i}" for i in range(nv)], domain, order)[0]
    ins = [parse(R, domain, nv, t) for t in polys]
    op, k = spec["op"], int(spec["k"])
    if op == "mul":
        f = lambda: [ins[0] * ins[1]]
    elif op == "div_exact":
        f = lambda: [ins[0].exquo(ins[1])]
    elif op == "pow":
        f = lambda: [ins[0] ** k]
    elif op == "gcd":
        f = lambda: [ins[0].gcd(ins[1])]
    elif op == "groebner":
        f = lambda: groebnertools.groebner(ins, R)
    else:
        raise SystemExit(f"unknown operation {op}")
    t0 = time.perf_counter()
    result = f()
    t = time.perf_counter() - t0
    want = int(spec["samples"])
    reps = max(1, int(1e-3 / max(t, 1e-9)))
    per = t * reps
    if per * want > 10:
        want = max(1 if t > 5 else 3, min(want, int(10 / per)))
    samples = [t] if want == 1 else []
    while len(samples) < want:
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
        samples.append((time.perf_counter() - t0) / reps)
    q = statistics.quantiles(samples, n=4, method="inclusive") if len(samples) > 1 else [samples[0]] * 3
    print(f"ns {statistics.median(samples) * 1e9:.6g} {q[0] * 1e9:.6g} {q[2] * 1e9:.6g} {len(samples)}")
    for p in result:
        print("poly " + show(p, rational))


if __name__ == "__main__":
    main()
