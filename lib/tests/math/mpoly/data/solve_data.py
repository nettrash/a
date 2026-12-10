#!/usr/bin/env python3
"""Makes solve.txt, the reference data of the tests of the change of order (FGLM) and of the
solving of systems.

Needs Singular, msolve and SymPy:  python3 solve_data.py > solve.txt

A case is a block of `key value` lines closed by `end`:

    case   a name
    char   0 for the rationals, or the prime
    vars   the variables, the greatest first
    gens   the generators, `;` between them

and for a change of order (tool singular, `fglm` from a `dp` basis made by `std`):

    lex    the reduced lexicographic basis as Singular writes it (not always monic)
    vdim   the dimension of the quotient

for a system to solve (Singular for the numbers, msolve 0.11 for the rest):

    dim    Singular's dim of the ideal, -1 for the whole ring
    vdim   the number of solutions with multiplicities (dim 0 only)
    count  the number of distinct solutions: vdim of the radical (primdec.lib)
    mvars  the variables in the sequence msolve took them, with a new last one where it
           added one
    mform  the linear form of the parametrisation on mvars
    mw     the eliminating polynomial of msolve, the constant first
    mparam for each variable of mvars but the last `c:p0,p1,..`, `;` between them: the
           variable is -p(t) / (c * w'(t))
    real   the real solutions by msolve (-p 64): for each a box `lo:hi,lo:hi,..` in the
           sequence of vars, `;` between the boxes
"""
import re
import subprocess
import sys
import tempfile
from fractions import Fraction

LETTERS = "abcdefgh"


def katsura(n):
    v = list(LETTERS[: n + 1])
    u = lambda l: v[abs(l)] if abs(l) <= n else None
    gens = []
    for m in range(n):
        terms = []
        for l in range(-n, n + 1):
            if u(l) and u(m - l):
                terms.append(f"{u(l)}*{u(m - l)}")
        gens.append("+".join(terms) + f"-{v[m]}")
    gens.append("+".join(u(l) for l in range(-n, n + 1)) + "-1")
    return v, gens


def cyclic(n):
    v = list(LETTERS[:n])
    gens = []
    for k in range(1, n):
        gens.append("+".join("*".join(v[(i + j) % n] for j in range(k)) for i in range(n)))
    gens.append("*".join(v) + "-1")
    return v, gens


def eco(n):
    v = list(LETTERS[:n])
    gens = []
    for k in range(1, n):
        inner = [v[k - 1]] + [f"{v[i - 1]}*{v[i + k - 1]}" for i in range(1, n - k)]
        gens.append("(" + "+".join(inner) + f")*{v[n - 1]}-{k}")
    gens.append("+".join(v[: n - 1]) + "+1")
    return v, gens


def noon(n):
    v = list(LETTERS[:n])
    gens = []
    for i in range(n):
        squares = "+".join(f"{v[j]}^2" for j in range(n) if j != i)
        gens.append(f"10*{v[i]}*({squares})-11*{v[i]}+10")
    return v, gens


def singular(script):
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as f:
        f.write(script + "\nquit;\n")
    return subprocess.run(["Singular", "-q", f.name], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


XY = ["x", "y"]
XYZ = ["x", "y", "z"]

# Changes of order: (name, system, characteristics).
FGLM = [
    ("katsura-2", katsura(2), [0, 65521]),
    ("katsura-3", katsura(3), [0, 2147483647]),
    ("katsura-4", katsura(4), [0, 65521]),
    ("katsura-5", katsura(5), [65521, 2147483647]),
    ("cyclic-3", cyclic(3), [0, 3, 65521]),
    ("cyclic-5", cyclic(5), [0, 2, 65521, 2147483647]),
    ("eco-4", eco(4), [0, 65521]),
    ("eco-5", eco(5), [0, 2147483647]),
    ("eco-6", eco(6), [65521, 2147483647]),
    ("noon-3", noon(3), [0, 3, 65521]),
    ("noon-4", noon(4), [65521, 2147483647]),
    ("fat-point", (XYZ, ["x^2", "x*y", "y^2", "z^3-z"]), [0, 2, 3, 65521]),
    ("conics", (XY, ["x^2+3*x*y-y^2-7", "2*x^2-x*y+5*y^2-3*x-11"]), [0, 2, 3, 65521]),
]

# Systems to solve over the rationals.
SOLVE = [
    ("katsura-2", katsura(2)),
    ("katsura-3", katsura(3)),
    ("katsura-4", katsura(4)),
    ("cyclic-3", cyclic(3)),
    ("cyclic-5", cyclic(5)),
    ("eco-4", eco(4)),
    ("eco-5", eco(5)),
    ("noon-3", noon(3)),
    ("circle-hyperbola", (XY, ["x^2+y^2-5", "x*y-2"])),
    ("circle-ellipse", (XY, ["x^2+y^2-4", "1/9*x^2+4*y^2-2"])),
    ("ellipses", (XY, ["x^2+3*y^2-x*y-7", "5*x^2+y^2+2*x*y-3*x-9"])),
    ("circles-apart", (XY, ["x^2+y^2-1", "(x-3)^2+y^2-1"])),
    ("circles-tangent", (XY, ["x^2+y^2-1", "(x-2)^2+y^2-1"])),
    ("ellipse-in-circle", (XY, ["x^2+4*y^2-4", "x^2+y^2-4"])),
    ("parabola-tangent", (XY, ["y-x^2", "y-2*x+1"])),
    ("sphere-paraboloid-plane", (XYZ, ["x^2+y^2+z^2-1", "x^2+z^2-y", "x-z"])),
    ("clo-3-1", (XYZ, ["x^2+y+z-1", "x+y^2+z-1", "x+y+z^2-1"])),
    ("symmetric-123", (XYZ, ["x+y+z-6", "x*y+y*z+z*x-11", "x*y*z-6"])),
    ("square-of-points", (XY, ["x^2-1", "y^2-1"])),
    ("cube-of-points", (XYZ, ["x^2-1", "y^2-1", "z^2-1"])),
    ("grid", (XY, ["x*(x-1)*(x-2)", "y*(y-1)*(y-3)"])),
    ("linear-factors", (XYZ, ["(x-1)*(x+2)", "(y-x)*(y-3)", "(z-y)*(z+x)*(z-5)"])),
    ("fat-point", (XY, ["x^2", "x*y", "y^2"])),
    ("fat-point-and-two", (XY, ["x^3-x^2", "x*y", "y^3-2*y^2"])),
    ("fat-points-irrational", (XY, ["(x^2-2)^2", "(x^2-2)*(y-x)", "(y-x)^2"])),
    ("curvilinear", (XY, ["y-x^2", "x^3*(x-1)^2"])),
    ("double-line-points", (XYZ, ["x^2", "y^2-2", "z-y*x-y"])),
    ("derivative-small-primes", (XY, ["x^3-36*x^2+180*x", "y-x^2"])),
    ("fractions", (XY, ["1/3*x^2-1/7*y+1/5", "x*y-22/7"])),
    ("univariate", (["x"], ["x^5-3*x^3+x-1"])),
    ("one-point", (XYZ, ["2*x-3", "y+x-1/2", "z-x*y"])),
    ("irrational-3", (XYZ, ["x^2-2", "y^2-3", "z-x*y-x"])),
    ("wilkinson-6", (XY, ["(x-1)*(x-2)*(x-3)*(x-4)*(x-5)*(x-6)", "y-x^2+7*x"])),
    ("cyclic-4", cyclic(4)),
    ("twisted-cubic", (XYZ, ["y-x^2", "z-x^3"])),
    ("hypersurface", (XYZ, ["x*y-z^2"])),
    ("line-and-points", (XYZ, ["x*z", "y*z", "z*(z-1)", "x*(x-1)*y"])),
    ("zero-ideal", (XY, ["0"])),
    ("parallel-lines", (XY, ["x+y", "x+y-1"])),
    ("no-zero", (XYZ, ["x^2+y^2+z^2", "x*y-1", "z-x-y", "x^4+1"])),
]


def rational(text):
    """A number as msolve writes it: an integer, `a / b` or `a / 2^k`."""
    m = re.fullmatch(r"\s*(-?\d+)\s*(?:/\s*(\d+)(?:\^(\d+))?)?\s*", text)
    assert m, text
    return Fraction(int(m.group(1)), int(m.group(2) or 1) ** int(m.group(3) or 1))


def expanded(v, g):
    """A generator as a sum of terms `c*x^a*y^b`, which is what msolve reads."""
    import sympy

    symbols = sympy.symbols(v)
    poly = sympy.Poly(sympy.sympify(g.replace("^", "**"), dict(zip(v, symbols)), rational=True), *symbols)
    terms = []
    for powers, c in poly.terms():
        factors = [str(c)] + [f"{x}^{e}" for x, e in zip(v, powers) if e]
        terms.append("*".join(factors))
    return "+".join(terms).replace("+-", "-") or "0"


def msolve(v, g):
    with tempfile.NamedTemporaryFile("w", suffix=".ms", delete=False) as f:
        f.write(",".join(v) + "\n0\n" + ",\n".join(expanded(v, x) for x in g) + "\n")
    out = f.name + ".out"
    subprocess.run(["msolve", "-P", "1", "-p", "64", "-f", f.name, "-o", out], check=True)
    text = open(out).read().strip().rstrip(":")
    # Numbers a / 2^k become strings, and the whole is then a Python literal.
    text = re.sub(r"-?\d+\s*/\s*\d+(\^\d+)?", lambda m: f"'{m.group(0)}'", text)
    return eval(text)


def fraction_text(x):
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def fglm_cases():
    script = ["option(redSB);"]
    names = []
    for name, (v, g), chars in FGLM:
        for char in chars:
            vs, gs = ",".join(v), ",".join(g)
            script += [
                f"ring D = {char},({vs}),dp; short=0;",
                f"ideal I = {gs}; ideal G = std(I);",
                'print("vdim " + string(vdim(G)));',
                f"ring R = {char},({vs}),lp; short=0;",
                "ideal L = fglm(D, G);",
                'print("lex " + string(L));',
                'print("end");',
                "kill D; kill R;",
            ]
            names.append((name, char, v, g))
    out = singular("\n".join(script))
    blocks = [b.strip().splitlines() for b in out.split("end\n") if b.strip()]
    assert len(blocks) == len(names), out[-2000:]
    result = []
    for (name, char, v, g), lines in zip(names, blocks):
        fields = dict(l.split(" ", 1) for l in lines)
        result.append(
            [
                ("case", f"fglm {name} {char}"),
                ("char", char),
                ("vars", ",".join(v)),
                ("gens", ";".join(g)),
                ("lex", fields["lex"].replace(",", ";")),
                ("vdim", fields["vdim"]),
            ]
        )
    return result


def solve_cases():
    script = ['LIB "primdec.lib";', "option(redSB);"]
    for name, (v, g) in SOLVE:
        script += [
            f"ring D = 0,({','.join(v)}),dp; short=0;",
            f"ideal I = {','.join(g)}; ideal G = std(I);",
            'print("dim " + string(dim(G)));',
            'if (dim(G) == 0) { print("vdim " + string(vdim(G))); print("count " + string(vdim(std(radical(I))))); }',
            'print("end");',
            "kill D;",
        ]
    out = singular("\n".join(script))
    blocks = [b.strip().splitlines() for b in out.split("end\n") if b.strip()]
    assert len(blocks) == len(SOLVE), out[-2000:]
    result = []
    for (name, (v, g)), lines in zip(SOLVE, blocks):
        fields = dict(l.split(" ", 1) for l in lines)
        case = [("case", f"solve {name}"), ("char", 0), ("vars", ",".join(v)), ("gens", ";".join(g))]
        case += [(k, fields[k]) for k in ("dim", "vdim", "count") if k in fields]
        found = msolve(v, g) if g != ["0"] else [1, len(v), -1, []]
        if fields["dim"] == "-1":
            assert found == [-1], (name, found)
        elif fields["dim"] != "0":
            assert found[0] == 1 and found[2] == -1, (name, found)
        else:
            assert found[0] == 0, (name, found)
            _, n, degree, mvars, form, (_, (w, _, params)) = found[1]
            assert degree == int(fields["vdim"]), (name, degree, fields)
            case += [
                ("mvars", ",".join(mvars)),
                ("mform", ",".join(map(str, form))),
                ("mw", ",".join(map(str, w[1]))),
                ("mparam", ";".join(f"{c}:{','.join(map(str, p[1]))}" for p, c in params)),
            ]
            boxes = []
            for point in found[2][1]:
                # The box in the sequence of vars; a new variable of msolve is left out.
                by_name = dict(zip(mvars, point))
                box = [by_name[x] for x in v]
                boxes.append(
                    ",".join(
                        ":".join(fraction_text(rational(str(e))) for e in interval)
                        for interval in box
                    )
                )
            case.append(("real", ";".join(boxes)))
        result.append(case)
    return result


def main():
    print("# Reference data of the tests of the change of order and of the solving of systems,")
    print("# made by solve_data.py. Singular 4.4.1 (std, fglm, dim, vdim, radical of primdec.lib),")
    print("# msolve 0.11.0 (-P 1 -p 64).")
    for case in fglm_cases() + solve_cases():
        for key, value in case:
            print(f"{key} {value}")
        print("end")


if __name__ == "__main__":
    main()
