#!/usr/bin/env python3
"""Makes groebner.txt, the reference data of the tests of the Gröbner bases.

Needs Singular, msolve and SymPy:  python3 groebner_data.py > groebner.txt

A case is a block of `key value` lines closed by `end`:

    case   a name
    tool   singular | msolve | sympy
    char   0 for the rationals, or the prime
    vars   the variables, the greatest first
    order  lex | glex | grevlex | weighted:w1,w2,.. | blocks:k1,k2,..
    gens   the generators, `;` between them
    basis  the reduced Gröbner basis as the tool writes it (not always monic)
    dim, mult, vdim   Singular's dim, mult and vdim of a degree reverse lexicographic basis
                      (dim -1 and mult 0 for the whole ring, vdim -1 where it is not finite)
    eliminate / elim_vars / elim_basis   the variables eliminated (their indices), those left,
                      and the reduced basis (dp) of Singular's eliminate() in those left
    other / intersect   the generators of a second ideal and the reduced basis of intersect()
    by / quotient / saturation   a polynomial, and the reduced bases of quotient() and of the
                      saturation by it
"""
import re
import subprocess
import sys
import tempfile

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


XYZ = ["x", "y", "z"]
TEXTBOOK = {
    "sphere-paraboloid-plane": (XYZ, ["x^2+y^2+z^2-1", "x^2+z^2-y", "x-z"]),
    "clo-2-7": (["x", "y"], ["x^3-2*x*y", "x^2*y-2*y^2+x"]),
    "twisted-cubic": (XYZ, ["y-x^2", "z-x^3"]),
    "clo-3-1": (XYZ, ["x^2+y+z-1", "x+y^2+z-1", "x+y+z^2-1"]),
    "clo-cusp-surface": (XYZ, ["x*z-y^2", "x^3-z^2"]),
    "lagrange": (["l", "x", "y", "z"], ["3*x^2+2*y*z-2*x*l", "2*x*z-2*y*l", "2*x*y-2*z-2*z*l", "x^2+y^2+z^2-1"]),
    "line-and-points": (XYZ, ["x*(x-1)", "x*(y-2)", "x*z", "y*(x-1)", "y*(y-2)", "y*z"]),
    "hypersurface": (XYZ, ["x^2*y-z^3+1"]),
    "parabola-lex": (["y", "x"], ["y-x^2"]),
    "whole-ring-constant": (XYZ, ["x*y-1", "7"]),
    "whole-ring-no-zero": (XYZ, ["x*y-1", "x", "z^2-y"]),
    "zero-ideal": (XYZ, ["0"]),
    "univariate": (["x"], ["x^4-1", "x^6-1"]),
    "common-factor": (["x", "y"], ["(x+y)*(x-1)", "(x+y)*(y-2)"]),
    "duplicates": (["x", "y"], ["x^2-y", "x^2-y", "2*x^2-2*y", "x*y-1"]),
    "plane-curves": (["x", "y"], ["x^2+y^2-4", "x*y-1"]),
    "fractions": (["x", "y"], ["1/2*x^2-2/3*y", "3/5*x*y-1/7"]),
}

PRIMES = [2, 3, 32003, 65521, 2147483647]


def orders(n):
    w = ",".join(str(n - i) for i in range(n))
    k = max(1, n // 2)
    return [("lex", "lp"), ("glex", "Dp"), ("grevlex", "dp"), (f"weighted:{w}", f"(a({w}),dp)")] + (
        [(f"blocks:{k},{n - k}", f"(dp({k}),dp({n - k}))")] if n > 1 else []
    )


def cases():
    out, only_msolve = [], []

    def add(name, system, char, which):
        v, g = system
        for order in orders(len(v)):
            if order[0].split(":")[0] in which:
                out.append((f"{name} {char} {order[0]}", char, v, order, g))
            elif order[0] + "-msolve" in which:
                only_msolve.append((f"{name} {char} {order[0]}", char, v, order, g))

    every = ["lex", "glex", "grevlex", "weighted", "blocks"]
    for n in (2, 3):
        add(f"katsura-{n}", katsura(n), 0, every)
    add("katsura-4", katsura(4), 0, ["grevlex", "glex", "blocks"])
    add("cyclic-3", cyclic(3), 0, every)
    add("cyclic-4", cyclic(4), 0, every)
    add("cyclic-5", cyclic(5), 0, ["grevlex"])
    add("eco-4", eco(4), 0, every)
    add("eco-5", eco(5), 0, ["grevlex", "glex"])
    add("noon-3", noon(3), 0, ["glex", "grevlex", "weighted", "blocks"])
    add("noon-4", noon(4), 0, ["grevlex"])
    for name, system in TEXTBOOK.items():
        add(name, system, 0, every)
    for p in PRIMES:
        add("katsura-2", katsura(2), p, ["lex", "grevlex"])
        add("katsura-3", katsura(3), p, ["lex", "grevlex", "blocks"] if p in (3, 65521) else ["lex", "grevlex"])
        add("katsura-4", katsura(4), p, ["grevlex", "weighted"] if p in (3, 32003) else ["grevlex"])
        # To keep the data small, the largest systems modulo 65521 are left out, but for
        # Cyclic-5, which is msolve's there.
        large = ["grevlex"] if p != 65521 else []
        add("katsura-5", katsura(5), p, large)
        add("cyclic-3", cyclic(3), p, ["lex", "grevlex"])
        add("cyclic-4", cyclic(4), p, ["lex", "glex", "grevlex"] if p in (2, 65521) else ["lex", "grevlex"])
        add("cyclic-5", cyclic(5), p, large or ["grevlex-msolve"])
        add("eco-4", eco(4), p, ["lex", "grevlex"])
        add("eco-5", eco(5), p, ["grevlex", "blocks"])
        add("noon-3", noon(3), p, ["lex", "grevlex"] if p in (2, 32003) else ["grevlex"])
        add("noon-4", noon(4), p, large)
        for name in ("twisted-cubic", "line-and-points", "common-factor", "whole-ring-no-zero", "clo-3-1"):
            add(name, TEXTBOOK[name], p, ["lex", "grevlex"])
    return out, only_msolve


# name, char, system, the variables eliminated
ELIMINATIONS = [
    ("twisted-cubic", 0, TEXTBOOK["twisted-cubic"], [0]),
    ("twisted-cubic", 0, TEXTBOOK["twisted-cubic"], [2]),
    ("twisted-cubic", 0, TEXTBOOK["twisted-cubic"], [0, 1]),
    ("clo-3-1", 0, TEXTBOOK["clo-3-1"], [0]),
    ("clo-3-1", 0, TEXTBOOK["clo-3-1"], [0, 1]),
    ("clo-3-1", 0, TEXTBOOK["clo-3-1"], [1, 2]),
    ("lagrange", 0, TEXTBOOK["lagrange"], [0]),
    ("circle-parametrised", 0, (["t", "x", "y"], ["x*(1+t^2)-(1-t^2)", "y*(1+t^2)-2*t"]), [0]),
    ("enneper", 0, (["u", "v", "x", "y", "z"], ["x-3*u-3*u*v^2+u^3", "y-3*v-3*u^2*v+v^3", "z-3*u^2+3*v^2"]), [0]),
    ("tangent-surface", 0, (["t", "u", "x", "y", "z"], ["x-t-u", "y-t^2-2*t*u", "z-t^3-3*t^2*u"]), [0, 1]),
    ("katsura-3", 0, katsura(3), [0, 1]),
    ("katsura-3", 32003, katsura(3), [1, 3]),
    ("cyclic-4", 65521, cyclic(4), [2]),
    ("eco-4", 2147483647, eco(4), [0, 3]),
    ("noon-3", 3, noon(3), [1]),
    ("katsura-2", 2, katsura(2), [0]),
    ("hypersurface", 0, TEXTBOOK["hypersurface"], [1]),
    ("whole-ring-no-zero", 0, TEXTBOOK["whole-ring-no-zero"], [0]),
    ("line-and-points", 0, TEXTBOOK["line-and-points"], [0, 1, 2]),
    ("line-and-points", 0, TEXTBOOK["line-and-points"], []),
]

# name, char, variables, generators, the generators of a second ideal, a polynomial
OPERATIONS = [
    ("monomial", 0, ["x", "y"], ["x^2*y"], ["x*y^2"], "x"),
    ("monomial-2", 0, ["x", "y"], ["x^2*y", "y^3"], ["x^3", "x*y^2"], "x*y"),
    ("points", 0, XYZ, ["x", "y", "z"], ["x-1", "y-2", "z-3"], "x-1"),
    ("line-and-points", 0, *TEXTBOOK["line-and-points"], ["x-y", "z^2-1"], "x"),
    ("embedded", 0, XYZ, ["x^2", "x*y"], ["y^2-z", "x*z"], "y"),
    ("cusp", 0, XYZ, ["x*z-y^2", "x^3-z^2"], ["x-1", "y*z"], "x"),
    ("nodal", 32003, ["x", "y"], ["y^2-x^2*(x+1)"], ["x-1", "y^2-2"], "x+1"),
    ("three", 3, XYZ, ["x^2*y-z", "y^3"], ["x+y+z"], "y+z"),
    ("two", 2, XYZ, ["x*y+z", "x^2+y"], ["x*z", "y+1"], "x+1"),
    ("whole", 0, ["x", "y"], ["x*y-1"], ["1"], "x"),
    ("zero", 0, ["x", "y"], ["x*y"], ["0"], "x-y"),
]


def singular(script):
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as f:
        f.write(script + "\nquit;\n")
    return subprocess.run(["Singular", "-q", f.name], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


def show(name):
    return f'print("{name} " + string({name}_));'


def singular_cases(all_cases):
    script = ['LIB "elim.lib";', "option(redSB);"]
    for name, char, v, order, g in all_cases:
        vs, gs = ",".join(v), ",".join(g)
        script += [
            f"ring D = {char},({vs}),dp; short=0;",
            f"ideal I = {gs}; ideal G = std(I);",
            'print("dim " + string(dim(G))); print("mult " + string(mult(G))); print("vdim " + string(vdim(G)));',
            f"ring R = {char},({vs}),{order[1]}; short=0;",
            f"ideal I = {gs}; ideal G = std(I);",
            'print("basis " + string(G));',
            'print("end");',
            "kill D; kill R;",
        ]
    out = singular("\n".join(script))
    blocks = [b.strip().splitlines() for b in out.split("end\n") if b.strip()]
    assert len(blocks) == len(all_cases), (len(blocks), len(all_cases), out[-2000:])
    result = []
    for (name, char, v, order, g), lines in zip(all_cases, blocks):
        fields = dict(l.split(" ", 1) for l in lines)
        result.append(
            [
                ("case", name),
                ("tool", "singular"),
                ("char", char),
                ("vars", ",".join(v)),
                ("order", order[0]),
                ("gens", ";".join(g)),
                ("basis", fields["basis"].replace(",", ";")),
                ("dim", fields["dim"]),
                ("mult", fields["mult"]),
                ("vdim", fields["vdim"]),
            ]
        )
    return result


def singular_eliminations():
    script = ['LIB "elim.lib";', "option(redSB);"]
    for name, char, (v, g), gone in ELIMINATIONS:
        left = [x for i, x in enumerate(v) if i not in gone]
        product = "*".join(v[i] for i in gone) or "1"
        script += [
            f"ring R = {char},({','.join(v)}),dp; short=0;",
            f"ideal I = {','.join(g)}; ideal E = eliminate(I, {product});",
        ]
        if left:
            script += [
                f"ring S = {char},({','.join(left)}),dp; short=0;",
                "ideal J = imap(R, E); J = std(J);",
                'print("elim_basis " + string(J));',
                "kill S;",
            ]
        else:
            script += ["E = std(E);", 'print("elim_basis " + string(E));']
        script += ['print("end");', "kill R;"]
    out = singular("\n".join(script))
    blocks = [b.strip().splitlines() for b in out.split("end\n") if b.strip()]
    assert len(blocks) == len(ELIMINATIONS), out[-2000:]
    result = []
    for (name, char, (v, g), gone), lines in zip(ELIMINATIONS, blocks):
        fields = dict(l.split(" ", 1) for l in lines)
        left = [x for i, x in enumerate(v) if i not in gone]
        result.append(
            [
                ("case", f"eliminate {name} {char} {gone}"),
                ("tool", "singular"),
                ("char", char),
                ("vars", ",".join(v)),
                ("order", "grevlex"),
                ("gens", ";".join(g)),
                ("eliminate", ",".join(map(str, gone))),
                ("elim_vars", ",".join(left)),
                ("elim_basis", fields["elim_basis"].replace(",", ";")),
            ]
        )
    return result


def singular_operations():
    script = ['LIB "elim.lib";', "option(redSB);"]
    for name, char, v, g, h, f in OPERATIONS:
        script += [
            f"ring R = {char},({','.join(v)}),dp; short=0;",
            f"ideal I = {','.join(g)}; ideal H = {','.join(h)}; poly f = {f};",
            'print("intersect " + string(std(intersect(I, H))));',
            'print("sum " + string(std(I + H)));',
            'print("product " + string(std(I * H)));',
            'print("quotient " + string(std(quotient(I, ideal(f)))));',
            'print("saturation " + string(std(sat_with_exp(I, ideal(f))[1])));',
            'print("end");',
            "kill R;",
        ]
    out = singular("\n".join(script))
    blocks = [b.strip().splitlines() for b in out.split("end\n") if b.strip()]
    assert len(blocks) == len(OPERATIONS), out[-2000:]
    result = []
    for (name, char, v, g, h, f), lines in zip(OPERATIONS, blocks):
        fields = dict(l.split(" ", 1) for l in lines)
        result.append(
            [
                ("case", f"operations {name} {char}"),
                ("tool", "singular"),
                ("char", char),
                ("vars", ",".join(v)),
                ("order", "grevlex"),
                ("gens", ";".join(g)),
                ("other", ";".join(h)),
                ("by", f),
            ]
            + [(k, fields[k].replace(",", ";")) for k in ("intersect", "sum", "product", "quotient", "saturation")]
        )
    return result


def msolve_cases(all_cases):
    """The graded reverse lexicographic bases modulo the primes below 2^31, by msolve -g 2."""
    result = []
    for name, char, v, order, g in all_cases:
        if order[0] != "grevlex" or char in (0, 2, 3) or name.split()[0] not in MSOLVE:
            continue
        # msolve reads plain sums of terms: let SymPy expand the generators.
        import sympy

        expanded = [str(sympy.expand(x.replace("^", "**"))).replace("**", "^").replace(" ", "") for x in g]
        with tempfile.NamedTemporaryFile("w", suffix=".ms", delete=False) as f:
            f.write(",".join(v) + "\n" + str(char) + "\n" + ",\n".join(expanded) + "\n")
        out = subprocess.run(["msolve", "-g", "2", "-f", f.name], capture_output=True, text=True, check=True).stdout
        body = "".join(l for l in out.splitlines() if not l.startswith("#"))
        polys = body.strip().rstrip(":").strip("[]").split(",")
        result.append(
            [
                ("case", name),
                ("tool", "msolve"),
                ("char", char),
                ("vars", ",".join(v)),
                ("order", "grevlex"),
                ("gens", ";".join(g)),
                ("basis", ";".join(polys)),
            ]
        )
    return result


MSOLVE = ["katsura-3", "katsura-4", "katsura-5", "cyclic-4", "cyclic-5", "eco-5", "noon-4", "clo-3-1"]
SYMPY = [
    ("katsura-3", katsura(3), 0, ["lex", "grlex", "grevlex"]),
    ("cyclic-4", cyclic(4), 0, ["lex", "grevlex"]),
    ("eco-4", eco(4), 0, ["grevlex"]),
    ("noon-3", noon(3), 0, ["grlex", "grevlex"]),
    ("clo-3-1", TEXTBOOK["clo-3-1"], 0, ["lex", "grlex", "grevlex"]),
    ("lagrange", TEXTBOOK["lagrange"], 0, ["lex"]),
    ("fractions", TEXTBOOK["fractions"], 0, ["lex", "grevlex"]),
    ("katsura-4", katsura(4), 32003, ["grevlex"]),
    ("cyclic-4", cyclic(4), 65521, ["lex", "grlex"]),
    ("katsura-3", katsura(3), 2, ["lex", "grevlex"]),
    ("eco-4", eco(4), 3, ["lex", "grevlex"]),
    ("line-and-points", TEXTBOOK["line-and-points"], 0, ["lex", "grevlex"]),
]


def sympy_cases():
    import sympy

    result = []
    for name, (v, g), char, which in SYMPY:
        symbols = sympy.symbols(v)
        polys = [sympy.sympify(x.replace("^", "**"), locals=dict(zip(v, symbols)), rational=True) for x in g]
        for order in which:
            kwargs = {"modulus": char} if char else {}
            basis = sympy.groebner(polys, *symbols, order=order, **kwargs)
            text = [str(p).replace("**", "^").replace(" ", "") for p in basis.exprs]
            result.append(
                [
                    ("case", f"{name} {char} {order}"),
                    ("tool", "sympy"),
                    ("char", char),
                    ("vars", ",".join(v)),
                    ("order", {"grlex": "glex"}.get(order, order)),
                    ("gens", ";".join(g)),
                    ("basis", ";".join(text)),
                ]
            )
    return result


def main():
    import sympy

    version = subprocess.run(["Singular", "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.splitlines()[0]
    version = re.search(r"version (\S+)", version).group(1)
    msolve = subprocess.run(["msolve", "-h"], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    msolve = re.search(r"version (\S+)", msolve).group(1)
    print("# Reference data of the tests of the Gröbner bases, made by groebner_data.py.")
    print(f"# Singular {version} (std with option(redSB), dim, mult, vdim, eliminate, intersect,")
    print(f"# quotient, sat_with_exp), msolve {msolve} (-g 2), SymPy {sympy.__version__} (groebner).")
    all_cases, only_msolve = cases()
    large = ("katsura-5", "cyclic-5", "noon-4")
    for_msolve = [c for c in all_cases if c[0].split()[0] not in large] + only_msolve
    blocks = singular_cases(all_cases) + msolve_cases(for_msolve) + sympy_cases()
    blocks += singular_eliminations() + singular_operations()
    for block in blocks:
        for key, value in block:
            print(key, value)
        print("end")
    print(f"{len(blocks)} cases", file=sys.stderr)


main()
