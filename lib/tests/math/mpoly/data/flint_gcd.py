#!/usr/bin/env python3
"""Makes flint_gcd.txt, the reference data of the greatest common divisors, the resultants and the
square-free factorisation of a::math::mpoly, again.

Compiles flint_gcd.c against FLINT 3 (headers and library under the prefix given as the first
argument, /opt/homebrew by default) and writes what it prints beside this script.
"""
import pathlib
import subprocess
import sys
import tempfile

here = pathlib.Path(__file__).resolve().parent
prefix = sys.argv[1] if len(sys.argv) > 1 else "/opt/homebrew"
with tempfile.TemporaryDirectory() as tmp:
    exe = pathlib.Path(tmp) / "flint_gcd"
    subprocess.run(
        ["cc", "-O1", "-o", str(exe), str(here / "flint_gcd.c"),
         f"-I{prefix}/include", f"-L{prefix}/lib", "-lflint", "-lgmp"],
        check=True,
    )
    text = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
(here / "flint_gcd.txt").write_text(text)
print(f"{len(text.splitlines())} cases, {len(text)} bytes")
