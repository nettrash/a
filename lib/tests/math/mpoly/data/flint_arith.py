#!/usr/bin/env python3
"""Makes flint_arith.txt, the reference data of the arithmetic of a::math::mpoly, again.

Compiles flint_arith.c against FLINT 3 (headers and library under the prefix given as the first
argument, /opt/homebrew by default) and writes what it prints beside this script.
"""
import pathlib
import subprocess
import sys
import tempfile

here = pathlib.Path(__file__).resolve().parent
prefix = sys.argv[1] if len(sys.argv) > 1 else "/opt/homebrew"
with tempfile.TemporaryDirectory() as tmp:
    exe = pathlib.Path(tmp) / "flint_arith"
    subprocess.run(
        ["cc", "-O1", "-o", str(exe), str(here / "flint_arith.c"),
         f"-I{prefix}/include", f"-L{prefix}/lib", "-lflint", "-lgmp"],
        check=True,
    )
    text = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
(here / "flint_arith.txt").write_text(text)
print(f"{len(text.splitlines())} cases, {len(text)} bytes")
