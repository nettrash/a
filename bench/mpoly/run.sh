#!/usr/bin/env bash
# The mpoly scoreboard (a::math::mpoly: polynomials in several variables, their greatest common
# divisors, resultants and square-free factorisations, Groebner bases, their change of order
# and the solving of systems with finitely many solutions; issue #58) against
# FLINT 3 (fmpz_mpoly, fmpq_mpoly, nmod_mpoly, fmpz_mod_mpoly; linked in), msolve and Singular
# (processes) and SymPy (Python).
#
#   bench/mpoly/run.sh [-o OUT.tsv] [--quick] [--long] [GROUP ...]
#     GROUP: arith gcd groebner solve (default: all four)
#     --quick  5 samples a row instead of 21 (3 runs of a tool instead of 9), a time limit of
#              20 s a run instead of 60 (a smoke test; not for the record)
#     --long   the Groebner bases of seconds and minutes too (modulo 65521 Katsura-10 and 11,
#              Cyclic-8, Eco-11 and 12; modulo 2147483647 the next two sizes; over the rationals
#              Katsura-8, Cyclic-7, Eco-10, Noon-7), and the next
#              systems of the group solve (Katsura-7, Eco-8, Cyclic-7, Noon-5)
#   MB_FILTER=text keeps the cases whose key (group|operation|params) contains the text;
#   MB_TIMEOUT=s the seconds one run of anything may take (60); MB_NO_FLINT=1, MB_NO_MSOLVE=1,
#   MB_NO_SINGULAR=1, MB_NO_SYMPY=1 leave a reference out; PYTHON (default python3); LIMIT
#   (7200) the seconds after which a group is cut.
#
# One timed pass a group, in one slot: FLINT alternates with ours sample by sample in the
# process; a run of msolve or Singular is one sample, between samples of ours (Singular by its
# own timer around the computation, msolve by the elapsed time of its process less that of an
# empty run); SymPy is timed in a Python process of its own. Every result is compared with
# ours before it is timed; a reference whose result differs gets no row and the log says
# MISMATCH. FLINT is found by pkg-config or in Homebrew's prefix, /usr/local and /usr; msolve
# and Singular on PATH; a missing one only loses its rows (the build or the run warns).
# macOS: brew install flint singular msolve; python3 -m pip install sympy.
# Ubuntu: libflint-dev singular msolve python3-sympy pkg-config.
AREA=mpoly
. "$(cd "$(dirname "$0")/.." && pwd)/common.sh"
LIMIT=${LIMIT:-7200}
ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --quick) ARGS+=(--samples 5 --ext-samples 3 --timeout "${MB_TIMEOUT:-20}"); shift ;;
    --long) ARGS+=(--long); shift ;;
    *) break ;;
  esac
done
ALL="arith gcd groebner solve"
# (Not GROUPS: bash keeps that name for the user's group ids and ignores an assignment.)
SEL=${*:-$ALL}
for g in $SEL; do
  case " $ALL " in
    *" $g "*) ;;
    *) echo "bench/$AREA: no group $g (groups: $ALL)" >&2; exit 2 ;;
  esac
done
case " ${ARGS[*]-} " in *" --timeout "*) ;; *) [ -n "${MB_TIMEOUT:-}" ] && ARGS+=(--timeout "$MB_TIMEOUT") ;; esac
[ -n "${MB_FILTER:-}" ] && ARGS+=(--filter "$MB_FILTER")
[ -n "${MB_NO_SYMPY:-}" ] && ARGS+=(--no-sympy)

if command -v pkg-config >/dev/null && pkg-config --exists flint 2>/dev/null; then
  MB_INCLUDE=$(pkg-config --variable=includedir flint)
  MB_LIBDIR=$(pkg-config --variable=libdir flint)
  export MB_INCLUDE MB_LIBDIR
fi

(cd "$AREA_DIR" && cargo build --release)
built
BIN=$CARGO_TARGET_DIR/release/mpoly-bench
# The files given to msolve, Singular and Python, and what they answer.
export MB_WORK=$WORK/tools MB_SCRIPTS=$AREA_DIR
mkdir -p "$MB_WORK"

run() {
  if command -v timeout > /dev/null; then slot timeout "$LIMIT" "$@"; else slot "$@"; fi
}

header > "$OUT.tmp"
for g in $SEL; do
  echo "== $g $(date '+%H:%M:%S')" >&2
  part=$WORK/$g.tsv
  rm -f "$part"
  if ! run "$BIN" --group "$g" ${ARGS[@]+"${ARGS[@]}"} > "$part" 2> "$WORK/$g.log"; then
    echo "bench/$AREA: group $g failed or timed out (see $WORK/$g.log)" >&2
  fi
  if [ -f "$part" ]; then cat "$part" >> "$OUT.tmp"; fi
  grep -h "^MISMATCH\|^FAILED\|^mpoly-bench:" "$WORK/$g.log" >&2 || true
done
mv "$OUT.tmp" "$OUT"
echo "bench/$AREA: $(($(wc -l < "$OUT") - 1)) rows in $OUT" >&2
