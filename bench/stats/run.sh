#!/usr/bin/env bash
# The statistics scoreboard (a::math::stats, a::math::random, a::sort::select_nth; issue #57)
# against statrs, the rand crates (rand, rand_distr, rand_xoshiro, rand_pcg), Boost (Math,
# Random, Accumulators), GSL, the C++ standard library, NumPy and SciPy.
#
#   bench/stats/run.sh [-o OUT.tsv] [--quick] [GROUP ...]
#     GROUP: random continuous discrete sampling describe regression tests select scipy
#            (default: all). `scipy` adds the NumPy and SciPy rows of the groups named (of
#            every group when it is the only word).
#     --quick  5 samples a row instead of 21 (a smoke test; not for the record)
#   A run over some groups replaces their rows and keeps the others' of earlier runs in $WORK
#   (merge.py keeps the newest row of each case and reference); SB_THIS_RUN=1 keeps this run's only.
#   SB_NO_BOOST=1 / SB_NO_GSL=1 leave those references out; SB_FILTER=text keeps the cases whose
#   key (group|operation|params) contains the text; PYTHON (default python3).
#
# Three timed passes, one slot each: ours alone with fat LTO (the "ours with fat LTO" notes of
# the distribution functions), then every Rust/C/C++ reference against ours in the default
# release build, then NumPy and SciPy against ours through the cdylib (ctypes). The C/C++
# drivers are built at -O3 -mcpu=native (aarch64) or -march=native (x86_64); Boost and GSL are
# found by pkg-config or in Homebrew's prefix, /usr/local and /usr, and a missing one only loses
# its rows (the build warns). The Python rows need python3 with numpy and scipy; statsmodels adds
# a row to `ols` where it is installed.
# Ubuntu: libgsl-dev libboost-dev pkg-config python3-numpy python3-scipy.
AREA=stats
. "$(cd "$(dirname "$0")/.." && pwd)/common.sh"
RUNS=$WORK/run
mkdir -p "$RUNS"
PY=${PYTHON:-python3}
# tslot SECONDS CMD...: CMD in a timing slot, under a timeout where `timeout` exists
tslot() {
  local t=$1
  shift
  if command -v timeout >/dev/null; then slot timeout "$t" "$@"; else slot "$@"; fi
}

SAMPLES=21
if [ "${1:-}" = --quick ]; then SAMPLES=5; shift; fi
ALL="random continuous discrete sampling describe regression tests select scipy"
SEL=${*:-$ALL}
RUST=""
DO_SCIPY=0
for g in $SEL; do
  case " $ALL " in
    *" $g "*) ;;
    *) echo "bench/$AREA: no group $g (groups: $ALL)" >&2; exit 2 ;;
  esac
  if [ "$g" = scipy ]; then DO_SCIPY=1; else RUST=${RUST:+$RUST,}$g; fi
done
if [ $DO_SCIPY = 1 ] && ! "$PY" -c "import numpy, scipy.stats" 2>/dev/null; then
  echo "bench/$AREA: no numpy or scipy: the NumPy and SciPy rows are left out" >&2
  DO_SCIPY=0
fi
TAG=$(date +%Y%m%d-%H%M%S)

if command -v pkg-config >/dev/null && pkg-config --exists gsl 2>/dev/null; then
  SB_INCLUDE=$(pkg-config --variable=includedir gsl)
  SB_LIBDIR=$(pkg-config --variable=libdir gsl)
  export SB_INCLUDE SB_LIBDIR
fi

(cd "$AREA_DIR" && cargo build --release && cargo build --profile lto)
built
BIN=$CARGO_TARGET_DIR/release/stats-bench
LTO=$CARGO_TARGET_DIR/lto/stats-bench
case $(uname -s) in Darwin) CDY=$CARGO_TARGET_DIR/release/libstbench.dylib ;; *) CDY=$CARGO_TARGET_DIR/release/libstbench.so ;; esac
"$BIN" --list > "$RUNS/cases.txt"

FILTER=()
[ -n "${SB_FILTER:-}" ] && FILTER=(--filter "$SB_FILTER")
if [ -n "$RUST" ]; then
  # the second figure is of the distribution functions only
  FN=""
  for g in continuous discrete; do
    case ",$RUST," in *",$g,"*) FN=${FN:+$FN,}$g ;; esac
  done
  : > "$RUNS/lto_$TAG.txt"
  if [ -n "$FN" ]; then
    echo "== ours with fat LTO: $FN" >&2
    tslot 1800 "$LTO" --group "$FN" ${FILTER[@]+"${FILTER[@]}"} --samples "$SAMPLES" --ours-only > "$RUNS/lto_$TAG.txt" 2> "$RUNS/lto_$TAG.err" || echo "bench/$AREA: the LTO pass failed (see $RUNS/lto_$TAG.err)" >&2
  fi
  echo "== references: $RUST" >&2
  tslot 7200 "$BIN" --group "$RUST" ${FILTER[@]+"${FILTER[@]}"} --samples "$SAMPLES" --lto "$RUNS/lto_$TAG.txt" > "$RUNS/rows_$TAG.tsv" 2> "$RUNS/rows_$TAG.err" || echo "bench/$AREA: the references pass failed (see $RUNS/rows_$TAG.err)" >&2
  grep -h "CHECK FAILED" "$RUNS/rows_$TAG.err" >&2 || true
fi
if [ $DO_SCIPY = 1 ]; then
  echo "== numpy and scipy${RUST:+: $RUST}" >&2
  GROUPS_PY=()
  [ -n "$RUST" ] && GROUPS_PY=(--group "$RUST")
  tslot 7200 "$PY" "$AREA_DIR/scipy_bench.py" "$CDY" ${GROUPS_PY[@]+"${GROUPS_PY[@]}"} ${FILTER[@]+"${FILTER[@]}"} --samples "$SAMPLES" > "$RUNS/rows_${TAG}_scipy.tsv" 2> "$RUNS/rows_${TAG}_scipy.err" || echo "bench/$AREA: the NumPy and SciPy pass failed (see $RUNS/rows_${TAG}_scipy.err)" >&2
  grep -h "CHECK FAILED\|^ERROR" "$RUNS/rows_${TAG}_scipy.err" >&2 || true
fi

# Oldest first: merge.py keeps the last row it reads for each case and reference.
if [ -n "${SB_THIS_RUN:-}" ]; then
  FILES=$(ls -tr "$RUNS"/rows_"$TAG"*.tsv 2>/dev/null || true)
else
  FILES=$(ls -tr "$RUNS"/rows_*.tsv 2>/dev/null || true)
fi
# shellcheck disable=SC2086
"$PY" "$AREA_DIR/merge.py" "$RUNS/cases.txt" $FILES > "$OUT"
echo "bench/$AREA: $(($(wc -l < "$OUT") - 1)) rows in $OUT" >&2
