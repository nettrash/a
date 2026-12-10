#!/usr/bin/env bash
# Where the methods of `Number`'s products and divisions cross on this machine: the thresholds
# between them are constants of the crate (KARATSUBA_MUL, TOOM3_MUL, FFT_MUL, DC_DIV, MU_DIV, ...),
# and this builds the white-box probe of bench/numbers with `--cfg a_tune`, which reads them as
# values instead, and times each method against the one below it size by size
# (bench/numbers/wb/src/tune.rs says how).
#
#   bench/tune/run.sh [THRESHOLD ...]        default: every threshold, from the shortest operands up
#   TUNE_SAMPLES (15)  TUNE_PASSES (2)
#
# It is not a scoreboard (bench/run_all.sh leaves it out): a row is the method above a threshold
# (ours_ns) against the method below it (ref_ns) at one size. Each pass leaves
# $BENCH_WORK/tune/tune-<pass>.tsv and the crossovers it kept in picks-<pass>.txt. A threshold is
# changed in the crate's source, by hand, from the rows of the machines it is to suit.
# With no threshold named it first leaves $BENCH_WORK/tune/inverse.tsv: the inverse of a word, the
# crate's against one with its small quotients by subtractions, on fresh inputs and on repeated ones.
# GMP is linked by the probe's other half (Ubuntu: libgmp-dev).
set -euo pipefail
BENCH_ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${BENCH_WORK:-$BENCH_ROOT/work}/tune
# Its own build directory: the flag changes every object of the crate.
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$BENCH_ROOT/target}/tune
export RUSTFLAGS="${RUSTFLAGS:-} --cfg a_tune"
mkdir -p "$WORK"
cargo build --release --manifest-path "$BENCH_ROOT/numbers/wb/Cargo.toml"
BIN=$CARGO_TARGET_DIR/release/numbers-wb
[ -n "${BENCH_BUILD_ONLY:-}" ] && exit 0
only=$(IFS=,; echo "$*")
if [ -z "$only" ]; then
  # The inverse of a word on inputs it has not seen and on repeated ones (wb/src/inverse.rs): a
  # few seconds, and as much a matter of the processor as the thresholds are.
  {
    printf 'area\tgroup\toperation\tparams\tours_ns\treference\tref_ns\tratio\tnotes\n'
    "$BIN" inverse 9
  } > "$WORK/inverse.tsv"
fi
for pass in $(seq 1 "${TUNE_PASSES:-2}"); do
  echo "== pass $pass" >&2
  {
    printf 'area\tgroup\toperation\tparams\tours_ns\treference\tref_ns\tratio\tnotes\n'
    NUMBERS_FILTER=$only "$BIN" tune "${TUNE_SAMPLES:-15}" 2> >(tee "$WORK/picks-$pass.txt" >&2)
  } > "$WORK/tune-$pass.tsv"
done
echo "bench/tune: rows in $WORK/tune-*.tsv, crossovers in $WORK/picks-*.txt" >&2
