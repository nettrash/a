//! The pages under `docs/` describe each algorithm, with examples. Including them here, in
//! doctest builds only, makes `cargo test` compile and run those examples, so the pages cannot
//! fall behind the code. The pages are packaged with the crate, so this also works in a
//! published copy.
//!
//! A new page needs a line here, behind the features of the sections its examples use.

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/default.md")]
struct SortingDefault;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/bubble.md")]
struct SortingBubble;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/select.md")]
struct SortingSelect;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/selection.md")]
struct SortingSelection;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/insertion.md")]
struct SortingInsertion;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/cocktail_shaker.md")]
struct SortingCocktailShaker;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/gnome.md")]
struct SortingGnome;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/comb.md")]
struct SortingComb;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/merge.md")]
struct SortingMerge;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/quick.md")]
struct SortingQuick;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/heap.md")]
struct SortingHeap;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/tim.md")]
struct SortingTim;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/intro.md")]
struct SortingIntro;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/shell.md")]
struct SortingShell;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/drift.md")]
struct SortingDrift;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/counting.md")]
struct SortingCounting;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/radix.md")]
struct SortingRadix;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/bucket.md")]
struct SortingBucket;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/pigeonhole.md")]
struct SortingPigeonhole;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/tree.md")]
struct SortingTree;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/cycle.md")]
struct SortingCycle;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/bitonic.md")]
struct SortingBitonic;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/odd_even.md")]
struct SortingOddEven;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/stooge.md")]
struct SortingStooge;

#[cfg(feature = "sort")]
#[doc = include_str!("../docs/sorting/sleep.md")]
struct SortingSleep;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/numbers.md")]
struct MathNumbers;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/traits.md")]
struct MathTraits;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/add.md")]
struct MathAdd;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/sub.md")]
struct MathSub;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/mul.md")]
struct MathMul;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/div.md")]
struct MathDiv;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/radix.md")]
struct MathRadix;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/shift.md")]
struct MathShift;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/bits.md")]
struct MathBits;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/gcd.md")]
struct MathGcd;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/root.md")]
struct MathRoot;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/factorial.md")]
struct MathFactorial;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/pow.md")]
struct MathPow;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/prime.md")]
struct MathPrime;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/sieve.md")]
struct MathSieve;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/factor.md")]
struct MathFactor;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/siqs.md")]
struct MathSiqs;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/sequences.md")]
struct MathSequences;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/quadratic.md")]
struct MathQuadratic;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/arith.md")]
struct MathArith;

#[cfg(feature = "numbers")]
#[doc = include_str!("../docs/math/modular.md")]
struct MathModular;

#[cfg(feature = "ec")]
#[doc = include_str!("../docs/math/ec.md")]
struct MathEc;

#[doc = include_str!("../docs/math/complex.md")]
struct MathComplex;

#[cfg(all(feature = "float", feature = "poly"))]
#[doc = include_str!("../docs/math/poly.md")]
struct MathPoly;

#[cfg(feature = "mpoly")]
#[doc = include_str!("../docs/math/mpoly.md")]
struct MathMpoly;

#[cfg(feature = "mpoly")]
#[doc = include_str!("../docs/math/mpoly_arith.md")]
struct MathMpolyArith;

#[cfg(feature = "mpoly")]
#[doc = include_str!("../docs/math/mpoly_gcd.md")]
struct MathMpolyGcd;

#[cfg(feature = "mpoly")]
#[doc = include_str!("../docs/math/mpoly_groebner.md")]
struct MathMpolyGroebner;

#[cfg(feature = "mpoly")]
#[doc = include_str!("../docs/math/mpoly_f4.md")]
struct MathMpolyF4;

#[cfg(all(feature = "float", feature = "mpoly"))]
#[doc = include_str!("../docs/math/mpoly_solve.md")]
struct MathMpolySolve;

#[cfg(feature = "fft")]
#[doc = include_str!("../docs/math/fft.md")]
struct MathFft;

#[cfg(feature = "special")]
#[doc = include_str!("../docs/math/special.md")]
struct MathSpecial;

#[cfg(all(feature = "matrix", feature = "rational"))]
#[doc = include_str!("../docs/math/rational.md")]
struct MathRational;

#[cfg(all(feature = "float", feature = "matrix"))]
#[doc = include_str!("../docs/math/float.md")]
struct MathFloat;

#[cfg(all(feature = "matrix", feature = "rational"))]
#[doc = include_str!("../docs/math/matrix.md")]
struct MathMatrix;

#[cfg(feature = "lattice")]
#[doc = include_str!("../docs/math/lattice.md")]
struct MathLattice;

#[cfg(all(feature = "field", feature = "matrix"))]
#[doc = include_str!("../docs/math/field.md")]
struct MathField;

#[cfg(feature = "pairing")]
#[doc = include_str!("../docs/math/pairing.md")]
struct MathPairing;

#[cfg(feature = "hash")]
#[doc = include_str!("../docs/hash/sha2.md")]
struct HashSha2;

#[cfg(feature = "dual")]
#[doc = include_str!("../docs/math/numerics.md")]
struct MathNumerics;

#[cfg(feature = "sparse")]
#[doc = include_str!("../docs/math/sparse.md")]
struct MathSparse;

#[cfg(all(feature = "matrix", feature = "quaternion"))]
#[doc = include_str!("../docs/math/quaternion.md")]
struct MathQuaternion;

#[cfg(feature = "random")]
#[doc = include_str!("../docs/math/random.md")]
struct MathRandom;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats.md")]
struct MathStats;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_continuous.md")]
struct MathStatsContinuous;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_gamma_beta.md")]
struct MathStatsGammaBeta;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_discrete.md")]
struct MathStatsDiscrete;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_describe.md")]
struct MathStatsDescribe;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_sampling_continuous.md")]
struct MathStatsSamplingContinuous;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_sampling_discrete.md")]
struct MathStatsSamplingDiscrete;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_regression.md")]
struct MathStatsRegression;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_intervals.md")]
struct MathStatsIntervals;

#[cfg(feature = "stats")]
#[doc = include_str!("../docs/math/stats_tests.md")]
struct MathStatsTests;

#[cfg(feature = "dual")]
#[doc = include_str!("../docs/math/dual.md")]
struct MathDual;

#[cfg(feature = "uint")]
#[doc = include_str!("../docs/math/uint.md")]
struct MathUint;
