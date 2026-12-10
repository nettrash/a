[A](../../../README.md) › [Math](../../../README.md#math)

# Random numbers

`a::math::random` has seeded pseudorandom generators behind one trait, and the uniform draws built on it. They are for simulation, sampling and tests: **none of them is for cryptography**. The output of each follows from a little of its earlier output, and a 64-bit seed can be searched.

- `Rng` is the trait of a generator. Its one required method is `next_u64`; `next_u32` and `fill_bytes` have defaults a generator may replace. Everything below is a provided method, so it holds for a generator of the caller's own, and `&mut R` and `Box<dyn Rng>` are generators too.
- `SplitMix64::new(seed)`: 64 bits of state, period `2⁶⁴`. It turns a seed into the state of the others.
- `Xoshiro256::new(seed)`: xoshiro256**, 256 bits of state, period `2²⁵⁶ − 1`. `jump()` moves `2¹²⁸` steps ahead and `long_jump()` `2¹⁹²`, for streams that do not overlap; `from_state` and `state` save and restore it. The default choice, and the generator of `monte_carlo` in [`a::math::numerics`](numerics.md).
- `Pcg64::new(seed)`: PCG XSL RR 128/64, NumPy's `PCG64`. 128 bits of state, period `2¹²⁸`, `2¹²⁷` streams. `from_state(state, stream)` is PCG's own seeding, `advance(delta)` moves any distance ahead (or back, by `delta.wrapping_neg()`), `raw` and `from_raw` exchange the state with NumPy's.
- `Philox4x32::new(seed)`: Philox4x32-10, counter-based. `block(key, counter)` is the block of four 32-bit words at a 128-bit counter, with no state; `with_stream(seed, stream)` is one of `2⁶⁴` streams, and `seek(counter)` moves to any block.
- Floats: `f64()` in `[0, 1)` on the grid of `2⁻⁵³`, `f32()` on that of `2⁻²⁴`; `open_f64()` and `open_f32()` in the open `(0, 1)`, for a logarithm or a quantile.
- Integers: `below(n)` in `[0, n)` and `between(lo, hi)` with both ends included, without the bias of a remainder; `bool()`; `fill_bytes(&mut [u8])`.
- `shuffle(&mut [T])`, every order equally likely, and `sample(n, k)`, `k` distinct indices below `n` in random order, in memory for `k` indices whatever `n` is.

## Examples

```rust
use a::math::random::{Pcg64, Philox4x32, Rng, Xoshiro256};

let mut rng = Xoshiro256::new(42);
let x = rng.f64();
assert!((0.0..1.0).contains(&x));
assert!((1..=6).contains(&rng.between(1, 6)));
assert!(rng.below(10) < 10);

// An exponential variate: the open interval keeps the logarithm finite.
let e = -rng.open_f64().ln();
assert!(e > 0.0 && e.is_finite());

// A shuffle, and five distinct indices out of a billion.
let mut deck: Vec<u32> = (0..52).collect();
rng.shuffle(&mut deck);
let picked = rng.sample(1_000_000_000, 5);
assert_eq!(picked.len(), 5);

// The same seed gives the same stream, on every platform.
assert_eq!(Xoshiro256::new(42).f64(), x);

// Streams for parallel workers: a jump of 2^128 steps, a PCG stream, a Philox stream.
let mut worker = rng.clone();
worker.jump();
let mut pcg = Pcg64::from_state(42, 54);
assert_eq!(pcg.next_u64(), 0x86b1da1d72062b68); // NumPy's PCG64 from the same state
let mut philox = Philox4x32::with_stream(7, 3);
assert_eq!(philox.counter(), 3u128 << 64);
let _ = (worker.next_u64(), philox.next_u64());

// Any function of a generator takes them all.
fn mean<R: Rng>(mut rng: R, n: usize) -> f64 {
    (0..n).map(|_| rng.f64()).sum::<f64>() / n as f64
}
assert!((mean(&mut pcg, 10_000) - 0.5).abs() < 0.02);
assert!((mean(Philox4x32::new(1), 10_000) - 0.5).abs() < 0.02);
```

## The generators

| Generator | State | Period | Streams | Reference |
| --- | --- | --- | --- | --- |
| `SplitMix64` | 64 bits | `2⁶⁴` | — | Steele, Lea and Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014, in Vigna's constants |
| `Xoshiro256` | 256 bits | `2²⁵⁶ − 1` | `2¹²⁸` by `jump`, of `2¹²⁸` words each | Blackman and Vigna, "Scrambled linear pseudorandom number generators", ACM TOMS 47, 2021 |
| `Pcg64` | 128 bits and the increment | `2¹²⁸` | `2¹²⁷`, one for each odd increment | O'Neill, "PCG: a family of simple fast space-efficient statistically good algorithms for random number generation", 2014 |
| `Philox4x32` | a 64-bit key and a 128-bit counter | `2¹²⁸` blocks of 128 bits | `2⁶⁴` of `2⁶⁴` blocks by `with_stream` | Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC 2011 |

**Seeding.** `Xoshiro256::new` and `Pcg64::new` take their state from the next four words of SplitMix64 from the seed, as the authors of xoshiro recommend: a generator seeded with small or similar integers directly starts with correlated streams, and SplitMix64, whose output is a bijection of a counter, gives states with nothing in common. `Philox4x32::new` needs no such step: its key is the seed, and the rounds mix it.

**xoshiro256\*\*.** The state moves by a linear map over GF(2) (xors, shifts and a rotation), and the output is a scrambled word of it, `rotl(s₁ · 5, 7) · 9`, which removes the linear dependencies that the plain state shows in its low bits. The jumps apply the polynomial `x^(2^128)` (or `x^(2^192)`) modulo the map's characteristic polynomial: the new state is the sum of the states at the steps of the polynomial's set bits, 256 steps in all. The all-zero state is the one the map never leaves, and `from_state` refuses it.

**PCG64.** The state is a 128-bit linear congruential generator, `s ← s · M + c`; the output folds its two halves by xor and rotates the result by the state's top six bits, the bits of an LCG that are best. An LCG's `n`-th step is itself an affine map, found by squaring: `advance` does at most 128 multiplications (Brown, "Random number generation with arbitrary strides", 1994).

**Philox4x32-10.** A block is ten rounds of a keyed bijection of the counter's four words: two 32 × 32 → 64-bit products, whose high halves are xored with the other two words and the key, and a permutation of the words; the key grows by a Weyl constant between rounds. Nothing is carried from block to block, so a worker that knows its key and its range of counters needs nothing from the others. A 64-bit word is two consecutive 32-bit words of the stream, the first one the low half.

## The draws

**Floats.** `f64()` is the 53 high bits of a word times `2⁻⁵³`, and `f32()` the 24 high bits of a 32-bit word times `2⁻²⁴`: both conversions are exact, so every value of the grid is equally likely and 1 is never reached. `open_f64()` is the 52 high bits and half a unit more, times `2⁻⁵²`, from `2⁻⁵³` to `1 − 2⁻⁵³`: with 53 bits the half unit would round, and could give 1.

**Integers.** `below(n)` is Lemire's method ("Fast random integer generation in an interval", ACM TOMACS 29, 2019): the high word of the 128-bit product of a random word and `n`. The `2⁶⁴` words do not divide evenly among `n` values, and the words whose product has a low word below `2⁶⁴ mod n` are the excess; a word is drawn again when it is one of them. One multiplication does for most draws, and the remainder that finds `2⁶⁴ mod n` is computed only when the low word is below `n`. `between(lo, hi)` is `lo + below(hi − lo + 1)`, and a plain word when the range is all of `i64`.

**Shuffles and samples.** `shuffle` is Fisher and Yates' in Durstenfeld's form, `len − 1` draws. `sample(n, k)` is the first `k` steps of the same shuffle of `0..n`, with the places that no longer hold their own index kept in a map, so it costs `k` draws and `k` entries for any `n`, and gives every ordered choice of `k` distinct indices with equal probability.

## Reproducibility

The same seed gives the same stream, the same floats and the same shuffles on every platform and in every build: the generators and the draws use wrapping integer arithmetic, shifts, and conversions of integers to floats that are exact, and no float operation whose rounding could differ. The tests pin the first words of each generator's seed 42, so a change that would move a caller's seeded results cannot pass unseen.

`usize` is the one platform difference a caller sees: `sample` and `shuffle` draw `below` of a length, and lengths past `2³²` exist only on 64-bit targets. For the same lengths the results are the same.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| `SplitMix64`, `Xoshiro256` | the authors' C code | the first words of the reference states; the seeding of `Xoshiro256::new` as four SplitMix64 words |
| `Xoshiro256::jump`, `long_jump` | the powers `2¹²⁸` and `2¹⁹²` of the 256 × 256 transition matrix over GF(2), computed apart in Python | the states after each jump from `[1, 2, 3, 4]`; a jump and a step commute |
| `Pcg64` | NumPy 2.3's `PCG64`, its raw state set to that of PCG's seeding | the raw state and the first words of three seedings; `advance` by `10³⁰` and by `2¹²⁸ − 5`, as NumPy's; 1,000 steps against `advance(1000)` and back |
| `Philox4x32` | the known-answer file of Random123 | the three Philox4x32-10 vectors; the stream as the blocks in order; `seek`, streams, and the counter's wrap at `2¹²⁸` |
| Floats | — | the ends and grids of the four draws; χ² over 64 cells and the mean of 10⁶ draws of each |
| `below`, `between` | — | kept and rejected words at the threshold by a generator of fixed words; χ² for seven ranges; a range of ¾ of the words, where a remainder is biased 2 to 1; both ends in either order, at the ends of `i64` |
| `shuffle`, `sample` | — | χ² over the 24 orders of four items and over the 20 ordered pairs of five; `sample` against the head of the full shuffle for 50 seeds |

The statistical tests have fixed seeds, so they are deterministic; their bounds are past the 99.98th percentile of the statistic.

The speed of the generators and the draws is measured with the rest of the statistics (issue #57), against `rand`'s generators and NumPy's.
