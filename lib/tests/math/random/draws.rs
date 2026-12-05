//! The draws built on a generator: floats, integers in a range, bytes, shuffles and samples.

use a::math::random::{Pcg64, Philox4x32, Rng, SplitMix64, Xoshiro256};

/// `2^−53` and `2^−24`, the grids of the floats.
const E53: f64 = 1.0 / (1u64 << 53) as f64;
const E24: f32 = 1.0 / (1u32 << 24) as f32;

/// A generator that gives the words of a list, then zeros.
struct Fixed(Vec<u64>, usize);

impl Fixed {
    fn new(words: &[u64]) -> Self {
        Self(words.to_vec(), 0)
    }
}

impl Rng for Fixed {
    fn next_u64(&mut self) -> u64 {
        let word = self.0.get(self.1).copied().unwrap_or(0);
        self.1 += 1;
        word
    }
}

/// Pearson's χ² of counts against equal expectations.
fn chi_squared(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    let expected = total as f64 / counts.len() as f64;
    counts
        .iter()
        .map(|c| (*c as f64 - expected).powi(2) / expected)
        .sum()
}

#[test]
fn floats_are_on_their_grids_and_reach_their_ends() {
    let mut zero = Fixed::new(&[0, 0, 0, 0]);
    assert_eq!(zero.f64(), 0.0);
    assert_eq!(zero.f32(), 0.0);
    assert_eq!(zero.open_f64(), E53);
    assert_eq!(zero.open_f32(), E24);
    let mut ones = Fixed::new(&[u64::MAX; 4]);
    assert_eq!(ones.f64(), 1.0 - E53);
    assert_eq!(ones.f32(), 1.0 - E24);
    assert_eq!(ones.open_f64(), 1.0 - E53);
    assert_eq!(ones.open_f32(), 1.0 - E24);
    // The low bits of a word do not reach the float.
    assert_eq!(Fixed::new(&[(1 << 11) - 1]).f64(), 0.0);
    assert_eq!(Fixed::new(&[1 << 11]).f64(), E53);
    let mut rng = Xoshiro256::new(1);
    for _ in 0..10_000 {
        let x = rng.f64();
        assert!((0.0..1.0).contains(&x) && (x * (1.0 / E53)).fract() == 0.0);
        let y = rng.f32();
        assert!((0.0..1.0).contains(&y) && (y * (1.0 / E24)).fract() == 0.0);
        let u = rng.open_f64();
        assert!(u > 0.0 && u < 1.0);
        let v = rng.open_f32();
        assert!(v > 0.0 && v < 1.0);
    }
}

#[test]
fn floats_are_uniform() {
    let mut rng = Xoshiro256::new(2);
    let n = 1_000_000;
    let mut cells = [[0u64; 64]; 4];
    let mut sums = [0.0f64; 4];
    for _ in 0..n {
        let draws = [
            rng.f64(),
            rng.f32() as f64,
            rng.open_f64(),
            rng.open_f32() as f64,
        ];
        for (k, x) in draws.into_iter().enumerate() {
            cells[k][(x * 64.0) as usize] += 1;
            sums[k] += x;
        }
    }
    for k in 0..4 {
        // 63 degrees of freedom: 110 is past the 99.98th percentile.
        assert!(
            chi_squared(&cells[k]) < 110.0,
            "{k}: {}",
            chi_squared(&cells[k])
        );
        // The mean of n uniforms has the deviation 1/√(12n) = 2.9e-4.
        assert!((sums[k] / n as f64 - 0.5).abs() < 1.2e-3, "{k}");
    }
}

#[test]
fn the_coin_is_fair() {
    assert!(!Fixed::new(&[u64::MAX >> 1]).bool());
    assert!(Fixed::new(&[1 << 63]).bool());
    let mut rng = Pcg64::new(3);
    let heads = (0..1_000_000).filter(|_| rng.bool()).count() as f64;
    // The deviation is 500.
    assert!((heads - 500_000.0).abs() < 2_500.0);
}

#[test]
fn below_is_the_high_word_of_the_product() {
    // 2^64 mod 10 = 6: a low word below 6 is in the part that would favour some values.
    // 2^63 · 10 = 5 · 2^64 has the low word 0, so the word is drawn again; 3 · 2^62 · 10 =
    // 7 · 2^64 + 2^63 is kept.
    let mut rng = Fixed::new(&[1 << 63, 3 << 62]);
    assert_eq!(rng.below(10), 7);
    assert_eq!(rng.1, 2);
    // The low word 4 is drawn again, and the low word 6, at the threshold, is kept.
    let rejected = ((1u128 << 64) + 4) / 10;
    let kept = ((4u128 << 64) + 6) / 10;
    assert_eq!(((rejected * 10) as u64, (kept * 10) as u64), (4, 6));
    let mut rng = Fixed::new(&[rejected as u64, kept as u64]);
    assert_eq!(rng.below(10), 4);
    assert_eq!(rng.1, 2);
    let mut rng = Fixed::new(&[kept as u64]);
    assert_eq!(rng.below(10), 4);
    assert_eq!(rng.1, 1);
    // n = 0 draws nothing; n = 1 is 0; a power of two never draws twice.
    let mut rng = Fixed::new(&[u64::MAX, u64::MAX]);
    assert_eq!(rng.below(0), 0);
    assert_eq!(rng.1, 0);
    assert_eq!(rng.below(1), 0);
    assert_eq!(rng.below(1 << 40), (1 << 40) - 1);
    assert_eq!(rng.1, 2);
    // The whole range.
    assert_eq!(Fixed::new(&[u64::MAX]).below(u64::MAX), u64::MAX - 1);
    // Its threshold is 1: the low word 0 is drawn again.
    assert_eq!(Fixed::new(&[0, 1 << 63]).below(u64::MAX), (1 << 63) - 1);
}

#[test]
fn below_is_uniform() {
    let mut rng = Xoshiro256::new(4);
    for n in [2u64, 3, 6, 7, 10, 100, 1000] {
        let mut counts = vec![0u64; n as usize];
        let draws = 200 * n.max(500);
        for _ in 0..draws {
            let v = rng.below(n);
            assert!(v < n);
            counts[v as usize] += 1;
        }
        // The χ² of n − 1 degrees of freedom has the mean n − 1 and the deviation √(2(n − 1)).
        let dof = (n - 1) as f64;
        let chi = chi_squared(&counts);
        assert!(chi < dof + 5.0 * (2.0 * dof).sqrt() + 5.0, "{n}: {chi}");
    }
    // A range that is 3/4 of the words: a remainder would give the low third twice the weight.
    let n = 3u64 << 62;
    let low = (0..200_000).filter(|_| rng.below(n) < n / 3).count() as f64;
    assert!((low - 200_000.0 / 3.0).abs() < 1_100.0, "{low}");
}

#[test]
fn between_covers_both_ends_in_either_order() {
    let mut rng = Xoshiro256::new(5);
    for (lo, hi) in [
        (-3i64, 3),
        (3, -3),
        (0, 1),
        (i64::MIN, i64::MIN + 2),
        (i64::MAX - 2, i64::MAX),
    ] {
        let (a, b) = (lo.min(hi), lo.max(hi));
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..500 {
            let v = rng.between(lo, hi);
            assert!(a <= v && v <= b);
            seen.insert(v);
        }
        assert_eq!(seen.len() as i128, b as i128 - a as i128 + 1);
    }
    assert_eq!(rng.between(8, 8), 8);
    // The whole of i64 is a word as it comes.
    assert_eq!(Fixed::new(&[u64::MAX]).between(i64::MIN, i64::MAX), -1);
    assert_eq!(Fixed::new(&[5]).between(i64::MAX, i64::MIN), 5);
    // One short of the whole.
    let v = Xoshiro256::new(6).between(i64::MIN, i64::MAX - 1);
    assert!(v < i64::MAX);
}

#[test]
fn fill_bytes_is_the_words_in_little_endian() {
    for len in 0..=33 {
        let mut bytes = vec![0xaau8; len];
        Xoshiro256::new(7).fill_bytes(&mut bytes);
        let mut rng = Xoshiro256::new(7);
        let expected: Vec<u8> = (0..len.div_ceil(8))
            .flat_map(|_| rng.next_u64().to_le_bytes())
            .collect();
        assert_eq!(bytes, expected[..len]);
    }
}

#[test]
fn a_borrowed_generator_is_a_generator() {
    fn draw<R: Rng>(mut rng: R) -> (u64, u32) {
        (rng.next_u64(), rng.next_u32())
    }
    let mut rng = Philox4x32::new(8);
    let got = draw(&mut rng);
    let mut again = Philox4x32::new(8);
    assert_eq!(got, (again.next_u64(), again.next_u32()));
    // The borrow moved the generator itself, and kept its own 32-bit words.
    assert_eq!(rng, again);
    // Through a trait object too.
    let mut boxed: Box<dyn Rng> = Box::new(SplitMix64::new(1234567));
    assert_eq!(boxed.next_u64(), 6457827717110365317);
    assert!(boxed.below(5) < 5);
    assert!(boxed.f64() < 1.0);
}

#[test]
fn shuffle_gives_every_order_equally() {
    let mut rng = Xoshiro256::new(9);
    let mut counts = std::collections::BTreeMap::new();
    let n = 240_000;
    for _ in 0..n {
        let mut v = [0u8, 1, 2, 3];
        rng.shuffle(&mut v);
        *counts.entry(v).or_insert(0u64) += 1;
    }
    assert_eq!(counts.len(), 24);
    let counts: Vec<u64> = counts.into_values().collect();
    // 23 degrees of freedom: 60 is past the 99.99th percentile.
    assert!(chi_squared(&counts) < 60.0, "{}", chi_squared(&counts));
    // Nothing to do, and nothing drawn, for 0 or 1 items.
    let mut fixed = Fixed::new(&[]);
    fixed.shuffle::<u8>(&mut []);
    fixed.shuffle(&mut [1]);
    assert_eq!(fixed.1, 0);
    let mut long: Vec<u32> = (0..1000).collect();
    rng.shuffle(&mut long);
    assert_ne!(long, (0..1000).collect::<Vec<_>>());
    long.sort();
    assert_eq!(long, (0..1000).collect::<Vec<_>>());
}

#[test]
fn sample_is_the_head_of_a_shuffle() {
    // The first k places of the same shuffle done in full, on a list.
    for seed in 0..50 {
        for (n, k) in [
            (10usize, 0usize),
            (10, 1),
            (10, 4),
            (10, 10),
            (10, 25),
            (1, 1),
            (0, 3),
            (500, 37),
        ] {
            let got = Xoshiro256::new(seed).sample(n, k);
            let mut rng = Xoshiro256::new(seed);
            let mut all: Vec<usize> = (0..n).collect();
            let k = k.min(n);
            for i in 0..k {
                let j = i + rng.below((n - i) as u64) as usize;
                all.swap(i, j);
            }
            assert_eq!(got, all[..k]);
            let mut distinct = got.clone();
            distinct.sort();
            distinct.dedup();
            assert_eq!(distinct.len(), k);
        }
    }
}

#[test]
fn sample_gives_every_ordered_choice_equally() {
    let mut rng = Pcg64::new(10);
    let mut counts = std::collections::BTreeMap::new();
    for _ in 0..200_000 {
        let s = rng.sample(5, 2);
        *counts.entry((s[0], s[1])).or_insert(0u64) += 1;
    }
    assert_eq!(counts.len(), 20);
    let counts: Vec<u64> = counts.into_values().collect();
    // 19 degrees of freedom: 55 is past the 99.99th percentile.
    assert!(chi_squared(&counts) < 55.0, "{}", chi_squared(&counts));
    // A huge range costs k places.
    let s = rng.sample(usize::MAX, 1000);
    let mut distinct = s.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 1000);
}
