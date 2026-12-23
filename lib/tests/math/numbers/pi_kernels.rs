//! The kernels of the hard leaves of `prime_pi` (NEON on aarch64, SSE2 and `popcnt` on x86_64)
//! against the portable ones and against the definitions, on random and edge inputs.

use a::math::numbers::pi_kernels_testing as k;

/// A generator of 64 bits a step.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn sums_before_the_blocks_agree_with_the_definition() {
    let mut st = 0x9E37_79B9_7F4A_7C15;
    // Lengths on both sides of the steps of eight blocks a quarter, and counts up to the largest
    // a block holds, 512.
    for len in (0..=40).map(|q| 4 * q).chain([256, 260, 1020, 4096]) {
        for shape in 0..3 {
            let blocks: Vec<u16> = (0..len)
                .map(|_| match shape {
                    0 => (next(&mut st) % 513) as u16,
                    1 => 512,
                    _ => 0,
                })
                .collect();
            let mut want = vec![0u32; len];
            let mut sum = 0u32;
            for (w, &b) in want.iter_mut().zip(&blocks) {
                *w = sum;
                sum += u32::from(b);
            }
            for portable in [false, true] {
                let mut got = vec![u32::MAX; len];
                if portable {
                    k::prefix::<true>(&mut got, &blocks);
                } else {
                    k::prefix::<false>(&mut got, &blocks);
                }
                assert_eq!(got, want, "len {len} shape {shape} portable {portable}");
            }
        }
    }
}

#[test]
fn leaves_gathered_agree_with_the_definition() {
    let mut st = 0xD1B5_4A32_D192_ED03;
    for len in (0..=33).chain([63, 64, 65, 127, 128, 255, 256]) {
        // Thresholds at the ends of the range and across the sign bit, which SSE2 compares by.
        for prime in [
            0u16, 1, 2, 255, 256, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF,
        ] {
            for shape in 0..4 {
                let chunk: Vec<u16> = (0..len)
                    .map(|_| match shape {
                        0 => next(&mut st) as u16,
                        // About the threshold.
                        1 => prime
                            .wrapping_add((next(&mut st) % 5) as u16)
                            .wrapping_sub(2),
                        2 => u16::MAX,
                        _ => 0,
                    })
                    .collect();
                let want: Vec<u16> = (0..len as u16)
                    .filter(|&i| chunk[usize::from(i)] > prime)
                    .collect();
                assert_eq!(
                    k::gather::<false>(&chunk, prime),
                    want,
                    "len {len} prime {prime}"
                );
                assert_eq!(
                    k::gather::<true>(&chunk, prime),
                    want,
                    "len {len} prime {prime}"
                );
            }
        }
    }
}

#[test]
fn bits_up_to_a_number_agree_with_the_definition() {
    // For each multiple of 240 a word of 64 bits, a bit for each of the 64 numbers prime to 30
    // in the 240 from it. The definition here: the bits of the words before the word of `stop`,
    // and those of that word up to `stop`, which the kernels of both kinds must agree on; the
    // count within the word is taken from the portable kernel on a segment of that word alone,
    // and checked to grow by at most a bit from one `stop` to the next and to end at the word's.
    let mut st = 0xA076_1D64_78BD_642F;
    for blocks in [1usize, 2, 3, 9, 17] {
        for shape in 0..3 {
            let words: Vec<[u8; 8]> = (0..blocks * k::BLOCK_WORDS)
                .map(|_| match shape {
                    0 => next(&mut st).to_le_bytes(),
                    1 => [0xFF; 8],
                    _ => [0; 8],
                })
                .collect();
            let counts: Vec<u16> = words
                .chunks(k::BLOCK_WORDS)
                .map(|b| {
                    b.iter()
                        .map(|w| u64::from_le_bytes(*w).count_ones() as u16)
                        .sum()
                })
                .collect();
            let mut before = vec![0u32; blocks];
            let mut sum = 0u32;
            for (b, &c) in before.iter_mut().zip(&counts) {
                *b = sum;
                sum += u32::from(c);
            }
            let mut words_before = 0u64;
            for (w, word) in words.iter().enumerate() {
                let ones = u64::from(u64::from_le_bytes(*word).count_ones());
                let mut last = 0u64;
                for r in 0..240u64 {
                    let stop = 240 * w as u64 + r;
                    let got = k::rank::<false>(&words, &before, &counts, stop);
                    let portable = k::rank::<true>(&words, &before, &counts, stop);
                    assert_eq!(got.0, got.1, "blocks {blocks} stop {stop}");
                    assert_eq!(got, portable, "blocks {blocks} stop {stop}");
                    let within = got.0 - words_before;
                    assert!(within >= last && within <= last + 1 && within <= ones);
                    last = within;
                }
                // 239 is prime to 30: the last bit of the word.
                assert_eq!(last, ones, "blocks {blocks} word {w}");
                words_before += ones;
            }
        }
    }
}
