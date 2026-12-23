//! The kernels of the quadratic sieve (NEON on aarch64, SSE2 on x86_64) against the portable ones
//! and against the definitions, on random and edge inputs.

use a::math::numbers::factor::siqs_kernels_testing as k;

/// A generator of 64 bits a step.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn roots_hit_agree_with_the_portable_kernels_and_hold_every_true_hit() {
    let mut st = 0x2545_F491_4F6C_DD1D;
    // Lengths on both sides of the steps of eight and sixteen primes, and past the 128 steps
    // after which the sums of the logarithms are added up.
    for len in (0..=40).chain([255, 256, 257, 1024, 1031, 2100]) {
        for shape in 0..3 {
            let mut p = Vec::new();
            let (mut m, mut r1, mut r2, mut lg) = (vec![], vec![], vec![], vec![]);
            for _ in 0..len {
                // Primes of the factor base's small part: odd, from 3, below 2^15 or about 2^16.
                let prime = match shape {
                    0 => 3 + 2 * (next(&mut st) % 100) as u16,
                    1 => 3 + 2 * (next(&mut st) % 16_000) as u16,
                    _ => 65_535 - 2 * (next(&mut st) % 500) as u16,
                };
                p.push(prime);
                m.push((65_536u32 / u32::from(prime)) as u16);
                r1.push((next(&mut st) % u64::from(prime)) as u16);
                r2.push((next(&mut st) % u64::from(prime)) as u16);
                lg.push(if shape == 2 { 255 } else { next(&mut st) as u8 });
            }
            for o in [
                0u16, 1, 2, 63, 64, 255, 256, 12_345, 32_767, 32_768, 65_534, 65_535,
            ]
            .into_iter()
            .chain((0..6).map(|_| next(&mut st) as u16))
            {
                let got = k::roots::<false>(o, &p, &m, &r1, &r2, &lg);
                let want = k::roots::<true>(o, &p, &m, &r1, &r2, &lg);
                assert_eq!(got, want, "len {len} shape {shape} offset {o}");
                // The sum is that of the primes found, and every prime that divides `o - r` is
                // among them.
                let sum: u32 = got.0.iter().map(|&i| u32::from(lg[i])).sum();
                assert_eq!(got.1, sum, "len {len} shape {shape} offset {o}");
                for i in 0..len {
                    let hit = o % p[i] == r1[i] || o % p[i] == r2[i];
                    assert!(!hit || got.0.contains(&i), "len {len} offset {o} prime {i}");
                }
            }
        }
    }
}

#[test]
fn scans_agree_with_the_definition() {
    let mut st = 0x1234_5678_9ABC_DEF1;
    for chunks in [0usize, 1, 2, 3, 8, 17] {
        for shape in 0..5 {
            let block: Vec<u8> = (0..64 * chunks)
                .map(|i| match shape {
                    0 => next(&mut st) as u8,
                    // Few bytes with the top bit, as a sieved block has.
                    1 => {
                        (u8::from(next(&mut st).is_multiple_of(97)) << 7)
                            | (next(&mut st) as u8 & 0x7F)
                    }
                    2 => 0xFF,
                    3 => 0x7F,
                    // One byte alone, at each place of a chunk in turn.
                    _ => u8::from(i % 64 == (i / 64 * 13) % 64) << 7,
                })
                .collect();
            let want: Vec<u32> = block
                .iter()
                .enumerate()
                .filter(|&(_, &x)| x & 0x80 != 0)
                .map(|(i, &x)| i as u32 | u32::from(x) << 16)
                .collect();
            for init in [0u8, 0x35, 0x7F] {
                for portable in [false, true] {
                    let mut b = block.clone();
                    let got = if portable {
                        k::scan::<true>(&mut b, init)
                    } else {
                        k::scan::<false>(&mut b, init)
                    };
                    assert_eq!(
                        got, want,
                        "chunks {chunks} shape {shape} portable {portable}"
                    );
                    assert!(b.iter().all(|&x| x == init));
                }
            }
        }
    }
}
