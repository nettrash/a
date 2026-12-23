//! `numbers-wb polygcd [SAMPLES]`: where the half greatest common divisor passes Euclid's steps on
//! polynomials modulo a word, on this machine.
//!
//! The gcd, the extended gcd and the resultant modulo a word take Euclid's steps up to a length
//! of the divisor (the crossovers of `poly::gcd::nmod`, by the bits of the modulus) and rounds of
//! the half gcd above it. The steps cost multiplications of words and the rounds products by
//! transforms, which processors run at different rates, so the lengths where the two cross differ
//! from one to the next. A row is one length: the operation with one round of the half gcd and
//! Euclid's steps on what is left (`ours_ns`) against Euclid's steps alone (`ref_ns`), on the
//! same operands; the crossover is where the ratio passes below 1 and stays there. The operands
//! are coprime, or share a factor of half their degree (the scoreboard's two cases).
use crate::math::poly::gcd::hgcd;
use crate::math::poly::gcd::nmod::{self, Word};
use crate::probe::{Rng, ab};
use std::hint::black_box;

/// The lengths of the longer operand.
const LENGTHS: &[usize] = &[
    150, 200, 250, 300, 400, 500, 600, 700, 850, 1000, 1200, 1500, 1800, 2200, 2600, 3200, 4000,
];

/// A polynomial of `len` coefficients modulo `n`, the leading one not zero.
fn poly(rng: &mut Rng, len: usize, n: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..len).map(|_| rng.next() % n).collect();
    v[len - 1] = 1 + rng.next() % (n - 1);
    v
}

pub fn main(samples: usize) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let moduli = [
        ("2^17-1", (1u64 << 17) - 1),
        ("2^24-3", (1u64 << 24) - 3),
        ("2^30-35", (1u64 << 30) - 35),
        ("2^40-87", (1u64 << 40) - 87),
        ("2^50-27", (1u64 << 50) - 27),
        ("2^61-1", (1u64 << 61) - 1),
        ("2^63-25", (1u64 << 63) - 25),
        ("2^64-59", u64::MAX - 58),
    ];
    for (label, n) in moduli {
        let euclid = {
            let mut e = Word::new(n);
            (e.gcd, e.xgcd) = (usize::MAX, usize::MAX);
            e
        };
        for &len in LENGTHS {
            // One round of the half gcd, then Euclid's steps: the divisor, one shorter, is above
            // the crossover, and what the round leaves is below it.
            let round = {
                let mut e = Word::new(n);
                (e.gcd, e.xgcd) = (len - 2, len - 2);
                e
            };
            let half = len / 2;
            let c = poly(&mut rng, half + 1, n);
            let common = (
                nmod::mul(&euclid.wm, &poly(&mut rng, len - half, n), &c),
                nmod::mul(&euclid.wm, &poly(&mut rng, len - 1 - half, n), &c),
            );
            let coprime = (poly(&mut rng, len, n), poly(&mut rng, len - 1, n));
            for (what, (a, b)) in [("a common factor of half the degree", &common), ("coprime", &coprime)] {
                // The two ways agree: the gcd and the cofactors up to a unit (neither is made
                // monic here), so by their lengths, and the resultant as it is.
                assert_eq!(hgcd::gcd(&round, a, b).len(), hgcd::gcd(&euclid, a, b).len(), "gcd modulo {n}, {len}");
                assert_eq!(hgcd::xgcd(&round, a, b).0.len(), hgcd::xgcd(&euclid, a, b).0.len(), "xgcd modulo {n}, {len}");
                assert_eq!(
                    hgcd::resultant(&round, a, b),
                    hgcd::resultant(&euclid, a, b),
                    "resultant modulo {n}, {len}"
                );
                let params = format!("p={label} len={len} {what}");
                let line = |op: &str, (above, below): (f64, f64)| {
                    println!(
                        "numbers\tpolygcd\t{op}\t{params}\t{above:.0}\tEuclid's steps alone\t{below:.0}\t{:.3}\tone round of the half gcd first",
                        above / below
                    );
                };
                line(
                    "gcd",
                    ab(
                        samples,
                        || drop(black_box(hgcd::gcd(&round, black_box(a), b))),
                        || drop(black_box(hgcd::gcd(&euclid, black_box(a), b))),
                    ),
                );
                line(
                    "xgcd",
                    ab(
                        samples,
                        || drop(black_box(hgcd::xgcd(&round, black_box(a), b))),
                        || drop(black_box(hgcd::xgcd(&euclid, black_box(a), b))),
                    ),
                );
                line(
                    "resultant",
                    ab(
                        samples,
                        || drop(black_box(hgcd::resultant(&round, black_box(a), b))),
                        || drop(black_box(hgcd::resultant(&euclid, black_box(a), b))),
                    ),
                );
            }
        }
    }
}
