//! `numbers-wb inverse [SAMPLES]`: the inverse of a word modulo a word, the crate's against the
//! same algorithm with its small quotients by subtractions, on inputs it has not seen and on the
//! same hundred inputs over and over.
//!
//! Three quotients in four of Euclid's algorithm are 1, 2 or 3, and subtractions behind branches
//! find those without a division; the branches depend on the data. A processor that has seen the
//! same inputs many times may have learnt them, and one that has not mispredicts most of them: a
//! scoreboard that repeats its inputs measures the first, and a caller gets the second. The crate
//! divides for every quotient, which is the slower of the two on repeated inputs and the faster
//! on new ones, by amounts that depend on the processor, so this is timed on each: a row is a
//! hundred inverses by the crate (`ours_ns`) against a hundred by the subtracting form (`ref_ns`).
use crate::math::numbers::nat;
use crate::probe::Rng;
use std::hint::black_box;
use std::time::Instant;

/// The inputs of one timing.
const N: usize = 1 << 18;

#[inline(never)]
fn crate_form(a: u64, m: u64) -> Option<u64> {
    nat::inverse_word(a, m)
}

/// Euclid's algorithm with the cofactor of `a`, the quotients of 1, 2 and 3 by subtractions and
/// the others by a division.
#[inline(never)]
fn subtracting(a: u64, m: u64) -> Option<u64> {
    if m == 1 {
        return Some(0);
    }
    let (mut r0, mut r1) = (m, a % m);
    let (mut t0, mut t1) = (0u64, 1u64);
    let mut odd = false;
    while r1 != 0 {
        let mut r = r0 - r1;
        let q = if r < r1 {
            1
        } else {
            r -= r1;
            if r < r1 {
                2
            } else {
                r -= r1;
                if r < r1 {
                    3
                } else {
                    let q = r0 / r1;
                    r = r0 - q * r1;
                    q
                }
            }
        };
        (r0, r1) = (r1, r);
        (t0, t1) = (t1, t0.wrapping_add(q.wrapping_mul(t1)));
        odd = !odd;
    }
    if r0 != 1 {
        return None;
    }
    Some(if odd { t0 } else { m - t0 })
}

/// The least time of a hundred inverses, in nanoseconds: over all of `xs` once (`fresh`), or
/// over its first hundred as many times.
fn time(f: fn(u64, u64) -> Option<u64>, xs: &[u64], m: u64, fresh: bool, samples: usize) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..samples {
        let start = Instant::now();
        let mut acc = 0u64;
        if fresh {
            for &a in xs {
                acc ^= f(black_box(a), black_box(m)).unwrap_or(0);
            }
        } else {
            for _ in 0..xs.len() / 100 {
                for &a in &xs[..100] {
                    acc ^= f(black_box(a), black_box(m)).unwrap_or(0);
                }
            }
        }
        black_box(acc);
        let count = if fresh { xs.len() } else { xs.len() / 100 * 100 };
        best = best.min(start.elapsed().as_nanos() as f64 * 100.0 / count as f64);
    }
    best
}

pub fn main(samples: usize) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let moduli = [
        ("2^64-59", u64::MAX - 58),
        ("2^63-25", (1u64 << 63) - 25),
        ("2^50-27", (1u64 << 50) - 27),
        ("2^31-1", (1u64 << 31) - 1),
        ("2^17-1", (1u64 << 17) - 1),
    ];
    // The two agree, on these moduli and on moduli with factors.
    for _ in 0..200_000 {
        let m = (rng.next() >> (rng.next() % 60)).max(1);
        let a = rng.next();
        assert_eq!(crate_form(a, m), subtracting(a, m), "inverse of {a} modulo {m}");
    }
    for (label, m) in moduli {
        let xs: Vec<u64> = (0..N).map(|_| rng.next() % m).collect();
        for &a in &xs[..1000] {
            assert_eq!(crate_form(a, m), subtracting(a, m), "inverse of {a} modulo {m}");
        }
        for (fresh, what) in [(true, "inputs not seen before"), (false, "the same 100 inputs repeated")] {
            let ours = time(crate_form, &xs, m, fresh, samples);
            let theirs = time(subtracting, &xs, m, fresh, samples);
            println!(
                "numbers\tinverse\t100 inverses of a word, {what}\tm={label}\t{ours:.0}\tquotients of 1 to 3 by subtractions\t{theirs:.0}\t{:.3}\t",
                ours / theirs
            );
        }
    }
}
