//! `numbers-wb inverse [SAMPLES]`: the inverse of a word modulo a word, the crate's against the
//! same algorithm with every quotient by a division, on inputs it has not seen and on the same
//! hundred inputs over and over.
//!
//! The crate's inverse takes the quotients of 1 to 3 (three in four of them) by subtractions
//! behind branches that depend on the data. A processor that has seen the same inputs many times
//! may have learnt those branches, and one that has not mispredicts most of them; a scoreboard
//! that repeats its inputs measures the first, and a caller gets the second. How far the two are
//! apart depends on the processor, so this is timed on each: a row is a hundred inverses by the
//! crate (`ours_ns`) against a hundred by the dividing form (`ref_ns`).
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

/// Euclid's algorithm with the cofactor of `a`, two steps a turn, each quotient by a division.
#[inline(never)]
fn dividing(a: u64, m: u64) -> Option<u64> {
    if m == 1 {
        return Some(0);
    }
    let (mut r0, mut r1) = (m, a % m);
    let (mut t0, mut t1) = (0u64, 1u64);
    loop {
        if r1 == 0 {
            return if r0 == 1 { Some(m - t0) } else { None };
        }
        let q = r0 / r1;
        r0 -= q * r1;
        t0 = t0.wrapping_add(q.wrapping_mul(t1));
        if r0 == 0 {
            return if r1 == 1 { Some(t1) } else { None };
        }
        let q = r1 / r0;
        r1 -= q * r0;
        t1 = t1.wrapping_add(q.wrapping_mul(t0));
    }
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
        assert_eq!(crate_form(a, m), dividing(a, m), "inverse of {a} modulo {m}");
    }
    for (label, m) in moduli {
        let xs: Vec<u64> = (0..N).map(|_| rng.next() % m).collect();
        for &a in &xs[..1000] {
            assert_eq!(crate_form(a, m), dividing(a, m), "inverse of {a} modulo {m}");
        }
        for (fresh, what) in [(true, "inputs not seen before"), (false, "the same 100 inputs repeated")] {
            let ours = time(crate_form, &xs, m, fresh, samples);
            let theirs = time(dividing, &xs, m, fresh, samples);
            println!(
                "numbers\tinverse\t100 inverses of a word, {what}\tm={label}\t{ours:.0}\tevery quotient by a division\t{theirs:.0}\t{:.3}\t",
                ours / theirs
            );
        }
    }
}
