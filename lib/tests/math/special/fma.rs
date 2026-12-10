//! The copy of the special functions compiled for FMA on x86-64 (chosen at run time where the
//! build does not assume the instruction) against the portable copy, entry point by entry
//! point, on random and edge arguments.
//!
//! The two differ as the aarch64 build differs from a portable one: a product's error and a
//! fused term are one `mul_add` in one and Dekker's product or two operations in the other, so
//! the results agree to the last bits and not bit for bit. Both keep the bounds of the tests of
//! the areas, which run on whichever copy the processor takes (the portable one under
//! `RUSTFLAGS="--cfg a_baseline"`). On other targets there is one copy and nothing to compare.
//!
//! The arguments are of moderate size and, for the polynomials whose sums cancel, of the signs
//! at which they do not: a result that is the remainder of a cancellation, or the phase of an
//! oscillation at an argument of `10^27`, is another number on each path (and on aarch64), which
//! measures the conditioning and not the copy.

use super::common::{F32, F64, Prec, ulp};
use a::math::complex::Complex;
use a::math::special::fma_testing::{Entry, Kernel, entries};

/// A small generator (SplitMix64): the arguments are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An argument: of moderate size, near an integer or a half-integer, tiny, or an edge.
    fn arg(&mut self) -> f64 {
        let u = self.unit();
        match self.next() % 16 {
            0..=3 => 6.0 * u - 3.0,
            4..=6 => 80.0 * u - 40.0,
            7 => u,
            8 => 1.0 - u * 1e-3,
            9 => ((self.next() % 41) as f64 - 20.0) + (u - 0.5) * 1e-9,
            10 => ((self.next() % 41) as f64 - 20.0) * 0.5,
            11 => 600.0 * u - 300.0,
            12 | 13 => {
                let e = (self.next() % 34) as i32 - 30;
                let v = (1.0 + u) * 10f64.powi(e);
                if self.next() & 1 == 0 { v } else { -v }
            }
            14 => {
                let e = (self.next() % 301) as i32 - 300;
                let v = (1.0 + u) * 10f64.powi(e);
                if self.next() & 1 == 0 { v } else { -v }
            }
            _ => EDGES[(self.next() % EDGES.len() as u64) as usize],
        }
    }

    /// A degree or an order.
    fn order(&mut self) -> u32 {
        match self.next() % 8 {
            0..=4 => (self.next() % 12) as u32,
            5 | 6 => (self.next() % 80) as u32,
            _ => [100, 257, 1000, 5000][(self.next() % 4) as usize],
        }
    }
}

const EDGES: [f64; 32] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    1.5,
    -1.5,
    3.0,
    -3.0,
    10.0,
    -10.0,
    0.25,
    0.75,
    0.999_999_999,
    1.000_000_001,
    26.5,
    -26.5,
    171.5,
    -170.5,
    700.0,
    -700.0,
    1e-10,
    -1e-10,
    5e-324,
    f64::MIN_POSITIVE,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    f64::EPSILON,
];

/// The distance of two results in units in the last place of the larger: 0 for the same NaN,
/// infinity or zero, infinite where only one is a NaN or an infinity.
fn distance(a: f64, b: f64, p: Prec) -> f64 {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() && b.is_nan() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if a == b {
        return 0.0;
    }
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    (a - b).abs() / ulp(a.abs().max(b.abs()), p)
}

/// The arguments of one case: four floats, two orders and a flag, of which a kernel takes
/// those of its shape.
#[derive(Clone, Copy)]
struct Args {
    x: [f64; 4],
    n: [u32; 2],
    b: bool,
}

impl Args {
    fn new(r: &mut Rng, name: &str) -> Args {
        let mut x = [r.arg(), r.arg(), r.arg(), r.arg()];
        let n = [r.order(), r.order()];
        let b = r.next() & 1 == 0;
        // The sums of these have terms of one sign for parameters above 0 and an argument
        // outside the interval of the roots; elsewhere their results are what a cancellation
        // leaves.
        if name.ends_with("jacobi_p_f64") {
            x = [x[0].abs(), x[1].abs(), 1.0 + x[2].abs(), x[3]];
        } else if name.ends_with("gegenbauer_f64") {
            x = [x[0].abs(), 1.0 + x[1].abs(), x[2], x[3]];
        } else if name.ends_with("assoc_laguerre_f64") {
            x = [x[0].abs(), -x[1].abs(), x[2], x[3]];
        }
        Args { x, n, b }
    }
}

/// The results of a kernel at the arguments, as a list of `f64`.
fn eval(k: Kernel, a: Args) -> Vec<f64> {
    let ([x, y, z, w], [n, m], b) = (a.x, a.n, a.b);
    match k {
        Kernel::F(f) => vec![f(x)],
        Kernel::FF(f) => vec![f(x, y)],
        Kernel::FFF(f) => vec![f(x, y, z)],
        Kernel::FFFF(f) => vec![f(x, y, z, w)],
        Kernel::NF(f) => vec![f(n, x)],
        Kernel::NNF(f) => vec![f(n, m, x)],
        Kernel::NFF(f) => vec![f(n, x, y)],
        Kernel::NFFF(f) => vec![f(n, x, y, z)],
        Kernel::FFB(f) => vec![f(x, y, b)],
        Kernel::C(f) => {
            let v = f(Complex::new(x, y));
            vec![v.re, v.im]
        }
        Kernel::F2(f) => {
            let (u, v) = f(x);
            vec![u, v]
        }
        Kernel::FF3(f) => {
            let (u, v, t) = f(x, y);
            vec![u, v, t]
        }
    }
}

/// The arguments tried for an entry point.
const CASES: usize = 4000;

/// The largest distance of the two copies of an entry point over the cases, where it is, and
/// the number of cases past `bound`.
fn compare(e: &Entry, fused: Kernel, seed: u64, bound: f64) -> (f64, String, usize) {
    let mut r = Rng(seed);
    // The kernels of the `f32` functions return an `f64` that the function rounds.
    let single = e.name.ends_with("_f32");
    let (mut worst, mut at, mut past) = (0.0f64, String::new(), 0);
    for _ in 0..CASES {
        let a = Args::new(&mut r, e.name);
        let (p, q) = (eval(e.portable, a), eval(fused, a));
        let d = if let (Kernel::C(_), false) = (fused, p.iter().chain(&q).any(|v| !v.is_finite())) {
            // A complex value as a whole: a part that nearly vanishes is known to the other's
            // rounding only.
            let n = p[0].hypot(p[1]).max(q[0].hypot(q[1]));
            if n == 0.0 {
                0.0
            } else {
                (p[0] - q[0]).hypot(p[1] - q[1]) / ulp(n, F64)
            }
        } else if single {
            p.iter()
                .zip(&q)
                .map(|(&u, &v)| distance(u as f32 as f64, v as f32 as f64, F32))
                .fold(0.0, f64::max)
        } else {
            p.iter()
                .zip(&q)
                .map(|(&u, &v)| distance(u, v, F64))
                .fold(0.0, f64::max)
        };
        if d > bound {
            past += 1;
        }
        if d > worst {
            worst = d;
            at = format!("{:?} {:?} {}: {p:?} portable, {q:?} fused", a.x, a.n, a.b);
        }
    }
    (worst, at, past)
}

/// Whether this build has the second copy and the processor takes it.
fn fused_expected() -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri)))]
    {
        !cfg!(a_baseline) && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"), not(miri))))]
    {
        false
    }
}

#[test]
fn every_entry_point_has_its_copy_where_the_processor_has_fma() {
    let all = entries();
    assert!(all.len() >= 79);
    for e in &all {
        assert_eq!(e.fused.is_some(), fused_expected(), "{}", e.name);
    }
}

#[test]
fn the_fused_copy_agrees_with_the_portable_one() {
    let mut report = Vec::new();
    for (i, e) in entries().iter().enumerate() {
        let Some(fused) = e.fused else { continue };
        let name = e.name.replace(' ', "");
        // Past a quarter-period the incomplete integral of the third kind is a difference of
        // integrals, and its condition number goes into the distance.
        let bound = if name.ends_with("ellip_pi_inc_f64") {
            4.0 * BOUND
        } else {
            BOUND
        };
        let (worst, at, past) = compare(e, fused, 0xA5A5_0000 + i as u64, bound);
        report.push((worst, past, name, at));
    }
    report.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (worst, past, name, at) in &report {
        eprintln!("{name}: {worst:.1} ulps, {past} past the bound {at}");
    }
    let bad: Vec<_> = report.iter().filter(|r| r.1 > 0).collect();
    assert!(bad.is_empty(), "{} entry points disagree", bad.len());
}

/// The most the two copies may differ, in units in the last place.
const BOUND: f64 = 16.0;
