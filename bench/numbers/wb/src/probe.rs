//! The rows of the numbers scoreboard (the shared kernels of `Number` the v0.2 speed pass added)
//! against GMP: short products (`nat::mulhigh_to`, `nat::sqrhigh_to`, the high half of a product
//! to a stated error) against GMP's and the crate's whole products, the Jacobi symbol (the
//! public `Number::jacobi`, and the kernel `nat::euclid_steps` driving the nt area's state
//! table) against `mpz_jacobi`, and `quotients_into` against `quotients` into a cleared vector.
//!
//! `numbers-wb check` runs the same-work checks (the short products' error bound against GMP's
//! whole product, the Jacobi symbols against GMP); `numbers-wb time SAMPLES` prints the
//! scoreboard rows (tab-separated, the header of the scoreboards, without it).
use crate::gmp::*;
use crate::math::numbers::nat;
use std::time::Instant;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn limbs(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.next()).collect()
    }
    /// Random limbs with runs of all-ones and zeros (the carry-heavy cases).
    pub fn edgy(&mut self, n: usize) -> Vec<u64> {
        let kind = self.next() % 6;
        (0..n)
            .map(|_| match kind {
                0 => u64::MAX,
                1 => if self.next() % 2 == 0 { u64::MAX } else { 0 },
                2 => if self.next() % 4 == 0 { self.next() } else { u64::MAX },
                3 => if self.next() % 4 == 0 { self.next() } else { 0 },
                4 => u64::MAX - (self.next() % 3),
                _ => self.next(),
            })
            .collect()
    }
}

/// Median ns per call over `samples` batches of each, alternating A and B sample by sample
/// (ABAB…, the order swapped every other sample); each batch takes at least 1 ms of `a`.
pub fn ab(samples: usize, mut a: impl FnMut(), mut b: impl FnMut()) -> (f64, f64) {
    let mut reps = 1usize;
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            a();
        }
        if t.elapsed().as_secs_f64() >= 1e-3 {
            break;
        }
        reps *= 2;
    }
    for _ in 0..reps {
        b();
    }
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for i in 0..samples {
        let mut run = |f: &mut dyn FnMut(), v: &mut Vec<f64>| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            v.push(t.elapsed().as_secs_f64() * 1e9 / reps as f64);
        };
        if i % 2 == 0 {
            run(&mut a, &mut ta);
            run(&mut b, &mut tb);
        } else {
            run(&mut b, &mut tb);
            run(&mut a, &mut ta);
        }
    }
    ta.sort_by(f64::total_cmp);
    tb.sort_by(f64::total_cmp);
    (ta[samples / 2], tb[samples / 2])
}

const SHORT: &[usize] = &[12, 16, 24, 32, 48, 64, 96, 128, 200, 256, 360, 400, 512];
const JACOBI: &[usize] = &[8, 16, 32, 64, 128, 256, 512, 1024, 2048];
const CF: &[usize] = &[2, 4, 16, 64, 256, 1024];

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let samples = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(21);
    let only = std::env::var("NUMBERS_FILTER").unwrap_or_default();
    match args.get(1).map(String::as_str) {
        Some("check") => {
            short_check(300, 2000);
            jac_check(1, 300, 300);
        }
        Some("time") => {
            let want = |g: &str| only.is_empty() || g.contains(only.as_str());
            if want("mul") {
                short_time(samples);
            }
            if want("quadratic") {
                jac_time(samples);
            }
            if want("gcd") {
                cf_time(samples);
            }
            if want("long") {
                long_time(samples);
            }
            if want("pieces") {
                pieces_time(samples);
            }
            if want("division") {
                division_time(samples);
                #[cfg(target_arch = "x86_64")]
                crate::rows::steps_time(samples);
                #[cfg(target_arch = "x86_64")]
                crate::rows::candidates_time(samples);
            }
            if want("reduce") {
                reduce_time(samples);
                #[cfg(target_arch = "x86_64")]
                crate::rows::time(samples);
            }
        }
        Some("inverse") => crate::inverse::main(samples),
        Some("polygcd") => crate::polygcd::main(samples),
        #[cfg(a_tune)]
        Some("tune") => crate::tune::main(samples),
        _ => eprintln!(
            "numbers-wb check | numbers-wb time [SAMPLES]  (NUMBERS_FILTER=mul|quadratic|gcd|long|pieces|reduce|division) | numbers-wb inverse [SAMPLES] | numbers-wb polygcd [SAMPLES]"
        ),
    }
}

pub fn row(group: &str, op: &str, params: &str, ours: f64, reference: &str, theirs: f64, notes: &str) {
    println!("numbers\t{group}\t{op}\t{params}\t{ours:.0}\t{reference}\t{theirs:.0}\t{:.3}\t{notes}", ours / theirs);
}

fn full(x: &[u64], y: &[u64]) -> Vec<u64> {
    let n = x.len();
    let mut p = vec![0u64; 2 * n];
    unsafe { mpn_mul_n(p.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n as i64) };
    p
}

/// Checks `xy - (n-1) B^n < V B^(n-1) <= xy` for V = r[n-1..2n].
fn check_bound(x: &[u64], y: &[u64], r: &[u64]) -> bool {
    let n = x.len();
    let p = full(x, y);
    // d = p[n-1..2n] - V as a signed multi-limb; the low part p[..n-1] makes the true value
    // p/B^(n-1) = p[n-1..] + frac, so xy - V B^(n-1) = (p[n-1..] - V) B^(n-1) + p[..n-1] >= 0 iff
    // p[n-1..] >= V; and < (n-1) B^n iff (p[n-1..] - V) B^(n-1) + low < (n-1) B^n, i.e.
    // p[n-1..] - V < (n-1) B, or == (n-1)B - 1 ... handle exactly: D = p[n-1..] - V must satisfy
    // D*B^(n-1) + low < (n-1) B^n.
    let mut d = vec![0u64; n + 1];
    let mut borrow = 0u64;
    for i in 0..=n {
        let (a, b1) = p[n - 1 + i].overflowing_sub(r[n - 1 + i]);
        let (a, b2) = a.overflowing_sub(borrow);
        d[i] = a;
        borrow = (b1 || b2) as u64;
    }
    if borrow != 0 {
        return false; // V > p
    }
    // D must be < (n-1) B + something: D B^(n-1) + low < (n-1) B^n  <=>  D < (n-1) B or
    // (D == (n-1)B - ... ) -- since low < B^(n-1), D B^(n-1) + low < (D+1) B^(n-1), so it is enough
    // and necessary that D B^(n-1) + low < (n-1)B^n; with D integer: D <= (n-1)B - 1 suffices; and
    // D >= (n-1)B fails.
    if d[2..].iter().any(|&w| w != 0) {
        return false;
    }
    let dv = (u128::from(d[1]) << 64) | u128::from(d[0]);
    dv < (n as u128 - 1) * (1u128 << 64) || (n == 1 && dv == 0)
}

fn short_check(nmax: usize, count: usize) {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut scratch = Vec::new();
    let mut bad = 0;
    let mut cases = 0;
    let mut worst = 0f64;
    for it in 0..count {
        let n = if it < nmax { it + 1 } else { 1 + (rng.next() as usize) % nmax };
        for sq in [false, true] {
            let (x, y) = if it % 3 == 0 {
                (rng.edgy(n), rng.edgy(n))
            } else {
                (rng.limbs(n), rng.limbs(n))
            };
            let y = if sq { x.clone() } else { y };
            let mut r = vec![0xdead_beefu64; 2 * n];
            if sq {
                nat::sqrhigh_to(&mut r, &x, &mut scratch);
            } else {
                nat::mulhigh_to(&mut r, &x, &y, &mut scratch);
            }
            cases += 1;
            if !check_bound(&x, &y, &r) {
                bad += 1;
                if bad < 10 {
                    eprintln!("BAD n={n} sq={sq}");
                }
            }
            // How far, in units of r[n]: (p[n..] - r[n..]).
            let p = full(&x, &y);
            let mut d: i128 = 0;
            for i in (n..2 * n).rev() {
                d = d.saturating_mul(1 << 64).saturating_add(p[i] as i128 - r[i] as i128);
                if d.abs() > 1 << 40 { break; }
            }
            let rel = d as f64 / n as f64;
            if rel > worst { worst = rel; }
        }
    }
    println!("short-check: {cases} cases, {bad} bad, worst (H - A)/n = {worst:.3}");
}

fn short_time(samples: usize) {
    let mut rng = Rng(7);
    let mut scratch = Vec::new();
    for &n in SHORT {
        let x = rng.limbs(n);
        let y = rng.limbs(n);
        let mut r = vec![0u64; 2 * n];
        let mut r2 = vec![0u64; 2 * n];
        let mut s2 = Vec::new();
        let p = format!("{n} limbs");
        let note = "white-box: a pub(crate) kernel; the high half to the error bound (n-1)·B^n against a whole product (more work, the reference a user of GMP would call)";
        let (a, b) = ab(samples, || nat::mulhigh_to(&mut r, &x, &y, &mut scratch), || nat::mul_to(&mut r2, &x, &y, &mut s2));
        row("mul", "nat::mulhigh_to", &p, a, "crate whole product nat::mul_to", b, note);
        let (a, b) = ab(samples, || nat::mulhigh_to(&mut r, &x, &y, &mut scratch), || unsafe { mpn_mul_n(r2.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n as i64) });
        row("mul", "nat::mulhigh_to", &p, a, "GMP mpn_mul_n (whole)", b, note);
        let (a, b) = ab(samples, || nat::sqrhigh_to(&mut r, &x, &mut scratch), || nat::sqr_to(&mut r2, &x, &mut s2));
        row("mul", "nat::sqrhigh_to", &p, a, "crate whole square nat::sqr_to", b, note);
        let (a, b) = ab(samples, || nat::sqrhigh_to(&mut r, &x, &mut scratch), || unsafe { mpn_sqr(r2.as_mut_ptr(), x.as_ptr(), n as i64) });
        row("mul", "nat::sqrhigh_to", &p, a, "GMP mpn_sqr (whole)", b, note);
    }
}

const LONG: &[usize] = &[
    1 << 10, 1 << 12, 1 << 14, 1 << 15, 1 << 16, 1 << 17, 1 << 18, 3 << 17, 1 << 19, 3 << 18, 1 << 20, 3 << 19,
    1 << 21, 3 << 20, 1 << 22, 3 << 21, 1 << 23,
];

/// The working memory of a product by the transforms on lanes of `f64`, in `f64`s: the rows of
/// the primes, the transform of the second operand and the twiddles of a long transform. `None`
/// where the CPU lacks the lanes.
fn transform_buffer(x: &[u64], y: &[u64]) -> Option<usize> {
    let mut r = vec![0u64; x.len() + y.len()];
    let (np, _, k, short) = crate::math::numbers::kernels_testing::transforms::mul_f64(None, &mut r, x, y)?;
    // Rows of `2^k` points, or of three quarters of them; the twiddles are of `2^k` either way.
    let row = if short { 3usize << (k - 2) } else { 1 << k };
    Some((np + usize::from(!y.is_empty())) * row + if k > 14 { 2 << k } else { 0 })
}

/// Allocates `len` `f64`s, writes one a page of 4 KiB and frees them: what a buffer the allocator
/// takes from the system costs before anything is computed in it.
fn fresh(len: usize) {
    let mut v: Vec<f64> = Vec::with_capacity(len);
    let p = v.as_mut_ptr();
    let mut i = 0;
    while i < len {
        // SAFETY: inside the capacity.
        unsafe { p.add(i).write_volatile(1.0) };
        i += 512;
    }
    std::hint::black_box(&mut v);
}

/// [`fresh`] with the kernel asked for huge pages for the buffer (`madvise`'s `MADV_HUGEPAGE`,
/// which Linux honours where transparent huge pages are on or `madvise`): one fault for 2 MiB
/// instead of one for 4 KiB. `false`, and nothing done, on another system.
fn fresh_huge(len: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        let mut v: Vec<f64> = Vec::with_capacity(len);
        let p = v.as_mut_ptr();
        let (from, to) = (p as usize, p as usize + 8 * len);
        let start = from.next_multiple_of(4096);
        let end = to & !4095;
        if end > start {
            // SAFETY: whole pages inside the allocation; the advice changes nothing of them.
            unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE) };
        }
        let mut i = 0;
        while i < len {
            // SAFETY: inside the capacity.
            unsafe { p.add(i).write_volatile(1.0) };
            i += 512;
        }
        std::hint::black_box(&mut v);
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = len;
        false
    }
}

/// Whole products and squares of 1024 to 8 million limbs against GMP's, and, where the
/// transforms run on lanes of `f64`, the cost of their working memory taken fresh against the
/// whole product.
fn long_time(samples: usize) {
    let mut rng = Rng(11);
    let (mut s1, mut s2) = (Vec::new(), Vec::new());
    for &n in LONG {
        let samples = if n > 1 << 22 {
            samples.min(3)
        } else if n >= 1 << 18 {
            samples.min(5)
        } else {
            samples.min(11)
        };
        let x = rng.limbs(n);
        let y = rng.limbs(n);
        let mut r = vec![0u64; 2 * n];
        let mut r2 = vec![0u64; 2 * n];
        let p = format!("{n} limbs");
        let note = "white-box: the crate's product of limbs, as Number's takes it";
        let (a, b) = ab(samples, || nat::mul_to(&mut r, &x, &y, &mut s1), || unsafe {
            mpn_mul_n(r2.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n as i64)
        });
        row("long", "nat::mul_to", &p, a, "GMP mpn_mul_n", b, note);
        let mul = a;
        let (a, b) = ab(samples, || nat::sqr_to(&mut r, &x, &mut s2), || unsafe {
            mpn_sqr(r2.as_mut_ptr(), x.as_ptr(), n as i64)
        });
        row("long", "nat::sqr_to", &p, a, "GMP mpn_sqr", b, note);
        if n >= 1 << 17 {
            use crate::math::numbers::kernels_testing::transforms::mul_f64;
            let note = "not a comparison: the product by each cutting of the operands (bits of a coefficient, primes, transforms of 2^k points or of three quarters of them) against the one the crate chooses by its count of points; above 1 the choice is right";
            for cut in 0..3 {
                let Some((np, w, k, short)) = mul_f64(Some(cut), &mut r, &x, &y) else {
                    continue;
                };
                let (a, b) = ab(
                    samples.min(3),
                    || {
                        let _ = mul_f64(Some(cut), &mut r, &x, &y);
                    },
                    || {
                        let _ = mul_f64(None, &mut r2, &x, &y);
                    },
                );
                let points = if short { "3/4 of 2^" } else { "2^" };
                let p = format!("{n} limbs, {w} bits, {np} primes, {points}{k} points");
                row("long", "product by a cutting", &p, a, "product by the cutting chosen", b, note);
            }
        }
        if let Some(len) = transform_buffer(&x, &y) {
            let (a, _) = ab(samples, || fresh(len), || fresh(len));
            let p = format!("{n} limbs, {} MiB", (len * 8) >> 20);
            let note = "not a comparison: the share of a product that its working memory costs when the allocator takes it from the system (allocated, a write a page, freed)";
            row("long", "transform buffer, fresh", &p, a, "nat::mul_to", mul, note);
            if fresh_huge(len) {
                let huge = || {
                    let _ = fresh_huge(len);
                };
                let (h, _) = ab(samples, huge, huge);
                let note = "not a comparison: the same buffer with the kernel asked for huge pages (madvise), against it without";
                row("long", "transform buffer, fresh, huge pages", &p, h, "transform buffer, fresh", a, note);
            }
        }
    }
}

/// The products of polynomials modulo an `n` of several limbs by the transforms on pieces of the
/// coefficients against Kronecker substitution, each forced, for moduli of `k` limbs and operands
/// of the same length: where the crate takes the one or the other is a threshold of its source
/// (`use_split`), and these rows say where the two cross on this machine.
fn pieces_time(samples: usize) {
    use crate::math::poly::arith::{lred::LimbRed, mmul};
    let mut rng = Rng(23);
    let note = "not a comparison: the transforms on pieces of the coefficients against Kronecker substitution, each forced; below 1 the pieces are the faster";
    for k in [2usize, 3, 4, 6, 8, 9, 12, 16, 20, 24] {
        // A modulus with its top bit set, and residues below it.
        let mut n = rng.limbs(k);
        n[k - 1] |= 1 << 63;
        n[0] |= 1;
        let red = LimbRed::new(&n);
        let m = mmul::LimbMod::new(&n, &red);
        for len in [
            16usize, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
            16384, 32768,
        ] {
            if len * k > 1 << 19 {
                continue;
            }
            let mut residues = |rng: &mut Rng| {
                let mut v = rng.limbs(len * k);
                for c in v.chunks_exact_mut(k) {
                    c[k - 1] &= (1 << 63) - 1;
                }
                v
            };
            let (a, b) = (residues(&mut rng), residues(&mut rng));
            let Some(by_pieces) = mmul::split(&a, &b, &m) else {
                continue;
            };
            assert!(by_pieces == mmul::ks(&a, &b, &m), "pieces and Kronecker agree: {k} limbs, {len}");
            assert!(mmul::split(&a, &[], &m) == Some(mmul::ks(&a, &[], &m)), "and for a square: {k} limbs, {len}");
            let samples = samples.min(if len * k >= 1 << 14 { 3 } else { 7 });
            let p = format!("{k} limbs, {len}x{len}");
            let (x, y) = ab(
                samples,
                || {
                    let _ = mmul::split(&a, &b, &m);
                },
                || {
                    let _ = mmul::ks(&a, &b, &m);
                },
            );
            row("pieces", "product by pieces", &p, x, "product by Kronecker substitution", y, note);
            let (x, y) = ab(
                samples,
                || {
                    let _ = mmul::split(&a, &[], &m);
                },
                || {
                    let _ = mmul::ks(&a, &[], &m);
                },
            );
            row("pieces", "square by pieces", &p, x, "square by Kronecker substitution", y, note);
        }
    }
    pieces_pages(samples);
}

/// The kilobytes of this process that huge pages back (`AnonHugePages` of
/// `/proc/self/smaps_rollup`), 0 where the file is not there.
fn huge_kb() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
        return 0;
    };
    s.lines()
        .find_map(|l| l.strip_prefix("AnonHugePages:"))
        .and_then(|l| l.trim().trim_end_matches("kB").trim().parse().ok())
        .unwrap_or(0)
}

/// The long products by pieces whose buffer is past 32 MiB, each on a thread of its own (a new
/// buffer, as the thread keeps none yet), once with the pages the kernel gives and once with
/// transparent huge pages off for the process (`prctl`'s `PR_SET_THP_DISABLE`), with the
/// kilobytes that huge pages backed in each: whether a product is slower on small pages, and
/// whether the kernel gave the huge ones it was asked for. Linux only.
fn pieces_pages(samples: usize) {
    #[cfg(target_os = "linux")]
    {
        use crate::math::poly::arith::{lred::LimbRed, mmul};
        unsafe extern "C" {
            fn prctl(option: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
        }
        const PR_SET_THP_DISABLE: i32 = 41;
        let setting = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
        let setting = setting.trim();
        let mut rng = Rng(29);
        for (k, len) in [(4usize, 32768usize), (12, 32768), (16, 16384), (16, 32768), (20, 16384), (24, 16384)] {
            let mut n = rng.limbs(k);
            n[k - 1] |= 1 << 63;
            n[0] |= 1;
            let red = LimbRed::new(&n);
            let m = mmul::LimbMod::new(&n, &red);
            let mut residues = |rng: &mut Rng| {
                let mut v = rng.limbs(len * k);
                for c in v.chunks_exact_mut(k) {
                    c[k - 1] &= (1 << 63) - 1;
                }
                v
            };
            let (a, b) = (residues(&mut rng), residues(&mut rng));
            if mmul::split(&a, &b, &m).is_none() {
                continue;
            }
            // The times of the pieces and of the substitution, and the kilobytes on huge pages
            // that the thread added, on a new thread.
            let timed = || {
                let before = huge_kb();
                std::thread::scope(|sc| {
                    sc.spawn(|| {
                        let (x, y) = ab(
                            samples.min(3),
                            || {
                                let _ = mmul::split(&a, &b, &m);
                            },
                            || {
                                let _ = mmul::ks(&a, &b, &m);
                            },
                        );
                        (x, y, huge_kb().saturating_sub(before))
                    })
                    .join()
                    .expect("the thread of the product")
                })
            };
            let (x, y, kb) = timed();
            // SAFETY: a setting of this process, set back below.
            let off = unsafe { prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) } == 0;
            if !off {
                continue;
            }
            let (x0, y0, kb0) = timed();
            // SAFETY: as above.
            unsafe { prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0) };
            let p = format!("{k} limbs, {len}x{len}");
            let note = format!(
                "not a comparison: the same product on a new thread, with transparent huge pages off for the process against the pages the kernel gives ({setting}); on huge pages {kb} kB as given, {kb0} kB when off; by Kronecker substitution {y:.0} as given, {y0:.0} when off"
            );
            row("pieces", "product by pieces, huge pages off", &p, x0, "product by pieces, pages as given", x, &note);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = samples;
    }
}

/// The remainder of a sum of products of residues (`2k + 1` limbs) and of one product (`2k`)
/// modulo `k` limbs, by the reciprocal of the whole modulus against the quotient limbs of the
/// division, the same [`LimbRed`] with and without that reciprocal: where the first is taken is
/// a threshold of the source (`nat::whole_reciprocal_min`). Moduli with the top bit set and with 9 bits in the
/// top limb, as the dividend is shifted for the second.
fn reduce_time(samples: usize) {
    use crate::math::poly::arith::lred::LimbRed;
    let mut rng = Rng(31);
    let note = "not a comparison: the remainder modulo k limbs by the reciprocal of the whole modulus against the division by quotient limbs; below 1 the reciprocal is the faster";
    for k in [3usize, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 48, 64] {
        for (top, name) in [(u64::MAX, "64-bit top limb"), (0x1ff, "9-bit top limb")] {
            let mut n = rng.limbs(k);
            n[k - 1] = (n[k - 1] & top) | (top ^ (top >> 1));
            let mut whole = LimbRed::new(&n);
            let mut steps = whole.clone();
            steps.mu.clear();
            if whole.mu.is_empty() {
                // Below the threshold of the source: the reciprocal as the source computes it.
                let s = n[k - 1].leading_zeros();
                let d: Vec<u64> = (0..k)
                    .map(|i| if s == 0 { n[i] } else { (n[i] << s) | if i > 0 { n[i - 1] >> (64 - s) } else { 0 } })
                    .collect();
                let (mut q, mut r) = (Vec::new(), Vec::new());
                nat::div_rem_into(&mut q, &mut r, &vec![u64::MAX; 2 * k + 1], &d, &mut Vec::new());
                q.truncate(k + 1);
                whole.mu = q;
            }
            for extra in [0usize, 1] {
                // 64 dividends below n²·2^(64·extra) / 2, so that the branches are not learnt.
                let xs: Vec<Vec<u64>> = (0..64)
                    .map(|_| {
                        let (mut a, mut b) = (rng.limbs(k), rng.limbs(k));
                        a[k - 1] &= top >> 1;
                        b[k - 1] &= top >> 1;
                        let mut x = vec![0u64; 2 * k + extra];
                        nat::mul_to(&mut x[..2 * k], &a, &b, &mut Vec::new());
                        if extra == 1 {
                            x[2 * k] = rng.next() & (top >> 1) & 0xff;
                        }
                        x
                    })
                    .collect();
                let (mut o1, mut o2) = (vec![0u64; k], vec![0u64; k]);
                for x in &xs {
                    whole.reduce(x, &mut o1);
                    steps.reduce(x, &mut o2);
                    assert!(o1 == o2, "the two remainders agree: {k} limbs");
                }
                let (x, y) = ab(
                    samples,
                    || {
                        for x in &xs {
                            whole.reduce(x, &mut o1);
                        }
                    },
                    || {
                        for x in &xs {
                            steps.reduce(x, &mut o2);
                        }
                    },
                );
                let p = format!("{k} limbs, {name}, {} limbs to reduce", 2 * k + extra);
                row("reduce", "remainder by the whole reciprocal", &p, x / 64.0, "remainder by quotient limbs", y / 64.0, note);
            }
        }
    }
}

/// The division of `2k` limbs by `k` normalized ones, quotient and remainder, `nat::div_qr`
/// against GMP's `mpn_tdiv_qr`: 64 dividends a size, each copied first by both, as ours divides
/// in place.
fn division_time(samples: usize) {
    let mut rng = Rng(59);
    let note = "same work: quotient and remainder of 2k limbs by k normalized limbs, the dividend copied first by both; ns a division";
    for k in [3usize, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let mut d = rng.limbs(k);
        d[k - 1] |= 1 << 63;
        let xs: Vec<Vec<u64>> = (0..64).map(|_| rng.limbs(2 * k)).collect();
        let (mut n1, mut q1, mut sc) = (vec![0u64; 2 * k], vec![0u64; k], Vec::new());
        let (mut n2, mut q2, mut r2) = (vec![0u64; 2 * k], vec![0u64; k + 1], vec![0u64; k]);
        for x in &xs {
            n1.copy_from_slice(x);
            let top = nat::div_qr(&mut q1, &mut n1, &d, &mut sc);
            // SAFETY: the lengths are those `mpn_tdiv_qr` asks for.
            unsafe { mpn_tdiv_qr(q2.as_mut_ptr(), r2.as_mut_ptr(), 0, x.as_ptr(), 2 * k as i64, d.as_ptr(), k as i64) };
            assert!(q1[..] == q2[..k] && u64::from(top) == q2[k] && n1[..k] == r2[..], "the two divisions agree: {k} limbs");
        }
        let (x, y) = ab(
            samples,
            || {
                for x in &xs {
                    n1.copy_from_slice(x);
                    std::hint::black_box(nat::div_qr(&mut q1, &mut n1, &d, &mut sc));
                }
            },
            || {
                for x in &xs {
                    n2.copy_from_slice(x);
                    // SAFETY: as above.
                    unsafe { mpn_tdiv_qr(q2.as_mut_ptr(), r2.as_mut_ptr(), 0, n2.as_ptr(), 2 * k as i64, d.as_ptr(), k as i64) };
                }
            },
        );
        row("division", "nat::div_qr", &format!("{} limbs by {k}", 2 * k), x / 64.0, "GMP mpn_tdiv_qr", y / 64.0, note);
    }
}

fn number_of(l: &[u64]) -> crate::math::numbers::Number {
    use crate::math::numbers::{ByteOrder, Number};
    let mut v = Vec::with_capacity(8 * l.len());
    for w in l {
        v.extend_from_slice(&w.to_le_bytes());
    }
    Number::new(v, ByteOrder::LittleEndian)
}

// The Jacobi state of the nt area's modular/jacobi.rs (bit 0 the sign, bits 1-2 a mod 4, bits 3-4
// b mod 4, bit 5 a is the denominator), rebuilt here to drive `nat::euclid_steps`.
const fn jstep(s: u8, a_reduced: bool, q: u8) -> u8 {
    let mut e = s & 1;
    let xa = (s >> 1) & 3;
    let xb = (s >> 3) & 3;
    let mut den_a = (s >> 5) & 1 == 1;
    let (mut r, t) = if a_reduced { (xa, xb) } else { (xb, xa) };
    let reduced_is_den = den_a == a_reduced;
    if !reduced_is_den {
        r = (r + 16 - (q * t) % 4) % 4;
    } else if t & 1 == 1 {
        if r == 3 && t == 3 { e ^= 1; }
        den_a = !den_a;
        r = (r + 16 - (q * t) % 4) % 4;
    } else {
        let mut k = 0;
        while k < q {
            let d = r;
            let next = (d + 4 - t) % 4;
            if d == 3 { e ^= 1; }
            if d == 3 && next == 3 { e ^= 1; }
            r = next;
            k += 1;
        }
    }
    let (xa, xb) = if a_reduced { (r, t) } else { (t, r) };
    e | (xa << 1) | (xb << 3) | ((den_a as u8) << 5)
}
const JT: [u8; 512] = {
    let mut t = [0u8; 512];
    let mut i = 0;
    while i < 512 {
        t[i] = jstep((i >> 3) as u8, (i >> 2) & 1 == 1, (i & 3) as u8);
        i += 1;
    }
    t
};

fn jacobi_steps(x: &[u64], y: &[u64]) -> i32 {
    let mut s = (((x[0] & 3) << 1) | ((y[0] & 3) << 3)) as u8;
    let one = nat::euclid_steps(x, y, |ar, q| {
        s = JT[(usize::from(s) << 3) | (usize::from(ar) << 2) | (q & 3) as usize];
    });
    if one { 1 - 2 * i32::from(s & 1) } else { 0 }
}

fn gmp_jacobi(x: &[u64], y: &[u64]) -> i32 {
    let (a, b) = (Z::from_limbs(x), Z::from_limbs(y));
    unsafe { mpz_jacobi(&a.0, &b.0) }
}

fn jac_check(lo: usize, hi: usize, count: usize) {
    let mut rng = Rng(77);
    let (mut bad, mut zero, mut minus) = (0, 0, 0);
    for it in 0..count {
        let n = lo + it % (hi - lo + 1);
        let mut y = if it % 5 == 0 { rng.edgy(n) } else { rng.limbs(n) };
        y[0] |= 1;
        if y[n - 1] == 0 { y[n - 1] = 1; }
        let mut x = match it % 7 {
            0 => { let mut v = rng.limbs(n); v[n - 1] = 0; v }
            1 => { // a common factor: x = y * small mod-ish: take x = y - 2*small
                let mut v = y.clone(); v[0] = v[0].wrapping_sub(6); v }
            2 => rng.edgy(n),
            _ => rng.limbs(n),
        };
        if it % 11 == 0 { // force a common factor 3
            let k = (it % 3) as u64;
            let _ = k;
        }
        // keep x < y for the nt convention (not needed by euclid_steps).
        if x.iter().rev().cmp(y.iter().rev()) != std::cmp::Ordering::Less {
            x[n - 1] = y[n - 1] / 2;
        }
        let ours = jacobi_steps(&x, &y);
        let g = gmp_jacobi(&x, &y);
        if ours == 0 { zero += 1; }
        if ours == -1 { minus += 1; }
        if ours != g {
            bad += 1;
            if bad < 10 { eprintln!("BAD jacobi n={n} ours={ours} gmp={g}"); }
        }
    }
    println!("jac-check: {count} cases {lo}..={hi} limbs, {bad} bad ({zero} zero, {minus} minus one)");
}

fn jac_time(samples: usize) {
    let mut rng = Rng(3);
    for &n in JACOBI {
        let mut y = rng.limbs(n);
        y[0] |= 1;
        let mut x = rng.limbs(n);
        x[n - 1] >>= 1;
        y[n - 1] |= 1 << 63;
        let (xn, yn) = (number_of(&x), number_of(&y));
        let j = gmp_jacobi(&x, &y);
        assert_eq!(jacobi_steps(&x, &y), j, "euclid_steps Jacobi against GMP, {n} limbs");
        assert_eq!(xn.jacobi(&yn), j, "Number::jacobi against GMP, {n} limbs");
        let (za, zb) = (Z::from_limbs(&x), Z::from_limbs(&y));
        let p = format!("{n} limbs random");
        let (a, b) = ab(samples, || { std::hint::black_box(xn.jacobi(&yn)); }, || { std::hint::black_box(unsafe { mpz_jacobi(&za.0, &zb.0) }); });
        row("quadratic", "x.jacobi(&y)", &p, a, "GMP mpz_jacobi", b, "same symbol checked");
        let (a, b) = ab(samples, || { std::hint::black_box(jacobi_steps(&x, &y)); }, || { std::hint::black_box(unsafe { mpz_jacobi(&za.0, &zb.0) }); });
        row("quadratic", "Jacobi by nat::euclid_steps", &p, a, "GMP mpz_jacobi", b, "white-box: the pub(crate) kernel with the nt area's state table; same symbol checked");
    }
}

fn cf_time(samples: usize) {
    use crate::math::numbers::{ByteOrder, quotients, quotients_into};
    let mut rng = Rng(66);
    for &n in CF {
        let mut a = rng.limbs(n);
        a[n - 1] |= 1 << 63;
        let b = rng.limbs(n - 1);
        let (an, bn) = (number_of(&a), number_of(&b));
        let mut v1 = Vec::new();
        let mut v2 = Vec::new();
        quotients(&an, &bn, ByteOrder::LittleEndian, &mut v1);
        quotients_into(&an, &bn, ByteOrder::LittleEndian, &mut v2, 0);
        assert!(v1.len() == v2.len() && v1.iter().zip(&v2).all(|(p, q)| p == q), "quotients_into against quotients, {n} limbs");
        let (x, y) = ab(samples, || { quotients_into(&an, &bn, ByteOrder::LittleEndian, &mut v2, 0); }, || { v1.clear(); quotients(&an, &bn, ByteOrder::LittleEndian, &mut v1); });
        row("gcd", "quotients_into (reused vectors)", &format!("{n} limbs, {} terms", v2.len()), x, "quotients into a cleared Vec (new terms)", y, "white-box: both pub(crate); the same terms checked");
    }
}
