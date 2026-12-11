//! `numbers-wb tune [SAMPLES]`, in a build with `--cfg a_tune`: where each method of `Number`'s
//! products and divisions overtakes the one below it on this machine.
//!
//! The thresholds between the methods are constants of the crate, measured on an Apple M4 Max.
//! A tuning build reads them as values instead (`numbers::tune`), and for each one in turn, from
//! the shortest operands up, this times the operation it decides at a range of sizes twice: with
//! the threshold out of reach, so that the method below it runs, and with the threshold at that
//! size, so that the method above it runs on top of the ones already placed. The crossover it
//! then keeps, for the thresholds after it, is the size from which taking the method above costs
//! the least over the whole range (each size weighed the same, and the method above charged one
//! percent more, so that two methods as fast as each other keep the simpler one). The rows are the scoreboards':
//! `ours_ns` the method above, `ref_ns` the method below, and the crossover kept is printed to
//! the standard error.
use crate::math::numbers::{ByteOrder, Divisor, from_limbs, nat, tune};
use crate::probe::{Rng, ab};

/// A threshold no size reaches (and that the sums of the derived thresholds do not overflow).
const OFF: usize = usize::MAX / 8;

#[derive(Clone, Copy)]
enum Kind {
    /// `n` limbs by `n`.
    Mul,
    /// `2n` limbs by `n`.
    MulTwice,
    /// `n` limbs squared.
    Sqr,
    /// The high half of `n` limbs by `n`.
    MulHigh,
    /// The high half of `n` limbs squared.
    SqrHigh,
    /// `2n` limbs by `n`, quotient and remainder.
    DivQr,
    /// `9n` limbs by `n`, quotient and remainder, Newton's method allowed for any quotient.
    DivLong,
    /// `1024 + n` limbs by 1024, quotient and remainder.
    DivBy1024,
    /// A [`Divisor`] of `n` limbs made and a number of `2n` divided by it, by Newton's method
    /// whatever the sizes: the inverse of all its limbs, whose products modulo `B^m - 1` share
    /// no operand.
    Prepare,
    /// `2n` limbs by a [`Divisor`] of `n` made once, quotient and remainder.
    Prepared,
    /// `9n` limbs by `n`, quotient and remainder, by Newton's method whatever the sizes: several
    /// blocks, whose products share the inverse and the divisor.
    NewtonLong,
}

struct Threshold {
    name: &'static str,
    kind: Kind,
    what: &'static str,
    lo: usize,
    hi: usize,
    /// The sizes go up by this, or by a tenth of the size when it is 0.
    step: usize,
    /// Newton's method with its products modulo `B^m - 1` folded, and none by the transforms: a
    /// second look at its thresholds, which leaves them as the first one placed them.
    folded: bool,
}

const fn t(name: &'static str, kind: Kind, what: &'static str, lo: usize, hi: usize, step: usize) -> Threshold {
    Threshold { name, kind, what, lo, hi, step, folded: false }
}

const THRESHOLDS: &[Threshold] = &[
    t("KARATSUBA_MUL", Kind::Mul, "mul n x n: Karatsuba over schoolbook", 8, 64, 2),
    t("KARATSUBA_SQR", Kind::Sqr, "sqr n: Karatsuba over schoolbook", 16, 120, 4),
    t("TOOM3_MUL", Kind::Mul, "mul n x n: Toom-3 over Karatsuba", 60, 240, 6),
    t("TOOM3_SQR", Kind::Sqr, "sqr n: Toom-3 over Karatsuba", 80, 320, 8),
    t("TOOM4_MUL", Kind::Mul, "mul n x n: Toom-4 over Toom-3", 128, 512, 12),
    t("TOOM4_SQR", Kind::Sqr, "sqr n: Toom-4 over Toom-3", 128, 512, 12),
    t("FFT_MUL", Kind::Mul, "mul n x n: transforms over Toom", 200, 150_000, 0),
    t("FFT_SQR", Kind::Sqr, "sqr n: transforms over Toom", 200, 150_000, 0),
    t("FFT_MUL_UNBALANCED", Kind::MulTwice, "mul 2n x n: transforms over Toom", 100, 75_000, 0),
    t("MULHIGH_DC", Kind::MulHigh, "mulhigh n: Mulders over rows", 16, 160, 6),
    t("SQRHIGH_DC", Kind::SqrHigh, "sqrhigh n: Mulders over rows", 9, 48, 1),
    t("DC_DIV", Kind::DivQr, "div_qr 2n / n: divide and conquer over schoolbook", 12, 120, 4),
    // Before the thresholds of Newton's method, which it is then measured with.
    t(
        "CYCLIC_MIN_SHARED",
        Kind::NewtonLong,
        "div_qr 9n / n by Newton: products modulo B^m - 1 by the transforms over folded ones",
        40,
        3000,
        0,
    ),
    t(
        "CYCLIC_MIN",
        Kind::Prepare,
        "Divisor of n limbs made, 2n / n by it: the inverse's last step by the transforms over folded",
        60,
        12_000,
        0,
    ),
    t("MU_DIV", Kind::DivLong, "div_qr 9n / n: Newton over divide and conquer", 32, 3000, 0),
    t("MU_QUOTIENT", Kind::DivBy1024, "div_qr (1024 + n) / 1024: Newton over divide and conquer", 128, 30_000, 0),
    t("MU_PREPARED", Kind::Prepared, "2n / n by a Divisor made once: Newton over divide and conquer", 32, 3000, 0),
    Threshold {
        folded: true,
        ..t("MU_DIV", Kind::DivLong, "div_qr 9n / n: Newton with folded products over divide and conquer", 32, 3000, 0)
    },
    Threshold {
        folded: true,
        ..t("MU_QUOTIENT", Kind::DivBy1024, "div_qr (1024 + n) / 1024: Newton with folded products over divide and conquer", 128, 30_000, 0)
    },
];

/// One run of the operation of `kind` at size `n`, over operands made once.
fn operation(kind: Kind, n: usize, rng: &mut Rng) -> Box<dyn FnMut()> {
    let mut scratch = Vec::new();
    let normalized = |rng: &mut Rng, n: usize| {
        let mut d = rng.limbs(n);
        d[n - 1] |= 1 << 63;
        d
    };
    match kind {
        Kind::Mul | Kind::MulTwice => {
            let nx = if matches!(kind, Kind::Mul) { n } else { 2 * n };
            let (x, y) = (rng.limbs(nx), rng.limbs(n));
            let mut r = vec![0; nx + n];
            Box::new(move || {
                nat::mul_to(&mut r, &x, &y, &mut scratch);
                std::hint::black_box(&r);
            })
        }
        Kind::Sqr => {
            let x = rng.limbs(n);
            let mut r = vec![0; 2 * n];
            Box::new(move || {
                nat::sqr_to(&mut r, &x, &mut scratch);
                std::hint::black_box(&r);
            })
        }
        Kind::MulHigh => {
            let (x, y) = (rng.limbs(n), rng.limbs(n));
            let mut r = vec![0; 2 * n];
            Box::new(move || {
                nat::mulhigh_to(&mut r, &x, &y, &mut scratch);
                std::hint::black_box(&r);
            })
        }
        Kind::SqrHigh => {
            let x = rng.limbs(n);
            let mut r = vec![0; 2 * n];
            Box::new(move || {
                nat::sqrhigh_to(&mut r, &x, &mut scratch);
                std::hint::black_box(&r);
            })
        }
        Kind::Prepare | Kind::Prepared => {
            let d = from_limbs(&normalized(rng, n), ByteOrder::LittleEndian);
            let a = from_limbs(&rng.limbs(2 * n), ByteOrder::LittleEndian);
            if matches!(kind, Kind::Prepare) {
                Box::new(move || {
                    std::hint::black_box(Divisor::new(&d).div_rem(&a));
                })
            } else {
                // One divisor for each method: what it prepares, it keeps.
                let mut divisor = None;
                Box::new(move || {
                    let divisor = divisor.get_or_insert_with(|| Divisor::new(&d));
                    std::hint::black_box(divisor.div_rem(&a));
                })
            }
        }
        Kind::DivQr | Kind::DivLong | Kind::DivBy1024 | Kind::NewtonLong => {
            let (dn, qn) = match kind {
                Kind::DivLong | Kind::NewtonLong => (n, 8 * n),
                Kind::DivBy1024 => (1024, n),
                _ => (n, n),
            };
            let d = normalized(rng, dn);
            let a = rng.limbs(dn + qn);
            let mut work = a.clone();
            let mut q = vec![0; qn];
            Box::new(move || {
                // The division overwrites its dividend: both methods pay for the same copy.
                work.copy_from_slice(&a);
                std::hint::black_box(nat::div_qr(&mut q, &mut work, &d, &mut scratch));
                std::hint::black_box(&q);
            })
        }
    }
}

pub fn main(samples: usize) {
    let only = std::env::var("NUMBERS_FILTER").unwrap_or_default();
    let mut rng = Rng(0x7a11_5eed);
    // What was kept for the thresholds that a later one moves aside while it is placed (0: the
    // constant).
    let (mut kept_fft_mul, mut kept_divisor, mut kept_quotient) = (0, 0, 0);
    let (mut kept_cyclic, mut kept_shared) = (0, 0);
    for th in THRESHOLDS {
        if !only.is_empty() && !only.split(',').any(|o| o == th.name) {
            continue;
        }
        // Newton's method for any quotient while its divisor's threshold is placed.
        if matches!(th.kind, Kind::DivLong) {
            tune::set("MU_QUOTIENT", 3);
        }
        // The balanced product's threshold out of the way of the unbalanced one's.
        if matches!(th.kind, Kind::MulTwice) {
            tune::set("FFT_MUL", OFF);
        }
        if th.folded {
            tune::set("CYCLIC_MIN", OFF);
            tune::set("CYCLIC_MIN_SHARED", OFF);
        }
        // Newton's method for any division while the way of its products is placed, and the
        // shared products folded while the others are.
        if matches!(th.kind, Kind::NewtonLong) {
            tune::set("MU_DIV", 3);
            tune::set("MU_QUOTIENT", 3);
            // The inverse the same on both sides.
            tune::set("CYCLIC_MIN", OFF);
        }
        if matches!(th.kind, Kind::Prepare) {
            tune::set("MU_PREPARED", 3);
        }
        let mut sizes = Vec::new();
        let mut n = th.lo;
        while n <= th.hi {
            sizes.push(n);
            n += if th.step > 0 { th.step } else { (n / 10).max(1) };
        }
        let mut times = Vec::new();
        for &n in &sizes {
            let mut below = operation(th.kind, n, &mut Rng(rng.next()));
            let mut above = operation(th.kind, n, &mut Rng(rng.0));
            rng.next();
            let (tb, ta) = ab(
                samples,
                || {
                    tune::set(th.name, n);
                    above();
                },
                || {
                    tune::set(th.name, OFF);
                    below();
                },
            );
            println!(
                "tune\t{}{}\t{}\tn={n}\t{tb:.4e}\tthe method below\t{ta:.4e}\t{:.3}\t",
                th.name,
                if th.folded { "/folded" } else { "" },
                th.what,
                tb / ta
            );
            times.push((ta, tb));
        }
        // The cut that costs the least: the method below before it, the one above from it.
        let cost = |cut: usize| -> f64 {
            times
                .iter()
                .enumerate()
                .map(|(i, &(ta, tb))| if i < cut { ta } else { 1.01 * tb } / ta.min(tb))
                .sum()
        };
        let cut = (0..=sizes.len()).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap();
        if matches!(th.kind, Kind::DivLong) {
            tune::set("MU_QUOTIENT", kept_quotient);
        }
        if matches!(th.kind, Kind::MulTwice) {
            tune::set("FFT_MUL", kept_fft_mul);
        }
        if matches!(th.kind, Kind::NewtonLong) {
            tune::set("MU_DIV", 0);
            tune::set("MU_QUOTIENT", 0);
            tune::set("CYCLIC_MIN", 0);
        }
        if matches!(th.kind, Kind::Prepare) {
            tune::set("MU_PREPARED", 0);
        }
        if th.folded {
            tune::set("CYCLIC_MIN", kept_cyclic);
            tune::set("CYCLIC_MIN_SHARED", kept_shared);
            tune::set(th.name, if th.name == "MU_DIV" { kept_divisor } else { kept_quotient });
            eprintln!("{} (folded products): {}", th.name, if cut == sizes.len() { "not ahead".to_string() } else { sizes[cut].to_string() });
            continue;
        }
        match th.name {
            "FFT_MUL" => kept_fft_mul = if cut == sizes.len() { 0 } else { sizes[cut] },
            "CYCLIC_MIN" => kept_cyclic = if cut == sizes.len() { 0 } else { sizes[cut] },
            "CYCLIC_MIN_SHARED" => kept_shared = if cut == sizes.len() { 0 } else { sizes[cut] },
            "MU_DIV" => kept_divisor = if cut == sizes.len() { 0 } else { sizes[cut] },
            "MU_QUOTIENT" => kept_quotient = if cut == sizes.len() { 0 } else { sizes[cut] },
            _ => {}
        }
        if cut == sizes.len() {
            // Never ahead in the range: the constant stays.
            tune::set(th.name, 0);
            eprintln!("{}: not ahead up to {}", th.name, th.hi);
        } else {
            tune::set(th.name, sizes[cut]);
            eprintln!("{}: {}{}", th.name, sizes[cut], if cut == 0 { " or below" } else { "" });
        }
    }
}
