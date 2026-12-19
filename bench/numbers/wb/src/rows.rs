//! The row kernel of the division (`r -= x * y` over `n` limbs, the borrow limb returned) on
//! x86-64, timed in its two forms side by side: the one pass of the source and the two passes it
//! had before, both copied here (the source's kernel is private to the division), and GMP's
//! `mpn_submul_1` beside the one pass.
//!
//! Two shapes of work: 64 rows over the same limbs, and the rows of a division (`n` rows of `n`
//! limbs, each one limb below the last, as the schoolbook division subtracts them).
//!
//! [`steps_time`] times what a division waits for: each of its rows takes its multiplier, the
//! quotient limb, from the borrow of the row before, so the rows cannot overlap. The rows of a
//! division with each multiplier made from the last borrow against the same rows with the
//! multipliers known beforehand, for the three kernels, and the quotient limb's own step
//! (`div_3by2`) each waiting for the remainder of the last against steps apart.
use crate::gmp::{Limb, mpn_submul_1};
use crate::math::numbers::nat;
use crate::probe::{Rng, ab, row};
use core::arch::asm;

/// The one pass: the kernel of the source as it stands.
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn one_pass(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let borrow: u64;
    // SAFETY: the loops read limbs `0..n` of `x` and `r` and write limbs `0..n` of `r`; the asm uses
    // no stack and names every register it writes. `lea`, `mov` and `mulx` leave the flags as
    // they were, and no flag is read across a `dec`.
    unsafe {
        asm!(
            // The count of single steps, `n mod 4`, and of steps of four, `n / 4`, each one more,
            // as each loop is entered at its closing `dec`; then the high limb `hp` and the
            // borrow `b` (0 or all ones) cleared.
            "mov {h2}, {n}",
            "and {h2}, 3",
            "inc {h2}",
            "shr {n}, 2",
            "inc {n}",
            "xor {hp:e}, {hp:e}",
            "xor {b:e}, {b:e}",
            "jmp 3f",
            "2:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "add {l0}, {hp}",
            "adc {h0}, 0",
            "mov {hp}, {h0}",
            "add {b}, {b}",
            "sbb qword ptr [{rp}], {l0}",
            "sbb {b}, {b}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "3:",
            "dec {h2}",
            "jnz 2b",
            "jmp 5f",
            "4:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "add {l0}, {hp}",
            "mulx {h1}, {l1}, qword ptr [{xp} + 8]",
            "adc {l1}, {h0}",
            "mulx {h2}, {l2}, qword ptr [{xp} + 16]",
            "adc {l2}, {h1}",
            "mulx {hp}, {l3}, qword ptr [{xp} + 24]",
            "adc {l3}, {h2}",
            "adc {hp}, 0",
            "add {b}, {b}",
            "sbb qword ptr [{rp}], {l0}",
            "sbb qword ptr [{rp} + 8], {l1}",
            "sbb qword ptr [{rp} + 16], {l2}",
            "sbb qword ptr [{rp} + 24], {l3}",
            "sbb {b}, {b}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "5:",
            "dec {n}",
            "jnz 4b",
            // The last borrow joins the high limb, which stays below B.
            "sub {hp}, {b}",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y,
            hp = out(reg) borrow,
            b = out(reg) _,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _,
            options(nostack),
        );
    }
    borrow
}

/// The one pass with each subtraction from the row as a load, a subtraction in a register and a
/// store, where the kernel of the source subtracts into memory: a candidate.
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn one_pass_split(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let borrow: u64;
    // SAFETY: the loops read limbs `0..n` of `x` and `r` and write limbs `0..n` of `r`; the asm uses
    // no stack and names every register it writes. `lea`, `mov` and `mulx` leave the flags as
    // they were, and no flag is read across a `dec`.
    unsafe {
        asm!(
            // The count of single steps, `n mod 4`, and of steps of four, `n / 4`, each one more,
            // as each loop is entered at its closing `dec`; then the high limb `hp` and the
            // borrow `b` (0 or all ones) cleared.
            "mov {h2}, {n}",
            "and {h2}, 3",
            "inc {h2}",
            "shr {n}, 2",
            "inc {n}",
            "xor {hp:e}, {hp:e}",
            "xor {b:e}, {b:e}",
            "jmp 3f",
            "2:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "add {l0}, {hp}",
            "adc {h0}, 0",
            "mov {hp}, {h0}",
            "add {b}, {b}",
            "mov {h0}, qword ptr [{rp}]",
            "sbb {h0}, {l0}",
            "mov qword ptr [{rp}], {h0}",
            "sbb {b}, {b}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "3:",
            "dec {h2}",
            "jnz 2b",
            "jmp 5f",
            "4:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "add {l0}, {hp}",
            "mulx {h1}, {l1}, qword ptr [{xp} + 8]",
            "adc {l1}, {h0}",
            "mulx {h2}, {l2}, qword ptr [{xp} + 16]",
            "adc {l2}, {h1}",
            "mulx {hp}, {l3}, qword ptr [{xp} + 24]",
            "adc {l3}, {h2}",
            "adc {hp}, 0",
            "add {b}, {b}",
            "mov {h0}, qword ptr [{rp}]",
            "sbb {h0}, {l0}",
            "mov qword ptr [{rp}], {h0}",
            "mov {h1}, qword ptr [{rp} + 8]",
            "sbb {h1}, {l1}",
            "mov qword ptr [{rp} + 8], {h1}",
            "mov {h2}, qword ptr [{rp} + 16]",
            "sbb {h2}, {l2}",
            "mov qword ptr [{rp} + 16], {h2}",
            "mov {h0}, qword ptr [{rp} + 24]",
            "sbb {h0}, {l3}",
            "mov qword ptr [{rp} + 24], {h0}",
            "sbb {b}, {b}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "5:",
            "dec {n}",
            "jnz 4b",
            // The last borrow joins the high limb, which stays below B.
            "sub {hp}, {b}",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y,
            hp = out(reg) borrow,
            b = out(reg) _,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _,
            options(nostack),
        );
    }
    borrow
}

/// A candidate with ADX: the products summed along the carry flag (`adcx`) and `r + !p + 1`
/// along the overflow flag (`adox`), both chains running through the whole row, with no flag
/// saved between the steps.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn two_flags(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let borrow: u64;
    // SAFETY: the loops read limbs `0..n` of `x` and `r` and write limbs `0..n` of `r`; the asm uses
    // no stack and names every register it writes. `lea`, `mov`, `not`, `mulx`, `jrcxz` and
    // `setcc` leave the flags as they were; `adcx` reads and writes the carry flag alone, `adox`
    // the overflow flag alone.
    unsafe {
        asm!(
            // The counts of single steps, `n mod 4` in `rcx`, and of steps of four, `n / 4`; the
            // high limb cleared; then the carry flag cleared and the overflow flag set (127 + 1
            // in a byte), the one that `r + !p + 1` starts from.
            "mov rcx, {n}",
            "and ecx, 3",
            "shr {n}, 2",
            "xor {hp:e}, {hp:e}",
            "mov {l0:e}, 127",
            "add {l0:l}, 1",
            "2:",
            "jrcxz 3f",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "adcx {l0}, {hp}",
            "mov {hp}, {h0}",
            "not {l0}",
            "adox {l0}, qword ptr [{rp}]",
            "mov qword ptr [{rp}], {l0}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "lea rcx, [rcx - 1]",
            "jmp 2b",
            "3:",
            "mov rcx, {n}",
            "4:",
            "jrcxz 5f",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "adcx {l0}, {hp}",
            "mulx {hp}, {l1}, qword ptr [{xp} + 8]",
            "adcx {l1}, {h0}",
            "mulx {h0}, {l2}, qword ptr [{xp} + 16]",
            "adcx {l2}, {hp}",
            "mulx {hp}, {l3}, qword ptr [{xp} + 24]",
            "adcx {l3}, {h0}",
            "not {l0}",
            "adox {l0}, qword ptr [{rp}]",
            "mov qword ptr [{rp}], {l0}",
            "not {l1}",
            "adox {l1}, qword ptr [{rp} + 8]",
            "mov qword ptr [{rp} + 8], {l1}",
            "not {l2}",
            "adox {l2}, qword ptr [{rp} + 16]",
            "mov qword ptr [{rp} + 16], {l2}",
            "not {l3}",
            "adox {l3}, qword ptr [{rp} + 24]",
            "mov qword ptr [{rp} + 24], {l3}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "lea rcx, [rcx - 1]",
            "jmp 4b",
            "5:",
            // The borrow limb: the last high limb, the carry of the products, and one unless
            // the sums carried out (the overflow flag), which stays below B.
            "mov {l0:e}, 0",
            "mov {l1:e}, 0",
            "setc {l0:l}",
            "seto {l1:l}",
            "lea {hp}, [{hp} + {l0} + 1]",
            "sub {hp}, {l1}",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y, out("rcx") _,
            hp = out(reg) borrow,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _,
            options(nostack),
        );
    }
    borrow
}

/// The two passes: the kernel of the source before the one pass.
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn two_passes(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let borrow: u64;
    // SAFETY: the loops read limbs `0..n` of `x` and `r` and write limbs `0..n` of `r`; the asm uses
    // no stack and names every register it writes. `dec`, `lea`, `mov` and `mulx` leave the carry
    // flag as it was.
    unsafe {
        asm!(
            // The count of single steps, `n mod 4`, and of steps of four, `n / 4`, each one more,
            // as each loop is entered at its closing `dec`; then the borrow and `hp` cleared.
            "mov {h3}, {n}",
            "and {h3}, 3",
            "inc {h3}",
            "shr {n}, 2",
            "inc {n}",
            "xor {hp:e}, {hp:e}",
            "jmp 3f",
            "2:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "sbb qword ptr [{rp}], {l0}",
            "adc {h0}, 0",
            "sub qword ptr [{rp}], {hp}",
            "mov {hp}, {h0}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "3:",
            "dec {h3}",
            "jnz 2b",
            "jmp 5f",
            "4:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "mulx {h1}, {l1}, qword ptr [{xp} + 8]",
            "mulx {h2}, {l2}, qword ptr [{xp} + 16]",
            "mulx {h3}, {l3}, qword ptr [{xp} + 24]",
            "sbb qword ptr [{rp}], {l0}",
            "sbb qword ptr [{rp} + 8], {l1}",
            "sbb qword ptr [{rp} + 16], {l2}",
            "sbb qword ptr [{rp} + 24], {l3}",
            "adc {h3}, 0",
            "sub qword ptr [{rp}], {hp}",
            "sbb qword ptr [{rp} + 8], {h0}",
            "sbb qword ptr [{rp} + 16], {h1}",
            "sbb qword ptr [{rp} + 24], {h2}",
            "mov {hp}, {h3}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "5:",
            "dec {n}",
            "jnz 4b",
            "adc {hp}, 0",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y,
            hp = out(reg) borrow,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _, h3 = out(reg) _,
            options(nostack),
        );
    }
    borrow
}

unsafe fn gmp_row(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded.
    unsafe { mpn_submul_1(r, x, n as i64, y) }
}

type Kernel = unsafe fn(*mut u64, *const u64, usize, u64) -> u64;

/// 64 rows over the same `n` limbs; the borrows are summed so that none is dropped.
fn same(f: Kernel, r: &mut [u64], x: &[u64], ys: &[u64]) -> u64 {
    let mut s = 0u64;
    for &y in ys {
        // SAFETY: `r` and `x` hold the `n` limbs, apart; BMI2 was checked by the caller.
        s = s.wrapping_add(unsafe { f(r.as_mut_ptr(), x.as_ptr(), x.len(), y) });
    }
    s
}

/// The rows of a division: `n` rows of `n` limbs over `2n` limbs, from the top down.
fn sliding(f: Kernel, r: &mut [u64], x: &[u64], ys: &[u64]) -> u64 {
    let n = x.len();
    let mut s = 0u64;
    for j in (0..n).rev() {
        // SAFETY: limbs `j..j + n` lie within the `2n` of `r`; BMI2 was checked by the caller.
        s = s.wrapping_add(unsafe { f(r.as_mut_ptr().add(j), x.as_ptr(), n, ys[j % ys.len()]) });
    }
    s
}

pub fn time(samples: usize) {
    if !std::is_x86_feature_detected!("bmi2") {
        return;
    }
    let mut rng = Rng(47);
    let kernels: [Kernel; 3] = [one_pass, two_passes, gmp_row];
    let note1 = "not a comparison: the row kernel of the division in one pass over the row (the source) against the two passes it had before; below 1 the one pass is the faster";
    let note2 = "same work: r -= x * y over n limbs, the borrow limb returned; ns a row";
    for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 48, 64] {
        let x = rng.limbs(n);
        let ys = rng.limbs(64);
        let start = rng.limbs(2 * n);
        // The three agree on both shapes of work.
        let mut got = Vec::new();
        for f in kernels {
            let (mut a, mut b) = (start[..n].to_vec(), start.clone());
            let (sa, sb) = (same(f, &mut a, &x, &ys), sliding(f, &mut b, &x, &ys));
            got.push((a, b, sa, sb));
        }
        assert!(got[0] == got[1] && got[0] == got[2], "the row kernels agree: {n} limbs");
        let p = format!("{n} limbs");
        for (shape, rows) in [("64 rows over the same limbs", 64usize), ("the rows of a division", n)] {
            let run = |f: Kernel, r: &mut Vec<u64>| {
                std::hint::black_box(if rows == 64 { same(f, r, &x, &ys) } else { sliding(f, r, &x, &ys) });
            };
            let len = if rows == 64 { n } else { 2 * n };
            let (mut a, mut b) = (start[..len].to_vec(), start[..len].to_vec());
            let (t1, t2) = ab(samples, || run(one_pass, &mut a), || run(two_passes, &mut b));
            let (mut a, mut b) = (start[..len].to_vec(), start[..len].to_vec());
            let (t3, t4) = ab(samples, || run(one_pass, &mut a), || run(gmp_row, &mut b));
            let (rows, q) = (rows as f64, format!("{p}, {shape}"));
            row("reduce", "row kernel in one pass", &q, t1 / rows, "row kernel in two passes", t2 / rows, note1);
            row("reduce", "row kernel in one pass", &q, t3 / rows, "GMP mpn_submul_1", t4 / rows, note2);
        }
    }
}

/// [`sliding`] with each row's multiplier made from the borrow of the row before, as a division's
/// quotient limb is.
fn waiting(f: Kernel, r: &mut [u64], x: &[u64], ys: &[u64]) -> u64 {
    let n = x.len();
    let mut b = 0u64;
    for j in (0..n).rev() {
        // SAFETY: as for `sliding`.
        b = unsafe { f(r.as_mut_ptr().add(j), x.as_ptr(), n, ys[j % ys.len()] ^ b) };
    }
    b
}

pub fn steps_time(samples: usize) {
    if !std::is_x86_feature_detected!("bmi2") {
        return;
    }
    let mut rng = Rng(53);
    let note = "not a comparison: the rows of a division (n rows of n limbs), each taking its multiplier from the borrow of the row before, against the same rows with the multipliers known beforehand; ns a row, and the ratio is what the waiting costs";
    for n in [4usize, 6, 8, 12, 16, 24, 32, 48] {
        let x = rng.limbs(n);
        let ys = rng.limbs(64);
        let start = rng.limbs(2 * n);
        for (name, f) in [("one pass", one_pass as Kernel), ("two passes", two_passes as Kernel), ("GMP mpn_submul_1", gmp_row as Kernel)] {
            let (mut a, mut b) = (start.clone(), start.clone());
            let (t1, t2) = ab(
                samples,
                || {
                    std::hint::black_box(waiting(f, &mut a, &x, &ys));
                },
                || {
                    std::hint::black_box(sliding(f, &mut b, &x, &ys));
                },
            );
            let rows = n as f64;
            row("division", &format!("rows in {name}, each waiting for the last"), &format!("{n} limbs"), t1 / rows, "the same rows, not waiting", t2 / rows, note);
        }
    }
    // The quotient limb's step: 64 steps of a division by two limbs, each on the remainder of the
    // last, against 64 steps apart.
    let (d1, d0) = (rng.next() | 1 << 63, rng.next());
    let v = nat::invert_3by2(d1, d0);
    let us = rng.limbs(64);
    let tops: Vec<(u64, u64)> = (0..64).map(|_| (rng.next() % d1, rng.next())).collect();
    let (t1, t2) = ab(
        samples,
        || {
            let (mut r1, mut r0, mut s) = (tops[0].0, tops[0].1, 0u64);
            for &u in &us {
                let (q, a, b) = nat::div_3by2(r1, r0, u, d1, d0, v);
                (r1, r0, s) = (a, b, s.wrapping_add(q));
            }
            std::hint::black_box((r1, r0, s));
        },
        || {
            let mut s = 0u64;
            for (&u, &(r1, r0)) in us.iter().zip(&tops) {
                let (q, a, b) = nat::div_3by2(r1, r0, u, d1, d0, v);
                s = s.wrapping_add(q ^ a ^ b);
            }
            std::hint::black_box(s);
        },
    );
    row("division", "quotient limb (div_3by2), each waiting for the last", "64 steps", t1 / 64.0, "the same steps, not waiting", t2 / 64.0, "not a comparison: the step that makes a quotient limb from three limbs by two, on the remainder of the step before against steps apart; ns a step");
}

/// The candidates beside the one pass of the source: the rows of a division waiting for each
/// other and not, as in [`steps_time`], after a check that they agree.
pub fn candidates_time(samples: usize) {
    if !std::is_x86_feature_detected!("bmi2") {
        return;
    }
    let mut rng = Rng(61);
    let mut list: Vec<(&str, Kernel)> = vec![("one pass, loads and stores apart", one_pass_split as Kernel)];
    if std::is_x86_feature_detected!("adx") {
        list.push(("two flags (ADX)", two_flags as Kernel));
    }
    let note = "not a comparison: a candidate row kernel against the one pass of the source on the rows of a division (n rows of n limbs); ns a row, below 1 the candidate is the faster";
    // They agree with the one pass at every length, the borrows too.
    for n in 1usize..=70 {
        let x = rng.limbs(n);
        let ys = rng.limbs(64);
        let start = rng.limbs(2 * n);
        for edge in 0..3 {
            let (x, start) = match edge {
                0 => (x.clone(), start.clone()),
                1 => (vec![u64::MAX; n], vec![0u64; 2 * n]),
                _ => (vec![u64::MAX; n], vec![u64::MAX; 2 * n]),
            };
            let (mut a, mut b) = (start[..n].to_vec(), start.clone());
            let want = (same(one_pass, &mut a, &x, &ys), waiting(one_pass, &mut b, &x, &ys), a, b);
            for &(name, f) in &list {
                let (mut a, mut b) = (start[..n].to_vec(), start.clone());
                let got = (same(f, &mut a, &x, &ys), waiting(f, &mut b, &x, &ys), a, b);
                assert!(got == want, "{name} agrees with the one pass: {n} limbs, case {edge}");
            }
        }
    }
    for n in [2usize, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let x = rng.limbs(n);
        let ys = rng.limbs(64);
        let start = rng.limbs(2 * n);
        for &(name, f) in &list {
            let rows = n as f64;
            let (mut a, mut b) = (start.clone(), start.clone());
            let (t1, t2) = ab(
                samples,
                || {
                    std::hint::black_box(waiting(f, &mut a, &x, &ys));
                },
                || {
                    std::hint::black_box(waiting(one_pass, &mut b, &x, &ys));
                },
            );
            row("division", &format!("rows in {name}, each waiting for the last"), &format!("{n} limbs"), t1 / rows, "rows in one pass, each waiting for the last", t2 / rows, note);
            let (mut a, mut b) = (start.clone(), start.clone());
            let (t1, t2) = ab(
                samples,
                || {
                    std::hint::black_box(sliding(f, &mut a, &x, &ys));
                },
                || {
                    std::hint::black_box(sliding(one_pass, &mut b, &x, &ys));
                },
            );
            row("division", &format!("rows in {name}, not waiting"), &format!("{n} limbs"), t1 / rows, "rows in one pass, not waiting", t2 / rows, note);
        }
    }
}
