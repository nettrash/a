//! The `x86_64` kernel of the division: a row of limb products subtracted from a partial
//! remainder, in inline assembly with `mulx`.
//!
//! One pass over the row, in steps of four limbs with two chains each, both in registers apart
//! from the one subtraction a limb from the row: the low limbs of the four products take the
//! high limbs of the products below them (`add`, `adc`), the carry out of the step folded into its
//! top high limb, which the next step takes; then the four sums are subtracted from the row (`sbb
//! mem, reg`), the borrow between the steps kept in a register (`sbb reg, reg`, and `add reg,
//! reg` to bring it back to the carry flag). The longest chain through a step is six operations
//! on the flags for four limbs.
//!
//! The other kernel is the first version, which subtracts the low and the high limbs of the
//! products from the row in two passes over the same four limbs of memory, the second reading
//! what the first has just written. Which is the faster depends on the CPU: timed side by side
//! on the runners (the rows of a division of 16 to 64 limbs), the one pass took 0.66 to 0.87 of
//! the two passes on a Xeon 6975P-C, the same within 5% on an EPYC 9V45, and 1.04 to 1.25 on an
//! EPYC 9V74. So the two passes run on the CPUs of AMD (and of Hygon, whose cores are AMD's) and
//! the one pass on all others, by the vendor the CPU names, looked up once.
//!
//! Without BMI2 the portable kernel runs.

use core::arch::asm;

#[path = "portable.rs"]
mod portable;

use core::sync::atomic::{AtomicU8, Ordering};

// The kernel of this CPU: 0 until it is looked up.
static KERNEL: AtomicU8 = AtomicU8::new(0);
const PORTABLE: u8 = 1;
const ONE_PASS: u8 = 2;
const TWO_PASSES: u8 = 3;

/// Looks the kernel of this CPU up and keeps it: the portable one without BMI2 (and at the
/// baseline), the two passes on a CPU of AMD or Hygon, the one pass on any other.
#[cold]
#[inline(never)]
fn choose() -> u8 {
    let kernel = if cfg!(a_baseline) || !std::is_x86_feature_detected!("bmi2") {
        PORTABLE
    } else {
        // Leaf 0 of `cpuid` names the vendor in `ebx`, `edx`, `ecx`, twelve bytes in this order.
        let id = core::arch::x86_64::__cpuid(0);
        let name = [
            id.ebx.to_le_bytes(),
            id.edx.to_le_bytes(),
            id.ecx.to_le_bytes(),
        ];
        if name.as_flattened() == b"AuthenticAMD" || name.as_flattened() == b"HygonGenuine" {
            TWO_PASSES
        } else {
            ONE_PASS
        }
    };
    KERNEL.store(kernel, Ordering::Relaxed);
    kernel
}

/// From how many limbs of a divisor a remainder by the reciprocal of the whole divisor (two
/// short products) is faster than one by quotient limbs (rows of this kernel), measured on the
/// runners: from 8 limbs where the one pass runs (0.93 to 0.98 of the time at 8 limbs, 0.66 to
/// 0.72 at 16 to 32, on a Xeon 8573C and a Xeon 6975P-C), never where the two passes run (1.01
/// to 1.42 on an EPYC 7763, an EPYC 9V74 and an EPYC 9V45), and from 16 limbs with the portable
/// kernel, unmeasured.
pub(super) fn whole_reciprocal_min() -> usize {
    let mut kernel = KERNEL.load(Ordering::Relaxed);
    if kernel == 0 {
        kernel = choose();
    }
    match kernel {
        ONE_PASS => 8,
        TWO_PASSES => usize::MAX,
        _ => 16,
    }
}

/// Subtracts the `n` limbs at `x` times `y` from the `n` limbs at `r`, and returns the limb that
/// borrows out of them: one of the two kernels in assembly with BMI2, the portable code without.
///
/// # Safety
///
/// `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r` for reads and writes,
/// and apart from them.
#[inline]
pub(super) unsafe fn submul_1(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let mut kernel = KERNEL.load(Ordering::Relaxed);
    if kernel == 0 {
        kernel = choose();
    }
    // SAFETY: forwarded; the kernels in assembly are chosen only with BMI2.
    unsafe {
        match kernel {
            ONE_PASS => submul_1_bmi2(r, x, n, y),
            TWO_PASSES => submul_1_bmi2_two(r, x, n, y),
            _ => portable::submul_1(r, x, n, y),
        }
    }
}

/// [`submul_1`] with `mulx` in one pass over the row, as the module documentation describes.
///
/// # Safety
///
/// As for [`submul_1`], and the CPU must have BMI2.
// Never inlined: the assembly takes 13 of the 14 general registers, which a caller's frame may
// not leave free (one built for a target CPU with BMI2 could inline it otherwise, and the build
// then fails for want of registers).
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn submul_1_bmi2(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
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

/// [`submul_1`] with `mulx` in two passes over each four limbs of the row: chain 1 subtracts the
/// low limbs of the products (`sbb mem, reg`), its borrow out of the step folded into the step's
/// top high limb, and chain 2 subtracts the high limbs one position up, its borrow kept in the
/// carry flag for chain 1 of the next step.
///
/// # Safety
///
/// As for [`submul_1`], and the CPU must have BMI2.
// Never inlined, as the one pass.
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn submul_1_bmi2_two(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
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
