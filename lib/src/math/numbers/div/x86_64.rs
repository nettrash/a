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
//! Its first version subtracted the low and the high limbs from the row in two passes over the
//! same four limbs of memory, the second reading what the first had just written: measured on
//! the runners through the remainders of the polynomials modulo several limbs, a division of 32
//! limbs by 16 took 217 ns on an EPYC 9V45 and 465 ns on a Xeon 8573C, where a product of 16
//! limbs takes about 100 ns on both.
//!
//! Without BMI2, which is looked up once and kept by the standard library, the portable kernel
//! runs.

use core::arch::asm;

#[path = "portable.rs"]
mod portable;

/// Subtracts the `n` limbs at `x` times `y` from the `n` limbs at `r`, and returns the limb that
/// borrows out of them: the assembly with BMI2, the portable code without.
///
/// # Safety
///
/// `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r` for reads and writes,
/// and apart from them.
#[inline]
pub(super) unsafe fn submul_1(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded; BMI2 is checked before its kernel runs.
    unsafe {
        if !cfg!(a_baseline) && std::is_x86_feature_detected!("bmi2") {
            submul_1_bmi2(r, x, n, y)
        } else {
            portable::submul_1(r, x, n, y)
        }
    }
}

/// [`submul_1`] with `mulx`: two chains a step, as the module documentation describes.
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
