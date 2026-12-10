//! The `x86_64` kernel of the doubling's linear part: three carry chains over the squares in one
//! pass, in inline assembly, with the instructions every `x86_64` CPU has.
//!
//! The chains are `s = x + y` (`adc`), `d = 4x - y` (`sbb`) and `f = d - s` (`sbb`), a block of
//! four limbs at a time, as in the aarch64 kernel. The carry flag holds one chain's carry, so
//! each chain's carry goes back into it before its block (`add` of 255 to the byte that holds
//! it, which carries out exactly when the byte is 1) and comes out after it (`setc`); the chains
//! are then separate dataflow chains, which the core runs side by side. The registers are fewer
//! than the aarch64 kernel's: a limb of `4x` is made in the register of its difference (`lea` of
//! four times the limb and the two top bits of the limb below), `y` is subtracted from memory,
//! and the limbs of `s` are written where the second result goes, and subtracted from there,
//! before `f` is written over them when `s` is not a result.
//!
//! Under `--cfg a_baseline` the portable kernel runs. This kernel has been tested for correctness
//! under emulation only; its speed has not been measured.

use super::Chains;
use super::portable;
use core::arch::asm;

/// The assembly of the blocks: `$d` the lines that store `d`, or none, and `$f` the register of
/// the pointer where `f` goes.
macro_rules! chains {
    ($f:literal $(, $d:literal)*) => {
        concat!(
            "2:\n",
            // 4x, the two top bits of the limb below shifted in.
            "shr {u}, 62\n",
            "mov {t0}, qword ptr [{xp}]\n",
            "lea {t0}, [{u} + {t0}*4]\n",
            "mov {u}, qword ptr [{xp}]\n",
            "shr {u}, 62\n",
            "mov {t1}, qword ptr [{xp} + 8]\n",
            "lea {t1}, [{u} + {t1}*4]\n",
            "mov {u}, qword ptr [{xp} + 8]\n",
            "shr {u}, 62\n",
            "mov {t2}, qword ptr [{xp} + 16]\n",
            "lea {t2}, [{u} + {t2}*4]\n",
            "mov {u}, qword ptr [{xp} + 16]\n",
            "shr {u}, 62\n",
            "mov {t3}, qword ptr [{xp} + 24]\n",
            "lea {t3}, [{u} + {t3}*4]\n",
            // d = 4x - y - bd.
            "add {bd:l}, 255\n",
            "sbb {t0}, qword ptr [{yp}]\n",
            "sbb {t1}, qword ptr [{yp} + 8]\n",
            "sbb {t2}, qword ptr [{yp} + 16]\n",
            "sbb {t3}, qword ptr [{yp} + 24]\n",
            "setc {bd:l}\n",
            // s = x + y + cs, written at `bp`.
            "add {cs:l}, 255\n",
            "mov {u}, qword ptr [{xp}]\n",
            "adc {u}, qword ptr [{yp}]\n",
            "mov qword ptr [{bp}], {u}\n",
            "mov {u}, qword ptr [{xp} + 8]\n",
            "adc {u}, qword ptr [{yp} + 8]\n",
            "mov qword ptr [{bp} + 8], {u}\n",
            "mov {u}, qword ptr [{xp} + 16]\n",
            "adc {u}, qword ptr [{yp} + 16]\n",
            "mov qword ptr [{bp} + 16], {u}\n",
            "mov {u}, qword ptr [{xp} + 24]\n",
            "adc {u}, qword ptr [{yp} + 24]\n",
            "mov qword ptr [{bp} + 24], {u}\n",
            "setc {cs:l}\n",
            $($d,)*
            // f = d - s - bf.
            "add {bf:l}, 255\n",
            "sbb {t0}, qword ptr [{bp}]\n",
            "sbb {t1}, qword ptr [{bp} + 8]\n",
            "sbb {t2}, qword ptr [{bp} + 16]\n",
            "sbb {t3}, qword ptr [{bp} + 24]\n",
            "setc {bf:l}\n",
            "mov qword ptr [{", $f, "}], {t0}\n",
            "mov qword ptr [{", $f, "} + 8], {t1}\n",
            "mov qword ptr [{", $f, "} + 16], {t2}\n",
            "mov qword ptr [{", $f, "} + 24], {t3}\n",
            // The limb below the next block.
            "mov {u}, qword ptr [{xp} + 24]\n",
            "lea {xp}, [{xp} + 32]\n",
            "lea {yp}, [{yp} + 32]\n",
            "lea {ap}, [{ap} + 32]\n",
            "lea {bp}, [{bp} + 32]\n",
            "dec {n}\n",
            "jnz 2b\n",
        )
    };
}

/// Runs the chains of `state` over the `4 blocks` limbs at the pointers: `(d, f)` at `a` and `b`
/// when `ONE`, and `(f, s)` otherwise.
///
/// # Safety
///
/// `blocks >= 1`; the `4 blocks` limbs at `x` and `y` must be valid for reads, those at `a` and `b`
/// for writes, all apart.
#[inline(always)]
pub(super) unsafe fn blocks<const ONE: bool>(
    a: *mut u64,
    b: *mut u64,
    x: *const u64,
    y: *const u64,
    blocks: usize,
    state: &mut Chains,
) {
    // SAFETY: forwarded.
    unsafe {
        if cfg!(a_baseline) {
            portable::blocks::<ONE>(a, b, x, y, blocks, state);
        } else {
            assembly::<ONE>(a, b, x, y, blocks, state);
        }
    }
}

/// [`blocks`] in assembly.
///
/// # Safety
///
/// As for [`blocks`].
// Never inlined: the assembly takes 13 general registers, which a caller's frame may not leave
// free.
#[inline(never)]
unsafe fn assembly<const ONE: bool>(
    a: *mut u64,
    b: *mut u64,
    x: *const u64,
    y: *const u64,
    blocks: usize,
    state: &mut Chains,
) {
    debug_assert!(blocks >= 1);
    let (mut cs, mut bd, mut bf, mut below) = (state.cs, state.bd, state.bf, state.below);
    // SAFETY: the loop reads the `4 blocks` limbs at `x` and `y` and writes as many at `a` and
    // `b`, which the caller guarantees, and reads back at `b` only limbs it wrote in the same
    // block. The asm uses no stack and names every register it writes; the carries are 0 or 1, in
    // the low bytes of their registers, whose other bytes it leaves zero. `mov`, `lea` and
    // `setc` leave the carry flag as it was, and each chain's is set again before its block.
    unsafe {
        if ONE {
            asm!(
                chains!(
                    "bp",
                    "mov qword ptr [{ap}], {t0}\n",
                    "mov qword ptr [{ap} + 8], {t1}\n",
                    "mov qword ptr [{ap} + 16], {t2}\n",
                    "mov qword ptr [{ap} + 24], {t3}\n"
                ),
                xp = inout(reg) x => _, yp = inout(reg) y => _,
                ap = inout(reg) a => _, bp = inout(reg) b => _,
                n = inout(reg) blocks => _,
                cs = inout(reg) cs, bd = inout(reg) bd, bf = inout(reg) bf,
                u = inout(reg) below,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                options(nostack),
            );
        } else {
            asm!(
                chains!("ap"),
                xp = inout(reg) x => _, yp = inout(reg) y => _,
                ap = inout(reg) a => _, bp = inout(reg) b => _,
                n = inout(reg) blocks => _,
                cs = inout(reg) cs, bd = inout(reg) bd, bf = inout(reg) bf,
                u = inout(reg) below,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                options(nostack),
            );
        }
    }
    (state.cs, state.bd, state.bf, state.below) = (cs, bd, bf, below);
}
