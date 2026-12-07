//! The `x86_64` kernels of the greatest common divisor: the portable ones, and the binary steps
//! on two limbs compiled again for a CPU with BMI1, BMI2 and LZCNT, which is looked up once and
//! kept by the standard library.
//!
//! The quotient steps of [`hgcd2`](super::limbs::hgcd2) are subtractions and selects, which the
//! compiler makes `sub` and `cmov` at the baseline, as the aarch64 kernel writes them, so the
//! portable ones run. What the instruction sets change is the compiler's code for the binary
//! steps: the count of the zeros a step shifts out is `tzcnt`, where the baseline has `bsf`
//! (several times slower on AMD's cores before Zen 4), and the shifts by that count are `shrx`
//! and `shlx`, which take the count in any register and write no flags.
//!
//! The copy has been tested for correctness under emulation only; its speed has not been
//! measured.

use super::portable;

pub(in crate::math::numbers) use portable::{
    addmul_1, extend_row, reduce_pair, small_q1, small_q2,
};

/// The greatest common divisor of the odd `u` and `v` of up to two limbs: the portable steps, by
/// the copy for BMI when the CPU has it.
#[inline]
pub(in crate::math::numbers) fn gcd_22(u: u128, v: u128) -> u128 {
    if !cfg!(a_baseline)
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
    {
        // SAFETY: the CPU has the instruction sets of the copy.
        unsafe { gcd_22_bmi(u, v) }
    } else {
        portable::gcd_22(u, v)
    }
}

/// [`portable::gcd_22`] compiled for BMI1, BMI2 and LZCNT.
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
fn gcd_22_bmi(u: u128, v: u128) -> u128 {
    portable::gcd_22(u, v)
}
