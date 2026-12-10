//! The `x86_64` kernels of the Jacobi symbol: the binary steps on two to six limbs, the portable
//! steps compiled again for a CPU with BMI1, BMI2 and LZCNT, which is looked up once and kept by
//! the standard library.
//!
//! The steps are the portable ones, in Rust; what the instruction sets change is the compiler's
//! code for them. The count of the zeros a step shifts out is `tzcnt`, where the baseline has
//! `bsf` (several times slower on AMD's cores before Zen 4, and with a result that depends on its
//! destination), and the shifts by that count are `shrx` and `shlx`, which take the count in any
//! register and write no flags, where the baseline's shifts take it in `cl` and are three
//! micro-operations on Intel's cores. Without the three sets, the portable steps run as they are.
//!
//! These copies have been tested for correctness under emulation only; their speed has not been
//! measured.

use super::portable;

/// Whether the CPU has BMI1, BMI2 and LZCNT: looked up once, by the standard library.
#[inline(always)]
fn bmi() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
}

/// The portable `steps_22`, by the copy for BMI when the CPU has it.
#[inline]
pub(super) fn steps_22(u0: u64, u1: u64, v0: u64, v1: u64, bits: u64) -> Option<(u64, u64, u64)> {
    if bmi() {
        // SAFETY: the CPU has the instruction sets of the copy.
        unsafe { steps_22_bmi(u0, u1, v0, v1, bits) }
    } else {
        portable::steps_22(u0, u1, v0, v1, bits)
    }
}

/// [`portable::steps_22`] compiled for BMI1, BMI2 and LZCNT.
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
fn steps_22_bmi(u0: u64, u1: u64, v0: u64, v1: u64, bits: u64) -> Option<(u64, u64, u64)> {
    portable::steps_22(u0, u1, v0, v1, bits)
}

/// Defines the steps on `$n` limbs: the portable ones, by the copy for BMI when the CPU has it.
macro_rules! steps {
    ($(#[$attr:meta])* $name:ident, $bmi:ident, $n:literal) => {
        $(#[$attr])*
        #[inline]
        pub(super) fn $name(u: &mut [u64; $n], v: &mut [u64; $n], bits: &mut u64) -> bool {
            if bmi() {
                // SAFETY: the CPU has the instruction sets of the copy.
                unsafe { $bmi(u, v, bits) }
            } else {
                portable::$name(u, v, bits)
            }
        }

        /// The portable steps compiled for BMI1, BMI2 and LZCNT.
        #[target_feature(enable = "bmi1,bmi2,lzcnt")]
        fn $bmi(u: &mut [u64; $n], v: &mut [u64; $n], bits: &mut u64) -> bool {
            portable::steps_nn_inlined(u, v, bits)
        }
    };
}

steps!(
    /// The portable steps on three limbs.
    steps_3,
    steps_3_bmi,
    3
);
steps!(
    /// The portable steps on four limbs.
    steps_4,
    steps_4_bmi,
    4
);
steps!(
    /// The portable steps on five limbs.
    steps_5,
    steps_5_bmi,
    5
);
steps!(
    /// The portable steps on six limbs.
    steps_6,
    steps_6_bmi,
    6
);
