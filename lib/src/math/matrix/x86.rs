//! The choice of the x86-64 kernels when the program runs: the kernels written for AVX2 and FMA
//! are functions compiled for those features, reached only after the processor is found to have
//! both, so the crate builds for any x86-64 and the portable code stays the fallback.

use core::cell::Cell;

thread_local! {
    /// Set by a test to run the fallbacks, in its own thread only, on a processor that has the
    /// features: the tests run side by side, and one's choice must not reach another's results.
    static PORTABLE: Cell<bool> = const { Cell::new(false) };
}

/// Whether the kernels for AVX2 and FMA may run: the processor has both (the standard library
/// looks once and keeps the answer), the build is not `--cfg a_baseline`, and the tests have not
/// asked for the fallbacks.
#[inline(always)]
pub(crate) fn avx2_fma() -> bool {
    detected() && !PORTABLE.get()
}

/// Whether the processor has AVX2 and FMA and the build is not `--cfg a_baseline`.
#[inline(always)]
pub(crate) fn detected() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
}

/// Makes [`avx2_fma`] answer `false` (`true`) or what the processor has (`false`) in the
/// calling thread.
pub(crate) fn force_portable(on: bool) {
    PORTABLE.set(on);
}
