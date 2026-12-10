//! The `x86_64` kernel of Montgomery's reduction: a limb of the quotient a pass, the passes in one
//! piece of assembly with `mulx`, `adcx` and `adox` (see the multiplication's kernels) when the
//! CPU has BMI2 and ADX, which is looked up once and kept by the standard library; the portable
//! rows without them, and below four limbs.
//!
//! This kernel has been tested for correctness under emulation only; its speed has not been
//! measured.

use super::super::mul::kernels::{addmul_1_any, adx, redc_rows_adx};
use super::portable;

/// From this many limbs, the rows are the assembly's when the CPU has it: the lengths from which
/// the multiplication takes its own.
const ROWS: usize = 4;

/// Adds the `n` limbs at `x` times `y` to the `n` limbs at `r`, and returns the limb that carries
/// out of them, for the low halves of products: the multiplication's kernel with ADX from
/// [`ROWS`] limbs, the portable row otherwise.
///
/// # Safety
///
/// `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r` for reads and writes,
/// and apart from them.
#[inline]
pub(super) unsafe fn row(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded; the multiplication's row checks the features before a kernel runs.
    unsafe {
        if n >= ROWS && adx() {
            addmul_1_any(r, x, n, y)
        } else {
            portable::row(r, x, n, y)
        }
    }
}

/// REDC a limb at a time, as the portable kernel states it: sets the `n` limbs at `r` to
/// `u / B^n mod m` less `m` when it returns `true`, for the `2n` limbs at `u`, below `B^n m`,
/// which it clobbers, with `minv[0] = -1/m mod B`.
///
/// # Safety
///
/// `n >= 1`; the limbs must be valid, `r` apart from `u`, `m` apart from both, and `minv` must be
/// `-1/m mod B^2`.
#[inline(always)]
pub(super) unsafe fn redc(
    r: *mut u64,
    u: *mut u64,
    m: *const u64,
    n: usize,
    minv: [u64; 2],
) -> bool {
    // SAFETY: as the caller guarantees; BMI2 and ADX are checked before their kernel runs, whose
    // rows read and write the limbs the portable rows do.
    unsafe {
        if n >= ROWS && adx() {
            redc_rows_adx(u, m, n, minv[0]);
            super::super::mul::limbs::add_n(r, u.add(n), u, n)
        } else {
            portable::redc(r, u, m, n, minv)
        }
    }
}
