//! The kernels of the products in portable Rust, for any shape of tile: arrays of sums, which the
//! compiler keeps in registers or vectors where it can. They are the kernels of the targets
//! without their own, and what the x86-64 ones fall back on without AVX2 and FMA.

use super::{Real, complex_tiles, tiles};
use crate::math::complex::Complex;

/// `c = beta · c + a · b` on an `MR × NR` tile, an array of sums the compiler keeps in
/// registers or vectors where it can.
///
/// # Safety
///
/// As for [`Real::kernel`].
#[inline(always)]
pub(super) unsafe fn kernel<R: Real, const MR: usize, const NR: usize>(
    kc: usize,
    a: *const R,
    sa: usize,
    b: *const R,
    c: *mut R,
    ldc: usize,
    beta: R,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        let mut acc = [[R::ZERO; MR]; NR];
        for p in 0..kc {
            let (a, b) = (a.add(p * sa), b.add(p * NR));
            for (j, col) in acc.iter_mut().enumerate() {
                let x = *b.add(j);
                for (i, s) in col.iter_mut().enumerate() {
                    *s = R::fma(*s, *a.add(i), x);
                }
            }
        }
        for (j, col) in acc.iter().enumerate() {
            for (i, s) in col.iter().enumerate() {
                let p = c.add(i + j * ldc);
                *p = if beta == R::ZERO {
                    *s
                } else {
                    R::fma(*s, beta, *p)
                };
            }
        }
    }
}

/// [`Real::pack_t`], a line at a time.
///
/// # Safety
///
/// As for [`Real::pack_t`].
#[inline(always)]
pub(super) unsafe fn pack_t<R: Real>(
    dst: *mut R,
    src: *const R,
    ld: usize,
    h: usize,
    kc: usize,
    w: usize,
    scale: R,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        for r in 0..h {
            let s = src.add(r * ld);
            for p in 0..kc {
                *dst.add(p * w + r) = *s.add(p) * scale;
            }
        }
        for r in h..w {
            for p in 0..kc {
                *dst.add(p * w + r) = R::ZERO;
            }
        }
    }
}

/// [`Real::direct`]: four rows at a time, then in halves.
///
/// # Safety
///
/// As for [`Real::direct`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn direct<R: Real>(
    m: usize,
    n: usize,
    k: usize,
    alpha: R,
    a: *const R,
    lda: usize,
    b: *const R,
    rsb: usize,
    csb: usize,
    beta: R,
    c: *mut R,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 4 <= m {
            tiles::<R, 4>(n, k, a.add(i), lda, b, rsb, csb, c.add(i), ldc, alpha, beta);
            i += 4;
        }
        if i + 2 <= m {
            tiles::<R, 2>(n, k, a.add(i), lda, b, rsb, csb, c.add(i), ldc, alpha, beta);
            i += 2;
        }
        if i < m {
            tiles::<R, 1>(n, k, a.add(i), lda, b, rsb, csb, c.add(i), ldc, alpha, beta);
        }
    }
}

/// [`Real::direct_complex`]: two rows at a time, then the last.
///
/// # Safety
///
/// As for [`Real::direct_complex`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn direct_complex<R: Real, const CJ: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<R>,
    a: *const Complex<R>,
    lda: usize,
    b: *const Complex<R>,
    rsb: usize,
    csb: usize,
    beta: Complex<R>,
    c: *mut Complex<R>,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 2 <= m {
            complex_tiles::<R, 2, CJ>(n, k, a.add(i), lda, b, rsb, csb, c.add(i), ldc, alpha, beta);
            i += 2;
        }
        if i < m {
            complex_tiles::<R, 1, CJ>(n, k, a.add(i), lda, b, rsb, csb, c.add(i), ldc, alpha, beta);
        }
    }
}
