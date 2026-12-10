//! The left leaves of the triangular solves in AVX2 and FMA intrinsics, for `f64` and `f32`, for
//! a processor found to have both features when the program runs: the aarch64 leaves' method,
//! the rows in vectors of four (256 bits of `f64`, 128 of `f32`), which are the groups of four
//! rows of the portable leaf.
//!
//! The columns of `b` are vectors held in registers, two columns at a time. A group of four
//! rows is solved in its own vector, each row by its lane spread over a vector (`vpermpd` or
//! `vpermilps`, then `vfnmadd231`); then each of its rows updates the vectors of the groups not
//! yet solved. Within its group a row changes only the rows after it (before it, going
//! backwards), the others taken back as they were, so that a zero keeps its sign; a value that is
//! not finite sends the columns back to substitution with divisions. Every element takes the products of
//! the portable leaf in its order, each one fused as there, so the results are the same bit for
//! bit: the compiler's own code for that leaf, even compiled for the features, keeps the
//! multiply-adds scalar, as it cannot tell that the triangle's elements are there to load four
//! at a time.
//!
//! The leaves on the right need no kernel of their own: their sums run down the rows of `b`,
//! which the portable leaf compiled for the features has in vectors already.

use super::LEAF;
use core::arch::x86_64::*;
use core::ptr;

/// Lane `l` of `y` in every lane.
///
/// # Safety
///
/// The processor must have AVX2.
#[inline(always)]
unsafe fn spread_f64(y: __m256d, l: usize) -> __m256d {
    // SAFETY: AVX2 is there, as the caller guarantees.
    unsafe {
        match l {
            0 => _mm256_permute4x64_pd::<0x00>(y),
            1 => _mm256_permute4x64_pd::<0x55>(y),
            2 => _mm256_permute4x64_pd::<0xAA>(y),
            _ => _mm256_permute4x64_pd::<0xFF>(y),
        }
    }
}

/// Lane `l` of `y` in every lane.
///
/// # Safety
///
/// The processor must have AVX.
#[inline(always)]
unsafe fn spread_f32(y: __m128, l: usize) -> __m128 {
    // SAFETY: AVX is there, as the caller guarantees.
    unsafe {
        match l {
            0 => _mm_permute_ps::<0x00>(y),
            1 => _mm_permute_ps::<0x55>(y),
            2 => _mm_permute_ps::<0xAA>(y),
            _ => _mm_permute_ps::<0xFF>(y),
        }
    }
}

/// The lanes above `q` (`up`) or below it of `new`, and the others of `old`: what a row of a
/// group changes of the group, so that the rows it leaves alone keep the signs of their zeros.
///
/// # Safety
///
/// The processor must have AVX.
#[inline(always)]
unsafe fn merge_f64(old: __m256d, new: __m256d, q: usize, up: bool) -> __m256d {
    // SAFETY: AVX is there, as the caller guarantees.
    unsafe {
        match (up, q) {
            (true, 0) => _mm256_blend_pd::<0b1110>(old, new),
            (true, 1) => _mm256_blend_pd::<0b1100>(old, new),
            (true, _) => _mm256_blend_pd::<0b1000>(old, new),
            (false, 1) => _mm256_blend_pd::<0b0001>(old, new),
            (false, 2) => _mm256_blend_pd::<0b0011>(old, new),
            (false, _) => _mm256_blend_pd::<0b0111>(old, new),
        }
    }
}

/// The lanes above `q` (`up`) or below it of `new`, and the others of `old`.
///
/// # Safety
///
/// The processor must have AVX.
#[inline(always)]
unsafe fn merge_f32(old: __m128, new: __m128, q: usize, up: bool) -> __m128 {
    // SAFETY: AVX is there, as the caller guarantees.
    unsafe {
        match (up, q) {
            (true, 0) => _mm_blend_ps::<0b1110>(old, new),
            (true, 1) => _mm_blend_ps::<0b1100>(old, new),
            (true, _) => _mm_blend_ps::<0b1000>(old, new),
            (false, 1) => _mm_blend_ps::<0b0001>(old, new),
            (false, 2) => _mm_blend_ps::<0b0011>(old, new),
            (false, _) => _mm_blend_ps::<0b0111>(old, new),
        }
    }
}

/// Whether a lane of `z` is NaN.
///
/// # Safety
///
/// The processor must have AVX.
#[inline(always)]
unsafe fn any_nan_f64(z: __m256d) -> bool {
    // SAFETY: AVX is there, as the caller guarantees.
    unsafe { _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_UNORD_Q>(z, z)) != 0 }
}

/// Whether a lane of `z` is NaN.
///
/// # Safety
///
/// The processor must have AVX.
#[inline(always)]
unsafe fn any_nan_f32(z: __m128) -> bool {
    // SAFETY: AVX is there, as the caller guarantees.
    unsafe { _mm_movemask_ps(_mm_cmp_ps::<_CMP_UNORD_Q>(z, z)) != 0 }
}

/// A left leaf of `$t`: columns of `b` solved against the packed triangle, `V` vectors of four
/// lanes a column, `C` columns at a time.
macro_rules! left {
    (
        $name:ident, $t:ty, [$($g:literal),*], [$($rg:literal),*],
        $ld:ident, $st:ident, $zero:ident, $fnm:ident, $mul:ident, $add:ident, $spread:ident,
        $merge:ident, $nan:ident
    ) => {
        /// The columns `b`, `b + ldb`, … (`C` of them) of `m <= 4 · V` rows, solved by the
        /// packed triangle `l` of [`Packed`](super::Packed) (forward when it is lower) and
        /// scaled by `r` unless `unit` is set, then written to `b` and, when `x` is not null, to
        /// `x`, `x + ldx`, …; or `false`, with nothing written, when a value is not finite.
        ///
        /// # Safety
        ///
        /// The processor must have AVX2 and FMA. `4 · V <= LEAF`, `m >= 1`, and `l` holds the
        /// first `4 · V` columns of the triangle; the `m` rows of the `C` columns of `b` must
        /// be valid for reads and writes, and of `x` for writes when it is not null.
        #[target_feature(enable = "avx2,fma")]
        // The first group has no group before it: its `0..0` is meant to be empty.
        #[allow(clippy::too_many_arguments, clippy::reversed_empty_ranges)]
        pub(super) unsafe fn $name<const V: usize, const C: usize>(
            l: &[$t],
            r: &[$t; LEAF],
            forward: bool,
            unit: bool,
            m: usize,
            b: *mut $t,
            ldb: usize,
            x: *mut $t,
            ldx: usize,
        ) -> bool {
            // SAFETY: the reads and writes of `b` and `x` are of their rows, as the caller
            // guarantees, and those of `l`, `r` and the stack inside them; the processor has
            // the features of the intrinsics.
            unsafe {
                let lp = l.as_ptr();
                let full = m == 4 * V;
                let mut y = [[$zero(); V]; C];
                for (c, y) in y.iter_mut().enumerate() {
                    let col = b.add(c * ldb);
                    if full {
                        for (v, y) in y.iter_mut().enumerate() {
                            *y = $ld(col.add(4 * v));
                        }
                    } else {
                        let mut t = [0.0 as $t; LEAF];
                        ptr::copy_nonoverlapping(col, t.as_mut_ptr(), m);
                        for (v, y) in y.iter_mut().enumerate() {
                            *y = $ld(t.as_ptr().add(4 * v));
                        }
                    }
                }
                // Rows `4h..4h + 4` of column `4g + q` of the triangle, times row `4g + q` of
                // each column of `b`, off rows `4h..4h + 4` of that column.
                let step = |y: &mut [[_; V]; C], g: usize, q: usize, h: usize| {
                    let lv = $ld(lp.add((4 * g + q) * LEAF + 4 * h));
                    for y in y.iter_mut() {
                        y[h] = $fnm(lv, $spread(y[g], q), y[h]);
                    }
                };
                // The same within the group `g`, for the rows after `q` (`up`) or before it.
                let own = |y: &mut [[_; V]; C], g: usize, q: usize, up: bool| {
                    let lv = $ld(lp.add((4 * g + q) * LEAF + 4 * g));
                    for y in y.iter_mut() {
                        let next = $fnm(lv, $spread(y[g], q), y[g]);
                        y[g] = $merge(y[g], next, q, up);
                    }
                };
                // The groups and the vectors they update are written out, each under a test
                // of `V` that folds away, so that the vectors stay in registers.
                if forward {
                    $(
                        if $g < V {
                            // The triangle of the group, then its products into the groups
                            // below.
                            own(&mut y, $g, 0, true);
                            own(&mut y, $g, 1, true);
                            own(&mut y, $g, 2, true);
                            for d in 1..4 {
                                if $g + d < V {
                                    step(&mut y, $g, 0, $g + d);
                                    step(&mut y, $g, 1, $g + d);
                                    step(&mut y, $g, 2, $g + d);
                                    step(&mut y, $g, 3, $g + d);
                                }
                            }
                        }
                    )*
                } else {
                    $(
                        if $rg < V {
                            own(&mut y, $rg, 3, false);
                            own(&mut y, $rg, 2, false);
                            own(&mut y, $rg, 1, false);
                            for h in 0..$rg {
                                step(&mut y, $rg, 0, h);
                                step(&mut y, $rg, 1, h);
                                step(&mut y, $rg, 2, h);
                                step(&mut y, $rg, 3, h);
                            }
                        }
                    )*
                }
                // `0 · y` is zero for every finite `y` and NaN otherwise.
                let mut z = $zero();
                for y in &y {
                    for y in y {
                        z = $add(z, $mul(*y, $zero()));
                    }
                }
                if $nan(z) {
                    return false;
                }
                if !unit {
                    for y in &mut y {
                        for (v, y) in y.iter_mut().enumerate() {
                            *y = $mul(*y, $ld(r.as_ptr().add(4 * v)));
                        }
                    }
                }
                for (c, y) in y.iter().enumerate() {
                    for (dst, ld) in [(b, ldb), (x, ldx)] {
                        if dst.is_null() {
                            continue;
                        }
                        let col = dst.add(c * ld);
                        if full {
                            for (v, y) in y.iter().enumerate() {
                                $st(col.add(4 * v), *y);
                            }
                        } else {
                            let mut t = [0.0 as $t; LEAF];
                            for (v, y) in y.iter().enumerate() {
                                $st(t.as_mut_ptr().add(4 * v), *y);
                            }
                            ptr::copy_nonoverlapping(t.as_ptr(), col, m);
                        }
                    }
                }
                true
            }
        }
    };
}

left!(
    left_f64,
    f64,
    [0, 1, 2, 3],
    [3, 2, 1, 0],
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_setzero_pd,
    _mm256_fnmadd_pd,
    _mm256_mul_pd,
    _mm256_add_pd,
    spread_f64,
    merge_f64,
    any_nan_f64
);
left!(
    left_f32,
    f32,
    [0, 1, 2, 3],
    [3, 2, 1, 0],
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_setzero_ps,
    _mm_fnmadd_ps,
    _mm_mul_ps,
    _mm_add_ps,
    spread_f32,
    merge_f32,
    any_nan_f32
);
