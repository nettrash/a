//! The x86-64 kernels of the products: AVX2 and FMA where the processor has both, found when the
//! program runs ([`avx2_fma`]), and the portable kernels of [`generic`] otherwise, on tiles of the
//! same shapes, so that the blocks and the panels are the same either way.
//!
//! # The tiles
//!
//! AVX2 has 16 vector registers of four `f64` or eight `f32`. A tile is two vectors of rows by
//! six columns, 8 × 6 of `f64` and 16 × 6 of `f32`: 12 sums, the two vectors of the column of `a`
//! and one for the element of `b` broadcast, 15 registers. A step is two loads, six broadcasts
//! from memory and 12 fused multiply-adds, about 20 micro-operations, which a core that issues
//! four a cycle takes in the six cycles its two multiply-add units need for the 12; and 12 sums
//! are enough to keep both units busy, as a multiply-add takes four cycles (AMD's Zen) or five
//! (Intel's Haswell) to give its result, so 8 or 10 must be in flight. It is the tile of BLIS's
//! Haswell kernel for `f64` (6 × 8, 12 sums) turned on its side, so that the rows are a whole
//! number of vectors and come in eights as the aarch64 kernels' do: the blocks of 32 and 64 rows
//! of the decompositions need no partial tile, and the kernel can read `a` where it is. OpenBLAS's
//! 4 × 12 has as many sums but a vector of rows, and would spend its steps on broadcasts: 12 of
//! them to the six here. For `f32` a tile of 8 × 12, the aarch64 kernel's shape, would likewise
//! take 12 broadcasts a step, 25 micro-operations to the 20 of 16 × 6, more than a four-wide
//! core issues in six cycles.
//!
//! The narrower tiles, of four and two columns, have 8 and 4 sums; the tile of two takes two
//! steps at a time into two sets of sums, so that it too has 8 in flight.
//!
//! # The blocks
//!
//! The speed of these kernels could not be measured where they were written, so the blocks are
//! those of BLIS's Haswell and Zen configurations rather than tuned ones, set for the smallest
//! caches in use: 32 KiB of L1 (48 KiB from Intel's Ice Lake on) and 512 KiB of L2 (AMD's Zen 2
//! and 3; 1 to 2 MiB elsewhere).
//!
//! * `KC` = 256 steps: a panel of `b` (6 × 256) and a panel of `a` (8 × 256 of `f64`, 16 × 256
//!   of `f32`) are 12 + 16 KiB of `f64` and 6 + 16 KiB of `f32`, inside the L1 cache with room
//!   for the tile of `c`. BLIS takes 256 too, for panels of the same sizes. The 512 of the
//!   aarch64 kernels, whose L1 cache is 128 KiB, would be 56 KiB here.
//!   The portable kernels keep the 512 they had ([`PORTABLE_KC`]), which is where a sum of
//!   products is cut in two, so that their results are what they were to the last bit.
//! * `MC` = 128 rows of `f64` and 256 of `f32`: a packed block of `a` of 256 KiB, half of the
//!   smallest L2 cache, the rest left to the panel of `b` in use and to `c`.
//! * `NC` = 2040 columns of `f64` and 4080 of `f32`: a packed block of `b` of 4 MiB, as on
//!   aarch64, for the L3 cache.
//!
//! # The small products and the packing
//!
//! The direct tiles of small products are written in the same way as the aarch64 ones: for
//! `f64`, 8 rows by 6 columns, then 4 rows by 8, 2 by 8 in vectors of two and a row by 8 in
//! scalars; for `f32`, 16 by 6, 8 by 8, 4 by 8 and a row by 8. Complex numbers stay as they lie in
//! memory, their parts in turn: a vector of `a` is multiplied by the real part of the element of
//! `b` into one sum and by the imaginary part into another, four real products an element as on
//! aarch64, and the two sums are combined when the tile is done (`addsub` of one and the other
//! with its parts swapped). The transposed panels are packed by 4 × 4 transposes of `f64` and
//! 8 × 8 of `f32`.
//!
//! The fused multiply-adds round once where the portable kernels round twice, as the aarch64
//! kernels do, so the two paths agree to the rounding of a sum of products, not bit for bit.

use super::Real;
use super::generic;
use crate::math::complex::Complex;
use crate::math::matrix::x86::avx2_fma;
use core::arch::x86_64::*;

/// Writes the sums `$acc` (`NR` columns of two vectors) to the tile at `$c`: `c = acc`,
/// `c + acc` or `beta · c + acc`.
macro_rules! store {
    ($c:ident, $ldc:ident, $beta:ident, $acc:ident, $lanes:literal, $ld:ident, $st:ident, $set1:ident, $add:ident, $fmadd:ident) => {
        if $beta == 0.0 {
            for (j, col) in $acc.iter().enumerate() {
                for (i, v) in col.iter().enumerate() {
                    $st($c.add(i * $lanes + j * $ldc), *v);
                }
            }
        } else if $beta == 1.0 {
            for (j, col) in $acc.iter().enumerate() {
                for (i, v) in col.iter().enumerate() {
                    let p = $c.add(i * $lanes + j * $ldc);
                    $st(p, $add($ld(p), *v));
                }
            }
        } else {
            let beta = $set1($beta);
            for (j, col) in $acc.iter().enumerate() {
                for (i, v) in col.iter().enumerate() {
                    let p = $c.add(i * $lanes + j * $ldc);
                    $st(p, $fmadd($ld(p), beta, *v));
                }
            }
        }
    };
}

/// The micro-kernels of `$t`: tiles of two vectors of `$lanes` rows by `NR` columns, and the tile
/// of two columns that takes two steps at a time.
macro_rules! kernel {
    ($name:ident, $narrow:ident, $t:ty, $lanes:literal, $ld:ident, $st:ident, $zero:ident, $set1:ident, $add:ident, $fmadd:ident) => {
        /// A micro-kernel for AVX2 and FMA, of `NR` columns: see [`kernel`].
        ///
        /// # Safety
        ///
        /// As for [`Real::kernel`], and the processor must have AVX2 and FMA.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name<const NR: usize>(
            kc: usize,
            mut a: *const $t,
            sa: usize,
            mut b: *const $t,
            c: *mut $t,
            ldc: usize,
            beta: $t,
        ) {
            // SAFETY: as the caller guarantees; the prefetches read nothing.
            unsafe {
                // The tile of `c` is wanted when the steps are done.
                for j in 0..NR {
                    let col = c.add(j * ldc).cast::<i8>();
                    _mm_prefetch::<_MM_HINT_T0>(col);
                    _mm_prefetch::<_MM_HINT_T0>(col.wrapping_add(63));
                }
                let mut acc = [[$zero(); 2]; NR];
                for _ in 0..kc {
                    let (a0, a1) = ($ld(a), $ld(a.add($lanes)));
                    for (j, s) in acc.iter_mut().enumerate() {
                        let y = $set1(*b.add(j));
                        s[0] = $fmadd(a0, y, s[0]);
                        s[1] = $fmadd(a1, y, s[1]);
                    }
                    // Past the block after the last step, where `a` is read in place.
                    a = a.wrapping_add(sa);
                    b = b.wrapping_add(NR);
                }
                store!(c, ldc, beta, acc, $lanes, $ld, $st, $set1, $add, $fmadd);
            }
        }

        /// The micro-kernel for AVX2 and FMA of two columns, two steps at a time into two sets
        /// of sums, so that eight multiply-adds are in flight rather than four.
        ///
        /// # Safety
        ///
        /// As for [`Real::kernel`], and the processor must have AVX2 and FMA.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $narrow(
            kc: usize,
            mut a: *const $t,
            sa: usize,
            mut b: *const $t,
            c: *mut $t,
            ldc: usize,
            beta: $t,
        ) {
            // SAFETY: as the caller guarantees.
            unsafe {
                let mut acc = [[$zero(); 2]; 2];
                let mut odd = [[$zero(); 2]; 2];
                for _ in 0..kc / 2 {
                    let (a0, a1) = ($ld(a), $ld(a.add($lanes)));
                    let next = a.add(sa);
                    let (a2, a3) = ($ld(next), $ld(next.add($lanes)));
                    for j in 0..2 {
                        let (y, z) = ($set1(*b.add(j)), $set1(*b.add(2 + j)));
                        acc[j][0] = $fmadd(a0, y, acc[j][0]);
                        acc[j][1] = $fmadd(a1, y, acc[j][1]);
                        odd[j][0] = $fmadd(a2, z, odd[j][0]);
                        odd[j][1] = $fmadd(a3, z, odd[j][1]);
                    }
                    a = a.wrapping_add(2 * sa);
                    b = b.wrapping_add(4);
                }
                if kc % 2 == 1 {
                    let (a0, a1) = ($ld(a), $ld(a.add($lanes)));
                    for j in 0..2 {
                        let y = $set1(*b.add(j));
                        acc[j][0] = $fmadd(a0, y, acc[j][0]);
                        acc[j][1] = $fmadd(a1, y, acc[j][1]);
                    }
                }
                for j in 0..2 {
                    acc[j][0] = $add(acc[j][0], odd[j][0]);
                    acc[j][1] = $add(acc[j][1], odd[j][1]);
                }
                store!(c, ldc, beta, acc, $lanes, $ld, $st, $set1, $add, $fmadd);
            }
        }
    };
}

kernel!(
    kernel_f64,
    kernel_f64_2,
    f64,
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_setzero_pd,
    _mm256_set1_pd,
    _mm256_add_pd,
    _mm256_fmadd_pd
);
kernel!(
    kernel_f32,
    kernel_f32_2,
    f32,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps
);

/// [`Real::kernel`] of `f64` without AVX2 and FMA.
///
/// # Safety
///
/// As for [`Real::kernel`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn portable_f64(
    nr: usize,
    kc: usize,
    a: *const f64,
    sa: usize,
    b: *const f64,
    c: *mut f64,
    ldc: usize,
    beta: f64,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        match nr {
            6 => generic::kernel::<f64, 8, 6>(kc, a, sa, b, c, ldc, beta),
            4 => generic::kernel::<f64, 8, 4>(kc, a, sa, b, c, ldc, beta),
            _ => generic::kernel::<f64, 8, 2>(kc, a, sa, b, c, ldc, beta),
        }
    }
}

/// [`Real::kernel`] of `f32` without AVX2 and FMA.
///
/// # Safety
///
/// As for [`Real::kernel`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn portable_f32(
    nr: usize,
    kc: usize,
    a: *const f32,
    sa: usize,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    beta: f32,
) {
    // SAFETY: as the caller guarantees.
    unsafe {
        match nr {
            6 => generic::kernel::<f32, 16, 6>(kc, a, sa, b, c, ldc, beta),
            4 => generic::kernel::<f32, 16, 4>(kc, a, sa, b, c, ldc, beta),
            _ => generic::kernel::<f32, 16, 2>(kc, a, sa, b, c, ldc, beta),
        }
    }
}

/// The steps of `kc` that `$from..` leaves of the lines `$r..$r + $n`, an element at a time.
macro_rules! pack_rest {
    ($dst:ident, $src:ident, $ld:ident, $w:ident, $scale:ident, $kc:ident, $from:expr, $r:expr, $n:expr) => {
        for p in $from..$kc {
            for q in $r..$r + $n {
                *$dst.add(p * $w + q) = *$src.add(q * $ld + p) * $scale;
            }
        }
    };
}

/// [`Real::pack_t`] of `f64` for AVX2: four lines by four steps at a time, a 4 × 4 transpose,
/// then two lines by two steps, then a line.
///
/// # Safety
///
/// As for [`Real::pack_t`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_t_f64(
    dst: *mut f64,
    src: *const f64,
    ld: usize,
    h: usize,
    kc: usize,
    w: usize,
    scale: f64,
) {
    // SAFETY: every read is of an element of the lines, and every write inside the panel.
    unsafe {
        let s = _mm256_set1_pd(scale);
        let mut r = 0;
        while r + 4 <= h {
            let line = src.add(r * ld);
            let mut p = 0;
            while p + 4 <= kc {
                let x0 = _mm256_mul_pd(_mm256_loadu_pd(line.add(p)), s);
                let x1 = _mm256_mul_pd(_mm256_loadu_pd(line.add(ld + p)), s);
                let x2 = _mm256_mul_pd(_mm256_loadu_pd(line.add(2 * ld + p)), s);
                let x3 = _mm256_mul_pd(_mm256_loadu_pd(line.add(3 * ld + p)), s);
                let (t0, t1) = (_mm256_unpacklo_pd(x0, x1), _mm256_unpackhi_pd(x0, x1));
                let (t2, t3) = (_mm256_unpacklo_pd(x2, x3), _mm256_unpackhi_pd(x2, x3));
                let d = dst.add(p * w + r);
                _mm256_storeu_pd(d, _mm256_permute2f128_pd::<0x20>(t0, t2));
                _mm256_storeu_pd(d.add(w), _mm256_permute2f128_pd::<0x20>(t1, t3));
                _mm256_storeu_pd(d.add(2 * w), _mm256_permute2f128_pd::<0x31>(t0, t2));
                _mm256_storeu_pd(d.add(3 * w), _mm256_permute2f128_pd::<0x31>(t1, t3));
                p += 4;
            }
            pack_rest!(dst, src, ld, w, scale, kc, p, r, 4);
            r += 4;
        }
        if r + 2 <= h {
            let s = _mm256_castpd256_pd128(s);
            let line = src.add(r * ld);
            let mut p = 0;
            while p + 2 <= kc {
                let x = _mm_mul_pd(_mm_loadu_pd(line.add(p)), s);
                let y = _mm_mul_pd(_mm_loadu_pd(line.add(ld + p)), s);
                let d = dst.add(p * w + r);
                _mm_storeu_pd(d, _mm_unpacklo_pd(x, y));
                _mm_storeu_pd(d.add(w), _mm_unpackhi_pd(x, y));
                p += 2;
            }
            pack_rest!(dst, src, ld, w, scale, kc, p, r, 2);
            r += 2;
        }
        if r < h {
            pack_rest!(dst, src, ld, w, scale, kc, 0, r, 1);
        }
        for p in 0..kc {
            for q in h..w {
                *dst.add(p * w + q) = 0.0;
            }
        }
    }
}

/// [`Real::pack_t`] of `f32` for AVX2: eight lines by eight steps at a time, an 8 × 8
/// transpose, then four lines by four steps, two lines by four steps, then a line.
///
/// # Safety
///
/// As for [`Real::pack_t`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_t_f32(
    dst: *mut f32,
    src: *const f32,
    ld: usize,
    h: usize,
    kc: usize,
    w: usize,
    scale: f32,
) {
    // SAFETY: every read is of an element of the lines, and every write inside the panel; the
    // stores of two elements are unaligned ones.
    unsafe {
        let s = _mm256_set1_ps(scale);
        let mut r = 0;
        while r + 8 <= h {
            let line = src.add(r * ld);
            let mut p = 0;
            while p + 8 <= kc {
                let mut x = [_mm256_setzero_ps(); 8];
                for (q, x) in x.iter_mut().enumerate() {
                    *x = _mm256_mul_ps(_mm256_loadu_ps(line.add(q * ld + p)), s);
                }
                let mut t = [_mm256_setzero_ps(); 8];
                for q in 0..4 {
                    t[2 * q] = _mm256_unpacklo_ps(x[2 * q], x[2 * q + 1]);
                    t[2 * q + 1] = _mm256_unpackhi_ps(x[2 * q], x[2 * q + 1]);
                }
                let mut u = [_mm256_setzero_ps(); 8];
                for q in 0..2 {
                    let (a, b, c, e) = (t[4 * q], t[4 * q + 1], t[4 * q + 2], t[4 * q + 3]);
                    u[4 * q] = _mm256_shuffle_ps::<0x44>(a, c);
                    u[4 * q + 1] = _mm256_shuffle_ps::<0xEE>(a, c);
                    u[4 * q + 2] = _mm256_shuffle_ps::<0x44>(b, e);
                    u[4 * q + 3] = _mm256_shuffle_ps::<0xEE>(b, e);
                }
                let d = dst.add(p * w + r);
                for q in 0..4 {
                    let lo = _mm256_permute2f128_ps::<0x20>(u[q], u[4 + q]);
                    let hi = _mm256_permute2f128_ps::<0x31>(u[q], u[4 + q]);
                    _mm256_storeu_ps(d.add(q * w), lo);
                    _mm256_storeu_ps(d.add((4 + q) * w), hi);
                }
                p += 8;
            }
            pack_rest!(dst, src, ld, w, scale, kc, p, r, 8);
            r += 8;
        }
        let s = _mm256_castps256_ps128(s);
        if r + 4 <= h {
            let line = src.add(r * ld);
            let mut p = 0;
            while p + 4 <= kc {
                let x0 = _mm_mul_ps(_mm_loadu_ps(line.add(p)), s);
                let x1 = _mm_mul_ps(_mm_loadu_ps(line.add(ld + p)), s);
                let x2 = _mm_mul_ps(_mm_loadu_ps(line.add(2 * ld + p)), s);
                let x3 = _mm_mul_ps(_mm_loadu_ps(line.add(3 * ld + p)), s);
                let (t0, t1) = (_mm_unpacklo_ps(x0, x1), _mm_unpackhi_ps(x0, x1));
                let (t2, t3) = (_mm_unpacklo_ps(x2, x3), _mm_unpackhi_ps(x2, x3));
                let d = dst.add(p * w + r);
                _mm_storeu_ps(d, _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(d.add(w), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(d.add(2 * w), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(d.add(3 * w), _mm_movehl_ps(t3, t1));
                p += 4;
            }
            pack_rest!(dst, src, ld, w, scale, kc, p, r, 4);
            r += 4;
        }
        if r + 2 <= h {
            let line = src.add(r * ld);
            let mut p = 0;
            while p + 4 <= kc {
                let x = _mm_mul_ps(_mm_loadu_ps(line.add(p)), s);
                let y = _mm_mul_ps(_mm_loadu_ps(line.add(ld + p)), s);
                let (lo, hi) = (_mm_unpacklo_ps(x, y), _mm_unpackhi_ps(x, y));
                let d = dst.add(p * w + r);
                _mm_storeu_si64(d.cast(), _mm_castps_si128(lo));
                _mm_storeu_si64(d.add(w).cast(), _mm_castps_si128(_mm_movehl_ps(lo, lo)));
                _mm_storeu_si64(d.add(2 * w).cast(), _mm_castps_si128(hi));
                _mm_storeu_si64(d.add(3 * w).cast(), _mm_castps_si128(_mm_movehl_ps(hi, hi)));
                p += 4;
            }
            pack_rest!(dst, src, ld, w, scale, kc, p, r, 2);
            r += 2;
        }
        if r < h {
            pack_rest!(dst, src, ld, w, scale, kc, 0, r, h - r);
        }
        for p in 0..kc {
            for q in h..w {
                *dst.add(p * w + q) = 0.0;
            }
        }
    }
}

/// A tile of [`Real::direct`] of `$t` for AVX2 and FMA, in vectors of `$lanes` lanes (one lane
/// being the scalar instructions): `MV` vectors of rows by `NR` columns, each element of `op(b)`
/// broadcast to multiply the column of `a`.
macro_rules! real_tile {
    ($name:ident, $t:ident, $lanes:literal, $ld:ident, $st:ident, $zero:ident, $set1:ident, $fmadd:ident, $mul:ident) => {
        /// A tile of [`Real::direct`]: see [`real_tile`].
        ///
        /// # Safety
        ///
        /// As for [`Real::direct`], for the tile, and the processor must have AVX2 and FMA.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name<const MV: usize, const NR: usize>(
            k: usize,
            a: *const $t,
            lda: usize,
            b: *const $t,
            rsb: usize,
            csb: usize,
            c: *mut $t,
            ldc: usize,
            alpha: $t,
            beta: $t,
        ) {
            // SAFETY: as the caller guarantees.
            unsafe {
                let mut acc = [[$zero(); MV]; NR];
                for p in 0..k {
                    let mut x = [$zero(); MV];
                    for (v, x) in x.iter_mut().enumerate() {
                        *x = $ld(a.add(v * $lanes + p * lda));
                    }
                    for (j, sums) in acc.iter_mut().enumerate() {
                        let y = $set1(*b.add(p * rsb + j * csb));
                        for (s, x) in sums.iter_mut().zip(&x) {
                            *s = $fmadd(*x, y, *s);
                        }
                    }
                }
                let (alpha, scale) = ($set1(alpha), $set1(beta));
                for (j, sums) in acc.iter().enumerate() {
                    for (v, s) in sums.iter().enumerate() {
                        let d = c.add(v * $lanes + j * ldc);
                        let y = $mul(*s, alpha);
                        $st(
                            d,
                            if beta == 0.0 {
                                y
                            } else {
                                $fmadd($ld(d), scale, y)
                            },
                        );
                    }
                }
            }
        }
    };
}

real_tile!(
    tile_f64x4,
    f64,
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_setzero_pd,
    _mm256_set1_pd,
    _mm256_fmadd_pd,
    _mm256_mul_pd
);
real_tile!(
    tile_f64x2,
    f64,
    2,
    _mm_loadu_pd,
    _mm_storeu_pd,
    _mm_setzero_pd,
    _mm_set1_pd,
    _mm_fmadd_pd,
    _mm_mul_pd
);
real_tile!(
    tile_f64x1,
    f64,
    1,
    _mm_load_sd,
    _mm_store_sd,
    _mm_setzero_pd,
    _mm_set_sd,
    _mm_fmadd_sd,
    _mm_mul_sd
);
real_tile!(
    tile_f32x8,
    f32,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_fmadd_ps,
    _mm256_mul_ps
);
real_tile!(
    tile_f32x4,
    f32,
    4,
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_setzero_ps,
    _mm_set1_ps,
    _mm_fmadd_ps,
    _mm_mul_ps
);
real_tile!(
    tile_f32x1,
    f32,
    1,
    _mm_load_ss,
    _mm_store_ss,
    _mm_setzero_ps,
    _mm_set_ss,
    _mm_fmadd_ss,
    _mm_mul_ss
);

/// Runs `$tile::<MV, NR>` over the columns of a group of rows: `$nr` at a time, then four where
/// `$nr` is more, then the rest.
macro_rules! columns {
    ($tile:ident, $mv:literal, $nr:literal, $n:ident, $k:ident, $a:expr, $lda:ident, $b:ident, $rsb:ident, $csb:ident, $c:expr, $ldc:ident, $alpha:ident, $beta:ident) => {{
        let (a, c) = ($a, $c);
        let mut j = 0;
        while j + $nr <= $n {
            let (b, c) = ($b.add(j * $csb), c.add(j * $ldc));
            $tile::<$mv, $nr>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta);
            j += $nr;
        }
        if $nr > 4 && j + 4 <= $n {
            let (b, c) = ($b.add(j * $csb), c.add(j * $ldc));
            $tile::<$mv, 4>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta);
            j += 4;
        }
        // Past the end when no columns are left, so not dereferenced then.
        let (b, c) = ($b.wrapping_add(j * $csb), c.wrapping_add(j * $ldc));
        match $n - j {
            3 => $tile::<$mv, 3>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            2 => $tile::<$mv, 2>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            1 => $tile::<$mv, 1>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            _ => {}
        }
    }};
}

/// One `Complex<f32>` in the low half of a vector, the high half zeros.
///
/// # Safety
///
/// `p` must be valid for the read.
#[inline(always)]
unsafe fn ld_c32(p: *const f32) -> __m128 {
    // SAFETY: an unaligned read of two `f32`, as the caller guarantees; SSE2 is part of x86-64.
    unsafe { _mm_castsi128_ps(_mm_loadu_si64(p.cast())) }
}

/// Writes the low half of a vector, one `Complex<f32>`.
///
/// # Safety
///
/// `p` must be valid for the write.
#[inline(always)]
unsafe fn st_c32(p: *mut f32, v: __m128) {
    // SAFETY: an unaligned write of two `f32`, as the caller guarantees.
    unsafe { _mm_storeu_si64(p.cast(), _mm_castps_si128(v)) }
}

/// A tile of [`Real::direct_complex`] of `$t` for AVX2 and FMA, in vectors of `$pairs` complex
/// numbers as they lie in memory: `MV` vectors of rows by `NR` columns. The column of `a` times
/// the real parts of `op(b)` is summed in `re` and times the imaginary parts in `im`; the product
/// is then `re` and `im` with its parts swapped, subtracted in the real lanes and added in the
/// imaginary ones (`addsub`), or the other way about for a conjugated `op(b)`.
macro_rules! complex_tile {
    ($name:ident, $t:ident, $pairs:literal, $ld:ident, $st:ident, $zero:ident, $set1:ident, $fmadd:ident, $mul:ident, $addsub:ident, $sub:ident, $swap:ident, $imm:literal) => {
        /// A tile of [`Real::direct_complex`]: see [`complex_tile`].
        ///
        /// # Safety
        ///
        /// As for [`Real::direct_complex`], for the tile, and the processor must have AVX2 and
        /// FMA.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name<const MV: usize, const NR: usize, const CJ: bool>(
            k: usize,
            a: *const Complex<$t>,
            lda: usize,
            b: *const Complex<$t>,
            rsb: usize,
            csb: usize,
            c: *mut Complex<$t>,
            ldc: usize,
            alpha: Complex<$t>,
            beta: Complex<$t>,
        ) {
            // SAFETY: as the caller guarantees; `Complex` is `repr(C)`, its parts in turn.
            unsafe {
                let mut re = [[$zero(); MV]; NR];
                let mut im = [[$zero(); MV]; NR];
                for p in 0..k {
                    let mut x = [$zero(); MV];
                    for (v, x) in x.iter_mut().enumerate() {
                        *x = $ld(a.add(v * $pairs + p * lda).cast::<$t>());
                    }
                    for j in 0..NR {
                        let y = *b.add(p * rsb + j * csb);
                        let (yr, yi) = ($set1(y.re), $set1(y.im));
                        for v in 0..MV {
                            re[j][v] = $fmadd(x[v], yr, re[j][v]);
                            im[j][v] = $fmadd(x[v], yi, im[j][v]);
                        }
                    }
                }
                let zero = beta.re == 0.0 && beta.im == 0.0;
                // `(-im, im)` of `alpha` and `beta` in the lanes of a complex number.
                let (ar, ai) = ($set1(alpha.re), $addsub($zero(), $set1(alpha.im)));
                let (br, bi) = ($set1(beta.re), $addsub($zero(), $set1(beta.im)));
                for j in 0..NR {
                    for v in 0..MV {
                        let d = c.add(v * $pairs + j * ldc).cast::<$t>();
                        let t = $swap::<$imm>(im[j][v]);
                        let t = if CJ { $sub($zero(), t) } else { t };
                        let s = $addsub(re[j][v], t);
                        let mut y = $fmadd($swap::<$imm>(s), ai, $mul(s, ar));
                        if !zero {
                            let o = $ld(d);
                            y = $fmadd(o, br, y);
                            y = $fmadd($swap::<$imm>(o), bi, y);
                        }
                        $st(d, y);
                    }
                }
            }
        }
    };
}

complex_tile!(
    complex_tile_f64x2,
    f64,
    2,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_setzero_pd,
    _mm256_set1_pd,
    _mm256_fmadd_pd,
    _mm256_mul_pd,
    _mm256_addsub_pd,
    _mm256_sub_pd,
    _mm256_permute_pd,
    0b0101
);
complex_tile!(
    complex_tile_f64x1,
    f64,
    1,
    _mm_loadu_pd,
    _mm_storeu_pd,
    _mm_setzero_pd,
    _mm_set1_pd,
    _mm_fmadd_pd,
    _mm_mul_pd,
    _mm_addsub_pd,
    _mm_sub_pd,
    _mm_permute_pd,
    0b01
);
complex_tile!(
    complex_tile_f32x4,
    f32,
    4,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_fmadd_ps,
    _mm256_mul_ps,
    _mm256_addsub_ps,
    _mm256_sub_ps,
    _mm256_permute_ps,
    0b10_11_00_01
);
complex_tile!(
    complex_tile_f32x2,
    f32,
    2,
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_setzero_ps,
    _mm_set1_ps,
    _mm_fmadd_ps,
    _mm_mul_ps,
    _mm_addsub_ps,
    _mm_sub_ps,
    _mm_permute_ps,
    0b10_11_00_01
);
complex_tile!(
    complex_tile_f32x1,
    f32,
    1,
    ld_c32,
    st_c32,
    _mm_setzero_ps,
    _mm_set1_ps,
    _mm_fmadd_ps,
    _mm_mul_ps,
    _mm_addsub_ps,
    _mm_sub_ps,
    _mm_permute_ps,
    0b10_11_00_01
);

/// Runs `$tile::<MV, NR, CJ>` over the columns of a group of rows: `$nr` (3 or 4) at a time,
/// then the rest.
macro_rules! complex_columns {
    ($tile:ident, $mv:literal, $nr:literal, $cj:ident, $n:ident, $k:ident, $a:expr, $lda:ident, $b:ident, $rsb:ident, $csb:ident, $c:expr, $ldc:ident, $alpha:ident, $beta:ident) => {{
        let (a, c) = ($a, $c);
        let mut j = 0;
        while j + $nr <= $n {
            let (b, c) = ($b.add(j * $csb), c.add(j * $ldc));
            $tile::<$mv, $nr, $cj>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta);
            j += $nr;
        }
        // Past the end when no columns are left, so not dereferenced then.
        let (b, c) = ($b.wrapping_add(j * $csb), c.wrapping_add(j * $ldc));
        match $n - j {
            3 => $tile::<$mv, 3, $cj>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            2 => $tile::<$mv, 2, $cj>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            1 => $tile::<$mv, 1, $cj>($k, a, $lda, b, $rsb, $csb, c, $ldc, $alpha, $beta),
            _ => {}
        }
    }};
}

/// [`Real::direct`] of `f64` for AVX2 and FMA: 8 rows by 6 columns (12 sums), 4 rows by 8, 2 by
/// 8, then a row by 8.
///
/// # Safety
///
/// As for [`Real::direct`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_f64(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *const f64,
    rsb: usize,
    csb: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 8 <= m {
            columns!(
                tile_f64x4,
                2,
                6,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 8;
        }
        if i + 4 <= m {
            columns!(
                tile_f64x4,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 4;
        }
        if i + 2 <= m {
            columns!(
                tile_f64x2,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 2;
        }
        if i < m {
            columns!(
                tile_f64x1,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
        }
    }
}

/// [`Real::direct`] of `f32` for AVX2 and FMA: 16 rows by 6 columns (12 sums), 8 rows by 8, 4 by
/// 8, then a row by 8 at a time.
///
/// # Safety
///
/// As for [`Real::direct`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_f32(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    rsb: usize,
    csb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 16 <= m {
            columns!(
                tile_f32x8,
                2,
                6,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 16;
        }
        if i + 8 <= m {
            columns!(
                tile_f32x8,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 8;
        }
        if i + 4 <= m {
            columns!(
                tile_f32x4,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 4;
        }
        while i < m {
            columns!(
                tile_f32x1,
                1,
                8,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 1;
        }
    }
}

/// [`Real::direct_complex`] of `f64` for AVX2 and FMA: 4 rows by 3 columns (12 sums), 2 rows by
/// 4, then a row by 4.
///
/// # Safety
///
/// As for [`Real::direct_complex`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_complex_f64<const CJ: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<f64>,
    a: *const Complex<f64>,
    lda: usize,
    b: *const Complex<f64>,
    rsb: usize,
    csb: usize,
    beta: Complex<f64>,
    c: *mut Complex<f64>,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 4 <= m {
            complex_columns!(
                complex_tile_f64x2,
                2,
                3,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 4;
        }
        if i + 2 <= m {
            complex_columns!(
                complex_tile_f64x2,
                1,
                4,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 2;
        }
        if i < m {
            complex_columns!(
                complex_tile_f64x1,
                1,
                4,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
        }
    }
}

/// [`Real::direct_complex`] of `f32` for AVX2 and FMA: 8 rows by 3 columns (12 sums), 4 rows by
/// 4, 2 by 4, then a row by 4.
///
/// # Safety
///
/// As for [`Real::direct_complex`], and the processor must have AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn direct_complex_f32<const CJ: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<f32>,
    a: *const Complex<f32>,
    lda: usize,
    b: *const Complex<f32>,
    rsb: usize,
    csb: usize,
    beta: Complex<f32>,
    c: *mut Complex<f32>,
    ldc: usize,
) {
    // SAFETY: as the caller guarantees; each group of rows is inside the block.
    unsafe {
        let mut i = 0;
        while i + 8 <= m {
            complex_columns!(
                complex_tile_f32x4,
                2,
                3,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 8;
        }
        if i + 4 <= m {
            complex_columns!(
                complex_tile_f32x4,
                1,
                4,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 4;
        }
        if i + 2 <= m {
            complex_columns!(
                complex_tile_f32x2,
                1,
                4,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
            i += 2;
        }
        if i < m {
            complex_columns!(
                complex_tile_f32x1,
                1,
                4,
                CJ,
                n,
                k,
                a.add(i),
                lda,
                b,
                rsb,
                csb,
                c.add(i),
                ldc,
                alpha,
                beta
            );
        }
    }
}

/// The width of the next panel of `op(b)` when `r` columns are left, of both types: six, but
/// four or two where they cover the rest in fewer steps or without padding.
#[inline(always)]
fn width(r: usize) -> usize {
    if r >= 9 || r == 6 || r == 5 {
        6
    } else if r >= 3 {
        4
    } else {
        2
    }
}

/// The steps of `k` of a packed block of the portable kernels: what they had before the kernels
/// for AVX2 and FMA were written, so that a processor without the two sums every product in the
/// blocks it did, to the same bits.
const PORTABLE_KC: usize = 512;

impl Real for f64 {
    const MR: usize = 8;
    const NR: usize = 6;
    const KC: usize = 256;
    const MC: usize = 128;
    const NC: usize = 2040;
    const SKINNY: usize = 32;

    #[inline(always)]
    fn kc() -> usize {
        if avx2_fma() { Self::KC } else { PORTABLE_KC }
    }

    #[inline(always)]
    fn width(r: usize) -> usize {
        width(r)
    }

    #[inline(always)]
    unsafe fn kernel(
        nr: usize,
        kc: usize,
        a: *const f64,
        sa: usize,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
        beta: f64,
    ) {
        // SAFETY: as the caller guarantees; the kernels for AVX2 and FMA run only on a processor
        // that has them.
        unsafe {
            if !avx2_fma() {
                portable_f64(nr, kc, a, sa, b, c, ldc, beta);
                return;
            }
            match nr {
                6 => kernel_f64::<6>(kc, a, sa, b, c, ldc, beta),
                4 => kernel_f64::<4>(kc, a, sa, b, c, ldc, beta),
                _ => kernel_f64_2(kc, a, sa, b, c, ldc, beta),
            }
        }
    }

    #[inline(always)]
    fn fma(c: f64, a: f64, b: f64) -> f64 {
        c + a * b
    }

    #[inline(never)]
    unsafe fn pack_t(
        dst: *mut f64,
        src: *const f64,
        ld: usize,
        h: usize,
        kc: usize,
        w: usize,
        scale: f64,
    ) {
        // SAFETY: as the caller guarantees; AVX2 is there when its function runs.
        unsafe {
            if avx2_fma() {
                pack_t_f64(dst, src, ld, h, kc, w, scale);
            } else {
                generic::pack_t(dst, src, ld, h, kc, w, scale);
            }
        }
    }

    #[inline(never)]
    unsafe fn direct(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: *const f64,
        lda: usize,
        b: *const f64,
        rsb: usize,
        csb: usize,
        beta: f64,
        c: *mut f64,
        ldc: usize,
    ) {
        // SAFETY: as the caller guarantees; AVX2 and FMA are there when their function runs.
        unsafe {
            if avx2_fma() {
                direct_f64(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            } else {
                generic::direct(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            }
        }
    }

    #[inline(never)]
    unsafe fn direct_complex<const CJ: bool>(
        m: usize,
        n: usize,
        k: usize,
        alpha: Complex<f64>,
        a: *const Complex<f64>,
        lda: usize,
        b: *const Complex<f64>,
        rsb: usize,
        csb: usize,
        beta: Complex<f64>,
        c: *mut Complex<f64>,
        ldc: usize,
    ) {
        // SAFETY: as the caller guarantees; AVX2 and FMA are there when their function runs.
        unsafe {
            if avx2_fma() {
                direct_complex_f64::<CJ>(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            } else {
                generic::direct_complex::<f64, CJ>(
                    m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc,
                );
            }
        }
    }
}

impl Real for f32 {
    const MR: usize = 16;
    const NR: usize = 6;
    const KC: usize = 256;
    const MC: usize = 256;
    const NC: usize = 4080;
    const SKINNY: usize = 32;

    #[inline(always)]
    fn kc() -> usize {
        if avx2_fma() { Self::KC } else { PORTABLE_KC }
    }

    #[inline(always)]
    fn width(r: usize) -> usize {
        width(r)
    }

    #[inline(always)]
    unsafe fn kernel(
        nr: usize,
        kc: usize,
        a: *const f32,
        sa: usize,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
        beta: f32,
    ) {
        // SAFETY: as the caller guarantees; the kernels for AVX2 and FMA run only on a processor
        // that has them.
        unsafe {
            if !avx2_fma() {
                portable_f32(nr, kc, a, sa, b, c, ldc, beta);
                return;
            }
            match nr {
                6 => kernel_f32::<6>(kc, a, sa, b, c, ldc, beta),
                4 => kernel_f32::<4>(kc, a, sa, b, c, ldc, beta),
                _ => kernel_f32_2(kc, a, sa, b, c, ldc, beta),
            }
        }
    }

    #[inline(always)]
    fn fma(c: f32, a: f32, b: f32) -> f32 {
        c + a * b
    }

    #[inline(never)]
    unsafe fn pack_t(
        dst: *mut f32,
        src: *const f32,
        ld: usize,
        h: usize,
        kc: usize,
        w: usize,
        scale: f32,
    ) {
        // SAFETY: as the caller guarantees; AVX2 is there when its function runs.
        unsafe {
            if avx2_fma() {
                pack_t_f32(dst, src, ld, h, kc, w, scale);
            } else {
                generic::pack_t(dst, src, ld, h, kc, w, scale);
            }
        }
    }

    #[inline(never)]
    unsafe fn direct(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const f32,
        lda: usize,
        b: *const f32,
        rsb: usize,
        csb: usize,
        beta: f32,
        c: *mut f32,
        ldc: usize,
    ) {
        // SAFETY: as the caller guarantees; AVX2 and FMA are there when their function runs.
        unsafe {
            if avx2_fma() {
                direct_f32(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            } else {
                generic::direct(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            }
        }
    }

    #[inline(never)]
    unsafe fn direct_complex<const CJ: bool>(
        m: usize,
        n: usize,
        k: usize,
        alpha: Complex<f32>,
        a: *const Complex<f32>,
        lda: usize,
        b: *const Complex<f32>,
        rsb: usize,
        csb: usize,
        beta: Complex<f32>,
        c: *mut Complex<f32>,
        ldc: usize,
    ) {
        // SAFETY: as the caller guarantees; AVX2 and FMA are there when their function runs.
        unsafe {
            if avx2_fma() {
                direct_complex_f32::<CJ>(m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc);
            } else {
                generic::direct_complex::<f32, CJ>(
                    m, n, k, alpha, a, lda, b, rsb, csb, beta, c, ldc,
                );
            }
        }
    }
}
