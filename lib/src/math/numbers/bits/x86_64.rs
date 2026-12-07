//! The `x86_64` kernels of the bitwise operations, on AVX2: thirty-two bytes at a time, through
//! the intrinsics of `core::arch`, when the CPU has AVX2, which is looked up once and kept by the
//! standard library; the portable kernels without it, and below 32 bytes.
//!
//! As in the aarch64 kernels, the loops run in the order of memory, the same for both byte orders,
//! and a block of an operand in the other byte order is the thirty-two bytes at the mirrored
//! place, reversed: `vpshufb` reverses each half of sixteen bytes and `vpermq` swaps the halves.
//! A block is two loads, the operation (`vpand`, `vpor`, `vpxor` or `vpandn`) and a store.
//!
//! Ones are counted in halves of bytes, by a table of sixteen counts in a register (`vpshufb`,
//! Muła's method): the counts of four blocks are added in bytes, at most 32 a byte, and the
//! bytes summed into four lanes of 64 bits by `vpsadbw`. Below 64 bytes, and without AVX2, the
//! words of eight bytes are counted by `popcnt` when the CPU has it (the baseline of `x86_64` has
//! not, and the portable code counts a word by shifts and masks there).
//!
//! These kernels have been tested for correctness under emulation only; their speed has not been
//! measured.

use super::portable;
use super::{AND, AND_NOT, NOT_AND, OR, XOR};
use core::arch::x86_64::{
    __m256i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64, _mm256_add_epi8,
    _mm256_add_epi64, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpgt_epi8,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_permute4x64_epi64,
    _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srli_epi16, _mm256_storeu_si256, _mm256_xor_si256,
};

/// The bytes of a block.
const BLOCK: usize = 32;

/// From this many bytes, the ones are counted by the kernel of AVX2: four blocks of the table's
/// counts, or two and the masked one that ends the run.
const COUNT: usize = 64;

/// Whether the CPU has AVX2: looked up once, by the standard library.
#[inline(always)]
fn avx2() -> bool {
    !cfg!(a_baseline) && std::is_x86_feature_detected!("avx2")
}

/// Whether the CPU has `popcnt` (with SSE4.2, as every CPU with either has both): looked up once,
/// by the standard library.
#[inline(always)]
fn popcnt() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("sse4.2")
        && std::is_x86_feature_detected!("popcnt")
}

/// Writes `dst[k] = OP(x[k], y[k])` for `k` in `0..n`, or with `y[n - 1 - k]` when `MIXED`, in
/// increasing order of the addresses, or decreasing when `DOWN`, as the portable kernel states
/// it: by the kernel of AVX2 from [`BLOCK`] bytes when the CPU has it, by the portable one
/// otherwise.
///
/// # Safety
///
/// The `n` bytes at `x` and `y` must be valid for reads and those at `dst` for writes; `dst` may
/// lie over `x` at the same address, below it when the order is increasing, or above it when it
/// is decreasing, and not over `y`.
#[inline]
pub(super) unsafe fn logic<const OP: u8, const MIXED: bool, const DOWN: bool>(
    dst: *mut u8,
    x: *const u8,
    y: *const u8,
    n: usize,
) {
    // SAFETY: forwarded; AVX2 is checked before its kernel runs.
    unsafe {
        if n >= BLOCK && avx2() {
            logic_avx2::<OP, MIXED, DOWN>(dst, x, y, n);
        } else {
            portable::logic::<OP, MIXED, DOWN>(dst, x, y, n);
        }
    }
}

/// Writes `dst[k] = src[n - 1 - k]` for `k` in `0..n`: by the kernel of AVX2 from [`BLOCK`] bytes
/// when the CPU has it, by the portable one otherwise.
///
/// # Safety
///
/// The `n` bytes at `src` must be valid for reads and those at `dst` for writes, apart from them.
#[inline]
pub(super) unsafe fn copy_reversed(dst: *mut u8, src: *const u8, n: usize) {
    // SAFETY: forwarded; AVX2 is checked before its kernel runs.
    unsafe {
        if n >= BLOCK && avx2() {
            copy_reversed_avx2(dst, src, n);
        } else {
            portable::copy_reversed(dst, src, n);
        }
    }
}

/// The number of ones in the `n` bytes at `p`: by the kernel of AVX2 from [`COUNT`] bytes when
/// the CPU has it, by `popcnt` when it has that, by the portable kernel otherwise.
///
/// # Safety
///
/// The `n` bytes must be valid for reads.
#[inline]
pub(super) unsafe fn count_ones(p: *const u8, n: usize) -> u64 {
    // SAFETY: forwarded; each feature is checked before its kernel runs.
    unsafe {
        if n >= COUNT && avx2() {
            count_ones_avx2(p, n)
        } else if popcnt() {
            count_ones_popcnt(p, n)
        } else {
            portable::count_ones(p, n)
        }
    }
}

/// The operation `OP` on the blocks `x` and `y`.
#[inline]
#[target_feature(enable = "avx2")]
fn op<const OP: u8>(x: __m256i, y: __m256i) -> __m256i {
    match OP {
        AND => _mm256_and_si256(x, y),
        OR => _mm256_or_si256(x, y),
        XOR => _mm256_xor_si256(x, y),
        AND_NOT => _mm256_andnot_si256(y, x),
        _ => {
            debug_assert!(OP == NOT_AND);
            _mm256_andnot_si256(x, y)
        }
    }
}

/// The thirty-two bytes of `v` in the reverse order.
#[inline]
#[target_feature(enable = "avx2")]
fn reversed(v: __m256i) -> __m256i {
    let within = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
        5, 4, 3, 2, 1, 0,
    );
    _mm256_permute4x64_epi64::<0x4E>(_mm256_shuffle_epi8(v, within))
}

/// The thirty-two bytes of the result at `k`: `OP` of those of `x` at `k` and those of `y` at `k`,
/// or, when `MIXED`, at the mirrored place `n - 32 - k`, reversed.
///
/// # Safety
///
/// The CPU must have AVX2; `k + 32 <= n`, and the bytes must be valid for reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block<const OP: u8, const MIXED: bool>(
    x: *const u8,
    y: *const u8,
    n: usize,
    k: usize,
) -> __m256i {
    // SAFETY: as the caller guarantees.
    unsafe {
        let a = _mm256_loadu_si256(x.add(k).cast());
        let b = if MIXED {
            reversed(_mm256_loadu_si256(y.add(n - BLOCK - k).cast()))
        } else {
            _mm256_loadu_si256(y.add(k).cast())
        };
        op::<OP>(a, b)
    }
}

/// [`logic`] on AVX2, for `n >= 32`: each block is read before a write reaches it, and the block
/// at the far end of the run, which overlaps the one before it when `n` is not a multiple of
/// thirty-two, is read first and written last.
///
/// # Safety
///
/// As for [`logic`], `n >= 32`, and the CPU must have AVX2.
#[target_feature(enable = "avx2")]
unsafe fn logic_avx2<const OP: u8, const MIXED: bool, const DOWN: bool>(
    dst: *mut u8,
    x: *const u8,
    y: *const u8,
    n: usize,
) {
    // SAFETY: as the caller guarantees: every read and write is of the `n` bytes, and every block
    // is read before a write reaches it.
    unsafe {
        let last = if DOWN { 0 } else { n - BLOCK };
        let w = block::<OP, MIXED>(x, y, n, last);
        if DOWN {
            let mut e = n;
            while e > BLOCK {
                e -= BLOCK;
                _mm256_storeu_si256(dst.add(e).cast(), block::<OP, MIXED>(x, y, n, e));
            }
        } else {
            let mut k = 0;
            while k + BLOCK < n {
                _mm256_storeu_si256(dst.add(k).cast(), block::<OP, MIXED>(x, y, n, k));
                k += BLOCK;
            }
        }
        _mm256_storeu_si256(dst.add(last).cast(), w);
    }
}

/// [`copy_reversed`] on AVX2, for `n >= 32`.
///
/// # Safety
///
/// As for [`copy_reversed`], `n >= 32`, and the CPU must have AVX2.
#[target_feature(enable = "avx2")]
unsafe fn copy_reversed_avx2(dst: *mut u8, src: *const u8, n: usize) {
    // SAFETY: every read is of the `n` bytes at `src` and every write of the `n` at `dst`; the
    // last block overlaps the one before it, with the same bytes.
    unsafe {
        let mut k = 0;
        while k + BLOCK < n {
            let v = _mm256_loadu_si256(src.add(n - BLOCK - k).cast());
            _mm256_storeu_si256(dst.add(k).cast(), reversed(v));
            k += BLOCK;
        }
        let v = _mm256_loadu_si256(src.cast());
        _mm256_storeu_si256(dst.add(n - BLOCK).cast(), reversed(v));
    }
}

/// The number of ones in each byte of `v`: the table's count of its low half and of its high
/// half.
#[inline]
#[target_feature(enable = "avx2")]
fn byte_counts(v: __m256i) -> __m256i {
    let table = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let half = _mm256_set1_epi8(0x0F);
    let low = _mm256_and_si256(v, half);
    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(v), half);
    _mm256_add_epi8(
        _mm256_shuffle_epi8(table, low),
        _mm256_shuffle_epi8(table, high),
    )
}

/// [`count_ones`] on AVX2, for `n >= 32`: four blocks a step, their counts added in bytes and
/// summed by `vpsadbw` into lanes of 64 bits; then a block a step; and the bytes past the last
/// whole block are counted from the thirty-two that end the run, those counted already masked
/// off.
///
/// # Safety
///
/// The `n >= 32` bytes must be valid for reads, and the CPU must have AVX2.
#[target_feature(enable = "avx2")]
unsafe fn count_ones_avx2(p: *const u8, n: usize) -> u64 {
    // SAFETY: every read is of the `n` bytes.
    unsafe {
        let zero = _mm256_setzero_si256();
        let count = |k: usize| byte_counts(_mm256_loadu_si256(p.add(k).cast()));
        let mut sums = zero;
        let mut k = 0;
        while n - k >= 4 * BLOCK {
            let t = _mm256_add_epi8(
                _mm256_add_epi8(count(k), count(k + BLOCK)),
                _mm256_add_epi8(count(k + 2 * BLOCK), count(k + 3 * BLOCK)),
            );
            sums = _mm256_add_epi64(sums, _mm256_sad_epu8(t, zero));
            k += 4 * BLOCK;
        }
        // Up to three blocks and the masked one: at most 32 a byte.
        let mut t = zero;
        while n - k >= BLOCK {
            t = _mm256_add_epi8(t, count(k));
            k += BLOCK;
        }
        if k < n {
            // The thirty-two bytes that end at `n`: lanes from `32 - (n - k)` up are new.
            let lanes = _mm256_setr_epi8(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31,
            );
            let counted = _mm256_set1_epi8((BLOCK - (n - k)) as i8 - 1);
            let new = _mm256_cmpgt_epi8(lanes, counted);
            let v = _mm256_loadu_si256(p.add(n - BLOCK).cast());
            t = _mm256_add_epi8(t, byte_counts(_mm256_and_si256(v, new)));
        }
        sums = _mm256_add_epi64(sums, _mm256_sad_epu8(t, zero));
        let s = _mm_add_epi64(
            _mm256_extracti128_si256::<0>(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as u64
    }
}

/// [`count_ones`] by `popcnt`, a word of eight bytes at a time, then the bytes left.
///
/// # Safety
///
/// The `n` bytes must be valid for reads, and the CPU must have `popcnt`.
#[target_feature(enable = "sse4.2,popcnt")]
unsafe fn count_ones_popcnt(p: *const u8, n: usize) -> u64 {
    let (mut k, mut ones) = (0, 0u64);
    // SAFETY: every read is of the `n` bytes; a word is read as `[u8; 8]`, of alignment 1.
    unsafe {
        while k + 8 <= n {
            let w = u64::from_ne_bytes(p.add(k).cast::<[u8; 8]>().read());
            ones += u64::from(w.count_ones());
            k += 8;
        }
        while k < n {
            ones += u64::from((*p.add(k)).count_ones());
            k += 1;
        }
    }
    ones
}
