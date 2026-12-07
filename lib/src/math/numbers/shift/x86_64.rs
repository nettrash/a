//! The `x86_64` kernels of the shifts, on AVX2: thirty-two bytes at a time in byte lanes, through
//! the intrinsics of `core::arch`, when the CPU has AVX2, which is looked up once and kept by the
//! standard library; the portable kernels without it, and below 32 bytes.
//!
//! # Byte lanes
//!
//! As in the aarch64 kernels, a shift by `r` bits, from 1 to 7, makes each byte of the result
//! from two bytes of the input, the byte at its position and a neighbour, with no carry from one
//! byte to the next, and the kernels work in the order of memory, so that one kernel serves both
//! byte orders with no byte reversal. AVX2 has no shift of bytes: the lanes of sixteen bits are
//! shifted (`vpsllw`, `vpsrlw`, with the count in a register) and the bits that crossed from one
//! byte of a lane into the other masked off (`vpand`), then the two halves joined (`vpor`). The
//! neighbours of a block are loaded, one byte off: an unaligned load costs no more than an
//! aligned one on the cores that have AVX2 unless it crosses a line of the cache, and the
//! instruction that would make the neighbours from two blocks (`vpalignr`) works within halves
//! of sixteen bytes, so it would need a `vperm2i128` before it. A block is two loads, two
//! shifts, two `and`s, an `or` and a store.
//!
//! # In place
//!
//! A kernel may write its result over its input, as the aarch64 kernels do, and the order is
//! theirs: a left shift little-endian runs from the top down, the other shifts from low addresses
//! up; each block and its neighbours are loaded before the block before them is stored, and the
//! block at the far end, which lies over the last regular one, is loaded first and stored last.
//! Its neighbours include the byte beyond the input, which is not read: they are made from the
//! block itself and that byte (`vperm2i128` and `vpalignr`, once a call).
//!
//! These kernels have been tested for correctness under emulation only; their speed has not been
//! measured.

use super::portable;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_cvtsi32_si128, _mm256_alignr_epi8, _mm256_and_si256, _mm256_blendv_epi8,
    _mm256_loadu_si256, _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi8,
    _mm256_setzero_si256, _mm256_sll_epi16, _mm256_srl_epi16, _mm256_storeu_si256,
};

/// The bytes of a block.
const BLOCK: usize = 32;

/// Whether the CPU has AVX2: looked up once, by the standard library.
#[inline(always)]
fn avx2() -> bool {
    !cfg!(a_baseline) && std::is_x86_feature_detected!("avx2")
}

/// Writes positions `q..q + l` of `x << (8q + r)` at the least significant end `dst` in the
/// layout `BE`, as the portable kernel states it: by the kernel of AVX2 from [`BLOCK`] bytes
/// when the CPU has it, by the portable one otherwise.
///
/// # Safety
///
/// As for the portable kernel: `l >= 16`, `r` from 1 to 7; the `l` bytes at `src` must be valid
/// for reads and the bytes at positions `q..q + l` at `dst` for writes. If they overlap, `dst`
/// must be `src` little-endian, and big-endian at most `src + 1`.
#[inline(always)]
pub(super) unsafe fn shl_bits<const BE: bool>(
    dst: *mut u8,
    src: *const u8,
    l: usize,
    q: usize,
    r: u32,
) {
    // SAFETY: forwarded; AVX2 is checked before its kernel runs.
    unsafe {
        if l >= BLOCK && avx2() {
            shl_bits_avx2::<BE>(dst, src, l, q, r);
        } else {
            portable::shl_bits::<BE>(dst, src, l, q, r);
        }
    }
}

/// Writes positions `0..n` of `x >> (8q + r)` at the least significant end `dst` in the layout
/// `BE`, as the portable kernel states it: by the kernel of AVX2 from [`BLOCK`] bytes of
/// quotient when the CPU has it, by the portable one otherwise.
///
/// # Safety
///
/// As for the portable kernel: `n >= 16`, `l - q` is `n` or `n + 1`, `r` from 1 to 7; positions
/// `q..q + n` at `src` must be valid for reads and positions `0..n` at `dst` for writes. If they
/// overlap, `dst` must be `src` little-endian, and big-endian `src - (l - q - n)`.
#[inline(always)]
pub(super) unsafe fn shr_bits<const BE: bool>(
    dst: *mut u8,
    src: *const u8,
    l: usize,
    q: usize,
    r: u32,
    n: usize,
    above: u8,
) {
    // SAFETY: forwarded; AVX2 is checked before its kernel runs.
    unsafe {
        if n >= BLOCK && avx2() {
            shr_bits_avx2::<BE>(dst, src, q, r, n, above);
        } else {
            portable::shr_bits::<BE>(dst, src, l, q, r, n, above);
        }
    }
}

/// [`shl_bits`] on AVX2, for `l >= 32`.
///
/// # Safety
///
/// As for [`shl_bits`], `l >= 32`, and the CPU must have AVX2.
#[target_feature(enable = "avx2")]
unsafe fn shl_bits_avx2<const BE: bool>(dst: *mut u8, src: *const u8, l: usize, q: usize, r: u32) {
    // SAFETY: as the caller guarantees. Little-endian the result lies `q` bytes above the input
    // and is written from the top down; big-endian the result's bytes from the most significant
    // are at `dst - q - l` and the input's at `src - l`, at most one byte higher, written upwards.
    unsafe {
        let lanes = Lanes::new(r);
        if BE {
            up_with_next::<true>(dst.sub(q + l), src.sub(l), l, lanes, 0);
        } else {
            down_with_previous(dst.add(q), src, l, lanes);
        }
    }
}

/// [`shr_bits`] on AVX2, for `n >= 32`.
///
/// # Safety
///
/// As for [`shr_bits`], `n >= 32`, and the CPU must have AVX2.
#[target_feature(enable = "avx2")]
unsafe fn shr_bits_avx2<const BE: bool>(
    dst: *mut u8,
    src: *const u8,
    q: usize,
    r: u32,
    n: usize,
    above: u8,
) {
    // SAFETY: as the caller guarantees. Little-endian the result lies `q` bytes below the input,
    // its byte above the top `above`; big-endian the quotient's bytes from the most significant
    // are at `dst - n` and the input's at `src - q - n`, at most one byte higher, the byte before
    // them `above`. Both are written upwards.
    unsafe {
        let lanes = Lanes::new(8 - r);
        if BE {
            up_with_previous(dst.sub(n), src.sub(q + n), n, lanes, above);
        } else {
            up_with_next::<false>(dst, src.add(q), n, lanes, above);
        }
    }
}

/// A shift in byte lanes: the count of the bytes shifted left, from 1 to 7, with the bits they
/// keep, and the count of the bytes shifted right, 8 less the other, with theirs.
#[derive(Clone, Copy)]
struct Lanes {
    left: __m128i,
    left_kept: __m256i,
    right: __m128i,
    right_kept: __m256i,
}

impl Lanes {
    /// The lanes of a shift whose bytes shifted left go `left` bits up, from 1 to 7.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(left: u32) -> Lanes {
        Lanes {
            left: _mm_cvtsi32_si128(left as i32),
            left_kept: _mm256_set1_epi8((0xFFu32 << left) as u8 as i8),
            right: _mm_cvtsi32_si128(8 - left as i32),
            right_kept: _mm256_set1_epi8((0xFFu32 >> (8 - left)) as u8 as i8),
        }
    }
}

/// The bytes of `block` and of its `neighbour` combined in each lane: `block` shifted left and
/// the neighbour right when `BLOCK_UP` (a left shift), the other way round otherwise (a right
/// shift).
#[inline]
#[target_feature(enable = "avx2")]
fn combine<const BLOCK_UP: bool>(block: __m256i, neighbour: __m256i, lanes: Lanes) -> __m256i {
    let (up, down) = if BLOCK_UP {
        (block, neighbour)
    } else {
        (neighbour, block)
    };
    _mm256_or_si256(
        _mm256_and_si256(_mm256_sll_epi16(up, lanes.left), lanes.left_kept),
        _mm256_and_si256(_mm256_srl_epi16(down, lanes.right), lanes.right_kept),
    )
}

/// Thirty-two bytes at `p`, at any alignment.
///
/// # Safety
///
/// The bytes must be valid for reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(p: *const u8) -> __m256i {
    // SAFETY: as the caller guarantees.
    unsafe { _mm256_loadu_si256(p.cast()) }
}

/// Writes thirty-two bytes at `p`, at any alignment.
///
/// # Safety
///
/// The bytes must be valid for writes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store(p: *mut u8, v: __m256i) {
    // SAFETY: as the caller guarantees.
    unsafe { _mm256_storeu_si256(p.cast(), v) }
}

/// The thirty-two bytes one position after the block `v`, whose next block begins with the first
/// byte of `w`.
#[inline]
#[target_feature(enable = "avx2")]
fn after(v: __m256i, w: __m256i) -> __m256i {
    // The high half of `v` then the low half of `w`: each half of `v` followed by its next bytes.
    _mm256_alignr_epi8::<1>(_mm256_permute2x128_si256::<0x21>(v, w), v)
}

/// The thirty-two bytes one position before the block `v`, whose block before ends with the last
/// byte of `u`.
#[inline]
#[target_feature(enable = "avx2")]
fn before(u: __m256i, v: __m256i) -> __m256i {
    // The high half of `u` then the low half of `v`: each half of `v` preceded by its bytes before.
    _mm256_alignr_epi8::<15>(v, _mm256_permute2x128_si256::<0x21>(u, v))
}

/// Writes `out[i]`, `x[i]` combined with `x[i + 1]` (see [`combine`]), for `i` in `0..n`, `x[n]`
/// being `edge`, in byte lanes from low addresses up, `n >= 32`.
///
/// The regular blocks are at `0, 32, …`, as many as end below `n`, and load their next bytes; the
/// top block, at `n - 32` (over the last regular one), takes `edge` as its next byte, and is
/// loaded first and stored last. The byte `x[n]` is never read.
///
/// # Safety
///
/// The CPU must have AVX2; the `n` bytes at `x` must be valid for reads and the `n` at `out` for
/// writes; `out` may lie anywhere below `x`, or up to one byte above.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn up_with_next<const BLOCK_UP: bool>(
    out: *mut u8,
    x: *const u8,
    n: usize,
    lanes: Lanes,
    edge: u8,
) {
    // SAFETY: every load lies in `x[0..n]`: a regular block at `i` reads `x[i..i + 33]` with
    // `i + 33 <= n`. Every store lies in `out[0..n]`. Before a block's store, the blocks it
    // reaches into have been loaded: `out` at most one byte above `x` reaches at most the first
    // byte of the next block, which is loaded with its next bytes before the store; and the top
    // block is loaded first.
    unsafe {
        let top = load(x.add(n - BLOCK));
        let top_next = after(top, _mm256_set1_epi8(edge as i8));
        let regular = (n - 1) / BLOCK;
        if regular > 0 {
            let mut i = 0;
            let (mut v, mut w) = (load(x), load(x.add(1)));
            for _ in 1..regular {
                let (v1, w1) = (load(x.add(i + BLOCK)), load(x.add(i + BLOCK + 1)));
                store(out.add(i), combine::<BLOCK_UP>(v, w, lanes));
                (v, w) = (v1, w1);
                i += BLOCK;
            }
            store(out.add(i), combine::<BLOCK_UP>(v, w, lanes));
        }
        store(
            out.add(n - BLOCK),
            combine::<BLOCK_UP>(top, top_next, lanes),
        );
    }
}

/// Writes `out[i] = x[i] >> r | x[i - 1] << (8 - r)` for `i` in `0..n`, `x[-1]` being `edge`, in
/// byte lanes from low addresses up, `n >= 32`, for the right shift in `lanes`.
///
/// The bottom block, at 0, takes `edge` as its previous byte; the blocks at `32, 64, …` that end
/// below `n` are regular and load their previous bytes; the top block, at `n - 32`, over the last
/// of them (or the bottom one itself, for 32 bytes), is loaded first and stored last.
///
/// # Safety
///
/// The CPU must have AVX2; the `n` bytes at `x` must be valid for reads and the `n` at `out` for
/// writes; `out` may lie anywhere below `x`, or at it.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn up_with_previous(out: *mut u8, x: *const u8, n: usize, lanes: Lanes, edge: u8) {
    // SAFETY: every load lies in `x[0..n]`: a block at `i >= 32` reads `x[i - 1..i + 32]` with
    // `i + 32 <= n - 1`, and the top block's previous bytes are read from `x + max(n, 33) - 33`,
    // with `n >= 32`. Every store lies in `out[0..n]`. A block's store reaches no byte of `x`
    // above its own, and the top block is loaded first.
    unsafe {
        let bottom = load(x);
        let bottom_previous = before(_mm256_set1_epi8(edge as i8), bottom);
        // The top block's previous bytes, from one byte before it, or for 32 bytes, where that is
        // before `x`, those of the bottom block: chosen without a branch.
        let top = load(x.add(n - BLOCK));
        let loaded = load(x.add(n.max(BLOCK + 1) - (BLOCK + 1)));
        let is_bottom = _mm256_set1_epi8(-i8::from(n == BLOCK));
        let top_previous = _mm256_blendv_epi8(loaded, bottom_previous, is_bottom);
        let (mut v, mut w) = (bottom, bottom_previous);
        let mut i = 0;
        // The regular blocks, after the bottom one.
        for _ in 1..(n - 1) / BLOCK {
            let (v1, w1) = (load(x.add(i + BLOCK)), load(x.add(i + BLOCK - 1)));
            store(out.add(i), combine::<false>(v, w, lanes));
            (v, w) = (v1, w1);
            i += BLOCK;
        }
        store(out.add(i), combine::<false>(v, w, lanes));
        store(
            out.add(n - BLOCK),
            combine::<false>(top, top_previous, lanes),
        );
    }
}

/// Writes `out[i] = x[i] << r | x[i - 1] >> (8 - r)` for `i` in `0..n`, `x[-1]` being zero, in
/// byte lanes from high addresses down, `n >= 32`, for the left shift in `lanes`.
///
/// The regular blocks are at `n - 32, n - 64, …`, those that begin after the first byte of `x`,
/// and load their previous bytes; the bottom block, at 0 (under the last regular one), takes zero
/// as its previous byte, and is loaded first and stored last.
///
/// # Safety
///
/// The CPU must have AVX2; the `n` bytes at `x` must be valid for reads and the `n` at `out` for
/// writes; `out` may lie anywhere above `x`, or at it.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn down_with_previous(out: *mut u8, x: *const u8, n: usize, lanes: Lanes) {
    // SAFETY: every load lies in `x[0..n]`: a regular block at `i >= 1` reads `x[i - 1..i + 32]`
    // with `i + 32 <= n`. Every store lies in `out[0..n]`. `out` at or above `x` reaches only
    // bytes of `x` at or above the block's own, which have been loaded, and the bottom block is
    // loaded first.
    unsafe {
        let bottom = load(x);
        let bottom_previous = before(_mm256_setzero_si256(), bottom);
        let mut i = n - BLOCK;
        if i > 0 {
            let (mut v, mut w) = (load(x.add(i)), load(x.add(i - 1)));
            while i > BLOCK {
                let (v1, w1) = (load(x.add(i - BLOCK)), load(x.add(i - BLOCK - 1)));
                store(out.add(i), combine::<true>(v, w, lanes));
                (v, w) = (v1, w1);
                i -= BLOCK;
            }
            store(out.add(i), combine::<true>(v, w, lanes));
        }
        store(out, combine::<true>(bottom, bottom_previous, lanes));
    }
}
