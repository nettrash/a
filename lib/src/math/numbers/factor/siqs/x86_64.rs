//! The kernels of the sieve on `x86_64`, through the intrinsics of `core::arch`, on SSE2, which
//! every `x86_64` CPU has; the module `portable` has the same functions in plain Rust for the
//! other targets, for Miri and for `--cfg a_baseline`, and gives the same results.
//!
//! - [`root_hits`] and [`root_sum`]: the primes whose roots a position of a block hits, eight
//!   sixteen-bit lanes at a time (`pmulhuw` gives the quotient's estimate, `pmullw` its product),
//!   their lanes found from a mask of a bit each rather than tested one by one.
//! - [`scan`]: the bytes of a block with their top bit set, sixty-four at a time, each chunk set
//!   back to the initial value in the same pass.
//! - [`push`]: an entry written to a bucket of the large primes without the checks of its bounds.
//!
//! The runs of few sure hits and the buckets of the large primes are left to the sieve's own
//! loops, as in the portable kernels: the NEON kernels for them were chosen by measurements on
//! aarch64, which have no counterpart here yet.
//!
//! These kernels have been tested for correctness under emulation only; their speed has not been
//! measured.

use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_and_si128, _mm_cmpeq_epi16, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_movemask_epi8, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi16,
    _mm_set1_epi8, _mm_set1_epi16, _mm_setzero_si128, _mm_storeu_si128, _mm_sub_epi16,
    _mm_unpacklo_epi8,
};

/// The lanes of the primes `p` (and `m = ⌊2^16/p⌋`) one of whose roots `r1`, `r2` the offset in
/// `ov` hits: all ones where it does.
#[inline(always)]
fn hit_lanes(ov: __m128i, p: __m128i, m: __m128i, r1: __m128i, r2: __m128i) -> __m128i {
    // SAFETY: SSE2 is part of `x86_64`.
    unsafe {
        let q = _mm_mulhi_epu16(ov, m);
        let x = _mm_sub_epi16(ov, _mm_mullo_epi16(q, p));
        let d1 = _mm_sub_epi16(x, r1);
        let d2 = _mm_sub_epi16(x, r2);
        let zero = _mm_setzero_si128();
        _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi16(d1, zero), _mm_cmpeq_epi16(d1, p)),
            _mm_or_si128(_mm_cmpeq_epi16(d2, zero), _mm_cmpeq_epi16(d2, p)),
        )
    }
}

/// Whether the offset `o` hits a root of the prime of index `k`, as the portable kernel states it.
#[inline(always)]
fn hit(o: u16, p: &[u16], m: &[u16], r1: &[u16], r2: &[u16], k: usize) -> bool {
    let x = o.wrapping_sub((((u32::from(o) * u32::from(m[k])) >> 16) as u16).wrapping_mul(p[k]));
    let (d1, d2) = (x.wrapping_sub(r1[k]), x.wrapping_sub(r2[k]));
    d1 == 0 || d1 == p[k] || d2 == 0 || d2 == p[k]
}

/// The sum of the logarithms `lg[k]` of the primes `p[k]` whose roots the offset `o` hits, as
/// [`root_hits`] finds them, without a branch: the logarithms of eight primes widened to sixteen
/// bits and added to eight sums, which are added up before they could pass `2^16` (every 128
/// steps, a logarithm being below `2^8`).
#[inline(always)]
pub(super) fn root_sum(o: u16, p: &[u16], m: &[u16], r1: &[u16], r2: &[u16], lg: &[u8]) -> u32 {
    let n = p
        .len()
        .min(m.len())
        .min(r1.len())
        .min(r2.len())
        .min(lg.len());
    let whole = n / 8 * 8;
    let mut sum = 0u32;
    // SAFETY: SSE2 is part of `x86_64`, and every load reads eight lanes (eight bytes of `lg`)
    // from `i < whole <= n`, within each slice, at any alignment.
    unsafe {
        let ov = _mm_set1_epi16(o as i16);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i < whole {
            let stop = (i + 8 * 128).min(whole);
            let mut acc = zero;
            while i < stop {
                let h = hit_lanes(
                    ov,
                    _mm_loadu_si128(p.as_ptr().add(i).cast()),
                    _mm_loadu_si128(m.as_ptr().add(i).cast()),
                    _mm_loadu_si128(r1.as_ptr().add(i).cast()),
                    _mm_loadu_si128(r2.as_ptr().add(i).cast()),
                );
                let logs = _mm_unpacklo_epi8(_mm_loadl_epi64(lg.as_ptr().add(i).cast()), zero);
                acc = _mm_add_epi16(acc, _mm_and_si128(h, logs));
                i += 8;
            }
            let mut lanes = [0u16; 8];
            _mm_storeu_si128(lanes.as_mut_ptr().cast(), acc);
            sum += lanes.iter().map(|&l| u32::from(l)).sum::<u32>();
        }
    }
    for (k, &l) in lg.iter().enumerate().take(n).skip(whole) {
        if hit(o, p, m, r1, r2, k) {
            sum += u32::from(l);
        }
    }
    sum
}

/// Calls `f(k)` for each `k` whose prime `p[k]` has a root `r1[k]` or `r2[k]` (below it) that the
/// offset `o` hits modulo the prime, and rarely for others (each found prime is to be checked by a
/// division): `o mod p` is `o − ⌊o·m/2^16⌋·p` or that plus `p`, for `m = ⌊2^16/p⌋`.
#[inline(always)]
pub(super) fn root_hits(
    o: u16,
    p: &[u16],
    m: &[u16],
    r1: &[u16],
    r2: &[u16],
    mut f: impl FnMut(usize),
) {
    let n = p.len().min(m.len()).min(r1.len()).min(r2.len());
    let whole = n / 8 * 8;
    // SAFETY: SSE2 is part of `x86_64`, and every load reads eight lanes from `i < whole <= n`,
    // within each slice, at any alignment.
    unsafe {
        let ov = _mm_set1_epi16(o as i16);
        let zero = _mm_setzero_si128();
        let mut i = 0;
        while i < whole {
            let h = hit_lanes(
                ov,
                _mm_loadu_si128(p.as_ptr().add(i).cast()),
                _mm_loadu_si128(m.as_ptr().add(i).cast()),
                _mm_loadu_si128(r1.as_ptr().add(i).cast()),
                _mm_loadu_si128(r2.as_ptr().add(i).cast()),
            );
            // A byte a lane, then a bit a byte.
            let mut bits = (_mm_movemask_epi8(_mm_packs_epi16(h, zero)) & 0xFF) as u32;
            while bits != 0 {
                f(i + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
            i += 8;
        }
    }
    for k in whole..n {
        if hit(o, p, m, r1, r2, k) {
            f(k);
        }
    }
}

/// Whether [`run_few`] sieves the runs of one to three sure hits: not here, where the medium
/// sieve's own loop does.
pub(super) const RUN_FEW: bool = false;

/// The NEON kernel's counterpart, never called (see [`RUN_FEW`]): no primes done.
///
/// # Safety
///
/// None here; `unsafe` as the NEON kernel is, whose bytes added to are not checked.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_few<const SURE: u32>(
    _block: &mut [u8],
    _end: u32,
    _ps: &[u16],
    _lgs: &[u8],
    _m1: &mut [u16],
    _m2: &mut [u16],
    _b1: &mut [u16],
    _b2: &mut [u16],
) -> usize {
    0
}

/// Whether [`fill_run`] writes the buckets of runs of large primes: not here, where the bucket
/// sieve's own loop does.
pub(super) const FILL_RUN: bool = false;

/// The NEON kernel's counterpart, never called (see [`FILL_RUN`]): no primes done.
///
/// # Safety
///
/// None here; `unsafe` as the NEON kernel is, whose writes are not checked.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fill_run<const CAP: usize>(
    _ps: &[u32],
    _r1s: &[u32],
    _r2s: &[u32],
    _first: u32,
    _lane: u32,
    _sure: u32,
    _last: u32,
    _lens: &mut [u32],
    _buckets: &mut [[u32; CAP]],
) -> usize {
    0
}

/// Writes `entry` after the `lens[b]` entries of bucket `b` and adds one to `lens[b]`.
///
/// # Safety
///
/// `b < lens.len() <= buckets.len()` and `lens[b] < CAP`, which the bucket sieve makes sure of:
/// neither is checked.
#[inline(always)]
pub(super) unsafe fn push<const CAP: usize>(
    lens: &mut [u32],
    buckets: &mut [[u32; CAP]],
    b: usize,
    entry: u32,
) {
    debug_assert!(b < lens.len() && lens.len() <= buckets.len());
    debug_assert!((lens[b] as usize) < CAP);
    // SAFETY: as the caller makes sure, `b` is below the lengths of both slices and `lens[b]`
    // below `CAP`: every access is within its slice and array.
    unsafe {
        let count = lens.get_unchecked_mut(b);
        let k = *count as usize;
        *buckets.get_unchecked_mut(b).get_unchecked_mut(k) = entry;
        *count = k as u32 + 1;
    }
}

/// Pushes to `out` the position `i | byte << 16` of each byte of `block` (a multiple of 64 long)
/// with its top bit set, and sets every byte back to `init`.
#[inline(always)]
pub(super) fn scan(block: &mut [u8], init: u8, out: &mut Vec<u32>) {
    let (chunks, _) = block.as_chunks_mut::<64>();
    // SAFETY: SSE2 is part of `x86_64`, and each chunk is read and written within its 64 bytes,
    // at any alignment.
    unsafe {
        let iv = _mm_set1_epi8(init as i8);
        for (c, chunk) in chunks.iter_mut().enumerate() {
            let at = chunk.as_mut_ptr();
            let a = _mm_or_si128(
                _mm_loadu_si128(at.cast()),
                _mm_loadu_si128(at.add(16).cast()),
            );
            let b = _mm_or_si128(
                _mm_loadu_si128(at.add(32).cast()),
                _mm_loadu_si128(at.add(48).cast()),
            );
            // The top bits of the sixteen bytes.
            if _mm_movemask_epi8(_mm_or_si128(a, b)) != 0 {
                found(chunk, c, out);
            }
            _mm_storeu_si128(at.cast(), iv);
            _mm_storeu_si128(at.add(16).cast(), iv);
            _mm_storeu_si128(at.add(32).cast(), iv);
            _mm_storeu_si128(at.add(48).cast(), iv);
        }
    }
}

/// Pushes the positions of the bytes of chunk `c` with their top bit set, out of the scan's loop
/// so that it keeps its registers.
#[inline(never)]
#[cold]
fn found(chunk: &[u8; 64], c: usize, out: &mut Vec<u32>) {
    for q in 0..4 {
        // SAFETY: SSE2 is part of `x86_64`, and the load reads sixteen of the chunk's 64 bytes.
        let mut bits =
            unsafe { _mm_movemask_epi8(_mm_loadu_si128(chunk.as_ptr().add(16 * q).cast())) } as u32;
        while bits != 0 {
            let i = 16 * q + bits.trailing_zeros() as usize;
            out.push((64 * c + i) as u32 | u32::from(chunk[i]) << 16);
            bits &= bits - 1;
        }
    }
}
