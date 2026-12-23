//! The kernels of the hard leaves on `x86_64`: SSE2, which every `x86_64` CPU has, for the sums
//! before the blocks and the gathering of the leaves, and `popcnt` for the bits of a block when
//! the CPU has it, which is looked up once and kept by the standard library (the baseline of
//! `x86_64` has not, and a word is counted by shifts and masks there, as the portable kernel
//! does).
//!
//! These kernels have been tested for correctness under emulation only; their speed has not been
//! measured.

use super::super::tables::UP_TO;
use super::{WORDS, WORDS_BEFORE};
use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_cmpgt_epi16, _mm_cvtsi128_si32, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16, _mm_set1_epi16, _mm_set1_epi32,
    _mm_setzero_si128, _mm_shuffle_epi32, _mm_slli_si128, _mm_storeu_si128, _mm_sub_epi16,
    _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_xor_si128,
};

/// The sums of the eight lanes of `v` up to each lane: three shifted additions.
#[inline(always)]
fn scan8(v: __m128i) -> __m128i {
    // SAFETY: SSE2 is part of `x86_64`.
    unsafe {
        let v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
        let v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
        _mm_add_epi16(v, _mm_slli_si128::<8>(v))
    }
}

/// Writes into `before` the sums of the counts of `blocks` before each, `before[i]` that of
/// `blocks[..i]`: the quarters' sums first, then four chains over the quarters, eight blocks a
/// step, the sums within the eight by three shifted additions and widened to 32 bits, which the
/// processor runs side by side; the rest of each quarter one block at a time. The slices have the
/// same length, a multiple of 4; a block counts at most 512 bits, so that eight sum below `2^16`.
#[inline]
pub(super) fn prefix(before: &mut [u32], blocks: &[u16]) {
    let n = blocks.len();
    assert!(before.len() == n && n.is_multiple_of(4));
    let q = n / 4;
    let steps = q / 8;
    // The sums of the quarters before each.
    let mut start = [0u32; 4];
    for k in 1..4 {
        let quarter = &blocks[(k - 1) * q..k * q];
        start[k] = start[k - 1] + quarter.iter().map(|&c| u32::from(c)).sum::<u32>();
    }
    let mut ends = start;
    // SAFETY: each step reads the eight counts at `k q + 8 i` and writes the eight sums there, with
    // `8 i + 8 <= 8 steps <= q`, so within the slices of `n = 4 q` elements, by loads and stores
    // that take any alignment; SSE2 is part of `x86_64`.
    unsafe {
        let (src, dst) = (blocks.as_ptr(), before.as_mut_ptr());
        let zero = _mm_setzero_si128();
        let mut carry = start.map(|c| _mm_set1_epi32(c as i32));
        for i in 0..steps {
            for (k, carry) in carry.iter_mut().enumerate() {
                let at = k * q + 8 * i;
                let v = _mm_loadu_si128(src.add(at).cast());
                let inc = scan8(v);
                let exc = _mm_sub_epi16(inc, v);
                let low = _mm_add_epi32(_mm_unpacklo_epi16(exc, zero), *carry);
                let high = _mm_add_epi32(_mm_unpackhi_epi16(exc, zero), *carry);
                _mm_storeu_si128(dst.add(at).cast(), low);
                _mm_storeu_si128(dst.add(at + 4).cast(), high);
                // The sum of the eight, the last lane of the sums up to each, in every lane.
                let all = _mm_shuffle_epi32::<0xFF>(_mm_unpackhi_epi16(inc, zero));
                *carry = _mm_add_epi32(*carry, all);
            }
        }
        for (end, carry) in ends.iter_mut().zip(carry) {
            *end = _mm_cvtsi128_si32(carry) as u32;
        }
    }
    for (k, &end) in ends.iter().enumerate() {
        let mut c = end;
        for at in k * q + 8 * steps..(k + 1) * q {
            before[at] = c;
            c += u32::from(blocks[at]);
        }
    }
}

/// For each mask of eight bits, the positions of its set bits, in increasing order, then zeros.
static COMPACT: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut b, mut n) = (0, 0);
        while b < 8 {
            if m >> b & 1 == 1 {
                t[m][n] = b as u8;
                n += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
};

/// Writes into `leaves` the indices of the entries of `chunk`, at most 256, above `prime`, in
/// increasing order, and returns their number: eight entries a step, compared at once (as signed
/// words, both sides moved by `2^15`, SSE2 having no unsigned comparison), the mask of those above
/// `prime` turned into their positions by [`COMPACT`], and the eight indices stored whole at the
/// next free place, the count moved on by the mask's bits. The rest one at a time.
#[inline]
pub(super) fn gather(chunk: &[u16], prime: u16, leaves: &mut [u16; 256]) -> usize {
    assert!(chunk.len() <= 256);
    let (eights, rest) = chunk.as_chunks::<8>();
    let mut n = 0;
    // SAFETY: each step stores eight indices from `n`, at most the eight entries before it (the
    // indices stored so far, at most 8 a step), so at most `256 - 8`; the reads are of the step's
    // eight entries and of the table's eight bytes, by loads that take any alignment; SSE2 is
    // part of `x86_64`.
    unsafe {
        let zero = _mm_setzero_si128();
        let sign = _mm_set1_epi16(i16::MIN);
        let threshold = _mm_xor_si128(_mm_set1_epi16(prime as i16), sign);
        let mut base = zero;
        let eight = _mm_set1_epi16(8);
        for e in eights {
            let v = _mm_xor_si128(_mm_loadu_si128(e.as_ptr().cast()), sign);
            let above = _mm_cmpgt_epi16(v, threshold);
            // A byte a lane, then a bit a byte.
            let mask = (_mm_movemask_epi8(_mm_packs_epi16(above, zero)) & 0xFF) as usize;
            let positions = _mm_unpacklo_epi8(_mm_loadl_epi64(COMPACT[mask].as_ptr().cast()), zero);
            _mm_storeu_si128(
                leaves.as_mut_ptr().add(n).cast(),
                _mm_add_epi16(base, positions),
            );
            n += mask.count_ones() as usize;
            base = _mm_add_epi16(base, eight);
        }
    }
    for (k, &e) in (8 * eights.len()..).zip(rest) {
        leaves[n] = k as u16;
        n += usize::from(e > prime);
    }
    n
}

/// The bits of the numbers from the segment's start to `low + stop`: those before the block of
/// `stop`, from `before`, plus those of the block's eight words before its word and of its word up
/// to it ([`in_block`]). The word's index is kept to the last word, so that every access is within
/// the slices whatever `stop` is.
///
/// # Safety
///
/// `words` must be a non-empty whole number of blocks of [`WORDS`] words, and `before` must hold
/// one count for each block.
#[inline(always)]
pub(super) unsafe fn rank(words: &[[u8; 8]], before: &[u32], stop: u64) -> u64 {
    debug_assert!(!words.is_empty() && words.len().is_multiple_of(WORDS));
    debug_assert_eq!(before.len(), words.len() / WORDS);
    let w = ((stop / 240) as usize).min(words.len() - 1);
    // SAFETY: `w` is below the words' length, a multiple of `WORDS`, so that its block is below
    // `before`'s length, as the caller guarantees.
    unsafe { u64::from(*before.get_unchecked(w / WORDS)) + in_block(words, w, stop) }
}

/// [`rank`] with no counts before the blocks prepared: those of the blocks before the block of
/// `stop` summed from their counters, for a prime with few leaves in the segment.
///
/// # Safety
///
/// As for [`rank`], with `blocks` for `before`.
#[inline(always)]
pub(super) unsafe fn rank_direct(words: &[[u8; 8]], blocks: &[u16], stop: u64) -> u64 {
    debug_assert!(!words.is_empty() && words.len().is_multiple_of(WORDS));
    debug_assert_eq!(blocks.len(), words.len() / WORDS);
    let w = ((stop / 240) as usize).min(words.len() - 1);
    // SAFETY: the counters read are those before the block of `w`, below `blocks`' length, as
    // the caller guarantees.
    let before = unsafe { blocks.get_unchecked(..w / WORDS) };
    // SAFETY: `w` is below the words' length, a multiple of `WORDS`.
    before.iter().map(|&c| u64::from(c)).sum::<u64>() + unsafe { in_block(words, w, stop) }
}

/// The bits of the words of the block of the word `w` before it, and of `w` up to `stop`: by
/// `popcnt` where the CPU has it, by shifts and masks otherwise.
///
/// # Safety
///
/// `w` must be below the length of `words`, a multiple of [`WORDS`].
#[inline(always)]
unsafe fn in_block(words: &[[u8; 8]], w: usize, stop: u64) -> u64 {
    if std::is_x86_feature_detected!("popcnt") {
        // SAFETY: the CPU has `popcnt`, found just above; `w` as the caller guarantees.
        unsafe { in_block_popcnt(words, w, stop) }
    } else {
        // SAFETY: `w` as the caller guarantees.
        unsafe { in_block_words(words, w, stop) }
    }
}

/// [`in_block`] compiled for `popcnt`: an instruction a word.
///
/// # Safety
///
/// As for [`in_block`], on a CPU with `popcnt`.
#[target_feature(enable = "popcnt")]
unsafe fn in_block_popcnt(words: &[[u8; 8]], w: usize, stop: u64) -> u64 {
    // SAFETY: as the caller guarantees.
    unsafe { in_block_words(words, w, stop) }
}

/// [`in_block`] as the function it is inlined into is compiled: the eight words masked by
/// [`WORDS_BEFORE`] and the word by [`UP_TO`], counted one by one.
///
/// # Safety
///
/// `w` must be below the length of `words`, a multiple of [`WORDS`].
#[inline(always)]
unsafe fn in_block_words(words: &[[u8; 8]], w: usize, stop: u64) -> u64 {
    let first = w / WORDS * WORDS;
    // SAFETY: the block's `WORDS` words from `first` are within the words, and `w` is one of
    // them, as the caller guarantees; the mask rows are `WORDS` long, and `w - first` is below
    // `WORDS`.
    unsafe {
        let block = &*words.as_ptr().add(first).cast::<[[u8; 8]; WORDS]>();
        let masks = WORDS_BEFORE.get_unchecked(w - first);
        let mut bits = 0u32;
        for (word, &m) in block.iter().zip(masks) {
            bits += (u64::from_le_bytes(*word) & m).count_ones();
        }
        let x = u64::from_le_bytes(*words.get_unchecked(w)) & UP_TO[(stop % 240) as usize];
        u64::from(bits) + u64::from(x.count_ones())
    }
}
