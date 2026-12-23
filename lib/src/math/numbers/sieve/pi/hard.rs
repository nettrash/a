//! The hard special leaves of Deléglise and Rivat's method: `φ(x / n, b - 1)` for the leaves
//! `n = p_b m` whose `x / n` is at least `y`, those of a prime `q = m` only when `x / n` is at least
//! `p_b^2` too (the others are easy, their `φ` from `π`, as Gourdon sorts them), so that `p_b` is at
//! most `x^(1/4)`: from a segmented sieve of the numbers from 0 to `z` crossed out by the primes in
//! order, `p_b` after the leaves of `b` are read.
//!
//! As in primecount, the sieve holds a bit for each number prime to 30 (`30 j + {1, 7, ..., 29}`
//! in byte `j`), and the numbers left up to a point are counted from counters of the bits left in
//! blocks of the segment, which follow the crossing out, instead of Oliveira e Silva's binary
//! indexed tree. primecount counts from the last leaf's point on, by its counters then by words;
//! here the count of a leaf is formed afresh, with no branches: the bits before its block of 64
//! bytes, from the blocks' counters summed once for each prime ([`Sieve::prepare`]), and those of
//! the words of the block up to it, masked ([`kernels::rank`]), so that the leaves of a prime are
//! independent of one another and overlap in the processor, where a count carried from leaf to leaf
//! mispredicts the ends of its loops. Measured at `x = 10^16`, this took the hard leaves from 2.6
//! to 1.0 s.

// The kernels under the name `kernels`: NEON on the 64-bit little-endian aarch64 targets that the
// numbers' assembly runs on, where NEON is enabled, as it is by default; SSE2 and `popcnt` on
// x86_64; portable Rust elsewhere, under Miri, which runs no SIMD of this kind, and under
// `--cfg a_baseline`.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_feature = "neon",
    any(
        target_vendor = "apple",
        target_os = "linux",
        target_os = "android",
        target_os = "windows",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "fuchsia"
    ),
    not(miri)
))]
#[path = "hard/aarch64.rs"]
mod kernels;
#[cfg(all(target_arch = "x86_64", not(miri), not(a_baseline)))]
#[path = "hard/x86_64.rs"]
mod kernels;
#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_feature = "neon",
        any(
            target_vendor = "apple",
            target_os = "linux",
            target_os = "android",
            target_os = "windows",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "fuchsia"
        ),
        not(miri)
    ),
    all(target_arch = "x86_64", not(miri), not(a_baseline))
)))]
#[path = "hard/portable.rs"]
mod kernels;
// The portable kernels beside the target's, for the tests of the crate.
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_feature = "neon",
        any(
            target_vendor = "apple",
            target_os = "linux",
            target_os = "android",
            target_os = "windows",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "fuchsia"
        ),
        not(miri)
    ),
    all(target_arch = "x86_64", not(miri), not(a_baseline))
))]
#[path = "hard/portable.rs"]
mod portable;
#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_feature = "neon",
        any(
            target_vendor = "apple",
            target_os = "linux",
            target_os = "android",
            target_os = "windows",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "fuchsia"
        ),
        not(miri)
    ),
    all(target_arch = "x86_64", not(miri), not(a_baseline))
)))]
use kernels as portable;

/// The kernels of the hard leaves behind safe signatures, for the tests of the crate: those the
/// target runs, and with `PORTABLE` the portable ones.
#[doc(hidden)]
pub mod testing {
    use super::{WORDS, kernels, portable};

    /// The words of a block.
    pub const BLOCK_WORDS: usize = WORDS;

    /// The sums of `blocks` before each, into `before`: the slices of one length, a multiple of 4.
    pub fn prefix<const PORTABLE: bool>(before: &mut [u32], blocks: &[u16]) {
        assert!(before.len() == blocks.len() && blocks.len().is_multiple_of(4));
        if PORTABLE {
            portable::prefix(before, blocks)
        } else {
            kernels::prefix(before, blocks)
        }
    }

    /// The indices of the entries of `chunk`, at most 256, above `prime`.
    pub fn gather<const PORTABLE: bool>(chunk: &[u16], prime: u16) -> Vec<u16> {
        assert!(chunk.len() <= 256);
        let mut leaves = [0u16; 256];
        let n = if PORTABLE {
            portable::gather(chunk, prime, &mut leaves)
        } else {
            kernels::gather(chunk, prime, &mut leaves)
        };
        leaves[..n].to_vec()
    }

    /// The bits of `words`, whole blocks, up to `stop`, below 240 times their number: with the
    /// counts `before` the blocks, and from the counters `blocks`.
    pub fn rank<const PORTABLE: bool>(
        words: &[[u8; 8]],
        before: &[u32],
        blocks: &[u16],
        stop: u64,
    ) -> (u64, u64) {
        assert!(!words.is_empty() && words.len().is_multiple_of(WORDS));
        assert!(before.len() == words.len() / WORDS && blocks.len() == before.len());
        assert!(stop < 240 * words.len() as u64);
        // SAFETY: the lengths are those asserted above.
        unsafe {
            if PORTABLE {
                (
                    portable::rank(words, before, stop),
                    portable::rank_direct(words, blocks, stop),
                )
            } else {
                (
                    kernels::rank(words, before, stop),
                    kernels::rank_direct(words, blocks, stop),
                )
            }
        }
    }
}

use super::super::segments::isqrt;
use super::tables::{FactorTable, PiTable, UP_TO};

/// The numbers of the bits of a byte from its multiple of 30.
const OFFSETS: [u64; 8] = [1, 7, 11, 13, 17, 19, 23, 29];

/// The multipliers prime to 30 by position on the wheel, and the steps from each to the next.
static M30: [u64; 8] = [1, 7, 11, 13, 17, 19, 23, 29];
static D30: [u64; 8] = [6, 4, 2, 4, 2, 4, 6, 2];

/// The residues modulo 30 of the classes of primes, the class of each residue.
static R30: [u64; 8] = [1, 7, 11, 13, 17, 19, 23, 29];
static CLASS: [u8; 30] = {
    let mut t = [0u8; 30];
    let mut c = 0;
    while c < 8 {
        t[R30[c] as usize] = c as u8;
        c += 1;
    }
    t
};

/// The bit of each residue modulo 30 prime to 30.
static BIT_OF: [u8; 30] = {
    let mut t = [8u8; 30];
    let mut k = 0;
    while k < 8 {
        t[OFFSETS[k] as usize] = k as u8;
        k += 1;
    }
    t
};

/// For a prime of class `c` and a multiplier at position `w`: the bit of the multiple in its byte,
/// and the bytes to the next multiple beyond `D30[w] (p / 30)`.
static STEP: [[(u8, u64); 8]; 8] = {
    let mut t = [[(0u8, 0u64); 8]; 8];
    let mut c = 0;
    while c < 8 {
        let mut w = 0;
        while w < 8 {
            let here = (R30[c] * M30[w]) % 30;
            let next = (R30[c] * M30[(w + 1) % 8]) % 30;
            let sum = here + R30[c] * D30[w];
            assert!((sum - next).is_multiple_of(30));
            t[c][w] = (BIT_OF[here as usize], (sum - next) / 30);
            w += 1;
        }
        c += 1;
    }
    t
};

/// The first multiplier prime to 30 from each residue modulo 30: the step to it and its position.
static INIT: [(u8, u8); 30] = {
    let mut t = [(0u8, 0u8); 30];
    let mut r = 0;
    while r < 30 {
        let mut f = 0;
        loop {
            let m = ((r + f) % 30) as u64;
            let mut w = 0;
            while w < 8 && M30[w] != m {
                w += 1;
            }
            if w < 8 {
                t[r] = (f as u8, w as u8);
                break;
            }
            f += 1;
        }
        r += 1;
    }
    t
};

/// The bytes of the sieve of `n` numbers with the multiples of the primes from 7 to 19 crossed
/// out, from the multiple of 30 `30 q`, by the products 7 11 13 and 17 19, after which they
/// repeat.
const fn pattern<const N: usize>(primes: [u64; 3]) -> [u8; N] {
    let mut t = [0u8; N];
    let mut j = 0;
    while j < N {
        let mut k = 0;
        while k < 8 {
            let n = 30 * j as u64 + OFFSETS[k];
            if !n.is_multiple_of(primes[0])
                && !n.is_multiple_of(primes[1])
                && !n.is_multiple_of(primes[2])
            {
                t[j] |= 1 << k;
            }
            k += 1;
        }
        j += 1;
    }
    t
}
static PATTERN_A: [u8; 1001] = pattern([7, 11, 13]);
static PATTERN_B: [u8; 323] = pattern([17, 19, 17]);

/// The state of a prime in the sieve: the byte of its next multiple from the segment's start, and
/// the multiple's wheel index, `8 c + w`.
#[derive(Clone, Copy)]
struct State {
    multiple: u32,
    index: u8,
}

/// `log2` of the bytes of a block, and its words.
pub(super) const BLOCK: u32 = 6;
pub(super) const WORDS: usize = 1 << (BLOCK - 3);

/// The primes below this are crossed out with no counts, and the counts formed again from the
/// bits: they cross out so many bits of each block that taking each off its counter, one after the
/// other, costs more. A speed threshold only: under Miri it is lower, so that the inputs of a size
/// Miri can run reach the crossing with the counters too.
const SMALL: u64 = if cfg!(miri) { 30 } else { 400 };

/// The sieve of the hard leaves.
struct Sieve {
    /// The bytes of the segment, whole groups of four blocks, zero past its end.
    bytes: Vec<u8>,
    /// The multiple of 240 the segment starts from.
    low: u64,
    /// The state of each prime by its index `b`.
    states: Vec<State>,
    /// The bits left in each block, and in the whole segment.
    blocks: Vec<u16>,
    total: u64,
    /// Whether the counters of the blocks are out of date.
    stale: bool,
    /// The bits before each block, for the leaves of one prime.
    before: Vec<u32>,
}

/// How a prime is crossed out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    /// No counts: the counters are formed again after.
    Nothing,
    /// The total only: the counters are out of date after.
    Total,
    /// The counters and the total.
    Counters,
}

impl Sieve {
    fn new(primes: usize) -> Self {
        Sieve {
            bytes: Vec::new(),
            low: 0,
            states: Vec::with_capacity(primes),
            blocks: Vec::new(),
            total: 0,
            stale: true,
            before: Vec::new(),
        }
    }

    /// Starts the segment of the numbers from `low`, a multiple of 240, to `high` (exclusive), with
    /// the multiples of the primes up to 19 crossed out, and counts its bits.
    #[inline(never)]
    fn reset(&mut self, low: u64, high: u64) {
        self.low = low;
        let n = high - low;
        // Whole groups of four blocks, for `prepare`.
        let len = (n.div_ceil(30 << (BLOCK + 2)) << (BLOCK + 2)) as usize;
        self.bytes.resize(len, 0);
        let used = (n.div_ceil(240) * 8) as usize;
        let q = low / 30;
        let (mut a, mut b) = ((q % 1001) as usize, (q % 323) as usize);
        // In runs to the end of a pattern, byte by byte with no index wrapping, which the compiler
        // takes 16 bytes at a time.
        let mut at = 0;
        while at < used {
            let n = (used - at).min(1001 - a).min(323 - b);
            let run = self.bytes[at..at + n].iter_mut();
            for (byte, (&pa, &pb)) in run.zip(PATTERN_A[a..a + n].iter().zip(&PATTERN_B[b..b + n]))
            {
                *byte = pa & pb;
            }
            at += n;
            a = if a + n == 1001 { 0 } else { a + n };
            b = if b + n == 323 { 0 } else { b + n };
        }
        self.bytes[used..].fill(0);
        // The numbers from `high` on are not of the segment.
        let last = (n - 1) % 240;
        let w = used - 8;
        let word = u64::from_le_bytes(self.bytes[w..used].try_into().expect("a word"))
            & UP_TO[last as usize];
        self.bytes[w..used].copy_from_slice(&word.to_le_bytes());
        self.recount();
    }

    /// Forms the counters of the blocks and the total from the bits.
    #[inline(never)]
    fn recount(&mut self) {
        let blocks = self.bytes.len() >> BLOCK;
        self.blocks.resize(blocks, 0);
        let mut total = 0u64;
        for (c, block) in self
            .blocks
            .iter_mut()
            .zip(self.bytes.as_chunks::<{ 1 << BLOCK }>().0)
        {
            let n = count_bytes(block);
            *c = n as u16;
            total += n;
        }
        self.total = total;
        self.stale = false;
    }

    /// Forms the counters of the blocks again if they are out of date.
    #[inline(always)]
    fn fresh(&mut self) {
        if self.stale {
            self.recount();
        }
    }

    /// Prepares the counts of the leaves of a prime: the bits before each block, from the blocks'
    /// counters ([`kernels::prefix`]).
    #[inline(never)]
    fn prepare(&mut self) {
        if self.stale {
            self.recount();
        }
        self.before.resize(self.blocks.len(), 0);
        kernels::prefix(&mut self.before, &self.blocks);
    }

    /// Crosses out the multiples of the prime `p`, of index `b`, in the segment, keeping the counts
    /// as `keep` says.
    fn cross(&mut self, p: u64, b: usize, keep: Keep) {
        if b >= self.states.len() {
            self.add(p, b);
        }
        let st = self.states[b];
        let sp = (p / 30) as usize;
        let c = (st.index / 8) as usize;
        let w = (st.index % 8) as usize;
        let m = st.multiple as usize;
        let (m, w) = match keep {
            Keep::Nothing => {
                let r = plain_class(&mut self.bytes, sp, c, w, m);
                self.recount();
                r
            }
            Keep::Total => {
                let (m, w, cleared) = count_class::<false>(&mut self.bytes, &mut [], sp, c, w, m);
                self.total -= cleared;
                self.stale = true;
                (m, w)
            }
            Keep::Counters => {
                if self.stale {
                    self.recount();
                }
                let (m, w, cleared) =
                    count_class::<true>(&mut self.bytes, &mut self.blocks, sp, c, w, m);
                self.total -= cleared;
                (m, w)
            }
        };
        self.states[b] = State {
            multiple: m as u32,
            index: (8 * c + w) as u8,
        };
    }

    /// Adds the state of the prime `p`, of index `b`, from its first multiple from the segment's
    /// start; the states of the primes before it are there.
    fn add(&mut self, p: u64, b: usize) {
        // The primes up to 19 are pre-sieved, and have no states.
        self.states.resize(
            b,
            State {
                multiple: 0,
                index: 0,
            },
        );
        let q = self.low / p + 1;
        let (f, w) = INIT[(q % 30) as usize];
        let multiple = p * (q + u64::from(f));
        self.states.push(State {
            multiple: ((multiple - self.low) / 30) as u32,
            index: 8 * CLASS[(p % 30) as usize] + w,
        });
    }
}

/// The set bits of `bytes`, a multiple of 8.
#[inline(always)]
fn count_bytes(bytes: &[u8]) -> u64 {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| u64::from(u64::from_ne_bytes(*w).count_ones()))
        .sum()
}

/// For each word of a block, the masks that keep the words before it.
pub(super) static WORDS_BEFORE: [[u64; WORDS]; WORDS] = {
    let mut t = [[0u64; WORDS]; WORDS];
    let mut j = 0;
    while j < WORDS {
        let mut i = 0;
        while i < j {
            t[j][i] = u64::MAX;
            i += 1;
        }
        j += 1;
    }
    t
};

/// Dispatches [`plain`] by the class `c`.
#[inline(always)]
fn plain_class(s: &mut [u8], sp: usize, c: usize, w: usize, m: usize) -> (usize, usize) {
    match c {
        0 => plain::<0>(s, sp, w, m),
        1 => plain::<1>(s, sp, w, m),
        2 => plain::<2>(s, sp, w, m),
        3 => plain::<3>(s, sp, w, m),
        4 => plain::<4>(s, sp, w, m),
        5 => plain::<5>(s, sp, w, m),
        6 => plain::<6>(s, sp, w, m),
        _ => plain::<7>(s, sp, w, m),
    }
}

/// Crosses out, with no counts, the multiples of a prime of class `C`, `sp` its `p / 30`, from the
/// one at byte `m` and position `w`: to the end of the wheel's turn one at a time, then the eight
/// multiples of each turn at once; returns the byte of the next multiple from the end of `s` and
/// its position.
#[inline(never)]
fn plain<const C: usize>(s: &mut [u8], sp: usize, mut w: usize, mut m: usize) -> (usize, usize) {
    let len = s.len();
    let d: [usize; 8] = core::array::from_fn(|k| sp * D30[k] as usize + STEP[C][k].1 as usize);
    let mask: [u8; 8] = core::array::from_fn(|k| !(1u8 << STEP[C][k].0));
    while w < 8 {
        if m >= len {
            return (m - len, w);
        }
        s[m] &= mask[w];
        m += d[w];
        w += 1;
    }
    // The offsets of the eight multiples of a turn from its first, and the turn's bytes.
    let mut o = [0usize; 8];
    for k in 1..8 {
        o[k] = o[k - 1] + d[k - 1];
    }
    let turn = o[7] + d[7];
    let end = len.saturating_sub(o[7]);
    while m < end {
        // SAFETY: `m < len - o[7]`, and the offsets are at most `o[7]`.
        unsafe {
            *s.get_unchecked_mut(m) &= mask[0];
            *s.get_unchecked_mut(m + o[1]) &= mask[1];
            *s.get_unchecked_mut(m + o[2]) &= mask[2];
            *s.get_unchecked_mut(m + o[3]) &= mask[3];
            *s.get_unchecked_mut(m + o[4]) &= mask[4];
            *s.get_unchecked_mut(m + o[5]) &= mask[5];
            *s.get_unchecked_mut(m + o[6]) &= mask[6];
            *s.get_unchecked_mut(m + o[7]) &= mask[7];
        }
        m += turn;
    }
    for k in 0..8 {
        if m >= len {
            return (m - len, k);
        }
        s[m] &= mask[k];
        m += d[k];
    }
    // A turn is longer than its last offset: `m` is past the end.
    (m - len, 0)
}

/// Dispatches [`count`] by the class `c`.
#[inline(always)]
fn count_class<const COUNT: bool>(
    s: &mut [u8],
    blocks: &mut [u16],
    sp: usize,
    c: usize,
    w: usize,
    m: usize,
) -> (usize, usize, u64) {
    match c {
        0 => count::<0, COUNT>(s, blocks, sp, w, m),
        1 => count::<1, COUNT>(s, blocks, sp, w, m),
        2 => count::<2, COUNT>(s, blocks, sp, w, m),
        3 => count::<3, COUNT>(s, blocks, sp, w, m),
        4 => count::<4, COUNT>(s, blocks, sp, w, m),
        5 => count::<5, COUNT>(s, blocks, sp, w, m),
        6 => count::<6, COUNT>(s, blocks, sp, w, m),
        _ => count::<7, COUNT>(s, blocks, sp, w, m),
    }
}

/// Crosses out the multiples of a prime of class `C`, `sp` its `p / 30`, from the one at byte `m`
/// and position `w`, counting the bits cleared; with `COUNT`, takes each off the counter of its
/// block. To the end of the wheel's turn one at a time, then the eight multiples of each turn at
/// once, with one check of the end a turn, then one at a time to the end. Returns the byte of the
/// next multiple from the end of `s`, its position, and the bits cleared.
#[inline(never)]
fn count<const C: usize, const COUNT: bool>(
    s: &mut [u8],
    blocks: &mut [u16],
    sp: usize,
    mut w: usize,
    mut m: usize,
) -> (usize, usize, u64) {
    let len = s.len();
    // A block for each `1 << BLOCK` bytes: the block of a byte of `s` is one of `blocks`.
    assert!(!COUNT || blocks.len() << BLOCK == len);
    let mut cleared = 0u64;
    let d: [usize; 8] = core::array::from_fn(|k| sp * D30[k] as usize + STEP[C][k].1 as usize);
    macro_rules! hit {
        ($at:expr, $k:expr) => {{
            let at: usize = $at;
            debug_assert!(at < len);
            // SAFETY: `at < len`, by the checks before each use, and the blocks cover `s`, as
            // asserted above.
            unsafe {
                let byte = *s.get_unchecked(at);
                let bit = (byte >> STEP[C][$k].0) & 1;
                *s.get_unchecked_mut(at) = byte & !(1 << STEP[C][$k].0);
                if COUNT {
                    *blocks.get_unchecked_mut(at >> BLOCK) -= u16::from(bit);
                }
                cleared += u64::from(bit);
            }
        }};
    }
    while w < 8 {
        if m >= len {
            return (m - len, w, cleared);
        }
        hit!(m, w);
        m += d[w];
        w += 1;
    }
    // The offsets of the eight multiples of a turn from its first, and the turn's bytes.
    let mut o = [0usize; 8];
    for k in 1..8 {
        o[k] = o[k - 1] + d[k - 1];
    }
    let turn = o[7] + d[7];
    let end = len.saturating_sub(o[7]);
    while m < end {
        // `m + o[k] <= m + o[7] < len`.
        hit!(m, 0);
        hit!(m + o[1], 1);
        hit!(m + o[2], 2);
        hit!(m + o[3], 3);
        hit!(m + o[4], 4);
        hit!(m + o[5], 5);
        hit!(m + o[6], 6);
        hit!(m + o[7], 7);
        m += turn;
    }
    for k in 0..8 {
        if m >= len {
            return (m - len, k, cleared);
        }
        hit!(m, k);
        m += d[k];
    }
    // A turn is longer than its last offset: `m` is past the end.
    (m - len, 0, cleared)
}

/// The leaves `p m` of the segment from `low`, for the `m` from `min_m` (exclusive) to `max_m`,
/// square-free with their prime factors above `p`: `Σ -μ(m) φ(x / (p m), b - 1)`, `phi_b` the
/// numbers left before the segment.
///
/// The entries of the leaves are gathered first ([`kernels::gather`]), with no branch on whether
/// each is one; the leaves after, in any order, as each is counted afresh. The counts before the
/// blocks are prepared only once a leaf is found: a prime's range of `m` holds less than one number
/// in most segments near the end of the sieve, and at `10^18` 10 of the 17 million preparations
/// found no leaf; for a few leaves in one chunk, the blocks' counters are summed for each instead.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn m_leaves(
    sieve: &mut Sieve,
    factor: &FactorTable,
    xp: u64,
    prime: u64,
    min_m: u64,
    max_m: u64,
    low: u64,
    phi_b: u64,
) -> u64 {
    let first = FactorTable::index(min_m) + 1;
    let entries = factor.entries(first, FactorTable::index(max_m));
    // The primes of these leaves are at most `sqrt(y)`, below `2^16`.
    let prime16 = u16::try_from(prime).expect("a prime below 2^16");
    let mut leaves = [0u16; 256];
    let mut chunks = entries.chunks(256).enumerate();
    // The first chunk with leaves.
    let (c0, n0) = loop {
        let Some((c, chunk)) = chunks.next() else {
            return 0;
        };
        let n = kernels::gather(chunk, prime16, &mut leaves);
        if n > 0 {
            break (c, n);
        }
    };
    let direct = entries.len() <= 256 && n0 <= FEW;
    if direct {
        sieve.fresh();
    } else {
        sieve.prepare();
    }
    let sieve = &*sieve;
    let base = |c: usize| first + 256 * c as u64;
    let start = &entries[256 * c0..(256 * c0 + 256).min(entries.len())];
    if direct {
        return chunk_leaves::<true>(sieve, start, &leaves[..n0], base(c0), xp, low, phi_b);
    }
    let mut s = chunk_leaves::<false>(sieve, start, &leaves[..n0], base(c0), xp, low, phi_b);
    for (c, chunk) in chunks {
        let n = kernels::gather(chunk, prime16, &mut leaves);
        s = s.wrapping_add(chunk_leaves::<false>(
            sieve,
            chunk,
            &leaves[..n],
            base(c),
            xp,
            low,
            phi_b,
        ));
    }
    s
}

/// A prime's leaves in a segment at most which [`m_leaves`] and [`q_leaves`] count each from the
/// blocks' counters ([`kernels::rank_direct`]) rather than prepare the counts before the blocks.
const FEW: usize = 8;

/// The leaves of the entries `chunk[k]`, `k` of `leaves`, the first of index `base`, for
/// [`m_leaves`]: with the counts before the blocks prepared, or, with `DIRECT`, from the blocks'
/// counters.
#[inline(always)]
fn chunk_leaves<const DIRECT: bool>(
    sieve: &Sieve,
    chunk: &[u16],
    leaves: &[u16],
    base: u64,
    xp: u64,
    low: u64,
    phi_b: u64,
) -> u64 {
    let words = sieve.bytes.as_chunks::<8>().0;
    // What [`kernels::rank`] and [`kernels::rank_direct`] take, by the segment's whole groups of
    // four blocks.
    assert!(!words.is_empty() && words.len().is_multiple_of(WORDS));
    assert_eq!(
        if DIRECT {
            sieve.blocks.len()
        } else {
            sieve.before.len()
        },
        words.len() / WORDS
    );
    let mut s = 0u64;
    for &k in leaves {
        let e = chunk[k as usize];
        let m = FactorTable::number(base + u64::from(k));
        let stop = xp / m - low;
        // SAFETY: the lengths are those asserted above.
        let phi_xpm = phi_b
            + unsafe {
                if DIRECT {
                    kernels::rank_direct(words, &sieve.blocks, stop)
                } else {
                    kernels::rank(words, &sieve.before, stop)
                }
            };
        // `-μ(m) φ`: `μ(m) = -1` for an odd number of prime factors, so the leaf adds its `φ`
        // then, and subtracts it otherwise, by a mask rather than a branch.
        let minus = u64::from(e & 1) ^ 1;
        s = s.wrapping_add((phi_xpm ^ minus.wrapping_neg()).wrapping_add(minus));
    }
    s
}

/// The leaves `p q` of the segment from `low`, for the primes `q` of `qs`: `Σ φ(x / (p q), b - 1)`;
/// for a few, from the blocks' counters, as [`m_leaves`].
#[inline(never)]
fn q_leaves(sieve: &mut Sieve, qs: &[u32], xp: u64, low: u64, phi_b: u64) -> u64 {
    let direct = qs.len() <= FEW;
    if direct {
        sieve.fresh();
    } else {
        sieve.prepare();
    }
    let sieve = &*sieve;
    let words = sieve.bytes.as_chunks::<8>().0;
    // What [`kernels::rank`] and [`kernels::rank_direct`] take, by the segment's whole groups of
    // four blocks.
    assert!(!words.is_empty() && words.len().is_multiple_of(WORDS));
    assert_eq!(
        if direct {
            sieve.blocks.len()
        } else {
            sieve.before.len()
        },
        words.len() / WORDS
    );
    let mut s = 0u64;
    for &q in qs {
        let stop = xp / u64::from(q) - low;
        // SAFETY: the lengths are those asserted above.
        let count = unsafe {
            if direct {
                kernels::rank_direct(words, &sieve.blocks, stop)
            } else {
                kernels::rank(words, &sieve.before, stop)
            }
        };
        s = s.wrapping_add(phi_b + count);
    }
    s
}

/// The hard special leaves, `S2_hard(x, y)`.
#[inline(never)]
pub(super) fn s2_hard(
    x: u64,
    y: u64,
    z: u64,
    c: u64,
    p: &[u32],
    pi: &PiTable<'_>,
    factor: &FactorTable,
) -> u64 {
    debug_assert_eq!(c, 8);
    let c = c as usize;
    let pi_sqrty = pi.pi(isqrt(y)) as usize;
    // A leaf `p_b m`, `m > p_b`, at least `p_b^2` has `p_b^4 < x`.
    let mut max_b = pi.pi(isqrt(z).min(y).min(isqrt(isqrt(x)))) as usize;
    if max_b <= c {
        return 0;
    }
    // Segments of half the first-level data cache, in numbers: measured, 2 % less time than the
    // whole of it at `10^17`.
    let size = (64u64 << 10) * 30;
    let mut sieve = Sieve::new(max_b + 1);
    let mut phi = vec![0u64; max_b + 1];
    let mut s = 0u64;
    let mut low = 0u64;
    while low < z && max_b > c {
        let high = (low + size).min(z);
        let low1 = low.max(1);
        // The primes that may still have leaves, from here on, are crossed out in every segment, so
        // that `phi[b]` counts the numbers left before the segment; those with leaves in it are
        // from `min_b` to `top`.
        max_b = max_b.min(pi.pi(isqrt(x / low1).min(isqrt(z)).min(y)) as usize);
        if max_b <= c {
            break;
        }
        let top = if high <= y {
            pi_sqrty.min(max_b)
        } else {
            max_b
        };
        let min_b = (c.max(pi.pi((z / high).min(u64::from(p[top]))) as usize) + 1).min(top + 1);
        sieve.reset(low, high);
        // How the prime of index `b` is crossed out: the small ones with no counts, the others
        // with the counters while primes after them have leaves here.
        let keep = |b: usize| {
            if u64::from(p[b]) < SMALL {
                Keep::Nothing
            } else if b + 1 >= min_b && b < top {
                Keep::Counters
            } else {
                Keep::Total
            }
        };
        let mut b = c + 1;
        while b < min_b {
            phi[b] += sieve.total;
            sieve.cross(u64::from(p[b]), b, keep(b));
            b += 1;
        }
        'segment: {
            // The leaves `p_b m`, `m` square-free with its prime factors above `p_b`.
            while b <= pi_sqrty.min(top) {
                let prime = u64::from(p[b]);
                let xp = x / prime;
                let min_m = (xp / high).min(y).max(y / prime);
                let max_m = (xp / low1).min(y);
                if prime >= max_m {
                    // No leaves for this prime and the ones after, here and from here on.
                    max_b = b - 1;
                    break 'segment;
                }
                s = s.wrapping_add(m_leaves(
                    &mut sieve, factor, xp, prime, min_m, max_m, low, phi[b],
                ));
                phi[b] += sieve.total;
                sieve.cross(prime, b, keep(b));
                b += 1;
            }
            // The leaves `p_b q`, `q > p_b` prime.
            while b <= top {
                let prime = u64::from(p[b]);
                let xp = x / prime;
                let xp_low = (xp / low1).min(y);
                let xp_high = (xp / high).min(y);
                // The leaves at least `y` and `p_b^2`: `q <= x / (p_b y)`, `q <= x / p_b^3`.
                let l = pi.pi(xp_low.min(z / prime).min(xp / (prime * prime))) as usize;
                let min_hard = xp_high.max(prime);
                if prime >= u64::from(p[l]) {
                    max_b = b - 1;
                    break 'segment;
                }
                // The primes `q` from `min_hard` (exclusive) to `p_l`.
                let first = pi.pi(min_hard) as usize + 1;
                if first <= l {
                    s = s.wrapping_add(q_leaves(&mut sieve, &p[first..=l], xp, low, phi[b]));
                }
                phi[b] += sieve.total;
                sieve.cross(prime, b, keep(b));
                b += 1;
            }
            // The primes with no leaves here.
            while b <= max_b {
                phi[b] += sieve.total;
                sieve.cross(u64::from(p[b]), b, keep(b));
                b += 1;
            }
        }
        low = high;
    }
    s
}
