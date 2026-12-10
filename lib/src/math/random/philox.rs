//! Philox4x32-10.

use super::Rng;

/// The multipliers of the two products of a round.
const M0: u32 = 0xd251_1f53;
const M1: u32 = 0xcd9e_8d57;
/// The Weyl constants the key grows by between rounds.
const W0: u32 = 0x9e37_79b9;
const W1: u32 = 0xbb67_ae85;
/// The rounds: the 10 the authors recommend, three more than the fewest that pass BigCrush.
const ROUNDS: usize = 10;

/// Philox4x32-10 of Salmon, Moraes, Dror and Shaw ("Parallel random numbers: as easy as 1, 2,
/// 3", SC 2011): a counter-based generator. A block of four 32-bit words is a keyed bijection of
/// a 128-bit counter, with no state carried from one block to the next, so block `n` of any
/// stream is found directly ([`block`](Philox4x32::block), [`seek`](Philox4x32::seek)), and
/// parallel workers need only agree on who takes which counters.
///
/// A generator takes its key from the seed and counts from 0 upwards: `2^128` blocks. With
/// [`with_stream`](Philox4x32::with_stream) the high half of the counter names one of `2^64`
/// streams of `2^64` blocks each. Not for cryptography.
///
/// # Examples
///
/// ```
/// use a::math::random::{Philox4x32, Rng};
///
/// // Two workers of one seed, on streams that cannot meet.
/// let mut first = Philox4x32::with_stream(7, 0);
/// let mut second = Philox4x32::with_stream(7, 1);
/// assert_ne!(first.next_u64(), second.next_u64());
/// // The block at a counter, with no generator at all.
/// assert_eq!(Philox4x32::block([0, 0], 0), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Philox4x32 {
    key: [u32; 2],
    /// The counter of the next block.
    counter: u128,
    /// The words of the last block.
    buffer: [u32; 4],
    /// The next word of `buffer`; 4 when it is used up.
    index: usize,
}

impl Philox4x32 {
    /// The generator of a seed: the key is the seed's low and high halves, and the counter
    /// starts at 0.
    pub const fn new(seed: u64) -> Self {
        Self::from_key([seed as u32, (seed >> 32) as u32])
    }

    /// The generator of a seed on one of `2^64` streams: the counter starts at `stream · 2^64`,
    /// and a stream meets the next after `2^64` blocks (`2^65` words of 64 bits).
    pub const fn with_stream(seed: u64, stream: u64) -> Self {
        let mut rng = Self::new(seed);
        rng.counter = (stream as u128) << 64;
        rng
    }

    /// The generator of a key, the counter at 0.
    pub const fn from_key(key: [u32; 2]) -> Self {
        Self {
            key,
            counter: 0,
            buffer: [0; 4],
            index: 4,
        }
    }

    /// Moves to the start of the block at `counter`: the next word is that block's first.
    pub const fn seek(&mut self, counter: u128) {
        self.counter = counter;
        self.index = 4;
    }

    /// The counter of the next block to be made.
    pub const fn counter(&self) -> u128 {
        self.counter
    }

    /// The block of a key at a counter: the Philox4x32-10 bijection itself. The counter's four
    /// 32-bit words are taken low word first, and so are the words of the result, as in the
    /// authors' Random123 library.
    pub const fn block(key: [u32; 2], counter: u128) -> [u32; 4] {
        let mut c = [
            counter as u32,
            (counter >> 32) as u32,
            (counter >> 64) as u32,
            (counter >> 96) as u32,
        ];
        let mut k = key;
        let mut round = 0;
        while round < ROUNDS {
            if round > 0 {
                k[0] = k[0].wrapping_add(W0);
                k[1] = k[1].wrapping_add(W1);
            }
            let p0 = M0 as u64 * c[0] as u64;
            let p1 = M1 as u64 * c[2] as u64;
            c = [
                (p1 >> 32) as u32 ^ c[1] ^ k[0],
                p1 as u32,
                (p0 >> 32) as u32 ^ c[3] ^ k[1],
                p0 as u32,
            ];
            round += 1;
        }
        c
    }

    #[inline]
    fn refill(&mut self) {
        self.buffer = Self::block(self.key, self.counter);
        self.counter = self.counter.wrapping_add(1);
        self.index = 0;
    }
}

impl Rng for Philox4x32 {
    /// Two words of the stream, the first one the low half.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let low = self.next_u32() as u64;
        let high = self.next_u32() as u64;
        high << 32 | low
    }

    /// The next word of the stream.
    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.index == 4 {
            self.refill();
        }
        let word = self.buffer[self.index];
        self.index += 1;
        word
    }
}
