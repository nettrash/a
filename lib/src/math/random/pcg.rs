//! PCG XSL RR 128/64.

use super::{Rng, SplitMix64};

/// The multiplier of the 128-bit linear congruential step (PCG's default).
const MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// O'Neill's PCG XSL RR 128/64 ("PCG: a family of simple fast space-efficient statistically good
/// algorithms for random number generation", 2014): a 128-bit linear congruential generator
/// whose output is its two halves xored and rotated by its top six bits. Period `2^128`, and
/// `2^127` streams, one for each odd increment. It is the generator behind NumPy's `PCG64`.
///
/// The step is linear, so [`advance`](Pcg64::advance) reaches any distance in at most 128
/// multiplications. Not for cryptography.
///
/// # Examples
///
/// ```
/// use a::math::random::{Pcg64, Rng};
///
/// // PCG's own seeding of a state and a stream.
/// let mut rng = Pcg64::from_state(42, 54);
/// let mut ahead = rng.clone();
/// ahead.advance(3);
/// rng.next_u64();
/// rng.next_u64();
/// rng.next_u64();
/// assert_eq!(rng, ahead);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pcg64 {
    state: u128,
    increment: u128,
}

impl Pcg64 {
    /// The generator of a seed: the state and the stream are the next four words of
    /// [`SplitMix64`] from that seed, given to [`from_state`](Pcg64::from_state).
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut wide = || (sm.next_u64() as u128) << 64 | sm.next_u64() as u128;
        let state = wide();
        let stream = wide();
        Self::from_state(state, stream)
    }

    /// The generator of a state and a stream, by PCG's own seeding (`pcg64_srandom_r`): the
    /// increment is `2·stream + 1` (the top bit of `stream` does not count), and the state is
    /// stepped once before and once after `state` is added. Different streams of one state do
    /// not overlap.
    pub const fn from_state(state: u128, stream: u128) -> Self {
        let increment = stream << 1 | 1;
        let mut rng = Self {
            state: 0,
            increment,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(state);
        rng.step();
        rng
    }

    /// The raw state and increment, as NumPy's `PCG64().state` gives them (`state` and `inc`).
    pub const fn raw(&self) -> (u128, u128) {
        (self.state, self.increment)
    }

    /// The generator of a raw state and increment, as [`raw`](Pcg64::raw) gives them; the
    /// increment's low bit is set if it is not.
    pub const fn from_raw(state: u128, increment: u128) -> Self {
        Self {
            state,
            increment: increment | 1,
        }
    }

    /// Moves `delta` steps ahead in at most 128 multiplications (Brown, "Random number generation
    /// with arbitrary strides", 1994). The period is `2^128`, so `delta.wrapping_neg()` moves
    /// back.
    pub const fn advance(&mut self, mut delta: u128) {
        let (mut multiplier, mut increment) = (MULTIPLIER, self.increment);
        let (mut total_multiplier, mut total_increment) = (1u128, 0u128);
        while delta > 0 {
            if delta & 1 == 1 {
                total_multiplier = total_multiplier.wrapping_mul(multiplier);
                total_increment = total_increment
                    .wrapping_mul(multiplier)
                    .wrapping_add(increment);
            }
            increment = multiplier.wrapping_add(1).wrapping_mul(increment);
            multiplier = multiplier.wrapping_mul(multiplier);
            delta >>= 1;
        }
        self.state = total_multiplier
            .wrapping_mul(self.state)
            .wrapping_add(total_increment);
    }

    #[inline]
    const fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
    }
}

impl Rng for Pcg64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }
}
