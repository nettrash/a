//! SplitMix64.

use super::Rng;

/// The SplitMix64 generator of Steele, Lea and Flood ("Fast splittable pseudorandom number
/// generators", OOPSLA 2014), in Vigna's constants: 64 bits of state, period `2^64`, every 64-bit
/// value once a period.
///
/// Its state is too small for a large simulation; its use is to turn a seed into the state of a
/// larger generator, which [`Xoshiro256::new`](super::Xoshiro256::new) and
/// [`Pcg64::new`](super::Pcg64::new) do with it. Not for cryptography.
///
/// # Examples
///
/// ```
/// use a::math::random::{Rng, SplitMix64};
///
/// let mut rng = SplitMix64::new(1234567);
/// assert_eq!(rng.next_u64(), 6457827717110365317);
/// assert_eq!(rng.next_u64(), 3203168211198807973);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// The generator of a seed; every seed is a good one.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }
}

impl Rng for SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}
