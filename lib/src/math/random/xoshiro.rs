//! xoshiro256**.

use super::{Rng, SplitMix64};

/// The characteristic polynomial's `x^(2^128)`, which [`Xoshiro256::jump`] applies.
const JUMP: [u64; 4] = [
    0x180e_c6d3_3cfd_0aba,
    0xd5a6_1266_f0c9_392c,
    0xa958_2618_e03f_c9aa,
    0x39ab_dc45_29b1_661c,
];

/// The same for `2^192` steps.
const LONG_JUMP: [u64; 4] = [
    0x76e1_5d3e_fefd_cbbf,
    0xc500_4e44_1c52_2fb3,
    0x7771_0069_854e_e241,
    0x3910_9bb0_2acb_e635,
];

/// The xoshiro256** generator of Blackman and Vigna ("Scrambled linear pseudorandom number
/// generators", ACM TOMS 47, 2021): 256 bits of state, period `2^256 − 1`, a few shifts, a
/// rotation and two multiplications a word.
///
/// For parallel work, [`jump`](Xoshiro256::jump) moves `2^128` steps ahead, which gives `2^128`
/// streams that do not overlap, each of `2^128` words. Not for cryptography.
///
/// # Examples
///
/// ```
/// use a::math::random::{Rng, Xoshiro256};
///
/// let mut rng = Xoshiro256::new(2026);
/// let mut worker = rng.clone();
/// worker.jump(); // a stream of its own
/// assert_ne!(rng.next_u64(), worker.next_u64());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    /// The generator of a seed: its state is the next four words of [`SplitMix64`] from that
    /// seed, as the authors recommend, so that seeds close to each other give streams that have
    /// nothing in common.
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // An all-zero state is the one state the generator cannot leave; SplitMix64 cannot give
        // four zeros in a row, but the guard costs nothing.
        let s = if s == [0; 4] { [1, 0, 0, 0] } else { s };
        Self { s }
    }

    /// The generator in a given state, or `None` for the all-zero state, which it would never
    /// leave.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut rng = Xoshiro256::from_state([1, 2, 3, 4]).unwrap();
    /// assert_eq!(rng.next_u64(), 11520);
    /// assert!(Xoshiro256::from_state([0; 4]).is_none());
    /// ```
    pub const fn from_state(s: [u64; 4]) -> Option<Self> {
        if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 {
            None
        } else {
            Some(Self { s })
        }
    }

    /// The state, which [`from_state`](Xoshiro256::from_state) takes back.
    pub const fn state(&self) -> [u64; 4] {
        self.s
    }

    /// Moves `2^128` steps ahead, at the cost of 256 steps.
    pub fn jump(&mut self) {
        self.apply(&JUMP);
    }

    /// Moves `2^192` steps ahead: `2^64` starting points, each for `2^64` streams by
    /// [`jump`](Xoshiro256::jump).
    pub fn long_jump(&mut self) {
        self.apply(&LONG_JUMP);
    }

    /// The state after the steps a polynomial stands for: the sum of the states at the steps of
    /// its set bits.
    fn apply(&mut self, polynomial: &[u64; 4]) {
        let mut t = [0u64; 4];
        for word in polynomial {
            for bit in 0..64 {
                if word >> bit & 1 == 1 {
                    for (a, s) in t.iter_mut().zip(&self.s) {
                        *a ^= s;
                    }
                }
                self.next_u64();
            }
        }
        self.s = t;
    }
}

impl Rng for Xoshiro256 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }
}
