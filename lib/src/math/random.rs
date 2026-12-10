//! Seeded pseudorandom generators and uniform draws.
//!
//! * [`Rng`]: the trait of a generator. Its one required method is [`Rng::next_u64`]; the rest
//!   (uniform floats and integers, bytes, shuffles, samples without replacement) is built on it,
//!   and holds for a generator of the caller's own.
//! * [`SplitMix64`]: Steele, Lea and Flood's generator (2014), 64 bits of state. It is the one
//!   that turns a seed into the state of the others.
//! * [`Xoshiro256`]: xoshiro256** of Blackman and Vigna (2021), 256 bits of state, period
//!   `2^256 − 1`, with jumps of `2^128` and `2^192` steps for parallel streams. The default
//!   choice.
//! * [`Pcg64`]: O'Neill's PCG XSL RR 128/64 (2014), 128 bits of state, period `2^128`, `2^127`
//!   streams, and a jump of any length. It is NumPy's `PCG64`.
//! * [`Philox4x32`]: Philox4x32-10 of Salmon, Moraes, Dror and Shaw (2011), counter-based: block
//!   `n` of a stream is a function of the key and `n` alone, so that streams and positions are
//!   reached at once.
//!
//! **None of these is for cryptography.** Each one's future output follows from a little of its
//! past output, and a seed of 64 bits can be searched. They are for simulation, sampling and
//! tests.
//!
//! The same seed gives the same stream on every platform: the generators and the draws use
//! integer arithmetic and exact conversions to floats only.
//!
//! # Examples
//!
//! ```
//! use a::math::random::{Rng, Xoshiro256};
//!
//! let mut rng = Xoshiro256::new(42);
//! let x = rng.f64();
//! assert!((0.0..1.0).contains(&x));
//! let die = rng.between(1, 6);
//! assert!((1..=6).contains(&die));
//! let mut deck: Vec<u32> = (0..52).collect();
//! rng.shuffle(&mut deck);
//! // The same seed, the same stream.
//! assert_eq!(Xoshiro256::new(42).f64(), x);
//! ```

mod pcg;
mod philox;
mod splitmix;
mod xoshiro;

pub use pcg::Pcg64;
pub use philox::Philox4x32;
pub use splitmix::SplitMix64;
pub use xoshiro::Xoshiro256;

use std::collections::HashMap;

/// A pseudorandom generator: a stream of uniform 64-bit words, and the draws built on it.
///
/// Only [`next_u64`](Rng::next_u64) is required. A generator whose natural word is 32 bits
/// should give [`next_u32`](Rng::next_u32) too.
///
/// # Examples
///
/// A generator of the caller's own (a 64-bit linear congruential one, for the example only):
///
/// ```
/// use a::math::random::Rng;
///
/// struct Lcg(u64);
///
/// impl Rng for Lcg {
///     fn next_u64(&mut self) -> u64 {
///         self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
///         self.0
///     }
/// }
///
/// let mut rng = Lcg(1);
/// assert!(rng.below(10) < 10);
/// assert!(rng.f64() < 1.0);
/// ```
pub trait Rng {
    /// The next 64 uniform bits.
    fn next_u64(&mut self) -> u64;

    /// The next 32 uniform bits: the high half of [`next_u64`](Rng::next_u64) unless the
    /// generator gives its own.
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Fills `dest` with uniform bytes: the words of [`next_u64`](Rng::next_u64) in little-endian
    /// order, the last one cut short.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, SplitMix64};
    ///
    /// let mut bytes = [0u8; 12];
    /// SplitMix64::new(7).fill_bytes(&mut bytes);
    /// let mut again = SplitMix64::new(7);
    /// assert_eq!(bytes[..8], again.next_u64().to_le_bytes());
    /// assert_eq!(bytes[8..], again.next_u64().to_le_bytes()[..4]);
    /// ```
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let (chunks, rest) = dest.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rest.is_empty() {
            let word = self.next_u64().to_le_bytes();
            rest.copy_from_slice(&word[..rest.len()]);
        }
    }

    /// A uniform number in `[0, 1)`: a multiple of `2^−53`, from the 53 high bits of a word.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut rng = Xoshiro256::new(1);
    /// let mean = (0..10_000).map(|_| rng.f64()).sum::<f64>() / 1e4;
    /// assert!((mean - 0.5).abs() < 0.01);
    /// ```
    #[inline]
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform number in `[0, 1)`: a multiple of `2^−24`, from the 24 high bits of
    /// [`next_u32`](Rng::next_u32).
    #[inline]
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// A uniform number in the open `(0, 1)`, from `2^−53` to `1 − 2^−53`: the 52 high bits of a
    /// word and half a unit more, which is exact. For a logarithm or a quantile, which 0 would
    /// send to infinity.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut rng = Xoshiro256::new(1);
    /// let e = -rng.open_f64().ln(); // an exponential variate, never infinite
    /// assert!(e > 0.0 && e.is_finite());
    /// ```
    #[inline]
    fn open_f64(&mut self) -> f64 {
        ((self.next_u64() >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
    }

    /// A uniform number in the open `(0, 1)`, from `2^−24` to `1 − 2^−24`: the 23 high bits of
    /// [`next_u32`](Rng::next_u32) and half a unit more.
    #[inline]
    fn open_f32(&mut self) -> f32 {
        ((self.next_u32() >> 9) as f32 + 0.5) * (1.0 / (1u32 << 23) as f32)
    }

    /// A fair coin: the high bit of a word.
    #[inline]
    fn bool(&mut self) -> bool {
        self.next_u64() >> 63 == 1
    }

    /// A uniform integer in `[0, n)`, without the bias of a remainder, by Lemire's method
    /// ("Fast random integer generation in an interval", ACM TOMACS 29, 2019): the high word of
    /// the product of a random word and `n`, with a word drawn again in the rare case that the
    /// low word falls in the part that would favour some values. For `n = 0` it is 0, and no
    /// word is drawn.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut rng = Xoshiro256::new(3);
    /// let mut seen = [false; 6];
    /// for _ in 0..200 {
    ///     seen[rng.below(6) as usize] = true;
    /// }
    /// assert!(seen.iter().all(|s| *s));
    /// ```
    #[inline]
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        let mut m = self.next_u64() as u128 * n as u128;
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = self.next_u64() as u128 * n as u128;
            }
        }
        (m >> 64) as u64
    }

    /// A uniform integer between `lo` and `hi`, both included, in either order.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Pcg64};
    ///
    /// let mut rng = Pcg64::new(5);
    /// assert!((-3..=3).contains(&rng.between(-3, 3)));
    /// assert_eq!(rng.between(8, 8), 8);
    /// let _any = rng.between(i64::MIN, i64::MAX);
    /// ```
    #[inline]
    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let span = hi.wrapping_sub(lo) as u64;
        if span == u64::MAX {
            return self.next_u64() as i64;
        }
        lo.wrapping_add(self.below(span + 1) as i64)
    }

    /// Shuffles `items` in place, every order equally likely (Fisher and Yates, in Durstenfeld's
    /// form): `len − 1` draws.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut v: Vec<u32> = (0..10).collect();
    /// Xoshiro256::new(9).shuffle(&mut v);
    /// let mut sorted = v.clone();
    /// sorted.sort();
    /// assert_eq!(sorted, (0..10).collect::<Vec<_>>());
    /// ```
    fn shuffle<T>(&mut self, items: &mut [T])
    where
        Self: Sized,
    {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }

    /// `k` distinct indices below `n`, in random order: a sample without replacement, every
    /// ordered choice equally likely. `k` draws, and memory for `k` indices whatever `n` is (the
    /// first steps of a shuffle of `0..n`, whose untouched part is not stored). A `k` above `n`
    /// is taken as `n`, which gives a permutation.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::random::{Rng, Xoshiro256};
    ///
    /// let mut rng = Xoshiro256::new(2);
    /// let mut picked = rng.sample(1_000_000_000, 5);
    /// assert_eq!(picked.len(), 5);
    /// picked.sort();
    /// picked.dedup();
    /// assert_eq!(picked.len(), 5);
    /// assert!(picked.iter().all(|i| *i < 1_000_000_000));
    /// ```
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        let k = k.min(n);
        let mut out = Vec::with_capacity(k);
        // The places of the shuffle that no longer hold their own index.
        let mut moved: HashMap<usize, usize> = HashMap::new();
        for i in 0..k {
            let j = i + self.below((n - i) as u64) as usize;
            let at_i = moved.get(&i).copied().unwrap_or(i);
            let at_j = moved.get(&j).copied().unwrap_or(j);
            out.push(at_j);
            if j != i {
                moved.insert(j, at_i);
            }
        }
        out
    }
}

impl<R: Rng + ?Sized> Rng for &mut R {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        (**self).next_u64()
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (**self).next_u32()
    }

    #[inline]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        (**self).fill_bytes(dest);
    }
}
