//! The thresholds between methods, as constants, and as values that a tuning build can set.
//!
//! A threshold is a constant of the build: [`tunable!`] declares one, and [`derived!`] one
//! computed from others. A build with `--cfg a_tune` (the tuning probe of `bench/tune`, never the
//! crate as published) declares each of them as a value read where it is used instead, which
//! [`set`] changes by its name: the probe times a method against the next one size by size on the
//! machine it runs on, and so finds where they cross there.

#[cfg(a_tune)]
#[allow(unused_imports)]
pub(crate) use set::{Derived, NAMES, Tunable, set};

// The crate alone sets nothing: the probe does.
#[cfg(a_tune)]
#[allow(dead_code)]
mod set {
    use core::cmp::Ordering;
    use core::ops::{Add, Div, Mul};
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// The thresholds that [`set`] knows, by the names of their constants.
    pub(crate) const NAMES: [&str; 16] = [
        "KARATSUBA_MUL",
        "TOOM3_MUL",
        "TOOM4_MUL",
        "FFT_MUL",
        "FFT_MUL_UNBALANCED",
        "KARATSUBA_SQR",
        "TOOM3_SQR",
        "TOOM4_SQR",
        "FFT_SQR",
        "DC_DIV",
        "MU_DIV",
        "MU_QUOTIENT",
        "MULHIGH_DC",
        "SQRHIGH_DC",
        "CYCLIC_MIN",
        "CYCLIC_MIN_SHARED",
    ];

    /// The values set, in the order of [`NAMES`]; 0 for none, which leaves the constant's.
    static VALUES: [AtomicUsize; NAMES.len()] = [const { AtomicUsize::new(0) }; NAMES.len()];

    /// Where `name` is in [`NAMES`].
    const fn index(name: &str) -> usize {
        let name = name.as_bytes();
        let mut i = 0;
        while i < NAMES.len() {
            let other = NAMES[i].as_bytes();
            if other.len() == name.len() {
                let mut j = 0;
                while j < name.len() && name[j] == other[j] {
                    j += 1;
                }
                if j == name.len() {
                    return i;
                }
            }
            i += 1;
        }
        panic!("a threshold that `NAMES` lacks");
    }

    /// Sets the threshold `name` to `value`, or back to its constant with 0.
    pub(crate) fn set(name: &str, value: usize) {
        VALUES[index(name)].store(value, Relaxed);
    }

    /// A threshold of a tuning build: its constant, or the value set.
    #[derive(Clone, Copy)]
    pub(crate) struct Tunable {
        index: usize,
        constant: usize,
    }

    impl Tunable {
        /// The threshold `name`, of the constant `constant`.
        pub(crate) const fn new(name: &str, constant: usize) -> Tunable {
            Tunable {
                index: index(name),
                constant,
            }
        }

        /// The constant, whatever was set.
        pub(crate) const fn constant(self) -> usize {
            self.constant
        }

        /// The value now.
        #[inline]
        pub(crate) fn get(self) -> usize {
            match VALUES[self.index].load(Relaxed) {
                0 => self.constant,
                v => v,
            }
        }

        /// The larger of the value and `other`.
        #[inline]
        pub(crate) fn max(self, other: usize) -> usize {
            self.get().max(other)
        }
    }

    /// A threshold computed from others, in a tuning build: computed where it is used.
    #[derive(Clone, Copy)]
    pub(crate) struct Derived(pub(crate) fn() -> usize);

    impl Derived {
        /// The value now.
        #[inline]
        pub(crate) fn get(self) -> usize {
            (self.0)()
        }
    }

    macro_rules! value {
        ($($t:ident)+) => {$(
            impl PartialEq<$t> for usize {
                #[inline]
                fn eq(&self, other: &$t) -> bool {
                    *self == other.get()
                }
            }
            impl PartialOrd<$t> for usize {
                #[inline]
                fn partial_cmp(&self, other: &$t) -> Option<Ordering> {
                    Some(self.cmp(&other.get()))
                }
            }
            impl Add<usize> for $t {
                type Output = usize;
                #[inline]
                fn add(self, other: usize) -> usize {
                    self.get() + other
                }
            }
            impl Mul<usize> for $t {
                type Output = usize;
                #[inline]
                fn mul(self, other: usize) -> usize {
                    self.get() * other
                }
            }
            impl Div<usize> for $t {
                type Output = usize;
                #[inline]
                fn div(self, other: usize) -> usize {
                    self.get() / other
                }
            }
        )+};
    }
    value!(Tunable Derived);
}

/// Declares a threshold: `tunable!(/// what it is` *visibility* `NAME = value);`, a `usize`
/// constant, and in a tuning build a value that the probe sets (its name is to be in the list of
/// this module).
macro_rules! tunable {
    ($(#[$meta:meta])* $vis:vis $name:ident = $value:expr) => {
        #[cfg(not(a_tune))]
        $(#[$meta])*
        $vis const $name: usize = $value;
        #[cfg(a_tune)]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::Tunable =
            $crate::math::numbers::tune::Tunable::new(stringify!($name), $value);
    };
}
pub(crate) use tunable;

/// Declares a threshold computed from those of [`tunable!`], by sums, products and quotients
/// with one of them first: a `usize` constant, and in a tuning build the same of their values.
macro_rules! derived {
    ($(#[$meta:meta])* $vis:vis $name:ident = $value:expr) => {
        #[cfg(not(a_tune))]
        $(#[$meta])*
        $vis const $name: usize = $value;
        #[cfg(a_tune)]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::Derived =
            $crate::math::numbers::tune::Derived(|| $value);
    };
}
pub(crate) use derived;
