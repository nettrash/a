//! The thresholds between methods, as constants, and as values that a tuning build can set.
//!
//! A threshold is a constant of the build: [`tunable!`] declares one, and [`derived!`] one
//! computed from others. A build with `--cfg a_tune` (the tuning probe of `bench/tune`, never the
//! crate as published) declares each of them as a value read where it is used instead, which
//! [`set`] changes by its name: the probe times a method against the next one size by size on the
//! machine it runs on, and so finds where they cross there.
//!
//! On x86-64 a threshold may have a second value for the CPUs that have AVX2 (`avx2 = value` in
//! [`tunable!`]): the transforms of the multiplication run on vectors there and on plain words
//! elsewhere, some four times apart, and which it is is known when the program runs. Such a
//! threshold is a value too, read where it is used, as are those computed from it.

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
    pub(crate) const NAMES: [&str; 17] = [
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
        "MU_PREPARED",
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
        /// The constant for the CPUs that have AVX2; 0 for a threshold that has one value.
        avx2: usize,
    }

    impl Tunable {
        /// The threshold `name`, of the constant `constant`.
        pub(crate) const fn new(name: &str, constant: usize) -> Tunable {
            Tunable {
                index: index(name),
                constant,
                avx2: 0,
            }
        }

        /// The threshold `name`, of the constant `avx2` where the CPU has AVX2 and `constant`
        /// elsewhere.
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
        pub(crate) const fn by_cpu(name: &str, constant: usize, avx2: usize) -> Tunable {
            Tunable {
                index: index(name),
                constant,
                avx2,
            }
        }

        /// The constant of this CPU, whatever was set.
        #[inline]
        fn default(self) -> usize {
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
            if self.avx2 != 0 && super::cpu::avx2() {
                return self.avx2;
            }
            self.constant
        }

        /// The constant, whatever was set: that of the CPUs without AVX2 where there are two.
        pub(crate) const fn constant(self) -> usize {
            self.constant
        }

        /// The value now.
        #[inline]
        pub(crate) fn get(self) -> usize {
            match VALUES[self.index].load(Relaxed) {
                0 => self.default(),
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
            impl PartialEq<usize> for $t {
                #[inline]
                fn eq(&self, other: &usize) -> bool {
                    self.get() == *other
                }
            }
            impl PartialOrd<usize> for $t {
                #[inline]
                fn partial_cmp(&self, other: &usize) -> Option<Ordering> {
                    Some(self.get().cmp(other))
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

#[cfg(all(
    all(target_arch = "x86_64", target_pointer_width = "64", not(miri)),
    not(a_tune)
))]
pub(crate) use cpu::{ByCpu, Derived};

/// The thresholds that follow the CPU, on x86-64.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
mod cpu {
    /// Whether the CPU has AVX2: looked up once, by the standard library, and never under
    /// `--cfg a_baseline`.
    #[inline(always)]
    pub(crate) fn avx2() -> bool {
        !cfg!(a_baseline) && std::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(a_tune))]
    pub(crate) use value::{ByCpu, Derived};

    // A tuning build has its own values, which read the CPU's constant where none is set.
    #[cfg(not(a_tune))]
    mod value {
        use super::avx2;
        use core::cmp::Ordering;
        use core::ops::{Add, Div, Mul};

        /// A threshold of two constants: one where the CPU has AVX2, one elsewhere.
        #[derive(Clone, Copy)]
        pub(crate) struct ByCpu {
            avx2: usize,
            other: usize,
        }

        impl ByCpu {
            /// The threshold `avx2` where the CPU has AVX2 and `other` elsewhere.
            pub(crate) const fn new(other: usize, avx2: usize) -> ByCpu {
                ByCpu { avx2, other }
            }

            /// The value on this CPU.
            #[inline(always)]
            pub(crate) fn get(self) -> usize {
                if avx2() { self.avx2 } else { self.other }
            }

            /// The larger of the value on this CPU and `other`.
            #[inline(always)]
            pub(crate) fn max(self, other: usize) -> usize {
                let value = self.get();
                if value > other { value } else { other }
            }

            /// The smaller of the two constants: a length below it is below the threshold on
            /// every CPU, which the comparisons find without asking which CPU this is.
            #[inline(always)]
            const fn least(self) -> usize {
                if self.avx2 < self.other {
                    self.avx2
                } else {
                    self.other
                }
            }
        }

        /// A threshold computed from others that follow the CPU: computed where it is used.
        #[derive(Clone, Copy)]
        pub(crate) struct Derived(pub(crate) fn() -> usize);

        impl Derived {
            /// The value on this CPU.
            #[inline(always)]
            pub(crate) fn get(self) -> usize {
                (self.0)()
            }
        }

        // The threshold is on the left of every comparison: implementations for `usize` on the
        // left would be candidates wherever a program that uses the crate compares a `usize`.
        impl PartialEq<usize> for ByCpu {
            #[inline(always)]
            fn eq(&self, other: &usize) -> bool {
                self.get() == *other
            }
        }

        impl PartialOrd<usize> for ByCpu {
            #[inline(always)]
            fn partial_cmp(&self, other: &usize) -> Option<Ordering> {
                Some(self.get().cmp(other))
            }

            #[inline(always)]
            fn le(&self, other: &usize) -> bool {
                self.least() <= *other && self.get() <= *other
            }

            #[inline(always)]
            fn gt(&self, other: &usize) -> bool {
                self.least() > *other || self.get() > *other
            }
        }

        impl PartialEq<usize> for Derived {
            #[inline(always)]
            fn eq(&self, other: &usize) -> bool {
                self.get() == *other
            }
        }

        impl PartialOrd<usize> for Derived {
            #[inline(always)]
            fn partial_cmp(&self, other: &usize) -> Option<Ordering> {
                Some(self.get().cmp(other))
            }
        }

        impl Add<usize> for ByCpu {
            type Output = usize;
            #[inline(always)]
            fn add(self, other: usize) -> usize {
                self.get() + other
            }
        }

        impl Mul<usize> for ByCpu {
            type Output = usize;
            #[inline(always)]
            fn mul(self, other: usize) -> usize {
                self.get() * other
            }
        }

        impl Div<usize> for ByCpu {
            type Output = usize;
            #[inline(always)]
            fn div(self, other: usize) -> usize {
                self.get() / other
            }
        }
    }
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
    // A threshold with a second constant for the x86-64 CPUs that have AVX2: there a value that
    // the uses read, elsewhere the first constant as above.
    ($(#[$meta:meta])* $vis:vis $name:ident = $value:expr, avx2 = $avx2:expr) => {
        #[cfg(all(not(a_tune), not(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))))]
        $(#[$meta])*
        $vis const $name: usize = $value;
        #[cfg(all(not(a_tune), all(target_arch = "x86_64", target_pointer_width = "64", not(miri))))]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::ByCpu =
            $crate::math::numbers::tune::ByCpu::new($value, $avx2);
        #[cfg(all(a_tune, not(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))))]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::Tunable =
            $crate::math::numbers::tune::Tunable::new(stringify!($name), $value);
        #[cfg(all(a_tune, all(target_arch = "x86_64", target_pointer_width = "64", not(miri))))]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::Tunable =
            $crate::math::numbers::tune::Tunable::by_cpu(stringify!($name), $value, $avx2);
    };
}
pub(crate) use tunable;

/// Declares a threshold computed from those of [`tunable!`], by sums, products and quotients
/// with one of them first: a `usize` constant; in a tuning build, and on x86-64, where the
/// thresholds it is computed from may follow the CPU, the same of their values.
macro_rules! derived {
    ($(#[$meta:meta])* $vis:vis $name:ident = $value:expr) => {
        #[cfg(not(any(a_tune, all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))))]
        $(#[$meta])*
        $vis const $name: usize = $value;
        #[cfg(any(a_tune, all(target_arch = "x86_64", target_pointer_width = "64", not(miri))))]
        $(#[$meta])*
        $vis const $name: $crate::math::numbers::tune::Derived =
            $crate::math::numbers::tune::Derived(|| $value);
    };
}
pub(crate) use derived;
