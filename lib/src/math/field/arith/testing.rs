//! The kernels of the fields' arithmetic for the tests of this crate, which are outside it, next
//! to the portable code they stand in for. Not a part of the library's interface.
//!
//! A kernel is asked for by the number of limbs of its operands; the answer is `None` where the
//! target has no such kernel, or the CPU not the instructions it needs.

#[cfg(all(target_arch = "x86_64", not(miri)))]
use super::x86_64;
use super::{mont, pseudo};

/// `x` as an array of `N` limbs.
fn array<const N: usize>(x: &[u64]) -> [u64; N] {
    x.try_into().unwrap_or([0; N])
}

/// Whether the kernels that take BMI2 and ADX run here: on x86-64 with both, and never under
/// `--cfg a_baseline`.
pub fn adx() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86_64::adx()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Montgomery's product `a b / 2^(64 n) mod m` by the kernel of `n = m.len()` limbs: the one
/// without the limb above the rows for `nc`, which takes `m` below `2^(64 n - 1)`.
pub fn mont_mul(a: &[u64], b: &[u64], m: &[u64], minv: u64, nc: bool) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if adx() {
        macro_rules! k {
            ($f:ident) => {
                // SAFETY: BMI2 and ADX were detected just above.
                Some(unsafe { x86_64::$f(&array(a), &array(b), &array(m), minv) }.to_vec())
            };
        }
        return match (m.len(), nc) {
            (4, true) => k!(mont_mul_nc_4),
            (5, true) => k!(mont_mul_nc_5),
            (6, true) => k!(mont_mul_nc_6),
            (4, false) => k!(mont_mul_4),
            (5, false) => k!(mont_mul_5),
            (6, false) => k!(mont_mul_6),
            (7, false) => k!(mont_mul_7),
            (8, false) => k!(mont_mul_8),
            (9, false) => k!(mont_mul_9),
            _ => None,
        };
    }
    let _ = (a, b, m, minv, nc);
    None
}

/// Montgomery's product by the portable rows.
pub fn mont_mul_portable(a: &[u64], b: &[u64], m: &[u64], minv: u64) -> Vec<u64> {
    macro_rules! k {
        ($($n:literal),+) => {
            match m.len() {
                $($n => mont::rows::<$n>(&array(a), &array(b), &array(m), minv).to_vec(),)+
                n => panic!("no rows of {n} limbs here"),
            }
        };
    }
    k!(4, 5, 6, 7, 8, 9)
}

/// The `2 n` limbs of `a b` by the kernel of `n` limbs.
pub fn mul_wide(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if adx() {
        // SAFETY: BMI2 and ADX were detected just above.
        return unsafe {
            match a.len() {
                4 => Some(x86_64::mul_wide_4(&array(a), &array(b)).to_vec()),
                6 => Some(x86_64::mul_wide_6(&array(a), &array(b)).to_vec()),
                _ => None,
            }
        };
    }
    let _ = (a, b);
    None
}

/// Montgomery's reduction `t / 2^(64 n) mod m` of `2 n` limbs by the kernel of `n` limbs.
pub fn redc_wide(t: &[u64], m: &[u64], minv: u64) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if adx() {
        // SAFETY: BMI2 and ADX were detected just above.
        return unsafe {
            match m.len() {
                4 => Some(x86_64::redc_wide_4(&array(t), &array(m), minv).to_vec()),
                6 => Some(x86_64::redc_wide_6(&array(t), &array(m), minv).to_vec()),
                _ => None,
            }
        };
    }
    let _ = (t, m, minv);
    None
}

/// `a + b` (`sub` clear) or `a - b` (`sub` set) in `2 n` limbs by the kernel of `n` limbs, the
/// difference modulo `m 2^(64 n)` when `m` is given.
pub fn wide(a: &[u64], b: &[u64], sub: bool, m: Option<&[u64]>) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        match (a.len(), sub, m) {
            (8, false, None) => Some(x86_64::add_wide_4(&array(a), &array(b)).to_vec()),
            (8, true, None) => Some(x86_64::sub_wide_4(&array(a), &array(b)).to_vec()),
            (8, true, Some(m)) => {
                Some(x86_64::sub_wide_mod_4(&array(a), &array(b), &array(m)).to_vec())
            }
            (12, false, None) => Some(x86_64::add_wide_6(&array(a), &array(b)).to_vec()),
            (12, true, None) => Some(x86_64::sub_wide_6(&array(a), &array(b)).to_vec()),
            (12, true, Some(m)) => {
                Some(x86_64::sub_wide_mod_6(&array(a), &array(b), &array(m)).to_vec())
            }
            _ => None,
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (a, b, sub, m);
        None
    }
}

/// `a + b mod m` (`sub` clear) or `a - b mod m` (`sub` set) by the kernel of `n` limbs.
pub fn mont_sum(a: &[u64], b: &[u64], m: &[u64], sub: bool) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        macro_rules! k {
            ($($n:literal, $add:ident, $sub:ident);+) => {
                match m.len() {
                    $($n => Some(if sub {
                        x86_64::$sub(&array(a), &array(b), &array(m)).to_vec()
                    } else {
                        x86_64::$add(&array(a), &array(b), &array(m)).to_vec()
                    }),)+
                    _ => None,
                }
            };
        }
        k!(4, mont_add_4, mont_sub_4; 5, mont_add_5, mont_sub_5; 6, mont_add_6, mont_sub_6;
           7, mont_add_7, mont_sub_7; 8, mont_add_8, mont_sub_8; 9, mont_add_9, mont_sub_9)
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (a, b, m, sub);
        None
    }
}

/// The sum or the difference modulo `m` by the portable code.
pub fn mont_sum_portable(a: &[u64], b: &[u64], m: &[u64], sub: bool) -> Vec<u64> {
    macro_rules! k {
        ($($n:literal),+) => {
            match m.len() {
                $($n => if sub {
                    mont::portable_sub::<$n>(&array(a), &array(b), &array(m)).to_vec()
                } else {
                    mont::portable_add::<$n>(&array(a), &array(b), &array(m)).to_vec()
                },)+
                n => panic!("no sums of {n} limbs here"),
            }
        };
    }
    k!(4, 5, 6, 7, 8, 9)
}

/// `a + b` or `a - b` modulo the prime with `2^(64 n) = f` by the kernel of `n` limbs.
pub fn pseudo_sum(a: &[u64], b: &[u64], f: u64, sub: bool) -> Option<Vec<u64>> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        macro_rules! k {
            ($($n:literal, $add:ident, $sub:ident);+) => {
                match a.len() {
                    $($n => Some(if sub {
                        x86_64::$sub(&array(a), &array(b), f).to_vec()
                    } else {
                        x86_64::$add(&array(a), &array(b), f).to_vec()
                    }),)+
                    _ => None,
                }
            };
        }
        k!(4, pseudo_add_4, pseudo_sub_4; 6, pseudo_add_6, pseudo_sub_6;
           9, pseudo_add_9, pseudo_sub_9)
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (a, b, f, sub);
        None
    }
}

/// The sum or the difference modulo the prime with `2^(64 n) = f` by the portable code.
pub fn pseudo_sum_portable(a: &[u64], b: &[u64], f: u64, sub: bool) -> Vec<u64> {
    macro_rules! k {
        ($($n:literal),+) => {
            match a.len() {
                $($n => if sub {
                    pseudo::portable_sub::<$n>(&array(a), &array(b), f).to_vec()
                } else {
                    pseudo::portable_add::<$n>(&array(a), &array(b), f).to_vec()
                },)+
                n => panic!("no sums of {n} limbs here"),
            }
        };
    }
    k!(4, 6, 9)
}
