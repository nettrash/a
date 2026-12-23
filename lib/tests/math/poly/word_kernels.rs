//! The vector kernels of the products modulo a word against plain oracles and against the code
//! that runs without them: the transforms (whole products, products modulo `x^(2^k) - 1`, middle
//! products), the schoolbook sums of 32-bit residues, and Horner's rule at many points.

use super::common::{size, xorshift};
use a::math::poly::ModPolynomial;
use a::math::poly::word_kernels_testing as kernels;

/// The moduli: every way the residues are formed and brought back (one prime of the transforms
/// to four, coefficients taken as they are, reduced, or in two halves), primes and composites.
const MODULI: [u64; 22] = [
    2,
    3,
    6,
    255,
    65_521,
    65_536,
    (1 << 24) + 43,
    (1 << 26) - 5,
    (1 << 30) - 35,
    (1 << 32) - 5,
    1 << 32,
    (1 << 32) + 15,
    (1 << 40) - 87,
    562_949_915_672_577,
    (1 << 50) - 27,
    1_125_899_831_345_153,
    (1 << 52) - 47,
    (1 << 52) + 21,
    (1 << 61) - 1,
    (1 << 63) - 25,
    u64::MAX - 58,
    u64::MAX,
];

/// The shapes of the coefficients: random, all the largest, the largest and zeros in turn, one
/// coefficient alone.
fn coefficients(state: &mut u64, len: usize, n: u64, shape: usize) -> Vec<u64> {
    (0..len)
        .map(|i| match shape % 4 {
            0 => xorshift(state) % n,
            1 => n - 1,
            2 => {
                if i % 2 == 0 {
                    n - 1
                } else {
                    0
                }
            }
            _ => {
                if i + 1 == len {
                    n - 1
                } else {
                    0
                }
            }
        })
        .collect()
}

/// The product by the definition, each coefficient a sum reduced a term at a time.
fn plain(a: &[u64], b: &[u64], n: u64) -> Vec<u64> {
    let mut r = vec![0u64; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(r[i + j]) + u128::from(x) * u128::from(y) % u128::from(n);
            r[i + j] = (t % u128::from(n)) as u64;
        }
    }
    r
}

/// The lengths of the products checked against the definition: every transform from `2^4` to
/// `2^11` points, lengths that wrap around the transform of half the points, and operands of
/// different lengths.
const SHAPES: [(usize, usize); 22] = [
    (1, 1),
    (1, 16),
    (5, 4),
    (8, 9),
    (9, 9),
    (16, 17),
    (17, 17),
    (20, 21),
    (31, 34),
    (40, 41),
    (33, 100),
    (64, 65),
    (70, 70),
    (128, 129),
    (150, 107),
    (255, 258),
    (300, 213),
    (512, 513),
    (3, 700),
    (600, 600),
    (1024, 1000),
    (1100, 949),
];

#[test]
fn transforms_agree_with_the_definition_and_with_the_fallback() {
    let mut state = 0x5EED_0FAC_0FFE_E001_u64;
    let shapes = &SHAPES[..size(SHAPES.len(), 6)];
    for (t, &n) in MODULI.iter().enumerate() {
        for (u, &(la, lb)) in shapes.iter().enumerate() {
            let a = coefficients(&mut state, la, n, t + u);
            let b = coefficients(&mut state, lb, n, t + 2 * u + 1);
            let want = plain(&a, &b, n);
            assert_eq!(
                kernels::transforms(&a, &b, n).as_deref(),
                Some(&want[..]),
                "{la} by {lb} modulo {n}"
            );
            assert_eq!(
                kernels::transforms_fallback(&a, &b, n).as_deref(),
                Some(&want[..]),
                "{la} by {lb} modulo {n}, the fallback"
            );
            let want = plain(&a, &a, n);
            assert_eq!(
                kernels::transforms(&a, &[], n).as_deref(),
                Some(&want[..]),
                "the square of {la} modulo {n}"
            );
        }
    }
}

#[test]
fn transforms_of_the_largest_coefficients_are_exact() {
    // Every coefficient n - 1: the largest sums, at the limit of each number of primes.
    for &n in &MODULI {
        for len in [16usize, 250, size(2048, 40)] {
            let a = vec![n - 1; len];
            // (n - 1)^2 (x^len - 1)^2 / (x - 1)^2: coefficient i is (n - 1)^2 min(i + 1, 2 len - 1 - i).
            let sq = u128::from(n - 1) * u128::from(n - 1) % u128::from(n);
            let want: Vec<u64> = (0..2 * len - 1)
                .map(|i| (sq * (i + 1).min(2 * len - 1 - i) as u128 % u128::from(n)) as u64)
                .collect();
            assert_eq!(
                kernels::transforms(&a, &a, n).as_deref(),
                Some(&want[..]),
                "{len} modulo {n}"
            );
            assert_eq!(
                kernels::transforms(&a, &[], n).as_deref(),
                Some(&want[..]),
                "the square of {len} modulo {n}"
            );
        }
    }
}

#[test]
fn long_transforms_agree_with_the_fallback() {
    // Past the tables of the twiddles (2^14 points), and a length that wraps around.
    let mut state = 0x00A1_1CE5_u64;
    let lengths: &[(usize, usize)] = if cfg!(miri) {
        &[(40, 30)]
    } else {
        &[
            (9000, 9000),
            (20_000, 17_000),
            (33_000, 33_100),
            (70_000, 100),
        ]
    };
    for &n in &[65_521u64, (1 << 32) + 15, (1 << 50) - 27, u64::MAX - 58] {
        for &(la, lb) in lengths {
            let a = coefficients(&mut state, la, n, 0);
            let b = coefficients(&mut state, lb, n, 0);
            assert_eq!(
                kernels::transforms(&a, &b, n),
                kernels::transforms_fallback(&a, &b, n),
                "{la} by {lb} modulo {n}"
            );
            // The public product, by whatever method the library takes.
            let p = &ModPolynomial::from_u64(&a, n) * &ModPolynomial::from_u64(&b, n);
            let mut want = kernels::transforms_fallback(&a, &b, n).expect("within the transforms");
            while want.last() == Some(&0) {
                want.pop();
            }
            assert_eq!(
                p,
                ModPolynomial::from_u64(&want, n),
                "{la} by {lb} modulo {n}"
            );
        }
    }
}

#[test]
fn cyclic_and_middle_products_agree_with_the_definition() {
    let mut state = 0x00C1_C11C_u64;
    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(20, 13)]
    } else {
        &[
            (16, 16),
            (20, 13),
            (64, 64),
            (100, 29),
            (129, 128),
            (500, 300),
            (1024, 513),
        ]
    };
    for (t, &n) in MODULI.iter().enumerate() {
        for (u, &(la, lb)) in shapes.iter().enumerate() {
            let a = coefficients(&mut state, la, n, t + u);
            let b = coefficients(&mut state, lb, n, 3 * t + u);
            let full = plain(&a, &b, n);
            // Modulo x^(2^k) - 1 for the least k that holds the operands, and the next.
            let k0 = (usize::BITS - (la.max(lb) - 1).leading_zeros()).max(5);
            for k in [k0, k0 + 1] {
                let l = 1usize << k;
                let mut wrapped = vec![0u64; l];
                for (i, &c) in full.iter().enumerate() {
                    let s = u128::from(wrapped[i % l]) + u128::from(c);
                    wrapped[i % l] = (s % u128::from(n)) as u64;
                }
                for (lo, len) in [(0, l), (0, lb.min(l)), (l / 3, l / 2), (l - 1, 1)] {
                    assert_eq!(
                        kernels::cyclic_range(&a, &b, n, k, lo, len).as_deref(),
                        Some(&wrapped[lo..lo + len]),
                        "{la} by {lb} modulo {n} and x^{l} - 1, from {lo}"
                    );
                }
            }
            // The middle product of a division, other ranges, and one past the product.
            let total = full.len();
            let ranges = [
                (lb - 1, la.saturating_sub(lb) + 1),
                (0, total),
                (total / 2, total / 3 + 1),
                (total - 1, 5),
                (total + 3, 4),
            ];
            for (lo, len) in ranges {
                let want: Vec<u64> = (lo..lo + len)
                    .map(|i| full.get(i).copied().unwrap_or(0))
                    .collect();
                assert_eq!(
                    kernels::middle(&a, &b, n, lo, len).as_deref(),
                    Some(&want[..]),
                    "{la} by {lb} modulo {n}, from {lo}, {len}"
                );
            }
        }
    }
}

#[test]
fn schoolbook_sums_agree_with_the_definition() {
    let mut state = 0x005C_4001_u64;
    let lengths: &[(usize, usize)] = if cfg!(miri) {
        &[(5, 9), (17, 16)]
    } else {
        &[
            (5, 9),
            (9, 5),
            (15, 16),
            (16, 16),
            (17, 16),
            (31, 33),
            (64, 64),
            (100, 128),
            (128, 128),
            (128, 1),
            (129, 40),
        ]
    };
    for (t, &n) in MODULI.iter().enumerate() {
        for (u, &(la, lb)) in lengths.iter().enumerate() {
            let a = coefficients(&mut state, la, n, t + u);
            let b = coefficients(&mut state, lb, n, t + u + 1);
            assert_eq!(
                kernels::school(&a, &b, n),
                plain(&a, &b, n),
                "{la} by {lb} modulo {n}"
            );
            assert_eq!(
                kernels::school_sqr(&a, n),
                plain(&a, &a, n),
                "the square of {la} modulo {n}"
            );
        }
    }
}

#[test]
fn horner_at_many_points_agrees_with_the_definition() {
    let mut state = 0x0040_12E2_u64;
    for (t, &n) in MODULI.iter().enumerate() {
        for &(lc, lx) in &[
            (1usize, 40usize),
            (5, 31),
            (6, 32),
            (9, 33),
            (40, 64),
            (33, 100),
        ] {
            let lx = size(lx, 33);
            let c = coefficients(&mut state, lc, n, t);
            let x = coefficients(&mut state, lx, n, if lc % 2 == 0 { 0 } else { 1 });
            let want: Vec<u64> = x
                .iter()
                .map(|&x| {
                    c.iter().rev().fold(0u64, |v, &a| {
                        ((u128::from(v) * u128::from(x) + u128::from(a)) % u128::from(n)) as u64
                    })
                })
                .collect();
            assert_eq!(
                kernels::horner_many(&c, &x, n),
                want,
                "{lc} at {lx} modulo {n}"
            );
        }
    }
}

#[test]
fn products_at_the_lengths_where_the_method_changes_agree_with_the_definition() {
    // The public product around the lengths where the schoolbook method gives way.
    let mut state = 0x7E57_u64;
    let lengths: &[usize] = if cfg!(miri) {
        &[7, 40]
    } else {
        &[55, 57, 64, 65, 96, 97, 128, 129, 200, 520]
    };
    for (t, &n) in MODULI.iter().enumerate() {
        for &len in lengths {
            let a = coefficients(&mut state, len, n, t);
            let b = coefficients(&mut state, len + t % 3, n, 0);
            let mut want = plain(&a, &b, n);
            while want.last() == Some(&0) {
                want.pop();
            }
            let (pa, pb) = (
                ModPolynomial::from_u64(&a, n),
                ModPolynomial::from_u64(&b, n),
            );
            assert_eq!(
                &pa * &pb,
                ModPolynomial::from_u64(&want, n),
                "{len} modulo {n}"
            );
            let mut want = plain(&a, &a, n);
            while want.last() == Some(&0) {
                want.pop();
            }
            assert_eq!(
                &pa * &pa,
                ModPolynomial::from_u64(&want, n),
                "the square, {len} modulo {n}"
            );
        }
    }
}

#[test]
fn integer_products_by_the_transforms_agree_with_the_definition() {
    use super::common::oracle_mul;
    use a::math::numbers::Number;
    use a::math::poly::Polynomial;
    let mut state = 0x1273_6E12_u64;
    let lengths: &[(usize, usize)] = if cfg!(miri) {
        &[(5, 7)]
    } else {
        &[
            (1, 1),
            (5, 7),
            (16, 16),
            (48, 49),
            (100, 37),
            (130, 130),
            (300, 257),
        ]
    };
    for bits in [1u32, 13, 31, 32, 33, 50, 64, 65, 96, 97, 112] {
        for (u, &(la, lb)) in lengths.iter().enumerate() {
            let mut draw = |len: usize, shape: usize| -> Vec<i128> {
                (0..len)
                    .map(|i| {
                        let r = (u128::from(xorshift(&mut state)) << 64)
                            | u128::from(xorshift(&mut state));
                        let top = (1u128 << bits) - 1;
                        let m = match shape % 3 {
                            0 => r & top,
                            1 => top,
                            _ => {
                                if i % 2 == 0 {
                                    top
                                } else {
                                    r & top
                                }
                            }
                        } as i128;
                        if shape % 3 != 1 && r >> 127 == 1 {
                            -m
                        } else {
                            m
                        }
                    })
                    .collect()
            };
            let a = draw(la, u + bits as usize);
            let b = draw(lb, u);
            let bound = 2 * bits + (usize::BITS - la.min(lb).leading_zeros());
            let number = |v: &i128| Number::from(*v);
            let (na, nb): (Vec<Number>, Vec<Number>) = (
                a.iter().map(number).collect(),
                b.iter().map(number).collect(),
            );
            let from = |v: &([u64; 4], bool)| {
                let mut n = Number::from(0);
                for &l in v.0.iter().rev() {
                    n = &(&n << 64usize) + &Number::from(l);
                }
                if v.1 { -n } else { n }
            };
            let mut want = vec![Number::from(0); la + lb - 1];
            for (i, x) in na.iter().enumerate() {
                for (j, y) in nb.iter().enumerate() {
                    want[i + j] = &want[i + j] + &(x * y);
                }
            }
            if let Some(got) = kernels::integers(&a, &b, bits, bound) {
                let got: Vec<Number> = got.iter().map(from).collect();
                assert_eq!(got, want, "{la} by {lb}, {bits} bits");
            }
            let mut sq = vec![Number::from(0); 2 * la - 1];
            for (i, x) in na.iter().enumerate() {
                for (j, y) in na.iter().enumerate() {
                    sq[i + j] = &sq[i + j] + &(x * y);
                }
            }
            let bound = 2 * bits + (usize::BITS - la.leading_zeros());
            if let Some(got) = kernels::integers(&a, &[], bits, bound) {
                let got: Vec<Number> = got.iter().map(from).collect();
                assert_eq!(got, sq, "the square of {la}, {bits} bits");
            }
            // The public product, by whatever method the library takes.
            let (pa, pb) = (Polynomial::new(na.clone()), Polynomial::new(nb.clone()));
            assert_eq!(
                (&pa * &pb).coeffs(),
                oracle_mul(&na, &nb),
                "{la} by {lb}, {bits} bits"
            );
            assert_eq!(
                pa.sqr().coeffs(),
                oracle_mul(&na, &na),
                "the square of {la}, {bits} bits"
            );
        }
    }
}

#[test]
fn the_vector_kernels_run_where_the_cpu_has_them() {
    // Forced off by `--cfg a_baseline`; on x86-64 taken when AVX2 and FMA are detected.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let has = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        assert_eq!(kernels::lanes(), has && !cfg!(a_baseline));
        assert_eq!(
            kernels::integers(&[1, -2], &[3], 2, 5).is_some(),
            kernels::lanes()
        );
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
    assert!(kernels::lanes());
    if let Some(p) = kernels::integers(&[1, -2], &[3], 2, 5) {
        assert_eq!(p, [([3, 0, 0, 0], false), ([6, 0, 0, 0], true)]);
    }
}

#[test]
fn sums_and_differences_of_residues_at_every_length_and_modulus() {
    // The sum of two residues is `a - (n - b)`, and `n` more when that borrows, in loops that
    // the compiler vectorises: against the sum on double words, for every modulus of the list
    // (the smallest, those about 2^63 and the largest), at lengths on both sides of the vector
    // widths and their remainders, the two of different lengths in both orders, with the
    // residues 0 and n - 1 among them, by reference, in place and by value.
    let mut st = 0x5EED_ADD0_0FAD_D0E5;
    for &n in &MODULI {
        for la in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 64, 100] {
            for lb in [la, la / 2, la + 3] {
                let mut gen_ = |len: usize| -> Vec<u64> {
                    (0..len)
                        .map(|i| match xorshift(&mut st) % 8 {
                            0 => 0,
                            1 => n - 1,
                            _ if i + 1 == len => 1 + xorshift(&mut st) % (n - 1).max(1),
                            _ => xorshift(&mut st) % n,
                        })
                        .map(|x| x % n)
                        .collect()
                };
                let (x, y) = (gen_(la), gen_(lb));
                let at = |v: &[u64], i: usize| u128::from(v.get(i).copied().unwrap_or(0));
                let len = la.max(lb);
                let mut sum: Vec<u64> = (0..len)
                    .map(|i| ((at(&x, i) + at(&y, i)) % u128::from(n)) as u64)
                    .collect();
                let mut diff: Vec<u64> = (0..len)
                    .map(|i| ((at(&x, i) + u128::from(n) - at(&y, i)) % u128::from(n)) as u64)
                    .collect();
                for v in [&mut sum, &mut diff] {
                    while v.last() == Some(&0) {
                        v.pop();
                    }
                }
                let (a, b) = (
                    ModPolynomial::from_u64(&x, n),
                    ModPolynomial::from_u64(&y, n),
                );
                let (s, d) = (
                    ModPolynomial::from_u64(&sum, n),
                    ModPolynomial::from_u64(&diff, n),
                );
                assert_eq!(&a + &b, s, "n {n} lengths {la} {lb}");
                assert_eq!(&b + &a, s, "n {n} lengths {la} {lb}");
                assert_eq!(&a - &b, d, "n {n} lengths {la} {lb}");
                let mut c = a.clone();
                c += &b;
                assert_eq!(c, s, "n {n} lengths {la} {lb}");
                c -= &b;
                assert_eq!(c, a, "n {n} lengths {la} {lb}");
                assert_eq!(a.clone() + b.clone(), s);
                assert_eq!(&(&s - &b), &a);
            }
        }
    }
}
