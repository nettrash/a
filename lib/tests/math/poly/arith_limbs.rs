//! Residues and products modulo moduli of several limbs: the division by the normalized modulus
//! with the reciprocal of its top limbs, against the integers' remainder, for moduli whose top
//! limbs are all ones, that need no shift, and of up to ten limbs; the quotient limb at its
//! largest by dividends just below multiples of the modulus.

use super::common::*;
use a::math::numbers::{ByteOrder, Number};
use a::math::poly::ModPolynomial;

/// `2^bits`.
fn pow2(bits: usize) -> Number {
    Number::from(1u8) << bits
}

/// The moduli of several limbs: no shift (top bit set), a shift of one, top limbs all ones, a
/// power of 2, of 2 to 10 limbs.
pub(super) fn limb_moduli() -> Vec<Number> {
    let one = Number::from(1u8);
    let mut v = vec![
        &pow2(64) + &Number::from(13u8),
        &pow2(128) - &one,
        &pow2(127) - &one,
        &pow2(128) - &Number::from(159u8),
        &pow2(64) + &one,
        &pow2(192) - &one,
        &pow2(191) + &Number::from(5u8),
        // Top two limbs all ones, the third zero.
        &(&pow2(192) - &pow2(64)) + &one,
        &pow2(130) - &Number::from(5u8),
        &pow2(255) - &Number::from(19u8),
        &pow2(256) - &Number::from(189u8),
        pow2(200),
    ];
    if !cfg!(miri) {
        v.extend([
            &pow2(512) - &one,
            &pow2(521) - &one,
            &pow2(640) + &Number::from(7u8),
            &(&pow2(576) - &pow2(512)) + &Number::from(3u8),
        ]);
    }
    v
}

/// Dividends that make the quotient limbs largest: multiples of `n` less one and less small
/// numbers, by `B - 1`, `B^2 - 1` and random factors.
fn hard_dividends(s: &mut u64, n: &Number) -> Vec<Number> {
    let one = Number::from(1u8);
    let mut v = Vec::new();
    for m in [
        &pow2(64) - &one,
        &pow2(128) - &one,
        n - &one,
        n.clone(),
        &pow2(n.bits() as usize) - &one,
    ] {
        let p = n * &m;
        v.push(&p - &one);
        v.push(&p + &one);
        v.push(p.clone());
        v.push(&p - &(n >> 1));
    }
    for _ in 0..size(40, 6) {
        let m = number(s, 3 * (n.bits() as usize).div_ceil(8));
        v.push(&(n * &m.abs()) - &one);
    }
    v
}

#[test]
fn residues_of_any_integer_modulo_several_limbs() {
    let mut s = 0x5DEE_CE66_D1CE_4E5B;
    for n in limb_moduli() {
        let bytes = (n.bits() as usize).div_ceil(8);
        let mut xs: Vec<Number> = (0..size(200, 12))
            .map(|_| number(&mut s, 3 * bytes + 4))
            .collect();
        xs.extend(hard_dividends(&mut s, &n));
        for x in xs {
            let want = x.rem_euclid(&n);
            let p = ModPolynomial::new(&[x.clone(), Number::from(1u8)], &n);
            assert_eq!(p.coeff(0), want, "{x} mod {n}");
        }
    }
}

#[test]
fn products_of_residues_modulo_several_limbs() {
    let mut s = 0x2545_F491_4F6C_DD1D;
    for n in limb_moduli() {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        let top = &n - &Number::from(1u8);
        for (la, lb) in [
            (1, 1),
            (1, 3),
            (2, 2),
            (3, 5),
            (6, 6),
            (7, 9),
            (12, 20),
            (33, 31),
        ] {
            if la * lb > size(1000, 40) {
                continue;
            }
            // All maximal residues, then random ones.
            for round in 0..3 {
                let make = |s: &mut u64, len: usize| -> Vec<Number> {
                    (0..len)
                        .map(|_| {
                            if round == 0 {
                                top.clone()
                            } else {
                                number(s, bytes)
                            }
                        })
                        .collect()
                };
                let a = ModPolynomial::new(&make(&mut s, la), &n);
                let b = ModPolynomial::new(&make(&mut s, lb), &n);
                let want = oracle_mod(&oracle_mul(&a.coeffs(), &b.coeffs()), &n);
                assert_eq!((&a * &b).coeffs(), want, "n = {n}, {la} by {lb}");
                let sq = oracle_mod(&oracle_mul(&a.coeffs(), &a.coeffs()), &n);
                assert_eq!((&a * &a.clone()).coeffs(), sq, "n = {n}, square of {la}");
            }
        }
    }
}

#[test]
fn products_by_transforms_of_the_pieces_of_coefficients_of_several_limbs() {
    // From 48 coefficients in the shorter operand the pieces of the coefficients are
    // transformed: products whose lengths fill three quarters of a transform (95, 192, 384),
    // a whole one (128) and neither, of maximal residues, of which every sum of products is the
    // largest, and of random ones, with their squares.
    let mut s = 0x6A09_E667_F3BC_C908;
    let pairs = [(48, 48), (96, 97), (64, 65), (50, 150), (200, 185)];
    for (i, n) in limb_moduli().iter().enumerate() {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        let top = n - &Number::from(1u8);
        for &(la, lb) in pairs.iter().take(size(if i % 4 == 0 { 5 } else { 3 }, 0)) {
            for round in 0..2 {
                let make = |s: &mut u64, len: usize| -> Vec<Number> {
                    (0..len)
                        .map(|_| {
                            if round == 0 {
                                top.clone()
                            } else {
                                number(s, bytes)
                            }
                        })
                        .collect()
                };
                let a = ModPolynomial::new(&make(&mut s, la), n);
                let b = ModPolynomial::new(&make(&mut s, lb), n);
                let want = oracle_mod(&oracle_mul(&a.coeffs(), &b.coeffs()), n);
                assert_eq!((&a * &b).coeffs(), want, "n = {n}, {la} by {lb}");
                let sq = oracle_mod(&oracle_mul(&a.coeffs(), &a.coeffs()), n);
                assert_eq!((&a * &a.clone()).coeffs(), sq, "n = {n}, square of {la}");
            }
        }
    }
}

#[test]
fn products_of_many_coefficients_modulo_sixteen_and_twenty_four_limbs() {
    // From 256 coefficients a product or a square modulo 13 to 24 limbs goes by the pieces where
    // the lanes of `f64` are: maximal residues and random ones, against the schoolbook sums.
    let mut s = 0x9B05_688C_2B3E_6C1F;
    let moduli = [
        &pow2(1024) - &Number::from(105u8),
        &pow2(1536) - &Number::from(1u8),
        &pow2(1500) + &Number::from(7u8),
    ];
    for n in moduli.iter().take(size(3, 0)) {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        let top = n - &Number::from(1u8);
        for round in 0..2 {
            let make = |s: &mut u64, len: usize| -> Vec<Number> {
                (0..len)
                    .map(|_| {
                        if round == 0 {
                            top.clone()
                        } else {
                            number(s, bytes)
                        }
                    })
                    .collect()
            };
            let a = ModPolynomial::new(&make(&mut s, 256), n);
            let b = ModPolynomial::new(&make(&mut s, 261), n);
            let want = oracle_mod(&oracle_mul(&a.coeffs(), &b.coeffs()), n);
            assert_eq!((&a * &b).coeffs(), want, "n = {n}, round {round}");
            for sq in [&a, &b] {
                let want = oracle_mod(&oracle_mul(&sq.coeffs(), &sq.coeffs()), n);
                assert_eq!(
                    (sq * &sq.clone()).coeffs(),
                    want,
                    "n = {n}, square, round {round}"
                );
            }
        }
    }
}

#[test]
fn products_of_several_limbs_take_the_lanes_of_f64_where_the_cpu_has_them() {
    // On x86-64 with AVX2 and FMA the pieces are transformed on the lanes of `f64`, in the
    // buffer that the thread keeps: after a product of 200 by 185 coefficients modulo 2^127 - 1
    // (two pieces of 64 bits, three primes, three quarters of 2^9 points) it holds the three
    // rows of each prime at least. Elsewhere there is no such buffer.
    use a::math::numbers::kernels_testing::transforms as t;
    std::thread::spawn(|| {
        let Some(before) = t::kept_f64() else {
            return;
        };
        assert_eq!(before, 0, "before any product");
        let mut s = 0x1F83_D9AB_FB41_BD6B;
        let n = &pow2(127) - &Number::from(1u8);
        let make =
            |s: &mut u64, len: usize| -> Vec<Number> { (0..len).map(|_| number(s, 17)).collect() };
        let a = ModPolynomial::new(&make(&mut s, 200), &n);
        let b = ModPolynomial::new(&make(&mut s, 185), &n);
        let want = oracle_mod(&oracle_mul(&a.coeffs(), &b.coeffs()), &n);
        assert_eq!((&a * &b).coeffs(), want);
        let kept = t::kept_f64().expect("the lanes of f64");
        assert!(kept >= 3 * 3 * 384, "{kept} values");
    })
    .join()
    .expect("the thread of the product");
}

#[test]
fn residues_in_both_byte_orders() {
    let mut s = 0x1234_5678_9ABC_DEF1;
    for n in limb_moduli() {
        let bytes = (n.bits() as usize).div_ceil(8);
        for _ in 0..size(50, 4) {
            let x = number(&mut s, 2 * bytes + 3);
            let mut be = x.clone();
            be.value = x.value.iter().rev().copied().collect();
            be.byte_order = match x.byte_order {
                ByteOrder::BigEndian => ByteOrder::LittleEndian,
                ByteOrder::LittleEndian => ByteOrder::BigEndian,
            };
            let want = x.rem_euclid(&n);
            let p = ModPolynomial::new(&[x.clone(), be, Number::from(1u8)], &n);
            assert_eq!(p.coeff(0), want);
            assert_eq!(p.coeff(1), want);
        }
    }
}

#[test]
fn powers_and_compositions_modulo_f_of_several_limbs() {
    // Past the crossovers of the transforms on pieces and of the remainders by their ready
    // transforms (49 coefficients and more in f): against products and remainders one at a time.
    let mut s = 0x6A09_E667_F3BC_C908;
    let moduli = limb_moduli();
    for n in moduli.iter().take(size(12, 3)) {
        for lf in [size(50, 5), size(97, 7)] {
            let bytes = (n.bits() as usize).div_ceil(8) + 1;
            let mut fc: Vec<Number> = (0..lf).map(|_| number(&mut s, bytes)).collect();
            fc[lf - 1] = Number::from(1);
            let f = ModPolynomial::new(&fc, n);
            let a = ModPolynomial::new(
                &(0..2 * lf)
                    .map(|_| number(&mut s, bytes))
                    .collect::<Vec<_>>(),
                n,
            );
            let e = Number::from(size(1000, 13) as u64);
            // a^e mod f by squares and products reduced one at a time.
            let mut want = ModPolynomial::one(n);
            let base = &a % &f;
            for i in (0..e.bits()).rev() {
                want = &(&want * &want) % &f;
                if e.bit(i) {
                    want = &(&want * &base) % &f;
                }
            }
            assert_eq!(a.pow_mod(&e, &f), want, "n = {n}, lf = {lf}");
            let g = ModPolynomial::new(
                &(0..lf + 3)
                    .map(|_| number(&mut s, bytes))
                    .collect::<Vec<_>>(),
                n,
            );
            let p = ModPolynomial::new(
                &(0..9).map(|_| number(&mut s, bytes)).collect::<Vec<_>>(),
                n,
            );
            assert_eq!(
                p.compose_mod(&g, &f),
                &p.compose(&g) % &f,
                "n = {n}, lf = {lf}"
            );
        }
    }
}

#[test]
fn newton_division_and_series_modulo_several_limbs() {
    // Past the schoolbook division (128 coefficients for 2 to 4 limbs, 64 beyond) and the
    // transforms on pieces: q d + r = a with deg r < deg d, and f g = 1 mod x^n.
    let mut s = 0xBB67_AE85_84CA_A73B;
    for n in limb_moduli().iter().take(size(12, 2)) {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        for (la, ld) in [
            (size(300, 30), size(140, 12)),
            (size(420, 26), size(180, 14)),
        ] {
            let mut dc: Vec<Number> = (0..ld).map(|_| number(&mut s, bytes)).collect();
            dc[ld - 1] = Number::from(1);
            let d = ModPolynomial::new(&dc, n);
            let a = ModPolynomial::new(
                &(0..la).map(|_| number(&mut s, bytes)).collect::<Vec<_>>(),
                n,
            );
            let (q, r) = a.div_rem(&d);
            assert_eq!(&(&q * &d) + &r, a, "n = {n}, {la} by {ld}");
            assert!(r.length() < d.length());
            let mut fc = dc.clone();
            fc[0] = Number::from(1);
            let f = ModPolynomial::new(&fc, n);
            let g = f.inv_series(la);
            let one = (&f * &g).coeffs();
            assert_eq!(one[0], Number::from(1));
            assert!(
                one[1..la].iter().all(Number::is_zero),
                "n = {n}, series {la}"
            );
        }
    }
}

#[test]
fn series_and_divisions_around_the_schoolbook_lengths_of_several_limbs() {
    // The recurrence of the inverse series keeps each sum of products whole and divides it once,
    // up to 64 coefficients (48 past 12 limbs), and the schoolbook division runs to 64
    // coefficients past 4 limbs: on both sides of each length, with a constant and a leading
    // coefficient 3 (a unit of every modulus here), f g = 1 mod x^n and q d + r = a.
    let mut s = 0x3C6E_F372_FE94_F82B;
    let moduli = [
        &pow2(127) - &Number::from(1u8),
        &pow2(255) - &Number::from(19u8),
        &pow2(521) - &Number::from(1u8),
        &pow2(1024) - &Number::from(105u8),
        &pow2(1500) + &Number::from(7u8),
    ];
    for n in moduli.iter().take(size(5, 1)) {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        let top = n - &Number::from(1u8);
        for (round, len) in [1usize, 2, 17, 47, 48, 49, 64, 65, 70]
            .into_iter()
            .take(size(9, 3))
            .enumerate()
        {
            let mut fc: Vec<Number> = (0..len)
                .map(|_| {
                    if round % 3 == 0 {
                        top.clone()
                    } else {
                        number(&mut s, bytes)
                    }
                })
                .collect();
            fc[0] = Number::from(3u8);
            let f = ModPolynomial::new(&fc, n);
            let g = f.inv_series(len);
            // Zeros at the top are not kept: the coefficients below x^len are 1 and nothing more.
            let one = oracle_mod(&oracle_mul(&f.coeffs(), &g.coeffs()), n);
            assert_eq!(one[0], Number::from(1u8), "n = {n}, series {len}");
            assert!(
                one.iter().take(len).skip(1).all(Number::is_zero),
                "n = {n}, series {len}"
            );
        }
        for (la, ld) in [(96usize, 48usize), (128, 64), (130, 65), (192, 96)]
            .into_iter()
            .take(size(4, 0))
        {
            let mut dc: Vec<Number> = (0..ld).map(|_| number(&mut s, bytes)).collect();
            dc[ld - 1] = Number::from(3u8);
            let d = ModPolynomial::new(&dc, n);
            let a = ModPolynomial::new(
                &(0..la).map(|_| number(&mut s, bytes)).collect::<Vec<_>>(),
                n,
            );
            let (q, r) = a.div_rem(&d);
            assert_eq!(&(&q * &d) + &r, a, "n = {n}, {la} by {ld}");
            assert!(r.length() < d.length());
        }
    }
}

#[test]
fn residues_modulo_eight_limbs_and_more() {
    // From 8 or 16 limbs by the CPU, or never, a product of residues is divided by the reciprocal of the whole modulus:
    // moduli of all ones, a power of two, a top limb of one bit and of nine, limbs of zeros
    // below the top, of 8 to 15 limbs and of 17, 32 and 34; residues at their largest, small and random,
    // one product, sums of three and the fields of Kronecker substitution, against the
    // integers' remainder.
    let mut s = 0xA54F_F53A_5F1D_36F1;
    let one = Number::from(1u8);
    let moduli = [
        &pow2(1024) - &one,
        pow2(1023),
        &pow2(1023) + &one,
        &pow2(1024) - &Number::from(105u8),
        &pow2(961) + &Number::from(9u8),
        &pow2(1033) - &one,
        &(&pow2(1088) - &pow2(1024)) + &Number::from(3u8),
        &pow2(2048) - &one,
        &pow2(2112) + &Number::from(5u8),
        &pow2(512) - &one,
        pow2(511),
        &pow2(449) + &Number::from(9u8),
        &pow2(521) - &one,
        &pow2(640) - &Number::from(3u8),
        &(&pow2(704) - &pow2(640)) + &Number::from(3u8),
        &pow2(768) - &Number::from(187u8),
        &pow2(832) - &one,
        &pow2(841) + &Number::from(7u8),
        &pow2(960) - &one,
        &pow2(897) + &Number::from(9u8),
    ];
    for n in moduli.iter().take(size(20, 1)) {
        let bytes = (n.bits() as usize).div_ceil(8) + 1;
        let top = n - &one;
        let fixed = [
            top.clone(),
            &top - &one,
            one.clone(),
            n >> 1usize,
            &pow2(64) - &one,
        ];
        for x in &fixed {
            for y in &fixed {
                let a = ModPolynomial::new(core::slice::from_ref(x), n);
                let b = ModPolynomial::new(core::slice::from_ref(y), n);
                let want = ModPolynomial::new(&[&(x * y) % n], n);
                assert_eq!(&a * &b, want, "n = {n}");
            }
        }
        // Any integer, and those just below and above multiples of the modulus.
        let mut xs: Vec<Number> = (0..size(100, 4))
            .map(|_| number(&mut s, 3 * bytes + 4))
            .collect();
        xs.extend(hard_dividends(&mut s, n));
        for x in xs {
            let want = x.rem_euclid(n);
            let p = ModPolynomial::new(&[x.clone(), Number::from(1u8)], n);
            assert_eq!(p.coeff(0), want, "{x} mod {n}");
        }
        for len in [1usize, 3, 6].into_iter().take(size(3, 2)) {
            for round in 0..size(6, 1) {
                let make = |s: &mut u64| -> Vec<Number> {
                    (0..len)
                        .map(|_| {
                            if round == 0 {
                                top.clone()
                            } else {
                                number(s, bytes)
                            }
                        })
                        .collect()
                };
                let a = ModPolynomial::new(&make(&mut s), n);
                let b = ModPolynomial::new(&make(&mut s), n);
                let want = oracle_mod(&oracle_mul(&a.coeffs(), &b.coeffs()), n);
                assert_eq!((&a * &b).coeffs(), want, "n = {n}, {len} by {len}");
            }
        }
    }
}
