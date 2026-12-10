//! The schoolbook kernels of products, squares and Montgomery's reduction against a reference of
//! one limb product at a time, at every length up to the ones the unrolled steps and the limbs
//! left over from them take; on `x86_64` each set of kernels by itself too (the portable code,
//! those of BMI2, those of BMI2 and ADX), where the CPU has it.

use a::math::numbers::kernels_testing as k;

use super::common::*;

/// `r += x y`, a limb product at a time: the limb that carries out.
fn ref_addmul_1(r: &mut [u64], x: &[u64], y: u64) -> u64 {
    let mut carry = 0u64;
    for (ri, &xi) in r.iter_mut().zip(x) {
        let p = u128::from(xi) * u128::from(y) + u128::from(*ri) + u128::from(carry);
        *ri = p as u64;
        carry = (p >> 64) as u64;
    }
    carry
}

/// `x y`, by rows.
fn ref_mul(x: &[u64], y: &[u64]) -> Vec<u64> {
    let mut r = vec![0u64; x.len() + y.len()];
    for (j, &yj) in y.iter().enumerate() {
        r[j + x.len()] = ref_addmul_1(&mut r[j..j + x.len()], x, yj);
    }
    r
}

/// REDC of `u` by the odd `m`, a limb of the quotient a row: `(u + q m) / B^n` in `n` limbs and
/// the carry out of them, which no order of the rows changes.
fn ref_redc(u: &[u64], m: &[u64]) -> (Vec<u64>, bool) {
    let n = m.len();
    // `-1/m mod B`, by Newton's steps from `m`, right to three bits.
    let mut inv = m[0];
    for _ in 0..6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(inv)));
    }
    let minv = inv.wrapping_neg();
    let mut t = u.to_vec();
    t.push(0);
    for j in 0..n {
        let q = t[j].wrapping_mul(minv);
        let mut carry = ref_addmul_1(&mut t[j..j + n], m, q);
        for limb in &mut t[j + n..] {
            let (s, c) = limb.overflowing_add(carry);
            *limb = s;
            carry = u64::from(c);
        }
        assert_eq!(t[j], 0);
    }
    (t[n..2 * n].to_vec(), t[2 * n] != 0)
}

/// Operands of `n` limbs: random ones, and the ones that make every carry (all bits set), none
/// (zero, one), and a carry that runs the length of a row.
fn operands(state: &mut u64, n: usize) -> Vec<Vec<u64>> {
    let mut v = vec![vec![u64::MAX; n], vec![0; n]];
    let mut one = vec![0; n];
    one[0] = 1;
    v.push(one);
    let mut top = vec![0; n];
    top[n - 1] = 1 << 63;
    v.push(top);
    let mut edge = vec![u64::MAX; n];
    edge[0] = 1;
    v.push(edge);
    for _ in 0..size(4, 1) {
        v.push((0..n).map(|_| xorshift(state)).collect());
        // Limbs of long runs of ones and zeros.
        v.push(
            (0..n)
                .map(|_| match xorshift(state) % 4 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 1,
                    _ => xorshift(state),
                })
                .collect(),
        );
    }
    v
}

/// The sets of kernels of the target that this CPU has, besides the ones it runs.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
const SETS: [u8; 3] = [0, 1, 2];

#[test]
fn rows_against_the_reference() {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    for n in 1..=size(41, 9) {
        for x in operands(&mut state, n) {
            for y in [0, 1, u64::MAX, 1 << 63, xorshift(&mut state)] {
                let base: Vec<u64> = operands(&mut state, n).pop().unwrap();
                for start in [base, vec![u64::MAX; n], vec![0; n]] {
                    let mut want = start.clone();
                    let carry = ref_addmul_1(&mut want, &x, y);
                    let mut r = start.clone();
                    assert_eq!(k::addmul_1(&mut r, &x, y), carry, "addmul_1 n={n}");
                    assert_eq!(r, want, "addmul_1 n={n}");
                    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
                    for set in SETS {
                        let mut r = start.clone();
                        if let Some(c) = k::sets::addmul_1(set, &mut r, &x, y) {
                            assert_eq!(c, carry, "addmul_1 set={set} n={n}");
                            assert_eq!(r, want, "addmul_1 set={set} n={n}");
                        }
                    }
                }
                let mut want = vec![0; n];
                let carry = ref_addmul_1(&mut want, &x, y);
                let mut r = vec![0x5555_5555_5555_5555; n];
                assert_eq!(k::mul_1(&mut r, &x, y), carry, "mul_1 n={n}");
                assert_eq!(r, want, "mul_1 n={n}");
                #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
                for set in SETS {
                    let mut r = vec![0x5555_5555_5555_5555; n];
                    if let Some(c) = k::sets::mul_1(set, &mut r, &x, y) {
                        assert_eq!(c, carry, "mul_1 set={set} n={n}");
                        assert_eq!(r, want, "mul_1 set={set} n={n}");
                    }
                }
            }
        }
    }
}

#[test]
fn products_against_the_reference() {
    let mut state = 0xD1B5_4A32_D192_ED03;
    for nx in 1..=size(34, 7) {
        for ny in 1..=nx {
            // Every pair of lengths with the edge operands, fewer random ones where both are long.
            let xs = operands(&mut state, nx);
            let ys = operands(&mut state, ny);
            let take = if ny > 12 && ny % 5 != 0 { 2 } else { ys.len() };
            for x in &xs {
                for y in ys.iter().rev().take(take) {
                    let want = ref_mul(x, y);
                    let mut r = vec![0xAAAA_AAAA_AAAA_AAAA; nx + ny];
                    k::mul_basecase(&mut r, x, y);
                    assert_eq!(r, want, "mul nx={nx} ny={ny}");
                    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
                    for set in SETS {
                        let mut r = vec![0xAAAA_AAAA_AAAA_AAAA; nx + ny];
                        if k::sets::mul_basecase(set, &mut r, x, y) {
                            assert_eq!(r, want, "mul set={set} nx={nx} ny={ny}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn squares_against_the_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for n in 1..=size(70, 9) {
        for x in operands(&mut state, n) {
            let want = ref_mul(&x, &x);
            let mut r = vec![0xAAAA_AAAA_AAAA_AAAA; 2 * n];
            k::sqr_basecase(&mut r, &x);
            assert_eq!(r, want, "sqr n={n}");
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
            if n >= 2 {
                for set in SETS {
                    let mut r = vec![0xAAAA_AAAA_AAAA_AAAA; 2 * n];
                    if k::sets::sqr_basecase(set, &mut r, &x) {
                        assert_eq!(r, want, "sqr set={set} n={n}");
                    }
                }
            }
        }
    }
}

#[test]
fn reductions_against_the_reference() {
    let mut state = 0x94D0_49BB_1331_11EB;
    for n in 1..=size(40, 7) {
        for mut m in operands(&mut state, n) {
            m[0] |= 1;
            if m[n - 1] == 0 {
                m[n - 1] = 1;
            }
            // `u` below `B^n m`: a product of `m - 1` and a number of `n` limbs, and smaller ones.
            let mut less = m.clone();
            less[0] -= 1;
            let mut us = vec![vec![0; 2 * n]];
            for a in operands(&mut state, n) {
                us.push(ref_mul(&less, &a));
                let mut low = vec![0; 2 * n];
                low[..n].copy_from_slice(&a);
                us.push(low);
            }
            for u in us {
                let (want, over) = ref_redc(&u, &m);
                let mut r = vec![0x3333_3333_3333_3333; n];
                let mut t = u.clone();
                assert_eq!(k::redc(&mut r, &mut t, &m), over, "redc n={n}");
                assert_eq!(r, want, "redc n={n}");
                #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
                {
                    // The rows by themselves: both sets leave the same limbs, the carries of
                    // the rows below and the high half above.
                    let mut inv = m[0];
                    for _ in 0..6 {
                        inv = inv.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(inv)));
                    }
                    let mut t0 = u.clone();
                    assert!(k::sets::redc_rows(0, &mut t0, &m, inv.wrapping_neg()));
                    let mut t2 = u.clone();
                    if k::sets::redc_rows(2, &mut t2, &m, inv.wrapping_neg()) {
                        assert_eq!(t2, t0, "redc rows n={n}");
                    }
                }
            }
        }
    }
}

/// The sets run where the CPU has their instructions, and only there (never under
/// `--cfg a_baseline`, where every run-time check reports them absent).
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
#[test]
fn sets_follow_the_cpu() {
    let bmi2 = !cfg!(a_baseline) && std::arch::is_x86_feature_detected!("bmi2");
    let adx = bmi2 && std::arch::is_x86_feature_detected!("adx");
    let x = [3u64, 5, 7, 11, 13];
    for (set, has) in [(0, true), (1, bmi2), (2, adx), (3, false)] {
        let mut r = [1u64; 5];
        assert_eq!(k::sets::addmul_1(set, &mut r, &x, 2).is_some(), has);
        assert_eq!(k::sets::mul_1(set, &mut r, &x, 2).is_some(), has);
        let mut p = [0u64; 10];
        assert_eq!(k::sets::mul_basecase(set, &mut p, &x, &x), has);
        assert_eq!(k::sets::sqr_basecase(set, &mut p, &x), has);
        assert_eq!(
            k::sets::redc_rows(set, &mut p, &x, 1),
            has && set != 1,
            "set {set}"
        );
    }
    println!("sets: bmi2={bmi2} adx={adx}");
}
