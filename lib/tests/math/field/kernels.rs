// The kernels of the prime fields' arithmetic (the x86-64 assembly: Montgomery's products with
// BMI2 and ADX, the double-width values of the lazy reductions, the sums and differences) against
// the portable code they stand in for and against `Number`, on seeded and edge operands, for every
// number of limbs a kernel has. Where a kernel does not run (another target, a CPU without the
// instructions, `--cfg a_baseline`), the portable code is checked against `Number` alone.

use a::math::field::kernels_testing as k;
use a::math::numbers::{ByteOrder, Number};

/// A seeded generator (SplitMix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Limbs that are random, or all zeros or all ones in runs, which carry furthest.
    fn limbs(&mut self, n: usize) -> Vec<u64> {
        let kind = self.next() % 4;
        (0..n)
            .map(|_| match (kind, self.next() % 3) {
                (0, _) | (1, 0) => self.next(),
                (1, 1) | (2, 0) => 0,
                (1, _) | (2, 1) => u64::MAX,
                (2, _) => self.next(),
                _ => [0, 1, u64::MAX, u64::MAX - 1, 1 << 63][(self.next() % 5) as usize],
            })
            .collect()
    }
}

fn number(l: &[u64]) -> Number {
    let bytes: Vec<u8> = l.iter().flat_map(|x| x.to_le_bytes()).collect();
    Number::new(bytes, ByteOrder::LittleEndian)
}

fn limbs(x: &Number, n: usize) -> Vec<u64> {
    assert_eq!(x.byte_order, ByteOrder::LittleEndian);
    let mut bytes = x.value.clone();
    assert!(
        bytes.len() <= 8 * n || bytes[8 * n..].iter().all(|&b| b == 0),
        "more than {n} limbs"
    );
    bytes.resize(8 * n, 0);
    bytes
        .chunks(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// `-1 / m mod 2^64` for an odd `m`.
fn minv(m: u64) -> u64 {
    let mut x = m;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(x)));
    }
    x.wrapping_neg()
}

/// `x mod m`, in `n` limbs.
fn reduced(x: &[u64], m: &[u64]) -> Vec<u64> {
    limbs(&number(x).rem_euclid(&number(m)), m.len())
}

/// `1 / 2^(64 n) mod m`.
fn r_inverse(m: &[u64]) -> Number {
    let r = Number::new(vec![1], ByteOrder::LittleEndian) << (64 * m.len());
    r.mod_inverse(&number(m)).expect("m is odd")
}

const P256: [u64; 4] = [u64::MAX, 0xffff_ffff, 0, 0xffff_ffff_0000_0001];
const P384: [u64; 6] = [
    0xffff_ffff,
    0xffff_ffff_0000_0000,
    u64::MAX - 1,
    u64::MAX,
    u64::MAX,
    u64::MAX,
];
const BN254: [u64; 4] = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];
const BLS12_381: [u64; 6] = [
    0xb9fe_ffff_ffff_aaab,
    0x1eab_fffe_b153_ffff,
    0x6730_d2a0_f6b0_f624,
    0x6477_4b84_f385_12bf,
    0x4b1b_a7b6_434b_acd7,
    0x1a01_11ea_397f_e69a,
];

/// Odd moduli of `n` limbs with `spare` clear bits at the top, at least and at most: the named
/// primes of that shape, the largest and the smallest such values, and seeded ones.
fn moduli(rng: &mut Rng, n: usize, spare: u32) -> Vec<Vec<u64>> {
    let top = u64::MAX >> spare;
    let mut all = Vec::new();
    // The largest, and the smallest with its top limb's highest allowed bit set.
    let mut m = vec![u64::MAX; n];
    m[n - 1] = top;
    all.push(m);
    let mut m = vec![0; n];
    m[0] = 1;
    m[n - 1] = top ^ (top >> 1);
    all.push(m);
    for _ in 0..6 {
        let mut m = rng.limbs(n);
        m[0] |= 1;
        m[n - 1] = (m[n - 1] & top) | (top ^ (top >> 1));
        all.push(m);
    }
    match (n, spare) {
        (4, 0) => all.push(P256.to_vec()),
        (6, 0) => all.push(P384.to_vec()),
        (4, 1 | 2) => all.push(BN254.to_vec()),
        (6, 1 | 2) => all.push(BLS12_381.to_vec()),
        _ => {}
    }
    all
}

/// Operands below `bound`: its neighbours, 0, 1 and seeded values.
fn operands(rng: &mut Rng, bound: &[u64], count: usize) -> Vec<Vec<u64>> {
    let n = bound.len();
    let b = number(bound);
    let one = Number::new(vec![1], ByteOrder::LittleEndian);
    let mut all = vec![
        vec![0; n],
        limbs(&one, n),
        limbs(&(&b - &one), n),
        limbs(&(&b >> 1usize), n),
    ];
    for _ in 0..count {
        all.push(reduced(&rng.limbs(n), bound));
    }
    all
}

#[test]
fn baseline_builds_run_no_product_kernel() {
    // Shown with `--nocapture`: which of the comparisons below have a kernel to compare.
    println!(
        "field kernels: BMI2 and ADX products {}, x86-64 sums {}",
        k::adx(),
        k::mont_sum(&BN254, &BN254, &BN254, false).is_some()
    );
    if cfg!(a_baseline) {
        assert!(!k::adx());
        assert!(k::mont_mul(&BN254, &BN254, &BN254, minv(BN254[0]), true).is_none());
        assert!(k::mul_wide(&BN254, &BN254).is_none());
    }
}

#[test]
fn montgomery_products_match_the_rows_and_numbers() {
    let mut rng = Rng(0x5eed_0001);
    for n in 4..=9 {
        // The kernels without the limb above the rows take a spare bit; the others any modulus.
        for (nc, spare) in [(true, 1), (true, 2), (false, 0), (false, 1)] {
            if nc && n > 6 {
                continue;
            }
            for m in moduli(&mut rng, n, spare) {
                let inv = minv(m[0]);
                let ri = r_inverse(&m);
                let mn = number(&m);
                let xs = operands(&mut rng, &m, 6);
                for a in &xs {
                    for b in &xs {
                        let want = limbs(&(&(&number(a) * &number(b)) * &ri).rem_euclid(&mn), n);
                        assert_eq!(
                            k::mont_mul_portable(a, b, &m, inv),
                            want,
                            "rows, n {n}, m {m:x?}, a {a:x?}, b {b:x?}"
                        );
                        if let Some(got) = k::mont_mul(a, b, &m, inv, nc) {
                            assert_eq!(
                                got, want,
                                "kernel, n {n}, nc {nc}, m {m:x?}, a {a:x?}, b {b:x?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn montgomery_products_of_unreduced_factors() {
    // With two spare bits the kernels without the limb above the rows take factors below `2 m`
    // (the lazy squares of `F_p²`).
    let mut rng = Rng(0x5eed_0002);
    for n in 4..=6 {
        for m in moduli(&mut rng, n, 2) {
            let inv = minv(m[0]);
            let ri = r_inverse(&m);
            let mn = number(&m);
            let twice = limbs(&(&mn << 1usize), n);
            let xs = operands(&mut rng, &twice, 8);
            for a in &xs {
                for b in &xs {
                    let want = limbs(&(&(&number(a) * &number(b)) * &ri).rem_euclid(&mn), n);
                    assert_eq!(
                        k::mont_mul_portable(a, b, &m, inv),
                        want,
                        "rows, n {n}, m {m:x?}, a {a:x?}, b {b:x?}"
                    );
                    if let Some(got) = k::mont_mul(a, b, &m, inv, true) {
                        assert_eq!(got, want, "kernel, n {n}, m {m:x?}, a {a:x?}, b {b:x?}");
                    }
                }
            }
        }
    }
}

#[test]
fn double_width_products_and_reductions() {
    let mut rng = Rng(0x5eed_0003);
    for n in [4, 6] {
        // Products of any limbs.
        let mut xs: Vec<Vec<u64>> = (0..24).map(|_| rng.limbs(n)).collect();
        xs.push(vec![u64::MAX; n]);
        xs.push(vec![0; n]);
        for a in &xs {
            for b in &xs {
                let want = limbs(&(&number(a) * &number(b)), 2 * n);
                if let Some(got) = k::mul_wide(a, b) {
                    assert_eq!(got, want, "product, n {n}, a {a:x?}, b {b:x?}");
                }
            }
        }
        // Reductions of products and of the largest values below `m R`.
        for m in moduli(&mut rng, n, 1) {
            let inv = minv(m[0]);
            let ri = r_inverse(&m);
            let mn = number(&m);
            let mr = &mn << (64 * n);
            let one = Number::new(vec![1], ByteOrder::LittleEndian);
            let mut ts = vec![
                vec![0; 2 * n],
                limbs(&(&mr - &one), 2 * n),
                limbs(&(&mr - &mn), 2 * n),
                limbs(&(&mr >> 1usize), 2 * n),
            ];
            let xs = operands(&mut rng, &m, 4);
            for a in &xs {
                for b in &xs {
                    ts.push(limbs(&(&number(a) * &number(b)), 2 * n));
                }
            }
            for _ in 0..16 {
                ts.push(limbs(&number(&rng.limbs(2 * n)).rem_euclid(&mr), 2 * n));
            }
            for t in &ts {
                let want = limbs(&(&number(t) * &ri).rem_euclid(&mn), n);
                if let Some(got) = k::redc_wide(t, &m, inv) {
                    assert_eq!(got, want, "reduction, n {n}, m {m:x?}, t {t:x?}");
                }
            }
        }
    }
}

#[test]
fn double_width_sums_and_differences() {
    let mut rng = Rng(0x5eed_0004);
    for n in [4, 6] {
        let w = 2 * n;
        let wrap = Number::new(vec![1], ByteOrder::LittleEndian) << (64 * w);
        for round in 0..200 {
            let (a, b) = match round {
                0 => (vec![u64::MAX; w], vec![u64::MAX; w]),
                1 => (vec![0; w], vec![u64::MAX; w]),
                2 => (vec![0; w], {
                    let mut b = vec![0; w];
                    b[0] = 1;
                    b
                }),
                _ => (rng.limbs(w), rng.limbs(w)),
            };
            let (an, bn) = (number(&a), number(&b));
            // The sum and the difference wrap as the limbs do.
            if let Some(got) = k::wide(&a, &b, false, None) {
                assert_eq!(
                    got,
                    limbs(&(&an + &bn).rem_euclid(&wrap), w),
                    "{a:x?} + {b:x?}"
                );
            }
            if let Some(got) = k::wide(&a, &b, true, None) {
                assert_eq!(
                    got,
                    limbs(&(&an - &bn).rem_euclid(&wrap), w),
                    "{a:x?} - {b:x?}"
                );
            }
        }
        // Modulo `m R`, for operands below it.
        for m in moduli(&mut rng, n, 1) {
            let mr = &number(&m) << (64 * n);
            let bound = limbs(&mr, w);
            let xs = operands(&mut rng, &bound, 8);
            for a in &xs {
                for b in &xs {
                    let want = limbs(&(&number(a) - &number(b)).rem_euclid(&mr), w);
                    if let Some(got) = k::wide(a, b, true, Some(&m)) {
                        assert_eq!(got, want, "m {m:x?}, {a:x?} - {b:x?}");
                    }
                }
            }
        }
    }
}

#[test]
fn modular_sums_and_differences_match_the_portable_code() {
    let mut rng = Rng(0x5eed_0005);
    for n in 4..=9 {
        for spare in [0, 1, 2] {
            for m in moduli(&mut rng, n, spare) {
                let mn = number(&m);
                let xs = operands(&mut rng, &m, 8);
                for a in &xs {
                    for b in &xs {
                        for sub in [false, true] {
                            let (an, bn) = (number(a), number(b));
                            let exact = if sub { &an - &bn } else { &an + &bn };
                            let want = limbs(&exact.rem_euclid(&mn), n);
                            assert_eq!(
                                k::mont_sum_portable(a, b, &m, sub),
                                want,
                                "portable, sub {sub}, m {m:x?}, a {a:x?}, b {b:x?}"
                            );
                            if let Some(got) = k::mont_sum(a, b, &m, sub) {
                                assert_eq!(
                                    got, want,
                                    "kernel, sub {sub}, m {m:x?}, a {a:x?}, b {b:x?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sums_modulo_primes_below_a_power_of_two_match_the_portable_code() {
    // Any limbs are an element; the kernels give the portable code's limbs, not only its residue.
    let mut rng = Rng(0x5eed_0006);
    for n in [4, 6, 9] {
        for f in [
            1,
            2,
            38,
            (1 << 32) + 977,
            0x1000_003d1,
            (1 << 62) - 1,
            (1 << 61) + 12345,
        ] {
            let mut xs: Vec<Vec<u64>> = (0..40).map(|_| rng.limbs(n)).collect();
            xs.push(vec![0; n]);
            xs.push(vec![u64::MAX; n]);
            let mut one = vec![0; n];
            one[0] = 1;
            xs.push(one);
            let mut low = vec![u64::MAX; n];
            low[0] = f - 1;
            xs.push(low);
            let mut high = vec![u64::MAX; n];
            high[0] = u64::MAX - f;
            xs.push(high);
            // The prime's value of `f`: `2^(64 n) - f` stands for zero.
            let p = (Number::new(vec![1], ByteOrder::LittleEndian) << (64 * n))
                - Number::new(f.to_le_bytes().to_vec(), ByteOrder::LittleEndian);
            for a in &xs {
                for b in &xs {
                    for sub in [false, true] {
                        let want = k::pseudo_sum_portable(a, b, f, sub);
                        let (an, bn) = (number(a), number(b));
                        let exact = if sub { &an - &bn } else { &an + &bn };
                        assert_eq!(
                            number(&want).rem_euclid(&p),
                            exact.rem_euclid(&p),
                            "portable, sub {sub}, f {f:x}, a {a:x?}, b {b:x?}"
                        );
                        if let Some(got) = k::pseudo_sum(a, b, f, sub) {
                            assert_eq!(got, want, "kernel, sub {sub}, f {f:x}, a {a:x?}, b {b:x?}");
                        }
                    }
                }
            }
        }
    }
}
