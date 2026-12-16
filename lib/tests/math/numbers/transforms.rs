//! The products by number-theoretic transforms, taken at every length of transform from `2^5` to
//! `2^17` points by each of their configurations, whatever the lengths from which the
//! multiplication takes them on the target, against a reference by Karatsuba's method over the
//! schoolbook kernels; the operations of each set of lanes against the arithmetic they are
//! defined by, and the passes of each set against a convolution term by term and against each
//! other. On `x86_64` the passes run on the lanes of AVX2 where the CPU has it, and on the
//! portable ones under `RUSTFLAGS="--cfg a_baseline"`.

use a::math::numbers::kernels_testing::{self as k, transforms as t};

use super::common::*;

// The reference

/// `a + b`, a limb longer than the longer of them.
fn sum(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut r = Vec::with_capacity(a.len() + 1);
    let mut carry = false;
    for (i, &x) in a.iter().enumerate() {
        let (s, c1) = x.overflowing_add(b.get(i).copied().unwrap_or(0));
        let (s, c2) = s.overflowing_add(u64::from(carry));
        r.push(s);
        carry = c1 | c2;
    }
    r.push(u64::from(carry));
    r
}

/// `r += v`, for a sum that fits `r`: the limbs of `v` past it are zero.
fn add_into(r: &mut [u64], v: &[u64]) {
    let mut carry = false;
    for (i, x) in r.iter_mut().enumerate() {
        let (s, c1) = x.overflowing_add(v.get(i).copied().unwrap_or(0));
        let (s, c2) = s.overflowing_add(u64::from(carry));
        *x = s;
        carry = c1 | c2;
    }
    assert!(!carry && v.iter().skip(r.len()).all(|&x| x == 0));
}

/// `r -= v`, for `r >= v`.
fn sub_from(r: &mut [u64], v: &[u64]) {
    let mut borrow = false;
    for (i, x) in r.iter_mut().enumerate() {
        let (d, b1) = x.overflowing_sub(v.get(i).copied().unwrap_or(0));
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        *x = d;
        borrow = b1 | b2;
    }
    assert!(!borrow && v.iter().skip(r.len()).all(|&x| x == 0));
}

/// `x y` in `x.len() + y.len()` limbs, for operands that are not empty, without the transforms:
/// the schoolbook kernel for a short operand, the longer operand a piece of the shorter one's
/// length at a time when it is much longer, and Karatsuba's three products of halves otherwise.
fn ref_mul(x: &[u64], y: &[u64]) -> Vec<u64> {
    let (x, y) = if x.len() >= y.len() { (x, y) } else { (y, x) };
    let (nx, ny) = (x.len(), y.len());
    let mut r = vec![0u64; nx + ny];
    let h = nx.div_ceil(2);
    if ny <= 32 {
        k::mul_basecase(&mut r, x, y);
    } else if ny <= h {
        for (i, piece) in x.chunks(ny).enumerate() {
            add_into(&mut r[i * ny..], &ref_mul(piece, y));
        }
    } else {
        let ((x0, x1), (y0, y1)) = (x.split_at(h), y.split_at(h));
        let (z0, z2) = (ref_mul(x0, y0), ref_mul(x1, y1));
        let mut z1 = ref_mul(&sum(x0, x1), &sum(y0, y1));
        sub_from(&mut z1, &z0);
        sub_from(&mut z1, &z2);
        r[..2 * h].copy_from_slice(&z0);
        r[2 * h..].copy_from_slice(&z2);
        add_into(&mut r[h..], &z1);
    }
    r
}

/// Primes below 2^62 for [`residues`].
const CHECK_PRIMES: [u64; 3] = [(1 << 61) - 1, 0x3FFF_FFFF_FFFF_FFC3, 0x1FFF_FFFF_FFFF_FFE7];

/// The limbs `x` modulo each of [`CHECK_PRIMES`].
fn residues(x: &[u64]) -> [u64; 3] {
    CHECK_PRIMES.map(|p| {
        x.iter().rev().fold(0u64, |r, &limb| {
            (((u128::from(r) << 64) | u128::from(limb)) % u128::from(p)) as u64
        })
    })
}

/// Checks that `r` is `x y`: against [`ref_mul`] when `exact`, and by the residues modulo three
/// primes otherwise.
fn assert_product(r: &[u64], x: &[u64], y: &[u64], exact: bool, what: &dyn Fn() -> String) {
    if exact {
        assert!(r == ref_mul(x, y).as_slice(), "{}", what());
        return;
    }
    let (rx, ry, rr) = (residues(x), residues(y), residues(r));
    for i in 0..3 {
        let p = u128::from(CHECK_PRIMES[i]);
        let want = (u128::from(rx[i]) * u128::from(ry[i]) % p) as u64;
        assert_eq!(rr[i], want, "{}: modulo {p}", what());
    }
}

// Operands

/// The kinds of operands: random limbs, all bits set (the largest coefficients), one limb set
/// among zeros, and zero.
const KINDS: [&str; 4] = ["random", "ones", "one limb", "zero"];

/// An operand of `n` limbs of the kind `kind` of [`KINDS`].
fn operand(state: &mut u64, n: usize, kind: usize) -> Vec<u64> {
    match kind {
        0 => (0..n).map(|_| xorshift(state)).collect(),
        1 => vec![u64::MAX; n],
        2 => {
            let mut v = vec![0; n];
            v[below(state, n)] = xorshift(state) | 1;
            v
        }
        _ => vec![0; n],
    }
}

/// The bits of a coefficient of each configuration.
const WIDTHS: [usize; t::CONFIGS] = [48, 56, 64, 72, 88, 104];

/// The primes of each configuration.
const PRIMES_OF: [usize; t::CONFIGS] = [4, 5, 5, 6, 7, 8];

// Products

#[test]
fn the_reference_agrees_with_the_schoolbook_kernel() {
    let mut state = 0x9E6C_63D0_676A_9A99;
    for (nx, ny) in [
        (33, 33),
        (65, 34),
        (100, 51),
        (131, 130),
        (300, 299),
        (700, 40),
    ] {
        let (x, y) = (operand(&mut state, nx, 0), operand(&mut state, ny, 0));
        let mut r = vec![0; nx + ny];
        k::mul_basecase(&mut r, &x, &y);
        assert_eq!(ref_mul(&x, &y), r, "{nx} by {ny} limbs");
        assert_eq!(ref_mul(&y, &x), r, "{ny} by {nx} limbs");
        let (x, y) = (vec![u64::MAX; nx], vec![u64::MAX; ny]);
        k::mul_basecase(&mut r, &x, &y);
        assert_eq!(ref_mul(&x, &y), r, "{nx} by {ny} limbs of ones");
    }
}

/// The limbs of the operands of the products of one length of transform: for `total` limbs that
/// fill the `2^k` coefficients of `w` bits, and `half` that fill half of them, the shapes are
/// balanced and full, balanced and just past half, a short operand with a long one, a random
/// cut of a random total, and a cut at each quarter of the coefficients.
fn shapes(state: &mut u64, k: u32, w: usize) -> Vec<(usize, usize)> {
    let total = ((w << k) / 64) - 2;
    let half = ((w << (k - 1)) / 64) + 3;
    let between = half + below(state, total - half + 1);
    let cut = between / 2 + below(state, between / 2 - 1);
    let short = 1 + below(state, 40.min(total / 4));
    let mut v = vec![
        (total - total / 2, total / 2),
        (half - half / 2, half / 2),
        (total - short, short),
        (cut.max(between - cut), cut.min(between - cut)),
    ];
    for quarter in 1..4 {
        // An operand that ends a few coefficients past a quarter of the transform.
        let nx = (quarter * (w << (k - 2))) / 64 + 1 + below(state, 2);
        if nx < total {
            v.push((nx.max(total - nx), nx.min(total - nx)));
        }
    }
    v
}

#[test]
fn products_by_every_configuration_at_every_length() {
    // Transforms of 2^5 to 2^17 points, of both parities of `k`, by each number of primes and
    // width of coefficients. Up to 2^14 points every product is checked limb by limb; beyond,
    // those of a short operand and the balanced product of every other configuration are, and
    // the others by their residues.
    let top = size(17, 6) as u32;
    let mut state = 0x243F_6A88_85A3_08D3;
    let mut done = [[0usize; 18]; t::CONFIGS];
    let mut skipped = 0;
    for (config, &w) in WIDTHS.iter().enumerate() {
        for kk in 5..=top {
            for (shape, (nx, ny)) in shapes(&mut state, kk, w).into_iter().enumerate() {
                let kinds: &[(usize, usize)] = if cfg!(miri) {
                    &[(0, 0)]
                } else if kk <= 11 {
                    &[(0, 0), (1, 1), (2, 0), (0, 2), (1, 0), (3, 0)]
                } else if kk <= 14 {
                    &[(0, 0), (1, 1), (2, 0)]
                } else if shape == 2 {
                    &[(0, 0), (1, 1)]
                } else if shape == 0 {
                    &[(0, 0)]
                } else {
                    &[(1, 0)]
                };
                for &(kx, ky) in kinds {
                    let (x, y) = (operand(&mut state, nx, kx), operand(&mut state, ny, ky));
                    let mut r = vec![0x5555_5555_5555_5555; nx + ny];
                    let Some(plan) = t::mul(Some(config), &mut r, &x, &y) else {
                        // Five primes are exact for coefficients of 64 bits only up to 2^14 of
                        // them in the shorter operand.
                        assert!(config == 2 && ny > 1 << 14, "config {config}: {nx} by {ny}");
                        skipped += 1;
                        continue;
                    };
                    assert_eq!(plan, (PRIMES_OF[config], w, kk), "{nx} by {ny} limbs");
                    let exact = kk <= 14 || shape == 2 || (shape == 0 && config % 2 == 1);
                    let what = || {
                        format!(
                            "{} by {} primes, 2^{kk} points: {nx} ({}) by {ny} ({}) limbs",
                            w, PRIMES_OF[config], KINDS[kx], KINDS[ky]
                        )
                    };
                    assert_product(&r, &x, &y, exact, &what);
                    done[config][kk as usize] += 1;
                }
            }
        }
    }
    for (config, row) in done.iter().enumerate() {
        for (kk, &products) in row.iter().enumerate().take(top as usize + 1).skip(5) {
            assert!(products >= 2, "config {config}, 2^{kk} points: {products}");
        }
    }
    println!(
        "products: avx2={}, {skipped} not exact for their primes",
        t::vector()
    );
}

#[test]
fn squares_by_every_configuration_at_every_length() {
    // A square takes one forward transform, of an operand that fills half the coefficients or
    // fewer: full, just past a quarter of them, and a random length between.
    let top = size(17, 6) as u32;
    let mut state = 0x1319_8A2E_0370_7344;
    for (config, &w) in WIDTHS.iter().enumerate() {
        for kk in 5..=top {
            let full = ((w << (kk - 1)) / 64) - 1;
            let low = ((w << (kk - 2)) / 64) + 2;
            for (shape, n) in [full, low, low + below(&mut state, full - low + 1)]
                .into_iter()
                .enumerate()
            {
                let kinds: &[usize] = if cfg!(miri) {
                    &[0]
                } else if kk <= 11 {
                    &[0, 1, 2, 3]
                } else if kk <= 14 {
                    &[0, 1]
                } else if shape == 0 {
                    &[0]
                } else {
                    &[1]
                };
                for &kind in kinds {
                    let x = operand(&mut state, n, kind);
                    let mut r = vec![0x5555_5555_5555_5555; 2 * n];
                    let Some(plan) = t::sqr(Some(config), &mut r, &x) else {
                        assert!(config == 2 && kk > 15, "config {config}: {n} limbs");
                        continue;
                    };
                    assert_eq!(plan, (PRIMES_OF[config], w, kk), "{n} limbs");
                    let exact = kk <= 14 || (shape == 0 && config % 2 == 0);
                    let what = || {
                        format!(
                            "{} by {} primes, 2^{kk} points: the square of {n} ({}) limbs",
                            w, PRIMES_OF[config], KINDS[kind]
                        )
                    };
                    assert_product(&r, &x, &x, exact, &what);
                    // The product of the operand by a copy of it takes two transforms.
                    let mut p = vec![0; 2 * n];
                    assert_eq!(t::mul(Some(config), &mut p, &x, &x), Some(plan));
                    assert!(p == r, "{}: as a product", what());
                }
            }
        }
    }
}

#[test]
fn products_by_the_plan_of_least_cost() {
    // The configuration and the length the multiplication would choose, for balanced and
    // unbalanced operands of 20 limbs to thousands, and squares.
    let mut state = 0xA409_3822_299F_31D0;
    let rounds = size(60, 2);
    for round in 0..rounds {
        let nx = 20 + below(&mut state, if round % 3 == 0 { 12_000 } else { 1500 });
        let ny = match round % 4 {
            0 => nx,
            1 => 1 + below(&mut state, nx),
            2 => 1 + below(&mut state, 1 + nx / 8),
            _ => nx - below(&mut state, 2.min(nx)),
        };
        let (kx, ky) = (below(&mut state, 3), below(&mut state, 3));
        let (x, y) = (operand(&mut state, nx, kx), operand(&mut state, ny, ky));
        let mut r = vec![0; nx + ny];
        let plan = t::mul(None, &mut r, &x, &y).expect("a product that fits the transforms");
        let what = || format!("{nx} by {ny} limbs by {plan:?}");
        assert_product(&r, &x, &y, true, &what);
        let mut s = vec![0; 2 * ny];
        let plan = t::sqr(None, &mut s, &y).expect("a square that fits the transforms");
        let what = || format!("the square of {ny} limbs by {plan:?}");
        assert_product(&s, &y, &y, true, &what);
    }
}

#[test]
fn products_on_lanes_of_f64_by_every_cut_at_every_length() {
    // Every cut at every length of transform from 16 points to 2^14, the operands filling the
    // transform to its last coefficient, to one past the half, and anywhere between; squares
    // too. Nothing runs where the CPU lacks the lanes.
    let mut state = 0x3C6E_F372_FE94_F82B;
    let widths = [64usize, 88, 112];
    assert_eq!(widths.len(), t::CUTS);
    for (cut, &w) in widths.iter().enumerate() {
        for k in 4..=size(14, 9) {
            let l = 1usize << k;
            // The most limbs whose coefficients fit the transform, and fewer.
            let most = l * w / 64;
            let totals = [
                most,
                most - 1,
                most / 2 + 2,
                most / 2 + 2 + below(&mut state, most / 2 - 1),
            ];
            for (i, &total) in totals.iter().enumerate() {
                if total < 2 {
                    continue;
                }
                let ny = match i % 3 {
                    0 => total / 2,
                    1 => 1 + below(&mut state, total / 2),
                    _ => 1,
                };
                let nx = total - ny;
                for kinds in [(0, 0), (1, 1), (0, 1), (2, 0), (3, 0)] {
                    let (x, y) = (
                        operand(&mut state, nx, kinds.0),
                        operand(&mut state, ny, kinds.1),
                    );
                    let mut r = vec![u64::MAX; nx + ny];
                    let Some(plan) = t::mul_f64(Some(cut), &mut r, &x, &y) else {
                        return;
                    };
                    let what = || format!("{nx} by {ny} limbs by {plan:?}, {kinds:?}");
                    assert_product(&r, &x, &y, k <= 11, &what);
                }
                let n = total / 2;
                for kind in 0..3 {
                    let x = operand(&mut state, n, kind);
                    let mut r = vec![u64::MAX; 2 * n];
                    let plan = t::mul_f64(Some(cut), &mut r, &x, &[]).expect("a square");
                    let what = || format!("the square of {n} limbs by {plan:?}, kind {kind}");
                    assert_product(&r, &x, &x, k <= 11, &what);
                }
            }
        }
    }
}

#[test]
fn products_on_lanes_of_f64_by_three_quarters_of_a_transform() {
    // The products whose coefficients are past half of the `2^k` points and within three
    // quarters of them take transforms of the three quarters: every cut, both parities of `k`,
    // the operands that fill them and shorter ones.
    let mut state = 0x94D0_49BB_1331_11EB;
    let widths = [64usize, 88, 112];
    for (cut, &w) in widths.iter().enumerate() {
        for k in 6..=size(15, 10) {
            let (half, short) = ((1usize << (k - 1)) * w / 64, (3usize << (k - 2)) * w / 64);
            let totals = [
                short,
                short - 1,
                half + 2,
                half + 2 + below(&mut state, short - half - 2),
            ];
            for (i, &total) in totals.iter().enumerate() {
                let ny = match i % 3 {
                    0 => total / 2,
                    1 => 1 + below(&mut state, total / 2),
                    _ => 1,
                };
                let nx = total - ny;
                for kinds in [(0, 0), (1, 1), (0, 1), (2, 0), (3, 0)] {
                    let (x, y) = (
                        operand(&mut state, nx, kinds.0),
                        operand(&mut state, ny, kinds.1),
                    );
                    let mut r = vec![u64::MAX; nx + ny];
                    let Some(plan) = t::mul_f64(Some(cut), &mut r, &x, &y) else {
                        return;
                    };
                    let what = || format!("{nx} by {ny} limbs by {plan:?}, {kinds:?}");
                    assert_eq!((plan.2, plan.3), (k as u32, true), "{}", what());
                    assert_product(&r, &x, &y, k <= 11, &what);
                }
                let n = total / 2;
                for kind in 0..3 {
                    let x = operand(&mut state, n, kind);
                    let mut r = vec![u64::MAX; 2 * n];
                    let plan = t::mul_f64(Some(cut), &mut r, &x, &[]).expect("a square");
                    let what = || format!("the square of {n} limbs by {plan:?}, kind {kind}");
                    assert_eq!((plan.2, plan.3), (k as u32, true), "{}", what());
                    assert_product(&r, &x, &x, k <= 11, &what);
                }
            }
        }
    }
}

#[test]
fn products_on_lanes_of_f64_by_the_cut_of_least_cost() {
    let mut state = 0x5851_F42D_4C95_7F2D;
    for round in 0..size(60, 2) {
        let nx = 1 + below(&mut state, if round % 3 == 0 { 12_000 } else { 1500 });
        let ny = match round % 4 {
            0 => nx,
            1 => 1 + below(&mut state, nx),
            2 => 1 + below(&mut state, 1 + nx / 8),
            _ => nx - below(&mut state, 2.min(nx)),
        };
        let (kx, ky) = (below(&mut state, 3), below(&mut state, 3));
        let (x, y) = (operand(&mut state, nx, kx), operand(&mut state, ny, ky));
        let mut r = vec![u64::MAX; nx + ny];
        let Some(plan) = t::mul_f64(None, &mut r, &x, &y) else {
            return;
        };
        let what = || format!("{nx} by {ny} limbs by {plan:?}");
        assert_product(&r, &x, &y, true, &what);
        let mut s = vec![u64::MAX; 2 * ny];
        let plan = t::mul_f64(None, &mut s, &y, &[]).expect("a square");
        let what = || format!("the square of {ny} limbs by {plan:?}");
        assert_product(&s, &y, &y, true, &what);
    }
}

/// A product and a square on the lanes of `f64` by the cut `cut` whose operands fill transforms
/// of `2^k` points, against the residues of the reference; nothing where the CPU lacks the lanes.
fn long_products_on_lanes_of_f64(state: &mut u64, cut: usize, w: usize, k: u32) {
    let most = (1usize << k) * w / 64;
    for (nx, ny) in [(most / 2, most / 2), (most - most / 8, most / 8)] {
        let (x, y) = (operand(state, nx, 0), operand(state, ny, 1));
        let mut r = vec![u64::MAX; nx + ny];
        let Some(plan) = t::mul_f64(Some(cut), &mut r, &x, &y) else {
            return;
        };
        assert_eq!(plan.2, k, "{nx} by {ny} limbs by {plan:?}");
        let what = || format!("{nx} by {ny} limbs by {plan:?}");
        assert_product(&r, &x, &y, false, &what);
    }
    let n = most / 2;
    let x = operand(state, n, 0);
    let mut r = vec![u64::MAX; 2 * n];
    let plan = t::mul_f64(Some(cut), &mut r, &x, &[]).expect("a square");
    assert_eq!(plan.2, k, "the square of {n} limbs by {plan:?}");
    let what = || format!("the square of {n} limbs by {plan:?}");
    assert_product(&r, &x, &x, false, &what);
}

#[test]
fn products_on_lanes_of_f64_past_the_transforms_of_the_other_lanes() {
    // Transforms of 2^22 points by the two cuts that reach them, the shorter operand of the
    // balanced products past the 2^20 coefficients of the first cut: in a release build, as the
    // transforms of a debug one take minutes.
    if size(1, 0) == 0 || cfg!(debug_assertions) {
        return;
    }
    let mut state = 0x9E37_79B9_7F4A_7C15;
    long_products_on_lanes_of_f64(&mut state, 1, 88, 22);
    long_products_on_lanes_of_f64(&mut state, 2, 112, 22);
    // Three quarters of transforms long enough for whole levels before the blocks, of both
    // parities.
    for (cut, w) in [(0, 64usize), (1, 88), (2, 112)] {
        for k in [16u32, 17, 20] {
            let most = (3usize << (k - 2)) * w / 64;
            let (nx, ny) = (most - most / 3, most / 3);
            let (x, y) = (operand(&mut state, nx, 0), operand(&mut state, ny, 1));
            let mut r = vec![u64::MAX; nx + ny];
            let Some(plan) = t::mul_f64(Some(cut), &mut r, &x, &y) else {
                return;
            };
            let what = || format!("{nx} by {ny} limbs by {plan:?}");
            assert_eq!((plan.2, plan.3), (k, true), "{}", what());
            assert_product(&r, &x, &y, false, &what);
        }
    }
}

#[test]
#[ignore = "a gigabyte and more of working memory: run it with `cargo test --release --test math \
            -- --ignored numbers::transforms`"]
fn products_on_lanes_of_f64_by_the_longest_transforms() {
    let mut state = 0x7F4A_7C15_9E37_79B9;
    long_products_on_lanes_of_f64(&mut state, 1, 88, 23);
    long_products_on_lanes_of_f64(&mut state, 2, 112, 23);
    long_products_on_lanes_of_f64(&mut state, 2, 112, 24);
    // The buffer of a transform of 2^24 points by five primes is past what a thread keeps.
    let x = operand(&mut state, 1 << 23, 0);
    let mut r = vec![0; 1 << 24];
    if let Some(plan) = t::mul_f64(Some(2), &mut r, &x, &[]) {
        assert_eq!(plan.2, 24, "{plan:?}");
        assert_eq!(t::kept_f64(), Some(0));
    }
}

/// The points of the transforms of a plan: `2^k`, or three quarters of them.
fn points(plan: (usize, usize, u32, bool)) -> usize {
    if plan.3 {
        3 << (plan.2 - 2)
    } else {
        1 << plan.2
    }
}

#[test]
fn products_on_lanes_of_f64_keep_the_buffer_of_the_thread() {
    // A thread keeps the buffer of its last product: a longer product takes a longer one, a
    // shorter product the one that is there, and what an earlier product left in it changes
    // nothing of the next.
    let Some(before) = t::kept_f64() else {
        return;
    };
    assert_eq!(before, 0, "before any product");
    let mut state = 0x3C6E_F372_FE94_F82B;
    let (short, long) = (size(2_000, 300), size(20_000, 1_200));
    let (x, y) = (operand(&mut state, short, 0), operand(&mut state, short, 1));
    let mut first = vec![u64::MAX; 2 * short];
    let plan = t::mul_f64(None, &mut first, &x, &y).expect("a product");
    let small = t::kept_f64().expect("the lanes of f64");
    assert!(
        small >= (plan.0 + 1) * points(plan),
        "{small} values by {plan:?}"
    );
    let (u, v) = (operand(&mut state, long, 2), operand(&mut state, long, 3));
    let mut wide = vec![u64::MAX; 2 * long];
    let plan = t::mul_f64(None, &mut wide, &u, &v).expect("a product");
    let large = t::kept_f64().expect("the lanes of f64");
    assert!(
        large > small && large >= (plan.0 + 1) * points(plan),
        "{large} values by {plan:?}"
    );
    // Each cut has its own length of buffer for the same operand, and none takes a shorter one.
    let mut most = large;
    let mut squares = Vec::new();
    for cut in 0..t::CUTS {
        let mut square = vec![0; 2 * long];
        t::mul_f64(Some(cut), &mut square, &u, &[]).expect("a square");
        let now = t::kept_f64().expect("the lanes of f64");
        assert!(
            now >= most,
            "the square by the cut {cut}: {now} after {most}"
        );
        most = now;
        squares.push(square);
    }
    for cut in 0..t::CUTS {
        let mut again = vec![0; 2 * short];
        t::mul_f64(Some(cut), &mut again, &x, &y).expect("a product");
        assert_eq!(t::kept_f64(), Some(most), "cut {cut}");
        assert_eq!(again, first, "cut {cut}");
    }
    for (cut, square) in squares.iter().enumerate() {
        let what = || format!("the square of {long} limbs by the cut {cut} in a kept buffer");
        assert_product(square, &u, &u, false, &what);
    }
    let what = || format!("{short} by {short} limbs in a new buffer");
    assert_product(&first, &x, &y, false, &what);
    let what = || format!("{long} by {long} limbs in a longer buffer");
    assert_product(&wide, &u, &v, false, &what);
    // Another thread has its own.
    let other = std::thread::spawn(t::kept_f64).join().expect("a thread");
    assert_eq!(other, Some(0));
}

#[test]
fn products_on_lanes_of_f64_stop_where_a_cut_is_not_exact() {
    // A shorter operand of more coefficients than a cut gives exactly is refused by that cut,
    // however short the transform would be, and taken by the cut of least cost.
    let n = (1 << 20) + 1;
    let (x, y) = (vec![u64::MAX; n], vec![u64::MAX; n]);
    let mut r = vec![0; 2 * n];
    assert_eq!(t::mul_f64(Some(0), &mut r, &x, &y), None);
    assert_eq!(t::mul_f64(Some(0), &mut r, &x, &[]), None);
    if size(1, 0) == 0 {
        return;
    }
    if let Some(plan) = t::mul_f64(None, &mut r, &x, &y) {
        assert_ne!(plan.1, 64, "{plan:?}");
        let what = || format!("{n} by {n} limbs of ones by {plan:?}");
        assert_product(&r, &x, &y, false, &what);
    }
    // Past the 2^24 coefficients of 112 bits of the longest transform no cut takes a product:
    // nothing of the operands is read, nor of the product written.
    let most = (112usize << 24) / 64;
    let (x, y) = (vec![0u64; most / 2 + 1], vec![0u64; most / 2 + 1]);
    let mut r = vec![0; most + 2];
    for cut in [None, Some(0), Some(1), Some(2)] {
        assert_eq!(t::mul_f64(cut, &mut r, &x, &y), None, "{cut:?}");
    }
}

#[test]
fn products_that_wrap_around_agree_with_the_folded_reference() {
    // `x y mod B^n - 1`, where `B^n - 1` stands for zero, for the `n` at least `min` the
    // transforms have: the reference's product with its limbs from the `n`-th on added at the
    // bottom, and the carry out of them. `min` is any number of limbs, or the limbs of a
    // transform, which the operands then fill.
    let mut state = 0x082E_FA98_EC4E_6C89;
    let (mut done, mut wrapped) = (0, 0);
    for round in 0..size(120, 3) {
        let min = if round % 2 == 0 {
            (WIDTHS[below(&mut state, t::CONFIGS)] << (5 + below(&mut state, 8))) / 64
        } else {
            3 + below(&mut state, if round % 5 == 0 { 9000 } else { 700 })
        };
        let nx = match round % 3 {
            0 => min,
            1 => 1 + below(&mut state, min),
            _ => min - below(&mut state, 3),
        };
        let ny = if round % 4 < 2 {
            min - below(&mut state, 2)
        } else {
            1 + below(&mut state, min)
        };
        let (kx, ky) = (below(&mut state, 3), below(&mut state, 3));
        let (x, y) = (operand(&mut state, nx, kx), operand(&mut state, ny, ky));
        let full = ref_mul(&x, &y);
        for shared in [false, true] {
            let Some(r) = t::mul_wrapped(min, &x, &y, shared) else {
                continue;
            };
            let n = r.len();
            assert!(n >= min);
            let mut want = full[..n.min(full.len())].to_vec();
            want.resize(n, 0);
            let folded = sum(&want, &full[n.min(full.len())..]);
            want.copy_from_slice(&folded[..n]);
            if folded[n] != 0 {
                add_into(&mut want, &[1]);
            }
            let zero = |v: &[u64]| v.iter().all(|&l| l == 0) || v.iter().all(|&l| l == u64::MAX);
            assert!(
                r == want || (zero(&r) && zero(&want)),
                "{nx} by {ny} limbs modulo B^{n} - 1, shared twiddles: {shared}"
            );
            done += 1;
            wrapped += usize::from(nx + ny > n);
        }
    }
    assert!(
        done >= size(100, 2) && wrapped >= size(20, 0),
        "{done} products, {wrapped} wrapped"
    );
}

#[test]
fn products_that_wrap_around_by_every_length_of_the_lanes_of_f64() {
    // The moduli the three cuts of the lanes of `f64` have, `2^k`, `11 2^(k-3)` and `7 2^(k-2)`
    // limbs, with operands of ones, whose coefficients are the largest and whose product is
    // zero modulo `B^n - 1`, operands one below them, and random ones; past the cached
    // twiddles too. On the other lanes the same products, by the moduli those have.
    let mut state = 0x1F83_D9AB_FB41_BD6B;
    let mut done = 0;
    let most = if size(1, 0) == 0 { 6 } else { 16 };
    for k in 4..=most {
        for w in [64usize, 88, 112] {
            if k > 11 && (k + w / 24) % 3 != 0 {
                continue;
            }
            let min = (w << k) / 64;
            let ones = vec![u64::MAX; min];
            let mut below_ones = ones.clone();
            below_ones[0] -= 1 + below(&mut state, 1000) as u64;
            let random = operand(&mut state, min, 0);
            let len = 1 + below(&mut state, min);
            let short = operand(&mut state, len, 0);
            for (x, y) in [
                (&ones, &ones),
                (&below_ones, &ones),
                (&below_ones, &below_ones),
                (&random, &below_ones),
                (&random, &random),
                (&short, &ones),
                (&random, &short),
            ] {
                let full = ref_mul(x, y);
                let Some(r) = t::mul_wrapped(min, x, y, false) else {
                    continue;
                };
                let n = r.len();
                assert!(n >= min);
                let mut want = full[..n.min(full.len())].to_vec();
                want.resize(n, 0);
                let folded = sum(&want, &full[n.min(full.len())..]);
                want.copy_from_slice(&folded[..n]);
                if folded[n] != 0 {
                    add_into(&mut want, &[1]);
                }
                let zero =
                    |v: &[u64]| v.iter().all(|&l| l == 0) || v.iter().all(|&l| l == u64::MAX);
                assert!(
                    r == want || (zero(&r) && zero(&want)),
                    "{} by {} limbs modulo B^{n} - 1, asked for {min}",
                    x.len(),
                    y.len()
                );
                done += 1;
            }
        }
    }
    assert!(done >= size(60, 0), "{done} products");
}

// The lanes

/// The primes of the transforms.
const Q: [i32; 8] = [
    469_762_049,
    463_470_593,
    459_276_289,
    415_236_097,
    387_973_121,
    383_778_817,
    377_487_361,
    274_726_913,
];

/// `a w - round(a wp / 2^31) q`, modulo `2^32`.
fn ref_times(a: i32, w: i32, wp: i32, q: i32) -> i32 {
    let t = ((i64::from(a) * i64::from(wp) + (1 << 30)) >> 31) as i32;
    a.wrapping_mul(w).wrapping_sub(t.wrapping_mul(q))
}

/// `a - round(floor(a v / 2^31) / 2^28) q` for `v = round(2^59 / q)`.
fn ref_reduce(a: i32, q: i32) -> i32 {
    let v = ((1i64 << 59) + i64::from(q) / 2) / i64::from(q);
    let t = (i64::from(a) * v) >> 31;
    let t = ((t + (1 << 27)) >> 28) as i32;
    a.wrapping_sub(t.wrapping_mul(q))
}

/// The Montgomery product `(a b - m q) / 2^32` with `m = a b / q mod 2^32`.
fn ref_mont(a: i32, b: i32, q: i32) -> i32 {
    let mut qinv = 1u32;
    for _ in 0..5 {
        qinv = qinv.wrapping_mul(2u32.wrapping_sub((q as u32).wrapping_mul(qinv)));
    }
    let hi = (i64::from(a) * i64::from(b)) >> 31;
    let m = a.wrapping_mul(b).wrapping_mul(qinv as i32);
    let t = (i64::from(m) * i64::from(q)) >> 31;
    ((hi - t) >> 1) as i32
}

/// What the operation `op` of the lanes gives for the 16 values `x` modulo `q`.
fn ref_lanes(op: u8, q: i32, x: &[i32; 16]) -> [i32; 16] {
    let mut out = [0; 16];
    let each = |out: &mut [i32; 16], f: &dyn Fn(usize) -> i32| {
        for (i, o) in out.iter_mut().enumerate().take(4) {
            *o = f(i);
        }
    };
    match op {
        0 => each(&mut out, &|i| x[i].wrapping_add(x[4 + i])),
        1 => each(&mut out, &|i| x[i].wrapping_sub(x[4 + i])),
        2 => each(&mut out, &|i| ref_times(x[i], x[4 + i], x[8 + i], q)),
        3 => each(&mut out, &|i| ref_times(x[i], x[4], x[5], q)),
        4 => each(&mut out, &|i| ref_times(x[i], x[6], x[7], q)),
        5 => each(&mut out, &|i| ref_reduce(x[i], q)),
        6 => each(&mut out, &|i| ref_mont(x[i], x[4 + i], q)),
        7 | 13 => {
            for e in 0..4 {
                for c in 0..4 {
                    out[4 * e + c] = x[4 * c + e];
                }
            }
        }
        8 => each(&mut out, &|i| x[i].wrapping_add(q & (x[i] >> 31))),
        9 => {
            let f = (1u64 << 31) as f64 / f64::from(q);
            each(&mut out, &|i| {
                (f64::from(x[i]) * f).round_ties_even() as i32
            });
        }
        10 => each(&mut out, &|i| x[3 - i]),
        11 => each(&mut out, &|i| x[i].wrapping_neg()),
        12 => {
            for i in 0..4 {
                (out[i], out[4 + i]) = (x[2 * i], x[2 * i + 1]);
            }
        }
        14 => {
            for i in 0..4 {
                (out[2 * i], out[2 * i + 1]) = (x[i], x[4 + i]);
            }
        }
        15 => (out[0], out[1]) = (x[0], x[1]),
        _ => each(&mut out, &|_| x[0]),
    }
    out
}

#[test]
fn every_set_of_lanes_computes_the_same_values() {
    // Each operation on random values of 32 bits and on the ones at the ends of the ranges, by
    // each set of lanes the CPU has, against the arithmetic that defines it. The constant of a
    // product and the operands of a Montgomery product stay above -2^31, where the doubling
    // high products of aarch64 saturate, and the values whose constants are taken within
    // (-q, q).
    let mut state = 0x4528_21E6_38D0_1377;
    let rounds = size(3000, 30);
    let mut sets = [0usize; 3];
    for (prime, &q) in Q.iter().enumerate() {
        let edges = [
            0,
            1,
            -1,
            q / 2,
            -(q / 2),
            q - 1,
            1 - q,
            q,
            -q,
            2 * q,
            -2 * q,
        ];
        let edges = [&edges[..], &[i32::MAX, -i32::MAX, 1 << 30, -(1 << 30)]].concat();
        for round in 0..rounds {
            for op in 0..=16u8 {
                let mut x: [i32; 16] = core::array::from_fn(|_| {
                    let v = xorshift(&mut state) as i32;
                    match below(&mut state, 4) {
                        0 => edges[below(&mut state, edges.len())],
                        1 => v % q,
                        _ => v.max(-i32::MAX),
                    }
                });
                if round % 5 == 0 {
                    x[..4].fill(edges[round / 5 % edges.len()]);
                }
                if op == 9 {
                    for v in &mut x {
                        *v %= q;
                    }
                }
                let want = ref_lanes(op, q, &x);
                for set in 0..3u8 {
                    if let Some(got) = t::lanes(set, op, prime, &x) {
                        assert_eq!(got, want, "set {set}, operation {op} modulo {q} on {x:?}");
                        sets[set as usize] += 1;
                    }
                }
            }
        }
    }
    assert!(sets[0] > 0 && sets[2] == 0);
    assert_eq!(
        sets[1] > 0,
        t::vector(),
        "the lanes of AVX2 run where they are chosen"
    );
    println!("lanes: avx2={}", sets[1] > 0);
}

/// The cyclic convolution of `x` and `y` modulo `x^l - 1` and `q`, its first `n` values.
fn ref_convolution(x: &[i32], y: &[i32], l: usize, n: usize, q: i32) -> Vec<i32> {
    let q = i64::from(q);
    let mut r = vec![0i64; l];
    for (i, &a) in x.iter().enumerate() {
        for (j, &b) in y.iter().enumerate() {
            let at = (i + j) % l;
            r[at] = (r[at] + i64::from(a) * i64::from(b)).rem_euclid(q);
        }
    }
    r[..n].iter().map(|&v| v as i32).collect()
}

#[test]
fn the_passes_of_every_set_of_lanes_agree() {
    // The passes of one prime on residues below 2^28: the product they leave is the cyclic
    // convolution of the operands, term by term (for the shorter transforms), and the lanes of
    // AVX2, where the CPU has them, leave the same twiddles, the same transform and the same
    // values as the portable ones, the passes of eight lanes as those of four.
    let top = size(17, 6) as u32;
    let mut state = 0xBE54_66CF_34E9_0C6C;
    let mut compared = 0;
    for kk in 5..=top {
        let l = 1usize << kk;
        for round in 0..size(6, 1) {
            let prime = below(&mut state, 8);
            let (nx, ny, n) = match round {
                0 => (l, l, l),
                1 => (l / 2, l / 2, l),
                2 => (l / 4 + 1, l / 2 + 2, l - 1),
                _ => (
                    1 + below(&mut state, l),
                    1 + below(&mut state, l),
                    1 + below(&mut state, l),
                ),
            };
            let value = |state: &mut u64| match below(state, 8) {
                0 => (1 << 28) - 1,
                1 => 0,
                _ => (xorshift(state) & ((1 << 28) - 1)) as i32,
            };
            let x: Vec<i32> = (0..nx).map(|_| value(&mut state)).collect();
            let y: Vec<i32> = (0..ny).map(|_| value(&mut state)).collect();
            let base = t::passes(0, prime, kk, &x, &y, n).expect("the lanes of the target");
            assert_eq!(base.len(), 4 * l);
            if kk <= 10 {
                let want = ref_convolution(&x, &y, l, n, Q[prime]);
                assert!(
                    base[3 * l..3 * l + n] == want[..],
                    "2^{kk} points modulo {}: {nx} by {ny} values, {n} kept",
                    Q[prime]
                );
            }
            if let Some(other) = t::passes(1, prime, kk, &x, &y, n) {
                for (part, name) in [(0..2 * l, "twiddles"), (2 * l..3 * l, "transform")] {
                    assert!(
                        other[part.clone()] == base[part],
                        "the {name} of 2^{kk} points modulo {}",
                        Q[prime]
                    );
                }
                assert!(
                    other[3 * l..] == base[3 * l..],
                    "2^{kk} points modulo {}: {nx} by {ny} values, {n} kept",
                    Q[prime]
                );
                compared += 1;
            }
            assert!(t::passes(2, prime, kk, &x, &y, n).is_none());
        }
    }
    assert_eq!(compared > 0, t::vector());
    println!("passes: avx2={}, {compared} compared", t::vector());
}

/// The lanes of AVX2 run where the CPU has them, and only there (never under
/// `--cfg a_baseline`, where every run-time check reports them absent).
#[test]
fn the_lanes_follow_the_cpu() {
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
    let avx2 = !cfg!(a_baseline) && std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64", not(miri))))]
    let avx2 = false;
    assert_eq!(t::vector(), avx2);
    let x = [7; 16];
    assert!(t::lanes(0, 0, 0, &x).is_some());
    assert_eq!(t::lanes(1, 0, 0, &x).is_some(), avx2);
    assert!(t::lanes(2, 0, 0, &x).is_none());
    println!("transforms: avx2={avx2}");
}
