//! The kernels chosen when the program runs (those for AVX2 and FMA on x86-64) against the
//! portable code they stand in for: every operation that reaches one is computed both ways, by
//! [`force_portable_kernels`], and the two results must agree within the rounding the operation
//! is allowed, for shapes on both sides of every edge of the tiles, the panels and the blocks,
//! and for the special values of floats. On a target whose kernels are chosen when the crate is
//! built the two runs are the same code, and the test is of its determinism.

use super::common::{Num, Rng, each_type, random};
use a::math::complex::Float;
use a::math::matrix::{Matrix, force_portable_kernels};

/// `f` by the kernels the processor allows, then by the portable code.
fn both<R>(f: impl Fn() -> R) -> (R, R) {
    force_portable_kernels(false);
    let fast = f();
    force_portable_kernels(true);
    let portable = f();
    force_portable_kernels(false);
    (fast, portable)
}

/// The largest absolute value of an element.
fn largest<T: Num>(a: &Matrix<T>) -> f64 {
    a.as_slice()
        .iter()
        .map(|x| x.c64().abs())
        .fold(0.0, f64::max)
}

/// Whether every element of `a` is within `tol` times the largest of `b` (or 1) of `b`'s.
#[track_caller]
fn assert_close<T: Num>(a: &Matrix<T>, b: &Matrix<T>, tol: f64, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{what}: shapes");
    let scale = largest(b).max(1.0);
    for (i, (x, y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
        let d = (x.c64() - y.c64()).abs();
        assert!(
            d <= tol * scale,
            "{what}: element {i} is {x:?} and {y:?}, apart by {d:e}"
        );
    }
}

/// The same for real values.
#[track_caller]
fn assert_close_real<R: Float>(a: &[R], b: &[R], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let scale = b.iter().map(|x| x.to_f64().abs()).fold(1.0, f64::max);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x.to_f64() - y.to_f64()).abs();
        assert!(d <= tol * scale, "{what}: value {i} apart by {d:e}");
    }
}

/// `a · b` both ways: each element within `4 (k + 2) ε` of the sum of the absolute values of
/// its products, which bounds the rounding of either order of the sum, fused or not.
fn product<T: Num>(m: usize, k: usize, n: usize, seed: u64) {
    let mut r = Rng(seed | 1);
    let a = random::<T>(&mut r, m, k);
    let b = random::<T>(&mut r, k, n);
    let (fast, portable) = both(|| &a * &b);
    assert_eq!(fast.shape(), (m, n));
    assert_eq!(portable.shape(), (m, n));
    for j in 0..n {
        for i in 0..m {
            let size: f64 = (0..k)
                .map(|p| a[(i, p)].c64().abs() * b[(p, j)].c64().abs())
                .sum();
            let d = (fast[(i, j)].c64() - portable[(i, j)].c64()).abs();
            let bound = 4.0 * (k as f64 + 2.0) * T::EPS * size;
            assert!(
                d <= bound,
                "{m} × {k} · {k} × {n}: element ({i}, {j}) apart by {d:e}"
            );
        }
    }
}

fn products<T: Num>() {
    // Every edge of the tiles (8 × 6 and 16 × 6 on x86-64, 8 × 6 and 8 × 12 elsewhere) and of
    // the direct products of small matrices.
    let edges: &[usize] = if cfg!(miri) {
        &[1, 3, 9]
    } else {
        &[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 23, 24, 25, 31, 33, 47, 49,
        ]
    };
    for &m in edges {
        for &k in edges {
            for &n in edges {
                // A third of the shapes, by a rule that keeps every value of each dimension.
                if (m + 2 * k + 3 * n) % 3 == 0 || m == k || k == n {
                    product::<T>(m, k, n, (m * 10_000 + k * 100 + n) as u64);
                }
            }
        }
    }
    if cfg!(miri) {
        return;
    }
    // Past the blocks: `KC` of 256 or 512, `MC` of 128 or 256, and the skinny shapes.
    for &(m, k, n) in &[
        (130, 70, 61),
        (67, 300, 50),
        (259, 37, 43),
        (33, 515, 20),
        (100, 100, 100),
        (5, 600, 3),
        (200, 2, 150),
        (1, 1000, 1),
        (300, 1, 7),
        (64, 64, 1),
        (1, 64, 64),
    ] {
        product::<T>(m, k, n, (m * 1_000_000 + k * 1000 + n) as u64);
    }
}

#[test]
fn products_agree() {
    each_type!(products);
}

/// The widest block of columns, past `NC`, in the one type whose test is cheap enough.
#[test]
#[cfg_attr(miri, ignore)]
fn product_past_the_columns_of_a_block() {
    product::<f64>(9, 5, 2050, 11);
    product::<f32>(17, 3, 4090, 13);
}

/// Products of matrices with infinities, NaNs and zeros: the same elements are NaN, the same
/// are infinite with the same sign, and the others agree.
fn special<T: Num>() {
    let values = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.375,
    ];
    let sizes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(3, 4, 5)]
    } else {
        &[(3, 4, 5), (9, 7, 13), (20, 33, 17), (40, 40, 40)]
    };
    for &(m, k, n) in sizes {
        for density in [0usize, 1, 4] {
            let mut r = Rng((m * 100 + n + density) as u64 | 1);
            // `density` special elements in each matrix; the rest random.
            let mut make = |rows: usize, cols: usize| {
                let mut a = random::<T>(&mut r, rows, cols);
                for _ in 0..density {
                    let (i, j) = (r.next() as usize % rows, r.next() as usize % cols);
                    a[(i, j)] = T::real(values[r.next() as usize % values.len()]);
                }
                a
            };
            let (a, b) = (make(m, k), make(k, n));
            let (fast, portable) = both(|| &a * &b);
            for (i, (x, y)) in fast.as_slice().iter().zip(portable.as_slice()).enumerate() {
                let (x, y) = (x.c64(), y.c64());
                for (p, q) in [(x.re, y.re), (x.im, y.im)] {
                    if p.is_finite() || q.is_finite() {
                        let bound = 4.0 * (k as f64 + 2.0) * T::EPS * 8.0 * k as f64;
                        assert!((p - q).abs() <= bound, "{m} × {k} × {n}: {i}: {p} and {q}");
                    } else {
                        assert!(
                            p.is_nan() == q.is_nan() && (p.is_nan() || p == q),
                            "{m} × {k} × {n}: element {i} is {p} and {q}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn products_of_special_values_agree() {
    each_type!(special);
}

/// The orders the factorizations are compared at: each leaf, each panel edge and a blocked size.
fn orders() -> &'static [usize] {
    if cfg!(miri) {
        &[1, 2, 5]
    } else {
        &[
            1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 24, 31, 32, 33, 48, 65, 100, 150,
        ]
    }
}

/// The allowance of a factorization of order `n` of a matrix far from singular: the two paths
/// are both backward stable, with errors of a small multiple of `n ε`, and differ by their sum.
fn allowance<T: Num>(n: usize) -> f64 {
    256.0 * (n as f64 + 1.0) * T::EPS
}

fn lu<T: Num>() {
    for &n in orders() {
        let mut r = Rng(n as u64 * 77 + 1);
        // Far from singular: random with a heavy diagonal.
        let mut a = random::<T>(&mut r, n, n);
        for i in 0..n {
            a[(i, i)] += T::real(n as f64 + 1.0);
        }
        let b = random::<T>(&mut r, n, 3);
        let tol = allowance::<T>(n);
        let (fast, portable) = both(|| {
            let f = a.lu();
            (
                f.l(),
                f.u(),
                f.permutation().to_vec(),
                f.solve(&b).unwrap(),
                a.inverse().unwrap(),
            )
        });
        assert_eq!(fast.2, portable.2, "lu {n}: pivots");
        assert_close(&fast.0, &portable.0, tol, "lu: l");
        assert_close(&fast.1, &portable.1, tol, "lu: u");
        assert_close(&fast.3, &portable.3, tol, "lu: solve");
        assert_close(&fast.4, &portable.4, tol, "lu: inverse");
        let (d, e) = both(|| a.det());
        let (d, e) = (d.c64(), e.c64());
        // The product of the pivots, which overflows `f32` at the larger orders either way.
        assert!(
            (!d.abs().is_finite() && !e.abs().is_finite()) || (d - e).abs() <= tol * e.abs(),
            "lu {n}: det {d:?} and {e:?}"
        );
    }
}

#[test]
fn lu_agrees() {
    each_type!(lu);
}

/// A singular matrix and one with a NaN: the same answer either way.
fn lu_edges<T: Num>() {
    for &n in &[2usize, 3, 4, 9, 40] {
        let mut r = Rng(n as u64 + 5);
        let mut a = random::<T>(&mut r, n, n);
        for j in 0..n {
            a[(n - 1, j)] = a[(0, j)];
        }
        let (fast, portable) = both(|| (a.lu().is_singular(), a.inverse().is_none()));
        assert_eq!(fast, portable, "singular {n}");
        a[(n / 2, n / 2)] = T::real(f64::NAN);
        let b = random::<T>(&mut r, n, 1);
        let (fast, portable) = both(|| {
            a.lu()
                .solve(&b)
                .map(|x| x.as_slice().iter().any(|v| v.c64().abs().is_nan()))
        });
        assert_eq!(fast, portable, "nan {n}");
    }
}

#[test]
fn lu_of_edge_cases_agrees() {
    each_type!(lu_edges);
}

/// `b bᴴ + n·1`: Hermitian positive definite, with a condition number of a few.
fn positive_definite<T: Num>(r: &mut Rng, n: usize) -> Matrix<T> {
    force_portable_kernels(true);
    let b = random::<T>(r, n, n);
    let mut a = &b * &b.conjugate_transpose();
    force_portable_kernels(false);
    for i in 0..n {
        a[(i, i)] += T::real(n as f64);
        // The diagonal of a Hermitian matrix is real.
        a[(i, i)] = T::real(a[(i, i)].c64().re);
    }
    a
}

fn cholesky<T: Num>() {
    for &n in orders() {
        let mut r = Rng(n as u64 * 91 + 3);
        let a = positive_definite::<T>(&mut r, n);
        let b = random::<T>(&mut r, n, 2);
        let tol = allowance::<T>(n);
        let (fast, portable) = both(|| {
            let f = a.cholesky().expect("positive definite");
            (f.l(), f.solve(&b), f.inverse())
        });
        assert_close(&fast.0, &portable.0, tol, "cholesky: l");
        assert_close(&fast.1, &portable.1, tol, "cholesky: solve");
        assert_close(&fast.2, &portable.2, tol, "cholesky: inverse");
        // Not positive definite: refused either way, wherever the bad pivot is.
        for at in [0, n / 2, n - 1] {
            let mut c = a.clone();
            c[(at, at)] = T::real(-1.0);
            let (fast, portable) = both(|| c.cholesky().is_none());
            assert!(fast && portable, "cholesky {n}: a negative pivot at {at}");
            c[(at, at)] = T::real(f64::NAN);
            let (fast, portable) = both(|| c.cholesky().is_none());
            assert_eq!(fast, portable, "cholesky {n}: a NaN at {at}");
        }
    }
}

#[test]
fn cholesky_agrees() {
    each_type!(cholesky);
}

fn qr<T: Num>() {
    for &n in orders() {
        for m in [n, n + 1, 2 * n + 3] {
            let mut r = Rng((m * 1000 + n) as u64 | 1);
            // Far from rank deficient: random with a heavy diagonal.
            let mut a = random::<T>(&mut r, m, n);
            for i in 0..n {
                a[(i, i)] += T::real(n as f64);
            }
            let b = random::<T>(&mut r, m, 2);
            let tol = allowance::<T>(m);
            let (fast, portable) = both(|| {
                let f = a.qr();
                (f.r(), f.q(), f.solve(&b).unwrap())
            });
            assert_close(&fast.0, &portable.0, tol, "qr: r");
            assert_close(&fast.1, &portable.1, tol, "qr: q");
            assert_close(&fast.2, &portable.2, tol, "qr: solve");
        }
    }
}

#[test]
fn qr_agrees() {
    each_type!(qr);
}

fn svd<T: Num>() {
    for &n in orders() {
        for m in [n, n + 2, 2 * n + 1] {
            for wide in [false, true] {
                let mut r = Rng((m * 1000 + n) as u64 * 2 + 1);
                let a = if wide {
                    random::<T>(&mut r, n, m)
                } else {
                    random::<T>(&mut r, m, n)
                };
                let tol = allowance::<T>(m);
                let (fast, portable) = both(|| {
                    let f = a.svd();
                    let s = f.singular_values().to_vec();
                    // u · diag(s) · vᴴ, which is the matrix again whichever vectors were chosen.
                    let mut us = f.u();
                    for j in 0..s.len() {
                        for i in 0..us.rows() {
                            us[(i, j)] *= T::real(s[j].to_f64());
                        }
                    }
                    (s, &us * &f.v().conjugate_transpose(), a.singular_values())
                });
                assert_close_real(&fast.0, &portable.0, tol, "svd: values");
                assert_close_real(&fast.2, &portable.2, tol, "singular values alone");
                let scale = fast.0.first().map_or(1.0, |s| s.to_f64().max(1.0));
                assert_close(&fast.1, &a, tol * scale, "svd: the kernels' u s vᴴ");
                assert_close(&portable.1, &a, tol * scale, "svd: the portable u s vᴴ");
            }
        }
    }
}

#[test]
fn svd_agrees() {
    each_type!(svd);
}

fn hermitian<T: Num>() {
    for &n in orders() {
        let mut r = Rng(n as u64 * 13 + 7);
        let b = random::<T>(&mut r, n, n);
        let bh = b.conjugate_transpose();
        let a = Matrix::from_fn(n, n, |i, j| b[(i, j)] + bh[(i, j)]);
        let tol = allowance::<T>(n);
        let (fast, portable) = both(|| {
            let f = a.hermitian_eigen();
            let (values, v) = (f.values().to_vec(), f.vectors().clone());
            // v · diag(values) · vᴴ, the matrix again whichever vectors were chosen.
            let mut vd = v.clone();
            for j in 0..n {
                for i in 0..n {
                    vd[(i, j)] *= T::real(values[j].to_f64());
                }
            }
            (
                values,
                &vd * &v.conjugate_transpose(),
                a.hermitian_eigenvalues(),
            )
        });
        assert_close_real(&fast.0, &portable.0, tol, "hermitian: values");
        assert_close_real(&fast.2, &portable.2, tol, "hermitian: values alone");
        let scale = largest(&a).max(1.0) * n as f64;
        assert_close(&fast.1, &a, tol * scale, "hermitian: the kernels' v d vᴴ");
        assert_close(
            &portable.1,
            &a,
            tol * scale,
            "hermitian: the portable v d vᴴ",
        );
    }
}

#[test]
fn hermitian_eigen_agrees() {
    each_type!(hermitian);
}

/// The switch is of the calling thread alone and reports the processor, not the switch.
#[test]
fn the_switch_is_of_the_thread() {
    let has = force_portable_kernels(true);
    let other = std::thread::spawn(|| force_portable_kernels(false))
        .join()
        .unwrap();
    assert_eq!(has, other);
    assert_eq!(force_portable_kernels(false), has);
    if cfg!(not(target_arch = "x86_64")) {
        assert!(!has);
    }
}

/// Where the processor has the kernels, they are what runs: their fused sums round differently
/// from the portable ones, so a product of this size differs somewhere in its last bits, and a
/// comparison of a path with itself would not.
#[test]
#[cfg_attr(miri, ignore)]
fn the_kernels_run_where_the_processor_has_them() {
    let has = force_portable_kernels(false);
    let mut r = Rng(0xA5A5);
    let a = random::<f64>(&mut r, 48, 48);
    let b = random::<f64>(&mut r, 48, 48);
    let (fast, portable) = both(|| &a * &b);
    let same = fast
        .as_slice()
        .iter()
        .zip(portable.as_slice())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    assert_eq!(
        same, !has,
        "the kernels of AVX2 and FMA: present {has}, results the same {same}"
    );
}

/// The bits of an element, a NaN as one value.
fn bits<T: Num>(x: T) -> (u64, u64) {
    let x = x.c64();
    let of = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
    (of(x.re), of(x.im))
}

/// Solves of up to 16 unknowns, where the decomposition and the substitutions are the leaves
/// alone: these fuse every product in the portable code too, and the kernels take the same
/// products in the same order, so the two agree to the last bit, the signs of zeros and the
/// places of infinities and NaNs included.
fn small_solves<T: Num>() {
    let special = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.0];
    for n in 1..=16usize {
        for cols in 1..=5usize {
            for round in 0..6u64 {
                let mut r = Rng((n * 100 + cols) as u64 * 8 + round + 1);
                let mut a = random::<T>(&mut r, n, n);
                for i in 0..n {
                    a[(i, i)] += T::real(n as f64 + 1.0);
                }
                let mut b = random::<T>(&mut r, n, cols);
                // Rounds 0 and 1: ordinary. Rounds 2 and 3: zeros of both signs, whole columns
                // and scattered. Rounds 4 and 5: an infinity or a NaN somewhere.
                match round {
                    2 => {
                        for i in 0..n {
                            b[(i, 0)] = T::real(if i % 2 == 0 { 0.0 } else { -0.0 });
                        }
                    }
                    3..=5 => {
                        for _ in 0..=n / 3 {
                            let (i, j) = (r.next() as usize % n, r.next() as usize % cols);
                            let pick = if round == 3 {
                                r.next() as usize % 2
                            } else {
                                r.next() as usize % 6
                            };
                            b[(i, j)] = T::real(special[pick]);
                        }
                    }
                    _ => {}
                }
                let (fast, portable) = both(|| a.lu().solve(&b).expect("not singular"));
                for (i, (x, y)) in fast.as_slice().iter().zip(portable.as_slice()).enumerate() {
                    assert_eq!(
                        bits(*x),
                        bits(*y),
                        "{n} unknowns, {cols} columns, round {round}: element {i}: {x:?} and {y:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn small_solves_agree_to_the_bit() {
    each_type!(small_solves);
}
