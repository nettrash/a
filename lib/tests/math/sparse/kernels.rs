//! The kernels chosen when the program runs (those for AVX2 and FMA on x86-64) against the
//! portable code they stand in for, through the sparse operations that reach them: each is
//! computed both ways, by `force_portable_kernels`. The loops of the Krylov solvers are the same
//! operations in the same order either way (a copy compiled for the features, whose fused
//! products were fused already), so their results are the same to the last bit; the
//! factorizations go through the dense kernels, which round differently, and agree within the
//! rounding of a stable factorization.

use super::common::{Num, Rng, each_type, norm, positive_definite, size};
use a::math::complex::Float;
use a::math::matrix::{Matrix, force_portable_kernels};
use a::math::sparse::{
    LanczosWhich, SolveResult, SparseCholesky, SparseLdl, SparseLu, SparseMatrix, SparseQr,
    bicgstab, cg, gmres, lanczos, minres,
};

/// `f` by the kernels the processor allows, then by the portable code.
fn both<R>(f: impl Fn() -> R) -> (R, R) {
    force_portable_kernels(false);
    let fast = f();
    force_portable_kernels(true);
    let portable = f();
    force_portable_kernels(false);
    (fast, portable)
}

/// A `rows × n` matrix far from rank deficient: a random pattern with a diagonal larger than
/// the sum of its row.
fn dominant<T: Num>(r: &mut Rng, rows: usize, n: usize, density: usize) -> SparseMatrix<T> {
    let mut entries = Vec::new();
    let mut sums = vec![0.0f64; rows.max(n)];
    for _ in 0..density {
        let (i, j) = (r.below(rows), r.below(n));
        if i != j {
            entries.push((i, j, T::random(r)));
            sums[i] += 2.0;
            sums[j] += 2.0;
        }
    }
    for (i, &sum) in sums.iter().enumerate().take(n) {
        entries.push((i, i, T::real(sum + 1.0)));
    }
    SparseMatrix::from_coo(rows, n, &entries)
}

/// Whether two results agree to `64 n ε` of their sizes: what two backward stable solves of a
/// system this far from singular may differ by.
#[track_caller]
fn assert_close<T: Num>(a: &Matrix<T>, b: &Matrix<T>, what: &str) {
    let n = a.rows().max(a.cols());
    let tolerance = 64.0 * T::EPS * n as f64 * (norm(a) + norm(b) + 1.0);
    let d = norm(&(a - b));
    assert!(
        d <= tolerance,
        "{what} of order {n}: apart by {d:e}, more than {tolerance:e}"
    );
}

/// A random dense `m × n` matrix.
fn random<T: Num>(r: &mut Rng, m: usize, n: usize) -> Matrix<T> {
    Matrix::from_fn(m, n, |_, _| T::random(r))
}

/// Whether two solves took the same path to the same bits.
#[track_caller]
fn assert_same<T: Num>(a: &Option<SolveResult<T>>, b: &Option<SolveResult<T>>, what: &str) {
    let (a, b) = (a.as_ref().expect(what), b.as_ref().expect(what));
    assert_eq!(a.iterations, b.iterations, "{what}: iterations");
    assert_eq!(a.matvecs, b.matvecs, "{what}: products");
    assert_eq!(a.reason, b.reason, "{what}: reason");
    assert_eq!(
        a.residual.to_f64().to_bits(),
        b.residual.to_f64().to_bits(),
        "{what}: residual"
    );
    for (i, (x, y)) in a.x.iter().zip(&b.x).enumerate() {
        // The shortest decimal that reads back as the float tells every bit of it but a NaN's.
        assert_eq!(format!("{x:?}"), format!("{y:?}"), "{what}: element {i}");
    }
}

fn krylov<T: Num>() {
    for &n in &[1usize, 2, 3, 7, 8, 9, 31, 64, size(300, 12)] {
        let mut r = Rng(n as u64 * 31 + 1);
        let spd = positive_definite::<T>(&mut r, n, 3 * n);
        let general = dominant::<T>(&mut r, n, n, 4 * n);
        let b: Vec<T> = (0..n).map(|_| T::random(&mut r)).collect();
        let (fast, portable) = both(|| cg(&spd, &b));
        assert_same(&fast, &portable, "cg");
        let (fast, portable) = both(|| minres(&spd, &b));
        assert_same(&fast, &portable, "minres");
        let (fast, portable) = both(|| gmres(&general, &b));
        assert_same(&fast, &portable, "gmres");
        let (fast, portable) = both(|| bicgstab(&general, &b));
        assert_same(&fast, &portable, "bicgstab");
    }
}

#[test]
fn krylov_solvers_agree_to_the_bit() {
    if cfg!(miri) {
        // Miri gives `hypot`, which minres and gmres call, another last bit on every call, so
        // two runs of one path differ there; and it has one path only.
        return;
    }
    each_type!(krylov);
}

fn factorizations<T: Num>() {
    for &n in &[1usize, 2, 5, 8, 17, 40, size(160, 9), size(400, 11)] {
        let mut r = Rng(n as u64 * 57 + 3);
        let spd = positive_definite::<T>(&mut r, n, 4 * n);
        let general = dominant::<T>(&mut r, n, n, 5 * n);
        let tall = dominant::<T>(&mut r, n + n / 2 + 1, n, 5 * n);
        let b = random::<T>(&mut r, n, 2);
        let bt = random::<T>(&mut r, tall.rows(), 2);

        let (fast, portable) = both(|| {
            SparseCholesky::new(&spd)
                .expect("positive definite")
                .solve(&b)
        });
        assert_close(&fast, &portable, "cholesky");
        let (fast, portable) = both(|| SparseLdl::new(&spd).expect("nonsingular").solve(&b));
        assert_close(&fast, &portable, "ldl");
        let (fast, portable) = both(|| {
            let f = SparseLu::new(&general);
            (
                f.solve(&b).expect("nonsingular"),
                f.solve_transpose(&b).expect("nonsingular"),
                f.solve_conjugate_transpose(&b).expect("nonsingular"),
                f.permutation().to_vec(),
            )
        });
        assert_eq!(fast.3, portable.3, "lu {n}: pivots");
        assert_close(&fast.0, &portable.0, "lu: solve");
        assert_close(&fast.1, &portable.1, "lu: transposed solve");
        assert_close(&fast.2, &portable.2, "lu: conjugate transposed solve");
        let (fast, portable) = both(|| {
            let f = SparseQr::new(&tall);
            (
                f.solve(&bt).expect("full rank"),
                f.r().to_matrix(),
                f.rank(),
            )
        });
        assert_eq!(fast.2, portable.2, "qr {n}: rank");
        assert_close(&fast.0, &portable.0, "qr: solve");
        // A reflection takes its sign from the element it starts at, which is rounding alone
        // where fill cancels, so `R` is the same up to the signs of its rows: compare `Rᴴ R`.
        let gram = |r: &Matrix<T>| &r.conjugate_transpose() * r;
        assert_close(&gram(&fast.1), &gram(&portable.1), "qr: rᴴ r");
    }
}

#[test]
fn factorizations_agree() {
    each_type!(factorizations);
}

fn eigenvalues<T: Num>() {
    for &n in &[size(60, 12), size(200, 14)] {
        let mut r = Rng(n as u64 * 5 + 9);
        let a = positive_definite::<T>(&mut r, n, 3 * n);
        let (fast, portable) =
            both(|| lanczos(&a, 4, LanczosWhich::LargestAlgebraic).expect("valid"));
        assert_eq!(fast.converged, 4, "lanczos {n}: the kernels' pairs");
        assert_eq!(portable.converged, 4, "lanczos {n}: the portable pairs");
        let scale = portable
            .values
            .iter()
            .map(|x| x.to_f64().abs())
            .fold(1.0, f64::max);
        for (x, y) in fast.values.iter().zip(&portable.values) {
            // Each run finds its values to a few `n ε` of the norm.
            let d = (x.to_f64() - y.to_f64()).abs();
            assert!(
                d <= 256.0 * n as f64 * T::EPS * scale,
                "lanczos {n}: values apart by {d:e}"
            );
        }
    }
}

#[test]
fn lanczos_agrees() {
    each_type!(eigenvalues);
}
