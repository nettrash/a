//! The reduced basis of a lattice of rank 4 in `Z⁴` and small determinants, for the GLS
//! decomposition of a scalar: the LLL algorithm in integers alone (B. de Weger's form, Algorithm
//! 2.6.7 of H. Cohen, *A Course in Computational Algebraic Number Theory*), with `δ = 99/100`.
//!
//! With `b*` the Gram–Schmidt vectors of the basis `b`, `d₀ = 1` and `dᵢ₊₁ = dᵢ·|b*ᵢ|²` (the
//! determinants of the Gram matrices of the leading vectors) and `λᵢⱼ = dⱼ₊₁·μᵢⱼ` are integers,
//! and every division below is exact.

use crate::math::numbers::Number;

/// A square matrix of numbers of order 4.
pub(super) type Rows = [[Number; 4]; 4];

fn zero() -> Number {
    Number::from(0u8)
}

/// `Σ aᵢbᵢ`.
fn dot(a: &[Number; 4], b: &[Number; 4]) -> Number {
    (0..4).fold(zero(), |s, i| s + &a[i] * &b[i])
}

/// The integer nearest to `a / b` for `b > 0`, halves away from zero.
fn nearest(a: &Number, b: &Number) -> Number {
    let two = Number::from(2u8);
    let q = (&(&a.abs() * &two) + b) / (b * &two);
    if a.is_negative() { -q } else { q }
}

/// The state of the reduction: the basis, `d` and `λ`.
struct Reduction {
    b: Rows,
    d: [Number; 5],
    lambda: Rows,
}

impl Reduction {
    /// Subtracts from `b_k` the multiple of `b_l` that brings `|μ_kl|` to at most `1/2`.
    fn reduce(&mut self, k: usize, l: usize) {
        let twice = &self.lambda[k][l] * &Number::from(2u8);
        if twice.abs() <= self.d[l + 1] {
            return;
        }
        let q = nearest(&self.lambda[k][l], &self.d[l + 1]);
        for i in 0..4 {
            let t = &q * &self.b[l][i];
            self.b[k][i] -= &t;
        }
        let t = &q * &self.d[l + 1];
        self.lambda[k][l] -= &t;
        for i in 0..l {
            let t = &q * &self.lambda[l][i];
            self.lambda[k][i] -= &t;
        }
    }

    /// Exchanges `b_k` and `b_(k-1)`, with `d` and `λ` of the first `kmax + 1` vectors.
    fn swap(&mut self, k: usize, kmax: usize) {
        self.b.swap(k, k - 1);
        for j in 0..k - 1 {
            let t = core::mem::take(&mut self.lambda[k][j]);
            self.lambda[k][j] = core::mem::replace(&mut self.lambda[k - 1][j], t);
        }
        let lam = self.lambda[k][k - 1].clone();
        let new = &(&(&self.d[k - 1] * &self.d[k + 1]) + &(&lam * &lam)) / &self.d[k];
        for i in k + 1..=kmax {
            let t = self.lambda[i][k].clone();
            self.lambda[i][k] =
                &(&(&self.d[k + 1] * &self.lambda[i][k - 1]) - &(&lam * &t)) / &self.d[k];
            self.lambda[i][k - 1] = &(&(&new * &t) + &(&lam * &self.lambda[i][k])) / &self.d[k + 1];
        }
        self.d[k] = new;
    }
}

/// An LLL-reduced basis (`δ = 99/100`, `|μ| ≤ 1/2`) of the lattice that the rows of `b` span;
/// the rows must be independent.
pub(super) fn reduced(b: Rows) -> Rows {
    let mut s = Reduction {
        d: core::array::from_fn(|i| {
            if i == 0 {
                Number::from(1u8)
            } else if i == 1 {
                dot(&b[0], &b[0])
            } else {
                zero()
            }
        }),
        b,
        lambda: core::array::from_fn(|_| core::array::from_fn(|_| zero())),
    };
    let (mut k, mut kmax) = (1, 0);
    while k < 4 {
        if k > kmax {
            kmax = k;
            for j in 0..=k {
                let mut u = dot(&s.b[k], &s.b[j]);
                for i in 0..j {
                    u = &(&(&s.d[i + 1] * &u) - &(&s.lambda[k][i] * &s.lambda[j][i])) / &s.d[i];
                }
                if j < k {
                    s.lambda[k][j] = u;
                } else {
                    assert!(!u.is_zero(), "the rows are independent");
                    s.d[k + 1] = u;
                }
            }
        }
        s.reduce(k, k - 1);
        // Lovász's condition, `d_(k+1) d_(k-1) ≥ δ d_k² − λ²`, times 100.
        let lam = &s.lambda[k][k - 1];
        let left = &(&s.d[k + 1] * &s.d[k - 1]) * &Number::from(100u8);
        let right =
            &(&(&s.d[k] * &s.d[k]) * &Number::from(99u8)) - &(&(lam * lam) * &Number::from(100u8));
        if left < right {
            s.swap(k, kmax);
            k = (k - 1).max(1);
        } else {
            for l in (0..k - 1).rev() {
                s.reduce(k, l);
            }
            k += 1;
        }
    }
    s.b
}

/// The determinant of the matrix of order `n ≤ 4` whose rows are `rows` of `m` and whose columns
/// are `cols`, by the expansion along its first row.
fn minor(m: &Rows, rows: &[usize], cols: &[usize]) -> Number {
    let Some((&r, rest)) = rows.split_first() else {
        return Number::from(1u8);
    };
    let mut det = zero();
    for (j, &c) in cols.iter().enumerate() {
        let others: Vec<usize> = cols.iter().copied().filter(|&x| x != c).collect();
        let term = &m[r][c] * &minor(m, rest, &others);
        if j % 2 == 0 {
            det += &term;
        } else {
            det -= &term;
        }
    }
    det
}

/// The determinant of `m`.
pub(super) fn det(m: &Rows) -> Number {
    minor(m, &[0, 1, 2, 3], &[0, 1, 2, 3])
}

/// The determinant of `m` without its row `skip` and its first column.
pub(super) fn minor_without(m: &Rows, skip: usize) -> Number {
    let rows: Vec<usize> = (0..4).filter(|&i| i != skip).collect();
    minor(m, &rows, &[1, 2, 3])
}
