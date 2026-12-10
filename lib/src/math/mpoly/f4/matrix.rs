//! The matrix of one step of F4: the symbolic preprocessing that finds its rows and columns, the
//! reduction of its rows by the pivot rows, which stay sparse, and the echelon form of what is
//! left, which is dense and is [`ModMatrix`]'s work.
//!
//! The columns are the monomials of the rows, the greatest first. A pivot row is a multiple of a
//! basis element whose leading monomial no other pivot row has; every column whose monomial a
//! leading monomial of the basis divides has one. The other rows are reduced by them, a row at a
//! time in a dense row of sums that are reduced lazily (Faugère and Lachartre, "Parallel
//! Gaussian elimination for Gröbner bases computations in finite fields", PASCO 2010): after
//! it a row has entries only in the columns without a pivot, and those entries are a dense
//! matrix, far smaller than the whole.

use super::monomial::{Mono, Table};
use crate::math::matrix::ModMatrix;

/// A polynomial of the computation: its monomials, the greatest first, and their coefficients,
/// the leading one 1.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Poly {
    pub(super) mons: Vec<Mono>,
    pub(super) coeffs: Vec<u64>,
}

/// A sum of products of residues that is reduced only when it is read: it stays below `p²`, one
/// subtraction of `p²` after each product bringing it back, so that it is right for every prime
/// its width allows.
pub(super) trait Lazy: Copy + PartialEq {
    /// 0.
    const ZERO: Self;
    /// `p²`.
    fn square(p: u64) -> Self;
    /// The residue `x` as a sum.
    fn of(x: u64) -> Self;
    /// `self + a·b` for the residues `a` and `b`, kept below `p²`, which is `p2`.
    fn add_product(self, a: u64, b: u64, p2: Self) -> Self;
    /// The residue of the sum.
    fn residue(self, p: u64) -> u64;
}

/// One word, for the primes below `2^32`: `p²` is below `2^64`, and a sum below `p²` and a
/// product below `p²` may pass a word once, which the carry tells.
impl Lazy for u64 {
    const ZERO: u64 = 0;
    fn square(p: u64) -> u64 {
        debug_assert!(p >> 32 == 0);
        p * p
    }
    fn of(x: u64) -> u64 {
        x
    }
    #[inline(always)]
    fn add_product(self, a: u64, b: u64, p2: u64) -> u64 {
        let (s, over) = self.overflowing_add(a * b);
        if over || s >= p2 {
            s.wrapping_sub(p2)
        } else {
            s
        }
    }
    #[inline(always)]
    fn residue(self, p: u64) -> u64 {
        self % p
    }
}

/// Two words, for every prime of one word: `p²` is below `2^128`, and the sum is brought back
/// as in one word.
impl Lazy for u128 {
    const ZERO: u128 = 0;
    fn square(p: u64) -> u128 {
        u128::from(p) * u128::from(p)
    }
    fn of(x: u64) -> u128 {
        u128::from(x)
    }
    #[inline(always)]
    fn add_product(self, a: u64, b: u64, p2: u128) -> u128 {
        let (s, over) = self.overflowing_add(u128::from(a) * u128::from(b));
        if over || s >= p2 {
            s.wrapping_sub(p2)
        } else {
            s
        }
    }
    #[inline(always)]
    fn residue(self, p: u64) -> u64 {
        if self >> 64 == 0 {
            (self as u64) % p
        } else {
            (self % u128::from(p)) as u64
        }
    }
}

/// A row: a part of a basis element times a monomial. Its coefficients are those of the element
/// from the term `skip` on.
#[derive(Debug)]
struct Row {
    /// The monomials while the row is made, then their columns, ascending.
    cols: Vec<u32>,
    poly: usize,
    skip: usize,
}

/// What a row is: the monomial that multiplies, the basis element, and how many of its leading
/// terms are left out.
pub(super) type Spec = (Mono, usize, usize);

const NONE: u32 = u32::MAX;
const SEEN: u8 = 1;
const PIVOT: u8 = 2;

/// What the monomials are in the matrix being made, kept between the matrices.
#[derive(Debug, Default)]
pub(super) struct Scratch {
    /// For each monomial of the table: whether it is a column, and whether it has a pivot row.
    state: Vec<u8>,
    /// The column of each monomial that is one.
    col_of: Vec<u32>,
    buffer: Vec<u64>,
}

/// The matrix of a step.
#[derive(Debug)]
pub(super) struct Macaulay {
    /// The monomial of each column, the greatest first.
    columns: Vec<Mono>,
    /// The pivot row of each column, `NONE` where there is none.
    pivot_of: Vec<u32>,
    pivots: Vec<Row>,
    rest: Vec<Row>,
}

/// The monomials of a row.
fn multiply(table: &mut Table, polys: &[Poly], spec: Spec, buffer: &mut Vec<u64>) -> Row {
    let (m, poly, skip) = spec;
    let mons = &polys[poly].mons[skip..];
    let cols = if table.is_one(m) {
        mons.to_vec()
    } else {
        mons.iter().map(|&t| table.product(t, m, buffer)).collect()
    };
    Row { cols, poly, skip }
}

impl Macaulay {
    /// The matrix of the rows `pivots`, whose leading monomials differ and which are the pivot
    /// rows of their columns, and of the rows `rest`, which are to be reduced; and of the
    /// multiples of the basis elements `reducers` (a leading monomial and the element) that the
    /// symbolic preprocessing adds as pivot rows: one, of the first element whose leading
    /// monomial divides, for every monomial of a row that has no pivot row yet.
    pub(super) fn build(
        table: &mut Table,
        polys: &[Poly],
        reducers: &[(Mono, usize)],
        pivots: &[Spec],
        rest: &[Spec],
        scratch: &mut Scratch,
    ) -> Macaulay {
        let mut all: Vec<Mono> = Vec::new();
        let mut work: Vec<Mono> = Vec::new();
        let mut rows_p: Vec<Row> = Vec::with_capacity(pivots.len());
        let mut rows_r: Vec<Row> = Vec::with_capacity(rest.len());
        let Scratch {
            state,
            col_of,
            buffer,
        } = scratch;
        // Marks the monomials of a row as columns; the new ones wait for a pivot row.
        fn note(
            mons: &[Mono],
            state: &mut Vec<u8>,
            all: &mut Vec<Mono>,
            work: &mut Vec<Mono>,
            len: usize,
        ) {
            if state.len() < len {
                state.resize(len, 0);
            }
            for &m in mons {
                if state[m as usize] == 0 {
                    state[m as usize] = SEEN;
                    all.push(m);
                    work.push(m);
                }
            }
        }
        for &spec in pivots {
            let row = multiply(table, polys, spec, buffer);
            note(&row.cols, state, &mut all, &mut work, table.len());
            debug_assert_ne!(state[row.cols[0] as usize], PIVOT);
            state[row.cols[0] as usize] = PIVOT;
            rows_p.push(row);
        }
        for &spec in rest {
            let row = multiply(table, polys, spec, buffer);
            note(&row.cols, state, &mut all, &mut work, table.len());
            rows_r.push(row);
        }
        while let Some(m) = work.pop() {
            if state[m as usize] == PIVOT {
                continue;
            }
            let Some(&(lead, g)) = reducers.iter().find(|&&(lead, _)| table.divides(lead, m))
            else {
                continue;
            };
            let by = table.quotient(m, lead, buffer);
            let row = multiply(table, polys, (by, g, 0), buffer);
            debug_assert_eq!(row.cols[0], m);
            state[m as usize] = PIVOT;
            note(&row.cols[1..], state, &mut all, &mut work, table.len());
            rows_p.push(row);
        }
        all.sort_unstable_by(|&a, &b| table.compare(b, a));
        if col_of.len() < table.len() {
            col_of.resize(table.len(), NONE);
        }
        for (c, &m) in all.iter().enumerate() {
            col_of[m as usize] = c as u32;
        }
        let mut pivot_of = vec![NONE; all.len()];
        for (i, row) in rows_p.iter_mut().enumerate() {
            for m in &mut row.cols {
                *m = col_of[*m as usize];
            }
            pivot_of[row.cols[0] as usize] = i as u32;
        }
        for row in &mut rows_r {
            for m in &mut row.cols {
                *m = col_of[*m as usize];
            }
        }
        for &m in &all {
            state[m as usize] = 0;
        }
        Macaulay {
            columns: all,
            pivot_of,
            pivots: rows_p,
            rest: rows_r,
        }
    }

    /// The numbers of rows and of columns.
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.pivots.len() + self.rest.len(), self.columns.len())
    }

    /// Reduces a row by the pivot rows, in `acc`, a dense row of as many sums as the columns:
    /// afterwards it holds residues, 0 in every column with a pivot.
    fn reduce<A: Lazy>(&self, polys: &[Poly], row: &Row, p: u64, acc: &mut [A]) {
        let p2 = A::square(p);
        acc.fill(A::ZERO);
        let coeffs = &polys[row.poly].coeffs[row.skip..];
        for (&c, &x) in row.cols.iter().zip(coeffs) {
            acc[c as usize] = A::of(x);
        }
        let Some(&first) = row.cols.first() else {
            return;
        };
        for c in first as usize..acc.len() {
            if acc[c] == A::ZERO {
                continue;
            }
            let r = acc[c].residue(p);
            let at = self.pivot_of[c];
            if r == 0 || at == NONE {
                acc[c] = A::of(r);
                continue;
            }
            // The row minus `r` times the pivot row, whose leading coefficient is 1.
            acc[c] = A::ZERO;
            let pivot = &self.pivots[at as usize];
            let by = p - r;
            let coeffs = &polys[pivot.poly].coeffs[pivot.skip..];
            for (&d, &x) in pivot.cols[1..].iter().zip(&coeffs[1..]) {
                let d = d as usize;
                acc[d] = acc[d].add_product(by, x, p2);
            }
        }
    }

    /// The rows that are left of the rows to reduce: reduced by the pivot rows, and then among
    /// themselves to the reduced row echelon form by [`ModMatrix::rref`]. Each is a polynomial
    /// with the leading coefficient 1 whose leading monomial no leading monomial of the basis
    /// divides, and no two have the same; they come with the least leading monomial first.
    pub(super) fn new_rows<A: Lazy>(&self, polys: &[Poly], p: u64) -> Vec<Poly> {
        let free: Vec<usize> = (0..self.columns.len())
            .filter(|&c| self.pivot_of[c] == NONE)
            .collect();
        if free.is_empty() || self.rest.is_empty() {
            return Vec::new();
        }
        let mut acc = vec![A::ZERO; self.columns.len()];
        let mut dense: Vec<u64> = Vec::new();
        for row in &self.rest {
            self.reduce(polys, row, p, &mut acc);
            let at = dense.len();
            dense.extend(free.iter().map(|&c| acc[c].residue(p)));
            if dense[at..].iter().all(|&x| x == 0) {
                dense.truncate(at);
            }
        }
        let w = free.len();
        let rows = dense.len() / w;
        if rows == 0 {
            return Vec::new();
        }
        let (echelon, pivots) = ModMatrix::from_fn(rows, w, p, |i, j| dense[i * w + j]).rref();
        (0..pivots.len())
            .rev()
            .map(|i| {
                let row = echelon.row(i);
                let mut poly = Poly {
                    mons: Vec::new(),
                    coeffs: Vec::new(),
                };
                for (j, &x) in row.iter().enumerate().skip(pivots[i]) {
                    if x != 0 {
                        poly.mons.push(self.columns[free[j]]);
                        poly.coeffs.push(x);
                    }
                }
                poly
            })
            .collect()
    }

    /// The rows to reduce, each reduced by the pivot rows and no further: their normal forms
    /// by the reducers, as terms, the greatest monomial first.
    pub(super) fn remainders<A: Lazy>(&self, polys: &[Poly], p: u64) -> Vec<Poly> {
        let mut acc = vec![A::ZERO; self.columns.len()];
        self.rest
            .iter()
            .map(|row| {
                self.reduce(polys, row, p, &mut acc);
                let mut poly = Poly {
                    mons: Vec::new(),
                    coeffs: Vec::new(),
                };
                for (c, x) in acc.iter().enumerate() {
                    let x = x.residue(p);
                    if x != 0 {
                        poly.mons.push(self.columns[c]);
                        poly.coeffs.push(x);
                    }
                }
                poly
            })
            .collect()
    }
}
