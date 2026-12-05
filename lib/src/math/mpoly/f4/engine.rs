//! Faugère's F4 over the field of a prime of one word ("A new efficient algorithm for computing
//! Gröbner bases (F4)", JPAA 1999): the critical pairs of the least degree are reduced together,
//! as the rows of one matrix, and the rows that are left with a new leading monomial join the
//! basis; when no pair is left the basis is a Gröbner basis, and it is reduced.

use super::matrix::{Lazy, Macaulay, Poly, Scratch, Spec};
use super::monomial::{Mono, Shape, Table};
use super::pairs::Pairs;

/// The terms of a polynomial: the fields of each monomial and its coefficient.
pub(super) type Terms = Vec<(Vec<u64>, u64)>;

/// What a computation did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WordStats {
    /// The matrices reduced: the steps of the algorithm.
    pub matrices: usize,
    /// The critical pairs that were reduced, after the criteria.
    pub pairs: usize,
    /// The elements that joined the basis, the generators among them.
    pub elements: usize,
    /// The rows that were reduced to zero.
    pub zero_rows: usize,
    /// The rows and the columns of the matrix with the most columns.
    pub largest: (usize, usize),
}

struct Engine<'a> {
    p: u64,
    table: Table,
    polys: Vec<Poly>,
    pairs: Pairs,
    scratch: Scratch,
    stats: &'a mut WordStats,
}

/// The inverse of the residue `a`, which is not 0, modulo the prime `p`.
pub(super) fn inverse(a: u64, p: u64) -> u64 {
    // Euclid's algorithm, the cofactors of `a` kept modulo `p`.
    let (mut r0, mut r1) = (p, a);
    let (mut t0, mut t1) = (0u64, 1u64);
    while r1 != 0 {
        let q = r0 / r1;
        (r0, r1) = (r1, r0 - q * r1);
        let qt = (u128::from(q) * u128::from(t1) % u128::from(p)) as u64;
        let t2 = if t0 >= qt { t0 - qt } else { p - (qt - t0) };
        (t0, t1) = (t1, t2);
    }
    debug_assert_eq!(r0, 1, "the modulus is a prime");
    t0
}

/// `a·b mod p`.
pub(super) fn mul(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

impl Engine<'_> {
    /// The reduced Gröbner basis: the steps of F4 with the sums of the rows in `A`.
    fn run<A: Lazy>(mut self, generators: Vec<Poly>) -> (Vec<Poly>, Table) {
        for g in generators {
            if self.add(g, None) {
                return self.one();
            }
        }
        while !self.pairs.pairs.is_empty() {
            let (degree, chosen) = self.pairs.select();
            self.stats.matrices += 1;
            self.stats.pairs += chosen.len();
            // The two halves of every pair, each once; of the halves of one least common
            // multiple the first is the pivot row of its column and the others are reduced.
            let mut halves: Vec<(Mono, usize)> = chosen
                .iter()
                .flat_map(|q| [(q.lcm, q.i), (q.lcm, q.j)])
                .collect();
            halves.sort_unstable();
            halves.dedup();
            let mut buffer = Vec::new();
            let (mut pivots, mut rest): (Vec<Spec>, Vec<Spec>) = (Vec::new(), Vec::new());
            for (at, &(lcm, g)) in halves.iter().enumerate() {
                let by = self.table.quotient(lcm, self.pairs.lead[g], &mut buffer);
                if at == 0 || halves[at - 1].0 != lcm {
                    pivots.push((by, g, 0));
                } else {
                    rest.push((by, g, 0));
                }
            }
            let matrix = self.matrix(&pivots, &rest);
            let fresh = matrix.new_rows::<A>(&self.polys, self.p);
            self.stats.zero_rows += rest.len() - fresh.len();
            let sugar = (!self.table.shape.graded).then_some(degree);
            for g in fresh {
                if self.add(g, sugar) {
                    return self.one();
                }
            }
        }
        self.reduced::<A>()
    }

    /// The matrix of these rows, with the multiples of the basis elements that are not
    /// redundant as the pivot rows of the symbolic preprocessing.
    fn matrix(&mut self, pivots: &[Spec], rest: &[Spec]) -> Macaulay {
        let reducers: Vec<(Mono, usize)> = (0..self.polys.len())
            .filter(|&i| !self.pairs.redundant[i])
            .map(|i| (self.pairs.lead[i], i))
            .collect();
        let matrix = Macaulay::build(
            &mut self.table,
            &self.polys,
            &reducers,
            pivots,
            rest,
            &mut self.scratch,
        );
        let shape = matrix.shape();
        if shape.1 > self.stats.largest.1 {
            self.stats.largest = shape;
        }
        matrix
    }

    /// Adds an element to the basis, with its pairs; its sugar is `sugar`, or its degree.
    /// Tells whether it is the constant 1.
    fn add(&mut self, g: Poly, sugar: Option<u64>) -> bool {
        let lead = g.mons[0];
        let sugar = sugar.unwrap_or_else(|| {
            g.mons
                .iter()
                .map(|&m| self.table.degree(m))
                .max()
                .expect("a term")
        });
        self.polys.push(g);
        self.stats.elements += 1;
        self.pairs.update(&mut self.table, lead, sugar);
        self.table.is_one(lead)
    }

    /// The basis of the whole ring.
    fn one(mut self) -> (Vec<Poly>, Table) {
        let zero = vec![0; self.table.shape.fields()];
        let one = self.table.intern(&zero);
        self.finish(vec![Poly {
            mons: vec![one],
            coeffs: vec![1],
        }])
    }

    /// The reduced basis of a Gröbner basis: the elements whose leading monomial no other's
    /// divides, each with its other terms replaced by their normal form.
    fn reduced<A: Lazy>(mut self) -> (Vec<Poly>, Table) {
        let n = self.polys.len();
        let active: Vec<usize> = (0..n).filter(|&i| !self.pairs.redundant[i]).collect();
        for &i in &active {
            let lead = self.pairs.lead[i];
            // Of two elements with one leading monomial the later stays.
            if active.iter().any(|&j| {
                j != i && !self.pairs.redundant[j] && self.table.divides(self.pairs.lead[j], lead)
            }) {
                self.pairs.redundant[i] = true;
            }
        }
        let minimal: Vec<usize> = (0..n).filter(|&i| !self.pairs.redundant[i]).collect();
        let zero = vec![0; self.table.shape.fields()];
        let one = self.table.intern(&zero);
        let tails: Vec<Spec> = minimal.iter().map(|&i| (one, i, 1)).collect();
        let matrix = self.matrix(&[], &tails);
        let remainders = matrix.remainders::<A>(&self.polys, self.p);
        let mut out: Vec<Poly> = minimal
            .iter()
            .zip(remainders)
            .map(|(&i, mut r)| {
                r.mons.insert(0, self.pairs.lead[i]);
                r.coeffs.insert(0, 1);
                r
            })
            .collect();
        out.sort_by(|a, b| self.table.compare(a.mons[0], b.mons[0]));
        self.finish(out)
    }

    fn finish(self, out: Vec<Poly>) -> (Vec<Poly>, Table) {
        (out, self.table)
    }
}

/// The polynomials of these terms in a new table: the zero ones left out, each divided by its
/// leading coefficient, none twice, the one of the least leading monomial first.
fn prepare(shape: &Shape, p: u64, generators: &[Terms]) -> (Table, Vec<Poly>) {
    let mut table = Table::new(shape.clone());
    let mut polys: Vec<Poly> = Vec::new();
    for g in generators {
        let mut terms: Vec<(Mono, u64)> = g
            .iter()
            .filter(|t| t.1 != 0)
            .map(|(f, c)| (table.intern(f), *c))
            .collect();
        if terms.is_empty() {
            continue;
        }
        terms.sort_unstable_by(|a, b| table.compare(b.0, a.0));
        let inv = inverse(terms[0].1, p);
        let poly = Poly {
            mons: terms.iter().map(|t| t.0).collect(),
            coeffs: terms.iter().map(|t| mul(t.1, inv, p)).collect(),
        };
        if !polys.contains(&poly) {
            polys.push(poly);
        }
    }
    polys.sort_by(|a, b| table.compare(a.mons[0], b.mons[0]));
    (table, polys)
}

/// The terms of the polynomials of a table.
fn terms_of(table: &Table, polys: &[Poly]) -> Vec<Terms> {
    polys
        .iter()
        .map(|g| {
            g.mons
                .iter()
                .zip(&g.coeffs)
                .map(|(&m, &c)| (table.get(m).to_vec(), c))
                .collect()
        })
        .collect()
}

/// The reduced Gröbner basis of the ideal of `generators` over the field of the prime `p`, for
/// the order of `shape`: the elements with the leading coefficient 1, the one of the least
/// leading monomial first, the terms of each from the leading one down. The generators' terms
/// may come in any order; their monomials differ, and their coefficients are residues.
pub(super) fn basis(
    shape: &Shape,
    p: u64,
    generators: &[Terms],
    stats: &mut WordStats,
) -> Vec<Terms> {
    let (table, polys) = prepare(shape, p, generators);
    let engine = Engine {
        p,
        table,
        polys: Vec::new(),
        pairs: Pairs::default(),
        scratch: Scratch::default(),
        stats,
    };
    let (out, table) = if p >> 32 == 0 {
        engine.run::<u64>(polys)
    } else {
        engine.run::<u128>(polys)
    };
    terms_of(&table, &out)
}

/// The reduced Gröbner basis of the ideal of `elements`, which are a Gröbner basis of it: the
/// last step of [`basis`] alone.
pub(super) fn reduced(
    shape: &Shape,
    p: u64,
    elements: &[Terms],
    stats: &mut WordStats,
) -> Vec<Terms> {
    let (table, polys) = prepare(shape, p, elements);
    let mut pairs = Pairs::default();
    for g in &polys {
        pairs.lead.push(g.mons[0]);
        pairs.sugar.push(0);
        pairs.redundant.push(false);
    }
    let engine = Engine {
        p,
        table,
        polys,
        pairs,
        scratch: Scratch::default(),
        stats,
    };
    let (out, table) = if p >> 32 == 0 {
        engine.reduced::<u64>()
    } else {
        engine.reduced::<u128>()
    };
    terms_of(&table, &out)
}
