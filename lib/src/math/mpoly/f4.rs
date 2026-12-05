//! Gröbner bases by Faugère's F4: over the field of a prime of one word, and over the rationals
//! by the multi-modular method.
//!
//! [`f4_word`] reduces the critical pairs of the least degree together, as the rows of a matrix
//! whose columns are monomials ([`engine`], [`matrix`]), with the pairs kept by Gebauer and
//! Möller's criteria ([`pairs`]) and the monomials held once in a table ([`monomial`]).
//! [`f4_rational`] runs it modulo primes, joins the results and proves the basis ([`modular`]).

mod engine;
mod homogeneous;
mod matrix;
mod modular;
mod monomial;
mod pairs;

use super::MPolynomial;
use super::ring::Ring;
use crate::math::rational::Rational;
use engine::{Terms, WordStats};
use monomial::Shape;

/// The reduced Gröbner basis over the field of the prime `p` of the ideal of the polynomials of
/// these terms, for the order of `shape`.
///
/// For an order that compares a degree first, and for homogeneous generators, it is F4 as it
/// is. For the other orders (the lexicographic one, the orders of several blocks) the rows of
/// a matrix have no bound on their degrees, and their reduction to the end, which F4 does,
/// makes matrices that grow out of all proportion: generators that are not homogeneous are made
/// so by one more variable, the basis is found for them, where every matrix is of one degree,
/// and then the variable is put to 1 and the basis reduced.
fn modulo(shape: &Shape, p: u64, generators: &[Terms], stats: &mut WordStats) -> Vec<Terms> {
    let degrees = homogeneous::degrees(shape, generators);
    if shape.graded || degrees.iter().all(|d| d.1) {
        return engine::basis(shape, p, generators, stats);
    }
    let lifted: Vec<Terms> = generators
        .iter()
        .zip(&degrees)
        .map(|(g, d)| homogeneous::homogenise(shape, d.0, g))
        .collect();
    let found = engine::basis(&homogeneous::homogeneous_shape(shape), p, &lifted, stats);
    let plain: Vec<Terms> = found
        .iter()
        .map(|g| g.iter().map(|(f, c)| (homogeneous::plain(f), *c)).collect())
        .collect();
    engine::reduced(shape, p, &plain, stats)
}

/// [`f4_word`], and what the computation did.
fn word_with_stats(
    ring: &Ring<u64>,
    generators: &[MPolynomial<u64>],
) -> (Vec<MPolynomial<u64>>, WordStats) {
    for g in generators {
        ring.same(&g.ring);
    }
    let shape = Shape::of(ring);
    let (width, rows) = (shape.fields(), ring.d.rows.len());
    let terms: Vec<Terms> = generators
        .iter()
        .map(|g| {
            (0..g.len())
                .map(|i| {
                    let mut f = g.fields(i);
                    f.resize(width, 0);
                    (f, g.coeffs[i])
                })
                .collect()
        })
        .collect();
    let mut stats = WordStats::default();
    let basis = modulo(&shape, ring.ctx().p, &terms, &mut stats)
        .into_iter()
        .map(|g| {
            let terms = g
                .into_iter()
                .map(|(f, c)| (f[..rows].to_vec(), c))
                .collect();
            MPolynomial::from_fields(ring, terms)
        })
        .collect();
    (basis, stats)
}

/// The reduced Gröbner basis of the ideal of `generators` for the ring's order, by F4:
/// monic, sorted by leading monomial with the smallest first; empty for the zero ideal.
///
/// # Panics
///
/// Panics if a generator is of another ring, or if an exponent of the computation passes 64
/// bits.
pub(crate) fn f4_word(ring: &Ring<u64>, generators: &[MPolynomial<u64>]) -> Vec<MPolynomial<u64>> {
    word_with_stats(ring, generators).0
}

/// The same over the rationals by the multi-modular method, verified before it is returned.
///
/// # Panics
///
/// As [`f4_word`].
pub(crate) fn f4_rational(
    ring: &Ring<Rational>,
    generators: &[MPolynomial<Rational>],
) -> Vec<MPolynomial<Rational>> {
    modular::basis(ring, generators, &[]).0
}

/// The two functions for the tests of this crate, which are outside it. Not a part of the
/// library's interface: the public `groebner_basis` is.
#[doc(hidden)]
pub mod f4_testing {
    pub use super::engine::WordStats;
    pub use super::modular::RationalStats;
    use super::{MPolynomial, Rational, Ring};

    /// The reduced Gröbner basis over the field of a prime of one word, by F4: the crate's
    /// `f4_word`.
    pub fn word(ring: &Ring<u64>, generators: &[MPolynomial<u64>]) -> Vec<MPolynomial<u64>> {
        super::f4_word(ring, generators)
    }

    /// The same, and what the computation did.
    pub fn word_with_stats(
        ring: &Ring<u64>,
        generators: &[MPolynomial<u64>],
    ) -> (Vec<MPolynomial<u64>>, WordStats) {
        super::word_with_stats(ring, generators)
    }

    /// The reduced Gröbner basis over the rationals, by the multi-modular method: the crate's
    /// `f4_rational`.
    pub fn rational(
        ring: &Ring<Rational>,
        generators: &[MPolynomial<Rational>],
    ) -> Vec<MPolynomial<Rational>> {
        super::f4_rational(ring, generators)
    }

    /// The same with the primes `primes` taken first, before the
    /// primes below `2^62`, and what the computation did.
    ///
    /// # Panics
    ///
    /// Panics if one of `primes` is not a prime.
    pub fn rational_with_primes(
        ring: &Ring<Rational>,
        generators: &[MPolynomial<Rational>],
        primes: &[u64],
    ) -> (Vec<MPolynomial<Rational>>, RationalStats) {
        super::modular::basis(ring, generators, primes)
    }
}
