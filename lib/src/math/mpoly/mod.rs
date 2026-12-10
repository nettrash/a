//! Polynomials in several variables: a [`MPolynomial<T>`] of a [`Ring<T>`], with coefficients
//! that are integers ([`Number`](crate::math::numbers::Number)), rationals
//! ([`Rational`](crate::math::rational::Rational)) or the residues of a prime (`u64` for a prime
//! of one word, [`Residue`] for any).
//!
//! A polynomial is sparse and distributed: its terms that are not zero, sorted by the ring's
//! monomial [`Order`] with the leading one first, the exponents of a term packed into words and
//! the coefficients in one vector.
//!
//! The module holds:
//!
//! * the arithmetic: sums, products by a heap or by packing into one variable, division by
//!   several divisors, values, substitutions, derivatives and the maps between the coefficient
//!   types;
//! * greatest common divisors ([`MPolynomial::gcd`]), resultants and discriminants, and
//!   square-free factorisations ([`SquareFree`]), for the coefficients of [`GcdCoefficient`];
//! * Gröbner bases over the fields of [`Field`]: [`groebner_basis`], by Faugère's F4 over a
//!   prime of one word and over the rationals and by Buchberger's algorithm over a prime of any
//!   size, and [`GroebnerBasis`] with normal forms, the dimension and the degree of an ideal,
//!   elimination and the operations on ideals;
//! * the change of the order of a basis of an ideal of dimension 0
//!   ([`GroebnerBasis::convert`]), minimal polynomials and the shape position;
//! * the solutions of a system with finitely many: [`solve`] over the rationals, with a rational
//!   parametrisation, exact rational solutions and real and complex ones in boxes that are
//!   certain, and [`solve_prime_field`] over a prime of one word.

mod arith;
mod coeff;
mod convert;
mod dense;
mod f4;
mod fglm;
mod gcd;
mod groebner;
mod heap;
mod ops;
mod resultant;
mod ring;
mod solve;
mod squarefree;
mod terms;
mod text;

pub use coeff::{Coefficient, Residue};
#[doc(hidden)]
pub use f4::f4_testing;
#[doc(hidden)]
pub use fglm::fglm_testing;
pub use gcd::GcdCoefficient;
pub use groebner::{Field, GroebnerBasis, elimination_ideal, groebner_basis};
pub use ring::{Order, Ring};
#[cfg(feature = "float")]
pub use solve::{ComplexBox, ComplexSolution};
pub use solve::{
    FieldPoints, Parametrisation, RealSolution, Solutions, ZeroDimensional, solve,
    solve_prime_field,
};
pub use squarefree::SquareFree;
pub use text::ParseMPolynomialError;

/// A polynomial in the variables of a [`Ring`], held sparsely: the terms that are not zero, the
/// leading one first.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring};
/// use a::math::numbers::Number;
///
/// let r = Ring::<Number>::new(&["x", "y", "z"], Order::Lex);
/// let p = r.parse("(x + y + z)^2 - x^2").unwrap();
/// assert_eq!(p.to_string(), "2*x*y + 2*x*z + y^2 + 2*y*z + z^2");
/// assert_eq!((p.len(), p.total_degree()), (5, Some(2)));
/// assert_eq!(p.degree(0), Some(1));
/// ```
#[derive(Clone, Debug)]
pub struct MPolynomial<T: Coefficient> {
    pub(crate) ring: Ring<T>,
    /// The width of a field of a term's key: 8, 16, 32 or 64 bits.
    pub(crate) bits: u32,
    /// The keys of the terms, each `words(bits)` words, the leading term first.
    pub(crate) keys: Vec<u64>,
    /// The coefficients, none of them 0, as many as the terms.
    pub(crate) coeffs: Vec<T>,
}
