//! The minimal polynomial of an element of the quotient by a zero-dimensional ideal, and the
//! eliminant of a variable: linear algebra on the powers of the element.

use super::super::MPolynomial;
use super::super::coeff::WordPrime;
use super::super::fglm::{Echelon, Frame, Modular, Tables, lift, residue};
use super::super::groebner::{Field, GroebnerBasis};
use crate::math::rational::Rational;

/// The minimal polynomial of the class of `h`, monic, the constant first: the vectors of the
/// powers `1, h, h², …` are taken until one depends on those before it.
pub(crate) fn of_tables<T: Field>(
    frame: &Frame,
    tables: &Tables<T>,
    h: &[(T, Vec<u64>)],
) -> Vec<T> {
    let ctx = &tables.ctx;
    let mut echelon = Echelon::new(ctx, frame.dimension());
    let mut power = tables.one(frame);
    loop {
        if let Some(tail) = echelon.insert(power.clone()) {
            let mut out: Vec<T> = tail.iter().map(|x| T::neg(ctx, x)).collect();
            out.push(T::one(ctx));
            return out;
        }
        power = tables.times_polynomial(frame, h, &power);
    }
}

/// The terms of a polynomial, as the tables take them.
fn terms<T: Field>(h: &MPolynomial<T>) -> Vec<(T, Vec<u64>)> {
    h.terms().map(|(c, e)| (c.clone(), e)).collect()
}

/// The minimal polynomial with the arithmetic of the coefficients themselves; `None` unless
/// the ideal is zero-dimensional.
pub(crate) fn exact<T: Field>(basis: &GroebnerBasis<T>, h: &MPolynomial<T>) -> Option<Vec<T>> {
    let frame = Frame::new(basis)?;
    let tables = Tables::new(&frame, basis.ring().ctx(), &frame.tails(basis));
    Some(of_tables(&frame, &tables, &terms(h)))
}

/// The same over the rationals, modulo primes.
///
/// The shape of an image is its degree. Powers that are independent modulo a prime are
/// independent, so the greater degree is the luckier, and an image of the degree of the
/// rationals is the polynomial of the rationals modulo the prime. The candidate `f` is proved
/// by the normal form of `f(h)`, which is 0: the minimal polynomial divides `f`, and it is of
/// no smaller degree, as the powers below that degree are independent modulo a prime.
pub(crate) fn rational(
    basis: &GroebnerBasis<Rational>,
    h: &MPolynomial<Rational>,
) -> Option<Vec<Rational>> {
    let modular = Modular::new(basis)?;
    let h_terms = terms(h);
    let ring = basis.ring();
    let (degree, mut values) = lift(
        |p| {
            let ctx = WordPrime::new(p);
            let h_p = h_terms
                .iter()
                .map(|(c, e)| Some((residue(&ctx, c)?, e.clone())))
                .collect::<Option<Vec<_>>>()?;
            let tables = modular.tables(p)?;
            let mut found = of_tables(&modular.frame, &tables, &h_p);
            found.pop();
            Some((found.len(), found))
        },
        |a, b| b.cmp(a),
        |_, values| {
            // Horner's rule in the quotient.
            let mut acc = ring.one();
            for c in values.iter().rev() {
                acc = basis.normal_form(&(&(&acc * h) + &ring.constant(c.clone())));
            }
            acc.is_zero()
        },
    );
    debug_assert_eq!(degree, values.len());
    values.push(Rational::from_integer(1u8.into()));
    Some(values)
}
