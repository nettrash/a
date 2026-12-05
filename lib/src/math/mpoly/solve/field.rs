//! The zeros of a zero-dimensional ideal in a prime field of one word.

use super::super::MPolynomial;
use super::super::coeff::sealed::Coefficient as _;
use super::super::groebner::GroebnerBasis;
use crate::math::poly::ModPolynomial;

/// The polynomial in the variable `v` that `g`, free of the variables before `v`, is at the
/// values `point` of the variables after `v`.
fn specialised(g: &MPolynomial<u64>, v: usize, point: &[u64]) -> ModPolynomial {
    let ring = g.ring();
    let ctx = ring.ctx();
    let mut dense: Vec<u64> = Vec::new();
    for (c, e) in g.terms() {
        let mut value = *c;
        for (x, &power) in point.iter().zip(&e[v + 1..]) {
            for _ in 0..power {
                value = u64::mul(ctx, &value, x);
            }
        }
        let k = usize::try_from(e[v]).expect("a degree that fits");
        if dense.len() <= k {
            dense.resize(k + 1, 0);
        }
        dense[k] = u64::add(ctx, &dense[k], &value);
    }
    ModPolynomial::from_u64(&dense, ctx.p)
}

/// The zeros with coordinates in the field of the ideal of the lexicographic basis `lex`, a
/// zero-dimensional one, sorted.
///
/// The polynomials of a lexicographic basis in the variables from `v` on generate the part of
/// the ideal in those variables. From the last variable to the first: at each zero of the part
/// in the later variables, the polynomials of the part in one more variable become polynomials
/// in that variable alone, and its values at the zeros that continue this one are the roots of
/// their greatest common divisor.
pub(crate) fn points(lex: &GroebnerBasis<u64>) -> Vec<Vec<u64>> {
    let n = lex.ring().variables();
    // The first variable of each polynomial.
    let first: Vec<usize> = lex
        .polynomials()
        .iter()
        .map(|g| {
            let degrees = g.degrees().expect("no polynomial of a basis is 0");
            degrees.iter().position(|&d| d > 0).unwrap_or(n)
        })
        .collect();
    let mut partial: Vec<Vec<u64>> = vec![Vec::new()];
    for v in (0..n).rev() {
        let mut next = Vec::new();
        for point in &partial {
            let mut common: Option<ModPolynomial> = None;
            for (g, _) in lex
                .polynomials()
                .iter()
                .zip(&first)
                .filter(|(_, f)| **f == v)
            {
                let s = specialised(g, v, point);
                common = Some(match common {
                    None => s,
                    Some(c) => c.gcd(&s),
                });
            }
            let common =
                common.expect("a zero-dimensional ideal has a polynomial for each variable");
            if common.is_zero() {
                continue;
            }
            for (root, _) in common.roots() {
                let mut longer = Vec::with_capacity(point.len() + 1);
                longer.push(u64::try_from(&root).expect("a residue of one word"));
                longer.extend_from_slice(point);
                next.push(longer);
            }
        }
        partial = next;
    }
    partial.sort();
    partial
}
