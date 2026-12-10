//! Polynomials made homogeneous by one more variable, and back.
//!
//! The new variable is the least. The order of the homogeneous polynomials compares the degrees
//! first and then the monomials without the new variable by the order given, so the leading
//! term of a homogeneous polynomial is that of the polynomial it comes from, and a Gröbner
//! basis of homogeneous generators, with the new variable put to 1, is a Gröbner basis for the
//! order given of the ideal of the generators with the variable put to 1.

use super::monomial::Shape;

/// The shape of the keys of the homogeneous polynomials in the variables of `shape` and one
/// more: the degree first, then the fields of `shape`, which do not see the new variable, then
/// its exponent.
pub(super) fn homogeneous_shape(shape: &Shape) -> Shape {
    let n = shape.var_field.len();
    let mut rows = vec![vec![1u64; n + 1]];
    let mut inverted = vec![false];
    for (row, &inv) in shape.rows.iter().zip(&shape.inverted) {
        let mut w = row.clone();
        w.push(0);
        rows.push(w);
        inverted.push(inv);
    }
    let mut last = vec![0u64; n + 1];
    last[n] = 1;
    rows.push(last);
    inverted.push(false);
    let mut var_field: Vec<usize> = shape.var_field.iter().map(|&f| f + 1).collect();
    var_field.push(rows.len() - 1);
    Shape::new(rows, inverted, var_field)
}

/// The degree of each polynomial of terms in the shape `own`, and whether all its terms have
/// that degree.
pub(super) fn degrees<C>(own: &Shape, polys: &[Vec<(Vec<u64>, C)>]) -> Vec<(u64, bool)> {
    polys
        .iter()
        .map(|g| {
            let top = g.iter().map(|t| own.degree(&t.0)).max().unwrap_or(0);
            (top, g.iter().all(|t| own.degree(&t.0) == top))
        })
        .collect()
}

/// The terms of a polynomial of the degree `top` made homogeneous, in the shape of
/// [`homogeneous_shape`].
pub(super) fn homogenise<C: Clone>(
    own: &Shape,
    top: u64,
    terms: &[(Vec<u64>, C)],
) -> Vec<(Vec<u64>, C)> {
    terms
        .iter()
        .map(|(f, c)| {
            let mut h = Vec::with_capacity(f.len() + 2);
            h.push(top);
            h.extend_from_slice(f);
            h.push(top - own.degree(f));
            (h, c.clone())
        })
        .collect()
}

/// The fields in the shape `own` of a monomial of the homogeneous shape, the new variable put
/// to 1.
pub(super) fn plain(f: &[u64]) -> Vec<u64> {
    f[1..f.len() - 1].to_vec()
}
