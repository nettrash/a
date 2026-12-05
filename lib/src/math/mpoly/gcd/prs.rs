//! The subresultant sequence of remainders in one variable, with coefficients that are
//! polynomials in the others: a greatest common divisor and a resultant that need nothing of
//! the coefficients but exact divisions.

use super::{GcdCoefficient, How, content_with};
use crate::math::mpoly::MPolynomial;
use crate::math::mpoly::coeff::Coefficient;

/// The coefficients of the powers of the variable `v`, the constant first; empty for 0.
fn dense<T: Coefficient>(p: &MPolynomial<T>, v: usize) -> Vec<MPolynomial<T>> {
    let parts = p.coefficients_in(v);
    let Some(top) = parts.first().map(|part| part.0) else {
        return Vec::new();
    };
    let top = usize::try_from(top).expect("a degree that fits");
    let mut out = vec![p.ring.zero(); top + 1];
    for (k, c) in parts {
        out[k as usize] = c;
    }
    out
}

/// The polynomial of the coefficients `c` of the powers of the variable `v`.
fn sparse<T: Coefficient>(
    like: &MPolynomial<T>,
    v: usize,
    c: Vec<MPolynomial<T>>,
) -> MPolynomial<T> {
    let parts: Vec<(u64, MPolynomial<T>)> = c
        .into_iter()
        .enumerate()
        .filter(|(_, x)| !x.is_zero())
        .map(|(k, x)| (k as u64, x))
        .collect();
    like.ring.from_coefficients_in(v, &parts)
}

/// The pseudo-remainder: `lc(b)^(deg a - deg b + 1)·a` modulo `b`, for `deg a ≥ deg b`.
fn pseudo_remainder<T: Coefficient>(
    a: &[MPolynomial<T>],
    b: &[MPolynomial<T>],
) -> Vec<MPolynomial<T>> {
    let db = b.len() - 1;
    let lead = &b[db];
    let mut r = a.to_vec();
    for i in (db..a.len()).rev() {
        // r ← lc(b)·r - rᵢ·x^(i - db)·b, which has no power i.
        let top = r.pop().expect("a coefficient");
        for x in &mut r {
            *x = &*x * lead;
        }
        if !top.is_zero() {
            for (k, y) in b[..db].iter().enumerate() {
                r[i - db + k] = &r[i - db + k] - &(&top * y);
            }
        }
    }
    while r.last().is_some_and(MPolynomial::is_zero) {
        r.pop();
    }
    r
}

/// The `h` of the next step: `g^δ / h^(δ - 1)`.
fn step<T: Coefficient>(g: &MPolynomial<T>, h: MPolynomial<T>, delta: usize) -> MPolynomial<T> {
    match delta {
        0 => h,
        1 => g.clone(),
        _ => g
            .pow(delta as u64)
            .div_exact(&h.pow(delta as u64 - 1))
            .expect("an exact step of the subresultant sequence"),
    }
}

/// The remainder `r` divided by `g·h^δ`, as the sequence divides it.
fn reduce<T: Coefficient>(
    r: Vec<MPolynomial<T>>,
    g: &MPolynomial<T>,
    h: &MPolynomial<T>,
    delta: usize,
) -> Vec<MPolynomial<T>> {
    let divisor = g * &h.pow(delta as u64);
    r.iter()
        .map(|x| {
            x.div_exact(&divisor)
                .expect("an exact step of the subresultant sequence")
        })
        .collect()
}

/// The greatest common divisor of `a` and `b`, neither 0, both with the first variable: that
/// of the contents with respect to it, times the primitive part of the last remainder of the
/// subresultant sequence of the primitive parts.
pub(crate) fn gcd<T: GcdCoefficient>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    how: How,
) -> Option<MPolynomial<T>> {
    let (ca, cb) = (content_with(a, 0, how)?, content_with(b, 0, how)?);
    let c = T::gcd_of(&ca, &cb, how)?;
    let mut p = dense(&a.div_exact(&ca).expect("the content divides"), 0);
    let mut q = dense(&b.div_exact(&cb).expect("the content divides"), 0);
    if p.len() < q.len() {
        core::mem::swap(&mut p, &mut q);
    }
    let (mut g, mut h) = (a.ring.one(), a.ring.one());
    loop {
        let delta = p.len() - q.len();
        let r = pseudo_remainder(&p, &q);
        if r.is_empty() {
            break;
        }
        if r.len() == 1 {
            // A remainder without the variable: the primitive parts have no common divisor.
            return Some(c);
        }
        p = core::mem::replace(&mut q, reduce(r, &g, &h, delta));
        g = p.last().expect("not zero").clone();
        h = step(&g, h, delta);
    }
    let last = sparse(a, 0, q);
    let content = content_with(&last, 0, how)?;
    Some(&c * &last.div_exact(&content).expect("the content divides"))
}

/// The resultant with respect to the variable `v` of `a` and `b`, both of a degree of at
/// least 1 in it: the last term of the subresultant sequence, with the sign of the exchanges.
pub(crate) fn resultant<T: Coefficient>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    v: usize,
) -> MPolynomial<T> {
    let (mut p, mut q) = (dense(a, v), dense(b, v));
    let mut negative = false;
    if p.len() < q.len() {
        core::mem::swap(&mut p, &mut q);
        // Both degrees odd: the exchange turns the sign over.
        negative = p.len() % 2 == 0 && q.len() % 2 == 0;
    }
    let (mut g, mut h) = (a.ring.one(), a.ring.one());
    while q.len() > 1 {
        let delta = p.len() - q.len();
        if p.len() % 2 == 0 && q.len() % 2 == 0 {
            negative = !negative;
        }
        let r = pseudo_remainder(&p, &q);
        if r.is_empty() {
            return a.ring.zero();
        }
        p = core::mem::replace(&mut q, reduce(r, &g, &h, delta));
        g = p.last().expect("not zero").clone();
        h = step(&g, h, delta);
    }
    // lc(q)^deg p / h^(deg p - 1)
    let r = step(&q[0], h, p.len() - 1);
    if negative { -r } else { r }
}
