//! The greatest common divisor over the integers: the heuristic of the values at a large
//! integer, and the images modulo primes of one word joined by the Chinese remainder theorem.

use super::sealed::Domain;
use super::{How, dense0, from_dense0, prs};
use crate::math::mpoly::MPolynomial;
use crate::math::mpoly::coeff::sealed::Coefficient as _;
use crate::math::mpoly::coeff::{Coefficient, WordPrime};
use crate::math::mpoly::ring::Ring;
use crate::math::numbers::Number;
use crate::math::poly::Polynomial;
use crate::math::poly::gcd::zz::Primes;
use std::collections::BTreeMap;

/// The rule takes the heuristic where the bits of a value of both operands, about those of a
/// coefficient times the product of the degrees plus one, are at most this.
const HEURISTIC_BITS: u128 = 1 << 15;
/// The operands are dense when they have together at least one monomial in this many of their
/// boxes of degrees.
const DENSE_ONE_IN: u128 = 4;
/// The heuristic gives up where a value would pass this many bits.
const HEURISTIC_LIMIT: u128 = 1 << 22;
/// How many candidates of the heuristic may fail to divide, over all the variables.
const HEURISTIC_TRIES: usize = 6;

/// The greatest absolute value of a coefficient; 0 for 0.
fn height(p: &MPolynomial<Number>) -> Number {
    p.coeffs.iter().map(Number::abs).max().unwrap_or_default()
}

/// The ring of the residues of the prime `p` with the variables and the order of `ring`.
pub(crate) fn prime_ring<T: Coefficient>(ring: &Ring<T>, p: u64) -> Ring<u64> {
    let names: Vec<&str> = ring.d.names.iter().map(String::as_str).collect();
    Ring::with_context(&names, ring.d.order.clone(), WordPrime::new(p))
}

/// The integer polynomial that images modulo primes of one word determine, joined one prime
/// at a time: every coefficient is held between minus a half and a half of the product of the
/// primes so far.
pub(crate) struct Lift {
    /// The coefficient of each monomial, by its exponents.
    terms: BTreeMap<Vec<u64>, Number>,
    /// The product of the primes.
    modulus: Number,
}

impl Lift {
    /// Nothing yet: the modulus 1.
    pub(crate) fn new() -> Lift {
        Lift {
            terms: BTreeMap::new(),
            modulus: Number::from(1u8),
        }
    }

    /// The product of the primes so far.
    pub(crate) fn modulus(&self) -> &Number {
        &self.modulus
    }

    /// One more image, `scale·image` modulo its odd prime, which no image before had; whether
    /// the polynomial held had that image already, so that nothing changed.
    pub(crate) fn join(&mut self, image: &MPolynomial<u64>, scale: u64) -> bool {
        let ctx = image.ring.ctx();
        let (p, m) = (ctx.p, &ctx.m);
        let inverse = m
            .inv(u64::from_number(ctx, &self.modulus))
            .expect("a prime that no image before had");
        let mut rest: BTreeMap<Vec<u64>, u64> =
            image.terms().map(|(c, e)| (e, m.mul(*c, scale))).collect();
        // x ← x + M·t with t = (r - x) / M modulo p, between -p/2 and p/2.
        let step = |x: u64, r: u64| -> Option<Number> {
            let t = m.mul(m.sub(r, x), inverse);
            match t {
                0 => None,
                t if t > p / 2 => Some(-(&self.modulus * &Number::from(p - t))),
                t => Some(&self.modulus * &Number::from(t)),
            }
        };
        let mut same = true;
        for (e, x) in &mut self.terms {
            let r = rest.remove(e).unwrap_or(0);
            if let Some(d) = step(u64::from_number(ctx, x), r) {
                same = false;
                *x += d;
            }
        }
        for (e, r) in rest {
            if let Some(d) = step(0, r) {
                same = false;
                self.terms.insert(e, d);
            }
        }
        self.modulus *= Number::from(p);
        same
    }

    /// The polynomial held, in `ring`.
    pub(crate) fn polynomial(&self, ring: &Ring<Number>) -> MPolynomial<Number> {
        let terms = self
            .terms
            .iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(e, c)| (ring.fields(e), c.clone()))
            .collect();
        MPolynomial::from_fields(ring, terms)
    }
}

/// The greatest common divisor of `a` and `b` as [`super::Kernel::kernel`] takes them, over
/// the integers.
pub(crate) fn kernel(
    a: &MPolynomial<Number>,
    b: &MPolynomial<Number>,
    how: How,
) -> Option<MPolynomial<Number>> {
    let ring = &a.ring;
    match how {
        How::Heuristic => heuristic(a, b),
        _ if ring.variables() == 1 => {
            let g = Polynomial::new(dense0(a)).gcd(&Polynomial::new(dense0(b)));
            Some(from_dense0(ring, g.coeffs()))
        }
        How::Prs => prs::gcd(a, b, how),
        How::Auto if suits(a, b) => heuristic(a, b).or_else(|| modular(a, b, how)),
        _ => modular(a, b, how),
    }
}

/// The bits of the values of the heuristic, about: those of the lesser height plus two, times
/// the product of the greater degrees plus one.
fn size(a: &MPolynomial<Number>, b: &MPolynomial<Number>) -> u128 {
    let bits = u128::from(height(a).bits().min(height(b).bits())) + 2;
    let (da, db) = (
        a.degrees().unwrap_or_default(),
        b.degrees().unwrap_or_default(),
    );
    da.iter().zip(&db).fold(bits, |s, (&x, &y)| {
        s.saturating_mul(u128::from(x.max(y)) + 1)
    })
}

/// The product of the degrees plus one of `p`: the monomials of its box.
fn box_of(p: &MPolynomial<Number>) -> u128 {
    p.degrees()
        .unwrap_or_default()
        .iter()
        .fold(1u128, |s, &d| s.saturating_mul(u128::from(d) + 1))
}

/// Whether the rule takes the heuristic: the values have at most [`HEURISTIC_BITS`] bits, or
/// the operands are dense, with together at least one monomial in [`DENSE_ONE_IN`] of their
/// boxes, and the values have at most [`HEURISTIC_LIMIT`] bits.
fn suits(a: &MPolynomial<Number>, b: &MPolynomial<Number>) -> bool {
    let size = size(a, b);
    let terms = (a.len() + b.len()) as u128;
    let dense = terms.saturating_mul(DENSE_ONE_IN) >= box_of(a).saturating_add(box_of(b));
    size <= HEURISTIC_BITS || (dense && size <= HEURISTIC_LIMIT)
}

/// The heuristic greatest common divisor of `a` and `b`, or `None`: where the values would
/// pass [`HEURISTIC_LIMIT`] bits, or after [`HEURISTIC_TRIES`] candidates that do not divide.
fn heuristic(a: &MPolynomial<Number>, b: &MPolynomial<Number>) -> Option<MPolynomial<Number>> {
    if size(a, b) > HEURISTIC_LIMIT {
        return None;
    }
    let mut tries = HEURISTIC_TRIES;
    values(a, b, a.ring.variables(), &mut tries)
}

/// The heuristic greatest common divisor of `a` and `b`, in which no variable from `k` on
/// occurs: with a positive leading coefficient, or `None` once `tries` candidates in all did
/// not divide.
///
/// For primitive `a` and `b` and an integer `ξ ≥ 2·min(‖a‖, ‖b‖) + 2`, `‖·‖` the greatest
/// absolute value of a coefficient, let `γ` be the greatest common divisor of the values where
/// the last variable is `ξ`, `G` the polynomial of the digits of `γ` to the base `ξ` between
/// `-ξ/2` and `ξ/2`, and `h` the primitive part of `G`. If `h` divides `a` and `b`, it is their
/// greatest common divisor `g`. For `g = h·u`, and the value of `g` divides `γ`, which is the
/// value of `h` times the content of `G`; so the value of `u` at `ξ` is an integer `m` that
/// divides that content, which is at most `ξ/2`. If `u` had another variable, its leading
/// coefficient in the others, a polynomial in the last variable that divides that of `a` and
/// of `b`, would vanish at `ξ`: but a zero of a polynomial whose coefficients are at most `N`
/// is below `N + 1`. And if `u` had the last variable alone, its zeros, which are zeros of
/// the coefficients of `a` and `b`, would be below `min(‖a‖, ‖b‖) + 1` in absolute value, and
/// `|m|` above `ξ - 1 - min(‖a‖, ‖b‖) ≥ ξ/2`. So `u` is a constant, and 1 or -1 as `g` is
/// primitive.
fn values(
    a: &MPolynomial<Number>,
    b: &MPolynomial<Number>,
    k: usize,
    tries: &mut usize,
) -> Option<MPolynomial<Number>> {
    let ring = &a.ring;
    let positive = |p: MPolynomial<Number>| {
        if p.leading_coeff().is_some_and(Number::is_negative) {
            -p
        } else {
            p
        }
    };
    if a.is_zero() {
        return Some(positive(b.clone()));
    }
    if b.is_zero() {
        return Some(positive(a.clone()));
    }
    let content = a.content().gcd(&b.content());
    // The last variable that occurs.
    let Some(v) = (0..k)
        .rev()
        .find(|&v| a.degree(v) != Some(0) || b.degree(v) != Some(0))
    else {
        return Some(ring.constant(content));
    };
    let (a, b) = (a.primitive_part(), b.primitive_part());
    let degree = u128::from(a.degree(v).max(b.degree(v)).unwrap_or(0)) + 1;
    let least = height(&a).min(height(&b));
    let mut xi = &(&least + &least) + &Number::from(2u8);
    loop {
        if u128::from(xi.bits()).saturating_mul(degree) > HEURISTIC_LIMIT {
            return None;
        }
        let gamma = values(&a.eval_var(v, &xi), &b.eval_var(v, &xi), v, tries)?;
        let h = digits(&gamma, v, &xi).primitive_part();
        if a.is_divisible_by(&h) && b.is_divisible_by(&h) {
            return Some(positive(h.scale(&content)));
        }
        *tries = tries.checked_sub(1)?;
        xi = (&xi * &Number::from(73_794u32))
            .div_rem(&Number::from(27_011u32))
            .0;
    }
}

/// The polynomial whose value where the variable `v` is `xi` is `gamma`, a polynomial without
/// `v`, and whose coefficients are between `-xi/2` and `xi/2`: the digits of the coefficients
/// of `gamma` to the base `xi`.
fn digits(gamma: &MPolynomial<Number>, v: usize, xi: &Number) -> MPolynomial<Number> {
    let ring = &gamma.ring;
    let mut left: Vec<(Vec<u64>, Number)> = gamma.terms().map(|(c, e)| (e, c.clone())).collect();
    let mut terms = Vec::new();
    let mut power = 0u64;
    while !left.is_empty() {
        left.retain_mut(|(e, c)| {
            let mut digit = c.rem_euclid(xi);
            if &(&digit + &digit) > xi {
                digit -= xi;
            }
            if !digit.is_zero() {
                *c -= &digit;
                e[v] = power;
                terms.push((ring.fields(e), digit));
            }
            *c = c.div_exact(xi);
            !c.is_zero()
        });
        power += 1;
    }
    MPolynomial::from_fields(ring, terms)
}

/// The greatest common divisor of the primitive `a` and `b` by images modulo primes.
///
/// With `γ` the greatest common divisor of the two leading coefficients, the image modulo a
/// prime that does not divide `γ` is the monic greatest common divisor there times `γ`; its
/// leading monomial is never below that of the greatest common divisor `g`, and where it is
/// the same the image is that of `(γ / lc g)·g`. An image that leads with a greater monomial
/// than those so far is dropped, and one with a lesser drops them. When one more prime
/// changes nothing, the primitive part of the polynomial so far is tried: if it divides `a`
/// and `b` it is `g`, as it is a common divisor that leads with a monomial that no common
/// divisor passes, and primitive.
fn modular(
    a: &MPolynomial<Number>,
    b: &MPolynomial<Number>,
    how: How,
) -> Option<MPolynomial<Number>> {
    let ring = &a.ring;
    let gamma = a.coeffs[0].gcd(&b.coeffs[0]);
    let mut lift = Lift::new();
    let mut top: Option<Vec<u64>> = None;
    for p in Primes::new() {
        let field = prime_ring(ring, p);
        let scale = u64::from_number(field.ctx(), &gamma);
        if scale == 0 {
            continue;
        }
        let g = u64::gcd_of(&a.reduce_into(&field), &b.reduce_into(&field), how)?;
        if g.is_constant() {
            return Some(ring.one());
        }
        let lead = g.leading_exponents().expect("not zero");
        match &top {
            Some(t) if lead > *t => continue,
            Some(t) if lead == *t => {}
            _ => {
                lift = Lift::new();
                top = Some(lead);
            }
        }
        let first = *lift.modulus() == 1u8;
        if lift.join(&g, scale) && !first {
            let candidate = lift.polynomial(ring).primitive_part();
            if a.is_divisible_by(&candidate) && b.is_divisible_by(&candidate) {
                return Some(candidate);
            }
        }
    }
    unreachable!("the primes do not end")
}
