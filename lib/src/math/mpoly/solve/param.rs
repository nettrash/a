//! The rational parametrisation of the zeros of a zero-dimensional ideal over the rationals:
//! a linear form `t` of the variables that generates the quotient, its minimal polynomial, and
//! the variables as polynomials in `t`.

use super::super::MPolynomial;
use super::super::coeff::WordPrime;
use super::super::coeff::sealed::Coefficient as _;
use super::super::fglm::{Echelon, Modular, Primes, Tables, lift};
use super::super::groebner::{GroebnerBasis, groebner_basis};
use super::eliminant;
use super::verify::vanishes;
use crate::math::numbers::Number;
use crate::math::poly::{ModPolynomial, Polynomial};
use crate::math::rational::Rational;
use core::cell::Cell;
use std::collections::BTreeMap;

/// What is found: `form` is the linear form `t`, `f` its square-free polynomial, primitive
/// with integer coefficients and a positive leading one, `numerators[i]` the polynomial `gᵢ`
/// with `xᵢ·f′(t) = gᵢ(t)` at every zero, and `factors` the factors of `f` by the
/// multiplicities of their roots.
pub(crate) struct Raw {
    pub(crate) form: Vec<Number>,
    pub(crate) f: Polynomial<Rational>,
    pub(crate) numerators: Vec<Polynomial<Rational>>,
    pub(crate) factors: Vec<(Polynomial<Rational>, u32)>,
}

/// The linear forms that are tried, in turn: the variables from the last to the first, then
/// `x_n + j·x_{n−1} + j²·x_{n−2} + …` for `j = 1, −1, 2, −2, …`. Of any `n·s² / 2 + 1` of the
/// latter one takes different values at `s` given points.
pub(crate) fn candidate(n: usize, k: usize) -> Vec<Number> {
    if k < n {
        return (0..n)
            .map(|i| Number::from(u8::from(i == n - 1 - k)))
            .collect();
    }
    let step = (k - n) / 2 + 1;
    let j = if (k - n).is_multiple_of(2) {
        Number::from(step)
    } else {
        -Number::from(step)
    };
    let mut out = vec![Number::from(1u8); n];
    for i in (0..n.saturating_sub(1)).rev() {
        out[i] = &out[i + 1] * &j;
    }
    out
}

/// The quotient modulo a prime seen through the form: the minimal polynomial of the form
/// without its leading 1, and each variable as a polynomial in the form, both with the
/// constant first; `None` if the powers of the form do not span the quotient modulo the prime.
fn image(modular: &Modular, form: &[Number], p: u64) -> Option<(Vec<u64>, Vec<Vec<u64>>)> {
    let tables: Tables<u64> = modular.tables(p)?;
    let (frame, ctx) = (&modular.frame, &tables.ctx);
    let d = frame.dimension();
    let c: Vec<u64> = form.iter().map(|x| u64::from_number(ctx, x)).collect();
    let mut echelon = Echelon::new(ctx, d);
    let mut power = tables.one(frame);
    for _ in 0..d {
        if echelon.insert(power.clone()).is_some() {
            return None;
        }
        let mut next = vec![0u64; d];
        for (var, c) in c.iter().enumerate().filter(|(_, c)| **c != 0) {
            for (x, y) in next.iter_mut().zip(tables.times(frame, var, &power)) {
                *x = u64::add(ctx, x, &u64::mul(ctx, c, &y));
            }
        }
        power = next;
    }
    let minimal = echelon
        .insert(power)?
        .iter()
        .map(|x| u64::neg(ctx, x))
        .collect();
    let one = tables.one(frame);
    let coordinates = (0..form.len())
        .map(|var| echelon.insert(tables.times(frame, var, &one)))
        .collect::<Option<Vec<_>>>()?;
    Some((minimal, coordinates))
}

/// Whether the form generates the quotient modulo one of the first `primes` primes that divide
/// no denominator of the basis, which proves that it generates the quotient over the
/// rationals: powers that are independent modulo a prime are independent. A form that
/// generates the quotient does so modulo all the primes but a finite number of them.
fn generates(modular: &Modular, form: &[Number], primes: usize) -> bool {
    Primes::new()
        .filter_map(|p| modular.tables(p).map(|_| p))
        .take(primes)
        .any(|p| image(modular, form, p).is_some())
}

/// `a·b` modulo `m`.
fn mul_mod(
    a: &Polynomial<Rational>,
    b: &Polynomial<Rational>,
    m: &Polynomial<Rational>,
) -> Polynomial<Rational> {
    (a * b).div_rem(m).1
}

/// The polynomial of residues, the constant first, with a leading 1 added where `monic`.
fn polynomial(values: &[Rational], monic: bool) -> Polynomial<Rational> {
    let mut c = values.to_vec();
    if monic {
        c.push(Rational::from_integer(Number::from(1u8)));
    }
    Polynomial::new(c)
}

/// The parametrisation by a form that generates the quotient by the ideal of `modular`, whose
/// zeros are the common zeros of `generators`.
///
/// Modulo a prime the minimal polynomial `m` of the form and the polynomials `hᵢ` with
/// `xᵢ = hᵢ(t)` in the quotient are found by linear algebra on the powers of the form. First
/// the shorter `gᵢ = hᵢ·m′ mod m` are lifted with `m`; if `m` is square-free the candidate is
/// proved by `generators` being 0 at `xᵢ = gᵢ/m′` modulo `m` and the form being `t` there. A
/// polynomial `m` that is not square-free has no such inverse of `m′`: then the `hᵢ` are lifted
/// themselves, and proved by `generators` being 0 at them modulo `m`.
///
/// Either proof gives a map of the quotient onto the polynomials in `t` modulo `m`, which sends
/// the form to `t`; both are of the dimension `deg m`, so it is an isomorphism: the zeros are
/// the roots of `m`, each with the multiplicity it has in `m`, and the coordinates of a zero
/// are the values of the `hᵢ` at its root.
fn cyclic(modular: &Modular, generators: &[MPolynomial<Rational>], form: Vec<Number>) -> Raw {
    let d = modular.frame.dimension();
    let n = form.len();
    let split = |values: &[Rational]| -> (Polynomial<Rational>, Vec<Polynomial<Rational>>) {
        let m = polynomial(&values[..d], true);
        let rest = values[d..]
            .chunks(d.max(1))
            .map(|c| polynomial(c, false))
            .collect();
        (m, rest)
    };
    let repeated = Cell::new(false);
    let (_, values) = lift(
        |p| {
            let (minimal, coordinates) = image(modular, &form, p)?;
            let mut monic = minimal.clone();
            monic.push(1);
            let m = ModPolynomial::from_u64(&monic, p);
            let derivative = m.derivative();
            let mut values = minimal;
            for h in &coordinates {
                let g = &(&ModPolynomial::from_u64(h, p) * &derivative) % &m;
                let mut g = u64::from_univariate(&WordPrime::new(p), &g);
                g.resize(d, 0);
                values.extend(g);
            }
            Some(((), values))
        },
        |_, _| core::cmp::Ordering::Equal,
        |_, values| {
            let (m, g) = split(values);
            let derivative = m.derivative();
            if m.gcd(&derivative).degree() != Some(0) {
                repeated.set(true);
                return true;
            }
            vanishes(generators, &form, &m, &g, Some(&derivative))
        },
    );
    if !repeated.get() {
        let (m, g) = split(&values);
        let (content, f) = m.to_primitive();
        let scale = content.recip();
        let f = Polynomial::<Rational>::from(f);
        return Raw {
            form,
            numerators: g.iter().map(|g| g.scale(&scale)).collect(),
            factors: vec![(f.clone(), 1)],
            f,
        };
    }
    let (_, values) = lift(
        |p| {
            let (mut values, coordinates) = image(modular, &form, p)?;
            for h in coordinates {
                values.extend(h);
            }
            Some(((), values))
        },
        |_, _| core::cmp::Ordering::Equal,
        |_, values| {
            let (m, h) = split(values);
            vanishes(generators, &form, &m, &h, None)
        },
    );
    let (m, h) = split(&values);
    let factors: Vec<(Polynomial<Rational>, u32)> = m
        .squarefree()
        .1
        .into_iter()
        .map(|(q, e)| (Polynomial::<Rational>::from(q), e))
        .collect();
    let f = factors
        .iter()
        .fold(Polynomial::<Rational>::one(), |f, (q, _)| &f * q);
    let derivative = f.derivative();
    debug_assert_eq!(h.len(), n);
    Raw {
        form,
        numerators: h.iter().map(|h| mul_mod(h, &derivative, &f)).collect(),
        factors,
        f,
    }
}

/// The characteristic polynomial modulo `p` of the product by the form in the quotient of
/// `modular`, `None` if `p` divides a denominator of the basis: the vectors of the standard
/// monomials are taken in turn, each with its images by the product until one depends on all
/// the vectors before it; the polynomial of that dependency on the images of the same monomial
/// is a factor, and the factors of all the monomials make the characteristic polynomial.
fn characteristic(modular: &Modular, form: &[Number], p: u64) -> Option<ModPolynomial> {
    let tables: Tables<u64> = modular.tables(p)?;
    let (frame, ctx) = (&modular.frame, &tables.ctx);
    let d = frame.dimension();
    let c: Vec<u64> = form.iter().map(|x| u64::from_number(ctx, x)).collect();
    let mut echelon = Echelon::new(ctx, d);
    let mut product = ModPolynomial::from_u64(&[1], p);
    for start in 0..d {
        let mut vector = vec![0u64; d];
        vector[start] = 1;
        let first = echelon.rank;
        loop {
            if let Some(tail) = echelon.insert(vector.clone()) {
                let mut factor: Vec<u64> = tail[first..].iter().map(|x| u64::neg(ctx, x)).collect();
                factor.push(1);
                product = &product * &ModPolynomial::from_u64(&factor, p);
                break;
            }
            let mut next = vec![0u64; d];
            for (var, c) in c.iter().enumerate().filter(|(_, c)| **c != 0) {
                for (x, y) in next.iter_mut().zip(tables.times(frame, var, &vector)) {
                    *x = u64::add(ctx, x, &u64::mul(ctx, c, &y));
                }
            }
            vector = next;
        }
        if echelon.rank == d {
            break;
        }
    }
    Some(product)
}

/// The factors of `f` by the multiplicities of their roots as zeros of the ideal of `modular`,
/// where the form of `f` takes different values at different zeros.
///
/// The characteristic polynomial `χ` of the product by the form has each root of `f` with the
/// multiplicity of its zero. Modulo a prime that divides no denominator of the basis, `χ` is
/// that of the matrices modulo the prime; if `f` stays square-free of its degree there, the
/// irreducible factors of `f` over the rationals have no common factor modulo the prime, and
/// the power of one in `χ` modulo the prime is the multiplicity of its roots.
fn multiplicities(
    modular: &Modular,
    form: &[Number],
    f: &Polynomial<Rational>,
) -> Vec<(Polynomial<Rational>, u32)> {
    let d = modular.frame.dimension();
    if f.degree() == Some(d) {
        return vec![(f.clone(), 1)];
    }
    let (_, integral) = f.to_primitive();
    let irreducible = integral.factor().1;
    for p in Primes::new() {
        let modulus = Number::from(p);
        let image = ModPolynomial::from_polynomial(&integral, &modulus);
        if image.degree() != integral.degree() || !image.gcd(&image.derivative()).is_one() {
            continue;
        }
        let Some(mut chi) = characteristic(modular, form, p) else {
            continue;
        };
        let mut by_multiplicity: BTreeMap<u32, Polynomial<Number>> = BTreeMap::new();
        for (q, _) in &irreducible {
            let q_p = ModPolynomial::from_polynomial(q, &modulus);
            let mut e = 0u32;
            loop {
                let (quotient, rest) = chi.div_rem(&q_p);
                if !rest.is_zero() {
                    break;
                }
                chi = quotient;
                e += 1;
            }
            assert!(e > 0, "a root of the parametrisation is a zero");
            let entry = by_multiplicity.entry(e).or_insert_with(Polynomial::one);
            *entry = &*entry * q;
        }
        assert!(
            chi.degree() == Some(0),
            "the zeros are the roots of the parametrisation"
        );
        return by_multiplicity
            .into_iter()
            .map(|(e, q)| (Polynomial::<Rational>::from(q), e))
            .collect();
    }
    unreachable!("the primes do not end")
}

/// The ideal of `basis` with the square-free part of the eliminant of every variable: an ideal
/// of the same zeros, and a radical one (Seidenberg's lemma: a zero-dimensional ideal over a
/// perfect field that has a square-free polynomial in each variable alone is radical).
fn radical(basis: &GroebnerBasis<Rational>) -> GroebnerBasis<Rational> {
    let ring = basis.ring();
    let mut generators = basis.polynomials().to_vec();
    for v in 0..ring.variables() {
        let minimal = eliminant::rational(basis, &ring.var(v)).expect("a zero-dimensional ideal");
        let minimal = Polynomial::new(minimal);
        let common = minimal.gcd(&minimal.derivative());
        if common.degree() != Some(0) {
            let (free, _) = minimal.div_rem(&common);
            generators.push(ring.from_univariate(&free, v));
        }
    }
    groebner_basis(ring, &generators)
}

/// The parametrisation of the zeros of the zero-dimensional ideal of `basis`, the ideal of
/// `generators`.
///
/// The forms are tried in the sequence of [`candidate`]. The first `n + 4` of them are tried
/// as generators of the quotient by the ideal itself, which gives the multiplicities with the
/// rest. If none of them generates it (no form does where a zero has a multiplicity that is
/// not along one direction, as the double point `x² = x·y = y² = 0`), the ideal is replaced
/// by its radical, whose quotient is generated by every form that takes different values at
/// different zeros, and the multiplicities are found apart.
pub(crate) fn parametrise(
    basis: &GroebnerBasis<Rational>,
    generators: &[MPolynomial<Rational>],
) -> Raw {
    let modular = Modular::new(basis).expect("a zero-dimensional ideal");
    let n = basis.ring().variables();
    for k in 0..n + 4 {
        let form = candidate(n, k);
        if generates(&modular, &form, 2) {
            return cyclic(&modular, generators, form);
        }
    }
    let reduced = radical(basis);
    let of_reduced = Modular::new(&reduced).expect("a zero-dimensional ideal");
    for k in 0.. {
        let form = candidate(n, k);
        // More primes with every form: the forms that separate the zeros come again and again,
        // and each of them fails at a finite number of primes only.
        if generates(&of_reduced, &form, 2 + k) {
            let mut raw = cyclic(&of_reduced, reduced.polynomials(), form);
            raw.factors = multiplicities(&modular, &raw.form, &raw.f);
            return raw;
        }
    }
    unreachable!("a form takes different values at the zeros")
}
