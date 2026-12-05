//! Resultants and discriminants with respect to one variable.
//!
//! Over a prime field the other variables take values, one after another, down to resultants
//! of polynomials in one variable, and Newton's interpolation joins them (Collins); over the
//! integers the images modulo primes of one word are joined by the Chinese remainder theorem
//! up to a bound of the coefficients; over the rationals the denominators are cleared. Where a
//! field has too few points the subresultant sequence answers.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::gcd::field::{Field, Points};
use super::gcd::integer::{Lift, prime_ring};
use super::gcd::interp::join;
use super::gcd::sealed::Domain;
use super::gcd::{GcdCoefficient, dense0, integer_ring, lead0, prs, work_ring};
use crate::math::numbers::Number;
use crate::math::poly::gcd::zz::Primes;
use crate::math::rational::Rational;

/// The degrees of `a` and `b` in the variable `v` where both are at least 1, and the
/// resultant where one is not: 0 for an operand 0, the power of an operand without `v` to the
/// degree of the other.
fn easy<T: Coefficient>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    v: usize,
) -> Result<(u64, u64), MPolynomial<T>> {
    a.ring.same(&b.ring);
    assert!(v < a.ring.variables(), "no such variable");
    let (Some(m), Some(n)) = (a.degree(v), b.degree(v)) else {
        return Err(a.ring.zero());
    };
    if m == 0 {
        return Err(a.pow(n));
    }
    if n == 0 {
        return Err(b.pow(m));
    }
    Ok((m, n))
}

/// The resultant over a prime field.
pub(crate) fn field<T: Field>(a: &MPolynomial<T>, b: &MPolynomial<T>, v: usize) -> MPolynomial<T> {
    let (m, n) = match easy(a, b, v) {
        Ok(degrees) => degrees,
        Err(r) => return r,
    };
    let ring = &a.ring;
    let (da, db) = (
        a.degrees().expect("not zero"),
        b.degrees().expect("not zero"),
    );
    // The variable `v` first, then the others that occur, the one of the least bound last.
    // The resultant is a sum of products of n coefficients of a and m of b.
    let bound =
        |u: usize| -> Option<u64> { n.checked_mul(da[u])?.checked_add(m.checked_mul(db[u])?) };
    let mut vars: Vec<usize> = (0..ring.variables())
        .filter(|&u| u != v && (da[u] > 0 || db[u] > 0))
        .collect();
    let Some(mut bounds) = vars.iter().map(|&u| bound(u)).collect::<Option<Vec<u64>>>() else {
        return prs::resultant(a, b, v);
    };
    let mut order: Vec<usize> = (0..vars.len()).collect();
    order.sort_by_key(|&i| (core::cmp::Reverse(bounds[i]), vars[i]));
    vars = order.iter().map(|&i| vars[i]).collect();
    bounds = order.iter().map(|&i| bounds[i]).collect();
    vars.insert(0, v);
    bounds.insert(0, 0);
    let work = work_ring(ring, vars.len());
    let into = |p: &MPolynomial<T>| {
        let terms = p
            .terms()
            .map(|(c, e)| (vars.iter().map(|&u| e[u]).collect(), c.clone()))
            .collect();
        MPolynomial::from_fields(&work, terms)
    };
    let (wa, wb) = (into(a), into(b));
    let Some(r) = images(&bounds, &wa, &wb, &lead0(&wa), &lead0(&wb), vars.len() - 1) else {
        return prs::resultant(a, b, v);
    };
    let terms = r
        .terms()
        .map(|(c, e)| {
            let mut full = vec![0u64; ring.variables()];
            for (&u, x) in vars.iter().zip(e) {
                full[u] = x;
            }
            (ring.fields(&full), c.clone())
        })
        .collect();
    MPolynomial::from_fields(ring, terms)
}

/// The resultant with respect to the first variable of `a` and `b` in the variables `0..=j`,
/// whose leading coefficients in the first variable are `la` and `lb`: the variable `j` takes
/// as many values as its bound plus one at which neither leading coefficient vanishes, so
/// that the degrees stay; `None` where the field has not that many.
fn images<T: Field>(
    bounds: &[u64],
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    la: &MPolynomial<T>,
    lb: &MPolynomial<T>,
    j: usize,
) -> Option<MPolynomial<T>> {
    let ring = &a.ring;
    let ctx = ring.ctx();
    if j == 0 {
        return Some(ring.constant(T::uni_resultant(ctx, &dense0(a), &dense0(b))));
    }
    let need = usize::try_from(bounds[j]).ok()?.checked_add(1)?;
    let mut xs: Vec<T> = Vec::new();
    let mut values: Vec<MPolynomial<T>> = Vec::new();
    for x in Points::<T>::new(ctx, 0, j) {
        let (lax, lbx) = (la.eval_var(j, &x), lb.eval_var(j, &x));
        if lax.is_zero() || lbx.is_zero() {
            continue;
        }
        values.push(images(
            bounds,
            &a.eval_var(j, &x),
            &b.eval_var(j, &x),
            &lax,
            &lbx,
            j - 1,
        )?);
        xs.push(x);
        if xs.len() == need {
            return Some(join(ring, j, &xs, &values));
        }
    }
    None
}

/// The sum of the absolute values of the coefficients.
fn norm1(p: &MPolynomial<Number>) -> Number {
    p.coeffs.iter().fold(Number::default(), |s, c| s + c.abs())
}

/// The resultant over the integers.
///
/// It is the determinant of Sylvester's matrix: `n` rows of the coefficients of `a`, which are
/// polynomials in the other variables, and `m` rows of those of `b`. The sum of the absolute
/// values of the coefficients of a product, or of a sum, of polynomials is at most the product,
/// or the sum, of theirs; so that of the determinant, a sum over the permutations of products
/// of one entry a row, is at most the product over the rows of the sum of those of the row's
/// entries: `‖a‖₁ⁿ·‖b‖₁ᵐ`. No coefficient of the resultant passes it, and the primes go on
/// until their product is more than twice that.
pub(crate) fn integer(
    a: &MPolynomial<Number>,
    b: &MPolynomial<Number>,
    v: usize,
) -> MPolynomial<Number> {
    let (m, n) = match easy(a, b, v) {
        Ok(degrees) => degrees,
        Err(r) => return r,
    };
    let ring = &a.ring;
    if let (Some(ua), Some(ub)) = (a.to_univariate(v), b.to_univariate(v)) {
        return ring.constant(ua.resultant(&ub));
    }
    let power = |x: Number, e: u64| x.pow(u32::try_from(e).expect("a degree that fits"));
    let bound = power(norm1(a), n) * power(norm1(b), m);
    let enough = &bound + &bound;
    let mut lift = Lift::new();
    let mut primes = Primes::new();
    while *lift.modulus() <= enough {
        let p = primes.next().expect("the primes do not end");
        let field = prime_ring(ring, p);
        let (ap, bp) = (a.reduce_into(&field), b.reduce_into(&field));
        // A prime that lowers a degree gives another matrix.
        if ap.degree(v) != Some(m) || bp.degree(v) != Some(n) {
            continue;
        }
        lift.join(&u64::resultant_of(&ap, &bp, v), 1);
    }
    lift.polynomial(ring)
}

/// The resultant over the rationals: that of the two polynomials with their denominators
/// cleared, divided by the powers of the denominators.
pub(crate) fn rational(
    a: &MPolynomial<Rational>,
    b: &MPolynomial<Rational>,
    v: usize,
) -> MPolynomial<Rational> {
    let (m, n) = match easy(a, b, v) {
        Ok(degrees) => degrees,
        Err(r) => return r,
    };
    let z = integer_ring(&a.ring);
    let ((pa, da), (pb, db)) = (a.clear_denominators(&z), b.clear_denominators(&z));
    let power = |x: Number, e: u64| x.pow(u32::try_from(e).expect("a degree that fits"));
    // res(a/α, b/β) = res(a, b) / (αⁿ·βᵐ)
    let scale = Rational::new(Number::from(1u8), power(da, n) * power(db, m));
    integer(&pa, &pb, v).to_rational(&a.ring).scale(&scale)
}

impl<T: GcdCoefficient> MPolynomial<T> {
    /// The resultant `res(self, other)` with respect to the variable `v`: the determinant of
    /// Sylvester's matrix of the two as polynomials in `v`, a polynomial of the same ring
    /// without `v`. It is 0 exactly when the two have a common divisor with `v`, or their
    /// leading coefficients in `v` a common zero.
    ///
    /// The conventions are those of the polynomials in one variable: 0 when either is 0; for
    /// an operand without `v`, that operand to the power of the degree of the other (1 for two
    /// of them); and `res(b, a) = (-1)^(deg a · deg b)·res(a, b)`.
    ///
    /// Over a prime field the other variables take values at which neither leading
    /// coefficient vanishes, as many as `deg_v(other)·deg_u(self) + deg_v(self)·deg_u(other)`
    /// plus one for the variable `u`, down to resultants in one variable, which Newton's
    /// interpolation joins; a field with fewer points gets the subresultant sequence. Over the
    /// integers the resultants modulo primes below `2^62` are joined by the Chinese remainder
    /// theorem until the product of the primes passes twice the bound
    /// `‖self‖₁^deg_v(other) · ‖other‖₁^deg_v(self)` of the coefficients, `‖·‖₁` the sum of
    /// the absolute values of the coefficients: the result is certain. Over the rationals the
    /// denominators are cleared.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, if the ring has no variable `v`, or
    /// if an exponent of the result passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// // The circle and the line meet where 2y² - 2y = 0.
    /// let circle = r.parse("x^2 + y^2 - 1").unwrap();
    /// let line = r.parse("x + y - 1").unwrap();
    /// assert_eq!(circle.resultant(&line, 0).to_string(), "2*y^2 - 2*y");
    /// assert_eq!(line.resultant(&circle, 0), circle.resultant(&line, 0));
    /// ```
    pub fn resultant(&self, other: &Self, v: usize) -> Self {
        T::resultant_of(self, other, v)
    }

    /// The discriminant with respect to the variable `v`:
    /// `(-1)^(d(d-1)/2)·res(f, ∂f/∂v) / lc(f)` for `f` of the degree `d ≥ 1` in `v` and the
    /// leading coefficient `lc(f)` in `v`, a polynomial of the same ring without `v`; 0 for 0
    /// and for a polynomial without `v`. Over a prime field the derivative counts with the
    /// degree `d - 1` also where it is lower, as for the polynomials in one variable.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`, or if an exponent of the result passes 64
    /// bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "b", "c"], Order::Lex);
    /// let p = r.parse("x^2 + b*x + c").unwrap();
    /// assert_eq!(p.discriminant(0).to_string(), "b^2 - 4*c");
    /// ```
    pub fn discriminant(&self, v: usize) -> Self {
        let ring = &self.ring;
        assert!(v < ring.variables(), "no such variable");
        let Some(d) = self.degree(v).filter(|&d| d > 0) else {
            return ring.zero();
        };
        let derivative = self.derivative(v);
        let Some(e) = derivative.degree(v) else {
            return ring.zero();
        };
        let r = self.resultant(&derivative, v);
        let lead = self
            .coefficients_in(v)
            .into_iter()
            .next()
            .expect("not zero")
            .1;
        // The derivative with the degree d - 1: lc^(d - 1 - e) more, and one less.
        let r = match d - 1 - e {
            0 => r.div_exact(&lead).expect("the leading coefficient divides"),
            k => &r * &lead.pow(k - 1),
        };
        if (d % 4) / 2 == 1 { -r } else { r }
    }
}
