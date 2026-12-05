//! Greatest common divisors.
//!
//! Every greatest common divisor starts in [`reduced`]: the content of the coefficients and the
//! monomials that divide an operand are taken out, a variable that only one operand has leaves
//! by the content with respect to it, and the two polynomials that remain, of the same
//! variables, go into a ring of those variables alone in the lexicographic order, the variable
//! of the greatest degree first. There the coefficients decide: over a prime field
//! [`field`] (Brown's dense interpolation in [`brown`], Zippel's sparse one in [`zippel`], the
//! subresultant sequence of [`prs`] where the field has too few points), over the integers
//! [`integer`] (the heuristic of the values at a large integer, or the images modulo primes of
//! one word joined by the Chinese remainder theorem), and over the rationals the integers
//! again.

pub(crate) mod brown;
pub(crate) mod field;
pub(crate) mod integer;
pub(crate) mod interp;
pub(crate) mod prs;
pub(crate) mod zippel;

use super::MPolynomial;
use super::coeff::{Coefficient, Residue};
use super::ring::{Order, Ring};
use super::squarefree::SquareFree;
use super::terms::field_of;
use crate::math::numbers::Number;
use crate::math::rational::Rational;
use core::cmp::Reverse;
use std::borrow::Cow;

/// Which algorithm a greatest common divisor is asked of. It is public for the sealed trait
/// alone: the module is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// The one the rules choose.
    Auto,
    /// Brown's dense interpolation.
    Brown,
    /// Zippel's sparse interpolation.
    Zippel,
    /// The subresultant sequence in the main variable.
    Prs,
    /// The heuristic of the values at a large integer, alone: no answer where it fails.
    Heuristic,
}

/// What the greatest common divisors, the resultants and the square-free factorisation need of
/// the coefficients, sealed.
pub(crate) mod sealed {
    use super::{How, MPolynomial, SquareFree};
    use crate::math::mpoly::coeff::Coefficient;

    /// The algorithms of one type of coefficients.
    pub trait Domain: Coefficient {
        /// The greatest common divisor by the algorithm `how`, normalised; `None` only where
        /// the heuristic alone was asked and failed.
        fn gcd_of(
            a: &MPolynomial<Self>,
            b: &MPolynomial<Self>,
            how: How,
        ) -> Option<MPolynomial<Self>>;
        /// The resultant with respect to the variable `v`.
        fn resultant_of(
            a: &MPolynomial<Self>,
            b: &MPolynomial<Self>,
            v: usize,
        ) -> MPolynomial<Self>;
        /// The square-free factorisation.
        fn square_free_of(p: &MPolynomial<Self>) -> SquareFree<Self>;
    }
}

/// A coefficient type with greatest common divisors, resultants and square-free factorisation
/// of its polynomials: every one of the four coefficient types, [`Number`], [`Rational`], `u64`
/// and [`Residue`]. The trait is sealed.
pub trait GcdCoefficient: Coefficient + sealed::Domain {}

impl GcdCoefficient for Number {}
impl GcdCoefficient for Rational {}
impl GcdCoefficient for u64 {}
impl GcdCoefficient for Residue {}

/// The types whose greatest common divisor is [`reduced`]: the integers and the prime fields.
pub(crate) trait Kernel: GcdCoefficient {
    /// The greatest common divisor of `a` and `b` of a ring in the lexicographic order whose
    /// every variable both have, neither divisible by a variable and, over the integers, both
    /// primitive: any associate of it. `None` only where the heuristic alone was asked.
    fn kernel(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>>;
}

/// The associate that a greatest common divisor is given as: monic over a field, with a
/// positive leading coefficient over the integers.
pub(crate) fn normal<T: Coefficient>(p: MPolynomial<T>) -> MPolynomial<T> {
    if T::FIELD {
        match p.to_monic() {
            Some(monic) => monic,
            None => p,
        }
    } else if p.leading_coeff().is_some_and(T::is_negative) {
        -p
    } else {
        p
    }
}

/// The ring of `k` variables in the lexicographic order with the coefficients of `ring`: where
/// the algorithms work. A key's fields are the exponents there.
pub(crate) fn work_ring<T: Coefficient>(ring: &Ring<T>, k: usize) -> Ring<T> {
    let names: Vec<String> = (0..k).map(|i| format!("v{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    Ring::with_context(&names, Order::Lex, ring.ctx().clone())
}

/// The exponents of every term, and the least and the greatest exponent of each variable.
fn spread<T: Coefficient>(p: &MPolynomial<T>) -> (Vec<Vec<u64>>, Vec<u64>, Vec<u64>) {
    let n = p.ring.variables();
    let (mut lo, mut hi) = (vec![u64::MAX; n], vec![0u64; n]);
    let exps: Vec<Vec<u64>> = p.terms().map(|(_, e)| e).collect();
    for e in &exps {
        for (v, &x) in e.iter().enumerate() {
            lo[v] = lo[v].min(x);
            hi[v] = hi[v].max(x);
        }
    }
    (exps, lo, hi)
}

/// The greatest common divisor of two polynomials over the integers or a prime field, by the
/// algorithm `how` once the operands are reduced to the same variables.
pub(crate) fn reduced<T: Kernel>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    how: How,
) -> Option<MPolynomial<T>> {
    a.ring.same(&b.ring);
    let ring = &a.ring;
    let ctx = ring.ctx();
    if a.is_zero() {
        return Some(normal(b.clone()));
    }
    if b.is_zero() {
        return Some(normal(a.clone()));
    }
    // The content of the coefficients: 1 over a field.
    let content = if T::FIELD {
        T::one(ctx)
    } else {
        T::content(ctx, &[a.content(), b.content()])
    };
    let (pa, pb) = if T::FIELD {
        (Cow::Borrowed(a), Cow::Borrowed(b))
    } else {
        (
            Cow::Owned(a.primitive_part()),
            Cow::Owned(b.primitive_part()),
        )
    };
    let (ea, lo_a, hi_a) = spread(a);
    let (eb, lo_b, hi_b) = spread(b);
    let n = ring.variables();
    // The monomial that divides both, and the degrees without the monomials.
    let mono: Vec<u64> = lo_a.iter().zip(&lo_b).map(|(&x, &y)| x.min(y)).collect();
    let da: Vec<u64> = hi_a.iter().zip(&lo_a).map(|(h, l)| h - l).collect();
    let db: Vec<u64> = hi_b.iter().zip(&lo_b).map(|(h, l)| h - l).collect();
    let finish = |g: &MPolynomial<T>| normal(g.mul_term(&content, &mono));
    if da.iter().all(|&d| d == 0) || db.iter().all(|&d| d == 0) {
        // One of them is a term.
        return Some(finish(&ring.one()));
    }
    // The polynomial without the monomial that divides it.
    let shifted = |p: &MPolynomial<T>, exps: &[Vec<u64>], lo: &[u64]| {
        let terms = exps
            .iter()
            .zip(&p.coeffs)
            .map(|(e, c)| {
                let e: Vec<u64> = e.iter().zip(lo).map(|(x, l)| x - l).collect();
                (ring.fields(&e), c.clone())
            })
            .collect();
        MPolynomial::from_fields(ring, terms)
    };
    if let Some(v) = (0..n).find(|&v| (da[v] > 0) != (db[v] > 0)) {
        // A variable of one operand alone: the other with the coefficients of its powers.
        let (sa, sb) = (shifted(&pa, &ea, &lo_a), shifted(&pb, &eb, &lo_b));
        let (with, mut g) = if da[v] > 0 { (sa, sb) } else { (sb, sa) };
        for (_, c) in with.coefficients_in(v) {
            g = T::gcd_of(&g, &c, how)?;
            if g.is_constant() {
                break;
            }
        }
        return Some(finish(&g));
    }
    // The same variables in both: the one of the greatest degree first, the least last.
    let mut vars: Vec<usize> = (0..n).filter(|&v| da[v] > 0).collect();
    vars.sort_by_key(|&v| (Reverse(da[v].min(db[v])), v));
    let work = work_ring(ring, vars.len());
    let into = |p: &MPolynomial<T>, exps: &[Vec<u64>], lo: &[u64]| {
        let terms = exps
            .iter()
            .zip(&p.coeffs)
            .map(|(e, c)| (vars.iter().map(|&v| e[v] - lo[v]).collect(), c.clone()))
            .collect();
        MPolynomial::from_fields(&work, terms)
    };
    let g = T::kernel(&into(&pa, &ea, &lo_a), &into(&pb, &eb, &lo_b), how)?;
    let terms = g
        .terms()
        .map(|(c, e)| {
            let mut full = mono.clone();
            for (&v, x) in vars.iter().zip(e) {
                full[v] += x;
            }
            (ring.fields(&full), T::mul(ctx, c, &content))
        })
        .collect();
    Some(normal(MPolynomial::from_fields(ring, terms)))
}

/// The greatest common divisor of the coefficients of the powers of the variable `v` in `p`,
/// by the algorithm `how`; 0 for 0.
pub(crate) fn content_with<T: GcdCoefficient>(
    p: &MPolynomial<T>,
    v: usize,
    how: How,
) -> Option<MPolynomial<T>> {
    let one = p.ring.one();
    let mut g = p.ring.zero();
    for (_, c) in p.coefficients_in(v) {
        g = T::gcd_of(&g, &c, how)?;
        if g == one {
            break;
        }
    }
    Some(g)
}

/// The degree in the first variable of a polynomial of a ring in the lexicographic order that
/// is not 0: the exponent of its leading term.
pub(crate) fn degree0<T: Coefficient>(p: &MPolynomial<T>) -> u64 {
    field_of(p.key(0), p.ring.d.var_field[0], p.bits)
}

/// The coefficients, the constant first, of a polynomial in which only the first variable of a
/// ring in the lexicographic order occurs; empty for 0.
pub(crate) fn dense0<T: Coefficient>(p: &MPolynomial<T>) -> Vec<T> {
    if p.is_zero() {
        return Vec::new();
    }
    let ctx = p.ring.ctx();
    let j = p.ring.d.var_field[0];
    let top = usize::try_from(degree0(p)).expect("a degree that fits");
    let mut dense = vec![T::zero(ctx); top + 1];
    for (key, c) in p.key_iter().zip(&p.coeffs) {
        dense[field_of(key, j, p.bits) as usize] = c.clone();
    }
    dense
}

/// The polynomial in the first variable of `ring` of the coefficients `c`, the constant first.
pub(crate) fn from_dense0<T: Coefficient>(ring: &Ring<T>, c: &[T]) -> MPolynomial<T> {
    let n = ring.variables();
    let terms = c
        .iter()
        .enumerate()
        .filter(|(_, x)| !x.is_zero())
        .map(|(k, x)| {
            let mut e = vec![0u64; n];
            e[0] = k as u64;
            (ring.fields(&e), x.clone())
        })
        .collect();
    MPolynomial::from_fields(ring, terms)
}

/// The coefficient of the highest power of the first variable; 0 for 0.
pub(crate) fn lead0<T: Coefficient>(p: &MPolynomial<T>) -> MPolynomial<T> {
    p.coefficients_in(0)
        .into_iter()
        .next()
        .map_or_else(|| p.ring.zero(), |(_, c)| c)
}

/// The ring of the integers with the variables and the order of `ring`.
pub(crate) fn integer_ring<T: Coefficient>(ring: &Ring<T>) -> Ring<Number> {
    let names: Vec<&str> = ring.d.names.iter().map(String::as_str).collect();
    Ring::with_context(&names, ring.d.order.clone(), ())
}

impl sealed::Domain for Number {
    fn gcd_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        reduced(a, b, how)
    }
    fn resultant_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, v: usize) -> MPolynomial<Self> {
        super::resultant::integer(a, b, v)
    }
    fn square_free_of(p: &MPolynomial<Self>) -> SquareFree<Self> {
        super::squarefree::integer(p)
    }
}

impl sealed::Domain for Rational {
    fn gcd_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        a.ring.same(&b.ring);
        // The greatest common divisor of the primitive integer polynomials, made monic.
        let z = integer_ring(&a.ring);
        let (pa, _) = a.to_primitive_integer(&z);
        let (pb, _) = b.to_primitive_integer(&z);
        let g = reduced(&pa, &pb, how)?;
        Some(normal(g.to_rational(&a.ring)))
    }
    fn resultant_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, v: usize) -> MPolynomial<Self> {
        super::resultant::rational(a, b, v)
    }
    fn square_free_of(p: &MPolynomial<Self>) -> SquareFree<Self> {
        super::squarefree::rational(p)
    }
}

impl sealed::Domain for u64 {
    fn gcd_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        reduced(a, b, how)
    }
    fn resultant_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, v: usize) -> MPolynomial<Self> {
        super::resultant::field(a, b, v)
    }
    fn square_free_of(p: &MPolynomial<Self>) -> SquareFree<Self> {
        super::squarefree::field(p)
    }
}

impl sealed::Domain for Residue {
    fn gcd_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        reduced(a, b, how)
    }
    fn resultant_of(a: &MPolynomial<Self>, b: &MPolynomial<Self>, v: usize) -> MPolynomial<Self> {
        super::resultant::field(a, b, v)
    }
    fn square_free_of(p: &MPolynomial<Self>) -> SquareFree<Self> {
        super::squarefree::field(p)
    }
}

impl Kernel for Number {
    fn kernel(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        integer::kernel(a, b, how)
    }
}

impl Kernel for u64 {
    fn kernel(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        field::kernel(a, b, how)
    }
}

impl Kernel for Residue {
    fn kernel(a: &MPolynomial<Self>, b: &MPolynomial<Self>, how: How) -> Option<MPolynomial<Self>> {
        field::kernel(a, b, how)
    }
}

impl<T: GcdCoefficient> MPolynomial<T> {
    /// The greatest common divisor by an algorithm that always answers.
    fn gcd_by(&self, other: &Self, how: How) -> Self {
        T::gcd_of(self, other, how).expect("an algorithm that always answers")
    }

    /// The greatest common divisor: over the integers with a positive leading coefficient and
    /// the greatest common divisor of the contents in it; over the rationals and the prime
    /// fields monic. `gcd(0, 0) = 0`, and `gcd(p, 0)` is `p` normalised so. It does not depend
    /// on the ring's order but for the term that leads.
    ///
    /// The contents and the monomials are taken out first, and a variable that only one
    /// operand has. Over a prime field the rest is interpolated from greatest common divisors
    /// in one variable: sparsely (Zippel) for three variables and more where the field has
    /// `2^20` elements or more, densely (Brown) otherwise, and by the subresultant sequence
    /// where the field has too few points. Over the integers it is the heuristic of the values
    /// at a large integer where those values have at most `2^15` bits, or at most `2^22` and
    /// the operands have a quarter of the monomials of their boxes of degrees or more, and the
    /// images modulo primes below `2^62` joined by the Chinese remainder theorem otherwise;
    /// over the rationals that of the
    /// primitive integer polynomials. Every result is checked by the division of both
    /// operands.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y", "z"], Order::GradedRevLex);
    /// let g = r.parse("2*x*y - 3*z + 1").unwrap();
    /// let a = &g * &r.parse("3*x^2 + y*z").unwrap();
    /// let b = &g * &r.parse("6*y^2 - z").unwrap();
    /// assert_eq!(a.gcd(&b), g);
    /// // The contents: gcd(4x, 6x²) = 2x.
    /// let (p, q) = (r.parse("4*x").unwrap(), r.parse("6*x^2").unwrap());
    /// assert_eq!(p.gcd(&q).to_string(), "2*x");
    ///
    /// let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    /// let (p, q) = (f.parse("3*x^2 - 3*y^2").unwrap(), f.parse("2*x^2 + 4*x*y + 2*y^2").unwrap());
    /// assert_eq!(p.gcd(&q).to_string(), "x + y");
    /// ```
    pub fn gcd(&self, other: &Self) -> Self {
        self.gcd_by(other, How::Auto)
    }

    /// The greatest common divisor of [`MPolynomial::gcd`] by Brown's dense algorithm: the
    /// last variable takes values, the greatest common divisors of the images are made by the
    /// same rule down to one variable, each is scaled by the value of the greatest common
    /// divisor of the leading coefficients in the main variable, and the degree bound in a
    /// variable plus one of them are joined by Newton's interpolation. Over the integers and
    /// the rationals the images are those modulo primes, each by this algorithm.
    ///
    /// Its work grows with the product of the degrees, whatever the number of terms. A field
    /// with fewer points than a degree bound needs is too small for it: there the result is
    /// that of the subresultant sequence ([`MPolynomial::gcd_subresultant`]).
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let f = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedLex, 1_000_003).unwrap();
    /// let g = f.parse("x*y + 2*z^2 + 1").unwrap();
    /// let a = &g * &f.parse("x^2 + y + z").unwrap();
    /// let b = &g * &f.parse("x + y^2 - z").unwrap();
    /// assert_eq!(a.gcd_brown(&b), g);
    /// ```
    pub fn gcd_brown(&self, other: &Self) -> Self {
        self.gcd_by(other, How::Brown)
    }

    /// The greatest common divisor of [`MPolynomial::gcd`] by Zippel's sparse interpolation:
    /// the first value of a variable gives, by the same rule in the variables before it, the
    /// monomials of the result (its skeleton); for every further value the coefficients of
    /// those monomials are found from greatest common divisors in one variable at as many
    /// points as the widest power of the main variable has monomials, plus one that checks,
    /// each scaled by the value of the greatest common divisor of the leading coefficients.
    /// Over the integers and the rationals the images are those modulo primes, each by this
    /// algorithm.
    ///
    /// The skeleton is right with a probability that grows with the field. An image that does
    /// not fit it, or a result that does not divide the operands, starts the algorithm again
    /// with other points, three times, and then Brown's algorithm answers; a field of fewer
    /// than `2^20` elements fails often and costs those trials.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y", "z", "t"], Order::Lex);
    /// let g = r.parse("x^9*t - y^7*z^2 + 5").unwrap();
    /// let a = &g * &r.parse("x^4 + y*z*t - 2").unwrap();
    /// let b = &g * &r.parse("x*y^5 + z^3 + t").unwrap();
    /// assert_eq!(a.gcd_zippel(&b), g);
    /// ```
    pub fn gcd_zippel(&self, other: &Self) -> Self {
        self.gcd_by(other, How::Zippel)
    }

    /// The greatest common divisor of [`MPolynomial::gcd`] by the subresultant sequence of
    /// remainders in the main variable, with coefficients that are polynomials in the others:
    /// the method that needs nothing of the coefficients' field, and the slowest. The contents
    /// with respect to the main variable are greatest common divisors by the same method.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 2).unwrap();
    /// let g = f.parse("x^2*y + x + 1").unwrap();
    /// let a = &g * &f.parse("x + y").unwrap();
    /// let b = &g * &f.parse("x*y + 1").unwrap();
    /// assert_eq!(a.gcd_subresultant(&b), g);
    /// ```
    pub fn gcd_subresultant(&self, other: &Self) -> Self {
        self.gcd_by(other, How::Prs)
    }

    /// The least common multiple, normalised as [`MPolynomial::gcd`]: `self·other / gcd`; 0
    /// when either is 0.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, or if an exponent of the result
    /// passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let (a, b) = (r.parse("4*x^2 - 4*y^2").unwrap(), r.parse("-6*x - 6*y").unwrap());
    /// assert_eq!(a.lcm(&b).to_string(), "12*x^2 - 12*y^2");
    /// ```
    pub fn lcm(&self, other: &Self) -> Self {
        self.ring.same(&other.ring);
        if self.is_zero() || other.is_zero() {
            return self.ring.zero();
        }
        let g = self.gcd(other);
        let rest = self.div_exact(&g).expect("the gcd divides");
        normal(&rest * other)
    }

    /// The greatest common divisor `g` of [`MPolynomial::gcd`] and the two cofactors:
    /// `(g, self / g, other / g)`. For two zeros it is three zeros.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let (a, b) = (r.parse("2*x^2 - 2*y^2").unwrap(), r.parse("x^2 + 2*x*y + y^2").unwrap());
    /// let (g, s, t) = a.gcd_cofactors(&b);
    /// assert_eq!(g.to_string(), "x + y");
    /// assert_eq!((s.to_string(), t.to_string()), ("2*x - 2*y".into(), "x + y".into()));
    /// ```
    pub fn gcd_cofactors(&self, other: &Self) -> (Self, Self, Self) {
        let g = self.gcd(other);
        if g.is_zero() {
            return (g, self.ring.zero(), self.ring.zero());
        }
        let s = self.div_exact(&g).expect("the gcd divides");
        let t = other.div_exact(&g).expect("the gcd divides");
        (g, s, t)
    }

    /// The content with respect to the variable `v`: the greatest common divisor of the
    /// coefficients of the powers of `v`, which are polynomials in the other variables,
    /// normalised as [`MPolynomial::gcd`]; 0 for 0.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("(2*y^2 - 2)*x^2 + (4*y + 4)*x + 6*y^2 + 6*y").unwrap();
    /// assert_eq!(p.content_in(0).to_string(), "2*y + 2");
    /// assert_eq!(p.primitive_part_in(0).to_string(), "x^2*y - x^2 + 2*x + 3*y");
    /// ```
    pub fn content_in(&self, v: usize) -> Self {
        assert!(v < self.ring.variables(), "no such variable");
        content_with(self, v, How::Auto).expect("an algorithm that always answers")
    }

    /// The polynomial divided by its content with respect to the variable `v`
    /// ([`MPolynomial::content_in`]): the coefficients of the powers of `v` have no common
    /// divisor left. It is 0 for 0.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 5).unwrap();
    /// let p = f.parse("2*x*y^2 + 2*x + 3*y^3 + 3*y").unwrap();
    /// assert_eq!(p.content_in(0).to_string(), "y^2 + 1");
    /// assert_eq!(p.primitive_part_in(0).to_string(), "2*x + 3*y");
    /// ```
    pub fn primitive_part_in(&self, v: usize) -> Self {
        if self.is_zero() {
            assert!(v < self.ring.variables(), "no such variable");
            return self.clone();
        }
        self.div_exact(&self.content_in(v))
            .expect("the content divides")
    }
}

impl MPolynomial<Number> {
    /// The greatest common divisor of [`MPolynomial::gcd`] by the heuristic of Char, Geddes
    /// and Gonnet alone, `None` where it fails: the last variable takes an integer value `ξ`
    /// above twice the lesser of the greatest coefficients, the greatest common divisor of the
    /// values is made by the same rule down to integers, and its digits to the base `ξ`, each
    /// between `-ξ/2` and `ξ/2`, are the coefficients of a polynomial in that variable. The
    /// primitive part of that polynomial is the greatest common divisor when it divides both
    /// operands, which is checked; otherwise a larger `ξ` is tried, until six candidates in all
    /// the variables have failed.
    ///
    /// The integers have about the bits of a coefficient times the product of the degrees
    /// plus one. [`MPolynomial::gcd`] takes this way only where that is at most `2^15` bits,
    /// or the operands are dense; asked here, it gives up at once where it is more than
    /// `2^22` bits. On sparse operands of high degrees it is far slower than the images.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let g = r.parse("3*x*y - 2*y^2 + 7").unwrap();
    /// let a = &g * &r.parse("x^2 + y").unwrap();
    /// let b = &g * &r.parse("x - y^2 + 4").unwrap();
    /// assert_eq!(a.gcd_heuristic(&b), Some(g));
    /// ```
    pub fn gcd_heuristic(&self, other: &Self) -> Option<Self> {
        reduced(self, other, How::Heuristic)
    }
}
