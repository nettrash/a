//! Square-free factorisation.
//!
//! In characteristic 0 it is Yun's algorithm in one variable after another: the content with
//! respect to the variable is factored by the same rule in the variables left. In
//! characteristic `p` the derivative of a factor may vanish, and that of a power `p` does:
//! what the derivative in a variable cannot tell apart is factored again, and a polynomial
//! whose every derivative vanishes is the power `p` of the polynomial of its exponents
//! divided by `p`, as the coefficients of a prime field are their own powers `p`.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::gcd::field::Field;
use super::gcd::{GcdCoefficient, integer_ring, normal};
use super::ring::Ring;
use crate::math::numbers::Number;
use crate::math::rational::Rational;
use std::collections::BTreeMap;

/// A square-free factorisation: `unit · Π factorᵢ^multiplicityᵢ`.
///
/// The factors are not constants, each is square-free (it has no divisor twice but
/// constants), no two have a common divisor, and the multiplicities increase, so that there is
/// one factor a multiplicity: the product of the irreducible divisors of that multiplicity.
/// Over the integers the factors are primitive with positive leading coefficients and the
/// unit is the content with the sign of the leading coefficient; over the rationals and the
/// prime fields the factors are monic and the unit is the leading coefficient. For the
/// polynomial 0 the unit is 0 and there are no factors.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring};
/// use a::math::numbers::Number;
///
/// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
/// let p = r.parse("-6*(x + y)*(x - y)^2*y^2").unwrap();
/// let s = p.square_free();
/// assert_eq!(s.unit, Number::from(-6));
/// let text: Vec<(String, u64)> = s.factors.iter().map(|(f, m)| (f.to_string(), *m)).collect();
/// assert_eq!(text, [("x + y".into(), 1), ("x*y - y^2".into(), 2)]);
/// assert_eq!(s.product(&r), p);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SquareFree<T: Coefficient> {
    /// The constant of the product.
    pub unit: T,
    /// The factors and their multiplicities, the least multiplicity first.
    pub factors: Vec<(MPolynomial<T>, u64)>,
}

impl<T: Coefficient> SquareFree<T> {
    /// The polynomial of `ring` that the factorisation is of: the unit times the factors to
    /// their multiplicities.
    ///
    /// # Panics
    ///
    /// Panics if a factor is of another ring than `ring`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedLex, 3).unwrap();
    /// let p = r.parse("2*(x + y)^3*(x*y + 1)").unwrap();
    /// assert_eq!(p.square_free().product(&r), p);
    /// ```
    pub fn product(&self, ring: &Ring<T>) -> MPolynomial<T> {
        let mut p = ring.constant(self.unit.clone());
        for (f, m) in &self.factors {
            p = &p * &f.pow(*m);
        }
        p
    }
}

/// The factors found so far, one a multiplicity.
struct Found<T: Coefficient>(BTreeMap<u64, MPolynomial<T>>);

impl<T: GcdCoefficient> Found<T> {
    /// One more factor of the multiplicity `m`, coprime to those there are; a constant is not
    /// one.
    fn add(&mut self, f: &MPolynomial<T>, m: u64) {
        if f.is_constant() {
            return;
        }
        let f = normal(f.clone());
        match self.0.get_mut(&m) {
            Some(g) => *g = &*g * &f,
            None => {
                self.0.insert(m, f);
            }
        }
    }
}

/// The greatest common divisor by the rules.
fn gcd<T: GcdCoefficient>(a: &MPolynomial<T>, b: &MPolynomial<T>) -> MPolynomial<T> {
    a.gcd(b)
}

/// The quotient of a division that is exact.
fn exact<T: Coefficient>(a: &MPolynomial<T>, b: &MPolynomial<T>) -> MPolynomial<T> {
    a.div_exact(b).expect("a divisor")
}

/// The square-free factors of `f`, which is not 0: those of the factorisation of `f` over
/// the fractions of its coefficients, normalised.
fn factors<T: GcdCoefficient>(f: &MPolynomial<T>) -> Vec<(MPolynomial<T>, u64)> {
    let ring = &f.ring;
    let mut found = Found(BTreeMap::new());
    // The variables that divide it, each to its power.
    let n = ring.variables();
    let mut low = vec![u64::MAX; n];
    for (_, e) in f.terms() {
        for (l, x) in low.iter_mut().zip(e) {
            *l = (*l).min(x);
        }
    }
    for (v, &m) in low.iter().enumerate() {
        if m > 0 {
            found.add(&ring.var(v), m);
        }
    }
    let terms = f
        .terms()
        .map(|(c, e)| {
            let e: Vec<u64> = e.iter().zip(&low).map(|(x, l)| x - l).collect();
            (ring.fields(&e), c.clone())
        })
        .collect();
    let rest = MPolynomial::from_fields(ring, terms);
    if ring.characteristic().is_zero() {
        yun(&rest, &mut found);
    } else {
        musser(&rest, 1, &mut found);
    }
    found.0.into_iter().map(|(m, g)| (g, m)).collect()
}

/// Yun's algorithm in characteristic 0, for the first variable that `f` has; then the content
/// with respect to it.
///
/// For `f = Π fᵢ^i` primitive in the variable, `g = gcd(f, f')` is `Π fᵢ^(i-1)`; with
/// `w = f/g = Π fᵢ` and `y = f'/g`, each step takes `z = y - w'`, whose greatest common
/// divisor with `w` is the factor of the next multiplicity.
fn yun<T: GcdCoefficient>(f: &MPolynomial<T>, found: &mut Found<T>) {
    let Some(v) = (0..f.ring.variables()).find(|&v| f.degree(v).is_some_and(|d| d > 0)) else {
        return;
    };
    let content = f.content_in(v);
    let f = exact(f, &content);
    let (_, mut w, mut y) = f.gcd_cofactors(&f.derivative(v));
    let mut m = 1;
    loop {
        let z = &y - &w.derivative(v);
        if z.is_zero() {
            found.add(&w, m);
            break;
        }
        let (h, rest, next) = w.gcd_cofactors(&z);
        found.add(&h, m);
        w = rest;
        y = next;
        m += 1;
    }
    yun(&content, found);
}

/// The square-free factors of `f` in characteristic `p`, their multiplicities times `times`.
///
/// For a variable in which the derivative of `f` is not 0, and `f` primitive in it:
/// `g = gcd(f, f')` has every irreducible divisor `q` of the multiplicity `e` in `f` to the
/// power `e - 1` where neither `q'` is 0 nor `p` divides `e`, and to the power `e` otherwise.
/// So `f/g` is the product of the first kind, whose multiplicities the loop finds as in
/// characteristic 0, and what is left of `g` is the product of the second kind, factored by
/// the same rule, as is the content. A polynomial whose derivatives all vanish is a power
/// `p`.
fn musser<T: GcdCoefficient>(f: &MPolynomial<T>, times: u64, found: &mut Found<T>) {
    if f.is_constant() {
        return;
    }
    let ring = &f.ring;
    let derivative = (0..ring.variables())
        .map(|v| (v, f.derivative(v)))
        .find(|(_, d)| !d.is_zero());
    let Some((v, _)) = derivative else {
        let p = u64::try_from(&ring.characteristic()).expect("an exponent the prime divides");
        let terms = f
            .terms()
            .map(|(c, e)| {
                let e: Vec<u64> = e.iter().map(|x| x / p).collect();
                (ring.fields(&e), c.clone())
            })
            .collect();
        let root = MPolynomial::from_fields(ring, terms);
        let times = times.checked_mul(p).expect("a multiplicity that fits");
        return musser(&root, times, found);
    };
    let content = f.content_in(v);
    let f = exact(f, &content);
    let mut left = gcd(&f, &f.derivative(v));
    let mut w = exact(&f, &left);
    let mut m = 1u64;
    while !w.is_constant() {
        let y = gcd(&w, &left);
        found.add(&exact(&w, &y), m * times);
        left = exact(&left, &y);
        w = y;
        m += 1;
    }
    musser(&left, times, found);
    musser(&content, times, found);
}

/// The square-free factorisation over the integers.
pub(crate) fn integer(p: &MPolynomial<Number>) -> SquareFree<Number> {
    let mut unit = p.content();
    if p.leading_coeff().is_some_and(Number::is_negative) {
        unit = -unit;
    }
    if p.is_zero() {
        return SquareFree {
            unit,
            factors: Vec::new(),
        };
    }
    let primitive = p.map_into(&p.ring, |c| c.div_exact(&unit));
    SquareFree {
        unit,
        factors: factors(&primitive),
    }
}

/// The square-free factorisation over the rationals: the factors of the primitive integer
/// polynomial, made monic.
pub(crate) fn rational(p: &MPolynomial<Rational>) -> SquareFree<Rational> {
    let Some(unit) = p.leading_coeff().cloned() else {
        return SquareFree {
            unit: Rational::from_integer(Number::default()),
            factors: Vec::new(),
        };
    };
    let z = integer_ring(&p.ring);
    let (primitive, _) = p.to_primitive_integer(&z);
    let factors = factors(&primitive)
        .into_iter()
        .map(|(f, m)| (normal(f.to_rational(&p.ring)), m))
        .collect();
    SquareFree { unit, factors }
}

/// The square-free factorisation over a prime field.
pub(crate) fn field<T: Field>(p: &MPolynomial<T>) -> SquareFree<T> {
    let Some(unit) = p.leading_coeff().cloned() else {
        return SquareFree {
            unit: T::zero(p.ring.ctx()),
            factors: Vec::new(),
        };
    };
    SquareFree {
        unit,
        factors: factors(p),
    }
}

impl<T: GcdCoefficient> MPolynomial<T> {
    /// The square-free factorisation, a [`SquareFree`]: the constant, and for each
    /// multiplicity the product of the irreducible divisors that have it.
    ///
    /// In characteristic 0 it is Yun's algorithm with the derivative in one variable, and
    /// again for the content with respect to that variable; over the rationals that of the
    /// primitive integer polynomial. Over a prime field the divisors whose derivative
    /// vanishes, and the powers `p`, are found by factoring again what the derivative leaves,
    /// and by taking the root `p` of a polynomial whose every derivative is 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 2).unwrap();
    /// // x² + y² = (x + y)² modulo 2.
    /// let s = r.parse("(x^2 + y^2)*(x*y + 1)").unwrap().square_free();
    /// let text: Vec<(String, u64)> = s.factors.iter().map(|(f, m)| (f.to_string(), *m)).collect();
    /// assert_eq!(text, [("x*y + 1".into(), 1), ("x + y".into(), 2)]);
    /// ```
    pub fn square_free(&self) -> SquareFree<T> {
        T::square_free_of(self)
    }

    /// Whether the polynomial has no divisor twice but constants: whether its square-free
    /// factorisation has no multiplicity above 1. The constant factor is not looked at, so
    /// `4x` is square-free over the integers; 0 is not.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// assert!(r.parse("x^2 - y^2").unwrap().is_square_free());
    /// assert!(!r.parse("x^2 - 2*x*y + y^2").unwrap().is_square_free());
    /// ```
    pub fn is_square_free(&self) -> bool {
        !self.is_zero() && self.square_free().factors.iter().all(|(_, m)| *m == 1)
    }

    /// The product of the factors of the square-free factorisation, each once: the greatest
    /// square-free divisor, primitive with a positive leading coefficient over the integers
    /// and monic over a field. It is 0 for 0 and 1 for a constant.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("12*(x - y)^3*(x + 2*y)^2*y").unwrap();
    /// assert_eq!(p.square_free_part(), r.parse("(x - y)*(x + 2*y)*y").unwrap());
    /// ```
    pub fn square_free_part(&self) -> Self {
        if self.is_zero() {
            return self.clone();
        }
        let mut p = self.ring.one();
        for (f, _) in &self.square_free().factors {
            p = &p * f;
        }
        p
    }
}
