//! The types a polynomial in several variables can have as coefficients.

use crate::math::numbers::Number;
use crate::math::poly::arith::nmod::WordMod;
use crate::math::poly::{ModPolynomial, Polynomial};
use crate::math::rational::Rational;
use core::fmt;
use core::hint::select_unpredictable;

/// The arithmetic modulo a prime of one word: the prime and its precomputed reduction. Two are
/// equal when their primes are.
#[derive(Clone, Debug)]
pub struct WordPrime {
    pub(crate) p: u64,
    /// The reduction modulo `p`.
    pub(crate) m: WordMod,
}

impl WordPrime {
    /// The arithmetic modulo the prime `p`.
    pub(crate) fn new(p: u64) -> WordPrime {
        assert!(p >= 2, "a prime is at least 2");
        WordPrime {
            p,
            m: WordMod::new(p),
        }
    }
}

impl PartialEq for WordPrime {
    fn eq(&self, other: &Self) -> bool {
        self.p == other.p
    }
}

impl Eq for WordPrime {}

/// A sum of products of residues of a prime of one word, not reduced: three words, which hold
/// `2^64` products of two residues.
#[derive(Clone, Copy, Debug, Default)]
pub struct WordSum {
    lo: u128,
    hi: u64,
}

/// The arithmetic modulo a prime of any size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigPrime {
    pub(crate) p: Number,
}

/// A residue modulo a prime of any size, the least non-negative one: the coefficient type of a
/// [`Ring`](super::Ring) made by [`Ring::modulo_number`](super::Ring::modulo_number).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Residue(pub(crate) Number);

impl Residue {
    /// The least non-negative integer of the residue.
    pub fn value(&self) -> &Number {
        &self.0
    }
}

impl fmt::Display for Residue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// What the algorithms need of the coefficients, sealed.
pub(crate) mod sealed {
    use super::*;

    /// The ring operations, each with the ring's context: nothing for the integers and the
    /// rationals, the modulus for the prime fields.
    pub trait Coefficient: Clone + PartialEq + fmt::Debug {
        /// What the arithmetic needs besides its operands.
        type Context: Clone + fmt::Debug + PartialEq;
        /// Whether every element but 0 has an inverse.
        const FIELD: bool;
        /// 0.
        fn zero(c: &Self::Context) -> Self;
        /// 1.
        fn one(c: &Self::Context) -> Self;
        /// Whether it is 0.
        fn is_zero(&self) -> bool;
        /// Whether it is 1.
        fn is_one(&self) -> bool;
        /// The image of the integer `n`.
        fn from_number(c: &Self::Context, n: &Number) -> Self;
        /// `a + b`.
        fn add(c: &Self::Context, a: &Self, b: &Self) -> Self;
        /// `a - b`.
        fn sub(c: &Self::Context, a: &Self, b: &Self) -> Self;
        /// `a · b`.
        fn mul(c: &Self::Context, a: &Self, b: &Self) -> Self;
        /// `-a`.
        fn neg(c: &Self::Context, a: &Self) -> Self;
        /// `a / b` where it is an element of the ring: always in a field for `b ≠ 0`, for the
        /// integers where `b` divides `a`; `None` otherwise.
        fn div(c: &Self::Context, a: &Self, b: &Self) -> Option<Self>;
        /// The characteristic: 0 or the prime.
        fn characteristic(c: &Self::Context) -> Number;
        /// Whether the coefficient is written with a minus sign in front.
        fn is_negative(&self) -> bool;
        /// Writes the coefficient; with `abs`, its absolute value. A fraction is written as
        /// `3/4`.
        fn write(&self, f: &mut fmt::Formatter<'_>, abs: bool) -> fmt::Result;

        /// A sum of products that is reduced once, when it is taken.
        type Sum;
        /// The empty sum.
        fn sum(c: &Self::Context) -> Self::Sum;
        /// `s += a · b`.
        fn sum_add_mul(c: &Self::Context, s: &mut Self::Sum, a: &Self, b: &Self);
        /// The value of the sum, which is left empty.
        fn sum_take(c: &Self::Context, s: &mut Self::Sum) -> Self;

        /// Whether the value is one of the ring of the context: a residue below the modulus.
        fn is_reduced(&self, c: &Self::Context) -> bool;
        /// The images of the integers `n`.
        fn from_numbers(c: &Self::Context, n: &[Number]) -> Vec<Self> {
            n.iter().map(|x| Self::from_number(c, x)).collect()
        }
        /// The content of the coefficients `a`, 0 if there are none: their positive greatest
        /// common divisor for the integers; for the rationals the positive `g` such that the
        /// `a/g` are integers without a common divisor; the first coefficient for the prime
        /// fields.
        fn content(c: &Self::Context, a: &[Self]) -> Self;

        /// The polynomial in one variable of these coefficients.
        type Univariate;
        /// The polynomial of the coefficients `a`, the constant first.
        fn to_univariate(c: &Self::Context, a: Vec<Self>) -> Self::Univariate;
        /// The coefficients of `p`, the constant first.
        ///
        /// # Panics
        ///
        /// Panics if `p` is of another modulus than the context's.
        fn from_univariate(c: &Self::Context, p: &Self::Univariate) -> Vec<Self>;
        /// The coefficients of the product of the polynomials in one variable of the
        /// coefficients `a` and `b`, the constant first, neither empty.
        fn dense_product(c: &Self::Context, a: &[Self], b: &[Self]) -> Vec<Self>;
    }
}

/// A coefficient type of [`MPolynomial`](super::MPolynomial): [`Number`], [`Rational`], `u64`
/// (the residues of a prime of one word) and [`Residue`] (those of a prime of any size). The
/// trait is sealed.
pub trait Coefficient: sealed::Coefficient {}

impl Coefficient for Number {}
impl Coefficient for Rational {}
impl Coefficient for u64 {}
impl Coefficient for Residue {}

impl sealed::Coefficient for Number {
    type Context = ();
    const FIELD: bool = false;
    fn zero(_: &()) -> Self {
        Number::default()
    }
    fn one(_: &()) -> Self {
        Number::from(1u8)
    }
    fn is_zero(&self) -> bool {
        Number::is_zero(self)
    }
    fn is_one(&self) -> bool {
        *self == 1u8
    }
    fn from_number(_: &(), n: &Number) -> Self {
        n.clone()
    }
    fn add(_: &(), a: &Self, b: &Self) -> Self {
        a + b
    }
    fn sub(_: &(), a: &Self, b: &Self) -> Self {
        a - b
    }
    fn mul(_: &(), a: &Self, b: &Self) -> Self {
        a * b
    }
    fn neg(_: &(), a: &Self) -> Self {
        -a
    }
    fn div(_: &(), a: &Self, b: &Self) -> Option<Self> {
        if b.is_zero() {
            return None;
        }
        let (q, r) = a.div_rem(b);
        r.is_zero().then_some(q)
    }
    fn characteristic(_: &()) -> Number {
        Number::default()
    }
    fn is_negative(&self) -> bool {
        Number::is_negative(self)
    }
    fn write(&self, f: &mut fmt::Formatter<'_>, abs: bool) -> fmt::Result {
        if abs && Number::is_negative(self) {
            fmt::Display::fmt(&self.abs(), f)
        } else {
            fmt::Display::fmt(self, f)
        }
    }

    type Sum = Number;
    fn sum(_: &()) -> Number {
        Number::default()
    }
    fn sum_add_mul(_: &(), s: &mut Number, a: &Self, b: &Self) {
        *s += a * b;
    }
    fn sum_take(_: &(), s: &mut Number) -> Self {
        core::mem::take(s)
    }
    fn is_reduced(&self, _: &()) -> bool {
        true
    }
    fn content(_: &(), a: &[Self]) -> Self {
        let mut g = Number::default();
        for x in a {
            if g == 1u8 {
                break;
            }
            g = g.gcd(x);
        }
        g
    }
    type Univariate = Polynomial<Number>;
    fn to_univariate(_: &(), a: Vec<Self>) -> Polynomial<Number> {
        Polynomial::new(a)
    }
    fn from_univariate(_: &(), p: &Polynomial<Number>) -> Vec<Self> {
        p.coeffs().to_vec()
    }
    fn dense_product(_: &(), a: &[Self], b: &[Self]) -> Vec<Self> {
        (&Polynomial::from_slice(a) * &Polynomial::from_slice(b)).into_coeffs()
    }
}

impl sealed::Coefficient for Rational {
    type Context = ();
    const FIELD: bool = true;
    fn zero(_: &()) -> Self {
        Rational::from_integer(Number::default())
    }
    fn one(_: &()) -> Self {
        Rational::from_integer(Number::from(1u8))
    }
    fn is_zero(&self) -> bool {
        Rational::is_zero(self)
    }
    fn is_one(&self) -> bool {
        *self == Rational::from_integer(Number::from(1u8))
    }
    fn from_number(_: &(), n: &Number) -> Self {
        Rational::from_integer(n.clone())
    }
    fn add(_: &(), a: &Self, b: &Self) -> Self {
        a + b
    }
    fn sub(_: &(), a: &Self, b: &Self) -> Self {
        a - b
    }
    fn mul(_: &(), a: &Self, b: &Self) -> Self {
        a * b
    }
    fn neg(_: &(), a: &Self) -> Self {
        -a
    }
    fn div(_: &(), a: &Self, b: &Self) -> Option<Self> {
        (!b.is_zero()).then(|| a / b)
    }
    fn characteristic(_: &()) -> Number {
        Number::default()
    }
    fn is_negative(&self) -> bool {
        Rational::is_negative(self)
    }
    fn write(&self, f: &mut fmt::Formatter<'_>, abs: bool) -> fmt::Result {
        if abs && Rational::is_negative(self) {
            fmt::Display::fmt(&self.abs(), f)
        } else {
            fmt::Display::fmt(self, f)
        }
    }

    type Sum = Rational;
    fn sum(c: &()) -> Rational {
        Self::zero(c)
    }
    fn sum_add_mul(_: &(), s: &mut Rational, a: &Self, b: &Self) {
        *s += a * b;
    }
    fn sum_take(c: &(), s: &mut Rational) -> Self {
        core::mem::replace(s, Self::zero(c))
    }
    fn is_reduced(&self, _: &()) -> bool {
        true
    }
    fn content(c: &(), a: &[Self]) -> Self {
        if a.is_empty() {
            return Self::zero(c);
        }
        let mut g = Number::default();
        let mut l = Number::from(1u8);
        for x in a {
            g = g.gcd(x.numer());
            l = l.lcm(x.denom());
        }
        Rational::new(g, l)
    }
    type Univariate = Polynomial<Rational>;
    fn to_univariate(_: &(), a: Vec<Self>) -> Polynomial<Rational> {
        Polynomial::new(a)
    }
    fn from_univariate(_: &(), p: &Polynomial<Rational>) -> Vec<Self> {
        p.coeffs().to_vec()
    }
    fn dense_product(_: &(), a: &[Self], b: &[Self]) -> Vec<Self> {
        (&Polynomial::from_slice(a) * &Polynomial::from_slice(b)).into_coeffs()
    }
}

impl sealed::Coefficient for u64 {
    type Context = WordPrime;
    const FIELD: bool = true;
    fn zero(_: &WordPrime) -> Self {
        0
    }
    fn one(_: &WordPrime) -> Self {
        1
    }
    fn is_zero(&self) -> bool {
        *self == 0
    }
    fn is_one(&self) -> bool {
        *self == 1
    }
    fn from_number(c: &WordPrime, n: &Number) -> Self {
        if let Ok(v) = u64::try_from(n) {
            return c.m.reduce1(v);
        }
        let r = n.rem_euclid(&Number::from(c.p));
        u64::try_from(&r).expect("a residue of one word")
    }
    fn add(c: &WordPrime, a: &Self, b: &Self) -> Self {
        let (s, over) = a.overflowing_add(*b);
        select_unpredictable(over | (s >= c.p), s.wrapping_sub(c.p), s)
    }
    fn sub(c: &WordPrime, a: &Self, b: &Self) -> Self {
        let (d, borrow) = a.overflowing_sub(*b);
        select_unpredictable(borrow, d.wrapping_add(c.p), d)
    }
    fn mul(c: &WordPrime, a: &Self, b: &Self) -> Self {
        let t = u128::from(*a) * u128::from(*b);
        let hi = (t >> 64) as u64;
        // The high word is below the prime when the operands are residues.
        if hi < c.p {
            c.m.reduce2(hi, t as u64)
        } else {
            c.m.reduce3(0, hi, t as u64)
        }
    }
    fn neg(c: &WordPrime, a: &Self) -> Self {
        if *a == 0 { 0 } else { c.p - a }
    }
    fn div(c: &WordPrime, a: &Self, b: &Self) -> Option<Self> {
        let inverse = c.m.inv(*b)?;
        Some(Self::mul(c, a, &inverse))
    }
    fn characteristic(c: &WordPrime) -> Number {
        Number::from(c.p)
    }
    fn is_negative(&self) -> bool {
        false
    }
    fn write(&self, f: &mut fmt::Formatter<'_>, _: bool) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }

    type Sum = WordSum;
    fn sum(_: &WordPrime) -> WordSum {
        WordSum::default()
    }
    fn sum_add_mul(_: &WordPrime, s: &mut WordSum, a: &Self, b: &Self) {
        let (lo, carry) = s.lo.overflowing_add(u128::from(*a) * u128::from(*b));
        s.lo = lo;
        s.hi += u64::from(carry);
    }
    fn sum_take(c: &WordPrime, s: &mut WordSum) -> Self {
        let t = core::mem::take(s);
        if t.hi == 0 {
            c.m.reduce_u128(t.lo)
        } else {
            c.m.reduce3(t.hi, (t.lo >> 64) as u64, t.lo as u64)
        }
    }
    fn is_reduced(&self, c: &WordPrime) -> bool {
        *self < c.p
    }
    fn from_numbers(c: &WordPrime, n: &[Number]) -> Vec<Self> {
        if c.p == 2 {
            return n.iter().map(|x| Self::from_number(c, x)).collect();
        }
        // The reduction of the polynomials in one variable, which holds the modulus once.
        let p = ModPolynomial::new(n, &Number::from(c.p));
        let mut r = p.word_coeffs().expect("a modulus of one word").to_vec();
        r.resize(n.len(), 0);
        r
    }
    fn content(_: &WordPrime, a: &[Self]) -> Self {
        a.first().copied().unwrap_or(0)
    }
    type Univariate = ModPolynomial;
    fn to_univariate(c: &WordPrime, a: Vec<Self>) -> ModPolynomial {
        ModPolynomial::from_u64(&a, c.p)
    }
    fn from_univariate(c: &WordPrime, p: &ModPolynomial) -> Vec<Self> {
        assert!(*p.modulus() == c.p, "the polynomial is of another modulus");
        if c.p == 2 {
            return p.coeffs().iter().map(|x| u64::from(!x.is_zero())).collect();
        }
        p.word_coeffs().expect("a modulus of one word").to_vec()
    }
    fn dense_product(c: &WordPrime, a: &[Self], b: &[Self]) -> Vec<Self> {
        let p = &ModPolynomial::from_u64(a, c.p) * &ModPolynomial::from_u64(b, c.p);
        Self::from_univariate(c, &p)
    }
}

impl sealed::Coefficient for Residue {
    type Context = BigPrime;
    const FIELD: bool = true;
    fn zero(_: &BigPrime) -> Self {
        Residue(Number::default())
    }
    fn one(_: &BigPrime) -> Self {
        Residue(Number::from(1u8))
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn is_one(&self) -> bool {
        self.0 == 1u8
    }
    fn from_number(c: &BigPrime, n: &Number) -> Self {
        Residue(n.rem_euclid(&c.p))
    }
    fn add(c: &BigPrime, a: &Self, b: &Self) -> Self {
        Residue((&a.0 + &b.0).rem_euclid(&c.p))
    }
    fn sub(c: &BigPrime, a: &Self, b: &Self) -> Self {
        Residue((&a.0 - &b.0).rem_euclid(&c.p))
    }
    fn mul(c: &BigPrime, a: &Self, b: &Self) -> Self {
        Residue((&a.0 * &b.0).rem_euclid(&c.p))
    }
    fn neg(c: &BigPrime, a: &Self) -> Self {
        Residue((-&a.0).rem_euclid(&c.p))
    }
    fn div(c: &BigPrime, a: &Self, b: &Self) -> Option<Self> {
        let inv = b.0.mod_inverse(&c.p)?;
        Some(Residue((&a.0 * &inv).rem_euclid(&c.p)))
    }
    fn characteristic(c: &BigPrime) -> Number {
        c.p.clone()
    }
    fn is_negative(&self) -> bool {
        false
    }
    fn write(&self, f: &mut fmt::Formatter<'_>, _: bool) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }

    type Sum = Number;
    fn sum(_: &BigPrime) -> Number {
        Number::default()
    }
    fn sum_add_mul(_: &BigPrime, s: &mut Number, a: &Self, b: &Self) {
        *s += &a.0 * &b.0;
    }
    fn sum_take(c: &BigPrime, s: &mut Number) -> Self {
        Residue(core::mem::take(s).rem_euclid(&c.p))
    }
    fn is_reduced(&self, c: &BigPrime) -> bool {
        !self.0.is_negative() && self.0 < c.p
    }
    fn from_numbers(c: &BigPrime, n: &[Number]) -> Vec<Self> {
        let p = ModPolynomial::new(n, &c.p);
        let mut r: Vec<Residue> = p.coeffs().into_iter().map(Residue).collect();
        r.resize(n.len(), Residue(Number::default()));
        r
    }
    fn content(c: &BigPrime, a: &[Self]) -> Self {
        a.first().cloned().unwrap_or_else(|| Self::zero(c))
    }
    type Univariate = ModPolynomial;
    fn to_univariate(c: &BigPrime, a: Vec<Self>) -> ModPolynomial {
        let a: Vec<Number> = a.into_iter().map(|x| x.0).collect();
        ModPolynomial::new(&a, &c.p)
    }
    fn from_univariate(c: &BigPrime, p: &ModPolynomial) -> Vec<Self> {
        assert!(*p.modulus() == c.p, "the polynomial is of another modulus");
        p.coeffs().into_iter().map(Residue).collect()
    }
    fn dense_product(c: &BigPrime, a: &[Self], b: &[Self]) -> Vec<Self> {
        let of = |x: &[Self]| {
            let n: Vec<Number> = x.iter().map(|r| r.0.clone()).collect();
            ModPolynomial::new(&n, &c.p)
        };
        Self::from_univariate(c, &(&of(a) * &of(b)))
    }
}
