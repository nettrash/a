//! Sums, products and division.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::heap::Overflow;
use super::terms::{compare, width, width_of};
use core::cmp::Ordering;
use core::ops::{Add, Mul, Neg, Sub};
use std::borrow::Cow;

impl<T: Coefficient> MPolynomial<T> {
    /// `self + other`, or `self - other` with `minus`, by merging.
    fn merge(&self, other: &Self, minus: bool) -> Self {
        self.ring.same(&other.ring);
        let ctx = self.ring.ctx();
        let bits = self.bits.max(other.bits);
        let (a, b) = (self.with_bits(bits), other.with_bits(bits));
        let (w, mask) = (a.words(), a.ring.mask(bits));
        let mut keys = Vec::with_capacity(a.keys.len() + b.keys.len());
        let mut coeffs = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        let signed = |c: &T| if minus { T::neg(ctx, c) } else { c.clone() };
        while i < a.len() && j < b.len() {
            match compare(a.key(i), b.key(j), &mask) {
                Ordering::Greater => {
                    keys.extend_from_slice(a.key(i));
                    coeffs.push(a.coeffs[i].clone());
                    i += 1;
                }
                Ordering::Less => {
                    keys.extend_from_slice(b.key(j));
                    coeffs.push(signed(&b.coeffs[j]));
                    j += 1;
                }
                Ordering::Equal => {
                    let c = if minus {
                        T::sub(ctx, &a.coeffs[i], &b.coeffs[j])
                    } else {
                        T::add(ctx, &a.coeffs[i], &b.coeffs[j])
                    };
                    if !c.is_zero() {
                        keys.extend_from_slice(a.key(i));
                        coeffs.push(c);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        keys.extend_from_slice(&a.keys[i * w..]);
        coeffs.extend_from_slice(&a.coeffs[i..]);
        keys.extend_from_slice(&b.keys[j * w..]);
        coeffs.extend(b.coeffs[j..].iter().map(signed));
        MPolynomial::from_sorted(&self.ring, bits, keys, coeffs)
    }

    /// The product of `self` by the term of the key `key`, of fields as wide as `self`'s and
    /// with room for the sums, and the coefficient `c`; without `c`, by the monomial alone. The
    /// terms keep their order.
    fn times_term(&self, key: &[u64], c: Option<&T>) -> Self {
        let ctx = self.ring.ctx();
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut coeffs = Vec::with_capacity(self.len());
        for (k, x) in self.key_iter().zip(&self.coeffs) {
            let p = match c {
                Some(c) => T::mul(ctx, x, c),
                None => x.clone(),
            };
            if !p.is_zero() {
                keys.extend(k.iter().zip(key).map(|(x, y)| x + y));
                coeffs.push(p);
            }
        }
        MPolynomial::from_sorted(&self.ring, self.bits, keys, coeffs)
    }

    /// The width of the fields that hold the product of `self` by the monomial of the fields
    /// `f`.
    ///
    /// # Panics
    ///
    /// Panics if a field of the product passes 64 bits.
    fn width_times(&self, f: &[u64]) -> u32 {
        let top = self
            .max_fields()
            .iter()
            .zip(f)
            .map(|(&x, &y)| x.checked_add(y).expect("the exponents overflow"))
            .max()
            .unwrap_or(0);
        width(top).max(self.bits).max(width_of(f))
    }

    /// The product by the monomial of the fields `f`: the keys moved, nothing sorted.
    ///
    /// # Panics
    ///
    /// Panics if an exponent of the product passes 64 bits.
    pub(crate) fn mul_monomial(&self, f: &[u64]) -> Self {
        let bits = self.width_times(f);
        let key = self.ring.key_of(f, bits).expect("fields that fit");
        self.with_bits(bits).times_term(&key, None)
    }

    /// The product by the term of the coefficient `c` and the monomial of the fields `f`.
    ///
    /// # Panics
    ///
    /// Panics if an exponent of the product passes 64 bits.
    pub(crate) fn mul_term_fields(&self, c: &T, f: &[u64]) -> Self {
        let bits = self.width_times(f);
        let key = self.ring.key_of(f, bits).expect("fields that fit");
        self.with_bits(bits).times_term(&key, Some(c))
    }

    /// `self - c·m·q` for the monomial `m` of the fields `f`, by one merge: the product is
    /// never held.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, or if an exponent passes 64 bits.
    pub(crate) fn sub_mul_term_fields(&self, c: &T, f: &[u64], q: &Self) -> Self {
        self.ring.same(&q.ring);
        let ctx = self.ring.ctx();
        let bits = q.width_times(f).max(self.bits);
        let (a, b) = (self.with_bits(bits), q.with_bits(bits));
        let m = self.ring.key_of(f, bits).expect("fields that fit");
        let (w, mask) = (a.words(), a.ring.mask(bits));
        let mut keys = Vec::with_capacity(a.keys.len() + b.keys.len());
        let mut coeffs = Vec::with_capacity(a.len() + b.len());
        let mut key = vec![0u64; w];
        let (mut i, mut j) = (0, 0);
        while j < b.len() {
            for ((k, x), y) in key.iter_mut().zip(b.key(j)).zip(&m) {
                *k = x + y;
            }
            while i < a.len() && compare(a.key(i), &key, &mask) == Ordering::Greater {
                keys.extend_from_slice(a.key(i));
                coeffs.push(a.coeffs[i].clone());
                i += 1;
            }
            let t = T::mul(ctx, c, &b.coeffs[j]);
            j += 1;
            let t = if i < a.len() && a.key(i) == &key[..] {
                i += 1;
                T::sub(ctx, &a.coeffs[i - 1], &t)
            } else {
                T::neg(ctx, &t)
            };
            if !t.is_zero() {
                keys.extend_from_slice(&key);
                coeffs.push(t);
            }
        }
        keys.extend_from_slice(&a.keys[i * w..]);
        coeffs.extend_from_slice(&a.coeffs[i..]);
        MPolynomial::from_sorted(&self.ring, bits, keys, coeffs)
    }

    /// The product by the term of the coefficient `c` and the monomial of the exponents `e`:
    /// the keys moved and the coefficients multiplied, nothing sorted.
    ///
    /// # Panics
    ///
    /// Panics if `e` has not an exponent for every variable, or if an exponent of the product
    /// passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("x - y + 2").unwrap();
    /// let t = p.mul_term(&Number::from(3), &[1, 2]);
    /// assert_eq!(t.to_string(), "3*x^2*y^2 - 3*x*y^3 + 6*x*y^2");
    /// ```
    pub fn mul_term(&self, c: &T, e: &[u64]) -> Self {
        self.mul_term_fields(c, &self.ring.fields(e))
    }

    /// `self - c·m·q` for the monomial `m` of the exponents `e`, by one merge of `self` with
    /// the terms of `q`, the product never held: the step of a reduction.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, if `e` has not an exponent for every
    /// variable, or if an exponent passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("2*x^2*y + x + 1").unwrap();
    /// let q = r.parse("x*y - 1").unwrap();
    /// // The leading term of p goes: p - 2x·q.
    /// assert_eq!(p.sub_mul_term(&Number::from(2), &[1, 0], &q).to_string(), "3*x + 1");
    /// ```
    pub fn sub_mul_term(&self, c: &T, e: &[u64], q: &Self) -> Self {
        self.sub_mul_term_fields(c, &self.ring.fields(e), q)
    }

    /// `self` and `other`, neither of them 0, with fields of one width that hold the keys of
    /// their product, the one of fewer terms first.
    ///
    /// # Panics
    ///
    /// Panics if an exponent of the product passes 64 bits.
    fn widened<'a>(&'a self, other: &'a Self) -> (Cow<'a, Self>, Cow<'a, Self>) {
        let top = self
            .max_fields()
            .iter()
            .zip(other.max_fields())
            .map(|(&x, y)| x.checked_add(y).expect("the exponents overflow"))
            .max()
            .unwrap_or(0);
        let bits = width(top).max(self.bits).max(other.bits);
        let (a, b) = (self.with_bits(bits), other.with_bits(bits));
        if a.len() <= b.len() { (a, b) } else { (b, a) }
    }

    /// The product by the heap of Monagan and Pearce, whatever the operands: what `*` does for
    /// sparse operands. It merges the products of each term of the operand of fewer terms by
    /// the other's, `n` and `m` terms, in about `n·m·log₂ n` comparisons of monomials and with
    /// working memory of `n` monomials besides the result.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, or if an exponent of the product
    /// passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedRevLex);
    /// let p = r.parse("x^2 + x*y + y^2").unwrap();
    /// let q = r.parse("x - y").unwrap();
    /// assert_eq!(p.mul_sparse(&q).to_string(), "x^3 - y^3");
    /// assert_eq!(p.mul_sparse(&q), p.mul_dense(&q));
    /// ```
    pub fn mul_sparse(&self, other: &Self) -> Self {
        self.ring.same(&other.ring);
        if self.is_zero() || other.is_zero() {
            return self.ring.zero();
        }
        let (a, b) = self.widened(other);
        if a.len() == 1 {
            return b.times_term(a.key(0), Some(&a.coeffs[0]));
        }
        MPolynomial::heap_product(&a, &b)
    }

    /// The product by the coefficient `c`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("x - 2*y").unwrap();
    /// assert_eq!(p.scale(&Number::from(-3)).to_string(), "-3*x + 6*y");
    /// ```
    pub fn scale(&self, c: &T) -> Self {
        let zero = vec![0u64; self.words()];
        self.times_term(&zero, Some(c))
    }

    /// The power `self^e`, by squaring; `self^0` is 1.
    ///
    /// # Panics
    ///
    /// Panics if an exponent of the result passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("x - y").unwrap();
    /// assert_eq!(p.pow(3).to_string(), "x^3 - 3*x^2*y + 3*x*y^2 - y^3");
    /// assert_eq!(p.pow(0), r.one());
    /// ```
    pub fn pow(&self, mut e: u64) -> Self {
        let mut r = self.ring.one();
        let mut b = self.clone();
        while e > 0 {
            if e & 1 == 1 {
                r = &r * &b;
            }
            e >>= 1;
            if e > 0 {
                b = &b * &b;
            }
        }
        r
    }

    /// The division by the divisors `d` by the heap, with fields as wide as the monomials of
    /// the division need: [`MPolynomial::heap_division`], again with wider fields when one
    /// overflows.
    fn divide(&self, d: &[&Self], exact: bool) -> Option<(Vec<Self>, Self)> {
        for x in d {
            self.ring.same(&x.ring);
            assert!(!x.is_zero(), "a divisor is 0");
        }
        let mut bits = d.iter().fold(self.bits, |b, x| b.max(x.bits));
        loop {
            let f = self.with_bits(bits);
            let wide: Vec<Cow<'_, Self>> = d.iter().map(|x| x.with_bits(bits)).collect();
            let divisors: Vec<&Self> = wide.iter().map(|x| &**x).collect();
            match MPolynomial::heap_division(&f, &divisors, bits, exact) {
                Ok(done) => return done,
                Err(Overflow) => {
                    assert!(bits < 64, "the exponents overflow");
                    bits *= 2;
                }
            }
        }
    }

    /// The quotients and the remainder of the division by the divisors `d` in the ring's order:
    /// `self = Σ qᵢdᵢ + r`, where no term of `r` is divisible by the leading term of a divisor,
    /// and the leading monomial of each `qᵢdᵢ` is at most that of `self`. A term is taken by the
    /// first divisor whose leading term divides it. Over the integers a leading term divides a
    /// term when its monomial and its coefficient both do.
    ///
    /// The terms of `self - Σ qᵢdᵢ` are made from the greatest down by one heap for all the
    /// divisors (Monagan and Pearce), so that nothing is subtracted term by term from the
    /// dividend.
    ///
    /// # Panics
    ///
    /// Panics if a divisor is 0 or of another ring, or if an exponent of a monomial of the
    /// division passes 64 bits, which the orders that are not graded allow.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let f = r.parse("x^2*y + x*y^2 + y^2").unwrap();
    /// let (d1, d2) = (r.parse("x*y - 1").unwrap(), r.parse("y^2 - 1").unwrap());
    /// let (q, rem) = f.div_rem(&[&d1, &d2]);
    /// assert_eq!((q[0].to_string(), q[1].to_string()), ("x + y".into(), "1".into()));
    /// assert_eq!(rem.to_string(), "x + y + 1");
    /// assert_eq!(&(&(&q[0] * &d1) + &(&q[1] * &d2)) + &rem, f);
    /// ```
    pub fn div_rem(&self, d: &[&Self]) -> (Vec<Self>, Self) {
        self.divide(d, false).expect("a division with a remainder")
    }

    /// The quotient `self / d` where `d` divides `self`, `None` otherwise: the division by the
    /// heap, which stops at the first term the leading term of `d` does not divide.
    ///
    /// # Panics
    ///
    /// Panics if `d` is 0 or of another ring, or if an exponent of a monomial of the division
    /// passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let (p, d) = (r.parse("x^3 - y^3").unwrap(), r.parse("x - y").unwrap());
    /// assert_eq!(p.div_exact(&d).unwrap().to_string(), "x^2 + x*y + y^2");
    /// assert_eq!(p.div_exact(&r.parse("x + y").unwrap()), None);
    /// // Over the integers 2 does not divide x.
    /// assert_eq!(r.var(0).div_exact(&r.parse("2").unwrap()), None);
    /// ```
    pub fn div_exact(&self, d: &Self) -> Option<Self> {
        let (mut q, _) = self.divide(&[d], true)?;
        q.pop()
    }

    /// Whether `d` divides `self`: whether [`MPolynomial::div_exact`] has a quotient.
    ///
    /// # Panics
    ///
    /// As [`MPolynomial::div_exact`].
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("x^2 - y^2").unwrap();
    /// assert!(p.is_divisible_by(&r.parse("2*x + 2*y").unwrap()));
    /// assert!(!p.is_divisible_by(&r.parse("x + 2*y").unwrap()));
    /// ```
    pub fn is_divisible_by(&self, d: &Self) -> bool {
        self.divide(&[d], true).is_some()
    }
}

impl<T: Coefficient> Add for &MPolynomial<T> {
    type Output = MPolynomial<T>;
    /// The sum.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    fn add(self, rhs: Self) -> MPolynomial<T> {
        self.merge(rhs, false)
    }
}

impl<T: Coefficient> Sub for &MPolynomial<T> {
    type Output = MPolynomial<T>;
    /// The difference.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    fn sub(self, rhs: Self) -> MPolynomial<T> {
        self.merge(rhs, true)
    }
}

impl<T: Coefficient> Mul for &MPolynomial<T> {
    type Output = MPolynomial<T>;
    /// The product: by packing into polynomials in one variable where both operands are dense
    /// ([`MPolynomial::mul_dense`]), by the heap otherwise ([`MPolynomial::mul_sparse`]).
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, or if an exponent of the product
    /// passes 64 bits.
    fn mul(self, rhs: Self) -> MPolynomial<T> {
        self.ring.same(&rhs.ring);
        match MPolynomial::dense_plan(self, rhs, true) {
            Some(sizes) => MPolynomial::dense_product(self, rhs, &sizes),
            None => self.mul_sparse(rhs),
        }
    }
}

impl<T: Coefficient> Neg for &MPolynomial<T> {
    type Output = MPolynomial<T>;
    fn neg(self) -> MPolynomial<T> {
        let ctx = self.ring.ctx();
        let coeffs = self.coeffs.iter().map(|c| T::neg(ctx, c)).collect();
        MPolynomial::from_sorted(&self.ring, self.bits, self.keys.clone(), coeffs)
    }
}

/// The operators on values, by those on references.
macro_rules! by_value {
    ($($op:ident $f:ident),*) => {$(
        impl<T: Coefficient> $op for MPolynomial<T> {
            type Output = MPolynomial<T>;
            fn $f(self, rhs: Self) -> MPolynomial<T> {
                (&self).$f(&rhs)
            }
        }
        impl<T: Coefficient> $op<&MPolynomial<T>> for MPolynomial<T> {
            type Output = MPolynomial<T>;
            fn $f(self, rhs: &Self) -> MPolynomial<T> {
                (&self).$f(rhs)
            }
        }
        impl<T: Coefficient> $op<MPolynomial<T>> for &MPolynomial<T> {
            type Output = MPolynomial<T>;
            fn $f(self, rhs: MPolynomial<T>) -> MPolynomial<T> {
                self.$f(&rhs)
            }
        }
    )*};
}
by_value!(Add add, Sub sub, Mul mul);

impl<T: Coefficient> Neg for MPolynomial<T> {
    type Output = MPolynomial<T>;
    fn neg(self) -> MPolynomial<T> {
        -&self
    }
}
