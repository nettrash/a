//! Maps to and from polynomials in one variable, and between the coefficient types.

use super::MPolynomial;
use super::coeff::{Coefficient, Residue};
use super::ring::Ring;
use super::terms::width_of;
use crate::math::numbers::Number;
use crate::math::rational::Rational;

impl<T: Coefficient> MPolynomial<T> {
    /// The polynomial of the same terms with the coefficients `coeffs`, one a term and any of
    /// them 0, in the ring `ring` of the same variables: the keys are kept where the two
    /// orders are the same, and the terms are sorted again otherwise.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    pub(crate) fn with_coeffs_in<U: Coefficient>(
        &self,
        ring: &Ring<U>,
        coeffs: Vec<U>,
    ) -> MPolynomial<U> {
        assert!(
            ring.d.names == self.ring.d.names,
            "the rings differ in their variables"
        );
        debug_assert_eq!(coeffs.len(), self.len());
        if ring.d.rows != self.ring.d.rows {
            let terms = (0..self.len())
                .zip(coeffs)
                .map(|(i, c)| (ring.fields(&self.ring.exponents_of(&self.fields(i))), c))
                .collect();
            return MPolynomial::from_fields(ring, terms);
        }
        if coeffs.iter().all(|c| !c.is_zero()) {
            return MPolynomial::from_sorted(ring, self.bits, self.keys.clone(), coeffs);
        }
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut kept = Vec::with_capacity(coeffs.len());
        for (key, c) in self.key_iter().zip(coeffs) {
            if !c.is_zero() {
                keys.extend_from_slice(key);
                kept.push(c);
            }
        }
        MPolynomial::from_sorted(ring, self.bits, keys, kept)
    }

    /// The polynomial of the images by `f` of the coefficients, in the ring `ring` of the same
    /// variables; the terms whose image is 0 are dropped.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    pub(crate) fn map_into<U: Coefficient>(
        &self,
        ring: &Ring<U>,
        f: impl FnMut(&T) -> U,
    ) -> MPolynomial<U> {
        self.with_coeffs_in(ring, self.coeffs.iter().map(f).collect())
    }

    /// The polynomial as one in the variable `v` alone, dense, where no other variable occurs,
    /// `None` otherwise: a [`Polynomial`](crate::math::poly::Polynomial) over the integers and
    /// the rationals, a [`ModPolynomial`](crate::math::poly::ModPolynomial) over a prime field.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`, or if the degree does not fit `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("y^3 - 2*y + 5").unwrap();
    /// let u = p.to_univariate(1).unwrap();
    /// assert_eq!(u.to_string(), "x^3 - 2*x + 5");
    /// assert_eq!(r.from_univariate(&u, 1), p);
    /// assert!(p.to_univariate(0).is_none());
    /// assert!(r.parse("x*y").unwrap().to_univariate(0).is_none());
    /// ```
    pub fn to_univariate(&self, v: usize) -> Option<T::Univariate> {
        let ring = &self.ring;
        let ctx = ring.ctx();
        assert!(v < ring.variables(), "no such variable");
        let mut dense: Vec<T> = Vec::new();
        for (c, e) in self.terms() {
            if e.iter().enumerate().any(|(i, &x)| i != v && x != 0) {
                return None;
            }
            let k = usize::try_from(e[v]).expect("a degree that fits");
            if dense.is_empty() {
                // The leading term is the highest power.
                dense.resize(k.checked_add(1).expect("a degree that fits"), T::zero(ctx));
            }
            dense[k] = c.clone();
        }
        Some(T::to_univariate(ctx, dense))
    }
}

impl<T: Coefficient> Ring<T> {
    /// The polynomial in one variable `p` as a polynomial of this ring in the variable `v`.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`, or if `p` is a
    /// [`ModPolynomial`](crate::math::poly::ModPolynomial) of another modulus than the ring's.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::poly::ModPolynomial;
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 11).unwrap();
    /// let u = ModPolynomial::from_u64(&[3, 0, 12], 11);
    /// let p = r.from_univariate(&u, 1);
    /// assert_eq!(p.to_string(), "y^2 + 3");
    /// assert_eq!(p.to_univariate(1).unwrap(), u);
    /// ```
    pub fn from_univariate(&self, p: &T::Univariate, v: usize) -> MPolynomial<T> {
        let var = self.var_fields(v);
        let dense = T::from_univariate(self.ctx(), p);
        let top = dense.len().saturating_sub(1) as u64;
        let fields = |k: u64| -> Vec<u64> {
            var.iter()
                .map(|&x| x.checked_mul(k).expect("the exponents overflow"))
                .collect()
        };
        let bits = width_of(&fields(top));
        let mut keys = Vec::new();
        let mut coeffs = Vec::new();
        // The powers of one variable from the highest down are in every order.
        for (k, c) in dense.into_iter().enumerate().rev() {
            if !c.is_zero() {
                self.pack(&fields(k as u64), bits, &mut keys);
                coeffs.push(c);
            }
        }
        MPolynomial::from_sorted(self, bits, keys, coeffs)
    }
}

impl MPolynomial<Number> {
    /// The same polynomial with rational coefficients, in the ring `ring` of the same
    /// variables. Where the two rings have the same order the terms are not sorted again.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let q = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let p = z.parse("3*x*y - 6").unwrap();
    /// assert_eq!(p.to_rational(&q), q.parse("3*x*y - 6").unwrap());
    /// ```
    pub fn to_rational(&self, ring: &Ring<Rational>) -> MPolynomial<Rational> {
        self.map_into(ring, |c| Rational::from_integer(c.clone()))
    }

    /// The polynomial with every coefficient taken to the coefficients of `ring`, which has
    /// the same variables: reduced modulo the prime of a ring of residues (`u64` or
    /// [`Residue`]), the terms that vanish dropped; as it is for the rationals. Where the two
    /// rings have the same order the terms are not sorted again.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 5).unwrap();
    /// let p = z.parse("7*x^2 - 10*x*y - y + 4").unwrap();
    /// let image = p.reduce_into(&f);
    /// assert_eq!(image.to_string(), "2*x^2 + 4*y + 4");
    /// assert_eq!(image.lift(&z).to_string(), "2*x^2 + 4*y + 4");
    /// assert_eq!(image.lift_symmetric(&z).to_string(), "2*x^2 - y - 1");
    /// ```
    pub fn reduce_into<U: Coefficient>(&self, ring: &Ring<U>) -> MPolynomial<U> {
        self.with_coeffs_in(ring, U::from_numbers(ring.ctx(), &self.coeffs))
    }
}

impl MPolynomial<Rational> {
    /// The least positive integer `d` such that `d·self` has integer coefficients, and that
    /// polynomial in the ring `ring` of the same variables: `(d·self, d)`. For 0 it is 0 and 1.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let q = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = q.parse("2/3*x - 4/5*y").unwrap();
    /// let (n, d) = p.clear_denominators(&z);
    /// assert_eq!((n.to_string(), d), ("10*x - 12*y".to_string(), Number::from(15)));
    /// ```
    pub fn clear_denominators(&self, ring: &Ring<Number>) -> (MPolynomial<Number>, Number) {
        let mut d = Number::from(1u8);
        for c in &self.coeffs {
            if *c.denom() != 1u8 {
                d = d.lcm(c.denom());
            }
        }
        let p = self.map_into(ring, |c| {
            if *c.denom() == 1u8 {
                c.numer() * &d
            } else {
                c.numer() * &d.div_exact(c.denom())
            }
        });
        (p, d)
    }

    /// The primitive integer polynomial that `self` is a positive rational multiple of, in the
    /// ring `ring` of the same variables, and that multiple, the
    /// [`content`](MPolynomial::content): `(p, c)` with `self = c·p`. For 0 it is 0 and 0.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let q = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = q.parse("2/3*x - 4/5*y").unwrap();
    /// let (n, c) = p.to_primitive_integer(&z);
    /// assert_eq!(n.to_string(), "5*x - 6*y");
    /// assert_eq!(c, Rational::new(Number::from(2), Number::from(15)));
    /// assert_eq!(n.to_rational(&q).scale(&c), p);
    /// ```
    pub fn to_primitive_integer(&self, ring: &Ring<Number>) -> (MPolynomial<Number>, Rational) {
        let content = self.content();
        if self.is_zero() {
            return (ring.zero(), content);
        }
        // c / (g/l) = (numerator / g) · (l / denominator), both exactly.
        let (g, l) = (content.numer(), content.denom());
        let p = self.map_into(ring, |c| c.numer().div_exact(g) * l.div_exact(c.denom()));
        (p, content)
    }
}

impl MPolynomial<u64> {
    /// The integer polynomial of the least residues that are not negative, `0..p`, in the ring
    /// `ring` of the same variables. See [`MPolynomial::reduce_into`] for an example.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    pub fn lift(&self, ring: &Ring<Number>) -> MPolynomial<Number> {
        self.map_into(ring, |&c| Number::from(c))
    }

    /// The integer polynomial of the residues of the least absolute value, in `-p/2..=p/2`, in
    /// the ring `ring` of the same variables. See [`MPolynomial::reduce_into`] for an example.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    pub fn lift_symmetric(&self, ring: &Ring<Number>) -> MPolynomial<Number> {
        let p = self.ring.ctx().p;
        self.map_into(ring, |&c| {
            if c > p / 2 {
                -Number::from(p - c)
            } else {
                Number::from(c)
            }
        })
    }
}

impl MPolynomial<Residue> {
    /// The integer polynomial of the least residues that are not negative, `0..p`, in the ring
    /// `ring` of the same variables.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Residue, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let f = Ring::<Residue>::modulo_number(&["x", "y"], Order::Lex, &Number::from(13)).unwrap();
    /// let image = z.parse("20*x - y").unwrap().reduce_into(&f);
    /// assert_eq!(image.lift(&z).to_string(), "7*x + 12*y");
    /// assert_eq!(image.lift_symmetric(&z).to_string(), "-6*x - y");
    /// ```
    pub fn lift(&self, ring: &Ring<Number>) -> MPolynomial<Number> {
        self.map_into(ring, |c| c.0.clone())
    }

    /// The integer polynomial of the residues of the least absolute value, in `-p/2..=p/2`, in
    /// the ring `ring` of the same variables. See [`MPolynomial::lift`] for an example.
    ///
    /// # Panics
    ///
    /// Panics if the rings differ in their variables.
    pub fn lift_symmetric(&self, ring: &Ring<Number>) -> MPolynomial<Number> {
        let p = &self.ring.ctx().p;
        self.map_into(ring, |c| {
            if &(&c.0 + &c.0) > p {
                &c.0 - p
            } else {
                c.0.clone()
            }
        })
    }
}
