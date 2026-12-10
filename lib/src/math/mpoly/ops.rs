//! Values, substitution, derivatives, the view in one variable and the content.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::ring::Ring;
use super::terms::{field_of, key_divides, key_sub};
use crate::math::numbers::Number;
use std::collections::BTreeMap;

/// What a polynomial is evaluated into by Horner's rule: the values of the coefficients, their
/// sums, and their products by a power of what stands for a variable.
trait Target<T> {
    type Value;
    /// The value of the coefficient `c`.
    fn constant(&self, c: &T) -> Self::Value;
    /// `a + b`.
    fn add(&self, a: Self::Value, b: Self::Value) -> Self::Value;
    /// `a · xᵥ^k` for what stands for the variable `v`.
    fn times_power(&self, a: Self::Value, v: usize, k: u64) -> Self::Value;
}

/// The value of the terms `terms`, the exponents and the coefficient of each, which are sorted
/// from the greatest exponents down, lexicographically, and agree in the variables before `v`:
/// Horner's rule in the variable `v`, each of its coefficients by the same rule in the next.
fn horner<T, G: Target<T>>(terms: &[(Vec<u64>, &T)], v: usize, g: &G) -> G::Value {
    if v == terms[0].0.len() {
        return g.constant(terms[0].1);
    }
    let mut total: Option<(G::Value, u64)> = None;
    let mut from = 0;
    while from < terms.len() {
        let e = terms[from].0[v];
        let to = from + terms[from..].partition_point(|t| t.0[v] == e);
        let inner = horner(&terms[from..to], v + 1, g);
        total = Some(match total {
            None => (inner, e),
            Some((sum, last)) => (g.add(g.times_power(sum, v, last - e), inner), e),
        });
        from = to;
    }
    let (sum, last) = total.expect("a term");
    g.times_power(sum, v, last)
}

/// The values of the variables at a point.
struct Point<'a, T: Coefficient> {
    ctx: &'a T::Context,
    at: &'a [T],
}

/// `x^k`, by squaring.
fn power<T: Coefficient>(ctx: &T::Context, x: &T, mut k: u64) -> T {
    let mut r = T::one(ctx);
    let mut b = x.clone();
    while k > 0 {
        if k & 1 == 1 {
            r = T::mul(ctx, &r, &b);
        }
        k >>= 1;
        if k > 0 {
            b = T::mul(ctx, &b, &b);
        }
    }
    r
}

impl<T: Coefficient> Target<T> for Point<'_, T> {
    type Value = T;
    fn constant(&self, c: &T) -> T {
        c.clone()
    }
    fn add(&self, a: T, b: T) -> T {
        T::add(self.ctx, &a, &b)
    }
    fn times_power(&self, a: T, v: usize, k: u64) -> T {
        match k {
            0 => a,
            1 => T::mul(self.ctx, &a, &self.at[v]),
            _ => T::mul(self.ctx, &a, &power(self.ctx, &self.at[v], k)),
        }
    }
}

/// The polynomials that stand for the variables.
struct Images<'a, T: Coefficient> {
    ring: &'a Ring<T>,
    of: &'a [MPolynomial<T>],
}

impl<T: Coefficient> Target<T> for Images<'_, T> {
    type Value = MPolynomial<T>;
    fn constant(&self, c: &T) -> MPolynomial<T> {
        self.ring.constant(c.clone())
    }
    fn add(&self, a: MPolynomial<T>, b: MPolynomial<T>) -> MPolynomial<T> {
        &a + &b
    }
    fn times_power(&self, a: MPolynomial<T>, v: usize, k: u64) -> MPolynomial<T> {
        match k {
            0 => a,
            1 => &a * &self.of[v],
            _ => &a * &self.of[v].pow(k),
        }
    }
}

impl<T: Coefficient> MPolynomial<T> {
    /// The terms, the exponents and the coefficient of each, from the greatest exponents down,
    /// lexicographically.
    fn lex_terms(&self) -> Vec<(Vec<u64>, &T)> {
        let mut terms: Vec<(Vec<u64>, &T)> = self.terms().map(|(c, e)| (e, c)).collect();
        terms.sort_by(|a, b| b.0.cmp(&a.0));
        terms
    }

    /// The value at the point `at`, a value for every variable: Horner's rule in the first
    /// variable, with coefficients that are values by the same rule in the next. A residue is
    /// given as the coefficients hold it, below the modulus ([`Ring::coefficient`] makes one).
    ///
    /// # Panics
    ///
    /// Panics if `at` has not a value for every variable, or a value that is not a residue
    /// below the modulus.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("x^2*y - 3*y + 1").unwrap();
    /// assert_eq!(p.eval(&[Number::from(2), Number::from(5)]), Number::from(6));
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    /// assert_eq!(r.parse("x^2*y - 3*y + 1").unwrap().eval(&[2, 5]), 6);
    /// ```
    pub fn eval(&self, at: &[T]) -> T {
        let ctx = self.ring.ctx();
        assert_eq!(
            at.len(),
            self.ring.variables(),
            "a value for every variable"
        );
        assert!(
            at.iter().all(|x| x.is_reduced(ctx)),
            "a value is not a residue below the modulus"
        );
        if self.is_zero() {
            return T::zero(ctx);
        }
        horner(&self.lex_terms(), 0, &Point { ctx, at })
    }

    /// The polynomial with the value `x` in the place of the variable `v`, in the same ring.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`, or if `x` is not a residue below the modulus.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("x^2*y + x*y^2 - x").unwrap();
    /// assert_eq!(p.eval_var(0, &Number::from(2)).to_string(), "2*y^2 + 4*y - 2");
    /// assert_eq!(p.eval_var(1, &Number::from(1)).to_string(), "x^2");
    /// ```
    pub fn eval_var(&self, v: usize, x: &T) -> Self {
        let ring = &self.ring;
        let ctx = ring.ctx();
        assert!(v < ring.variables(), "no such variable");
        assert!(
            x.is_reduced(ctx),
            "the value is not a residue below the modulus"
        );
        // The powers of `x` that the terms have, each made once.
        let mut powers: BTreeMap<u64, T> = BTreeMap::new();
        let terms = self
            .terms()
            .map(|(c, mut e)| {
                let k = core::mem::take(&mut e[v]);
                let p = powers.entry(k).or_insert_with(|| power(ctx, x, k));
                (ring.fields(&e), T::mul(ctx, c, p))
            })
            .collect();
        MPolynomial::from_fields(ring, terms)
    }

    /// The polynomial with the polynomial `images[v]` in the place of each variable `v`: the
    /// composition. The images are of one ring, which may be another than this polynomial's
    /// with the same coefficients, and the result is of their ring. It is Horner's rule in the
    /// first variable, with coefficients made by the same rule in the next.
    ///
    /// # Panics
    ///
    /// Panics if there is not an image for every variable, if the images are of different
    /// rings or of other coefficients than this polynomial's, or if an exponent of the result
    /// passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let s = Ring::<Number>::new(&["t"], Order::Lex);
    /// let p = r.parse("x^2 - y").unwrap();
    /// let images = [s.parse("t + 1").unwrap(), s.parse("2*t").unwrap()];
    /// assert_eq!(p.substitute(&images).to_string(), "t^2 + 1");
    /// // The variables for themselves give the polynomial again.
    /// assert_eq!(p.substitute(&[r.var(0), r.var(1)]), p);
    /// ```
    pub fn substitute(&self, images: &[MPolynomial<T>]) -> MPolynomial<T> {
        assert_eq!(
            images.len(),
            self.ring.variables(),
            "an image for every variable"
        );
        let ring = images.first().map_or(&self.ring, |p| &p.ring);
        for p in images {
            ring.same(&p.ring);
        }
        assert!(
            ring.d.ctx == self.ring.d.ctx,
            "the images are of other coefficients"
        );
        if self.is_zero() {
            return ring.zero();
        }
        horner(&self.lex_terms(), 0, &Images { ring, of: images })
    }

    /// The partial derivative by the variable `v`. Where the coefficients are residues of a
    /// prime, the terms whose exponent of `v` the prime divides vanish.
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
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("x^3*y^2 + 4*x*y + y^5").unwrap();
    /// assert_eq!(p.derivative(0).to_string(), "3*x^2*y^2 + 4*y");
    /// assert_eq!(p.derivative(1).to_string(), "2*x^3*y + 5*y^4 + 4*x");
    /// ```
    pub fn derivative(&self, v: usize) -> Self {
        let ring = &self.ring;
        let ctx = ring.ctx();
        // Without a key of this width the variable is in no term.
        let Some(var) = ring.key_of(&ring.var_fields(v), self.bits) else {
            return ring.zero();
        };
        let (w, top, j) = (self.words(), ring.top(self.bits), ring.d.var_field[v]);
        let mut keys = Vec::new();
        let mut coeffs = Vec::new();
        for (key, c) in self.key_iter().zip(&self.coeffs) {
            if !key_divides(&var, key, &top) {
                continue;
            }
            let e = Number::from(field_of(key, j, self.bits));
            let c = T::mul(ctx, c, &T::from_number(ctx, &e));
            if !c.is_zero() {
                let at = keys.len();
                keys.resize(at + w, 0);
                key_sub(key, &var, &mut keys[at..]);
                coeffs.push(c);
            }
        }
        // Dividing by the variable keeps the order of the terms.
        MPolynomial::from_sorted(ring, self.bits, keys, coeffs)
    }

    /// The polynomial as one in the variable `v` alone: each power of `v` that occurs and its
    /// coefficient, a polynomial of the same ring without `v`, from the highest power down. It
    /// is empty for 0.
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
    /// let r = Ring::<Number>::new(&["x", "y", "z"], Order::GradedRevLex);
    /// let p = r.parse("x*y^2 + z*y^2 - 3*y + x*z + 1").unwrap();
    /// let c = p.coefficients_in(1);
    /// let text: Vec<(u64, String)> = c.iter().map(|(k, q)| (*k, q.to_string())).collect();
    /// assert_eq!(
    ///     text,
    ///     [(2, "x + z".into()), (1, "-3".into()), (0, "x*z + 1".into())]
    /// );
    /// assert_eq!(r.from_coefficients_in(1, &c), p);
    /// ```
    pub fn coefficients_in(&self, v: usize) -> Vec<(u64, MPolynomial<T>)> {
        let ring = &self.ring;
        let var = ring.key_of(&ring.var_fields(v), self.bits);
        let (w, j) = (self.words(), ring.d.var_field[v]);
        let mut parts: BTreeMap<u64, (Vec<u64>, Vec<T>)> = BTreeMap::new();
        for (key, c) in self.key_iter().zip(&self.coeffs) {
            // The power of `v`, 0 where a key of this width cannot hold the variable.
            let e = match &var {
                Some(_) => field_of(key, j, self.bits),
                None => 0,
            };
            let part = parts.entry(e).or_default();
            match &var {
                // Each field of `v^e` is at most the term's, so that the products by `e` keep
                // to their fields.
                Some(var) if e > 0 => part
                    .0
                    .extend(key.iter().zip(var).map(|(k, x)| k - x.wrapping_mul(e))),
                _ => part.0.extend_from_slice(key),
            }
            part.1.push(c.clone());
        }
        debug_assert!(parts.values().all(|p| p.0.len() == p.1.len() * w));
        // Dividing by a power of the variable keeps the order of the terms of a part.
        parts
            .into_iter()
            .rev()
            .map(|(e, (keys, coeffs))| (e, MPolynomial::from_sorted(ring, self.bits, keys, coeffs)))
            .collect()
    }

    /// The content: the positive greatest common divisor of the coefficients over the
    /// integers; over the rationals the positive `c` such that `self / c` has integer
    /// coefficients without a common divisor; the leading coefficient over a prime field.
    /// It is 0 for 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("-6*x^2 + 9*x*y - 15").unwrap();
    /// assert_eq!(p.content(), Number::from(3));
    /// assert_eq!(p.primitive_part().to_string(), "-2*x^2 + 3*x*y - 5");
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("4/3*x - 2/5*y").unwrap();
    /// assert_eq!(p.content(), Rational::new(Number::from(2), Number::from(15)));
    /// assert_eq!(p.primitive_part().to_string(), "10*x - 3*y");
    /// ```
    pub fn content(&self) -> T {
        T::content(self.ring.ctx(), &self.coeffs)
    }

    /// The polynomial divided by its [`content`](MPolynomial::content): primitive over the
    /// integers and the rationals, with the sign of the leading coefficient kept; monic over a
    /// prime field. It is 0 for 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    /// assert_eq!(r.parse("3*x + 5*y").unwrap().primitive_part().to_string(), "x + 4*y");
    /// ```
    pub fn primitive_part(&self) -> Self {
        let ctx = self.ring.ctx();
        let content = self.content();
        if self.is_zero() || content.is_one() {
            return self.clone();
        }
        let coeffs = self
            .coeffs
            .iter()
            .map(|c| T::div(ctx, c, &content).expect("the content divides the coefficients"))
            .collect();
        MPolynomial::from_sorted(&self.ring, self.bits, self.keys.clone(), coeffs)
    }

    /// The polynomial divided by its leading coefficient, so that it leads with 1: `None` for
    /// 0 and, over the integers, when the leading coefficient does not divide every
    /// coefficient.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let p = r.parse("2*x*y - 3*y + 1").unwrap();
    /// assert_eq!(p.to_monic().unwrap().to_string(), "x*y - 3/2*y + 1/2");
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// assert_eq!(r.parse("2*x*y - 3*y").unwrap().to_monic(), None);
    /// assert_eq!(r.parse("-2*x + 4").unwrap().to_monic().unwrap().to_string(), "x - 2");
    /// ```
    pub fn to_monic(&self) -> Option<Self> {
        let ctx = self.ring.ctx();
        let lead = self.coeffs.first()?;
        if lead.is_one() {
            return Some(self.clone());
        }
        let coeffs: Option<Vec<T>> = self.coeffs.iter().map(|c| T::div(ctx, c, lead)).collect();
        Some(MPolynomial::from_sorted(
            &self.ring,
            self.bits,
            self.keys.clone(),
            coeffs?,
        ))
    }

    /// The degree in each variable, `None` for 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y", "z"], Order::GradedRevLex);
    /// let p = r.parse("x^4*y + y^3 + x*y^2").unwrap();
    /// assert_eq!(p.degrees(), Some(vec![4, 3, 0]));
    /// assert_eq!(r.zero().degrees(), None);
    /// ```
    pub fn degrees(&self) -> Option<Vec<u64>> {
        (!self.is_zero()).then(|| self.ring.exponents_of(&self.max_fields()))
    }

    /// Whether every term has the same total degree; 0 is homogeneous.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// assert!(r.parse("x^3 + x*y^2 - 2*y^3").unwrap().is_homogeneous());
    /// assert!(!r.parse("x^3 + x*y").unwrap().is_homogeneous());
    /// ```
    pub fn is_homogeneous(&self) -> bool {
        let mut degrees = self.terms().map(|(_, e)| e.iter().sum::<u64>());
        match degrees.next() {
            Some(first) => degrees.all(|d| d == first),
            None => true,
        }
    }

    /// The leading term as a polynomial, 0 for 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    /// let p = r.parse("3*x*y^2 - x^2 + 7").unwrap();
    /// assert_eq!(p.leading_term().to_string(), "3*x*y^2");
    /// assert_eq!(p.tail().to_string(), "-x^2 + 7");
    /// assert_eq!(&p.leading_term() + &p.tail(), p);
    /// ```
    pub fn leading_term(&self) -> Self {
        let terms = self.len().min(1);
        MPolynomial::from_sorted(
            &self.ring,
            self.bits,
            self.keys[..terms * self.words()].to_vec(),
            self.coeffs[..terms].to_vec(),
        )
    }

    /// The polynomial without its leading term, 0 for 0 and for one term. See
    /// [`MPolynomial::leading_term`] for an example.
    pub fn tail(&self) -> Self {
        let terms = self.len().min(1);
        MPolynomial::from_sorted(
            &self.ring,
            self.bits,
            self.keys[terms * self.words()..].to_vec(),
            self.coeffs[terms..].to_vec(),
        )
    }
}

impl<T: Coefficient> Ring<T> {
    /// The coefficient that is the image of the integer `n`: itself over the integers and the
    /// rationals, its residue over a prime field. It makes the values that
    /// [`MPolynomial::eval`] takes.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Residue, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let p = Number::from(1_000_000_007u64);
    /// let r = Ring::<Residue>::modulo_number(&["x", "y"], Order::Lex, &p).unwrap();
    /// let at = [r.coefficient(&Number::from(-1)), r.coefficient(&Number::from(3))];
    /// let value = r.parse("x*y + 4").unwrap().eval(&at);
    /// assert_eq!(*value.value(), Number::from(1));
    /// ```
    pub fn coefficient(&self, n: &Number) -> T {
        T::from_number(self.ctx(), n)
    }

    /// The polynomial `Σ cₖ·xᵥ^k` of the powers `k` of the variable `v` and their coefficients
    /// `cₖ`: what [`MPolynomial::coefficients_in`] takes apart. The powers may come in any
    /// order and more than once, and a coefficient may have the variable `v`.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`, if a coefficient is of another ring, or if an
    /// exponent of the result passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    /// use a::math::numbers::Number;
    ///
    /// let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    /// let parts = [(2, r.parse("y + 1").unwrap()), (0, r.parse("y^3").unwrap())];
    /// assert_eq!(r.from_coefficients_in(0, &parts).to_string(), "x^2*y + x^2 + y^3");
    /// ```
    pub fn from_coefficients_in(
        &self,
        v: usize,
        parts: &[(u64, MPolynomial<T>)],
    ) -> MPolynomial<T> {
        let var = self.var_fields(v);
        let mut sums: Vec<MPolynomial<T>> = parts
            .iter()
            .map(|(k, c)| {
                self.same(&c.ring);
                let f: Vec<u64> = var
                    .iter()
                    .map(|&x| x.checked_mul(*k).expect("the exponents overflow"))
                    .collect();
                c.mul_monomial(&f)
            })
            .collect();
        // The sum by halves, so that every term is merged about log₂ of the parts times.
        while sums.len() > 1 {
            sums = sums
                .chunks(2)
                .map(|pair| match pair {
                    [a, b] => a + b,
                    _ => pair[0].clone(),
                })
                .collect();
        }
        sums.pop().unwrap_or_else(|| self.zero())
    }
}
