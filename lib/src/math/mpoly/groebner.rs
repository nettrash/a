//! Gröbner bases: reduced bases, normal forms and membership, the dimension and the degree of
//! an ideal, elimination, and the operations on ideals. [`groebner_basis`] builds a basis by
//! F4 modulo a word prime, by F4 modulo several primes with a proof of the result over the
//! rationals, and by Buchberger's algorithm modulo a prime of any size;
//! [`GroebnerBasis::buchberger`] is Buchberger's algorithm for every field.

mod buchberger;
mod monomial;
mod work;

use super::MPolynomial;
use super::coeff::sealed::Coefficient as _;
use super::coeff::{Coefficient, Residue};
use super::ring::{Order, Ring};
use super::terms::compare;
use crate::math::numbers::Number;
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;
use std::sync::OnceLock;
use work::{Env, Tail, Work};

/// What a basis needs of the coefficients of a field, sealed.
pub(crate) mod ops {
    use super::{Coefficient, MPolynomial, Ring};

    /// The working multiple of a polynomial and the multipliers of a step of a reduction.
    pub trait Ops: Coefficient {
        /// Scales the coefficients of a polynomial, the leading one first and not 0, to its
        /// working multiple: integers with no common factor and a positive leading one over
        /// the rationals; a leading 1 over a prime field.
        fn canonical(c: &Self::Context, coeffs: &mut [Self]);
        /// `(u, v)` with `u·a = v·b` and `u ≠ 0`, for `a` and `b` that are not 0: integers
        /// where `a` and `b` are; `u = 1` in a prime field.
        fn cross(c: &Self::Context, a: &Self, b: &Self) -> (Self, Self);
        /// Divides the coefficients of the two parts of a polynomial by a common factor of
        /// them all, which is returned: the greatest one of integers over the rationals, 1 and
        /// nothing done over a prime field.
        fn primitive(c: &Self::Context, a: &mut [Self], b: &mut [Self]) -> Self;
        /// Whether a coefficient is long: a factor that the coefficients were scaled by, long
        /// enough for a common factor of them to be looked for, or a leading coefficient too
        /// long to reduce tails by. Past 256 bits over the rationals; never in a prime field.
        fn long(a: &Self) -> bool;
        /// The reduced basis of the ideal of `generators`, all of `ring`, by a method faster
        /// than Buchberger's where the type has one: F4 over a prime of one word, and over the
        /// rationals F4 modulo several primes, lifted and verified.
        fn fast_basis(
            ring: &Ring<Self>,
            generators: &[MPolynomial<Self>],
        ) -> Option<Vec<MPolynomial<Self>>> {
            let _ = (ring, generators);
            None
        }
    }
}

/// A coefficient type that is a field, over which an ideal has a Gröbner basis here:
/// [`Rational`], `u64` (the residues of a prime of one word) and [`Residue`] (those of a prime
/// of any size). The trait is sealed. A polynomial over the integers ([`Number`]) is first
/// written in the ring of the same variables over the rationals.
pub trait Field: Coefficient + ops::Ops + super::fglm::Quotients {}

impl Field for Rational {}
impl Field for u64 {}
impl Field for Residue {}

impl ops::Ops for Rational {
    fn fast_basis(
        ring: &Ring<Rational>,
        generators: &[MPolynomial<Rational>],
    ) -> Option<Vec<MPolynomial<Rational>>> {
        Some(super::f4::f4_rational(ring, generators))
    }
    fn canonical(_: &(), coeffs: &mut [Rational]) {
        let mut l = Number::from(1u8);
        for x in coeffs.iter() {
            if !x.is_integer() {
                l = l.lcm(x.denom());
            }
        }
        let ints: Vec<Number> = coeffs
            .iter()
            .map(|x| x.numer() * &(&l / x.denom()))
            .collect();
        let mut g = Number::default();
        for x in &ints {
            g = g.gcd(x);
            if g == 1u8 {
                break;
            }
        }
        if ints[0].is_negative() {
            g = -g;
        }
        for (x, n) in coeffs.iter_mut().zip(ints) {
            *x = Rational::from_integer(&n / &g);
        }
    }

    fn cross(_: &(), a: &Rational, b: &Rational) -> (Rational, Rational) {
        if a.is_integer() && b.is_integer() {
            let g = a.numer().gcd(b.numer());
            (
                Rational::from_integer(b.numer() / &g),
                Rational::from_integer(a.numer() / &g),
            )
        } else {
            (Rational::from_integer(Number::from(1u8)), a / b)
        }
    }

    fn long(a: &Rational) -> bool {
        a.numer().bits() > 256
    }

    fn primitive(_: &(), a: &mut [Rational], b: &mut [Rational]) -> Rational {
        let mut g = Number::default();
        for x in a.iter().chain(b.iter()) {
            if !x.is_integer() {
                return Rational::from_integer(Number::from(1u8));
            }
            g = g.gcd(x.numer());
            if g == 1u8 {
                return Rational::from_integer(g);
            }
        }
        if g.is_zero() {
            return Rational::from_integer(Number::from(1u8));
        }
        for x in a.iter_mut().chain(b.iter_mut()) {
            *x = Rational::from_integer(x.numer() / &g);
        }
        Rational::from_integer(g)
    }
}

/// The working multiple over a prime field is the monic one, and a step needs one quotient.
macro_rules! prime_field {
    ($($t:ty => $fast:expr),*) => {$(
        impl ops::Ops for $t {
            fn fast_basis(
                ring: &Ring<$t>,
                generators: &[MPolynomial<$t>],
            ) -> Option<Vec<MPolynomial<$t>>> {
                let fast: fn(&Ring<$t>, &[MPolynomial<$t>]) -> Option<Vec<MPolynomial<$t>>> = $fast;
                fast(ring, generators)
            }
                    fn canonical(c: &Self::Context, coeffs: &mut [Self]) {
                if coeffs[0].is_one() {
                    return;
                }
                let inverse = Self::div(c, &Self::one(c), &coeffs[0]).expect("a field");
                for x in coeffs.iter_mut() {
                    *x = Self::mul(c, x, &inverse);
                }
            }

            fn cross(c: &Self::Context, a: &Self, b: &Self) -> (Self, Self) {
                let v = if b.is_one() {
                    a.clone()
                } else {
                    Self::div(c, a, b).expect("a field")
                };
                (Self::one(c), v)
            }

            fn long(_: &Self) -> bool {
                false
            }

            fn primitive(c: &Self::Context, _: &mut [Self], _: &mut [Self]) -> Self {
                Self::one(c)
            }
        }
    )*};
}
prime_field!(u64 => |r, g| Some(super::f4::f4_word(r, g)), Residue => |_, _| None);

/// A Gröbner basis of an ideal for the monomial order of its ring: the reduced one, so it is
/// the only one the ideal has for that order, and two ideals are equal exactly when their bases
/// are.
///
/// The basis is reduced: the leading coefficient of every polynomial is 1, and no term of a
/// polynomial is divisible by the leading monomial of another. The zero ideal has the empty
/// basis, the whole ring the basis of the polynomial 1.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{GroebnerBasis, Order, Ring};
/// use a::math::rational::Rational;
///
/// // A circle and a line: two points.
/// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
/// let circle = r.parse("x^2 + y^2 - 1").unwrap();
/// let line = r.parse("x - y").unwrap();
/// let g = GroebnerBasis::buchberger(&r, &[circle.clone(), line]);
/// let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
/// assert_eq!(text, ["y^2 - 1/2", "x - y"]);
/// assert!(g.contains(&circle));
/// assert_eq!(g.normal_form(&r.parse("x^3").unwrap()).to_string(), "1/2*y");
/// assert_eq!((g.dimension(), g.degree()), (Some(0), Some(2u8.into())));
/// ```
#[derive(Clone, Debug)]
pub struct GroebnerBasis<T: Coefficient> {
    ring: Ring<T>,
    polys: Vec<MPolynomial<T>>,
    /// The leading monomials of a basis of the same ideal for an order by the total degree.
    graded: OnceLock<Vec<Vec<u64>>>,
}

impl<T: Coefficient> PartialEq for GroebnerBasis<T> {
    /// Whether the two are bases of one ideal of one ring.
    fn eq(&self, other: &Self) -> bool {
        self.ring == other.ring && self.polys == other.polys
    }
}

/// The reduced basis of a Gröbner basis of any shape, all of one ring: the polynomials whose
/// leading monomials no other's divides, their tails reduced by the others, monic, the smallest
/// leading monomial first.
pub(crate) fn reduce_basis<T: Field>(polys: Vec<MPolynomial<T>>) -> Vec<MPolynomial<T>> {
    let Some(first) = polys.first() else {
        return polys;
    };
    let ring = first.ring().clone();
    let env = Env::new(&ring);
    let work: Vec<Work<T>> = polys.iter().map(|p| env.import(p)).collect();
    buchberger::reduce(&env, work)
        .iter()
        .map(|p| env.export(p))
        .collect()
}

/// Whether an order compares first by the total degree.
fn by_degree(order: &Order, n: usize) -> bool {
    n <= 1
        || match order {
            Order::Lex => false,
            Order::GradedLex | Order::GradedRevLex => true,
            Order::Weighted(w) => w.iter().all(|&x| x == w[0]),
            Order::Blocks(sizes) => sizes.len() == 1,
        }
}

/// `p` in `ring`, the variable `i` of `p` being the variable `place[i]` of `ring`, or none of
/// its variables, where `p` must be free of it.
fn moved<T: Coefficient>(
    p: &MPolynomial<T>,
    ring: &Ring<T>,
    place: &[Option<usize>],
) -> MPolynomial<T> {
    let terms: Vec<(T, Vec<u64>)> = p
        .terms()
        .map(|(c, e)| {
            let mut to = vec![0u64; ring.variables()];
            for (x, at) in e.iter().zip(place) {
                match at {
                    Some(at) => to[*at] = *x,
                    None => assert_eq!(*x, 0, "a variable that is not of the ring"),
                }
            }
            (c.clone(), to)
        })
        .collect();
    ring.from_terms(&terms)
}

impl<T: Field> GroebnerBasis<T> {
    /// The basis of polynomials that the caller knows to be the reduced Gröbner basis of their
    /// ideal in `ring`: monic, the smallest leading monomial first.
    pub(crate) fn from_reduced(ring: &Ring<T>, polys: Vec<MPolynomial<T>>) -> GroebnerBasis<T> {
        debug_assert!(polys.iter().all(|p| p.ring() == ring && !p.is_zero()));
        GroebnerBasis {
            ring: ring.clone(),
            polys,
            graded: OnceLock::new(),
        }
    }

    /// The reduced Gröbner basis of the ideal of `generators` in `ring`, by Buchberger's
    /// algorithm: the plain method, which the faster ones are checked against. No generators,
    /// or generators that are all 0, give the zero ideal.
    ///
    /// The pairs are kept by the criteria of Gebauer and Möller and taken by their sugar, the
    /// smallest least common multiple first among those of one sugar. Over the rationals the
    /// work is done on integer polynomials without a common factor.
    ///
    /// # Panics
    ///
    /// Panics if a generator is of another ring, or if an exponent passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{GroebnerBasis, Order, Ring};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedRevLex, 32003).unwrap();
    /// let f: Vec<_> = ["x*y - z", "y*z - x", "x*z - y"]
    ///     .iter()
    ///     .map(|s| r.parse(s).unwrap())
    ///     .collect();
    /// let g = GroebnerBasis::buchberger(&r, &f);
    /// assert_eq!(g.len(), 6);
    /// assert!(f.iter().all(|p| g.contains(p)));
    /// assert!(GroebnerBasis::is_groebner_basis(g.polynomials()));
    /// assert!(GroebnerBasis::buchberger(&r, &[]).is_empty());
    /// ```
    pub fn buchberger(ring: &Ring<T>, generators: &[MPolynomial<T>]) -> GroebnerBasis<T> {
        let env = Env::new(ring);
        let work: Vec<Work<T>> = generators.iter().map(|p| env.import(p)).collect();
        let basis: Vec<MPolynomial<T>> = buchberger::buchberger(&env, work)
            .iter()
            .map(|p| env.export(p))
            .collect();
        GroebnerBasis::from_reduced(ring, reduce_basis(basis))
    }

    /// The polynomials of the basis: monic, sorted by their leading monomials, the smallest
    /// first.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    /// let g = groebner_basis(&r, &[r.parse("2*x*y - 2").unwrap(), r.parse("x^2 - y").unwrap()]);
    /// let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["y^2 - x", "x*y - 1", "x^2 - y"]);
    /// ```
    pub fn polynomials(&self) -> &[MPolynomial<T>] {
        &self.polys
    }

    /// The ring of the basis.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// assert_eq!(groebner_basis(&r, &[r.var(0)]).ring(), &r);
    /// ```
    pub fn ring(&self) -> &Ring<T> {
        &self.ring
    }

    /// The number of polynomials of the basis.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x*y").unwrap(), r.parse("x + y").unwrap()]);
    /// assert_eq!(g.len(), 2);
    /// ```
    pub fn len(&self) -> usize {
        self.polys.len()
    }

    /// Whether the basis has no polynomial, which is whether the ideal is the zero ideal.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// assert!(groebner_basis(&r, &[r.zero()]).is_empty());
    /// assert!(!groebner_basis(&r, &[r.one()]).is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.polys.is_empty()
    }

    /// The exponents of the leading monomials of the basis, in its order: the generators of the
    /// ideal of the leading monomials of the ideal, none of which divides another.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 1").unwrap(), r.parse("x - y").unwrap()]);
    /// assert_eq!(g.leading_monomials(), [[0, 2], [1, 0]]);
    /// ```
    pub fn leading_monomials(&self) -> Vec<Vec<u64>> {
        self.polys
            .iter()
            .map(|p| {
                p.leading_exponents()
                    .expect("no polynomial of a basis is 0")
            })
            .collect()
    }

    /// The normal form of `p`: the remainder of its division by the basis, which no leading
    /// monomial of the basis divides a term of. It is the same for every polynomial of the
    /// class of `p` modulo the ideal, and 0 exactly for the polynomials of the ideal.
    ///
    /// # Panics
    ///
    /// Panics if `p` is of another ring, or if an exponent passes 64 bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 - y").unwrap(), r.parse("y^2 - 2").unwrap()]);
    /// let nf = |s: &str| g.normal_form(&r.parse(s).unwrap()).to_string();
    /// assert_eq!(nf("x^5 + x*y^3"), "2*x*y + 2*x");
    /// assert_eq!(nf("x^4 - 2"), "0");
    /// ```
    pub fn normal_form(&self, p: &MPolynomial<T>) -> MPolynomial<T> {
        let env = Env::new(&self.ring);
        let ctx = self.ring.ctx();
        let mut work = env.import(p);
        if work.is_zero() || self.polys.is_empty() {
            return p.clone();
        }
        // p = (first / lead) · work, and the reduction gives factor · the remainder of work.
        let first = work.coeffs[0].clone();
        env.canonical(&mut work);
        let basis: Vec<Work<T>> = self
            .polys
            .iter()
            .map(|g| {
                let mut g = env.import(g);
                env.canonical(&mut g);
                g
            })
            .collect();
        let lead = work.coeffs[0].clone();
        let reducers: Vec<&Work<T>> = basis.iter().collect();
        let (rest, factor) = env.reduce(work, &reducers, Tail::Full);
        let scale = T::div(ctx, &first, &T::mul(ctx, &lead, &factor)).expect("a field");
        env.export(&rest).scale(&scale)
    }

    /// Whether `p` is in the ideal: whether its normal form is 0.
    ///
    /// # Panics
    ///
    /// As [`normal_form`](GroebnerBasis::normal_form).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let (f, h) = (r.parse("x^2 - y").unwrap(), r.parse("x*y - 1").unwrap());
    /// let g = groebner_basis(&r, &[f.clone(), h.clone()]);
    /// assert!(g.contains(&(&(&f * &r.var(1)) - &(&h * &r.var(0)))));
    /// assert!(!g.contains(&r.var(0)));
    /// ```
    pub fn contains(&self, p: &MPolynomial<T>) -> bool {
        self.normal_form(p).is_zero()
    }

    /// Whether the ideal is the whole ring: whether the basis is the polynomial 1, which is
    /// whether the generators have no common zero over an algebraically closed field.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x*y - 1").unwrap(), r.parse("x").unwrap()]);
    /// assert!(g.is_whole_ring());
    /// assert_eq!(g.polynomials(), [r.one()]);
    /// ```
    pub fn is_whole_ring(&self) -> bool {
        self.polys.len() == 1 && self.polys[0].is_constant()
    }

    /// The Krull dimension of the ideal, which is that of its zeros over an algebraically
    /// closed field: 0 for finitely many points, 1 for curves, the number of variables for the
    /// zero ideal; `None` for the whole ring.
    ///
    /// It is the dimension of the ideal of the leading monomials, for any order: the number of
    /// variables less the least number of variables of which every leading monomial has one.
    /// That least number is found by an exact search, which takes a leading monomial that has
    /// none of the variables chosen and tries each of its variables: at most `d^c` steps for a
    /// codimension `c` and leading monomials of at most `d` variables each, times the size of
    /// the basis.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// // The twisted cubic, a curve, under the lexicographic order.
    /// let r = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("y - x^2").unwrap(), r.parse("z - x^3").unwrap()]);
    /// assert_eq!(g.dimension(), Some(1));
    /// assert!(!g.is_zero_dimensional());
    /// assert_eq!(groebner_basis(&r, &[]).dimension(), Some(3));
    /// assert_eq!(groebner_basis(&r, &[r.one()]).dimension(), None);
    /// ```
    pub fn dimension(&self) -> Option<usize> {
        let n = self.ring.variables();
        monomial::codimension(&self.leading_monomials(), n).map(|c| n - c)
    }

    /// Whether the dimension is 0: whether the ideal has finitely many zeros over an
    /// algebraically closed field, and at least one.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 - 1").unwrap(), r.parse("y^2 - x").unwrap()]);
    /// assert!(g.is_zero_dimensional());
    /// ```
    pub fn is_zero_dimensional(&self) -> bool {
        self.dimension() == Some(0)
    }

    /// The leading monomials of the reduced basis of the ideal for an order that compares
    /// first by the total degree: the basis's own where its order does, those of a graded
    /// reverse lexicographic basis computed once otherwise.
    fn graded_leads(&self) -> &[Vec<u64>] {
        self.graded.get_or_init(|| {
            if by_degree(self.ring.order(), self.ring.variables()) {
                return self.leading_monomials();
            }
            let ring = self.ring.with_order(Order::GradedRevLex);
            let polys: Vec<MPolynomial<T>> = self.polys.iter().map(|p| p.in_ring(&ring)).collect();
            groebner_basis(&ring, &polys).leading_monomials()
        })
    }

    /// The numerator `N(t)` of the Hilbert series of the ideal, its coefficients from the
    /// constant one up: the number of the standard monomials of the total degree `s`, for an
    /// order by the total degree, is the coefficient of `t^s` in `N(t) / (1 − t)^n` for the
    /// `n` variables. No coefficients, the polynomial 0, for the whole ring.
    ///
    /// The numerator is that of the ideal of the leading monomials, by the recursion on a
    /// pivot (Bayer and Stillman, Bigatti): `N(J) = N(J + (p)) + t^(deg p) · N(J : p)` for a
    /// power `p` of the variable in the most generators, down to generators without a common
    /// variable. Where the order of the basis does not compare by the total degree first, as
    /// the lexicographic order and most block orders do not, the leading monomials are those
    /// of a graded reverse lexicographic basis of the same ideal, which is computed once and
    /// kept: the numbers of monomials of a degree *at most* `s` outside the leading ideal and
    /// outside the ideal agree only for such orders.
    ///
    /// # Panics
    ///
    /// Panics if the degree of a leading monomial does not fit the memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// // A plane conic: 1 − t², over (1 − t)².
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 1").unwrap()]);
    /// let n: Vec<Number> = [1, 0, -1].into_iter().map(Number::from).collect();
    /// assert_eq!(g.hilbert_numerator(), n);
    /// ```
    pub fn hilbert_numerator(&self) -> Vec<Number> {
        monomial::numerator(self.graded_leads(), self.ring.variables())
    }

    /// The affine Hilbert function at `s`: the dimension of the polynomials of a total degree
    /// at most `s` modulo those of the ideal, which is the number of the standard monomials of
    /// a degree at most `s` for an order by the total degree.
    ///
    /// # Panics
    ///
    /// As [`hilbert_numerator`](GroebnerBasis::hilbert_numerator).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 1").unwrap()]);
    /// // 1; 1, x, y; and from then on two more a degree.
    /// let values: Vec<Number> = (0..5).map(|s| g.hilbert_function(s)).collect();
    /// let expected: Vec<Number> = [1, 3, 5, 7, 9].into_iter().map(Number::from).collect();
    /// assert_eq!(values, expected);
    /// ```
    pub fn hilbert_function(&self, s: u64) -> Number {
        let n = self.ring.variables() as u64;
        let mut total = Number::default();
        for (k, c) in self.hilbert_numerator().iter().enumerate() {
            let Some(rest) = s.checked_sub(k as u64) else {
                break;
            };
            // C(rest + n, n), the coefficient of t^rest in 1 / (1 − t)^(n + 1).
            let mut b = Number::from(1u8);
            for i in 1..=n {
                b = &(&b * &(Number::from(rest) + Number::from(i))) / &Number::from(i);
            }
            total += &(c * &b);
        }
        total
    }

    /// The affine Hilbert polynomial: the polynomial that the
    /// [Hilbert function](GroebnerBasis::hilbert_function) is at every `s` that is large
    /// enough. Its degree is the dimension of the ideal, and its leading coefficient the
    /// [degree](GroebnerBasis::degree) of the ideal over the factorial of the dimension. The
    /// polynomial 0 for the whole ring.
    ///
    /// # Panics
    ///
    /// As [`hilbert_numerator`](GroebnerBasis::hilbert_numerator).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 1").unwrap()]);
    /// // 2s + 1.
    /// assert_eq!(g.hilbert_polynomial().coeffs(), [Rational::from(1), Rational::from(2)]);
    /// ```
    pub fn hilbert_polynomial(&self) -> Polynomial<Rational> {
        let numerator = self.hilbert_numerator();
        if numerator.is_empty() {
            return Polynomial::new(Vec::new());
        }
        let (q, k) = monomial::reduced(&numerator);
        let d = self.ring.variables() - k;
        // Q(t) / (1 − t)^(d + 1) has the coefficient Σ qₖ · C(s − k + d, d) at t^s.
        let mut factorial = Number::from(1u8);
        for i in 1..=d {
            factorial *= &Number::from(i as u64);
        }
        let mut total = vec![Rational::from(0); d + 1];
        for (k, c) in q.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            // ∏ (s − k + i) for i of 1..=d.
            let mut product = vec![Rational::from(1)];
            for i in 1..=d {
                let shift = Rational::from(i as i64 - k as i64);
                let mut next = vec![Rational::from(0); product.len() + 1];
                for (j, x) in product.iter().enumerate() {
                    next[j] = &next[j] + &(x * &shift);
                    next[j + 1] = &next[j + 1] + x;
                }
                product = next;
            }
            let scale = Rational::new(c.clone(), factorial.clone());
            for (t, x) in total.iter_mut().zip(&product) {
                *t = &*t + &(x * &scale);
            }
        }
        Polynomial::new(total)
    }

    /// The degree (the multiplicity) of the ideal; `None` for the whole ring. For the
    /// dimension 0 it is the number of the standard monomials, the dimension of the quotient
    /// of the ring by the ideal as a vector space, which is the number of the zeros counted
    /// with their multiplicities. In general it is the leading coefficient of the
    /// [Hilbert polynomial](GroebnerBasis::hilbert_polynomial) times the factorial of the
    /// dimension `d`: the number of points that a general plane of the codimension `d` has in
    /// common with the zeros. The zero ideal has the degree 1.
    ///
    /// It is the value at 1 of the [numerator](GroebnerBasis::hilbert_numerator) of the
    /// Hilbert series with its factors `1 − t` taken out, so for a basis of an order that does
    /// not compare by the total degree it costs a second basis, as said there.
    ///
    /// # Panics
    ///
    /// As [`hilbert_numerator`](GroebnerBasis::hilbert_numerator).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// // The twisted cubic is a curve of the degree 3, whatever the order of the basis.
    /// let r = Ring::<Rational>::new(&["z", "y", "x"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("y - x^2").unwrap(), r.parse("z - x^3").unwrap()]);
    /// assert_eq!(g.leading_monomials(), [[0, 1, 0], [1, 0, 0]]);
    /// assert_eq!((g.dimension(), g.degree()), (Some(1), Some(Number::from(3))));
    /// ```
    pub fn degree(&self) -> Option<Number> {
        let numerator = self.hilbert_numerator();
        if numerator.is_empty() {
            return None;
        }
        let (q, k) = monomial::reduced(&numerator);
        debug_assert_eq!(Some(self.ring.variables() - k), self.dimension());
        Some(q.iter().fold(Number::default(), |s, c| s + c))
    }

    /// The standard monomials of an ideal of the dimension 0: the exponents of the monomials
    /// that no leading monomial of the basis divides, sorted in the ring's order, the smallest
    /// first. They are a basis of the quotient of the ring by the ideal as a vector space.
    /// `None` where the dimension is not 0, the whole ring included.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 - y").unwrap(), r.parse("y^2 - 2").unwrap()]);
    /// // 1, y, x, x·y.
    /// assert_eq!(g.standard_monomials().unwrap(), [[0, 0], [0, 1], [1, 0], [1, 1]]);
    /// ```
    pub fn standard_monomials(&self) -> Option<Vec<Vec<u64>>> {
        if self.is_whole_ring() {
            return None;
        }
        let found = monomial::outside(&self.leading_monomials(), self.ring.variables())?;
        let mask = self.ring.mask(64);
        let mut keyed: Vec<(Vec<u64>, Vec<u64>)> = found
            .into_iter()
            .map(|e| (self.ring.fields(&e), e))
            .collect();
        keyed.sort_by(|a, b| compare(&a.0, &b.0, &mask));
        Some(keyed.into_iter().map(|(_, e)| e).collect())
    }

    /// Whether `polys`, all of one ring, are a Gröbner basis of the ideal they generate, by the
    /// defining property: the S-polynomial of every two of them has the remainder 0 in the
    /// division by all of them. It is done with the plain operations of the polynomials, for
    /// every pair and without a criterion, so it does not depend on how a basis was made; it
    /// asks neither for a reduced basis nor for monic polynomials, and passes over
    /// polynomials that are 0.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{GroebnerBasis, Order, Ring};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^2 - y").unwrap(), r.parse("x*y - 1").unwrap()];
    /// assert!(!GroebnerBasis::is_groebner_basis(&f));
    /// let g = GroebnerBasis::buchberger(&r, &f);
    /// assert!(GroebnerBasis::is_groebner_basis(g.polynomials()));
    /// ```
    pub fn is_groebner_basis(polys: &[MPolynomial<T>]) -> bool {
        let polys: Vec<&MPolynomial<T>> = polys.iter().filter(|p| !p.is_zero()).collect();
        let Some(first) = polys.first() else {
            return true;
        };
        let ring = first.ring();
        for (j, g) in polys.iter().enumerate() {
            let (b, eg) = g.term(0);
            for f in &polys[..j] {
                let (a, ef) = f.term(0);
                let over = |e: &[u64]| -> Vec<u64> {
                    ef.iter()
                        .zip(&eg)
                        .zip(e)
                        .map(|((x, y), z)| x.max(y) - z)
                        .collect()
                };
                let s = &(&ring.term(b.clone(), &over(&ef)) * *f)
                    - &(&ring.term(a.clone(), &over(&eg)) * *g);
                if !s.div_rem(&polys).1.is_zero() {
                    return false;
                }
            }
        }
        true
    }

    /// The elimination ideal: the polynomials of the ideal that are free of the variables
    /// `eliminate`, as the Gröbner basis of the ideal they generate.
    ///
    /// The basis is in the ring of the same variables in another sequence and with a block
    /// order: the eliminated variables first, then the others, both as they were listed, and
    /// [`Order::elimination`] of the two blocks. A basis of the ideal is computed for that
    /// order, which ranks every monomial with an eliminated variable above every monomial
    /// without one, and its polynomials free of the eliminated variables are the result: a
    /// reduced basis, graded reverse lexicographic in the variables that are left. Its
    /// [dimension](GroebnerBasis::dimension) is that of the ideal it generates in the ring of
    /// all the variables, which counts every eliminated variable as free.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no such variable, or if one is listed twice.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// // The curve of the points (t², t³): its equation in x and y.
    /// let r = Ring::<Rational>::new(&["x", "y", "t"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x - t^2").unwrap(), r.parse("y - t^3").unwrap()]);
    /// let e = g.eliminate(&[2]);
    /// assert_eq!(e.ring().names(), ["t", "x", "y"]);
    /// assert_eq!(e.ring().order(), &Order::Blocks(vec![1, 2]));
    /// let text: Vec<String> = e.polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["x^3 - y^2"]);
    /// ```
    pub fn eliminate(&self, eliminate: &[usize]) -> GroebnerBasis<T> {
        elimination_ideal(&self.ring, &self.polys, eliminate)
    }

    /// The sum of two ideals: the ideal of the generators of both, whose zeros are the common
    /// zeros.
    ///
    /// # Panics
    ///
    /// Panics if the two are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let a = groebner_basis(&r, &[r.parse("x^2 + y^2 - 1").unwrap()]);
    /// let b = groebner_basis(&r, &[r.parse("x - y").unwrap()]);
    /// assert_eq!(a.sum(&b).degree(), Some(2u8.into()));
    /// ```
    pub fn sum(&self, other: &GroebnerBasis<T>) -> GroebnerBasis<T> {
        self.ring.same(&other.ring);
        let all: Vec<MPolynomial<T>> = self.polys.iter().chain(&other.polys).cloned().collect();
        groebner_basis(&self.ring, &all)
    }

    /// The product of two ideals: the ideal of the products of a polynomial of one by a
    /// polynomial of the other.
    ///
    /// # Panics
    ///
    /// Panics if the two are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let a = groebner_basis(&r, &[r.var(0), r.var(1)]);
    /// let text: Vec<String> = a.product(&a).polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["y^2", "x*y", "x^2"]);
    /// ```
    pub fn product(&self, other: &GroebnerBasis<T>) -> GroebnerBasis<T> {
        self.ring.same(&other.ring);
        let all: Vec<MPolynomial<T>> = self
            .polys
            .iter()
            .flat_map(|f| other.polys.iter().map(move |g| f * g))
            .collect();
        groebner_basis(&self.ring, &all)
    }

    /// The ring with one more variable in front, of a name the ring does not have, and the
    /// order that eliminates it; and where the variables of this ring are in that one.
    fn with_parameter(&self) -> (Ring<T>, Vec<Option<usize>>) {
        let n = self.ring.variables();
        let mut name = String::from("t");
        while self.ring.names().contains(&name) {
            name.push('_');
        }
        let mut names: Vec<&str> = vec![&name];
        names.extend(self.ring.names().iter().map(String::as_str));
        let ring = Ring::with_context(
            &names,
            Order::elimination(1, n + 1),
            self.ring.ctx().clone(),
        );
        (ring, (1..=n).map(Some).collect())
    }

    /// The basis, in this ring, of the polynomials free of the parameter in the ideal of
    /// `generators` of the ring `with` the parameter.
    fn without_parameter(&self, with: &Ring<T>, generators: &[MPolynomial<T>]) -> GroebnerBasis<T> {
        let mut back: Vec<Option<usize>> = vec![None];
        back.extend((0..self.ring.variables()).map(Some));
        let free: Vec<MPolynomial<T>> = groebner_basis(with, generators)
            .polys
            .iter()
            .filter(|p| p.degree(0) == Some(0))
            .map(|p| moved(p, &self.ring, &back))
            .collect();
        groebner_basis(&self.ring, &free)
    }

    /// The intersection of two ideals, whose zeros are the zeros of either: the polynomials
    /// free of `t` in the ideal of `t·f` for the `f` of one and `(1 − t)·g` for the `g` of the
    /// other, with one more variable `t` that is eliminated.
    ///
    /// # Panics
    ///
    /// Panics if the two are of different rings.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let a = groebner_basis(&r, &[r.parse("x^2*y").unwrap()]);
    /// let b = groebner_basis(&r, &[r.parse("x*y^2").unwrap()]);
    /// assert_eq!(a.intersection(&b).polynomials(), [r.parse("x^2*y^2").unwrap()]);
    /// ```
    pub fn intersection(&self, other: &GroebnerBasis<T>) -> GroebnerBasis<T> {
        self.ring.same(&other.ring);
        let (with, place) = self.with_parameter();
        let t = with.var(0);
        let rest = &with.one() - &t;
        let generators: Vec<MPolynomial<T>> = self
            .polys
            .iter()
            .map(|f| &t * &moved(f, &with, &place))
            .chain(other.polys.iter().map(|g| &rest * &moved(g, &with, &place)))
            .collect();
        self.without_parameter(&with, &generators)
    }

    /// The quotient of the ideal by the polynomial `f`: the polynomials whose products by `f`
    /// are in the ideal. The intersection of the ideal with the multiples of `f`, divided by
    /// `f`; the whole ring for `f = 0`.
    ///
    /// # Panics
    ///
    /// Panics if `f` is of another ring.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2*y").unwrap(), r.parse("y^3").unwrap()]);
    /// let q = g.quotient(&r.var(0));
    /// let text: Vec<String> = q.polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["y^3", "x*y"]);
    /// ```
    pub fn quotient(&self, f: &MPolynomial<T>) -> GroebnerBasis<T> {
        self.ring.same(f.ring());
        if f.is_zero() {
            return groebner_basis(&self.ring, &[self.ring.one()]);
        }
        let multiples = groebner_basis(&self.ring, core::slice::from_ref(f));
        let quotients: Vec<MPolynomial<T>> = self
            .intersection(&multiples)
            .polys
            .iter()
            .map(|p| p.div_exact(f).expect("a multiple of the divisor"))
            .collect();
        groebner_basis(&self.ring, &quotients)
    }

    /// The saturation of the ideal by the polynomial `f`: the polynomials with a product by a
    /// power of `f` in the ideal, whose zeros are the closure of the zeros of the ideal where
    /// `f` is not 0. By the trick of Rabinowitsch: the polynomials free of `t` in the ideal
    /// with the one more generator `1 − t·f`.
    ///
    /// # Panics
    ///
    /// Panics if `f` is of another ring.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2*(y - 1)").unwrap()]);
    /// assert_eq!(g.saturation(&r.var(0)).polynomials(), [r.parse("y - 1").unwrap()]);
    /// ```
    pub fn saturation(&self, f: &MPolynomial<T>) -> GroebnerBasis<T> {
        self.ring.same(f.ring());
        let (with, place) = self.with_parameter();
        let mut generators: Vec<MPolynomial<T>> =
            self.polys.iter().map(|g| moved(g, &with, &place)).collect();
        generators.push(&with.one() - &(&with.var(0) * &moved(f, &with, &place)));
        self.without_parameter(&with, &generators)
    }
}

/// The reduced Gröbner basis of the ideal of `generators` in `ring`, for the ring's order. No
/// generators, or generators that are all 0, give the zero ideal, which is why the ring is
/// given.
///
/// The method follows the coefficients: F4 for `u64`, F4 modulo several primes with the
/// result proved for [`Rational`], Buchberger's algorithm for [`Residue`]. The basis is the
/// same one [`GroebnerBasis::buchberger`] gives, as the reduced basis of an ideal is unique.
///
/// # Panics
///
/// Panics if a generator is of another ring, or if an exponent passes 64 bits.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, groebner_basis};
/// use a::math::rational::Rational;
///
/// let r = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
/// let f: Vec<_> = ["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"]
///     .iter()
///     .map(|s| r.parse(s).unwrap())
///     .collect();
/// let g = groebner_basis(&r, &f);
/// let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
/// assert_eq!(text, ["z^3 - 1", "y^2 + y*z + z^2", "x + y + z"]);
/// ```
pub fn groebner_basis<T: Field>(ring: &Ring<T>, generators: &[MPolynomial<T>]) -> GroebnerBasis<T> {
    for g in generators {
        ring.same(g.ring());
    }
    match T::fast_basis(ring, generators) {
        Some(basis) => GroebnerBasis::from_reduced(ring, basis),
        None => GroebnerBasis::buchberger(ring, generators),
    }
}

/// The elimination ideal of the ideal of `generators` in `ring`: its polynomials free of the
/// variables `eliminate`, as a Gröbner basis in the ring that [`GroebnerBasis::eliminate`]
/// describes, with the eliminated variables first and a block order.
///
/// # Panics
///
/// Panics if a generator is of another ring, if the ring has no such variable, or if one is
/// listed twice.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, elimination_ideal};
/// use a::math::rational::Rational;
///
/// // A circle by its rational points: x = (1 − t²)/(1 + t²), y = 2t/(1 + t²).
/// let r = Ring::<Rational>::new(&["t", "x", "y"], Order::Lex);
/// let f = [
///     r.parse("x*(1 + t^2) - (1 - t^2)").unwrap(),
///     r.parse("y*(1 + t^2) - 2*t").unwrap(),
/// ];
/// let e = elimination_ideal(&r, &f, &[0]);
/// let text: Vec<String> = e.polynomials().iter().map(|p| p.to_string()).collect();
/// assert_eq!(text, ["x^2 + y^2 - 1"]);
/// ```
pub fn elimination_ideal<T: Field>(
    ring: &Ring<T>,
    generators: &[MPolynomial<T>],
    eliminate: &[usize],
) -> GroebnerBasis<T> {
    let n = ring.variables();
    for (i, &v) in eliminate.iter().enumerate() {
        assert!(v < n, "no such variable");
        assert!(!eliminate[..i].contains(&v), "a variable is listed twice");
    }
    let k = eliminate.len();
    let sequence: Vec<usize> = eliminate
        .iter()
        .copied()
        .chain((0..n).filter(|v| !eliminate.contains(v)))
        .collect();
    let mut place = vec![None; n];
    for (to, &from) in sequence.iter().enumerate() {
        place[from] = Some(to);
    }
    let names: Vec<&str> = sequence.iter().map(|&v| ring.names()[v].as_str()).collect();
    let blocks = Ring::with_context(&names, Order::elimination(k, n), ring.ctx().clone());
    let moved: Vec<MPolynomial<T>> = generators
        .iter()
        .map(|p| {
            ring.same(p.ring());
            moved(p, &blocks, &place)
        })
        .collect();
    let free: Vec<MPolynomial<T>> = groebner_basis(&blocks, &moved)
        .polys
        .into_iter()
        .filter(|p| (0..k).all(|v| p.degree(v) == Some(0)))
        .collect();
    GroebnerBasis::from_reduced(&blocks, free)
}
