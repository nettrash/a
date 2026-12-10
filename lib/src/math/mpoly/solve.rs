//! The solving of systems of polynomial equations: what the set of solutions is, and for a
//! finite one its rational parametrisation, its real solutions in certified boxes, its complex
//! solutions and its rational ones; the solutions in a prime field; minimal polynomials in the
//! quotient by a zero-dimensional ideal, eliminants and the shape position.

#[cfg(feature = "float")]
mod complex;
pub(crate) mod eliminant;
mod field;
mod interval;
mod param;
mod real;
pub(crate) mod verify;

use super::MPolynomial;
use super::groebner::{Field, GroebnerBasis, groebner_basis};
use super::ring::{Order, Ring};
use crate::math::numbers::Number;
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;
use std::sync::Arc;

#[cfg(feature = "float")]
pub use complex::{ComplexBox, ComplexSolution};
pub use real::RealSolution;

/// What the set of the solutions of a system of polynomial equations is, the solutions taken
/// in the algebraic closure of the field of the coefficients (the complex numbers for the
/// rationals).
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, Solutions, solve};
/// use a::math::rational::Rational;
///
/// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
/// let p = |s: &str| r.parse(s).unwrap();
/// // Two circles that do not meet in the real plane meet in two complex points.
/// let two = solve(&r, &[p("x^2 + y^2 - 1"), p("(x - 3)^2 + y^2 - 1")]);
/// assert_eq!(two.dimension(), Some(0));
/// assert_eq!(two.finite().unwrap().count(), 2);
/// // A circle alone is a curve.
/// assert!(matches!(solve(&r, &[p("x^2 + y^2 - 1")]), Solutions::PositiveDimension(1)));
/// // Two parallel lines.
/// assert!(matches!(solve(&r, &[p("x + y"), p("x + y - 1")]), Solutions::Empty));
/// ```
#[derive(Clone, Debug)]
pub enum Solutions<S> {
    /// No solution, in no extension of the field: the ideal is the whole ring.
    Empty,
    /// Finitely many solutions, and at least one.
    Finite(S),
    /// Infinitely many solutions: a set of this dimension, which is at least 1.
    PositiveDimension(usize),
}

impl<S> Solutions<S> {
    /// The finite set of solutions, `None` if there are none or infinitely many.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let found = solve(&r, &[r.parse("x - y").unwrap(), r.parse("y^2 - 4").unwrap()]);
    /// assert_eq!(found.finite().unwrap().degree(), 2);
    /// assert!(solve(&r, &[r.parse("x - y").unwrap()]).finite().is_none());
    /// ```
    pub fn finite(self) -> Option<S> {
        match self {
            Solutions::Finite(s) => Some(s),
            _ => None,
        }
    }

    /// The dimension of the set of solutions: `None` for the empty set, 0 for a finite one.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    /// assert_eq!(solve(&r, &[r.parse("x*y - z").unwrap()]).dimension(), Some(2));
    /// assert_eq!(solve(&r, &[r.one()]).dimension(), None);
    /// ```
    pub fn dimension(&self) -> Option<usize> {
        match self {
            Solutions::Empty => None,
            Solutions::Finite(_) => Some(0),
            Solutions::PositiveDimension(d) => Some(*d),
        }
    }
}

/// A rational parametrisation of the solutions of a system with finitely many of them
/// (a rational univariate representation, Rouillier 1999): a linear form `t = Σ cᵢxᵢ` that
/// takes a different value at each solution, the square-free polynomial `f` whose roots are
/// those values, and for each variable a polynomial `gᵢ` with
///
/// ```text
/// xᵢ = gᵢ(θ) / f′(θ)
/// ```
///
/// at the solution of the root `θ` of `f`. The solutions are the roots of `f`, one for one.
///
/// `f` has integer coefficients without a common divisor and a positive leading one; the `gᵢ`
/// are of smaller degrees than `f` and have rational coefficients. The denominator is the
/// derivative `f′` for every variable.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::numbers::Number;
/// use a::math::rational::Rational;
///
/// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
/// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
/// let found = solve(&r, &f).finite().unwrap();
/// let p = found.parametrisation();
/// // The form is y.
/// assert_eq!(p.form(), [Number::from(0), Number::from(1)]);
/// assert_eq!(p.polynomial().to_string(), "x^4 - 5*x^2 + 4");
/// assert_eq!(p.denominator().to_string(), "4*x^3 - 10*x");
/// assert_eq!(p.numerators()[0].to_string(), "8*x^2 - 20");
/// // At y = 1: x = (8 − 20) / (4 − 10) = 2.
/// assert_eq!(p.coordinate(0).to_string(), "-1/2*x^3 + 5/2*x");
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Parametrisation {
    form: Vec<Number>,
    polynomial: Polynomial<Rational>,
    denominator: Polynomial<Rational>,
    numerators: Vec<Polynomial<Rational>>,
    factors: Vec<(Polynomial<Rational>, u32)>,
}

impl Parametrisation {
    /// The coefficients `cᵢ` of the separating form `t = Σ cᵢxᵢ`, one for each variable.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::numbers::Number;
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let p = found.parametrisation();
    /// // The form is y.
    /// assert_eq!(p.form(), [Number::from(0), Number::from(1)]);
    /// ```
    pub fn form(&self) -> &[Number] {
        &self.form
    }

    /// The polynomial `f`: square-free, primitive with integer coefficients and a positive
    /// leading one; its roots are the values of the form at the solutions.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let p = found.parametrisation();
    /// assert_eq!(p.polynomial().to_string(), "x^4 - 5*x^2 + 4");
    /// ```
    pub fn polynomial(&self) -> &Polynomial<Rational> {
        &self.polynomial
    }

    /// The denominator of every coordinate: the derivative `f′`, which is not 0 at a root of
    /// `f`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let p = found.parametrisation();
    /// assert_eq!(p.denominator().to_string(), "4*x^3 - 10*x");
    /// assert_eq!(*p.denominator(), p.polynomial().derivative());
    /// ```
    pub fn denominator(&self) -> &Polynomial<Rational> {
        &self.denominator
    }

    /// The numerators `gᵢ`, one for each variable.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let p = found.parametrisation();
    /// // x = (8·y² − 20) / (4·y³ − 10·y) at a solution, where the form is y.
    /// assert_eq!(p.numerators()[0].to_string(), "8*x^2 - 20");
    /// assert_eq!(p.numerators().len(), 2);
    /// ```
    pub fn numerators(&self) -> &[Polynomial<Rational>] {
        &self.numerators
    }

    /// The factors of `f` by the multiplicities of the solutions: the roots of the factor
    /// `(q, e)` are the solutions of the multiplicity `e`. The factors are primitive with
    /// integer coefficients, their product is `f`, and the multiplicities are in ascending
    /// order; a system whose solutions are all simple has the one factor `(f, 1)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // An ellipse inside a circle that it touches at (±2, 0).
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// // Two points, each of them twice.
    /// let m = found.parametrisation().multiplicities();
    /// assert_eq!(m.len(), 1);
    /// assert_eq!((m[0].0.degree(), m[0].1), (Some(2), 2));
    /// ```
    pub fn multiplicities(&self) -> &[(Polynomial<Rational>, u32)] {
        &self.factors
    }

    /// The variable `v` as a polynomial in the form: `h = g·(f′)⁻¹ mod f`, so that `xᵥ = h(θ)`
    /// at the solution of the root `θ`. Its coefficients are much longer than those of the
    /// numerator as a rule.
    ///
    /// # Panics
    ///
    /// Panics if there is no variable `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let p = found.parametrisation();
    /// assert_eq!(p.coordinate(0).to_string(), "-1/2*x^3 + 5/2*x");
    /// // The form is y itself.
    /// assert_eq!(p.coordinate(1).to_string(), "x");
    /// ```
    pub fn coordinate(&self, v: usize) -> Polynomial<Rational> {
        let (g, _, inverse) = self.polynomial.xgcd(&self.denominator);
        debug_assert_eq!(g.degree(), Some(0));
        let inverse = inverse.scale(&g.coeff(0).recip());
        (&self.numerators[v] * &inverse).div_rem(&self.polynomial).1
    }

    /// The solution of the rational root `θ` of `f`.
    fn at(&self, root: &Rational) -> Vec<Rational> {
        let denominator = self.denominator.eval(root);
        self.numerators
            .iter()
            .map(|g| g.eval(root) / &denominator)
            .collect()
    }
}

/// The solutions of a system of polynomial equations over the rationals that has finitely
/// many of them in the complex numbers: their number, their [`Parametrisation`], and the
/// solutions themselves, real, complex and rational. It is made by [`solve`].
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::rational::Rational;
///
/// // An ellipse inside a circle that it touches at (±2, 0): two points, each twice.
/// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
/// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
/// let found = solve(&r, &f).finite().unwrap();
/// assert_eq!((found.degree(), found.count()), (4, 2));
/// assert!(!found.is_radical());
/// let real = found.real_solutions(40);
/// assert_eq!(real.len(), 2);
/// assert_eq!(real[0].exact().unwrap(), [Rational::from(-2), Rational::from(0)]);
/// assert_eq!(real[0].multiplicity(), 2);
/// ```
#[derive(Clone, Debug)]
pub struct ZeroDimensional {
    degree: usize,
    parametrisation: Arc<Parametrisation>,
}

impl ZeroDimensional {
    /// The number of the solutions counted with their multiplicities: the degree of the
    /// ideal, the dimension of the quotient of the ring by it.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // An ellipse inside a circle that it touches at (±2, 0).
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// assert_eq!(found.degree(), 4);
    /// ```
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The number of the solutions in the complex numbers, each counted once: the degree of
    /// the radical of the ideal.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // An ellipse inside a circle that it touches at (±2, 0).
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// assert_eq!(found.count(), 2);
    /// ```
    pub fn count(&self) -> usize {
        self.parametrisation.polynomial.degree().unwrap_or(0)
    }

    /// Whether every solution is simple.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // An ellipse inside a circle that it touches at (±2, 0).
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// assert!(!found.is_radical());
    /// let simple = solve(&r, &[r.parse("x^2 - 1").unwrap(), r.parse("y - x").unwrap()]);
    /// assert!(simple.finite().unwrap().is_radical());
    /// ```
    pub fn is_radical(&self) -> bool {
        self.degree == self.count()
    }

    /// The rational parametrisation of the solutions.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // An ellipse inside a circle that it touches at (±2, 0).
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + 4*y^2 - 4").unwrap(), r.parse("x^2 + y^2 - 4").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// assert_eq!(found.parametrisation().polynomial().degree(), Some(2));
    /// ```
    pub fn parametrisation(&self) -> &Parametrisation {
        &self.parametrisation
    }

    /// The number of the real solutions, each counted once.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^2 + y^2 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// assert_eq!((found.count(), found.count_real()), (4, 2));
    /// ```
    pub fn count_real(&self) -> usize {
        self.parametrisation.polynomial.count_real_roots()
    }

    /// The solutions with rational coordinates, exactly, by ascending values of the separating
    /// form: those of the rational roots of the polynomial of the parametrisation, which is
    /// factored for them.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^2 - 2*y^2").unwrap(), r.parse("(2*y - 1)*(y^2 - 2)").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// // y = 1/2 gives x = ±√(1/2), and y = ±√2 gives x = ±2: no rational point.
    /// assert!(found.rational_solutions().is_empty());
    /// let f = [r.parse("x - 2*y^2").unwrap(), r.parse("(2*y - 1)*(y^2 - 2)").unwrap()];
    /// let found = solve(&r, &f).finite().unwrap();
    /// let half = Rational::new(1.into(), 2.into());
    /// assert_eq!(found.rational_solutions(), [[half.clone(), half]]);
    /// ```
    pub fn rational_solutions(&self) -> Vec<Vec<Rational>> {
        let p = &self.parametrisation;
        let mut roots: Vec<Rational> = p
            .polynomial
            .factor()
            .1
            .iter()
            .filter(|(q, _)| q.degree() == Some(1))
            .map(|(q, _)| Rational::new(-q.coeff(0), q.coeff(1)))
            .collect();
        roots.sort();
        roots.iter().map(|root| p.at(root)).collect()
    }

    /// The real solutions, by ascending values of the separating form, each in a box no
    /// interval of which is longer than `2^-bits`. The boxes are certain: each holds its
    /// solution, and no two of them have a point in common, so that a box holds exactly one
    /// solution of the system.
    ///
    /// The real roots of the polynomial of the parametrisation are isolated
    /// ([`Polynomial::real_root_intervals`]) and each interval is halved by the signs of the
    /// polynomial until the values of the coordinates on it, taken by interval arithmetic on
    /// rationals, are within the precision; then the boxes that still meet are refined until
    /// they do not.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // A circle and a parabola: (±a, a²) with a² = (√5 − 1)/2.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let real = solve(&r, &f).finite().unwrap().real_solutions(60);
    /// assert_eq!(real.len(), 2);
    /// let y = real[0].midpoint()[1].to_f64();
    /// assert!((y - (5f64.sqrt() - 1.0) / 2.0).abs() < 1e-15);
    /// assert!(real[0].coordinates()[0].1 < real[1].coordinates()[0].0);
    /// ```
    pub fn real_solutions(&self, bits: u64) -> Vec<RealSolution> {
        let p = &self.parametrisation;
        let mut all: Vec<RealSolution> = p
            .polynomial
            .real_root_intervals()
            .into_iter()
            .map(|(lo, hi, _)| RealSolution::new(p, lo, hi))
            .collect();
        let mut precision = bits;
        let mut pending: Vec<usize> = (0..all.len()).collect();
        while !pending.is_empty() {
            for &i in &pending {
                all[i].refine(precision);
            }
            pending = (0..all.len())
                .filter(|&i| (0..all.len()).any(|j| j != i && !all[i].apart(&all[j])))
                .collect();
            precision = precision
                .checked_mul(2)
                .and_then(|x| x.checked_add(8))
                .expect("a precision that fits");
        }
        all
    }

    /// The solutions in the complex numbers, each once, in boxes of rectangles with no side
    /// longer than `2^-bits`: the real solutions first, by ascending values of the separating
    /// form, then the others by the real parts of those values, a value of a positive
    /// imaginary part before its conjugate. The boxes are certain: each holds its solution,
    /// and no two of them have a point in common. The imaginary parts of a real solution are
    /// exactly 0.
    ///
    /// The roots of the polynomial of the parametrisation are found in certified discs
    /// ([`Polynomial::complex_roots`]); each disc is put in a rectangle with rational sides,
    /// and the coordinates are taken on it by exact rectangle arithmetic. The precision of
    /// the roots is doubled until the boxes are narrow enough and apart.
    ///
    /// # Panics
    ///
    /// Panics if the precision that the roots need passes `BigFloat::MAX_PREC`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let f = [r.parse("x^2 + y^2 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
    /// assert_eq!(all.iter().filter(|s| s.is_real()).count(), 2);
    /// // The other two: y = (−1 − √5)/2, x = ±i·√(−y).
    /// let z = all[2].to_f64();
    /// assert!((z[1].re + (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-14 && z[1].im == 0.0);
    /// assert!(z[0].re.abs() < 1e-14 && (z[0].im.abs() - z[1].re.abs().sqrt()).abs() < 1e-14);
    /// ```
    #[cfg(feature = "float")]
    pub fn complex_solutions(&self, bits: u64) -> Vec<ComplexSolution> {
        complex::solutions(&self.parametrisation, bits)
    }
}

/// The solutions of the system of the equations `generators = 0` over the rationals, the
/// polynomials being of `ring`: none, finitely many with all that [`ZeroDimensional`] tells of
/// them, or a set of a positive dimension, which is reported with its dimension and never as
/// points.
///
/// A graded reverse lexicographic Gröbner basis of the ideal decides which, and
/// [`GroebnerBasis::solve`] does the rest.
///
/// # Panics
///
/// Panics if a generator is of another ring.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::rational::Rational;
///
/// let r = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
/// let f: Vec<_> = ["x + y + z - 6", "x*y + y*z + z*x - 11", "x*y*z - 6"]
///     .iter()
///     .map(|s| r.parse(s).unwrap())
///     .collect();
/// // The six orders of (1, 2, 3).
/// let found = solve(&r, &f).finite().unwrap();
/// assert_eq!(found.degree(), 6);
/// let points = found.rational_solutions();
/// assert_eq!(points.len(), 6);
/// assert!(points.iter().all(|p| f.iter().all(|g| g.eval(p).is_zero())));
/// ```
pub fn solve(
    ring: &Ring<Rational>,
    generators: &[MPolynomial<Rational>],
) -> Solutions<ZeroDimensional> {
    let graded = ring.with_order(Order::GradedRevLex);
    let moved: Vec<MPolynomial<Rational>> = generators
        .iter()
        .map(|g| {
            ring.same(g.ring());
            g.in_ring(&graded)
        })
        .collect();
    solve_with(&groebner_basis(&graded, &moved), &moved)
}

/// The solutions of the ideal of `basis`, which is that of `generators`.
fn solve_with(
    basis: &GroebnerBasis<Rational>,
    generators: &[MPolynomial<Rational>],
) -> Solutions<ZeroDimensional> {
    match basis.dimension() {
        None => Solutions::Empty,
        Some(0) => {
            let raw = param::parametrise(basis, generators);
            let degree = basis
                .standard_monomials()
                .expect("a zero-dimensional ideal")
                .len();
            Solutions::Finite(ZeroDimensional {
                degree,
                parametrisation: Arc::new(Parametrisation {
                    form: raw.form,
                    denominator: raw.f.derivative(),
                    polynomial: raw.f,
                    numerators: raw.numerators,
                    factors: raw.factors,
                }),
            })
        }
        Some(d) => Solutions::PositiveDimension(d),
    }
}

impl GroebnerBasis<Rational> {
    /// The solutions of the system whose ideal this is the basis of: see [`solve`], which
    /// computes a basis first.
    ///
    /// For finitely many solutions the parametrisation is found by linear algebra in the
    /// quotient of the ring by the ideal, modulo primes of one word, and proved over the
    /// rationals before it is returned: the polynomials of the basis are 0 at the
    /// parametrised point modulo the polynomial of the parametrisation, whose degree is the
    /// dimension of the quotient.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 - y").unwrap(), r.parse("y^2 - 2").unwrap()]);
    /// let found = g.solve().finite().unwrap();
    /// assert_eq!((found.degree(), found.count_real()), (4, 2));
    /// ```
    pub fn solve(&self) -> Solutions<ZeroDimensional> {
        solve_with(self, self.polynomials())
    }
}

/// The solutions in a prime field of one word of a system with finitely many solutions in the
/// algebraic closure of the field. It is made by [`solve_prime_field`].
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve_prime_field};
///
/// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 13).unwrap();
/// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
/// let found = solve_prime_field(&r, &f).finite().unwrap();
/// assert_eq!(found.degree(), 4);
/// assert_eq!(found.points(), [[1, 2], [2, 1], [11, 12], [12, 11]]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldPoints {
    degree: usize,
    points: Vec<Vec<u64>>,
}

impl FieldPoints {
    /// The number of the solutions in the algebraic closure of the field, counted with their
    /// multiplicities: the degree of the ideal.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve_prime_field};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 13).unwrap();
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve_prime_field(&r, &f).finite().unwrap();
    /// // Four solutions; all of them are in the field.
    /// assert_eq!(found.degree(), 4);
    /// ```
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The solutions whose coordinates are all in the field, each once, sorted; a coordinate
    /// is a residue below the prime.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve_prime_field};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 13).unwrap();
    /// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
    /// let found = solve_prime_field(&r, &f).finite().unwrap();
    /// assert_eq!(found.points(), [[1, 2], [2, 1], [11, 12], [12, 11]]);
    /// ```
    pub fn points(&self) -> &[Vec<u64>] {
        &self.points
    }
}

/// The solutions of the system of the equations `generators = 0` over the field of a prime of
/// one word: none in any extension, a set of a positive dimension, or finitely many in the
/// algebraic closure, of which those with coordinates in the field itself are listed.
///
/// The solutions in the field are found on the lexicographic basis, which
/// [`GroebnerBasis::to_lex`] makes of a graded reverse lexicographic one: the roots in the
/// field of its polynomial in the last variable, and for each of them, variable by variable,
/// the roots of the greatest common divisor of the polynomials that the basis has for the
/// next variable. Solutions with a coordinate in an extension of the field are counted in the
/// degree and not listed; multiplicities are not told.
///
/// # Panics
///
/// Panics if a generator is of another ring.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, Solutions, solve_prime_field};
///
/// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
/// let p = |s: &str| r.parse(s).unwrap();
/// // y² = 3 has no root modulo 7: two solutions, neither in the field.
/// let found = solve_prime_field(&r, &[p("x - y"), p("y^2 - 3")]).finite().unwrap();
/// assert_eq!((found.degree(), found.points().len()), (2, 0));
/// assert!(matches!(solve_prime_field(&r, &[p("x*y")]), Solutions::PositiveDimension(1)));
/// ```
pub fn solve_prime_field(
    ring: &Ring<u64>,
    generators: &[MPolynomial<u64>],
) -> Solutions<FieldPoints> {
    let graded = ring.with_order(Order::GradedRevLex);
    let moved: Vec<MPolynomial<u64>> = generators
        .iter()
        .map(|g| {
            ring.same(g.ring());
            g.in_ring(&graded)
        })
        .collect();
    groebner_basis(&graded, &moved).solve()
}

impl GroebnerBasis<u64> {
    /// The solutions in the field of the system whose ideal this is the basis of: see
    /// [`solve_prime_field`].
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 5).unwrap();
    /// let g = groebner_basis(&r, &[r.parse("x^2 - y").unwrap(), r.parse("y^2 - 1").unwrap()]);
    /// // y = 1: x = ±1; y = −1: x² = 4.
    /// let found = g.solve().finite().unwrap();
    /// assert_eq!(found.points(), [[1, 1], [2, 4], [3, 4], [4, 1]]);
    /// ```
    pub fn solve(&self) -> Solutions<FieldPoints> {
        match self.dimension() {
            None => Solutions::Empty,
            Some(0) => {
                let lex = self.to_lex().expect("a zero-dimensional ideal");
                let degree = self
                    .standard_monomials()
                    .expect("a zero-dimensional ideal")
                    .len();
                Solutions::Finite(FieldPoints {
                    degree,
                    points: field::points(&lex),
                })
            }
            Some(d) => Solutions::PositiveDimension(d),
        }
    }
}

impl<T: Field> GroebnerBasis<T> {
    /// The minimal polynomial of the class of `h` in the quotient of the ring by the ideal:
    /// the monic polynomial `m` in one variable of the least degree with `m(h)` in the ideal.
    /// Its roots are the values of `h` at the zeros of the ideal. `None` if the ideal has
    /// infinitely many zeros; the polynomial 1 for the whole ring.
    ///
    /// The vectors of the powers `1, h, h², …` on the standard monomials are made with the
    /// matrices of the products by the variables until one depends on those before it. Over
    /// the rationals this is done modulo primes of one word and lifted, and the result is
    /// proved: the normal form of `m(h)` is 0.
    ///
    /// # Panics
    ///
    /// Panics if `h` is of another ring.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 - 2").unwrap(), r.parse("y^2 - 3").unwrap()]);
    /// // √2 + √3.
    /// let m = g.minimal_polynomial(&r.parse("x + y").unwrap()).unwrap();
    /// assert_eq!(m.to_string(), "x^4 - 10*x^2 + 1");
    /// ```
    pub fn minimal_polynomial(&self, h: &MPolynomial<T>) -> Option<T::Univariate> {
        let ring = self.ring();
        ring.same(h.ring());
        let ctx = ring.ctx();
        if self.is_whole_ring() {
            return Some(T::to_univariate(ctx, vec![T::one(ctx)]));
        }
        Some(T::to_univariate(ctx, T::minimal(self, h)?))
    }

    /// The eliminant of the variable `v`: the monic polynomial in `v` alone that generates the
    /// part of the ideal free of the other variables, 0 if the ideal has no such polynomial
    /// but 0. Its roots are the values of the variable at the zeros of the ideal.
    ///
    /// For a zero-dimensional ideal it is the
    /// [`minimal_polynomial`](GroebnerBasis::minimal_polynomial) of the variable, found by
    /// linear algebra; otherwise it is taken from a basis for an order that eliminates the
    /// other variables ([`eliminate`](GroebnerBasis::eliminate)).
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()]);
    /// assert_eq!(g.eliminant(0).to_string(), "x^4 - 5*x^2 + 4");
    /// // A curve and a plane curve times a line: nothing in x alone, and x − 1.
    /// let g = groebner_basis(&r, &[r.parse("x*y - 1").unwrap()]);
    /// assert!(g.eliminant(0).is_zero());
    /// let g = groebner_basis(&r, &[r.parse("(x - 1)*y").unwrap(), r.parse("(x - 1)*x").unwrap()]);
    /// assert_eq!(g.eliminant(0).to_string(), "x^2 - x");
    /// ```
    pub fn eliminant(&self, v: usize) -> T::Univariate {
        let ring = self.ring();
        let n = ring.variables();
        assert!(v < n, "no such variable");
        if let Some(m) = self.minimal_polynomial(&ring.var(v)) {
            return m;
        }
        let others: Vec<usize> = (0..n).filter(|&u| u != v).collect();
        let part = self.eliminate(&others);
        match part.polynomials().first() {
            Some(g) => g
                .to_univariate(n - 1)
                .expect("a polynomial in one variable"),
            None => T::to_univariate(ring.ctx(), Vec::new()),
        }
    }

    /// The parts of a basis in shape position: `(f, [h₁, …, hₙ₋₁])` if the basis is `f(xₙ)`
    /// and `xᵢ − hᵢ(xₙ)` for every other variable, with polynomials `f` and `hᵢ` in one
    /// variable; `None` otherwise. The zeros of such an ideal are the roots `θ` of `f`, with
    /// the coordinates `(h₁(θ), …, hₙ₋₁(θ), θ)`.
    ///
    /// The lexicographic basis ([`to_lex`](GroebnerBasis::to_lex)) of a zero-dimensional
    /// radical ideal has this shape when the last variable takes different values at its
    /// zeros (the shape lemma).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()]);
    /// assert!(!g.is_shape_position());
    /// let lex = g.to_lex().unwrap();
    /// let (f, h) = lex.shape_position().unwrap();
    /// assert_eq!(f.to_string(), "x^4 - 5*x^2 + 4");
    /// assert_eq!(h[0].to_string(), "-1/2*x^3 + 5/2*x");
    /// ```
    pub fn shape_position(&self) -> Option<(T::Univariate, Vec<T::Univariate>)> {
        let ring = self.ring();
        let ctx = ring.ctx();
        let n = ring.variables();
        if n == 0 || self.len() != n {
            return None;
        }
        let last = n - 1;
        let mut f = None;
        let mut h: Vec<Option<T::Univariate>> = (0..last).map(|_| None).collect();
        for g in self.polynomials() {
            if let Some(u) = g.to_univariate(last) {
                f = Some(u);
                continue;
            }
            // xᵢ − h(xₙ): one term is the variable, the others are powers of the last.
            let mut variable = None;
            let mut rest = Vec::new();
            for (c, e) in g.terms() {
                if e[..last].iter().all(|&x| x == 0) {
                    rest.push((T::neg(ctx, c), e));
                } else if variable.is_none()
                    && c.is_one()
                    && e[last] == 0
                    && e[..last].iter().sum::<u64>() == 1
                {
                    variable = e[..last].iter().position(|&x| x == 1);
                } else {
                    return None;
                }
            }
            let v = variable?;
            if h[v].is_some() {
                return None;
            }
            h[v] = Some(ring.from_terms(&rest).to_univariate(last)?);
        }
        Some((f?, h.into_iter().collect::<Option<Vec<_>>>()?))
    }

    /// Whether the basis is in shape position: see
    /// [`shape_position`](GroebnerBasis::shape_position).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let p = |s: &str| r.parse(s).unwrap();
    /// assert!(groebner_basis(&r, &[p("x - y^2"), p("y^3 - 2")]).is_shape_position());
    /// // Two points with the same y.
    /// assert!(!groebner_basis(&r, &[p("x^2 - 1"), p("y")]).is_shape_position());
    /// ```
    pub fn is_shape_position(&self) -> bool {
        self.shape_position().is_some()
    }
}
