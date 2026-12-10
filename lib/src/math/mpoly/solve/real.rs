//! The real zeros of a parametrised system, each in a box of rational intervals.

use super::Parametrisation;
use super::interval::{Interval, two_to_minus};
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;
use std::sync::Arc;

/// A real solution of a system of polynomial equations with finitely many solutions: a box, a
/// closed interval of rationals for each variable, that holds this solution and no other
/// solution of the system, real or not. It is made by
/// [`ZeroDimensional::real_solutions`](super::ZeroDimensional::real_solutions), and
/// [`refine`](RealSolution::refine) shrinks it.
///
/// The solution is the image of one real root of the polynomial of the
/// [`Parametrisation`], which is held in an interval with no other root; the box is the values
/// of the coordinates on that interval, by interval arithmetic on rationals, so that it is
/// certain.
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::rational::Rational;
///
/// // A circle and a hyperbola: four real points, (±1, ±2) and (±2, ±1).
/// let r = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
/// let f = [r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()];
/// let found = solve(&r, &f).finite().unwrap();
/// let real = found.real_solutions(20);
/// assert_eq!(real.len(), 4);
/// // The roots of the parametrisation are rational here, so the points are exact.
/// let points: Vec<Vec<Rational>> = real.iter().map(|s| s.exact().unwrap()).collect();
/// assert_eq!(points[0], [Rational::from(-1), Rational::from(-2)]);
/// ```
#[derive(Clone, Debug)]
pub struct RealSolution {
    parametrisation: Arc<Parametrisation>,
    /// The interval of the root: `lo = hi` is the root itself, otherwise the polynomial has
    /// opposite signs at the ends and its only root between them.
    root: Interval,
    /// Whether the polynomial is negative at `lo`.
    negative_below: bool,
    coordinates: Vec<Interval>,
    multiplicity: u32,
}

impl RealSolution {
    /// The solution of the root of the parametrisation's polynomial in `(lo, hi)`, or the root
    /// `lo = hi`, with a box however wide.
    pub(crate) fn new(
        parametrisation: &Arc<Parametrisation>,
        lo: Rational,
        hi: Rational,
    ) -> RealSolution {
        let f = &parametrisation.polynomial;
        let exact = lo == hi;
        let multiplicity = parametrisation
            .factors
            .iter()
            .find(|(q, _)| {
                parametrisation.factors.len() == 1
                    || if exact {
                        q.eval(&lo).is_zero()
                    } else {
                        q.eval(&lo).is_negative() != q.eval(&hi).is_negative()
                    }
            })
            .map_or(1, |(_, e)| *e);
        let mut solution = RealSolution {
            parametrisation: Arc::clone(parametrisation),
            negative_below: !exact && f.eval(&lo).is_negative(),
            root: Interval::new(lo, hi),
            coordinates: Vec::new(),
            multiplicity,
        };
        loop {
            if let Some(found) = solution.evaluate() {
                solution.coordinates = found;
                return solution;
            }
            solution.bisect();
        }
    }

    fn is_exact(&self) -> bool {
        self.root.lo == self.root.hi
    }

    /// Halves the interval of the root.
    fn bisect(&mut self) {
        if self.is_exact() {
            return;
        }
        let middle = (&self.root.lo + &self.root.hi) / Rational::from(2);
        let value = self.parametrisation.polynomial.eval(&middle);
        if value.is_zero() {
            self.root = Interval::point(&middle);
        } else if value.is_negative() == self.negative_below {
            self.root.lo = middle;
        } else {
            self.root.hi = middle;
        }
    }

    /// The values of the coordinates on the interval of the root, `None` while the
    /// denominator may be 0 on it.
    fn evaluate(&self) -> Option<Vec<Interval>> {
        let p = &self.parametrisation;
        if self.is_exact() {
            let at = &self.root.lo;
            let denominator = p.denominator.eval(at);
            return Some(
                p.numerators
                    .iter()
                    .map(|g| Interval::point(&(g.eval(at) / &denominator)))
                    .collect(),
            );
        }
        let denominator = self.root.horner(&p.denominator);
        p.numerators
            .iter()
            .map(|g: &Polynomial<Rational>| self.root.horner(g).div(&denominator))
            .collect()
    }

    /// Shrinks the box until no interval of it is longer than `2^-bits`. A box is never made
    /// larger: the new one is inside the old.
    ///
    /// The interval of the root is halved by the signs of the polynomial, and the coordinates
    /// are taken on it again; their ends are rounded outwards to multiples of `2^-(bits + 3)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // x² = 2, y = x³.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^2 - 2").unwrap(), r.parse("y - x^3").unwrap()];
    /// let mut s = solve(&r, &f).finite().unwrap().real_solutions(10).pop().unwrap();
    /// s.refine(200);
    /// let (lo, hi) = &s.coordinates()[1];
    /// assert!(lo * lo < Rational::from(8) && Rational::from(8) < hi * hi);
    /// assert!(s.width() <= Rational::from(2).pow(-200));
    /// ```
    pub fn refine(&mut self, bits: u64) {
        let target = two_to_minus(bits.checked_add(1).expect("a precision that fits"));
        let grid = bits + 3;
        loop {
            let found = self.evaluate();
            let widest = found
                .as_ref()
                .and_then(|f| f.iter().map(Interval::width).max());
            let steps = match (&found, widest) {
                (Some(_), None) => 0,
                (Some(_), Some(w)) if w <= target => 0,
                // Twice as narrow a root is about twice as narrow a box.
                (Some(_), Some(w)) => {
                    let ratio = &w / &target;
                    (ratio.numer().bits() + 1)
                        .saturating_sub(ratio.denom().bits())
                        .max(1)
                }
                (None, _) => 4,
            };
            if steps == 0 || self.is_exact() {
                let found = found.expect("a root has a box");
                self.coordinates = found
                    .iter()
                    .zip(&self.coordinates)
                    .map(|(new, old)| {
                        if new.lo == new.hi {
                            new.clone()
                        } else {
                            new.outward(grid).meet(old)
                        }
                    })
                    .collect();
                return;
            }
            for _ in 0..steps {
                self.bisect();
            }
        }
    }

    /// The box: for each variable of the ring the closed interval `(lo, hi)` that holds the
    /// coordinate; `lo = hi` where it is known exactly.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^2 + y^2 - 4").unwrap(), r.parse("x - y").unwrap()];
    /// let real = solve(&r, &f).finite().unwrap().real_solutions(30);
    /// // (−√2, −√2) and (√2, √2).
    /// let (lo, hi) = &real[1].coordinates()[0];
    /// assert!(lo * lo < Rational::from(2) && Rational::from(2) < hi * hi);
    /// assert!(hi - lo <= Rational::from(2).pow(-30));
    /// ```
    pub fn coordinates(&self) -> Vec<(Rational, Rational)> {
        self.coordinates
            .iter()
            .map(|i| (i.lo.clone(), i.hi.clone()))
            .collect()
    }

    /// The interval `(lo, hi)` of the root of the parametrisation's polynomial that the
    /// solution belongs to, the value of the separating form at the solution: the root is the
    /// only one in the closed interval, and `lo = hi` is the root itself.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x - 3*y").unwrap(), r.parse("y^2 - 2").unwrap()];
    /// let real = solve(&r, &f).finite().unwrap().real_solutions(30);
    /// // The form is y.
    /// let (lo, hi) = real[1].parameter();
    /// assert!(&lo * &lo < Rational::from(2) && Rational::from(2) < &hi * &hi);
    /// ```
    pub fn parameter(&self) -> (Rational, Rational) {
        (self.root.lo.clone(), self.root.hi.clone())
    }

    /// The multiplicity of the solution: the dimension of the local ring of the ideal at it,
    /// 1 for a simple solution.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // A parabola and a tangent line.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("y - x^2").unwrap(), r.parse("y - 2*x + 1").unwrap()];
    /// let real = solve(&r, &f).finite().unwrap().real_solutions(10);
    /// assert_eq!((real.len(), real[0].multiplicity()), (1, 2));
    /// ```
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// The solution itself where it is known exactly, which it is when the isolation of the
    /// roots of the parametrisation's polynomial, or a bisection of it, lands on the root;
    /// `None` otherwise, which a rational solution may give too.
    /// [`ZeroDimensional::rational_solutions`](super::ZeroDimensional::rational_solutions)
    /// finds every rational solution.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("2*x - y").unwrap(), r.parse("y^3 - y").unwrap()];
    /// let real = solve(&r, &f).finite().unwrap().real_solutions(10);
    /// let half = Rational::new(1.into(), 2.into());
    /// assert_eq!(real[2].exact().unwrap(), [half, Rational::from(1)]);
    /// ```
    pub fn exact(&self) -> Option<Vec<Rational>> {
        self.coordinates
            .iter()
            .map(|i| (i.lo == i.hi).then(|| i.lo.clone()))
            .collect()
    }

    /// The middle of the box: an approximation of the solution, within half the
    /// [`width`](RealSolution::width) in each coordinate.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x"], Order::Lex);
    /// let real = solve(&r, &[r.parse("x^2 - 2").unwrap()]).finite().unwrap().real_solutions(50);
    /// assert!((real[1].midpoint()[0].to_f64() - 2f64.sqrt()).abs() < 1e-15);
    /// ```
    pub fn midpoint(&self) -> Vec<Rational> {
        self.coordinates
            .iter()
            .map(|i| (&i.lo + &i.hi) / Rational::from(2))
            .collect()
    }

    /// The length of the longest interval of the box.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x"], Order::Lex);
    /// let real = solve(&r, &[r.parse("x^2 - 2").unwrap()]).finite().unwrap().real_solutions(50);
    /// assert!(real[0].width() <= Rational::from(2).pow(-50));
    /// ```
    pub fn width(&self) -> Rational {
        self.coordinates
            .iter()
            .map(Interval::width)
            .max()
            .unwrap_or_default()
    }

    /// Whether the boxes of the two have no point in common.
    pub(crate) fn apart(&self, other: &RealSolution) -> bool {
        self.coordinates
            .iter()
            .zip(&other.coordinates)
            .any(|(a, b)| a.apart(b))
    }
}
