//! The complex zeros of a parametrised system, each in a box of rectangles.

use super::Parametrisation;
use super::interval::{Interval, Rectangle, two_to_minus};
use crate::math::complex::Complex;
use crate::math::float::BigFloat;
use crate::math::rational::Rational;

/// A rectangle of the complex plane with rational sides, which holds a coordinate of a
/// [`ComplexSolution`].
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::rational::Rational;
///
/// let r = Ring::<Rational>::new(&["x"], Order::Lex);
/// let found = solve(&r, &[r.parse("x^2 + 1").unwrap()]).finite().unwrap();
/// let all = found.complex_solutions(40);
/// // i first, then −i.
/// let x = &all[0].coordinates()[0];
/// let (lo, hi) = x.im();
/// assert!(*lo <= Rational::from(1) && Rational::from(1) <= *hi);
/// assert!(x.re().0.is_zero() || x.re().0.is_negative());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexBox {
    re: (Rational, Rational),
    im: (Rational, Rational),
}

impl ComplexBox {
    /// The closed interval `(lo, hi)` of the real part.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x"], Order::Lex);
    /// let found = solve(&r, &[r.parse("x^2 + 1").unwrap()]).finite().unwrap();
    /// // i first, then −i.
    /// let all = found.complex_solutions(40);
    /// let x = &all[0].coordinates()[0];
    /// let (lo, hi) = x.re();
    /// assert!(*lo <= Rational::from(0) && Rational::from(0) <= *hi);
    /// ```
    pub fn re(&self) -> (&Rational, &Rational) {
        (&self.re.0, &self.re.1)
    }

    /// The closed interval `(lo, hi)` of the imaginary part; `(0, 0)` for a coordinate of a
    /// solution that is real.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x"], Order::Lex);
    /// let found = solve(&r, &[r.parse("x^2 + 1").unwrap()]).finite().unwrap();
    /// // i first, then −i.
    /// let all = found.complex_solutions(40);
    /// let x = &all[0].coordinates()[0];
    /// let (lo, hi) = x.im();
    /// assert!(*lo <= Rational::from(1) && Rational::from(1) <= *hi);
    /// ```
    pub fn im(&self) -> (&Rational, &Rational) {
        (&self.im.0, &self.im.1)
    }

    /// The middle of the rectangle, its real and imaginary parts.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x"], Order::Lex);
    /// let found = solve(&r, &[r.parse("x^2 + 1").unwrap()]).finite().unwrap();
    /// // i first, then −i.
    /// let all = found.complex_solutions(40);
    /// let x = &all[0].coordinates()[0];
    /// let (re, im) = x.midpoint();
    /// assert!(re.to_f64().abs() < 1e-10 && (im.to_f64() - 1.0).abs() < 1e-10);
    /// ```
    pub fn midpoint(&self) -> (Rational, Rational) {
        let two = Rational::from(2);
        (
            (&self.re.0 + &self.re.1) / &two,
            (&self.im.0 + &self.im.1) / &two,
        )
    }
}

/// A complex solution of a system of polynomial equations with finitely many solutions: for
/// each variable a [`ComplexBox`] that holds the coordinate; the boxes of all the coordinates
/// together hold this solution and no other. It is made by
/// [`ZeroDimensional::complex_solutions`](super::ZeroDimensional::complex_solutions).
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring, solve};
/// use a::math::rational::Rational;
///
/// // x³ = 1, y = x²: one real solution and a conjugate pair.
/// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
/// let f = [r.parse("x^3 - 1").unwrap(), r.parse("y - x^2").unwrap()];
/// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
/// assert_eq!(all.len(), 3);
/// assert!(all[0].is_real() && !all[1].is_real());
/// // The form is y: the solution whose y has a positive imaginary part comes first.
/// let z = all[1].to_f64();
/// assert!((z[1].re + 0.5).abs() < 1e-14 && (z[1].im - 0.75f64.sqrt()).abs() < 1e-14);
/// assert!((z[0].im + 0.75f64.sqrt()).abs() < 1e-14);
/// ```
#[derive(Clone, Debug)]
pub struct ComplexSolution {
    coordinates: Vec<ComplexBox>,
    multiplicity: u32,
    real: bool,
}

impl ComplexSolution {
    /// The rectangles of the coordinates, one for each variable of the ring.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // x³ = 1, y = x²: one real solution and a conjugate pair.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^3 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
    /// assert_eq!(all[0].coordinates().len(), 2);
    /// let (lo, hi) = all[0].coordinates()[0].re();
    /// assert!(*lo <= Rational::from(1) && Rational::from(1) <= *hi);
    /// ```
    pub fn coordinates(&self) -> &[ComplexBox] {
        &self.coordinates
    }

    /// The multiplicity of the solution, 1 for a simple one.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // x³ = 1, y = x²: one real solution and a conjugate pair.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^3 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
    /// assert!(all.iter().all(|z| z.multiplicity() == 1));
    /// ```
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// Whether the solution is real: all its imaginary parts are exactly 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // x³ = 1, y = x²: one real solution and a conjugate pair.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^3 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
    /// assert!(all[0].is_real() && !all[1].is_real() && !all[2].is_real());
    /// ```
    pub fn is_real(&self) -> bool {
        self.real
    }

    /// The middles of the rectangles in double precision.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, solve};
    /// use a::math::rational::Rational;
    ///
    /// // x³ = 1, y = x²: one real solution and a conjugate pair.
    /// let r = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    /// let f = [r.parse("x^3 - 1").unwrap(), r.parse("y - x^2").unwrap()];
    /// let all = solve(&r, &f).finite().unwrap().complex_solutions(50);
    /// let z = all[0].to_f64();
    /// assert!((z[0].re - 1.0).abs() < 1e-14 && z[0].im == 0.0);
    /// ```
    pub fn to_f64(&self) -> Vec<Complex<f64>> {
        self.coordinates
            .iter()
            .map(|c| {
                let (re, im) = c.midpoint();
                Complex::new(re.to_f64(), im.to_f64())
            })
            .collect()
    }
}

fn rational(x: &BigFloat) -> Rational {
    Rational::try_from(x).expect("a finite number")
}

/// The solutions with rectangles of sides at most `2^-bits`, pairwise without a common point,
/// or `None` if the roots have to be known better than to `work` bits for that.
fn attempt(p: &Parametrisation, bits: u64, work: u64) -> Option<Vec<ComplexSolution>> {
    let target = two_to_minus(bits.checked_add(1).expect("a precision that fits"));
    let grid = bits + 3;
    let mut boxes: Vec<Vec<Rectangle>> = Vec::new();
    let mut out = Vec::new();
    for root in p.polynomial.complex_roots(work) {
        let radius = rational(root.radius());
        let real = root.value().im().is_zero();
        let side = |x: &BigFloat| {
            let x = rational(x);
            Interval::new(&x - &radius, &x + &radius)
        };
        let at = Rectangle {
            re: side(root.value().re()),
            im: if real {
                Interval::point(&Rational::default())
            } else {
                side(root.value().im())
            },
        };
        let denominator = at.horner(&p.denominator);
        let mut coordinates = Vec::with_capacity(p.numerators.len());
        for g in &p.numerators {
            let mut value = at.horner(g).div(&denominator)?;
            if value.re.width() > target || value.im.width() > target {
                return None;
            }
            value.re = value.re.outward(grid);
            value.im = if real {
                Interval::point(&Rational::default())
            } else {
                value.im.outward(grid)
            };
            coordinates.push(value);
        }
        // The factor of the multiplicity is the only one that can be 0 on the rectangle.
        let mut possible = p.factors.iter().filter(|(q, _)| at.horner(q).has_zero());
        let multiplicity = match (p.factors.len(), possible.next(), possible.next()) {
            (1, _, _) => p.factors[0].1,
            (_, Some((_, e)), None) => *e,
            _ => return None,
        };
        if boxes
            .iter()
            .any(|other| other.iter().zip(&coordinates).all(|(a, b)| !a.apart(b)))
        {
            return None;
        }
        out.push(ComplexSolution {
            coordinates: coordinates
                .iter()
                .map(|c| ComplexBox {
                    re: (c.re.lo.clone(), c.re.hi.clone()),
                    im: (c.im.lo.clone(), c.im.hi.clone()),
                })
                .collect(),
            multiplicity,
            real,
        });
        boxes.push(coordinates);
    }
    Some(out)
}

/// The solutions with rectangles of sides at most `2^-bits`: the roots of the polynomial are
/// found in certified discs, each disc is put in a rectangle of rationals, and the coordinates
/// are taken on it by rectangle arithmetic; the precision of the roots is doubled until the
/// rectangles are narrow enough and those of different solutions apart.
pub(crate) fn solutions(p: &Parametrisation, bits: u64) -> Vec<ComplexSolution> {
    let mut work = bits.checked_add(64).expect("a precision that fits");
    loop {
        if let Some(found) = attempt(p, bits, work) {
            return found;
        }
        work = work.checked_mul(2).expect("a precision that fits");
    }
}
