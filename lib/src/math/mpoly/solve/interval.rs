//! Intervals of rationals, and rectangles of them in the complex plane: every operation gives
//! an interval that holds the results for all the values in its operands, exactly, as the ends
//! are rationals.

use crate::math::numbers::Number;
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;

/// The closed interval of the ends `lo ≤ hi`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Interval {
    pub(crate) lo: Rational,
    pub(crate) hi: Rational,
}

fn least(a: Rational, b: Rational) -> Rational {
    if b < a { b } else { a }
}

fn greatest(a: Rational, b: Rational) -> Rational {
    if b > a { b } else { a }
}

impl Interval {
    pub(crate) fn new(lo: Rational, hi: Rational) -> Interval {
        debug_assert!(lo <= hi);
        Interval { lo, hi }
    }

    pub(crate) fn point(x: &Rational) -> Interval {
        Interval::new(x.clone(), x.clone())
    }

    pub(crate) fn width(&self) -> Rational {
        &self.hi - &self.lo
    }

    pub(crate) fn has_zero(&self) -> bool {
        !self.lo.is_positive() && !self.hi.is_negative()
    }

    pub(crate) fn add(&self, other: &Interval) -> Interval {
        Interval::new(&self.lo + &other.lo, &self.hi + &other.hi)
    }

    pub(crate) fn sub(&self, other: &Interval) -> Interval {
        Interval::new(&self.lo - &other.hi, &self.hi - &other.lo)
    }

    pub(crate) fn add_point(&self, x: &Rational) -> Interval {
        Interval::new(&self.lo + x, &self.hi + x)
    }

    pub(crate) fn mul(&self, other: &Interval) -> Interval {
        let (a, b) = (&self.lo * &other.lo, &self.lo * &other.hi);
        let (c, d) = (&self.hi * &other.lo, &self.hi * &other.hi);
        let lo = least(least(a.clone(), b.clone()), least(c.clone(), d.clone()));
        let hi = greatest(greatest(a, b), greatest(c, d));
        Interval::new(lo, hi)
    }

    /// The squares of the values.
    pub(crate) fn square(&self) -> Interval {
        let (a, b) = (&self.lo * &self.lo, &self.hi * &self.hi);
        if self.has_zero() {
            Interval::new(Rational::default(), greatest(a, b))
        } else {
            Interval::new(least(a.clone(), b.clone()), greatest(a, b))
        }
    }

    /// The quotients, `None` if the divisor holds 0.
    pub(crate) fn div(&self, other: &Interval) -> Option<Interval> {
        if other.has_zero() {
            return None;
        }
        Some(self.mul(&Interval::new(other.hi.recip(), other.lo.recip())))
    }

    /// Whether the two have no value in common.
    pub(crate) fn apart(&self, other: &Interval) -> bool {
        self.hi < other.lo || other.hi < self.lo
    }

    /// The values that are in both, which the caller knows to exist.
    pub(crate) fn meet(&self, other: &Interval) -> Interval {
        Interval::new(
            greatest(self.lo.clone(), other.lo.clone()),
            least(self.hi.clone(), other.hi.clone()),
        )
    }

    /// An interval that holds this one, with ends that are multiples of `2^-bits` and at most
    /// that far from this one's.
    pub(crate) fn outward(&self, bits: u64) -> Interval {
        let shift = usize::try_from(bits).expect("a precision that fits");
        let scale = Number::from(1u8) << shift;
        let scaled = Rational::from_integer(scale.clone());
        let lo = Rational::new((&self.lo * &scaled).floor(), scale.clone());
        let hi = Rational::new((&self.hi * &scaled).ceil(), scale);
        Interval::new(lo, hi)
    }

    /// The values of `p` on the interval, by Horner's rule.
    pub(crate) fn horner(&self, p: &Polynomial<Rational>) -> Interval {
        let mut coeffs = p.coeffs().iter().rev();
        let Some(first) = coeffs.next() else {
            return Interval::point(&Rational::default());
        };
        let mut acc = Interval::point(first);
        for c in coeffs {
            acc = acc.mul(self).add_point(c);
        }
        acc
    }
}

/// `2^-bits`.
pub(crate) fn two_to_minus(bits: u64) -> Rational {
    let shift = usize::try_from(bits).expect("a precision that fits");
    Rational::new(Number::from(1u8), Number::from(1u8) << shift)
}

/// A rectangle of the complex plane: the numbers with the real part in `re` and the imaginary
/// part in `im`.
#[cfg(feature = "float")]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rectangle {
    pub(crate) re: Interval,
    pub(crate) im: Interval,
}

#[cfg(feature = "float")]
impl Rectangle {
    pub(crate) fn point(x: &Rational) -> Rectangle {
        Rectangle {
            re: Interval::point(x),
            im: Interval::point(&Rational::default()),
        }
    }

    pub(crate) fn mul(&self, other: &Rectangle) -> Rectangle {
        Rectangle {
            re: self.re.mul(&other.re).sub(&self.im.mul(&other.im)),
            im: self.re.mul(&other.im).add(&self.im.mul(&other.re)),
        }
    }

    /// The quotients, `None` if the divisor may be 0.
    pub(crate) fn div(&self, other: &Rectangle) -> Option<Rectangle> {
        let norm = other.re.square().add(&other.im.square());
        let conjugate = Rectangle {
            re: other.re.clone(),
            im: Interval::new(-&other.im.hi, -&other.im.lo),
        };
        let numerator = self.mul(&conjugate);
        Some(Rectangle {
            re: numerator.re.div(&norm)?,
            im: numerator.im.div(&norm)?,
        })
    }

    pub(crate) fn has_zero(&self) -> bool {
        self.re.has_zero() && self.im.has_zero()
    }

    pub(crate) fn apart(&self, other: &Rectangle) -> bool {
        self.re.apart(&other.re) || self.im.apart(&other.im)
    }

    /// The values of `p` on the rectangle, by Horner's rule.
    pub(crate) fn horner(&self, p: &Polynomial<Rational>) -> Rectangle {
        let mut coeffs = p.coeffs().iter().rev();
        let Some(first) = coeffs.next() else {
            return Rectangle::point(&Rational::default());
        };
        let mut acc = Rectangle::point(first);
        for c in coeffs {
            acc = acc.mul(self);
            acc.re = acc.re.add_point(c);
        }
        acc
    }
}
