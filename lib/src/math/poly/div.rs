//! Division with a remainder over a field, pseudo-division and exact division over the integers,
//! contents and primitive parts.

use super::Polynomial;
use super::basic::trim;
use super::coeff::Field;
use crate::math::numbers::{ByteOrder, Number};
use crate::math::rational::Rational;
use core::ops::{Div, DivAssign, Rem, RemAssign};

/// The quotient and the remainder of `a` by `d` of `n ≥ 1` coefficients with `inv` the inverse of
/// its leading coefficient, by the schoolbook method: `a.len() - n + 1` coefficients of the
/// quotient (none when `a` is shorter), and the remainder in `a`, cut to `n - 1` and trimmed.
pub(super) fn schoolbook_div_rem<T: Field>(a: &mut Vec<T>, d: &[T], inv: &T) -> Vec<T> {
    let n = d.len();
    if a.len() < n {
        trim(a);
        return Vec::new();
    }
    let m = a.len();
    let mut q = vec![T::zero(); m - n + 1];
    for i in (0..=m - n).rev() {
        let t = T::mul(&a[i + n - 1], inv);
        if !t.is_zero() {
            for (r, d) in a[i..i + n - 1].iter_mut().zip(d) {
                T::mul_sub(r, &t, d);
            }
        }
        q[i] = t;
    }
    a.truncate(n - 1);
    trim(a);
    q
}

impl<T: Field> Polynomial<T> {
    /// The quotient `q` and the remainder `r` of the division by `d`: `self = q·d + r` with `r` of
    /// a degree below that of `d`. Over the rationals, from a quotient of 16 coefficients, through
    /// the integers: both brought to common denominators and the pseudo-division of their
    /// numerators by Kronecker substitution, each coefficient then brought to lowest terms once;
    /// over the floats by the schoolbook method, and by Newton's method (the reversed divisor's
    /// inverse as a power series) from 512 coefficients in the quotient and the divisor.
    ///
    /// # Panics
    ///
    /// Panics if `d` is the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    ///
    /// // x³ + 2x + 1 = (x - 1)(x² + x + 3) + 4
    /// let a = Polynomial::new(vec![1.0, 2.0, 0.0, 1.0]);
    /// let d = Polynomial::new(vec![-1.0, 1.0]);
    /// let (q, r) = a.div_rem(&d);
    /// assert_eq!(q.coeffs(), [3.0, 1.0, 1.0]);
    /// assert_eq!(r.coeffs(), [4.0]);
    /// ```
    #[track_caller]
    pub fn div_rem(&self, d: &Self) -> (Self, Self) {
        let lead = d.c.last().expect("division by the zero polynomial");
        let inv = T::inv(lead);
        if let Some(qr) = T::poly_div_rem(self, d, &inv) {
            return qr;
        }
        let mut r = self.c.clone();
        let q = schoolbook_div_rem(&mut r, &d.c, &inv);
        (Polynomial::new(q), Polynomial { c: r })
    }

    /// The polynomial divided by its leading coefficient; the zero polynomial stays.
    pub fn to_monic(&self) -> Self {
        match self.c.last() {
            None => Polynomial::zero(),
            Some(l) if l.is_one() => self.clone(),
            Some(l) => {
                let inv = T::inv(l);
                let mut c: Vec<T> = self.c.iter().map(|x| T::mul(x, &inv)).collect();
                // Exactly 1 at the top, whatever a float's rounding made of it.
                *c.last_mut().expect("not empty") = T::one();
                Polynomial { c }
            }
        }
    }
}

/// `Div` and `Rem` on a field's polynomials and references to them.
macro_rules! division {
    ($tr:ident, $f:ident, $atr:ident, $af:ident, $part:tt) => {
        impl<T: Field> $tr<&Polynomial<T>> for &Polynomial<T> {
            type Output = Polynomial<T>;
            #[track_caller]
            fn $f(self, rhs: &Polynomial<T>) -> Polynomial<T> {
                self.div_rem(rhs).$part
            }
        }
        impl<T: Field> $tr<&Polynomial<T>> for Polynomial<T> {
            type Output = Polynomial<T>;
            #[track_caller]
            fn $f(self, rhs: &Polynomial<T>) -> Polynomial<T> {
                (&self).$f(rhs)
            }
        }
        impl<T: Field> $tr<Polynomial<T>> for &Polynomial<T> {
            type Output = Polynomial<T>;
            #[track_caller]
            fn $f(self, rhs: Polynomial<T>) -> Polynomial<T> {
                self.$f(&rhs)
            }
        }
        impl<T: Field> $tr for Polynomial<T> {
            type Output = Polynomial<T>;
            #[track_caller]
            fn $f(self, rhs: Polynomial<T>) -> Polynomial<T> {
                (&self).$f(&rhs)
            }
        }
        impl<T: Field> $atr<&Polynomial<T>> for Polynomial<T> {
            #[track_caller]
            fn $af(&mut self, rhs: &Polynomial<T>) {
                *self = (&*self).$f(rhs);
            }
        }
        impl<T: Field> $atr for Polynomial<T> {
            #[track_caller]
            fn $af(&mut self, rhs: Polynomial<T>) {
                *self = (&*self).$f(&rhs);
            }
        }
    };
}

division!(Div, div, DivAssign, div_assign, 0);
division!(Rem, rem, RemAssign, rem_assign, 1);

impl Polynomial<Number> {
    /// The pseudo-quotient `q` and pseudo-remainder `r` of the division by `d`, of the leading
    /// coefficient `l` and the degree `n`, for `self` of the degree `m`: `lᵏ·self = q·d + r` with
    /// `k = max(m - n + 1, 0)` and `r` of a degree below `n`, all with integer coefficients.
    ///
    /// By the schoolbook method on limbs, each coefficient multiplied by the powers of `l` it
    /// misses only when a step changes it, and from 384 coefficients in the quotient (32 for
    /// divisors of 1,000 bits) by the schoolbook method with the fewest factors of `l` (a step
    /// whose top coefficient `l` divides needs none, as in FLINT, so an exact or nearly exact
    /// division stays the size of its operands, its results multiplied by the missing powers of
    /// `l` at the end) while at most four steps need one, otherwise by Kronecker substitution: `lᵏ·self` and `d` evaluated at `2^s`
    /// for a field `s` that holds every coefficient of the quotient and of the remainder (bounded
    /// from `|q_j| ≤ (|lᵏ a| + n H |q|) / |l|`), the quotient's value the nearest integer to the
    /// quotient of the two values, read back, and the remainder by one product.
    ///
    /// # Panics
    ///
    /// Panics if `d` is the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Number::from(x)).collect());
    /// // 2²·(x² + 1) = (2x - 1)·(2x + 1) + 5
    /// let (q, r) = p(&[1, 0, 1]).pseudo_div_rem(&p(&[1, 2]));
    /// assert_eq!((q, r), (p(&[-1, 2]), p(&[5])));
    /// ```
    #[track_caller]
    pub fn pseudo_div_rem(&self, d: &Self) -> (Self, Self) {
        let l = d.c.last().expect("division by the zero polynomial");
        let n = d.c.len();
        let m = self.c.len();
        if m < n {
            return (Polynomial::zero(), self.clone());
        }
        if n == 1 {
            // lᵏ·self = (lᵏ⁻¹·self)·l: one power and a product a coefficient.
            return (
                Polynomial::new(super::arith::zdiv::pseudo_by_constant(&self.c, l)),
                Polynomial::zero(),
            );
        }
        if super::arith::pseudo_by_ks(self, d) {
            // The schoolbook method with the fewest factors of l first: an exact or nearly exact
            // division keeps the size of its operands there, where the substitution's field must
            // hold the largest coefficient of the pseudo-quotient.
            if let Some((q, r)) =
                super::arith::zdiv::pseudo_div_rem_lazy(&self.c, &d.c, super::arith::LAZY_FACTORS)
            {
                return (Polynomial::new(q), Polynomial::new(r));
            }
            return self.pseudo_div_rem_ks(d);
        }
        if super::arith::limb_school(m, n) {
            let (q, r) = super::arith::zdiv::pseudo_div_rem(&self.c, &d.c);
            return (Polynomial::new(q), Polynomial::new(r));
        }
        let mut r = self.c.clone();
        let mut q = vec![Number::default(); m - n + 1];
        let monic = crate::math::rational::is_one(l);
        for i in (0..=m - n).rev() {
            let t = core::mem::take(&mut r[i + n - 1]);
            if !monic {
                for x in &mut q[i + 1..] {
                    *x *= l;
                }
                for x in &mut r[..i + n - 1] {
                    *x *= l;
                }
            }
            if !t.is_zero() {
                for (x, y) in r[i..i + n - 1].iter_mut().zip(&d.c) {
                    *x -= &t * y;
                }
            }
            q[i] = t;
        }
        r.truncate(n - 1);
        trim(&mut r);
        (Polynomial::new(q), Polynomial { c: r })
    }

    /// The quotient `self / d` when it has integer coefficients and no remainder, `None`
    /// otherwise.
    ///
    /// By the schoolbook method on limbs, each quotient coefficient the top one divided by the
    /// leading coefficient of `d`, and from 12 coefficients in the quotient (48 for divisors of
    /// 512 bits) by Kronecker substitution: the values at `2^s` divide when the polynomials do, so
    /// a remainder of the integers says `None`; the quotient read back from theirs is checked by a
    /// product, and `s` doubled while the check fails, up to Mignotte's bound `2^(deg q)·‖self‖₂`
    /// on the coefficients of a divisor.
    ///
    /// # Panics
    ///
    /// Panics if `d` is the zero polynomial.
    #[track_caller]
    pub fn div_exact(&self, d: &Self) -> Option<Self> {
        let l = d.c.last().expect("division by the zero polynomial");
        let n = d.c.len();
        let m = self.c.len();
        if m == 0 {
            return Some(Polynomial::zero());
        }
        if m < n {
            return None;
        }
        if super::arith::exact_by_ks(self, d) {
            return self.div_exact_ks(d);
        }
        if super::arith::limb_school(m, n) {
            return super::arith::zdiv::div_exact(&self.c, &d.c).map(Polynomial::new);
        }
        let mut r = self.c.clone();
        let mut q = vec![Number::default(); m - n + 1];
        for i in (0..=m - n).rev() {
            let top = &r[i + n - 1];
            let t = if crate::math::rational::is_one(l) {
                top.clone()
            } else {
                let (t, rem) = top.div_rem(l);
                if !rem.is_zero() {
                    return None;
                }
                t
            };
            if !t.is_zero() {
                for (x, y) in r[i..i + n - 1].iter_mut().zip(&d.c) {
                    *x -= &t * y;
                }
            }
            q[i] = t;
        }
        r[..n - 1]
            .iter()
            .all(Number::is_zero)
            .then(|| Polynomial::new(q))
    }

    /// The content: the greatest common divisor of the coefficients, not negative; 0 for the zero
    /// polynomial.
    pub fn content(&self) -> Number {
        // In a word while the gcd fits one (from the first coefficient that does): Stein's
        // algorithm on words, a longer coefficient first reduced modulo the gcd.
        let mut w = 0u64;
        let mut i = 0;
        while i < self.c.len() {
            let c = &self.c[i];
            let v = match magnitude_u64(c) {
                Some(v) => v,
                None if w != 0 => match magnitude_u64(&(c % w)) {
                    Some(v) => v,
                    None => break,
                },
                None => break,
            };
            // A coefficient the gcd divides, as most are once it has settled, costs one division.
            w = if w == 0 {
                v
            } else {
                match v % w {
                    0 => w,
                    r => gcd_u64(w, r),
                }
            };
            if w == 1 {
                return Number::from(1u8);
            }
            i += 1;
        }
        if i == self.c.len() {
            return Number::from(w);
        }
        let mut g = Number::from(w);
        for c in &self.c[i..] {
            g = g.gcd(c);
            if crate::math::rational::is_one(&g) {
                break;
            }
        }
        g
    }

    /// The primitive part: the polynomial divided by its content, with a positive leading
    /// coefficient; the zero polynomial stays.
    pub fn primitive_part(&self) -> Self {
        let Some(l) = self.c.last() else {
            return Polynomial::zero();
        };
        let mut g = self.content();
        if l.is_negative() {
            g = -g;
        }
        if crate::math::rational::is_one(&g) {
            return self.clone();
        }
        Polynomial {
            c: self.c.iter().map(|c| c / &g).collect(),
        }
    }
}

impl Polynomial<Rational> {
    /// `(c, p)` with `self = c·p`, `p` primitive with integer coefficients and a positive leading
    /// coefficient, and `c` rational: `(0, 0)` for the zero polynomial.
    pub fn to_primitive(&self) -> (Rational, Polynomial<Number>) {
        if self.c.is_empty() {
            return (Rational::default(), Polynomial::zero());
        }
        let (g, den, p) = primitive_of(&self.c);
        (Rational::new(g, den), p)
    }
}

/// `(g, d, p)` with the polynomial of the coefficients `c` (not empty, the last not zero) equal to
/// `(g/d)·p`: `d` the least common denominator, `g` the content of the numerators over it, with
/// the sign of the leading coefficient, and `p` primitive with a positive leading coefficient.
/// `g/d` is not reduced. A denominator that is the common one so far, as all are in a polynomial
/// that was scaled by one constant, costs a comparison, and the content is found once.
pub(crate) fn primitive_of(c: &[Rational]) -> (Number, Number, Polynomial<Number>) {
    if let Some(r) = primitive_of_words(c) {
        return r;
    }
    if let Some((den, ints)) = super::gcd::ints_over_a_word(c) {
        // Long numerators over short denominators: the content and the primitive part on limbs.
        let flip = ints.last().is_some_and(|x| x.neg);
        let (g, pp) = super::gcd::zz::content_pp(ints);
        // In the coefficients' byte order, as the numbers of the other path are.
        let order = c[0].byte_order();
        let to = |x: Number| crate::math::rational::in_order(x, order);
        let g = g.number();
        return (
            to(if flip { -g } else { g }),
            to(Number::from(den)),
            Polynomial {
                c: pp.iter().map(|x| to(x.number())).collect(),
            },
        );
    }
    let den = common_denominator(c);
    let mut ints: Vec<Number> = c
        .iter()
        .map(|x| {
            if *x.denom() == den {
                x.numer().clone()
            } else {
                x.numer() * &(&den / x.denom())
            }
        })
        .collect();
    let mut g = Number::default();
    for x in &ints {
        g = g.gcd(x);
        if crate::math::rational::is_one(&g) {
            break;
        }
    }
    if ints.last().is_some_and(Number::is_negative) {
        g = -g;
    }
    if !crate::math::rational::is_one(&g) {
        for x in &mut ints {
            *x = x.div_exact(&g);
        }
    }
    (g, den, Polynomial { c: ints })
}

/// The least common denominator of the coefficients `c`, not empty. A denominator that is the
/// common one so far costs a comparison.
pub(crate) fn common_denominator(c: &[Rational]) -> Number {
    let mut den = c[0].denom().clone();
    for x in &c[1..] {
        let d = x.denom();
        if *d == den {
            continue;
        }
        let g = den.gcd(d);
        if g != *d {
            den = &den / &g * d;
        }
    }
    den
}

/// [`primitive_of`] on words, for coefficients whose parts fit in 64 bits when the common
/// denominator and the numerators over it do too; `None` otherwise.
fn primitive_of_words(c: &[Rational]) -> Option<(Number, Number, Polynomial<Number>)> {
    use super::gcd::zz::gcd_word;
    let mut den = 1u64;
    for x in c {
        let d = x.word()?.den;
        if d != den {
            den = (den / gcd_word(den, d)).checked_mul(d)?;
        }
    }
    let mut vals: Vec<u64> = Vec::with_capacity(c.len());
    let mut g = 0u64;
    for x in c {
        let w = x.word()?;
        let v = w.num.checked_mul(den / w.den)?;
        if g != 1 {
            g = gcd_word(g, v);
        }
        vals.push(v);
    }
    let flip = c.last()?.word()?.negative;
    let ints = c
        .iter()
        .zip(&vals)
        .map(|(x, &v)| {
            let n = Number::from(v / g);
            if v != 0 && x.word().is_some_and(|w| w.negative) != flip {
                -n
            } else {
                n
            }
        })
        .collect();
    let g = Number::from(g);
    Some((
        if flip { -g } else { g },
        Number::from(den),
        Polynomial { c: ints },
    ))
}

impl From<&Polynomial<Number>> for Polynomial<Rational> {
    /// The polynomial of the same coefficients, as rationals.
    fn from(p: &Polynomial<Number>) -> Self {
        Polynomial {
            c: p.c.iter().map(Rational::from).collect(),
        }
    }
}

impl From<Polynomial<Number>> for Polynomial<Rational> {
    /// The polynomial of the same coefficients, as rationals.
    fn from(p: Polynomial<Number>) -> Self {
        Polynomial {
            c: p.c.into_iter().map(Rational::from).collect(),
        }
    }
}

/// The magnitude of `x` when it fits a word.
#[inline]
pub(crate) fn magnitude_u64(x: &Number) -> Option<u64> {
    let v = &x.value;
    let mut r = 0u64;
    let mut seen = 0;
    match x.byte_order {
        ByteOrder::LittleEndian => {
            for (j, &b) in v.iter().enumerate() {
                if b != 0 {
                    if j >= 8 {
                        return None;
                    }
                    r |= u64::from(b) << (8 * j);
                }
            }
        }
        ByteOrder::BigEndian => {
            for &b in v {
                if b != 0 || seen > 0 {
                    seen += 1;
                    if seen > 8 {
                        return None;
                    }
                    r = (r << 8) | u64::from(b);
                }
            }
        }
    }
    Some(r)
}

/// The greatest common divisor of two words, by Stein's binary algorithm; `gcd(0, v) = v`.
#[inline]
pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let s = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << s;
        }
    }
}
