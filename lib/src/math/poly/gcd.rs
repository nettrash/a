//! Greatest common divisors, resultants and discriminants.
//!
//! Over a field, Euclid's algorithm, with the half gcd of [`hgcd`] for the coefficient types whose
//! products are fast; over the rationals and the integers, the heuristic gcd and the multimodular
//! algorithm of [`zz`] on the primitive parts; modulo `n`, Euclid's algorithm on the word and limb
//! kernels of [`nmod`] and [`limbs`] below a degree and the half gcd above ([`modpoly`]); modulo 2
//! on the packed words, Euclid's algorithm below a degree and the half gcd of the engine of
//! [`gf2`] above.

mod field;
mod gf2;
pub(crate) mod hgcd;
mod limbs;
mod modpoly;
pub(crate) mod nmod;
mod subres;
pub(crate) mod zz;

use super::Polynomial;
use super::coeff::Field;
use crate::math::numbers::Number;
use crate::math::rational::Rational;
use field::FieldEngine;

/// The greatest common divisor of the packed polynomials `a` and `b` over GF(2) by the half gcd
/// on the packed products ([`gf2`]'s engine), packed and trimmed: the method of
/// [`arith::gf2::gcd`](super::arith::gf2::gcd) for long operands.
pub(crate) fn gf2_gcd(a: &[u64], b: &[u64]) -> Vec<u64> {
    gf2::gcd(a, b)
}

/// The monic greatest common divisor of the word polynomials `a` and `b` (trimmed) modulo `n ≥ 2`:
/// the engine of [`ModPolynomial::gcd`](super::ModPolynomial::gcd) for the factor area's inner
/// gcds; empty when both are.
pub(crate) fn word_gcd(n: u64, a: &[u64], b: &[u64]) -> Vec<u64> {
    if n == 2 {
        return super::arith::gf2::gcd_words(a, b);
    }
    let e = nmod::Word::new(n);
    let mut g = hgcd::gcd(&e, &a.to_vec(), &b.to_vec());
    if let Some(&l) = g.last()
        && l != 1
    {
        let li = e.m.inv_lead(l);
        for x in &mut g {
            *x = e.m.mul(*x, li);
        }
    }
    g
}

/// The monic greatest common divisor of the packed polynomials `a` and `b` (trimmed) modulo the
/// `m` of several limbs: as [`word_gcd`], for the factor area's moduli of several limbs.
pub(crate) fn limbs_gcd(m: &super::modular::Modulus, a: &[u64], b: &[u64]) -> Vec<u64> {
    let e = limbs::Limbs::of(m);
    let g = hgcd::gcd(&e, &a.to_vec(), &b.to_vec());
    e.monic(g)
}

/// The monic greatest common divisor of the polynomials of the coefficients `a` and `b` over a
/// field, by Euclid's algorithm: the default of the coefficients' kernel.
pub(crate) fn field_gcd<T: Field>(a: &[T], b: &[T]) -> Vec<T> {
    let e = FieldEngine::<T>::euclid();
    let g = hgcd::gcd(&e, &a.to_vec(), &b.to_vec());
    monic(g)
}

/// `(g, s, t)` of [`Polynomial::xgcd`] on vectors, by Euclid's algorithm.
pub(crate) fn field_xgcd<T: Field>(a: &[T], b: &[T]) -> (Vec<T>, Vec<T>, Vec<T>) {
    let e = FieldEngine::<T>::euclid();
    let (g, s, t) = hgcd::xgcd(&e, &a.to_vec(), &b.to_vec());
    match g.last() {
        None => (g, s, t),
        Some(l) => {
            let inv = T::inv(l);
            let sc = |v: Vec<T>| -> Vec<T> {
                let mut r: Vec<T> = v.iter().map(|x| T::mul(x, &inv)).collect();
                super::basic::trim(&mut r);
                r
            };
            (monic(g), sc(s), sc(t))
        }
    }
}

/// The resultant of the polynomials of the coefficients `a` and `b` over a field, from the
/// remainders of Euclid's sequence.
pub(crate) fn field_resultant<T: Field>(a: &[T], b: &[T]) -> T {
    let e = FieldEngine::<T>::euclid();
    modpoly::resultant_in(&e, &a.to_vec(), &b.to_vec())
}

/// `c` divided by its leading coefficient, the top exactly 1.
fn monic<T: Field>(mut c: Vec<T>) -> Vec<T> {
    if let Some(l) = c.last()
        && !l.is_one()
    {
        let inv = T::inv(l);
        for x in &mut c {
            T::mul_assign(x, &inv);
        }
        *c.last_mut().expect("not empty") = T::one();
    }
    c
}

/// The polynomial of the integer coefficients `g`, with a positive leading coefficient, made
/// monic over the rationals.
fn monic_of(g: Vec<Number>) -> Vec<Rational> {
    let Some(l) = g.last() else {
        return Vec::new();
    };
    if crate::math::rational::is_one(l) {
        return g.into_iter().map(Rational::from).collect();
    }
    let n = g.len();
    if n <= CANCEL_MIN || l.bits() <= CANCEL_BITS {
        let l = l.clone();
        let mut r = Vec::with_capacity(n);
        r.extend(
            g.into_iter()
                .take(n - 1)
                .map(|x| Rational::new(x, l.clone())),
        );
        r.push(Rational::from(1));
        return r;
    }
    let sign = Number::new_from_i8(if l.is_negative() { -1 } else { 1 }, l.byte_order());
    let den = l.abs();
    let mut g = g;
    g.truncate(n - 1);
    let mut r = scaled_by(g, &sign, &den);
    r.push(Rational::from(1));
    r
}

/// From this many integers [`scaled_by`] looks for the part of the denominator that can cancel:
/// below, the three gcds of whole numbers that find it cost more than one an integer.
const CANCEL_MIN: usize = 8;

/// And from a denominator longer than this many bits: a gcd of numbers of a few limbs costs
/// less than the products and the divisions.
const CANCEL_BITS: u64 = 256;

/// The divisor `c` of `den`, of one word, that holds every prime `den` shares with an integer
/// of `v`, to the power it has in `den`: the gcd of any of them and `den` is its gcd with `c`.
/// `None` when that part is longer than a word, and when it was not worth finding: for a
/// short denominator, for few integers, and for mixed byte orders.
///
/// The primes are those of the gcd of `den` and the product of all the integers, taken modulo
/// `den`: a product and a division an integer, where a gcd is ten.
fn cancelling_part(v: &[Number], den: &Number) -> Option<u64> {
    use crate::math::numbers::{from_limbs, limbs_of, nat};
    if v.len() < CANCEL_MIN
        || den.bits() <= CANCEL_BITS
        || v.iter().any(|x| x.byte_order() != den.byte_order())
    {
        return None;
    }
    let d = limbs_of(den);
    let mut p = vec![1u64];
    let (mut q, mut r, mut t, mut s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for x in v {
        let x = limbs_of(x);
        if x.is_empty() {
            // Zero is zero over any denominator.
            continue;
        }
        nat::div_rem_into(&mut q, &mut r, &x, &d, &mut s);
        if r.is_empty() {
            return None;
        }
        nat::mul_into(&mut t, &p, &r, &mut s);
        while t.last() == Some(&0) {
            t.pop();
        }
        nat::div_rem_into(&mut q, &mut p, &t, &d, &mut s);
        if p.is_empty() {
            return None;
        }
    }
    // The primes, then their powers in the denominator: of the squares, until they stay.
    let mut c = from_limbs(&p, den.byte_order()).gcd(den);
    loop {
        if c.bits() > 64 {
            return None;
        }
        let next = (&c * &c).gcd(den);
        if next == c {
            return u64::try_from(&c).ok();
        }
        c = next;
    }
}

/// The rationals `x·num/den` of the integers `x` of `v`, for coprime `num` and `den > 0`.
///
/// Each is in lowest terms once the gcd of `x` and `den` is out: a gcd of whole numbers an
/// integer, or, for many integers over a long denominator, of words, with the part of the
/// denominator that can cancel at all ([`cancelling_part`]), which is short as a rule.
fn scaled_by(v: Vec<Number>, num: &Number, den: &Number) -> Vec<Rational> {
    use crate::math::numbers::limbs_of;
    use crate::math::rational::{in_order, is_one};
    if is_one(den) {
        return v.into_iter().map(|x| Rational::from(&x * num)).collect();
    }
    let order = den.byte_order();
    let num = in_order(num.clone(), order);
    let Some(c) = cancelling_part(&v, den) else {
        if is_one(&num) {
            return v
                .into_iter()
                .map(|x| Rational::new(x, den.clone()))
                .collect();
        }
        if v.iter().any(|x| x.byte_order() != order) {
            let f = Rational::from_reduced(num, den.clone());
            return v.into_iter().map(|x| &Rational::from(x) * &f).collect();
        }
        // num is coprime to den: what cancels is the gcd of x and den.
        return v
            .into_iter()
            .map(|x| {
                if x.is_zero() {
                    return Rational::from(x);
                }
                let g = x.gcd(den);
                if is_one(&g) {
                    Rational::from_reduced(&x * &num, den.clone())
                } else {
                    Rational::from_reduced(&(&x / &g) * &num, den / &g)
                }
            })
            .collect();
    };
    let plain = is_one(&num);
    let times = |x: Number| if plain { x } else { &x * &num };
    v.into_iter()
        .map(|x| {
            if x.is_zero() {
                return Rational::from(x);
            }
            let g = if c == 1 {
                1
            } else {
                let r = limbs_of(&x).iter().rev().fold(0u64, |r, &l| {
                    ((u128::from(r) << 64 | u128::from(l)) % u128::from(c)) as u64
                });
                zz::gcd_word(r, c)
            };
            if g == 1 {
                Rational::from_reduced(times(x), den.clone())
            } else {
                let g = in_order(Number::from(g), order);
                Rational::from_reduced(times(&x / &g), den / &g)
            }
        })
        .collect()
}

/// The least common denominator of the coefficients `c` when it fits a word, and their
/// numerators over it, on limbs: no numbers are made of the denominators, nor of the multipliers
/// and the products. `None` when a denominator or the common one is longer.
pub(crate) fn ints_over_a_word(c: &[Rational]) -> Option<(u64, Vec<zz::Int>)> {
    use crate::math::numbers::limbs_of;
    let mut den = 1u64;
    for x in c {
        let d = x.magnitudes().1;
        if d.bytes.len() > 8 {
            return None;
        }
        let d = d.small() as u64;
        if d != den {
            den = (den / zz::gcd_word(den, d)).checked_mul(d)?;
        }
    }
    let ints = c
        .iter()
        .map(|x| {
            let (n, d) = x.magnitudes();
            let mut m = if n.bytes.len() <= 8 {
                let v = n.small() as u64;
                if v == 0 { Vec::new() } else { vec![v] }
            } else {
                limbs_of(x.numer())
            };
            let by = den / d.small() as u64;
            if by != 1 && !m.is_empty() {
                let mut carry = 0u64;
                for l in &mut m {
                    let t = u128::from(*l) * u128::from(by) + u128::from(carry);
                    *l = t as u64;
                    carry = (t >> 64) as u64;
                }
                if carry != 0 {
                    m.push(carry);
                }
            }
            zz::Int {
                neg: n.negative && !m.is_empty(),
                m,
            }
        })
        .collect();
    Some((den, ints))
}

/// The numerators of the coefficients `c` (not empty) over their least common denominator, in
/// the integer kernel's form: an integer multiple of the polynomial.
fn rational_ints(c: &[Rational]) -> Vec<zz::Int> {
    if let Some((_, v)) = ints_over_a_word(c) {
        return v;
    }
    let den = super::div::common_denominator(c);
    c.iter()
        .map(|x| {
            if *x.denom() == den {
                zz::Int::of(x.numer())
            } else {
                zz::Int::of(&(x.numer() * &(&den / x.denom())))
            }
        })
        .collect()
}

/// The monic gcd over the rationals: that of the primitive parts of the numerators over the
/// common denominators, made monic.
pub(crate) fn rational_gcd(a: &[Rational], b: &[Rational]) -> Vec<Rational> {
    match (a.is_empty(), b.is_empty()) {
        (true, true) => return Vec::new(),
        (true, false) => return monic_of(super::div::primitive_of(b).2.into_coeffs()),
        (false, true) => return monic_of(super::div::primitive_of(a).2.into_coeffs()),
        _ => {}
    }
    let g = zz::gcd_primitive(&rational_ints(a), &rational_ints(b));
    monic_of(zz::numbers(&g))
}

/// `(g, s, t)` of [`Polynomial::xgcd`] over the rationals: for `a = ca·a₀` and `b = cb·b₀` with
/// `a₀` and `b₀` primitive integer polynomials and `g₀` their gcd over the integers, `g` is `g₀`
/// made monic, and the cofactors those of the coprime `a₀/g₀` and `b₀/g₀` (the quotients that
/// come with the gcd, [`zz::gcd_cofactors`]), multimodular ([`zz::xgcd_coprime`]): `s·a' + t·b' = res(a', b')`, scaled back.
pub(crate) fn rational_xgcd(
    a: &[Rational],
    b: &[Rational],
) -> (Vec<Rational>, Vec<Rational>, Vec<Rational>) {
    if a.is_empty() || b.is_empty() {
        return field_xgcd(a, b);
    }
    let (ga, da, pa) = super::div::primitive_of(a);
    let (gb, db, pb) = super::div::primitive_of(b);
    // a = ca·g·a', b = cb·g·b' with g = g₀/lc(g₀) and a' = a₀/g₀, b' = b₀/g₀: the quotients come
    // with the gcd.
    let (g0, ia, ib) = zz::gcd_cofactors(zz::ints(pa.coeffs()), zz::ints(pb.coeffs()));
    let lead = g0.last().expect("not zero").number();
    let ca = Rational::new(&ga * &lead, da);
    let cb = Rational::new(&gb * &lead, db);
    let (s, t) = if ia.len() == 1 {
        // a is g times a constant: g = a / (ca·a').
        let c = &ca * &Rational::from(ia[0].number());
        (vec![c.recip()], Vec::new())
    } else if ib.len() == 1 {
        let c = &cb * &Rational::from(ib[0].number());
        (Vec::new(), vec![c.recip()])
    } else {
        let (s, t, r) = zz::xgcd_coprime(&ia, &ib);
        let r = Rational::from(r);
        let fs = (&r * &ca).recip();
        let ft = (&r * &cb).recip();
        (
            scaled_by(s, fs.numer(), fs.denom()),
            scaled_by(t, ft.numer(), ft.denom()),
        )
    };
    (monic_of(zz::numbers(&g0)), s, t)
}

/// The resultant over the rationals: `res(c·p, d·q) = c^deg q · d^deg p · res(p, q)` for the
/// primitive integer polynomials `p` and `q`.
pub(crate) fn rational_resultant(a: &[Rational], b: &[Rational]) -> Rational {
    if a.is_empty() || b.is_empty() {
        return Rational::default();
    }
    let (ga, da, pa) = super::div::primitive_of(a);
    let (gb, db, pb) = super::div::primitive_of(b);
    let (na, nb) = (pa.length() - 1, pb.length() - 1);
    let r = Rational::from(pa.resultant(&pb));
    if r.is_zero() {
        return r;
    }
    let (ca, cb) = (Rational::new(ga, da), Rational::new(gb, db));
    &(&r * &ca.pow(nb as i32)) * &cb.pow(na as i32)
}

impl<T: Field> Polynomial<T> {
    /// The greatest common divisor, monic; the zero polynomial when both are zero.
    ///
    /// Over the rationals, the greatest common divisor of the primitive integer polynomials (the
    /// heuristic gcd or the multimodular algorithm, as [`Polynomial::<Number>::gcd`]), made monic;
    /// over the floats, Euclid's algorithm.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::rational::Rational;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Rational::from(x)).collect());
    /// // gcd((x - 1)(x + 2), 3(x - 1)(x - 3)) = x - 1
    /// let a = p(&[-2, 1, 1]);
    /// let b = p(&[9, -12, 3]);
    /// assert_eq!(a.gcd(&b), p(&[-1, 1]));
    /// ```
    pub fn gcd(&self, other: &Self) -> Self {
        Polynomial::new(T::poly_gcd(&self.c, &other.c))
    }

    /// `(g, s, t)` with `g` the monic greatest common divisor and `g = s·self + t·other`, the
    /// degrees of `s` and `t` below those of `other / g` and `self / g`; `(0, 0, 0)` when both are
    /// zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::rational::Rational;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Rational::from(x)).collect());
    /// let (a, b) = (p(&[-2, 1, 1]), p(&[9, -12, 3]));
    /// let (g, s, t) = a.xgcd(&b);
    /// assert_eq!(g, p(&[-1, 1]));
    /// assert_eq!(&(&s * &a) + &(&t * &b), g);
    /// ```
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        let (g, s, t) = T::poly_xgcd(&self.c, &other.c);
        (Polynomial::new(g), Polynomial::new(s), Polynomial::new(t))
    }

    /// The least common multiple, monic; the zero polynomial when either is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::rational::Rational;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Rational::from(x)).collect());
    /// // lcm(2(x - 1), (x - 1)(x + 1)) = x² - 1
    /// assert_eq!(p(&[-2, 2]).lcm(&p(&[-1, 0, 1])), p(&[-1, 0, 1]));
    /// ```
    pub fn lcm(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Polynomial::zero();
        }
        let g = self.gcd(other);
        (&(self / &g) * other).to_monic()
    }

    /// The resultant `res(self, other)`: the determinant of the Sylvester matrix,
    /// `lc(a)^deg b · Π b(α)` over the roots `α` of `a`; 0 when either is zero, 1 for two non-zero
    /// constants.
    ///
    /// Over the rationals, from that of the primitive integer polynomials (multimodular, as
    /// [`Polynomial::<Number>::resultant`]); over the floats, from the remainders of Euclid's
    /// sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::rational::Rational;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Rational::from(x)).collect());
    /// // res(x² - 2, 2x - 1) = 4·((1/2)² - 2) = -7
    /// assert_eq!(p(&[-2, 0, 1]).resultant(&p(&[-1, 2])), Rational::from(-7));
    /// ```
    pub fn resultant(&self, other: &Self) -> T {
        T::poly_resultant(&self.c, &other.c)
    }

    /// The discriminant `(-1)^(d(d-1)/2) res(f, f') / lc(f)` for `f` of the degree `d ≥ 1`,
    /// `lc(f)^(2d - 2) Π (αᵢ - αⱼ)²` over the pairs of roots; 0 for a constant and for the zero
    /// polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    ///
    /// // disc(x² + 3x + 2) = 9 - 8 = 1
    /// assert_eq!(Polynomial::new(vec![2.0, 3.0, 1.0]).discriminant(), 1.0);
    /// ```
    pub fn discriminant(&self) -> T {
        let Some(d) = self.degree() else {
            return T::zero();
        };
        if d == 0 {
            return T::zero();
        }
        let r = self.resultant(&self.derivative());
        let r = T::div(&r, self.leading().expect("not zero"));
        if (d * (d - 1) / 2) % 2 == 1 {
            T::neg(&r)
        } else {
            r
        }
    }
}

/// Up to this many coefficients in the shorter polynomial the resultant over the integers is the
/// last subresultant of the chain, not multimodular, by the bits of the largest coefficient:
/// measured (Apple M4) against the primes' resultants by steps without inverses, the chain wins
/// at 2 coefficients below 48 bits, 4 below 100, 5 below 200, 6 below 450 and 7 above. This is
/// the chain on numbers, for what the regular chain on limbs ([`regular_chain_max`]) leaves.
pub(crate) fn subresultant_max(bits: u64) -> usize {
    match bits {
        0..48 => 2,
        48..100 => 4,
        100..200 => 5,
        200..450 => 6,
        _ => 7,
    }
}

/// Up to this many coefficients in the shorter polynomial the resultant over the integers is
/// first tried as the last subresultant of the regular chain on limbs, by the bits of the largest
/// coefficient: measured (Apple M4) against the primes' resultants, that chain wins at 6
/// coefficients at every size, and at 7 from 48 to 200 bits.
pub(crate) fn regular_chain_max(bits: u64) -> usize {
    match bits {
        48..200 => 7,
        _ => 6,
    }
}

impl Polynomial<Number> {
    /// The greatest common divisor over the integers: the greatest common divisor of the contents
    /// times that of the primitive parts, with a positive leading coefficient; the zero
    /// polynomial when both are zero.
    ///
    /// The primitive parts' greatest common divisor is the heuristic gcd (the integer gcd of the
    /// values at a power of two, read back as a polynomial) while those integers are short, and
    /// otherwise, or when it gives up, the multimodular algorithm (the gcds modulo word primes,
    /// joined by the Chinese remainder theorem until they stop changing); either way the
    /// candidate is kept only when it divides both.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Number::from(x)).collect());
    /// // gcd(6(x + 1)(x - 2), 4(x + 1)) = 2(x + 1)
    /// assert_eq!(p(&[-12, -6, 6]).gcd(&p(&[4, 4])), p(&[2, 2]));
    /// ```
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.primitive_part().scale(&other.content());
        }
        if other.is_zero() {
            return self.primitive_part().scale(&self.content());
        }
        Polynomial::new(zz::gcd(&self.c, &other.c))
    }

    /// The least common multiple over the integers, with a positive leading coefficient: the
    /// product divided by the greatest common divisor; the zero polynomial when either is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Number::from(x)).collect());
    /// // lcm(2(x + 1), 3(x + 1)(x - 1)) = 6(x² - 1)
    /// assert_eq!(p(&[2, 2]).lcm(&p(&[-3, 0, 3])), p(&[-6, 0, 6]));
    /// ```
    pub fn lcm(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Polynomial::zero();
        }
        let g = zz::ints(&self.gcd(other).c);
        let q = zz::divides(&zz::ints(&self.c), &g).expect("the gcd divides");
        let r = &Polynomial::new(zz::numbers(&q)) * other;
        if r.leading().is_some_and(Number::is_negative) {
            -&r
        } else {
            r
        }
    }

    /// The resultant `res(self, other)` over the integers: the determinant of the Sylvester
    /// matrix; 0 when either is zero, 1 for two non-zero constants.
    ///
    /// Multimodular: the resultants modulo word primes (by the half gcd past a degree), as many as
    /// Hadamard's bound `|a|₂^deg b · |b|₂^deg a` asks, joined by the Chinese remainder theorem.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Number::from(x)).collect());
    /// // res(x² + 1, x - 3) = 10
    /// assert_eq!(p(&[1, 0, 1]).resultant(&p(&[-3, 1])), Number::from(10));
    /// ```
    pub fn resultant(&self, other: &Self) -> Number {
        let (Some(da), Some(db)) = (self.degree(), other.degree()) else {
            return Number::default();
        };
        if da == 0 {
            return self.c[0].pow(db as u32);
        }
        if db == 0 {
            return other.c[0].pow(da as u32);
        }
        let bits = self
            .c
            .iter()
            .chain(&other.c)
            .map(Number::bits)
            .max()
            .unwrap_or(0);
        // The chains' sign convention: res(p, q) with deg p ≥ deg q.
        let (p, q, swapped) = if da >= db {
            (self, other, false)
        } else {
            (other, self, da & db & 1 == 1)
        };
        let signed = |r: Number| if swapped { -r } else { r };
        let short = self.length().min(other.length());
        if short <= regular_chain_max(bits)
            && let Some(r) = subres::regular(p, q)
        {
            return signed(r);
        }
        if short <= subresultant_max(bits) {
            return signed(subres::resultant(p, q));
        }
        zz::resultant(&self.c, &other.c)
    }

    /// The non-zero subresultants of `self` and `other`, the lowest index first: for `p` and
    /// `q` of the degrees `m ≥ n` (the two taken in that order), the subresultant `Sⱼ` of index
    /// `j < n` is the polynomial of the determinants of the Sylvester matrix's rows
    /// `x^(n-j-1)p, …, p, x^(m-j-1)q, …, q` cut to their top `m + n - 2j - 1` columns and one more;
    /// `S₀` is the resultant, and the last non-zero one is the greatest common divisor up to a
    /// constant. Those that vanish (inside the gaps that defective steps leave) are left out, as
    /// Sage's `subresultants` leaves them. Empty when either is zero; `[qᵐ]` for a constant `q`.
    ///
    /// The subresultant remainder sequence with Lazard's optimisation of the defective steps (as
    /// Ducos presents it): each pseudo-remainder divided exactly by the factor the sequence knows,
    /// and the subresultant after a gap of `δ` degrees, `lc(b)^(δ-1)·b / s^(δ-1)`, by Lazard's
    /// powering, whose intermediate values stay below the result.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// let p = |c: &[i64]| Polynomial::new(c.iter().map(|&x| Number::from(x)).collect());
    /// // Knuth's example: x⁸ + x⁶ - 3x⁴ - 3x³ + 8x² + 2x - 5 and 3x⁶ + 5x⁴ - 4x² - 9x + 21.
    /// let f = p(&[-5, 2, 8, -3, -3, 0, 1, 0, 1]);
    /// let g = p(&[21, -9, -4, 0, 5, 0, 3]);
    /// let s = f.subresultants(&g);
    /// assert_eq!(s[0], p(&[260708]));
    /// assert_eq!(s[1], p(&[-12300, 9326]));
    /// assert_eq!(s[5], p(&[9, 0, -3, 0, 15]));
    /// assert_eq!(s[0].coeffs()[0], f.resultant(&g));
    /// ```
    pub fn subresultants(&self, other: &Self) -> Vec<Self> {
        let (p, q) = if self.length() >= other.length() {
            (self, other)
        } else {
            (other, self)
        };
        let (Some(m), Some(n)) = (p.degree(), q.degree()) else {
            return Vec::new();
        };
        if n == 0 {
            return vec![Polynomial::constant(q.c[0].pow(m as u32))];
        }
        subres::subresultants(p, q)
    }

    /// The discriminant `(-1)^(d(d-1)/2) res(f, f') / lc(f)` over the integers for `f` of the
    /// degree `d ≥ 1`; 0 for a constant and for the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::poly::Polynomial;
    /// use a::math::numbers::Number;
    ///
    /// // disc(x³ + x + 1) = -4 - 27 = -31
    /// let f = Polynomial::new(vec![Number::from(1), Number::from(1), Number::from(0), Number::from(1)]);
    /// assert_eq!(f.discriminant(), Number::from(-31));
    /// ```
    pub fn discriminant(&self) -> Number {
        let Some(d) = self.degree() else {
            return Number::default();
        };
        if d == 0 {
            return Number::default();
        }
        let r = self.resultant(&self.derivative());
        let r = r.div_exact(self.leading().expect("not zero"));
        if (d * (d - 1) / 2) % 2 == 1 { -r } else { r }
    }
}
