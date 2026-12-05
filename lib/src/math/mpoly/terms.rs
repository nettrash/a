//! The terms of a polynomial: packed keys, construction and access.

use super::MPolynomial;
use super::coeff::Coefficient;
use super::ring::Ring;
use crate::math::numbers::Number;
use core::cmp::Ordering;
use std::borrow::Cow;

/// The least width of a field that holds `v`.
pub(crate) fn width(v: u64) -> u32 {
    match v {
        0..=0xff => 8,
        0x100..=0xffff => 16,
        0x1_0000..=0xffff_ffff => 32,
        _ => 64,
    }
}

impl<T: Coefficient> Ring<T> {
    /// The words of a key of fields of `bits` bits.
    pub(crate) fn words(&self, bits: u32) -> usize {
        let per = (64 / bits) as usize;
        self.d.rows.len().div_ceil(per).max(1)
    }

    /// The words that turn the comparison of the inverted fields over.
    pub(crate) fn mask(&self, bits: u32) -> Vec<u64> {
        let mut m = vec![0u64; self.words(bits)];
        let per = (64 / bits) as usize;
        let ones = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        for (j, row) in self.d.rows.iter().enumerate() {
            if row.inverted {
                m[j / per] |= ones << ((per - 1 - j % per) as u32 * bits);
            }
        }
        m
    }

    /// The fields of the key of the monomial of the exponents `e`.
    ///
    /// # Panics
    ///
    /// Panics if a field passes 64 bits.
    pub(crate) fn fields(&self, e: &[u64]) -> Vec<u64> {
        assert_eq!(e.len(), self.variables(), "an exponent for every variable");
        self.d
            .rows
            .iter()
            .map(|row| {
                row.w.iter().zip(e).fold(0u64, |s, (&w, &x)| {
                    w.checked_mul(x)
                        .and_then(|t| s.checked_add(t))
                        .expect("the exponents overflow")
                })
            })
            .collect()
    }

    /// Appends the key of the fields `f` to `out`.
    pub(crate) fn pack(&self, f: &[u64], bits: u32, out: &mut Vec<u64>) {
        let per = (64 / bits) as usize;
        let at = out.len();
        out.resize(at + self.words(bits), 0);
        for (j, &v) in f.iter().enumerate() {
            out[at + j / per] |= v << ((per - 1 - j % per) as u32 * bits);
        }
    }

    /// The fields of a key.
    pub(crate) fn unpack(&self, key: &[u64], bits: u32) -> Vec<u64> {
        let per = (64 / bits) as usize;
        let ones = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        (0..self.d.rows.len())
            .map(|j| (key[j / per] >> ((per - 1 - j % per) as u32 * bits)) & ones)
            .collect()
    }

    /// The exponents of the fields of a key.
    pub(crate) fn exponents_of(&self, f: &[u64]) -> Vec<u64> {
        self.d.var_field.iter().map(|&j| f[j]).collect()
    }
}

impl<T: Coefficient> Ring<T> {
    /// The top bit of every field of a key of fields of `bits` bits, the fields a word has room
    /// for and the ring does not use included: what [`key_divides`] and [`key_add_checked`]
    /// look at.
    pub(crate) fn top(&self, bits: u32) -> Vec<u64> {
        let word = match bits {
            8 => 0x8080_8080_8080_8080,
            16 => 0x8000_8000_8000_8000,
            32 => 0x8000_0000_8000_0000,
            _ => 1 << 63,
        };
        vec![word; self.words(bits)]
    }

    /// The key of fields of `bits` bits of the monomial of the fields `f`, `None` if a field
    /// does not fit that width.
    pub(crate) fn key_of(&self, f: &[u64], bits: u32) -> Option<Vec<u64>> {
        (width_of(f) <= bits).then(|| {
            let mut key = Vec::with_capacity(self.words(bits));
            self.pack(f, bits, &mut key);
            key
        })
    }

    /// The fields of the key of the variable `v`.
    pub(crate) fn var_fields(&self, v: usize) -> Vec<u64> {
        assert!(v < self.variables(), "no such variable");
        self.d.rows.iter().map(|row| row.w[v]).collect()
    }
}

/// The field `j` of a key of fields of `bits` bits.
#[inline]
pub(crate) fn field_of(key: &[u64], j: usize, bits: u32) -> u64 {
    let per = (64 / bits) as usize;
    let ones = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    (key[j / per] >> ((per - 1 - j % per) as u32 * bits)) & ones
}

/// The least width of a field that holds every one of the fields `f`.
pub(crate) fn width_of(f: &[u64]) -> u32 {
    width(f.iter().copied().max().unwrap_or(0))
}

/// Whether the monomial of the key `a` divides that of the key `b`, of the same width, without
/// unpacking them: the subtraction `b - a` of each word borrows out of no field. A borrow out
/// of the lowest field is that field of `a` passing that of `b`; without it the next field is
/// subtracted with no borrow in, and so on up the word. `top` is [`Ring::top`] of the width.
#[inline]
pub(crate) fn key_divides(a: &[u64], b: &[u64], top: &[u64]) -> bool {
    a.iter().zip(b).zip(top).all(|((&x, &y), &t)| {
        let d = y.wrapping_sub(x);
        ((!y & x) | (!(y ^ x) & d)) & t == 0
    })
}

/// `out = b - a` for keys where `a` divides `b`: the key of the quotient of the monomials.
#[inline]
pub(crate) fn key_sub(b: &[u64], a: &[u64], out: &mut [u64]) {
    for ((o, &y), &x) in out.iter_mut().zip(b).zip(a) {
        *o = y.wrapping_sub(x);
    }
}

/// `out = a + b`, the key of the product of the monomials, and whether every field held its
/// sum: whether the addition of each word carried out of no field.
#[inline]
pub(crate) fn key_add_checked(a: &[u64], b: &[u64], top: &[u64], out: &mut [u64]) -> bool {
    let mut carried = 0u64;
    for (((o, &x), &y), &t) in out.iter_mut().zip(a).zip(b).zip(top) {
        let s = x.wrapping_add(y);
        carried |= ((x & y) | ((x | y) & !s)) & t;
        *o = s;
    }
    carried == 0
}

/// How the keys `a` and `b` compare under the mask `m`: `Greater` for the greater monomial.
#[inline]
pub(crate) fn compare(a: &[u64], b: &[u64], m: &[u64]) -> Ordering {
    for ((x, y), z) in a.iter().zip(b).zip(m) {
        match (x ^ z).cmp(&(y ^ z)) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

impl<T: Coefficient> MPolynomial<T> {
    /// The words of a term's key.
    pub(crate) fn words(&self) -> usize {
        self.ring.words(self.bits)
    }

    /// The key of the term `i`.
    pub(crate) fn key(&self, i: usize) -> &[u64] {
        let w = self.words();
        &self.keys[i * w..(i + 1) * w]
    }

    /// The fields of the key of the term `i`.
    pub(crate) fn fields(&self, i: usize) -> Vec<u64> {
        self.ring.unpack(self.key(i), self.bits)
    }

    /// The keys of the terms, the leading one first.
    pub(crate) fn key_iter(&self) -> impl ExactSizeIterator<Item = &[u64]> + '_ {
        self.keys.chunks_exact(self.words())
    }

    /// The largest value of each field over the terms, 0 for the zero polynomial.
    pub(crate) fn max_fields(&self) -> Vec<u64> {
        let rows = self.ring.d.rows.len();
        let mut top = vec![0u64; rows];
        let (bits, w) = (self.bits, self.words());
        let per = (64 / bits) as usize;
        let ones = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        for key in self.keys.chunks_exact(w) {
            for (j, t) in top.iter_mut().enumerate() {
                let f = (key[j / per] >> ((per - 1 - j % per) as u32 * bits)) & ones;
                *t = (*t).max(f);
            }
        }
        top
    }

    /// The polynomial of the keys `keys` of fields of `bits` bits and their coefficients, which
    /// are sorted already, the leading term first, with no monomial twice and no coefficient 0:
    /// nothing is sorted or checked but in a debug build.
    pub(crate) fn from_sorted(
        ring: &Ring<T>,
        bits: u32,
        keys: Vec<u64>,
        coeffs: Vec<T>,
    ) -> MPolynomial<T> {
        let p = MPolynomial {
            ring: ring.clone(),
            bits,
            keys,
            coeffs,
        };
        debug_assert_eq!(p.keys.len(), p.coeffs.len() * p.words());
        debug_assert!(p.coeffs.iter().all(|c| !c.is_zero()));
        debug_assert!({
            let mask = ring.mask(bits);
            (1..p.len()).all(|i| compare(p.key(i - 1), p.key(i), &mask) == Ordering::Greater)
        });
        p
    }

    /// The same polynomial with fields of `bits` bits, which hold them: itself when it has
    /// them already.
    pub(crate) fn with_bits(&self, bits: u32) -> Cow<'_, MPolynomial<T>> {
        if bits == self.bits {
            Cow::Borrowed(self)
        } else {
            Cow::Owned(self.repacked(bits))
        }
    }

    /// The same polynomial with fields of `bits` bits, which hold them.
    pub(crate) fn repacked(&self, bits: u32) -> MPolynomial<T> {
        if bits == self.bits {
            return self.clone();
        }
        let mut keys = Vec::with_capacity(self.len() * self.ring.words(bits));
        for i in 0..self.len() {
            self.ring.pack(&self.fields(i), bits, &mut keys);
        }
        MPolynomial {
            ring: self.ring.clone(),
            bits,
            keys,
            coeffs: self.coeffs.clone(),
        }
    }

    /// The polynomial of these terms, fields and coefficients, in any order and with monomials
    /// that may repeat and coefficients that may be 0.
    pub(crate) fn from_fields(ring: &Ring<T>, mut terms: Vec<(Vec<u64>, T)>) -> MPolynomial<T> {
        let ctx = ring.ctx();
        let bits = width(
            terms
                .iter()
                .flat_map(|t| t.0.iter().copied())
                .max()
                .unwrap_or(0),
        );
        let mask = ring.mask(64);
        // Fields of 64 bits are a key as they are: sort by them, the greatest first.
        terms.sort_by(|a, b| compare(&b.0, &a.0, &mask));
        let mut keys = Vec::new();
        let mut coeffs: Vec<T> = Vec::new();
        let mut last: Option<Vec<u64>> = None;
        for (f, c) in terms {
            if last.as_ref() == Some(&f) {
                let top = coeffs.last_mut().expect("a term");
                *top = T::add(ctx, top, &c);
                continue;
            }
            if coeffs.last().is_some_and(T::is_zero) {
                coeffs.pop();
                keys.truncate(keys.len() - ring.words(bits));
            }
            ring.pack(&f, bits, &mut keys);
            coeffs.push(c);
            last = Some(f);
        }
        if coeffs.last().is_some_and(T::is_zero) {
            coeffs.pop();
            keys.truncate(keys.len() - ring.words(bits));
        }
        MPolynomial {
            ring: ring.clone(),
            bits,
            keys,
            coeffs,
        }
    }

    /// The ring of the polynomial.
    pub fn ring(&self) -> &Ring<T> {
        &self.ring
    }

    /// The number of terms.
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    /// Whether the polynomial has no terms, which is whether it is 0.
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Whether the polynomial is 0.
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Whether the polynomial is a constant, 0 included.
    pub fn is_constant(&self) -> bool {
        self.is_zero() || (self.len() == 1 && self.fields(0).iter().all(|&x| x == 0))
    }

    /// The coefficient and the exponents of the term `i`, the leading term being the term 0.
    ///
    /// # Panics
    ///
    /// Panics if there are not that many terms.
    pub fn term(&self, i: usize) -> (&T, Vec<u64>) {
        (&self.coeffs[i], self.ring.exponents_of(&self.fields(i)))
    }

    /// The terms from the leading one down: the coefficient and the exponents of each.
    pub fn terms(&self) -> impl Iterator<Item = (&T, Vec<u64>)> + '_ {
        (0..self.len()).map(|i| self.term(i))
    }

    /// The leading coefficient, `None` for 0.
    pub fn leading_coeff(&self) -> Option<&T> {
        self.coeffs.first()
    }

    /// The exponents of the leading monomial, `None` for 0.
    pub fn leading_exponents(&self) -> Option<Vec<u64>> {
        (!self.is_zero()).then(|| self.term(0).1)
    }

    /// The coefficient of the monomial of the exponents `e`, 0 if the polynomial has no such
    /// term.
    ///
    /// # Panics
    ///
    /// Panics if `e` has not an exponent for every variable.
    pub fn coeff(&self, e: &[u64]) -> T {
        let f = self.ring.fields(e);
        (0..self.len())
            .find(|&i| self.fields(i) == f)
            .map_or_else(|| T::zero(self.ring.ctx()), |i| self.coeffs[i].clone())
    }

    /// The largest sum of the exponents of a term, `None` for 0.
    pub fn total_degree(&self) -> Option<u64> {
        self.terms().map(|(_, e)| e.iter().sum()).max()
    }

    /// The degree in the variable `v`, `None` for 0.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`.
    pub fn degree(&self, v: usize) -> Option<u64> {
        assert!(v < self.ring.variables(), "no such variable");
        self.terms().map(|(_, e)| e[v]).max()
    }

    /// The same polynomial in `ring`, which has the same variables and coefficients and may have
    /// another order: the terms sorted again.
    ///
    /// # Panics
    ///
    /// Panics if the two rings differ in more than their orders.
    pub fn in_ring(&self, ring: &Ring<T>) -> MPolynomial<T> {
        assert!(
            ring.d.names == self.ring.d.names && ring.d.ctx == self.ring.d.ctx,
            "the rings differ in more than their orders"
        );
        let terms = self
            .terms()
            .map(|(c, e)| (ring.fields(&e), c.clone()))
            .collect();
        MPolynomial::from_fields(ring, terms)
    }
}

impl<T: Coefficient> PartialEq for MPolynomial<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.ring != other.ring || self.len() != other.len() {
            return false;
        }
        if self.coeffs != other.coeffs {
            return false;
        }
        if self.bits == other.bits {
            self.keys == other.keys
        } else {
            (0..self.len()).all(|i| self.fields(i) == other.fields(i))
        }
    }
}

impl<T: Coefficient> Ring<T> {
    /// The polynomial 0.
    pub fn zero(&self) -> MPolynomial<T> {
        MPolynomial {
            ring: self.clone(),
            bits: 8,
            keys: Vec::new(),
            coeffs: Vec::new(),
        }
    }

    /// The polynomial 1.
    pub fn one(&self) -> MPolynomial<T> {
        self.constant(T::one(self.ctx()))
    }

    /// The constant polynomial `c`. A residue is taken as it is: it is less than the modulus.
    pub fn constant(&self, c: T) -> MPolynomial<T> {
        self.term(c, &vec![0; self.variables()])
    }

    /// The constant polynomial of the integer `n`, reduced where the coefficients are residues.
    pub fn integer(&self, n: &Number) -> MPolynomial<T> {
        self.constant(T::from_number(self.ctx(), n))
    }

    /// The variable `v`, as a polynomial.
    ///
    /// # Panics
    ///
    /// Panics if the ring has no variable `v`.
    pub fn var(&self, v: usize) -> MPolynomial<T> {
        assert!(v < self.variables(), "no such variable");
        let e: Vec<u64> = (0..self.variables()).map(|i| u64::from(i == v)).collect();
        self.term(T::one(self.ctx()), &e)
    }

    /// The variable of the name `name`, `None` if the ring has none.
    pub fn variable(&self, name: &str) -> Option<MPolynomial<T>> {
        self.d
            .names
            .iter()
            .position(|n| n == name)
            .map(|v| self.var(v))
    }

    /// The polynomial of one term: `c` times the monomial of the exponents `e`.
    ///
    /// # Panics
    ///
    /// Panics if `e` has not an exponent for every variable.
    pub fn term(&self, c: T, e: &[u64]) -> MPolynomial<T> {
        MPolynomial::from_fields(self, vec![(self.fields(e), c)])
    }

    /// The polynomial of these terms, a coefficient and the exponents of each, in any order;
    /// terms of the same monomial are added.
    ///
    /// # Panics
    ///
    /// Panics if a term has not an exponent for every variable.
    pub fn from_terms(&self, terms: &[(T, Vec<u64>)]) -> MPolynomial<T> {
        let terms = terms
            .iter()
            .map(|(c, e)| (self.fields(e), c.clone()))
            .collect();
        MPolynomial::from_fields(self, terms)
    }
}
