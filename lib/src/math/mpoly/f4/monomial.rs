//! The monomials of a Gröbner basis computation: the shape of an order's keys, and a table that
//! holds every monomial once and names it by a number.

use super::super::coeff::Coefficient;
use super::super::ring::Ring;
use core::cmp::Ordering;

/// A monomial of a [`Table`]: its number.
pub(super) type Mono = u32;

/// What an order's keys are made of: a monomial is the fields `Σ wᵢeᵢ` of the rows of weights,
/// compared field by field, some inverted, and every exponent is one of the fields.
#[derive(Clone, Debug)]
pub(super) struct Shape {
    /// The weights of each field, one a variable.
    pub(super) rows: Vec<Vec<u64>>,
    /// Whether the monomial with the smaller value of a field is the greater.
    pub(super) inverted: Vec<bool>,
    /// The field that is the exponent of each variable.
    pub(super) var_field: Vec<usize>,
    /// Whether the first field is a degree with positive weights that is compared as it is, so
    /// that a monomial of a greater first field is the greater.
    pub(super) graded: bool,
}

impl Shape {
    /// The shape of the keys of a ring.
    pub(super) fn of<T: Coefficient>(ring: &Ring<T>) -> Shape {
        Shape::new(
            ring.d.rows.iter().map(|r| r.w.clone()).collect(),
            ring.d.rows.iter().map(|r| r.inverted).collect(),
            ring.d.var_field.clone(),
        )
    }

    /// The shape of these rows.
    pub(super) fn new(rows: Vec<Vec<u64>>, inverted: Vec<bool>, var_field: Vec<usize>) -> Shape {
        let graded = rows
            .first()
            .is_some_and(|r| !inverted[0] && r.iter().all(|&w| w > 0));
        Shape {
            rows,
            inverted,
            var_field,
            graded,
        }
    }

    /// The number of fields of a monomial.
    pub(super) fn fields(&self) -> usize {
        self.rows.len().max(1)
    }

    /// How two monomials compare: `Greater` for the greater one.
    #[inline]
    pub(super) fn compare(&self, a: &[u64], b: &[u64]) -> Ordering {
        for ((x, y), &inv) in a.iter().zip(b).zip(&self.inverted) {
            if x != y {
                return if (x > y) != inv {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
        }
        Ordering::Equal
    }

    /// Whether the monomial `a` divides `b`.
    #[inline]
    pub(super) fn divides(&self, a: &[u64], b: &[u64]) -> bool {
        self.var_field.iter().all(|&f| a[f] <= b[f])
    }

    /// Whether two monomials have no variable in common.
    pub(super) fn coprime(&self, a: &[u64], b: &[u64]) -> bool {
        self.var_field.iter().all(|&f| a[f] == 0 || b[f] == 0)
    }

    /// The sum of the exponents.
    ///
    /// # Panics
    ///
    /// Panics if it passes 64 bits.
    pub(super) fn degree(&self, a: &[u64]) -> u64 {
        self.var_field.iter().fold(0u64, |s, &f| {
            s.checked_add(a[f]).expect("the exponents overflow")
        })
    }

    /// The fields of the least common multiple of two monomials, into `out`.
    ///
    /// # Panics
    ///
    /// Panics if a field passes 64 bits.
    pub(super) fn lcm(&self, a: &[u64], b: &[u64], out: &mut Vec<u64>) {
        out.clear();
        for row in &self.rows {
            let mut s = 0u64;
            for (&w, &f) in row.iter().zip(&self.var_field) {
                if w != 0 {
                    s = w
                        .checked_mul(a[f].max(b[f]))
                        .and_then(|t| s.checked_add(t))
                        .expect("the exponents overflow");
                }
            }
            out.push(s);
        }
        out.resize(self.fields(), 0);
    }

    /// A word that tells most of the monomials that do not divide another apart: a few bits a
    /// variable, each set when the exponent reaches a threshold. If `a` divides `b`, every bit
    /// of `a`'s word is set in `b`'s.
    fn mask(&self, a: &[u64]) -> u64 {
        let n = self.var_field.len();
        if n == 0 {
            return 0;
        }
        let per = (64 / n).clamp(1, 4);
        let mut m = 0u64;
        for (i, &f) in self.var_field.iter().enumerate().take(64) {
            for t in 0..per {
                if a[f] > (t as u64) * 2 {
                    m |= 1 << (i * per + t);
                }
            }
        }
        m
    }
}

/// Every monomial of a computation, each held once: its fields, the sum of its exponents and its
/// divisibility word, found by its fields through a hash table of open addressing.
#[derive(Debug)]
pub(super) struct Table {
    pub(super) shape: Shape,
    /// The fields of a monomial.
    width: usize,
    /// The fields of the monomials, one after another.
    data: Vec<u64>,
    /// The divisibility word of each monomial.
    masks: Vec<u64>,
    /// The numbers of the monomials by the hash of their fields; `EMPTY` where there is none.
    slots: Vec<Mono>,
}

const EMPTY: Mono = Mono::MAX;

fn hash(f: &[u64]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &x in f {
        h = (h ^ x).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 29;
    }
    h
}

impl Table {
    /// An empty table of the monomials of a shape.
    pub(super) fn new(shape: Shape) -> Table {
        let width = shape.fields();
        Table {
            shape,
            width,
            data: Vec::new(),
            masks: Vec::new(),
            slots: vec![EMPTY; 1 << 10],
        }
    }

    /// The number of monomials.
    pub(super) fn len(&self) -> usize {
        self.masks.len()
    }

    /// The fields of a monomial.
    #[inline]
    pub(super) fn get(&self, m: Mono) -> &[u64] {
        let at = m as usize * self.width;
        &self.data[at..at + self.width]
    }

    /// The number of the monomial of these fields, which joins the table if it is new.
    ///
    /// # Panics
    ///
    /// Panics if the table would hold `2^32 - 1` monomials.
    pub(super) fn intern(&mut self, f: &[u64]) -> Mono {
        debug_assert_eq!(f.len(), self.width);
        let top = self.slots.len() - 1;
        let mut at = hash(f) as usize & top;
        loop {
            let m = self.slots[at];
            if m == EMPTY {
                break;
            }
            if self.get(m) == f {
                return m;
            }
            at = (at + 1) & top;
        }
        let m = Mono::try_from(self.len())
            .ok()
            .filter(|&m| m != EMPTY)
            .expect("too many monomials");
        self.data.extend_from_slice(f);
        self.masks.push(self.shape.mask(f));
        self.slots[at] = m;
        if self.len() * 2 > self.slots.len() {
            self.grow();
        }
        m
    }

    fn grow(&mut self) {
        let size = self.slots.len() * 2;
        let top = size - 1;
        let mut slots = vec![EMPTY; size];
        for m in 0..self.len() {
            let mut at = hash(self.get(m as Mono)) as usize & top;
            while slots[at] != EMPTY {
                at = (at + 1) & top;
            }
            slots[at] = m as Mono;
        }
        self.slots = slots;
    }

    /// The product of two monomials.
    ///
    /// # Panics
    ///
    /// Panics if a field passes 64 bits.
    pub(super) fn product(&mut self, a: Mono, b: Mono, buffer: &mut Vec<u64>) -> Mono {
        buffer.clear();
        let (x, y) = (self.get(a), self.get(b));
        buffer.extend(
            x.iter()
                .zip(y)
                .map(|(s, t)| s.checked_add(*t).expect("the exponents overflow")),
        );
        self.intern(buffer)
    }

    /// The quotient `a / b` of two monomials, where `b` divides `a`.
    pub(super) fn quotient(&mut self, a: Mono, b: Mono, buffer: &mut Vec<u64>) -> Mono {
        buffer.clear();
        let (x, y) = (self.get(a), self.get(b));
        buffer.extend(x.iter().zip(y).map(|(s, t)| s - t));
        self.intern(buffer)
    }

    /// The least common multiple of two monomials.
    pub(super) fn lcm(&mut self, a: Mono, b: Mono, buffer: &mut Vec<u64>) -> Mono {
        let mut out = core::mem::take(buffer);
        self.shape.lcm(self.get(a), self.get(b), &mut out);
        let m = self.intern(&out);
        *buffer = out;
        m
    }

    /// Whether the monomial `a` divides `b`.
    #[inline]
    pub(super) fn divides(&self, a: Mono, b: Mono) -> bool {
        self.masks[a as usize] & !self.masks[b as usize] == 0
            && self.shape.divides(self.get(a), self.get(b))
    }

    /// Whether two monomials have no variable in common.
    pub(super) fn coprime(&self, a: Mono, b: Mono) -> bool {
        self.shape.coprime(self.get(a), self.get(b))
    }

    /// How two monomials compare.
    #[inline]
    pub(super) fn compare(&self, a: Mono, b: Mono) -> Ordering {
        self.shape.compare(self.get(a), self.get(b))
    }

    /// The sum of the exponents of a monomial.
    pub(super) fn degree(&self, m: Mono) -> u64 {
        self.shape.degree(self.get(m))
    }

    /// Whether the monomial is 1.
    pub(super) fn is_one(&self, m: Mono) -> bool {
        self.get(m).iter().all(|&x| x == 0)
    }
}
