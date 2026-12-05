//! The working form of a polynomial for the reductions of a basis: the keys of its terms as
//! fields of a whole word each, so that a product of monomials is a sum of words and a monomial
//! divides another where every field is at most the other's.
//!
//! These are the plain primitives: a difference of two multiples by merging, and a reduction that
//! makes one such difference a step.

use super::Field;
use crate::math::mpoly::MPolynomial;
use crate::math::mpoly::ring::Ring;
use crate::math::mpoly::terms::compare;
use core::cmp::Ordering;

/// A polynomial at work: the keys of `stride` words a term, the leading term first, the
/// coefficients, and the sugar (the degree the polynomial would have had, had its inputs been
/// homogeneous).
#[derive(Clone, Debug)]
pub(crate) struct Work<T> {
    pub(crate) keys: Vec<u64>,
    pub(crate) coeffs: Vec<T>,
    pub(crate) sugar: u64,
}

impl<T> Work<T> {
    pub(crate) fn len(&self) -> usize {
        self.coeffs.len()
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }
}

/// What a reduction does with the terms after the leading one of the remainder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tail {
    /// Nothing: the reduction ends at a leading term that no reducer divides.
    Kept,
    /// It reduces them by the reducers whose leading coefficients are short, which keeps the
    /// integers of a basis at work over the rationals from growing with those of its longest
    /// elements.
    Short,
    /// It reduces every one of them.
    Full,
}

/// The ring of the work: the stride of a key and the mask of its comparison.
pub(crate) struct Env<'a, T: Field> {
    pub(crate) ring: &'a Ring<T>,
    /// The words of a key: one a field.
    pub(crate) stride: usize,
    mask: Vec<u64>,
}

impl<'a, T: Field> Env<'a, T> {
    pub(crate) fn new(ring: &'a Ring<T>) -> Env<'a, T> {
        Env {
            ring,
            stride: ring.words(64),
            mask: ring.mask(64),
        }
    }

    /// The key of the term `i` of `p`.
    pub(crate) fn key<'p>(&self, p: &'p Work<T>, i: usize) -> &'p [u64] {
        &p.keys[i * self.stride..(i + 1) * self.stride]
    }

    /// The leading key of `p`, which is not 0.
    pub(crate) fn lead<'p>(&self, p: &'p Work<T>) -> &'p [u64] {
        self.key(p, 0)
    }

    /// The working form of `p`, with its total degree as the sugar.
    pub(crate) fn import(&self, p: &MPolynomial<T>) -> Work<T> {
        self.ring.same(p.ring());
        let mut keys = Vec::with_capacity(p.len() * self.stride);
        for i in 0..p.len() {
            keys.extend(p.fields(i));
        }
        let mut w = Work {
            keys,
            coeffs: p.coeffs.clone(),
            sugar: 0,
        };
        w.sugar = (0..w.len())
            .map(|i| self.degree(self.key(&w, i)))
            .max()
            .unwrap_or(0);
        w
    }

    /// The polynomial of a working form.
    pub(crate) fn export(&self, p: &Work<T>) -> MPolynomial<T> {
        let terms = (0..p.len())
            .map(|i| (self.key(p, i).to_vec(), p.coeffs[i].clone()))
            .collect();
        MPolynomial::from_fields(self.ring, terms)
    }

    /// The total degree of the monomial of a key.
    pub(crate) fn degree(&self, key: &[u64]) -> u64 {
        self.ring
            .d
            .var_field
            .iter()
            .fold(0u64, |s, &j| s.saturating_add(key[j]))
    }

    /// Whether the monomial of `a` divides that of `b`.
    pub(crate) fn divides(&self, a: &[u64], b: &[u64]) -> bool {
        a.iter().zip(b).all(|(x, y)| x <= y)
    }

    /// Whether the monomials share no variable.
    pub(crate) fn coprime(&self, a: &[u64], b: &[u64]) -> bool {
        self.ring
            .d
            .var_field
            .iter()
            .all(|&j| a[j] == 0 || b[j] == 0)
    }

    /// The key of the least common multiple.
    pub(crate) fn lcm(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let e: Vec<u64> = self
            .ring
            .d
            .var_field
            .iter()
            .map(|&j| a[j].max(b[j]))
            .collect();
        self.ring.fields(&e)
    }

    /// How two monomials compare: `Greater` for the greater.
    pub(crate) fn compare(&self, a: &[u64], b: &[u64]) -> Ordering {
        compare(a, b, &self.mask)
    }

    /// `u·m·p − v·n·q` of the terms of `p` from `from_p` on and those of `q` from `from_q`
    /// on, where `m` and `n` are the keys of monomials (`None` for 1), by merging. The sugar is
    /// not set.
    ///
    /// # Panics
    ///
    /// Panics if an exponent passes 64 bits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine(
        &self,
        u: &T,
        m: Option<&[u64]>,
        p: &Work<T>,
        from_p: usize,
        v: &T,
        n: &[u64],
        q: &Work<T>,
        from_q: usize,
    ) -> Work<T> {
        let ctx = self.ring.ctx();
        let s = self.stride;
        let (unit, minus) = (u.is_one(), T::neg(ctx, v));
        let shifted = |key: &[u64], by: &[u64], out: &mut [u64]| {
            for ((o, x), y) in out.iter_mut().zip(key).zip(by) {
                *o = x.checked_add(*y).expect("the exponents overflow");
            }
        };
        let left = |i: usize, out: &mut [u64]| match m {
            Some(m) => shifted(self.key(p, i), m, out),
            None => out.copy_from_slice(self.key(p, i)),
        };
        let scaled = |c: &T| if unit { c.clone() } else { T::mul(ctx, u, c) };
        let room = p.len() - from_p + q.len() - from_q;
        let mut keys = Vec::with_capacity(room * s);
        let mut coeffs = Vec::with_capacity(room);
        let (mut i, mut j) = (from_p, from_q);
        let (mut a, mut b) = (vec![0u64; s], vec![0u64; s]);
        let (mut have_a, mut have_b) = (false, false);
        loop {
            if !have_a && i < p.len() {
                left(i, &mut a);
                have_a = true;
            }
            if !have_b && j < q.len() {
                shifted(self.key(q, j), n, &mut b);
                have_b = true;
            }
            let order = match (have_a, have_b) {
                (false, false) => break,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (true, true) => self.compare(&a, &b),
            };
            match order {
                Ordering::Greater => {
                    keys.extend_from_slice(&a);
                    coeffs.push(scaled(&p.coeffs[i]));
                    i += 1;
                    have_a = false;
                }
                Ordering::Less => {
                    keys.extend_from_slice(&b);
                    coeffs.push(T::mul(ctx, &minus, &q.coeffs[j]));
                    j += 1;
                    have_b = false;
                }
                Ordering::Equal => {
                    let c = T::add(
                        ctx,
                        &scaled(&p.coeffs[i]),
                        &T::mul(ctx, &minus, &q.coeffs[j]),
                    );
                    if !c.is_zero() {
                        keys.extend_from_slice(&a);
                        coeffs.push(c);
                    }
                    i += 1;
                    j += 1;
                    have_a = false;
                    have_b = false;
                }
            }
        }
        Work {
            keys,
            coeffs,
            sugar: 0,
        }
    }

    /// The remainder of `p` by the `reducers`, none of them 0, times a factor that is not 0, and
    /// that factor: each step takes the leading term that is left away with the first reducer
    /// whose leading monomial divides it, without a division where the coefficients are
    /// integers. No reducer's leading monomial divides the leading term of the remainder; what
    /// is done with the terms after it, `tail` says.
    pub(crate) fn reduce(&self, p: Work<T>, reducers: &[&Work<T>], tail: Tail) -> (Work<T>, T) {
        let ctx = self.ring.ctx();
        let s = self.stride;
        let mut sugar = p.sugar;
        let mut factor = T::one(ctx);
        let mut pending = T::one(ctx);
        let mut done_keys: Vec<u64> = Vec::new();
        let mut done: Vec<T> = Vec::new();
        let mut rest = p;
        let mut at = 0;
        while at < rest.len() {
            let key = self.key(&rest, at);
            let in_tail = !done.is_empty();
            let found = reducers
                .iter()
                .find(|g| {
                    self.divides(self.lead(g), key)
                        && !(in_tail && tail == Tail::Short && T::long(&g.coeffs[0]))
                })
                .copied();
            let Some(g) = found else {
                if tail == Tail::Kept {
                    break;
                }
                done_keys.extend_from_slice(key);
                done.push(rest.coeffs[at].clone());
                at += 1;
                continue;
            };
            let m: Vec<u64> = key.iter().zip(self.lead(g)).map(|(x, y)| x - y).collect();
            let (u, v) = T::cross(ctx, &rest.coeffs[at], &g.coeffs[0]);
            sugar = sugar.max(g.sugar.saturating_add(self.degree(&m)));
            rest = self.combine(&u, None, &rest, at + 1, &v, &m, g, 1);
            at = 0;
            if !u.is_one() {
                for c in &mut done {
                    *c = T::mul(ctx, c, &u);
                }
                factor = T::mul(ctx, &factor, &u);
                // The integers of a reduction without divisions grow by a factor a step, most
                // of which is common to them all: it is taken out when it has grown long.
                pending = T::mul(ctx, &pending, &u);
                if T::long(&pending) {
                    pending = T::one(ctx);
                    let common = T::primitive(ctx, &mut done, &mut rest.coeffs);
                    if !common.is_one() {
                        factor = T::div(ctx, &factor, &common).expect("a field");
                    }
                }
            }
        }
        done_keys.extend_from_slice(&rest.keys[at * s..]);
        done.extend_from_slice(&rest.coeffs[at..]);
        (
            Work {
                keys: done_keys,
                coeffs: done,
                sugar,
            },
            factor,
        )
    }

    /// Makes `p` the working multiple of itself: primitive with integer coefficients and a
    /// positive leading one over the rationals, monic over a prime field.
    pub(crate) fn canonical(&self, p: &mut Work<T>) {
        if !p.is_zero() {
            T::canonical(self.ring.ctx(), &mut p.coeffs);
        }
    }

    /// Makes `p` monic.
    pub(crate) fn monic(&self, p: &mut Work<T>) {
        let ctx = self.ring.ctx();
        if p.is_zero() || p.coeffs[0].is_one() {
            return;
        }
        let lead = p.coeffs[0].clone();
        for c in &mut p.coeffs {
            *c = T::div(ctx, c, &lead).expect("a field");
        }
    }

    /// Whether `p` is a constant that is not 0.
    pub(crate) fn is_unit(&self, p: &Work<T>) -> bool {
        p.len() == 1 && self.lead(p).iter().all(|&x| x == 0)
    }
}
