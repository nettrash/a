//! The resultant by the subresultant chain on limbs, for the regular chain: every remainder one
//! degree below its divisor.
//!
//! The coefficients of the three polynomials a step holds lie in the slots of one vector, each a
//! magnitude and a sign, of a width that Hadamard's bound fixes; a step forms each coefficient of
//! the pseudo-remainder as a sum of three products and divides it by the factor the chain knows,
//! in working vectors kept from step to step. A chain with a defective step is left to the chain
//! on numbers, with Lazard's powering.

use super::super::zz::Int;
use crate::math::numbers::{Number, from_limbs, nat, push_limbs};

/// The slots.
struct Rows {
    /// The limbs: slot `k` at `k·w`.
    buf: Vec<u64>,
    /// The width of a slot.
    w: usize,
    /// The coefficients a row has room for.
    n: usize,
    /// The limbs each slot holds, without zeros at the top.
    len: Vec<usize>,
    /// The signs (never set for 0).
    neg: Vec<bool>,
}

impl Rows {
    /// The magnitude and the sign of the coefficient `i` of the row `r`.
    #[inline]
    fn get(&self, r: usize, i: usize) -> (&[u64], bool) {
        let k = r * self.n + i;
        (&self.buf[k * self.w..k * self.w + self.len[k]], self.neg[k])
    }

    /// Writes the coefficient `i` of the row `r`: `x` without zeros at the top.
    #[inline]
    fn set(&mut self, r: usize, i: usize, x: &[u64], neg: bool) {
        let k = r * self.n + i;
        self.buf[k * self.w..k * self.w + x.len()].copy_from_slice(x);
        self.len[k] = x.len();
        self.neg[k] = neg && !x.is_empty();
    }

    /// The degree of the row `r` among its first `count` coefficients.
    fn degree(&self, r: usize, count: usize) -> Option<usize> {
        (0..count).rev().find(|&i| self.len[r * self.n + i] != 0)
    }
}

/// The working vectors.
struct Work {
    /// A sum of products.
    acc: Int,
    /// A product and a quotient.
    t: Vec<u64>,
    q: Vec<u64>,
    /// The working memory of the products.
    s: Vec<u64>,
    /// The three multipliers of a step, with their signs.
    m: [(Vec<u64>, bool); 3],
}

impl Work {
    /// The vectors with room for `limbs` limbs each, so that none grows on the way.
    fn new(limbs: usize) -> Work {
        let v = || Vec::with_capacity(limbs);
        Work {
            acc: Int { neg: false, m: v() },
            t: v(),
            q: v(),
            s: Vec::with_capacity(4 * limbs),
            m: [(v(), false), (v(), false), (v(), false)],
        }
    }

    /// `acc += ±x·y`, the sign negative when `neg`.
    #[inline]
    fn addmul(&mut self, x: &[u64], y: &[u64], neg: bool) {
        if x.is_empty() || y.is_empty() {
            return;
        }
        nat::mul_into(&mut self.t, x, y, &mut self.s);
        while self.t.last() == Some(&0) {
            self.t.pop();
        }
        self.acc.add_signed(&self.t, neg);
    }

    /// Empties `acc`.
    #[inline]
    fn clear(&mut self) {
        self.acc.m.clear();
        self.acc.neg = false;
    }
}

/// The factor a step divides by, ready for exact divisions from the low end.
struct Factor {
    /// The odd part of the magnitude.
    odd: Vec<u64>,
    /// The power of two taken out.
    shift: u32,
    /// The inverse of the lowest limb of the odd part modulo `2^64`.
    inv: u64,
    /// Whether the factor is negative.
    neg: bool,
}

impl Factor {
    /// Takes the magnitude `f` (not zero, without zeros at the top) with its sign.
    fn set(&mut self, f: &[u64], neg: bool) {
        let low = f.iter().position(|&l| l != 0).expect("not zero");
        self.shift = 64 * low as u32 + f[low].trailing_zeros();
        self.odd.clear();
        self.odd.extend_from_slice(f);
        shift_right(&mut self.odd, self.shift);
        self.inv = nat::binvert(self.odd[0]);
        self.neg = neg;
    }

    /// `q = x / f` for a multiple `x` of the factor, not zero; `x` is used up.
    #[inline]
    fn divide(&self, x: &mut Vec<u64>, q: &mut Vec<u64>) {
        shift_right(x, self.shift);
        let qn = x.len() + 1 - self.odd.len();
        nat::bdiv_into(q, qn, x, &self.odd, self.inv);
        while q.last() == Some(&0) {
            q.pop();
        }
    }
}

/// `x >>= k` for `x` without zeros at the top, which it stays without.
#[inline]
fn shift_right(x: &mut Vec<u64>, k: u32) {
    let (limbs, bits) = ((k / 64) as usize, k % 64);
    if limbs > 0 {
        x.drain(..limbs.min(x.len()));
    }
    if bits > 0 {
        let n = x.len();
        for i in 0..n {
            let next = if i + 1 < n { x[i + 1] } else { 0 };
            x[i] = x[i] >> bits | next << (64 - bits);
        }
    }
    while x.last() == Some(&0) {
        x.pop();
    }
}

/// The coefficients of the row `to`, `count` of them, of the pseudo-remainder of the row `a` of
/// the degree `d` by the row `b` of the degree `e`, `d - e` one or zero, as
/// `lc(-b)^(d-e+1)·a mod b`, divided exactly by `f` when there is one (not zero).
///
/// For `d = e + 1`, with `l = lc(b)`: `l²·aᵢ - l·a_d·bᵢ₋₁ - c·bᵢ`, `c = l·a_e - a_d·b_(e-1)` the
/// leading coefficient after the first of the two eliminations; for `d = e`, `-(l·aᵢ - a_d·bᵢ)`.
fn step(
    rows: &mut Rows,
    w: &mut Work,
    (a, d): (usize, usize),
    (b, e): (usize, usize),
    to: usize,
    f: Option<&Factor>,
) {
    {
        let (l, ln) = rows.get(b, e);
        let (t, tn) = rows.get(a, d);
        for x in &mut w.m {
            x.0.clear();
            x.1 = false;
        }
        if d == e {
            w.m[0].0.extend_from_slice(l);
            w.m[0].1 = !ln;
            w.m[2].0.extend_from_slice(t);
            w.m[2].1 = !tn;
        } else {
            nat::mul_into(&mut w.m[0].0, l, l, &mut w.s);
            nat::mul_into(&mut w.m[1].0, l, t, &mut w.s);
            w.m[1].1 = ln != tn;
            w.clear();
            let (x, xn) = rows.get(a, e);
            w.addmul(l, x, ln != xn);
            if e > 0 {
                let (y, yn) = rows.get(b, e - 1);
                w.addmul(t, y, tn == yn);
            }
            let Work { acc, m, .. } = &mut *w;
            m[2].0.extend_from_slice(&acc.m);
            m[2].1 = acc.neg;
        }
        for x in &mut w.m {
            while x.0.last() == Some(&0) {
                x.0.pop();
            }
        }
    }
    // The multipliers leave the working vectors for the sums, and come back.
    let m = core::mem::take(&mut w.m);
    for i in 0..e {
        w.clear();
        let (x, xn) = rows.get(a, i);
        w.addmul(&m[0].0, x, m[0].1 != xn);
        if d > e && i > 0 {
            let (y, yn) = rows.get(b, i - 1);
            w.addmul(&m[1].0, y, m[1].1 == yn);
        }
        let (y, yn) = rows.get(b, i);
        w.addmul(&m[2].0, y, m[2].1 == yn);
        match f {
            Some(f) if !w.acc.m.is_empty() => {
                f.divide(&mut w.acc.m, &mut w.q);
                rows.set(to, i, &w.q, w.acc.neg != f.neg);
            }
            _ => rows.set(to, i, &w.acc.m, w.acc.neg),
        }
    }
    w.m = m;
}

/// The resultant of `p` and `q`, `deg p ≥ deg q ≥ 1`, when the chain is regular: `deg p - deg q`
/// at most one and every remainder one degree below its divisor, or zero. `None` otherwise.
pub(super) fn resultant(p: &[Number], q: &[Number]) -> Option<Number> {
    let (dp, dq) = (p.len() - 1, q.len() - 1);
    if dp - dq > 1 || dp > 255 {
        return None;
    }
    // Every subresultant's coefficients are minors of Sylvester's matrix: below Hadamard's
    // bound h, with the norms at most 16 times the largest coefficient here, and the slots hold
    // nothing else; a pseudo-remainder before its division is below 4h³, in the working vectors.
    let bits = |c: &[Number]| c.iter().map(Number::bits).max().unwrap_or(0) as usize + 4;
    let h = dq * bits(p) + dp * bits(q);
    let width = h / 64 + 2;
    let n = dp + 1;
    let mut rows = Rows {
        buf: vec![0; 3 * n * width],
        w: width,
        n,
        len: vec![0; 3 * n],
        neg: vec![false; 3 * n],
    };
    let mut w = Work::new(3 * width + 2);
    for (r, c) in [p, q].into_iter().enumerate() {
        for (i, x) in c.iter().enumerate() {
            w.t.clear();
            push_limbs(x, &mut w.t);
            rows.set(r, i, &w.t, x.is_negative());
        }
    }
    let order = p[0].byte_order();
    // s = lc(q)^(deg p - deg q).
    let mut s: (Vec<u64>, bool) = if dp == dq {
        (vec![1], false)
    } else {
        let (l, neg) = rows.get(1, dq);
        (l.to_vec(), neg)
    };
    let (mut a, mut b, mut free) = (1, 2, 0);
    step(&mut rows, &mut w, (0, dp), (1, dq), 2, None);
    let mut d = dq;
    let mut f = Vec::with_capacity(2 * width);
    let mut factor = Factor {
        odd: Vec::with_capacity(2 * width),
        shift: 0,
        inv: 0,
        neg: false,
    };
    loop {
        let Some(e) = rows.degree(b, d) else {
            return Some(Number::new_from_u8(0, order));
        };
        if d - e != 1 {
            return None;
        }
        if e == 0 {
            let (x, neg) = rows.get(b, 0);
            let r = from_limbs(x, order);
            return Some(if neg { -r } else { r });
        }
        // The factor the chain knows: s·lc(a).
        let (l, ln) = rows.get(a, d);
        nat::mul_into(&mut f, &s.0, l, &mut w.s);
        while f.last() == Some(&0) {
            f.pop();
        }
        factor.set(&f, s.1 != ln);
        step(&mut rows, &mut w, (a, d), (b, e), free, Some(&factor));
        let (l, ln) = rows.get(b, e);
        s.0.clear();
        s.0.extend_from_slice(l);
        s.1 = ln;
        (a, b, free) = (b, free, a);
        d = e;
    }
}
