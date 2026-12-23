//! Residues modulo a word and the kernels of the greatest common divisors on polynomials of word
//! coefficients: remainders that reduce once a coefficient for two rows of the division (by the
//! reciprocal, or in Montgomery's form, or as pseudo-remainders without inverses), Euclid's
//! algorithm with the product of the quotient matrices; the products are the arithmetic area's.
//!
//! A polynomial is a vector of its coefficients, each below `n`, the constant first, without
//! zeros at the top, as [`ModPolynomial`](super::super::ModPolynomial) holds those of a modulus
//! below `2^64`.

use super::super::arith::nmod::WordMod;
use super::super::arith::wmul;
use super::hgcd::Mat;
use crate::math::numbers::nat::{self, div_2by1, invert_limb};
use core::hint::select_unpredictable;

/// The modulus `n ≥ 1`, prepared for remainders by it: shifted so that its top bit is set, with
/// its reciprocal (Möller and Granlund), and the shift.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nmod {
    /// `n`.
    pub(crate) n: u64,
    /// `n << s`, its top bit set.
    d: u64,
    /// The reciprocal of `d`.
    v: u64,
    /// The leading zeros of `n`.
    s: u32,
}

impl Nmod {
    /// The modulus `n ≥ 1`.
    #[inline]
    pub(crate) fn new(n: u64) -> Nmod {
        debug_assert!(n >= 1);
        let s = n.leading_zeros();
        let d = n << s;
        Nmod {
            n,
            d,
            v: invert_limb(d),
            s,
        }
    }

    /// Whether two products of residues and a residue sum to below `n·2^64`, as the kernels that
    /// reduce once for two rows need: `n < 2^63`.
    #[inline(always)]
    pub(crate) fn two_rows(&self) -> bool {
        self.s >= 1
    }

    /// `(hi·2^64 + lo) mod n` for `hi < n`.
    #[inline(always)]
    pub(crate) fn red2(&self, hi: u64, lo: u64) -> u64 {
        debug_assert!(hi < self.n);
        if self.s == 0 {
            div_2by1(hi, lo, self.d, self.v).1
        } else {
            let u1 = (hi << self.s) | (lo >> (64 - self.s));
            div_2by1(u1, lo << self.s, self.d, self.v).1 >> self.s
        }
    }

    /// `x mod n` for `x < n·2^64`.
    #[inline(always)]
    pub(crate) fn red(&self, x: u128) -> u64 {
        self.red2((x >> 64) as u64, x as u64)
    }

    /// `x mod n` for any word.
    #[inline(always)]
    pub(crate) fn red1(&self, x: u64) -> u64 {
        if x < self.n { x } else { self.red2(0, x) }
    }

    /// `(t2·2^128 + t1·2^64 + t0) mod n`.
    #[inline(always)]
    pub(crate) fn red3(&self, t2: u64, t1: u64, t0: u64) -> u64 {
        let r = self.red1(t2);
        let r = self.red2(r, t1);
        self.red2(r, t0)
    }

    /// `a·b mod n` for residues.
    #[inline(always)]
    pub(crate) fn mul(&self, a: u64, b: u64) -> u64 {
        self.red(u128::from(a) * u128::from(b))
    }

    /// `a + b mod n` for residues.
    #[inline(always)]
    pub(crate) fn add(&self, a: u64, b: u64) -> u64 {
        let (s, c) = a.overflowing_add(b);
        select_unpredictable(c | (s >= self.n), s.wrapping_sub(self.n), s)
    }

    /// `a - b mod n` for residues.
    #[inline(always)]
    pub(crate) fn sub(&self, a: u64, b: u64) -> u64 {
        let (s, b) = a.overflowing_sub(b);
        select_unpredictable(b, s.wrapping_add(self.n), s)
    }

    /// `-a mod n` for a residue.
    #[inline(always)]
    pub(crate) fn neg(&self, a: u64) -> u64 {
        if a == 0 { 0 } else { self.n - a }
    }

    /// The inverse of the residue `a`, `None` when it is not a unit.
    #[inline]
    pub(crate) fn inv(&self, a: u64) -> Option<u64> {
        nat::inverse_word(a, self.n)
    }

    /// The inverse of the residue `a`, which the division needs.
    ///
    /// # Panics
    ///
    /// Panics if `a` is not a unit.
    #[inline]
    #[track_caller]
    pub(crate) fn inv_lead(&self, a: u64) -> u64 {
        self.inv(a)
            .expect("the leading coefficient is not a unit modulo n")
    }

    /// `aᵉ mod n`.
    pub(crate) fn pow(&self, a: u64, mut e: u64) -> u64 {
        let mut r = self.red1(1);
        let mut b = a;
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(r, b);
            }
            e >>= 1;
            if e > 0 {
                b = self.mul(b, b);
            }
        }
        r
    }
}

/// Drops the zeros at the top of `a`.
#[inline]
pub(crate) fn trim(a: &mut Vec<u64>) {
    while a.last() == Some(&0) {
        a.pop();
    }
}

/// `r = r mod b` in place, for `b` not empty with the inverse `binv` of its leading coefficient:
/// the division from the top, two coefficients of the quotient at a time with one reduction a
/// coefficient for both rows when `n < 2^63`, one at a time otherwise; `r` trimmed below the length
/// of `b`. With `q`, the quotient's coefficients as well, at their places (`q` as long as `r` is
/// longer than `b`, by one).
pub(crate) fn divrem_in(
    m: &Nmod,
    r: &mut Vec<u64>,
    b: &[u64],
    binv: u64,
    mut q: Option<&mut [u64]>,
) {
    let lb = b.len();
    debug_assert!(lb >= 1);
    if r.len() < lb {
        trim(r);
        return;
    }
    let n = m.n;
    let mut i = r.len() - 1;
    let two = m.two_rows() && lb >= 2;
    // `i` is the top coefficient still to clear, at or above `lb - 1`.
    loop {
        if two && i >= lb {
            // Two rows: the quotient's coefficients at `i` and `i - 1` (of `x^(i - lb + 1)` and
            // `x^(i - lb)`), then the coefficients `i - lb ..= i - 2` reduced once each.
            let q1 = m.mul(r[i], binv);
            let t = m.sub(r[i - 1], m.mul(q1, b[lb - 2]));
            let q0 = m.mul(t, binv);
            let (nq1, nq0) = (u128::from(n - q1), u128::from(n - q0));
            let base = i - lb;
            let w = &mut r[base..i - 1];
            // Position `base + j`: row q0 brings b[j], row q1 b[j - 1].
            w[0] = m.red(u128::from(w[0]) + nq0 * u128::from(b[0]));
            for j in 1..lb - 1 {
                let s = u128::from(w[j]) + nq0 * u128::from(b[j]) + nq1 * u128::from(b[j - 1]);
                w[j] = m.red(s);
            }
            if let Some(q) = q.as_deref_mut() {
                q[i - lb + 1] = q1;
                q[i - lb] = q0;
            }
            r[i] = 0;
            r[i - 1] = 0;
            if i < lb + 1 {
                break;
            }
            i -= 2;
            if i < lb - 1 {
                break;
            }
        } else {
            let q1 = m.mul(r[i], binv);
            let nq = u128::from(n - q1);
            let base = i + 1 - lb;
            for (x, &y) in r[base..i].iter_mut().zip(b) {
                *x = m.red(u128::from(*x) + nq * u128::from(y));
            }
            if let Some(q) = q.as_deref_mut() {
                q[base] = q1;
            }
            r[i] = 0;
            if i < lb {
                break;
            }
            i -= 1;
        }
    }
    r.truncate(lb - 1);
    trim(r);
}

/// The quotient and the remainder of `a` by `b`, not empty, its leading coefficient a unit.
pub(crate) fn divrem(m: &Nmod, a: &[u64], b: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut r = a.to_vec();
    if a.len() < b.len() {
        return (Vec::new(), r);
    }
    let binv = m.inv_lead(b[b.len() - 1]);
    let mut q = vec![0u64; a.len() - b.len() + 1];
    divrem_in(m, &mut r, b, binv, Some(&mut q));
    trim(&mut q);
    (q, r)
}

/// `a + b`.
pub(crate) fn add(m: &Nmod, a: &[u64], b: &[u64]) -> Vec<u64> {
    let (l, s) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut r = l.to_vec();
    for (x, &y) in r.iter_mut().zip(s) {
        *x = m.add(*x, y);
    }
    trim(&mut r);
    r
}

/// `a - b`.
pub(crate) fn sub(m: &Nmod, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut r = a.to_vec();
    if r.len() < b.len() {
        r.resize(b.len(), 0);
    }
    for (x, &y) in r.iter_mut().zip(b) {
        *x = m.sub(*x, y);
    }
    trim(&mut r);
    r
}

/// The product `a·b`, trimmed, by the arithmetic area's word products (schoolbook, Kronecker
/// substitution or the number-theoretic transforms, by the lengths).
pub(crate) fn mul(w: &WordMod, a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut r = if core::ptr::eq(a, b) {
        wmul::sqr(a, w)
    } else {
        wmul::mul(a, b, w)
    };
    trim(&mut r);
    r
}

/// Montgomery's form modulo the odd `n`: `x` held as `x·2^64 mod n`, and products reduced by
/// REDC, two multiplications.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mont {
    /// `n`, odd.
    pub(crate) n: u64,
    /// `n⁻¹ mod 2^64`.
    ninv: u64,
    /// `2^128 mod n`.
    r2: u64,
}

impl Mont {
    /// The form modulo the odd `n` of `m`.
    pub(crate) fn new(m: &Nmod) -> Mont {
        debug_assert!(m.n & 1 == 1);
        let r = m.red2(1, 0);
        Mont {
            n: m.n,
            ninv: nat::binvert(m.n),
            r2: m.mul(r, r),
        }
    }

    /// `(hi·2^64 + lo)·2^-64 mod n`, for `hi < n`, in `0..n`.
    #[inline(always)]
    pub(crate) fn redc(&self, hi: u64, lo: u64) -> u64 {
        let q = lo.wrapping_mul(self.ninv);
        let t = ((u128::from(q) * u128::from(self.n)) >> 64) as u64;
        let (r, b) = hi.overflowing_sub(t);
        // The borrow is as good as a coin's toss: said so, or x86_64 gets a branch for it in the
        // loops over coefficients, mispredicted every other time on coefficients not seen before.
        select_unpredictable(b, r.wrapping_add(self.n), r)
    }

    /// `a·b·2^-64 mod n`.
    #[inline(always)]
    pub(crate) fn mul(&self, a: u64, b: u64) -> u64 {
        let p = u128::from(a) * u128::from(b);
        self.redc((p >> 64) as u64, p as u64)
    }

    /// The form of the residue `x`.
    #[inline(always)]
    pub(crate) fn to(&self, x: u64) -> u64 {
        self.mul(x, self.r2)
    }

    /// The residue of the form `x`.
    #[inline(always)]
    pub(crate) fn from(&self, x: u64) -> u64 {
        self.redc(0, x)
    }

    /// `a - b mod n`.
    #[inline(always)]
    pub(crate) fn sub(&self, a: u64, b: u64) -> u64 {
        let (s, c) = a.overflowing_sub(b);
        select_unpredictable(c, s.wrapping_add(self.n), s)
    }
}

/// `r = r mod b` in place in Montgomery's form, `binv` the form of the inverse of `b`'s leading
/// coefficient: two coefficients of the quotient at a time, the two products of a coefficient
/// summed and reduced by one REDC, for `n < 2^63`; one at a time otherwise.
fn rem_mont(mo: &Mont, r: &mut Vec<u64>, b: &[u64], binv: u64, mut qo: Option<&mut Vec<u64>>) {
    let lb = b.len();
    if let Some(q) = qo.as_deref_mut() {
        q.clear();
        q.resize((r.len() + 1).saturating_sub(lb), 0);
    }
    if r.len() < lb {
        trim(r);
        return;
    }
    let two = mo.n < (1 << 63) && lb >= 2;
    let mut i = r.len() - 1;
    loop {
        if two && i >= lb {
            let q1 = mo.mul(r[i], binv);
            let t = mo.sub(r[i - 1], mo.mul(q1, b[lb - 2]));
            let q0 = mo.mul(t, binv);
            let base = i - lb;
            let w = &mut r[base..i - 1];
            w[0] = mo.sub(w[0], mo.mul(q0, b[0]));
            for ((x, &b1), &b0) in w[1..].iter_mut().zip(&b[..lb - 2]).zip(&b[1..lb - 1]) {
                let s = u128::from(q1) * u128::from(b1) + u128::from(q0) * u128::from(b0);
                *x = mo.sub(*x, mo.redc((s >> 64) as u64, s as u64));
            }
            if let Some(q) = qo.as_deref_mut() {
                q[i - lb + 1] = q1;
                q[i - lb] = q0;
            }
            r[i] = 0;
            r[i - 1] = 0;
            if i < lb + 1 {
                break;
            }
            i -= 2;
        } else {
            let q = mo.mul(r[i], binv);
            let base = i + 1 - lb;
            for (x, &y) in r[base..i].iter_mut().zip(b) {
                *x = mo.sub(*x, mo.mul(q, y));
            }
            if let Some(qv) = qo.as_deref_mut() {
                qv[base] = q;
            }
            r[i] = 0;
            if i < lb {
                break;
            }
            i -= 1;
        }
    }
    r.truncate(lb - 1);
    trim(r);
}

/// The last non-zero remainder of Euclid's algorithm on `a` and `b`, not made monic; with `rec`,
/// the degree (plus `shift`) and the leading coefficient of each divisor, in order, stopping at a
/// constant one. For an odd modulus in Montgomery's form, converted on the way in and out.
pub(crate) fn euclid(
    m: &Nmod,
    mut a: Vec<u64>,
    mut b: Vec<u64>,
    mut rec: Option<&mut Vec<(usize, u64)>>,
    shift: usize,
) -> Vec<u64> {
    if m.n & 1 == 1 && m.n > 1 {
        return euclid_mont(m, a, b, rec, shift);
    }
    while !b.is_empty() {
        let l = b[b.len() - 1];
        if let Some(rec) = rec.as_deref_mut() {
            rec.push((b.len() - 1 + shift, l));
            if b.len() == 1 {
                return b;
            }
        }
        let binv = m.inv_lead(l);
        divrem_in(m, &mut a, &b, binv, None);
        core::mem::swap(&mut a, &mut b);
    }
    a
}

/// Below this length of the divisor a step of [`euclid_mont`] with a quotient of one or two
/// coefficients is taken without the inverse of the leading coefficient, as a pseudo-remainder:
/// the inverse costs about as much as a pass over 500 coefficients.
pub(crate) const FRACTION_FREE: usize = 600;

/// Euclid's algorithm in Montgomery's form for the odd `n`, see [`euclid`]. The steps whose
/// quotient has one or two coefficients and whose divisor is short (below [`FRACTION_FREE`]) take
/// the pseudo-remainder `lc(b)^(δ+1)·a - q·b` instead, three products a coefficient summed and
/// reduced by one REDC (the sum's carries kept for `n ≥ 2^62`), and no inverse; each remainder is then the true one times
/// a known factor, `c_(i+1) = λᵢ c_(i-1)`, and the leading coefficients recorded are divided by
/// those factors at the end, all inverted at once (Montgomery's trick), which also checks that
/// every leading coefficient was a unit.
fn euclid_mont(
    m: &Nmod,
    mut a: Vec<u64>,
    mut b: Vec<u64>,
    rec: Option<&mut Vec<(usize, u64)>>,
    shift: usize,
) -> Vec<u64> {
    let mo = Mont::new(m);
    for x in a.iter_mut().chain(b.iter_mut()) {
        *x = mo.to(*x);
    }
    let one = mo.to(m.red1(1));
    let wide = m.n >= (1 << 62);
    // The factors of a and b over the true remainders, and the record in the form: (degree, the
    // leading coefficient held, its factor, the product of the factors before it). Room for
    // every divisor at once: on short polynomials the allocations cost more than the steps.
    let (mut ca, mut cb) = (one, one);
    let mut held: Vec<(usize, u64, u64, u64)> =
        Vec::with_capacity(if rec.is_some() { b.len() } else { 0 });
    let mut acc = one;
    // The product of the leading coefficients the steps did not invert, to check they are units.
    let mut units = one;
    while !b.is_empty() {
        let lb = b.len();
        let l = b[lb - 1];
        if rec.is_some() {
            held.push((lb - 1 + shift, l, cb, acc));
            acc = mo.mul(acc, cb);
            if lb == 1 {
                a = b;
                break;
            }
        }
        let delta = a.len().wrapping_sub(lb);
        if (2..FRACTION_FREE).contains(&lb) && (delta == 0 || delta == 1) && a.len() >= lb {
            let (lam, _) = if wide {
                pseudo_step::<true>(&mo, &mut a, &b)
            } else {
                pseudo_step::<false>(&mo, &mut a, &b)
            };
            units = mo.mul(units, l);
            // a becomes λ·(a mod b): its factor λ·c_a.
            ca = mo.mul(lam, ca);
        } else {
            let binv = mo.to(m.inv_lead(mo.from(l)));
            rem_mont(&mo, &mut a, &b, binv, None);
        }
        core::mem::swap(&mut a, &mut b);
        core::mem::swap(&mut ca, &mut cb);
    }
    if rec.is_none() && units != one {
        // Panics unless every leading coefficient was a unit.
        m.inv_lead(mo.from(units));
    }
    if let Some(rec) = rec {
        // The true leading coefficients lc / c, the factors inverted together. One inverse for
        // the factors and for the check that every leading coefficient the steps did not invert
        // was a unit: of the product of both.
        let all = mo.mul(acc, units);
        let mut inv = mo.mul(mo.to(m.inv_lead(mo.from(all))), units);
        // inv = 1 / Π c; walk back: 1/cᵢ = inv·(the product before i), then inv *= cᵢ.
        let base = rec.len();
        rec.extend(held.iter().map(|&(d, ..)| (d, 0)));
        for (&(_, l, c, pre), out) in held.iter().zip(&mut rec[base..]).rev() {
            let ci = mo.mul(inv, pre);
            inv = mo.mul(inv, c);
            out.1 = mo.from(mo.mul(l, ci));
        }
    }
    for x in &mut a {
        *x = mo.from(*x);
    }
    a
}

/// One pseudo-remainder step of Montgomery's form, `len a ∈ {len b, len b + 1}`, `len b ≥ 2`, with
/// `W` for `n ≥ 2^62` (see [`Mont::redc3`]): `a ← lc(b)^(δ+1)·a - q·b` with the quotient's `δ + 1` coefficients chosen to clear the
/// top of `a`, trimmed below the length of `b`; returns the factor `lc(b)^(δ+1)` and the quotient
/// `q`, the constant first (its second coefficient 0 for `δ = 0`).
fn pseudo_step<const W: bool>(mo: &Mont, a: &mut Vec<u64>, b: &[u64]) -> (u64, [u64; 2]) {
    let lb = b.len();
    let n = mo.n;
    let lc = b[lb - 1];
    let (lam, q) = if a.len() == lb + 1 {
        let i = lb;
        let q1 = mo.mul(lc, a[i]);
        let q0 = mo.sub(mo.mul(lc, a[i - 1]), mo.mul(a[i], b[lb - 2]));
        let l2 = mo.mul(lc, lc);
        let (nq1, nq0) = (u128::from(n - q1), u128::from(n - q0));
        let lw = u128::from(l2);
        // a[j] ← L a[j] - q1 b[j-1] - q0 b[j], j = 0 ..= lb - 2.
        a[0] = mo.redc3::<W>(lw * u128::from(a[0]), nq0 * u128::from(b[0]), 0);
        for ((x, &b1), &b0) in a[1..lb - 1].iter_mut().zip(&b[..lb - 2]).zip(&b[1..lb - 1]) {
            *x = mo.redc3::<W>(
                lw * u128::from(*x),
                nq1 * u128::from(b1),
                nq0 * u128::from(b0),
            );
        }
        (l2, [q0, q1])
    } else {
        let i = lb - 1;
        let q = a[i];
        let nq = u128::from(n - q);
        let lw = u128::from(lc);
        for (x, &y) in a[..lb - 1].iter_mut().zip(b) {
            *x = mo.redc3::<W>(lw * u128::from(*x), nq * u128::from(y), 0);
        }
        (lc, [q, 0])
    };
    a.truncate(lb - 1);
    trim(a);
    (lam, q)
}

/// `d ← λ·d + (q0 + q1·X)·s` in Montgomery's form for `d` no longer than `s`: the three products
/// of a coefficient summed and reduced by one REDC, with `W` for `n ≥ 2^62` (see [`Mont::redc3`]).
fn addmul_scaled<const W: bool>(mo: &Mont, d: &mut Vec<u64>, s: &[u64], q: [u64; 2], lam: u64) {
    let [q0, q1] = q.map(u128::from);
    let lw = u128::from(lam);
    let red = |p: u128| mo.redc((p >> 64) as u64, p as u64);
    let ls = s.len();
    if ls == 0 {
        for x in d.iter_mut() {
            *x = red(lw * u128::from(*x));
        }
        return;
    }
    debug_assert!(d.len() <= ls);
    d.resize(ls + 1, 0);
    d[0] = mo.redc3::<W>(lw * u128::from(d[0]), q0 * u128::from(s[0]), 0);
    for ((x, &s1), &s0) in d[1..ls].iter_mut().zip(s).zip(&s[1..]) {
        *x = mo.redc3::<W>(
            lw * u128::from(*x),
            q0 * u128::from(s0),
            q1 * u128::from(s1),
        );
    }
    d[ls] = red(q1 * u128::from(s[ls - 1]));
    trim(d);
}

/// `d += q·s` in Montgomery's form for the short `q`: each coefficient's products summed, two at a
/// time, and reduced by one REDC (for `n < 2^63`).
fn addmul_mont(mo: &Mont, d: &mut Vec<u64>, s: &[u64], q: &[u64]) {
    if s.is_empty() || q.is_empty() {
        return;
    }
    let len = s.len() + q.len() - 1;
    if d.len() < len {
        d.resize(len, 0);
    }
    let two = mo.n < (1 << 63);
    let mut k = 0;
    while k < q.len() {
        if two && k + 1 < q.len() {
            let (q0, q1) = (q[k], q[k + 1]);
            // d[k + j] += q0 s[j] + q1 s[j - 1].
            let w = &mut d[k..];
            w[0] = mo.add(w[0], mo.mul(q0, s[0]));
            for ((x, &s1), &s0) in w[1..].iter_mut().zip(s).zip(&s[1..]) {
                let p = u128::from(q1) * u128::from(s1) + u128::from(q0) * u128::from(s0);
                *x = mo.add(*x, mo.redc((p >> 64) as u64, p as u64));
            }
            let top = k + s.len();
            d[top] = mo.add(d[top], mo.mul(q1, s[s.len() - 1]));
            k += 2;
        } else {
            let qk = q[k];
            for (x, &y) in d[k..].iter_mut().zip(s) {
                *x = mo.add(*x, mo.mul(qk, y));
            }
            k += 1;
        }
    }
    trim(d);
}

impl Mont {
    /// `(p0 + p1 + p2)·2^-64 mod n` for three products of residues below `n` (one factor may be
    /// `n` itself), by one REDC. Without `W`, for `n < 2^62`, the sum is below `n·2^64` as it
    /// stands. With `W`, for any odd `n`, it may pass 128 bits: its carries are kept, and the part
    /// above the low word, below `3n`, loses `n` at most twice before the REDC.
    #[inline(always)]
    fn redc3<const W: bool>(&self, p0: u128, p1: u128, p2: u128) -> u64 {
        if !W {
            let s = p0 + p1 + p2;
            return self.redc((s >> 64) as u64, s as u64);
        }
        let n = self.n;
        let (s, c0) = p0.overflowing_add(p1);
        let (s, c1) = s.overflowing_add(p2);
        let (hi, lo) = ((s >> 64) as u64, s as u64);
        let c = u64::from(c0) + u64::from(c1);
        // The top is c·2^64 + hi.
        let below = hi < n;
        let ge = (c > 0) | !below;
        let h1 = select_unpredictable(ge, hi.wrapping_sub(n), hi);
        let c = c - u64::from(ge & below);
        let ge = (c > 0) | (h1 >= n);
        let h2 = select_unpredictable(ge, h1.wrapping_sub(n), h1);
        self.redc(h2, lo)
    }

    /// `a + b mod n`.
    #[inline(always)]
    pub(crate) fn add(&self, a: u64, b: u64) -> u64 {
        let (s, c) = a.overflowing_add(b);
        select_unpredictable(c | (s >= self.n), s.wrapping_sub(self.n), s)
    }

    /// `aᵉ` in the form, `one` the form of 1.
    #[inline]
    pub(crate) fn pow(&self, a: u64, mut e: usize, one: u64) -> u64 {
        let mut r = one;
        let mut b = a;
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(r, b);
            }
            e >>= 1;
            if e > 0 {
                b = self.mul(b, b);
            }
        }
        r
    }
}

/// The resultant of `a` and `b` modulo the odd prime `n < 2^62` of `m`, both in Montgomery's form,
/// trimmed and not zero, in the form; `a` and `b` are used up.
///
/// Euclid's sequence by pseudo-remainders, `ã = lc(b)^(δ+1)·a - q·b` for the quotients of one or
/// two coefficients (`δ = deg a - deg b ≤ 1`), with no inverse on the way:
/// `res(a, b) = (-1)^(deg a·deg b) res(b, ã) / lc(b)^(δ(deg b - 1) + deg ã)`, and
/// `res(a, c) = c^deg a` for a constant `c`. The divisors' powers are multiplied together (each
/// power on its own, off the path of the steps) and inverted once at the end. A longer quotient
/// takes the true remainder, with its own inverse.
pub(crate) fn resultant_mont(m: &Nmod, mo: &Mont, a: &mut Vec<u64>, b: &mut Vec<u64>) -> u64 {
    debug_assert!(m.n < (1 << 62) && !a.is_empty() && !b.is_empty());
    let one = mo.to(1);
    let (mut num, mut den) = (one, one);
    let mut neg = false;
    if a.len() < b.len() {
        neg = (a.len() - 1) & (b.len() - 1) & 1 == 1;
        core::mem::swap(a, b);
    }
    loop {
        let (la, lb) = (a.len(), b.len());
        if lb == 0 {
            return 0;
        }
        if lb == 1 {
            num = mo.mul(num, mo.pow(b[0], la - 1, one));
            break;
        }
        neg ^= (la - 1) & (lb - 1) & 1 == 1;
        let l = b[lb - 1];
        let delta = la - lb;
        if delta <= 1 {
            pseudo_step::<false>(mo, a, b);
            if a.is_empty() {
                return 0;
            }
            den = mo.mul(den, mo.pow(l, delta * (lb - 2) + a.len() - 1, one));
        } else {
            let binv = mo.to(m.inv_lead(mo.from(l)));
            rem_mont(mo, a, b, binv, None);
            if a.is_empty() {
                return 0;
            }
            num = mo.mul(num, mo.pow(l, la - a.len(), one));
        }
        core::mem::swap(a, b);
    }
    let r = if den == one {
        num
    } else {
        mo.mul(num, mo.to(m.inv_lead(mo.from(den))))
    };
    if neg && r != 0 { mo.n - r } else { r }
}

/// The greatest common divisor of `a` and `b` modulo the odd prime `n < 2^62` of `m`, both in
/// Montgomery's form, trimmed and not zero: left in `a`, in the form and not monic (a constant
/// for coprime polynomials); `b` is used up. Euclid's sequence by the pseudo-remainders of
/// [`resultant_mont`], with no inverse while the quotients have one or two coefficients.
pub(crate) fn gcd_mont(m: &Nmod, mo: &Mont, a: &mut Vec<u64>, b: &mut Vec<u64>) {
    debug_assert!(m.n < (1 << 62) && !a.is_empty() && !b.is_empty());
    if a.len() < b.len() {
        core::mem::swap(a, b);
    }
    while !b.is_empty() {
        let lb = b.len();
        if lb == 1 {
            core::mem::swap(a, b);
            return;
        }
        if a.len() - lb <= 1 {
            pseudo_step::<false>(mo, a, b);
        } else {
            let binv = mo.to(m.inv_lead(mo.from(b[lb - 1])));
            rem_mont(mo, a, b, binv, None);
        }
        core::mem::swap(a, b);
    }
}

/// The working vectors of [`xgcd_res_mont`], kept from prime to prime: the columns of the matrix
/// of the steps and a quotient; the cofactors are left in `s` and `t`.
#[derive(Default)]
pub(crate) struct Cols {
    /// The matrix, by columns.
    c: [Vec<u64>; 4],
    /// A quotient.
    q: Vec<u64>,
    /// The cofactor of `a`, as residues.
    pub(crate) s: Vec<u64>,
    /// The cofactor of `b`, as residues.
    pub(crate) t: Vec<u64>,
}

/// The resultant `r` of `a` and `b` modulo the odd prime `n < 2^62` of `m` and, when it is not
/// zero, the cofactors with `s·a + t·b = r`, `deg s < deg b` and `deg t < deg a`, left in `w.s`
/// and `w.t`, trimmed: all three as residues. `a` and `b` are in Montgomery's form, trimmed and
/// not zero, not both constants, and are used up. `None` when the resultant is zero.
///
/// One pass of Euclid's sequence by the pseudo-remainders of [`resultant_mont`], with the matrix
/// of the steps as [`euclid_mat`] keeps it: the last remainder, a constant `c`, is
/// `±(M.d·a - M.b·b)` exactly, and the resultant `c^deg x` times the powers the steps record,
/// so the cofactors are those of `c` times `r/c`: one inverse, of the divisors' powers.
pub(crate) fn xgcd_res_mont(
    m: &Nmod,
    mo: &Mont,
    a: &mut Vec<u64>,
    b: &mut Vec<u64>,
    w: &mut Cols,
) -> Option<u64> {
    debug_assert!(m.n < (1 << 62) && !a.is_empty() && !b.is_empty());
    debug_assert!(a.len().max(b.len()) >= 2);
    let one = mo.to(1);
    let [c11, c12, c21, c22] = &mut w.c;
    for (c, v) in [
        (&mut *c11, one),
        (&mut *c12, 0),
        (&mut *c21, 0),
        (&mut *c22, one),
    ] {
        c.clear();
        if v != 0 {
            c.push(v);
        }
    }
    let (mut num, mut den) = (one, one);
    // Of the resultant, and of the matrix's determinant.
    let (mut minus, mut neg) = (false, false);
    if a.len() < b.len() {
        // A step of the quotient 0.
        minus = (a.len() - 1) & (b.len() - 1) & 1 == 1;
        core::mem::swap(a, b);
        core::mem::swap(c11, c12);
        core::mem::swap(c21, c22);
        neg = true;
    }
    let f = loop {
        let (la, lb) = (a.len(), b.len());
        if lb == 0 {
            return None;
        }
        let l = b[lb - 1];
        if lb == 1 {
            // res(a, c) = c^deg a, and the cofactors are those of c: times c^(deg a - 1).
            break mo.mul(num, mo.pow(l, la - 2, one));
        }
        minus ^= (la - 1) & (lb - 1) & 1 == 1;
        if la - lb == 1 {
            let (lam, q) = pseudo_step::<false>(mo, a, b);
            if a.is_empty() {
                return None;
            }
            den = mo.mul(den, mo.pow(l, lb - 2 + a.len() - 1, one));
            addmul_scaled::<false>(mo, c12, c11, q, lam);
            addmul_scaled::<false>(mo, c22, c21, q, lam);
        } else {
            let binv = mo.to(m.inv_lead(mo.from(l)));
            rem_mont(mo, a, b, binv, Some(&mut w.q));
            if a.is_empty() {
                return None;
            }
            num = mo.mul(num, mo.pow(l, la - a.len(), one));
            trim(&mut w.q);
            addmul_mont(mo, c12, c11, &w.q);
            addmul_mont(mo, c22, c21, &w.q);
        }
        core::mem::swap(c11, c12);
        core::mem::swap(c21, c22);
        neg = !neg;
        core::mem::swap(a, b);
    };
    let f = if den == one {
        f
    } else {
        mo.mul(f, mo.to(m.inv_lead(mo.from(den))))
    };
    // The constant divisor c = b[0] is the remainder after a step of the quotient 0: of the
    // first column, with the sign turned; the resultant is its cofactors' r/c times c.
    let out = |v: &[u64], flip: bool, o: &mut Vec<u64>| {
        o.clear();
        o.extend(v.iter().map(|&x| {
            let y = mo.from(mo.mul(x, f));
            if flip && y != 0 { mo.n - y } else { y }
        }));
        trim(o);
    };
    out(c21, neg == minus, &mut w.s);
    out(c11, neg != minus, &mut w.t);
    let r = mo.from(mo.mul(f, b[0]));
    Some(if minus && r != 0 { mo.n - r } else { r })
}

/// Euclid's algorithm on `a` and `b`, `len a > len b > 0`, with the product of the quotient
/// matrices, in Montgomery's form for an odd modulus: `(M, g)` with `Λ·(a, b) = M (g, h)` for a
/// unit `Λ`, `det M = ±Λ` (the sign in `neg`) and `h` zero or, when the last divisor is a
/// constant, the remainder before it (the step by a constant is not taken, the constant is `g`).
/// So `g = ±(M.d·a - M.b·b)`, the cofactors without a division; `g` is then made monic, and the
/// second column of `M` divided with it.
///
/// A step whose quotient has two coefficients, as nearly all have, is the
/// pseudo-remainder `λ·x - q·y` with `λ = lc(y)²`, and its matrix `[[q, 1], [λ, 0]]`: no inverse,
/// where a step of the true quotients takes one, which costs as much as the rest of a step on
/// short polynomials. The leading coefficients not inverted are checked to be units together.
pub(crate) fn euclid_mat(m: &Nmod, a: &[u64], b: &[u64]) -> (Mat<Vec<u64>>, Vec<u64>) {
    let mo = Mont::new(m);
    let to = |v: &[u64]| -> Vec<u64> { v.iter().map(|&x| mo.to(x)).collect() };
    let (mut x, mut y) = (to(a), to(b));
    // The columns (c1, c2) of M: M · [[q, 1], [λ, 0]] = (c1 q + λ c2, c1).
    let one = mo.to(m.red1(1));
    // Room for the longest at once: on short polynomials the allocations cost more than the steps.
    let col = |v: &[u64]| -> Vec<u64> {
        let mut c = Vec::with_capacity(a.len());
        c.extend_from_slice(v);
        c
    };
    let (mut c11, mut c21) = (col(&[one]), col(&[]));
    let (mut c12, mut c22) = (col(&[]), col(&[one]));
    let mut neg = false;
    let mut q = Vec::new();
    let wide = m.n >= (1 << 62);
    let mut units = one;
    while !y.is_empty() {
        let lb = y.len();
        let l = y[lb - 1];
        if lb == 1 {
            // A constant divisor: it is the last remainder but zero. As a step of the quotient
            // 0, the columns change places.
            core::mem::swap(&mut x, &mut y);
            core::mem::swap(&mut c11, &mut c12);
            core::mem::swap(&mut c21, &mut c22);
            neg = !neg;
            break;
        }
        if x.len() == lb + 1 {
            units = mo.mul(units, l);
            if wide {
                let (lam, q2) = pseudo_step::<true>(&mo, &mut x, &y);
                addmul_scaled::<true>(&mo, &mut c12, &c11, q2, lam);
                addmul_scaled::<true>(&mo, &mut c22, &c21, q2, lam);
            } else {
                let (lam, q2) = pseudo_step::<false>(&mo, &mut x, &y);
                addmul_scaled::<false>(&mo, &mut c12, &c11, q2, lam);
                addmul_scaled::<false>(&mo, &mut c22, &c21, q2, lam);
            }
        } else {
            let binv = mo.to(m.inv_lead(mo.from(l)));
            rem_mont(&mo, &mut x, &y, binv, Some(&mut q));
            trim(&mut q);
            addmul_mont(&mo, &mut c12, &c11, &q);
            addmul_mont(&mo, &mut c22, &c21, &q);
        }
        core::mem::swap(&mut c11, &mut c12);
        core::mem::swap(&mut c21, &mut c22);
        neg = !neg;
        core::mem::swap(&mut x, &mut y);
    }
    // One inverse makes `g` monic and checks that every leading coefficient the steps did not
    // invert was a unit: of the product of all. `g` and the second column, which gives it, are
    // divided by the leading coefficient on the way out of the form (a product of a form and a
    // residue is a residue).
    let lead = x[x.len() - 1];
    let all = mo.from(mo.mul(lead, units));
    let inv = mo.from(mo.mul(mo.to(m.inv_lead(all)), units));
    let from = |v: Vec<u64>| -> Vec<u64> { v.into_iter().map(|x| mo.from(x)).collect() };
    let monic = |v: Vec<u64>| -> Vec<u64> { v.into_iter().map(|x| mo.mul(x, inv)).collect() };
    (
        Mat {
            a: from(c11),
            b: monic(c12),
            c: from(c21),
            d: monic(c22),
            neg,
        },
        monic(x),
    )
}

/// The engine of the half greatest common divisor on word coefficients.
pub(crate) struct Word {
    /// The modulus.
    pub(crate) m: Nmod,
    /// The arithmetic area's form of the modulus, for the products.
    pub(crate) wm: WordMod,
    /// [`Engine::hgcd_cutoff`].
    pub(crate) hgcd: usize,
    /// [`Engine::gcd_cutoff`].
    pub(crate) gcd: usize,
    /// [`Engine::xgcd_cutoff`].
    pub(crate) xgcd: usize,
}

/// Below this degree the half gcd on words takes Euclid's steps.
pub(crate) const HGCD_CUTOFF: usize = 100;
/// The lengths of the divisor up to which the gcd (and the resultant) and the extended gcd modulo
/// `n` are Euclid's. The half gcd's products cost with the number of transform primes, which
/// grows with the bits of `n`, while a step of Euclid's costs about the same for every `n` below
/// 2^62, and more from there (the sums of a step keep their carries) and from 2^63 (the
/// remainders clear one coefficient at a time).
///
/// The two cross where the processor puts them: a step of Euclid's is multiplications of words,
/// which an Apple M4 runs about twice as fast against its transforms as an AMD EPYC 7763 or 9V74
/// does, with an EPYC 9V45 and an Intel Xeon 6975P-C between them (the Xeon near the M4 from 30
/// bits). Measured by `numbers-wb polygcd` (`bench/`) on those five: one round of the half gcd
/// before the steps against the steps alone, at 17, 24, 30, 40, 50, 61, 63 and 64 bits. The
/// crossovers of x86-64 are between those of its processors, the geometric mean of the least and
/// the greatest, which costs the processors at either end a fifth to a third at the lengths
/// between.
///
/// The extended gcd crosses at about half the length on coprime operands that it does on
/// operands with a common factor of half their degree (its cofactors are as long as the
/// quotients are many); its crossover is between the two, where the slower way costs each about
/// the same, a fifth at most.
fn cutoffs(n: u64) -> (usize, usize) {
    let bits = 64 - n.leading_zeros();
    let x86 = cfg!(target_arch = "x86_64");
    match bits {
        0..=26 if x86 => (560, 230),
        0..=26 => (1300, 480),
        27..=34 if x86 => (1240, 380),
        27..=34 => (1900, 800),
        35..=45 if x86 => (1600, 530),
        35..=45 => (2800, 1200),
        _ if n < (1 << 62) && x86 => (2200, 700),
        _ if n < (1 << 62) => (3000, 1250),
        63 if x86 => (2600, 430),
        63 => (3400, 600),
        _ if x86 => (1400, 430),
        _ => (2000, 600),
    }
}

impl Word {
    /// The engine modulo `n`, with the crossovers for its size.
    pub(crate) fn new(n: u64) -> Word {
        let (gcd, xgcd) = cutoffs(n);
        Word {
            m: Nmod::new(n),
            wm: WordMod::new(n),
            hgcd: HGCD_CUTOFF,
            gcd,
            xgcd,
        }
    }
}

impl Word {
    /// The engine of the modulus whose arithmetic `w` is, without the divisions of
    /// [`new`](Word::new).
    pub(crate) fn of(w: &WordMod) -> Word {
        let (gcd, xgcd) = cutoffs(w.n);
        Word {
            m: Nmod {
                n: w.n,
                d: w.d,
                v: w.v,
                s: w.s,
            },
            wm: *w,
            hgcd: HGCD_CUTOFF,
            gcd,
            xgcd,
        }
    }
}

impl super::hgcd::Engine for Word {
    type P = Vec<u64>;
    type C = u64;

    #[inline]
    fn len(&self, a: &Vec<u64>) -> usize {
        a.len()
    }
    fn zero(&self) -> Vec<u64> {
        Vec::new()
    }
    fn one(&self) -> Vec<u64> {
        let o = self.m.red1(1);
        if o == 0 { Vec::new() } else { vec![o] }
    }
    fn lead(&self, a: &Vec<u64>) -> u64 {
        a[a.len() - 1]
    }
    fn add(&self, a: &Vec<u64>, b: &Vec<u64>) -> Vec<u64> {
        add(&self.m, a, b)
    }
    fn sub(&self, a: &Vec<u64>, b: &Vec<u64>) -> Vec<u64> {
        sub(&self.m, a, b)
    }
    fn neg(&self, a: &Vec<u64>) -> Vec<u64> {
        a.iter().map(|&x| self.m.neg(x)).collect()
    }
    fn neg_of(&self, mut a: Vec<u64>) -> Vec<u64> {
        for x in &mut a {
            *x = self.m.neg(*x);
        }
        a
    }
    fn mul(&self, a: &Vec<u64>, b: &Vec<u64>) -> Vec<u64> {
        mul(&self.wm, a, b)
    }
    fn divrem(&self, a: &Vec<u64>, b: &Vec<u64>) -> (Vec<u64>, Vec<u64>) {
        divrem(&self.m, a, b)
    }
    fn shr(&self, a: &Vec<u64>, k: usize) -> Vec<u64> {
        a.get(k..).map_or_else(Vec::new, <[u64]>::to_vec)
    }
    fn low(&self, a: &Vec<u64>, k: usize) -> Vec<u64> {
        let mut r = a[..k.min(a.len())].to_vec();
        trim(&mut r);
        r
    }
    fn shl_add(&self, hi: &Vec<u64>, k: usize, lo: &Vec<u64>) -> Vec<u64> {
        if hi.is_empty() {
            return lo.clone();
        }
        let mut r = vec![0u64; (k + hi.len()).max(lo.len())];
        r[..lo.len()].copy_from_slice(lo);
        for (x, &y) in r[k..].iter_mut().zip(hi) {
            *x = self.m.add(*x, y);
        }
        trim(&mut r);
        r
    }
    fn cmul(&self, x: &u64, y: &u64) -> u64 {
        self.m.mul(*x, *y)
    }
    fn cneg(&self, x: &u64) -> u64 {
        self.m.neg(*x)
    }
    fn cpow(&self, x: &u64, e: u64) -> u64 {
        self.m.pow(*x, e)
    }
    fn cone(&self) -> u64 {
        self.m.red1(1)
    }
    fn czero(&self) -> u64 {
        0
    }
    fn euclid(
        &self,
        a: Vec<u64>,
        b: Vec<u64>,
        rec: Option<&mut Vec<(usize, u64)>>,
        shift: usize,
    ) -> Vec<u64> {
        euclid(&self.m, a, b, rec, shift)
    }
    fn euclid_mat(&self, a: &Vec<u64>, b: &Vec<u64>) -> Option<(Mat<Vec<u64>>, Vec<u64>)> {
        (self.m.n & 1 == 1 && self.m.n > 1).then(|| euclid_mat(&self.m, a, b))
    }
    fn hgcd_cutoff(&self) -> usize {
        self.hgcd
    }
    fn gcd_cutoff(&self) -> usize {
        self.gcd
    }
    fn xgcd_cutoff(&self) -> usize {
        self.xgcd
    }
}
