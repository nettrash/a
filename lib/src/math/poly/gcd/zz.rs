//! Greatest common divisors and resultants over the integers.
//!
//! The coefficients are taken apart into their signs and limbs once ([`Int`]). The greatest common
//! divisor of two primitive polynomials is found by one of two methods:
//!
//! - the heuristic gcd (Char, Geddes and Gonnet): both polynomials evaluated at `ξ = 2^s`, the
//!   greatest common divisor of the two integers, its digits in base `ξ` read back, balanced, as a
//!   polynomial, and its primitive part kept when it divides both; for `ξ` above twice the smaller
//!   of the largest coefficients that makes it the greatest common divisor;
//! - the multimodular algorithm: the monic greatest common divisors modulo primes below `2^62`,
//!   scaled to the greatest common divisor of the leading coefficients, joined by the Chinese
//!   remainder theorem in the symmetric residues until they stop changing, the primitive part
//!   then kept when it divides both. A prime whose gcd has a higher degree is passed over; one of
//!   a lower degree starts the images again; one of degree 0 proves the polynomials coprime.
//!
//! Divisibility is decided by Kronecker substitution: the integer quotient of the values at `2^s`
//! read back as a polynomial and its coefficients bounded, so that its product by the divisor,
//! equal at `2^s` and of coefficients below `2^(s-1)`, is the dividend.
//!
//! The resultant is the multimodular one: modulo enough primes for Hadamard's bound, joined by
//! the Chinese remainder theorem.

use super::hgcd;
use super::nmod::{Cols, Mont, Nmod, Word, gcd_mont, resultant_mont, xgcd_res_mont};
use crate::math::numbers::{
    ByteOrder, Number, from_limbs, is_prime_u64, limbs_of, nat, push_limbs,
};
use core::cmp::Ordering;
use std::sync::Mutex;

/// An integer as its sign and the limbs of its magnitude, without zeros at the top.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Int {
    /// Whether it is negative (never for 0).
    pub(crate) neg: bool,
    /// The magnitude.
    pub(crate) m: Vec<u64>,
}

/// `a` compared with `b`, both without zeros at the top.
fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for (x, y) in a.iter().rev().zip(b.iter().rev()) {
        if x != y {
            return x.cmp(y);
        }
    }
    Ordering::Equal
}

/// Drops the zero limbs at the top.
#[inline]
fn trim(a: &mut Vec<u64>) {
    while a.last() == Some(&0) {
        a.pop();
    }
}

/// `r += a` on magnitudes.
fn add_mag(r: &mut Vec<u64>, a: &[u64]) {
    if r.len() < a.len() {
        r.resize(a.len(), 0);
    }
    if nat::add_assign(r, a) {
        r.push(1);
    }
}

/// `r -= a` on magnitudes, `r ≥ a`.
fn sub_mag(r: &mut Vec<u64>, a: &[u64]) {
    let borrow = nat::sub_assign(r, a);
    debug_assert!(!borrow);
    trim(r);
}

impl Int {
    /// The integer `x`.
    pub(crate) fn of(x: &Number) -> Int {
        let m = limbs_of(x);
        Int {
            neg: x.is_negative() && !m.is_empty(),
            m,
        }
    }

    /// The number.
    pub(crate) fn number(&self) -> Number {
        let n = from_limbs(&self.m, ByteOrder::LittleEndian);
        if self.neg { -n } else { n }
    }

    /// Whether it is 0.
    #[inline]
    pub(crate) fn is_zero(&self) -> bool {
        self.m.is_empty()
    }

    /// The bits of the magnitude.
    #[inline]
    pub(crate) fn bits(&self) -> u64 {
        match self.m.last() {
            None => 0,
            Some(&t) => 64 * (self.m.len() as u64 - 1) + u64::from(64 - t.leading_zeros()),
        }
    }

    /// `self += sign·x` for the magnitude `x`, `sign` negative when `xneg`.
    pub(crate) fn add_signed(&mut self, x: &[u64], xneg: bool) {
        if x.is_empty() {
            return;
        }
        if self.m.is_empty() || self.neg == xneg {
            if self.m.is_empty() {
                self.neg = xneg;
            }
            add_mag(&mut self.m, x);
            return;
        }
        match cmp_mag(&self.m, x) {
            Ordering::Greater => sub_mag(&mut self.m, x),
            Ordering::Equal => {
                self.m.clear();
                self.neg = false;
            }
            Ordering::Less => {
                // x - self in place, in the vector the integer has.
                self.m.resize(x.len(), 0);
                let borrow = nat::sub_from(&mut self.m, x);
                debug_assert!(!borrow);
                trim(&mut self.m);
                self.neg = xneg;
            }
        }
    }
}

/// The polynomial's coefficients as [`Int`]s.
pub(crate) fn ints(c: &[Number]) -> Vec<Int> {
    c.iter().map(Int::of).collect()
}

/// The numbers of the [`Int`]s.
pub(crate) fn numbers(c: &[Int]) -> Vec<Number> {
    c.iter().map(Int::number).collect()
}

/// The largest number of bits of a coefficient.
fn max_bits(c: &[Int]) -> u64 {
    c.iter().map(Int::bits).max().unwrap_or(0)
}

/// The bits of `n`, 0 for 0.
#[inline]
fn bitlen(n: usize) -> u64 {
    u64::from(usize::BITS - n.leading_zeros())
}

// ----------------------------------------------------------------- residues modulo word primes

/// The primes below `2^62` found so far, from the top down, shared by all the calls.
static PRIMES: Mutex<Cache> = Mutex::new(Cache {
    primes: Vec::new(),
    inv: Vec::new(),
    next: 0,
});

/// The primes found so far, and the odd number the search goes on from (down), 0 before the first
/// window.
struct Cache {
    /// The primes, from the top down.
    primes: Vec<u64>,
    /// For the first of them, as far as asked: the inverse modulo the prime of the product of
    /// the primes before it, which joins it to their residues.
    inv: Vec<u64>,
    /// The largest odd number not yet searched; 0 before the first window.
    next: u64,
}

/// The odd numbers a window of the sieve covers (fewer under Miri, whose tests need few primes and
/// to which each test of a survivor is slow).
const WINDOW: usize = if cfg!(miri) { 1 << 9 } else { 1 << 14 };

/// Searches the next window of `WINDOW` odd numbers down from `c.next` (from `2^62 - 1` at first)
/// and appends its primes: the window sieved by the odd primes below 2^10, the survivors tested
/// by [`is_prime_u64`]. The search always moves on, whether or not the window holds a prime.
fn extend(c: &mut Cache) {
    const SMALL: [u64; 172] = small_primes();
    let hi = if c.next == 0 {
        (1u64 << 62) - 1
    } else {
        c.next
    };
    debug_assert!(hi & 1 == 1);
    // The candidates hi - 2i, i < WINDOW.
    let mut comp = vec![false; WINDOW];
    for &q in &SMALL[1..] {
        // hi - 2i ≡ 0 (mod q) for i ≡ hi·2⁻¹ (mod q), 2⁻¹ = (q + 1)/2.
        let mut i = ((hi % q) * q.div_ceil(2) % q) as usize;
        while i < WINDOW {
            comp[i] = true;
            i += q as usize;
        }
    }
    for (i, &composite) in comp.iter().enumerate() {
        let x = hi - 2 * i as u64;
        if !composite && is_prime_u64(x) {
            c.primes.push(x);
        }
    }
    c.next = hi - 2 * WINDOW as u64;
}

/// The primes below 2^10.
const fn small_primes() -> [u64; 172] {
    let mut out = [0u64; 172];
    let mut k = 0;
    let mut x = 2u64;
    while x < 1024 {
        let mut d = 2u64;
        let mut prime = true;
        while d * d <= x {
            if x.is_multiple_of(d) {
                prime = false;
                break;
            }
            d += 1;
        }
        if prime {
            out[k] = x;
            k += 1;
        }
        x += 1;
    }
    out
}

/// The `i`-th prime below `2^62` from the top down.
fn prime(i: usize) -> u64 {
    let mut c = PRIMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while c.primes.len() <= i {
        extend(&mut c);
    }
    c.primes[i]
}

/// The `count` primes below `2^62` from the `from`-th down, in one visit to the cache: each with
/// the inverse modulo it of the product of all the primes above it (with `inv`; 0 otherwise),
/// kept from call to call.
fn primes_block(from: usize, count: usize, inv: bool) -> Vec<[u64; 2]> {
    let mut c = PRIMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let end = from + count;
    while c.primes.len() < end {
        extend(&mut c);
    }
    while inv && c.inv.len() < end {
        let i = c.inv.len();
        let m = Nmod::new(c.primes[i]);
        let prod = c.primes[..i].iter().fold(1, |t, &q| m.mul(t, q));
        c.inv.push(m.inv_lead(prod));
    }
    (from..end)
        .map(|i| [c.primes[i], if inv { c.inv[i] } else { 0 }])
        .collect()
}

/// The primes below `2^62`, from the top down.
pub(crate) struct Primes(usize);

impl Primes {
    /// The primes from `2^62` down.
    pub(crate) fn new() -> Primes {
        Primes(0)
    }
}

impl Iterator for Primes {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        let p = prime(self.0);
        self.0 += 1;
        Some(p)
    }
}

/// The magnitude `x` modulo the `n` of `m`, `pow` the powers of `2^64` modulo `n` (as many as
/// `x` has limbs): the sum of each limb times its power in three words, reduced once.
#[inline]
fn dot(m: &Nmod, x: &[u64], pow: &[u64]) -> u64 {
    debug_assert!(x.len() <= pow.len());
    let mut lo: u128 = 0;
    let mut hi: u64 = 0;
    for (&l, &w) in x.iter().zip(pow) {
        let (s, c) = lo.overflowing_add(u128::from(l) * u128::from(w));
        lo = s;
        hi += u64::from(c);
    }
    m.red3(hi, (lo >> 64) as u64, lo as u64)
}

/// Integer coefficients side by side: the limbs of their magnitudes in one vector, where each
/// ends, and the signs. One allocation for the limbs of a polynomial, where a vector for every
/// coefficient costs more than the arithmetic on short polynomials.
struct Flat {
    /// The limbs of the magnitudes, one coefficient after another, none with zeros at the top.
    m: Vec<u64>,
    /// Where each coefficient's limbs end in `m`.
    end: Vec<usize>,
    /// Whether each coefficient is negative.
    neg: Vec<bool>,
    /// The most limbs of a coefficient.
    limbs: usize,
}

impl Flat {
    /// The coefficients `c`.
    fn of(c: &[Number]) -> Flat {
        let mut m = Vec::with_capacity(c.len());
        let mut end = Vec::with_capacity(c.len());
        let mut neg = Vec::with_capacity(c.len());
        let mut limbs = 0;
        for x in c {
            let k = push_limbs(x, &mut m);
            limbs = limbs.max(k);
            end.push(m.len());
            neg.push(k != 0 && x.is_negative());
        }
        Flat { m, end, neg, limbs }
    }

    /// The coefficients `c`, from the kernel's form.
    fn of_ints(c: &[Int]) -> Flat {
        let mut m = Vec::with_capacity(c.len());
        let mut end = Vec::with_capacity(c.len());
        let mut neg = Vec::with_capacity(c.len());
        let mut limbs = 0;
        for x in c {
            m.extend_from_slice(&x.m);
            limbs = limbs.max(x.m.len());
            end.push(m.len());
            neg.push(x.neg);
        }
        Flat { m, end, neg, limbs }
    }

    /// The magnitudes, in order.
    fn mags(&self) -> impl Iterator<Item = &[u64]> {
        let mut start = 0;
        self.end.iter().map(move |&e| {
            let x = &self.m[start..e];
            start = e;
            x
        })
    }

    /// The polynomial modulo the prime of `mo`, as [`reduce_into`].
    fn reduce(&self, m: &Nmod, mo: &Mont, pow: &[u64], out: &mut Vec<u64>) {
        reduce_into(self.mags().zip(self.neg.iter().copied()), m, mo, pow, out);
    }
}

/// The integers `c` (magnitude and sign) modulo the prime of `mo`, in Montgomery's form, into
/// `out`, trimmed; `pow` as [`dot`] takes it, for magnitudes of several limbs.
fn reduce_into<'a>(
    c: impl Iterator<Item = (&'a [u64], bool)>,
    m: &Nmod,
    mo: &Mont,
    pow: &[u64],
    out: &mut Vec<u64>,
) {
    out.clear();
    for (x, neg) in c {
        // The form of a word needs no remainder first: x·2^128 is reduced as it stands.
        let r = match x.len() {
            0 => 0,
            1 => mo.to(x[0]),
            _ => mo.to(dot(m, x, pow)),
        };
        out.push(if neg && r != 0 { mo.n - r } else { r });
    }
    super::nmod::trim(out);
}

/// The [`Int`]s as [`reduce_into`] takes them.
fn signed(c: &[Int]) -> impl Iterator<Item = (&[u64], bool)> {
    c.iter().map(|x| (&x.m[..], x.neg))
}

/// Makes `pow` the powers of `2^64` modulo the `n` of `m` for magnitudes of `limbs` limbs,
/// going on from those it holds (all of the same modulus).
fn grow_powers(m: &Nmod, pow: &mut Vec<u64>, limbs: usize) {
    if pow.is_empty() {
        pow.push(m.red1(1));
    }
    if pow.len() < limbs {
        let b = m.red2(m.red1(1), 0);
        while pow.len() < limbs {
            let x = m.mul(pow[pow.len() - 1], b);
            pow.push(x);
        }
    }
}

/// The magnitude `x` modulo the `n` of `m`, `pow` as [`dot`] takes it.
#[inline]
fn mag_mod(m: &Nmod, pow: &[u64], x: &[u64]) -> u64 {
    match x.len() {
        0 => 0,
        1 => m.red1(x[0]),
        _ => dot(m, x, pow),
    }
}

/// `x·t` on a magnitude, into `r`.
fn mul_1_into(r: &mut Vec<u64>, x: &[u64], t: u64) {
    r.clear();
    r.extend_from_slice(x);
    mul_add_1(r, t, 0);
    trim(r);
}

/// `x ← x·t + c` on a magnitude.
fn mul_add_1(x: &mut Vec<u64>, t: u64, c: u64) {
    let mut carry = c;
    for l in x.iter_mut() {
        let p = u128::from(*l) * u128::from(t) + u128::from(carry);
        *l = p as u64;
        carry = (p >> 64) as u64;
    }
    if carry != 0 {
        x.push(carry);
    }
}

/// The integer of the least magnitude with the residues `r` modulo the primes `p`, the first of
/// the cache in order, `cinv` their inverses of [`primes_block`]: Garner's digits
/// `vᵢ = (rᵢ - (v₀ + v₁p₀ + … ))·(p₀⋯pᵢ₋₁)⁻¹ mod pᵢ` on words, by Horner's rule modulo each
/// prime, then the digits summed on limbs. Quadratic in the number of primes, with no division
/// and no inverse.
fn garner(p: &[u64], cinv: &[u64], r: &[u64]) -> Number {
    let k = p.len();
    let mut v: Vec<u64> = Vec::with_capacity(k);
    for i in 0..k {
        let m = Nmod::new(p[i]);
        let mo = Mont::new(&m);
        let mut acc = 0u64;
        for j in (0..i).rev() {
            acc = mo.add(mo.mul(acc, mo.to(p[j])), mo.to(v[j]));
        }
        let d = mo.mul(mo.sub(mo.to(r[i]), acc), mo.to(cinv[i]));
        v.push(mo.from(d));
    }
    // x = v₀ + p₀(v₁ + p₁(v₂ + …)), below the product of the primes.
    let mut x: Vec<u64> = Vec::with_capacity(k);
    let mut all: Vec<u64> = Vec::with_capacity(k);
    x.push(v[k - 1]);
    all.push(p[k - 1]);
    for j in (0..k - 1).rev() {
        mul_add_1(&mut x, p[j], v[j]);
        mul_add_1(&mut all, p[j], 0);
    }
    trim(&mut x);
    // The symmetric residue: x, or x less the product when that is smaller.
    sub_mag(&mut all, &x);
    if cmp_mag(&x, &all) == Ordering::Greater {
        -from_limbs(&all, ByteOrder::LittleEndian)
    } else {
        from_limbs(&x, ByteOrder::LittleEndian)
    }
}

/// Up to this many primes the residues are joined by [`garner`], quadratic; past it by the
/// remainder tree of [`Number::crt`].
const GARNER_MAX: usize = 256;

/// The residues `r` (modulo the prime `p` of `nm`) taken into the images `h` modulo `m`, in the
/// symmetric residues: `h + m·t` with `t = (r - h)/m mod p` in `(-p/2, p/2]`; whether any
/// changed. `m` becomes `m·p`. `pow` holds powers of `2^64` modulo `p` (or is empty) and grows;
/// `tmp` is working room.
fn crt_step(
    h: &mut [Int],
    m: &mut Vec<u64>,
    r: &[u64],
    nm: &Nmod,
    pow: &mut Vec<u64>,
    tmp: &mut Vec<u64>,
) -> bool {
    grow_powers(nm, pow, m.len() + 2);
    let minv = nm.inv_lead(mag_mod(nm, pow, m));
    let changed = crt_apply(h, m, r, nm, pow, tmp, minv);
    mul_add_1(m, nm.n, 0);
    changed
}

/// The step of [`crt_step`] on one vector of images, `minv` the inverse of `m` modulo `p` and
/// `pow` long enough for `m`; `m` is left as it is, for the other vectors of the same step.
fn crt_apply(
    h: &mut [Int],
    m: &[u64],
    r: &[u64],
    nm: &Nmod,
    pow: &[u64],
    tmp: &mut Vec<u64>,
    minv: u64,
) -> bool {
    let p = nm.n;
    let mut changed = false;
    for (x, &ri) in h.iter_mut().zip(r) {
        let hx = mag_mod(nm, pow, &x.m);
        let hx = if x.neg { nm.neg(hx) } else { hx };
        let d = nm.mul(nm.sub(ri, hx), minv);
        if d == 0 {
            continue;
        }
        changed = true;
        let (mag, neg) = if d > p / 2 { (p - d, true) } else { (d, false) };
        mul_1_into(tmp, m, mag);
        x.add_signed(tmp, neg);
    }
    changed
}

/// The symmetric residues of `r` modulo `p`.
fn symmetric(r: &[u64], p: u64) -> Vec<Int> {
    symmetric_for(r, p, 1)
}

/// The symmetric residues of `r` modulo `p`, each with room for `limbs` limbs: for images that
/// will be joined with those of that many primes, without growing on the way.
fn symmetric_for(r: &[u64], p: u64, limbs: usize) -> Vec<Int> {
    r.iter()
        .map(|&x| {
            let mut m = Vec::with_capacity(limbs);
            let neg = x > p / 2;
            if x != 0 {
                m.push(if neg { p - x } else { x });
            }
            Int { neg, m }
        })
        .collect()
}

// ----------------------------------------------------------------- Kronecker substitution

/// ORs the magnitude `x` shifted by `shift` bits into `out`.
fn or_shifted(out: &mut [u64], x: &[u64], shift: usize) {
    let (l, s) = (shift / 64, (shift % 64) as u32);
    for (i, &v) in x.iter().enumerate() {
        out[l + i] |= v << s;
        if s != 0 && v >> (64 - s) != 0 {
            out[l + i + 1] |= v >> (64 - s);
        }
    }
}

/// The value at `2^s` of the polynomial `c`, of coefficients below `2^(s-1)` in magnitude.
pub(crate) fn pack(c: &[Int], s: usize) -> Int {
    let limbs = (c.len() * s).div_ceil(64) + 1;
    let mut pos = vec![0u64; limbs];
    let mut neg = vec![0u64; limbs];
    let mut any_neg = false;
    for (i, x) in c.iter().enumerate() {
        if x.neg {
            any_neg = true;
            or_shifted(&mut neg, &x.m, i * s);
        } else {
            or_shifted(&mut pos, &x.m, i * s);
        }
    }
    trim(&mut pos);
    trim(&mut neg);
    if !any_neg {
        return Int { neg: false, m: pos };
    }
    let mut r = Int { neg: false, m: pos };
    r.add_signed(&neg, true);
    r
}

/// The `s` bits of `x` from the bit `p`, without zeros at the top.
fn bits_at(x: &[u64], p: usize, s: usize) -> Vec<u64> {
    let n = s.div_ceil(64);
    let (l, sh) = (p / 64, (p % 64) as u32);
    let mut r = vec![0u64; n];
    for (i, o) in r.iter_mut().enumerate() {
        let lo = x.get(l + i).copied().unwrap_or(0);
        let hi = x.get(l + i + 1).copied().unwrap_or(0);
        *o = if sh == 0 {
            lo
        } else {
            (lo >> sh) | (hi << (64 - sh))
        };
    }
    if !s.is_multiple_of(64) {
        r[n - 1] &= (1u64 << (s % 64)) - 1;
    }
    trim(&mut r);
    r
}

/// The digits of `x` in base `2^s`, balanced in `(-2^(s-1), 2^(s-1)]`, the lowest first, without
/// zeros at the top: the polynomial of coefficients below `2^(s-1)` whose value at `2^s` is `x`.
pub(crate) fn unpack(x: &Int, s: usize) -> Vec<Int> {
    let mut out = Vec::new();
    if x.is_zero() {
        return out;
    }
    let total = x.bits() as usize;
    // 2^s and 2^(s-1) as magnitudes.
    let mut full = vec![0u64; s / 64 + 1];
    full[s / 64] = 1u64 << (s % 64);
    let mut half = vec![0u64; (s - 1) / 64 + 1];
    half[(s - 1) / 64] = 1u64 << ((s - 1) % 64);
    let mut carry = false;
    let mut p = 0;
    while p < total || carry {
        let mut v = bits_at(&x.m, p, s);
        if carry {
            add_mag(&mut v, &[1]);
        }
        let d = if cmp_mag(&v, &half) == Ordering::Greater {
            carry = true;
            let mut m = full.clone();
            sub_mag(&mut m, &v);
            Int {
                neg: !x.neg && !m.is_empty(),
                m,
            }
        } else {
            carry = false;
            Int {
                neg: x.neg && !v.is_empty(),
                m: v,
            }
        };
        out.push(d);
        p += s;
    }
    while out.last().is_some_and(Int::is_zero) {
        out.pop();
    }
    out
}

/// `(q, r)` with `a = q·b + r` truncated, as numbers.
fn div_rem(a: &Int, b: &Int) -> (Int, Int) {
    let (q, r) = a.number().div_rem(&b.number());
    (Int::of(&q), Int::of(&r))
}

/// The quotient `a / g` when `g` divides `a` exactly, `None` otherwise, for `g` not zero: by
/// Kronecker substitution at `2^s`, the quotient's coefficients bounded so that the identity of
/// the values is that of the polynomials; first at the size of `a`'s coefficients, then, if the
/// quotient does not fit, at Mignotte's bound on the coefficients of a factor of `a`.
pub(crate) fn divides(a: &[Int], g: &[Int]) -> Option<Vec<Int>> {
    if a.is_empty() {
        return Some(Vec::new());
    }
    if a.len() < g.len() {
        return None;
    }
    let (la, lg) = (a.len(), g.len());
    if lg == 1 {
        let mut q = Vec::with_capacity(la);
        for x in a {
            let (qq, r) = div_rem(x, &g[0]);
            if !r.is_zero() {
                return None;
            }
            q.push(qq);
        }
        return Some(q);
    }
    // Quick refutations: the leading and the constant coefficients.
    if !div_rem(&a[la - 1], &g[lg - 1]).1.is_zero() {
        return None;
    }
    if !g[0].is_zero() && !div_rem(&a[0], &g[0]).1.is_zero() {
        return None;
    }
    let (ba, bg) = (max_bits(a), max_bits(g));
    let log = bitlen(la);
    let first = (ba + log + 8) as usize;
    // Mignotte: a factor q of a has |q|∞ ≤ 2^deg(q) |a|₂.
    let mignotte = (ba + (la - lg + 1) as u64 + log + 1) as usize;
    let last = mignotte + (bg + log + 3) as usize;
    for s in [first, last] {
        let s = s.max((bg + 2) as usize).max((ba + 2) as usize);
        let x = pack(a, s);
        let y = pack(g, s);
        let (q, r) = div_rem(&x, &y);
        if !r.is_zero() {
            return None;
        }
        let q = unpack(&q, s);
        if q.len() != la - lg + 1 {
            if s == last {
                return None;
            }
            continue;
        }
        let bq = max_bits(&q);
        if bq + bg + bitlen(lg.min(q.len())) + 1 < s as u64 {
            return Some(q);
        }
        if s == last {
            return None;
        }
    }
    None
}

/// The working vectors of the divisions that check a candidate: kept from one check to the next.
#[derive(Default)]
struct Work {
    /// The quotient.
    q: Vec<u64>,
    /// The remainder.
    r: Vec<u64>,
    /// The division's working memory.
    scratch: Vec<u64>,
    /// One digit.
    tmp: Vec<u64>,
    /// The base `2^s` the quotient of the last check that held is in, and its sign: 0 when
    /// that check made no quotient (a constant divisor).
    s: usize,
    /// See `s`.
    neg: bool,
}

impl Work {
    /// The quotient of the last check that held, read back: `None` when it made none.
    fn quotient(&self) -> Option<Vec<Int>> {
        if self.s == 0 {
            return None;
        }
        let n = self.q.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
        Some(unpack(
            &Int {
                neg: self.neg,
                m: self.q[..n].to_vec(),
            },
            self.s,
        ))
    }
}

/// The number of the balanced digits of the magnitude `x` in base `2^s` (those of [`unpack`],
/// without the zeros at the top) and the bits of the largest: what a check of a quotient read
/// back needs, without the digits themselves.
fn digits(x: &[u64], s: usize, tmp: &mut Vec<u64>) -> (usize, u64) {
    let n = x.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
    if n == 0 {
        return (0, 0);
    }
    let x = &x[..n];
    let total = 64 * (n - 1) + (64 - x[n - 1].leading_zeros()) as usize;
    // A digit and a carry: at most 2^s.
    let w = s / 64 + 1;
    let full = s.div_ceil(64);
    tmp.clear();
    tmp.resize(w, 0);
    let (hl, hb) = ((s - 1) / 64, (s - 1) % 64);
    let (mut carry, mut p, mut i) = (false, 0, 0);
    let (mut len, mut bits) = (0, 0u64);
    while p < total || carry {
        let (l, sh) = (p / 64, (p % 64) as u32);
        for (k, o) in tmp.iter_mut().enumerate() {
            *o = if k < full {
                let lo = x.get(l + k).copied().unwrap_or(0);
                let hi = x.get(l + k + 1).copied().unwrap_or(0);
                if sh == 0 {
                    lo
                } else {
                    (lo >> sh) | (hi << (64 - sh))
                }
            } else {
                0
            };
        }
        if !s.is_multiple_of(64) {
            tmp[full - 1] &= (1u64 << (s % 64)) - 1;
        }
        if carry {
            for o in tmp.iter_mut() {
                let (v, c) = o.overflowing_add(1);
                *o = v;
                if !c {
                    break;
                }
            }
        }
        // Above 2^(s-1): the digit is the value less 2^s, and a carry goes up.
        let over = (tmp[s / 64] >> (s % 64)) & 1 == 1;
        let half = (tmp[hl] >> hb) & 1 == 1
            && (tmp[hl] & ((1u64 << hb) - 1) != 0 || tmp[..hl].iter().any(|&v| v != 0));
        carry = over || half;
        if carry {
            // 2^s - v, as -v on s bits.
            let mut c = true;
            for o in tmp.iter_mut() {
                let (v, c1) = (!*o).overflowing_add(u64::from(c));
                *o = v;
                c = c1;
            }
            if s.is_multiple_of(64) {
                tmp[w - 1] = 0;
            } else {
                tmp[w - 1] &= (1u64 << (s % 64)) - 1;
            }
        }
        let b = tmp.iter().rposition(|&v| v != 0).map_or(0, |k| {
            64 * k as u64 + u64::from(64 - tmp[k].leading_zeros())
        });
        if b != 0 {
            len = i + 1;
            bits = bits.max(b);
        }
        i += 1;
        p += s;
    }
    (len, bits)
}

/// Whether `y` (not zero) divides `x`.
fn divides_int(x: &Int, y: &Int) -> bool {
    if x.m.len() <= 1 && y.m.len() == 1 {
        return x.m.first().copied().unwrap_or(0).is_multiple_of(y.m[0]);
    }
    div_rem(x, y).1.is_zero()
}

/// Whether `g` (not zero) divides `a` exactly: [`divides`] without the quotient, its division on
/// limbs in the vectors of `w` and the quotient's digits only counted and measured.
fn divides_ok(a: &[Int], g: &[Int], w: &mut Work) -> bool {
    if a.is_empty() {
        return true;
    }
    if a.len() < g.len() {
        return false;
    }
    let (la, lg) = (a.len(), g.len());
    w.s = 0;
    if lg == 1 {
        return a.iter().all(|x| divides_int(x, &g[0]));
    }
    // Quick refutations: the leading and the constant coefficients.
    if !divides_int(&a[la - 1], &g[lg - 1]) {
        return false;
    }
    if !g[0].is_zero() && !divides_int(&a[0], &g[0]) {
        return false;
    }
    let (ba, bg) = (max_bits(a), max_bits(g));
    let log = bitlen(la);
    let first = (ba + log + 8) as usize;
    let mignotte = (ba + (la - lg + 1) as u64 + log + 1) as usize;
    let last = mignotte + (bg + log + 3) as usize;
    for s in [first, last] {
        let s = s.max((bg + 2) as usize).max((ba + 2) as usize);
        let x = pack(a, s);
        let y = pack(g, s);
        nat::div_rem_into(&mut w.q, &mut w.r, &x.m, &y.m, &mut w.scratch);
        if w.r.iter().any(|&l| l != 0) {
            return false;
        }
        let (len, bq) = digits(&w.q, s, &mut w.tmp);
        if len == la - lg + 1 && bq + bg + bitlen(lg.min(len)) + 1 < s as u64 {
            (w.s, w.neg) = (s, x.neg != y.neg);
            return true;
        }
        if s == last {
            return false;
        }
    }
    false
}

/// The positive gcd of two integers; by the binary gcd for words.
fn gcd_int(x: &Int, y: &Int) -> Int {
    if x.m.len() <= 1 && y.m.len() <= 1 {
        let g = gcd_word(
            x.m.first().copied().unwrap_or(0),
            y.m.first().copied().unwrap_or(0),
        );
        return Int {
            neg: false,
            m: if g == 0 { Vec::new() } else { vec![g] },
        };
    }
    if x.m.len() <= 2 && y.m.len() <= 2 {
        return of_wide(crate::math::numbers::gcd_128(wide(x), wide(y)));
    }
    Int::of(&x.number().gcd(&y.number()))
}

/// Whether the coefficients, all of one limb, have the gcd 1 and the leading one is positive:
/// the polynomial is then its own primitive part. (`false` for coefficients of several limbs,
/// which [`primitive`] takes.)
fn is_primitive(c: &[Int]) -> bool {
    if c.last().is_none_or(|x| x.neg) {
        return false;
    }
    let mut g = 0u64;
    for x in c {
        if x.m.len() > 1 {
            return false;
        }
        g = gcd_word(g, x.m.first().copied().unwrap_or(0));
        if g == 1 {
            return true;
        }
    }
    false
}

// ----------------------------------------------------------------- greatest common divisors

/// The binary gcd of two words, `gcd(0, b) = b`.
pub(crate) fn gcd_word(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// [`content_pp_ints`] for the other files of the area: the positive content of `v` (not empty)
/// and the primitive part with a positive leading coefficient.
pub(crate) fn content_pp(v: Vec<Int>) -> (Int, Vec<Int>) {
    content_pp_ints(v)
}

/// The content (the positive gcd of the coefficients) and the primitive part of a positive leading
/// coefficient; for coefficients of one word, by the binary gcd and divisions of words.
fn content_pp_ints(mut v: Vec<Int>) -> (Int, Vec<Int>) {
    let lneg = v.last().is_some_and(|x| x.neg);
    let one = Int {
        neg: false,
        m: vec![1],
    };
    let flip = |v: &mut Vec<Int>| {
        if lneg {
            for x in v.iter_mut() {
                x.neg = !x.neg && !x.is_zero();
            }
        }
    };
    if v.iter().all(|x| x.m.len() <= 1) {
        let mut g = 0u64;
        for x in &v {
            g = gcd_word(g, x.m.first().copied().unwrap_or(0));
            if g == 1 {
                break;
            }
        }
        if g > 1 {
            for x in &mut v {
                if let Some(t) = x.m.first_mut() {
                    *t /= g;
                }
            }
        }
        flip(&mut v);
        let g = if g == 0 {
            Int::default()
        } else {
            Int {
                neg: false,
                m: vec![g],
            }
        };
        return (g, v);
    }
    if v.iter().all(|x| x.m.len() <= 2) {
        // On the two limbs they have: the gcds, and the divisions when it is not 1.
        let g = content_wide(v.iter());
        if g == 1 {
            flip(&mut v);
            return (one, v);
        }
        for x in &mut v {
            let q = wide(x) / g;
            x.m.clear();
            x.m.extend([q as u64, (q >> 64) as u64]);
            trim(&mut x.m);
        }
        flip(&mut v);
        return (of_wide(g), v);
    }
    let mut g = Number::default();
    for x in &v {
        g = g.gcd(&x.number());
        if crate::math::rational::is_one(&g) {
            break;
        }
    }
    if crate::math::rational::is_one(&g) {
        flip(&mut v);
        return (one, v);
    }
    let gs = if lneg { -&g } else { g.clone() };
    let v = v.iter().map(|x| Int::of(&(&x.number() / &gs))).collect();
    (Int::of(&g), v)
}

/// The primitive part of `c` not empty, with a positive leading coefficient.
fn primitive(c: Vec<Int>) -> Vec<Int> {
    content_pp_ints(c).1
}

/// The heuristic gcd of the primitive `a` and `b`, `len a ≥ len b ≥ 2`: `None` when it gives up.
pub(crate) fn heuristic(a: &[Int], b: &[Int]) -> Option<Vec<Int>> {
    heuristic_with(a, b, false).map(|r| r.0)
}

/// [`heuristic`], and with `cofactors` the quotients `a/g` and `b/g` beside the gcd `g`: those
/// of the divisions that check it, read back, where dividing again would cost as much as the gcd
/// on short polynomials. Without, the two are empty.
#[allow(clippy::type_complexity)]
fn heuristic_with(a: &[Int], b: &[Int], cofactors: bool) -> Option<(Vec<Int>, Vec<Int>, Vec<Int>)> {
    let (ba, bb) = (max_bits(a), max_bits(b));
    let log = bitlen(a.len());
    let mut s = (ba.max(bb) + log + 6) as usize;
    let mut w = Work::default();
    for _ in 0..3 {
        let (x, y) = (pack(a, s), pack(b, s));
        if x.is_zero() || y.is_zero() {
            return None;
        }
        let mut gam = Int::default();
        crate::math::numbers::gcd_limbs_into(&mut gam.m, &x.m, &y.m);
        let g = unpack(&gam, s);
        if g.is_empty() {
            return None;
        }
        let g = primitive(g);
        if g.len() == 1 {
            // A constant divides both; the gcd is 1 (the theorem's bound holds for this s).
            return Some(if cofactors {
                (g, a.to_vec(), b.to_vec())
            } else {
                (g, Vec::new(), Vec::new())
            });
        }
        if g.len() <= b.len() {
            let z = pack(&g, s);
            if check(&x, a, &g, &z, s, &mut w) {
                let qa = if cofactors {
                    w.quotient().expect("a quotient")
                } else {
                    Vec::new()
                };
                if check(&y, b, &g, &z, s, &mut w) {
                    let qb = if cofactors {
                        w.quotient().expect("a quotient")
                    } else {
                        Vec::new()
                    };
                    return Some((g, qa, qb));
                }
            }
        }
        s = s * 3 / 2 + 8;
    }
    None
}

/// Whether `g`, of the value `y` at `2^s`, divides `a`, of the value `x` there, by the integers
/// at `2^s` and the bound on the quotient read back.
fn check(x: &Int, a: &[Int], g: &[Int], y: &Int, s: usize, w: &mut Work) -> bool {
    if s < (max_bits(a) + 2) as usize {
        return false;
    }
    nat::div_rem_into(&mut w.q, &mut w.r, &x.m, &y.m, &mut w.scratch);
    if w.r.iter().any(|&l| l != 0) {
        return false;
    }
    let (len, bq) = digits(&w.q, s, &mut w.tmp);
    (w.s, w.neg) = (s, x.neg != y.neg);
    len + g.len() == a.len() + 1 && bq + max_bits(g) + bitlen(g.len().min(len)) + 1 < s as u64
}

/// No modulus has the half gcd below this many coefficients in the divisor ([`Word`]'s
/// crossovers): shorter images do not ask for the engine.
const HALF_GCD_MIN: usize = 500;

/// The gcd of the images `a` and `b` modulo the prime of `m`, in Montgomery's form and not zero,
/// left in `a`, in the form and not monic: Euclid's steps ([`gcd_mont`]), or past the crossover
/// of the modulus the half gcd of the polynomials modulo a word.
fn image_gcd(m: &Nmod, mo: &Mont, a: &mut Vec<u64>, b: &mut Vec<u64>) {
    let short = a.len().min(b.len());
    if short > HALF_GCD_MIN {
        let e = Word::new(m.n);
        if short > e.gcd {
            for x in a.iter_mut().chain(b.iter_mut()) {
                *x = mo.from(*x);
            }
            let mut g = hgcd::gcd(&e, a, b);
            for x in &mut g {
                *x = mo.to(*x);
            }
            *a = g;
            return;
        }
    }
    gcd_mont(m, mo, a, b);
}

/// From this many coefficients a candidate of the multimodular gcd is tried before an image
/// confirms it, when its largest coefficient is [`EARLY_SLACK`] bits below the modulus: the gcd
/// is that small once the primes hold it, and residues that are not the gcd yet are that small
/// in every coefficient by chance once in `2^(EARLY_SLACK·EARLY_MIN)`, when the trial is lost
/// and the primes go on. The trial is due in any case; early, it saves the image.
const EARLY_MIN: usize = 6;

/// See [`EARLY_MIN`].
const EARLY_SLACK: u64 = 8;

/// The bits of the magnitude `m`, without zeros at the top.
fn bits_of(m: &[u64]) -> u64 {
    match m.last() {
        None => 0,
        Some(&t) => 64 * (m.len() as u64 - 1) + u64::from(64 - t.leading_zeros()),
    }
}

/// The multimodular gcd of the primitive parts of `a` and `b`, `len a ≥ len b ≥ 2`, primitive
/// and of a positive leading coefficient.
///
/// `first`: the gcd modulo one prime already known (of polynomials whose primitive parts are
/// those of `a` and `b`, the prime dividing neither leading coefficient), in Montgomery's form
/// and not monic, taken for that prime. Into `cofactors` go the quotients `a/g` and `b/g` of the
/// divisions that check the gcd `g`, when it is not a constant. `guard` for polynomials that
/// may share a content: a long one is looked for and taken out first.
fn modular_with(
    a: &[Int],
    b: &[Int],
    mut first: Option<(u64, Vec<u64>)>,
    mut cofactors: Option<&mut (Vec<Int>, Vec<Int>)>,
    guard: bool,
) -> Vec<Int> {
    let (la, lb) = (a.len(), b.len());
    let lead = gcd_int(&a[la - 1], &b[lb - 1]);
    if guard && lead.m.len() > 1 {
        // The polynomials were not made primitive, and may share a long content, which the
        // candidates would carry through every prime. It divides the leading coefficients' gcd,
        // long here as that of a long common factor is too: what is left of it against the
        // coefficients, one after another, until it fits a word and no longer matters.
        let mut c = lead.number();
        for x in a.iter().chain(b) {
            if c.bits() <= 64 {
                break;
            }
            c = c.gcd(&x.number());
        }
        if c.bits() > 64 {
            let (pa, pb) = (primitive(a.to_vec()), primitive(b.to_vec()));
            return modular_with(&pa, &pb, first, cofactors, false);
        }
    }
    let limbs = a
        .iter()
        .chain(b)
        .map(|x| x.m.len())
        .max()
        .unwrap_or(1)
        .max(lead.m.len());
    let mut h: Vec<Int> = Vec::new();
    let mut m: Vec<u64> = Vec::new();
    let mut deg = usize::MAX;
    let (mut xa, mut xb) = (Vec::with_capacity(la), Vec::with_capacity(lb));
    let (mut pow, mut tmp) = (Vec::new(), Vec::new());
    let mut w = Work::default();
    let mut at = 0;
    loop {
        let block = primes_block(at, 4, false);
        at += block.len();
        for &[p, _] in &block {
            let nm = Nmod::new(p);
            let mo = Mont::new(&nm);
            pow.clear();
            grow_powers(&nm, &mut pow, limbs);
            match first.take() {
                Some((q, g)) if q == p => xa = g,
                _ => {
                    reduce_into(signed(a), &nm, &mo, &pow, &mut xa);
                    reduce_into(signed(b), &nm, &mo, &pow, &mut xb);
                    if xa.len() != la || xb.len() != lb {
                        continue;
                    }
                    image_gcd(&nm, &mo, &mut xa, &mut xb);
                }
            }
            let d = xa.len() - 1;
            if d == 0 {
                return vec![Int {
                    neg: false,
                    m: vec![1],
                }];
            }
            if d > deg {
                continue;
            }
            // Monic, times the gcd of the leading coefficients, out of the form.
            let f = mo.mul(
                mo.to(nm.inv_lead(mo.from(xa[d]))),
                mo.to(mag_mod(&nm, &pow, &lead.m)),
            );
            for x in &mut xa {
                *x = mo.from(mo.mul(*x, f));
            }
            let changed = if d < deg {
                deg = d;
                h = symmetric(&xa, p);
                m.clear();
                m.push(p);
                true
            } else {
                crt_step(&mut h, &mut m, &xa, &nm, &mut pow, &mut tmp)
            };
            // A candidate that still changes is tried all the same when its coefficients are
            // well below the modulus.
            let early = h.len() >= EARLY_MIN && max_bits(&h) + EARLY_SLACK < bits_of(&m);
            if changed && !early {
                continue;
            }
            let cand = if is_primitive(&h) {
                None
            } else {
                Some(primitive(h.clone()))
            };
            let c = cand.as_ref().unwrap_or(&h);
            if !divides_ok(b, c, &mut w) {
                continue;
            }
            let qb = if cofactors.is_some() {
                w.quotient()
            } else {
                None
            };
            if divides_ok(a, c, &mut w) {
                if let Some(out) = cofactors.as_deref_mut() {
                    let quo = |q: Option<Vec<Int>>, of: &[Int]| {
                        q.unwrap_or_else(|| divides(of, c).expect("the gcd divides"))
                    };
                    *out = (quo(w.quotient(), a), quo(qb, b));
                }
                return cand.unwrap_or(h);
            }
        }
    }
}

/// The greatest common divisor of the integer polynomials `a` and `b`, of a positive leading
/// coefficient, both not zero: the gcd of the contents times that of the primitive parts.
pub(crate) fn gcd(a: &[Number], b: &[Number]) -> Vec<Number> {
    let (c, g) = gcd_parts(ints(a), ints(b));
    if c.m == [1] {
        numbers(&g)
    } else {
        let c = c.number();
        g.iter().map(|x| &x.number() * &c).collect()
    }
}

/// `(c, g)` for the integer polynomials `a` and `b`, both not zero: the gcd `c` of their contents
/// and the gcd `g` of their primitive parts, primitive and of a positive leading coefficient.
///
/// The gcd of the contents is the content of all the coefficients, one chain of gcds that ends
/// at the first 1; and when it is 1 the polynomials are taken as they are, not made primitive:
/// the primitive part of what the heuristic gcd and the primes find is the gcd of the primitive
/// parts, and a content that only one of them has costs nothing but its bits.
pub(crate) fn gcd_parts(ia: Vec<Int>, ib: Vec<Int>) -> (Int, Vec<Int>) {
    let c = content_of(ia.iter().chain(&ib));
    if c.m == [1] {
        return (c, gcd_raw(&ia, &ib, false));
    }
    let (pa, pb) = (primitive(ia), primitive(ib));
    (c, gcd_raw(&pa, &pb, false))
}

/// The gcd of the primitive parts of the integer polynomials `a` and `b`, both not zero,
/// primitive and of a positive leading coefficient: [`gcd_parts`] without the contents, for the
/// gcd over the rationals, which is monic.
pub(crate) fn gcd_primitive(ia: &[Int], ib: &[Int]) -> Vec<Int> {
    gcd_raw(ia, ib, true)
}

/// The gcd of the primitive parts of `a` and `b`, which need not be primitive; `guard` when
/// they may share a content, which the multimodular algorithm then looks for if the leading
/// coefficients show that it could be long.
fn gcd_raw(ia: &[Int], ib: &[Int], guard: bool) -> Vec<Int> {
    let one = || {
        vec![Int {
            neg: false,
            m: vec![1],
        }]
    };
    // One prime first where the heuristic gcd would come first (short polynomials) or the
    // coefficients are long; its gcd serves the modular algorithm too.
    let wide = ia.iter().chain(ib).any(|x| x.m.len() > 1);
    let mut first = None;
    if wide || ia.len().max(ib.len()) <= HEURISTIC_MAX_SHORT {
        match coprime_test(ia, ib) {
            // Coprime over the rationals.
            None => return one(),
            Some(f) => first = f,
        }
    }
    let (pa, pb) = if ia.len() >= ib.len() {
        (ia, ib)
    } else {
        (ib, ia)
    };
    if pb.len() == 1 {
        return one();
    }
    if pa == pb {
        return primitive(pa.to_vec());
    }
    if choose_heuristic(pa, pb)
        && let Some(g) = heuristic(pa, pb)
    {
        return g;
    }
    modular_with(pa, pb, first, None, guard)
}

/// `(g, a/g, b/g)` for the primitive integer polynomials `a` and `b`, both not zero: their gcd,
/// primitive and of a positive leading coefficient, and the exact quotients by it. No contents are
/// looked for, and the quotients are those the heuristic gcd checked its candidate by when it is
/// the heuristic gcd that finds it; divisions otherwise.
pub(crate) fn gcd_cofactors(ia: Vec<Int>, ib: Vec<Int>) -> (Vec<Int>, Vec<Int>, Vec<Int>) {
    let one = || {
        vec![Int {
            neg: false,
            m: vec![1],
        }]
    };
    let wide = ia.iter().chain(&ib).any(|x| x.m.len() > 1);
    let mut first = None;
    if wide || ia.len().max(ib.len()) <= HEURISTIC_MAX_SHORT {
        match coprime_test(&ia, &ib) {
            None => return (one(), ia, ib),
            Some(f) => first = f,
        }
    }
    if ia.len().min(ib.len()) == 1 {
        return (one(), ia, ib);
    }
    if ia == ib {
        return (ia, one(), one());
    }
    let swap = ia.len() < ib.len();
    let (pa, pb) = if swap { (&ib, &ia) } else { (&ia, &ib) };
    if choose_heuristic(pa, pb)
        && let Some((g, qa, qb)) = heuristic_with(pa, pb, true)
    {
        return if swap { (g, qb, qa) } else { (g, qa, qb) };
    }
    let mut q = (Vec::new(), Vec::new());
    let g = modular_with(pa, pb, first, Some(&mut q), false);
    if g.len() == 1 {
        return (g, ia, ib);
    }
    let (qa, qb) = q;
    if swap { (g, qb, qa) } else { (g, qa, qb) }
}

/// The magnitude of an integer of at most two limbs.
#[inline]
fn wide(x: &Int) -> u128 {
    match *x.m.as_slice() {
        [] => 0,
        [l] => u128::from(l),
        [l, h, ..] => u128::from(h) << 64 | u128::from(l),
    }
}

/// The positive gcd of the integers `c`, each of at most two limbs: without a number of them.
fn content_wide<'a>(c: impl Iterator<Item = &'a Int>) -> u128 {
    let mut g = 0u128;
    for x in c {
        g = crate::math::numbers::gcd_128(g, wide(x));
        if g == 1 {
            break;
        }
    }
    g
}

/// The integer of the magnitude `x`, not negative.
fn of_wide(x: u128) -> Int {
    let mut m = vec![x as u64, (x >> 64) as u64];
    trim(&mut m);
    Int { neg: false, m }
}

/// The positive gcd of the integers `c`: on words while they all fit one, on numbers otherwise.
fn content_of<'a>(c: impl Iterator<Item = &'a Int> + Clone) -> Int {
    if c.clone().all(|x| x.m.len() <= 1) {
        let mut g = 0u64;
        for x in c {
            g = gcd_word(g, x.m.first().copied().unwrap_or(0));
            if g == 1 {
                break;
            }
        }
        return Int {
            neg: false,
            m: if g == 0 { Vec::new() } else { vec![g] },
        };
    }
    if c.clone().all(|x| x.m.len() <= 2) {
        return of_wide(content_wide(c));
    }
    let mut g = Number::default();
    for x in c {
        g = g.gcd(&x.number());
        if crate::math::rational::is_one(&g) {
            break;
        }
    }
    Int::of(&g)
}

/// Whether `a` and `b` (not zero) have a common factor over the rationals, by their images
/// modulo a prime that divides neither leading coefficient: `None` when their gcd there is a
/// constant, which shows them coprime (the degree of the gcd modulo such a prime is at least that
/// over the rationals). Otherwise that prime and its gcd (in Montgomery's form, not monic), for
/// the modular algorithm, or `Some(None)` when nothing was learnt: a constant among them, or the
/// first two primes each dividing a leading coefficient.
#[allow(clippy::option_option)]
fn coprime_test(ia: &[Int], ib: &[Int]) -> Option<Option<(u64, Vec<u64>)>> {
    let (la, lb) = (ia.len(), ib.len());
    if la < 2 || lb < 2 {
        return Some(None);
    }
    let limbs = ia.iter().chain(ib).map(|x| x.m.len()).max().unwrap_or(1);
    let (mut xa, mut xb) = (Vec::with_capacity(la), Vec::with_capacity(lb));
    let mut pow = Vec::new();
    for &[p, _] in &primes_block(0, 2, false) {
        let nm = Nmod::new(p);
        let mo = Mont::new(&nm);
        pow.clear();
        grow_powers(&nm, &mut pow, limbs);
        reduce_into(signed(ia), &nm, &mo, &pow, &mut xa);
        reduce_into(signed(ib), &nm, &mo, &pow, &mut xb);
        if xa.len() != la || xb.len() != lb {
            continue;
        }
        image_gcd(&nm, &mo, &mut xa, &mut xb);
        return if xa.len() == 1 {
            None
        } else {
            Some(Some((p, xa)))
        };
    }
    Some(None)
}

/// Up to this length the coprime test by one prime comes first, whatever the coefficients, and the
/// heuristic gcd for coefficients below [`HEURISTIC_SHORT_BITS`] bits.
pub(crate) const HEURISTIC_MAX_SHORT: usize = 8;
/// From this many bits in the coefficients the heuristic gcd is tried first only up to
/// [`HEURISTIC_MAX_WIDE`] coefficients.
const HEURISTIC_SHORT_BITS: u64 = 512;
/// See [`HEURISTIC_SHORT_BITS`].
const HEURISTIC_MAX_WIDE: usize = 5;

/// Whether the heuristic gcd is tried first, by the measured crossovers (Apple M4, against the
/// multimodular algorithm on the pseudo-remainders modulo primes below 2^62): only for the
/// shortest polynomials (up to 8 coefficients, 5 for coefficients from 512 bits, where the primes'
/// images cost less than the long integers' gcd), and for long ones of short coefficients (at
/// most 48 bits from 200 coefficients), where one gcd of integers beats a few hundred steps modulo
/// each of two primes. (At 64 bits and 1000 coefficients the heuristic gcd is 15% faster with a
/// common factor but 1.75 times slower on coprime polynomials, which one prime settles.)
fn choose_heuristic(a: &[Int], b: &[Int]) -> bool {
    let bits = max_bits(a).max(max_bits(b));
    let len = a.len();
    let short = if bits >= HEURISTIC_SHORT_BITS {
        HEURISTIC_MAX_WIDE
    } else {
        HEURISTIC_MAX_SHORT
    };
    len <= short || (bits <= 48 && len >= 200)
}

// ----------------------------------------------------------------- resultants

/// An upper bound on `log2 |c|₂`, from the top two limbs of each coefficient.
fn log2_norm<'a>(c: impl Iterator<Item = &'a [u64]>) -> f64 {
    let logs: Vec<f64> = c
        .filter(|x| !x.is_empty())
        .map(|x| {
            let n = x.len();
            let top = x[n - 1] as f64;
            let next = if n >= 2 { x[n - 2] as f64 } else { 0.0 };
            // (top + next/2^64 + 1/2^64) 2^(64(n-1)), rounded up.
            ((top + (next + 1.0) / 18_446_744_073_709_551_616.0).log2() + 64.0 * (n - 1) as f64)
                * (1.0 + 1e-12)
                + 1e-9
        })
        .collect();
    let mx = logs.iter().copied().fold(f64::MIN, f64::max);
    if logs.is_empty() {
        return 0.0;
    }
    let sum: f64 = logs.iter().map(|&l| (2.0 * (l - mx)).exp2()).sum();
    mx + 0.5 * sum.log2() + 1e-9
}

/// The resultant of the integer polynomials `a` and `b`, both of degree at least 1: modulo the
/// primes below `2^62` that divide neither leading coefficient, until their product passes twice
/// Hadamard's bound `|a|₂^deg b · |b|₂^deg a`, joined by the Chinese remainder theorem.
pub(crate) fn resultant(a: &[Number], b: &[Number]) -> Number {
    let (la, lb) = (a.len(), b.len());
    let (a, b) = (Flat::of(a), Flat::of(b));
    let bound = (lb - 1) as f64 * log2_norm(a.mags()) + (la - 1) as f64 * log2_norm(b.mags()) + 2.0;
    let limbs = a.limbs.max(b.limbs);
    // The primes are all within 2^-30 of 62 bits.
    let want = (bound / 61.99) as usize + 1;
    let joined = want <= GARNER_MAX;
    let mut primes: Vec<u64> = Vec::with_capacity(want);
    let mut cinv: Vec<u64> = Vec::with_capacity(want);
    let mut res: Vec<u64> = Vec::with_capacity(want);
    let (mut xa, mut xb) = (Vec::with_capacity(la), Vec::with_capacity(lb));
    let mut pow: Vec<u64> = Vec::new();
    // Whether the primes taken are the first of the cache, none passed over.
    let mut first = true;
    let mut bits = 0.0;
    let mut at = 0;
    'primes: loop {
        let block = primes_block(at, want.saturating_sub(res.len()).max(1), joined);
        at += block.len();
        for &[p, c] in &block {
            if bits > bound {
                break 'primes;
            }
            let m = Nmod::new(p);
            let mo = Mont::new(&m);
            if limbs > 1 {
                pow.clear();
                grow_powers(&m, &mut pow, limbs);
            }
            a.reduce(&m, &mo, &pow, &mut xa);
            b.reduce(&m, &mo, &pow, &mut xb);
            if xa.len() != la || xb.len() != lb {
                first = false;
                continue;
            }
            res.push(mo.from(resultant_mont(&m, &mo, &mut xa, &mut xb)));
            primes.push(p);
            cinv.push(c);
            bits += (p as f64).log2();
        }
        if bits > bound {
            break;
        }
    }
    if joined && first && primes.len() <= GARNER_MAX {
        return garner(&primes, &cinv, &res);
    }
    let cong: Vec<(Number, Number)> = res
        .iter()
        .zip(&primes)
        .map(|(&r, &p)| (Number::from(r), Number::from(p)))
        .collect();
    let (x, m) = Number::crt(&cong).expect("coprime moduli");
    // The symmetric residue.
    let half = &m >> 1usize;
    if x > half { &x - &m } else { x }
}

/// `(s, t, r)` with `s·a + t·b = r`, `r = res(a, b)` not zero, `deg s < deg b`, `deg t < deg a`,
/// for the coprime integer polynomials `a` and `b` of degree at least 1: the cofactors and the
/// resultant modulo primes below `2^62`, one pass of Euclid's sequence each
/// ([`xgcd_res_mont`]), joined by the Chinese remainder theorem past Hadamard's bound, which
/// bounds every minor of the Sylvester matrix and so the coefficients of `s` and `t` (Cramer's
/// rule). The primes that divide the resultant are passed over. While none is, the inverse that
/// joins a prime to those before it is the one kept from call to call.
pub(crate) fn xgcd_coprime(a: &[Int], b: &[Int]) -> (Vec<Number>, Vec<Number>, Number) {
    let (la, lb) = (a.len(), b.len());
    let (a, b) = (Flat::of_ints(a), Flat::of_ints(b));
    let bound = (lb - 1) as f64 * log2_norm(a.mags()) + (la - 1) as f64 * log2_norm(b.mags()) + 2.0;
    let limbs = a.limbs.max(b.limbs);
    let want = (bound / 61.99) as usize + 1;
    let kept = want <= INVERSES_MAX;
    let mut hs: Vec<Int> = Vec::new();
    let mut ht: Vec<Int> = Vec::new();
    let mut hr: Vec<Int> = Vec::new();
    let mut m: Vec<u64> = Vec::new();
    let (mut xa, mut xb) = (Vec::with_capacity(la), Vec::with_capacity(lb));
    let (mut pow, mut tmp) = (Vec::new(), Vec::new());
    let mut w = Cols::default();
    // Whether the primes taken are the first of the cache, none passed over.
    let mut first = true;
    let mut bits = 0.0;
    let (mut at, mut taken) = (0, 0usize);
    'primes: loop {
        let block = primes_block(at, want.saturating_sub(taken).max(1), kept);
        at += block.len();
        for &[p, c] in &block {
            if bits > bound {
                break 'primes;
            }
            let nm = Nmod::new(p);
            let mo = Mont::new(&nm);
            pow.clear();
            grow_powers(&nm, &mut pow, limbs);
            a.reduce(&nm, &mo, &pow, &mut xa);
            b.reduce(&nm, &mo, &pow, &mut xb);
            if xa.len() != la || xb.len() != lb {
                first = false;
                continue;
            }
            let Some(r) = xgcd_res_mont(&nm, &mo, &mut xa, &mut xb, &mut w) else {
                first = false;
                continue;
            };
            w.s.resize(lb - 1, 0);
            w.t.resize(la - 1, 0);
            if m.is_empty() {
                hs = symmetric_for(&w.s, p, want + 1);
                ht = symmetric_for(&w.t, p, want + 1);
                hr = symmetric_for(&[r], p, want + 1);
                m.push(p);
            } else {
                grow_powers(&nm, &mut pow, m.len() + 2);
                let minv = if kept && first {
                    c
                } else {
                    nm.inv_lead(mag_mod(&nm, &pow, &m))
                };
                crt_apply(&mut hs, &m, &w.s, &nm, &pow, &mut tmp, minv);
                crt_apply(&mut ht, &m, &w.t, &nm, &pow, &mut tmp, minv);
                crt_apply(&mut hr, &m, &[r], &nm, &pow, &mut tmp, minv);
                mul_add_1(&mut m, p, 0);
            }
            taken += 1;
            bits += (p as f64).log2();
        }
        if bits > bound {
            break;
        }
    }
    (numbers(&hs), numbers(&ht), hr[0].number())
}

/// Up to this many primes a multimodular algorithm asks the cache for the inverses that join
/// each prime to those before it: they cost the cache a product of all the primes before, once.
const INVERSES_MAX: usize = 1024;
