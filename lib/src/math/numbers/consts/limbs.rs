//! Magnitudes as native limbs, the least significant first, without zero limbs at the top: the
//! integers of the constants' series, and of the floats that are rounded from them.

use crate::math::numbers::{ByteOrder, Magnitude, Number, nat};
use core::cmp::Ordering;

/// Drops the zero limbs at the top of `v`.
#[inline]
pub(crate) fn trim(v: &mut Vec<u64>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

/// The number of bits of the magnitude `m`, 0 for zero; `m` without zero limbs at the top.
#[inline]
pub(crate) fn bit_len(m: &[u64]) -> u64 {
    match m.last() {
        None => 0,
        Some(&top) => {
            debug_assert!(top != 0);
            64 * (m.len() as u64 - 1) + u64::from(64 - top.leading_zeros())
        }
    }
}

/// The number of zero bits at the bottom of the magnitude `m`, which is not zero.
#[inline]
pub(crate) fn trailing_zeros(m: &[u64]) -> u64 {
    let k = m
        .iter()
        .position(|&x| x != 0)
        .expect("a magnitude that is not zero");
    64 * k as u64 + u64::from(m[k].trailing_zeros())
}

/// `m·2^s`, without zero limbs at the top.
pub(crate) fn shl(m: &[u64], s: u64) -> Vec<u64> {
    if m.is_empty() {
        return Vec::new();
    }
    let (k, b) = ((s / 64) as usize, (s % 64) as u32);
    let mut r = Vec::with_capacity(m.len() + k + 1);
    r.resize(k, 0);
    if b == 0 {
        r.extend_from_slice(m);
    } else {
        let mut carry = 0u64;
        for &x in m {
            r.push(x << b | carry);
            carry = x >> (64 - b);
        }
        r.push(carry);
    }
    trim(&mut r);
    r
}

/// `floor(m·2^-s)`, without zero limbs at the top.
pub(crate) fn shr(m: &[u64], s: u64) -> Vec<u64> {
    let (k, b) = ((s / 64) as usize, (s % 64) as u32);
    if k >= m.len() {
        return Vec::new();
    }
    let m = &m[k..];
    let mut r = Vec::with_capacity(m.len());
    if b == 0 {
        r.extend_from_slice(m);
    } else {
        for i in 0..m.len() {
            let hi = m.get(i + 1).map_or(0, |&x| x << (64 - b));
            r.push(m[i] >> b | hi);
        }
    }
    trim(&mut r);
    r
}

/// The order of the magnitudes `a` and `b`, both without zero limbs at the top.
#[inline]
pub(crate) fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

/// `a + b`.
pub(crate) fn add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut r = Vec::with_capacity(a.len() + 1);
    r.extend_from_slice(a);
    if nat::add_assign(&mut r, b) {
        r.push(1);
    }
    r
}

/// `a - b` for `a >= b`, without zero limbs at the top.
pub(crate) fn sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    debug_assert!(cmp(a, b) != Ordering::Less);
    let mut r = a.to_vec();
    let borrow = nat::sub_assign(&mut r, b);
    debug_assert!(!borrow);
    trim(&mut r);
    r
}

/// `a·b`, without zero limbs at the top.
pub(crate) fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut r = Vec::new();
    let mut scratch = Vec::new();
    if core::ptr::eq(a, b) {
        nat::sqr_into(&mut r, a, &mut scratch);
    } else {
        nat::mul_into(&mut r, a, b, &mut scratch);
    }
    trim(&mut r);
    r
}

/// The magnitude of `n` as limbs.
pub(crate) fn of_number(n: &Number) -> Vec<u64> {
    let m = Magnitude::of(n);
    let b = m.bytes;
    let mut r = Vec::with_capacity(b.len().div_ceil(8));
    // Eight bytes at a time from the least significant end; the bytes are significant, so the
    // top limb is not zero.
    if m.big_endian {
        let (rest, whole) = b.as_rchunks::<8>();
        r.extend(whole.iter().rev().map(|c| u64::from_be_bytes(*c)));
        if !rest.is_empty() {
            let mut t = [0u8; 8];
            t[8 - rest.len()..].copy_from_slice(rest);
            r.push(u64::from_be_bytes(t));
        }
    } else {
        let (whole, rest) = b.as_chunks::<8>();
        r.extend(whole.iter().map(|c| u64::from_le_bytes(*c)));
        if !rest.is_empty() {
            let mut t = [0u8; 8];
            t[..rest.len()].copy_from_slice(rest);
            r.push(u64::from_le_bytes(t));
        }
    }
    debug_assert!(r.last() != Some(&0));
    r
}

/// The number of the magnitude `m` and the sign `negative`, in the byte order `order`, in the
/// shortest form; zero is never negative.
pub(crate) fn to_number(m: &[u64], negative: bool, order: ByteOrder) -> Number {
    let Some(t) = m.iter().rposition(|&w| w != 0) else {
        return Number {
            value: vec![0],
            negative: false,
            byte_order: order,
        };
    };
    // The bytes of the top limb that are significant, one to eight.
    let top = m[t];
    let tb = 8 - (top.leading_zeros() / 8) as usize;
    // Written once, into a vector of the exact length: the whole limbs by an iterator of known
    // length (which the standard library extends with as a copy), the top limb's bytes apart.
    let mut v = Vec::with_capacity(8 * t + tb);
    if order == ByteOrder::BigEndian {
        v.extend_from_slice(&top.to_be_bytes()[8 - tb..]);
        v.extend(m[..t].iter().rev().flat_map(|w| w.to_be_bytes()));
    } else {
        v.extend(m[..t].iter().flat_map(|w| w.to_le_bytes()));
        v.extend_from_slice(&top.to_le_bytes()[..tb]);
    }
    Number {
        value: v,
        negative,
        byte_order: order,
    }
}
