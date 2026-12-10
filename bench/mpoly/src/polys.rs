//! The coefficient types of the harness, operands made from a seed, and the texts of
//! polynomials that the tools read and write.
use crate::Rng;
use a::math::mpoly::{GcdCoefficient, MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;
use std::collections::HashSet;

/// `2^62 - 57`.
pub const P62: u64 = 4_611_686_018_427_387_847;
/// The small prime, and the first of the Gröbner bases.
pub const P16: u64 = 65521;
/// `2^31 - 1`, the largest prime Singular has.
pub const P31: u64 = 2_147_483_647;
/// `2^127 - 1`, the prime of more than one word.
pub const P127: &str = "170141183460469231731687303715884105727";

/// A coefficient type of `a::math::mpoly` with its kind in csrc/refs_flint.c.
pub trait Co: GcdCoefficient + 'static {
    const KIND: i32;
    /// The coefficient of a decimal text (`-12`; `3/4` over the rationals).
    fn text(ring: &Ring<Self>, s: &str) -> Self;
    fn show(&self) -> String;
    /// A coefficient that is not 0, for an operand.
    fn random(ring: &Ring<Self>, rng: &mut Rng) -> Self;
    /// The associate that every tool's result is brought to before a comparison: monic over a
    /// field, primitive with a positive leading coefficient over the integers.
    fn normal(p: &MPolynomial<Self>) -> MPolynomial<Self> {
        p.to_monic().unwrap_or_else(|| p.clone())
    }
}

fn int(s: &str) -> Number {
    s.parse().unwrap_or_else(|_| panic!("not an integer: {s}"))
}

fn small(rng: &mut Rng) -> i64 {
    let v = 1 + rng.below(99) as i64;
    if rng.next() & 1 == 0 { v } else { -v }
}

impl Co for Number {
    const KIND: i32 = 0;
    fn text(_: &Ring<Number>, s: &str) -> Number {
        int(s)
    }
    fn show(&self) -> String {
        self.to_string()
    }
    fn random(_: &Ring<Number>, rng: &mut Rng) -> Number {
        Number::from(small(rng))
    }
    fn normal(p: &MPolynomial<Number>) -> MPolynomial<Number> {
        let (q, zero) = (p.primitive_part(), Number::from(0));
        if q.leading_coeff().is_some_and(|c| *c < zero) { -q } else { q }
    }
}

impl Co for Rational {
    const KIND: i32 = 1;
    fn text(_: &Ring<Rational>, s: &str) -> Rational {
        let (n, d) = s.split_once('/').unwrap_or((s, "1"));
        Rational::new(int(n), int(d))
    }
    fn show(&self) -> String {
        self.to_string()
    }
    fn random(_: &Ring<Rational>, rng: &mut Rng) -> Rational {
        Rational::new(Number::from(small(rng)), Number::from(1 + rng.below(9)))
    }
}

impl Co for u64 {
    const KIND: i32 = 2;
    fn text(ring: &Ring<u64>, s: &str) -> u64 {
        ring.coefficient(&int(s))
    }
    fn show(&self) -> String {
        self.to_string()
    }
    fn random(ring: &Ring<u64>, rng: &mut Rng) -> u64 {
        let p: u64 = ring.characteristic().to_string().parse().unwrap();
        1 + rng.below(p - 1)
    }
}

impl Co for Residue {
    const KIND: i32 = 3;
    fn text(ring: &Ring<Residue>, s: &str) -> Residue {
        ring.coefficient(&int(s))
    }
    fn show(&self) -> String {
        self.value().to_string()
    }
    fn random(ring: &Ring<Residue>, rng: &mut Rng) -> Residue {
        // 124 random bits and 1: below 2^127 - 1 and not 0
        let v = (((rng.next() >> 2) as u128) << 62) | (rng.next() >> 2) as u128 | 1;
        Self::text(ring, &v.to_string())
    }
}

pub fn names(nv: usize) -> Vec<String> {
    (0..nv).map(|i| format!("x{i}")).collect()
}

fn refs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

pub fn ring_z(nv: usize, order: Order) -> Ring<Number> {
    Ring::new(&refs(&names(nv)), order)
}
pub fn ring_q(nv: usize, order: Order) -> Ring<Rational> {
    Ring::new(&refs(&names(nv)), order)
}
pub fn ring_p62(nv: usize, order: Order) -> Ring<u64> {
    Ring::modulo(&refs(&names(nv)), order, P62).unwrap()
}
pub fn ring_p16(nv: usize, order: Order) -> Ring<u64> {
    Ring::modulo(&refs(&names(nv)), order, P16).unwrap()
}
pub fn ring_p31(nv: usize, order: Order) -> Ring<u64> {
    Ring::modulo(&refs(&names(nv)), order, P31).unwrap()
}
pub fn ring_p127(nv: usize, order: Order) -> Ring<Residue> {
    Ring::modulo_number(&refs(&names(nv)), order, &P127.parse::<Number>().unwrap()).unwrap()
}

/// `terms` different monomials with every exponent below `below[v]`, random coefficients.
pub fn sparse<T: Co>(ring: &Ring<T>, rng: &mut Rng, terms: usize, below: &[u64]) -> MPolynomial<T> {
    let mut seen = HashSet::new();
    let mut list = Vec::with_capacity(terms);
    while list.len() < terms {
        let e: Vec<u64> = below.iter().map(|&b| rng.below(b)).collect();
        if seen.insert(e.clone()) {
            list.push((T::random(ring, rng), e));
        }
    }
    ring.from_terms(&list)
}

/// Every monomial of the degrees at most `degs`, each kept with the probability `keep` in 256;
/// the corner monomial is always there, so the degrees are those asked for.
pub fn dense<T: Co>(ring: &Ring<T>, rng: &mut Rng, degs: &[u64], keep: u64) -> MPolynomial<T> {
    let mut list = Vec::new();
    let mut e = vec![0u64; degs.len()];
    loop {
        if e == degs || rng.below(256) < keep {
            list.push((T::random(ring, rng), e.clone()));
        }
        let mut v = 0;
        while v < e.len() && e[v] == degs[v] {
            e[v] = 0;
            v += 1;
        }
        if v == e.len() {
            break;
        }
        e[v] += 1;
    }
    ring.from_terms(&list)
}

/// `1 + x0 + x1 + …` of all the ring's variables.
pub fn one_plus_vars<T: Co>(ring: &Ring<T>) -> MPolynomial<T> {
    (0..ring.variables()).fold(ring.one(), |s, v| &s + &ring.var(v))
}

/// The polynomial with its leading coefficient put to 1.
pub fn lead_one<T: Co>(p: &MPolynomial<T>) -> MPolynomial<T> {
    let ring = p.ring();
    &p.tail() + &ring.term(T::text(ring, "1"), &p.leading_exponents().unwrap())
}

/// The text every tool reads: expanded, each monomial once, `+3*x0^2*x1-5`.
pub fn text_of<T: Co>(p: &MPolynomial<T>) -> String {
    let mut out = String::new();
    for (c, e) in p.terms() {
        let c = c.show();
        if !c.starts_with('-') && !out.is_empty() {
            out.push('+');
        }
        out.push_str(&c);
        for (v, &k) in e.iter().enumerate() {
            if k == 1 {
                out.push_str(&format!("*x{v}"));
            } else if k > 1 {
                out.push_str(&format!("*x{v}^{k}"));
            }
        }
    }
    if out.is_empty() { "0".into() } else { out }
}

/// The terms of a polynomial a tool wrote in the variables `x0, x1, …`: coefficients as texts
/// (`-3`, `5/7`) and exponents, in the tool's sequence; the first `limit` terms only.
pub fn parse_terms(text: &str, nv: usize, limit: usize) -> Result<Vec<(String, Vec<u64>)>, String> {
    let s: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let bad = |at: usize| format!("cannot read the polynomial at {at}: {}", String::from_utf8_lossy(&s[at..s.len().min(at + 40)]));
    let digits = |at: &mut usize| {
        let from = *at;
        while *at < s.len() && s[*at].is_ascii_digit() {
            *at += 1;
        }
        String::from_utf8_lossy(&s[from..*at]).into_owned()
    };
    let mut terms = Vec::new();
    let mut at = 0;
    while at < s.len() && terms.len() < limit {
        let mut c = String::new();
        if s[at] == b'-' {
            c.push('-');
            at += 1;
        } else if s[at] == b'+' {
            at += 1;
        }
        let mut e = vec![0u64; nv];
        let mut number = String::new();
        loop {
            if at < s.len() && s[at] == b'x' {
                at += 1;
                let v: usize = digits(&mut at).parse().map_err(|_| bad(at))?;
                let mut k = 1;
                if at < s.len() && s[at] == b'^' {
                    at += 1;
                    k = digits(&mut at).parse().map_err(|_| bad(at))?;
                }
                if v >= nv {
                    return Err(bad(at));
                }
                e[v] += k;
            } else {
                let n = digits(&mut at);
                if n.is_empty() || !number.is_empty() {
                    return Err(bad(at));
                }
                number = n;
                if at < s.len() && s[at] == b'/' {
                    at += 1;
                    number.push('/');
                    number.push_str(&digits(&mut at));
                }
            }
            if at < s.len() && s[at] == b'*' {
                at += 1;
            } else {
                break;
            }
        }
        if at < s.len() && s[at] != b'+' && s[at] != b'-' {
            return Err(bad(at));
        }
        c.push_str(if number.is_empty() { "1" } else { &number });
        terms.push((c, e));
    }
    Ok(terms)
}

/// The polynomial of our ring that a tool wrote.
pub fn parse_poly<T: Co>(ring: &Ring<T>, text: &str) -> Result<MPolynomial<T>, String> {
    let terms: Vec<(T, Vec<u64>)> =
        parse_terms(text, ring.variables(), usize::MAX)?.into_iter().map(|(c, e)| (T::text(ring, &c), e)).collect();
    Ok(ring.from_terms(&terms))
}
