//! The resultants and the discriminants of `MPolynomial<T>`: against the determinant of
//! Sylvester's matrix, their identities, the conventions, and FLINT's results.

use super::support::{FlintCase, Gen, Kind, MIRI, NAMES, flint, orders, random, rounds};
use a::math::mpoly::{MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;

/// The coefficient of the power `k` of the variable `v`.
fn part<T: Kind>(p: &MPolynomial<T>, v: usize, k: u64) -> MPolynomial<T> {
    p.coefficients_in(v)
        .into_iter()
        .find(|(e, _)| *e == k)
        .map_or_else(|| p.ring().zero(), |(_, c)| c)
}

/// The determinant of Sylvester's matrix of `a` and `b`, of the degrees `m` and `n` in the
/// variable `v`: `n` rows of the coefficients of `a` and `m` of those of `b`, by an elimination
/// without fractions (Bareiss).
fn sylvester<T: Kind>(a: &MPolynomial<T>, b: &MPolynomial<T>, v: usize) -> MPolynomial<T> {
    let ring = a.ring();
    let (m, n) = (a.degree(v).unwrap() as usize, b.degree(v).unwrap() as usize);
    let size = m + n;
    let mut rows = vec![vec![ring.zero(); size]; size];
    for (i, row) in rows.iter_mut().enumerate() {
        let (p, d, at) = if i < n { (a, m, i) } else { (b, n, i - n) };
        for k in 0..=d {
            row[at + k] = part(p, v, (d - k) as u64);
        }
    }
    let mut negative = false;
    let mut last = ring.one();
    for k in 0..size.saturating_sub(1) {
        let Some(pivot) = (k..size).find(|&i| !rows[i][k].is_zero()) else {
            return ring.zero();
        };
        if pivot != k {
            rows.swap(pivot, k);
            negative = !negative;
        }
        for i in k + 1..size {
            for j in k + 1..size {
                let x = &(&rows[i][j] * &rows[k][k]) - &(&rows[i][k] * &rows[k][j]);
                rows[i][j] = x.div_exact(&last).unwrap();
            }
        }
        last = rows[k][k].clone();
    }
    let det = rows[size - 1][size - 1].clone();
    if negative { -det } else { det }
}

/// Random polynomials of positive degrees in `v`.
fn pair<T: Kind>(
    g: &mut Gen,
    ring: &Ring<T>,
    v: usize,
    terms: u64,
    top: u64,
) -> (MPolynomial<T>, MPolynomial<T>) {
    let mut one = || loop {
        let p = random(g, ring, terms, top);
        if p.degree(v).unwrap() > 0 {
            return p;
        }
    };
    (one(), one())
}

fn determinants<T: Kind>(g: &mut Gen, n: usize, terms: u64, top: u64) {
    for order in orders(n) {
        for ring in T::rings(&NAMES[..n], &order) {
            for v in 0..n {
                let (a, b) = pair(g, &ring, v, terms, top);
                let r = a.resultant(&b, v);
                assert_eq!(r, sylvester(&a, &b, v), "res({a}, {b}) in {v}");
                assert!(r.degree(v).is_none_or(|d| d == 0));
                if MIRI {
                    return;
                }
            }
        }
    }
}

#[test]
fn resultants_are_sylvester_determinants() {
    let mut g = Gen(0x5eed_0101);
    determinants::<Number>(&mut g, 2, 4, 3);
    determinants::<u64>(&mut g, 2, 4, 3);
    if MIRI {
        return;
    }
    determinants::<Number>(&mut g, 1, 4, 5);
    determinants::<Number>(&mut g, 3, 3, 2);
    determinants::<Rational>(&mut g, 2, 3, 2);
    determinants::<u64>(&mut g, 1, 4, 5);
    determinants::<u64>(&mut g, 3, 3, 2);
    determinants::<Residue>(&mut g, 2, 3, 3);
    determinants::<Residue>(&mut g, 3, 3, 2);
}

fn identities<T: Kind>(g: &mut Gen, n: usize) {
    for ring in T::rings(&NAMES[..n], &Order::GradedRevLex) {
        for _ in 0..rounds(2) {
            let v = g.below(n as u64) as usize;
            let (a, b) = pair(g, &ring, v, 3, 2);
            let (c, _) = pair(g, &ring, v, 3, 2);
            let r = a.resultant(&b, v);
            // The product, and the exchange of the operands.
            assert_eq!(a.resultant(&(&b * &c), v), &r * &a.resultant(&c, v));
            assert_eq!((&a * &c).resultant(&b, v), &r * &c.resultant(&b, v));
            let (m, k) = (a.degree(v).unwrap(), b.degree(v).unwrap());
            let back = b.resultant(&a, v);
            assert_eq!(if m * k % 2 == 1 { -back } else { back }, r);
            // It vanishes exactly where there is a common divisor with the variable.
            let common = a.gcd(&b).degree(v).unwrap() > 0;
            assert_eq!(r.is_zero(), common, "res({a}, {b}) in {v}");
            assert!((&a * &c).resultant(&(&b * &c), v).is_zero());
            // The discriminant of a product.
            let (da, db) = (a.discriminant(v), b.discriminant(v));
            assert_eq!(
                (&a * &b).discriminant(v),
                &(&da * &db) * &(&r * &r),
                "disc({a}·{b})"
            );
            if MIRI {
                return;
            }
        }
    }
}

#[test]
fn resultants_hold_their_identities() {
    let mut g = Gen(0x5eed_0102);
    identities::<Number>(&mut g, 2);
    if MIRI {
        return;
    }
    identities::<Number>(&mut g, 3);
    identities::<Rational>(&mut g, 2);
    identities::<u64>(&mut g, 2);
    identities::<u64>(&mut g, 3);
    identities::<Residue>(&mut g, 2);
}

#[test]
fn the_conventions_are_those_of_one_variable() {
    let r = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let p = |s: &str| r.parse(s).unwrap();
    let (a, b) = (p("x^2*y + 3*x - 2"), p("2*x^3 - y^2"));
    // 0 with 0, and a power with a polynomial without the variable.
    assert!(a.resultant(&r.zero(), 0).is_zero());
    assert!(r.zero().resultant(&a, 0).is_zero());
    assert_eq!(a.resultant(&p("y + 1"), 0), p("(y + 1)^2"));
    assert_eq!(p("y + 1").resultant(&b, 0), p("(y + 1)^3"));
    assert_eq!(p("5").resultant(&p("y - 7"), 0), p("1"));
    assert_eq!(p("3").resultant(&a, 0), p("9"));
    // In one variable they are the resultants of `Polynomial`.
    let (ua, ub) = (p("3*x^3 - x + 4"), p("2*x^2 + 5*x - 1"));
    let u = ua
        .to_univariate(0)
        .unwrap()
        .resultant(&ub.to_univariate(0).unwrap());
    assert_eq!(ua.resultant(&ub, 0), r.constant(u));
    let d = ua.to_univariate(0).unwrap().discriminant();
    assert_eq!(ua.discriminant(0), r.constant(d));
    // The discriminants of a constant in the variable and of 0.
    assert!(p("y^2 + 1").discriminant(0).is_zero());
    assert!(r.zero().discriminant(1).is_zero());
    assert_eq!(p("x^2 + y*x + 3").discriminant(0), p("y^2 - 12"));
    assert_eq!(p("y*x^3 + x + 1").discriminant(0), p("-27*y^2 - 4*y"));

    // A prime that divides the degree: the derivative counts with the degree d - 1.
    for prime in [2u64, 3, 5] {
        let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, prime).unwrap();
        for text in [
            "x^2 + x + 1",
            "x^3 + 2*x + 1",
            "x^5 + x^2 + 3",
            "x^6 + x^3 + x + 1",
            "x^4 + 1",
        ] {
            let q = f.parse(text).unwrap();
            let d = q.to_univariate(0).unwrap().discriminant();
            assert_eq!(q.discriminant(0), f.integer(&d), "disc({q}) modulo {prime}");
        }
        // x^p + y has the derivative 0.
        let q = f.parse(&format!("x^{prime} + y")).unwrap();
        assert!(q.discriminant(0).is_zero());
    }
}

/// FLINT's resultant of a case.
struct Resultants;

impl FlintCase for Resultants {
    fn run<T: Kind>(&mut self, ring: &Ring<T>, parts: &[&str]) {
        let p = |s: &str| ring.parse(s).unwrap();
        let (a, b, v) = (p(parts[0]), p(parts[1]), parts[2].parse().unwrap());
        assert_eq!(a.resultant(&b, v), p(parts[3]), "res({a}, {b}) in {v}");
    }
}

/// FLINT's discriminant of a case.
struct Discriminants;

impl FlintCase for Discriminants {
    fn run<T: Kind>(&mut self, ring: &Ring<T>, parts: &[&str]) {
        let p = |s: &str| ring.parse(s).unwrap();
        let (a, v) = (p(parts[0]), parts[1].parse().unwrap());
        assert_eq!(a.discriminant(v), p(parts[2]), "disc({a}) in {v}");
    }
}

#[test]
fn flint_agrees() {
    assert_eq!(flint("res", &mut Resultants), if MIRI { 2 } else { 68 });
    assert_eq!(flint("disc", &mut Discriminants), if MIRI { 2 } else { 67 });
}
