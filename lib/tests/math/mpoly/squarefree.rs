//! The square-free factorisation of `MPolynomial<T>`: what a factorisation must be, powers
//! of the characteristic, the special cases, and FLINT's results.

use super::support::{
    FlintCase, Gen, Kind, MIRI, NAMES, flint, normalised, orders, random, rounds,
};
use a::math::mpoly::{MPolynomial, Order, Residue, Ring, SquareFree};
use a::math::numbers::Number;
use a::math::rational::Rational;
use std::collections::BTreeMap;

/// Whether `p` has no divisor twice, by the definition: a polynomial is square-free exactly
/// when no divisor but constants divides it and all its derivatives, as an irreducible
/// divisor whose derivatives all vanish is a constant.
fn square_free<T: Kind>(p: &MPolynomial<T>) -> bool {
    let mut g = p.clone();
    for v in 0..p.ring().variables() {
        g = g.gcd(&p.derivative(v));
    }
    g.is_constant()
}

/// The square-free factorisation of `p`, checked: the product is `p`, the multiplicities
/// increase, the factors are normalised, not constants, square-free and without common
/// divisors.
fn checked<T: Kind>(p: &MPolynomial<T>) -> SquareFree<T> {
    let ring = p.ring();
    let s = p.square_free();
    assert_eq!(s.product(ring), *p, "the product of the factors of {p}");
    let one = normalised(&ring.one());
    for (i, (f, m)) in s.factors.iter().enumerate() {
        assert!(*m > 0 && !f.is_constant() && T::normal(f), "{f} in {p}");
        assert!(
            i == 0 || s.factors[i - 1].1 < *m,
            "the multiplicities of {p}"
        );
        assert!(square_free(f), "{f} in {p} is not square-free");
        for (h, _) in &s.factors[..i] {
            assert_eq!(f.gcd(h), one, "{f} and {h} in {p}");
        }
    }
    let simple = s.factors.iter().all(|(_, m)| *m == 1);
    assert_eq!(p.is_square_free(), simple && !p.is_zero());
    assert_eq!(p.is_square_free(), square_free(p) && !p.is_zero(), "{p}");
    let mut part = if p.is_zero() { ring.zero() } else { ring.one() };
    for (f, _) in &s.factors {
        part = &part * f;
    }
    assert_eq!(p.square_free_part(), part);
    s
}

/// Products of powers of random polynomials.
fn powers<T: Kind>(g: &mut Gen, n: usize, exponents: &[u64]) {
    for order in orders(n) {
        for ring in T::rings(&NAMES[..n], &order) {
            for _ in 0..rounds(2) {
                let mut p = ring.constant(T::random(g, &ring));
                let mut least = BTreeMap::new();
                for &e in exponents {
                    let f = random(g, &ring, 3, 2);
                    if !f.is_constant() {
                        least.insert(e, f.clone());
                    }
                    p = &p * &f.pow(e);
                }
                let s = checked(&p);
                // A factor to the power e is in the factors of the multiplicities from e on.
                for (e, f) in least {
                    let mut high = ring.one();
                    for (h, m) in &s.factors {
                        if *m >= e {
                            high = &high * h;
                        }
                    }
                    let enough = high.pow(f.total_degree().unwrap());
                    assert!(
                        enough.is_divisible_by(&f.square_free_part()),
                        "{f}^{e} in {p}"
                    );
                }
            }
            if MIRI {
                return;
            }
        }
    }
}

#[test]
fn products_of_powers_are_factored() {
    let mut g = Gen(0x5eed_0201);
    powers::<Number>(&mut g, 2, &[1, 2]);
    powers::<u64>(&mut g, 2, &[1, 2]);
    if MIRI {
        return;
    }
    powers::<Number>(&mut g, 1, &[1, 2, 3]);
    powers::<Number>(&mut g, 3, &[1, 2, 4]);
    powers::<Rational>(&mut g, 2, &[1, 3]);
    powers::<u64>(&mut g, 1, &[1, 2, 3]);
    powers::<u64>(&mut g, 2, &[1, 3, 5]);
    powers::<u64>(&mut g, 3, &[2, 3]);
    powers::<Residue>(&mut g, 2, &[1, 2, 7]);
}

#[test]
fn powers_of_the_characteristic() {
    // Factors whose derivative in a variable vanishes, and powers of the prime.
    for (prime, cases) in [
        (
            2u64,
            vec![
                ("x^2 + y", vec![("x^2 + y", 1)]),
                ("x^2 + y^2", vec![("x + y", 2)]),
                (
                    "(x^2 + y)^2*(x + y + 1)",
                    vec![("x + y + 1", 1), ("x^2 + y", 2)],
                ),
                (
                    "(x^2 + y)*(x*y + 1)^4",
                    vec![("x^2 + y", 1), ("x*y + 1", 4)],
                ),
                ("(x^2 + y^2 + 1)^3*x^8", vec![("x + y + 1", 6), ("x", 8)]),
                ("(x^4 + y^2)*(x + 1)^2", vec![("x^3 + x^2 + x*y + y", 2)]),
                (
                    "(x^2 + y^2*z)^2*(y^2 + z)*(x + y + z)^6",
                    vec![("y^2 + z", 1), ("x^2 + y^2*z", 2), ("x + y + z", 6)],
                ),
            ],
        ),
        (
            3,
            vec![
                ("x^3 + y", vec![("x^3 + y", 1)]),
                ("x^3 - y^3", vec![("x + 2*y", 3)]),
                ("(x^3 + y)^3*(x + y)", vec![("x + y", 1), ("x^3 + y", 3)]),
                (
                    "(x^3 + y^3 + z)^2*(x - z)^9",
                    vec![("x^3 + y^3 + z", 2), ("x + 2*z", 9)],
                ),
                (
                    "2*(x^6 + y^3)^3*(x*y - 1)^2*y",
                    vec![("y", 1), ("x*y + 2", 2), ("x^2 + y", 9)],
                ),
            ],
        ),
        (
            5,
            vec![
                (
                    "(x^5 + y)*(x^10 + y^5)",
                    vec![("x^5 + y", 1), ("x^2 + y", 5)],
                ),
                (
                    "(x + y)^25*(x - y)^5*x",
                    vec![("x", 1), ("x + 4*y", 5), ("x + y", 25)],
                ),
            ],
        ),
    ] {
        let ring = Ring::<u64>::modulo(&["x", "y", "z"], Order::Lex, prime).unwrap();
        let big =
            Ring::<Residue>::modulo_number(&["x", "y", "z"], Order::Lex, &Number::from(prime));
        let big = big.unwrap();
        for (text, factors) in cases {
            let s = checked(&ring.parse(text).unwrap());
            let found: Vec<(String, u64)> =
                s.factors.iter().map(|(f, m)| (f.to_string(), *m)).collect();
            let expected: Vec<(String, u64)> = factors
                .iter()
                .map(|(f, m)| ((*f).to_string(), *m))
                .collect();
            assert_eq!(found, expected, "{text} modulo {prime}");
            let s = checked(&big.parse(text).unwrap());
            let found: Vec<(String, u64)> =
                s.factors.iter().map(|(f, m)| (f.to_string(), *m)).collect();
            assert_eq!(found, expected, "{text} modulo {prime}, as residues");
            if MIRI {
                return;
            }
        }
    }
}

#[test]
fn zeros_constants_and_units() {
    let r = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    let p = |s: &str| r.parse(s).unwrap();
    let s = checked(&r.zero());
    assert!(s.unit.is_zero() && s.factors.is_empty());
    assert!(!r.zero().is_square_free());
    let s = checked(&p("-12"));
    assert!(s.unit == -12 && s.factors.is_empty());
    assert!(p("-12").is_square_free());
    assert_eq!(p("-12").square_free_part(), p("1"));
    let s = checked(&p("-12*x^3*y"));
    assert_eq!(s.unit, Number::from(-12));
    assert_eq!(s.factors, [(p("y"), 1), (p("x"), 3)]);
    let s = checked(&p("18*x^2*y^2 - 8*y^4"));
    assert_eq!(s.unit, Number::from(2));
    assert_eq!(s.factors, [(p("9*x^2 - 4*y^2"), 1), (p("y"), 2)]);
    // The content is not looked at.
    assert!(p("4*x*y - 4").is_square_free());
    let s = checked(&p("-(2*x - 3*y)^2*(x + 1)^2"));
    assert_eq!(s.unit, Number::from(-1));
    assert_eq!(s.factors, [(p("2*x^2 - 3*x*y + 2*x - 3*y"), 2)]);

    let q = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let p = |s: &str| q.parse(s).unwrap();
    let s = checked(&p("-2/3*(2*x - y)^2*(x + 1/2)"));
    assert_eq!(s.unit, Rational::new(Number::from(-8), Number::from(3)));
    assert_eq!(s.factors, [(p("x + 1/2"), 1), (p("x - 1/2*y"), 2)]);
    let s = checked(&q.zero());
    assert!(s.unit.is_zero() && s.factors.is_empty());
    let s = checked(&p("5/7"));
    assert!(s.unit == Rational::new(Number::from(5), Number::from(7)) && s.factors.is_empty());

    let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    let p = |s: &str| f.parse(s).unwrap();
    let s = checked(&p("3*(2*x + y)^2*y^7"));
    assert_eq!(s.unit, 5);
    assert_eq!(s.factors, [(p("x + 4*y"), 2), (p("y"), 7)]);
    let s = checked(&f.zero());
    assert!(s.unit == 0 && s.factors.is_empty());
}

/// FLINT's square-free factorisation of a case: its factors of one multiplicity multiplied
/// and normalised are the factor of that multiplicity.
struct Factorisations;

impl FlintCase for Factorisations {
    fn run<T: Kind>(&mut self, ring: &Ring<T>, parts: &[&str]) {
        let a = ring.parse(parts[0]).unwrap();
        let mut expected: BTreeMap<u64, MPolynomial<T>> = BTreeMap::new();
        for factor in parts[2].split(';').filter(|f| !f.is_empty()) {
            let (base, m) = factor.rsplit_once('^').unwrap();
            let base = normalised(&ring.parse(base).unwrap());
            let slot = expected
                .entry(m.parse().unwrap())
                .or_insert_with(|| ring.one());
            *slot = &*slot * &base;
        }
        let expected: Vec<(MPolynomial<T>, u64)> =
            expected.into_iter().map(|(m, f)| (f, m)).collect();
        let s = if ring.variables() <= 3 {
            checked(&a)
        } else {
            a.square_free()
        };
        assert_eq!(s.factors, expected, "the factors of {a}");
        assert_eq!(s.product(ring), a);
    }
}

#[test]
fn flint_agrees() {
    assert_eq!(flint("sqf", &mut Factorisations), if MIRI { 2 } else { 68 });
}
