//! The core of `MPolynomial<T>`: the orders, construction, the text, sums, products and division,
//! against identities and against terms sorted by the orders' definitions.

use a::math::mpoly::{Coefficient, MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;
use core::cmp::Ordering;

/// A small generator of the tests' data (xorshift64*).
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn orders(n: usize) -> Vec<Order> {
    let mut all = vec![
        Order::Lex,
        Order::GradedLex,
        Order::GradedRevLex,
        Order::Weighted((1..=n as u64).rev().collect()),
        Order::Blocks(vec![n]),
    ];
    for k in 1..n {
        all.push(Order::elimination(k, n));
    }
    all
}

/// The order of two monomials by the definition of `order`.
fn by_definition(order: &Order, a: &[u64], b: &[u64]) -> Ordering {
    let lex = |a: &[u64], b: &[u64]| a.cmp(b);
    let grevlex = |a: &[u64], b: &[u64]| {
        a.iter().sum::<u64>().cmp(&b.iter().sum()).then_with(|| {
            a.iter()
                .zip(b)
                .rev()
                .find(|(x, y)| x != y)
                .map_or(Ordering::Equal, |(x, y)| y.cmp(x))
        })
    };
    match order {
        Order::Lex => lex(a, b),
        Order::GradedLex => a
            .iter()
            .sum::<u64>()
            .cmp(&b.iter().sum())
            .then_with(|| lex(a, b)),
        Order::GradedRevLex => grevlex(a, b),
        Order::Weighted(w) => {
            let d = |e: &[u64]| e.iter().zip(w).map(|(x, y)| x * y).sum::<u64>();
            d(a).cmp(&d(b)).then_with(|| grevlex(a, b))
        }
        Order::Blocks(sizes) => {
            let mut lo = 0;
            for &s in sizes {
                let c = grevlex(&a[lo..lo + s], &b[lo..lo + s]);
                if c != Ordering::Equal {
                    return c;
                }
                lo += s;
            }
            Ordering::Equal
        }
    }
}

fn random<T: Coefficient>(
    g: &mut Gen,
    ring: &Ring<T>,
    terms: u64,
    top: u64,
    coeff: impl Fn(&mut Gen) -> T,
) -> MPolynomial<T> {
    let n = ring.variables();
    let count = g.below(terms + 1);
    let list: Vec<(T, Vec<u64>)> = (0..count)
        .map(|_| (coeff(g), (0..n).map(|_| g.below(top + 1)).collect()))
        .collect();
    ring.from_terms(&list)
}

fn small(g: &mut Gen) -> Number {
    Number::from(g.below(19) as i64 - 9)
}

fn fraction(g: &mut Gen) -> Rational {
    Rational::new(small(g), Number::from(g.below(5) + 1))
}

#[test]
fn terms_are_sorted_by_the_definition_of_each_order() {
    let mut g = Gen(0x58_0001);
    // Under Miri two variables and the two narrowest widths.
    let (most, tops): (usize, &[u64]) = if cfg!(miri) {
        (2, &[3, 300])
    } else {
        (4, &[3, 300, 70_000, 1 << 33])
    };
    for n in 1..=most {
        let names = ["x", "y", "z", "t"];
        for order in orders(n) {
            let ring = Ring::<Number>::new(&names[..n], order.clone());
            for &top in tops {
                let terms = if cfg!(miri) { 6 } else { 30 };
                let p = random(&mut g, &ring, terms, top, |_| Number::from(1));
                let e: Vec<Vec<u64>> = p.terms().map(|t| t.1).collect();
                for pair in e.windows(2) {
                    assert_eq!(
                        by_definition(&order, &pair[0], &pair[1]),
                        Ordering::Greater,
                        "{order:?}: {:?} before {:?}",
                        pair[0],
                        pair[1]
                    );
                }
                // The leading monomial of a product is the product of the leading monomials.
                let q = random(&mut g, &ring, terms, top, |_| Number::from(1));
                if let (Some(a), Some(b)) = (p.leading_exponents(), q.leading_exponents()) {
                    let sum: Vec<u64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
                    assert_eq!((&p * &q).leading_exponents(), Some(sum), "{order:?}");
                }
            }
        }
    }
}

/// The ring identities and the division's, for any coefficients.
fn identities<T: Coefficient>(ring: &Ring<T>, g: &mut Gen, coeff: impl Fn(&mut Gen) -> T + Copy) {
    let rounds = if cfg!(miri) { 2 } else { 40 };
    for round in 0..rounds {
        let top = [2, 5, 200][round % 3];
        let a = random(g, ring, 8, top, coeff);
        let b = random(g, ring, 8, top, coeff);
        let c = random(g, ring, 6, 3, coeff);
        assert_eq!(&a + &b, &b + &a);
        assert_eq!(&(&a + &b) - &b, a);
        assert_eq!(&a * &b, &b * &a);
        assert_eq!(&(&a + &b) * &c, &(&a * &c) + &(&b * &c));
        assert_eq!(&(&a * &b) * &c, &a * &(&b * &c));
        assert_eq!(&a + &(-&a), ring.zero());
        assert_eq!(&a * &ring.one(), a);
        assert!((&a * &ring.zero()).is_zero());
        assert_eq!(a.pow(3), &(&a * &a) * &a);
        assert_eq!(a.pow(0), ring.one());
        assert_eq!(ring.parse(&a.to_string()).unwrap(), a, "{a}");
        // The same polynomial under every order.
        let others = if cfg!(miri) {
            vec![Order::Lex]
        } else {
            orders(ring.variables())
        };
        for order in others {
            let other = ring.with_order(order);
            let moved = a.in_ring(&other);
            assert_eq!(moved.len(), a.len());
            assert_eq!(moved.in_ring(ring), a);
            assert_eq!(&moved * &b.in_ring(&other), (&a * &b).in_ring(&other));
        }
        // Division by one divisor and by two.
        if !b.is_zero() {
            assert_eq!((&a * &b).div_exact(&b), Some(a.clone()));
        }
        // The steps of a division with a remainder grow fast with the exponents.
        if !b.is_zero() && top <= 5 {
            let (q, r) = a.div_rem(&[&b]);
            assert_eq!(&(&q[0] * &b) + &r, a);
            if !c.is_zero() {
                let (q, r) = a.div_rem(&[&b, &c]);
                assert_eq!(&(&(&q[0] * &b) + &(&q[1] * &c)) + &r, a);
            }
        }
    }
}

#[test]
fn identities_hold_over_every_coefficient_type() {
    let mut g = Gen(0x58_0002);
    let names = ["x", "y", "z"];
    let all = if cfg!(miri) {
        vec![Order::GradedRevLex]
    } else {
        orders(3)
    };
    let primes: &[u64] = if cfg!(miri) {
        &[3, 18_446_744_073_709_551_557]
    } else {
        &[2, 3, 65_521, 18_446_744_073_709_551_557]
    };
    for order in all {
        identities(&Ring::<Number>::new(&names, order.clone()), &mut g, small);
        identities(
            &Ring::<Rational>::new(&names, order.clone()),
            &mut g,
            fraction,
        );
        for &p in primes {
            let ring = Ring::<u64>::modulo(&names, order.clone(), p).unwrap();
            identities(&ring, &mut g, |g| g.next() % p);
        }
        let p: Number = "170141183460469231731687303715884105727".parse().unwrap();
        let ring = Ring::<Residue>::modulo_number(&names, order.clone(), &p).unwrap();
        let one = ring.one();
        identities(&ring, &mut g, |g| {
            let n = Number::from(g.next()) * Number::from(g.next()) * Number::from(g.next());
            let c = ring.integer(&n);
            c.leading_coeff().or(one.leading_coeff()).unwrap().clone()
        });
    }
}

#[test]
fn a_remainder_has_no_term_a_leading_term_divides() {
    let mut g = Gen(0x58_0003);
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    for _ in 0..if cfg!(miri) { 3 } else { 60 } {
        let a = random(&mut g, &ring, 12, 6, fraction);
        let d: Vec<_> = (0..3)
            .map(|_| random(&mut g, &ring, 4, 3, fraction))
            .collect();
        let d: Vec<&_> = d.iter().filter(|x| !x.is_zero()).collect();
        let (q, r) = a.div_rem(&d);
        let mut back = r.clone();
        for (qi, di) in q.iter().zip(&d) {
            back = &back + &(qi * *di);
            if let (Some(l), Some(top)) = ((qi * *di).leading_exponents(), a.leading_exponents()) {
                let ring2 = ring.clone();
                let (m, t) = (
                    ring2.term(Rational::from(1), &l),
                    ring2.term(Rational::from(1), &top),
                );
                assert!(
                    (&m + &t).leading_exponents() == Some(top),
                    "a quotient passes the dividend"
                );
            }
        }
        assert_eq!(back, a);
        for (_, e) in r.terms() {
            for di in &d {
                let l = di.leading_exponents().unwrap();
                assert!(
                    l.iter().zip(&e).any(|(x, y)| x > y),
                    "{e:?} is divisible by {l:?}"
                );
            }
        }
    }
}

#[test]
fn integers_divide_only_where_the_coefficients_do() {
    let ring = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let p = ring.parse("4*x^2*y + 3*x + 2").unwrap();
    let d = ring.parse("2*x").unwrap();
    let (q, r) = p.div_rem(&[&d]);
    assert_eq!(
        (q[0].to_string(), r.to_string()),
        ("2*x*y".to_string(), "3*x + 2".to_string())
    );
    assert_eq!(p.div_exact(&d), None);
    assert_eq!(ring.parse("x/2").unwrap_err().position(), 3);
    assert_eq!(ring.parse("4*x/2").unwrap().to_string(), "2*x");
}

#[test]
fn text_and_construction() {
    let ring = Ring::<Number>::new(&["x", "y_1", "zeta"], Order::GradedLex);
    let p = ring
        .parse(" -x^2*y_1 + 3*zeta - (x - 1)*(x + 1) + 0 ")
        .unwrap();
    assert_eq!(p.to_string(), "-x^2*y_1 - x^2 + 3*zeta + 1");
    assert_eq!(p.coeff(&[2, 1, 0]), Number::from(-1));
    assert_eq!(p.coeff(&[7, 7, 7]), Number::from(0));
    assert_eq!(
        (p.total_degree(), p.degree(0), p.degree(1), p.degree(2)),
        (Some(3), Some(2), Some(1), Some(1))
    );
    assert_eq!(ring.zero().to_string(), "0");
    assert_eq!(
        (ring.zero().total_degree(), ring.zero().leading_coeff()),
        (None, None)
    );
    assert!(ring.zero().is_constant() && ring.one().is_constant() && !ring.var(2).is_constant());
    assert_eq!(ring.variable("zeta"), Some(ring.var(2)));
    assert_eq!(ring.variable("w"), None);
    assert_eq!(
        ring.from_terms(&[
            (Number::from(2), vec![1, 0, 0]),
            (Number::from(-2), vec![1, 0, 0])
        ]),
        ring.zero()
    );
    for bad in [
        "", "x +", "x^y_1", "2x", "(x", "x)", "x ^ -1", "w", "x/0", "x/y_1",
    ] {
        assert!(ring.parse(bad).is_err(), "{bad:?}");
    }
    assert_eq!(
        (ring.variables(), ring.names()[1].as_str(), ring.order()),
        (3, "y_1", &Order::GradedLex)
    );
    assert!(ring.characteristic().is_zero());
    assert_eq!(
        Ring::<u64>::modulo(&["x"], Order::Lex, 7)
            .unwrap()
            .characteristic(),
        Number::from(7)
    );
    assert!(Ring::<u64>::modulo(&["x"], Order::Lex, 9).is_none());
    assert!(Ring::<Residue>::modulo_number(&["x"], Order::Lex, &Number::from(91)).is_none());
    let seven = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    assert_eq!(
        seven.parse("(x + y)^7 - 8").unwrap().to_string(),
        "x^7 + y^7 + 6"
    );
    assert_eq!(seven.parse("x/3").unwrap().to_string(), "5*x");
}

#[test]
#[should_panic(expected = "different rings")]
fn rings_do_not_mix() {
    let a = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let b = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    let _ = &a.var(0) + &b.var(0);
}

#[test]
#[should_panic(expected = "exponents overflow")]
fn exponents_past_a_word_are_refused() {
    let ring = Ring::<Number>::new(&["x"], Order::Lex);
    let _ = ring.var(0).pow(1 << 40).pow(1 << 40);
}
