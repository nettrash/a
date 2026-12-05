//! The greatest common divisors of `MPolynomial<T>`: constructed cases for every coefficient
//! type, order and algorithm, the special cases, and FLINT's results.

use super::support::{
    FlintCase, Gen, Kind, MIRI, NAMES, PRIMES, dense, flint, normalised, orders, random, rounds,
};
use a::math::mpoly::{MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;

/// Which of the algorithms a case is given to besides the one the rules choose.
#[derive(Clone, Copy)]
struct Ways {
    brown: bool,
    zippel: bool,
    subresultant: bool,
}

const ALL: Ways = Ways {
    brown: true,
    zippel: true,
    subresultant: true,
};
const INTERPOLATED: Ways = Ways {
    brown: true,
    zippel: true,
    subresultant: false,
};

/// The greatest common divisor of `a` and `b`, checked: it is normalised, divides both, is
/// divisible by the common divisor `known`, leaves cofactors without a common divisor, and is
/// what each of the algorithms asked gives.
fn checked<T: Kind>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    known: Option<&MPolynomial<T>>,
    ways: Ways,
) -> MPolynomial<T> {
    let ring = a.ring();
    let d = a.gcd(b);
    assert!(T::normal(&d), "gcd({a}, {b}) = {d} is not normalised");
    if !MIRI {
        assert_eq!(b.gcd(a), d, "gcd({a}, {b}) the other way");
    }
    if a.is_zero() && b.is_zero() {
        assert!(d.is_zero());
        return d;
    }
    assert!(
        a.is_divisible_by(&d) && b.is_divisible_by(&d),
        "gcd({a}, {b}) = {d}"
    );
    if let Some(g) = known {
        assert!(d.is_divisible_by(g), "gcd({a}, {b}) = {d} misses {g}");
    }
    let (g, s, t) = a.gcd_cofactors(b);
    assert_eq!(g, d);
    assert_eq!((&s * &d, &t * &d), (a.clone(), b.clone()));
    if !MIRI {
        assert_eq!(
            s.gcd(&t),
            normalised(&ring.one()),
            "the cofactors of gcd({a}, {b})"
        );
    }
    if ways.brown {
        assert_eq!(a.gcd_brown(b), d, "Brown: gcd({a}, {b})");
    }
    if ways.zippel {
        assert_eq!(a.gcd_zippel(b), d, "Zippel: gcd({a}, {b})");
    }
    if ways.subresultant {
        assert_eq!(a.gcd_subresultant(b), d, "subresultant: gcd({a}, {b})");
    }
    if !a.is_zero() && !b.is_zero() && !MIRI {
        let m = a.lcm(b);
        assert!(T::normal(&m));
        assert_eq!(&m * &d, normalised(&(a * b)), "lcm({a}, {b})");
    }
    d
}

/// `gcd(g·a, g·b)` for random `g`, `a` and `b` of at most `terms` terms and exponents up to
/// `top`, in `n` variables, in every order and ring of the type.
fn constructed<T: Kind>(g: &mut Gen, n: usize, terms: u64, top: u64, ways: Ways, times: usize) {
    for order in orders(n) {
        for ring in T::rings(&NAMES[..n], &order) {
            for _ in 0..rounds(times) {
                let common = random(g, &ring, terms, top);
                let (a, b) = (random(g, &ring, terms, top), random(g, &ring, terms, top));
                checked(&(&common * &a), &(&common * &b), Some(&common), ways);
            }
        }
    }
}

#[test]
fn sparse_products_have_their_factor() {
    let mut g = Gen(0x5eed_0001);
    for n in 1..=if MIRI { 2 } else { 3 } {
        constructed::<Number>(&mut g, n, 4, 3, ALL, 2);
        constructed::<u64>(&mut g, n, 4, 3, ALL, 1);
        if MIRI && n > 1 {
            continue;
        }
        constructed::<Rational>(&mut g, n, 3, 3, ALL, 1);
        constructed::<Residue>(&mut g, n, 3, 3, ALL, 1);
    }
}

#[test]
fn products_in_many_variables_have_their_factor() {
    if MIRI {
        return;
    }
    let mut g = Gen(0x5eed_0002);
    for n in 4..=6 {
        constructed::<Number>(&mut g, n, 4, 2, INTERPOLATED, 1);
        constructed::<u64>(&mut g, n, 3, 2, INTERPOLATED, 1);
    }
    constructed::<Rational>(&mut g, 4, 3, 2, INTERPOLATED, 1);
    constructed::<Residue>(&mut g, 4, 3, 2, INTERPOLATED, 1);
}

/// `gcd(g·a, g·b)` for dense `g`, `a` and `b`.
fn dense_cases<T: Kind>(g: &mut Gen, n: usize, top: u64, ways: Ways) {
    for order in [Order::Lex, Order::GradedRevLex] {
        for ring in T::rings(&NAMES[..n], &order) {
            let common = dense(g, &ring, top, 6);
            let (a, b) = (dense(g, &ring, top, 6), dense(g, &ring, top, 6));
            checked(&(&common * &a), &(&common * &b), Some(&common), ways);
            if MIRI {
                return;
            }
        }
    }
}

#[test]
fn dense_products_have_their_factor() {
    let mut g = Gen(0x5eed_0003);
    let top = if MIRI { 1 } else { 2 };
    dense_cases::<Number>(&mut g, 2, top, ALL);
    dense_cases::<u64>(&mut g, 2, top, ALL);
    if MIRI {
        return;
    }
    dense_cases::<Number>(&mut g, 3, 2, INTERPOLATED);
    dense_cases::<Rational>(&mut g, 2, 2, ALL);
    dense_cases::<u64>(&mut g, 3, 2, INTERPOLATED);
    dense_cases::<Residue>(&mut g, 2, 2, ALL);
}

#[test]
fn the_order_does_not_matter() {
    let mut g = Gen(0x5eed_0004);
    let n = 3;
    let lex = Ring::<Number>::new(&NAMES[..n], Order::Lex);
    let field = Ring::<u64>::modulo(&NAMES[..n], Order::Lex, 101).unwrap();
    for _ in 0..rounds(3) {
        let common = random(&mut g, &lex, 4, 3);
        let (a, b) = (random(&mut g, &lex, 4, 3), random(&mut g, &lex, 4, 3));
        let (a, b) = (&common * &a, &common * &b);
        let d = a.gcd(&b);
        let (fa, fb) = (a.reduce_into(&field), b.reduce_into(&field));
        let fd = fa.gcd(&fb);
        for order in orders(n) {
            let ring = lex.with_order(order.clone());
            let e = a.in_ring(&ring).gcd(&b.in_ring(&ring)).in_ring(&lex);
            // The sign is that of the term that leads in the order.
            assert!(e == d || -&e == d, "{order:?}");
            let ring = field.with_order(order);
            let e = fa.in_ring(&ring).gcd(&fb.in_ring(&ring)).in_ring(&field);
            assert_eq!(normalised(&e), fd);
        }
    }
}

#[test]
fn zeros_constants_and_monomials() {
    let r = Ring::<Number>::new(&["x", "y", "z"], Order::GradedRevLex);
    let p = |s: &str| r.parse(s).unwrap();
    let zero = r.zero();
    assert_eq!(checked(&zero, &zero, None, ALL), zero);
    assert_eq!(checked(&p("-2*x + 4*y"), &zero, None, ALL), p("2*x - 4*y"));
    assert_eq!(checked(&zero, &p("-6"), None, ALL), p("6"));
    assert_eq!(checked(&p("12"), &p("-18"), None, ALL), p("6"));
    assert_eq!(checked(&p("12"), &p("8*x*y - 20*z"), None, ALL), p("4"));
    // A greatest common divisor that is a constant, and one that is 1.
    assert_eq!(checked(&p("6*x + 6*y"), &p("4*x - 4*z"), None, ALL), p("2"));
    assert_eq!(checked(&p("x^2 + y"), &p("x*y + z + 1"), None, ALL), p("1"));
    // Monomials.
    assert_eq!(
        checked(&p("12*x^3*y*z^2"), &p("18*x*y^4"), None, ALL),
        p("6*x*y")
    );
    assert_eq!(
        checked(&p("x^3*y^2*(x + z)"), &p("x^2*y^5*(y - z)"), None, ALL),
        p("x^2*y^2")
    );
    assert_eq!(
        checked(&p("4*x^2*y"), &p("x*y*z + x*y"), None, ALL),
        p("x*y")
    );
    // One operand divides the other.
    let (a, b) = (p("2*x*y - z"), p("(2*x*y - z)*(x^2 + 3*z)*3"));
    assert_eq!(checked(&a, &b, Some(&a), ALL), a);
    assert_eq!(checked(&b, &b, Some(&b), ALL), normalised(&b));
    // Only the contents in common.
    assert_eq!(
        checked(&p("6*x^2 + 9*y"), &p("15*x*z - 3"), None, ALL),
        p("3")
    );
    // A variable that one operand alone has.
    assert_eq!(
        checked(
            &p("(x + y)*(z^2 + x) + (x + y)*y*z"),
            &p("x^2 - y^2"),
            None,
            ALL
        ),
        p("x + y")
    );
    assert_eq!(checked(&p("z^3 - z"), &p("x*y + 1"), None, ALL), p("1"));

    let f = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 5).unwrap();
    let p = |s: &str| f.parse(s).unwrap();
    assert_eq!(checked(&f.zero(), &f.zero(), None, ALL), f.zero());
    assert_eq!(checked(&p("3*x + y"), &f.zero(), None, ALL), p("x + 2*y"));
    assert_eq!(checked(&p("3"), &p("2*x"), None, ALL), p("1"));
    assert_eq!(checked(&p("3*x^2*y"), &p("2*x*y^3"), None, ALL), p("x*y"));

    let q = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let p = |s: &str| q.parse(s).unwrap();
    assert_eq!(
        checked(&p("2/3*x^2 - 2/3*y^2"), &p("5*x + 5*y"), None, ALL),
        p("x + y")
    );
    assert_eq!(checked(&p("2/3"), &q.zero(), None, ALL), p("1"));
    assert_eq!(checked(&q.zero(), &p("-3/4*x*y"), None, ALL), p("x*y"));
}

#[test]
fn leading_coefficients_that_are_polynomials() {
    // The greatest common divisor leads, in the main variable, with a polynomial of several
    // terms, and so do the cofactors.
    let r = Ring::<Number>::new(&["x", "y", "z", "t"], Order::Lex);
    let p = |s: &str| r.parse(s).unwrap();
    if !MIRI {
        let common = p("(y^2*z - 3*t + 2*y)*x^3 + (z*t - 1)*x + y*z*t^2 + 5");
        let a = &common * &p("(y + z)*x^2 + (t^2 - y)*x + 7*z");
        let b = &common * &p("(y*t - z + 1)*x^3 + y^2*x - t");
        assert_eq!(checked(&a, &b, Some(&common), INTERPOLATED), common);
    }
    // The leading coefficients share a divisor that the greatest common divisor has not.
    let common = p("(y - z)*x^2 + t*x + 1");
    let a = &common * &p("(y + t)*x + z");
    let b = &common * &p("(y + t)*x^2 - y*z*t + 2");
    if MIRI {
        assert_eq!(a.gcd(&b), common);
        let f = Ring::<u64>::modulo(&["x", "y", "z", "t"], Order::Lex, 101).unwrap();
        let (fa, fb, fc) = (a.reduce_into(&f), b.reduce_into(&f), common.reduce_into(&f));
        assert_eq!(fa.gcd_zippel(&fb), normalised(&fc));
        return;
    }
    assert_eq!(checked(&a, &b, Some(&common), INTERPOLATED), common);
    for prime in [3, 101, PRIMES[4], PRIMES[5]] {
        let f = Ring::<u64>::modulo(&["x", "y", "z", "t"], Order::Lex, prime).unwrap();
        let (fa, fb, fc) = (a.reduce_into(&f), b.reduce_into(&f), common.reduce_into(&f));
        assert_eq!(checked(&fa, &fb, Some(&fc), INTERPOLATED), normalised(&fc));
    }
}

#[test]
fn contents_in_a_variable() {
    let mut g = Gen(0x5eed_0005);
    for ring in <u64 as Kind>::rings(&NAMES[..3], &Order::GradedLex) {
        contents(&mut g, &ring);
    }
    contents(&mut g, &Ring::<Number>::new(&NAMES[..3], Order::GradedLex));
    contents(&mut g, &Ring::<Rational>::new(&NAMES[..3], Order::Lex));
}

fn contents<T: Kind>(g: &mut Gen, ring: &Ring<T>) {
    assert!(ring.zero().content_in(1).is_zero());
    assert!(ring.zero().primitive_part_in(1).is_zero());
    for v in 0..3 {
        let p = random(g, ring, 5, 3);
        // A content without the variable, times a polynomial.
        let c = random(g, ring, 3, 2).eval_var(v, &T::random(g, ring));
        let p = &p * &c;
        if p.is_zero() {
            continue;
        }
        let content = p.content_in(v);
        let primitive = p.primitive_part_in(v);
        assert!(T::normal(&content));
        assert_eq!(content.degree(v), Some(0));
        assert_eq!(&content * &primitive, p);
        assert!(content.is_divisible_by(&normalised(&c)) || c.is_zero());
        // Every coefficient is divisible by the content, and nothing more divides them all.
        for (_, part) in p.coefficients_in(v) {
            assert!(part.is_divisible_by(&content));
        }
        assert_eq!(primitive.content_in(v), normalised(&ring.one()));
    }
}

#[test]
fn the_heuristic_is_the_greatest_common_divisor() {
    let mut g = Gen(0x5eed_0006);
    let mut answered = 0;
    for n in 1..=if MIRI { 2 } else { 4 } {
        let ring = Ring::<Number>::new(&NAMES[..n], Order::GradedLex);
        for _ in 0..rounds(6) {
            let common = random(&mut g, &ring, 4, 3);
            let (a, b) = (random(&mut g, &ring, 4, 3), random(&mut g, &ring, 4, 3));
            let (a, b) = (&common * &a, &common * &b);
            if let Some(h) = a.gcd_heuristic(&b) {
                answered += 1;
                assert_eq!(h, a.gcd_zippel(&b), "the heuristic for gcd({a}, {b})");
            }
        }
    }
    // It may fail, but not as a rule.
    assert!(answered >= if MIRI { 1 } else { 18 }, "{answered} answers");
    let ring = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let p = |s: &str| ring.parse(s).unwrap();
    assert_eq!(ring.zero().gcd_heuristic(&ring.zero()), Some(ring.zero()));
    assert_eq!(p("-4*x").gcd_heuristic(&ring.zero()), Some(p("4*x")));
    assert_eq!(p("6*x*y^2").gcd_heuristic(&p("-9*x^3*y")), Some(p("3*x*y")));
    assert_eq!(p("6").gcd_heuristic(&p("-9")), Some(p("3")));
}

/// FLINT's greatest common divisor of a case, against the four ways to it.
struct Gcds;

impl FlintCase for Gcds {
    fn run<T: Kind>(&mut self, ring: &Ring<T>, parts: &[&str]) {
        let p = |s: &str| ring.parse(s).unwrap();
        let (a, b, g) = (p(parts[0]), p(parts[1]), p(parts[2]));
        // FLINT normalises as the library does: positive over the integers, monic otherwise.
        assert_eq!(a.gcd(&b), g, "gcd({a}, {b})");
        let (da, db) = (a.degrees().unwrap(), b.degrees().unwrap());
        let low: Vec<u64> = da.iter().zip(&db).map(|(x, y)| *x.min(y)).collect();
        // A field too small for the interpolations gives every way to the same one.
        if ring.characteristic().is_zero() || ring.characteristic() > 100 {
            assert_eq!(a.gcd_zippel(&b), g, "Zippel: gcd({a}, {b})");
            if low.iter().map(|d| d + 1).product::<u64>() <= 2000 {
                assert_eq!(a.gcd_brown(&b), g, "Brown: gcd({a}, {b})");
            }
        }
        if ring.variables() == 2 && low.iter().all(|&d| d <= 8) {
            assert_eq!(a.gcd_subresultant(&b), g, "subresultant: gcd({a}, {b})");
        }
    }
}

#[test]
fn flint_agrees() {
    let cases = flint("gcd", &mut Gcds);
    assert_eq!(cases, if MIRI { 2 } else { 84 });
}

#[test]
fn unlucky_primes_are_dropped() {
    // The primes that the images over the integers are taken modulo: the greatest below 2^62.
    let mut primes = Vec::new();
    let mut n = Number::from(1) << 62usize;
    while primes.len() < 2 {
        n -= Number::from(1);
        if n.is_probable_prime() {
            primes.push(n.clone());
        }
    }
    let r = Ring::<Number>::new(&["x", "y", "z"], Order::Lex);
    let p = |s: &str| r.parse(s).unwrap();
    for prime in &primes {
        let prime = r.integer(prime);
        // Cofactors that are the same modulo the prime: the image there leads with a greater
        // monomial than the greatest common divisor. The first prime's image is dropped when
        // the second comes, and the second prime's as it comes.
        let common = p("x*y^2 - 3*z + 2");
        let s = p("x^2 + y*z + 1");
        let t = &s + &(&prime * &p("z^2 - y"));
        let (a, b) = (&common * &s, &common * &t);
        if !MIRI {
            assert_eq!(a.gcd_brown(&b), common);
            assert_eq!(a.gcd_zippel(&b), common);
        }
        assert_eq!(a.gcd(&b), common);
        // Leading coefficients that the prime divides: no image is taken modulo it.
        let common = &(&prime * &p("x^2")) + &p("y*z + 1");
        let (a, b) = (&common * &p("x + y"), &common * &p("x - z + 5"));
        if !MIRI {
            assert_eq!(a.gcd_brown(&b), common);
            assert_eq!(a.gcd_zippel(&b), common);
        }
        assert_eq!(a.gcd(&b), common);
        // A greatest common divisor whose coefficients need several primes.
        let wide = &(&(&prime * &prime) * &p("x*y - 7")) + &p("z^3 + 1");
        let (a, b) = (&wide * &p("x + y"), &wide * &p("x*z + y^2 - 5"));
        if MIRI {
            return;
        }
        assert_eq!(a.gcd_brown(&b), wide);
        assert_eq!(a.gcd_zippel(&b), wide);
        assert_eq!(a.gcd(&b), wide);
    }
}
