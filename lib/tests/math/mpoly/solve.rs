//! The solving of systems: the structure, the numbers of solutions, the parametrisation and
//! the real solutions against Singular and msolve (`data/solve.txt`, made by
//! `data/solve_data.py`), the certificates of the boxes, systems with known solutions, the
//! solutions in prime fields against a search of the whole space, minimal polynomials,
//! eliminants and the shape position.

use a::math::mpoly::{
    GroebnerBasis, MPolynomial, Order, Ring, Solutions, ZeroDimensional, fglm_testing,
    groebner_basis, solve, solve_prime_field,
};
use a::math::numbers::Number;
use a::math::poly::Polynomial;
use a::math::rational::Rational;
use std::collections::HashMap;

const DATA: &str = include_str!("data/solve.txt");

/// A case of the data: its lines by their keys.
pub(crate) type Case = HashMap<&'static str, &'static str>;

pub(crate) fn cases(kind: &str) -> Vec<Case> {
    let mut all = Vec::new();
    let mut case = Case::new();
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        if line == "end" {
            let done = core::mem::take(&mut case);
            if done["case"].starts_with(kind) {
                all.push(done);
            }
        } else {
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            case.insert(key, value);
        }
    }
    assert!(all.len() > 20, "the data has its cases");
    all
}

fn name(case: &Case) -> &'static str {
    case["case"].split_once(' ').unwrap().1
}

/// Under Miri only the cases that take seconds there.
fn in_scope(case: &Case) -> bool {
    const SMALL: [&str; 6] = [
        "circle-hyperbola",
        "parabola-tangent",
        "fat-point",
        "one-point",
        "twisted-cubic",
        "parallel-lines",
    ];
    !cfg!(miri) || SMALL.contains(&name(case))
}

fn system(case: &Case) -> (Ring<Rational>, Vec<MPolynomial<Rational>>) {
    let names: Vec<&str> = case["vars"].split(',').collect();
    let ring = Ring::<Rational>::new(&names, Order::GradedRevLex);
    let gens = case["gens"]
        .split(';')
        .map(|s| ring.parse(s).unwrap_or_else(|e| panic!("{s}: {e}")))
        .collect();
    (ring, gens)
}

fn rational(text: &str) -> Rational {
    match text.split_once('/') {
        Some((n, d)) => Rational::new(n.parse().unwrap(), d.parse().unwrap()),
        None => Rational::from_integer(text.parse::<Number>().unwrap()),
    }
}

fn integers(text: &str) -> Polynomial<Rational> {
    Polynomial::new(text.split(',').map(rational).collect())
}

/// The square-free part of a polynomial, monic.
fn square_free(p: &Polynomial<Rational>) -> Polynomial<Rational> {
    p.div_rem(&p.gcd(&p.derivative())).0.to_monic()
}

/// `p(at)` modulo `f`, by Horner's rule.
fn compose_mod(
    p: &Polynomial<Rational>,
    at: &Polynomial<Rational>,
    f: &Polynomial<Rational>,
) -> Polynomial<Rational> {
    let mut acc = Polynomial::<Rational>::zero();
    for c in p.coeffs().iter().rev() {
        acc = (&(&acc * at) + &Polynomial::constant(c.clone()))
            .div_rem(f)
            .1;
    }
    acc
}

/// The value of a polynomial in several variables at polynomials in one variable, modulo `f`.
fn at_polynomials(
    g: &MPolynomial<Rational>,
    images: &[Polynomial<Rational>],
    f: &Polynomial<Rational>,
) -> Polynomial<Rational> {
    let mut sum = Polynomial::<Rational>::zero();
    for (c, e) in g.terms() {
        let mut term = Polynomial::constant(c.clone());
        for (image, &power) in images.iter().zip(&e) {
            for _ in 0..power {
                term = (&term * image).div_rem(f).1;
            }
        }
        sum += &term;
    }
    sum.div_rem(f).1
}

/// A closed interval of rationals.
type Interval = (Rational, Rational);

fn interval_mul(a: &Interval, b: &Interval) -> Interval {
    let products = [&a.0 * &b.0, &a.0 * &b.1, &a.1 * &b.0, &a.1 * &b.1];
    (
        products.iter().min().unwrap().clone(),
        products.iter().max().unwrap().clone(),
    )
}

/// The values of `g` on a box, by interval arithmetic.
fn on_box(g: &MPolynomial<Rational>, at: &[Interval]) -> Interval {
    let mut sum = (Rational::default(), Rational::default());
    for (c, e) in g.terms() {
        let mut term = (c.clone(), c.clone());
        for (x, &power) in at.iter().zip(&e) {
            for _ in 0..power {
                term = interval_mul(&term, x);
            }
        }
        sum = (&sum.0 + &term.0, &sum.1 + &term.1);
    }
    sum
}

fn has_zero(i: &Interval) -> bool {
    !i.0.is_positive() && !i.1.is_negative()
}

fn meet(a: &Interval, b: &Interval) -> bool {
    !(a.1 < b.0 || b.1 < a.0)
}

/// A rectangle of the complex plane: the intervals of the real and of the imaginary part.
#[cfg(feature = "float")]
type Rectangle = (Interval, Interval);

#[cfg(feature = "float")]
fn rectangle_mul(a: &Rectangle, b: &Rectangle) -> Rectangle {
    let (rr, ii) = (interval_mul(&a.0, &b.0), interval_mul(&a.1, &b.1));
    let (ri, ir) = (interval_mul(&a.0, &b.1), interval_mul(&a.1, &b.0));
    (
        (&rr.0 - &ii.1, &rr.1 - &ii.0),
        (&ri.0 + &ir.0, &ri.1 + &ir.1),
    )
}

/// The values of `g` on a box of rectangles.
#[cfg(feature = "float")]
fn on_rectangles(g: &MPolynomial<Rational>, at: &[Rectangle]) -> Rectangle {
    let zero = || (Rational::default(), Rational::default());
    let mut sum = (zero(), zero());
    for (c, e) in g.terms() {
        let mut term = ((c.clone(), c.clone()), zero());
        for (x, &power) in at.iter().zip(&e) {
            for _ in 0..power {
                term = rectangle_mul(&term, x);
            }
        }
        sum = (
            (&sum.0.0 + &term.0.0, &sum.0.1 + &term.0.1),
            (&sum.1.0 + &term.1.0, &sum.1.1 + &term.1.1),
        );
    }
    sum
}

fn finite(case: &Case) -> Option<(Vec<MPolynomial<Rational>>, ZeroDimensional)> {
    let (ring, gens) = system(case);
    let found = solve(&ring, &gens).finite()?;
    Some((gens, found))
}

#[test]
fn the_structure_is_that_of_singular() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let (ring, gens) = system(case);
        let found = solve(&ring, &gens);
        let of_basis = groebner_basis(&ring, &gens).solve();
        let dim: i64 = case["dim"].parse().unwrap();
        match (&found, dim) {
            (Solutions::Empty, -1) => assert!(matches!(of_basis, Solutions::Empty)),
            (Solutions::PositiveDimension(d), _) => {
                assert_eq!(*d as i64, dim, "{}", name(case));
                assert_eq!(of_basis.dimension(), Some(*d));
            }
            (Solutions::Finite(z), 0) => {
                let n = name(case);
                assert_eq!(z.degree().to_string(), case["vdim"], "{n}: the degree");
                assert_eq!(z.count().to_string(), case["count"], "{n}: the count");
                assert_eq!(z.is_radical(), case["vdim"] == case["count"], "{n}");
                let multiplicities = z.parametrisation().multiplicities();
                let total: usize = multiplicities
                    .iter()
                    .map(|(q, e)| q.degree().unwrap() * *e as usize)
                    .sum();
                assert_eq!(total, z.degree(), "{n}: the multiplicities");
                let product = multiplicities
                    .iter()
                    .fold(Polynomial::<Rational>::one(), |p, (q, _)| &p * q);
                assert_eq!(
                    product.to_monic(),
                    z.parametrisation().polynomial().to_monic(),
                    "{n}"
                );
                // The same from a basis instead of the generators.
                let other = of_basis.finite().unwrap();
                assert_eq!(other.parametrisation(), z.parametrisation(), "{n}");
                assert_eq!(other.degree(), z.degree());
            }
            (other, _) => panic!("{}: {other:?} for the dimension {dim}", name(case)),
        }
    }
}

#[test]
fn the_parametrisation_makes_the_generators_zero() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let Some((gens, found)) = finite(case) else {
            continue;
        };
        if found.count() > 24 {
            continue;
        }
        let n = name(case);
        let p = found.parametrisation();
        let f = p.polynomial();
        // Square-free, primitive, with a positive leading coefficient.
        assert_eq!(f.gcd(&f.derivative()).degree(), Some(0), "{n}");
        let (content, _) = f.to_primitive();
        assert_eq!(content, Rational::from(1), "{n}");
        assert_eq!(*p.denominator(), f.derivative(), "{n}");
        let h: Vec<Polynomial<Rational>> = (0..gens[0].ring().variables())
            .map(|v| p.coordinate(v))
            .collect();
        for (v, g) in p.numerators().iter().enumerate() {
            assert!(g.degree() < f.degree(), "{n}");
            // h·f′ = g modulo f.
            let back = (&h[v] * p.denominator()).div_rem(f).1;
            assert_eq!(back, *g, "{n}: the coordinate {v}");
        }
        for g in &gens {
            assert!(at_polynomials(g, &h, f).is_zero(), "{n}: {g}");
        }
        // The form is the variable of the polynomials.
        let mut form = Polynomial::<Rational>::zero();
        for (c, h) in p.form().iter().zip(&h) {
            form += &h.scale(&Rational::from_integer(c.clone()));
        }
        assert_eq!(form, Polynomial::<Rational>::x().div_rem(f).1, "{n}");
    }
}

#[test]
fn the_parametrisation_agrees_with_msolve() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let Some((gens, found)) = finite(case) else {
            continue;
        };
        let n = name(case);
        let ring = gens[0].ring();
        let variables = ring.variables();
        let mvars: Vec<&str> = case["mvars"].split(',').collect();
        let mform: Vec<Rational> = case["mform"].split(',').map(rational).collect();
        let w = integers(case["mw"]);
        // The form of msolve on the variables of the ring.
        // With a new variable `A` the form is read as `Σ cᵢxᵢ + A = 0`.
        let added = mvars.len() > variables;
        let on_ring: Vec<Rational> = ring
            .names()
            .iter()
            .map(|x| {
                let at = mvars.iter().position(|m| m == x).unwrap();
                if added {
                    -&mform[at]
                } else {
                    mform[at].clone()
                }
            })
            .collect();
        let mut form = ring.zero();
        for (v, c) in on_ring.iter().enumerate() {
            form = &form + &ring.var(v).scale(c);
        }
        // Its minimal polynomial has the roots of msolve's polynomial.
        let basis = groebner_basis(ring, &gens);
        let minimal = basis.minimal_polynomial(&form).unwrap();
        assert_eq!(square_free(&minimal), w.to_monic(), "{n}: the polynomial");
        // msolve takes a form that does not tell the solutions apart in one case of the data.
        let separating = w.degree() == Some(found.count());
        assert_eq!(separating, n != "fat-point-and-two", "{n}");
        if !separating || found.count() > 24 {
            continue;
        }
        // Both give the same points: xᵢ·c·w′(τ) + p(τ) = 0 at every solution, for msolve's
        // form τ and this parametrisation's coordinates.
        let p = found.parametrisation();
        let f = p.polynomial();
        let h: Vec<Polynomial<Rational>> = (0..variables).map(|v| p.coordinate(v)).collect();
        let mut tau = Polynomial::<Rational>::zero();
        for (c, h) in on_ring.iter().zip(&h) {
            tau += &h.scale(c);
        }
        let derivative = compose_mod(&w.derivative(), &tau, f);
        let params = case["mparam"].split(';').filter(|s| !s.is_empty());
        for (text, x) in params.zip(&mvars) {
            let (c, numerator) = text.split_once(':').unwrap();
            let v = ring.names().iter().position(|y| y == x).unwrap();
            let left = (&h[v].scale(&rational(c)) * &derivative).div_rem(f).1;
            let right = compose_mod(&integers(numerator), &tau, f);
            assert!((&left + &right).is_zero(), "{n}: the variable {x}");
        }
    }
}

#[test]
fn the_real_boxes_are_certain_and_hold_those_of_msolve() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let Some((gens, found)) = finite(case) else {
            continue;
        };
        let n = name(case);
        let bits = if found.count() > 24 { 20 } else { 70 };
        let real = found.real_solutions(bits);
        assert_eq!(real.len(), found.count_real(), "{n}: the real solutions");
        let eps = Rational::from(2).pow(-(bits as i32));
        for (i, s) in real.iter().enumerate() {
            let at = s.coordinates();
            assert!(s.width() <= eps, "{n}: the width");
            assert!(at.iter().all(|(lo, hi)| lo <= hi), "{n}");
            for g in &gens {
                assert!(has_zero(&on_box(g, &at)), "{n}: {g} on the box {i}");
            }
            for other in &real[i + 1..] {
                let apart = at
                    .iter()
                    .zip(other.coordinates())
                    .any(|(a, b)| !meet(a, &b));
                assert!(apart, "{n}: two boxes meet");
            }
            let (lo, hi) = s.parameter();
            assert!(lo <= hi);
            if let Some(point) = s.exact() {
                assert!(gens.iter().all(|g| g.eval(&point).is_zero()), "{n}");
                assert_eq!(s.midpoint(), point);
            }
        }
        // Finer boxes are inside the coarser ones.
        if found.count() <= 24 {
            for s in &real {
                let mut finer = s.clone();
                finer.refine(bits + 60);
                let small = Rational::from(2).pow(-(bits as i32 + 60));
                assert!(finer.width() <= small, "{n}: the finer width");
                for ((a, b), (c, d)) in finer.coordinates().iter().zip(s.coordinates()) {
                    assert!(c <= *a && *b <= d, "{n}: a finer box is inside");
                }
                assert_eq!(finer.multiplicity(), s.multiplicity());
                for g in &gens {
                    assert!(has_zero(&on_box(g, &finer.coordinates())), "{n}");
                }
            }
        }
        // msolve: as many, and each of its boxes meets one box here.
        if n == "fat-point-and-two" {
            continue;
        }
        let theirs: Vec<Vec<Interval>> = case["real"]
            .split(';')
            .filter(|s| !s.is_empty())
            .map(|point| {
                point
                    .split(',')
                    .map(|i| {
                        let (lo, hi) = i.split_once(':').unwrap();
                        (rational(lo), rational(hi))
                    })
                    .collect()
            })
            .collect();
        assert_eq!(
            real.len(),
            theirs.len(),
            "{n}: the real solutions of msolve"
        );
        for their in &theirs {
            let met = real
                .iter()
                .filter(|s| s.coordinates().iter().zip(their).all(|(a, b)| meet(a, b)))
                .count();
            assert_eq!(met, 1, "{n}: a box of msolve meets one box");
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn the_complex_boxes_are_certain() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let Some((gens, found)) = finite(case) else {
            continue;
        };
        if found.count() > 24 {
            continue;
        }
        let n = name(case);
        let bits = 40;
        let all = found.complex_solutions(bits);
        assert_eq!(all.len(), found.count(), "{n}: the solutions");
        let multiplicity: u32 = all.iter().map(|s| s.multiplicity()).sum();
        assert_eq!(
            multiplicity as usize,
            found.degree(),
            "{n}: the multiplicities"
        );
        let real = found.real_solutions(bits);
        let eps = Rational::from(2).pow(-(bits as i32));
        let boxes: Vec<Vec<Rectangle>> = all
            .iter()
            .map(|s| {
                s.coordinates()
                    .iter()
                    .map(|c| {
                        let ((a, b), (c, d)) = (c.re(), c.im());
                        assert!(b - a <= eps && d - c <= eps, "{n}: the width");
                        ((a.clone(), b.clone()), (c.clone(), d.clone()))
                    })
                    .collect()
            })
            .collect();
        for (i, at) in boxes.iter().enumerate() {
            for g in &gens {
                let value = on_rectangles(g, at);
                assert!(has_zero(&value.0) && has_zero(&value.1), "{n}: {g}");
            }
            for other in &boxes[i + 1..] {
                let apart = at
                    .iter()
                    .zip(other)
                    .any(|(a, b)| !meet(&a.0, &b.0) || !meet(&a.1, &b.1));
                assert!(apart, "{n}: two boxes meet");
            }
        }
        // The real ones come first, in the sequence of the real solutions, and are the same.
        let first: Vec<_> = all.iter().take_while(|s| s.is_real()).collect();
        assert_eq!(first.len(), real.len(), "{n}: the real ones");
        assert!(all[first.len()..].iter().all(|s| !s.is_real()), "{n}");
        for (c, r) in first.iter().zip(&real) {
            assert_eq!(c.multiplicity(), r.multiplicity(), "{n}");
            for (z, x) in c.coordinates().iter().zip(r.coordinates()) {
                assert!(z.im().0.is_zero() && z.im().1.is_zero(), "{n}");
                assert!(meet(&(z.re().0.clone(), z.re().1.clone()), &x), "{n}");
            }
            assert_eq!(c.to_f64().len(), gens[0].ring().variables());
        }
    }
}

fn solutions_of(vars: &[&str], gens: &[&str]) -> ZeroDimensional {
    let ring = Ring::<Rational>::new(vars, Order::GradedRevLex);
    let gens: Vec<_> = gens.iter().map(|s| ring.parse(s).unwrap()).collect();
    solve(&ring, &gens)
        .finite()
        .expect("finitely many solutions")
}

fn points(list: &[&[i64]]) -> Vec<Vec<Rational>> {
    list.iter()
        .map(|p| p.iter().map(|&x| Rational::from(x)).collect())
        .collect()
}

#[test]
fn multiplicities_are_those_of_the_local_rings() {
    // The fat point x² = xy = y² = 0, and two simple points: no form generates the quotient.
    let found = solutions_of(&["x", "y"], &["x^3 - x^2", "x*y", "y^3 - 2*y^2"]);
    assert_eq!((found.degree(), found.count()), (5, 3));
    let real = found.real_solutions(10);
    let mut seen: Vec<(Vec<Rational>, u32)> = real
        .iter()
        .map(|s| (s.exact().unwrap(), s.multiplicity()))
        .collect();
    seen.sort();
    let want = points(&[&[0, 0], &[0, 2], &[1, 0]]);
    assert_eq!(
        seen,
        [
            (want[0].clone(), 3),
            (want[1].clone(), 1),
            (want[2].clone(), 1)
        ]
    );
    if cfg!(miri) {
        return;
    }
    // Fat points at irrational places: (√2, √2) and (−√2, −√2), each three times.
    let found = solutions_of(
        &["x", "y"],
        &["(x^2 - 2)^2", "(x^2 - 2)*(y - x)", "(y - x)^2"],
    );
    assert_eq!((found.degree(), found.count()), (6, 2));
    let real = found.real_solutions(30);
    assert_eq!(real.len(), 2);
    assert!(
        real.iter()
            .all(|s| s.multiplicity() == 3 && s.exact().is_none())
    );
    assert!(found.rational_solutions().is_empty());
    // A curve through a point with a tangent: x³(x − 1)² on the parabola.
    let found = solutions_of(&["x", "y"], &["y - x^2", "x^3*(x - 1)^2"]);
    let real = found.real_solutions(10);
    let seen: Vec<(Vec<Rational>, u32)> = real
        .iter()
        .map(|s| (s.exact().unwrap(), s.multiplicity()))
        .collect();
    let want = points(&[&[0, 0], &[1, 1]]);
    assert_eq!(seen, [(want[0].clone(), 3), (want[1].clone(), 2)]);
    assert_eq!(
        found
            .parametrisation()
            .multiplicities()
            .iter()
            .map(|(q, e)| (q.to_string(), *e))
            .collect::<Vec<_>>(),
        [("x - 1".to_string(), 2), ("x".to_string(), 3)]
    );
    // Multiple solutions that are conjugates over the rationals: (u, y²) at x² = 2, (u², y) at
    // x² = 3 and the fat (u², uy, y²) at x² = 5, where u is the factor of x that is 0 there.
    let found = solutions_of(
        &["x", "y"],
        &[
            "(x^2 - 2)*(x^2 - 3)^2*(x^2 - 5)^2",
            "y^2*(x^2 - 2)",
            "y^2*(x^2 - 3)",
            "y*(x^2 - 2)*(x^2 - 5)",
            "y^3",
        ],
    );
    let by_root: Vec<(String, u32)> = found
        .parametrisation()
        .multiplicities()
        .iter()
        .map(|(q, e)| (q.to_string(), *e))
        .collect();
    assert_eq!(
        (found.degree(), found.count(), found.count_real()),
        (14, 6, 6)
    );
    assert_eq!(
        by_root,
        [
            ("x^4 - 5*x^2 + 6".to_string(), 2),
            ("x^2 - 5".to_string(), 3)
        ]
    );
    let real: Vec<u32> = found
        .real_solutions(20)
        .iter()
        .map(|s| s.multiplicity())
        .collect();
    assert_eq!(real, [3, 2, 2, 2, 2, 3]);
}

/// The ideal of the polynomials that are 0 at the points: the intersection of the ideals of
/// the points.
fn ideal_of_points(ring: &Ring<Rational>, list: &[Vec<Rational>]) -> GroebnerBasis<Rational> {
    let ideal = |p: &Vec<Rational>| {
        let gens: Vec<_> = p
            .iter()
            .enumerate()
            .map(|(v, x)| &ring.var(v) - &ring.constant(x.clone()))
            .collect();
        groebner_basis(ring, &gens)
    };
    let mut all = ideal(&list[0]);
    for p in &list[1..] {
        all = all.intersection(&ideal(p));
    }
    all
}

#[test]
fn prescribed_points_are_found() {
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |range: i64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as i64).rem_euclid(range)
    };
    let rounds = if cfg!(miri) { 1 } else { 6 };
    for round in 0..rounds {
        let count = if cfg!(miri) { 3 } else { 3 + round };
        // Few values of each coordinate, so that no variable tells the points apart as a
        // rule; some coordinates are fractions.
        let mut list: Vec<Vec<Rational>> = Vec::new();
        while list.len() < count {
            let p: Vec<Rational> = (0..3)
                .map(|_| Rational::new(Number::from(next(4) - 1), Number::from(next(2) + 1)))
                .collect();
            if !list.contains(&p) {
                list.push(p);
            }
        }
        let ideal = ideal_of_points(&ring, &list);
        let found = ideal.solve().finite().unwrap();
        assert_eq!((found.degree(), found.count()), (count, count));
        let mut got = found.rational_solutions();
        got.sort();
        list.sort();
        assert_eq!(got, list, "round {round}");
        let real = found.real_solutions(8);
        let mut exact: Vec<Vec<Rational>> = real.iter().map(|s| s.exact().unwrap()).collect();
        exact.sort();
        assert_eq!(exact, list);
        // The same points twice over: the square of the ideal.
        if round < 2 {
            let found = ideal.product(&ideal).solve().finite().unwrap();
            assert_eq!(found.count(), count);
            assert_eq!(
                found.degree(),
                4 * count,
                "a point of the square counts 4 times"
            );
            let mut got = found.rational_solutions();
            got.sort();
            assert_eq!(got, list);
            assert!(
                found
                    .real_solutions(8)
                    .iter()
                    .all(|s| s.multiplicity() == 4)
            );
        }
    }
}

#[test]
fn forms_are_tried_until_one_tells_the_solutions_apart() {
    // The corners of a square: neither variable, nor their sum or difference.
    let found = solutions_of(&["x", "y"], &["x^2 - 1", "y^2 - 1"]);
    assert_eq!(
        found.parametrisation().form(),
        [Number::from(2), Number::from(1)]
    );
    assert_eq!(
        found.parametrisation().polynomial().to_string(),
        "x^4 - 10*x^2 + 9"
    );
    let mut got = found.rational_solutions();
    got.sort();
    assert_eq!(got, points(&[&[-1, -1], &[-1, 1], &[1, -1], &[1, 1]]));
    // The last variable where it does.
    let found = solutions_of(&["x", "y"], &["x^2 - 1", "y - x"]);
    assert_eq!(
        found.parametrisation().form(),
        [Number::from(0), Number::from(1)]
    );
    // The first where the last does not.
    let found = solutions_of(&["x", "y"], &["x^2 - 2", "y"]);
    assert_eq!(
        found.parametrisation().form(),
        [Number::from(1), Number::from(0)]
    );
    assert_eq!(found.parametrisation().polynomial().to_string(), "x^2 - 2");
    assert_eq!(found.parametrisation().numerators()[1].to_string(), "0");
}

#[test]
fn rational_solutions_are_exact() {
    // (x − 1)(x + 2) = 0, (y − x)(y − 3) = 0, (z − y)(z + x)(z − 5) = 0.
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
    let gens: Vec<_> = ["(x-1)*(x+2)", "(y-x)*(y-3)", "(z-y)*(z+x)*(z-5)"]
        .iter()
        .map(|s| ring.parse(s).unwrap())
        .collect();
    let found = solve(&ring, &gens).finite().unwrap();
    let mut got = found.rational_solutions();
    got.sort();
    let mut want = Vec::new();
    for x in [1i64, -2] {
        for y in [x, 3] {
            for z in [y, -x, 5] {
                let p: Vec<Rational> = [x, y, z].iter().map(|&c| Rational::from(c)).collect();
                if !want.contains(&p) {
                    want.push(p);
                }
            }
        }
    }
    want.sort();
    assert_eq!(got, want);
    assert!(got.iter().all(|p| gens.iter().all(|g| g.eval(p).is_zero())));
    // Fractions, and roots that are not rational beside them.
    let found = solutions_of(&["x", "y"], &["(3*x - 2)*(x^2 - 2)", "7*y - x - 1"]);
    let third = Rational::new(2.into(), 3.into());
    assert_eq!(
        found.rational_solutions(),
        [vec![third, Rational::new(5.into(), 21.into())]]
    );
    assert_eq!((found.count(), found.count_real()), (3, 3));
    // One variable, and no variable.
    let found = solutions_of(&["x"], &["(x^2 + 1)*(2*x - 5)^3"]);
    assert_eq!(
        (found.degree(), found.count(), found.count_real()),
        (5, 3, 1)
    );
    assert_eq!(
        found.rational_solutions(),
        [[Rational::new(5.into(), 2.into())]]
    );
    assert_eq!(found.real_solutions(5)[0].multiplicity(), 3);
}

#[test]
fn small_primes_do_not_change_the_results() {
    // Primes below the degrees, primes that divide the derivative of the parametrisation's
    // polynomial at a solution, denominators of the basis and differences of solutions.
    const SYSTEMS: [&str; 12] = [
        "katsura-3",
        "cyclic-3",
        "eco-4",
        "circle-ellipse",
        "clo-3-1",
        "square-of-points",
        "grid",
        "fat-point-and-two",
        "fat-points-irrational",
        "curvilinear",
        "derivative-small-primes",
        "fractions",
    ];
    let mut done = 0;
    for case in cases("solve") {
        let n = name(&case);
        if !SYSTEMS.contains(&n) || (cfg!(miri) && n != "derivative-small-primes") {
            continue;
        }
        done += 1;
        let (ring, gens) = system(&case);
        let plain = solve(&ring, &gens).finite().unwrap();
        let basis = groebner_basis(&ring, &gens);
        // One small prime before the others: the same form is taken, and the same result.
        for p in [2u64, 3, 5, 7, 31] {
            let other = fglm_testing::with_first_primes(&[p], || solve(&ring, &gens))
                .finite()
                .unwrap();
            assert_eq!(other.parametrisation(), plain.parametrisation(), "{n}, {p}");
            assert_eq!(other.degree(), plain.degree(), "{n}, {p}");
        }
        // Many of them: another form may be taken, of the same solutions.
        let small = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        let other = fglm_testing::with_first_primes(&small, || solve(&ring, &gens))
            .finite()
            .unwrap();
        let p = other.parametrisation();
        let h: Vec<Polynomial<Rational>> = (0..ring.variables()).map(|v| p.coordinate(v)).collect();
        for g in &gens {
            assert!(at_polynomials(g, &h, p.polynomial()).is_zero(), "{n}: {g}");
        }
        assert_eq!(other.degree(), plain.degree(), "{n}");
        assert_eq!(other.count(), plain.count(), "{n}");
        assert_eq!(other.count_real(), plain.count_real(), "{n}");
        assert_eq!(other.is_radical(), plain.is_radical(), "{n}");
        let mut a = other.rational_solutions();
        let mut b = plain.rational_solutions();
        a.sort();
        b.sort();
        assert_eq!(a, b, "{n}");
        let total = |z: &ZeroDimensional| -> usize {
            let p = z.parametrisation();
            p.multiplicities()
                .iter()
                .map(|(q, e)| q.degree().unwrap() * *e as usize)
                .sum()
        };
        assert_eq!(total(&other), plain.degree(), "{n}");
        for v in 0..ring.variables() {
            let m = fglm_testing::with_first_primes(&small, || basis.eliminant(v));
            assert_eq!(m, basis.eliminant(v), "{n}: the eliminant of {v}");
        }
    }
    assert_eq!(done, if cfg!(miri) { 1 } else { SYSTEMS.len() });
}

/// The points of the space over the field of `p` where every generator is 0.
fn by_search(gens: &[MPolynomial<u64>], p: u64) -> Vec<Vec<u64>> {
    let n = gens[0].ring().variables();
    let mut all = Vec::new();
    let mut point = vec![0u64; n];
    loop {
        if gens.iter().all(|g| g.eval(&point) == 0) {
            all.push(point.clone());
        }
        let mut v = n;
        loop {
            if v == 0 {
                return all;
            }
            v -= 1;
            point[v] += 1;
            if point[v] < p {
                break;
            }
            point[v] = 0;
        }
    }
}

#[test]
fn points_in_prime_fields_are_those_of_a_search() {
    let systems: [(&[&str], &[&str]); 9] = [
        (&["x", "y"], &["x^2 + y^2 - 5", "x*y - 2"]),
        (&["x", "y"], &["x^2 - 1", "y^2 - 1"]),
        (&["x", "y"], &["x^3 - x^2", "x*y", "y^3 - 2*y^2"]),
        (
            &["x", "y"],
            &["x^2 + 3*x*y - y^2 - 7", "2*x^2 - x*y + 5*y^2 - 3*x - 11"],
        ),
        (
            &["x", "y", "z"],
            &["x^2 + y + z - 1", "x + y^2 + z - 1", "x + y + z^2 - 1"],
        ),
        (
            &["x", "y", "z"],
            &["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"],
        ),
        (
            &["x", "y", "z"],
            &["(x-1)*(x+2)", "(y-x)*(y-3)", "(z-y)*(z+x)*(z-5)"],
        ),
        (
            &["x", "y", "z"],
            &["x^2 + y^2 + z^2 - 1", "x^2 + z^2 - y", "x - z"],
        ),
        (&["x"], &["x^5 - 3*x^3 + x - 1"]),
    ];
    let primes: &[u64] = if cfg!(miri) {
        &[3]
    } else {
        &[2, 3, 5, 7, 11, 13]
    };
    let mut finite = 0;
    for (vars, gens) in systems.iter().take(if cfg!(miri) { 2 } else { 9 }) {
        for &p in primes {
            let ring = Ring::<u64>::modulo(vars, Order::GradedRevLex, p).unwrap();
            let gens: Vec<_> = gens.iter().map(|s| ring.parse(s).unwrap()).collect();
            let found = solve_prime_field(&ring, &gens);
            let basis = groebner_basis(&ring, &gens);
            assert_eq!(found.dimension(), basis.dimension(), "{gens:?} mod {p}");
            let Solutions::Finite(found) = found else {
                continue;
            };
            finite += 1;
            assert_eq!(found.points(), by_search(&gens, p), "{gens:?} mod {p}");
            assert_eq!(
                Some(Number::from(found.degree())),
                basis.degree(),
                "{gens:?} mod {p}"
            );
            assert!(found.points().len() <= found.degree());
            // The same from a basis of another order.
            let lex = basis.to_lex().unwrap();
            assert_eq!(lex.solve().finite().unwrap(), found);
        }
    }
    assert!(
        finite >= if cfg!(miri) { 1 } else { 40 },
        "{finite} finite systems"
    );
}

#[test]
fn points_in_large_prime_fields() {
    for p in [65521u64, 2147483647, 18446744073709551557] {
        let ring = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedRevLex, p).unwrap();
        let gens: Vec<_> = ["(x-1)*(x+2)", "(y-x)*(y-3)", "(z-y)*(z+x)*(z-5)"]
            .iter()
            .map(|s| ring.parse(s).unwrap())
            .collect();
        let found = solve_prime_field(&ring, &gens).finite().unwrap();
        assert_eq!(found.degree(), 12);
        assert_eq!(found.points().len(), 12);
        assert!(found.points().windows(2).all(|w| w[0] < w[1]));
        for point in found.points() {
            assert!(gens.iter().all(|g| g.eval(point) == 0));
        }
        assert!(found.points().contains(&vec![p - 2, 3, 5]));
        // A circle and a line through two of its points with coordinates in the field, and
        // a conic whose points are not all there.
        let ring = Ring::<u64>::modulo(&["x", "y"], Order::Lex, p).unwrap();
        let gens = [
            ring.parse("x^2 + y^2 - 25").unwrap(),
            ring.parse("x - y - 1").unwrap(),
        ];
        let found = solve_prime_field(&ring, &gens).finite().unwrap();
        assert_eq!(found.points(), [vec![4, 3], vec![p - 3, p - 4]]);
        if cfg!(miri) {
            break;
        }
    }
    // Nothing, and a curve.
    let ring = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 65521).unwrap();
    let p = |s: &str| ring.parse(s).unwrap();
    assert!(matches!(
        solve_prime_field(&ring, &[p("x + y"), p("x + y - 1")]),
        Solutions::Empty
    ));
    assert!(matches!(
        solve_prime_field(&ring, &[p("x^2 - y^3")]),
        Solutions::PositiveDimension(1)
    ));
    assert!(matches!(
        solve_prime_field(&ring, &[]),
        Solutions::PositiveDimension(2)
    ));
}

#[test]
fn minimal_polynomials_and_eliminants() {
    for case in cases("solve").iter().filter(|c| in_scope(c)) {
        let (ring, gens) = system(case);
        let n = name(case);
        let basis = groebner_basis(&ring, &gens);
        if basis.dimension() != Some(0) || case["vdim"].parse::<usize>().unwrap() > 12 {
            continue;
        }
        let variables = ring.variables();
        for v in 0..variables {
            let m = basis.eliminant(v);
            assert!(basis.contains(&ring.from_univariate(&m, v)), "{n}: {v}");
            assert_eq!(m.leading(), Some(&Rational::from(1)), "{n}");
            // No proper divisor is in the ideal.
            for (q, _) in m.factor().1 {
                let less = m.div_rem(&Polynomial::<Rational>::from(q)).0;
                assert!(!basis.contains(&ring.from_univariate(&less, v)), "{n}: {v}");
            }
            // The same from the lexicographic basis with the variable last.
            let mut names: Vec<&str> = ring.names().iter().map(String::as_str).collect();
            let name_of_v = names.remove(v);
            names.push(name_of_v);
            let lex = basis
                .convert(&Ring::<Rational>::new(&names, Order::Lex))
                .unwrap();
            let first = lex.polynomials()[0].to_univariate(variables - 1).unwrap();
            assert_eq!(first, m, "{n}: the eliminant of {v}");
        }
        // A polynomial that is no variable.
        let h = ring
            .parse(&format!("{0}^2 - 2*{0} + 3", ring.names()[0]))
            .unwrap();
        let h = &h + &ring.var(variables - 1);
        let m = basis.minimal_polynomial(&h).unwrap();
        let mut value = ring.zero();
        for c in m.coeffs().iter().rev() {
            value = basis.normal_form(&(&(&value * &h) + &ring.constant(c.clone())));
        }
        assert!(value.is_zero(), "{n}: the minimal polynomial of {h}");
        assert!(m.degree().unwrap() <= case["vdim"].parse().unwrap());
    }
}

#[test]
fn minimal_polynomials_over_prime_fields_and_of_other_ideals() {
    let ring = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 101).unwrap();
    let p = |s: &str| ring.parse(s).unwrap();
    let basis = groebner_basis(&ring, &[p("x^2 - 2"), p("y^2 - 3")]);
    assert_eq!(
        basis.minimal_polynomial(&p("x + y")).unwrap().to_string(),
        "x^4 + 91*x^2 + 1 (mod 101)"
    );
    assert_eq!(basis.eliminant(1).to_string(), "x^2 + 98 (mod 101)");
    // A constant, and the whole ring.
    assert_eq!(
        basis.minimal_polynomial(&p("7")).unwrap().to_string(),
        "x + 94 (mod 101)"
    );
    let whole = groebner_basis(&ring, &[p("x"), p("x - 1")]);
    assert_eq!(
        whole.minimal_polynomial(&p("x")).unwrap().to_string(),
        "1 (mod 101)"
    );
    assert_eq!(whole.eliminant(0).to_string(), "1 (mod 101)");
    // A curve: no minimal polynomial; an eliminant where the curve has a part that fixes x.
    let curve = groebner_basis(&ring, &[p("x*y - 1")]);
    assert!(curve.minimal_polynomial(&p("x")).is_none());
    assert!(curve.eliminant(0).is_zero() && curve.eliminant(1).is_zero());
    let lines = groebner_basis(&ring, &[p("(x - 1)*(x - 2)")]);
    assert_eq!(lines.eliminant(0).to_string(), "x^2 + 98*x + 2 (mod 101)");
    assert!(lines.eliminant(1).is_zero());
    let zero = groebner_basis(&ring, &[]);
    assert!(zero.eliminant(0).is_zero());
}

#[test]
fn shape_positions() {
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    let p = |s: &str| ring.parse(s).unwrap();
    let basis = groebner_basis(&ring, &[p("x - z^2 + 1"), p("y + 2*z"), p("z^3 - 2")]);
    assert!(
        !basis.is_shape_position(),
        "a graded basis of it is not of that shape"
    );
    let lex = basis.to_lex().unwrap();
    let (f, h) = lex.shape_position().unwrap();
    assert_eq!(f.to_string(), "x^3 - 2");
    assert_eq!(h[0].to_string(), "x^2 - 1");
    assert_eq!(h[1].to_string(), "-2*x");
    // Not of the shape: two points with the same last coordinate; a point twice along x.
    let lex = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let q = |s: &str| lex.parse(s).unwrap();
    assert!(!groebner_basis(&lex, &[q("x^2 - 1"), q("y - 3")]).is_shape_position());
    assert!(!groebner_basis(&lex, &[q("x^2"), q("y")]).is_shape_position());
    assert!(groebner_basis(&lex, &[q("x"), q("y^2")]).is_shape_position());
    // The whole ring, a curve and the zero ideal are not; one variable always is.
    assert!(!groebner_basis(&lex, &[q("1")]).is_shape_position());
    assert!(!groebner_basis(&lex, &[q("x - y")]).is_shape_position());
    assert!(!groebner_basis(&lex, &[]).is_shape_position());
    let one = Ring::<Rational>::new(&["t"], Order::Lex);
    let (f, h) = groebner_basis(&one, &[one.parse("2*t^2 - 3").unwrap()])
        .shape_position()
        .unwrap();
    assert_eq!((f.to_string(), h.len()), ("x^2 - 3/2".to_string(), 0));
    // Over a prime field.
    let modular = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    let basis = groebner_basis(
        &modular,
        &[
            modular.parse("x - y^2").unwrap(),
            modular.parse("y^3 - 2").unwrap(),
        ],
    );
    let (f, h) = basis.shape_position().unwrap();
    assert_eq!(
        (f.to_string(), h[0].to_string()),
        ("x^3 + 5 (mod 7)".into(), "x^2 (mod 7)".into())
    );
}

#[test]
fn larger_systems_are_solved() {
    if cfg!(miri) {
        return;
    }
    // Cyclic-5: 70 solutions, 10 of them real; Katsura-4 with every coordinate.
    for case in cases("solve") {
        let n = name(&case);
        if n != "cyclic-5" && n != "noon-3" {
            continue;
        }
        let (gens, found) = finite(&case).unwrap();
        let real = found.real_solutions(30);
        assert_eq!(
            real.len().to_string(),
            case["real"].split(';').count().to_string()
        );
        for s in &real {
            for g in &gens {
                assert!(has_zero(&on_box(g, &s.coordinates())), "{n}: {g}");
            }
        }
        assert!(found.rational_solutions().is_empty(), "{n}");
    }
}
