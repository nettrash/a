//! Gröbner bases: the reduced bases against Singular, msolve and SymPy (`data/groebner.txt`,
//! made by `data/groebner_data.py`), the defining property by plain S-polynomials, the
//! dimension, the degree and the Hilbert function, elimination and the operations on ideals.

use a::math::mpoly::{
    Field, GroebnerBasis, MPolynomial, Order, Residue, Ring, elimination_ideal, groebner_basis,
};
use a::math::numbers::Number;
use a::math::rational::Rational;
use core::cmp::Ordering;
use std::collections::HashMap;

const DATA: &str = include_str!("data/groebner.txt");

/// A case of the data: its lines by their keys.
type Case = HashMap<&'static str, &'static str>;

fn cases() -> Vec<Case> {
    let mut all = Vec::new();
    let mut case = Case::new();
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        if line == "end" {
            all.push(core::mem::take(&mut case));
        } else {
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            case.insert(key, value);
        }
    }
    assert!(all.len() > 100, "the data has its cases");
    all
}

/// Under Miri only a few cases, which take seconds there.
fn in_scope(case: &Case) -> bool {
    const SMALL: [&str; 5] = [
        "katsura-2 0 grevlex",
        "katsura-2 3 lex",
        "twisted-cubic 0 lex",
        "univariate 0 lex",
        "operations monomial 0",
    ];
    !cfg!(miri) || (SMALL.contains(&case["case"]) && case["tool"] == "singular")
}

fn order_of(text: &str) -> Order {
    let list = |s: &str| {
        s.split(',')
            .map(|x| x.parse::<u64>().unwrap())
            .collect::<Vec<_>>()
    };
    match text.split_once(':') {
        None => match text {
            "lex" => Order::Lex,
            "glex" => Order::GradedLex,
            "grevlex" => Order::GradedRevLex,
            other => panic!("an order of the data: {other}"),
        },
        Some(("weighted", w)) => Order::Weighted(list(w)),
        Some(("blocks", b)) => Order::Blocks(list(b).into_iter().map(|x| x as usize).collect()),
        Some(other) => panic!("an order of the data: {other:?}"),
    }
}

fn polys<T: Field>(ring: &Ring<T>, text: &str) -> Vec<MPolynomial<T>> {
    text.split(';')
        .filter(|s| !s.is_empty())
        .map(|s| ring.parse(s).unwrap_or_else(|e| panic!("{s}: {e}")))
        .collect()
}

/// `p` over its leading coefficient, by the ring's own text.
fn monic<T: Field>(p: &MPolynomial<T>) -> MPolynomial<T> {
    let lead = p.ring().constant(p.leading_coeff().unwrap().clone());
    p.ring().parse(&format!("({p})/({lead})")).unwrap()
}

/// The order of two monomials by the definition of `order`.
fn by_definition(order: &Order, a: &[u64], b: &[u64]) -> Ordering {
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
        Order::Lex => a.cmp(b),
        Order::GradedLex => a
            .iter()
            .sum::<u64>()
            .cmp(&b.iter().sum())
            .then_with(|| a.cmp(b)),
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

fn divides(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

/// What every basis is: a Gröbner basis by the plain check, reduced, monic, sorted, with the
/// generators in its ideal.
fn check_basis<T: Field>(g: &GroebnerBasis<T>, generators: &[MPolynomial<T>], name: &str) {
    assert!(
        GroebnerBasis::is_groebner_basis(g.polynomials()),
        "{name}: the S-polynomials"
    );
    check_shape(g, generators, name);
}

/// The same without the plain check of the S-polynomials, which is slow for the larger bases.
fn check_shape<T: Field>(g: &GroebnerBasis<T>, generators: &[MPolynomial<T>], name: &str) {
    for f in generators {
        assert!(g.contains(f), "{name}: {f} is in the ideal");
        assert!(g.normal_form(f).is_zero(), "{name}");
    }
    let leads = g.leading_monomials();
    for (i, p) in g.polynomials().iter().enumerate() {
        assert!(p.ring() == g.ring(), "{name}");
        let one = g.ring().one();
        assert_eq!(p.leading_coeff(), one.leading_coeff(), "{name}: monic");
        for (j, lead) in leads.iter().enumerate() {
            for (k, (_, e)) in p.terms().enumerate() {
                assert!(
                    (i == j && k == 0) || !divides(lead, &e),
                    "{name}: a term of {p} is divisible by the leading monomial {lead:?}"
                );
            }
        }
    }
    for pair in leads.windows(2) {
        assert_eq!(
            by_definition(g.ring().order(), &pair[0], &pair[1]),
            Ordering::Less,
            "{name}: the smallest leading monomial first"
        );
    }
    assert_eq!(g.len(), g.polynomials().len());
    assert_eq!(g.is_empty(), g.polynomials().is_empty());
}

/// The polynomials of `text`, monic, are those of the basis.
fn same_basis<T: Field>(g: &GroebnerBasis<T>, text: &str, name: &str) {
    let expected: Vec<MPolynomial<T>> = polys(g.ring(), text)
        .iter()
        .filter(|p| !p.is_zero())
        .map(monic)
        .collect();
    assert_eq!(g.len(), expected.len(), "{name}: the size of the basis");
    for p in &expected {
        assert!(g.polynomials().contains(p), "{name}: {p} is of the basis");
    }
}

/// The monomials of the degree at most `s` that none of `leads` divides, counted one by one.
fn count_outside(leads: &[Vec<u64>], n: usize, s: u64) -> u64 {
    fn walk(leads: &[Vec<u64>], e: &mut Vec<u64>, v: usize, left: u64) -> u64 {
        if leads.iter().any(|l| divides(l, e)) {
            return 0;
        }
        if v == e.len() {
            return 1;
        }
        let mut total = 0;
        for x in 0..=left {
            e[v] = x;
            total += walk(leads, e, v + 1, left - x);
        }
        e[v] = 0;
        total
    }
    walk(leads, &mut vec![0; n], 0, s)
}

/// A case of a basis in the ring `ring`.
fn basis_case<T: Field>(ring: &Ring<T>, case: &Case) {
    let name = format!("{} ({})", case["case"], case["tool"]);
    let generators = polys(ring, case["gens"]);
    let g = groebner_basis(ring, &generators);
    // The plain check of every pair is slow for the larger bases in a build without
    // optimisation: those are checked over the rationals and modulo 32003, and compared with
    // the reference modulo every prime.
    if g.len() <= 16 || ["0", "32003"].contains(&case["char"]) {
        check_basis(&g, &generators, &name);
    } else {
        check_shape(&g, &generators, &name);
    }
    same_basis(&g, case["basis"], &name);
    assert_eq!(g, GroebnerBasis::buchberger(ring, &generators), "{name}");
    let Some(dim) = case.get("dim") else {
        return;
    };
    let (dim, mult, vdim): (i64, &str, i64) = (
        dim.parse().unwrap(),
        case["mult"],
        case["vdim"].parse().unwrap(),
    );
    assert_eq!(
        g.dimension().map(|d| d as i64),
        (dim >= 0).then_some(dim),
        "{name}: dim"
    );
    assert_eq!(g.is_zero_dimensional(), dim == 0, "{name}");
    assert_eq!(g.is_whole_ring(), dim < 0, "{name}");
    let degree = g.degree();
    assert_eq!(
        degree.as_ref().map(|d| d.to_string()),
        (dim >= 0).then(|| mult.to_string()),
        "{name}: mult"
    );
    let standard = g.standard_monomials();
    assert_eq!(
        standard.as_ref().map(|s| s.len() as i64),
        (dim == 0).then_some(vdim),
        "{name}: vdim"
    );
    if let Some(standard) = standard {
        let leads = g.leading_monomials();
        assert!(
            standard
                .iter()
                .all(|e| !leads.iter().any(|l| divides(l, e))),
            "{name}"
        );
        for pair in standard.windows(2) {
            assert_eq!(
                by_definition(ring.order(), &pair[0], &pair[1]),
                Ordering::Less,
                "{name}"
            );
        }
        assert_eq!(degree, Some(Number::from(standard.len() as u64)), "{name}");
    }
    // The Hilbert polynomial has the dimension as its degree and the degree over d! in front.
    let hp = g.hilbert_polynomial();
    assert_eq!(
        hp.degree().map(|d| d as i64),
        (dim >= 0).then_some(dim),
        "{name}"
    );
    if let (Some(lead), Some(degree)) = (hp.leading(), &degree) {
        let factorial: u64 = (1..=dim as u64).product();
        assert_eq!(
            lead * &Rational::from(factorial),
            Rational::from(degree.clone()),
            "{name}"
        );
    }
}

/// The ring of a case over the rationals, a prime of one word, or the same prime as one of any
/// size.
fn with_rings(
    case: &Case,
    names: &[&str],
    order: Order,
    rational: impl Fn(&Ring<Rational>),
    word: impl Fn(&Ring<u64>),
    big: impl Fn(&Ring<Residue>),
) {
    let p: u64 = case["char"].parse().unwrap();
    if p == 0 {
        rational(&Ring::<Rational>::new(names, order));
    } else {
        word(&Ring::<u64>::modulo(names, order.clone(), p).unwrap());
        // The same over the residues of any size, for the smaller systems.
        if case.get("basis").is_none_or(|b| b.len() < 400) {
            big(&Ring::<Residue>::modulo_number(names, order, &Number::from(p)).unwrap());
        }
    }
}

#[test]
fn reduced_bases_dimensions_and_degrees_are_those_of_the_reference_tools() {
    let mut count = 0;
    for case in cases()
        .iter()
        .filter(|c| c.contains_key("basis") && in_scope(c))
    {
        let names: Vec<&str> = case["vars"].split(',').collect();
        with_rings(
            case,
            &names,
            order_of(case["order"]),
            |r| basis_case(r, case),
            |r| basis_case(r, case),
            |r| basis_case(r, case),
        );
        count += 1;
    }
    assert!(cfg!(miri) || count > 200, "{count} cases");
}

/// A case of an elimination.
fn elimination_case<T: Field>(ring: &Ring<T>, case: &Case) {
    let name = case["case"];
    let generators = polys(ring, case["gens"]);
    let gone: Vec<usize> = case["eliminate"]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let e = elimination_ideal(ring, &generators, &gone);
    let whole = groebner_basis(ring, &generators);
    assert_eq!(e, whole.eliminate(&gone), "{name}");
    // The ring: the eliminated variables, then the others.
    let mut names: Vec<&str> = gone.iter().map(|&v| ring.names()[v].as_str()).collect();
    names.extend(case["elim_vars"].split(',').filter(|s| !s.is_empty()));
    assert_eq!(e.ring().names(), names, "{name}");
    assert_eq!(
        e.ring().order(),
        &Order::elimination(gone.len(), names.len()),
        "{name}"
    );
    check_basis(&e, &[], name);
    same_basis(&e, case["elim_basis"], name);
    for p in e.polynomials() {
        assert!(
            (0..gone.len()).all(|v| p.degree(v) == Some(0)),
            "{name}: {p}"
        );
        // Back in the ring of the generators it is of their ideal.
        let back = ring.parse(&p.to_string()).unwrap();
        assert!(whole.contains(&back), "{name}: {p}");
    }
}

#[test]
fn elimination_ideals_are_those_of_singular() {
    let mut count = 0;
    for case in cases()
        .iter()
        .filter(|c| c.contains_key("eliminate") && !cfg!(miri))
    {
        let names: Vec<&str> = case["vars"].split(',').collect();
        for order in [Order::GradedRevLex, Order::Lex] {
            with_rings(
                case,
                &names,
                order,
                |r| elimination_case(r, case),
                |r| elimination_case(r, case),
                |r| elimination_case(r, case),
            );
        }
        count += 1;
    }
    assert!(cfg!(miri) || count >= 20, "{count} cases");
}

/// A case of the operations on ideals.
fn operations_case<T: Field>(ring: &Ring<T>, case: &Case) {
    let name = case["case"];
    let a = groebner_basis(ring, &polys(ring, case["gens"]));
    let b = groebner_basis(ring, &polys(ring, case["other"]));
    let f = ring.parse(case["by"]).unwrap();
    let results = [
        ("sum", a.sum(&b)),
        ("product", a.product(&b)),
        ("intersect", a.intersection(&b)),
        ("quotient", a.quotient(&f)),
        ("saturation", a.saturation(&f)),
    ];
    for (key, g) in &results {
        let name = format!("{name}: {key}");
        check_basis(g, &[], &name);
        same_basis(g, case[key], &name);
    }
    // The product is in the intersection, which is in both; the ideal in its quotient, which
    // is in its saturation.
    let [sum, product, meet, quotient, saturation] = &results.map(|r| r.1);
    assert!(
        product.polynomials().iter().all(|p| meet.contains(p)),
        "{name}"
    );
    assert!(
        meet.polynomials()
            .iter()
            .all(|p| a.contains(p) && b.contains(p)),
        "{name}"
    );
    assert!(
        a.polynomials()
            .iter()
            .all(|p| sum.contains(p) && quotient.contains(p)),
        "{name}"
    );
    assert!(
        quotient.polynomials().iter().all(|p| a.contains(&(p * &f))),
        "{name}"
    );
    assert!(
        quotient
            .polynomials()
            .iter()
            .all(|p| saturation.contains(p)),
        "{name}"
    );
    assert_eq!(&saturation.saturation(&f), saturation, "{name}");
    assert_eq!(&b.intersection(&a), meet, "{name}");
    assert_eq!(&a.intersection(&a), &a, "{name}");
}

#[test]
fn operations_on_ideals_are_those_of_singular() {
    let mut count = 0;
    for case in cases()
        .iter()
        .filter(|c| c.contains_key("intersect") && in_scope(c))
    {
        let names: Vec<&str> = case["vars"].split(',').collect();
        with_rings(
            case,
            &names,
            Order::GradedRevLex,
            |r| operations_case(r, case),
            |r| operations_case(r, case),
            |r| operations_case(r, case),
        );
        count += 1;
    }
    assert!(cfg!(miri) || count >= 10, "{count} cases");
}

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

const SYSTEMS: [(&[&str], &[&str]); 5] = [
    (&["x", "y", "z"], &["x^2+y+z-1", "x+y^2+z-1", "x+y+z^2-1"]),
    (&["x", "y", "z"], &["x*z-y^2", "x^3-z^2"]),
    (
        &["a", "b", "c"],
        &["a+2*b+2*c-1", "a^2+2*b^2+2*c^2-a", "2*a*b+2*b*c-b"],
    ),
    (
        &["x", "y", "z"],
        &["x*(x-1)", "x*(y-2)", "x*z", "y*(x-1)", "y*(y-2)", "y*z"],
    ),
    (
        &["a", "b", "c", "d"],
        &[
            "a+b+c+d",
            "a*b+b*c+c*d+d*a",
            "a*b*c+b*c*d+c*d*a+d*a*b",
            "a*b*c*d-1",
        ],
    ),
];

fn all_orders(n: usize) -> Vec<Order> {
    let mut all = vec![
        Order::Lex,
        Order::GradedLex,
        Order::GradedRevLex,
        Order::Weighted((1..=n as u64).rev().collect()),
    ];
    for k in 1..n {
        all.push(Order::elimination(k, n));
    }
    all
}

/// The basis does not depend on the generators of the ideal: shuffled, scaled, repeated, and
/// each plus multiples of others.
fn uniqueness<T: Field>(ring: &Ring<T>, text: &[&str], g: &mut Gen) {
    let generators = polys(ring, &text.join(";"));
    let basis = groebner_basis(ring, &generators);
    for _ in 0..3 {
        let mut other = generators.clone();
        for i in (1..other.len()).rev() {
            other.swap(i, g.below(i as u64 + 1) as usize);
        }
        // A step that the same step with the other sign undoes: the same ideal.
        for _ in 0..4 {
            let count = other.len() as u64;
            let (i, j) = (g.below(count) as usize, g.below(count) as usize);
            if i != j {
                let c = ring.integer(&Number::from(g.below(5) + 1));
                let m = match g.below(2) {
                    0 => &ring.var(g.below(ring.variables() as u64) as usize) + &c,
                    _ => c,
                };
                other[i] = &other[i] + &(&m * &other[j]);
            }
        }
        let k = g.below(other.len() as u64) as usize;
        other[k] = &other[k] * &ring.integer(&Number::from(3));
        other.push(ring.zero());
        other.push(other[0].clone());
        assert_eq!(
            groebner_basis(ring, &other),
            basis,
            "{text:?} {:?}",
            ring.order()
        );
    }
}

#[test]
fn the_reduced_basis_does_not_depend_on_the_generators() {
    let mut g = Gen(0x58_c001);
    let systems = if cfg!(miri) {
        &SYSTEMS[1..2]
    } else {
        &SYSTEMS[..]
    };
    for (names, text) in systems {
        let orders = if cfg!(miri) {
            vec![Order::GradedRevLex]
        } else {
            all_orders(names.len())
        };
        for order in orders {
            if !cfg!(miri) {
                let ring = Ring::<Rational>::new(names, order.clone());
                uniqueness(&ring, text, &mut g);
            }
            let ring = Ring::<u64>::modulo(names, order.clone(), 65_521).unwrap();
            uniqueness(&ring, text, &mut g);
            let ring = Ring::<u64>::modulo(names, order, 5).unwrap();
            uniqueness(&ring, text, &mut g);
        }
    }
}

#[test]
fn the_plain_check_tells_a_basis_from_generators() {
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
    let f = polys(&ring, "x^2+y+z-1;x+y^2+z-1;x+y+z^2-1");
    assert!(!GroebnerBasis::is_groebner_basis(&f));
    // The same generators have coprime leading monomials by the degree: a basis as they are.
    let graded = ring.with_order(Order::GradedRevLex);
    let by_degree: Vec<_> = f.iter().map(|p| p.in_ring(&graded)).collect();
    assert!(GroebnerBasis::is_groebner_basis(&by_degree));
    assert_eq!(groebner_basis(&graded, &by_degree).polynomials().len(), 3);
    let g = groebner_basis(&ring, &f);
    // A basis that is not reduced: scaled, with multiples and zeros among it.
    let mut loose: Vec<_> = g
        .polynomials()
        .iter()
        .map(|p| p * &ring.integer(&Number::from(-6)))
        .collect();
    loose.push(&g.polynomials()[0] * &ring.parse("x*y - 1/3").unwrap());
    loose.push(ring.zero());
    loose.reverse();
    assert!(GroebnerBasis::is_groebner_basis(&loose));
    assert_eq!(groebner_basis(&ring, &loose), g);
    // Generators that are no bases: the textbook's, and the cyclic ones.
    let other = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    assert!(!GroebnerBasis::is_groebner_basis(&polys(
        &other,
        "x^3-2*x*y;x^2*y-2*y^2+x"
    )));
    assert!(!GroebnerBasis::is_groebner_basis(&polys(
        &ring,
        "x+y+z;x*y+y*z+z*x;x*y*z-1"
    )));
    // A basis with a polynomial changed by one that is not of the ideal is none of the ideal.
    for change in 0..g.len() {
        let mut part = g.polynomials().to_vec();
        part[change] = &part[change] + &ring.one();
        assert_ne!(groebner_basis(&ring, &part), g, "with {change} changed");
    }
    // One polynomial alone always is; so are coprime leading monomials; so is nothing.
    assert!(GroebnerBasis::is_groebner_basis(&f[..1]));
    assert!(GroebnerBasis::is_groebner_basis(&polys(
        &ring,
        "x^2 - y;y^3 - z;z^4 - 1"
    )));
    assert!(GroebnerBasis::<Rational>::is_groebner_basis(&[]));
    assert!(GroebnerBasis::is_groebner_basis(&[ring.zero()]));
}

#[test]
fn normal_forms_are_the_remainders_of_the_classes() {
    let mut gen_ = Gen(0x58_c002);
    // Under Miri one order, one round and small exponents.
    let (rounds, top) = if cfg!(miri) { (1, 2) } else { (12, 4) };
    let orders = [Order::GradedRevLex, Order::Lex, Order::elimination(1, 3)];
    for order in orders.into_iter().take(if cfg!(miri) { 1 } else { 3 }) {
        let ring = Ring::<Rational>::new(&["x", "y", "z"], order);
        let f = polys(&ring, "x^2+y+z-1;x+y^2+z-1;x+y+z^2-1");
        let g = groebner_basis(&ring, &f);
        let leads = g.leading_monomials();
        let mut random = |terms: u64| {
            let list: Vec<(Rational, Vec<u64>)> = (0..terms)
                .map(|_| {
                    let c = Rational::new(
                        Number::from(gen_.below(19) as i64 - 9),
                        Number::from(gen_.below(5) + 1),
                    );
                    (c, (0..3).map(|_| gen_.below(top)).collect())
                })
                .collect();
            ring.from_terms(&list)
        };
        for _ in 0..rounds {
            let (a, b, q) = (random(6), random(6), random(3));
            let (na, nb) = (g.normal_form(&a), g.normal_form(&b));
            for (_, e) in na.terms() {
                assert!(!leads.iter().any(|l| divides(l, &e)), "{na}");
            }
            assert_eq!(&na + &nb, g.normal_form(&(&a + &b)));
            assert_eq!(g.normal_form(&na), na);
            assert_eq!(g.normal_form(&(&a + &(&q * &f[1]))), na);
            assert_eq!(g.normal_form(&(&a * &b)), g.normal_form(&(&na * &nb)));
            assert!(g.contains(&(&a - &na)));
            assert_eq!(g.contains(&a), na.is_zero());
        }
        assert!(g.normal_form(&ring.zero()).is_zero());
    }
    // Modulo the zero ideal a polynomial is its own normal form; modulo the whole ring, 0.
    let ring = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    let p = ring.parse("3*x^2*y + 5").unwrap();
    assert_eq!(groebner_basis(&ring, &[]).normal_form(&p), p);
    assert!(
        groebner_basis(&ring, &[ring.parse("3").unwrap()])
            .normal_form(&p)
            .is_zero()
    );
}

#[test]
fn the_hilbert_function_counts_the_standard_monomials() {
    let top = if cfg!(miri) { 4 } else { 9 };
    let systems = if cfg!(miri) {
        &SYSTEMS[1..2]
    } else {
        &SYSTEMS[..]
    };
    for (names, text) in systems {
        let n = names.len();
        let graded = Ring::<u64>::modulo(names, Order::GradedRevLex, 32_003).unwrap();
        let reference = groebner_basis(&graded, &polys(&graded, &text.join(";")));
        let leads = reference.leading_monomials();
        let counts: Vec<Number> = (0..=top)
            .map(|s| Number::from(count_outside(&leads, n, s)))
            .collect();
        for order in all_orders(n) {
            let ring = graded.with_order(order.clone());
            let g = groebner_basis(&ring, &polys(&ring, &text.join(";")));
            let values: Vec<Number> = (0..=top).map(|s| g.hilbert_function(s)).collect();
            assert_eq!(values, counts, "{text:?} {order:?}");
            assert_eq!(
                g.hilbert_numerator(),
                reference.hilbert_numerator(),
                "{order:?}"
            );
            assert_eq!(g.degree(), reference.degree(), "{order:?}");
            assert_eq!(g.dimension(), reference.dimension(), "{order:?}");
            // The polynomial is the function from some degree on: here, at 40.
            let at = g.hilbert_polynomial().eval(&Rational::from(40));
            assert_eq!(
                at,
                Rational::from(g.hilbert_function(40)),
                "{text:?} {order:?}"
            );
        }
    }
}

#[test]
fn dimensions_and_degrees_of_ideals_of_positive_dimension() {
    // The generators, the dimension and the degree; under every order, the lexicographic
    // ones included, whose leading monomials alone would give other degrees.
    let table: [(&[&str], &str, usize, u64); 9] = [
        (&["x", "y", "z"], "y-x^2;z-x^3", 1, 3),
        (&["z", "y", "x"], "y-x^2;z-x^3", 1, 3),
        (&["y", "x"], "y-x^2", 1, 2),
        (&["x", "y"], "y-x^2", 1, 2),
        (&["x", "y", "z"], "x^2*y-z^3+1", 2, 3),
        (
            &["x", "y", "z"],
            "x*(x-1);x*(y-2);x*z;y*(x-1);y*(y-2);y*z",
            1,
            1,
        ),
        (&["x", "y", "z", "w"], "x*z;x*w;y*z;y*w", 2, 2),
        (&["x", "y", "z"], "x*y;x*z", 2, 1),
        (&["x", "y", "z", "w"], "x*w-y*z;y^2-x*z;z^2-y*w", 2, 3),
    ];
    let table = if cfg!(miri) { &table[..3] } else { &table[..] };
    for (names, text, dimension, degree) in table {
        for order in all_orders(names.len()) {
            let ring = Ring::<Rational>::new(names, order.clone());
            let g = groebner_basis(&ring, &polys(&ring, text));
            assert_eq!(g.dimension(), Some(*dimension), "{text} {order:?}");
            assert_eq!(g.degree(), Some(Number::from(*degree)), "{text} {order:?}");
            assert!(!g.is_zero_dimensional() && !g.is_whole_ring());
            assert_eq!(g.standard_monomials(), None);
            assert_eq!(g.hilbert_polynomial().degree(), Some(*dimension));
        }
    }
}

#[test]
fn the_edges_of_ideals() {
    for order in all_orders(3) {
        let ring = Ring::<Rational>::new(&["x", "y", "z"], order);
        // The zero ideal.
        for generators in [vec![], vec![ring.zero()], vec![ring.zero(), ring.zero()]] {
            let zero = groebner_basis(&ring, &generators);
            assert!(zero.is_empty() && !zero.is_whole_ring());
            assert_eq!(zero.len(), 0);
            assert_eq!(
                (zero.dimension(), zero.degree()),
                (Some(3), Some(Number::from(1)))
            );
            assert_eq!(zero.standard_monomials(), None);
            assert_eq!(zero.hilbert_numerator(), [Number::from(1)]);
            assert_eq!(zero.hilbert_function(2), Number::from(10));
            assert!(zero.contains(&ring.zero()) && !zero.contains(&ring.one()));
            assert!(zero.eliminate(&[1]).is_empty());
            assert_eq!(zero.sum(&zero), zero);
        }
        // The whole ring: a constant, and generators without a common zero.
        for text in ["5", "x*y-1;x;z", "x^2+1;x^2+2;y", "x-1;x-2"] {
            let whole = groebner_basis(&ring, &polys(&ring, text));
            assert!(whole.is_whole_ring() && !whole.is_empty(), "{text}");
            assert_eq!(whole.polynomials(), [ring.one()]);
            assert_eq!((whole.dimension(), whole.degree()), (None, None));
            assert_eq!(whole.standard_monomials(), None);
            assert!(whole.hilbert_numerator().is_empty());
            assert!(whole.hilbert_polynomial().is_zero());
            assert!(whole.hilbert_function(5).is_zero());
            assert!(whole.contains(&ring.var(2)));
            assert!(whole.eliminate(&[0, 1]).is_whole_ring());
        }
        // One generator is its own basis, monic.
        let one = groebner_basis(&ring, &polys(&ring, "-2*x*y + 4*z"));
        assert_eq!(one.len(), 1);
        assert_eq!(one.polynomials()[0], ring.parse("x*y - 2*z").unwrap());
        assert_eq!(
            (one.dimension(), one.degree()),
            (Some(2), Some(Number::from(2)))
        );
        // A point.
        let point = groebner_basis(&ring, &polys(&ring, "x-1;y-2;z-3"));
        assert_eq!(point.standard_monomials(), Some(vec![vec![0, 0, 0]]));
        assert_eq!(
            point.normal_form(&ring.parse("x*y*z + x").unwrap()),
            ring.parse("7").unwrap()
        );
    }
    // One variable: the greatest common divisor.
    let ring = Ring::<Rational>::new(&["x"], Order::Lex);
    let g = groebner_basis(&ring, &polys(&ring, "x^4-1;x^6-1;2*x^10-2"));
    assert_eq!(g.polynomials(), [ring.parse("x^2-1").unwrap()]);
    assert_eq!(g.standard_monomials(), Some(vec![vec![0], vec![1]]));
    assert!(g.eliminate(&[0]).is_empty());
    // The characteristic 2: squares of sums, and x² + x for the points of the field.
    let ring = Ring::<u64>::modulo(&["x", "y", "z"], Order::Lex, 2).unwrap();
    let f = polys(&ring, "x^2+x;y^2+y;z^2+z;x*y+z;(x+y+z)^2+1");
    let g = groebner_basis(&ring, &f);
    check_basis(&g, &f, "the characteristic 2");
    // The points of the field with x·y = z and x + y + z = 1: (1, 0, 0), (0, 1, 0), (1, 1, 1).
    assert_eq!(g.degree(), Some(Number::from(3)));
    assert_eq!(g.standard_monomials().map(|m| m.len()), Some(3));
    let vanishing = polys(&ring, "x+y+z+1;x*y+z;(x+1)*(y+1);z*(x+1);z*(y+1)");
    assert!(vanishing.iter().all(|p| g.contains(p)));
    assert!(!g.contains(&ring.var(2)) && !g.contains(&ring.parse("x+y").unwrap()));
}

#[test]
fn a_prime_of_any_size_gives_the_image_of_the_rational_basis() {
    let p: Number = "170141183460469231731687303715884105727".parse().unwrap();
    let text = if cfg!(miri) {
        "a+2*b-1;a^2+2*b^2-a"
    } else {
        "a+2*b+2*c+2*d-1;a^2+2*b^2+2*c^2+2*d^2-a;2*a*b+2*b*c+2*c*d-b;b^2+2*a*c+2*b*d-c"
    };
    for order in [Order::GradedRevLex, Order::Lex] {
        let rational = Ring::<Rational>::new(&["a", "b", "c", "d"], order.clone());
        let over_q = groebner_basis(&rational, &polys(&rational, text));
        let ring = Ring::<Residue>::modulo_number(&["a", "b", "c", "d"], order, &p).unwrap();
        let f = polys(&ring, text);
        let g = groebner_basis(&ring, &f);
        check_basis(&g, &f, "a prime of 127 bits");
        // The prime divides no denominator and no leading coefficient of the work here.
        let image: Vec<_> = over_q
            .polynomials()
            .iter()
            .map(|q| ring.parse(&q.to_string()).unwrap())
            .collect();
        assert_eq!(g.polynomials(), image);
        assert_eq!(g.degree(), over_q.degree());
    }
}

#[test]
#[should_panic(expected = "different rings")]
fn generators_of_another_ring_are_refused() {
    let a = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let b = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    let _ = groebner_basis(&a, &[b.var(0)]);
}

#[test]
#[should_panic(expected = "listed twice")]
fn a_variable_is_eliminated_once() {
    let ring = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let _ = groebner_basis(&ring, &[ring.var(0)]).eliminate(&[1, 1]);
}

#[test]
#[should_panic(expected = "no such variable")]
fn only_variables_of_the_ring_are_eliminated() {
    let ring = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let _ = elimination_ideal(&ring, &[ring.var(0)], &[2]);
}
