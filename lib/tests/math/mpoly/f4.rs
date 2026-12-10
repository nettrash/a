//! F4 over the primes of one word and the multi-modular method over the rationals: the defining
//! properties of a reduced Gröbner basis, checked here with the public division; bases by
//! Singular and msolve (`data/f4_reference.txt`, made by `data/f4_reference.py`); and a plain
//! Buchberger's algorithm written here as an oracle.
//!
//! The larger families are in tests marked `#[ignore]`, for a release build:
//!
//! ```text
//! cargo test --release --test math mpoly::f4 -- --ignored
//! ```

use a::math::mpoly::f4_testing as f4;
use a::math::mpoly::{Coefficient, MPolynomial, Order, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;

const REFERENCE: &str = include_str!("data/f4_reference.txt");

/// The largest prime below `2^62`, and the largest of one word.
const P62: u64 = 4_611_686_018_427_387_847;
const P64: u64 = 18_446_744_073_709_551_557;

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

// ---------------------------------------------------------------------------------------------
// The tools of the checks: all of them on the public interface alone.
// ---------------------------------------------------------------------------------------------

fn one<T: Coefficient>(ring: &Ring<T>) -> T {
    ring.one().leading_coeff().expect("1").clone()
}

/// The polynomial divided by its leading coefficient.
fn monic<T: Coefficient>(p: &MPolynomial<T>) -> MPolynomial<T> {
    let lead = p.ring().constant(p.leading_coeff().expect("not 0").clone());
    p.div_exact(&lead).expect("a field")
}

/// Whether the monomial `a` is greater than `b` in the ring's order.
fn greater<T: Coefficient>(ring: &Ring<T>, a: &[u64], b: &[u64]) -> bool {
    let sum = &ring.term(one(ring), a) + &ring.term(one(ring), b);
    a != b && sum.leading_exponents().as_deref() == Some(a)
}

fn divides(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

/// The S-polynomial of two polynomials of leading coefficient 1.
fn s_polynomial<T: Coefficient>(f: &MPolynomial<T>, g: &MPolynomial<T>) -> MPolynomial<T> {
    let ring = f.ring();
    let (a, b) = (
        f.leading_exponents().expect("not 0"),
        g.leading_exponents().expect("not 0"),
    );
    let up = |own: &[u64], other: &[u64]| -> Vec<u64> {
        own.iter()
            .zip(other)
            .map(|(x, y)| y.saturating_sub(*x))
            .collect()
    };
    &(&ring.term(one(ring), &up(&a, &b)) * f) - &(&ring.term(one(ring), &up(&b, &a)) * g)
}

fn remainder<T: Coefficient>(p: &MPolynomial<T>, by: &[MPolynomial<T>]) -> MPolynomial<T> {
    let by: Vec<&MPolynomial<T>> = by.iter().collect();
    p.div_rem(&by).1
}

/// The form of a reduced basis: leading coefficients 1, no term that the leading monomial of
/// another element divides, and the elements sorted with the least leading monomial first.
fn assert_reduced<T: Coefficient>(ring: &Ring<T>, basis: &[MPolynomial<T>], what: &str) {
    let leads: Vec<Vec<u64>> = basis
        .iter()
        .map(|g| g.leading_exponents().expect("no element is 0"))
        .collect();
    for (i, g) in basis.iter().enumerate() {
        assert!(
            g.leading_coeff().is_some_and(|c| *c == one(ring)),
            "{what}: monic"
        );
        for (k, (_, e)) in g.terms().enumerate() {
            for (j, l) in leads.iter().enumerate() {
                assert!(
                    (i == j && k == 0) || !divides(l, &e),
                    "{what}: a term of element {i} is divisible by the leading monomial of {j}"
                );
            }
        }
    }
    for pair in leads.windows(2) {
        assert!(greater(ring, &pair[1], &pair[0]), "{what}: sorted");
    }
}

/// The defining property: every generator and every S-polynomial reduces to zero. Pairs of
/// coprime leading monomials are left out (their S-polynomials always reduce to zero).
fn assert_groebner<T: Coefficient>(
    ring: &Ring<T>,
    generators: &[MPolynomial<T>],
    basis: &[MPolynomial<T>],
    what: &str,
) {
    assert_reduced(ring, basis, what);
    if generators.iter().all(MPolynomial::is_zero) {
        assert!(basis.is_empty(), "{what}: the zero ideal");
        return;
    }
    for g in generators {
        assert!(remainder(g, basis).is_zero(), "{what}: a generator is left");
    }
    for (i, f) in basis.iter().enumerate() {
        for g in &basis[..i] {
            let (a, b) = (
                f.leading_exponents().unwrap(),
                g.leading_exponents().unwrap(),
            );
            if a.iter().zip(&b).all(|(x, y)| *x == 0 || *y == 0) {
                continue;
            }
            assert!(
                remainder(&s_polynomial(f, g), basis).is_zero(),
                "{what}: an S-polynomial is left"
            );
        }
    }
}

/// Buchberger's algorithm as the textbooks have it, and the reduction of its result: the
/// reduced Gröbner basis, sorted as F4 sorts it.
fn buchberger<T: Coefficient>(
    ring: &Ring<T>,
    generators: &[MPolynomial<T>],
) -> Vec<MPolynomial<T>> {
    buchberger_within(ring, generators, usize::MAX).expect("no limit")
}

/// [`buchberger`], given up (`None`) when the basis passes `limit` elements or one of them
/// `4·limit` terms: its plain steps are slow then.
fn buchberger_within<T: Coefficient>(
    ring: &Ring<T>,
    generators: &[MPolynomial<T>],
    limit: usize,
) -> Option<Vec<MPolynomial<T>>> {
    let mut basis: Vec<MPolynomial<T>> = generators
        .iter()
        .filter(|g| !g.is_zero())
        .map(monic)
        .collect();
    let mut pairs: Vec<(usize, usize)> = (0..basis.len())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .collect();
    while let Some((i, j)) = pairs.pop() {
        let r = remainder(&s_polynomial(&basis[i], &basis[j]), &basis);
        if !r.is_zero() {
            if basis.len() >= limit || r.len() / 4 >= limit {
                return None;
            }
            pairs.extend((0..basis.len()).map(|k| (basis.len(), k)));
            basis.push(monic(&r));
        }
    }
    // The elements whose leading monomial no other's divides, one of each.
    let leads: Vec<Vec<u64>> = basis
        .iter()
        .map(|g| g.leading_exponents().unwrap())
        .collect();
    let keep: Vec<usize> = (0..basis.len())
        .filter(|&i| {
            !(0..basis.len())
                .any(|j| j != i && divides(&leads[j], &leads[i]) && (leads[j] != leads[i] || j < i))
        })
        .collect();
    let minimal: Vec<MPolynomial<T>> = keep.iter().map(|&i| basis[i].clone()).collect();
    let mut reduced: Vec<MPolynomial<T>> = minimal
        .iter()
        .map(|g| {
            let lead = ring.term(one(ring), &g.leading_exponents().unwrap());
            &lead + &remainder(&(g - &lead), &minimal)
        })
        .collect();
    reduced.sort_by(|a, b| {
        let (a, b) = (
            a.leading_exponents().unwrap(),
            b.leading_exponents().unwrap(),
        );
        if greater(ring, &a, &b) {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Less
        }
    });
    Some(reduced)
}

fn orders(n: usize) -> Vec<Order> {
    let mut all = vec![
        Order::Lex,
        Order::GradedLex,
        Order::GradedRevLex,
        Order::Weighted((1..=n as u64).rev().collect()),
    ];
    for k in 1..n {
        all.push(Order::elimination(k, n));
    }
    if n >= 3 {
        all.push(Order::Blocks(vec![1, n - 2, 1]));
    }
    all
}

fn random<T: Coefficient>(
    g: &mut Gen,
    ring: &Ring<T>,
    terms: u64,
    top: u64,
    coeff: &impl Fn(&mut Gen) -> T,
) -> MPolynomial<T> {
    let n = ring.variables();
    let count = 1 + g.below(terms);
    let list: Vec<(T, Vec<u64>)> = (0..count)
        .map(|_| (coeff(g), (0..n).map(|_| g.below(top + 1)).collect()))
        .collect();
    ring.from_terms(&list)
}

// ---------------------------------------------------------------------------------------------
// The families of systems, as `data/f4_reference.py` makes them.
// ---------------------------------------------------------------------------------------------

fn system(family: &str, n: usize) -> (usize, Vec<String>) {
    let v = |i: usize| format!("x{i}");
    let sum = |s: Vec<String>| s.join(" + ");
    match family {
        "katsura" => {
            let mut out = Vec::new();
            for m in 0..n as i64 {
                let s: Vec<String> = (-(n as i64)..=n as i64)
                    .filter(|l| (m - l).unsigned_abs() as usize <= n)
                    .map(|l| {
                        format!(
                            "{}*{}",
                            v(l.unsigned_abs() as usize),
                            v((m - l).unsigned_abs() as usize)
                        )
                    })
                    .collect();
                out.push(format!("{} - {}", sum(s), v(m as usize)));
            }
            let mut s = vec![v(0)];
            s.extend((1..=n).map(|i| format!("2*{}", v(i))));
            out.push(format!("{} - 1", sum(s)));
            (n + 1, out)
        }
        "cyclic" => {
            let mut out: Vec<String> = (1..n)
                .map(|k| {
                    sum((0..n)
                        .map(|i| (0..k).map(|j| v((i + j) % n)).collect::<Vec<_>>().join("*"))
                        .collect())
                })
                .collect();
            out.push(format!(
                "{} - 1",
                (0..n).map(v).collect::<Vec<_>>().join("*")
            ));
            (n, out)
        }
        "eco" => {
            let mut out = Vec::new();
            for k in 1..n {
                let mut s = vec![v(k - 1)];
                s.extend((1..n - k).map(|i| format!("{}*{}", v(i - 1), v(i + k - 1))));
                out.push(format!("({})*{} - {k}", sum(s), v(n - 1)));
            }
            out.push(format!("{} + 1", sum((0..n - 1).map(v).collect())));
            (n, out)
        }
        "noon" => {
            let out = (0..n)
                .map(|i| {
                    let s = (0..n)
                        .filter(|&j| j != i)
                        .map(|j| format!("{}^2", v(j)))
                        .collect();
                    format!("10*{}*({}) - 11*{} + 10", v(i), sum(s), v(i))
                })
                .collect();
            (n, out)
        }
        _ => panic!("no such family"),
    }
}

fn order_of(spec: &str) -> Order {
    let list = |s: &str| -> Vec<u64> { s.split(',').map(|x| x.parse().unwrap()).collect() };
    match spec.split_once(':') {
        None => match spec {
            "dp" => Order::GradedRevLex,
            "lp" => Order::Lex,
            "Dp" => Order::GradedLex,
            _ => panic!("no such order"),
        },
        Some(("wp", w)) => Order::Weighted(list(w)),
        Some(("blocks", b)) => Order::Blocks(list(b).iter().map(|&x| x as usize).collect()),
        _ => panic!("no such order"),
    }
}

/// A case of the reference file.
struct Case {
    family: String,
    n: usize,
    order: String,
    characteristic: u64,
    count: usize,
    /// The exponents of the leading monomials, sorted as vectors.
    leads: Vec<Vec<u64>>,
    /// A prime, and the two sums over the basis modulo it; `None` if it divides a denominator.
    hashes: Vec<(u64, Option<(u64, u64)>)>,
    /// The basis in full, for the small ones.
    full: Vec<String>,
}

fn cases() -> Vec<Case> {
    let mut out: Vec<Case> = Vec::new();
    // Under Miri the reading alone takes most of a minute, and no case is small enough to run.
    if cfg!(miri) {
        return out;
    }
    for line in REFERENCE.lines() {
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "case" => {
                let f: Vec<&str> = rest.split(' ').collect();
                out.push(Case {
                    family: f[0].to_string(),
                    n: f[1].parse().unwrap(),
                    order: f[2].to_string(),
                    characteristic: f[3].parse().unwrap(),
                    count: 0,
                    leads: Vec::new(),
                    hashes: Vec::new(),
                    full: Vec::new(),
                });
            }
            "count" => out.last_mut().unwrap().count = rest.parse().unwrap(),
            "leads" => {
                out.last_mut().unwrap().leads = rest
                    .split(';')
                    .map(|m| m.split(',').map(|e| e.parse().unwrap()).collect())
                    .collect();
            }
            "hash" => {
                let f: Vec<&str> = rest.split(' ').collect();
                let sums = (f[1] != "none").then(|| (f[1].parse().unwrap(), f[2].parse().unwrap()));
                out.last_mut()
                    .unwrap()
                    .hashes
                    .push((f[0].parse().unwrap(), sums));
            }
            "full" => out.last_mut().unwrap().full.push(rest.to_string()),
            _ => {}
        }
    }
    out
}

fn mul_mod(a: u64, b: u64, q: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(q)) as u64
}

fn pow_mod(mut b: u64, mut e: u64, q: u64) -> u64 {
    let mut r = 1;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b, q);
        }
        b = mul_mod(b, b, q);
        e >>= 1;
    }
    r
}

/// The two sums of the reference file over a basis, modulo the prime `q`: `Σ g(a)` and
/// `Σ g(a)·g(b)` at its two points; `residue` gives a coefficient modulo `q`.
fn sums<T: Coefficient>(
    basis: &[MPolynomial<T>],
    q: u64,
    residue: impl Fn(&T) -> u64,
) -> (u64, u64) {
    let n = basis.first().map_or(0, |g| g.ring().variables()) as u64;
    let big = |x: u64, y: u64, z: u64| {
        ((u128::from(x) * u128::from(y) + u128::from(z)) % u128::from(q)) as u64
    };
    let a: Vec<u64> = (0..n).map(|i| big(1_000_003, i + 1, 7)).collect();
    let b: Vec<u64> = (0..n)
        .map(|i| big(999_983, (i + 1) * (i + 1), 11))
        .collect();
    let at = |g: &MPolynomial<T>, point: &[u64]| -> u64 {
        g.terms().fold(0u64, |total, (c, e)| {
            let t = point
                .iter()
                .zip(&e)
                .fold(residue(c), |t, (&x, &k)| mul_mod(t, pow_mod(x, k, q), q));
            ((u128::from(total) + u128::from(t)) % u128::from(q)) as u64
        })
    };
    basis.iter().fold((0, 0), |(h1, h2), g| {
        let (x, y) = (at(g, &a), at(g, &b));
        (
            ((u128::from(h1) + u128::from(x)) % u128::from(q)) as u64,
            ((u128::from(h2) + u128::from(mul_mod(x, y, q))) % u128::from(q)) as u64,
        )
    })
}

fn rational_residue(c: &Rational, q: u64) -> u64 {
    let m = Number::from(q);
    let word = |x: &Number| u64::try_from(&x.rem_euclid(&m)).unwrap();
    mul_mod(word(c.numer()), pow_mod(word(c.denom()), q - 2, q), q)
}

fn sorted_leads<T: Coefficient>(basis: &[MPolynomial<T>]) -> Vec<Vec<u64>> {
    let mut leads: Vec<Vec<u64>> = basis
        .iter()
        .map(|g| g.leading_exponents().unwrap())
        .collect();
    leads.sort();
    leads
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("x{i}")).collect()
}

fn ring_of<T: Coefficient>(
    case: &Case,
    make: impl Fn(&[&str], Order) -> Ring<T>,
) -> (Ring<T>, Vec<MPolynomial<T>>) {
    let (vars, text) = system(&case.family, case.n);
    let names = names(vars);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let ring = make(&names, order_of(&case.order));
    let generators = text.iter().map(|t| ring.parse(t).unwrap()).collect();
    (ring, generators)
}

/// The basis of a case over a prime field against the reference: the count, the leading
/// monomials, the two sums and, where the file has it, the basis in full.
fn check_word(case: &Case, properties: bool) {
    let what = format!(
        "{}-{} {} mod {}",
        case.family, case.n, case.order, case.characteristic
    );
    let p = case.characteristic;
    let (ring, generators) = ring_of(case, |names, order| {
        Ring::<u64>::modulo(names, order, p).unwrap()
    });
    let basis = f4::word(&ring, &generators);
    assert_eq!(basis.len(), case.count, "{what}");
    assert_eq!(sorted_leads(&basis), case.leads, "{what}");
    assert_eq!(Some(sums(&basis, p, |c| *c)), case.hashes[0].1, "{what}");
    assert_reduced(&ring, &basis, &what);
    if !case.full.is_empty() {
        let mut theirs: Vec<String> = case
            .full
            .iter()
            .map(|t| ring.parse(t).unwrap().to_string())
            .collect();
        let mut ours: Vec<String> = basis.iter().map(ToString::to_string).collect();
        theirs.sort();
        ours.sort();
        assert_eq!(ours, theirs, "{what}");
    }
    if properties {
        assert_groebner(&ring, &generators, &basis, &what);
    }
}

/// The basis of a case over the rationals, modulo the primes of its sums that are of 62 and
/// 64 bits, against the reduction of the reference basis: Singular has no such primes.
fn check_large_primes(case: &Case) {
    for &(q, expected) in &case.hashes[1..] {
        let what = format!("{}-{} {} mod {q}", case.family, case.n, case.order);
        let (ring, generators) = ring_of(case, |names, order| {
            Ring::<u64>::modulo(names, order, q).unwrap()
        });
        let basis = f4::word(&ring, &generators);
        assert_eq!(sorted_leads(&basis), case.leads, "{what}");
        assert_eq!(Some(sums(&basis, q, |c| *c)), expected, "{what}");
        assert_reduced(&ring, &basis, &what);
    }
}

/// The basis of a case over the rationals against the reference.
fn check_rational(case: &Case, properties: bool) {
    let what = format!("{}-{} {} over Q", case.family, case.n, case.order);
    let (ring, generators) = ring_of(case, Ring::<Rational>::new);
    let basis = f4::rational(&ring, &generators);
    assert_eq!(basis.len(), case.count, "{what}");
    assert_eq!(sorted_leads(&basis), case.leads, "{what}");
    for &(q, expected) in &case.hashes {
        if expected.is_some() {
            assert_eq!(
                Some(sums(&basis, q, |c| rational_residue(c, q))),
                expected,
                "{what}"
            );
        }
    }
    assert_reduced(&ring, &basis, &what);
    if !case.full.is_empty() {
        let mut theirs: Vec<String> = case
            .full
            .iter()
            .map(|t| ring.parse(t).unwrap().to_string())
            .collect();
        let mut ours: Vec<String> = basis.iter().map(ToString::to_string).collect();
        theirs.sort();
        ours.sort();
        assert_eq!(ours, theirs, "{what}");
    }
    if properties {
        assert_groebner(&ring, &generators, &basis, &what);
    }
}

/// Whether a case is small enough for the tests that are not ignored.
fn quick(case: &Case) -> bool {
    let limit = match (case.family.as_str(), case.characteristic) {
        ("katsura", 0) => 5,
        ("katsura", _) => 6,
        ("cyclic", 0) => 5,
        ("cyclic", _) => 6,
        ("eco", 0) => 6,
        ("eco", _) => 7,
        ("noon", 0) => 4,
        ("noon", _) => 5,
        _ => 0,
    };
    case.n <= limit
}

// ---------------------------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------------------------

#[test]
fn the_reference_file_is_whole() {
    let all = cases();
    if cfg!(miri) {
        return;
    }
    assert_eq!(all.len(), 79);
    assert!(all.iter().all(|c| c.count == c.leads.len() && c.count > 0));
    assert!(
        all.iter()
            .all(|c| c.hashes.len() == if c.characteristic == 0 { 3 } else { 1 })
    );
    assert!(all.iter().any(|c| !c.full.is_empty()) && all.iter().any(|c| c.full.is_empty()));
}

#[test]
fn bases_over_prime_fields_are_those_of_singular_and_msolve() {
    for case in cases().iter().filter(|c| c.characteristic != 0 && quick(c)) {
        check_word(case, case.count <= 14);
    }
}

#[test]
fn bases_modulo_large_primes_are_the_reductions_of_the_rational_ones() {
    for case in cases().iter().filter(|c| c.characteristic == 0 && quick(c)) {
        check_large_primes(case);
    }
}

#[test]
fn bases_over_the_rationals_are_those_of_singular_and_msolve() {
    for case in cases().iter().filter(|c| c.characteristic == 0 && quick(c)) {
        check_rational(case, case.count <= 8);
    }
}

/// Every case of the reference file, with the defining properties checked for all but the
/// largest bases (the plain division of the check is slow). For a release build.
#[test]
#[ignore = "the larger families: seconds in a release build, minutes in a debug one"]
fn every_reference_case_in_a_release_build() {
    for case in &cases() {
        if case.characteristic == 0 {
            check_large_primes(case);
            check_rational(case, case.count <= 30);
        } else {
            check_word(case, case.count <= 50);
        }
    }
}

#[test]
fn f4_agrees_with_buchberger_on_random_systems_over_prime_fields() {
    let mut g = Gen(0x58_f401);
    let primes = [
        2,
        3,
        5,
        65_521,
        4_294_967_291,
        4_294_967_311,
        P62,
        9_223_372_036_854_775_783,
        9_223_372_036_854_775_837,
        P64,
    ];
    let rounds = if cfg!(miri) { 1 } else { 6 };
    let (mut compared, mut all) = (0, 0);
    for n in 1..=3usize {
        // Under Miri: two variables, three primes, and the properties without the oracle.
        if cfg!(miri) && n != 2 {
            continue;
        }
        let names = ["x", "y", "z"];
        for order in orders(n) {
            for &p in &primes {
                if cfg!(miri) && ![2, 4_294_967_311, P64].contains(&p) {
                    continue;
                }
                let ring = Ring::<u64>::modulo(&names[..n], order.clone(), p).unwrap();
                for round in 0..rounds {
                    let count = 1 + g.below(3) as usize;
                    let top = if order == Order::Lex || round % 2 == 0 {
                        2
                    } else {
                        3
                    };
                    let generators: Vec<_> = (0..count)
                        .map(|_| random(&mut g, &ring, 3, top, &|g: &mut Gen| g.next() % p))
                        .collect();
                    let what = format!("{order:?} mod {p}: {generators:?}");
                    let basis = f4::word(&ring, &generators);
                    assert_groebner(&ring, &generators, &basis, &what);
                    if cfg!(miri) {
                        continue;
                    }
                    if let Some(theirs) = buchberger_within(&ring, &generators, 24) {
                        assert_eq!(basis, theirs, "{what}");
                        compared += 1;
                    }
                    all += 1;
                }
            }
        }
    }
    // The oracle gives up on the few systems whose bases grow long under its plain steps.
    assert!(compared * 10 >= all * 9, "{compared} of {all}");
    assert!(cfg!(miri) || all == 960);
}

#[test]
fn the_sums_of_a_matrix_are_right_for_every_prime_of_a_word() {
    // Dense systems, whose rows are reduced by many pivot rows: the lazy sums of the reduction
    // pass their bounds here if they pass them anywhere. The primes are on both sides of
    // `2^32` and `2^63`, where the sums change their width and their carries.
    let primes = [
        2,
        3,
        4_294_967_291,
        4_294_967_311,
        9_223_372_036_854_775_783,
        9_223_372_036_854_775_837,
        P64,
    ];
    let mut g = Gen(0x58_f402);
    for &p in &primes {
        if cfg!(miri) && p != P64 {
            continue;
        }
        let ring = Ring::<u64>::modulo(&["x", "y", "z"], Order::GradedRevLex, p).unwrap();
        // Coefficients near the prime make the largest products.
        let near = |g: &mut Gen| p - 1 - g.below(3.min(p - 1));
        let generators: Vec<_> = (0..if cfg!(miri) { 2 } else { 3 })
            .map(|_| {
                let mut terms: Vec<(u64, Vec<u64>)> = Vec::new();
                for a in 0..=2u64 {
                    for b in 0..=2 - a {
                        for c in 0..=2 - a - b {
                            terms.push((near(&mut g), vec![a, b, c]));
                        }
                    }
                }
                ring.from_terms(&terms)
            })
            .collect();
        let what = format!("dense quadrics mod {p}");
        let basis = f4::word(&ring, &generators);
        assert_groebner(&ring, &generators, &basis, &what);
        if !cfg!(miri) {
            assert_eq!(basis, buchberger(&ring, &generators), "{what}");
        }
    }
}

#[test]
fn the_edges_of_the_input() {
    for p in [2, 3, 65_521, P64] {
        let ring = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, p).unwrap();
        let parse = |t: &str| ring.parse(t).unwrap();
        assert!(f4::word(&ring, &[]).is_empty());
        assert!(f4::word(&ring, &[ring.zero(), ring.zero()]).is_empty());
        assert_eq!(f4::word(&ring, &[parse("x"), ring.one()]), [ring.one()]);
        assert_eq!(
            f4::word(&ring, &[parse("x*y + 1"), parse("x")]),
            [ring.one()]
        );
        // One generator, and the same one several times.
        let f = parse("x^2*y + x + 1");
        let alone = core::slice::from_ref(&f);
        assert_eq!(f4::word(&ring, alone), alone);
        assert_eq!(
            f4::word(&ring, &[f.clone(), ring.zero(), f.clone(), f.clone()]),
            alone
        );
        // A generator and a multiple of it.
        assert_eq!(f4::word(&ring, &[&f * &parse("x + y"), f.clone()]), [f]);
        // One variable: the greatest common divisor.
        let line = Ring::<u64>::modulo(&["x"], Order::Lex, p).unwrap();
        let parse = |t: &str| line.parse(t).unwrap();
        let d = parse("x^2 + x + 1");
        let basis = f4::word(&line, &[&d * &parse("x^3 + x + 1"), &d * &parse("x^2 + 1")]);
        assert_eq!(basis, [d]);
    }
    let ring = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let parse = |t: &str| ring.parse(t).unwrap();
    assert!(f4::rational(&ring, &[]).is_empty());
    assert!(f4::rational(&ring, &[ring.zero()]).is_empty());
    assert_eq!(f4::rational(&ring, &[parse("7/3")]), [ring.one()]);
    assert_eq!(
        f4::rational(&ring, &[parse("x^2 - 2"), parse("x^2 - 3")]),
        [ring.one()]
    );
    assert_eq!(
        f4::rational(&ring, &[parse("x*y - 1"), parse("x"), parse("y")]),
        [ring.one()]
    );
    let f = parse("3/5*x^2*y - 7/2*x + 1/9");
    assert_eq!(f4::rational(&ring, &[f.clone(), f.clone()]), [monic(&f)]);
    // 2x + 3y = 7/2 and x - y = 1/3: x = 9/10 and y = 17/30.
    let basis = f4::rational(&ring, &[parse("2*x + 3*y - 7/2"), parse("x - y - 1/3")]);
    assert_eq!(
        basis.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["y - 17/30", "x - 9/10"]
    );
    // No variable at all, and an exponent that no field of a byte holds.
    let none = Ring::<Rational>::new(&[], Order::Lex);
    assert_eq!(
        f4::rational(&none, &[none.integer(&Number::from(5))]),
        [none.one()]
    );
    assert!(f4::rational(&none, &[none.zero()]).is_empty());
    let none = Ring::<u64>::modulo(&[], Order::GradedRevLex, 7).unwrap();
    assert_eq!(
        f4::word(&none, &[none.integer(&Number::from(5))]),
        [none.one()]
    );
    for order in [Order::Lex, Order::GradedRevLex] {
        let ring = Ring::<u64>::modulo(&["x", "y"], order.clone(), 65_521).unwrap();
        let f = &ring.term(1, &[1 << 40, 1]) - &ring.one();
        assert_eq!(
            f4::word(&ring, core::slice::from_ref(&f)),
            core::slice::from_ref(&f)
        );
        let g = &ring.term(1, &[1 << 40, 0]) - &ring.var(1);
        let basis = f4::word(&ring, &[f, g]);
        assert_eq!(basis.len(), 2, "{order:?}");
        assert_eq!(basis[0].to_string(), "y^2 + 65520", "{order:?}");
        let ring = Ring::<Rational>::new(&["x", "y"], order);
        let f = &ring.term(Rational::from(3), &[1 << 40, 1]) - &ring.one();
        assert_eq!(f4::rational(&ring, core::slice::from_ref(&f)), [monic(&f)]);
    }
    let line = Ring::<Rational>::new(&["x"], Order::GradedRevLex);
    let parse = |t: &str| line.parse(t).unwrap();
    let d = parse("x^2 - 2/3");
    assert_eq!(
        f4::rational(
            &line,
            &[&d * &parse("5*x^3 - 1"), &d * &parse("x^2 + x/7 + 1")]
        ),
        [d]
    );
}

#[test]
#[should_panic(expected = "different rings")]
fn a_generator_of_another_ring_is_refused() {
    let a = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
    let b = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 11).unwrap();
    let _ = f4::word(&a, &[b.var(0)]);
}

#[test]
fn the_rationals_agree_with_buchberger_on_random_systems() {
    let mut g = Gen(0x58_f403);
    let fraction = |g: &mut Gen| {
        Rational::new(
            Number::from(g.below(19) as i64 - 9),
            Number::from(g.below(5) + 1),
        )
    };
    let rounds = if cfg!(miri) { 1 } else { 5 };
    for n in 1..=3usize {
        if cfg!(miri) && n != 2 {
            continue;
        }
        let names = ["x", "y", "z"];
        for order in orders(n) {
            let ring = Ring::<Rational>::new(&names[..n], order.clone());
            for _ in 0..rounds {
                let count = 1 + g.below(3) as usize;
                let generators: Vec<_> = (0..count)
                    .map(|_| random(&mut g, &ring, 3, 2, &fraction))
                    .collect();
                let what = format!("{order:?}: {generators:?}");
                let basis = f4::rational(&ring, &generators);
                assert_groebner(&ring, &generators, &basis, &what);
                if !cfg!(miri) {
                    assert_eq!(basis, buchberger(&ring, &generators), "{what}");
                }
            }
        }
    }
}

#[test]
fn homogeneous_and_positive_dimensional_ideals_over_the_rationals() {
    let ring = Ring::<Rational>::new(&["x", "y", "z", "t"], Order::GradedRevLex);
    let parse = |t: &str| ring.parse(t).unwrap();
    let systems = [
        // The twisted cubic, a curve.
        (vec!["x*z - y^2", "y*t - z^2", "x*t - y*z"], true),
        (
            vec!["x^2*y - 3/2*z^3", "x*y*z - t^3/7", "y^2 - 5*z*t"],
            true,
        ),
        // A surface and a curve that are not cones.
        (vec!["x*y - z", "y*z - t + 1"], false),
        (vec!["x^2 + y^2 - 1", "x*z - t/3"], false),
    ];
    // Under Miri: one homogeneous system and one that is not, under one order.
    let step = if cfg!(miri) { 2 } else { 1 };
    for (system, homogeneous) in systems.into_iter().step_by(step) {
        let generators: Vec<_> = system.iter().map(|t| parse(t)).collect();
        for order in orders(4) {
            let other = ring.with_order(order.clone());
            let generators: Vec<_> = generators.iter().map(|g| g.in_ring(&other)).collect();
            let what = format!("{order:?}: {system:?}");
            let (basis, stats) = f4::rational_with_primes(&other, &generators, &[]);
            assert_eq!(stats.homogenised, !homogeneous, "{what}");
            assert_eq!((stats.verifications, stats.failed), (1, 0), "{what}");
            assert_groebner(&other, &generators, &basis, &what);
            if cfg!(miri) {
                break;
            }
            assert_eq!(basis, buchberger(&other, &generators), "{what}");
        }
    }
}

#[test]
fn large_fractions_take_several_primes() {
    // A linear system with fractions of integers of up to 39 digits: the basis is its solution,
    // fractions of more than 400 digits, which take dozens of primes of 62 bits.
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
    let mut g = Gen(0x58_f404);
    // Under Miri the integers are of 5 digits.
    let big = |g: &mut Gen| {
        if cfg!(miri) {
            Number::from(g.next() >> 48 | 1)
        } else {
            Number::from(g.next()) * Number::from(g.next() | 1)
        }
    };
    let generators: Vec<_> = (0..3)
        .map(|_| {
            let mut terms: Vec<(Rational, Vec<u64>)> = (0..3)
                .map(|v| {
                    let e = (0..3).map(|i| u64::from(i == v)).collect();
                    (Rational::new(big(&mut g), big(&mut g)), e)
                })
                .collect();
            terms.push((Rational::new(big(&mut g), big(&mut g)), vec![0, 0, 0]));
            ring.from_terms(&terms)
        })
        .collect();
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[]);
    assert!(stats.primes >= if cfg!(miri) { 4 } else { 40 }, "{stats:?}");
    assert_eq!((stats.unlucky, stats.failed), (0, 0));
    assert_eq!(basis.len(), 3);
    assert!(
        basis
            .iter()
            .all(|b| b.len() == 2 && b.total_degree() == Some(1))
    );
    let digits = basis[0].term(1).0.numer().to_string().len();
    assert!(digits > if cfg!(miri) { 20 } else { 400 }, "{digits}");
    assert_groebner(&ring, &generators, &basis, "a linear system");
    if cfg!(miri) {
        return;
    }
    // And powers of it: a basis of degree 2 with the same fractions.
    let squares: Vec<_> = vec![
        &generators[0] * &generators[0],
        &generators[0] * &generators[1],
        generators[2].clone(),
    ];
    let basis = f4::rational(&ring, &squares);
    assert_groebner(&ring, &squares, &basis, "its products");
    assert_eq!(basis, buchberger(&ring, &squares));
}

#[test]
fn unlucky_primes_are_put_aside() {
    let ring = Ring::<Rational>::new(&["x", "y"], Order::Lex);
    let parse = |t: &str| ring.parse(t).unwrap();
    // Modulo 3 and 5 the ideal of `x^2` and `x + 15*y` is that of `x`, with fewer leading
    // monomials than the `y^2` and `x` it has over the rationals.
    let generators = [parse("x^2"), parse("x + 15*y")];
    let expected = [parse("y^2"), parse("x + 15*y")];
    // The unlucky primes first: `x` is lifted from 3, stands for 5, and fails the exact check;
    // 7 then shows the two to be unlucky, and the work starts again from it. The 15 is lifted
    // wrongly from 7 (as 1) and from 7 and 11 (as -2/5), which the next primes refuse, so two
    // primes of 62 bits follow the four.
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[3, 5, 7, 11]);
    assert_eq!(basis, expected);
    assert_eq!(
        (
            stats.primes,
            stats.unlucky,
            stats.restarts,
            stats.verifications,
            stats.failed
        ),
        (6, 2, 1, 2, 1),
        "{stats:?}"
    );
    assert!(!stats.homogenised);
    // A lucky prime first: the unlucky ones are dropped as they come.
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[7, 3, 5, 11]);
    assert_eq!(basis, expected);
    assert_eq!(
        (stats.primes, stats.unlucky, stats.restarts, stats.failed),
        (6, 2, 0, 0),
        "{stats:?}"
    );
    // A prime that divides a leading coefficient is not used at all.
    let generators = [parse("6*x^2 - y"), parse("x*y - 5")];
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[2, 3, 7]);
    assert_eq!(stats.skipped, 2, "{stats:?}");
    assert_groebner(&ring, &generators, &basis, "leading coefficients");
    assert_eq!(basis, buchberger(&ring, &generators));
    // Equal Hilbert functions and different leading monomials: modulo 5, `x*y + 5*y^2 + ...`
    // loses nothing in the count but leads with another monomial after the reduction.
    let ring = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    let parse = |t: &str| ring.parse(t).unwrap();
    let generators = [parse("x^2 + 5*y^2 - z^2"), parse("x^2 + 5*x*y + z^2")];
    for primes in [vec![5u64, 7, 11], vec![7, 5, 11], vec![5, 5, 7]] {
        let (basis, stats) = f4::rational_with_primes(&ring, &generators, &primes);
        assert_eq!(stats.unlucky, 1, "{primes:?} {stats:?}");
        assert_eq!(basis, buchberger(&ring, &generators), "{primes:?}");
    }
}

#[test]
fn a_basis_that_only_looks_right_is_not_returned() {
    // Modulo every prime that divides `n`, the ideal of `n*x - 1 + y^2` and `y^2` is the whole
    // ring, and `{1}` is a Gröbner basis by which both generators reduce to zero: it passes the
    // checks of a candidate, and is wrong. The generators are not homogeneous, so the basis is
    // found and proved for them made homogeneous, where such a candidate does not pass.
    let ring = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
    let parse = |t: &str| ring.parse(t).unwrap();
    let generators = [parse("35*x - 1 + y^2"), parse("y^2")];
    let expected = [parse("x - 1/35"), parse("y^2")];
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[5, 7]);
    assert_eq!(basis, expected, "{stats:?}");
    assert!(stats.homogenised);
    // The same with the primes that are taken when none is forced: the three largest below
    // `2^62`, found here.
    let mut top: Vec<Number> = Vec::new();
    let mut q = Number::from(1u64 << 62) - Number::from(1u8);
    while top.len() < 3 {
        if q.is_probable_prime() {
            top.push(q.clone());
        }
        q -= Number::from(2u8);
    }
    assert_eq!(top[0], Number::from(P62));
    let n = &(&top[0] * &top[1]) * &top[2];
    let generators = [
        &(&ring.integer(&n) * &parse("x")) + &parse("y^2 - 1"),
        parse("y^2"),
    ];
    let (basis, stats) = f4::rational_with_primes(&ring, &generators, &[]);
    assert_eq!(basis.len(), 2, "{stats:?}");
    assert_eq!(basis[1], parse("y^2"));
    assert_eq!(
        basis[0],
        &parse("x") - &ring.constant(Rational::new(Number::from(1u8), n))
    );
    assert!(stats.unlucky >= 3, "{stats:?}");
}

#[test]
fn what_a_computation_did_is_counted() {
    let ring = Ring::<u64>::modulo(&["x0", "x1", "x2", "x3"], Order::GradedRevLex, 65_521).unwrap();
    let generators: Vec<_> = system("cyclic", 4)
        .1
        .iter()
        .map(|t| ring.parse(t).unwrap())
        .collect();
    let (basis, stats) = f4::word_with_stats(&ring, &generators);
    assert_eq!(basis, f4::word(&ring, &generators));
    assert_eq!(basis.len(), 7);
    assert!(stats.matrices > 0 && stats.pairs >= stats.matrices);
    assert!(stats.elements >= basis.len());
    assert!(stats.largest.0 > 0 && stats.largest.1 > 0);
    assert!(stats.zero_rows > 0);
}
