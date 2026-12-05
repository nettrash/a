//! The arithmetic of `MPolynomial<T>`: products by the heap and by packing against the
//! definition, division by the heap against the plain division, the operations and the maps
//! between coefficient types against identities, and all of them against FLINT.

use a::math::mpoly::{Coefficient, MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::poly::{ModPolynomial, Polynomial};
use a::math::rational::Rational;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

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

const NAMES: [&str; 4] = ["x", "y", "z", "t"];

/// Miri runs a product of two coefficients in milliseconds: under it every test keeps to one
/// number of variables, one order, one ring of each coefficient type and a few terms.
const MIRI: bool = cfg!(miri);

/// The numbers of variables a test goes through, up to `full`; two under Miri.
fn variables(full: usize) -> core::ops::RangeInclusive<usize> {
    if MIRI { 2..=2 } else { 1..=full }
}

/// `full` rounds, one under Miri.
fn rounds(full: usize) -> usize {
    if MIRI { 1 } else { full }
}

/// At most `full` terms, fewer under Miri.
fn terms(full: u64) -> u64 {
    if MIRI { full.min(3) } else { full }
}

fn orders(n: usize) -> Vec<Order> {
    if MIRI {
        // One order a call, the two shapes of keys in turn.
        static TURN: AtomicUsize = AtomicUsize::new(0);
        return match TURN.fetch_add(1, Relaxed) % 2 {
            0 => vec![Order::GradedRevLex],
            _ => vec![Order::Lex],
        };
    }
    let mut all = vec![
        Order::Lex,
        Order::GradedLex,
        Order::GradedRevLex,
        Order::Weighted((1..=n as u64).rev().collect()),
    ];
    if n > 1 {
        all.push(Order::elimination(1, n));
        all.push(Order::Blocks(vec![n - 1, 1]));
    }
    all
}

/// The coefficients' arithmetic by the types' own operations, for the definitions the tests
/// compare with.
trait Kind: Coefficient {
    /// The rings of these variables and this order that the tests go through.
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>>;
    /// A random coefficient, small or of the size of the modulus.
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self;
    /// A random value for a variable: small where powers of it grow.
    fn point(g: &mut Gen, ring: &Ring<Self>) -> Self {
        Self::random(g, ring)
    }
    fn none(ring: &Ring<Self>) -> Self {
        ring.coefficient(&Number::from(0))
    }
    fn nothing(&self) -> bool;
    fn plus(ring: &Ring<Self>, a: &Self, b: &Self) -> Self;
    fn times(ring: &Ring<Self>, a: &Self, b: &Self) -> Self;
    /// `a / b` where the coefficients have it.
    fn over(ring: &Ring<Self>, a: &Self, b: &Self) -> Option<Self>;
}

impl Kind for Number {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        vec![Ring::new(names, order.clone())]
    }
    fn random(g: &mut Gen, _: &Ring<Self>) -> Self {
        match g.below(8) {
            0 => Number::from(g.next()) * Number::from(g.next()) - Number::from(g.next()),
            1 => Number::from(1),
            _ => Number::from(g.below(41) as i64 - 20),
        }
    }
    fn point(g: &mut Gen, _: &Ring<Self>) -> Self {
        Number::from(g.below(7) as i64 - 3)
    }
    fn nothing(&self) -> bool {
        self.is_zero()
    }
    fn plus(_: &Ring<Self>, a: &Self, b: &Self) -> Self {
        a + b
    }
    fn times(_: &Ring<Self>, a: &Self, b: &Self) -> Self {
        a * b
    }
    fn over(_: &Ring<Self>, a: &Self, b: &Self) -> Option<Self> {
        let (q, r) = a.div_rem(b);
        r.is_zero().then_some(q)
    }
}

impl Kind for Rational {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        vec![Ring::new(names, order.clone())]
    }
    fn random(g: &mut Gen, _: &Ring<Self>) -> Self {
        Rational::new(
            Number::from(g.below(41) as i64 - 20),
            Number::from(g.below(9) + 1),
        )
    }
    fn point(g: &mut Gen, _: &Ring<Self>) -> Self {
        Rational::new(
            Number::from(g.below(7) as i64 - 3),
            Number::from(g.below(3) + 1),
        )
    }
    fn nothing(&self) -> bool {
        self.is_zero()
    }
    fn plus(_: &Ring<Self>, a: &Self, b: &Self) -> Self {
        a + b
    }
    fn times(_: &Ring<Self>, a: &Self, b: &Self) -> Self {
        a * b
    }
    fn over(_: &Ring<Self>, a: &Self, b: &Self) -> Option<Self> {
        Some(a / b)
    }
}

fn prime_of<T: Coefficient>(ring: &Ring<T>) -> u128 {
    u128::from(u64::try_from(&ring.characteristic()).unwrap())
}

impl Kind for u64 {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        let primes: &[u64] = if MIRI {
            &[18_446_744_073_709_551_557]
        } else {
            &[
                2,
                3,
                65_521,
                (1 << 61) - 1,
                (1 << 62) - 57,
                (1 << 63) - 25,
                18_446_744_073_709_551_557,
            ]
        };
        primes
            .iter()
            .map(|&p| Ring::modulo(names, order.clone(), p).unwrap())
            .collect()
    }
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self {
        let p = prime_of(ring) as u64;
        match g.below(4) {
            0 => p - 1,
            _ => g.next() % p,
        }
    }
    fn nothing(&self) -> bool {
        *self == 0
    }
    fn plus(ring: &Ring<Self>, a: &Self, b: &Self) -> Self {
        ((u128::from(*a) + u128::from(*b)) % prime_of(ring)) as u64
    }
    fn times(ring: &Ring<Self>, a: &Self, b: &Self) -> Self {
        (u128::from(*a) * u128::from(*b) % prime_of(ring)) as u64
    }
    fn over(ring: &Ring<Self>, a: &Self, b: &Self) -> Option<Self> {
        // The inverse is the power p - 2.
        let p = prime_of(ring);
        let (mut r, mut base, mut e) = (1 % p, u128::from(*b), p - 2);
        while e > 0 {
            if e & 1 == 1 {
                r = r * base % p;
            }
            base = base * base % p;
            e >>= 1;
        }
        Some((u128::from(*a) * r % p) as u64)
    }
}

impl Kind for Residue {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        let primes: &[&str] = if MIRI {
            &["170141183460469231731687303715884105727"]
        } else {
            &["13", "170141183460469231731687303715884105727"]
        };
        primes
            .iter()
            .map(|p| Ring::modulo_number(names, order.clone(), &p.parse().unwrap()).unwrap())
            .collect()
    }
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self {
        let n = Number::from(g.next()) * Number::from(g.next()) * Number::from(g.next());
        ring.coefficient(&n)
    }
    fn nothing(&self) -> bool {
        self.value().is_zero()
    }
    fn plus(ring: &Ring<Self>, a: &Self, b: &Self) -> Self {
        ring.coefficient(&(a.value() + b.value()))
    }
    fn times(ring: &Ring<Self>, a: &Self, b: &Self) -> Self {
        ring.coefficient(&(a.value() * b.value()))
    }
    fn over(ring: &Ring<Self>, a: &Self, b: &Self) -> Option<Self> {
        let inverse = b.value().mod_inverse(&ring.characteristic())?;
        Some(ring.coefficient(&(a.value() * &inverse)))
    }
}

/// A random polynomial of at most `terms` terms and exponents up to `top`.
fn random<T: Kind>(g: &mut Gen, ring: &Ring<T>, terms: u64, top: u64) -> MPolynomial<T> {
    let n = ring.variables();
    let count = g.below(terms + 1);
    let list: Vec<(T, Vec<u64>)> = (0..count)
        .map(|_| {
            (
                T::random(g, ring),
                (0..n).map(|_| g.below(top + 1)).collect(),
            )
        })
        .collect();
    ring.from_terms(&list)
}

/// A random polynomial with about `fill` eighths of the monomials of exponents up to `top`.
fn dense<T: Kind>(g: &mut Gen, ring: &Ring<T>, top: u64, fill: u64) -> MPolynomial<T> {
    let n = ring.variables();
    let mut list = Vec::new();
    let mut e = vec![0u64; n];
    loop {
        if g.below(8) < fill {
            list.push((T::random(g, ring), e.clone()));
        }
        let Some(i) = (0..n).find(|&i| e[i] < top) else {
            break;
        };
        e[..i].fill(0);
        e[i] += 1;
    }
    ring.from_terms(&list)
}

/// The polynomial of a map of the monomials to their coefficients.
fn of_map<T: Kind>(ring: &Ring<T>, map: BTreeMap<Vec<u64>, T>) -> MPolynomial<T> {
    let list: Vec<(T, Vec<u64>)> = map
        .into_iter()
        .filter(|(_, c)| !c.nothing())
        .map(|(e, c)| (c, e))
        .collect();
    ring.from_terms(&list)
}

/// The product by its definition: every term by every term, into a map.
fn product_by_definition<T: Kind>(a: &MPolynomial<T>, b: &MPolynomial<T>) -> MPolynomial<T> {
    let ring = a.ring();
    let mut map: BTreeMap<Vec<u64>, T> = BTreeMap::new();
    for (c, e) in a.terms() {
        for (d, f) in b.terms() {
            let sum: Vec<u64> = e.iter().zip(&f).map(|(x, y)| x + y).collect();
            let p = T::times(ring, c, d);
            let slot = map.entry(sum).or_insert_with(|| T::none(ring));
            *slot = T::plus(ring, slot, &p);
        }
    }
    of_map(ring, map)
}

fn products<T: Kind>(g: &mut Gen) {
    for n in variables(4) {
        for order in orders(n) {
            for ring in T::rings(&NAMES[..n], &order) {
                // Exponents whose sums need fields of 8, 16, 32 and 64 bits.
                let tops: &[u64] = if MIRI {
                    &[200, 1 << 40]
                } else {
                    &[3, 100, 200, 40_000, 3_000_000_000, 1 << 40]
                };
                for &top in tops {
                    let a = random(g, &ring, terms(9), top);
                    let b = random(g, &ring, terms(9), top);
                    let c = product_by_definition(&a, &b);
                    assert_eq!(a.mul_sparse(&b), c, "{order:?}: ({a}) * ({b})");
                    assert_eq!(&a * &b, c);
                    assert_eq!(&b * &a, c);
                    if top <= 3 || (top <= 200 && n == 1) {
                        assert_eq!(a.mul_dense(&b), c, "{order:?}: ({a}) * ({b})");
                    }
                }
            }
        }
    }
}

#[test]
fn products_are_the_definition() {
    let mut g = Gen(0x58_1001);
    products::<Number>(&mut g);
    products::<Rational>(&mut g);
    products::<u64>(&mut g);
    products::<Residue>(&mut g);
}

fn dense_products<T: Kind>(g: &mut Gen) {
    for n in variables(4) {
        for order in orders(n) {
            for ring in T::rings(&NAMES[..n], &order) {
                let top = if MIRI { 1 } else { [40, 6, 3, 2][n - 1] };
                let fills: &[u64] = if MIRI { &[7] } else { &[8, 6, 2] };
                for &fill in fills {
                    let a = dense(g, &ring, top, fill);
                    let b = dense(g, &ring, top - top / 3, fill);
                    let sparse = a.mul_sparse(&b);
                    assert_eq!(a.mul_dense(&b), sparse, "{order:?} fill {fill}");
                    assert_eq!(&a * &b, sparse, "{order:?} fill {fill}");
                }
            }
        }
    }
}

#[test]
fn dense_and_sparse_products_agree() {
    let mut g = Gen(0x58_1002);
    dense_products::<Number>(&mut g);
    dense_products::<Rational>(&mut g);
    dense_products::<u64>(&mut g);
    dense_products::<Residue>(&mut g);
}

#[test]
fn dense_products_are_the_definition() {
    let mut g = Gen(0x58_1003);
    let order = Order::GradedRevLex;
    let top = if MIRI { 1 } else { 5 };
    for ring in Number::rings(&NAMES[..3], &order) {
        let (a, b) = (dense(&mut g, &ring, top, 7), dense(&mut g, &ring, top, 7));
        assert_eq!(a.mul_dense(&b), product_by_definition(&a, &b));
        assert_eq!(&a * &b, product_by_definition(&a, &b));
    }
    for ring in u64::rings(&NAMES[..3], &order) {
        let (a, b) = (dense(&mut g, &ring, top, 7), dense(&mut g, &ring, top, 7));
        assert_eq!(a.mul_dense(&b), product_by_definition(&a, &b));
        assert_eq!(&a * &b, product_by_definition(&a, &b));
    }
}

/// Sums of many products of residues near the modulus: the sum of three words carries.
#[test]
fn long_sums_of_products_of_residues() {
    let terms = if MIRI { 5 } else { 400 };
    let primes: &[u64] = if MIRI {
        &[18_446_744_073_709_551_557]
    } else {
        &[
            2,
            65_521,
            (1 << 61) - 1,
            (1 << 63) - 25,
            18_446_744_073_709_551_557,
        ]
    };
    for &p in primes {
        let ring = Ring::<u64>::modulo(&["x", "y"], Order::Lex, p).unwrap();
        let mut g = Gen(0x58_1004u64.wrapping_add(p));
        let poly = |g: &mut Gen| {
            let list: Vec<(u64, Vec<u64>)> = (0..terms)
                .map(|k| (p - 1 - g.below(3).min(p - 1), vec![k, 0]))
                .collect();
            ring.from_terms(&list)
        };
        let (a, b) = (poly(&mut g), poly(&mut g));
        let c = a.mul_sparse(&b);
        // The coefficient of x^k is the sum of the products of the coefficients k apart.
        let (ua, ub) = (a.to_univariate(0).unwrap(), b.to_univariate(0).unwrap());
        let (ca, cb) = (ua.coeffs(), ub.coeffs());
        for k in 0..2 * terms as usize - 1 {
            let mut sum = 0u128;
            for i in k.saturating_sub(cb.len() - 1)..=k.min(ca.len() - 1) {
                let x = u128::from(u64::try_from(&ca[i]).unwrap());
                let y = u128::from(u64::try_from(&cb[k - i]).unwrap());
                sum = (sum + x * y % u128::from(p)) % u128::from(p);
            }
            assert_eq!(u128::from(c.coeff(&[k as u64, 0])), sum, "p = {p}, x^{k}");
        }
        assert_eq!(a.mul_dense(&b), c);
    }
}

/// The division as the definition has it: the leading term of what is left goes to the first
/// divisor whose leading term divides it, or to the remainder.
fn plain_division<T: Kind>(
    f: &MPolynomial<T>,
    d: &[&MPolynomial<T>],
) -> (Vec<MPolynomial<T>>, MPolynomial<T>) {
    let ring = f.ring();
    let mut q: Vec<Vec<(T, Vec<u64>)>> = vec![Vec::new(); d.len()];
    let mut r: Vec<(T, Vec<u64>)> = Vec::new();
    let mut p = f.clone();
    while !p.is_zero() {
        let (c, e) = p.term(0);
        let step = d.iter().enumerate().find_map(|(i, x)| {
            let (lead, m) = x.term(0);
            if m.iter().zip(&e).any(|(a, b)| a > b) {
                return None;
            }
            let k = T::over(ring, c, lead)?;
            let rest: Vec<u64> = e.iter().zip(&m).map(|(a, b)| a - b).collect();
            Some((i, k, rest))
        });
        match step {
            Some((i, k, rest)) => {
                p = &p - &(&ring.term(k.clone(), &rest) * d[i]);
                q[i].push((k, rest));
            }
            None => {
                r.push((c.clone(), e));
                p = p.tail();
            }
        }
    }
    (
        q.iter().map(|t| ring.from_terms(t)).collect(),
        ring.from_terms(&r),
    )
}

/// What a division promises, whatever made it.
fn check_division<T: Kind>(
    f: &MPolynomial<T>,
    d: &[&MPolynomial<T>],
    q: &[MPolynomial<T>],
    r: &MPolynomial<T>,
) {
    let ring = f.ring();
    let mut total = r.clone();
    for (x, y) in q.iter().zip(d) {
        total = &total + &(x * *y);
        // The leading monomial of a product of the sum is at most that of the dividend.
        if !x.is_zero() {
            let lead = (x * *y).leading_exponents().unwrap();
            let top = f.leading_exponents().expect("a quotient of 0 is 0");
            if lead != top {
                let one = ring.coefficient(&Number::from(1));
                let both = ring.from_terms(&[(one.clone(), lead), (one, top.clone())]);
                assert_eq!(both.leading_exponents().unwrap(), top);
            }
        }
    }
    assert_eq!(total, *f);
    for (c, e) in r.terms() {
        for x in d {
            let (lead, m) = x.term(0);
            let divides = m.iter().zip(&e).all(|(a, b)| a <= b) && T::over(ring, c, lead).is_some();
            assert!(!divides, "a term of the remainder is divisible");
        }
    }
}

fn divisions<T: Kind>(g: &mut Gen) {
    for n in variables(3) {
        for order in orders(n) {
            for ring in T::rings(&NAMES[..n], &order) {
                for round in 0..rounds(12) {
                    let top = [3, 6][round % 2];
                    let f = random(g, &ring, terms(10), top);
                    let count = 1 + round % 3;
                    let d: Vec<MPolynomial<T>> = (0..count)
                        .map(|_| {
                            loop {
                                let x = random(g, &ring, 3, 2);
                                if !x.is_zero() {
                                    break x;
                                }
                            }
                        })
                        .collect();
                    let d: Vec<&MPolynomial<T>> = d.iter().collect();
                    let (q, r) = f.div_rem(&d);
                    check_division(&f, &d, &q, &r);
                    let (pq, pr) = plain_division(&f, &d);
                    assert_eq!((q, r), (pq, pr), "{order:?}: ({f}) by {d:?}");
                    // A dividend made of the divisors, so that the integers divide too.
                    let mut made = random(g, &ring, 3, top);
                    for x in &d {
                        made = &made + &(&random(g, &ring, terms(4), top) * *x);
                    }
                    let (q, r) = made.div_rem(&d);
                    check_division(&made, &d, &q, &r);
                    assert_eq!(
                        (q, r),
                        plain_division(&made, &d),
                        "{order:?}: ({made}) by {d:?}"
                    );
                    // An exact quotient, and one that is not.
                    let a = random(g, &ring, terms(6), top);
                    let product = &a * d[0];
                    assert_eq!(product.div_exact(d[0]), Some(a.clone()));
                    assert!(product.is_divisible_by(d[0]));
                    if !a.is_zero() && !a.is_constant() {
                        let more = &product + &ring.one();
                        assert_eq!(more.div_exact(&a), None);
                        assert!(!more.is_divisible_by(&a));
                    }
                    assert_eq!(ring.zero().div_exact(d[0]), Some(ring.zero()));
                }
            }
        }
    }
}

#[test]
fn divisions_are_the_plain_division() {
    let mut g = Gen(0x58_1005);
    divisions::<Number>(&mut g);
    divisions::<Rational>(&mut g);
    divisions::<u64>(&mut g);
    divisions::<Residue>(&mut g);
}

/// Monic divisors, so that the integers divide like a field, with exponents of every width.
#[test]
fn divisions_with_large_exponents() {
    let mut g = Gen(0x58_1006);
    for n in variables(3) {
        for order in orders(n) {
            let ring = Ring::<Number>::new(&NAMES[..n], order.clone());
            let tops: &[u64] = if MIRI {
                &[200, 1 << 40]
            } else {
                &[100, 200, 40_000, 3_000_000_000, 1 << 40]
            };
            for &top in tops {
                for _ in 0..rounds(3) {
                    let monic = |g: &mut Gen, terms: u64, top: u64| {
                        let p = random(g, &ring, terms, top);
                        let lead = ring.term(Number::from(1), &vec![top; n]);
                        &p.tail() + &lead
                    };
                    let (a, b) = (
                        monic(&mut g, terms(4), top / 2),
                        monic(&mut g, terms(5), top / 2),
                    );
                    let c = random(&mut g, &ring, terms(5), top / 2);
                    let f = &(&a * &b) + &c;
                    assert_eq!((&a * &b).div_exact(&a), Some(b.clone()));
                    let (q, r) = f.div_rem(&[&a]);
                    check_division(&f, &[&a], &q, &r);
                    let (q, r) = f.div_rem(&[&b, &a]);
                    check_division(&f, &[&b, &a], &q, &r);
                }
            }
        }
    }
}

/// In an order that is not graded the monomials of a division pass those of its operands, and
/// the fields widen on the way.
#[test]
fn a_division_widens_its_fields() {
    let ring = Ring::<Number>::new(&["x", "y"], Order::Lex);
    for (k, steps) in [
        (100u64, 3u64),
        (30_000, 3),
        (2_000_000_000, 3),
        (1 << 40, 5),
    ] {
        // x^steps by x - y^k leaves y^(k·steps).
        let f = ring.term(Number::from(1), &[steps, 0]);
        let d = &ring.var(0) - &ring.term(Number::from(1), &[0, k]);
        let (q, r) = f.div_rem(&[&d]);
        assert_eq!(r, ring.term(Number::from(1), &[0, k * steps]));
        assert_eq!(q[0].len() as u64, steps);
        assert_eq!(&(&q[0] * &d) + &r, f);
        assert_eq!(f.div_exact(&d), None);
        assert_eq!((&f - &r).div_exact(&d).as_ref(), Some(&q[0]));
    }
}

#[test]
#[should_panic(expected = "the exponents overflow")]
fn a_division_past_a_word_is_refused() {
    let ring = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let f = ring.term(Number::from(1), &[2, 0]);
    let d = &ring.var(0) - &ring.term(Number::from(1), &[0, 1 << 63]);
    let _ = f.div_rem(&[&d]);
}

fn operations<T: Kind>(g: &mut Gen) {
    for n in variables(3) {
        for order in orders(n) {
            for ring in T::rings(&NAMES[..n], &order) {
                for round in 0..rounds(4) {
                    let top = [4, 9, 300, 5_000][round % 4];
                    let small = top <= 9;
                    let p = random(g, &ring, terms(8), top);
                    let q = random(g, &ring, terms(8), top);
                    let at: Vec<T> = (0..n).map(|_| T::point(g, &ring)).collect();
                    let value = |f: &MPolynomial<T>| {
                        // The definition: the sum of the terms' values.
                        let mut sum = T::none(&ring);
                        for (c, e) in f.terms() {
                            let mut t = c.clone();
                            for (x, &k) in at.iter().zip(&e) {
                                for _ in 0..k {
                                    t = T::times(&ring, &t, x);
                                }
                            }
                            sum = T::plus(&ring, &sum, &t);
                        }
                        sum
                    };
                    if small {
                        assert_eq!(p.eval(&at), value(&p), "{order:?}: {p}");
                    }
                    assert_eq!(
                        (&p * &q).eval(&at),
                        T::times(&ring, &p.eval(&at), &q.eval(&at))
                    );
                    assert_eq!(
                        (&p + &q).eval(&at),
                        T::plus(&ring, &p.eval(&at), &q.eval(&at))
                    );
                    // One variable after another gives the value.
                    let mut partly = p.clone();
                    for (v, x) in at.iter().enumerate() {
                        partly = partly.eval_var(v, x);
                        assert_eq!(partly.degree(v).unwrap_or(0), 0);
                    }
                    assert_eq!(partly, ring.constant(p.eval(&at)));
                    // The variables for themselves, constants for them, and a composition.
                    let vars: Vec<MPolynomial<T>> = (0..n).map(|v| ring.var(v)).collect();
                    assert_eq!(p.substitute(&vars), p);
                    let constants: Vec<MPolynomial<T>> =
                        at.iter().map(|x| ring.constant(x.clone())).collect();
                    assert_eq!(p.substitute(&constants), ring.constant(p.eval(&at)));
                    if small {
                        let other = ring.with_order(Order::GradedRevLex);
                        let images: Vec<MPolynomial<T>> =
                            (0..n).map(|_| random(g, &other, 3, 2)).collect();
                        let a = random(g, &ring, 4, 3);
                        let b = random(g, &ring, 4, 3);
                        assert_eq!(
                            (&a * &b).substitute(&images),
                            &a.substitute(&images) * &b.substitute(&images)
                        );
                        assert_eq!(
                            (&a - &b).substitute(&images),
                            &a.substitute(&images) - &b.substitute(&images)
                        );
                        let inner: Vec<T> = images.iter().map(|f| f.eval(&at)).collect();
                        assert_eq!(a.substitute(&images).eval(&at), a.eval(&inner));
                    }
                    for v in 0..n {
                        // Leibniz, and the derivative of a sum.
                        let (dp, dq) = (p.derivative(v), q.derivative(v));
                        assert_eq!((&p * &q).derivative(v), &(&dp * &q) + &(&p * &dq));
                        assert_eq!((&p + &q).derivative(v), &dp + &dq);
                        for (c, e) in p.terms() {
                            let mut lower = e.clone();
                            let k = ring.coefficient(&Number::from(e[v]));
                            let expected = T::times(&ring, c, &k);
                            if e[v] > 0 {
                                lower[v] -= 1;
                                assert_eq!(dp.coeff(&lower), expected);
                            }
                        }
                        // The view in one variable.
                        let parts = p.coefficients_in(v);
                        assert!(parts.windows(2).all(|w| w[0].0 > w[1].0));
                        assert!(
                            parts
                                .iter()
                                .all(|(_, c)| !c.is_zero() && c.degree(v) == Some(0))
                        );
                        assert_eq!(parts.first().map(|t| t.0), p.degree(v));
                        assert_eq!(ring.from_coefficients_in(v, &parts), p);
                        let mut back: Vec<_> = parts.clone();
                        back.reverse();
                        back.push((1, q.clone()));
                        assert_eq!(
                            ring.from_coefficients_in(v, &back),
                            &p + &(&q * &ring.var(v))
                        );
                        let total = parts.iter().map(|(_, c)| c.len()).sum::<usize>();
                        assert_eq!(total, p.len());
                    }
                    // A term's product, and the step of a reduction.
                    let e: Vec<u64> = (0..n).map(|_| g.below(top + 1)).collect();
                    let c = T::random(g, &ring);
                    let term = ring.term(c.clone(), &e);
                    assert_eq!(q.mul_term(&c, &e), product_by_definition(&q, &term));
                    assert_eq!(p.sub_mul_term(&c, &e, &q), &p - &(&q * &term));
                    assert_eq!(
                        (&p + &(&q * &term)).sub_mul_term(&c, &e, &q).len(),
                        if c.nothing() {
                            (&p + &(&q * &term)).len()
                        } else {
                            p.len()
                        }
                    );
                    // Degrees and the ends.
                    let degrees: Option<Vec<u64>> = (0..n).map(|v| p.degree(v)).collect();
                    assert_eq!(p.degrees(), degrees);
                    assert_eq!(&p.leading_term() + &p.tail(), p);
                    assert_eq!(p.leading_term().len(), p.len().min(1));
                    let same = p
                        .terms()
                        .all(|(_, e)| Some(e.iter().sum::<u64>()) == p.total_degree());
                    assert_eq!(p.is_homogeneous(), same);
                    // The content.
                    let content = p.content();
                    let primitive = p.primitive_part();
                    assert_eq!(primitive.scale(&content), p);
                    assert_eq!(primitive.primitive_part(), primitive);
                    if let Some(monic) = p.to_monic() {
                        assert_eq!(monic.scale(p.leading_coeff().unwrap()), p);
                        assert_eq!(
                            *monic.leading_coeff().unwrap(),
                            ring.coefficient(&Number::from(1))
                        );
                    } else {
                        assert!(p.is_zero() || ring.characteristic().is_zero());
                    }
                }
            }
        }
    }
}

#[test]
fn operations_hold_their_identities() {
    let mut g = Gen(0x58_1007);
    operations::<Number>(&mut g);
    operations::<Rational>(&mut g);
    operations::<u64>(&mut g);
    operations::<Residue>(&mut g);
}

#[test]
fn contents() {
    let z = Ring::<Number>::new(&["x", "y"], Order::GradedLex);
    let p = z.parse("-12*x^2 + 18*x*y - 30").unwrap();
    assert_eq!(p.content(), Number::from(6));
    assert_eq!(p.primitive_part(), z.parse("-2*x^2 + 3*x*y - 5").unwrap());
    assert_eq!(z.zero().content(), Number::from(0));
    assert!(z.zero().primitive_part().is_zero());
    assert_eq!(z.zero().to_monic(), None);
    assert_eq!(z.parse("3*x + 5").unwrap().to_monic(), None);
    assert!(z.zero().is_homogeneous() && z.zero().degrees().is_none());

    let q = Ring::<Rational>::new(&["x", "y"], Order::GradedLex);
    let p = q.parse("-6/35*x^2 + 9/14*x*y - 15/7").unwrap();
    assert_eq!(
        p.content(),
        Rational::new(Number::from(3), Number::from(70))
    );
    assert_eq!(p.primitive_part().to_string(), "-4*x^2 + 15*x*y - 50");
    let (integer, content) = p.to_primitive_integer(&z);
    assert_eq!(integer.to_string(), "-4*x^2 + 15*x*y - 50");
    assert_eq!(integer.content(), Number::from(1));
    assert_eq!(content, p.content());
    let (cleared, d) = p.clear_denominators(&z);
    assert_eq!(
        (cleared.to_string(), d),
        ("-12*x^2 + 45*x*y - 150".into(), Number::from(70))
    );
    let (zero, c) = q.zero().to_primitive_integer(&z);
    assert!(zero.is_zero() && c.is_zero());
    let (zero, d) = q.zero().clear_denominators(&z);
    assert!(zero.is_zero() && d == 1);
    assert_eq!(q.zero().content(), Rational::from_integer(Number::from(0)));

    let f = Ring::<u64>::modulo(&["x", "y"], Order::GradedLex, 11).unwrap();
    let p = f.parse("3*x^2 + 5*y").unwrap();
    assert_eq!(p.content(), 3);
    assert_eq!(p.primitive_part(), f.parse("x^2 + 9*y").unwrap());
    assert_eq!(p.to_monic(), Some(p.primitive_part()));
    assert_eq!(f.zero().content(), 0);
}

#[test]
fn maps_between_the_coefficients() {
    let mut g = Gen(0x58_1008);
    for n in variables(3) {
        for order in orders(n) {
            let names = &NAMES[..n];
            let z = Ring::<Number>::new(names, order.clone());
            let q = Ring::<Rational>::new(names, order.clone());
            // A ring of another order, where the terms are sorted again.
            let turned = Ring::<Number>::new(names, Order::GradedRevLex);
            let big: Number = "170141183460469231731687303715884105727".parse().unwrap();
            for _ in 0..rounds(4) {
                let p = random(&mut g, &z, terms(9), 200);
                let s = random(&mut g, &z, terms(9), 200);
                // To the rationals and back.
                let rational = p.to_rational(&q);
                assert_eq!(rational.to_string(), p.to_string());
                assert_eq!(rational, p.reduce_into(&q));
                let (back, d) = rational.clear_denominators(&z);
                assert_eq!((back, d), (p.clone(), Number::from(1)));
                let (primitive, content) = rational.to_primitive_integer(&z);
                assert_eq!(primitive, p.primitive_part());
                assert_eq!(content, Rational::from_integer(p.content()));
                assert_eq!(p.reduce_into(&turned), p.in_ring(&turned));
                // A polynomial with fractions.
                let f = random(&mut g, &q, terms(9), 5);
                let (cleared, d) = f.clear_denominators(&turned);
                let scaled = f.scale(&Rational::from_integer(d.clone()));
                assert_eq!(cleared.to_rational(&q), scaled);
                assert!(f.terms().all(|(c, _)| (&d % c.denom()).is_zero()));
                let least = f
                    .terms()
                    .fold(Number::from(1), |l, (c, _)| l.lcm(c.denom()));
                assert_eq!(d, least);
                let (primitive, content) = f.to_primitive_integer(&z);
                assert_eq!(primitive.to_rational(&q).scale(&content), f);
                assert!(f.is_zero() || primitive.content() == 1);
                // Reduction is a homomorphism, and the lifts are residues of the image.
                let primes: &[u64] = if MIRI {
                    &[18_446_744_073_709_551_557]
                } else {
                    &[2, 3, 65_521, 18_446_744_073_709_551_557]
                };
                for &prime in primes {
                    let field = Ring::<u64>::modulo(names, order.clone(), prime).unwrap();
                    let (rp, rs) = (p.reduce_into(&field), s.reduce_into(&field));
                    assert_eq!((&p * &s).reduce_into(&field), &rp * &rs);
                    assert_eq!((&p + &s).reduce_into(&field), &rp + &rs);
                    for (c, e) in p.terms() {
                        let r = c.rem_euclid(&Number::from(prime));
                        assert_eq!(Number::from(rp.coeff(&e)), r);
                    }
                    let (low, mid) = (rp.lift(&z), rp.lift_symmetric(&z));
                    assert_eq!(low.reduce_into(&field), rp);
                    assert_eq!(mid.reduce_into(&field), rp);
                    assert_eq!((low.len(), mid.len()), (rp.len(), rp.len()));
                    let half = Number::from(prime / 2);
                    assert!(low.terms().all(|(c, _)| !c.is_negative() && *c < prime));
                    assert!(mid.terms().all(|(c, _)| c.abs() <= half));
                    assert_eq!(rp.lift(&turned), low.in_ring(&turned));
                    // The other field of the same prime.
                    let other =
                        Ring::<Residue>::modulo_number(names, order.clone(), &Number::from(prime))
                            .unwrap();
                    assert_eq!(p.reduce_into(&other).lift(&z), low);
                    assert_eq!(p.reduce_into(&other).lift_symmetric(&z), mid);
                }
                let field = Ring::<Residue>::modulo_number(names, order.clone(), &big).unwrap();
                let (rp, rs) = (p.reduce_into(&field), s.reduce_into(&field));
                assert_eq!((&p * &s).reduce_into(&field), &rp * &rs);
                // The symmetric lift is the polynomial where its coefficients are below half
                // the prime.
                let half = &big >> 1;
                if p.terms().all(|(c, _)| c.abs() <= half) {
                    assert_eq!(rp.lift_symmetric(&z), p);
                }
                assert!(rp.lift_symmetric(&z).terms().all(|(c, _)| c.abs() <= half));
                assert_eq!(rp.lift_symmetric(&z).reduce_into(&field), rp);
                assert_eq!(rp.lift(&z).reduce_into(&field), rp);
                assert!(
                    rp.lift(&z)
                        .terms()
                        .all(|(c, _)| !c.is_negative() && *c < big)
                );
            }
        }
    }
}

#[test]
fn polynomials_in_one_variable() {
    let mut g = Gen(0x58_1009);
    for order in orders(3) {
        let names = &NAMES[..3];
        let z = Ring::<Number>::new(names, order.clone());
        let q = Ring::<Rational>::new(names, order.clone());
        let f = Ring::<u64>::modulo(names, order.clone(), 65_521).unwrap();
        let two = Ring::<u64>::modulo(names, order.clone(), 2).unwrap();
        let big: Number = "170141183460469231731687303715884105727".parse().unwrap();
        let r = Ring::<Residue>::modulo_number(names, order.clone(), &big).unwrap();
        for v in if MIRI { 1..2 } else { 0..3 } {
            let coeffs = |g: &mut Gen| -> Vec<Number> {
                (0..=g.below(terms(12)))
                    .map(|_| Number::random(g, &z))
                    .collect()
            };
            let (a, b) = (coeffs(&mut g), coeffs(&mut g));
            // The integers.
            let (ua, ub) = (Polynomial::new(a.clone()), Polynomial::new(b.clone()));
            let (pa, pb) = (z.from_univariate(&ua, v), z.from_univariate(&ub, v));
            assert_eq!(pa.to_univariate(v).unwrap(), ua);
            assert_eq!((&pa * &pb).to_univariate(v).unwrap(), &ua * &ub);
            assert_eq!(pa.len(), a.iter().filter(|c| !c.is_zero()).count());
            assert_eq!(pa.degree(v), ua.degree().map(|d| d as u64));
            // The rationals.
            let halves = |c: &[Number]| {
                Polynomial::new(
                    c.iter()
                        .map(|x| Rational::new(x.clone(), Number::from(2)))
                        .collect(),
                )
            };
            let (ua, ub) = (halves(&a), halves(&b));
            let (pa, pb) = (q.from_univariate(&ua, v), q.from_univariate(&ub, v));
            assert_eq!(pa.to_univariate(v).unwrap(), ua);
            assert_eq!((&pa * &pb).to_univariate(v).unwrap(), &ua * &ub);
            // The prime fields.
            for (ring, p) in [(&f, 65_521u64), (&two, 2)] {
                let modulus = Number::from(p);
                let (ua, ub) = (
                    ModPolynomial::new(&a, &modulus),
                    ModPolynomial::new(&b, &modulus),
                );
                let (pa, pb) = (ring.from_univariate(&ua, v), ring.from_univariate(&ub, v));
                assert_eq!(pa.to_univariate(v).unwrap(), ua);
                assert_eq!((&pa * &pb).to_univariate(v).unwrap(), &ua * &ub);
                assert_eq!(
                    pa,
                    z.from_univariate(&Polynomial::new(a.clone()), v)
                        .reduce_into(ring)
                );
            }
            let (ua, ub) = (ModPolynomial::new(&a, &big), ModPolynomial::new(&b, &big));
            let (pa, pb) = (r.from_univariate(&ua, v), r.from_univariate(&ub, v));
            assert_eq!(pa.to_univariate(v).unwrap(), ua);
            assert_eq!((&pa * &pb).to_univariate(v).unwrap(), &ua * &ub);
            // More than one variable is not a polynomial in one.
            let mixed = &z.var(v) * &z.var((v + 1) % 3);
            assert!(mixed.to_univariate(v).is_none());
            assert!(z.var((v + 1) % 3).to_univariate(v).is_none());
            assert_eq!(z.zero().to_univariate(v).unwrap(), Polynomial::zero());
            assert_eq!(z.one().to_univariate(v).unwrap(), Polynomial::one());
        }
    }
}

#[test]
#[should_panic(expected = "another modulus")]
fn a_polynomial_of_another_modulus_is_refused() {
    let ring = Ring::<u64>::modulo(&["x"], Order::Lex, 7).unwrap();
    let _ = ring.from_univariate(&ModPolynomial::from_u64(&[1, 2], 11), 0);
}

#[test]
#[should_panic(expected = "not a residue below the modulus")]
fn a_value_that_is_not_a_residue_is_refused() {
    let ring = Ring::<u64>::modulo(&["x"], Order::Lex, 7).unwrap();
    let _ = ring.var(0).eval(&[7]);
}

#[test]
#[should_panic(expected = "differ in their variables")]
fn maps_keep_the_variables() {
    let z = Ring::<Number>::new(&["x", "y"], Order::Lex);
    let q = Ring::<Rational>::new(&["x", "z"], Order::Lex);
    let _ = z.var(0).to_rational(&q);
}

#[test]
fn a_ring_without_variables() {
    let ring = Ring::<Number>::new(&[], Order::GradedRevLex);
    let (a, b) = (ring.parse("6").unwrap(), ring.parse("-4").unwrap());
    let c = ring.parse("-24").unwrap();
    assert_eq!(&a * &b, c);
    assert_eq!((a.mul_sparse(&b), a.mul_dense(&b)), (c.clone(), c.clone()));
    assert_eq!(c.div_exact(&a), Some(b.clone()));
    let (q, r) = a.div_rem(&[&b]);
    assert!(q[0].is_zero() && r == a);
    assert_eq!(a.eval(&[]), Number::from(6));
    assert_eq!(a.substitute(&[]), a);
    assert_eq!(a.degrees(), Some(vec![]));
    assert_eq!(
        (a.content(), a.primitive_part()),
        (Number::from(6), ring.one())
    );
    assert!(a.is_homogeneous() && a.leading_term() == a && a.tail().is_zero());
}

/// Weights that pass a field of 8 bits: a variable's key does not fit the fields of a
/// polynomial without it. Everything agrees with the same polynomials in the lexicographic
/// ring.
#[test]
fn weights_wider_than_a_field() {
    let mut g = Gen(0x58_100a);
    let names = &NAMES[..3];
    let lex = Ring::<Number>::new(names, Order::Lex);
    let sets = [vec![300u64, 1, 70_000], vec![1, 5_000_000_000, 2]];
    for weights in sets.into_iter().take(if MIRI { 1 } else { 2 }) {
        let ring = Ring::<Number>::new(names, Order::Weighted(weights));
        let p = ring.parse("y^3 + 2*y + 5").unwrap();
        assert!(p.derivative(0).is_zero() && p.derivative(2).is_zero());
        assert_eq!(p.derivative(1), ring.parse("3*y^2 + 2").unwrap());
        assert_eq!(p.coefficients_in(0), vec![(0, p.clone())]);
        assert_eq!(p.coefficients_in(1).len(), 3);
        for _ in 0..rounds(20) {
            let a = random(&mut g, &lex, terms(8), 3);
            let b = random(&mut g, &lex, terms(8), 3);
            let (wa, wb) = (a.in_ring(&ring), b.in_ring(&ring));
            assert_eq!(&wa * &wb, (&a * &b).in_ring(&ring));
            assert_eq!(wa.mul_dense(&wb), (&a * &b).in_ring(&ring));
            for v in if MIRI { 0..1 } else { 0..3 } {
                assert_eq!(wa.derivative(v), a.derivative(v).in_ring(&ring));
                let parts = wa.coefficients_in(v);
                let lex_parts = a.coefficients_in(v);
                assert_eq!(parts.len(), lex_parts.len());
                for ((k, c), (lk, lc)) in parts.iter().zip(&lex_parts) {
                    assert_eq!((*k, c), (*lk, &lc.in_ring(&ring)));
                }
                assert_eq!(ring.from_coefficients_in(v, &parts), wa);
                let x = Number::from(g.below(5) as i64 - 2);
                assert_eq!(wa.eval_var(v, &x), a.eval_var(v, &x).in_ring(&ring));
                let u = Polynomial::new((0..5).map(|_| Number::point(&mut g, &lex)).collect());
                let image = ring.from_univariate(&u, v);
                assert_eq!(image, lex.from_univariate(&u, v).in_ring(&ring));
                assert_eq!(image.to_univariate(v).unwrap(), u);
            }
            let e: Vec<u64> = (0..3).map(|_| g.below(3)).collect();
            let c = Number::from(7);
            assert_eq!(wa.mul_term(&c, &e), a.mul_term(&c, &e).in_ring(&ring));
            assert_eq!(
                wa.sub_mul_term(&c, &e, &wb),
                a.sub_mul_term(&c, &e, &b).in_ring(&ring)
            );
            // A division checks itself; its quotients depend on the order.
            if !wb.is_zero() {
                let (q, r) = (&wa * &wa).div_rem(&[&wb]);
                check_division(&(&wa * &wa), &[&wb], &q, &r);
                assert_eq!((&wa * &wb).div_exact(&wb), Some(wa.clone()));
            }
            let at: Vec<Number> = (0..3).map(|_| Number::point(&mut g, &lex)).collect();
            assert_eq!(wa.eval(&at), a.eval(&at));
            assert_eq!(wa.degrees(), a.degrees());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// FLINT.

const FLINT: &str = include_str!("data/flint_arith.txt");

fn flint_order(name: &str) -> Order {
    match name {
        "lex" => Order::Lex,
        "deglex" => Order::GradedLex,
        "degrevlex" => Order::GradedRevLex,
        other => panic!("an order of the data: {other}"),
    }
}

/// One case of the data in the ring `ring`: what the library computes is what FLINT printed.
fn flint_case<T: Coefficient>(ring: &Ring<T>, what: &str, parts: &[&str]) {
    let poly = |text: &str| ring.parse(text).unwrap_or_else(|e| panic!("{e}: {text}"));
    let value = |text: &str| {
        let c = poly(text);
        assert!(c.is_constant());
        c.leading_coeff()
            .cloned()
            .unwrap_or_else(|| ring.coefficient(&Number::from(0)))
    };
    match what {
        "mul" => {
            let (a, b, c) = (poly(parts[0]), poly(parts[1]), poly(parts[2]));
            assert_eq!(&a * &b, c);
            assert_eq!(a.mul_sparse(&b), c);
            assert_eq!(b.mul_sparse(&a), c);
            if a.total_degree().unwrap_or(0) <= 24 && b.total_degree().unwrap_or(0) <= 24 {
                assert_eq!(a.mul_dense(&b), c);
            }
            if !a.is_zero() {
                assert_eq!(c.div_exact(&a), Some(b));
            }
        }
        "div" => {
            let f = poly(parts[0]);
            let d: Vec<MPolynomial<T>> = parts[1].split(';').map(poly).collect();
            let d: Vec<&MPolynomial<T>> = d.iter().collect();
            let q: Vec<MPolynomial<T>> = parts[2].split(';').map(poly).collect();
            let r = poly(parts[3]);
            let (mine, rest) = f.div_rem(&d);
            assert_eq!(rest, r, "the remainder of ({f}) by {d:?}");
            assert_eq!(mine, q, "the quotients of ({f}) by {d:?}");
        }
        "exact" => {
            let (c, a, b) = (poly(parts[0]), poly(parts[1]), poly(parts[2]));
            assert_eq!(c.div_exact(&a), Some(b.clone()));
            assert!(c.is_divisible_by(&a));
            if !b.is_zero() {
                assert_eq!(c.div_exact(&b), Some(a));
            }
        }
        "pow" => {
            let (a, c) = (poly(parts[0]), poly(parts[2]));
            assert_eq!(a.pow(parts[1].parse().unwrap()), c);
        }
        "der" => {
            let (a, c) = (poly(parts[0]), poly(parts[2]));
            assert_eq!(a.derivative(parts[1].parse().unwrap()), c);
        }
        "eval" => {
            let a = poly(parts[0]);
            let at: Vec<T> = parts[1].split(',').map(value).collect();
            assert_eq!(a.eval(&at), value(parts[2]));
            let constants: Vec<MPolynomial<T>> =
                at.iter().map(|x| ring.constant(x.clone())).collect();
            assert_eq!(a.substitute(&constants), poly(parts[2]));
        }
        other => panic!("a case of the data: {other}"),
    }
}

#[test]
fn flint_agrees() {
    let mut cases = 0;
    for (i, line) in FLINT.lines().enumerate() {
        // Under Miri a few of the short cases.
        if MIRI && (line.len() > 260 || i % 5 != 0) {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        let (what, kind, order) = (parts[0], parts[1], flint_order(parts[2]));
        let names = &NAMES[..parts[3].parse::<usize>().unwrap()];
        let rest = &parts[4..];
        match kind.split_at(1) {
            ("Z", _) => flint_case(&Ring::<Number>::new(names, order), what, rest),
            ("Q", _) => flint_case(&Ring::<Rational>::new(names, order), what, rest),
            ("P", p) => {
                let word: u64 = p.parse().unwrap();
                let ring = Ring::<u64>::modulo(names, order.clone(), word).unwrap();
                flint_case(&ring, what, rest);
                // The same prime as one of any size.
                let p = Number::from(word);
                let ring = Ring::<Residue>::modulo_number(names, order, &p).unwrap();
                flint_case(&ring, what, rest);
            }
            ("M", p) => {
                let p: Number = p.parse().unwrap();
                let ring = Ring::<Residue>::modulo_number(names, order, &p).unwrap();
                flint_case(&ring, what, rest);
            }
            _ => panic!("a kind of the data: {kind}"),
        }
        cases += 1;
    }
    assert_eq!(cases, if MIRI { cases } else { 140 });
}
