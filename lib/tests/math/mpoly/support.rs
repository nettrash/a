//! What the tests of the greatest common divisors, the resultants and the square-free
//! factorisation share: random polynomials of every coefficient type.

use a::math::mpoly::{GcdCoefficient, MPolynomial, Order, Residue, Ring};
use a::math::numbers::Number;
use a::math::rational::Rational;

/// A small generator of the tests' data (xorshift64*).
pub struct Gen(pub u64);

impl Gen {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

pub const NAMES: [&str; 6] = ["x", "y", "z", "t", "u", "w"];

/// Miri runs these algorithms thousands of times slower: under it every test keeps to a few
/// small cases.
pub const MIRI: bool = cfg!(miri);

/// `full` rounds, one under Miri.
pub fn rounds(full: usize) -> usize {
    if MIRI { 1 } else { full }
}

/// The orders a test goes through: one under Miri.
pub fn orders(n: usize) -> Vec<Order> {
    if MIRI {
        return vec![Order::GradedRevLex];
    }
    let mut all = vec![
        Order::Lex,
        Order::GradedLex,
        Order::GradedRevLex,
        Order::Weighted((1..=n as u64).rev().collect()),
    ];
    if n > 1 {
        all.push(Order::elimination(1, n));
    }
    all
}

/// The primes of one word the tests go through: tiny fields, a field too small for sparse
/// interpolation, one of 62 bits and the greatest of 64 bits.
pub const PRIMES: [u64; 6] = [2, 3, 5, 101, 4_611_686_018_427_387_847, u64::MAX - 58];

/// A coefficient type of the tests.
pub trait Kind: GcdCoefficient {
    /// The rings of these variables and this order that the tests go through.
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>>;
    /// A random coefficient that is not 0.
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self;
    /// Whether a greatest common divisor is given as it should be: monic over a field,
    /// with a positive leading coefficient over the integers.
    fn normal(p: &MPolynomial<Self>) -> bool;
}

impl Kind for Number {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        vec![Ring::new(names, order.clone())]
    }
    fn random(g: &mut Gen, _: &Ring<Self>) -> Self {
        let small = Number::from(g.below(9) as i64 + 1);
        let c = match g.below(8) {
            0 => &small * &Number::from(g.next()),
            _ => small,
        };
        if g.below(2) == 0 { c } else { -c }
    }
    fn normal(p: &MPolynomial<Self>) -> bool {
        p.leading_coeff().is_none_or(|c| !c.is_negative())
    }
}

impl Kind for Rational {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        vec![Ring::new(names, order.clone())]
    }
    fn random(g: &mut Gen, _: &Ring<Self>) -> Self {
        let n = Number::from(g.below(9) as i64 + 1);
        let d = Number::from(g.below(5) + 1);
        Rational::new(if g.below(2) == 0 { n } else { -n }, d)
    }
    fn normal(p: &MPolynomial<Self>) -> bool {
        p.leading_coeff()
            .is_none_or(|c| *c == Rational::from_integer(Number::from(1)))
    }
}

impl Kind for u64 {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        let primes: &[u64] = if MIRI { &PRIMES[3..4] } else { &PRIMES };
        primes
            .iter()
            .map(|&p| Ring::modulo(names, order.clone(), p).unwrap())
            .collect()
    }
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self {
        let p = u64::try_from(&ring.characteristic()).unwrap();
        1 + g.below(p - 1)
    }
    fn normal(p: &MPolynomial<Self>) -> bool {
        p.leading_coeff().is_none_or(|c| *c == 1)
    }
}

impl Kind for Residue {
    fn rings(names: &[&str], order: &Order) -> Vec<Ring<Self>> {
        // 7, and 2^89 - 1.
        let big = (Number::from(1) << 89usize) - Number::from(1);
        let primes = if MIRI {
            vec![big]
        } else {
            vec![Number::from(7), big]
        };
        primes
            .iter()
            .map(|p| Ring::modulo_number(names, order.clone(), p).unwrap())
            .collect()
    }
    fn random(g: &mut Gen, ring: &Ring<Self>) -> Self {
        loop {
            let n = Number::from(g.next()) * Number::from(g.next());
            let c = ring.coefficient(&n);
            if !c.value().is_zero() {
                return c;
            }
        }
    }
    fn normal(p: &MPolynomial<Self>) -> bool {
        p.leading_coeff().is_none_or(|c| *c.value() == 1u8)
    }
}

/// A random polynomial of at most `terms` terms and exponents up to `top`, not 0.
pub fn random<T: Kind>(g: &mut Gen, ring: &Ring<T>, terms: u64, top: u64) -> MPolynomial<T> {
    let n = ring.variables();
    loop {
        let count = 1 + g.below(terms);
        let list: Vec<(T, Vec<u64>)> = (0..count)
            .map(|_| {
                (
                    T::random(g, ring),
                    (0..n).map(|_| g.below(top + 1)).collect(),
                )
            })
            .collect();
        let p = ring.from_terms(&list);
        if !p.is_zero() {
            return p;
        }
    }
}

/// A random polynomial with about `fill` eighths of the monomials of exponents up to `top`,
/// not 0.
pub fn dense<T: Kind>(g: &mut Gen, ring: &Ring<T>, top: u64, fill: u64) -> MPolynomial<T> {
    let n = ring.variables();
    loop {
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
        let p = ring.from_terms(&list);
        if !p.is_zero() {
            return p;
        }
    }
}

/// The polynomial normalised as a greatest common divisor is.
pub fn normalised<T: Kind>(p: &MPolynomial<T>) -> MPolynomial<T> {
    // gcd(p, 0) is p normalised.
    p.gcd(&p.ring().zero())
}

/// FLINT's results: see `data/flint_gcd.c`.
const FLINT: &str = include_str!("data/flint_gcd.txt");

/// What a test does with one of FLINT's cases, in a ring of any coefficient type.
pub trait FlintCase {
    /// The case of the parts `parts`, those after the number of variables, in `ring`.
    fn run<T: Kind>(&mut self, ring: &Ring<T>, parts: &[&str]);
}

/// Gives every case of the kind `what` of FLINT's data to `case`, in the ring it was made in:
/// the integers, the rationals, or a prime of one word as `u64` and, every third time, as
/// `Residue` too. The number of cases given; a few under Miri.
pub fn flint(what: &str, case: &mut impl FlintCase) -> usize {
    let mut count = 0;
    for line in FLINT.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts[0] != what {
            continue;
        }
        if MIRI && (count >= 2 || parts[3] != "2") {
            continue;
        }
        let order = match parts[2] {
            "lex" => Order::Lex,
            "deglex" => Order::GradedLex,
            "degrevlex" => Order::GradedRevLex,
            other => panic!("an order {other}"),
        };
        let names = &NAMES[..parts[3].parse::<usize>().unwrap()];
        let rest = &parts[4..];
        match parts[1].split_at(1) {
            ("Z", _) => case.run(&Ring::<Number>::new(names, order), rest),
            ("Q", _) => case.run(&Ring::<Rational>::new(names, order), rest),
            ("P", p) => {
                let p: u64 = p.parse().unwrap();
                case.run(&Ring::<u64>::modulo(names, order.clone(), p).unwrap(), rest);
                if count % 3 == 0 && !MIRI {
                    let ring = Ring::<Residue>::modulo_number(names, order, &Number::from(p));
                    case.run(&ring.unwrap(), rest);
                }
            }
            other => panic!("a kind {other:?}"),
        }
        count += 1;
    }
    count
}
