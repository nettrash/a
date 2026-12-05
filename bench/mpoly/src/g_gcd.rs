//! Group `gcd`: greatest common divisors `gcd(g·a, g·b)`, resultants, discriminants and
//! square-free factorisations against FLINT (`*_mpoly_gcd`, `_resultant`, `_discriminant`,
//! `_factor_squarefree`), and SymPy on the small greatest common divisors.
use crate::flint::{Ctx, Factors, Poly};
use crate::g_arith::{Fl, build, case};
use crate::polys::*;
use crate::tools::Py;
use crate::{Opts, Rng, Task, TaskDef, flint, seed_of};
use a::math::mpoly::{MPolynomial, Order, Ring};
use std::cell::RefCell;
use std::rc::Rc;

fn t_gcd<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, b: MPolynomial<T>, sympy: bool) -> Task {
    let (a, b) = (Rc::new(a), Rc::new(b));
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let (fa, fb) = (Poly::from(&ctx, &a), Poly::from(&ctx, &b));
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(out.borrow_mut().gcd(&fa, &fb))),
            outs: Box::new(move || vec![o2.borrow().to(&r2)]),
            compare: true,
        }
    });
    let py = sympy.then(|| Py { tag: format!("{:016x}", seed_of(key)), op: "gcd", k: 0, ins: vec![(*a).clone(), (*b).clone()] });
    build(key, ring, o, "gcd", move || a.gcd(&b), |r| vec![r.clone()], fl, py)
}

fn t_resultant<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, b: MPolynomial<T>) -> Task {
    let (a, b) = (Rc::new(a), Rc::new(b));
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let (fa, fb) = (Poly::from(&ctx, &a), Poly::from(&ctx, &b));
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(out.borrow_mut().resultant(&fa, &fb, 0))),
            outs: Box::new(move || vec![o2.borrow().to(&r2)]),
            compare: true,
        }
    });
    build(key, ring, o, "resultant", move || a.resultant(&b, 0), |r| vec![r.clone()], fl, None)
}

fn t_discriminant<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>) -> Task {
    let a = Rc::new(a);
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(out.borrow_mut().discriminant(&fa, 0))),
            outs: Box::new(move || vec![o2.borrow().to(&r2)]),
            compare: true,
        }
    });
    build(key, ring, o, "discriminant", move || a.discriminant(0), |r| vec![r.clone()], fl, None)
}

/// The factors by rising multiplicity, each followed by its multiplicity as a constant: what
/// the two sides are compared by. FLINT may give several factors of one multiplicity; they are
/// multiplied, and each product is brought to the form of ours (monic, or primitive and
/// positive). The unit is not compared.
fn by_multiplicity<T: Co>(ring: &Ring<T>, mut factors: Vec<(MPolynomial<T>, u64)>) -> Vec<MPolynomial<T>> {
    factors.sort_by_key(|f| f.1);
    let mut out: Vec<MPolynomial<T>> = Vec::new();
    let mut last = 0;
    for (p, m) in factors {
        if m == last {
            let i = out.len() - 2;
            out[i] = T::normal(&(&out[i] * &p));
        } else {
            out.push(T::normal(&p));
            out.push(ring.constant(T::text(ring, &m.to_string())));
            last = m;
        }
    }
    out
}

fn t_square_free<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>) -> Task {
    let a = Rc::new(a);
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let f = Rc::new(Factors::new(&ctx));
        let (f2, r2) = (f.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(f.squarefree(&fa))),
            outs: Box::new(move || by_multiplicity(&r2, f2.get().into_iter().map(|(p, m)| (p.to(&r2), m)).collect())),
            compare: true,
        }
    });
    let r2 = ring.clone();
    build(key, ring, o, "square_free", move || a.square_free(), move |s| by_multiplicity(&r2, s.factors.clone()), fl, None)
}

/// How the three polynomials `g`, `a`, `b` of a pair `(g·a, g·b)` are made.
#[derive(Clone, Copy)]
enum Shape {
    /// Every monomial of these degrees for `g`, and of those for `a` and `b`.
    Dense(&'static [u64], &'static [u64]),
    /// Terms and the bound of the exponents, for `g` and for `a` and `b`.
    Sparse(usize, usize, u64),
    /// No common divisor: `a` and `b` alone, sparse or dense.
    CoprimeSparse(usize, usize, u64),
    CoprimeDense(&'static [u64]),
}

const PAIRS: &[(&str, usize, Shape, bool)] = &[
    ("2 variables, small: g of degree 2, cofactors of degree 3", 2, Shape::Dense(&[2, 2], &[3, 3]), true),
    ("2 variables, dense: g and the cofactors of degree 12 (625, 625; 169 terms)", 2, Shape::Dense(&[12, 12], &[12, 12]), false),
    ("3 variables, dense: g and the cofactors of degree 5 (1331, 1331; 216 terms)", 3, Shape::Dense(&[5, 5, 5], &[5, 5, 5]), false),
    ("4 variables, dense: g of degrees 3,3,3,2, cofactors of 3,3,2,2 (1470, 1470; 192 terms)", 4, Shape::Dense(&[3, 3, 3, 2], &[3, 3, 2, 2]), false),
    ("5 variables, dense: g and the cofactors of degree 3 (16807, 16807; 1024 terms)", 5, Shape::Dense(&[3; 5], &[3; 5]), false),
    ("3 variables, sparse: g of 17 terms, cofactors of 12, exponents below 10", 3, Shape::Sparse(17, 12, 10), true),
    ("5 variables, sparse: g of 14 terms, cofactors of 13, exponents below 6", 5, Shape::Sparse(14, 13, 6), true),
    ("6 variables, sparse: g of 30 terms, cofactors of 25, exponents below 5", 6, Shape::Sparse(30, 25, 5), false),
    ("4 variables, sparse, high degree: g of 14 terms, cofactors of 12, exponents below 50", 4, Shape::Sparse(14, 12, 50), false),
    ("4 variables, no common divisor: 18 and 23 terms, exponents below 6", 4, Shape::CoprimeSparse(18, 23, 6), true),
    ("3 variables, dense, no common divisor: degree 8 (729, 729 terms)", 3, Shape::CoprimeDense(&[8, 8, 8]), false),
];

fn pair<T: Co>(ring: &Ring<T>, rng: &mut Rng, shape: Shape) -> (MPolynomial<T>, MPolynomial<T>) {
    let nv = ring.variables();
    match shape {
        Shape::Dense(dg, dc) => {
            let g = dense(ring, rng, dg, 256);
            (&g * &dense(ring, rng, dc, 256), &g * &dense(ring, rng, dc, 256))
        }
        Shape::Sparse(tg, tc, below) => {
            let g = sparse(ring, rng, tg, &vec![below; nv]);
            (&g * &sparse(ring, rng, tc, &vec![below; nv]), &g * &sparse(ring, rng, tc, &vec![below; nv]))
        }
        Shape::CoprimeSparse(ta, tb, below) => (sparse(ring, rng, ta, &vec![below; nv]), sparse(ring, rng, tb, &vec![below; nv])),
        Shape::CoprimeDense(d) => (dense(ring, rng, d, 256), dense(ring, rng, d, 256)),
    }
}

/// `full`: every pair, and the resultants, discriminants and factorisations; otherwise four
/// pairs.
fn domain<T: Co>(v: &mut Vec<TaskDef>, dom: &'static str, mk: fn(usize, Order) -> Ring<T>, full: bool) {
    let lex = (&Order::Lex, "lex");
    for (i, &(name, nv, shape, small)) in PAIRS.iter().enumerate() {
        if !full && ![0, 2, 5, 9].contains(&i) {
            continue;
        }
        let sympy = small && T::KIND == 0;
        case(v, "gcd", "gcd", dom, lex, mk, nv, name, move |key, ring, rng, o| {
            let (a, b) = pair(ring, rng, shape);
            t_gcd(key, ring, o, a, b, sympy)
        });
    }
    if !full {
        return;
    }
    // The same in the graded reverse lexicographic order, for two of the pairs.
    for &i in &[2usize, 6] {
        let (name, nv, shape, _) = PAIRS[i];
        case(v, "gcd", "gcd", dom, (&Order::GradedRevLex, "degrevlex"), mk, nv, name, move |key, ring, rng, o| {
            let (a, b) = pair(ring, rng, shape);
            t_gcd(key, ring, o, a, b, false)
        });
    }
    let name = "2 variables, dense, degree 8 (81, 81 terms), in the first variable";
    case(v, "gcd", "resultant", dom, lex, mk, 2, name, |key, ring, rng, o| {
        let (a, b) = (dense(ring, rng, &[8, 8], 256), dense(ring, rng, &[8, 8], 256));
        t_resultant(key, ring, o, a, b)
    });
    let name = "3 variables, sparse: 10 and 10 terms, exponents below 5, in the first variable";
    case(v, "gcd", "resultant", dom, lex, mk, 3, name, |key, ring, rng, o| {
        let (a, b) = (sparse(ring, rng, 10, &[5; 3]), sparse(ring, rng, 10, &[5; 3]));
        t_resultant(key, ring, o, a, b)
    });
    let name = "2 variables, dense, degree 6 (49 terms), in the first variable";
    case(v, "gcd", "discriminant", dom, lex, mk, 2, name, |key, ring, rng, o| t_discriminant(key, ring, o, dense(ring, rng, &[6, 6], 256)));
    let name = "3 variables, sparse: 8 terms, exponents below 5, in the first variable";
    case(v, "gcd", "discriminant", dom, lex, mk, 3, name, |key, ring, rng, o| t_discriminant(key, ring, o, sparse(ring, rng, 8, &[5; 3])));
    let name = "2 variables, dense: a·b^2·c^3 with a, b, c of degree 4 (25 terms each)";
    case(v, "gcd", "square_free", dom, lex, mk, 2, name, |key, ring, rng, o| {
        let f: Vec<_> = (0..3).map(|_| dense(ring, rng, &[4, 4], 256)).collect();
        t_square_free(key, ring, o, &(&f[0] * &f[1].pow(2)) * &f[2].pow(3))
    });
    let name = "3 variables, sparse: a·b^2·c^3 with a, b, c of 6 terms, exponents below 4";
    case(v, "gcd", "square_free", dom, lex, mk, 3, name, |key, ring, rng, o| {
        let f: Vec<_> = (0..3).map(|_| sparse(ring, rng, 6, &[4; 3])).collect();
        t_square_free(key, ring, o, &(&f[0] * &f[1].pow(2)) * &f[2].pow(3))
    });
}

pub fn add(v: &mut Vec<TaskDef>, _: &Opts) {
    domain(v, "Z", ring_z, true);
    domain(v, "GF(2^62-57)", ring_p62, true);
    domain(v, "Q", ring_q, false);
    domain(v, "GF(2^127-1), Residue", ring_p127, false);
}
