//! Group `arith`: products, divisions, powers, values and derivatives against FLINT's
//! `fmpz_mpoly`, `fmpq_mpoly`, `nmod_mpoly` and `fmpz_mod_mpoly`, and SymPy on a few of them.
//!
//! Every operand is made once from a seed (of the case's shape, so that the monomials are the
//! same in every domain and order) as a polynomial of ours, and given to FLINT and to SymPy
//! term by term. The results are compared term by term before anything is timed.
use crate::flint::{Ctx, Point, Poly};
use crate::polys::*;
use crate::tools::{self, Py};
use crate::{Kind, Opts, Rng, Task, TaskDef, each, flint, seed_of};
use a::math::mpoly::{MPolynomial, Order, Ring};
use std::cell::RefCell;
use std::rc::Rc;

/// FLINT's side of a task.
pub struct Fl<T: Co> {
    pub note: String,
    pub run: Box<dyn FnMut()>,
    /// The results of the last run, as polynomials of ours.
    pub outs: Box<dyn Fn() -> Vec<MPolynomial<T>>>,
    /// Whether the results are those of ours (not where FLINT does other work).
    pub compare: bool,
}

/// The task of `ours` with FLINT and SymPy, each compared with ours first. `outs` gives the
/// polynomials of a result of ours for the comparison.
#[allow(clippy::too_many_arguments)]
pub fn build<T: Co, R: 'static>(
    key: &str,
    ring: &Ring<T>,
    o: &Opts,
    op: &str,
    mut ours: impl FnMut() -> R + 'static,
    outs: impl Fn(&R) -> Vec<MPolynomial<T>>,
    fl: Option<Fl<T>>,
    py: Option<Py<T>>,
) -> Task {
    let mut t = Task::default();
    let mine = outs(&ours());
    if let Some(mut f) = fl {
        (f.run)();
        if !f.compare || (f.outs)() == mine {
            t.r(&flint::name(), &f.note, Kind::Proc(each(f.run)));
        } else {
            eprintln!("MISMATCH {key}: FLINT's result is not ours");
        }
    }
    if let Some(p) = py.filter(|_| o.sympy)
        && let Some(version) = tools::sympy()
    {
        let name = format!("SymPy {version}");
        let note = "pure Python; timed in a process of its own, not interleaved";
        match p.run(ring, o) {
            Ok((m, theirs)) => {
                let norm = |v: &[MPolynomial<T>]| v.iter().map(T::normal).collect::<Vec<_>>();
                if norm(&theirs) == norm(&mine) {
                    t.r(&name, note, Kind::Done(m));
                } else {
                    eprintln!("MISMATCH {key}: SymPy's result is not ours");
                }
            }
            Err(why) => t.r(&name, note, Kind::Failed(why)),
        }
    }
    t.ours(op, "", Kind::Proc(each(ours)));
    t
}

fn tag(key: &str) -> String {
    format!("{:016x}", seed_of(key))
}

type Shared<T> = Rc<MPolynomial<T>>;

pub fn t_mul<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, b: MPolynomial<T>, sympy: bool) -> Task {
    let (a, b): (Shared<T>, Shared<T>) = (Rc::new(a), Rc::new(b));
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let (fa, fb) = (Poly::from(&ctx, &a), Poly::from(&ctx, &b));
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl { note: String::new(), run: Box::new(move || out.borrow_mut().mul(&fa, &fb)), outs: Box::new(move || vec![o2.borrow().to(&r2)]), compare: true }
    });
    let py = sympy.then(|| Py { tag: tag(key), op: "mul", k: 0, ins: vec![(*a).clone(), (*b).clone()] });
    build(key, ring, o, "mul", move || &*a * &*b, |r| vec![r.clone()], fl, py)
}

pub fn t_div_exact<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, b: MPolynomial<T>, sympy: bool) -> Task {
    let (a, b): (Shared<T>, Shared<T>) = (Rc::new(a), Rc::new(b));
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let (fa, fb) = (Poly::from(&ctx, &a), Poly::from(&ctx, &b));
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(out.borrow_mut().divides(&fa, &fb))),
            outs: Box::new(move || vec![o2.borrow().to(&r2)]),
            compare: true,
        }
    });
    let py = sympy.then(|| Py { tag: tag(key), op: "div_exact", k: 0, ins: vec![(*a).clone(), (*b).clone()] });
    build(key, ring, o, "div_exact", move || a.div_exact(&b).expect("an exact division"), |r| vec![r.clone()], fl, py)
}

/// The division by one divisor or several; `same` says whether FLINT does the same work (not
/// over the integers when a divisor does not lead with 1 or -1).
pub fn t_div_rem<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, d: Vec<MPolynomial<T>>, same: bool) -> Task {
    let (a, d) = (Rc::new(a), Rc::new(d));
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let fd: Vec<Poly> = d.iter().map(|x| Poly::from(&ctx, x)).collect();
        let q = Rc::new(RefCell::new((0..d.len()).map(|_| Poly::zero(&ctx)).collect::<Vec<_>>()));
        let r = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (q2, r2, ring2) = (q.clone(), r.clone(), ring.clone());
        let one = fd.len() == 1;
        let note = if same {
            String::new()
        } else {
            "does less: no test that a leading coefficient divides (FLINT divides the coefficients with a remainder, ours takes a term only where the divisor's leading coefficient divides it); the results are other pairs and are not compared".into()
        };
        Fl {
            note,
            run: Box::new(move || {
                let mut q = q.borrow_mut();
                if one {
                    q[0].divrem(&mut r.borrow_mut(), &fa, &fd[0]);
                } else {
                    r.borrow_mut().divrem_ideal(&mut q, &fa, &fd);
                }
            }),
            outs: Box::new(move || {
                let mut v: Vec<_> = q2.borrow().iter().map(|x| x.to(&ring2)).collect();
                v.push(r2.borrow().to(&ring2));
                v
            }),
            compare: same,
        }
    });
    build(
        key,
        ring,
        o,
        "div_rem",
        move || {
            let by: Vec<&MPolynomial<T>> = d.iter().collect();
            a.div_rem(&by)
        },
        |(q, r)| {
            let mut v = q.clone();
            v.push(r.clone());
            v
        },
        fl,
        None,
    )
}

pub fn t_pow<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, k: u64, sympy: bool) -> Task {
    let a: Shared<T> = Rc::new(a);
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || assert!(out.borrow_mut().pow(&fa, k))),
            outs: Box::new(move || vec![o2.borrow().to(&r2)]),
            compare: true,
        }
    });
    let py = sympy.then(|| Py { tag: tag(key), op: "pow", k, ins: vec![(*a).clone()] });
    build(key, ring, o, "pow", move || a.pow(k), |r| vec![r.clone()], fl, py)
}

pub fn t_eval<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, at: Vec<T>) -> Task {
    let a: Shared<T> = Rc::new(a);
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let point = Rc::new(Point::new(&ctx, &at.iter().map(T::show).collect::<Vec<_>>()));
        let (p2, r2) = (point.clone(), ring.clone());
        Fl {
            note: String::new(),
            run: Box::new(move || point.eval(&fa)),
            outs: Box::new(move || vec![r2.constant(T::text(&r2, &p2.value()))]),
            compare: true,
        }
    });
    let r2 = ring.clone();
    build(key, ring, o, "eval", move || a.eval(&at), move |v| vec![r2.constant(v.clone())], fl, None)
}

pub fn t_derivative<T: Co>(key: &str, ring: &Ring<T>, o: &Opts, a: MPolynomial<T>, v: usize) -> Task {
    let a: Shared<T> = Rc::new(a);
    let fl = flint::have().then(|| {
        let ctx = Ctx::of(ring);
        let fa = Poly::from(&ctx, &a);
        let out = Rc::new(RefCell::new(Poly::zero(&ctx)));
        let (o2, r2) = (out.clone(), ring.clone());
        Fl { note: String::new(), run: Box::new(move || out.borrow_mut().derivative(&fa, v)), outs: Box::new(move || vec![o2.borrow().to(&r2)]), compare: true }
    });
    build(key, ring, o, "derivative", move || a.derivative(v), |r| vec![r.clone()], fl, None)
}

/// A case of a domain and an order: the ring is made, the generator seeded by the shape, and
/// `body` builds the task.
#[allow(clippy::too_many_arguments)]
pub fn case<T: Co>(
    v: &mut Vec<TaskDef>,
    group: &'static str,
    op: &str,
    dom: &str,
    (order, oname): (&Order, &str),
    mk: fn(usize, Order) -> Ring<T>,
    nv: usize,
    shape: &str,
    body: impl Fn(&str, &Ring<T>, &mut Rng, &Opts) -> Task + 'static,
) {
    let params = format!("{dom}; {oname}; {shape}");
    let key = format!("{group}|{op}|{params}");
    let (order, seed) = (order.clone(), seed_of(&format!("{op}|{shape}")));
    v.push(TaskDef::new(group, op, &params, move |o| {
        let ring = mk(nv, order.clone());
        body(&key, &ring, &mut Rng(seed), o)
    }));
}

/// The cases of one domain. `full`: the whole ladder and both orders (the integers and the
/// prime of 62 bits); otherwise the middle sizes in the graded reverse lexicographic order.
fn domain<T: Co>(v: &mut Vec<TaskDef>, dom: &'static str, mk: fn(usize, Order) -> Ring<T>, full: bool) {
    let integers = T::KIND == 0;
    let rationals = T::KIND == 1;
    let mut orders = vec![(Order::GradedRevLex, "degrevlex")];
    if full {
        orders.push((Order::Lex, "lex"));
    }
    for (order, oname) in &orders {
        let ord = (order, *oname);
        let main = *oname == "degrevlex";
        // Fateman's benchmark: f = (1 + x + y + z + t)^n, f·(f + 1).
        let ns: &[u64] = if full && main { &[4, 8, 12] } else { &[8] };
        for &n in ns {
            let terms = (n + 1) * (n + 2) * (n + 3) * (n + 4) / 24;
            let shape = format!("Fateman n={n}: (1+x+y+z+t)^{n} by itself plus 1, {terms} x {terms} terms");
            let sympy = integers && main && n <= 8;
            case(v, "arith", "mul", dom, ord, mk, 4, &shape, move |key, ring, _, o| {
                let f = one_plus_vars(ring).pow(n);
                let g = &f + &ring.one();
                t_mul(key, ring, o, f, g, sympy)
            });
        }
        // Sparse products, 4 variables, exponents below 1000; and below 2^20 in 3 variables.
        let sizes: &[usize] = if rationals { &[100, 300] } else if full && !main { &[1000] } else { &[100, 1000] };
        for &n in sizes {
            let shape = format!("sparse, 4 variables, exponents below 1000, {n} x {n} terms");
            let sympy = main && n == 100 && (integers || dom.contains("65521"));
            case(v, "arith", "mul", dom, ord, mk, 4, &shape, move |key, ring, rng, o| {
                let a = sparse(ring, rng, n, &[1000; 4]);
                let b = sparse(ring, rng, n, &[1000; 4]);
                t_mul(key, ring, o, a, b, sympy)
            });
        }
        if full {
            let shape = "sparse, 3 variables, exponents below 2^20, 1000 x 1000 terms";
            case(v, "arith", "mul", dom, ord, mk, 3, shape, |key, ring, rng, o| {
                let a = sparse(ring, rng, 1000, &[1 << 20; 3]);
                let b = sparse(ring, rng, 1000, &[1 << 20; 3]);
                t_mul(key, ring, o, a, b, false)
            });
        }
        // Dense, 3 variables of degree 12.
        if main || full {
            let shape = "dense, 3 variables of degree 12, 2197 x 2197 terms";
            case(v, "arith", "mul", dom, ord, mk, 3, shape, |key, ring, rng, o| {
                let a = dense(ring, rng, &[12; 3], 256);
                let b = dense(ring, rng, &[12; 3], 256);
                t_mul(key, ring, o, a, b, false)
            });
        }
        // Exact divisions of the products above by a factor.
        if main || full {
            let shape = "Fateman n=8: the product of 4845 terms by (1+x+y+z+t)^8";
            case(v, "arith", "div_exact", dom, ord, mk, 4, shape, |key, ring, _, o| {
                let f = one_plus_vars(ring).pow(8);
                let p = &f * &(&f + &ring.one());
                t_div_exact(key, ring, o, p, f, false)
            });
        }
        let sizes: &[usize] = if full && main { &[100, 1000] } else { &[100] };
        for &n in sizes {
            let shape = format!("sparse, 4 variables, exponents below 1000: the product of {n} x {n} terms by a factor");
            let sympy = integers && main && n == 100;
            case(v, "arith", "div_exact", dom, ord, mk, 4, &shape, move |key, ring, rng, o| {
                let a = sparse(ring, rng, n, &[1000; 4]);
                let b = sparse(ring, rng, n, &[1000; 4]);
                t_div_exact(key, ring, o, &a * &b, a, sympy)
            });
        }
        // Divisions with a remainder: 3 variables, a dividend of degree 10 in each, divisors of
        // 20 terms. Over the integers the divisors lead with 1, so that FLINT's division (which
        // divides the coefficients with a remainder) is the same as ours.
        for divisors in [1usize, 3] {
            let shape = format!(
                "3 variables, a dense dividend of degree 10 (1331 terms) by {divisors} divisor{} of 20 terms, degree 4, leading coefficient 1",
                if divisors == 1 { "" } else { "s" }
            );
            case(v, "arith", "div_rem", dom, ord, mk, 3, &shape, move |key, ring, rng, o| {
                let a = dense(ring, rng, &[10; 3], 256);
                let d: Vec<_> = (0..divisors).map(|_| lead_one(&sparse(ring, rng, 20, &[5; 3]))).collect();
                t_div_rem(key, ring, o, a, d, true)
            });
        }
        if integers && main {
            let shape = "3 variables, a dense dividend of degree 10 (1331 terms) by 1 divisor of 20 terms, degree 4, any leading coefficient";
            case(v, "arith", "div_rem", dom, ord, mk, 3, shape, |key, ring, rng, o| {
                let a = dense(ring, rng, &[10; 3], 256);
                let d = vec![sparse(ring, rng, 20, &[5; 3])];
                t_div_rem(key, ring, o, a, d, false)
            });
        }
        // Powers.
        if main || full {
            let ks: &[u64] = if full && main { &[16, 30] } else { &[16] };
            for &k in ks {
                let terms = (k + 1) * (k + 2) * (k + 3) * (k + 4) / 24;
                let shape = format!("(1+x+y+z+t)^{k}: {terms} terms");
                let sympy = integers && main && k == 16;
                case(v, "arith", "pow", dom, ord, mk, 4, &shape, move |key, ring, _, o| {
                    t_pow(key, ring, o, one_plus_vars(ring), k, sympy)
                });
            }
            let shape = "sparse, 4 variables, exponents below 1000: 6 terms to the power 10 (3003 terms)";
            case(v, "arith", "pow", dom, ord, mk, 4, shape, |key, ring, rng, o| {
                let a = sparse(ring, rng, 6, &[1000; 4]);
                t_pow(key, ring, o, a, 10, false)
            });
        }
        // Values and derivatives of a sparse polynomial of 10000 terms.
        if main || full {
            let shape = "sparse, 4 variables, exponents below 100, 10000 terms, at small integers";
            case(v, "arith", "eval", dom, ord, mk, 4, shape, |key, ring, rng, o| {
                let a = sparse(ring, rng, 10000, &[100; 4]);
                let at: Vec<T> = ["3", "-2", "5", "7"].iter().map(|s| T::text(ring, s)).collect();
                t_eval(key, ring, o, a, at)
            });
            let shape = "sparse, 4 variables, exponents below 100, 10000 terms, in the first variable";
            case(v, "arith", "derivative", dom, ord, mk, 4, shape, |key, ring, rng, o| {
                let a = sparse(ring, rng, 10000, &[100; 4]);
                t_derivative(key, ring, o, a, 0)
            });
        }
    }
}

pub fn add(v: &mut Vec<TaskDef>, _: &Opts) {
    domain(v, "Z", ring_z, true);
    domain(v, "Q", ring_q, false);
    domain(v, "GF(2^62-57)", ring_p62, true);
    domain(v, "GF(65521)", ring_p16, false);
    domain(v, "GF(2^127-1), Residue", ring_p127, false);
}
