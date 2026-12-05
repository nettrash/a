//! Group `groebner`: reduced Gröbner bases of the Katsura, cyclic, eco and noon systems against
//! msolve (`-t 1 -g 2`), Singular (`std` with `option(redSB)`; over the rationals `modStd` of
//! modstd.lib too) and SymPy, in the graded reverse lexicographic order modulo 65521 and
//! 2147483647 and over the rationals, and in the lexicographic order for small ones (Singular's
//! `lp`; msolve has no such order). `groebner_basis` and the plain `GroebnerBasis::buchberger`
//! are two operations of one task, against the same samples of the references.
//!
//! Before anything is timed each tool's basis is compared with ours: brought to leading
//! coefficients 1 and compared term by term where the tool's text is at most 4 MB, by the
//! number of elements and the leading monomials otherwise. A tool whose basis differs gets no
//! row (the log says MISMATCH). How each tool is timed is in tools.rs and in its rows' notes.
use crate::polys::*;
use crate::tools::{self, Py, SingularCmd, System};
use crate::{Imp, Kind, Opts, Task, TaskDef, each, in_child, seed_of};
use a::math::mpoly::{Field, GroebnerBasis, MPolynomial, Order, Ring, groebner_basis};
use a::math::numbers::Number;
use std::cell::RefCell;
use std::collections::HashMap;

type Z = MPolynomial<Number>;

fn sum(ring: &Ring<Number>, items: impl IntoIterator<Item = Z>) -> Z {
    items.into_iter().fold(ring.zero(), |s, x| &s + &x)
}

fn int(ring: &Ring<Number>, c: i64) -> Z {
    ring.integer(&Number::from(c))
}

/// Katsura-n, in `n + 1` variables.
pub fn katsura(n: usize) -> Vec<Z> {
    let ring = ring_z(n + 1, Order::GradedRevLex);
    let x: Vec<Z> = (0..=n).map(|i| ring.var(i)).collect();
    let n = n as i64;
    let mut out = Vec::new();
    for m in 0..n {
        let s = sum(&ring, (-n..=n).filter(|l| (m - l).abs() <= n).map(|l| &x[l.unsigned_abs() as usize] * &x[(m - l).unsigned_abs() as usize]));
        out.push(&s - &x[m as usize]);
    }
    let s = sum(&ring, (1..=n as usize).map(|i| x[i].scale(&Number::from(2))));
    out.push(&(&x[0] + &s) - &ring.one());
    out
}

/// Cyclic-n.
pub fn cyclic(n: usize) -> Vec<Z> {
    let ring = ring_z(n, Order::GradedRevLex);
    let x: Vec<Z> = (0..n).map(|i| ring.var(i)).collect();
    let mut out = Vec::new();
    for k in 1..=n {
        let starts = if k < n { n } else { 1 };
        out.push(sum(&ring, (0..starts).map(|i| (0..k).fold(ring.one(), |t, j| &t * &x[(i + j) % n]))));
    }
    out[n - 1] = &out[n - 1] - &ring.one();
    out
}

/// Eco-n.
pub fn eco(n: usize) -> Vec<Z> {
    let ring = ring_z(n, Order::GradedRevLex);
    let x: Vec<Z> = (0..n).map(|i| ring.var(i)).collect();
    let mut out = Vec::new();
    for k in 1..n {
        let s = sum(&ring, std::iter::once(x[k - 1].clone()).chain((1..n - k).map(|i| &x[i - 1] * &x[i + k - 1])));
        out.push(&(&s * &x[n - 1]) - &int(&ring, k as i64));
    }
    out.push(&sum(&ring, x[..n - 1].iter().cloned()) + &ring.one());
    out
}

/// Noon-n.
pub fn noon(n: usize) -> Vec<Z> {
    let ring = ring_z(n, Order::GradedRevLex);
    let x: Vec<Z> = (0..n).map(|i| ring.var(i)).collect();
    (0..n)
        .map(|i| {
            let s = sum(&ring, (0..n).filter(|&j| j != i).map(|j| &x[j] * &x[j]));
            &(&(&x[i] * &s).scale(&Number::from(10)) - &x[i].scale(&Number::from(11))) + &int(&ring, 10)
        })
        .collect()
}

pub fn family(name: &str, n: usize) -> Vec<Z> {
    match name {
        "Katsura" => katsura(n),
        "Cyclic" => cyclic(n),
        "Eco" => eco(n),
        "Noon" => noon(n),
        _ => panic!("no family {name}"),
    }
}

/// The text of a tool's bases above which they are compared by the leading monomials alone.
const FULL: usize = 4 << 20;

/// Whether the tool's basis is ours; how it was compared.
pub(crate) fn verify<T: Co + Field>(ours: &GroebnerBasis<T>, polys: &[String]) -> Result<&'static str, String> {
    let ring = ours.ring();
    if polys.len() != ours.len() {
        return Err(format!("{} elements, ours {}", polys.len(), ours.len()));
    }
    let mut mine = ours.leading_monomials();
    mine.sort();
    if polys.iter().map(String::len).sum::<usize>() <= FULL {
        let mut theirs = Vec::new();
        for p in polys {
            theirs.push(T::normal(&parse_poly(ring, p)?));
        }
        theirs.sort_by_key(|p| p.leading_exponents());
        let mut own: Vec<_> = ours.polynomials().to_vec();
        own.sort_by_key(|p| p.leading_exponents());
        if theirs != own {
            let lead: Vec<_> = theirs.iter().filter_map(|p| p.leading_exponents()).collect();
            return Err(if lead == mine { "the leading monomials are ours, the elements are not".into() } else { "other leading monomials".into() });
        }
        Ok("basis the same as ours term by term")
    } else {
        let mut lead = Vec::new();
        for p in polys {
            lead.push(parse_terms(p, ring.variables(), 1)?.pop().ok_or("an empty element")?.1);
        }
        lead.sort();
        if lead != mine {
            return Err("other leading monomials".into());
        }
        Ok("basis compared with ours by the number of elements and the leading monomials")
    }
}

thread_local! {
    static FLOOR: RefCell<HashMap<u64, Result<f64, String>>> = RefCell::new(HashMap::new());
}

/// The time of an empty run of msolve for a characteristic, measured once.
fn floor(exe: &std::path::Path, characteristic: u64) -> Result<f64, String> {
    FLOOR.with(|f| f.borrow_mut().entry(characteristic).or_insert_with(|| tools::msolve_floor(exe, characteristic, &["-g", "2"])).clone())
}

/// What a case is: the family and its size, the field, the order, and which of the slow
/// implementations are tried on it.
#[derive(Clone)]
struct Case {
    family: &'static str,
    n: usize,
    lex: bool,
    /// The plain Buchberger's algorithm of ours too.
    plain: bool,
    sympy: bool,
}

pub(crate) fn reference<T: Co + Field>(
    key: &str,
    ours: Option<&GroebnerBasis<T>>,
    t: &mut Task,
    name: &str,
    note: String,
    first: Result<Vec<String>, String>,
    kind: impl FnOnce() -> Kind,
) {
    match first {
        Err(why) => t.r(name, &note, Kind::Failed(why)),
        Ok(polys) => match ours.map(|g| verify(g, &polys)) {
            Some(Err(why)) => eprintln!("MISMATCH {key}: {name}: {why}"),
            Some(Ok(how)) => t.r(name, &format!("{note}; {how}"), kind()),
            None => t.r(name, &format!("{note}; basis not compared (ours gave none)"), kind()),
        },
    }
}

fn make<T: Co + Field>(key: &str, c: &Case, characteristic: u64, mk: fn(usize, Order) -> Ring<T>, o: &Opts) -> Task {
    let system = family(c.family, c.n);
    let nv = system[0].ring().variables();
    let ring = mk(nv, if c.lex { Order::Lex } else { Order::GradedRevLex });
    let gens: Vec<MPolynomial<T>> = system.iter().map(|p| p.reduce_into(&ring)).collect();
    let sys = System { tag: format!("{:016x}", seed_of(key)), nv, characteristic, polys: system.iter().map(text_of).collect() };
    let mut t = Task::default();

    // Ours, each in a child first: a basis that does not come in time is not waited for.
    let ours = in_child(o.timeout, || {
        groebner_basis(&ring, &gens);
    })
    .then(|| groebner_basis(&ring, &gens));
    {
        let (ring, gens) = (ring.clone(), gens.clone());
        let kind = match &ours {
            Some(_) => Kind::Proc(each(move || groebner_basis(&ring, &gens))),
            None => Kind::Failed(format!("one run takes more than {} s", o.timeout)),
        };
        t.ours.push(Imp { name: "groebner_basis".into(), note: String::new(), kind, sure: true });
    }
    if c.plain {
        let (ring, gens) = (ring.clone(), gens.clone());
        let note = "ours by the plain method, GroebnerBasis::buchberger";
        let kind = if !in_child(o.plain_timeout, || {
            GroebnerBasis::buchberger(&ring, &gens);
        }) {
            Some(Kind::Failed(format!("one run takes more than {} s", o.plain_timeout)))
        } else if ours.as_ref().is_some_and(|g| *g != GroebnerBasis::buchberger(&ring, &gens)) {
            eprintln!("MISMATCH {key}: GroebnerBasis::buchberger is not groebner_basis");
            None
        } else {
            Some(Kind::Proc(each(move || GroebnerBasis::buchberger(&ring, &gens))))
        };
        if let Some(kind) = kind {
            t.ours.push(Imp { name: "buchberger".into(), note: note.into(), kind, sure: true });
        }
    }

    // msolve: the graded reverse lexicographic order only.
    if let Some(exe) = tools::msolve().filter(|_| !c.lex) {
        let name = tools::versioned("msolve");
        match floor(&exe, characteristic) {
            Err(why) => t.r(&name, "", Kind::Failed(why)),
            Ok(fl) => {
                let mut note = format!(
                    "msolve -t 1 -g 2: the elapsed time of its process less the {:.1} ms of an empty run, reading the system and writing the basis included",
                    fl / 1.0e6
                );
                if characteristic == 0 {
                    note = format!("does less: its rational basis is lifted from bases modulo primes and is not proved (ours is); {note}");
                }
                // above the empty run by a fifth of it at least, or there is no figure
                let above = move |ns: f64| {
                    if ns - fl < 0.2 * fl {
                        return Err(format!("its process takes no more than an empty run ({:.1} ms) and a fifth", fl / 1.0e6));
                    }
                    Ok(ns - fl)
                };
                let first = tools::msolve_run(&exe, &sys, &["-g", "2"], true, o.timeout);
                let first = first.and_then(|r| Ok((above(r.0)?, r.1)));
                let t1 = first.as_ref().map(|r| r.0).unwrap_or(0.0);
                let (sys, secs) = (sys.clone(), o.timeout);
                reference(key, ours.as_ref(), &mut t, &name, note, first.map(|r| r.1), move || {
                    Kind::Ext(t1, Box::new(move || above(tools::msolve_run(&exe, &sys, &["-g", "2"], false, secs)?.0)))
                });
            }
        }
    }

    // Singular: std, and modStd over the rationals.
    if let Some(exe) = tools::singular() {
        let order = if c.lex { "lp" } else { "dp" };
        let mut cmds = vec![SingularCmd::Std];
        if characteristic == 0 {
            cmds.push(SingularCmd::ModStd);
        }
        for cmd in cmds {
            let name = match cmd {
                SingularCmd::Std => tools::versioned("Singular"),
                _ => format!("{} modStd", tools::versioned("Singular")),
            };
            let first = tools::singular_run(&exe, &sys, order, cmd, 0, true, o.timeout);
            let reps = first.as_ref().map(|r| r.1).unwrap_or(1);
            let t1 = first.as_ref().map(|r| r.0).unwrap_or(0.0);
            let mut note = format!("its own timer (rtimer, 1 ms) around {reps} computation{} in one process", if reps == 1 { "" } else { "s" });
            note = match cmd {
                SingularCmd::Std => format!("std with option(redSB), ring order {order}; {note}"),
                _ => format!(
                    "does less: modStd (modstd.lib) verifies only that its result is a standard basis that contains the ideal; for generators that are not homogeneous, as here, that is the ideal's basis with high probability, not a proof (its documentation); its primes run in parallel processes on all cores (it does not end with --cpus=1); {note}"
                ),
            };
            let (exe, sys, secs) = (exe.clone(), sys.clone(), o.timeout);
            reference(key, ours.as_ref(), &mut t, &name, note, first.map(|r| r.2), move || {
                Kind::Ext(t1, Box::new(move || Ok(tools::singular_run(&exe, &sys, order, cmd, reps, false, secs)?.0)))
            });
        }
    }

    // SymPy on the small ones.
    if c.sympy
        && o.sympy
        && let Some(version) = tools::sympy()
    {
        let name = format!("SymPy {version}");
        let note = "pure Python (sympy.polys.groebnertools.groebner on ring elements, Buchberger's algorithm); timed in a process of its own, not interleaved".to_string();
        let py = Py { tag: sys.tag.clone(), op: "groebner", k: 0, ins: gens.clone() };
        match py.run(&ring, o) {
            Err(why) => t.r(&name, &note, Kind::Failed(why)),
            Ok((m, polys)) => {
                let texts: Vec<String> = polys.iter().map(text_of).collect();
                reference(key, ours.as_ref(), &mut t, &name, note, Ok(texts), || Kind::Done(m));
            }
        }
    }
    t
}

fn field<T: Co + Field>(
    v: &mut Vec<TaskDef>,
    dom: &'static str,
    characteristic: u64,
    mk: fn(usize, Order) -> Ring<T>,
    cases: &[(&'static str, usize, bool, bool, bool)],
) {
    for &(family, n, lex, plain, sympy) in cases {
        let c = Case { family, n, lex, plain, sympy };
        let nv = if family == "Katsura" { n + 1 } else { n };
        let params = format!("{dom}; {}; {family}-{n} ({nv} variables)", if lex { "lex" } else { "degrevlex" });
        let key = format!("groebner|groebner_basis|{params}");
        let mut d = TaskDef::new("groebner", "groebner_basis", &params, move |o| make(&key, &c, characteristic, mk, o));
        if plain {
            d.ops.push("buchberger".into());
        }
        v.push(d);
    }
}

const Y: bool = true;
const N: bool = false;

/// The ladder of a family: `(n, plain, sympy)` for each size.
type Ladder = &'static [(usize, bool, bool)];

fn ladders(v: &mut Vec<(&'static str, usize, bool, bool, bool)>, lex: bool, list: &[(&'static str, Ladder)]) {
    for (family, sizes) in list {
        for &(n, plain, sympy) in *sizes {
            v.push((family, n, lex, plain, sympy));
        }
    }
}

pub fn add(v: &mut Vec<TaskDef>, o: &Opts) {
    // (n, the plain Buchberger too, SymPy too). The default sizes take ours at most about a
    // second; --long adds those of seconds, on which Singular takes up to a minute.
    // Modulo 65521: the whole ladder.
    let mut c = Vec::new();
    ladders(&mut c, false, &[
        ("Katsura", &[(5, Y, Y), (6, Y, N), (7, Y, N), (8, N, N), (9, N, N)]),
        ("Cyclic", &[(5, Y, Y), (6, Y, N), (7, N, N)]),
        ("Eco", &[(6, Y, Y), (7, Y, N), (8, Y, N), (9, N, N), (10, N, N)]),
        ("Noon", &[(4, Y, Y), (5, Y, N), (6, Y, N), (7, N, N), (8, N, N)]),
    ]);
    if o.long {
        ladders(&mut c, false, &[("Katsura", &[(10, N, N), (11, N, N)]), ("Cyclic", &[(8, N, N)]), ("Eco", &[(11, N, N), (12, N, N)])]);
    }
    // The plain method ends in time on the smallest only; Cyclic-5 is kept to show it.
    ladders(&mut c, true, &[
        ("Katsura", &[(3, Y, Y), (4, N, Y), (5, N, N)]),
        ("Cyclic", &[(4, Y, Y), (5, Y, Y), (6, N, N)]),
        ("Eco", &[(5, Y, N), (6, N, N), (7, N, N)]),
        ("Noon", &[(3, Y, Y), (4, N, N), (5, N, N)]),
    ]);
    field(v, "GF(65521)", P16, ring_p16, &c);
    // Modulo 2147483647: without the top of each ladder.
    let mut c = Vec::new();
    ladders(&mut c, false, &[
        ("Katsura", &[(6, N, N), (7, N, N), (8, N, N)]),
        ("Cyclic", &[(5, N, Y), (6, N, N), (7, N, N)]),
        ("Eco", &[(7, N, N), (8, N, N), (9, N, N)]),
        ("Noon", &[(5, N, N), (6, N, N), (7, N, N)]),
    ]);
    if o.long {
        ladders(&mut c, false, &[("Katsura", &[(9, N, N), (10, N, N)]), ("Cyclic", &[(8, N, N)]), ("Eco", &[(10, N, N), (11, N, N)]), ("Noon", &[(8, N, N)])]);
    }
    field(v, "GF(2147483647)", P31, ring_p31, &c);
    // Over the rationals.
    let mut c = Vec::new();
    ladders(&mut c, false, &[
        ("Katsura", &[(4, Y, Y), (5, Y, N), (6, Y, N), (7, N, N)]),
        ("Cyclic", &[(5, Y, Y), (6, Y, N)]),
        ("Eco", &[(6, Y, Y), (7, Y, N), (8, N, N), (9, N, N)]),
        ("Noon", &[(4, Y, Y), (5, Y, N), (6, N, N)]),
    ]);
    if o.long {
        ladders(&mut c, false, &[("Katsura", &[(8, N, N)]), ("Cyclic", &[(7, N, N)]), ("Eco", &[(10, N, N)]), ("Noon", &[(7, N, N)])]);
    }
    ladders(&mut c, true, &[
        ("Katsura", &[(3, Y, Y), (4, N, N)]),
        ("Cyclic", &[(4, Y, Y), (5, N, N)]),
        ("Eco", &[(5, Y, N), (6, N, N)]),
        ("Noon", &[(3, N, Y), (4, N, N)]),
    ]);
    field(v, "Q", 0, ring_q, &c);
}
