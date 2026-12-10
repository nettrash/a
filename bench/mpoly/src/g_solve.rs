//! Group `solve`: the change of a graded basis to the lexicographic one, and the solving of
//! systems with finitely many solutions over the rationals, on the Katsura, cyclic, eco and
//! noon systems.
//!
//! * `to_lex`: `GroebnerBasis::to_lex` (which is `convert` to the lexicographic order) against
//!   Singular's `fglm`, over the rationals and modulo 65521. Both start from the reduced graded
//!   reverse lexicographic basis, which each makes outside its timer (Singular by `std`), and
//!   Singular's time is that of its own timer. Its lexicographic basis is compared with ours
//!   term by term first.
//! * `solve`: the rational parametrisation, from the generators (`solve`) and from the graded
//!   basis (`GroebnerBasis::solve`, the operation `solve_from_basis`), against `msolve -P 2`,
//!   which starts from the generators: the elapsed time of its process less that of an empty
//!   run. msolve's result is not proved, ours is: its rows say "does less".
//! * `solve_real`: `solve` and `real_solutions(64)` after it, and `real_solutions(64)` alone
//!   from a parametrisation that is there (the operation `real_solutions`), against
//!   `msolve -p 64`, the real solutions from the generators, timed the same way.
//!
//! Before msolve is timed its answer is compared with ours: the number of the solutions (the
//! degree of its eliminating polynomial), that polynomial with ours up to a constant where it
//! took the linear form that ours took, and the number of the real solutions.
use crate::g_groebner::{family, reference};
use crate::polys::*;
use crate::tools::{self, SingularCmd, System};
use crate::{Imp, Kind, Opts, Task, TaskDef, each, in_child, seed_of};
use a::math::mpoly::{Field, MPolynomial, Order, Ring, ZeroDimensional, groebner_basis, solve};
use a::math::numbers::Number;
use a::math::poly::Polynomial;
use a::math::rational::Rational;
use std::cell::RefCell;
use std::collections::HashMap;

/// What msolve writes: lists of lists, and numbers and names.
enum V {
    L(Vec<V>),
    A(String),
}

impl V {
    fn list(&self) -> Result<&[V], String> {
        match self {
            V::L(v) => Ok(v),
            V::A(a) => Err(format!("msolve: a list was expected at {a}")),
        }
    }
    fn at(&self, i: usize) -> Result<&V, String> {
        self.list()?.get(i).ok_or_else(|| "msolve: a list is too short".to_string())
    }
    fn atom(&self) -> Result<&str, String> {
        match self {
            V::A(a) => Ok(a),
            V::L(_) => Err("msolve: a number was expected".into()),
        }
    }
}

fn parse(text: &str) -> Result<V, String> {
    fn value(s: &[u8], at: &mut usize) -> Result<V, String> {
        while *at < s.len() && s[*at].is_ascii_whitespace() {
            *at += 1;
        }
        if *at < s.len() && s[*at] == b'[' {
            *at += 1;
            let mut v = Vec::new();
            loop {
                while *at < s.len() && (s[*at].is_ascii_whitespace() || s[*at] == b',') {
                    *at += 1;
                }
                if *at >= s.len() {
                    return Err("msolve: a list does not end".into());
                }
                if s[*at] == b']' {
                    *at += 1;
                    return Ok(V::L(v));
                }
                v.push(value(s, at)?);
            }
        }
        let from = *at;
        while *at < s.len() && !matches!(s[*at], b',' | b']' | b'[') {
            *at += 1;
        }
        Ok(V::A(String::from_utf8_lossy(&s[from..*at]).trim().trim_matches('\'').to_string()))
    }
    let body: String = text.lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join(" ");
    value(body.trim().trim_end_matches(':').as_bytes(), &mut 0)
}

/// The parametrisation of msolve against ours: how they were compared.
fn same_parametrisation(text: &str, ours: &ZeroDimensional, nv: usize) -> Result<String, String> {
    let top = parse(text)?;
    if top.at(0)?.atom()? != "0" {
        return Err(format!("msolve: dimension {}", top.at(0)?.atom()?));
    }
    let p = top.at(1)?;
    let (vars, form) = (p.at(3)?.list()?, p.at(4)?.list()?);
    let w = p.at(5)?.at(1)?.at(0)?.at(1)?.list()?;
    let count = w.len().saturating_sub(1);
    if count != ours.count() {
        return Err(format!("the polynomial of msolve has the degree {count}, ours {} solutions", ours.count()));
    }
    // The same form: the same variables, each with the coefficient of ours.
    let mine = ours.parametrisation().form();
    let mut same = vars.len() == nv && form.len() == nv;
    if same {
        for (v, c) in vars.iter().zip(form) {
            let i = names(nv).iter().position(|n| Ok(n.as_str()) == v.atom());
            same &= i.is_some_and(|i| Ok(mine[i].to_string().as_str()) == c.atom());
        }
    }
    if !same {
        return Ok(format!("{count} solutions as ours; msolve took another linear form, its polynomial is not compared"));
    }
    let mut coeffs = Vec::new();
    for c in w {
        let c: Number = c.atom()?.parse().map_err(|_| "msolve: not an integer".to_string())?;
        coeffs.push(Rational::from_integer(c));
    }
    if Polynomial::new(coeffs).to_monic() != ours.parametrisation().polynomial().to_monic() {
        return Err("the same linear form, another polynomial".into());
    }
    Ok(format!("{count} solutions and the polynomial of the same linear form as ours"))
}

/// The real solutions of msolve against ours.
fn same_real(text: &str, ours: &ZeroDimensional) -> Result<String, String> {
    let top = parse(text)?;
    if top.at(0)?.atom()? != "0" {
        return Err(format!("msolve: dimension {}", top.at(0)?.atom()?));
    }
    let boxes = top.list()?.last().ok_or("msolve: nothing")?.at(1)?.list()?.len();
    if boxes != ours.count_real() {
        return Err(format!("{boxes} real solutions, ours {}", ours.count_real()));
    }
    Ok(format!("{boxes} real solutions as ours (the boxes are not compared)"))
}

thread_local! {
    static FLOOR: RefCell<HashMap<String, Result<f64, String>>> = RefCell::new(HashMap::new());
}

/// The time of an empty run of msolve with the arguments, measured once.
fn floor(exe: &std::path::Path, args: &[&str]) -> Result<f64, String> {
    FLOOR.with(|f| f.borrow_mut().entry(args.join(" ")).or_insert_with(|| tools::msolve_floor(exe, 0, args)).clone())
}

fn system_of<T: Co>(key: &str, name: &str, n: usize, characteristic: u64, mk: fn(usize, Order) -> Ring<T>) -> (Ring<T>, Vec<MPolynomial<T>>, System) {
    let system = family(name, n);
    let nv = system[0].ring().variables();
    let ring = mk(nv, Order::GradedRevLex);
    let gens = system.iter().map(|p| p.reduce_into(&ring)).collect();
    let sys = System { tag: format!("{:016x}", seed_of(key)), nv, characteristic, polys: system.iter().map(text_of).collect() };
    (ring, gens, sys)
}

fn late(what: &str, secs: u64) -> Kind {
    Kind::Failed(format!("{what} takes more than {secs} s"))
}

fn make_lex<T: Co + Field>(key: &str, name: &str, n: usize, characteristic: u64, mk: fn(usize, Order) -> Ring<T>, o: &Opts) -> Task {
    let (ring, gens, sys) = system_of(key, name, n, characteristic, mk);
    let mut t = Task::default();
    let secs = o.timeout;
    // Ours, each step in a child first: what does not come in time is not waited for.
    let basis = in_child(secs, || {
        groebner_basis(&ring, &gens);
    })
    .then(|| groebner_basis(&ring, &gens));
    let mut lex = None;
    let kind = match &basis {
        None => late("the graded basis", secs),
        Some(b) => {
            if !in_child(secs, || {
                b.to_lex();
            }) {
                late("one run", secs)
            } else {
                match b.to_lex() {
                    None => Kind::Failed("the ideal has infinitely many zeros".into()),
                    Some(l) => {
                        lex = Some(l);
                        let b = b.clone();
                        Kind::Proc(each(move || b.to_lex()))
                    }
                }
            }
        }
    };
    let note = "from the reduced graded reverse lexicographic basis, made outside the timer";
    t.ours.push(Imp { name: "to_lex".into(), note: note.into(), kind, sure: true });
    if let Some(exe) = tools::singular() {
        let first = tools::singular_run(&exe, &sys, "lp", SingularCmd::Fglm, 0, true, secs);
        let reps = first.as_ref().map(|r| r.1).unwrap_or(1);
        let t1 = first.as_ref().map(|r| r.0).unwrap_or(0.0);
        let note = format!(
            "fglm from its dp basis (std with option(redSB), outside the timer) into the lp ring; its own timer (rtimer, 1 ms) around {reps} computation{} in one process",
            if reps == 1 { "" } else { "s" }
        );
        reference(key, lex.as_ref(), &mut t, &tools::versioned("Singular"), note, first.map(|r| r.2), move || {
            Kind::Ext(t1, Box::new(move || Ok(tools::singular_run(&exe, &sys, "lp", SingularCmd::Fglm, reps, false, secs)?.0)))
        });
    }
    t
}

/// msolve with `args` as a reference of the task: its first run is compared by `same`.
fn msolve_reference(key: &str, t: &mut Task, sys: &System, args: &'static [&'static str], what: &str, secs: u64, same: impl FnOnce(&str) -> Option<Result<String, String>>) {
    let Some(exe) = tools::msolve() else { return };
    let name = tools::versioned("msolve");
    let fl = match floor(&exe, args) {
        Ok(fl) => fl,
        Err(why) => return t.r(&name, "", Kind::Failed(why)),
    };
    let note = format!(
        "does less: {what} from the generators, lifted from images modulo primes and not proved (ours is proved); msolve -t 1 {}: the elapsed time of its process less the {:.1} ms of an empty run, reading the system and writing the answer included",
        args.join(" "),
        fl / 1.0e6
    );
    let above = move |ns: f64| {
        if ns - fl < 0.2 * fl {
            return Err(format!("its process takes no more than an empty run ({:.1} ms) and a fifth", fl / 1.0e6));
        }
        Ok(ns - fl)
    };
    let first = tools::msolve_run(&exe, sys, args, false, secs).and_then(|r| Ok((r.0, tools::msolve_text(sys)?)));
    match first {
        Err(why) => t.r(&name, &note, Kind::Failed(why)),
        Ok((ns, text)) => {
            let note = match same(&text) {
                Some(Err(why)) => return eprintln!("MISMATCH {key}: {name}: {why}"),
                Some(Ok(how)) => format!("{note}; {how}"),
                None => format!("{note}; answer not compared (ours gave none)"),
            };
            let sys = sys.clone();
            let kind = match above(ns) {
                Ok(t1) => Kind::Ext(t1, Box::new(move || above(tools::msolve_run(&exe, &sys, args, false, secs)?.0))),
                Err(why) => Kind::Failed(why),
            };
            t.r(&name, &note, kind);
        }
    }
}

fn make_solve(key: &str, name: &str, n: usize, real: bool, o: &Opts) -> Task {
    let (ring, gens, sys) = system_of(key, name, n, 0, ring_q);
    let nv = ring.variables();
    let mut t = Task::default();
    let secs = o.timeout;
    let whole = move |ring: &Ring<Rational>, gens: &[MPolynomial<Rational>]| {
        let found = solve(ring, gens).finite();
        if real && let Some(z) = &found {
            std::hint::black_box(z.real_solutions(64));
        }
        found
    };
    let found = in_child(secs, || {
        whole(&ring, &gens);
    })
    .then(|| whole(&ring, &gens));
    let (first, second) = if real { ("solve_real", "real_solutions") } else { ("solve", "solve_from_basis") };
    let first_note = if real {
        "from the generators: solve (the graded basis, the parametrisation and its proof) and real_solutions(64), boxes that are certain"
    } else {
        "from the generators: the graded basis, the parametrisation and its proof"
    };
    match &found {
        None => t.ours.push(Imp { name: first.into(), note: first_note.into(), kind: late("one run", secs), sure: true }),
        Some(None) => t.ours.push(Imp { name: first.into(), note: first_note.into(), kind: Kind::Failed("not finitely many solutions".into()), sure: true }),
        Some(Some(z)) => {
            let (r, g) = (ring.clone(), gens.clone());
            t.ours.push(Imp { name: first.into(), note: first_note.into(), kind: Kind::Proc(each(move || whole(&r, &g))), sure: true });
            let (note, kind) = if real {
                let z = z.clone();
                (
                    "ours for the real solutions alone, real_solutions(64) of a parametrisation that is there; the reference's time is its whole run from the generators",
                    Kind::Proc(each(move || z.real_solutions(64))),
                )
            } else {
                let basis = groebner_basis(&ring, &gens);
                (
                    "ours from the reduced graded reverse lexicographic basis, GroebnerBasis::solve, the basis made outside the timer; the reference's time has its basis in it",
                    Kind::Proc(each(move || basis.solve())),
                )
            };
            t.ours.push(Imp { name: second.into(), note: note.into(), kind, sure: true });
        }
    }
    let z = found.flatten();
    if real {
        msolve_reference(key, &mut t, &sys, &["-p", "64"], "the real solutions", secs, |text| z.as_ref().map(|z| same_real(text, z)));
    } else {
        msolve_reference(key, &mut t, &sys, &["-P", "2"], "the parametrisation", secs, |text| z.as_ref().map(|z| same_parametrisation(text, z, nv)));
    }
    t
}

pub fn add(v: &mut Vec<TaskDef>, o: &Opts) {
    // The default sizes take ours at most about a second a run; --long adds the next ones.
    let mut ladder: Vec<(&'static str, usize)> =
        vec![("Katsura", 4), ("Katsura", 5), ("Katsura", 6), ("Eco", 6), ("Eco", 7), ("Cyclic", 5), ("Cyclic", 6), ("Noon", 4)];
    if o.long {
        ladder.extend([("Katsura", 7), ("Eco", 8), ("Cyclic", 7), ("Noon", 5)]);
    }
    let vars = |name: &str, n: usize| if name == "Katsura" { n + 1 } else { n };
    for q in [true, false] {
        for &(name, n) in &ladder {
            let params = format!("{}; {name}-{n} ({} variables)", if q { "Q" } else { "GF(65521)" }, vars(name, n));
            let key = format!("solve|to_lex|{params}");
            v.push(TaskDef::new("solve", "to_lex", &params, move |o| {
                if q { make_lex(&key, name, n, 0, ring_q, o) } else { make_lex(&key, name, n, P16, ring_p16, o) }
            }));
        }
    }
    for real in [false, true] {
        let (op, second) = if real { ("solve_real", "real_solutions") } else { ("solve", "solve_from_basis") };
        for &(name, n) in &ladder {
            let params = format!("Q; {name}-{n} ({} variables)", vars(name, n));
            let key = format!("solve|{op}|{params}");
            let mut d = TaskDef::new("solve", op, &params, move |o| make_solve(&key, name, n, real, o));
            d.ops.push(second.into());
            v.push(d);
        }
    }
}
