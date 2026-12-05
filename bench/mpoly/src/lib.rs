//! Scoreboard harness for `a::math::mpoly` (issue #58): polynomials in several variables
//! against FLINT (linked in), and Gröbner bases, their change of order and the solving of systems against msolve, Singular
//! and SymPy (processes).
//!
//! A *task* is one operation on one set of operands. It has one or more implementations of
//! ours (the operations of the rows; `groebner_basis` and `GroebnerBasis::buchberger` share a
//! task and its references) and the references, of three kinds:
//!
//! * in the process (FLINT): a closure that runs the operation a number of times and returns
//!   the time. Each sample is a batch of at least 1 ms;
//! * a process (msolve, Singular): one run of the tool is one sample, the time taken as the
//!   tool's module says (Singular's own timer around the computation, msolve's elapsed time
//!   less that of an empty run);
//! * measured in a process of its own (SymPy): the medians come from the script.
//!
//! The implementations of the first two kinds alternate sample by sample (rotated order),
//! after 2 warm-up rounds; the medians are reported, in ns per operation. Every result is
//! compared with ours before anything is timed, when the task is made; a reference whose result
//! differs is left out and the log says MISMATCH. An implementation whose one run does not end
//! in the time limit is not timed, and its rows say so.

use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

pub mod flint;
pub mod g_arith;
pub mod g_gcd;
pub mod g_groebner;
pub mod g_solve;
pub mod polys;
pub mod tools;

pub const AREA: &str = "mpoly";

/// SplitMix64.
pub struct Rng(pub u64);
impl Rng {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

pub fn seed_of(key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[derive(Clone)]
pub struct Opts {
    /// Samples of an implementation in the process.
    pub samples: usize,
    /// Most samples of a tool that is a process.
    pub ext_samples: usize,
    pub warm: usize,
    /// Least duration of one sample in the process, ns.
    pub target_ns: f64,
    /// Most time of the timed samples of one implementation in the process, ns: a slower one
    /// gets fewer samples (3 at least, 1 where one run is more than half of it), and its row
    /// says how many.
    pub budget_ns: f64,
    /// The same for a process.
    pub ext_budget_ns: f64,
    /// The time one run of anything has, seconds.
    pub timeout: u64,
    /// The time one run of the plain Buchberger's algorithm has, seconds.
    pub plain_timeout: u64,
    /// The sizes of minutes too.
    pub long: bool,
    pub sympy: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            samples: 21,
            ext_samples: 9,
            warm: 2,
            target_ns: 1.0e6,
            budget_ns: 5.0e9,
            ext_budget_ns: 10.0e9,
            timeout: 60,
            plain_timeout: 20,
            long: false,
            sympy: true,
        }
    }
}

/// Runs the operation `k` times; the time in ns.
pub type Run = Box<dyn FnMut(usize) -> f64>;

/// `k` calls of `f`, timed together.
pub fn each<R, F: FnMut() -> R + 'static>(mut f: F) -> Run {
    Box::new(move |k| {
        let t0 = Instant::now();
        for _ in 0..k {
            black_box(f());
        }
        t0.elapsed().as_nanos() as f64
    })
}

/// Medians measured elsewhere.
#[derive(Clone, Copy)]
pub struct Measured {
    pub median: f64,
    pub q25: f64,
    pub q75: f64,
    pub samples: usize,
}

pub enum Kind {
    /// In this process.
    Proc(Run),
    /// A tool that is a process: the ns of one operation in the run that gave the result
    /// compared with ours, and a closure that runs the tool once more and returns the same, or
    /// why there is none.
    Ext(f64, Box<dyn FnMut() -> Result<f64, String>>),
    /// Timed in a process of its own.
    Done(Measured),
    /// Not timed, and why.
    Failed(String),
}

pub struct Imp {
    /// The operation's name for ours, the reference's for a reference.
    pub name: String,
    pub note: String,
    pub kind: Kind,
    /// Known to end in time: not tried in a child first.
    pub sure: bool,
}

/// One operation on one set of operands, built (and its results compared) when it is run.
#[derive(Default)]
pub struct Task {
    pub ours: Vec<Imp>,
    pub refs: Vec<Imp>,
    pub note: String,
}

impl Task {
    pub fn ours(&mut self, op: &str, note: &str, kind: Kind) {
        self.ours.push(Imp { name: op.into(), note: note.into(), kind, sure: false });
    }
    pub fn r(&mut self, name: &str, note: &str, kind: Kind) {
        self.refs.push(Imp { name: name.into(), note: note.into(), kind, sure: false });
    }
}

pub struct TaskDef {
    pub group: &'static str,
    /// The operations of ours, for the list.
    pub ops: Vec<String>,
    pub params: String,
    pub make: Box<dyn Fn(&Opts) -> Task>,
}

impl TaskDef {
    pub fn new(group: &'static str, op: &str, params: &str, make: impl Fn(&Opts) -> Task + 'static) -> TaskDef {
        TaskDef { group, ops: vec![op.into()], params: params.into(), make: Box::new(make) }
    }
    pub fn key(&self) -> String {
        format!("{}|{}|{}", self.group, self.ops[0], self.params)
    }
}

pub fn tasks(o: &Opts) -> Vec<TaskDef> {
    let mut v = Vec::new();
    g_arith::add(&mut v, o);
    g_gcd::add(&mut v, o);
    g_groebner::add(&mut v, o);
    g_solve::add(&mut v, o);
    v
}

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn _exit(code: i32) -> !;
}

/// Whether `work` returns within `secs` seconds, tried in a child process (which is killed
/// when it does not). A panic or a crash there counts as a return: the parent meets it again
/// and reports it.
pub fn in_child(secs: u64, work: impl FnOnce()) -> bool {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let pid = unsafe { fork() };
    if pid < 0 {
        return true;
    }
    if pid == 0 {
        let _ = catch_unwind(AssertUnwindSafe(work));
        unsafe { _exit(0) }
    }
    let t0 = Instant::now();
    let mut status = 0i32;
    loop {
        if unsafe { waitpid(pid, &mut status, 1) } == pid {
            return true;
        }
        if t0.elapsed().as_secs() >= secs {
            unsafe {
                kill(pid, 9);
                waitpid(pid, &mut status, 0);
            }
            return false;
        }
        let nap = if t0.elapsed().as_millis() < 20 { 200 } else { 5000 };
        std::thread::sleep(std::time::Duration::from_micros(nap));
    }
}

/// Stops the process `pid` (a tool that passed its time).
pub fn kill_process(pid: u32) {
    unsafe {
        kill(pid as i32, 9);
    }
}

fn quant(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = p * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

pub fn measured(samples: &mut [f64]) -> Measured {
    Measured {
        median: quant(samples, 0.5),
        q25: quant(samples, 0.25),
        q75: quant(samples, 0.75),
        samples: samples.len(),
    }
}

pub struct ImpResult {
    pub name: String,
    pub note: String,
    pub failed: Option<String>,
    pub m: Measured,
    /// The samples asked for.
    pub want: usize,
}

pub struct TaskResult {
    pub ours: Vec<ImpResult>,
    pub refs: Vec<ImpResult>,
}

fn guarded(run: &mut Run, k: usize) -> Option<f64> {
    catch_unwind(AssertUnwindSafe(|| run(k))).ok()
}

pub fn run_task(task: &mut Task, o: &Opts) -> TaskResult {
    struct St<'a> {
        imp: &'a mut Imp,
        failed: Option<String>,
        done: Option<Measured>,
        k: usize,
        /// The ns of one sample.
        per: f64,
        want: usize,
        full: usize,
        samples: Vec<f64>,
    }
    let n_ours = task.ours.len();
    let mut st: Vec<St> = task
        .ours
        .iter_mut()
        .chain(task.refs.iter_mut())
        .map(|imp| St { imp, failed: None, done: None, k: 1, per: 0.0, want: 0, full: 0, samples: vec![] })
        .collect();
    for s in st.iter_mut() {
        let sure = s.imp.sure;
        match &mut s.imp.kind {
            Kind::Failed(why) => s.failed = Some(why.clone()),
            Kind::Done(m) => s.done = Some(*m),
            Kind::Proc(run) => {
                s.full = o.samples;
                if !sure
                    && !in_child(o.timeout, || {
                        run(1);
                    })
                {
                    s.failed = Some(format!("one run takes more than {} s", o.timeout));
                    continue;
                }
                let Some(mut t) = guarded(run, 1) else {
                    s.failed = Some("panics".into());
                    continue;
                };
                if t < 2.0e5 {
                    let k = (4.0e5 / t.max(1.0)).ceil().min(1.0e6) as usize;
                    match guarded(run, k) {
                        Some(ns) => t = ns / k as f64,
                        None => {
                            s.failed = Some("panics".into());
                            continue;
                        }
                    }
                }
                let t = t.max(0.5);
                s.k = ((o.target_ns / t).ceil() as usize).max(1);
                let per = t * s.k as f64;
                s.want = o.samples;
                if per * o.samples as f64 > o.budget_ns {
                    let least = if per > o.budget_ns / 2.0 { 1 } else { 3.min(o.samples) };
                    s.want = ((o.budget_ns / per) as usize).clamp(least, o.samples);
                }
                s.per = per;
                // a run of more than a second is not thrown away
                if per > 1.0e9 {
                    s.samples.push(t);
                }
            }
            Kind::Ext(first, _) => {
                let t = *first;
                s.full = o.ext_samples;
                s.per = t;
                s.want = o.ext_samples;
                if t * o.ext_samples as f64 > o.ext_budget_ns {
                    let least = if t > o.ext_budget_ns / 2.0 { 1 } else { 3.min(o.ext_samples) };
                    s.want = ((o.ext_budget_ns / t) as usize).clamp(least, o.ext_samples);
                }
                // a run of more than a second is not thrown away: the first one is a sample
                if t > 1.0e9 {
                    s.samples.push(t);
                }
            }
        }
    }
    let n = st.len();
    let rounds = o.warm + o.samples.max(o.ext_samples);
    for r in 0..rounds {
        for j in 0..n {
            let s = &mut st[(j + r) % n];
            if s.failed.is_some() || s.done.is_some() || s.samples.len() >= s.want {
                continue;
            }
            // a slow implementation: one warm-up round, none where a sample is more than a
            // second, then its own number of samples
            let warm = if s.per > 1.0e9 { 0 } else if s.want < s.full { 1.min(o.warm) } else { o.warm };
            let k = s.k;
            let got = match &mut s.imp.kind {
                Kind::Proc(run) => guarded(run, k).map(|ns| ns / k as f64).ok_or_else(|| "panics while timed".to_string()),
                Kind::Ext(_, run) => run(),
                _ => unreachable!(),
            };
            match got {
                Ok(t) => {
                    if r >= warm {
                        s.samples.push(t);
                    }
                }
                Err(why) => s.failed = Some(why),
            }
        }
    }
    let mut res: Vec<ImpResult> = st
        .into_iter()
        .map(|mut s| {
            let nan = Measured { median: f64::NAN, q25: f64::NAN, q75: f64::NAN, samples: 0 };
            let (m, want) = match s.done {
                Some(m) => (m, m.samples),
                None if s.failed.is_none() && !s.samples.is_empty() => (measured(&mut s.samples), s.full),
                None => {
                    if s.failed.is_none() {
                        s.failed = Some("no sample".into());
                    }
                    (nan, s.full)
                }
            };
            ImpResult { name: s.imp.name.clone(), note: s.imp.note.clone(), failed: s.failed, m, want }
        })
        .collect();
    let refs = res.split_off(n_ours);
    TaskResult { ours: res, refs }
}

/// Three significant digits.
pub fn sig3(x: f64) -> String {
    if !x.is_finite() {
        return "-".into();
    }
    if x == 0.0 {
        return "0".into();
    }
    let e = x.abs().log10().floor() as i32;
    let d = (2 - e).max(0) as usize;
    let p = 10f64.powi(2 - e);
    let r = (x * p).round() / p;
    format!("{r:.d$}")
}

fn spread(x: &ImpResult) -> f64 {
    (x.m.q75 - x.m.q25) / x.m.median
}

/// TSV rows (without the header) of a task's result: one for each of ours and each reference.
pub fn task_rows(d: &TaskDef, task: &Task, r: &TaskResult) -> Vec<String> {
    let mut v = Vec::new();
    for ours in &r.ours {
        let mut base = Vec::new();
        if !task.note.is_empty() {
            base.push(task.note.clone());
        }
        if !ours.note.is_empty() {
            base.push(ours.note.clone());
        }
        if let Some(f) = &ours.failed {
            base.push(format!("ours not timed: {f}"));
        }
        let ours_ns = if ours.failed.is_some() { f64::NAN } else { ours.m.median };
        let row = |name: &str, rn: String, ratio: String, n: &[String]| {
            format!("{AREA}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", d.group, ours.name, d.params, sig3(ours_ns), name, rn, ratio, n.join("; "))
        };
        if r.refs.is_empty() {
            let mut n = base.clone();
            n.push("no reference on this machine".into());
            v.push(row("none", "-".into(), "-".into(), &n));
        }
        for x in &r.refs {
            let mut n = base.clone();
            if !x.note.is_empty() {
                n.push(x.note.clone());
            }
            let (rn, ratio) = match &x.failed {
                Some(f) => {
                    n.push(format!("not timed: {f}"));
                    ("-".to_string(), "-".to_string())
                }
                None => {
                    if ours.failed.is_none() && (x.m.samples < x.want || ours.m.samples < ours.want) {
                        n.push(format!("{} samples (ours {})", x.m.samples, ours.m.samples));
                    }
                    let sp = if ours.failed.is_none() { spread(x).max(spread(ours)) } else { spread(x) };
                    if sp > 0.10 {
                        let o = if ours.failed.is_none() { format!("ours {:.0}% ", 100.0 * spread(ours)) } else { String::new() };
                        n.push(format!("spread (IQR/median) {o}ref {:.0}%", 100.0 * spread(x)));
                    }
                    (sig3(x.m.median), sig3(ours_ns / x.m.median))
                }
            };
            v.push(row(&x.name, rn, ratio, &n));
        }
    }
    v
}
