//! Scoreboard harness for `a::math::stats`, `a::math::random` and `a::sort::select_nth`
//! (issue #57).
//!
//! Two kinds of rows:
//!
//! * A *case* (groups `continuous`, `discrete`) is one function of one distribution over one
//!   argument region: a generator of random argument records (`[T; 4]`: the argument, then the
//!   distribution's parameters for the C references), our batch function and the references'
//!   batch functions, all computing the same values. The harness draws a pool of 16,384 records
//!   (deterministic seed from the case's name), checks every reference against ours on the pool
//!   (ulps relative to our value: max, 99th percentile, median; NaN/inf mismatches), then times
//!   them in a throughput loop (one call per record, results stored), alternating the
//!   implementations sample by sample (rotated order), each sample at least 1 ms, 21 samples
//!   after 2 warm-up rounds, and reports the medians in ns per call. A reference whose largest
//!   difference from ours is beyond twice our documented bound for the function "does less"
//!   (a lower accuracy), and its row says so.
//! * A *task* (groups `random`, `sampling`, `describe`, `regression`, `tests`, `select`) is one
//!   operation on one data set: each implementation is a closure that runs it a number of times
//!   and returns the time and a value. The same alternation, sample length and medians; the
//!   values are compared where the implementations compute the same number.

use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

pub mod c;
pub mod cases_cont;
pub mod cases_disc;
pub mod ffi;
pub mod t_describe;
pub mod t_random;
pub mod t_sampling;
pub mod t_select;
pub mod t_tests;

pub const AREA: &str = "stats";

/// The distributions' codes, shared with the C and C++ drivers.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dist {
    Normal = 0,
    LogNormal,
    Exponential,
    Gamma,
    ChiSquared,
    Beta,
    StudentT,
    FisherF,
    Weibull,
    Cauchy,
    Logistic,
    Laplace,
    Pareto,
    Uniform,
    Bernoulli,
    Binomial,
    Poisson,
    NegativeBinomial,
    Geometric,
    Hypergeometric,
    DiscreteUniform,
}

/// The functions of a distribution, shared with the C and C++ drivers.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    Pdf = 0,
    LnPdf,
    Cdf,
    Sf,
    Quantile,
    Isf,
}

impl Op {
    pub const ALL: [Op; 6] = [Op::Pdf, Op::LnPdf, Op::Cdf, Op::Sf, Op::Quantile, Op::Isf];
    /// The method's name in `a` (of a continuous or a discrete distribution).
    pub fn name(self, discrete: bool) -> &'static str {
        match (self, discrete) {
            (Op::Pdf, false) => "pdf",
            (Op::Pdf, true) => "pmf",
            (Op::LnPdf, false) => "ln_pdf",
            (Op::LnPdf, true) => "ln_pmf",
            (Op::Cdf, _) => "cdf",
            (Op::Sf, _) => "sf",
            (Op::Quantile, _) => "quantile",
            (Op::Isf, _) => "isf",
        }
    }
    /// The method's name in scipy.stats.
    pub fn scipy(self, discrete: bool) -> &'static str {
        match (self, discrete) {
            (Op::Pdf, false) => "pdf",
            (Op::Pdf, true) => "pmf",
            (Op::LnPdf, false) => "logpdf",
            (Op::LnPdf, true) => "logpmf",
            (Op::Cdf, _) => "cdf",
            (Op::Sf, _) => "sf",
            (Op::Quantile, _) => "ppf",
            (Op::Isf, _) => "isf",
        }
    }
}

pub trait Elem: Copy + Default + 'static {
    fn to64(self) -> f64;
    fn from64(x: f64) -> Self;
    const EPS: f64;
}
impl Elem for f64 {
    fn to64(self) -> f64 {
        self
    }
    fn from64(x: f64) -> f64 {
        x
    }
    const EPS: f64 = f64::EPSILON;
}
impl Elem for f32 {
    fn to64(self) -> f64 {
        self as f64
    }
    fn from64(x: f64) -> f32 {
        x as f32
    }
    const EPS: f64 = f32::EPSILON as f64;
}

pub type Rec<T> = [T; 4];
pub type BatchFn<T> = Box<dyn Fn(&[Rec<T>], &mut [Rec<T>])>;
/// The unit of a case's bound at a record and our result there, in ulps (1 for a plain bound;
/// `max(1, κ)` for a quantile whose bound is in units of its condition).
pub type UnitFn<T> = Box<dyn Fn(&Rec<T>, &Rec<T>) -> f64>;

/// One output value per record.
pub fn b1<T: Elem, F: Fn(&Rec<T>) -> T + 'static>(f: F) -> BatchFn<T> {
    Box::new(move |i: &[Rec<T>], o: &mut [Rec<T>]| {
        for (x, y) in i.iter().zip(o.iter_mut()) {
            y[0] = f(x);
        }
    })
}

pub struct Imp<T> {
    pub name: String,
    pub note: String,
    pub f: BatchFn<T>,
}

pub struct Case<T> {
    pub group: &'static str,
    pub op: String,
    pub params: String,
    pub generator: Box<dyn Fn(&mut Rng) -> Rec<T>>,
    pub ours: BatchFn<T>,
    pub refs: Vec<Imp<T>>,
    /// The SciPy call for the Python driver: `expression|method` (see scipy_bench.py).
    pub scipy: Option<String>,
    pub note: String,
    /// Our documented bound for the function, in ulps (of `unit` where there is one); a
    /// reference beyond twice it does less. None: not gated (an exact integer result).
    pub bound: Option<f64>,
    pub unit: Option<UnitFn<T>>,
}

impl<T: Elem> Case<T> {
    pub fn new(
        group: &'static str,
        op: &str,
        params: &str,
        generator: impl Fn(&mut Rng) -> Rec<T> + 'static,
        ours: BatchFn<T>,
    ) -> Self {
        Case {
            group,
            op: op.into(),
            params: params.into(),
            generator: Box::new(generator),
            ours,
            refs: Vec::new(),
            scipy: None,
            note: String::new(),
            bound: None,
            unit: None,
        }
    }
    pub fn r(&mut self, name: &str, note: &str, f: BatchFn<T>) {
        self.refs.push(Imp { name: name.into(), note: note.into(), f });
    }
    pub fn key(&self) -> String {
        format!("{}|{}|{}", self.group, self.op, self.params)
    }
    pub fn label(&self) -> &'static str {
        if self.unit.is_some() { "diff vs ours in ulps of max(1, κ)" } else { "diff vs ours in ulps" }
    }
}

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
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn uni(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    /// Log-uniform in [a, b], 0 < a < b.
    pub fn logu(&mut self, a: f64, b: f64) -> f64 {
        (a.ln() + (b.ln() - a.ln()) * self.f()).exp()
    }
    /// Uniform integer in [a, b].
    pub fn int(&mut self, a: i64, b: i64) -> i64 {
        a + (self.next() % ((b - a + 1) as u64)) as i64
    }
    /// A standard normal variate (Box and Muller; for test data only).
    pub fn normal(&mut self) -> f64 {
        let u = 1.0 - self.f();
        let v = self.f();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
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

pub const POOL: usize = 16384;

pub fn pool<T: Elem>(c: &Case<T>, n: usize) -> Vec<Rec<T>> {
    let mut rng = Rng(seed_of(&c.key()));
    (0..n).map(|_| (c.generator)(&mut rng)).collect()
}

pub struct Opts {
    pub samples: usize,
    pub warm: usize,
    /// Least duration of one sample, ns.
    pub target_ns: f64,
    /// Most duration of one sample of the slowest implementation, ns (where the fastest's
    /// target would make it longer, the fastest repeats a shorter stretch of the pool).
    pub max_sample_ns: f64,
    /// Most time of the timed samples of one implementation of a task, ns: a slower one gets
    /// fewer samples (5 at least), and its row says how many.
    pub task_budget_ns: f64,
    pub ours_only: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            samples: 21,
            warm: 2,
            target_ns: 1.0e6,
            max_sample_ns: 30.0e6,
            task_budget_ns: 4.0e9,
            ours_only: false,
        }
    }
}

#[derive(Clone, Default)]
pub struct CmpStats {
    pub n: usize,
    pub max: f64,
    pub p99: f64,
    pub med: f64,
    pub mism: usize,
}

pub struct ImpResult {
    pub name: String,
    pub note: String,
    pub failed: Option<String>,
    pub median: f64,
    pub q25: f64,
    pub q75: f64,
    pub cmp: Option<CmpStats>,
    /// A task's value.
    pub value: f64,
    /// The samples timed.
    pub samples: usize,
}

pub struct CaseResult {
    pub ours: ImpResult,
    pub refs: Vec<ImpResult>,
}

/// The time a reference has for one run of a task, in seconds.
const TASK_SECONDS: u64 = 20;
/// The time a reference has to go over the pool once, in seconds.
const PROBE_SECONDS: u64 = 30;

unsafe extern "C" {
    fn fork() -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn _exit(code: i32) -> !;
}

/// Whether `work` returns within `secs` seconds, tried in a child process (which is killed
/// when it does not). A panic or a crash there counts as a return: the parent meets it again
/// and reports it.
fn in_child(secs: u64, work: impl FnOnce()) -> bool {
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
    let mut status = 0;
    loop {
        // WNOHANG
        if unsafe { waitpid(pid, &mut status, 1) } != 0 {
            return true;
        }
        if t0.elapsed().as_secs() >= secs {
            unsafe {
                kill(pid, 9);
                waitpid(pid, &mut status, 0);
            }
            return false;
        }
        std::thread::sleep(std::time::Duration::from_micros(if t0.elapsed().as_millis() < 20 { 200 } else { 5000 }));
    }
}

/// Whether `f` returns from the whole pool within `secs` seconds.
fn returns<T: Elem>(f: &BatchFn<T>, pool: &[Rec<T>], secs: u64) -> bool {
    in_child(secs, || {
        let mut out = vec![[T::default(); 4]; pool.len()];
        f(pool, &mut out);
    })
}

fn call<T: Elem>(f: &BatchFn<T>, inp: &[Rec<T>], out: &mut [Rec<T>]) -> bool {
    catch_unwind(AssertUnwindSafe(|| f(inp, out))).is_ok()
}

/// Time `k` passes over the `m` records from `off` (cyclic), ns in all; None on a panic.
fn timed<T: Elem>(
    f: &BatchFn<T>,
    pool: &[Rec<T>],
    out: &mut [Rec<T>],
    off: usize,
    m: usize,
    k: usize,
) -> Option<f64> {
    let p = pool.len();
    let r = catch_unwind(AssertUnwindSafe(|| {
        let t0 = Instant::now();
        for _ in 0..k {
            let mut left = m;
            let mut o = off;
            while left > 0 {
                let len = left.min(p - o);
                f(&pool[o..o + len], &mut out[o..o + len]);
                left -= len;
                o += len;
                if o == p {
                    o = 0;
                }
            }
        }
        t0.elapsed().as_nanos() as f64
    }));
    black_box(&mut *out);
    r.ok()
}

/// The difference of `b` from `a` in ulps of `a`; None for a NaN/inf mismatch.
pub fn ulps(a: f64, b: f64, eps: f64) -> Option<f64> {
    if a.is_finite() && b.is_finite() {
        if a == b {
            return Some(0.0);
        }
        let s = a.abs().max(f64::MIN_POSITIVE);
        Some((a - b).abs() / (s * eps))
    } else if (a.is_nan() && b.is_nan()) || a == b {
        Some(0.0)
    } else {
        None
    }
}

fn compare<T: Elem>(
    inp: &[Rec<T>],
    ours: &[Rec<T>],
    r: &[Rec<T>],
    unit: Option<&UnitFn<T>>,
) -> CmpStats {
    let mut d = Vec::with_capacity(ours.len());
    let mut mism = 0;
    for ((x, a), b) in inp.iter().zip(ours).zip(r) {
        match ulps(a[0].to64(), b[0].to64(), T::EPS) {
            Some(u) if u > 0.0 => {
                let k = unit.map_or(1.0, |f| f(x, a));
                d.push(if k.is_finite() && k > 1.0 { u / k } else { u });
            }
            Some(u) => d.push(u),
            None => mism += 1,
        }
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| if d.is_empty() { f64::NAN } else { d[((d.len() - 1) as f64 * p) as usize] };
    CmpStats { n: ours.len(), max: q(1.0), p99: q(0.99), med: q(0.5), mism }
}

fn quant(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let x = (v.len() - 1) as f64 * p;
    let i = x.floor() as usize;
    let j = (i + 1).min(v.len() - 1);
    v[i] + (v[j] - v[i]) * (x - i as f64)
}

pub fn run_case<T: Elem>(c: &Case<T>, o: &Opts) -> CaseResult {
    let pool = pool(c, POOL);
    let mut out = vec![[T::default(); 4]; POOL];

    struct St<'a, T> {
        name: String,
        note: String,
        f: &'a BatchFn<T>,
        failed: Option<String>,
        t: f64,
        samples: Vec<f64>,
        k: usize,
        stats: Option<CmpStats>,
    }
    let mut st: Vec<St<T>> = vec![St {
        name: "ours".into(),
        note: String::new(),
        f: &c.ours,
        failed: None,
        t: 0.0,
        samples: vec![],
        k: 1,
        stats: None,
    }];
    if !o.ours_only {
        for r in &c.refs {
            st.push(St {
                name: r.name.clone(),
                note: r.note.clone(),
                f: &r.f,
                failed: None,
                t: 0.0,
                samples: vec![],
                k: 1,
                stats: None,
            });
        }
    }

    // A reference that does not come back (a search that never ends on some argument) would
    // stop the whole run: each one first goes over the pool in a child process.
    for s in st.iter_mut().skip(1) {
        if !returns(s.f, &pool, PROBE_SECONDS) {
            s.failed = Some(format!("no result within {PROBE_SECONDS} s on the pool's {POOL} records"));
        }
    }

    // Calibration: ns per call on a few records, then on more if quick.
    for s in st.iter_mut() {
        if s.failed.is_some() {
            continue;
        }
        let mut n = 1;
        loop {
            let t0 = Instant::now();
            if !call(s.f, &pool[..n], &mut out[..n]) {
                s.failed = Some("panics".into());
                break;
            }
            let dt = t0.elapsed().as_nanos() as f64 / n as f64;
            s.t = dt;
            if dt > 20.0e6 {
                s.failed = Some(format!("too slow ({:.0} ms a call)", dt / 1e6));
                break;
            }
            if n >= 1024 || dt * n as f64 * 4.0 > 20.0e6 {
                break;
            }
            n *= 4;
        }
    }
    if st[0].failed.is_some() {
        panic!("ours panics on {}", c.key());
    }

    // Check against ours.
    let tmax = st.iter().filter(|s| s.failed.is_none()).map(|s| s.t).fold(0.0, f64::max);
    let ncheck = ((60.0e6 / tmax) as usize).clamp(64, POOL);
    let mut ours_out = vec![[T::default(); 4]; ncheck];
    (c.ours)(&pool[..ncheck], &mut ours_out);
    for s in st.iter_mut().skip(1) {
        if s.failed.is_some() {
            continue;
        }
        let mut ro = vec![[T::default(); 4]; ncheck];
        if !call(s.f, &pool[..ncheck], &mut ro) {
            s.failed = Some("panics".into());
            continue;
        }
        let cs = compare(&pool[..ncheck], &ours_out, &ro, c.unit.as_ref());
        if cs.mism * 5 > cs.n {
            s.failed = Some(format!("NaN/inf where ours is finite (or the reverse) on {}/{}", cs.mism, cs.n));
        }
        s.stats = Some(cs);
    }

    // Timing.
    let alive: Vec<usize> = (0..st.len()).filter(|&i| st[i].failed.is_none()).collect();
    let tfast = alive.iter().map(|&i| st[i].t).fold(f64::INFINITY, f64::min).max(0.05);
    let tslow = alive.iter().map(|&i| st[i].t).fold(0.0, f64::max).max(0.05);
    let mut m = (o.target_ns / tfast).ceil() as usize;
    if m as f64 * tslow > o.max_sample_ns {
        m = ((o.max_sample_ns / tslow).ceil() as usize).max(16);
    }
    for &i in &alive {
        st[i].k = ((o.target_ns / (m as f64 * st[i].t)).ceil() as usize).max(1);
    }
    let rounds = o.warm + o.samples;
    for r in 0..rounds {
        let off = (r * m) % POOL;
        for j in 0..alive.len() {
            let i = alive[(j + r) % alive.len()];
            if st[i].failed.is_some() {
                continue;
            }
            let k = st[i].k;
            match timed(st[i].f, &pool, &mut out, off, m, k) {
                Some(ns) => {
                    if r >= o.warm {
                        st[i].samples.push(ns / (m * k) as f64)
                    }
                }
                None => st[i].failed = Some("panics while timed".into()),
            }
        }
    }

    let mut res: Vec<ImpResult> = st
        .into_iter()
        .map(|mut s| {
            let n = s.samples.len();
            let (med, q25, q75) = if s.failed.is_none() && !s.samples.is_empty() {
                (quant(&mut s.samples, 0.5), quant(&mut s.samples, 0.25), quant(&mut s.samples, 0.75))
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            };
            ImpResult {
                name: s.name,
                note: s.note,
                failed: s.failed,
                median: med,
                q25,
                q75,
                cmp: s.stats,
                value: f64::NAN,
                samples: n,
            }
        })
        .collect();
    let ours = res.remove(0);
    CaseResult { ours, refs: res }
}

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

pub fn fmt_u(x: f64) -> String {
    if !x.is_finite() {
        "-".into()
    } else if x < 0.05 {
        "0".into()
    } else if x < 100.0 {
        format!("{x:.1}")
    } else {
        format!("{x:.1e}")
    }
}

fn spread(x: &ImpResult) -> f64 {
    (x.q75 - x.q25) / x.median
}

/// The note of a reference's accuracy against our bound: empty within twice the bound.
pub fn gate(max: f64, bound: Option<f64>) -> Option<String> {
    let b = bound?;
    (max > 2.0 * b).then(|| format!("does less: a lower accuracy, beyond twice our bound of {b} ulps"))
}

/// TSV rows (without the header) of a case's result.
pub fn rows<T: Elem>(c: &Case<T>, r: &CaseResult, lto: Option<f64>) -> Vec<String> {
    let mut v = Vec::new();
    let ours_ns = r.ours.median;
    let mut base_notes = Vec::new();
    if !c.note.is_empty() {
        base_notes.push(c.note.clone());
    }
    if let Some(l) = lto {
        if (l / ours_ns - 1.0).abs() > 0.10 {
            base_notes.push(format!("ours with fat LTO {} ns", sig3(l)));
        }
    }
    if c.refs.is_empty() && c.scipy.is_none() {
        let mut n = base_notes.clone();
        n.push("no reference computes this".into());
        v.push(format!(
            "{AREA}\t{}\t{}\t{}\t{}\tnone\t-\t-\t{}",
            c.group,
            c.op,
            c.params,
            sig3(ours_ns),
            n.join("; ")
        ));
    }
    for x in &r.refs {
        let mut n = base_notes.clone();
        if !x.note.is_empty() {
            n.push(x.note.clone());
        }
        if let Some(s) = &x.cmp {
            let mut t = format!(
                "{}: max {} p99 {} median {} (n={})",
                c.label(),
                fmt_u(s.max),
                fmt_u(s.p99),
                fmt_u(s.med),
                s.n
            );
            if s.mism > 0 {
                t.push_str(&format!("; NaN/inf mismatches {}/{}", s.mism, s.n));
            }
            n.push(t);
            if let Some(g) = gate(s.max, c.bound) {
                n.push(g);
            }
        }
        let (rn, ratio) = match &x.failed {
            Some(f) => {
                n.push(format!("not timed: {f}"));
                ("-".to_string(), "-".to_string())
            }
            None => {
                let sp = spread(x).max(spread(&r.ours));
                if sp > 0.10 {
                    n.push(format!(
                        "spread (IQR/median) ours {:.0}% ref {:.0}%",
                        100.0 * spread(&r.ours),
                        100.0 * spread(x)
                    ));
                }
                (sig3(x.median), sig3(ours_ns / x.median))
            }
        };
        v.push(format!(
            "{AREA}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.group,
            c.op,
            c.params,
            sig3(ours_ns),
            x.name,
            rn,
            ratio,
            n.join("; ")
        ));
    }
    v
}

pub fn cases64() -> Vec<Case<f64>> {
    let mut v = Vec::new();
    cases_cont::add(&mut v);
    cases_disc::add(&mut v);
    v
}

pub fn cases32() -> Vec<Case<f32>> {
    let mut v = Vec::new();
    cases_cont::add32(&mut v);
    v
}

// ------------------------------------------------------------------------------------ tasks

/// Runs the operation `k` times; the time of the timed part in ns, and a value of the last run.
pub type Run = Box<dyn FnMut(usize) -> (f64, f64)>;

/// `k` calls of `f`, timed together.
pub fn each<F: FnMut() -> f64 + 'static>(mut f: F) -> Run {
    Box::new(move |k| {
        let mut v = 0.0;
        let t0 = Instant::now();
        for _ in 0..k {
            v = black_box(f());
        }
        (t0.elapsed().as_nanos() as f64, v)
    })
}

/// `k` calls of `f`, each after an untimed `setup`.
pub fn prepared<S: FnMut() + 'static, F: FnMut() -> f64 + 'static>(mut setup: S, mut f: F) -> Run {
    Box::new(move |k| {
        let mut v = 0.0;
        let mut ns = 0.0;
        for _ in 0..k {
            setup();
            let t0 = Instant::now();
            v = black_box(f());
            ns += t0.elapsed().as_nanos() as f64;
        }
        (ns, v)
    })
}

pub struct TImp {
    pub name: String,
    pub note: String,
    pub run: Run,
}

/// How a reference's value is compared with ours.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Check {
    /// Not compared (generators).
    None,
    /// The difference in ulps of ours is reported.
    Report,
    /// As `Report`, and a reference beyond twice this bound of ours (in ulps) does less.
    Ulps(f64),
    /// A statistic of a batch of draws: within this absolute tolerance of ours, or the row
    /// says CHECK FAILED.
    Abs(f64),
}

impl Check {
    pub fn code(self) -> String {
        match self {
            Check::None => "none".into(),
            Check::Report => "report".into(),
            Check::Ulps(b) => format!("ulps:{b}"),
            Check::Abs(t) => format!("abs:{t:e}"),
        }
    }
    /// The note of a reference's value `r` against ours `a`.
    pub fn note(self, a: f64, r: f64) -> Option<String> {
        match self {
            Check::None => None,
            Check::Report | Check::Ulps(_) => {
                let mut s = match ulps(a, r, f64::EPSILON) {
                    Some(u) if u == 0.0 => "value equal to ours".to_string(),
                    Some(u) => format!("value differs from ours by {} ulps", fmt_u(u)),
                    None => format!("value {r:e}, ours {a:e}"),
                };
                if let (Check::Ulps(b), Some(u)) = (self, ulps(a, r, f64::EPSILON)) {
                    if let Some(g) = gate(u, Some(b)) {
                        s.push_str("; ");
                        s.push_str(&g);
                    }
                }
                Some(s)
            }
            Check::Abs(t) => (!((a - r).abs() <= t)).then(|| {
                format!("CHECK FAILED: the batch's statistic is {r:.6e}, ours {a:.6e} (tolerance {t:.2e})")
            }),
        }
    }
}

/// One operation on one data set, built when it is run.
pub struct Task {
    /// The items of one run (draws, elements): the figures are ns per item. 1: ns per call.
    pub items: f64,
    /// The data, for the Python references.
    pub data: Vec<Vec<f64>>,
    pub ours: Run,
    pub refs: Vec<TImp>,
    pub note: String,
    pub check: Check,
}

impl Task {
    pub fn new(items: f64, ours: Run) -> Task {
        Task { items, data: Vec::new(), ours, refs: Vec::new(), note: String::new(), check: Check::None }
    }
    pub fn r(&mut self, name: &str, note: &str, run: Run) {
        self.refs.push(TImp { name: name.into(), note: note.into(), run });
    }
}

pub struct TaskDef {
    pub group: &'static str,
    pub op: String,
    pub params: String,
    /// The Python references of the task: `name` or `name:arguments` (see scipy_bench.py).
    pub py: Option<String>,
    pub make: Box<dyn Fn() -> Task>,
}

impl TaskDef {
    pub fn new(group: &'static str, op: &str, params: &str, make: impl Fn() -> Task + 'static) -> TaskDef {
        TaskDef { group, op: op.into(), params: params.into(), py: None, make: Box::new(make) }
    }
    pub fn py(mut self, spec: &str) -> TaskDef {
        self.py = Some(spec.into());
        self
    }
    pub fn key(&self) -> String {
        format!("{}|{}|{}", self.group, self.op, self.params)
    }
}

pub fn tasks() -> Vec<TaskDef> {
    let mut v = Vec::new();
    t_random::add(&mut v);
    t_sampling::add(&mut v);
    t_describe::add(&mut v);
    t_tests::add(&mut v);
    t_select::add(&mut v);
    v
}

fn guarded(run: &mut Run, k: usize) -> Option<(f64, f64)> {
    catch_unwind(AssertUnwindSafe(|| run(k))).ok()
}

/// Calibration of a task's implementation: ns of one run and its value.
pub fn calibrate(run: &mut Run) -> Option<(f64, f64)> {
    let (mut t, v) = guarded(run, 1)?;
    if t < 2.0e5 {
        let k = (4.0e5 / t.max(1.0)).ceil().min(1.0e6) as usize;
        let (ns, _) = guarded(run, k)?;
        t = ns / k as f64;
    }
    Some((t.max(0.5), v))
}

pub fn run_task(task: &mut Task, o: &Opts) -> CaseResult {
    struct St<'a> {
        name: String,
        note: String,
        run: &'a mut Run,
        failed: Option<String>,
        t: f64,
        value: f64,
        k: usize,
        want: usize,
        samples: Vec<f64>,
    }
    let items = task.items;
    let mut st: Vec<St> = vec![St {
        name: "ours".into(),
        note: String::new(),
        run: &mut task.ours,
        failed: None,
        t: 0.0,
        value: f64::NAN,
        k: 1,
        want: o.samples,
        samples: vec![],
    }];
    if !o.ours_only {
        for r in task.refs.iter_mut() {
            st.push(St {
                name: r.name.clone(),
                note: r.note.clone(),
                run: &mut r.run,
                failed: None,
                t: 0.0,
                value: f64::NAN,
                k: 1,
                want: o.samples,
                samples: vec![],
            });
        }
    }
    for (i, s) in st.iter_mut().enumerate() {
        // A reference whose one run does not end in time (a quadratic selection on the
        // adversarial input) is left out rather than waited for.
        if i > 0
            && !in_child(TASK_SECONDS, || {
                (s.run)(1);
            })
        {
            s.failed = Some(format!("one run takes more than {TASK_SECONDS} s"));
            continue;
        }
        match calibrate(s.run) {
            Some((t, v)) => {
                s.t = t;
                s.value = v;
                s.k = ((o.target_ns / t).ceil() as usize).max(1);
                let per = t * s.k as f64;
                if per * o.samples as f64 > o.task_budget_ns {
                    s.want = ((o.task_budget_ns / per) as usize).clamp(5.min(o.samples), o.samples);
                }
            }
            None => s.failed = Some("panics".into()),
        }
    }
    if st[0].failed.is_some() {
        panic!("ours panics");
    }
    let rounds = o.warm + o.samples;
    let n = st.len();
    for r in 0..rounds {
        for j in 0..n {
            let s = &mut st[(j + r) % n];
            // a slow implementation: one warm-up round, then its own number of samples
            let warm = if s.want < o.samples { 1.min(o.warm) } else { o.warm };
            if s.failed.is_some() || r >= warm + s.want {
                continue;
            }
            match guarded(s.run, s.k) {
                Some((ns, v)) => {
                    s.value = v;
                    if r >= warm {
                        s.samples.push(ns / (s.k as f64 * items));
                    }
                }
                None => s.failed = Some("panics while timed".into()),
            }
        }
    }
    let mut res: Vec<ImpResult> = st
        .into_iter()
        .map(|mut s| {
            let n = s.samples.len();
            let (med, q25, q75) = if s.failed.is_none() && n > 0 {
                (quant(&mut s.samples, 0.5), quant(&mut s.samples, 0.25), quant(&mut s.samples, 0.75))
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            };
            ImpResult {
                name: s.name,
                note: s.note,
                failed: s.failed,
                median: med,
                q25,
                q75,
                cmp: None,
                value: s.value,
                samples: n,
            }
        })
        .collect();
    let ours = res.remove(0);
    CaseResult { ours, refs: res }
}

/// TSV rows (without the header) of a task's result.
pub fn task_rows(d: &TaskDef, task: &Task, r: &CaseResult, want: usize) -> Vec<String> {
    let mut v = Vec::new();
    let ours_ns = r.ours.median;
    let mut base = Vec::new();
    if !task.note.is_empty() {
        base.push(task.note.clone());
    }
    if task.refs.is_empty() && d.py.is_none() {
        let mut n = base.clone();
        n.push("no reference computes this".into());
        v.push(format!(
            "{AREA}\t{}\t{}\t{}\t{}\tnone\t-\t-\t{}",
            d.group,
            d.op,
            d.params,
            sig3(ours_ns),
            n.join("; ")
        ));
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
                if let Some(mut c) = task.check.note(r.ours.value, x.value) {
                    // said once: the reference's own note already names what it leaves out
                    if x.note.contains("does less") {
                        c = c.split("; does less").next().unwrap_or_default().to_string();
                    }
                    if c.starts_with("CHECK FAILED") {
                        eprintln!("CHECK FAILED {} {}: {c}", d.key(), x.name);
                    }
                    n.push(c);
                }
                if x.samples < want || r.ours.samples < want {
                    n.push(format!("{} samples (ours {})", x.samples, r.ours.samples));
                }
                let sp = spread(x).max(spread(&r.ours));
                if sp > 0.10 {
                    n.push(format!(
                        "spread (IQR/median) ours {:.0}% ref {:.0}%",
                        100.0 * spread(&r.ours),
                        100.0 * spread(x)
                    ));
                }
                (sig3(x.median), sig3(ours_ns / x.median))
            }
        };
        v.push(format!(
            "{AREA}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            d.group,
            d.op,
            d.params,
            sig3(ours_ns),
            x.name,
            rn,
            ratio,
            n.join("; ")
        ));
    }
    v
}

/// The draws of a batch in the samplers' and the generators' tasks.
pub const BATCH: usize = 16384;

/// The note of the samplers' rows on what a stream depends on.
pub const STREAM_NOTE: &str =
    "ours gives the same stream on every platform; the reference's depends on the platform's libm";
