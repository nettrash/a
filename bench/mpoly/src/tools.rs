//! The tools that are processes: msolve, Singular and Python with SymPy. Each run has a time
//! limit; a tool that is not installed loses its rows (main says so once).
//!
//! How each is timed:
//!
//! * Singular: its own real-time timer (`rtimer`, in milliseconds by
//!   `system("--ticks-per-sec",1000)`) around the computation alone, which is repeated in the
//!   script until 50 ms have passed, so that start-up, reading the system and printing the
//!   basis are all outside.
//! * msolve: it prints its own time to 0.01 s only, so the elapsed time of the whole process is
//!   taken, less the median of that of an empty run (one variable, one generator), measured
//!   when the group starts. Reading the system and writing the basis are inside.
//! * SymPy: `time.perf_counter` around the call, in a Python process of its own (see
//!   sympy_bench.py); not interleaved with ours.
use crate::polys::{Co, parse_poly, text_of};
use crate::{Measured, Opts, kill_process, measured};
use a::math::mpoly::{MPolynomial, Ring};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// The full path of a program of `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

fn set(var: &str) -> bool {
    std::env::var_os(var).is_some_and(|v| !v.is_empty())
}

pub fn singular() -> Option<PathBuf> {
    if set("MB_NO_SINGULAR") { None } else { which("Singular") }
}

pub fn msolve() -> Option<PathBuf> {
    if set("MB_NO_MSOLVE") { None } else { which("msolve") }
}

pub fn python() -> String {
    std::env::var("PYTHON").unwrap_or_else(|_| "python3".into())
}

thread_local! {
    static SYMPY: RefCell<Option<Option<String>>> = const { RefCell::new(None) };
    static VERSIONS: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
}

/// SymPy's version, where Python has it.
pub fn sympy() -> Option<String> {
    if set("MB_NO_SYMPY") {
        return None;
    }
    SYMPY.with(|s| {
        s.borrow_mut()
            .get_or_insert_with(|| {
                let out = Command::new(python()).args(["-c", "import sympy; print(sympy.__version__)"]).output().ok()?;
                out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
            })
            .clone()
    })
}

/// A tool's name with its version, asked once: `Singular 4.4.1`, `msolve 0.11.0`.
pub fn versioned(tool: &str) -> String {
    if let Some(v) = VERSIONS.with(|v| v.borrow().iter().find(|x| x.0 == tool).map(|x| x.1.clone())) {
        return v;
    }
    let text = |args: &[&str]| {
        Command::new(tool).args(args).stdin(Stdio::null()).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
    };
    let word_after = |s: &str, key: &str| {
        s.split_once(key).and_then(|x| x.1.split_whitespace().next()).map(|w| w.trim_end_matches(',').to_string())
    };
    let version = match tool {
        "Singular" => word_after(&text(&["-v"]), "version "),
        "msolve" => word_after(&text(&["-h"]), "version "),
        _ => None,
    };
    let name = match version {
        Some(v) => format!("{tool} {v}"),
        None => tool.to_string(),
    };
    VERSIONS.with(|v| v.borrow_mut().push((tool.to_string(), name.clone())));
    name
}

/// The directory of the files given to the tools: `$MB_WORK`, or one in the temporary directory.
pub fn work() -> PathBuf {
    let d = match std::env::var_os("MB_WORK") {
        Some(d) => PathBuf::from(d),
        None => std::env::temp_dir().join(format!("mpoly-bench-{}", std::process::id())),
    };
    std::fs::create_dir_all(&d).expect("the working directory");
    d
}

/// Runs the command with its output in the file `out`, for `secs` seconds at most; the elapsed
/// time of the process in ns.
pub fn run(cmd: &mut Command, input: Option<&Path>, out: &Path, secs: u64) -> Result<f64, String> {
    let file = std::fs::File::create(out).map_err(|e| e.to_string())?;
    cmd.stdout(file).stderr(Stdio::null());
    match input {
        Some(p) => cmd.stdin(std::fs::File::open(p).map_err(|e| e.to_string())?),
        None => cmd.stdin(Stdio::null()),
    };
    let t0 = Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("cannot start: {e}"))?;
    let pid = child.id();
    let (tx, rx) = mpsc::channel::<()>();
    let watch = std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_secs(secs)).is_err() {
            kill_process(pid);
            true
        } else {
            false
        }
    });
    let status = child.wait().map_err(|e| e.to_string())?;
    let ns = t0.elapsed().as_nanos() as f64;
    let _ = tx.send(());
    if watch.join().unwrap_or(false) {
        return Err(format!("no result within {secs} s"));
    }
    if !status.success() {
        return Err(format!("the tool failed ({status})"));
    }
    Ok(ns)
}

/// A system of generators as the tools read it, and where their files go.
#[derive(Clone)]
pub struct System {
    /// A name for the files.
    pub tag: String,
    pub nv: usize,
    /// 0 for the rationals.
    pub characteristic: u64,
    /// The generators, expanded.
    pub polys: Vec<String>,
}

impl System {
    fn file(&self, what: &str) -> PathBuf {
        work().join(format!("{}.{what}", self.tag))
    }
    fn vars(&self) -> String {
        crate::polys::names(self.nv).join(",")
    }
}

/// What a script of Singular computes.
#[derive(Clone, Copy, PartialEq)]
pub enum SingularCmd {
    /// `std` with `option(redSB)`.
    Std,
    /// `modStd` of modstd.lib.
    ModStd,
    /// `fglm` of a `dp` basis made by `std` outside the timer, into the `lp` ring of the same
    /// variables (the group `solve`); `order` is not read.
    Fglm,
}

/// One run of Singular: the time of one computation in ns, the repetitions it settled on, and
/// the basis where `basis` asks for it. `order` is Singular's (`dp`, `lp`); `reps` 0 lets the
/// script find the repetitions that fill 50 ms.
pub fn singular_run(
    exe: &Path,
    s: &System,
    order: &str,
    cmd: SingularCmd,
    reps: u64,
    basis: bool,
    secs: u64,
) -> Result<(f64, u64, Vec<String>), String> {
    let call = match cmd {
        SingularCmd::Std => "std(I)",
        SingularCmd::ModStd => "modStd(I)",
        SingularCmd::Fglm => "fglm(D,B)",
    };
    let lib = match cmd {
        SingularCmd::Std => "",
        SingularCmd::ModStd => "LIB \"modstd.lib\";\n",
        _ => "",
    };
    // The ring of the timed computation, and what is made before the timer starts.
    let vars = s.vars();
    let ch = s.characteristic;
    let gens = s.polys.join(",\n");
    let rings = match cmd {
        SingularCmd::Fglm => format!("ring D=({ch}),({vars}),(dp);\noption(redSB);\nideal I={gens};\nideal B=std(I);\nring r=({ch}),({vars}),(lp);\n"),
        _ => format!("ring r=({ch}),({vars}),({order});\noption(redSB);\nideal I={gens};\n"),
    };
    let timing = if reps == 0 {
        format!("while(1){{t=rtimer;for(i=1;i<=k;i++){{G={call};}}t=rtimer-t;if(t>=50||k>=1000000){{break;}}k=k*4;}}")
    } else {
        format!("k={reps};t=rtimer;for(i=1;i<=k;i++){{G={call};}}t=rtimer-t;")
    };
    let print = if basis { "short=0;\nfor(i=1;i<=size(G);i++){print(\"poly \"+string(G[i]));}\n" } else { "" };
    let script = format!(
        "system(\"--ticks-per-sec\",1000);\n{lib}{rings}int k=1; int i; int t; ideal G;\n{timing}\nprint(\"time \"+string(t)+\" \"+string(k));\n{print}quit;\n"
    );
    let (inp, out) = (s.file("sing"), s.file("sing.out"));
    std::fs::write(&inp, script).map_err(|e| e.to_string())?;
    run(Command::new(exe).arg("-q"), Some(&inp), &out, secs)?;
    let text = std::fs::read_to_string(&out).map_err(|e| e.to_string())?;
    let mut time = None;
    let mut polys = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("time ") {
            let mut w = rest.split_whitespace();
            let ms: f64 = w.next().and_then(|x| x.parse().ok()).ok_or("no time")?;
            let k: u64 = w.next().and_then(|x| x.parse().ok()).ok_or("no repetitions")?;
            time = Some((ms * 1.0e6 / k as f64, k));
        } else if let Some(p) = line.strip_prefix("poly ") {
            polys.push(p.to_string());
        }
    }
    let (ns, k) = time.ok_or_else(|| format!("Singular printed no time: {}", text.lines().next().unwrap_or("")))?;
    Ok((ns, k, polys))
}

/// One run of msolve (`-t 1` and `args`): the elapsed time of the process in ns, and the
/// elements of the output where `basis` asks for them.
pub fn msolve_run(exe: &Path, s: &System, args: &[&str], basis: bool, secs: u64) -> Result<(f64, Vec<String>), String> {
    let (inp, out) = (s.file("ms"), s.file("ms.out"));
    let text = format!("{}\n{}\n{}\n", s.vars(), s.characteristic, s.polys.join(",\n"));
    std::fs::write(&inp, text).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&out);
    let ns = run(Command::new(exe).args(["-t", "1"]).args(args).arg("-f").arg(&inp).arg("-o").arg(&out), None, &s.file("ms.log"), secs)?;
    let mut polys = Vec::new();
    if basis {
        let text = std::fs::read_to_string(&out).map_err(|e| e.to_string())?;
        let body: String = text.lines().filter(|l| !l.starts_with('#')).collect();
        let body = body.trim().trim_end_matches(':').trim().trim_start_matches('[').trim_end_matches(']');
        polys = body.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect();
    }
    Ok((ns, polys))
}

/// What msolve wrote in its last run on the system.
pub fn msolve_text(s: &System) -> Result<String, String> {
    std::fs::read_to_string(s.file("ms.out")).map_err(|e| e.to_string())
}

/// The elapsed time of msolve on one variable and one generator, in ns: the median of 9 runs.
pub fn msolve_floor(exe: &Path, characteristic: u64, args: &[&str]) -> Result<f64, String> {
    let s = System { tag: format!("floor{characteristic}"), nv: 1, characteristic, polys: vec!["x0".into()] };
    let mut t = Vec::new();
    for _ in 0..9 {
        t.push(msolve_run(exe, &s, args, false, 20)?.0);
    }
    Ok(measured(&mut t).median)
}

/// A call of sympy_bench.py: the operation `op` on the operands, with the integer `k` (the
/// exponent of `pow`; the samples are the script's).
pub struct Py<T: Co> {
    pub tag: String,
    pub op: &'static str,
    pub k: u64,
    pub ins: Vec<MPolynomial<T>>,
}

fn script() -> PathBuf {
    match std::env::var_os("MB_SCRIPTS") {
        Some(d) => PathBuf::from(d).join("sympy_bench.py"),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("sympy_bench.py"),
    }
}

impl<T: Co> Py<T> {
    /// The medians and the results, as polynomials of `ring`.
    pub fn run(&self, ring: &Ring<T>, o: &Opts) -> Result<(Measured, Vec<MPolynomial<T>>), String> {
        let order = match ring.order() {
            a::math::mpoly::Order::Lex => "lex",
            a::math::mpoly::Order::GradedLex => "grlex",
            a::math::mpoly::Order::GradedRevLex => "grevlex",
            other => return Err(format!("no SymPy order for {other:?}")),
        };
        let domain = match T::KIND {
            0 => "ZZ".to_string(),
            1 => "QQ".to_string(),
            _ => ring.characteristic().to_string(),
        };
        let mut spec = format!("op {}\nvars {}\norder {order}\ndomain {domain}\nk {}\nsamples {}\n", self.op, ring.variables(), self.k, o.ext_samples);
        for p in &self.ins {
            spec.push_str(&format!("poly {}\n", text_of(p)));
        }
        let (inp, out) = (work().join(format!("{}.py.in", self.tag)), work().join(format!("{}.py.out", self.tag)));
        std::fs::write(&inp, spec).map_err(|e| e.to_string())?;
        run(Command::new(python()).arg(script()).arg(&inp), None, &out, o.timeout)?;
        let text = std::fs::read_to_string(&out).map_err(|e| e.to_string())?;
        let mut m = None;
        let mut polys = Vec::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("ns ") {
                let w: Vec<f64> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                if w.len() == 4 {
                    m = Some(Measured { median: w[0], q25: w[1], q75: w[2], samples: w[3] as usize });
                }
            } else if let Some(p) = line.strip_prefix("poly ") {
                polys.push(parse_poly(ring, p)?);
            }
        }
        Ok((m.ok_or("SymPy printed no time")?, polys))
    }
}
