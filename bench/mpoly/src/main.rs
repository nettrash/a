//! mpoly-bench: times a::math::mpoly against FLINT, msolve, Singular and SymPy; TSV rows on
//! stdout, progress and MISMATCH lines on stderr.
//!
//! mpoly-bench [--group g1,g2] [--filter text] [--samples n] [--ext-samples n] [--timeout s]
//!             [--long] [--no-sympy] [--list]
//!   --group     arith, gcd, groebner, solve (default: all)
//!   --filter    the cases whose key (group|operation|params) contains the text
//!   --samples   samples of an implementation in the process (21); --ext-samples of a tool
//!               that is a process (9)
//!   --timeout   seconds one run of anything may take (60)
//!   --long      the sizes of minutes too
//!   --list      the cases: "key\toperations"
use mpbench::*;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut groups: Vec<String> = vec!["arith".into(), "gcd".into(), "groebner".into(), "solve".into()];
    let mut filter: Option<String> = None;
    let mut opts = Opts::default();
    let mut list = false;
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].clone();
        let mut value = || {
            i += 1;
            args.get(i).unwrap_or_else(|| panic!("{flag} needs a value")).clone()
        };
        match flag.as_str() {
            "--group" => groups = value().split(',').map(String::from).collect(),
            "--filter" => filter = Some(value()),
            "--samples" => opts.samples = value().parse().unwrap(),
            "--ext-samples" => opts.ext_samples = value().parse().unwrap(),
            "--timeout" => opts.timeout = value().parse().unwrap(),
            "--long" => opts.long = true,
            "--no-sympy" => opts.sympy = false,
            "--list" => list = true,
            a => panic!("unknown argument {a}"),
        }
        i += 1;
    }
    opts.ext_samples = opts.ext_samples.min(opts.samples);
    opts.plain_timeout = opts.plain_timeout.min(opts.timeout);
    let out = std::io::stdout();
    let mut out = out.lock();
    let tasks = tasks(&opts);
    let sel = |d: &TaskDef| groups.iter().any(|g| g == d.group) && filter.as_ref().is_none_or(|f| d.key().contains(f.as_str()));
    if list {
        for d in tasks.iter().filter(|d| sel(d)) {
            writeln!(out, "{}\t{}", d.key(), d.ops.join(",")).unwrap();
        }
        return;
    }
    if !flint::have() {
        eprintln!("mpoly-bench: built without FLINT: its rows are left out");
    }
    if groups.iter().any(|g| g == "groebner" || g == "solve") {
        if tools::msolve().is_none() {
            eprintln!("mpoly-bench: no msolve: its rows are left out");
        }
        if tools::singular().is_none() {
            eprintln!("mpoly-bench: no Singular: its rows are left out");
        }
    }
    if opts.sympy && tools::sympy().is_none() {
        eprintln!("mpoly-bench: no Python with SymPy: its rows are left out");
    }
    std::panic::set_hook(Box::new(|info| eprintln!("panic: {info}")));
    for d in tasks.iter().filter(|d| sel(d)) {
        let t0 = std::time::Instant::now();
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (d.make)(&opts)));
        let Ok(mut task) = made else {
            eprintln!("FAILED {}: ours panics, no row", d.key());
            continue;
        };
        let r = run_task(&mut task, &opts);
        for row in task_rows(d, &task, &r) {
            writeln!(out, "{row}").unwrap();
        }
        out.flush().unwrap();
        eprintln!("{:7.2}s {}", t0.elapsed().as_secs_f64(), d.key());
    }
}
