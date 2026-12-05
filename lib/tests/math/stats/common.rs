//! The checks of the distributions against their reference data (`data/gen_stats.py`, mpmath at
//! 256 bits, in the format of the special-function data).
//!
//! A bound is in ulps of the result's type, and each check returns the errors it measured, so
//! that a test can be run with `--nocapture` to see how far below its bounds it is.

#![allow(dead_code)]

pub use crate::special::common::{Case, F32, F64, Prec, cases, ulps};

/// Where a function's largest error is: the arguments, the result and the reference.
type Worst = (Vec<f64>, f64, (f64, f64));

/// The cases of a data file; every 97th and the last under Miri.
pub fn load(text: &str) -> Vec<Case> {
    if !cfg!(miri) {
        let all = cases(text);
        assert!(!all.is_empty(), "no cases");
        return all;
    }
    // Under Miri one line in 97 and the last, chosen before parsing, which is most of the cost.
    let data = |l: &&str| !l.trim().is_empty() && !l.starts_with('#');
    let last = text.lines().filter(data).count().saturating_sub(1);
    let kept: Vec<&str> = text
        .lines()
        .filter(data)
        .enumerate()
        .filter(|(i, _)| i % 97 == 0 || *i == last)
        .map(|(_, l)| l)
        .collect();
    let all = cases(&kept.join("\n"));
    assert!(!all.is_empty(), "no cases");
    all
}

/// Checks the functions `f` returns, in the order of the file's references, each to its bound
/// in ulps; returns the largest error of each.
#[track_caller]
pub fn check(
    name: &str,
    text: &str,
    p: Prec,
    bounds: &[f64],
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    check_in_units(name, text, p, bounds, f, |_, _| 1.0)
}

/// As [`check`], the error of function `i` of a case in units of `unit(case, i)` ulps: for a
/// function whose result carries the rounding of an earlier step times a condition number.
#[track_caller]
pub fn check_in_units(
    name: &str,
    text: &str,
    p: Prec,
    bounds: &[f64],
    f: impl Fn(&[f64]) -> Vec<f64>,
    unit: impl Fn(&Case, usize) -> f64,
) -> Vec<f64> {
    let mut worst = vec![0.0f64; bounds.len()];
    let mut at: Vec<Option<Worst>> = vec![None; bounds.len()];
    for c in load(text) {
        let got = f(&c.args);
        assert_eq!(
            got.len(),
            bounds.len(),
            "{name}: the functions and the bounds"
        );
        assert!(c.refs.len() >= got.len(), "{name}: too few references");
        for (i, g) in got.iter().enumerate() {
            let e = ulps(*g, c.refs[i], p) / unit(&c, i).max(1.0);
            if e > worst[i] || e.is_nan() {
                worst[i] = e;
                at[i] = Some((c.args.clone(), *g, c.refs[i]));
            }
        }
    }
    println!("{name}: {worst:.3?} ulps");
    for (i, (w, b)) in worst.iter().zip(bounds).enumerate() {
        assert!(
            w <= b,
            "{name}: function {i}: {w:.3} ulps > {b} at {:?}",
            at[i]
        );
    }
    worst
}
