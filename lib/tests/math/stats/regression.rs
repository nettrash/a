//! The regressions against their reference data (`data/gen_f1.py`: the normal equations in
//! arithmetic of 600 bits on the exact values of the floats, the tails from mpmath), and
//! their rules for input that has no fit.
//!
//! A reference file has one case from `case <name>` to `end`, each line `key words…`: see the
//! generator for the keys.

use super::common::{F32, F64, Prec, ulps};
use crate::special::common::ulp;
use a::math::matrix::Matrix;
use a::math::stats::{Real, Regression, correlation, ols, simple_regression, wls};
use std::collections::HashMap;

/// One reference case.
struct Case {
    name: String,
    n: usize,
    k: usize,
    intercept: bool,
    exact: bool,
    /// The design, row after row.
    x: Vec<f64>,
    y: Vec<f64>,
    w: Option<Vec<f64>>,
    level: f64,
    x0: Vec<f64>,
    kappa: f64,
    refs: HashMap<String, Vec<(f64, f64)>>,
}

impl Case {
    fn refs(&self, key: &str) -> &[(f64, f64)] {
        self.refs
            .get(key)
            .unwrap_or_else(|| panic!("{}: no {key}", self.name))
    }
}

fn word(w: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(w, 16).unwrap_or_else(|_| panic!("bad word {w:?}")))
}

/// The cases of a reference file.
fn cases(text: &str) -> Vec<Case> {
    let mut out = Vec::new();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    while let Some(line) = lines.next() {
        let name = line.strip_prefix("case ").expect("a case").to_string();
        let mut raw: HashMap<String, Vec<f64>> = HashMap::new();
        let mut dims = Vec::new();
        for line in lines.by_ref() {
            if line == "end" {
                break;
            }
            let mut parts = line.split_whitespace();
            let key = parts.next().expect("a key");
            if key == "dims" {
                dims = parts.map(|v| v.parse::<usize>().unwrap()).collect();
            } else {
                raw.insert(key.to_string(), parts.map(word).collect());
            }
        }
        let mut take = |key: &str| {
            raw.remove(key)
                .unwrap_or_else(|| panic!("{name}: no {key}"))
        };
        let (x, y, level, x0, kappa) = (
            take("x"),
            take("y"),
            take("level")[0],
            take("x0"),
            take("kappa")[0],
        );
        let w = (dims[3] == 1).then(|| take("w"));
        let refs = raw
            .into_iter()
            .map(|(k, v)| (k, v.chunks(2).map(|p| (p[0], p[1])).collect()))
            .collect();
        out.push(Case {
            name,
            n: dims[0],
            k: dims[1],
            intercept: dims[2] == 1,
            exact: dims[4] == 1,
            x,
            y,
            w,
            level,
            x0,
            kappa,
            refs,
        });
    }
    assert!(!out.is_empty(), "no cases");
    out
}

/// The fit of a case in the type `T`.
fn fit_of<T: Real>(c: &Case) -> Regression<T> {
    let t = |v: &[f64]| v.iter().map(|x| T::from_f64(*x)).collect::<Vec<T>>();
    let x = Matrix::from_row_major(c.n, c.k, t(&c.x));
    let fit = match &c.w {
        Some(w) => wls(&x, &t(&c.y), &t(w), c.intercept),
        None => ols(&x, &t(&c.y), c.intercept),
    };
    fit.unwrap_or_else(|| panic!("{}: no fit", c.name))
}

/// The largest errors of a set of cases, each in its own unit: see `measure`.
#[derive(Debug, Default)]
struct Worst {
    beta: f64,
    fitted: f64,
    resid: f64,
    sums: f64,
    r2: f64,
    f: f64,
    f_p: f64,
    se: f64,
    t: f64,
    p: f64,
    cov: f64,
    leverage: f64,
    ci: f64,
    pred: f64,
}

fn raise(slot: &mut f64, e: f64, name: &str, what: &str, bound: f64) {
    assert!(e <= bound, "{name}: {what}: {e:.3} > {bound}");
    if e > *slot {
        *slot = e;
    }
}

/// `2⁻⁵³`, half the distance from 1 to the next `f64`.
const U: f64 = 1.0 / (1u64 << 53) as f64;

/// The bounds of the errors, in the units of `measure`.
struct Bounds {
    beta: f64,
    fitted: f64,
    resid: f64,
    sums: f64,
    r2: f64,
    f: f64,
    f_p: f64,
    se: f64,
    t: f64,
    p: f64,
    cov: f64,
    leverage: f64,
    ci: f64,
    pred: f64,
}

/// Measures one case against its references and raises the worst errors.
///
/// The units, with `κ` the condition number of the scaled design and `c = 1 + κ·2⁻⁵³/ε`
/// (`ε` half the spacing of the result type at 1: the part of an ulp that the decomposition's
/// own error `κ·2⁻⁵³` is):
///
/// * the coefficients, the fitted values, the sums of squares, `σ̂`, R², adjusted R² and F:
///   ulps;
/// * the residuals: ulps of the residual, or of `2⁻³⁰` of the response where that is more;
/// * the standard errors, the t statistics, the confidence intervals (in ulps of the larger
///   end) and the prediction with its intervals: `c` ulps;
/// * the p-values: `c` ulps times `1 +` the condition of the p-value in its statistic;
/// * the covariances: `c` ulps of `√(cᵢᵢ·cⱼⱼ)`;
/// * the leverages: `c` ulps of 1.
fn measure<T: Real>(c: &Case, p: Prec, bounds: &Bounds, worst: &mut Worst) {
    let fit = fit_of::<T>(c);
    let name = &c.name;
    let eps = if p.bits == 24 {
        1.0 / (1u64 << 24) as f64
    } else {
        U
    };
    let unit = 1.0 + c.kappa * U / eps;
    let f = |v: T| v.to_f64();
    let count = c.k + usize::from(c.intercept);
    assert_eq!(fit.parameters(), count, "{name}");
    assert_eq!(fit.has_intercept(), c.intercept, "{name}");
    let used =
        c.w.as_ref()
            .map_or(c.n, |w| w.iter().filter(|w| **w > 0.0).count());
    assert_eq!(fit.observations(), used, "{name}");
    assert_eq!(fit.df_residual(), used - count, "{name}");

    let beta = c.refs("beta");
    let largest = beta.iter().fold(0.0f64, |m, b| m.max(b.0.abs()));
    for (j, (got, want)) in fit.coefficients().iter().zip(beta).enumerate() {
        if c.exact {
            // A fit without error: the coefficients to the last place of the largest.
            let e = (f(*got) - want.0).abs() / (largest * 2.0 * eps);
            raise(&mut worst.beta, e, name, &format!("beta {j}"), bounds.beta);
        } else {
            let e = ulps(f(*got), *want, p);
            raise(&mut worst.beta, e, name, &format!("beta {j}"), bounds.beta);
        }
    }
    let top = c.y.iter().fold(0.0f64, |m, y| m.max(y.abs()));
    for (i, (got, want)) in fit.fitted().iter().zip(c.refs("fitted")).enumerate() {
        let e = ((f(*got) - want.0) - want.1).abs() / ulp_of(want.0.abs().max(top * eps), p);
        raise(
            &mut worst.fitted,
            e,
            name,
            &format!("fitted {i}"),
            bounds.fitted,
        );
    }
    for (i, (got, want)) in fit.residuals().iter().zip(c.refs("resid")).enumerate() {
        let floor = top / (1u64 << 30) as f64;
        let e = ((f(*got) - want.0) - want.1).abs() / ulp_of(want.0.abs().max(floor), p);
        raise(
            &mut worst.resid,
            e,
            name,
            &format!("resid {i}"),
            bounds.resid,
        );
    }
    if c.exact {
        // No error to estimate: the residual sum of squares is nothing beside the total.
        let tss = f(fit.tss());
        assert!(f(fit.rss()) <= tss * eps * eps || tss == 0.0, "{name}: rss");
        return;
    }

    let s = c.refs("scalars");
    for (what, got, want) in [
        ("rss", f(fit.rss()), s[0]),
        ("tss", f(fit.tss()), s[1]),
        ("sigma", f(fit.sigma()), s[2]),
    ] {
        raise(&mut worst.sums, ulps(got, want, p), name, what, bounds.sums);
    }
    for (what, got, want) in [
        ("r2", f(fit.r_squared()), s[3]),
        ("adj", f(fit.adj_r_squared()), s[4]),
    ] {
        raise(&mut worst.r2, ulps(got, want, p), name, what, bounds.r2);
    }
    if s[5].0.is_nan() {
        assert!(f(fit.f_statistic()).is_nan() && f(fit.f_p_value()).is_nan());
    } else {
        let e = ulps(f(fit.f_statistic()), s[5], p);
        raise(&mut worst.f, e, name, "f", bounds.f);
        let e = ulps(f(fit.f_p_value()), s[6], p) / (1.0 + s[7].0);
        raise(&mut worst.f_p, e, name, "f p-value", bounds.f_p);
    }

    let pairs = |key: &str| c.refs(key).to_vec();
    for (j, (got, want)) in fit.std_errors().iter().zip(pairs("se")).enumerate() {
        let e = ulps(f(*got), want, p) / unit;
        raise(&mut worst.se, e, name, &format!("se {j}"), bounds.se);
    }
    for (j, (got, want)) in fit.t_statistics().iter().zip(pairs("t")).enumerate() {
        let e = ulps(f(*got), want, p) / unit;
        raise(&mut worst.t, e, name, &format!("t {j}"), bounds.t);
    }
    let conds = pairs("pcond");
    for (j, (got, want)) in fit.p_values().iter().zip(pairs("p")).enumerate() {
        let e = ulps(f(*got), want, p) / (unit * (1.0 + conds[j].0));
        raise(&mut worst.p, e, name, &format!("p {j}"), bounds.p);
    }
    let cov = fit.covariance();
    let want = pairs("cov");
    for i in 0..count {
        for j in 0..count {
            let scale = want[i * count + i].0.sqrt() * want[j * count + j].0.sqrt();
            let r = want[i * count + j];
            let (least, most) = if p.bits == 24 {
                (f32::MIN_POSITIVE as f64, f32::MAX as f64)
            } else {
                (f64::MIN_POSITIVE, f64::MAX)
            };
            let normal = |v: f64| v >= least && v <= most;
            if normal(want[i * count + i].0) && normal(want[j * count + j].0) {
                let e = ((f(cov[(i, j)]) - r.0) - r.1).abs() / ulp_of(scale, p) / unit;
                raise(&mut worst.cov, e, name, &format!("cov {i} {j}"), bounds.cov);
            } else {
                // A variance beyond the range of the type: the element by itself, which is
                // that infinity or a difference of products.
                let e = ulps(f(cov[(i, j)]), r, p) / unit;
                assert!(e <= 64.0, "{name}: cov {i} {j}: {e}");
            }
            assert_eq!(
                f(cov[(i, j)]),
                f(cov[(j, i)]),
                "{name}: the covariance is symmetric"
            );
        }
    }
    let leverage = fit.leverage();
    assert_eq!(leverage.len(), c.n);
    for (i, (got, want)) in leverage.iter().zip(pairs("leverage")).enumerate() {
        let e = ((f(*got) - want.0) - want.1).abs() / eps / unit;
        raise(
            &mut worst.leverage,
            e,
            name,
            &format!("leverage {i}"),
            bounds.leverage,
        );
        assert!((0.0..=1.0).contains(&f(*got)), "{name}: leverage {i}");
    }
    let ci = fit.confidence_intervals(T::from_f64(c.level)).unwrap();
    for (j, (got, want)) in ci.iter().zip(pairs("ci").chunks(2)).enumerate() {
        let wide = want[0].0.abs().max(want[1].0.abs());
        for (g, r) in [(got.lower, want[0]), (got.upper, want[1])] {
            let e = ((f(g) - r.0) - r.1).abs() / ulp_of(wide, p) / unit;
            raise(&mut worst.ci, e, name, &format!("ci {j}"), bounds.ci);
        }
    }
    let x0: Vec<T> = c.x0.iter().map(|v| T::from_f64(*v)).collect();
    let at = fit.predict_interval(&x0, T::from_f64(c.level)).unwrap();
    let want = pairs("pred");
    assert_eq!(f(fit.predict(&x0).unwrap()), f(at.value), "{name}");
    // The value is a sum of products of the coefficients, which may cancel: in ulps of the
    // largest of its terms.
    let terms = c.x0.iter().zip(&beta[usize::from(c.intercept)..]);
    let size = terms.fold(want[0].0.abs(), |m, (x, b)| m.max((x * b.0).abs()));
    let e = ((f(at.value) - want[0].0) - want[0].1).abs() / ulp_of(size, p);
    raise(&mut worst.pred, e, name, "prediction", bounds.pred);
    let e = ulps(f(at.std_error), want[1], p) / unit;
    raise(&mut worst.pred, e, name, "prediction error", bounds.pred);
    let wide = want[4].0.abs().max(want[5].0.abs()).max(size);
    for (what, g, r) in [
        ("conf lower", at.confidence.lower, want[2]),
        ("conf upper", at.confidence.upper, want[3]),
        ("pred lower", at.prediction.lower, want[4]),
        ("pred upper", at.prediction.upper, want[5]),
    ] {
        let e = ((f(g) - r.0) - r.1).abs() / ulp_of(wide, p) / unit;
        raise(&mut worst.pred, e, name, what, bounds.pred);
    }
}

/// The unit in the last place of `x` in the precision `p`.
fn ulp_of(x: f64, p: Prec) -> f64 {
    ulp(x, p)
}

/// Whether a case is small enough for Miri.
fn kept(c: &Case) -> bool {
    !cfg!(miri) || c.n <= 12
}

fn run<T: Real>(text: &str, p: Prec, bounds: &Bounds) -> Worst {
    let mut worst = Worst::default();
    for c in cases(text).iter().filter(|c| kept(c)) {
        measure::<T>(c, p, bounds, &mut worst);
    }
    println!("{worst:#?}");
    worst
}

#[test]
fn reference_f64() {
    let bounds = Bounds {
        beta: 1.0,
        fitted: 1.0,
        resid: 1.0,
        sums: 1.0,
        r2: 1.0,
        f: 1.0,
        f_p: 2.0,
        se: 2.5,
        t: 2.5,
        p: 2.5,
        cov: 4.0,
        leverage: 2.5,
        ci: 2.5,
        pred: 2.5,
    };
    run::<f64>(include_str!("data/regression_f64.txt"), F64, &bounds);
}

#[test]
fn reference_f32() {
    let bounds = Bounds {
        beta: 0.6,
        fitted: 0.6,
        resid: 0.6,
        sums: 0.6,
        r2: 0.6,
        f: 0.6,
        f_p: 0.8,
        se: 0.6,
        t: 0.6,
        p: 0.8,
        cov: 0.6,
        leverage: 0.6,
        ci: 0.6,
        pred: 0.6,
    };
    run::<f32>(include_str!("data/regression_f32.txt"), F32, &bounds);
}

/// Small deterministic xorshift generator: a value in `[-1/2, 1/2)`.
fn uniform(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// A design of `n` rows and `k` columns with a response that depends on it.
fn sample(n: usize, k: usize, seed: u64) -> (Matrix<f64>, Vec<f64>) {
    let mut s = seed | 1;
    let x = Matrix::from_fn(n, k, |_, j| 4.0 * uniform(&mut s) + j as f64);
    let y = (0..n)
        .map(|i| {
            let line: f64 = (0..k).map(|j| (j as f64 - 1.5) * x[(i, j)]).sum();
            2.0 + line + uniform(&mut s)
        })
        .collect();
    (x, y)
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()) || a == b
}

/// What has no fit is `None`.
#[test]
fn no_fit() {
    let (x, y) = sample(10, 2, 1);
    let w = vec![1.0; 10];
    assert!(ols(&x, &y, true).is_some());
    assert!(wls(&x, &y, &w, true).is_some());
    // Sizes that do not match.
    assert!(ols(&x, &y[..9], true).is_none());
    assert!(wls(&x, &y, &w[..9], true).is_none());
    assert!(simple_regression(&y, &y[..9]).is_none());
    // Nothing to fit.
    let none = Matrix::<f64>::from_column_major(10, 0, Vec::new());
    assert!(ols(&none, &y, false).is_none());
    assert_eq!(ols(&none, &y, true).unwrap().parameters(), 1);
    // No degree of freedom left: n ≤ p.
    for n in 0..=3 {
        let (x, y) = sample(n, 2, 2);
        assert!(ols(&x, &y, true).is_none(), "{n} rows, 3 coefficients");
    }
    let (x3, y3) = sample(3, 2, 2);
    assert!(ols(&x3, &y3, false).is_some());
    assert!(simple_regression(&[1.0_f64, 2.0], &[1.0, 3.0]).is_none());
    assert!(simple_regression::<f64>(&[], &[]).is_none());
    // The observations of weight 0 do not count.
    let mut some = vec![0.0; 10];
    some[..3].fill(1.0);
    assert!(wls(&x, &y, &some, true).is_none());
    some[3] = 1e-300;
    assert!(wls(&x, &y, &some, true).is_some());
    assert!(wls(&x, &y, &[0.0; 10], true).is_none());
    // Data that are not finite, and weights that are no weights.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut xb = x.clone();
        xb[(4, 1)] = bad;
        assert!(ols(&xb, &y, true).is_none());
        let mut yb = y.clone();
        yb[7] = bad;
        assert!(ols(&x, &yb, true).is_none());
        assert!(wls(&x, &yb, &w, false).is_none());
        let mut wb = w.clone();
        wb[2] = bad;
        assert!(wls(&x, &y, &wb, true).is_none());
        assert!(simple_regression(&yb, &y).is_none());
        assert!(simple_regression(&y, &yb).is_none());
    }
    let mut negative = w.clone();
    negative[5] = -1.0;
    assert!(wls(&x, &y, &negative, true).is_none());
    negative[5] = -0.0;
    assert!(wls(&x, &y, &negative, true).is_some());
    // An abscissa that does not vary.
    assert!(simple_regression(&[2.0_f64; 5], &y[..5]).is_none());
    // In `f32` as well.
    let x32 = x.map(|v| *v as f32);
    let y32: Vec<f32> = y.iter().map(|v| *v as f32).collect();
    assert!(ols(&x32, &y32, true).is_some());
    assert!(ols(&x32, &y32[..9], true).is_none());
}

/// A design whose columns depend on each other is refused, whatever the dependence and the
/// units; one that is only close to it is fitted.
#[test]
fn dependent_columns_are_refused() {
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    let rows: &[usize] = if cfg!(miri) {
        &[5, 12]
    } else {
        &[3, 5, 12, 40, 150, 600, 2500]
    };
    for &n in rows {
        for k in [2usize, 3, 5, 9, 16] {
            if k + 1 >= n || (cfg!(miri) && k > 5) {
                continue;
            }
            for kind in 0..6 {
                let mut columns: Vec<Vec<f64>> = (0..k)
                    .map(|j| {
                        let scale = [1.0, 1e-7, 3e5, 1e150][j % 4];
                        (0..n).map(|_| scale * (uniform(&mut s) + 0.1)).collect()
                    })
                    .collect();
                let mut intercept = false;
                match kind {
                    // A column twice, in other units.
                    0 => columns[k - 1] = columns[0].iter().map(|v| v * 1e-9).collect(),
                    // A sum of the others.
                    1 => {
                        columns[k - 1] = (0..n)
                            .map(|i| (0..k - 1).map(|j| columns[j][i] * (j as f64 + 0.3)).sum())
                            .collect();
                    }
                    // A constant beside the intercept.
                    2 => {
                        columns[k / 2] = vec![7.5; n];
                        intercept = true;
                    }
                    // Two constants.
                    3 => {
                        columns[0] = vec![1.0; n];
                        columns[k - 1] = vec![-3.0; n];
                    }
                    // A column of zeros.
                    4 => columns[k / 2] = vec![0.0; n],
                    // The first column again in the middle.
                    _ => columns[k / 2] = columns[0].clone(),
                }
                if kind == 5 && k / 2 == 0 {
                    continue;
                }
                let x = Matrix::from_columns(&columns);
                let y: Vec<f64> = (0..n).map(|_| uniform(&mut s)).collect();
                assert!(ols(&x, &y, intercept).is_none(), "{n} × {k}, kind {kind}");
                let w: Vec<f64> = (0..n).map(|_| uniform(&mut s) + 1.0).collect();
                if kind != 1 {
                    assert!(
                        wls(&x, &y, &w, intercept).is_none(),
                        "{n} × {k}, kind {kind}"
                    );
                }
            }
        }
    }
    // Close to dependent, and fitted: a column a millionth of its length from another.
    let (mut x, y) = sample(30, 3, 5);
    for i in 0..30 {
        x[(i, 2)] = x[(i, 0)] * (1.0 + 1e-6 * (i as f64 - 14.0));
    }
    assert!(ols(&x, &y, true).is_some());
}

/// Equal weights are no weights, a common factor of the weights changes the scale alone, and
/// an observation of weight 0 is one that is not there.
#[test]
fn weights() {
    let (x, y) = sample(if cfg!(miri) { 9 } else { 40 }, 3, 7);
    let n = y.len();
    let plain = ols(&x, &y, true).unwrap();
    let ones = wls(&x, &y, &vec![1.0; n], true).unwrap();
    assert_eq!(plain.coefficients(), ones.coefficients());
    assert_eq!(plain.std_errors(), ones.std_errors());
    assert_eq!(plain.p_values(), ones.p_values());
    assert_eq!(plain.residuals(), ones.residuals());
    assert_eq!(plain.rss(), ones.rss());
    assert_eq!(plain.r_squared(), ones.r_squared());
    assert_eq!(plain.covariance(), ones.covariance());
    assert_eq!(plain.leverage(), ones.leverage());
    // A power of two is exact: the same coefficients and errors, and σ̂ twice as large.
    let fours = wls(&x, &y, &vec![4.0; n], true).unwrap();
    assert_eq!(plain.coefficients(), fours.coefficients());
    assert_eq!(plain.std_errors(), fours.std_errors());
    assert_eq!(plain.t_statistics(), fours.t_statistics());
    assert_eq!(plain.covariance(), fours.covariance());
    assert_eq!(2.0 * plain.sigma(), fours.sigma());
    assert_eq!(4.0 * plain.rss(), fours.rss());
    assert_eq!(4.0 * plain.tss(), fours.tss());
    assert_eq!(plain.f_statistic(), fours.f_statistic());
    // Any other factor to the last places.
    let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64).collect();
    let thirds: Vec<f64> = w.iter().map(|w| w / 3.0).collect();
    let (a, b) = (
        wls(&x, &y, &w, true).unwrap(),
        wls(&x, &y, &thirds, true).unwrap(),
    );
    for j in 0..4 {
        assert!(close(a.coefficients()[j], b.coefficients()[j], 1e-13));
        assert!(close(a.std_errors()[j], b.std_errors()[j], 1e-13));
    }
    assert!(close(a.rss(), 3.0 * b.rss(), 1e-14));
    // The prediction interval is of an observation of weight 1.
    let row = [1.0, 2.0, 3.0];
    let (pa, pb) = (
        a.predict_interval(&row, 0.9).unwrap(),
        b.predict_interval(&row, 0.9).unwrap(),
    );
    assert!(close(pa.confidence.width(), pb.confidence.width(), 1e-12));
    assert!(pb.prediction.width() < pa.prediction.width());

    // Weights of 0 against the rows left out.
    let mut zeroed = w.clone();
    let mut kept_rows = Vec::new();
    for (i, w) in zeroed.iter_mut().enumerate() {
        if i % 4 == 1 {
            *w = 0.0;
        } else {
            kept_rows.push(i);
        }
    }
    let part = Matrix::from_fn(kept_rows.len(), 3, |i, j| x[(kept_rows[i], j)]);
    let y_part: Vec<f64> = kept_rows.iter().map(|&i| y[i]).collect();
    let w_part: Vec<f64> = kept_rows.iter().map(|&i| w[i]).collect();
    let whole = wls(&x, &y, &zeroed, true).unwrap();
    let fewer = wls(&part, &y_part, &w_part, true).unwrap();
    assert_eq!(whole.observations(), kept_rows.len());
    assert_eq!(whole.df_residual(), fewer.df_residual());
    for j in 0..4 {
        assert!(close(
            whole.coefficients()[j],
            fewer.coefficients()[j],
            1e-13
        ));
        assert!(close(whole.std_errors()[j], fewer.std_errors()[j], 1e-13));
        assert!(close(whole.p_values()[j], fewer.p_values()[j], 1e-11));
    }
    assert!(close(whole.rss(), fewer.rss(), 1e-13));
    assert!(close(whole.r_squared(), fewer.r_squared(), 1e-13));
    assert!(close(whole.f_statistic(), fewer.f_statistic(), 1e-12));
    let leverage = whole.leverage();
    assert_eq!(whole.residuals().len(), n);
    for i in 0..n {
        if zeroed[i] == 0.0 {
            assert_eq!(leverage[i], 0.0);
            // Still predicted.
            let row: Vec<f64> = x.row(i).copied().collect();
            assert!(close(
                whole.fitted()[i],
                whole.predict(&row).unwrap(),
                1e-14
            ));
            assert!(close(whole.residuals()[i], y[i] - whole.fitted()[i], 1e-9));
        }
    }
}

/// The units of the variables do not matter: powers of two move the results exactly.
#[test]
fn units() {
    let (x, y) = sample(if cfg!(miri) { 8 } else { 25 }, 2, 11);
    let base = ols(&x, &y, true).unwrap();
    let scaled = Matrix::from_fn(x.rows(), 2, |i, j| x[(i, j)] * [1024.0, 0.125][j]);
    let y8: Vec<f64> = y.iter().map(|v| v * 8.0).collect();
    let other = ols(&scaled, &y8, true).unwrap();
    let factor = [8.0, 8.0 / 1024.0, 8.0 / 0.125];
    for (j, by) in factor.iter().enumerate() {
        assert_eq!(base.coefficients()[j] * by, other.coefficients()[j]);
        assert_eq!(base.std_errors()[j] * by, other.std_errors()[j]);
        assert_eq!(base.t_statistics()[j], other.t_statistics()[j]);
        assert_eq!(base.p_values()[j], other.p_values()[j]);
    }
    assert_eq!(base.r_squared(), other.r_squared());
    assert_eq!(base.adj_r_squared(), other.adj_r_squared());
    assert_eq!(base.f_statistic(), other.f_statistic());
    assert_eq!(base.sigma() * 8.0, other.sigma());
    assert_eq!(base.rss() * 64.0, other.rss());
    assert_eq!(base.leverage(), other.leverage());
    let (c, d) = (base.covariance(), other.covariance());
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(c[(i, j)] * factor[i] * factor[j], d[(i, j)]);
        }
    }
}

/// What the parts of a fit have to do with each other.
#[test]
fn identities() {
    let sizes: &[(usize, usize)] = if cfg!(miri) {
        &[(7, 2)]
    } else {
        &[(7, 2), (30, 4), (300, 6), (700, 9)]
    };
    for &(n, k) in sizes {
        for intercept in [true, false] {
            let (x, y) = sample(n, k, 3 + n as u64);
            let fit = ols(&x, &y, intercept).unwrap();
            let p = k + usize::from(intercept);
            assert_eq!((fit.parameters(), fit.observations()), (p, n));
            assert_eq!(fit.df_residual(), n - p);
            assert_eq!(fit.df_model(), k);
            // The leverages sum to the number of coefficients, and the residuals are
            // orthogonal to the columns.
            let h: f64 = fit.leverage().iter().sum();
            assert!((h - p as f64).abs() < 1e-12 * p as f64, "{n} × {k}: {h}");
            let top = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for j in 0..k {
                let dot: f64 = fit
                    .residuals()
                    .iter()
                    .zip(x.column(j))
                    .map(|(e, v)| e * v)
                    .sum();
                assert!(
                    dot.abs() < 1e-11 * top * n as f64,
                    "{n} × {k}: column {j}: {dot}"
                );
            }
            for i in (0..n).step_by(n / 5) {
                let row: Vec<f64> = x.row(i).copied().collect();
                assert_eq!(fit.predict(&row).unwrap(), fit.fitted()[i]);
                assert!(close(fit.fitted()[i] + fit.residuals()[i], y[i], 1e-15));
                let at = fit.predict_interval(&row, 0.95).unwrap();
                // The variance of a fitted value is σ̂² times its leverage.
                let from_leverage = fit.sigma() * fit.leverage()[i].sqrt();
                assert!(close(at.std_error, from_leverage, 1e-11));
                assert!(at.prediction.lower < at.confidence.lower);
                assert!(at.confidence.upper < at.prediction.upper);
            }
            // The standard errors are the roots of the diagonal of the covariance, and the
            // intervals are about the coefficients.
            let cov = fit.covariance();
            let ci = fit.confidence_intervals(0.95).unwrap();
            let wide = fit.confidence_intervals(0.99).unwrap();
            for j in 0..p {
                assert!(close(cov[(j, j)].sqrt(), fit.std_errors()[j], 1e-15));
                assert!(close(
                    fit.coefficients()[j] / fit.std_errors()[j],
                    fit.t_statistics()[j],
                    1e-15
                ));
                assert!(ci[j].contains(fit.coefficients()[j]));
                assert!(wide[j].lower < ci[j].lower && ci[j].upper < wide[j].upper);
                // A coefficient whose interval at 95 % holds 0 has a p-value above 5 %.
                assert_eq!(ci[j].contains(0.0), fit.p_values()[j] > 0.05);
            }
            assert!(close(
                fit.sigma() * fit.sigma() * (n - p) as f64,
                fit.rss(),
                1e-15
            ));
            assert!(close(1.0 - fit.rss() / fit.tss(), fit.r_squared(), 1e-12));
            assert!(fit.adj_r_squared() < fit.r_squared());
            assert!(fit.predict(&vec![0.0; k + 1]).is_none());
            assert!(fit.predict_interval(&vec![0.0; k + 1], 0.95).is_none());
            assert!(fit.predict_interval(&vec![0.0; k], 1.0).is_none());
            assert!(fit.confidence_intervals(0.0).is_none());
            assert!(fit.confidence_intervals(f64::NAN).is_none());
        }
    }
}

/// The straight line is the fit of one column with an intercept.
#[test]
fn simple_regression_is_ols() {
    let (x, y) = sample(if cfg!(miri) { 6 } else { 50 }, 1, 19);
    let line = simple_regression(x.column(0), &y).unwrap();
    let fit = ols(&x, &y, true).unwrap();
    assert_eq!(line.intercept, fit.coefficients()[0]);
    assert_eq!(line.slope, fit.coefficients()[1]);
    assert_eq!(line.intercept_error, fit.std_errors()[0]);
    assert_eq!(line.slope_error, fit.std_errors()[1]);
    assert_eq!(line.p_value, fit.p_values()[1]);
    assert_eq!(line.sigma, fit.sigma());
    assert_eq!(Some(line.r), correlation(x.column(0), &y));
    assert!(close(line.r * line.r, fit.r_squared(), 1e-14));
    // One variable: F is the square of its t, with the same p-value.
    let t = fit.t_statistics()[1];
    assert!(close(t * t, fit.f_statistic(), 1e-13));
    assert!(close(fit.p_values()[1], fit.f_p_value(), 1e-12));
    // A line without error, and one that falls.
    let exact = simple_regression(&[1.0_f64, 2.0, 3.0, 4.0], &[7.0, 5.0, 3.0, 1.0]).unwrap();
    assert_eq!((exact.slope, exact.intercept, exact.r), (-2.0, 9.0, -1.0));
    assert_eq!(
        (exact.slope_error, exact.sigma, exact.p_value),
        (0.0, 0.0, 0.0)
    );
    let single = simple_regression(&[1.0_f32, 2.0, 3.0, 4.0], &[7.0, 5.0, 3.0, 1.5]).unwrap();
    assert!((single.slope - -1.85).abs() < 1e-6 && (single.intercept - 8.75).abs() < 1e-6);
}

/// The model of the constant alone, a response without variation and a fit without error.
#[test]
fn degenerate_fits() {
    let y = [3.0_f64, 5.0, 4.0, 6.0, 2.0];
    let none = Matrix::<f64>::from_column_major(5, 0, Vec::new());
    let mean = ols(&none, &y, true).unwrap();
    assert_eq!(mean.coefficients(), [4.0]);
    assert_eq!((mean.df_model(), mean.df_residual()), (0, 4));
    assert_eq!(mean.r_squared(), 0.0);
    assert!(mean.f_statistic().is_nan() && mean.f_p_value().is_nan());
    // The standard error of a mean, s/√n.
    let s = a::math::stats::std_dev(&y).unwrap();
    assert!(close(mean.std_errors()[0], s / 5.0_f64.sqrt(), 1e-15));
    assert_eq!(mean.predict(&[]), Some(4.0));
    assert!(mean.leverage().iter().all(|h| close(*h, 0.2, 1e-15)));

    // A response that does not vary: no total sum of squares, no R².
    let x = Matrix::from_columns(&[[1.0_f64, 2.0, 4.0, 8.0, 16.0]]);
    let flat = ols(&x, &[2.5; 5], true).unwrap();
    // The slope is the rounding of a double-double, not 0.
    assert!(flat.coefficients()[0] == 2.5 && flat.coefficients()[1].abs() < 1e-60);
    assert_eq!((flat.rss(), flat.tss(), flat.sigma()), (0.0, 0.0, 0.0));
    assert!(flat.r_squared().is_nan() && flat.adj_r_squared().is_nan());
    assert_eq!(flat.std_errors(), [0.0, 0.0]);
    assert_eq!(flat.residuals(), [0.0; 5]);
    assert!(flat.t_statistics()[0].is_infinite() && flat.p_values()[0] == 0.0);

    // A fit without error.
    let line = ols(&x, &[5.0, 8.0, 14.0, 26.0, 50.0], true).unwrap();
    assert_eq!(line.coefficients(), [2.0, 3.0]);
    assert_eq!(
        (line.rss(), line.r_squared(), line.adj_r_squared()),
        (0.0, 1.0, 1.0)
    );
    assert_eq!(line.residuals(), [0.0; 5]);
    assert!(line.f_statistic().is_infinite() && line.f_p_value() == 0.0);
    assert_eq!(line.p_values(), [0.0, 0.0]);
    let ci = line.confidence_intervals(0.95).unwrap();
    assert_eq!((ci[1].lower, ci[1].upper), (3.0, 3.0));
    // All zeros: nothing to tell from nothing.
    let zero = ols(&x, &[0.0; 5], false).unwrap();
    assert_eq!(zero.coefficients(), [0.0]);
    assert!(zero.r_squared().is_nan());
}

/// An `f32` fit is the `f64` fit of the same data, rounded.
#[test]
fn single_precision_is_the_double_fit_rounded() {
    let (x, y) = sample(if cfg!(miri) { 8 } else { 60 }, 3, 23);
    let x32 = x.map(|v| *v as f32);
    let y32: Vec<f32> = y.iter().map(|v| *v as f32).collect();
    let w32: Vec<f32> = (0..y.len()).map(|i| 0.5 + (i % 3) as f32).collect();
    let wide = wls(
        &x32.map(|v| *v as f64),
        &y32.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        &w32.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        true,
    )
    .unwrap();
    let narrow = wls(&x32, &y32, &w32, true).unwrap();
    let rounded = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    assert_eq!(narrow.coefficients(), rounded(wide.coefficients()));
    assert_eq!(narrow.std_errors(), rounded(wide.std_errors()));
    assert_eq!(narrow.t_statistics(), rounded(wide.t_statistics()));
    assert_eq!(narrow.p_values(), rounded(wide.p_values()));
    assert_eq!(narrow.residuals(), rounded(wide.residuals()));
    assert_eq!(narrow.fitted(), rounded(wide.fitted()));
    assert_eq!(narrow.leverage(), rounded(&wide.leverage()));
    assert_eq!(narrow.rss(), wide.rss() as f32);
    assert_eq!(narrow.sigma(), wide.sigma() as f32);
    assert_eq!(narrow.r_squared(), wide.r_squared() as f32);
    assert_eq!(narrow.f_statistic(), wide.f_statistic() as f32);
    assert_eq!(narrow.f_p_value(), wide.f_p_value() as f32);
    assert_eq!(narrow.covariance(), wide.covariance().map(|v| *v as f32));
}
