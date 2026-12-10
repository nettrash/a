//! The quantiles against SciPy's and Boost.Math's values (`data/gen_q.py`).
//!
//! The bounds of `quantile` and `isf` are measured against mpmath in the other files. This is a
//! second opinion at moderate parameters: two libraries that share no code with this one, and
//! tolerances that are theirs, not this library's.

use a::math::stats::{
    Bernoulli, Beta, Binomial, Cauchy, ChiSquared, Continuous, Discrete, DiscreteUniform,
    Exponential, FisherF, Gamma, Geometric, Hypergeometric, Laplace, LogNormal, Logistic,
    NegativeBinomial, Normal, Pareto, Poisson, StudentT, Uniform, Weibull,
};

/// A line of the file: the distribution, its parameters, the probability, and `quantile` and
/// `isf` of SciPy and of Boost.
struct Line<'a> {
    name: &'a str,
    params: Vec<f64>,
    p: f64,
    refs: [Option<[f64; 2]>; 2],
}

fn float(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).expect("a float's bits"))
}

/// The lines of the file; every 23rd under Miri.
fn lines() -> Vec<Line<'static>> {
    let text = include_str!("data/quantile_refs.txt");
    let step = if cfg!(miri) { 23 } else { 1 };
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .step_by(step)
        .map(|l| {
            let (left, right) = l.split_once(" : ").expect("a line with its references");
            let mut left = left.split_whitespace();
            let name = left.next().expect("a name");
            let mut params: Vec<f64> = left.map(float).collect();
            let p = params.pop().expect("a probability");
            let r: Vec<&str> = right.split_whitespace().collect();
            assert_eq!(r.len(), 4, "four references");
            let pair = |a: &str, b: &str| (a != "-").then(|| [float(a), float(b)]);
            Line {
                name,
                params,
                p,
                refs: [pair(r[0], r[1]), pair(r[2], r[3])],
            }
        })
        .collect()
}

fn continuous<D: Continuous<f64>>(d: Option<D>, p: f64) -> [f64; 2] {
    let d = d.expect("parameters of the distribution");
    [d.quantile(p), d.isf(p)]
}

fn discrete<D: Discrete<f64>>(d: Option<D>, p: f64) -> [f64; 2] {
    let d = d.expect("parameters of the distribution");
    let value = |k: Option<i64>| k.expect("a quantile") as f64;
    [value(d.quantile(p)), value(d.isf(p))]
}

/// `quantile` and `isf` of the line's distribution, and whether it is a discrete one.
fn ours(l: &Line) -> ([f64; 2], bool) {
    let (a, p) = (&l.params, l.p);
    let whole = |x: f64| x as u64;
    match l.name {
        "normal" => (continuous(Normal::new(a[0], a[1]), p), false),
        "lognormal" => (continuous(LogNormal::new(a[0], a[1]), p), false),
        "student_t" => (continuous(StudentT::new(a[0]), p), false),
        "chi_squared" => (continuous(ChiSquared::new(a[0]), p), false),
        "fisher_f" => (continuous(FisherF::new(a[0], a[1]), p), false),
        "gamma" => (continuous(Gamma::with_scale(a[0], a[1]), p), false),
        "beta" => (continuous(Beta::new(a[0], a[1]), p), false),
        "exponential" => (continuous(Exponential::new(a[0]), p), false),
        "weibull" => (continuous(Weibull::new(a[0], a[1]), p), false),
        "cauchy" => (continuous(Cauchy::new(a[0], a[1]), p), false),
        "logistic" => (continuous(Logistic::new(a[0], a[1]), p), false),
        "laplace" => (continuous(Laplace::new(a[0], a[1]), p), false),
        "pareto" => (continuous(Pareto::new(a[0], a[1]), p), false),
        "uniform" => (continuous(Uniform::new(a[0], a[1]), p), false),
        "binomial" => (discrete(Binomial::new(whole(a[0]), a[1]), p), true),
        "poisson" => (discrete(Poisson::new(a[0]), p), true),
        "negative_binomial" => (discrete(NegativeBinomial::new(a[0], a[1]), p), true),
        "geometric" => (discrete(Geometric::new(a[0]), p), true),
        "bernoulli" => (discrete(Bernoulli::new(a[0]), p), true),
        "hypergeometric" => (
            discrete(
                Hypergeometric::<f64>::new(whole(a[0]), whole(a[1]), whole(a[2])),
                p,
            ),
            true,
        ),
        "discrete_uniform" => (
            discrete(DiscreteUniform::<f64>::new(a[0] as i64, a[1] as i64), p),
            true,
        ),
        other => panic!("no distribution {other}"),
    }
}

/// The relative tolerance of a library's continuous quantiles of a distribution: SciPy's, then
/// Boost's. The largest differences measured are `2.1·10⁻¹⁴` (SciPy, the gamma) and
/// `2.2·10⁻¹⁴` (Boost, F).
///
/// SciPy's `f.isf` loses digits as `q` falls: `1.25·10⁻⁵` off at `q = 1.8·10⁻¹²` of
/// `F(10, 2.5)`, where this library's value has the survival function `q(1 + 10⁻¹⁶)` in mpmath
/// and Boost's is within `2.2·10⁻¹⁴` of it.
fn tolerance(name: &str) -> [f64; 2] {
    match name {
        "fisher_f" => [2e-5, 1e-13],
        _ => [1e-13, 1e-13],
    }
}

/// A discrete quantile: the distribution, its parameters, `p`, the function (0 `quantile`,
/// 1 `isf`), the library (0 SciPy, 1 Boost), and the value.
type Whole = (&'static str, &'static [f64], f64, usize, usize, f64);

/// The discrete quantiles where a library differs and this library's value is the exact one.
///
/// * The distribution function of the negative binomial of `r = 40`, `p = ½` at 39 is `½`
///   exactly (`I_½(40, 40)`), so 39 is the least `k` on both sides; the two libraries' rounds
///   below it.
/// * The Poisson of the mean `10⁶` has `sf(1007035) = 1.0518·10⁻¹²` and
///   `sf(1007036) = 1.0443·10⁻¹²` (mpmath) about `1 − p = 1.0496·10⁻¹²`: 1007036, as SciPy has.
const EXACT: [Whole; 5] = [
    ("negative_binomial", &[40.0, 0.5], 0.5, 0, 0, 39.0),
    ("negative_binomial", &[40.0, 0.5], 0.5, 1, 0, 39.0),
    ("negative_binomial", &[40.0, 0.5], 0.5, 0, 1, 39.0),
    ("negative_binomial", &[40.0, 0.5], 0.5, 1, 1, 39.0),
    (
        "poisson",
        &[1e6],
        0.999_999_999_998_950_4,
        0,
        1,
        1_007_036.0,
    ),
];

#[test]
fn quantiles_are_scipys_and_boosts() {
    let libraries = ["SciPy", "Boost"];
    let mut worst: Vec<(&str, [f64; 2])> = Vec::new();
    let mut compared = [0usize; 2];
    let mut differing = 0;
    for l in lines() {
        let (got, whole) = ours(&l);
        if worst.last().map(|w| w.0) != Some(l.name) {
            worst.push((l.name, [0.0; 2]));
        }
        let tol = tolerance(l.name);
        for (lib, refs) in l.refs.iter().enumerate() {
            let Some(refs) = refs else { continue };
            for (which, (g, r)) in got.iter().zip(refs).enumerate() {
                let function = ["quantile", "isf"][which];
                compared[lib] += 1;
                let at = format!("{} {:?} p = {:e}: {function}", l.name, l.params, l.p);
                if whole {
                    let exact = EXACT.iter().any(|e| {
                        (e.0, e.1, e.2, e.3, e.4, e.5)
                            == (l.name, &l.params[..], l.p, which, lib, *g)
                    });
                    assert!(g == r || exact, "{at} is {g}, {}'s {r}", libraries[lib]);
                    differing += usize::from(g != r);
                    continue;
                }
                let e = if g == r { 0.0 } else { ((g - r) / r).abs() };
                let w = &mut worst.last_mut().expect("a distribution").1[lib];
                *w = w.max(e);
                assert!(
                    e <= tol[lib],
                    "{at} is {g:e}, {}'s {r:e} ({e:.2e} > {:.1e})",
                    libraries[lib],
                    tol[lib]
                );
            }
        }
    }
    for (name, w) in &worst {
        println!("{name}: SciPy {:.2e}, Boost {:.2e}", w[0], w[1]);
    }
    println!("{compared:?} values compared, {differing} whole ones differing");
    assert!(cfg!(miri) || (compared.iter().all(|&n| n > 2000) && differing == EXACT.len()));
}
