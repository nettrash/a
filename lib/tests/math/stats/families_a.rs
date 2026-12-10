//! The closed-form continuous distributions against mpmath: log-normal, Cauchy, logistic,
//! Laplace, Pareto and Weibull (`data/gen_a.py`).

use super::common::{Case, F32, F64, check, check_in_units};
use a::math::stats::{
    Cauchy, Continuous, Laplace, LogNormal, Logistic, Moments, Pareto, Real, Weibull,
};

/// `pdf`, `ln_pdf`, `cdf` and `sf` at `x`.
fn functions<T: Real, D: Continuous<T>>(d: &D, x: f64) -> Vec<f64> {
    let x = T::from_f64(x);
    vec![
        d.pdf(x).to_f64(),
        d.ln_pdf(x).to_f64(),
        d.cdf(x).to_f64(),
        d.sf(x).to_f64(),
    ]
}

/// `quantile` and `isf` at `p`.
fn inverses<T: Real, D: Continuous<T>>(d: &D, p: f64) -> Vec<f64> {
    let p = T::from_f64(p);
    vec![d.quantile(p).to_f64(), d.isf(p).to_f64()]
}

/// The mean, variance, skewness, kurtosis and entropy.
fn moments<T: Real, D: Moments<T>>(d: &D) -> Vec<f64> {
    vec![
        d.mean().to_f64(),
        d.variance().to_f64(),
        d.skewness().to_f64(),
        d.kurtosis().to_f64(),
        d.entropy().to_f64(),
    ]
}

/// The three files of a distribution of two parameters in one float type, each function to its
/// bound in ulps.
struct Bounds {
    functions: [f64; 4],
    inverses: [f64; 2],
    moments: [f64; 5],
}

macro_rules! family {
    ($test:ident, $name:literal, $dist:ident, $b64:expr, $b32:expr) => {
        #[test]
        fn $test() {
            let d64 = |a: &[f64]| $dist::new(a[0], a[1]).unwrap();
            let d32 = |a: &[f64]| $dist::new(a[0] as f32, a[1] as f32).unwrap();
            let (b64, b32): (Bounds, Bounds) = ($b64, $b32);
            check(
                concat!($name, " f64"),
                include_str!(concat!("data/", $name, "_fn_f64.txt")),
                F64,
                &b64.functions,
                |a| functions(&d64(a), a[2]),
            );
            check(
                concat!($name, " f32"),
                include_str!(concat!("data/", $name, "_fn_f32.txt")),
                F32,
                &b32.functions,
                |a| functions(&d32(a), a[2]),
            );
            check_in_units(
                concat!($name, " inverses f64"),
                include_str!(concat!("data/", $name, "_inv_f64.txt")),
                F64,
                &b64.inverses,
                |a| inverses(&d64(a), a[2]),
                unit,
            );
            check_in_units(
                concat!($name, " inverses f32"),
                include_str!(concat!("data/", $name, "_inv_f32.txt")),
                F32,
                &b32.inverses,
                |a| inverses(&d32(a), a[2]),
                unit,
            );
            check(
                concat!($name, " moments f64"),
                include_str!(concat!("data/", $name, "_moments_f64.txt")),
                F64,
                &b64.moments,
                |a| moments(&d64(a)),
            );
            check(
                concat!($name, " moments f32"),
                include_str!(concat!("data/", $name, "_moments_f32.txt")),
                F32,
                &b32.moments,
                |a| moments(&d32(a)),
            );
        }
    };
}

/// The unit of an inverse's bound: the third reference of a case where the file has one (the
/// log-normal's `|σ Φ⁻¹(p)|`), else 1.
fn unit(c: &Case, _: usize) -> f64 {
    c.refs.get(2).map_or(1.0, |r| r.0)
}

/// Half an ulp, and the last digit of the reference.
const HALF: f64 = 0.51;

/// Every function within half an ulp.
const ROUNDED: Bounds = Bounds {
    functions: [HALF; 4],
    inverses: [HALF; 2],
    moments: [HALF; 5],
};

// The distribution functions are the standard normal's, with its bound; an inverse is
// `e^(μ + σz)` with `z` from the inverse error function, whose rounding reaches the result
// `|σz|` times: the bound is in units of `max(1, |σz|)` ulps.
family!(
    lognormal_against_mpmath,
    "lognormal",
    LogNormal,
    Bounds {
        functions: [HALF, HALF, 1.1, 1.1],
        inverses: [1.5; 2],
        moments: [HALF; 5],
    },
    ROUNDED
);
family!(cauchy_against_mpmath, "cauchy", Cauchy, ROUNDED, ROUNDED);
family!(
    logistic_against_mpmath,
    "logistic",
    Logistic,
    ROUNDED,
    ROUNDED
);
family!(laplace_against_mpmath, "laplace", Laplace, ROUNDED, ROUNDED);
family!(pareto_against_mpmath, "pareto", Pareto, ROUNDED, ROUNDED);
family!(weibull_against_mpmath, "weibull", Weibull, ROUNDED, ROUNDED);

const INF: f64 = f64::INFINITY;

/// Whether `got` is `want` to `rel` of it.
fn close(got: f64, want: f64, rel: f64) -> bool {
    (got - want).abs() <= rel * want.abs()
}

#[test]
fn parameters_are_checked_once() {
    for (a, b) in [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, INF),
        (0.0, f64::NAN),
        (INF, 1.0),
        (-INF, 1.0),
        (f64::NAN, 1.0),
    ] {
        assert!(LogNormal::new(a, b).is_none(), "{a} {b}");
        assert!(Cauchy::new(a, b).is_none(), "{a} {b}");
        assert!(Logistic::new(a, b).is_none(), "{a} {b}");
        assert!(Laplace::new(a, b).is_none(), "{a} {b}");
        assert!(LogNormal::new(a as f32, b as f32).is_none());
        assert!(Cauchy::new(a as f32, b as f32).is_none());
        assert!(Logistic::new(a as f32, b as f32).is_none());
        assert!(Laplace::new(a as f32, b as f32).is_none());
    }
    // Two positive parameters.
    for (a, b) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (INF, 1.0),
        (1.0, INF),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
    ] {
        assert!(Pareto::new(a, b).is_none(), "{a} {b}");
        assert!(Weibull::new(a, b).is_none(), "{a} {b}");
        assert!(Pareto::new(a as f32, b as f32).is_none());
        assert!(Weibull::new(a as f32, b as f32).is_none());
    }
    // A negative location is one; the least positive scale is one.
    assert!(Cauchy::new(-1e300f64, 5e-324).is_some());
    assert!(Pareto::new(5e-324f64, 5e-324).is_some());
    let d = LogNormal::new(2.0f32, 3.0).unwrap();
    assert_eq!((d.mu(), d.sigma()), (2.0, 3.0));
    let d = Cauchy::new(2.0f32, 3.0).unwrap();
    assert_eq!((d.location(), d.scale()), (2.0, 3.0));
    let d = Logistic::new(2.0f64, 3.0).unwrap();
    assert_eq!((d.location(), d.scale()), (2.0, 3.0));
    let d = Laplace::new(2.0f64, 3.0).unwrap();
    assert_eq!((d.location(), d.scale()), (2.0, 3.0));
    let d = Pareto::new(2.0f64, 3.0).unwrap();
    assert_eq!((d.scale(), d.shape()), (2.0, 3.0));
    let d = Weibull::new(2.0f32, 3.0).unwrap();
    assert_eq!((d.shape(), d.scale()), (2.0, 3.0));
    assert_eq!(
        LogNormal::<f64>::standard(),
        LogNormal::new(0.0, 1.0).unwrap()
    );
    assert_eq!(Cauchy::<f32>::standard(), Cauchy::new(0.0, 1.0).unwrap());
    assert_eq!(
        Logistic::<f64>::standard(),
        Logistic::new(0.0, 1.0).unwrap()
    );
    assert_eq!(Laplace::<f32>::standard(), Laplace::new(0.0, 1.0).unwrap());
}

/// The six functions of a continuous distribution at the special arguments: NaN, the infinities,
/// probabilities outside `[0, 1]` and at its ends (`low` and `high`, the ends of the support).
fn special_values<T: Real, D: Continuous<T>>(d: &D, low: f64, high: f64) {
    let v = |x: f64| T::from_f64(x);
    for f in [d.pdf(T::NAN), d.ln_pdf(T::NAN), d.cdf(T::NAN), d.sf(T::NAN)] {
        assert!(f.is_nan());
    }
    for p in [f64::NAN, -0.1, 1.1, -INF, INF, -1e-30] {
        assert!(d.quantile(v(p)).is_nan(), "quantile({p})");
        assert!(d.isf(v(p)).is_nan(), "isf({p})");
    }
    let f = |x: T| x.to_f64();
    assert_eq!((f(d.pdf(v(-INF))), f(d.pdf(v(INF)))), (0.0, 0.0));
    assert_eq!((f(d.ln_pdf(v(-INF))), f(d.ln_pdf(v(INF)))), (-INF, -INF));
    assert_eq!((f(d.cdf(v(-INF))), f(d.cdf(v(INF)))), (0.0, 1.0));
    assert_eq!((f(d.sf(v(-INF))), f(d.sf(v(INF)))), (1.0, 0.0));
    assert_eq!((f(d.quantile(v(0.0))), f(d.quantile(v(1.0)))), (low, high));
    assert_eq!((f(d.isf(v(0.0))), f(d.isf(v(1.0)))), (high, low));
}

#[test]
fn special_values_of_each() {
    special_values(&LogNormal::new(1.0f64, 2.0).unwrap(), 0.0, INF);
    special_values(&LogNormal::new(1.0f32, 2.0).unwrap(), 0.0, INF);
    special_values(&Cauchy::new(1.0f64, 2.0).unwrap(), -INF, INF);
    special_values(&Cauchy::new(1.0f32, 2.0).unwrap(), -INF, INF);
    special_values(&Logistic::new(1.0f64, 2.0).unwrap(), -INF, INF);
    special_values(&Logistic::new(1.0f32, 2.0).unwrap(), -INF, INF);
    special_values(&Laplace::new(1.0f64, 2.0).unwrap(), -INF, INF);
    special_values(&Laplace::new(1.0f32, 2.0).unwrap(), -INF, INF);
    special_values(&Pareto::new(1.5f64, 2.0).unwrap(), 1.5, INF);
    special_values(&Pareto::new(1.5f32, 2.0).unwrap(), 1.5, INF);
    special_values(&Weibull::new(1.5f64, 2.0).unwrap(), 0.0, INF);
    special_values(&Weibull::new(0.5f32, 2.0).unwrap(), 0.0, INF);
    // The parameters at the ends of the range: no NaN on the way.
    for (a, b) in [
        (1e300, 1e300),
        (1e300, 5e-324),
        (-1e300, 1e-300),
        (0.0, f64::MAX),
    ] {
        special_values(&Cauchy::new(a, b).unwrap(), -INF, INF);
        special_values(&Logistic::new(a, b).unwrap(), -INF, INF);
        special_values(&Laplace::new(a, b).unwrap(), -INF, INF);
    }
    for (a, b) in [
        (5e-324, 5e-324),
        (5e-324, f64::MAX),
        (f64::MAX, 5e-324),
        (f64::MAX, f64::MAX),
    ] {
        special_values(&Pareto::new(a, b).unwrap(), a, INF);
        special_values(&Weibull::new(a, b).unwrap(), 0.0, INF);
        special_values(&LogNormal::new(a.min(700.0), b).unwrap(), 0.0, INF);
    }
}

/// A distribution by its name.
type Named = (String, Box<dyn Continuous<f64>>);

/// No function of a distribution is NaN at a finite argument or at a probability, and the two
/// tails sum to 1: over arguments and parameters from the least positive float to the greatest.
#[test]
fn nothing_is_nan_at_the_ends_of_the_range() {
    // Under Miri, the ends alone.
    let sizes: &[f64] = if cfg!(miri) {
        &[5e-324, 1.0, f64::MAX]
    } else {
        &[
            5e-324,
            1e-300,
            1e-150,
            1e-10,
            0.5,
            1.0,
            3.0,
            1e10,
            1e150,
            1e300,
            f64::MAX,
        ]
    };
    let probabilities = [5e-324, 1e-300, 1e-17, 0.25, 0.5, 0.75, 1.0 - 1e-16];
    let sane = |name: &str, d: &dyn Continuous<f64>, x: f64| {
        let (pdf, ln_pdf, cdf, sf) = (d.pdf(x), d.ln_pdf(x), d.cdf(x), d.sf(x));
        assert!(pdf >= 0.0, "{name} pdf({x}) = {pdf}");
        assert!(!ln_pdf.is_nan(), "{name} ln_pdf({x})");
        assert!((0.0..=1.0).contains(&cdf), "{name} cdf({x}) = {cdf}");
        assert!((0.0..=1.0).contains(&sf), "{name} sf({x}) = {sf}");
        assert!((cdf + sf - 1.0).abs() < 1e-15, "{name} cdf + sf at {x}");
    };
    for &a in sizes {
        for &b in sizes {
            let mut all: Vec<Named> = vec![
                (
                    format!("cauchy({a}, {b})"),
                    Box::new(Cauchy::new(a, b).unwrap()),
                ),
                (
                    format!("cauchy(-{a}, {b})"),
                    Box::new(Cauchy::new(-a, b).unwrap()),
                ),
                (
                    format!("logistic({a}, {b})"),
                    Box::new(Logistic::new(a, b).unwrap()),
                ),
                (
                    format!("logistic(-{a}, {b})"),
                    Box::new(Logistic::new(-a, b).unwrap()),
                ),
                (
                    format!("laplace({a}, {b})"),
                    Box::new(Laplace::new(a, b).unwrap()),
                ),
                (
                    format!("laplace(-{a}, {b})"),
                    Box::new(Laplace::new(-a, b).unwrap()),
                ),
                (
                    format!("pareto({a}, {b})"),
                    Box::new(Pareto::new(a, b).unwrap()),
                ),
                (
                    format!("weibull({a}, {b})"),
                    Box::new(Weibull::new(a, b).unwrap()),
                ),
                (
                    format!("lognormal({a}, {b})"),
                    Box::new(LogNormal::new(a, b).unwrap()),
                ),
                (
                    format!("lognormal(-{a}, {b})"),
                    Box::new(LogNormal::new(-a, b).unwrap()),
                ),
            ];
            for (name, d) in all.drain(..) {
                for &x in sizes {
                    sane(&name, d.as_ref(), x);
                    sane(&name, d.as_ref(), -x);
                }
                sane(&name, d.as_ref(), 0.0);
                for &p in &probabilities {
                    assert!(!d.quantile(p).is_nan(), "{name} quantile({p})");
                    assert!(!d.isf(p).is_nan(), "{name} isf({p})");
                }
            }
        }
    }
}

#[test]
fn supports_and_their_ends() {
    let outside = (0.0, -INF, 0.0, 1.0);
    let d = LogNormal::new(1.0f64, 2.0).unwrap();
    for x in [0.0, -0.0, -1.0, -1e300] {
        assert_eq!((d.pdf(x), d.ln_pdf(x), d.cdf(x), d.sf(x)), outside);
    }
    let wide = LogNormal::new(0.0f64, 30.0).unwrap();
    assert!(wide.cdf(5e-324) > 0.0 && wide.pdf(5e-324) > 0.0);
    let d = Pareto::new(2.0f64, 3.0).unwrap();
    for x in [1.9999999999999998, 0.0, -1.0, -1e300] {
        assert_eq!((d.pdf(x), d.ln_pdf(x), d.cdf(x), d.sf(x)), outside);
    }
    // The least value belongs to the support: the density there is α/xₘ.
    assert_eq!((d.pdf(2.0), d.cdf(2.0), d.sf(2.0)), (1.5, 0.0, 1.0));
    assert!(d.cdf(2.0000000000000004) > 0.0 && d.sf(2.0000000000000004) < 1.0);
    for k in [0.5f64, 1.0, 2.0] {
        let d = Weibull::new(k, 4.0).unwrap();
        for x in [-5e-324, -1.0, -1e300] {
            assert_eq!((d.pdf(x), d.ln_pdf(x), d.cdf(x), d.sf(x)), outside);
        }
        assert_eq!((d.cdf(0.0), d.sf(0.0)), (0.0, 1.0));
    }
    // The density of a Weibull distribution at 0: ∞, 1/λ or 0 by its shape.
    assert_eq!(Weibull::new(0.5f64, 4.0).unwrap().pdf(0.0), INF);
    assert_eq!(Weibull::new(0.5f64, 4.0).unwrap().ln_pdf(0.0), INF);
    assert_eq!(Weibull::new(1.0f64, 4.0).unwrap().pdf(0.0), 0.25);
    assert_eq!(Weibull::new(2.0f64, 4.0).unwrap().pdf(0.0), 0.0);
    assert_eq!(Weibull::new(2.0f64, 4.0).unwrap().ln_pdf(0.0), -INF);
}

#[test]
fn medians_and_symmetry() {
    assert_eq!(LogNormal::<f64>::standard().cdf(1.0), 0.5);
    assert_eq!(LogNormal::<f64>::standard().quantile(0.5), 1.0);
    for (m, s) in [(0.0, 1.0), (0.25, 3.0), (-7.5, 0.125), (1e10, 1e-3)] {
        let c = Cauchy::new(m, s).unwrap();
        let l = Logistic::new(m, s).unwrap();
        let d = Laplace::new(m, s).unwrap();
        let middle = (0.5, 0.5, m, m);
        assert_eq!((c.cdf(m), c.sf(m), c.quantile(0.5), c.isf(0.5)), middle);
        assert_eq!((l.cdf(m), l.sf(m), l.quantile(0.5), l.isf(0.5)), middle);
        assert_eq!((d.cdf(m), d.sf(m), d.quantile(0.5), d.isf(0.5)), middle);
        // The upper tail is the lower one of the mirrored argument, exactly (where the mirror
        // image of the argument is a float).
        for t in [0.5, 1.0, 3.0, 64.0, 1024.0] {
            let (lo, hi) = (m - t * s, m + t * s);
            if (hi - m, m - lo) != (t * s, t * s) {
                continue;
            }
            assert_eq!(c.sf(hi), c.cdf(lo), "cauchy {m} {s} {t}");
            assert_eq!(l.sf(hi), l.cdf(lo), "logistic {m} {s} {t}");
            assert_eq!(d.sf(hi), d.cdf(lo), "laplace {m} {s} {t}");
            assert_eq!(c.pdf(hi), c.pdf(lo));
            assert_eq!(l.pdf(hi), l.pdf(lo));
            assert_eq!(d.pdf(hi), d.pdf(lo));
        }
    }
    // The quartiles of a Cauchy distribution are its location less and plus its scale.
    let c = Cauchy::new(3.0f64, 2.0).unwrap();
    assert_eq!((c.cdf(1.0), c.cdf(5.0), c.sf(5.0)), (0.25, 0.75, 0.25));
    assert_eq!((c.quantile(0.25), c.quantile(0.75)), (1.0, 5.0));
    assert_eq!((c.isf(0.25), c.isf(0.75)), (5.0, 1.0));
}

/// The far tails, where the complement of the other tail is 0 or 1: against mpmath.
#[test]
fn tails_reach_the_least_positive_float() {
    let c = Cauchy::<f64>::standard();
    assert!(close(c.sf(f64::MAX), 1.770657516629887e-309, 1e-15));
    assert_eq!(c.cdf(-f64::MAX), c.sf(f64::MAX));
    assert_eq!((c.cdf(f64::MAX), c.sf(-f64::MAX)), (1.0, 1.0));
    // A scale and an argument whose quotient is beyond the range.
    let narrow = Cauchy::new(0.0f64, 1e-300).unwrap();
    assert!((narrow.sf(1e15) - 3.18309885e-316).abs() <= 5e-324);
    assert_eq!(narrow.sf(1e30), 0.0);
    assert_eq!(c.quantile(5e-324), -INF);
    assert!(close(
        Cauchy::new(0.0f64, 1e-20).unwrap().quantile(5e-324),
        -6.442663821359281e302,
        1e-15
    ));
    assert!(close(
        Cauchy::new(3.0f64, 2.0).unwrap().quantile(1e-10),
        -6366197720.675814,
        1e-15
    ));
    // A sum that is finite where its larger term is not.
    let wide = Cauchy::new(-f64::MAX, 1e300).unwrap();
    assert!(wide.quantile(1.0 - 1e-9).is_finite());

    let l = Logistic::<f64>::standard();
    assert!((l.cdf(-744.0) - 1e-323).abs() <= 5e-324);
    assert_eq!(l.sf(744.0), l.cdf(-744.0));
    assert!(close(l.cdf(-700.0), 9.85967654375977e-305, 1e-15));
    assert!(close(l.pdf(-700.0), 9.85967654375977e-305, 1e-15));
    assert_eq!((l.cdf(-800.0), l.sf(800.0), l.pdf(800.0)), (0.0, 0.0, 0.0));
    assert_eq!((l.cdf(800.0), l.sf(-800.0)), (1.0, 1.0));
    assert_eq!(l.ln_pdf(1e300), -1e300);

    let d = Laplace::<f64>::standard();
    assert_eq!(d.cdf(-744.0), 5e-324);
    assert_eq!(d.sf(744.0), 5e-324);
    assert!(close(d.cdf(-700.0), 4.929838271879885e-305, 1e-15));
    assert_eq!((d.cdf(-800.0), d.sf(800.0), d.pdf(800.0)), (0.0, 0.0, 0.0));
    assert_eq!((d.cdf(800.0), d.sf(-800.0)), (1.0, 1.0));
    assert_eq!(d.ln_pdf(1e300), -1e300);

    let n = LogNormal::<f64>::standard();
    assert!(close(n.sf(1e16), 2.01077328101784e-297, 1e-14));
    assert_eq!((n.cdf(5e-324), n.sf(f64::MAX)), (0.0, 0.0));
    assert!(n.ln_pdf(5e-324).is_finite() && n.ln_pdf(f64::MAX).is_finite());

    let p = Pareto::new(1.0f64, 1.0).unwrap();
    assert!(close(p.sf(f64::MAX), 5.562684646268003e-309, 1e-15));
    assert_eq!(p.cdf(f64::MAX), 1.0);
    assert_eq!(Pareto::new(1e-300f64, 1.0).unwrap().sf(1e20), 1e-320);
    // Beside the least value, where the logarithm of the quotient is tiny: 2(1 + 2⁻⁴⁰).
    let p = Pareto::new(2.0f64, 400.0).unwrap();
    let x = 2.0 + 2.0 / 1_099_511_627_776.0;
    assert!(close(p.cdf(x), 3.637978806428314e-10, 1e-15));

    let w = Weibull::new(2.0f64, 1.0).unwrap();
    assert_eq!(w.cdf(1e-160), 1e-320);
    assert!((w.sf(27.0) - 2.507972e-317).abs() <= 5e-324);
    assert!((w.pdf(27.0) - 1.35430491e-315).abs() <= 5e-324);
    assert_eq!((w.sf(28.0), w.cdf(28.0), w.sf(1e-160)), (0.0, 1.0, 1.0));
    // At the shape 1 the lower tail is the argument itself.
    let e = Weibull::new(1.0f64, 1.0).unwrap();
    assert_eq!((e.cdf(5e-324), e.cdf(1e-310)), (5e-324, 1e-310));
    assert_eq!(e.quantile(5e-324), 5e-324);
}

/// `cdf(quantile(p)) = p` and `sf(isf(p)) = p`, relative to `p` down to the least normal float:
/// to the condition of the function at the quantile (its rounding moves the probability by
/// `|x f(x)/F(x)|` halves of an ulp), which is moderate for these parameters.
#[test]
fn inverses_invert() {
    let all: Vec<(&str, Box<dyn Continuous<f64>>, f64)> = vec![
        (
            "lognormal",
            Box::new(LogNormal::new(0.5f64, 0.75).unwrap()),
            4e-12,
        ),
        ("cauchy", Box::new(Cauchy::new(0.0f64, 2.0).unwrap()), 4e-15),
        (
            "logistic",
            Box::new(Logistic::new(0.0f64, 2.0).unwrap()),
            4e-13,
        ),
        (
            "laplace",
            Box::new(Laplace::new(0.0f64, 2.0).unwrap()),
            4e-13,
        ),
        ("pareto", Box::new(Pareto::new(1.5f64, 2.5).unwrap()), 4e-13),
        (
            "weibull",
            Box::new(Weibull::new(1.5f64, 2.0).unwrap()),
            4e-13,
        ),
    ];
    let mut ps = vec![0.5, 0.25, 0.75, 0.1, 0.9, 0.999, 1e-3];
    let mut p = 1e-5;
    while p > 1e-300 {
        ps.push(p);
        p *= 1e-5;
    }
    for (name, d, tol) in &all {
        for &p in &ps {
            let lower = d.cdf(d.quantile(p));
            let upper = d.sf(d.isf(p));
            // Beside its least value the lower tail of a Pareto distribution has the condition
            // 1/p.
            let lower_tol = if *name == "pareto" { tol / p } else { *tol };
            assert!(
                close(lower, p, lower_tol),
                "{name}: cdf(quantile({p})) = {lower}"
            );
            assert!(close(upper, p, *tol), "{name}: sf(isf({p})) = {upper}");
        }
    }
}

#[test]
fn moments_that_do_not_exist() {
    let c = Cauchy::new(1.0f64, 2.0).unwrap();
    for m in [
        c.mean(),
        c.variance(),
        c.std_dev(),
        c.skewness(),
        c.kurtosis(),
    ] {
        assert!(m.is_nan());
    }
    assert!(c.entropy().is_finite());
    assert!(Cauchy::new(1.0f32, 2.0).unwrap().mean().is_nan());
    // A Pareto distribution has the moments of an order below its shape.
    let p = |a: f64| Pareto::new(2.0f64, a).unwrap();
    assert_eq!((p(0.5).mean(), p(1.0).mean()), (INF, INF));
    assert!(p(1.0000000000000002).mean().is_finite());
    assert_eq!((p(1.5).variance(), p(2.0).variance()), (INF, INF));
    assert_eq!((p(1.5).std_dev(), p(2.0).std_dev()), (INF, INF));
    assert!(p(2.0000000000000004).variance().is_finite());
    assert!(p(1.0).skewness().is_nan() && p(2.0).skewness().is_nan());
    assert_eq!((p(2.5).skewness(), p(3.0).skewness()), (INF, INF));
    assert!(p(3.0000000000000004).skewness().is_finite());
    assert!(p(1.0).kurtosis().is_nan() && p(2.0).kurtosis().is_nan());
    assert_eq!((p(2.5).kurtosis(), p(4.0).kurtosis()), (INF, INF));
    assert!(p(4.000000000000001).kurtosis().is_finite());
    assert!(p(0.5).entropy().is_finite());
    // Exact ones.
    assert_eq!((p(3.0).mean(), p(3.0).variance()), (3.0, 3.0));
    // Below the shape 10⁻³ the moments of a Weibull distribution are beyond the range.
    let w = Weibull::new(9e-4f64, 5e-324).unwrap();
    assert_eq!(
        (
            w.mean(),
            w.variance(),
            w.std_dev(),
            w.skewness(),
            w.kurtosis()
        ),
        (INF, INF, INF, INF, INF)
    );
    assert!(w.entropy().is_finite());
}

/// The standard deviation is computed as such, and is the root of the variance: also where the
/// variance is beyond the range. The values are mpmath's.
#[test]
fn standard_deviations() {
    let root = |name: &str, sd: f64, var: f64| {
        assert!(close(sd * sd, var, 1e-15), "{name}: {sd} {var}");
    };
    let d = LogNormal::new(0.5f64, 0.75).unwrap();
    root("lognormal", d.std_dev(), d.variance());
    let d = Logistic::new(0.5f64, 0.75).unwrap();
    root("logistic", d.std_dev(), d.variance());
    let d = Laplace::new(0.5f64, 0.75).unwrap();
    root("laplace", d.std_dev(), d.variance());
    let d = Pareto::new(0.5f64, 2.75).unwrap();
    root("pareto", d.std_dev(), d.variance());
    for k in [0.3f64, 0.75, 3.0, 17.0, 300.0, 1e9] {
        let d = Weibull::new(k, 0.75).unwrap();
        root("weibull", d.std_dev(), d.variance());
    }
    let d = LogNormal::new(400.0f64, 1.0).unwrap();
    assert_eq!(d.variance(), INF);
    assert!(close(d.std_dev(), 1.1284626800692794e174, 1e-15));
    assert!(close(d.mean(), 8.608748141830144e173, 1e-15));
    let d = Pareto::new(1e200f64, 3.0).unwrap();
    assert_eq!(d.variance(), INF);
    assert!(close(d.std_dev(), 8.660254037844386e199, 1e-15));
    let d = Weibull::new(2.0f64, 1e200).unwrap();
    assert_eq!(d.variance(), INF);
    assert!(close(d.std_dev(), 4.632513751761042e199, 1e-15));
    assert!(close(
        Weibull::new(0.015625f64, 1.0).unwrap().mean(),
        1.2688693218588417e89,
        1e-15
    ));
    let d = Logistic::new(0.0f64, 1e200).unwrap();
    assert_eq!(d.variance(), INF);
    assert!(d.std_dev().is_finite());
    let d = Laplace::new(0.0f64, 1e-200).unwrap();
    assert_eq!(d.variance(), 0.0);
    assert!(d.std_dev() > 0.0);
}

/// A distribution through its traits, in both float types.
#[test]
fn generic_over_the_float_type() {
    fn central<T: Real, D: Continuous<T>>(d: &D, level: f64) -> (f64, f64) {
        let tail = T::from_f64((1.0 - level) / 2.0);
        (d.quantile(tail).to_f64(), d.isf(tail).to_f64())
    }
    let (lo, hi) = central(&Cauchy::new(0.0f64, 1.0).unwrap(), 0.5);
    assert_eq!((lo, hi), (-1.0, 1.0));
    let (lo, hi) = central(&Cauchy::new(0.0f32, 1.0).unwrap(), 0.5);
    assert_eq!((lo, hi), (-1.0, 1.0));
    let (lo, hi) = central(&Laplace::new(0.0f32, 1.0).unwrap(), 0.5);
    assert_eq!(lo, -hi);
    // An f32 result is the f64 one rounded once.
    let (d64, d32) = (
        Weibull::new(1.5f64, 2.0).unwrap(),
        Weibull::new(1.5f32, 2.0).unwrap(),
    );
    for x in [0.25f32, 1.0, 2.5, 7.0] {
        assert_eq!(d32.cdf(x), d64.cdf(x as f64) as f32);
        assert_eq!(d32.sf(x), d64.sf(x as f64) as f32);
        assert_eq!(d32.pdf(x), d64.pdf(x as f64) as f32);
        assert_eq!(d32.ln_pdf(x), d64.ln_pdf(x as f64) as f32);
    }
    assert_eq!(d32.mean(), d64.mean() as f32);
}
