//! The gamma and beta families of distributions against mpmath (`data/gen_b.py`).

use super::common::{Case, F32, F64, Prec, check, check_in_units};
use a::math::stats::{Beta, ChiSquared, Continuous, FisherF, Gamma, Moments, Real, StudentT};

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

/// `pdf` and `ln_pdf` at `x`.
fn densities<T: Real, D: Continuous<T>>(d: &D, x: f64) -> Vec<f64> {
    let x = T::from_f64(x);
    vec![d.pdf(x).to_f64(), d.ln_pdf(x).to_f64()]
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

/// The condition number of a root in its probability, the second reference of an inverse's case.
fn kappa(c: &Case, _: usize) -> f64 {
    c.refs[1].0
}

/// The bounds of one float type, in ulps: of `pdf`, `ln_pdf`, `cdf` and `sf`; of the densities
/// beyond the distribution functions' references; of `quantile` and `isf`, with `conditioned` in
/// units of `max(1, κ)` ulps; and of the moments.
struct Bounds {
    functions: [f64; 4],
    densities: [f64; 2],
    quantile: f64,
    isf: f64,
    conditioned: bool,
    moments: [f64; 5],
}

/// The bounds of every `f32` form: the `f64` result rounded once.
const SINGLE: Bounds = Bounds {
    functions: [0.51; 4],
    densities: [0.51; 2],
    quantile: 0.51,
    isf: 0.51,
    conditioned: true,
    moments: [0.51; 5],
};

/// The data files of one distribution and one float type.
struct Data {
    functions: &'static str,
    densities: &'static str,
    quantile: &'static str,
    isf: &'static str,
    moments: &'static str,
}

macro_rules! data {
    ($name:literal, $ty:literal) => {
        Data {
            functions: include_str!(concat!("data/", $name, "_fn_", $ty, ".txt")),
            densities: include_str!(concat!("data/", $name, "_pdf_", $ty, ".txt")),
            quantile: include_str!(concat!("data/", $name, "_q_", $ty, ".txt")),
            isf: include_str!(concat!("data/", $name, "_isf_", $ty, ".txt")),
            moments: include_str!(concat!("data/", $name, "_moments_", $ty, ".txt")),
        }
    };
}

/// Checks a distribution of `params` parameters, made by `make` from a case's arguments, against
/// its data.
#[track_caller]
fn against<T: Real, D: Continuous<T> + Moments<T>>(
    name: &str,
    data: &Data,
    p: Prec,
    params: usize,
    bounds: &Bounds,
    make: impl Fn(&[f64]) -> D,
) {
    check(
        &format!("{name} functions"),
        data.functions,
        p,
        &bounds.functions,
        |a| functions(&make(a), a[params]),
    );
    check(
        &format!("{name} densities"),
        data.densities,
        p,
        &bounds.densities,
        |a| densities(&make(a), a[params]),
    );
    let unit = |c: &Case, i: usize| {
        if bounds.conditioned { kappa(c, i) } else { 1.0 }
    };
    check_in_units(
        &format!("{name} quantile"),
        data.quantile,
        p,
        &[bounds.quantile],
        |a| vec![make(a).quantile(T::from_f64(a[params])).to_f64()],
        unit,
    );
    check_in_units(
        &format!("{name} isf"),
        data.isf,
        p,
        &[bounds.isf],
        |a| vec![make(a).isf(T::from_f64(a[params])).to_f64()],
        unit,
    );
    check(
        &format!("{name} moments"),
        data.moments,
        p,
        &bounds.moments,
        |a| moments(&make(a)),
    );
}

fn gamma_of<T: Real>(a: &[f64]) -> Gamma<T> {
    let (shape, param) = (T::from_f64(a[0]), T::from_f64(a[1]));
    if a[2] == 0.0 {
        Gamma::new(shape, param).unwrap()
    } else {
        Gamma::with_scale(shape, param).unwrap()
    }
}

#[test]
fn gamma_against_mpmath() {
    let bounds = Bounds {
        functions: [0.6, 1.0, 1.2, 1.2],
        densities: [0.6; 2],
        quantile: 1.5,
        isf: 1.5,
        conditioned: false,
        moments: [0.51, 0.51, 0.51, 0.51, 1.0],
    };
    let d = data!("gamma", "f64");
    against("gamma f64", &d, F64, 3, &bounds, gamma_of::<f64>);
    let d = data!("gamma", "f32");
    against("gamma f32", &d, F32, 3, &SINGLE, gamma_of::<f32>);
}

#[test]
fn chi_squared_against_mpmath() {
    let bounds = Bounds {
        functions: [0.6, 1.0, 1.2, 1.2],
        densities: [0.6; 2],
        quantile: 0.6,
        isf: 0.6,
        conditioned: false,
        moments: [0.51, 0.51, 0.51, 0.51, 1.0],
    };
    let d = data!("chi_squared", "f64");
    against("chi_squared f64", &d, F64, 1, &bounds, |a| {
        ChiSquared::new(a[0]).unwrap()
    });
    let d = data!("chi_squared", "f32");
    against("chi_squared f32", &d, F32, 1, &SINGLE, |a| {
        ChiSquared::new(a[0] as f32).unwrap()
    });
}

#[test]
fn beta_against_mpmath() {
    let bounds = Bounds {
        functions: [0.6, 1.0, 1.5, 1.5],
        densities: [0.6; 2],
        quantile: 1.5,
        isf: 1.5,
        conditioned: true,
        moments: [0.51, 0.51, 0.51, 0.51, 1.0],
    };
    let d = data!("beta", "f64");
    against("beta f64", &d, F64, 2, &bounds, |a| {
        Beta::new(a[0], a[1]).unwrap()
    });
    let d = data!("beta", "f32");
    against("beta f32", &d, F32, 2, &SINGLE, |a| {
        Beta::new(a[0] as f32, a[1] as f32).unwrap()
    });
}

#[test]
fn student_t_against_mpmath() {
    let bounds = Bounds {
        functions: [0.6, 1.0, 1.5, 1.5],
        densities: [0.6; 2],
        quantile: 1.5,
        isf: 1.5,
        conditioned: true,
        moments: [0.51, 0.51, 0.51, 0.51, 1.0],
    };
    let d = data!("student_t", "f64");
    against("student_t f64", &d, F64, 1, &bounds, |a| {
        StudentT::new(a[0]).unwrap()
    });
    let d = data!("student_t", "f32");
    against("student_t f32", &d, F32, 1, &SINGLE, |a| {
        StudentT::new(a[0] as f32).unwrap()
    });
}

#[test]
fn fisher_f_against_mpmath() {
    let bounds = Bounds {
        functions: [0.6, 1.0, 1.5, 1.5],
        densities: [0.6; 2],
        quantile: 2.5,
        isf: 2.5,
        conditioned: true,
        moments: [0.51, 0.51, 0.51, 0.51, 1.0],
    };
    let d = data!("fisher_f", "f64");
    against("fisher_f f64", &d, F64, 2, &bounds, |a| {
        FisherF::new(a[0], a[1]).unwrap()
    });
    let d = data!("fisher_f", "f32");
    against("fisher_f f32", &d, F32, 2, &SINGLE, |a| {
        FisherF::new(a[0] as f32, a[1] as f32).unwrap()
    });
}

/// The values every continuous distribution owes its trait: NaN for NaN, the ends of the
/// probabilities, NaN outside them.
fn common_values<T: Real, D: Continuous<T>>(d: &D, lower: f64, upper: f64) {
    let nan = T::NAN;
    assert!(d.pdf(nan).is_nan() && d.ln_pdf(nan).is_nan());
    assert!(d.cdf(nan).is_nan() && d.sf(nan).is_nan());
    assert!(d.quantile(nan).is_nan() && d.isf(nan).is_nan());
    for bad in [-0.5, 1.5, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(d.quantile(T::from_f64(bad)).is_nan());
        assert!(d.isf(T::from_f64(bad)).is_nan());
    }
    assert_eq!(d.quantile(T::ZERO).to_f64(), lower);
    assert_eq!(d.quantile(T::ONE).to_f64(), upper);
    assert_eq!(d.isf(T::ZERO).to_f64(), upper);
    assert_eq!(d.isf(T::ONE).to_f64(), lower);
    // Beyond the support on either side.
    for (x, c, s) in [(f64::NEG_INFINITY, 0.0, 1.0), (f64::INFINITY, 1.0, 0.0)] {
        let x = T::from_f64(x);
        assert_eq!(d.pdf(x).to_f64(), 0.0);
        assert_eq!(d.ln_pdf(x).to_f64(), f64::NEG_INFINITY);
        assert_eq!((d.cdf(x).to_f64(), d.sf(x).to_f64()), (c, s));
    }
    if lower.is_finite() {
        let below = T::from_f64(lower - 1.0);
        assert_eq!(d.pdf(below).to_f64(), 0.0);
        assert_eq!(d.ln_pdf(below).to_f64(), f64::NEG_INFINITY);
        assert_eq!((d.cdf(below).to_f64(), d.sf(below).to_f64()), (0.0, 1.0));
        let at = T::from_f64(lower);
        assert_eq!((d.cdf(at).to_f64(), d.sf(at).to_f64()), (0.0, 1.0));
    }
    if upper.is_finite() {
        let above = T::from_f64(upper + 1.0);
        assert_eq!(d.pdf(above).to_f64(), 0.0);
        assert_eq!((d.cdf(above).to_f64(), d.sf(above).to_f64()), (1.0, 0.0));
        let at = T::from_f64(upper);
        assert_eq!((d.cdf(at).to_f64(), d.sf(at).to_f64()), (1.0, 0.0));
    }
}

/// `cdf(quantile(p)) = p` and `sf(isf(p)) = p`, relative to `p`, on probabilities from the
/// least positive float up, wherever the root is a normal float (a root beyond the floats is
/// their end) and the spacing of the floats at the root allows it (beside 1, a beta
/// distribution's upper tail changes by many times itself from one float to the next).
fn round_trips<D: Continuous<f64>>(name: &str, d: &D, tolerance: f64) {
    let mut p = 1e-300;
    while p < 1.0 {
        let (x, y) = (d.quantile(p), d.isf(p));
        // Whether the tail moves by less than the tolerance between the floats beside the root.
        let fine = |x: f64, tail: &dyn Fn(f64) -> f64| {
            x.is_normal() && (tail(x.next_down()) - tail(x.next_up())).abs() <= tolerance * p
        };
        if fine(x, &|x| d.cdf(x)) {
            let c = d.cdf(x);
            assert!(
                (c - p).abs() <= tolerance * p,
                "{name}: cdf(quantile({p})) = {c}"
            );
        }
        if fine(y, &|x| d.sf(x)) {
            let s = d.sf(y);
            assert!((s - p).abs() <= tolerance * p, "{name}: sf(isf({p})) = {s}");
        }
        p *= 37.5;
    }
    for p in [0.3, 0.5, 0.7, 0.99, 0.999_999] {
        let c = d.cdf(d.quantile(p));
        let s = d.sf(d.isf(p));
        assert!(
            (c - p).abs() <= tolerance,
            "{name}: cdf(quantile({p})) = {c}"
        );
        assert!((s - p).abs() <= tolerance, "{name}: sf(isf({p})) = {s}");
    }
}

#[test]
fn constructors() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Gamma::new(bad, 1.0).is_none() && Gamma::new(1.0, bad).is_none());
        assert!(Gamma::with_scale(bad, 1.0).is_none() && Gamma::with_scale(1.0, bad).is_none());
        assert!(ChiSquared::new(bad).is_none());
        assert!(Beta::new(bad, 1.0).is_none() && Beta::new(1.0, bad).is_none());
        assert!(StudentT::new(bad).is_none());
        assert!(FisherF::new(bad, 1.0).is_none() && FisherF::new(1.0, bad).is_none());
        assert!(ChiSquared::new(bad as f32).is_none() && StudentT::new(bad as f32).is_none());
    }
    let g = Gamma::new(2.5_f32, 4.0).unwrap();
    assert_eq!((g.shape(), g.rate(), g.scale()), (2.5, 4.0, 0.25));
    let g = Gamma::with_scale(2.5_f64, 4.0).unwrap();
    assert_eq!((g.shape(), g.rate(), g.scale()), (2.5, 0.25, 4.0));
    assert_eq!(ChiSquared::new(3.0_f64).unwrap().k(), 3.0);
    let b = Beta::new(2.0_f32, 3.0).unwrap();
    assert_eq!((b.a(), b.b()), (2.0, 3.0));
    assert_eq!(StudentT::new(7.0_f64).unwrap().nu(), 7.0);
    let f = FisherF::new(5.0_f64, 2.0).unwrap();
    assert_eq!((f.d1(), f.d2()), (5.0, 2.0));
}

#[test]
fn special_values() {
    let inf = f64::INFINITY;
    for shape in [0.25, 1.0, 3.5] {
        common_values(&Gamma::new(shape, 2.0_f64).unwrap(), 0.0, inf);
        common_values(&Gamma::with_scale(shape as f32, 2.0).unwrap(), 0.0, inf);
        common_values(&ChiSquared::new(2.0 * shape).unwrap(), 0.0, inf);
        common_values(&ChiSquared::new(2.0 * shape as f32).unwrap(), 0.0, inf);
        common_values(&Beta::new(shape, 2.0_f64).unwrap(), 0.0, 1.0);
        common_values(&Beta::new(2.0_f32, shape as f32).unwrap(), 0.0, 1.0);
        common_values(&StudentT::new(shape).unwrap(), -inf, inf);
        common_values(&StudentT::new(shape as f32).unwrap(), -inf, inf);
        common_values(&FisherF::new(2.0 * shape, 3.0_f64).unwrap(), 0.0, inf);
        common_values(
            &FisherF::new(3.0_f32, 2.0 * shape as f32).unwrap(),
            0.0,
            inf,
        );
    }
    common_values(&StudentT::new(1e300_f64).unwrap(), -inf, inf);
    common_values(&StudentT::new(1e20_f64).unwrap(), -inf, inf);

    // The density at the end of the support: infinite, the scale's own value, or 0.
    let at0 = |shape: f64| {
        let g = Gamma::new(shape, 2.0_f64).unwrap();
        (g.pdf(0.0), g.ln_pdf(0.0))
    };
    assert_eq!(at0(0.5), (inf, inf));
    assert_eq!(at0(1.0).0, 2.0);
    assert_eq!(at0(1.5), (0.0, -inf));
    assert_eq!(Gamma::with_scale(1.0_f64, 4.0).unwrap().pdf(0.0), 0.25);
    assert_eq!(ChiSquared::new(1.0_f64).unwrap().pdf(0.0), inf);
    assert_eq!(ChiSquared::new(2.0_f64).unwrap().pdf(0.0), 0.5);
    assert_eq!(ChiSquared::new(3.0_f64).unwrap().pdf(0.0), 0.0);
    assert_eq!(FisherF::new(1.0_f64, 3.0).unwrap().pdf(0.0), inf);
    assert_eq!(FisherF::new(2.0_f64, 3.0).unwrap().pdf(0.0), 1.0);
    assert_eq!(FisherF::new(2.0_f64, 3.0).unwrap().ln_pdf(0.0), 0.0);
    assert_eq!(FisherF::new(3.0_f64, 3.0).unwrap().pdf(0.0), 0.0);
    let b = Beta::new(0.5_f64, 1.0).unwrap();
    assert_eq!((b.pdf(0.0), b.pdf(1.0)), (inf, 0.5));
    let b = Beta::new(1.0_f64, 3.0).unwrap();
    assert_eq!((b.pdf(0.0), b.pdf(1.0)), (3.0, 0.0));
    let b = Beta::new(4.0_f64, 0.25).unwrap();
    assert_eq!((b.pdf(0.0), b.pdf(1.0)), (0.0, inf));

    // The uniform distribution as a beta one, exactly.
    let u = Beta::new(1.0_f64, 1.0).unwrap();
    for x in [1e-300, 0.125, 0.3, 0.5, 0.9, 1.0 - 1e-16] {
        assert_eq!((u.pdf(x), u.ln_pdf(x)), (1.0, 0.0));
        assert_eq!((u.cdf(x), u.sf(x)), (x, 1.0 - x));
    }
    assert_eq!(u.entropy(), 0.0);

    // Student's distribution about 0.
    for nu in [1e-3, 0.5, 1.0, 4.0, 1e6, 1e20, 1e300] {
        let t = StudentT::new(nu).unwrap();
        assert_eq!((t.cdf(0.0), t.sf(0.0)), (0.5, 0.5));
        assert_eq!((t.quantile(0.5), t.isf(0.5)), (0.0, 0.0));
        for x in [1e-200_f64, 1e-3, 0.7, 3.0, 40.0, 1e10, 1e200] {
            assert_eq!(t.cdf(-x).to_bits(), t.sf(x).to_bits());
            assert_eq!(t.cdf(x).to_bits(), t.sf(-x).to_bits());
            assert_eq!(t.pdf(x).to_bits(), t.pdf(-x).to_bits());
        }
        for p in [1e-300, 1e-10, 0.2, 0.5, 0.9] {
            assert_eq!(t.quantile(p), -t.isf(p));
        }
    }
}

#[test]
fn moments_that_do_not_exist() {
    let inf = f64::INFINITY;
    let t = |nu: f64| {
        let d = StudentT::new(nu).unwrap();
        (d.mean(), d.variance(), d.skewness(), d.kurtosis())
    };
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    let all = |got: (f64, f64, f64, f64), want: (f64, f64, f64, f64)| {
        assert!(
            same(got.0, want.0)
                && same(got.1, want.1)
                && same(got.2, want.2)
                && same(got.3, want.3),
            "{got:?} for {want:?}"
        );
    };
    let nan = f64::NAN;
    all(t(0.5), (nan, nan, nan, nan));
    all(t(1.0), (nan, nan, nan, nan));
    all(t(1.5), (0.0, inf, nan, nan));
    all(t(2.0), (0.0, inf, nan, nan));
    all(t(3.0), (0.0, 3.0, nan, inf));
    all(t(4.0), (0.0, 2.0, 0.0, inf));
    all(t(6.0), (0.0, 1.5, 0.0, 3.0));
    assert!(StudentT::new(1.0_f64).unwrap().std_dev().is_nan());
    let f = |d2: f64| {
        let d = FisherF::new(3.0, d2).unwrap();
        (d.mean(), d.variance(), d.skewness(), d.kurtosis())
    };
    all(f(1.0), (inf, nan, nan, nan));
    all(f(2.0), (inf, nan, nan, nan));
    all(f(4.0), (2.0, inf, nan, nan));
    // 2·6²·(3 + 6 − 2)/(3·4²·2) = 504/96.
    all(f(6.0), (1.5, 5.25, inf, nan));
    let k8 = f(8.0);
    assert!(k8.2.is_finite() && k8.3 == inf);
    let k9 = f(9.0);
    assert!(k9.2.is_finite() && k9.3.is_finite());
    // The entropies exist for every parameter.
    assert!(StudentT::new(0.5_f64).unwrap().entropy().is_finite());
    assert!(FisherF::new(0.5_f64, 0.5).unwrap().entropy().is_finite());
}

#[test]
fn identities() {
    // A gamma distribution by its rate and by the reciprocal scale, a power of two.
    for shape in [1e-3, 0.5, 1.0, 7.25, 400.0, 1e6] {
        let r = Gamma::new(shape, 0.25_f64).unwrap();
        let s = Gamma::with_scale(shape, 4.0_f64).unwrap();
        let c = ChiSquared::new(2.0 * shape).unwrap();
        let h = Gamma::new(shape, 0.5_f64).unwrap();
        for x in [1e-300, 1e-5, 0.3, 2.0, 9.5, 300.0, 1e6, 4e6] {
            assert_eq!(r.pdf(x).to_bits(), s.pdf(x).to_bits());
            assert_eq!(r.cdf(x).to_bits(), s.cdf(x).to_bits());
            assert_eq!(r.sf(x).to_bits(), s.sf(x).to_bits());
            // The chi-squared distribution is the gamma one of half the shape and rate 1/2.
            assert_eq!(c.cdf(x).to_bits(), h.cdf(x).to_bits());
            assert_eq!(c.sf(x).to_bits(), h.sf(x).to_bits());
            assert_eq!(c.pdf(x).to_bits(), h.pdf(x).to_bits());
        }
        for p in [1e-200, 0.01, 0.5, 0.99] {
            assert_eq!(r.quantile(p), s.quantile(p));
            assert_eq!(c.quantile(p), h.quantile(p));
            assert_eq!(c.isf(p), h.isf(p));
        }
        assert_eq!((r.mean(), r.variance()), (s.mean(), s.variance()));
        assert_eq!(r.entropy(), s.entropy());
    }
    // cdf + sf = 1.
    let close = |c: f64, s: f64| assert!((c + s - 1.0).abs() <= 4.0 * f64::EPSILON, "{c} + {s}");
    for &(a, b) in &[(0.3, 0.7), (1.0, 4.0), (2.5, 2.5), (40.0, 3.0), (1e3, 2e3)] {
        let beta = Beta::new(a, b).unwrap();
        let f = FisherF::new(2.0 * a, 2.0 * b).unwrap();
        let g = Gamma::new(a, b).unwrap();
        let t = StudentT::new(a).unwrap();
        for x in [1e-9, 0.01, 0.2, 0.5, 0.8, 0.999] {
            close(beta.cdf(x), beta.sf(x));
            close(f.cdf(4.0 * x), f.sf(4.0 * x));
            close(g.cdf(a / b * 2.0 * x), g.sf(a / b * 2.0 * x));
            close(t.cdf(8.0 * x - 4.0), t.sf(8.0 * x - 4.0));
        }
        // The mirror image of a beta distribution.
        let mirror = Beta::new(b, a).unwrap();
        for x in [0.125, 0.25, 0.5, 0.75] {
            assert_eq!(beta.cdf(x), mirror.sf(1.0 - x));
            assert_eq!(beta.pdf(x), mirror.pdf(1.0 - x));
        }
        round_trips("beta", &beta, 1e-12);
        round_trips("fisher_f", &f, 1e-12);
        round_trips("gamma", &g, 1e-12);
        round_trips("student_t", &t, 1e-12);
        round_trips("chi_squared", &ChiSquared::new(a).unwrap(), 1e-12);
    }
    // The square of a Student variable is an F one: P(|T| ≤ x) = P(F(1, ν) ≤ x²).
    for nu in [0.5, 1.0, 3.0, 30.0, 1e4] {
        let t = StudentT::new(nu).unwrap();
        let f = FisherF::new(1.0, nu).unwrap();
        for x in [0.25_f64, 0.5, 1.0, 2.0, 8.0, 64.0] {
            let two_sided = 2.0 * t.sf(x);
            let upper = f.sf(x * x);
            assert!((two_sided - upper).abs() <= 4.0 * f64::EPSILON * upper);
        }
    }
    // Many degrees of freedom: the normal distribution.
    let z = a::math::stats::Normal::<f64>::standard();
    let t = StudentT::new(1e300_f64).unwrap();
    for x in [-37.0, -9.0, -1.0, -1e-5, 0.5, 3.0, 12.0] {
        assert_eq!(t.cdf(x), z.cdf(x));
        assert_eq!(t.sf(x), z.sf(x));
        assert_eq!(t.pdf(x), z.pdf(x));
    }
    for p in [1e-300, 1e-9, 0.3, 0.5, 0.8] {
        assert_eq!(t.quantile(p), z.quantile(p));
        assert_eq!(t.isf(p), z.isf(p));
    }
}
