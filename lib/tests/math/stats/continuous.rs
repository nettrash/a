//! The continuous distributions against mpmath.

use super::common::{F32, F64, check, check_in_units};
use a::math::stats::{Continuous, Exponential, Moments, Normal, Real, Uniform};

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

#[test]
fn normal_against_mpmath() {
    let n64 = |a: &[f64]| Normal::new(a[0], a[1]).unwrap();
    let n32 = |a: &[f64]| Normal::new(a[0] as f32, a[1] as f32).unwrap();
    check(
        "normal f64",
        include_str!("data/normal_fn_f64.txt"),
        F64,
        &[0.51, 0.51, 1.1, 1.1],
        |a| functions(&n64(a), a[2]),
    );
    check(
        "normal f32",
        include_str!("data/normal_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&n32(a), a[2]),
    );
    // A quantile is `μ + σz`: where the two cancel, the rounding of `z` reaches the result times
    // `κ = |σz/x| = |(x − μ)/x|`.
    let kappa = |c: &super::common::Case, i: usize| {
        let x = c.refs[i].0;
        if x.is_finite() && x != 0.0 {
            ((x - c.args[0]) / x).abs()
        } else {
            1.0
        }
    };
    check_in_units(
        "normal inverses f64",
        include_str!("data/normal_inv_f64.txt"),
        F64,
        &[1.5; 2],
        |a| inverses(&n64(a), a[2]),
        kappa,
    );
    check_in_units(
        "normal inverses f32",
        include_str!("data/normal_inv_f32.txt"),
        F32,
        &[0.51; 2],
        |a| inverses(&n32(a), a[2]),
        kappa,
    );
    check(
        "normal moments f64",
        include_str!("data/normal_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&n64(a)),
    );
    check(
        "normal moments f32",
        include_str!("data/normal_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&n32(a)),
    );
}

#[test]
fn uniform_against_mpmath() {
    let u64 = |a: &[f64]| Uniform::new(a[0], a[1]).unwrap();
    let u32 = |a: &[f64]| Uniform::new(a[0] as f32, a[1] as f32).unwrap();
    check(
        "uniform f64",
        include_str!("data/uniform_fn_f64.txt"),
        F64,
        &[0.51; 4],
        |a| functions(&u64(a), a[2]),
    );
    check(
        "uniform f32",
        include_str!("data/uniform_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&u32(a), a[2]),
    );
    check(
        "uniform inverses f64",
        include_str!("data/uniform_inv_f64.txt"),
        F64,
        &[0.51; 2],
        |a| inverses(&u64(a), a[2]),
    );
    check(
        "uniform inverses f32",
        include_str!("data/uniform_inv_f32.txt"),
        F32,
        &[0.51; 2],
        |a| inverses(&u32(a), a[2]),
    );
    check(
        "uniform moments f64",
        include_str!("data/uniform_moments_f64.txt"),
        F64,
        &[0.51, 1.0, 0.0, 0.51, 0.51],
        |a| moments(&u64(a)),
    );
    check(
        "uniform moments f32",
        include_str!("data/uniform_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&u32(a)),
    );
}

#[test]
fn exponential_against_mpmath() {
    let e64 = |a: &[f64]| Exponential::new(a[0]).unwrap();
    let e32 = |a: &[f64]| Exponential::new(a[0] as f32).unwrap();
    check(
        "exponential f64",
        include_str!("data/exponential_fn_f64.txt"),
        F64,
        &[0.51; 4],
        |a| functions(&e64(a), a[1]),
    );
    check(
        "exponential f32",
        include_str!("data/exponential_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&e32(a), a[1]),
    );
    check(
        "exponential inverses f64",
        include_str!("data/exponential_inv_f64.txt"),
        F64,
        &[0.51; 2],
        |a| inverses(&e64(a), a[1]),
    );
    check(
        "exponential inverses f32",
        include_str!("data/exponential_inv_f32.txt"),
        F32,
        &[0.51; 2],
        |a| inverses(&e32(a), a[1]),
    );
    check(
        "exponential moments f64",
        include_str!("data/exponential_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&e64(a)),
    );
    check(
        "exponential moments f32",
        include_str!("data/exponential_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&e32(a)),
    );
}

/// Parameters and arguments at the ends of the range: the limit, never NaN.
#[test]
fn normal_at_the_ends_of_the_range() {
    let wide = Normal::new(0.0_f64, f64::MAX).unwrap();
    assert_eq!(wide.quantile(0.9), f64::INFINITY);
    assert_eq!(wide.isf(0.9), f64::NEG_INFINITY);
    assert_eq!(wide.quantile(0.5), 0.0);
    let narrow = Normal::new(0.0_f64, 1e-170).unwrap();
    assert_eq!(narrow.cdf(1e160), 1.0);
    assert_eq!(narrow.sf(1e160), 0.0);
    assert_eq!(narrow.cdf(-1e160), 0.0);
    assert_eq!(narrow.pdf(1e160), 0.0);
    let far = Normal::new(1e308_f64, 1e308).unwrap();
    assert_eq!(far.quantile(0.9), f64::INFINITY);
    assert_eq!(far.quantile(0.5), 1e308);
    assert!(far.quantile(0.1).is_finite());
    let scales = [5e-324, 1e-300, 1e-170, 1.0, 1e170, 1e300, f64::MAX];
    let points = [
        -f64::MAX,
        -1e300,
        -1e160,
        -1.0,
        -5e-324,
        0.0,
        5e-324,
        1.0,
        1e160,
        1e300,
        f64::MAX,
    ];
    for &mu in &points {
        for &sigma in &scales {
            let n = Normal::new(mu, sigma).unwrap();
            for &x in &points {
                for v in [n.pdf(x), n.ln_pdf(x), n.cdf(x), n.sf(x)] {
                    assert!(!v.is_nan(), "mu {mu:e} sigma {sigma:e} x {x:e}");
                }
            }
            for p in [0.0, 1e-300, 0.1, 0.5, 0.9, 1.0] {
                assert!(
                    !n.quantile(p).is_nan(),
                    "quantile mu {mu:e} sigma {sigma:e} p {p:e}"
                );
                assert!(!n.isf(p).is_nan(), "isf mu {mu:e} sigma {sigma:e} p {p:e}");
            }
        }
    }
}
