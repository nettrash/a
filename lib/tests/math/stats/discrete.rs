//! The discrete distributions against mpmath.

use super::common::{F32, F64, check};
use a::math::stats::{Discrete, Moments, Poisson, Real};

/// `pmf`, `ln_pmf`, `cdf` and `sf` at `k`.
fn functions<T: Real, D: Discrete<T>>(d: &D, k: f64) -> Vec<f64> {
    let k = k as i64;
    vec![
        d.pmf(k).to_f64(),
        d.ln_pmf(k).to_f64(),
        d.cdf(k).to_f64(),
        d.sf(k).to_f64(),
    ]
}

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
fn poisson_against_mpmath() {
    let p64 = |a: &[f64]| Poisson::new(a[0]).unwrap();
    let p32 = |a: &[f64]| Poisson::new(a[0] as f32).unwrap();
    check(
        "poisson f64",
        include_str!("data/poisson_fn_f64.txt"),
        F64,
        &[0.51, 0.51, 1.0, 1.0],
        |a| functions(&p64(a), a[1]),
    );
    check(
        "poisson f32",
        include_str!("data/poisson_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&p32(a), a[1]),
    );
    check(
        "poisson large f64",
        include_str!("data/poisson_pmf_f64.txt"),
        F64,
        &[0.51; 2],
        |a| functions(&p64(a), a[1])[..2].to_vec(),
    );
    check(
        "poisson large f32",
        include_str!("data/poisson_pmf_f32.txt"),
        F32,
        &[0.51; 2],
        |a| functions(&p32(a), a[1])[..2].to_vec(),
    );
    check(
        "poisson moments f64",
        include_str!("data/poisson_moments_f64.txt"),
        F64,
        &[0.0, 0.0, 0.51, 0.51, 1.0],
        |a| moments(&p64(a)),
    );
    check(
        "poisson moments f32",
        include_str!("data/poisson_moments_f32.txt"),
        F32,
        &[0.0, 0.0, 0.51, 0.51, 0.51],
        |a| moments(&p32(a)),
    );
}
