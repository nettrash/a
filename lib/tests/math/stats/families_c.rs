//! The discrete distributions of counts (Bernoulli, binomial, geometric, negative binomial,
//! hypergeometric, discrete uniform) against mpmath (`data/gen_c.py`), and their plumbing.

use super::common::{F32, F64, check};
use a::math::stats::{
    Bernoulli, Binomial, Discrete, DiscreteUniform, Geometric, Hypergeometric, Moments,
    NegativeBinomial, Real,
};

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

/// `pmf` and `ln_pmf` at `k`.
fn probabilities<T: Real, D: Discrete<T>>(d: &D, k: f64) -> Vec<f64> {
    let k = k as i64;
    vec![d.pmf(k).to_f64(), d.ln_pmf(k).to_f64()]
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
fn bernoulli_against_mpmath() {
    let d64 = |a: &[f64]| Bernoulli::new(a[0]).unwrap();
    let d32 = |a: &[f64]| Bernoulli::new(a[0] as f32).unwrap();
    check(
        "bernoulli f64",
        include_str!("data/bernoulli_fn_f64.txt"),
        F64,
        &[0.5, 0.51, 0.5, 0.5],
        |a| functions(&d64(a), a[1]),
    );
    check(
        "bernoulli f32",
        include_str!("data/bernoulli_fn_f32.txt"),
        F32,
        &[0.5, 0.51, 0.5, 0.5],
        |a| functions(&d32(a), a[1]),
    );
    check(
        "bernoulli moments f64",
        include_str!("data/bernoulli_moments_f64.txt"),
        F64,
        &[0.0, 0.51, 0.51, 0.51, 0.51],
        |a| moments(&d64(a)),
    );
    check(
        "bernoulli moments f32",
        include_str!("data/bernoulli_moments_f32.txt"),
        F32,
        &[0.0, 0.51, 0.51, 0.51, 0.51],
        |a| moments(&d32(a)),
    );
}

#[test]
fn geometric_against_mpmath() {
    let d64 = |a: &[f64]| Geometric::new(a[0]).unwrap();
    let d32 = |a: &[f64]| Geometric::new(a[0] as f32).unwrap();
    check(
        "geometric f64",
        include_str!("data/geometric_fn_f64.txt"),
        F64,
        &[0.51; 4],
        |a| functions(&d64(a), a[1]),
    );
    check(
        "geometric f32",
        include_str!("data/geometric_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&d32(a), a[1]),
    );
    check(
        "geometric moments f64",
        include_str!("data/geometric_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&d64(a)),
    );
    check(
        "geometric moments f32",
        include_str!("data/geometric_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&d32(a)),
    );
}

#[test]
fn discrete_uniform_against_mpmath() {
    fn d<T: Real>(a: &[f64]) -> DiscreteUniform<T> {
        DiscreteUniform::new(a[0] as i64, a[1] as i64).unwrap()
    }
    check(
        "discrete uniform f64",
        include_str!("data/discrete_uniform_fn_f64.txt"),
        F64,
        &[0.51; 4],
        |a| functions(&d::<f64>(a), a[2]),
    );
    check(
        "discrete uniform f32",
        include_str!("data/discrete_uniform_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&d::<f32>(a), a[2]),
    );
    check(
        "discrete uniform moments f64",
        include_str!("data/discrete_uniform_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&d::<f64>(a)),
    );
    check(
        "discrete uniform moments f32",
        include_str!("data/discrete_uniform_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&d::<f32>(a)),
    );
}

#[test]
fn binomial_against_mpmath() {
    let d64 = |a: &[f64]| Binomial::new(a[0] as u64, a[1]).unwrap();
    let d32 = |a: &[f64]| Binomial::new(a[0] as u64, a[1] as f32).unwrap();
    check(
        "binomial f64",
        include_str!("data/binomial_fn_f64.txt"),
        F64,
        &[0.51, 0.51, 1.5, 1.5],
        |a| functions(&d64(a), a[2]),
    );
    check(
        "binomial f32",
        include_str!("data/binomial_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&d32(a), a[2]),
    );
    check(
        "binomial large f64",
        include_str!("data/binomial_pmf_f64.txt"),
        F64,
        &[0.51; 2],
        |a| probabilities(&d64(a), a[2]),
    );
    check(
        "binomial large f32",
        include_str!("data/binomial_pmf_f32.txt"),
        F32,
        &[0.51; 2],
        |a| probabilities(&d32(a), a[2]),
    );
    check(
        "binomial moments f64",
        include_str!("data/binomial_moments_f64.txt"),
        F64,
        &[0.5, 0.51, 0.51, 0.51, 0.51],
        |a| moments(&d64(a)),
    );
    check(
        "binomial moments f32",
        include_str!("data/binomial_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&d32(a)),
    );
}

#[test]
fn negative_binomial_against_mpmath() {
    let d64 = |a: &[f64]| NegativeBinomial::new(a[0], a[1]).unwrap();
    let d32 = |a: &[f64]| NegativeBinomial::new(a[0] as f32, a[1] as f32).unwrap();
    check(
        "negative binomial f64",
        include_str!("data/negative_binomial_fn_f64.txt"),
        F64,
        &[0.51, 0.51, 1.5, 1.5],
        |a| functions(&d64(a), a[2]),
    );
    check(
        "negative binomial f32",
        include_str!("data/negative_binomial_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&d32(a), a[2]),
    );
    check(
        "negative binomial wide f64",
        include_str!("data/negative_binomial_pmf_f64.txt"),
        F64,
        &[0.51; 2],
        |a| probabilities(&d64(a), a[2]),
    );
    check(
        "negative binomial wide f32",
        include_str!("data/negative_binomial_pmf_f32.txt"),
        F32,
        &[0.51; 2],
        |a| probabilities(&d32(a), a[2]),
    );
    check(
        "negative binomial moments f64",
        include_str!("data/negative_binomial_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&d64(a)),
    );
    check(
        "negative binomial moments f32",
        include_str!("data/negative_binomial_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&d32(a)),
    );
}

#[test]
fn hypergeometric_against_mpmath() {
    fn d<T: Real>(a: &[f64]) -> Hypergeometric<T> {
        Hypergeometric::new(a[0] as u64, a[1] as u64, a[2] as u64).unwrap()
    }
    check(
        "hypergeometric f64",
        include_str!("data/hypergeometric_fn_f64.txt"),
        F64,
        &[0.51; 4],
        |a| functions(&d::<f64>(a), a[3]),
    );
    check(
        "hypergeometric f32",
        include_str!("data/hypergeometric_fn_f32.txt"),
        F32,
        &[0.51; 4],
        |a| functions(&d::<f32>(a), a[3]),
    );
    check(
        "hypergeometric large f64",
        include_str!("data/hypergeometric_pmf_f64.txt"),
        F64,
        &[0.51; 2],
        |a| probabilities(&d::<f64>(a), a[3]),
    );
    check(
        "hypergeometric large f32",
        include_str!("data/hypergeometric_pmf_f32.txt"),
        F32,
        &[0.51; 2],
        |a| probabilities(&d::<f32>(a), a[3]),
    );
    check(
        "hypergeometric moments f64",
        include_str!("data/hypergeometric_moments_f64.txt"),
        F64,
        &[0.51; 5],
        |a| moments(&d::<f64>(a)),
    );
    check(
        "hypergeometric moments f32",
        include_str!("data/hypergeometric_moments_f32.txt"),
        F32,
        &[0.51; 5],
        |a| moments(&d::<f32>(a)),
    );
}

#[test]
fn parameters_are_checked_once() {
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(Bernoulli::new(bad).is_none());
        assert!(Bernoulli::new(bad as f32).is_none());
        assert!(Binomial::new(5, bad).is_none());
        assert!(Binomial::new(5, bad as f32).is_none());
        assert!(Geometric::new(bad).is_none());
        assert!(Geometric::new(bad as f32).is_none());
        assert!(NegativeBinomial::new(2.0, bad).is_none());
        assert!(NegativeBinomial::new(2.0, bad as f32).is_none());
    }
    // The ends of the unit interval: a trial may never or always succeed, a wait may not be
    // endless.
    assert!(Bernoulli::new(0.0f64).is_some() && Bernoulli::new(1.0f64).is_some());
    assert!(Binomial::new(5, 0.0f64).is_some() && Binomial::new(5, 1.0f64).is_some());
    assert!(Geometric::new(0.0f64).is_none() && Geometric::new(1.0f64).is_some());
    assert!(NegativeBinomial::new(2.0f64, 0.0).is_none());
    assert!(NegativeBinomial::new(2.0f64, 1.0).is_some());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(NegativeBinomial::new(bad, 0.5).is_none());
        assert!(NegativeBinomial::new(bad as f32, 0.5).is_none());
    }
    assert!(Binomial::new(1 << 53, 0.5f64).is_some());
    assert!(Binomial::new((1 << 53) + 1, 0.5f64).is_none());
    assert!(Hypergeometric::<f64>::new(1 << 53, 1, 1).is_some());
    assert!(Hypergeometric::<f64>::new((1 << 53) + 1, 1, 1).is_none());
    assert!(Hypergeometric::<f64>::new(10, 11, 1).is_none());
    assert!(Hypergeometric::<f64>::new(10, 1, 11).is_none());
    assert!(Hypergeometric::<f32>::new(0, 0, 0).is_some());
    assert!(DiscreteUniform::<f64>::new(1, 0).is_none());
    assert!(DiscreteUniform::<f64>::new(i64::MIN, i64::MAX).is_some());

    assert_eq!(Bernoulli::new(0.25f32).unwrap().p(), 0.25);
    let b = Binomial::new(7, 0.25f64).unwrap();
    assert_eq!((b.n(), b.p()), (7, 0.25));
    assert_eq!(Geometric::new(0.25f64).unwrap().p(), 0.25);
    let nb = NegativeBinomial::new(2.5f32, 0.25).unwrap();
    assert_eq!((nb.r(), nb.p()), (2.5, 0.25));
    let h = Hypergeometric::<f32>::new(50, 5, 10).unwrap();
    assert_eq!((h.population(), h.successes(), h.draws()), (50, 5, 10));
    let u = DiscreteUniform::<f64>::new(-2, 3).unwrap();
    assert_eq!((u.a(), u.b()), (-2, 3));
    // The types are values: copied and compared.
    let copy = u;
    assert_eq!(copy, u);
    assert_ne!(u, DiscreteUniform::new(-2, 4).unwrap());
}

/// Outside `low..=high` (the support) there is no probability, in both float types.
fn outside<D: Discrete<f64> + Discrete<f32>>(d: &D, low: i64, high: Option<i64>) {
    let below = [low - 1, low - 2, i64::MIN];
    for k in below.into_iter().filter(|&k| k < low) {
        assert_eq!(Discrete::<f64>::pmf(d, k), 0.0);
        assert_eq!(Discrete::<f64>::ln_pmf(d, k), f64::NEG_INFINITY);
        assert_eq!(Discrete::<f64>::cdf(d, k), 0.0);
        assert_eq!(Discrete::<f64>::sf(d, k), 1.0);
        assert_eq!(Discrete::<f32>::pmf(d, k), 0.0);
        assert_eq!(Discrete::<f32>::ln_pmf(d, k), f32::NEG_INFINITY);
        assert_eq!(Discrete::<f32>::cdf(d, k), 0.0);
        assert_eq!(Discrete::<f32>::sf(d, k), 1.0);
    }
    let Some(high) = high else { return };
    assert_eq!(Discrete::<f64>::cdf(d, high), 1.0);
    assert_eq!(Discrete::<f64>::sf(d, high), 0.0);
    let above = [high.saturating_add(1), high.saturating_add(2), i64::MAX];
    for k in above.into_iter().filter(|&k| k > high) {
        assert_eq!(Discrete::<f64>::pmf(d, k), 0.0);
        assert_eq!(Discrete::<f64>::ln_pmf(d, k), f64::NEG_INFINITY);
        assert_eq!(Discrete::<f64>::cdf(d, k), 1.0);
        assert_eq!(Discrete::<f64>::sf(d, k), 0.0);
        assert_eq!(Discrete::<f32>::pmf(d, k), 0.0);
        assert_eq!(Discrete::<f32>::cdf(d, k), 1.0);
        assert_eq!(Discrete::<f32>::sf(d, k), 0.0);
    }
}

/// A distribution of both float types from the same parameters.
struct Both<A, B>(A, B);

macro_rules! both {
    ($($f:ident -> $r:ty),*) => {
        impl<A: Discrete<f64>, B: Discrete<f32>> Discrete<f64> for Both<A, B> {
            $(fn $f(&self, k: i64) -> $r { self.0.$f(k) as $r })*
            fn quantile(&self, p: f64) -> Option<i64> { self.0.quantile(p) }
            fn isf(&self, q: f64) -> Option<i64> { self.0.isf(q) }
        }
    };
}
both!(pmf -> f64, ln_pmf -> f64, cdf -> f64, sf -> f64);

impl<A: Discrete<f64>, B: Discrete<f32>> Discrete<f32> for Both<A, B> {
    fn pmf(&self, k: i64) -> f32 {
        self.1.pmf(k)
    }
    fn ln_pmf(&self, k: i64) -> f32 {
        self.1.ln_pmf(k)
    }
    fn cdf(&self, k: i64) -> f32 {
        self.1.cdf(k)
    }
    fn sf(&self, k: i64) -> f32 {
        self.1.sf(k)
    }
    fn quantile(&self, p: f32) -> Option<i64> {
        self.1.quantile(p)
    }
    fn isf(&self, q: f32) -> Option<i64> {
        self.1.isf(q)
    }
}

#[test]
fn supports() {
    for p in [0.0, 1e-300, 0.25, 0.5, 1.0 - f64::EPSILON / 2.0, 1.0] {
        let b = Both(
            Bernoulli::new(p).unwrap(),
            Bernoulli::new(p as f32).unwrap(),
        );
        outside(&b, 0, Some(1));
        for n in [0u64, 1, 2, 17, 1 << 53] {
            let b = Both(
                Binomial::new(n, p).unwrap(),
                Binomial::new(n, p as f32).unwrap(),
            );
            outside(&b, 0, Some(n as i64));
        }
        // (1e-300 is 0 in f32, and no parameter of a wait.)
        if p > 0.0 && p as f32 > 0.0 {
            let g = Both(
                Geometric::new(p).unwrap(),
                Geometric::new(p as f32).unwrap(),
            );
            outside(&g, 0, None);
            for r in [1e-30, 0.5, 1.0, 7.0, 1e15] {
                let nb = Both(
                    NegativeBinomial::new(r, p).unwrap(),
                    NegativeBinomial::new(r as f32, p as f32).unwrap(),
                );
                outside(&nb, 0, None);
            }
        }
    }
    for (nn, kk, n) in [
        (0u64, 0u64, 0u64),
        (1, 0, 1),
        (1, 1, 1),
        (10, 3, 4),
        (10, 7, 8),
        (10, 10, 4),
        (10, 4, 0),
        (1000, 999, 999),
        (1 << 53, 1 << 52, 1 << 20),
    ] {
        let h = Both(
            Hypergeometric::<f64>::new(nn, kk, n).unwrap(),
            Hypergeometric::<f32>::new(nn, kk, n).unwrap(),
        );
        let low = (n + kk).saturating_sub(nn) as i64;
        outside(&h, low, Some(n.min(kk) as i64));
    }
    for (a, b) in [(0, 0), (-3, 4), (i64::MIN + 2, -5), (5, i64::MAX - 2)] {
        let u = Both(
            DiscreteUniform::<f64>::new(a, b).unwrap(),
            DiscreteUniform::<f32>::new(a, b).unwrap(),
        );
        outside(&u, a, Some(b));
    }
    // The whole of an i64: 2⁶⁴ values.
    let all = DiscreteUniform::<f64>::new(i64::MIN, i64::MAX).unwrap();
    let step = 1.0 / 18_446_744_073_709_551_616.0;
    assert_eq!(all.pmf(0), step);
    assert_eq!(all.cdf(i64::MIN), step);
    assert_eq!(all.cdf(-1), 0.5);
    assert_eq!(all.sf(-1), 0.5);
    assert_eq!((all.cdf(i64::MAX), all.sf(i64::MAX)), (1.0, 0.0));
    assert_eq!(all.mean(), -0.5);
}

#[test]
fn points() {
    // All the probability at one point: the functions are exact and the shape is not defined.
    fn point<D: Discrete<f64> + Moments<f64>>(d: &D, at: i64) {
        assert_eq!((d.pmf(at), d.ln_pmf(at)), (1.0, 0.0));
        assert_eq!((d.cdf(at), d.sf(at)), (1.0, 0.0));
        assert_eq!((d.cdf(at - 1), d.sf(at - 1)), (0.0, 1.0));
        assert_eq!((d.pmf(at - 1), d.pmf(at + 1)), (0.0, 0.0));
        assert_eq!(d.ln_pmf(at + 1), f64::NEG_INFINITY);
        for p in [0.0, 1e-300, 0.5, 1.0] {
            assert_eq!(d.quantile(p), Some(at), "quantile({p})");
            assert_eq!(d.isf(p), Some(at), "isf({p})");
        }
        assert_eq!((d.mean(), d.variance()), (at as f64, 0.0));
        assert_eq!(d.entropy(), 0.0);
        assert!(d.skewness().is_nan() && d.kurtosis().is_nan());
    }
    point(&Bernoulli::new(0.0f64).unwrap(), 0);
    point(&Bernoulli::new(1.0f64).unwrap(), 1);
    point(&Binomial::new(0, 0.5f64).unwrap(), 0);
    point(&Binomial::new(9, 0.0f64).unwrap(), 0);
    point(&Binomial::new(9, 1.0f64).unwrap(), 9);
    point(&Geometric::new(1.0f64).unwrap(), 0);
    point(&NegativeBinomial::new(2.5f64, 1.0).unwrap(), 0);
    point(&Hypergeometric::<f64>::new(0, 0, 0).unwrap(), 0);
    point(&Hypergeometric::<f64>::new(10, 0, 4).unwrap(), 0);
    point(&Hypergeometric::<f64>::new(10, 10, 4).unwrap(), 4);
    point(&Hypergeometric::<f64>::new(10, 4, 10).unwrap(), 4);
    point(&Hypergeometric::<f64>::new(10, 4, 0).unwrap(), 0);
    point(&DiscreteUniform::<f64>::new(-7, -7).unwrap(), -7);
}

/// `quantile` and `isf` by their definitions, against the distribution's own `cdf` and `sf`,
/// for a support that starts at `low`.
fn inverses<T: Real, D: Discrete<T>>(name: &str, d: &D, low: i64, bounded: bool) {
    let ps = [
        5e-324,
        1e-300,
        1e-40,
        1e-17,
        1e-9,
        1e-3,
        0.01,
        0.1,
        0.25,
        0.3,
        0.5,
        0.7,
        0.75,
        0.9,
        0.99,
        0.999999,
        0.9999999999,
    ];
    // (Every sixth under Miri.)
    let stride = if cfg!(miri) { 6 } else { 1 };
    for p in ps.into_iter().step_by(stride) {
        let p = T::from_f64(p);
        let pv = p.to_f64();
        if pv == 0.0 || pv == 1.0 {
            // (A probability below an f32.)
            continue;
        }
        // (No k of an i64 may reach p, on an unbounded support.)
        match d.quantile(p) {
            Some(k) => {
                assert!(d.cdf(k).to_f64() >= pv, "{name}: quantile({pv}) = {k}");
                assert!(
                    k == low || d.cdf(k - 1).to_f64() < pv,
                    "{name}: quantile({pv}) = {k} is not the least"
                );
            }
            None => assert!(
                !bounded && d.cdf(i64::MAX).to_f64() < pv,
                "{name}: quantile({pv})"
            ),
        }
        match d.isf(p) {
            Some(k) => {
                assert!(d.sf(k).to_f64() <= pv, "{name}: isf({pv}) = {k}");
                assert!(
                    k == low || d.sf(k - 1).to_f64() > pv,
                    "{name}: isf({pv}) = {k} is not the least"
                );
            }
            None => assert!(
                !bounded && d.sf(i64::MAX).to_f64() > pv,
                "{name}: isf({pv})"
            ),
        }
    }
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY, -f64::INFINITY] {
        assert_eq!(
            d.quantile(T::from_f64(bad)),
            None,
            "{name}: quantile({bad})"
        );
        assert_eq!(d.isf(T::from_f64(bad)), None, "{name}: isf({bad})");
    }
    // The ends: the least value of the support, and the greatest if there is one.
    assert_eq!(d.quantile(T::ZERO), Some(low), "{name}: quantile(0)");
    assert_eq!(d.isf(T::ONE), Some(low), "{name}: isf(1)");
    assert_eq!(d.quantile(T::ONE).is_some(), bounded, "{name}: quantile(1)");
    assert_eq!(d.isf(T::ZERO).is_some(), bounded, "{name}: isf(0)");
}

#[test]
fn quantiles_by_the_definition() {
    // (Fewer parameters under Miri, which runs each search some thousand times slower.)
    let pick = |all: &[f64]| -> Vec<f64> {
        let stride = if cfg!(miri) { 3 } else { 1 };
        all.iter().copied().step_by(stride).collect()
    };
    for p in pick(&[1e-300, 1e-12, 1e-3, 0.03, 0.25, 0.5, 0.9, 1.0 - 1e-9]) {
        // (In f32, 1e-300 is 0 and 1 − 1e-9 is 1: other supports.)
        let single = p as f32 > 0.0 && (p as f32) < 1.0;
        inverses("bernoulli", &Bernoulli::new(p).unwrap(), 0, true);
        if single {
            inverses("bernoulli", &Bernoulli::new(p as f32).unwrap(), 0, true);
        }
        assert_eq!(Bernoulli::new(p).unwrap().quantile(1.0), Some(1));
        inverses("geometric", &Geometric::new(p).unwrap(), 0, false);
        if single {
            inverses("geometric", &Geometric::new(p as f32).unwrap(), 0, false);
        }
        for n in pick(&[1.0, 2.0, 7.0, 40.0, 1000.0, 1e6, 4e12]) {
            let n = n as u64;
            let name = format!("binomial({n}, {p})");
            let b = Binomial::new(n, p).unwrap();
            inverses(&name, &b, 0, true);
            assert_eq!(
                (b.quantile(1.0), b.isf(0.0)),
                (Some(n as i64), Some(n as i64))
            );
            if single {
                inverses(&name, &Binomial::new(n, p as f32).unwrap(), 0, true);
            }
        }
        for r in pick(&[1e-3, 0.5, 1.0, 2.5, 40.0, 1e6]) {
            let name = format!("negative binomial({r}, {p})");
            inverses(&name, &NegativeBinomial::new(r, p).unwrap(), 0, false);
            if single {
                let d = NegativeBinomial::new(r as f32, p as f32).unwrap();
                inverses(&name, &d, 0, false);
            }
        }
    }
    let wide = if cfg!(miri) {
        (300, 100, 120)
    } else {
        (4_000_000_000, 1_000_000, 3_000_000)
    };
    for (nn, kk, n) in [
        (2u64, 1u64, 1u64),
        (10, 3, 4),
        (10, 7, 8),
        (50, 5, 10),
        (1000, 300, 500),
        (1000, 999, 2),
        (100_000, 400, 30_000),
        wide,
    ] {
        let name = format!("hypergeometric({nn}, {kk}, {n})");
        let low = (n + kk).saturating_sub(nn) as i64;
        let h = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        inverses(&name, &h, low, true);
        let top = Some(n.min(kk) as i64);
        assert_eq!((h.quantile(1.0), h.isf(0.0)), (top, top));
        inverses(
            &name,
            &Hypergeometric::<f32>::new(nn, kk, n).unwrap(),
            low,
            true,
        );
    }
    for (a, b) in [
        (1, 6),
        (-3, 4),
        (0, 1),
        (-1_000_000_007, 1_000_000_007),
        (i64::MIN, i64::MAX),
        (i64::MIN, i64::MIN + 2),
        (i64::MAX - 12, i64::MAX),
    ] {
        let name = format!("uniform({a}, {b})");
        let u = DiscreteUniform::<f64>::new(a, b).unwrap();
        inverses(&name, &u, a, true);
        assert_eq!((u.quantile(1.0), u.isf(0.0)), (Some(b), Some(b)));
        inverses(&name, &DiscreteUniform::<f32>::new(a, b).unwrap(), a, true);
    }
}

/// The error of `x` against `y` in ulps of `y`.
fn ulps_of(x: f64, y: f64) -> f64 {
    if x == y {
        return 0.0;
    }
    (x - y).abs() / (y.abs() * f64::EPSILON / 2.0)
}

#[test]
fn probabilities_sum_to_the_distribution_function() {
    // The running sum of the probabilities is the distribution function, and the rest of it
    // the upper tail: within a few ulps of the larger terms' rounding.
    fn sums<D: Discrete<f64>>(name: &str, d: &D, low: i64, count: i64, whole: bool) {
        let ps: Vec<f64> = (low..low + count).map(|k| d.pmf(k)).collect();
        let mut below = 0.0;
        for (i, k) in (low..low + count).enumerate() {
            below += ps[i];
            let above: f64 = ps[i + 1..].iter().rev().sum();
            let c = d.cdf(k);
            assert!(
                ulps_of(below, c) < 40.0,
                "{name}: cdf({k}) = {c}, sum {below}"
            );
            if whole && i + 1 < ps.len() && above > 1e-12 {
                let s = d.sf(k);
                assert!(
                    ulps_of(above, s) < 1e5,
                    "{name}: sf({k}) = {s}, sum {above}"
                );
            }
            assert!(
                (c + d.sf(k) - 1.0).abs() < 4.0 * f64::EPSILON,
                "{name}: {k}"
            );
        }
    }
    for p in [0.01, 0.3, 0.5, 0.875] {
        for n in [1u64, 5, 30, 200] {
            let b = Binomial::new(n, p).unwrap();
            sums(&format!("binomial({n}, {p})"), &b, 0, n as i64 + 1, true);
        }
        for r in [0.25, 1.0, 3.0, 17.5] {
            let nb = NegativeBinomial::new(r, p).unwrap();
            sums(&format!("negative binomial({r}, {p})"), &nb, 0, 60, false);
        }
        sums("geometric", &Geometric::new(p).unwrap(), 0, 60, false);
    }
    for (nn, kk, n) in [
        (10u64, 3u64, 4u64),
        (50, 5, 10),
        (300, 120, 200),
        (300, 290, 280),
    ] {
        let h = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        let low = (n + kk).saturating_sub(nn) as i64;
        let count = n.min(kk) as i64 - low + 1;
        sums(
            &format!("hypergeometric({nn}, {kk}, {n})"),
            &h,
            low,
            count,
            true,
        );
    }
}

#[test]
fn families_agree() {
    for p in [1e-12, 0.01, 0.25, 0.5, 0.9] {
        let trial = Bernoulli::new(p).unwrap();
        let one = Binomial::new(1, p).unwrap();
        let wait = Geometric::new(p).unwrap();
        let first = NegativeBinomial::new(1.0, p).unwrap();
        for k in [0, 1] {
            assert!(ulps_of(one.pmf(k), trial.pmf(k)) <= 1.0, "{p} {k}");
            assert_eq!(one.cdf(k), trial.cdf(k));
        }
        assert!(ulps_of(one.entropy(), trial.entropy()) <= 2.0);
        assert!(ulps_of(one.skewness(), trial.skewness()) <= 1.0);
        assert!(ulps_of(one.kurtosis(), trial.kurtosis()) <= 1.0);
        for k in [0, 1, 2, 7, 40, 1000] {
            assert!(ulps_of(first.pmf(k), wait.pmf(k)) <= 2.0, "{p} {k}");
            assert!(ulps_of(first.cdf(k), wait.cdf(k)) <= 3.0, "{p} {k}");
            assert!(ulps_of(first.sf(k), wait.sf(k)) <= 3.0, "{p} {k}");
        }
        assert!(ulps_of(first.mean(), wait.mean()) <= 1.0);
        assert!(ulps_of(first.variance(), wait.variance()) <= 1.0);
        assert!(ulps_of(first.skewness(), wait.skewness()) <= 1.0);
        assert!(ulps_of(first.kurtosis(), wait.kurtosis()) <= 1.0);
        if p >= 0.01 {
            assert!(ulps_of(first.entropy(), wait.entropy()) <= 2.0, "{p}");
        }
    }
    // Successes and failures exchanged, where 1 − p is exact.
    for (n, p) in [(10u64, 0.25), (1000, 0.125), (1_000_000_000_000, 0.75)] {
        let (b, c) = (
            Binomial::new(n, p).unwrap(),
            Binomial::new(n, 1.0 - p).unwrap(),
        );
        let m = (n as f64 * p) as i64;
        for k in [0, 1, m - 3, m, m + 5, n as i64 - 1, n as i64] {
            let k = k.clamp(0, n as i64);
            assert_eq!(b.pmf(k), c.pmf(n as i64 - k), "{n} {p} {k}");
            assert_eq!(b.ln_pmf(k), c.ln_pmf(n as i64 - k), "{n} {p} {k}");
        }
    }
    // The draws and the successes exchanged, and the successes counted as failures.
    for (nn, kk, n) in [
        (50u64, 5u64, 10u64),
        (1000, 300, 500),
        (1 << 40, 1 << 20, 1 << 30),
    ] {
        let h = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        let swapped = Hypergeometric::<f64>::new(nn, n, kk).unwrap();
        let others = Hypergeometric::<f64>::new(nn, nn - kk, n).unwrap();
        let m = (n as u128 * kk as u128 / nn as u128) as i64;
        for k in [m - 2, m, m + 3] {
            let k = k.max(0);
            assert!(
                ulps_of(swapped.pmf(k), h.pmf(k)) <= 1.0,
                "{nn} {kk} {n} {k}"
            );
            assert!(ulps_of(others.pmf(n as i64 - k), h.pmf(k)) <= 1.0);
            if nn <= 1000 {
                assert!(ulps_of(swapped.cdf(k), h.cdf(k)) <= 2.0);
                assert!(ulps_of(others.sf(n as i64 - k - 1), h.cdf(k)) <= 2.0);
            }
        }
        assert!(ulps_of(swapped.entropy(), h.entropy()) <= 2.0);
    }
}

#[test]
fn entropy_beyond_its_reach() {
    // A small p beside an r too small for the series: more than 2²⁴ terms, not computed.
    assert!(
        NegativeBinomial::new(0.5f64, 1e-9)
            .unwrap()
            .entropy()
            .is_nan()
    );
    assert!(
        NegativeBinomial::new(3.0f32, 1e-8)
            .unwrap()
            .entropy()
            .is_nan()
    );
    // But the wait for one success has its closed form.
    let h = Geometric::new(1e-9f64).unwrap().entropy();
    assert!((h - 21.723_265_836_446_412).abs() < 1e-12);
}

#[test]
fn generic_over_the_distribution() {
    fn mass<T: Real, D: Discrete<T>>(d: &D, from: i64, to: i64) -> f64 {
        (from..=to).map(|k| d.pmf(k).to_f64()).sum()
    }
    assert!((mass(&Binomial::new(12, 0.3f32).unwrap(), 0, 12) - 1.0).abs() < 1e-6);
    assert!((mass(&Hypergeometric::<f64>::new(30, 12, 9).unwrap(), 0, 9) - 1.0).abs() < 1e-15);
    assert!((mass(&DiscreteUniform::<f32>::new(-4, 5).unwrap(), -4, 5) - 1.0).abs() < 1e-6);
    // The float type of an integer distribution comes from the use of a result.
    let die = DiscreteUniform::new(1, 6).unwrap();
    let third: f32 = die.cdf(2);
    assert_eq!(third, 1.0 / 3.0);
    let h = Hypergeometric::new(50, 5, 10).unwrap();
    let mean: f64 = h.mean();
    assert_eq!((mean, h.std_dev() > 0.0), (1.0, true));
}
