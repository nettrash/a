//! The plumbing of the distributions: parameters, special values, supports, the quantile
//! searches and the traits.

use a::math::random::{Rng, Xoshiro256};
use a::math::stats::{
    Continuous, Discrete, Exponential, Moments, Normal, Poisson, Sample, Uniform,
};

const INF: f64 = f64::INFINITY;

#[test]
fn parameters_are_checked_once() {
    assert!(Normal::new(0.0f64, 1.0).is_some());
    for (mu, sigma) in [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, INF),
        (0.0, f64::NAN),
        (INF, 1.0),
        (f64::NAN, 1.0),
    ] {
        assert!(Normal::new(mu, sigma).is_none(), "{mu} {sigma}");
        assert!(Normal::new(mu as f32, sigma as f32).is_none());
    }
    assert!(Uniform::new(-1.0f64, 1.0).is_some());
    for (a, b) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (0.0, INF),
        (-INF, 0.0),
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
    ] {
        assert!(Uniform::new(a, b).is_none(), "{a} {b}");
    }
    // A width beyond the type.
    assert!(Uniform::new(-f64::MAX, f64::MAX).is_none());
    assert!(Uniform::new(-f32::MAX, f32::MAX).is_none());
    assert!(Uniform::new(-f64::MAX / 2.0, f64::MAX / 2.0).is_some());
    for bad in [0.0, -1.0, INF, f64::NAN] {
        assert!(Exponential::new(bad).is_none());
        assert!(Poisson::new(bad).is_none());
        assert!(Exponential::new(bad as f32).is_none());
        assert!(Poisson::new(bad as f32).is_none());
    }
    let n = Normal::new(2.0f32, 3.0).unwrap();
    assert_eq!((n.mu(), n.sigma()), (2.0, 3.0));
    assert_eq!(Normal::<f64>::standard(), Normal::new(0.0, 1.0).unwrap());
    assert_eq!(Uniform::<f32>::standard(), Uniform::new(0.0, 1.0).unwrap());
    let u = Uniform::new(1.0f64, 2.0).unwrap();
    assert_eq!((u.a(), u.b()), (1.0, 2.0));
    assert_eq!(Exponential::new(2.5f64).unwrap().rate(), 2.5);
    assert_eq!(Poisson::new(2.5f32).unwrap().lambda(), 2.5);
}

/// The six functions of a continuous distribution at the special arguments.
fn special_values<D: Continuous<f64>>(d: &D, low: f64, high: f64) {
    for f in [
        d.pdf(f64::NAN),
        d.ln_pdf(f64::NAN),
        d.cdf(f64::NAN),
        d.sf(f64::NAN),
    ] {
        assert!(f.is_nan());
    }
    for p in [f64::NAN, -0.1, 1.1, -INF, INF] {
        assert!(d.quantile(p).is_nan(), "quantile({p})");
        assert!(d.isf(p).is_nan(), "isf({p})");
    }
    assert_eq!((d.pdf(-INF), d.pdf(INF)), (0.0, 0.0));
    assert_eq!((d.ln_pdf(-INF), d.ln_pdf(INF)), (-INF, -INF));
    assert_eq!((d.cdf(-INF), d.cdf(INF)), (0.0, 1.0));
    assert_eq!((d.sf(-INF), d.sf(INF)), (1.0, 0.0));
    assert_eq!((d.quantile(0.0), d.quantile(1.0)), (low, high));
    assert_eq!((d.isf(0.0), d.isf(1.0)), (high, low));
}

#[test]
fn continuous_special_values() {
    special_values(&Normal::new(1.0f64, 2.0).unwrap(), -INF, INF);
    special_values(&Normal::<f64>::standard(), -INF, INF);
    special_values(&Uniform::new(-2.0f64, 5.0).unwrap(), -2.0, 5.0);
    special_values(&Exponential::new(0.5f64).unwrap(), 0.0, INF);
}

#[test]
fn supports_have_closed_ends() {
    let u = Uniform::new(-2.0f64, 5.0).unwrap();
    assert_eq!((u.pdf(-2.0), u.pdf(5.0)), (1.0 / 7.0, 1.0 / 7.0));
    assert_eq!((u.pdf(-2.0000001), u.pdf(5.0000001)), (0.0, 0.0));
    assert_eq!((u.ln_pdf(-3.0), u.ln_pdf(6.0)), (-INF, -INF));
    assert_eq!(
        (u.cdf(-2.0), u.cdf(5.0), u.sf(-2.0), u.sf(5.0)),
        (0.0, 1.0, 1.0, 0.0)
    );
    let e = Exponential::new(2.0f64).unwrap();
    assert_eq!((e.pdf(0.0), e.pdf(-1e-300), e.pdf(-0.0)), (2.0, 0.0, 2.0));
    assert_eq!(
        (e.cdf(0.0), e.sf(0.0), e.cdf(-1.0), e.sf(-1.0)),
        (0.0, 1.0, 0.0, 1.0)
    );
    assert_eq!(e.ln_pdf(-1.0), -INF);
    // Far out: zero, not NaN.
    assert_eq!((e.pdf(1e300), e.sf(1e300), e.cdf(1e300)), (0.0, 0.0, 1.0));
    assert_eq!(e.ln_pdf(1e300), -2e300);
    assert_eq!(Exponential::new(1e300f64).unwrap().sf(1e300), 0.0);
    assert_eq!(Exponential::new(1e300f64).unwrap().ln_pdf(1e300), -INF);
}

#[test]
fn the_normal_at_the_ends_of_the_range() {
    let z = Normal::<f64>::standard();
    assert_eq!((z.cdf(0.0), z.sf(0.0)), (0.5, 0.5));
    assert_eq!((z.quantile(0.5), z.isf(0.5)), (0.0, 0.0));
    assert_eq!((z.cdf(-40.0), z.sf(40.0), z.pdf(40.0)), (0.0, 0.0, 0.0));
    assert_eq!((z.cdf(40.0), z.sf(-40.0)), (1.0, 1.0));
    assert_eq!((z.cdf(1e308), z.cdf(-1e308), z.pdf(1e308)), (1.0, 0.0, 0.0));
    assert_eq!(z.ln_pdf(1e200), -INF);
    assert!(z.ln_pdf(1e100).is_finite());
    // Subnormal results are rounded, not flushed.
    assert!(z.cdf(-38.4) > 0.0 && z.cdf(-38.4) < f64::MIN_POSITIVE);
    assert!(z.sf(38.4) == z.cdf(-38.4));
    // Parameters at the ends of the range: no overflow on the way.
    let wide = Normal::new(1e300f64, 1e305).unwrap();
    assert!((wide.cdf(1e300) - 0.5).abs() < 1e-15);
    assert!((wide.cdf(-1.7e308) - Normal::<f64>::standard().cdf(-1701.0)).abs() < 1e-300);
    let far = Normal::new(-1.7e308f64, 1e305).unwrap();
    assert!((far.cdf(1.7e308) - 1.0).abs() < 1e-15);
    assert!((far.cdf(-1.7e308) - 0.5).abs() < 1e-15);
    let narrow = Normal::new(1.0f64, 1e-300).unwrap();
    assert_eq!(
        (narrow.cdf(1.0), narrow.cdf(0.999), narrow.cdf(1.001)),
        (0.5, 0.0, 1.0)
    );
    assert!(narrow.pdf(1.0) > 3.9e299);
    assert!((narrow.quantile(0.975) - 1.0).abs() < 1e-15);
    // Symmetry, exactly: the upper tail is the lower one of the mirrored argument.
    let n = Normal::new(0.25f64, 3.0).unwrap();
    for x in [-7.0, -0.1, 0.25, 1.0, 9.5] {
        assert_eq!(n.sf(x), n.cdf(0.5 - x));
        assert_eq!(n.pdf(x), n.pdf(0.5 - x));
    }
    for p in [1e-300, 1e-10, 0.2, 0.5, 0.9] {
        assert_eq!(z.isf(p), -z.quantile(p));
    }
}

#[test]
fn inverses_invert() {
    let dists: [(&str, Box<dyn Continuous<f64>>); 4] = [
        ("normal", Box::new(Normal::new(-1.5f64, 0.3).unwrap())),
        ("standard", Box::new(Normal::<f64>::standard())),
        ("uniform", Box::new(Uniform::new(-1.0f64, 4.0).unwrap())),
        ("exponential", Box::new(Exponential::new(3.0f64).unwrap())),
    ];
    let mut rng = Xoshiro256::new(57);
    for (name, d) in &dists {
        let mut last = (-INF, INF);
        let mut ps: Vec<f64> = (0..400).map(|_| rng.open_f64()).collect();
        ps.sort_by(f64::total_cmp);
        for p in ps {
            let x = d.quantile(p);
            let back = d.cdf(x);
            assert!(
                (back - p).abs() <= 4e-16 * p.max(1e-300) + 2e-16,
                "{name}: cdf(quantile({p})) = {back}"
            );
            let y = d.isf(p);
            let back = d.sf(y);
            assert!(
                (back - p).abs() <= 4e-16 * p.max(1e-300) + 2e-16,
                "{name}: sf(isf({p})) = {back}"
            );
            // Monotone.
            assert!(x >= last.0 && y <= last.1, "{name} at {p}");
            last = (x, y);
        }
        // The tails, relative to the probability.
        for e in [-300, -200, -100, -30, -10] {
            let p: f64 = format!("1e{e}").parse().unwrap();
            let (lo, hi) = (d.quantile(p), d.isf(p));
            if *name != "uniform" {
                assert!(
                    (d.cdf(lo) / p - 1.0).abs() < 1e-12,
                    "{name}: lower tail at {p}: {}",
                    d.cdf(lo)
                );
            }
            assert!(
                (d.sf(hi) / p - 1.0).abs() < 1e-12 || *name == "uniform",
                "{name}: upper tail at {p}: {}",
                d.sf(hi)
            );
        }
    }
}

#[test]
fn the_two_tails_sum_to_one() {
    let mut rng = Xoshiro256::new(58);
    let n = Normal::new(0.7f64, 1.3).unwrap();
    let e = Exponential::new(0.4f64).unwrap();
    let u = Uniform::new(-3.0f64, 2.0).unwrap();
    let p = Poisson::new(6.5f64).unwrap();
    for _ in 0..2000 {
        let x = -8.0 + 16.0 * rng.f64();
        for (c, s) in [
            (n.cdf(x), n.sf(x)),
            (e.cdf(x), e.sf(x)),
            (u.cdf(x), u.sf(x)),
        ] {
            assert!((c + s - 1.0).abs() <= 2.3e-16, "{x}: {c} + {s}");
            assert!((0.0..=1.0).contains(&c) && (0.0..=1.0).contains(&s));
        }
        let k = rng.between(-2, 40);
        let (c, s) = (p.cdf(k), p.sf(k));
        assert!((c + s - 1.0).abs() <= 4.5e-16, "{k}: {c} + {s}");
    }
}

#[test]
fn poisson_special_values() {
    let p = Poisson::new(2.5f64).unwrap();
    assert_eq!(
        (p.pmf(-1), p.ln_pmf(-1), p.cdf(-1), p.sf(-1)),
        (0.0, -INF, 0.0, 1.0)
    );
    assert_eq!(
        (p.pmf(i64::MIN), p.cdf(i64::MIN), p.sf(i64::MIN)),
        (0.0, 0.0, 1.0)
    );
    assert_eq!(
        (p.pmf(i64::MAX), p.cdf(i64::MAX), p.sf(i64::MAX)),
        (0.0, 1.0, 0.0)
    );
    // The logarithm holds where the probability is zero: about −k ln k.
    assert!(p.ln_pmf(i64::MAX) < -3.8e20 && p.ln_pmf(i64::MAX).is_finite());
    assert!((p.ln_pmf(1000) + 4998.337446614008).abs() < 1e-11);
    assert_eq!(p.pmf(0), 0.0820849986238988);
    assert_eq!(p.ln_pmf(0), -2.5);
    assert_eq!(p.cdf(0), p.pmf(0));
    for bad in [f64::NAN, -0.1, 1.1] {
        assert_eq!(p.quantile(bad), None);
        assert_eq!(p.isf(bad), None);
    }
    assert_eq!((p.quantile(0.0), p.quantile(1.0)), (Some(0), None));
    assert_eq!((p.isf(1.0), p.isf(0.0)), (Some(0), None));
    // The probabilities sum to one, and to the distribution function on the way.
    let mut total = 0.0;
    for k in 0..60 {
        total += p.pmf(k);
        assert!((total - p.cdf(k)).abs() < 4e-16, "{k}");
    }
    assert!((total - 1.0).abs() < 4e-16);
    // A tiny mean: almost all of the mass at 0.
    let tiny = Poisson::new(1e-300f64).unwrap();
    assert_eq!((tiny.pmf(0), tiny.pmf(1), tiny.pmf(2)), (1.0, 1e-300, 0.0));
    assert_eq!(
        (tiny.quantile(0.5), tiny.quantile(1.0 - 1e-16)),
        (Some(0), Some(0))
    );
    assert_eq!(tiny.isf(1e-301), Some(1));
}

/// The definition of the quantile and of the inverse survival function, with the
/// distribution's own `cdf` and `sf`.
fn check_quantiles<T: a::math::stats::Real>(lambda: T, rng: &mut Xoshiro256) {
    let d = Poisson::new(lambda).unwrap();
    for i in 0..60 {
        let u = match i % 4 {
            0 => rng.open_f64(),
            1 => (rng.open_f64() * -40.0).exp(),
            2 => 1.0 - (rng.open_f64() * -30.0).exp(),
            _ => 0.5 + (rng.f64() - 0.5) * 1e-3,
        };
        let p = T::from_f64(u);
        if !(p.to_f64() > 0.0 && p.to_f64() < 1.0) {
            continue;
        }
        let k = d.quantile(p).unwrap();
        assert!(
            k >= 0 && d.cdf(k).to_f64() >= p.to_f64(),
            "quantile({u}) = {k}"
        );
        assert!(
            k == 0 || d.cdf(k - 1).to_f64() < p.to_f64(),
            "quantile({u}) = {k} is not the least"
        );
        let k = d.isf(p).unwrap();
        assert!(k >= 0 && d.sf(k).to_f64() <= p.to_f64(), "isf({u}) = {k}");
        assert!(
            k == 0 || d.sf(k - 1).to_f64() > p.to_f64(),
            "isf({u}) = {k} is not the least"
        );
    }
}

#[test]
fn poisson_quantiles_are_the_least() {
    let mut rng = Xoshiro256::new(59);
    for lambda in [
        1e-9, 0.01, 0.5, 1.0, 3.7, 20.0, 150.5, 1e4, 3.3e6, 1e9, 4e12,
    ] {
        check_quantiles(lambda, &mut rng);
        check_quantiles(lambda as f32, &mut rng);
    }
    // At a jump exactly: the probability of 0 is its own quantile's level.
    let p = Poisson::new(1.0f64).unwrap();
    let at = p.cdf(0);
    assert_eq!(p.quantile(at), Some(0));
    assert_eq!(p.quantile(at + 1e-16), Some(1));
    assert_eq!(p.isf(p.sf(3)), Some(3));
}

#[test]
fn moments_of_the_distributions() {
    let n = Normal::new(-2.0f64, 0.5).unwrap();
    assert_eq!(
        (
            n.mean(),
            n.variance(),
            n.std_dev(),
            n.skewness(),
            n.kurtosis()
        ),
        (-2.0, 0.25, 0.5, 0.0, 0.0)
    );
    let u = Uniform::new(0.0f64, 12.0).unwrap();
    assert_eq!(
        (u.mean(), u.variance(), u.skewness(), u.kurtosis()),
        (6.0, 12.0, 0.0, -1.2)
    );
    assert!((u.std_dev() - 12f64.sqrt()).abs() < 1e-15);
    assert_eq!(
        Uniform::new(-f64::MAX / 2.0, f64::MAX / 2.0)
            .unwrap()
            .mean(),
        0.0
    );
    let e = Exponential::new(4.0f64).unwrap();
    assert_eq!(
        (
            e.mean(),
            e.variance(),
            e.std_dev(),
            e.skewness(),
            e.kurtosis()
        ),
        (0.25, 0.0625, 0.25, 2.0, 6.0)
    );
    let p = Poisson::new(16.0f64).unwrap();
    assert_eq!(
        (
            p.mean(),
            p.variance(),
            p.std_dev(),
            p.skewness(),
            p.kurtosis()
        ),
        (16.0, 16.0, 4.0, 0.25, 0.0625)
    );
    // The entropy of a Poisson distribution: the sum and the series agree where they meet.
    let below = Poisson::new(49_999.0f64).unwrap().entropy();
    let above = Poisson::new(50_001.0f64).unwrap().entropy();
    assert!(above > below && above - below < 2.1e-5, "{below} {above}");
    assert!((below + 1e-5 - (above - 1e-5)).abs() < 1e-9);
    // The entropy of a density may be negative.
    assert!(Normal::new(0.0f64, 0.01).unwrap().entropy() < 0.0);
    assert_eq!(Uniform::<f64>::standard().entropy(), 0.0);
    assert_eq!(Exponential::new(1.0f64).unwrap().entropy(), 1.0);
}

#[test]
fn the_uniform_sampler() {
    let u = Uniform::new(-3.0f64, 5.0).unwrap();
    let mut rng = Xoshiro256::new(60);
    let n = 200_000;
    let mut cells = [0u64; 32];
    let mut sum = 0.0;
    for _ in 0..n {
        let x = u.sample(&mut rng);
        assert!((-3.0..=5.0).contains(&x));
        cells[(((x + 3.0) / 8.0 * 32.0) as usize).min(31)] += 1;
        sum += x;
    }
    // The deviation of the mean is 8/√(12n) = 5.2e-3.
    assert!((sum / n as f64 - 1.0).abs() < 0.026);
    let expected = n as f64 / 32.0;
    let chi: f64 = cells
        .iter()
        .map(|c| (*c as f64 - expected).powi(2) / expected)
        .sum();
    // 31 degrees of freedom: 70 is past the 99.99th percentile.
    assert!(chi < 70.0, "{chi}");
    // `fill` is `sample`, in order, through a trait object of a generator too.
    let mut a = Xoshiro256::new(61);
    let mut b = Xoshiro256::new(61);
    let mut out = [0.0f64; 9];
    u.fill(&mut a, &mut out);
    let dynamic: &mut dyn Rng = &mut b;
    for v in out {
        assert_eq!(v, u.sample(dynamic));
    }
    // An `f32` draw stays within its ends after the rounding.
    let narrow = Uniform::new(1.0f32, 1.0000001).unwrap();
    let mut rng = Xoshiro256::new(62);
    for _ in 0..1000 {
        let x = narrow.sample(&mut rng);
        assert!(x == 1.0 || x == 1.0000001);
    }
}

#[test]
fn generic_code_takes_any_distribution() {
    fn central<T: a::math::stats::Real, D: Continuous<T>>(d: &D, level: T) -> (T, T) {
        let tail = (T::ONE - level) * T::HALF;
        (d.quantile(tail), d.isf(tail))
    }
    let (lo, hi) = central(&Normal::<f64>::standard(), 0.95);
    assert!((lo + 1.959963984540054).abs() < 1e-14 && (hi - 1.959963984540054).abs() < 1e-14);
    let (lo, hi) = central(&Normal::<f32>::standard(), 0.95f32);
    assert!((lo + 1.959964).abs() < 1e-5 && (hi - 1.959964).abs() < 1e-5);
    let (lo, hi) = central(&Uniform::new(0.0f64, 10.0).unwrap(), 0.5);
    assert_eq!((lo, hi), (2.5, 7.5));
}

/// The draws of `Uniform` are the same on every platform: ends whose difference is not a float
/// (so that the low part of it counts), ends near the least float, and the widest interval.
#[test]
fn uniform_draws_are_the_same_everywhere() {
    let cases = [
        (0.1, 0.7),
        (-1.0e-3, 1.0e17),
        (1.0, 1.000_000_000_000_001),
        (-3.3e-310, 7.7e-305),
        (2.5e-200, 2.5e-130),
        (-8.0e307, 8.9e307),
    ];
    let mut got = Vec::new();
    for (i, (a, b)) in cases.into_iter().enumerate() {
        let d = Uniform::new(a, b).unwrap();
        let mut rng = Xoshiro256::new(70 + i as u64);
        let mut digest = 0u64;
        for j in 0..256u64 {
            let x: f64 = d.sample(&mut rng);
            assert!(a <= x && x <= b);
            digest = digest.rotate_left(7) ^ x.to_bits().wrapping_mul(2 * j + 1);
        }
        got.push(digest);
    }
    assert_eq!(got, UNIFORM_ANSWERS, "{got:#x?}");
}

// Frozen from the first run; the other platforms and Miri must give the same.
const UNIFORM_ANSWERS: [u64; 6] = [
    0x64f356ad6bd3dabb,
    0xd847e2cd83a1d605,
    0x4e926e59d143b7f4,
    0xff04dcf812870a62,
    0x7dfdc211f3a4328e,
    0x5a273b34b86f60ea,
];
