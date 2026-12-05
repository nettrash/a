//! The confidence intervals against their reference data (`data/gen_f1.py`, mpmath at 256
//! bits), against the distributions they invert, and their rules for input that has no
//! interval.

use super::common::{Case, F32, F64, Prec, check_in_units};
use a::math::stats::{
    Binomial, Continuous, Discrete, Interval, Normal, Poisson, ProportionMethod, Real,
    mean_difference_interval, mean_difference_interval_from, mean_interval, mean_interval_from,
    mean_interval_z, mean_interval_z_from, poisson_interval, proportion_interval,
    variance_interval, variance_interval_from,
};

/// The two ends as `f64`s.
fn ends<T: Real>(i: Option<Interval<T>>) -> [f64; 2] {
    let i = i.expect("an interval");
    [i.lower.to_f64(), i.upper.to_f64()]
}

/// The unit of an end that is a difference: the larger end of its interval over the end
/// itself, so that the error is in ulps of the larger end. Reference `i` is an end of the
/// interval of the references `i − i % 2` and the next.
fn of_larger(c: &Case, i: usize) -> f64 {
    let (lo, hi) = (c.refs[i - i % 2].0, c.refs[i - i % 2 + 1].0);
    let own = c.refs[i].0.abs();
    if own == 0.0 {
        1.0
    } else {
        lo.abs().max(hi.abs()) / own
    }
}

fn t<T: Real>(x: f64) -> T {
    T::from_f64(x)
}

fn mean_from<T: Real>(a: &[f64]) -> Vec<f64> {
    let n = a[0] as usize;
    let student = ends(mean_interval_from::<T>(n, t(a[1]), t(a[2]), t(a[3])));
    let normal = ends(mean_interval_z_from::<T>(n, t(a[1]), t(a[2]), t(a[3])));
    [student, normal].concat()
}

fn variance_from<T: Real>(a: &[f64]) -> Vec<f64> {
    ends(variance_interval_from::<T>(a[0] as usize, t(a[1]), t(a[2]))).to_vec()
}

fn welch_from<T: Real>(a: &[f64]) -> Vec<f64> {
    let x = (a[0] as usize, t::<T>(a[1]), t::<T>(a[2]));
    let y = (a[3] as usize, t::<T>(a[4]), t::<T>(a[5]));
    ends(mean_difference_interval_from(x, y, t(a[6]))).to_vec()
}

fn proportions<T: Real>(a: &[f64]) -> Vec<f64> {
    let (k, n) = (a[0] as u64, a[1] as u64);
    [
        ProportionMethod::Wilson,
        ProportionMethod::WilsonCorrected,
        ProportionMethod::AgrestiCoull,
        ProportionMethod::Wald,
    ]
    .iter()
    .flat_map(|m| ends(proportion_interval::<T>(k, n, t(a[2]), *m)))
    .collect()
}

fn exact<T: Real>(a: &[f64]) -> Vec<f64> {
    let (k, n) = (a[0] as u64, a[1] as u64);
    let binomial = ends(proportion_interval::<T>(
        k,
        n,
        t(a[2]),
        ProportionMethod::ClopperPearson,
    ));
    let poisson = ends(poisson_interval::<T>(k, t(a[2])));
    [binomial, poisson].concat()
}

fn from_data<T: Real>(a: &[f64]) -> Vec<f64> {
    let m = a[2] as usize;
    let x: Vec<T> = a[3..3 + m].iter().map(|v| t(*v)).collect();
    let y: Vec<T> = a[3 + m..].iter().map(|v| t(*v)).collect();
    let level = t::<T>(a[0]);
    [
        ends(mean_interval(&x, level)),
        ends(mean_interval_z(&x, t(a[1]), level)),
        ends(variance_interval(&x, level)),
        ends(mean_difference_interval(&x, &y, level)),
    ]
    .concat()
}

/// The checks of one float type: `(file, bounds, function, whether the ends are differences)`.
fn reference<T: Real>(p: Prec, files: [&str; 6]) {
    let larger = |c: &Case, i: usize| of_larger(c, i);
    let plain = |_: &Case, _: usize| 1.0;
    check_in_units("mean", files[0], p, &[2.5; 4], mean_from::<T>, larger);
    check_in_units(
        "variance",
        files[1],
        p,
        &[2.0; 2],
        variance_from::<T>,
        plain,
    );
    check_in_units("welch", files[2], p, &[2.5; 2], welch_from::<T>, larger);
    // Wilson's ends have no subtraction; Agresti and Coull's and Wald's do. An end that is
    // `z²/(n + z²)` carries the error of the normal point twice.
    check_in_units(
        "proportion",
        files[3],
        p,
        &[4.0; 8],
        proportions::<T>,
        |c, i| {
            if i < 4 { 1.0 } else { of_larger(c, i) }
        },
    );
    check_in_units("exact", files[4], p, &[2.5; 4], exact::<T>, plain);
    // The variance of data is itself within an ulp or two, and so are the ends from it.
    check_in_units(
        "data",
        files[5],
        p,
        &[2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 6.0, 6.0],
        from_data::<T>,
        |c, i| {
            if i == 4 || i == 5 {
                1.0
            } else {
                of_larger(c, i)
            }
        },
    );
}

#[test]
fn reference_f64() {
    reference::<f64>(
        F64,
        [
            include_str!("data/interval_mean_f64.txt"),
            include_str!("data/interval_variance_f64.txt"),
            include_str!("data/interval_welch_f64.txt"),
            include_str!("data/interval_proportion_f64.txt"),
            include_str!("data/interval_exact_f64.txt"),
            include_str!("data/interval_data_f64.txt"),
        ],
    );
}

#[test]
fn reference_f32() {
    reference::<f32>(
        F32,
        [
            include_str!("data/interval_mean_f32.txt"),
            include_str!("data/interval_variance_f32.txt"),
            include_str!("data/interval_welch_f32.txt"),
            include_str!("data/interval_proportion_f32.txt"),
            include_str!("data/interval_exact_f32.txt"),
            include_str!("data/interval_data_f32.txt"),
        ],
    );
}

/// The exact intervals invert their distributions: at the lower end the probability of at
/// least `k` is the tail, and at the upper end the probability of at most `k`.
#[test]
fn exact_intervals_invert_the_distributions() {
    let counts: &[(u64, u64)] = if cfg!(miri) {
        &[(1, 5), (7, 20)]
    } else {
        &[
            (1, 5),
            (7, 20),
            (1, 1),
            (3, 3),
            (50, 1000),
            (999, 1000),
            (12345, 54321),
        ]
    };
    for &(k, n) in counts {
        for level in [0.5_f64, 0.9, 0.95, 0.999] {
            let tail = (1.0 - level) / 2.0;
            // A tail next to an end of `[0, 1]` moves by many of its ulps for one of the end's.
            let near = |got: f64| (got - tail).abs() <= 1e-9 * tail;
            let i = proportion_interval(k, n, level, ProportionMethod::ClopperPearson).unwrap();
            let lower = Binomial::new(n, i.lower).unwrap();
            assert!(near(lower.sf(k as i64 - 1)), "{k} of {n} at {level}");
            if k < n {
                let upper = Binomial::new(n, i.upper).unwrap();
                assert!(near(upper.cdf(k as i64)), "{k} of {n} at {level}");
            } else {
                assert_eq!(i.upper, 1.0);
            }
            let i = poisson_interval(k, level).unwrap();
            assert!(near(Poisson::new(i.lower).unwrap().sf(k as i64 - 1)));
            assert!(near(Poisson::new(i.upper).unwrap().cdf(k as i64)));
        }
    }
}

/// Wilson's ends are the roots of the score equation `(p̂ − p)² = z²·p(1 − p)/n`, the
/// methods nest as they should, and a proportion and its complement mirror each other.
#[test]
fn proportion_intervals_agree_with_each_other() {
    let methods = [
        ProportionMethod::Wilson,
        ProportionMethod::WilsonCorrected,
        ProportionMethod::ClopperPearson,
        ProportionMethod::AgrestiCoull,
        ProportionMethod::Wald,
    ];
    let trials: &[u64] = if cfg!(miri) {
        &[7]
    } else {
        &[1, 2, 7, 40, 1000]
    };
    for &n in trials {
        for k in (0..=n).step_by((n as usize / 8).max(1)) {
            let level = 0.95_f64;
            let z = Normal::<f64>::standard().isf(0.025);
            let of = |m| proportion_interval(k, n, level, m).unwrap();
            let wilson = of(ProportionMethod::Wilson);
            let corrected = of(ProportionMethod::WilsonCorrected);
            let exact = of(ProportionMethod::ClopperPearson);
            // The correction widens Wilson's interval, and the exact one holds Wilson's
            // lower end where there is a success and its upper end where there is a failure.
            assert!(corrected.lower <= wilson.lower && wilson.upper <= corrected.upper);
            if k > 0 && k < n {
                assert!(exact.lower < wilson.lower && wilson.upper < exact.upper);
            }
            let (kf, nf) = (k as f64, n as f64);
            for p in [wilson.lower, wilson.upper] {
                if p > 0.0 && p < 1.0 {
                    // z² from the equation is the same at both ends.
                    let z2 = (kf / nf - p) * (kf / nf - p) * nf / (p * (1.0 - p));
                    assert!((z2 - z * z).abs() < 1e-9 * z2, "{k} of {n}: {z2}");
                }
            }
            for m in methods {
                let i = of(m);
                assert!(
                    0.0 <= i.lower && i.lower <= i.upper && i.upper <= 1.0,
                    "{m:?}"
                );
                let mirror = proportion_interval(n - k, n, level, m).unwrap();
                assert!(
                    (i.lower - (1.0 - mirror.upper)).abs() <= 1e-15,
                    "{m:?} {k} of {n}"
                );
                assert!(
                    (i.upper - (1.0 - mirror.lower)).abs() <= 1e-15,
                    "{m:?} {k} of {n}"
                );
                if m != ProportionMethod::Wald && m != ProportionMethod::AgrestiCoull {
                    assert_eq!(i.lower == 0.0, k == 0, "{m:?} {k} of {n}");
                    assert_eq!(i.upper == 1.0, k == n, "{m:?} {k} of {n}");
                }
            }
        }
    }
}

/// A wider level gives a wider interval about the same centre, and the slices give what
/// their summaries give.
#[test]
fn levels_and_summaries() {
    let x = [4.1_f64, 5.2, 6.3, 5.5, 4.9, 5.8, 6.1, 4.7];
    let y = [3.9_f64, 4.4, 5.1, 4.0, 4.6, 3.7];
    let mut last = 0.0;
    for level in [0.1, 0.5, 0.9, 0.99, 0.999999] {
        let i = mean_interval(&x, level).unwrap();
        assert!(i.width() > last);
        last = i.width();
        assert!((i.midpoint() - 5.325).abs() < 1e-14);
        assert!(i.contains(5.325));
        let z = mean_interval_z(&x, 0.75, level).unwrap();
        assert!(z.lower < 5.325 && 5.325 < z.upper);
        let d = mean_difference_interval(&x, &y, level).unwrap();
        assert!(d.lower < d.upper);
        let v = variance_interval(&x, level).unwrap();
        assert!(0.0 < v.lower && v.lower < v.upper);
    }
    let (m, s) = (
        a::math::stats::mean(&x).unwrap(),
        a::math::stats::std_dev(&x).unwrap(),
    );
    assert_eq!(
        mean_interval(&x, 0.95),
        mean_interval_from(x.len(), m, s, 0.95)
    );
    assert_eq!(
        mean_interval_z(&x, 0.75, 0.95),
        mean_interval_z_from(x.len(), m, 0.75, 0.95)
    );
    let v = a::math::stats::variance(&x).unwrap();
    assert_eq!(
        variance_interval(&x, 0.95),
        variance_interval_from(x.len(), v, 0.95)
    );
    // Data that are all equal: no width, and no variance to bound.
    let flat = [2.5_f64; 5];
    assert_eq!(
        mean_interval(&flat, 0.95),
        Some(Interval {
            lower: 2.5,
            upper: 2.5
        })
    );
    assert_eq!(
        variance_interval(&flat, 0.95),
        Some(Interval {
            lower: 0.0,
            upper: 0.0
        })
    );
    assert_eq!(
        mean_difference_interval(&flat, &[1.0, 1.0], 0.95),
        Some(Interval {
            lower: 1.5,
            upper: 1.5
        })
    );
}

/// What has no interval is `None`.
#[test]
fn no_interval() {
    let x = [1.0_f64, 2.0, 4.0];
    for level in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert!(mean_interval(&x, level).is_none());
        assert!(mean_interval_from(3, 1.0, 1.0, level).is_none());
        assert!(mean_interval_z(&x, 1.0, level).is_none());
        assert!(mean_interval_z_from(3, 1.0, 1.0, level).is_none());
        assert!(mean_difference_interval(&x, &x, level).is_none());
        assert!(mean_difference_interval_from((3, 1.0, 1.0), (3, 1.0, 1.0), level).is_none());
        assert!(variance_interval(&x, level).is_none());
        assert!(variance_interval_from(3, 1.0, level).is_none());
        assert!(proportion_interval(1, 3, level, ProportionMethod::Wilson).is_none());
        assert!(proportion_interval(1, 3, level, ProportionMethod::ClopperPearson).is_none());
        assert!(poisson_interval(3, level).is_none());
    }
    // Too few data.
    assert!(mean_interval::<f64>(&[], 0.95).is_none());
    assert!(mean_interval(&[1.0_f64], 0.95).is_none());
    assert!(mean_interval_from(1, 1.0_f64, 1.0, 0.95).is_none());
    assert!(mean_interval_z::<f64>(&[], 1.0, 0.95).is_none());
    assert!(mean_interval_z(&[1.0_f64], 1.0, 0.95).is_some());
    assert!(mean_interval_z_from(0, 1.0_f64, 1.0, 0.95).is_none());
    assert!(mean_difference_interval(&x, &[1.0], 0.95).is_none());
    assert!(mean_difference_interval(&[1.0], &x, 0.95).is_none());
    assert!(mean_difference_interval_from((1, 1.0_f64, 1.0), (3, 1.0, 1.0), 0.95).is_none());
    assert!(variance_interval(&[1.0_f64], 0.95).is_none());
    assert!(variance_interval_from(1, 1.0_f64, 0.95).is_none());
    // Data and summaries that are not finite, and negative spreads.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let data = [1.0, bad, 3.0];
        assert!(mean_interval(&data, 0.95).is_none());
        assert!(mean_interval_z(&data, 1.0, 0.95).is_none());
        assert!(variance_interval(&data, 0.95).is_none());
        assert!(mean_difference_interval(&data, &x, 0.95).is_none());
        assert!(mean_difference_interval(&x, &data, 0.95).is_none());
        assert!(mean_interval_from(5, bad, 1.0, 0.95).is_none());
        assert!(mean_interval_from(5, 1.0, bad, 0.95).is_none());
        assert!(mean_interval_z_from(5, bad, 1.0, 0.95).is_none());
        assert!(mean_interval_z_from(5, 1.0, bad, 0.95).is_none());
        assert!(mean_interval_z(&x, bad, 0.95).is_none());
        assert!(variance_interval_from(5, bad, 0.95).is_none());
        assert!(mean_difference_interval_from((5, bad, 1.0), (5, 1.0, 1.0), 0.95).is_none());
        assert!(mean_difference_interval_from((5, 1.0, 1.0), (5, 1.0, bad), 0.95).is_none());
    }
    assert!(mean_interval_from(5, 1.0_f64, -1.0, 0.95).is_none());
    assert!(mean_interval_z_from(5, 1.0_f64, -1.0, 0.95).is_none());
    assert!(variance_interval_from(5, -1.0_f64, 0.95).is_none());
    assert!(mean_difference_interval_from((5, 1.0_f64, -1.0), (5, 1.0, 1.0), 0.95).is_none());
    // Counts that are no sample.
    for m in [
        ProportionMethod::Wilson,
        ProportionMethod::ClopperPearson,
        ProportionMethod::Wald,
    ] {
        assert!(proportion_interval(0, 0, 0.95_f64, m).is_none());
        assert!(proportion_interval(4, 3, 0.95_f64, m).is_none());
    }
    // In `f32` as well.
    assert!(mean_interval(&[1.0_f32, 2.0], 1.0).is_none());
    assert!(proportion_interval(1, 3, 0.95_f32, ProportionMethod::Wilson).is_some());
}
