//! The descriptive statistics against their reference data (`data/gen_e.py`): exact values
//! from rational arithmetic and mpmath for the statistics with an error bound, NumPy's and
//! SciPy's own floats for those that are theirs to the bit; and their rules for empty, short,
//! mismatched, NaN and infinite input.

use super::common::{Case, F32, F64, Prec, check, check_in_units, load, ulps};
use a::math::matrix::Matrix;
use a::math::stats::{
    BinRule, Ecdf, Histogram, QuantileMethod, Running, Ties, Weights, correlation,
    correlation_matrix, covariance, covariance_matrix, geometric_mean, harmonic_mean, iqr,
    kendall_tau, kurtosis, mad, max, mean, median, min, mode, percentile, population_covariance,
    population_std_dev, population_variance, quantile, quantile_by, quantiles, range, ranks,
    sample_kurtosis, sample_skewness, skewness, spearman_rho, std_dev, sum, trimmed_mean, variance,
    weighted_mean, weighted_sample_variance, weighted_variance, winsorised_mean,
};

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;

const METHODS: [QuantileMethod; 9] = [
    QuantileMethod::InvertedCdf,
    QuantileMethod::AveragedInvertedCdf,
    QuantileMethod::ClosestObservation,
    QuantileMethod::InterpolatedInvertedCdf,
    QuantileMethod::Hazen,
    QuantileMethod::Weibull,
    QuantileMethod::Linear,
    QuantileMethod::MedianUnbiased,
    QuantileMethod::NormalUnbiased,
];

const RULES: [BinRule; 5] = [
    BinRule::Sqrt,
    BinRule::Sturges,
    BinRule::Rice,
    BinRule::Scott,
    BinRule::FreedmanDiaconis,
];

const TIES: [Ties; 5] = [
    Ties::Average,
    Ties::Min,
    Ties::Max,
    Ties::Dense,
    Ties::Ordinal,
];

/// Scales a randomised test down when it runs under Miri.
fn size(normal: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { normal }
}

/// Small deterministic xorshift generator.
fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// A float in `[0, 1)`.
fn unit(state: &mut u64) -> f64 {
    (xorshift(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// A statistic that is `None` is NaN in the data.
fn or_nan(v: Option<f64>) -> f64 {
    v.unwrap_or(NAN)
}

fn or_nan32(v: Option<f32>) -> f64 {
    v.map_or(NAN, f64::from)
}

fn single(a: &[f64]) -> Vec<f32> {
    a.iter().map(|x| *x as f32).collect()
}

/// The lines of a data file whose first argument is `kind`.
fn of_kind(text: &str, kind: f64) -> String {
    let word = format!("{:016x} ", kind.to_bits());
    text.lines()
        .filter(|l| l.starts_with(&word))
        .collect::<Vec<_>>()
        .join("\n")
}

fn moments64(a: &[f64]) -> Vec<f64> {
    let x = &a[1..];
    vec![
        sum(x),
        or_nan(mean(x)),
        or_nan(variance(x)),
        or_nan(population_variance(x)),
        or_nan(std_dev(x)),
        or_nan(population_std_dev(x)),
        or_nan(skewness(x)),
        or_nan(sample_skewness(x)),
        or_nan(kurtosis(x)),
        or_nan(sample_kurtosis(x)),
        or_nan(geometric_mean(x)),
        or_nan(harmonic_mean(x)),
    ]
}

fn moments32(a: &[f64]) -> Vec<f64> {
    let x = &single(&a[1..]);
    vec![
        sum(x) as f64,
        or_nan32(mean(x)),
        or_nan32(variance(x)),
        or_nan32(population_variance(x)),
        or_nan32(std_dev(x)),
        or_nan32(population_std_dev(x)),
        or_nan32(skewness(x)),
        or_nan32(sample_skewness(x)),
        or_nan32(kurtosis(x)),
        or_nan32(sample_kurtosis(x)),
        or_nan32(geometric_mean(x)),
        or_nan32(harmonic_mean(x)),
    ]
}

/// The bound of the double-double sum, in ulps of the reference: `ε·|s| + γ²·Σ|xᵢ|` with
/// `γ = nε/(1 − nε)`, twice over for the mean's division.
fn sum_bound(c: &Case, p: Prec) -> f64 {
    let x = &c.args[1..];
    let n = x.len() as f64;
    let eps = f64::EPSILON / 2.0;
    let gamma = n * eps / (1.0 - n * eps);
    let abs: f64 = x.iter().map(|v| v.abs()).sum();
    let ulp = c.refs[0].0.abs()
        * if p.bits == 24 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
    1.0 + 4.0 * gamma * gamma * abs / ulp
}

/// The condition of the skewness and of the kurtosis of a case: how many times the mean of
/// `|x − mean|³` (or of the fourth powers, with the 3 that is subtracted) exceeds the result,
/// both in units of the standard deviation.
fn moment_condition(c: &Case, i: usize) -> f64 {
    let x = &c.args[1..];
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let scale = x.iter().map(|v| (v - m).abs()).fold(0.0, f64::max);
    let power = |k: usize| {
        x.iter()
            .map(|v| (0..k).map(|_| (v - m).abs() / scale).product::<f64>())
            .sum::<f64>()
            / n
    };
    let m2 = power(2);
    match i {
        6 | 7 => (power(3) / (m2 * m2.sqrt()) / c.refs[i].0.abs()).max(1.0),
        8 | 9 => ((power(4) / (m2 * m2) + 6.0) / c.refs[i].0.abs()).max(1.0),
        _ => 1.0,
    }
}

/// The unit of the error of statistic `i` of the moments: 1 ulp, and for the skewness and the
/// kurtosis `2⁻⁹⁸` of their condition besides, the precision of the double-double sums whose
/// terms cancel.
fn moment_unit(c: &Case, i: usize, p: Prec) -> f64 {
    let ulp = if p.bits == 24 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    1.0 + moment_condition(c, i) * (f64::EPSILON * f64::EPSILON * 64.0) / ulp
}

#[test]
fn moments_against_exact_values() {
    let text = include_str!("data/describe_moments_f64.txt");
    // Plain data: every statistic is rounded once from a double-double.
    check_in_units(
        "moments f64",
        &of_kind(text, 0.0),
        F64,
        &[0.51; 12],
        moments64,
        |c, i| moment_unit(c, i, F64),
    );
    // A mean far below its terms: the sum and the mean to the bound of the double-double sum.
    check_in_units(
        "moments f64, cancelling sums",
        &of_kind(text, 1.0),
        F64,
        &[0.51; 12],
        moments64,
        |c, i| {
            if i < 2 {
                sum_bound(c, F64)
            } else {
                moment_unit(c, i, F64)
            }
        },
    );
    // The ends of the range, subnormal data among them.
    check_in_units(
        "moments f64, ends of the range",
        &of_kind(text, 2.0),
        F64,
        &[0.51; 12],
        moments64,
        |c, i| moment_unit(c, i, F64),
    );
}

#[test]
fn moments_against_exact_values_f32() {
    let text = include_str!("data/describe_moments_f32.txt");
    // Computed in f64 and rounded once more.
    for (name, kind) in [
        ("moments f32", 0.0),
        ("moments f32, cancelling sums", 1.0),
        ("moments f32, ends of the range", 2.0),
    ] {
        check_in_units(
            name,
            &of_kind(text, kind),
            F32,
            &[0.51; 12],
            moments32,
            |c, i| {
                if i < 2 && kind == 1.0 {
                    sum_bound(c, F32)
                } else {
                    moment_unit(c, i, F32)
                }
            },
        );
    }
}

/// The statistics of a stream fed the data one at a time.
fn running64(a: &[f64]) -> Vec<f64> {
    let r: Running<f64> = a[1..].iter().collect();
    stream(&r)
}

fn stream(r: &Running<f64>) -> Vec<f64> {
    vec![
        r.sum(),
        or_nan(r.mean()),
        or_nan(r.variance()),
        or_nan(r.population_variance()),
        or_nan(r.std_dev()),
        or_nan(r.population_std_dev()),
        or_nan(r.skewness()),
        or_nan(r.sample_skewness()),
        or_nan(r.kurtosis()),
        or_nan(r.sample_kurtosis()),
    ]
}

/// The same, of the data cut in three streams that are merged.
fn merged64(a: &[f64]) -> Vec<f64> {
    let x = &a[1..];
    let (first, rest) = x.split_at(x.len() / 3);
    let (second, third) = rest.split_at(rest.len() / 2);
    let mut r: Running<f64> = first.iter().collect();
    let mut tail: Running<f64> = third.iter().collect();
    // Merged from both sides, and with an empty one.
    let mut middle: Running<f64> = second.iter().collect();
    middle.merge(&Running::new());
    tail.merge(&Running::new());
    r.merge(&middle);
    r.merge(&tail);
    assert_eq!(r.count() as usize, x.len());
    stream(&r)
}

#[test]
fn running_against_exact_values() {
    // The plain data, among them offsets of up to 10¹⁵ times the spread: the mean and the
    // variance are rounded once whatever the offset, and so are the skewness and the
    // kurtosis, up to the precision of the double-double sums whose terms cancel.
    let text = of_kind(include_str!("data/describe_moments_f64.txt"), 0.0);
    let bounds = [0.51; 10];
    check_in_units("running f64", &text, F64, &bounds, running64, |c, i| {
        moment_unit(c, i, F64)
    });
    check_in_units(
        "running f64, merged",
        &text,
        F64,
        &bounds,
        merged64,
        |c, i| moment_unit(c, i, F64),
    );
}

#[test]
fn running_is_what_the_slices_are() {
    let mut state = 0x5712_EA11_5712_EA11;
    for n in [1usize, 2, 3, 4, 5, 17, size(1000, 60)] {
        let x: Vec<f32> = (0..n).map(|_| (unit(&mut state) * 9.0) as f32).collect();
        let mut r = Running::new();
        r.extend(x.iter());
        assert_eq!(r.count() as usize, n);
        assert!(!r.is_empty());
        assert_eq!(r.min(), min(&x));
        assert_eq!(r.max(), max(&x));
        let near = |a: Option<f32>, b: Option<f32>, tol: f32| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => (a - b).abs() <= tol * b.abs().max(1.0),
            _ => false,
        };
        assert!(near(r.mean(), mean(&x), 1e-6));
        assert!(near(Some(r.sum()), Some(sum(&x)), 1e-6));
        assert!(near(r.variance(), variance(&x), 1e-6));
        assert!(near(r.population_variance(), population_variance(&x), 1e-6));
        assert!(near(r.std_dev(), std_dev(&x), 1e-6));
        assert!(near(r.population_std_dev(), population_std_dev(&x), 1e-6));
        if n > 4 {
            assert!(near(r.skewness(), skewness(&x), 1e-4));
            assert!(near(r.sample_skewness(), sample_skewness(&x), 1e-4));
            assert!(near(r.kurtosis(), kurtosis(&x), 1e-4));
            assert!(near(r.sample_kurtosis(), sample_kurtosis(&x), 1e-4));
        } else {
            // None for too few data, as the slices are.
            assert_eq!(r.sample_skewness().is_none(), sample_skewness(&x).is_none());
            assert_eq!(r.sample_kurtosis().is_none(), sample_kurtosis(&x).is_none());
            assert_eq!(r.variance().is_none(), variance(&x).is_none());
        }
    }
}

#[test]
fn running_rules() {
    let r = Running::<f64>::default();
    assert!(r.is_empty());
    assert_eq!(r.count(), 0);
    assert_eq!(r.sum(), 0.0);
    for none in [
        r.mean(),
        r.variance(),
        r.population_variance(),
        r.std_dev(),
        r.population_std_dev(),
        r.skewness(),
        r.sample_skewness(),
        r.kurtosis(),
        r.sample_kurtosis(),
        r.min(),
        r.max(),
    ] {
        assert_eq!(none, None);
    }
    // All equal: no spread, and no shape.
    let flat: Running<f64> = [2.5; 6].into_iter().collect();
    assert_eq!(
        (flat.mean(), flat.variance(), flat.std_dev()),
        (Some(2.5), Some(0.0), Some(0.0))
    );
    assert!(flat.skewness().unwrap().is_nan() && flat.kurtosis().unwrap().is_nan());
    // A NaN: everything is NaN, and it is counted.
    let mut r: Running<f64> = [1.0, NAN, 3.0].into_iter().collect();
    assert_eq!(r.count(), 3);
    for v in [r.mean(), r.variance(), r.skewness(), r.min(), r.max()] {
        assert!(v.unwrap().is_nan());
    }
    assert!(r.sum().is_nan());
    // It stays so, merged into another or with another merged in.
    let good: Running<f64> = [1.0, 2.0].into_iter().collect();
    let mut merged = good;
    merged.merge(&r);
    r.merge(&good);
    for m in [merged, r] {
        assert_eq!(m.count(), 5);
        assert!(m.mean().unwrap().is_nan() && m.variance().unwrap().is_nan());
        assert!(m.min().unwrap().is_nan());
    }
    // An infinity: the mean is the infinity, the moments about it are NaN, the extremes hold.
    let r: Running<f64> = [1.0, INF, 3.0].into_iter().collect();
    assert_eq!(
        (r.mean(), r.min(), r.max()),
        (Some(INF), Some(1.0), Some(INF))
    );
    assert!(r.variance().unwrap().is_nan() && r.kurtosis().unwrap().is_nan());
    let r: Running<f64> = [INF, -INF].into_iter().collect();
    assert!(r.mean().unwrap().is_nan());
    assert_eq!((r.min(), r.max()), (Some(-INF), Some(INF)));
    // Merging into an empty one copies.
    let mut empty = Running::<f64>::new();
    empty.merge(&good);
    assert_eq!((empty.count(), empty.mean()), (2, Some(1.5)));
}

#[test]
fn sums_and_means_rules() {
    assert_eq!(sum::<f64>(&[]), 0.0);
    assert_eq!(sum::<f32>(&[]), 0.0);
    assert_eq!(mean::<f64>(&[]), None);
    assert_eq!(geometric_mean::<f64>(&[]), None);
    assert_eq!(harmonic_mean::<f32>(&[]), None);
    // The small terms survive the large ones.
    assert_eq!(sum(&[1e100, 1.0, -1e100]), 1.0);
    assert_eq!(sum(&[1e16f64, 1.0, -1e16, 1.0]), 2.0);
    assert_eq!(sum(&[1e8f32, 1.0, -1e8, 1.0]), 2.0);
    // Partial sums that overflow on the way to a finite sum, and a mean whose sum overflows.
    let big = f64::MAX;
    assert_eq!(sum(&[big, big, -big]), big);
    assert_eq!(sum(&[big, 1.0, big, -big, -big]), 1.0);
    assert_eq!(sum(&[big, big]), INF);
    assert_eq!(sum(&[-big, -big, 5.0]), -INF);
    assert_eq!(mean(&[big, big]), Some(big));
    assert_eq!(mean(&[big, big, big, -big]), Some(big / 2.0));
    assert_eq!(mean(&[f32::MAX, f32::MAX]), Some(f32::MAX));
    assert_eq!(sum(&[f32::MAX, f32::MAX]), f32::INFINITY);
    // The variance of data whose range overflows.
    assert_eq!(population_variance(&[big, -big]), Some(INF));
    assert_eq!(population_std_dev(&[big, -big]), Some(big));
    assert_eq!(std_dev(&[big / 2.0, -big / 2.0, 0.0]), Some(big / 2.0));
    assert_eq!(skewness(&[big, -big, 0.0]), Some(0.0));
    assert_eq!(kurtosis(&[big, -big, big, -big]), Some(-2.0));
    // Infinities and NaN.
    assert_eq!(sum(&[1.0, INF]), INF);
    assert_eq!(sum(&[big, big, -INF]), -INF);
    assert!(sum(&[INF, -INF]).is_nan());
    assert!(sum(&[1.0, NAN]).is_nan());
    assert_eq!(mean(&[1.0, INF]), Some(INF));
    assert!(mean(&[1.0, NAN, INF]).unwrap().is_nan());
    for f in [
        variance::<f64>,
        population_variance,
        std_dev,
        population_std_dev,
        skewness,
        sample_skewness,
        kurtosis,
        sample_kurtosis,
    ] {
        assert!(f(&[1.0, 2.0, NAN, 4.0, 5.0]).unwrap().is_nan());
        assert!(f(&[1.0, 2.0, INF, 4.0, 5.0]).unwrap().is_nan());
    }
    // Too few data.
    assert_eq!(variance(&[1.0f64]), None);
    assert_eq!(std_dev(&[1.0f64]), None);
    assert_eq!(population_variance(&[1.0f64]), Some(0.0));
    assert_eq!(sample_skewness(&[1.0f64, 2.0]), None);
    assert_eq!(sample_kurtosis(&[1.0f64, 2.0, 4.0]), None);
    assert!(sample_skewness(&[1.0f64, 2.0, 4.0]).is_some());
    assert!(sample_kurtosis(&[1.0f64, 2.0, 4.0, 8.0]).is_some());
    for f in [
        variance::<f32>,
        population_variance,
        std_dev,
        population_std_dev,
        skewness,
        sample_skewness,
        kurtosis,
        sample_kurtosis,
    ] {
        assert_eq!(f(&[]), None);
    }
    // No spread: the variance is 0 exactly, whatever the value, and there is no shape.
    for v in [0.1f64, 1e300, -3.3e-310, 1.0 / 3.0] {
        let x = [v; 7];
        assert_eq!(mean(&x), Some(v));
        assert_eq!(variance(&x), Some(0.0));
        assert_eq!(population_std_dev(&x), Some(0.0));
        assert!(skewness(&x).unwrap().is_nan() && kurtosis(&x).unwrap().is_nan());
        assert!(sample_skewness(&x).unwrap().is_nan());
    }
    // The means of positive numbers.
    assert_eq!(geometric_mean(&[2.0f64, 0.0, 8.0]), Some(0.0));
    assert_eq!(harmonic_mean(&[2.0f64, 0.0, 8.0]), Some(0.0));
    assert!(geometric_mean(&[2.0f64, -1.0]).unwrap().is_nan());
    assert!(harmonic_mean(&[2.0f64, -1.0, 0.0]).unwrap().is_nan());
    assert!(geometric_mean(&[2.0f64, NAN]).unwrap().is_nan());
    assert!(harmonic_mean(&[2.0f64, NAN]).unwrap().is_nan());
    assert_eq!(geometric_mean(&[2.0f64, INF]), Some(INF));
    assert!(geometric_mean(&[0.0f64, INF]).unwrap().is_nan());
    assert_eq!(harmonic_mean(&[2.0f64, INF]), Some(4.0));
    assert_eq!(harmonic_mean(&[INF, INF]), Some(INF));
    assert_eq!(harmonic_mean(&[0.0f64, INF]), Some(0.0));
    // Powers of two are exact, at either end of the range.
    let tiny = f64::from_bits(1);
    assert_eq!(geometric_mean(&[tiny, tiny * 4.0]), Some(tiny * 2.0));
    assert_eq!(harmonic_mean(&[tiny * 8.0; 3]), Some(tiny * 8.0));
    assert_eq!(harmonic_mean(&[big, big]), Some(big));
    assert_eq!(geometric_mean(&[big, big, big]), Some(big));
}

fn quantile_cases(text: &str) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    load(text)
        .into_iter()
        .map(|c| {
            let m = c.args[0] as usize;
            let ps = c.args[1..1 + m].to_vec();
            let x = c.args[1 + m..].to_vec();
            assert_eq!(c.refs.len(), 9 * m);
            (ps, x, c.refs.iter().map(|r| r.0).collect())
        })
        .collect()
}

#[test]
fn quantiles_are_numpys_to_the_bit() {
    let mut checked = 0;
    for (ps, x, refs) in quantile_cases(include_str!("data/describe_quantile_f64.txt")) {
        let f = Ecdf::new(&x).unwrap();
        for (k, method) in METHODS.into_iter().enumerate() {
            let want = &refs[k * ps.len()..(k + 1) * ps.len()];
            for (p, w) in ps.iter().zip(want) {
                let got = quantile_by(&x, *p, method).unwrap();
                assert_eq!(got, *w, "{method:?} of {p} among {}", x.len());
                // The same from the sorted data.
                assert_eq!(f.quantile_by(*p, method), Some(*w));
                checked += 1;
            }
            // And all at once.
            assert_eq!(quantiles(&x, &ps, method).unwrap(), want);
        }
        assert_eq!(f.quantile(ps[2]), quantile_by(&x, ps[2], METHODS[0]));
    }
    assert!(checked >= size(2000, 90), "{checked}");
}

#[test]
fn quantiles_of_f32_are_the_f64_ones_rounded() {
    for (ps, x, refs) in quantile_cases(include_str!("data/describe_quantile_f32.txt")) {
        let (ps, x) = (single(&ps), single(&x));
        let f = Ecdf::new(&x).unwrap();
        for (k, method) in METHODS.into_iter().enumerate() {
            let want = single(&refs[k * ps.len()..(k + 1) * ps.len()]);
            for (p, w) in ps.iter().zip(&want) {
                let got = quantile_by(&x, *p, method).unwrap();
                assert_eq!(got, *w, "{method:?} of {p} among {}", x.len());
                assert_eq!(f.quantile_by(*p, method), Some(*w));
            }
            assert_eq!(quantiles(&x, &ps, method).unwrap(), want);
        }
    }
}

#[test]
fn order_statistics_are_numpys_to_the_bit() {
    check(
        "order f64",
        include_str!("data/describe_order_f64.txt"),
        F64,
        &[0.0; 8],
        |x| {
            vec![
                median(x).unwrap(),
                mad(x).unwrap(),
                iqr(x).unwrap(),
                percentile(x, 10.0).unwrap(),
                percentile(x, 62.5).unwrap(),
                min(x).unwrap(),
                max(x).unwrap(),
                range(x).unwrap(),
            ]
        },
    );
    check(
        "order f32",
        include_str!("data/describe_order_f32.txt"),
        F32,
        &[0.0; 8],
        |x| {
            let x = &single(x);
            [
                median(x),
                mad(x),
                iqr(x),
                percentile(x, 10.0),
                percentile(x, 62.5),
                min(x),
                max(x),
                range(x),
            ]
            .into_iter()
            .map(or_nan32)
            .collect()
        },
    );
}

#[test]
fn quantiles_by_selection_are_those_of_the_sorted_data() {
    let mut state = 0x0A7E_0A7E_0A7E_0A7E;
    for n in [1usize, 2, 3, 10, 101, size(20_000, 300)] {
        // Many ties, and almost none.
        for modulus in [7u64, 1 << 40] {
            let x: Vec<f64> = (0..n)
                .map(|_| (xorshift(&mut state) % modulus) as f64 - 3.0)
                .collect();
            let f = Ecdf::new(&x).unwrap();
            assert!(f.values().windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(f.len(), n);
            let ps: Vec<f64> = (0..size(40, 6)).map(|_| unit(&mut state)).collect();
            for method in METHODS {
                let all = quantiles(&x, &ps, method).unwrap();
                for (p, q) in ps.iter().zip(&all) {
                    assert_eq!(f.quantile_by(*p, method), Some(*q));
                    assert_eq!(quantile_by(&x, *p, method), Some(*q));
                }
                // Monotone in p, and within the data.
                let mut sorted_ps = ps.clone();
                sorted_ps.sort_by(f64::total_cmp);
                let qs = quantiles(&x, &sorted_ps, method).unwrap();
                assert!(qs.windows(2).all(|w| w[0] <= w[1]), "{method:?}");
                assert!(
                    qs.iter()
                        .all(|q| min(&x).unwrap() <= *q && *q <= max(&x).unwrap())
                );
                assert_eq!(quantile_by(&x, 0.0, method), min(&x));
                assert_eq!(quantile_by(&x, 1.0, method), max(&x));
            }
            let s = f.values();
            let middle = if n % 2 == 1 {
                s[n / 2]
            } else {
                (s[n / 2 - 1] + s[n / 2]) / 2.0
            };
            assert_eq!(median(&x), Some(middle));
            assert_eq!(quantile(&x, 0.5), Some(middle));
            assert_eq!(percentile(&x, 50.0), Some(middle));
        }
    }
}

#[test]
fn order_statistics_rules() {
    let none: &[f64] = &[];
    assert_eq!(min(none), None);
    assert_eq!(max(none), None);
    assert_eq!(range(none), None);
    assert_eq!(median(none), None);
    assert_eq!(mad(none), None);
    assert_eq!(iqr(none), None);
    assert_eq!(mode(none), None);
    assert_eq!(quantile(none, 0.5), None);
    assert_eq!(percentile(none, 50.0), None);
    assert_eq!(quantiles(none, &[0.5], QuantileMethod::Linear), None);
    assert_eq!(trimmed_mean(none, 0.1), None);
    assert_eq!(winsorised_mean(none, 0.1), None);
    let x = [3.0f64, 1.0, 2.0];
    // A probability outside [0, 1], or NaN.
    for p in [-0.1, 1.0000001, NAN, INF, -INF] {
        assert_eq!(quantile(&x, p), None);
        assert_eq!(percentile(&x, p * 100.0), None);
        assert_eq!(quantiles(&x, &[0.5, p], QuantileMethod::Hazen), None);
        for method in METHODS {
            assert_eq!(quantile_by(&x, p, method), None);
            assert_eq!(Ecdf::new(&x).unwrap().quantile_by(p, method), None);
        }
    }
    assert_eq!(quantiles(&x, &[], QuantileMethod::Linear), Some(Vec::new()));
    // A NaN among the data is not skipped.
    let x = [3.0f64, NAN, 2.0];
    for v in [
        min(&x),
        max(&x),
        range(&x),
        median(&x),
        mad(&x),
        iqr(&x),
        quantile(&x, 0.3),
        percentile(&x, 30.0),
        trimmed_mean(&x, 0.1),
        winsorised_mean(&x, 0.1),
    ] {
        assert!(v.unwrap().is_nan());
    }
    for method in METHODS {
        assert!(quantile_by(&x, 0.0, method).unwrap().is_nan());
    }
    let q = quantiles(&x, &[0.1, 0.9], QuantileMethod::Linear).unwrap();
    assert!(q.len() == 2 && q.iter().all(|v| v.is_nan()));
    let (m, count) = mode(&x).unwrap();
    assert!(m.is_nan() && count == 0);
    assert!(min(&[f32::NAN, 1.0]).unwrap().is_nan());
    assert!(max(&[NAN]).unwrap().is_nan());
    // Infinite data are data. Where NumPy's interpolation is NaN, this is the limit.
    let x = [1.0, 2.0, INF];
    assert_eq!(
        (min(&x), max(&x), range(&x)),
        (Some(1.0), Some(INF), Some(INF))
    );
    assert_eq!(median(&x), Some(2.0));
    assert_eq!(quantile(&x, 0.5), Some(2.0));
    assert_eq!(quantile(&x, 0.25), Some(1.5));
    assert_eq!(quantile(&x, 0.75), Some(INF));
    assert_eq!(quantile(&x, 1.0), Some(INF));
    assert_eq!(quantile(&[-INF, 1.0, 2.0], 0.25), Some(-INF));
    assert_eq!(quantile(&[-INF, 1.0, 2.0], 0.5), Some(1.0));
    assert_eq!(quantile(&[INF, INF, 1.0], 0.75), Some(INF));
    assert!(quantile(&[-INF, INF], 0.5).unwrap().is_nan());
    assert_eq!(quantile(&[-INF, INF], 0.0), Some(-INF));
    assert_eq!(median(&[1.0, INF, INF, 0.0]), Some(INF));
    assert!(mad(&[INF, INF, 1.0]).unwrap().is_nan());
    assert_eq!(mad(&[1.0, 2.0, INF]), Some(1.0));
    // Data whose difference or sum overflows.
    let big = f64::MAX;
    assert_eq!(median(&[big, big]), Some(big));
    assert_eq!(median(&[-big, big]), Some(0.0));
    assert_eq!(quantile(&[-big, big], 0.5), Some(0.0));
    let q = quantile(&[-big, big], 0.25).unwrap();
    assert!((q + big / 2.0).abs() <= big * f64::EPSILON, "{q}");
    // The mode: the least of the most frequent, zeros of either sign the same value.
    assert_eq!(mode(&[2.0f32]), Some((2.0, 1)));
    assert_eq!(mode(&[5.0, 1.0, 5.0, 1.0, 3.0]), Some((1.0, 2)));
    assert_eq!(mode(&[0.0, -0.0, 1.0, 1.0, 0.0]).unwrap().1, 3);
    assert_eq!(mode(&[INF, INF, 1.0]), Some((INF, 2)));
    // The proportion of a trimmed mean: in [0, 1/2).
    let x = [4.0f64, 1.0, 3.0, 2.0, 100.0];
    for bad in [-0.01, 0.5, 0.7, NAN, INF] {
        assert_eq!(trimmed_mean(&x, bad), None);
        assert_eq!(winsorised_mean(&x, bad), None);
    }
    assert_eq!(trimmed_mean(&x, 0.0), mean(&x));
    assert_eq!(winsorised_mean(&x, 0.19), mean(&x));
    assert_eq!(trimmed_mean(&x, 0.2), Some(3.0));
    assert_eq!(trimmed_mean(&x, 0.49), Some(3.0));
    assert_eq!(winsorised_mean(&x, 0.2), Some(3.0));
    assert_eq!(winsorised_mean(&x, 0.4), Some(3.0));
    assert_eq!(trimmed_mean(&[7.0f32], 0.4), Some(7.0));
    assert_eq!(trimmed_mean(&[1.0, INF, 2.0, 3.0, -INF], 0.2), Some(2.0));
}

#[test]
fn trimmed_means_and_modes_against_exact_values() {
    let f = |a: &[f64]| {
        let (p, x) = (a[0], &a[1..]);
        let (m, count) = mode(x).unwrap();
        vec![
            trimmed_mean(x, p).unwrap(),
            winsorised_mean(x, p).unwrap(),
            m,
            count as f64,
        ]
    };
    check(
        "trimmed f64",
        include_str!("data/describe_trim_f64.txt"),
        F64,
        &[0.51, 0.51, 0.0, 0.0],
        f,
    );
    check(
        "trimmed f32",
        include_str!("data/describe_trim_f32.txt"),
        F32,
        &[0.51, 0.51, 0.0, 0.0],
        |a| {
            let (p, x) = (a[0] as f32, &single(&a[1..]));
            let (m, count) = mode(x).unwrap();
            vec![
                trimmed_mean(x, p).unwrap() as f64,
                winsorised_mean(x, p).unwrap() as f64,
                m as f64,
                count as f64,
            ]
        },
    );
}

/// The two samples of a line `n x… y…`.
fn two(a: &[f64]) -> (&[f64], &[f64]) {
    let n = a[0] as usize;
    (&a[1..1 + n], &a[1 + n..])
}

#[test]
fn covariance_and_correlations_against_exact_values() {
    check(
        "pairs f64",
        include_str!("data/describe_pairs_f64.txt"),
        F64,
        &[0.51, 0.51, 0.75, 0.51, 0.51],
        |a| {
            let (x, y) = two(a);
            vec![
                covariance(x, y).unwrap(),
                population_covariance(x, y).unwrap(),
                correlation(x, y).unwrap(),
                spearman_rho(x, y).unwrap(),
                kendall_tau(x, y).unwrap(),
            ]
        },
    );
    check(
        "pairs f32",
        include_str!("data/describe_pairs_f32.txt"),
        F32,
        &[0.51; 5],
        |a| {
            let (x, y) = two(a);
            let (x, y) = (&single(x), &single(y));
            [
                covariance(x, y),
                population_covariance(x, y),
                correlation(x, y),
                spearman_rho(x, y),
                kendall_tau(x, y),
            ]
            .into_iter()
            .map(or_nan32)
            .collect()
        },
    );
}

#[test]
fn matrices_are_the_pairs_to_the_bit() {
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    for c in load(include_str!("data/describe_pairs_f64.txt")) {
        let (x, y) = two(&c.args);
        // A third column, of both.
        let z: Vec<f64> = x.iter().zip(y).map(|(a, b)| a * 0.5 - b).collect();
        let m = Matrix::from_columns(&[x, y, &z]);
        let cov = covariance_matrix(&m).unwrap();
        let cor = correlation_matrix(&m).unwrap();
        assert_eq!((cov.shape(), cor.shape()), ((3, 3), (3, 3)));
        let columns = [x, y, &z[..]];
        for i in 0..3 {
            for j in 0..3 {
                let want = covariance(columns[i], columns[j]).unwrap();
                assert!(same(cov[(i, j)], want), "cov {i} {j}");
                let want = correlation(columns[i], columns[j]).unwrap();
                assert!(same(cor[(i, j)], want), "cor {i} {j}");
                assert!(same(cov[(i, j)], cov[(j, i)]) && same(cor[(i, j)], cor[(j, i)]));
            }
            assert!(same(cov[(i, i)], variance(columns[i]).unwrap()));
            assert!(cor[(i, i)] == 1.0 || cor[(i, i)].is_nan());
        }
    }
    // The f32 matrices likewise.
    let m = Matrix::from_rows(&[[1.0f32, 5.0], [2.0, 3.0], [4.0, 4.0], [8.0, 0.5]]);
    let cov = covariance_matrix(&m).unwrap();
    let cor = correlation_matrix(&m).unwrap();
    assert_eq!(Some(cov[(0, 1)]), covariance(m.column(0), m.column(1)));
    assert_eq!(Some(cor[(1, 0)]), correlation(m.column(0), m.column(1)));
    assert_eq!(Some(cov[(1, 1)]), variance(m.column(1)));
    // Too few rows, no columns.
    assert!(covariance_matrix(&Matrix::from_rows(&[[1.0f64, 2.0]])).is_none());
    assert!(correlation_matrix(&Matrix::from_rows(&[[1.0f64, 2.0]])).is_none());
    assert!(covariance_matrix(&Matrix::<f64>::zeros(3, 0)).is_none());
    assert!(correlation_matrix(&Matrix::<f64>::zeros(0, 0)).is_none());
    // A column with a NaN spoils its row and column only.
    let m = Matrix::from_rows(&[[1.0, NAN, 3.0], [2.0, 1.0, 5.0], [4.0, 2.0, 9.0]]);
    let (cov, cor) = (
        covariance_matrix(&m).unwrap(),
        correlation_matrix(&m).unwrap(),
    );
    for i in 0..3 {
        assert!(cov[(i, 1)].is_nan() && cov[(1, i)].is_nan());
        assert!(cor[(i, 1)].is_nan() && cor[(1, i)].is_nan());
    }
    assert!(cov[(0, 2)].is_finite() && cor[(0, 2)].is_finite());
}

#[test]
fn pairs_rules() {
    let (x, y) = ([1.0f64, 2.0, 3.0], [2.0f64, 1.0]);
    // Not as many.
    assert_eq!(covariance(&x, &y), None);
    assert_eq!(population_covariance(&x, &y), None);
    assert_eq!(correlation(&x, &y), None);
    assert_eq!(spearman_rho(&x, &y), None);
    assert_eq!(kendall_tau(&x, &y), None);
    assert_eq!(weighted_mean(&x, &y), None);
    assert_eq!(weighted_variance(&x, &y), None);
    assert_eq!(weighted_sample_variance(&x, &y, Weights::Frequency), None);
    // Too few.
    let none: &[f64] = &[];
    assert_eq!(population_covariance(none, none), None);
    assert_eq!(population_covariance(&[1.0f64], &[2.0]), Some(0.0));
    assert_eq!(covariance(&[1.0f64], &[2.0]), None);
    assert_eq!(correlation(&[1.0f64], &[2.0]), None);
    assert_eq!(spearman_rho(&[1.0f64], &[2.0]), None);
    assert_eq!(kendall_tau(&[1.0f64], &[2.0]), None);
    assert_eq!(weighted_mean(none, none), None);
    // NaN is not skipped.
    let (x, y) = ([1.0, NAN, 3.0], [2.0, 1.0, 5.0]);
    for f in [
        covariance::<f64>,
        population_covariance,
        correlation,
        spearman_rho,
        kendall_tau,
    ] {
        assert!(f(&x, &y).unwrap().is_nan());
        assert!(f(&y, &x).unwrap().is_nan());
    }
    // An infinity: no moments, but ranks.
    let (x, y) = ([1.0, INF, 3.0], [2.0, 9.0, 5.0]);
    assert!(covariance(&x, &y).unwrap().is_nan());
    assert!(correlation(&x, &y).unwrap().is_nan());
    assert_eq!(spearman_rho(&x, &y), Some(1.0));
    assert_eq!(kendall_tau(&x, &y), Some(1.0));
    // No spread.
    let (x, y) = ([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]);
    assert_eq!(covariance(&x, &y), Some(0.0));
    for f in [correlation::<f64>, spearman_rho, kendall_tau] {
        assert!(f(&x, &y).unwrap().is_nan());
        assert!(f(&y, &x).unwrap().is_nan());
        assert!(f(&y, &y).unwrap().is_nan());
    }
    // A line, exactly ±1 whatever the offsets and scales.
    let x: Vec<f64> = (0..50).map(|i| 1e9 + i as f64 * 0.37).collect();
    let up: Vec<f64> = x.iter().map(|v| 3.0 * v - 7e8).collect();
    let down: Vec<f64> = x.iter().map(|v| -1e-3 * v).collect();
    for f in [correlation::<f64>, spearman_rho, kendall_tau] {
        assert_eq!(f(&x, &up), Some(1.0));
        assert_eq!(f(&x, &down), Some(-1.0));
        assert_eq!(f(&x, &x), Some(1.0));
    }
    // Data whose products would overflow or underflow.
    let (x, y) = ([1.0f64, 2.0, 4.0], [3.0f64, 1.0, 2.5]);
    // 2⁶⁰⁰ and 2⁻⁶⁰⁰, from their bits.
    let (up, down) = (
        f64::from_bits((1023 + 600) << 52),
        f64::from_bits((1023 - 600) << 52),
    );
    let (big, small) = (x.map(|v| v * up), y.map(|v| v * down));
    assert_eq!(correlation(&big, &small), correlation(&x, &y));
    assert_eq!(correlation(&small, &small), correlation(&y, &y));
    assert_eq!(covariance(&big, &small), covariance(&x, &y));
    assert_eq!(variance(&big), Some(variance(&x).unwrap() * up * up));
    assert_eq!(variance(&small), Some(variance(&y).unwrap() * down * down));
    assert_eq!(skewness(&big), skewness(&x));
    assert_eq!(kurtosis(&small), kurtosis(&y));
    assert_eq!(covariance(&[1e200, -1e200], &[1e200, -1e200]), Some(INF));
    assert_eq!(correlation(&[1e200, -1e200], &[1e200, -1e200]), Some(1.0));
    assert_eq!(
        correlation(&[1e-200, -1e-200], &[-1e-200, 1e-200]),
        Some(-1.0)
    );
}

/// Kendall's τ_b by counting every pair.
fn kendall_by_pairs(x: &[f64], y: &[f64]) -> f64 {
    let (mut concordant, mut discordant, mut tied_x, mut tied_y) = (0i64, 0i64, 0i64, 0i64);
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            let a = x[i].total_cmp(&x[j]) as i64;
            let b = y[i].total_cmp(&y[j]) as i64;
            tied_x += i64::from(a == 0);
            tied_y += i64::from(b == 0);
            match a * b {
                1 => concordant += 1,
                -1 => discordant += 1,
                _ => {}
            }
        }
    }
    let all = (x.len() * (x.len() - 1) / 2) as i64;
    (concordant - discordant) as f64 / (((all - tied_x) as f64) * ((all - tied_y) as f64)).sqrt()
}

#[test]
fn kendall_by_merging_is_kendall_by_pairs() {
    let mut state = 0x7A07_7A07_7A07_7A07;
    for n in [2usize, 3, 4, 7, 50, size(1500, 120)] {
        for (kx, ky) in [(3u64, 3u64), (10, 1000), (1 << 30, 1 << 30), (2, 1 << 30)] {
            for _ in 0..size(4, 1) {
                let x: Vec<f64> = (0..n).map(|_| (xorshift(&mut state) % kx) as f64).collect();
                let y: Vec<f64> = x
                    .iter()
                    .map(|v| v * 0.25 + (xorshift(&mut state) % ky) as f64)
                    .collect();
                let (got, want) = (kendall_tau(&x, &y).unwrap(), kendall_by_pairs(&x, &y));
                if want.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert!((got - want).abs() <= 4.0 * f64::EPSILON, "{got} {want}");
                }
                // Symmetric, and odd in either sample.
                assert_eq!(kendall_tau(&y, &x).map(f64::to_bits), Some(got.to_bits()));
                let minus: Vec<f64> = y.iter().map(|v| -v).collect();
                if !got.is_nan() {
                    assert_eq!(kendall_tau(&x, &minus), Some(-got));
                }
            }
        }
    }
}

#[test]
fn ranks_are_scipys() {
    let mut checked = 0;
    for c in load(include_str!("data/describe_ranks_f64.txt")) {
        let ties = TIES[c.args[0] as usize];
        let x = &c.args[1..];
        let want: Vec<f64> = c.refs.iter().map(|r| r.0).collect();
        assert_eq!(ranks(x, ties), want, "{ties:?}");
        let want32: Vec<f32> = want.iter().map(|v| *v as f32).collect();
        assert_eq!(ranks(&single(x), ties), want32);
        checked += 1;
    }
    assert!(checked >= size(80, 2));
    assert_eq!(Ties::default(), Ties::Average);
    // A NaN leaves no order.
    for ties in TIES {
        assert!(ranks::<f64>(&[], ties).is_empty());
        let r = ranks(&[2.0, NAN, 1.0], ties);
        assert!(r.len() == 3 && r.iter().all(|v| v.is_nan()));
        assert_eq!(
            ranks(&[INF, -INF, 0.0, -0.0], Ties::Min),
            [4.0, 1.0, 2.0, 2.0]
        );
    }
}

#[test]
fn weighted_against_exact_values() {
    let f = |a: &[f64]| {
        let (x, w) = two(a);
        vec![
            or_nan(weighted_mean(x, w)),
            or_nan(weighted_variance(x, w)),
            or_nan(weighted_sample_variance(x, w, Weights::Frequency)),
            or_nan(weighted_sample_variance(x, w, Weights::Reliability)),
        ]
    };
    check(
        "weighted f64",
        include_str!("data/describe_weighted_f64.txt"),
        F64,
        &[0.51, 0.51, 0.51, 0.51],
        f,
    );
    check(
        "weighted f32",
        include_str!("data/describe_weighted_f32.txt"),
        F32,
        &[0.51; 4],
        |a| {
            let (x, w) = two(a);
            let (x, w) = (&single(x), &single(w));
            [
                weighted_mean(x, w),
                weighted_variance(x, w),
                weighted_sample_variance(x, w, Weights::Frequency),
                weighted_sample_variance(x, w, Weights::Reliability),
            ]
            .into_iter()
            .map(or_nan32)
            .collect()
        },
    );
}

#[test]
fn weighted_rules() {
    let x = [1.0f64, 2.0, 4.0];
    // A negative weight, weights that are all zero.
    assert_eq!(weighted_mean(&x, &[1.0, -1.0, 1.0]), None);
    assert_eq!(weighted_variance(&x, &[1.0, 1.0, -0.5]), None);
    assert_eq!(weighted_mean(&x, &[0.0; 3]), None);
    assert_eq!(weighted_variance(&x, &[0.0; 3]), None);
    for kind in [Weights::Frequency, Weights::Reliability] {
        assert_eq!(weighted_sample_variance(&x, &[0.0; 3], kind), None);
        assert_eq!(weighted_sample_variance(&x, &[1.0, -1.0, 1.0], kind), None);
        // One weight that is not zero: no divisor.
        assert_eq!(weighted_sample_variance(&x, &[0.0, 1.0, 0.0], kind), None);
    }
    // Reliability weights of any size; frequencies that add up to more than 1.
    assert_eq!(
        weighted_sample_variance(&x, &[0.0, 1e-300, 1e-300], Weights::Reliability),
        Some(2.0)
    );
    assert_eq!(
        weighted_sample_variance(&x, &[0.0, 0.25, 0.25], Weights::Frequency),
        None
    );
    assert_eq!(
        weighted_sample_variance(&x, &[0.0, 1.0, 1.0], Weights::Frequency),
        Some(2.0)
    );
    // Equal weights are no weights; whole weights are repeats.
    assert_eq!(weighted_mean(&x, &[0.3; 3]), mean(&x));
    assert_eq!(weighted_variance(&x, &[0.3; 3]), population_variance(&x));
    assert_eq!(
        weighted_sample_variance(&x, &[7.0; 3], Weights::Reliability),
        variance(&x)
    );
    let repeated = [1.0, 1.0, 2.0, 4.0, 4.0, 4.0];
    let w = [2.0, 1.0, 3.0];
    assert_eq!(weighted_mean(&x, &w), mean(&repeated));
    assert_eq!(weighted_variance(&x, &w), population_variance(&repeated));
    assert_eq!(
        weighted_sample_variance(&x, &w, Weights::Frequency),
        variance(&repeated)
    );
    // A datum of no weight does not count, not even for the spread.
    assert_eq!(
        weighted_variance(&[5.0, 5.0, 1e300], &[1.0, 2.0, 0.0]),
        Some(0.0)
    );
    assert_eq!(
        weighted_mean(&[5.0, 5.0, 1e300], &[1.0, 2.0, 0.0]),
        Some(5.0)
    );
    // NaN and infinities.
    assert!(weighted_mean(&x, &[1.0, NAN, 1.0]).unwrap().is_nan());
    assert!(weighted_mean(&[1.0, NAN, 1.0], &x).unwrap().is_nan());
    assert!(weighted_mean(&x, &[1.0, INF, 1.0]).unwrap().is_nan());
    assert_eq!(weighted_mean(&[1.0, INF, 1.0], &x), Some(INF));
    assert!(weighted_variance(&[1.0, INF, 1.0], &x).unwrap().is_nan());
    assert!(weighted_variance(&x, &[1.0, NAN, 1.0]).unwrap().is_nan());
    assert!(
        weighted_sample_variance(&x, &[1.0, NAN, 1.0], Weights::Reliability)
            .unwrap()
            .is_nan()
    );
}

#[test]
fn ecdf_counts_the_data() {
    let mut state = 0xECDF_ECDF_ECDF_ECDF;
    for n in [1usize, 2, 5, size(400, 40)] {
        let x: Vec<f64> = (0..n)
            .map(|_| (xorshift(&mut state) % 20) as f64 / 4.0)
            .collect();
        let f = Ecdf::new(&x).unwrap();
        assert!(!f.is_empty());
        for k in -2..24 {
            for t in [k as f64 / 4.0, k as f64 / 4.0 + 0.1] {
                let at_most = x.iter().filter(|v| **v <= t).count();
                assert_eq!(f.cdf(t), at_most as f64 / n as f64);
                assert_eq!(f.sf(t), (n - at_most) as f64 / n as f64);
            }
        }
        // The inverse: the least datum with F(x) ≥ p.
        for k in 0..=size(50, 10) {
            let p = k as f64 / size(50, 10) as f64;
            let q = f.quantile(p).unwrap();
            assert!(f.cdf(q) >= p);
            assert!(f.values().iter().all(|v| *v >= q || f.cdf(*v) < p));
        }
        assert_eq!((f.cdf(-INF), f.cdf(INF)), (0.0, 1.0));
        assert_eq!((f.sf(-INF), f.sf(INF)), (1.0, 0.0));
        assert!(f.cdf(NAN).is_nan() && f.sf(NAN).is_nan());
    }
    assert!(Ecdf::<f32>::new(&[]).is_none());
    assert!(Ecdf::new(&[1.0f32, f32::NAN]).is_none());
    let f = Ecdf::new(&[2.0f32, 1.0, f32::INFINITY, 1.0]).unwrap();
    assert_eq!(f.values(), [1.0, 1.0, 2.0, f32::INFINITY]);
    assert_eq!((f.cdf(1.0), f.cdf(1.5), f.cdf(1e30)), (0.5, 0.5, 0.75));
    assert_eq!(f.quantile(0.5), Some(1.0));
    assert_eq!(f.quantile(1.0), Some(f32::INFINITY));
    assert_eq!(f.clone(), f);
}

/// The histograms of a line of references: `(edges, counts)` of each.
fn reference_histograms(c: &Case) -> Vec<(Vec<f64>, Vec<u64>)> {
    let r: Vec<f64> = c.refs.iter().map(|r| r.0).collect();
    let mut out = Vec::new();
    let mut at = 0;
    while at < r.len() {
        let bins = r[at] as usize;
        let edges = r[at + 1..at + 2 + bins].to_vec();
        let counts = r[at + 2 + bins..at + 2 + 2 * bins]
            .iter()
            .map(|c| *c as u64)
            .collect();
        out.push((edges, counts));
        at += 2 + 2 * bins;
    }
    out
}

#[test]
fn histograms_are_numpys_to_the_bit() {
    let mut seen = [0usize; 4];
    for c in load(include_str!("data/describe_histogram_f64.txt")) {
        let want = reference_histograms(&c);
        let kind = c.args[0] as usize;
        seen[kind] += 1;
        let got: Vec<Histogram<f64>> = match kind {
            0 => vec![Histogram::new(&c.args[2..], c.args[1] as usize).unwrap()],
            1 => RULES
                .into_iter()
                .map(|rule| {
                    let x = &c.args[2..];
                    let h = Histogram::with_rule(x, rule).unwrap();
                    assert_eq!(rule.bins(x), Some(h.bins()));
                    h
                })
                .collect(),
            2 => {
                let m = c.args[1] as usize;
                vec![Histogram::with_edges(&c.args[2 + m..], &c.args[2..2 + m]).unwrap()]
            }
            _ => {
                let (low, high) = (c.args[2], c.args[3]);
                let x = &c.args[4..];
                let h = Histogram::in_range(x, c.args[1] as usize, low, high).unwrap();
                assert_eq!(h.below() as usize, x.iter().filter(|v| **v < low).count());
                assert_eq!(h.above() as usize, x.iter().filter(|v| **v > high).count());
                vec![h]
            }
        };
        assert_eq!(got.len(), want.len());
        for (h, (edges, counts)) in got.iter().zip(&want) {
            assert_eq!(h.edges(), edges, "kind {kind}");
            assert_eq!(h.counts(), counts, "kind {kind}");
            assert_eq!(h.bins(), counts.len());
            assert_eq!(h.total(), counts.iter().sum::<u64>());
        }
    }
    if !cfg!(miri) {
        assert!(seen.iter().all(|n| *n >= 20), "{seen:?}");
    }
}

#[test]
fn histograms_count_every_datum_once() {
    let mut state = 0x4157_0612_4157_0612;
    for n in [1usize, 2, 9, size(3000, 80)] {
        let x: Vec<f32> = (0..n)
            .map(|_| (unit(&mut state) * 50.0 - 10.0) as f32)
            .collect();
        for bins in [1usize, 2, 7, 64] {
            let h = Histogram::new(&x, bins).unwrap();
            let e = h.edges();
            assert_eq!(
                (e.len(), h.bins(), h.counts().len()),
                (bins + 1, bins, bins)
            );
            assert!(e.windows(2).all(|w| w[0] < w[1]));
            if n > 1 {
                assert_eq!((Some(e[0]), Some(e[bins])), (min(&x), max(&x)));
            }
            assert_eq!((h.total() as usize, h.below(), h.above()), (n, 0, 0));
            // Each count is that of its bin: closed on the left, the last on the right too.
            for (i, count) in h.counts().iter().enumerate() {
                let inside = x
                    .iter()
                    .filter(|v| {
                        **v >= e[i] && (**v < e[i + 1] || (i + 1 == bins && **v == e[bins]))
                    })
                    .count();
                assert_eq!(*count as usize, inside, "bin {i} of {bins}");
            }
            for v in &x {
                let b = h.bin(*v).unwrap();
                assert!(e[b] <= *v && *v <= e[b + 1]);
            }
            // The densities times the widths add up to 1.
            let area: f64 = h
                .density()
                .iter()
                .zip(e.windows(2))
                .map(|(d, w)| *d as f64 * (w[1] as f64 - w[0] as f64))
                .sum();
            assert!((area - 1.0).abs() < 1e-5, "{area}");
        }
        for rule in RULES {
            let h = Histogram::with_rule(&x, rule).unwrap();
            assert_eq!(Some(h.bins()), rule.bins(&x));
            assert_eq!(h.total() as usize, n);
            let width = rule.width(&x).unwrap();
            assert!(width >= 0.0);
        }
    }
}

#[test]
fn histogram_rules() {
    let none: &[f64] = &[];
    let x = [1.0f64, 2.0, 2.0, 5.0];
    // No data, no bins, data that are not finite.
    assert!(Histogram::new(none, 3).is_none());
    assert!(Histogram::new(&x, 0).is_none());
    assert!(Histogram::in_range(&x, 0, 0.0, 1.0).is_none());
    for bad in [NAN, INF, -INF] {
        assert!(Histogram::new(&[1.0, bad], 3).is_none());
        for rule in RULES {
            assert!(Histogram::with_rule(&[1.0, bad], rule).is_none());
            assert_eq!(rule.bins(&[1.0, bad]), None);
            assert_eq!(rule.width(&[1.0, bad]), None);
        }
    }
    for rule in RULES {
        assert!(Histogram::with_rule(none, rule).is_none());
        assert_eq!(rule.bins(none), None);
        assert_eq!(rule.width(none), None);
        // No spread: one bin, a half on either side.
        assert_eq!(rule.width(&[4.0f64; 5]), Some(0.0));
        let h = Histogram::with_rule(&[4.0f64; 5], rule).unwrap();
        assert_eq!((h.edges(), h.counts()), (&[3.5, 4.5][..], &[5][..]));
    }
    // A NaN has no bin, with ends or edges given as without.
    assert!(Histogram::in_range(&[1.0, NAN], 3, 0.0, 2.0).is_none());
    assert!(Histogram::with_edges(&[1.0, NAN], &[0.0, 2.0]).is_none());
    // Ends that are not finite or not in order.
    assert!(Histogram::in_range(&x, 3, 2.0, 1.0).is_none());
    assert!(Histogram::in_range(&x, 3, 0.0, INF).is_none());
    assert!(Histogram::in_range(&x, 3, NAN, 1.0).is_none());
    // Equal ends are widened; data at infinity are outside.
    let h = Histogram::in_range(&[2.0, 2.0, 2.4, 9.0, -INF, INF], 2, 2.0, 2.0).unwrap();
    assert_eq!(h.edges(), [1.5, 2.0, 2.5]);
    assert_eq!((h.counts(), h.below(), h.above()), (&[0, 3][..], 1, 2));
    // No data in a given range.
    let h = Histogram::in_range(none, 4, 0.0, 1.0).unwrap();
    assert_eq!((h.total(), h.counts()), (0, &[0; 4][..]));
    assert!(h.density().iter().all(|d| d.is_nan()));
    // More bins than floats between the ends.
    assert!(Histogram::new(&[1.0, 1.0 + f64::EPSILON], 3).is_none());
    assert!(Histogram::new(&[1.0, 1.0 + f64::EPSILON], 1).is_some());
    assert!(Histogram::in_range(&x, 2, -f64::MAX, f64::MAX).is_none());
    // Edges: two at least, ascending, no NaN.
    assert!(Histogram::with_edges(&x, &[1.0]).is_none());
    assert!(Histogram::with_edges(&x, &[]).is_none());
    assert!(Histogram::with_edges(&x, &[1.0, 3.0, 2.0]).is_none());
    assert!(Histogram::with_edges(&x, &[1.0, NAN]).is_none());
    // Equal edges make an empty bin, unless it is the last; infinite edges take everything.
    let h = Histogram::with_edges(&x, &[1.0, 2.0, 2.0, 5.0]).unwrap();
    assert_eq!(h.counts(), [1, 0, 3]);
    let h = Histogram::with_edges(&x, &[0.0, 5.0, 5.0]).unwrap();
    assert_eq!(h.counts(), [3, 1]);
    let h = Histogram::with_edges(&[-INF, 0.0, 7.0, INF], &[-INF, 0.0, INF]).unwrap();
    assert_eq!((h.counts(), h.below(), h.above()), (&[1, 3][..], 0, 0));
    assert_eq!(h.bin(NAN), None);
    assert_eq!(
        (h.bin(-1.0), h.bin(0.0), h.bin(INF)),
        (Some(0), Some(1), Some(1))
    );
    let h = Histogram::with_edges(&x, &[2.0, 3.0]).unwrap();
    assert_eq!((h.counts(), h.below(), h.above()), (&[2][..], 1, 1));
    assert_eq!((h.bin(1.9), h.bin(3.0), h.bin(3.1)), (None, Some(0), None));
    // A width that is nothing beside the range has no histogram.
    let mut far = vec![0.0f64; 50];
    far.extend((0..50).map(|i| i as f64 * 1e-12));
    far.push(1e300);
    assert_eq!(BinRule::FreedmanDiaconis.bins(&far), None);
    assert!(Histogram::with_rule(&far, BinRule::FreedmanDiaconis).is_none());
    assert_eq!(BinRule::Sturges.bins(&far), Some(8));
}

#[test]
fn bin_rules_are_their_formulas() {
    // Sizes at which the formulas are exact: n = 64 has √n = 8, log₂ n = 6 and ∛n = 4.
    let x: Vec<f64> = (0..64).map(f64::from).collect();
    assert_eq!(BinRule::Sqrt.width(&x), Some(63.0 / 8.0));
    assert_eq!(BinRule::Sturges.width(&x), Some(9.0));
    assert_eq!(BinRule::Sqrt.bins(&x), Some(8));
    assert_eq!(BinRule::Sturges.bins(&x), Some(7));
    assert_eq!(BinRule::Rice.bins(&x), Some(8));
    // The interquartile range of 0..=63 is 31.5: 2·31.5/4.
    let fd = BinRule::FreedmanDiaconis.width(&x).unwrap();
    assert!((fd - 15.75).abs() <= 4.0 * f64::EPSILON * 15.75, "{fd}");
    assert_eq!(BinRule::FreedmanDiaconis.bins(&x), Some(4));
    let rice = BinRule::Rice.width(&x).unwrap();
    assert!(
        (rice - 63.0 / 8.0).abs() <= 4.0 * f64::EPSILON * 8.0,
        "{rice}"
    );
    // Scott's: σ·∛(24√π/n).
    let sigma = population_std_dev(&x).unwrap();
    let scott = BinRule::Scott.width(&x).unwrap();
    let cube = (scott / sigma) * (scott / sigma) * (scott / sigma);
    let want = 24.0 * std::f64::consts::PI.sqrt() / 64.0;
    assert!((cube - want).abs() <= 8.0 * f64::EPSILON * want, "{cube}");
    assert_eq!(BinRule::Scott.width(&[1.0f32, 1.0]), Some(0.0));
    // The f32 rules are the f64 ones of the same values.
    let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    for rule in RULES {
        assert_eq!(rule.bins(&x32), rule.bins(&x));
        assert_eq!(rule.width(&x32), rule.width(&x).map(|w| w as f32));
    }
}

#[test]
fn every_result_is_a_function_of_the_set() {
    // The statistics that do not depend on the order of the data are the same floats for any
    // order: sums in double-double leave no room for the order to show.
    let mut state = 0x0D3E_0D3E_0D3E_0D3E;
    let n = size(500, 40);
    let x: Vec<f64> = (0..n).map(|_| 1e6 + unit(&mut state) * 3.0).collect();
    let mut y = x.clone();
    for i in (1..n).rev() {
        y.swap(i, (xorshift(&mut state) % (i as u64 + 1)) as usize);
    }
    assert_eq!(mean(&x), mean(&y));
    assert_eq!(variance(&x), variance(&y));
    assert_eq!(std_dev(&x), std_dev(&y));
    assert_eq!(median(&x), median(&y));
    assert_eq!(mad(&x), mad(&y));
    assert_eq!(iqr(&x), iqr(&y));
    assert_eq!(geometric_mean(&x), geometric_mean(&y));
    assert_eq!(harmonic_mean(&x), harmonic_mean(&y));
    assert_eq!(trimmed_mean(&x, 0.1), trimmed_mean(&y, 0.1));
    assert_eq!(winsorised_mean(&x, 0.1), winsorised_mean(&y, 0.1));
    for method in METHODS {
        assert_eq!(quantile_by(&x, 0.37, method), quantile_by(&y, 0.37, method));
    }
    // Within an ulp of each other where the rounding of the double-double sum can show.
    let close = |a: Option<f64>, b: Option<f64>| ulps(a.unwrap(), (b.unwrap(), 0.0), F64) <= 1.0;
    assert!(close(skewness(&x), skewness(&y)));
    assert!(close(kurtosis(&x), kurtosis(&y)));
}
