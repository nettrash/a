//! The hypothesis tests against their reference data (`data/gen_f2.py`): statistics from
//! rational arithmetic, p-values from the exact null distributions (in integers and rationals)
//! and from mpmath at 400 bits or more; and their rules for empty, short, mismatched, NaN and
//! infinite input.
//!
//! A bound is in ulps of the result, and each check prints the errors it measured: run with
//! `--nocapture` to see how far below its bounds a test is.

use super::common::{Case, F32, F64, Prec, load, ulps};
use a::math::matrix::Matrix;
use a::math::stats::{
    Alternative, ChiSquared, Continuous, Hypergeometric, Normal, StudentT, Uniform, Zeros,
    chi_squared_independence, chi_squared_test, fisher_exact, kolmogorov_cdf, kolmogorov_sf,
    ks_cdf, ks_one_sided_sf, ks_sf, ks_test, ks_test_cdf, ks_test_two_sample, mann_whitney_u,
    paired_t_test, shapiro_wilk, t_test, t_test_two_sample, welch_t_test, wilcoxon,
    wilcoxon_paired,
};

const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;
const ALTERNATIVES: [Alternative; 3] = [
    Alternative::TwoSided,
    Alternative::Less,
    Alternative::Greater,
];

/// The alternative of a data file: 0 two-sided, 1 less, 2 greater.
fn alternative(a: f64) -> Alternative {
    ALTERNATIVES[a as usize]
}

fn single(a: &[f64]) -> Vec<f32> {
    a.iter().map(|x| *x as f32).collect()
}

/// Whether a case of this size is left out: under Miri, which is some thousand times slower.
fn too_large(size: f64, limit: f64) -> bool {
    cfg!(miri) && size > limit
}

/// Where an error was the largest: the first arguments, the value and its reference.
type Worst = (Vec<f64>, f64, (f64, f64));

/// Checks the values `f` gives for a case (`None` to pass it over), in the order of the
/// file's references, each to its bound in ulps divided by `unit(case, i)`; returns the
/// largest error of each.
#[track_caller]
fn run(
    name: &str,
    text: &str,
    p: Prec,
    bounds: &[f64],
    f: impl Fn(&Case) -> Option<Vec<f64>>,
    unit: impl Fn(&Case, usize) -> f64,
) -> Vec<f64> {
    let mut worst = vec![0.0f64; bounds.len()];
    let mut at: Vec<Option<Worst>> = vec![None; bounds.len()];
    let mut seen = 0;
    for c in load(text) {
        let Some(got) = f(&c) else { continue };
        seen += 1;
        assert_eq!(got.len(), bounds.len(), "{name}: the values and the bounds");
        for (i, g) in got.iter().enumerate() {
            let e = ulps(*g, c.refs[i], p) / unit(&c, i).max(1.0);
            if e > worst[i] || e.is_nan() {
                worst[i] = e;
                let head = c.args.iter().take(6).copied().collect();
                at[i] = Some((head, *g, c.refs[i]));
            }
        }
    }
    assert!(seen > 0 || cfg!(miri), "{name}: no cases");
    println!("{name}: {worst:.3?} ulps over {seen} cases");
    for (i, (w, b)) in worst.iter().zip(bounds).enumerate() {
        assert!(
            w <= b,
            "{name}: value {i}: {w:.3} ulps > {b} at {:?}",
            at[i]
        );
    }
    worst
}

fn plain(_: &Case, _: usize) -> f64 {
    1.0
}

// ---------------------------------------------------------------------------------------------
// The distributions of the Kolmogorov–Smirnov statistics.

#[test]
fn kolmogorov_limit_against_mpmath() {
    run(
        "kolmogorov_cdf, kolmogorov_sf",
        include_str!("data/hyp_kolmogorov_f64.txt"),
        F64,
        &[1.0, 1.0],
        |c| Some(vec![kolmogorov_cdf(c.args[0]), kolmogorov_sf(c.args[0])]),
        plain,
    );
    run(
        "kolmogorov_cdf, kolmogorov_sf (f32)",
        include_str!("data/hyp_kolmogorov_f64.txt"),
        F32,
        &[0.51, 0.51],
        |c| {
            // The arguments that are f32 values.
            let x = c.args[0] as f32;
            (x as f64 == c.args[0]).then(|| vec![kolmogorov_cdf(x) as f64, kolmogorov_sf(x) as f64])
        },
        plain,
    );
}

#[test]
fn ks_distribution_exact() {
    // The closed forms, Durbin's matrix in double-double, and twice Smirnov's tail.
    run(
        "ks_cdf, ks_sf (exact, double-double)",
        include_str!("data/hyp_ks_exact_f64.txt"),
        F64,
        &[4.0, 4.0],
        |c| {
            let (n, d) = (c.args[0], c.args[1]);
            if too_large(n, 64.0) {
                return None;
            }
            Some(vec![ks_cdf(n as usize, d), ks_sf(n as usize, d)])
        },
        plain,
    );
}

#[test]
fn ks_distribution_in_f64() {
    // Durbin's matrix in f64 (by a row vector or by squaring), and twice Smirnov's tail from
    // n d² = 4. The products round n times: the bounds are 2⁻⁵³ times these, a relative
    // 4.4e-12 of the distribution function and 5.6e-10 of a tail that is one less it.
    if cfg!(miri) {
        return;
    }
    run(
        "ks_cdf, ks_sf (exact, f64)",
        include_str!("data/hyp_ks_wide_f64.txt"),
        F64,
        &[4.0e4, 5.0e6],
        |c| {
            let (n, d) = (c.args[0] as usize, c.args[1]);
            Some(vec![ks_cdf(n, d), ks_sf(n, d)])
        },
        plain,
    );
}

#[test]
fn ks_distribution_asymptotic() {
    // Pelz and Good's expansion: to its own definition, and how far that is from the exact
    // distribution for the n that have it.
    let mut far = 0.0f64;
    let mut exact = 0;
    let text = include_str!("data/hyp_ks_asymptotic_f64.txt");
    run(
        "ks_cdf, ks_sf (Pelz and Good)",
        text,
        F64,
        &[16.0, 16.0],
        |c| {
            let (n, d) = (c.args[0] as usize, c.args[1]);
            Some(vec![ks_cdf(n, d), ks_sf(n, d)])
        },
        // Relative to the larger of the two, which is where the error of a sum is.
        |c, i| (c.refs[1 - i].0 / c.refs[i].0).abs(),
    );
    for c in load(text) {
        if c.refs[2].0.is_nan() {
            continue;
        }
        exact += 1;
        let (n, d) = (c.args[0] as usize, c.args[1]);
        far = far.max((ks_cdf(n, d) - c.refs[2].0).abs());
        far = far.max((ks_sf(n, d) - c.refs[3].0).abs());
    }
    println!("ks_cdf, ks_sf (Pelz and Good) against the exact values: {far:.3e} over {exact}");
    assert!(far < 2e-9, "{far:e}");
    assert!(exact > 0 || cfg!(miri));
}

#[test]
fn smirnov_exact() {
    run(
        "ks_one_sided_sf",
        include_str!("data/hyp_smirnov_f64.txt"),
        F64,
        &[2.0],
        |c| {
            let (n, d) = (c.args[0], c.args[1]);
            if too_large(n, 100.0) {
                return None;
            }
            Some(vec![ks_one_sided_sf(n as usize, d)])
        },
        // A subnormal tail is a sum of rounded subnormal terms: a few of its own ulps.
        |c, _| {
            if c.refs[0].0 < f64::MIN_POSITIVE {
                4.0
            } else {
                1.0
            }
        },
    );
}

#[test]
fn smirnov_asymptotic() {
    // Beyond 100 000 data: the expansion to its own definition, and against the exact tail.
    let text = include_str!("data/hyp_smirnov_asymptotic_f64.txt");
    run(
        "ks_one_sided_sf (asymptotic)",
        text,
        F64,
        &[8.0],
        // A count beyond `usize` (of a 32-bit target) cannot be asked for.
        |c| {
            (c.args[0] <= usize::MAX as f64)
                .then(|| vec![ks_one_sided_sf(c.args[0] as usize, c.args[1])])
        },
        plain,
    );
    let mut far = 0.0f64;
    for c in load(text) {
        if !c.refs[1].0.is_nan() && c.args[0] <= usize::MAX as f64 {
            let got = ks_one_sided_sf(c.args[0] as usize, c.args[1]);
            far = far.max((got / c.refs[1].0 - 1.0).abs());
        }
    }
    println!("ks_one_sided_sf (asymptotic) against the exact tail: {far:.3e} relative");
    assert!(far < 1e-6, "{far:e}");
}

// ---------------------------------------------------------------------------------------------
// The Kolmogorov–Smirnov tests.

#[test]
fn ks_one_sample() {
    let identity = |c: &Case| {
        let alt = alternative(c.args[0]);
        let u = &c.args[1..];
        if too_large(u.len() as f64, 40.0) {
            return None;
        }
        let r = ks_test_cdf(u, |x| x, alt).unwrap();
        // The same through a distribution, which gives its upper tail too.
        let uniform = Uniform::new(0.0, 1.0).unwrap();
        let t = ks_test(u, &uniform, alt).unwrap();
        assert_eq!(r, t);
        Some(vec![r.statistic, r.p_value])
    };
    run(
        "ks_test (statistic, p-value)",
        include_str!("data/hyp_ks_one_f64.txt"),
        F64,
        &[0.5, 4.0],
        identity,
        plain,
    );
    run(
        "ks_test (statistic, p-value; f32)",
        include_str!("data/hyp_ks_one_f32.txt"),
        F32,
        &[0.5, 0.51],
        |c| {
            let alt = alternative(c.args[0]);
            let u = single(&c.args[1..]);
            if too_large(u.len() as f64, 40.0) {
                return None;
            }
            let uniform = Uniform::new(0.0f32, 1.0).unwrap();
            let r = ks_test(&u, &uniform, alt).unwrap();
            assert_eq!(r, ks_test_cdf(&u, |x| x, alt).unwrap());
            Some(vec![r.statistic as f64, r.p_value as f64])
        },
        plain,
    );
}

/// The two large samples of the data file: `0, 1, …` and `shift + j·n1/n2`.
fn ramp(n1: usize, n2: usize, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let x = (0..n1).map(|i| i as f64).collect();
    let y = (0..n2)
        .map(|j| shift + (j * n1) as f64 / n2 as f64)
        .collect();
    (x, y)
}

#[test]
fn ks_two_samples() {
    run(
        "ks_test_two_sample (statistic, exact p-value)",
        include_str!("data/hyp_ks_two_f64.txt"),
        F64,
        &[0.5, 4.0],
        |c| {
            let n1 = c.args[1] as usize;
            let (x, y) = c.args[2..].split_at(n1);
            if too_large((x.len() * y.len()) as f64, 400.0) {
                return None;
            }
            let r = ks_test_two_sample(x, y, alternative(c.args[0])).unwrap();
            // The same in single precision, the data being distinct there or not.
            let (fx, fy) = (single(x), single(y));
            if fx
                .iter()
                .zip(x)
                .chain(fy.iter().zip(y))
                .all(|(a, b)| *a as f64 == *b)
            {
                let s = ks_test_two_sample(&fx, &fy, alternative(c.args[0])).unwrap();
                assert_eq!(
                    (s.statistic, s.p_value),
                    (r.statistic as f32, r.p_value as f32)
                );
            }
            Some(vec![r.statistic, r.p_value])
        },
        plain,
    );
    if cfg!(miri) {
        return;
    }
    // Paths counted in double-double (up to 10⁶ cells), in f64 (up to 2.5·10⁷), and the
    // asymptotic tails beyond.
    let large = include_str!("data/hyp_ks_two_large_f64.txt");
    let cells = |c: &Case| c.args[1] * c.args[2];
    let test = |c: &Case| {
        let (x, y) = ramp(c.args[1] as usize, c.args[2] as usize, c.args[3]);
        let r = ks_test_two_sample(&x, &y, alternative(c.args[0])).unwrap();
        vec![r.statistic, r.p_value]
    };
    run(
        "ks_test_two_sample (large, double-double)",
        large,
        F64,
        &[0.5, 4.0],
        |c| (cells(c) <= 1.0e6).then(|| test(c)),
        plain,
    );
    run(
        "ks_test_two_sample (large, f64)",
        large,
        F64,
        &[0.5, 16.0],
        |c| (cells(c) > 1.0e6 && cells(c) <= 2.5e7).then(|| test(c)),
        plain,
    );
    run(
        "ks_test_two_sample (asymptotic)",
        large,
        F64,
        &[0.5, 4.0],
        |c| (cells(c) > 2.5e7).then(|| test(c)),
        plain,
    );
}

// ---------------------------------------------------------------------------------------------
// The t tests.

#[test]
fn t_tests() {
    let kinds = |c: &Case| (c.args[0] as usize, alternative(c.args[1]), c.args[2]);
    run(
        "t tests (statistic, p-value, df)",
        include_str!("data/hyp_t_f64.txt"),
        F64,
        &[0.51, 4.0, 0.51],
        |c| {
            let (kind, alt, mu) = kinds(c);
            let (x, y) = c.args[4..].split_at(c.args[3] as usize);
            let r = match kind {
                0 => t_test(x, mu, alt),
                1 => t_test_two_sample(x, y, alt),
                2 => welch_t_test(x, y, alt),
                _ => paired_t_test(x, y, alt),
            }
            .unwrap();
            Some(vec![r.statistic, r.p_value, r.df])
        },
        plain,
    );
    run(
        "t tests (statistic, p-value, df; f32)",
        include_str!("data/hyp_t_f32.txt"),
        F32,
        // Welch's p-value is of the rounded degrees of freedom, an f32 here.
        &[0.51, 0.51, 0.51],
        |c| {
            let (kind, alt, mu) = kinds(c);
            let (x, y) = c.args[4..].split_at(c.args[3] as usize);
            let (x, y) = (single(x), single(y));
            let r = match kind {
                0 => t_test(&x, mu as f32, alt),
                1 => t_test_two_sample(&x, &y, alt),
                2 => return None,
                _ => paired_t_test(&x, &y, alt),
            }
            .unwrap();
            Some(vec![r.statistic as f64, r.p_value as f64, r.df as f64])
        },
        plain,
    );
}

#[test]
fn welch_in_single_precision() {
    // The statistic and the degrees of freedom are those of the f64 computation, rounded; the
    // p-value is of the f64 degrees of freedom, before they are rounded.
    for c in load(include_str!("data/hyp_t_f32.txt")) {
        if c.args[0] != 2.0 {
            continue;
        }
        let alt = alternative(c.args[1]);
        let (x, y) = c.args[4..].split_at(c.args[3] as usize);
        let r = welch_t_test(&single(x), &single(y), alt).unwrap();
        let w = welch_t_test(x, y, alt).unwrap();
        assert_eq!(r.statistic, w.statistic as f32);
        assert_eq!(r.df, w.df as f32);
        assert_eq!(r.p_value, w.p_value as f32);
        assert!(ulps(r.statistic as f64, c.refs[0], F32) <= 0.51);
    }
}

// ---------------------------------------------------------------------------------------------
// The chi-squared tests.

#[test]
fn chi_squared_fit() {
    let split = |c: &Case| {
        let (given, ddof, k) = (c.args[0] != 0.0, c.args[1] as usize, c.args[2] as usize);
        let (obs, exp) = c.args[3..].split_at(k);
        (given, ddof, obs.to_vec(), exp.to_vec())
    };
    run(
        "chi_squared_test (statistic, p-value, df)",
        include_str!("data/hyp_chi2_fit_f64.txt"),
        F64,
        &[0.51, 3.0, 0.0],
        |c| {
            let (given, ddof, obs, exp) = split(c);
            let r = chi_squared_test(&obs, given.then_some(&exp[..]), ddof).unwrap();
            Some(vec![r.statistic, r.p_value, r.df as f64])
        },
        plain,
    );
    run(
        "chi_squared_test (statistic, p-value, df; f32)",
        include_str!("data/hyp_chi2_fit_f32.txt"),
        F32,
        &[0.51, 0.51, 0.0],
        |c| {
            let (given, ddof, obs, exp) = split(c);
            let (obs, exp) = (single(&obs), single(&exp));
            let r = chi_squared_test(&obs, given.then_some(&exp[..]), ddof).unwrap();
            Some(vec![r.statistic as f64, r.p_value as f64, r.df as f64])
        },
        plain,
    );
}

#[test]
fn chi_squared_tables() {
    run(
        "chi_squared_independence (statistic, p-value, df)",
        include_str!("data/hyp_chi2_table_f64.txt"),
        F64,
        &[0.51, 3.0, 0.0],
        |c| {
            let (rows, cols) = (c.args[1] as usize, c.args[2] as usize);
            let table = Matrix::from_row_major(rows, cols, c.args[3..].to_vec());
            let r = chi_squared_independence(&table, c.args[0] != 0.0).unwrap();
            for i in 0..rows {
                for j in 0..cols {
                    let e = *r.expected.get(i, j).unwrap();
                    assert!(ulps(e, c.refs[3 + i * cols + j], F64) <= 0.51, "{e}");
                }
            }
            Some(vec![r.statistic, r.p_value, r.df as f64])
        },
        plain,
    );
    run(
        "chi_squared_independence (statistic, p-value, df; f32)",
        include_str!("data/hyp_chi2_table_f32.txt"),
        F32,
        &[0.51, 0.51, 0.0],
        |c| {
            let (rows, cols) = (c.args[1] as usize, c.args[2] as usize);
            let table = Matrix::from_row_major(rows, cols, single(&c.args[3..]));
            let r = chi_squared_independence(&table, c.args[0] != 0.0).unwrap();
            for i in 0..rows {
                for j in 0..cols {
                    let e = *r.expected.get(i, j).unwrap() as f64;
                    assert!(ulps(e, c.refs[3 + i * cols + j], F32) <= 0.51, "{e}");
                }
            }
            Some(vec![r.statistic as f64, r.p_value as f64, r.df as f64])
        },
        plain,
    );
}

// ---------------------------------------------------------------------------------------------
// The rank tests.

#[test]
fn mann_whitney() {
    run(
        "mann_whitney_u (U, p-value, exact)",
        include_str!("data/hyp_mwu_f64.txt"),
        F64,
        &[0.0, 2.0, 0.0],
        |c| {
            let (alt, continuity, n1) = (alternative(c.args[0]), c.args[1] != 0.0, c.args[2]);
            let (x, y) = c.args[3..].split_at(n1 as usize);
            if too_large((x.len() * y.len()) as f64, 300.0) {
                return None;
            }
            let r = mann_whitney_u(x, y, continuity, alt).unwrap();
            // Single precision: the same ranks where the data stay distinct or tied alike.
            let (fx, fy) = (single(x), single(y));
            if fx
                .iter()
                .zip(x)
                .chain(fy.iter().zip(y))
                .all(|(a, b)| *a as f64 == *b)
            {
                let s = mann_whitney_u(&fx, &fy, continuity, alt).unwrap();
                assert_eq!(s.statistic, r.statistic as f32);
                assert_eq!(s.p_value, r.p_value as f32);
                assert_eq!(s.exact, r.exact);
            }
            Some(vec![r.statistic, r.p_value, f64::from(u8::from(r.exact))])
        },
        plain,
    );
}

#[test]
fn wilcoxon_signed_rank() {
    run(
        "wilcoxon (W+, W-, p-value, exact, count)",
        include_str!("data/hyp_wilcoxon_f64.txt"),
        F64,
        &[0.0, 0.0, 2.0, 0.0, 0.0],
        |c| {
            let alt = alternative(c.args[0]);
            let zeros = if c.args[1] != 0.0 {
                Zeros::Pratt
            } else {
                Zeros::Discard
            };
            let d = &c.args[3..];
            if too_large(d.len() as f64, 40.0) {
                return None;
            }
            let r = wilcoxon(d, zeros, c.args[2] != 0.0, alt).unwrap();
            // The same as pairs with a second sample of zeros, and with the signs exchanged.
            let zero = vec![0.0; d.len()];
            let paired = wilcoxon_paired(d, &zero, zeros, c.args[2] != 0.0, alt).unwrap();
            assert_eq!(r, paired);
            let mirror = match alt {
                Alternative::TwoSided => alt,
                Alternative::Less => Alternative::Greater,
                Alternative::Greater => Alternative::Less,
            };
            let back = wilcoxon_paired(&zero, d, zeros, c.args[2] != 0.0, mirror).unwrap();
            assert_eq!((back.statistic, back.minus), (r.minus, r.statistic));
            assert_eq!(back.p_value, r.p_value);
            Some(vec![
                r.statistic,
                r.minus,
                r.p_value,
                f64::from(u8::from(r.exact)),
                r.count as f64,
            ])
        },
        plain,
    );
}

// ---------------------------------------------------------------------------------------------
// The Shapiro–Wilk test.

/// The generator the large samples are built with: the next state and a float in `[0, 1)`.
fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// `n` data of a bell shape: sums of four of the generator's floats, less 2.
fn bell(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut t = 0.0;
            for _ in 0..4 {
                t += lcg(&mut s);
            }
            t - 2.0
        })
        .collect()
}

/// The p-value's error is measured in ulps of its own and of `W`'s, which it carries
/// `d ln p / d ln W` times over (the third reference).
fn shapiro_unit(c: &Case, i: usize) -> f64 {
    if i == 1 { 1.0 + c.refs[2].0.abs() } else { 1.0 }
}

#[test]
fn shapiro_wilk_against_royston() {
    run(
        "shapiro_wilk (W, p-value)",
        include_str!("data/hyp_shapiro_f64.txt"),
        F64,
        &[4.0, 8.0],
        |c| {
            let r = shapiro_wilk(&c.args).unwrap();
            Some(vec![r.statistic, r.p_value])
        },
        shapiro_unit,
    );
    run(
        "shapiro_wilk (W, p-value; f32)",
        include_str!("data/hyp_shapiro_f32.txt"),
        F32,
        &[0.51, 0.51],
        |c| {
            let r = shapiro_wilk(&single(&c.args)).unwrap();
            Some(vec![r.statistic as f64, r.p_value as f64])
        },
        shapiro_unit,
    );
    if cfg!(miri) {
        return;
    }
    run(
        "shapiro_wilk (W, p-value; up to 5000 data)",
        include_str!("data/hyp_shapiro_large_f64.txt"),
        F64,
        &[8.0, 8.0],
        |c| {
            let x: Vec<f64> = bell(c.args[0] as usize, c.args[1] as u64)
                .into_iter()
                .map(|v| match c.args[2] as u32 {
                    3 => v * v * v,
                    2 => v * v,
                    _ => v,
                })
                .collect();
            let r = shapiro_wilk(&x).unwrap();
            Some(vec![r.statistic, r.p_value])
        },
        shapiro_unit,
    );
}

// ---------------------------------------------------------------------------------------------
// Fisher's exact test.

#[test]
fn fisher_against_exact_sums() {
    run(
        "fisher_exact (odds ratio, p-value)",
        include_str!("data/hyp_fisher_f64.txt"),
        F64,
        &[0.5, 4.0],
        |c| {
            let t = [
                [c.args[1] as u64, c.args[2] as u64],
                [c.args[3] as u64, c.args[4] as u64],
            ];
            if too_large(c.args[1..].iter().sum(), 60.0) {
                return None;
            }
            let alt = alternative(c.args[0]);
            let r = fisher_exact::<f64>(t, alt).unwrap();
            let s = fisher_exact::<f32>(t, alt).unwrap();
            assert!(s.statistic == r.statistic as f32 || r.statistic.is_nan());
            assert_eq!(s.p_value, r.p_value as f32);
            Some(vec![r.statistic, r.p_value])
        },
        plain,
    );
}

// ---------------------------------------------------------------------------------------------
// What the tests are made of, and their rules.

#[test]
fn p_values_are_the_tails_of_the_distributions() {
    // A t statistic that is exact, and its tail from the distribution.
    let x = [1.0f64, 2.0, 3.0, 4.0, 5.0];
    let r = t_test(&x, 3.0, Alternative::TwoSided).unwrap();
    assert_eq!((r.statistic, r.p_value, r.df), (0.0, 1.0, 4.0));
    for alt in [Alternative::Less, Alternative::Greater] {
        assert_eq!(t_test(&x, 3.0, alt).unwrap().p_value, 0.5);
    }
    // mean 3, s² = 5/2, n = 5: t = (3 − 1)/√(1/2).
    let r = t_test(&x, 1.0, Alternative::Greater).unwrap();
    let t = StudentT::new(4.0f64).unwrap();
    assert!((r.statistic - 8.0f64.sqrt()).abs() < 1e-15);
    assert!((r.p_value / t.sf(r.statistic) - 1.0).abs() < 1e-14);
    let two = t_test(&x, 1.0, Alternative::TwoSided).unwrap().p_value;
    let less = t_test(&x, 1.0, Alternative::Less).unwrap().p_value;
    assert!((two - 2.0 * r.p_value).abs() < 1e-17);
    assert!((less - t.cdf(r.statistic)).abs() < 1e-15);

    // A chi-squared statistic that is exact.
    let r = chi_squared_test(&[10.0f64, 20.0, 30.0], None, 0).unwrap();
    assert_eq!((r.statistic, r.df), (10.0, 2));
    let chi = ChiSquared::new(2.0f64).unwrap();
    assert!((r.p_value / chi.sf(10.0) - 1.0).abs() < 1e-14);

    // Fisher's one-sided tails are the hypergeometric ones.
    let h = Hypergeometric::<f64>::new(40, 15, 18).unwrap();
    use a::math::stats::Discrete;
    let t = [[9, 6], [9, 16]];
    let less = fisher_exact::<f64>(t, Alternative::Less).unwrap();
    let greater = fisher_exact::<f64>(t, Alternative::Greater).unwrap();
    assert_eq!(less.p_value, h.cdf(9));
    assert_eq!(greater.p_value, h.sf(8));
    assert_eq!(less.statistic, 144.0 / 54.0);
}

#[test]
fn far_tails_keep_their_accuracy() {
    // Two samples far apart: a p-value far below what 1 − cdf can hold.
    let x: Vec<f64> = (0..30).map(|i| 100.0 + i as f64 * 0.001).collect();
    let y: Vec<f64> = (0..30).map(|i| i as f64 * 0.001).collect();
    let r = t_test_two_sample(&x, &y, Alternative::TwoSided).unwrap();
    assert!(r.p_value > 0.0 && r.p_value < 1e-200, "{:e}", r.p_value);
    let w = welch_t_test(&x, &y, Alternative::Greater).unwrap();
    assert!(w.p_value > 0.0 && w.p_value < 1e-200);
    assert_eq!(
        welch_t_test(&x, &y, Alternative::Less).unwrap().p_value,
        1.0
    );

    // The Kolmogorov–Smirnov tails: 2(1 − d)ⁿ and (1 − d)ⁿ.
    assert!((ks_sf(2, 0.75f64) - 0.125).abs() < 1e-16);
    assert!((ks_one_sided_sf(2, 0.75f64) - 0.0625).abs() < 1e-16);
    assert!(ks_sf(300, 0.9f64) > 1e-300 && ks_sf(300, 0.9f64) < 3e-300);

    // A table that is all on its diagonal.
    let f = fisher_exact::<f64>([[300, 0], [0, 300]], Alternative::TwoSided).unwrap();
    assert!(f.p_value > 0.0 && f.p_value < 1e-170);
    assert_eq!(f.statistic, INF);
}

#[test]
fn ks_distribution_functions_agree() {
    let sizes: &[usize] = if cfg!(miri) {
        &[1, 2, 7]
    } else {
        &[1, 2, 7, 30, 140, 500, 2000, 9000, 150_000]
    };
    for &n in sizes {
        let mut last = (0.0f64, 1.0f64);
        for i in 0..=60 {
            // From below 1/(2n) to beyond the reach of the statistic.
            let d = (i as f64 / 60.0) * (i as f64 / 60.0) * (8.0 / (n as f64).sqrt()).min(1.2);
            let (c, s) = (ks_cdf(n, d), ks_sf(n, d));
            assert!(
                (0.0..=1.0).contains(&c) && (0.0..=1.0).contains(&s),
                "{n} {d}"
            );
            assert!((c + s - 1.0).abs() < 1e-7, "{n} {d}: {c} + {s}");
            // Not decreasing, to the accuracy of each region.
            assert!(c >= last.0 - 1e-7 && s <= last.1 + 1e-7, "{n} {d}");
            last = (c, s);
            // The one-sided tail is at least half the two-sided one, and at most all of it.
            let one = ks_one_sided_sf(n, d);
            assert!(
                one <= s * (1.0 + 1e-6) + 1e-300 && 2.0 * one >= s * (1.0 - 1e-6),
                "{n} {d}"
            );
        }
        assert_eq!((ks_cdf(n, 0.0f64), ks_sf(n, 0.0f64)), (0.0, 1.0));
        assert_eq!((ks_cdf(n, 1.0f64), ks_sf(n, 1.0f64)), (1.0, 0.0));
        assert_eq!((ks_cdf(n, 2.0f64), ks_sf(n, -1.0f64)), (1.0, 1.0));
        assert_eq!(ks_one_sided_sf(n, 0.0f64), 1.0);
        assert_eq!(ks_one_sided_sf(n, 1.0f64), 0.0);
        assert!(ks_cdf(n, NAN).is_nan() && ks_sf(n, NAN).is_nan());
        assert!(ks_one_sided_sf(n, NAN).is_nan());
    }
    assert!(ks_cdf(0, 0.5f64).is_nan() && ks_sf(0, 0.5f64).is_nan());
    assert!(ks_one_sided_sf(0, 0.5f64).is_nan());
    // The limit: √n·Dₙ tends to Kolmogorov's distribution.
    if !cfg!(miri) {
        for z in [0.4f64, 0.8, 1.2, 1.6] {
            let n = 1usize << 40;
            let d = z / (n as f64).sqrt();
            assert!((ks_cdf(n, d) - kolmogorov_cdf(z)).abs() < 1e-5, "{z}");
        }
    }
    assert_eq!((kolmogorov_cdf(0.0f64), kolmogorov_sf(0.0f64)), (0.0, 1.0));
    assert_eq!(
        (kolmogorov_cdf(-3.0f64), kolmogorov_sf(-3.0f64)),
        (0.0, 1.0)
    );
    assert_eq!((kolmogorov_cdf(INF), kolmogorov_sf(INF)), (1.0, 0.0));
    assert_eq!(
        (kolmogorov_cdf(40.0f64), kolmogorov_sf(40.0f64)),
        (1.0, 0.0)
    );
    assert!(kolmogorov_cdf(NAN).is_nan() && kolmogorov_sf(NAN).is_nan());
    assert!(kolmogorov_cdf(f32::NAN).is_nan());
}

#[test]
fn ks_tests_and_their_alternatives() {
    // One datum: D⁺ = 1 − F, D⁻ = F.
    let one = |alt| ks_test_cdf(&[0.3f64], |x| x, alt).unwrap();
    assert_eq!(one(Alternative::Greater).statistic, 0.7);
    assert_eq!(one(Alternative::Less).statistic, 0.3);
    assert_eq!(one(Alternative::TwoSided).statistic, 0.7);
    // P(D₁ ≥ 0.7) = 0.6, and one-sided 0.3 and 0.7.
    assert!((one(Alternative::TwoSided).p_value - 0.6).abs() < 1e-15);
    assert!((one(Alternative::Greater).p_value - 0.3).abs() < 1e-15);
    assert!((one(Alternative::Less).p_value - 0.7).abs() < 1e-15);

    // A normal sample against the normal distribution and against a shifted one.
    let x = [-1.2f64, -0.7, -0.3, -0.1, 0.2, 0.4, 0.9, 1.5];
    let fit = ks_test(&x, &Normal::standard(), Alternative::TwoSided).unwrap();
    assert!(fit.p_value > 0.9);
    let shifted = Normal::new(2.0f64, 1.0).unwrap();
    let off = ks_test(&x, &shifted, Alternative::TwoSided).unwrap();
    assert!(off.p_value < 1e-3);
    // The data are below the shifted distribution's: their distribution function is above it.
    let above = ks_test(&x, &shifted, Alternative::Greater).unwrap();
    let below = ks_test(&x, &shifted, Alternative::Less).unwrap();
    assert_eq!(above.statistic, off.statistic);
    assert!(above.p_value < 1e-3 && below.p_value > 0.9);
    // The order of the data does not count.
    let mut back = x;
    back.reverse();
    assert_eq!(
        ks_test(&back, &Normal::standard(), Alternative::TwoSided),
        Some(fit)
    );

    // Two samples: exchanging them exchanges the one-sided tests.
    let y = [0.1f64, 0.5, 0.8, 1.1, 1.9, 2.4];
    let g = ks_test_two_sample(&x, &y, Alternative::Greater).unwrap();
    let l = ks_test_two_sample(&y, &x, Alternative::Less).unwrap();
    assert_eq!(g, l);
    let two = ks_test_two_sample(&x, &y, Alternative::TwoSided).unwrap();
    assert_eq!(
        two,
        ks_test_two_sample(&y, &x, Alternative::TwoSided).unwrap()
    );
    assert_eq!(two.statistic, g.statistic);
    // Identical samples.
    let same = ks_test_two_sample(&x, &x, Alternative::TwoSided).unwrap();
    assert_eq!((same.statistic, same.p_value), (0.0, 1.0));
    // Samples that do not overlap: 2/C(14, 8) and 1/C(14, 8).
    let far: Vec<f64> = y.iter().map(|v| v + 10.0).collect();
    let apart = ks_test_two_sample(&x, &far, Alternative::TwoSided).unwrap();
    assert_eq!(apart.statistic, 1.0);
    assert!((apart.p_value - 2.0 / 3003.0).abs() < 1e-18);
    let apart = ks_test_two_sample(&x, &far, Alternative::Greater).unwrap();
    assert!((apart.p_value - 1.0 / 3003.0).abs() < 1e-18);
    let apart = ks_test_two_sample(&x, &far, Alternative::Less).unwrap();
    assert_eq!((apart.statistic, apart.p_value), (0.0, 1.0));
}

#[test]
fn rank_tests_and_their_alternatives() {
    let x = [1.1f64, 2.3, 0.4, 5.6, 4.2, 3.9, 7.1];
    let y = [0.3f64, 1.7, 2.9, 0.8, 3.1];
    let (n1, n2) = (x.len() as f64, y.len() as f64);
    for continuity in [false, true] {
        let two = mann_whitney_u(&x, &y, continuity, Alternative::TwoSided).unwrap();
        let other = mann_whitney_u(&y, &x, continuity, Alternative::TwoSided).unwrap();
        // U₁ + U₂ = n₁n₂, and the two-sided test does not tell the samples apart.
        assert_eq!(two.statistic + other.statistic, n1 * n2);
        assert_eq!(two.p_value, other.p_value);
        let g = mann_whitney_u(&x, &y, continuity, Alternative::Greater).unwrap();
        let l = mann_whitney_u(&y, &x, continuity, Alternative::Less).unwrap();
        assert_eq!(g.p_value, l.p_value);
        assert!(g.exact && two.exact);
        assert!((two.p_value - 2.0 * g.p_value).abs() < 1e-16);
        // No ties: the two one-sided tails share the observed value.
        let less = mann_whitney_u(&x, &y, continuity, Alternative::Less).unwrap();
        assert!(g.p_value + less.p_value > 1.0);
    }
    // U counts the pairs.
    let u = x
        .iter()
        .flat_map(|a| y.iter().map(move |b| a > b))
        .filter(|b| *b)
        .count();
    let r = mann_whitney_u(&x, &y, true, Alternative::TwoSided).unwrap();
    assert_eq!(r.statistic, u as f64);
    // Every x above every y: 1/C(12, 7) of the orders.
    let high: Vec<f64> = x.iter().map(|v| v + 10.0).collect();
    let r = mann_whitney_u(&high, &y, true, Alternative::Greater).unwrap();
    assert_eq!(r.statistic, n1 * n2);
    assert!((r.p_value - 1.0 / 792.0).abs() < 1e-18);
    assert_eq!(
        mann_whitney_u(&high, &y, true, Alternative::Less)
            .unwrap()
            .p_value,
        1.0
    );
    // Infinities are data.
    let r = mann_whitney_u(
        &[INF, 1.0],
        &[-INF, 0.0f64, 0.5],
        true,
        Alternative::Greater,
    )
    .unwrap();
    assert_eq!((r.statistic, r.p_value), (6.0, 0.1));
    // All equal: nothing to tell.
    for alt in ALTERNATIVES {
        let r = mann_whitney_u(&[2.0f64; 4], &[2.0; 3], true, alt).unwrap();
        assert_eq!((r.statistic, r.p_value, r.exact), (6.0, 1.0, false));
    }
    // The reach of the exact distribution: C(n₁ + n₂, n₁) below 2¹²⁶, and no ties.
    let a: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let b: Vec<f64> = (0..66).map(|i| i as f64 + 0.5).collect();
    if !cfg!(miri) {
        assert!(
            mann_whitney_u(&a, &b[..65], true, Alternative::TwoSided)
                .unwrap()
                .exact
        );
        assert!(
            !mann_whitney_u(&a, &b, true, Alternative::TwoSided)
                .unwrap()
                .exact
        );
    }
    assert!(
        mann_whitney_u(&a[..5], &a[..5], true, Alternative::TwoSided).is_some_and(|r| !r.exact)
    );

    // Signed ranks: 2ⁿ choices of signs.
    let d = [0.5f64, -1.5, 2.5, 3.5, 4.5, 5.5];
    let r = wilcoxon(&d, Zeros::Discard, false, Alternative::Greater).unwrap();
    assert_eq!((r.statistic, r.minus, r.count), (19.0, 2.0, 6));
    // W⁻ ≤ 2: the choices {}, {1}, {2} of the negative ranks.
    assert_eq!(r.p_value, 3.0 / 64.0);
    let two = wilcoxon(&d, Zeros::Discard, false, Alternative::TwoSided).unwrap();
    assert_eq!(two.p_value, 6.0 / 64.0);
    let less = wilcoxon(&d, Zeros::Discard, false, Alternative::Less).unwrap();
    assert_eq!(less.p_value, 62.0 / 64.0);
    // The exact distribution does not take the continuity correction.
    assert_eq!(
        wilcoxon(&d, Zeros::Discard, true, Alternative::TwoSided),
        Some(two)
    );
    // One difference.
    let r = wilcoxon(&[3.0f64], Zeros::Discard, false, Alternative::TwoSided).unwrap();
    assert_eq!((r.statistic, r.p_value, r.exact), (1.0, 1.0, true));
    // The reach of the exact distribution: 100 differences that are not zero.
    if !cfg!(miri) {
        let many: Vec<f64> = (1..=101)
            .map(|i| i as f64 * if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        assert!(
            wilcoxon(&many[..100], Zeros::Discard, false, Alternative::TwoSided)
                .unwrap()
                .exact
        );
        assert!(
            !wilcoxon(&many, Zeros::Discard, false, Alternative::TwoSided)
                .unwrap()
                .exact
        );
    }
    // Pairs whose rounded differences would tie: 10¹⁶ − 1 is not 10¹⁶.
    let r = wilcoxon_paired(
        &[1e16f64, 0.0],
        &[1.0, 1e16],
        Zeros::Discard,
        false,
        Alternative::TwoSided,
    );
    assert_eq!(
        r.map(|r| (r.statistic, r.minus, r.count)),
        Some((1.0, 2.0, 2))
    );
    // Infinite differences are the largest.
    let r = wilcoxon_paired(
        &[INF, 1.0f64],
        &[0.0, 3.0],
        Zeros::Discard,
        false,
        Alternative::TwoSided,
    );
    assert_eq!(r.map(|r| (r.statistic, r.minus)), Some((2.0, 1.0)));
}

#[test]
fn nothing_to_test() {
    let none: [f64; 0] = [];
    for alt in ALTERNATIVES {
        // Too few data.
        assert_eq!(t_test(&none, 0.0, alt), None);
        assert_eq!(t_test(&[1.0f64], 0.0, alt), None);
        assert_eq!(paired_t_test(&[1.0f64], &[2.0], alt), None);
        assert_eq!(t_test_two_sample(&[1.0f64], &[2.0], alt), None);
        assert_eq!(t_test_two_sample(&none, &[2.0, 3.0, 4.0], alt), None);
        assert_eq!(welch_t_test(&[1.0f64], &[2.0, 3.0, 4.0], alt), None);
        assert!(t_test_two_sample(&[1.0f64], &[2.0, 3.0], alt).is_some());
        assert_eq!(ks_test(&none, &Normal::standard(), alt), None);
        assert_eq!(ks_test_cdf(&none, |x| x, alt), None);
        assert_eq!(ks_test_two_sample(&none, &[1.0], alt), None);
        assert_eq!(ks_test_two_sample(&[1.0], &none, alt), None);
        assert_eq!(mann_whitney_u(&none, &[1.0], true, alt), None);
        assert_eq!(mann_whitney_u(&[1.0], &none, true, alt), None);
        assert_eq!(wilcoxon(&none, Zeros::Discard, false, alt), None);
        // Lengths that do not match.
        assert_eq!(paired_t_test(&[1.0f64, 2.0, 4.0], &[2.0, 3.0], alt), None);
        assert_eq!(
            wilcoxon_paired(&[1.0f64, 2.0], &[2.0], Zeros::Pratt, false, alt),
            None
        );
        // No variance.
        assert_eq!(t_test(&[2.0f64; 5], 1.0, alt), None);
        assert_eq!(
            paired_t_test(&[2.0f64, 3.0, 4.0], &[1.0, 2.0, 3.0], alt),
            None
        );
        assert_eq!(t_test_two_sample(&[2.0f64; 3], &[5.0; 4], alt), None);
        assert_eq!(welch_t_test(&[2.0f64; 3], &[5.0; 4], alt), None);
        // One sample without variance is enough for the two-sample tests.
        assert!(welch_t_test(&[2.0f64; 3], &[5.0, 6.0], alt).is_some());
        assert!(t_test_two_sample(&[2.0f64; 3], &[5.0, 6.0], alt).is_some());
        // Only zeros.
        assert_eq!(wilcoxon(&[0.0f64; 4], Zeros::Discard, false, alt), None);
        assert_eq!(wilcoxon(&[0.0f64; 4], Zeros::Pratt, true, alt), None);
        assert_eq!(
            wilcoxon_paired(&[1.0f64, 2.0], &[1.0, 2.0], Zeros::Pratt, true, alt),
            None
        );
        // Sums beyond 2⁵³.
        assert_eq!(fisher_exact::<f64>([[1 << 53, 1], [1, 1]], alt), None);
        assert_eq!(fisher_exact::<f64>([[u64::MAX, 1], [1, 1]], alt), None);
        // An empty row or column: nothing to tell.
        for t in [[[0, 0], [3, 4]], [[3, 0], [4, 0]], [[0, 0], [0, 0]]] {
            let r = fisher_exact::<f64>(t, alt).unwrap();
            assert!(r.statistic.is_nan());
            assert_eq!(r.p_value, 1.0);
        }
    }
    // Counts.
    assert_eq!(chi_squared_test(&none, None, 0), None);
    assert_eq!(chi_squared_test(&[5.0f64], None, 0), None);
    assert_eq!(chi_squared_test(&[5.0f64, 6.0], None, 1), None);
    assert_eq!(chi_squared_test(&[5.0f64, 6.0], None, usize::MAX), None);
    assert_eq!(chi_squared_test(&[5.0f64, -6.0, 3.0], None, 0), None);
    assert_eq!(chi_squared_test(&[5.0f64, NAN, 3.0], None, 0), None);
    assert_eq!(chi_squared_test(&[5.0f64, INF, 3.0], None, 0), None);
    assert_eq!(chi_squared_test(&[0.0f64, 0.0, 0.0], None, 0), None);
    assert_eq!(
        chi_squared_test(&[5.0f64, 6.0], Some(&[5.0, 6.0, 7.0]), 0),
        None
    );
    assert_eq!(
        chi_squared_test(&[5.0f64, 6.0], Some(&[11.0, 0.0]), 0),
        None
    );
    assert_eq!(
        chi_squared_test(&[5.0f64, 6.0], Some(&[12.0, -1.0]), 0),
        None
    );
    assert_eq!(chi_squared_test(&[5.0f64, 6.0], Some(&[5.0, 6.1]), 0), None);
    assert!(chi_squared_test(&[5.0f64, 6.0], Some(&[5.0, 6.000_000_01]), 0).is_some());
    let table = |rows: &[[f64; 2]]| chi_squared_independence(&Matrix::from_rows(rows), true);
    assert!(table(&[[1.0, 2.0], [3.0, 4.0]]).is_some());
    assert_eq!(table(&[[1.0, 2.0]]), None);
    assert_eq!(table(&[[1.0, -2.0], [3.0, 4.0]]), None);
    assert_eq!(table(&[[1.0, NAN], [3.0, 4.0]]), None);
    assert_eq!(table(&[[0.0, 0.0], [3.0, 4.0]]), None);
    assert_eq!(table(&[[0.0, 2.0], [0.0, 4.0]]), None);
    assert_eq!(
        chi_squared_independence(&Matrix::from_rows(&[[1.0f64], [2.0]]), false),
        None
    );
    // The sizes of the Shapiro–Wilk test.
    assert_eq!(shapiro_wilk(&none), None);
    assert_eq!(shapiro_wilk(&[1.0f64, 2.0]), None);
    assert_eq!(shapiro_wilk(&[3.0f64; 10]), None);
    assert!(shapiro_wilk(&[1.0f64, 2.0, 2.5]).is_some());
    if !cfg!(miri) {
        let long: Vec<f64> = (0..5001).map(|i| (i as f64).sqrt()).collect();
        assert_eq!(shapiro_wilk(&long), None);
        assert!(shapiro_wilk(&long[..5000]).is_some());
    }
}

#[test]
fn nan_and_infinite_data() {
    let bad = [1.0f64, NAN, 3.0, 4.0];
    let good = [1.0f64, 2.5, 3.0, 4.5];
    let inf = [1.0f64, INF, 3.0, 4.0];
    for alt in ALTERNATIVES {
        // NaN is not skipped.
        let nan = |r: Option<(f64, f64)>| {
            let (s, p) = r.unwrap();
            assert!(s.is_nan() && p.is_nan(), "{s} {p}");
        };
        nan(t_test(&bad, 0.0, alt).map(|r| (r.statistic, r.p_value)));
        nan(t_test(&good, NAN, alt).map(|r| (r.statistic, r.p_value)));
        nan(paired_t_test(&good, &bad, alt).map(|r| (r.statistic, r.p_value)));
        nan(t_test_two_sample(&bad, &good, alt).map(|r| (r.statistic, r.p_value)));
        nan(welch_t_test(&good, &bad, alt).map(|r| (r.statistic, r.p_value)));
        nan(ks_test(&bad, &Normal::standard(), alt).map(|r| (r.statistic, r.p_value)));
        nan(ks_test_cdf(&good, |_| NAN, alt).map(|r| (r.statistic, r.p_value)));
        nan(ks_test_two_sample(&good, &bad, alt).map(|r| (r.statistic, r.p_value)));
        nan(mann_whitney_u(&bad, &good, true, alt).map(|r| (r.statistic, r.p_value)));
        nan(wilcoxon(&bad, Zeros::Discard, false, alt).map(|r| (r.statistic, r.p_value)));
        nan(wilcoxon_paired(&good, &bad, Zeros::Pratt, false, alt)
            .map(|r| (r.statistic, r.p_value)));
        nan(wilcoxon_paired(&inf, &inf, Zeros::Pratt, false, alt).map(|r| (r.statistic, r.p_value)));
        // An infinity has no place in a mean.
        nan(t_test(&inf, 0.0, alt).map(|r| (r.statistic, r.p_value)));
        nan(t_test_two_sample(&good, &inf, alt).map(|r| (r.statistic, r.p_value)));
        nan(welch_t_test(&inf, &good, alt).map(|r| (r.statistic, r.p_value)));
        nan(paired_t_test(&inf, &good, alt).map(|r| (r.statistic, r.p_value)));
        // The degrees of freedom are still those of the sizes.
        assert_eq!(t_test(&bad, 0.0, alt).unwrap().df, 3.0);
        assert_eq!(t_test_two_sample(&bad, &good, alt).unwrap().df, 6.0);
        assert!(welch_t_test(&bad, &good, alt).unwrap().df.is_nan());
        // It has one in an order.
        let r = ks_test(&inf, &Normal::standard(), alt).unwrap();
        assert!(r.statistic.is_finite() && (0.0..=1.0).contains(&r.p_value));
        let r = ks_test_two_sample(&inf, &good, alt).unwrap();
        assert!(r.statistic.is_finite() && (0.0..=1.0).contains(&r.p_value));
        let r = mann_whitney_u(&inf, &good, true, alt).unwrap();
        assert!(r.statistic.is_finite() && (0.0..=1.0).contains(&r.p_value));
        let r = wilcoxon(&inf, Zeros::Discard, false, alt).unwrap();
        assert_eq!(r.statistic, 10.0);
    }
    let r = shapiro_wilk(&bad).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    let r = shapiro_wilk(&inf).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    let r = shapiro_wilk(&[1.0f32, f32::NAN, 2.0]).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
}

#[test]
fn the_whole_range_of_the_type() {
    // The statistics do not depend on the unit of the data.
    let x = [1.5f64, 2.25, 0.75, 3.5, 2.0, 2.75];
    let y = [0.5f64, 1.25, 2.5, 0.25, 1.0];
    for scale in [1.0, f64::from_bits(1923 << 52), f64::from_bits(23 << 52)] {
        let (sx, sy): (Vec<f64>, Vec<f64>) = (
            x.iter().map(|v| v * scale).collect(),
            y.iter().map(|v| v * scale).collect(),
        );
        for alt in ALTERNATIVES {
            let base = t_test(&x, 1.0, alt).unwrap();
            assert_eq!(t_test(&sx, scale, alt), Some(base));
            assert_eq!(
                t_test_two_sample(&sx, &sy, alt),
                t_test_two_sample(&x, &y, alt)
            );
            assert_eq!(welch_t_test(&sx, &sy, alt), welch_t_test(&x, &y, alt));
            assert_eq!(
                paired_t_test(&sx[..5], &sy, alt),
                paired_t_test(&x[..5], &y, alt)
            );
            assert_eq!(
                mann_whitney_u(&sx, &sy, true, alt),
                mann_whitney_u(&x, &y, true, alt)
            );
            assert_eq!(
                ks_test_two_sample(&sx, &sy, alt),
                ks_test_two_sample(&x, &y, alt)
            );
        }
        assert_eq!(shapiro_wilk(&sx), shapiro_wilk(&x));
    }
    // A mean far from the spread.
    let far: Vec<f64> = x.iter().map(|v| v + 1e15).collect();
    let r = t_test(&far, 1e15 + 1.0, Alternative::TwoSided);
    assert_eq!(r, t_test(&x, 1.0, Alternative::TwoSided));
    assert_eq!(shapiro_wilk(&far), shapiro_wilk(&x));
}
