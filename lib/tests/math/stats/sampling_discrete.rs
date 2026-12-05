//! The samplers of the discrete distributions: known answers, goodness of fit and the edges.
//!
//! * **Known answers.** `data/sampling_discrete_kat.txt` holds the first 256 draws of each of 88
//!   cases from `Xoshiro256::new(seed)`. They were not made by the library but by
//!   `data/gen_d2.py`, a reimplementation whose every decision is taken from the definition in
//!   mpmath at 500 bits, and they cover every branch of every method. The file is the same for
//!   every platform: this test passing on each is the proof that the streams are.
//! * **Goodness of fit.** Pearson's χ² of the counts against the type's own `pmf` (or, where the
//!   draws spread over more values than can be counted one by one, against its `cdf` on bins of
//!   equal probability, or against the normal distribution where even that costs too much), the
//!   bins pooled until each expects 10 draws or more. Seeds are fixed, so a run is
//!   deterministic. A fit fails below a p-value of `10⁻⁵`; the sample mean and variance have to
//!   be within 5 standard errors of the type's `mean` and `variance`.
//!
//! The fits are 97, on 2.9·10⁸ draws (some 13 s on four threads); under Miri the known answers
//! are cut to 24 draws a case and the fits to a few hundred draws, checked for their support
//! only.

use std::collections::BTreeMap;

use a::math::random::{Pcg64, Philox4x32, Rng, SplitMix64, Xoshiro256};
use a::math::stats::{
    Bernoulli, Binomial, Categorical, ChiSquared, Continuous, Discrete, DiscreteUniform, Geometric,
    Hypergeometric, Moments, NegativeBinomial, Normal, Poisson, Sample,
};

/// The p-value below which a fit fails.
const P_MIN: f64 = 1e-5;

/// The standard errors a sample moment may be from its value.
const Z_MAX: f64 = 5.0;

/// The expected count from which a bin stands alone.
const EXPECTED_MIN: f64 = 10.0;

const P53: u64 = 1 << 53;

/// `n` draws, a few hundred under Miri.
fn count(n: usize) -> usize {
    if cfg!(miri) { n.min(300) } else { n }
}

fn draws<D: Sample<Value = i64>>(d: &D, seed: u64, n: usize) -> Vec<i64> {
    let mut rng = Xoshiro256::new(seed);
    let mut out = vec![0i64; count(n)];
    d.fill(&mut rng, &mut out);
    out
}

/// Pearson's statistic of counts against probabilities, the bins pooled in order until each
/// expects [`EXPECTED_MIN`] draws (what is left at the end joins the last bin): the statistic,
/// the degrees of freedom and the p-value.
fn chi2(counts: &[u64], probs: &[f64]) -> (f64, usize, f64) {
    assert_eq!(counts.len(), probs.len());
    let n: u64 = counts.iter().sum();
    let mut pooled: Vec<(f64, f64)> = Vec::new();
    let (mut c, mut e) = (0.0, 0.0);
    for (&k, &p) in counts.iter().zip(probs) {
        assert!((0.0..=1.0).contains(&p), "a probability of {p}");
        c += k as f64;
        e += p * n as f64;
        if e >= EXPECTED_MIN {
            pooled.push((c, e));
            (c, e) = (0.0, 0.0);
        }
    }
    match pooled.last_mut() {
        Some(last) => {
            last.0 += c;
            last.1 += e;
        }
        None => pooled.push((c, e)),
    }
    let total: f64 = pooled.iter().map(|b| b.1).sum();
    assert!(
        (total / n as f64 - 1.0).abs() < 1e-6,
        "the probabilities sum to {}",
        total / n as f64
    );
    let stat: f64 = pooled.iter().map(|(c, e)| (c - e) * (c - e) / e).sum();
    let df = pooled.len() - 1;
    let p = if df == 0 {
        1.0
    } else {
        ChiSquared::new(df as f64).unwrap().sf(stat)
    };
    (stat, df, p)
}

#[track_caller]
fn judge(name: &str, n: usize, (stat, df, p): (f64, usize, f64)) {
    println!("{name}: {n} draws, chi2 = {stat:.2} on {df} degrees of freedom, p = {p:.4}");
    assert!(p >= P_MIN, "{name}: chi2 = {stat} on {df}, p = {p}");
}

/// The fit of draws to a distribution, value by value: the counts of each `k` from the least
/// draw to the greatest against `pmf(k)`, with the two tails beyond (`cdf` and `sf`), which no
/// draw is in.
#[track_caller]
fn fit_values<D: Discrete<f64>>(name: &str, d: &D, xs: &[i64]) {
    let (lo, hi) = (*xs.iter().min().unwrap(), *xs.iter().max().unwrap());
    if cfg!(miri) {
        // (A probability costs Miri far more than a draw does.)
        assert!(
            xs.iter().take(8).all(|&k| d.pmf(k) > 0.0),
            "{name}: outside the support"
        );
        return;
    }
    let width = (hi - lo) as usize + 1;
    assert!(width <= 1 << 20, "{name}: {width} values");
    let mut counts = vec![0u64; width + 2];
    for &x in xs {
        counts[(x - lo) as usize + 1] += 1;
    }
    let mut probs = Vec::with_capacity(width + 2);
    probs.push(if lo == i64::MIN { 0.0 } else { d.cdf(lo - 1) });
    probs.extend((lo..=hi).map(|k| d.pmf(k)));
    probs.push(d.sf(hi));
    judge(name, xs.len(), chi2(&counts, &probs));
}

/// The fit on bins of equal probability, from the type's `quantile` and `cdf`.
#[track_caller]
fn fit_bins<D: Discrete<f64>>(name: &str, d: &D, xs: &[i64], bins: usize) {
    if cfg!(miri) {
        return;
    }
    let mut edges: Vec<i64> = (1..bins)
        .map(|j| d.quantile(j as f64 / bins as f64).unwrap())
        .collect();
    edges.dedup();
    // Bin i is (edges[i − 1], edges[i]]; the last is above the last edge.
    let mut counts = vec![0u64; edges.len() + 1];
    for &x in xs {
        counts[edges.partition_point(|e| *e < x)] += 1;
    }
    let mut probs = Vec::with_capacity(edges.len() + 1);
    let mut below = 0.0;
    for &e in &edges {
        let c = d.cdf(e);
        probs.push(c - below);
        below = c;
    }
    probs.push(d.sf(*edges.last().unwrap()));
    judge(name, xs.len(), chi2(&counts, &probs));
}

/// The fit to the normal distribution of the same mean and standard deviation, with the
/// correction of a half: for a distribution so wide and so symmetric that it is normal to far
/// below the resolution of the sample (a skewness below `10⁻⁶`).
#[track_caller]
fn fit_normal(name: &str, mean: f64, sd: f64, xs: &[i64], bins: usize) {
    if cfg!(miri) {
        return;
    }
    let z = Normal::<f64>::standard();
    let edges: Vec<f64> = (1..bins)
        .map(|j| z.quantile(j as f64 / bins as f64))
        .collect();
    let mut counts = vec![0u64; bins];
    for &x in xs {
        let t = ((x as f64 - mean) + 0.5) / sd;
        counts[edges.partition_point(|e| *e < t)] += 1;
    }
    judge(
        name,
        xs.len(),
        chi2(&counts, &vec![1.0 / bins as f64; bins]),
    );
}

/// The sample mean and variance against the type's.
#[track_caller]
fn moments_agree<D: Moments<f64>>(name: &str, d: &D, xs: &[i64]) {
    if cfg!(miri) {
        return;
    }
    let n = xs.len() as f64;
    let (mu, var, kurt) = (d.mean(), d.variance(), d.kurtosis());
    // About the true mean, so that nothing large is squared.
    let dev: Vec<f64> = xs.iter().map(|&x| x as f64 - mu).collect();
    let m1 = dev.iter().sum::<f64>() / n;
    let m2 = dev.iter().map(|t| t * t).sum::<f64>() / n;
    if var == 0.0 {
        assert!(m1 == 0.0 && m2 == 0.0, "{name}: a point");
        return;
    }
    let z1 = m1 / (var / n).sqrt();
    if kurt + 2.0 < 1e-9 {
        // Two points of equal probability: every squared deviation is the variance.
        assert!((m2 - var).abs() <= 1e-12 * var, "{name}: the variance");
        assert!(
            z1.abs() <= Z_MAX,
            "{name}: the mean is {z1} standard errors off"
        );
        return;
    }
    // The variance of the mean square about the true mean is σ⁴(γ₂ + 2)/n.
    let z2 = (m2 - var) / (var * ((kurt + 2.0) / n).sqrt());
    println!("{name}: mean {z1:+.2} and variance {z2:+.2} standard errors off");
    assert!(
        z1.abs() <= Z_MAX,
        "{name}: the mean is {z1} standard errors off"
    );
    assert!(
        z2.abs() <= Z_MAX,
        "{name}: the variance is {z2} standard errors off"
    );
}

/// The fit by values or by bins, as the spread asks, and the moments.
#[track_caller]
fn fit<D: Discrete<f64> + Moments<f64> + Sample<Value = i64>>(
    name: &str,
    d: &D,
    seed: u64,
    n: usize,
) {
    let xs = draws(d, seed, n);
    if d.std_dev() <= 2_000.0 {
        fit_values(name, d, &xs);
    } else {
        fit_bins(name, d, &xs, 64);
    }
    moments_agree(name, d, &xs);
}

// ---------------------------------------------------------------------------------------------
// Known answers
// ---------------------------------------------------------------------------------------------

fn float(s: &str) -> f64 {
    f64::from_bits(s.parse().unwrap())
}

/// The first `n` draws of a case of the file.
fn case_draws(kind: &str, seed: u64, par: &[&str], n: usize) -> Vec<i64> {
    let mut rng = Xoshiro256::new(seed);
    let int = |i: usize| par[i].parse::<u64>().unwrap();
    let mut out = vec![0i64; n];
    match kind {
        "bernoulli" => Bernoulli::new(float(par[0]))
            .unwrap()
            .fill(&mut rng, &mut out),
        "binomial" => Binomial::new(int(0), float(par[1]))
            .unwrap()
            .fill(&mut rng, &mut out),
        "poisson" => Poisson::new(float(par[0]))
            .unwrap()
            .fill(&mut rng, &mut out),
        "geometric" => Geometric::new(float(par[0]))
            .unwrap()
            .fill(&mut rng, &mut out),
        "hypergeometric" => Hypergeometric::<f64>::new(int(0), int(1), int(2))
            .unwrap()
            .fill(&mut rng, &mut out),
        "uniform" => DiscreteUniform::<f64>::new(par[0].parse().unwrap(), par[1].parse().unwrap())
            .unwrap()
            .fill(&mut rng, &mut out),
        "categorical" => {
            let weights: Vec<f64> = par.iter().map(|s| float(s)).collect();
            let c = Categorical::new(&weights).unwrap();
            for v in &mut out {
                *v = c.sample(&mut rng) as i64;
            }
        }
        _ => panic!("{kind}"),
    }
    out
}

/// Checks the library against a file of known answers; the number of cases.
fn check_known_answers(text: &str, most: usize) -> usize {
    let mut cases = 0;
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let parts: Vec<&str> = line.split('|').collect();
        let head: Vec<&str> = parts[0].split_whitespace().collect();
        let par: Vec<&str> = parts[1].split_whitespace().collect();
        let want: Vec<i64> = parts[2]
            .split_whitespace()
            .take(most)
            .map(|s| s.parse().unwrap())
            .collect();
        let got = case_draws(head[0], head[1].parse().unwrap(), &par, want.len());
        if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
            panic!(
                "{} {:?}: draw {i} is {}, the reference has {}",
                head[0],
                &par[..par.len().min(3)],
                got[i],
                want[i]
            );
        }
        cases += 1;
    }
    cases
}

#[test]
fn known_answers() {
    let most = if cfg!(miri) { 24 } else { usize::MAX };
    let cases = check_known_answers(include_str!("data/sampling_discrete_kat.txt"), most);
    assert_eq!(cases, 88);
}

/// A longer file of the same form (`python3 gen_d2.py kat 20000 /path`), named by the
/// environment variable `A_D2_KAT`: not in the repository.
#[test]
#[ignore = "needs a file made by gen_d2.py, named by A_D2_KAT"]
fn known_answers_long() {
    let path = std::env::var("A_D2_KAT").expect("A_D2_KAT");
    let cases = check_known_answers(&std::fs::read_to_string(path).unwrap(), usize::MAX);
    println!("{cases} cases agree");
}

/// The `f32` types draw what the `f64` types of the same parameter do.
#[test]
fn f32_draws_are_those_of_the_same_parameter() {
    let n = count(2_000);
    for p in [0.3f32, 0.9, 1e-3, 0.5] {
        assert_eq!(
            draws(&Bernoulli::new(p).unwrap(), 1, n),
            draws(&Bernoulli::new(p as f64).unwrap(), 1, n)
        );
        assert_eq!(
            draws(&Geometric::new(p).unwrap(), 2, n),
            draws(&Geometric::new(p as f64).unwrap(), 2, n)
        );
        for trials in [5, 1_000, 1 << 40] {
            assert_eq!(
                draws(&Binomial::new(trials, p).unwrap(), 3, n),
                draws(&Binomial::new(trials, p as f64).unwrap(), 3, n)
            );
        }
    }
    for mean in [0.7f32, 9.5, 33.3, 1e6, 3e30] {
        assert_eq!(
            draws(&Poisson::new(mean).unwrap(), 4, n),
            draws(&Poisson::new(mean as f64).unwrap(), 4, n)
        );
    }
    assert_eq!(
        draws(&Hypergeometric::<f32>::new(1000, 300, 400).unwrap(), 5, n),
        draws(&Hypergeometric::<f64>::new(1000, 300, 400).unwrap(), 5, n)
    );
    assert_eq!(
        draws(&DiscreteUniform::<f32>::new(-9, 9).unwrap(), 6, n),
        draws(&DiscreteUniform::<f64>::new(-9, 9).unwrap(), 6, n)
    );
    let (c32, c64) = (
        Categorical::new(&[0.5f32, 0.25, 3.0]).unwrap(),
        Categorical::new(&[0.5f64, 0.25, 3.0]).unwrap(),
    );
    let (mut a, mut b) = (Xoshiro256::new(7), Xoshiro256::new(7));
    for _ in 0..n {
        assert_eq!(c32.sample(&mut a), c64.sample(&mut b));
    }
    assert_eq!(c32.pmf(2), 0.8);
}

// ---------------------------------------------------------------------------------------------
// Goodness of fit
// ---------------------------------------------------------------------------------------------

#[test]
fn bernoulli_fits() {
    for (i, p) in [0.25, 0.5, 0.999, 1e-4, 0.3333333333333333]
        .into_iter()
        .enumerate()
    {
        let d = Bernoulli::new(p).unwrap();
        fit(&format!("bernoulli {p}"), &d, 100 + i as u64, 4_000_000);
    }
}

#[test]
fn bernoulli_is_exact_below_the_grid_of_a_float() {
    // 2⁻⁶⁴ + 2⁻⁶⁵: a success is a first word of 0, or of 1 with a second below 2⁶³.
    struct Words(Vec<u64>);
    impl Rng for Words {
        fn next_u64(&mut self) -> u64 {
            self.0.remove(0)
        }
    }
    let d = Bernoulli::new(1.5 / 18_446_744_073_709_551_616.0_f64).unwrap();
    assert_eq!(d.sample(&mut Words(vec![0])), 1);
    assert_eq!(d.sample(&mut Words(vec![2])), 0);
    assert_eq!(d.sample(&mut Words(vec![1, (1 << 63) - 1])), 1);
    assert_eq!(d.sample(&mut Words(vec![1, 1 << 63])), 0);
    // The least positive float, 2⁻¹⁰⁷⁴: a success after sixteen words of 0 and a seventeenth
    // below 2¹⁴.
    let least = Bernoulli::new(f64::from_bits(1)).unwrap();
    let mut words = vec![0u64; 16];
    words.push((1 << 14) - 1);
    assert_eq!(least.sample(&mut Words(words)), 1);
    let mut words = vec![0u64; 16];
    words.push(1 << 14);
    assert_eq!(least.sample(&mut Words(words)), 0);
    assert_eq!(least.sample(&mut Words(vec![0, 0, 1])), 0);
    // One word a draw otherwise, and none for a point.
    let mut rng = Xoshiro256::new(1);
    let mut twin = rng.clone();
    Bernoulli::new(0.3f64).unwrap().sample(&mut rng);
    twin.next_u64();
    assert_eq!(rng, twin);
    assert_eq!(Bernoulli::new(0.0f64).unwrap().sample(&mut rng), 0);
    assert_eq!(Bernoulli::new(1.0f64).unwrap().sample(&mut rng), 1);
    assert_eq!(rng, twin);
}

#[test]
fn binomial_fits_inversion() {
    let cases: [(u64, f64); 10] = [
        (1, 0.3),
        (1, 0.9),
        (2, 0.5),
        (10, 0.5),
        (19, 0.5),
        (100, 0.05),
        (100, 0.95),
        (1 << 40, 5e-12),
        (P53, 1e-16),
        (P53, 1.0 - 1.0 / (1u64 << 50) as f64),
    ];
    for (i, (n, p)) in cases.into_iter().enumerate() {
        let d = Binomial::new(n, p).unwrap();
        fit(&format!("binomial {n} {p}"), &d, 200 + i as u64, 4_000_000);
    }
}

#[test]
fn binomial_fits_btpe_small() {
    let cases: [(u64, f64); 8] = [
        (20, 0.5),
        (40, 0.5),
        (64, 0.2),
        (1000, 0.3),
        (1000, 0.7),
        (1000, 0.01),
        (1000, 0.99),
        (5000, 0.002),
    ];
    for (i, (n, p)) in cases.into_iter().enumerate() {
        let d = Binomial::new(n, p).unwrap();
        fit(&format!("binomial {n} {p}"), &d, 300 + i as u64, 4_000_000);
    }
}

#[test]
fn binomial_fits_btpe_large() {
    let cases: [(u64, f64); 8] = [
        (100_000, 0.4),
        (1_000_000, 0.01),
        (1_000_000_000_000, 1e-6),
        (1 << 40, 0.5),
        (1 << 45, 0.999),
        (P53, 0.5),
        (P53, 3e-13),
        (P53 - 1, 0.123456789),
    ];
    for (i, (n, p)) in cases.into_iter().enumerate() {
        let d = Binomial::new(n, p).unwrap();
        fit(&format!("binomial {n} {p}"), &d, 400 + i as u64, 4_000_000);
    }
}

#[test]
fn poisson_fits_inversion() {
    for (i, mean) in [1e-3, 0.05, 0.5, 1.0, 3.0, 7.5, 9.99]
        .into_iter()
        .enumerate()
    {
        let d = Poisson::new(mean).unwrap();
        fit(&format!("poisson {mean}"), &d, 500 + i as u64, 4_000_000);
    }
}

#[test]
fn poisson_fits_ptrs() {
    for (i, mean) in [10.0, 12.5, 30.0, 100.0, 1e4, 1e6, 1e9 + 0.25, 1e12, 1e15]
        .into_iter()
        .enumerate()
    {
        let d = Poisson::new(mean).unwrap();
        fit(&format!("poisson {mean}"), &d, 600 + i as u64, 4_000_000);
    }
}

#[test]
fn poisson_beyond_the_floats() {
    // Above 2⁵³ the type's cdf takes k as a float: the fit is to the normal distribution, which
    // a Poisson distribution of this mean is to 10⁻⁹.
    for (i, mean) in [9_007_199_254_740_994.0f64, 1e18, 4e18]
        .into_iter()
        .enumerate()
    {
        let d = Poisson::new(mean).unwrap();
        let xs = draws(&d, 700 + i as u64, 4_000_000);
        // (An i64 less the mean, in integers: the floats have no odd numbers here.)
        let centred: Vec<i64> = xs.iter().map(|x| x - mean as i64).collect();
        fit_normal(&format!("poisson {mean}"), 0.0, mean.sqrt(), &centred, 64);
        // Every residue is drawn: the draws are integers of full resolution.
        if !cfg!(miri) {
            let odd = xs.iter().filter(|x| *x % 2 != 0).count() as f64 / xs.len() as f64;
            assert!((odd - 0.5).abs() < 0.003, "{mean}: {odd} odd");
        }
    }
    // At 2⁶³ the half of the draws above the mean is i64::MAX.
    let d = Poisson::new(9_223_372_036_854_775_808.0f64).unwrap();
    let xs = draws(&d, 710, 100_000);
    let top = xs.iter().filter(|x| **x == i64::MAX).count() as f64 / xs.len() as f64;
    assert!((top - 0.5).abs() < 0.1, "{top}");
    assert!(xs.iter().all(|x| *x > i64::MAX - (1 << 40)));
    // Between 2⁶³ and 2⁶⁴ the draws are made and all are i64::MAX; from 2⁶⁴ nothing is drawn.
    let mut rng = Xoshiro256::new(711);
    let fresh = rng.clone();
    assert_eq!(Poisson::new(1e19f64).unwrap().sample(&mut rng), i64::MAX);
    assert_ne!(rng, fresh);
    let mut rng = fresh.clone();
    for mean in [18_446_744_073_709_551_616.0, 1e300, f64::MAX] {
        assert_eq!(Poisson::new(mean).unwrap().sample(&mut rng), i64::MAX);
    }
    assert_eq!(Poisson::new(f32::MAX).unwrap().sample(&mut rng), i64::MAX);
    assert_eq!(rng, fresh);
    // The least mean.
    assert_eq!(Poisson::new(f64::from_bits(1)).unwrap().sample(&mut rng), 0);
}

#[test]
fn geometric_fits() {
    for (i, p) in [0.5, 0.25, 0.01, 0.999, 1e-4, 1e-9, 1e-15]
        .into_iter()
        .enumerate()
    {
        let d = Geometric::new(p).unwrap();
        fit(&format!("geometric {p}"), &d, 800 + i as u64, 4_000_000);
    }
}

#[test]
fn geometric_edges() {
    let mut rng = Xoshiro256::new(810);
    let fresh = rng.clone();
    assert_eq!(Geometric::new(1.0f64).unwrap().sample(&mut rng), 0);
    assert_eq!(rng, fresh);
    // The last float below 1: a failure once in 2⁵³ draws.
    let d = Geometric::new(1.0 - f64::EPSILON / 2.0).unwrap();
    assert!(draws(&d, 811, 10_000).iter().all(|k| *k == 0));
    // A quotient beyond an i64.
    for p in [1e-40, 1e-300, f64::from_bits(1)] {
        let d = Geometric::new(p).unwrap();
        assert!(draws(&d, 812, 1_000).iter().all(|k| *k == i64::MAX), "{p}");
    }
    // p = 10⁻¹⁸: draws of the scale of 10¹⁸, some beyond 2⁶³.
    let xs = draws(&Geometric::new(1e-18f64).unwrap(), 813, 10_000);
    let top = xs.iter().filter(|k| **k == i64::MAX).count() as f64 / xs.len() as f64;
    // P(X ≥ 2⁶³) = exp(−9.22).
    assert!(xs.iter().all(|k| *k >= 0));
    if !cfg!(miri) {
        assert!(top < 0.001 && xs.iter().any(|k| *k > 1 << 60), "{top}");
    }
}

#[test]
fn hypergeometric_fits_inversion() {
    let cases: [(u64, u64, u64); 10] = [
        (50, 5, 10),
        (52, 13, 13),
        (20, 10, 10),
        (40, 19, 19),
        (7, 3, 4),
        (1000, 990, 995),
        (1000, 3, 500),
        (1_000_000_000_000_000, 10_000_000, 500_000_000),
        (P53, 1 << 26, 1 << 28),
        (P53, P53 - 3, 1 << 52),
    ];
    for (i, (nn, kk, n)) in cases.into_iter().enumerate() {
        let d = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        fit(
            &format!("hypergeometric {nn} {kk} {n}"),
            &d,
            900 + i as u64,
            1_000_000,
        );
    }
}

#[test]
fn hypergeometric_fits_hrua() {
    let cases: [(u64, u64, u64); 10] = [
        (44, 22, 22),
        (100, 40, 50),
        (200, 21, 100),
        (1000, 300, 400),
        (1000, 700, 600),
        (1000, 300, 600),
        (1000, 700, 400),
        (1_000_000, 1000, 500_000),
        (1_000_000_000_000_000, 400_000_000_000_000, 1_000_000),
        (1_000_000_000_000_000, 20_000_000, 600_000_000),
    ];
    for (i, (nn, kk, n)) in cases.into_iter().enumerate() {
        let d = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        fit(
            &format!("hypergeometric {nn} {kk} {n}"),
            &d,
            1000 + i as u64,
            500_000,
        );
    }
}

#[test]
fn hypergeometric_fits_hrua_huge() {
    // A standard deviation of 16384: by values.
    let d = Hypergeometric::<f64>::new(P53, 1 << 30, 1 << 52).unwrap();
    let xs = draws(&d, 1100, 4_000_000);
    fit_values("hypergeometric 2^53 2^30 2^52", &d, &xs);
    moments_agree("hypergeometric 2^53 2^30 2^52", &d, &xs);
    // Standard deviations of 10⁷ and more, where a cdf of the type costs seconds: the
    // distribution is symmetric there (K = N/2) and normal to 10⁻⁷, and the fit is to that.
    for (i, (nn, kk, n)) in [
        (P53, 1u64 << 52, 1u64 << 52),
        (P53 - 2, (P53 - 2) / 2, (1 << 51) + 777),
    ]
    .into_iter()
    .enumerate()
    {
        let d = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        let name = format!("hypergeometric {nn} {kk} {n}");
        let xs = draws(&d, 1101 + i as u64, 4_000_000);
        // Centred in integers on ⌊Kn/N⌋, with the fraction of the mean left to the float.
        let whole = (kk as u128 * n as u128 / nn as u128) as i64;
        let centred: Vec<i64> = xs.iter().map(|x| x - whole).collect();
        fit_normal(&name, d.mean() - whole as f64, d.std_dev(), &centred, 64);
        moments_agree(&name, &d, &xs);
        assert!(d.skewness().abs() < 1e-6);
    }
}

#[test]
fn discrete_uniform_fits() {
    for (i, (a, b)) in [
        (1, 6),
        (-3, 3),
        (0, 1),
        (-1000, 1000),
        (0, 1 << 40),
        (i64::MIN, -5),
    ]
    .into_iter()
    .enumerate()
    {
        let d = DiscreteUniform::<f64>::new(a, b).unwrap();
        let xs = draws(&d, 1200 + i as u64, 4_000_000);
        assert!(xs.iter().all(|x| (a..=b).contains(x)));
        if b - a < 10_000 && a > i64::MIN {
            fit_values(&format!("uniform {a} {b}"), &d, &xs);
        } else {
            fit_bins(&format!("uniform {a} {b}"), &d, &xs, 64);
        }
        moments_agree(&format!("uniform {a} {b}"), &d, &xs);
    }
    // The whole range of an i64: its 64 highest-bit patterns are equally likely.
    let d = DiscreteUniform::<f64>::new(i64::MIN, i64::MAX).unwrap();
    let xs = draws(&d, 1210, 4_000_000);
    let mut counts = vec![0u64; 64];
    for x in &xs {
        counts[(*x as u64 >> 58) as usize] += 1;
    }
    if !cfg!(miri) {
        judge(
            "uniform over an i64",
            xs.len(),
            chi2(&counts, &[1.0 / 64.0; 64]),
        );
    }
    // A point draws nothing.
    let mut rng = Xoshiro256::new(1211);
    let fresh = rng.clone();
    assert_eq!(
        DiscreteUniform::<f64>::new(5, 5).unwrap().sample(&mut rng),
        5
    );
    assert_eq!(rng, fresh);
}

#[test]
fn categorical_fits() {
    let sets: Vec<Vec<f64>> = vec![
        vec![1.0, 2.0, 5.0],
        vec![1.0],
        vec![0.0, 3.0, 0.0, 1.0, 0.0],
        vec![0.1; 10],
        vec![1e-3, 1.0, 1e3],
        vec![1e300, 1e300, 2e300, 4e300],
        vec![1e-310, 3e-310],
        (0..100)
            .map(|k| (k % 7) as f64 + 0.25 * (k % 3) as f64)
            .collect(),
        (0..1000)
            .map(|k| 1.0 / ((k + 1) as f64 * (k + 1) as f64))
            .collect(),
        (0..5000).map(|k| ((k * 37) % 101) as f64).collect(),
    ];
    for (i, weights) in sets.iter().enumerate() {
        let c = Categorical::new(weights).unwrap();
        assert_eq!(c.len(), weights.len());
        // The probabilities from weights scaled by the largest, so that no sum overflows.
        let top = weights.iter().copied().fold(0.0, f64::max);
        let total: f64 = weights.iter().map(|w| w / top).sum();
        for (k, w) in weights.iter().enumerate() {
            let want = w / top / total;
            assert!((c.pmf(k) - want).abs() <= 1e-13 * want, "{i}: pmf({k})");
        }
        assert_eq!(c.pmf(weights.len()), 0.0);
        let mut rng = Xoshiro256::new(1300 + i as u64);
        let mut counts = vec![0u64; weights.len()];
        let n = count(1_000_000);
        for _ in 0..n {
            counts[c.sample(&mut rng)] += 1;
        }
        for (k, w) in weights.iter().enumerate() {
            assert!(
                *w > 0.0 || counts[k] == 0,
                "{i}: an index of no weight was drawn"
            );
        }
        if !cfg!(miri) {
            let probs: Vec<f64> = (0..weights.len()).map(|k| c.pmf(k)).collect();
            judge(&format!("categorical {i}"), n, chi2(&counts, &probs));
        }
    }
}

#[test]
fn categorical_refuses() {
    assert!(Categorical::<f64>::new(&[]).is_none());
    assert!(Categorical::new(&[0.0f64]).is_none());
    assert!(Categorical::new(&[0.0f64, 0.0, 0.0]).is_none());
    assert!(Categorical::new(&[1.0f64, -0.5]).is_none());
    assert!(Categorical::new(&[1.0f64, f64::NAN]).is_none());
    assert!(Categorical::new(&[1.0f64, f64::INFINITY]).is_none());
    assert!(Categorical::new(&[f64::MAX, f64::MAX]).is_none());
    assert!(Categorical::new(&[f32::MAX, f32::MAX]).is_some());
    assert!(Categorical::new(&[1.0f32, f32::NEG_INFINITY]).is_none());
    // −0 is a weight of 0.
    let c = Categorical::new(&[-0.0f64, 2.0]).unwrap();
    assert_eq!((c.pmf(0), c.pmf(1), c.len()), (0.0, 1.0, 2));
    assert_eq!(c.clone(), c);
    // The least weights.
    let tiny = Categorical::new(&[f64::from_bits(1), f64::from_bits(3)]).unwrap();
    assert_eq!((tiny.pmf(0), tiny.pmf(1)), (0.25, 0.75));
}

// ---------------------------------------------------------------------------------------------
// Plumbing
// ---------------------------------------------------------------------------------------------

#[test]
fn points_draw_nothing() {
    let mut rng = Xoshiro256::new(1400);
    let fresh = rng.clone();
    assert_eq!(Binomial::new(0, 0.5f64).unwrap().sample(&mut rng), 0);
    assert_eq!(Binomial::new(9, 0.0f64).unwrap().sample(&mut rng), 0);
    assert_eq!(Binomial::new(9, 1.0f64).unwrap().sample(&mut rng), 9);
    assert_eq!(
        Binomial::new(P53, 1.0f32).unwrap().sample(&mut rng),
        1 << 53
    );
    for (nn, kk, n, at) in [
        (10, 0, 5, 0),
        (10, 10, 5, 5),
        (10, 4, 10, 4),
        (10, 4, 0, 0),
        (0, 0, 0, 0),
    ] {
        let d = Hypergeometric::<f64>::new(nn, kk, n).unwrap();
        assert_eq!(d.sample(&mut rng), at);
    }
    assert_eq!(rng, fresh);
}

#[test]
fn draws_stay_in_the_support() {
    let n = count(20_000);
    for (nn, kk, m) in [
        (10u64, 7u64, 8u64),
        (10, 3, 9),
        (30, 29, 29),
        (9, 8, 2),
        (64, 33, 40),
    ] {
        let d = Hypergeometric::<f64>::new(nn, kk, m).unwrap();
        let (lo, hi) = ((m + kk).saturating_sub(nn) as i64, m.min(kk) as i64);
        let xs = draws(&d, nn, n);
        assert!(xs.iter().all(|x| (lo..=hi).contains(x)), "{nn} {kk} {m}");
        // Both ends are drawn where neither is rare.
        if !cfg!(miri) && nn <= 30 {
            assert!(xs.contains(&lo) && xs.contains(&hi), "{nn} {kk} {m}");
        }
    }
    for (trials, p) in [
        (3u64, 0.5f64),
        (25, 0.5),
        (25, 0.99),
        (P53, 1e-18),
        (P53, 1.0 - 1e-16),
    ] {
        let xs = draws(&Binomial::new(trials, p).unwrap(), trials, n);
        assert!(
            xs.iter().all(|x| (0..=trials as i64).contains(x)),
            "{trials} {p}"
        );
    }
    for mean in [1e-300, 1e-9, 5.0, 50.0, 1e10] {
        assert!(
            draws(&Poisson::new(mean).unwrap(), 9, n)
                .iter()
                .all(|x| *x >= 0)
        );
    }
}

#[test]
fn fill_is_repeated_sample_and_any_generator_serves() {
    let n = count(500);
    let b = Binomial::new(300, 0.4f64).unwrap();
    let mut filled = vec![0i64; n];
    b.fill(&mut Xoshiro256::new(1500), &mut filled);
    let mut rng = Xoshiro256::new(1500);
    let one_by_one: Vec<i64> = (0..n).map(|_| b.sample(&mut rng)).collect();
    assert_eq!(filled, one_by_one);

    // Through a reference, and from the other generators.
    fn mean_of<R: Rng>(mut rng: R, n: usize) -> f64 {
        let p = Poisson::new(20.0f64).unwrap();
        let by_ref: &mut R = &mut rng;
        (0..n).map(|_| p.sample(by_ref)).sum::<i64>() as f64 / n as f64
    }
    let tolerance = if cfg!(miri) { 2.0 } else { 0.5 };
    for mean in [
        mean_of(SplitMix64::new(1), n * 4),
        mean_of(Pcg64::new(1), n * 4),
        mean_of(Philox4x32::new(1), n * 4),
    ] {
        assert!((mean - 20.0).abs() < tolerance, "{mean}");
    }
    // The counts of a table of draws, as a map.
    let c = Categorical::new(&[1.0f64, 1.0]).unwrap();
    let mut rng = Pcg64::new(2);
    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    for _ in 0..n {
        *seen.entry(c.sample(&mut rng)).or_default() += 1;
    }
    assert_eq!(seen.keys().copied().collect::<Vec<_>>(), [0, 1]);
}

// ---------------------------------------------------------------------------------------------
// The negative binomial distribution: a Poisson variate of a gamma mean
// ---------------------------------------------------------------------------------------------

/// The cases of the negative binomial sampler: `r` below 1 (the gamma variate of a shape below
/// 1), from 1, means on both sides of 10 (inversion and PTRS), a huge mean and `p = 1`.
const NEGATIVE_BINOMIAL: [(f64, f64); 12] = [
    (0.05, 0.5),
    (0.5, 0.01),
    (0.75, 0.9),
    (1.0, 0.5),
    (2.5, 0.25),
    (3.0, 0.9),
    (40.0, 0.5),
    (1000.0, 0.02),
    (1e6, 0.5),
    (1e-3, 1e-9),
    (7.0, 1e-12),
    (4.0, 1.0),
];

#[test]
fn negative_binomial_fits() {
    for (i, (r, p)) in NEGATIVE_BINOMIAL.into_iter().enumerate() {
        let d = NegativeBinomial::new(r, p).unwrap();
        let name = format!("negative binomial {r} {p}");
        let xs = draws(&d, 900 + i as u64, 2_000_000);
        if d.std_dev() <= 2_000.0 {
            fit_values(&name, &d, &xs);
        } else {
            fit_bins(&name, &d, &xs, 64);
        }
        if r >= 0.5 {
            moments_agree(&name, &d, &xs);
        }
    }
}

/// The first draws of each case, the same on every platform: a sum of the draws times odd
/// weights, which a change of any one of them changes.
#[test]
fn negative_binomial_known_answers() {
    let mut got = Vec::new();
    for (i, (r, p)) in NEGATIVE_BINOMIAL.into_iter().enumerate() {
        let d = NegativeBinomial::new(r, p).unwrap();
        let mut rng = Xoshiro256::new(40 + i as u64);
        let mut digest = 0u64;
        for j in 0..256u64 {
            let k = d.sample(&mut rng) as u64;
            digest = digest.rotate_left(7) ^ k.wrapping_mul(2 * j + 1);
        }
        got.push((digest, rng.next_u64()));
        // The f32 parameters that are those f64s give the same draws.
        if (r as f32) as f64 == r && (p as f32) as f64 == p {
            let narrow = NegativeBinomial::new(r as f32, p as f32).unwrap();
            let mut a = Xoshiro256::new(7);
            let mut b = Xoshiro256::new(7);
            for _ in 0..16 {
                assert_eq!(narrow.sample(&mut a), d.sample(&mut b));
            }
        }
    }
    assert_eq!(got, NEGATIVE_BINOMIAL_ANSWERS, "{got:#x?}");
}

// Frozen from the first run; the other platforms and Miri must give the same.
const NEGATIVE_BINOMIAL_ANSWERS: [(u64, u64); 12] = [
    (0x2eca202ee14443f5, 0xf3507a91e0424ff6),
    (0x35cd329e480db4b3, 0xd8734045e62e6284),
    (0xe346cfc4186ed9f6, 0xed13530fced0a232),
    (0x57f990915fb2bd6c, 0xf7fa827ac8ed86f6),
    (0x2d4ddfaf80ae6081, 0xde3d357face97958),
    (0x192a6cb8ae7c4eb4, 0xdb3d68cc503c58b7),
    (0x0d6e575b54395977, 0xdc0c51739f5ded6e),
    (0x3146001b1578ac39, 0x0ac4e9ac31a638cc),
    (0xbaf126b7871981cc, 0xd50279ff6281d5f4),
    (0x6e94044d28000007, 0xfd03136d108fb0d5),
    (0x3b6698f034053446, 0x25a82cc35c5dd1bd),
    (0x0000000000000000, 0x5415cc1f22cb9d11),
];
