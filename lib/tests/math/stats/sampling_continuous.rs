//! The samplers of the continuous distributions.
//!
//! * The known answers of `data/sampling_continuous_kat.txt`: the first draws of fixed seeds as
//!   bits, digests of longer runs and the number of words taken, for every distribution in both
//!   float types. The file is made by `data/gen_d1.py`, a second implementation of the samplers
//!   in Python's floats, and the same bits are asked of every platform.
//! * Goodness of fit with fixed seeds: the Kolmogorov–Smirnov statistic against the
//!   distribution's own `cdf`, a χ² statistic on bins of equal probability from its `quantile`,
//!   the counts of the tails, and the sample's mean and variance against `Moments`.
//!
//! The thresholds of the second part are those a correct sampler passes with a probability of
//! `1 − 10⁻⁶` and more for each statistic: `√n·D < 2.7` (the Kolmogorov distribution's upper
//! tail there is `9.3·10⁻⁷`), a χ² upper tail above `10⁻⁶`, and counts and moments within 5
//! standard errors (`5.7·10⁻⁷`). The seeds are fixed, so the tests are deterministic.

use a::math::random::{Pcg64, Rng, SplitMix64, Xoshiro256};
use a::math::special::gamma;
use a::math::stats::{
    Beta, Cauchy, ChiSquared, Continuous, Exponential, FisherF, Gamma, Laplace, LogNormal,
    Logistic, Moments, Normal, Pareto, Real, Sample, StudentT, Weibull,
};

const KAT: &str = include_str!("data/sampling_continuous_kat.txt");

/// A generator that counts its words: the words given, then xoshiro256** of a seed.
struct Source {
    given: Vec<u64>,
    at: usize,
    rest: Xoshiro256,
    words: u64,
}

impl Source {
    fn seeded(seed: u64) -> Self {
        Self {
            given: Vec::new(),
            at: 0,
            rest: Xoshiro256::new(seed),
            words: 0,
        }
    }

    /// `xoshiro:<seed>` or `words:<hex>,…+<seed>`.
    fn parse(spec: &str) -> Self {
        if let Some(seed) = spec.strip_prefix("xoshiro:") {
            return Self::seeded(seed.parse().unwrap());
        }
        let (words, seed) = spec
            .strip_prefix("words:")
            .unwrap()
            .split_once('+')
            .unwrap();
        Self {
            given: words
                .split(',')
                .map(|w| u64::from_str_radix(w, 16).unwrap())
                .collect(),
            ..Self::seeded(seed.parse().unwrap())
        }
    }
}

impl Rng for Source {
    fn next_u64(&mut self) -> u64 {
        self.words += 1;
        if self.at < self.given.len() {
            self.at += 1;
            self.given[self.at - 1]
        } else {
            self.rest.next_u64()
        }
    }
}

/// The bits of a float.
trait Bits: Real {
    fn bits(self) -> u64;
}

impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

impl Bits for f32 {
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
}

/// The sampler of a distribution by its name in the data and its parameters.
fn sampler<T: Real + 'static>(name: &str, p: &[f64]) -> Box<dyn Fn(&mut Source) -> T> {
    let t = |i: usize| T::from_f64(p[i]);
    macro_rules! of {
        ($d:expr) => {{
            let d = $d.unwrap_or_else(|| panic!("{name} {p:?}"));
            Box::new(move |rng: &mut Source| d.sample(rng))
        }};
    }
    match name {
        "normal" => of!(Normal::new(t(0), t(1))),
        "exponential" => of!(Exponential::new(t(0))),
        "gamma" => of!(Gamma::new(t(0), t(1))),
        "gamma_scale" => of!(Gamma::with_scale(t(0), t(1))),
        "chi_squared" => of!(ChiSquared::new(t(0))),
        "beta" => of!(Beta::new(t(0), t(1))),
        "student_t" => of!(StudentT::new(t(0))),
        "fisher_f" => of!(FisherF::new(t(0), t(1))),
        "lognormal" => of!(LogNormal::new(t(0), t(1))),
        "cauchy" => of!(Cauchy::new(t(0), t(1))),
        "logistic" => of!(Logistic::new(t(0), t(1))),
        "laplace" => of!(Laplace::new(t(0), t(1))),
        "pareto" => of!(Pareto::new(t(0), t(1))),
        "weibull" => of!(Weibull::new(t(0), t(1))),
        _ => panic!("no distribution {name}"),
    }
}

/// `n` draws: their bits, their digest and the words taken.
fn run<T: Bits + 'static>(name: &str, p: &[f64], spec: &str, n: usize) -> (Vec<u64>, u64, u64) {
    let draw = sampler::<T>(name, p);
    let mut rng = Source::parse(spec);
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    let mut all = Vec::with_capacity(n.min(64));
    for i in 0..n {
        let b = draw(&mut rng).bits();
        digest = (digest ^ b).wrapping_mul(0x0100_0000_01b3);
        if i < 64 {
            all.push(b);
        }
    }
    (all, digest, rng.words)
}

fn hex(list: &str) -> Vec<u64> {
    list.split_whitespace()
        .map(|w| u64::from_str_radix(w, 16).unwrap())
        .collect()
}

/// The lines of the data of the kinds given, parsed: the kind, the distribution, its
/// parameters, the generator, the number of draws and the answers.
fn kat_lines<'a>(
    kinds: &'a [&str],
) -> impl Iterator<Item = (&'a str, &'a str, Vec<f64>, &'a str, usize, &'a str)> {
    KAT.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(move |l| {
            let (head, answers) = l.split_once(" : ").unwrap();
            let h: Vec<&str> = head.split_whitespace().collect();
            assert_eq!(h.len(), 5, "{l}");
            if !kinds.contains(&h[0]) {
                return None;
            }
            let params = h[2].split(',').map(|p| p.parse().unwrap()).collect();
            Some((h[0], h[1], params, h[3], h[4].parse().unwrap(), answers))
        })
}

#[test]
fn first_draws_are_the_known_answers() {
    let mut lines = 0;
    for (kind, name, p, spec, n, answers) in kat_lines(&["kat", "kat64"]) {
        let parts: Vec<&str> = answers.split(" | ").collect();
        assert_eq!(parts.len(), 3);
        let words: u64 = parts[2].trim().parse().unwrap();
        let (got, _, used) = run::<f64>(name, &p, spec, n);
        assert_eq!(got, hex(parts[0]), "{name} {p:?} {spec} f64");
        assert_eq!(used, words, "{name} {p:?} {spec}: the words taken");
        if kind == "kat" {
            let (got, _, used) = run::<f32>(name, &p, spec, n);
            assert_eq!(got, hex(parts[1]), "{name} {p:?} {spec} f32");
            assert_eq!(used, words, "{name} {p:?} {spec}: the words taken, f32");
        }
        lines += 1;
    }
    assert!(lines > 150, "{lines} lines");
}

#[test]
fn long_runs_have_the_known_digests() {
    let mut lines = 0;
    for (kind, name, p, spec, n, answers) in kat_lines(&["digest", "digest64"]) {
        // Under Miri the short runs only.
        if cfg!(miri) && n > 250 {
            continue;
        }
        let parts: Vec<&str> = answers.split_whitespace().collect();
        assert_eq!(parts.len(), 3);
        let words: u64 = parts[2].parse().unwrap();
        let (_, digest, used) = run::<f64>(name, &p, spec, n);
        assert_eq!(
            digest,
            u64::from_str_radix(parts[0], 16).unwrap(),
            "{name} {p:?} {n} f64"
        );
        assert_eq!(used, words, "{name} {p:?} {n}: the words taken");
        if kind == "digest" {
            let (_, digest, used) = run::<f32>(name, &p, spec, n);
            assert_eq!(
                digest,
                u64::from_str_radix(parts[1], 16).unwrap(),
                "{name} {p:?} {n} f32"
            );
            assert_eq!(used, words);
        }
        lines += 1;
    }
    assert!(lines > if cfg!(miri) { 80 } else { 140 }, "{lines} lines");
}

#[test]
fn fill_is_the_draws_in_order() {
    let d = Gamma::new(0.5f64, 2.0).unwrap();
    let mut filled = [0.0f64; 40];
    d.fill(&mut Xoshiro256::new(11), &mut filled);
    let mut rng = Xoshiro256::new(11);
    for v in filled {
        assert_eq!(v.to_bits(), d.sample(&mut rng).to_bits());
    }
    let n = Normal::new(1.0f32, 2.0).unwrap();
    let mut filled = [0.0f32; 40];
    n.fill(&mut Pcg64::new(11), &mut filled);
    let mut rng = Pcg64::new(11);
    for v in filled {
        assert_eq!(v.to_bits(), n.sample(&mut rng).to_bits());
    }
}

#[test]
fn any_generator_and_an_unsized_one() {
    // Through a trait object, the same stream as through the type.
    let d = StudentT::new(4.0f64).unwrap();
    let mut direct = SplitMix64::new(5);
    let mut boxed: Box<dyn Rng> = Box::new(SplitMix64::new(5));
    for _ in 0..50 {
        assert_eq!(
            d.sample(&mut direct).to_bits(),
            d.sample(&mut *boxed).to_bits()
        );
    }
    // A generator that gives its own `f64` and `open_f64`: the samplers take words only.
    struct Odd(Xoshiro256);
    impl Rng for Odd {
        fn next_u64(&mut self) -> u64 {
            self.0.next_u64()
        }
        fn f64(&mut self) -> f64 {
            0.25
        }
        fn open_f64(&mut self) -> f64 {
            0.75
        }
    }
    let g = Gamma::new(0.3f64, 1.0).unwrap();
    let l = Logistic::new(0.0f64, 1.0).unwrap();
    let (mut a, mut b) = (Odd(Xoshiro256::new(8)), Xoshiro256::new(8));
    for _ in 0..200 {
        assert_eq!(g.sample(&mut a).to_bits(), g.sample(&mut b).to_bits());
        assert_eq!(l.sample(&mut a).to_bits(), l.sample(&mut b).to_bits());
    }
}

/// The draws of an `f32` distribution are those of the `f64` one of the same parameters,
/// rounded once.
#[test]
fn an_f32_draw_is_the_f64_draw_rounded() {
    let n = if cfg!(miri) { 60 } else { 3_000 };
    let cases: [(&str, &[f64]); 16] = [
        ("normal", &[1.5, 0.25]),
        ("exponential", &[3.0]),
        ("gamma", &[2.5, 4.0]),
        ("gamma", &[0.125, 0.5]),
        ("gamma_scale", &[0.0078125, 8.0]),
        ("chi_squared", &[0.5]),
        ("beta", &[0.5, 0.25]),
        ("beta", &[3.0, 2.0]),
        ("student_t", &[0.75]),
        ("fisher_f", &[0.5, 3.0]),
        ("lognormal", &[0.5, 40.0]),
        ("cauchy", &[0.0, 1.0]),
        ("logistic", &[-1.0, 2.0]),
        ("laplace", &[-1.0, 2.0]),
        ("pareto", &[1.0, 0.0625]),
        ("weibull", &[0.0625, 1.0]),
    ];
    for (name, p) in cases {
        let wide = sampler::<f64>(name, p);
        let narrow = sampler::<f32>(name, p);
        let (mut a, mut b) = (Source::seeded(21), Source::seeded(21));
        for _ in 0..n {
            let (x, y) = (wide(&mut a), narrow(&mut b));
            assert_eq!((x as f32).to_bits(), y.to_bits(), "{name} {p:?}: {x} {y}");
            assert!(!x.is_nan());
        }
        assert_eq!(a.words, b.words);
    }
}

/// No draw is NaN and every draw is in the support, whatever the parameters.
#[test]
fn draws_are_in_the_support_at_any_parameters() {
    let n = if cfg!(miri) { 12 } else { 400 };
    let ends = [
        5e-324_f64, 1e-310, 1e-300, 1e-100, 1e-20, 1e-5, 0.1, 0.999, 1.0, 1.5, 30.0, 1e5, 1e15,
        1e100, 1e300, 1.7e308,
    ];
    let mut rng = Source::seeded(77);
    for &a in &ends {
        let e = Exponential::new(a).unwrap().sample(&mut rng);
        assert!(e >= 0.0, "exponential {a}: {e}");
        let c = ChiSquared::new(a).unwrap();
        let t = StudentT::new(a).unwrap();
        for _ in 0..n {
            let x = c.sample(&mut rng);
            assert!(x >= 0.0, "chi squared {a}: {x}");
            let x = t.sample(&mut rng);
            assert!(!x.is_nan(), "t {a}");
        }
        for &b in &ends {
            let g = Gamma::new(a, b).unwrap();
            let s = Gamma::with_scale(a, b).unwrap();
            let beta = Beta::new(a, b).unwrap();
            let f = FisherF::new(a, b).unwrap();
            let p = Pareto::new(a, b).unwrap();
            let w = Weibull::new(a, b).unwrap();
            let ln = LogNormal::new(if a > 1e300 { -a } else { a }, b).unwrap();
            let nm = Normal::new(-a, b).unwrap();
            let ca = Cauchy::new(a, b).unwrap();
            let lo = Logistic::new(-a, b).unwrap();
            let la = Laplace::new(a, b).unwrap();
            for _ in 0..n.min(40) {
                let x = g.sample(&mut rng);
                assert!(x >= 0.0, "gamma {a} {b}: {x}");
                let x = s.sample(&mut rng);
                assert!(x >= 0.0, "gamma by scale {a} {b}: {x}");
                let x = beta.sample(&mut rng);
                assert!((0.0..=1.0).contains(&x), "beta {a} {b}: {x}");
                let x = f.sample(&mut rng);
                assert!(x >= 0.0, "F {a} {b}: {x}");
                let x = p.sample(&mut rng);
                assert!(x >= a, "Pareto {a} {b}: {x}");
                let x = w.sample(&mut rng);
                assert!(x >= 0.0, "Weibull {a} {b}: {x}");
                let x = ln.sample(&mut rng);
                assert!(x >= 0.0, "log-normal {a} {b}: {x}");
                for x in [
                    nm.sample(&mut rng),
                    ca.sample(&mut rng),
                    lo.sample(&mut rng),
                    la.sample(&mut rng),
                ] {
                    assert!(!x.is_nan(), "{a} {b}");
                }
            }
        }
    }
}

/// The draws that are positive and finite at ordinary parameters, and the ends that no `f64`
/// draw reaches.
#[test]
fn ordinary_draws_are_inside_the_support() {
    let n = if cfg!(miri) { 100 } else { 20_000 };
    let mut rng = Source::seeded(31);
    let e = Exponential::new(2.0f64).unwrap();
    let g = Gamma::new(0.75f64, 1.0).unwrap();
    let b = Beta::new(0.75f64, 2.0).unwrap();
    let p = Pareto::new(2.0f64, 3.0).unwrap();
    let w = Weibull::new(1.5f64, 2.0).unwrap();
    let l = LogNormal::new(0.0f64, 1.0).unwrap();
    let c = Cauchy::<f64>::standard();
    let z = Normal::<f64>::standard();
    for _ in 0..n {
        for x in [e.sample(&mut rng), g.sample(&mut rng), w.sample(&mut rng)] {
            assert!(x > 0.0 && x.is_finite());
        }
        let x = b.sample(&mut rng);
        assert!(x > 0.0 && x < 1.0);
        let x = p.sample(&mut rng);
        assert!(x >= 2.0 && x.is_finite());
        let x = l.sample(&mut rng);
        assert!(x > 0.0 && x.is_finite());
        assert!(c.sample(&mut rng).is_finite());
        let x = z.sample(&mut rng);
        assert!(x != 0.0 && x.abs() < 40.0);
    }
}

// ------------------------------------------------------------------------------------------
// Goodness of fit.
// ------------------------------------------------------------------------------------------

/// The upper tail of Kolmogorov's distribution at `k = √n·D`.
fn kolmogorov_sf(k: f64) -> f64 {
    if k < 0.3 {
        return 1.0;
    }
    let mut sum = 0.0;
    for j in 1..=100 {
        let term = (-2.0 * (j * j) as f64 * k * k).exp();
        sum += if j % 2 == 1 { term } else { -term };
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// `√n·D` of a sample against a distribution function, `D` the Kolmogorov–Smirnov statistic.
fn ks_statistic(sample: &mut [f64], cdf: impl Fn(f64) -> f64) -> f64 {
    sample.sort_unstable_by(f64::total_cmp);
    let n = sample.len() as f64;
    let mut d = 0.0f64;
    for (i, &x) in sample.iter().enumerate() {
        let f = cdf(x);
        d = d.max(f - i as f64 / n).max((i + 1) as f64 / n - f);
    }
    d * n.sqrt()
}

/// What a sample showed.
#[derive(Debug)]
struct Fit {
    /// `√m·D` of the first `m` draws, each against the distribution function.
    ks: f64,
    /// `√n·D` of all `n` draws at the ends of the bins.
    ks_bins: f64,
    /// The χ² statistic of the bins and its upper tail.
    chi2: f64,
    chi2_p: f64,
    /// The largest deviation of a tail's count, in standard errors.
    tails: f64,
    /// The deviations of the mean and of the variance, in standard errors (0 where the moment
    /// that measures them does not exist).
    mean: f64,
    variance: f64,
}

/// The size of a test: all the draws, those of the full Kolmogorov–Smirnov statistic, the bins.
#[derive(Clone, Copy)]
struct Size {
    n: usize,
    ks: usize,
    bins: usize,
}

const BIG: Size = Size {
    n: 10_000_000,
    ks: 200_000,
    bins: 1_000,
};
const MID: Size = Size {
    n: 1_000_000,
    ks: 50_000,
    bins: 500,
};
const SMALL: Size = Size {
    n: 400_000,
    ks: 20_000,
    bins: 200,
};

/// Draws `size.n` variates and measures them against the distribution's own functions; `cuts`
/// are arguments more whose tails are counted.
fn fit<T, D>(name: &str, d: &D, seed: u64, size: Size, cuts: &[f64]) -> Fit
where
    T: Real,
    D: Continuous<T> + Moments<T> + Sample<Value = T>,
{
    let Size { n, ks, bins } = size;
    let cdf = |x: f64| d.cdf(T::from_f64(x)).to_f64();
    let sf = |x: f64| d.sf(T::from_f64(x)).to_f64();
    // The ends of the bins of equal probability, and what the distribution has below each.
    // Ends that the rounding of the quantile brings together (beside an end of the support
    // that the density crowds) are merged, so that no bin has less than half its share.
    let share = 0.5 / bins as f64;
    let (mut edges, mut below): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for i in 1..bins {
        let e = d.quantile(T::from_f64(i as f64 / bins as f64)).to_f64();
        let upto = cdf(e);
        if upto - below.last().copied().unwrap_or(0.0) >= share && 1.0 - upto >= share {
            edges.push(e);
            below.push(upto);
        }
    }
    assert!(edges.len() >= bins / 2, "{name}: {} bins", edges.len() + 1);
    // The tails: below and above the quantiles of small probabilities, and beyond the cuts.
    let mut lower: Vec<(f64, f64)> = Vec::new();
    let mut upper: Vec<(f64, f64)> = Vec::new();
    for p in [1e-2, 1e-3, 1e-4, 1e-5] {
        if n as f64 * p < 50.0 {
            continue;
        }
        let x = d.quantile(T::from_f64(p)).to_f64();
        lower.push((x, cdf(x)));
        let x = d.isf(T::from_f64(p)).to_f64();
        upper.push((x, sf(x)));
    }
    for &x in cuts {
        lower.push((x, cdf(x)));
        upper.push((x, sf(x)));
    }
    let mut lower_counts = vec![0u64; lower.len()];
    let mut upper_counts = vec![0u64; upper.len()];

    let started = std::time::Instant::now();
    let mut rng = Xoshiro256::new(seed);
    let mut counts = vec![0u64; edges.len() + 1];
    let mut head = Vec::with_capacity(ks);
    let (mut sum, mut sum2) = (0.0f64, 0.0f64);
    let centre = d.mean().to_f64();
    let centre = if centre.is_finite() { centre } else { 0.0 };
    for i in 0..n {
        let x = d.sample(&mut rng).to_f64();
        assert!(!x.is_nan(), "{name}: NaN");
        if i < ks {
            head.push(x);
        }
        counts[edges.partition_point(|&e| e < x)] += 1;
        for (c, (at, _)) in lower_counts.iter_mut().zip(&lower) {
            *c += (x <= *at) as u64;
        }
        for (c, (at, _)) in upper_counts.iter_mut().zip(&upper) {
            *c += (x > *at) as u64;
        }
        let y = x - centre;
        sum += y;
        sum2 += y * y;
    }
    let nf = n as f64;

    let ks_head = ks_statistic(&mut head, cdf);
    let (mut chi2, mut seen, mut last, mut ks_bins) = (0.0f64, 0u64, 0.0f64, 0.0f64);
    for (i, &c) in counts.iter().enumerate() {
        let upto = if i < below.len() { below[i] } else { 1.0 };
        let expected = nf * (upto - last);
        assert!(expected > 20.0, "{name}: a bin of {expected}");
        chi2 += (c as f64 - expected) * (c as f64 - expected) / expected;
        seen += c;
        ks_bins = ks_bins.max((seen as f64 / nf - upto).abs());
        last = upto;
    }
    let ks_bins = ks_bins * nf.sqrt();
    let chi2_p = ChiSquared::new(edges.len() as f64).unwrap().sf(chi2);

    let mut tails = 0.0f64;
    for (c, (at, p)) in lower_counts
        .iter()
        .zip(&lower)
        .chain(upper_counts.iter().zip(&upper))
    {
        if nf * p < 20.0 || *p > 0.5 {
            continue;
        }
        let z = (*c as f64 - nf * p) / (nf * p * (1.0 - p)).sqrt();
        assert!(
            z.abs() < 5.0,
            "{name}: {c} draws beyond {at}, expected {}",
            nf * p
        );
        tails = tails.max(z.abs());
    }

    // The mean within 5 standard errors where the variance is finite, the variance where the
    // fourth moment is.
    let (mu, var, kurt) = (
        d.mean().to_f64(),
        d.variance().to_f64(),
        d.kurtosis().to_f64(),
    );
    let (mut mean_z, mut var_z) = (0.0, 0.0);
    if mu.is_finite() && var.is_finite() {
        let m = sum / nf;
        mean_z = m / (var / nf).sqrt();
        assert!(mean_z.abs() < 5.0, "{name}: the mean {} of {mu}", m + mu);
        if kurt.is_finite() {
            let v = sum2 / nf - m * m;
            var_z = (v - var) / (var * ((kurt + 2.0) / nf).sqrt());
            assert!(var_z.abs() < 5.0, "{name}: the variance {v} of {var}");
        }
    }

    let out = Fit {
        ks: ks_head,
        ks_bins,
        chi2,
        chi2_p,
        tails,
        mean: mean_z,
        variance: var_z,
    };
    println!(
        "{name}: n = {n}: KS {:.3} (p {:.3}) on {ks}, KS at {} bin ends {:.3} (p {:.3}), \
         chi2 {:.1} (p {:.4}), tails {:.2} se, mean {:+.2} se, variance {:+.2} se [{:.1} s]",
        out.ks,
        kolmogorov_sf(out.ks),
        edges.len(),
        out.ks_bins,
        kolmogorov_sf(out.ks_bins),
        out.chi2,
        out.chi2_p,
        out.tails,
        out.mean,
        out.variance,
        started.elapsed().as_secs_f64()
    );
    assert!(out.ks < 2.7, "{name}: KS {}", out.ks);
    assert!(out.ks_bins < 2.7, "{name}: KS at the bins {}", out.ks_bins);
    assert!(
        out.chi2_p > 1e-6,
        "{name}: chi2 {} p {}",
        out.chi2,
        out.chi2_p
    );
    out
}

/// Both float types of a distribution: the `f64` one at `size`, the `f32` one at `SMALL`.
macro_rules! fit_both {
    ($name:expr, $ty:ident :: $new:ident ( $($p:expr),* ), $seed:expr, $size:expr, $cuts:expr) => {{
        let params = [$($p as f64),*];
        fit::<f64, _>(
            &format!("{} {:?} f64", $name, params),
            &$ty::$new($($p as f64),*).unwrap(),
            $seed,
            $size,
            $cuts,
        );
        fit::<f32, _>(
            &format!("{} {:?} f32", $name, params),
            &$ty::$new($($p as f32),*).unwrap(),
            $seed + 1,
            SMALL,
            $cuts,
        );
    }};
}

/// Where the tails of the ziggurats begin (`r` of the tables).
const NORMAL_R: f64 = 3.654_152_885_361_009;
const EXPONENTIAL_R: f64 = 7.697_117_470_131_05;

#[test]
#[cfg_attr(miri, ignore)]
fn normal_fits() {
    // The tail of the ziggurat begins at r: the counts beyond ±r, and beyond 5.
    let z = Normal::<f64>::standard();
    let f = fit::<f64, _>(
        "normal [0, 1] f64",
        &z,
        101,
        BIG,
        &[-NORMAL_R, NORMAL_R, -5.0, 4.5],
    );
    assert!(f.tails < 5.0);
    fit_both!("normal", Normal::new(100.0, 15.0), 102, MID, &[]);
    fit::<f32, _>(
        "normal [0, 1] f32",
        &Normal::<f32>::standard(),
        103,
        MID,
        &[-NORMAL_R, NORMAL_R],
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn exponential_fits() {
    let e = Exponential::new(1.0f64).unwrap();
    // The tail of the ziggurat begins at r, and is itself again from 2r.
    fit::<f64, _>(
        "exponential [1] f64",
        &e,
        111,
        BIG,
        &[EXPONENTIAL_R, 2.0 * EXPONENTIAL_R - 3.0, 1e-3],
    );
    fit_both!(
        "exponential",
        Exponential::new(0.75),
        112,
        MID,
        &[EXPONENTIAL_R / 0.75]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn gamma_fits() {
    fit_both!("gamma", Gamma::new(2.5, 4.0), 121, BIG, &[]);
    fit_both!("gamma", Gamma::new(1.0, 1.0), 122, MID, &[]);
    fit_both!("gamma", Gamma::with_scale(1000.0, 0.5), 123, MID, &[]);
    fit::<f64, _>(
        "gamma [1e12, 1] f64",
        &Gamma::new(1e12f64, 1.0).unwrap(),
        124,
        SMALL,
        &[],
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn gamma_of_a_small_shape_fits() {
    fit_both!("gamma", Gamma::new(0.5, 1.0), 131, BIG, &[]);
    fit_both!("gamma", Gamma::with_scale(0.125, 3.0), 132, MID, &[]);
    fit::<f64, _>(
        "gamma [0.03125, 0.5] f64",
        &Gamma::new(0.03125f64, 0.5).unwrap(),
        133,
        MID,
        &[],
    );
}

/// A shape so small that a part of the draws is below the least positive float: that part is 0,
/// as often as the distribution says, and the rest fits.
#[test]
#[cfg_attr(miri, ignore)]
fn gamma_of_a_tiny_shape_underflows_as_often_as_it_should() {
    let n = 400_000;
    for (shape, scale, seed) in [
        (1e-3f64, 1.0f64, 141u64),
        (1e-4, 1.0, 142),
        (2e-3, 1e-200, 143),
    ] {
        let d = Gamma::with_scale(shape, scale).unwrap();
        // A draw is 0 where the variate is below 2⁻¹⁰⁷⁵: the lower tail there is
        // (2⁻¹⁰⁷⁵/scale)^shape / Γ(shape + 1), the next term of its series beyond the precision.
        let p0 =
            (shape * (-1075.0 * std::f64::consts::LN_2 - scale.ln())).exp() / gamma(shape + 1.0);
        let mut rng = Xoshiro256::new(seed);
        let mut zeros = 0u64;
        let mut rest = Vec::new();
        for _ in 0..n {
            let x = d.sample(&mut rng);
            assert!(x >= 0.0);
            if x == 0.0 {
                zeros += 1;
            } else {
                rest.push(x);
            }
        }
        let z = (zeros as f64 - n as f64 * p0) / (n as f64 * p0 * (1.0 - p0)).sqrt();
        println!(
            "gamma [{shape}, scale {scale}]: {zeros} zeros of {n}, expected {:.1}: {z:+.2} se",
            n as f64 * p0
        );
        assert!(z.abs() < 5.0);
        // The draws that are not 0, against the distribution above the least positive float.
        let floor = d.cdf(5e-324);
        rest.truncate(50_000);
        let k = ks_statistic(&mut rest, |x| (d.cdf(x) - floor) / (1.0 - floor));
        println!("  KS of the rest: {k:.3}");
        // The rounding to the subnormal grid at the low end moves the statistic a little.
        assert!(k < 2.7);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn chi_squared_fits() {
    fit_both!("chi squared", ChiSquared::new(3.0), 151, BIG, &[]);
    fit_both!("chi squared", ChiSquared::new(1.0), 152, MID, &[]);
    fit_both!("chi squared", ChiSquared::new(0.125), 153, MID, &[]);
    fit_both!("chi squared", ChiSquared::new(50.0), 154, MID, &[]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn beta_fits() {
    fit_both!("beta", Beta::new(2.0, 3.0), 161, BIG, &[]);
    fit_both!("beta", Beta::new(1.0, 1.0), 162, MID, &[]);
    fit_both!("beta", Beta::new(300.0, 500.0), 163, MID, &[]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn beta_of_small_shapes_fits() {
    fit_both!("beta", Beta::new(0.5, 0.5), 171, BIG, &[]);
    fit_both!("beta", Beta::new(0.25, 4.0), 172, MID, &[]);
    fit_both!("beta", Beta::new(7.0, 0.5), 173, MID, &[]);
}

/// A second shape so small that a part of the draws is within half a unit in the last place of
/// 1: that part is 1, as often as the distribution says (its upper tail beside 1 is as the
/// power `b` of the distance).
#[test]
#[cfg_attr(miri, ignore)]
fn beta_rounds_to_one_as_often_as_it_should() {
    let n = 400_000;
    for (a, b, seed) in [
        (7.0f64, 0.125f64, 175u64),
        (0.05, 0.02, 176),
        (2.0, 0.25, 177),
    ] {
        let d = Beta::new(a, b).unwrap();
        let p = d.sf(1.0 - f64::EPSILON / 2.0) * 0.5f64.powf(b);
        let mut rng = Xoshiro256::new(seed);
        let ones = (0..n).filter(|_| d.sample(&mut rng) == 1.0).count();
        let z = (ones as f64 - n as f64 * p) / (n as f64 * p * (1.0 - p)).sqrt();
        println!(
            "beta [{a}, {b}]: {ones} of {n} are 1, expected {:.1}: {z:+.2} se",
            n as f64 * p
        );
        assert!(z.abs() < 5.0);
    }
}

/// Two shapes so small that the gamma variates of both underflow: a draw is 0 or 1, and 1 with
/// the probability `a/(a + b)`.
#[test]
#[cfg_attr(miri, ignore)]
fn beta_of_tiny_shapes_is_a_coin() {
    let n = 200_000;
    for (a, b, seed) in [
        (1e-310f64, 3e-310f64, 181u64),
        (5e-324, 5e-324, 182),
        (2e-40, 1e-40, 183),
        (1e-6, 1e-6, 184),
        (1e-300, 1e-310, 185),
    ] {
        let d = Beta::new(a, b).unwrap();
        let mut rng = Xoshiro256::new(seed);
        let (mut ones, mut inside) = (0u64, 0u64);
        for _ in 0..n {
            let x = d.sample(&mut rng);
            assert!((0.0..=1.0).contains(&x), "beta {a} {b}: {x}");
            ones += (x > 0.5) as u64;
            inside += (x > 0.0 && x < 1.0) as u64;
        }
        let p = a / (a + b);
        let z = (ones as f64 - n as f64 * p) / (n as f64 * p * (1.0 - p)).sqrt();
        println!(
            "beta [{a}, {b}]: {ones} of {n} above 1/2, expected {:.0}: {z:+.2} se; {inside} inside",
            n as f64 * p
        );
        assert!(z.abs() < 5.0 || (p * n as f64) < 5.0 && ones < 30);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn student_t_fits() {
    fit_both!("t", StudentT::new(3.0), 191, BIG, &[]);
    fit_both!("t", StudentT::new(1.0), 192, MID, &[]);
    fit_both!("t", StudentT::new(0.5), 193, MID, &[]);
    fit_both!("t", StudentT::new(30.0), 194, MID, &[]);
    fit_both!("t", StudentT::new(2.0), 195, SMALL, &[]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn fisher_f_fits() {
    fit_both!("F", FisherF::new(5.0, 2.0), 201, BIG, &[]);
    fit_both!("F", FisherF::new(0.5, 7.0), 202, MID, &[]);
    fit_both!("F", FisherF::new(12.0, 0.25), 203, MID, &[]);
    fit_both!("F", FisherF::new(40.0, 60.0), 204, MID, &[]);
    fit_both!("F", FisherF::new(1.0, 1.0), 205, SMALL, &[]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn lognormal_and_cauchy_fit() {
    fit_both!("log-normal", LogNormal::new(0.5, 0.75), 211, BIG, &[]);
    fit_both!("log-normal", LogNormal::new(-3.0, 4.0), 212, SMALL, &[]);
    fit_both!("Cauchy", Cauchy::new(3.0, 2.0), 213, BIG, &[1e4, -1e4]);
    fit_both!("Cauchy", Cauchy::new(0.0, 1.0), 214, MID, &[]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn logistic_and_laplace_fit() {
    fit_both!("logistic", Logistic::new(1.0, 2.0), 221, BIG, &[]);
    fit_both!(
        "logistic",
        Logistic::new(0.0, 1.0),
        222,
        MID,
        &[-14.0, 14.0]
    );
    fit_both!("Laplace", Laplace::new(1.0, 2.0), 223, BIG, &[]);
    // Both tails are the exponential ziggurat's.
    fit_both!(
        "Laplace",
        Laplace::new(0.0, 1.0),
        224,
        MID,
        &[-EXPONENTIAL_R, EXPONENTIAL_R]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pareto_and_weibull_fit() {
    fit_both!("Pareto", Pareto::new(1.0, 3.0), 231, BIG, &[]);
    fit_both!("Pareto", Pareto::new(2.5, 0.5), 232, MID, &[1e12]);
    fit_both!("Pareto", Pareto::new(1.0, 50.0), 233, SMALL, &[]);
    fit_both!("Weibull", Weibull::new(2.0, 3.0), 234, BIG, &[]);
    fit_both!("Weibull", Weibull::new(0.5, 1.0), 235, MID, &[]);
    fit_both!("Weibull", Weibull::new(20.0, 0.1), 236, SMALL, &[]);
}

/// The words a draw takes on average (printed for the documentation), within their bounds.
#[test]
#[cfg_attr(miri, ignore)]
fn words_per_draw() {
    let n = 200_000;
    let cases: [(&str, &[f64], f64, f64); 15] = [
        ("normal", &[0.0, 1.0], 1.0, 1.05),
        ("exponential", &[1.0], 1.0, 1.05),
        ("gamma", &[1.0, 1.0], 2.0, 2.3),
        ("gamma", &[2.5, 1.0], 2.0, 2.2),
        ("gamma", &[100.0, 1.0], 2.0, 2.1),
        ("gamma", &[0.5, 1.0], 3.0, 3.3),
        ("chi_squared", &[3.0], 2.0, 2.3),
        ("beta", &[2.0, 3.0], 4.0, 4.4),
        ("beta", &[0.5, 0.5], 6.0, 6.6),
        ("student_t", &[3.0], 3.0, 3.3),
        ("fisher_f", &[5.0, 2.0], 4.0, 4.5),
        ("lognormal", &[0.0, 1.0], 1.0, 1.05),
        ("cauchy", &[0.0, 1.0], 2.0, 2.1),
        ("laplace", &[0.0, 1.0], 1.0, 1.05),
        ("pareto", &[1.0, 3.0], 1.0, 1.05),
    ];
    for (name, p, low, high) in cases {
        let draw = sampler::<f64>(name, p);
        let mut rng = Source::seeded(9);
        for _ in 0..n {
            draw(&mut rng);
        }
        let mean = rng.words as f64 / n as f64;
        println!("{name} {p:?}: {mean:.4} words a draw");
        assert!(mean >= low && mean < high, "{name} {p:?}: {mean}");
    }
    // Exactly one word for the logistic distribution.
    let draw = sampler::<f64>("logistic", &[0.0, 1.0]);
    let mut rng = Source::seeded(9);
    for _ in 0..1000 {
        draw(&mut rng);
    }
    assert_eq!(rng.words, 1000);
}
