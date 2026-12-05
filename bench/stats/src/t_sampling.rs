//! Group `sampling`: `Sample::fill` of every distribution, in ns per draw of a batch of 16,384.
//!
//! Ours draws from `Xoshiro256`; rand_distr from rand_xoshiro's `Xoshiro256StarStar` and
//! Boost.Random from its `xoshiro256mm` (the same generator), GSL from its mt19937 and NumPy
//! from its PCG64. The streams differ, so the values are not compared draw by draw: the mean of
//! each implementation's last batch (the median for a distribution without a mean) must be
//! within eight standard errors of ours, which catches a reference set up with other parameters.
use crate::{BATCH, Check, Dist, Run, STREAM_NOTE, Task, TaskDef};
use a::math::random::Xoshiro256;
use a::math::stats as s;
use a::math::stats::Sample;
use rand::SeedableRng;
use rand::distr::Distribution;
use rand_xoshiro::Xoshiro256StarStar;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

const SEED: u64 = 0x5eed_5a57;

#[derive(Clone, Copy, PartialEq)]
enum Stat {
    Mean,
    Median,
}

fn stat_of(v: &mut [f64], st: Stat) -> f64 {
    match st {
        Stat::Mean => v.iter().sum::<f64>() / v.len() as f64,
        Stat::Median => {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        }
    }
}

/// Eight standard errors of the statistic of a batch of ours.
fn tolerance(v: &mut [f64], st: Stat) -> f64 {
    let n = v.len() as f64;
    let sd = match st {
        Stat::Mean => {
            let m = v.iter().sum::<f64>() / n;
            (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt()
        }
        Stat::Median => {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            1.2533 * (v[v.len() * 3 / 4] - v[v.len() / 4]) / 1.349
        }
    };
    8.0 * sd / n.sqrt() + 1e-12
}

/// A sampler's run: `fill` of a batch timed, the batch's statistic computed after the clock.
fn sampler<V: Copy + Default + 'static>(
    stat: Stat,
    conv: fn(V) -> f64,
    mut fill: impl FnMut(&mut [V]) + 'static,
) -> Run {
    let mut buf = vec![V::default(); BATCH];
    let mut scratch = vec![0.0; BATCH];
    Box::new(move |k| {
        let t0 = Instant::now();
        for _ in 0..k {
            fill(&mut buf);
            black_box(&mut buf);
        }
        let ns = t0.elapsed().as_nanos() as f64;
        for (s, b) in scratch.iter_mut().zip(&buf) {
            *s = conv(*b);
        }
        (ns, stat_of(&mut scratch, stat))
    })
}

fn f2f(x: f64) -> f64 {
    x
}
fn i2f(x: i64) -> f64 {
    x as f64
}
fn u2f(x: u64) -> f64 {
    x as f64
}
fn z2f(x: usize) -> f64 {
    x as f64
}
fn b2f(x: bool) -> f64 {
    x as u8 as f64
}

/// A rand or rand_distr distribution drawn from Xoshiro256StarStar.
fn rd<V, X>(stat: Stat, conv: fn(V) -> f64, x: X) -> Run
where
    V: Copy + Default + 'static,
    X: Distribution<V> + 'static,
{
    let mut g = Xoshiro256StarStar::seed_from_u64(SEED + 1);
    sampler(stat, conv, move |b: &mut [V]| {
        for y in b.iter_mut() {
            *y = x.sample(&mut g);
        }
    })
}

type Maker = Rc<dyn Fn(Stat) -> Run>;
type More = Rc<dyn Fn(&mut Task, Stat)>;

struct Spec {
    name: &'static str,
    params: String,
    /// The distribution's code and parameters for the C and C++ samplers.
    c: Option<(Dist, [f64; 3])>,
    stat: Stat,
    /// The NumPy expression of a batch (`g` a Generator of PCG64, `n` the batch's length).
    numpy: String,
    /// The rand_distr sampler, with its note.
    rand: Option<(&'static str, &'static str, Maker)>,
    /// Other references.
    more: Option<More>,
}

fn task<D>(v: &mut Vec<TaskDef>, sp: Spec, d: D, conv: fn(D::Value) -> f64)
where
    D: Sample + Clone + 'static,
    D::Value: Copy + Default + 'static,
{
    let Spec { name, params, c, stat, numpy, rand, more } = sp;
    let def = TaskDef::new("sampling", &format!("{name}::fill"), &format!("{params}; per draw"), move || {
        // the tolerance, from a batch of another seed
        let mut g = Xoshiro256::new(SEED ^ 0xffff);
        let mut b = vec![<D::Value>::default(); BATCH];
        d.fill(&mut g, &mut b);
        let mut f: Vec<f64> = b.iter().map(|x| conv(*x)).collect();
        let tol = tolerance(&mut f, stat);

        let mut g = Xoshiro256::new(SEED);
        let dd = d.clone();
        let mut t = Task::new(BATCH as f64, sampler(stat, conv, move |b: &mut [D::Value]| dd.fill(&mut g, b)));
        t.check = Check::Abs(tol);
        // the samplers that call exp, ln or pow
        if !["Uniform", "Bernoulli", "DiscreteUniform", "Categorical"].contains(&name) {
            t.note = STREAM_NOTE.into();
        }
        if let Some((lib, note, make)) = &rand {
            t.r(lib, note, make(stat));
        }
        if let Some((dist, p)) = c {
            let _ = (dist, p);
            #[cfg(has_boost)]
            {
                let e = unsafe { crate::c::r_boost_xoshiro_new(SEED + 2) };
                let has = unsafe { crate::c::r_boost_sample(e, dist as i32, p[0], p[1], p[2], std::ptr::null_mut(), 0) };
                if has == 1 {
                    t.r(
                        "boost-random",
                        "xoshiro256mm",
                        sampler(stat, f2f, move |b: &mut [f64]| unsafe {
                            crate::c::r_boost_sample(e, dist as i32, p[0], p[1], p[2], b.as_mut_ptr(), b.len());
                        }),
                    );
                }
            }
            #[cfg(has_gsl)]
            {
                let e = unsafe { crate::c::r_gsl_rng_new(0, SEED + 3) };
                let has = unsafe { crate::c::r_gsl_sample(e, dist as i32, p[0], p[1], p[2], std::ptr::null_mut(), 0) };
                if has == 1 {
                    t.r(
                        "gsl",
                        "mt19937",
                        sampler(stat, f2f, move |b: &mut [f64]| unsafe {
                            crate::c::r_gsl_sample(e, dist as i32, p[0], p[1], p[2], b.as_mut_ptr(), b.len());
                        }),
                    );
                }
            }
        }
        if let Some(more) = &more {
            more(&mut t, stat);
        }
        t
    });
    let code = if stat == Stat::Mean { "mean" } else { "median" };
    v.push(def.py(&format!("sample:{code}:{numpy}")));
}

/// `rnd!(lib, note, conv, distribution)`: the Spec's rand_distr sampler.
macro_rules! rnd {
    ($lib:literal, $note:literal, $conv:expr, $x:expr) => {
        Some(($lib, $note, Rc::new(move |st: Stat| rd(st, $conv, $x)) as Maker))
    };
}

pub fn add(v: &mut Vec<TaskDef>) {
    use rand_distr as r;
    let mean = Stat::Mean;

    task(
        v,
        Spec {
            name: "Normal",
            params: "μ=0 σ=1".into(),
            c: Some((Dist::Normal, [0.0, 1.0, 0.0])),
            stat: mean,
            numpy: "g.normal(0.0, 1.0, n)".into(),
            rand: rnd!("rand_distr", "ziggurat", f2f, r::Normal::new(0.0f64, 1.0).unwrap()),
            more: None,
        },
        s::Normal::new(0.0f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "LogNormal",
            params: "μ=0 σ=1".into(),
            c: Some((Dist::LogNormal, [0.0, 1.0, 0.0])),
            stat: mean,
            numpy: "g.lognormal(0.0, 1.0, n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::LogNormal::new(0.0f64, 1.0).unwrap()),
            more: None,
        },
        s::LogNormal::new(0.0f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Exponential",
            params: "rate=1".into(),
            c: Some((Dist::Exponential, [1.0, 0.0, 0.0])),
            stat: mean,
            numpy: "g.exponential(1.0, n)".into(),
            rand: rnd!("rand_distr", "ziggurat", f2f, r::Exp::new(1.0f64).unwrap()),
            more: None,
        },
        s::Exponential::new(1.0f64).unwrap(),
        f2f,
    );
    for shape in [0.5f64, 3.0, 1000.0] {
        task(
            v,
            Spec {
                name: "Gamma",
                params: format!("shape={shape} rate=1"),
                c: Some((Dist::Gamma, [shape, 1.0, 0.0])),
                stat: mean,
                numpy: format!("g.gamma({shape:?}, 1.0, n)"),
                rand: rnd!("rand_distr", "", f2f, r::Gamma::new(shape, 1.0).unwrap()),
                more: None,
            },
            s::Gamma::new(shape, 1.0).unwrap(),
            f2f,
        );
    }
    task(
        v,
        Spec {
            name: "ChiSquared",
            params: "k=5".into(),
            c: Some((Dist::ChiSquared, [5.0, 0.0, 0.0])),
            stat: mean,
            numpy: "g.chisquare(5.0, n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::ChiSquared::new(5.0f64).unwrap()),
            more: None,
        },
        s::ChiSquared::new(5.0f64).unwrap(),
        f2f,
    );
    for (a, b) in [(0.5f64, 0.5f64), (2.0, 3.0), (50.0, 80.0)] {
        task(
            v,
            Spec {
                name: "Beta",
                params: format!("a={a} b={b}"),
                c: Some((Dist::Beta, [a, b, 0.0])),
                stat: mean,
                numpy: format!("g.beta({a:?}, {b:?}, n)"),
                rand: rnd!("rand_distr", "", f2f, r::Beta::new(a, b).unwrap()),
                more: None,
            },
            s::Beta::new(a, b).unwrap(),
            f2f,
        );
    }
    task(
        v,
        Spec {
            name: "StudentT",
            params: "ν=5".into(),
            c: Some((Dist::StudentT, [5.0, 0.0, 0.0])),
            stat: mean,
            numpy: "g.standard_t(5.0, n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::StudentT::new(5.0f64).unwrap()),
            more: None,
        },
        s::StudentT::new(5.0f64).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "FisherF",
            params: "d1=5 d2=10".into(),
            c: Some((Dist::FisherF, [5.0, 10.0, 0.0])),
            stat: mean,
            numpy: "g.f(5.0, 10.0, n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::FisherF::new(5.0f64, 10.0).unwrap()),
            more: None,
        },
        s::FisherF::new(5.0f64, 10.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Weibull",
            params: "shape=1.5 scale=1".into(),
            c: Some((Dist::Weibull, [1.5, 1.0, 0.0])),
            stat: mean,
            numpy: "g.weibull(1.5, n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::Weibull::new(1.0f64, 1.5).unwrap()),
            more: None,
        },
        s::Weibull::new(1.5f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Cauchy",
            params: "location=0 scale=1".into(),
            c: Some((Dist::Cauchy, [0.0, 1.0, 0.0])),
            stat: Stat::Median,
            numpy: "g.standard_cauchy(n)".into(),
            rand: rnd!("rand_distr", "", f2f, r::Cauchy::new(0.0f64, 1.0).unwrap()),
            more: None,
        },
        s::Cauchy::new(0.0f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Logistic",
            params: "location=0 scale=1".into(),
            c: Some((Dist::Logistic, [0.0, 1.0, 0.0])),
            stat: mean,
            numpy: "g.logistic(0.0, 1.0, n)".into(),
            rand: None,
            more: None,
        },
        s::Logistic::new(0.0f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Laplace",
            params: "location=0 scale=1".into(),
            c: Some((Dist::Laplace, [0.0, 1.0, 0.0])),
            stat: mean,
            numpy: "g.laplace(0.0, 1.0, n)".into(),
            rand: None,
            more: None,
        },
        s::Laplace::new(0.0f64, 1.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Pareto",
            params: "scale=1 shape=3".into(),
            c: Some((Dist::Pareto, [1.0, 3.0, 0.0])),
            stat: mean,
            // NumPy's is the Lomax form, which starts at 0
            numpy: "g.pareto(3.0, n) + 1.0".into(),
            rand: rnd!("rand_distr", "", f2f, r::Pareto::new(1.0f64, 3.0).unwrap()),
            more: None,
        },
        s::Pareto::new(1.0f64, 3.0).unwrap(),
        f2f,
    );
    task(
        v,
        Spec {
            name: "Uniform",
            params: "a=0 b=1".into(),
            c: Some((Dist::Uniform, [0.0, 1.0, 0.0])),
            stat: mean,
            numpy: "g.uniform(0.0, 1.0, n)".into(),
            rand: rnd!("rand", "Uniform::new(0, 1)", f2f, rand::distr::Uniform::new(0.0f64, 1.0).unwrap()),
            more: None,
        },
        s::Uniform::new(0.0f64, 1.0).unwrap(),
        f2f,
    );

    // ---------------------------------------------------------------- discrete
    task(
        v,
        Spec {
            name: "Bernoulli",
            params: "p=0.3".into(),
            c: Some((Dist::Bernoulli, [0.3, 0.0, 0.0])),
            stat: mean,
            numpy: "g.binomial(1, 0.3, n)".into(),
            rand: rnd!("rand", "Bernoulli", b2f, rand::distr::Bernoulli::new(0.3).unwrap()),
            more: None,
        },
        s::Bernoulli::new(0.3f64).unwrap(),
        i2f,
    );
    for (n, p, how) in [(20u64, 0.3f64, "inversion"), (1000, 0.4, "BTPE"), (1_000_000_000, 0.5, "BTPE")] {
        task(
            v,
            Spec {
                name: "Binomial",
                params: format!("n={n} p={p} ({how})"),
                c: Some((Dist::Binomial, [n as f64, p, 0.0])),
                stat: mean,
                numpy: format!("g.binomial({n}, {p:?}, n)"),
                rand: rnd!("rand_distr", "", u2f, r::Binomial::new(n, p).unwrap()),
                more: None,
            },
            s::Binomial::new(n, p).unwrap(),
            i2f,
        );
    }
    for lambda in [3.0f64, 100.0, 1.0e6] {
        task(
            v,
            Spec {
                name: "Poisson",
                params: format!("λ={lambda}"),
                c: Some((Dist::Poisson, [lambda, 0.0, 0.0])),
                stat: mean,
                numpy: format!("g.poisson({lambda:?}, n)"),
                rand: rnd!("rand_distr", "draws are f64", f2f, r::Poisson::new(lambda).unwrap()),
                more: None,
            },
            s::Poisson::new(lambda).unwrap(),
            i2f,
        );
    }
    task(
        v,
        Spec {
            name: "NegativeBinomial",
            params: "r=5 p=0.3".into(),
            c: Some((Dist::NegativeBinomial, [5.0, 0.3, 0.0])),
            stat: mean,
            numpy: "g.negative_binomial(5.0, 0.3, n)".into(),
            rand: None,
            more: None,
        },
        s::NegativeBinomial::new(5.0f64, 0.3).unwrap(),
        i2f,
    );
    task(
        v,
        Spec {
            name: "Geometric",
            params: "p=0.1".into(),
            c: Some((Dist::Geometric, [0.1, 0.0, 0.0])),
            stat: mean,
            // NumPy's counts the trials
            numpy: "g.geometric(0.1, n) - 1".into(),
            rand: rnd!("rand_distr", "", u2f, r::Geometric::new(0.1).unwrap()),
            more: None,
        },
        s::Geometric::new(0.1f64).unwrap(),
        i2f,
    );
    for (pop, succ, draws, how) in [(100u64, 30u64, 10u64, "HIN"), (1_000_000, 300_000, 10_000, "HRUA")] {
        task(
            v,
            Spec {
                name: "Hypergeometric",
                params: format!("N={pop} K={succ} n={draws} ({how})"),
                c: Some((Dist::Hypergeometric, [pop as f64, succ as f64, draws as f64])),
                stat: mean,
                numpy: format!("g.hypergeometric({succ}, {}, {draws}, n)", pop - succ),
                rand: rnd!("rand_distr", "", u2f, r::Hypergeometric::new(pop, succ, draws).unwrap()),
                more: None,
            },
            s::Hypergeometric::<f64>::new(pop, succ, draws).unwrap(),
            i2f,
        );
    }
    task(
        v,
        Spec {
            name: "DiscreteUniform",
            params: "a=1 b=6".into(),
            c: Some((Dist::DiscreteUniform, [1.0, 6.0, 0.0])),
            stat: mean,
            numpy: "g.integers(1, 7, n)".into(),
            rand: rnd!("rand", "Uniform::new_inclusive(1, 6)", i2f, rand::distr::Uniform::new_inclusive(1i64, 6).unwrap()),
            more: None,
        },
        s::DiscreteUniform::<f64>::new(1, 6).unwrap(),
        i2f,
    );
    for k in [10usize, 1000] {
        // weights 1, 2, ..., k
        let w: Vec<f64> = (1..=k).map(|i| i as f64).collect();
        let (w1, w2) = (w.clone(), w.clone());
        let more: More = Rc::new(move |t: &mut Task, st: Stat| {
            let cum = rand::distr::weighted::WeightedIndex::new(w2.clone()).unwrap();
            t.r("rand", "WeightedIndex: cumulative weights and a binary search", rd(st, z2f, cum));
            #[cfg(has_boost)]
            {
                let e = unsafe { crate::c::r_boost_xoshiro_new(SEED + 2) };
                let d = unsafe { crate::c::r_boost_discrete_new(w2.as_ptr(), w2.len()) };
                t.r(
                    "boost-random",
                    "discrete_distribution (alias tables) of xoshiro256mm",
                    sampler(st, f2f, move |b: &mut [f64]| unsafe {
                        crate::c::r_boost_discrete(e, d, b.as_mut_ptr(), b.len());
                    }),
                );
            }
            #[cfg(has_gsl)]
            {
                let e = unsafe { crate::c::r_gsl_rng_new(0, SEED + 3) };
                let d = unsafe { crate::c::r_gsl_discrete_new(w2.as_ptr(), w2.len()) };
                t.r(
                    "gsl",
                    "gsl_ran_discrete (Walker's alias tables) of mt19937",
                    sampler(st, f2f, move |b: &mut [f64]| unsafe {
                        crate::c::r_gsl_discrete(e, d, b.as_mut_ptr(), b.len());
                    }),
                );
            }
        });
        task(
            v,
            Spec {
                name: "Categorical",
                params: format!("{k} weights 1..{k}"),
                c: None,
                stat: mean,
                numpy: format!("g.choice({k}, n, p=np.arange(1.0, {k}.0 + 1.0) / np.arange(1.0, {k}.0 + 1.0).sum())"),
                rand: rnd!(
                    "rand_distr",
                    "WeightedAliasIndex (alias tables)",
                    z2f,
                    r::weighted::WeightedAliasIndex::new(w1.clone()).unwrap()
                ),
                more: Some(more),
            },
            s::Categorical::new(&w).unwrap(),
            z2f,
        );
    }
}
