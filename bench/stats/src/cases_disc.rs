//! The discrete distributions: `pmf`, `ln_pmf`, `cdf`, `sf` and `quantile` of each, for a few
//! parameter sets, over the centre (the quantiles of probabilities uniform in [0.02, 0.98]) and
//! a tail (of probabilities log-uniform in [1e-30, 1e-3]) apart. A record carries the integer
//! `k` as a float.
use crate::{BatchFn, Case, Dist, Op, Rec, Rng, b1, c};
use a::math::stats as s;
use a::math::stats::Discrete;
use statrs::distribution as sd;
use statrs::distribution::{Discrete as SDiscrete, DiscreteCDF as SCdf};

struct Spec {
    dist: Dist,
    name: &'static str,
    params: String,
    /// The parameters as `a` takes them, for the C references.
    rec: [f64; 3],
    /// The frozen scipy.stats distribution.
    scipy: String,
    /// Our bounds of pmf, ln_pmf, cdf, sf, in ulps.
    bounds: [f64; 4],
    /// What the statrs distribution's values are above ours (its geometric distribution counts
    /// the trials, ours the failures).
    shift: u64,
}

const OPS: [Op; 5] = [Op::Pdf, Op::LnPdf, Op::Cdf, Op::Sf, Op::Quantile];
const TAIL: (f64, f64) = (1e-30, 1e-3);

fn int(k: Option<i64>) -> f64 {
    k.map_or(f64::NAN, |k| k as f64)
}

fn statrs_fn<S>(st: S, op: Op, shift: u64) -> Option<BatchFn<f64>>
where
    S: SDiscrete<u64, f64> + SCdf<u64, f64> + 'static,
{
    Some(match op {
        Op::Pdf => b1(move |x| st.pmf(x[0] as u64 + shift)),
        Op::LnPdf => b1(move |x| st.ln_pmf(x[0] as u64 + shift)),
        Op::Cdf => b1(move |x| st.cdf(x[0] as u64 + shift)),
        Op::Sf => b1(move |x| st.sf(x[0] as u64 + shift)),
        Op::Quantile => b1(move |x| (st.inverse_cdf(x[0]) - shift) as f64),
        Op::Isf => return None,
    })
}

fn add_one<D, S>(v: &mut Vec<Case<f64>>, sp: Spec, d: D, st: Option<S>)
where
    D: Discrete<f64> + Copy + 'static,
    S: SDiscrete<u64, f64> + SCdf<u64, f64> + Clone + 'static,
{
    let rec = sp.rec;
    for op in OPS {
        for tail in [false, true] {
            let generator = move |r: &mut Rng| -> Rec<f64> {
                let p = if tail { r.logu(TAIL.0, TAIL.1) } else { r.uni(0.02, 0.98) };
                let x = match op {
                    Op::Quantile => p,
                    Op::Cdf => int(d.quantile(p)),
                    _ if tail => int(d.isf(p)),
                    _ => int(d.quantile(p)),
                };
                [x, rec[0], rec[1], rec[2]]
            };
            let ours: BatchFn<f64> = match op {
                Op::Pdf => b1(move |x| d.pmf(x[0] as i64)),
                Op::LnPdf => b1(move |x| d.ln_pmf(x[0] as i64)),
                Op::Cdf => b1(move |x| d.cdf(x[0] as i64)),
                Op::Sf => b1(move |x| d.sf(x[0] as i64)),
                _ => b1(move |x| int(d.quantile(x[0]))),
            };
            let region = match (tail, op) {
                (false, _) => "centre",
                (true, Op::Cdf | Op::Quantile) => "lower tail",
                (true, _) => "upper tail",
            };
            let mut case = Case::new(
                "discrete",
                &format!("{}::{}", sp.name, op.name(true)),
                &format!("{}; {region}", sp.params),
                generator,
                ours,
            );
            if op == Op::Quantile {
                // An integer: the least k whose distribution function reaches p. Not gated: a
                // reference whose own distribution function rounds otherwise at a step is one off.
                case.note = "the difference is in ulps of the integer k".into();
            } else {
                case.bound = Some(sp.bounds[op as usize]);
            }
            if let Some(st) = &st {
                if let Some(f) = statrs_fn(st.clone(), op, sp.shift) {
                    case.r("statrs", "", f);
                }
            }
            if let Some(f) = c::boost(sp.dist, op) {
                case.r("boost", "", f);
            }
            if let Some(f) = c::gsl(sp.dist, op) {
                case.r("gsl", "", f);
            }
            case.scipy = Some(format!("{}|{}", sp.scipy, op.scipy(true)));
            v.push(case);
        }
    }
}

pub fn add(v: &mut Vec<Case<f64>>) {
    for (n, p) in [(20u64, 0.3), (1000, 0.4), (1_000_000, 0.01)] {
        add_one(
            v,
            Spec {
                dist: Dist::Binomial,
                name: "Binomial",
                params: format!("n={n} p={p}"),
                rec: [n as f64, p, 0.0],
                scipy: format!("st.binom({n}, {p:?})"),
                bounds: [0.51, 0.51, 1.5, 1.5],
                shift: 0,
            },
            s::Binomial::new(n, p).unwrap(),
            sd::Binomial::new(p, n).ok(),
        );
    }
    for lambda in [3.0, 100.0, 1.0e6] {
        add_one(
            v,
            Spec {
                dist: Dist::Poisson,
                name: "Poisson",
                params: format!("λ={lambda}"),
                rec: [lambda, 0.0, 0.0],
                scipy: format!("st.poisson({lambda:?})"),
                bounds: [0.51, 0.51, 1.0, 1.0],
                shift: 0,
            },
            s::Poisson::new(lambda).unwrap(),
            sd::Poisson::new(lambda).ok(),
        );
    }
    for (r, p) in [(3.5, 0.2), (200.0, 0.5)] {
        add_one(
            v,
            Spec {
                dist: Dist::NegativeBinomial,
                name: "NegativeBinomial",
                params: format!("r={r} p={p}"),
                rec: [r, p, 0.0],
                scipy: format!("st.nbinom({r:?}, {p:?})"),
                bounds: [0.51, 0.51, 1.5, 1.5],
                shift: 0,
            },
            s::NegativeBinomial::new(r, p).unwrap(),
            sd::NegativeBinomial::new(r, p).ok(),
        );
    }
    for p in [0.3, 0.001] {
        add_one(
            v,
            Spec {
                dist: Dist::Geometric,
                name: "Geometric",
                params: format!("p={p}"),
                rec: [p, 0.0, 0.0],
                scipy: format!("st.geom({p:?}, loc=-1)"),
                bounds: [0.51; 4],
                shift: 1,
            },
            s::Geometric::new(p).unwrap(),
            sd::Geometric::new(p).ok(),
        );
    }
    for (pop, succ, draws) in [(100u64, 30u64, 10u64), (100_000, 30_000, 500)] {
        add_one(
            v,
            Spec {
                dist: Dist::Hypergeometric,
                name: "Hypergeometric",
                params: format!("N={pop} K={succ} n={draws}"),
                rec: [pop as f64, succ as f64, draws as f64],
                scipy: format!("st.hypergeom({pop}, {succ}, {draws})"),
                bounds: [0.51; 4],
                shift: 0,
            },
            s::Hypergeometric::<f64>::new(pop, succ, draws).unwrap(),
            sd::Hypergeometric::new(pop, succ, draws).ok(),
        );
    }
}
