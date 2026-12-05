//! The continuous distributions: `pdf`, `ln_pdf`, `cdf`, `sf`, `quantile` and `isf` of each, for
//! a few parameter sets, over the centre (probabilities uniform in [0.02, 0.98]) and a tail
//! (probabilities log-uniform down to 1e-100) apart.
use crate::{BatchFn, Case, Dist, Op, Rec, Rng, UnitFn, b1, c};
use a::math::stats as s;
use a::math::stats::Continuous;
use statrs::distribution as sd;
use statrs::distribution::{Continuous as SContinuous, ContinuousCDF as SCdf};

/// The unit of a quantile's bound.
#[derive(Clone, Copy, PartialEq)]
enum Kappa {
    /// Plain ulps.
    One,
    /// `|σz/x|` of a normal quantile `x = μ + σz`.
    Normal,
    /// `|σz| = |ln x − μ|` of a log-normal quantile.
    LogNormal,
    /// `|p/(x f(x))|`, the condition of the quantile in its probability.
    Density,
}

struct Spec {
    dist: Dist,
    name: &'static str,
    params: String,
    /// The parameters as `a` takes them, for the C references.
    rec: [f64; 3],
    /// The frozen scipy.stats distribution.
    scipy: String,
    /// Our bounds of pdf, ln_pdf, cdf, sf, quantile, isf, in ulps.
    bounds: [f64; 6],
    kappa: Kappa,
    /// The probabilities of the tail region; None: no tail (the uniform distribution).
    tail: Option<(f64, f64)>,
}

const TAIL: Option<(f64, f64)> = Some((1e-100, 1e-3));
const HALF: [f64; 6] = [0.51; 6];

fn statrs_fn<S>(st: S, op: Op) -> Option<BatchFn<f64>>
where
    S: SContinuous<f64, f64> + SCdf<f64, f64> + 'static,
{
    Some(match op {
        Op::Pdf => b1(move |x| st.pdf(x[0])),
        Op::LnPdf => b1(move |x| st.ln_pdf(x[0])),
        Op::Cdf => b1(move |x| st.cdf(x[0])),
        Op::Sf => b1(move |x| st.sf(x[0])),
        Op::Quantile => b1(move |x| st.inverse_cdf(x[0])),
        Op::Isf => return None,
    })
}

fn ours_fn<T: s::Real + crate::Elem, D: Continuous<T> + Copy + 'static>(d: D, op: Op) -> BatchFn<T> {
    match op {
        Op::Pdf => b1(move |x| d.pdf(x[0])),
        Op::LnPdf => b1(move |x| d.ln_pdf(x[0])),
        Op::Cdf => b1(move |x| d.cdf(x[0])),
        Op::Sf => b1(move |x| d.sf(x[0])),
        Op::Quantile => b1(move |x| d.quantile(x[0])),
        Op::Isf => b1(move |x| d.isf(x[0])),
    }
}

/// The argument of `op` at the probability `p` of the region.
fn argument<T: s::Real, D: Continuous<T>>(d: &D, op: Op, tail: bool, p: T) -> T {
    match op {
        Op::Quantile | Op::Isf => p,
        // the lower tail, where the distribution function is small
        Op::Cdf => d.quantile(p),
        // the upper tail, where the survival function is small
        Op::Pdf | Op::LnPdf | Op::Sf => {
            if tail {
                d.isf(p)
            } else {
                d.quantile(p)
            }
        }
    }
}

fn region(op: Op, tail: bool) -> &'static str {
    match (tail, op) {
        (false, _) => "centre",
        (true, Op::Cdf | Op::Quantile) => "lower tail",
        (true, _) => "upper tail",
    }
}

fn add_one<D, S>(v: &mut Vec<Case<f64>>, sp: Spec, d: D, st: Option<S>)
where
    D: Continuous<f64> + Copy + 'static,
    S: SContinuous<f64, f64> + SCdf<f64, f64> + Clone + 'static,
{
    let rec = sp.rec;
    for op in Op::ALL {
        for tail in [false, true] {
            let range = match (tail, sp.tail) {
                (false, _) => (0.02, 0.98),
                (true, Some(t)) => t,
                (true, None) => continue,
            };
            let generator = move |r: &mut Rng| -> Rec<f64> {
                let p = if tail { r.logu(range.0, range.1) } else { r.uni(range.0, range.1) };
                [argument(&d, op, tail, p), rec[0], rec[1], rec[2]]
            };
            let mut case = Case::new(
                "continuous",
                &format!("{}::{}", sp.name, op.name(false)),
                &format!("{}; {}", sp.params, region(op, tail)),
                generator,
                ours_fn(d, op),
            );
            case.bound = Some(sp.bounds[op as usize]);
            if matches!(op, Op::Quantile | Op::Isf) {
                let unit: Option<UnitFn<f64>> = match sp.kappa {
                    Kappa::One => None,
                    Kappa::Normal => Some(Box::new(move |_, y| ((y[0] - rec[0]) / y[0]).abs().max(1.0))),
                    Kappa::LogNormal => Some(Box::new(move |_, y| (y[0].ln() - rec[0]).abs().max(1.0))),
                    Kappa::Density => Some(Box::new(move |x, y| (x[0] / (y[0] * d.pdf(y[0]))).abs().max(1.0))),
                };
                case.unit = unit;
            }
            if let Some(st) = &st {
                if let Some(f) = statrs_fn(st.clone(), op) {
                    case.r("statrs", "", f);
                }
            }
            if let Some(f) = c::boost(sp.dist, op) {
                case.r("boost", "", f);
            }
            if let Some(f) = c::gsl(sp.dist, op) {
                case.r("gsl", "", f);
            }
            case.scipy = Some(format!("{}|{}", sp.scipy, op.scipy(false)));
            v.push(case);
        }
    }
}

/// No statrs distribution.
const NO: Option<sd::Normal> = None;

pub fn add(v: &mut Vec<Case<f64>>) {
    for (mu, sigma) in [(0.0, 1.0), (10.5, 2.5)] {
        add_one(
            v,
            Spec {
                dist: Dist::Normal,
                name: "Normal",
                params: format!("μ={mu} σ={sigma}"),
                rec: [mu, sigma, 0.0],
                scipy: format!("st.norm({mu:?}, {sigma:?})"),
                bounds: [0.51, 0.51, 1.1, 1.1, 1.5, 1.5],
                kappa: Kappa::Normal,
                tail: TAIL,
            },
            s::Normal::new(mu, sigma).unwrap(),
            sd::Normal::new(mu, sigma).ok(),
        );
    }
    for (mu, sigma) in [(0.0, 1.0), (1.5, 0.25)] {
        add_one(
            v,
            Spec {
                dist: Dist::LogNormal,
                name: "LogNormal",
                params: format!("μ={mu} σ={sigma}"),
                rec: [mu, sigma, 0.0],
                scipy: format!("st.lognorm({sigma:?}, scale=math.exp({mu:?}))"),
                bounds: [0.51, 0.51, 1.1, 1.1, 1.5, 1.5],
                kappa: Kappa::LogNormal,
                tail: TAIL,
            },
            s::LogNormal::new(mu, sigma).unwrap(),
            sd::LogNormal::new(mu, sigma).ok(),
        );
    }
    for rate in [1.0, 0.037] {
        add_one(
            v,
            Spec {
                dist: Dist::Exponential,
                name: "Exponential",
                params: format!("rate={rate}"),
                rec: [rate, 0.0, 0.0],
                scipy: format!("st.expon(scale=1.0/{rate:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Exponential::new(rate).unwrap(),
            sd::Exp::new(rate).ok(),
        );
    }
    for (shape, rate) in [(0.5, 1.0), (3.0, 2.0), (1000.0, 1.0)] {
        add_one(
            v,
            Spec {
                dist: Dist::Gamma,
                name: "Gamma",
                params: format!("shape={shape} rate={rate}"),
                rec: [shape, rate, 0.0],
                scipy: format!("st.gamma({shape:?}, scale=1.0/{rate:?})"),
                bounds: [0.6, 1.0, 1.2, 1.2, 1.5, 1.5],
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Gamma::new(shape, rate).unwrap(),
            sd::Gamma::new(shape, rate).ok(),
        );
    }
    for k in [1.0, 5.0, 500.0] {
        add_one(
            v,
            Spec {
                dist: Dist::ChiSquared,
                name: "ChiSquared",
                params: format!("k={k}"),
                rec: [k, 0.0, 0.0],
                scipy: format!("st.chi2({k:?})"),
                bounds: [0.6, 1.0, 1.2, 1.2, 0.6, 0.6],
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::ChiSquared::new(k).unwrap(),
            sd::ChiSquared::new(k).ok(),
        );
    }
    for (a, b) in [(0.5, 0.5), (2.0, 3.0), (50.0, 80.0)] {
        add_one(
            v,
            Spec {
                dist: Dist::Beta,
                name: "Beta",
                params: format!("a={a} b={b}"),
                rec: [a, b, 0.0],
                scipy: format!("st.beta({a:?}, {b:?})"),
                bounds: [0.6, 1.0, 1.5, 1.5, 1.5, 1.5],
                kappa: Kappa::Density,
                // the upper tail stays away from 1, where 1 − x has no digits left
                tail: Some((1e-6, 1e-3)),
            },
            s::Beta::new(a, b).unwrap(),
            sd::Beta::new(a, b).ok(),
        );
    }
    for nu in [1.5, 5.0, 1000.0] {
        add_one(
            v,
            Spec {
                dist: Dist::StudentT,
                name: "StudentT",
                params: format!("ν={nu}"),
                rec: [nu, 0.0, 0.0],
                scipy: format!("st.t({nu:?})"),
                bounds: [0.6, 1.0, 1.5, 1.5, 1.5, 1.5],
                kappa: Kappa::Density,
                tail: TAIL,
            },
            s::StudentT::new(nu).unwrap(),
            sd::StudentsT::new(0.0, 1.0, nu).ok(),
        );
    }
    for (d1, d2) in [(3.0, 7.0), (50.0, 80.0)] {
        add_one(
            v,
            Spec {
                dist: Dist::FisherF,
                name: "FisherF",
                params: format!("d1={d1} d2={d2}"),
                rec: [d1, d2, 0.0],
                scipy: format!("st.f({d1:?}, {d2:?})"),
                bounds: [0.6, 1.0, 1.5, 1.5, 2.5, 2.5],
                kappa: Kappa::Density,
                tail: TAIL,
            },
            s::FisherF::new(d1, d2).unwrap(),
            sd::FisherSnedecor::new(d1, d2).ok(),
        );
    }
    for (shape, scale) in [(0.7, 1.0), (2.5, 3.0)] {
        add_one(
            v,
            Spec {
                dist: Dist::Weibull,
                name: "Weibull",
                params: format!("shape={shape} scale={scale}"),
                rec: [shape, scale, 0.0],
                scipy: format!("st.weibull_min({shape:?}, scale={scale:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Weibull::new(shape, scale).unwrap(),
            sd::Weibull::new(shape, scale).ok(),
        );
    }
    for (loc, scale) in [(0.0, 1.0), (2.0, 0.5)] {
        add_one(
            v,
            Spec {
                dist: Dist::Cauchy,
                name: "Cauchy",
                params: format!("location={loc} scale={scale}"),
                rec: [loc, scale, 0.0],
                scipy: format!("st.cauchy({loc:?}, {scale:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Cauchy::new(loc, scale).unwrap(),
            sd::Cauchy::new(loc, scale).ok(),
        );
        add_one(
            v,
            Spec {
                dist: Dist::Logistic,
                name: "Logistic",
                params: format!("location={loc} scale={scale}"),
                rec: [loc, scale, 0.0],
                scipy: format!("st.logistic({loc:?}, {scale:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Logistic::new(loc, scale).unwrap(),
            NO,
        );
        add_one(
            v,
            Spec {
                dist: Dist::Laplace,
                name: "Laplace",
                params: format!("location={loc} scale={scale}"),
                rec: [loc, scale, 0.0],
                scipy: format!("st.laplace({loc:?}, {scale:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Laplace::new(loc, scale).unwrap(),
            sd::Laplace::new(loc, scale).ok(),
        );
    }
    for (scale, shape) in [(1.0, 3.0), (2.5, 0.8)] {
        add_one(
            v,
            Spec {
                dist: Dist::Pareto,
                name: "Pareto",
                params: format!("scale={scale} shape={shape}"),
                rec: [scale, shape, 0.0],
                scipy: format!("st.pareto({shape:?}, scale={scale:?})"),
                bounds: HALF,
                kappa: Kappa::One,
                tail: TAIL,
            },
            s::Pareto::new(scale, shape).unwrap(),
            sd::Pareto::new(scale, shape).ok(),
        );
    }
    for (a, b) in [(0.0, 1.0), (-2.5, 7.25)] {
        add_one(
            v,
            Spec {
                dist: Dist::Uniform,
                name: "Uniform",
                params: format!("a={a} b={b}"),
                rec: [a, b, 0.0],
                scipy: format!("st.uniform({a:?}, {:?})", b - a),
                bounds: HALF,
                kappa: Kappa::One,
                tail: None,
            },
            s::Uniform::new(a, b).unwrap(),
            sd::Uniform::new(a, b).ok(),
        );
    }
}

fn add_one32<D>(v: &mut Vec<Case<f32>>, dist: Dist, name: &str, params: &str, rec: [f32; 3], d: D)
where
    D: Continuous<f32> + Copy + 'static,
{
    for op in Op::ALL {
        let generator = move |r: &mut Rng| -> Rec<f32> {
            let p = r.uni(0.02, 0.98) as f32;
            [argument(&d, op, false, p), rec[0], rec[1], rec[2]]
        };
        let mut case = Case::new(
            "continuous",
            &format!("{name}::{} f32", op.name(false)),
            &format!("{params}; centre"),
            generator,
            ours_fn(d, op),
        );
        // an f32 result is the f64 one rounded once
        case.bound = Some(0.501);
        if let Some(f) = c::boost32(dist, op) {
            case.r("boost", "float (Boost promotes it to double inside its special functions, not in the elementary formulas)", f);
        }
        v.push(case);
    }
}

/// The f32 forms, against the one reference that has them (Boost.Math's `float`).
pub fn add32(v: &mut Vec<Case<f32>>) {
    add_one32(v, Dist::Normal, "Normal", "μ=0 σ=1", [0.0, 1.0, 0.0], s::Normal::<f32>::new(0.0, 1.0).unwrap());
    add_one32(v, Dist::Gamma, "Gamma", "shape=3 rate=2", [3.0, 2.0, 0.0], s::Gamma::<f32>::new(3.0, 2.0).unwrap());
    add_one32(v, Dist::Beta, "Beta", "a=2 b=3", [2.0, 3.0, 0.0], s::Beta::<f32>::new(2.0, 3.0).unwrap());
    add_one32(v, Dist::StudentT, "StudentT", "ν=5", [5.0, 0.0, 0.0], s::StudentT::<f32>::new(5.0).unwrap());
}
