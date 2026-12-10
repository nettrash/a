//! Group `describe`: the descriptive statistics of slices of 100, 10⁴ and 10⁶ numbers, in ns per
//! call. The data are normal with mean 10 and deviation 2; `y` is correlated with `x` (ρ = 0.6).
//!
//! `a`'s sums are compensated (double-double) and its moments rounded once. A reference whose
//! sums are plain "does less", and its row says which sums.
use crate::{Check, Rng, Run, Task, TaskDef, each};
use a::math::stats as s;
use statrs::statistics::{Data, OrderStatistics, Statistics};
use std::rc::Rc;

type V = Rc<Vec<f64>>;

pub const SIZES: [(&str, usize); 3] = [("n=100", 100), ("n=10^4", 10_000), ("n=10^6", 1_000_000)];

/// The two samples of a size.
pub fn data(n: usize) -> (V, V) {
    let mut r = Rng(0xde5c_0000 + n as u64);
    let x: Vec<f64> = (0..n).map(|_| 10.0 + 2.0 * r.normal()).collect();
    let y: Vec<f64> = x.iter().map(|x| 3.0 + 0.6 * (x - 10.0) + 1.6 * r.normal()).collect();
    (Rc::new(x), Rc::new(y))
}

fn def(v: &mut Vec<TaskDef>, op: &str, check: Check, make: impl Fn(&V, &V) -> Task + Copy + 'static) {
    for (label, n) in SIZES {
        v.push(
            TaskDef::new("describe", op, label, move || {
                let (x, y) = data(n);
                let mut t = make(&x, &y);
                t.check = check;
                t.data = vec![x.to_vec(), y.to_vec()];
                t
            })
            .py(&format!("desc:{op}")),
        );
    }
}

/// A function of `x`.
fn of<F: Fn(&[f64]) -> f64 + 'static>(x: &V, f: F) -> Run {
    let x = x.clone();
    each(move || f(&x))
}

/// A function of a copy of `x` that it may reorder: the copy is part of the operation, as it is
/// of ours, which takes the data by reference.
fn of_copy<F: Fn(&mut [f64]) -> f64 + 'static>(x: &V, f: F) -> Run {
    let x = x.clone();
    let mut work = vec![0.0; x.len()];
    each(move || {
        work.copy_from_slice(&x);
        f(&mut work)
    })
}

fn of2<F: Fn(&[f64], &[f64]) -> f64 + 'static>(x: &V, y: &V, f: F) -> Run {
    let (x, y) = (x.clone(), y.clone());
    each(move || f(&x, &y))
}

const HALF: Check = Check::Ulps(0.51);
#[cfg(has_gsl)]
const GSL_PLAIN: &str = "does less: a running mean and plain sums, not compensated";
const STATRS_PLAIN: &str = "does less: a running mean and plain sums, not compensated";

pub fn add(v: &mut Vec<TaskDef>) {
    def(v, "mean", HALF, |x, _| {
        let mut t = Task::new(1.0, of(x, |x| s::mean(x).unwrap()));
        t.r("statrs", STATRS_PLAIN, of(x, |x| Statistics::mean(x.iter())));
        #[cfg(has_gsl)]
        t.r("gsl", GSL_PLAIN, of(x, |x| unsafe { crate::c::r_gsl_mean(x.as_ptr(), x.len()) }));
        t
    });
    def(v, "variance", HALF, |x, _| {
        let mut t = Task::new(1.0, of(x, |x| s::variance(x).unwrap()));
        t.r("statrs", STATRS_PLAIN, of(x, |x| Statistics::variance(x.iter())));
        #[cfg(has_gsl)]
        t.r("gsl", GSL_PLAIN, of(x, |x| unsafe { crate::c::r_gsl_variance(x.as_ptr(), x.len()) }));
        t
    });
    def(v, "skewness", HALF, |x, _| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of(x, |x| s::skewness(x).unwrap()));
        // GSL's skewness divides by the sample deviation's cube: rescaled to the population form
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            GSL_PLAIN,
            of(x, |x| {
                let n = x.len() as f64;
                let g = unsafe { crate::c::r_gsl_skew(x.as_ptr(), x.len()) };
                g * (n / (n - 1.0)).powf(1.5)
            }),
        );
        t
    });
    def(v, "kurtosis", HALF, |x, _| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of(x, |x| s::kurtosis(x).unwrap()));
        // as the skewness: GSL's is in units of the sample deviation
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            GSL_PLAIN,
            of(x, |x| {
                let n = x.len() as f64;
                let r = n / (n - 1.0);
                (unsafe { crate::c::r_gsl_kurtosis(x.as_ptr(), x.len()) } + 3.0) * r * r - 3.0
            }),
        );
        t
    });
    def(v, "median", Check::Report, |x, _| {
        let mut t = Task::new(1.0, of(x, |x| s::median(x).unwrap()));
        t.r(
            "statrs",
            "Data::median of a copy",
            of_copy(x, |w| OrderStatistics::median(&mut Data::new(w))),
        );
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            "gsl_stats_median of a copy",
            of_copy(x, |w| unsafe { crate::c::r_gsl_median(w.as_mut_ptr(), w.len()) }),
        );
        t
    });
    def(v, "quantile", Check::Report, |x, _| {
        let mut t = Task::new(1.0, of(x, |x| s::quantile(x, 0.9).unwrap()));
        t.r(
            "statrs",
            "Data::quantile of a copy; another interpolation rule (Hyndman and Fan's 8), so another value",
            of_copy(x, |w| OrderStatistics::quantile(&mut Data::new(w), 0.9)),
        );
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            "sorts a copy (gsl_stats_quantile_from_sorted_data is GSL's only quantile)",
            of_copy(x, |w| unsafe { crate::c::r_gsl_quantile(w.as_mut_ptr(), w.len(), 0.9) }),
        );
        t
    });
    def(v, "mad", Check::Report, |x, _| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of(x, |x| s::mad(x).unwrap()));
        #[cfg(has_gsl)]
        {
            let x = x.clone();
            let mut work = vec![0.0; x.len()];
            t.r(
                "gsl",
                "gsl_stats_mad0",
                each(move || unsafe { crate::c::r_gsl_mad0(x.as_ptr(), x.len(), work.as_mut_ptr()) }),
            );
        }
        t
    });
    def(v, "correlation", HALF, |x, y| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of2(x, y, |x, y| s::correlation(x, y).unwrap()));
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            "does less: running sums, not compensated",
            of2(x, y, |x, y| unsafe { crate::c::r_gsl_correlation(x.as_ptr(), y.as_ptr(), x.len()) }),
        );
        t
    });
    def(v, "spearman_rho", HALF, |x, y| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of2(x, y, |x, y| s::spearman_rho(x, y).unwrap()));
        #[cfg(has_gsl)]
        {
            let (x, y) = (x.clone(), y.clone());
            let mut work = vec![0.0; 2 * x.len()];
            t.r(
                "gsl",
                "does less: the correlation of the ranks by running sums, not compensated",
                each(move || unsafe {
                    crate::c::r_gsl_spearman(x.as_ptr(), y.as_ptr(), x.len(), work.as_mut_ptr())
                }),
            );
        }
        t
    });
    def(v, "kendall_tau", Check::Report, |x, y| {
        Task::new(1.0, of2(x, y, |x, y| s::kendall_tau(x, y).unwrap()))
    });
    def(v, "Histogram::new", Check::Report, |x, _| {
        #[allow(unused_mut)]
        let mut t = Task::new(1.0, of(x, |x| s::Histogram::new(x, 64).unwrap().counts()[32] as f64));
        t.note = "64 bins; the value compared is the count of bin 32".into();
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            "gsl_stats_minmax, gsl_histogram_set_ranges_uniform and one gsl_histogram_increment a datum",
            of(x, |x| unsafe { crate::c::r_gsl_histogram(x.as_ptr(), x.len(), 64, 32) }),
        );
        t
    });
    def(v, "Running::push", HALF, |x, _| {
        #[allow(unused_mut)]
        let mut t = Task::new(
            1.0,
            of(x, |x| {
                let mut r = s::Running::new();
                for &v in x {
                    r.push(v);
                }
                r.variance().unwrap()
            }),
        );
        t.note = "n pushes, then the variance".into();
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            "gsl_rstat: does less: plain recurrences, not compensated (it also keeps a P² estimate of the median)",
            of(x, |x| unsafe { crate::c::r_gsl_rstat(x.as_ptr(), x.len()) }),
        );
        #[cfg(has_boost)]
        t.r(
            "boost-accumulators",
            "mean, variance, skewness and kurtosis: does less: plain sums of powers, not compensated",
            of(x, |x| {
                let n = x.len() as f64;
                let var = unsafe { crate::c::r_boost_accumulate(x.as_ptr(), x.len()) };
                var * n / (n - 1.0)
            }),
        );
        t
    });
}
