//! Groups `regression` (least squares) and `tests` (hypothesis tests and the interval of a
//! proportion), in ns per call. The references are SciPy's (scipy_bench.py), GSL's fits and
//! statrs's exact test of Fisher.
use crate::{Check, Rng, Run, Task, TaskDef, each};
use a::math::matrix::Matrix;
use a::math::stats as s;
use a::math::stats::{Alternative, ProportionMethod, Zeros};
use std::rc::Rc;

type V = Rc<Vec<f64>>;

/// The design of n rows and p columns (row-major) and the response.
fn design(n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(0x0015_0000 + (n * 31 + p) as u64);
    let x: Vec<f64> = (0..n * p).map(|_| r.normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let row = &x[i * p..(i + 1) * p];
            1.5 + row.iter().enumerate().map(|(j, v)| (0.5 + j as f64 * 0.25) * v).sum::<f64>() + 0.3 * r.normal()
        })
        .collect();
    (x, y)
}

/// The samples of the tests: x ~ N(10, 2), z ~ N(10.02, 2.05) independent of it, d ~ N(0.1, 1)
/// (paired differences) and u ~ N(0, 1).
fn samples(n: usize) -> [V; 4] {
    let mut r = Rng(0x7e57_0000 + n as u64);
    let x: Vec<f64> = (0..n).map(|_| 10.0 + 2.0 * r.normal()).collect();
    let z: Vec<f64> = (0..n).map(|_| 10.02 + 2.05 * r.normal()).collect();
    let d: Vec<f64> = (0..n).map(|_| 0.1 + r.normal()).collect();
    let u: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    [Rc::new(x), Rc::new(z), Rc::new(d), Rc::new(u)]
}

fn test(
    v: &mut Vec<TaskDef>,
    op: &str,
    sizes: &[(&str, usize)],
    note: &'static str,
    ours: impl Fn(&[V; 4]) -> Run + Copy + 'static,
) {
    for &(label, n) in sizes {
        v.push(
            TaskDef::new("tests", op, label, move || {
                let d = samples(n);
                let mut t = Task::new(1.0, ours(&d));
                t.check = Check::Report;
                t.note = note.into();
                t.data = d.iter().map(|a| a.to_vec()).collect();
                t
            })
            .py(&format!("test:{op}")),
        );
    }
}

pub fn add(v: &mut Vec<TaskDef>) {
    // ---------------------------------------------------------------- regression
    for (label, n, p) in [("100×3", 100usize, 3usize), ("10^4×8", 10_000, 8), ("10^5×20", 100_000, 20)] {
        v.push(
            TaskDef::new("regression", "ols", &format!("{label}, with an intercept"), move || {
                let (x, y) = design(n, p);
                let m = Matrix::from_row_major(n, p, x.clone());
                let yy = y.clone();
                let mut t = Task::new(1.0, each(move || s::ols(&m, &yy, true).unwrap().coefficients()[1]));
                // the coefficients are within 1 ulp
                t.check = Check::Ulps(1.0);
                t.note = "the value compared is the first variable's coefficient".into();
                #[cfg(has_gsl)]
                {
                    // the design with its column of ones
                    let q = p + 1;
                    let mut x1 = Vec::with_capacity(n * q);
                    for i in 0..n {
                        x1.push(1.0);
                        x1.extend_from_slice(&x[i * p..(i + 1) * p]);
                    }
                    let yy = y.clone();
                    let mut coef = vec![0.0; q];
                    t.r(
                        "gsl",
                        "gsl_multifit_linear: the coefficients and their covariance by a singular value decomposition, no refinement; no t statistics or p-values",
                        each(move || {
                            unsafe { crate::c::r_gsl_multifit(x1.as_ptr(), yy.as_ptr(), n, q, coef.as_mut_ptr()) };
                            coef[1]
                        }),
                    );
                }
                t.data = vec![x, y];
                t
            })
            .py(&format!("reg:ols:{n}:{p}")),
        );
    }
    for (label, n) in crate::t_describe::SIZES {
        v.push(
            TaskDef::new("regression", "simple_regression", label, move || {
                let (x, y) = crate::t_describe::data(n);
                let (x1, y1) = (x.clone(), y.clone());
                #[allow(unused_mut)]
                let mut t = Task::new(1.0, each(move || s::simple_regression(&x1, &y1).unwrap().slope));
                t.check = Check::Report;
                t.note = "the value compared is the slope".into();
                #[cfg(has_gsl)]
                {
                    let (x1, y1) = (x.clone(), y.clone());
                    t.r(
                        "gsl",
                        "gsl_fit_linear: does less: no correlation or p-value, plain sums",
                        each(move || unsafe { crate::c::r_gsl_fit_linear(x1.as_ptr(), y1.as_ptr(), x1.len()) }),
                    );
                }
                t.data = vec![x.to_vec(), y.to_vec()];
                t
            })
            .py("reg:simple"),
        );
    }

    // ---------------------------------------------------------------- tests
    let sizes = [("n=50", 50usize), ("n=1000", 1000), ("n=10^5", 100_000)];
    let two = Alternative::TwoSided;
    let p = "the value compared is the p-value";
    test(v, "t_test", &sizes, p, move |d| {
        let x = d[0].clone();
        each(move || s::t_test(&x, 10.0, two).unwrap().p_value)
    });
    test(v, "welch_t_test", &sizes, p, move |d| {
        let (x, z) = (d[0].clone(), d[1].clone());
        each(move || s::welch_t_test(&x, &z, two).unwrap().p_value)
    });
    test(v, "ks_test", &sizes, "against the standard normal; the value compared is the p-value", move |d| {
        let u = d[3].clone();
        let normal = s::Normal::<f64>::standard();
        each(move || s::ks_test(&u, &normal, two).unwrap().p_value)
    });
    test(v, "ks_test_two_sample", &sizes, p, move |d| {
        let (x, z) = (d[0].clone(), d[1].clone());
        each(move || s::ks_test_two_sample(&x, &z, two).unwrap().p_value)
    });
    test(v, "mann_whitney_u", &sizes, "with the continuity correction; the value compared is the p-value", move |d| {
        let (x, z) = (d[0].clone(), d[1].clone());
        each(move || s::mann_whitney_u(&x, &z, true, two).unwrap().p_value)
    });
    test(v, "wilcoxon", &sizes, "zeros discarded, no continuity correction; the value compared is the p-value", move |d| {
        let x = d[2].clone();
        each(move || s::wilcoxon(&x, Zeros::Discard, false, two).unwrap().p_value)
    });
    test(v, "shapiro_wilk", &[("n=50", 50), ("n=1000", 1000), ("n=5000", 5000)], p, move |d| {
        let x = d[0].clone();
        each(move || s::shapiro_wilk(&x).unwrap().p_value)
    });

    for (label, k) in [("10 categories", 10usize), ("1000 categories", 1000)] {
        v.push(
            TaskDef::new("tests", "chi_squared_test", &format!("{label}, uniform expectation"), move || {
                let mut r = Rng(0xc412 + k as u64);
                let obs: Vec<f64> = (0..k).map(|_| (200.0 + 14.0 * r.normal()).round()).collect();
                let o = obs.clone();
                let mut t = Task::new(1.0, each(move || s::chi_squared_test(&o, None, 0).unwrap().p_value));
                t.check = Check::Report;
                t.note = p.into();
                t.data = vec![obs];
                t
            })
            .py("test:chi_squared_test"),
        );
    }

    for table in [[[8u64, 2], [1, 5]], [[300, 200], [150, 350]], [[30_000, 20_000], [29_500, 20_500]]] {
        let [[a, b], [c, d]] = table;
        v.push(
            TaskDef::new("tests", "fisher_exact", &format!("[[{a}, {b}], [{c}, {d}]], two-sided"), move || {
                let mut t =
                    Task::new(1.0, each(move || s::fisher_exact::<f64>(table, two).unwrap().p_value));
                t.check = Check::Report;
                t.note = p.into();
                t.r(
                    "statrs",
                    "fishers_exact: the p-value only (ours also gives the odds ratio)",
                    each(move || {
                        statrs::stats_tests::fishers_exact(&[a, b, c, d], statrs::stats_tests::Alternative::TwoSided)
                            .unwrap_or(f64::NAN)
                    }),
                );
                t
            })
            .py(&format!("test:fisher_exact:{a}:{b}:{c}:{d}")),
        );
    }

    for (k, n) in [(37u64, 100u64), (4321, 10_000), (123_456, 1_000_000)] {
        for (name, method, sp) in [
            ("Wilson", ProportionMethod::Wilson, "wilson"),
            ("ClopperPearson", ProportionMethod::ClopperPearson, "exact"),
        ] {
            v.push(
                TaskDef::new("tests", "proportion_interval", &format!("{name}, {k} of {n}, level 0.95"), move || {
                    let mut t = Task::new(
                        1.0,
                        each(move || s::proportion_interval(k, n, 0.95f64, method).unwrap().lower),
                    );
                    t.check = Check::Report;
                    t.note = "the value compared is the lower end".into();
                    t
                })
                .py(&format!("test:proportion_interval:{sp}:{k}:{n}")),
            );
        }
    }
}
