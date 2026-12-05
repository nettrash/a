//! Group `select`: `a::sort::select_nth` of the middle rank of 10³ to 10⁷ `u64`, in ns per
//! element, on random, sorted and adversarial input (Musser's median-of-three killer). Every
//! run starts from a fresh copy of the input, made before the clock starts.
use crate::{Check, Rng, Run, Task, TaskDef, prepared};
use std::cell::RefCell;
use std::rc::Rc;

/// Musser's sequence, on which the median of the first, middle and last elements is always one
/// of the two smallest: `1, k+1, 3, k+3, …, 2, 4, 6, …` for `n = 2k`.
fn median_of_three_killer(n: usize) -> Vec<u64> {
    let k = n / 2;
    let mut v = vec![0u64; n];
    for i in 0..k {
        if i % 2 == 0 {
            v[i] = i as u64 + 1;
        } else {
            v[i] = (k + i + usize::from(k % 2 == 1)) as u64;
        }
        v[k + i] = 2 * (i as u64 + 1);
    }
    if n % 2 == 1 {
        v[n - 1] = n as u64;
    }
    v
}

fn input(pattern: &str, n: usize) -> Vec<u64> {
    match pattern {
        "random" => {
            let mut r = Rng(0x5e1e_c700 + n as u64);
            (0..n).map(|_| r.next()).collect()
        }
        "sorted" => (0..n as u64).collect(),
        _ => median_of_three_killer(n),
    }
}

/// A selection in a fresh copy of `src`; the value is the element at the rank.
fn run(src: &Rc<Vec<u64>>, f: impl Fn(&mut [u64], usize) + 'static) -> Run {
    let src = src.clone();
    let k = src.len() / 2;
    let work = Rc::new(RefCell::new(vec![0u64; src.len()]));
    let w2 = work.clone();
    prepared(
        move || work.borrow_mut().copy_from_slice(&src),
        move || {
            let mut w = w2.borrow_mut();
            f(&mut w, k);
            w[k] as f64
        },
    )
}

pub fn add(v: &mut Vec<TaskDef>) {
    for (label, n) in
        [("10^3", 1000usize), ("10^4", 10_000), ("10^5", 100_000), ("10^6", 1_000_000), ("10^7", 10_000_000)]
    {
        for pattern in ["random", "sorted", "adversarial"] {
            let what = if pattern == "adversarial" { "median-of-three killer" } else { pattern };
            v.push(TaskDef::new(
                "select",
                "select_nth",
                &format!("n={label} u64, {what}, rank n/2; per element"),
                move || {
                    let src = Rc::new(input(pattern, n));
                    let mut t = Task::new(
                        n as f64,
                        run(&src, |w, k| {
                            a::sort::select_nth(w, k);
                        }),
                    );
                    // the element at the rank is the same number whatever the method
                    t.check = Check::Report;
                    t.r(
                        "std",
                        "slice::select_nth_unstable",
                        run(&src, |w, k| {
                            w.select_nth_unstable(k);
                        }),
                    );
                    t.r(
                        if cfg!(target_os = "macos") { "libc++" } else { "libstdc++" },
                        "std::nth_element",
                        run(&src, |w, k| unsafe { crate::c::r_cxx_nth_element(w.as_mut_ptr(), w.len(), k) }),
                    );
                    t
                },
            ));
        }
    }
}
