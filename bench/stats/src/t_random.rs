//! Group `random`: the generators' words and floats, bounded integers and shuffles, in ns per
//! draw of a batch of 16,384 (per element for a shuffle).
use crate::{BATCH, Run, Task, TaskDef, each};
use a::math::random::{Pcg64, Philox4x32, Rng as ARng, SplitMix64, Xoshiro256};
use rand::seq::SliceRandom;
use rand::{Rng as RRng, RngCore, SeedableRng};
use std::hint::black_box;

const SEED: u64 = 0x5eed_0057;

fn words<G: ARng + 'static>(mut g: G) -> Run {
    let mut buf = vec![0u64; BATCH];
    each(move || {
        for w in buf.iter_mut() {
            *w = g.next_u64();
        }
        black_box(&mut buf)[BATCH - 1] as f64
    })
}

fn floats<G: ARng + 'static>(mut g: G) -> Run {
    let mut buf = vec![0f64; BATCH];
    each(move || {
        for w in buf.iter_mut() {
            *w = g.f64();
        }
        black_box(&mut buf)[BATCH - 1]
    })
}

fn rand_words<G: RngCore + 'static>(mut g: G) -> Run {
    let mut buf = vec![0u64; BATCH];
    each(move || {
        for w in buf.iter_mut() {
            *w = g.next_u64();
        }
        black_box(&mut buf)[BATCH - 1] as f64
    })
}

fn rand_floats<G: RngCore + 'static>(mut g: G) -> Run {
    let mut buf = vec![0f64; BATCH];
    each(move || {
        for w in buf.iter_mut() {
            *w = g.random::<f64>();
        }
        black_box(&mut buf)[BATCH - 1]
    })
}

/// A C driver that fills a buffer of `BATCH` words or floats from its generator `e`.
#[allow(dead_code)]
fn c_fill<T: Copy + Default + 'static>(
    e: *mut std::ffi::c_void,
    f: unsafe extern "C" fn(*mut std::ffi::c_void, *mut T, usize),
    last: fn(T) -> f64,
) -> Run {
    let mut buf = vec![T::default(); BATCH];
    each(move || {
        unsafe { f(e, buf.as_mut_ptr(), BATCH) };
        last(black_box(&mut buf)[BATCH - 1])
    })
}

#[allow(dead_code)]
fn w2f(x: u64) -> f64 {
    x as f64
}
#[allow(dead_code)]
fn f2f(x: f64) -> f64 {
    x
}

#[cfg(has_gsl)]
const GSL_MT: &str = "mt19937 (GSL's default; GSL has none of ours): another generator";

pub fn add(v: &mut Vec<TaskDef>) {
    let per = "per draw";
    // ---------------------------------------------------------------- next_u64
    v.push(TaskDef::new("random", "Xoshiro256::next_u64", per, || {
        let mut t = Task::new(BATCH as f64, words(Xoshiro256::new(SEED)));
        t.r(
            "rand_xoshiro",
            "Xoshiro256StarStar: the same generator",
            rand_words(rand_xoshiro::Xoshiro256StarStar::seed_from_u64(SEED)),
        );
        #[cfg(has_boost)]
        t.r(
            "boost-random",
            "xoshiro256mm: the same generator",
            c_fill(unsafe { crate::c::r_boost_xoshiro_new(SEED) }, crate::c::r_boost_xoshiro_u64, w2f),
        );
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            &format!("{GSL_MT}; two 32-bit outputs a draw"),
            c_fill(unsafe { crate::c::r_gsl_rng_new(0, SEED) }, crate::c::r_gsl_rng_u64, w2f),
        );
        t
    }));
    v.push(
        TaskDef::new("random", "Pcg64::next_u64", per, || {
            let mut t = Task::new(BATCH as f64, words(Pcg64::new(SEED)));
            t.r(
                "rand_pcg",
                "Pcg64 (XSL RR 128/64): the same generator",
                rand_words(rand_pcg::Pcg64::seed_from_u64(SEED)),
            );
            t
        })
        .py("rng:raw:PCG64"),
    );
    v.push(
        TaskDef::new("random", "Philox4x32::next_u64", per, || {
            Task::new(BATCH as f64, words(Philox4x32::new(SEED)))
        })
        .py("rng:raw:Philox"),
    );
    v.push(TaskDef::new("random", "SplitMix64::next_u64", per, || {
        let mut t = Task::new(BATCH as f64, words(SplitMix64::new(SEED)));
        t.r(
            "rand_xoshiro",
            "SplitMix64: the same generator",
            rand_words(rand_xoshiro::SplitMix64::seed_from_u64(SEED)),
        );
        #[cfg(has_boost)]
        t.r(
            "boost-random",
            "splitmix64: the same generator",
            c_fill(unsafe { crate::c::r_boost_splitmix_new(SEED) }, crate::c::r_boost_splitmix_u64, w2f),
        );
        t
    }));

    // ---------------------------------------------------------------- f64
    v.push(TaskDef::new("random", "Xoshiro256::f64", per, || {
        let mut t = Task::new(BATCH as f64, floats(Xoshiro256::new(SEED)));
        t.r(
            "rand_xoshiro",
            "Xoshiro256StarStar with rand's f64 (53 bits): the same method",
            rand_floats(rand_xoshiro::Xoshiro256StarStar::seed_from_u64(SEED)),
        );
        #[cfg(has_boost)]
        t.r(
            "boost-random",
            "xoshiro256mm with uniform_01<double>",
            c_fill(unsafe { crate::c::r_boost_xoshiro_new(SEED) }, crate::c::r_boost_xoshiro_f64, f2f),
        );
        #[cfg(has_gsl)]
        t.r(
            "gsl",
            &format!("{GSL_MT}; gsl_rng_uniform does less: 32 random bits a draw"),
            c_fill(unsafe { crate::c::r_gsl_rng_new(0, SEED) }, crate::c::r_gsl_rng_f64, f2f),
        );
        t
    }));
    v.push(
        TaskDef::new("random", "Pcg64::f64", per, || {
            let mut t = Task::new(BATCH as f64, floats(Pcg64::new(SEED)));
            t.r(
                "rand_pcg",
                "Pcg64 with rand's f64 (53 bits): the same method",
                rand_floats(rand_pcg::Pcg64::seed_from_u64(SEED)),
            );
            t
        })
        .py("rng:f64:PCG64"),
    );
    v.push(
        TaskDef::new("random", "Philox4x32::f64", per, || Task::new(BATCH as f64, floats(Philox4x32::new(SEED))))
            .py("rng:f64:Philox"),
    );
    v.push(TaskDef::new("random", "SplitMix64::f64", per, || {
        let mut t = Task::new(BATCH as f64, floats(SplitMix64::new(SEED)));
        t.r(
            "rand_xoshiro",
            "SplitMix64 with rand's f64 (53 bits): the same method",
            rand_floats(rand_xoshiro::SplitMix64::seed_from_u64(SEED)),
        );
        #[cfg(has_boost)]
        t.r(
            "boost-random",
            "splitmix64 with uniform_01<double>",
            c_fill(unsafe { crate::c::r_boost_splitmix_new(SEED) }, crate::c::r_boost_splitmix_f64, f2f),
        );
        t
    }));

    // ---------------------------------------------------------------- below
    for (label, n) in [("n=1000", 1000u64), ("n=10^12", 1_000_000_000_000)] {
        v.push(
            TaskDef::new("random", "below", &format!("{label}, Xoshiro256; {per}"), move || {
                let mut g = Xoshiro256::new(SEED);
                let mut buf = vec![0u64; BATCH];
                let mut t = Task::new(
                    BATCH as f64,
                    each(move || {
                        for w in buf.iter_mut() {
                            *w = g.below(n);
                        }
                        black_box(&mut buf)[BATCH - 1] as f64
                    }),
                );
                let mut g = rand_xoshiro::Xoshiro256StarStar::seed_from_u64(SEED);
                let mut buf = vec![0u64; BATCH];
                t.r(
                    "rand",
                    "random_range(0..n) of Xoshiro256StarStar",
                    each(move || {
                        for w in buf.iter_mut() {
                            *w = g.random_range(0..n);
                        }
                        black_box(&mut buf)[BATCH - 1] as f64
                    }),
                );
                #[cfg(has_boost)]
                {
                    let e = unsafe { crate::c::r_boost_xoshiro_new(SEED) };
                    let mut buf = vec![0u64; BATCH];
                    t.r(
                        "boost-random",
                        "uniform_int_distribution of xoshiro256mm",
                        each(move || {
                            unsafe { crate::c::r_boost_xoshiro_below(e, n, buf.as_mut_ptr(), BATCH) };
                            black_box(&mut buf)[BATCH - 1] as f64
                        }),
                    );
                }
                #[cfg(has_gsl)]
                {
                  // gsl_rng_uniform_int cannot exceed the generator's range of 32 bits
                  if n < 1 << 32 {
                    let e = unsafe { crate::c::r_gsl_rng_new(0, SEED) };
                    let mut buf = vec![0u64; BATCH];
                    t.r(
                        "gsl",
                        &format!("gsl_rng_uniform_int of {GSL_MT}"),
                        each(move || {
                            unsafe { crate::c::r_gsl_rng_below(e, n, buf.as_mut_ptr(), BATCH) };
                            black_box(&mut buf)[BATCH - 1] as f64
                        }),
                    );
                  }
                }
                t
            })
            .py(&format!("rng:below:{n}")),
        );
    }

    // ---------------------------------------------------------------- shuffle
    for (label, n) in [("n=100", 100usize), ("n=10^4", 10_000), ("n=10^6", 1_000_000)] {
        v.push(
            TaskDef::new("random", "shuffle", &format!("{label} u64, Xoshiro256; per element"), move || {
                let mut g = Xoshiro256::new(SEED);
                let mut buf: Vec<u64> = (0..n as u64).collect();
                let mut t = Task::new(
                    n as f64,
                    each(move || {
                        g.shuffle(&mut buf);
                        black_box(&mut buf)[0] as f64
                    }),
                );
                let mut g = rand_xoshiro::Xoshiro256StarStar::seed_from_u64(SEED);
                let mut buf: Vec<u64> = (0..n as u64).collect();
                t.r(
                    "rand",
                    "SliceRandom::shuffle of Xoshiro256StarStar",
                    each(move || {
                        buf.shuffle(&mut g);
                        black_box(&mut buf)[0] as f64
                    }),
                );
                #[cfg(has_gsl)]
                {
                    let e = unsafe { crate::c::r_gsl_rng_new(0, SEED) };
                    let mut buf: Vec<u64> = (0..n as u64).collect();
                    t.r(
                        "gsl",
                        &format!("gsl_ran_shuffle of {GSL_MT}"),
                        each(move || {
                            unsafe { crate::c::r_gsl_shuffle(e, buf.as_mut_ptr(), n) };
                            black_box(&mut buf)[0] as f64
                        }),
                    );
                }
                t
            })
            .py(&format!("rng:shuffle:{n}")),
        );
    }
}
