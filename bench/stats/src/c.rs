//! The C and C++ drivers (csrc/): GSL, Boost and the C++ standard library. Each wrapper is
//! `None` (or absent) when the build did not find its library.
use crate::{BatchFn, Dist, Op};
#[allow(unused_imports)]
use std::ffi::c_void;

#[cfg(has_boost)]
unsafe extern "C" {
    fn r_boost_dist(dist: i32, op: i32, i: *const [f64; 4], o: *mut [f64; 4], n: usize) -> i32;
    fn r_boost_dist32(dist: i32, op: i32, i: *const [f32; 4], o: *mut [f32; 4], n: usize) -> i32;
    pub fn r_boost_xoshiro_new(seed: u64) -> *mut c_void;
    pub fn r_boost_splitmix_new(seed: u64) -> *mut c_void;
    pub fn r_boost_xoshiro_u64(e: *mut c_void, out: *mut u64, n: usize);
    pub fn r_boost_xoshiro_f64(e: *mut c_void, out: *mut f64, n: usize);
    pub fn r_boost_splitmix_u64(e: *mut c_void, out: *mut u64, n: usize);
    pub fn r_boost_splitmix_f64(e: *mut c_void, out: *mut f64, n: usize);
    pub fn r_boost_xoshiro_below(e: *mut c_void, bound: u64, out: *mut u64, n: usize);
    pub fn r_boost_sample(e: *mut c_void, dist: i32, a: f64, b: f64, c: f64, out: *mut f64, n: usize) -> i32;
    pub fn r_boost_discrete_new(w: *const f64, k: usize) -> *mut c_void;
    pub fn r_boost_discrete(e: *mut c_void, t: *mut c_void, out: *mut f64, n: usize);
    pub fn r_boost_accumulate(x: *const f64, n: usize) -> f64;
}

#[cfg(has_gsl)]
unsafe extern "C" {
    pub fn r_gsl_init();
    fn r_gsl_dist(dist: i32, op: i32, i: *const [f64; 4], o: *mut [f64; 4], n: usize) -> i32;
    pub fn r_gsl_rng_new(kind: i32, seed: u64) -> *mut c_void;
    pub fn r_gsl_rng_u64(r: *mut c_void, out: *mut u64, n: usize);
    pub fn r_gsl_rng_f64(r: *mut c_void, out: *mut f64, n: usize);
    pub fn r_gsl_rng_below(r: *mut c_void, bound: u64, out: *mut u64, n: usize);
    pub fn r_gsl_shuffle(r: *mut c_void, a: *mut u64, n: usize);
    pub fn r_gsl_sample(r: *mut c_void, dist: i32, a: f64, b: f64, c: f64, out: *mut f64, n: usize) -> i32;
    pub fn r_gsl_discrete_new(w: *const f64, k: usize) -> *mut c_void;
    pub fn r_gsl_discrete(r: *mut c_void, g: *mut c_void, out: *mut f64, n: usize);
    pub fn r_gsl_mean(x: *const f64, n: usize) -> f64;
    pub fn r_gsl_variance(x: *const f64, n: usize) -> f64;
    pub fn r_gsl_skew(x: *const f64, n: usize) -> f64;
    pub fn r_gsl_kurtosis(x: *const f64, n: usize) -> f64;
    pub fn r_gsl_median(work: *mut f64, n: usize) -> f64;
    pub fn r_gsl_quantile(work: *mut f64, n: usize, p: f64) -> f64;
    pub fn r_gsl_mad0(x: *const f64, n: usize, work: *mut f64) -> f64;
    pub fn r_gsl_correlation(x: *const f64, y: *const f64, n: usize) -> f64;
    pub fn r_gsl_spearman(x: *const f64, y: *const f64, n: usize, work: *mut f64) -> f64;
    pub fn r_gsl_histogram(x: *const f64, n: usize, bins: usize, at: usize) -> f64;
    pub fn r_gsl_rstat(x: *const f64, n: usize) -> f64;
    pub fn r_gsl_fit_linear(x: *const f64, y: *const f64, n: usize) -> f64;
    pub fn r_gsl_multifit(x: *const f64, y: *const f64, n: usize, p: usize, coef: *mut f64) -> i32;
}

unsafe extern "C" {
    pub fn r_cxx_nth_element(a: *mut u64, n: usize, k: usize);
}

/// Switches GSL's error handler off (its functions then return NaN on an error).
pub fn init() {
    #[cfg(has_gsl)]
    unsafe {
        r_gsl_init()
    };
}

/// Boost.Math's function `op` of the distribution `d`, of f64 records.
#[allow(unused_variables)]
pub fn boost(d: Dist, op: Op) -> Option<BatchFn<f64>> {
    #[cfg(has_boost)]
    {
        let (d, op) = (d as i32, op as i32);
        if unsafe { r_boost_dist(d, op, std::ptr::null(), std::ptr::null_mut(), 0) } == 1 {
            return Some(Box::new(move |i: &[[f64; 4]], o: &mut [[f64; 4]]| unsafe {
                r_boost_dist(d, op, i.as_ptr(), o.as_mut_ptr(), i.len());
            }));
        }
    }
    None
}

/// Boost.Math's function `op` of the distribution `d`, of f32 records.
#[allow(unused_variables)]
pub fn boost32(d: Dist, op: Op) -> Option<BatchFn<f32>> {
    #[cfg(has_boost)]
    {
        let (d, op) = (d as i32, op as i32);
        if unsafe { r_boost_dist32(d, op, std::ptr::null(), std::ptr::null_mut(), 0) } == 1 {
            return Some(Box::new(move |i: &[[f32; 4]], o: &mut [[f32; 4]]| unsafe {
                r_boost_dist32(d, op, i.as_ptr(), o.as_mut_ptr(), i.len());
            }));
        }
    }
    None
}

/// GSL's function `op` of the distribution `d` (none of the logarithms of the densities, nor
/// the quantiles of the discrete distributions).
#[allow(unused_variables)]
pub fn gsl(d: Dist, op: Op) -> Option<BatchFn<f64>> {
    #[cfg(has_gsl)]
    {
        let (d, op) = (d as i32, op as i32);
        if unsafe { r_gsl_dist(d, op, std::ptr::null(), std::ptr::null_mut(), 0) } == 1 {
            return Some(Box::new(move |i: &[[f64; 4]], o: &mut [[f64; 4]]| unsafe {
                r_gsl_dist(d, op, i.as_ptr(), o.as_mut_ptr(), i.len());
            }));
        }
    }
    None
}
