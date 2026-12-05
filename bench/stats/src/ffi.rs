//! C ABI for the Python driver (scipy_bench.py): the f64 cases' records and our batch functions,
//! and the tasks' data and our runs, so that SciPy's and NumPy's functions and ours work on the
//! same inputs in one process. One thread: the lists live in thread-local storage.
use crate::{Case, POOL, Task, TaskDef, cases64, pool, tasks};
use std::cell::RefCell;

thread_local! {
    static CASES: Vec<Case<f64>> = cases64();
    static TASKS: Vec<TaskDef> = tasks();
    static OPEN: RefCell<Option<Task>> = const { RefCell::new(None) };
}

/// Copies `s` into `buf` (at most `cap` bytes); its whole length.
unsafe fn put(s: &str, buf: *mut u8, cap: usize) -> usize {
    let n = s.len().min(cap);
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), buf, n) };
    s.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn sb_ncases() -> usize {
    CASES.with(|c| c.len())
}

/// Writes "group\top\tparams\tscipy-spec\tbound\tlabel\tnote" (spec empty when none, bound
/// empty when the case is not gated); returns its length.
/// # Safety
/// `buf` must hold `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sb_case_info(i: usize, buf: *mut u8, cap: usize) -> usize {
    CASES.with(|c| {
        let c = &c[i];
        let s = format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.group,
            c.op,
            c.params,
            c.scipy.clone().unwrap_or_default(),
            c.bound.map(|b| b.to_string()).unwrap_or_default(),
            c.label(),
            c.note
        );
        unsafe { put(&s, buf, cap) }
    })
}

/// The first `n` records of case `i` (the same sequence the Rust harness draws, cycled past
/// its pool of 16,384).
/// # Safety
/// `out` must hold `n` records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sb_case_inputs(i: usize, out: *mut [f64; 4], n: usize) {
    CASES.with(|c| {
        let p = pool(&c[i], POOL);
        let o = unsafe { std::slice::from_raw_parts_mut(out, n) };
        for (k, r) in o.iter_mut().enumerate() {
            *r = p[k % POOL];
        }
    })
}

/// Our batch function of case `i`.
/// # Safety
/// `inp` and `out` must hold `n` records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sb_case_ours(i: usize, inp: *const [f64; 4], out: *mut [f64; 4], n: usize) {
    CASES.with(|c| {
        let a = unsafe { std::slice::from_raw_parts(inp, n) };
        let b = unsafe { std::slice::from_raw_parts_mut(out, n) };
        (c[i].ours)(a, b);
    })
}

/// The units of the bound of case `i` at the records `inp` and our results `ours` (1 where the
/// bound is in plain ulps).
/// # Safety
/// `inp` and `ours` must hold `n` records, `units` `n` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sb_case_units(
    i: usize,
    inp: *const [f64; 4],
    ours: *const [f64; 4],
    units: *mut f64,
    n: usize,
) {
    CASES.with(|c| {
        let a = unsafe { std::slice::from_raw_parts(inp, n) };
        let b = unsafe { std::slice::from_raw_parts(ours, n) };
        let u = unsafe { std::slice::from_raw_parts_mut(units, n) };
        for k in 0..n {
            let v = c[i].unit.as_ref().map_or(1.0, |f| f(&a[k], &b[k]));
            u[k] = if v.is_finite() && v > 1.0 { v } else { 1.0 };
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn st_ntasks() -> usize {
    TASKS.with(|t| t.len())
}

/// Writes "group\top\tparams\tpython-spec" of task `i` (spec empty when none); its length.
/// # Safety
/// `buf` must hold `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn st_task_info(i: usize, buf: *mut u8, cap: usize) -> usize {
    TASKS.with(|t| {
        let d = &t[i];
        let s = format!("{}\t{}\t{}\t{}", d.group, d.op, d.params, d.py.clone().unwrap_or_default());
        unsafe { put(&s, buf, cap) }
    })
}

/// Builds task `i` (its data and our run) and makes it the open one. Writes
/// "items\tcheck\tdata-arrays\tnote"; its length.
/// # Safety
/// `buf` must hold `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn st_task_open(i: usize, buf: *mut u8, cap: usize) -> usize {
    let task = TASKS.with(|t| (t[i].make)());
    let s = format!("{}\t{}\t{}\t{}", task.items, task.check.code(), task.data.len(), task.note);
    OPEN.with(|o| *o.borrow_mut() = Some(task));
    unsafe { put(&s, buf, cap) }
}

#[unsafe(no_mangle)]
pub extern "C" fn st_task_close() {
    OPEN.with(|o| *o.borrow_mut() = None);
}

/// The length of the open task's data array `j`.
#[unsafe(no_mangle)]
pub extern "C" fn st_task_data_len(j: usize) -> usize {
    OPEN.with(|o| o.borrow().as_ref().unwrap().data[j].len())
}

/// The open task's data array `j`.
/// # Safety
/// `out` must hold the array's length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn st_task_data(j: usize, out: *mut f64) {
    OPEN.with(|o| {
        let o = o.borrow();
        let d = &o.as_ref().unwrap().data[j];
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), out, d.len()) };
    })
}

/// `reps` runs of ours on the open task: the time in ns, and the value into `value`.
/// # Safety
/// `value` must point to a number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn st_task_ours(reps: usize, value: *mut f64) -> f64 {
    OPEN.with(|o| {
        let mut o = o.borrow_mut();
        let (ns, v) = (o.as_mut().unwrap().ours)(reps);
        unsafe { *value = v };
        ns
    })
}
