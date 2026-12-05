//! FLINT through csrc/refs_flint.c: a context and polynomials of one of `fmpz_mpoly`,
//! `fmpq_mpoly`, `nmod_mpoly` and `fmpz_mod_mpoly`, by the coefficient type of our ring.
//! Polynomials cross as terms (decimal texts and exponents), never in a timed part.
#![allow(clippy::unnecessary_cast)] // c_ulong is not u64 on every platform
use crate::polys::Co;
use a::math::mpoly::{MPolynomial, Order, Ring};
use std::ffi::{CStr, CString, c_char, c_int, c_long, c_ulong, c_void};
use std::rc::Rc;

type P = *mut c_void;

unsafe extern "C" {
    fn mf_have() -> c_int;
    fn mf_version() -> *const c_char;
    fn mf_ctx_new(kind: c_int, nv: c_long, ord: c_int, modulus: *const c_char) -> P;
    fn mf_new(c: P) -> P;
    fn mf_free(c: P, p: P);
    fn mf_set(c: P, p: P, n: c_long, coeffs: *const *const c_char, exps: *const c_ulong);
    fn mf_len(c: P, p: P) -> c_long;
    fn mf_term(c: P, p: P, i: c_long, exps: *mut c_ulong) -> *mut c_char;
    fn mf_str_free(s: *mut c_char);
    fn mf_mul(c: P, r: P, a: P, b: P);
    fn mf_divides(c: P, q: P, a: P, b: P) -> c_int;
    fn mf_divrem(c: P, q: P, r: P, a: P, b: P);
    fn mf_divrem_ideal(c: P, q: *mut P, r: P, a: P, b: *mut P, n: c_long);
    fn mf_pow(c: P, r: P, a: P, k: c_ulong) -> c_int;
    fn mf_derivative(c: P, r: P, a: P, v: c_long);
    fn mf_gcd(c: P, g: P, a: P, b: P) -> c_int;
    fn mf_resultant(c: P, r: P, a: P, b: P, v: c_long) -> c_int;
    fn mf_discriminant(c: P, r: P, a: P, v: c_long) -> c_int;
    fn mf_point_new(c: P, vals: *const *const c_char) -> P;
    fn mf_eval(c: P, pt: P, a: P);
    fn mf_point_value(c: P, pt: P) -> *mut c_char;
    fn mf_fac_new(c: P) -> P;
    fn mf_squarefree(c: P, f: P, a: P) -> c_int;
    fn mf_fac_len(c: P, f: P) -> c_long;
    fn mf_fac_get(c: P, f: P, i: c_long, p: P) -> c_long;
}

/// Whether FLINT was found when the harness was built.
pub fn have() -> bool {
    unsafe { mf_have() != 0 }
}

/// The reference's name in the rows.
pub fn name() -> String {
    format!("FLINT {}", unsafe { CStr::from_ptr(mf_version()) }.to_string_lossy())
}

pub struct Ctx {
    c: P,
    nv: usize,
}

impl Ctx {
    /// The context of our ring: the same variables, order and coefficients.
    pub fn of<T: Co>(ring: &Ring<T>) -> Rc<Ctx> {
        let ord = match ring.order() {
            Order::Lex => 0,
            Order::GradedLex => 1,
            Order::GradedRevLex => 2,
            other => panic!("no FLINT order for {other:?}"),
        };
        let modulus = CString::new(ring.characteristic().to_string()).unwrap();
        let nv = ring.variables();
        Rc::new(Ctx { c: unsafe { mf_ctx_new(T::KIND, nv as c_long, ord, modulus.as_ptr()) }, nv })
    }
}

pub struct Poly {
    ctx: Rc<Ctx>,
    p: P,
}

impl Drop for Poly {
    fn drop(&mut self) {
        unsafe { mf_free(self.ctx.c, self.p) }
    }
}

fn take(s: *mut c_char) -> String {
    let text = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
    unsafe { mf_str_free(s) };
    text
}

impl Poly {
    pub fn zero(ctx: &Rc<Ctx>) -> Poly {
        Poly { ctx: ctx.clone(), p: unsafe { mf_new(ctx.c) } }
    }

    /// Our polynomial, term by term.
    pub fn from<T: Co>(ctx: &Rc<Ctx>, p: &MPolynomial<T>) -> Poly {
        let out = Poly::zero(ctx);
        let mut coeffs = Vec::with_capacity(p.len());
        let mut exps: Vec<c_ulong> = Vec::with_capacity(p.len() * ctx.nv);
        for (c, e) in p.terms() {
            coeffs.push(CString::new(c.show()).unwrap());
            exps.extend(e.iter().map(|&x| x as c_ulong));
        }
        let ptrs: Vec<*const c_char> = coeffs.iter().map(|c| c.as_ptr()).collect();
        unsafe { mf_set(ctx.c, out.p, p.len() as c_long, ptrs.as_ptr(), exps.as_ptr()) };
        assert_eq!(out.len(), p.len(), "FLINT has other terms than ours");
        out
    }

    pub fn len(&self) -> usize {
        unsafe { mf_len(self.ctx.c, self.p) as usize }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// As a polynomial of ours.
    pub fn to<T: Co>(&self, ring: &Ring<T>) -> MPolynomial<T> {
        let mut e: Vec<c_ulong> = vec![0; self.ctx.nv];
        let terms: Vec<(T, Vec<u64>)> = (0..self.len())
            .map(|i| {
                let c = take(unsafe { mf_term(self.ctx.c, self.p, i as c_long, e.as_mut_ptr()) });
                (T::text(ring, &c), e.iter().map(|&x| x as u64).collect())
            })
            .collect();
        ring.from_terms(&terms)
    }

    pub fn mul(&mut self, a: &Poly, b: &Poly) {
        unsafe { mf_mul(self.ctx.c, self.p, a.p, b.p) }
    }
    pub fn divides(&mut self, a: &Poly, b: &Poly) -> bool {
        unsafe { mf_divides(self.ctx.c, self.p, a.p, b.p) != 0 }
    }
    /// `(self, r) = a divided by b`.
    pub fn divrem(&mut self, r: &mut Poly, a: &Poly, b: &Poly) {
        unsafe { mf_divrem(self.ctx.c, self.p, r.p, a.p, b.p) }
    }
    /// `(q, self) = a divided by the divisors b`.
    pub fn divrem_ideal(&mut self, q: &mut [Poly], a: &Poly, b: &[Poly]) {
        let mut qp: Vec<P> = q.iter().map(|x| x.p).collect();
        let mut bp: Vec<P> = b.iter().map(|x| x.p).collect();
        unsafe { mf_divrem_ideal(self.ctx.c, qp.as_mut_ptr(), self.p, a.p, bp.as_mut_ptr(), b.len() as c_long) }
    }
    pub fn pow(&mut self, a: &Poly, k: u64) -> bool {
        unsafe { mf_pow(self.ctx.c, self.p, a.p, k as c_ulong) != 0 }
    }
    pub fn derivative(&mut self, a: &Poly, v: usize) {
        unsafe { mf_derivative(self.ctx.c, self.p, a.p, v as c_long) }
    }
    pub fn gcd(&mut self, a: &Poly, b: &Poly) -> bool {
        unsafe { mf_gcd(self.ctx.c, self.p, a.p, b.p) != 0 }
    }
    pub fn resultant(&mut self, a: &Poly, b: &Poly, v: usize) -> bool {
        unsafe { mf_resultant(self.ctx.c, self.p, a.p, b.p, v as c_long) != 0 }
    }
    pub fn discriminant(&mut self, a: &Poly, v: usize) -> bool {
        unsafe { mf_discriminant(self.ctx.c, self.p, a.p, v as c_long) != 0 }
    }
}

/// A point of the context, and the last value taken there.
pub struct Point {
    ctx: Rc<Ctx>,
    p: P,
}

impl Point {
    pub fn new(ctx: &Rc<Ctx>, vals: &[String]) -> Point {
        let texts: Vec<CString> = vals.iter().map(|v| CString::new(v.as_str()).unwrap()).collect();
        let ptrs: Vec<*const c_char> = texts.iter().map(|c| c.as_ptr()).collect();
        Point { ctx: ctx.clone(), p: unsafe { mf_point_new(ctx.c, ptrs.as_ptr()) } }
    }
    pub fn eval(&self, a: &Poly) {
        unsafe { mf_eval(self.ctx.c, self.p, a.p) }
    }
    pub fn value(&self) -> String {
        take(unsafe { mf_point_value(self.ctx.c, self.p) })
    }
}

/// A square-free factorisation.
pub struct Factors {
    ctx: Rc<Ctx>,
    f: P,
}

impl Factors {
    pub fn new(ctx: &Rc<Ctx>) -> Factors {
        Factors { ctx: ctx.clone(), f: unsafe { mf_fac_new(ctx.c) } }
    }
    pub fn squarefree(&self, a: &Poly) -> bool {
        unsafe { mf_squarefree(self.ctx.c, self.f, a.p) != 0 }
    }
    /// The factors and their multiplicities.
    pub fn get(&self) -> Vec<(Poly, u64)> {
        (0..unsafe { mf_fac_len(self.ctx.c, self.f) })
            .map(|i| {
                let p = Poly::zero(&self.ctx);
                let e = unsafe { mf_fac_get(self.ctx.c, self.f, i, p.p) };
                (p, e as u64)
            })
            .collect()
    }
}
