//! The portable lanes of the transforms, for Miri and the targets without NEON, x86-64 among
//! them, where they run on the CPUs without AVX2 and the others take the lanes of `x86_64.rs`:
//! four `i32`s, each operation computing what the NEON instruction of the aarch64 lanes computes,
//! so that all give the same values, and the Chinese remainder theorem of four coefficients in
//! 64-bit integers.
//!
//! Measured on an Apple M4 Max, where the compiler vectorizes some of it, a product by this code
//! took 1.5 to 1.8 times as long as GMP 6.3's from 1024 limbs, and about four times as long as by
//! the NEON lanes.

use super::super::super::tune::tunable;
use super::{Crt, Lanes, Prime};

tunable!(
    /// From this many limbs in the shorter operand, a product is computed by the transforms; under
    /// Miri, from 250, past the products that test Toom's methods. Measured on the x86_64 runners
    /// (EPYC 7763, 9V74 and 9V45, Xeon 8573C and 6975P-C; `bench/tune`), a product by these lanes
    /// took 1.05 to 1.20 of Toom-4's time at 15,752 limbs, 0.91 to 1.09 at 33,761 and 0.99 to 1.14
    /// at 37,137, then 0.87 to 1.00 at 40,850, 0.76 to 0.91 at 44,935 and 0.73 to 0.83 at 65,787.
    ///
    /// On x86-64 the CPUs that have AVX2 and FMA take the transforms from 700 limbs, by the lanes
    /// of `f64` of `fma.rs`. Measured on the same runners and on the Xeon 6973P-C and 8370C, a
    /// product by those took 0.78 to 0.82 of Toom's time at 683 limbs on the EPYCs and 1.02 to 1.13
    /// on the Xeons, whose Toom's methods are faster, and at 1097 limbs 0.74 to 0.77 and 0.98 to
    /// 1.04; they crossed at 426 to 468 limbs on the EPYCs and at 826 to 908 on the Xeons.
    pub(in super::super) FFT_MUL = if cfg!(miri) { 250 } else { 42_000 }, avx2 = 700
);

tunable!(
    /// From this many limbs in the shorter operand, a product whose longer operand has at least
    /// twice as many is computed by the transforms. Measured on the same runners with a longer
    /// operand of twice the limbs: 1.01 to 1.19 of the time of Toom's methods at 15,127 limbs, 1.02
    /// to 1.16 at 20,132 and 0.88 to 1.02 at 22,145, then 0.83 to 0.93 at 24,359 and 0.69 to 0.79
    /// at 32,420.
    ///
    /// With AVX2 and FMA, from 450 limbs: measured on the same runners, the methods crossed at 281
    /// to 309 limbs on the EPYCs and at 542 on the Xeons; at 449 limbs the transforms took 0.76 to
    /// 0.78 of the time of Toom's methods on the former and 0.97 to 1.10 on the latter.
    pub(in super::super) FFT_MUL_UNBALANCED = if cfg!(miri) { 125 } else { 24_000 }, avx2 = 450
);

tunable!(
    /// From this many limbs, a square is computed by the transforms. Measured on the same runners:
    /// 0.99 to 1.13 of Toom-4's time at 33,761 limbs and 0.92 to 1.09 at 40,850, then 0.83 to 0.98
    /// at 44,935 and 0.78 to 0.89 at 65,787.
    ///
    /// With AVX2 and FMA, from 900 limbs: measured on the same runners, the methods crossed at 683
    /// limbs on the EPYCs and at 1326 to 1458 on the Xeons, where a square by the transforms took
    /// 0.96 to 1.01 of Toom's time at 908 limbs and, a transform of twice the points being due,
    /// 1.14 to 1.19 at 1097 and 1.05 to 1.10 at 1206 (0.84 to 0.85 and 0.77 to 0.78 on the EPYCs).
    pub(in super::super) FFT_SQR = if cfg!(miri) { 250 } else { 44_000 }, avx2 = 900
);

/// Whether the transforms overtake Toom's methods within a few hundred limbs, which is what
/// Newton's division needs of them: these lanes do not. Those of AVX2 do so from some 750 to 2800
/// limbs, and the division's thresholds have a value of their own for them (`div/newton.rs`).
pub(in super::super::super) const FAST: bool = false;

/// The lanes of the transforms on this target.
pub(super) type V = Port;

/// Four residues.
#[derive(Clone, Copy)]
pub(super) struct Port([i32; 4]);

/// The constants of a prime.
#[derive(Clone, Copy)]
pub(super) struct Constants {
    q: i32,
    v: i32,
    qinv: i32,
}

/// `a w - round(a wp / 2^31) q`, modulo `2^32`: `sqrdmulh`, `mul` and `mls`.
#[inline(always)]
fn mul(a: i32, w: i32, wp: i32, q: i32) -> i32 {
    let t = ((i64::from(a) * i64::from(wp) + (1 << 30)) >> 31) as i32;
    a.wrapping_mul(w).wrapping_sub(t.wrapping_mul(q))
}

/// `a - round(floor(a v / 2^31) / 2^28) q`: `sqdmulh`, `srshr` and `mls`.
#[inline(always)]
fn reduce(a: i32, v: i32, q: i32) -> i32 {
    let t = (i64::from(a) * i64::from(v)) >> 31;
    let t = ((t + (1 << 27)) >> 28) as i32;
    a.wrapping_sub(t.wrapping_mul(q))
}

/// `(floor(2 a b / 2^32) - floor(2 m q / 2^32)) / 2` with `m = a b qinv mod 2^32`: the
/// Montgomery product, `mul`, `sqdmulh`, `mul`, `sqdmulh` and `shsub`.
#[inline(always)]
fn mont(a: i32, b: i32, q: i32, qinv: i32) -> i32 {
    let hi = (i64::from(a) * i64::from(b)) >> 31;
    let m = a.wrapping_mul(b).wrapping_mul(qinv);
    let t = (i64::from(m) * i64::from(q)) >> 31;
    ((hi - t) >> 1) as i32
}

impl Lanes for Port {
    type C = Constants;

    #[inline(always)]
    fn consts(p: &Prime) -> Constants {
        Constants {
            q: p.q,
            v: p.v,
            qinv: p.qinv,
        }
    }

    #[inline(always)]
    unsafe fn load(p: *const i32) -> Self {
        // SAFETY: as the caller guarantees.
        Port(core::array::from_fn(|i| unsafe { *p.add(i) }))
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut i32) {
        for (i, &v) in self.0.iter().enumerate() {
            // SAFETY: as the caller guarantees.
            unsafe { *p.add(i) = v };
        }
    }

    #[inline(always)]
    unsafe fn load2(p: *const i32) -> (Self, Self) {
        // SAFETY: as the caller guarantees.
        let at = |i: usize| unsafe { *p.add(i) };
        (
            Port(core::array::from_fn(|i| at(2 * i))),
            Port(core::array::from_fn(|i| at(2 * i + 1))),
        )
    }

    #[inline(always)]
    unsafe fn load4(p: *const i32) -> (Self, Self, Self, Self) {
        // SAFETY: as the caller guarantees.
        let at = |i: usize| unsafe { *p.add(i) };
        let lane = |o: usize| Port(core::array::from_fn(|i| at(4 * i + o)));
        (lane(0), lane(1), lane(2), lane(3))
    }

    #[inline(always)]
    unsafe fn store2(a: Self, b: Self, p: *mut i32) {
        for i in 0..4 {
            // SAFETY: as the caller guarantees.
            unsafe {
                *p.add(2 * i) = a.0[i];
                *p.add(2 * i + 1) = b.0[i];
            }
        }
    }

    #[inline(always)]
    unsafe fn pair(p: *const i32) -> Self {
        // SAFETY: as the caller guarantees.
        unsafe { Port([*p, *p.add(1), 0, 0]) }
    }

    #[inline(always)]
    fn splat(x: i32) -> Self {
        Port([x; 4])
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Port(core::array::from_fn(|i| self.0[i].wrapping_add(o.0[i])))
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Port(core::array::from_fn(|i| self.0[i].wrapping_sub(o.0[i])))
    }

    #[inline(always)]
    fn mul(self, w: Self, wp: Self, c: Constants) -> Self {
        Port(core::array::from_fn(|i| {
            mul(self.0[i], w.0[i], wp.0[i], c.q)
        }))
    }

    #[inline(always)]
    fn mul_lanes<const LW: i32, const LP: i32>(self, v: Self, c: Constants) -> Self {
        let (w, wp) = (v.0[LW as usize], v.0[LP as usize]);
        Port(self.0.map(|a| mul(a, w, wp, c.q)))
    }

    #[inline(always)]
    fn reduce(self, c: Constants) -> Self {
        Port(self.0.map(|a| reduce(a, c.v, c.q)))
    }

    #[inline(always)]
    fn mont(self, o: Self, c: Constants) -> Self {
        Port(core::array::from_fn(|i| {
            mont(self.0[i], o.0[i], c.q, c.qinv)
        }))
    }

    #[inline(always)]
    fn transpose(v: [Self; 4]) -> [Self; 4] {
        core::array::from_fn(|e| Port(core::array::from_fn(|c| v[c].0[e])))
    }

    #[inline(always)]
    fn normalize(self, c: Constants) -> Self {
        Port(self.0.map(|a| a + (c.q & (a >> 31))))
    }

    #[inline(always)]
    fn constants(self, f: f64) -> Self {
        Port(self.0.map(|w| (f64::from(w) * f).round_ties_even() as i32))
    }

    #[inline(always)]
    fn rev(self) -> Self {
        let [a, b, c, d] = self.0;
        Port([d, c, b, a])
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Port(self.0.map(i32::wrapping_neg))
    }

    #[inline(always)]
    unsafe fn four<const ND: usize>(
        res: &[*const i32; 8],
        j: usize,
        c: &Crt,
        out: &mut [[u64; 8]; 4],
        o: usize,
    ) {
        // SAFETY: forwarded.
        unsafe { four::<ND>(res, j, c, out, o) }
    }
}

/// Sets `out[e][o..o + 4]` to limb `e` of the coefficients `j..j + 4` of the product, from their
/// residues in `[0, q_i)` at `res[i] + j`, as the aarch64 kernel does: `ND` digits of 32 bits,
/// each accumulated in a `u64`, the carries moved up, pairs of digits made limbs. The sums wrap
/// as the vector lanes do: the coefficients past the product's last, whose residues are not
/// scaled and may be any values, are computed and then dropped by the caller.
///
/// # Safety
///
/// The residues `j..j + 4` of each prime must be valid for reads.
#[inline(always)]
unsafe fn four<const ND: usize>(
    res: &[*const i32; 8],
    j: usize,
    c: &Crt,
    out: &mut [[u64; 8]; 4],
    o: usize,
) {
    for lane in 0..4 {
        let mut acc = [0u64; 8];
        let mut f = 0u64;
        for (i, r) in res.iter().enumerate().take(c.np) {
            // SAFETY: as the caller guarantees.
            let y = u64::from(unsafe { *r.add(j + lane) } as u32);
            f = f.wrapping_add(y * u64::from(c.ci[i]));
            for (a, &m) in acc.iter_mut().zip(&c.m[i]).take(ND) {
                *a = a.wrapping_add(y * u64::from(m));
            }
        }
        let k = f.wrapping_add(1 << 58) >> 60;
        for (a, &p) in acc.iter_mut().zip(&c.pneg).take(ND) {
            *a = a.wrapping_add(k * u64::from(p));
        }
        for d in 0..ND {
            if d + 1 < ND {
                acc[d + 1] = acc[d + 1].wrapping_add(acc[d] >> 32);
            }
            acc[d] &= 0xFFFF_FFFF;
        }
        for e in 0..ND.div_ceil(2) {
            let high = if 2 * e + 1 < ND { acc[2 * e + 1] } else { 0 };
            out[e][o + lane] = acc[2 * e] | high << 32;
        }
    }
}
