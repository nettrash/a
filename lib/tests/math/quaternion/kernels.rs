//! The product in the lanes of vectors (NEON on aarch64, SSE2 on x86-64) against Hamilton's
//! formula written out: the kernels add the same products in the same order with no fused
//! operation, so wherever no product overflows the two are the same to the last bit, signed
//! zeros and subnormal parts included; operands with infinite or NaN parts give the formula's
//! infinities and NaNs.

use super::common::{Rng, pow2, pow2f};
use a::math::quaternion::Quaternion;

macro_rules! formula {
    ($l:expr, $r:expr) => {{
        let (l, r) = ($l, $r);
        [
            l.w * r.w - l.x * r.x - l.y * r.y - l.z * r.z,
            l.w * r.x + l.x * r.w + l.y * r.z - l.z * r.y,
            l.w * r.y - l.x * r.z + l.y * r.w + l.z * r.x,
            l.w * r.z + l.x * r.y - l.y * r.x + l.z * r.w,
        ]
    }};
}

/// Checks `l · r` of one type against the formula.
macro_rules! check {
    ($l:expr, $r:expr) => {{
        let (l, r) = ($l, $r);
        let p = l * r;
        let got = [p.w, p.x, p.y, p.z];
        let want = formula!(l, r);
        let operands = [l.w, l.x, l.y, l.z, r.w, r.x, r.y, r.z];
        if want.iter().all(|x| x.is_finite()) {
            for k in 0..4 {
                assert_eq!(
                    got[k].to_bits(),
                    want[k].to_bits(),
                    "{l:?} · {r:?}: part {k}"
                );
            }
        } else if operands.iter().any(|x| !x.is_finite()) {
            for k in 0..4 {
                assert!(
                    got[k].is_nan() == want[k].is_nan() && (want[k].is_nan() || got[k] == want[k]),
                    "{l:?} · {r:?}: part {k} is {} for {}",
                    got[k],
                    want[k]
                );
            }
        } else {
            // Finite operands whose formula overflows: the product is taken again scaled, and
            // the parts the formula has finite are kept as they are.
            for k in 0..4 {
                if want[k].is_finite() {
                    assert_eq!(
                        got[k].to_bits(),
                        want[k].to_bits(),
                        "{l:?} · {r:?}: part {k}"
                    );
                } else {
                    assert!(
                        !got[k].is_nan() || want[k].is_nan(),
                        "{l:?} · {r:?}: part {k}"
                    );
                }
            }
        }
    }};
}

#[test]
fn random_products_are_the_formula_f64() {
    let mut r = Rng::new(0x51DE);
    let rounds = if cfg!(miri) { 200 } else { 100_000 };
    for i in 0..rounds {
        let (a, b) = (r.quaternion(), r.quaternion());
        check!(a, b);
        // Parts of every size, the subnormal ones included.
        let mut wide = |lo: f64, hi: f64| {
            Quaternion::new(
                r.log_uniform(lo, hi),
                r.log_uniform(lo, hi),
                r.log_uniform(lo, hi),
                r.log_uniform(lo, hi),
            )
        };
        let (lo, hi) = if i % 2 == 0 {
            (-540.0, 500.0)
        } else {
            (-30.0, 30.0)
        };
        let (c, d) = (wide(lo, hi), wide(lo, hi));
        check!(c, d);
        check!(a, d);
    }
}

#[test]
fn random_products_are_the_formula_f32() {
    let mut r = Rng::new(0xF32);
    let rounds = if cfg!(miri) { 200 } else { 100_000 };
    for i in 0..rounds {
        let q = r.quaternion();
        let a = Quaternion::new(q.w as f32, q.x as f32, q.y as f32, q.z as f32);
        let (lo, hi) = if i % 2 == 0 {
            (-75.0, 60.0)
        } else {
            (-10.0, 10.0)
        };
        let mut wide = || {
            Quaternion::new(
                r.log_uniform(lo, hi) as f32,
                r.log_uniform(lo, hi) as f32,
                r.log_uniform(lo, hi) as f32,
                r.log_uniform(lo, hi) as f32,
            )
        };
        let (c, d) = (wide(), wide());
        check!(c, d);
        check!(a, d);
        check!(c, a);
    }
}

#[test]
fn products_of_special_parts_are_the_formula() {
    let parts64 = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.5,
        pow2(-1074),
        -pow2(-1040),
        f64::MIN_POSITIVE,
        pow2(600),
        -pow2(1023),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let parts32 = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        1.5,
        pow2f(-149),
        -pow2f(-130),
        f32::MIN_POSITIVE,
        pow2f(70),
        -pow2f(127),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let n = parts64.len();
    // Every pair of special parts in every pair of places, the other parts ordinary.
    let step = if cfg!(miri) { 37 } else { 1 };
    for code in (0..n * n * 16).step_by(step) {
        let (i, j) = (code % n, code / n % n);
        let (at_l, at_r) = (code / (n * n) % 4, code / (n * n * 4));
        let mut l = [0.75, -1.25, 0.5, 2.0];
        let mut r = [-0.375, 1.0, 3.0, -0.625];
        l[at_l] = parts64[i];
        r[at_r] = parts64[j];
        check!(
            Quaternion::new(l[0], l[1], l[2], l[3]),
            Quaternion::new(r[0], r[1], r[2], r[3])
        );
        let mut l = [0.75f32, -1.25, 0.5, 2.0];
        let mut r = [-0.375f32, 1.0, 3.0, -0.625];
        l[at_l] = parts32[i];
        r[at_r] = parts32[j];
        check!(
            Quaternion::new(l[0], l[1], l[2], l[3]),
            Quaternion::new(r[0], r[1], r[2], r[3])
        );
    }
    // Zeros of every sign in every part: the signs of the zero parts of the product.
    for code in 0..256u32 {
        let z = |k: u32| if code >> k & 1 == 0 { 0.0f64 } else { -0.0 };
        let (l, r) = (
            Quaternion::new(z(0), z(1), z(2), z(3)),
            Quaternion::new(z(4), z(5), z(6), z(7)),
        );
        check!(l, r);
        check!(
            Quaternion::new(l.w as f32, l.x as f32, l.y as f32, l.z as f32),
            Quaternion::new(r.w as f32, r.x as f32, r.y as f32, r.z as f32)
        );
    }
}
