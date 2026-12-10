//! The `f64` kernels the distributions share: the standardised argument in double-double and the
//! standard normal's functions of it.

use crate::math::special::dd::{Dd, fast_two_sum, two_prod, two_sum};
use crate::math::special::erf::{erfc_f64, erfcx_f64};
use crate::math::special::gamma::kernels::exp_of_dd;
use crate::math::special::{erf_inv, erfc_inv};

/// `ln √(2π)`.
pub(crate) const LN_SQRT_2PI: Dd = Dd {
    hi: 0.918_938_533_204_672_8,
    lo: -3.878_294_158_067_241_4e-17,
};

/// `1/√2`.
const FRAC_1_SQRT_2: Dd = Dd {
    hi: core::f64::consts::FRAC_1_SQRT_2,
    lo: -4.833_646_656_726_457e-17,
};

/// `√2`.
const SQRT_2: Dd = Dd {
    hi: core::f64::consts::SQRT_2,
    lo: -9.667_293_313_452_913e-17,
};

/// `a + b` of two finite `f64`s as a double-double (exact unless the sum overflows).
#[inline]
pub(crate) fn sum(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_sum(a, b);
    Dd { hi, lo }
}

/// `a·b` of two `f64`s as a double-double (exact barring overflow and underflow).
#[inline]
pub(crate) fn prod(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_prod(a, b);
    Dd { hi, lo }
}

/// `z²/2` of a double-double `z`, as a double-double (`∞` where it overflows).
#[inline]
pub(crate) fn half_square(z: Dd) -> Dd {
    if z.hi.abs() > 1e150 {
        return Dd::new(f64::INFINITY);
    }
    let (h, e) = two_prod(z.hi, z.hi);
    let (hi, lo) = fast_two_sum(0.5 * h, 0.5 * e + z.hi * z.lo);
    Dd { hi, lo }
}

/// The standard normal distribution function `Φ(z)` of a double-double `z`:
/// `erfc(−z/√2)/2`, the low part of the argument to first order through
/// `erfc′(t)/erfc(t) = −(2/√π)/erfcx(t)` (rounded, the argument would carry its error into the
/// lower tail times `z²`).
#[inline]
pub(crate) fn norm_cdf(z: Dd) -> f64 {
    if z.hi.is_nan() {
        return f64::NAN;
    }
    if z.hi.is_infinite() {
        return if z.hi < 0.0 { 0.0 } else { 1.0 };
    }
    let t = z.mul(FRAC_1_SQRT_2).neg();
    let r = erfc_f64(t.hi);
    if t.lo == 0.0 || r == 0.0 {
        return 0.5 * r;
    }
    // 1/erfcx is 0 where erfcx overflows (t below −26.6, where erfc is 2 to the last bit).
    let c = t.lo * core::f64::consts::FRAC_2_SQRT_PI / erfcx_f64(t.hi);
    0.5 * (r - r * c)
}

/// The logarithm of the standard normal density at a double-double `z`, `−z²/2 − ln √(2π)`.
#[inline]
pub(crate) fn norm_ln_pdf(z: Dd) -> Dd {
    if z.hi.is_nan() {
        return Dd::new(f64::NAN);
    }
    let h = half_square(z);
    if h.hi == f64::INFINITY {
        return Dd::new(f64::NEG_INFINITY);
    }
    h.neg().sub(LN_SQRT_2PI)
}

/// `e^x` of a double-double that may be infinite or NaN.
#[inline]
pub(crate) fn exp(x: Dd) -> f64 {
    if x.hi == f64::NEG_INFINITY {
        0.0
    } else if x.hi == f64::INFINITY {
        f64::INFINITY
    } else {
        exp_of_dd(x)
    }
}

/// The standard normal quantile `Φ⁻¹(p)` as a double-double product `√2 · w`, `w` the inverse
/// error function's value: `−∞` at 0, `∞` at 1, NaN outside `[0, 1]`.
///
/// The centre goes through `erf_inv(2p − 1)` and the tails through `erfc_inv` of twice the
/// smaller tail, each argument exact.
#[inline]
pub(crate) fn norm_quantile(p: f64) -> Dd {
    if !(0.0..=1.0).contains(&p) {
        return Dd::new(f64::NAN);
    }
    let w = if p < 0.25 {
        -erfc_inv(2.0 * p)
    } else if p <= 0.75 {
        erf_inv(2.0 * p - 1.0)
    } else {
        erfc_inv(2.0 * (1.0 - p))
    };
    scaled_root2(w)
}

/// The standard normal inverse survival function, `Φ⁻¹(1 − q)` without the subtraction.
#[inline]
pub(crate) fn norm_isf(q: f64) -> Dd {
    if !(0.0..=1.0).contains(&q) {
        return Dd::new(f64::NAN);
    }
    let w = if q < 0.25 {
        erfc_inv(2.0 * q)
    } else if q <= 0.75 {
        -erf_inv(2.0 * q - 1.0)
    } else {
        -erfc_inv(2.0 * (1.0 - q))
    };
    scaled_root2(w)
}

/// `√2 · w` as a double-double.
#[inline]
fn scaled_root2(w: f64) -> Dd {
    if !w.is_finite() {
        return Dd::new(w);
    }
    SQRT_2.mul_f64(w)
}
