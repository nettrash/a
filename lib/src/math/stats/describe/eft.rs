//! Double-double arithmetic for the descriptive statistics, by error-free transformations made
//! of additions, multiplications and divisions alone.
//!
//! No fused multiply-add is used, here or in the statistics built on this: every operation is
//! one IEEE operation, so that a statistic is the same float on every platform.

pub(super) use crate::math::special::dd::two_sum;

/// `2^e`, for `e` in `−1022..=1023`.
#[inline]
pub(super) fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `x · 2^e`, rounded once unless the result is subnormal.
pub(super) fn ldexp(mut x: f64, mut e: i32) -> f64 {
    while e > 1000 {
        x *= pow2(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= pow2(-1000);
        e += 1000;
    }
    x * pow2(e)
}

/// `⌊log₂ x⌋` of a finite `x > 0`.
#[inline]
pub(super) fn exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = (bits >> 52) as i32 & 0x7ff;
    if biased == 0 {
        // A subnormal: the place of its leading bit.
        -1011 - bits.leading_zeros() as i32
    } else {
        biased - 1023
    }
}

/// `a·b = p + e` exactly, barring overflow and underflow: Dekker's product of Veltkamp's
/// halves.
#[inline]
pub(super) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    // Veltkamp's split overflows from about 2^996: a large factor is scaled by 2^−64 first, and
    // the error scaled back.
    const BIG: f64 = 6.696_928_794_914_171e299; // 2^996
    const DOWN: f64 = 5.421_010_862_427_522e-20; // 2^−64
    const UP: f64 = 18_446_744_073_709_551_616.0; // 2^64
    let p = a * b;
    if a.abs() > BIG || b.abs() > BIG {
        if !p.is_finite() {
            return (p, 0.0);
        }
        let (a, b) = if a.abs() > BIG {
            (a * DOWN, b)
        } else {
            (a, b * DOWN)
        };
        let (_, e) = dekker(a, b);
        return (p, e * UP);
    }
    dekker(a, b)
}

/// Dekker's exact product, for factors below `2^996`.
#[inline]
fn dekker(a: f64, b: f64) -> (f64, f64) {
    let split = |x: f64| {
        let t = 134_217_729.0 * x; // 2^27 + 1
        let hi = t - (t - x);
        (hi, x - hi)
    };
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// `hi + lo`, with `|lo| ≤ ulp(hi)/2` once normalised: about 106 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Dd {
    pub hi: f64,
    pub lo: f64,
}

impl Dd {
    /// 0.
    pub(super) const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };

    /// The value `x`.
    #[inline]
    pub(super) const fn new(x: f64) -> Dd {
        Dd { hi: x, lo: 0.0 }
    }

    /// `a + b`, exactly.
    #[inline]
    pub(super) fn sum(a: f64, b: f64) -> Dd {
        let (hi, lo) = two_sum(a, b);
        Dd { hi, lo }
    }

    /// `a · b`, exactly.
    #[inline]
    pub(super) fn prod(a: f64, b: f64) -> Dd {
        let (hi, lo) = two_prod(a, b);
        Dd { hi, lo }
    }

    /// The nearest `f64`.
    #[inline]
    pub(super) fn value(self) -> f64 {
        self.hi + self.lo
    }

    /// `self · 2^e` for an `e` in `−1022..=1023`, exact unless a part overflows or becomes
    /// subnormal.
    #[inline]
    pub(super) fn scaled(self, e: i32) -> Dd {
        let s = pow2(e);
        Dd {
            hi: self.hi * s,
            lo: self.lo * s,
        }
    }

    /// `−self`.
    #[inline]
    pub(super) fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// `self + b`.
    #[inline]
    pub(super) fn add(self, b: Dd) -> Dd {
        let (s, e) = two_sum(self.hi, b.hi);
        let (t, f) = two_sum(self.lo, b.lo);
        let (s, e) = two_sum(s, e + t);
        Dd::sum(s, e + f)
    }

    /// `self + b`.
    #[inline]
    pub(super) fn add_f64(self, b: f64) -> Dd {
        let (s, e) = two_sum(self.hi, b);
        Dd::sum(s, e + self.lo)
    }

    /// `self − b`.
    #[inline]
    pub(super) fn sub(self, b: Dd) -> Dd {
        self.add(b.neg())
    }

    /// `self · b`.
    #[inline]
    pub(super) fn mul(self, b: Dd) -> Dd {
        let (p, e) = two_prod(self.hi, b.hi);
        Dd::sum(p, e + (self.hi * b.lo + self.lo * b.hi))
    }

    /// `self · b`.
    #[inline]
    pub(super) fn mul_f64(self, b: f64) -> Dd {
        let (p, e) = two_prod(self.hi, b);
        Dd::sum(p, e + self.lo * b)
    }

    /// `self²`.
    #[inline]
    pub(super) fn sqr(self) -> Dd {
        let (p, e) = two_prod(self.hi, self.hi);
        Dd::sum(p, e + 2.0 * (self.hi * self.lo))
    }

    /// `self / b`.
    #[inline]
    pub(super) fn div(self, b: Dd) -> Dd {
        let q1 = self.hi / b.hi;
        let r = self.sub(b.mul_f64(q1));
        let q2 = r.hi / b.hi;
        let r = r.sub(b.mul_f64(q2));
        let q3 = r.hi / b.hi;
        Dd::sum(q1, q2).add_f64(q3)
    }

    /// `self / b`.
    #[inline]
    pub(super) fn div_f64(self, b: f64) -> Dd {
        let q1 = self.hi / b;
        let r = self.sub(Dd::prod(q1, b));
        let q2 = r.hi / b;
        let r = r.sub(Dd::prod(q2, b));
        let q3 = r.hi / b;
        Dd::sum(q1, q2).add_f64(q3)
    }

    /// `√self`, for `self ≥ 0`.
    #[inline]
    pub(super) fn sqrt(self) -> Dd {
        if self.hi <= 0.0 {
            return Dd::new(self.hi.sqrt());
        }
        let s = self.hi.sqrt();
        let r = self.sub(Dd::prod(s, s));
        Dd::sum(s, r.hi / (2.0 * s))
    }
}

/// A sum accumulated in double-double: each term's rounding error is recovered exactly and
/// the errors are summed beside the sum (Ogita, Rump and Oishi's `Sum2`, Neumaier's sum without
/// its comparisons).
///
/// The sum `hi + lo` of `n` terms `xᵢ` is off by at most `γ²·Σ|xᵢ|`, with `γ = nε/(1 − nε)` and
/// `ε = 2⁻⁵³`: as if computed in twice the precision.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Acc {
    hi: f64,
    lo: f64,
}

impl Acc {
    /// Adds `x`.
    #[inline]
    pub(super) fn add(&mut self, x: f64) {
        let (s, e) = two_sum(self.hi, x);
        self.hi = s;
        self.lo += e;
    }

    /// Adds `x`.
    #[inline]
    pub(super) fn add_dd(&mut self, x: Dd) {
        self.add(x.hi);
        self.lo += x.lo;
    }

    /// Whether the sum overflowed, or met an infinity or a NaN.
    #[inline]
    pub(super) fn broke(&self) -> bool {
        !(self.hi.is_finite() && self.lo.is_finite())
    }

    /// The sum.
    #[inline]
    pub(super) fn total(&self) -> Dd {
        Dd::sum(self.hi, self.lo)
    }
}
