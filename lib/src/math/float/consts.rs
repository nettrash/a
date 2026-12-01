//! The constants π, `e`, `ln 2`, Euler's `γ`, Catalan's `G` and `ln 10`, correctly rounded to any
//! precision.
//!
//! Each constant `C` is computed as a fixed-point number `X ≈ C·2^w`, within less than 2 units
//! (`|C·2^w - X| < 2`), and rounded straight from the bits of `X` when they decide the rounding
//! ([`decide`]), by Ziv's strategy otherwise ([`ziv`]). Up to 16,384 bits after the
//! point `X` is `floor(C·2^w)` itself, cut from a table; beyond, it comes from a series summed by
//! binary splitting (the numbers' [`Series`]):
//!
//! - π by the Chudnovskys' series (1988), 47.11 bits a term,
//!   `π = 426880 √10005 / Σ_(k ≥ 0) (-1)^k (6k)! (13591409 + 545140134 k) / ((3k)! (k!)³ 640320^(3k))`;
//! - `e = Σ_(k ≥ 0) 1/k!`;
//! - `ln 2` by Zuniga's Ramanujan-type series (2025, Eq. 18), 11.92 bits a term,
//!   `ln 2 = (1/2160) Σ_(k ≥ 0) (1497 + 1794 k) Π_(j ≤ k) j (2j - 1) / (216 (6j + 1)(6j + 5))`;
//! - `G` by the Hessami Pilehroods' short series (2010), 7.51 bits a term,
//!   `G = (1/2) Σ_(k ≥ 1) (580k² - 184k + 15) / (9 (6k - 1)²(6k - 5)²) Π_(j < k) 32 j³ (2j - 1) / (9 (6j - 1)²(6j - 5)²)`;
//! - `γ` by the Brent–McMillan algorithm ([`euler`]);
//! - `ln 10 = 3 ln 2 + ln(5/4)`, `ln(5/4)` by Zuniga's series for `log(u/v)`.
//!
//! The last fixed-point value computed of each constant is kept, up to `2^27` bits after
//! the point, in a cache shared by the threads (that of the numbers' constants): a shorter one is cut from it, by
//! `floor(X 2^-d)`, which stays within 2 units (`|C 2^(w-d) - floor(X 2^-d)| < 2·2^-d + 1 ≤ 2` for
//! `d ≥ 1`), so that repeated calls, and the calls of the functions' Ziv loops, cost a copy.

mod euler;
mod tables;

use super::limbs;
use super::ziv::{Approx, guard, ziv};
use super::{BigFloat, Kind, Mant, Round};
use crate::math::numbers::consts::{
    Constant, Poly, Series, fixed, fixed_ratio, forget_local, shifted, with_value,
};
use core::cmp::Ordering;

/// The constants of the floats beyond π and `ln 2`, which the numbers compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Other {
    E,
    Euler,
    Catalan,
    Ln10,
}

impl Other {
    /// The table, `floor(C·2^16384)·2^z`, and `z`: shifted so that its top bit is the top bit of
    /// its top limb.
    pub(crate) fn table(self) -> (&'static [u64], u64) {
        match self {
            Other::E => (&E_TABLE, 62),
            Other::Euler => (&tables::EULER, 0),
            Other::Catalan => (&tables::CATALAN, 0),
            Other::Ln10 => (&LN10_TABLE, 62),
        }
    }

    /// `X` with `|C·2^w - X| < 2`, from the series.
    pub(crate) fn compute(self, w: u64) -> Vec<u64> {
        match self {
            Other::E => e_series(w),
            Other::Euler => euler::gamma(w, |w| fixed(Constant::Ln2, w).0),
            Other::Catalan => catalan_series(w),
            Other::Ln10 => ln10_series(w),
        }
    }
}

/// `e`.
const E: Constant = Constant::Float(Other::E);
/// Euler's `γ`.
const EULER: Constant = Constant::Float(Other::Euler);
/// Catalan's `G`.
const CATALAN: Constant = Constant::Float(Other::Catalan);
/// `ln 10`.
const LN10: Constant = Constant::Float(Other::Ln10);

/// `floor(e 2^16384)·2^62`.
static E_TABLE: [u64; 257] = shifted(&tables::E, 62);

/// `floor(ln 10 · 2^16384)·2^62`.
static LN10_TABLE: [u64; 257] = shifted(&tables::LN10, 62);

/// Whether the bits `lo..hi` of `x` (`hi - lo ≥ 1`, `hi ≤ bits(x)`) are not all equal.
fn mixed(x: &[u64], lo: u64, hi: u64) -> bool {
    let first = limbs::bit(x, hi - 1);
    let fill = if first { u64::MAX } else { 0 };
    let mut top = hi;
    while top > lo {
        // The bits `max(lo, 64 i)..top` of the limb `i` holding bit `top - 1`.
        let i = (top - 1) / 64;
        let base = 64 * i;
        let from = lo.max(base);
        let width = top - from;
        let mask = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width) - 1) << (from - base)
        };
        if (x[i as usize] ^ fill) & mask != 0 {
            return true;
        }
        top = from;
    }
    false
}

/// The correct rounding of a positive constant `v` known within `|v - X 2^-w| < 2^(k-w)`, when the
/// bits of `X` decide it: with `d` bits of `X` below its top `prec`, the bits `k + 1..d - 1` not
/// all equal keep the interval at least `2^(k+1)` units from the multiples of `2^d` (the numbers of
/// the precision) and from the midpoints between them (with bit `d - 1` set, `X mod 2^d - 2^(d-1)`
/// has a bit at or above `k + 1`; clear, `2^(d-1) - X mod 2^d` likewise). No number of the
/// precision and no midpoint lies between `X` and `v`, so that `v` rounds as `X` does, which bit
/// `d - 1` decides to nearest, and never exactly: away from zero when rounded up.
fn decide(x: &[u64], w: u64, k: i128, prec: u64, round: Round) -> Option<(BigFloat, Ordering)> {
    let bits = limbs::bit_len(x);
    let d = bits.checked_sub(prec)?;
    let lo = u64::try_from(k + 1).ok()?;
    if d < lo + 2 || !mixed(x, lo, d - 1) {
        return None;
    }
    let up = match round {
        Round::Nearest => limbs::bit(x, d - 1),
        Round::Up => true,
        Round::TowardZero | Round::Down => false,
    };
    Some(rounded(x, bits, w, prec, up))
}

/// The number `floor(X 2^-d)`, `d = bits - prec`, plus one when `up`, times `2^(d - w)`, with its
/// direction (`Greater` when `up`): the top `prec` bits of `X` moved into the `n = ceil(prec/64)`
/// limbs of the mantissa by one shift of `s = bits - 64n` bits, those below the precision cleared.
fn rounded(x: &[u64], bits: u64, w: u64, prec: u64, up: bool) -> (BigFloat, Ordering) {
    let n = prec.div_ceil(64) as usize;
    let s = bits as i128 - 64 * n as i128;
    // Past two limbs, the limbs of `X` that the mantissa starts from copied into a new vector
    // (rather than zeros written first and the limbs over them).
    let (mut mant, copied) = if n > 2 && s >= 0 {
        let k = (s / 64) as usize;
        (Mant::Heap(x[k..k + n].to_vec()), true)
    } else {
        (Mant::zeroed(n), false)
    };
    let exp = rounded_into(x, bits, w, prec, up, &mut mant, copied);
    let r = BigFloat {
        prec,
        kind: Kind::Finite {
            negative: false,
            exp,
            mant,
        },
    };
    (
        r,
        if up {
            Ordering::Greater
        } else {
            Ordering::Less
        },
    )
}

/// [`rounded`] into the `n = ceil(prec/64)` limbs `mant` (which hold the `n` limbs of `X` it starts
/// from when `copied`): the exponent of the number.
#[inline(always)]
fn rounded_into(
    x: &[u64],
    bits: u64,
    w: u64,
    prec: u64,
    up: bool,
    mant: &mut [u64],
    copied: bool,
) -> i64 {
    let n = mant.len();
    debug_assert_eq!(n as u64, prec.div_ceil(64));
    let s = bits as i128 - 64 * n as i128;
    if s >= 0 {
        let (k, b) = ((s / 64) as usize, (s % 64) as u32);
        let src = &x[k..];
        // A copy, then the shift in place, from the bottom: each limb reads the next one before
        // that is shifted.
        if !copied {
            mant.copy_from_slice(&src[..n]);
        }
        if b != 0 {
            let last = src.get(n).copied().unwrap_or(0);
            for i in 0..n - 1 {
                mant[i] = mant[i] >> b | mant[i + 1] << (64 - b);
            }
            mant[n - 1] = mant[n - 1] >> b | last << (64 - b);
        }
    } else {
        debug_assert!(!copied);
        let shifted = limbs::shl(x, (-s) as u64);
        let z = n - shifted.len();
        mant[..z].fill(0);
        mant[z..].copy_from_slice(&shifted);
    }
    let unused = 64 * n as u64 - prec;
    mant[0] &= !((1u64 << unused) - 1);
    let mut exp = bits as i64 - w as i64;
    if up {
        let mut carry = true;
        let mut add = 1u64 << unused;
        for m in mant.iter_mut() {
            let (v, c) = m.overflowing_add(add);
            *m = v;
            carry = c;
            add = 1;
            if !carry {
                break;
            }
        }
        if carry {
            mant[n - 1] = 1 << 63;
            exp += 1;
        }
    }
    exp
}

/// The [`Approx`] of a constant to `w` bits after the point.
fn approx(c: Constant, w: u64) -> Approx {
    let (m, k) = fixed(c, w);
    Approx {
        negative: false,
        m,
        lsb: -i128::from(w),
        err: k - i128::from(w),
    }
}

/// π to `w` bits after the point, within `2^(1 - w)`: for the functions that need π inside their
/// working precision.
pub(crate) fn pi_approx(w: u64) -> Approx {
    approx(Constant::Pi, w)
}

/// `ln 2` to `w` bits after the point, within `2^(1 - w)`.
pub(crate) fn ln2_approx(w: u64) -> Approx {
    approx(Constant::Ln2, w)
}

/// `e` to `w` bits after the point, within `2^(1 - w)`.
pub(crate) fn e_approx(w: u64) -> Approx {
    approx(E, w)
}

/// `γ` to `w` bits after the point, within `2^(1 - w)`.
pub(crate) fn euler_approx(w: u64) -> Approx {
    approx(EULER, w)
}

/// `G` to `w` bits after the point, within `2^(1 - w)`.
pub(crate) fn catalan_approx(w: u64) -> Approx {
    approx(CATALAN, w)
}

/// `ln 10` to `w` bits after the point, within `2^(1 - w)` (`2^-w` up to 16,384 bits): for `exp10`
/// and `log10`.
pub(crate) fn ln10_approx(w: u64) -> Approx {
    approx(LN10, w)
}

/// `e = 1 + Σ_(k ≥ 1) 1/k!`, `|e 2^w - X| < 2`: `P = R = 1`, `Q(k) = k`, `c_Q = c_P = c_D = 1`; the
/// ratio of terms `1/(k+1) ≤ 1/2`. The tail below `2^-(w + 2)` and [`fixed_ratio`]'s
/// `1.25 + 1/4` give `1.75`.
fn e_series(w: u64) -> Vec<u64> {
    let series = Series {
        p: Poly(vec![1]),
        q: Poly(vec![0, 1]),
        r: Poly(vec![1]),
        ratio: 0.5,
        positive: true,
    };
    let n = series.terms(w as f64 + 2.0);
    fixed_ratio(&series, n, w, 1, 1, 1, 2)
}

/// `G` by the Pilehroods' short series in y-cruncher's form: `P(k) = 580k² - 184k + 15`,
/// `Q(k) = 9 (6k - 1)²(6k - 5)²`, `R(k) = 32 k³ (2k - 1)`, `c_Q = 0`, `c_P = 1`, `c_D = 2`; all
/// positive for `k ≥ 1`. The ratio of terms is `(P(k+1)/P(k)) R(k)/Q(k+1)`: `P(k+1) - P(k) =
/// 1160k + 396` and `P(k) ≥ 396 k²` give `P(k+1)/P(k) ≤ 1 + 2.93/k + 1/k² ≤ 4.93`, and
/// `R(k)/Q(k+1) ≤ 64 k⁴ / (11664 k⁴)`: below `1/36`. The tail below `2^-(w + 2)` and `1.25 + 1/4`
/// give `1.75`.
fn catalan_series(w: u64) -> Vec<u64> {
    let series = Series {
        p: Poly(vec![15, -184, 580]),
        q: Poly(vec![225, -3240, 14904, -23328, 11664]),
        r: Poly(vec![0, 0, 0, -32, 64]),
        ratio: 1.0 / 36.0,
        positive: true,
    };
    let n = series.terms(w as f64 + 2.0);
    fixed_ratio(&series, n, w, 1, 2, 0, 1)
}

/// `ln 10 = 3 ln 2 + ln(5/4)`, `|ln 10 · 2^w - X| < 2`: `ln 2` (from its cache) and `ln(5/4)` by
/// Zuniga's series for `log(u/v)` ([`euler::log_ratio`], 21.7 bits a term), each to `w + 3` bits
/// within 2 units, so that `3 L2 + L` is within 8 units of `2^-(w+3)`, one of `2^-w`, and its floor
/// at `w` within 2.
fn ln10_series(w: u64) -> Vec<u64> {
    let l2 = fixed(Constant::Ln2, w + 3).0;
    let l = euler::log_ratio(5, 4, w + 3);
    limbs::shr(&limbs::add(&limbs::mul(&l2, &[3]), &l), 3)
}

/// [`decide`] into the limbs `mant` of a number of the precision `prec`: the exponent and the
/// direction, or `None` (the limbs then untouched) when the bits do not decide.
fn decide_into(
    x: &[u64],
    w: u64,
    k: i128,
    prec: u64,
    round: Round,
    mant: &mut [u64],
) -> Option<(i64, Ordering)> {
    let bits = limbs::bit_len(x);
    let d = bits.checked_sub(prec)?;
    let lo = u64::try_from(k + 1).ok()?;
    if d < lo + 2 || !mixed(x, lo, d - 1) {
        return None;
    }
    let up = match round {
        Round::Nearest => limbs::bit(x, d - 1),
        Round::Up => true,
        Round::TowardZero | Round::Down => false,
    };
    let exp = rounded_into(x, bits, w, prec, up, mant, false);
    Some((
        exp,
        if up {
            Ordering::Greater
        } else {
            Ordering::Less
        },
    ))
}

/// Sets `x` to the constant `c` rounded to its precision in the mode `round`, into its limbs when
/// it has them: the direction.
fn set_const(x: &mut BigFloat, c: Constant, round: Round) -> Ordering {
    let prec = x.prec;
    if let Kind::Finite {
        negative,
        exp,
        mant,
    } = &mut x.kind
        && let Some((e, o)) = with_value(c, prec + guard(prec), |x, w, k| {
            decide_into(x, w, k, prec, round, mant)
        })
    {
        *negative = false;
        *exp = e;
        return o;
    }
    let (r, o) = self::round(c, prec, round);
    *x = r;
    o
}

/// The correct rounding of a constant.
#[track_caller]
fn round(c: Constant, prec: u64, round: Round) -> (BigFloat, Ordering) {
    let prec = BigFloat::check_prec(prec);
    // The value at `prec + guard` bits, or a longer one kept, nearly always decides; otherwise
    // Ziv's loop from there.
    if let Some(r) = with_value(c, prec + guard(prec), |x, w, k| {
        decide(x, w, k, prec, round)
    }) {
        return r;
    }
    forget_local(c);
    match c {
        Constant::Pi => ziv(prec, round, pi_approx),
        E => ziv(prec, round, e_approx),
        Constant::Ln2 => ziv(prec, round, ln2_approx),
        EULER => ziv(prec, round, euler_approx),
        CATALAN => ziv(prec, round, catalan_approx),
        LN10 => ziv(prec, round, ln10_approx),
    }
}

impl BigFloat {
    /// π rounded to `prec` bits in the mode `round`, and the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// let (p, o) = BigFloat::pi_round(53, Round::Nearest);
    /// assert_eq!(p, BigFloat::from(core::f64::consts::PI));
    /// assert_eq!(o, Ordering::Less);
    /// ```
    #[track_caller]
    pub fn pi_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(Constant::Pi, prec, round)
    }

    /// π to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::pi(24), BigFloat::from(core::f32::consts::PI));
    /// ```
    #[track_caller]
    pub fn pi(prec: u64) -> BigFloat {
        Self::pi_round(prec, Round::Nearest).0
    }

    /// `e`, the base of the natural logarithms, rounded to `prec` bits in the mode `round`, and
    /// the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// let (e, o) = BigFloat::e_round(53, Round::Down);
    /// assert_eq!(e, BigFloat::from(core::f64::consts::E));
    /// assert_eq!(o, Ordering::Less);
    /// ```
    #[track_caller]
    pub fn e_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(E, prec, round)
    }

    /// `e` to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::e(53), BigFloat::from(core::f64::consts::E));
    /// ```
    #[track_caller]
    pub fn e(prec: u64) -> BigFloat {
        Self::e_round(prec, Round::Nearest).0
    }

    /// `ln 2` rounded to `prec` bits in the mode `round`, and the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// let (l, o) = BigFloat::ln2_round(53, Round::Nearest);
    /// assert_eq!(l, BigFloat::from(core::f64::consts::LN_2));
    /// assert_eq!(o, Ordering::Less);
    /// ```
    #[track_caller]
    pub fn ln2_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(Constant::Ln2, prec, round)
    }

    /// `ln 2` to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::ln2(24), BigFloat::from(core::f32::consts::LN_2));
    /// ```
    #[track_caller]
    pub fn ln2(prec: u64) -> BigFloat {
        Self::ln2_round(prec, Round::Nearest).0
    }

    /// Euler's constant `γ = lim (H_n - ln n) = 0.5772…` rounded to `prec` bits in the mode
    /// `round`, and the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// // γ = 0.57721566490153286…, 0x1.2788cfc6fb618f4…p-1.
    /// let (g, o) = BigFloat::euler_gamma_round(53, Round::Nearest);
    /// assert_eq!(g, BigFloat::from(0.5772156649015329));
    /// assert_eq!(o, Ordering::Greater);
    /// ```
    #[track_caller]
    pub fn euler_gamma_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(EULER, prec, round)
    }

    /// Euler's constant `γ` to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::euler_gamma(24), BigFloat::from(0.5772157f32));
    /// ```
    #[track_caller]
    pub fn euler_gamma(prec: u64) -> BigFloat {
        Self::euler_gamma_round(prec, Round::Nearest).0
    }

    /// Catalan's constant `G = Σ_(k ≥ 0) (-1)^k / (2k + 1)² = 0.9159…` rounded to `prec` bits in
    /// the mode `round`, and the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// // G = 0.91596559417721901…
    /// let (g, o) = BigFloat::catalan_round(53, Round::Down);
    /// assert_eq!(g, BigFloat::from(0.915965594177219));
    /// assert_eq!(o, Ordering::Less);
    /// ```
    #[track_caller]
    pub fn catalan_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(CATALAN, prec, round)
    }

    /// Catalan's constant `G` to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::catalan(24), BigFloat::from(0.91596559f32));
    /// ```
    #[track_caller]
    pub fn catalan(prec: u64) -> BigFloat {
        Self::catalan_round(prec, Round::Nearest).0
    }

    /// Sets the number to π rounded to its precision in the mode `round`, in the vector of its
    /// mantissa, and returns the direction of the rounding, as MPFR's `mpfr_const_pi (x, rnd)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// let mut x = BigFloat::zero(53);
    /// assert_eq!(x.set_pi(Round::Up), Ordering::Greater);
    /// assert_eq!(x, BigFloat::pi_round(53, Round::Up).0);
    /// ```
    pub fn set_pi(&mut self, round: Round) -> Ordering {
        set_const(self, Constant::Pi, round)
    }

    /// Sets the number to `e` rounded to its precision in the mode `round`, in the vector of its
    /// mantissa, and returns the direction of the rounding, as [`set_pi`](BigFloat::set_pi).
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    ///
    /// let mut x = BigFloat::zero(200);
    /// x.set_e(Round::Nearest);
    /// assert_eq!(x, BigFloat::e(200));
    /// ```
    pub fn set_e(&mut self, round: Round) -> Ordering {
        set_const(self, E, round)
    }

    /// Sets the number to `ln 2` rounded to its precision in the mode `round`, in the vector of
    /// its mantissa, and returns the direction of the rounding, as MPFR's `mpfr_const_log2`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    ///
    /// let mut x = BigFloat::zero(24);
    /// x.set_ln2(Round::Down);
    /// assert_eq!(x, BigFloat::ln2_round(24, Round::Down).0);
    /// ```
    pub fn set_ln2(&mut self, round: Round) -> Ordering {
        set_const(self, Constant::Ln2, round)
    }

    /// Sets the number to `ln 10` rounded to its precision in the mode `round`, in the vector of
    /// its mantissa, and returns the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    ///
    /// let mut x = BigFloat::zero(1000);
    /// x.set_ln10(Round::TowardZero);
    /// assert_eq!(x, BigFloat::ln10_round(1000, Round::TowardZero).0);
    /// ```
    pub fn set_ln10(&mut self, round: Round) -> Ordering {
        set_const(self, LN10, round)
    }

    /// Sets the number to Euler's `γ` rounded to its precision in the mode `round`, in the
    /// vector of its mantissa, and returns the direction of the rounding, as MPFR's
    /// `mpfr_const_euler`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    ///
    /// let mut x = BigFloat::zero(64);
    /// x.set_euler_gamma(Round::Nearest);
    /// assert_eq!(x, BigFloat::euler_gamma(64));
    /// ```
    pub fn set_euler_gamma(&mut self, round: Round) -> Ordering {
        set_const(self, EULER, round)
    }

    /// Sets the number to Catalan's `G` rounded to its precision in the mode `round`, in the
    /// vector of its mantissa, and returns the direction of the rounding, as MPFR's
    /// `mpfr_const_catalan`.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    ///
    /// let mut x = BigFloat::zero(113);
    /// x.set_catalan(Round::Up);
    /// assert_eq!(x, BigFloat::catalan_round(113, Round::Up).0);
    /// ```
    pub fn set_catalan(&mut self, round: Round) -> Ordering {
        set_const(self, CATALAN, round)
    }

    /// `ln 10` rounded to `prec` bits in the mode `round`, and the direction of the rounding.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::{BigFloat, Round};
    /// use core::cmp::Ordering;
    ///
    /// let (l, o) = BigFloat::ln10_round(53, Round::Nearest);
    /// assert_eq!(l, BigFloat::from(core::f64::consts::LN_10));
    /// assert_ne!(o, Ordering::Equal);
    /// ```
    #[track_caller]
    pub fn ln10_round(prec: u64, round: Round) -> (BigFloat, Ordering) {
        self::round(LN10, prec, round)
    }

    /// `ln 10` to nearest at `prec` bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::float::BigFloat;
    ///
    /// assert_eq!(BigFloat::ln10(24), BigFloat::from(core::f32::consts::LN_10));
    /// ```
    #[track_caller]
    pub fn ln10(prec: u64) -> BigFloat {
        Self::ln10_round(prec, Round::Nearest).0
    }
}
