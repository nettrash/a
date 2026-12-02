//! π and `ln 2` as fixed-point numbers of any length, for the partition and Bernoulli numbers and
//! for the constants of the floats, which round them and add `e`, `γ`, `G` and `ln 10`.
//!
//! Each constant `C` is a fixed-point number `X ≈ C·2^w`, within less than 2 units
//! (`|C·2^w - X| < 2`). Up to [`TABLE_BITS`] bits after the point `X` is `floor(C·2^w)` itself, cut
//! from a table; beyond, it comes from a series summed by binary splitting ([`series`]):
//!
//! - π by the Chudnovskys' series (1988), 47.11 bits a term,
//!   `π = 426880 √10005 / Σ_(k ≥ 0) (-1)^k (6k)! (13591409 + 545140134 k) / ((3k)! (k!)³ 640320^(3k))`;
//! - `ln 2` by Zuniga's Ramanujan-type series (2025, Eq. 18), 11.92 bits a term,
//!   `ln 2 = (1/2160) Σ_(k ≥ 0) (1497 + 1794 k) Π_(j ≤ k) j (2j - 1) / (216 (6j + 1)(6j + 5))`.
//!
//! The last fixed-point value computed of each constant is kept, up to [`CACHE_BITS`] bits after
//! the point, in a cache shared by the threads ([`Cache`]): a shorter one is cut from it, by
//! `floor(X 2^-d)`, which stays within 2 units (`|C 2^(w-d) - floor(X 2^-d)| < 2·2^-d + 1 ≤ 2` for
//! `d ≥ 1`), so that repeated calls, and the calls of the functions' Ziv loops, cost a copy.

pub(crate) mod limbs;
mod num;
mod series;

use crate::math::numbers::{ByteOrder, Number};
use num::sqrt_fixed;
pub(crate) use num::{Cut, Num, quotient};
pub(crate) use series::{Poly, Series};
use std::sync::{Arc, Mutex};

/// The bits after the point of the tables of the constants: `floor(C·2^16384)`.
pub(crate) const TABLE_BITS: u64 = 16_384;

/// The most bits after the point of a value the [`Cache`] keeps: `2^27`, 16 MiB a constant, 96 MiB
/// for the six at most. A longer value is computed at each call (its computation needs several
/// times as much memory for a while).
pub(crate) const CACHE_BITS: u64 = 1 << 27;

/// The constants: π and `ln 2` here, and those of the floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Constant {
    Pi,
    Ln2,
    #[cfg(feature = "float")]
    Float(crate::math::float::consts::Other),
}

/// The slots of the [`Cache`]: π, `ln 2` and the four constants of the floats.
const SLOTS: usize = 6;

impl Constant {
    /// The table, `floor(C·2^TABLE_BITS)·2^z`, and `z`: shifted so that its top bit is the top bit
    /// of its top limb.
    fn table(self) -> (&'static [u64], u64) {
        match self {
            Constant::Pi => (&PI_TABLE, 62),
            Constant::Ln2 => (crate::math::numbers::LN2_TABLE, 0),
            #[cfg(feature = "float")]
            Constant::Float(c) => c.table(),
        }
    }

    /// `X` with `|C·2^w - X| < 2`, from the series.
    fn compute(self, w: u64) -> Vec<u64> {
        match self {
            Constant::Pi => pi_series(w),
            Constant::Ln2 => ln2_series(w),
            #[cfg(feature = "float")]
            Constant::Float(c) => c.compute(w),
        }
    }

    /// The index of the constant's slot.
    fn index(self) -> usize {
        match self {
            Constant::Pi => 0,
            Constant::Ln2 => 1,
            #[cfg(feature = "float")]
            Constant::Float(c) => 2 + c as usize,
        }
    }

    /// The constant's slot in the [`Cache`].
    fn slot(self) -> &'static Cache {
        static CACHES: [Cache; SLOTS] = [const { Mutex::new(None) }; SLOTS];
        &CACHES[self.index()]
    }
}

/// `t·2^z` in `N` limbs, for `0 < z < 64`, at compile time.
pub(crate) const fn shifted<const N: usize>(t: &[u64], z: u32) -> [u64; N] {
    let mut r = [0u64; N];
    let mut i = 0;
    while i < N {
        let lo = if i > 0 { t[i - 1] >> (64 - z) } else { 0 };
        let hi = if i < t.len() { t[i] << z } else { 0 };
        r[i] = hi | lo;
        i += 1;
    }
    r
}

/// `floor(π 2^16384)·2^62`: the top bit of `π`'s integer part 3 at the top.
static PI_TABLE: [u64; 257] = shifted(crate::math::numbers::PI_FULL, 62);

/// The value of a constant kept: `X` to `w` bits after the point, `|C·2^w - X| < 2`, held as
/// `X·2^z` with its top bit at the top of its top limb, so that a rounding of it copies limbs
/// without shifting them.
struct Kept {
    w: u64,
    z: u64,
    x: Vec<u64>,
}

/// The [`Kept`] value of a constant, if any.
type Cache = Mutex<Option<Arc<Kept>>>;

/// A fixed-point value of a constant at `w` bits after the point, `|C·2^w - X| < 2^k`: the table,
/// or a value of the [`Cache`], or one computed.
struct Value {
    x: Shared,
    w: u64,
    k: i128,
}

/// The limbs of a [`Value`].
enum Shared {
    Table(&'static [u64]),
    Owned(Vec<u64>),
    Cached(Arc<Kept>),
}

impl Value {
    fn limbs(&self) -> &[u64] {
        match &self.x {
            Shared::Table(x) => x,
            Shared::Owned(x) => x,
            Shared::Cached(v) => &v.x,
        }
    }
}

std::thread_local! {
    /// Each thread's reference to the kept value of each constant, as it last read it: a value
    /// long enough is read from here without the cache's lock or a count of its references. A
    /// shorter one is replaced on the next read of the cache, so that a thread holds at most one
    /// value of each constant (freed when the thread ends, or the cache and every thread let go).
    static LOCAL: core::cell::RefCell<[Option<Arc<Kept>>; SLOTS]> =
        const { core::cell::RefCell::new([const { None }; SLOTS]) };
}

/// Lets go of the thread's reference to the kept value of `c`, after a value that did not decide:
/// Ziv's loop may keep a longer one, which the next read then takes from the cache.
#[cfg(feature = "float")]
#[cold]
pub(crate) fn forget_local(c: Constant) {
    LOCAL.with_borrow_mut(|l| l[c.index()] = None);
}

/// `f` of a value of `c` to at least `w` bits after the point, as [`value`] gives it (its limbs,
/// its bits after the point and the exponent of its error): the table, or the thread's reference
/// to the kept value when it is long enough, borrowed with no lock; [`value`] otherwise, its kept
/// value then the thread's.
#[cfg(feature = "float")]
#[inline]
pub(crate) fn with_value<R>(c: Constant, w: u64, f: impl FnOnce(&[u64], u64, i128) -> R) -> R {
    if w <= TABLE_BITS {
        let (x, z) = c.table();
        return f(x, TABLE_BITS + z, i128::from(z));
    }
    let mut f = Some(f);
    let hit = LOCAL.with_borrow(|l| {
        let v = l[c.index()].as_ref().filter(|v| v.w >= w)?;
        let f = f.take().expect("called once");
        Some(f(&v.x, v.w + v.z, 1 + i128::from(v.z)))
    });
    if let Some(r) = hit {
        return r;
    }
    let v = value(c, w);
    if let Shared::Cached(kept) = &v.x {
        LOCAL.with_borrow_mut(|l| l[c.index()] = Some(kept.clone()));
    }
    let f = f.take().expect("called once");
    f(v.limbs(), v.w, v.k)
}

/// A value of `c` to at least `w` bits after the point: the table up to [`TABLE_BITS`] (`k = 0`),
/// the cached value if it is as long, otherwise one computed (and kept when it is the longest so
/// far and not past [`CACHE_BITS`]), within 2 units (`k = 1`).
fn value(c: Constant, w: u64) -> Value {
    if w <= TABLE_BITS {
        // `|C 2^(t + z) - floor(C 2^t) 2^z| < 2^z`.
        let (x, z) = c.table();
        return Value {
            x: Shared::Table(x),
            w: TABLE_BITS + z,
            k: i128::from(z),
        };
    }
    let slot = c.slot();
    let kept = slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(v) = kept
        && v.w >= w
    {
        // `|C 2^(w + z) - X 2^z| < 2^(1 + z)`.
        return Value {
            w: v.w + v.z,
            k: 1 + i128::from(v.z),
            x: Shared::Cached(v),
        };
    }
    let x = c.compute(w);
    if w <= CACHE_BITS {
        let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
        if kept.as_ref().is_none_or(|v| v.w < w) {
            let z = u64::from(x.last().map_or(0, |t| t.leading_zeros()));
            let v = Arc::new(Kept {
                w,
                z,
                x: limbs::shl(&x, z),
            });
            *kept = Some(v.clone());
            return Value {
                w: w + z,
                k: 1 + i128::from(z),
                x: Shared::Cached(v),
            };
        }
    }
    Value {
        x: Shared::Owned(x),
        w,
        k: 1,
    }
}

/// `X ≈ C·2^w` and the exponent `k` of the bound of its error, `|C·2^w - X| < 2^k`: `floor(C·2^w)`
/// with `k = 0` up to [`TABLE_BITS`] (`floor(floor(C 2^t) 2^-(t - w)) = floor(C 2^w)`), within 2
/// units beyond (`k = 1`), cut from a longer value (`floor(X' 2^-d)` of `X'` within 2 units is
/// within `2·2^-d + 1 ≤ 2` for `d ≥ 1`).
pub(crate) fn fixed(c: Constant, w: u64) -> (Vec<u64>, i128) {
    let v = value(c, w);
    let x = v.limbs();
    // Cut, a value within 2 units stays within 2 (`k = 1`), and the table, a floor shifted by `z`,
    // gives a floor (`k = 0`) once cut by at least `z`, as `w ≤ TABLE_BITS`.
    let table = matches!(v.x, Shared::Table(_));
    let k = if v.w == w {
        v.k
    } else if table {
        0
    } else {
        1
    };
    if v.w == w {
        match v.x {
            Shared::Owned(x) => (x, k),
            _ => (x.to_vec(), k),
        }
    } else {
        (limbs::shr(x, v.w - w), k)
    }
}

/// `floor(π 2^f)` less at most 1, for the partition numbers and the Bernoulli numbers: from `X`
/// at `f + 2` bits, `|π 2^(f+2) - X| < 2`, `(X - 2)/4` lies in `(π 2^f - 1, π 2^f)`, so its floor in
/// `(π 2^f - 2, π 2^f)`.
pub(crate) fn pi_below(f: u64) -> Number {
    let (x, _) = fixed(Constant::Pi, f + 2);
    let x = limbs::sub(&x, &[2]);
    limbs::to_number(&limbs::shr(&x, 2), false, ByteOrder::LittleEndian)
}

/// π by the Chudnovskys' series, `|π 2^w - X| < 2`.
///
/// In the form of [`series`], `P(k) = (13591409 + 545140134 k) R(k)`, `R(k) = (6k - 5)(2k - 1)(6k -
/// 1)`, `Q(k) = -10939058860032000 k³`, `c_Q = 13591409`, `c_P = 1`, and `π = 426880 √10005 / S`
/// for `S = c_Q + Σ t_k = D/Q`, `D = 13591409 Q + T`. The terms' ratio is `(A + B(k+1))/(A + Bk)
/// R(k+1)/Q(k+1)`, below `2·72/10939058860032000 < 2^-46`, as `(6k-5)(2k-1)(6k-1) < 72 k³`.
///
/// With `g = w + 9`, `Y = floor(426880 Q 2^g / D)` within 1.25 of `y_N 2^g`, `y_N = 426880 Q/D`
/// ([`quotient`]), and `ρ = floor(√10005 2^g)`: `Y ρ` is within
/// `2^g (100.03 (δ 2^g + 1.25) + 0.04)` of `π 4^g`, where `δ = |y_N - π/√10005|`. As
/// `π/√10005 = 426880/S` and `S, S_N > 1.3·10^7`, `δ < 2.6·10^-9` times the tail, at most `2^-g`
/// with a tail below `2^-g`; so `Y ρ 2^-(2g - w)` is within `0.44` of `π 2^w`, and its floor
/// within `1.44`.
fn pi_series(w: u64) -> Vec<u64> {
    let g = w + 9;
    let series = Series {
        p: Poly(vec![
            -67_957_045,
            -2_100_495_856,
            23_608_573_992,
            -57_896_553_024,
            39_250_089_648,
        ]),
        q: Poly(vec![0, 0, 0, -10_939_058_860_032_000]),
        r: Poly(vec![-5, 46, -108, 72]),
        ratio: 2f64.powi(-46),
        positive: false,
    };
    let n = series.terms(g as f64);
    let (t, q) = series.sum(n, None);
    // `D = 13591409 Q + T`; `D/Q > 0`.
    let mut cut = num::Cut::new(None);
    let d = {
        let a = cut.mul(&Num::of_i128(13_591_409), &q);
        cut.add(a, t)
    };
    let qm = limbs::mul(&q.to_limbs(), &[426_880]);
    let y = quotient(&qm, i128::from(g), &d.to_limbs());
    drop(qm);
    let rho = sqrt_fixed(10_005, g);
    limbs::shr(&limbs::mul(&y, &rho), 2 * g - w)
}

/// `ln 2` by Zuniga's series (FLINT's form): `P(k) = (1497 + 1794 k) k (2k - 1) = 3588k³ + 1200k² -
/// 1497k`, `Q(k) = 216 (6k + 1)(6k + 5)`, `R(k) = k (2k - 1)`, `c_Q = 1497`, `c_P = 1`, `c_D = 2160`;
/// all positive for `k ≥ 1`. The ratio of terms `(A(k+1)/A(k)) R(k+1)/Q(k+1)` is at most
/// `(5085/3291)/3888 < 4·10^-4` (`A(k+1)/A(k)` falls from `A(2)/A(1)`, and
/// `k(2k-1)/(216 (6k+1)(6k+5)) < 1/3888`). The tail below `2^-(w + 2)` (times `c_P/c_D < 1`) and
/// `1.25 + 1/4` give `1.75`.
fn ln2_series(w: u64) -> Vec<u64> {
    let series = Series {
        p: Poly(vec![0, -1497, 1200, 3588]),
        q: Poly(vec![1080, 7776, 7776]),
        r: Poly(vec![0, -1, 2]),
        ratio: 4e-4,
        positive: true,
    };
    let n = series.terms(w as f64 + 2.0);
    fixed_ratio(&series, n, w, 1, 2160, 1497, 1)
}

/// `(c_Q Q + c_P T)/(c_D Q)` of a positive series summed over `n` terms, to `w` bits after the
/// point, the value below `2^int_bits`: within `1.25 + 1/4` units of `2^-w` of the sum's value,
/// to which the caller adds its tail.
///
/// The tree's numbers are cut to `W = w + int_bits + 40` bits; the quotient's relative error is
/// then below `(e_N + e_D + 1) 2^-W` for the error counts of the numerator and the denominator,
/// at most `1/4` unit of a result below `2^(w + int_bits)` while the counts stay below `2^37`, and
/// otherwise the sum is made again with 64 bits more (it never was, in the tests).
pub(crate) fn fixed_ratio(
    series: &Series,
    n: u64,
    w: u64,
    cp: u128,
    cd: u128,
    cq: u128,
    int_bits: u64,
) -> Vec<u64> {
    let mut extra = 40;
    loop {
        let cw = w + int_bits + extra;
        let (t, q) = series.sum(n, Some(cw));
        let mut cut = Cut::new(Some(cw));
        let c = |x: u128| Num::of_i128(x as i128);
        let num = {
            let a = cut.mul(&c(cp), &t);
            let b = cut.mul(&c(cq), &q);
            cut.add(a, b)
        };
        let den = cut.mul(&c(cd), &q);
        if let Some(x) = fixed_quotient(&num, &den, w, cw) {
            return x;
        }
        extra += 64;
    }
}

/// `num/den·2^w` within `1.25 + 1/4` units for positive numbers cut to `cw` bits, or `None` when
/// their errors would allow more than `1/4` unit (see [`fixed_ratio`]).
pub(crate) fn fixed_quotient(num: &Num, den: &Num, w: u64, cw: u64) -> Option<Vec<u64>> {
    let s = i128::from(w) + i128::from(num.e) - i128::from(den.e);
    let x = quotient(&num.m, s, &den.m);
    let units = num.err + den.err + 1;
    // `X (e_N + e_D + 1) 2^-W ≤ 2^(bits(X) + bits(units) - W) ≤ 1/4`.
    let bound = limbs::bit_len(&x) + u64::from(64 - units.leading_zeros());
    (bound + 2 <= cw).then_some(x)
}
