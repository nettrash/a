//! Floats of up to 1,920 bits for the reduction of a huge argument of the Jacobi functions modulo
//! `2K`: `±0.m·2^exp` with the mantissa `m` in `n` limbs, its top bit set, and every result
//! truncated to them.
//!
//! A sum, a difference of numbers of one sign's cancellation aside, and a product are within one
//! unit of the last place of the exact result; a reciprocal, a quotient and a square root, by
//! Newton's iteration from a seed in `f64`, within a few. The reduction works with 64 bits more
//! than it needs, which those errors do not reach.

/// The most limbs of a mantissa: 1,920 bits, the 1,730 that the largest arguments take and the
/// working bits.
pub(super) const MAX: usize = 30;

/// `floor(π/4 · 2^1920)`, the least significant limb first: `π = 0.m·2^2`. From mpmath's π and,
/// apart, Machin's formula in integers.
const PI_OVER_4: [u64; MAX] = [
    0x15728e5a8aaac42d,
    0x15d2261898fa0510,
    0x3995497cea956ae5,
    0xde2bcbf695581718,
    0xb5c55df06f4c52c9,
    0x9b2783a2ec07a28f,
    0xe39e772c180e8603,
    0x32905e462e36ce3b,
    0xf1746c08ca18217c,
    0x670c354e4abc9804,
    0x9ed529077096966d,
    0x1c62f356208552bb,
    0x83655d23dca3ad96,
    0x69163fa8fd24cf5f,
    0x98da48361c55d39a,
    0xc2007cb8a163bf05,
    0x49286651ece45b3d,
    0xae9f24117c4b1fe6,
    0xee386bfb5a899fa5,
    0x0bff5cb6f406b7ed,
    0xf44c42e9a637ed6b,
    0xe485b576625e7ec6,
    0x4fe1356d6d51c245,
    0x302b0a6df25f1437,
    0xef9519b3cd3a431b,
    0x514a08798e3404dd,
    0x020bbea63b139b22,
    0x29024e088a67cc74,
    0xc4c6628b80dc1cd1,
    0xc90fdaa22168c234,
];

/// `±0.m·2^exp`, or zero (`m` all zero); the limbs of `m` in use are the top `n` of the array.
#[derive(Clone, Copy)]
pub(super) struct Wide {
    neg: bool,
    exp: i64,
    m: [u64; MAX],
}

/// The arithmetic of [`Wide`] numbers of `n` limbs.
#[derive(Clone, Copy)]
pub(super) struct Limbs(pub(super) usize);

impl Wide {
    const ZERO: Wide = Wide {
        neg: false,
        exp: 0,
        m: [0; MAX],
    };

    /// Whether the number is zero.
    #[inline(always)]
    pub(super) fn is_zero(&self) -> bool {
        self.m[MAX - 1] == 0
    }

    /// The exponent: the number is in `[2^(exp - 1), 2^exp)` in absolute value, if not zero.
    #[inline(always)]
    pub(super) fn exponent(&self) -> i64 {
        self.exp
    }

    /// `x`, exactly; `x` finite.
    pub(super) fn from_f64(x: f64) -> Wide {
        let bits = x.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1 << 52) - 1);
        // x = mant · 2^(e2), mant an integer below 2^53.
        let (mant, e2) = if e == 0 {
            (frac, -1074)
        } else {
            (frac | 1 << 52, e - 1075)
        };
        if mant == 0 {
            return Wide::ZERO;
        }
        let lz = mant.leading_zeros();
        let mut m = [0; MAX];
        m[MAX - 1] = mant << lz;
        Wide {
            neg: x < 0.0,
            exp: e2 + 64 - i64::from(lz),
            m,
        }
    }

    /// The nearest `f64`, ties to even; the number within the range of the normal floats.
    pub(super) fn to_f64(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let top = self.m[MAX - 1];
        let mut mant = top >> 11;
        let half = top >> 10 & 1 == 1;
        let rest = top & 0x3ff != 0 || self.m[..MAX - 1].iter().any(|&x| x != 0);
        if half && (rest || mant & 1 == 1) {
            mant += 1;
        }
        // mant · 2^(exp - 53), with mant up to 2^53: both factors exact.
        let scale = f64::from_bits(((self.exp - 53 + 1023) as u64) << 52);
        debug_assert!((1..2047).contains(&(self.exp - 53 + 1023)));
        let v = mant as f64 * scale;
        if self.neg { -v } else { v }
    }

    /// `-x`.
    #[inline(always)]
    pub(super) fn neg(mut self) -> Wide {
        self.neg = !self.neg && !self.is_zero();
        self
    }

    /// `x / 2`.
    #[inline(always)]
    pub(super) fn half(mut self) -> Wide {
        self.exp -= 1;
        self
    }
}

impl Limbs {
    /// The limbs in use, the least significant first.
    #[inline(always)]
    fn used<'a>(&self, x: &'a Wide) -> &'a [u64] {
        &x.m[MAX - self.0..]
    }

    /// 1.
    #[inline(always)]
    pub(super) fn one(&self) -> Wide {
        Wide::from_f64(1.0)
    }

    /// π, truncated.
    #[inline(always)]
    pub(super) fn pi(&self) -> Wide {
        let mut m = [0; MAX];
        m[MAX - self.0..].copy_from_slice(&PI_OVER_4[MAX - self.0..]);
        Wide {
            neg: false,
            exp: 2,
            m,
        }
    }

    /// `|a|` shifted down by `d` bits, truncated.
    fn shifted(&self, a: &Wide, d: u64) -> [u64; MAX] {
        let n = self.0;
        let mut r = [0; MAX];
        let (k, b) = ((d / 64) as usize, (d % 64) as u32);
        if k >= n {
            return r;
        }
        let src = self.used(a);
        for i in 0..n - k {
            let lo = src[i + k] >> b;
            let hi = if b > 0 && i + k + 1 < n {
                src[i + k + 1] << (64 - b)
            } else {
                0
            };
            r[MAX - n + i] = lo | hi;
        }
        r
    }

    /// The number of the sign `neg`, the exponent `exp` and the mantissa `m`, which need not be
    /// normalised: shifted up until its top bit is set.
    fn normalised(&self, neg: bool, exp: i64, m: [u64; MAX]) -> Wide {
        let n = self.0;
        let limbs = &m[MAX - n..];
        let Some(top) = limbs.iter().rposition(|&x| x != 0) else {
            return Wide::ZERO;
        };
        let (k, b) = (n - 1 - top, limbs[top].leading_zeros());
        let mut r = [0; MAX];
        for i in k..n {
            let hi = limbs[i - k] << b;
            let lo = if b > 0 && i > k {
                limbs[i - k - 1] >> (64 - b)
            } else {
                0
            };
            r[MAX - n + i] = hi | lo;
        }
        Wide {
            neg,
            exp: exp - 64 * k as i64 - i64::from(b),
            m: r,
        }
    }

    /// `a + b`.
    pub(super) fn add(&self, a: &Wide, b: &Wide) -> Wide {
        if a.is_zero() {
            return *b;
        }
        if b.is_zero() {
            return *a;
        }
        let n = self.0;
        // x the one of the larger exponent.
        let (x, y) = if a.exp >= b.exp { (a, b) } else { (b, a) };
        let ys = self.shifted(y, (x.exp - y.exp) as u64);
        let (xm, ym) = (&x.m[MAX - n..], &ys[MAX - n..]);
        let mut r = [0; MAX];
        if x.neg == y.neg {
            let mut carry = false;
            for i in 0..n {
                let (s, c1) = xm[i].overflowing_add(ym[i]);
                let (s, c2) = s.overflowing_add(u64::from(carry));
                r[MAX - n + i] = s;
                carry = c1 || c2;
            }
            if !carry {
                return Wide {
                    neg: x.neg,
                    exp: x.exp,
                    m: r,
                };
            }
            // One bit down, the carry in at the top.
            let t = Wide {
                neg: false,
                exp: 0,
                m: r,
            };
            let mut m = self.shifted(&t, 1);
            m[MAX - 1] |= 1 << 63;
            return Wide {
                neg: x.neg,
                exp: x.exp + 1,
                m,
            };
        }
        // The difference of the magnitudes, the larger first.
        let x_larger = xm.iter().rev().cmp(ym.iter().rev()).is_ge();
        let (big, small) = if x_larger { (xm, ym) } else { (ym, xm) };
        let mut borrow = false;
        for i in 0..n {
            let (d, b1) = big[i].overflowing_sub(small[i]);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            r[MAX - n + i] = d;
            borrow = b1 || b2;
        }
        self.normalised(x.neg == x_larger, x.exp, r)
    }

    /// `a - b`.
    #[inline(always)]
    pub(super) fn sub(&self, a: &Wide, b: &Wide) -> Wide {
        self.add(a, &b.neg())
    }

    /// `a·b`.
    pub(super) fn mul(&self, a: &Wide, b: &Wide) -> Wide {
        if a.is_zero() || b.is_zero() {
            return Wide::ZERO;
        }
        let n = self.0;
        let (am, bm) = (self.used(a), self.used(b));
        let mut p = [0u64; 2 * MAX];
        for i in 0..n {
            let mut carry = 0u128;
            for j in 0..n {
                let t = u128::from(am[i]) * u128::from(bm[j]) + u128::from(p[i + j]) + carry;
                p[i + j] = t as u64;
                carry = t >> 64;
            }
            p[i + n] = carry as u64;
        }
        // The top n limbs, a bit up when the product of two mantissas in [1/2, 1) is below 1/2.
        let up = p[2 * n - 1] >> 63 == 0;
        let mut m = [0; MAX];
        for i in 0..n {
            m[MAX - n + i] = if up {
                p[n + i] << 1 | p[n + i - 1] >> 63
            } else {
                p[n + i]
            };
        }
        Wide {
            neg: a.neg != b.neg,
            exp: a.exp + b.exp - i64::from(up),
            m,
        }
    }

    /// The steps of Newton's iteration that take a seed good to 50 bits to the `n` limbs.
    #[inline(always)]
    fn steps(&self) -> u32 {
        let mut bits = 50;
        let mut k = 0;
        while bits < 64 * self.0 + 8 {
            bits *= 2;
            k += 1;
        }
        k
    }

    /// `|a|` as `f·2^e` with `f` in `[1/2, 1)`, truncated to an `f64`.
    #[inline(always)]
    fn lead(a: &Wide) -> (f64, i64) {
        ((a.m[MAX - 1] >> 11) as f64 / 9_007_199_254_740_992.0, a.exp)
    }

    /// `1/a` for `a` not zero: `x ← x + x(1 − a x)`.
    #[inline(always)]
    pub(super) fn recip(&self, a: &Wide) -> Wide {
        let (f, e) = Self::lead(a);
        let mut x = Wide::from_f64(1.0 / f);
        x.exp -= e;
        x.neg = a.neg;
        let one = self.one();
        for _ in 0..self.steps() {
            let t = self.sub(&one, &self.mul(a, &x));
            x = self.add(&x, &self.mul(&x, &t));
        }
        x
    }

    /// `a / b` for `b` not zero.
    #[inline(always)]
    pub(super) fn div(&self, a: &Wide, b: &Wide) -> Wide {
        self.mul(a, &self.recip(b))
    }

    /// `√a` for `a > 0`: `a·y` with `y = 1/√a` by `y ← y + y(1 − a y²)/2`.
    #[inline(always)]
    pub(super) fn sqrt(&self, a: &Wide) -> Wide {
        let (mut f, mut e) = Self::lead(a);
        if e % 2 != 0 {
            f *= 2.0;
            e -= 1;
        }
        let mut y = Wide::from_f64(1.0 / f.sqrt());
        y.exp -= e / 2;
        let one = self.one();
        for _ in 0..self.steps() {
            let t = self.sub(&one, &self.mul(a, &self.mul(&y, &y)));
            y = self.add(&y, &self.mul(&y, &t).half());
        }
        self.mul(a, &y)
    }

    /// The integer nearest to `a`, halves away from zero, and whether it is odd; `a` below
    /// `2^(64n - 1)` in absolute value.
    pub(super) fn round(&self, a: &Wide) -> (Wide, bool) {
        let n = self.0;
        let total = 64 * n as i64;
        if a.is_zero() || a.exp < 0 {
            return (Wide::ZERO, false);
        }
        debug_assert!(a.exp < total);
        // The bits of the fraction: those below bit `frac` of the mantissa.
        let frac = (total - a.exp) as usize;
        let mut m = a.m;
        let limbs = &mut m[MAX - n..];
        // Half a unit up, then the fraction cleared.
        let (k, b) = ((frac - 1) / 64, (frac - 1) % 64);
        let mut carry = true;
        let mut add = 1u64 << b;
        for x in limbs[k..].iter_mut() {
            let (s, c) = x.overflowing_add(add);
            *x = s;
            carry = c;
            if !c {
                break;
            }
            add = 1;
        }
        let (k, b) = (frac / 64, frac % 64);
        for x in limbs[..k.min(n)].iter_mut() {
            *x = 0;
        }
        if k < n {
            limbs[k] &= !0 << b;
        }
        let (j, exp) = if carry {
            // All ones became a power of two.
            let mut p = [0; MAX];
            p[MAX - 1] = 1 << 63;
            (p, a.exp + 1)
        } else {
            (m, a.exp)
        };
        let j = self.normalised(a.neg, exp, j);
        // The bit of the units is bit `total - exp` of the mantissa of a number that is not zero.
        let odd = !j.is_zero() && {
            let unit = (total - j.exp) as usize;
            unit < 64 * n && self.used(&j)[unit / 64] >> (unit % 64) & 1 == 1
        };
        (j, odd)
    }
}
