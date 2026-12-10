//! The greatest common divisor over a prime field: the choice of the algorithm, and what
//! Brown's and Zippel's interpolations share.
//!
//! With the main variable `x₀`, the contents with respect to it are taken out (greatest common
//! divisors in fewer variables), and `Γ`, the greatest common divisor of the two leading
//! coefficients in `x₀`, is made. The interpolations then build `H = (Γ / lc g)·g` for the
//! greatest common divisor `g` of the primitive parts: at a point of the other variables where
//! `Γ` does not vanish, the monic greatest common divisor in `x₀` of the two images, times the
//! value of `Γ`, is the image of `H` whenever its degree is that of `g`, and its degree is never
//! less. The primitive part of `H` is `g`; it is accepted when it divides both operands, which
//! proves it: it is a common divisor of a degree in `x₀` that no common divisor passes.

use super::{How, Kernel, brown, content_with, dense0, from_dense0, lead0, prs, zippel};
use crate::math::mpoly::MPolynomial;
use crate::math::mpoly::coeff::{BigPrime, Coefficient, Residue, WordPrime};
use crate::math::mpoly::ring::Ring;
use crate::math::numbers::Number;
use crate::math::poly::ModPolynomial;

/// A field with fewer elements than this is not given to Zippel's algorithm by the rule: its
/// random points are zeros of what must not vanish too often.
const SPARSE_FIELD: u64 = 1 << 20;
/// How many times an interpolation starts again with other points before it gives up.
const ATTEMPTS: u64 = 3;

/// A prime field: what the interpolations need besides the ring operations.
pub(crate) trait Field: Kernel {
    /// The image of `v`.
    fn from_u64(ctx: &Self::Context, v: u64) -> Self;
    /// The number of elements where it is below `2^64`.
    fn order(ctx: &Self::Context) -> Option<u64>;
    /// The monic greatest common divisor of the polynomials in one variable of the
    /// coefficients `a` and `b`, the constant first and the last not 0; not both empty.
    fn uni_gcd(ctx: &Self::Context, a: &[Self], b: &[Self]) -> Vec<Self>;
    /// The resultant of the polynomials in one variable of the coefficients `a` and `b`,
    /// neither empty.
    fn uni_resultant(ctx: &Self::Context, a: &[Self], b: &[Self]) -> Self;
}

impl Field for u64 {
    fn from_u64(ctx: &WordPrime, v: u64) -> u64 {
        ctx.m.reduce1(v)
    }
    fn order(ctx: &WordPrime) -> Option<u64> {
        Some(ctx.p)
    }
    fn uni_gcd(ctx: &WordPrime, a: &[u64], b: &[u64]) -> Vec<u64> {
        crate::math::poly::gcd::word_gcd(ctx.p, a, b)
    }
    fn uni_resultant(ctx: &WordPrime, a: &[u64], b: &[u64]) -> u64 {
        let r = ModPolynomial::from_u64(a, ctx.p).resultant(&ModPolynomial::from_u64(b, ctx.p));
        u64::try_from(&r).expect("a residue of one word")
    }
}

/// The polynomial in one variable of the residues `a`.
fn big(ctx: &BigPrime, a: &[Residue]) -> ModPolynomial {
    let n: Vec<Number> = a.iter().map(|x| x.0.clone()).collect();
    ModPolynomial::new(&n, &ctx.p)
}

impl Field for Residue {
    fn from_u64(ctx: &BigPrime, v: u64) -> Residue {
        Residue(Number::from(v).rem_euclid(&ctx.p))
    }
    fn order(ctx: &BigPrime) -> Option<u64> {
        u64::try_from(&ctx.p).ok()
    }
    fn uni_gcd(ctx: &BigPrime, a: &[Residue], b: &[Residue]) -> Vec<Residue> {
        let g = big(ctx, a).gcd(&big(ctx, b));
        g.coeffs().into_iter().map(Residue).collect()
    }
    fn uni_resultant(ctx: &BigPrime, a: &[Residue], b: &[Residue]) -> Residue {
        Residue(big(ctx, a).resultant(&big(ctx, b)))
    }
}

/// Elements of a field that differ, as many as it has at most: `i ↦ m·i + 1` from a start
/// that the attempt and the variable choose, around the field.
pub(crate) struct Points<'a, T: Field> {
    ctx: &'a T::Context,
    order: Option<u64>,
    at: u64,
    left: u64,
}

/// The multiplier of the points: the odd integer nearest to `2^64` over the golden ratio.
const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

impl<'a, T: Field> Points<'a, T> {
    /// The points of the attempt `attempt` for the variable `j`.
    pub(crate) fn new(ctx: &'a T::Context, attempt: u64, j: usize) -> Points<'a, T> {
        let order = T::order(ctx);
        let start = attempt
            .wrapping_mul(1_000_003)
            .wrapping_add((j as u64).wrapping_mul(7919));
        Points {
            ctx,
            order,
            at: order.map_or(start, |p| start % p),
            left: order.unwrap_or(u64::MAX),
        }
    }
}

impl<T: Field> Iterator for Points<'_, T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let i = self.at;
        let value = match self.order {
            Some(p) => {
                self.at = if i + 1 == p { 0 } else { i + 1 };
                // A multiplier that the prime does not divide: a bijection of the field.
                let m = match STEP % p {
                    0 => 1,
                    m => m,
                };
                ((u128::from(i) * u128::from(m) + 1) % u128::from(p)) as u64
            }
            None => {
                self.at = i.wrapping_add(1);
                // Odd multiplier: a bijection of the words, all of them below the prime.
                i.wrapping_mul(STEP).wrapping_add(1)
            }
        };
        Some(T::from_u64(self.ctx, value))
    }
}

/// The random points of Zippel's algorithm (SplitMix64), the same for the same attempt.
pub(crate) struct Rng(u64);

impl Rng {
    /// The generator of the attempt `attempt`.
    pub(crate) fn new(attempt: u64) -> Rng {
        Rng(0x243f_6a88_85a3_08d3 ^ attempt.wrapping_mul(STEP))
    }

    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(STEP);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An element that is not 0.
    pub(crate) fn nonzero<T: Field>(&mut self, ctx: &T::Context) -> T {
        loop {
            let x = T::from_u64(ctx, self.word());
            if !x.is_zero() {
                return x;
            }
        }
    }
}

/// Why an interpolation has no image.
#[derive(Debug)]
pub(crate) enum Fail {
    /// The field has too few points.
    NoPoints,
    /// The points met were unlucky: others may do.
    Unlucky,
    /// An image of degree 0 in the main variable: the greatest common divisor of the primitive
    /// parts is 1, certainly.
    Trivial,
    /// An image does not fit the skeleton.
    Skeleton,
}

/// What an interpolation knows of its problem.
pub(crate) struct Search<'a, T: Field> {
    pub(crate) ring: &'a Ring<T>,
    /// For each variable, a bound of the degree of `H` in it.
    pub(crate) bounds: &'a [u64],
    /// Which attempt this is: it moves the points.
    pub(crate) attempt: u64,
}

/// The image of `H` where no variable but the first is left: the monic greatest common
/// divisor of `a` and `b` times the constant `gamma`.
pub(crate) fn base<T: Field>(
    ring: &Ring<T>,
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    gamma: &MPolynomial<T>,
) -> Result<MPolynomial<T>, Fail> {
    let ctx = ring.ctx();
    let (ua, ub) = (dense0(a), dense0(b));
    if ua.is_empty() && ub.is_empty() {
        return Err(Fail::Unlucky);
    }
    let mut g = T::uni_gcd(ctx, &ua, &ub);
    if g.len() <= 1 {
        return Err(Fail::Trivial);
    }
    let scale = &gamma.coeffs[0];
    for x in &mut g {
        *x = T::mul(ctx, x, scale);
    }
    Ok(from_dense0(ring, &g))
}

/// Whether the rule gives the operands to Zippel's algorithm: three variables or more and a
/// field of [`SPARSE_FIELD`] elements or more. The density of the operands does not enter:
/// measured on operands with every monomial of their boxes (15 to 17 thousand terms in four to
/// six variables), Brown's interpolation, which makes an image for every degree up to its
/// bound, took 1.7 to 1.9 times as long as Zippel's, which stops when an image changes nothing.
fn sparse<T: Field>(a: &MPolynomial<T>) -> bool {
    a.ring.variables() >= 3 && T::order(a.ring.ctx()).is_none_or(|p| p >= SPARSE_FIELD)
}

/// The greatest common divisor of `a` and `b` as [`Kernel::kernel`] takes them, over a prime
/// field.
pub(crate) fn kernel<T: Field>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    how: How,
) -> Option<MPolynomial<T>> {
    let ring = &a.ring;
    if ring.variables() == 1 {
        let g = T::uni_gcd(ring.ctx(), &dense0(a), &dense0(b));
        return Some(from_dense0(ring, &g));
    }
    let zippel = match how {
        How::Heuristic => return None,
        How::Prs => return prs::gcd(a, b, how),
        How::Brown => false,
        How::Zippel => true,
        How::Auto => sparse(a),
    };
    if zippel && let Some(g) = interpolated(a, b, how, true) {
        return Some(g);
    }
    match interpolated(a, b, how, false) {
        Some(g) => Some(g),
        None => prs::gcd(a, b, how),
    }
}

/// The greatest common divisor by interpolation, sparse or dense; `None` where the field has
/// too few points or every attempt failed.
fn interpolated<T: Field>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    how: How,
    sparse: bool,
) -> Option<MPolynomial<T>> {
    let ring = &a.ring;
    let k = ring.variables();
    let always = "an algorithm that always answers";
    let (ca, cb) = (
        content_with(a, 0, how).expect(always),
        content_with(b, 0, how).expect(always),
    );
    let a = a.div_exact(&ca).expect("the content divides");
    let b = b.div_exact(&cb).expect("the content divides");
    let c = T::gcd_of(&ca, &cb, how).expect(always);
    let gamma = T::gcd_of(&lead0(&a), &lead0(&b), how).expect(always);
    let (da, db, dg) = (
        a.degrees().expect("not zero"),
        b.degrees().expect("not zero"),
        gamma.degrees().expect("not zero"),
    );
    // deg H ≤ deg Γ + deg g, and the degree of g in a variable is at most those of a and b and
    // that of the greatest common divisor of two images in that variable alone.
    let mut rng = Rng::new(ATTEMPTS);
    let mut bounds = Vec::with_capacity(k);
    for v in 0..k {
        let mut d = da[v].min(db[v]);
        if let Some(image) = image_degree(&a, &b, v, da[v], &mut rng) {
            d = d.min(image);
        }
        if d == 0 && v == 0 {
            // No common divisor has the main variable, and the contents are out.
            return Some(c);
        }
        bounds.push(d.saturating_add(dg[v]));
    }
    for attempt in 0..ATTEMPTS {
        let cx = Search {
            ring,
            bounds: &bounds,
            attempt,
        };
        let image = if sparse {
            zippel::image(&cx, &mut Rng::new(attempt), &a, &b, &gamma, k - 1)
        } else {
            brown::image(&cx, &a, &b, &gamma, k - 1)
        };
        match image {
            Err(Fail::Trivial) => return Some(c),
            Err(Fail::NoPoints) => return None,
            Err(Fail::Unlucky | Fail::Skeleton) => {}
            Ok(h) => {
                let content = content_with(&h, 0, how).expect(always);
                let g = h.div_exact(&content).expect("the content divides");
                if a.is_divisible_by(&g) && b.is_divisible_by(&g) {
                    return Some(&c * &g);
                }
            }
        }
    }
    None
}

/// How many points [`image_degree`] tries for one that keeps the degree.
const DEGREE_TRIES: usize = 4;

/// The degree of the greatest common divisor of the images of `a` and `b` in the variable `v`
/// alone, where the other variables have random values that keep the degree `degree` of `a`
/// in `v`: no common divisor of `a` and `b` has a higher degree in `v`, as its leading
/// coefficient in `v` divides that of `a` and does not vanish there. `None` where no point
/// tried keeps the degree.
fn image_degree<T: Field>(
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    v: usize,
    degree: u64,
    rng: &mut Rng,
) -> Option<u64> {
    let ctx = a.ring.ctx();
    let k = a.ring.variables();
    let top = usize::try_from(degree).ok()?.checked_add(1)?;
    // The polynomial in `v` that `p` is at the point `at`.
    let image = |p: &MPolynomial<T>, at: &[T]| -> Vec<T> {
        let mut sums: Vec<T::Sum> = Vec::new();
        for (c, e) in p.terms() {
            let mut m = T::one(ctx);
            for (u, x) in at.iter().enumerate() {
                if u != v && e[u] != 0 {
                    m = T::mul(ctx, &m, &power(ctx, x, e[u]));
                }
            }
            let d = e[v] as usize;
            if sums.len() <= d {
                sums.resize_with(d + 1, || T::sum(ctx));
            }
            T::sum_add_mul(ctx, &mut sums[d], c, &m);
        }
        let mut dense: Vec<T> = sums.iter_mut().map(|s| T::sum_take(ctx, s)).collect();
        while dense.last().is_some_and(T::is_zero) {
            dense.pop();
        }
        dense
    };
    for _ in 0..DEGREE_TRIES {
        let at: Vec<T> = (0..k).map(|_| rng.nonzero(ctx)).collect();
        let ia = image(a, &at);
        if ia.len() != top {
            continue;
        }
        let g = T::uni_gcd(ctx, &ia, &image(b, &at));
        return Some(g.len() as u64 - 1);
    }
    None
}

/// `x^k`, by squaring.
pub(crate) fn power<T: Coefficient>(ctx: &T::Context, x: &T, mut k: u64) -> T {
    let mut r = T::one(ctx);
    let mut b = x.clone();
    while k > 0 {
        if k & 1 == 1 {
            r = T::mul(ctx, &r, &b);
        }
        k >>= 1;
        if k > 0 {
            b = T::mul(ctx, &b, &b);
        }
    }
    r
}
