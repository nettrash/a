//! Newton's interpolation over a field, one point at a time.

use crate::math::mpoly::MPolynomial;
use crate::math::mpoly::coeff::Coefficient;
use crate::math::mpoly::ring::Ring;
use std::collections::BTreeMap;

/// The points of an interpolation, in the order they came, and for each the inverse of the
/// product of its differences with those before it. A series of values at the points is held
/// by its coefficients in Newton's basis `Π_{i<n}(x - xᵢ)`.
pub(crate) struct Newton<T> {
    xs: Vec<T>,
    ws: Vec<T>,
}

impl<T: Coefficient> Newton<T> {
    /// No points.
    pub(crate) fn new() -> Newton<T> {
        Newton {
            xs: Vec::new(),
            ws: Vec::new(),
        }
    }

    /// The number of points.
    pub(crate) fn len(&self) -> usize {
        self.xs.len()
    }

    /// Whether `x` is a point already.
    pub(crate) fn has(&self, x: &T) -> bool {
        self.xs.contains(x)
    }

    /// One more point, which differs from those there are.
    pub(crate) fn push(&mut self, ctx: &T::Context, x: T) {
        let mut d = T::one(ctx);
        for y in &self.xs {
            d = T::mul(ctx, &d, &T::sub(ctx, &x, y));
        }
        let w = T::div(ctx, &T::one(ctx), &d).expect("points that differ");
        self.ws.push(w);
        self.xs.push(x);
    }

    /// The next coefficient of the series of the coefficients `c`, whose value at the point
    /// after those it has is `y`: 0 where the polynomial of the series takes that value
    /// already.
    pub(crate) fn next(&self, ctx: &T::Context, c: &[T], y: &T) -> T {
        let n = c.len();
        let x = &self.xs[n];
        let mut value = T::zero(ctx);
        for i in (0..n).rev() {
            value = T::add(
                ctx,
                &T::mul(ctx, &value, &T::sub(ctx, x, &self.xs[i])),
                &c[i],
            );
        }
        T::mul(ctx, &T::sub(ctx, y, &value), &self.ws[n])
    }

    /// The coefficients, the constant first, of the polynomial of the series `c`.
    pub(crate) fn expand(&self, ctx: &T::Context, c: &[T]) -> Vec<T> {
        let mut r: Vec<T> = Vec::with_capacity(c.len());
        for i in (0..c.len()).rev() {
            // r·(x - xᵢ) + cᵢ
            let x = &self.xs[i];
            r.push(T::zero(ctx));
            for k in (1..r.len()).rev() {
                r[k] = T::sub(ctx, &r[k - 1], &T::mul(ctx, x, &r[k]));
            }
            r[0] = T::add(ctx, &T::neg(ctx, &T::mul(ctx, x, &r[0])), &c[i]);
        }
        r
    }
}

/// The polynomial of `ring` whose value where the variable `j` is `xs[i]` is `images[i]`, a
/// polynomial without that variable, of a degree in it below the number of points: every
/// coefficient by Newton's interpolation.
pub(crate) fn join<T: Coefficient>(
    ring: &Ring<T>,
    j: usize,
    xs: &[T],
    images: &[MPolynomial<T>],
) -> MPolynomial<T> {
    let ctx = ring.ctx();
    let n = xs.len();
    let mut newton = Newton::new();
    for x in xs {
        newton.push(ctx, x.clone());
    }
    // The values of the coefficient of every monomial that an image has.
    let mut values: BTreeMap<Vec<u64>, Vec<T>> = BTreeMap::new();
    for (i, image) in images.iter().enumerate() {
        for (c, e) in image.terms() {
            values.entry(e).or_insert_with(|| vec![T::zero(ctx); n])[i] = c.clone();
        }
    }
    let mut terms = Vec::new();
    for (mut e, ys) in values {
        let mut series: Vec<T> = Vec::with_capacity(n);
        for y in &ys {
            let c = newton.next(ctx, &series, y);
            series.push(c);
        }
        for (k, c) in newton.expand(ctx, &series).into_iter().enumerate() {
            if !c.is_zero() {
                e[j] = k as u64;
                terms.push((ring.fields(&e), c));
            }
        }
    }
    MPolynomial::from_fields(ring, terms)
}
