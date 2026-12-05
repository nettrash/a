//! Products of dense polynomials by Kronecker's substitution: the operands packed into
//! polynomials in one variable, whose product `a::math::poly` makes.

use super::MPolynomial;
use super::coeff::Coefficient;

/// The fewest terms of an operand for which `*` packs.
const DENSE_TERMS: usize = 16;

/// The most monomials of the box of a product that `*` packs.
const DENSE_BOX: u64 = 1 << 26;

/// `*` packs when the pairs of terms of the operands are at least the monomials of the box of
/// the product divided by this.
const DENSE_RATIO: u64 = 1;

/// The most monomials of the box of a product that [`MPolynomial::mul_dense`] packs.
const BOX_LIMIT: u64 = 1 << 31;

impl<T: Coefficient> MPolynomial<T> {
    /// The sizes of the box of the product of `a` and `b`, neither of them 0: for each variable
    /// one more than the sum of the degrees in it. With `decide`, `None` unless both operands
    /// are dense, which is the rule of `*`: each has at least 16 terms, the box has at most
    /// `2^26` monomials, and the pairs of terms of the operands are at least as many as the
    /// monomials of the box. Without it, `None` only when the box has more than `2^31`
    /// monomials.
    pub(crate) fn dense_plan(a: &Self, b: &Self, decide: bool) -> Option<Vec<u64>> {
        if a.is_zero() || b.is_zero() {
            return None;
        }
        if decide && a.len().min(b.len()) < DENSE_TERMS {
            return None;
        }
        let (fa, fb) = (a.max_fields(), b.max_fields());
        let field = &a.ring.d.var_field;
        let mut sizes = Vec::with_capacity(field.len());
        let mut total = 1u64;
        let limit = if decide { DENSE_BOX } else { BOX_LIMIT };
        for &j in field {
            let size = fa[j].checked_add(fb[j])?.checked_add(1)?;
            total = total.checked_mul(size).filter(|&t| t <= limit)?;
            sizes.push(size);
        }
        let pairs = (a.len() as u64).saturating_mul(b.len() as u64);
        (!decide || pairs >= total / DENSE_RATIO).then_some(sizes)
    }

    /// The coefficients of `self` by the place of each monomial in a box of the sizes `sizes`:
    /// the monomial of the exponents `e` is at `Σ eᵥ·strideᵥ`.
    fn packed(&self, strides: &[u64]) -> Vec<T> {
        let ctx = self.ring.ctx();
        let field = &self.ring.d.var_field;
        let place = |i: usize| {
            let f = self.fields(i);
            field
                .iter()
                .zip(strides)
                .map(|(&j, &s)| f[j] * s)
                .sum::<u64>() as usize
        };
        let top = (0..self.len()).map(place).max().unwrap_or(0);
        let mut dense = vec![T::zero(ctx); top + 1];
        for i in 0..self.len() {
            dense[place(i)] = self.coeffs[i].clone();
        }
        dense
    }

    /// The product of `a` and `b`, neither of them 0, by packing into the box of the sizes
    /// `sizes`.
    pub(crate) fn dense_product(a: &Self, b: &Self, sizes: &[u64]) -> Self {
        let ring = &a.ring;
        let mut strides = vec![1u64; sizes.len()];
        for v in (1..sizes.len()).rev() {
            strides[v - 1] = strides[v] * sizes[v];
        }
        let product = T::dense_product(ring.ctx(), &a.packed(&strides), &b.packed(&strides));
        let terms = product
            .into_iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(k, c)| {
                let e: Vec<u64> = strides
                    .iter()
                    .zip(sizes)
                    .map(|(&s, &n)| (k as u64 / s) % n)
                    .collect();
                (ring.fields(&e), c)
            })
            .collect();
        MPolynomial::from_fields(ring, terms)
    }

    /// The product by Kronecker's substitution, whatever the operands: what `*` does for dense
    /// operands. With `dᵥ` the sum of the degrees of the operands in the variable `v`, the
    /// monomial of the exponents `e` goes to the power `Σ eᵥ·Π_{u>v}(dᵤ + 1)` of one variable,
    /// the two polynomials in that variable are multiplied by
    /// [`Polynomial`](crate::math::poly::Polynomial) or
    /// [`ModPolynomial`](crate::math::poly::ModPolynomial), and the powers of the product go
    /// back to monomials, which no carry has mixed. The result is the same as that of
    /// [`MPolynomial::mul_sparse`].
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are of different rings, or if the box of the product, the
    /// monomials of at most the degree `dᵥ` in each variable, has more than `2^31` monomials.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedLex, 7).unwrap();
    /// let p = r.parse("(x + y + 1)^3").unwrap();
    /// let q = r.parse("(x + 3*y)^2").unwrap();
    /// assert_eq!(p.mul_dense(&q), p.mul_sparse(&q));
    /// ```
    pub fn mul_dense(&self, other: &Self) -> Self {
        self.ring.same(&other.ring);
        if self.is_zero() || other.is_zero() {
            return self.ring.zero();
        }
        let sizes = MPolynomial::dense_plan(self, other, false)
            .expect("the box of the product has more than 2^31 monomials");
        MPolynomial::dense_product(self, other, &sizes)
    }
}
