//! Zippel's sparse interpolation of a greatest common divisor over a prime field.

use super::brown;
use super::field::{Fail, Field, Rng, Search, power};
use super::interp::Newton;
use crate::math::mpoly::MPolynomial;

/// How many points in a row may be unlucky before the interpolation gives up.
const TRIES: usize = 8;

/// The monomials an image is assumed to have: for each power of the main variable, the
/// exponents of the variables after it.
struct Skeleton {
    /// The degree in the main variable.
    degree: usize,
    /// The powers of the main variable from the highest down, and the monomials of each.
    groups: Vec<(usize, Vec<Vec<u64>>)>,
    /// The most monomials a power has.
    widest: usize,
}

impl Skeleton {
    /// The skeleton of `p` in the variables `0..j`, and its coefficients in that order.
    fn of<T: Field>(p: &MPolynomial<T>, j: usize) -> (Skeleton, Vec<T>) {
        let mut groups: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
        let mut coeffs = Vec::with_capacity(p.len());
        // The terms come by the power of the main variable, the highest first.
        for (c, e) in p.terms() {
            let d = usize::try_from(e[0]).expect("a degree that fits");
            if groups.last().is_none_or(|g| g.0 != d) {
                groups.push((d, Vec::new()));
            }
            groups.last_mut().expect("a group").1.push(e[1..j].to_vec());
            coeffs.push(c.clone());
        }
        let skeleton = Skeleton {
            degree: groups.first().map_or(0, |g| g.0),
            widest: groups.iter().map(|g| g.1.len()).max().unwrap_or(0),
            groups,
        };
        (skeleton, coeffs)
    }
}

/// The value of the monomial of the exponents `e` at the point `at`.
fn monomial<T: Field>(ctx: &T::Context, at: &[T], e: &[u64]) -> T {
    let mut m = T::one(ctx);
    for (x, &k) in at.iter().zip(e) {
        match k {
            0 => {}
            1 => m = T::mul(ctx, &m, x),
            _ => m = T::mul(ctx, &m, &power(ctx, x, k)),
        }
    }
    m
}

/// The image of `H` in the variables `0..=j` (see [`super::field`]): the first value of the
/// variable `j` gives the skeleton by the same rule in the variables before it, every further
/// value an image of that skeleton ([`fitted`]), and the coefficient of each monomial is
/// interpolated in the variable `j` until one more image changes nothing or the degree bound
/// is reached. With two variables or fewer there is nothing sparse to do: Brown's
/// interpolation.
pub(crate) fn image<T: Field>(
    cx: &Search<'_, T>,
    rng: &mut Rng,
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    gamma: &MPolynomial<T>,
    j: usize,
) -> Result<MPolynomial<T>, Fail> {
    if j <= 1 {
        return brown::image(cx, a, b, gamma, j);
    }
    let ring = cx.ring;
    let ctx = ring.ctx();
    let limit = usize::try_from(cx.bounds[j])
        .ok()
        .and_then(|d| d.checked_add(1))
        .ok_or(Fail::NoPoints)?;
    let mut newton = Newton::new();
    // The first image, by the variables before this one.
    let mut first = None;
    for _ in 0..TRIES {
        let x: T = rng.nonzero(ctx);
        let gx = gamma.eval_var(j, &x);
        if gx.is_zero() {
            continue;
        }
        match image(cx, rng, &a.eval_var(j, &x), &b.eval_var(j, &x), &gx, j - 1) {
            Ok(r) => {
                newton.push(ctx, x);
                first = Some(r);
                break;
            }
            Err(Fail::Unlucky) => {}
            Err(e) => return Err(e),
        }
    }
    let (skeleton, coeffs) = Skeleton::of(&first.ok_or(Fail::Unlucky)?, j);
    // The coefficient of every monomial of the skeleton, a series in Newton's basis.
    let mut series: Vec<Vec<T>> = coeffs.into_iter().map(|c| vec![c]).collect();
    let mut misses = 0;
    while newton.len() < limit {
        let x: T = rng.nonzero(ctx);
        let gx = gamma.eval_var(j, &x);
        let values = if newton.has(&x) || gx.is_zero() {
            Err(Fail::Unlucky)
        } else {
            fitted(
                cx,
                rng,
                &a.eval_var(j, &x),
                &b.eval_var(j, &x),
                &gx,
                &skeleton,
                j,
            )
        };
        let values = match values {
            Ok(values) => values,
            Err(Fail::Unlucky) => {
                misses += 1;
                if misses > TRIES + limit {
                    return Err(Fail::Unlucky);
                }
                continue;
            }
            Err(e) => return Err(e),
        };
        newton.push(ctx, x);
        let mut stable = true;
        for (s, y) in series.iter_mut().zip(&values) {
            let c = newton.next(ctx, s, y);
            stable &= c.is_zero();
            s.push(c);
        }
        if stable {
            break;
        }
    }
    let mut terms = Vec::new();
    let mut series = series.iter();
    for (d, monomials) in &skeleton.groups {
        for m in monomials {
            let s = series.next().expect("a series for every monomial");
            let mut e = vec![0u64; ring.variables()];
            e[0] = *d as u64;
            e[1..j].copy_from_slice(m);
            for (k, c) in newton.expand(ctx, s).into_iter().enumerate() {
                if !c.is_zero() {
                    e[j] = k as u64;
                    terms.push((ring.fields(&e), c));
                }
            }
        }
    }
    Ok(MPolynomial::from_fields(ring, terms))
}

/// The terms of `p` in the variables `0..j`: the power of the main variable, the exponents of
/// the variables after it, and the coefficient.
fn split<T: Field>(p: &MPolynomial<T>, j: usize) -> Vec<(usize, Vec<u64>, T)> {
    p.terms()
        .map(|(c, e)| {
            let d = usize::try_from(e[0]).expect("a degree that fits");
            (d, e[1..j].to_vec(), c.clone())
        })
        .collect()
}

/// The polynomial in the main variable that `terms` is where the monomials of the other
/// variables have the values `at`: the coefficients, the constant first, the last not 0.
fn collapse<T: Field>(ctx: &T::Context, terms: &[(usize, Vec<u64>, T)], at: &[T]) -> Vec<T> {
    let top = terms.iter().map(|t| t.0).max().map_or(0, |d| d + 1);
    let mut sums: Vec<T::Sum> = (0..top).map(|_| T::sum(ctx)).collect();
    for (t, m) in terms.iter().zip(at) {
        T::sum_add_mul(ctx, &mut sums[t.0], &t.2, m);
    }
    let mut dense: Vec<T> = sums.iter_mut().map(|s| T::sum_take(ctx, s)).collect();
    while dense.last().is_some_and(T::is_zero) {
        dense.pop();
    }
    dense
}

/// The coefficients of the monomials of the skeleton in the image of `H` for `a`, `b` and
/// `gamma` in the variables `0..j`, in the skeleton's order.
///
/// The variables after the main one take the values `β, β², …` of a random point `β`, one more
/// than the widest power of the main variable has monomials. At each the monic greatest common
/// divisor in the main variable, times the value of `gamma`, gives one equation a power: the
/// sum of the unknown coefficients times the values of their monomials, which are powers of
/// the monomials' values at `β`. Those are transposed Vandermonde systems; the equations left
/// over check the solution, and one that fails shows a monomial the skeleton has not.
fn fitted<T: Field>(
    cx: &Search<'_, T>,
    rng: &mut Rng,
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    gamma: &MPolynomial<T>,
    skeleton: &Skeleton,
    j: usize,
) -> Result<Vec<T>, Fail> {
    let ctx = cx.ring.ctx();
    let (ta, tb, tg) = (split(a, j), split(b, j), split(gamma, j));
    let count = skeleton.widest + 1;
    'points: for _ in 0..TRIES {
        let beta: Vec<T> = (1..j).map(|_| rng.nonzero(ctx)).collect();
        // The values of the skeleton's monomials: those of one power must differ.
        let mut nodes: Vec<Vec<T>> = Vec::with_capacity(skeleton.groups.len());
        for (_, monomials) in &skeleton.groups {
            let values: Vec<T> = monomials.iter().map(|m| monomial(ctx, &beta, m)).collect();
            for (i, x) in values.iter().enumerate() {
                if values[..i].contains(x) {
                    continue 'points;
                }
            }
            nodes.push(values);
        }
        let values = |terms: &[(usize, Vec<u64>, T)]| -> Vec<T> {
            terms.iter().map(|t| monomial(ctx, &beta, &t.1)).collect()
        };
        let (va, vb, vg) = (values(&ta), values(&tb), values(&tg));
        // The values at β^t, from t = 1.
        let (mut pa, mut pb, mut pg) = (va.clone(), vb.clone(), vg.clone());
        let mut rows: Vec<Vec<T>> = Vec::with_capacity(count);
        for t in 0..count {
            if t > 0 {
                for (p, v) in [(&mut pa, &va), (&mut pb, &vb), (&mut pg, &vg)] {
                    for (x, y) in p.iter_mut().zip(v) {
                        *x = T::mul(ctx, x, y);
                    }
                }
            }
            let scale = collapse(ctx, &tg, &pg);
            let (ua, ub) = (collapse(ctx, &ta, &pa), collapse(ctx, &tb, &pb));
            if scale.is_empty() || (ua.is_empty() && ub.is_empty()) {
                continue 'points;
            }
            let mut u = T::uni_gcd(ctx, &ua, &ub);
            match u.len() - 1 {
                0 => return Err(Fail::Trivial),
                d if d > skeleton.degree => continue 'points,
                d if d < skeleton.degree => return Err(Fail::Skeleton),
                _ => {}
            }
            for x in &mut u {
                *x = T::mul(ctx, x, &scale[0]);
            }
            rows.push(u);
        }
        // A power of the main variable that the skeleton has not must not be in an image.
        let mut d = skeleton.degree + 1;
        let mut out = Vec::new();
        for ((power, _), nodes) in skeleton.groups.iter().zip(&nodes) {
            if rows
                .iter()
                .any(|u| u[power + 1..d].iter().any(|x| !x.is_zero()))
            {
                return Err(Fail::Skeleton);
            }
            d = *power;
            let rhs: Vec<T> = rows.iter().map(|u| u[*power].clone()).collect();
            out.extend(solve(ctx, nodes, &rhs)?);
        }
        if rows.iter().any(|u| u[..d].iter().any(|x| !x.is_zero())) {
            return Err(Fail::Skeleton);
        }
        return Ok(out);
    }
    Err(Fail::Unlucky)
}

/// The `c` with `Σᵢ cᵢ·mᵢ^t = rhs[t - 1]` for `t = 1, …, s`, for the `s` nodes `m` that differ
/// and are not 0, checked against the equations that `rhs` has past the first `s`.
///
/// With `M(z) = Π (z - mᵢ)` and `qᵢ = M / (z - mᵢ)`, the sum of `qᵢ`'s coefficients times the
/// right sides is `cᵢ·mᵢ·qᵢ(mᵢ)`: the other nodes are zeros of `qᵢ`.
fn solve<T: Field>(ctx: &T::Context, m: &[T], rhs: &[T]) -> Result<Vec<T>, Fail> {
    let s = m.len();
    let mut master = vec![T::one(ctx)];
    for x in m {
        master.push(T::zero(ctx));
        for k in (1..master.len()).rev() {
            master[k] = T::sub(ctx, &master[k - 1], &T::mul(ctx, x, &master[k]));
        }
        master[0] = T::neg(ctx, &T::mul(ctx, x, &master[0]));
    }
    let mut c = Vec::with_capacity(s);
    for x in m {
        // The coefficients of qᵢ from the top down, its value at the node, and the sum.
        let mut q = T::zero(ctx);
        let mut value = T::zero(ctx);
        let mut sum = T::sum(ctx);
        for k in (1..=s).rev() {
            q = T::add(ctx, &master[k], &T::mul(ctx, x, &q));
            value = T::add(ctx, &T::mul(ctx, &value, x), &q);
            T::sum_add_mul(ctx, &mut sum, &q, &rhs[k - 1]);
        }
        let denominator = T::mul(ctx, &value, x);
        let ci = T::div(ctx, &T::sum_take(ctx, &mut sum), &denominator)
            .expect("nodes that differ and are not 0");
        c.push(ci);
    }
    // The equations left over.
    let mut powers: Vec<T> = m.iter().map(|x| power(ctx, x, s as u64)).collect();
    for right in &rhs[s..] {
        let mut sum = T::sum(ctx);
        for ((p, x), ci) in powers.iter_mut().zip(m).zip(&c) {
            *p = T::mul(ctx, p, x);
            T::sum_add_mul(ctx, &mut sum, ci, p);
        }
        if T::sum_take(ctx, &mut sum) != *right {
            return Err(Fail::Skeleton);
        }
    }
    Ok(c)
}
