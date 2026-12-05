//! Brown's dense interpolation of a greatest common divisor over a prime field.

use super::degree0;
use super::field::{Fail, Field, Points, Search, base};
use super::interp::join;
use crate::math::mpoly::MPolynomial;

/// The image of `H` in the variables `0..=j` (see [`super::field`]) for `a`, `b` and `gamma`
/// in those variables: the variable `j` takes as many values as its degree bound plus one,
/// the images at them are made by the same rule in the variables before it, and Newton's
/// interpolation joins those of the least degree in the main variable. An image of a higher
/// degree is of an unlucky point and is dropped; one of a lower degree shows that those kept
/// so far were, and they are dropped.
///
/// The result has the degree of the greatest common divisor in the main variable only if it
/// is the image of `H`: every image under it is then one of that degree.
pub(crate) fn image<T: Field>(
    cx: &Search<'_, T>,
    a: &MPolynomial<T>,
    b: &MPolynomial<T>,
    gamma: &MPolynomial<T>,
    j: usize,
) -> Result<MPolynomial<T>, Fail> {
    if j == 0 {
        return base(cx.ring, a, b, gamma);
    }
    let need = usize::try_from(cx.bounds[j])
        .ok()
        .and_then(|d| d.checked_add(1))
        .ok_or(Fail::NoPoints)?;
    let mut xs: Vec<T> = Vec::new();
    let mut images: Vec<MPolynomial<T>> = Vec::new();
    let mut degree: Option<u64> = None;
    for x in Points::<T>::new(cx.ring.ctx(), cx.attempt, j) {
        let gx = gamma.eval_var(j, &x);
        if gx.is_zero() {
            continue;
        }
        let r = match image(cx, &a.eval_var(j, &x), &b.eval_var(j, &x), &gx, j - 1) {
            Ok(r) => r,
            Err(Fail::Unlucky) => continue,
            Err(e) => return Err(e),
        };
        let d = degree0(&r);
        match degree {
            Some(top) if d > top => continue,
            Some(top) if d == top => {}
            _ => {
                xs.clear();
                images.clear();
                degree = Some(d);
            }
        }
        xs.push(x);
        images.push(r);
        if xs.len() == need {
            return Ok(join(cx.ring, j, &xs, &images));
        }
    }
    Err(Fail::NoPoints)
}
