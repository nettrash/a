//! The discrete distributions.

mod bernoulli;
mod binomial;
mod categorical;
mod discrete_uniform;
mod geometric;
mod hypergeometric;
mod negative_binomial;
mod poisson;

pub use bernoulli::Bernoulli;
pub use binomial::Binomial;
pub use categorical::Categorical;
pub use discrete_uniform::DiscreteUniform;
pub use geometric::Geometric;
pub use hypergeometric::Hypergeometric;
pub use negative_binomial::NegativeBinomial;
pub use poisson::Poisson;

/// The least `k ≥ low` at which `reached` holds, for a `reached` that is false up to some `k`
/// and true from there on: from the guess `start`, steps that double until they bracket the
/// change, then bisection. `None` if it does not hold at `high`.
pub(crate) fn least(low: i64, high: i64, start: i64, reached: impl Fn(i64) -> bool) -> Option<i64> {
    let start = start.clamp(low, high);
    // (below, above]: `reached` is false at `below` (or it is `low − 1`), true at `above`.
    let (mut below, mut above);
    if reached(start) {
        above = start;
        let mut step = 1i64;
        loop {
            let k = above.saturating_sub(step).max(low);
            if k == above {
                return Some(low);
            }
            if reached(k) {
                above = k;
                if k == low {
                    return Some(low);
                }
                step = step.saturating_mul(2);
            } else {
                below = k;
                break;
            }
        }
    } else {
        below = start;
        let mut step = 1i64;
        loop {
            let k = below.saturating_add(step).min(high);
            if k == below {
                return None;
            }
            if reached(k) {
                above = k;
                break;
            }
            below = k;
            step = step.saturating_mul(2);
        }
    }
    while above - below > 1 {
        let mid = below + (above - below) / 2;
        if reached(mid) {
            above = mid;
        } else {
            below = mid;
        }
    }
    Some(above)
}
