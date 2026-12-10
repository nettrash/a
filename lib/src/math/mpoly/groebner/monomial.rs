//! Monomial ideals, each by the exponents of its generators: the dimension, the numerator of
//! the Hilbert series and the monomials outside.

use crate::math::numbers::Number;

/// Whether the monomial `a` divides `b`.
fn divides(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

/// The generators none of which another divides.
pub(crate) fn minimal(mut gens: Vec<Vec<u64>>) -> Vec<Vec<u64>> {
    gens.sort_by_key(|g| g.iter().fold(0u64, |s, &x| s.saturating_add(x)));
    let mut kept: Vec<Vec<u64>> = Vec::new();
    for g in gens {
        if !kept.iter().any(|h| divides(h, &g)) {
            kept.push(g);
        }
    }
    kept
}

/// The least number of variables of which every generator has one: the codimension of the
/// ideal. `None` where a generator is 1. A search: of a generator that has none of the chosen
/// variables, each of its variables in turn, never past the best found.
pub(crate) fn codimension(gens: &[Vec<u64>], n: usize) -> Option<usize> {
    let supports: Vec<Vec<usize>> = gens
        .iter()
        .map(|g| (0..n).filter(|&i| g[i] > 0).collect())
        .collect();
    if supports.iter().any(Vec::is_empty) {
        return None;
    }
    fn search(supports: &[Vec<usize>], chosen: &mut [bool], count: usize, best: &mut usize) {
        if count >= *best {
            return;
        }
        // The generator not yet covered with the fewest variables.
        let open = supports
            .iter()
            .filter(|s| !s.iter().any(|&i| chosen[i]))
            .min_by_key(|s| s.len());
        let Some(open) = open else {
            *best = count;
            return;
        };
        for &i in open {
            chosen[i] = true;
            search(supports, chosen, count + 1, best);
            chosen[i] = false;
        }
    }
    let mut best = n + 1;
    search(&supports, &mut vec![false; n], 0, &mut best);
    Some(best)
}

/// A polynomial in `t` with integer coefficients, the constant one first.
type Series = Vec<Number>;

fn add_shifted(a: &mut Series, b: &Series, shift: usize) {
    if a.len() < b.len() + shift {
        a.resize(b.len() + shift, Number::default());
    }
    for (i, c) in b.iter().enumerate() {
        a[i + shift] += c;
    }
}

/// `a · (1 − t^d)`.
fn times_one_minus(a: &Series, d: usize) -> Series {
    let mut r = a.clone();
    let minus: Series = a.iter().map(|c| -c).collect();
    add_shifted(&mut r, &minus, d);
    r
}

fn trimmed(mut a: Series) -> Series {
    while a.last().is_some_and(Number::is_zero) {
        a.pop();
    }
    a
}

fn degree(g: &[u64]) -> usize {
    let d = g
        .iter()
        .try_fold(0u64, |s, &x| s.checked_add(x))
        .expect("the degree of a monomial passes a word");
    usize::try_from(d).expect("the degree of a monomial passes the memory")
}

/// The numerator `N(t)` of the Hilbert series `N(t) / (1 − t)^n` of the quotient by the ideal of
/// the minimal generators `gens`: the series of the numbers of the monomials outside the ideal,
/// by their degrees. By the recursion on a pivot `p`, a power of a variable:
/// `N(J) = N(J + (p)) + t^(deg p) · N(J : p)`, down to ideals of coprime generators, where
/// `N = ∏ (1 − t^(deg g))`.
fn numerator_of(gens: &[Vec<u64>], n: usize) -> Series {
    if gens.iter().any(|g| g.iter().all(|&x| x == 0)) {
        return Vec::new();
    }
    // The variable in the most generators.
    let pivot = (0..n)
        .map(|i| (gens.iter().filter(|g| g[i] > 0).count(), i))
        .filter(|&(count, _)| count >= 2)
        .max_by_key(|&(count, i)| (count, core::cmp::Reverse(i)));
    let Some((_, v)) = pivot else {
        let mut r = vec![Number::from(1u8)];
        for g in gens {
            r = times_one_minus(&r, degree(g));
        }
        return r;
    };
    // The least exponent of that variable: its power is not in the ideal, and both ideals of
    // the recursion are smaller.
    let e = gens
        .iter()
        .map(|g| g[v])
        .filter(|&x| x > 0)
        .min()
        .expect("a generator");
    let mut power = vec![0u64; n];
    power[v] = e;
    let mut with: Vec<Vec<u64>> = gens.iter().filter(|g| g[v] == 0).cloned().collect();
    with.push(power);
    let colon: Vec<Vec<u64>> = gens
        .iter()
        .map(|g| {
            let mut q = g.clone();
            q[v] = q[v].saturating_sub(e);
            q
        })
        .collect();
    let mut r = numerator_of(&with, n);
    let shift = usize::try_from(e).expect("the degree of a monomial passes the memory");
    add_shifted(&mut r, &numerator_of(&minimal(colon), n), shift);
    r
}

/// The numerator of the Hilbert series of the quotient by the ideal of `gens`, in `n`
/// variables; no coefficients for the whole ring.
pub(crate) fn numerator(gens: &[Vec<u64>], n: usize) -> Series {
    trimmed(numerator_of(&minimal(gens.to_vec()), n))
}

/// `a / (1 − t)` where `a(1) = 0`.
fn over_one_minus(a: &Series) -> Series {
    // a = (1 − t)·q: q₀ = a₀, qᵢ = aᵢ + qᵢ₋₁.
    let mut q: Series = Vec::with_capacity(a.len());
    let mut carry = Number::default();
    for c in &a[..a.len() - 1] {
        carry += c;
        q.push(carry.clone());
    }
    q
}

/// The numerator with every factor `1 − t` taken out, and how many there were. The numerator
/// is not 0.
pub(crate) fn reduced(numerator: &Series) -> (Series, usize) {
    let mut q = numerator.clone();
    let mut k = 0;
    loop {
        let at_one = q.iter().fold(Number::default(), |s, c| s + c);
        if !at_one.is_zero() {
            return (q, k);
        }
        q = over_one_minus(&q);
        k += 1;
    }
}

/// The monomials that none of the generators divides, where they are finitely many: where a
/// power of every variable is a generator; `None` otherwise.
pub(crate) fn outside(gens: &[Vec<u64>], n: usize) -> Option<Vec<Vec<u64>>> {
    if gens.iter().any(|g| g.iter().all(|&x| x == 0)) {
        return Some(Vec::new());
    }
    let pure = |i: usize| {
        gens.iter()
            .any(|g| g[i] > 0 && (0..n).all(|j| j == i || g[j] == 0))
    };
    if !(0..n).all(pure) {
        return None;
    }
    fn walk(gens: &[Vec<u64>], e: &mut Vec<u64>, v: usize, out: &mut Vec<Vec<u64>>) {
        if v == e.len() {
            out.push(e.clone());
            return;
        }
        loop {
            if gens.iter().any(|g| divides(g, e)) {
                break;
            }
            walk(gens, e, v + 1, out);
            e[v] += 1;
        }
        e[v] = 0;
    }
    let mut out = Vec::new();
    walk(gens, &mut vec![0; n], 0, &mut out);
    Some(out)
}
