//! Buchberger's algorithm: the pairs kept by the criteria of Gebauer and Möller, taken by their
//! sugar; and the reduction of a Gröbner basis to the reduced one.

use super::Field;
use super::work::{Env, Tail, Work};
use core::cmp::Ordering;

/// A pair of elements of the basis whose S-polynomial is still to be reduced.
struct Pair {
    i: usize,
    j: usize,
    /// The key of the least common multiple of the two leading monomials.
    lcm: Vec<u64>,
    /// The sugar of the S-polynomial.
    sugar: u64,
}

struct State<'e, 'a, T: Field> {
    env: &'e Env<'a, T>,
    basis: Vec<Work<T>>,
    /// Whether an element's leading monomial is one that no later element's divides.
    active: Vec<bool>,
    pairs: Vec<Pair>,
}

impl<T: Field> State<'_, '_, T> {
    fn pair(&self, i: usize, j: usize) -> Pair {
        let env = self.env;
        let (a, b) = (env.lead(&self.basis[i]), env.lead(&self.basis[j]));
        let lcm = env.lcm(a, b);
        let d = env.degree(&lcm);
        let sugar =
            |k: usize, lead: &[u64]| self.basis[k].sugar.saturating_add(d - env.degree(lead));
        Pair {
            i,
            j,
            sugar: sugar(i, a).max(sugar(j, b)),
            lcm,
        }
    }

    /// Adds `h`, not 0 and reduced by the basis, with its pairs: the update of Gebauer and
    /// Möller.
    fn update(&mut self, h: Work<T>) {
        let env = self.env;
        let k = self.basis.len();
        self.basis.push(h);
        self.active.push(true);
        let lead = env.lead(&self.basis[k]).to_vec();
        // The new pairs, those of the greatest sugar first: of the pairs of one least common
        // multiple the last is kept, which is the one of the least sugar.
        let mut new: Vec<Pair> = (0..k)
            .filter(|&i| self.active[i])
            .map(|i| self.pair(i, k))
            .collect();
        new.sort_by(|a, b| {
            b.sugar
                .cmp(&a.sugar)
                .then_with(|| env.compare(&b.lcm, &a.lcm))
        });
        // The criteria M and F: a new pair goes when the least common multiple of a new pair
        // still to come, or of one kept, divides its own. A pair of coprime leading monomials
        // stays for this, so that it takes the others of its multiple with it.
        let mut kept: Vec<Pair> = Vec::new();
        for (n, p) in new.iter().enumerate() {
            let coprime = env.coprime(env.lead(&self.basis[p.i]), &lead);
            let covered = new[n + 1..].iter().any(|q| env.divides(&q.lcm, &p.lcm))
                || kept.iter().any(|q| env.divides(&q.lcm, &p.lcm));
            if coprime || !covered {
                kept.push(Pair {
                    i: p.i,
                    j: p.j,
                    lcm: p.lcm.clone(),
                    sugar: p.sugar,
                });
            }
        }
        // Buchberger's first criterion: coprime leading monomials reduce to 0.
        kept.retain(|p| !env.coprime(env.lead(&self.basis[p.i]), &lead));
        // The criterion B: an old pair goes when the new leading monomial divides its least
        // common multiple and both pairs with the new element have smaller ones.
        let basis = &self.basis;
        self.pairs.retain(|p| {
            !env.divides(&lead, &p.lcm)
                || env.lcm(env.lead(&basis[p.i]), &lead) == p.lcm
                || env.lcm(env.lead(&basis[p.j]), &lead) == p.lcm
        });
        self.pairs.append(&mut kept);
        for i in 0..k {
            if self.active[i] && env.divides(&lead, env.lead(&self.basis[i])) {
                self.active[i] = false;
            }
        }
    }

    /// Takes the pair of the least sugar, then of the least common multiple that is the
    /// smallest (the normal strategy), then the oldest.
    fn select(&mut self) -> Option<Pair> {
        let env = self.env;
        let mut best: Option<usize> = None;
        for (n, p) in self.pairs.iter().enumerate() {
            let better = best.is_none_or(|b| {
                let q = &self.pairs[b];
                p.sugar
                    .cmp(&q.sugar)
                    .then_with(|| env.compare(&p.lcm, &q.lcm))
                    == Ordering::Less
            });
            if better {
                best = Some(n);
            }
        }
        best.map(|n| self.pairs.remove(n))
    }

    /// The elements whose leading monomials no other's divides.
    fn reducers(&self) -> Vec<&Work<T>> {
        self.basis
            .iter()
            .zip(&self.active)
            .filter_map(|(g, &a)| a.then_some(g))
            .collect()
    }

    /// The S-polynomial of a pair.
    fn s_polynomial(&self, p: &Pair) -> Work<T> {
        let env = self.env;
        let (f, g) = (&self.basis[p.i], &self.basis[p.j]);
        let quotient =
            |lead: &[u64]| -> Vec<u64> { p.lcm.iter().zip(lead).map(|(x, y)| x - y).collect() };
        let (m, n) = (quotient(env.lead(f)), quotient(env.lead(g)));
        let (u, v) = T::cross(env.ring.ctx(), &f.coeffs[0], &g.coeffs[0]);
        let mut s = env.combine(&u, Some(&m), f, 1, &v, &n, g, 1);
        s.sugar = p.sugar;
        s
    }
}

/// A Gröbner basis of the ideal of `generators`, with leading monomials none of which divides
/// another; not reduced.
pub(crate) fn buchberger<T: Field>(env: &Env<'_, T>, generators: Vec<Work<T>>) -> Vec<Work<T>> {
    let mut generators: Vec<Work<T>> = generators.into_iter().filter(|g| !g.is_zero()).collect();
    generators.sort_by(|a, b| {
        env.compare(env.lead(a), env.lead(b))
            .then_with(|| a.len().cmp(&b.len()))
    });
    let mut state = State {
        env,
        basis: Vec::new(),
        active: Vec::new(),
        pairs: Vec::new(),
    };
    let one = |h: Work<T>| {
        let mut h = h;
        env.monic(&mut h);
        vec![h]
    };
    for g in generators {
        let (mut h, _) = env.reduce(g, &state.reducers(), Tail::Short);
        if h.is_zero() {
            continue;
        }
        if env.is_unit(&h) {
            return one(h);
        }
        env.canonical(&mut h);
        state.update(h);
    }
    while let Some(pair) = state.select() {
        let s = state.s_polynomial(&pair);
        let (mut h, _) = env.reduce(s, &state.reducers(), Tail::Short);
        if h.is_zero() {
            continue;
        }
        if env.is_unit(&h) {
            return one(h);
        }
        env.canonical(&mut h);
        state.update(h);
    }
    let State { basis, active, .. } = state;
    basis
        .into_iter()
        .zip(active)
        .filter_map(|(g, a)| a.then_some(g))
        .collect()
}

/// The reduced basis of a Gröbner basis: the elements whose leading monomials no other's
/// divides, each with its tail reduced by the others, monic, the smallest leading monomial
/// first.
pub(crate) fn reduce<T: Field>(env: &Env<'_, T>, basis: Vec<Work<T>>) -> Vec<Work<T>> {
    let mut basis: Vec<Work<T>> = basis.into_iter().filter(|g| !g.is_zero()).collect();
    for g in &mut basis {
        env.canonical(g);
    }
    basis.sort_by(|a, b| env.compare(env.lead(a), env.lead(b)));
    // A monomial that divides another is not greater than it: the divisors come first.
    let mut minimal: Vec<Work<T>> = Vec::new();
    for g in basis {
        if !minimal
            .iter()
            .any(|h| env.divides(env.lead(h), env.lead(&g)))
        {
            minimal.push(g);
        }
    }
    (0..minimal.len())
        .map(|i| {
            let others: Vec<&Work<T>> = minimal
                .iter()
                .enumerate()
                .filter_map(|(j, h)| (j != i).then_some(h))
                .collect();
            let (mut g, _) = env.reduce(minimal[i].clone(), &others, Tail::Full);
            env.monic(&mut g);
            g
        })
        .collect()
}
