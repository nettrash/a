//! Gröbner bases over the rationals by the multi-modular method (Arnold, "Modular algorithms
//! for computing Gröbner bases", JSC 2003; Idrees, Pfister and Steidel, "Parallelization of
//! modular algorithms", JSC 2011): the basis modulo primes of one word by F4, the primes whose
//! leading monomials disagree with the others' put aside, the coefficients joined by the
//! Chinese remainder theorem and lifted to fractions, and the result proved before it is
//! returned.
//!
//! The proof is Arnold's, for homogeneous ideals: for generators `F` that are homogeneous, a
//! set `G` is the reduced Gröbner basis of their ideal when `G` is a Gröbner basis, every
//! element of `F` reduces to zero by `G`, and `G` has the leading monomials of the reduced basis
//! of `F` modulo a prime that divides no denominator of `G`. For generators that are not
//! homogeneous the three conditions do not prove it (`{N·x - 1 + y², y²}` has the basis `{1}`
//! modulo every prime that divides `N`, and `{1}` passes them), so those are made homogeneous by
//! one more variable first, with the order that compares the degrees and then the monomials
//! without that variable by the ring's order: the basis found and proved for them, with the
//! variable put to 1, is a Gröbner basis of the ideal asked for, and is then reduced.

use super::super::MPolynomial;
use super::super::ring::{Order, Ring, RingData, Row};
use super::engine::{self, Terms, WordStats, inverse, mul};
use super::homogeneous;
use super::monomial::{Shape, Table};
use super::pairs::Pairs;
use crate::math::numbers::{Number, is_prime_u64};
use crate::math::rational::Rational;
use core::cmp::Ordering;
use std::sync::Arc;

/// What a computation over the rationals did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RationalStats {
    /// The primes modulo which a basis was computed.
    pub primes: usize,
    /// The primes passed over because they divide a leading coefficient of a generator.
    pub skipped: usize,
    /// The primes whose bases were put aside as unlucky: their leading monomials are not those
    /// of the primes that were kept.
    pub unlucky: usize,
    /// How often the bases gathered so far were themselves put aside for a new prime's.
    pub restarts: usize,
    /// The candidates that were checked exactly.
    pub verifications: usize,
    /// Those of them that failed.
    pub failed: usize,
    /// Whether the generators were made homogeneous by one more variable.
    pub homogenised: bool,
}

/// The terms of a polynomial with coefficients of some type: the fields of each monomial and
/// its coefficient, the greatest monomial first.
type TermsOf<C> = Vec<(Vec<u64>, C)>;

/// The primes below `2^62` from the top down.
struct Descending(u64);

impl Iterator for Descending {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        loop {
            self.0 -= 2;
            if is_prime_u64(self.0) {
                return Some(self.0);
            }
        }
    }
}

/// The residue of `x` modulo `p`.
fn residue(x: &Number, p: u64) -> u64 {
    u64::try_from(&x.rem_euclid(&Number::from(p))).expect("a residue of one word")
}

/// The generators with integer coefficients of no common divisor, the zero ones left out; each
/// with its fields in the ring's order, in the order of the terms of the generator.
fn integral(generators: &[MPolynomial<Rational>], width: usize) -> Vec<TermsOf<Number>> {
    let mut out = Vec::new();
    let fields = |g: &MPolynomial<Rational>, i: usize| {
        let mut f = g.fields(i);
        f.resize(width, 0);
        f
    };
    for g in generators.iter().filter(|g| !g.is_zero()) {
        let denominator = g
            .coeffs
            .iter()
            .fold(Number::from(1u8), |l, c| l.lcm(c.denom()));
        let numbers: Vec<Number> = g
            .coeffs
            .iter()
            .map(|c| c.numer() * &denominator.div_exact(c.denom()))
            .collect();
        let content = numbers.iter().fold(Number::default(), |d, c| d.gcd(c));
        out.push(
            numbers
                .iter()
                .enumerate()
                .map(|(i, c)| (fields(g, i), c.div_exact(&content)))
                .collect(),
        );
    }
    out
}

/// A ring of the rationals whose keys have the shape `shape`: the variables of `ring` and one
/// more. It is used inside the computation only, and its order has no name.
fn homogeneous_ring(ring: &Ring<Rational>, shape: &Shape) -> Ring<Rational> {
    let mut names = ring.d.names.clone();
    let mut extra = String::from("h");
    while names.contains(&extra) {
        extra.push('_');
    }
    names.push(extra);
    Ring {
        d: Arc::new(RingData {
            names,
            // Not the order of the rows below, which none of the named orders is: nothing reads
            // it, the polynomials of this ring are compared by the rows.
            order: Order::Lex,
            rows: shape
                .rows
                .iter()
                .zip(&shape.inverted)
                .map(|(w, &inverted)| Row {
                    w: w.clone(),
                    inverted,
                })
                .collect(),
            var_field: shape.var_field.clone(),
            ctx: (),
        }),
    }
}

/// The exponents of the monomials of a list, by the shape.
fn exponents(shape: &Shape, monomials: &[Vec<u64>]) -> Vec<Vec<u64>> {
    monomials
        .iter()
        .map(|m| shape.var_field.iter().map(|&f| m[f]).collect())
        .collect()
}

/// The monomials of a list that no other of them divides, each once.
fn minimal(mut gens: Vec<Vec<u64>>) -> Vec<Vec<u64>> {
    gens.sort();
    gens.dedup();
    let keep: Vec<bool> = gens
        .iter()
        .enumerate()
        .map(|(i, g)| {
            !gens
                .iter()
                .enumerate()
                .any(|(j, o)| j != i && o.iter().zip(g).all(|(a, b)| a <= b))
        })
        .collect();
    gens.into_iter()
        .zip(keep)
        .filter_map(|(g, k)| k.then_some(g))
        .collect()
}

/// `a·b` for polynomials in one variable with coefficients of two words, `None` if one passes.
fn product(a: &[i128], b: &[i128]) -> Option<Vec<i128>> {
    if a.is_empty() || b.is_empty() {
        return Some(Vec::new());
    }
    let mut out = vec![0i128; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = out[i + j].checked_add(x.checked_mul(*y)?)?;
        }
    }
    Some(out)
}

/// The numerator `K(t)` of the Hilbert series `K(t) / (1 - t)^n` of the quotient of the
/// polynomials in `n` variables by the ideal of the monomials `gens`, the coefficient of `t^d`
/// at the place `d`: by `H(S/J) = H(S/(J + x)) + t·H(S/(J : x))` for a variable `x` that
/// several generators have, down to generators with no variable in common, where it is the
/// product of the `1 - t^deg`. `None` when the work passes `budget` steps or a coefficient
/// passes two words.
fn numerator(gens: Vec<Vec<u64>>, budget: &mut usize) -> Option<Vec<i128>> {
    *budget = budget.checked_sub(1)?;
    let gens = minimal(gens);
    if gens.iter().any(|g| g.iter().all(|&e| e == 0)) {
        return Some(Vec::new());
    }
    let n = gens.first().map_or(0, Vec::len);
    let count = |v: usize| gens.iter().filter(|g| g[v] > 0).count();
    let best = (0..n).max_by_key(|&v| count(v));
    match best {
        Some(v) if count(v) > 1 => {
            let without: Vec<Vec<u64>> = gens.iter().filter(|g| g[v] == 0).cloned().collect();
            let quotient: Vec<Vec<u64>> = gens
                .iter()
                .map(|g| {
                    let mut g = g.clone();
                    g[v] = g[v].saturating_sub(1);
                    g
                })
                .collect();
            let first = product(&numerator(without, budget)?, &[1, -1])?;
            let second = numerator(quotient, budget)?;
            let mut out = vec![0i128; first.len().max(second.len() + 1)];
            for (d, x) in first.iter().enumerate() {
                out[d] = *x;
            }
            for (d, x) in second.iter().enumerate() {
                out[d + 1] = out[d + 1].checked_add(*x)?;
            }
            Some(out)
        }
        _ => {
            let mut out = vec![1i128];
            for g in &gens {
                let d = usize::try_from(g.iter().sum::<u64>()).ok()?;
                let mut factor = vec![0i128; d + 1];
                factor[0] = 1;
                factor[d] = -1;
                out = product(&out, &factor)?;
            }
            Some(out)
        }
    }
}

/// The numerator of the Hilbert series of the monomial ideal of these exponents, when it is
/// cheap to find.
fn hilbert(gens: &[Vec<u64>]) -> Option<Vec<i128>> {
    let n = gens.first().map_or(0, Vec::len);
    let mut span = 0u64;
    for v in 0..n {
        span = span.checked_add(gens.iter().map(|g| g[v]).max().unwrap_or(0))?;
    }
    if span > 4096 {
        return None;
    }
    let mut budget = 200_000;
    numerator(gens.to_vec(), &mut budget)
}

/// Whether, of two different sets of leading monomials of reduced bases modulo two primes, the
/// first is the unlucky one, by Arnold's rule. The ideal of the generators modulo an unlucky
/// prime is too small in some degree: the first set is unlucky if its Hilbert function is the
/// greater at the first degree where the two differ. With equal Hilbert functions, the leading
/// monomials of a lucky prime are the greater ones: at the least degree where the sets differ,
/// the set that has the greatest monomial the other has not is the lucky one.
fn first_is_unlucky(shape: &Shape, a: &[Vec<u64>], b: &[Vec<u64>]) -> bool {
    let (ea, eb) = (exponents(shape, a), exponents(shape, b));
    if let (Some(ka), Some(kb)) = (hilbert(&ea), hilbert(&eb)) {
        for d in 0..ka.len().max(kb.len()) {
            let x = ka.get(d).copied().unwrap_or(0);
            let y = kb.get(d).copied().unwrap_or(0);
            if x != y {
                return x > y;
            }
        }
    }
    let only_a = a.iter().filter(|m| !b.contains(m)).map(|m| (m, true));
    let only_b = b.iter().filter(|m| !a.contains(m)).map(|m| (m, false));
    let best = only_a.chain(only_b).max_by(|x, y| {
        // The least degree first, and in it the greatest monomial.
        shape
            .degree(y.0)
            .cmp(&shape.degree(x.0))
            .then_with(|| shape.compare(x.0, y.0))
    });
    best.is_some_and(|(_, of_a)| !of_a)
}

/// The bases modulo the primes of one set of leading monomials, joined: each coefficient as its
/// residue modulo the product of the primes.
struct Gathered {
    leads: Vec<Vec<u64>>,
    polys: Vec<TermsOf<Number>>,
    modulus: Number,
    primes: Vec<u64>,
    /// The fractions of the residues, when all of them have one.
    candidate: Option<Vec<TermsOf<Rational>>>,
    /// The candidate that failed the exact check, not to be checked again.
    failed: Option<Vec<TermsOf<Rational>>>,
    /// Where the lifting to fractions failed last: it is tried first the next time.
    hint: (usize, usize),
}

impl Gathered {
    fn new(leads: Vec<Vec<u64>>) -> Gathered {
        Gathered {
            polys: vec![Vec::new(); leads.len()],
            leads,
            modulus: Number::from(1u8),
            primes: Vec::new(),
            candidate: None,
            failed: None,
            hint: (0, 0),
        }
    }

    /// Joins the basis modulo `p`: `x ← x + M·((r - x)·M⁻¹ mod p)` for each coefficient `x`
    /// modulo the product `M` so far and its residue `r` modulo `p`, a term that one side has
    /// not being 0 there.
    fn join(&mut self, shape: &Shape, p: u64, basis: &[Terms]) {
        let inv = inverse(residue(&self.modulus, p), p);
        let step = |x: &Number, r: u64| -> Number {
            let xr = residue(x, p);
            let d = if r >= xr { r - xr } else { p - (xr - r) };
            x + &(&self.modulus * &Number::from(mul(d, inv, p)))
        };
        for (old, new) in self.polys.iter_mut().zip(basis) {
            let mut merged = Vec::with_capacity(old.len().max(new.len()));
            let mut left = core::mem::take(old).into_iter().peekable();
            let mut right = new.iter().peekable();
            loop {
                let order = match (left.peek(), right.peek()) {
                    (None, None) => break,
                    (Some(_), None) => Ordering::Greater,
                    (None, Some(_)) => Ordering::Less,
                    (Some(l), Some(r)) => shape.compare(&l.0, &r.0),
                };
                match order {
                    Ordering::Greater => {
                        let (f, x) = left.next().expect("a term");
                        let x = step(&x, 0);
                        merged.push((f, x));
                    }
                    Ordering::Less => {
                        let (f, r) = right.next().expect("a term");
                        merged.push((f.clone(), step(&Number::default(), *r)));
                    }
                    Ordering::Equal => {
                        let (f, x) = left.next().expect("a term");
                        let (_, r) = right.next().expect("a term");
                        merged.push((f, step(&x, *r)));
                    }
                }
            }
            *old = merged;
        }
        self.modulus = &self.modulus * &Number::from(p);
        self.primes.push(p);
    }

    /// Lifts the residues to fractions, each the one of numerator and denominator below
    /// `√(M/2)`; the candidate is all of them, or none if a residue has no such fraction.
    fn lift(&mut self) {
        self.candidate = None;
        let (i, j) = self.hint;
        if let Some((_, x)) = self.polys.get(i).and_then(|g| g.get(j))
            && Rational::reconstruct(x, &self.modulus).is_none()
        {
            return;
        }
        let mut out = Vec::with_capacity(self.polys.len());
        for (i, g) in self.polys.iter().enumerate() {
            let mut terms = Vec::with_capacity(g.len());
            for (j, (f, x)) in g.iter().enumerate() {
                match Rational::reconstruct(x, &self.modulus) {
                    Some(q) if q.is_zero() => {}
                    Some(q) => terms.push((f.clone(), q)),
                    None => {
                        self.hint = (i, j);
                        return;
                    }
                }
            }
            out.push(terms);
        }
        self.candidate = Some(out);
    }
}

/// Whether the candidate, reduced modulo `p`, is this basis modulo `p`.
fn agrees(shape: &Shape, candidate: &[TermsOf<Rational>], p: u64, basis: &[Terms]) -> bool {
    candidate.len() == basis.len()
        && candidate.iter().zip(basis).all(|(c, b)| {
            let mut right = b.iter().peekable();
            for (f, q) in c {
                let den = residue(q.denom(), p);
                if den == 0 {
                    return false;
                }
                let value = mul(residue(q.numer(), p), inverse(den, p), p);
                match right.peek() {
                    Some((g, r)) if shape.compare(f, g) == Ordering::Equal => {
                        if *r != value {
                            return false;
                        }
                        right.next();
                    }
                    // A term of the basis that the candidate has not.
                    Some((g, _)) if shape.compare(f, g) == Ordering::Less => return false,
                    _ => {
                        if value != 0 {
                            return false;
                        }
                    }
                }
            }
            right.peek().is_none()
        })
}

/// Whether `candidate`, of leading coefficients 1, is a Gröbner basis by whose elements every
/// one of `generators` reduces to zero, in exact arithmetic: the S-polynomial of every pair
/// that Gebauer and Möller's criteria leave reduces to zero.
fn verified(
    shape: &Shape,
    generators: &[MPolynomial<Rational>],
    candidate: &[MPolynomial<Rational>],
) -> bool {
    let divisors: Vec<&MPolynomial<Rational>> = candidate.iter().collect();
    if generators.iter().any(|g| !g.div_rem(&divisors).1.is_zero()) {
        return false;
    }
    let ring = &candidate[0].ring;
    let width = shape.fields();
    let mut table = Table::new(shape.clone());
    let mut pairs = Pairs::default();
    for g in candidate {
        let mut f = g.fields(0);
        f.resize(width, 0);
        let lead = table.intern(&f);
        pairs.update(&mut table, lead, 0);
    }
    let one = Rational::from_integer(Number::from(1u8));
    let half = |table: &Table, lcm: &[u64], i: usize| -> MPolynomial<Rational> {
        let by: Vec<u64> = lcm
            .iter()
            .zip(table.get(pairs.lead[i]))
            .map(|(a, b)| a - b)
            .collect();
        let by =
            MPolynomial::from_fields(ring, vec![(by[..ring.d.rows.len()].to_vec(), one.clone())]);
        &by * &candidate[i]
    };
    pairs.pairs.iter().all(|q| {
        let lcm = table.get(q.lcm).to_vec();
        let s = &half(&table, &lcm, q.i) - &half(&table, &lcm, q.j);
        s.div_rem(&divisors).1.is_zero()
    })
}

/// The reduced Gröbner basis over the rationals of the ideal of `generators`, of the ring
/// `ring`; the primes `forced` are taken first, then the primes below `2^62` from the top down.
pub(super) fn basis(
    ring: &Ring<Rational>,
    generators: &[MPolynomial<Rational>],
    forced: &[u64],
) -> (Vec<MPolynomial<Rational>>, RationalStats) {
    let mut stats = RationalStats::default();
    for g in generators {
        ring.same(&g.ring);
    }
    for &p in forced {
        assert!(is_prime_u64(p), "{p} is not a prime");
    }
    let own = Shape::of(ring);
    let integers = integral(generators, own.fields());
    if integers.is_empty() {
        return (Vec::new(), stats);
    }
    if integers
        .iter()
        .any(|g| g.len() == 1 && g[0].0.iter().all(|&x| x == 0))
    {
        return (vec![ring.one()], stats);
    }
    let degrees = homogeneous::degrees(&own, &integers);
    stats.homogenised = degrees.iter().any(|d| !d.1);
    let (shape, work_ring) = if stats.homogenised {
        let shape = homogeneous::homogeneous_shape(&own);
        let work = homogeneous_ring(ring, &shape);
        (shape, work)
    } else {
        (own.clone(), ring.clone())
    };
    // The generators in the shape of the computation, the leading term first.
    let work: Vec<TermsOf<Number>> = integers
        .iter()
        .zip(&degrees)
        .map(|(g, &(top, _))| {
            let mut terms = if stats.homogenised {
                homogeneous::homogenise(&own, top, g)
            } else {
                g.clone()
            };
            terms.sort_by(|a, b| shape.compare(&b.0, &a.0));
            terms
        })
        .collect();
    let rows = work_ring.d.rows.len();
    let exact: Vec<MPolynomial<Rational>> = work
        .iter()
        .map(|g| {
            let terms = g
                .iter()
                .map(|(f, c)| (f[..rows].to_vec(), Rational::from_integer(c.clone())))
                .collect();
            MPolynomial::from_fields(&work_ring, terms)
        })
        .collect();
    let in_ring = |terms: &[TermsOf<Rational>]| -> Vec<MPolynomial<Rational>> {
        terms
            .iter()
            .map(|g| {
                let terms = g
                    .iter()
                    .map(|(f, c)| (f[..rows].to_vec(), c.clone()))
                    .collect();
                MPolynomial::from_fields(&work_ring, terms)
            })
            .collect()
    };

    let mut gathered: Option<Gathered> = None;
    // How many primes gave each set of leading monomials.
    let mut votes: Vec<(Vec<Vec<u64>>, usize)> = Vec::new();
    // Whether Arnold's rule was overruled by the count of the primes, which then decides alone.
    let mut by_count = false;
    let mut used: Vec<u64> = Vec::new();
    let mut word = WordStats::default();
    let primes = forced.iter().copied().chain(Descending((1 << 62) + 1));
    for p in primes {
        if used.contains(&p) {
            continue;
        }
        used.push(p);
        if work.iter().any(|g| residue(&g[0].1, p) == 0) {
            stats.skipped += 1;
            continue;
        }
        let modulo: Vec<Terms> = work
            .iter()
            .map(|g| g.iter().map(|(f, c)| (f.clone(), residue(c, p))).collect())
            .collect();
        let found = engine::basis(&shape, p, &modulo, &mut word);
        stats.primes += 1;
        let leads: Vec<Vec<u64>> = found.iter().map(|g| g[0].0.clone()).collect();
        let at = match votes.iter().position(|v| v.0 == leads) {
            Some(at) => at,
            None => {
                votes.push((leads.clone(), 0));
                votes.len() - 1
            }
        };
        votes[at].1 += 1;
        let count = votes[at].1;
        if let Some(g) = &gathered
            && g.leads != leads
        {
            let theirs = votes.iter().find(|v| v.0 == g.leads).map_or(0, |v| v.1);
            // Three primes more for the new set than for the gathered one overrule the
            // rule: unlucky primes are few, and a rule that erred would err for ever.
            let outvoted = count >= theirs + 3;
            let by_rule = !by_count && first_is_unlucky(&shape, &g.leads, &leads);
            if !(outvoted || by_rule) {
                stats.unlucky += 1;
                continue;
            }
            by_count |= outvoted && !by_rule;
            stats.unlucky += g.primes.len();
            stats.restarts += 1;
            gathered = None;
        }
        let g = gathered.get_or_insert_with(|| Gathered::new(leads));
        if let Some(candidate) = &g.candidate {
            // The candidate has stood for one more prime: it is checked exactly.
            if agrees(&shape, candidate, p, &found) && g.failed.as_ref() != Some(candidate) {
                stats.verifications += 1;
                let polys = in_ring(candidate);
                if verified(&shape, &exact, &polys) {
                    return (finish(ring, &own, polys, stats.homogenised), stats);
                }
                stats.failed += 1;
                g.failed = Some(candidate.clone());
            }
        }
        g.join(&shape, p, &found);
        g.lift();
    }
    unreachable!("the primes do not end")
}

/// The basis of the ring asked for, of the basis of the computation: itself, or, where the
/// generators were made homogeneous, with the added variable put to 1, the elements kept
/// whose leading monomial no other's divides, and their other terms reduced.
fn finish(
    ring: &Ring<Rational>,
    own: &Shape,
    polys: Vec<MPolynomial<Rational>>,
    homogenised: bool,
) -> Vec<MPolynomial<Rational>> {
    if !homogenised {
        return polys
            .iter()
            .map(|g| {
                let terms = (0..g.len())
                    .map(|i| (g.fields(i), g.coeffs[i].clone()))
                    .collect();
                MPolynomial::from_fields(ring, terms)
            })
            .collect();
    }
    let mut plain: Vec<MPolynomial<Rational>> = polys
        .iter()
        .map(|g| {
            let terms = (0..g.len())
                .map(|i| (homogeneous::plain(&g.fields(i)), g.coeffs[i].clone()))
                .collect();
            MPolynomial::from_fields(ring, terms)
        })
        .collect();
    plain.sort_by(|a, b| own.compare(&a.fields(0), &b.fields(0)));
    let leads: Vec<Vec<u64>> = plain
        .iter()
        .map(|g| g.leading_exponents().expect("a leading term"))
        .collect();
    // The first of each leading monomial that no other divides.
    let keep: Vec<usize> = (0..plain.len())
        .filter(|&i| {
            !(0..plain.len()).any(|j| {
                j != i
                    && leads[j].iter().zip(&leads[i]).all(|(a, b)| a <= b)
                    && (leads[j] != leads[i] || j < i)
            })
        })
        .collect();
    let divisors: Vec<&MPolynomial<Rational>> = keep.iter().map(|&i| &plain[i]).collect();
    keep.iter()
        .map(|&i| {
            let g = &plain[i];
            let lead = MPolynomial::from_fields(ring, vec![(g.fields(0), g.coeffs[0].clone())]);
            let tail = (g - &lead).div_rem(&divisors).1;
            &lead + &tail
        })
        .collect()
}
