//! The change of the monomial order of a zero-dimensional ideal by linear algebra: the
//! algorithm of Faugère, Gianni, Lazard and Mora ("Efficient computation of zero-dimensional
//! Gröbner bases by change of ordering", JSC 1993).
//!
//! The quotient of the ring by a zero-dimensional ideal is a vector space of a finite
//! dimension `D` with the standard monomials of a Gröbner basis as its basis. The product by a
//! variable is a linear map of it, a matrix of `D` columns, and the normal form of any monomial
//! is the image of the vector of `1` by the matrices of its variables. With them a basis for
//! another order is a matter of finding, among the monomials taken in that order, those whose
//! vectors depend on the vectors of the smaller ones.
//!
//! Over the rationals the linear algebra is done modulo primes of one word, the results are
//! joined by the Chinese remainder theorem and lifted to fractions, and what comes out is
//! proved before it is returned.

use super::MPolynomial;
use super::coeff::WordPrime;
use super::coeff::sealed::Coefficient as _;
use super::groebner::{Field, GroebnerBasis};
use super::ring::Ring;
use super::solve::eliminant;
use super::solve::verify::vanishes;
use crate::math::numbers::{Number, is_prime_u64};
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;
use core::cell::RefCell;
use core::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

/// The key of a monomial of the exponents `e` that sorts as the ring's order does: the fields
/// of the order, an inverted one complemented.
pub(crate) fn sort_key<T: Field>(ring: &Ring<T>, e: &[u64]) -> Vec<u64> {
    ring.fields(e)
        .iter()
        .zip(&ring.d.rows)
        .map(|(&f, row)| if row.inverted { !f } else { f })
        .collect()
}

/// How the normal form of a product `x·b` of a variable and a standard monomial is made, when
/// the product is not a standard monomial itself.
enum Step {
    /// The product is the leading monomial of this element of the basis: its tail, negated.
    Lead(usize),
    /// The product is `x_var` times an earlier product of the list, whose normal form is known:
    /// the matrix of the variable applied to it.
    Product { var: usize, of: usize },
}

/// A column of the matrix of a variable.
#[derive(Clone, Copy)]
enum Column {
    /// The product is the standard monomial of this number.
    Unit(usize),
    /// The product is not standard: the normal form of this number.
    Dense(usize),
}

/// The monomials of the quotient by a zero-dimensional ideal, without its coefficients: the
/// standard monomials of a Gröbner basis and the plan of the matrices of the variables.
pub(crate) struct Frame {
    /// The standard monomials, ascending in the order of the basis: the first is 1.
    pub(crate) std: Vec<Vec<u64>>,
    /// The number of each standard monomial.
    pub(crate) index: HashMap<Vec<u64>, usize>,
    /// The products of a variable and a standard monomial that are not standard, each once,
    /// ascending in the order of the basis.
    steps: Vec<Step>,
    /// The columns of the matrix of each variable.
    columns: Vec<Vec<Column>>,
}

impl Frame {
    /// The frame of the quotient by the ideal of `basis`, `None` unless the ideal is
    /// zero-dimensional.
    ///
    /// The products `x·b` that are not standard are the border. Taken in ascending order, each
    /// is either the leading monomial of an element of the basis, or a variable times a smaller
    /// monomial of the border, whose normal form has only standard monomials that are smaller
    /// still, so that their products by the variable are already known: nothing is divided.
    pub(crate) fn new<T: Field>(basis: &GroebnerBasis<T>) -> Option<Frame> {
        let ring = basis.ring();
        let n = ring.variables();
        let std = basis.standard_monomials()?;
        let index: HashMap<Vec<u64>, usize> = std
            .iter()
            .enumerate()
            .map(|(i, e)| (e.clone(), i))
            .collect();
        let leads: HashMap<Vec<u64>, usize> = basis
            .leading_monomials()
            .into_iter()
            .enumerate()
            .map(|(i, e)| (e, i))
            .collect();
        let times = |b: &[u64], v: usize| {
            let mut m = b.to_vec();
            m[v] = m[v].checked_add(1).expect("the exponents overflow");
            m
        };
        let mut border: BTreeMap<Vec<u64>, Vec<u64>> = BTreeMap::new();
        for b in &std {
            for v in 0..n {
                let m = times(b, v);
                if !index.contains_key(&m) {
                    border.insert(sort_key(ring, &m), m);
                }
            }
        }
        let mut place: HashMap<&[u64], usize> = HashMap::new();
        let mut steps = Vec::with_capacity(border.len());
        for (id, m) in border.values().enumerate() {
            let step = match leads.get(m) {
                Some(&g) => Step::Lead(g),
                None => (0..n)
                    .filter(|&v| m[v] > 0)
                    .find_map(|v| {
                        let mut less = m.clone();
                        less[v] -= 1;
                        place
                            .get(less.as_slice())
                            .map(|&of| Step::Product { var: v, of })
                    })
                    .expect("a monomial of the border that is no leading monomial has a divisor in the border"),
            };
            steps.push(step);
            place.insert(m, id);
        }
        let columns = (0..n)
            .map(|v| {
                std.iter()
                    .map(|b| {
                        let m = times(b, v);
                        match index.get(&m) {
                            Some(&i) => Column::Unit(i),
                            None => Column::Dense(place[m.as_slice()]),
                        }
                    })
                    .collect()
            })
            .collect();
        Some(Frame {
            std,
            index,
            steps,
            columns,
        })
    }

    /// The dimension of the quotient.
    pub(crate) fn dimension(&self) -> usize {
        self.std.len()
    }

    /// The tails of the elements of a basis on the standard monomials: for each element the
    /// numbers of the monomials after its leading one, with their coefficients.
    pub(crate) fn tails<T: Field>(&self, basis: &GroebnerBasis<T>) -> Vec<Vec<(usize, T)>> {
        basis
            .polynomials()
            .iter()
            .map(|g| {
                g.terms()
                    .skip(1)
                    .map(|(c, e)| (self.index[&e], c.clone()))
                    .collect()
            })
            .collect()
    }
}

/// The matrices of the variables on the standard monomials of a [`Frame`], with coefficients
/// of a field.
pub(crate) struct Tables<T: Field> {
    pub(crate) ctx: T::Context,
    /// The normal forms of the frame's steps, each a vector on the standard monomials.
    dense: Vec<Vec<T>>,
}

impl<T: Field> Tables<T> {
    /// The matrices from the tails of a monic reduced basis.
    pub(crate) fn new(frame: &Frame, ctx: &T::Context, tails: &[Vec<(usize, T)>]) -> Tables<T> {
        let mut tables = Tables {
            ctx: ctx.clone(),
            dense: Vec::with_capacity(frame.steps.len()),
        };
        for step in &frame.steps {
            let vector = match step {
                Step::Lead(g) => {
                    let mut v = vec![T::zero(ctx); frame.dimension()];
                    for (i, c) in &tails[*g] {
                        v[*i] = T::neg(ctx, c);
                    }
                    v
                }
                Step::Product { var, of } => tables.times(frame, *var, &tables.dense[*of]),
            };
            tables.dense.push(vector);
        }
        tables
    }

    /// The vector of the monomial 1.
    pub(crate) fn one(&self, frame: &Frame) -> Vec<T> {
        let mut v = vec![T::zero(&self.ctx); frame.dimension()];
        let zero = vec![0u64; frame.columns.len()];
        v[frame.index[&zero]] = T::one(&self.ctx);
        v
    }

    /// The product of the class of the vector `x` by the variable `var`: its matrix applied.
    pub(crate) fn times(&self, frame: &Frame, var: usize, x: &[T]) -> Vec<T> {
        let ctx = &self.ctx;
        let one = T::one(ctx);
        let mut sums: Vec<T::Sum> = (0..x.len()).map(|_| T::sum(ctx)).collect();
        for (c, column) in x.iter().zip(&frame.columns[var]) {
            if c.is_zero() {
                continue;
            }
            match *column {
                Column::Unit(i) => T::sum_add_mul(ctx, &mut sums[i], c, &one),
                Column::Dense(id) => {
                    for (s, y) in sums.iter_mut().zip(&self.dense[id]) {
                        if !y.is_zero() {
                            T::sum_add_mul(ctx, s, c, y);
                        }
                    }
                }
            }
        }
        sums.iter_mut().map(|s| T::sum_take(ctx, s)).collect()
    }

    /// The product of the class of the vector `x` by the class of the polynomial `h`, whose
    /// terms are given as coefficients and exponents.
    pub(crate) fn times_polynomial(&self, frame: &Frame, h: &[(T, Vec<u64>)], x: &[T]) -> Vec<T> {
        let ctx = &self.ctx;
        let mut out = vec![T::zero(ctx); x.len()];
        for (c, e) in h {
            let mut v = x.to_vec();
            for (var, &power) in e.iter().enumerate() {
                for _ in 0..power {
                    v = self.times(frame, var, &v);
                }
            }
            for (o, y) in out.iter_mut().zip(&v) {
                *o = T::add(ctx, o, &T::mul(ctx, c, y));
            }
        }
        out
    }
}

/// Vectors taken one by one and kept in echelon form, each with its combination of the
/// independent ones.
pub(crate) struct Echelon<T: Field> {
    ctx: T::Context,
    /// By the column of the pivot: a row with the pivot 1 and zeros before it, and the
    /// combination of the independent vectors that it is.
    rows: Vec<Option<(Vec<T>, Vec<T>)>>,
    /// The number of the independent vectors.
    pub(crate) rank: usize,
}

impl<T: Field> Echelon<T> {
    pub(crate) fn new(ctx: &T::Context, width: usize) -> Echelon<T> {
        Echelon {
            ctx: ctx.clone(),
            rows: (0..width).map(|_| None).collect(),
            rank: 0,
        }
    }

    /// Takes the vector `v`. If it depends on the independent vectors taken before, the
    /// coefficients `λ` with `v = Σ λₖuₖ` over them, in the sequence they came; otherwise it is
    /// kept as the next independent vector, and `None`.
    pub(crate) fn insert(&mut self, mut v: Vec<T>) -> Option<Vec<T>> {
        let ctx = &self.ctx;
        // The rest is `v` plus `combination` of the independent vectors.
        let mut combination = vec![T::zero(ctx); self.rank];
        for column in 0..v.len() {
            if v[column].is_zero() {
                continue;
            }
            match &self.rows[column] {
                Some((row, of)) => {
                    let c = v[column].clone();
                    for (x, y) in v[column..].iter_mut().zip(&row[column..]) {
                        if !y.is_zero() {
                            *x = T::sub(ctx, x, &T::mul(ctx, &c, y));
                        }
                    }
                    for (x, y) in combination.iter_mut().zip(of) {
                        if !y.is_zero() {
                            *x = T::sub(ctx, x, &T::mul(ctx, &c, y));
                        }
                    }
                }
                None => {
                    // A new pivot: the row is (v + combination·u) / pivot, and v is the new u.
                    let inverse = T::div(ctx, &T::one(ctx), &v[column]).expect("a field");
                    for x in &mut v[column..] {
                        *x = T::mul(ctx, x, &inverse);
                    }
                    for x in &mut combination {
                        *x = T::mul(ctx, x, &inverse);
                    }
                    combination.push(inverse);
                    self.rows[column] = Some((v, combination));
                    self.rank += 1;
                    return None;
                }
            }
        }
        // 0 = v + combination·u.
        Some(combination.iter().map(|x| T::neg(ctx, x)).collect())
    }
}

/// A basis for another order, by its monomials and coefficients.
pub(crate) struct Converted<T> {
    /// The keys of the standard monomials in the new order, ascending.
    pub(crate) keys: Vec<Vec<u64>>,
    /// The standard monomials, as the keys.
    pub(crate) std: Vec<Vec<u64>>,
    /// The leading monomials of the reduced basis, ascending.
    pub(crate) leads: Vec<Vec<u64>>,
    /// For each leading monomial `m` the coefficients `λ` of `m − Σ λₖ·stdₖ`, an element of the
    /// reduced basis; as many as the standard monomials below `m`.
    pub(crate) tails: Vec<Vec<T>>,
}

/// A monomial that waits for its turn, and the standard monomial and the variable it is the
/// product of.
type Waiting = (Vec<u64>, Option<(usize, usize)>);

/// The standard monomials of an image by their keys and by their exponents, and the leading
/// monomials.
type Staircase = (Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<Vec<u64>>);

/// The reduced basis for the order whose sorting key of a monomial is `key`: the monomials are
/// taken in ascending order, each a variable times a standard one found before; a monomial
/// whose vector depends on those of the standard monomials before it is a leading monomial,
/// and its multiples are passed over.
pub(crate) fn enumerate<T: Field>(
    frame: &Frame,
    tables: &Tables<T>,
    key: &dyn Fn(&[u64]) -> Vec<u64>,
) -> Converted<T> {
    let n = frame.columns.len();
    let mut echelon = Echelon::new(&tables.ctx, frame.dimension());
    let mut out = Converted {
        keys: Vec::new(),
        std: Vec::new(),
        leads: Vec::new(),
        tails: Vec::new(),
    };
    let mut vectors: Vec<Vec<T>> = Vec::new();
    let mut waiting: BTreeMap<Vec<u64>, Waiting> = BTreeMap::new();
    let one = vec![0u64; n];
    waiting.insert(key(&one), (one, None));
    while let Some((k, (m, from))) = waiting.pop_first() {
        if out
            .leads
            .iter()
            .any(|l: &Vec<u64>| l.iter().zip(&m).all(|(a, b)| a <= b))
        {
            continue;
        }
        let vector = match from {
            None => tables.one(frame),
            Some((of, var)) => tables.times(frame, var, &vectors[of]),
        };
        match echelon.insert(vector.clone()) {
            Some(tail) => {
                out.leads.push(m);
                out.tails.push(tail);
            }
            None => {
                let of = out.std.len();
                for var in 0..n {
                    let mut next = m.clone();
                    next[var] = next[var].checked_add(1).expect("the exponents overflow");
                    waiting.entry(key(&next)).or_insert((next, Some((of, var))));
                }
                out.keys.push(k);
                out.std.push(m);
                vectors.push(vector);
            }
        }
    }
    out
}

thread_local! {
    /// Primes that the tests put before the others.
    static FIRST: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// The primes of one word from just below `2^63` down, after those that a test has put first.
pub(crate) struct Primes {
    first: std::vec::IntoIter<u64>,
    next: u64,
}

impl Primes {
    pub(crate) fn new() -> Primes {
        Primes {
            first: FIRST.with(|f| f.borrow().clone()).into_iter(),
            next: 1 << 63,
        }
    }
}

impl Iterator for Primes {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        if let Some(p) = self.first.next() {
            return Some(p);
        }
        loop {
            self.next -= 1;
            if is_prime_u64(self.next) {
                return Some(self.next);
            }
        }
    }
}

/// The residue of a fraction modulo the prime of `ctx`, `None` if the prime divides the
/// denominator.
pub(crate) fn residue(ctx: &WordPrime, x: &Rational) -> Option<u64> {
    let numer = u64::from_number(ctx, x.numer());
    if x.is_integer() {
        return Some(numer);
    }
    u64::div(ctx, &numer, &u64::from_number(ctx, x.denom()))
}

/// The values of a computation over the rationals, by its images modulo primes.
///
/// `image` computes modulo a prime: a shape, and the values as residues, whose number and
/// meaning the shape decides; `None` for a prime the computation cannot use. Of two different
/// shapes `luck` tells the one that cannot be the shape over the rationals as the greater. The
/// images of the least shape seen are joined by the Chinese remainder theorem; when the joined
/// residues lift to fractions that agree with the image modulo one more prime, `verify` decides
/// exactly whether they are the values, and the first that it accepts are returned. A prime
/// whose shape is not the least so far is put aside.
///
/// The computation must be such that an image of the shape over the rationals is the image of
/// the values over the rationals: then the loop ends, since all but finitely many primes give
/// that shape.
pub(crate) fn lift<S>(
    mut image: impl FnMut(u64) -> Option<(S, Vec<u64>)>,
    luck: impl Fn(&S, &S) -> Ordering,
    mut verify: impl FnMut(&S, &[Rational]) -> bool,
) -> (S, Vec<Rational>) {
    struct Gathered<S> {
        shape: S,
        residues: Vec<Number>,
        modulus: Number,
        primes: usize,
    }
    let mut gathered: Option<Gathered<S>> = None;
    let mut candidate: Option<Vec<Rational>> = None;
    let mut failed: Option<Vec<Rational>> = None;
    // The number of primes at which fractions are looked for next, and the value that had none.
    let mut next_try = 1usize;
    let mut hint = 0usize;
    for p in Primes::new() {
        let Some((shape, values)) = image(p) else {
            continue;
        };
        let ctx = WordPrime::new(p);
        match gathered.as_ref().map(|g| luck(&shape, &g.shape)) {
            Some(Ordering::Greater) => continue,
            Some(Ordering::Less) => {
                gathered = None;
                candidate = None;
            }
            Some(Ordering::Equal) => {
                if let Some(c) = candidate.take() {
                    let agrees = c
                        .iter()
                        .zip(&values)
                        .all(|(x, r)| residue(&ctx, x) == Some(*r));
                    if agrees {
                        let g = gathered.take().expect("the images");
                        if verify(&g.shape, &c) {
                            return (g.shape, c);
                        }
                        gathered = Some(g);
                        failed = Some(c);
                    }
                }
            }
            None => {}
        }
        match &mut gathered {
            None => {
                gathered = Some(Gathered {
                    shape,
                    residues: values.iter().map(|&r| Number::from(r)).collect(),
                    modulus: Number::from(p),
                    primes: 1,
                });
                next_try = 1;
                hint = 0;
            }
            Some(g) => {
                // x ← x + M·((r − x)·M⁻¹ mod p), for the product M of the primes so far.
                let inverse = u64::div(&ctx, &1, &u64::from_number(&ctx, &g.modulus))
                    .expect("a prime that is new");
                for (x, &r) in g.residues.iter_mut().zip(&values) {
                    let difference = u64::sub(&ctx, &r, &u64::from_number(&ctx, x));
                    if difference != 0 {
                        *x += &(&g.modulus * &Number::from(u64::mul(&ctx, &difference, &inverse)));
                    }
                }
                g.modulus = &g.modulus * &Number::from(p);
                g.primes += 1;
            }
        }
        let g = gathered.as_mut().expect("the images");
        if g.primes < next_try {
            continue;
        }
        next_try = g.primes + 1 + g.primes / 4;
        let lifted = |i: usize| Rational::reconstruct(&g.residues[i], &g.modulus);
        if !g.residues.is_empty() && lifted(hint.min(g.residues.len() - 1)).is_none() {
            continue;
        }
        let mut all = Vec::with_capacity(g.residues.len());
        for i in 0..g.residues.len() {
            match lifted(i) {
                Some(x) => all.push(x),
                None => {
                    hint = i;
                    break;
                }
            }
        }
        if all.len() == g.residues.len() && failed.as_ref() != Some(&all) {
            candidate = Some(all);
        }
    }
    unreachable!("the primes do not end")
}

/// The quotient by a zero-dimensional ideal of the rationals, ready to be taken modulo primes.
pub(crate) struct Modular {
    pub(crate) frame: Frame,
    tails: Vec<Vec<(usize, Rational)>>,
}

impl Modular {
    /// `None` unless the ideal is zero-dimensional.
    pub(crate) fn new(basis: &GroebnerBasis<Rational>) -> Option<Modular> {
        let frame = Frame::new(basis)?;
        let tails = frame.tails(basis);
        Some(Modular { frame, tails })
    }

    /// The matrices of the variables modulo `p`, `None` if `p` divides a denominator of the
    /// basis. They are the images of the matrices over the rationals, which are made of the
    /// coefficients of the basis by sums and products only.
    pub(crate) fn tables(&self, p: u64) -> Option<Tables<u64>> {
        let ctx = WordPrime::new(p);
        let tails = self
            .tails
            .iter()
            .map(|t| {
                t.iter()
                    .map(|(i, c)| Some((*i, residue(&ctx, c)?)))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Tables::new(&self.frame, &ctx, &tails))
    }
}

/// The polynomials of a converted basis in `target`, whose variable `place[v]` is the variable
/// `v` of the monomials.
fn polynomials<T: Field>(
    target: &Ring<T>,
    place: &[usize],
    std: &[Vec<u64>],
    leads: &[Vec<u64>],
    tails: &[Vec<T>],
) -> Vec<MPolynomial<T>> {
    let ctx = target.ctx();
    let moved = |e: &[u64]| {
        let mut to = vec![0u64; e.len()];
        for (x, at) in e.iter().zip(place) {
            to[*at] = *x;
        }
        to
    };
    leads
        .iter()
        .zip(tails)
        .map(|(lead, tail)| {
            let mut terms = vec![(T::one(ctx), moved(lead))];
            for (c, e) in tail.iter().zip(std) {
                if !c.is_zero() {
                    terms.push((T::neg(ctx, c), moved(e)));
                }
            }
            target.from_terms(&terms)
        })
        .collect()
}

/// The variable of `target` that each variable of `source` is, by their names.
///
/// # Panics
///
/// Panics if the rings have not the same variables and coefficients.
fn places<T: Field>(source: &Ring<T>, target: &Ring<T>) -> Vec<usize> {
    assert!(
        source.variables() == target.variables() && source.ctx() == target.ctx(),
        "the rings have not the same variables and coefficients"
    );
    source
        .names()
        .iter()
        .map(|name| {
            target
                .names()
                .iter()
                .position(|other| other == name)
                .expect("the rings have not the same variables")
        })
        .collect()
}

/// The sorting key in `target` of a monomial of the variables of the source.
fn target_key<'a, T: Field>(
    target: &'a Ring<T>,
    place: &'a [usize],
) -> impl Fn(&[u64]) -> Vec<u64> + 'a {
    move |e: &[u64]| {
        let mut to = vec![0u64; e.len()];
        for (x, at) in e.iter().zip(place) {
            to[*at] = *x;
        }
        sort_key(target, &to)
    }
}

/// The basis of the ideal of `basis` for the order of `target`, with the arithmetic of the
/// coefficients themselves; `None` unless the quotient is of a finite dimension.
pub(crate) fn convert_exact<T: Field>(
    basis: &GroebnerBasis<T>,
    target: &Ring<T>,
) -> Option<GroebnerBasis<T>> {
    let place = places(basis.ring(), target);
    if basis.is_whole_ring() {
        return Some(GroebnerBasis::from_reduced(target, vec![target.one()]));
    }
    let frame = Frame::new(basis)?;
    let tables = Tables::new(&frame, basis.ring().ctx(), &frame.tails(basis));
    let found = enumerate(&frame, &tables, &target_key(target, &place));
    let polys = polynomials(target, &place, &found.std, &found.leads, &found.tails);
    Some(GroebnerBasis::from_reduced(target, polys))
}

/// The same over the rationals, modulo primes.
///
/// The shape of an image is its standard monomials. The vectors of the monomials are those
/// over the rationals taken modulo the prime, so vectors that are independent modulo the prime
/// are independent: at the first monomial where two images differ, the one that has it as a
/// standard monomial is right, and the smaller list of keys is the luckier. An image with the
/// standard monomials of the rationals has a matrix of their vectors that is invertible modulo
/// the prime, so that its coefficients are those of the rationals modulo the prime.
///
/// The candidate is proved by the normal forms of its polynomials by the given basis, all 0:
/// its polynomials are then of the ideal, so their leading monomials are leading monomials of
/// the ideal for the new order, and the monomials outside them, as many as the dimension of
/// the quotient by construction, include the standard monomials of the ideal for the new
/// order, which are as many. The two sets are equal, which makes the candidate a Gröbner
/// basis; it is the reduced one, monic with tails of standard monomials.
///
/// A candidate in shape position, `f(xₙ)` and `xᵢ − hᵢ(xₙ)`, is proved the other way, which
/// is much less work: the polynomials of the given basis are 0 at `xᵢ = hᵢ(t)` modulo `f(t)`,
/// so the ideal is in the candidate's. The leading monomials of the candidate have no variable
/// in common, which makes it a Gröbner basis of its own ideal, with a quotient of the
/// dimension of the given one: the two ideals are equal.
fn convert_rational(
    basis: &GroebnerBasis<Rational>,
    target: &Ring<Rational>,
) -> Option<GroebnerBasis<Rational>> {
    let place = places(basis.ring(), target);
    if basis.is_whole_ring() {
        return Some(GroebnerBasis::from_reduced(target, vec![target.one()]));
    }
    let modular = Modular::new(basis)?;
    let key = target_key(target, &place);
    let build = |shape: &Staircase, values: &[Rational]| {
        let mut rest = values;
        let tails: Vec<Vec<Rational>> = (0..shape.2.len())
            .map(|i| {
                // The standard monomials below the leading one.
                let below = shape.0.partition_point(|k| *k < key(&shape.2[i]));
                let (tail, after) = rest.split_at(below);
                rest = after;
                tail.to_vec()
            })
            .collect();
        polynomials(target, &place, &shape.1, &shape.2, &tails)
    };
    let (shape, values) = lift(
        |p| {
            let tables = modular.tables(p)?;
            let found = enumerate(&modular.frame, &tables, &key);
            let values = found.tails.concat();
            Some(((found.keys, found.std, found.leads), values))
        },
        |a, b| a.0.cmp(&b.0),
        |shape, values| {
            let polys = build(shape, values);
            let n = place.len();
            let candidate = GroebnerBasis::from_reduced(target, polys);
            if let Some((f, h)) = candidate.shape_position() {
                let x = Polynomial::<Rational>::x();
                let images: Vec<Polynomial<Rational>> = place
                    .iter()
                    .map(|&at| h.get(at).unwrap_or(&x).clone())
                    .collect();
                let form: Vec<Number> = place
                    .iter()
                    .map(|&at| Number::from(u8::from(at == n - 1)))
                    .collect();
                return vanishes(basis.polynomials(), &form, &f, &images, None);
            }
            candidate
                .polynomials()
                .iter()
                .all(|p| basis.contains(&p.in_ring_of(basis.ring(), &place)))
        },
    );
    Some(GroebnerBasis::from_reduced(target, build(&shape, &values)))
}

impl<T: Field> MPolynomial<T> {
    /// The polynomial in `ring`, whose variable `v` is the variable `place[v]` of this one's
    /// ring.
    pub(crate) fn in_ring_of(&self, ring: &Ring<T>, place: &[usize]) -> MPolynomial<T> {
        let terms: Vec<(T, Vec<u64>)> = self
            .terms()
            .map(|(c, e)| (c.clone(), place.iter().map(|&at| e[at]).collect()))
            .collect();
        ring.from_terms(&terms)
    }
}

/// What the linear algebra of a quotient is done with, sealed: the arithmetic of the
/// coefficients over a prime field, primes of one word and a proof over the rationals.
pub trait Quotients: Sized + super::coeff::Coefficient {
    /// The basis for the order of `target`.
    fn convert(basis: &GroebnerBasis<Self>, target: &Ring<Self>) -> Option<GroebnerBasis<Self>>;
    /// The minimal polynomial of the class of `h` in the quotient by the ideal of `basis`,
    /// monic, the constant first; `None` unless the ideal is zero-dimensional.
    fn minimal(basis: &GroebnerBasis<Self>, h: &MPolynomial<Self>) -> Option<Vec<Self>>;
}

impl Quotients for Rational {
    fn convert(
        basis: &GroebnerBasis<Rational>,
        target: &Ring<Rational>,
    ) -> Option<GroebnerBasis<Rational>> {
        convert_rational(basis, target)
    }
    fn minimal(
        basis: &GroebnerBasis<Rational>,
        h: &MPolynomial<Rational>,
    ) -> Option<Vec<Rational>> {
        eliminant::rational(basis, h)
    }
}

impl Quotients for u64 {
    fn convert(basis: &GroebnerBasis<u64>, target: &Ring<u64>) -> Option<GroebnerBasis<u64>> {
        convert_exact(basis, target)
    }
    fn minimal(basis: &GroebnerBasis<Self>, h: &MPolynomial<Self>) -> Option<Vec<Self>> {
        eliminant::exact(basis, h)
    }
}

impl Quotients for super::coeff::Residue {
    fn convert(basis: &GroebnerBasis<Self>, target: &Ring<Self>) -> Option<GroebnerBasis<Self>> {
        convert_exact(basis, target)
    }
    fn minimal(basis: &GroebnerBasis<Self>, h: &MPolynomial<Self>) -> Option<Vec<Self>> {
        eliminant::exact(basis, h)
    }
}

impl<T: Field> GroebnerBasis<T> {
    /// The reduced Gröbner basis of the same ideal for the order of `target`, a ring of the
    /// same variables (in any sequence) and coefficients, by the algorithm of Faugère, Gianni,
    /// Lazard and Mora: linear algebra in the quotient of the ring by the ideal instead of a
    /// second run of Buchberger's algorithm or F4. `None` if the quotient is not of a finite
    /// dimension, that is, if the ideal has infinitely many zeros; the whole ring is converted
    /// to itself.
    ///
    /// The matrices of the products by the variables on the standard monomials are made from
    /// the basis; then the monomials are taken in the order of `target`, and each whose normal
    /// form depends on those of the smaller ones gives an element of the new basis. The cost
    /// is about `n·D³` operations of coefficients for `n` variables and a quotient of the
    /// dimension `D`. Over the rationals the linear algebra is done modulo primes of one word
    /// and lifted, and the result is proved before it is returned: every polynomial of it has
    /// the normal form 0 by this basis.
    ///
    /// # Panics
    ///
    /// Panics if `target` has not the variables and the coefficients of the ring of the basis.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    /// use a::math::rational::Rational;
    ///
    /// let r = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
    /// let f: Vec<_> = ["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"]
    ///     .iter()
    ///     .map(|s| r.parse(s).unwrap())
    ///     .collect();
    /// let g = groebner_basis(&r, &f);
    /// let lex = g.convert(&r.with_order(Order::Lex)).unwrap();
    /// let text: Vec<String> = lex.polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["z^3 - 1", "y^2 + y*z + z^2", "x + y + z"]);
    /// // A curve has no such basis of a finite quotient.
    /// assert!(groebner_basis(&r, &f[..2]).convert(&r.with_order(Order::Lex)).is_none());
    /// ```
    pub fn convert(&self, target: &Ring<T>) -> Option<GroebnerBasis<T>> {
        T::convert(self, target)
    }

    /// The lexicographic basis of the same ideal, the variables in the sequence of this ring:
    /// [`convert`](GroebnerBasis::convert) to [`Order::Lex`](super::Order::Lex). `None` if the
    /// ideal has infinitely many zeros.
    ///
    /// The lexicographic basis of a zero-dimensional ideal is triangular: it has a polynomial
    /// in the last variable alone, and for each variable a polynomial whose leading monomial
    /// is a power of it, in that variable and the later ones.
    ///
    /// # Examples
    ///
    /// ```
    /// use a::math::mpoly::{Order, Ring, groebner_basis};
    ///
    /// let r = Ring::<u64>::modulo(&["x", "y"], Order::GradedRevLex, 101).unwrap();
    /// let g = groebner_basis(&r, &[r.parse("x^2 + y^2 - 5").unwrap(), r.parse("x*y - 2").unwrap()]);
    /// let lex = g.to_lex().unwrap();
    /// let text: Vec<String> = lex.polynomials().iter().map(|p| p.to_string()).collect();
    /// assert_eq!(text, ["y^4 + 96*y^2 + 4", "x + 51*y^3 + 48*y"]);
    /// assert!(lex.is_shape_position());
    /// ```
    pub fn to_lex(&self) -> Option<GroebnerBasis<T>> {
        self.convert(&self.ring().with_order(super::Order::Lex))
    }
}

/// The parts of this module that the tests reach, not of the library's interface.
#[doc(hidden)]
pub mod fglm_testing {
    use super::{Field, GroebnerBasis, Ring};

    /// The change of order with the arithmetic of the coefficients themselves, for the
    /// rationals too.
    pub fn convert_exact<T: Field>(
        basis: &GroebnerBasis<T>,
        target: &Ring<T>,
    ) -> Option<GroebnerBasis<T>> {
        super::convert_exact(basis, target)
    }

    /// Runs `f` with the computations over the rationals of this thread taking the primes
    /// `primes`, which are different, before their own: small primes, primes that divide a
    /// denominator and primes modulo which a result has another shape are met that way.
    pub fn with_first_primes<R>(primes: &[u64], f: impl FnOnce() -> R) -> R {
        super::FIRST.with(|first| *first.borrow_mut() = primes.to_vec());
        let result = f();
        super::FIRST.with(|first| first.borrow_mut().clear());
        result
    }
}
