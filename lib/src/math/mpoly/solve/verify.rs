//! The exact check of a parametrisation: whether polynomials in several variables are 0 at
//! polynomials in one variable, modulo a polynomial in that variable. The arithmetic is that
//! of integer polynomials, a class being a numerator over one integer.

use super::super::MPolynomial;
use crate::math::numbers::Number;
use crate::math::poly::Polynomial;
use crate::math::rational::Rational;
use std::collections::HashMap;

/// A polynomial modulo the modulus: `n / d` with an integer polynomial `n` of a degree below
/// the modulus's and an integer `d > 0`, without a common divisor of `d` and all of `n`.
#[derive(Clone)]
struct Class {
    n: Polynomial<Number>,
    d: Number,
}

/// The arithmetic modulo a primitive integer polynomial.
struct Modulus {
    f: Polynomial<Number>,
    lead: Number,
}

impl Modulus {
    /// The class of `n / d`.
    fn class(&self, n: &Polynomial<Number>, d: Number) -> Class {
        let steps = (n.length() + 1).saturating_sub(self.f.length());
        let (_, mut r) = n.pseudo_div_rem(&self.f);
        let mut d = d;
        for _ in 0..steps {
            d = &d * &self.lead;
        }
        let common = r.content().gcd(&d);
        if common != 1u8 && !common.is_zero() {
            r = Polynomial::new(r.coeffs().iter().map(|c| c.div_exact(&common)).collect());
            d = d.div_exact(&common);
        }
        if r.is_zero() {
            d = Number::from(1u8);
        }
        Class { n: r, d }
    }

    fn of(&self, p: &Polynomial<Rational>) -> Class {
        let (c, n) = p.to_primitive();
        self.class(&n.scale(c.numer()), c.denom().clone())
    }

    fn mul(&self, a: &Class, b: &Class) -> Class {
        self.class(&(&a.n * &b.n), &a.d * &b.d)
    }

    fn scale(&self, a: &Class, c: &Rational) -> Class {
        self.class(&a.n.scale(c.numer()), &a.d * c.denom())
    }

    fn add(&self, a: &Class, b: &Class) -> Class {
        let l = a.d.lcm(&b.d);
        let n = &a.n.scale(&l.div_exact(&a.d)) + &b.n.scale(&l.div_exact(&b.d));
        self.class(&n, l)
    }

    fn sub(&self, a: &Class, b: &Class) -> Class {
        self.add(
            a,
            &Class {
                n: -&b.n,
                d: b.d.clone(),
            },
        )
    }
}

/// Whether `xᵢ = images[i] / denominator` (or `images[i]` without a denominator), read modulo
/// `modulus`, makes every polynomial of `generators` 0 and the form `Σ form[i]·xᵢ` the
/// variable of the polynomials in one variable. With a denominator, a polynomial of the degree
/// `d` is taken as `denominator^d` times its value, which needs no inverse; the denominator
/// must be invertible modulo the modulus for the answer to mean what it says.
pub(crate) fn vanishes(
    generators: &[MPolynomial<Rational>],
    form: &[Number],
    modulus: &Polynomial<Rational>,
    images: &[Polynomial<Rational>],
    denominator: Option<&Polynomial<Rational>>,
) -> bool {
    let (_, f) = modulus.to_primitive();
    let ring = Modulus {
        lead: f.leading().expect("a modulus that is not 0").clone(),
        f,
    };
    let one = ring.of(&Polynomial::<Rational>::one());
    let images: Vec<Class> = images.iter().map(|p| ring.of(p)).collect();
    let denominator = denominator.map(|p| ring.of(p));
    // The form first: Σ cᵢ·imageᵢ = t·denominator.
    let mut sum = ring.of(&Polynomial::<Rational>::zero());
    for (c, image) in form.iter().zip(&images) {
        sum = ring.add(&sum, &ring.scale(image, &Rational::from_integer(c.clone())));
    }
    let t = ring.of(&Polynomial::<Rational>::x());
    let right = match &denominator {
        Some(den) => ring.mul(&t, den),
        None => t,
    };
    if !ring.sub(&sum, &right).n.is_zero() {
        return false;
    }
    // The value of each monomial is made once: a variable times a monomial made before.
    let mut monomials: HashMap<Vec<u64>, Class> = HashMap::new();
    for g in generators {
        let degree = usize::try_from(g.total_degree().unwrap_or(0)).expect("a degree that fits");
        // The terms by their degrees: with a denominator the sum of those of the degree `k`
        // is multiplied by its power `degree − k`.
        let mut by_degree: Vec<Option<Class>> = vec![None; degree + 1];
        for (c, e) in g.terms() {
            let k = usize::try_from(e.iter().sum::<u64>()).expect("a degree that fits");
            let term = ring.scale(&monomial(&ring, &images, &one, &mut monomials, &e), c);
            let at = if denominator.is_some() { k } else { 0 };
            by_degree[at] = Some(match by_degree[at].take() {
                None => term,
                Some(sum) => ring.add(&sum, &term),
            });
        }
        let mut value: Option<Class> = None;
        for part in by_degree {
            if let (Some(v), Some(den)) = (&value, &denominator) {
                value = Some(ring.mul(v, den));
            }
            value = match (value, part) {
                (Some(v), Some(p)) => Some(ring.add(&v, &p)),
                (v, p) => v.or(p),
            };
        }
        if value.is_some_and(|v| !v.n.is_zero()) {
            return false;
        }
    }
    true
}

/// The value of the monomial of the exponents `e` at the images.
fn monomial(
    ring: &Modulus,
    images: &[Class],
    one: &Class,
    known: &mut HashMap<Vec<u64>, Class>,
    e: &[u64],
) -> Class {
    if let Some(found) = known.get(e) {
        return found.clone();
    }
    let value = match e.iter().position(|&x| x > 0) {
        None => one.clone(),
        Some(v) => {
            let mut less = e.to_vec();
            less[v] -= 1;
            let rest = monomial(ring, images, one, known, &less);
            ring.mul(&rest, &images[v])
        }
    };
    known.insert(e.to_vec(), value.clone());
    value
}
