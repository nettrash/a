//! The ring of a polynomial: its variables, its monomial order and its coefficients' context.

use super::coeff::{BigPrime, Coefficient, Residue, WordPrime};
use crate::math::numbers::Number;
use std::sync::Arc;

/// A monomial order: which of two monomials is the greater. Every order here is a well-order
/// compatible with the product, and the variables rank as they are listed, the first the
/// greatest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Lexicographic: by the exponent of the first variable, then of the second, and so on.
    Lex,
    /// Graded lexicographic: by the total degree, then lexicographically.
    GradedLex,
    /// Graded reverse lexicographic: by the total degree, then the monomial with the *smaller*
    /// exponent of the last variable is the greater, then of the one before it, and so on.
    GradedRevLex,
    /// By the weighted degree `Σ wᵢeᵢ` of these weights, one a variable and none of them 0, then
    /// graded reverse lexicographic.
    Weighted(Vec<u64>),
    /// A block order: the variables in consecutive blocks of these sizes, which sum to the
    /// number of variables; graded reverse lexicographic in the first block, then in the second,
    /// and so on. It eliminates the variables of every block from those after it.
    Blocks(Vec<usize>),
}

impl Order {
    /// The block order that eliminates the first `k` variables: [`Order::Blocks`] of `k` and the
    /// rest, of `n` variables.
    pub fn elimination(k: usize, n: usize) -> Order {
        assert!(k <= n, "more variables to eliminate than there are");
        Order::Blocks([k, n - k].into_iter().filter(|&b| b > 0).collect())
    }
}

/// A field of a monomial's key: `Σ wᵢeᵢ`, compared as it is or inverted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    /// The weights, one a variable.
    pub(crate) w: Vec<u64>,
    /// Whether the monomial with the smaller value is the greater.
    pub(crate) inverted: bool,
}

#[derive(Debug, PartialEq)]
pub(crate) struct RingData<C> {
    pub(crate) names: Vec<String>,
    pub(crate) order: Order,
    /// The fields of a key, the most significant first: two monomials compare as their keys do,
    /// field by field. Every field is a sum of exponents with weights, so the key of a product is
    /// the sum of the keys.
    pub(crate) rows: Vec<Row>,
    /// The field that is the exponent of each variable.
    pub(crate) var_field: Vec<usize>,
    pub(crate) ctx: C,
}

/// A polynomial ring: the names of its variables, a monomial [`Order`], and its coefficients,
/// with the modulus where they are residues. A [`MPolynomial`](super::MPolynomial) holds a
/// shared reference to its ring; a clone of a ring is the same ring.
///
/// Two rings are equal when their variables, orders and moduli are; polynomials of different
/// rings do not combine (their operations panic).
///
/// # Examples
///
/// ```
/// use a::math::mpoly::{Order, Ring};
/// use a::math::numbers::Number;
///
/// let r = Ring::<Number>::new(&["x", "y"], Order::GradedRevLex);
/// let (x, y) = (r.var(0), r.var(1));
/// let p = &(&x + &y) * &(&x - &y);
/// assert_eq!(p.to_string(), "x^2 - y^2");
/// ```
pub struct Ring<T: Coefficient> {
    pub(crate) d: Arc<RingData<T::Context>>,
}

impl<T: Coefficient> Clone for Ring<T> {
    fn clone(&self) -> Self {
        Ring {
            d: Arc::clone(&self.d),
        }
    }
}

impl<T: Coefficient> PartialEq for Ring<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.d, &other.d) || *self.d == *other.d
    }
}

impl<T: Coefficient> core::fmt::Debug for Ring<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ring")
            .field("variables", &self.d.names)
            .field("order", &self.d.order)
            .field("coefficients", &self.d.ctx)
            .finish()
    }
}

/// The key's fields of an order of `n` variables.
fn rows(order: &Order, n: usize) -> (Vec<Row>, Vec<usize>) {
    let unit = |i: usize| (0..n).map(|j| u64::from(j == i)).collect::<Vec<u64>>();
    let mut rows = Vec::new();
    let mut var_field = vec![usize::MAX; n];
    // The graded reverse lexicographic fields of the variables `lo..hi`.
    let mut block = |rows: &mut Vec<Row>, lo: usize, hi: usize| {
        rows.push(Row {
            w: (0..n).map(|j| u64::from(lo <= j && j < hi)).collect(),
            inverted: false,
        });
        for i in (lo..hi).rev() {
            var_field[i] = rows.len();
            rows.push(Row {
                w: unit(i),
                inverted: true,
            });
        }
    };
    match order {
        Order::Lex | Order::GradedLex => {
            if *order == Order::GradedLex {
                rows.push(Row {
                    w: vec![1; n],
                    inverted: false,
                });
            }
            for (i, f) in var_field.iter_mut().enumerate() {
                *f = rows.len();
                rows.push(Row {
                    w: unit(i),
                    inverted: false,
                });
            }
        }
        Order::GradedRevLex => block(&mut rows, 0, n),
        Order::Weighted(w) => {
            assert_eq!(w.len(), n, "a weight for every variable");
            assert!(w.iter().all(|&x| x > 0), "the weights are positive");
            rows.push(Row {
                w: w.clone(),
                inverted: false,
            });
            block(&mut rows, 0, n);
        }
        Order::Blocks(sizes) => {
            assert_eq!(
                sizes.iter().sum::<usize>(),
                n,
                "the blocks hold every variable once"
            );
            assert!(sizes.iter().all(|&b| b > 0), "no block is empty");
            let mut lo = 0;
            for &b in sizes {
                block(&mut rows, lo, lo + b);
                lo += b;
            }
        }
    }
    (rows, var_field)
}

impl<T: Coefficient> Ring<T> {
    pub(crate) fn with_context(names: &[&str], order: Order, ctx: T::Context) -> Ring<T> {
        for (i, name) in names.iter().enumerate() {
            let mut chars = name.chars();
            let first = chars.next().expect("a variable's name is not empty");
            assert!(
                (first.is_alphabetic() || first == '_')
                    && chars.all(|c| c.is_alphanumeric() || c == '_'),
                "a variable's name is letters, digits and underscores, and starts with no digit"
            );
            assert!(!names[..i].contains(name), "the variables' names differ");
        }
        let (rows, var_field) = rows(&order, names.len());
        Ring {
            d: Arc::new(RingData {
                names: names.iter().map(|s| (*s).to_string()).collect(),
                order,
                rows,
                var_field,
                ctx,
            }),
        }
    }

    /// The number of variables.
    pub fn variables(&self) -> usize {
        self.d.names.len()
    }

    /// The names of the variables, the greatest first.
    pub fn names(&self) -> &[String] {
        &self.d.names
    }

    /// The monomial order.
    pub fn order(&self) -> &Order {
        &self.d.order
    }

    /// The characteristic of the coefficients: 0, or the prime.
    pub fn characteristic(&self) -> Number {
        T::characteristic(&self.d.ctx)
    }

    /// The same variables and coefficients with another order.
    pub fn with_order(&self, order: Order) -> Ring<T> {
        let names: Vec<&str> = self.d.names.iter().map(String::as_str).collect();
        Ring::with_context(&names, order, self.d.ctx.clone())
    }

    pub(crate) fn ctx(&self) -> &T::Context {
        &self.d.ctx
    }

    pub(crate) fn same(&self, other: &Ring<T>) {
        assert!(self == other, "the polynomials are of different rings");
    }
}

impl<T: Coefficient<Context = ()>> Ring<T> {
    /// The ring of the polynomials in the variables `names`, the greatest first, with the
    /// monomial order `order`, over the integers ([`Number`]) or the rationals
    /// ([`Rational`](crate::math::rational::Rational)).
    ///
    /// # Panics
    ///
    /// Panics if a name is empty, starts with a digit, has a character that is not a letter, a
    /// digit or an underscore, or is given twice; or if the order's weights or blocks do not
    /// fit the variables.
    pub fn new(names: &[&str], order: Order) -> Ring<T> {
        Ring::with_context(names, order, ())
    }
}

impl Ring<u64> {
    /// The ring over the field of the prime `p` of one word, or `None` if `p` is not a prime.
    /// The coefficients are the residues `0..p`.
    ///
    /// # Panics
    ///
    /// As [`Ring::new`].
    pub fn modulo(names: &[&str], order: Order, p: u64) -> Option<Ring<u64>> {
        Number::from(p)
            .is_probable_prime()
            .then(|| Ring::with_context(names, order, WordPrime::new(p)))
    }
}

impl Ring<Residue> {
    /// The ring over the field of the prime `p` of any size, or `None` if `p` is not a prime
    /// (by [`Number::is_probable_prime`]).
    ///
    /// # Panics
    ///
    /// As [`Ring::new`].
    pub fn modulo_number(names: &[&str], order: Order, p: &Number) -> Option<Ring<Residue>> {
        (!p.is_negative() && p.is_probable_prime())
            .then(|| Ring::with_context(names, order, BigPrime { p: p.clone() }))
    }
}
