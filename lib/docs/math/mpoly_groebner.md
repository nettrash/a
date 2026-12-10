[A](../../../README.md) › [Math](../../../README.md#math) › [Multivariate polynomials](mpoly.md)

# Gröbner bases

`GroebnerBasis<T>` is the reduced Gröbner basis of an ideal of a `Ring<T>` for the ring's monomial order, over a field: `Rational`, `u64` (a prime of one word) or `Residue` (a prime of any size). These are the types of the sealed trait `Field`; a polynomial over the integers (`Number`) is first written in the ring of the same variables over the rationals. The reduced basis is the only one an ideal has for an order — monic, no term of a polynomial divisible by the leading monomial of another — so two ideals are equal exactly when their bases are, and `GroebnerBasis` compares with `==`.

`groebner_basis` chooses the method by the coefficients: Faugère's F4 over a prime of one word, F4 modulo primes with a proof of the result over the rationals (both on [their own page](mpoly_f4.md)), and Buchberger's algorithm over a prime of any size. `GroebnerBasis::buchberger` is Buchberger's algorithm for all three, the plain method that the others are checked against. The basis of an ideal for an order is one, so the two give equal bases.

## Examples

```rust
use a::math::mpoly::{GroebnerBasis, Order, Ring, elimination_ideal, groebner_basis};
use a::math::numbers::Number;
use a::math::rational::Rational;

let r = Ring::<Rational>::new(&["x", "y", "z"], Order::Lex);
let f: Vec<_> = ["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"]
    .iter()
    .map(|s| r.parse(s).unwrap())
    .collect();
let g = groebner_basis(&r, &f);
let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(text, ["z^3 - 1", "y^2 + y*z + z^2", "x + y + z"]);
assert_eq!((g.dimension(), g.degree()), (Some(0), Some(Number::from(6))));

// The same ideal for another order, by both methods.
let r = Ring::<Rational>::new(&["x", "y", "z"], Order::GradedRevLex);
let f: Vec<_> = ["x*y - z", "y*z - x", "x*z - y"].iter().map(|s| r.parse(s).unwrap()).collect();
let g = groebner_basis(&r, &f);
assert_eq!(g, GroebnerBasis::buchberger(&r, &f));
assert!(GroebnerBasis::is_groebner_basis(g.polynomials()) && !GroebnerBasis::is_groebner_basis(&f));
let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(text, ["y*z - x", "x*z - y", "y^2 - z^2", "x*y - z", "x^2 - z^2", "z^3 - z"]);

// Normal forms and membership.
assert_eq!(g.normal_form(&r.parse("x^3*y + z^4").unwrap()).to_string(), "z^2 + z");
assert!(g.contains(&r.parse("x^2 - y^2").unwrap()) && !g.contains(&r.var(0)));

// Five solutions, counted with their multiplicities: the standard monomials.
assert_eq!((g.dimension(), g.degree()), (Some(0), Some(Number::from(5))));
let standard = g.standard_monomials().unwrap();
assert_eq!(standard, [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 2]]);
let numerator: Vec<Number> = [1, 0, -5, 5, 0, -1].iter().map(|&c| Number::from(c)).collect();
assert_eq!(g.hilbert_numerator(), numerator);
assert_eq!(g.hilbert_function(3), Number::from(5));

// The operations on ideals.
let text = |b: &GroebnerBasis<Rational>| -> Vec<String> {
    b.polynomials().iter().map(|p| p.to_string()).collect()
};
let i = groebner_basis(&r, &[r.parse("x*y").unwrap()]);
let j = groebner_basis(&r, &[r.parse("y*z").unwrap()]);
assert_eq!(text(&i.sum(&j)), ["y*z", "x*y"]);
assert_eq!(text(&i.product(&j)), ["x*y^2*z"]);
assert_eq!(text(&i.intersection(&j)), ["x*y*z"]);
assert_eq!(text(&i.quotient(&r.var(1))), ["x"]);
let k = groebner_basis(&r, &[r.parse("x^2*y").unwrap(), r.parse("x*z").unwrap()]);
assert_eq!(text(&k.saturation(&r.var(0))), ["z", "y"]);

// Elimination: the polynomials of the ideal without z, in a ring that has z first.
let e = elimination_ideal(&r, &f, &[2]);
assert_eq!(e.ring().names(), ["z", "x", "y"]);
assert_eq!(e.ring().order(), &Order::Blocks(vec![1, 2]));
assert_eq!(text(&e), ["x^2 - y^2", "y^3 - y", "x*y^2 - x"]);
```

The ring is the first argument of the functions that make a basis, because an ideal without generators, the zero ideal, has no polynomial to take it from.

## Making a basis

| Function | Meaning |
| --- | --- |
| `groebner_basis(ring, generators)` | the reduced basis of the ideal of the generators: by [F4](mpoly_f4.md) over a prime of one word and over the rationals, by Buchberger's algorithm over a prime of any size |
| `GroebnerBasis::buchberger(ring, generators)` | the same by Buchberger's algorithm for every field, the plain method that the others are checked against |
| `GroebnerBasis::is_groebner_basis(polys)` | whether the S-polynomial of every two of them has the remainder 0 by them all |

`buchberger` keeps its pairs by the criteria of Gebauer and Möller (their update of the set of pairs: the criteria M and F among the pairs of a new element, Buchberger's first criterion, and the criterion B on the older pairs) and takes them by the sugar of Giovini, Mora, Niesi, Robbiano and Traverso — the degree a polynomial would have, had the generators been homogeneous — with the smallest least common multiple first among the pairs of one sugar. Over the rationals the work is done on integer polynomials without a common factor: a step of a reduction multiplies instead of dividing, and a common factor of the coefficients is taken out when the multipliers have grown past 256 bits. A new element has its tail reduced, over the rationals only by the elements whose leading coefficients are within 256 bits, so that one long element does not lengthen the others. The finished basis is reduced: the elements whose leading monomials no other's divides, every tail reduced, monic, sorted by the leading monomials with the smallest first.

`is_groebner_basis` is the defining property and nothing else: every pair, no criterion, the products and the [`div_rem`](mpoly_arith.md) of the polynomials. It does not use the code that makes a basis, and it accepts bases that are not reduced or not monic.

## Using a basis

| Method | Meaning |
| --- | --- |
| `polynomials()`, `len()`, `is_empty()`, `ring()` | the basis; the empty one is the zero ideal |
| `leading_monomials()` | the exponents of the leading monomials |
| `normal_form(p)` | the remainder of `p`, the same for every polynomial of its class |
| `contains(p)` | whether `p` is in the ideal |
| `is_whole_ring()` | whether the basis is the polynomial 1: no common zero |
| `dimension()` | the Krull dimension; `None` for the whole ring |
| `is_zero_dimensional()` | finitely many zeros, and at least one |
| `degree()` | the degree (multiplicity) of the ideal; `None` for the whole ring |
| `standard_monomials()` | dimension 0: the monomials no leading monomial divides, ascending |
| `hilbert_numerator()` | `N(t)` of the Hilbert series `N(t) / (1 − t)^n` |
| `hilbert_function(s)` | the number of standard monomials of a degree at most `s` |
| `hilbert_polynomial()` | the polynomial the Hilbert function is from some `s` on |

The dimension is that of the ideal of the leading monomials, which is right for every order: the number of variables less the least number of variables of which every leading monomial has one. That number is found by an exact search — take a leading monomial with none of the variables chosen so far, try each of its variables, never go past the best found — which takes at most `d^c` steps for a codimension `c` and leading monomials of at most `d` variables.

The Hilbert numerator is computed on the monomial ideal by the recursion of Bayer and Stillman with a pivot as in Bigatti's algorithm: `N(J) = N(J + (p)) + t^(deg p) · N(J : p)`, where `p` is the least power in the generators of the variable that most generators have, down to generators without a common variable, where `N = ∏ (1 − t^(deg g))`. The degree is the value at 1 of the numerator with its factors `1 − t` taken out, whose number gives the dimension again (the two are compared in builds with debug assertions).

The numbers of the monomials of a degree *at most* `s` outside the leading ideal and outside the ideal itself agree only for an order that compares by the total degree first. The lexicographic order, the weighted orders with unequal weights and the block orders of more than one block do not: `y − x²` with `y > x` has the leading monomial `y`, of the degree 1, and is a curve of the degree 2. For a basis of such an order the Hilbert numerator, function and polynomial and the degree are taken from a graded reverse lexicographic basis of the same ideal, which `groebner_basis` computes at the first use and which is kept. The dimension and the standard monomials need no second basis.

## Elimination and the operations on ideals

| Function | Meaning |
| --- | --- |
| `elimination_ideal(ring, generators, eliminate)`, `basis.eliminate(eliminate)` | the polynomials of the ideal free of the listed variables |
| `a.sum(&b)` | the ideal of the generators of both |
| `a.product(&b)` | the ideal of the products |
| `a.intersection(&b)` | the intersection, by one more variable `t`: the part free of `t` of `t·a + (1 − t)·b` |
| `a.quotient(&f)` | the polynomials whose products by `f` are in the ideal: `(a ∩ (f)) / f` |
| `a.saturation(&f)` | the quotient by every power of `f`, by Rabinowitsch's `1 − t·f` |

An elimination ideal is returned as a basis in the ring of the same variables in another sequence — the eliminated ones first, then the others, both as they were listed — with the block order `Order::elimination(k, n)`. The basis of the whole ideal for that order is computed by `groebner_basis`, and its polynomials free of the eliminated variables are the result: a reduced basis, graded reverse lexicographic in the variables that are left. As an ideal of the ring of all the variables its dimension counts the eliminated variables as free.

The sum, the product, the intersection, the quotient and the saturation each make the generators of the result, with one more variable where the table says so, and take their basis by `groebner_basis`; the result is in the ring of the operands.

## Limits

- A basis is over a field: `Rational`, `u64` or `Residue`. There are no bases over the integers.
- Buchberger's algorithm is the reference method, not the fast one: the reductions merge whole polynomials a step, and the reducer of a term is found by a scan of the basis. It is what `groebner_basis` uses over a prime of more than one word.
- A basis for the lexicographic order or for a block order is computed in that order, by F4 through homogeneous generators (see [its page](mpoly_f4.md)). For an ideal of dimension 0 the [change of order](mpoly_solve.md) from a graded reverse lexicographic basis is another way to it; which of the two is the faster for a system was not measured.
- The dimension is exact and its search is exponential in the codimension in the worst case; the Hilbert numerator is a dense polynomial in `t`, as long as the largest degree of a leading monomial.
- `standard_monomials` lists every one of them: as many as the degree of the ideal.
- An exponent or a degree that passes 64 bits panics.

## Speed

Buchberger's algorithm beside `groebner_basis` on the same generators, in the graded reverse lexicographic order: seconds, the best of three runs, one thread, release build, on an Apple M4 Max that was running other jobs. The times of `groebner_basis` against msolve and Singular are on [the page of F4](mpoly_f4.md#speed).

| System | Elements | `buchberger`, modulo 65,521 | `groebner_basis`, modulo 65,521 | `buchberger`, rationals | `groebner_basis`, rationals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Katsura-6 | 41 | 0.0165 | 0.0014 | 0.150 | 0.140 |
| Katsura-7 | 74 | 0.161 | 0.0074 | 1.46 | 1.84 |
| Cyclic-6 | 45 | 0.0194 | 0.0018 | 4.19 | 0.058 |
| Eco-8 | 59 | 0.0456 | 0.0032 | 0.094 | 0.109 |
| Noon-6 | 187 | 0.192 | 0.0138 | 0.262 | 0.137 |

Modulo a prime of one word F4 is 11 to 22 times faster than Buchberger's algorithm on these. Over the rationals the two are close on Katsura and Eco, where `buchberger` is the faster on two of the three, and F4 modulo primes is 72 times faster on Cyclic-6.

## Verification

The reference data is `lib/tests/math/mpoly/data/groebner.txt` (147 KB, 330 cases), made by `groebner_data.py` beside it with Singular 4.4.1, msolve 0.11.0 and SymPy 1.14.0. The bases compared are those of `groebner_basis`, and on every case of a basis `GroebnerBasis::buchberger` gives the same.

- Reduced bases, compared polynomial by polynomial after making the reference monic: 260 cases of Singular (`std` with `option(redSB)`; orders `lp`, `Dp`, `dp`, `(a(w),dp)` and `(dp(k),dp(n−k))`) over the rationals and modulo 2, 3, 32003, 65521 and 2147483647, on Katsura-2 to 5, Cyclic-3 to 5, eco-4 and 5, noon-3 and 4 and 17 textbook systems (Katsura-5 and noon-4 not modulo 65521, and Cyclic-5 there by msolve only, to keep the data small); 16 cases of msolve (`-g 2`, graded reverse lexicographic, modulo 32003, 65521 and 2147483647); 23 cases of SymPy (`groebner`, over the rationals and modulo 2, 3, 32003 and 65521). Every case modulo a prime runs with `u64` coefficients, and those with a short basis with `Residue` as well.
- For each of those bases: every generator has the normal form 0; the basis is monic, sorted, and no term is divisible by another's leading monomial; and the plain check of all S-polynomials passes (for bases of more than 16 polynomials it is run over the rationals and modulo 32003 only, for the time it takes without optimisation).
- The dimension, the degree and the number of standard monomials against Singular's `dim`, `mult` and `vdim` of a `dp` basis, on the 260 cases of Singular.
- The Hilbert function against a count of the monomials one by one up to the degree 9, and the Hilbert polynomial against the function at 40, on 5 systems under 6 or 7 orders each.
- 20 eliminations against Singular's `eliminate`, each from a graded reverse lexicographic and from a lexicographic ring; 11 cases of sum, product, intersection, quotient and saturation against Singular's `+`, `*`, `intersect`, `quotient` and `sat_with_exp`.
- The basis does not change when the generators are shuffled, scaled, repeated and recombined: 5 systems, 6 or 7 orders, over the rationals and modulo 65521 and 5, 3 variants each.

The tests are `cargo test --test math -- mpoly::groebner`.
