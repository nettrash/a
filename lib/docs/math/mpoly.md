[A](../../../README.md) › [Math](../../../README.md#math)

# Multivariate polynomials and Gröbner bases

`a::math::mpoly` has polynomials in several variables, `MPolynomial<T>`, with exact coefficients: integers, rationals, or the residues of a prime. It has their arithmetic and division by several divisors, greatest common divisors, resultants and square-free factorisations, the Gröbner bases of ideals with the operations on ideals, the change of a basis from one monomial order to another, and the solutions of systems of polynomial equations that have finitely many: exact, in boxes that are certain, or over a prime field. The polynomials in one variable are [`a::math::poly`](poly.md), whose kernels this module uses wherever a computation comes down to one variable.

- A `Ring<T>` holds the names of the variables, a monomial `Order` and, where the coefficients are residues, the prime. A polynomial holds a shared reference to its ring; a clone of a ring is the same ring. Two rings are equal when their variables, orders and primes are, and polynomials of different rings do not combine: their operations panic.
- An `MPolynomial<T>` is sparse and distributed: the terms that are not zero, sorted by the ring's order with the leading term first.
- The coefficients are of four types, behind the sealed trait `Coefficient`:

| `T` | Coefficients | Ring made by |
| --- | --- | --- |
| [`Number`](numbers.md) | the integers | `Ring::<Number>::new(names, order)` |
| [`Rational`](rational.md) | the rationals | `Ring::<Rational>::new(names, order)` |
| `u64` | the residues `0..p` of a prime `p` of one word, to `2⁶⁴ − 59` | `Ring::<u64>::modulo(names, order, p)`, `None` if `p` is not a prime |
| `Residue` | the residues of a prime of any size, each a `Number` (`value()`) | `Ring::<Residue>::modulo_number(names, order, &p)`, `None` if `p` is not a prime by `Number::is_probable_prime` |

- Greatest common divisors, resultants and square-free factorisations are of all four types (the sealed trait `GcdCoefficient`). Gröbner bases and what is built on them are over the three fields, `Rational`, `u64` and `Residue` (the sealed trait `Field`); a polynomial over the integers is first written over the rationals with `to_rational`.

This page has the rings, the orders, the representation and the construction of polynomials. The rest is on these pages:

| Page | Contents |
| --- | --- |
| [Arithmetic](mpoly_arith.md) | products by the heap and by packing into one variable, division by several divisors, exact division, values, substitution, derivatives, contents, and the maps between the coefficient types and to and from polynomials in one variable |
| [Greatest common divisors, resultants and square-free factorisation](mpoly_gcd.md) | `gcd` by Zippel's and Brown's interpolations, the heuristic and the subresultant sequence, `lcm`, cofactors, contents in a variable, `resultant`, `discriminant`, `square_free` |
| [Gröbner bases](mpoly_groebner.md) | `groebner_basis`, `GroebnerBasis` with normal forms and membership, the dimension, the degree and the Hilbert series of an ideal, elimination, and the sum, product, intersection, quotient and saturation of ideals |
| [Gröbner bases by F4](mpoly_f4.md) | the method behind `groebner_basis` over a prime of one word, Faugère's F4, and over the rationals, F4 modulo primes with a proof of the result |
| [Change of order and solving](mpoly_solve.md) | `convert` and `to_lex` by FGLM, minimal polynomials, `solve` with the rational parametrisation of the solutions, exact rational solutions, real solutions in certain boxes, complex solutions in certain rectangles, and `solve_prime_field` |

## Monomial orders

A monomial order says which of two monomials is the greater. The variables rank as they are listed in the ring, the first the greatest. With `a` and `b` the exponents of two monomials:

| `Order` | `x^a > x^b` when | Singular |
| --- | --- | --- |
| `Lex` | the first entry of `a − b` that is not 0 is positive | `lp` |
| `GradedLex` | the total degree of `a` is the greater; for equal degrees, as `Lex` | `Dp` |
| `GradedRevLex` | the total degree of `a` is the greater; for equal degrees, the last entry of `a − b` that is not 0 is negative | `dp` |
| `Weighted(w)` | the weighted degree `Σ wᵢaᵢ` is the greater; for equal weighted degrees, as `GradedRevLex` | `(a(w),dp)` |
| `Blocks(sizes)` | the variables are in consecutive blocks of these sizes; the monomials are compared as `GradedRevLex` on the variables of the first block, for a tie on those of the second, and so on | `(dp(s₁),dp(s₂),…)` |

- The weights of `Weighted` are positive integers, one a variable; a tie of the weighted degrees is broken by the total degree and then reverse lexicographically. That is Singular's `(a(w),dp)` and not its `wp(w)`, which has no step by the total degree.
- The sizes of `Blocks` are positive and sum to the number of variables. A block order eliminates: a polynomial whose leading monomial has no variable of the first blocks has none in any term. `Order::elimination(k, n)` is the order of two blocks that eliminates the first `k` of `n` variables.
- `Ring::new`, `modulo` and `modulo_number` panic if the weights or the blocks do not fit the variables, and if a name is empty, starts with a digit, has a character that is not a letter, a digit or an underscore, or is given twice.
- `ring.with_order(order)` is the ring of the same variables and coefficients with another order, and `p.in_ring(&other)` is the same polynomial there, its terms sorted again.

## Representation

The exponents of a term are not stored as they are. An order is a list of fields, each a sum of the exponents with weights, and two monomials compare as their lists of fields do: `GradedRevLex` in `n` variables has the total degree and the `n` exponents, `Weighted` has the weighted degree before those, and `Blocks` has the degree of each block before its exponents. The fields of a product are the sums of the fields of the factors.

- The fields of a term are packed into a key of 64-bit words, the most significant field first, so that two keys compare as words; the fields in which the smaller value makes the greater monomial are turned over by a mask. A polynomial is one vector of keys and one vector of coefficients.
- All the fields of a polynomial have one width: 8, 16, 32 or 64 bits, the least that holds its largest field. Seven variables in the graded reverse lexicographic order with total degrees below 256 are one word a term.
- An operation whose result needs wider fields than its operands have makes them: a product of two polynomials of degree 200 has fields of 16 bits. A field that would pass 64 bits is a panic, so an exponent, a total degree and a weighted degree are below `2⁶⁴`.
- Whether a monomial divides another, and whether a sum of keys carries out of a field, is decided on the words, with no spare bit in a field.

## Construction and access

| Item | What it is |
| --- | --- |
| `ring.parse(text)` | The polynomial of a text; `Err(ParseMPolynomialError)` with the `position()` of the byte where the text stops being a polynomial |
| `ring.var(v)`, `ring.variable(name)` | A variable as a polynomial, by its index or by its name (`None` if the ring has none of that name) |
| `ring.zero()`, `ring.one()`, `ring.constant(c)`, `ring.integer(&n)` | Constants; `integer` reduces `n` where the coefficients are residues |
| `ring.term(c, &exponents)`, `ring.from_terms(&terms)` | A term, and the sum of terms given in any order, those of one monomial added |
| `ring.coefficient(&n)` | The coefficient that is the image of an integer |
| `ring.variables()`, `names()`, `order()`, `characteristic()` | The number of variables, their names, the order, and 0 or the prime |
| `p.len()`, `is_zero()`, `is_constant()` | The number of terms; whether there are none; whether `p` is a constant |
| `p.term(i)`, `p.terms()` | The coefficient and the exponents of a term, and of all the terms from the leading one down |
| `p.leading_coeff()`, `p.leading_exponents()` | Of the leading term; `None` for 0 |
| `p.coeff(&exponents)` | The coefficient of a monomial, 0 if `p` has no such term |
| `p.total_degree()`, `p.degree(v)` | The largest sum of exponents, and the degree in a variable; `None` for 0 |
| `+`, `-`, `*`, unary `-`, `==` | On polynomials and on references to them |

**Text.** `parse` reads sums, differences and products of integers and the ring's variables, powers `^` to an integer, parentheses, and `/` by a constant where the coefficients have the quotient: `x/2` over the rationals and the prime fields, `4*x/2` but not `x/2` over the integers. `Display` writes the terms from the leading one down, as `3*x^2*y - z + 1`, a fraction as `3/4*x` and the zero polynomial as `0`; `parse` reads back what `Display` writes.

## Examples

```rust
use a::math::mpoly::{Order, Ring, groebner_basis, solve, solve_prime_field};
use a::math::numbers::Number;
use a::math::rational::Rational;

// A ring over the integers: the variables, the greatest first, and the order.
let z = Ring::<Number>::new(&["x", "y"], Order::GradedRevLex);
let (x, y) = (z.var(0), z.var(1));
let circle = &(&(&x * &x) + &(&y * &y)) - &z.integer(&Number::from(5));
assert_eq!(circle, z.parse("x^2 + y^2 - 5").unwrap());
assert_eq!(circle.to_string(), "x^2 + y^2 - 5");
assert_eq!((circle.len(), circle.total_degree()), (3, Some(2)));
assert_eq!(circle.term(2), (&Number::from(-5), vec![0, 0]));

// A greatest common divisor and an exact quotient.
let hyperbola = z.parse("x*y - 2").unwrap();
let (a, b) = (&hyperbola * &circle, &hyperbola * &z.parse("3*x - y").unwrap());
assert_eq!(a.gcd(&b), hyperbola);
assert_eq!(a.div_exact(&hyperbola), Some(circle.clone()));

// The same polynomials over the rationals, where their ideal has a Gröbner basis.
let q = Ring::<Rational>::new(&["x", "y"], Order::GradedRevLex);
let f = [circle.to_rational(&q), hyperbola.to_rational(&q)];
let g = groebner_basis(&q, &f);
let text: Vec<String> = g.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(text, ["x*y - 2", "x^2 + y^2 - 5", "y^3 + 2*x - 5*y"]);
assert_eq!((g.dimension(), g.degree()), (Some(0), Some(Number::from(4))));
assert!(g.contains(&q.parse("(x + y)^2 - 9").unwrap()));

// The basis for the lexicographic order, by a change of order.
let lex = g.to_lex().unwrap();
let text: Vec<String> = lex.polynomials().iter().map(|p| p.to_string()).collect();
assert_eq!(text, ["y^4 - 5*y^2 + 4", "x + 1/2*y^3 - 5/2*y"]);

// The solutions: four, all of them rational.
let found = solve(&q, &f).finite().unwrap();
assert_eq!((found.degree(), found.count(), found.count_real()), (4, 4, 4));
let points: Vec<Vec<i32>> = vec![vec![-1, -2], vec![-2, -1], vec![2, 1], vec![1, 2]];
let points: Vec<Vec<Rational>> =
    points.iter().map(|p| p.iter().map(|&c| Rational::from(c)).collect()).collect();
assert_eq!(found.rational_solutions(), points);

// And over the field of 7 elements.
let f7 = Ring::<u64>::modulo(&["x", "y"], Order::Lex, 7).unwrap();
let f = [circle.reduce_into(&f7), hyperbola.reduce_into(&f7)];
let found = solve_prime_field(&f7, &f).finite().unwrap();
assert_eq!(found.points(), [[1, 2], [2, 1], [5, 6], [6, 5]]);
```

## Speed

Timed by [`bench/mpoly`](../../../bench/README.md) on an Apple M4 Max on one thread, in the default release profile, against FLINT 3.6 (linked in, its samples alternated with this library's), msolve 0.11.0 and Singular 4.4.1 (processes, one run a sample) on the same inputs; every result of a reference is compared with this library's before it is timed. The run has 417 rows, in `bench/results/mpoly.tsv`; each page has more cases and its conditions. These are the times of the first version, before the pass that tunes it.

| Operation | Case | `a` | Reference |
| --- | --- | ---: | --- |
| Product over the integers | sparse, 4 variables, 1,000 by 1,000 terms | 98.8 ms | FLINT 58.2 ms |
| | dense, 3 variables of degree 12, 2,197 by 2,197 terms | 2.56 ms | FLINT 0.739 ms |
| | `(1 + x + y + z + t)⁸` by itself plus 1, 495 by 495 terms | 3.42 ms | FLINT 0.112 ms |
| Product modulo `2⁶² − 57` | sparse, 4 variables, 1,000 by 1,000 terms | 73.0 ms | FLINT 53.5 ms |
| `div_rem` over the integers | 1,331 terms of 3 variables by 3 divisors of 20 terms | 0.997 ms | FLINT 0.151 ms |
| `gcd` over the integers | 3 variables, dense, 1,331 and 1,331 terms | 4.78 ms | FLINT 0.692 ms |
| | 4 variables, sparse, exponents below 50 | 28.3 ms | FLINT 25.7 ms |
| `gcd` modulo `2⁶² − 57` | 5 variables, dense, 16,807 and 16,807 terms | 85.3 ms | FLINT 19.5 ms |
| | 3 variables, sparse, exponents below 10 | 1.26 ms | FLINT 2.60 ms |
| `groebner_basis` modulo 65,521, graded reverse lexicographic | Katsura-9 | 0.295 s | msolve 0.175 s, Singular 3.80 s |
| | Cyclic-7 | 0.0866 s | msolve 0.0634 s, Singular 0.475 s |
| | Eco-8 | 3.16 ms | msolve 4.08 ms, Singular 11.6 ms |
| `groebner_basis` over the rationals, graded reverse lexicographic | Katsura-7 | 1.81 s | msolve 0.0315 s, Singular 0.283 s |
| | Noon-6 | 0.135 s | msolve 0.0471 s, Singular 0.0275 s |
| `to_lex` over the rationals | Katsura-6 | 0.760 s | Singular `fglm` 0.810 s |
| | Noon-4 | 0.113 s | Singular `fglm` 0.0273 s |
| `to_lex` modulo 65,521 | Katsura-6 | 0.751 ms | Singular `fglm` 2.73 ms |
| `solve` over the rationals, from the generators | Katsura-6 | 0.198 s | msolve 0.0117 s |
| | Cyclic-6 | 0.164 s | msolve 0.0754 s |

- **Products** take 1.3 to 83 times FLINT's time on 34 cases, the median 2.6: 1.3 to 3.2 times on the sparse ones, and the most on the powers of a sum of few variables with small coefficients, where FLINT's dense arrays win. **Divisions** take 1.2 to 15 times (the median 5.0 over 31 cases), **powers** 3.5 to 41 times.
- **Greatest common divisors** take 0.48 to 23 times FLINT's time on 34 pairs, the median 4.1: two pairs are faster, both modulo a prime, the others slower. Resultants take 1.4 to 13 times, square-free factorisations 2.8 to 12 times, and the discriminants 4.7 to 100 times.
- **Bases modulo a prime of one word** take 0.18 to 1.7 times msolve's time on 26 systems, the median 1.02 and 13 of them faster, and 0.05 to 1.8 times Singular's on 42, 36 of them faster.
- **Bases over the rationals** take 0.75 to 58 times msolve's time on 13 systems, the median 3.1, further behind as the systems grow, and 0.85 to 65 times the time of Singular's `std` on 21, the median 4.9, one of them faster and the worst Noon-4 in the lexicographic order; Singular's modular `modStd` is slower on 20 of the 21. The result is proved by an exact check before it is returned; msolve returns its rational basis without one.
- **The change of order** takes 0.94 to 4.1 times the time of Singular's `fglm` over the rationals on 8 ideals, and 0.27 to 1.1 times modulo 65,521, faster on 7 of 8.
- **Solving** from the generators to the proved parametrisation takes 1.6 to 17 times the whole run of msolve on 6 systems, and to the real boxes of 64 bits 6.5 to 37 times; msolve does not prove its result. `GroebnerBasis::solve` on a basis that is there already is slower than `solve` from the generators on the larger systems (Katsura-6 in 0.544 s), as its proof is made with the elements of the basis.

## Verification

| Part | Against | Verified |
| --- | --- | --- |
| [Arithmetic](mpoly_arith.md#verification) | FLINT 3.6 (`fmpz_mpoly`, `fmpq_mpoly`, `nmod_mpoly`, `fmpz_mod_mpoly`); the definition | 140 cases equal: 40 products, 40 divisions by one to three divisors with every quotient and the remainder, 10 exact quotients, 10 powers, 20 derivatives, 20 values; the heap and the dense product against the product term by term for the four coefficient types and fields of 8, 16, 32 and 64 bits |
| [Greatest common divisors, resultants, square-free factorisations](mpoly_gcd.md#verification) | FLINT 3.6; Sylvester's determinant; constructed divisors | 84 greatest common divisors, 68 resultants, 67 discriminants and 68 square-free factorisations equal, in characteristic 0 and modulo `2⁶⁴ − 59`, `2⁶¹ − 1`, 7, 3 and 2; every algorithm against the others on constructed pairs in one to six variables |
| [Gröbner bases](mpoly_groebner.md#verification) | Singular 4.4.1, msolve 0.11.0, SymPy 1.14.0; the defining property | 299 reduced bases equal polynomial by polynomial, over the rationals and modulo five primes in five kinds of order; the dimension, the degree and the number of standard monomials of 260; 20 eliminations and 11 operations on ideals |
| [F4](mpoly_f4.md#verification) | Singular 4.4.1 and msolve 0.11.0; Buchberger's algorithm; the defining property | 79 reference bases, 21 of them over the rationals; 960 random systems over 10 primes from 2 to `2⁶⁴ − 59`, equal to Buchberger's on the 951 it finishes; inputs with unlucky primes, and one whose wrong basis passes every check but the homogeneous one |
| [Change of order](mpoly_solve.md#verification) | Singular's `fglm`; `groebner_basis` in the target order | 34 bases equal term by term; 2,756 conversions equal to the basis made directly in the target ring |
| [Solving](mpoly_solve.md#verification) | Singular (`dim`, `vdim`), msolve (`-P 1`); exact interval arithmetic; a search of the whole space | the structure of 40 systems; the parametrisations and the numbers of real solutions of 33; every generator has 0 in its exact value on every box, real and complex; the points over the fields of 2 to 13 elements |

The tests are `cargo test --test math mpoly`; the reference data and the scripts that make them are in `lib/tests/math/mpoly/data`. Miri runs them on cut sizes.

## Limits

- This is the first version of the module: the algorithms are the right ones, and none has had its constants tuned.
- A Gröbner basis is over a field. There are no bases over the integers, and no fields but the rationals and the prime fields: no extension fields, no algebraic numbers, no coefficients that are rational functions.
- `groebner_basis` is F4 over a prime of one word and over the rationals; over a prime of more than one word (`Residue`) it is Buchberger's algorithm, which is much slower.
- There is no factorisation into irreducible factors; `square_free` is as far as it goes. Factorisation is [issue #61](https://github.com/nettrash/a/issues/61).
- `solve` gives the solutions of systems that have finitely many. For the others it gives the dimension and nothing else: no decomposition into components.
- An exponent, a total degree and a weighted degree are below `2⁶⁴`; an operation whose result passes that panics.
- Nothing here is constant-time, and nothing runs on more than one thread.
